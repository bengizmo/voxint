#!/usr/bin/env bash
# voxint-native.sh -- native (no-Docker) core control plane for macOS/arm64.
#
# The counterpart to scripts/metal/voxint-metal.sh: that script supervises the
# three MODEL services natively; this one supervises the CORE control plane --
# a launcher-managed PostgreSQL 17 + pgvector, Redis, the api server, the Celery
# worker, and Celery beat -- all under launchd, with no Docker at all. Issue #69
# (the MVP of epic #68, "run without Docker").
#
# This is a TECHNICAL PREVIEW, not the non-technical packaged release (#73). It
# keeps the current architecture (Postgres+pgvector, Redis, Celery, beat) to
# prove the native lifecycle end-to-end before any dependency is removed.
#
#   setup                 brew-install the datastore binaries, create the core
#                         venv, stage the review console (prebuilt from the
#                         release wheel when frontend/ matches it, else built
#                         with Node), initdb a PRIVATE cluster, generate secrets
#   up | down             start/stop the whole core stack under launchd
#                         (KeepAlive restarts a crashed service -- the native
#                         equivalent of the containers' restart policy; the
#                         agents in ~/Library/LaunchAgents bring it back at the
#                         next login after a restart, until `down`). `up`
#                         provisions the role/db/extension and runs
#                         `alembic upgrade head` BEFORE starting api/worker,
#                         reproducing compose's migrate gate.
#   status                per-service supervision state + api /healthz +
#                         Postgres/Redis reachability
#   logs <svc> [-f]       show (or follow) a service's log
#   doctor                environment checks: tooling, brew formulae, venv,
#                         ffmpeg/ffprobe, cluster + pgvector, datastore
#                         reachability & managed-cluster identity
#   backup                `voxint backup`: the whole database to one .tar in
#                         MEDIA_ROOT/backups (the stack keeps running)
#   restore <file>.tar [--replace]
#                         `voxint restore` (services down): checks first, then
#                         all or nothing. Legacy <file>.dump [--fresh] files
#                         restore through the pg_restore path below
#   upgrade-db            dump/restore Postgres major upgrade (one forward),
#                         preserving data; the old cluster is kept as a rollback
#   run <svc> --foreground  run one service in the foreground for debugging
#   rotate-logs           copytruncate-rotate oversized logs (also daily via launchd)
#
# By default setup/up/down/status/doctor ALSO drive scripts/metal/voxint-metal.sh
# so one command runs the whole preview (core + whisper/pyannote/titanet). Pass
# --no-models (or set VOXINT_NATIVE_WITH_MODELS=0) to manage the models yourself.
#
# Layout (override the root with VOXINT_NATIVE_HOME):
#   $HOME/.voxint-native/{venv,pgdata,logs,run,backups,state.env}
# plus one launchd agent per service in $HOME/Library/LaunchAgents
# (com.voxint.native.<svc>.plist), so launchd starts the stack again at the next
# login after a restart. `up` writes them; `down` removes them. They carry no
# secrets: each service reads its env from run/<svc>.env (0600).
#
# A launcher-managed PRIVATE Postgres+Redis is the default: brew provides the
# binaries, but the cluster + data live under VOXINT_NATIVE_HOME on their own
# ports, so nothing collides with an operator's existing brew Postgres. If the
# cluster has not been initialized, `up` falls back to operator-provided
# datastores on 127.0.0.1 (doctor reports which mode is in effect).
#
# Requirements: macOS on Apple Silicon, uv, Homebrew. Bash 3.2 compatible.
#
# Sourcing with VOXINT_NATIVE_LIB=1 loads the functions without running main
# (tests/unit/test_native_launcher.py exercises the pure logic that way).

set -euo pipefail

# ---------------------------------------------------------------------------
# Locate the checkout. When sourced for tests, $0 is the shell -- fall back to
# BASH_SOURCE (same guard as the metal launcher).
# ---------------------------------------------------------------------------
NATIVE_SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd -P)
case $NATIVE_SCRIPT_DIR in
  */scripts/native) : ;;
  *) NATIVE_SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P) ;;
esac
REPO_ROOT=$(cd "$NATIVE_SCRIPT_DIR/../.." && pwd -P)
if [ ! -f "$REPO_ROOT/pyproject.toml" ]; then
  printf 'ERROR: cannot locate the Voxint checkout from %s (symlinked? run the script from scripts/native/ in the checkout)\n' "$0" >&2
  exit 1
fi

VOXINT_NATIVE_HOME=${VOXINT_NATIVE_HOME:-$HOME/.voxint-native}

# Transcript semantic-search (issue #121) MiniLM ONNX weights. The Docker image
# bakes them; a native install fetches the minilm-onnx-v1 asset. The embedder
# reads these via raw os.getenv (NOT the .env-backed Settings), so they must be
# in the process env -- written into the api/worker/beat env files below. Convention
# path under the native home; operator-overridable for a shared/alternate copy.
NATIVE_MINILM_ONNX_PATH=${VOXINT_NATIVE_MINILM_ONNX_PATH:-$VOXINT_NATIVE_HOME/models/minilm/model.onnx}
NATIVE_MINILM_TOKENIZER_PATH=${VOXINT_NATIVE_MINILM_TOKENIZER_PATH:-$VOXINT_NATIVE_HOME/models/minilm/tokenizer.json}

# Supervised processes. Datastores come up (and go down) as a group distinct
# from the core services, with the migrate gate between them in `up`.
NATIVE_DATASTORES="postgres redis"
NATIVE_SERVICES="api worker beat"
LAUNCHD_PREFIX=com.voxint.native
# launchd loads every plist in this directory into the user's gui domain at
# login. A job bootstrapped from any other path lasts only until logout or
# restart, which is why the agents live here (and nowhere else).
LAUNCH_AGENTS_DIR=$HOME/Library/LaunchAgents
# Written into every agent plist this launcher renders. The stale-agent sweep
# only ever deletes a com.voxint.native.*.plist that carries it.
AGENT_MARKER='Managed by Voxint (scripts/native/voxint-native.sh)'

# Bare CR/LF, used by validate_native_inputs to reject values that would forge a
# second line in a service env file or corrupt state.env. (NUL cannot survive a
# shell variable, so CR/LF are the reachable control characters.)
_CR=$'\r'
_NL=$'\n'

# Core-service connection config. All overridable; the defaults match the app's
# own config.py fallbacks with the host/port made explicit. `setup` may move the
# ports off a collision and persists the chosen values to state.env.
NATIVE_DB_USER=${VOXINT_NATIVE_DB_USER:-voxint}
NATIVE_DB_NAME=${VOXINT_NATIVE_DB_NAME:-voxint}
NATIVE_DB_PASSWORD=${VOXINT_NATIVE_DB_PASSWORD:-voxint}
NATIVE_PG_PORT=${VOXINT_NATIVE_PG_PORT:-5432}
NATIVE_REDIS_PORT=${VOXINT_NATIVE_REDIS_PORT:-6379}
NATIVE_API_HOST=${VOXINT_NATIVE_API_HOST:-127.0.0.1}
NATIVE_API_PORT=${VOXINT_NATIVE_API_PORT:-8080}
# Homebrew prefix -- put its bin on each service's PATH so the worker finds
# ffmpeg/ffprobe (the app resolves the bare names on PATH, and launchd inherits
# none of the login shell's PATH). Arm64 default.
NATIVE_BREW_PREFIX=${VOXINT_NATIVE_BREW_PREFIX:-/opt/homebrew}
# postgresql@17 is keg-only, so its binaries live under opt/. Overridable.
NATIVE_PG_BINDIR=${VOXINT_NATIVE_PG_BINDIR:-$NATIVE_BREW_PREFIX/opt/postgresql@17/bin}
NATIVE_PGDATA=$VOXINT_NATIVE_HOME/pgdata
NATIVE_STATE=$VOXINT_NATIVE_HOME/state.env

# Remember which connection knobs the operator set explicitly: load_state and
# the setup port-picker must never clobber an explicit override with a
# persisted or auto-picked value.
_pg_port_explicit=${VOXINT_NATIVE_PG_PORT:+1}
_redis_port_explicit=${VOXINT_NATIVE_REDIS_PORT:+1}
_api_port_explicit=${VOXINT_NATIVE_API_PORT:+1}
_db_password_explicit=${VOXINT_NATIVE_DB_PASSWORD:+1}

# Secrets, threaded through native_service_env when set. load_state fills these
# from state.env; setup generates them on a fresh install.
VOXINT_NATIVE_PASSWORD=${VOXINT_NATIVE_PASSWORD:-}
VOXINT_NATIVE_CSRF_SECRET=${VOXINT_NATIVE_CSRF_SECRET:-}

# Model-service ports the api/worker reach over loopback. These are owned by
# scripts/metal/voxint-metal.sh (service_port there); a contract test binds the
# two so a port moved in one place cannot silently orphan the other.
WHISPER_PORT=8022
PYANNOTE_PORT=8024
TITANET_PORT=8021

# The model-service URLs the api/worker reach. Default to the metal launcher's
# loopback ports (the delegated, same-box case). Overridable so `--no-models`
# with the models on OTHER hardware actually works: `up` writes these into the
# service env file and launchd inherits no ambient env, so a bare `ASR_URL` in the operator's shell
# would be ignored -- the override MUST flow through here.
NATIVE_ASR_URL=${VOXINT_NATIVE_ASR_URL:-http://127.0.0.1:$WHISPER_PORT}
NATIVE_DIARIZER_URL=${VOXINT_NATIVE_DIARIZER_URL:-http://127.0.0.1:$PYANNOTE_PORT}
NATIVE_EMBEDDER_URL=${VOXINT_NATIVE_EMBEDDER_URL:-http://127.0.0.1:$TITANET_PORT}

# One-command preview: by default setup/up/down/status/doctor also drive the
# metal launcher (the three model services), so a single `voxint-native up`
# brings up the WHOLE preview -- core + whisper/pyannote/titanet. `--no-models`
# (or VOXINT_NATIVE_WITH_MODELS=0) skips that delegation for operators running
# the models elsewhere.
NATIVE_WITH_MODELS=${VOXINT_NATIVE_WITH_MODELS:-1}

# Frontend island build + staging. `setup` runs `npm ci && npm run build` in the
# frontend dir and stages frontend/dist -> the api's asset dir (app.py reads
# _APP_ASSETS_DIR = src/voxint/api/static/app, manifest at .vite/manifest.json).
# Both are overridable so the offline tests can exercise staging against a
# throwaway tree without dirtying the repo.
NATIVE_FRONTEND_DIR=${VOXINT_NATIVE_FRONTEND_DIR:-$REPO_ROOT/frontend}
NATIVE_APP_ASSETS_DIR=${VOXINT_NATIVE_APP_ASSETS_DIR:-$REPO_ROOT/src/voxint/api/static/app}

# Log rotation (copytruncate + a daily launchd job), lifted from the metal
# launcher: the core services run for months under KeepAlive, so their stdout
# logs need bounding. Same knobs as the metal tier.
VOXINT_NATIVE_LOG_MAX_MB=${VOXINT_NATIVE_LOG_MAX_MB:-50}
VOXINT_NATIVE_LOG_ARCHIVES=${VOXINT_NATIVE_LOG_ARCHIVES:-5}

say()  { printf '%s\n' "$*" >&2; }
step() { printf '\n== %s\n' "$*" >&2; }
fail() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }

# ---------------------------------------------------------------------------
# Small pure helpers (unit-tested through the library seam)
# ---------------------------------------------------------------------------
core_venv()   { printf '%s/venv' "$VOXINT_NATIVE_HOME"; }
plist_label() { printf '%s.%s' "$LAUNCHD_PREFIX" "$1"; }
plist_path()  { printf '%s/%s.plist' "$LAUNCH_AGENTS_DIR" "$(plist_label "$1")"; }
# Where releases before the LaunchAgents move rendered the plists (with secrets
# in their env). `up` and `down` delete any left behind.
legacy_plist_path() { printf '%s/run/%s.plist' "$VOXINT_NATIVE_HOME" "$(plist_label "$1")"; }
# The per-service env file the agent's loader reads at every (re)start.
service_env_file() { printf '%s/run/%s.env' "$VOXINT_NATIVE_HOME" "$1"; }
# Maintenance Postgres (restore / upgrade-db) is loaded from here, NOT from
# LaunchAgents, so a restart mid-maintenance never starts it at login.
maintenance_plist_path() { printf '%s/run/%s.maintenance.plist' "$VOXINT_NATIVE_HOME" "$(plist_label "$1")"; }
# Written by `up` after `alembic upgrade head` succeeds: the migration files the
# database was migrated to. The api/worker/beat agents refuse to start when the
# checkout's migration files no longer match it (see AGENT_CORE_LOADER).
migration_stamp() { printf '%s/run/migrated.stamp' "$VOXINT_NATIVE_HOME"; }
migrations_dir() { printf '%s/alembic/versions' "$REPO_ROOT"; }
# Markers for maintenance that must finish before the stack may start again.
upgrade_marker() { printf '%s/.upgrade-in-progress' "$VOXINT_NATIVE_HOME"; }
restore_marker() { printf '%s/.restore-in-progress' "$VOXINT_NATIVE_HOME"; }
service_log() { printf '%s/logs/%s.log' "$VOXINT_NATIVE_HOME" "$1"; }

# Model-service delegation. metal_script is the sibling launcher; models_delegated
# is the pure predicate `up`/`down`/etc. consult before driving it.
metal_script()    { printf '%s/scripts/metal/voxint-metal.sh' "$REPO_ROOT"; }
models_delegated() { [ "${NATIVE_WITH_MODELS:-1}" = 1 ]; }

# --no-models parsing, split into a pure predicate + filter so main can both
# flip the module-level flag and strip the token from the positional args. A
# command substitution runs in a subshell (its global writes are invisible),
# hence the two-function shape rather than one mutating filter.
no_models_flag_present() {
  local a
  for a in "$@"; do [ "x$a" = "x--no-models" ] && return 0; done
  return 1
}
args_without_no_models() {
  local a
  for a in "$@"; do [ "x$a" = "x--no-models" ] || printf '%s\n' "$a"; done
}

# Frontend island build + staging paths (overridable for offline tests).
frontend_dir()     { printf '%s' "$NATIVE_FRONTEND_DIR"; }
app_assets_dir()   { printf '%s' "$NATIVE_APP_ASSETS_DIR"; }
app_manifest_path() { printf '%s/.vite/manifest.json' "$NATIVE_APP_ASSETS_DIR"; }

# RFC-3986 percent-encode $1 for a URI component: keep the unreserved set
# (A-Za-z0-9-._~) verbatim, %-encode every other byte. LC_ALL=C forces byte
# semantics so multibyte UTF-8 encodes per-byte and `%` (0x25) is itself
# encoded to %25 -- there is no separate "encode % first" pass because the
# loop never special-cases an already-present %. Bash 3.2-safe (no ${var//}
# patterns, no ${(q)} -- a while-over-bytes loop). Mirrors urllib.parse.quote(
# s, safe="") used by tools/native_e2e_lifecycle.py; keep the two in lockstep.
percent_encode() {
  local LC_ALL=C string=$1 out= i n c ord
  n=${#string}
  i=0
  while [ "$i" -lt "$n" ]; do
    c=${string:$i:1}
    case $c in
      [A-Za-z0-9._~-]) out=$out$c ;;
      *)
        ord=$(printf '%d' "'$c")
        [ "$ord" -lt 0 ] && ord=$((ord + 256))
        out=$out$(printf '%%%02X' "$ord")
        ;;
    esac
    i=$((i + 1))
  done
  printf '%s' "$out"
}

native_database_url() {
  # Percent-encode the userinfo: the DB password may legitimately contain
  # RFC-3986 reserved characters (@ : / ? # & % + space ...) -- only a newline is
  # rejected upstream (validate_native_inputs) -- and a raw reserved char here
  # would corrupt the URL psycopg/SQLAlchemy parses. The user is already
  # identifier-validated (encoding is a no-op) but encoded too for symmetry.
  printf 'postgresql+psycopg://%s:%s@127.0.0.1:%s/%s' \
    "$(percent_encode "$NATIVE_DB_USER")" "$(percent_encode "$NATIVE_DB_PASSWORD")" \
    "$NATIVE_PG_PORT" "$NATIVE_DB_NAME"
}

native_redis_url() {
  printf 'redis://127.0.0.1:%s/0' "$NATIVE_REDIS_PORT"
}

# 32 bytes of /dev/urandom as 64 hex chars (256 bits). Lifted from
# scripts/install.sh: no openssl/python dependency, hex needs no dotenv
# escaping, and it exceeds the app's 16-char CSRF minimum.
generate_secret() {
  local s
  s=$(od -An -N32 -tx1 /dev/urandom 2>/dev/null | tr -d ' \n') || return 1
  [ "${#s}" -eq 64 ] || return 1
  printf '%s' "$s"
}

# Reject a CR/LF (or the exotic single quote, for the socket path) in a value
# that is otherwise passed through unquoted. $1 = label for the error message,
# $2 = value, $3 = extra reject set ("" or "quote").
_reject_control_chars() {
  case $2 in
    *"$_NL"*|*"$_CR"*) fail "$1 must not contain a newline" ;;
  esac
  if [ "${3:-}" = "quote" ]; then
    case $2 in *"'"*) fail "$1 must not contain a single quote" ;; esac
  fi
}

# Validate the operator-settable VOXINT_NATIVE_* knobs BEFORE they reach a shell
# (pg_ctl -o), superuser SQL identifiers (CREATE ROLE / DROP DATABASE), a launchd
# service env-file line (a newline forges a second KEY=VALUE, e.g. PYTHONPATH), or
# bash arithmetic (log sizes -- bash evaluates command-substitution syntax there).
# These env overrides are the only externally-influenced inputs; state.env is
# script-written at mode 0600 from values that already passed here.
validate_native_inputs() {
  local name val
  # Ports: decimal 1..65535. NATIVE_PG_PORT is interpolated into `pg_ctl -o
  # "... -p $PORT"`, which pg_ctl re-parses through /bin/sh.
  for name in NATIVE_PG_PORT NATIVE_REDIS_PORT NATIVE_API_PORT; do
    eval "val=\$$name"
    case $val in ''|*[!0-9]*) fail "$name must be a decimal port 1..65535 (got: $val)" ;; esac
    { [ "$val" -ge 1 ] && [ "$val" -le 65535 ]; } \
      || fail "$name out of range 1..65535 (got: $val)"
  done
  # DB role/database identifiers: interpolated into superuser SQL. Restrict to a
  # safe identifier grammar so they cannot break out and inject a statement.
  case $NATIVE_DB_USER in
    ''|[!A-Za-z_]*|*[!A-Za-z0-9_]*)
      fail "VOXINT_NATIVE_DB_USER must match [A-Za-z_][A-Za-z0-9_]* (got: $NATIVE_DB_USER)" ;;
  esac
  case $NATIVE_DB_NAME in
    ''|[!A-Za-z_]*|*[!A-Za-z0-9_]*)
      fail "VOXINT_NATIVE_DB_NAME must match [A-Za-z_][A-Za-z0-9_]* (got: $NATIVE_DB_NAME)" ;;
  esac
  # Log-rotation sizes reach `$((max_mb * 1024 * 1024))`; require positive decimals.
  for name in VOXINT_NATIVE_LOG_MAX_MB VOXINT_NATIVE_LOG_ARCHIVES; do
    eval "val=\$$name"
    case $val in ''|*[!0-9]*) fail "$name must be a positive integer (got: $val)" ;; esac
    # Reject 0: a 0 MB threshold rotates on every run and 0 archives keeps none.
    [ "$val" -ge 1 ] || fail "$name must be >= 1 (got: $val)"
  done
  # Values that become service env-file lines or state.env lines: a newline
  # would forge a second record. The DB password is additionally handed to psql
  # as a quoted variable (see ensure_database), so quotes there are safe -- only
  # newlines must be rejected.
  _reject_control_chars VOXINT_NATIVE_HOME "$VOXINT_NATIVE_HOME"
  _reject_control_chars VOXINT_NATIVE_DB_PASSWORD "$NATIVE_DB_PASSWORD"
  _reject_control_chars VOXINT_NATIVE_PASSWORD "$VOXINT_NATIVE_PASSWORD"
  _reject_control_chars VOXINT_NATIVE_CSRF_SECRET "$VOXINT_NATIVE_CSRF_SECRET"
  _reject_control_chars VOXINT_NATIVE_ASR_URL "$NATIVE_ASR_URL"
  _reject_control_chars VOXINT_NATIVE_DIARIZER_URL "$NATIVE_DIARIZER_URL"
  _reject_control_chars VOXINT_NATIVE_EMBEDDER_URL "$NATIVE_EMBEDDER_URL"
  # These also become env-file lines (API_HOST directly; the brew prefix and
  # pg bindir via PATH), so a newline in any of them would forge a second record.
  _reject_control_chars VOXINT_NATIVE_API_HOST "$NATIVE_API_HOST"
  _reject_control_chars VOXINT_NATIVE_BREW_PREFIX "$NATIVE_BREW_PREFIX"
  _reject_control_chars VOXINT_NATIVE_PG_BINDIR "$NATIVE_PG_BINDIR"
  # The old-cluster bindir override (upgrade-db) also reaches PATH/plist-adjacent
  # code paths; validate it here rather than only at its far-off consumption site,
  # so it cannot bypass this gate. Empty by default (only set for a manual upgrade).
  _reject_control_chars VOXINT_NATIVE_OLD_PG_BINDIR "${VOXINT_NATIVE_OLD_PG_BINDIR:-}"
}

# True if something on 127.0.0.1:$1 accepts a TCP connection or leaves it
# hanging. Same watchdog probe as the metal launcher / scripts/install.sh --
# macOS drops the SYN silently on a full accept queue, so a plain /dev/tcp
# probe would hang and then misreport a wedged listener as free.
port_in_use() {
  case $1 in ''|*[!0-9]*) return 1 ;; esac
  (exec 3<>"/dev/tcp/127.0.0.1/$1") >/dev/null 2>&1 &
  local probe_pid=$! probe_tries=0
  while kill -0 "$probe_pid" 2>/dev/null; do
    probe_tries=$((probe_tries + 1))
    if [ "$probe_tries" -ge 20 ]; then
      kill "$probe_pid" 2>/dev/null
      wait "$probe_pid" 2>/dev/null
      return 0
    fi
    sleep 0.1
  done
  wait "$probe_pid"
}

next_free_port() {
  local p=$1
  while port_in_use "$p"; do
    p=$((p + 1))
    [ "$p" -le 65535 ] || { printf '%s' "$1"; return; }
  done
  printf '%s' "$p"
}

# ---------------------------------------------------------------------------
# MEDIA_ROOT resolution. Reuses the metal launcher's dotenv-quote-stripping so
# a native run agrees with whatever the Docker world mounted. Physically
# resolved (pwd -P): APFS /tmp -> /private/tmp symlinks would otherwise break
# the MEDIA_ROOT-relative path contract the worker relies on.
# ---------------------------------------------------------------------------
env_value_from_file() {
  # $1 = KEY, $2 = env file. Last assignment wins (dotenv semantics); trailing
  # CR, surrounding blanks, and ONE matched pair of quotes are stripped.
  local raw
  raw=$(grep -E "^${1}=" "$2" 2>/dev/null | tail -1 | cut -d= -f2-) || raw=""
  raw=${raw%$'\r'}
  raw=${raw#"${raw%%[![:blank:]]*}"}
  raw=${raw%"${raw##*[![:blank:]]}"}
  if [ "${#raw}" -ge 2 ]; then
    case $raw in
      \'*\') raw=${raw#\'}; raw=${raw%\'} ;;
      \"*\") raw=${raw#\"}; raw=${raw%\"} ;;
    esac
  fi
  printf '%s' "$raw"
}

resolve_media_root() {
  # $1 = raw MEDIA_ROOT (relative resolves against the repo root, as compose
  # does). Echoes the physical absolute path; returns 1 if it is not a dir.
  local raw=$1 dir
  case $raw in
    /*) dir=$raw ;;
    *)  dir=$REPO_ROOT/$raw ;;
  esac
  [ -d "$dir" ] || return 1
  (cd "$dir" && pwd -P)
}

resolved_media_root_or_fail() {
  local envf=$REPO_ROOT/.env raw dir resolved
  raw=""
  [ -f "$envf" ] && raw=$(env_value_from_file MEDIA_ROOT "$envf")
  [ -n "$raw" ] || raw=${VOXINT_NATIVE_MEDIA_ROOT:-./media}
  case $raw in /*) dir=$raw ;; *) dir=$REPO_ROOT/$raw ;; esac
  mkdir -p "$dir" 2>/dev/null || true
  resolved=$(resolve_media_root "$raw") \
    || fail "MEDIA_ROOT '$raw' does not resolve to a directory"
  printf '%s' "$resolved"
}

# ---------------------------------------------------------------------------
# Persisted state. setup writes the chosen ports + generated secrets to
# state.env (mode 0600); up/status/doctor/backup load it before doing anything.
# An explicit env override always wins over the persisted value.
# ---------------------------------------------------------------------------
load_state() {
  local sf=$NATIVE_STATE v
  [ -f "$sf" ] || return 0
  if [ -z "$_pg_port_explicit" ]; then
    v=$(env_value_from_file PG_PORT "$sf"); [ -n "$v" ] && NATIVE_PG_PORT=$v
  fi
  if [ -z "$_redis_port_explicit" ]; then
    v=$(env_value_from_file REDIS_PORT "$sf"); [ -n "$v" ] && NATIVE_REDIS_PORT=$v
  fi
  if [ -z "$_api_port_explicit" ]; then
    v=$(env_value_from_file API_PORT "$sf"); [ -n "$v" ] && NATIVE_API_PORT=$v
  fi
  if [ -z "$_db_password_explicit" ]; then
    v=$(env_value_from_file DB_PASSWORD "$sf"); [ -n "$v" ] && NATIVE_DB_PASSWORD=$v
  fi
  v=$(env_value_from_file VOXINT_PASSWORD "$sf"); [ -n "$v" ] && VOXINT_NATIVE_PASSWORD=$v
  v=$(env_value_from_file CSRF_SECRET "$sf"); [ -n "$v" ] && VOXINT_NATIVE_CSRF_SECRET=$v
  # Re-validate: values just loaded from state.env must clear the same gate as
  # env overrides before they reach pg_ctl -o / SQL / a plist (main() validated
  # the pre-load values; a hand-edited state.env would otherwise slip through).
  validate_native_inputs
  return 0
}

write_state_env() {
  # umask 077 -> the temp is 0600 from birth; atomic mv; explicit chmod. Secrets
  # never touch a world-readable inode. Mirrors scripts/install.sh write_env.
  local tmp
  ( umask 077
    tmp=$(mktemp "$VOXINT_NATIVE_HOME/state.env.XXXXXX") || exit 1
    {
      printf '# Written by voxint-native.sh setup -- ports + secrets (mode 0600).\n'
      printf 'PG_PORT=%s\n' "$NATIVE_PG_PORT"
      printf 'REDIS_PORT=%s\n' "$NATIVE_REDIS_PORT"
      printf 'API_PORT=%s\n' "$NATIVE_API_PORT"
      printf 'DB_PASSWORD=%s\n' "$NATIVE_DB_PASSWORD"
      printf 'VOXINT_PASSWORD=%s\n' "$VOXINT_NATIVE_PASSWORD"
      printf 'CSRF_SECRET=%s\n' "$VOXINT_NATIVE_CSRF_SECRET"
    } > "$tmp"
    mv -f "$tmp" "$NATIVE_STATE"
    chmod 600 "$NATIVE_STATE"
  ) || fail "could not write $NATIVE_STATE"
}

# ---------------------------------------------------------------------------
# Per-service argv and environment. ONE assembly point each, used by both the
# launchd env-file writer and `run --foreground`, so the supervised and debug
# paths cannot drift. native_program_args prints one argv element per line;
# native_service_env prints KEY=VALUE lines (datastores carry their config as
# flags and need no baked env). launchd inherits no shell environment.
# ---------------------------------------------------------------------------
native_program_args() {
  local svc=$1 venv
  venv=$(core_venv)
  case $svc in
    # Managed datastores. Bind 127.0.0.1 only; data + socket live under our home.
    postgres) printf '%s\n' "$NATIVE_PG_BINDIR/postgres" \
                "-D" "$NATIVE_PGDATA" "-p" "$NATIVE_PG_PORT" \
                "-k" "$VOXINT_NATIVE_HOME/run" "-c" "listen_addresses=127.0.0.1" ;;
    redis)    printf '%s\n' "$NATIVE_BREW_PREFIX/bin/redis-server" \
                "--port" "$NATIVE_REDIS_PORT" "--bind" "127.0.0.1" \
                "--dir" "$VOXINT_NATIVE_HOME" ;;
    # `voxint serve` reads API_HOST/API_PORT from the env below and calls
    # uvicorn.run("voxint.api.app:app", ...) -- byte-identical to the image CMD.
    api)    printf '%s\n' "$venv/bin/voxint" "serve" ;;
    worker) printf '%s\n' "$venv/bin/celery" "-A" "voxint.worker.app" "worker" "--loglevel=INFO" ;;
    # beat is a dedicated process (not worker --beat), matching compose; its
    # schedule file must sit on a writable path we own.
    beat)   printf '%s\n' "$venv/bin/celery" "-A" "voxint.worker.app" "beat" "--loglevel=INFO" \
              "-s" "$VOXINT_NATIVE_HOME/celerybeat-schedule" ;;
    *) return 1 ;;
  esac
}

native_service_env() {
  local svc=$1 media_root=$2
  case $svc in
    postgres)
      # macOS launchd inherits no locale; without a valid LC_ALL the postmaster
      # "becomes multithreaded during startup" and dies (a known Darwin trap).
      # Match the cluster's initdb --locale=C.
      printf 'LC_ALL=C\n'
      printf 'LANG=C\n'
      return 0
      ;;
    redis) return 0 ;;
    api|worker|beat) : ;;
    *) return 1 ;;
  esac
  # MEDIA_ROOT is resolved from a dotenv value / directory name, so guard it here
  # (the last serialized value not already checked in validate_native_inputs): a
  # newline would forge a second env-file line.
  _reject_control_chars MEDIA_ROOT "$media_root"
  printf 'DATABASE_URL=%s\n' "$(native_database_url)"
  printf 'REDIS_URL=%s\n' "$(native_redis_url)"
  printf 'MEDIA_ROOT=%s\n' "$media_root"
  # api/worker reach the model services at these URLs (loopback + the metal
  # launcher's ports by default; overridable for models on other hardware).
  # COMPUTE_TIER=metal picks the timing profile the Apple-Silicon tier was tuned
  # for.
  printf 'ASR_URL=%s\n' "$NATIVE_ASR_URL"
  printf 'DIARIZER_URL=%s\n' "$NATIVE_DIARIZER_URL"
  printf 'EMBEDDER_URL=%s\n' "$NATIVE_EMBEDDER_URL"
  printf 'COMPUTE_TIER=metal\n'
  # Install-kind marker for the settings status page (#317). Env files are
  # rewritten on every `up` (bootstrap_service), so existing installs pick
  # this up on their next start with no migration step.
  printf 'VOXINT_INSTALL_KIND=native\n'
  printf 'PYTHONUNBUFFERED=1\n'
  # Transcript semantic-search MiniLM weights: the embedder resolves these with
  # raw os.getenv, so the supervised processes need them in-env (not just .env).
  # Guard against a newline forging a second env-file line (as MEDIA_ROOT is).
  _reject_control_chars VOXINT_MINILM_ONNX_PATH "$NATIVE_MINILM_ONNX_PATH"
  _reject_control_chars VOXINT_MINILM_TOKENIZER_PATH "$NATIVE_MINILM_TOKENIZER_PATH"
  printf 'VOXINT_MINILM_ONNX_PATH=%s\n' "$NATIVE_MINILM_ONNX_PATH"
  printf 'VOXINT_MINILM_TOKENIZER_PATH=%s\n' "$NATIVE_MINILM_TOKENIZER_PATH"
  # venv/bin first, then Homebrew (ffmpeg/ffprobe), then the system dirs.
  printf 'PATH=%s/bin:%s/bin:/usr/bin:/bin:/usr/sbin:/sbin\n' \
    "$(core_venv)" "$NATIVE_BREW_PREFIX"
  # Secrets are threaded through only when provided. Emitting an empty value
  # would override the app default with a weaker one.
  [ -n "$VOXINT_NATIVE_PASSWORD" ] \
    && printf 'VOXINT_PASSWORD=%s\n' "$VOXINT_NATIVE_PASSWORD"
  [ -n "$VOXINT_NATIVE_CSRF_SECRET" ] \
    && printf 'CSRF_SECRET=%s\n' "$VOXINT_NATIVE_CSRF_SECRET"
  case $svc in
    api)
      printf 'API_HOST=%s\n' "$NATIVE_API_HOST"
      printf 'API_PORT=%s\n' "$NATIVE_API_PORT"
      ;;
  esac
}

# ---------------------------------------------------------------------------
# launchd plist generation. KeepAlive/SuccessfulExit=false restarts crashed
# services but lets `down` (bootout) and clean exits stay down -- the native
# analogue of the containers' contract-tested `restart: unless-stopped`.
#
# The plist carries no environment of its own. DATABASE_URL (with the DB
# password), VOXINT_PASSWORD and CSRF_SECRET would otherwise sit in a file under
# ~/Library/LaunchAgents, where backups and other tools read freely. Instead
# each job starts through AGENT_ENV_LOADER: /bin/sh reads run/<svc>.env (0600,
# one KEY=VALUE per line, written by write_service_env_file) and execs the real
# program, so launchd still supervises the service's own PID.
# ---------------------------------------------------------------------------
# $0 = the env file, "$@" = the service argv. `read -r` + `export "$l"` take
# each line literally (no quote, `$` or backslash processing); a missing env
# file fails the redirect, so the job exits non-zero and KeepAlive retries.
# shellcheck disable=SC2016
AGENT_ENV_LOADER='while IFS= read -r l || [ -n "$l" ]; do [ -z "$l" ] || export "$l"; done < "$0" && exec "$@"'
# api/worker/beat run the checkout's code (editable install), so after a
# `git pull` without `up` a login start would run new code against the old
# schema. This loader first compares the checkout's migration files ($2, listed
# exactly as migration_fingerprint does) with the stamp `up` wrote after
# migrating ($1). On a mismatch it logs one plain line and exits 78; KeepAlive
# retries every ~10s until `up` migrates and rewrites the stamp. $0 = env file.
# shellcheck disable=SC2016
#
# The listing and the comparison are ONE pair of shell strings, used verbatim by
# this loader, by migration_fingerprint (what `up` stamps) and by
# migrations_current (what status/doctor check), so the three cannot diverge.
# $1 = stamp file, $2 = migrations dir in both.
# shellcheck disable=SC2016
MIGRATION_LIST_SH='cd "$2" 2>/dev/null && LC_ALL=C ls -1 -- *.py 2>/dev/null'
# shellcheck disable=SC2016
MIGRATION_CHECK_SH='m=$('"$MIGRATION_LIST_SH"'); [ -n "$m" ] && [ "$m" = "$(cat "$1" 2>/dev/null)" ]'
# shellcheck disable=SC2016
AGENT_CORE_LOADER='if ! { '"$MIGRATION_CHECK_SH"'; }; then echo "voxint: not starting: this checkout has database changes that have not been applied yet (for example after git pull). Run: scripts/native/voxint-native.sh up" >&2; exit 78; fi; e=$0; shift 2; while IFS= read -r l || [ -n "$l" ]; do [ -z "$l" ] || export "$l"; done < "$e" && exec "$@"'

# The migration files the checkout carries, one per line, C-sorted. The SAME
# listing AGENT_CORE_LOADER computes, so the stamp and the check cannot drift.
migration_fingerprint() {
  /bin/sh -c "$MIGRATION_LIST_SH" voxint-migrations "$(migration_stamp)" "$(migrations_dir)"
}

# True when the stamp `up` wrote matches the checkout's migrations: exactly the
# test AGENT_CORE_LOADER runs before api/worker/beat start.
migrations_current() {
  /bin/sh -c "$MIGRATION_CHECK_SH" voxint-migrations "$(migration_stamp)" "$(migrations_dir)"
}

write_migration_stamp() {
  local fp out
  out=$(migration_stamp)
  fp=$(migration_fingerprint) || fp=""
  [ -n "$fp" ] || fail "no migration files under $(migrations_dir) -- is this a Voxint checkout?"
  mkdir -p "$(dirname "$out")"
  if ! { printf '%s\n' "$fp" > "$out.tmp.$$" && mv -f "$out.tmp.$$" "$out"; }; then
    fail "could not write $out"
  fi
}

xml_escape() {
  printf '%s' "$1" | sed -e 's/&/\&amp;/g' -e 's/</\&lt;/g' -e 's/>/\&gt;/g'
}

write_service_env_file() {
  # $1 = service, $2 = resolved MEDIA_ROOT. Atomic + 0600 from creation (umask
  # in a subshell), like write_state_env: the file holds the service secrets.
  local svc=$1 media_root=$2 out block
  out=$(service_env_file "$svc")
  # Captured OUTSIDE the write: a native_service_env failure (a control char in
  # MEDIA_ROOT) aborts here under set -e instead of leaving a partial file.
  block=$(native_service_env "$svc" "$media_root")
  mkdir -p "$(dirname "$out")"
  (
    umask 077
    tmp=$out.tmp.$$
    if [ -n "$block" ]; then printf '%s\n' "$block"; fi > "$tmp"
    mv -f "$tmp" "$out"
    chmod 600 "$out"
  ) || fail "could not write $out"
}

render_plist() {
  # $1 = service, $2 = output path. The env lives in service_env_file (see above).
  local svc=$1 out=$2 args_block arg
  # Captured OUTSIDE the output block: a failure inside the while-subshell pipe
  # below would be swallowed and ship a partial plist; here it aborts under set -e.
  args_block=$(native_program_args "$svc")
  {
    printf '<?xml version="1.0" encoding="UTF-8"?>\n'
    printf '<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">\n'
    printf '<!-- %s. Written by "up", removed by "down". -->\n' "$AGENT_MARKER"
    printf '<plist version="1.0">\n<dict>\n'
    printf '  <key>Label</key><string>%s</string>\n' "$(plist_label "$svc")"
    printf '  <key>ProgramArguments</key>\n  <array>\n'
    printf '    <string>/bin/sh</string>\n'
    printf '    <string>-c</string>\n'
    case $svc in
      api|worker|beat)
        printf '    <string>%s</string>\n' "$(xml_escape "$AGENT_CORE_LOADER")"
        printf '    <string>%s</string>\n' "$(xml_escape "$(service_env_file "$svc")")"
        printf '    <string>%s</string>\n' "$(xml_escape "$(migration_stamp)")"
        printf '    <string>%s</string>\n' "$(xml_escape "$(migrations_dir)")"
        ;;
      *)
        printf '    <string>%s</string>\n' "$(xml_escape "$AGENT_ENV_LOADER")"
        printf '    <string>%s</string>\n' "$(xml_escape "$(service_env_file "$svc")")"
        ;;
    esac
    printf '%s\n' "$args_block" | while IFS= read -r arg; do
      printf '    <string>%s</string>\n' "$(xml_escape "$arg")"
    done
    printf '  </array>\n'
    printf '  <key>WorkingDirectory</key><string>%s</string>\n' \
      "$(xml_escape "$REPO_ROOT")"
    printf '  <key>RunAtLoad</key><true/>\n'
    printf '  <key>KeepAlive</key>\n  <dict>\n'
    printf '    <key>SuccessfulExit</key><false/>\n'
    printf '  </dict>\n'
    printf '  <key>StandardOutPath</key><string>%s</string>\n' \
      "$(xml_escape "$(service_log "$svc")")"
    printf '  <key>StandardErrorPath</key><string>%s</string>\n' \
      "$(xml_escape "$(service_log "$svc")")"
    printf '</dict>\n</plist>\n'
  } > "$out"
  # No secrets inside any more, but keep the 0600 the launcher has always used.
  chmod 600 "$out" || fail "could not secure $out"
}

# ---------------------------------------------------------------------------
# launchd agent install / removal. One code path for every job this launcher
# owns (datastores, core services, the rotation job), so `up` is idempotent
# (re-render, bootout, bootstrap: a label is loaded at most once) and `down`
# leaves nothing behind that would start again at the next login.
# ---------------------------------------------------------------------------
agent_bootout() {
  # $1 = label. bootout returns BEFORE the job is fully gone (an immediate
  # bootstrap races it and fails with EIO), so wait (bounded, ~10s) until
  # `launchctl print` stops finding it. Returns 0 if it was loaded and is now
  # gone, 1 if it was not loaded, 2 if it is still loaded after the wait.
  local label=$1 was=1 i=0
  launchctl bootout "gui/$(id -u)/$label" >/dev/null 2>&1 && was=0
  while launchctl print "gui/$(id -u)/$label" >/dev/null 2>&1; do
    i=$((i + 1))
    [ "$i" -le 50 ] || return 2
    sleep 0.2
  done
  return "$was"
}

agent_install() {
  # $1 = service, $2 = its rendered plist (default: the LaunchAgents path).
  # (Re)load it: bootout + bounded wait + bootstrap.
  local svc=$1 plist=${2:-} label rc=0
  [ -n "$plist" ] || plist=$(plist_path "$svc")
  label=$(plist_label "$svc")
  plutil -lint -s "$plist" || fail "generated plist failed plutil lint: $plist"
  agent_bootout "$label" || rc=$?
  [ "$rc" -ne 2 ] || fail "$label did not unload within 10s (launchctl bootout race)"
  if ! launchctl bootstrap "gui/$(id -u)" "$plist"; then
    if label_disabled "$label" "$(launchd_disabled_overrides)"; then
      fail "macOS has $label switched off, so it cannot start. Turn it back on with: launchctl enable gui/$(id -u)/$label -- then run: $0 up"
    fi
    fail "launchctl bootstrap failed for $label (see $(service_log "$svc")). If you switched a Voxint background item (shown as \"sh\") off under System Settings > General > Login Items, switch it back on and run: $0 up"
  fi
}

agent_remove() {
  # $1 = service. Stop it, then delete its agent plist, env file, maintenance
  # plist and any pre-move plist, so nothing brings it back at the next login.
  # Same return codes as agent_bootout. On a timeout (2) the files are KEPT: the
  # job is still loaded, and the caller reports it and returns non-zero.
  local svc=$1 rc=0
  agent_bootout "$(plist_label "$svc")" || rc=$?
  [ "$rc" -ne 2 ] || return 2
  rm -f "$(plist_path "$svc")" "$(service_env_file "$svc")" \
    "$(legacy_plist_path "$svc")" "$(maintenance_plist_path "$svc")"
  return "$rc"
}

remove_legacy_plists() {
  # Pre-move plists under run/ hold DATABASE_URL, VOXINT_PASSWORD and
  # CSRF_SECRET inline. Delete them first thing in `up` and `down`, before any
  # step that can fail. (Their jobs, if loaded, share our labels, so the normal
  # bootout by label still unloads them.)
  local svc
  for svc in $NATIVE_DATASTORES $NATIVE_SERVICES logrotate; do
    rm -f "$(legacy_plist_path "$svc")"
  done
}

stale_agent_files() {
  # Print the com.voxint.native.*.plist files in LAUNCH_AGENTS_DIR that this
  # launcher wrote (they carry AGENT_MARKER) but whose service is not in "$@"
  # (the services the caller is about to run), e.g. the datastore agents left
  # from a managed cluster that no longer exists. One path per line.
  local f name svc keep
  for f in "$LAUNCH_AGENTS_DIR/$LAUNCHD_PREFIX".*.plist; do
    [ -f "$f" ] || continue
    grep -qF "$AGENT_MARKER" "$f" 2>/dev/null || continue
    name=${f##*/}
    name=${name%.plist}
    name=${name#"$LAUNCHD_PREFIX".}
    keep=0
    for svc in "$@"; do
      [ "$svc" = "$name" ] && keep=1
    done
    [ "$keep" = 1 ] || printf '%s\n' "$f"
  done
}

remove_stale_agents() {
  # "$@" = the services to keep. Unload and delete every other agent we own.
  # A job that does not unload within ~10s keeps its file (it is still
  # running); the rest are still processed, and the return is non-zero.
  local f name list rc=0 brc
  list=$(stale_agent_files "$@")
  [ -n "$list" ] || return 0
  while IFS= read -r f; do
    name=${f##*/}
    name=${name%.plist}
    brc=0
    agent_bootout "$name" || brc=$?
    if [ "$brc" -eq 2 ]; then
      say "  stale agent $name did not unload within 10s; left $f in place"
      rc=1
    else
      rm -f "$f"
      say "  removed stale agent $name"
    fi
  done <<STALE
$list
STALE
  return "$rc"
}

# Is $1 (a label) switched off in launchd's per-user override database? $2 =
# the captured `launchctl print-disabled gui/<uid>` output. Recent macOS prints
# `"label" => disabled`, older releases `"label" => true`. A disabled agent is
# not started at login (and `launchctl bootstrap` refuses it).
label_disabled() {
  # A glob match, not `printf | grep -q`: under pipefail grep -q's early exit
  # can SIGPIPE the printf and turn a match into a false "not disabled".
  local label=$1 out=$2
  case $out in
    *"\"$label\" => disabled"* | *"\"$label\" => true"*) return 0 ;;
  esac
  return 1
}

restart_state() {
  # Will these services start again after a restart? $1 = the captured
  # `launchctl print-disabled gui/<uid>` output, then the services. Prints one
  # line: `ok`, `none` (no agent installed), `missing <svc>...`, `noenv
  # <svc>...` (agent present, env file gone: every start would fail),
  # `unmigrated <svc>...` (api/worker/beat would refuse to start: the checkout's
  # migrations differ from what `up` applied) or `disabled <svc>...`. Pure
  # apart from the file checks, for the tests.
  local disabled_out=$1 svc missing="" noenv="" unmigrated="" disabled="" present=0 current=""
  shift
  for svc in "$@"; do
    if [ -f "$(plist_path "$svc")" ]; then
      present=$((present + 1))
      [ -r "$(service_env_file "$svc")" ] || noenv="$noenv $svc"
      case $svc in
        api|worker|beat)
          if [ -z "$current" ]; then
            if migrations_current; then current=yes; else current=no; fi
          fi
          [ "$current" = yes ] || unmigrated="$unmigrated $svc"
          ;;
      esac
      label_disabled "$(plist_label "$svc")" "$disabled_out" && disabled="$disabled $svc"
    else
      missing="$missing $svc"
    fi
  done
  if [ "$present" -eq 0 ]; then
    printf 'none\n'
  elif [ -n "$missing" ]; then
    printf 'missing%s\n' "$missing"
  elif [ -n "$noenv" ]; then
    printf 'noenv%s\n' "$noenv"
  elif [ -n "$unmigrated" ]; then
    printf 'unmigrated%s\n' "$unmigrated"
  elif [ -n "$disabled" ]; then
    printf 'disabled%s\n' "$disabled"
  else
    printf 'ok\n'
  fi
}

restart_message() {
  # $1 = restart_state output, $2 = `operator` when Postgres and Redis are the
  # operator's own (no managed cluster). One or two plain sentences.
  local state=$1 mode=${2:-} svc fix=""
  case $state in
    ok)
      if [ "$mode" = operator ]; then
        printf 'The Voxint services will start again on their own after a restart, once you log in to this Mac. Your own Postgres and Redis are not managed by Voxint: they must also be running by then, or Voxint cannot work.'
      else
        printf 'Voxint will start again on its own after a restart, once you log in to this Mac.'
      fi ;;
    unmigrated\ *)
      printf 'Voxint will not fully start after a restart:%s will refuse to start, because this checkout has database changes that have not been applied yet (for example after git pull). Run: scripts/native/voxint-native.sh up' \
        "${state#unmigrated}" ;;
    noenv\ *)
      printf 'Voxint will not start after a restart: the settings file for%s is missing from %s/run. Run: %s up' \
        "${state#noenv}" "$VOXINT_NATIVE_HOME" "$0" ;;
    none)
      printf 'Voxint will not start after a restart: it is not set up as a login service. Run: %s up' "$0" ;;
    missing\ *)
      printf 'Voxint will not fully start after a restart: no login agent for%s. Run: %s up' \
        "${state#missing}" "$0" ;;
    disabled\ *)
      for svc in ${state#disabled }; do
        fix="$fix launchctl enable gui/$(id -u)/$(plist_label "$svc");"
      done
      printf 'Voxint will not fully start after a restart: macOS has%s switched off. Turn them back on with:%s then run: %s up' \
        "${state#disabled}" "$fix" "$0" ;;
    *) printf 'Cannot tell whether Voxint will start after a restart (%s).' "$state" ;;
  esac
}

# launchd's per-user enable/disable overrides, for label_disabled. Empty when
# launchctl is unavailable or refuses (never fatal: status/doctor only read it).
launchd_disabled_overrides() {
  launchctl print-disabled "gui/$(id -u)" 2>/dev/null || true
}

# `operator` when the datastores are the operator's own, for restart_message.
restart_mode() { managed_cluster || printf 'operator'; }

# A maintenance run that did not finish (a crash or restart part-way through
# upgrade-db or restore --fresh) leaves its marker. Prints a plain explanation
# and returns 0 when one is present, so `up` refuses and `doctor` reports it
# instead of starting the app against a half-built database.
unfinished_maintenance() {
  local m
  if [ -f "$(upgrade_marker)" ]; then
    m=$(cat "$(upgrade_marker)" 2>/dev/null || true)
    printf 'an upgrade-db run did not finish, so the database at %s may be incomplete. Your pre-upgrade data is kept at %s. Restore it with: %s upgrade-db --rollback' \
      "$NATIVE_PGDATA" "${m:-a pgdata.pg<old>-<stamp> folder next to it}" "$0"
    return 0
  fi
  if [ -f "$(restore_marker)" ]; then
    m=$(cat "$(restore_marker)" 2>/dev/null || true)
    printf 'a restore --fresh did not finish, so the database may be empty or incomplete. Retry it with: %s restore --fresh %s (the safety backup it took first is in %s/backups/). Delete %s only if you accept the database as it is.' \
      "$0" "${m:-<dump-file>}" "$VOXINT_NATIVE_HOME" "$(restore_marker)"
    return 0
  fi
  return 1
}

# The services `up` puts under launchd for the current install mode.
expected_agent_services() {
  if managed_cluster; then
    printf '%s %s' "$NATIVE_DATASTORES" "$NATIVE_SERVICES"
  else
    printf '%s' "$NATIVE_SERVICES"
  fi
}

# ---------------------------------------------------------------------------
# Model-service delegation. The metal launcher owns whisper/pyannote/titanet
# under com.voxint.metal.*; we drive it with the bare subcommand so a single
# native command controls the whole preview. MEDIA_ROOT agreement is by
# construction: both launchers read $REPO_ROOT/.env's MEDIA_ROOT and resolve it
# against $REPO_ROOT with `pwd -P`, so they land on the identical physical dir.
# (Metal's `up` REQUIRES that .env; native's own MEDIA_ROOT falls back to
# ./media, so without an .env the delegated model `up` fails with metal's own
# clear message while the core stack stays up -- an honest, non-fatal outcome.)
# ---------------------------------------------------------------------------
delegate_metal() {
  local cmd=$1 ms
  models_delegated || { say "  --no-models: leaving the model services to you ('$cmd' skipped)"; return 0; }
  ms=$(metal_script)
  # Test presence, not the executable bit, and invoke via `bash` (as the
  # logrotate plist does): a checkout that lost the +x bit (zip export,
  # core.fileMode=false) still has a runnable script. A genuinely absent
  # launcher when models WERE meant to be managed is a failure, not a skip.
  if [ ! -f "$ms" ]; then
    say "  model launcher not found at $ms -- cannot manage the model services"
    return 1
  fi
  step "Model services -> voxint-metal.sh $cmd"
  bash "$ms" "$cmd"
}

# ---------------------------------------------------------------------------
# Review-console islands. The api serves the Vite build (base=/static/app/,
# manifest at .vite/manifest.json) from _APP_ASSETS_DIR. `setup` stages them one
# of two ways, so Node is only needed when it has to be:
#   1. Prebuilt, from the published voxint wheel. When this checkout's frontend/
#      tree is identical to the release tag for its version (v$(checkout_version)),
#      a local build would compile the same sources, so setup copies the files the
#      PyPI wheel ships instead. No Node.
#   2. Built from source (npm ci && npm run build), for a checkout whose
#      frontend/ differs from that release (development), or when the wheel
#      cannot be fetched. Needs Node 22.
# Without either, setup still completes and says why the console will not hydrate.
# ---------------------------------------------------------------------------
# Check that a Vite manifest ($1) parses and that every file it names (each
# entry's `file`, `css` and `assets`) exists under $2. Prints the problem and
# returns non-zero otherwise. Uses the core venv's Python (setup creates it
# before the console step); paths that are absolute or climb out with `..` are
# rejected.
console_manifest_complete() {
  local manifest=$1 root=$2 py
  py=$(core_venv)/bin/python
  [ -x "$py" ] || { say "  cannot check the console: no Python at $py (run: $0 setup)"; return 1; }
  "$py" -I -c '
import json, os, sys
manifest, root = sys.argv[1], sys.argv[2]
try:
    with open(manifest, encoding="utf-8") as fh:
        data = json.load(fh)
except (OSError, ValueError) as exc:
    sys.exit(f"  console manifest unreadable: {exc}")
if not isinstance(data, dict) or not data:
    sys.exit("  console manifest is empty")
missing = []
for entry in data.values():
    if not isinstance(entry, dict):
        sys.exit("  console manifest has a malformed entry")
    names = [entry.get("file")] + list(entry.get("css", [])) + list(entry.get("assets", []))
    for name in names:
        if not isinstance(name, str) or not name or name.startswith("/") or ".." in name.split("/"):
            sys.exit(f"  console manifest names an unsafe path: {name!r}")
        if not os.path.isfile(os.path.join(root, name)):
            missing.append(name)
if missing:
    sys.exit("  console files missing: " + ", ".join(sorted(set(missing))[:5]))
' "$manifest" "$root" >&2
}

stage_console_assets() {
  # $1 = a directory holding a built console (.vite/manifest.json plus the
  # hashed bundles it names). Copies it into the api's asset dir so the live
  # console is never left half-updated:
  #   1. validate the new build (manifest parses, every bundle it names exists);
  #   2. copy everything EXCEPT the manifest (hashed names, so nothing the
  #      running console uses is overwritten with different content);
  #   3. re-check the new manifest against the asset dir;
  #   4. swap the manifest in last, by an atomic rename.
  # A failure at any step returns non-zero with the previous manifest, and so
  # the previous console, untouched. Old fingerprinted bundles are never
  # deleted (a still-running api may reference them); the tracked .gitkeep is
  # left alone.
  local src=$1 app e name
  app=$(app_assets_dir)
  if [ ! -f "$src/.vite/manifest.json" ]; then
    say "  no built console at $src (missing .vite/manifest.json)"
    return 1
  fi
  console_manifest_complete "$src/.vite/manifest.json" "$src" || return 1
  mkdir -p "$app/.vite" || return 1
  for e in "$src"/* "$src"/.[!.]*; do
    [ -e "$e" ] || continue
    name=${e##*/}
    [ "$name" = .vite ] && continue
    cp -R "$e" "$app"/ || { say "  copying $name into $app failed; the previous console is unchanged"; return 1; }
  done
  for e in "$src"/.vite/*; do
    [ -e "$e" ] || continue
    [ "${e##*/}" = manifest.json ] && continue
    cp -R "$e" "$app/.vite"/ || { say "  copying ${e##*/} into $app/.vite failed; the previous console is unchanged"; return 1; }
  done
  console_manifest_complete "$src/.vite/manifest.json" "$app" || {
    say "  the copied console is incomplete; the previous console is unchanged"
    return 1
  }
  if ! { cp "$src/.vite/manifest.json" "$app/.vite/.manifest.json.tmp.$$" \
      && mv -f "$app/.vite/.manifest.json.tmp.$$" "$app/.vite/manifest.json"; }; then
    rm -f "$app/.vite/.manifest.json.tmp.$$"
    say "  could not swap in the new console manifest; the previous console is unchanged"
    return 1
  fi
}

stage_frontend_dist() { stage_console_assets "$(frontend_dir)/dist"; }

# The voxint version this checkout declares (pyproject.toml [project] version;
# a contract test keeps it equal to __version__). Non-zero with no output if
# it cannot be read.
checkout_version() {
  local repo=${1:-$REPO_ROOT} v
  v=$(sed -n -E 's/^version = "([0-9][0-9A-Za-z.+-]*)"$/\1/p' "$repo/pyproject.toml" 2>/dev/null \
    | head -1 || true)
  [ -n "$v" ] || return 1
  printf '%s\n' "$v"
}

# True when $1's frontend/ (tracked, modified and untracked-but-not-ignored
# files alike) is identical to the tree at tag v$2. A shallow clone without the
# tag, or no git at all, is "not identical": the caller then builds from source.
frontend_matches_release() {
  local repo=$1 version=$2 dirty
  command -v git >/dev/null 2>&1 || return 1
  git -C "$repo" rev-parse -q --verify "refs/tags/v$version^{commit}" >/dev/null 2>&1 \
    || return 1
  git -C "$repo" diff --quiet "v$version" -- frontend >/dev/null 2>&1 || return 1
  dirty=$(git -C "$repo" status --porcelain --untracked-files=normal -- frontend 2>/dev/null) \
    || return 1
  [ -z "$dirty" ] || return 1
  # Vite also reads git-ignored env files (.env.local, .env.production.local)
  # from frontend/. A checkout carrying one may build a different console.
  dirty=$(git -C "$repo" ls-files --others --ignored --exclude-standard -- 'frontend/.env*' 2>/dev/null) \
    || return 1
  [ -z "$dirty" ]
}

release_console_cache() { printf '%s/cache/console-%s' "$VOXINT_NATIVE_HOME" "$1"; }

# The only index the release console is fetched from.
RELEASE_CONSOLE_INDEX=https://pypi.org/simple

stage_release_console() {
  # $1 = version. Fetch exactly voxint==$1 from PyPI into a scratch dir under
  # our home and stage the console files it ships. Returns non-zero, with the
  # reason on stderr, if the wheel cannot be fetched or carries no console.
  #
  # The fetch is pinned to PyPI: --no-config ignores uv.toml / pyproject uv
  # settings, the UV_* index variables are unset (uv honours them even with
  # --no-config), --default-index names PyPI and nothing else, --only-binary
  # refuses an sdist build, --no-deps pulls nothing else and --no-cache skips
  # any previously cached copy. The wheel's integrity rests on PyPI over HTTPS,
  # the same trust as `pip install voxint`: the release publishes no separate
  # checksum to compare against (docs/native-macos-preview.md).
  local version=$1 dest src
  dest=$(release_console_cache "$version")
  rm -rf "$dest"
  mkdir -p "$dest"
  if ! env -u UV_INDEX -u UV_INDEX_URL -u UV_EXTRA_INDEX_URL -u UV_DEFAULT_INDEX \
      -u UV_FIND_LINKS -u UV_NO_INDEX -u UV_INDEX_STRATEGY -u UV_CONFIG_FILE \
      uv pip install --quiet --no-config --no-cache \
      --default-index "$RELEASE_CONSOLE_INDEX" --index-strategy first-index \
      --no-deps --only-binary :all: \
      --python "$(core_venv)/bin/python" --target "$dest" "voxint==$version" >&2; then
    say "  could not download the voxint $version wheel from PyPI"
    rm -rf "$dest"
    return 1
  fi
  src=$dest/voxint/api/static/app
  if [ ! -f "$src/.vite/manifest.json" ]; then
    say "  the voxint $version wheel has no prebuilt console ($src/.vite/manifest.json missing)"
    rm -rf "$dest"
    return 1
  fi
  if ! stage_console_assets "$src"; then
    rm -rf "$dest"
    return 1
  fi
  rm -rf "$dest"
}

console_source_stamp() { printf '%s/.console-source' "$VOXINT_NATIVE_HOME"; }

build_frontend() {
  # Build the console from this checkout's frontend/ with Node and stage it.
  # Returns 0 having staged it, 3 when it cannot run here (no frontend/ or no
  # Node; the reason is printed), 4 when staging the build failed (previous
  # console untouched), or fails on a broken build.
  local fe
  fe=$(frontend_dir)
  if [ ! -d "$fe" ]; then
    say "  no frontend/ directory at $fe -- skipping island build"
    return 3
  fi
  if ! command -v npm >/dev/null 2>&1 || ! command -v node >/dev/null 2>&1; then
    say "  node/npm not found -- cannot build the console from $fe"
    return 3
  fi
  say "  npm ci && npm run build in $fe"
  ( cd "$fe" && npm ci >&2 && npm run build >&2 ) || fail "frontend build failed"
  stage_frontend_dist || return 4
}

install_console() {
  # The `setup` step. Always returns 0: a missing console is reported, not
  # fatal, so the rest of the install still completes (as before).
  local version="" app rc=0
  app=$(app_assets_dir)
  version=$(checkout_version) || version=""
  if [ -n "$version" ] && frontend_matches_release "$REPO_ROOT" "$version"; then
    say "  this checkout's console code matches release v$version:"
    say "  staging the prebuilt console from the voxint $version wheel (Node not needed)"
    if stage_release_console "$version"; then
      printf 'release %s\n' "$version" > "$(console_source_stamp)"
      git -C "$REPO_ROOT" rev-parse HEAD > "$VOXINT_NATIVE_HOME/.setup-head-stamp" 2>/dev/null || true
      say "  islands staged -> $app"
      return 0
    fi
    say "  falling back to building the console from source"
  elif [ -n "$version" ]; then
    say "  this checkout's console code differs from release v$version (or that tag is"
    say "  not in this clone), so it is built from source"
  fi
  build_frontend || rc=$?
  if [ "$rc" -eq 0 ]; then
    printf 'checkout\n' > "$(console_source_stamp)"
    git -C "$REPO_ROOT" rev-parse HEAD > "$VOXINT_NATIVE_HOME/.setup-head-stamp" 2>/dev/null || true
    say "  islands staged -> $app"
    return 0
  fi
  if [ "$rc" -eq 4 ]; then
    say "  The console could not be staged (see above); any console staged before is unchanged."
    say "  Fix the problem shown and re-run setup."
    return 0
  fi
  say "  The review console will not load until its islands are staged. Either check"
  say "  out a release (git checkout v<version>, then re-run setup; no Node needed) or"
  say "  install Node 22 and re-run setup (see docs/native-macos-preview.md)."
  return 0
}

# ---------------------------------------------------------------------------
# Log rotation. launchd opened each service's StandardOutPath fd ONCE at
# bootstrap, so an mv-style rotation would leave the running service writing
# into the archive's inode. copytruncate (cp then truncate the live inode)
# matches that fd reality; the handful of bytes written between the cp and the
# truncate are accepted losses for single-operator stdout logs. Lifted from the
# metal launcher, which supervises its services the same way.
# ---------------------------------------------------------------------------
rotate_log_file() {
  # $1 = live log path, $2 = max size in MB, $3 = newest archives to keep.
  local log=$1 max_mb=$2 keep=$3 size stamp archive
  [ -f "$log" ] || return 0
  size=$(wc -c < "$log")
  [ "$size" -ge $((max_mb * 1024 * 1024)) ] || return 0
  stamp=$(date +%Y-%m-%d-%H-%M-%S)
  archive=${log%.log}_$stamp.log
  cp "$log" "$archive" || return 1
  # Guard the truncate: rotate_log_file runs on the left of `||` (cmd_rotate_logs),
  # which disables errexit inside it, so a failed `: > "$log"` (e.g. a read-only
  # log) would otherwise be masked and the log would grow unbounded while we
  # claim success.
  : > "$log" || return 1
  say "rotated $(basename "$log") ($size bytes) -> $(basename "$archive")"
  prune_log_archives "$log" "$keep"
}

prune_log_archives() {
  # $1 = live log path, $2 = newest archives to keep. The timestamp format sorts
  # lexicographically == chronologically, so `sort -r | tail +N` drops the
  # oldest. macOS head has no negative -n; tail -n +K is POSIX on both platforms.
  local log=$1 keep=$2 dir base old
  dir=$(dirname "$log")
  base=$(basename "$log" .log)
  # Under `set -o pipefail` a benign mid-pipe non-zero would surface as the
  # pipeline's status: `grep -E` exits 1 when nothing matches (a logs dir with
  # no rotated archives yet) and `ls` on a missing dir exits non-zero. Neither
  # is an error here -- "nothing to prune" is success -- so tolerate it with
  # `|| true` rather than letting it falsely fail rotation (cmd_rotate_logs rc).
  ls -1 "$dir" 2>/dev/null \
    | grep -E "^${base}_[0-9]{4}-[0-9]{2}-[0-9]{2}-[0-9]{2}-[0-9]{2}-[0-9]{2}\.log$" \
    | sort -r | tail -n +$((keep + 1)) | while IFS= read -r old; do
      rm -f "$dir/$old"
    done || true
}

cmd_rotate_logs() {
  # Rotates every service log AND the rotation job's own log.
  local svc rc=0
  mkdir -p "$VOXINT_NATIVE_HOME/logs"
  for svc in $NATIVE_DATASTORES $NATIVE_SERVICES logrotate; do
    rotate_log_file "$(service_log "$svc")" \
      "$VOXINT_NATIVE_LOG_MAX_MB" "$VOXINT_NATIVE_LOG_ARCHIVES" || rc=1
  done
  return $rc
}

render_logrotate_plist() {
  # $1 = output path. Daily one-shot (03:17 -- an arbitrary quiet minute, off the
  # exact hour where periodic jobs pile up); launchd coalesces intervals missed
  # while the Mac slept into one run on wake. No KeepAlive: a clean exit stays
  # exited until the next calendar fire.
  local out=$1
  {
    printf '<?xml version="1.0" encoding="UTF-8"?>\n'
    printf '<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">\n'
    printf '<!-- %s. Written by "up", removed by "down". -->\n' "$AGENT_MARKER"
    printf '<plist version="1.0">\n<dict>\n'
    printf '  <key>Label</key><string>%s</string>\n' "$(plist_label logrotate)"
    printf '  <key>ProgramArguments</key>\n  <array>\n'
    printf '    <string>/bin/bash</string>\n'
    printf '    <string>%s</string>\n' "$(xml_escape "$NATIVE_SCRIPT_DIR/voxint-native.sh")"
    printf '    <string>rotate-logs</string>\n'
    printf '  </array>\n'
    printf '  <key>EnvironmentVariables</key>\n  <dict>\n'
    printf '    <key>VOXINT_NATIVE_HOME</key><string>%s</string>\n' \
      "$(xml_escape "$VOXINT_NATIVE_HOME")"
    printf '    <key>VOXINT_NATIVE_LOG_MAX_MB</key><string>%s</string>\n' \
      "$(xml_escape "$VOXINT_NATIVE_LOG_MAX_MB")"
    printf '    <key>VOXINT_NATIVE_LOG_ARCHIVES</key><string>%s</string>\n' \
      "$(xml_escape "$VOXINT_NATIVE_LOG_ARCHIVES")"
    printf '  </dict>\n'
    printf '  <key>RunAtLoad</key><false/>\n'
    printf '  <key>StartCalendarInterval</key>\n  <dict>\n'
    printf '    <key>Hour</key><integer>3</integer>\n'
    printf '    <key>Minute</key><integer>17</integer>\n'
    printf '  </dict>\n'
    printf '  <key>StandardOutPath</key><string>%s</string>\n' \
      "$(xml_escape "$(service_log logrotate)")"
    printf '  <key>StandardErrorPath</key><string>%s</string>\n' \
      "$(xml_escape "$(service_log logrotate)")"
    printf '</dict>\n</plist>\n'
  } > "$out"
  # Consistency with render_plist: keep launchd plists operator-only (0600).
  chmod 600 "$out" || fail "could not secure $out"
}

install_logrotate() {
  # Rotate oversized logs now AND (re)install the daily job -- under KeepAlive the
  # services can run for months without another `up`, so the inline rotation
  # alone would not bound growth. Same bounded bootout-race dance as services.
  cmd_rotate_logs || true
  mkdir -p "$LAUNCH_AGENTS_DIR"
  render_logrotate_plist "$(plist_path logrotate)"
  agent_install logrotate
  say "installed $(plist_label logrotate) (daily, keeps $VOXINT_NATIVE_LOG_ARCHIVES archives over ${VOXINT_NATIVE_LOG_MAX_MB}MB)"
}

# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------
require_macos() {
  # Library/test mode (VOXINT_NATIVE_LIB=1): skip the OS gate so the portable
  # command logic (version gate, arg parsing, rollback shape) stays exercisable on
  # a Linux CI runner. A real invocation never sets this, so an actual non-macOS
  # user still gets the clean early error below. Mirrors scripts/install.sh's
  # VOXINT_INSTALL_LIB seam.
  [ "${VOXINT_NATIVE_LIB:-}" = "1" ] && return 0
  [ "$(uname -s)" = "Darwin" ] || fail "the native tier is macOS-only (this is $(uname -s))"
  [ "$(uname -m)" = "arm64" ] || fail "the native tier needs Apple Silicon (this is $(uname -m))"
  require_model_tier_macos
}

# The model services need macOS 14 or later (#860). Check before any Homebrew
# or database work, so an older Mac is refused up front rather than after a
# half install. The rule lives in the metal launcher; ask it through its
# library seam rather than keep a second copy here.
require_model_tier_macos() {
  local problem
  models_delegated || return 0
  problem=$(VOXINT_METAL_LIB=1 bash -c 'source "$1" && macos_version_problem' _ "$(metal_script)") \
    || fail "could not check the macOS version with $(metal_script)"
  [ -z "$problem" ] || fail "$problem"
}

require_tools() {
  command -v uv >/dev/null 2>&1 \
    || fail "uv is required (https://docs.astral.sh/uv/ or: brew install uv)"
  command -v brew >/dev/null 2>&1 \
    || fail "Homebrew is required to provision Postgres/Redis (https://brew.sh)"
}

brew_install_datastores() {
  local f
  for f in postgresql@17 pgvector redis; do
    if brew list --versions "$f" >/dev/null 2>&1; then
      say "  $f already installed"
    else
      say "  brew install $f"
      brew install "$f" >&2 || fail "brew install $f failed"
    fi
  done
  # Prefer brew's own answer for the (keg-only) bindir when we can get it.
  local prefix
  prefix=$(brew --prefix postgresql@17 2>/dev/null) || prefix=""
  [ -n "$prefix" ] && [ -x "$prefix/bin/initdb" ] && NATIVE_PG_BINDIR=$prefix/bin
  [ -x "$NATIVE_PG_BINDIR/initdb" ] \
    || fail "cannot find initdb under $NATIVE_PG_BINDIR (set VOXINT_NATIVE_PG_BINDIR)"
}

init_cluster() {
  if [ -f "$NATIVE_PGDATA/PG_VERSION" ]; then
    say "  cluster already initialized at $NATIVE_PGDATA"
    return 0
  fi
  say "  initdb $NATIVE_PGDATA"
  # trust auth on the loopback-only cluster: this is a single-operator local
  # preview, not a shared server (#71 hardens the DB story). UTF-8 / C locale.
  "$NATIVE_PG_BINDIR/initdb" -D "$NATIVE_PGDATA" \
    --encoding=UTF8 --locale=C \
    --auth-local=trust --auth-host=trust >&2 \
    || fail "initdb failed"
}

ensure_database() {
  # Idempotent role/db/extension provisioning. Runs as the OS superuser initdb
  # created (the current user), over loopback TCP. The extension is created here
  # by the superuser so migration 0001's `CREATE EXTENSION IF NOT EXISTS vector`
  # (which the unprivileged voxint role could not run) simply no-ops.
  local psql=$NATIVE_PG_BINDIR/psql su
  su=$(id -un)
  "$psql" -h 127.0.0.1 -p "$NATIVE_PG_PORT" -U "$su" -d postgres -v ON_ERROR_STOP=1 -tAc \
    "SELECT 1 FROM pg_roles WHERE rolname='$NATIVE_DB_USER'" | grep -q 1 \
    || printf '%s\n' "CREATE ROLE \"$NATIVE_DB_USER\" LOGIN PASSWORD :'pw'" \
       | "$psql" -h 127.0.0.1 -p "$NATIVE_PG_PORT" -U "$su" -d postgres \
           -v ON_ERROR_STOP=1 -v pw="$NATIVE_DB_PASSWORD" >&2
  "$psql" -h 127.0.0.1 -p "$NATIVE_PG_PORT" -U "$su" -d postgres -v ON_ERROR_STOP=1 -tAc \
    "SELECT 1 FROM pg_database WHERE datname='$NATIVE_DB_NAME'" | grep -q 1 \
    || "$NATIVE_PG_BINDIR/createdb" -h 127.0.0.1 -p "$NATIVE_PG_PORT" -U "$su" \
       -O "$NATIVE_DB_USER" "$NATIVE_DB_NAME" >&2
  "$psql" -h 127.0.0.1 -p "$NATIVE_PG_PORT" -U "$su" -d "$NATIVE_DB_NAME" -v ON_ERROR_STOP=1 -c \
    "CREATE EXTENSION IF NOT EXISTS vector" >&2 \
    || fail "CREATE EXTENSION vector failed -- is pgvector built against postgresql@17? (brew reinstall pgvector)"
}

cmd_setup() {
  require_macos
  require_tools
  local venv fresh=0 metal_setup_rc=0
  step "Directories under $VOXINT_NATIVE_HOME"
  mkdir -p "$VOXINT_NATIVE_HOME/logs" "$VOXINT_NATIVE_HOME/run" "$VOXINT_NATIVE_HOME/backups"
  # Secrets live here (state.env, run/<svc>.env, DB dumps). Keep the tree operator-only
  # so a permissive umask cannot leave credentials group/world-readable.
  chmod 700 "$VOXINT_NATIVE_HOME" "$VOXINT_NATIVE_HOME/logs" \
    "$VOXINT_NATIVE_HOME/run" "$VOXINT_NATIVE_HOME/backups" \
    || fail "could not secure $VOXINT_NATIVE_HOME (0700)"

  step "Datastore binaries (Homebrew)"
  brew_install_datastores

  # Load any prior state first so re-running setup keeps the same ports/secrets;
  # only a fresh install picks ports and mints secrets.
  load_state
  [ -f "$NATIVE_STATE" ] || fresh=1
  if [ "$fresh" = 1 ]; then
    step "Choosing ports (moving off collisions) and generating secrets"
    [ -n "$_pg_port_explicit" ]    || NATIVE_PG_PORT=$(next_free_port "$NATIVE_PG_PORT")
    [ -n "$_redis_port_explicit" ] || NATIVE_REDIS_PORT=$(next_free_port "$NATIVE_REDIS_PORT")
    [ -n "$_api_port_explicit" ]   || NATIVE_API_PORT=$(next_free_port "$NATIVE_API_PORT")
    [ -n "$_db_password_explicit" ] || NATIVE_DB_PASSWORD=$(generate_secret) \
      || fail "secret generation failed"
    [ -n "$VOXINT_NATIVE_PASSWORD" ] || VOXINT_NATIVE_PASSWORD=$(generate_secret) \
      || fail "secret generation failed"
    [ -n "$VOXINT_NATIVE_CSRF_SECRET" ] || VOXINT_NATIVE_CSRF_SECRET=$(generate_secret) \
      || fail "secret generation failed"
    write_state_env
    say "  postgres :$NATIVE_PG_PORT  redis :$NATIVE_REDIS_PORT  api :$NATIVE_API_PORT"
    say "  secrets written to $NATIVE_STATE (mode 0600)"
  else
    say "  reusing ports + secrets from $NATIVE_STATE"
  fi

  step "Core Python 3.11 venv (uv)"
  venv=$(core_venv)
  if [ ! -x "$venv/bin/python" ]; then
    say "  creating venv: $venv"
    uv venv --python 3.11 "$venv" >&2
  fi
  say "  installing voxint (editable) into the core venv"
  uv pip install --quiet --python "$venv/bin/python" -e "$REPO_ROOT" >&2

  step "Review-console islands"
  install_console

  step "Private PostgreSQL 17 cluster"
  init_cluster

  # Bring the model tier's own setup along (weights download; network required),
  # unless --no-models. The core install is complete either way and metal setup
  # can be re-run, so we do NOT abort -- but we record the failure and return it
  # so a scripted `setup && up` sees the incomplete preview.
  delegate_metal setup || metal_setup_rc=$?
  [ "$metal_setup_rc" -eq 0 ] \
    || say "  model setup did not complete (network needed) -- retry: $(metal_script) setup"

  step "Setup complete"
  if models_delegated; then
    say "Start the whole preview (core + models) with: $0 up"
  else
    say "Start the core stack with: $0 up   (models run elsewhere: --no-models)"
    say "Note: submissions will fail until the model services are also up"
    say "(scripts/metal/voxint-metal.sh up)."
  fi
  return "$metal_setup_rc"
}

# ---------------------------------------------------------------------------
# Supervision
# ---------------------------------------------------------------------------
run_alembic() {
  # Migrations read DATABASE_URL via get_settings(); alembic.ini lives at the
  # repo root (prepend_sys_path=src), so run from there.
  ( cd "$REPO_ROOT" \
    && DATABASE_URL="$(native_database_url)" "$(core_venv)/bin/alembic" "$@" )
}

wait_for_postgres() {
  local i=0
  while [ "$i" -lt 60 ]; do
    if [ -x "$NATIVE_PG_BINDIR/pg_isready" ]; then
      "$NATIVE_PG_BINDIR/pg_isready" -h 127.0.0.1 -p "$NATIVE_PG_PORT" -q && return 0
    elif command -v pg_isready >/dev/null 2>&1; then
      pg_isready -h 127.0.0.1 -p "$NATIVE_PG_PORT" -q && return 0
    else
      port_in_use "$NATIVE_PG_PORT" && return 0
    fi
    i=$((i + 1))
    sleep 1
  done
  return 1
}

wait_for_redis() {
  local i=0 cli=$NATIVE_BREW_PREFIX/bin/redis-cli
  [ -x "$cli" ] || cli=redis-cli
  while [ "$i" -lt 60 ]; do
    if command -v "$cli" >/dev/null 2>&1 || [ -x "$cli" ]; then
      [ "$("$cli" -h 127.0.0.1 -p "$NATIVE_REDIS_PORT" ping 2>/dev/null)" = "PONG" ] \
        && return 0
    else
      port_in_use "$NATIVE_REDIS_PORT" && return 0
    fi
    i=$((i + 1))
    sleep 1
  done
  return 1
}

bootstrap_service() {
  # Write the env file, render the agent into ~/Library/LaunchAgents and
  # (re)load it (agent_install: bootout, bounded wait, bootstrap). Idempotent:
  # re-running replaces the plist and the one registration for its label.
  # $3 = `maintenance` (restore / upgrade-db Postgres): load the job from run/
  # instead, after deleting any login agent for it, so a restart in the middle
  # of the maintenance does not start it at login. Same label either way.
  local svc=$1 media_root=$2 mode=${3:-} plist rc=0
  write_service_env_file "$svc" "$media_root"
  if [ "$mode" = maintenance ]; then
    agent_bootout "$(plist_label "$svc")" || rc=$?
    [ "$rc" -ne 2 ] || fail "$(plist_label "$svc") did not unload within 10s -- stop it (run: $0 down) and retry"
    rm -f "$(plist_path "$svc")"
    plist=$(maintenance_plist_path "$svc")
  else
    mkdir -p "$LAUNCH_AGENTS_DIR"
    rm -f "$(maintenance_plist_path "$svc")"
    plist=$(plist_path "$svc")
  fi
  render_plist "$svc" "$plist"
  agent_install "$svc" "$plist"
  say "started $(plist_label "$svc")${mode:+ (maintenance; not started at login)}"
}

managed_cluster() { [ -f "$NATIVE_PGDATA/PG_VERSION" ]; }

# The on-disk PG major of the managed cluster, from initdb's PG_VERSION file
# (a bare integer like "17" on PostgreSQL 10+). Trims whitespace; a missing,
# empty, or non-numeric file returns non-zero with NO stdout, so a damaged
# cluster is never mistaken for a version. (Pre-10 "9.6"-style files contain a
# dot and are intentionally rejected: this tier only manages 17+.)
cluster_pg_major() {
  local raw
  [ -f "$NATIVE_PGDATA/PG_VERSION" ] || return 1
  raw=$(cat "$NATIVE_PGDATA/PG_VERSION" 2>/dev/null) || return 1
  # Trim only leading/trailing whitespace (command substitution already dropped
  # trailing newlines). INTERNAL whitespace or extra lines survive the trim and
  # then fail the numeric guard below -- a corrupted "1 7" / two-line PG_VERSION
  # is rejected fail-closed, never silently read as "17".
  raw=${raw#"${raw%%[![:space:]]*}"}
  raw=${raw%"${raw##*[![:space:]]}"}
  case $raw in
    '' | *[!0-9]*) return 1 ;;
  esac
  printf '%s\n' "$raw"
}

# The PG major a bindir's server binary reports, e.g. "17" from
# "postgres (PostgreSQL) 17.5" (and "18" from a "18beta1"/"18rc1" build). Parses
# the version token that FOLLOWS the "(PostgreSQL) " marker, because packaged
# builds append a vendor suffix -- Homebrew prints
# "postgres (PostgreSQL) 17.11 (Homebrew)", whose LAST token is "(Homebrew)".
# A missing/non-executable binary, output without the marker, or a non-numeric
# major returns non-zero with NO stdout so the caller fails closed.
bindir_pg_major() {
  local bindir=$1 out ver major
  [ -x "$bindir/postgres" ] || return 1
  out=$("$bindir/postgres" --version 2>/dev/null) || return 1
  case $out in
    *'(PostgreSQL) '*) ver=${out##*'(PostgreSQL) '} ;;
    *) return 1 ;;
  esac
  ver=${ver%% *}          # first token after the marker: "17.11" / "18beta1"
  major=${ver%%.*}        # drop a ".minor" if present
  major=${major%%[!0-9]*} # drop any trailing non-digits (e.g. "18beta1" -> "18")
  case $major in
    '' | *[!0-9]*) return 1 ;;
  esac
  printf '%s\n' "$major"
}

# Refuse `up` when the managed cluster's on-disk major differs from the major of
# the postgres binaries `up` would launch -- otherwise the postmaster refuses to
# start against the incompatible data dir with a cryptic "database files are
# incompatible with server" error and no guidance. Both majors are read OFFLINE
# (the PG_VERSION file + `postgres --version`), so this needs no running server
# and can gate before any launchd bootstrap. A damaged/unreadable PG_VERSION or
# an unparseable binary also fails closed here.
require_cluster_binary_major_match() {
  local cmaj bmaj
  cmaj=$(cluster_pg_major) \
    || fail "the managed cluster at $NATIVE_PGDATA looks damaged (unreadable or invalid PG_VERSION) -- see: $0 doctor"
  bmaj=$(bindir_pg_major "$NATIVE_PG_BINDIR") \
    || fail "cannot determine the Postgres major of $NATIVE_PG_BINDIR/postgres -- see: $0 doctor"
  [ "$cmaj" = "$bmaj" ] \
    || fail "Postgres major mismatch: the managed cluster at $NATIVE_PGDATA is v$cmaj but the binaries at $NATIVE_PG_BINDIR are v$bmaj -- the server would refuse to start against it. To run your existing data, point the launcher back at the matching major: install it if needed (brew install postgresql@$cmaj) and set VOXINT_NATIVE_PG_BINDIR=\"\$(brew --prefix postgresql@$cmaj)/bin\", then retry. To UPGRADE your existing data to v$bmaj instead, run: $0 upgrade-db. (See: $0 doctor.)"
}

check_asset_freshness() {
  local head_stamp="$VOXINT_NATIVE_HOME/.setup-head-stamp"

  if [ -f "$head_stamp" ]; then
    local stamped current
    stamped=$(cat "$head_stamp" 2>/dev/null) || stamped=""
    current=$(git -C "$REPO_ROOT" rev-parse HEAD 2>/dev/null) || current=""
    if [ -n "$stamped" ] && [ -n "$current" ] && [ "$stamped" != "$current" ]; then
      say "  code has changed since last setup (${stamped%"${stamped#????????}"}..${current%"${current#????????}"}) -- run: $0 setup"
    fi
  fi

  # A console staged from the release wheel is not compared against a local
  # frontend/dist (an older dev build would always "differ"); the HEAD stamp
  # above already flags a checkout that moved since setup.
  local src_manifest staged_manifest console_src=""
  [ -f "$(console_source_stamp)" ] && console_src=$(cat "$(console_source_stamp)" 2>/dev/null || true)
  case $console_src in release\ *) return 0 ;; esac
  src_manifest="$(frontend_dir)/dist/.vite/manifest.json"
  staged_manifest="$(app_manifest_path)"
  if [ -f "$src_manifest" ] && [ -f "$staged_manifest" ]; then
    if ! cmp -s "$src_manifest" "$staged_manifest"; then
      say "  frontend bundles differ from staged copy -- run: $0 setup"
    fi
  fi
}

cmd_up() {
  require_macos
  load_state
  local media_root svc managed=0 metal_up_rc=0 worker_ready_rc=0 worker_log_offset=0 unfinished
  # First, before anything that can fail: drop pre-move plists with secrets.
  remove_legacy_plists
  [ -x "$(core_venv)/bin/voxint" ] || fail "core venv missing -- run: $0 setup"
  if unfinished=$(unfinished_maintenance); then
    fail "$unfinished"
  fi
  check_asset_freshness
  managed_cluster && managed=1
  # An interrupted upgrade can leave a set-aside cluster but no live one at
  # $NATIVE_PGDATA; without this, `up` would silently fall through to the
  # operator-provided-datastores path instead of surfacing the half-done upgrade.
  if [ "$managed" != 1 ] && _interrupted_upgrade_present; then
    fail "an upgrade did not finish: a set-aside cluster exists but there is no live one at $NATIVE_PGDATA -- recover the old data with: $0 upgrade-db --rollback"
  fi
  # Offline major-skew gate BEFORE any launchd bootstrap: a v-mismatched cluster
  # would only fail cryptically once the postmaster tried to start. (Operator-
  # provided clusters are the operator's to version-manage, so guard managed only.)
  [ "$managed" = 1 ] && require_cluster_binary_major_match
  media_root=$(resolved_media_root_or_fail)
  mkdir -p "$VOXINT_NATIVE_HOME/run" "$VOXINT_NATIVE_HOME/logs"
  # Agents we own that this `up` will not (re)install, e.g. datastore agents
  # left from a managed cluster that is gone, would otherwise start a broken
  # job at every login.
  # shellcheck disable=SC2046
  remove_stale_agents $(expected_agent_services) logrotate \
    || fail "an old Voxint login agent would not stop (see above) -- run: $0 down, then retry"

  if [ "$managed" = 1 ]; then
    step "Starting managed datastores under launchd"
    for svc in $NATIVE_DATASTORES; do
      bootstrap_service "$svc" "$media_root"
    done
  else
    step "Using operator-provided Postgres + Redis (no managed cluster found)"
  fi

  step "Waiting for Postgres + Redis"
  wait_for_postgres || fail "Postgres not reachable at 127.0.0.1:$NATIVE_PG_PORT (see: $0 doctor)"
  say "  Postgres reachable on :$NATIVE_PG_PORT"
  wait_for_redis || fail "Redis not reachable at 127.0.0.1:$NATIVE_REDIS_PORT"
  say "  Redis reachable on :$NATIVE_REDIS_PORT"

  if [ "$managed" = 1 ]; then
    step "Provisioning role / database / pgvector extension"
    ensure_database
    say "  role, database, and vector extension present"
  fi

  step "Applying migrations (alembic upgrade head) BEFORE starting api/worker"
  run_alembic upgrade head || fail "alembic upgrade head failed (see the error above)"
  # Only after a successful migration: the api/worker/beat agents compare the
  # checkout's migrations with this stamp at every start (AGENT_CORE_LOADER).
  write_migration_stamp
  say "  database at head"

  step "Starting core services under launchd"
  bootstrap_service api "$media_root"
  # Capture the worker log size just before its bootstrap so wait_for_worker
  # scans only new content. Capturing here (after api, before worker) rather
  # than before the whole loop narrows the window where a crash-looping old
  # worker could emit a stale ready marker. A residual race exists if the
  # daily rotation job (installed by a prior `up`) fires during the 15s poll;
  # inline rotation is already serialized after the poll.
  if [ -f "$(service_log worker)" ]; then
    worker_log_offset=$(wc -c < "$(service_log worker)")
  fi
  bootstrap_service worker "$media_root"
  bootstrap_service beat "$media_root"

  step "Verifying worker readiness"
  wait_for_worker "$worker_log_offset" || worker_ready_rc=$?
  if [ "$worker_ready_rc" -eq 0 ]; then
    say "  worker connected to broker"
  else
    say "  worker did not reach ready within 15s"
    say "  check: $0 logs worker -f"
    say "  submissions will remain queued until the worker is consuming"
  fi

  # Log rotation AFTER the readiness check: cmd_rotate_logs (called by
  # install_logrotate) can truncate oversized logs, and the readiness poll
  # must scan the current log content first.
  step "Log rotation"
  install_logrotate

  # Bring up the model services (unless --no-models) so a single `up` yields the
  # whole preview. The core stack is NOT torn down on a model failure -- a
  # missing weight or .env leaves the console usable, submissions just fail until
  # the models are up. But we record the failure and return it, so `up && submit`
  # does not proceed against a half-up preview claiming success.
  delegate_metal up || metal_up_rc=$?
  [ "$metal_up_rc" -eq 0 ] \
    || say "  model services did not all start -- submissions will fail until they do (retry: $(metal_script) up; check: $(metal_script) doctor)"

  step "Ready"
  say "Core stack starting. Console: http://$NATIVE_API_HOST:$NATIVE_API_PORT"
  # shellcheck disable=SC2046
  say "$(restart_message "$(restart_state "$(launchd_disabled_overrides)" $(expected_agent_services))" "$(restart_mode)")"
  say "Check readiness with: $0 status"
  # Open the console in the default browser (macOS `open`); harmless if absent.
  # Wait (bounded) for /healthz first so the browser does not race the api's
  # bind and land on a connection-refused page.
  if command -v open >/dev/null 2>&1; then
    wait_for_api
    open "http://$NATIVE_API_HOST:$NATIVE_API_PORT" >/dev/null 2>&1 || true
  fi
  [ "$worker_ready_rc" -ne 0 ] && return "$worker_ready_rc"
  return "$metal_up_rc"
}

wait_for_api() {
  # Poll /healthz briefly (best-effort; never fails the caller). Used only to
  # avoid opening the browser before the api has bound its port.
  local i=0
  while [ "$i" -lt 20 ]; do
    curl -fsS -m 2 "http://127.0.0.1:$NATIVE_API_PORT/healthz" >/dev/null 2>&1 && return 0
    i=$((i + 1))
    sleep 0.5
  done
  return 0
}

wait_for_worker() {
  # Poll the worker log for celery's ready marker, proving the worker connected
  # to the broker and is consuming tasks. $1 = byte offset of the log BEFORE
  # the worker was bootstrapped; only content past that offset is scanned, so a
  # stale ready line from a prior spawn cannot match.
  # Returns 0 on match, 1 on timeout (~15s: 30 x 0.5s).
  # NOTE: uses `grep ... >/dev/null` instead of `grep -q` because -q exits
  # early, causing SIGPIPE on the upstream `tail` under `set -o pipefail`.
  local start_offset=${1:-0} log i
  log=$(service_log worker)
  i=0
  while [ "$i" -lt 30 ]; do
    if [ -f "$log" ] \
        && tail -c "+$((start_offset + 1))" "$log" 2>/dev/null \
           | grep 'celery@.* ready\.' >/dev/null 2>&1; then
      return 0
    fi
    i=$((i + 1))
    sleep 0.5
  done
  return 1
}

cmd_down() {
  local svc label rc overall=0
  remove_legacy_plists
  # Core services first, then the datastores they depend on, then the daily
  # rotation job. Order among these does not matter for teardown. agent_remove
  # also deletes each agent from ~/Library/LaunchAgents, so a stopped stack
  # stays stopped after a restart, and sweeps any other agent we own. A job
  # that will not unload keeps its file; the rest still go, and `down` then
  # returns non-zero.
  for svc in $NATIVE_SERVICES $NATIVE_DATASTORES logrotate; do
    label=$(plist_label "$svc")
    rc=0
    agent_remove "$svc" || rc=$?
    case $rc in
      0) say "stopped $label" ;;
      2) say "$label did not stop within 10s and is still running; its agent file is kept. Retry: $0 down"
         overall=1 ;;
      *) say "$label was not running" ;;
    esac
  done
  remove_stale_agents || overall=1
  # Stop the model services too (unless --no-models). A model job that would
  # not stop also makes `down` return non-zero.
  delegate_metal down || overall=1
  return "$overall"
}

# Best-effort liveness of a launchd job from captured `launchctl print` output.
# That text is NON-API (its shape varies across macOS releases), so parse it
# conservatively and never claim more than the fields prove. $1 = the captured
# stdout of `launchctl print gui/<uid>/<label>`. Emits exactly one of:
#   running                    -- `state = running`; a stale non-zero last-exit
#                                 from a prior spawn on a RUNNING job is normal
#                                 (KeepAlive) and must NOT read unhealthy.
#   restarting (last exit N)   -- not running AND a non-zero last exit code/status
#                                 (a crash-looping KeepAlive job between throttled
#                                 respawns) -- the honest not-healthy signal.
#   state unknown              -- loaded but state/exit fields absent or
#                                 unparsable; never the misleading bare "healthy".
launchd_job_state() {
  local out=$1 state exit_code
  # Fields look like a tab-indented `state = running` / `last exit code = 1`
  # (older macOS spells it `last exit status = 256`). Take the first match of
  # each; -E is honoured by both BSD (macOS) and GNU (CI) sed.
  # `| head -1` can SIGPIPE the upstream `sed` (exit 141) if the input ever
  # carried >1 matching line; under `set -o pipefail` that 141 would surface and
  # abort this unguarded capture. Normal launchctl output has a single match, so
  # `|| true` is a defensive no-op that keeps a first-match capture from failing.
  state=$(printf '%s\n' "$out" \
    | sed -n -E 's/^[[:space:]]*state = (.*)$/\1/p' | head -1 || true)
  exit_code=$(printf '%s\n' "$out" \
    | sed -n -E 's/^[[:space:]]*last exit (code|status) = (-?[0-9]+).*$/\2/p' | head -1 || true)
  if [ "$state" = running ]; then
    printf 'running'
  elif [ -n "$exit_code" ] && [ "$exit_code" != 0 ]; then
    printf 'restarting (last exit %s)' "$exit_code"
  elif [ -n "$state" ] && [ "$exit_code" = 0 ]; then
    printf 'stopped (clean exit)'
  elif [ -n "$state" ]; then
    printf 'not running'
  else
    printf 'state unknown'
  fi
}

cmd_status() {
  load_state
  local svc label state health print_out
  step "Managed datastores"
  for svc in $NATIVE_DATASTORES; do
    label=$(plist_label "$svc")
    if launchctl print "gui/$(id -u)/$label" >/dev/null 2>&1; then
      state="supervised"
    else
      state="NOT loaded"
    fi
    if [ "$svc" = postgres ]; then
      printf '%-9s %-12s :%s  %s\n' "$svc" "[$state]" "$NATIVE_PG_PORT" \
        "$(port_in_use "$NATIVE_PG_PORT" && echo listening || echo 'not reachable')"
    else
      printf '%-9s %-12s :%s  %s\n' "$svc" "[$state]" "$NATIVE_REDIS_PORT" \
        "$(port_in_use "$NATIVE_REDIS_PORT" && echo listening || echo 'not reachable')"
    fi
  done

  step "Core services"
  for svc in $NATIVE_SERVICES; do
    label=$(plist_label "$svc")
    if print_out=$(launchctl print "gui/$(id -u)/$label" 2>/dev/null); then
      state="supervised"
    else
      state="NOT loaded"
      print_out=""
    fi
    if [ "$svc" = api ]; then
      health=$(curl -fsS -m 3 "http://127.0.0.1:$NATIVE_API_PORT/healthz" 2>/dev/null) \
        || health="unreachable"
      printf '%-9s %-12s :%s  %s\n' "$svc" "[$state]" "$NATIVE_API_PORT" "$health"
    elif [ "$state" = "NOT loaded" ]; then
      printf '%-9s %-12s\n' "$svc" "[$state]"
    else
      # worker/beat have no health endpoint; [supervised] alone would read as
      # healthy even for a crash-looping job. Derive liveness from launchd's own
      # bookkeeping so a restart loop is visible.
      printf '%-9s %-12s %s\n' "$svc" "[$state]" "$(launchd_job_state "$print_out")"
    fi
  done

  step "After a restart"
  # shellcheck disable=SC2046
  say "$(restart_message "$(restart_state "$(launchd_disabled_overrides)" $(expected_agent_services))" "$(restart_mode)")"

  step "Version"
  say "working tree: $(git -C "$REPO_ROOT" describe --tags --always --dirty 2>/dev/null || echo unknown)"

  # Append the model tier's own status (unless --no-models). Non-fatal.
  delegate_metal status || true
}

cmd_logs() {
  local svc=${1:-} follow=${2:-}
  [ -n "$svc" ] || fail "usage: $0 logs <postgres|redis|api|worker|beat|logrotate> [-f]"
  case $svc in postgres|redis|api|worker|beat|logrotate) : ;; *) fail "unknown service: $svc" ;; esac
  if [ "$follow" = "-f" ]; then
    tail -F "$(service_log "$svc")"
  else
    tail -n 100 "$(service_log "$svc")"
  fi
}

# ---------------------------------------------------------------------------
# Backup / restore
# ---------------------------------------------------------------------------
# Run the core venv's `voxint` CLI against the managed datastores. Same env as
# run_alembic plus REDIS_URL/MEDIA_ROOT, the keg-only postgresql@17 client first
# on PATH (`voxint backup`/`restore` shell out to pg_dump/pg_restore/psql), and
# the native install-kind marker so the CLI prints this launcher's commands. Runs
# from the checkout so Settings reads its .env, which is why callers make file
# arguments absolute first.
run_voxint_cli() {
  local media_root
  media_root=$(resolved_media_root_or_fail) || fail "could not resolve MEDIA_ROOT"
  ( cd "$REPO_ROOT" \
    && PATH="$NATIVE_PG_BINDIR:$PATH" \
       DATABASE_URL="$(native_database_url)" \
       REDIS_URL="$(native_redis_url)" \
       MEDIA_ROOT="$media_root" \
       VOXINT_INSTALL_KIND=native \
       "$(core_venv)/bin/voxint" "$@" )
}

absolute_path() {
  case $1 in
    /*) printf '%s' "$1" ;;
    *)  printf '%s/%s' "$PWD" "$1" ;;
  esac
}

cmd_backup() {
  # `voxint backup` (#872): one .tar under MEDIA_ROOT/backups holding the whole
  # database plus a manifest; the stack keeps running. Legacy .dump files from
  # earlier versions of this command still restore through `restore <file>.dump`.
  load_state
  managed_cluster || fail "no managed cluster to back up (see: $0 setup)"
  wait_for_postgres || fail "Postgres not reachable on :$NATIVE_PG_PORT -- is the stack up?"
  local out=
  while [ $# -gt 0 ]; do
    case $1 in
      --output)   [ $# -ge 2 ] || fail "--output needs a folder"; out=$(absolute_path "$2"); shift ;;
      --output=*) out=$(absolute_path "${1#--output=}") ;;
      *)          fail "unknown backup option: $1 (usage: $0 backup [--output DIR])" ;;
    esac
    shift
  done
  if [ -n "$out" ]; then run_voxint_cli backup --output "$out"; else run_voxint_cli backup; fi
}

# `restore <file>.tar [--replace]`: the backup format `voxint backup` writes.
# Services must be down (as for every restore); Postgres and Redis come up in
# maintenance mode if they are not already answering (Redis because restore
# clears the job queue), then `voxint restore` runs every check before it
# changes anything and replays the dump in one transaction. Whatever this
# function started is stopped again afterwards, success or not.
tar_restore() {
  local file=$1 media_root datadir started= svc rc=0
  shift
  managed_cluster || fail "no managed cluster to restore into (see: $0 setup)"
  require_core_services_stopped
  media_root=$(resolved_media_root_or_fail) || fail "could not resolve MEDIA_ROOT"
  if ! postgres_reachable; then
    step "Starting Postgres for maintenance restore (services stay down)"
    bootstrap_service postgres "$media_root" maintenance
    started="$started postgres"
    wait_for_postgres || fail "Postgres did not come up for maintenance restore"
  fi
  datadir=$(super_psql_scalar postgres "SHOW data_directory") \
    || fail "could not query the postmaster on :$NATIVE_PG_PORT"
  [ "$datadir" = "$NATIVE_PGDATA" ] \
    || fail "the postmaster on :$NATIVE_PG_PORT is not the managed cluster (data_directory=$datadir, expected $NATIVE_PGDATA)"
  if ! redis_ping_once; then
    step "Starting Redis for maintenance restore (services stay down)"
    bootstrap_service redis "$media_root" maintenance
    started="$started redis"
    wait_for_redis || fail "Redis did not come up for maintenance restore"
  fi
  run_voxint_cli restore "$(absolute_path "$file")" "$@" || rc=$?
  for svc in $started; do
    agent_remove "$svc" || say "WARNING: maintenance $svc did not stop within 10s -- stop it with: $0 down"
  done
  return "$rc"
}

# --- helpers shared by restore --fresh (kept small + pure where possible) -----

filter_vector_toc_entries() {
  # Read a `pg_restore --list` listing on stdin; drop the pgvector EXTENSION and
  # its COMMENT TOC entries so a fresh restore never tries to (re)create the
  # privileged, superuser-owned extension as the unprivileged voxint role (see
  # `ensure_database`: vector is a cluster prerequisite installed by the OS
  # superuser, and pgvector is not a "trusted" extension). Every other entry --
  # schema, alembic_version, app tables + data -- passes through unchanged. Pure
  # text transform: unit-tested by piping a sample listing through it.
  #
  # The extension name is boundary-anchored (a non-word char or end-of-line must
  # follow) so a differently-named extension like `vectorize`/`vectorscale` is
  # NOT stripped -- only the exact `vector` extension and its COMMENT. Operates on
  # `pg_restore --list` TOC lines only, never schema DDL, so a `vector`-typed
  # column (e.g. speaker_embeddings) is structurally incapable of matching.
  grep -vE 'EXTENSION - vector([^A-Za-z0-9_]|$)|COMMENT - EXTENSION vector([^A-Za-z0-9_]|$)'
}

super_psql() {
  # Run one SQL statement as the cluster superuser (the OS user initdb created)
  # over loopback trust auth, against database $1. Mirrors `ensure_database`.
  "$NATIVE_PG_BINDIR/psql" -h 127.0.0.1 -p "$NATIVE_PG_PORT" -U "$(id -un)" \
    -d "$1" -v ON_ERROR_STOP=1 -w -c "$2"
}

super_psql_scalar() {
  # As super_psql but return a single value (tuples-only, unaligned): empty stdout
  # on no rows, but a NON-ZERO exit on a probe/SQL error. Callers that gate on the
  # result MUST capture into a plain assignment and check the status (`x=$(...)
  # || fail`) so a failed probe is never mistaken for a legitimately empty result
  # (that distinction is what keeps the post-drop "assert absent" gate fail-closed).
  # ON_ERROR_STOP=1 turns any SQL error into a non-zero exit; stderr is left
  # visible for diagnosis.
  "$NATIVE_PG_BINDIR/psql" -h 127.0.0.1 -p "$NATIVE_PG_PORT" -U "$(id -un)" \
    -d "$1" -v ON_ERROR_STOP=1 -w -tAc "$2"
}

postgres_reachable() {
  # One-shot readiness probe (no 60s loop): true iff Postgres accepts connections.
  if [ -x "$NATIVE_PG_BINDIR/pg_isready" ]; then
    "$NATIVE_PG_BINDIR/pg_isready" -h 127.0.0.1 -p "$NATIVE_PG_PORT" -q
  elif command -v pg_isready >/dev/null 2>&1; then
    pg_isready -h 127.0.0.1 -p "$NATIVE_PG_PORT" -q
  else
    port_in_use "$NATIVE_PG_PORT"
  fi
}

require_core_services_stopped() {
  # A destructive restore must not run under a live app (open connections + the
  # `--fresh` flag is destructive consent, not license to force-close). List any
  # still-supervised api/worker/beat and refuse.
  local svc label running=
  for svc in $NATIVE_SERVICES; do
    label=$(plist_label "$svc")
    if launchctl print "gui/$(id -u)/$label" >/dev/null 2>&1; then
      running="$running $svc"
    fi
  done
  [ -z "$running" ] \
    || fail "refusing destructive restore: core services still running:$running (run: $0 down)"
}

# --- shared restore preflight (both `restore` and `restore --fresh`) ---------
# Validate the archive AND the target cluster BEFORE any mutation, bring up
# maintenance Postgres if the port is not answering, and leave a vector-filtered
# TOC ready for `pg_restore -L`. Sets globals RESTORE_TOC and RESTORE_FILTERED
# (temp files the CALLER must `rm -f` once the restore is done, then `trap - EXIT`
# to disarm the safety-net cleanup this arms). On any gate failure it removes its
# own temp files and `fail`s (exits). Non-destructive: it only reads the
# archive/cluster and (if needed) starts Postgres.
restore_preflight() {
  local file=$1 datadir media_root
  managed_cluster || fail "no managed cluster to restore into (see: $0 setup)"
  require_core_services_stopped
  # Capture the TOC once (integrity gate) and keep it: it is both the identity
  # gate and the -L filter source, so the archive is never re-listed after this
  # point (closes the double-list TOCTOU window). Explicit templates: BSD/macOS
  # mktemp requires one (matches the state.env convention above).
  RESTORE_TOC=$(mktemp "${TMPDIR:-/tmp}/voxint-restore-toc.XXXXXX") || fail "mktemp failed"
  RESTORE_FILTERED=$(mktemp "${TMPDIR:-/tmp}/voxint-restore-filtered.XXXXXX") \
    || { rm -f "$RESTORE_TOC"; fail "mktemp failed"; }
  # Safety net: remove the two temp files on ANY exit after this point (an
  # unexpected error, or SIGINT/SIGTERM mid-restore) that the explicit per-gate
  # `rm -f` below would miss. Removes ONLY the temp files -- it never stops
  # Postgres, so the "leave maintenance PG up on an alembic failure" contract in
  # restore_postmigrate is unaffected. Callers `trap - EXIT` after their final rm.
  trap 'rm -f "$RESTORE_TOC" "$RESTORE_FILTERED"' EXIT
  if ! "$NATIVE_PG_BINDIR/pg_restore" --list "$file" > "$RESTORE_TOC" 2>/dev/null; then
    fail "not a valid pg_restore archive: $file"
  fi
  # Identity gate BEFORE any mutation: a structurally valid pg_restore archive of
  # some *other* database must not be restored over the live voxint DB. Require
  # BOTH the alembic_version table (every alembic project has one) AND a
  # voxint-specific table (pipeline_runs, a core table every voxint dump carries)
  # so a dump from an unrelated alembic project cannot false-pass. (Corrupt data
  # blocks inside an otherwise-valid archive can still only surface during the
  # restore itself, where --single-transaction rolls back safely.)
  grep -qE 'TABLE .* alembic_version( |$)' "$RESTORE_TOC" \
    || fail "$file is not a voxint dump (no alembic_version table in its TOC) -- refusing to restore into $NATIVE_DB_NAME"
  grep -qE 'TABLE .* pipeline_runs( |$)' "$RESTORE_TOC" \
    || fail "$file is not a voxint dump (no pipeline_runs table in its TOC) -- refusing to restore into $NATIVE_DB_NAME"

  # Maintenance mode: bring up ONLY Postgres (not api/worker/beat) if the port is
  # not already answering. Resolve MEDIA_ROOT in the parent shell (a command
  # substitution would swallow its fail() and pass an empty root) so a bad
  # MEDIA_ROOT fails closed like every other gate.
  if ! postgres_reachable; then
    step "Starting Postgres for maintenance restore (services stay down)"
    media_root=$(resolved_media_root_or_fail) \
      || fail "could not resolve MEDIA_ROOT for maintenance restore"
    bootstrap_service postgres "$media_root" maintenance
    wait_for_postgres || fail "Postgres did not come up for maintenance restore"
  fi
  # Prove the reachable postmaster is OUR managed cluster before any mutation --
  # managed_cluster only checks $NATIVE_PGDATA exists on disk, not that the
  # listener on :$NATIVE_PG_PORT is that cluster. Guards against mutating a
  # foreign (e.g. default-Homebrew) trust-auth postmaster that happens to hold
  # the port.
  datadir=$(super_psql_scalar postgres "SHOW data_directory") \
    || fail "could not query the postmaster on :$NATIVE_PG_PORT"
  [ "$datadir" = "$NATIVE_PGDATA" ] \
    || fail "the postmaster on :$NATIVE_PG_PORT is not the managed cluster (data_directory=$datadir, expected $NATIVE_PGDATA)"

  # Filter out the pgvector EXTENSION/COMMENT TOC entries so the unprivileged
  # voxint role never tries to (re)create the privileged, superuser-owned
  # extension (it is preinstalled by the superuser instead).
  filter_vector_toc_entries < "$RESTORE_TOC" > "$RESTORE_FILTERED"
  # Fail-closed insurance against future filter-regex drift: the -L list handed to
  # pg_restore must carry NO vector EXTENSION/COMMENT entry, or --clean could try
  # to recreate the privileged extension as the voxint role. Never restore if one
  # survived the filter.
  ! grep -qE 'EXTENSION - vector([^A-Za-z0-9_]|$)|COMMENT - EXTENSION vector([^A-Za-z0-9_]|$)' \
      "$RESTORE_FILTERED" \
    || fail "internal error: vector TOC entries survived filtering -- refusing to restore"
}

# --- shared post-restore migrate + teardown (both restore paths) -------------
# Confirm the restored DB carries alembic_version, forward-migrate it to head
# (the dump is the schema source; a following `up` no-ops at head), then stop the
# maintenance Postgres so the whole stack is left down. On an alembic failure the
# maintenance Postgres is deliberately LEFT UP for inspection -- `$0 down` stops
# it; the restored data is intact at the dump's revision. (The temp-file EXIT
# trap armed by restore_preflight removes only the two temp files, never Postgres,
# so it does not disturb this leave-up-on-failure contract.)
restore_postmigrate() {
  # Capture into a plain assignment and status-check (super_psql_scalar's
  # contract): a probe ERROR must not be reported as "dump incomplete".
  local present
  present=$(super_psql_scalar "$NATIVE_DB_NAME" \
    "SELECT 1 FROM information_schema.tables WHERE table_schema='public' AND table_name='alembic_version'") \
    || fail "could not verify alembic_version after restore (probe failed)"
  [ -n "$present" ] \
    || fail "restored database has no alembic_version table -- dump may be incomplete"
  step "alembic upgrade head (forward-compat gate)"
  run_alembic upgrade head \
    || fail "alembic upgrade head failed after restore -- $NATIVE_DB_NAME now holds the dump's data at the dump's revision (maintenance Postgres left up for inspection; stop with: $0 down). Is the dump's revision newer than this checkout?"
  step "Stopping maintenance Postgres (app services remain down)"
  # agent_remove, not a bare bootout: no Postgres agent may linger and start
  # Postgres alone at the next login.
  local rc=0
  agent_remove postgres || rc=$?
  [ "$rc" -ne 2 ] \
    || say "WARNING: maintenance Postgres did not stop within 10s and is still running -- stop it with: $0 down"
}

cmd_restore() {
  load_state
  local fresh=0 replace=0 file=
  while [ $# -gt 0 ]; do
    case $1 in
      --fresh)   fresh=1 ;;
      --replace) replace=1 ;;
      -*)      fail "unknown restore option: $1 (usage: $0 restore <backup>.tar [--replace] | $0 restore [--fresh] <dump-file>)" ;;
      *)       [ -z "$file" ] || fail "restore takes exactly one dump file (got extra: $1)"; file=$1 ;;
    esac
    shift
  done
  [ -n "$file" ] || fail "usage: $0 restore <backup>.tar [--replace] | $0 restore [--fresh] <dump-file>"
  [ -f "$file" ] || fail "no such dump: $file"
  case $file in
    *.tar)
      [ "$fresh" = 0 ] || fail "--fresh is for legacy .dump files; a .tar backup restores all or nothing (add --replace to replace existing data)"
      if [ "$replace" = 1 ]; then tar_restore "$file" --replace; else tar_restore "$file"; fi
      return
      ;;
  esac
  [ "$replace" = 0 ] || fail "--replace is for .tar backups; a legacy .dump restore always replaces (see: $0 restore --fresh)"
  if [ "$fresh" = 1 ]; then
    fresh_restore "$file"
  else
    plain_restore "$file"
  fi
}

# --- shared pre-restore safety backup (both `restore` and `restore --fresh`) --
# Dump the CURRENT target database to a private 0600 archive BEFORE the restore
# touches it, so an unwanted-but-successful restore stays recoverable -- whether
# the plain path replaces live data in place with a valid-but-wrong/older dump,
# or the --fresh path drops the database outright. A dump FAILURE aborts the
# whole operation before anything is modified: refusing is safer than proceeding
# with no fallback. A brand-new install has no database yet, so there is nothing
# to back up -- and this is fail-closed like the drop gates: a probe ERROR is
# never read as "database absent" and skipped past on the way to a mutation.
# $1 is the filename label ("pre-restore" for plain, "pre-fresh-restore" for
# --fresh). The final name is made collision-safe: two restores in the same
# wall-clock second would otherwise share a stamp and the `mv` would silently
# clobber the earlier backup.
pre_restore_safety_backup() {
  local label=$1 db_present stamp base safety n
  db_present=$(super_psql_scalar postgres \
    "SELECT 1 FROM pg_database WHERE datname='$NATIVE_DB_NAME'") \
    || fail "could not check whether $NATIVE_DB_NAME exists before the safety backup"
  [ -n "$db_present" ] || return 0
  stamp=$(date +%Y-%m-%d-%H-%M-%S)
  base=$VOXINT_NATIVE_HOME/backups/$label-$stamp
  safety=$base.dump
  # Same-second stamps collide; walk to the first free name so `mv` cannot
  # overwrite an earlier backup (serial single-operator tool -- the counter
  # closes the realistic same-second window; also skip a name whose `.partial`
  # is mid-flight).
  n=2
  while [ -e "$safety" ] || [ -e "$safety.partial" ]; do
    safety=$base-$n.dump
    n=$((n + 1))
  done
  step "Safety backup of the current $NATIVE_DB_NAME before the restore"
  "$NATIVE_PG_BINDIR/pg_dump" -Fc --exclude-extension=vector -h 127.0.0.1 \
    -p "$NATIVE_PG_PORT" -U "$NATIVE_DB_USER" "$NATIVE_DB_NAME" > "$safety.partial" \
    || { rm -f "$safety.partial"; \
         fail "pre-restore safety backup failed -- refusing to modify $NATIVE_DB_NAME (nothing changed)"; }
  mv "$safety.partial" "$safety" || fail "could not finalize safety backup at $safety"
  chmod 600 "$safety" || fail "could not secure $safety"
  say "SAFETY_BACKUP $safety (recover with: $0 restore --fresh $safety)"
}

plain_restore() {
  # In-place replacement restore (no drop): runs with the app services DOWN and
  # only managed Postgres up (maintenance mode). `pg_restore --clean --if-exists`
  # replaces the schema objects the (filtered) archive carries; objects present
  # in the target but ABSENT from the archive SURVIVE -- this is replacement-in-
  # place, NOT an exact rebuild. Use `restore --fresh` for an exact rebuild /
  # disaster recovery. The pgvector EXTENSION/COMMENT TOC entries are filtered out
  # (restore_preflight) so `--clean` neither drops nor recreates the privileged,
  # superuser-owned extension -- it is preinstalled (idempotently) below. The
  # restore runs in a single transaction, so any error rolls the whole thing back
  # and leaves the pre-restore database intact; the dump file is never mutated.
  local file=$1
  restore_preflight "$file"

  # Safety backup BEFORE any mutation. `--single-transaction` only protects a
  # FAILED restore (it rolls back); a SUCCESSFUL restore of a valid-but-wrong or
  # older dump silently replaces live data in place, which nothing here can undo.
  # Take the recoverable pre-image first -- a dump failure aborts before the
  # CREATE EXTENSION / pg_restore below touch anything.
  pre_restore_safety_backup pre-restore

  # Preinstall the privileged extension as the superuser -- idempotent, because
  # an in-place target usually already has it (a bare CREATE would error if so).
  # (The restore_preflight EXIT trap cleans the temp files on any fail below.)
  super_psql "$NATIVE_DB_NAME" "CREATE EXTENSION IF NOT EXISTS vector" >&2 \
    || fail "CREATE EXTENSION vector failed -- is pgvector built against postgresql@17? (brew reinstall pgvector)"

  step "Restoring $file into $NATIVE_DB_NAME in place (vector extension excluded)"
  # Single transaction ⇒ any error rolls back: the pre-restore database is intact
  # (nothing was dropped up front) and the dump file is untouched.
  "$NATIVE_PG_BINDIR/pg_restore" -L "$RESTORE_FILTERED" \
    --clean --if-exists --no-owner --single-transaction --exit-on-error \
    -h 127.0.0.1 -p "$NATIVE_PG_PORT" -U "$NATIVE_DB_USER" -d "$NATIVE_DB_NAME" "$file" \
    || fail "pg_restore failed -- the database was left unchanged (single transaction rolled back); the dump file is untouched. Retry with: $(printf '%q ' "$0" restore "$file")"
  rm -f "$RESTORE_TOC" "$RESTORE_FILTERED"

  restore_postmigrate
  say "restore complete: $NATIVE_DB_NAME restored in place from $file (run: $0 up)"
  trap - EXIT
}

fresh_restore() {
  # Honest disaster-recovery restore: drop the database, prove it is genuinely
  # empty, then rebuild it from the dump as the sole schema source. Runs with the
  # app services DOWN and only managed Postgres up (maintenance mode). On SUCCESS
  # the whole stack is left down so a following `up` starts it clean (alembic
  # no-ops at head). On FAILURE after maintenance Postgres has started, it is left
  # supervised (running) for inspection/retry -- `$0 down` stops it; the dump file
  # is never mutated. See docs + the voxint-native-e2e skill's --with-restore rung.
  local file=$1 old_oid new_oid ntables absent
  restore_preflight "$file"

  # --- safety backup BEFORE the irreversible drop (C1) -------------------------
  # Dump the current database (if any) to a private 0600 archive so a failed or
  # incomplete restore is recoverable; a dump failure ABORTS before anything is
  # destroyed. Shared with the plain path -- see pre_restore_safety_backup.
  pre_restore_safety_backup pre-fresh-restore

  # --- destroy + prove empty (fail-closed gate, as the cluster superuser) ------
  # Every scalar probe below is captured into a plain assignment and status-checked
  # (`x=$(...) || fail`): a probe ERROR is never conflated with an empty result, so
  # the "assert absent" gate cannot pass open on a mid-flight connection failure.
  step "Rebuilding $NATIVE_DB_NAME from template0"
  # From the DROP until the restore succeeds, `up` must refuse to start the app
  # (unfinished_maintenance), even after a crash or restart.
  printf '%s\n' "$file" > "$(restore_marker)" || fail "could not write $(restore_marker)"
  old_oid=$(super_psql_scalar postgres \
    "SELECT oid FROM pg_database WHERE datname='$NATIVE_DB_NAME'") \
    || { rm -f "$RESTORE_TOC" "$RESTORE_FILTERED"; fail "could not read current OID of $NATIVE_DB_NAME"; }
  super_psql postgres "DROP DATABASE IF EXISTS \"$NATIVE_DB_NAME\" WITH (FORCE)" >&2 \
    || { rm -f "$RESTORE_TOC" "$RESTORE_FILTERED"; fail "could not drop database $NATIVE_DB_NAME"; }
  absent=$(super_psql_scalar postgres \
    "SELECT 1 FROM pg_database WHERE datname='$NATIVE_DB_NAME'") \
    || { rm -f "$RESTORE_TOC" "$RESTORE_FILTERED"; fail "could not verify drop of $NATIVE_DB_NAME (probe failed)"; }
  [ -z "$absent" ] \
    || { rm -f "$RESTORE_TOC" "$RESTORE_FILTERED"; fail "database $NATIVE_DB_NAME still present after drop"; }
  super_psql postgres \
    "CREATE DATABASE \"$NATIVE_DB_NAME\" OWNER \"$NATIVE_DB_USER\" TEMPLATE template0" >&2 \
    || { rm -f "$RESTORE_TOC" "$RESTORE_FILTERED"; fail "could not recreate database $NATIVE_DB_NAME (does role '$NATIVE_DB_USER' exist? on a brand-new install run '$0 up' once first to provision the role, then retry)"; }
  new_oid=$(super_psql_scalar postgres \
    "SELECT oid FROM pg_database WHERE datname='$NATIVE_DB_NAME'") \
    || { rm -f "$RESTORE_TOC" "$RESTORE_FILTERED"; fail "could not read new OID of $NATIVE_DB_NAME"; }
  { [ -n "$new_oid" ] && [ "$new_oid" != "$old_oid" ]; } \
    || { rm -f "$RESTORE_TOC" "$RESTORE_FILTERED"; fail "recreated database OID did not change (old=$old_oid new=$new_oid)"; }
  ntables=$(super_psql_scalar "$NATIVE_DB_NAME" \
    "SELECT count(*) FROM pg_tables WHERE schemaname='public'") \
    || { rm -f "$RESTORE_TOC" "$RESTORE_FILTERED"; fail "could not count public tables in $NATIVE_DB_NAME"; }
  [ "$ntables" = "0" ] \
    || { rm -f "$RESTORE_TOC" "$RESTORE_FILTERED"; fail "fresh database is not empty ($ntables public tables) -- aborting before restore"; }
  say "EMPTY_DB PASS (old_oid=${old_oid:-none} new_oid=$new_oid, 0 public tables)"

  # --- preinstall the privileged extension as the superuser -------------------
  # (The destroy-core guards above keep their explicit temp `rm` for a minimal
  # diff to the proven slice-2 core; restore_preflight's EXIT trap backstops them.)
  super_psql "$NATIVE_DB_NAME" "CREATE EXTENSION vector" >&2 \
    || { rm -f "$RESTORE_TOC" "$RESTORE_FILTERED"; fail "CREATE EXTENSION vector failed -- is pgvector built against postgresql@17? (brew reinstall pgvector)"; }

  # --- restore as the voxint role, using the preflight's filtered TOC ---------
  # No --clean: the DB is freshly created empty, so a bare restore is the honest,
  # ownership-correct rebuild. The vector TOC entries were already filtered out by
  # restore_preflight so the unprivileged voxint role never recreates the extension.
  # The restore ran in a single transaction, so on failure it rolled back:
  # $NATIVE_DB_NAME is now empty (schema-less, vector extension present), the
  # previous database is already gone, and the dump file is untouched.
  step "Restoring $file into $NATIVE_DB_NAME (vector extension excluded)"
  "$NATIVE_PG_BINDIR/pg_restore" -L "$RESTORE_FILTERED" \
    --no-owner --single-transaction --exit-on-error \
    -h 127.0.0.1 -p "$NATIVE_PG_PORT" -U "$NATIVE_DB_USER" -d "$NATIVE_DB_NAME" "$file" \
    || fail "pg_restore failed -- prior database already dropped; the dump file is untouched. Retry with: $(printf '%q ' "$0" restore --fresh "$file")"
  rm -f "$RESTORE_TOC" "$RESTORE_FILTERED"

  restore_postmigrate
  rm -f "$(restore_marker)"
  say "restore --fresh complete: $NATIVE_DB_NAME rebuilt from $file (run: $0 up)"
  trap - EXIT
}

# ---------------------------------------------------------------------------
# Postgres major-version upgrade (#71 slice 2b): `upgrade-db`
# ---------------------------------------------------------------------------
# A dump/restore major upgrade that PRESERVES real data. It dumps the OLD running
# cluster with the NEW pg_dump over a private Unix socket, proves the archive
# restorable BEFORE touching pgdata, atomically renames the old cluster aside as a
# rollback, initdbs the new major, and rebuilds via the tested `fresh_restore`.
# One-major-forward only (new == old + 1). Reuses the restore machinery so the
# pgvector TOC filtering, superuser extension preinstall, single-transaction, and
# alembic gate all apply unchanged. Audience: non-technical single operators, so
# correctness + data-preservation + honest UX outrank speed. See the plan and
# docs/native-macos-preview.md for the full contract.

# Stop the managed Postgres launchd job (idempotent; bounded wait). Shared by the
# rollback paths, which may run while the new maintenance postmaster is up.
_stop_managed_postgres() {
  # Also removes the agent file (see agent_remove), so a stopped maintenance
  # Postgres does not come back at the next login.
  local rc=0
  agent_remove postgres || rc=$?
  [ "$rc" -ne 2 ] || return 1       # still loaded after ~10s: the caller must NOT move data
  return 0
}

# upgrade-db must own the ONLY postmaster on our port: refuse if any core service
# (api/worker/beat) is supervised, if the managed datastores are still loaded, or
# if anything is already listening on :$NATIVE_PG_PORT. Extends the restore gate.
require_stack_fully_down() {
  require_core_services_stopped
  local svc label loaded=
  for svc in $NATIVE_DATASTORES; do
    label=$(plist_label "$svc")
    if launchctl print "gui/$(id -u)/$label" >/dev/null 2>&1; then
      loaded="$loaded $svc"
    fi
  done
  [ -z "$loaded" ] \
    || fail "refusing upgrade: managed datastores still supervised:$loaded (run: $0 down)"
  ! postgres_reachable \
    || fail "refusing upgrade: something is already listening on Postgres :$NATIVE_PG_PORT -- stop it (run: $0 down) so upgrade-db owns the only server"
}

# Locate the OLD-major postgres binaries needed to RUN the old cluster for the
# dump. Precedence: an explicit VOXINT_NATIVE_OLD_PG_BINDIR override (validated to
# actually be the old major) -> brew's keg for postgresql@<old> -> the CURRENT
# bindir but ONLY in --rehearse (same-major cycle) -> else fail-closed with the
# install hint. Prints the bindir on stdout.
resolve_old_pg_bindir() {
  local old=$1 rehearse=$2 cand maj prefix
  if [ -n "${VOXINT_NATIVE_OLD_PG_BINDIR:-}" ]; then
    cand=$VOXINT_NATIVE_OLD_PG_BINDIR
    maj=$(bindir_pg_major "$cand") \
      || fail "VOXINT_NATIVE_OLD_PG_BINDIR=$cand has no usable postgres binary"
    [ "$maj" = "$old" ] \
      || fail "VOXINT_NATIVE_OLD_PG_BINDIR=$cand is Postgres v$maj, not the cluster's v$old"
    printf '%s\n' "$cand"; return 0
  fi
  if command -v brew >/dev/null 2>&1; then
    prefix=$(brew --prefix "postgresql@$old" 2>/dev/null) || prefix=""
    if [ -n "$prefix" ] && [ -x "$prefix/bin/postgres" ]; then
      maj=$(bindir_pg_major "$prefix/bin") || maj=""
      [ "$maj" = "$old" ] && { printf '%s\n' "$prefix/bin"; return 0; }
    fi
  fi
  if [ "$rehearse" = 1 ]; then
    maj=$(bindir_pg_major "$NATIVE_PG_BINDIR") || maj=""
    [ "$maj" = "$old" ] && { printf '%s\n' "$NATIVE_PG_BINDIR"; return 0; }
  fi
  fail "cannot locate the Postgres $old binaries needed to read the old cluster -- install them (brew install postgresql@$old) or set VOXINT_NATIVE_OLD_PG_BINDIR to their bin dir"
}

# One scalar SQL value as the cluster superuser (the OS user) over a PRIVATE Unix
# socket dir ($2). Mirrors super_psql_scalar but for the transient old server:
# non-zero exit on any probe/SQL error (ON_ERROR_STOP), empty stdout on no rows.
sock_psql_scalar() {
  "$1/psql" -h "$2" -p "$NATIVE_PG_PORT" -U "$(id -un)" \
    -d "$3" -v ON_ERROR_STOP=1 -w -tAc "$4"
}

# Refuse (over the running old server) if the managed cluster carries state a
# single-database dump cannot preserve: any non-template, non-system database
# other than $NATIVE_DB_NAME, or any extension in $NATIVE_DB_NAME beyond the
# expected plpgsql + vector. Fail-closed on a probe error.
source_inventory_gate() {
  local bindir=$1 sock=$2 extradb extraext
  extradb=$(sock_psql_scalar "$bindir" "$sock" postgres \
    "SELECT string_agg(datname, ', ') FROM pg_database WHERE datistemplate=false AND datname NOT IN ('postgres', '$NATIVE_DB_NAME')") \
    || fail "could not inventory databases on the old server"
  [ -z "$extradb" ] \
    || fail "refusing upgrade: the managed cluster carries extra databases a single-database dump cannot preserve: $extradb. This path upgrades only the '$NATIVE_DB_NAME' database -- back the others up separately and drop them, then retry."
  extraext=$(sock_psql_scalar "$bindir" "$sock" "$NATIVE_DB_NAME" \
    "SELECT string_agg(extname, ', ') FROM pg_extension WHERE extname NOT IN ('plpgsql', 'vector')") \
    || fail "could not inventory extensions on the old server"
  [ -z "$extraext" ] \
    || fail "refusing upgrade: the '$NATIVE_DB_NAME' database has unexpected extensions this path does not handle: $extraext. Only plpgsql + vector are supported -- remove them (or migrate manually) and retry."
}

# Conservative disk headroom check before the destructive cutover: the upgrade
# holds the old cluster + a full new cluster + the dump concurrently. Require room
# for a second full copy of the cluster plus ~100 MB slack. A missing/odd df/du
# WARNS and proceeds (a tool absence must not block a legitimate upgrade); a
# measured shortfall FAILS closed.
upgrade_disk_space_gate() {
  local used_kb avail_kb need_kb
  used_kb=$(du -sk "$NATIVE_PGDATA" 2>/dev/null | awk 'NR==1 {print $1}') || used_kb=""
  avail_kb=$(df -k "$VOXINT_NATIVE_HOME" 2>/dev/null | awk 'NR==2 {print $4}') || avail_kb=""
  case $used_kb in '' | *[!0-9]*)
    say "disk-space gate: could not measure $NATIVE_PGDATA -- skipping (proceed with care)"; return 0 ;;
  esac
  case $avail_kb in '' | *[!0-9]*)
    say "disk-space gate: could not measure free space under $VOXINT_NATIVE_HOME -- skipping"; return 0 ;;
  esac
  need_kb=$((used_kb * 2 + 102400))
  [ "$avail_kb" -ge "$need_kb" ] \
    || fail "refusing upgrade: not enough free space. The old cluster is ~$((used_kb / 1024)) MB; the upgrade needs ~$((need_kb / 1024)) MB free under $VOXINT_NATIVE_HOME but only ~$((avail_kb / 1024)) MB is available. Free some space and retry."
  say "disk-space gate OK: ~$((avail_kb / 1024)) MB free, ~$((need_kb / 1024)) MB needed"
}

# Print each retained pre-upgrade cluster dir ($NATIVE_PGDATA.pg<old>-<stamp>),
# one per line; return non-zero if there are none. (Bash 3.2: a non-matching glob
# stays literal, so guard every candidate with a -d test.)
_retained_upgrade_dirs() {
  local d found=1
  for d in "$NATIVE_PGDATA".pg*-*; do
    [ -d "$d" ] || continue
    printf '%s\n' "$d"; found=0
  done
  return "$found"
}

# True if an upgrade was interrupted and left a set-aside cluster (retained old or
# a preserved partial new) but no live one -- the shape `up` must refuse on.
_interrupted_upgrade_present() {
  local d
  for d in "$NATIVE_PGDATA".pg*-* "$NATIVE_PGDATA".failed-*; do
    [ -d "$d" ] && return 0
  done
  return 1
}

# Idempotent, filesystem-shape-driven rollback (auto via the EXIT trap, and the
# manual `upgrade-db --rollback`). Keyed on the retained dir's existence, so a
# second call is a no-op. NEVER deletes: a partial/current cluster is set aside as
# pgdata.failed-<stamp>. Runs inside a trap on the failure path, so it must never
# call fail()/exit (that would re-enter the EXIT trap); it reports via say().
_upgrade_rollback() {
  local old=$1 stamp=$2
  local retained=$NATIVE_PGDATA.pg$old-$stamp
  local setaside=$NATIVE_PGDATA.failed-$stamp
  if [ ! -d "$retained" ]; then
    say "rollback: no retained cluster at $retained -- nothing to restore (already rolled back?)"
    [ -d "$NATIVE_PGDATA" ] && rm -f "$(upgrade_marker)" "$(restore_marker)"
    return 0
  fi
  # Never move a live data directory. If the managed Postgres will not stop within
  # the timeout, or a postmaster.pid lingers on the current cluster, refuse to
  # rename anything and tell the operator to stop it and retry.
  if ! _stop_managed_postgres; then
    say "rollback: WARNING could not stop the managed Postgres within the timeout -- NOT moving any data directory (a live server would corrupt it). Stop it (run: $0 down), then retry: $0 upgrade-db --rollback"
    return 0
  fi
  if [ -e "$NATIVE_PGDATA" ]; then
    if [ -f "$NATIVE_PGDATA/postmaster.pid" ]; then
      say "rollback: WARNING $NATIVE_PGDATA still has a postmaster.pid (a server may be running) -- NOT moving it. Stop it (run: $0 down), then retry: $0 upgrade-db --rollback"
      return 0
    fi
    if [ -e "$setaside" ]; then
      say "rollback: WARNING $setaside already exists; leaving $NATIVE_PGDATA in place -- resolve manually"
      return 0
    fi
    if mv "$NATIVE_PGDATA" "$setaside"; then
      say "rollback: set aside the current cluster at $setaside (kept, never deleted)"
    else
      say "rollback: WARNING could not set aside $NATIVE_PGDATA -- resolve manually"
      return 0
    fi
  fi
  if [ ! -e "$NATIVE_PGDATA" ]; then
    if mv "$retained" "$NATIVE_PGDATA"; then
      # The old cluster is whole again: nothing half-built is left to guard.
      rm -f "$(upgrade_marker)" "$(restore_marker)"
      say "rollback: restored the pre-upgrade cluster (Postgres $old) to $NATIVE_PGDATA"
    else
      say "rollback: WARNING could not restore $retained -> $NATIVE_PGDATA -- resolve manually"
    fi
  fi
  say "rollback: to RUN it, install the Postgres $old binaries and point VOXINT_NATIVE_PG_BINDIR at them (brew install postgresql@$old), then: $0 up"
  return 0
}

# Manual `upgrade-db --rollback`: discover the retained cluster from the on-disk
# shape (refusing if there are several to disambiguate), then roll back.
_upgrade_manual_rollback() {
  local dirs n d name rest old stamp
  # A manual rollback replaces the database's data directory, so the app must not
  # be live against it: refuse unless api/worker/beat and the managed datastores
  # are all stopped (run: $0 down). The auto-rollback path does not gate on this --
  # it owns the maintenance Postgres it started and stops it itself.
  require_stack_fully_down
  dirs=$(_retained_upgrade_dirs) \
    || { say "no retained pre-upgrade cluster found -- nothing to roll back"; return 0; }
  n=$(printf '%s\n' "$dirs" | grep -c .)
  [ "$n" -eq 1 ] \
    || fail "found $n retained clusters; remove all but the one you want restored, then retry:
$dirs"
  d=$dirs
  name=${d##*/}                 # pgdata.pg<old>-<stamp>
  rest=${name#pgdata.pg}        # <old>-<stamp>
  old=${rest%%-*}               # <old>
  stamp=${rest#*-}              # <stamp> (contains '-' separators)
  _upgrade_rollback "$old" "$stamp"
}

# Pre-swap cleanup (EXIT trap for phase A, before anything destructive): stop the
# transient old server and remove the private socket + partial dump. Must NOT
# touch pgdata and must never exit.
_upgrade_preswap_cleanup() {
  local old_bindir=$1 sock=$2 partial=$3
  "$old_bindir/pg_ctl" -D "$NATIVE_PGDATA" -m fast -w stop >/dev/null 2>&1 || true
  [ -n "$sock" ] && rm -rf "$sock" 2>/dev/null
  [ -n "$partial" ] && rm -f "$partial" 2>/dev/null
  return 0
}

_upgrade_run() {
  local rehearse=$1 old new old_bindir sock log stamp partial final smaj datadir vio next
  managed_cluster || fail "no managed cluster to upgrade (see: $0 setup)"
  old=$(cluster_pg_major) \
    || fail "the managed cluster at $NATIVE_PGDATA looks damaged (unreadable/invalid PG_VERSION) -- see: $0 doctor"
  new=$(bindir_pg_major "$NATIVE_PG_BINDIR") \
    || fail "cannot determine the Postgres major of $NATIVE_PG_BINDIR/postgres -- see: $0 doctor"
  if [ "$old" = "$new" ]; then
    if [ "$rehearse" != 1 ]; then
      say "already on Postgres $new -- nothing to do"
      return 0
    fi
    say "rehearsal: forcing a same-major (v$old) upgrade cycle (mechanical proof only, not a real cross-major upgrade)"
  elif [ "$new" -lt "$old" ]; then
    fail "downgrades are not supported (cluster v$old -> binaries v$new): unsupported. To run your existing v$old data, reinstall postgresql@$old and point VOXINT_NATIVE_PG_BINDIR at it."
  else
    next=$((old + 1))
    [ "$new" -eq "$next" ] \
      || fail "only one-major-forward upgrades are supported (cluster v$old -> binaries v$new): unsupported. Upgrade one major at a time (install postgresql@$next first)."
  fi
  require_stack_fully_down
  old_bindir=$(resolve_old_pg_bindir "$old" "$rehearse")
  upgrade_disk_space_gate

  stamp=$(date +%Y-%m-%d-%H-%M-%S)
  mkdir -p "$VOXINT_NATIVE_HOME/logs" "$VOXINT_NATIVE_HOME/backups" "$VOXINT_NATIVE_HOME/run"
  sock=$(mktemp -d "${TMPDIR:-/tmp}/voxint-upgrade-sock.XXXXXX") || fail "mktemp -d failed"
  log=$VOXINT_NATIVE_HOME/logs/upgrade-old-pg-$stamp.log
  partial=$VOXINT_NATIVE_HOME/backups/voxint-pre-upgrade-$old-to-$new-$stamp.dump.partial
  final=${partial%.partial}

  # Darwin multithread-at-startup guard for the transient old postmaster + tools.
  export LC_ALL=C LANG=C

  # --- phase A: run the OLD server on a PRIVATE socket, prove it dumpable -------
  # Pre-swap cleanup trap: on ANY failure here, stop the old server and drop the
  # socket + partial. Nothing destructive has happened, so it must NOT touch pgdata.
  # The trap body reads globals rather than interpolating paths, so a path
  # containing a single quote can neither break the trap nor inject a command.
  _UPG_OLD_BINDIR=$old_bindir _UPG_SOCK=$sock _UPG_PARTIAL=$partial
  _UPG_OLD=$old _UPG_STAMP=$stamp
  trap '_upgrade_preswap_cleanup "$_UPG_OLD_BINDIR" "$_UPG_SOCK" "$_UPG_PARTIAL"' EXIT

  step "Starting the Postgres $old server on a private socket (direct pg_ctl, not launchd)"
  # pg_ctl re-parses -o through /bin/sh: $NATIVE_PG_PORT is validated numeric
  # (validate_native_inputs) and $sock is single-quoted so a stray metacharacter
  # in the mktemp socket dir cannot inject.
  _reject_control_chars "the upgrade socket path" "$sock" quote
  "$old_bindir/pg_ctl" -D "$NATIVE_PGDATA" \
    -o "-k '$sock' -c listen_addresses='' -p $NATIVE_PG_PORT" -w -l "$log" start \
    || fail "could not start the old Postgres $old server (see $log). A stale $NATIVE_PGDATA/postmaster.pid from an unclean shutdown can block this -- if no postgres is running, remove it and retry."

  datadir=$(sock_psql_scalar "$old_bindir" "$sock" postgres "SHOW data_directory") \
    || fail "could not query the old server over its private socket"
  [ "$datadir" = "$NATIVE_PGDATA" ] \
    || fail "the old server's data_directory ($datadir) is not the managed cluster ($NATIVE_PGDATA) -- refusing"
  smaj=$(sock_psql_scalar "$old_bindir" "$sock" postgres \
    "SELECT current_setting('server_version_num')::int / 10000") \
    || fail "could not read the running old server's version"
  [ "$smaj" = "$old" ] \
    || fail "the running old server reports v$smaj but PG_VERSION says v$old -- refusing (inconsistent cluster)"
  source_inventory_gate "$old_bindir" "$sock"
  vio=$(sock_psql_scalar "$old_bindir" "$sock" "$NATIVE_DB_NAME" \
    "SELECT round(('[1,0,0]'::vector <-> '[0,1,0]'::vector)::numeric, 3)") \
    || fail "pgvector I/O round-trip failed on the old '$NATIVE_DB_NAME' database -- is pgvector present there? refusing before any dump"
  say "old server OK: v$old at $NATIVE_PGDATA, pgvector round-trip = $vio"

  step "Dumping '$NATIVE_DB_NAME' with the Postgres $new pg_dump over the private socket"
  "$NATIVE_PG_BINDIR/pg_dump" -Fc --exclude-extension=vector --quote-all-identifiers \
    -h "$sock" -p "$NATIVE_PG_PORT" -U "$(id -un)" "$NATIVE_DB_NAME" > "$partial" \
    || fail "pg_dump failed -- pgdata is untouched (nothing renamed); the old server is stopped and the partial dump removed."
  mv "$partial" "$final" || fail "could not finalize the pre-upgrade dump at $final"
  chmod 600 "$final" 2>/dev/null || true

  # Prove the dump is a restorable voxint archive BEFORE touching pgdata.
  local toc
  toc=$(mktemp "${TMPDIR:-/tmp}/voxint-upgrade-toc.XXXXXX") || fail "mktemp failed"
  "$NATIVE_PG_BINDIR/pg_restore" --list "$final" > "$toc" 2>/dev/null \
    || { rm -f "$toc"; fail "the pre-upgrade dump is not a valid pg_restore archive: $final"; }
  grep -qE 'TABLE .* alembic_version( |$)' "$toc" \
    || { rm -f "$toc"; fail "the pre-upgrade dump has no alembic_version table -- refusing (dump looks incomplete)"; }
  grep -qE 'TABLE .* pipeline_runs( |$)' "$toc" \
    || { rm -f "$toc"; fail "the pre-upgrade dump has no pipeline_runs table -- refusing (dump looks incomplete)"; }
  rm -f "$toc"
  say "pre-upgrade dump verified restorable: $final"

  step "Stopping the old Postgres $old server before the cutover"
  "$old_bindir/pg_ctl" -D "$NATIVE_PGDATA" -m fast -w stop \
    || fail "could not cleanly stop the old server -- refusing to rename a live data directory"
  [ ! -f "$NATIVE_PGDATA/postmaster.pid" ] \
    || fail "old server postmaster.pid still present after stop -- refusing to rename a live data directory"
  rm -rf "$sock"

  # --- phase B: atomic cutover; swap the pre-swap trap for the rollback trap ----
  local retained=$NATIVE_PGDATA.pg$old-$stamp
  [ ! -e "$retained" ] \
    || fail "rollback destination $retained already exists -- refusing to overwrite it"
  # Arm the rollback trap BEFORE the destructive rename, not after: the old server
  # is already stopped and the socket gone, and _upgrade_rollback is keyed on the
  # retained dir -- which does not exist yet -- so a failure/termination in the
  # gap before the mv makes it a safe no-op (pgdata untouched). This leaves no
  # window where a crash between the two traps has NO recovery trap armed.
  trap '_upgrade_rollback "$_UPG_OLD" "$_UPG_STAMP"' EXIT
  # Survives a crash or restart (the trap does not): `up` refuses while it is
  # present, and _upgrade_rollback clears it once the old cluster is back.
  printf '%s\n' "$retained" > "$(upgrade_marker)" || fail "could not write $(upgrade_marker)"
  mv "$NATIVE_PGDATA" "$retained" || fail "could not rename $NATIVE_PGDATA -> $retained"

  step "Initializing the new Postgres $new cluster"
  init_cluster
  local media_root
  media_root=$(resolved_media_root_or_fail) \
    || fail "could not resolve MEDIA_ROOT for the new cluster"
  bootstrap_service postgres "$media_root" maintenance
  wait_for_postgres || fail "the new Postgres $new cluster did not come up (see $(service_log postgres))"
  ensure_database                   # voxint role + empty db + vector ext (fresh_restore needs the role)

  step "Restoring the dump into the new Postgres $new cluster"
  # SUBSHELL: fresh_restore clears the EXIT trap on success (trap - EXIT); scoping
  # it here keeps that from clearing OUR rollback trap.
  ( fresh_restore "$final" ) \
    || fail "restore into the new cluster failed -- rolling back to Postgres $old"

  trap - EXIT                       # success: disarm the rollback
  rm -f "$(upgrade_marker)"
  step "Upgrade complete: Postgres $old -> $new"
  say "run: $0 up"
  say "the pre-upgrade cluster is retained at $retained"
  say "  (delete it once you have confirmed a good run: rm -rf \"$retained\")"
}

cmd_upgrade_db() {
  require_macos
  load_state
  local rehearse=0 rollback=0
  while [ $# -gt 0 ]; do
    case $1 in
      --rehearse) rehearse=1 ;;
      --rollback) rollback=1 ;;
      -*) fail "unknown upgrade-db option: $1 (usage: $0 upgrade-db [--rehearse | --rollback])" ;;
      *)  fail "upgrade-db takes no positional arguments (got: $1)" ;;
    esac
    shift
  done
  { [ "$rehearse" = 1 ] && [ "$rollback" = 1 ]; } \
    && fail "--rehearse and --rollback are mutually exclusive"
  if [ "$rollback" = 1 ]; then
    _upgrade_manual_rollback
    return
  fi
  _upgrade_run "$rehearse"
}

# ---------------------------------------------------------------------------
# Doctor
# ---------------------------------------------------------------------------
doctor_report() {
  # $1 = PASS/FAIL/SKIP, $2 = message
  printf '  [%s] %s\n' "$1" "$2" >&2
  [ "$1" = "FAIL" ] && DOCTOR_RC=1
  return 0
}

# Canonical absolute form of a directory (resolves `..`, doubled/trailing
# separators, and symlinks) so two spellings of the SAME directory compare
# equal. Bash 3.2/BSD-safe via a subshell `cd ... && pwd -P`. Falls back to the
# raw value when the path is not a reachable directory (e.g. a foreign
# postmaster's data_directory that does not exist on this host) so a genuine
# mismatch still reads as a mismatch. NATIVE_PGDATA is $VOXINT_NATIVE_HOME/pgdata
# unnormalized, and Postgres normalizes what `SHOW data_directory` returns, so a
# literal string compare would mislabel the managed cluster as foreign whenever
# the operator set a non-canonical VOXINT_NATIVE_HOME.
canonical_dir() {
  ( cd "$1" 2>/dev/null && pwd -P ) || printf '%s' "$1"
}

cmd_doctor() {
  DOCTOR_RC=0
  load_state
  local venv bin su cmaj bmaj datadir

  step "Tooling"
  if [ "$(uname -s)" = "Darwin" ] && [ "$(uname -m)" = "arm64" ]; then
    doctor_report PASS "macOS on Apple Silicon"
  else
    doctor_report FAIL "not macOS/arm64 ($(uname -s)/$(uname -m)) -- the native tier cannot run here"
  fi
  command -v uv >/dev/null 2>&1 \
    && doctor_report PASS "uv present" || doctor_report FAIL "uv missing"
  command -v brew >/dev/null 2>&1 \
    && doctor_report PASS "Homebrew present" || doctor_report FAIL "Homebrew missing"
  for bin in ffmpeg ffprobe; do
    if PATH="$NATIVE_BREW_PREFIX/bin:$PATH" command -v "$bin" >/dev/null 2>&1; then
      doctor_report PASS "$bin present"
    else
      doctor_report FAIL "$bin missing -- brew install ffmpeg (the PREPARE stage needs it)"
    fi
  done

  step "Datastore binaries"
  # Report the presence + actual major (the "Cluster + datastores" step compares
  # it against the on-disk cluster); avoid asserting a hardcoded "@17" that would
  # misdescribe an overridden bindir pointing at another major.
  [ -x "$NATIVE_PG_BINDIR/postgres" ] \
    && doctor_report PASS "Postgres server binaries at $NATIVE_PG_BINDIR (v$(bindir_pg_major "$NATIVE_PG_BINDIR" 2>/dev/null || printf '?'))" \
    || doctor_report FAIL "Postgres server binaries missing at $NATIVE_PG_BINDIR -- run: $0 setup"
  [ -x "$NATIVE_BREW_PREFIX/bin/redis-server" ] \
    && doctor_report PASS "redis-server present" \
    || doctor_report FAIL "redis-server missing -- run: $0 setup"

  step "Core venv"
  venv=$(core_venv)
  if [ -x "$venv/bin/python" ]; then
    doctor_report PASS "core venv present ($venv)"
    "$venv/bin/python" -c "import voxint" >/dev/null 2>&1 \
      && doctor_report PASS "voxint importable in the core venv" \
      || doctor_report FAIL "voxint not importable in the core venv -- run: $0 setup"
    [ -x "$venv/bin/alembic" ] \
      && doctor_report PASS "alembic present" \
      || doctor_report FAIL "alembic missing in the core venv -- run: $0 setup"
    [ -x "$venv/bin/celery" ] \
      && doctor_report PASS "celery present" \
      || doctor_report FAIL "celery missing in the core venv -- run: $0 setup"
  else
    doctor_report FAIL "core venv missing ($venv) -- run: $0 setup"
  fi

  step "Cluster + datastores"
  if managed_cluster; then
    doctor_report PASS "private cluster initialized ($NATIVE_PGDATA)"
    # Offline major-skew check (same gate `up` enforces): the cluster's on-disk
    # major vs the installed binaries' major. FAIL here means `up` will refuse.
    cmaj=$(cluster_pg_major) || cmaj=
    bmaj=$(bindir_pg_major "$NATIVE_PG_BINDIR") || bmaj=
    if [ -z "$cmaj" ]; then
      doctor_report FAIL "cluster PG_VERSION unreadable/invalid at $NATIVE_PGDATA -- the cluster may be damaged"
    elif [ -z "$bmaj" ]; then
      doctor_report FAIL "cannot read the Postgres major of $NATIVE_PG_BINDIR/postgres"
    elif [ "$cmaj" = "$bmaj" ]; then
      doctor_report PASS "cluster major (v$cmaj) matches the installed binaries"
    else
      doctor_report FAIL "cluster is v$cmaj but the installed binaries are v$bmaj -- $0 up will refuse; reinstall postgresql@$cmaj to run the existing data, or upgrade the cluster with: $0 upgrade-db"
    fi
  else
    doctor_report SKIP "no managed cluster -- $0 up will expect operator-provided datastores"
  fi
  if wait_for_postgres_once; then
    doctor_report PASS "Postgres reachable on :$NATIVE_PG_PORT"
    # Reachability alone does not prove the postmaster holding the port is OUR
    # managed cluster -- a foreign Postgres (e.g. a default Homebrew install)
    # could be squatting :$NATIVE_PG_PORT. When we manage a cluster on disk,
    # assert its data_directory matches (mirrors the restore_preflight guard).
    # Aggregate through doctor_report -- never fail/exit, so later checks still
    # run. An operator-provided datastore (no managed cluster) legitimately
    # lives elsewhere, so only assert when managed_cluster is true.
    if managed_cluster; then
      if datadir=$(super_psql_scalar postgres "SHOW data_directory"); then
        if [ "$(canonical_dir "$datadir")" = "$(canonical_dir "$NATIVE_PGDATA")" ]; then
          doctor_report PASS "the postmaster on :$NATIVE_PG_PORT is the managed cluster"
        else
          doctor_report FAIL "the postmaster on :$NATIVE_PG_PORT is NOT the managed cluster (data_directory=$datadir, expected $NATIVE_PGDATA) -- a foreign Postgres is holding the port; stop it or move VOXINT_NATIVE_PG_PORT"
        fi
      else
        doctor_report FAIL "could not query data_directory on the postmaster at :$NATIVE_PG_PORT -- cannot confirm it is the managed cluster"
      fi
    fi
    su=$(id -un)
    if "$NATIVE_PG_BINDIR/psql" -h 127.0.0.1 -p "$NATIVE_PG_PORT" -U "$su" -d postgres -tAc \
        "SELECT 1 FROM pg_available_extensions WHERE name='vector'" 2>/dev/null | grep -q 1; then
      doctor_report PASS "pgvector available to the cluster"
    else
      doctor_report FAIL "pgvector NOT available to the cluster -- brew reinstall pgvector (must build against postgresql@17)"
    fi
  else
    doctor_report SKIP "Postgres not running on :$NATIVE_PG_PORT -- $0 up"
  fi
  if redis_ping_once; then
    doctor_report PASS "Redis reachable on :$NATIVE_REDIS_PORT"
  else
    doctor_report SKIP "Redis not running on :$NATIVE_REDIS_PORT -- $0 up"
  fi

  step "MEDIA_ROOT"
  local envf=$REPO_ROOT/.env raw resolved
  raw=""
  [ -f "$envf" ] && raw=$(env_value_from_file MEDIA_ROOT "$envf")
  [ -n "$raw" ] || raw=${VOXINT_NATIVE_MEDIA_ROOT:-./media}
  if resolved=$(resolve_media_root "$raw" 2>/dev/null); then
    doctor_report PASS "MEDIA_ROOT=$raw resolves to $resolved"
  else
    doctor_report SKIP "MEDIA_ROOT=$raw not created yet ($0 up creates it)"
  fi
  # metal reads the SAME .env MEDIA_ROOT and resolves it against the SAME repo
  # root, so the two launchers land on the identical physical dir by construction.
  say "  (the model launcher reads the same MEDIA_ROOT from $envf)"

  step "Review-console islands"
  if [ -f "$(app_manifest_path)" ]; then
    doctor_report PASS "console islands staged ($(app_manifest_path))"
  else
    doctor_report FAIL "console islands not staged -- run: $0 setup (the console will not hydrate)"
  fi
  local version="" have_node=0
  version=$(checkout_version) || version=""
  command -v node >/dev/null 2>&1 && command -v npm >/dev/null 2>&1 && have_node=1
  if [ -n "$version" ] && frontend_matches_release "$REPO_ROOT" "$version"; then
    doctor_report PASS "console code matches release v$version: setup uses the prebuilt console from the voxint $version wheel, so Node is not needed"
  elif [ "$have_node" = 1 ]; then
    doctor_report PASS "console code differs from release v${version:-?} (or the tag is not in this clone): setup builds it with node $(node --version 2>/dev/null)"
  elif [ -f "$(app_manifest_path)" ]; then
    doctor_report SKIP "console code differs from release v${version:-?} and node/npm are missing: the staged console stays as it is; a re-run of setup cannot rebuild it without Node 22"
  else
    doctor_report FAIL "console code differs from release v${version:-?} (or the tag is not in this clone) and node/npm are missing: check out a release (git checkout v<version>) or install Node 22, then run: $0 setup"
  fi

  step "Unfinished maintenance"
  local unfinished
  if unfinished=$(unfinished_maintenance); then
    doctor_report FAIL "$unfinished"
  else
    doctor_report PASS "no unfinished upgrade-db or restore --fresh"
  fi

  step "Restart recovery"
  local rstate
  # shellcheck disable=SC2046
  rstate=$(restart_state "$(launchd_disabled_overrides)" $(expected_agent_services))
  case $rstate in
    ok)   doctor_report PASS "$(restart_message "$rstate" "$(restart_mode)")" ;;
    none) doctor_report SKIP "$(restart_message "$rstate")" ;;
    *)    doctor_report FAIL "$(restart_message "$rstate")" ;;
  esac

  step "Semantic search weights"
  # Transcript semantic search (issue #121) is on by default, but it needs the
  # vendored MiniLM ONNX weights. The Docker image bakes them; a native install
  # must fetch the minilm-onnx-v1 asset and point VOXINT_MINILM_ONNX_PATH /
  # VOXINT_MINILM_TOKENIZER_PATH at the files. Use the app's own probe so this
  # check resolves paths exactly as the worker and CLI do -- against the SAME
  # convention paths the env files carry, so doctor and the services agree.
  export VOXINT_MINILM_ONNX_PATH="$NATIVE_MINILM_ONNX_PATH"
  export VOXINT_MINILM_TOKENIZER_PATH="$NATIVE_MINILM_TOKENIZER_PATH"
  venv=$(core_venv)
  if [ -x "$venv/bin/python" ]; then
    if "$venv/bin/python" -c \
        "import sys; from voxint.embeddings.onnx_embedder import minilm_artifacts_available; sys.exit(0 if minilm_artifacts_available() else 1)" \
        >/dev/null 2>&1; then
      doctor_report PASS "MiniLM ONNX weights present -- transcript semantic search will index"
    else
      doctor_report FAIL "MiniLM ONNX weights not found -- transcript semantic search is on by default but cannot index; fetch the minilm-onnx-v1 asset and set VOXINT_MINILM_ONNX_PATH / VOXINT_MINILM_TOKENIZER_PATH, then run: voxint embed backfill"
    fi
  else
    doctor_report SKIP "core venv missing -- cannot check semantic-search weights ($0 setup)"
  fi

  step "Model services"
  if models_delegated; then
    if [ -f "$(metal_script)" ]; then
      doctor_report PASS "delegating to $(metal_script) doctor (output below)"
      bash "$(metal_script)" doctor || DOCTOR_RC=1
    else
      doctor_report FAIL "model launcher not found at $(metal_script)"
    fi
  else
    doctor_report SKIP "--no-models: model services are managed elsewhere"
  fi

  if [ "$DOCTOR_RC" -eq 0 ]; then
    step "doctor: all checks passed"
  else
    step "doctor: FAILURES above"
  fi
  return "$DOCTOR_RC"
}

# Single-shot reachability probes for doctor (the up-path versions block up to
# 60s; doctor must report current state, not wait).
wait_for_postgres_once() {
  if [ -x "$NATIVE_PG_BINDIR/pg_isready" ]; then
    "$NATIVE_PG_BINDIR/pg_isready" -h 127.0.0.1 -p "$NATIVE_PG_PORT" -q && return 0
    return 1
  fi
  port_in_use "$NATIVE_PG_PORT"
}

redis_ping_once() {
  local cli=$NATIVE_BREW_PREFIX/bin/redis-cli
  [ -x "$cli" ] || cli=redis-cli
  if command -v "$cli" >/dev/null 2>&1 || [ -x "$cli" ]; then
    [ "$("$cli" -h 127.0.0.1 -p "$NATIVE_REDIS_PORT" ping 2>/dev/null)" = "PONG" ]
    return
  fi
  port_in_use "$NATIVE_REDIS_PORT"
}

# ---------------------------------------------------------------------------
# Foreground run (debugging)
# ---------------------------------------------------------------------------
cmd_run() {
  local svc=${1:-} mode=${2:-} media_root line oldifs
  [ -n "$svc" ] || fail "usage: $0 run <api|worker|beat> --foreground"
  case $svc in api|worker|beat) : ;; *) fail "run supports api|worker|beat (datastores go through: $0 up)" ;; esac
  [ "$mode" = "--foreground" ] \
    || fail "only --foreground is supported (background runs go through: $0 up)"
  load_state
  media_root=$(resolved_media_root_or_fail)
  # Same env assembly the supervised env files use -- the debug path may not drift.
  while IFS= read -r line; do
    [ -n "$line" ] && export "${line?}"
  done <<EOF
$(native_service_env "$svc" "$media_root")
EOF
  cd "$REPO_ROOT"
  # Rebuild argv from the one-per-line output. IFS=newline keeps args with
  # spaces intact (a venv path under a spaced $HOME); noglob stops a stray
  # metachar in a path from expanding.
  oldifs=$IFS
  set -f
  IFS='
'
  # shellcheck disable=SC2046
  set -- $(native_program_args "$svc")
  set +f
  IFS=$oldifs
  exec "$@"
}

# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
main() {
  local cmd oldifs
  # Strip a LEADING --no-models (the common `tool --flag cmd` habit) before we
  # pick the subcommand, so `voxint-native --no-models up` is not mistaken for a
  # command named --no-models.
  while [ "${1:-}" = "--no-models" ]; do
    NATIVE_WITH_MODELS=0
    shift
  done
  cmd=${1:-}
  [ $# -gt 0 ] && shift
  # Also pull a TRAILING/interspersed --no-models out of the remaining args (it
  # applies to the delegating commands and is harmless elsewhere): flip the
  # module flag, then rebuild the positional args without it. Same IFS=newline
  # rebuild cmd_run uses -- array-free for Bash 3.2.
  if no_models_flag_present "$@"; then
    NATIVE_WITH_MODELS=0
    oldifs=$IFS
    set -f
    IFS='
'
    # shellcheck disable=SC2046
    set -- $(args_without_no_models "$@")
    set +f
    IFS=$oldifs
  fi
  # Fail closed on any unsafe operator-settable value before it reaches a shell,
  # SQL, a plist, or bash arithmetic. Runs for every subcommand.
  validate_native_inputs
  case $cmd in
    setup)   cmd_setup "$@" ;;
    up)      cmd_up "$@" ;;
    down)    cmd_down "$@" ;;
    status)  cmd_status "$@" ;;
    logs)    cmd_logs "$@" ;;
    doctor)  cmd_doctor "$@" ;;
    backup)  cmd_backup "$@" ;;
    restore) cmd_restore "$@" ;;
    upgrade-db) cmd_upgrade_db "$@" ;;
    run)     cmd_run "$@" ;;
    rotate-logs) cmd_rotate_logs "$@" ;;
    *)
      say "voxint-native.sh -- native (no-Docker) core control plane for macOS/arm64"
      say "usage: $0 <setup|up|down|status|logs|doctor|backup|restore|upgrade-db|run|rotate-logs> [--no-models]"
      say "  setup                 brew datastores + core venv + islands + cluster + secrets"
      say "  up / down             start/stop Postgres+Redis+api/worker/beat under launchd"
      say "                        (up provisions the db and runs alembic upgrade head first,"
      say "                        and installs login agents so the stack starts again after"
      say "                        a restart; down removes them)"
      say "  status                supervision state + /healthz + datastore reachability"
      say "  logs <svc> [-f]       show/follow a service log"
      say "  doctor                environment checks"
      say "  backup                pg_dump -Fc into backups/"
      say "  restore <file>        pg_restore a dump (replace-in-place)"
      say "  restore --fresh <file>  DESTRUCTIVE: drop+rebuild the db from a dump"
      say "                        (services must be down; the dump is the schema source)"
      say "  upgrade-db            major-version upgrade (one forward, e.g. 17->18):"
      say "                        dump/restore preserving data; old cluster kept as rollback"
      say "  upgrade-db --rollback   restore the retained pre-upgrade cluster"
      say "  upgrade-db --rehearse   maintainer self-test (same-major dump/restore cycle)"
      say "  run <svc> --foreground  debug api|worker|beat in the foreground"
      say "  rotate-logs           copytruncate-rotate oversized service logs"
      say "                        (also runs daily via launchd once 'up' has run)"
      say "  --no-models           skip driving scripts/metal/voxint-metal.sh"
      say "                        (setup/up/down/status/doctor); models run elsewhere"
      exit 1
      ;;
  esac
}

if [ "${VOXINT_NATIVE_LIB:-}" != "1" ]; then
  main "$@"
fi
