# Native macOS preview (no Docker): technical preview

**Status: technical preview.** This runs the Voxint stack on macOS/arm64
**without Docker Desktop**, under `launchd`, from a single launcher. It is aimed
at operators for whom Docker Desktop is a barrier. It is **not** the packaged,
signed, non-technical release; that is a later child of the epic (#73). Expect
to run a few shell commands and to read `doctor` output when something is off.

It keeps the current architecture unchanged (PostgreSQL 17 + pgvector, Redis,
the API server, the Celery worker, and Celery beat) and only proves the native
lifecycle end to end. Nothing about the pipeline, the models, or the numerics
differs from the Docker stack; only the process supervisor does.

The launcher is `scripts/native/voxint-native.sh`. It is the core-stack
counterpart to `scripts/metal/voxint-metal.sh` (which supervises the three
**model** services on Apple Silicon). By default `voxint-native` also drives the
metal launcher, so **one command brings up the whole preview**: core plus
whisper/pyannote/titanet.

## What you need

- macOS 14 or later on **Apple Silicon** (arm64).
- [Homebrew](https://brew.sh): the launcher `brew install`s `postgresql@17`,
  `pgvector`, and `redis` (their binaries only; the cluster it runs is its own).
- [uv](https://docs.astral.sh/uv/): builds the Python venvs.
- `ffmpeg` / `ffprobe` on `PATH` (`brew install ffmpeg`): the PREPARE stage.
- **Node is not needed for a release checkout.** The review console is
  JavaScript that has to be built once. When your checkout's `frontend/`
  folder is identical to the release tag for its version (for example, you
  cloned the repo and ran `git checkout v0.52.0`), `setup` copies the prebuilt
  console from that release's `voxint` package on PyPI instead of building it.
  A development checkout whose console code differs from the release is built
  from source, and that needs **Node 22** (`brew install node@22`, then put it
  on your `PATH`). Without Node in that case, `setup` still completes, but the
  console will not load until you install Node and re-run `setup`, or check out
  a release tag. A shallow clone (`git clone --depth 1`) has no tags, so it
  always counts as a development checkout, and so does one with a git-ignored
  `frontend/.env*` file (Vite reads those when it builds).

  **What you are trusting.** `setup` fetches exactly `voxint==<version>` from
  PyPI (`https://pypi.org/simple`) over HTTPS. It ignores your own uv and pip
  index settings, accepts a wheel only, and checks that every file the
  console's manifest names is present before it swaps the console in. It does
  not compare the wheel against an independent checksum, because the release
  does not publish one: the wheel is built and uploaded after the tag. That is
  the same trust you place in PyPI when you run `pip install voxint`. There is
  no switch to build from source instead while `frontend/` matches the tag.

Run `scripts/native/voxint-native.sh doctor` at any time; it checks all of the
above (plus the cluster, the pgvector extension, port reachability, staged
islands, and MEDIA_ROOT) and exits non-zero if anything is wrong.

## Install and run

```bash
# 1. One-time setup: brew datastore binaries, the core venv, the review-console
#    islands, a PRIVATE Postgres cluster, generated secrets, AND the model tier
#    (weights download, needs network). Re-runnable and idempotent.
scripts/native/voxint-native.sh setup

# 2. Bring the whole preview up under launchd (core + models). This provisions
#    the role/db/extension, runs `alembic upgrade head` BEFORE the app starts,
#    checks frontend asset freshness against the current git HEAD (advisory, not
#    blocking), starts services, verifies the worker connects to the broker
#    (15s timeout), then opens the console in your browser.
scripts/native/voxint-native.sh up

# 3. Check readiness (supervision state, /healthz, datastore reachability, and
#    the delegated model-service status).
scripts/native/voxint-native.sh status
```

> Hardware GPU telemetry (the `/healthz` `resources` block and the `voxint
> doctor` resource readout) is NVIDIA/NVML-only. Apple Silicon has no NVML, so
> the GPU telemetry reports `unsupported` and `voxint doctor` shows the GPU as
> unavailable. That is expected on this path, not a failure; CPU and admission
> telemetry still report normally.

```bash

# 4. Stop everything (data is left intact).
scripts/native/voxint-native.sh down
```

Everything the launcher owns lives under `~/.voxint-native/`
(`venv`, `pgdata`, `logs`, `run`, `backups`, and `state.env`), plus one small
`launchd` file per service in `~/Library/LaunchAgents/`
(`com.voxint.native.*.plist` and, for the model services,
`com.voxint.metal.*.plist`). Uninstalling is `down` (which removes the
`LaunchAgents` files) followed by `rm -rf ~/.voxint-native ~/.voxint-metal`.

### After a restart

`up` installs each service as a login agent in `~/Library/LaunchAgents/`. macOS
loads that folder every time you log in, so after a restart or a log-out the
whole preview starts again on its own **once you log in**. It does not start at
the login window before anyone has logged in. For a Mac that should come back
unattended after a power cut, turn on automatic login for your account
(**System Settings**, **Users & Groups**, **Automatically log in as**).

`down` removes the login agents, so a stack you stopped stays stopped after a
restart. `status` and `doctor` both say in one sentence whether Voxint will
start again after a restart, and what to run if it will not.

The first `up` makes macOS show a **Background Items Added** notification, and
the services appear under **System Settings**, **General**, **Login Items**,
**Allow in the Background**. The core services start through the system shell,
so they may be listed as **sh**; the model services may be listed as
**python**. Leave them switched on: a service switched off there does not
start at login, and the next `up` stops with an error that says so. If a
service was switched off with `launchctl disable`, `doctor` reports it and
prints the `launchctl enable` command that turns it back on.

If your Postgres and Redis are your own rather than the private ones `setup`
creates, Voxint does not start them: they must also be running by the time
you log in. `status` and `doctor` say so in that case.

**After `git pull`, run `up` before the next restart.** The API, worker and
beat run the code in your checkout. If a pull brings database changes and the
Mac restarts before you run `up`, those three services do not start: each one
writes `not starting: this checkout has database changes that have not been
applied yet` to its log under `~/.voxint-native/logs/` and tries again about
every 10 seconds. `status` shows them as `restarting (last exit 78)`. Run
`up`, which applies the changes and starts them.

**`down` reports a service that will not stop.** If a service is still
running 10 seconds after `down` asks it to stop, `down` says which one, keeps
that service's login agent (removing the file would not stop it), finishes the
rest, and exits non-zero. Run `down` again.

> Upgrading from an earlier preview: older releases kept these files in
> `~/.voxint-native/run/` and `~/.voxint-metal/run/`, where macOS does not look
> at login, so those installs did not come back after a restart. Run `up` once
> after updating; it moves the agents and deletes the old files.

**Next: the first-run walkthrough.** Once the console is up, the in-browser
onboarding is the same for every deployment: follow the setup wizard and guided
tutorial in [onboarding.md](onboarding.md), then the day-to-day operator guides in
[how-to/README.md](how-to/README.md).

**Secret hygiene.** The `~/.voxint-native` tree is created mode `0700`, and every
file that carries a secret is `0600`: `state.env` (the generated `DB_PASSWORD` /
`VOXINT_PASSWORD` / `CSRF_SECRET`), the per-service env files `run/<service>.env`
(the `DATABASE_URL` with its password, plus `VOXINT_PASSWORD` and `CSRF_SECRET`),
and the `pg_dump` archives under `backups/` (a full copy of the
database in the clear). The `.tar` backups `backup` now writes in your media
folder are `0600` too, and their folder `0700`. So credentials and data stay readable only by your own
account, not by other local users. The `launchd` files in
`~/Library/LaunchAgents/` carry no secrets: each one starts its service through
`/bin/sh`, which reads that service's `run/<service>.env` and then runs it. This hardening is tracked in
[the 2026-08-18 security audit](https://github.com/bengizmo/voxint/blob/main/docs/security/audit-2026-08-18.md).

### Ports and isolation

The private cluster and Redis default to Postgres `5432` / Redis `6379` /
API `8080`, but `setup` moves each off a collision and records the chosen value
in `state.env`, so the native stack never fights an existing brew Postgres or a
running Docker stack. `status` and `doctor` report the ports actually in use.

### Running the models elsewhere (`--no-models`)

Pass `--no-models` (or set `VOXINT_NATIVE_WITH_MODELS=0`) on
`setup`/`up`/`down`/`status`/`doctor` to skip driving the metal launcher, for
when the model services run on other hardware. Point the core at them by setting
`VOXINT_NATIVE_ASR_URL` / `VOXINT_NATIVE_DIARIZER_URL` /
`VOXINT_NATIVE_EMBEDDER_URL` before `up` (these default to the metal launcher's
loopback ports and are written into each service's env file at `up`; launchd
inherits no ambient env, so a bare `ASR_URL` in your shell would be ignored). **Submissions
fail until the model services are reachable**, whichever way you run them.

Both the flag and any URL override are read on every `up`, so re-run `up` after
changing them.

The launcher validates the operator-settable `VOXINT_NATIVE_*` values on every
subcommand and **fails closed with a clear message** on an unsafe one: ports must
be `1..65535`, `VOXINT_NATIVE_DB_USER` / `VOXINT_NATIVE_DB_NAME` must be plain SQL
identifiers (`[A-Za-z_][A-Za-z0-9_]*`), the log-rotation sizes must be positive
integers, and no override that is written into a service env file or plist (the model URLs, the DB
password, `VOXINT_NATIVE_HOME`, the brew prefix / PG bindir) may contain a
newline. This keeps a stray or malformed value from reaching a shell, the
database, or a launchd env record: you will get an `ERROR:` line instead of a
surprising failure deep in `up`.

### MEDIA_ROOT

Both launchers read `MEDIA_ROOT` from the repo `.env` and resolve it against the
repo root (physically, via `pwd -P`), so the core and the models land on the
**identical** media directory by construction. The native launcher falls back to
`./media` when there is no `.env`; the metal launcher **requires** the `.env`
(create one with `scripts/install.sh`). Without it, the core comes up but the
delegated model `up` fails with the metal launcher's own message; the core
stays healthy, and submissions just fail until the models are up.

## Honest runtime cost

On the Apple-Silicon metal tier the model services run on CPU/Metal, not a
datacenter GPU. **Long recordings take a while**: transcription and diarization
of an hour of audio are minutes of compute rather than seconds, and the first
pyannote run pays a one-time Metal shader warm-up. This preview proves the
native lifecycle; it does not try to match GPU throughput. Submit a short clip
first to confirm the pipeline flows before queuing anything long.

## Upgrade path

Upgrading is re-running the same two commands after pulling new code:

```bash
git pull
scripts/native/voxint-native.sh setup   # updates the venv + re-stages the console (idempotent)
scripts/native/voxint-native.sh up       # alembic upgrade head runs first
```

Run `down` first, or at least `up` before the Mac next restarts (see
[After a restart](#after-a-restart)). `setup` reuses the existing ports and
secrets from `state.env` and only rebuilds what changed; `up` runs `alembic upgrade head`, which **no-ops when already at
head**, so your data survives the upgrade untouched. Take a backup first if you
want a safety net (below).

`setup` **overlays** the rebuilt console islands rather than wiping the old ones,
so a console open in your browser keeps working until `up` restarts the API with
the new build; reload the page after `up` to pick it up. (Superseded hashed
bundles linger unreferenced under `static/app/`; harmless, since the manifest only
ever points at the current build.)

### Postgres major-version mismatch

The two commands above upgrade the *application*. They do **not** move your data
to a new **Postgres major** (e.g. 17 → 18). Skew happens when the Postgres
binaries the launcher runs are a different major than the private cluster on
disk, for example after a launcher release that targets a newer
`postgresql@NN`, or when `VOXINT_NATIVE_PG_BINDIR` is pointed at a different
major. The server would then refuse to start against the old data directory.
`up` now catches this **before** starting anything and stops with a plain
message, and `doctor` reports it as a failure naming both versions. You then have
two choices:

- **Stay on your current data**: point the launcher back at the matching major.
  Install it if needed (`brew install postgresql@17`) and set
  `VOXINT_NATIVE_PG_BINDIR="$(brew --prefix postgresql@17)/bin"`, then `up`.
- **Move your data forward one major** (e.g. 17 → 18): run `upgrade-db` (below).

### Upgrading the Postgres major (`upgrade-db`)

`upgrade-db` performs a **dump/restore** upgrade that preserves your real data,
one major forward at a time (the first certified edge is 17 → 18):

```bash
scripts/native/voxint-native.sh down        # the whole stack must be stopped
scripts/native/voxint-native.sh upgrade-db   # dump old -> initdb new -> restore
scripts/native/voxint-native.sh up
```

What it does, fail-closed and validate-before-destroy:

1. Confirms the move is exactly one major forward (same-major is a no-op;
   downgrades and skipped majors are refused).
2. Runs your **old** cluster briefly on a private socket (it needs the old
   `postgresql@NN` binaries present; install them with `brew install
   postgresql@NN`, or point `VOXINT_NATIVE_OLD_PG_BINDIR` at their `bin`), dumps
   the `voxint` database with the **new** `pg_dump`, and **proves the dump is
   restorable before touching your data directory**.
3. Renames the old cluster aside as a rollback (`pgdata.pg<old>-<stamp>`),
   `initdb`s the new major, and rebuilds from the dump (the same tested
   `restore --fresh` machinery: pgvector-safe, single-transaction, `alembic
   upgrade head`).

The old cluster is **kept** at `pgdata.pg<old>-<stamp>`; delete it (`rm -rf`)
only once you have confirmed a good run. It is a cleanly-stopped, logically
intact copy (starting and stopping it writes WAL/control state, so it is not
byte-for-byte identical to before), and running it again needs the old
`postgresql@<old>` binaries.

**If anything goes wrong** the command auto-rolls-back: it sets the partial new
cluster aside as `pgdata.failed-<stamp>` (never deleted) and restores the old
cluster to `pgdata`. You can also trigger this yourself:

```bash
scripts/native/voxint-native.sh upgrade-db --rollback
```

After a rollback the old data is live again, but you must repoint
`VOXINT_NATIVE_PG_BINDIR` at the old `postgresql@<old>` binaries (rolling data
back without the matching binaries just re-creates the skew). If `up` finds a
set-aside cluster but no live one (an upgrade interrupted mid-cutover), it
refuses and points you at `upgrade-db --rollback`.

To exercise the whole cutover machinery **before** a real major bump, run
`upgrade-db --rehearse`: it forces a same-major upgrade cycle (mechanical proof
only, not a cross-major upgrade), so you can confirm the dump/restore/cutover path
works on your data first. Both flags are listed in `upgrade-db --help`.

> Bundling the Postgres distribution itself (so no `brew install postgresql@NN`
> is needed) remains the other, still-deferred half of the bundled-Postgres
> child (#71).

## Backup and restore

```bash
scripts/native/voxint-native.sh backup                    # voxint backup -> MEDIA_ROOT/backups/voxint-backup-<stamp>.tar
scripts/native/voxint-native.sh restore <file>.tar        # services down; refuses a database that holds data
scripts/native/voxint-native.sh restore <file>.tar --replace   # replace it (a safety backup is made first)
```

`backup` runs `voxint backup` from the core venv with Homebrew's
`postgresql@17` client first on `PATH`, so it works while the stack is up. The
file goes in the `backups` folder inside your media folder, the same place as
on Docker, and is `0600` in a `0700` folder. The time in its name is UTC.
`restore <file>.tar` refuses while api, worker or
beat run (run `down` first), starts Postgres and Redis on their own if they are
not answering, checks the postmaster is the managed cluster, then runs
`voxint restore`, and stops whatever it started. Only restore backup files
you made or trust: a backup file can run commands on the database server.
What a backup holds, every check restore makes, and what to do when one fails
are in [Back up and restore](operations.md#back-up-and-restore).

### Legacy `.dump` files

Earlier versions of `backup` wrote `pg_dump` archives to
`~/.voxint-native/backups/voxint-<stamp>.dump`. They still restore through the
older path:

```bash
scripts/native/voxint-native.sh restore <file>.dump           # in-place replace (services down)
scripts/native/voxint-native.sh restore --fresh <file>.dump   # exact rebuild / disaster recovery
```

Both `.dump` paths run with the **app services down** (only maintenance
Postgres up) and are pgvector-safe: the privileged `vector` extension is
preinstalled by the cluster superuser and its dump entries are filtered out, so
the unprivileged `voxint` role never tries to (re)create it. Before touching the
database each path proves the archive is a real voxint dump (its
`alembic_version` table entry) and that the listener on the port is the managed
cluster, then restores inside a single transaction (any error rolls back and
leaves the dump untouched).

**Both** `.dump` paths take an **automatic pre-restore safety backup** of the
current database first: a `0600` dump under `~/.voxint-native/backups/`,
announced with a `SAFETY_BACKUP <path>` line. If that dump fails the restore
**aborts before touching anything**.

- **`restore <file>.dump`**: *replacement in place*. Takes the pre-restore
  safety backup, then runs `pg_restore --clean --if-exists`, so objects the
  archive carries are replaced; objects present in the current database but
  **absent from the archive survive**.
- **`restore --fresh <file>.dump`**: *exact rebuild*. Takes the pre-restore
  safety backup, then drops the database, proves it empty (`EMPTY_DB PASS`), and
  rebuilds it from `<file>` as the sole schema source. If a restore ever goes
  wrong, recover with `restore --fresh` on the `SAFETY_BACKUP` path it printed.

**If the Mac restarts or loses power during `upgrade-db` or `restore --fresh`.**
The Postgres these commands start for maintenance is never a login agent, so
nothing starts on its own at the next login. Until the interrupted command is
finished, `up` refuses to start the app (a half-built database would otherwise
look like an empty one), and `doctor` reports it under **Unfinished
maintenance**:

- After `upgrade-db`: your pre-upgrade data is in the `pgdata.pg<old>-<stamp>`
  folder the message names. Restore it with `upgrade-db --rollback`.
- After `restore --fresh`: the database may be empty. Run the same `restore
  --fresh <file>` again (or restore the safety backup it took first, under
  `backups/`). The marker is `~/.voxint-native/.restore-in-progress`; delete it
  only if you accept the database as it is.

Postgres major-version **skew is detected** at `up`/`doctor`, and a guided,
data-preserving major-version **upgrade** is available via `upgrade-db` (see
[Upgrading the Postgres major](#upgrading-the-postgres-major-upgrade-db) above).
Bundling the Postgres distribution itself remains deferred to the
bundled-Postgres child (#71).

## Verifying the install (E2E)

A maintainer, opt-in acceptance lane gates this whole path: the `voxint-native-e2e`
skill driving `tools/native_e2e_lifecycle.py`. It has two rungs:

- **Smoke inner gate** (`--no-models`, fast): after `up --no-models`,
  `doctor` reports PASS and
  `uv run python tools/native_e2e_lifecycle.py smoke` confirms `/healthz` plus
  `/setup` and every hashed island bundle in the Vite manifest serves 200, proof
  the install stood up and the frontend staged, no model tier required.
- **Full usage lane** (with models): `drive --file media/diarize-3speaker.wav`
  submits over the real HTTP surface (CSRF minted from `state.env`), drives the
  launchd-supervised Celery worker through the real Metal pipeline, and
  `verify --run-id <id>` reads back the durable invariants (run + all six stages
  `completed`, non-empty transcript text, diarization turns embedded in
  `titanet-large-v2`, and zero operator-enrollment rows). It then checks `backup`
  and restart-survival persistence.

The verifier is **read-back only** (SELECT against the live `voxint` database, with
no schema-drop path), and the generated `DB_PASSWORD`/`CSRF_SECRET` are read from
`state.env` internally, never passed on the command line. See
[testing.md](testing.md) for the full lane description. Set `VOXINT_NATIVE_E2E=1`
to run it; it is macOS/Apple-Silicon only and never part of public CI.

## Logs

Each service logs to `~/.voxint-native/logs/<service>.log`. Follow one with
`scripts/native/voxint-native.sh logs <api|worker|beat|postgres|redis|logrotate> -f`.
Logs are `copytruncate`-rotated once over 50 MB, keeping 5 archives; `up`
installs a daily `launchd` rotation job (`com.voxint.native.logrotate`) and you
can rotate on demand with `scripts/native/voxint-native.sh rotate-logs`.

## Troubleshooting

- **`up` cannot reach Postgres.** Run `doctor`. A fresh cluster that failed to
  start is usually a locale trap; the launcher bakes `LC_ALL=C`/`LANG=C` into the
  Postgres job for exactly this reason.
- **`CREATE EXTENSION vector` failed.** `pgvector` must be built against
  `postgresql@17`: `brew reinstall pgvector`.
- **The console loads but does not hydrate.** The islands are not staged. Run
  `doctor`: it says whether your checkout can use the prebuilt console (a
  release tag, no Node) or has to build it (Node 22), and whether
  `static/app/.vite/manifest.json` is present. Then re-run `setup`.
- **Voxint did not come back after a restart.** Log in first; the services start
  at login, not before. Then run `doctor` and follow its **Restart recovery**
  line: usually `up` once (an install from before the `LaunchAgents` move, or one
  stopped with `down`), or the `launchctl enable` command it prints.
- **Submissions fail.** The model services are not up. `status` shows the
  delegated model state; `scripts/metal/voxint-metal.sh doctor` diagnoses them.
- **The pyannote service exits at startup with "torch >= 2.6 refuses to unpickle
  the pyannote 3.1 checkpoints".** Its environment lacks
  `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1`. The metal launcher sets it for the
  `launchd` job, so this only happens when you start the service some other way,
  such as `uvicorn` from the venv. Set the variable there, or start the service
  with the launcher.
- **A service keeps flapping.** `status` reports each `launchd` job's liveness:
  `running`, `restarting (last exit N)` when it is crash-looping (the non-zero
  exit is the clue), or `stopped (clean exit)` when the job exited with code 0
  and launchd's `KeepAlive` policy chose not to restart it. Check that job's log
  under `logs/` for the failing command.
- **`up` warns "worker did not reach ready within 15s".** The worker process
  started but did not print celery's ready marker within the timeout. Check
  `logs worker -f` for connection errors (wrong broker URL, Postgres down). `up`
  continues but returns non-zero, so a chained `up && submit` will not proceed.
- **Audio playback or the waveform strip is dead, or a "the processed audio file
  could not be opened" banner appears.** This was a native-only bug fixed in
  **0.19.0**: the media-serving gate probed the open file descriptor through
  `/proc`, which macOS does not have, so `GET /media/<run>` 404'd for every valid
  file. The gate now names the descriptor per platform (macOS `fcntl(F_GETPATH)`).
  If you still see it, you are on a pre-0.19.0 build; update. (Docker/Linux were
  never affected.)
