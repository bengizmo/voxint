"""Shared console-router plumbing: dependencies, auth gate, templates, assets.

Everything here is cross-area infrastructure the per-area routers (and the
remaining routes in ``app.py``) resolve at request time: the request-scoped DB
session, the media gate, the onboarding gate, the CSRF verifier, the shared
Jinja environment with its display globals, and the Vite asset manifest that
backs ``asset_url``. Area-specific helpers stay with their area module.

This module must stay acyclic: it never imports ``voxint.api.app`` or any
router module.

Monkeypatch contract: the publish seams (``_publish_run``, ``_publish_or_defer``,
``_submit_domain_pack_detail``) are always called as ``deps.X(...)`` by their
consumers, so patching them on THIS module reaches every call site. Every other
name here is imported by value into its consumers at import time, so a test must
patch the consumer module's binding (for example
``voxint.api.routers.legacy_runs._require_csrf``) or mutate the shared object
itself; rebinding the name on this module would silently miss.
"""

from __future__ import annotations

import inspect
import json
import logging
import re
import uuid
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Annotated, Any, cast

from fastapi import Depends, HTTPException, Request
from fastapi.templating import Jinja2Templates
from jinja2 import BaseLoader, ChoiceLoader, FileSystemLoader, PrefixLoader
from sqlalchemy.orm import Session, sessionmaker

from voxint.adjudication.review_scope import (
    GONE_DETAIL,
    GONE_STATUS,
    media_gone_text,
    run_media_gone,
)
from voxint.api.auth import (
    SESSION_COOKIE,
    AuthContext,
    load_session_user,
    verify_basic_credentials,
)
from voxint.api.csrf import CSRF_LOGOUT, CSRF_PLUGIN, mint_csrf_token, verify_csrf_token
from voxint.api.languages import language_label
from voxint.api.palette import palette_destinations
from voxint.api.presentation import (
    confidence_band,
    folder_display_name,
    folder_label,
    format_age,
    format_clock_time,
    format_compact_duration,
    format_duration,
    format_size,
    format_total_duration,
    friendly_media_label,
    humanize_error,
    humanize_stage,
    humanize_stage_progress,
    humanize_status,
    is_media_root_path,
    normalize_error,
    title_from_snapshot,
    total_duration_parts,
)
from voxint.api.resource_status import (
    device_state,
    gib,
    short_uuid,
    vram_percent,
)
from voxint.api.run_progress import format_elapsed
from voxint.app_settings import is_onboarded
from voxint.config import Settings
from voxint.db.models import PipelineRun, Stage, TranslationJobStatus, UserRole
from voxint.db.session import build_engine, build_session_factory, session_scope
from voxint.domain_packs.base import DomainPackError
from voxint.domain_packs.corrections import operator_correction_message
from voxint.media.serving import MediaGate
from voxint.plugins import PluginRegistry

logger = logging.getLogger(__name__)

# A translation job the console treats as in flight (shared by the run
# translation panel and the review transcript context).
_TRANSLATION_ACTIVE_STATUSES = (
    TranslationJobStatus.QUEUED.value,
    TranslationJobStatus.RUNNING.value,
)

_TEMPLATES_DIR = Path(__file__).parent.parent / "templates"

# Prebuilt frontend island bundles (issue #48). The Vite build stage in the
# Dockerfile copies dist/ here; running from source with no build leaves it
# absent, which the manifest helper and the asset route both tolerate (pages
# still render server-side — progressive enhancement holds even without a build).
_APP_ASSETS_DIR = (Path(__file__).parent.parent / "static" / "app").resolve()
_APP_MANIFEST_PATH = _APP_ASSETS_DIR / ".vite" / "manifest.json"
_APP_ASSET_MEDIA_TYPES = {
    ".js": "text/javascript",
    ".mjs": "text/javascript",
    ".css": "text/css",
    ".map": "application/json",
    ".json": "application/json",
    ".woff2": "font/woff2",
    ".svg": "image/svg+xml",
}
# Vite fingerprints emitted filenames as `<name>-<hash>.<ext>` (base64url hash);
# only those get long-immutable caching (an unhashed name could change in place).
_HASHED_ASSET_RE = re.compile(r"-[A-Za-z0-9_-]{8,}\.[A-Za-z0-9]+$")


def _looks_hashed(name: str) -> bool:
    """True for Vite content-hashed filenames, which are safe to cache forever."""
    return _HASHED_ASSET_RE.search(name) is not None


def _load_asset_manifest() -> dict[str, str]:
    """Map each Vite entry name to its served ``/static/app/...`` URL.

    Parsed once at import. The Vite manifest is keyed by source path
    (``src/main.ts``); we key by the path stem (``main``) so templates request
    islands by their logical entry name. Returns ``{}`` when no build is present
    so ``asset_url`` yields ``None`` and templates emit nothing.
    """
    try:
        raw = _APP_MANIFEST_PATH.read_text()
    except OSError:
        return {}
    try:
        records: dict[str, Any] = json.loads(raw)
    except json.JSONDecodeError:
        logger.warning("frontend asset manifest is not valid JSON; islands disabled")
        return {}
    by_entry: dict[str, str] = {}
    for src, record in records.items():
        file = record.get("file") if isinstance(record, dict) else None
        if isinstance(file, str):
            by_entry[Path(src).stem] = "/static/app/" + file
    return by_entry


_APP_ASSET_URLS = _load_asset_manifest()


def asset_url(entry_name: str) -> str | None:
    """Jinja global: entry name -> served URL, or ``None`` when unbuilt."""
    return _APP_ASSET_URLS.get(entry_name)


def get_session_factory(request: Request) -> sessionmaker[Session]:
    """The app's (lazily built) session factory, for routes that manage their
    own transaction semantics (e.g. a REPEATABLE READ read snapshot)."""
    factory = request.app.state.session_factory
    if factory is None:
        factory = build_session_factory(build_engine(request.app.state.settings.database_url))
        request.app.state.session_factory = factory
    return cast(sessionmaker[Session], factory)


def _get_session(request: Request) -> Iterator[Session]:
    # Delegates the commit-on-success / rollback-on-exception body to the single
    # session_scope contextmanager rather than duplicating it: FastAPI resumes a
    # yield-dependency past its `yield` on success and throws the route's
    # exception back in on failure, which is exactly the control flow the `with`
    # needs to drive session_scope's commit/rollback. Mutations that commit
    # before publishing (POST /media/submit, /runs/{id}/requeue) make the trailing
    # commit here a harmless no-op — nothing is left pending.
    with session_scope(get_session_factory(request)) as session:
        yield session


def _get_media_gate(request: Request) -> MediaGate:
    gate = cast(MediaGate | None, request.app.state.media_gate)
    if gate is None:
        settings: Settings = request.app.state.settings
        gate = MediaGate(
            settings.media_root,
            ffprobe_bin=settings.ffprobe_bin,
            timeout_seconds=settings.media_probe_timeout_seconds,
        )
        request.app.state.media_gate = gate
    return gate


SessionDep = Annotated[Session, Depends(_get_session)]


def _resolve_identity(request: Request, session: SessionDep) -> AuthContext:
    """Resolve the authenticated principal — dual-mode: Basic or session cookie."""
    settings: Settings = request.app.state.settings

    if settings.voxint_multi_user:
        token = request.cookies.get(SESSION_COOKIE)
        if token:
            user = load_session_user(session, token)
            if user is not None:
                ctx = AuthContext(
                    user_id=user.id, username=user.username, role=user.role
                )
                request.state.current_user = ctx
                return ctx
        if request.headers.get("HX-Request"):
            raise HTTPException(status_code=204, headers={"HX-Redirect": "/login"})
        accept = request.headers.get("accept", "")
        if "text/html" in accept:
            from urllib.parse import quote

            next_url = quote(str(request.url.path), safe="/")
            raise HTTPException(
                status_code=303, headers={"Location": f"/login?next={next_url}"}
            )
        raise HTTPException(status_code=401, detail="authentication required")

    auth = request.headers.get("authorization", "")
    if not auth.lower().startswith("basic "):
        raise HTTPException(
            status_code=401,
            detail="invalid credentials",
            headers={"WWW-Authenticate": 'Basic realm="voxint-review"'},
        )
    import base64

    try:
        decoded = base64.b64decode(auth[6:]).decode("utf-8")
        username, password = decoded.split(":", 1)
    except Exception:
        raise HTTPException(
            status_code=401,
            detail="invalid credentials",
            headers={"WWW-Authenticate": 'Basic realm="voxint-review"'},
        ) from None
    if not verify_basic_credentials(settings, username, password):
        raise HTTPException(
            status_code=401,
            detail="invalid credentials",
            headers={"WWW-Authenticate": 'Basic realm="voxint-review"'},
        )
    ctx = AuthContext(user_id=None, username=username, role="admin")
    request.state.current_user = ctx
    return ctx


CurrentUserDep = Annotated[AuthContext, Depends(_resolve_identity)]


def _operator_name(identity: CurrentUserDep) -> str:
    return identity.username


OperatorDep = Annotated[str, Depends(_operator_name)]


def _require_admin(identity: CurrentUserDep) -> AuthContext:
    if identity.role != "admin":
        raise HTTPException(status_code=403, detail="admin role required")
    return identity


AdminDep = Annotated[AuthContext, Depends(_require_admin)]


def _require_write_access(identity: CurrentUserDep) -> AuthContext:
    if identity.role == UserRole.VIEWER.value:
        raise HTTPException(status_code=403, detail="write access required")
    return identity


WriteDep = Annotated[AuthContext, Depends(_require_write_access)]


def viewer_write_guard(request: Request, identity: CurrentUserDep) -> None:
    """Blanket write gate for the console router (#363).

    Runs as a router-level dependency on the ``console`` aggregator. Safe
    methods (GET/HEAD/OPTIONS) pass through; mutation methods raise 403 for
    viewers. Because FastAPI caches resolved dependencies per request,
    ``_resolve_identity`` runs only once even though ``require_onboarded``
    (on the per-area router) resolves it too.
    """
    if (
        request.method in ("POST", "PUT", "PATCH", "DELETE")
        and identity.role == UserRole.VIEWER.value
    ):
        raise HTTPException(status_code=403, detail="write access required")


def require_onboarded(
    request: Request,
    identity: CurrentUserDep,
    session: SessionDep,
) -> None:
    """First-run gate: send admins to setup and other roles to the pending page.

    Wired as a router-level dependency on EACH per-area router (routers/*.py);
    the ``console`` aggregator carries ``viewer_write_guard`` (#363) but NOT
    this onboarding gate, because on this FastAPI an outer router's dependencies
    do not appear in a nested route's dependant tree, which is where the
    characterization contract reads gating from. Exemption stays structural:
    ``/healthz``, ``/static/htmx.min.js``, ``/static/app/*``, and the setup
    wizard and pending page routers register outside any onboarding-gated router, so
    there is no path allow-list to keep in sync. It depends
    on ``CurrentUserDep`` so authentication runs first: an
    unauthenticated request gets the usual login challenge without leaking
    onboarding state. It depends on ``SessionDep`` so FastAPI's per-request
    dependency cache hands the gate the same ``Session`` the route handler uses:
    one connection, not two.

    The onboarding read is cached on ``request.state`` for the life of the request
    only. It is deliberately NOT cached on ``app.state``: the Celery worker can
    flip ``onboarding_complete`` in its own process, so a cross-request cache would
    serve a stale answer. Not onboarded means ``303`` to ``/setup`` for admins
    or ``/setup/pending`` for other roles on an ordinary
    navigation, or a ``204`` carrying ``HX-Redirect`` for an htmx request (htmx
    performs the client-side redirect; a 303's body would be swapped into the page
    instead of navigating).
    """
    onboarded = getattr(request.state, "onboarded", None)
    if onboarded is None:
        onboarded = is_onboarded(session)
        request.state.onboarded = onboarded
    if onboarded:
        return
    if identity.role != "admin":
        if request.headers.get("HX-Request"):
            raise HTTPException(status_code=204, headers={"HX-Redirect": "/setup/pending"})
        raise HTTPException(status_code=303, headers={"Location": "/setup/pending"})
    if request.headers.get("HX-Request"):
        raise HTTPException(status_code=204, headers={"HX-Redirect": "/setup"})
    raise HTTPException(status_code=303, headers={"Location": "/setup"})


# GET routes keyed by a run id that only redirect, or (the run page) render
# the gone page themselves, so the hidden-run guard lets them through.
_HIDDEN_RUN_PASS_THROUGH = re.compile(
    r"^/(?:runs/[0-9a-fA-F-]{36}|review/[0-9a-fA-F-]{36}|runs/[0-9a-fA-F-]{36}/transcript)$"
)


# Writes that only stop work and reveal nothing, so a hidden recording's open
# jobs can still be cancelled and an open editor tab can drop its claim.
_HIDDEN_RUN_WRITE_PASS_THROUGH = re.compile(
    r"^/(?:runs/[0-9a-fA-F-]{36}/(?:assets|translation|cleanup)/[0-9a-fA-F-]{36}/cancel"
    r"|review/[0-9a-fA-F-]{36}/release)$"
)


def refuse_hidden_run(request: Request, session: Session, *, pages: bool = True) -> None:
    """Refuse a run-id route whose recording is trashed or purged (#901).

    A read answers 404 (trash) or 410 (purged) with no content; a write
    answers 409 with the plain reason. Restoring from the trash lifts it. The
    run page and the pure redirects pass through (see
    ``_HIDDEN_RUN_PASS_THROUGH``); ``/runs/{id}/transcript?read=1`` renders
    text, so it is guarded. Cancelling a job and releasing a claim pass too
    (``_HIDDEN_RUN_WRITE_PASS_THROUGH``). ``pages=False`` (the JSON API)
    passes nothing.
    """
    raw = request.path_params.get("run_id")
    if raw is None:
        return
    try:
        run_id = uuid.UUID(str(raw))
    except ValueError:
        return
    gone = run_media_gone(session, run_id)
    if gone is None:
        return
    if request.method == "GET":
        if pages and _HIDDEN_RUN_PASS_THROUGH.match(request.url.path) and not (
            request.url.path.endswith("/transcript") and request.query_params.get("read")
        ):
            return
        raise HTTPException(status_code=GONE_STATUS[gone], detail=GONE_DETAIL[gone])
    if pages and _HIDDEN_RUN_WRITE_PASS_THROUGH.match(request.url.path):
        return
    raise HTTPException(status_code=409, detail=media_gone_text(gone))


def hidden_run_guard(
    request: Request, identity: CurrentUserDep, session: SessionDep
) -> None:
    """Router dependency form of :func:`refuse_hidden_run`, after auth."""
    refuse_hidden_run(request, session)


def require_projects_enabled(request: Request) -> None:
    """Area gate for projects (Console 2.0 P2b, #153).

    The ``/projects`` routes are always registered so the route inventory is
    stable across the dark-ship flip (conditional registration would destabilize
    the inventory contract). Access is gated here instead: until
    ``console_projects_enabled`` is on (the flag P1 already added, which also
    governs whether the sidebar shows the Projects link) the page is
    indistinguishable from an unbuilt route (404, no hint that a hidden area
    exists). Registering the routes is what flips ``app.state.projects_routed``
    on, so the nav link appears only once the pages actually exist AND the flag
    is set.
    """
    settings: Settings = request.app.state.settings
    if not settings.console_projects_enabled:
        raise HTTPException(status_code=404, detail="not found")


def require_speakers_enabled(request: Request) -> None:
    """Area gate for the speaker profile pages (Console 2.0 P4, #159).

    ``/speakers`` itself is a LIVE page (its handler branches skins on
    ``console_speakers_enabled``), so this gate guards only the routes that did
    not exist before Console 2.0 — the profile page and its edit POST. Same
    shape as :func:`require_projects_enabled`: always-registered routes, a plain
    404 while the flag is off, wired per-route (not router-level, which would
    take the legacy roster down with it).
    """
    settings: Settings = request.app.state.settings
    if not settings.console_speakers_enabled:
        raise HTTPException(status_code=404, detail="not found")


def require_palette_enabled(request: Request) -> None:
    """Area gate for the command palette search routes (#162).

    Same shape as :func:`require_projects_enabled`: the ``/palette`` routes are
    always registered so the route inventory is stable, and access 404s until
    ``console_palette_enabled`` is on.
    """
    settings: Settings = request.app.state.settings
    if not settings.console_palette_enabled:
        raise HTTPException(status_code=404, detail="not found")


def require_users_enabled(request: Request) -> None:
    """Area gate for the user management sub-page (#362).

    The ``/settings/users`` routes are always registered so the route inventory
    is stable. Access 404s until BOTH ``voxint_multi_user`` and
    ``console_users_enabled`` are on: the user table is dormant in single-user
    (Basic-auth) mode, so surfacing CRUD for it would let an admin modify
    accounts that cannot sign in.
    """
    settings: Settings = request.app.state.settings
    if not (settings.voxint_multi_user and settings.console_users_enabled):
        raise HTTPException(status_code=404, detail="not found")


def run_source_title(run: PipelineRun) -> str:
    """A non-blank, operator-recognizable source label for a run (issue #86):
    the run's sidecar title (issue #104, operator intent), else the
    acquisition-metadata title (issue #36), else a cleaned filename from the
    source path — the same display precedence the run listing uses. Registered
    as a Jinja global (issue #117) so every console surface that names a run
    resolves the title through the one precedence."""
    title = title_from_snapshot(run.sidecar)
    if title is None and run.media_item.source_metadata is not None:
        title = run.media_item.source_metadata.title
    return friendly_media_label(title, run.media_item.source_path)


def _shell_template_context(request: Request) -> dict[str, Any]:
    """Per-request shell state for base.html (Console 2.0 P1, issue #152).

    Registered as a Starlette context processor so every ``TemplateResponse``
    carries it without threading the same keys through ~30 handlers. Everything
    lives under the one ``shell`` key: a context processor is merged AFTER the
    handler-supplied context and would silently overwrite a same-named handler
    key, so the namespace keeps that hazard to a single reserved name. Keep this
    pure and cheap (settings reads only, no DB): it also runs for every htmx
    fragment render.

    The area flags let unfinished console areas ship dark (config.py,
    ``console_*_enabled``): the sidebar and quick actions render an area's entry
    only when its flag is on AND its routes actually exist
    (``app.state.projects_routed``, stamped at the end of route registration),
    so an early flag flip can never advertise a dead link.
    """
    settings: Settings = request.app.state.settings
    return {
        "shell": {
            "projects_enabled": (
                settings.console_projects_enabled
                and getattr(request.app.state, "projects_routed", False)
            ),
            # Activity (#162) dark-ships behind console_activity_enabled and its
            # route stamp.
            "activity_enabled": (
                settings.console_activity_enabled
                and getattr(request.app.state, "activity_routed", False)
            ),
            "users_enabled": (
                settings.voxint_multi_user
                and settings.console_users_enabled
            ),
            "multi_user": settings.voxint_multi_user,
            "current_user": getattr(request.state, "current_user", None),
            "can_write": (
                (cu := getattr(request.state, "current_user", None))
                is not None
                and cu.role != UserRole.VIEWER.value
            ),
            # Settings (and its Status page) is admin-only; in single-user mode
            # the one operator is the admin. Pages hide links a role would 403 on.
            "can_open_settings": (
                not settings.voxint_multi_user
                or (
                    (cu := getattr(request.state, "current_user", None)) is not None
                    and cu.role == UserRole.ADMIN.value
                )
            ),
            "csrf_logout_token": (
                mint_csrf_token(request.app.state.csrf_secret, CSRF_LOGOUT)
                if settings.voxint_multi_user
                else ""
            ),
            # Command palette (#162) dark-ships behind console_palette_enabled.
            # The palette_destinations list mirrors the rail; per-page actions
            # are passed by individual handlers as `palette_actions`.
            "palette_enabled": settings.console_palette_enabled,
            "palette_destinations": (
                palette_destinations(
                    settings,
                    request.app.state,
                    getattr(request.state, "current_user", None),
                )
                if settings.console_palette_enabled
                else []
            ),
        }
    }


templates = Jinja2Templates(
    directory=str(_TEMPLATES_DIR), context_processors=[_shell_template_context]
)
# Island bundle lookup for base.html: `asset_url('main')` / `asset_url('tailwind')`
# resolve to the hashed built file, or None (guarded in the template) when unbuilt.
templates.env.globals["asset_url"] = asset_url
# Operator-facing display helpers (issue #56), called directly from the console
# templates. `format_age` takes an injected `now` the routes pass in context.
templates.env.globals["friendly_media_label"] = friendly_media_label
templates.env.globals["format_duration"] = format_duration
templates.env.globals["format_size"] = format_size
templates.env.globals["format_age"] = format_age
templates.env.globals["format_clock_time"] = format_clock_time
templates.env.globals["format_compact_duration"] = format_compact_duration
templates.env.globals["format_total_duration"] = format_total_duration
templates.env.globals["total_duration_parts"] = total_duration_parts
templates.env.globals["humanize_stage"] = humanize_stage
templates.env.globals["format_elapsed"] = format_elapsed
templates.env.globals["humanize_stage_progress"] = humanize_stage_progress
templates.env.globals["humanize_status"] = humanize_status
templates.env.globals["humanize_error"] = humanize_error
templates.env.globals["normalize_error"] = normalize_error
templates.env.globals["language_label"] = language_label
templates.env.globals["run_source_title"] = run_source_title
# Hardware-telemetry display helpers (W3): bytes -> GiB number, used-VRAM %.
templates.env.globals["gib"] = gib
templates.env.globals["vram_percent"] = vram_percent
templates.env.globals["short_uuid"] = short_uuid
templates.env.globals["device_state"] = device_state
templates.env.globals["confidence_band"] = confidence_band
templates.env.globals["folder_label"] = folder_label
templates.env.globals["folder_display_name"] = folder_display_name
templates.env.globals["is_media_root_path"] = is_media_root_path


# Plugin template loading (issue #138, rule 10). Plugin settings sections and
# run-detail panels render their own templates, namespaced ``<plugin_id>/foo.html``
# and shipped under the plugin package's ``templates/`` dir. The Jinja environment
# is a process global shared across every create_app call, so the loader is rebuilt
# from a captured-once pristine core loader rather than by wrapping the current one
# (repeated wrapping would nest loaders and leak a prior app's plugin paths into a
# later empty-registry app). Empty registry => no plugin dirs => the pristine core
# loader, byte-for-byte unchanged.
_CORE_TEMPLATE_LOADER: BaseLoader | None = None


def _plugin_template_dirs(registry: PluginRegistry) -> dict[str, str]:
    """Map each active plugin id to its on-disk ``templates/`` dir, when present.

    The dir is derived from the plugin class's module location — templates move
    with the plugin (rule 10) — and included only when it exists, so a plugin that
    ships no templates contributes no prefix. Empty registry => empty mapping.
    """
    dirs: dict[str, str] = {}
    for plugin in registry.plugins:
        candidate = Path(inspect.getfile(type(plugin))).parent / "templates"
        if candidate.is_dir():
            dirs[plugin.manifest.id] = str(candidate)
    return dirs


def _configure_template_loader(plugin_dirs: Mapping[str, str]) -> None:
    """Point the shared Jinja loader at the core templates plus any plugin dirs.

    Idempotent and leak-free: the pristine core loader is captured once, and every
    call rebuilds from it — a :class:`ChoiceLoader` over a :class:`PrefixLoader`
    when there are plugin dirs, or the pristine core loader restored *exactly* when
    there are none (the #138 dormant path). Never wraps the current loader, so
    repeated create_app calls cannot nest or leak.
    """
    global _CORE_TEMPLATE_LOADER
    if _CORE_TEMPLATE_LOADER is None:
        _CORE_TEMPLATE_LOADER = templates.env.loader
    core = _CORE_TEMPLATE_LOADER
    assert core is not None  # Jinja2Templates always installs a FileSystemLoader
    if plugin_dirs:
        prefix = PrefixLoader(
            {pid: FileSystemLoader(path) for pid, path in plugin_dirs.items()}
        )
        templates.env.loader = ChoiceLoader([core, prefix])
    else:
        templates.env.loader = core


def _run_or_404(session: Session, run_id: uuid.UUID) -> PipelineRun:
    run = session.get(PipelineRun, run_id)
    if run is None:
        raise HTTPException(status_code=404, detail=f"no run {run_id}")
    return run


def _reject_if_archived(run: PipelineRun) -> None:
    """409 if the run is soft-archived (issue #5) — archived runs are read-only.

    Filtering hides archived runs from ``/runs`` and the review queue, but a
    stale tab or a hand-crafted POST could still drive one live (requeue) or
    claim it. Refuse those mutations until the operator un-archives it, so
    visibility and mutability stay aligned."""
    if run.archived_at is not None:
        raise HTTPException(
            status_code=409,
            detail="This run is archived. Un-archive it to make changes.",
        )


# The JSON detail of every console CSRF refusal. The HTML error renderer in
# voxint.api.app matches on it to show the expired-form page, so both import it.
CSRF_REJECTED_DETAIL = "This form is out of date or not valid. Reload the page and try again."


def _require_csrf(request: Request, action: str, token: str | None) -> None:
    """403 unless ``token`` is a valid CSRF token for ``action`` — call before any
    state change. A missing token and a mis-signed one BOTH 403 (the field is
    Optional, so FastAPI never turns an absent token into a 422), giving a forged
    cross-site POST one uniform refusal before the DB is touched."""
    if not verify_csrf_token(request.app.state.csrf_secret, action, token):
        raise HTTPException(
            status_code=403,
            detail=CSRF_REJECTED_DETAIL,
        )


def _publish_run(run_id: uuid.UUID, *, stage: Stage | None = None) -> None:
    """Enqueue a fresh submission or stage-routed resumption (commit-before-publish).

    The Celery/broker import stays out of the module top level so the read path
    — and any DB-less import — never pulls in the broker.

    ``ignore_result=True``: nothing in Voxint consumes ``run_pipeline``'s return
    value (no ``.get()``/``AsyncResult`` anywhere; the status string is only for
    logs), so registering a pending result is pure waste. It also makes a
    dead-broker publish fail *precisely*: with a Redis result backend, plain
    ``.delay()`` on a down broker raises a vague ``RuntimeError`` from the result
    consumer's reconnect loop, whereas ignoring the result surfaces the broker
    connect failure itself as ``kombu.exceptions.OperationalError`` — the exact
    exception ``_publish_or_defer`` catches."""
    from voxint.worker.tasks import pipeline_task_for_stage

    pipeline_task_for_stage(stage).apply_async((str(run_id),), ignore_result=True)


def _publish_or_defer(run_id: uuid.UUID, *, stage: Stage | None = None) -> bool:
    """Publish the run's task, returning ``False`` (never raising) if the broker
    is unreachable so the request can degrade cleanly.

    Commit-before-publish means the durable QUEUED run already exists, so a Redis
    outage is non-fatal: leaving the run QUEUED lets the beat recovery sweep
    re-enqueue it once the broker returns. Only ``OperationalError`` — kombu's
    wrapper for every transport/connection failure — is swallowed, so a genuine
    bug in the publish path still raises rather than being silently deferred."""
    # celery re-exports kombu's OperationalError as the same class; importing it
    # from celery keeps the broker types under the existing celery.* mypy override
    # and stays lazy so the read path never pulls the broker in.
    from celery.exceptions import OperationalError

    try:
        _publish_run(run_id, stage=stage)
    except OperationalError:
        logger.warning(
            "pipeline enqueue deferred (broker unavailable); run %s stays QUEUED "
            "for the recovery sweep",
            run_id,
            exc_info=True,
        )
        return False
    return True


def _submit_domain_pack_detail(exc: DomainPackError) -> str:
    """Operator-facing text for a freeze-time ``DomainPackError`` at a submit boundary.

    ``_run_domain_pack_snapshot`` raises this when the run's resolved domain pack
    can't be applied — either an unresolvable pack name (issue #11) or an operator
    correction that collides with the folder's pack (issue #84). Neutral wording
    covers both, and the underlying reason is softened out of pack jargon so a
    non-technical operator can act on it instead of seeing a 500."""
    return (
        "The domain pack for this media couldn't be applied: "
        f"{operator_correction_message(str(exc))} "
        "Check Settings → AI, under Corrections, and the folder's domain pack"
        " in Settings → Media."
    )


def _verify_plugin_csrf(request: Request) -> None:
    """CSRF check a plugin mutating route calls before acting (issue #138).

    The capped :class:`~voxint.plugins.deps.PluginRouteDeps` bundle exposes one
    uniform ``verify_csrf(request)`` rather than the core routes' per-form
    ``(action, token)`` pair, so a plugin never reaches into the app's CSRF
    constants. The token rides the ``X-CSRF-Token`` header under the shared
    ``CSRF_PLUGIN`` action; a missing or mis-signed token 403s exactly like the
    core check.
    """
    _require_csrf(request, CSRF_PLUGIN, request.headers.get("x-csrf-token"))
