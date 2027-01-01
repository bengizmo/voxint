"""FastAPI application: the review console (queue, workbench, media), health.

Adjudication is post-hoc: only COMPLETED runs appear in the queue, and nothing
here touches the pipeline state machine. Every route except ``/healthz`` sits
behind single-operator basic auth; mutations additionally require the live
claim token, and each rendered form carries a fresh server-issued nonce that
becomes the ledger idempotency key — an htmx retry of the same form is a
harmless replay, while a new submission is a new decision (corrections are
appends; the newest ruling per label wins at read time).
"""

import contextlib
import json
import logging
import re
from collections.abc import AsyncIterator, Iterable, Iterator
from pathlib import Path
from typing import Any

from fastapi import (
    APIRouter,
    Depends,
    FastAPI,
    HTTPException,
    Request,
)
from fastapi.responses import (
    FileResponse,
    HTMLResponse,
    Response,
)
from fastapi.routing import APIRoute
from sqlalchemy.exc import DBAPIError
from starlette.datastructures import MutableHeaders
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.requests import ClientDisconnect
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from voxint import __version__
from voxint.api.routers.account import router as account_router
from voxint.api.routers.activity import router as activity_router
from voxint.api.routers.activity import stream_router as activity_stream_router
from voxint.api.routers.adjudication_api import (
    redirect_transcript_router as adjudication_transcript_redirect_router,
)
from voxint.api.routers.adjudication_api import router as adjudication_router
from voxint.api.routers.auth_pages import router as auth_router
from voxint.api.routers.deps import (
    _APP_ASSET_MEDIA_TYPES,
    _APP_ASSETS_DIR,
    OperatorDep,
    _configure_template_loader,
    _get_session,
    _looks_hashed,
    _plugin_template_dirs,
    _verify_plugin_csrf,
    require_onboarded,
    templates,
    viewer_write_guard,
)
from voxint.api.routers.editor import router as editor_router
from voxint.api.routers.explore import router as explore_router
from voxint.api.routers.home import router as home_router
from voxint.api.routers.jobs import router as jobs_router
from voxint.api.routers.legacy_runs import (
    actions_router as runs_actions_router,
)
from voxint.api.routers.legacy_runs import (
    core_router as runs_core_router,
)
from voxint.api.routers.legacy_runs import (
    dashboards_router as runs_dashboards_router,
)
from voxint.api.routers.legacy_runs import (
    tail_router as runs_tail_router,
)
from voxint.api.routers.media import router as media_router
from voxint.api.routers.palette import router as palette_router
from voxint.api.routers.projects import router as projects_router
from voxint.api.routers.quotes import router as quotes_router
from voxint.api.routers.settings import (
    _settings_context,
    _settings_page_template,
    setup_pending_router,
    setup_router,
)
from voxint.api.routers.settings import router as settings_router
from voxint.api.routers.speaker_writes import busy_response, is_busy_error, is_console_write
from voxint.api.routers.speakers import router as speakers_router
from voxint.api.settings_view import install_kind
from voxint.config import Settings, get_settings
from voxint.plugins import PluginError, PluginRegistry, load_plugins
from voxint.plugins.boot import validate_boot
from voxint.plugins.deps import PluginRouteDeps
from voxint.plugins.registry import find_route_collisions
from voxint.speakers.roster import RosterBusyError

logger = logging.getLogger(__name__)

# Slack over the per-file upload cap for multipart framing (boundaries,
# Content-Disposition headers, the submission_id field) so the coarse
# Content-Length gate never rejects a legitimately max-sized file; the exact
# per-file cap is enforced while streaming in submit_upload.
_UPLOAD_ENVELOPE_ALLOWANCE = 1024 * 1024


class _RequestSizeLimitMiddleware:
    """Bound request-body reception at ``max_bytes`` regardless of Content-Length.

    FastAPI parses a multipart body (spooling file parts to a temp) *before* a
    route's dependencies run, so a per-route check cannot gate body reception —
    by the time the handler executes, the whole body is already spooled. This ASGI
    middleware bounds spooling in two layers:

    * **Fast path** — an *honestly-declared* over-cap ``Content-Length`` is refused
      with 413 before Starlette reads a single body byte.
    * **Streaming cap (finding D3)** — the middleware also wraps ``receive`` and
      counts body bytes as they arrive, so a chunked request with **no**
      ``Content-Length`` (or an understated one) is cut off the moment the running
      total exceeds ``max_bytes`` — it can no longer be fully multipart-spooled
      first. On overflow it truncates the stream to the app (an injected
      ``http.disconnect`` → the parser unwinds) and emits a single bare 413,
      swallowing the app's own response so exactly one response is sent.

    The authoritative per-file cap still runs while streaming in ``submit_upload``.
    Not addressed here (deliberately, on a loopback single-operator console):
    moving Basic auth *ahead* of body parsing, which a per-route ``OperatorDep``
    cannot given FastAPI's dispatch order — an unauthenticated over-cap body is
    still bounded by this cap, just not rejected with 401 before the bounded read.
    """

    def __init__(self, app: ASGIApp, *, max_bytes: int) -> None:
        self._app = app
        self._max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return

        # Fast path: refuse an honestly-declared over-cap body before any read.
        for name, value in scope["headers"]:
            if name != b"content-length":
                continue
            try:
                if int(value) > self._max_bytes:
                    await self._reject(send)
                    return
            except ValueError:
                pass  # unparseable → the streaming cap below is authoritative
            break

        received = 0
        rejecting = False  # committed to sending our own 413 in place of the app's
        real_response_started = False

        async def counting_receive() -> Message:
            nonlocal received, rejecting
            if rejecting:
                # Keep the app unwinding; do not pull more real body.
                return {"type": "http.disconnect"}
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > self._max_bytes and not real_response_started:
                    rejecting = True
                    return {"type": "http.disconnect"}
            return message

        async def guarded_send(message: Message) -> None:
            nonlocal real_response_started
            if rejecting:
                return  # our 413 stands in for the app's response
            if message["type"] == "http.response.start":
                real_response_started = True
            await send(message)

        try:
            await self._app(scope, counting_receive, guarded_send)
        except ClientDisconnect:
            # Expected: truncating the over-cap body makes the body reader raise.
            if not rejecting:
                raise
        except Exception:
            # Once we have committed to rejecting we have already swallowed the
            # app's output, so any exception it raises while unwinding the
            # truncated stream (a parser error, not just ClientDisconnect) must
            # not escape — the 413 below is the single response. Only re-raise a
            # genuine error from a request we were NOT capping.
            if not rejecting:
                raise
            logger.warning(
                "over-cap request body: app raised while unwinding the truncated "
                "stream; returning 413",
                exc_info=True,
            )
        if rejecting:
            await self._reject(send)

    @staticmethod
    async def _reject(send: Send) -> None:
        await send(
            {
                "type": "http.response.start",
                "status": 413,
                "headers": [(b"content-type", b"text/plain; charset=utf-8")],
            }
        )
        await send({"type": "http.response.body", "body": b"request entity too large"})


class _SecurityHeadersMiddleware:
    """Inject the console's conservative baseline security headers.

    The per-response policy lives in ``_apply_security_headers``; this middleware
    stamps it on the ``http.response.start`` of every response. The bulk of the
    policy contains the URL-borne claim token (finding D1).

    The review console carries the per-claim token in the URL (``?token=``); that
    token is *both* the review lock and the CSRF defense for claim-gated mutations.
    Two cheap headers contain its disclosure surface:

    * ``Referrer-Policy: no-referrer`` on **every** response — without it, a
      followed link or a cross-origin subresource on a token-bearing page could
      leak the token in the ``Referer`` header, the one exploitable disclosure
      vector under this threat model. ``no-referrer`` suppresses ``Referer`` on
      every navigation and subresource fetch.
    * ``Cache-Control: no-store`` on every ``/review`` and ``/media/{id}/editor``
      response, descendants included (``_is_token_sensitive_path``) — these pages
      embed the token (hidden form fields, island props), the claim/mutation
      redirects carry it in ``Location`` and the editor claim returns it in JSON;
      stamping it centrally guarantees no token-bearing response is ever written
      to a browser/proxy cache, and cannot be missed when a new route is added.

    This is a *mitigation*, not token removal: the token still appears in browser
    history, address-bar screenshots, and server access logs. That residual is
    consciously accepted for a single-operator, loopback-bound console — carrying
    the token in a cookie/session would add disproportionate machinery. See
    docs/security/audit-2026-08-18.md (D1). A third baseline header,
    ``X-Content-Type-Options: nosniff`` (issue #103), rides the same seam. All use
    ``setdefault`` so a route that needs a stricter/looser policy can still
    override them.
    """

    def __init__(self, app: ASGIApp) -> None:
        self._app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return

        token_path = _is_token_sensitive_path(scope.get("path", ""))

        async def send_with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                _apply_security_headers(MutableHeaders(scope=message), token_path=token_path)
            await send(message)

        await self._app(scope, receive, send_with_headers)


# Any single segment before ``/editor``, not just the hyphenated UUID spelling: the
# editor routes parse ``media_id`` as ``uuid.UUID``, which also accepts compact and
# braced forms. Over-matching only adds no-store to a 404/422, the safe direction.
# ASGI paths never carry the query string; the ``\?`` branch is only defensive.
_MEDIA_DETAIL_RE = re.compile(r"^/media/[^/]+/editor(?:/|\?|$)")


def _is_token_sensitive_path(path: str) -> bool:
    """True for route families that may carry a claim token in the URL or response.

    Matched paths get ``Cache-Control: no-store`` so token-bearing responses are
    never written to a browser or proxy cache. Currently two families:

    * ``/review`` and all descendants (the legacy review flow).
    * ``/media/{uuid}/editor`` and all descendants (the editor page, #156, and
      its ``/editor/...`` subroutes such as the claim POST, whose JSON body
      carries the claim token).

    Library-level ``/media`` routes (listing, upload, assign, rerun, archive) and
    the bare ``/media/{uuid}`` audio route are excluded -- they never carry tokens.
    """
    if path.startswith("/review"):
        return True
    return bool(_MEDIA_DETAIL_RE.match(path))


def _apply_security_headers(headers: MutableHeaders, *, token_path: bool) -> None:
    """Stamp the console's baseline security headers (idempotent via ``setdefault``).

    Shared by ``_SecurityHeadersMiddleware`` and the 500 handler so the policy has
    one definition.

    * ``Referrer-Policy: no-referrer`` and ``Cache-Control: no-store`` (on
      token-sensitive paths) contain the URL-borne claim token (finding D1).
    * ``X-Content-Type-Options: nosniff`` on **every** response (issue #103): the
      console serves user-controlled transcript text as downloadable exports
      (``.txt``/``.md``/``.srt``/``.vtt``/``.json``/``.rttm``) and the built
      frontend bundle as first-party assets. ``nosniff`` forces the browser to
      honour the server-declared ``Content-Type`` instead of sniffing the bytes,
      so a transcript carrying crafted markup cannot be reinterpreted as HTML and
      executed. Every asset the Vite build emits already resolves to a correct
      type in ``_APP_ASSET_MEDIA_TYPES``, so this blocks nothing legitimate.
    """
    headers.setdefault("referrer-policy", "no-referrer")
    headers.setdefault("x-content-type-options", "nosniff")
    # Jinja2 templates require inline scripts and styles.
    headers.setdefault(
        "content-security-policy",
        "default-src 'self'; base-uri 'self'; form-action 'self'; "
        "script-src 'self' 'unsafe-inline'; "
        "style-src 'self' 'unsafe-inline'; media-src blob: 'self'; "
        "connect-src 'self'; img-src 'self' data:; font-src 'self'; "
        "frame-ancestors 'none'",
    )
    if token_path:
        headers.setdefault("cache-control", "no-store")


def _wants_html(request: Request) -> bool:
    """Return whether the request's Accept header includes HTML.

    Intentionally simple: ``*/*`` and missing Accept fall through to JSON,
    which is what scripted clients and curl expect."""
    return "text/html" in request.headers.get("accept", "").lower()


# Every CSRF refusal, whichever router raised it: the shared console check
# (deps._require_csrf), sign-out, and the synthdetect plugin. Compared
# case-insensitively. An expired form is not a permission problem, so the page
# gets its own title.
_CSRF_DETAILS: frozenset[str] = frozenset(
    {
        "this form is invalid or expired — reload the page and try again",
        "invalid csrf token",
    }
)
_CSRF_PAGE_TITLE = "This page expired"
_CSRF_PAGE_DETAIL = "This form expired. Go back, reload the page, and try again."

# Plain wording for the other 403 details a browser user can hit. The JSON
# detail is unchanged; only the HTML error page reads this map.
_FORBIDDEN_PAGE_DETAIL: dict[str, str] = {
    "account unavailable": "This account is disabled or no longer exists.",
    "write access required": "Your account can't make changes. Ask an admin for access.",
    "admin role required": "Only an admin can do this.",
    "cannot change your own role": "You can't change your own role. Ask another admin.",
    "cannot disable yourself": "You can't disable your own account.",
    "use /account/password to change your own password": (
        "Change your own password on the Account page."
    ),
    "URL ingestion is disabled": (
        "Fetching from a link is turned off. Turn on Download media from a URL"
        " in Settings → General."
    ),
}


def _error_page_values(status_code: int, detail: Any) -> tuple[str, str]:
    """Return client-safe title and detail text for an HTML error page."""
    if status_code >= 500:
        return "Something went wrong", "Voxint ran into an unexpected error."
    if status_code == 404:
        return (
            "Page not found",
            "This page doesn't exist. The link may be old or mistyped.",
        )
    if status_code == 403:
        if str(detail).casefold() in _CSRF_DETAILS:
            return _CSRF_PAGE_TITLE, _CSRF_PAGE_DETAIL
        return "Not allowed", _FORBIDDEN_PAGE_DETAIL.get(str(detail), str(detail))
    return "That didn't work", str(detail)


# The sign-in page a browser gets when the single-operator HTTP Basic prompt
# fails or is cancelled (#872). The browser shows it after the prompt closes, so
# it says where the password came from and how to set a new one.
_SIGN_IN_TITLE = "You are not signed in"
_SIGN_IN_DETAIL = (
    "Voxint did not accept that username and password, or the sign-in box was"
    " closed. Reload the page to try again."
)
# The reset steps depend on where the install keeps the password, read from the
# packaging's VOXINT_INSTALL_KIND marker (settings_view.install_kind). Docker:
# the installer writes VOXINT_PASSWORD='...' into .env (dotenv_squote), which
# cannot hold a ' or end in a backslash. Native macOS: the launcher generates
# it into ~/.voxint-native/state.env and strips one pair of quotes on read.
# Without a marker (running from source) the page names both places.
_SIGN_IN_ADVICE: dict[str, tuple[str, ...]] = {
    "docker": (
        "The password is the one you chose when you installed Voxint. The username"
        " is admin, unless the VOXINT_USER line in Voxint's .env file says otherwise.",
        "Forgot the password? Open the file named .env in your Voxint folder and"
        " change the line that starts with VOXINT_PASSWORD= so it reads"
        " VOXINT_PASSWORD='your-new-password'. Keep the quote marks, and don't put a"
        " ' in the password or end it with a backslash. Save the file, run"
        " docker compose up -d in that folder, and sign in with the new password.",
    ),
    "native": (
        "The username is admin. The password is on the line that starts with"
        " VOXINT_PASSWORD= in the file ~/.voxint-native/state.env. To open it, run"
        " open -e ~/.voxint-native/state.env in Terminal.",
        "To set a new password, change that line to"
        " VOXINT_PASSWORD=your-new-password, typed without quote marks, and save the"
        " file. Then run scripts/native/voxint-native.sh up in your Voxint folder"
        " and sign in with the new password.",
    ),
    "unknown": (
        "The username is admin, unless VOXINT_USER is set. The password is the"
        " VOXINT_PASSWORD setting Voxint was started with.",
        "Forgot the password? Change the VOXINT_PASSWORD line where your install"
        " keeps it: the .env file in your Voxint folder for a Docker install, or"
        " ~/.voxint-native/state.env for the macOS install. Then restart Voxint and"
        " sign in with the new password.",
    ),
}


def _sign_in_advice(request: Request) -> tuple[str, ...]:
    """The reset steps for this install (see ``_SIGN_IN_ADVICE``)."""
    settings = getattr(request.app.state, "settings", None)
    kind = install_kind(settings) if settings is not None else "unknown"
    return _SIGN_IN_ADVICE[kind]


def _is_basic_challenge(exc: HTTPException) -> bool:
    """A 401 from the single-operator HTTP Basic check (it carries the
    ``WWW-Authenticate: Basic`` challenge that makes the browser prompt)."""
    challenge = (exc.headers or {}).get("WWW-Authenticate", "")
    return exc.status_code == 401 and challenge.lower().startswith("basic ")


def _html_error_response(
    request: Request,
    status_code: int,
    detail: Any,
    *,
    sign_in: bool = False,
) -> Response:
    """Render the standalone error template, with a resilient text fallback."""
    if sign_in:
        title, safe_detail = _SIGN_IN_TITLE, _SIGN_IN_DETAIL
    else:
        title, safe_detail = _error_page_values(status_code, detail)
    try:
        response: HTMLResponse = templates.TemplateResponse(
            request,
            "error.html",
            {
                "status_code": status_code,
                "title": title,
                "detail": safe_detail,
                "advice": _sign_in_advice(request) if sign_in else (),
                # A reload re-opens the browser's sign-in box; "Go back" would not.
                "reload_link": sign_in,
            },
            status_code=status_code,
        )
        return response
    except Exception:
        logger.error("failed to render HTML error page", exc_info=True)
        return Response(safe_detail, status_code=status_code, media_type="text/plain")


async def _http_exception_handler(request: Request, exc: HTTPException) -> Response:
    """Render HTTP errors as HTML for browsers and JSON for API clients.

    Non-error status codes (< 400, e.g. 204 with hx-redirect) are returned
    with the original detail and no content-negotiation so the default
    Starlette behavior is preserved."""
    if exc.status_code < 400:
        response = Response(
            status_code=exc.status_code,
            headers=exc.headers,
        )
        _apply_security_headers(
            response.headers, token_path=_is_token_sensitive_path(request.url.path)
        )
        return response
    detail: Any = "Internal Server Error" if exc.status_code >= 500 else exc.detail
    if _wants_html(request):
        response = _html_error_response(
            request, exc.status_code, detail, sign_in=_is_basic_challenge(exc)
        )
    else:
        response = Response(
            json.dumps({"detail": detail}),
            status_code=exc.status_code,
            media_type="application/json",
        )
    if exc.headers and exc.status_code < 500:
        response.headers.update(exc.headers)
    _apply_security_headers(response.headers, token_path=_is_token_sensitive_path(request.url.path))
    return response


async def _console_write_busy(request: Request, exc: Exception) -> Response:
    """A console write that lost a deadlock or lock wait (to a speaker
    re-match, #935): 409 ``X-Voxint-Conflict: busy``, which the editor
    retries once with the same nonce. Nothing was saved: the session rolled
    back before this runs. Any other database error stays a 500."""
    if is_busy_error(exc) and is_console_write(request):
        logger.info("console write %s lost a lock: %s", request.url.path, exc)
        response = busy_response()
        _apply_security_headers(
            response.headers, token_path=_is_token_sensitive_path(request.url.path)
        )
        return response
    raise exc


async def _roster_busy(request: Request, exc: Exception) -> Response:
    """A console write (an enrollment or merge undo archiving the person it
    made) that would have to wait for another recording while holding a
    speaker: the same 409 ``busy`` as a lost lock, retried by the editor.
    The Speakers pages catch :class:`RosterBusyError` themselves."""
    if is_console_write(request):
        logger.info("console write %s refused busy: %s", request.url.path, exc)
        response = busy_response()
        _apply_security_headers(
            response.headers, token_path=_is_token_sensitive_path(request.url.path)
        )
        return response
    raise exc


async def _security_headers_on_error(request: Request, exc: Exception) -> Response:
    """Content-negotiate an unhandled 500 and re-apply the D1 headers.

    Starlette's ``ServerErrorMiddleware`` wraps the whole app *outside* the
    user-added ``_SecurityHeadersMiddleware``, so a truly-unhandled exception's
    500 would otherwise skip the header stamp. Registering this as the ``Exception``
    handler closes that gap. ``ServerErrorMiddleware`` still re-raises after sending
    this response, so it does not mask exceptions from the server or tests."""
    if _wants_html(request):
        response = _html_error_response(request, 500, "Internal Server Error")
    else:
        response = Response(
            json.dumps({"detail": "Internal Server Error"}),
            status_code=500,
            media_type="application/json",
        )
    _apply_security_headers(response.headers, token_path=_is_token_sensitive_path(request.url.path))
    return response


@contextlib.asynccontextmanager
async def _lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Run one-shot startup tasks that need an initialized app state."""
    try:
        from voxint.db.session import build_engine, build_session_factory, session_scope
        from voxint.ingest.service import reconcile_orphaned_incoming

        resolved: Settings = app.state.settings
        factory = app.state.session_factory
        if factory is None:
            factory = build_session_factory(build_engine(resolved.database_url))
            app.state.session_factory = factory
        with session_scope(factory) as session:
            removed = reconcile_orphaned_incoming(session, resolved.media_root)
            if removed:
                logger.info("reconciled %d orphaned incoming file(s)", len(removed))
    except Exception:
        logger.warning("startup reconciler skipped (database unavailable)", exc_info=True)
    yield


def create_app(
    settings: Settings | None = None,
    session_factory: Any = None,
) -> FastAPI:
    # No docs/OpenAPI surfaces: the UI is server-rendered, and generated docs
    # would be the only unauthenticated routes besides /healthz.
    app = FastAPI(
        title="Voxint",
        version=__version__,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        lifespan=_lifespan,
    )
    resolved = settings or get_settings()
    app.state.settings = resolved
    # Plugin framework (issue #138): build + validate the registry once at app
    # startup and store it on app.state for the route / settings / template seams.
    # Boot fails loud on a malformed builtin or an env-sourced plugin invariant
    # violation (validate_boot), matching the worker's import-time fail-loud. The
    # template loader is (re)configured from it so plugin templates render
    # namespaced as <plugin_id>/foo.html. Dormant while BUILTIN is empty: no
    # plugins, no contributions, and the loader stays the pristine core loader.
    registry = load_plugins(resolved)
    validate_boot(registry, settings=resolved)
    app.state.plugins = registry
    _configure_template_loader(_plugin_template_dirs(registry))
    # CSRF signing secret: the configured value when set, otherwise a secret
    # auto-generated and persisted to the data directory on first run (so open
    # forms survive a restart and multiple workers share the same secret).
    if resolved.csrf_secret:
        app.state.csrf_secret = resolved.csrf_secret
    else:
        from voxint.api.csrf import load_or_create_csrf_secret

        app.state.csrf_secret = load_or_create_csrf_secret(resolved.media_root)
    if resolved.voxint_multi_user:
        from voxint.api.csrf import load_or_create_session_secret

        app.state.session_secret = load_or_create_session_secret(resolved.media_root)
    else:
        app.state.session_secret = None
    # Lazy: building the engine at import time would make `/healthz` (and any
    # DB-less test import) depend on a reachable database.
    app.state.session_factory = session_factory
    # Service lifecycle controller (#556): instantiated once at startup, used
    # by the Status page to offer restart buttons when the backend supports it.
    from voxint.api.service_control import get_controller

    app.state.service_controller = get_controller(resolved)
    app.state.media_gate = None
    # Coarse, header-only body-size gate that runs before any route parses the
    # body (see _RequestSizeLimitMiddleware); the streaming per-file cap stays
    # authoritative. Envelope allowance keeps a max-sized file from tripping it.
    app.add_middleware(
        _RequestSizeLimitMiddleware,
        max_bytes=resolved.upload_max_bytes + _UPLOAD_ENVELOPE_ALLOWANCE,
    )
    # Default Referrer-Policy on every response (+ no-store on /review) so a
    # token-bearing review URL never leaks in a Referer header (finding D1). Added
    # last → outermost among user middleware, so it decorates normal responses and
    # redirects; the Exception handler below covers unhandled 500s, which Starlette
    # generates OUTSIDE this middleware.
    app.add_middleware(_SecurityHeadersMiddleware)
    # Starlette raises its base HTTPException for router-generated errors such
    # as a nonexistent path; FastAPI's HTTPException is a subclass used by routes.
    app.add_exception_handler(
        StarletteHTTPException,
        _http_exception_handler,  # type: ignore[arg-type]
    )
    app.add_exception_handler(HTTPException, _http_exception_handler)  # type: ignore[arg-type]
    app.add_exception_handler(DBAPIError, _console_write_busy)
    app.add_exception_handler(RosterBusyError, _roster_busy)
    app.add_exception_handler(Exception, _security_headers_on_error)
    _register_routes(app)
    return app


def _iter_api_routes(routes: Iterable[object]) -> Iterator[APIRoute]:
    """Yield every :class:`APIRoute` reachable from ``routes``, descending mounts.

    FastAPI mounts an included ``APIRouter`` as a sub-route that exposes the
    original router on ``original_router`` rather than flattening its routes, so
    each per-area router under the ``console`` aggregator — and each plugin
    router included alongside them (#138) — sits nested. A single-level walk
    misses those routes entirely, which is why the plugin-vs-core collision
    guard and the route-inventory contract test both recurse here. Non-APIRoute
    mounts without an ``original_router`` (static-file mounts) yield nothing.
    """
    for route in routes:
        if isinstance(route, APIRoute):
            yield route
        else:
            sub = getattr(route, "original_router", None)
            if sub is not None:
                yield from _iter_api_routes(sub.routes)


def _register_routes(app: FastAPI) -> None:
    # Two registrars: `app` carries the onboarding-gate-EXEMPT routes (liveness,
    # the static asset routes, and the setup wizard's setup_router); `console`
    # aggregates every per-area router, and each of those declares its own
    # router-level require_onboarded dependency (routers/deps.py).
    #
    # Two layers of gating:
    # - require_onboarded rides each per-area router (not this aggregator),
    #   because an outer router's dependencies do not appear in a nested
    #   route's dependant tree, which is where the characterization contract
    #   reads gating from.
    # - viewer_write_guard rides this aggregator (#363): POST/PUT/PATCH/DELETE
    #   → 403 for viewers. Runtime-effective but invisible to dependant-tree
    #   introspection, so coverage is verified by the write-gate tests, not
    #   the characterization contract.
    #
    # Exemption stays structural: a route is exempt from the onboarding gate
    # iff it reaches the app outside a gated family router. setup_router
    # carries its own viewer_write_guard. New console routes go on their area
    # router.
    console = APIRouter(dependencies=[Depends(viewer_write_guard)])

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    # ---- First-run setup wizard (issue #3): moved to routers/settings.py
    # (setup_router, registered on `app` so the onboarding gate exempts it).
    app.include_router(setup_router)
    app.include_router(setup_pending_router)
    app.include_router(auth_router)
    app.include_router(account_router)

    # ---- Home (Console 2.0 P1, #152): the landing page at /. Registered
    # first among the console families so the root route sits early in the
    # match/inventory order, where the old index redirect lived.
    console.include_router(home_router)

    # ---- Media library (Console 2.0 P2a, #153): the /media file listing, and
    # the browser's only upload / URL-fetch surface (#682).
    console.include_router(media_router)

    # ---- Media detail / editor (Console 2.0 P3a, #156): the /media/{id} page.
    # Registered immediately after media_router so the UUID path parameter does
    # not shadow the library's named action routes (/media/submit etc.).
    console.include_router(editor_router)

    # ---- Projects (Console 2.0 P2b, #153): the /projects list + detail pages.
    # Always registered (stable route inventory); require_projects_enabled 404s
    # them until the flag is on. Registering /projects is what flips
    # app.state.projects_routed, so the sidebar's Projects link appears only once
    # these pages exist AND console_projects_enabled is set.
    console.include_router(projects_router)

    # ---- Explore (corpus-wide evidence browser, #331): KWIC concordance,
    # term stats, and word cloud across the transcript corpus. The /search
    # route is retained in legacy_runs but redirects here for continuity.
    console.include_router(explore_router)

    # ---- Command palette search (#162): entity + passage search JSON
    # endpoints. Always registered (stable route inventory); the router's
    # require_palette_enabled gate 404s until the flag is on.
    console.include_router(palette_router)

    # ---- Quote board (issue #338, Phase 6): save/manage/export KWIC evidence.
    console.include_router(quotes_router)

    # ---- Run submission/browsing/transcript: moved to
    # routers/legacy_runs.py; included here to keep registration order.
    console.include_router(runs_core_router)

    @app.get("/static/htmx.min.js")
    def htmx_asset(operator: OperatorDep) -> FileResponse:
        # Served as a route, not a StaticFiles mount: mounts bypass the auth
        # dependency, and "everything but /healthz authenticates" is a stated
        # invariant worth keeping absolute.
        return FileResponse(
            Path(__file__).parent / "static" / "htmx.min.js",
            media_type="text/javascript",
        )

    @app.get("/favicon.ico")
    def favicon_asset(operator: OperatorDep) -> FileResponse:
        # A route, not a StaticFiles mount, for the same reason as htmx_asset:
        # "everything but /healthz authenticates" is absolute, so the pre-auth
        # favicon request from a fresh tab 401s (browsers tolerate that; the
        # icon loads with the first authenticated page). Served as PNG under the
        # .ico name so <link>-less requests (browser default probe) still hit.
        # Not immutable: the icon may change across versions under this URL.
        return FileResponse(
            Path(__file__).parent / "static" / "favicon.png",
            media_type="image/png",
            headers={"Cache-Control": "private, max-age=86400"},
        )

    @app.get("/static/app/{asset_path:path}")
    def app_asset(asset_path: str, operator: OperatorDep) -> FileResponse:
        # Same rationale as htmx_asset: a route, not a StaticFiles mount, so the
        # operator auth dependency stays on every byte served ("everything but
        # /healthz authenticates" is absolute). asset_path is untrusted request
        # input; resolve()+is_relative_to() closes the traversal a StaticFiles
        # mount would otherwise expose. The containment guard runs BEFORE any
        # filesystem access, so a traversal attempt gets no timing signal about
        # what exists outside the root. Mirrors the resolve-then-contain shape
        # the model services use for media paths (resolve_media_path).
        # {asset_path:path} (greedy) is required — Vite nests output under
        # assets/, so a plain segment converter would 404 on any '/'.
        candidate = (_APP_ASSETS_DIR / asset_path).resolve()
        if not candidate.is_relative_to(_APP_ASSETS_DIR):
            raise HTTPException(status_code=404, detail="not found")
        if not candidate.is_file():
            raise HTTPException(status_code=404, detail="not found")
        media_type = _APP_ASSET_MEDIA_TYPES.get(candidate.suffix, "application/octet-stream")
        headers: dict[str, str] = {}
        # Hashed filenames are fingerprinted, so long-immutable caching is safe
        # and honest; unhashed entry names must not get it (they change in place).
        if _looks_hashed(candidate.name):
            headers["Cache-Control"] = "public, max-age=31536000, immutable"
        return FileResponse(candidate, media_type=media_type, headers=headers)

    # ---- Legacy review transcript redirect (issue #158): the old
    # /review/{run_id}/transcript page redirects to the editor. Registered
    # at the same position the retired transcript_router occupied.
    console.include_router(adjudication_transcript_redirect_router)

    # ---- Run actions (requeue/cancel/archive/notes/export): moved to
    # routers/legacy_runs.py; included here to keep registration order.
    console.include_router(runs_actions_router)

    # ---- Review queue, workbench, annotations (issues #16/#86): moved to
    # routers/adjudication_api.py; included here to keep registration order.
    console.include_router(adjudication_router)

    # ---- Metrics, dashboard, resources: moved to routers/legacy_runs.py;
    # included here to keep registration order.
    console.include_router(runs_dashboards_router)

    # ---- Settings + guided-tutorial lifecycle: moved to routers/settings.py;
    # included here to keep registration order.
    console.include_router(settings_router)

    # ---- Speaker roster + web research (issue #7 / #42): moved to
    # routers/speakers.py; included here to keep registration order.
    console.include_router(speakers_router)

    # ---- Jobs compatibility aliases: /jobs + /jobs/{run_id} redirect to /runs.
    console.include_router(jobs_router)

    # ---- Activity poll endpoint (Console 2.0 P7, #162): /activity/events.
    # Registered next to Jobs (its badge + toast links target /runs). Dark-ship:
    # always registered so the route inventory is stable; the handler 404s until
    # console_activity_enabled is on.
    console.include_router(activity_router)
    # activity_stream_router is registered on the app directly (below), NOT on
    # the console, so it does not inherit viewer_write_guard's _resolve_identity
    # → SessionDep chain. The stream does its own short-lived auth internally.

    # ---- Run assets, translation, media streaming: moved to
    # routers/legacy_runs.py; included here to keep registration order.
    console.include_router(runs_tail_router)

    # Plugin routers (issue #138): build each active plugin's router with the
    # capped deps bundle, reject any (path, method) claimed by two plugins BEFORE
    # mounting (the route-inventory contract test additionally catches a plugin
    # colliding with a CORE route), then mount each behind a gated wrapper so
    # plugin routes run behind require_onboarded like every console route. The
    # wrapper is needed because the onboarding gate rides each per-area router,
    # not the console aggregator (viewer_write_guard rides the aggregator but
    # require_onboarded does not); on main's pre-P0b layout the gated
    # `protected` router provided this at runtime. URLs are frozen contract, so
    # no prefix is forced. Empty registry => nothing built, nothing mounted,
    # byte-identical route table.
    registry: PluginRegistry = app.state.plugins
    plugin_deps = PluginRouteDeps(
        templates=templates,
        get_session=_get_session,
        verify_csrf=_verify_plugin_csrf,
        render_settings_page=lambda request, session, **overrides: templates.TemplateResponse(
            request,
            _settings_page_template(request),
            _settings_context(request, session, **overrides),
        ),
    )
    built_routers: list[APIRouter] = []
    routes_by_plugin: dict[str, list[tuple[str, str]]] = {}
    for plugin in registry.plugins:
        router = plugin.build_router(plugin_deps)
        if router is None:
            continue
        built_routers.append(router)
        routes_by_plugin[plugin.manifest.id] = [
            (getattr(route, "path", ""), method)
            for route in router.routes
            for method in (getattr(route, "methods", None) or ())
        ]
    collisions = find_route_collisions(routes_by_plugin)
    if collisions:
        raise PluginError("plugin route collisions: " + "; ".join(collisions))
    # Plugin-vs-core collisions (issue #138): a plugin claiming a (path, method)
    # a core route already owns fails boot too, mirroring the worker's
    # _CORE_TASK_NAMES guard. find_route_collisions above only catches
    # plugin-vs-plugin; without this a converted plugin (#139+) that squats a core
    # route would mount an unreachable shadow that route dispatch order hides.
    # Core routes are the exempt app-level routes plus every route already on
    # `console` (mounted below, so not yet on `app`).
    core_pairs = {
        (route.path, method)
        for route in (
            *_iter_api_routes(app.routes),
            *_iter_api_routes(console.routes),
        )
        for method in (route.methods or ())
    }
    core_conflicts = sorted(
        f"{method.upper()} {path}: claimed by plugin {plugin_id} and a core route"
        for plugin_id, routes in routes_by_plugin.items()
        for path, method in routes
        if (path, method.upper()) in core_pairs
    )
    if core_conflicts:
        raise PluginError("plugin route collisions with core: " + "; ".join(core_conflicts))
    # Reject plugin routes under /api/ — the public API sub-app owns that
    # prefix and plugin routes mounted on the console would shadow it.
    api_squatters = sorted(
        f"{plugin_id}: {path}"
        for plugin_id, routes in routes_by_plugin.items()
        for path, _method in routes
        if path.startswith("/api/")
    )
    if api_squatters:
        raise PluginError(
            "plugin routes must not use the /api/ prefix: " + "; ".join(api_squatters)
        )
    if built_routers:
        gated_plugins = APIRouter(dependencies=[Depends(require_onboarded)])
        for router in built_routers:
            gated_plugins.include_router(router)
        console.include_router(gated_plugins)

    app.include_router(console)

    # SSE stream lives outside the console so it does not inherit
    # viewer_write_guard → SessionDep (N5 fix).
    app.include_router(activity_stream_router)

    # Public REST API: separate sub-app with its own OpenAPI, bearer auth, and
    # JSON-only exception handlers. Mounted before the area-flag stamps so it
    # does not pollute _iter_api_routes (mounted apps are opaque to it).
    from voxint.api.api_app import create_api_app

    api_app = create_api_app()
    api_app.state.settings = app.state.settings
    api_app.state.session_factory = app.state.session_factory
    api_app.state.plugins = app.state.plugins
    app.mount("/api/v1", api_app)

    # Console area-flag guard (#152 review): the sidebar and Home render a
    # dark-shipped area's links only when its flag is on AND its routes exist,
    # so flipping CONSOLE_PROJECTS_ENABLED before the projects phase lands can
    # never advertise a guaranteed 404. Computed once here (the route table is
    # fixed after startup); the shell context processor reads it per request.
    app.state.projects_routed = any(
        route.path == "/projects" for route in _iter_api_routes(app.routes)
    )
    # Activity (#162) dark-ships routed-but-undiscovered: /activity/events always
    # registers, so this stamp is always true. shell.activity_enabled ANDs the
    # flag and this stamp.
    app.state.activity_routed = any(
        route.path == "/activity/events" for route in _iter_api_routes(app.routes)
    )


app = create_app()
