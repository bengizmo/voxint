"""Read-only preflight checks behind ``voxint doctor``.

Each check answers one question — is this dependency reachable? — and returns a
:class:`CheckResult` rather than raising, so the command can report every
dependency's state in one pass and pick a single exit code at the end.

Two deliberate rules:

* **Hard vs advisory.** Postgres, Redis, and the three model services are hard —
  the pipeline cannot run without them, so a failure sets exit 1. The Hugging
  Face token and both LLM lanes (the bundled local model and the BYO endpoint,
  #316) are advisory: the default install needs no HF token (weights are
  vendored) and enhancement is best-effort, so their state is reported but never
  changes the exit code. An enabled-but-unconfigured BYO endpoint reports an
  ok-state "not configured" without being probed at all.
* **Expected stops.** With GPU sharing on (``GPU_PHASE_ENABLED``), the model
  services are stopped on purpose while the GPU serves the language model, and
  the language model is stopped on purpose while Voxint holds the GPU. Such a
  result is advisory with ``expected_stop=True``: shown as off, never a failure,
  never a nonzero exit.
* **No secrets in output.** ``database_url``/``redis_url``/``llm_api_key`` are
  credentials. A detail string therefore never echoes a URL, a token, or a raw
  exception (a DSN can ride inside ``str(exc)``) — only the exception *type* and
  a static phrase. Callers print these details verbatim.
"""

import contextlib
import os
import shutil
import subprocess
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Literal

import httpx
from sqlalchemy import Engine, select, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from voxint.api.health_probe import ServiceHealth, connection_never_opened, probe_services
from voxint.app_settings import (
    byo_llm_configured,
    get_app_settings,
    llm_bundled_active,
    resolve_effective_filler_list,
    resolve_effective_llm_api_key,
    resolve_effective_llm_enabled,
    resolve_effective_llm_endpoint,
    resolve_effective_ytdlp_enabled,
)
from voxint.config import Settings
from voxint.export.filler_lists import ENGLISH, FillerListError
from voxint.gpu_phase.state import (
    NEVER_TICKED,
    GpuPhase,
    GpuPhaseSnapshot,
    OperatorRequest,
    read_phase,
)
from voxint.gpu_phase.visibility import (
    LLM_EXPECTED_DOWN_DETAIL,
    NO_ROW_SUMMARY,
    PHASE_SUMMARY,
    display_error,
    is_fresh,
    llm_expected_down,
    model_service_stop_detail,
    not_run_text,
    stale_after_seconds,
    utc_minute,
)

HF_WHOAMI_URL = "https://huggingface.co/api/whoami-v2"

# The detail string check_llm emits for an enabled-but-unconfigured BYO endpoint
# (#316). A shared constant, not inline prose: the status page keys the BYO
# row's off-state on it, so a copy edit in one place must break loudly.
LLM_NOT_CONFIGURED_DETAIL = "not configured"


@dataclass(frozen=True)
class CheckResult:
    """One dependency's outcome. ``hard`` failures drive a nonzero exit code."""

    name: str
    ok: bool
    hard: bool
    detail: str  # plain-language; never a credential, URL, or raw exception text
    # Down on purpose (GPU sharing stopped it). Always paired with ok=False and
    # hard=False, so the exit code ignores it; displays render it as "off".
    expected_stop: bool = False
    # No answer at all (connection failed or timed out), which is how a stopped
    # service looks. Only such a result can become an expected stop; an answered
    # failure (HTTP 401/5xx, a malformed body) or a bad URL is always reported.
    not_running: bool = False


def _safe(exc: Exception) -> str:
    """The exception's type name only — ``str(exc)`` can embed a DSN/password."""
    return type(exc).__name__


def check_filler_list(settings: Settings, engine: Engine) -> CheckResult:
    """Advisory: report configured sources only when the saved row is readable."""
    try:
        with Session(engine) as session:
            fillers = resolve_effective_filler_list(
                get_app_settings(session), settings, language=ENGLISH
            )
        parts = [f"preset {fillers.preset_version}"]
        for name, label, entries, source in (
            ("add", "additions", fillers.added, fillers.add_source),
            ("keep", "keeps", fillers.kept, fillers.keep_source),
        ):
            if source == "none":
                detail = f"{label}: none"
            else:
                origin = "settings" if source == "settings" else "the environment"
                detail = f"{label} from {origin} ({len(entries)})"
                if name in fillers.env_overridden:
                    detail += ", overriding the environment"
            parts.append(detail)
        return CheckResult("filler list", True, False, "; ".join(parts))
    except FillerListError:
        detail = (
            "the saved list is not valid; exports that leave out filler words are refused "
            "until it is saved again in settings"
        )
    except SQLAlchemyError:
        # DB down (check_database reports it) or unmigrated: no effective list to claim.
        detail = "could not read the saved settings; only the environment's lists are known"
    except Exception as exc:  # a check reports, never raises (module contract)
        detail = f"check failed ({_safe(exc)})"
    return CheckResult("filler list", False, False, detail)


def check_database(engine: Engine) -> CheckResult:
    """Hard: a bare ``SELECT 1`` proves the connection and credentials work."""
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
    except Exception as exc:  # any driver/transport failure is a down dependency
        return CheckResult("postgres", False, True, f"connection failed ({_safe(exc)})")
    return CheckResult("postgres", True, True, "connected")


def check_redis(url: str, *, client: object | None = None) -> CheckResult:
    """Hard: the broker/result backend must answer PING.

    ``client`` is injectable for tests (any object with ``ping()``); otherwise a
    short-timeout client is built from ``url`` and closed here.
    """
    import redis

    # Construction is inside the try: redis.from_url raises ValueError on a
    # malformed DSN, and that must normalize to a hard FAIL, not escape as a
    # traceback (which would also violate the no-raw-exceptions rule).
    r: object | None = None
    try:
        r = client if client is not None else redis.Redis.from_url(
            url, socket_connect_timeout=3.0, socket_timeout=3.0
        )
        r.ping()  # type: ignore[attr-defined]
    except Exception as exc:
        return CheckResult("redis", False, True, f"unreachable ({_safe(exc)})")
    finally:
        if client is None and r is not None:
            with contextlib.suppress(Exception):
                r.close()  # type: ignore[attr-defined]
    return CheckResult("redis", True, True, "reachable")


def _model_results(health: list[ServiceHealth]) -> list[CheckResult]:
    results = []
    for item in health:
        detail = f"ready ({item.device})" if item.up and item.device else item.detail
        results.append(
            CheckResult(item.name, item.up, True, detail, not_running=item.not_running)
        )
    return results


def check_models(settings: Settings, *, client: httpx.Client | None = None) -> list[CheckResult]:
    """Hard: probe each model service's ``/healthz`` (reuses the wizard's probe).

    A ready service reports its compute device (cpu/cuda/rocm) — surface it so the
    operator can confirm the GPU tier actually took.
    """
    return _model_results(probe_services(settings, client=client))


def check_voice_embedding_spaces(
    engine: Engine, service_space: str | None
) -> CheckResult:
    """Advisory warning for mixed or service-stale stored voice-vector spaces."""
    from voxint.db.models import DiarizationTurn, SpeakerEmbedding

    try:
        with Session(engine) as session:
            turn_spaces = set(
                space
                for space in session.scalars(
                    select(DiarizationTurn.embedding_space)
                    .distinct()
                    .where(DiarizationTurn.embedding_space.is_not(None))
                )
                if space is not None
            )
            enrollment_spaces = set(
                space
                for space in session.scalars(
                    select(SpeakerEmbedding.embedding_space)
                    .distinct()
                    .where(SpeakerEmbedding.embedding_space.is_not(None))
                )
                if space is not None
            )
            spaces = tuple(turn_spaces | enrollment_spaces)
    except SQLAlchemyError as exc:
        return CheckResult(
            "voice embedding spaces",
            False,
            False,
            f"could not inspect stored spaces ({_safe(exc)})",
        )
    stale = service_space is not None and any(space != service_space for space in spaces)
    if len(spaces) > 1 or stale:
        rendered = ", ".join(sorted(spaces)) or "none"
        target = f"; service reports {service_space}" if service_space is not None else ""
        return CheckResult(
            "voice embedding spaces",
            False,
            False,
            f"stored spaces: {rendered}{target}; run voxint speakers re-embed",
        )
    if not spaces:
        return CheckResult("voice embedding spaces", True, False, "no stored voice vectors")
    return CheckResult(
        "voice embedding spaces", True, False, f"consistent ({spaces[0]})"
    )


GPU_SHARING_CHECK = "gpu sharing"
# Added to the GPU sharing detail while the phase row is fresh but the GPU
# sharing task has never checked the language model: the row came from the
# migration, and the task has not ticked yet (#880 browser F2).
GPU_SHARING_STARTING_NOTE = "the GPU sharing task has not checked in yet"
_MODEL_SERVICE_CHECKS = frozenset({"transcription", "diarization", "speaker embedding"})
# Only the operator's own endpoint: the other service on a shared GPU is a
# host LLM server reached through LLM_BASE_URL. The bundled model is a Voxint
# container that GPU sharing never stops, so it keeps its honest state.
_SHARED_LLM_CHECK = "llm endpoint"

_REQUEST_TEXT = {
    OperatorRequest.AUDIO: "operator asked for audio work now",
    OperatorRequest.RELEASE: "operator asked to release the GPU",
}


def gpu_phase_stale_after_seconds(tick_seconds: int) -> int:
    return stale_after_seconds(tick_seconds)


def check_gpu_phase(
    *,
    enabled: bool,
    snapshot: GpuPhaseSnapshot | None,
    now: datetime,
    tick_seconds: int,
    read_error: str | None = None,
) -> CheckResult | None:
    """Advisory: which phase GPU sharing is in, in plain words. None when off.

    ``error`` and an unanswered or stale LLM readiness check are not ok.
    A failed attempt that is backing off is
    reported in the detail but stays ok, since the next tick retries it. A row
    the phase task has not written for ``max(3 * tick, 120)`` seconds means the
    task is not running, which is reported first: nothing else can change then.
    ``last_error`` is shown through :func:`display_error` (control characters
    stripped, length bounded).
    """
    if not enabled:
        return None
    if read_error is not None:
        return CheckResult(
            GPU_SHARING_CHECK, False, False, f"could not read the phase ({read_error})"
        )
    if snapshot is None:
        # Both lanes stay closed until the GPU sharing task writes the row; if it
        # never does, its worker is not running.
        return CheckResult(
            GPU_SHARING_CHECK,
            False,
            False,
            f"{NO_ROW_SUMMARY}; check that the gpu-phase worker is running",
        )
    if not is_fresh(snapshot, now=now, tick_seconds=tick_seconds):
        return CheckResult(
            GPU_SHARING_CHECK,
            False,
            False,
            f"{not_run_text(snapshot.updated_at)}; check that the gpu-phase service "
            "from compose.gpu-phase.yaml is running",
        )
    phase = snapshot.phase
    if phase == GpuPhase.ERROR:
        reason = display_error(snapshot.last_error) if snapshot.last_error else None
        detail = PHASE_SUMMARY[phase] + (f" ({reason})" if reason else "")
        return CheckResult(
            GPU_SHARING_CHECK,
            False,
            False,
            f"{detail}; language-model work is paused; run voxint gpu-phase release",
        )
    since = (
        f" since {utc_minute(snapshot.phase_since)}"
        if snapshot.phase_since != NEVER_TICKED
        else ""
    )
    from voxint.gpu_phase.state import llm_lane_ready
    from voxint.gpu_phase.visibility import readiness_summary

    ready = phase != GpuPhase.LLM or llm_lane_ready(
        phase, snapshot.llm_ready, snapshot.llm_checked_at, tick_seconds=tick_seconds, now=now
    )
    summary = readiness_summary(snapshot, tick_seconds=tick_seconds, now=now)
    parts = [summary + since if ready else summary]
    if not ready and snapshot.llm_checked_at is None:
        parts.append(GPU_SHARING_STARTING_NOTE)
    if snapshot.operator_request is not None:
        parts.append(_REQUEST_TEXT[snapshot.operator_request])
    if snapshot.failures and snapshot.retry_after is not None:
        failed = f"last attempt failed, next try after {utc_minute(snapshot.retry_after)}"
        if snapshot.last_error:
            failed += f" ({display_error(snapshot.last_error)})"
        parts.append(failed)
    return CheckResult(GPU_SHARING_CHECK, ready, False, "; ".join(parts))


def apply_gpu_phase(results: list[CheckResult], phase: GpuPhase) -> list[CheckResult]:
    """Re-mark the dependencies GPU sharing stopped on purpose as expected stops.

    The caller passes a phase only from a present, fresh row. Only a result that
    did not answer at all (``not_running``) changes: a service that answers, or
    answers with an error, is reported as it is, whatever the phase.
    """
    service_detail = model_service_stop_detail(phase)
    llm_down = llm_expected_down(phase)
    adjusted: list[CheckResult] = []
    for result in results:
        if result.not_running and result.name in _MODEL_SERVICE_CHECKS and service_detail:
            result = CheckResult(
                result.name, False, False, service_detail, expected_stop=True, not_running=True
            )
        elif result.not_running and result.name == _SHARED_LLM_CHECK and llm_down:
            result = CheckResult(
                result.name,
                False,
                False,
                LLM_EXPECTED_DOWN_DETAIL,
                expected_stop=True,
                not_running=True,
            )
        adjusted.append(result)
    return adjusted


def _read_gpu_phase(
    settings: Settings, engine: Engine
) -> tuple[GpuPhaseSnapshot | None, str | None]:
    """(snapshot, None), or (None, exception type) when the row cannot be read."""
    if not settings.gpu_phase_enabled:
        return None, None
    try:
        with Session(engine) as session:
            return read_phase(session), None
    except SQLAlchemyError as exc:
        return None, _safe(exc)


def check_hf_token(token: str | None, *, client: httpx.Client) -> CheckResult:
    """Advisory: validate ``HF_TOKEN`` via whoami. Absent is fine (vendored weights)."""
    if not token:
        return CheckResult(
            "hugging face token", True, False, "not set (default install needs none)"
        )
    try:
        resp = client.get(HF_WHOAMI_URL, headers={"Authorization": f"Bearer {token}"})
    except httpx.HTTPError as exc:
        return CheckResult("hugging face token", False, False, f"check failed ({_safe(exc)})")
    if resp.status_code == 200:
        try:
            body = resp.json()
        except ValueError:
            body = None
        # A valid-JSON but non-object body (a captive portal/proxy answering 200
        # with `[]` or `"ok"`) must not crash .get — guard the type explicitly.
        name = body.get("name") if isinstance(body, dict) else None
        return CheckResult(
            "hugging face token", True, False, f"valid ({name})" if name else "valid"
        )
    if resp.status_code == 401:
        return CheckResult("hugging face token", False, False, "rejected (401)")
    return CheckResult("hugging face token", False, False, f"HTTP {resp.status_code}")


def check_llm_bundled(
    *, active: bool, base_url: str, client: httpx.Client
) -> CheckResult | None:
    """Advisory: does the bundled local LLM answer ``/models``, when active (#316).

    ``active`` is :func:`~voxint.app_settings.llm_bundled_active` — the single
    predicate the enhancement/run-asset routing sites resolve through, so this
    check can never disagree with what a run would use. Returns ``None`` when the
    bundle is inactive: an install without the bundle has nothing to probe, and
    the status page renders that as an honest "off" row instead.

    The probe mirrors :func:`check_llm`'s shape (GET ``<base>/models``, keyless —
    the bundled endpoint takes no key). ``hard=False``: the bundle is best-effort
    polish, never a pipeline dependency, so its state never changes the exit code.
    """
    if not active:
        return None
    url = base_url.rstrip("/") + "/models"
    try:
        resp = client.get(url)
    except httpx.InvalidURL:
        return CheckResult("llm bundled", False, False, "invalid url")
    except Exception as exc:
        return CheckResult("llm bundled", False, False, f"unreachable ({_safe(exc)})")
    if resp.is_success:
        return CheckResult("llm bundled", True, False, f"reachable (HTTP {resp.status_code})")
    return CheckResult("llm bundled", False, False, f"rejected (HTTP {resp.status_code})")


def check_llm(
    *, enabled: bool, configured: bool, base_url: str, api_key: str, client: httpx.Client
) -> CheckResult | None:
    """Advisory: does the LLM endpoint answer ``/models`` with a 2xx, when on.

    Takes the EFFECTIVE LLM configuration (issue #10): ``enabled`` is the row's
    enablement over env, and ``base_url``/``api_key`` are row-wins-over-env resolved
    by :func:`run_diagnostics` — so ``doctor`` reflects a UI-stored key/endpoint, not
    just env. Returns ``None`` when enhancement is off — an unconfigured, unused LLM
    is not a fault.

    A 2xx is the only *ready* answer. A 4xx/5xx means the host is reachable but
    *rejected* the probe — a wrong key returns 401, a wrong endpoint path returns 404,
    a broken provider returns 5xx — and a real enhancement call would be rejected the
    same way (the LLM client treats >=400 as an error), so it is reported as an
    advisory miss, never as ready: an honest first-run screen must not paint a bad key
    green (issue #61). Everything is advisory (``hard=False``) — the endpoint's state
    never blocks the pipeline. The base URL and key are never printed, and this check
    never raises into its caller: a transport failure, a malformed URL, or any other
    error building/sending the request (e.g. a non-encodable ``api_key``) all normalize
    to a redacted, type-only advisory miss.

    ``configured`` is :func:`~voxint.app_settings.byo_llm_configured` — whether a
    DISTINCT, deliberately-configured BYO endpoint exists. When LLM work is
    enabled but the BYO endpoint is the untouched install default with no key
    (a bundled-only install, #316), probing would report "rejected (HTTP 401)"
    for an endpoint the operator never chose: instead this returns an ok-state
    "not configured" without probing, so doctor, the setup wizard, and the
    status page all stop false-alarming together. A DELIBERATELY configured
    endpoint that rejects still reports honestly — a broken deliberate config
    is real information.
    """
    if not enabled:
        return None
    if not configured:
        return CheckResult("llm endpoint", True, False, LLM_NOT_CONFIGURED_DETAIL)
    url = base_url.rstrip("/") + "/models"
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    try:
        resp = client.get(url, headers=headers)
    except httpx.InvalidURL:
        # InvalidURL is NOT an httpx.HTTPError; a malformed llm_base_url would
        # otherwise escape this advisory check and abort the whole doctor run.
        return CheckResult("llm endpoint", False, False, "invalid url")
    except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
        # A refused or unresolved connection is the shape of a stopped server
        # (GPU sharing, #748); connection_never_opened keeps TLS failures and
        # connect timeouts honest. A read/write/pool timeout falls through below.
        return CheckResult(
            "llm endpoint",
            False,
            False,
            f"unreachable ({_safe(exc)})",
            not_running=connection_never_opened(exc),
        )
    except Exception as exc:
        # Best-effort boundary: httpx.HTTPError (transport) but ALSO anything else the
        # request construction/send can raise — e.g. a non-ASCII env ``api_key`` httpx
        # cannot encode into the Authorization header (UnicodeEncodeError). All become a
        # redacted advisory miss so this diagnostic never 500s its caller (the wizard).
        return CheckResult("llm endpoint", False, False, f"unreachable ({_safe(exc)})")
    if resp.is_success:
        return CheckResult("llm endpoint", True, False, f"reachable (HTTP {resp.status_code})")
    return CheckResult("llm endpoint", False, False, f"rejected (HTTP {resp.status_code})")


def check_ytdlp_js_runtime(*, ytdlp_enabled: bool) -> CheckResult | None:
    """Advisory: is a Deno runtime available for yt-dlp's JS challenge solver?

    yt-dlp enables only Deno by default (the downloader passes ``--no-config``
    and supplies no ``--js-runtimes``), so Node/Bun/QuickJS on PATH would not
    actually be used. This checks for Deno specifically.
    """
    if not ytdlp_enabled:
        return None
    deno = shutil.which("deno")
    if deno is None:
        return CheckResult(
            "yt-dlp JS runtime",
            False,
            False,
            "no Deno found on PATH; YouTube downloads may fail "
            "(install Deno or update the Voxint image)",
        )
    try:
        result = subprocess.run(
            [deno, "--version"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        version_line = (
            result.stdout.split("\n")[0].strip() if result.stdout else "unknown"
        )
    except (OSError, subprocess.TimeoutExpired):
        version_line = "unknown"
    return CheckResult("yt-dlp JS runtime", True, False, version_line)


def run_diagnostics(
    settings: Settings,
    engine: Engine,
    *,
    hf_token: str | None = None,
    http_client: httpx.Client,
    redis_client: object | None = None,
    include_hf_token: bool = True,
) -> list[CheckResult]:
    """Run every check in dependency order and collect the results.

    ``hf_token`` defaults to reading ``HF_TOKEN`` from the environment (it is not a
    Setting); pass it explicitly in tests. The caller owns ``engine``/``http_client``.

    ``include_hf_token=False`` drops the Hugging Face check entirely — this is both a
    display choice and a network one: ``check_hf_token`` makes a live ``whoami`` GET to
    huggingface.co, so skipping it keeps the caller (the setup wizard's SERVICES step,
    issue #61) from making an external internet call it has no reason to — the default
    install runs on vendored weights and needs no HF token.
    """
    token = hf_token if hf_token is not None else os.environ.get("HF_TOKEN")
    results = [check_database(engine), check_redis(settings.redis_url, client=redis_client)]
    service_health = probe_services(settings, client=http_client)
    results.extend(_model_results(service_health))
    embedder_health = next(
        (item for item in service_health if item.name == "speaker embedding"), None
    )
    service_space = (
        embedder_health.embedding_space if embedder_health and embedder_health.up else None
    )
    results.append(
        check_voice_embedding_spaces(engine, service_space)
    )
    if include_hf_token:
        results.append(check_hf_token(token, client=http_client))
    # Resolve the effective LLM config from the app_settings row (issue #10) in a
    # short read-only session on the caller's engine: a UI-stored key/endpoint and
    # the row's enablement win over env, so doctor reports what a run would actually
    # use. Attributes are read INSIDE the session (a detached row can't lazy-load).
    # If the row can't be read — the DB is down (which check_database already
    # reports) or unmigrated — fall back to env rather than crash this advisory
    # check; that is robustness for a diagnostic, not a fallback masking a fault.
    llm_enabled = settings.llm_enabled
    base_url, api_key = settings.llm_base_url, settings.llm_api_key.strip()
    byo_configured = byo_llm_configured(None, settings)
    bundled_active = llm_bundled_active(None, settings)
    with contextlib.suppress(SQLAlchemyError), Session(engine) as session:
        row = get_app_settings(session)
        # Enablement resolves through the SAME canonical row-over-env helpers the
        # pipeline and enrichment gates use, so doctor can't drift from a run.
        # (Both lane predicates read row attributes, so they run INSIDE the
        # session too.)
        llm_enabled = resolve_effective_llm_enabled(row, settings)
        base_url, _model = resolve_effective_llm_endpoint(row, settings)
        api_key = resolve_effective_llm_api_key(row, settings)
        byo_configured = byo_llm_configured(row, settings)
        bundled_active = llm_bundled_active(row, settings)
    # The bundle does work only inside an llm-enabled run (resolve_run_preferences
    # gates enhancement on prefs.llm_enabled; asset jobs gate on
    # resolve_effective_llm_enabled) — so with the master switch off, an active
    # bundle flag is inert and probing it would misreport a lane that cannot run.
    bundled = check_llm_bundled(
        active=llm_enabled and bundled_active,
        base_url=settings.llm_bundled_base_url,
        client=http_client,
    )
    if bundled is not None:
        results.append(bundled)
    llm = check_llm(
        enabled=llm_enabled,
        configured=byo_configured,
        base_url=base_url,
        api_key=api_key,
        client=http_client,
    )
    if llm is not None:
        results.append(llm)
    ytdlp_enabled = settings.ytdlp_enabled
    with contextlib.suppress(SQLAlchemyError), Session(engine) as session:
        row = get_app_settings(session)
        ytdlp_enabled = resolve_effective_ytdlp_enabled(row, settings)
    js_rt = check_ytdlp_js_runtime(ytdlp_enabled=ytdlp_enabled)
    if js_rt is not None:
        results.append(js_rt)
    snapshot, phase_error = _read_gpu_phase(settings, engine)
    now = datetime.now(UTC)
    gpu_check = check_gpu_phase(
        enabled=settings.gpu_phase_enabled,
        snapshot=snapshot,
        now=now,
        tick_seconds=settings.gpu_phase_tick_seconds,
        read_error=phase_error,
    )
    if gpu_check is not None:
        # Relabel only on a present, fresh row. A missing or stale row means the
        # phase task is not running, so nothing is stopped on purpose and a dead
        # service keeps its honest failure next to the GPU sharing warning.
        if snapshot is not None and is_fresh(
            snapshot, now=now, tick_seconds=settings.gpu_phase_tick_seconds
        ):
            results = apply_gpu_phase(results, snapshot.phase)
        results.append(gpu_check)
    return results


def exit_code(results: list[CheckResult]) -> int:
    """0 when every hard check passed; 1 when any hard dependency is down."""
    return 1 if any(r.hard and not r.ok for r in results) else 0


def check_state(result: CheckResult) -> Literal["ready", "failed", "unverified"]:
    """Collapse a result's ``(ok, hard)`` into one of three honest display states.

    Mirrors the CLI's ``ok``/``FAIL``/``warn`` tagging (``cli.py`` ``_doctor``) for the
    setup wizard (issue #61): ``ready`` (passed), ``failed`` (a hard dependency is
    down — the pipeline cannot run), or ``unverified`` (an advisory check that did not
    pass — reported honestly rather than as healthy, never a false all-good).
    An expected stop (GPU sharing) is advisory, so it reads ``unverified`` with
    its own detail; the Status page and doctor show it as off.
    """
    if result.ok:
        return "ready"
    return "failed" if result.hard else "unverified"
