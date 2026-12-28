"""Compatibility redirects and shared presentation helpers for Runs URLs."""

from __future__ import annotations

import uuid
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Final

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session
from starlette.responses import RedirectResponse

from voxint.api.resource_status import (
    ResourceSnapshot,
    ResourceStripView,
    collect_resource_status_or_empty,
)
from voxint.api.routers.deps import require_onboarded
from voxint.config import Settings
from voxint.db.models import STAGE_ORDER, RunStatus, Stage

if TYPE_CHECKING:
    from voxint.gpu_phase.visibility import GpuSharingState

router = APIRouter(dependencies=[Depends(require_onboarded)])

_FILTER_TO_RUNS: Final[dict[str, str]] = {
    "active": "/runs?view=active",
    "needs_review": "/runs?view=needs_attention",
    "failed": "/runs?view=failed",
}


class AiCleanupState(Enum):
    """The operator-visible state of the optional AI clean-up (LLM) features.

    ``OFF`` is a choice, not a fault: the runs page shows a muted note, never a
    warning. ``NO_MODEL`` is on but with no usable endpoint (no bundled model and
    no deliberately configured BYO endpoint). ``BUDGET_TOO_LONG`` is on with a
    model, but the run budget no longer fits the enhance_match stage lease, so the
    worker's per-run guard (``apply_run_preferences``) skips clean-up on every
    run. Both are real problems worth a banner. ``READY`` shows nothing.
    Reachability of a configured endpoint is not probed on page load; the Status
    page owns that check.
    """

    OFF = "off"
    READY = "ready"
    NO_MODEL = "no_model"
    BUDGET_TOO_LONG = "budget_too_long"


def ai_cleanup_state(*, enabled: bool, has_model: bool, budget_ok: bool) -> AiCleanupState:
    """Classify the effective LLM enablement, endpoint and run-budget fit.

    ``budget_ok`` must come from :func:`voxint.config.llm_budget_fits_stage_lease`,
    the same predicate the worker's per-run guard uses, so the page and the
    pipeline never disagree about whether clean-up will run.
    """
    if not enabled:
        return AiCleanupState.OFF
    if not has_model:
        return AiCleanupState.NO_MODEL
    if not budget_ok:
        return AiCleanupState.BUDGET_TOO_LONG
    return AiCleanupState.READY


@dataclass(frozen=True)
class DegradedService:
    """One degraded pipeline component for the banner."""

    name: str
    consequence: str
    detail: str
    action_url: str = "/settings/status"
    action_label: str = "View system status"
    # Where an admin would look, for roles that can't open Settings themselves.
    admin_place: str = "the Status page in Settings"
    # The pipeline step a model-service outage stops runs at; None otherwise.
    stage: str | None = None


# Model services in pipeline order: the first one down names the banner. Each
# entry is (headline, service name in a sentence, the step a run stops at).
_SERVICE_CONSEQUENCES: Final[dict[str, tuple[str, str, Stage]]] = {
    "transcription": ("Transcription is paused.", "transcription", Stage.TRANSCRIBE),
    "diarization": ("Voice separation is paused.", "voice separation", Stage.DIARIZE_EMBED),
    "speaker embedding": (
        "Speaker matching is paused.",
        "speaker matching",
        Stage.DIARIZE_EMBED,
    ),
}

# What happens to a run that reaches the blocked step. The worker retries a
# transient failure (a refused connection, a 503 while a model loads) with
# backoff up to STAGE_MAX_ATTEMPTS, then leaves the run failed; nothing
# re-queues it later, so the copy says it stops rather than waits.
_STOP_AT: Final[dict[Stage, str]] = {
    Stage.TRANSCRIBE: "Runs retry for a few minutes, then stop before they are transcribed.",
    Stage.DIARIZE_EMBED: (
        "Runs are transcribed, then retry for a few minutes and stop before"
        " speakers are identified."
    ),
}


def _join_names(names: Sequence[str]) -> str:
    if len(names) == 1:
        return names[0]
    return ", ".join(names[:-1]) + " and " + names[-1]


def down_model_services(
    services: Iterable[tuple[str, bool]],
    *,
    expected_stop_services: frozenset[str] = frozenset(),
) -> tuple[str, ...]:
    """The model services that are not ready, in pipeline order.

    ``expected_stop_services``: services GPU sharing stopped on purpose
    (#748); the GPU-sharing banner explains that wait instead, and runs stay
    queued for it rather than failing.
    """
    down = {name for name, up in services if not up and name not in expected_stop_services}
    return tuple(name for name in _SERVICE_CONSEQUENCES if name in down)


def model_service_outage(
    down: Sequence[str], *, from_stage: Stage | None = None
) -> DegradedService | None:
    """One banner for every down model service (#893), or ``None``.

    ``from_stage`` limits it to services a run still needs: a run already past
    Transcribe is not held up by the transcriber. The first blocked step in
    pipeline order names the headline and the consequence.
    """
    order = list(STAGE_ORDER)
    floor = order.index(from_stage) if from_stage is not None else 0
    needed = [
        name
        for name in _SERVICE_CONSEQUENCES
        if name in down and order.index(_SERVICE_CONSEQUENCES[name][2]) >= floor
    ]
    if not needed:
        return None
    headline, _, stage = _SERVICE_CONSEQUENCES[needed[0]]
    names = [_SERVICE_CONSEQUENCES[name][1] for name in needed]
    one = len(names) == 1
    detail = (
        f"The {_join_names(names)} service{'' if one else 's'}"
        f" {'is' if one else 'are'} not ready. {_STOP_AT[stage]}"
        f" Try them again once {'it is' if one else 'they are'} back."
    )
    return DegradedService(
        name=needed[0], consequence=headline, detail=detail, stage=stage.value
    )


def expected_stop_services(
    snapshot: ResourceSnapshot, state: GpuSharingState | None
) -> frozenset[str]:
    """Services GPU sharing stopped on purpose (#748).

    Only while the stored phase is present and fresh (``stage_reason`` set) and
    the service did not answer at all; anything else keeps its "is down" reason.
    """
    if state is None or state.stage_reason is None:
        return frozenset()
    return frozenset(s.name for s in snapshot.services if not s.up and s.not_running)


def current_service_outage(
    session: Session, settings: Settings, *, from_stage: Stage | None = None
) -> DegradedService | None:
    """The model-service banner for pages outside Runs (Home, Media, editor).

    Reads the same cached resource snapshot and GPU-sharing state as the Runs
    page, so every page agrees about which services are down. An empty snapshot
    (telemetry failed) lists no services and so claims nothing.
    """
    from voxint.gpu_phase.visibility import read_state

    snapshot = collect_resource_status_or_empty(settings)
    services = [(s.name, s.up) for s in snapshot.services]
    if not down_model_services(services):
        return None  # the common case: no GPU-sharing read at all
    expected = expected_stop_services(snapshot, read_state(session, settings))
    down = down_model_services(services, expected_stop_services=expected)
    return model_service_outage(down, from_stage=from_stage)


def _detect_degraded(
    services: Iterable[tuple[str, bool]],
    *,
    ai_cleanup: AiCleanupState | None,
    expected_stop_services: frozenset[str] = frozenset(),
) -> list[DegradedService]:
    """The Runs page banners: at most one for the model services (#893), plus
    one for AI clean-up when it is on but cannot run."""
    degraded: list[DegradedService] = []
    outage = model_service_outage(
        down_model_services(services, expected_stop_services=expected_stop_services)
    )
    if outage is not None:
        degraded.append(outage)
    # AI clean-up switched off is the operator's choice: the page shows a muted
    # note for it, not a banner. Only "on, but nothing to run it on" warns.
    if ai_cleanup is AiCleanupState.NO_MODEL:
        degraded.append(
            DegradedService(
                name="enrichment",
                consequence="AI clean-up has no model to use.",
                detail=(
                    "It is turned on, but no AI model is set up, so runs finish without"
                    " clean-up, summaries or name suggestions."
                ),
                action_url="/settings/ai",
                action_label="Open AI settings",
                admin_place="Settings > AI",
            )
        )
    elif ai_cleanup is AiCleanupState.BUDGET_TOO_LONG:
        degraded.append(
            DegradedService(
                name="enrichment",
                consequence="AI clean-up is skipped on every run.",
                detail=(
                    "Its time budget no longer fits inside the time limit for the"
                    " Enhance & match step, so runs finish without transcript"
                    " clean-up. Lower LLM_RUN_BUDGET_SECONDS or raise"
                    " STAGE_LEASE_SECONDS in your .env, then restart Voxint."
                ),
                action_url="/settings/ai",
                action_label="Open AI settings",
                admin_place="Settings > AI",
            )
        )
    return degraded


def _pipeline_summary(
    status_counts: dict[str, int],
    resource_strip: ResourceStripView | None = None,
    *,
    queue_paused: bool = False,
    gpu_sharing_note: str | None = None,
) -> str:
    running = status_counts.get(RunStatus.RUNNING.value, 0)
    queued = status_counts.get(RunStatus.QUEUED.value, 0)
    parts: list[str] = []
    if queue_paused:
        parts.append("queue paused")
    if gpu_sharing_note:
        parts.append(gpu_sharing_note)
    if running:
        parts.append(f"{running} running")
    if queued:
        parts.append(f"{queued} queued")
    if (
        resource_strip
        and resource_strip.telemetry_present
        and any(g.state == "busy" for g in resource_strip.gpus)
    ):
        parts.append("GPU busy")
    if not parts:
        parts.append("idle")
    return " · ".join(parts)


@router.get("/jobs", name="jobs")
def jobs(filter: str | None = None) -> RedirectResponse:
    destination = _FILTER_TO_RUNS.get(filter or "", "/runs")
    return RedirectResponse(destination, status_code=303)


@router.get("/jobs/{run_id}", name="job_detail")
def job_detail(run_id: uuid.UUID) -> RedirectResponse:
    return RedirectResponse(f"/runs/{run_id}", status_code=303)
