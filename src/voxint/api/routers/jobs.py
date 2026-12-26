"""Compatibility redirects and shared presentation helpers for Runs URLs."""

from __future__ import annotations

import uuid
from collections.abc import Iterable
from dataclasses import dataclass
from enum import Enum
from typing import Final

from fastapi import APIRouter, Depends
from starlette.responses import RedirectResponse

from voxint.api.resource_status import ResourceStripView
from voxint.api.routers.deps import require_onboarded
from voxint.db.models import RunStatus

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


_SERVICE_CONSEQUENCES: Final[dict[str, tuple[str, str]]] = {
    "transcription": (
        "Transcription is paused.",
        "New recordings will queue but not process until the transcriber is back.",
    ),
    "diarization": (
        "Voice separation is paused.",
        "Runs still transcribe, but speakers will not be identified.",
    ),
    "speaker embedding": (
        "Speaker matching is paused.",
        "Runs still finish, but new voices will not be matched to known speakers.",
    ),
}


def _detect_degraded(
    services: Iterable[tuple[str, bool]],
    *,
    ai_cleanup: AiCleanupState | None,
    expected_stop_services: frozenset[str] = frozenset(),
) -> list[DegradedService]:
    """``expected_stop_services``: services GPU sharing stopped on purpose
    (#748); the GPU-sharing banner explains the wait instead."""
    degraded = []
    for name, up in services:
        if not up and name in _SERVICE_CONSEQUENCES and name not in expected_stop_services:
            headline, detail = _SERVICE_CONSEQUENCES[name]
            degraded.append(
                DegradedService(
                    name=name,
                    consequence=headline,
                    detail=detail,
                )
            )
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
