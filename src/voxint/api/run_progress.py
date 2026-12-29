"""Plain-words progress for a run that has not finished (UX audit P2).

The editor page shows this in place of the transcript while the selected (or
latest) run is still working: one step per pipeline stage, in ``STAGE_ORDER``,
each marked done / current / waiting, with the elapsed time of the current
stage and of the whole run. Everything is derived from the run row and its
``stage_runs`` ledger for the run's current processing cycle; nothing is
estimated or guessed.
"""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Final, Literal

from sqlalchemy import select
from sqlalchemy.orm import Session

from voxint.api.presentation import humanize_error
from voxint.db.models import STAGE_ORDER, PipelineRun, RunStatus, Stage, StageRun, StageStatus

# Lay labels for the stepper. Keyed by every Stage so a new stage fails the
# completeness unit test instead of rendering a raw identifier.
STAGE_STEP_LABELS: Final[dict[Stage, str]] = {
    Stage.ACQUIRE: "Getting the recording",
    Stage.PREPARE: "Preparing audio",
    Stage.TRANSCRIBE: "Transcribing",
    Stage.DIARIZE_EMBED: "Separating voices",
    Stage.ENHANCE_MATCH: "Identifying voices",
    Stage.FINALIZE: "Finishing",
}

# Statuses the stepper treats as still going (polled every LIVE_POLL_SECONDS).
# COMPLETED reloads into the editor. FAILED is polled slowly while it can still
# be retried (a worker retry or an operator requeue moves it back to QUEUED, and
# the status-change refresh then returns the page to the live stepper).
# CANCELLED, and anything archived, is settled and not polled.
LIVE_STATUSES: Final[frozenset[str]] = frozenset(
    {
        RunStatus.QUEUED.value,
        RunStatus.RUNNING.value,
        RunStatus.PAUSED.value,
        RunStatus.AWAITING_ADJUDICATION.value,
    }
)

LIVE_POLL_SECONDS: Final[int] = 3
FAILED_POLL_SECONDS: Final[int] = 15

# After this long in the queue the card adds a neutral pointer to the status
# page. It is not a diagnosis: a busy queue can legitimately wait this long.
LONG_WAIT_SECONDS: Final[float] = 300.0

# A warm run finishes in seconds; only one that has taken this long gets the
# "models may still be loading" note (#901 item 9), so a quick run never shows
# a warning that does not apply to it.
SLOW_START_SECONDS: Final[float] = 20.0

StepState = Literal["done", "current", "waiting", "failed", "stopped"]
Phase = Literal[
    "waiting_to_start",  # queued, no stage begun yet
    "waiting_for_worker",  # queued mid-run (lane handoff or requeue)
    "running",
    "paused",
    "needs_review",
    "completed",
    "failed",
    "cancelled",
]


@dataclass(frozen=True)
class LedgerRow:
    """The parts of one ``stage_runs`` row the stepper reads."""

    stage: str
    status: str
    attempt: int
    processing_cycle: int
    started_at: datetime
    finished_at: datetime | None


@dataclass(frozen=True)
class ProgressStep:
    stage: str
    label: str
    state: StepState
    # Done steps: how long the stage took (None when its result was carried over
    # from an earlier cycle). Current step: how long it has been running.
    seconds: float | None


@dataclass(frozen=True)
class RunProgress:
    run_id: uuid.UUID
    status: str
    phase: Phase
    steps: tuple[ProgressStep, ...]
    current_label: str | None
    stage_seconds: float | None
    total_seconds: float | None
    error: str | None
    archived: bool = False
    # How long the run has sat in the queue (waiting phases only).
    queued_seconds: float | None = None

    @property
    def live(self) -> bool:
        return self.status in LIVE_STATUSES

    @property
    def poll_seconds(self) -> int | None:
        """The card's poll interval; None means the render is settled."""
        if self.archived:
            return None
        if self.live:
            return LIVE_POLL_SECONDS
        if self.phase == "failed":
            return FAILED_POLL_SECONDS
        return None

    @property
    def slow(self) -> bool:
        """The run (or its wait in the queue) has taken long enough that a cold
        start could be part of why. Any model stage can load cold, so this does
        not look at stages; the note's wording is conditional instead."""
        taken = max(self.total_seconds or 0.0, self.queued_seconds or 0.0)
        return taken >= SLOW_START_SECONDS

    @property
    def waiting_long(self) -> bool:
        return self.queued_seconds is not None and self.queued_seconds >= LONG_WAIT_SECONDS


def format_elapsed(seconds: float | None) -> str:
    """Elapsed time in plain units: ``8 s``, ``2 min 05 s``, ``1 h 02 min``.

    A negative value (DB and API clocks disagree) reads as ``0 s``; only an
    unknown time (None) is empty, and templates guard that case.
    """
    if seconds is None:
        return ""
    total = max(0, int(seconds))
    if total < 60:
        return f"{total} s"
    minutes, secs = divmod(total, 60)
    if minutes < 60:
        return f"{minutes} min {secs:02d} s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours} h {minutes:02d} min"


_PHASE_BY_STATUS: Final[dict[str, Phase]] = {
    RunStatus.RUNNING.value: "running",
    RunStatus.PAUSED.value: "paused",
    RunStatus.AWAITING_ADJUDICATION.value: "needs_review",
    RunStatus.COMPLETED.value: "completed",
    RunStatus.FAILED.value: "failed",
    RunStatus.CANCELLED.value: "cancelled",
}


def _latest(rows: Sequence[LedgerRow], stage: str) -> LedgerRow | None:
    matching = [r for r in rows if r.stage == stage]
    return max(matching, key=lambda r: r.attempt) if matching else None


def _phase(status: str, current_stage: str | None) -> Phase:
    if status == RunStatus.QUEUED.value:
        return "waiting_to_start" if current_stage is None else "waiting_for_worker"
    return _PHASE_BY_STATUS[status]


def _seconds(later: datetime, earlier: datetime) -> float:
    """Elapsed seconds, clamped at 0 so clock skew never renders negative."""
    return max(0.0, (later - earlier).total_seconds())


def build_run_progress(
    *,
    run_id: uuid.UUID,
    status: str,
    current_stage: str | None,
    processing_cycle: int,
    created_at: datetime,
    ledger: Sequence[LedgerRow],
    error: str | None,
    now: datetime,
    updated_at: datetime | None = None,
    archived: bool = False,
) -> RunProgress:
    """Project a run and its ledger onto the stepper. Pure; no DB access.

    ``updated_at`` is the run row's last write; for a queued run that is when it
    entered the queue (submit, hand-off, requeue or restart all write the row).
    """
    rows = [r for r in ledger if r.processing_cycle == processing_cycle]
    phase = _phase(status, current_stage)
    order = [s.value for s in STAGE_ORDER]
    current_idx = order.index(current_stage) if current_stage in order else None

    steps: list[ProgressStep] = []
    stage_seconds: float | None = None
    for idx, stage in enumerate(STAGE_ORDER):
        latest = _latest(rows, stage.value)
        state: StepState
        seconds: float | None = None
        if phase == "completed" or (current_idx is not None and idx < current_idx):
            state = "done"
            if (
                latest is not None
                and latest.status == StageStatus.COMPLETED.value
                and latest.finished_at is not None
            ):
                seconds = _seconds(latest.finished_at, latest.started_at)
        elif current_idx is not None and idx == current_idx:
            if phase == "failed":
                state = "failed"
            elif phase == "cancelled":
                state = "stopped"
            else:
                state = "current"
                if latest is not None and latest.status == StageStatus.RUNNING.value:
                    seconds = _seconds(now, latest.started_at)
                    stage_seconds = seconds
        else:
            state = "waiting"
        steps.append(
            ProgressStep(
                stage=stage.value,
                label=STAGE_STEP_LABELS[stage],
                state=state,
                seconds=seconds,
            )
        )

    # Whole-run time: from submission on the first cycle (so it includes the
    # queue wait); a restarted run's created_at belongs to its first cycle, so
    # count from the first stage start of this cycle instead, or not at all.
    started: datetime | None
    if processing_cycle <= 1:
        started = created_at
    else:
        started = min((r.started_at for r in rows), default=None)
    total_seconds = _seconds(now, started) if started is not None else None
    queued_seconds = (
        _seconds(now, updated_at)
        if updated_at is not None and phase in ("waiting_to_start", "waiting_for_worker")
        else None
    )

    current_label = (
        STAGE_STEP_LABELS[STAGE_ORDER[current_idx]] if current_idx is not None else None
    )
    return RunProgress(
        run_id=run_id,
        status=status,
        phase=phase,
        steps=tuple(steps),
        current_label=current_label,
        stage_seconds=stage_seconds,
        total_seconds=total_seconds,
        error=humanize_error(error) if phase == "failed" else None,
        archived=archived,
        queued_seconds=queued_seconds,
    )


def load_run_progress(session: Session, run: PipelineRun, *, now: datetime) -> RunProgress:
    """Read the run's ledger and build its progress view."""
    ledger = [
        LedgerRow(
            stage=s.stage,
            status=s.status,
            attempt=s.attempt,
            processing_cycle=s.processing_cycle,
            started_at=s.started_at,
            finished_at=s.finished_at,
        )
        for s in session.execute(
            select(StageRun).where(
                StageRun.pipeline_run_id == run.id,
                StageRun.processing_cycle == run.processing_cycle,
            )
        ).scalars()
    ]
    return build_run_progress(
        run_id=run.id,
        status=run.status,
        current_stage=run.current_stage,
        processing_cycle=run.processing_cycle,
        created_at=run.created_at,
        ledger=ledger,
        error=run.error,
        now=now,
        updated_at=run.updated_at,
        archived=run.archived_at is not None,
    )
