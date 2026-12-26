"""What one LLM enhancement pass covered (#769).

``enhance_match`` is best-effort: when the language model stops answering, the
stage opens a circuit (or reaches its run budget), skips the rest and still
completes. A skipped segment keeps ``enhanced_text`` NULL, which also means
"the model changed nothing", so the column cannot tell a partial pass from a
full one. The stage therefore records an :class:`EnhancementOutcome` on its
attempt's ``StageRun.metrics`` under :data:`METRICS_KEY`, and the console reads
it back with :func:`enhancement_summary` to say so in plain words.

The record is written whenever the model engine ran, including a full success,
so "fully processed" stays distinguishable from "the model never ran" (no
record). Only the newest enhance_match attempt counts, and only once it has
completed: a running or failed retry hides an older attempt's record, whose
text that retry has already reset.
"""

import uuid
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Literal, cast

from sqlalchemy import select
from sqlalchemy.orm import Session

from voxint.db.models import STAGE_ORDER, PipelineRun, Stage, StageRun, StageStatus

METRICS_KEY = "enhancement"
SCHEMA_VERSION = 1

EnhancementStop = Literal["circuit", "budget"]
_STOPS: tuple[EnhancementStop, ...] = ("circuit", "budget")


@dataclass(frozen=True)
class EnhancementOutcome:
    """Batch and segment counts for one pass. Segments are counted by batch:
    a succeeded batch means the model's reply was accepted, not that it changed
    every segment in it."""

    batches_total: int
    batches_succeeded: int
    batches_failed: int
    segments_total: int
    segments_succeeded: int
    segments_failed: int
    stopped: EnhancementStop | None
    # Inclusive segment_index ranges the model did not process (failed or
    # skipped), kept for a later retry of just those segments.
    unprocessed: tuple[tuple[int, int], ...]

    @property
    def batches_skipped(self) -> int:
        return self.batches_total - self.batches_succeeded - self.batches_failed

    @property
    def segments_skipped(self) -> int:
        return self.segments_total - self.segments_succeeded - self.segments_failed

    @property
    def segments_unprocessed(self) -> int:
        return self.segments_failed + self.segments_skipped

    @property
    def complete(self) -> bool:
        return self.segments_succeeded == self.segments_total

    def as_metrics(self) -> dict[str, Any]:
        return {
            "version": SCHEMA_VERSION,
            "batches": {
                "total": self.batches_total,
                "succeeded": self.batches_succeeded,
                "failed": self.batches_failed,
            },
            "segments": {
                "total": self.segments_total,
                "succeeded": self.segments_succeeded,
                "failed": self.segments_failed,
            },
            "stopped": self.stopped,
            "unprocessed": [list(pair) for pair in self.unprocessed],
        }

    @classmethod
    def from_metrics(cls, data: object) -> "EnhancementOutcome | None":
        """Parse a stored record; anything malformed or from another schema
        version reads as no record, never as a partial pass."""
        if not isinstance(data, Mapping) or data.get("version") != SCHEMA_VERSION:
            return None
        batches, segments = data.get("batches"), data.get("segments")
        stopped, unprocessed = data.get("stopped"), data.get("unprocessed")
        if not isinstance(batches, Mapping) or not isinstance(segments, Mapping):
            return None
        counts = [
            source.get(name)
            for source in (batches, segments)
            for name in ("total", "succeeded", "failed")
        ]
        if not all(type(value) is int and value >= 0 for value in counts):
            return None
        if stopped is not None and stopped not in _STOPS:
            return None
        if not isinstance(unprocessed, list) or not all(
            isinstance(pair, list) and len(pair) == 2 and all(type(v) is int for v in pair)
            for pair in unprocessed
        ):
            return None
        b_total, b_ok, b_failed, s_total, s_ok, s_failed = cast(list[int], counts)
        if b_ok + b_failed > b_total or s_ok + s_failed > s_total:
            return None
        return cls(
            b_total, b_ok, b_failed, s_total, s_ok, s_failed,
            cast("EnhancementStop | None", stopped),
            tuple((pair[0], pair[1]) for pair in unprocessed),
        )


def index_ranges(indexes: Iterable[int]) -> tuple[tuple[int, int], ...]:
    """Collapse segment indexes into sorted inclusive runs."""
    ranges: list[tuple[int, int]] = []
    for index in sorted(set(indexes)):
        if ranges and index == ranges[-1][1] + 1:
            ranges[-1] = (ranges[-1][0], index)
        else:
            ranges.append((index, index))
    return tuple(ranges)


def enhancement_summary(session: Session, run_id: uuid.UUID) -> EnhancementOutcome | None:
    """The outcome of the enhance_match attempt that produced the run's
    current text, or None if that attempt has not completed, recorded nothing
    (model off), or recorded something unreadable.

    A restart starts a new processing cycle. One that starts at or before
    enhance_match resets the text, so an older cycle's record no longer
    describes it; one that starts later (Finalize) keeps the text, so the
    record from the cycle before still does."""
    run = session.get(PipelineRun, run_id)
    if run is None:
        return None
    rows = session.execute(
        select(
            StageRun.processing_cycle,
            StageRun.stage,
            StageRun.attempt,
            StageRun.status,
            StageRun.metrics,
        ).where(StageRun.pipeline_run_id == run_id)
    ).all()
    enhance_at = STAGE_ORDER.index(Stage.ENHANCE_MATCH)
    cycle = run.processing_cycle
    while cycle >= 1:
        in_cycle = [row for row in rows if row.processing_cycle == cycle]
        attempts = [row for row in in_cycle if row.stage == Stage.ENHANCE_MATCH.value]
        if attempts:
            # Attempts number from 1 again in each processing cycle.
            latest = max(attempts, key=lambda row: row.attempt)
            if latest.status != StageStatus.COMPLETED.value:
                return None
            metrics = latest.metrics
            if not isinstance(metrics, Mapping):
                return None
            return EnhancementOutcome.from_metrics(metrics.get(METRICS_KEY))
        stages = [row.stage for row in in_cycle]
        if not stages and cycle == run.processing_cycle and run.current_stage:
            # Restarted but not yet claimed: the restart point is current_stage.
            stages = [run.current_stage]
        known = [Stage(stage) for stage in stages if stage in _STAGE_VALUES]
        if not known or min(STAGE_ORDER.index(stage) for stage in known) <= enhance_at:
            return None
        cycle -= 1
    return None


_STAGE_VALUES = frozenset(stage.value for stage in Stage)
