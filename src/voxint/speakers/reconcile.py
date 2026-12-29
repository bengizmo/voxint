"""Post-batch reconcile: re-derive proposals for cold-start-affected runs.

When a batch of media files is processed, early runs see a small speaker
roster. Later runs benefit from auto-enrollment growing the roster.  A
reconcile pass re-evaluates earlier runs against the now-mature roster.
"""

from __future__ import annotations

import uuid
from collections import Counter
from dataclasses import dataclass

from sqlalchemy import distinct, func, select
from sqlalchemy.orm import Session

from voxint.db.models import (
    MatchCandidate,
    PipelineRun,
    RunStatus,
    Speaker,
    SpeakerAssignment,
    SpeakerEmbedding,
)
from voxint.speakers.matching import MatchingGates, counting_roster_samples
from voxint.speakers.reembed import refresh_run_matches
from voxint.speakers.roster import active_speaker_clause


@dataclass(frozen=True, slots=True)
class ReconcilePlan:
    current_roster_sizes: dict[str, int]
    affected_run_ids: tuple[uuid.UUID, ...]
    max_deficit: int


@dataclass(frozen=True, slots=True)
class RunReconcileResult:
    run_id: uuid.UUID
    added: int
    removed: int
    changed: int

    @property
    def unchanged(self) -> bool:
        return self.added == 0 and self.removed == 0 and self.changed == 0


def _counting_rosters(
    session: Session,
) -> tuple[dict[str, int], dict[str, Counter[uuid.UUID]]]:
    """Per embedding space: how many speakers have a counting sample, and, per
    run, how many of them are known only from that run's samples.

    The same samples :func:`~voxint.speakers.matching.evaluate_run` scores
    against, so a run's recorded ``roster_size`` and today's figure compare
    like with like.
    """
    spaces = session.scalars(
        select(distinct(SpeakerEmbedding.embedding_space))
        .join(Speaker, SpeakerEmbedding.speaker_id == Speaker.id)
        .where(active_speaker_clause())
    ).all()
    sizes: dict[str, int] = {}
    only_from: dict[str, Counter[uuid.UUID]] = {}
    for space in spaces:
        runs_by_speaker: dict[uuid.UUID, set[uuid.UUID | None]] = {}
        for sample in counting_roster_samples(session, space):
            runs_by_speaker.setdefault(sample.speaker_id, set()).add(sample.source_pipeline_run_id)
        if not runs_by_speaker:
            continue
        sizes[space] = len(runs_by_speaker)
        only_from[space] = Counter(
            run
            for runs in runs_by_speaker.values()
            if len(runs) == 1
            for run in runs
            if run is not None
        )
    return sizes, only_from


def cold_start_affected_runs(
    session: Session,
    *,
    run_id: uuid.UUID | None = None,
) -> ReconcilePlan:
    """Identify completed runs matched against a smaller roster than today.

    Only considers runs with non-NULL ``MatchCandidate.roster_size`` rows.
    Comparison is per embedding space: roster growth in space A does not
    flag runs matched in space B. Today's roster for a run leaves out the
    speakers known only from that run, as scoring it does; otherwise a run's
    own saved voices would flag it on every pass.

    When *run_id* is given it acts as a discovery filter: only that run is
    returned, and only if it qualifies.  Archived runs are included
    (consistent with auto-enroll-backfill).
    """
    sizes, only_from = _counting_rosters(session)
    if not sizes:
        return ReconcilePlan({}, (), 0)

    query = (
        select(
            MatchCandidate.pipeline_run_id,
            MatchCandidate.embedding_space,
            func.min(MatchCandidate.roster_size),
        )
        .join(PipelineRun, MatchCandidate.pipeline_run_id == PipelineRun.id)
        .where(
            PipelineRun.status == RunStatus.COMPLETED.value,
            MatchCandidate.roster_size.isnot(None),
            MatchCandidate.embedding_space.in_(list(sizes)),
        )
        .group_by(MatchCandidate.pipeline_run_id, MatchCandidate.embedding_space)
    )
    if run_id is not None:
        query = query.where(MatchCandidate.pipeline_run_id == run_id)

    affected: set[uuid.UUID] = set()
    max_deficit = 0
    for run, space, observed in session.execute(query).all():
        if space is None or observed is None:  # excluded by the WHERE clause
            continue
        today = sizes[space] - only_from[space][run]
        if observed < today:
            affected.add(run)
            max_deficit = max(max_deficit, today - observed)

    return ReconcilePlan(sizes, tuple(sorted(affected)), max_deficit)


def _snapshot_assignments(
    session: Session, run_id: uuid.UUID
) -> set[tuple[str, uuid.UUID | None, str, str | None, float | None, bool]]:
    """Semantic snapshot of current speaker assignments for a run.

    Returns a set of tuples (label, speaker_id, method, proposed_name,
    confidence, grounded) -- enough to detect meaningful changes while
    ignoring row IDs and timestamps.
    """
    rows = session.execute(
        select(SpeakerAssignment).where(
            SpeakerAssignment.pipeline_run_id == run_id,
        )
    ).scalars()
    return {
        (
            row.diarization_label,
            row.speaker_id,
            row.method,
            row.proposed_name,
            row.confidence,
            row.grounded,
        )
        for row in rows
    }


def reconcile_run(
    session: Session,
    run_id: uuid.UUID,
    gates: MatchingGates,
) -> RunReconcileResult:
    """Re-derive proposals for one run and report what changed."""
    before = _snapshot_assignments(session, run_id)
    refresh_run_matches(session, run_id, gates)
    session.flush()
    after = _snapshot_assignments(session, run_id)

    added = len(after - before)
    removed = len(before - after)
    changed_labels = {a[0] for a in (before - after)} & {a[0] for a in (after - before)}

    return RunReconcileResult(
        run_id=run_id,
        added=added - len(changed_labels),
        removed=removed - len(changed_labels),
        changed=len(changed_labels),
    )
