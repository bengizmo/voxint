"""Join a split line back into one line (issue #833).

A join never deletes a cut. It stamps the write-once tombstone
(``joined_at``/``joined_by``/``join_key``) on the line's active cuts, so
``segment_split_boundaries`` stays append-only and the pieces stop deriving.

The pieces' own speaker rulings are word-range rows in the append-only ledger.
A word-range ruling that no longer matches a piece stays the newest in its
scope and would apply again if a later split recreated that exact range (see
:func:`voxint.adjudication.resolver.newest_in_scope`). So the join appends an
``inherit`` in every word range of the line whose newest ruling is an
``assign``, in the same transaction. That covers the current pieces and any
range an earlier cut left behind. A ruling made after the join is newer than
its reset, so a later manual change always wins.

Optimistic concurrency follows the merge pattern: the caller sends the
:func:`split_revision` it saw. Any newer cut or speaker ruling on the line
changes the revision and the join is refused (:class:`SplitDriftError`). The
``join_key`` makes a retried join adopt the first one; the caller reports the
line's current state, which after a re-split is split again.

A line whose text was re-enhanced after its split renders whole (its words no
longer derive pieces) but keeps its active cut. It can still be joined: the
resets retire the held ranges without a word count.

Verification: joining keeps the line's verified mark when every piece followed
the line's speaker (the joined line then reads and sounds exactly as verified).
When a reset changed any word's speaker, the mark is cleared, so "verified"
never sits on a speaker it was not given for.
"""

from __future__ import annotations

import hashlib
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from voxint.adjudication.ledger import ConflictingReplayError, record_decision
from voxint.adjudication.resolver import word_range_states
from voxint.adjudication.review_state import set_verified
from voxint.adjudication.splits import ACTIVE_CUT
from voxint.db.models import (
    AdjudicationDecision,
    Decision,
    SegmentReviewState,
    SegmentSplitBoundary,
    TranscriptSegment,
)


class SplitDriftError(ValueError):
    """The line changed since the operator saw it (a newer cut or ruling), or it
    is no longer split."""


@dataclass(frozen=True)
class JoinResult:
    """What a join wrote: ``replay`` when the key adopted an earlier join, and
    the number of word-range resets it appended."""

    replay: bool
    resets: int


def split_revisions(
    session: Session,
    run_id: uuid.UUID,
    segment_id: uuid.UUID | None = None,
) -> dict[uuid.UUID, str]:
    """A short token per line with an active cut in the run (or just
    ``segment_id``), batch-loaded in three queries. Lines without an active cut
    are absent.

    It covers the line's active cut ids and every segment-scope ruling on it
    (count plus newest id, both append-only), so a new split, a join, or any
    speaker change on the line or its pieces yields a different token. It does
    NOT cover label-scope rulings: relabelling the whole voice changes what the
    pieces follow, but a join resets only the pieces' own rulings, which that
    relabel never touches, so a join after it is still correct (the plain
    verify path has the same scope).
    """
    cut_query = select(SegmentSplitBoundary.parent_segment_id, SegmentSplitBoundary.id).where(
        SegmentSplitBoundary.pipeline_run_id == run_id, ACTIVE_CUT
    )
    if segment_id is not None:
        cut_query = cut_query.where(SegmentSplitBoundary.parent_segment_id == segment_id)
    cuts: dict[uuid.UUID, list[str]] = {}
    for parent_id, cut_id in session.execute(cut_query):
        cuts.setdefault(parent_id, []).append(str(cut_id))
    if not cuts:
        return {}
    scoped = AdjudicationDecision.transcript_segment_id.in_(list(cuts))
    counts = dict(
        session.execute(
            select(AdjudicationDecision.transcript_segment_id, func.count())
            .where(AdjudicationDecision.pipeline_run_id == run_id, scoped)
            .group_by(AdjudicationDecision.transcript_segment_id)
        ).tuples().all()
    )
    newest = dict(
        session.execute(
            select(AdjudicationDecision.transcript_segment_id, AdjudicationDecision.id)
            .where(AdjudicationDecision.pipeline_run_id == run_id, scoped)
            .distinct(AdjudicationDecision.transcript_segment_id)
            .order_by(
                AdjudicationDecision.transcript_segment_id,
                AdjudicationDecision.created_at.desc(),
                AdjudicationDecision.id.desc(),
            )
        ).tuples().all()
    )
    out: dict[uuid.UUID, str] = {}
    for parent_id, cut_ids in cuts.items():
        material = "|".join(
            [*sorted(cut_ids), str(counts.get(parent_id, 0)), str(newest.get(parent_id))]
        )
        out[parent_id] = hashlib.sha256(material.encode()).hexdigest()[:32]
    return out


def split_revision(session: Session, segment: TranscriptSegment) -> str | None:
    """The line's split revision (see :func:`split_revisions`), or ``None`` when
    it has no active cut."""
    return split_revisions(session, segment.pipeline_run_id, segment.id).get(segment.id)


def join_split(
    session: Session,
    *,
    segment: TranscriptSegment,
    expected_revision: str,
    join_key: str,
    operator: str,
    user_id: uuid.UUID | None = None,
) -> JoinResult:
    """Join ``segment``'s pieces back into one line. The caller holds the run's
    claim lock (``verify_claim(..., for_update=True)``) and commits.

    Raises :class:`SplitDriftError` when the line is not split or its revision
    moved, and :class:`ConflictingReplayError` when ``join_key`` already joined
    a different line.
    """
    prior = session.execute(
        select(SegmentSplitBoundary.parent_segment_id).where(
            SegmentSplitBoundary.join_key == join_key
        )
    ).scalars().all()
    if prior:
        if set(prior) != {segment.id}:
            raise ConflictingReplayError(join_key)
        return JoinResult(replay=True, resets=0)
    current = split_revision(session, segment)
    if current is None:
        raise SplitDriftError("This line is not split any more. Reload to see it.")
    if current != expected_revision:
        raise SplitDriftError(
            "This line changed since you opened it. Reload, then join it again."
        )
    resets = 0
    for (seg_id, start, end), _override in sorted(
        word_range_states(session, segment.pipeline_run_id).items(),
        key=lambda item: (item[0][1], item[0][2]),
    ):
        if seg_id != segment.id:
            continue
        record_decision(
            session,
            pipeline_run_id=segment.pipeline_run_id,
            diarization_label=_label(segment),
            decision=Decision.INHERIT,
            operator=operator,
            idempotency_key=f"split-join:{join_key}:{start}-{end}",
            transcript_segment_id=segment.id,
            start_word_index=start,
            end_word_index=end,
            user_id=user_id,
            # The line's text may have been re-enhanced since the split, leaving
            # no derivable words; the reset still retires the held range.
            retires_existing_range=True,
        )
        resets += 1
    now = datetime.now(UTC)
    for cut in session.execute(
        select(SegmentSplitBoundary).where(
            SegmentSplitBoundary.parent_segment_id == segment.id, ACTIVE_CUT
        )
    ).scalars():
        cut.joined_at = now
        cut.joined_by = operator
        cut.join_key = join_key
    if resets:
        row = session.get(SegmentReviewState, segment.id)
        if row is not None and row.verified_at is not None:
            set_verified(session, segment=segment, verified=False)
    session.flush()
    return JoinResult(replay=False, resets=resets)


def _label(segment: TranscriptSegment) -> str:
    """The label a ranged ruling on ``segment`` carries. A word-range ruling can
    only exist on a labelled segment (the relabel route refuses an unlabelled
    one), so an unlabelled segment never reaches a reset; reaching one is an
    invariant breach, not an operator conflict."""
    if segment.diarization_label is None:
        raise RuntimeError(f"segment {segment.id} has a word-range ruling but no label")
    return segment.diarization_label
