"""Which lines carry operator work (plan 2026-12-31-09-54, slices 3 and 5).

A restart that keeps a run's segments may redo the automatic voice cuts only
on lines nobody worked on. A line that carries any operator work is frozen
whole: its cuts, joins and piece state stay as they are. This module is that
predicate. It counts, per line:

- a live piece row of any kind (slice 3): corrected, verified only, a
  backfilled verified mark, or one whose edit was cleared since;
- the line's own correction or verified mark;
- a join (a tombstoned cut) or a cut a person made;
- a speaker ruling on the line or on a piece (segment or word-range scope);
- an effective clean-up (word) mark;
- a live highlight covering it.

These are the predicates the restart's review-work count uses
(:func:`voxint.ingest.service.review_work_line_count`), plus the piece rows
and the cut provenance it doesn't need.
"""

from __future__ import annotations

import uuid

from sqlalchemy import select, union
from sqlalchemy.orm import Session

from voxint.adjudication.piece_text import LIVE_ROW
from voxint.adjudication.splits import ACTIVE_CUT, SYSTEM_CUT_OPERATOR
from voxint.adjudication.word_marks import effective_marks
from voxint.db.models import (
    AdjudicationDecision,
    SegmentPieceState,
    SegmentReviewState,
    SegmentSplitBoundary,
    TranscriptAnnotation,
    TranscriptSegment,
)


def lines_with_operator_work(session: Session, run_id: uuid.UUID) -> set[uuid.UUID]:
    """The ids of the run's segments that carry operator work (one UNION
    query plus the word-mark overlay)."""
    pieces = select(SegmentPieceState.transcript_segment_id.label("segment_id")).where(
        SegmentPieceState.pipeline_run_id == run_id, LIVE_ROW
    )
    review = select(SegmentReviewState.transcript_segment_id.label("segment_id")).where(
        SegmentReviewState.pipeline_run_id == run_id,
        SegmentReviewState.verified_at.is_not(None)
        | SegmentReviewState.corrected_text.is_not(None),
    )
    cuts = select(SegmentSplitBoundary.parent_segment_id.label("segment_id")).where(
        SegmentSplitBoundary.pipeline_run_id == run_id,
        SegmentSplitBoundary.joined_at.is_not(None)
        | (ACTIVE_CUT & (SegmentSplitBoundary.operator != SYSTEM_CUT_OPERATOR)),
    )
    rulings = select(AdjudicationDecision.transcript_segment_id.label("segment_id")).where(
        AdjudicationDecision.pipeline_run_id == run_id,
        AdjudicationDecision.transcript_segment_id.is_not(None),
    )
    highlighted = (
        select(TranscriptSegment.id.label("segment_id"))
        .join(
            TranscriptAnnotation,
            (TranscriptAnnotation.pipeline_run_id == TranscriptSegment.pipeline_run_id)
            & (TranscriptSegment.segment_index >= TranscriptAnnotation.start_segment_index)
            & (TranscriptSegment.segment_index <= TranscriptAnnotation.end_segment_index),
        )
        .where(
            TranscriptSegment.pipeline_run_id == run_id,
            TranscriptAnnotation.deleted_at.is_(None),
        )
    )
    ids: set[uuid.UUID] = set(
        session.execute(union(pieces, review, cuts, rulings, highlighted)).scalars()
    )
    ids.update(segment_id for segment_id, _start, _end in effective_marks(session, run_id))
    return ids


def line_has_operator_work(session: Session, segment: TranscriptSegment) -> bool:
    """Whether one line carries operator work (:func:`lines_with_operator_work`)."""
    return segment.id in lines_with_operator_work(session, segment.pipeline_run_id)
