"""Piece text of split lines: the live piece rows, composition, and the one
``effective_text`` writer (plan 2026-12-31-09-54, slice 3).

A split line's pieces each have their own review row
(:class:`~voxint.db.models.SegmentPieceState`). A live row applies only while
its word range equals a piece the line's active cuts derive right now
(:func:`applied_rows`); every writer that changes a cut either carries the
rows with it or refuses, so no live correction is ever left without its
piece.

Composition (:func:`compose`) is the one rule for putting pieces back into
one text, used by a join and by the search cache: a corrected piece gives its
own text, an uncorrected one its words with their recorded spacing, and a
space goes between two parts only where a corrected part meets another part
with no whitespace between them.

:func:`refresh_effective_text` rebuilds ``segment_review_states.effective_text``
for one line from the live rows. Every writer that changes a piece or a cut
calls it in its own transaction.

This module sits below the writers (``splits``, ``split_join``,
``piece_state``) and the read walk (``attribution``), so it imports only the
models and the split derivation.
"""

from __future__ import annotations

import uuid
from collections.abc import Iterable, Sequence
from datetime import datetime

from sqlalchemy import select
from sqlalchemy.orm import Session

from voxint.adjudication.splits import (
    DerivedChild,
    active_cut_indices,
    derive_children,
    splittable_words,
    validated_words,
)
from voxint.db.models import SegmentPieceState, SegmentReviewState, TranscriptSegment

# (segment id, start word, end word): a piece's key, the same shape as a
# word-range ruling's.
PieceKey = tuple[uuid.UUID, int, int]

LIVE_ROW = SegmentPieceState.superseded_at.is_(None)


def live_piece_states(session: Session, run_id: uuid.UUID) -> dict[PieceKey, SegmentPieceState]:
    """Every live piece row of a run, keyed by piece (one query)."""
    rows = session.execute(
        select(SegmentPieceState).where(SegmentPieceState.pipeline_run_id == run_id, LIVE_ROW)
    ).scalars()
    return {
        (row.transcript_segment_id, row.start_word_index, row.end_word_index): row
        for row in rows
    }


def live_rows(session: Session, segment_id: uuid.UUID) -> list[SegmentPieceState]:
    """A line's live piece rows, in word order."""
    return list(
        session.execute(
            select(SegmentPieceState)
            .where(SegmentPieceState.transcript_segment_id == segment_id, LIVE_ROW)
            .order_by(SegmentPieceState.start_word_index, SegmentPieceState.end_word_index)
        ).scalars()
    )


def derived_pieces(session: Session, segment: TranscriptSegment) -> list[DerivedChild] | None:
    """The pieces a line's active cuts derive now, or ``None`` when it shows
    whole (no active cut, or cuts its words no longer derive)."""
    cuts = sorted(active_cut_indices(session, segment.id))
    if not cuts:
        return None
    children = derive_children(segment, cuts)
    if children is None or len(children) < 2:
        return None
    return children


def applied_rows(
    pieces: Sequence[DerivedChild], rows: Iterable[SegmentPieceState]
) -> dict[tuple[int, int], SegmentPieceState]:
    """The live rows that apply to ``pieces``, keyed by ``(start, end)``: a
    row applies only while its range equals a derived piece."""
    ranges = {(piece.word_start, piece.word_end) for piece in pieces}
    return {
        (row.start_word_index, row.end_word_index): row
        for row in rows
        if (row.start_word_index, row.end_word_index) in ranges
    }


def piece_words_text(segment: TranscriptSegment, start: int, end: int) -> str:
    """The recorded words of ``[start, end)`` joined with their own spacing
    (not trimmed). Empty for a line whose words don't split."""
    words = splittable_words(segment)
    if words is None:
        return ""
    return "".join(word.text for word in words[start:end])


def compose(parts: Sequence[tuple[str, bool]]) -> str:
    """Put pieces back into one text: ``parts`` are ``(text, corrected)`` in
    order. A corrected part is its trimmed text; an uncorrected one keeps its
    words' recorded spacing. A space is added only where a corrected part meets
    another with no whitespace between them, so two uncorrected pieces join
    exactly as recorded. The result is trimmed."""
    out = ""
    previous_corrected = False
    for raw, corrected in parts:
        text = raw.strip() if corrected else raw
        if not text:
            continue
        if (
            out
            and (corrected or previous_corrected)
            and not out[-1].isspace()
            and not text[0].isspace()
        ):
            out += " "
        out += text
        previous_corrected = corrected
    return out.strip()


def composed_text(
    segment: TranscriptSegment,
    pieces: Sequence[DerivedChild],
    rows: dict[tuple[int, int], SegmentPieceState],
) -> str | None:
    """The text of ``pieces`` with ``rows``' corrections applied, or ``None``
    when none of them is corrected (the pieces' own words stand)."""
    parts: list[tuple[str, bool]] = []
    corrected = False
    for piece in pieces:
        row = rows.get((piece.word_start, piece.word_end))
        if row is not None and row.corrected_text is not None:
            parts.append((row.corrected_text, True))
            corrected = True
        else:
            parts.append((piece_words_text(segment, piece.word_start, piece.word_end), False))
    return compose(parts) if corrected else None


def compose_from_words(
    segment: TranscriptSegment, rows: Iterable[SegmentPieceState]
) -> str | None:
    """The line's text with ``rows``' corrections applied, for a line whose
    pieces no longer derive (its clean-up text changed since the split): each
    corrected row gives its text, and every word range no corrected row covers
    gives its stored words. ``None`` when the line has no usable stored words,
    or the corrected rows overlap, so nothing can be put together safely. The
    recovery path of Join all for such a line."""
    words = validated_words(segment, min_words=1)
    if words is None:
        return None
    corrected = sorted(
        (row for row in rows if row.corrected_text is not None),
        key=lambda row: row.start_word_index,
    )
    parts: list[tuple[str, bool]] = []
    position = 0
    for row in corrected:
        if row.start_word_index < position or row.end_word_index > len(words):
            return None
        if row.start_word_index > position:
            parts.append(("".join(w.text for w in words[position:row.start_word_index]), False))
        assert row.corrected_text is not None
        parts.append((row.corrected_text, True))
        position = row.end_word_index
    if position < len(words):
        parts.append(("".join(w.text for w in words[position:]), False))
    return compose(parts)


def compute_effective_text(session: Session, segment: TranscriptSegment) -> str | None:
    """What ``effective_text`` should hold for ``segment`` now."""
    pieces = derived_pieces(session, segment)
    if pieces is None:
        return None
    return composed_text(segment, pieces, applied_rows(pieces, live_rows(session, segment.id)))


def refresh_effective_text(session: Session, segment_id: uuid.UUID) -> str | None:
    """Rebuild ``segment_review_states.effective_text`` for one line from its
    live piece rows and active cuts. The one writer of that column: every
    writer that changes a piece or a cut calls it in its own transaction.
    Returns the new value."""
    segment = session.get(TranscriptSegment, segment_id)
    if segment is None:
        return None
    value = compute_effective_text(session, segment)
    review = session.get(SegmentReviewState, segment_id)
    if review is None:
        if value is None:
            return None
        review = SegmentReviewState(
            transcript_segment_id=segment.id, pipeline_run_id=segment.pipeline_run_id
        )
        session.add(review)
    if review.effective_text != value:
        review.effective_text = value
    session.flush()
    return value


def segments_with_piece_edits(session: Session, run_id: uuid.UUID) -> set[uuid.UUID]:
    """The run's segments with a live piece row holding edited text. New
    clean-up text would stop their pieces deriving and hide the edits, so
    the clean-up reset and the enhance stage leave these lines as they are
    (the slice 5 freeze, brought forward for this path)."""
    return set(
        session.execute(
            select(SegmentPieceState.transcript_segment_id).where(
                SegmentPieceState.pipeline_run_id == run_id,
                LIVE_ROW,
                SegmentPieceState.corrected_text.is_not(None),
            )
        ).scalars()
    )


def refresh_run_effective_text(session: Session, run_id: uuid.UUID) -> None:
    """:func:`refresh_effective_text` for every line of the run it can
    concern: each line with a cut, a live piece row, or a cached value (one
    query). Called by the writers that change whether lines derive pieces
    (the clean-up reset and the enhance stage)."""
    from sqlalchemy import union

    from voxint.db.models import SegmentSplitBoundary

    ids = session.execute(
        union(
            select(SegmentSplitBoundary.parent_segment_id).where(
                SegmentSplitBoundary.pipeline_run_id == run_id
            ),
            select(SegmentPieceState.transcript_segment_id).where(
                SegmentPieceState.pipeline_run_id == run_id, LIVE_ROW
            ),
            select(SegmentReviewState.transcript_segment_id).where(
                SegmentReviewState.pipeline_run_id == run_id,
                SegmentReviewState.effective_text.is_not(None),
            ),
        )
    ).scalars()
    for segment_id in sorted(ids):
        refresh_effective_text(session, segment_id)


def retire(rows: Iterable[SegmentPieceState], *, key: str, now: datetime) -> int:
    """Stamp ``rows`` retired by the cut write ``key``. Returns how many."""
    count = 0
    for row in rows:
        row.superseded_at = now
        row.superseded_by = key
        count += 1
    return count
