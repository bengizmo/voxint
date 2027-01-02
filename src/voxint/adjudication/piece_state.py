"""The writers of a split line's per-piece review state (plan 2026-12-31-09-54,
slice 3): a piece's corrected text and its verified mark.

Each piece of a split line has at most one live
:class:`~voxint.db.models.SegmentPieceState` row. Every write takes the pair
the editor saw: the line's structural :func:`~voxint.adjudication.split_join.split_revision`
(cuts and speaker rulings) and the piece row's ``revision`` (0 when it has no
row). Both are checked under the run's claim lock, which the caller holds,
before any no-op detection, so a stale tab is refused even when its write would
change nothing. A refusal is :class:`PieceConflictError`; the route answers it
with the piece as it is now.

Text follows the line writer (:func:`voxint.adjudication.review_state.set_correction`):
trimmed; empty or equal to the piece's own words is no correction; the stored
text again is a no-op. A change clears the piece's verified mark. A clear or an
unverify keeps the row and raises its ``revision``, so a later write can't look
unchanged. Two tabs creating a piece's first row at once meet the live-range
unique index; the loser gets the same conflict as a stale revision.

The line's own verified mark (``segment_review_states.verified_at``) is not
used on a line whose pieces derive: a piece write clears it if one is left, and
:func:`set_line_pieces_verified` is what the line's own verify does there. A
line whose cuts no longer derive pieces keeps the line's mark and correction.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import UTC, datetime

from sqlalchemy import text as sql_text
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session

from voxint.adjudication.piece_text import (
    applied_rows,
    derived_pieces,
    live_rows,
    refresh_effective_text,
)
from voxint.adjudication.split_join import PIECES_STALE, pieces_token, split_revision
from voxint.adjudication.splits import DerivedChild
from voxint.db.models import (
    MAX_CORRECTED_TEXT_CHARS,
    SegmentPieceState,
    SegmentReviewState,
    TranscriptSegment,
)

PIECE_GONE = "This line's parts changed since you opened it. Reload to see them."
PIECE_STALE = "This part was changed in another tab. Reload to see it."
PIECE_TOO_LONG = f"A part's text can be at most {MAX_CORRECTED_TEXT_CHARS:,} characters."
PIECE_LINE_EDITED = (
    "This line has its own edited text from before it was split, which can't be "
    "shown while it is split. Join it back into one line, then change or clear "
    "that text there first."
)


class PieceConflictError(ValueError):
    """The piece's pair moved since the editor saw it, or the piece is gone."""


class PieceTextTooLongError(ValueError):
    """The submitted piece text is over the corrected-text limit."""


class PieceLineEditedError(ValueError):
    """New piece text on a split line that holds a line correction."""


@dataclass(frozen=True)
class PieceView:
    """One piece as the editor sees it: its range, shown text, review flags,
    and the pair a write must send back."""

    word_start: int
    word_end: int
    text: str
    corrected: bool
    verified: bool
    revision: int
    split_revision: str | None

    def to_json(self) -> dict[str, object]:
        return {
            "wordStart": self.word_start,
            "wordEnd": self.word_end,
            "text": self.text,
            "corrected": self.corrected,
            "verified": self.verified,
            "pieceRevision": self.revision,
            "splitRevision": self.split_revision,
        }


@dataclass(frozen=True)
class PieceWrite:
    """What a piece write did: the piece after it, and whether it changed."""

    piece: PieceView
    changed: bool


def _piece_at(pieces: list[DerivedChild] | None, word_start: int) -> DerivedChild | None:
    if pieces is None:
        return None
    return next((piece for piece in pieces if piece.word_start == word_start), None)


def _row_at(
    session: Session, segment: TranscriptSegment, piece: DerivedChild
) -> SegmentPieceState | None:
    return applied_rows([piece], live_rows(session, segment.id)).get(
        (piece.word_start, piece.word_end)
    )


def _view(
    session: Session, segment: TranscriptSegment, piece: DerivedChild,
    row: SegmentPieceState | None,
) -> PieceView:
    corrected = row is not None and row.corrected_text is not None
    return PieceView(
        word_start=piece.word_start,
        word_end=piece.word_end,
        text=row.corrected_text if row is not None and row.corrected_text is not None
        else piece.text,
        corrected=corrected,
        verified=row is not None and row.verified_at is not None,
        revision=row.revision if row is not None else 0,
        split_revision=split_revision(session, segment),
    )


def piece_view(
    session: Session, segment: TranscriptSegment, word_start: int
) -> PieceView | None:
    """The piece starting at ``word_start`` as it is now, or ``None`` when the
    line has no such derived piece."""
    piece = _piece_at(derived_pieces(session, segment), word_start)
    if piece is None:
        return None
    return _view(session, segment, piece, _row_at(session, segment, piece))


def _checked(
    session: Session,
    segment: TranscriptSegment,
    word_start: int,
    word_end: int,
    expected_split_revision: str,
    expected_revision: int,
    expected_pieces_token: str,
) -> tuple[DerivedChild, SegmentPieceState | None]:
    """The piece and its live row, after checking the editor's pair and the
    range it saw (``word_end``: a partial join since can make the piece at
    ``word_start`` a longer one), and the line's pieces token it saw."""
    piece = _piece_at(derived_pieces(session, segment), word_start)
    if (
        piece is None
        or piece.word_end != word_end
        or split_revision(session, segment) != expected_split_revision
    ):
        raise PieceConflictError(PIECE_GONE)
    # The line's token too: a tab that hasn't seen another tab's write to a
    # sibling must not write this piece and then adopt a token covering it.
    if pieces_token(session, segment) != expected_pieces_token:
        raise PieceConflictError(PIECES_STALE)
    row = _row_at(session, segment, piece)
    if (row.revision if row is not None else 0) != expected_revision:
        raise PieceConflictError(PIECE_STALE)
    return piece, row


def _create_row(
    session: Session, segment: TranscriptSegment, piece: DerivedChild
) -> SegmentPieceState:
    """Insert the piece's first live row. A row another transaction inserted
    first (the live-range unique index) is the same conflict as a stale
    revision, never a 500."""
    row_id = session.execute(
        pg_insert(SegmentPieceState)
        .values(
            id=uuid.uuid4(),
            transcript_segment_id=segment.id,
            pipeline_run_id=segment.pipeline_run_id,
            start_word_index=piece.word_start,
            end_word_index=piece.word_end,
            revision=1,
        )
        .on_conflict_do_nothing(
            index_elements=["transcript_segment_id", "start_word_index", "end_word_index"],
            index_where=sql_text("superseded_at IS NULL"),
        )
        .returning(SegmentPieceState.id)
    ).scalar_one_or_none()
    if row_id is None:
        raise PieceConflictError(PIECE_STALE)
    row = session.get(SegmentPieceState, row_id)
    assert row is not None  # just inserted
    return row


def _write_row(
    session: Session,
    segment: TranscriptSegment,
    piece: DerivedChild,
    row: SegmentPieceState | None,
) -> SegmentPieceState:
    """The row a write changes: the live one with its revision raised, or a
    new one at revision 1."""
    if row is None:
        return _create_row(session, segment, piece)
    row.revision += 1
    return row


def _clear_line_mark(session: Session, segment: TranscriptSegment) -> None:
    """A line whose pieces derive keeps no mark of its own."""
    review = session.get(SegmentReviewState, segment.id)
    if review is not None and review.verified_at is not None:
        review.verified_at = None


def save_piece_text(
    session: Session,
    *,
    segment: TranscriptSegment,
    word_start: int,
    word_end: int,
    text: str | None,
    expected_split_revision: str,
    expected_revision: int,
    expected_pieces_token: str,
) -> PieceWrite:
    """Set or clear the corrected text of the piece starting at ``word_start``.

    Raises :class:`PieceConflictError` when the pair is stale or the piece is
    gone, :class:`PieceTextTooLongError` over the limit, and
    :class:`PieceLineEditedError` for new text on a line that holds a line
    correction. A change clears
    the piece's verified mark and rebuilds the line's ``effective_text``."""
    piece, row = _checked(
        session, segment, word_start, word_end, expected_split_revision, expected_revision,
        expected_pieces_token,
    )
    submitted = (text or "").strip()
    if len(submitted) > MAX_CORRECTED_TEXT_CHARS:
        raise PieceTextTooLongError(PIECE_TOO_LONG)
    current = row.corrected_text if row is not None else None
    if current is not None and submitted == current.strip():
        return PieceWrite(_view(session, segment, piece, row), changed=False)
    desired = None if not submitted or submitted == piece.text else submitted
    if desired == current:
        return PieceWrite(_view(session, segment, piece, row), changed=False)
    if desired is not None:
        # A line correction can't be shown while the line is split, and a
        # join would have to choose between it and the parts' edits: no part
        # takes edited text beside it (clearing a part's edit stays allowed).
        review = session.get(SegmentReviewState, segment.id)
        if review is not None and review.corrected_text is not None:
            raise PieceLineEditedError(PIECE_LINE_EDITED)
    row = _write_row(session, segment, piece, row)
    row.corrected_text = desired
    row.corrected_at = datetime.now(UTC) if desired is not None else None
    row.verified_at = None
    _clear_line_mark(session, segment)
    session.flush()
    refresh_effective_text(session, segment.id)
    return PieceWrite(_view(session, segment, piece, row), changed=True)


def set_piece_verified(
    session: Session,
    *,
    segment: TranscriptSegment,
    word_start: int,
    word_end: int,
    verified: bool,
    expected_split_revision: str,
    expected_revision: int,
    expected_pieces_token: str,
) -> PieceWrite:
    """Verify or unverify the piece starting at ``word_start``. Raises
    :class:`PieceConflictError` on a stale pair. Setting the state it already
    has changes nothing."""
    piece, row = _checked(
        session, segment, word_start, word_end, expected_split_revision, expected_revision,
        expected_pieces_token,
    )
    if (row is not None and row.verified_at is not None) == verified:
        return PieceWrite(_view(session, segment, piece, row), changed=False)
    row = _write_row(session, segment, piece, row)
    row.verified_at = datetime.now(UTC) if verified else None
    _clear_line_mark(session, segment)
    session.flush()
    return PieceWrite(_view(session, segment, piece, row), changed=True)


def set_line_pieces_verified(
    session: Session,
    *,
    segment: TranscriptSegment,
    verified: bool,
    expected_pieces_token: str | None,
) -> bool:
    """The line's own verify on a line whose pieces derive: verify (or
    unverify) every piece at once. Returns ``False``, writing nothing, when the
    line's pieces don't derive (the caller then uses the line's own mark).
    A token sent for a line that has no token now (joined since) or another
    one is refused before that fallback too.

    ``expected_pieces_token`` is the line's
    :func:`~voxint.adjudication.split_join.pieces_tokens` token the editor saw.
    A missing or different one raises :class:`PieceConflictError` before any
    write: a piece another tab edited or verified since must never be marked
    from a page that didn't show it."""
    current = pieces_token(session, segment)
    # A token the editor sent must still match, whatever the line is now: a
    # tab that showed parts must not verify a line another tab joined since.
    if expected_pieces_token is not None and expected_pieces_token != current:
        raise PieceConflictError(PIECES_STALE)
    pieces = derived_pieces(session, segment)
    if pieces is None:
        return False
    if expected_pieces_token is None:
        raise PieceConflictError(PIECES_STALE)
    rows = applied_rows(pieces, live_rows(session, segment.id))
    now = datetime.now(UTC)
    for piece in pieces:
        row = rows.get((piece.word_start, piece.word_end))
        if (row is not None and row.verified_at is not None) == verified:
            continue
        row = _write_row(session, segment, piece, row)
        row.verified_at = now if verified else None
    _clear_line_mark(session, segment)
    session.flush()
    return True


def line_pieces_verified(session: Session, segment: TranscriptSegment) -> bool | None:
    """Whether every derived piece of the line is verified, or ``None`` when
    its pieces don't derive (the line's own mark stands)."""
    pieces = derived_pieces(session, segment)
    if pieces is None:
        return None
    rows = applied_rows(pieces, live_rows(session, segment.id))
    return all(
        (row := rows.get((piece.word_start, piece.word_end))) is not None
        and row.verified_at is not None
        for piece in pieces
    )
