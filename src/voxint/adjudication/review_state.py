"""The one writer for per-segment operator review state (issues #53/#58).

Mutable, latest-wins UPSERT keyed on ``transcript_segment_id`` — no nonce, no
append-only ledger (verified/corrected is operator workflow state, orthogonal to
speaker attribution; see the provenance design note). Callers hold the run claim
lock (``verify_claim(..., for_update=True)``), which serializes writes per run,
so a plain get-or-mutate is race-free without ``ON CONFLICT`` machinery.
"""

import uuid
from datetime import UTC, datetime

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from voxint.adjudication.piece_text import live_piece_states
from voxint.adjudication.splits import boundaries_for_run, derive_children
from voxint.adjudication.transcript import effective_text
from voxint.db.models import SegmentReviewState, TranscriptSegment


def _get_or_create(session: Session, segment: TranscriptSegment) -> SegmentReviewState:
    row = session.get(SegmentReviewState, segment.id)
    if row is None:
        row = SegmentReviewState(
            transcript_segment_id=segment.id,
            pipeline_run_id=segment.pipeline_run_id,
        )
        session.add(row)
    return row


def set_verified(
    session: Session, *, segment: TranscriptSegment, verified: bool
) -> SegmentReviewState:
    """Mark (or unmark) a segment verified. Idempotent."""
    row = _get_or_create(session, segment)
    row.verified_at = datetime.now(UTC) if verified else None
    session.flush()
    return row


def set_correction(
    session: Session, *, segment: TranscriptSegment, text: str | None
) -> SegmentReviewState | None:
    """Set or clear the operator correction for a segment.

    The submission is stored with its outer whitespace trimmed (#901): the
    editor box opens on the pipeline text, whose leading space Whisper emits,
    and that space is not part of what the operator wrote. Whitespace-only
    text, or text equal to what the pipeline already renders (``enhanced`` or
    ``raw``) once both are trimmed, means *no correction* (NULL): a revert,
    never a badge on unchanged text. A submission equal to the stored
    correction once both are trimmed changes nothing, even when that stored
    correction (saved before trimming) only differs from the pipeline text in
    outer whitespace.

    Only a genuine *change* to the effective correction clears the verified mark
    and rewrites ``corrected_at`` — replaying the same text (a retry, or a second
    tab saving identical text) is a true no-op, so it never silently unverifies a
    segment. When it does change, verification is cleared in the same transaction,
    so "verified" never sits on since-changed text.
    """
    submitted = (text or "").strip()
    row = session.get(SegmentReviewState, segment.id)
    current = row.corrected_text if row is not None else None
    if current is not None and submitted == current.strip():
        # The stored correction again, maybe saved untrimmed before #901, even
        # one equal to the pipeline text: no change, so verification stays.
        return row
    # A revert if empty/whitespace-only, or equal to the trimmed pipeline text.
    is_revert = not submitted or submitted == effective_text(segment, None).strip()
    desired = None if is_revert else submitted
    if desired == current:
        return row  # no change → leave verification (and corrected_at) untouched
    row = _get_or_create(session, segment)
    now = datetime.now(UTC)
    row.corrected_text = desired
    row.corrected_at = now if desired is not None else None
    row.verified_at = None  # the text changed → it must be re-verified
    session.flush()
    return row


def verified_progress(session: Session, run_id: uuid.UUID) -> tuple[int, int]:
    """``(verified, total)`` segment counts for a run — the "N of M" counter.

    One count per recorded line. A split line whose pieces derive counts as
    verified once every piece is (slice 3: its verified state lives on the
    piece rows); every other line counts by its own mark."""
    total = session.execute(
        select(func.count())
        .select_from(TranscriptSegment)
        .where(TranscriptSegment.pipeline_run_id == run_id)
    ).scalar_one()
    marked = set(
        session.execute(
            select(SegmentReviewState.transcript_segment_id).where(
                SegmentReviewState.pipeline_run_id == run_id,
                SegmentReviewState.verified_at.is_not(None),
            )
        ).scalars()
    )
    cuts = boundaries_for_run(session, run_id)
    if not cuts:
        return len(marked), total
    rows = live_piece_states(session, run_id)
    derivable: set[uuid.UUID] = set()
    pieces_verified = 0
    for seg in session.execute(
        select(TranscriptSegment).where(TranscriptSegment.id.in_(list(cuts)))
    ).scalars():
        pieces = derive_children(seg, cuts[seg.id])
        if pieces is None or len(pieces) < 2:
            continue
        derivable.add(seg.id)
        if all(
            (row := rows.get((seg.id, piece.word_start, piece.word_end))) is not None
            and row.verified_at is not None
            for piece in pieces
        ):
            pieces_verified += 1
    return len(marked - derivable) + pieces_verified, total
