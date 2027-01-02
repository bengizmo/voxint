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

A line cut more than once can also be joined at one boundary
(:func:`join_boundary`): only that cut is tombstoned, and only the ranged
rulings that overlap the merged piece are reset, so the other pieces keep their
cuts and speakers. Joining every piece (:func:`join_split`) keeps the
whole-line semantics above.

A line whose text was re-enhanced after its split renders whole (its words no
longer derive pieces) but keeps its active cut. It can still be joined: the
resets retire the held ranges without a word count.

Verification (slice 3, Ben's 2026-12-31 decision): a join always clears the
verified state of what it changes. The joined pieces' rows are retired, so the
merged piece starts unverified, and the line's own mark (kept only by a line
whose pieces don't derive) is cleared.

Piece text (slice 3): a join carries the joined pieces' corrections with it.
When any joined piece is corrected, the merged text is composed
(:func:`voxint.adjudication.piece_text.compose`: corrected pieces' own text,
the others' recorded words) and checked against the 20,000-character limit
before anything is written; an over-long join is refused
(:class:`JoinTooLongError`). A join that removes the line's last cut writes the
composed text as the line's own correction and retires every piece row; a
partial join writes one composed row for the merged piece. The joined rows are
retired with the join key (``superseded_by``) and never apply again. A join
with no corrected input writes no text.

Undoing a join (issue #880) works within the ordinary undo window, counted from
the join's ``joined_at``. The tombstone is write-once, so the undo writes a NEW
cut at each joined word (keyed ``unjoin:<join_key>:<word>``, which is also its
replay key) with the ``operator`` the joined cut had, so a system cut stays a
system cut (:data:`voxint.adjudication.splits.SYSTEM_CUT_OPERATOR`), and for
every reset the join appended it appends the undo of that
reset: an ``assign`` back to the speaker the range had (key
``undo:<reset id>``, the key :func:`voxint.adjudication.undo.undo_segment_decision`
would use, so a reset is undone at most once). Newest-wins then shows exactly
the pieces and speakers the line had before the join. The caller sends the
:func:`join_revision` the join returned; any speaker ruling on the line since
changes it and the undo is refused, as are a new cut, an edit to the line's
text, and a clean-up mark across a joined word. The undo payload carries
whether the line was verified before the join (bound into the revision, so a
wrong value is refused), and the undo sets the mark back to that.

The undo recomputes what the join composed from the piece rows it retired and
the restored cuts, and refuses when the joined text (the composed piece row,
or the line's correction after a last-cut join) no longer equals it. It
retires the composed row (and any row written on the merged piece since)
before restoring the pieces, which come back with their own text, timestamps
and verified marks. A verify on the joined line doesn't block the undo; the
undo drops that mark.
"""

from __future__ import annotations

import hashlib
import json
import re
import uuid
from dataclasses import dataclass
from datetime import datetime

from sqlalchemy import and_, func, or_, select
from sqlalchemy.orm import Session

from voxint.adjudication.attribution import walk_attributions, winning_attribution
from voxint.adjudication.ledger import (
    UNDO_KEY_PREFIX,
    ConflictingReplayError,
    WordRangeError,
    record_decision,
)
from voxint.adjudication.piece_text import (
    applied_rows,
    compose_from_words,
    composed_text,
    live_rows,
    refresh_effective_text,
    retire,
)
from voxint.adjudication.resolver import word_range_states
from voxint.adjudication.review_state import set_verified
from voxint.adjudication.splits import (
    ACTIVE_CUT,
    VOICE_CUT_KEY_PREFIX,
    DerivedChild,
    UnsplittableError,
    active_cut_indices,
    derive_children,
    record_split,
    word_count,
)
from voxint.adjudication.transcript import TranscriptText, transcript_lines
from voxint.adjudication.undo import (
    UndoArchivedSpeakerError,
    UndoDriftError,
    UndoError,
    _check_grace,
    undo_key,
)
from voxint.adjudication.word_marks import effective_marks
from voxint.db.models import (
    MAX_CORRECTED_TEXT_CHARS,
    AdjudicationDecision,
    Decision,
    SegmentPieceState,
    SegmentReviewState,
    SegmentSplitBoundary,
    Speaker,
    TranscriptSegment,
)
from voxint.speakers.roster import canonicalize, is_active, merge_map


class SplitDriftError(ValueError):
    """The line changed since the operator saw it (a newer cut or ruling), or it
    is no longer split."""


class JoinTooLongError(ValueError):
    """The joined pieces' edited text would be over the corrected-text limit."""


JOIN_TOO_LONG = (
    "The edited text of these parts is too long to join into one line. "
    "Shorten one of them first."
)
# A corrected piece whose line no longer derives its pieces (re-worded since
# the split): its text can't be put together with the other pieces' words.
JOIN_UNDERIVABLE_EDITED = (
    "This line's words changed since it was split, so its edited parts can only "
    "be joined all together. Join the whole line back into one line instead."
)


JOIN_RECOVERY_REFUSED = (
    "This line's words changed since it was split, and its edited parts can't be "
    "put back together with them safely, so it was not joined. Nothing was changed."
)


JOIN_PARTS_MISMATCH = (
    "This line's edited parts no longer match its parts, so it was not joined. "
    "Nothing was changed."
)


def retired_by_join(join_key: str) -> str:
    """The ``superseded_by`` a join stamps on the piece rows it retires: its
    key, prefixed by kind, so a split's key (``split:``) can never equal it."""
    return f"join:{join_key}"


def retired_by_recovery(join_key: str) -> str:
    """The ``superseded_by`` of the rows a recovering Join all retires: its
    own prefix, so a replay of that join can tell from stored state that it
    recovered (and can't be undone). It never reads as a join's key: the
    character after ``join`` differs."""
    return f"join-recovered:{join_key}"


def _was_recovered(session: Session, segment: TranscriptSegment, join_key: str) -> bool:
    return session.execute(
        select(SegmentPieceState.id).where(
            SegmentPieceState.transcript_segment_id == segment.id,
            SegmentPieceState.superseded_by == retired_by_recovery(join_key),
        ).limit(1)
    ).first() is not None

# A split line that also holds a line correction (from before piece text):
# the composed text would replace it.
JOIN_LINE_EDITED = (
    "This line has its own edited text from before it was split, which can't be "
    "shown while it is split, so its edited parts can't be joined into it. Clear "
    "the edits on its parts first, then join it."
)


@dataclass(frozen=True)
class JoinResult:
    """What a join wrote: ``replay`` when the key adopted an earlier join, the
    number of word-range resets it appended, and whether the line was verified
    before the join (its undo puts the mark back exactly as it was)."""

    replay: bool
    resets: int
    was_verified: bool = False
    # The database time the cuts were joined (their ``joined_at``): the undo
    # window runs from it, on the same clock. ``None`` on a replay.
    joined_at: datetime | None = None
    # Whose words the join moved to another speaker, from attribution before
    # and after (``None`` when no word changed speaker, or on a replay).
    speaker_change: SpeakerChange | None = None
    # The text the join wrote as the line's own correction (a last-cut join
    # of corrected pieces), else ``None``.
    composed_line_text: str | None = None
    # Join all of a line whose pieces no longer derive, which put its edited
    # parts back together with the stored words: it can't be undone.
    recovered: bool = False


@dataclass(frozen=True)
class SpeakerChange:
    """What a join did to the speakers of the joined words, as the editor
    names them: the speaker the merged words now read as, the speakers of the
    pieces whose words moved to it (each once, in line order), and how many
    such pieces there were."""

    kept: str | None
    moved: tuple[str, ...]
    pieces: int

    def to_json(self) -> dict[str, object]:
        return {"kept": self.kept, "moved": list(self.moved), "pieces": self.pieces}


@dataclass(frozen=True)
class _PieceVoice:
    """One shown piece of a line (or the whole line) and who it is credited to:
    ``who`` is the identity (canonical speaker id, else the effective label),
    ``name`` the speaker as the editor shows it. ``word_start``/``word_end``
    are ``None`` for a line with no derivable words."""

    word_start: int | None
    word_end: int | None
    who: tuple[str, str | None]
    name: str


@dataclass(frozen=True)
class UnjoinResult:
    """What a join's undo wrote: ``replay`` when its keys adopted an earlier
    undo, and the number of piece speakers it restored."""

    replay: bool
    restored: int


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


PIECES_STALE = (
    "Parts of this line changed in another tab since you opened it. Reload to see "
    "them, then try again."
)


def pieces_tokens(
    session: Session,
    run_id: uuid.UUID,
    segment_id: uuid.UUID | None = None,
) -> dict[uuid.UUID, str]:
    """A short token per line with an active cut in the run (or just
    ``segment_id``): its :func:`split_revisions` token plus the range and
    revision of every live piece row. A write that acts on all of a line's
    pieces at once (the line's verify, a join) takes the token the editor saw,
    so a piece another tab edited or verified since is a refusal, never a
    silent overwrite. Lines without an active cut are absent."""
    revisions = split_revisions(session, run_id, segment_id)
    if not revisions:
        return {}
    query = select(
        SegmentPieceState.transcript_segment_id,
        SegmentPieceState.start_word_index,
        SegmentPieceState.end_word_index,
        SegmentPieceState.revision,
    ).where(
        SegmentPieceState.pipeline_run_id == run_id,
        SegmentPieceState.superseded_at.is_(None),
    )
    if segment_id is not None:
        query = query.where(SegmentPieceState.transcript_segment_id == segment_id)
    rows: dict[uuid.UUID, list[str]] = {}
    for parent_id, start, end, row_revision in session.execute(query):
        rows.setdefault(parent_id, []).append(f"{start}:{end}:{row_revision}")
    out: dict[uuid.UUID, str] = {}
    for parent_id, revision in revisions.items():
        material = "|".join(["pieces", revision, *sorted(rows.get(parent_id, []))])
        out[parent_id] = hashlib.sha256(material.encode()).hexdigest()[:32]
    return out


def pieces_token(session: Session, segment: TranscriptSegment) -> str | None:
    """The line's pieces token (see :func:`pieces_tokens`), or ``None`` when it
    has no active cut."""
    return pieces_tokens(session, segment.pipeline_run_id, segment.id).get(segment.id)


def _check_pieces_token(
    session: Session, segment: TranscriptSegment, expected: str
) -> None:
    if pieces_token(session, segment) != expected:
        raise SplitDriftError(PIECES_STALE)


def join_split(
    session: Session,
    *,
    segment: TranscriptSegment,
    expected_revision: str,
    expected_pieces_token: str,
    join_key: str,
    operator: str,
    user_id: uuid.UUID | None = None,
) -> JoinResult:
    """Join ``segment``'s pieces back into one line. The caller holds the run's
    claim lock (``verify_claim(..., for_update=True)``) and commits.

    Raises :class:`SplitDriftError` when the line is not split, its revision
    moved, or its pieces token (:func:`pieces_tokens`) moved, and
    :class:`ConflictingReplayError` when ``join_key`` already joined a
    different line.
    """
    prior = session.execute(
        select(SegmentSplitBoundary.parent_segment_id).where(
            SegmentSplitBoundary.join_key == join_key
        )
    ).scalars().all()
    if prior:
        if set(prior) != {segment.id}:
            raise ConflictingReplayError(join_key)
        # A lost answer must not hide that the join can't be undone.
        return JoinResult(
            replay=True, resets=0, recovered=_was_recovered(session, segment, join_key)
        )
    _check_split_revision(session, segment, expected_revision)
    _check_pieces_token(session, segment, expected_pieces_token)
    return _join_cuts(
        session,
        segment=segment,
        word_index=None,
        merged=None,
        join_key=join_key,
        operator=operator,
        user_id=user_id,
    )


def join_boundary(
    session: Session,
    *,
    segment: TranscriptSegment,
    word_index: int,
    expected_revision: str,
    expected_pieces_token: str,
    join_key: str,
    operator: str,
    user_id: uuid.UUID | None = None,
) -> JoinResult:
    """Join the two pieces on either side of the cut before ``word_index``,
    leaving every other cut of the line in place. The caller holds the run's
    claim lock and commits.

    Only that one cut is tombstoned. The merged piece runs from the previous
    active cut (or the line start) to the next one (or the line end), and only
    the ranged speaker rulings inside it are reset: the two pieces' own, and
    any ruling an earlier cut layout left inside it, which the new piece could
    otherwise pick up. A ruling that reaches past the merged range can't match
    a piece before or after the join (the neighbouring cut still stands), so it
    is left for the join of that cut to reset. A piece outside the merged range
    keeps its ruling.
    The merged range comes from the cut indexes alone, so a line whose text was
    re-enhanced since (no derivable words) can still be joined.

    Raises :class:`SplitDriftError` when the line is not split, not split at
    ``word_index``, or its revision or pieces token moved, and :class:`ConflictingReplayError`
    when ``join_key`` already joined a different line or cut.
    """
    prior = session.execute(
        select(SegmentSplitBoundary.parent_segment_id, SegmentSplitBoundary.word_index).where(
            SegmentSplitBoundary.join_key == join_key
        )
    ).tuples().all()
    if prior:
        if set(prior) != {(segment.id, word_index)}:
            raise ConflictingReplayError(join_key)
        # A lost answer must not hide that the join can't be undone.
        return JoinResult(
            replay=True, resets=0, recovered=_was_recovered(session, segment, join_key)
        )
    _check_split_revision(session, segment, expected_revision)
    _check_pieces_token(session, segment, expected_pieces_token)
    cuts = sorted(active_cut_indices(session, segment.id))
    if word_index not in cuts:
        raise SplitDriftError("This line is not split at that word any more. Reload to see it.")
    lo = max((cut for cut in cuts if cut < word_index), default=0)
    hi = min((cut for cut in cuts if cut > word_index), default=None)
    return _join_cuts(
        session,
        segment=segment,
        word_index=word_index,
        merged=(lo, hi),
        join_key=join_key,
        operator=operator,
        user_id=user_id,
    )


def _check_split_revision(
    session: Session, segment: TranscriptSegment, expected_revision: str
) -> None:
    current = split_revision(session, segment)
    if current is None:
        raise SplitDriftError("This line is not split any more. Reload to see it.")
    if current != expected_revision:
        raise SplitDriftError(
            "This line changed since you opened it. Reload, then join it again."
        )


def _join_cuts(
    session: Session,
    *,
    segment: TranscriptSegment,
    word_index: int | None,
    merged: tuple[int, int | None] | None,
    join_key: str,
    operator: str,
    user_id: uuid.UUID | None,
) -> JoinResult:
    """The write every join shares: reset the ranged rulings in scope, tombstone
    the cuts, and clear the verified mark when a reset changed a speaker.

    ``word_index`` is the one cut to join (``None``: every active cut), and
    ``merged`` the half-open word range whose rulings are reset, those lying
    wholly inside it (``None``: every ranged ruling on the line; an open end
    runs to the line end).

    Verification: a join always clears the verified state of what it
    changes (the joined pieces' rows are retired, the line's own mark is
    cleared). ``speaker_change`` still says whose words moved: joined pieces
    that no ruling covers each followed the voice holding most of their words'
    time, so the merged piece can hand one voice's words to another without
    any ruling changing.
    """
    row = session.get(SegmentReviewState, segment.id)
    was_verified = row is not None and row.verified_at is not None
    cuts = sorted(active_cut_indices(session, segment.id))
    last_cut = word_index is None or cuts == [word_index]
    # Every refusal comes before the first write.
    pieces = _plan_piece_join(session, segment, cuts, word_index, last_cut=last_cut)
    voices_before = _piece_voices(session, segment)
    resets = 0
    for (seg_id, start, end), _override in sorted(
        word_range_states(session, segment.pipeline_run_id).items(),
        key=lambda item: (item[0][1], item[0][2]),
    ):
        if seg_id != segment.id:
            continue
        if merged is not None:
            lo, hi = merged
            if start < lo or (hi is not None and end > hi):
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
    # The database's clock, the one that stamps a cut's created_at, so the
    # undo's "split again since" check compares like with like.
    now: datetime = session.execute(select(func.now())).scalar_one()
    joined = select(SegmentSplitBoundary).where(
        SegmentSplitBoundary.parent_segment_id == segment.id, ACTIVE_CUT
    )
    if word_index is not None:
        joined = joined.where(SegmentSplitBoundary.word_index == word_index)
    for cut in session.execute(joined).scalars():
        cut.joined_at = now
        cut.joined_by = operator
        cut.join_key = join_key
    retire(
        pieces.retire,
        key=retired_by_recovery(join_key) if pieces.recovered else retired_by_join(join_key),
        now=now,
    )
    session.flush()
    composed_line_text: str | None = None
    if pieces.composed is not None:
        if last_cut:
            review = row if row is not None else SegmentReviewState(
                transcript_segment_id=segment.id, pipeline_run_id=segment.pipeline_run_id
            )
            session.add(review)
            review.corrected_text = pieces.composed
            review.corrected_at = now
            composed_line_text = pieces.composed
        else:
            assert pieces.merged is not None  # a composition needs derived pieces
            session.add(
                SegmentPieceState(
                    transcript_segment_id=segment.id,
                    pipeline_run_id=segment.pipeline_run_id,
                    start_word_index=pieces.merged[0],
                    end_word_index=pieces.merged[1],
                    corrected_text=pieces.composed,
                    corrected_at=now,
                    revision=1,
                )
            )
    session.flush()
    change = _speaker_change(
        voices_before, _piece_voices(session, segment), merged, word_count(segment)
    )
    # A join always clears the verified state of what it changes: the joined
    # pieces' rows are retired above, and the line's own mark goes here.
    if was_verified:
        set_verified(session, segment=segment, verified=False)
    refresh_effective_text(session, segment.id)
    return JoinResult(
        replay=False, resets=resets, was_verified=was_verified, joined_at=now,
        speaker_change=change, composed_line_text=composed_line_text,
        recovered=pieces.recovered,
    )


@dataclass(frozen=True)
class _PieceJoin:
    """What a join does to piece state: the rows it retires, the text it
    composes (``None``: no joined piece is corrected), and the merged piece's
    range (``None`` when it doesn't derive, or on a last-cut join)."""

    retire: list[SegmentPieceState]
    composed: str | None
    merged: tuple[int, int] | None
    # Join all of a line whose pieces no longer derive: the edits composed
    # with the stored words. Such a join can't be undone.
    recovered: bool = False


def _merged_pieces(
    pieces: list[DerivedChild] | None, lo: int, hi: int | None
) -> list[DerivedChild] | None:
    if pieces is None:
        return None
    return [p for p in pieces if p.word_start >= lo and (hi is None or p.word_end <= hi)]


def _bounds(cuts: list[int], word_index: int) -> tuple[int, int | None]:
    """The merged range of a join at ``word_index`` among active ``cuts``."""
    lo = max((cut for cut in cuts if cut < word_index), default=0)
    hi = min((cut for cut in cuts if cut > word_index), default=None)
    return lo, hi


def _derived(segment: TranscriptSegment, cuts: list[int]) -> list[DerivedChild] | None:
    if not cuts:
        return None
    pieces = derive_children(segment, cuts)
    return pieces if pieces is not None and len(pieces) >= 2 else None


def _plan_piece_join(
    session: Session,
    segment: TranscriptSegment,
    cuts: list[int],
    word_index: int | None,
    *,
    last_cut: bool,
) -> _PieceJoin:
    """Work out, before anything is written, which piece rows a join retires
    and what text it composes, refusing a join that would lose or overflow
    operator text."""
    rows = live_rows(session, segment.id)
    pieces = _derived(segment, cuts)
    if last_cut:
        scope = rows
        affected = pieces
    else:
        assert word_index is not None  # a partial join names its cut
        lo, hi = _bounds(cuts, word_index)
        scope = [
            r for r in rows
            if r.start_word_index >= lo and (hi is None or r.end_word_index <= hi)
        ]
        affected = _merged_pieces(pieces, lo, hi)
    corrected = [r for r in scope if r.corrected_text is not None]
    if not corrected:
        return _PieceJoin(scope, None, None)
    if not affected and last_cut:
        # The pieces don't derive any more (the clean-up text changed since
        # the split), so the edits are shown nowhere. Joining every part is
        # the way out: compose the edits with the stored words by range.
        # Its parts can't be edited, so no refusal here may ask for that.
        recovered = compose_from_words(segment, scope)
        review = session.get(SegmentReviewState, segment.id)
        if (
            recovered is None
            or len(recovered) > MAX_CORRECTED_TEXT_CHARS
            or (review is not None and review.corrected_text is not None)
        ):
            raise SplitDriftError(JOIN_RECOVERY_REFUSED)
        return _PieceJoin(scope, recovered, None, recovered=True)
    if not affected:
        raise SplitDriftError(JOIN_UNDERIVABLE_EDITED)
    applied = applied_rows(affected, scope)
    if any((r.start_word_index, r.end_word_index) not in applied for r in corrected):
        # A live correction on no derived piece: it could not be composed.
        # Not reachable through the writers (a cut write retires the rows it
        # changes); the copy asks for nothing the code would refuse.
        raise SplitDriftError(JOIN_PARTS_MISMATCH)
    composed = composed_text(segment, affected, applied)
    assert composed is not None  # a corrected row applies
    if last_cut:
        _check_composed(session, segment, composed)
    elif len(composed) > MAX_CORRECTED_TEXT_CHARS:
        raise JoinTooLongError(JOIN_TOO_LONG)
    return _PieceJoin(scope, composed, (affected[0].word_start, affected[-1].word_end))


def _check_composed(session: Session, segment: TranscriptSegment, composed: str) -> None:
    """The refusals of a last-cut join that writes ``composed`` as the line's
    correction: the length limit, and a line correction already there."""
    if len(composed) > MAX_CORRECTED_TEXT_CHARS:
        raise JoinTooLongError(JOIN_TOO_LONG)
    review = session.get(SegmentReviewState, segment.id)
    if review is not None and review.corrected_text is not None:
        raise SplitDriftError(JOIN_LINE_EDITED)


def _piece_voices(session: Session, segment: TranscriptSegment) -> list[_PieceVoice]:
    """The line's shown pieces (or the line whole) with who each is credited
    to, from the same walk and formatting every reader uses
    (:func:`~voxint.adjudication.attribution.walk_attributions`,
    :func:`~voxint.adjudication.transcript.transcript_lines`)."""
    count = word_count(segment)
    emissions = [
        emission
        for emission in walk_attributions(session, segment.pipeline_run_id)
        if emission.seg.id == segment.id
    ]
    lines = transcript_lines(emissions, text=TranscriptText.RAW)
    out: list[_PieceVoice] = []
    for emission, line in zip(emissions, lines, strict=True):
        speaker_id = winning_attribution(emission)[2]
        who = ("speaker", str(speaker_id)) if speaker_id is not None else ("label", emission.label)
        if emission.child is not None:
            span: tuple[int | None, int | None] = (
                emission.child.word_start, emission.child.word_end,
            )
        elif count is not None:
            span = (0, count)
        else:
            span = (None, None)
        out.append(_PieceVoice(span[0], span[1], who, line.speaker))
    return out


def _speaker_change(
    before: list[_PieceVoice],
    after: list[_PieceVoice],
    merged: tuple[int, int | None] | None,
    count: int | None,
) -> SpeakerChange | None:
    """Whether the join moved any word to another speaker, and whose. A piece
    before the join moved when any of its words is credited to another voice
    after it. ``None`` when no word moved. ``merged`` is the joined range
    (``None``: the whole line)."""

    def voice_at(pieces: list[_PieceVoice], word: int | None) -> _PieceVoice | None:
        for piece in pieces:
            if word is None and piece.word_start is None:
                return piece
            if (
                word is not None and piece.word_start is not None
                and piece.word_end is not None and piece.word_start <= word < piece.word_end
            ):
                return piece
        return None

    moved: list[str] = []
    pieces = 0
    kept: str | None = None
    for piece in before:
        if piece.word_start is None or piece.word_end is None:
            words: list[int | None] = [None]
        else:
            words = list(range(piece.word_start, piece.word_end))
        changed = False
        for word in words:
            now_voice = voice_at(after, word)
            if now_voice is not None and now_voice.who != piece.who:
                changed = True
                kept = now_voice.name
        if changed:
            pieces += 1
            if piece.name not in moved:
                moved.append(piece.name)
    if not pieces:
        return None
    # The speaker the joined words read as now: the merged piece's.
    lo = merged[0] if merged is not None else 0
    merged_voice = voice_at(after, lo if count is not None else None)
    if merged_voice is not None:
        kept = merged_voice.name
    return SpeakerChange(kept=kept, moved=tuple(moved), pieces=pieces)


def join_revision(
    session: Session, segment: TranscriptSegment, join_key: str, *, was_verified: bool
) -> str:
    """A short token for a joined line's state: the join key, the count and
    newest id of every segment-scope ruling on the line, and every cut the line
    ever had with whether it is still active (rows are append-only, the
    tombstone write-once). Any ruling, split or join on the line after this
    join yields a different token, including a later join of another of its
    cuts. Undoing that later join does not bring the token back: its undo
    writes a new cut row and the later join's tombstone stays, so the earlier
    join can no longer be undone at all (it is refused as split again). Label-scope rulings are
    left out, as in :func:`split_revisions`. ``was_verified`` (the line's mark
    before the join) is bound in too, so the undo can't be told a different
    one."""
    scoped = (
        AdjudicationDecision.pipeline_run_id == segment.pipeline_run_id,
        AdjudicationDecision.transcript_segment_id == segment.id,
    )
    count = session.execute(
        select(func.count()).select_from(AdjudicationDecision).where(*scoped)
    ).scalar_one()
    newest = session.execute(
        select(AdjudicationDecision.id)
        .where(*scoped)
        .order_by(AdjudicationDecision.created_at.desc(), AdjudicationDecision.id.desc())
        .limit(1)
    ).scalar_one_or_none()
    cut_ids = sorted(
        f"{cut_id}:{'joined' if joined_at is not None else 'active'}"
        for cut_id, joined_at in session.execute(
            select(SegmentSplitBoundary.id, SegmentSplitBoundary.joined_at).where(
                SegmentSplitBoundary.parent_segment_id == segment.id
            )
        ).tuples()
    )
    # The piece rows this join retired (write-once, so fixed after the join).
    piece_rows = sorted(
        f"{row_id}:{row_revision}:{'retired' if superseded_at is not None else 'live'}"
        for row_id, row_revision, superseded_at in session.execute(
            select(
                SegmentPieceState.id, SegmentPieceState.revision,
                SegmentPieceState.superseded_at,
            ).where(
                SegmentPieceState.transcript_segment_id == segment.id,
                SegmentPieceState.superseded_by == retired_by_join(join_key),
            )
        ).tuples()
    )
    material = "|".join(
        [
            "joined", join_key, str(count), str(newest), str(was_verified),
            _text_fingerprint(session, segment), *cut_ids, "pieces", *piece_rows,
        ]
    )
    return hashlib.sha256(material.encode()).hexdigest()[:32]


def _text_fingerprint(session: Session, segment: TranscriptSegment) -> str:
    """A digest of everything the line's word indexes and shown text depend on:
    its words, raw and enhanced text, pack-correction trace, and the operator's
    correction. A change to any of them after a join refuses the join's undo,
    which would otherwise reuse word indexes into different words."""
    review = session.get(SegmentReviewState, segment.id)
    material = json.dumps(
        [
            segment.words,
            segment.raw_text,
            segment.enhanced_text,
            segment.correction_trace,
            review.corrected_text if review is not None else None,
        ],
        sort_keys=True,
        default=str,
    )
    return hashlib.sha256(material.encode()).hexdigest()


def join_undoable(
    session: Session, segment: TranscriptSegment, *, composed_line_text: str | None = None
) -> bool:
    """Whether a just-joined line could be split again by its undo: it has
    splittable words and no operator correction other than the one the join
    itself composed (``composed_line_text``). A join of any other line offers
    no undo, since it could only be refused."""
    review = session.get(SegmentReviewState, segment.id)
    if (
        review is not None
        and review.corrected_text is not None
        and review.corrected_text != composed_line_text
    ):
        return False
    return word_count(segment) is not None


# Key spaces only the server writes: the pipeline's voice cuts, a join's
# resets, its undo's cuts, and the undo of a ruling. A client split or join
# nonce in one could pass for those writes (review L3), so the routes refuse
# them.
RESERVED_KEY_PREFIXES = (VOICE_CUT_KEY_PREFIX, "split-join:", "unjoin:", UNDO_KEY_PREFIX)


def _unjoin_cut_key(join_key: str, word_index: int) -> str:
    return f"unjoin:{join_key}:{word_index}"


def _reset_key_prefix(join_key: str) -> str:
    return f"split-join:{join_key}:"


def undo_join(
    session: Session,
    *,
    segment: TranscriptSegment,
    join_key: str,
    expected_revision: str,
    operator: str,
    grace_seconds: float,
    restore_verified: bool = False,
    user_id: uuid.UUID | None = None,
) -> UnjoinResult:
    """Split ``segment`` again exactly as the join ``join_key`` found it: the
    same cuts and the same piece speakers. The caller holds the run's claim lock
    and commits.

    Raises :class:`UndoError` when ``join_key`` joined no line of this segment,
    :class:`UndoExpiredError` past the window, :class:`UndoArchivedSpeakerError`
    when a piece's speaker was archived since, and :class:`UndoDriftError` when
    the line changed since the join. A replay (the undo already ran) returns
    ``replay=True`` without checking the window, like every undo.
    """
    joined = list(
        session.execute(
            select(SegmentSplitBoundary)
            .where(SegmentSplitBoundary.join_key == join_key)
            .order_by(SegmentSplitBoundary.word_index)
        ).scalars()
    )
    if not joined or {cut.parent_segment_id for cut in joined} != {segment.id}:
        raise UndoError("this join is not on this line")
    cut_keys = [_unjoin_cut_key(join_key, cut.word_index) for cut in joined]
    if session.execute(
        select(SegmentSplitBoundary.id).where(
            SegmentSplitBoundary.idempotency_key.in_(cut_keys)
        )
    ).first() is not None:
        return UnjoinResult(replay=True, restored=0)
    joined_at = min(cut.joined_at for cut in joined if cut.joined_at is not None)
    # The join was stamped by the database, so the window is checked on its
    # clock too.
    _check_grace(
        joined_at, grace_seconds, "The time to undo this has passed.",
        now=session.execute(select(func.clock_timestamp())).scalar_one(),
    )
    # A one-boundary join leaves the line's other cuts active; only a cut made
    # after the join means it was split again. (The revision below refuses any
    # other change to the line's cuts.)
    if session.execute(
        select(SegmentSplitBoundary.id).where(
            SegmentSplitBoundary.parent_segment_id == segment.id,
            ACTIVE_CUT,
            SegmentSplitBoundary.created_at > joined_at,
        )
    ).first() is not None:
        raise UndoDriftError("This line was split again since, so the join can't be undone.")
    review = session.get(SegmentReviewState, segment.id)
    pieces = _undo_pieces(session, segment, join_key, joined)
    if pieces.joined_text != pieces.composed:
        # The joined text isn't what the join wrote: an edit since (a join of a
        # corrected line wrote none, so any correction there is newer).
        raise UndoDriftError("This line's text was edited since the join, so it can't be undone.")
    if (
        join_revision(session, segment, join_key, was_verified=restore_verified)
        != expected_revision
    ):
        raise UndoDriftError(
            "This line was changed since the join (its speaker, words, or a split),"
            " so the join can't be undone."
        )
    marks = effective_marks(session, segment.pipeline_run_id)
    if any(
        seg_id == segment.id and start < cut.word_index < end
        for seg_id, start, end in marks
        for cut in joined
    ):
        raise UndoDriftError(
            "A word at the join has a clean-up mark now. Clear it first, then undo."
        )

    reset_key = re.compile(rf"{re.escape(_reset_key_prefix(join_key))}\d+-\d+")
    resets = [
        row
        for row in session.execute(
            select(AdjudicationDecision).where(
                AdjudicationDecision.pipeline_run_id == segment.pipeline_run_id,
                AdjudicationDecision.transcript_segment_id == segment.id,
                AdjudicationDecision.idempotency_key.startswith(
                    _reset_key_prefix(join_key), autoescape=True
                ),
            )
        ).scalars()
        # Exactly this join's resets, never another key that shares the prefix.
        if row.idempotency_key is not None and reset_key.fullmatch(row.idempotency_key)
    ]
    tombstones = merge_map(session)
    restores: list[tuple[AdjudicationDecision, AdjudicationDecision]] = []
    for reset in sorted(resets, key=lambda row: (row.start_word_index, row.end_word_index)):
        prior = _ruling_before(session, reset)
        if prior is None or prior.decision != Decision.ASSIGN.value or prior.speaker_id is None:
            # The join resets only a range whose newest ruling was an assign.
            raise RuntimeError(f"join reset {reset.id} has no assign before it")
        speaker = session.get(Speaker, canonicalize(prior.speaker_id, tombstones))
        if speaker is None:
            raise UndoDriftError("A speaker this line's pieces had no longer exists.")
        if not is_active(speaker):
            raise UndoArchivedSpeakerError(
                f"{speaker.display_name} is archived. Restore them on the Speakers"
                " page, then undo again."
            )
        restores.append((reset, prior))

    # The joined piece's rows go first (the live-range index), with the text
    # the join wrote on the line.
    now: datetime = session.execute(select(func.now())).scalar_one()
    retire(pieces.retire, key=f"unjoin:{join_key}", now=now)
    if pieces.last_cut and pieces.composed is not None and review is not None:
        review.corrected_text = None
        review.corrected_at = None
    session.flush()
    for cut, key in zip(joined, cut_keys, strict=True):
        try:
            # Each cut comes back with the provenance it had: a system cut
            # stays a system cut, whoever undoes the join.
            record_split(
                session,
                parent=segment,
                word_index=cut.word_index,
                operator=cut.operator,
                idempotency_key=key,
            )
        except UnsplittableError as exc:
            raise UndoDriftError(
                "This line can't be split at that word any more, so the join can't be undone."
            ) from exc
    for reset, prior in restores:
        try:
            _restore(session, segment, reset, prior, operator, user_id)
        except WordRangeError as exc:
            raise UndoDriftError(
                "This line's words changed since the join, so it can't be undone."
            ) from exc
    # The pieces' own rows come back as they were: text, timestamps and
    # verified marks. New rows, since a retired row never lives again.
    for source in pieces.sources:
        session.add(
            SegmentPieceState(
                transcript_segment_id=segment.id,
                pipeline_run_id=segment.pipeline_run_id,
                start_word_index=source.start_word_index,
                end_word_index=source.end_word_index,
                corrected_text=source.corrected_text,
                corrected_at=source.corrected_at,
                verified_at=source.verified_at,
                revision=source.revision + 1,
            )
        )
    session.flush()
    # The mark as it was before the join ("as if never decided"): a mark the
    # join cleared comes back, and one set on the joined line goes again.
    review = session.get(SegmentReviewState, segment.id)
    verified_now = review is not None and review.verified_at is not None
    if verified_now != restore_verified:
        set_verified(session, segment=segment, verified=restore_verified)
    session.flush()
    refresh_effective_text(session, segment.id)
    return UnjoinResult(replay=False, restored=len(restores))


@dataclass(frozen=True)
class _UndoPieces:
    """A join's piece state as its undo sees it: the rows the join retired
    (``sources``), the text it composed from them (``None``: none was
    corrected), the joined text there now (the merged piece's row, or the
    line's correction after a last-cut join), and the live rows the undo
    retires."""

    sources: list[SegmentPieceState]
    composed: str | None
    joined_text: str | None
    retire: list[SegmentPieceState]
    last_cut: bool


def _undo_pieces(
    session: Session,
    segment: TranscriptSegment,
    join_key: str,
    joined: list[SegmentSplitBoundary],
) -> _UndoPieces:
    """Recompute what the join ``join_key`` composed, from the rows it retired
    and the cuts its undo restores."""
    sources = list(
        session.execute(
            select(SegmentPieceState)
            .where(
                SegmentPieceState.transcript_segment_id == segment.id,
                SegmentPieceState.superseded_by == retired_by_join(join_key),
            )
            .order_by(SegmentPieceState.start_word_index)
        ).scalars()
    )
    active = sorted(active_cut_indices(session, segment.id))
    last_cut = not active
    restored = _derived(segment, sorted({*active, *(cut.word_index for cut in joined)}))
    rows = live_rows(session, segment.id)
    if last_cut:
        affected = restored
        review = session.get(SegmentReviewState, segment.id)
        joined_text = review.corrected_text if review is not None else None
        retiring = rows
    else:
        lo, hi = _bounds(active, joined[0].word_index)
        affected = _merged_pieces(restored, lo, hi)
        retiring = [
            r for r in rows
            if r.start_word_index >= lo and (hi is None or r.end_word_index <= hi)
        ]
        merged_end = affected[-1].word_end if affected else None
        joined_row = next(
            (
                r for r in retiring
                if r.start_word_index == lo and r.end_word_index == merged_end
            ),
            None,
        )
        joined_text = joined_row.corrected_text if joined_row is not None else None
    composed: str | None = None
    if any(source.corrected_text is not None for source in sources):
        # A Join all that recovered edits from a line whose pieces no longer
        # derive never offers an undo (join_undoable), so no branch here
        # composes from the stored words.
        if not affected:
            raise UndoDriftError(
                "This line's words changed since the join, so it can't be undone."
            )
        composed = composed_text(
            segment, affected, applied_rows(affected, sources)
        )
    return _UndoPieces(sources, composed, joined_text, retiring, last_cut)


def _restore(
    session: Session,
    segment: TranscriptSegment,
    reset: AdjudicationDecision,
    prior: AdjudicationDecision,
    operator: str,
    user_id: uuid.UUID | None,
) -> None:
    """Append the undo of one join reset: the range's earlier speaker again."""
    record_decision(
        session,
        pipeline_run_id=segment.pipeline_run_id,
        diarization_label=reset.diarization_label,
        decision=Decision.ASSIGN,
        operator=operator,
        idempotency_key=undo_key(reset.id),
        speaker_id=prior.speaker_id,
        transcript_segment_id=segment.id,
        start_word_index=reset.start_word_index,
        end_word_index=reset.end_word_index,
        user_id=user_id,
        is_undo=True,
    )


def _ruling_before(
    session: Session, ruling: AdjudicationDecision
) -> AdjudicationDecision | None:
    """The ruling just before ``ruling`` in its exact scope (the same order as
    :func:`voxint.adjudication.resolver.word_range_states`)."""
    return session.execute(
        select(AdjudicationDecision)
        .where(
            AdjudicationDecision.pipeline_run_id == ruling.pipeline_run_id,
            AdjudicationDecision.transcript_segment_id == ruling.transcript_segment_id,
            AdjudicationDecision.start_word_index == ruling.start_word_index,
            AdjudicationDecision.end_word_index == ruling.end_word_index,
            or_(
                AdjudicationDecision.created_at < ruling.created_at,
                and_(
                    AdjudicationDecision.created_at == ruling.created_at,
                    AdjudicationDecision.id < ruling.id,
                ),
            ),
        )
        .order_by(AdjudicationDecision.created_at.desc(), AdjudicationDecision.id.desc())
        .limit(1)
    ).scalar_one_or_none()


def _label(segment: TranscriptSegment) -> str:
    """The label a ranged ruling on ``segment`` carries. A word-range ruling can
    only exist on a labelled segment (the relabel route refuses an unlabelled
    one), so an unlabelled segment never reaches a reset; reaching one is an
    invariant breach, not an operator conflict."""
    if segment.diarization_label is None:
        raise RuntimeError(f"segment {segment.id} has a word-range ruling but no label")
    return segment.diarization_label
