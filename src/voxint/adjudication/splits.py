"""Word-boundary segment splits (issue #59, slice 2): derivation + the one writer.

A split is stored as an append-only CUT — "split before word i" on the immutable
parent segment (:class:`~voxint.db.models.SegmentSplitBoundary`) — never as a new
row and never as a mutable overlay the append-only ledger would point at.
Children are DERIVED here at read time from the parent's immutable ``words``
tokens and the ACTIVE cut set ``{0, cuts…, word_count}``. The parent row is never
mutated; ``raw_text`` stays the ASR evidence of record. Joining a line back
(issue #833, :mod:`voxint.adjudication.split_join`) stamps a write-once tombstone
on its cuts instead of deleting them; only cuts with ``joined_at IS NULL`` derive
pieces (:data:`ACTIVE_CUT`).

Splittability is deliberately conservative (correctness over reach — Voxint's
doctrine). A segment is splittable only when the derived children reproduce its
text FAITHFULLY IN EVERY RENDERING VARIANT, which requires:

* ``words`` is a stored array of >= 2 structurally-valid tokens (non-empty string,
  finite ``start <= end``), whose timings are non-decreasing and lie within the
  parent interval;
* the tokens RECONCATENATE to ``raw_text`` exactly (only an outer-edge whitespace
  delta on the whole string is tolerated — never a per-token strip, which would
  drop the inter-word spaces that make the partition faithful); and
* the stored ``correction_trace`` has no fired entries — a materially CORRECTED
  segment (a domain-pack rule actually fired, #82) is unsplittable. This reads
  the authoritative STORED signal (a non-empty ``entries`` list), not a re-diff
  of text, so it also catches a correction that alters only outer whitespace
  (which the ``enhanced_text`` strip-comparison below would miss); and
* ``enhanced_text`` is NULL or matches ``raw_text`` (no material enhancement) —
  so a split parent's effective text equals its word-derived text under
  ``?text=raw|enhanced|corrected`` alike, and expanding children never
  contradicts the variant/export contract. A materially-enhanced segment is
  surfaced as unsplittable rather than silently rendered raw.

Two DIFFERENT correction concepts, deliberately separated: pack corrections
(#82, the segment's own ``correction_trace`` column) ARE checked here; manual
operator review edits (#58, ``SegmentReviewState.corrected_text``) remain
orthogonal and route-owned — a split cannot be created on a review-corrected
segment, and a split parent cannot later be review-corrected. This module still
does not read review state.
"""

from __future__ import annotations

import math
import uuid
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import pairwise
from typing import Any

from sqlalchemy import ColumnElement, select, text
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session

from voxint.db.models import SegmentSplitBoundary, TranscriptSegment


@dataclass(frozen=True)
class WordToken:
    """A validated word token: verbatim string (incl. any leading space) + timing."""

    start: float
    end: float
    text: str


@dataclass(frozen=True)
class DerivedChild:
    """One derived child of a split parent, computed from the immutable word tokens.

    ``word_start``/``word_end`` are half-open coordinates into the parent's
    ``words`` list; ``text`` is the word-derived rendering (outer whitespace
    trimmed ONCE for display, never per inner token). The interval is the child's
    first-word start to last-word end — monotonic and within the parent interval
    by construction (the guard rejects anything else).
    """

    word_start: int
    word_end: int
    start_seconds: float
    end_seconds: float
    text: str


# The one predicate every read of the cut set uses (issue #833): a joined cut is
# history, never a piece boundary.
ACTIVE_CUT: ColumnElement[bool] = SegmentSplitBoundary.joined_at.is_(None)

# Cut provenance. A cut's ``operator`` says who made it: the automatic voice
# cuts write this value, an operator's cut carries their username (which can
# never contain ``:``, see ``voxint.users``). A join's undo restores each cut
# with the ``operator`` it had, so a system cut stays a system cut.
SYSTEM_CUT_OPERATOR = "system:voice_cuts"
# The key space of the pipeline's voice cuts. Client nonces in it are refused
# (``split_join.RESERVED_KEY_PREFIXES``).
VOICE_CUT_KEY_PREFIX = "voice-cut:"


def is_system_cut(operator: str) -> bool:
    """Whether a cut with this ``operator`` was written by the automatic voice
    cuts rather than by a person."""
    return operator == SYSTEM_CUT_OPERATOR


def voice_cut_key(
    run_id: uuid.UUID, segment_id: uuid.UUID, word_index: int, *, cycle: int
) -> str:
    """The deterministic idempotency key of an automatic voice cut. It carries
    the run's processing cycle, so a replayed finalize adds nothing and a later
    cycle can cut again."""
    return f"{VOICE_CUT_KEY_PREFIX}v1:{run_id}:{segment_id}:{word_index}:c{cycle}"


class SplitReplayConflictError(ValueError):
    """A split idempotency key was replayed for a different line or word."""


class CutInEditedPieceError(ValueError):
    """The cut would fall inside a piece whose text the operator edited: the
    edit covers the whole piece and can't be divided between two."""


CUT_IN_EDITED_PIECE = (
    "This part has edited text, so it can't be split. Clear the changes on this part first."
)


class UnsplittableError(ValueError):
    """A segment cannot be word-split. Surfaced to the operator, never guessed
    around: the read path renders such a parent whole, and the split route rejects
    the request with this reason."""


def validated_words(seg: TranscriptSegment, *, min_words: int) -> list[WordToken] | None:
    """The parent's tokens as validated :class:`WordToken`\\ s, or ``None`` if the stored
    ``words`` are absent or structurally unusable.

    Structural only: reconcatenation and enhanced-text checks live in
    :func:`splittable_words`. Requires at least ``min_words`` tokens,
    each a dict with a non-empty string ``word`` and finite ``start <= end``, with
    non-decreasing timings bounded by the parent interval.
    """
    raw: Any = seg.words
    if not isinstance(raw, list) or len(raw) < min_words:
        return None
    lo = seg.start_seconds
    hi = seg.end_seconds
    out: list[WordToken] = []
    prev_start = -math.inf
    for item in raw:
        if not isinstance(item, dict):
            return None
        text = item.get("word")
        if not isinstance(text, str) or text == "":
            return None
        raw_start = item.get("start")
        raw_end = item.get("end")
        if isinstance(raw_start, bool) or isinstance(raw_end, bool):
            return None
        if not isinstance(raw_start, (int, float)) or not isinstance(raw_end, (int, float)):
            return None
        start = float(raw_start)
        end = float(raw_end)
        if not (math.isfinite(start) and math.isfinite(end)) or end < start:
            return None
        # Monotonic non-decreasing starts, and within the parent interval — so
        # every derived child gets a finite, ordered, contained span. A small
        # numeric epsilon guards float round-trips at the interval edges.
        if start < prev_start or start < lo - WORD_TIME_TOLERANCE or end > hi + WORD_TIME_TOLERANCE:
            return None
        prev_start = start
        out.append(WordToken(start=start, end=end, text=text))
    return out


# How far (seconds) a word may sit outside its line's interval and still be
# one of its words. Explore's split-line prefilter widens its turn bounds by
# the same amount, so it never drops a word this check keeps.
WORD_TIME_TOLERANCE = 1e-6


def trace_has_entries(trace: object) -> bool:
    """True iff ``correction_trace`` is the envelope object with a non-empty
    ``entries`` list — i.e. a domain-pack rule actually fired (#82). The default
    ``[]`` and a pure-LLM envelope (``entries: []``) are both falsy here. A
    non-list ``entries`` (never written by the app) is also treated as falsy."""
    if not isinstance(trace, dict):
        return False
    entries = trace.get("entries")
    return isinstance(entries, list) and len(entries) > 0


def reconcatenates(words: list[WordToken], raw_text: str) -> bool:
    """Whether verbatim tokens reproduce the raw text, ignoring outer whitespace."""
    joined = "".join(w.text for w in words)
    return joined == raw_text or joined.strip() == raw_text.strip()


def splittable_words(seg: TranscriptSegment) -> list[WordToken] | None:
    """The parent's validated tokens iff the segment is word-splittable, else ``None``.

    Adds the faithfulness checks on top of :func:`validated_words`: no fired pack
    correction (``correction_trace`` entries empty, #82), the tokens must
    reconcatenate to ``raw_text`` (exact, or differing only by outer-edge
    whitespace on the whole joined string), and ``enhanced_text`` must be NULL or
    match ``raw_text`` (ignoring outer whitespace). Review-state correction (#58)
    is still NOT checked here — the routes own that guard.
    """
    words = validated_words(seg, min_words=2)
    if words is None:
        return None
    # A materially corrected segment (a pack rule actually fired, #82) is
    # unsplittable — read the authoritative STORED trace signal, not a text diff.
    if trace_has_entries(seg.correction_trace):
        return None
    if not reconcatenates(words, seg.raw_text):
        return None
    if seg.enhanced_text is not None and seg.enhanced_text.strip() != seg.raw_text.strip():
        return None
    return words


# Why a line can't be split, in the console's words (#880). Each names the real
# cause, none implies the operator changed the line, and each says what the
# operator can still do with it.
_STILL_CAN = "You can still edit its words, verify it, or change its speaker."
UNSPLITTABLE_NO_TIMINGS = (
    f"This line has no recorded word timings, so it can't be split. {_STILL_CAN}"
)
UNSPLITTABLE_ONE_WORD = (
    f"This line has only one word, so there is nowhere to split it. {_STILL_CAN}"
)
UNSPLITTABLE_CORRECTED = (
    "A correction rule changed this line's words automatically, so it can't be "
    f"split. {_STILL_CAN}"
)
UNSPLITTABLE_MISALIGNED = (
    f"This line's word timings don't match its text, so it can't be split. {_STILL_CAN}"
)
UNSPLITTABLE_REWORDED = (
    "Voxint reworded this line after transcription, so its words no longer line "
    f"up with the recording and it can't be split. {_STILL_CAN}"
)


def unsplittable_reason(seg: TranscriptSegment) -> str | None:
    """Why :func:`splittable_words` refuses ``seg``, in plain words, or ``None``
    when it is splittable. Checks run in the same order as that function, so
    the reason is always the first obstacle it hits."""
    if validated_words(seg, min_words=2) is None:
        if validated_words(seg, min_words=1) is not None:
            return UNSPLITTABLE_ONE_WORD
        return UNSPLITTABLE_NO_TIMINGS
    if trace_has_entries(seg.correction_trace):
        return UNSPLITTABLE_CORRECTED
    if splittable_words(seg) is not None:
        return None
    words = validated_words(seg, min_words=2)
    assert words is not None  # checked above
    if not reconcatenates(words, seg.raw_text):
        return UNSPLITTABLE_MISALIGNED
    return UNSPLITTABLE_REWORDED


def word_count(seg: TranscriptSegment) -> int | None:
    """The number of splittable word tokens, or ``None`` when unsplittable. The
    legal interior cuts are ``0 < word_index < word_count``."""
    words = splittable_words(seg)
    return None if words is None else len(words)


def derive_children(
    seg: TranscriptSegment, cuts: list[int]
) -> list[DerivedChild] | None:
    """Partition a splittable parent's words at ``cuts`` into derived children.

    ``cuts`` are interior word indices ("split before word i"); duplicates and
    order do not matter (they are normalized). Returns ``None`` if the segment is
    unsplittable or any cut is out of ``(0, word_count)`` — the caller renders the
    parent whole rather than inventing offsets. With no valid cuts a single child
    spanning the whole segment is returned, so a parent with only invalid
    boundaries still renders exactly its own text.
    """
    words = splittable_words(seg)
    if words is None:
        return None
    n = len(words)
    interior = sorted({c for c in cuts if 0 < c < n})
    bounds = [0, *interior, n]
    children: list[DerivedChild] = []
    for start_i, end_i in pairwise(bounds):
        group = words[start_i:end_i]
        children.append(
            DerivedChild(
                word_start=start_i,
                word_end=end_i,
                start_seconds=group[0].start,
                end_seconds=group[-1].end,
                text="".join(w.text for w in group).strip(),
            )
        )
    return children


def boundaries_for_run(
    session: Session, run_id: uuid.UUID
) -> dict[uuid.UUID, list[int]]:
    """Every split boundary of a run, grouped by parent segment id (one query).

    The batch-load the read path uses to expand children without an N+1: returns
    ``{parent_segment_id: [sorted word indices]}``, empty for a run with no splits.
    """
    rows = session.execute(
        select(
            SegmentSplitBoundary.parent_segment_id,
            SegmentSplitBoundary.word_index,
        )
        .where(SegmentSplitBoundary.pipeline_run_id == run_id, ACTIVE_CUT)
        .order_by(SegmentSplitBoundary.parent_segment_id, SegmentSplitBoundary.word_index)
    ).all()
    grouped: dict[uuid.UUID, list[int]] = {}
    for parent_id, word_index in rows:
        grouped.setdefault(parent_id, []).append(word_index)
    return grouped


def boundaries_for_runs(
    session: Session, run_ids: Iterable[uuid.UUID]
) -> dict[uuid.UUID, list[int]]:
    """:func:`boundaries_for_run` for many runs in one query. Keyed by parent
    segment id, which is unique across runs."""
    ids = list(run_ids)
    if not ids:
        return {}
    rows = session.execute(
        select(
            SegmentSplitBoundary.parent_segment_id,
            SegmentSplitBoundary.word_index,
        )
        .where(SegmentSplitBoundary.pipeline_run_id.in_(ids), ACTIVE_CUT)
        .order_by(SegmentSplitBoundary.parent_segment_id, SegmentSplitBoundary.word_index)
    ).all()
    grouped: dict[uuid.UUID, list[int]] = {}
    for parent_id, word_index in rows:
        grouped.setdefault(parent_id, []).append(word_index)
    return grouped


def active_cut_indices(session: Session, segment_id: uuid.UUID) -> set[int]:
    """The word indices of a segment's active (not joined) cuts."""
    return set(
        session.execute(
            select(SegmentSplitBoundary.word_index).where(
                SegmentSplitBoundary.parent_segment_id == segment_id, ACTIVE_CUT
            )
        ).scalars()
    )


def record_split(
    session: Session,
    *,
    parent: TranscriptSegment,
    word_index: int,
    operator: str,
    idempotency_key: str | None = None,
) -> bool:
    """Insert one split boundary, idempotently (issue #59, the sole split writer).

    Validates ``0 < word_index < word_count`` against the parent's splittable word
    count and raises :class:`UnsplittableError` when the segment cannot be split or
    the index is out of range. Returns True when a new cut was written.

    Two replay guards (issue #833): a known ``idempotency_key`` adopts the cut it
    wrote (False, even if that cut was joined back since, so a retried split
    never re-cuts a joined line) and is a :class:`SplitReplayConflictError` for
    any other line or word. Without a key, the insert is ``ON CONFLICT DO
    NOTHING`` on the active ``(parent_segment_id, word_index)``: a double-click
    on a live cut is a structural no-op. The caller owns the claim lock and the
    corrected-segment guard.

    Piece state (slice 3): a cut inside a piece with edited text is refused
    (:class:`CutInEditedPieceError`), since the edit can't be divided. A new cut
    inside a piece that is only verified retires that piece's row (its mark no
    longer describes a shown line), keyed ``split:`` plus this cut's key (or
    its id). Either way the
    line's ``effective_text`` is rebuilt.
    """
    from voxint.adjudication.piece_text import live_rows, refresh_effective_text, retire
    if idempotency_key is not None:
        prior = session.execute(
            select(SegmentSplitBoundary).where(
                SegmentSplitBoundary.idempotency_key == idempotency_key
            )
        ).scalar_one_or_none()
        if prior is not None:
            if prior.parent_segment_id != parent.id or prior.word_index != word_index:
                raise SplitReplayConflictError(
                    f"split key {idempotency_key!r} was used for another split"
                )
            return False
    count = word_count(parent)
    if count is None:
        raise UnsplittableError(unsplittable_reason(parent) or UNSPLITTABLE_NO_TIMINGS)
    if not 0 < word_index < count:
        raise UnsplittableError(
            f"split word_index must be in (0, {count}); got {word_index}"
        )
    # The piece rows the new cut would fall inside (strictly: a cut at a
    # piece's first word is an existing boundary and changes no piece).
    inside = [
        row
        for row in live_rows(session, parent.id)
        if row.start_word_index < word_index < row.end_word_index
    ]
    if any(row.corrected_text is not None for row in inside):
        raise CutInEditedPieceError(CUT_IN_EDITED_PIECE)
    inserted = session.execute(
        pg_insert(SegmentSplitBoundary)
        .values(
            id=uuid.uuid4(),
            pipeline_run_id=parent.pipeline_run_id,
            parent_segment_id=parent.id,
            word_index=word_index,
            operator=operator,
            idempotency_key=idempotency_key,
        )
        .on_conflict_do_nothing(
            index_elements=["parent_segment_id", "word_index"],
            index_where=text("joined_at IS NULL"),
        )
        .returning(SegmentSplitBoundary.id, SegmentSplitBoundary.created_at)
    ).first()
    session.flush()
    if inserted is None:
        return False
    # Prefixed by kind, so a split's key can never equal a join's
    # (``split_join.retired_by_join``).
    retire(inside, key=f"split:{idempotency_key or inserted.id}", now=inserted.created_at)
    refresh_effective_text(session, parent.id)
    return True


def child_ranges(session: Session, segment: TranscriptSegment) -> set[tuple[int, int]]:
    """The half-open ``(word_start, word_end)`` ranges of a segment's current
    derived split children (issue #59 slice 3).

    A word-range ruling must target a child that exists right now: the read path
    matches children by exact coordinates, so a ruling on any other range would
    write a ledger row nothing applies. The reassign route validates against this
    set, and the undo of a ranged ruling (issue #573) re-checks it. Empty for an
    unsplit or unsplittable segment."""
    cuts = sorted(active_cut_indices(session, segment.id))
    if not cuts:
        return set()
    children = derive_children(segment, cuts)
    if children is None or len(children) < 2:
        return set()
    return {(child.word_start, child.word_end) for child in children}
