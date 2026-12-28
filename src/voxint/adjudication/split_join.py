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

Undoing a join (issue #880) works within the ordinary undo window, counted from
the join's ``joined_at``. The tombstone is write-once, so the undo writes a NEW
cut at each joined word (keyed ``unjoin:<join_key>:<word>``, which is also its
replay key), and for every reset the join appended it appends the undo of that
reset: an ``assign`` back to the speaker the range had (key
``undo:<reset id>``, the key :func:`voxint.adjudication.undo.undo_segment_decision`
would use, so a reset is undone at most once). Newest-wins then shows exactly
the pieces and speakers the line had before the join. The caller sends the
:func:`join_revision` the join returned; any speaker ruling on the line since
changes it and the undo is refused, as are a new cut, an edit to the line's
text, and a clean-up mark across a joined word. The undo payload carries
whether the line was verified before the join (bound into the revision, so a
wrong value is refused), and the undo sets the mark back to that.
"""

from __future__ import annotations

import hashlib
import json
import re
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime

from sqlalchemy import and_, func, or_, select
from sqlalchemy.orm import Session

from voxint.adjudication.ledger import ConflictingReplayError, WordRangeError, record_decision
from voxint.adjudication.resolver import word_range_states
from voxint.adjudication.review_state import set_verified
from voxint.adjudication.splits import (
    ACTIVE_CUT,
    UnsplittableError,
    active_cut_indices,
    record_split,
    word_count,
)
from voxint.adjudication.undo import (
    UndoArchivedSpeakerError,
    UndoDriftError,
    UndoError,
    _check_grace,
    undo_key,
)
from voxint.adjudication.word_marks import effective_marks
from voxint.db.models import (
    AdjudicationDecision,
    Decision,
    SegmentReviewState,
    SegmentSplitBoundary,
    Speaker,
    TranscriptSegment,
)
from voxint.speakers.roster import canonicalize, is_active, merge_map


class SplitDriftError(ValueError):
    """The line changed since the operator saw it (a newer cut or ruling), or it
    is no longer split."""


@dataclass(frozen=True)
class JoinResult:
    """What a join wrote: ``replay`` when the key adopted an earlier join, the
    number of word-range resets it appended, and whether the line was verified
    before the join (its undo puts the mark back exactly as it was)."""

    replay: bool
    resets: int
    was_verified: bool = False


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
    row = session.get(SegmentReviewState, segment.id)
    was_verified = row is not None and row.verified_at is not None
    if resets and was_verified:
        set_verified(session, segment=segment, verified=False)
    session.flush()
    return JoinResult(replay=False, resets=resets, was_verified=was_verified)


def join_revision(
    session: Session, segment: TranscriptSegment, join_key: str, *, was_verified: bool
) -> str:
    """A short token for a joined line's state: the join key, the count and
    newest id of every segment-scope ruling on the line, and every cut the line
    ever had, active or joined (all append-only). Any ruling, split or join on
    the line after this join yields a different token. Label-scope rulings are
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
        str(cut_id)
        for cut_id in session.execute(
            select(SegmentSplitBoundary.id).where(
                SegmentSplitBoundary.parent_segment_id == segment.id
            )
        ).scalars()
    )
    material = "|".join(
        [
            "joined", join_key, str(count), str(newest), str(was_verified),
            _text_fingerprint(session, segment), *cut_ids,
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


def join_undoable(session: Session, segment: TranscriptSegment) -> bool:
    """Whether a just-joined line could be split again by its undo: it has
    splittable words and no operator correction (a corrected line can't be
    split). A join of any other line offers no undo, since it could only be
    refused."""
    review = session.get(SegmentReviewState, segment.id)
    if review is not None and review.corrected_text is not None:
        return False
    return word_count(segment) is not None


# Key spaces only a join and its undo write: a client split or join nonce in
# one could pass for those writes (review L3), so the routes refuse them.
RESERVED_KEY_PREFIXES = ("unjoin:", "split-join:")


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
    _check_grace(joined_at, grace_seconds, "the undo grace window has passed")
    if active_cut_indices(session, segment.id):
        raise UndoDriftError("This line was split again since, so the join can't be undone.")
    review = session.get(SegmentReviewState, segment.id)
    if review is not None and review.corrected_text is not None:
        # A join of a corrected line offers no undo, so this text is newer.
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

    for cut, key in zip(joined, cut_keys, strict=True):
        try:
            record_split(
                session,
                parent=segment,
                word_index=cut.word_index,
                operator=operator,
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
    # The mark as it was before the join ("as if never decided"): a mark the
    # join cleared comes back, and one set on the joined line goes again.
    review = session.get(SegmentReviewState, segment.id)
    verified_now = review is not None and review.verified_at is not None
    if verified_now != restore_verified:
        set_verified(session, segment=segment, verified=restore_verified)
    session.flush()
    return UnjoinResult(replay=False, restored=len(restores))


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
