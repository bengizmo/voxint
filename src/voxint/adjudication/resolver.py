"""Read-time speaker attribution: the one resolver the UI and exports share.

Machine proposals and human rulings are never merged in storage — this module
is where they meet, at read time:

- The **effective decision** for a (run, label) is the newest ledger row
  (``created_at DESC, id DESC`` — corrections are appends, never edits),
  ignoring REVOKE rows and the rulings they void (undo is an append too).
- A human decision always beats machine evidence. Without one, only a
  *grounded* cosine proposal counts as identity; an ``llm_hint`` name is
  surfaced as a suggestion, never as attribution.
- ``exclude`` suppresses speaker attribution, never transcript text.

A label is **unresolved** when it has neither an effective human decision nor
a grounded cosine proposal. A label **needs ruling** (issue #472) when it is
unresolved OR is a confirmable auto-enrolled label whose live evidence yields
a candidate the operator can one-click confirm, except an unresolved voice with
too little speech to identify that no line follows (issue #901), which the
editor lists apart. A run that counts toward review
(its media item's current run, see :mod:`voxint.adjudication.review_scope`)
with at least one needs-ruling label is in the adjudication queue.
"""

import enum
import uuid
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import TypeAlias, TypeVar, cast

from sqlalchemy import (
    ColumnElement,
    ColumnExpressionArgument,
    Exists,
    Row,
    ScalarSelect,
    Select,
    and_,
    case,
    distinct,
    false,
    func,
    literal,
    or_,
    select,
)
from sqlalchemy.orm import Session, aliased, joinedload

from voxint.adjudication.review_scope import counts_toward_review
from voxint.adjudication.splits import DerivedChild, derive_children
from voxint.api.presentation import title_from_snapshot
from voxint.db.models import (
    AdjudicationDecision,
    AssignmentMethod,
    Decision,
    DiarizationTurn,
    MatchCandidate,
    MediaItem,
    MediaSourceMetadata,
    PipelineRun,
    SegmentReviewState,
    SegmentSplitBoundary,
    Speaker,
    SpeakerAssignment,
    TranscriptSegment,
)
from voxint.speakers.matching import (
    REASON_NO_ELIGIBLE_TURNS,
    REASON_TOO_FEW_TURNS,
    REASON_TOO_LITTLE_SPEECH,
    MatchingGates,
)
from voxint.speakers.policy import BandResult, MatchBand, band_for
from voxint.speakers.roster import canonicalize, merge_map

# A run-id the correlated SQL predicates accept: either a literal UUID (single
# run) or an outer column such as ``PipelineRun.id`` (correlated per row).
RunIdRef: TypeAlias = "ColumnExpressionArgument[uuid.UUID] | uuid.UUID"

# The scope key of an override reduction — a whole-segment id, or a word-range
# ``(segment_id, start, end)`` tuple. ``_active_overrides`` is generic over it so
# both grains share one reduction (issue #59 slice 3).
_K = TypeVar("_K")


def active_label_ruling(row: type[AdjudicationDecision]) -> ColumnElement[bool]:
    """SQL mirror of :func:`effective_decisions`' filter for one ledger row.

    True when ``row`` is a LABEL-scope ruling that still counts: not a REVOKE,
    and not voided by one. Undo (a plain decision, an enrollment, a merge, a
    rename) appends a REVOKE naming the ruling it takes back, so both rows drop
    out and the label falls back to whatever was effective before (issue #880).
    ``row`` is :class:`AdjudicationDecision` or an alias of it from the
    enclosing query; the void lookup is pinned to it and uses the partial
    ``ix_adjudication_decisions_voids`` index.
    """
    revoke = aliased(AdjudicationDecision)
    return and_(
        row.transcript_segment_id.is_(None),
        row.decision != Decision.REVOKE.value,
        ~(
            select(1)
            .where(
                # Same run as the ruling, as effective_decisions scopes its
                # voids: it also keeps the planner on a per-run lookup instead
                # of an anti-join over every REVOKE in the ledger.
                revoke.pipeline_run_id == row.pipeline_run_id,
                revoke.voids_decision_id == row.id,
                revoke.decision == Decision.REVOKE.value,
            )
            .correlate(row)
            .exists()
        ),
    )


def effective_label_ruling(row: type[AdjudicationDecision]) -> ColumnElement[bool]:
    """True when ``row`` is THE effective ruling of its own (run, label).

    The per-row SQL form of :func:`effective_decisions` for a query that walks
    ledger rows directly instead of one run's labels: an undone ruling (and its
    REVOKE) never matches, and neither does one a newer active ruling of the
    same label superseded. Label scope only.
    """
    return _effective_label_ruling(row.pipeline_run_id, row.diarization_label, row)


def _effective_label_ruling(
    run_id: RunIdRef,
    label: ColumnExpressionArgument[str],
    row: type[AdjudicationDecision],
) -> ColumnElement[bool]:
    """True when ``row`` is THE effective ruling of (run, label).

    It is active (:func:`active_label_ruling`) and no other active label-scope
    ruling of the same label is newer, "newer" being the exact
    ``(created_at DESC, id DESC)`` order :func:`effective_decisions` reduces by.
    ``row`` must be bound to the run and label by the caller.
    """
    newer = aliased(AdjudicationDecision)
    return and_(
        active_label_ruling(row),
        ~(
            select(1)
            .where(
                newer.pipeline_run_id == run_id,
                newer.diarization_label == label,
                active_label_ruling(newer),
                or_(
                    newer.created_at > row.created_at,
                    and_(newer.created_at == row.created_at, newer.id > row.id),
                ),
            )
            # Pin every outer level: the run/turn (as _label_unresolved warns)
            # AND the candidate row, or SQLAlchemy folds adjudication_decisions
            # back into this FROM and the newest-row guard collapses.
            .correlate(PipelineRun, DiarizationTurn, row)
            .exists()
        ),
    )


def _label_unresolved(
    run_id: RunIdRef, label: ColumnExpressionArgument[str]
) -> ColumnElement[bool]:
    """SQL mirror of ``label_states``' resolved/unresolved binary for one label.

    A (run, label) is UNRESOLVED when it has neither an active decision nor a
    grounded cosine proposal. *Any* active decision kind (assign/exclude/
    unknown/auto_enroll) resolves the label, so the newest-wins precedence is
    irrelevant to this binary -- presence of a single active row is enough.
    "Active" is :func:`active_label_ruling`: REVOKE rows and the rulings they
    void are ignored, exactly as :func:`effective_decisions` drops them, so an
    undone decision reopens the label here too (issue #880). Kept beside the
    Python resolver so the two definitions move together.

    This predicate covers label-resolution only (gate-independent). For queue
    membership and surface filtering use ``review_needed_label_exists`` /
    ``review_needed_label_count`` which OR in confirmable auto-enrolled labels
    (issue #472).
    """
    # Explicit multi-level correlation is required: without it SQLAlchemy
    # reintroduces ``pipeline_runs`` into each inner EXISTS FROM, turning the
    # ``pipeline_run_id == run_id`` guard into a cross-run join — a decision or
    # grounding for a label on *any* run would then resolve that label on
    # *every* run. ``correlate`` pins these to the outer run + turn instead.
    has_decision = (
        select(1)
        .where(
            AdjudicationDecision.pipeline_run_id == run_id,
            AdjudicationDecision.diarization_label == label,
            # LABEL scope only (inside the helper): a segment-scope override
            # (issue #54 Phase B) rules one segment, not the label, so it must
            # NOT mark the label resolved.
            active_label_ruling(AdjudicationDecision),
        )
        .correlate(PipelineRun, DiarizationTurn)
        .exists()
    )
    has_grounded_cosine = (
        select(1)
        .where(
            SpeakerAssignment.pipeline_run_id == run_id,
            SpeakerAssignment.diarization_label == label,
            SpeakerAssignment.method == AssignmentMethod.COSINE.value,
            SpeakerAssignment.grounded.is_(True),
        )
        .correlate(PipelineRun, DiarizationTurn)
        .exists()
    )
    return and_(~has_decision, ~has_grounded_cosine)


def unresolved_label_exists(run_id: RunIdRef) -> Exists:
    """EXISTS a diarization-turn label of ``run_id`` that needs a human ruling.

    Labels are anchored in ``diarization_turns`` exactly as ``label_states``
    does — a decision or proposal whose label has no turn is not a label of the
    run and is ignored here too.
    """
    return (
        select(1)
        .where(
            DiarizationTurn.pipeline_run_id == run_id,
            _label_unresolved(run_id, DiarizationTurn.label),
        )
        .exists()
    )


def unresolved_label_count(run_id: RunIdRef) -> ScalarSelect[int]:
    """Count of distinct unresolved turn-labels for ``run_id`` (for display)."""
    return (
        select(func.count(distinct(DiarizationTurn.label)))
        .where(
            DiarizationTurn.pipeline_run_id == run_id,
            _label_unresolved(run_id, DiarizationTurn.label),
        )
        .scalar_subquery()
    )


def _unnamed_placeholder(speaker: type[Speaker]) -> ColumnElement[bool]:
    """SQL form of the placeholder rule
    (:func:`voxint.adjudication.voice_names.unnamed_placeholder_ids`): the
    speaker's stored ``is_placeholder`` (migration 0079). *speaker* is
    :class:`Speaker` or an alias of it."""
    return speaker.is_placeholder.is_(True)


def _confirmable_evidence(
    run_id: RunIdRef,
    label: ColumnExpressionArgument[str],
    gates: MatchingGates,
) -> list[ColumnElement[bool]]:
    """WHERE clauses over ``MatchCandidate`` joined to its top ``Speaker``:
    the label's evidence offers a candidate the operator can one-click confirm.

    SQL mirror of ``band_for``'s ``candidate_prompt_allowed`` (accept gate
    passed, margin not ambiguous) plus the resolver's "candidate is still an
    active roster speaker" check. Shared by :func:`_confirmable_auto_enroll`
    and :func:`_label_too_little_speech` so the two can never drift.

    The candidate follows a merge to its target, as the resolver's
    ``canonical()`` does, and that target must be active (not archived, not
    merged). One hop only: merge writes collapse chains to depth 1
    (:mod:`voxint.speakers.roster`).
    """
    top = aliased(Speaker)
    target = aliased(Speaker)
    active_candidate = (
        select(1)
        .select_from(top)
        .join(target, target.id == func.coalesce(top.merged_into_id, top.id))
        .where(
            top.id == MatchCandidate.top_speaker_id,
            target.deleted_at.is_(None),
            target.merged_into_id.is_(None),
        )
        .correlate_except(top, target)
        .exists()
    )
    return [
        MatchCandidate.pipeline_run_id == run_id,
        MatchCandidate.diarization_label == label,
        MatchCandidate.similarity.is_not(None),
        MatchCandidate.vote_agreement.is_not(None),
        MatchCandidate.similarity >= gates.min_cosine,
        or_(
            MatchCandidate.margin >= gates.min_margin,
            and_(
                MatchCandidate.margin.is_(None),
                MatchCandidate.roster_size == 1,
            ),
        ),
        MatchCandidate.vote_agreement >= gates.min_vote_agreement,
        MatchCandidate.eligible_turns >= gates.min_turns,
        MatchCandidate.eligible_seconds >= gates.min_seconds,
        or_(
            MatchCandidate.margin.is_(None),
            MatchCandidate.margin >= gates.grounded_min_margin,
        ),
        active_candidate,
    ]


def _confirmable_auto_enroll(
    run_id: RunIdRef,
    label: ColumnExpressionArgument[str],
    gates: MatchingGates,
) -> ColumnElement[bool]:
    """Whether a label's effective auto-enroll has acceptable active evidence.

    The candidate follows one merge hop to an active target
    (:func:`_confirmable_evidence`); Python follows any chain, but merge
    writes keep chains at depth 1.

    REVOKE rows are handled exactly as in Python: the auto-enroll must be the
    effective ruling (:func:`_effective_label_ruling`), which ignores REVOKE
    rows and every ruling they void. Undoing the operator's Confirm therefore
    brings the confirmable auto-enroll back into the count, and a voided
    auto-enroll leaves the label unresolved instead. Until issue #880 this
    predicate and ``_label_unresolved`` counted REVOKE rows as decisions, so
    every Undo filed the voice as reviewed on Media and Runs.
    """
    return (
        select(1)
        .select_from(AdjudicationDecision)
        .join(
            MatchCandidate,
            and_(
                MatchCandidate.pipeline_run_id == run_id,
                MatchCandidate.diarization_label == label,
            ),
        )
        .where(
            AdjudicationDecision.pipeline_run_id == run_id,
            AdjudicationDecision.diarization_label == label,
            AdjudicationDecision.decision == Decision.AUTO_ENROLL.value,
            _effective_label_ruling(run_id, label, AdjudicationDecision),
            *_confirmable_evidence(run_id, label, gates),
            ~_matches_itself(),
        )
        .correlate(PipelineRun, DiarizationTurn)
        .exists()
    )


def _auto_enroll_operator() -> str:
    # Imported here: the auto-enroll pass imports this module.
    from voxint.speakers.auto_enroll import OPERATOR

    return OPERATOR


def _matches_itself() -> Exists:
    """An auto-saved label's candidate is the unnamed ``Voice N`` its own
    auto-enrollment created: correlated to the enclosing
    ``AdjudicationDecision`` (its auto-enroll row) and ``MatchCandidate``.
    Both sides follow one merge hop, as :func:`_confirmable_evidence` does.
    Once that voice has samples from other recordings, the matcher can rank
    it first for its own label; "possibly Voice 3" on a voice saved as
    Voice 3 asks nothing. SQL mirror of the
    check in :func:`_build_label_states`."""
    saved = aliased(Speaker)
    top = aliased(Speaker)
    own = aliased(Speaker)
    return (
        select(1)
        .select_from(saved)
        .join(own, own.id == func.coalesce(saved.merged_into_id, saved.id))
        .join(top, func.coalesce(top.merged_into_id, top.id) == own.id)
        .where(
            saved.id == AdjudicationDecision.speaker_id,
            # This auto-enroll row created the voice (voice_names'
            # auto_created_decisions rule): a recording auto-enrollment only
            # linked to an existing unnamed voice still asks whether it is
            # that voice.
            AdjudicationDecision.operator == _auto_enroll_operator(),
            saved.created_at == AdjudicationDecision.created_at,
            top.id == MatchCandidate.top_speaker_id,
            _unnamed_placeholder(own),
        )
        .correlate_except(saved, top, own)
        .exists()
    )


# The matcher's reasons for "too little speech to compare" (issue #872): the
# editor files an unresolved voice with one of these, no confirmable candidate
# and no line of its own under "Too little speech to identify" (#901).
TOO_LITTLE_SPEECH_REASONS: frozenset[str] = frozenset(
    {REASON_TOO_FEW_TURNS, REASON_TOO_LITTLE_SPEECH, REASON_NO_ELIGIBLE_TURNS}
)


def _range_override_active(
    run_id: RunIdRef,
    segment: type[TranscriptSegment],
    start: ColumnExpressionArgument[int],
    end: ColumnExpressionArgument[int],
) -> ColumnElement[bool]:
    """EXISTS an active override for exactly ``segment``'s ``[start, end)``.

    SQL mirror of
    :func:`_active_overrides` over :func:`word_range_states` rows: the newest
    row of the scope is an ``assign`` with a speaker.
    """
    ruling = aliased(AdjudicationDecision)
    return (
        select(1)
        .where(
            ruling.pipeline_run_id == run_id,
            ruling.transcript_segment_id == segment.id,
            ruling.start_word_index == start,
            ruling.end_word_index == end,
            ruling.decision == Decision.ASSIGN.value,
            ruling.speaker_id.is_not(None),
            newest_in_scope(ruling),
        )
        # correlate_except: the piece bounds may name an outer cut alias,
        # which plain correlate() would pull into this FROM as a cross join.
        .correlate_except(ruling)
        .exists()
    )


# Every character Python's ``str.strip()`` trims (``str.isspace()``), for
# ``btrim``, which trims only spaces by default. The SQL and Python
# splittability checks must agree on outer whitespace (#901).
_STRIP_CHARS = "".join(chr(c) for c in range(0x110000) if chr(c).isspace())


def _label_follows_a_line(
    run_id: RunIdRef, label: ColumnExpressionArgument[str]
) -> ColumnElement[bool]:
    """SQL mirror of :func:`labels_lines_follow` for one label.

    True when a transcript line or split piece of the run is diarized under
    ``label`` and has no active speaker override of its own (no whole-segment
    assign, and for a split piece no word-range assign either), so the editor
    shows that line under this voice. Pieces are the parent's words cut at its
    active cuts that fall inside ``(0, word_count)``, exactly as
    :func:`~voxint.adjudication.splits.derive_children` cuts them.

    ``derive_children`` renders a parent whole when it is not splittable
    (:func:`~voxint.adjudication.splits.splittable_words`). A restart from
    enhance rewrites ``enhanced_text`` and ``correction_trace`` in place and
    keeps the cuts, so SQL repeats those two checks: a fired correction rule
    (a non-empty ``entries`` array), or an ``enhanced_text`` that differs from
    ``raw_text`` beyond outer whitespace, renders the line whole. The
    structural checks on ``words`` against ``raw_text`` stay a documented
    approximation: no restart rewrites either column, and the split writer
    refuses cuts when they fail. So is a piece's voice: SQL credits an unruled
    piece to its line's label, where Python credits it to the label holding
    most of its words' time (#935).
    """
    seg = aliased(TranscriptSegment)
    word_count = func.jsonb_array_length(seg.words)

    def cut_alias() -> type[SegmentSplitBoundary]:
        return aliased(SegmentSplitBoundary)

    def valid_cut(cut: type[SegmentSplitBoundary]) -> ColumnElement[bool]:
        return and_(
            cut.parent_segment_id == seg.id,
            cut.joined_at.is_(None),
            cut.word_index > 0,
            cut.word_index < word_count,
        )

    def piece_end(start: ColumnExpressionArgument[int]) -> ColumnElement[int]:
        later = cut_alias()
        return func.coalesce(
            select(func.min(later.word_index))
            .where(valid_cut(later), later.word_index > start)
            .correlate_except(later)
            .scalar_subquery(),
            word_count,
        )

    whole_override = aliased(AdjudicationDecision)
    has_whole_override = (
        select(1)
        .where(
            whole_override.pipeline_run_id == run_id,
            whole_override.transcript_segment_id == seg.id,
            whole_override.start_word_index.is_(None),
            whole_override.decision == Decision.ASSIGN.value,
            whole_override.speaker_id.is_not(None),
            newest_in_scope(whole_override),
        )
        .correlate_except(whole_override)
        .exists()
    )
    any_cut = cut_alias()
    entries = seg.correction_trace["entries"]
    # As ``trace_has_entries``: only an object whose ``entries`` is a non-empty
    # array counts. CASE keeps ``jsonb_array_length`` off non-arrays (AND does
    # not short-circuit in SQL) and coalesce turns a NULL trace into false.
    rule_fired = func.coalesce(
        case(
            (
                and_(
                    func.jsonb_typeof(seg.correction_trace) == "object",
                    func.jsonb_typeof(entries) == "array",
                ),
                func.jsonb_array_length(entries) > 0,
            ),
            else_=false(),
        ),
        false(),
    )
    reworded = and_(
        seg.enhanced_text.is_not(None),
        func.btrim(seg.enhanced_text, _STRIP_CHARS) != func.btrim(seg.raw_text, _STRIP_CHARS),
    )
    is_split = and_(
        ~rule_fired,
        ~reworded,
        select(1).where(valid_cut(any_cut)).correlate_except(any_cut).exists(),
    )
    zero = literal(0)
    first_piece_follows = ~_range_override_active(run_id, seg, zero, piece_end(zero))
    cut = cut_alias()
    later_piece_follows = (
        select(1)
        .where(
            valid_cut(cut),
            ~_range_override_active(run_id, seg, cut.word_index, piece_end(cut.word_index)),
        )
        .correlate_except(cut)
        .exists()
    )
    return (
        select(1)
        .where(
            seg.pipeline_run_id == run_id,
            seg.diarization_label == label,
            ~has_whole_override,
            or_(
                seg.words.is_(None),
                ~is_split,
                first_piece_follows,
                later_piece_follows,
            ),
        )
        .correlate(PipelineRun, DiarizationTurn)
        .exists()
    )


def _label_too_little_speech(
    run_id: RunIdRef,
    label: ColumnExpressionArgument[str],
    gates: MatchingGates,
) -> ColumnElement[bool]:
    """SQL mirror of :func:`too_little_speech` for a label already unresolved.

    The label's match evidence names a too-little-speech reason and offers no
    candidate the operator could confirm (:func:`_confirmable_evidence`).
    """
    reason = (
        select(1)
        .where(
            MatchCandidate.pipeline_run_id == run_id,
            MatchCandidate.diarization_label == label,
            MatchCandidate.reason.in_(sorted(TOO_LITTLE_SPEECH_REASONS)),
        )
        .correlate(PipelineRun, DiarizationTurn)
        .exists()
    )
    confirmable = (
        select(1)
        .select_from(MatchCandidate)
        .where(*_confirmable_evidence(run_id, label, gates))
        .correlate(PipelineRun, DiarizationTurn)
        .exists()
    )
    return and_(reason, ~confirmable)


def _label_review_needed(
    run_id: RunIdRef, label: ColumnExpressionArgument[str], gates: MatchingGates
) -> ColumnElement[bool]:
    """Whether a label is unresolved or has a confirmable auto-enroll.

    An unresolved voice with too little speech to identify and no line of its
    own does not count (issue #901): the editor lists it apart, under "Too
    little speech to identify", and never asks for it. SQL mirror of
    :func:`labels_needing_ruling`.
    """
    return or_(
        and_(
            _label_unresolved(run_id, label),
            ~and_(
                _label_too_little_speech(run_id, label, gates),
                ~_label_follows_a_line(run_id, label),
            ),
        ),
        _confirmable_auto_enroll(run_id, label, gates),
    )


SplitReview: TypeAlias = Mapping[uuid.UUID, int]
"""Open-label counts decided in Python for each run with an active cut
(:func:`split_run_review_counts`)."""


def split_run_review_counts(
    session: Session, gates: MatchingGates, runs: Select[uuid.UUID]
) -> dict[uuid.UUID, int]:
    """How many labels need review, per run of ``runs`` with an active split
    line.

    A split piece is credited to the voice that speaks most of its words
    (#935), which SQL does not compute, so :func:`_label_follows_a_line`
    cannot say which voices such a run's lines show. These runs are decided
    here with :func:`labels_needing_ruling`, the editor's and the queue's own
    rule; :func:`review_needed_label_count` and
    :func:`review_needed_label_exists` read the result for them and their SQL
    for every other run, so the library badge, its filters and the queue
    agree.

    ``runs`` selects the run ids the caller's page can show or its review
    filter must decide: a run outside it reads the SQL mirror, so it must
    hold every run whose count reaches the output. Its split runs resolve
    together (:func:`label_states_for_runs`,
    :func:`labels_needing_ruling_for_runs`), so the query count depends on
    neither how many split runs it holds nor how many lie outside it.
    """
    run_ids = session.scalars(
        select(distinct(SegmentSplitBoundary.pipeline_run_id)).where(
            SegmentSplitBoundary.joined_at.is_(None),
            SegmentSplitBoundary.pipeline_run_id.in_(runs.scalar_subquery()),
        )
    ).all()
    if not run_ids:
        return {}
    states = label_states_for_runs(session, run_ids, gates=gates)
    needing = labels_needing_ruling_for_runs(session, states)
    return {run_id: len(needing[run_id]) for run_id in run_ids}


def _sql_review_needed_exists(run_id: RunIdRef, gates: MatchingGates) -> Exists:
    return (
        select(1)
        .where(
            DiarizationTurn.pipeline_run_id == run_id,
            _label_review_needed(run_id, DiarizationTurn.label, gates),
        )
        .exists()
    )


def _sql_review_needed_count(run_id: RunIdRef, gates: MatchingGates) -> ColumnElement[int | None]:
    count: ScalarSelect[int] = (
        select(func.count(distinct(DiarizationTurn.label)))
        .where(
            DiarizationTurn.pipeline_run_id == run_id,
            _label_review_needed(run_id, DiarizationTurn.label, gates),
        )
        .scalar_subquery()
    )
    return cast(ColumnElement[int | None], count)


def review_needed_label_exists(
    run_id: RunIdRef, gates: MatchingGates, split: SplitReview
) -> ColumnElement[bool]:
    """Whether a diarization-turn label of ``run_id`` needs review: ``split``'s
    count for a run with a split line, else the SQL mirror."""
    if isinstance(run_id, uuid.UUID):
        if run_id in split:
            return literal(split[run_id] > 0)
        return _sql_review_needed_exists(run_id, gates)
    if not split:
        return _sql_review_needed_exists(run_id, gates)
    column = cast(ColumnElement[uuid.UUID], run_id)
    return or_(
        column.in_([rid for rid, count in split.items() if count > 0]),
        and_(column.not_in(list(split)), _sql_review_needed_exists(run_id, gates)),
    )


def review_needed_label_count(
    run_id: RunIdRef, gates: MatchingGates, split: SplitReview
) -> ColumnElement[int | None]:
    """Count of distinct turn-labels for ``run_id`` that need review:
    ``split``'s count for a run with a split line, else the SQL mirror."""
    if isinstance(run_id, uuid.UUID):
        if run_id in split:
            return literal(split[run_id])
        return _sql_review_needed_count(run_id, gates)
    if not split:
        return _sql_review_needed_count(run_id, gates)
    column = cast(ColumnElement[uuid.UUID], run_id)
    return case(
        (column.in_(list(split)), case(dict(split), value=column, else_=0)),
        else_=_sql_review_needed_count(run_id, gates),
    )


def speaker_attributed_exists(run_id: RunIdRef, speaker_ids: Collection[uuid.UUID]) -> Exists:
    """EXISTS a turn label of ``run_id`` whose effective attribution is in the set.

    SQL mirror of ``label_states``' attribution branch, kept beside
    ``_label_unresolved`` so the definitions move together. Unlike that binary,
    newest-decision-wins matters here: an ``assign`` superseded by a newer
    ``exclude``/``unknown``/re-``assign`` must not match, so the decision
    branch demands the effective row — no strictly newer ledger row exists,
    "newer" being the exact ``(created_at DESC, id DESC)`` tuple order
    ``effective_decisions`` uses. The cosine branch counts only when NO
    active decision of any kind exists (any decision suppresses machine
    evidence) and the proposal is grounded. Both branches ignore REVOKE rows
    and the rulings they void (:func:`active_label_ruling`), so an undone
    assign stops matching (issue #880).

    ``speaker_ids`` must be pre-expanded through the merge map
    (``roster.alias_ids``): ledger rows keep merged sources' ids, so matching
    the stored id against the expanded set is equivalent to comparing
    canonicalized identities. Labels are anchored in ``diarization_turns``
    exactly as ``label_states`` does.
    """
    ids = list(speaker_ids)
    effective_assign = (
        select(1)
        .where(
            AdjudicationDecision.pipeline_run_id == run_id,
            AdjudicationDecision.diarization_label == DiarizationTurn.label,
            AdjudicationDecision.decision.in_([Decision.ASSIGN.value, Decision.AUTO_ENROLL.value]),
            AdjudicationDecision.speaker_id.in_(ids),
            # LABEL scope only (issue #54 Phase B), enforced inside the helper:
            # speaker search stays a label-grain fact. Segment-scope overrides
            # are deliberately not surfaced here (documented v1 limitation), and
            # a segment INHERIT must not appear to "supersede" a label assign.
            _effective_label_ruling(run_id, DiarizationTurn.label, AdjudicationDecision),
        )
        .correlate(PipelineRun, DiarizationTurn)
        .exists()
    )
    has_decision = (
        select(1)
        .where(
            AdjudicationDecision.pipeline_run_id == run_id,
            AdjudicationDecision.diarization_label == DiarizationTurn.label,
            active_label_ruling(AdjudicationDecision),
        )
        .correlate(PipelineRun, DiarizationTurn)
        .exists()
    )
    grounded_cosine_in_set = (
        select(1)
        .where(
            SpeakerAssignment.pipeline_run_id == run_id,
            SpeakerAssignment.diarization_label == DiarizationTurn.label,
            SpeakerAssignment.method == AssignmentMethod.COSINE.value,
            SpeakerAssignment.grounded.is_(True),
            SpeakerAssignment.speaker_id.in_(ids),
        )
        .correlate(PipelineRun, DiarizationTurn)
        .exists()
    )
    return (
        select(1)
        .where(
            DiarizationTurn.pipeline_run_id == run_id,
            or_(effective_assign, and_(~has_decision, grounded_cosine_in_set)),
        )
        .exists()
    )


def label_count(run_id: RunIdRef) -> ScalarSelect[int]:
    """Count of distinct diarization-turn labels for ``run_id`` (for display)."""
    return (
        select(func.count(distinct(DiarizationTurn.label)))
        .where(DiarizationTurn.pipeline_run_id == run_id)
        .scalar_subquery()
    )


class Resolution(enum.StrEnum):
    """How a label's attribution was settled — or that it wasn't."""

    HUMAN_ASSIGN = "human_assign"
    HUMAN_EXCLUDE = "human_exclude"
    HUMAN_UNKNOWN = "human_unknown"
    GROUNDED_COSINE = "grounded_cosine"
    AUTO_ENROLL = "auto_enroll"
    UNRESOLVED = "unresolved"


@dataclass(frozen=True)
class LabelState:
    """Everything the workbench and exports need to know about one label."""

    label: str
    turn_count: int
    total_seconds: float
    resolution: Resolution
    speaker_id: uuid.UUID | None
    speaker_name: str | None
    # Machine evidence, shown as context regardless of resolution.
    cosine_speaker_id: uuid.UUID | None
    cosine_speaker_name: str | None
    cosine_confidence: float | None
    cosine_grounded: bool
    llm_hint_name: str | None
    effective_decision: AdjudicationDecision | None
    # Policy band (#114): which confidence tier this label falls in.
    band: "MatchBand | None" = None
    band_reason: str | None = None
    candidate_prompt_allowed: bool = True
    # The policy's candidate (#115): the speaker a Confirm would assign. Comes
    # from match_candidates.top_speaker_id, so it survives a gate change that
    # reclassifies a formerly rejected row (which has no speaker_assignments).
    candidate_speaker_id: uuid.UUID | None = None
    candidate_speaker_name: str | None = None
    # Raw match evidence from match_candidates (#114/#115).
    match_decision: str | None = None
    match_reason: str | None = None
    match_similarity: float | None = None
    match_margin: float | None = None
    match_vote_agreement: float | None = None
    match_eligible_seconds: float = 0.0


def too_little_speech(state: LabelState) -> bool:
    """True for an unresolved voice the matcher had too little speech to compare.

    Its match reason is one of :data:`TOO_LITTLE_SPEECH_REASONS` and it offers
    no candidate to confirm. The editor files such a voice under "Too little
    speech to identify" unless a line shows it (``groupOf`` in the frontend's
    ``speaker-bands.ts``, issue #872).
    """
    return (
        state.resolution is Resolution.UNRESOLVED
        and state.match_reason in TOO_LITTLE_SPEECH_REASONS
        and not (state.candidate_speaker_id is not None and state.candidate_prompt_allowed)
    )


def needs_ruling(state: LabelState, *, follows_a_line: bool) -> bool:
    """True when the operator still has an open question on this label.

    Covers two cases: a truly unresolved label (no decision, no grounded
    cosine) AND a confirmable auto-enrolled label whose live evidence yields
    a candidate the operator can confirm with one click (issue #472).

    An unresolved voice with too little speech to identify
    (:func:`too_little_speech`) needs no ruling unless a line follows it
    (``follows_a_line``, see :func:`labels_lines_follow`): the editor lists it
    apart and never asks for it, so it does not keep a recording in the queue
    (issue #901).
    """
    if state.resolution is Resolution.UNRESOLVED:
        return follows_a_line or not too_little_speech(state)
    return (
        state.resolution is Resolution.AUTO_ENROLL
        and state.candidate_speaker_id is not None
        and state.candidate_prompt_allowed
    )


def labels_lines_follow(
    session: Session,
    run_id: uuid.UUID,
    labels: Collection[str],
    *,
    states: Sequence[LabelState] | None = None,
) -> set[str]:
    """Which of ``labels`` a transcript line or split piece of the run shows as
    its voice.

    A line follows its diarization label unless it has an active speaker
    override: a whole-segment assign, or for a split piece its own word-range
    assign. An unruled split piece follows its own voice (#935,
    :func:`~voxint.adjudication.piece_voice.piece_labels`), which may be a
    label no whole line carries. The same rule as the editor's ``lineOwners``
    for a voice with no speaker yet, over the same walk as
    :func:`walk_attributions` (split pieces from :func:`derive_children`; a
    parent that derives fewer than two pieces shows whole). ``states`` is the
    run's :func:`label_states` (loaded when not given and a split line needs
    a vote).

    :func:`_label_follows_a_line` is the SQL mirror. It still credits a split
    piece to its line's label: the word vote is not mirrored in SQL, so the
    library's "needs review" filter can disagree with the editor for a voice
    with too little speech that owns only a piece of another voice's line.

    The segments of ``labels`` and the run's split segments, their
    segment-scope rulings and active cuts, and the turns when a split line is
    present. An override is active when the newest ruling of its exact scope
    is an ``assign`` with a speaker, the reduction :func:`segment_states` and
    :func:`word_range_states` share (:func:`_active_overrides`); only its
    presence matters here.
    """
    return _labels_lines_follow_for_runs(session, {run_id: labels}, {run_id: states})[run_id]


def _labels_lines_follow_for_runs(
    session: Session,
    labels_by_run: Mapping[uuid.UUID, Collection[str]],
    states_by_run: Mapping[uuid.UUID, Sequence[LabelState] | None],
) -> dict[uuid.UUID, set[str]]:
    """:func:`labels_lines_follow` for many runs at once, keyed by run: the
    same reads for all the runs together, so the query count does not grow
    with the number of runs. A run whose ``states_by_run`` entry is None has
    its :func:`label_states` loaded when a split line needs a vote."""
    # Imported here: piece_voice reads this module's LabelState.
    from voxint.adjudication.piece_voice import piece_labels, turn_lookups_for_runs

    followed: dict[uuid.UUID, set[str]] = {run_id: set() for run_id in labels_by_run}
    wanted = {run_id: set(labels) for run_id, labels in labels_by_run.items() if labels}
    if not wanted:
        return followed
    run_ids = list(wanted)
    split_ids = select(SegmentSplitBoundary.parent_segment_id).where(
        SegmentSplitBoundary.pipeline_run_id.in_(run_ids),
        SegmentSplitBoundary.joined_at.is_(None),
    )
    # Each run's own labels, and its split lines. A segment another run's
    # labels name is read too, then skipped below.
    all_labels = sorted(set().union(*wanted.values()))
    segments = [
        segment
        for segment in session.execute(
            select(TranscriptSegment).where(
                TranscriptSegment.pipeline_run_id.in_(run_ids),
                or_(
                    TranscriptSegment.diarization_label.in_(all_labels),
                    TranscriptSegment.id.in_(split_ids),
                ),
            )
        )
        .scalars()
        .all()
    ]
    if not segments:
        return followed
    segment_ids = [segment.id for segment in segments]
    rulings = session.execute(
        select(AdjudicationDecision)
        .where(
            AdjudicationDecision.pipeline_run_id.in_(run_ids),
            AdjudicationDecision.transcript_segment_id.in_(segment_ids),
        )
        .order_by(AdjudicationDecision.created_at.desc(), AdjudicationDecision.id.desc())
    ).scalars()
    newest: dict[tuple[uuid.UUID, int | None, int | None], AdjudicationDecision] = {}
    for row in rulings:
        assert row.transcript_segment_id is not None  # the query keeps segment scope
        newest.setdefault(
            (row.transcript_segment_id, row.start_word_index, row.end_word_index), row
        )
    overridden = {
        scope
        for scope, row in newest.items()
        if row.decision == Decision.ASSIGN.value and row.speaker_id is not None
    }
    cuts: dict[uuid.UUID, list[int]] = {}
    for parent_id, word_index in session.execute(
        select(SegmentSplitBoundary.parent_segment_id, SegmentSplitBoundary.word_index)
        .where(
            SegmentSplitBoundary.parent_segment_id.in_(segment_ids),
            SegmentSplitBoundary.joined_at.is_(None),
        )
        .order_by(SegmentSplitBoundary.parent_segment_id, SegmentSplitBoundary.word_index)
    ):
        cuts.setdefault(parent_id, []).append(word_index)
    pieces_by_segment = {
        segment.id: derive_children(segment, cuts[segment.id])
        for segment in segments
        if segment.id in cuts
    }
    # The unruled pieces of each split line, the ones that follow a voice.
    voting: list[tuple[TranscriptSegment, list[DerivedChild]]] = []
    for segment in segments:
        run_wanted = wanted[segment.pipeline_run_id]
        if (segment.id, None, None) in overridden:
            continue
        pieces = pieces_by_segment.get(segment.id)
        if pieces is None or len(pieces) < 2:
            if segment.diarization_label in run_wanted:
                followed[segment.pipeline_run_id].add(segment.diarization_label)
            continue
        unruled = [
            piece
            for piece in pieces
            if (segment.id, piece.word_start, piece.word_end) not in overridden
        ]
        if unruled:
            voting.append((segment, unruled))
    if not voting:
        return followed
    voting_runs = list(dict.fromkeys(segment.pipeline_run_id for segment, _ in voting))
    loaded = label_states_for_runs(
        session, [run_id for run_id in voting_runs if states_by_run.get(run_id) is None]
    )
    lookups = turn_lookups_for_runs(session, voting_runs)
    by_label: dict[uuid.UUID, dict[str, LabelState]] = {}
    for run_id in voting_runs:
        rows = states_by_run.get(run_id)
        by_label[run_id] = {
            state.label: state for state in (rows if rows is not None else loaded[run_id])
        }
    for segment, unruled in voting:
        run_id = segment.pipeline_run_id
        for voice in piece_labels(segment, unruled, lookups[run_id], by_label[run_id]):
            if voice in wanted[run_id]:
                followed[run_id].add(voice)
    return followed


def labels_needing_ruling(
    session: Session, run_id: uuid.UUID, states: Sequence[LabelState]
) -> list[LabelState]:
    """The run's labels that :func:`needs_ruling`, ``states`` being its
    :func:`label_states`. Reads the transcript only for voices with too little
    speech to identify, the one case where their lines matter."""
    return labels_needing_ruling_for_runs(session, {run_id: states})[run_id]


def labels_needing_ruling_for_runs(
    session: Session, states_by_run: Mapping[uuid.UUID, Sequence[LabelState]]
) -> dict[uuid.UUID, list[LabelState]]:
    """:func:`labels_needing_ruling` for many runs at once, keyed by run, with
    one set of transcript reads for all of them."""
    followed = _labels_lines_follow_for_runs(
        session,
        {
            run_id: [state.label for state in states if too_little_speech(state)]
            for run_id, states in states_by_run.items()
        },
        states_by_run,
    )
    return {
        run_id: [
            state
            for state in states
            if needs_ruling(state, follows_a_line=state.label in followed[run_id])
        ]
        for run_id, states in states_by_run.items()
    }


def effective_decisions(session: Session, run_id: uuid.UUID) -> dict[str, AdjudicationDecision]:
    """Newest active LABEL-scope ledger row per label.

    REVOKE rows are compensating metadata rather than resolutions. A REVOKE and
    the decision it names are both omitted before newest-wins reduction.

    Segment-scope rows (issue #54 Phase B) are excluded here — GROUND ZERO: this
    feeds ``label_states``, and a newer segment override would otherwise poison a
    whole label's resolution. Segment overrides resolve separately, in
    :func:`segment_states`.
    """
    revoked_ids = (
        select(AdjudicationDecision.voids_decision_id)
        .where(
            AdjudicationDecision.pipeline_run_id == run_id,
            AdjudicationDecision.decision == Decision.REVOKE.value,
            AdjudicationDecision.voids_decision_id.is_not(None),
        )
        .scalar_subquery()
    )
    rows = session.execute(
        select(AdjudicationDecision)
        .where(
            AdjudicationDecision.pipeline_run_id == run_id,
            AdjudicationDecision.transcript_segment_id.is_(None),
            AdjudicationDecision.decision != Decision.REVOKE.value,
            AdjudicationDecision.id.not_in(revoked_ids),
        )
        .order_by(
            AdjudicationDecision.diarization_label,
            AdjudicationDecision.created_at.desc(),
            AdjudicationDecision.id.desc(),
        )
    ).scalars()
    effective: dict[str, AdjudicationDecision] = {}
    for row in rows:
        effective.setdefault(row.diarization_label, row)
    return effective


def review_states(session: Session, run_id: uuid.UUID) -> dict[uuid.UUID, SegmentReviewState]:
    """Per-segment operator review state (verified mark + corrected text) for a
    run, keyed by ``transcript_segment_id``. One indexed batch load (no N+1) —
    the overlay the transcript resolver folds over segments (issues #53/#58),
    exactly as :func:`segment_states` folds attribution overrides."""
    rows = session.execute(
        select(SegmentReviewState).where(SegmentReviewState.pipeline_run_id == run_id)
    ).scalars()
    return {row.transcript_segment_id: row for row in rows}


@dataclass(frozen=True)
class SegmentOverride:
    """An active per-segment attribution override (issue #54 Phase B).

    Segment scope carries only ``assign`` (a per-segment speaker) and ``inherit``
    (reset to the label's resolution). Only an *active* override — one whose
    newest segment-scope row is an ``assign`` — becomes a ``SegmentOverride``; a
    newest ``inherit`` (or no row) means the segment simply follows its label, so
    it has no entry here. ``speaker_id`` is canonicalized through merge
    tombstones exactly as ``label_states`` does.
    """

    speaker_id: uuid.UUID
    speaker_name: str | None
    decision: AdjudicationDecision


def segment_states(session: Session, run_id: uuid.UUID) -> dict[uuid.UUID, SegmentOverride]:
    """Active per-segment overrides for a run, keyed by ``transcript_segment_id``.

    One indexed batch load (no N+1). Newest segment-scope row wins per segment;
    an ``inherit`` newest means no active override (the segment follows its
    label), so it is omitted. Speaker ids canonicalize through the same merge map
    the label resolver uses, so the two scopes can never disagree on identity.

    Whole-segment scope only: a row with a word-range (issue #59 slice 3) is a
    finer sub-segment override handled by :func:`word_range_states`, so it is
    excluded here (``start_word_index IS NULL``) — the two grains never mix.
    """
    rows = session.execute(
        select(AdjudicationDecision)
        .where(
            AdjudicationDecision.pipeline_run_id == run_id,
            AdjudicationDecision.transcript_segment_id.is_not(None),
            AdjudicationDecision.start_word_index.is_(None),
        )
        .order_by(
            AdjudicationDecision.transcript_segment_id,
            AdjudicationDecision.created_at.desc(),
            AdjudicationDecision.id.desc(),
        )
    ).scalars()
    newest: dict[uuid.UUID, AdjudicationDecision] = {}
    for row in rows:
        assert row.transcript_segment_id is not None
        newest.setdefault(row.transcript_segment_id, row)
    return _active_overrides(session, newest)


# A word-range scope key: the immutable parent segment id plus a half-open
# ``[start, end)`` word interval (issue #59 slice 3). Keyed on the parent id and
# offsets — never a disposable split-boundary row — so it survives re-split.
WordRangeKey: TypeAlias = "tuple[uuid.UUID, int, int]"


def word_range_states(session: Session, run_id: uuid.UUID) -> dict[WordRangeKey, SegmentOverride]:
    """Active per-word-range overrides for a run, keyed by ``(segment_id, start,
    end)`` (issue #59 slice 3 — sub-segment reassignment).

    The finer-grain sibling of :func:`segment_states`: one indexed batch load (no
    N+1), newest row wins per exact range, a newest ``inherit`` removes the
    override (the range follows its whole-segment/label resolution again). Only
    rows carrying a range (``start_word_index IS NOT NULL``) are considered, so
    whole-segment overrides never leak in. Speaker ids canonicalize through the
    same merge map, so no scope can disagree on identity.
    """
    rows = session.execute(
        select(AdjudicationDecision)
        .where(
            AdjudicationDecision.pipeline_run_id == run_id,
            # A ranged row always carries a segment (the DB CHECK enforces it);
            # asserting it here too — as segment_states does — keeps the key
            # non-null and defends the reduction against any future CHECK relaxation.
            AdjudicationDecision.transcript_segment_id.is_not(None),
            AdjudicationDecision.start_word_index.is_not(None),
        )
        .order_by(
            AdjudicationDecision.transcript_segment_id,
            AdjudicationDecision.start_word_index,
            AdjudicationDecision.end_word_index,
            AdjudicationDecision.created_at.desc(),
            AdjudicationDecision.id.desc(),
        )
    ).scalars()
    newest: dict[WordRangeKey, AdjudicationDecision] = {}
    for row in rows:
        assert (
            row.transcript_segment_id is not None
            and row.start_word_index is not None
            and row.end_word_index is not None
        )
        key = (row.transcript_segment_id, row.start_word_index, row.end_word_index)
        newest.setdefault(key, row)
    return _active_overrides(session, newest)


def newest_in_scope(ruling: type[AdjudicationDecision]) -> ColumnElement[bool]:
    """SQL mirror of the newest-wins reduction in :func:`segment_states` and
    :func:`word_range_states`: true when no later row shares ``ruling``'s exact
    scope (run, segment, word range), ordered ``created_at`` then ``id``.

    ``ruling`` is an alias of :class:`AdjudicationDecision` from the enclosing
    query. Like those resolvers it does not consult voids, so callers that must
    skip voided rows filter the candidate separately. A newest row is not always
    rendered: a word range that no longer matches a current split child stays
    newest and would apply again if that boundary returned.
    """
    newer = aliased(AdjudicationDecision)
    return ~(
        select(1)
        .where(
            newer.pipeline_run_id == ruling.pipeline_run_id,
            newer.transcript_segment_id == ruling.transcript_segment_id,
            newer.start_word_index.is_not_distinct_from(ruling.start_word_index),
            newer.end_word_index.is_not_distinct_from(ruling.end_word_index),
            or_(
                newer.created_at > ruling.created_at,
                and_(newer.created_at == ruling.created_at, newer.id > ruling.id),
            ),
        )
        .exists()
    )


def _active_overrides(
    session: Session, newest: dict[_K, AdjudicationDecision]
) -> dict[_K, SegmentOverride]:
    """Reduce newest-per-scope rows to active :class:`SegmentOverride`\\ s.

    Shared by :func:`segment_states` and :func:`word_range_states`: keep only the
    scopes whose newest row is an ``assign`` with a speaker (a newest ``inherit``
    drops out — the scope follows its coarser resolution), canonicalize speaker
    ids through merge tombstones, and batch-load display names in one query. The
    key type is opaque (segment id, or a word-range tuple), so both grains reuse
    this identical reduction and can never disagree on identity."""
    tombstones = merge_map(session)
    active: dict[_K, AdjudicationDecision] = {
        key: row
        for key, row in newest.items()
        if row.decision == Decision.ASSIGN.value and row.speaker_id is not None
    }
    speaker_ids = {
        canonicalize(row.speaker_id, tombstones)
        for row in active.values()
        if row.speaker_id is not None
    }
    speaker_ids.discard(None)
    names: dict[uuid.UUID, str] = (
        {
            sid: name
            for sid, name in session.execute(
                select(Speaker.id, Speaker.display_name).where(Speaker.id.in_(speaker_ids))
            )
        }
        if speaker_ids
        else {}
    )
    result: dict[_K, SegmentOverride] = {}
    for key, row in active.items():
        assert row.speaker_id is not None  # active rows are assigns; narrows for mypy
        canonical = canonicalize(row.speaker_id, tombstones)
        result[key] = SegmentOverride(
            speaker_id=canonical,
            speaker_name=names.get(canonical),
            decision=row,
        )
    return result


def label_states(
    session: Session,
    run_id: uuid.UUID,
    gates: MatchingGates | None = None,
) -> list[LabelState]:
    """Resolve every diarization label of a run, in label order.

    When *gates* is provided, each label is classified into a
    :class:`~voxint.speakers.policy.MatchBand` (auto-attribute / review /
    abstain) using the recorded ``match_candidates`` evidence. The band is
    ``None`` for human-decided labels.
    """
    turn_stats = session.execute(
        select(
            DiarizationTurn.label,
            func.count().label("turns"),
            func.sum(DiarizationTurn.end_seconds - DiarizationTurn.start_seconds),
        )
        .where(DiarizationTurn.pipeline_run_id == run_id)
        .group_by(DiarizationTurn.label)
        .order_by(DiarizationTurn.label)
    ).all()
    proposals = (
        session.execute(
            select(SpeakerAssignment).where(SpeakerAssignment.pipeline_run_id == run_id)
        )
        .scalars()
        .all()
    )
    cosine_by_label = {
        p.diarization_label: p for p in proposals if p.method == AssignmentMethod.COSINE.value
    }
    hint_by_label = {
        p.diarization_label: p for p in proposals if p.method == AssignmentMethod.LLM_HINT.value
    }
    decisions = effective_decisions(session, run_id)

    # Match evidence (#114): one row per label with the full matcher decision.
    mc_rows = (
        session.execute(select(MatchCandidate).where(MatchCandidate.pipeline_run_id == run_id))
        .scalars()
        .all()
    )
    mc_by_label: dict[str, MatchCandidate] = {mc.diarization_label: mc for mc in mc_rows}

    # Merged speakers canonicalize at read time: an old ledger assign(B) renders
    # as B's merge target. The ledger row itself (effective_decision) stays the
    # immutable historical reference — canonicalization is presentation.
    tombstones = merge_map(session)

    def canonical(speaker_id: uuid.UUID | None) -> uuid.UUID | None:
        return canonicalize(speaker_id, tombstones) if speaker_id else None

    speaker_ids = (
        {canonical(p.speaker_id) for p in cosine_by_label.values() if p.speaker_id}
        | {canonical(d.speaker_id) for d in decisions.values() if d.speaker_id}
        # Raw too: _created_by compares the row with the speaker it created.
        | {d.speaker_id for d in decisions.values() if d.speaker_id}
        | {canonical(mc.top_speaker_id) for mc in mc_rows if mc.top_speaker_id}
    )
    speaker_ids.discard(None)
    directory = _speaker_directory(session, speaker_ids)
    return _build_label_states(
        turn_stats,
        cosine_by_label,
        hint_by_label,
        decisions,
        mc_by_label,
        tombstones,
        directory,
        gates,
    )


@dataclass
class _SpeakerDirectory:
    names: dict[uuid.UUID, str] = field(default_factory=dict)
    # Active roster identities: not archived, not merged away.
    active_ids: set[uuid.UUID] = field(default_factory=set)
    # Unnamed auto-saved ``Voice N`` placeholders (:func:`_unnamed_placeholder`).
    placeholder_ids: set[uuid.UUID] = field(default_factory=set)
    created_at: dict[uuid.UUID, datetime] = field(default_factory=dict)


def _speaker_directory(session: Session, speaker_ids: set[uuid.UUID | None]) -> _SpeakerDirectory:
    """Display names of ``speaker_ids``, which of them are active roster
    identities, and which are unnamed placeholders. One query."""
    ids = {sid for sid in speaker_ids if sid is not None}
    speaker_rows: list[Row[uuid.UUID, str, datetime | None, uuid.UUID | None, bool, datetime]] = (
        list(
            session.execute(
                select(
                    Speaker.id,
                    Speaker.display_name,
                    Speaker.deleted_at,
                    Speaker.merged_into_id,
                    _unnamed_placeholder(Speaker),
                    Speaker.created_at,
                ).where(Speaker.id.in_(ids))
            )
        )
        if ids
        else []
    )
    directory = _SpeakerDirectory()
    for sid, name, deleted_at, merged_into, placeholder, created_at in speaker_rows:
        directory.names[sid] = name
        directory.created_at[sid] = created_at
        if deleted_at is None and merged_into is None:
            directory.active_ids.add(sid)
        if placeholder:
            directory.placeholder_ids.add(sid)
    return directory


def _created_by(decision: AdjudicationDecision, directory: _SpeakerDirectory) -> bool:
    """Whether this auto-enroll row created its speaker, by the rule of
    :func:`voxint.adjudication.voice_names.auto_created_decisions`."""
    return (
        decision.decision == Decision.AUTO_ENROLL.value
        and decision.operator == _auto_enroll_operator()
        and decision.speaker_id is not None
        and directory.created_at.get(decision.speaker_id) == decision.created_at
    )


def _build_label_states(
    turn_stats: Sequence[tuple[str, int, float | None]],
    cosine_by_label: Mapping[str, SpeakerAssignment],
    hint_by_label: Mapping[str, SpeakerAssignment],
    decisions: Mapping[str, AdjudicationDecision],
    mc_by_label: Mapping[str, MatchCandidate],
    tombstones: dict[uuid.UUID, uuid.UUID],
    directory: _SpeakerDirectory,
    gates: MatchingGates | None,
) -> list[LabelState]:
    """One run's label states from its loaded rows: the reduction
    :func:`label_states` and :func:`label_states_for_runs` share, so a run
    resolves the same whichever loaded it. ``directory`` may cover more
    speakers than this run's."""
    names = directory.names
    active_ids = directory.active_ids

    def canonical(speaker_id: uuid.UUID | None) -> uuid.UUID | None:
        return canonicalize(speaker_id, tombstones) if speaker_id else None

    states: list[LabelState] = []
    for label, turns, seconds in turn_stats:
        cosine = cosine_by_label.get(label)
        hint = hint_by_label.get(label)
        decision = decisions.get(label)

        if decision is not None and decision.decision == Decision.REVOKE.value:
            decision = None  # Defensive only; effective_decisions filters these.

        speaker_id: uuid.UUID | None = None
        if decision is not None:
            if decision.decision == Decision.ASSIGN.value:
                resolution = Resolution.HUMAN_ASSIGN
                speaker_id = canonical(decision.speaker_id)
            elif decision.decision == Decision.EXCLUDE.value:
                resolution = Resolution.HUMAN_EXCLUDE
            elif decision.decision == Decision.UNKNOWN.value:
                resolution = Resolution.HUMAN_UNKNOWN
            elif decision.decision == Decision.AUTO_ENROLL.value:
                resolution = Resolution.AUTO_ENROLL
                speaker_id = canonical(decision.speaker_id)
            else:
                raise AssertionError(f"unhandled decision type: {decision.decision!r}")
        elif cosine is not None and cosine.grounded:
            resolution = Resolution.GROUNDED_COSINE
            speaker_id = canonical(cosine.speaker_id)
        else:
            resolution = Resolution.UNRESOLVED

        cosine_speaker_id = canonical(cosine.speaker_id) if cosine else None

        # Policy band (#114): classify evidence into auto/review/abstain.
        mc = mc_by_label.get(label)
        br: BandResult | None = None
        if gates is not None:
            if resolution in (
                Resolution.HUMAN_ASSIGN,
                Resolution.HUMAN_EXCLUDE,
                Resolution.HUMAN_UNKNOWN,
            ):
                pass  # human-decided: band stays None
            elif resolution is Resolution.GROUNDED_COSINE:
                br = BandResult(
                    band=MatchBand.AUTO_ATTRIBUTE,
                    reason="Strong enough to trust on its own.",
                    candidate_speaker_id=speaker_id,
                    candidate_prompt_allowed=True,
                )
            else:
                # UNRESOLVED and AUTO_ENROLL alike: an auto-enrolled label is a
                # system placeholder (#275), not a confident match, so its band
                # and candidate come from the live evidence exactly as for an
                # unresolved one. Resolution and queue membership are untouched.
                br = band_for(
                    decision=mc.decision if mc else None,
                    reason=mc.reason if mc else None,
                    similarity=mc.similarity if mc else None,
                    margin=mc.margin if mc else None,
                    vote_agreement=mc.vote_agreement if mc else None,
                    eligible_turns=mc.eligible_turns if mc else 0,
                    eligible_seconds=mc.eligible_seconds if mc else 0.0,
                    roster_size=mc.roster_size if mc else None,
                    top_speaker_id=mc.top_speaker_id if mc else None,
                    gates=gates,
                )
        candidate_id = canonical(br.candidate_speaker_id) if br else None
        # A speaker archived since matching is no longer a roster identity the
        # decide route accepts, so never offer Confirm on it (names still
        # resolve for historical attributions).
        if candidate_id is not None and candidate_id not in active_ids:
            candidate_id = None
        # An auto-saved voice whose best match is the unnamed "Voice N" this
        # recording's auto-enrollment created (it gained samples from other
        # recordings): "possibly Voice 3" beside Voice 3 asks nothing, so offer
        # no candidate. A named person, a different saved voice, or a voice
        # auto-enrollment only linked to an existing one keeps the prompt.
        # SQL mirror: _matches_itself.
        if (
            resolution is Resolution.AUTO_ENROLL
            and candidate_id is not None
            and candidate_id == speaker_id
            and candidate_id in directory.placeholder_ids
            and decision is not None
            and _created_by(decision, directory)
        ):
            candidate_id = None

        states.append(
            LabelState(
                label=label,
                turn_count=int(turns),
                total_seconds=float(seconds or 0.0),
                resolution=resolution,
                speaker_id=speaker_id,
                speaker_name=names.get(speaker_id) if speaker_id else None,
                cosine_speaker_id=cosine_speaker_id,
                cosine_speaker_name=(names.get(cosine_speaker_id) if cosine_speaker_id else None),
                cosine_confidence=cosine.confidence if cosine else None,
                cosine_grounded=bool(cosine.grounded) if cosine else False,
                llm_hint_name=hint.proposed_name if hint else None,
                effective_decision=decision,
                band=br.band if br else None,
                band_reason=br.reason if br else None,
                candidate_prompt_allowed=br.candidate_prompt_allowed if br else True,
                candidate_speaker_id=candidate_id,
                candidate_speaker_name=names.get(candidate_id) if candidate_id else None,
                match_decision=mc.decision if mc else None,
                match_reason=mc.reason if mc else None,
                match_similarity=mc.similarity if mc else None,
                match_margin=mc.margin if mc else None,
                match_vote_agreement=mc.vote_agreement if mc else None,
                match_eligible_seconds=mc.eligible_seconds if mc else 0.0,
            )
        )
    return states


def effective_decisions_for_runs(
    session: Session, run_ids: Collection[uuid.UUID]
) -> dict[uuid.UUID, dict[str, AdjudicationDecision]]:
    """:func:`effective_decisions` for many runs in one query, keyed by run.

    Loads the runs' label-scope rows, REVOKEs included, and applies the same
    rule per run: a REVOKE and the row it names (in the same run) drop out,
    then the newest row per label wins."""
    if not run_ids:
        return {}
    rows = (
        session.execute(
            select(AdjudicationDecision)
            .where(
                AdjudicationDecision.pipeline_run_id.in_(list(run_ids)),
                AdjudicationDecision.transcript_segment_id.is_(None),
            )
            .order_by(
                AdjudicationDecision.pipeline_run_id,
                AdjudicationDecision.diarization_label,
                AdjudicationDecision.created_at.desc(),
                AdjudicationDecision.id.desc(),
            )
        )
        .scalars()
        .all()
    )
    # A REVOKE always has label scope (DB CHECK), so every one is loaded here.
    revoked = {
        (row.pipeline_run_id, row.voids_decision_id)
        for row in rows
        if row.decision == Decision.REVOKE.value and row.voids_decision_id is not None
    }
    effective: dict[uuid.UUID, dict[str, AdjudicationDecision]] = {}
    for row in rows:
        if row.decision == Decision.REVOKE.value or (row.pipeline_run_id, row.id) in revoked:
            continue
        effective.setdefault(row.pipeline_run_id, {}).setdefault(row.diarization_label, row)
    return effective


def label_states_for_runs(
    session: Session,
    run_ids: Collection[uuid.UUID],
    gates: MatchingGates | None = None,
) -> dict[uuid.UUID, list[LabelState]]:
    """:func:`label_states` for many runs at once, keyed by run: six queries
    however many runs, for readers that list lines from many recordings. Each
    run's list equals what :func:`label_states` returns for it."""
    ids = list(dict.fromkeys(run_ids))
    if not ids:
        return {}
    turn_rows = session.execute(
        select(
            DiarizationTurn.pipeline_run_id,
            DiarizationTurn.label,
            func.count().label("turns"),
            func.sum(DiarizationTurn.end_seconds - DiarizationTurn.start_seconds),
        )
        .where(DiarizationTurn.pipeline_run_id.in_(ids))
        .group_by(DiarizationTurn.pipeline_run_id, DiarizationTurn.label)
        .order_by(DiarizationTurn.pipeline_run_id, DiarizationTurn.label)
    ).all()
    turn_stats: dict[uuid.UUID, list[tuple[str, int, float | None]]] = {}
    for run_id, label, turns, seconds in turn_rows:
        turn_stats.setdefault(run_id, []).append((label, turns, seconds))
    proposals = (
        session.execute(select(SpeakerAssignment).where(SpeakerAssignment.pipeline_run_id.in_(ids)))
        .scalars()
        .all()
    )
    cosine: dict[uuid.UUID, dict[str, SpeakerAssignment]] = {}
    hints: dict[uuid.UUID, dict[str, SpeakerAssignment]] = {}
    for p in proposals:
        if p.method == AssignmentMethod.COSINE.value:
            cosine.setdefault(p.pipeline_run_id, {})[p.diarization_label] = p
        elif p.method == AssignmentMethod.LLM_HINT.value:
            hints.setdefault(p.pipeline_run_id, {})[p.diarization_label] = p
    decisions = effective_decisions_for_runs(session, ids)
    mc_rows = (
        session.execute(select(MatchCandidate).where(MatchCandidate.pipeline_run_id.in_(ids)))
        .scalars()
        .all()
    )
    matches: dict[uuid.UUID, dict[str, MatchCandidate]] = {}
    for mc in mc_rows:
        matches.setdefault(mc.pipeline_run_id, {})[mc.diarization_label] = mc
    tombstones = merge_map(session)

    def canonical(speaker_id: uuid.UUID | None) -> uuid.UUID | None:
        return canonicalize(speaker_id, tombstones) if speaker_id else None

    speaker_ids = (
        {
            canonical(p.speaker_id)
            for by_label in cosine.values()
            for p in by_label.values()
            if p.speaker_id
        }
        | {
            canonical(d.speaker_id)
            for by_label in decisions.values()
            for d in by_label.values()
            if d.speaker_id
        }
        | {
            d.speaker_id
            for by_label in decisions.values()
            for d in by_label.values()
            if d.speaker_id
        }
        | {canonical(mc.top_speaker_id) for mc in mc_rows if mc.top_speaker_id}
    )
    directory = _speaker_directory(session, speaker_ids)
    return {
        run_id: _build_label_states(
            turn_stats.get(run_id, []),
            cosine.get(run_id, {}),
            hints.get(run_id, {}),
            decisions.get(run_id, {}),
            matches.get(run_id, {}),
            tombstones,
            directory,
            gates,
        )
        for run_id in ids
    }


def segment_states_for_runs(
    session: Session, run_ids: Collection[uuid.UUID]
) -> dict[uuid.UUID, dict[uuid.UUID, SegmentOverride]]:
    """:func:`segment_states` for many runs at once (three queries), keyed by
    run. Segment ids are unique across runs, so one reduction serves all."""
    if not run_ids:
        return {}
    rows = session.execute(
        select(AdjudicationDecision)
        .where(
            AdjudicationDecision.pipeline_run_id.in_(list(run_ids)),
            AdjudicationDecision.transcript_segment_id.is_not(None),
            AdjudicationDecision.start_word_index.is_(None),
        )
        .order_by(
            AdjudicationDecision.transcript_segment_id,
            AdjudicationDecision.created_at.desc(),
            AdjudicationDecision.id.desc(),
        )
    ).scalars()
    newest: dict[uuid.UUID, AdjudicationDecision] = {}
    for row in rows:
        assert row.transcript_segment_id is not None
        newest.setdefault(row.transcript_segment_id, row)
    out: dict[uuid.UUID, dict[uuid.UUID, SegmentOverride]] = {}
    for key, override in _active_overrides(session, newest).items():
        out.setdefault(override.decision.pipeline_run_id, {})[key] = override
    return out


def word_range_states_for_runs(
    session: Session, run_ids: Collection[uuid.UUID]
) -> dict[uuid.UUID, dict[WordRangeKey, SegmentOverride]]:
    """:func:`word_range_states` for many runs at once (three queries), keyed
    by run."""
    if not run_ids:
        return {}
    rows = session.execute(
        select(AdjudicationDecision)
        .where(
            AdjudicationDecision.pipeline_run_id.in_(list(run_ids)),
            AdjudicationDecision.transcript_segment_id.is_not(None),
            AdjudicationDecision.start_word_index.is_not(None),
        )
        .order_by(
            AdjudicationDecision.transcript_segment_id,
            AdjudicationDecision.start_word_index,
            AdjudicationDecision.end_word_index,
            AdjudicationDecision.created_at.desc(),
            AdjudicationDecision.id.desc(),
        )
    ).scalars()
    newest: dict[WordRangeKey, AdjudicationDecision] = {}
    for row in rows:
        assert (
            row.transcript_segment_id is not None
            and row.start_word_index is not None
            and row.end_word_index is not None
        )
        key = (row.transcript_segment_id, row.start_word_index, row.end_word_index)
        newest.setdefault(key, row)
    out: dict[uuid.UUID, dict[WordRangeKey, SegmentOverride]] = {}
    for key, override in _active_overrides(session, newest).items():
        out.setdefault(override.decision.pipeline_run_id, {})[key] = override
    return out


@dataclass(frozen=True)
class QueueEntry:
    run_id: uuid.UUID
    source_path: str
    # Labels that need a ruling: truly unresolved plus confirmable
    # auto-enrolled labels (issue #472). Named ``unresolved_labels`` for
    # backward compatibility; the sort="unresolved" ordering uses this count.
    unresolved_labels: int
    total_labels: int
    claimed_by: str | None
    # Operator-facing display context (issue #56); appended with defaults so
    # older positional/attribute construction stays valid. ``title`` is the
    # run's sidecar title (issue #104) when present, else the
    # acquisition-metadata title (issue #36); ``duration_seconds``
    # is the PROBED media length (``media_items.duration_seconds``), the truth,
    # not the source-claimed metadata figure; ``created_at`` is the run's.
    title: str | None = None
    duration_seconds: float | None = None
    created_at: datetime | None = None


# The queue's ordering options (issue #56). ``oldest`` is the historical FIFO
# fairness order and the default; ``unresolved`` surfaces the runs with the most
# voices still to adjudicate first ("Most voices to resolve"). An unknown value
# degrades to ``oldest`` rather than erroring — the route whitelists, but this
# keeps the function total.
QUEUE_SORTS = ("oldest", "unresolved")


def adjudication_queue(
    session: Session, *, gates: MatchingGates, sort: str = "oldest"
) -> list[QueueEntry]:
    """Runs that count toward review with at least one label that needs a ruling.

    "Counts toward review" is :func:`voxint.adjudication.review_scope.counts_toward_review`:
    the media item's current (newest completed, non-archived) run, for media
    in the library.

    A label needs a ruling when it is truly unresolved (no decision, no
    grounded cosine) OR is a confirmable auto-enrolled label whose live
    evidence yields a candidate the operator can one-click confirm (issue
    #472). Ordered oldest-first (FIFO fairness, the default) or -- with
    ``sort="unresolved"`` -- most-needs-ruling-first, tie-broken oldest.
    Exact per-run resolution at single-operator scale -- correctness over a
    clever SQL reduction of the precedence rules. Both the media item and its
    (usually absent) source-metadata snapshot are eager-loaded so enriching a
    row with a friendly title costs no per-run follow-up query.
    """
    now = datetime.now(tz=UTC)
    runs = session.execute(
        select(PipelineRun)
        .options(joinedload(PipelineRun.media_item).joinedload(MediaItem.source_metadata))
        # The shared review rule (UX audit B1): only each media item's current
        # run (newest completed, non-archived) counts, and only for media in
        # the library (not trashed, purged or benchmark). A superseded re-run
        # is not review work; Media, Runs and Speakers apply the same rule.
        .where(counts_toward_review(PipelineRun))
        # ``id`` is a deterministic secondary key: Postgres makes no ordering
        # promise among rows sharing a ``created_at`` (reachable when several
        # runs are inserted in one transaction under the DB-side ``now()``
        # default), so without it the oldest-first order — and the stable-sort
        # tie-break the ``unresolved`` mode relies on — would vary per request.
        # Matches the ledger's ``(created_at, id)`` discipline.
        .order_by(PipelineRun.created_at, PipelineRun.id)
    ).scalars()
    entries: list[QueueEntry] = []
    for run in runs:
        states = label_states(session, run.id, gates=gates)
        open_count = len(labels_needing_ruling(session, run.id, states))
        if open_count == 0:
            continue
        claim_live = run.review_claim_expires_at is not None and run.review_claim_expires_at > now
        metadata: MediaSourceMetadata | None = run.media_item.source_metadata
        entries.append(
            QueueEntry(
                run_id=run.id,
                source_path=run.media_item.source_path,
                unresolved_labels=open_count,
                total_labels=len(states),
                claimed_by=run.review_claimed_by if claim_live else None,
                # Operator intent beats scraped context: a sidecar title
                # (issue #104) wins over the acquisition-metadata title.
                title=title_from_snapshot(run.sidecar)
                or (metadata.title if metadata is not None else None),
                duration_seconds=run.media_item.duration_seconds,
                created_at=run.created_at,
            )
        )
    # Stable sort over the oldest-first list: ``unresolved`` reorders by voice
    # count while preserving oldest-first among ties for free.
    if sort == "unresolved":
        entries.sort(key=lambda e: e.unresolved_labels, reverse=True)
    return entries


def review_backlog_count(session: Session, *, gates: MatchingGates) -> int:
    """How many runs are eligible for review -- the queue's length, by construction.

    The dashboard's "Continue review (N)" affordance and the review queue it
    links to must never disagree (issue #117). Deriving the count from
    :func:`adjudication_queue` rather than a parallel status tally makes that
    drift impossible: both share the one predicate (the run counts toward review
    and has at least one label that :func:`needs_ruling`). At single-operator scale
    the handful of ``QueueEntry`` objects this materializes costs nothing;
    correctness of the invariant beats a separate ``COUNT(*)`` that could rot
    away from the queue predicate again.
    """
    return len(adjudication_queue(session, gates=gates))
