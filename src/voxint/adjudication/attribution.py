"""Structured effective attribution: the machine-readable twin of the transcript.

:func:`attributed_transcript` renders a run for people (display names, text
variants, review badges). Aggregation (issue #159) needs the same fold with
identity intact: WHICH canonical speaker won each interval, at WHAT scope, by
WHAT kind of ruling. ``TranscriptLine`` deliberately carries none of that (its
``speaker`` is a display string and its ``verified`` is segment-review state,
not attribution), so this module owns the shared walk both views consume —
precedence (word-range > whole-segment > piece label > line label), split
expansion, and recency all live here exactly once, and the two projections can never disagree.
"""

import enum
import uuid
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace

from sqlalchemy import select
from sqlalchemy.orm import Session

from voxint.adjudication.piece_text import live_piece_states
from voxint.adjudication.piece_voice import TurnLookup, TurnSpan, piece_label, usable_words
from voxint.adjudication.resolver import (
    LabelState,
    Resolution,
    SegmentOverride,
    WordRangeKey,
    label_states,
    review_states,
    segment_states,
    word_range_states,
)
from voxint.adjudication.splits import (
    DerivedChild,
    WordToken,
    boundaries_for_run,
    derive_children,
)
from voxint.adjudication.voice_names import VoiceNames, build_voice_names, visible_overrides
from voxint.db.models import (
    DiarizationTurn,
    SegmentPieceState,
    SegmentReviewState,
    TranscriptSegment,
)


class AttributionScope(enum.StrEnum):
    """Which grain of ruling won an interval (most-specific-wins order)."""

    WORD_RANGE = "word_range"  # an active override for the child's exact range
    SEGMENT = "segment"  # an active whole-segment override
    LABEL = "label"  # the label's resolution (human or grounded machine)


@dataclass(frozen=True)
class Emission:
    """One walk step: a segment (or derived split child) plus every resolver
    overlay that could attribute it. The shared intermediate both projections
    map over — :func:`attributed_intervals` keeps the identity fields,
    ``attributed_transcript`` formats the display fields. ``child`` is ``None``
    for an unsplit segment; ``range_override`` is the override for exactly this
    child's range (never a sibling's)."""

    seg: TranscriptSegment
    child: DerivedChild | None
    child_index: int | None
    label_state: LabelState | None
    seg_override: SegmentOverride | None
    range_override: SegmentOverride | None
    review: SegmentReviewState | None
    # The run's shown-name rule (#846), the same object on every emission of
    # one walk: built once from the label states and overrides loaded here.
    names: VoiceNames
    # A split piece's own diarization label (#935), set only when its words'
    # vote (:mod:`voxint.adjudication.piece_voice`) credits it to another
    # label than its line's. ``label_state`` is then that label's state, and
    # ``line_label_state`` keeps the line's own.
    piece_label: str | None = None
    line_label_state: LabelState | None = None
    # A split piece's live review row (slice 3), set only when the row's
    # range equals this piece: its corrected text and verified mark.
    piece_state: SegmentPieceState | None = None

    @property
    def piece_corrected_text(self) -> str | None:
        """The piece's own corrected text, or ``None``."""
        return self.piece_state.corrected_text if self.piece_state is not None else None

    @property
    def label(self) -> str | None:
        """The effective diarization label: the piece's own, else the line's.
        Every reader that names, counts or colours an emission by label reads
        this, never ``seg.diarization_label``."""
        return self.piece_label if self.piece_label is not None else self.seg.diarization_label

    @property
    def line_state(self) -> LabelState | None:
        """The line's own label state, whatever its piece is credited to."""
        return self.line_label_state if self.piece_label is not None else self.label_state


@dataclass(frozen=True)
class AttributedInterval:
    """One interval's winning attribution, identity-grade.

    ``speaker_id`` is the CANONICAL id (merge tombstones already followed by the
    resolver) and is set iff the winning ruling attributes a speaker — a human
    assign at any scope, or a grounded cosine match. Excluded/unknown/unresolved
    intervals carry ``None``. ``resolution`` is the winning ruling's kind:
    override scopes are human assigns by construction; label scope carries the
    label's resolution (``UNRESOLVED`` when the label has no turns and so no
    state). ``segment_id`` is always the immutable parent segment.
    ``diarization_label`` is the interval's effective label
    (:attr:`Emission.label`): a split piece's own voice (#935), else the line's.
    """

    start_seconds: float
    end_seconds: float
    segment_id: uuid.UUID
    diarization_label: str | None
    scope: AttributionScope
    resolution: Resolution
    speaker_id: uuid.UUID | None
    speaker_name: str | None
    # Set only on a split parent's derived children (half-open word coords).
    word_start: int | None
    word_end: int | None

    @property
    def is_human_assign(self) -> bool:
        """True iff a human assign won this interval (any scope)."""
        return self.resolution is Resolution.HUMAN_ASSIGN and self.speaker_id is not None


def load_turn_spans(session: Session, run_id: uuid.UUID) -> Sequence[TurnSpan]:
    """A run's diarization turns, timing columns only, in turn order."""
    return session.execute(
        select(
            DiarizationTurn.turn_index,
            DiarizationTurn.start_seconds,
            DiarizationTurn.end_seconds,
            DiarizationTurn.label,
        )
        .where(DiarizationTurn.pipeline_run_id == run_id)
        .order_by(DiarizationTurn.turn_index)
    ).all()


class _LineWords:
    """Each line's :func:`usable_words`, validated once however many pieces."""

    def __init__(self) -> None:
        self._words: dict[uuid.UUID, list[WordToken] | None] = {}

    def __call__(self, seg: TranscriptSegment) -> list[WordToken] | None:
        if seg.id not in self._words:
            self._words[seg.id] = usable_words(seg)
        return self._words[seg.id]


def _credit(
    emission: Emission,
    lookup: TurnLookup | None,
    states: Mapping[str, LabelState],
    words: _LineWords,
) -> Emission:
    """An emission under ``states``: an unruled split piece re-votes its own
    label (:func:`~voxint.adjudication.piece_voice.piece_label`), and every
    emission takes its effective label's state. A piece under a ruling (its
    own range ruling or the line's whole-segment one) keeps its line's label:
    the ruling names it, and its colour stays the line's."""
    seg, child = emission.seg, emission.child
    line_state = states.get(seg.diarization_label or "")
    ruled = emission.range_override is not None or emission.seg_override is not None
    voted = (
        piece_label(words(seg), child, lookup, states)
        if child is not None and lookup is not None and not ruled
        else None
    )
    if voted is None or voted == seg.diarization_label:
        return replace(
            emission, label_state=line_state, piece_label=None, line_label_state=None
        )
    return replace(
        emission,
        label_state=states.get(voted),
        piece_label=voted,
        line_label_state=line_state,
    )


def restate(
    emissions: Iterable[Emission],
    states: Mapping[str, LabelState],
    turns: Sequence[TurnSpan],
) -> list[Emission]:
    """The same walk under other label states (a merge preview's "after"): every
    split piece votes again, since two labels resolved to one person pool
    their time, and every emission takes its label's state from ``states``."""
    lookup = TurnLookup(turns)
    words = _LineWords()
    return [_credit(emission, lookup, states, words) for emission in emissions]


def walk_attributions(
    session: Session,
    run_id: uuid.UUID,
    *,
    states: Mapping[str, LabelState] | None = None,
    turns: Sequence[TurnSpan] | None = None,
) -> Iterator[Emission]:
    """Walk a run's segments in order, expanding split children, yielding each
    with its resolver overlays. THE shared fold: every batch load and the
    split-expansion rule live here so no projection re-derives them. A split
    parent whose boundaries cannot derive >= 2 children is emitted whole
    (fail-closed, matching the transcript rendering). A supplied ``states`` map
    reuses the caller's label resolution instead of loading it again, and
    supplied ``turns`` the caller's diarization turns.

    **Who said a piece (#935).** Each split piece is credited to its own voice
    by :mod:`voxint.adjudication.piece_voice` (the label holding most of its
    turn-supported words' time, voted over canonical identities), or keeps its
    line's label when none of its words is turn-supported. Precedence is then:
    the piece's own word-range ruling > the line's whole-segment ruling > the
    piece's label > the line's label. A whole-segment ruling made before the
    line was split still covers every piece: it is the operator's word on the
    whole line. A ruled piece takes no vote: its label (colour, voice sample
    turns) stays its line's. The turns load only when the run has a split
    line."""
    if states is None:
        states = {s.label: s for s in label_states(session, run_id)}
    overrides = segment_states(session, run_id)
    range_overrides = word_range_states(session, run_id)
    review = review_states(session, run_id)
    boundaries = boundaries_for_run(session, run_id)
    piece_rows = live_piece_states(session, run_id) if boundaries else {}
    segments = session.execute(
        select(TranscriptSegment)
        .where(TranscriptSegment.pipeline_run_id == run_id)
        .order_by(TranscriptSegment.segment_index)
    ).scalars().all()
    pieces = {
        seg.id: derive_children(seg, boundaries[seg.id])
        for seg in segments
        if boundaries.get(seg.id)
    }
    # The run's shown-name rule sees exactly the voices this walk will show.
    names = build_voice_names(
        session,
        states.values(),
        visible_overrides(overrides, range_overrides, pieces),
        {seg.diarization_label for seg in segments},
        run_id=run_id,
    )
    lookup: TurnLookup | None = None
    if any(children is not None and len(children) > 1 for children in pieces.values()):
        lookup = TurnLookup(turns if turns is not None else load_turn_spans(session, run_id))
    words = _LineWords()
    for seg in segments:
        label_state = states.get(seg.diarization_label or "")
        seg_override = overrides.get(seg.id)
        rs = review.get(seg.id)
        children = pieces.get(seg.id)
        if children is not None and len(children) > 1:
            for child_i, child in enumerate(children):
                key: WordRangeKey = (seg.id, child.word_start, child.word_end)
                yield _credit(
                    Emission(
                        seg=seg,
                        child=child,
                        child_index=child_i,
                        label_state=label_state,
                        seg_override=seg_override,
                        range_override=range_overrides.get(key),
                        review=rs,
                        names=names,
                        # Keyed by the derived piece's exact range: a row on
                        # any other range never applies.
                        piece_state=piece_rows.get(key),
                    ),
                    lookup,
                    states,
                    words,
                )
        else:
            yield Emission(
                seg=seg,
                child=None,
                child_index=None,
                label_state=label_state,
                seg_override=seg_override,
                range_override=None,
                review=rs,
                names=names,
            )


def winning_attribution(
    emission: Emission,
) -> tuple[AttributionScope, Resolution, uuid.UUID | None, str | None]:
    """The most-specific active ruling for one emission.

    Word-range override > whole-segment override > label resolution. Override
    scopes are human assigns by construction (``_active_overrides`` keeps only
    assigns); label scope reports the label's own resolution, ``UNRESOLVED``
    when the label never had a state (no diarization turns).
    """
    if emission.range_override is not None:
        return (
            AttributionScope.WORD_RANGE,
            Resolution.HUMAN_ASSIGN,
            emission.range_override.speaker_id,
            emission.range_override.speaker_name,
        )
    if emission.seg_override is not None:
        return (
            AttributionScope.SEGMENT,
            Resolution.HUMAN_ASSIGN,
            emission.seg_override.speaker_id,
            emission.seg_override.speaker_name,
        )
    state = emission.label_state
    if state is None:
        return (AttributionScope.LABEL, Resolution.UNRESOLVED, None, None)
    if state.resolution in (
        Resolution.HUMAN_ASSIGN,
        Resolution.GROUNDED_COSINE,
        Resolution.AUTO_ENROLL,
    ):
        return (AttributionScope.LABEL, state.resolution, state.speaker_id, state.speaker_name)
    return (AttributionScope.LABEL, state.resolution, None, None)


def attributed_intervals(
    session: Session, run_id: uuid.UUID, *, turns: Sequence[TurnSpan] | None = None
) -> list[AttributedInterval]:
    """Every interval of a run with its winning attribution, in transcript order.

    The aggregation-facing projection of :func:`walk_attributions`: same
    expansion and precedence as the rendered transcript, but carrying canonical
    speaker ids and ruling kinds instead of display strings. An interval's
    bounds are the child's word-derived span for split children, else the
    segment's own interval.
    """
    out: list[AttributedInterval] = []
    for emission in walk_attributions(session, run_id, turns=turns):
        scope, resolution, speaker_id, speaker_name = winning_attribution(emission)
        seg = emission.seg
        child = emission.child
        out.append(
            AttributedInterval(
                start_seconds=child.start_seconds if child is not None else seg.start_seconds,
                end_seconds=child.end_seconds if child is not None else seg.end_seconds,
                segment_id=seg.id,
                diarization_label=emission.label,
                scope=scope,
                resolution=resolution,
                speaker_id=speaker_id,
                speaker_name=speaker_name,
                word_start=child.word_start if child is not None else None,
                word_end=child.word_end if child is not None else None,
            )
        )
    return out
