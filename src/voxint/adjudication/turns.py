"""Speaker turns at word grain: a read-time projection of the attribution walk.

A whisper segment carries ONE diarization label (the turn it overlaps most), so
a 30 second segment that holds two people renders under one name. The per-word
timings and the full turn ledger are both stored; this module joins them at read
time. Nothing stored is mutated, and every operator ruling still wins: the
projection composes with :func:`walk_attributions`, it never re-derives it.

Per emission, first match wins:

* **E1** a derived split child (an operator cut) that carries a speaker ruling,
  its own word-range ruling or the line's whole-segment one, is one coarse
  piece under that ruling. It is never subdivided.
* **E2** a whole-segment override is one coarse piece under the override.

A split child with no ruling of either kind is projected like a whole line, over
its own words only (#901): the rules below apply to its word range, and its
pieces keep the parent's token coordinates.
* **E3** no usable words (``words`` NULL or empty, structural validation fails,
  the tokens do not reconcatenate to ``raw_text``, or they hold no text) is one
  coarse piece under the existing attribution.
* **E4** every word unit resolves to one identity: that identity, as word pieces
  when the selected text maps onto the units, else as one coarse piece.
* **E5** two or more identities and the text maps: word-level pieces.
* **E6** two or more identities and the text does not map: one coarse piece
  under the existing attribution, which is what the segment-level view shows.

**Word units.** Tokens are grouped so a token with no leading whitespace stays
glued to the one before it; a speaker change can never land inside a word. In
the normal whisper case (every token has a leading space) units equal tokens.

**Unit to identity.** The diarization turn with the greatest positive
intersection, ties to the lowest ``turn_index``. The pipeline's per-line rule
(``line_label``) unions each label's turns instead; for a word the two differ
so rarely (11 of about 68,000 AMI words) that the word rule was left as is.
A zero-length unit uses point containment in ``[start, end)``. A unit inside
no turn takes the emission's existing attribution, unless the nearest
turn-supported units on both sides share one identity, in which case it takes
that identity. That search may cross a segment
boundary but stops at an E1, E2 or E3 emission, and an inferred unit is never
evidence for another. There is no smoothing: a one-word turn is the feature.

**Text to units.** Timings belong to ``raw_text``. **T1**: the selected text
equals the joined tokens apart from outer whitespace, so pieces are the units
verbatim. **T2**: the selected text splits on whitespace into as many tokens as
there are units and each pair agrees on a normalized key (case, quote and dash
variants, edge punctuation), which covers punctuation and casing edits. Anything
else is unmapped. There is no sequence alignment and no positional guess.

**Doubt.** A word piece of an unruled emission carries a :class:`SpeakerDoubt`
when its speaker is uncertain: two identities at once (OVERLAP), a close
handover inside the word (HANDOFF), an identity borrowed from the brackets
(INFERRED), or no covering turn and no agreeing brackets (UNSUPPORTED). It is
read-only provenance; it never changes the piece's identity.

Pieces keep walk order (segment, then word): no global sort, no deduplication,
no clamping. Consecutive pieces of one identity form a turn, across segment
boundaries, grouped by identity and never by display string.
"""

import enum
import itertools
import re
import unicodedata
import uuid
from bisect import bisect_left, bisect_right
from collections.abc import Callable, Iterable, Mapping, Sequence, Set
from dataclasses import dataclass, field, replace
from typing import Literal, Protocol

from sqlalchemy import select
from sqlalchemy.orm import Session

from voxint.adjudication.attribution import (
    AttributionScope,
    Emission,
    walk_attributions,
    winning_attribution,
)
from voxint.adjudication.resolver import LabelState, Resolution, label_states
from voxint.adjudication.splits import (
    WordToken,
    reconcatenates,
    trace_has_entries,
    validated_words,
)
from voxint.adjudication.transcript import (
    TimedWord,
    TranscriptLine,
    TranscriptText,
    VoicePart,
    resolve_body,
    transcript_lines,
)
from voxint.adjudication.voice_names import VoiceNames
from voxint.db.models import DiarizationTurn


class PieceRule(enum.StrEnum):
    """The first matching per-emission rule that produced a piece."""

    SPLIT_CHILD = "E1"
    SEGMENT_OVERRIDE = "E2"
    NO_WORDS = "E3"
    SINGLE_IDENTITY = "E4"
    WORD_LEVEL = "E5"
    UNMAPPED_TEXT = "E6"
    TRANSLATION = "translation"


class TextMapping(enum.StrEnum):
    """Verbatim tokens, equivalent edited tokens, or an unmapped coarse body."""

    VERBATIM = "T1"
    TOKEN = "T2"
    COARSE = "coarse"


class SpeakerDoubt(enum.StrEnum):
    """Why a word's speaker is uncertain in the projection (slice 8).

    ``OVERLAP``: two voices are talking at once over the word. ``HANDOFF``:
    one voice hands over to another inside the word, and neither holds most of
    it. ``INFERRED``: no turn covers the word, and its voice was taken from the
    words on both sides. ``UNSUPPORTED``: no turn covers the word and the words
    around it disagree, so it keeps its line's speaker.
    """

    OVERLAP = "overlap"
    HANDOFF = "handoff"
    INFERRED = "inferred"
    UNSUPPORTED = "unsupported"


# A word is OVERLAP when at least this share of it has two voices at once, and
# HANDOFF when the leading voice's share minus the runner-up's is below
# HANDOFF_MARGIN. Both were tuned on half of the AMI test meetings and checked
# on the other half (docs/speaker-eval.md, "Uncertain words").
OVERLAP_SHARE = 0.25
HANDOFF_MARGIN = 0.5
# The reasons the editor shows. OVERLAP is left out: on AMI it marked 6 to 13%
# of words and only about one in six of them had the wrong speaker, where the
# other reasons mark under 1% and about half of those are wrong.
SHOWN_DOUBTS = frozenset(
    {SpeakerDoubt.HANDOFF, SpeakerDoubt.INFERRED, SpeakerDoubt.UNSUPPORTED}
)


WordMarkKey = tuple[uuid.UUID, int, int]
EffectiveMarks = Mapping[WordMarkKey, Literal["keep", "omit"]]


@dataclass(frozen=True)
class WordAnchor:
    """An input-only lexical coordinate on a piece produced by project_turns.

    Any later rewrite of piece.text invalidates these offsets, including the
    dataclasses.replace calls in fillers and repeats, so a filter that needs
    them must convert them to per-character source identities before it
    rewrites anything. Rendering never reads them.
    """

    segment_id: uuid.UUID
    token_start: int
    token_end: int
    lex_start: int
    lex_end: int


@dataclass(frozen=True)
class EmissionAnchors:
    """Lexical code-point offsets into the emission's shown text."""

    anchors: tuple[WordAnchor, ...]
    reason: str | None


@dataclass(frozen=True)
class TurnPiece:
    """Verbatim text with word timing, or a coarse emission interval.

    ``segment_start`` marks where the segment boundary join rule applies.
    Leading whitespace belongs to the piece and is never stripped.
    ``segment_id`` names the emission's segment, ``word_start`` the split
    child's first word (``None`` on a whole line), and ``line_identity`` the
    identity the emission's line prints under without the projection. All three
    are outside equality, like ``anchors``, and read only by
    :func:`segment_turn_slices` and :func:`walk_lines`.
    """

    text: str
    start_seconds: float
    end_seconds: float
    timed: bool
    segment_start: bool
    rule: PieceRule
    mapping: TextMapping
    anchors: tuple[WordAnchor, ...] = field(default=(), compare=False, repr=False)
    segment_id: uuid.UUID | None = field(default=None, compare=False, repr=False)
    word_start: int | None = field(default=None, compare=False, repr=False)
    line_identity: "IdentityKey | None" = field(default=None, compare=False, repr=False)
    # Why this word's speaker is uncertain, or None. Set only on the word
    # pieces of an emission no ruling covers (E4, E5, E6 never: E6 is coarse).
    doubt: SpeakerDoubt | None = field(default=None, compare=False, repr=False)


IdentityKey = tuple[str, ...]
_Identity = tuple[IdentityKey, str]
# One editor line: a segment, and the split child's first word (None when whole).
LineKey = tuple[uuid.UUID, int | None]


@dataclass(frozen=True)
class SpeakerTurn:
    """Consecutive pieces of one identity, named by its first piece."""

    identity_key: IdentityKey
    speaker: str
    pieces: tuple[TurnPiece, ...]


class TurnSpan(Protocol):
    """The read-only timing columns needed from a diarization turn."""

    @property
    def turn_index(self) -> int: ...

    @property
    def start_seconds(self) -> float: ...

    @property
    def end_seconds(self) -> float: ...

    @property
    def label(self) -> str: ...


def join_pieces(pieces: Iterable[TurnPiece]) -> str:
    """Join verbatim, adding a space only at an unspaced emission boundary."""
    out: list[str] = []
    for piece in pieces:
        if not piece.text:
            continue
        if (
            piece.segment_start
            and out
            and not out[-1][-1].isspace()
            and not piece.text[0].isspace()
        ):
            out.append(" ")
        out.append(piece.text)
    return "".join(out)


def _label_identity(
    names: VoiceNames, state: LabelState | None, label: str | None
) -> _Identity:
    """Mirror the label branch of winning_attribution with display annotations."""
    key: IdentityKey
    resolution = state.resolution if state else Resolution.UNRESOLVED
    if (
        state is not None
        and state.speaker_id is not None
        and resolution
        in (Resolution.HUMAN_ASSIGN, Resolution.GROUNDED_COSINE, Resolution.AUTO_ENROLL)
    ):
        key = ("speaker", str(state.speaker_id))
    else:
        key = ("label", label or "", resolution.value)
    return key, names.label(state, label)


def _existing_identity(emission: Emission) -> _Identity:
    """Use range > segment > label precedence for an emission's fallback."""
    scope, _, speaker_id, _ = winning_attribution(emission)
    if scope is AttributionScope.LABEL:
        return _label_identity(
            emission.names, emission.label_state, emission.seg.diarization_label
        )
    override = emission.range_override or emission.seg_override
    if override is None:
        raise RuntimeError("an override scope won without an override on the emission")
    return ("speaker", str(speaker_id)), emission.names.override(override, emission.seg)


def emission_identity(emission: Emission) -> tuple[IdentityKey, str]:
    """The identity and display name a segment-level export prints for one
    emission: the same key a turn carries, so both layouts compare alike."""
    return _existing_identity(emission)


@dataclass(frozen=True)
class _Unit:
    """Verbatim grouped tokens with a half-open range in the parent's words."""

    start: float
    end: float
    text: str
    token_start: int
    token_end: int


def _word_units(words: list[WordToken], *, token_start: int = 0) -> list[_Unit]:
    """Keep glued tokens together and retain leading and trailing whitespace.

    A unit's text is every constituent token verbatim. Its interval is the
    envelope of the tokens that carry text: validation only orders token starts,
    so a glued token can end before the word it attaches to, and a
    whitespace-only token's timing says nothing about who spoke the word.
    """
    groups: list[list[WordToken]] = []
    has_text = False
    for word in words:
        if not groups or (
            has_text and (word.text[0].isspace() or groups[-1][-1].text[-1].isspace())
        ):
            groups.append([])
            has_text = False
        groups[-1].append(word)
        has_text = has_text or bool(word.text.strip())
    if len(groups) > 1 and not has_text:
        groups[-2].extend(groups.pop())
    units: list[_Unit] = []
    for group in groups:
        spoken = [w for w in group if w.text.strip()] or group
        units.append(
            _Unit(
                spoken[0].start,
                max(w.end for w in spoken),
                "".join(w.text for w in group),
                token_start,
                token_start + len(group),
            )
        )
        token_start += len(group)
    return units


class _TurnLookup:
    """Bisect starts and prefix maximum ends, independent of unit time order."""

    def __init__(self, turns: Sequence[TurnSpan]) -> None:
        self.turns = sorted(turns, key=lambda t: t.start_seconds)
        self.starts = [t.start_seconds for t in self.turns]
        self.ends: list[float] = []
        maximum = float("-inf")
        for turn in self.turns:
            maximum = max(maximum, turn.end_seconds)
            self.ends.append(maximum)

    def covering(self, unit: _Unit) -> list[TurnSpan]:
        """Turns with positive overlap, or half-open containment for a point unit."""
        point = unit.start == unit.end
        lo = bisect_right(self.ends, unit.start)
        hi = bisect_right(self.starts, unit.start) if point else bisect_left(self.starts, unit.end)
        out: list[TurnSpan] = []
        for i in range(lo, hi):
            turn = self.turns[i]
            overlap = min(unit.end, turn.end_seconds) - max(unit.start, turn.start_seconds)
            if turn.start_seconds <= unit.start < turn.end_seconds if point else overlap > 0:
                out.append(turn)
        return out

    def label(self, unit: _Unit, covering: Sequence[TurnSpan] | None = None) -> str | None:
        """The covering turn with the greatest overlap, ties to the lowest index."""
        best: TurnSpan | None = None
        score = -1.0
        for turn in self.covering(unit) if covering is None else covering:
            overlap = min(unit.end, turn.end_seconds) - max(unit.start, turn.start_seconds)
            if (
                best is None
                or overlap > score
                or (overlap == score and turn.turn_index < best.turn_index)
            ):
                best, score = turn, overlap
        return best.label if best is not None else None


def _line_touched(
    lookup: "_TurnLookup", emission: Emission, supported: Sequence[object | None]
) -> bool:
    """Whether any turn reaches the emission's own span, words or not."""
    if any(s is not None for s in supported):
        return True
    span = emission.child or emission.seg
    return bool(lookup.covering(_Unit(span.start_seconds, span.end_seconds, "", 0, 0)))


def speaker_doubt(
    start: float,
    end: float,
    covering: Sequence[TurnSpan],
    identity_of: Callable[[str], "IdentityKey"],
    *,
    overlap_share: float = OVERLAP_SHARE,
    handoff_margin: float = HANDOFF_MARGIN,
) -> SpeakerDoubt | None:
    """OVERLAP or HANDOFF for a word the turns cover, else None.

    Labels are compared by identity, so two labels already named as one person
    never make a word uncertain. Each identity's turns are clipped to the word
    and unioned. A point word is OVERLAP when two identities contain it.

    HANDOFF compares the two leading voices with each other, not with the
    word: (lead - runner-up) / (lead + runner-up). A word whisper stretched
    over a pause, where a second voice only grazes its end, is not a handover.
    Both comparisons are rounded to nanoseconds, so a value exactly at a
    threshold is decided the same way every time.
    """
    spans: dict[IdentityKey, list[tuple[float, float]]] = {}
    for turn in covering:
        spans.setdefault(identity_of(turn.label), []).append(
            (max(start, turn.start_seconds), min(end, turn.end_seconds))
        )
    if len(spans) < 2:
        return None
    duration = end - start
    if duration <= 0:
        return SpeakerDoubt.OVERLAP
    merged = {key: _union(intervals) for key, intervals in spans.items()}
    # Time with two or more identities active: sweep the merged boundaries.
    events = sorted(
        (point, delta)
        for intervals in merged.values()
        for lo, hi in intervals
        for point, delta in ((lo, 1), (hi, -1))
    )
    active, last, both = 0, start, 0.0
    for point, delta in events:
        if active >= 2:
            both += point - last
        active += delta
        last = point
    if round(both - overlap_share * duration, 9) >= 0:
        return SpeakerDoubt.OVERLAP
    shares = sorted((sum(hi - lo for lo, hi in iv) for iv in merged.values()), reverse=True)
    lead, runner_up = shares[0], shares[1]
    if round((lead - runner_up) - handoff_margin * (lead + runner_up), 9) < 0:
        return SpeakerDoubt.HANDOFF
    return None


def _union(intervals: Iterable[tuple[float, float]]) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    for lo, hi in sorted(intervals):
        if out and lo <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], hi))
        else:
            out.append((lo, hi))
    return out


def token_key(text: str) -> str:
    """Normalize case, quotes and Unicode hyphens, then trim edge punctuation."""
    value = unicodedata.normalize("NFKC", text).casefold()
    value = value.translate(
        str.maketrans("\u2018\u2019\u201c\u201d", "''\"\"")
    )
    value = "".join("-" if unicodedata.category(c) == "Pd" else c for c in value)
    lo, hi = 0, len(value)
    while lo < hi and not value[lo].isalnum():
        lo += 1
    while hi > lo and not value[hi - 1].isalnum():
        hi -= 1
    return value[lo:hi]


def _map_text(selected: str, units: list[_Unit]) -> tuple[TextMapping, list[str]]:
    """Apply T1 or conservative T2; no positional substitution or alignment."""
    if selected.strip() == "".join(u.text for u in units).strip():
        return TextMapping.VERBATIM, [u.text for u in units]
    matches = list(re.finditer(r"\s*\S+", selected))
    texts = [m.group() for m in matches]
    if texts:
        texts[-1] += selected[matches[-1].end() :]
    if len(texts) == len(units) and all(
        token_key(t.strip()) and token_key(t.strip()) == token_key(u.text.strip())
        for t, u in zip(texts, units, strict=True)
    ):
        return TextMapping.TOKEN, texts
    return TextMapping.COARSE, []


def _word_anchors(
    segment_id: uuid.UUID, body: str, units: list[_Unit], texts: list[str],
) -> tuple[WordAnchor, ...]:
    """Walk mapped text, allowing only the owning piece's outer whitespace delta."""
    joined = "".join(texts)
    if joined.strip() != body.strip():
        return ()
    position = len(body) - len(body.lstrip()) - (len(joined) - len(joined.lstrip()))
    anchors: list[WordAnchor] = []
    for unit, rendered in zip(units, texts, strict=True):
        lexical = rendered.strip()
        lo = position + len(rendered) - len(rendered.lstrip())
        hi = lo + len(lexical)
        if not lexical or not 0 <= lo < hi <= len(body) or body[lo:hi] != lexical:
            return ()
        anchors.append(WordAnchor(segment_id, unit.token_start, unit.token_end, lo, hi))
        position += len(rendered)
    return tuple(anchors)


def _usable_words(words: list[WordToken], raw_text: str) -> bool:
    """The E3 test: tokens that reconcatenate to the raw text and hold text."""
    return reconcatenates(words, raw_text) and any(w.text.strip() for w in words)


def _ruled(emission: Emission) -> bool:
    """True when an operator ruling covers the emission: its own word-range
    ruling (split children only) or the line's whole-segment one."""
    return emission.seg_override is not None or emission.range_override is not None


def _projected_units(emission: Emission) -> list[_Unit] | None:
    """The word units the projection times one by one, or ``None`` when the
    emission stays one coarse piece (a ruling, no usable words, or a split
    child whose stored range no longer fits its line's words).

    A split child's units cover only its own words, in the parent's token
    coordinates, so its pieces and anchors match the parent's word marks.
    """
    if _ruled(emission):
        return None
    words = validated_words(emission.seg, min_words=1)
    if words is None or not _usable_words(words, emission.seg.raw_text):
        return None
    child = emission.child
    if child is None:
        return _word_units(words)
    if not 0 <= child.word_start < child.word_end <= len(words):
        return None
    piece = words[child.word_start:child.word_end]
    if not any(w.text.strip() for w in piece):
        return None
    return _word_units(piece, token_start=child.word_start)


def _coarse_anchors(emission: Emission, selected: str) -> tuple[WordAnchor, ...]:
    """Prepare E1/E2 provenance without adding attribution evidence or brackets."""
    words = validated_words(emission.seg, min_words=1)
    if words is None:
        return ()
    child = emission.child
    if child is not None:
        if not 0 <= child.word_start < child.word_end <= len(words):
            return ()
        units = _word_units(words[child.word_start:child.word_end], token_start=child.word_start)
        texts = [unit.text for unit in units]
    else:
        if not _usable_words(words, emission.seg.raw_text):
            return ()
        units = _word_units(words)
        mapping, texts = _map_text(selected, units)
        if mapping is TextMapping.COARSE:
            return ()
    return _word_anchors(emission.seg.id, selected, units, texts)


def selected_text(emission: Emission, text: TranscriptText) -> str:
    """The text an emission shows, exactly as the console island renders it."""
    return (
        emission.child.text if emission.child is not None else resolve_body(
            emission.seg, emission.review.corrected_text if emission.review else None, text
        )
    )


def word_unit_times(emission: Emission) -> dict[tuple[int, int], tuple[float, float]]:
    """Each word unit's (start, end), keyed by its token range, for an emission
    the turn projection times word by word (#872).

    Empty for the emissions it keeps as one coarse piece (an operator ruling on
    the line or the split piece, no usable word timings): there, as in the turns
    exports, the line's own interval stands. A split piece with no ruling is
    timed over its own words (#901).
    """
    units = _projected_units(emission)
    if units is None:
        return {}
    return {(unit.token_start, unit.token_end): (unit.start, unit.end) for unit in units}


# Why a line's words can't take clean-up marks, in the console's words (#880).
# Marks sit on the words as first heard, so a line whose shown text no longer
# lines up with them is refused, and the reason names who changed the text.
UNMARKABLE_NO_TIMINGS = (
    "This line has no recorded word timings, so its words can't be marked. "
    "You can still edit or verify the line."
)
UNMARKABLE_EDITED = (
    "You changed the words in this line. Clean-up marks sit on the words as they "
    "were first heard, so they can't be placed on your edited text. You can still "
    "edit or verify the line."
)
UNMARKABLE_CORRECTED = (
    "A correction rule changed this line's words automatically, so its words "
    "can't be marked. You can still edit or verify the line."
)
UNMARKABLE_MISALIGNED = (
    "This line's word timings don't match its text, so its words can't be marked. "
    "You can still edit or verify the line."
)
UNMARKABLE_PIECE = (
    "Voxint can't line this piece's words up with the recording, so they can't be "
    "marked. You can still verify the line or change the piece's speaker."
)
UNMARKABLE_REWORDED = (
    "Voxint reworded this line after transcription, so its words no longer line "
    "up with the recording and can't be marked. You can still edit or verify the line."
)


def _unmarkable_reason(emission: Emission, text: TranscriptText) -> str:
    """Who changed a line's shown text away from its recorded words: the
    operator's edit, a correction rule, or Voxint's own rewording."""
    if emission.child is not None:
        # A split piece whose stored word range no longer fits its line: a data
        # fault, never the operator's edit or a rewording (#880 review L6).
        return UNMARKABLE_PIECE
    if text is TranscriptText.RAW:
        return UNMARKABLE_MISALIGNED
    review = emission.review
    edited = review is not None and review.corrected_text is not None
    if text is TranscriptText.CORRECTED and edited:
        return UNMARKABLE_EDITED
    if trace_has_entries(emission.seg.correction_trace):
        return UNMARKABLE_CORRECTED
    return UNMARKABLE_REWORDED


def emission_anchors(emission: Emission, *, text: TranscriptText) -> EmissionAnchors:
    """Mirror projection provenance, with offsets in the whole shown emission."""
    selected = selected_text(emission, text)
    words = validated_words(emission.seg, min_words=1)
    no_timings = UNMARKABLE_NO_TIMINGS
    changed = _unmarkable_reason(emission, text)
    if (
        emission.child is not None or emission.seg_override is not None
        or emission.range_override is not None
    ):
        anchors = _coarse_anchors(emission, selected)
    elif words is None or not _usable_words(words, emission.seg.raw_text):
        return EmissionAnchors((), no_timings)
    else:
        units = _word_units(words)
        mapping, texts = _map_text(selected, units)
        if mapping is TextMapping.COARSE:
            return EmissionAnchors((), changed)
        anchors = _word_anchors(emission.seg.id, selected, units, texts)
    return EmissionAnchors(anchors, None if anchors else changed if words else no_timings)


@dataclass
class _EmissionUnits:
    """Prepared emission; supported evidence remains separate from inference."""

    emission: Emission
    selected: str
    existing: _Identity
    coarse_rule: PieceRule | None
    units: list[_Unit]
    supported: list[_Identity | None]
    identities: list[_Identity]
    doubts: list[SpeakerDoubt | None]


def project_turns(
    emissions: Iterable[Emission],
    turns: Sequence[TurnSpan],
    states: Mapping[str, LabelState],
    *,
    text: TranscriptText,
) -> list[SpeakerTurn]:
    """Apply E1-E6 and T1-T2 in walk order, grouping by canonical identity.

    Supported brackets may cross emissions but never E1/E2/E3 barriers. Inferred
    units never become evidence. Empty pieces do not split turns. Timings are
    retained as supplied, without sorting, deduplicating or clamping pieces.
    """
    lookup = _TurnLookup(turns)
    prepared: list[_EmissionUnits] = []
    for emission in emissions:
        seg, child = emission.seg, emission.child
        selected = selected_text(emission, text)
        existing = _existing_identity(emission)
        rule: PieceRule | None = None
        projected = _projected_units(emission)
        if child is not None and _ruled(emission):
            # A ruled split piece (its own range ruling or the line's whole one).
            rule = PieceRule.SPLIT_CHILD
        elif _ruled(emission):
            # The walk only attaches a range override to a split child (E1).
            # Should one ever arrive on a whole segment, it is still an
            # operator ruling: stay coarse under it, never subdivide.
            rule = PieceRule.SEGMENT_OVERRIDE
        elif projected is None:
            rule = PieceRule.NO_WORDS
        units = projected if rule is None and projected is not None else []
        supported = []
        doubts: list[SpeakerDoubt | None] = []

        def identity_of(label: str, emission: Emission = emission) -> IdentityKey:
            return _label_identity(emission.names, states.get(label), label)[0]

        for unit in units:
            covering = lookup.covering(unit)
            label = lookup.label(unit, covering)
            supported.append(
                _label_identity(emission.names, states.get(label), label)
                if label is not None
                else None
            )
            doubts.append(
                speaker_doubt(unit.start, unit.end, covering, identity_of)
                if label is not None
                # A run with no turns at all (diarization found nobody, or
                # it predates the ledger) says nothing about any one word.
                else SpeakerDoubt.UNSUPPORTED if lookup.turns else None
            )
        prepared.append(
            _EmissionUnits(
                emission,
                selected,
                existing,
                rule,
                units,
                supported,
                [s if s is not None else existing for s in supported],
                # A line no turn touches already shows its own fallback
                # speaker; dotting every word of it would add only noise.
                doubts if _line_touched(lookup, emission, supported) else [None] * len(units),
            )
        )

    # Two passes record nearest original evidence only, never inferred brackets.
    previous: _Identity | None = None
    left: dict[tuple[int, int], _Identity | None] = {}
    for i, item in enumerate(prepared):
        if item.coarse_rule is not None:
            previous = None
        for j, supported_identity in enumerate(item.supported):
            left[i, j] = previous
            if supported_identity is not None:
                previous = supported_identity
    following: _Identity | None = None
    for i in range(len(prepared) - 1, -1, -1):
        item = prepared[i]
        if item.coarse_rule is not None:
            following = None
        for j in range(len(item.units) - 1, -1, -1):
            supported_identity = item.supported[j]
            preceding = left[i, j]
            if supported_identity is not None:
                following = supported_identity
            elif preceding is not None and following is not None and preceding[0] == following[0]:
                item.identities[j] = preceding
                if item.doubts[j] is not None:
                    item.doubts[j] = SpeakerDoubt.INFERRED

    all_pieces: list[tuple[_Identity, TurnPiece]] = []
    for item in prepared:
        mapping, texts = (
            _map_text(item.selected, item.units) if item.units else (TextMapping.COARSE, [])
        )
        rule = item.coarse_rule
        identity = item.existing
        if rule is None:
            if len({identity[0] for identity in item.identities}) == 1:
                rule = PieceRule.SINGLE_IDENTITY
                identity = item.identities[0]
            elif mapping is not TextMapping.COARSE:
                rule = PieceRule.WORD_LEVEL
            else:
                rule = PieceRule.UNMAPPED_TEXT
        emitted: list[tuple[_Identity, TurnPiece]] = []
        if mapping is not TextMapping.COARSE:
            for j, (unit, body) in enumerate(zip(item.units, texts, strict=True)):
                emitted.append(
                    (
                        item.identities[j],
                        TurnPiece(
                            body, unit.start, unit.end, True, j == 0, rule, mapping,
                            _word_anchors(item.emission.seg.id, body, [unit], [body]),
                            item.emission.seg.id,
                            item.emission.child.word_start if item.emission.child else None,
                            item.existing[0],
                            item.doubts[j],
                        ),
                    )
                )
        else:
            # A coarse piece. An unruled split piece never lands here with
            # projected units: its text is the stripped join of its own tokens
            # (derive_children), so T1 always maps it. Should that ever change,
            # this piece would carry no segment_id (no editor note) and no
            # anchors (its Omit marks skipped in the turns layouts) while the
            # segment layouts still applied them (#901 review L2).
            seg, child = item.emission.seg, item.emission.child
            emitted.append(
                (
                    identity,
                    TurnPiece(
                        item.selected,
                        child.start_seconds if child else seg.start_seconds,
                        child.end_seconds if child else seg.end_seconds,
                        False,
                        True,
                        rule,
                        TextMapping.COARSE,
                        _coarse_anchors(item.emission, item.selected)
                        if rule in (PieceRule.SPLIT_CHILD, PieceRule.SEGMENT_OVERRIDE)
                        else (),
                    ),
                )
            )
        all_pieces.extend(emitted)
    return _group_pieces(all_pieces)


def _group_pieces(emitted: Iterable[tuple[_Identity, TurnPiece]]) -> list[SpeakerTurn]:
    """Skip empty pieces and group adjacent canonical identities."""
    groups: list[tuple[_Identity, list[TurnPiece]]] = []
    for identity, piece in emitted:
        if not piece.text.strip():
            continue
        if not groups or groups[-1][0][0] != identity[0]:
            groups.append((identity, []))
        groups[-1][1].append(piece)
    return [SpeakerTurn(identity[0], identity[1], tuple(pieces)) for identity, pieces in groups]


@dataclass(frozen=True)
class SegmentTurnSlice:
    """One speaker's share of a segment the projection splits (#742)."""

    speaker: str
    text: str
    start_seconds: float


def _segment_runs(
    turns: Iterable[SpeakerTurn],
) -> dict[LineKey, list[tuple[IdentityKey, str, list[TurnPiece]]]]:
    """Each divided line's word pieces, grouped by identity in order, keyed by
    segment and split child (:data:`LineKey`).

    A whole segment appears only when its word-level pieces (E5) carry two or
    more identities. An unruled split piece (#901) also appears when its words
    hold one voice other than the one its line prints under (E4), so that voice
    reaches every export. A ruled piece (E1) and every other rule keep one
    identity per emission and never appear.
    """
    runs: dict[LineKey, list[tuple[IdentityKey, str, list[TurnPiece]]]] = {}
    line_identity: dict[LineKey, IdentityKey | None] = {}
    for turn in turns:
        for piece in turn.pieces:
            segment_id = piece.segment_id
            if segment_id is None:
                continue
            if piece.word_start is None:
                if piece.rule is not PieceRule.WORD_LEVEL:
                    continue
            elif piece.rule not in (PieceRule.WORD_LEVEL, PieceRule.SINGLE_IDENTITY):
                continue
            key: LineKey = (segment_id, piece.word_start)
            line_identity.setdefault(key, piece.line_identity)
            slices = runs.setdefault(key, [])
            if slices and slices[-1][0] == turn.identity_key:
                slices[-1][2].append(piece)
            else:
                slices.append((turn.identity_key, turn.speaker, [piece]))
    out: dict[LineKey, list[tuple[IdentityKey, str, list[TurnPiece]]]] = {}
    for key, slices in runs.items():
        identities = {identity for identity, *_ in slices}
        if len(identities) > 1 or (key[1] is not None and identities != {line_identity[key]}):
            out[key] = slices
    return out


# A change of voice is never cut next to a word the editor flags as doubtful.
# OVERLAP does not block: on the AMI test meetings, blocking it too left 13.7%
# of words under the wrong speaker against 5.4% without, for cut precision of
# 90% against 83% (docs/speaker-eval.md, "Per-speaker lines").
CUT_BLOCKING_DOUBTS = SHOWN_DOUBTS


def voice_cut_indices(
    turns: Iterable[SpeakerTurn], *, blocking: frozenset[SpeakerDoubt] = CUT_BLOCKING_DOUBTS
) -> dict[uuid.UUID, tuple[int, ...]]:
    """Where to cut each whole line so every piece has one voice (#935).

    Reads the word-level pieces of unsplit lines (E5) from a projection and
    returns, per segment, the ascending word indices at which the canonical
    identity changes between adjacent words. A change is left uncut when either
    word carries a doubt in ``blocking`` (:data:`CUT_BLOCKING_DOUBTS` by
    default): a close hand-off, an inferred or an unsupported word keeps the
    line whole there. An overlap alone does not.
    There is no minimum piece length: a one-word reply is its own piece.
    Identities are canonical keys, never display names, so two labels resolved
    to one person never cut. Each index is a word unit's first token. The caller
    must still check the segment is splittable
    (:func:`voxint.adjudication.splits.splittable_words`): a line whose text was
    rewritten but still maps word for word, or that a correction rule fired on,
    projects to word pieces here yet refuses a cut.
    """
    by_segment: dict[uuid.UUID, list[tuple[IdentityKey, TurnPiece]]] = {}
    for turn in turns:
        for piece in turn.pieces:
            if (
                piece.segment_id is None
                or piece.word_start is not None
                or piece.rule is not PieceRule.WORD_LEVEL
                or not piece.anchors
            ):
                continue
            by_segment.setdefault(piece.segment_id, []).append((turn.identity_key, piece))
    out: dict[uuid.UUID, tuple[int, ...]] = {}
    for segment_id, pieces in by_segment.items():
        cuts: list[int] = []
        for (before, left), (after, right) in itertools.pairwise(pieces):
            if before == after:
                continue
            if left.doubt in blocking or right.doubt in blocking:
                continue
            index = right.anchors[0].token_start
            if index > 0 and (not cuts or index > cuts[-1]):
                cuts.append(index)
        if cuts:
            out[segment_id] = tuple(cuts)
    return out


def segment_turn_slices(
    turns: Iterable[SpeakerTurn],
) -> dict[LineKey, tuple[SegmentTurnSlice, ...]]:
    """The lines the turn projection gives to other voices than their own, in
    order, keyed by segment and split child.

    See :func:`_segment_runs` for which lines appear. Text is the pieces'
    own, joined and trimmed, so it matches what an export prints before its
    filters run.
    """
    return {
        key: tuple(
            SegmentTurnSlice(
                speaker, "".join(p.text for p in pieces).strip(), pieces[0].start_seconds,
            )
            for _, speaker, pieces in slices
        )
        for key, slices in _segment_runs(turns).items()
    }


def emission_words(emission: Emission, *, text: TranscriptText) -> tuple[TimedWord, ...]:
    """The words an emission shows, each with its recorded timing (#872).

    Present only when the shown text lines up with the recorded words by the
    same T1/T2 rule the turn projection uses: a split child's words are its own
    range of the parent's, and any other emission needs usable words and a
    mapped text. Otherwise empty, so nothing downstream guesses a timing.
    """
    words = validated_words(emission.seg, min_words=1)
    if words is None:
        return ()
    selected = selected_text(emission, text)
    child = emission.child
    if child is not None:
        if not 0 <= child.word_start < child.word_end <= len(words):
            return ()
        units = _word_units(words[child.word_start:child.word_end], token_start=child.word_start)
    else:
        if not _usable_words(words, emission.seg.raw_text):
            return ()
        units = _word_units(words)
    mapping, texts = _map_text(selected, units)
    if mapping is TextMapping.COARSE:
        return ()
    return tuple(
        TimedWord(body, unit.start, unit.end, (unit.token_start, unit.token_end))
        for unit, body in zip(units, texts, strict=True)
        if body.strip()
    )


def line_key(emission: Emission) -> LineKey:
    """The editor line an emission renders: its segment, and the split child's
    first word (``None`` for a whole line)."""
    return emission.seg.id, emission.child.word_start if emission.child is not None else None


def _piece_word(piece: TurnPiece) -> TimedWord:
    """A timed word piece as a word, keyed by its token range when anchored."""
    anchor = piece.anchors[0] if piece.anchors else None
    tokens = (anchor.token_start, anchor.token_end) if anchor is not None else None
    return TimedWord(piece.text, piece.start_seconds, piece.end_seconds, tokens)


def _voice_key(identity: IdentityKey | None, speaker: str) -> IdentityKey:
    """The key that tells two voices apart: the projection's identity key.

    Lines built outside :func:`walk_lines` (synthetic export lines in tests)
    carry no identity, and only there the shown name stands in for it.
    """
    return identity if identity is not None else ("name", speaker)


def _voice_parts(
    line: TranscriptLine,
    runs: Sequence[tuple[IdentityKey | None, str, Sequence[TimedWord]]],
) -> tuple[VoicePart, ...]:
    """Time each speaker's share of one divided line.

    The first share starts at the line's start and the last ends at its end.
    Between shares, a share starts at its first word and ends at its last
    word's end, never after the next share starts. Times are clamped into the
    line so a stray word timing cannot run a share outside it.
    """
    starts: list[float] = []
    for index, (_, _, words) in enumerate(runs):
        if index == 0:
            starts.append(line.start_seconds)
        else:
            first = min(max(words[0].start_seconds, starts[-1]), line.end_seconds)
            starts.append(first)
    parts: list[VoicePart] = []
    for index, (identity, speaker, words) in enumerate(runs):
        start = starts[index]
        if index == len(runs) - 1:
            end = line.end_seconds
        else:
            end = min(max(max(w.end_seconds for w in words), start), starts[index + 1])
        parts.append(VoicePart(
            start, end, speaker, "".join(w.text for w in words).strip(), tuple(words),
            identity,
        ))
    return tuple(parts)


def _ordinary_piece(line: TranscriptLine) -> TranscriptLine:
    """A split piece whose words all belong to one voice other than its line's
    prints as an ordinary line under that voice (#901): that voice becomes the
    line's ``speaker`` and there are no voice parts, so every export (json's
    ``speaker`` included) names it. ``voiced_by`` keeps the fact that the
    downloads moved the piece, for the editor's note. A whole line, or a piece
    with two or more voices, is returned unchanged.
    """
    if line.word_start is None or len(line.voice_parts) != 1:
        return line
    part = line.voice_parts[0]
    return replace(
        line, speaker=part.speaker, voice_parts=(),
        voiced_by=_voice_key(part.identity, part.speaker),
    )


def _remap_words(text: str, kept: Sequence[TimedWord]) -> tuple[TimedWord, ...]:
    """Map rewritten text onto the kept words by the T1/T2 rule, else nothing."""
    units: list[_Unit] = []
    for word in kept:
        if word.tokens is None:
            return ()
        units.append(_Unit(word.start_seconds, word.end_seconds, word.text, *word.tokens))
    if not units:
        return ()
    mapping, texts = _map_text(text, units)
    if mapping is TextMapping.COARSE:
        return ()
    return tuple(
        TimedWord(body, unit.start, unit.end, (unit.token_start, unit.token_end))
        for unit, body in zip(units, texts, strict=True)
        if body.strip()
    )


def filter_export_line(
    line: TranscriptLine, *, omitted: Set[tuple[int, int]],
) -> TranscriptLine:
    """Bring an export line's word evidence in line with its marks-applied text.

    ``line.text`` (and its times) already have the Omit-marked words removed;
    ``omitted`` names those words by token range. The kept words take the
    rewritten text by the T1/T2 rule, so captions and voice parts print
    exactly the filtered words, with their recorded times. A voice part left
    with no word drops, and neighbours by the same voice then join; when the
    line's own speaker is all that is left, it is an ordinary line again. When
    the rewritten text no longer maps onto the kept words, the line keeps no
    word evidence and stays whole under its speaker, as the projection's E6
    rule does. A split piece left with one voice other than its line's prints
    as an ordinary line under that voice (:func:`_ordinary_piece`).
    """
    kept = [word for word in line.words if word.tokens not in omitted]
    words = _remap_words(line.text, kept)
    if not line.voice_parts:
        return replace(line, words=words)
    if not words:
        return replace(line, words=(), voice_parts=())
    by_tokens = {word.tokens: word for word in words}
    # Voices compare by identity key, as _segment_runs does: two voices that
    # show the same name stay two voices (#901 review M2).
    runs: list[tuple[IdentityKey, str, list[TimedWord]]] = []
    for part in line.voice_parts:
        shown = [by_tokens[w.tokens] for w in part.words if w.tokens in by_tokens]
        if not shown:
            continue
        key = _voice_key(part.identity, part.speaker)
        if runs and runs[-1][0] == key:
            runs[-1][2].extend(shown)
        else:
            runs.append((key, part.speaker, shown))
    if len(runs) == 1 and runs[0][0] == _voice_key(line.identity, line.speaker):
        return replace(line, words=words, voice_parts=())
    return _ordinary_piece(replace(line, words=words, voice_parts=_voice_parts(line, runs)))


def export_walk(
    session: Session, run_id: uuid.UUID, *, text: TranscriptText,
) -> tuple[list[Emission], list[TranscriptLine]]:
    """The walk's emissions and their export lines, paired by position.

    See :func:`export_lines`; the emissions let a caller place clean-up marks
    on the same walk (#872).
    """
    states, spans, emissions = load_turn_inputs(session, run_id)
    turns = project_turns(emissions, spans, states, text=text)
    return emissions, walk_lines(emissions, turns, text=text)


def walk_lines(
    emissions: Sequence[Emission], turns: Iterable[SpeakerTurn], *, text: TranscriptText,
) -> list[TranscriptLine]:
    """:func:`export_walk`'s lines from a walk the caller already projected.

    ``turns`` must be ``project_turns`` over these ``emissions`` with the same
    ``text``. A split piece whose words all belong to one other voice comes
    back as an ordinary line under that voice (:func:`_ordinary_piece`).
    """
    lines = transcript_lines(emissions, text=text)
    runs = _segment_runs(turns)
    out: list[TranscriptLine] = []
    for emission, line in zip(emissions, lines, strict=True):
        segment_runs = runs.get(line_key(emission))
        line = replace(line, identity=emission_identity(emission)[0])
        out.append(_ordinary_piece(replace(
            line,
            words=emission_words(emission, text=text),
            voice_parts=_voice_parts(line, [
                (identity, speaker, [_piece_word(piece) for piece in pieces])
                for identity, speaker, pieces in segment_runs
            ]) if segment_runs else (),
        )))
    return out


def export_lines(
    session: Session, run_id: uuid.UUID, *, text: TranscriptText,
) -> list[TranscriptLine]:
    """The segment-level export lines with their word evidence (#872).

    The same lines as :func:`attributed_transcript`, from one walk, each
    carrying its timed words and, when the word-level speaker turns divide a
    whole segment, each speaker's share. The reading layouts and these lines
    therefore agree on who said which words.

    The evidence is unfiltered. ``marks=apply`` rewrites a line's text and
    then runs :func:`filter_export_line`, so its words and voice parts drop
    the same words; any other filter that reaches these layouts must do the
    same, or the evidence would bring dropped words back.
    """
    return export_walk(session, run_id, text=text)[1]


def coarse_turns(emissions: Iterable[Emission], texts: Sequence[str]) -> list[SpeakerTurn]:
    """Project translated text by emission order, retaining split-child rulings.

    Translation bypasses word evidence. Counts must agree, including empty
    translations; each non-empty body is one atomic coarse piece.
    """
    pieces: list[tuple[_Identity, TurnPiece]] = []
    for emission, body in zip(emissions, texts, strict=True):
        interval = emission.child if emission.child is not None else emission.seg
        pieces.append((_existing_identity(emission), TurnPiece(
            body, interval.start_seconds, interval.end_seconds, False, True,
            PieceRule.TRANSLATION, TextMapping.COARSE,
        )))
    return _group_pieces(pieces)


def translated_turns(
    session: Session, run_id: uuid.UUID, texts: Sequence[str],
) -> list[SpeakerTurn]:
    """Load the attribution walk for a translation without loading word turns."""
    return coarse_turns(walk_attributions(session, run_id), texts)


def attributed_turns(
    session: Session,
    run_id: uuid.UUID,
    *,
    text: TranscriptText,
) -> list[SpeakerTurn]:
    """Load label states once and only turn timing columns, never embeddings."""
    states, turns, emissions = load_turn_inputs(session, run_id)
    return project_turns(emissions, turns, states, text=text)


def load_turn_inputs(
    session: Session, run_id: uuid.UUID,
) -> tuple[dict[str, LabelState], Sequence[TurnSpan], list[Emission]]:
    """Materialise one attribution walk for projection and emission consumers."""
    states = {s.label: s for s in label_states(session, run_id)}
    turns = session.execute(
        select(
            DiarizationTurn.turn_index,
            DiarizationTurn.start_seconds,
            DiarizationTurn.end_seconds,
            DiarizationTurn.label,
        )
        .where(DiarizationTurn.pipeline_run_id == run_id)
        .order_by(DiarizationTurn.turn_index)
    ).all()
    return states, turns, list(walk_attributions(session, run_id, states=states))
