"""Word units, the turn lookup, and the one rule for whose voice a split piece is.

The turn projection (:mod:`voxint.adjudication.turns`) times a line's words
against the diarization turns one word unit at a time. The attribution walk
(:func:`voxint.adjudication.attribution.walk_attributions`) needs the same
units and the same lookup to credit a split piece to its own voice (#935), and
it sits below the projection, so both live here.

**Piece voice.** A split piece (a :class:`~voxint.adjudication.splits.DerivedChild`)
is credited to the diarization label that holds most of its words' time:

* Only turn-supported word units vote. A unit's label is the covering turn
  with the greatest intersection (:meth:`TurnLookup.best`, ties to the lowest
  ``turn_index``), the same rule the projection uses for each word; it votes
  with that intersection, in seconds.
* The vote is over canonical identities (:func:`label_identity_key`): two
  labels resolved to one person pool their time.
* The winning identity is the one with the most time, counted in whole
  milliseconds, ties to the lowest turn index among its votes. The piece
  takes the label holding the most time inside it, by the same tie rule.
* A piece with no supported unit (no usable words, or no turn covers them)
  keeps its line's label: :func:`piece_label` returns ``None``.

Rulings are not read here: the walk skips the vote for a ruled piece and
applies rulings on top (word-range ruling > whole-segment ruling > piece label
> parent label).
"""

import uuid
from bisect import bisect_left, bisect_right
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

from sqlalchemy import select
from sqlalchemy.orm import Session

from voxint.adjudication.resolver import LabelState, Resolution
from voxint.adjudication.splits import (
    DerivedChild,
    WordToken,
    reconcatenates,
    validated_words,
)
from voxint.db.models import DiarizationTurn, TranscriptSegment

# The attribution rule's version (#935), folded into caches that store what
# the walk attributes (speaker insights), so an upgrade that changes the rule
# recomputes them.
ATTRIBUTION_RULE_VERSION = "piece-voice-v1"

# Resolutions whose speaker is the label's identity (mirrors winning_attribution).
SPEAKER_RESOLUTIONS = frozenset(
    {Resolution.HUMAN_ASSIGN, Resolution.GROUNDED_COSINE, Resolution.AUTO_ENROLL}
)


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


@dataclass(frozen=True)
class Unit:
    """Verbatim grouped tokens with a half-open range in the parent's words."""

    start: float
    end: float
    text: str
    token_start: int
    token_end: int


def word_units(words: list[WordToken], *, token_start: int = 0) -> list[Unit]:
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
    units: list[Unit] = []
    for group in groups:
        spoken = [w for w in group if w.text.strip()] or group
        units.append(
            Unit(
                spoken[0].start,
                max(w.end for w in spoken),
                "".join(w.text for w in group),
                token_start,
                token_start + len(group),
            )
        )
        token_start += len(group)
    return units


def _overlap(unit: Unit, turn: TurnSpan) -> float:
    return min(unit.end, turn.end_seconds) - max(unit.start, turn.start_seconds)


class TurnLookup:
    """Bisect starts and prefix maximum ends, independent of unit time order."""

    def __init__(self, turns: Sequence[TurnSpan]) -> None:
        self.turns = sorted(turns, key=lambda t: t.start_seconds)
        self.starts = [t.start_seconds for t in self.turns]
        self.ends: list[float] = []
        maximum = float("-inf")
        for turn in self.turns:
            maximum = max(maximum, turn.end_seconds)
            self.ends.append(maximum)

    def covering(self, unit: Unit) -> list[TurnSpan]:
        """Turns with positive overlap, or half-open containment for a point unit."""
        point = unit.start == unit.end
        lo = bisect_right(self.ends, unit.start)
        hi = bisect_right(self.starts, unit.start) if point else bisect_left(self.starts, unit.end)
        out: list[TurnSpan] = []
        for i in range(lo, hi):
            turn = self.turns[i]
            if turn.start_seconds <= unit.start < turn.end_seconds if point else _overlap(
                unit, turn
            ) > 0:
                out.append(turn)
        return out

    def best(self, unit: Unit, covering: Sequence[TurnSpan] | None = None) -> TurnSpan | None:
        """The covering turn with the greatest overlap, ties to the lowest index.
        Overlaps compare in whole :func:`milliseconds`, the vote's precision."""
        best: TurnSpan | None = None
        score = -1
        for turn in self.covering(unit) if covering is None else covering:
            overlap = milliseconds(_overlap(unit, turn))
            if (
                best is None
                or overlap > score
                or (overlap == score and turn.turn_index < best.turn_index)
            ):
                best, score = turn, overlap
        return best

    def label(self, unit: Unit, covering: Sequence[TurnSpan] | None = None) -> str | None:
        """The label of :meth:`best`, or ``None`` when no turn covers the unit."""
        best = self.best(unit, covering)
        return best.label if best is not None else None


def label_identity_key(state: LabelState | None, label: str | None) -> tuple[str, ...]:
    """A label's canonical identity: its speaker when one is attributed (a human
    assign, a grounded match or an auto-enroll), else the label itself with its
    resolution. Two labels resolved to one person share a key."""
    resolution = state.resolution if state else Resolution.UNRESOLVED
    if state is not None and state.speaker_id is not None and resolution in SPEAKER_RESOLUTIONS:
        return ("speaker", str(state.speaker_id))
    return ("label", label or "", resolution.value)


def usable_words(seg: TranscriptSegment) -> list[WordToken] | None:
    """The parent's validated words, or ``None`` when they are unusable for a
    vote (the projection's E3 test). Validate once per line, then pass them to
    :func:`piece_units` for each piece."""
    words = validated_words(seg, min_words=1)
    if words is None or not reconcatenates(words, seg.raw_text):
        return None
    if not any(w.text.strip() for w in words):
        return None
    return words


def piece_units(words: list[WordToken] | None, child: DerivedChild) -> list[Unit] | None:
    """A split piece's own word units in the parent's token coordinates, or
    ``None`` when the parent's words are unusable (``words`` is ``None``, see
    :func:`usable_words`) or the piece's range no longer fits them."""
    if words is None:
        return None
    if not 0 <= child.word_start < child.word_end <= len(words):
        return None
    piece = words[child.word_start : child.word_end]
    if not any(w.text.strip() for w in piece):
        return None
    return word_units(piece, token_start=child.word_start)


@dataclass
class _Tally:
    seconds: float = 0.0
    first_turn: int = 2**63

    def add(self, seconds: float, turn_index: int) -> None:
        self.seconds += seconds
        self.first_turn = min(self.first_turn, turn_index)

    def rank(self) -> tuple[int, int]:
        return milliseconds(self.seconds), -self.first_turn


def milliseconds(seconds: float) -> int:
    """A duration at the rule's precision. Durations are summed in binary
    floats, so 0.3 - 0.1 and 0.5 - 0.3 differ in the last bit; ranking whole
    milliseconds lets equal times tie and the turn index decide."""
    return round(seconds * 1000)


def vote_label(
    units: Iterable[Unit], lookup: TurnLookup, states: Mapping[str, LabelState]
) -> str | None:
    """The label most of these units' supported time belongs to, by the module's
    rule, or ``None`` when no unit is turn-supported."""
    by_identity: dict[tuple[str, ...], dict[str, _Tally]] = {}
    for unit in units:
        turn = lookup.best(unit)
        if turn is None:
            continue
        key = label_identity_key(states.get(turn.label), turn.label)
        tally = by_identity.setdefault(key, {}).setdefault(turn.label, _Tally())
        tally.add(max(_overlap(unit, turn), 0.0), turn.turn_index)
    if not by_identity:
        return None

    def total(labels: dict[str, _Tally]) -> tuple[int, int]:
        return (
            milliseconds(sum(t.seconds for t in labels.values())),
            -min(t.first_turn for t in labels.values()),
        )

    winner = max(by_identity.values(), key=total)
    return max(winner.items(), key=lambda item: item[1].rank())[0]


def piece_label(
    words: list[WordToken] | None,
    child: DerivedChild,
    lookup: TurnLookup,
    states: Mapping[str, LabelState],
) -> str | None:
    """The diarization label a split piece is credited to, or ``None`` when it
    keeps its line's label (no usable words, or none of them turn-supported).
    ``words`` is the line's :func:`usable_words`."""
    units = piece_units(words, child)
    if units is None:
        return None
    return vote_label(units, lookup, states)


def piece_labels(
    seg: TranscriptSegment,
    children: Sequence[DerivedChild],
    lookup: TurnLookup,
    states: Mapping[str, LabelState],
) -> list[str | None]:
    """Each piece's effective label: its vote, else the line's own label."""
    words = usable_words(seg)
    out: list[str | None] = []
    for child in children:
        voted = piece_label(words, child, lookup, states)
        out.append(voted if voted is not None else seg.diarization_label)
    return out


def turn_lookups_for_runs(
    session: Session, run_ids: Collection[uuid.UUID]
) -> dict[uuid.UUID, TurnLookup]:
    """One :class:`TurnLookup` per run, from one query over the runs' turns
    (timing columns only). A run with no turns gets an empty lookup."""
    grouped: dict[uuid.UUID, list[TurnSpan]] = {run_id: [] for run_id in run_ids}
    if run_ids:
        for row in session.execute(
            select(
                DiarizationTurn.pipeline_run_id,
                DiarizationTurn.turn_index,
                DiarizationTurn.start_seconds,
                DiarizationTurn.end_seconds,
                DiarizationTurn.label,
            ).where(DiarizationTurn.pipeline_run_id.in_(list(run_ids)))
        ):
            grouped[row.pipeline_run_id].append(row)
    return {run_id: TurnLookup(turns) for run_id, turns in grouped.items()}


__all__ = [
    "ATTRIBUTION_RULE_VERSION",
    "SPEAKER_RESOLUTIONS",
    "TurnLookup",
    "TurnSpan",
    "Unit",
    "label_identity_key",
    "milliseconds",
    "piece_label",
    "piece_labels",
    "piece_units",
    "turn_lookups_for_runs",
    "usable_words",
    "vote_label",
    "word_units",
]
