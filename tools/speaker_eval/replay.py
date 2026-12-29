"""Offline replay of matching and auto-enrollment over cached runs.

For each recording in turn, on a roster that starts empty (a fresh install
with auto-enrollment on and no operator input), this does what the pipeline
does: the ``enhance_match`` stage's ``evaluate_run``, then the post-finalize
``auto_enroll_run``. The decisions come from production code:

- turn eligibility: ``matching.eligible_vectors_from_turns``
- label centroid: ``matching.label_centroid``
- proposal and grounded decision: ``matching.decide_label``
- roster centroid: ``matching.speaker_centroid``
- link-or-create decision: ``auto_enroll._cosine_match``

What the replay itself mirrors from ``auto_enroll_run`` (no pure entry point
exists for these yet; the fidelity gate checks them): which labels are open
(no grounded proposal), their order (most turn time first, label order on a
tie), the grounded-tier eligibility floors, one roster read per label, and
"no match means a new speaker". Roster speakers are numbered 1, 2, ... and
handed to production code as ``uuid.UUID(int=n)``, so id tie-breaks follow
creation order. Vectors are rounded to float32 where the database stores
them, so the replay compares the same numbers the database path does.
"""

from __future__ import annotations

import uuid
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import partial

import numpy as np
from tools.speaker_eval.data import RunRecord
from tools.speaker_eval.scoring import (
    CREATED,
    GROUNDED,
    LINKED,
    UNRESOLVED,
    LabelRow,
    LabelTruth,
)

from voxint.adjudication.resolver import Resolution
from voxint.speakers.auto_enroll import (
    AE_REASON_DEGENERATE_CENTROID,
    AE_REASON_MATCHED,
    AE_REASON_NO_ELIGIBLE_TURNS,
    AE_REASON_TOO_FEW_TURNS,
    AE_REASON_TOO_LITTLE_SPEECH,
    AMBIGUOUS_REASONS,
    _cosine_match,
)
from voxint.speakers.exemplar_validity import _Evidence, _grounded
from voxint.speakers.matching import (
    LabelDecision,
    MatchingGates,
    decide_label,
    eligible_vectors_from_turns,
    label_centroid,
    speaker_centroid,
)

OUTCOME_RESOLUTION = {
    GROUNDED: Resolution.GROUNDED_COSINE.value,
    LINKED: Resolution.AUTO_ENROLL.value,
    CREATED: Resolution.AUTO_ENROLL.value,
    UNRESOLVED: Resolution.UNRESOLVED.value,
}

# (recording, label, resolution, speaker numbered by first appearance or None)
OutcomeTuple = tuple[str, str, str, int | None]


def speaker_uuid(number: int) -> uuid.UUID:
    return uuid.UUID(int=number)


@dataclass
class Roster:
    """Roster speakers and their stored samples, keyed by creation number.

    Each sample records whether it counts toward matching, as
    ``exemplar_validity`` judges it with no human ruling: a created voice's
    sample counts, a link's only when it met the grounded tier.
    """

    samples: dict[int, list[tuple[str, np.ndarray, bool]]] = field(default_factory=dict)
    gold: dict[int, str | None] = field(default_factory=dict)

    def centroids(self, space: str) -> dict[uuid.UUID, np.ndarray]:
        out: dict[uuid.UUID, np.ndarray] = {}
        for number, samples in self.samples.items():
            centroid = speaker_centroid(v for s, v, counts in samples if s == space and counts)
            if centroid is not None:
                out[speaker_uuid(number)] = centroid
        return out

    def create(self, space: str, centroid: np.ndarray, gold: str | None) -> int:
        number = len(self.samples) + 1
        self.samples[number] = [(space, centroid.astype(np.float32), True)]
        self.gold[number] = gold
        return number

    def add_sample(self, number: int, space: str, centroid: np.ndarray, counts: bool) -> None:
        self.samples[number].append((space, centroid.astype(np.float32), counts))


@dataclass(frozen=True)
class ReplayResult:
    rows: list[LabelRow]
    roster: Roster

    @property
    def roster_size(self) -> int:
        return len(self.roster.samples)


@dataclass(frozen=True)
class _RecordingContext:
    run: RunRecord
    truth: dict[str, LabelTruth]
    roster: Roster
    known_before: set[str | None]
    created_here: set[str | None]
    totals: dict[str, float]

    def row(
        self,
        label: str,
        entries: list[tuple[np.ndarray, float]],
        outcome: str,
        reason: str,
        speaker: int | None,
        similarity: float | None = None,
        margin: float | None = None,
        vote_agreement: float | None = None,
    ) -> LabelRow:
        t = self.truth.get(label)
        gold = t.gold if t else None
        return LabelRow(
            recording=self.run.recording,
            label=label,
            gold=gold,
            purity=t.purity if t else 0.0,
            seconds=self.totals[label],
            eligible_turns=len(entries),
            eligible_seconds=sum(u for _, u in entries),
            outcome=outcome,
            reason=reason,
            speaker=speaker,
            speaker_gold=self.roster.gold.get(speaker) if speaker is not None else None,
            known=gold is not None and gold in self.known_before,
            repeat_in_recording=gold is not None and gold in self.created_here,
            similarity=similarity,
            margin=margin,
            vote_agreement=vote_agreement,
        )


def replay_recording(
    run: RunRecord,
    truth: dict[str, LabelTruth],
    roster: Roster,
    gates: MatchingGates,
) -> list[LabelRow]:
    """One recording through evaluate_run then auto_enroll_run; mutates ``roster``."""
    by_label, _mixed = eligible_vectors_from_turns(run.turns, gates)
    labels = sorted({t.label for t in run.turns})
    totals: dict[str, float] = defaultdict(float)
    for turn in run.turns:
        totals[turn.label] += turn.end_seconds - turn.start_seconds

    # enhance_match: one roster read per space for the whole recording.
    stage_rosters: dict[str, dict[uuid.UUID, np.ndarray]] = {}

    def _stage_roster(space: str) -> dict[uuid.UUID, np.ndarray]:
        if space not in stage_rosters:
            stage_rosters[space] = roster.centroids(space)
        return stage_rosters[space]

    decisions: dict[str, LabelDecision] = {}
    for label in labels:
        if label in by_label:
            label_space, label_entries = by_label[label]
            decisions[label] = decide_label(
                label, label_space, label_entries, partial(_stage_roster, label_space), gates
            )

    ctx = _RecordingContext(
        run=run,
        truth=truth,
        roster=roster,
        known_before=set(roster.gold.values()),
        created_here=set(),
        totals=totals,
    )
    rows: dict[str, LabelRow] = {}
    open_labels: list[str] = []
    for label in labels:
        decision = decisions.get(label)
        proposal = decision.proposal if decision else None
        if proposal is not None and proposal.grounded:
            rows[label] = ctx.row(
                label,
                by_label[label][1],
                GROUNDED,
                "grounded",
                proposal.speaker_id.int,
                proposal.similarity,
                proposal.margin,
                proposal.vote_agreement,
            )
        else:
            open_labels.append(label)

    # auto_enroll_run: open labels, most turn time first (stable on label order).
    for label in sorted(open_labels, key=lambda lbl: -totals[lbl]):
        skip: str | None = None
        space = ""
        entries: list[tuple[np.ndarray, float]] = []
        centroid: np.ndarray | None = None
        if label not in by_label:
            skip = AE_REASON_NO_ELIGIBLE_TURNS
        else:
            space, entries = by_label[label]
            if len(entries) < gates.grounded_min_turns:
                skip = AE_REASON_TOO_FEW_TURNS
            elif sum(u for _, u in entries) < gates.grounded_min_seconds:
                skip = AE_REASON_TOO_LITTLE_SPEECH
            else:
                centroid = label_centroid(entries, gates.turn_weight_cap_seconds)
                if centroid is None:
                    skip = AE_REASON_DEGENERATE_CENTROID
        if centroid is None:
            rows[label] = ctx.row(
                label, entries, UNRESOLVED, skip or AE_REASON_DEGENERATE_CENTROID, None
            )
            continue
        result = _cosine_match(centroid, roster.centroids(space), entries, gates)
        gold = truth[label].gold if label in truth else None
        number: int | None
        if result.matched_speaker_id is not None:
            number = result.matched_speaker_id.int
            outcome, reason = LINKED, AE_REASON_MATCHED
            evidence = _Evidence(
                decision="linked",
                similarity=result.similarity,
                margin=result.margin,
                vote_agreement=result.vote_agreement,
                eligible_turns=len(entries),
                eligible_seconds=sum(u for _, u in entries),
                roster_size=result.roster_size,
            )
            roster.add_sample(number, space, centroid, _grounded(evidence, gates))
        elif result.reason in AMBIGUOUS_REASONS:
            # Production leaves an unclear match for review (no new voice).
            number, outcome, reason = None, UNRESOLVED, result.reason
        else:
            number = roster.create(space, centroid, gold)
            outcome, reason = CREATED, result.reason
        rows[label] = ctx.row(
            label,
            entries,
            outcome,
            reason,
            number,
            result.similarity,
            result.margin,
            result.vote_agreement,
        )
        if outcome == CREATED:
            ctx.created_here.add(gold)
    return [rows[label] for label in labels]


def replay(
    runs: Sequence[tuple[RunRecord, dict[str, LabelTruth]]],
    gates: MatchingGates,
) -> ReplayResult:
    """All recordings in the given order, on a roster that starts empty."""
    roster = Roster()
    rows: list[LabelRow] = []
    for run, truth in runs:
        rows.extend(replay_recording(run, truth, roster, gates))
    return ReplayResult(rows=rows, roster=roster)


def canonical_outcomes(
    items: Sequence[tuple[str, str, str, object | None]],
) -> list[OutcomeTuple]:
    """Number each speaker by first appearance, so two runs whose speaker ids
    differ (database UUIDs, replay numbers) compare as equal tuples exactly
    when they make the same decisions and group labels into the same speakers.
    ``items`` must be in processing order: recordings in order, labels sorted."""
    numbers: dict[object, int] = {}
    out: list[OutcomeTuple] = []
    for recording, label, resolution, speaker in items:
        index: int | None = None
        if speaker is not None:
            index = numbers.setdefault(speaker, len(numbers) + 1)
        out.append((recording, label, resolution, index))
    return out


def replay_outcomes(result: ReplayResult) -> list[OutcomeTuple]:
    return canonical_outcomes(
        [(r.recording, r.label, OUTCOME_RESOLUTION[r.outcome], r.speaker) for r in result.rows]
    )
