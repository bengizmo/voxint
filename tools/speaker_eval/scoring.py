"""Pure scoring: DER, label-to-reference attribution, cross-recording metrics.

Nothing here touches a database, the network or a GPU. The definitions are in
``docs/speaker-eval.md``; the unit tests in
``tests/unit/test_speaker_eval_scoring.py`` pin them on hand-built cases.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment
from tools.speaker_eval.data import RefSegment, Uem

FRAME_SECONDS = 0.01

# Outcomes of one label after matching and auto-enrollment.
GROUNDED = "grounded"  # shown under a roster speaker with no review (grounded proposal)
LINKED = "linked"  # auto-enrollment linked it to an existing roster speaker
CREATED = "created"  # auto-enrollment created a new "Voice N"
UNRESOLVED = "unresolved"  # left for the operator
IDENTIFIED = frozenset({GROUNDED, LINKED})

# Operator-action floor: an unresolved label this long or longer costs an assign.
UNRESOLVED_ACTION_MIN_SECONDS = 5.0


# ---------------------------------------------------------------- DER


@dataclass(frozen=True)
class DerResult:
    """Seconds of scored reference speech and of each error kind."""

    total: float
    miss: float
    false_alarm: float
    confusion: float
    n_ref: int
    n_hyp: int
    mapping: dict[str, str]  # hypothesis label -> reference speaker

    @property
    def der(self) -> float:
        return (self.miss + self.false_alarm + self.confusion) / self.total if self.total else 0.0


def _frame(seconds: float) -> int:
    return round(seconds / FRAME_SECONDS)


def _activity(segments: Sequence[RefSegment], names: list[str], n: int) -> np.ndarray:
    matrix = np.zeros((len(names), n), dtype=bool)
    index = {name: i for i, name in enumerate(names)}
    for start, end, speaker in segments:
        matrix[index[speaker], max(0, _frame(start)) : min(n, _frame(end))] = True
    return matrix


def der(
    reference: Sequence[RefSegment],
    hypothesis: Sequence[RefSegment],
    uem: Uem | None = None,
    *,
    collar: float = 0.0,
    skip_overlap: bool = False,
) -> DerResult:
    """Frame-level (10 ms) diarization error rate with an optimal one-to-one
    speaker mapping (Hungarian assignment on co-occurring frames).

    ``collar`` removes frames within that many seconds either side of every
    reference boundary (the md-eval convention: 0.25 means a 0.5 s window).
    ``skip_overlap`` removes frames where two or more reference speakers talk.
    Overlapped reference frames otherwise count once per active speaker, as in
    md-eval and pyannote.metrics.
    """
    end = max([e for _, e, _ in reference] + [e for _, e, _ in hypothesis] + [0.0])
    n = math.ceil(end / FRAME_SECONDS) + 1
    ref_names = sorted({s for _, _, s in reference})
    hyp_names = sorted({s for _, _, s in hypothesis})
    ref = _activity(reference, ref_names, n)
    hyp = _activity(hypothesis, hyp_names, n)
    keep = np.ones(n, dtype=bool)
    if uem is not None:
        keep[:] = False
        keep[_frame(uem[0]) : _frame(uem[1])] = True
    if collar > 0:
        width = _frame(collar)
        for start, stop, _ in reference:
            for boundary in (start, stop):
                i = _frame(boundary)
                keep[max(0, i - width) : i + width] = False
    if skip_overlap:
        keep &= ref.sum(axis=0) <= 1
    ref = ref[:, keep]
    hyp = hyp[:, keep]
    cooc = ref.astype(np.int64) @ hyp.astype(np.int64).T
    if cooc.size:
        rows, cols = linear_sum_assignment(-cooc)
    else:
        rows, cols = np.zeros(0, dtype=int), np.zeros(0, dtype=int)
    n_ref = ref.sum(axis=0)
    n_hyp = hyp.sum(axis=0)
    correct = np.zeros(ref.shape[1], dtype=np.int64)
    for r, h in zip(rows, cols, strict=True):
        correct += ref[r] & hyp[h]
    miss = int(np.maximum(0, n_ref - n_hyp).sum())
    false_alarm = int(np.maximum(0, n_hyp - n_ref).sum())
    confusion = int((np.minimum(n_ref, n_hyp) - correct).sum())
    return DerResult(
        total=int(n_ref.sum()) * FRAME_SECONDS,
        miss=miss * FRAME_SECONDS,
        false_alarm=false_alarm * FRAME_SECONDS,
        confusion=confusion * FRAME_SECONDS,
        n_ref=len(ref_names),
        n_hyp=len(hyp_names),
        mapping={
            hyp_names[h]: ref_names[r]
            for r, h in zip(rows, cols, strict=True)
            if cooc[r, h] > 0
        },
    )


def sum_der(results: Iterable[DerResult]) -> DerResult:
    """Corpus DER: error seconds summed over recordings, not a mean of rates."""
    items = list(results)
    return DerResult(
        total=sum(r.total for r in items),
        miss=sum(r.miss for r in items),
        false_alarm=sum(r.false_alarm for r in items),
        confusion=sum(r.confusion for r in items),
        n_ref=sum(r.n_ref for r in items),
        n_hyp=sum(r.n_hyp for r in items),
        mapping={},
    )


# ---------------------------------------------------------------- label truth


@dataclass(frozen=True)
class LabelTruth:
    """The reference speaker behind one hypothesis label.

    Counted on 10 ms frames where exactly one reference speaker talks, so a
    backchannel under someone else's turn does not lower the purity.
    """

    gold: str | None  # dominant reference speaker; None if no single-speaker frame
    purity: float  # the dominant speaker's share of those frames
    seconds: float  # the label's total turn time
    by_speaker: dict[str, float] = field(default_factory=dict)  # seconds per reference speaker


def label_truth(
    reference: Sequence[RefSegment], turns: Sequence[RefSegment]
) -> dict[str, LabelTruth]:
    end = max([e for _, e, _ in reference] + [e for _, e, _ in turns] + [0.0])
    n = math.ceil(end / FRAME_SECONDS) + 1
    names = sorted({s for _, _, s in reference})
    ref = _activity(reference, names, n)
    single = ref.sum(axis=0) == 1
    who = np.where(single, ref.argmax(axis=0), -1)
    seconds: dict[str, float] = defaultdict(float)
    evidence: dict[str, np.ndarray] = {}
    for start, stop, label in turns:
        seconds[label] += stop - start
        window = who[_frame(start) : min(n, _frame(stop))]
        window = window[window >= 0]
        counts = evidence.setdefault(label, np.zeros(len(names), dtype=np.int64))
        if len(window):
            counts += np.bincount(window, minlength=len(names))
    out: dict[str, LabelTruth] = {}
    for label, secs in seconds.items():
        counts = evidence[label]
        total = int(counts.sum())
        if total == 0:
            out[label] = LabelTruth(gold=None, purity=0.0, seconds=secs)
            continue
        top = int(counts.argmax())
        out[label] = LabelTruth(
            gold=names[top],
            purity=float(counts[top] / total),
            seconds=secs,
            by_speaker={
                names[i]: float(counts[i]) * FRAME_SECONDS for i in range(len(names)) if counts[i]
            },
        )
    return out


@dataclass(frozen=True)
class SpeakerCounts:
    """Per-recording over- and under-split bookkeeping on material labels."""

    ref_speakers: int
    labels: int
    material_labels: int  # labels with at least ``material_seconds`` of turns
    extra_labels: int  # material labels beyond one per reference speaker
    missing_speakers: int  # material reference speakers with no material label
    impure_labels: int  # material labels with purity under ``purity_floor``


def speaker_counts(
    reference: Sequence[RefSegment],
    truth: dict[str, LabelTruth],
    *,
    material_seconds: float = 10.0,
    purity_floor: float = 0.8,
) -> SpeakerCounts:
    material = {k: v for k, v in truth.items() if v.seconds >= material_seconds and v.gold}
    per_gold: dict[str, int] = defaultdict(int)
    for item in material.values():
        assert item.gold is not None
        per_gold[item.gold] += 1
    ref_seconds: dict[str, float] = defaultdict(float)
    for start, stop, speaker in reference:
        ref_seconds[speaker] += stop - start
    missing = [
        s for s, secs in ref_seconds.items() if secs >= material_seconds and s not in per_gold
    ]
    return SpeakerCounts(
        ref_speakers=len(ref_seconds),
        labels=len(truth),
        material_labels=len(material),
        extra_labels=sum(c - 1 for c in per_gold.values()),
        missing_speakers=len(missing),
        impure_labels=sum(1 for v in material.values() if v.purity < purity_floor),
    )


# ---------------------------------------------------------------- cross-recording


@dataclass(frozen=True)
class LabelRow:
    """One label's replayed outcome, joined with its reference truth.

    ``speaker`` is the roster speaker the label ends up under (None when
    unresolved); ``speaker_gold`` is the reference speaker the simulated
    operator named that roster speaker after: the gold of the label that
    created it. ``known`` means the label's gold speaker already had a roster
    speaker before this recording; ``repeat_in_recording`` means one was
    created earlier in this same recording.
    """

    recording: str
    label: str
    gold: str | None
    purity: float
    seconds: float
    eligible_turns: int
    eligible_seconds: float
    outcome: str
    reason: str
    speaker: int | None
    speaker_gold: str | None
    known: bool
    repeat_in_recording: bool
    similarity: float | None = None
    margin: float | None = None
    vote_agreement: float | None = None

    @property
    def identified(self) -> bool:
        return self.outcome in IDENTIFIED

    @property
    def correct(self) -> bool:
        return self.identified and self.speaker_gold == self.gold


def _seconds(rows: Iterable[LabelRow]) -> float:
    return sum(r.seconds for r in rows)


def _ratio(num: float, den: float) -> float:
    return num / den if den > 0 else 0.0


@dataclass(frozen=True)
class MatchSummary:
    labels: int
    hours: float
    precision_time: float
    precision_count: float
    recall_time: float
    recall_count: float
    wrong_identities: int
    wrong_identity_seconds: float
    attributed_hours: float
    false_identities_per_attributed_hour: float
    grounded: int
    grounded_wrong: int
    grounded_recall_time: float
    duplicates: int
    duplicate_seconds: float
    unresolved: int
    unresolved_share_time: float
    roster_size: int
    gold_speakers: int


def summarize(rows: Sequence[LabelRow], roster_size: int) -> MatchSummary:
    """Cross-recording identification metrics over labels with a gold speaker.

    An *identification* is a label shown under an existing roster speaker
    (grounded or auto-linked). Precision: the share of identifications that
    name the right person. Recall: the share of labels whose speaker was
    already enrolled that were identified correctly. A *duplicate* is a new
    roster speaker created for someone who already had one. Each by speech
    time and by label count.
    """
    scored = [r for r in rows if r.gold is not None]
    ids = [r for r in scored if r.identified]
    ok = [r for r in ids if r.correct]
    known = [r for r in scored if r.known]
    ok_known = [r for r in ok if r.known]
    grounded = [r for r in scored if r.outcome == GROUNDED]
    grounded_ok_known = [r for r in grounded if r.correct and r.known]
    duplicates = [
        r for r in scored if r.outcome == CREATED and (r.known or r.repeat_in_recording)
    ]
    unresolved = [r for r in scored if r.outcome == UNRESOLVED]
    wrong = [r for r in ids if not r.correct]
    attributed_hours = _seconds(ids) / 3600
    return MatchSummary(
        labels=len(scored),
        hours=_seconds(scored) / 3600,
        precision_time=_ratio(_seconds(ok), _seconds(ids)),
        precision_count=_ratio(len(ok), len(ids)),
        recall_time=_ratio(_seconds(ok_known), _seconds(known)),
        recall_count=_ratio(len(ok_known), len(known)),
        wrong_identities=len(wrong),
        wrong_identity_seconds=_seconds(wrong),
        attributed_hours=attributed_hours,
        false_identities_per_attributed_hour=_ratio(len(wrong), attributed_hours),
        grounded=len(grounded),
        grounded_wrong=sum(1 for r in grounded if not r.correct),
        grounded_recall_time=_ratio(_seconds(grounded_ok_known), _seconds(known)),
        duplicates=len(duplicates),
        duplicate_seconds=_seconds(duplicates),
        unresolved=len(unresolved),
        unresolved_share_time=_ratio(_seconds(unresolved), _seconds(scored)),
        roster_size=roster_size,
        gold_speakers=len({r.gold for r in scored}),
    )


@dataclass(frozen=True)
class OperatorActions:
    """Clicks to reach a fully named corpus with one-click console tools."""

    names: int  # one name per person, on the first roster speaker created for them
    merges: int  # one merge per further roster speaker created for the same person
    reassigns: int  # one reassign per wrong identification
    confirms: int  # one confirm per correct auto-link (grounded needs none)
    assigns: int  # one assign per unresolved label of 5 s or more
    small_unresolved: int  # unresolved labels under 5 s, reported, not counted
    ideal: int  # one name per gold speaker

    @property
    def total(self) -> int:
        return self.names + self.merges + self.reassigns + self.confirms + self.assigns


def operator_actions(rows: Sequence[LabelRow]) -> OperatorActions:
    scored = [r for r in rows if r.gold is not None]
    created = [r for r in scored if r.outcome == CREATED]
    first_per_gold = {r.gold for r in created}
    return OperatorActions(
        names=len(first_per_gold),
        merges=len(created) - len(first_per_gold),
        reassigns=sum(1 for r in scored if r.identified and not r.correct),
        confirms=sum(1 for r in scored if r.outcome == LINKED and r.correct),
        assigns=sum(
            1
            for r in scored
            if r.outcome == UNRESOLVED and r.seconds >= UNRESOLVED_ACTION_MIN_SECONDS
        ),
        small_unresolved=sum(
            1
            for r in scored
            if r.outcome == UNRESOLVED and r.seconds < UNRESOLVED_ACTION_MIN_SECONDS
        ),
        ideal=len({r.gold for r in scored}),
    )
