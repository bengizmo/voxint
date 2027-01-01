"""Pure scoring and replay bookkeeping of the speaker-eval harness (tools/speaker_eval).

Hand-built cases only: no network, GPU, database or corpus data.
"""

from __future__ import annotations

import dataclasses
import math
import uuid
from pathlib import Path

import numpy as np
import pytest
from tools.speaker_eval.__main__ import parse_gates
from tools.speaker_eval.data import RunRecord, Turn, format_rttm, parse_rttm, parse_uem
from tools.speaker_eval.fidelity import UnsafeDatabaseError, check_disposable_url, compare
from tools.speaker_eval.replay import canonical_outcomes, replay, replay_outcomes
from tools.speaker_eval.scoring import (
    CREATED,
    GROUNDED,
    LINKED,
    UNRESOLVED,
    LabelRow,
    LabelTruth,
    der,
    label_truth,
    operator_actions,
    speaker_counts,
    sum_der,
    summarize,
)

from voxint.speakers.matching import (
    MatchingGates,
    decide_label,
    eligible_vectors_from_turns,
    speaker_centroid,
)

# ---------------------------------------------------------------- DER


def test_der_perfect_hypothesis_scores_zero_whatever_the_label_names() -> None:
    ref = [(0.0, 2.0, "A"), (2.0, 4.0, "B")]
    hyp = [(0.0, 2.0, "spk1"), (2.0, 4.0, "spk0")]
    r = der(ref, hyp)
    assert r.der == 0.0
    assert r.total == pytest.approx(4.0)
    assert r.mapping == {"spk1": "A", "spk0": "B"}


def test_der_counts_miss_false_alarm_and_confusion() -> None:
    ref = [(0.0, 4.0, "A"), (4.0, 6.0, "B")]
    # A is found for 3 s (1 s missed); B's 2 s carry A's label (confusion);
    # 1 s of speech is hypothesised in silence (false alarm).
    hyp = [(1.0, 6.0, "x"), (6.0, 7.0, "x")]
    r = der(ref, hyp)
    assert r.total == pytest.approx(6.0)
    assert r.miss == pytest.approx(1.0)
    assert r.false_alarm == pytest.approx(1.0)
    assert r.confusion == pytest.approx(2.0)
    assert r.der == pytest.approx(4.0 / 6.0)


def test_der_scores_reference_overlap_once_per_speaker() -> None:
    ref = [(0.0, 2.0, "A"), (1.0, 2.0, "B")]  # 1 s of two people talking
    hyp = [(0.0, 2.0, "x")]
    r = der(ref, hyp)
    assert r.total == pytest.approx(3.0)
    assert r.miss == pytest.approx(1.0)  # only one voice hypothesised in the overlap
    assert r.confusion == 0.0
    skipped = der(ref, hyp, skip_overlap=True)
    assert skipped.total == pytest.approx(1.0)
    assert skipped.der == 0.0


def test_der_collar_removes_frames_either_side_of_each_reference_boundary() -> None:
    ref = [(0.0, 2.0, "A"), (2.0, 4.0, "B")]
    hyp = [(0.0, 2.2, "x"), (2.2, 4.0, "y")]  # boundary 0.2 s late
    assert der(ref, hyp).confusion == pytest.approx(0.2)
    forgiving = der(ref, hyp, collar=0.25)
    assert forgiving.confusion == 0.0
    # 0.25 s after 0.0, 0.25 s each side of 2.0 and before 4.0 are removed.
    assert forgiving.total == pytest.approx(4.0 - 0.25 - 0.5 - 0.25)


def test_der_uem_limits_the_scored_region() -> None:
    ref = [(0.0, 10.0, "A")]
    hyp = [(5.0, 10.0, "x")]
    assert der(ref, hyp).miss == pytest.approx(5.0)
    r = der(ref, hyp, uem=(5.0, 10.0))
    assert r.total == pytest.approx(5.0)
    assert r.der == 0.0


def test_der_with_no_hypothesis_is_all_miss() -> None:
    r = der([(0.0, 3.0, "A")], [])
    assert r.miss == pytest.approx(3.0)
    assert r.der == pytest.approx(1.0)
    assert r.n_hyp == 0


def test_der_mapping_is_one_to_one_and_optimal() -> None:
    # One hypothesis label covers both speakers; only the larger one maps to it.
    ref = [(0.0, 3.0, "A"), (3.0, 4.0, "B")]
    hyp = [(0.0, 4.0, "x")]
    r = der(ref, hyp)
    assert r.mapping == {"x": "A"}
    assert r.confusion == pytest.approx(1.0)


def test_sum_der_pools_seconds_not_rates() -> None:
    short = der([(0.0, 1.0, "A")], [])  # 100% DER on 1 s
    long_ = der([(0.0, 9.0, "A")], [(0.0, 9.0, "x")])  # 0% on 9 s
    assert sum_der([short, long_]).der == pytest.approx(0.1)


# ---------------------------------------------------------------- label truth


def test_label_truth_ignores_overlapped_frames_for_purity() -> None:
    ref = [(0.0, 4.0, "A"), (3.0, 4.0, "B"), (4.0, 5.0, "B")]
    turns = [(0.0, 5.0, "x")]
    t = label_truth(ref, turns)["x"]
    assert t.gold == "A"
    # Single-speaker frames: 3 s of A, 1 s of B; the A+B second is left out.
    assert t.purity == pytest.approx(0.75)
    assert t.seconds == pytest.approx(5.0)
    assert t.by_speaker == pytest.approx({"A": 3.0, "B": 1.0})


def test_label_truth_has_no_gold_when_only_overlap_or_silence_is_covered() -> None:
    ref = [(0.0, 2.0, "A"), (0.0, 2.0, "B")]
    out = label_truth(ref, [(0.0, 2.0, "x"), (5.0, 6.0, "y")])
    assert out["x"].gold is None
    assert out["y"].gold is None
    assert out["y"].seconds == pytest.approx(1.0)


def test_speaker_counts_reports_over_and_under_split() -> None:
    ref = [(0.0, 30.0, "A"), (30.0, 60.0, "B"), (60.0, 75.0, "C")]
    turns = [(0.0, 15.0, "x"), (15.0, 30.0, "y"), (30.0, 75.0, "z")]  # A split, C under B
    c = speaker_counts(ref, label_truth(ref, turns))
    assert c.ref_speakers == 3
    assert c.material_labels == 3
    assert c.extra_labels == 1
    assert c.missing_speakers == 1
    assert c.impure_labels == 1  # z is 2/3 B


# ---------------------------------------------------------------- cross-recording


def _row(
    outcome: str,
    gold: str | None,
    speaker_gold: str | None,
    seconds: float,
    *,
    known: bool = False,
    repeat: bool = False,
) -> LabelRow:
    return LabelRow(
        recording="r",
        label=f"{outcome}-{gold}-{seconds}",
        gold=gold,
        purity=1.0,
        seconds=seconds,
        eligible_turns=3,
        eligible_seconds=seconds,
        outcome=outcome,
        reason="",
        speaker=None if outcome == UNRESOLVED else 1,
        speaker_gold=speaker_gold,
        known=known,
        repeat_in_recording=repeat,
    )


ROWS = [
    _row(CREATED, "A", "A", 600.0),  # first sight of A
    _row(CREATED, "B", "B", 300.0),  # first sight of B
    _row(GROUNDED, "A", "A", 1800.0, known=True),
    _row(LINKED, "B", "B", 600.0, known=True),
    _row(LINKED, "B", "A", 300.0, known=True),  # wrong identity
    _row(CREATED, "A", "A", 120.0, known=True),  # duplicate of A
    _row(CREATED, "B", "B", 60.0, repeat=True),  # second B voice in one recording
    _row(UNRESOLVED, "A", None, 30.0, known=True),
    _row(UNRESOLVED, "B", None, 3.0, known=True),
    _row(UNRESOLVED, None, None, 4.0),  # no gold: not scored
]


def test_summarize_precision_recall_by_time_and_count() -> None:
    s = summarize(ROWS, roster_size=4)
    assert s.labels == 9
    assert s.precision_count == pytest.approx(2 / 3)
    assert s.precision_time == pytest.approx(2400 / 2700)
    known_seconds = 1800 + 600 + 300 + 120 + 30 + 3
    assert s.recall_count == pytest.approx(2 / 6)
    assert s.recall_time == pytest.approx(2400 / known_seconds)
    assert s.grounded == 1
    assert s.grounded_wrong == 0
    assert s.grounded_recall_time == pytest.approx(1800 / known_seconds)
    assert s.gold_speakers == 2
    assert s.roster_size == 4


def test_summarize_wrong_identities_duplicates_and_unresolved() -> None:
    s = summarize(ROWS, roster_size=4)
    assert s.wrong_identities == 1
    assert s.wrong_identity_seconds == pytest.approx(300.0)
    assert s.attributed_hours == pytest.approx(2700 / 3600)
    assert s.false_identities_per_attributed_hour == pytest.approx(1 / (2700 / 3600))
    assert s.duplicates == 2
    assert s.duplicate_seconds == pytest.approx(180.0)
    assert s.unresolved == 2
    scored_seconds = sum(r.seconds for r in ROWS if r.gold is not None)
    assert s.unresolved_share_time == pytest.approx(33.0 / scored_seconds)


def test_summarize_with_nothing_identified_does_not_divide_by_zero() -> None:
    s = summarize([_row(CREATED, "A", "A", 10.0)], roster_size=1)
    assert s.precision_time == 0.0
    assert s.recall_time == 0.0
    assert s.false_identities_per_attributed_hour == 0.0


def test_operator_actions_counts_each_click_kind() -> None:
    a = operator_actions(ROWS)
    assert a.names == 2  # A and B named once each
    assert a.merges == 2  # the duplicate A and the repeat B
    assert a.reassigns == 1
    assert a.confirms == 1  # the correct auto-link; grounded needs none
    assert a.assigns == 1  # the 30 s unresolved label; the 3 s one is not counted
    assert a.small_unresolved == 1
    assert a.ideal == 2
    assert a.total == 7


# ---------------------------------------------------------------- replay


def _vec(*xs: float) -> np.ndarray:
    v = np.zeros(8, dtype=np.float32)
    v[: len(xs)] = xs
    return v


def _turns(
    label: str, vector: np.ndarray, start: float, n: int = 4, length: float = 5.0
) -> list[Turn]:
    return [
        Turn(
            start_seconds=start + i * length,
            end_seconds=start + (i + 1) * length,
            label=label,
            overlap=False,
            overlap_seconds=0.0,
            snr_db=30.0,
            skip_reason=None,
            embedding=vector,
            embedding_space="test-space",
        )
        for i in range(n)
    ]


def _run(name: str, *labels: tuple[str, np.ndarray, int]) -> RunRecord:
    turns: list[Turn] = []
    start = 0.0
    for label, vector, n in labels:
        turns.extend(_turns(label, vector, start, n))
        start += n * 5.0
    return RunRecord(recording=name, turns=tuple(turns), num_speakers=None, duration_seconds=None)


A = _vec(1.0)
B = _vec(0.0, 1.0)


def test_replay_creates_then_grounds_returning_speakers() -> None:
    truth_1 = label_truth(
        [(0.0, 20.0, "alice"), (20.0, 40.0, "bob")],
        [(0.0, 20.0, "S0"), (20.0, 40.0, "S1")],
    )
    truth_2 = label_truth(
        [(0.0, 20.0, "bob"), (20.0, 40.0, "alice")],
        [(0.0, 20.0, "S0"), (20.0, 40.0, "S1")],
    )
    runs = [
        (_run("r1", ("S0", A, 4), ("S1", B, 4)), truth_1),
        (_run("r2", ("S0", B, 4), ("S1", A, 4)), truth_2),
    ]
    result = replay(runs, MatchingGates())
    outcomes = {(r.recording, r.label): (r.outcome, r.speaker_gold) for r in result.rows}
    # First recording: empty roster, S0 creates Voice 1; S1 (orthogonal to the
    # singleton roster, below its raised cosine floor) creates Voice 2.
    assert outcomes[("r1", "S0")] == (CREATED, "alice")
    assert outcomes[("r1", "S1")] == (CREATED, "bob")
    assert outcomes[("r2", "S0")] == (GROUNDED, "bob")
    assert outcomes[("r2", "S1")] == (GROUNDED, "alice")
    assert result.roster_size == 2
    assert replay_outcomes(result) == [
        ("r1", "S0", "auto_enroll", 1),
        ("r1", "S1", "auto_enroll", 2),
        ("r2", "S0", "grounded_cosine", 2),
        ("r2", "S1", "grounded_cosine", 1),
    ]


def test_replay_leaves_labels_under_the_auto_enroll_floor_unresolved() -> None:
    result = replay([(_run("r1", ("S0", A, 2)), {})], MatchingGates())
    (row,) = result.rows
    assert row.outcome == UNRESOLVED
    assert row.reason == "too_few_turns"
    assert result.roster_size == 0


def test_replay_links_a_close_voice_that_misses_the_grounded_tier() -> None:
    near_a = _vec(1.0, 0.0, 0.75)  # cosine 0.8 to A: links, never grounds at 3 turns
    runs: list[tuple[RunRecord, dict[str, LabelTruth]]] = [
        (_run("r1", ("S0", A, 4), ("S1", B, 4)), {}),
        (_run("r2", ("S0", near_a, 3)), {}),
    ]
    gates = MatchingGates(grounded_min_turns=3, grounded_min_cosine=0.9)
    result = replay(runs, gates)
    row = result.rows[-1]
    assert row.outcome == LINKED
    assert row.similarity == pytest.approx(0.8, abs=1e-6)
    assert len(result.roster.samples[row.speaker or 0]) == 2  # the link stored a sample


def test_canonical_outcomes_number_speakers_by_first_appearance() -> None:
    items = [
        ("r1", "a", "auto_enroll", "uuid-9"),
        ("r1", "b", "unresolved", None),
        ("r2", "a", "grounded_cosine", "uuid-3"),
        ("r2", "b", "auto_enroll", "uuid-9"),
    ]
    assert canonical_outcomes(items) == [
        ("r1", "a", "auto_enroll", 1),
        ("r1", "b", "unresolved", None),
        ("r2", "a", "grounded_cosine", 2),
        ("r2", "b", "auto_enroll", 1),
    ]


def test_compare_reports_each_differing_or_missing_label() -> None:
    replayed = [("r", "a", "auto_enroll", 1), ("r", "b", "unresolved", None)]
    real = [("r", "a", "auto_enroll", 1), ("r", "b", "auto_enroll", 2), ("r", "c", "x", None)]
    mismatches = compare(replayed, real)
    assert [(m.recording, m.label) for m in mismatches] == [("r", "b"), ("r", "c")]
    assert mismatches[1].replay is None


# ---------------------------------------------------------------- guards and formats


@pytest.mark.parametrize(
    "url",
    [
        "postgresql+psycopg://u:p@127.0.0.1:55432/voxint",
        "postgresql+psycopg://u:p@127.0.0.1:5432/voxint_test",
        "postgresql+psycopg://u:p@127.0.0.1/voxint_test",
        "postgresql+psycopg://u:p@127.0.0.1:55432/voxint_test?dbname=voxint",
        "postgresql+psycopg://u:p@127.0.0.1:55432/voxint_test?port=5432",
        "postgresql+psycopg://u:p@127.0.0.1:55432/voxint_test?host=elsewhere",
    ],
)
def test_fidelity_refuses_a_database_that_may_not_be_disposable(url: str) -> None:
    with pytest.raises(UnsafeDatabaseError):
        check_disposable_url(url)


def test_fidelity_accepts_a_named_test_database_on_another_port() -> None:
    url = check_disposable_url("postgresql+psycopg://u:p@127.0.0.1:55432/speaker_eval_test")
    assert url.database == "speaker_eval_test"


def test_rttm_round_trip_and_uem() -> None:
    segments = [(0.5, 2.25, "A"), (2.25, 3.0, "B")]
    # Three decimals, as RTTM is conventionally written; these values are exact.
    assert parse_rttm(format_rttm("rec", segments)) == segments
    assert parse_uem("EN2002a 1 0.000 1234.5\n") == (0.0, 1234.5)


def test_parse_gates_overrides_typed_fields() -> None:
    g = parse_gates(["min_cosine=0.55", "grounded_min_turns=4"])
    assert g.min_cosine == 0.55
    assert g.grounded_min_turns == 4
    assert isinstance(g.grounded_min_turns, int)
    assert g.min_margin == MatchingGates().min_margin
    with pytest.raises(SystemExit):
        parse_gates(["no_such_gate=1"])
    assert math.isfinite(g.min_vote_agreement)


# ---------------------------------------------------------------- production pure cores


def test_eligible_vectors_from_turns_drops_mixed_space_labels_and_ineligible_turns() -> None:
    base = _turns("S0", A, 0.0, n=2)
    other_space = dataclasses.replace(base[0], start_seconds=20.0, end_seconds=25.0,
                                      embedding_space="other-space")
    overlapped = dataclasses.replace(base[0], label="S1", overlap_seconds=2.0)  # 40% > 20%
    no_vector = dataclasses.replace(base[0], label="S2", embedding=None, embedding_space=None)
    mixed = dataclasses.replace(base[0], label="S3")
    mixed_b = dataclasses.replace(other_space, label="S3")
    by_label, dropped = eligible_vectors_from_turns(
        [*base, overlapped, no_vector, mixed, mixed_b], MatchingGates()
    )
    assert set(by_label) == {"S0"}
    assert dropped == {"S3"}
    space, entries = by_label["S0"]
    assert space == "test-space"
    assert [u for _, u in entries] == [5.0, 5.0]


def test_speaker_centroid_is_the_unweighted_mean_of_unit_samples() -> None:
    c = speaker_centroid([_vec(2.0), _vec(0.0, 5.0), _vec()])  # the zero vector is left out
    assert c is not None
    assert c[:2] == pytest.approx([math.sqrt(0.5), math.sqrt(0.5)])
    assert speaker_centroid([_vec()]) is None
    assert speaker_centroid([]) is None


def test_decide_label_reads_the_roster_only_past_the_eligibility_floors() -> None:
    calls: list[int] = []

    def roster() -> dict[uuid.UUID, np.ndarray]:
        calls.append(1)
        return {uuid.UUID(int=1): A.astype(np.float64)}

    entries = [(A.astype(np.float64), 5.0)]
    small = decide_label("S0", "test-space", entries, roster, MatchingGates())
    assert small.reason == "too_few_turns"
    assert calls == []
    big = decide_label("S0", "test-space", entries * 3, roster, MatchingGates())
    assert calls == [1]
    assert big.proposal is not None
    assert big.proposal.grounded
    assert big.margin is None  # one-speaker roster: undefined in the evidence
    assert big.proposal.margin == math.inf


def test_lines_union_label_breaks_ties_in_ledger_order() -> None:
    # Two labels cover a word for 1 s each; the ledger lists A first even
    # though B starts earlier, so the union rule picks A, as line_label does.
    from tools.speaker_eval.lines import _Span, _union_label

    from voxint.adjudication.turns import _TurnLookup, _Unit

    lookup = _TurnLookup([_Span(0, 1.0, 2.0, "A"), _Span(1, 0.0, 1.0, "B")])
    assert _union_label(lookup, _Unit(0.0, 2.0, " word", 0, 1)) == "A"


# ---------------------------------------------------------------- per-speaker lines (#935)


def test_cuts_score_per_speaker_lines_against_the_reference() -> None:
    from tools.speaker_eval import cuts
    from tools.speaker_eval.lines import TurnResult

    # One 6-word segment: A says three words, B a one-word reply, A two more.
    words = [{"word": f" w{i}", "start": float(i), "end": i + 0.9} for i in range(6)]
    segments = [
        {
            "start_seconds": 0.0,
            "end_seconds": 6.0,
            "text": "".join(w["word"] for w in words),
            "words": words,
        }
    ]
    turns = (TurnResult(0.0, 3.0, "L0"), TurnResult(3.0, 4.0, "L1"), TurnResult(4.0, 6.0, "L0"))
    reference = [(0.0, 3.0, "ann"), (3.0, 4.0, "bob"), (4.0, 6.0, "ann")]
    scores = cuts.score_recording(turns, segments, reference, None)
    parent, shipped, smooth = scores["parent"], scores["shipped"], scores["smooth"]
    assert (parent.words, parent.wrong, parent.lines, parent.mixed_lines) == (6, 1, 1, 1)
    assert (shipped.wrong, shipped.lines, shipped.mixed_lines) == (0, 3, 0)
    assert (shipped.cuts, shipped.cuts_matched, shipped.changes, shipped.changes_found) == (
        2,
        2,
        2,
        2,
    )
    assert (shipped.replies, shipped.replies_owned, parent.replies_owned) == (1, 1, 0)
    assert shipped.summary()["speaker_recall"] == {"ann": 1.0, "bob": 1.0}
    assert parent.summary()["speaker_recall"]["bob"] == 0.0
    # Smoothing folds the one-word reply back into the line before it.
    assert (smooth.lines, smooth.wrong, smooth.replies_owned) == (2, 1, 0)


def test_cuts_write_each_policys_lines_under_the_product_piece_vote() -> None:
    from tools.speaker_eval import cuts
    from tools.speaker_eval.lines import TurnResult

    words = [{"word": f" w{i}", "start": float(i), "end": i + 0.9} for i in range(6)]
    segments = [
        {"start_seconds": 0.0, "end_seconds": 6.0, "text": "".join(w["word"] for w in words),
         "words": words}
    ]
    turns = (TurnResult(0.0, 3.0, "L0"), TurnResult(3.0, 4.0, "L1"), TurnResult(4.0, 6.0, "L0"))
    reference = [(0.0, 3.0, "ann"), (3.0, 4.0, "bob"), (4.0, 6.0, "ann")]
    rows: dict[str, list[dict[str, object]]] = {}
    cuts.score_recording(turns, segments, reference, None, lines_out=rows, recording="r1")
    assert [(r["speaker"], r["words"]) for r in rows["parent"]] == [("L0", "w0 w1 w2 w3 w4 w5")]
    assert [(r["speaker"], r["words"]) for r in rows["shipped"]] == [
        ("L0", "w0 w1 w2"),
        ("L1", "w3"),
        ("L0", "w4 w5"),
    ]
    first = rows["shipped"][0]
    assert first["session_id"] == "r1"
    assert (first["start_time"], first["end_time"]) == (0.0, 2.9)
    assert first["word_times"] == [[0.0, 0.9], [1.0, 1.9], [2.0, 2.9]]


def _cut_words(texts: list[str]) -> list[object]:
    from tools.speaker_eval.cuts import _Word

    return [_Word(0, i, float(i), i + 0.9, None, t) for i, t in enumerate(texts)]


def test_ends_sentence_reads_through_closing_quotes() -> None:
    from tools.speaker_eval.cuts import ends_sentence

    assert ends_sentence(" done.")
    assert ends_sentence(' right?"')
    assert ends_sentence(" wow!) ")
    assert not ends_sentence(" well,")
    assert not ends_sentence(" Mr")


def test_punct_nudge_moves_a_cut_to_the_nearest_sentence_end() -> None:
    from tools.speaker_eval.cuts import punct_nudge

    seg = uuid.uuid4()
    words = _cut_words([" So", " yes.", " I", " think", " no.", " Then", " we", " go"])
    of = {seg: words}.__getitem__
    # A cut one word late moves back to follow "yes."
    assert punct_nudge({seg: (3,)}, of, 1) == {seg: (2,)}
    # Already after a sentence end: it stays.
    assert punct_nudge({seg: (2,)}, of, 2) == {seg: (2,)}
    # No sentence end within reach: it stays.
    assert punct_nudge({seg: (7,)}, of, 1) == {seg: (7,)}
    # Reach 2 finds "no." two words back; reach 1 does not.
    assert punct_nudge({seg: (7,)}, of, 2) == {seg: (5,)}
    # Two cuts landing on one boundary become one cut.
    assert punct_nudge({seg: (1, 3)}, of, 1) == {seg: (2,)}
    # Equidistant sentence ends: the earlier one wins.
    tie = _cut_words([" a", " b.", " c", " d.", " e", " f"])
    assert punct_nudge({seg: (3,)}, {seg: tie}.__getitem__, 1) == {seg: (2,)}


def test_cut_matching_is_one_to_one() -> None:
    from tools.speaker_eval.cuts import match_one_to_one

    # Two cuts beside one real change: only one of them matches.
    assert match_one_to_one([3, 4], [(2, 3)], slack=1) == 1
    # One cut beside two changes (a one-word reply): it finds only one.
    assert match_one_to_one([3], [(2, 3), (3, 4)], slack=1) == 1
    # Each cut is left free for its own change.
    assert match_one_to_one([3, 5], [(2, 3), (4, 5)], slack=1) == 2
    assert match_one_to_one([6], [(2, 3)], slack=1) == 0


def test_cut_matching_is_maximum() -> None:
    import itertools
    import random

    from tools.speaker_eval.cuts import match_one_to_one

    rng = random.Random(7)
    for _ in range(2000):
        cuts = sorted(rng.sample(range(1, 12), rng.randint(0, 4)))
        lefts = sorted(rng.sample(range(0, 11), rng.randint(0, 4)))
        changes = [(left, left + 1) for left in lefts]

        def reach(k: int, c: tuple[int, int]) -> bool:
            return c[0] - 1 < k <= c[1] + 1

        best = 0
        for n in range(min(len(cuts), len(changes)), 0, -1):
            if any(
                all(reach(k, c) for k, c in zip(chosen, perm, strict=True))
                for chosen in itertools.combinations(cuts, n)
                for perm in itertools.permutations(changes, n)
            ):
                best = n
                break
        assert match_one_to_one(cuts, changes, slack=1) == best


# ---------------------------------------------------------------- two-speaker set


def test_two_speaker_script_alternates_and_returns_after_a_reply() -> None:
    import random

    from tools.speaker_eval.synth2spk import REPLY_WORDS, Utterance, pair_speakers, script

    def pool(speaker: str, words: str, n: int) -> list[Utterance]:
        return [Utterance(speaker, Path(f"{speaker}-{words[:1]}{i}.flac"), words) for i in range(n)]

    long_words = " ".join(["word"] * (REPLY_WORDS + 1))
    longs = {s: pool(s, long_words, 40) for s in ("a", "b")}
    shorts = {s: pool(s, "yes", 10) for s in ("a", "b")}
    order = script(random.Random(3), ("a", "b"), longs, shorts, lambda u: 10.0)
    assert sum(u.short for u in order) > 0
    assert len({u.path for u in order}) == len(order)  # no utterance twice
    for before, reply, after in zip(order, order[1:], order[2:], strict=False):
        if reply.short:
            # A short reply comes from the other speaker, who hands straight back.
            assert before.speaker != reply.speaker
            assert after.speaker == before.speaker and not after.short
    speakers = [u.speaker for u in order]
    assert set(speakers) == {"a", "b"}

    pairs = pair_speakers(random.Random(1), [str(i) for i in range(10)])
    assert len({frozenset(p) for p in pairs}) == len(pairs)
    assert all(a != b for a, b in pairs)


# ---------------------------------------------------------------- reference words


def test_normalize_lowercases_strips_punctuation_and_splits_hyphens() -> None:
    from tools.speaker_eval.refwords import normalize

    assert normalize(' "Well, uh-huh. Don\'t!"') == ["well", "uh", "huh", "don't"]
    assert normalize(" ...") == []


def test_seglst_words_splits_timed_lines_and_normalises_untimed_rows() -> None:
    from tools.speaker_eval.refwords import seglst_words

    base = {"session_id": "m", "speaker": "L0", "start_time": 1.0, "end_time": 3.0}
    timed = {
        **base,
        "words": "Hello, there. ...",
        "word_tokens": ["Hello,", "there.", "..."],
        "word_times": [[1, 1.5], [1.6, 2], [2, 3]],
    }
    assert seglst_words([timed]) == [
        {**base, "start_time": 1, "end_time": 1.5, "words": "hello"},
        {**base, "start_time": 1.6, "end_time": 2, "words": "there"},
    ]
    assert seglst_words([{**base, "words": "SO IT GOES."}]) == [{**base, "words": "so it goes"}]
    assert seglst_words([{**base, "words": "--"}]) == []
    with pytest.raises(ValueError, match="whitespace"):
        seglst_words([{**timed, "word_tokens": ["Hello,", "the re", "..."]}])
    with pytest.raises(ValueError, match="word times"):
        seglst_words([{**timed, "word_times": [[1, 1.5]]}])


def test_word_offsets_pair_only_runs_of_matching_words() -> None:
    from tools.speaker_eval.refwords import word_offsets

    def ref(word: str, start: float, speaker: str) -> dict[str, object]:
        return {"session_id": "m", "speaker": speaker, "start_time": start,
                "end_time": start + 0.2, "words": word}

    reference = [
        ref("the", 0.0, "a"), ref("cat", 0.3, "a"), ref("sat", 0.6, "a"),
        ref("yes", 1.0, "b"), ref("the", 5.0, "a"), ref("dog", 5.3, "a"),
    ]
    hypothesis = [
        (0.05, 0.25, " The"), (0.3, 0.5, " cat"), (0.7, 0.8, " sat,"), (1.1, 1.3, " yes."),
        (4.0, 4.5, " and"), (5.0, 5.2, " the"), (5.3, 5.4, " fox"),
    ]
    offsets = word_offsets(reference, hypothesis)
    # "the cat sat yes" pair; "the" at 5.0 stands alone in a run of 1.
    assert [round(o.start, 2) for o in offsets] == [0.05, 0.0, 0.1, 0.1]
    assert [o.after_change for o in offsets] == [False, False, False, True]
    # A backchannel overlapping the word before it is not a change of speaker.
    overlapped = [*reference[:3], {**reference[3], "start_time": 0.7, "end_time": 0.9}]
    assert [o.after_change for o in word_offsets(overlapped, hypothesis)] == [False] * 4
    # A UEM leaves words outside it unpaired.
    assert len(word_offsets(reference, hypothesis, (0.0, 0.9))) == 3


def test_ami_reference_words_reads_timed_words_under_global_names(tmp_path: Path) -> None:
    from tools.speaker_eval.refwords import ami_reference_words, ami_speakers

    (tmp_path / "words").mkdir()
    (tmp_path / "corpusResources").mkdir()
    (tmp_path / "corpusResources" / "meetings.xml").write_text(
        '<root><meeting observation="X1a">'
        '<speaker nxt_agent="A" global_name="FEE01"/><speaker nxt_agent="B" global_name="MEE02"/>'
        "</meeting></root>"
    )
    ns = 'xmlns:nite="http://nite.sourceforge.net/"'
    (tmp_path / "words" / "X1a.A.words.xml").write_text(
        f"<nite:root {ns}>"
        '<w starttime="1.0" endtime="1.2">Hello</w>'
        '<w starttime="1.2" endtime="1.2" punc="true">.</w>'
        '<vocalsound starttime="1.3" endtime="1.5"/>'
        "<w>untimed</w></nite:root>"
    )
    (tmp_path / "words" / "X1a.B.words.xml").write_text(
        f'<nite:root {ns}><w starttime="0.5" endtime="0.9">Hi</w></nite:root>'
    )
    (tmp_path / "words" / "X1a.C.words.xml").write_text(
        f'<nite:root {ns}><w starttime="0.1" endtime="0.2">ghost</w></nite:root>'
    )
    speakers = ami_speakers(tmp_path / "corpusResources" / "meetings.xml")
    rows = ami_reference_words(tmp_path, "X1a", speakers)
    assert [(r["speaker"], r["words"], r["start_time"]) for r in rows] == [
        ("MEE02", "Hi", 0.5),
        ("FEE01", "Hello", 1.0),
    ]


def test_cuts_keep_an_unsplittable_line_whole(monkeypatch: pytest.MonkeyPatch) -> None:
    from tools.speaker_eval import cuts
    from tools.speaker_eval.lines import TurnResult

    words = [{"word": f" w{i}", "start": float(i), "end": i + 0.9} for i in range(6)]
    segments = [
        {"start_seconds": 0.0, "end_seconds": 6.0, "text": "".join(w["word"] for w in words),
         "words": words}
    ]
    turns = (TurnResult(0.0, 3.0, "L0"), TurnResult(3.0, 4.0, "L1"), TurnResult(4.0, 6.0, "L0"))
    reference = [(0.0, 3.0, "ann"), (3.0, 4.0, "bob"), (4.0, 6.0, "ann")]
    # The product refuses to split this line: every policy shows it whole.
    monkeypatch.setattr(cuts, "derive_children", lambda seg, indices: None)
    scores = cuts.score_recording(turns, segments, reference, None)
    for name in cuts.POLICIES:
        assert (scores[name].lines, scores[name].cuts, scores[name].wrong) == (1, 0, 1), name


def test_cuts_give_each_voiceless_line_its_own_speaker_and_skip_words_outside_the_uem() -> None:
    from tools.speaker_eval import cuts
    from tools.speaker_eval.lines import TurnResult

    def seg(start: float) -> dict[str, object]:
        ws = [{"word": f" v{i}", "start": start + i, "end": start + i + 0.9} for i in range(2)]
        return {"start_seconds": start, "end_seconds": start + 2, "text": " v0 v1", "words": ws}

    # No turn covers either line, so neither has a voice.
    turns = (TurnResult(50.0, 60.0, "L0"),)
    rows: dict[str, list[dict[str, object]]] = {}
    cuts.score_recording(
        turns, [seg(0.0), seg(10.0)], [(0.0, 20.0, "ann")], (0.0, 11.0),
        lines_out=rows, recording="r",
    )
    parent = rows["parent"]
    assert [r["speaker"] for r in parent] == ["unknown:r:0:0", "unknown:r:1:0"]
    # v1 of the second line (11.0 to 11.9) lies outside the UEM.
    assert [r["word_tokens"] for r in parent] == [["v0", "v1"], ["v0"]]


def test_long_replies_counts_runs_up_to_six_words() -> None:
    from tools.speaker_eval import cuts
    from tools.speaker_eval.synth2spk import REPLY_WORDS

    assert cuts.LONG_REPLY_WORDS == REPLY_WORDS


def _fake_librispeech(root: Path, speakers: int) -> Path:
    for s in range(speakers):
        chapter = root / f"{s}" / "1"
        chapter.mkdir(parents=True)
        lines = [f"{s}-1-{i:04d} " + " ".join(["WORD"] * (8 if i < 30 else 2)) for i in range(36)]
        (chapter / f"{s}-1.trans.txt").write_text("\n".join(lines) + "\n")
    return root


def test_two_speaker_synthesis_is_seeded_and_refs_agree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import itertools
    import json
    import zlib

    from tools.speaker_eval import synth2spk
    from tools.speaker_eval.data import parse_rttm

    def fake_load(ffmpeg: str, flac: Path) -> np.ndarray:
        rng = np.random.default_rng(zlib.crc32(flac.name.encode()))
        seconds = 0.6 if flac.stem.endswith(("30", "31", "32", "33", "34", "35")) else 2.0
        return rng.uniform(-0.1, 0.1, int(seconds * 16000)).astype(np.float32)

    monkeypatch.setattr(synth2spk, "_ffmpeg", lambda: "ffmpeg")
    monkeypatch.setattr(synth2spk, "_load", fake_load)
    monkeypatch.setattr(synth2spk, "N_CONVERSATIONS", 4)
    monkeypatch.setattr(synth2spk, "SECONDS_PER_CONVERSATION", 30.0)
    monkeypatch.setattr(synth2spk, "OVERLAP_SHARE", 0.5)
    source = _fake_librispeech(tmp_path / "src", 5)
    outs = []
    for name in ("one", "two"):
        synth2spk.synthesise_two_speaker(source, tmp_path / name)
        base = tmp_path / name
        outs.append(
            {p.relative_to(base).as_posix(): p.read_bytes() for p in base.rglob("*") if p.is_file()}
        )
    assert outs[0] == outs[1]
    assert len([k for k in outs[0] if k.endswith(".wav")]) == 4
    overlaps = 0
    for key, body in outs[0].items():
        if not key.endswith(".rttm"):
            continue
        turns = parse_rttm(body.decode())
        rows = json.loads(outs[0][key.replace(".rttm", ".words.json")])
        assert [spk for _, _, spk in turns] == [r["speaker"] for r in rows]
        assert [t for a, b, _ in turns for t in (a, b)] == pytest.approx(
            [t for r in rows for t in (r["start_time"], r["end_time"])], abs=0.002
        )
        assert len({spk for _, _, spk in turns}) == 2
        overlaps += sum(b[0] < a[1] for a, b in itertools.pairwise(turns))
    assert overlaps > 0


def test_two_speaker_pairs_refuse_too_few_speakers() -> None:
    import random

    from tools.speaker_eval.synth2spk import pair_speakers

    with pytest.raises(ValueError, match="distinct pairs"):
        pair_speakers(random.Random(1), ["a", "b", "c", "d"])


def _tiny_workdir(root: Path, recordings: tuple[str, ...]) -> Path:
    import json

    words = ["the", "cat", "sat", "down", "yes", "it", "did"]
    for rec in recordings:
        for sub in ("refs/ami", "runs/ami", "transcripts/ami"):
            (root / sub).mkdir(parents=True, exist_ok=True)
        (root / "refs/ami" / f"{rec}.rttm").write_text(
            format_rttm(rec, [(0.0, 4.0, "FEE01"), (4.0, 7.0, "MEE02")])
        )
        turns = [
            {"start_seconds": 0.0, "end_seconds": 4.0, "label": "L0"},
            {"start_seconds": 4.0, "end_seconds": 7.0, "label": "L1"},
        ]
        (root / "runs/ami" / f"{rec}.json").write_text(json.dumps({"turns": turns}))
        hyp = [{"word": f" {w}", "start": float(i), "end": i + 0.8} for i, w in enumerate(words)]
        segment = {"start_seconds": 0.0, "end_seconds": 7.0,
                   "text": "".join(w["word"] for w in hyp), "words": hyp}
        (root / "transcripts/ami" / f"{rec}.json").write_text(json.dumps({"segments": [segment]}))
    return root


def _tiny_annotations(root: Path, recordings: tuple[str, ...]) -> Path:
    (root / "words").mkdir(parents=True)
    (root / "corpusResources").mkdir()
    meetings = "".join(
        f'<meeting observation="{rec}"><speaker nxt_agent="A" global_name="FEE01"/>'
        f'<speaker nxt_agent="B" global_name="MEE02"/></meeting>'
        for rec in recordings
    )
    (root / "corpusResources" / "meetings.xml").write_text(f"<root>{meetings}</root>")
    ns = 'xmlns:nite="http://nite.sourceforge.net/"'
    words = ["the", "cat", "sat", "down", "yes", "it", "did"]
    for rec in recordings:
        for agent, span in (("A", range(0, 4)), ("B", range(4, 7))):
            body = "".join(
                f'<w starttime="{i}.05" endtime="{i}.7">{words[i]}</w>' for i in span
            )
            (root / "words" / f"{rec}.{agent}.words.xml").write_text(
                f"<nite:root {ns}>{body}</nite:root>"
            )
    return root


def test_subcommands_write_reference_words_offsets_and_seglst(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import json

    from tools.speaker_eval.__main__ import main

    wd = _tiny_workdir(tmp_path / "wd", ("m1", "m2"))
    ann = _tiny_annotations(tmp_path / "ann", ("m1",))
    assert main(["--workdir", str(wd), "ami-words", "--annotations", str(ann)]) == 0
    # m2 has no annotation files: an empty reference list.
    assert json.loads((wd / "refs/ami/m2.words.json").read_text()) == []
    (wd / "refs/ami/m2.words.json").unlink()
    rows = json.loads((wd / "refs/ami/m1.words.json").read_text())
    assert [(r["speaker"], r["words"]) for r in rows][3:5] == [("FEE01", "down"), ("MEE02", "yes")]

    out = tmp_path / "wt.json"
    assert main(["--workdir", str(wd), "word-times", "--subset", "ami", "--json", str(out)]) == 0
    times = json.loads(out.read_text())
    assert times["pairs"] == 7
    assert times["after_change_pairs"] == 1
    assert times["signed_start"]["median"] == pytest.approx(-0.05)

    seg = tmp_path / "seg"
    assert main(["--workdir", str(wd), "cuts", "--tag", "ami", "--seglst-dir", str(seg)]) == 0
    shipped = json.loads((seg / "shipped.json").read_text())
    ref = json.loads((seg / "ref.json").read_text())
    # Only m1 has reference words, so only m1's lines are written.
    assert {r["session_id"] for r in shipped} == {"m1"} == {r["session_id"] for r in ref}
    assert [r["speaker"] for r in shipped] == ["L0"] * 4 + ["L1"] * 3
    assert "left out, no reference words: m2" in capsys.readouterr().out

    # With no reference words at all, a stale ref.json goes.
    (wd / "refs/ami/m1.words.json").unlink()
    assert main(["--workdir", str(wd), "cuts", "--tag", "ami", "--seglst-dir", str(seg)]) == 0
    assert not (seg / "ref.json").exists()
    assert {r["session_id"] for r in json.loads((seg / "shipped.json").read_text())} == {
        "m1",
        "m2",
    }


def test_word_times_refuses_turn_level_references(tmp_path: Path) -> None:
    import json

    from tools.speaker_eval.__main__ import main

    wd = _tiny_workdir(tmp_path / "wd", ("m1",))
    (wd / "refs/ami/m1.words.json").write_text(json.dumps([
        {"session_id": "m1", "speaker": "FEE01", "start_time": 0.0, "end_time": 4.0,
         "words": "the cat sat down"},
    ]))
    with pytest.raises(SystemExit, match="single words"):
        main(["--workdir", str(wd), "word-times", "--subset", "ami"])
