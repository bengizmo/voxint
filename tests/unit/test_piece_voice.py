"""The one rule for whose voice a split piece is (#935)."""

import uuid
from dataclasses import dataclass

from voxint.adjudication.attribution import Emission, restate
from voxint.adjudication.piece_voice import TurnLookup, piece_label, piece_labels, usable_words
from voxint.adjudication.resolver import LabelState, Resolution
from voxint.adjudication.splits import DerivedChild, derive_children
from voxint.adjudication.voice_names import VoiceNames
from voxint.db.models import TranscriptSegment


@dataclass(frozen=True)
class Span:
    turn_index: int
    start_seconds: float
    end_seconds: float
    label: str


def state(label: str, speaker: int | None) -> LabelState:
    return LabelState(
        label, 1, 10,
        Resolution.HUMAN_ASSIGN if speaker is not None else Resolution.UNRESOLVED,
        uuid.UUID(int=speaker) if speaker is not None else None,
        f"Person {speaker}" if speaker is not None else None,
        None, None, None, False, None, None,
    )


def segment(times: list[tuple[float, float]], *, label: str = "A") -> TranscriptSegment:
    tokens = [f" w{i}" for i in range(len(times))]
    return TranscriptSegment(
        id=uuid.uuid4(), pipeline_run_id=uuid.uuid4(), segment_index=0,
        start_seconds=times[0][0], end_seconds=times[-1][1],
        raw_text="".join(tokens), diarization_label=label,
        words=[{"word": t, "start": s, "end": e} for t, (s, e) in zip(tokens, times, strict=True)],
    )


def whole(seg: TranscriptSegment) -> DerivedChild:
    count = len(seg.words or [])
    return DerivedChild(0, count, seg.start_seconds, seg.end_seconds, "")


UNRESOLVED = {label: state(label, None) for label in "ABC"}


def test_the_label_with_most_supported_time_wins() -> None:
    # A's two words hold 2 s, B's one word 2.5 s.
    seg = segment([(0, 1), (1, 2), (2, 4.5)])
    turns = [Span(0, 0, 2, "A"), Span(1, 2, 4.5, "B")]
    assert piece_label(usable_words(seg), whole(seg), TurnLookup(turns), UNRESOLVED) == "B"


def test_unsupported_words_do_not_vote() -> None:
    # Two words outside every turn, one inside B's: B wins, not the line's A.
    seg = segment([(0, 1), (1, 2), (5, 6)])
    turns = [Span(0, 5, 6, "B")]
    assert piece_label(usable_words(seg), whole(seg), TurnLookup(turns), UNRESOLVED) == "B"


def test_a_piece_with_no_supported_word_keeps_its_lines_label() -> None:
    seg = segment([(0, 1), (1, 2)])
    lookup = TurnLookup([Span(0, 10, 12, "B")])
    assert piece_label(usable_words(seg), whole(seg), lookup, UNRESOLVED) is None
    assert piece_labels(seg, [whole(seg)], lookup, UNRESOLVED) == ["A"]


def test_unusable_words_keep_the_lines_label() -> None:
    seg = segment([(0, 1), (1, 2)])
    seg.raw_text = "something else"
    lookup = TurnLookup([Span(0, 0, 2, "B")])
    assert usable_words(seg) is None
    assert piece_label(usable_words(seg), whole(seg), lookup, UNRESOLVED) is None


def test_two_labels_of_one_person_pool_their_time() -> None:
    # A holds 2 s; B (1.6 s) and C (1.4 s) are one person: that person wins,
    # and the piece takes B, the label holding more of its time.
    seg = segment([(0, 2), (2, 3.6), (3.6, 5)])
    turns = [Span(0, 0, 2, "A"), Span(1, 2, 3.6, "B"), Span(2, 3.6, 5, "C")]
    states = {"A": state("A", 1), "B": state("B", 2), "C": state("C", 2)}
    assert piece_label(usable_words(seg), whole(seg), TurnLookup(turns), states) == "B"
    # Unpooled, A's 2 s beat each of B's 1.6 s and C's 1.4 s.
    apart = {**states, "C": state("C", 3)}
    assert piece_label(usable_words(seg), whole(seg), TurnLookup(turns), apart) == "A"


def test_a_tie_goes_to_the_lowest_turn_index() -> None:
    seg = segment([(0, 1), (1, 2)])
    turns = [Span(4, 0, 1, "B"), Span(3, 1, 2, "C")]
    assert piece_label(usable_words(seg), whole(seg), TurnLookup(turns), UNRESOLVED) == "C"


def test_a_word_votes_whole_for_its_longest_covering_turn() -> None:
    # Each word straddles A and another voice, A holding 0.45 s of it. Split
    # by time A would win with 0.9 s; but each word votes once, for its
    # longest turn: B and C tie on 0.55 s and B has the lower turn index.
    seg = segment([(0, 1), (1, 2)])
    turns = [
        Span(0, 0, 0.45, "A"), Span(1, 0.45, 1, "B"),
        Span(2, 1, 1.45, "A"), Span(3, 1.45, 2, "C"),
    ]
    assert piece_label(usable_words(seg), whole(seg), TurnLookup(turns), UNRESOLVED) == "B"


def test_each_piece_votes_over_its_own_words() -> None:
    seg = segment([(0, 1), (1, 2), (2, 3), (3, 4)])
    children = derive_children(seg, [2])
    assert children is not None
    turns = [Span(0, 0, 2, "A"), Span(1, 2, 4, "B")]
    assert piece_labels(seg, children, TurnLookup(turns), UNRESOLVED) == ["A", "B"]


def test_restate_votes_again_under_new_states() -> None:
    # The second piece: B 1.6 s, C 1.4 s, A 2 s. Apart, A wins; once C is
    # merged into B's person, B and C pool 3 s and the piece goes to B.
    seg = segment([(0, 2), (2, 3.6), (3.6, 5), (5, 7)])
    children = derive_children(seg, [1])
    assert children is not None
    turns = [
        Span(0, 0, 2, "A"), Span(1, 2, 3.6, "B"), Span(2, 3.6, 5, "C"), Span(3, 5, 7, "A"),
    ]
    apart = {"A": state("A", 1), "B": state("B", 2), "C": state("C", 3)}
    emissions = [
        Emission(seg, child, i, apart["A"], None, None, None, VoiceNames())
        for i, child in enumerate(children)
    ]
    before = restate(emissions, apart, turns)
    assert [e.label for e in before] == ["A", "A"]
    assert before[1].piece_label is None and before[1].line_state == apart["A"]
    merged = {**apart, "C": state("C", 2)}
    after = restate(emissions, merged, turns)
    assert [e.label for e in after] == ["A", "B"]
    assert after[1].label_state == merged["B"]
    assert after[1].line_state == merged["A"]
    # A whole line keeps its own label whatever its words' turns say.
    line = Emission(seg, None, None, apart["A"], None, None, None, VoiceNames())
    assert restate([line], merged, [Span(0, 0, 7, "B")])[0].label == "A"


def test_decimal_durations_tie_by_the_millisecond() -> None:
    # 0.3 - 0.1 and 0.5 - 0.3 differ in the last binary bit; both are 200 ms,
    # so the tie goes to the lower turn index (A), not to B's stray bit.
    assert 0.3 - 0.1 != 0.5 - 0.3
    seg = segment([(0.1, 0.3), (0.3, 0.5)], label="C")
    turns = [Span(0, 0.1, 0.3, "A"), Span(1, 0.3, 0.5, "B")]
    assert piece_label(usable_words(seg), whole(seg), TurnLookup(turns), UNRESOLVED) == "A"
    swapped = [Span(1, 0.1, 0.3, "A"), Span(0, 0.3, 0.5, "B")]
    assert piece_label(usable_words(seg), whole(seg), TurnLookup(swapped), UNRESOLVED) == "B"


def test_an_exact_tie_can_go_against_the_lines_own_label() -> None:
    # The line is A's; A and B each hold 1 s, and B's turn has the lower index.
    # The tie rule is the turn index, never a preference for the line's label.
    seg = segment([(0, 1), (1, 2)], label="A")
    turns = [Span(7, 0, 1, "A"), Span(3, 1, 2, "B")]
    assert piece_labels(seg, [whole(seg)], TurnLookup(turns), UNRESOLVED) == ["B"]


def test_a_point_word_votes_with_no_time() -> None:
    # A 0 s word inside B's turn is supported, so it votes, with 0 s: alone it
    # wins the piece, beside a timed word it cannot outweigh it.
    point = segment([(1.5, 1.5)], label="A")
    turns = [Span(0, 0, 1, "A"), Span(1, 1, 2, "B")]
    assert piece_label(usable_words(point), whole(point), TurnLookup(turns), UNRESOLVED) == "B"
    mixed = segment([(0.5, 0.7), (1.5, 1.5)], label="C")
    assert piece_label(usable_words(mixed), whole(mixed), TurnLookup(turns), UNRESOLVED) == "A"


def test_a_ruled_piece_keeps_its_lines_label() -> None:
    from voxint.adjudication.resolver import SegmentOverride
    from voxint.db.models import AdjudicationDecision

    seg = segment([(0, 1), (1, 2), (2, 3), (3, 4)])
    children = derive_children(seg, [2])
    assert children is not None
    turns = [Span(0, 0, 2, "A"), Span(1, 2, 4, "B")]
    ruling = SegmentOverride(uuid.UUID(int=9), "Ruled", AdjudicationDecision())
    plain = [
        Emission(seg, child, i, UNRESOLVED["A"], None, None, None, VoiceNames())
        for i, child in enumerate(children)
    ]
    assert [e.label for e in restate(plain, UNRESOLVED, turns)] == ["A", "B"]
    ranged = [plain[0], Emission(seg, children[1], 1, UNRESOLVED["A"], None, ruling, None,
                                 VoiceNames())]
    whole_line = [
        Emission(seg, child, i, UNRESOLVED["A"], ruling, None, None, VoiceNames())
        for i, child in enumerate(children)
    ]
    for emissions in (ranged, whole_line):
        after = restate(emissions, UNRESOLVED, turns)
        assert after[1].label == "A" and after[1].piece_label is None
        assert after[1].label_state == UNRESOLVED["A"]


def test_a_words_supporting_turn_ties_by_the_millisecond() -> None:
    # One word at 0.1-0.5: 0.3 - 0.1 and 0.5 - 0.3 are both 200 ms, so the
    # lower turn index (A) supports it, not B's stray last bit.
    seg = segment([(0.1, 0.5)], label="C")
    turns = [Span(0, 0.1, 0.3, "A"), Span(1, 0.3, 0.5, "B")]
    assert piece_label(usable_words(seg), whole(seg), TurnLookup(turns), UNRESOLVED) == "A"
