"""The segment-labeling rule: the label that speaks longest, deterministic ties."""

from voxint.clients.base import DiarizationTurn
from voxint.pipeline.stages.diarize_embed import line_label

TURNS = (
    DiarizationTurn(0.0, 4.0, "SPEAKER_00"),
    DiarizationTurn(4.0, 9.0, "SPEAKER_01"),
)


def test_longest_speaker_wins() -> None:
    assert line_label(3.0, 6.0, TURNS) == "SPEAKER_01"  # 1s vs 2s
    assert line_label(0.0, 4.0, TURNS) == "SPEAKER_00"


def test_no_intersection_is_none() -> None:
    assert line_label(10.0, 12.0, TURNS) is None
    assert line_label(0.0, 1.0, ()) is None


def test_boundary_touch_is_not_overlap() -> None:
    # A segment ending exactly where a turn starts shares no time with it.
    assert line_label(9.0, 10.0, TURNS) is None
    # A zero-length line shares no time with anything.
    assert line_label(2.0, 2.0, TURNS) is None


def test_exact_tie_goes_to_the_earliest_first_turn() -> None:
    assert line_label(3.0, 5.0, TURNS) == "SPEAKER_00"  # 1s each


def test_a_voice_in_several_turns_adds_up() -> None:
    # The plan's scenario: A 2.0 s, B 2.5 s, A 2.0 s. A speaks 4.0 s in total
    # and wins, where the old per-turn rule picked B's single longest turn.
    turns = (
        DiarizationTurn(0.0, 2.0, "A"),
        DiarizationTurn(2.0, 4.5, "B"),
        DiarizationTurn(4.5, 6.5, "A"),
    )
    assert line_label(0.0, 6.5, turns) == "A"


def test_a_labels_own_overlapping_turns_count_once() -> None:
    # Two A turns covering the same second are one second of A, not two.
    turns = (
        DiarizationTurn(0.0, 1.0, "A"),
        DiarizationTurn(0.0, 1.0, "A"),
        DiarizationTurn(1.0, 2.5, "B"),
    )
    assert line_label(0.0, 2.5, turns) == "B"


def test_fragment_sums_tie_exactly() -> None:
    # 0.1 + 0.2 is not 0.3 in floating point; the rule still sees a tie and
    # takes the label whose first turn is earlier.
    turns = (
        DiarizationTurn(0.0, 0.1, "A"),
        DiarizationTurn(0.1, 0.4, "B"),
        DiarizationTurn(0.4, 0.6, "A"),
    )
    assert line_label(0.0, 0.6, turns) == "A"
    flipped = (turns[1], turns[0], turns[2])
    assert line_label(0.0, 0.6, flipped) == "B"


def test_turns_are_clipped_to_the_line() -> None:
    # A's long turn mostly lies outside the line; inside it B speaks longer.
    turns = (DiarizationTurn(0.0, 10.0, "A"), DiarizationTurn(9.0, 12.0, "B"))
    assert line_label(9.5, 12.0, turns) == "B"


def test_out_of_order_ledgers_and_many_lines_agree_with_the_rule() -> None:
    # The indexed labeler must give what a full scan gives, whatever order the
    # ledger lists its turns in (ties still use the ledger position).
    import random

    from voxint.pipeline.stages.diarize_embed import LineLabeler

    rng = random.Random(8)
    for _ in range(200):
        turns = tuple(
            DiarizationTurn(
                round(start := rng.uniform(0, 20), 2),
                round(start + rng.uniform(0.05, 4), 2),
                rng.choice("ABC"),
            )
            for _ in range(rng.randint(0, 12))
        )
        labeler = LineLabeler(turns)
        for _ in range(10):
            a = round(rng.uniform(0, 22), 2)
            b = round(a + rng.uniform(0, 5), 2)
            assert labeler.label(a, b) == _full_scan(a, b, turns)


def _full_scan(start: float, end: float, turns: tuple[DiarizationTurn, ...]) -> str | None:
    totals: dict[str, float] = {}
    first: dict[str, int] = {}
    for index, turn in enumerate(turns):
        if min(end, turn.end_seconds) <= max(start, turn.start_seconds):
            continue
        first.setdefault(turn.label, index)
    for label in first:
        # Union by 1 ms frames: an independent way to add up a label's time.
        frames = {
            f
            for t in turns
            if t.label == label
            for f in range(
                round(max(start, t.start_seconds) * 1000), round(min(end, t.end_seconds) * 1000)
            )
        }
        totals[label] = len(frames)
    if not totals:
        return None
    return min(totals, key=lambda label: (-totals[label], first[label]))
