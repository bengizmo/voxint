"""Uncertain words in the turn projection (slice 8)."""

import uuid
from collections.abc import Sequence
from dataclasses import dataclass

from voxint.adjudication.attribution import Emission
from voxint.adjudication.transcript import TranscriptText
from voxint.adjudication.turns import (
    SpeakerDoubt,
    TurnPiece,
    project_turns,
    speaker_doubt,
)
from voxint.adjudication.voice_names import VoiceNames
from voxint.db.models import TranscriptSegment


@dataclass(frozen=True)
class Span:
    turn_index: int
    start_seconds: float
    end_seconds: float
    label: str


def same(label: str) -> tuple[str, ...]:
    return ("label", label)


def doubt(start: float, end: float, *turns: tuple[float, float, str]) -> SpeakerDoubt | None:
    spans = [Span(i, a, b, label) for i, (a, b, label) in enumerate(turns)]
    return speaker_doubt(start, end, spans, same)


def test_one_voice_is_certain() -> None:
    assert doubt(0.0, 1.0, (0.0, 1.0, "A")) is None
    # Two turns of one voice are still one voice.
    assert doubt(0.0, 1.0, (0.0, 0.4, "A"), (0.5, 1.0, "A")) is None


def test_two_voices_at_once_is_overlap() -> None:
    assert doubt(0.0, 1.0, (0.0, 1.0, "A"), (0.5, 1.0, "B")) is SpeakerDoubt.OVERLAP


def test_a_moment_of_concurrency_is_not_overlap() -> None:
    # B joins for 0.1 s of a 1 s word: under the overlap share, and A leads by
    # 0.9 - 0.1, well past the handoff margin.
    assert doubt(0.0, 1.0, (0.0, 1.0, "A"), (0.9, 1.0, "B")) is None


def test_a_close_handover_without_overlap_is_handoff() -> None:
    # 60/40 with no time shared: not overlap (the consult's false positive),
    # but neither voice holds most of the word.
    assert doubt(0.0, 1.0, (0.0, 0.6, "A"), (0.6, 1.0, "B")) is SpeakerDoubt.HANDOFF


def test_a_clear_handover_is_certain() -> None:
    assert doubt(0.0, 1.0, (0.0, 0.9, "A"), (0.9, 1.0, "B")) is None


def test_labels_named_as_one_person_never_doubt() -> None:
    spans = [Span(0, 0.0, 1.0, "A"), Span(1, 0.0, 1.0, "B")]
    assert speaker_doubt(0.0, 1.0, spans, lambda label: ("speaker", "x")) is None


def test_a_point_word_inside_two_voices_is_overlap() -> None:
    assert doubt(0.5, 0.5, (0.0, 1.0, "A"), (0.0, 1.0, "B")) is SpeakerDoubt.OVERLAP


def test_thresholds_are_parameters() -> None:
    spans = [Span(0, 0.0, 0.6, "A"), Span(1, 0.6, 1.0, "B")]
    assert speaker_doubt(0.0, 1.0, spans, same, handoff_margin=0.1) is None


def emission(tokens: Sequence[tuple[str, float, float]], label: str) -> Emission:
    seg = TranscriptSegment(
        id=uuid.uuid4(),
        pipeline_run_id=uuid.uuid4(),
        segment_index=0,
        start_seconds=tokens[0][1],
        end_seconds=tokens[-1][2],
        raw_text="".join(t for t, _, _ in tokens),
        enhanced_text=None,
        diarization_label=label,
        words=[{"word": t, "start": a, "end": b} for t, a, b in tokens],
    )
    return Emission(seg, None, None, None, None, None, None, VoiceNames())


def pieces(emissions: list[Emission], turns: list[Span]) -> list[TurnPiece]:
    return [
        p
        for turn in project_turns(emissions, turns, {}, text=TranscriptText.RAW)
        for p in turn.pieces
    ]


def test_projection_marks_overlap_gap_and_inference() -> None:
    turns = [
        Span(0, 0.0, 2.0, "A"),
        Span(1, 1.0, 2.0, "B"),
        Span(2, 3.0, 4.0, "A"),
        Span(3, 6.0, 7.0, "B"),
    ]
    e = emission(
        [
            (" one", 0.0, 1.0),  # A alone
            (" two", 1.0, 2.0),  # A and B at once
            (" three", 2.2, 2.8),  # gap between two A words: inferred A
            (" four", 3.0, 4.0),  # A alone
            (" five", 4.5, 5.5),  # gap between A and B: unsupported
            (" six", 6.0, 7.0),  # B alone
        ],
        "A",
    )
    got = [(p.text, p.doubt) for p in pieces([e], turns)]
    assert got == [
        (" one", None),
        (" two", SpeakerDoubt.OVERLAP),
        (" three", SpeakerDoubt.INFERRED),
        (" four", None),
        (" five", SpeakerDoubt.UNSUPPORTED),
        (" six", None),
    ]


def test_an_unmapped_text_carries_no_doubts() -> None:
    # The shown (enhanced) text no longer maps onto the recorded words, so the
    # line is one coarse piece with no word coordinates to mark.
    turns = [Span(0, 0.0, 1.0, "A"), Span(1, 0.5, 2.0, "B")]
    e = emission([(" one", 0.0, 1.0), (" two", 1.0, 2.0)], "A")
    e.seg.enhanced_text = "Something else entirely here"
    got = [
        p
        for turn in project_turns([e], turns, {}, text=TranscriptText.ENHANCED)
        for p in turn.pieces
    ]
    assert [(p.timed, p.doubt) for p in got] == [(False, None)]


def test_a_run_without_turns_doubts_nothing() -> None:
    e = emission([(" one", 0.0, 1.0), (" two", 1.0, 2.0)], "A")
    assert [p.doubt for p in pieces([e], [])] == [None, None]


def test_a_second_voice_grazing_a_stretched_word_is_not_a_handoff() -> None:
    # Whisper stretched the word over a pause: A covers 0.2 s of it and B only
    # its last 0.01 s. Compared with each other, A clearly leads.
    assert doubt(0.0, 0.5, (0.0, 0.2, "A"), (0.49, 0.6, "B")) is None


def test_a_margin_exactly_at_the_threshold_is_not_a_handoff() -> None:
    # A 0.15 s, B 0.05 s: (0.15 - 0.05) / (0.15 + 0.05) is exactly 0.5, which
    # floating point computes as just under it without the rounding.
    assert doubt(1.0, 1.2, (1.0, 1.15, "A"), (1.15, 1.2, "B")) is None
    assert doubt(1.0, 1.2, (1.0, 1.14, "A"), (1.14, 1.2, "B")) is SpeakerDoubt.HANDOFF


def test_projection_marks_a_handoff_word() -> None:
    turns = [Span(0, 0.0, 1.55, "A"), Span(1, 1.55, 3.0, "B")]
    e = emission([(" so", 0.0, 1.0), (" well", 1.0, 2.0), (" yes", 2.0, 3.0)], "A")
    assert [p.doubt for p in pieces([e], turns)] == [None, SpeakerDoubt.HANDOFF, None]


def test_a_line_no_turn_touches_is_not_dotted() -> None:
    # The middle line lies wholly between turns: its words take its own (or
    # its neighbours') speaker, but marking every word would only add noise.
    turns = [Span(0, 0.0, 1.0, "A"), Span(1, 5.0, 6.0, "A")]
    first = emission([(" one", 0.0, 1.0)], "A")
    middle = emission([(" two", 2.0, 3.0), (" three", 3.0, 4.0)], "A")
    last = emission([(" four", 5.0, 6.0)], "A")
    got = [(p.text, p.doubt) for p in pieces([first, middle, last], turns)]
    assert got == [(" one", None), (" two", None), (" three", None), (" four", None)]


def test_a_ruled_neighbour_stops_inference() -> None:
    # The gap word's right bracket would be A, but the next line is under an
    # operator ruling (a barrier), so the word is left UNSUPPORTED.
    from dataclasses import replace as dc_replace

    from voxint.adjudication.resolver import SegmentOverride
    from voxint.db.models import AdjudicationDecision

    turns = [Span(0, 0.0, 1.0, "A"), Span(1, 3.0, 4.0, "A")]
    e = emission([(" one", 0.0, 1.0), (" gap", 1.5, 2.5)], "A")
    ruled = dc_replace(
        emission([(" two", 3.0, 4.0)], "A"),
        seg_override=SegmentOverride(uuid.UUID(int=9), "Kim", AdjudicationDecision()),
    )
    got = [(p.text, p.doubt) for p in pieces([e, ruled], turns)]
    assert got[:2] == [(" one", None), (" gap", SpeakerDoubt.UNSUPPORTED)]
    # Without the ruling the same word is inferred from A on both sides.
    unruled = emission([(" two", 3.0, 4.0)], "A")
    assert [p.doubt for p in pieces([e, unruled], turns)][1] is SpeakerDoubt.INFERRED


def test_a_line_whose_turn_falls_between_its_words_keeps_its_dots() -> None:
    # The line has a label (B speaks 1-2 s), but neither word lies in a turn.
    turns = [Span(0, 1.0, 2.0, "B")]
    e = emission([(" one", 0.0, 1.0), (" two", 2.0, 3.0)], "B")
    assert [p.doubt for p in pieces([e], turns)] == [
        SpeakerDoubt.UNSUPPORTED, SpeakerDoubt.UNSUPPORTED,
    ]
