"""Subtitle captions cut to readable size (#872): pure, no DB."""

import itertools
import time
import unicodedata

import pytest

from voxint.adjudication.transcript import TimedWord, TranscriptLine, VoicePart
from voxint.export import to_srt, to_vtt
from voxint.export.captions import (
    MAX_CAPTION_LINES,
    MAX_CAPTION_SECONDS,
    MAX_LINE_CHARS,
    MIN_CAPTION_SECONDS,
    Caption,
    break_lines,
    captions,
    clean_caption_text,
)


def timed(text: str, start: float, step: float) -> tuple[TimedWord, ...]:
    """Whisper-style words (each with its leading space), ``step`` seconds apart."""
    return tuple(
        TimedWord(f" {word}", round(start + i * step, 3), round(start + (i + 1) * step - 0.05, 3))
        for i, word in enumerate(text.split())
    )


def line(text: str, start: float, end: float, *, words: tuple[TimedWord, ...] = (),
         speaker: str = "Alex") -> TranscriptLine:
    return TranscriptLine(start_seconds=start, end_seconds=end, speaker=speaker, text=text,
                          words=words)


LONG = (
    "So the first thing we did when we got to the site was walk the whole perimeter. "
    "Nobody had told us the fence was down on the north side, so we lost an hour there, "
    "and by the time the crew arrived it was already raining hard."
)


def assert_within_limits(cues: list[Caption]) -> None:
    for cue in cues:
        assert len(cue.lines) <= MAX_CAPTION_LINES
        assert all(len(row) <= MAX_LINE_CHARS for row in cue.lines)
        assert cue.end_seconds - cue.start_seconds <= MAX_CAPTION_SECONDS + 1e-9
    for before, after in itertools.pairwise(cues):
        assert before.end_seconds <= after.start_seconds  # never overlap


def test_the_limits_live_in_one_place() -> None:
    assert (MAX_LINE_CHARS, MAX_CAPTION_LINES, MAX_CAPTION_SECONDS, MIN_CAPTION_SECONDS) == (
        42, 2, 7.0, 1.0,
    )


def test_a_short_line_is_one_caption_named_inline() -> None:
    # The speaker's name opens the caption's first row, inside its 42
    # characters, so a caption never shows a third row for the name.
    lines = [line("Hello there.", 0.0, 2.5, words=timed("Hello there.", 0.0, 1.0))]
    assert to_srt(lines) == "1\n00:00:00,000 --> 00:00:02,500\nAlex: Hello there.\n"
    assert to_vtt(lines) == "WEBVTT\n\n00:00:00.000 --> 00:00:02.500\nAlex: Hello there.\n"


def test_a_stray_outer_space_is_dropped() -> None:
    assert to_srt([line(" Hello there. ", 0.0, 1.0)]).endswith("\nAlex: Hello there.\n")


def test_a_two_row_line_breaks_near_the_middle() -> None:
    text = "We walked the perimeter before the crew arrived on site."
    cues = captions([line(text, 0.0, 4.0, words=timed(text, 0.0, 0.4))])
    # The name counts in the balance: "Alex: We walked the perimeter" (29)
    # over "before the crew arrived on site." (32).
    assert cues == [Caption(0.0, 4.0, "Alex", (
        "Alex: We walked the perimeter", "before the crew arrived on site.",
    ))]


@pytest.mark.parametrize(("text", "rows"), [
    ("", ("",)),
    ("a" * 42, ("a" * 42,)),
    # Equal halves either way: the shorter first row wins the tie.
    ("aaaa bbbb cccc dddd eeee ffff gggg hhhh iiii",
     ("aaaa bbbb cccc dddd", "eeee ffff gggg hhhh iiii")),
    # One word longer than a row stands alone and is never split.
    ("x" * 50 + " end", ("x" * 50, "end")),
])
def test_break_lines(text: str, rows: tuple[str, ...]) -> None:
    assert break_lines(text) == rows


def test_clean_caption_text_folds_every_break() -> None:
    assert clean_caption_text("  one\r\ntwo\u2028three\tfour  ") == "one two three four"


def test_a_long_line_is_cut_at_word_timings() -> None:
    words = timed(LONG, 3.0, 0.4)  # 46 words, about 18 s
    cues = captions([line(LONG, 3.0, 21.5, words=words)])
    assert_within_limits(cues)
    assert len(cues) > 2
    # No word is lost, duplicated or split across captions.
    assert " ".join(" ".join(cue.lines) for cue in cues) == f"Alex: {LONG}"
    # Only the turn's first caption carries the name.
    assert [cue.lines[0].startswith("Alex: ") for cue in cues] == (
        [True] + [False] * (len(cues) - 1)
    )
    # The first caption starts with the line, the last ends with it, and every
    # caption in between starts on one of its words' recorded start times.
    assert cues[0].start_seconds == 3.0 and cues[-1].end_seconds == 21.5
    starts = {word.start_seconds for word in words}
    assert all(cue.start_seconds in starts for cue in cues[1:])
    # Captions follow on from each other: no flicker between them.
    assert all(a.end_seconds == b.start_seconds for a, b in itertools.pairwise(cues))
    # A caption ends at a clause end when one keeps half its text.
    assert cues[1].lines[-1].endswith("side,")


def test_the_long_line_golden() -> None:
    # 46 words, one every 0.4 s. "Alex: " leaves the first sentence 6 characters
    # short, so the first caption ends at the text limit before "perimeter.";
    # the second reaches 7 s at "there," and steps back to the comma after
    # "side". Only the first caption carries the name.
    assert to_srt([line(LONG, 3.0, 21.5, words=timed(LONG, 3.0, 0.4))]) == (
        "1\n00:00:03,000 --> 00:00:09,400\n"
        "Alex: So the first thing we did when\nwe got to the site was walk the whole\n"
        "\n"
        "2\n00:00:09,400 --> 00:00:14,600\n"
        "perimeter. Nobody had told us the\nfence was down on the north side,\n"
        "\n"
        "3\n00:00:14,600 --> 00:00:20,200\n"
        "so we lost an hour there, and\nby the time the crew arrived it\n"
        "\n"
        "4\n00:00:20,200 --> 00:00:21,500\n"
        "was already raining hard.\n"
    )


def test_a_short_line_with_a_long_span_is_cut_by_time() -> None:
    # One word every 1.5 s: a fifth word would end past 7 s.
    text = "one two three four five six seven eight nine ten"
    cues = captions([line(text, 0.0, 15.0, words=timed(text, 0.0, 1.5))])
    assert_within_limits(cues)
    assert cues == [
        Caption(0.0, 6.0, "Alex", ("Alex: one two three four",)),
        Caption(6.0, 12.0, "Alex", ("five six seven eight",)),
        Caption(12.0, 15.0, "Alex", ("nine ten",)),
    ]


def test_a_long_pause_ends_the_caption_at_its_words() -> None:
    words = (*timed("Right, so.", 0.0, 0.5), *timed("Where were we?", 12.0, 0.5))
    cues = captions([line("Right, so. Where were we?", 0.0, 13.5, words=words)])
    # The first caption is shown for its words (held for the minimum), not
    # through the 11 s of silence that follows.
    assert cues == [
        Caption(0.0, 1.0, "Alex", ("Alex: Right, so.",)),
        Caption(12.0, 13.5, "Alex", ("Where were we?",)),
    ]


def test_a_short_last_caption_takes_words_from_the_one_before() -> None:
    # Fast speech: with "Alex: " the text limit ends the first caption after
    # "lima", which would leave "mike november oscar papa" on screen for
    # 0.75 s. Words move back into the last caption until it lasts a second.
    text = (
        "alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike"
        " november oscar papa"
    )
    words = timed(text, 0.0, 0.2)
    cues = captions([line(text, 0.0, words[-1].end_seconds, words=words)])
    assert_within_limits(cues)
    assert cues == [
        Caption(0.0, 2.0, "Alex", (
            "Alex: alpha bravo charlie delta", "echo foxtrot golf hotel india juliet",
        )),
        Caption(2.0, 3.15, "Alex", ("kilo lima mike november oscar papa",)),
    ]


def _assert_covers(cues: list[Caption], start: float, end: float) -> None:
    """The cues tile the line: they start and end with it, each where the last ended."""
    assert cues[0].start_seconds == start and cues[-1].end_seconds == end
    for before, after in itertools.pairwise(cues):
        assert before.end_seconds == after.start_seconds
    assert all(cue.end_seconds > cue.start_seconds for cue in cues)


def test_without_word_timings_the_line_is_cut_by_characters() -> None:
    # #901: a line with no usable word timings used to stay one caption of
    # many rows. It is cut at word boundaries into captions that each fit the
    # limits, its time shared in proportion to their characters.
    cues = captions([line(LONG, 3.0, 21.5)])
    assert len(cues) > 1
    assert_within_limits(cues)
    _assert_covers(cues, 3.0, 21.5)
    assert cues[0].lines[0].startswith("Alex: ")
    assert not any(row.startswith("Alex:") for cue in cues[1:] for row in cue.lines)
    texts = [" ".join(cue.lines) for cue in cues]
    assert " ".join(texts) == f"Alex: {LONG}"  # no word lost, none split
    # Each caption's time is its share of the characters (the name excluded).
    spoken = [len(texts[0]) - len("Alex: "), *(len(t) for t in texts[1:])]
    for cue, chars in zip(cues, spoken, strict=True):
        share = 18.5 * chars / sum(spoken)
        assert cue.end_seconds - cue.start_seconds == pytest.approx(share)


def test_a_long_untimed_line_gets_more_captions_to_stay_under_7_s() -> None:
    # Text that fits three captions, over 60 s: the time limit adds captions.
    cues = captions([line(LONG, 0.0, 60.0)])
    assert len(cues) >= 60.0 / MAX_CAPTION_SECONDS
    assert_within_limits(cues)
    _assert_covers(cues, 0.0, 60.0)


def test_a_short_untimed_line_stays_whole_whatever_its_span() -> None:
    # Without word times there is no honest place to cut a short phrase.
    cues = captions([line(" Yes, okay then.", 0.0, 20.0)])
    assert [(c.start_seconds, c.end_seconds, c.lines) for c in cues] == [
        (0.0, 20.0, ("Alex: Yes, okay then.",)),
    ]


def test_an_untimed_over_long_word_is_broken_across_rows() -> None:
    # Review (#901): a word too long for one row is broken into characters,
    # so no row passes 42 and no character is lost.
    giant = "x" * 60
    text = f"before it {giant} and after it there are a few more words to read"
    cues = captions([line(text, 0.0, 6.0)])
    assert_within_limits(cues)
    _assert_covers(cues, 0.0, 6.0)
    rows = [row for cue in cues for row in cue.lines]
    assert "".join(rows).replace(" ", "") == f"Alex:{text}".replace(" ", "")


ZH = (
    "我们今天早上很早就出发了，先去了城市北边的公园散步，然后在湖边的小咖啡馆里吃了早饭，"  # noqa: RUF001
    "下午又去博物馆看了一个关于古代丝绸之路的展览，晚上回家的时候大家都已经非常累了。"  # noqa: RUF001
)
JA = (
    "私たちは今朝とても早く出発して、まず町の北にある公園を散歩しました。それから湖のそばの"
    "小さな喫茶店で朝ご飯を食べて、午後は博物館で古いシルクロードの展示を見ました。"
)


@pytest.mark.parametrize("text", [ZH * 2, JA * 2], ids=["chinese", "japanese"])
def test_an_untimed_line_without_spaces_is_cut_by_characters(text: str) -> None:
    # Review (#901): a translation in a script written without spaces is one
    # "word"; it is now cut between characters, never with a space added.
    assert " " not in text and len(text) > 2 * MAX_LINE_CHARS
    cues = captions([line(text, 2.0, 14.0)])
    assert len(cues) > 1
    assert_within_limits(cues)
    _assert_covers(cues, 2.0, 14.0)
    rows = [row for cue in cues for row in cue.lines]
    assert rows[0].startswith("Alex: ")
    assert "".join(rows).removeprefix("Alex: ") == text


def test_a_broken_word_keeps_its_combining_marks() -> None:
    # Thai vowel signs are combining marks: a piece never starts with one.
    thai = "\u0e2a\u0e27\u0e31\u0e2a\u0e14\u0e35\u0e04\u0e23\u0e31\u0e1a" * 12
    cues = captions([line(thai, 0.0, 10.0)])
    assert len(cues) > 1
    assert_within_limits(cues)
    pieces = [row for cue in cues for row in cue.lines]
    assert "".join(pieces).removeprefix("Alex: ") == thai
    assert not any(
        unicodedata.category(piece.removeprefix("Alex: ")[0]).startswith("M") for piece in pieces
    )


def test_an_untimed_line_too_fast_to_read_stays_whole() -> None:
    # Review M2 (#901): like a timed line whose cuts come too fast, a span
    # that would give a caption under a second keeps the line whole.
    for span in (0.5, 0.001, 3.0):
        cues = captions([line(LONG, 10.0, 10.0 + span)])
        assert len(cues) == 1, span
        assert (cues[0].start_seconds, cues[0].end_seconds) == (10.0, 10.0 + span)


def test_every_untimed_caption_gets_at_least_a_second() -> None:
    for span in (4.0, 5.0, 7.0, 9.0, 18.5):
        cues = captions([line(LONG, 0.0, span)])
        if len(cues) > 1:
            assert all(c.end_seconds - c.start_seconds >= MIN_CAPTION_SECONDS for c in cues)


def test_few_long_untimed_words_each_get_a_caption() -> None:
    # Review L2 (#901): the span asks for more captions than there are words,
    # so each word is a caption of its own, past 7 s since it cannot be cut.
    words = ["a" * 30, "b" * 30, "c" * 30]
    cues = captions([line(" ".join(words), 0.0, 100.0)])
    assert [cue.lines for cue in cues] == [("Alex: " + words[0],), (words[1],), (words[2],)]
    _assert_covers(cues, 0.0, 100.0)


def test_a_20k_character_untimed_line_is_quick() -> None:
    # Review M1 (#901): the caption count starts at what the text needs, and
    # grows 2% at a time past 50, so the longest correction the editor takes
    # exports in well under a second (generous bound for slow CI runners).
    prose = " ".join(LONG.split() * 1000)[:20_000]
    letters = " ".join("a" * 10_000)[:20_000]
    for text, span in ((prose, 3000.0), (ZH * 250, 3000.0), (letters, 30_000.0)):
        began = time.perf_counter()
        cues = captions([line(text, 0.0, span)])
        assert time.perf_counter() - began < 5.0
        assert len(cues) > 100
        assert_within_limits(cues)


def test_an_untimed_line_with_no_length_stays_whole() -> None:
    cues = captions([line(LONG, 5.0, 5.0)])
    assert len(cues) == 1
    _assert_playable(cues)


def test_untimed_cut_is_the_same_in_srt_and_vtt() -> None:
    lines = [line(LONG, 3.0, 21.5)]
    srt_blocks = to_srt(lines).strip().split("\n\n")
    vtt_blocks = to_vtt(lines).strip().split("\n\n")[1:]  # drop the WEBVTT header
    assert len(srt_blocks) == len(vtt_blocks) == len(captions(lines))
    for srt_block, vtt_block in zip(srt_blocks, vtt_blocks, strict=True):
        assert srt_block.split("\n", 2)[2] == vtt_block.split("\n", 1)[1]


def test_a_speaker_change_always_starts_a_caption() -> None:
    first, second = "Good morning,", "thanks for joining."
    divided = TranscriptLine(
        start_seconds=0.0, end_seconds=3.0, speaker="Alex", text=f"{first} {second}",
        voice_parts=(
            VoicePart(0.0, 0.9, "Alex", first, timed(first, 0.0, 0.45)),
            VoicePart(1.2, 3.0, "Sam", second, timed(second, 1.2, 0.5)),
        ),
    )
    assert to_srt([divided]) == (
        "1\n00:00:00,000 --> 00:00:00,900\nAlex: Good morning,\n"
        "\n"
        "2\n00:00:01,200 --> 00:00:03,000\nSam: thanks for joining.\n"
    )


def test_the_name_opens_each_turn_only() -> None:
    # A turn is a run of captions by one speaker, across lines: the name shows
    # at its first caption and again whenever the speaker changes.
    lines = [
        line("Hi Sam.", 0.0, 1.0),
        line("How are you?", 1.0, 2.0),
        line("Fine.", 2.0, 3.0, speaker="Sam"),
        line("Good.", 3.0, 4.0),
    ]
    assert [c.lines for c in captions(lines)] == [
        ("Alex: Hi Sam.",), ("How are you?",), ("Sam: Fine.",), ("Alex: Good.",),
    ]


def test_the_name_counts_toward_the_first_row() -> None:
    # 40 characters fit one row alone, but not after "Alex: ".
    text = "abcdefghij abcdefghij abcdefghij abcdefg"
    assert len(text) == 40
    assert captions([line(text, 0.0, 2.0)])[0].lines == (
        "Alex: abcdefghij abcdefghij", "abcdefghij abcdefg",
    )


def test_a_long_name_stays_with_the_first_word() -> None:
    text = "and the rest of what she said here"
    cue = captions([line(text, 0.0, 2.0, speaker="Maria del Carmen Ortega-Smith")])[0]
    # The name is never broken across rows.
    assert cue.lines[0].startswith("Maria del Carmen Ortega-Smith: and")
    assert all(len(row) <= MAX_LINE_CHARS for row in cue.lines)


def _assert_playable(cues: list[Caption]) -> None:
    """Every cue has a positive interval, starts never go backwards, no overlap."""
    for cue in cues:
        assert cue.end_seconds > cue.start_seconds, cue
    for before, after in itertools.pairwise(cues):
        assert after.start_seconds >= before.start_seconds
        assert before.end_seconds <= after.start_seconds


def test_collapsed_word_timings_keep_the_line_whole() -> None:
    # Review M1: whisper can put many words on one instant. Cutting at those
    # timings gave 0 s cues that players never show, so the timings are not
    # used for cutting and the line stays one caption with its own times.
    words = tuple(TimedWord(f" w{i}", 0.0, 0.0) for i in range(30))
    text = "".join(w.text for w in words)
    cues = captions([line(text, 0.0, 20.0, words=words)])
    _assert_playable(cues)
    assert len(cues) == 1 and (cues[0].start_seconds, cues[0].end_seconds) == (0.0, 20.0)


def test_backward_word_timings_keep_the_line_whole() -> None:
    words = tuple(TimedWord(f" ov{i}", 5 - i * 0.1, 9.0) for i in range(30))
    cues = captions([line("".join(w.text for w in words), 0.0, 10.0, words=words)])
    _assert_playable(cues)
    assert len(cues) == 1


def test_a_zero_length_line_still_shows_for_the_minimum() -> None:
    cues = captions([line("Hi.", 4.0, 4.0), line("Next.", 6.0, 7.0)])
    _assert_playable(cues)
    assert (cues[0].start_seconds, cues[0].end_seconds) == (4.0, 4.0 + MIN_CAPTION_SECONDS)


def test_a_zero_length_line_never_runs_into_the_next() -> None:
    cues = captions([line("Hi.", 4.0, 4.0), line("Next.", 4.4, 7.0)])
    _assert_playable(cues)
    assert cues[0].end_seconds == 4.4


def test_a_caption_after_long_leading_silence_starts_at_its_word() -> None:
    # Review L1: nine silent seconds before the first word no longer stretch
    # the first caption past 7 s.
    words = tuple(TimedWord(f" lead{i}", 9 + i * 0.3, 9 + i * 0.3 + 0.2) for i in range(20))
    cues = captions([line("".join(w.text for w in words), 0.0, 16.0, words=words)])
    _assert_playable(cues)
    assert cues[0].start_seconds == 9.0
    assert all(c.end_seconds - c.start_seconds <= MAX_CAPTION_SECONDS for c in cues)


@pytest.mark.parametrize("name", [
    "A" * 37,
    "Voice 2 from interview-recording-final (saved voice)",
    "A" * 50,
])
def test_a_long_name_takes_the_first_row_alone(name: str) -> None:
    # Review: a name too long to share a row with the first word gets the
    # first row to itself (shortened with an ellipsis past 42 characters),
    # and the text keeps the one row left, so a caption stays at 2 rows.
    text = "Afterwards the rest of what she said here and there"
    cues = captions([line(text, 0.0, 3.0, words=timed(text, 0.0, 0.3), speaker=name)])
    assert_within_limits(cues)
    label = f"{name}:" if len(name) < MAX_LINE_CHARS else f"{name[:MAX_LINE_CHARS - 2]}\u2026:"
    assert cues[0].lines[0] == label
    assert len(cues[0].lines) == 2
    # No word is lost: the text rows of every caption rebuild the line.
    rows = [*cues[0].lines[1:], *(row for cue in cues[1:] for row in cue.lines)]
    assert " ".join(rows) == text
    assert not any(row.startswith(name[:5]) for cue in cues[1:] for row in cue.lines)


def test_a_long_name_on_a_line_without_timings() -> None:
    cue = captions([line("Short.", 0.0, 2.0, speaker="A" * 45)])[0]
    assert cue.lines == ("A" * 40 + "\u2026:", "Short.")


def test_a_zero_length_voice_part_shares_time_with_the_next_caption() -> None:
    # Review M1 (probe trial 229): a one-word part with no length, then the
    # next voice starting at the same instant.
    divided = TranscriptLine(
        start_seconds=0.0, end_seconds=2.0, speaker="Alex", text=" over an ok",
        voice_parts=(
            VoicePart(0.0, 0.0, "Alex", "over", (TimedWord(" over", 0.0, 0.0),)),
            VoicePart(0.0, 2.0, "Sam", "an ok", (TimedWord(" an", 0.0, 0.3),
                                                  TimedWord(" ok", 0.3, 0.6))),
        ),
    )
    cues = captions([divided])
    _assert_playable(cues)
    assert [(c.start_seconds, c.end_seconds) for c in cues] == [(0.0, 1.0), (1.0, 2.0)]


def test_a_caption_shown_under_a_second_joins_its_neighbour() -> None:
    # Delta review Low: cut starts 0.5 s apart gave a 0.5 s caption. The
    # short piece ("Right,") now joins the next caption, which still fits.
    words = (
        TimedWord(" Right,", 0.0, 0.4),
        *timed("so the first thing we did when we got to the site was walk", 0.5, 0.3),
        *timed("the whole perimeter before anyone else arrived there.", 5.0, 0.3),
    )
    text = "".join(w.text for w in words)
    line_ = line(text, 0.0, 9.0, words=words)
    cues = captions([line_])
    _assert_playable(cues)
    assert all(b.start_seconds - a.start_seconds >= MIN_CAPTION_SECONDS
               for a, b in itertools.pairwise(cues))
    assert " ".join(" ".join(c.lines) for c in cues) == f"Alex: {clean_caption_text(text)}"


def test_cut_starts_under_a_second_apart_never_survive() -> None:
    # Over random fast speech, any two cut captions of one line start at
    # least a second apart, or the line is kept as one caption.
    import random

    rng = random.Random(7)
    for _ in range(500):
        t, words = 0.0, []
        for _ in range(rng.randint(2, 60)):
            words.append(TimedWord(f" {rng.choice(['a', 'quick,', 'fox.', 'word'])}", t, t + 0.05))
            t += rng.choice([0.02, 0.05, 0.05, 0.3, 2.0])
        cues = captions([line("".join(w.text for w in words), 0.0, t + 0.2, words=tuple(words))])
        _assert_playable(cues)
        assert all(b.start_seconds - a.start_seconds >= MIN_CAPTION_SECONDS - 1e-9
                   for a, b in itertools.pairwise(cues))


@pytest.mark.parametrize(
    "emoji",
    [
        "\U0001f44d\U0001f3fd",  # thumbs up, medium skin tone
        "\U0001f1e8\U0001f1e6",  # a two-letter flag
        "\U0001f3f4\U000e0067\U000e0062\U000e0073\U000e0063\U000e0074\U000e007f",  # tag flag
        "\U0001f469\u200d\U0001f4bb",  # a ZWJ sequence
    ],
)
def test_breaking_between_characters_keeps_emoji_whole(emoji: str) -> None:
    from voxint.export.captions import _clusters

    pieces = _clusters(emoji * 30)
    assert pieces == [emoji] * 30
