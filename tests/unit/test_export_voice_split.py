"""Every segment-level format gives each voice its own words (#872): pure, no DB."""

import json
from dataclasses import replace

from voxint.adjudication.transcript import TimedWord, TranscriptLine, VoicePart
from voxint.export import (
    TranscriptFormat,
    render_transcript,
    to_json,
    to_markdown_blocks,
    to_srt,
    to_txt,
    to_txt_clock,
    to_vtt,
)
from voxint.export.voices import lines_by_voice

PLAIN = TranscriptLine(start_seconds=0.0, end_seconds=2.0, speaker="Alex", text="Hi Sam.")
DIVIDED = TranscriptLine(
    start_seconds=2.0, end_seconds=6.0, speaker="Alex", text=" Good morning, thanks for joining.",
    voice_parts=(
        VoicePart(2.0, 2.9, "Alex", "Good morning,", (
            TimedWord(" Good", 2.0, 2.4), TimedWord(" morning,", 2.4, 2.9),
        )),
        VoicePart(3.2, 6.0, "Sam", "thanks for joining.", (
            TimedWord(" thanks", 3.2, 3.6), TimedWord(" for", 3.6, 3.8),
            TimedWord(" joining.", 3.8, 4.4),
        )),
    ),
)
AFTER = TranscriptLine(start_seconds=6.0, end_seconds=8.0, speaker="Sam", text="Glad to be here.")


def test_lines_without_parts_pass_through_untouched() -> None:
    assert lines_by_voice([PLAIN, AFTER]) == [PLAIN, AFTER]


def test_a_divided_line_becomes_one_line_per_voice() -> None:
    expanded = lines_by_voice([DIVIDED])
    assert [(x.start_seconds, x.end_seconds, x.speaker, x.text) for x in expanded] == [
        (2.0, 2.9, "Alex", "Good morning,"), (3.2, 6.0, "Sam", "thanks for joining."),
    ]
    assert all(not x.voice_parts for x in expanded)
    assert expanded[1].words == DIVIDED.voice_parts[1].words


def test_timed_txt_breaks_where_the_speaker_changes() -> None:
    assert to_txt([PLAIN, DIVIDED, AFTER]) == (
        "[     0.00      2.00] Alex: Hi Sam.\n"
        "[     2.00      2.90] Alex: Good morning,\n"
        "[     3.20      6.00] Sam: thanks for joining.\n"
        "[     6.00      8.00] Sam: Glad to be here.\n"
    )
    assert to_txt([DIVIDED], timestamps=False) == "Alex: Good morning,\nSam: thanks for joining.\n"


def test_clock_txt_breaks_where_the_speaker_changes() -> None:
    assert to_txt_clock([PLAIN, DIVIDED, AFTER]) == (
        "[0:00] Alex: Hi Sam.\n[0:02] Alex: Good morning,\n"
        "[0:03] Sam: thanks for joining.\n[0:06] Sam: Glad to be here.\n"
    )


def test_blocks_markdown_gives_each_share_to_its_voice() -> None:
    # Alex's share joins Alex's paragraph; Sam's opens Sam's.
    assert to_markdown_blocks([PLAIN, DIVIDED, AFTER]) == (
        "## Alex\n\n> [00:00:00.000\u201300:00:02.900] Hi Sam. Good morning,\n"
        "\n"
        "## Sam\n\n> [00:00:03.200\u201300:00:08.000] thanks for joining. Glad to be here.\n"
    )


def test_subtitles_give_each_share_its_own_caption() -> None:
    assert to_srt([DIVIDED]) == (
        "1\n00:00:02,000 --> 00:00:02,900\nAlex: Good morning,\n"
        "\n"
        "2\n00:00:03,200 --> 00:00:06,000\nSam: thanks for joining.\n"
    )
    assert to_vtt([DIVIDED]) == (
        "WEBVTT\n\n"
        "00:00:02.000 --> 00:00:02.900\nAlex: Good morning,\n"
        "\n"
        "00:00:03.200 --> 00:00:06.000\nSam: thanks for joining.\n"
    )


def test_json_adds_voices_and_keeps_the_segment() -> None:
    payload = json.loads(to_json([PLAIN, DIVIDED]))
    # The undivided segment has exactly the four frozen keys.
    assert payload[0] == {"start_seconds": 0.0, "end_seconds": 2.0, "speaker": "Alex",
                          "text": "Hi Sam."}
    # The divided one keeps them, verbatim, and adds each voice's share.
    assert payload[1] == {
        "start_seconds": 2.0, "end_seconds": 6.0, "speaker": "Alex",
        "text": " Good morning, thanks for joining.",
        "voices": [
            {"start_seconds": 2.0, "end_seconds": 2.9, "speaker": "Alex",
             "text": "Good morning,"},
            {"start_seconds": 3.2, "end_seconds": 6.0, "speaker": "Sam",
             "text": "thanks for joining."},
        ],
    }
    assert list(payload[1]) == ["start_seconds", "end_seconds", "speaker", "text", "voices"]


def test_every_format_is_unchanged_without_a_divided_line() -> None:
    # Word timings alone change nothing outside the subtitle formats.
    with_words = TranscriptLine(
        start_seconds=0.0, end_seconds=2.0, speaker="Alex", text="Hi Sam.",
        words=(TimedWord("Hi", 0.0, 0.5), TimedWord(" Sam.", 0.5, 1.0)),
    )
    for fmt in TranscriptFormat:
        for timestamps in (True, False):
            assert render_transcript([with_words, AFTER], fmt, timestamps=timestamps) == (
                render_transcript([PLAIN, AFTER], fmt, timestamps=timestamps)
            )


def test_blocks_a_neighbouring_line_by_the_same_voice_joins_its_paragraph() -> None:
    # Review H2, kept on purpose: blocks Markdown merges consecutive text by
    # one voice into one paragraph, so Sam's share of the divided line and
    # Sam's next line form one block. Its range runs from Sam's first word to
    # the end of Sam's line, as the reading layouts already show it.
    assert to_markdown_blocks([DIVIDED, AFTER]).split("\n\n")[-1] == (
        "> [00:00:03.200\u201300:00:08.000] thanks for joining. Glad to be here.\n"
    )


def test_blocks_a_neighbouring_line_by_another_voice_keeps_its_block() -> None:
    other = TranscriptLine(start_seconds=6.0, end_seconds=8.0, speaker="Kim", text="Hello.")
    whole = to_markdown_blocks([other])
    assert to_markdown_blocks([DIVIDED, other]).endswith("\n" + whole)


def _keyed(line: TranscriptLine) -> TranscriptLine:
    """DIVIDED with token ranges on its words, as export lines carry them."""
    parts, index = [], 0
    for part in line.voice_parts:
        words = []
        for word in part.words:
            words.append(TimedWord(word.text, word.start_seconds, word.end_seconds,
                                   (index, index + 1)))
            index += 1
        parts.append(VoicePart(part.start_seconds, part.end_seconds, part.speaker,
                               part.text, tuple(words)))
    return TranscriptLine(
        start_seconds=line.start_seconds, end_seconds=line.end_seconds, speaker=line.speaker,
        text=line.text, words=tuple(w for p in parts for w in p.words),
        voice_parts=tuple(parts),
    )


def test_filtered_parts_take_the_rewritten_text() -> None:
    from voxint.adjudication.turns import filter_export_line

    line = _keyed(DIVIDED)
    # "morning," omitted; the rewrite keeps "Good," with the comma moved.
    out = filter_export_line(replace(line, text=" Good, thanks for joining."), omitted={(1, 2)})
    assert [(p.speaker, p.text) for p in out.voice_parts] == [
        ("Alex", "Good,"), ("Sam", "thanks for joining."),
    ]
    assert out.voice_parts[0].end_seconds == 2.4  # the kept word's end


def test_text_that_no_longer_maps_keeps_the_line_whole() -> None:
    from voxint.adjudication.turns import filter_export_line

    line = _keyed(DIVIDED)
    out = filter_export_line(replace(line, text=" Something else entirely."), omitted={(1, 2)})
    assert out.voice_parts == () and out.words == ()


def test_a_part_left_with_only_whitespace_drops() -> None:
    # Delta review Medium: a kept word whose mapped body is only whitespace
    # must not keep an empty voice part alive.
    from voxint.adjudication.turns import filter_export_line

    hi, gap = TimedWord(" Hi", 0.0, 0.5, (0, 1)), TimedWord(" ", 0.5, 0.6, (1, 2))
    bye = TimedWord(" bye", 0.6, 1.0, (2, 3))
    line = TranscriptLine(
        start_seconds=0.0, end_seconds=1.0, speaker="Alex", text=" Hi  bye",
        words=(hi, gap, bye),
        voice_parts=(
            VoicePart(0.0, 0.5, "Alex", "Hi", (hi,)),
            VoicePart(0.5, 0.6, "Sam", "", (gap,)),
            VoicePart(0.6, 1.0, "Alex", "bye", (bye,)),
        ),
    )
    out = filter_export_line(line, omitted=set())
    assert all(p.text for p in out.voice_parts)
    assert out.voice_parts == ()  # only Alex is left, so it is an ordinary line
    assert [w.text for w in out.words] == [" Hi", " bye"]


def _same_name_line(*, word_start: int | None) -> TranscriptLine:
    """Two different voices that both show as "Alex", then Sam (#901 review M2)."""
    a, b, c = (
        TimedWord(t, i, i + 1.0, (i, i + 1)) for i, t in enumerate((" one", " two", " three"))
    )
    return TranscriptLine(
        start_seconds=0.0, end_seconds=3.0, speaker="Alex", text=" one two three",
        words=(a, b, c), word_start=word_start, identity=("speaker", "1"),
        voice_parts=(
            VoicePart(0.0, 1.0, "Alex", "one", (a,), ("speaker", "1")),
            VoicePart(1.0, 2.0, "Alex", "two", (b,), ("speaker", "2")),
            VoicePart(2.0, 3.0, "Sam", "three", (c,), ("speaker", "3")),
        ),
    )


def test_voices_with_one_name_stay_apart_by_identity() -> None:
    from voxint.adjudication.turns import filter_export_line

    # The other "Alex" is a different voice: it neither merges into the first
    # part nor lets the line pass for its own speaker once Sam is omitted.
    out = filter_export_line(
        replace(_same_name_line(word_start=None), text=" one two"), omitted={(2, 3)},
    )
    assert [(p.speaker, p.text, p.identity) for p in out.voice_parts] == [
        ("Alex", "one", ("speaker", "1")), ("Alex", "two", ("speaker", "2")),
    ]
    # Only the line's own voice left: an ordinary line again.
    out = filter_export_line(
        replace(_same_name_line(word_start=None), text=" one"), omitted={(1, 2), (2, 3)},
    )
    assert out.voice_parts == () and out.voiced_by is None
    # On a split piece, the same-named other voice alone prints the piece as an
    # ordinary line under that voice, and records that it moved.
    out = filter_export_line(
        replace(_same_name_line(word_start=0), text=" two"), omitted={(0, 1), (2, 3)},
    )
    assert out.voice_parts == () and out.voiced_by == ("speaker", "2")
    assert out.speaker == "Alex"
