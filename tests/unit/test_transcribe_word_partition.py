"""Exact word placement from the whisper service's per-segment counts (#832).

The service sends one flat ``words`` list. Since #832 each segment also says
how many consecutive entries of that list it produced (``word_count``), and the
transcribe stage cuts the list by those counts instead of re-placing words by
time. A service older than #832 sends no counts, and the stage keeps the time
placement of #59 unchanged. Counts that are present but inconsistent fail the
stage; they are never quietly replaced by the time placement.
"""

import dataclasses

import pytest

from voxint.api.presentation import normalize_error
from voxint.clients.base import TranscriptionSegment, TranscriptionWord
from voxint.clients.errors import ProtocolError
from voxint.pipeline.stages.transcribe import (
    WORD_COUNT_MISMATCH_MESSAGE,
    bucket_words,
    partition_words,
)


def _w(start: float, end: float, word: str) -> TranscriptionWord:
    return TranscriptionWord(start_seconds=start, end_seconds=end, word=word)


def _seg(
    start: float, end: float, text: str, word_count: int | None
) -> TranscriptionSegment:
    return TranscriptionSegment(
        start_seconds=start, end_seconds=end, text=text, word_count=word_count
    )


def _texts(buckets: list[list[TranscriptionWord]]) -> list[list[str]]:
    return [[w.word for w in bucket] for bucket in buckets]


def _without_counts(
    segments: tuple[TranscriptionSegment, ...],
) -> tuple[TranscriptionSegment, ...]:
    return tuple(dataclasses.replace(s, word_count=None) for s in segments)


# The shape measured on #832: on the batched VAD path segment 0 ends at
# 26.52 s and segment 1 starts at 26.06 s. Segment 1's first word "so" sits in
# the overlap, equally inside both segments, and the time placement's
# tie-break (earlier segment) gives it to segment 0.
OVERLAP_SEGMENTS = (
    _seg(20.0, 26.52, " we got there", 3),
    _seg(26.06, 30.0, " so then what", 3),
)
OVERLAP_WORDS = (
    _w(20.0, 22.0, " we"),
    _w(22.0, 24.0, " got"),
    _w(24.0, 26.0, " there"),
    _w(26.06, 26.5, " so"),
    _w(26.6, 28.0, " then"),
    _w(28.0, 30.0, " what"),
)


def test_overlap_time_placement_misassigns_the_boundary_word() -> None:
    # Pins the bug itself, so the fixture below provably exercises it.
    buckets = bucket_words(_without_counts(OVERLAP_SEGMENTS), OVERLAP_WORDS)
    assert _texts(buckets) == [[" we", " got", " there", " so"], [" then", " what"]]


def test_overlap_counts_give_each_segment_its_own_words() -> None:
    buckets, method = partition_words(OVERLAP_SEGMENTS, OVERLAP_WORDS)
    assert method == "service"
    assert _texts(buckets) == [[" we", " got", " there"], [" so", " then", " what"]]
    # Each segment's words now rebuild its text.
    for segment, bucket in zip(OVERLAP_SEGMENTS, buckets, strict=True):
        assert "".join(w.word for w in bucket) == segment.text


def test_word_timed_outside_its_segment_stays_with_its_segment() -> None:
    # No overlap at all: segment 1's first word is timed in the gap before it,
    # nearer segment 0, so the time placement moves it there.
    segments = (_seg(0.0, 4.0, " a b", 2), _seg(6.0, 10.0, " c d", 2))
    words = (_w(0.0, 2.0, " a"), _w(2.0, 4.0, " b"), _w(4.2, 4.6, " c"), _w(7.0, 9.0, " d"))
    assert _texts(bucket_words(_without_counts(segments), words)) == [
        [" a", " b", " c"],
        [" d"],
    ]
    buckets, method = partition_words(segments, words)
    assert method == "service"
    assert _texts(buckets) == [[" a", " b"], [" c", " d"]]


def test_counts_match_time_placement_when_words_sit_inside_their_segments() -> None:
    # The common case: disjoint segments, every word inside its own segment.
    # Both methods agree word for word, so these runs store the same words.
    segments = (
        _seg(0.0, 4.0, " one two", 2),
        _seg(4.0, 8.0, " three", 1),
        _seg(8.0, 9.0, "", 0),
        _seg(9.5, 12.0, " four five six", 3),
    )
    words = (
        _w(0.0, 1.0, " one"),
        _w(1.5, 3.5, " two"),
        _w(4.5, 7.0, " three"),
        _w(9.5, 10.0, " four"),
        _w(10.0, 11.0, " five"),
        _w(11.0, 12.0, " six"),
    )
    exact, method = partition_words(segments, words)
    assert method == "service"
    assert exact == bucket_words(_without_counts(segments), words)


def test_zero_count_segment_gets_an_empty_list() -> None:
    segments = (_seg(0.0, 1.0, " hi", 1), _seg(1.0, 2.0, "", 0), _seg(2.0, 3.0, " yo", 1))
    words = (_w(0.0, 1.0, " hi"), _w(2.0, 3.0, " yo"))
    buckets, _ = partition_words(segments, words)
    assert _texts(buckets) == [[" hi"], [], [" yo"]]


def test_all_zero_counts_with_no_words_is_consistent() -> None:
    segments = (_seg(0.0, 1.0, "", 0), _seg(1.0, 2.0, "", 0))
    buckets, method = partition_words(segments, ())
    assert buckets == [[], []]
    assert method == "service"


def test_older_service_without_counts_keeps_the_time_placement() -> None:
    # Byte-identical to the #59 behaviour: the same lists bucket_words returns,
    # including its misassignment of the overlap word.
    segments = _without_counts(OVERLAP_SEGMENTS)
    buckets, method = partition_words(segments, OVERLAP_WORDS)
    assert method == "time_overlap"
    assert buckets == bucket_words(segments, OVERLAP_WORDS)


def test_no_segments_places_nothing() -> None:
    buckets, method = partition_words((), OVERLAP_WORDS)
    assert buckets == []
    assert method == "time_overlap"


@pytest.mark.parametrize(
    ("counts", "word_total", "detail"),
    [
        # Counts on some segments only.
        ((3, None), 6, "1 of 2 segments carry a word count, adding up to 3"),
        ((None, 3), 6, "1 of 2 segments carry a word count, adding up to 3"),
        # Counts that add up to too few or too many words.
        ((3, 2), 6, "2 of 2 segments carry a word count, adding up to 5"),
        ((3, 4), 6, "2 of 2 segments carry a word count, adding up to 7"),
        # Counts for words the response does not list.
        ((1, 1), 0, "adding up to 2, but the response lists 0 words"),
    ],
)
def test_inconsistent_counts_fail_loudly(
    counts: tuple[int | None, int | None], word_total: int, detail: str
) -> None:
    segments = tuple(
        dataclasses.replace(seg, word_count=count)
        for seg, count in zip(OVERLAP_SEGMENTS, counts, strict=True)
    )
    with pytest.raises(ProtocolError) as raised:
        partition_words(segments, OVERLAP_WORDS[:word_total])
    message = str(raised.value)
    assert WORD_COUNT_MISMATCH_MESSAGE in message
    assert detail in message
    # Never retried: the same response would fail the same way.
    assert raised.value.retryable is False
    # The stored run error reads plainly in the console.
    shown = normalize_error(message)
    assert shown is not None
    assert shown.label == "transcription service sent inconsistent word timings"
    assert shown.hint is not None and "same Voxint release" in shown.hint
