"""Subtitle captions cut to a readable size (#872).

A transcript line can run 30 seconds and hundreds of characters, which no
viewer can read as one caption. The ``.srt`` and ``.vtt`` exports therefore cut
each line into captions of at most :data:`MAX_CAPTION_LINES` lines of
:data:`MAX_LINE_CHARS` characters, shown for at most
:data:`MAX_CAPTION_SECONDS`. These limits follow common broadcast subtitle
guidance. They are constants, not settings: one good default serves this
audience better than a knob.

Rules, in order:

* **Speakers.** A line the word-level speaker turns divide is first split into
  one line per voice (:func:`~voxint.export.voices.lines_by_voice`), so a
  speaker change always starts a new caption. Lines are never merged.
* **Short lines stay whole.** A line whose text fits the line limits and whose
  span is at most :data:`MAX_CAPTION_SECONDS` is one caption with the line's own
  start and end.
* **Cuts fall between words, at word timings.** Words are added to a caption
  until the next one would break a limit. The cut then moves back to the last
  sentence end, else the last comma, semicolon or colon, when that keeps at
  least half the caption's text; otherwise it stays where the limit was hit. A
  word is never split, and a word longer than a line stands alone.
* **Timing.** The first caption starts at the line's start; each later one at
  its first word. A caption runs to the next one's start (the line's end for
  the last) when that is within :data:`MAX_CAPTION_SECONDS`; otherwise it ends
  at its last word, held for at least :data:`MIN_CAPTION_SECONDS` when the gap
  allows. Captions never overlap.
* **Minimum length.** A last caption shorter than :data:`MIN_CAPTION_SECONDS`
  takes words from the caption before it while they still fit.
* **No word timings.** When a line's text does not line up with the recorded
  words (heavily reworded text, a translation, a line with no word timings),
  there is nothing honest to cut at: the line stays one caption with its own
  timing, its text wrapped at word boundaries into as many lines as it needs.
  Splitting it in proportion to character counts would print times that are
  not in the recording.
* **Text.** Whitespace, line breaks included, collapses to single spaces and
  the outer whitespace is dropped before the text is wrapped. Two lines are
  balanced: the break goes at the word boundary that makes the longer line
  shortest, with a shorter first line on a tie.
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations, pairwise

from voxint.adjudication.transcript import TimedWord, TranscriptLine
from voxint.export.voices import lines_by_voice

MAX_LINE_CHARS = 42
MAX_CAPTION_LINES = 2
MAX_CAPTION_SECONDS = 7.0
MIN_CAPTION_SECONDS = 1.0

_CLOSERS = "[\"')\\]\u201d\u2019]*$"
_SENTENCE_END = re.compile(r"[.?!]" + _CLOSERS)
_CLAUSE_END = re.compile(r"[,;:]" + _CLOSERS)


@dataclass(frozen=True)
class Caption:
    """One subtitle cue: its display interval, speaker and wrapped text lines."""

    start_seconds: float
    end_seconds: float
    speaker: str
    lines: tuple[str, ...]


def clean_caption_text(text: str) -> str:
    """Collapse every whitespace run, line breaks included, to one space."""
    return " ".join(text.split())


def _fill(words: Sequence[str]) -> list[str]:
    """Greedy rows of at most :data:`MAX_LINE_CHARS`; an over-long word stands alone."""
    rows: list[str] = []
    for word in words:
        if rows and len(rows[-1]) + 1 + len(word) <= MAX_LINE_CHARS:
            rows[-1] += " " + word
        else:
            rows.append(word)
    return rows


def _balanced(words: Sequence[str], count: int) -> tuple[str, ...] | None:
    """The ``count``-row layout whose longest row is shortest, earlier rows shorter on ties."""
    best: tuple[str, ...] | None = None
    best_key: tuple[int, tuple[int, ...]] | None = None
    for cuts in combinations(range(1, len(words)), count - 1):
        rows = tuple(" ".join(words[a:b]) for a, b in pairwise((0, *cuts, len(words))))
        if any(len(row) > MAX_LINE_CHARS for row in rows):
            continue
        key = (max(len(row) for row in rows), tuple(len(row) for row in rows))
        if best_key is None or key < best_key:
            best, best_key = rows, key
    return best


def break_lines(text: str) -> tuple[str, ...]:
    """Wrap cleaned caption text into the fewest rows, balanced when it fits.

    Text that fits in :data:`MAX_CAPTION_LINES` rows gets the balanced layout;
    anything longer (only a caption without word timings, or one over-long
    word) keeps the greedy rows, however many there are.
    """
    if len(text) <= MAX_LINE_CHARS:
        return (text,)
    words = text.split(" ")
    greedy = _fill(words)
    if len(greedy) <= MAX_CAPTION_LINES:
        balanced = _balanced(words, len(greedy))
        if balanced is not None:
            return balanced
    return tuple(greedy)


def _fits(text: str) -> bool:
    """Whether cleaned text fits the line limits (greedy rows are the fewest)."""
    words = text.split(" ")
    return len(_fill(words)) <= MAX_CAPTION_LINES and all(
        len(word) <= MAX_LINE_CHARS for word in words
    )


def _text(words: Sequence[TimedWord]) -> str:
    return clean_caption_text("".join(word.text for word in words))


def _within_limits(words: Sequence[TimedWord], start: float) -> bool:
    return (
        _fits(_text(words))
        and max(word.end_seconds for word in words) - start <= MAX_CAPTION_SECONDS
    )


def _break_index(words: Sequence[TimedWord]) -> int:
    """Where to end a full caption: after a sentence end, else a clause end,
    when that keeps at least half the text, else after every word."""
    total = len(_text(words))
    for pattern in (_SENTENCE_END, _CLAUSE_END):
        for index in range(len(words), 0, -1):
            if (
                pattern.search(words[index - 1].text.strip())
                and 2 * len(_text(words[:index])) >= total
            ):
                return index
    return len(words)


def _chunks(line: TranscriptLine) -> list[list[TimedWord]]:
    """Group a line's words into captions that each respect every limit."""
    chunks: list[list[TimedWord]] = []
    current: list[TimedWord] = []
    for word in line.words:
        while current and not _within_limits(
            [*current, word], line.start_seconds if not chunks else current[0].start_seconds,
        ):
            cut = _break_index(current)
            chunks.append(current[:cut])
            current = current[cut:]
        current.append(word)
    if current:
        chunks.append(current)
    while (
        len(chunks) > 1
        and len(chunks[-2]) > 1
        and line.end_seconds - chunks[-1][0].start_seconds < MIN_CAPTION_SECONDS
    ):
        moved = [chunks[-2][-1], *chunks[-1]]
        if not _within_limits(moved, moved[0].start_seconds):
            break
        chunks[-2] = chunks[-2][:-1]
        chunks[-1] = moved
    return chunks


def _cut(line: TranscriptLine) -> list[Caption]:
    text = clean_caption_text(line.text)
    span = line.end_seconds - line.start_seconds
    if not line.words or not _text(line.words) or (
        _fits(text) and span <= MAX_CAPTION_SECONDS
    ):
        return [Caption(line.start_seconds, line.end_seconds, line.speaker, break_lines(text))]
    chunks = _chunks(line)
    starts = [line.start_seconds]
    for chunk in chunks[1:]:
        starts.append(min(max(chunk[0].start_seconds, starts[-1]), line.end_seconds))
    captions: list[Caption] = []
    for index, chunk in enumerate(chunks):
        start = starts[index]
        boundary = starts[index + 1] if index + 1 < len(chunks) else line.end_seconds
        if boundary - start <= MAX_CAPTION_SECONDS:
            end = boundary
        else:
            spoken = max(word.end_seconds for word in chunk)
            end = min(boundary, max(spoken, start + MIN_CAPTION_SECONDS))
        captions.append(Caption(start, max(end, start), line.speaker, break_lines(_text(chunk))))
    return captions


def captions(lines: Sequence[TranscriptLine]) -> list[Caption]:
    """Every caption for a subtitle export, in transcript order."""
    return [caption for line in lines_by_voice(lines) for caption in _cut(line)]
