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
* **Timing.** The first caption starts at the line's start (at its first word
  when that word alone would end more than 7 s in); each later one at its
  first word. A caption runs to the next one's start (the line's end for
  the last) when that is within :data:`MAX_CAPTION_SECONDS`; otherwise it ends
  at its last word, held for at least :data:`MIN_CAPTION_SECONDS` when the gap
  allows and capped at 7 s. Captions never overlap.
* **Playable intervals.** Cut captions start at least
  :data:`MIN_CAPTION_SECONDS` apart. A caption the next would follow sooner
  joins the caption before it, else the one after, when the joined words
  still fit every limit; when no join fits (dense or backwards word times, a
  word too long to share a caption) the line stays whole.
  A zero-length cue is held for :data:`MIN_CAPTION_SECONDS`, never past the
  next cue's start.
* **Minimum length.** A last caption shorter than :data:`MIN_CAPTION_SECONDS`
  takes words from the caption before it while they still fit.
* **No word timings.** When a line's text does not line up with the recorded
  words (an edited or reworded line, a translation, a line with no word
  timings), there are no word times to cut at (#901). Text that fits one
  caption stays whole with the line's own times. Longer text is cut by
  characters instead: into the fewest captions that each fit the row limits
  and get at most :data:`MAX_CAPTION_SECONDS` of the line's time, cut at the
  word boundaries nearest an even share of the characters. The line's time is
  shared among its captions in proportion to their characters, so the first
  starts at the line's start, the last ends at its end, and each starts where
  the one before ends. These times are an estimate, not word timings; only a
  single word too long for its rows or its share of time breaks a limit.
* **Speaker names.** A turn is a run of captions by one speaker, across lines.
  Its first caption opens with ``Name: `` inline, counted inside the first
  row's characters, so the name never adds a row; the turn's later captions
  carry no name. The name is glued to the first word, so it is never broken
  across rows. When the two do not fit one row, the name takes the first row
  alone (shortened with an ellipsis past :data:`MAX_LINE_CHARS`) and the text
  keeps the one row left.
* **Text.** Whitespace, line breaks included, collapses to single spaces and
  the outer whitespace is dropped before the text is wrapped. Two lines are
  balanced: the break goes at the word boundary that makes the longer line
  shortest, with a shorter first line on a tie.
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass, replace
from itertools import accumulate, combinations, pairwise
from math import ceil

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
    """One subtitle cue: its display interval, speaker and wrapped rows.

    ``lines`` are the rows as printed, the inline speaker name included on a
    turn's first caption.
    """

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


def _wrap(words: Sequence[str], rows: int) -> tuple[str, ...]:
    """The balanced layout when the words fit in ``rows`` rows, else greedy rows."""
    joined = " ".join(words)
    if len(joined) <= MAX_LINE_CHARS:
        return (joined,)
    greedy = _fill(words)
    if len(greedy) <= rows:
        balanced = _balanced(words, len(greedy))
        if balanced is not None:
            return balanced
    return tuple(greedy)


def _label_row(lead: str) -> str:
    """The name on a row of its own, shortened with an ellipsis to fit one row."""
    name = lead.rstrip()[:-1]  # drop the ":"
    if len(name) + 1 > MAX_LINE_CHARS:
        name = name[: MAX_LINE_CHARS - 2] + "\u2026"
    return f"{name}:"


def break_lines(text: str, lead: str = "") -> tuple[str, ...]:
    """Wrap cleaned caption text into the fewest rows, balanced when it fits.

    ``lead`` (``"Name: "``) opens the first row and counts toward its length,
    glued to the first word. When the name and the first word do not fit one
    row together, the name takes the first row alone (shortened with an
    ellipsis past :data:`MAX_LINE_CHARS`) and the text starts on the next.
    Text that fits the rows left gets the balanced layout; anything longer
    (only a caption without word timings, or one over-long word) keeps the
    greedy rows, however many there are.
    """
    words = text.split(" ") if text else []
    if not lead:
        return _wrap(words or [""], MAX_CAPTION_LINES)
    if not words:
        return (_label_row(lead),)
    first = lead + words[0]
    if len(first) <= MAX_LINE_CHARS:
        return _wrap([first, *words[1:]], MAX_CAPTION_LINES)
    return (_label_row(lead), *_wrap(words, MAX_CAPTION_LINES - 1))


def _fits(text: str, lead: str = "") -> bool:
    """Whether cleaned text fits the row limits with its name, if any."""
    rows = break_lines(text, lead)
    return len(rows) <= MAX_CAPTION_LINES and all(len(row) <= MAX_LINE_CHARS for row in rows)


def _text(words: Sequence[TimedWord]) -> str:
    return clean_caption_text("".join(word.text for word in words))


def _within_limits(words: Sequence[TimedWord], start: float, lead: str = "") -> bool:
    return (
        _fits(_text(words), lead)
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


def _first_start(line: TranscriptLine) -> float:
    """The line's start, unless the first word alone would then run past 7 s."""
    first = line.words[0]
    if first.end_seconds - line.start_seconds <= MAX_CAPTION_SECONDS:
        return line.start_seconds
    return min(max(first.start_seconds, line.start_seconds), line.end_seconds)


def _chunks(line: TranscriptLine, lead: str) -> list[list[TimedWord]]:
    """Group a line's words into captions that each respect every limit.

    ``lead`` is the inline name the line's first caption carries, if any.
    """
    chunks: list[list[TimedWord]] = []
    current: list[TimedWord] = []
    opening = _first_start(line)
    for word in line.words:
        while current and not (
            _within_limits([*current, word], opening, lead)
            if not chunks
            else _within_limits([*current, word], current[0].start_seconds)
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


def _whole(line: TranscriptLine, text: str, lead: str) -> list[Caption]:
    return [Caption(line.start_seconds, line.end_seconds, line.speaker, break_lines(text, lead))]


def _starts(line: TranscriptLine, chunks: Sequence[Sequence[TimedWord]]) -> list[float]:
    """Each caption's start: the line's opening, then each first word, clamped."""
    starts = [_first_start(line)]
    for chunk in chunks[1:]:
        starts.append(min(max(chunk[0].start_seconds, starts[-1]), line.end_seconds))
    return starts


def _join_brief(
    line: TranscriptLine, lead: str, chunks: list[list[TimedWord]],
) -> tuple[list[list[TimedWord]], list[float]] | None:
    """Give every cut caption at least :data:`MIN_CAPTION_SECONDS` on screen.

    A caption that the next one would follow in under a second joins the
    caption before it, else the one after, when the joined words still fit
    every limit. When neither fits, there is no readable cut and the caller
    keeps the line whole (``None``). The last caption must also end after it
    starts.
    """
    while True:
        starts = _starts(line, chunks)
        brief = next(
            (index for index in range(len(chunks) - 1)
             if starts[index + 1] - starts[index] < MIN_CAPTION_SECONDS),
            None,
        )
        if brief is None:
            return (chunks, starts) if line.end_seconds > starts[-1] else None
        for into in (brief - 1, brief + 1):
            if not 0 <= into < len(chunks):
                continue
            first, second = sorted((brief, into))
            merged = [*chunks[first], *chunks[second]]
            opening = starts[0] if first == 0 else merged[0].start_seconds
            if _within_limits(merged, opening, lead if first == 0 else ""):
                chunks = [*chunks[:first], merged, *chunks[second + 1:]]
                break
        else:
            return None


def _even_groups(words: Sequence[str], count: int) -> list[list[str]]:
    """``count`` runs of words, each cut at the word boundary nearest an even
    share of the characters."""
    offsets = list(accumulate((len(word) + 1 for word in words[:-1]), initial=0))
    total = len(" ".join(words))
    cuts: list[int] = []
    for k in range(1, count):
        lo = (cuts[-1] if cuts else 0) + 1
        hi = len(words) - (count - k)
        target = k * total / count
        cuts.append(min(range(lo, hi + 1), key=lambda b: (abs(offsets[b] - target), b)))
    return [list(words[a:b]) for a, b in pairwise((0, *cuts, len(words)))]


def _by_characters(line: TranscriptLine, text: str, lead: str) -> list[Caption]:
    """Cut a line without word timings by characters (#901).

    Text that fits one caption keeps the line whole. Longer text gets the
    fewest captions whose text each fits the row limits and whose share of the
    line's time, in proportion to its characters, is at most
    :data:`MAX_CAPTION_SECONDS`. Cuts fall at word boundaries near even
    character shares. Only a single word too long for its time or its rows
    can break a limit, standing alone.
    """
    words = text.split(" ") if text else []
    span = line.end_seconds - line.start_seconds
    # Text that fits one caption stays whole, whatever its span: with no word
    # times, cutting a short phrase by the clock would only scatter its words.
    if len(words) < 2 or _fits(text, lead):
        return _whole(line, text, lead)
    groups = [[word] for word in words]
    for count in range(max(2, ceil(span / MAX_CAPTION_SECONDS)), len(words) + 1):
        candidate = _even_groups(words, count)
        total = sum(len(" ".join(group)) for group in candidate)
        if all(
            len(group) == 1 or (
                _fits(" ".join(group), lead if index == 0 else "")
                and span * len(" ".join(group)) / total <= MAX_CAPTION_SECONDS + 1e-9
            )
            for index, group in enumerate(candidate)
        ):
            groups = candidate
            break
    texts = [" ".join(group) for group in groups]
    shares = list(accumulate((len(part) for part in texts), initial=0))
    bounds = [line.start_seconds + span * share / shares[-1] for share in shares[:-1]]
    bounds.append(line.end_seconds)
    return [
        Caption(start, end, line.speaker, break_lines(part, lead if index == 0 else ""))
        for index, (part, (start, end)) in enumerate(zip(texts, pairwise(bounds), strict=True))
    ]


def _cut(line: TranscriptLine, lead: str) -> list[Caption]:
    text = clean_caption_text(line.text)
    span = line.end_seconds - line.start_seconds
    if (not line.words or not _text(line.words)) and span > 0:
        return _by_characters(line, text, lead)
    if not line.words or not _text(line.words) or (
        _fits(text, lead) and span <= MAX_CAPTION_SECONDS
    ):
        return _whole(line, text, lead)
    joined = _join_brief(line, lead, _chunks(line, lead))
    # Word timings too dense to read at (many words on one instant, times
    # running backwards, or a full caption's words inside a second) cannot
    # place a cut: keep the line whole instead.
    if joined is None:
        return _whole(line, text, lead)
    chunks, starts = joined
    captions: list[Caption] = []
    for index, chunk in enumerate(chunks):
        start = starts[index]
        boundary = starts[index + 1] if index + 1 < len(chunks) else line.end_seconds
        if boundary - start <= MAX_CAPTION_SECONDS:
            end = boundary
        else:
            spoken = max(word.end_seconds for word in chunk)
            end = min(boundary, start + MAX_CAPTION_SECONDS,
                      max(spoken, start + MIN_CAPTION_SECONDS))
        captions.append(Caption(
            start, end, line.speaker,
            break_lines(_text(chunk), lead if index == 0 else ""),
        ))
    return captions


def _playable(cues: list[Caption]) -> list[Caption]:
    """Give every zero-length cue a positive display time, in order.

    Such a cue comes from a line or voice part whose start equals its end. It
    is held for :data:`MIN_CAPTION_SECONDS`, never past a later-starting next
    cue. When the next cue starts at the same instant, the two share the next
    cue's time: the zero-length cue takes half of it (at most the minimum) and
    the next cue starts where it ends, so starts never go backwards.
    """
    out = list(cues)
    for index, cue in enumerate(out):
        if cue.end_seconds > cue.start_seconds:
            continue
        end = cue.start_seconds + MIN_CAPTION_SECONDS
        if index + 1 < len(out):
            following = out[index + 1]
            if following.start_seconds > cue.start_seconds:
                end = min(end, following.start_seconds)
            else:
                room = following.end_seconds - cue.start_seconds
                if room > 0:
                    end = cue.start_seconds + min(MIN_CAPTION_SECONDS, room / 2)
                out[index + 1] = replace(following, start_seconds=end)
        out[index] = replace(cue, end_seconds=end)
    return out


def captions(lines: Sequence[TranscriptLine]) -> list[Caption]:
    """Every caption for a subtitle export, in transcript order.

    The first caption of each speaker turn opens with the speaker's name.
    """
    out: list[Caption] = []
    previous: str | None = None
    for line in lines_by_voice(lines):
        lead = "" if line.speaker == previous else f"{clean_caption_text(line.speaker)}: "
        out.extend(_cut(line, lead))
        previous = line.speaker
    return _playable(out)
