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
  characters instead, at the word boundaries nearest even shares of its
  characters. A word too long for one row (a sentence in a script written
  without spaces, such as Chinese, Japanese or Thai) is broken between its
  characters, a combining mark kept with the character before it, with no
  space added. Every character counts as one column, wide ones included. The
  number of captions starts at the least the text and the span need and grows
  (one at a time up to 50, then 2% at a time) until every caption fits the
  row limits and gets 1 to :data:`MAX_CAPTION_SECONDS` of the line's time, so
  it can be a caption or two more than the tightest packing would need. The
  line's time is shared among its captions in proportion to their
  characters: the first starts at the line's start, the last ends at its
  end, and each starts where the one before ends. These times are an
  estimate, not word timings. When no count gives every caption at least
  :data:`MIN_CAPTION_SECONDS`, the line stays one caption, wrapped onto as
  many rows as it needs, as a timed line with cuts too fast to read does. A
  caption of a single word may run past 7 s, since it cannot be cut.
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
import unicodedata
from bisect import bisect_left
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

_ZWJ = "\u200d"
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


class _Glued(str):
    """A piece of an over-long word, joined to the piece before it with no space.

    Only the cut by characters (#901) makes these, so a word in a script
    written without spaces (Chinese, Japanese, Thai) can be broken across rows
    and captions. Every other word is a plain ``str``, joined with a space.
    """

    __slots__ = ()


def _sep(word: str) -> str:
    return "" if isinstance(word, _Glued) else " "


def _join(words: Sequence[str]) -> str:
    """The words as one row: a space between words, none before a glued piece."""
    parts: list[str] = []
    for word in words:
        if parts and not isinstance(word, _Glued):
            parts.append(" ")
        parts.append(word)
    return "".join(parts)


def _fill(words: Sequence[str]) -> list[str]:
    """Greedy rows of at most :data:`MAX_LINE_CHARS`; an over-long word stands alone."""
    rows: list[str] = []
    for word in words:
        if rows and len(rows[-1]) + len(_sep(word)) + len(word) <= MAX_LINE_CHARS:
            rows[-1] += _sep(word) + word
        else:
            rows.append(word)
    return rows


def _balanced(words: Sequence[str], count: int) -> tuple[str, ...] | None:
    """The ``count``-row layout whose longest row is shortest, earlier rows shorter on ties."""
    best: tuple[str, ...] | None = None
    best_key: tuple[int, tuple[int, ...]] | None = None
    for cuts in combinations(range(1, len(words)), count - 1):
        rows = tuple(_join(words[a:b]) for a, b in pairwise((0, *cuts, len(words))))
        if any(len(row) > MAX_LINE_CHARS for row in rows):
            continue
        key = (max(len(row) for row in rows), tuple(len(row) for row in rows))
        if best_key is None or key < best_key:
            best, best_key = rows, key
    return best


def _wrap(words: Sequence[str], rows: int) -> tuple[str, ...]:
    """The balanced layout when the words fit in ``rows`` rows, else greedy rows."""
    joined = _join(words)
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
    return _layout(text.split(" ") if text else [], lead)


def _layout(words: Sequence[str], lead: str) -> tuple[str, ...]:
    """:func:`break_lines` over words already split, glued pieces included."""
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
    return _fits_words(text.split(" ") if text else [], lead)


def _fits_words(words: Sequence[str], lead: str) -> bool:
    """:func:`_fits` over split words, from the greedy rows alone.

    The same answer as laying the words out: when the greedy rows fit, the
    balanced layout (never more rows, its longest row never longer) fits too.
    """
    if not lead:
        rows = _fill(words or [""])
    elif not words:
        return True
    elif len(lead) + len(words[0]) <= MAX_LINE_CHARS:
        rows = _fill([lead + words[0], *words[1:]])
    else:
        rows = [_label_row(lead), *_fill(words)]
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


def _clusters(word: str) -> list[str]:
    """The word's characters, each kept with the marks and joiners after it.

    Code points, not full grapheme clusters: no grapheme library is a runtime
    dependency. A combining mark (a Thai vowel sign, an accent) or a
    zero-width joiner never starts a piece, so the common clusters stay whole.
    """
    pieces: list[str] = []
    for char in word:
        if pieces and (
            unicodedata.category(char).startswith("M")
            or char == _ZWJ
            or pieces[-1].endswith(_ZWJ)
            or _SKIN_TONES[0] <= char <= _SKIN_TONES[1]
            or _TAGS[0] <= char <= _TAGS[1]
            or (_is_regional(char) and _ends_with_lone_regional(pieces[-1]))
        ):
            pieces[-1] += char
        else:
            pieces.append(char)
    return pieces


# Emoji parts that never start a piece: skin-tone modifiers, the tag characters
# of subdivision flags, and the second letter of a two-letter flag.
_SKIN_TONES = ("\U0001f3fb", "\U0001f3ff")
_TAGS = ("\U000e0020", "\U000e007f")
_REGIONAL = ("\U0001f1e6", "\U0001f1ff")


def _is_regional(char: str) -> bool:
    return _REGIONAL[0] <= char <= _REGIONAL[1]


def _ends_with_lone_regional(piece: str) -> bool:
    """The piece ends in an odd run of regional indicators: half a flag."""
    run = len(piece) - len(piece.rstrip(_REGIONAL_CHARS))
    return run % 2 == 1


_REGIONAL_CHARS = "".join(chr(c) for c in range(0x1F1E6, 0x1F200))


def _units(text: str) -> list[str]:
    """The text's words, a word too long for one row broken into glued characters.

    Characters are counted as one column each, as everywhere in this module,
    so a row of wide (CJK) characters may print wider than 42 Latin ones.
    """
    units: list[str] = []
    for word in text.split(" ") if text else []:
        if len(word) <= MAX_LINE_CHARS:
            units.append(word)
            continue
        first, *rest = _clusters(word)
        units.append(first)
        units.extend(_Glued(piece) for piece in rest)
    return units


def _even_groups(units: Sequence[str], count: int) -> list[list[str]]:
    """``count`` runs of units, each cut at the unit boundary nearest an even
    share of the characters (the earlier boundary on a tie)."""
    offsets: list[int] = []
    position = 0
    for index, unit in enumerate(units):
        position += len(_sep(unit)) if index else 0
        offsets.append(position)
        position += len(unit)
    cuts: list[int] = []
    for k in range(1, count):
        lo = (cuts[-1] if cuts else 0) + 1
        hi = len(units) - (count - k)
        target = k * position / count
        at = min(max(bisect_left(offsets, target, lo, hi + 1), lo), hi)
        before = max(at - 1, lo)
        cuts.append(before if abs(offsets[before] - target) <= abs(offsets[at] - target) else at)
    return [list(units[a:b]) for a, b in pairwise((0, *cuts, len(units)))]


def _shares_fit(
    groups: Sequence[Sequence[str]], span: float, lead: str,
) -> bool | None:
    """Whether every caption fits its rows and gets 1 to 7 s of the line.

    A caption of one unit cannot be cut further, so only the minimum binds it.
    ``None`` when even an even share of the span is under the minimum: more
    captions can only make that worse.
    """
    if span / len(groups) < MIN_CAPTION_SECONDS - 1e-9:
        return None
    lengths = [len(_join(group)) for group in groups]
    total = sum(lengths)
    for index, (group, length) in enumerate(zip(groups, lengths, strict=True)):
        share = span * length / total
        if share < MIN_CAPTION_SECONDS - 1e-9:
            return False
        name = lead if index == 0 else ""
        if len(group) > 1 and (
            share > MAX_CAPTION_SECONDS + 1e-9
            # More than two full rows and the space between them never fits.
            or len(name) + length > MAX_CAPTION_LINES * (MAX_LINE_CHARS + 1)
            or not _fits_words(group, name)
        ):
            return False
    return True


def _by_characters(line: TranscriptLine, text: str, lead: str) -> list[Caption]:
    """Cut a line without word timings by characters (#901).

    Text that fits one caption keeps the line whole. Longer text is cut at
    the unit boundaries nearest even shares of its characters: words, or the
    characters of a word too long for one row (a sentence in Chinese,
    Japanese or Thai, which use no spaces). The number of captions starts at
    the least the text and the span could need and grows until every caption
    fits the row limits and gets 1 to :data:`MAX_CAPTION_SECONDS` of the
    line's time, in proportion to its characters: one caption at a time up to
    50, then 2% at a time. Even shares are not always the tightest packing,
    so this can be a caption or two more than the fewest possible (up to 2%
    more on a line that needs over 50). When no count gives every caption a second, the line
    stays whole, as a timed line whose cuts come too fast does.
    """
    units = _units(text)
    span = line.end_seconds - line.start_seconds
    # Text that fits one caption stays whole, whatever its span: with no word
    # times, cutting a short phrase by the clock would only scatter its words.
    whole = [Caption(line.start_seconds, line.end_seconds, line.speaker, _layout(units, lead))]
    if len(units) < 2 or _fits_words(units, lead):
        return whole
    # No caption holds more than two rows and the space between them, so the
    # text alone needs at least this many.
    by_text = ceil((len(lead) + len(text)) / (MAX_CAPTION_LINES * (MAX_LINE_CHARS + 1)))
    lowest = max(2, ceil(span / MAX_CAPTION_SECONDS), by_text)
    count = min(lowest, len(units))
    while True:
        groups = _even_groups(units, count)
        verdict = _shares_fit(groups, span, lead)
        if verdict is not False or count == len(units):
            break
        # One more caption at a time up to 50; past that, 2% more, so a very
        # long line takes a few tries instead of thousands (a 2% bound on how
        # far past the least even-share count this can land).
        count = min(count + max(1, count // 50), len(units))
    if not verdict:
        return whole
    texts = [_join(group) for group in groups]
    shares = list(accumulate((len(part) for part in texts), initial=0))
    bounds = [line.start_seconds + span * share / shares[-1] for share in shares[:-1]]
    bounds.append(line.end_seconds)
    return [
        Caption(start, end, line.speaker, _layout(group, lead if index == 0 else ""))
        for index, (group, (start, end)) in enumerate(zip(groups, pairwise(bounds), strict=True))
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
