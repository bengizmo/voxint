"""Give each speaker's share of a divided line its own export line (#872).

The word-level speaker turns can find a speaker change inside one transcript
line. The reading layouts already print each share under its own voice; this
expansion makes the segment-level formats (timed txt, the clock txt, blocks
Markdown, subtitles) do the same. A line without voice parts passes through
untouched, so every other export keeps its bytes.
"""

from collections.abc import Iterable
from dataclasses import replace

from voxint.adjudication.transcript import TranscriptLine


def lines_by_voice(lines: Iterable[TranscriptLine]) -> list[TranscriptLine]:
    """Replace each divided line by one line per speaker share, in order."""
    out: list[TranscriptLine] = []
    for line in lines:
        if not line.voice_parts:
            out.append(line)
            continue
        out.extend(
            replace(
                line,
                start_seconds=part.start_seconds,
                end_seconds=part.end_seconds,
                speaker=part.speaker,
                text=part.text,
                words=part.words,
                voice_parts=(),
            )
            for part in line.voice_parts
        )
    return out
