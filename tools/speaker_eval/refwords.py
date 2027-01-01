"""Reference words: AMI word times, Whisper's offset from them, and SegLST for tcpWER.

A subset may carry reference words next to its RTTM, as
``refs/<subset>/<recording>.words.json``: a SegLST list of rows
(``session_id``, ``speaker``, ``start_time``, ``end_time``, ``words``). AMI
rows are single words from the AMI manual annotations (``ami-words``);
``libri2spk`` rows are whole utterances (``synth-2spk``).

:func:`word_offsets` aligns a transcript's words to single-word reference rows
by exact normalised text, keeping only runs of ``MIN_RUN`` or more matching
words so a common word never pairs across a gap. :func:`seglst_words`
normalises rows for MeetEval (lowercase, punctuation stripped, one row per
word where word times are known).
"""

from __future__ import annotations

import difflib
import json
import re
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tools.speaker_eval.data import Uem, refs_dir
from tools.speaker_eval.lines import _inside

MIN_RUN = 3
_KEEP = re.compile(r"[^a-z0-9' ]")


def normalize(text: str) -> list[str]:
    """Lowercase tokens with punctuation removed; a hyphen splits a word."""
    return _KEEP.sub("", text.lower().replace("-", " ")).split()


def in_uem(uem: Uem | None, start: float, end: float) -> bool:
    """The harness's one in-UEM rule (midpoint, half-open), for both sides."""
    return _inside(uem, start, end)


def per_word(rows: Sequence[dict[str, Any]]) -> bool:
    """Whether reference rows are single words (AMI), not whole turns: at most
    one row in twenty normalises to more than one token (``uh-huh``)."""
    multi = sum(len(normalize(r["words"])) > 1 for r in rows)
    return bool(rows) and multi * 20 <= len(rows)


def ami_speakers(meetings_xml: Path) -> dict[tuple[str, str], str]:
    """(meeting, NXT agent letter) to the speaker's global name, the RTTM's id."""
    names: dict[tuple[str, str], str] = {}
    for meeting in ET.parse(meetings_xml).getroot().iter("meeting"):
        for speaker in meeting.iter("speaker"):
            observation, agent = meeting.get("observation"), speaker.get("nxt_agent")
            name = speaker.get("global_name")
            if observation and agent and name:
                names[observation, agent] = name
    return names


def ami_reference_words(
    annotations: Path, meeting: str, speakers: dict[tuple[str, str], str]
) -> list[dict[str, Any]]:
    """One SegLST row per timed, non-punctuation word of a meeting, in time order.

    ``annotations`` is the unpacked ``ami_public_manual`` folder. An agent with
    no speaker in ``meetings.xml`` is skipped (EN2002c's agent D has no words).
    """
    rows: list[dict[str, Any]] = []
    for path in sorted((annotations / "words").glob(f"{meeting}.*.words.xml")):
        name = speakers.get((meeting, path.name.split(".")[1]))
        if name is None:
            continue
        for w in ET.parse(path).getroot():
            start, end = w.get("starttime"), w.get("endtime")
            text = (w.text or "").strip()
            if w.tag != "w" or w.get("punc") == "true" or start is None or end is None:
                continue
            if normalize(text):
                rows.append(
                    {
                        "session_id": meeting,
                        "speaker": name,
                        "start_time": float(start),
                        "end_time": float(end),
                        "words": text,
                    }
                )
    rows.sort(key=lambda r: (r["start_time"], r["end_time"], r["speaker"]))
    return rows


def load_reference_words(workdir: Path, subset: str, recording: str) -> list[dict[str, Any]] | None:
    path = refs_dir(workdir, subset) / f"{recording}.words.json"
    if not path.exists():
        return None
    rows: list[dict[str, Any]] = json.loads(path.read_text())
    return rows


@dataclass(frozen=True)
class Offset:
    start: float  # hypothesis minus reference, seconds
    end: float
    reference_seconds: float
    # The previous reference word (by start time) is another speaker's and ends
    # before this one starts: a turn change, not overlap or a backchannel
    # interleaved with this speaker's words.
    after_change: bool


def word_offsets(
    reference: Sequence[dict[str, Any]],
    hypothesis: Iterable[tuple[float, float, str]],
    uem: Uem | None = None,
) -> list[Offset]:
    """Offsets of hypothesis words matched to single-word reference rows."""
    ref = [
        r
        for r in sorted(reference, key=lambda r: r["start_time"])
        if len(normalize(r["words"])) == 1 and in_uem(uem, r["start_time"], r["end_time"])
    ]
    hyp = [
        h for h in sorted(hypothesis) if len(normalize(h[2])) == 1 and in_uem(uem, h[0], h[1])
    ]
    a = [normalize(r["words"])[0] for r in ref]
    b = [normalize(h[2])[0] for h in hyp]
    out: list[Offset] = []
    matcher = difflib.SequenceMatcher(None, a, b, autojunk=False)
    for block in matcher.get_matching_blocks():
        if block.size < MIN_RUN:
            continue
        for k in range(block.size):
            r, h = ref[block.a + k], hyp[block.b + k]
            i = block.a + k
            out.append(
                Offset(
                    h[0] - r["start_time"],
                    h[1] - r["end_time"],
                    r["end_time"] - r["start_time"],
                    i > 0
                    and ref[i - 1]["speaker"] != r["speaker"]
                    and ref[i - 1]["end_time"] <= r["start_time"],
                )
            )
    return out


def seglst_words(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Rows normalised for MeetEval: one row per word when the row carries
    ``word_tokens`` and ``word_times``, else the row with its words
    normalised. Rows left with no word are dropped. A token with whitespace
    inside it, or tokens and times of different lengths, raise ValueError."""
    out: list[dict[str, Any]] = []
    for row in rows:
        base = {k: row[k] for k in ("session_id", "speaker", "start_time", "end_time")}
        tokens = row.get("word_tokens")
        times = row.get("word_times")
        if tokens is not None and times is not None:
            if len(tokens) != len(times):
                raise ValueError(f"{len(tokens)} word tokens but {len(times)} word times")
            for token, (start, end) in zip(tokens, times, strict=True):
                if any(c.isspace() for c in token.strip()):
                    raise ValueError(f"whitespace inside word token {token!r}")
                for word in normalize(token):
                    out.append({**base, "start_time": start, "end_time": end, "words": word})
        elif words := normalize(row["words"]):
            out.append({**base, "words": " ".join(words)})
    return out
