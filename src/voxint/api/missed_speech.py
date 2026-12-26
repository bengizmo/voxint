"""Read the "possible missed speech" check (#837) back for the review console.

The transcribe stage stores the whisper service's per-window check on the
attempt's ``StageRun.metrics`` (``asr_missed_speech``). The console reads the
latest completed transcribe attempt's entry and hands the flagged windows to
the editor island, which projects them onto transcript lines by time overlap
when it renders (frontend/src/lib/missed-speech.ts), so splitting or merging
lines can neither lose a flag nor duplicate one.

Only ``low_word_rate`` is shown (maintainer decision on #837). The other
recorded reason, ``long_edge_gap``, stays in storage until a larger corpus has
scored it. Nothing here changes text or exports.
"""

from __future__ import annotations

import math
import uuid
from dataclasses import dataclass
from typing import Any, Literal

from sqlalchemy import select
from sqlalchemy.orm import Session

from voxint.db.models import Stage, StageRun, StageStatus
from voxint.pipeline.stages.transcribe import ASR_MISSED_SPEECH_METRICS_KEY

# The one reason the console shows.
SHOWN_REASON = "low_word_rate"


def clock(seconds: float) -> str:
    """``m:ss`` (``h:mm:ss`` past an hour), floored, as the editor's
    ``formatTime`` writes it, so the run page and the editor name a part alike."""
    total = int(seconds)
    hours, rest = divmod(total, 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes}:{secs:02d}"


@dataclass(frozen=True)
class FlaggedWindow:
    """A shown window on the original timeline."""

    start_seconds: float
    end_seconds: float

    @property
    def label(self) -> str:
        return f"{clock(self.start_seconds)} to {clock(self.end_seconds)}"


@dataclass(frozen=True)
class RunMissedSpeech:
    """What the console knows about a run's missed-speech check.

    ``status`` is ``"checked"`` when a result was stored, ``"malformed"`` when
    the service sent one the client could not read (nothing is flagged then).
    """

    status: Literal["checked", "malformed"]
    windows_checked: int
    flagged: tuple[FlaggedWindow, ...]


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except OverflowError:  # a stored integer too large for a float
        return None
    return number if math.isfinite(number) else None


def parse_stored(entry: Any) -> RunMissedSpeech | None:
    """Read one stored ``asr_missed_speech`` entry. None when absent.

    The entry is written by the transcribe stage, but it is read on every
    page render, so a damaged row reads as ``"malformed"`` rather than
    raising.
    """
    if entry is None:
        return None
    malformed = RunMissedSpeech(status="malformed", windows_checked=0, flagged=())
    if not isinstance(entry, dict) or entry.get("v") != 1:
        return malformed
    if entry.get("status") != "checked":
        return malformed
    windows = entry.get("windows")
    if not isinstance(windows, list):
        return malformed
    flagged: list[FlaggedWindow] = []
    for window in windows:
        if not isinstance(window, dict):
            return malformed
        reasons = window.get("reasons")
        if not isinstance(reasons, list):
            return malformed
        if SHOWN_REASON not in reasons:
            continue
        start = _number(window.get("start_seconds"))
        end = _number(window.get("end_seconds"))
        if start is None or end is None or start < 0 or end < start:
            return malformed
        flagged.append(FlaggedWindow(start, end))
    return RunMissedSpeech(
        status="checked", windows_checked=len(windows), flagged=tuple(flagged)
    )


def run_missed_speech(session: Session, run_id: uuid.UUID) -> RunMissedSpeech | None:
    """The check from the run's latest completed transcribe attempt.

    None when that attempt recorded none: the run had no vocabulary, ran on a
    service without the check, or has not been transcribed. A later attempt
    without the entry wins over an older one with it, so a re-transcription
    without vocabulary clears the flags.
    """
    metrics = session.execute(
        select(StageRun.metrics)
        .where(
            StageRun.pipeline_run_id == run_id,
            StageRun.stage == Stage.TRANSCRIBE.value,
            StageRun.status == StageStatus.COMPLETED.value,
        )
        .order_by(StageRun.processing_cycle.desc(), StageRun.attempt.desc())
        .limit(1)
    ).scalar_one_or_none()
    if not isinstance(metrics, dict):
        return None
    return parse_stored(metrics.get(ASR_MISSED_SPEECH_METRICS_KEY))


def island_windows(check: RunMissedSpeech | None) -> list[dict[str, float]]:
    """The transcript islands' ``missedSpeechWindows`` prop: shown windows only."""
    if check is None:
        return []
    return [{"start": w.start_seconds, "end": w.end_seconds} for w in check.flagged]
