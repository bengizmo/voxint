"""The "possible missed speech" check (#837). Pure Python, torch- and fw-free.

With a vocabulary prompt, faster-whisper's batched decoder sometimes returns
far less text than a window holds: it skips the start, echoes the prompt,
loops, or returns almost nothing. No threshold on the batched path catches
this, and the unprompted decode of the same audio is unaffected. This module
measures each packed VAD window against the decode it produced, so the review
console can point an operator at the parts worth a listen. It reads the decode
and never changes it.

It runs only when ``initial_prompt`` is non-empty and only on the batched VAD
path; callers leave the response field absent otherwise, so an unprompted
response is byte-identical to one from a service without this check.

Per window it records the original-timeline span, the speech seconds (see
``MISSED_SPEECH_*`` in ``app.backends.vad_plan`` for the exact denominator),
the raw decoded word count and rate, the gaps before the first word and after
the last, and the reasons that fired:

* ``low_word_rate``: at least ``MISSED_SPEECH_MIN_SPEECH_SECONDS`` of speech
  and a rate strictly below ``MISSED_SPEECH_MIN_WORDS_PER_SPEECH_SECOND``.
  The only reason the console shows.
* ``long_edge_gap``: a lead or tail gap strictly longer than
  ``MISSED_SPEECH_LONG_EDGE_GAP_SECONDS``, with the edge(s) in ``gap_edges``.
  Recorded for scoring on a larger corpus; never shown.

Every window is listed, flagged or not, so a later measurement can count the
misses and re-score other thresholds from stored runs.

Windows are matched to segments by faster-whisper's ``seek``: the batched
``forward`` stamps every segment with ``int(window offset * frames_per_second)``
(faster-whisper 1.2.1, ``BatchedInferencePipeline.forward``), on both engines
and unchanged by time restoration. A segment whose ``seek`` names no window
means the plan is not the one that was decoded; that raises
:class:`MissedSpeechPlanMismatch` rather than reporting flags for the wrong
audio.

The check is advisory and must never fail a decode. Engines call it only
through :func:`guarded_missed_speech`, which turns any failure (the mismatch,
the legacy engine's second audio decode and VAD pass, a detector bug, or a
result the response schema rejects) into an error log and an absent field.
"""

from __future__ import annotations

import bisect
import logging
from collections.abc import Callable, Sequence
from typing import Any

from app.backends.vad_plan import (
    MISSED_SPEECH_DETECTOR_VERSION,
    MISSED_SPEECH_LONG_EDGE_GAP_SECONDS,
    MISSED_SPEECH_MIN_SPEECH_SECONDS,
    MISSED_SPEECH_MIN_WORDS_PER_SPEECH_SECOND,
    MISSED_SPEECH_PARAMS,
    SAMPLING_RATE,
    VAD_PLAN_VERSION,
)

logger = logging.getLogger(__name__)

# The faster-whisper release whose ``BatchedInferencePipeline.forward`` was read
# for the seek stamping above (and ``collect_chunks`` for the window spans). A
# contract test fails when a requirements file pins anything else, so a bump
# re-checks the stamping before the check silently stops reporting.
SEEK_STAMPING_VERIFIED_ON = "1.2.1"

# faster-whisper 1.2.1 ``WhisperModel.frames_per_second``: the feature
# extractor's 16 kHz sampling rate over its hop length of 160 samples.
FRAMES_PER_SECOND = 100

LOW_WORD_RATE = "low_word_rate"
LONG_EDGE_GAP = "long_edge_gap"


class MissedSpeechPlanMismatch(RuntimeError):
    """The VAD plan does not describe the windows that were decoded."""


def window_reasons(
    *,
    speech_seconds: float,
    word_count: int,
    lead_gap_seconds: float,
    tail_gap_seconds: float,
) -> tuple[list[str], list[str]]:
    """The reasons that fire for one window, and the long gap edges.

    Compared on unrounded values; the response rounds only for display.
    """
    reasons: list[str] = []
    if (
        speech_seconds >= MISSED_SPEECH_MIN_SPEECH_SECONDS
        and word_count / speech_seconds < MISSED_SPEECH_MIN_WORDS_PER_SPEECH_SECOND
    ):
        reasons.append(LOW_WORD_RATE)
    edges = [
        edge
        for edge, gap in (("lead", lead_gap_seconds), ("tail", tail_gap_seconds))
        if gap > MISSED_SPEECH_LONG_EDGE_GAP_SECONDS
    ]
    if edges:
        reasons.append(LONG_EDGE_GAP)
    return reasons, edges


def _window_spans(
    windows_metadata: Sequence[dict[str, Any]], speech_chunks: Sequence[dict[str, int]]
) -> list[tuple[int, int, int]]:
    """Each window's (start sample, end sample, speech samples) on the original
    timeline.

    A window is the run of global speech chunks whose packed position falls in
    ``[offset, offset + duration)``. ``chunks_metadata["segments"]`` is not
    used: faster-whisper 1.2.1's ``collect_chunks`` leaves the first chunk of
    every window after the first out of it.
    """
    packed_starts: list[int] = []
    position = 0
    for chunk in speech_chunks:
        packed_starts.append(position)
        position += chunk["end"] - chunk["start"]
    spans: list[tuple[int, int, int]] = []
    for index, meta in enumerate(windows_metadata):
        offset = round(float(meta["offset"]) * SAMPLING_RATE)
        duration = round(float(meta["duration"]) * SAMPLING_RATE)
        lo = bisect.bisect_left(packed_starts, offset)
        hi = bisect.bisect_left(packed_starts, offset + duration)
        members = speech_chunks[lo:hi]
        if (
            not members
            or packed_starts[lo] != offset
            or sum(c["end"] - c["start"] for c in members) != duration
        ):
            raise MissedSpeechPlanMismatch(
                f"VAD window {index} (offset {meta['offset']}, duration "
                f"{meta['duration']}) does not line up with the speech chunks"
            )
        spans.append((members[0]["start"], members[-1]["end"], duration))
    return spans


def detect_missed_speech(
    windows_metadata: Sequence[dict[str, Any]],
    speech_chunks: Sequence[dict[str, int]],
    segments: Sequence[Any],
) -> dict[str, Any]:
    """Run the check over one decode.

    ``windows_metadata`` is the plan's per-window ``chunks_metadata`` (packed
    ``offset`` and ``duration`` in seconds), ``speech_chunks`` its global
    integer-sample chunk list, and ``segments`` the decode's segments after
    time restoration (each with ``seek`` and ``words`` on the original
    timeline), from the attempt that produced the transcript.
    """
    spans = _window_spans(windows_metadata, speech_chunks)
    by_seek: dict[int, int] = {}
    for index, meta in enumerate(windows_metadata):
        seek = int(float(meta["offset"]) * FRAMES_PER_SECOND)
        if seek in by_seek:
            raise MissedSpeechPlanMismatch(
                f"VAD windows {by_seek[seek]} and {index} share seek {seek}"
            )
        by_seek[seek] = index

    window_words: list[list[Any]] = [[] for _ in spans]
    for segment in segments:
        owner = by_seek.get(segment.seek)
        if owner is None:
            raise MissedSpeechPlanMismatch(
                f"a decoded segment has seek {segment.seek}, which matches no VAD window"
            )
        window_words[owner].extend(segment.words or [])

    windows: list[dict[str, Any]] = []
    for index, ((start, end, speech), words) in enumerate(
        zip(spans, window_words, strict=True)
    ):
        start_s = start / SAMPLING_RATE
        end_s = end / SAMPLING_RATE
        speech_s = speech / SAMPLING_RATE
        if words:
            lead = float(words[0].start) - start_s
            tail = end_s - float(words[-1].end)
        else:
            # No words: the whole window is a gap on both edges.
            lead = tail = end_s - start_s
        reasons, edges = window_reasons(
            speech_seconds=speech_s,
            word_count=len(words),
            lead_gap_seconds=lead,
            tail_gap_seconds=tail,
        )
        windows.append(
            {
                "window_index": index,
                "start_seconds": round(start_s, 3),
                "end_seconds": round(end_s, 3),
                "speech_seconds": round(speech_s, 3),
                "word_count": len(words),
                "words_per_speech_second": round(len(words) / speech_s, 3),
                "lead_gap_seconds": round(lead, 3),
                "tail_gap_seconds": round(tail, 3),
                "reasons": reasons,
                "gap_edges": edges,
            }
        )
    return {
        "detector_version": MISSED_SPEECH_DETECTOR_VERSION,
        "vad_plan_version": VAD_PLAN_VERSION,
        "thresholds": dict(MISSED_SPEECH_PARAMS),
        "windows": windows,
    }


def guarded_missed_speech(compute: Callable[[], dict[str, Any]]) -> dict[str, Any] | None:
    """Run the check; on any failure log it at error level and return ``None``.

    ``None`` leaves the response field absent, which the app already reads as
    "no check" and which flags nothing, so a broken check costs the flags and
    never the transcript. The result is validated against the response schema
    here, inside the guard, so a value the schema rejects is omitted too
    instead of failing the request after a good decode.
    """
    try:
        result = compute()
        from app.schemas import MissedSpeech

        MissedSpeech.model_validate(result)
    except Exception:
        logger.error(
            "The possible-missed-speech check failed, so this response omits it "
            "(the transcription itself is unaffected)",
            exc_info=True,
        )
        return None
    return result
