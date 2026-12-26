"""HTTP client for the whisper service's v1 transcription contract."""

import logging
import math
from pathlib import Path
from typing import Any

from voxint.clients._http import ServiceHttpClient, finite_interval
from voxint.clients.base import (
    MISSED_SPEECH_GAP_EDGES,
    MISSED_SPEECH_REASONS,
    WORD_COUNT_MISMATCH_MESSAGE,
    MissedSpeechCheck,
    MissedSpeechWindow,
    TranscriptionBatching,
    TranscriptionResult,
    TranscriptionSegment,
    TranscriptionWord,
)
from voxint.clients.errors import ProtocolError

logger = logging.getLogger(__name__)


def _parse_unit_interval(raw: Any, field: str) -> float | None:
    """A missing/null value stays None; anything present must be a finite
    number in [0, 1]. We validate rather than clamp so a malformed value is a
    loud ProtocolError, never a silently-massaged score."""
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ProtocolError(f"{field} must be a number or null")
    value = float(raw)
    if not math.isfinite(value) or not (0.0 <= value <= 1.0):
        raise ProtocolError(f"{field} must be finite in [0, 1]")
    return value


def _parse_confidence(raw: Any) -> float | None:
    """Segment/word confidence: exp(avg_logprob), already clamped by the
    whisper service."""
    return _parse_unit_interval(raw, "segment confidence")


class HttpASRClient(ServiceHttpClient):
    def transcribe(
        self,
        audio_path: Path,
        *,
        prompt_terms: tuple[str, ...] = (),
        reserved_terms: tuple[str, ...] = (),
    ) -> TranscriptionResult:
        # language: null opts into the contract's documented auto-detect path
        # (#124). Sent explicitly because the v1 OMITTED-field default is "en" —
        # that default is contract for other callers and stays untouched.
        payload: dict[str, Any] = {
            "path": self.relative_path(audio_path),
            "language": None,
        }
        # The vocabulary goes as terms (#743): the service renders the prompt and
        # bounds it by its engine's prompt token window, which only the service
        # knows. With no terms at all the keys are omitted (the contract treats
        # absence as "no bias"), so a vocabulary-free request is unchanged.
        sent_terms = bool(prompt_terms or reserved_terms)
        if sent_terms:
            payload["prompt_terms"] = list(prompt_terms)
            payload["reserved_terms"] = list(reserved_terms)
        body = self.post_json("/v1/transcribe", payload)
        try:
            segments = []
            for seg in body["segments"]:
                start, end = finite_interval(
                    seg["start_seconds"], seg["end_seconds"], zero_length_ok=True
                )
                text, suspect = seg["text"], seg.get("suspect", False)
                if not isinstance(text, str) or not isinstance(suspect, bool):
                    raise ProtocolError("segment text/suspect have wrong types")
                confidence = _parse_confidence(seg.get("confidence"))
                segments.append(
                    TranscriptionSegment(
                        start_seconds=start,
                        end_seconds=end,
                        text=text,
                        suspect=suspect,
                        confidence=confidence,
                        word_count=_parse_word_count(seg.get("word_count")),
                    )
                )
            language = body["language"]
            if language is not None and not isinstance(language, str):
                raise ProtocolError("language must be a string or null")
            # Absent key = an older service that predates the field (#124);
            # present-but-malformed is loud, mirroring segment confidence.
            language_probability = _parse_unit_interval(
                body.get("language_probability"), "language_probability"
            )
            # A score describes a detected language; a compliant service never
            # pairs one with a null/empty language, so contradictory provenance
            # is a loud contract violation, not something to persist.
            if language_probability is not None and not language:
                raise ProtocolError("language_probability requires a language")
            # Word timings (word_timestamps=True) are a flat, run-level list in
            # the v1 contract. A service or fake that OMITS the key predates #59;
            # treat that as "no word data". A present-but-null value is not
            # back-compat — it's a malformed current response, so it must be loud.
            words = _parse_words(body["words"]) if "words" in body else ()
            initial_prompt_used, prompt_tokens = _parse_prompt_provenance(
                body, required=sent_terms
            )
            # Absent or null = an older service, or the non-batched decode
            # (#838). Provenance only: a malformed or newer-shaped object is
            # logged and dropped, never allowed to fail a finished decode.
            try:
                batching = _parse_batching(body.get("batching"))
            except ProtocolError as exc:
                logger.warning(
                    "ignoring unrecognised whisper batching provenance (%s): %r",
                    exc.message,
                    body.get("batching"),
                )
                batching = None
            # Present only for a prompted batched decode (#837). Advisory: a
            # malformed field is logged and reported as such, never allowed to
            # fail a finished decode.
            missed_speech: MissedSpeechCheck | None = None
            missed_speech_error: str | None = None
            if "missed_speech" in body:
                try:
                    missed_speech = _parse_missed_speech(body["missed_speech"])
                except Exception as exc:  # advisory: recorded as malformed, not masked
                    # Any parser failure (ProtocolError, or a TypeError,
                    # ValueError or OverflowError from a damaged value) is
                    # stored as "malformed" with its text, so nothing is hidden
                    # and the transcription still lands.
                    missed_speech_error = (
                        exc.message if isinstance(exc, ProtocolError) else repr(exc)
                    )
                    logger.warning(
                        "ignoring a malformed whisper missed_speech result (%s)",
                        missed_speech_error,
                    )
        except (KeyError, TypeError, ValueError) as exc:
            raise ProtocolError(f"malformed transcribe response: {exc!r}") from exc
        return TranscriptionResult(
            segments=tuple(segments),
            language=language,
            language_probability=language_probability,
            words=words,
            initial_prompt_used=initial_prompt_used,
            prompt_tokens=prompt_tokens,
            batching=batching,
            missed_speech=missed_speech,
            missed_speech_error=missed_speech_error,
        )


def _parse_word_count(raw: Any) -> int | None:
    """A segment's additive ``word_count`` (#832). Absent or null means the
    service predates the field; anything present must be a non-negative
    integer. A malformed value is a loud ProtocolError, never dropped: dropping
    it would quietly send the run back to time-based word placement, the
    misassignment this field exists to fix. Whether the counts agree with the
    word list is checked by the transcribe stage, which sees every segment."""
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 0:
        raise ProtocolError(
            f"{WORD_COUNT_MISMATCH_MESSAGE}: a segment's word_count must be a"
            " non-negative integer or null. Nothing from this attempt was stored."
        )
    return raw


def _parse_prompt_provenance(
    body: dict[str, Any], *, required: bool
) -> tuple[str | None, int | None]:
    """The prompt the service actually decoded with, and its token count (#743).

    When terms were sent, ``initial_prompt_used`` must be present: a service
    that accepts terms always reports what it kept, and run provenance is
    stamped from it, so a missing key is a loud ProtocolError. Without terms an
    absent key is an older service and means no prompt."""
    if required and "initial_prompt_used" not in body:
        raise ProtocolError("initial_prompt_used missing from a terms request")
    used = body.get("initial_prompt_used")
    if used is not None and not isinstance(used, str):
        raise ProtocolError("initial_prompt_used must be a string or null")
    tokens = body.get("prompt_tokens")
    if tokens is not None and (
        isinstance(tokens, bool) or not isinstance(tokens, int) or tokens < 0
    ):
        raise ProtocolError("prompt_tokens must be a non-negative integer or null")
    return used, tokens


def _positive_int(raw: Any, field: str) -> int:
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 1:
        raise ProtocolError(f"{field} must be a positive integer")
    return raw


def _parse_batching(raw: Any) -> TranscriptionBatching | None:
    """Parse the additive ``batching`` object (#838), strictly.

    ``attempts`` is 1 or 2 and must agree with the rest: one attempt uses the
    requested batch and carries no retry; two attempts used a smaller batch
    and carry the first attempt's error text and wall time. Anything else
    raises ProtocolError, which the caller turns into "nothing recorded".
    """
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ProtocolError("batching must be an object or null")
    requested = _positive_int(raw.get("batch_size_requested"), "batch_size_requested")
    used = _positive_int(raw.get("batch_size_used"), "batch_size_used")
    attempts = _positive_int(raw.get("attempts"), "attempts")
    retry = raw.get("oom_retry")
    if attempts == 1:
        if used != requested or retry is not None:
            raise ProtocolError("a single-attempt decode must use the requested batch")
        return TranscriptionBatching(requested, used, attempts)
    if attempts != 2 or used >= requested:
        raise ProtocolError("a retried decode must use a smaller batch, once")
    if not isinstance(retry, dict):
        raise ProtocolError("a retried decode must report oom_retry")
    error = retry.get("first_attempt_error")
    wall = retry.get("first_attempt_wall_seconds")
    if not isinstance(error, str):
        raise ProtocolError("oom_retry.first_attempt_error must be a string")
    if isinstance(wall, bool) or not isinstance(wall, (int, float)):
        raise ProtocolError("oom_retry.first_attempt_wall_seconds must be a number")
    wall_f = float(wall)
    if not math.isfinite(wall_f) or wall_f < 0.0:
        raise ProtocolError("oom_retry.first_attempt_wall_seconds must be finite and >= 0")
    return TranscriptionBatching(
        batch_size_requested=requested,
        batch_size_used=used,
        attempts=attempts,
        first_attempt_error=error,
        first_attempt_wall_seconds=wall_f,
    )


def _finite(raw: Any, field: str, *, minimum: float | None = None) -> float:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ProtocolError(f"{field} must be a number")
    try:
        value = float(raw)
    except OverflowError:  # a JSON integer too large for a float, e.g. 10**400
        raise ProtocolError(f"{field} must be finite") from None
    if not math.isfinite(value):
        raise ProtocolError(f"{field} must be finite")
    if minimum is not None and value < minimum:
        raise ProtocolError(f"{field} must be >= {minimum}")
    return value


def _non_negative_int(raw: Any, field: str) -> int:
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 0:
        raise ProtocolError(f"{field} must be a non-negative integer")
    return raw


def _labels(raw: Any, field: str, allowed: frozenset[str]) -> tuple[tuple[str, ...], bool]:
    """The known labels, in order and once each, and whether any were dropped.

    Unknown values are ignored rather than rejected, so an older app keeps the
    flags it understands when a newer service adds a reason. Only structural
    damage (not a list, or a non-string entry) raises.
    """
    if not isinstance(raw, list) or any(not isinstance(item, str) for item in raw):
        raise ProtocolError(f"{field} must be a list of strings")
    known = tuple(dict.fromkeys(item for item in raw if item in allowed))
    return known, any(item not in allowed for item in raw)


def _parse_missed_speech(raw: Any) -> MissedSpeechCheck:
    """Parse the additive ``missed_speech`` object (#837), strictly.

    Every window must be well formed and listed in order (``window_index``
    0, 1, 2, ...), and ``long_edge_gap`` must come with the edge(s) it names.
    Reason and edge values this app does not know are dropped, keeping the
    known ones. Anything structurally wrong raises ProtocolError, which the
    caller turns into "nothing recorded, malformed".
    """
    if not isinstance(raw, dict):
        raise ProtocolError("missed_speech must be an object")
    version = raw.get("detector_version")
    if isinstance(version, bool) or not isinstance(version, int) or version < 1:
        raise ProtocolError("missed_speech.detector_version must be a positive integer")
    plan_version = raw.get("vad_plan_version")
    if not isinstance(plan_version, str) or not plan_version:
        raise ProtocolError("missed_speech.vad_plan_version must be a non-empty string")
    thresholds = raw.get("thresholds")
    if not isinstance(thresholds, dict) or not thresholds:
        raise ProtocolError("missed_speech.thresholds must be a non-empty object")
    threshold_items = tuple(
        (str(name), _finite(value, f"missed_speech.thresholds.{name}"))
        for name, value in sorted(thresholds.items())
    )
    entries = raw.get("windows")
    if not isinstance(entries, list):
        raise ProtocolError("missed_speech.windows must be a list")
    windows: list[MissedSpeechWindow] = []
    for position, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise ProtocolError("each missed_speech window must be an object")
        index = _non_negative_int(entry.get("window_index"), "window_index")
        if index != position:
            raise ProtocolError("missed_speech windows must be listed in order")
        start = _finite(entry.get("start_seconds"), "start_seconds", minimum=0.0)
        end = _finite(entry.get("end_seconds"), "end_seconds", minimum=start)
        speech = _finite(entry.get("speech_seconds"), "speech_seconds", minimum=0.0)
        if speech <= 0.0:
            raise ProtocolError("speech_seconds must be positive")
        reasons, unknown_reason = _labels(
            entry.get("reasons"), "reasons", MISSED_SPEECH_REASONS
        )
        edges, _ = _labels(entry.get("gap_edges"), "gap_edges", MISSED_SPEECH_GAP_EDGES)
        if "long_edge_gap" in reasons and not edges:
            raise ProtocolError("long_edge_gap must name its gap_edges")
        if edges and "long_edge_gap" not in reasons and not unknown_reason:
            # Edges with no reason that uses them; a reason this app does not
            # know may use them, so only a fully known list can be inconsistent.
            raise ProtocolError("gap_edges given without long_edge_gap")
        if "long_edge_gap" not in reasons:
            edges = ()
        windows.append(
            MissedSpeechWindow(
                window_index=index,
                start_seconds=start,
                end_seconds=end,
                speech_seconds=speech,
                word_count=_non_negative_int(entry.get("word_count"), "word_count"),
                words_per_speech_second=_finite(
                    entry.get("words_per_speech_second"),
                    "words_per_speech_second",
                    minimum=0.0,
                ),
                lead_gap_seconds=_finite(entry.get("lead_gap_seconds"), "lead_gap_seconds"),
                tail_gap_seconds=_finite(entry.get("tail_gap_seconds"), "tail_gap_seconds"),
                reasons=reasons,
                gap_edges=edges,
            )
        )
    return MissedSpeechCheck(
        detector_version=version,
        vad_plan_version=plan_version,
        thresholds=threshold_items,
        windows=tuple(windows),
    )


def _parse_words(raw: Any) -> tuple[TranscriptionWord, ...]:
    """Parse the response's flat ``words`` list, validating each as strictly as
    segments. The caller only reaches here when the ``words`` key is present, so
    anything but a list (``null`` included — the v1 contract types it
    ``list[Word]``) is a loud ProtocolError, never silently dropped."""
    if not isinstance(raw, list):
        raise ProtocolError("words must be a list")
    words: list[TranscriptionWord] = []
    for entry in raw:
        if not isinstance(entry, dict):
            raise ProtocolError("each word must be an object")
        start, end = finite_interval(
            entry["start_seconds"], entry["end_seconds"], zero_length_ok=True
        )
        token = entry["word"]
        # Empty tokens would render as zero-width, unclickable split targets;
        # whisper never emits them. Leading/trailing spaces ARE kept — faster-
        # whisper attaches them to word boundaries and they matter for text.
        if not isinstance(token, str) or token == "":
            raise ProtocolError("word text must be a non-empty string")
        words.append(
            TranscriptionWord(
                start_seconds=start,
                end_seconds=end,
                word=token,
                confidence=_parse_confidence(entry.get("confidence")),
            )
        )
    return tuple(words)
