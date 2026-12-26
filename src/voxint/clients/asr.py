"""HTTP client for the whisper service's v1 transcription contract."""

import logging
import math
from pathlib import Path
from typing import Any

from voxint.clients._http import ServiceHttpClient, finite_interval
from voxint.clients.base import (
    WORD_COUNT_MISMATCH_MESSAGE,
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
