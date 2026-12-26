"""Deterministic fake providers satisfying the client protocols."""

import dataclasses
from pathlib import Path

from tests.contracts.conftest import load_service_module
from voxint.clients.base import (
    DiarizationResult,
    DiarizationTurn,
    EmbeddingEntry,
    EmbeddingResult,
    EnhancementBatchResult,
    EnhancementRequestSegment,
    MissedSpeechCheck,
    SpeakerNameHint,
    TranscriptionBatching,
    TranscriptionResult,
    TranscriptionSegment,
    TranscriptionWord,
)
from voxint.clients.llm import LLMError

FAKE_EMBEDDING_SPACE = "fake-192-v1"

# The whisper service's own prompt renderer (#743), so the fake reports the
# prompt the real service would submit. The fake engine has no tokenizer: its
# budget is the char cap only (every prompt counts as zero tokens).
_whisper_prompt = load_service_module("whisper", "prompt")
FAKE_PROMPT_BUDGET = _whisper_prompt.PromptBudget(
    count_tokens=lambda prompt: 0, token_window=0
)


def render_fake_prompt(
    prompt_terms: tuple[str, ...], reserved_terms: tuple[str, ...] = ()
) -> str | None:
    """The service renderer under the char-cap-only fake budget."""
    rendered: str | None = _whisper_prompt.render_prompt(
        prompt_terms, reserved_terms, FAKE_PROMPT_BUDGET
    )
    return rendered


def _fake_words(text: str, start: float, end: float) -> tuple[TranscriptionWord, ...]:
    """Evenly-spaced word timings spanning [start, end) for a segment's text —
    deterministic, so the transcribe stage's word bucketing runs on the fakes."""
    tokens = text.split()
    if not tokens:
        return ()
    step = (end - start) / len(tokens)
    return tuple(
        TranscriptionWord(
            start_seconds=start + i * step,
            end_seconds=start + (i + 1) * step,
            word=token,
            confidence=0.9,
        )
        for i, token in enumerate(tokens)
    )


class FakeASR:
    def __init__(
        self,
        *,
        language: str | None = "en",
        language_probability: float | None = None,
        batching: TranscriptionBatching | None = None,
        word_counts: bool = True,
        missed_speech: MissedSpeechCheck | None = None,
        missed_speech_error: str | None = None,
    ) -> None:
        # Records the terms of the most recent transcribe call and the prompt
        # the fake reported using, so tests can assert which vocabulary actually
        # reached ASR.
        self.last_prompt_terms: tuple[str, ...] = ()
        self.last_reserved_terms: tuple[str, ...] = ()
        self.last_initial_prompt: str | None = None
        # What the fake reports as the detected language + score (#124);
        # defaults mirror a pre-#124 service (en, no score).
        self.language = language
        self.language_probability = language_probability
        # What the fake reports as the batched decode's provenance (#838);
        # None mirrors a pre-#838 service.
        self.batching = batching
        # Whether segments carry their word_count (#832), as a current service
        # does; False mirrors a service older than #832.
        self.word_counts = word_counts
        # What the fake reports for the missed-speech check (#837): a parsed
        # check, or the client's error for a malformed one; both None mirrors
        # an unprompted decode or a service older than #837.
        self.missed_speech = missed_speech
        self.missed_speech_error = missed_speech_error

    def transcribe(
        self,
        audio_path: Path,
        *,
        prompt_terms: tuple[str, ...] = (),
        reserved_terms: tuple[str, ...] = (),
    ) -> TranscriptionResult:
        self.last_prompt_terms = prompt_terms
        self.last_reserved_terms = reserved_terms
        self.last_initial_prompt = render_fake_prompt(prompt_terms, reserved_terms)
        segments: tuple[TranscriptionSegment, ...] = (
            TranscriptionSegment(0.0, 4.0, "hello and welcome to the show"),
            TranscriptionSegment(4.0, 8.0, "thanks for having me"),
            TranscriptionSegment(8.0, 9.0, "mm", suspect=True),
        )
        per_segment = [
            _fake_words(seg.text, seg.start_seconds, seg.end_seconds) for seg in segments
        ]
        words = tuple(w for seg_words in per_segment for w in seg_words)
        if self.word_counts:
            segments = tuple(
                dataclasses.replace(seg, word_count=len(seg_words))
                for seg, seg_words in zip(segments, per_segment, strict=True)
            )
        return TranscriptionResult(
            segments=segments,
            language=self.language,
            language_probability=self.language_probability,
            words=words,
            initial_prompt_used=self.last_initial_prompt,
            batching=self.batching,
            missed_speech=self.missed_speech,
            missed_speech_error=self.missed_speech_error,
        )


class FakeDiarizer:
    def diarize(
        self,
        audio_path: Path,
        *,
        max_speakers: int | None = None,
        num_speakers: int | None = None,
    ) -> DiarizationResult:
        # The count hints are accepted (the Protocol carries them) but do not
        # steer this deterministic fixture: production flow-through of the hints
        # is covered at the HTTP-client layer. num_speakers reports the distinct
        # labels below, mirroring the service's own len(distinct) computation.
        turns = (
            DiarizationTurn(0.0, 4.0, "SPEAKER_00"),
            DiarizationTurn(4.0, 9.0, "SPEAKER_01"),
            # Repeated label + sub-second window: exercises the skip path
            # and proves labels may repeat across turns (real diarization
            # always produces many turns per speaker).
            DiarizationTurn(8.5, 9.0, "SPEAKER_00", overlap=True, overlap_seconds=0.5),
        )
        return DiarizationResult(turns=turns, num_speakers=len({t.label for t in turns}))


class FakeEmbedder:
    def __init__(self, embedding_space: str = FAKE_EMBEDDING_SPACE) -> None:
        self.embedding_space = embedding_space

    def embed(
        self, audio_path: Path, windows: tuple[tuple[float, float], ...]
    ) -> EmbeddingResult:
        return EmbeddingResult(
            embedding_space=self.embedding_space,
            entries=tuple(
                # Sub-second windows are skipped, mirroring the titanet service's
                # quality gate, so pipeline code must handle skipped entries.
                EmbeddingEntry(embedding=None, snr_db=None, skip_reason="too_short")
                if (end - start) < 1.0
                else EmbeddingEntry(
                    embedding=tuple(float(i + 1) / 192.0 for _ in range(192)),
                    snr_db=20.0,
                )
                for i, (start, end) in enumerate(windows)
            ),
        )


class FakeLLM:
    """Capitalizes each segment; optionally emits canned name hints once."""

    def __init__(self, name_hints: tuple[SpeakerNameHint, ...] = ()) -> None:
        self._name_hints = name_hints
        self.calls: list[tuple[EnhancementRequestSegment, ...]] = []
        # Per-call context strings, so tests can assert the #11 pack fragments
        # reach the client (context = enhancement_context; attribution = the
        # name_attribution_context block).
        self.contexts: list[str] = []
        self.attribution_contexts: list[str] = []
        # Per-call want_name_hints, so wiring tests can assert the bundled path
        # (#85) suppresses the hints channel (False) while BYO leaves it on.
        self.want_name_hints_calls: list[bool] = []

    def enhance_segments(
        self,
        segments: tuple[EnhancementRequestSegment, ...],
        context: str,
        *,
        name_attribution_context: str = "",
        want_name_hints: bool = True,
    ) -> EnhancementBatchResult:
        self.calls.append(segments)
        self.contexts.append(context)
        self.attribution_contexts.append(name_attribution_context)
        self.want_name_hints_calls.append(want_name_hints)
        hints = self._name_hints if len(self.calls) == 1 and want_name_hints else ()
        return EnhancementBatchResult(
            enhanced={s.segment_index: s.text.capitalize() for s in segments},
            name_hints=hints,
        )


class FailingLLM:
    """Every call raises — exercises the degraded-success path."""

    def enhance_segments(
        self,
        segments: tuple[EnhancementRequestSegment, ...],
        context: str,
        *,
        name_attribution_context: str = "",
        want_name_hints: bool = True,
    ) -> EnhancementBatchResult:
        raise LLMError("endpoint down")
