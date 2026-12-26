"""Provider protocols — the modularity seams.

The pipeline depends only on these protocols; concrete HTTP clients (with the
pipeline wiring, P3) and the
test fakes both satisfy them. Result types are deliberately minimal: they carry
what downstream stages consume, nothing provider-specific.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

# The start of the error a run fails with when the service's per-segment word
# counts (#832) are malformed (the ASR client) or inconsistent (the transcribe
# stage). api.presentation matches on it to show a plain label.
WORD_COUNT_MISMATCH_MESSAGE = (
    "The transcription service sent word timings that do not line up with its "
    "segments"
)

@dataclass(frozen=True)
class TranscriptionSegment:
    start_seconds: float
    end_seconds: float
    text: str
    # Provider-flagged suspect content (e.g. hallucination soft-tags); gates consume this.
    suspect: bool = False
    # ASR confidence = exp(avg_logprob) clamped to [0, 1] (a transformed
    # likelihood, NOT a calibrated probability — see docs/quality-gates.md).
    # None when the provider reported none; the #53 review console flags
    # low-confidence segments and never fabricates a value for a NULL.
    confidence: float | None = None
    # How many consecutive entries of the result's flat ``words`` this segment
    # produced (#832), so the transcribe stage can split the list exactly.
    # None when the service predates the field.
    word_count: int | None = None


@dataclass(frozen=True)
class TranscriptionWord:
    """One word with its timing, as the whisper service already emits them
    (``word_timestamps=True``). Voxint historically dropped these; #59 threads
    them through so the review console can split a segment at a word boundary.
    A flat, run-level sequence — the transcribe stage buckets them into segments.
    ``confidence`` mirrors the segment convention: a transformed likelihood in
    [0, 1], not a calibrated probability."""

    start_seconds: float
    end_seconds: float
    word: str
    confidence: float | None = None


@dataclass(frozen=True)
class TranscriptionBatching:
    """How the whisper service ran its batched decode (#838). Provenance only.

    ``batch_size_used`` differs from ``batch_size_requested`` only when the
    first attempt ran out of GPU memory and the service redid the whole decode
    once at half the batch (``attempts == 2``); the first attempt's error text
    and wall time are then set. A retried transcript equals a fresh decode at
    ``batch_size_used``.
    """

    batch_size_requested: int
    batch_size_used: int
    attempts: int = 1
    first_attempt_error: str | None = None
    first_attempt_wall_seconds: float | None = None

    def as_metrics(self) -> dict[str, object]:
        """The JSON shape stored on the transcribe attempt's stage metrics."""
        payload: dict[str, object] = {
            "v": 1,
            "batch_size_requested": self.batch_size_requested,
            "batch_size_used": self.batch_size_used,
            "attempts": self.attempts,
        }
        if self.attempts > 1:
            payload["first_attempt_error"] = self.first_attempt_error
            payload["first_attempt_wall_seconds"] = self.first_attempt_wall_seconds
        return payload


# The reasons the whisper service's "possible missed speech" check can give
# for a window (#837). ``low_word_rate`` is the only one the console shows;
# ``long_edge_gap`` is stored for scoring on a larger corpus.
MISSED_SPEECH_REASONS = frozenset({"low_word_rate", "long_edge_gap"})
MISSED_SPEECH_GAP_EDGES = frozenset({"lead", "tail"})


@dataclass(frozen=True)
class MissedSpeechWindow:
    """One packed VAD window as the service's missed-speech check saw it (#837).

    Times are on the original timeline; ``word_count`` is the raw decoder word
    count for the window and ``speech_seconds`` the VAD speech it held.
    """

    window_index: int
    start_seconds: float
    end_seconds: float
    speech_seconds: float
    word_count: int
    words_per_speech_second: float
    lead_gap_seconds: float
    tail_gap_seconds: float
    reasons: tuple[str, ...] = ()
    gap_edges: tuple[str, ...] = ()


@dataclass(frozen=True)
class MissedSpeechCheck:
    """The service's "possible missed speech" check over a prompted decode (#837).

    Advisory only: it never changes the transcript. ``windows`` lists every
    packed window in decode order, flagged or not.
    """

    detector_version: int
    vad_plan_version: str
    thresholds: tuple[tuple[str, float], ...]
    windows: tuple[MissedSpeechWindow, ...]

    def as_metrics(self) -> dict[str, object]:
        """The JSON shape stored on the transcribe attempt's stage metrics."""
        return {
            "v": 1,
            "status": "checked",
            "detector_version": self.detector_version,
            "vad_plan_version": self.vad_plan_version,
            "thresholds": dict(self.thresholds),
            "windows": [
                {
                    "window_index": w.window_index,
                    "start_seconds": w.start_seconds,
                    "end_seconds": w.end_seconds,
                    "speech_seconds": w.speech_seconds,
                    "word_count": w.word_count,
                    "words_per_speech_second": w.words_per_speech_second,
                    "lead_gap_seconds": w.lead_gap_seconds,
                    "tail_gap_seconds": w.tail_gap_seconds,
                    "reasons": list(w.reasons),
                    "gap_edges": list(w.gap_edges),
                }
                for w in self.windows
            ],
        }


@dataclass(frozen=True)
class TranscriptionResult:
    segments: tuple[TranscriptionSegment, ...]
    language: str | None = None
    # Whisper's language-detection score for ``language`` (#124): present only
    # when the service actually ran detection (the client requests auto-detect);
    # None when the service forced a language, predates the field, or
    # substituted a fallback. A detection score, NOT calibrated confidence and
    # NOT a code-switch signal.
    language_probability: float | None = None
    # Flat, provider-ordered word timings for the whole transcript (empty when
    # the provider reports none — older services, fakes). Downstream splits them
    # into segments by each segment's ``word_count`` (#832), or by time when the
    # service predates that field; never inferred when absent. Order is
    # preserved as received, not re-sorted.
    words: tuple[TranscriptionWord, ...] = ()
    # The exact vocabulary prompt the provider passed to its engine (#743):
    # the whisper service selects whole terms that fit the engine's prompt
    # token window, so this can hold fewer terms than were sent. None when no
    # prompt was used (no terms, or an older service that predates the field).
    initial_prompt_used: str | None = None
    # Token count of ``initial_prompt_used`` as the service measured it.
    prompt_tokens: int | None = None
    # Batch sizes and any out-of-memory retry of the batched decode (#838).
    # None when the service predates the field or the decode did not batch.
    batching: TranscriptionBatching | None = None
    # The "possible missed speech" check (#837): set only when the service ran
    # it (a prompted batched decode) and sent a well-formed result. None when
    # the service did not run it, predates it, or sent something malformed;
    # ``missed_speech_error`` tells the last case apart.
    missed_speech: MissedSpeechCheck | None = None
    # Why a present ``missed_speech`` field could not be read, or None. A
    # malformed advisory field never fails the transcription (#837).
    missed_speech_error: str | None = None


@dataclass(frozen=True)
class DiarizationTurn:
    start_seconds: float
    end_seconds: float
    label: str  # local label within one file, e.g. "SPEAKER_00"
    # Summed intersection with other speakers' turns; quality gates threshold on it.
    overlap: bool = False
    overlap_seconds: float = 0.0


@dataclass(frozen=True)
class DiarizationResult:
    turns: tuple[DiarizationTurn, ...]
    # The speaker count the service actually landed on (len of its distinct
    # labels). Surfaced for observability — e.g. logging that an operator asked
    # for 2 and pyannote returned 2. None when the response omitted it.
    num_speakers: int | None = None


@dataclass(frozen=True)
class EmbeddingEntry:
    """Per-window embedding outcome. Exactly one of embedding / skip_reason is set:
    a skipped window (too short, too noisy) carries the reason instead of a
    low-quality vector, so downstream quality policy stays auditable."""

    embedding: tuple[float, ...] | None
    snr_db: float | None = None
    skip_reason: str | None = None  # "too_short" | "low_snr" when embedding is None


@dataclass(frozen=True)
class EmbeddingResult:
    embedding_space: str
    # Exactly one entry per requested (start, end) window, same order.
    entries: tuple[EmbeddingEntry, ...] = field(default_factory=tuple)


class ASRClient(Protocol):
    def transcribe(
        self,
        audio_path: Path,
        *,
        prompt_terms: tuple[str, ...] = (),
        reserved_terms: tuple[str, ...] = (),
    ) -> TranscriptionResult:
        """Transcribe ``audio_path`` biased toward the vocabulary terms.

        ``prompt_terms`` are in priority order; ``reserved_terms`` get prompt
        budget first. The provider renders and bounds the prompt and reports
        the one it used in ``TranscriptionResult.initial_prompt_used``.
        """
        ...


class DiarizerClient(Protocol):
    def diarize(
        self,
        audio_path: Path,
        *,
        max_speakers: int | None = None,
        num_speakers: int | None = None,
    ) -> DiarizationResult:
        """Diarize ``audio_path``.

        ``max_speakers`` is an upper bound (the service may return fewer);
        ``num_speakers`` forces an exact count. When both are given, the exact
        count wins. Both None ⇒ the service applies its own default ceiling.
        """
        ...


class EmbedderClient(Protocol):
    def embed(
        self, audio_path: Path, windows: tuple[tuple[float, float], ...]
    ) -> EmbeddingResult: ...


@dataclass(frozen=True)
class EnhancementRequestSegment:
    """One transcript segment sent for enhancement, identified by its index."""

    segment_index: int
    text: str
    diarization_label: str | None = None


@dataclass(frozen=True)
class SpeakerNameHint:
    """A name the LLM heard attached to a diarization label — evidence for a
    human, never an identity claim (``llm_hint`` proposals are never grounded)."""

    diarization_label: str
    name: str
    kind: str  # "self" (speaker states own name) | "other" (someone names them)


@dataclass(frozen=True)
class EnhancementBatchResult:
    """ID-keyed batch outcome: ``enhanced`` holds exactly one entry per
    requested ``segment_index`` — adapters must reject misaligned responses
    outright rather than return a partially trusted batch."""

    enhanced: dict[int, str]
    name_hints: tuple[SpeakerNameHint, ...] = ()


class LLMClient(Protocol):
    def enhance_segments(
        self,
        segments: tuple[EnhancementRequestSegment, ...],
        context: str,
        *,
        name_attribution_context: str = "",
        want_name_hints: bool = True,
    ) -> EnhancementBatchResult: ...
