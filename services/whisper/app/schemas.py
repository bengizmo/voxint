"""Whisper service contract schemas — torch-free by design.

Repo-level contract tests import this module without GPU dependencies; keep it
pydantic-only. See docs/gpu-contracts.md for the authoritative contract.
"""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

# Torch-free by design: import ONLY the pydantic models, never the sampler
# (app.resource_probe pulls in the lazy torch/NVML machinery). The contract
# tests import this module without a GPU stack present.
from app.resource_models import Resources

SERVICE_NAME = "whisper"
CONTRACT_VERSION = "v1"


class TranscribeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str = Field(..., description="Audio path relative to MEDIA_ROOT")
    language: str | None = Field(
        default="en", description="Target language code; null → auto-detect"
    )
    initial_prompt: str | None = Field(
        default=None, max_length=2000, description="Optional vocabulary/context prompt"
    )
    # Additive v1 fields (#743): the vocabulary as terms, so the service can
    # select whole terms that fit the loaded engine's prompt token window as
    # well as the 2000-char cap (app.prompt). Reserved terms get budget first
    # and render last. Mutually exclusive with ``initial_prompt``; a service
    # that predates these fields rejects them (extra="forbid"), so version
    # skew fails loudly instead of dropping the vocabulary.
    prompt_terms: list[str] | None = Field(
        default=None, description="Vocabulary terms in priority order"
    )
    reserved_terms: list[str] | None = Field(
        default=None, description="Terms that get prompt budget first"
    )
    vad_filter: bool = Field(
        default=True,
        description="Silero VAD via BatchedInferencePipeline; disable for audio VAD misreads",
    )

    @model_validator(mode="after")
    def _one_prompt_form(self) -> "TranscribeRequest":
        if self.initial_prompt is not None and (
            self.prompt_terms is not None or self.reserved_terms is not None
        ):
            raise ValueError(
                "initial_prompt is mutually exclusive with prompt_terms/reserved_terms"
            )
        return self


class Word(BaseModel):
    start_seconds: float
    end_seconds: float
    word: str
    confidence: float


class Segment(BaseModel):
    start_seconds: float
    end_seconds: float
    text: str
    confidence: float | None = None
    # Hallucination soft-tag: text is preserved verbatim; downstream gates
    # decide how to weight flagged spans.
    suspect: bool = False
    suspect_score: float | None = None
    suspect_span: str | None = None
    # Additive v1 field (#832): how many consecutive entries of the response's
    # flat ``words`` list this segment produced, in order. The counts of all
    # segments add up to ``len(words)``, so the list splits back into segments
    # exactly. An upgraded service always sends it, 0 for a segment without
    # word timings; absent on older services. It describes which segment a
    # word came from, not whether the word's time falls inside the segment.
    word_count: int | None = Field(default=None, ge=0)


class OomRetry(BaseModel):
    """The discarded first attempt of a decode retried after CUDA OOM (#838)."""

    # The CTranslate2 exception text of the first attempt.
    first_attempt_error: str
    # Wall time spent in the first attempt before it failed.
    first_attempt_wall_seconds: float = Field(ge=0.0, allow_inf_nan=False)


class Batching(BaseModel):
    """How the batched decode ran (#838). Provenance only, never numerics input.

    ``batch_size_requested`` is the service's configured ``BATCH_SIZE``;
    ``batch_size_used`` is the batch of the attempt that produced this
    transcript. They differ only when the first attempt ran out of GPU memory
    and the whole decode was redone once at half the batch (``attempts == 2``,
    ``oom_retry`` set). A retried transcript equals a fresh decode at
    ``batch_size_used``.
    """

    batch_size_requested: int = Field(ge=1)
    batch_size_used: int = Field(ge=1)
    attempts: int = Field(ge=1, le=2)
    oom_retry: OomRetry | None = None


class MissedSpeechWindow(BaseModel):
    """One packed VAD window as the "possible missed speech" check saw it (#837).

    Times are on the original timeline. ``speech_seconds`` sums the VAD speech
    chunks packed into the window (faster-whisper's 400 ms speech padding
    included, the decoder's padding to 30 s not). ``word_count`` counts the
    words the window's decode produced. ``reasons`` lists the rules that fired,
    empty for a window that looks fine; ``gap_edges`` names the edge(s) behind
    ``long_edge_gap``.
    """

    window_index: int = Field(ge=0)
    start_seconds: float = Field(ge=0.0, allow_inf_nan=False)
    end_seconds: float = Field(ge=0.0, allow_inf_nan=False)
    speech_seconds: float = Field(gt=0.0, allow_inf_nan=False)
    word_count: int = Field(ge=0)
    words_per_speech_second: float = Field(ge=0.0, allow_inf_nan=False)
    lead_gap_seconds: float = Field(allow_inf_nan=False)
    tail_gap_seconds: float = Field(allow_inf_nan=False)
    reasons: list[Literal["low_word_rate", "long_edge_gap"]]
    gap_edges: list[Literal["lead", "tail"]]


class MissedSpeechThresholds(BaseModel):
    min_words_per_speech_second: float
    min_speech_seconds: float
    long_edge_gap_seconds: float


class MissedSpeech(BaseModel):
    """The "possible missed speech" check over a prompted batched decode (#837).

    Advisory: it reads the decode and changes nothing in it. ``windows`` lists
    every packed window in decode order, flagged or not.
    """

    detector_version: int = Field(ge=1)
    vad_plan_version: str
    thresholds: MissedSpeechThresholds
    windows: list[MissedSpeechWindow]


class TranscribeResponse(BaseModel):
    language: str
    # Additive v1 field (#124): faster-whisper's language-detection score for
    # the emitted ``language``. Present ONLY when detection actually ran (the
    # request sent ``language: null`` on a multilingual model); ``null`` when
    # the language was forced, the model is English-only, or the service
    # substituted a fallback language. NOT a calibrated confidence.
    language_probability: float | None = Field(
        default=None, ge=0.0, le=1.0, allow_inf_nan=False
    )
    duration_seconds: float
    transcript: str
    confidence: float
    segments: list[Segment]
    words: list[Word]
    suspect_segment_count: int = 0
    # Additive v1 fields (#743): the exact prompt string passed to the engine
    # (null when none was) and its token count, the larger of the batched and
    # sequential path encodings. Always emitted by an upgraded service.
    initial_prompt_used: str | None = None
    prompt_tokens: int | None = Field(default=None, ge=0)
    # Additive v1 field (#838): batch sizes and the out-of-memory retry for the
    # batched (``vad_filter: true``) decode. ``null`` on the non-VAD sequential
    # path, which does not batch; absent on older services.
    batching: Batching | None = None
    # Additive v1 field (#837): the "possible missed speech" check. Present
    # ONLY when the request had a non-empty ``initial_prompt`` and
    # ``vad_filter: true``; otherwise the key is left out entirely (never
    # ``null``), so an unprompted response is byte-identical to one from a
    # service without the check. ``response_body`` does the leaving out.
    missed_speech: MissedSpeech | None = None


def response_body(response: TranscribeResponse) -> dict[str, Any]:
    """The JSON body for ``/v1/transcribe``: the model's dump, with
    ``missed_speech`` left out when the check did not run (#837).

    Done here rather than with a model serializer, which would blank the
    response schema in the service's OpenAPI document.
    """
    body = response.model_dump(mode="json")
    if response.missed_speech is None:
        del body["missed_speech"]
    return body


class HealthResponse(BaseModel):
    status: str
    service: str = SERVICE_NAME
    version: str
    contract_version: str = CONTRACT_VERSION
    model: str | None
    device: str
    # Additive v1 fields: inference engine vs the compute runtime it runs on
    # (docs/gpu-contracts.md "Health"). Versions are null until model load.
    engine: str
    engine_version: str | None = None
    runtime: str | None = None
    runtime_version: str | None = None
    model_loaded: bool
    # Additive v1 fields (#33 Slice 2b): the effective decode identity so two
    # deployments are distinguishable and a numerics change is visible on
    # /healthz. Computed once at load and cached (never hashes weights).
    # ``decode_config_hash`` digests the effective decode config (engine, the
    # canonical compute device, model, compute_type, batch_size, engine/runtime
    # versions, vad params + plan version) — NOT the kwargs
    # BatchedInferencePipeline silently ignores.
    # Null until the model is loaded.
    vad_plan_version: str | None = None
    vad_params: dict[str, Any] | None = None
    decode_config_hash: str | None = None
    model_revision: str | None = None
    # Additive v1 field (#837): the "possible missed speech" check's version
    # and thresholds. Not part of ``decode_config_hash``: the check reads the
    # decode and never changes it. Null until the model is loaded.
    missed_speech_detector: dict[str, Any] | None = None
    # Additive v1 field (hardware-aware processing, W1): optional nested
    # hardware telemetry. Absent on older services; an upgraded service always
    # emits it (GPU tri-state + always-present admission). Consumers tolerate
    # absence exactly as they do the engine/runtime fields.
    resources: Resources | None = None
