"""Whisper GPU service — /v1/transcribe + /healthz. See docs/gpu-contracts.md."""

import logging
import os
import threading
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse

from app.backends import create_transcriber
from app.errors import (
    file_not_found,
    inference_failed,
    invalid_media,
    model_unavailable,
    path_violation,
    saturated,
)
from app.oom import DecodeBatching, GpuOutOfMemoryError
from app.paths import PathNotFound, PathViolation, resolve_media_path
from app.resource_probe import ResourceSampler, build_admission, build_resources
from app.schemas import (
    CONTRACT_VERSION,
    SERVICE_NAME,
    Batching,
    HealthResponse,
    MissedSpeech,
    OomRetry,
    Segment,
    TranscribeRequest,
    TranscribeResponse,
    Word,
    response_body,
)
from app.transcription import DecodeError
from app.whisper_startup import apply_whisper_startup, should_advise_cpu_model

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

SERVICE_VERSION = "1.0.0"

MEDIA_ROOT = Path(os.getenv("MEDIA_ROOT", "/data/media"))
MAX_PENDING_REQUESTS = int(os.getenv("MAX_PENDING_REQUESTS", "8"))

# Fail-closed model selection: the default (large-v2) keeps the baked, offline
# path untouched; an alternate model must be explicitly gated
# (WHISPER_ALLOW_DOWNLOAD=1 + a full-SHA WHISPER_REVISION) or the service refuses
# to start. Applied before create_transcriber so the download-root and offline
# overrides are in os.environ before the model libraries load.
_startup = apply_whisper_startup()

_device = os.getenv("DEVICE", "cuda")
if should_advise_cpu_model(_device, _startup.model_name):
    logger.info(
        "Transcription model %s is running on CPU. A smaller model is "
        "faster at the cost of unmeasured accuracy; see "
        "docs/how-to/changing-pipeline-models.md",
        _startup.model_name,
    )

# Fail-closed engine selection via WHISPER_ENGINE (default ct2-legacy); an
# unknown engine raises here at import rather than degrading silently.
transcriber = create_transcriber(
    model_name=_startup.model_name,
    device=_device,
    compute_type=os.getenv("COMPUTE_TYPE", "int8"),
    batch_size=int(os.getenv("BATCH_SIZE", "16")),
)

# Bounded admission: single-flight inference means requests queue; past this
# depth we refuse with a retryable 503 rather than outliving caller leases.
# ``_rejected`` counts those refusals so /healthz can source contention
# honestly instead of the app inferring it from opaque 503s.
_pending = 0
_rejected = 0
_pending_lock = threading.Lock()

# Background hardware sampler; /healthz serves its cache (never probes NVML per
# request). Constructed at import (import-time torch/NVML-free), started/stopped
# in the lifespan.
sampler = ResourceSampler()


def _admit() -> bool:
    global _pending, _rejected
    with _pending_lock:
        if _pending >= MAX_PENDING_REQUESTS:
            _rejected += 1
            return False
        _pending += 1
        return True


def _release() -> None:
    global _pending
    with _pending_lock:
        _pending -= 1


def _admission_snapshot() -> tuple[int, int]:
    with _pending_lock:
        return _pending, _rejected


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    logger.info("Loading Whisper model at startup")
    await run_in_threadpool(transcriber.load_model)
    sampler.start()
    try:
        yield
    finally:
        sampler.stop()


app = FastAPI(
    title="Voxint whisper service",
    description="faster-whisper ASR with hallucination soft-tagging",
    version=SERVICE_VERSION,
    lifespan=lifespan,
)


@app.get("/healthz", response_model=HealthResponse)
async def healthz() -> HealthResponse | JSONResponse:
    loaded = transcriber.is_initialized
    # Decode identity is null until load (versions unresolved); computed once
    # and cached by the facade, so healthz never recomputes it per request.
    identity = transcriber.decode_identity() if loaded else {}
    # Telemetry is most useful when a service is degraded, so the resources
    # block is built on both paths from the cached snapshot (never a live probe).
    _pending_now, _rejected_now = _admission_snapshot()
    admission = build_admission(_pending_now, MAX_PENDING_REQUESTS, _rejected_now)
    body = HealthResponse(
        status="ok" if loaded else "degraded",
        service=SERVICE_NAME,
        version=SERVICE_VERSION,
        contract_version=CONTRACT_VERSION,
        model=transcriber.model_name if loaded else None,
        device=transcriber.device,
        engine=transcriber.engine,
        engine_version=transcriber.engine_version,
        runtime=transcriber.runtime,
        runtime_version=transcriber.runtime_version,
        model_loaded=loaded,
        vad_plan_version=identity.get("vad_plan_version"),
        vad_params=identity.get("vad_params"),
        decode_config_hash=identity.get("decode_config_hash"),
        model_revision=identity.get("model_revision"),
        missed_speech_detector=identity.get("missed_speech_detector"),
        resources=build_resources(sampler, admission),
    )
    if not loaded:
        return JSONResponse(status_code=503, content=body.model_dump())
    return body


@app.post("/v1/transcribe", response_model=TranscribeResponse)
async def transcribe(request: TranscribeRequest) -> JSONResponse:
    if not transcriber.is_initialized:
        raise model_unavailable()
    try:
        audio_path = resolve_media_path(MEDIA_ROOT, request.path)
    except PathNotFound as exc:
        raise file_not_found(str(exc)) from exc
    except PathViolation as exc:
        raise path_violation(str(exc)) from exc

    if not _admit():
        raise saturated()
    start = time.time()
    try:
        result = await run_in_threadpool(
            transcriber.transcribe,
            str(audio_path),
            request.language,
            request.initial_prompt,
            request.vad_filter,
            prompt_terms=request.prompt_terms,
            reserved_terms=request.reserved_terms,
        )
    except DecodeError as exc:
        raise invalid_media(str(exc)) from exc
    except GpuOutOfMemoryError as exc:
        # Same non-retryable inference_failed shape, with operator-facing text
        # in place of the bare CTranslate2 message (#838).
        logger.error(
            "Transcription ran out of GPU memory for %s at batch sizes %s",
            request.path,
            exc.batch_sizes,
        )
        raise inference_failed(str(exc)) from exc
    except Exception as exc:
        logger.exception("Transcription failed for %s", request.path)
        raise inference_failed(f"Transcription failed: {exc}") from exc
    finally:
        _release()
        transcriber.cleanup_memory()

    elapsed = time.time() - start
    rtf = result.duration_seconds / elapsed if elapsed > 0 else 0.0
    if result.batching is not None and result.batching.attempts > 1:
        logger.warning(
            "Transcribed %s after a GPU out-of-memory retry: batch %d -> %d "
            "(first attempt failed after %.1fs)",
            request.path,
            result.batching.batch_size_requested,
            result.batching.batch_size_used,
            result.batching.first_attempt_wall_seconds or 0.0,
        )
    missed_speech = _missed_speech_body(result.missed_speech)
    if missed_speech is not None:
        logger.info(
            "Missed-speech check for %s: %d of %d windows below the word rate",
            request.path,
            sum(1 for w in missed_speech.windows if "low_word_rate" in w.reasons),
            len(missed_speech.windows),
        )
    logger.info(
        "Transcribed %s: media=%.1fs wall=%.2fs (%.1fx real-time), %d segments (%d suspect)",
        request.path,
        result.duration_seconds,
        elapsed,
        rtf,
        len(result.segments),
        result.suspect_segment_count,
    )

    response = TranscribeResponse(
        language=result.language,
        language_probability=result.language_probability,
        duration_seconds=result.duration_seconds,
        transcript=result.transcript,
        confidence=result.confidence,
        segments=[Segment(**s) for s in result.segments],
        words=[Word(**w) for w in result.words],
        suspect_segment_count=result.suspect_segment_count,
        initial_prompt_used=result.initial_prompt_used,
        prompt_tokens=result.prompt_tokens,
        batching=_batching_body(result.batching),
        missed_speech=missed_speech,
    )
    # Rendered by the same JSONResponse class FastAPI uses for response_model,
    # so the bytes match; only an unchecked missed_speech key is left out.
    return JSONResponse(content=response_body(response))


def _missed_speech_body(raw: dict[str, Any] | None) -> MissedSpeech | None:
    """The #837 field for the response, or ``None`` to leave it out.

    The engines already validate inside ``guarded_missed_speech``; this repeats
    the rule at the response, so a result that slipped past an engine costs the
    field and never turns a good decode into a 500.
    """
    if raw is None:
        return None
    try:
        return MissedSpeech.model_validate(raw)
    except Exception:
        logger.error(
            "Dropped an invalid possible-missed-speech result from the response",
            exc_info=True,
        )
        return None


def _batching_body(batching: DecodeBatching | None) -> Batching | None:
    if batching is None:
        return None
    retry = None
    if batching.first_attempt_error is not None:
        retry = OomRetry(
            first_attempt_error=batching.first_attempt_error,
            first_attempt_wall_seconds=batching.first_attempt_wall_seconds or 0.0,
        )
    return Batching(
        batch_size_requested=batching.batch_size_requested,
        batch_size_used=batching.batch_size_used,
        attempts=batching.attempts,
        oom_retry=retry,
    )
