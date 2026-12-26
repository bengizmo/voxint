"""CUDA out-of-memory retry for the batched whisper decode (#838). Torch-free.

A batched decode holds ``BATCH_SIZE`` windows on the GPU at once, each carrying
the full vocabulary prompt, so a long recording plus a long prompt can run a
small or shared card out of memory. Lowering the batch size for every long
prompt is not an option: batch size alone changes transcripts (the numerics
doctrine), so a decode that succeeds today must keep its batch.

The policy here only touches decodes that fail today:

* One retry of the WHOLE decode at ``max(1, batch_size // 2)``, and only when
  ``batch_size > 1``. All output of the failed attempt is discarded, so the
  transcript is exactly what a fresh decode started at the smaller batch would
  give, never a mix of two batch sizes.
* Only a ``RuntimeError`` carrying CTranslate2's pinned CUDA out-of-memory
  message is retried (:func:`is_cuda_oom`). Every other error propagates
  unchanged.
* The retry runs after the ``except`` block has exited, so the exception and
  its traceback (which pin the failed attempt's frames and their device
  buffers) are released before the second attempt allocates.
* Before the retry the backend clears what the failed attempt left behind
  (``reset``), including the CUDA error the out-of-memory leaves pending on
  CTranslate2's worker thread (:func:`drain_pending_cuda_error`). Without that,
  the retry fails at once with ``parallel_for failed: cudaErrorInvalidDevice:
  invalid device ordinal`` (measured on #838).
* A second out-of-memory (or a first one at batch size 1) raises
  :class:`GpuOutOfMemoryError` with plain operator-facing text.
* Only the CUDA build is covered. The backends pass ``enabled=False`` on any
  other runtime (ROCm reports ``device == "rocm"``), where an out-of-memory
  propagates exactly as before, pending evidence for that lane.

The caller holds the model lock across both attempts, so no other request can
use the model in between.
"""

from __future__ import annotations

import gc
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, TypeVar

T = TypeVar("T")

logger = logging.getLogger(__name__)

# CTranslate2 raises ``RuntimeError("CUDA failed with error out of memory")``
# when a device allocation fails (ctranslate2 4.x, cuda_utils.h
# ``CUDA_CHECK``). Matched case-insensitively as a substring of the exception
# text, never a looser "out of memory": a different error must never be retried.
CT2_CUDA_OOM_PHRASE = "cuda failed with error out of memory"

# The pending error a CTranslate2 out-of-memory leaves on its worker thread, as
# the next kernel launch reports it (measured on #838):
# ``parallel_for failed: cudaErrorInvalidDevice: invalid device ordinal``.
# Both parts must match, so no other CUDA fault is ever taken for it.
PENDING_ERROR_SITE = "parallel_for failed"
PENDING_ERROR_CODES = ("cudaerrorinvaliddevice", "invalid device ordinal")

GPU_OOM_SENTENCE = "The GPU ran out of memory."
PROMPT_OOM_SENTENCE = (
    "A long vocabulary can increase memory use; a shorter one may help. "
    "Other programs using the same GPU can also cause this."
)
GENERIC_OOM_SENTENCE = (
    "Other programs using the same GPU can cause this, and a smaller "
    "BATCH_SIZE may help."
)


# Whisper's encoder input length: one 30 s window of mel frames.
WHISPER_N_FRAMES = 3000


def drain_pending_cuda_error(encode: Callable[[Any], Any], n_mels: int) -> str | None:
    """Consume the CUDA error a CTranslate2 out-of-memory leaves pending.

    When a device allocation fails, CTranslate2 raises the out-of-memory error
    but leaves a second CUDA error pending on its worker thread (it reads as
    ``cudaErrorInvalidDevice``). CUDA reports a pending error to the next
    kernel launch that checks for one and then clears it, so without this the
    next decode on that thread fails at its first encoder kernel. Its runtime
    is linked statically, so ``cudaGetLastError`` cannot be called directly;
    a one-window encode of silence is the cheapest call that reaches the check.

    Returns the drained error text, or None when nothing was pending. Only
    the measured pending-error signature (:func:`is_pending_cuda_error`) is
    swallowed: an out-of-memory from the drain's own encode, or any other
    error, propagates. The encoder is stateless, so this cannot change a later
    decode.
    """
    import numpy as np

    try:
        encode(np.zeros((1, n_mels, WHISPER_N_FRAMES), dtype=np.float32))
    except RuntimeError as exc:
        if is_pending_cuda_error(exc):
            return str(exc)
        raise
    return None


def is_pending_cuda_error(exc: BaseException) -> bool:
    """True only for the error a CTranslate2 out-of-memory leaves pending."""
    if not isinstance(exc, RuntimeError):
        return False
    text = str(exc).lower()
    return PENDING_ERROR_SITE in text and any(code in text for code in PENDING_ERROR_CODES)


def is_cuda_oom(exc: BaseException) -> bool:
    """True only for CTranslate2's CUDA out-of-memory ``RuntimeError``."""
    return isinstance(exc, RuntimeError) and CT2_CUDA_OOM_PHRASE in str(exc).lower()


def retry_batch_size(batch_size: int) -> int | None:
    """The batch size of the single retry, or None when there is no retry."""
    if batch_size <= 1:
        return None
    return max(1, batch_size // 2)


@dataclass(frozen=True)
class DecodeBatching:
    """How a batched decode actually ran, reported on the response.

    ``batch_size_requested`` is the service's configured ``BATCH_SIZE``;
    ``batch_size_used`` the batch of the attempt that produced the transcript.
    ``first_attempt_error`` and ``first_attempt_wall_seconds`` describe the
    out-of-memory attempt that was discarded, and are set only when
    ``attempts == 2``.
    """

    batch_size_requested: int
    batch_size_used: int
    attempts: int = 1
    first_attempt_error: str | None = None
    first_attempt_wall_seconds: float | None = None


class GpuOutOfMemoryError(RuntimeError):
    """The batched decode ran out of GPU memory and the retry did not help.

    ``str(exc)`` is the operator-facing message (the whisper service returns
    it as the ``inference_failed`` message).
    """

    def __init__(self, message: str, *, batch_sizes: tuple[int, ...]) -> None:
        super().__init__(message)
        self.batch_sizes = batch_sizes


def out_of_memory_message(
    *, prompted: bool, batch_sizes: tuple[int, ...], detail: str
) -> str:
    """Plain text for a decode that ran out of memory on every attempt.

    Hedged on purpose: a long vocabulary raises memory use, but sampled peaks
    show other programs on the card can tip it over too, so neither is named as
    the certain cause.
    """
    advice = PROMPT_OOM_SENTENCE if prompted else GENERIC_OOM_SENTENCE
    tried = " and ".join(str(size) for size in batch_sizes)
    noun = "batch sizes" if len(batch_sizes) > 1 else "batch size"
    return f"{GPU_OOM_SENTENCE} {advice} (tried {noun} {tried}: {detail})"


def _out_of_memory(
    *, prompted: bool, batch_sizes: tuple[int, ...], detail: str
) -> GpuOutOfMemoryError:
    return GpuOutOfMemoryError(
        out_of_memory_message(prompted=prompted, batch_sizes=batch_sizes, detail=detail),
        batch_sizes=batch_sizes,
    )


def _recover_after_failure(reset: Callable[[], None] | None) -> None:
    """Run ``reset`` after the final out-of-memory, never masking it.

    The decode has already failed; this only keeps the next request clean. A
    reset that fails is logged, and the caller still raises the out-of-memory.
    """
    if reset is None:
        return
    try:
        reset()
    except Exception:
        logger.exception("Recovery after a GPU out-of-memory failed")


def decode_with_oom_retry(
    attempt: Callable[[int], T],
    batch_size: int,
    *,
    prompted: bool,
    enabled: bool = True,
    reset: Callable[[], None] | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> tuple[T, DecodeBatching]:
    """Run ``attempt(batch_size)``; on a CUDA OOM retry once at half the batch.

    ``attempt`` must be a complete, self-contained decode at the given batch
    size: its partial output is thrown away on failure. ``reset`` runs before
    the retry to restore any per-decode state the failed attempt left behind
    (the pipeline's word-timestamp anchor and the pending CUDA error), so the
    retry starts exactly like a fresh decode; it runs again after a final
    out-of-memory so the next request starts clean. The first attempt is
    called with the configured batch and nothing else, so a decode that
    succeeds first time is untouched.

    ``enabled=False`` (any runtime other than the measured CUDA build) runs the
    single attempt and lets every error, out-of-memory included, propagate
    exactly as before.
    """
    if not enabled:
        return attempt(batch_size), DecodeBatching(batch_size, batch_size)
    start = clock()
    first_error: str | None = None
    try:
        return attempt(batch_size), DecodeBatching(batch_size, batch_size)
    except RuntimeError as exc:
        if not is_cuda_oom(exc):
            raise
        first_error = str(exc)
    # Outside the handler: the exception, its traceback and the failed
    # attempt's frames are released here, not held through the retry.
    first_wall = round(clock() - start, 3)
    retry = retry_batch_size(batch_size)
    if retry is None:
        gc.collect()
        _recover_after_failure(reset)
        raise _out_of_memory(
            prompted=prompted, batch_sizes=(batch_size,), detail=first_error
        )
    # Collect any reference cycle that still pins the failed attempt's device
    # buffers. Memory hygiene only; it does not touch the decode.
    gc.collect()
    if reset is not None:
        try:
            reset()
        except RuntimeError as exc:
            # The drain's own encode ran out of memory: the card is still
            # full, so report the out-of-memory rather than retry into it.
            # Any other recovery error is a real fault and propagates.
            if not is_cuda_oom(exc):
                raise
            raise _out_of_memory(
                prompted=prompted, batch_sizes=(batch_size,), detail=first_error
            ) from exc
    retry_error: str | None = None
    try:
        result = attempt(retry)
    except RuntimeError as exc:
        # Classify first: anything but an out-of-memory propagates unchanged,
        # with no reset or drain.
        if not is_cuda_oom(exc):
            raise
        retry_error = str(exc)
    if retry_error is not None:
        # Outside the handler again, so the second attempt's buffers are
        # released before the drain allocates; collect cycles that still pin
        # them, as before the retry.
        gc.collect()
        _recover_after_failure(reset)
        raise _out_of_memory(
            prompted=prompted, batch_sizes=(batch_size, retry), detail=retry_error
        )
    return result, DecodeBatching(
        batch_size_requested=batch_size,
        batch_size_used=retry,
        attempts=2,
        first_attempt_error=first_error,
        first_attempt_wall_seconds=first_wall,
    )
