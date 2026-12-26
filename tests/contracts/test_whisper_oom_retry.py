"""Whisper CUDA out-of-memory retry (#838): matcher, policy and both engines.

The numerics doctrine shapes every test here:

* A decode that succeeds first time must be handled exactly as before: same
  batch size, same forward slices, same options, nothing new passed.
* A retried decode must equal a fresh decode started directly at the halved
  batch size, never a mix of the two batch sizes.

Fake pipelines keep the suite torch- and CTranslate2-free. Each fake makes its
output depend on the batch composition and on the pipeline's
``last_speech_timestamp`` anchor, so a mixed-batch transcript or a leaked
anchor would show up as a difference.
"""

from __future__ import annotations

import dataclasses
import sys
import weakref
from collections.abc import Iterator
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest

from tests.contracts.conftest import load_service_module

oom = load_service_module("whisper", "oom")
whisper_ct2 = load_service_module("whisper", "backends.ct2")
whisper_ct2_legacy = load_service_module("whisper", "backends.ct2_legacy")
whisper_backends = load_service_module("whisper", "backends")
whisper_transcription = load_service_module("whisper", "transcription")

CT2_OOM = "CUDA failed with error out of memory"


def _fields(batching: Any) -> dict[str, Any]:
    # Each loaded copy of the service package has its own DecodeBatching
    # class, so engine results are compared by value.
    return dataclasses.asdict(batching)


# --- matcher -------------------------------------------------------------


@pytest.mark.parametrize(
    "exc",
    [
        RuntimeError(CT2_OOM),
        RuntimeError(CT2_OOM.upper()),
        RuntimeError(f"forward: {CT2_OOM} (allocating 1.2 GiB)"),
    ],
)
def test_matcher_accepts_the_pinned_ct2_message(exc: BaseException) -> None:
    assert oom.is_cuda_oom(exc)


@pytest.mark.parametrize(
    "exc",
    [
        # torch's allocator wording: not what CTranslate2 raises.
        RuntimeError("CUDA out of memory. Tried to allocate 20.00 MiB"),
        RuntimeError("out of memory"),
        RuntimeError("CUDA failed with error an illegal memory access was encountered"),
        RuntimeError("cuBLAS failed with status CUBLAS_STATUS_ALLOC_FAILED"),
        # Right words, wrong type: only RuntimeError is CT2's raise.
        ValueError(CT2_OOM),
        MemoryError(CT2_OOM),
        OSError(CT2_OOM),
    ],
)
def test_matcher_rejects_everything_else(exc: BaseException) -> None:
    assert not oom.is_cuda_oom(exc)


@pytest.mark.parametrize(
    ("batch", "retry"), [(16, 8), (12, 6), (9, 4), (3, 1), (2, 1), (1, None)]
)
def test_retry_batch_size_halves_once(batch: int, retry: int | None) -> None:
    assert oom.retry_batch_size(batch) == retry


# --- retry policy ----------------------------------------------------------


class _Clock:
    def __init__(self, *ticks: float) -> None:
        self._ticks = list(ticks)

    def __call__(self) -> float:
        return self._ticks.pop(0)


def test_first_attempt_success_runs_once_at_the_configured_batch() -> None:
    calls: list[int] = []

    def attempt(batch: int) -> str:
        calls.append(batch)
        return f"ok@{batch}"

    result, batching = oom.decode_with_oom_retry(attempt, 16, prompted=True)
    assert result == "ok@16"
    assert calls == [16]
    assert batching == oom.DecodeBatching(batch_size_requested=16, batch_size_used=16)
    assert batching.attempts == 1
    assert batching.first_attempt_error is None
    assert batching.first_attempt_wall_seconds is None


def test_oom_retries_whole_decode_once_at_half_batch() -> None:
    calls: list[int] = []
    resets: list[int] = []

    def attempt(batch: int) -> str:
        calls.append(batch)
        if batch > 8:
            raise RuntimeError(CT2_OOM)
        return f"ok@{batch}"

    result, batching = oom.decode_with_oom_retry(
        attempt,
        16,
        prompted=False,
        reset=lambda: resets.append(len(calls)),
        clock=_Clock(100.0, 141.25),
    )
    assert result == "ok@8"
    assert calls == [16, 8]
    # Reset runs once, after the failed attempt and before the retry.
    assert resets == [1]
    assert batching == oom.DecodeBatching(
        batch_size_requested=16,
        batch_size_used=8,
        attempts=2,
        first_attempt_error=CT2_OOM,
        first_attempt_wall_seconds=41.25,
    )


def test_non_oom_errors_are_never_retried() -> None:
    calls: list[int] = []

    def attempt(batch: int) -> str:
        calls.append(batch)
        raise RuntimeError("CUDA failed with error an illegal memory access")

    with pytest.raises(RuntimeError, match="illegal memory access"):
        oom.decode_with_oom_retry(attempt, 16, prompted=True)
    assert calls == [16]


def test_non_runtime_errors_pass_through() -> None:
    def attempt(batch: int) -> str:
        raise ValueError(CT2_OOM)

    with pytest.raises(ValueError):
        oom.decode_with_oom_retry(attempt, 16, prompted=True)


def test_a_different_error_on_the_retry_propagates_unchanged() -> None:
    def attempt(batch: int) -> str:
        if batch == 16:
            raise RuntimeError(CT2_OOM)
        raise KeyError("boom")

    with pytest.raises(KeyError):
        oom.decode_with_oom_retry(attempt, 16, prompted=True)


@pytest.mark.parametrize("prompted", [True, False])
def test_second_oom_raises_the_hedged_operator_message(prompted: bool) -> None:
    calls: list[int] = []
    resets: list[int] = []

    def attempt(batch: int) -> str:
        calls.append(batch)
        raise RuntimeError(CT2_OOM)

    with pytest.raises(oom.GpuOutOfMemoryError) as info:
        oom.decode_with_oom_retry(
            attempt, 16, prompted=prompted, reset=lambda: resets.append(len(calls))
        )
    assert calls == [16, 8]
    # Before the retry, and again so the next request starts clean.
    assert resets == [1, 2]
    message = str(info.value)
    assert info.value.batch_sizes == (16, 8)
    assert message.startswith("The GPU ran out of memory. ")
    if prompted:
        assert (
            "A long vocabulary can increase memory use; a shorter one may help. "
            "Other programs using the same GPU can also cause this." in message
        )
    else:
        assert "vocabulary" not in message
        assert (
            "Other programs using the same GPU can cause this, and a smaller "
            "BATCH_SIZE may help." in message
        )
    assert "tried batch sizes 16 and 8" in message
    assert CT2_OOM in message


def test_batch_one_has_no_retry_but_still_explains() -> None:
    calls: list[int] = []

    def attempt(batch: int) -> str:
        calls.append(batch)
        raise RuntimeError(CT2_OOM)

    with pytest.raises(oom.GpuOutOfMemoryError) as info:
        oom.decode_with_oom_retry(attempt, 1, prompted=True)
    assert calls == [1]
    assert info.value.batch_sizes == (1,)
    assert "tried batch size 1:" in str(info.value)


def test_failed_attempt_is_released_before_the_retry_allocates() -> None:
    """The retry runs outside the except block: the first attempt's frame (and
    the device buffers its locals would pin) is gone when the retry starts."""

    class Buffer:
        pass

    seen_alive: list[bool] = []
    first: list[weakref.ref[Buffer]] = []

    def attempt(batch: int) -> str:
        if batch == 16:
            buffer = Buffer()  # held only by this frame (and its traceback)
            first.append(weakref.ref(buffer))
            raise RuntimeError(CT2_OOM)
        seen_alive.append(first[0]() is not None)
        return "ok"

    oom.decode_with_oom_retry(attempt, 16, prompted=True)
    assert seen_alive == [False]


# --- pending CUDA error drain ----------------------------------------------


def test_drain_runs_one_silent_window_through_the_encoder() -> None:
    seen: list[Any] = []
    assert oom.drain_pending_cuda_error(seen.append, 80) is None
    (features,) = seen
    assert features.shape == (1, 80, 3000)
    assert features.dtype == np.float32
    assert not features.any()


STALE_TEXT = "parallel_for failed: cudaErrorInvalidDevice: invalid device ordinal"


@pytest.mark.parametrize(
    "text",
    [
        STALE_TEXT,
        STALE_TEXT.upper(),
        "parallel_for failed: invalid device ordinal",
        "parallel_for failed: cudaErrorInvalidDevice",
    ],
)
def test_pending_error_matcher_accepts_the_measured_signature(text: str) -> None:
    assert oom.is_pending_cuda_error(RuntimeError(text))


@pytest.mark.parametrize(
    "exc",
    [
        # The right code from another call site, or the site with another code.
        RuntimeError("cudaErrorInvalidDevice: invalid device ordinal"),
        RuntimeError("parallel_for failed: cudaErrorIllegalAddress: an illegal memory access"),
        RuntimeError("parallel_for failed: cudaErrorLaunchFailure: unspecified launch failure"),
        RuntimeError(CT2_OOM),
        ValueError(STALE_TEXT),
    ],
)
def test_pending_error_matcher_rejects_everything_else(exc: BaseException) -> None:
    assert not oom.is_pending_cuda_error(exc)


def test_drain_returns_the_pending_error_text() -> None:
    def encode(features: Any) -> None:
        raise RuntimeError(STALE_TEXT)

    assert oom.drain_pending_cuda_error(encode, 80) == STALE_TEXT


@pytest.mark.parametrize(
    "exc",
    [
        RuntimeError("parallel_for failed: cudaErrorIllegalAddress: an illegal memory access"),
        RuntimeError(CT2_OOM),
        ValueError("bad shape"),
    ],
)
def test_drain_propagates_anything_but_the_pending_error(exc: Exception) -> None:
    def encode(features: Any) -> None:
        raise exc

    with pytest.raises(type(exc), match=str(exc)):
        oom.drain_pending_cuda_error(encode, 80)


def test_disabled_retry_lets_the_oom_propagate_unchanged() -> None:
    """Non-CUDA runtimes (ROCm): one attempt, the raw error, no reset."""
    calls: list[int] = []
    resets: list[int] = []

    def attempt(batch: int) -> str:
        calls.append(batch)
        raise RuntimeError(CT2_OOM)

    with pytest.raises(RuntimeError) as info:
        oom.decode_with_oom_retry(
            attempt, 16, prompted=True, enabled=False, reset=lambda: resets.append(1)
        )
    assert type(info.value) is RuntimeError
    assert str(info.value) == CT2_OOM
    assert calls == [16]
    assert resets == []


def test_disabled_retry_success_reports_one_attempt() -> None:
    result, batching = oom.decode_with_oom_retry(
        lambda batch: batch, 16, prompted=False, enabled=False
    )
    assert result == 16
    assert batching == oom.DecodeBatching(16, 16)


def test_non_oom_error_on_the_retry_skips_recovery() -> None:
    resets: list[int] = []

    def attempt(batch: int) -> str:
        if batch == 16:
            raise RuntimeError(CT2_OOM)
        raise RuntimeError("CUDA failed with error an illegal memory access")

    with pytest.raises(RuntimeError, match="illegal memory access") as info:
        oom.decode_with_oom_retry(attempt, 16, prompted=True, reset=lambda: resets.append(1))
    assert type(info.value) is RuntimeError
    assert resets == [1]  # before the retry only


def test_failing_recovery_after_the_final_oom_does_not_replace_it() -> None:
    resets: list[int] = []

    def attempt(batch: int) -> str:
        raise RuntimeError(CT2_OOM)

    def reset() -> None:
        resets.append(1)
        if len(resets) == 2:
            raise RuntimeError("parallel_for failed: cudaErrorIllegalAddress")

    with pytest.raises(oom.GpuOutOfMemoryError) as info:
        oom.decode_with_oom_retry(attempt, 16, prompted=True, reset=reset)
    assert info.value.batch_sizes == (16, 8)
    assert len(resets) == 2


def test_oom_in_the_drain_before_the_retry_reports_the_oom() -> None:
    """The drain's own encode can run out of memory on a still-full card: the
    operator gets the out-of-memory message, not the drain's raw text."""
    calls: list[int] = []

    def attempt(batch: int) -> str:
        calls.append(batch)
        raise RuntimeError(CT2_OOM)

    def reset() -> None:
        raise RuntimeError(f"{CT2_OOM} (drain)")

    with pytest.raises(oom.GpuOutOfMemoryError) as info:
        oom.decode_with_oom_retry(attempt, 16, prompted=True, reset=reset)
    assert calls == [16]  # no retry into a full card
    assert info.value.batch_sizes == (16,)
    assert str(info.value).startswith("The GPU ran out of memory. A long vocabulary")


def test_other_error_in_the_recovery_before_the_retry_propagates() -> None:
    def attempt(batch: int) -> str:
        raise RuntimeError(CT2_OOM)

    def reset() -> None:
        raise RuntimeError("parallel_for failed: cudaErrorIllegalAddress")

    with pytest.raises(RuntimeError, match="cudaErrorIllegalAddress") as info:
        oom.decode_with_oom_retry(attempt, 16, prompted=True, reset=reset)
    assert type(info.value) is RuntimeError


def test_final_recovery_runs_after_the_retry_is_released() -> None:
    """The drain after a second OOM runs outside the handler, so the second
    attempt's frame no longer pins its buffers."""

    class Buffer:
        pass

    refs: list[weakref.ref[Buffer]] = []
    alive_at_reset: list[bool] = []

    def attempt(batch: int) -> str:
        buffer = Buffer()
        refs.append(weakref.ref(buffer))
        raise RuntimeError(CT2_OOM)

    def reset() -> None:
        alive_at_reset.append(refs[-1]() is not None)

    with pytest.raises(oom.GpuOutOfMemoryError):
        oom.decode_with_oom_retry(attempt, 16, prompted=True, reset=reset)
    assert alive_at_reset == [False, False]


# --- fakes shared by the engine tests --------------------------------------


def _segment_dict(window: int, batch: list[int], anchor: float) -> dict[str, Any]:
    """A forward() segment whose content encodes its batch and the anchor."""
    tag = f"w{window}:b{','.join(map(str, batch))}:a{anchor:.3f}"
    start = float(window)
    return {
        "seek": window,
        "text": f" {tag}",
        "start": start + 0.0004,
        "end": start + 0.9996,
        "words": [
            {"start": start, "end": start + 0.5, "word": f" {tag}", "probability": 0.9}
        ],
        "tokens": [window],
        "avg_logprob": -0.1,
        "no_speech_prob": 0.01,
        "compression_ratio": 1.2,
    }


STALE = STALE_TEXT


class FakeCuda:
    """CTranslate2's worker-thread CUDA error state, as measured on #838.

    An out-of-memory leaves a second error pending; the next kernel launch
    that checks reports it (``STALE``) and clears it."""

    def __init__(self) -> None:
        self.pending: str | None = None
        self.encodes: list[tuple[int, ...]] = []

    def oom(self) -> RuntimeError:
        self.pending = STALE
        return RuntimeError(CT2_OOM)

    def check(self) -> None:
        if self.pending is not None:
            pending, self.pending = self.pending, None
            raise RuntimeError(pending)

    def encode(self, features: Any) -> object:
        self.encodes.append(tuple(features.shape))
        self.check()
        return object()


class FakeBatchedPipeline:
    """Stands in for faster-whisper's BatchedInferencePipeline.forward."""

    def __init__(self, *, oom_above: int | None = None, oom_after: int = 0) -> None:
        self.cuda = FakeCuda()
        self.oom_above = oom_above
        # Successful forward calls before an oversized batch raises, so the
        # failed attempt has partial output to discard.
        self.oom_after = oom_after
        self.last_speech_timestamp = 0.0
        self.calls: list[dict[str, Any]] = []

    def forward(
        self, features: Any, tokenizer: Any, metadata: Any, options: Any
    ) -> list[list[dict[str, Any]]]:
        self.cuda.check()
        windows = [int(row[0, 0]) for row in features]
        self.calls.append(
            {
                "windows": windows,
                "tokenizer": tokenizer,
                "metadata": list(metadata),
                "options": options,
                "anchor": self.last_speech_timestamp,
            }
        )
        if (
            self.oom_above is not None
            and len(windows) > self.oom_above
            and len(self.calls) > self.oom_after
        ):
            raise self.cuda.oom()
        anchor = self.last_speech_timestamp
        results = [[_segment_dict(w, windows, anchor)] for w in windows]
        # Mirror faster-whisper: the anchor moves with the last word decoded.
        self.last_speech_timestamp = float(windows[-1]) + 0.5
        return results


class _Recorded:
    """A faster-whisper value type that just records its kwargs."""

    def __init__(self, **kwargs: Any) -> None:
        self.__dict__.update(kwargs)
        self.kwargs = kwargs

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _Recorded) and self.kwargs == other.kwargs

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.kwargs!r})"


class _Segment(_Recorded):
    pass


class _Word(_Recorded):
    pass


class _Options(_Recorded):
    pass


def _install_faster_whisper(monkeypatch: pytest.MonkeyPatch) -> None:
    fw = ModuleType("faster_whisper")
    fw_audio = ModuleType("faster_whisper.audio")
    fw_audio.pad_or_trim = lambda feature: feature  # type: ignore[attr-defined]
    fw_tokenizer = ModuleType("faster_whisper.tokenizer")
    fw_tokenizer.Tokenizer = lambda *a, **k: SimpleNamespace(args=a, kwargs=k)  # type: ignore[attr-defined]
    fw_transcribe = ModuleType("faster_whisper.transcribe")
    fw_transcribe.Segment = _Segment  # type: ignore[attr-defined]
    fw_transcribe.Word = _Word  # type: ignore[attr-defined]
    fw_transcribe.TranscriptionOptions = _Options  # type: ignore[attr-defined]
    fw_transcribe.get_suppressed_tokens = lambda tokenizer, tokens: [-1]  # type: ignore[attr-defined]
    fw.audio = fw_audio  # type: ignore[attr-defined]
    fw.tokenizer = fw_tokenizer  # type: ignore[attr-defined]
    fw.transcribe = fw_transcribe  # type: ignore[attr-defined]
    for name, module in (
        ("faster_whisper", fw),
        ("faster_whisper.audio", fw_audio),
        ("faster_whisper.tokenizer", fw_tokenizer),
        ("faster_whisper.transcribe", fw_transcribe),
    ):
        monkeypatch.setitem(sys.modules, name, module)


def _windows(count: int) -> list[Any]:
    # Window i's audio is a constant i, so the fake feature extractor (and the
    # fake forward) can tell which window it is looking at.
    return [
        whisper_ct2.SpeechWindow(
            audio=np.full(4, float(i), dtype="float32"), metadata={"offset": float(i)}
        )
        for i in range(count)
    ]


def _ct2_backend(pipeline: FakeBatchedPipeline, batch_size: int) -> Any:
    backend = whisper_ct2.Ct2Backend(device="cuda", batch_size=batch_size)
    backend.model = SimpleNamespace(
        # (n_mels, frames + 1); decode_windows drops the last frame.
        feature_extractor=lambda audio: np.full((2, 4), float(audio[0]), dtype="float32"),
        model=SimpleNamespace(is_multilingual=False, n_mels=2),
        hf_tokenizer=object(),
        encode=pipeline.cuda.encode,
    )
    backend.pipeline = pipeline
    backend.is_initialized = True
    return backend


def _decode(
    monkeypatch: pytest.MonkeyPatch,
    pipeline: FakeBatchedPipeline,
    batch_size: int,
    windows: int = 40,
    prompt: str | None = "Ada Lovelace, Grace Hopper",
) -> Any:
    _install_faster_whisper(monkeypatch)
    backend = _ct2_backend(pipeline, batch_size)
    options = whisper_backends.TranscribeOptions(
        language="en", initial_prompt=prompt, vad_filter=True
    )
    raw = backend.decode_windows(_windows(windows), options)
    # The model lock is free again and the anchor is reset for the next request.
    assert not backend.model_lock.locked()
    assert pipeline.last_speech_timestamp == 0.0
    return raw


# The batched path's pinned TranscriptionOptions (transcribe.py:518-553 of
# faster-whisper 1.2.1). A first-attempt decode passes exactly these: the
# retry adds no option, and none moves with the batch size.
_PINNED_OPTIONS = {
    "beam_size": 5,
    "best_of": 5,
    "patience": 1,
    "length_penalty": 1,
    "repetition_penalty": 1,
    "no_repeat_ngram_size": 0,
    "log_prob_threshold": -1.0,
    "no_speech_threshold": 0.6,
    "compression_ratio_threshold": 2.4,
    "temperatures": [0.0],
    "initial_prompt": "Ada Lovelace, Grace Hopper",
    "prefix": None,
    "suppress_blank": True,
    "suppress_tokens": [-1],
    "prepend_punctuations": "\"'“¿([{-",
    "append_punctuations": "\"'.。,，!！?？:：”)]}、",  # noqa: RUF001
    "max_new_tokens": None,
    "hotwords": None,
    "word_timestamps": True,
    "hallucination_silence_threshold": None,
    "condition_on_previous_text": False,
    "clip_timestamps": [],
    "prompt_reset_on_temperature": 0.5,
    "multilingual": False,
    "without_timestamps": True,
    "max_initial_timestamp": 0.0,
}


# --- ct2 engine (shared windows) -------------------------------------------


class TestCt2Engine:
    def test_first_attempt_success_is_the_unchanged_forward_loop(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        pipeline = FakeBatchedPipeline()
        raw = _decode(monkeypatch, pipeline, 16)

        # Same slices as faster-whisper's own generator: 16, 16, 8.
        assert [c["windows"] for c in pipeline.calls] == [
            list(range(0, 16)),
            list(range(16, 32)),
            list(range(32, 40)),
        ]
        assert [c["metadata"] for c in pipeline.calls] == [
            [{"offset": float(i)} for i in range(lo, hi)]
            for lo, hi in ((0, 16), (16, 32), (32, 40))
        ]
        # One tokenizer and one options object for the whole decode, carrying
        # exactly the pinned options.
        assert len({id(c["tokenizer"]) for c in pipeline.calls}) == 1
        assert len({id(c["options"]) for c in pipeline.calls}) == 1
        assert pipeline.calls[0]["options"].kwargs == _PINNED_OPTIONS
        # Fresh anchor at the start, then threaded batch to batch.
        assert [c["anchor"] for c in pipeline.calls] == [0.0, 15.5, 31.5]

        assert [s.id for s in raw.segments] == list(range(1, 41))
        assert raw.segments[0].start == 0.0 and raw.segments[0].end == 1.0
        assert _fields(raw.batching) == _fields(oom.DecodeBatching(16, 16))

    def test_retry_equals_a_fresh_decode_at_the_halved_batch(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Two good batches of 16 go through before the third call fails, so
        # the failed attempt leaves both partial output and a moved anchor.
        failing = FakeBatchedPipeline(oom_above=8, oom_after=2)
        retried = _decode(monkeypatch, failing, 16, windows=56)
        fresh_pipeline = FakeBatchedPipeline()
        fresh = _decode(monkeypatch, fresh_pipeline, 8, windows=56)

        first_attempt = failing.calls[:3]
        assert [len(c["windows"]) for c in first_attempt] == [16, 16, 16]
        retry_calls = failing.calls[3:]
        assert [c["windows"] for c in retry_calls] == [
            c["windows"] for c in fresh_pipeline.calls
        ]
        assert [c["anchor"] for c in retry_calls] == [
            c["anchor"] for c in fresh_pipeline.calls
        ]
        assert retry_calls[0]["options"].kwargs == fresh_pipeline.calls[0]["options"].kwargs
        # The retry decodes with the same rendered prompt (#743 x #838), and the
        # reported prompt is the one both attempts were given.
        assert {id(c["options"]) for c in failing.calls} == {id(first_attempt[0]["options"])}
        assert retried.initial_prompt_used == "Ada Lovelace, Grace Hopper"
        assert retried.initial_prompt_used == fresh.initial_prompt_used

        assert retried.segments == fresh.segments
        assert retried.language == fresh.language
        assert retried.batching.attempts == 2
        assert retried.batching.batch_size_requested == 16
        assert retried.batching.batch_size_used == 8
        assert retried.batching.first_attempt_error == CT2_OOM
        assert retried.batching.first_attempt_wall_seconds is not None
        assert _fields(fresh.batching) == _fields(oom.DecodeBatching(8, 8))

    def test_retried_decode_word_counts_come_from_the_retry_alone(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # #832: the failed attempt produced 32 segments of words before it
        # raised. Assembly runs once, on the retry's segments, so none of
        # those words or counts can leak into the response.
        failing = FakeBatchedPipeline(oom_above=8, oom_after=2)
        retried = _decode(monkeypatch, failing, 16, windows=56)
        fresh = _decode(monkeypatch, FakeBatchedPipeline(), 8, windows=56)
        assemble = whisper_transcription.assemble_transcription_output
        out = assemble(retried.segments, language="en", duration_seconds=56.0)
        fresh_out = assemble(fresh.segments, language="en", duration_seconds=56.0)
        counts = [s["word_count"] for s in out.segments]
        assert counts == [1] * 56
        assert sum(counts) == len(out.words)
        assert out.segments == fresh_out.segments
        assert out.words == fresh_out.words

    def test_pending_cuda_error_is_drained_before_the_retry(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        failing = FakeBatchedPipeline(oom_above=8)
        _decode(monkeypatch, failing, 16)
        # One drain: after the failed attempt, before the retry's first forward.
        assert failing.cuda.encodes == [(1, 2, 3000)]
        assert failing.cuda.pending is None

    def test_without_the_drain_the_retry_fails_on_the_stale_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The measured failure mode the drain exists for (#838)."""
        _install_faster_whisper(monkeypatch)
        failing = FakeBatchedPipeline(oom_above=8)
        backend = _ct2_backend(failing, 16)
        monkeypatch.setattr(backend, "_recover_after_oom", lambda: None)
        options = whisper_backends.TranscribeOptions(language="en", vad_filter=True)
        with pytest.raises(RuntimeError, match="cudaErrorInvalidDevice"):
            backend.decode_windows(_windows(20), options)

    def test_rocm_runtime_keeps_the_old_behaviour(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _install_faster_whisper(monkeypatch)
        pipeline = FakeBatchedPipeline(oom_above=8)
        backend = _ct2_backend(pipeline, 16)
        backend.device = "rocm"
        options = whisper_backends.TranscribeOptions(language="en", vad_filter=True)
        with pytest.raises(RuntimeError) as info:
            backend.decode_windows(_windows(20), options)
        assert str(info.value) == CT2_OOM
        assert [len(c["windows"]) for c in pipeline.calls] == [16]
        assert pipeline.cuda.encodes == []

    def test_unprompted_decode_gets_the_same_retry(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        failing = FakeBatchedPipeline(oom_above=8)
        retried = _decode(monkeypatch, failing, 16, prompt=None)
        fresh = _decode(monkeypatch, FakeBatchedPipeline(), 8, prompt=None)
        assert retried.segments == fresh.segments
        assert retried.batching.batch_size_used == 8

    def test_double_oom_raises_and_releases_the_lock(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _install_faster_whisper(monkeypatch)
        pipeline = FakeBatchedPipeline(oom_above=0)
        backend = _ct2_backend(pipeline, 16)
        options = whisper_backends.TranscribeOptions(
            language="en", initial_prompt="Ada", vad_filter=True
        )
        with pytest.raises(RuntimeError, match="A long vocabulary") as info:
            backend.decode_windows(_windows(20), options)
        assert type(info.value).__name__ == "GpuOutOfMemoryError"
        assert [len(c["windows"]) for c in pipeline.calls] == [16, 8]
        assert not backend.model_lock.locked()
        assert pipeline.last_speech_timestamp == 0.0
        # Drained before the retry and again after it, so the next request on
        # this backend does not inherit the second attempt's pending error.
        assert len(pipeline.cuda.encodes) == 2
        assert pipeline.cuda.pending is None
        pipeline.oom_above = None
        assert len(backend.decode_windows(_windows(20), options).segments) == 20

    def test_model_lock_is_held_across_both_attempts(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _install_faster_whisper(monkeypatch)
        pipeline = FakeBatchedPipeline(oom_above=8)
        backend = _ct2_backend(pipeline, 16)
        held: list[bool] = []
        forward = pipeline.forward

        def spy(*args: Any) -> Any:
            held.append(backend.model_lock.locked())
            return forward(*args)

        pipeline.forward = spy  # type: ignore[method-assign]
        options = whisper_backends.TranscribeOptions(language="en", vad_filter=True)
        backend.decode_windows(_windows(20), options)
        assert len(held) == 4  # one failed 16, then 8, 8, 4
        assert all(held)


# --- ct2-legacy engine (the shipped default) -------------------------------


class FakeLegacyPipeline:
    """Stands in for BatchedInferencePipeline.transcribe (lazy generator).

    Like faster-whisper, the anchor is reset only when the generator runs to
    the end, so an attempt that raises mid-way leaves it moved."""

    def __init__(self, *, oom_above: int | None = None, windows: int = 40) -> None:
        self.cuda = FakeCuda()
        self.oom_above = oom_above
        self.windows = windows
        self.last_speech_timestamp = 0.0
        self.calls: list[dict[str, Any]] = []

    def transcribe(self, audio_path: str, **kwargs: Any) -> tuple[Iterator[Any], Any]:
        self.calls.append({"audio_path": audio_path, **kwargs})
        batch_size = kwargs["batch_size"]
        info = SimpleNamespace(language="en", language_probability=1.0, duration=60.0)

        def generate() -> Iterator[Any]:
            self.cuda.check()
            seg_idx = 0
            for lo in range(0, self.windows, batch_size):
                batch = list(range(lo, min(lo + batch_size, self.windows)))
                if self.oom_above is not None and lo > 0 and len(batch) > self.oom_above:
                    raise self.cuda.oom()
                anchor = self.last_speech_timestamp
                for w in batch:
                    seg_idx += 1
                    seg = _segment_dict(w, batch, anchor)
                    yield SimpleNamespace(
                        id=seg_idx,
                        text=seg["text"],
                        start=round(seg["start"], 3),
                        end=round(seg["end"], 3),
                        avg_logprob=seg["avg_logprob"],
                        words=[
                            SimpleNamespace(
                                start=x["start"],
                                end=x["end"],
                                word=x["word"],
                                probability=x["probability"],
                            )
                            for x in seg["words"]
                        ],
                    )
                self.last_speech_timestamp = float(batch[-1]) + 0.5
            self.last_speech_timestamp = 0.0

        return generate(), info


def _legacy_backend(pipeline: FakeLegacyPipeline, batch_size: int) -> Any:
    backend = whisper_ct2_legacy.Ct2LegacyBackend(device="cuda", batch_size=batch_size)
    backend.pipeline = pipeline
    backend.model = SimpleNamespace(
        model=SimpleNamespace(is_multilingual=True, n_mels=80), encode=pipeline.cuda.encode
    )
    backend.is_initialized = True
    # The prompted missed-speech check (#837) rebuilds the VAD plan from the
    # audio after the decode; these tests are about the decode itself. The
    # check and its interplay with this retry are covered in
    # test_whisper_missed_speech.py.
    backend._missed_speech = lambda audio_path, segments: None
    return backend


def _install_av(monkeypatch: pytest.MonkeyPatch) -> None:
    class _Container:
        streams = SimpleNamespace(audio=[object()])

        def __enter__(self) -> _Container:
            return self

        def __exit__(self, *exc: object) -> None:
            return None

    av = ModuleType("av")
    av.open = lambda path: _Container()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "av", av)


def _legacy_decode(
    monkeypatch: pytest.MonkeyPatch,
    pipeline: FakeLegacyPipeline,
    batch_size: int,
    prompt: str | None = "Ada Lovelace",
) -> Any:
    _install_av(monkeypatch)
    backend = _legacy_backend(pipeline, batch_size)
    out = backend.transcribe_file(
        "/media/x.wav",
        whisper_backends.TranscribeOptions(language="en", initial_prompt=prompt),
    )
    assert not backend.model_lock.locked()
    assert pipeline.last_speech_timestamp == 0.0
    return out


_LEGACY_SHIPPED_KWARGS = {
    "audio_path": "/media/x.wav",
    "language": "en",
    "batch_size": 16,
    "word_timestamps": True,
    "initial_prompt": "Ada Lovelace",
    "condition_on_previous_text": False,
    "temperature": 0.0,
    "compression_ratio_threshold": 2.4,
    "no_speech_threshold": 0.6,
    "hallucination_silence_threshold": 2.0,
    "log_prob_threshold": -1.0,
}


class TestCt2LegacyEngine:
    def test_first_attempt_success_is_the_unchanged_shipped_call(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        pipeline = FakeLegacyPipeline()
        out = _legacy_decode(monkeypatch, pipeline, 16)
        assert pipeline.calls == [_LEGACY_SHIPPED_KWARGS]
        assert _fields(out.batching) == _fields(oom.DecodeBatching(16, 16))
        assert len(out.segments) == 40

    def test_unprompted_first_attempt_sends_no_prompt_key(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        pipeline = FakeLegacyPipeline()
        _legacy_decode(monkeypatch, pipeline, 16, prompt=None)
        expected = dict(_LEGACY_SHIPPED_KWARGS)
        del expected["initial_prompt"]
        assert pipeline.calls == [expected]

    def test_retry_equals_a_fresh_decode_at_the_halved_batch(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The first batch of 16 decodes and moves the anchor; the second raises.
        failing = FakeLegacyPipeline(oom_above=8)
        retried = _legacy_decode(monkeypatch, failing, 16)
        fresh_pipeline = FakeLegacyPipeline()
        fresh = _legacy_decode(monkeypatch, fresh_pipeline, 8)

        assert [c["batch_size"] for c in failing.calls] == [16, 8]
        assert failing.calls[1] == fresh_pipeline.calls[0]
        # Same rendered prompt on both attempts (#743 x #838), and reported.
        assert failing.calls[0]["initial_prompt"] == failing.calls[1]["initial_prompt"]
        assert retried.initial_prompt_used == "Ada Lovelace"
        assert retried.initial_prompt_used == fresh.initial_prompt_used
        assert failing.cuda.encodes == [(1, 80, 3000)]
        assert fresh_pipeline.cuda.encodes == []
        assert retried.segments == fresh.segments
        assert retried.words == fresh.words
        assert retried.transcript == fresh.transcript
        assert retried.confidence == fresh.confidence
        assert retried.batching.attempts == 2
        assert retried.batching.batch_size_used == 8
        assert retried.batching.first_attempt_error == CT2_OOM

    def test_retried_decode_word_counts_come_from_the_retry_alone(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # #832: the first attempt yielded a batch of 16 segments with words
        # before it raised; the response counts only the retry's.
        retried = _legacy_decode(monkeypatch, FakeLegacyPipeline(oom_above=8), 16)
        counts = [s["word_count"] for s in retried.segments]
        assert counts == [1] * 40
        assert sum(counts) == len(retried.words) == 40

    def test_pending_cuda_error_is_drained_before_the_retry(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        failing = FakeLegacyPipeline(oom_above=8)
        _legacy_decode(monkeypatch, failing, 16)
        assert failing.cuda.encodes == [(1, 80, 3000)]
        assert failing.cuda.pending is None

    def test_without_the_drain_the_retry_fails_on_the_stale_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _install_av(monkeypatch)
        failing = FakeLegacyPipeline(oom_above=8)
        backend = _legacy_backend(failing, 16)
        monkeypatch.setattr(backend, "_recover_after_oom", lambda: None)
        with pytest.raises(RuntimeError, match="cudaErrorInvalidDevice"):
            backend.transcribe_file(
                "/media/x.wav", whisper_backends.TranscribeOptions(language="en")
            )

    def test_model_lock_is_held_across_both_attempts(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _install_av(monkeypatch)
        pipeline = FakeLegacyPipeline(oom_above=8)
        backend = _legacy_backend(pipeline, 16)
        held: list[bool] = []
        transcribe = pipeline.transcribe

        def spy(*args: Any, **kwargs: Any) -> Any:
            segments, info = transcribe(*args, **kwargs)

            def guarded() -> Iterator[Any]:
                for segment in segments:
                    held.append(backend.model_lock.locked())
                    yield segment

            held.append(backend.model_lock.locked())
            return guarded(), info

        pipeline.transcribe = spy  # type: ignore[method-assign]
        backend.transcribe_file("/media/x.wav", whisper_backends.TranscribeOptions())
        assert [c["batch_size"] for c in pipeline.calls] == [16, 8]
        assert held and all(held)

    def test_double_oom_raises_drains_and_leaves_the_backend_usable(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _install_av(monkeypatch)
        pipeline = FakeLegacyPipeline(oom_above=0)
        backend = _legacy_backend(pipeline, 16)
        options = whisper_backends.TranscribeOptions(language="en", initial_prompt="Ada")
        with pytest.raises(RuntimeError, match="A long vocabulary") as info:
            backend.transcribe_file("/media/x.wav", options)
        assert type(info.value).__name__ == "GpuOutOfMemoryError"
        assert [c["batch_size"] for c in pipeline.calls] == [16, 8]
        # Drained before the retry and after it; anchor reset; lock free.
        assert len(pipeline.cuda.encodes) == 2
        assert pipeline.cuda.pending is None
        assert pipeline.last_speech_timestamp == 0.0
        assert not backend.model_lock.locked()
        pipeline.oom_above = None
        out = backend.transcribe_file("/media/x.wav", options)
        assert len(out.segments) == 40

    def test_rocm_runtime_keeps_the_old_behaviour(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _install_av(monkeypatch)
        pipeline = FakeLegacyPipeline(oom_above=8)
        backend = _legacy_backend(pipeline, 16)
        backend.device = "rocm"  # what resolve_device_name reports under HIP
        with pytest.raises(RuntimeError) as info:
            backend.transcribe_file("/media/x.wav", whisper_backends.TranscribeOptions())
        assert str(info.value) == CT2_OOM
        assert [c["batch_size"] for c in pipeline.calls] == [16]
        assert pipeline.cuda.encodes == []

    def test_vad_off_path_is_not_batched_and_not_retried(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _install_av(monkeypatch)
        pipeline = FakeLegacyPipeline()
        backend = _legacy_backend(pipeline, 16)
        calls: list[int] = []

        def raw_transcribe(path: str, **kwargs: Any) -> Any:
            calls.append(1)
            raise RuntimeError(CT2_OOM)

        backend.model = SimpleNamespace(
            model=SimpleNamespace(is_multilingual=True), transcribe=raw_transcribe
        )
        with pytest.raises(RuntimeError, match=CT2_OOM):
            backend.transcribe_file(
                "/media/x.wav",
                whisper_backends.TranscribeOptions(language="en", vad_filter=False),
            )
        assert calls == [1]
        assert pipeline.calls == []

