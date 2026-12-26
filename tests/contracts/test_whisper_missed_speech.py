"""The whisper service's "possible missed speech" check (#837).

With a vocabulary prompt the batched decoder sometimes returns far less text
than a VAD window holds. The service measures each window against its decode
and reports it in an additive ``missed_speech`` response field, ONLY for a
prompted decode on the batched VAD path. These tests pin:

* the rule and its boundaries (strict rate, inclusive speech floor, strict gap);
* the measured windows from the 8-clip GPU run (fixture), so the shipped rule
  keeps catching what it was calibrated to catch with no false flags;
* the window spans, speech seconds and seek matching against a VAD plan;
* that an unprompted (or non-VAD) response has no ``missed_speech`` key at all
  and is byte-identical to the pre-#837 body, on both engines;
* that an out-of-memory retry's discarded first attempt never feeds the check;
* the field's schema, the /healthz exposure and that ``decode_config_hash``
  does not move.

Fakes keep the suite torch- and CTranslate2-free, as in the other whisper
contract tests.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import fastapi
import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import create_model

from tests.contracts.conftest import load_service_main, load_service_module, service_package

transcription = load_service_module("whisper", "transcription")
whisper_backends = load_service_module("whisper", "backends")
whisper_ct2 = load_service_module("whisper", "backends.ct2")
whisper_ct2_legacy = load_service_module("whisper", "backends.ct2_legacy")
vad_plan = load_service_module("whisper", "backends.vad_plan")
missed_speech = load_service_module("whisper", "missed_speech")
oom = load_service_module("whisper", "oom")
schemas = load_service_module("whisper", "schemas")

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")

SR = 16000
FIXTURE = Path(__file__).parent / "fixtures" / "whisper_missed_speech_windows.json"
CT2_OOM = "CUDA failed with error out of memory"


# --- constants ---------------------------------------------------------------


def test_thresholds_and_detector_version_move_together() -> None:
    # Changing a threshold or a rule changes what a stored flag means: bump
    # MISSED_SPEECH_DETECTOR_VERSION and update this pin in the same change.
    assert vad_plan.MISSED_SPEECH_DETECTOR_VERSION == 1
    assert vad_plan.MISSED_SPEECH_PARAMS == {
        "min_words_per_speech_second": 1.5,
        "min_speech_seconds": 3.0,
        "long_edge_gap_seconds": 3.0,
    }


# --- the rule ------------------------------------------------------------------


def _reasons(
    speech: float, words: int, lead: float = 0.0, tail: float = 0.0
) -> tuple[list[str], list[str]]:
    result: tuple[list[str], list[str]] = missed_speech.window_reasons(
        speech_seconds=speech, word_count=words, lead_gap_seconds=lead, tail_gap_seconds=tail
    )
    return result


class TestRule:
    def test_rate_exactly_at_the_threshold_is_not_flagged(self) -> None:
        assert _reasons(30.0, 45) == ([], [])  # 1.5 words per second

    def test_rate_just_below_the_threshold_is_flagged(self) -> None:
        assert _reasons(30.0, 44) == (["low_word_rate"], [])

    def test_speech_exactly_at_the_floor_is_judged(self) -> None:
        assert _reasons(3.0, 4) == (["low_word_rate"], [])  # 1.33 words per second
        assert _reasons(3.0, 5) == ([], [])  # 1.67

    def test_speech_below_the_floor_is_never_rate_flagged(self) -> None:
        assert _reasons(2.999, 0) == ([], [])

    def test_zero_words_is_flagged(self) -> None:
        assert _reasons(10.0, 0) == (["low_word_rate"], [])

    def test_gap_exactly_at_the_threshold_is_not_flagged(self) -> None:
        assert _reasons(30.0, 90, lead=3.0, tail=3.0) == ([], [])

    def test_gaps_past_the_threshold_name_their_edges(self) -> None:
        assert _reasons(30.0, 90, lead=3.001) == (["long_edge_gap"], ["lead"])
        assert _reasons(30.0, 90, tail=3.001) == (["long_edge_gap"], ["tail"])
        assert _reasons(30.0, 10, lead=5.0, tail=9.0) == (
            ["low_word_rate", "long_edge_gap"],
            ["lead", "tail"],
        )


def test_measured_windows_are_caught_without_false_flags() -> None:
    """The 8-clip GPU measurement (plus the smoke clip): 189 windows, 13 bad
    (fewer than 80% of the unprompted decode's words). ``low_word_rate``, the
    reason the console shows, catches 10 with no false flag; the recorded
    ``long_edge_gap`` catches 10 with 2 false flags; together 11."""
    fixture = json.loads(FIXTURE.read_text())
    cols = fixture["columns"]
    rows = [dict(zip(cols, row, strict=True)) for row in fixture["rows"]]
    assert len(rows) == 189
    assert sum(r["clip"] != "smoke" for r in rows) == 187

    caught = {"low_word_rate": 0, "long_edge_gap": 0, "either": 0}
    false = {"low_word_rate": 0, "long_edge_gap": 0, "either": 0}
    bad_count = 0
    for r in rows:
        reasons, _ = _reasons(
            r["speech_seconds"], r["prompted_words"], r["lead_gap_seconds"], r["tail_gap_seconds"]
        )
        bad = r["prompted_words"] < 0.8 * r["unprompted_words"]
        bad_count += bad
        tally = caught if bad else false
        for reason in ("low_word_rate", "long_edge_gap"):
            tally[reason] += reason in reasons
        tally["either"] += bool(reasons)
        # The rule never fires on the unprompted decode of the same windows.
        unprompted, _ = _reasons(r["speech_seconds"], r["unprompted_words"])
        assert unprompted == []
    assert bad_count == 13
    assert caught == {"low_word_rate": 10, "long_edge_gap": 10, "either": 11}
    assert false == {"low_word_rate": 0, "long_edge_gap": 2, "either": 2}


# --- spans and seek matching ---------------------------------------------------


def _chunks(spans_s: list[tuple[float, float]]) -> list[dict[str, int]]:
    return [{"start": round(a * SR), "end": round(b * SR)} for a, b in spans_s]


def _windows_metadata(
    chunks: list[dict[str, int]], groups: list[int]
) -> list[dict[str, Any]]:
    """chunks_metadata as faster-whisper's collect_chunks lays it out: packed
    offset and duration per window; ``groups`` is how many chunks each holds.
    ``segments`` deliberately omits every later window's first chunk, as
    faster-whisper 1.2.1 does; the check must not rely on it."""
    meta: list[dict[str, Any]] = []
    position = 0
    i = 0
    for n in groups:
        members = chunks[i : i + n]
        duration = sum(c["end"] - c["start"] for c in members)
        meta.append(
            {
                "offset": position / SR,
                "duration": duration / SR,
                "segments": members if not meta else members[1:],
            }
        )
        position += duration
        i += n
    return meta


def _w(start: float, end: float) -> SimpleNamespace:
    return SimpleNamespace(start=start, end=end, word=" w", probability=0.9)


def _seg(meta: dict[str, Any], words: list[SimpleNamespace], text: str = " x") -> SimpleNamespace:
    start = words[0].start if words else 0.0
    end = words[-1].end if words else 0.0
    return SimpleNamespace(
        seek=int(meta["offset"] * 100),
        start=start,
        end=end,
        text=text,
        words=words,
        avg_logprob=-0.2,
    )


# Window 0: speech 0-10 s and 12-20 s (18 s). Window 1: 30-55 s (25 s).
# Window 2: 70-72 s (2 s, under the floor).
CHUNKS = _chunks([(0.0, 10.0), (12.0, 20.0), (30.0, 55.0), (70.0, 72.0)])
META = _windows_metadata(CHUNKS, [2, 1, 1])


class TestDetect:
    def test_window_spans_speech_and_counts(self) -> None:
        segments = [
            # 27 words from 0.5 s to 19.5 s: 1.5 per speech second, not flagged.
            _seg(META[0], [_w(0.5 + i * 0.7, 0.9 + i * 0.7) for i in range(27)]),
            # 5 words starting 10 s in: low rate and a long lead gap.
            _seg(META[1], [_w(40.0 + i, 40.5 + i) for i in range(5)]),
            # No words in the short window: gaps fire, the rate does not.
            _seg(META[2], []),
        ]
        out = missed_speech.detect_missed_speech(META, CHUNKS, segments)
        assert out["detector_version"] == 1
        assert out["vad_plan_version"] == vad_plan.VAD_PLAN_VERSION
        assert out["thresholds"] == vad_plan.MISSED_SPEECH_PARAMS
        w0, w1, w2 = out["windows"]
        assert (w0["window_index"], w0["start_seconds"], w0["end_seconds"]) == (0, 0.0, 20.0)
        assert w0["speech_seconds"] == 18.0
        assert w0["word_count"] == 27
        assert w0["words_per_speech_second"] == 1.5
        assert w0["reasons"] == [] and w0["gap_edges"] == []
        assert (w1["start_seconds"], w1["end_seconds"], w1["speech_seconds"]) == (30.0, 55.0, 25.0)
        assert w1["word_count"] == 5
        assert w1["lead_gap_seconds"] == 10.0
        assert w1["tail_gap_seconds"] == 10.5
        assert w1["reasons"] == ["low_word_rate", "long_edge_gap"]
        assert w1["gap_edges"] == ["lead", "tail"]
        assert (w2["start_seconds"], w2["end_seconds"], w2["word_count"]) == (70.0, 72.0, 0)
        assert w2["reasons"] == []  # 2 s of speech is under the floor; gaps are 2 s
        assert set(w0) == {
            "window_index",
            "start_seconds",
            "end_seconds",
            "speech_seconds",
            "word_count",
            "words_per_speech_second",
            "lead_gap_seconds",
            "tail_gap_seconds",
            "reasons",
            "gap_edges",
        }

    def test_a_window_without_segments_counts_zero_words(self) -> None:
        out = missed_speech.detect_missed_speech(META, CHUNKS, [])
        assert [w["word_count"] for w in out["windows"]] == [0, 0, 0]
        assert out["windows"][1]["reasons"] == ["low_word_rate", "long_edge_gap"]

    def test_words_of_several_segments_add_up_per_window(self) -> None:
        words = [_w(31.0 + i, 31.5 + i) for i in range(40)]
        segments = [_seg(META[1], words[:20]), _seg(META[1], words[20:])]
        out = missed_speech.detect_missed_speech(META, CHUNKS, segments)
        assert out["windows"][1]["word_count"] == 40

    def test_no_speech_reports_no_windows(self) -> None:
        out = missed_speech.detect_missed_speech([], [], [])
        assert out["windows"] == []

    def test_unknown_seek_raises(self) -> None:
        stray = SimpleNamespace(seek=12345, words=[])
        with pytest.raises(missed_speech.MissedSpeechPlanMismatch):
            missed_speech.detect_missed_speech(META, CHUNKS, [stray])

    def test_plan_that_does_not_line_up_raises(self) -> None:
        broken = [dict(META[0], duration=META[0]["duration"] + 1.0), *META[1:]]
        with pytest.raises(missed_speech.MissedSpeechPlanMismatch):
            missed_speech.detect_missed_speech(broken, CHUNKS, [])


def test_seek_stamping_was_verified_on_the_pinned_faster_whisper() -> None:
    """The strict mismatch rests on faster-whisper stamping each batched
    segment with ``seek = int(window offset * 100)``. That was read in the
    pinned release; a pin bump must re-read it (and update
    ``SEEK_STAMPING_VERIFIED_ON``), because a changed stamping would make the
    guarded check log an error and drop the field on every prompted run."""
    service = Path(__file__).resolve().parents[2] / "services" / "whisper"
    pins = {
        req.name: line.split("==", 1)[1].strip()
        for req in sorted(service.glob("requirements*.txt"))
        for line in req.read_text().splitlines()
        if line.startswith("faster-whisper==")
    }
    assert set(pins) == {"requirements.txt", "requirements.metal.txt", "requirements.rocm.txt"}
    assert set(pins.values()) == {missed_speech.SEEK_STAMPING_VERIFIED_ON}
    assert missed_speech.FRAMES_PER_SECOND == 100


# --- engines -------------------------------------------------------------------


def _install_av(monkeypatch: pytest.MonkeyPatch) -> None:
    av = ModuleType("av")

    @contextmanager
    def _open(path: str) -> Iterator[Any]:
        yield SimpleNamespace(streams=SimpleNamespace(audio=[object()]))

    av.open = _open  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "av", av)


def _install_fw(
    monkeypatch: pytest.MonkeyPatch,
    *,
    restore_shift: float = 0.0,
    check_decode_error: BaseException | None = None,
) -> list[str]:
    """faster_whisper stand-ins. Returns a list that records decode_audio
    calls, so a test can prove the legacy engine did not re-run VAD.
    ``check_decode_error`` makes the legacy engine's second decode (the one
    only the check uses) raise."""
    decoded: list[str] = []
    fw = ModuleType("faster_whisper")
    fw_audio = ModuleType("faster_whisper.audio")
    calls = {"n": 0}

    def _decode_audio(path: str, sampling_rate: int) -> Any:
        decoded.append(path)
        calls["n"] += 1
        # The ct2 engine decodes once for the transcript; the legacy engine
        # calls decode_audio only for the check.
        if check_decode_error is not None:
            raise check_decode_error
        return np.zeros(SR, dtype="float32")

    fw_audio.decode_audio = _decode_audio  # type: ignore[attr-defined]
    fw_transcribe = ModuleType("faster_whisper.transcribe")

    def _restore(segments: list[Any], chunks: Any, sampling_rate: int) -> Iterator[Any]:
        # The real restoration mutates the segments in place and keeps seek.
        yield from segments

    fw_transcribe.restore_speech_timestamps = _restore  # type: ignore[attr-defined]
    fw.audio = fw_audio  # type: ignore[attr-defined]
    fw.transcribe = fw_transcribe  # type: ignore[attr-defined]
    for name, module in (
        ("faster_whisper", fw),
        ("faster_whisper.audio", fw_audio),
        ("faster_whisper.transcribe", fw_transcribe),
    ):
        monkeypatch.setitem(sys.modules, name, module)
    return decoded


def _plan() -> Any:
    return SimpleNamespace(
        windows=[SimpleNamespace(audio=None, metadata=m) for m in META],
        speech_chunks=CHUNKS,
        duration_seconds=80.0,
    )


def _decoded_segments() -> list[SimpleNamespace]:
    return [
        _seg(META[0], [_w(0.5 + i * 0.7, 0.9 + i * 0.7) for i in range(27)], " fine"),
        _seg(META[1], [_w(40.0 + i, 40.5 + i) for i in range(5)], " short"),
        _seg(META[2], [_w(70.1, 70.6)], " end"),
    ]


Detector = Any  # wraps the real detect_missed_speech -> a replacement


def _patch_detector(monkeypatch: pytest.MonkeyPatch, detector: Detector | None) -> None:
    """Swap the detector in the ``app`` package the engine is about to import
    (each service_package context imports a fresh one)."""
    if detector is None:
        return
    import app.missed_speech as live

    monkeypatch.setattr(live, "detect_missed_speech", detector(live.detect_missed_speech))


def _ct2_output(
    monkeypatch: pytest.MonkeyPatch,
    *,
    prompt: str | None,
    vad: bool = True,
    detector: Detector | None = None,
) -> Any:
    _install_av(monkeypatch)
    _install_fw(monkeypatch)
    raw = whisper_ct2.RawResult(segments=_decoded_segments(), language="en", duration=80.0)
    backend = SimpleNamespace(
        kind="shared_windows",
        decode_windows=lambda windows, options: raw,
        transcribe_raw=lambda path, options: raw,
    )
    transcriber = transcription.WhisperTranscriber(backend=backend)
    options = whisper_backends.TranscribeOptions(
        language="en", initial_prompt=prompt, vad_filter=vad
    )
    with service_package("whisper"):
        import app.backends.vad_plan as vad_plan_mod

        monkeypatch.setattr(vad_plan_mod, "build_vad_plan", lambda audio: _plan())
        _patch_detector(monkeypatch, detector)
        return transcriber._transcribe_shared_windows("x.wav", options)


class _LegacyPipeline:
    def __init__(self, attempts: list[list[SimpleNamespace] | None] | None = None) -> None:
        # One entry per call: a segment list, or None for "yield the first
        # segment, then run out of GPU memory".
        self.attempts = attempts or [_decoded_segments()]
        self.calls = 0
        self.last_speech_timestamp = 0.0

    def transcribe(self, audio_path: str, **kwargs: Any) -> tuple[Iterator[Any], Any]:
        planned = self.attempts[self.calls]
        self.calls += 1
        info = SimpleNamespace(language="en", language_probability=1.0, duration=80.0)

        def generate() -> Iterator[Any]:
            if planned is None:
                yield _seg(META[0], [])
                raise RuntimeError(CT2_OOM)
            yield from planned

        return generate(), info


def _legacy_backend(pipeline: _LegacyPipeline, device: str = "cpu") -> Any:
    backend = whisper_ct2_legacy.Ct2LegacyBackend(device=device, batch_size=16)
    backend.pipeline = pipeline
    backend.model = SimpleNamespace(
        model=SimpleNamespace(is_multilingual=False, n_mels=80), encode=lambda f: None
    )
    backend.is_initialized = True
    return backend


def _legacy_output(
    monkeypatch: pytest.MonkeyPatch,
    *,
    prompt: str | None,
    vad: bool = True,
    pipeline: _LegacyPipeline | None = None,
    device: str = "cpu",
    check_decode_error: BaseException | None = None,
    detector: Detector | None = None,
) -> tuple[Any, list[str]]:
    _install_av(monkeypatch)
    decoded = _install_fw(monkeypatch, check_decode_error=check_decode_error)
    backend = _legacy_backend(pipeline or _LegacyPipeline(), device=device)
    backend.model.transcribe = lambda path, **kwargs: (
        iter(_decoded_segments()),
        SimpleNamespace(language="en", language_probability=1.0, duration=80.0),
    )
    with service_package("whisper"):
        import app.backends.vad_plan as vad_plan_mod

        monkeypatch.setattr(vad_plan_mod, "build_vad_plan", lambda audio: _plan())
        _patch_detector(monkeypatch, detector)
        out = transcription.WhisperTranscriber(backend=backend).transcribe(
            "x.wav", "en", prompt, vad
        )
    return out, decoded


ENGINES = ["ct2-legacy", "ct2"]


def _output(engine: str, monkeypatch: pytest.MonkeyPatch, **kwargs: Any) -> Any:
    if engine == "ct2":
        return _ct2_output(monkeypatch, **kwargs)
    return _legacy_output(monkeypatch, **kwargs)[0]


@pytest.mark.parametrize("engine", ENGINES)
def test_prompted_batched_decode_carries_the_check(
    engine: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = _output(engine, monkeypatch, prompt="Ada Lovelace, Grace Hopper")
    windows = out.missed_speech["windows"]
    assert [w["word_count"] for w in windows] == [27, 5, 1]
    assert [w["reasons"] for w in windows] == [[], ["low_word_rate", "long_edge_gap"], []]
    # Text and segments are untouched by the check.
    assert [s["text"] for s in out.segments] == [" fine", " short", " end"]


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize(
    ("prompt", "vad"), [(None, True), ("", True), ("Ada", False), (None, False)]
)
def test_unprompted_or_sequential_decode_has_no_check(
    engine: str, prompt: str | None, vad: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert _output(engine, monkeypatch, prompt=prompt, vad=vad).missed_speech is None


def test_legacy_engine_runs_vad_again_only_when_prompted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, decoded = _legacy_output(monkeypatch, prompt=None)
    assert decoded == []
    _, decoded = _legacy_output(monkeypatch, prompt="Ada")
    assert decoded == ["x.wav"]


def test_legacy_check_sees_only_the_retry_after_out_of_memory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#838 interplay: the first attempt yields a segment for window 0 with no
    words, then runs out of memory. The check must count the retry's words
    only, so window 0 is not flagged from the discarded attempt."""
    pipeline = _LegacyPipeline(attempts=[None, _decoded_segments()])
    out, _ = _legacy_output(monkeypatch, prompt="Ada", pipeline=pipeline, device="cuda")
    assert out.batching.attempts == 2
    assert [w["word_count"] for w in out.missed_speech["windows"]] == [27, 5, 1]
    assert out.missed_speech["windows"][0]["reasons"] == []


def test_ct2_check_runs_on_the_returned_decode_only(monkeypatch: pytest.MonkeyPatch) -> None:
    """On the ct2 engine the check runs in the front layer after
    ``decode_windows`` returns, so it only ever sees the final attempt's
    segments (decode_windows discards a failed attempt's output wholesale,
    pinned in test_whisper_oom_retry.py). A backend that returns the retry's
    segments is checked on exactly those."""
    out = _ct2_output(monkeypatch, prompt="Ada")
    assert [w["word_count"] for w in out.missed_speech["windows"]] == [27, 5, 1]


# --- the check is advisory: a failure never fails the decode -------------------


def _raising(real: Any) -> Any:
    def _boom(*args: Any) -> Any:
        raise RuntimeError("injected detector failure")

    return _boom


def _negative_word_count(real: Any) -> Any:
    def _bad(*args: Any) -> dict[str, Any]:
        result: dict[str, Any] = real(*args)
        result["windows"][0]["word_count"] = -1
        return result

    return _bad


def _assert_full_transcription_without_the_field(out: Any) -> None:
    assert out.missed_speech is None
    assert [s["text"] for s in out.segments] == [" fine", " short", " end"]
    assert len(out.words) == 33
    assert out.transcript


def _error_records(caplog: pytest.LogCaptureFixture) -> list[Any]:
    return [r for r in caplog.records if r.levelname == "ERROR"]


@pytest.mark.parametrize("engine", ENGINES)
def test_a_detector_exception_omits_the_field_and_keeps_the_transcript(
    engine: str, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level("ERROR"):
        out = _output(engine, monkeypatch, prompt="Ada", detector=_raising)
    _assert_full_transcription_without_the_field(out)
    errors = _error_records(caplog)
    assert len(errors) == 1
    assert "injected detector failure" in str(errors[0].exc_info[1])


@pytest.mark.parametrize("engine", ENGINES)
def test_a_plan_mismatch_omits_the_field_and_keeps_the_transcript(
    engine: str, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The detector itself stays strict (``test_unknown_seek_raises``); the
    engines turn its mismatch into an absent field and an error log."""

    def _stray_seek(real: Any) -> Any:
        def _call(windows: Any, chunks: Any, segments: list[Any]) -> Any:
            segments[1].seek += 1  # names no window
            return real(windows, chunks, segments)

        return _call

    with caplog.at_level("ERROR"):
        out = _output(engine, monkeypatch, prompt="Ada", detector=_stray_seek)
    _assert_full_transcription_without_the_field(out)
    errors = _error_records(caplog)
    assert len(errors) == 1
    assert type(errors[0].exc_info[1]).__name__ == "MissedSpeechPlanMismatch"


@pytest.mark.parametrize("error", [MemoryError(), RuntimeError("Invalid data found")])
def test_legacy_second_decode_failure_omits_the_field(
    error: BaseException, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level("ERROR"):
        out, decoded = _legacy_output(monkeypatch, prompt="Ada", check_decode_error=error)
    assert decoded == ["x.wav"]  # the check's own decode ran, and failed
    _assert_full_transcription_without_the_field(out)
    assert len(_error_records(caplog)) == 1


@pytest.mark.parametrize("engine", ENGINES)
def test_a_result_the_schema_rejects_is_omitted_by_the_engine(
    engine: str, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level("ERROR"):
        out = _output(engine, monkeypatch, prompt="Ada", detector=_negative_word_count)
    _assert_full_transcription_without_the_field(out)
    assert len(_error_records(caplog)) == 1


# --- the serialized /v1/transcribe body ---------------------------------------


@pytest.fixture
def whisper_main(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    mod = load_service_main("whisper")
    root = tmp_path / "media"
    root.mkdir()
    (root / "audio.wav").write_bytes(b"RIFF0000WAVE")
    monkeypatch.setattr(mod, "MEDIA_ROOT", root)
    monkeypatch.setattr(mod, "MAX_PENDING_REQUESTS", 8)
    monkeypatch.setattr(mod, "_pending", 0)
    return mod


def _serve(mod: ModuleType, monkeypatch: pytest.MonkeyPatch, output: Any) -> bytes:
    monkeypatch.setattr(
        mod,
        "transcriber",
        SimpleNamespace(
            is_initialized=True, transcribe=lambda *a, **k: output, cleanup_memory=lambda: None
        ),
    )
    response = TestClient(mod.app, raise_server_exceptions=False).post(
        "/v1/transcribe", json={"path": "audio.wav"}
    )
    assert response.status_code == 200, response.text
    return response.content


# The pre-#837 body's keys, in order.
PRE_837_KEYS = [
    "language",
    "language_probability",
    "duration_seconds",
    "transcript",
    "confidence",
    "segments",
    "words",
    "suspect_segment_count",
    "initial_prompt_used",
    "prompt_tokens",
    "batching",
]


def _pre_837_render(mod: ModuleType, output: Any) -> bytes:
    """What the pre-#837 route rendered for this output, by FastAPI itself.

    Before #837 the endpoint returned a ``TranscribeResponse`` instance and
    FastAPI serialized it through ``response_model=TranscribeResponse``. This
    rebuilds that schema without the new field and serves it the same way, so
    the comparison is against FastAPI's own render, not a re-dump of the new
    body.
    """
    fields: dict[str, Any] = {
        name: (info.annotation, info)
        for name, info in mod.TranscribeResponse.model_fields.items()
        if name != "missed_speech"
    }
    pre_837 = create_model("TranscribeResponse", **fields)  # type: ignore[call-overload]
    app = FastAPI()

    @app.post("/v1/transcribe", response_model=pre_837)
    def transcribe() -> Any:
        return pre_837(
            language=output.language,
            language_probability=output.language_probability,
            duration_seconds=output.duration_seconds,
            transcript=output.transcript,
            confidence=output.confidence,
            segments=[mod.Segment(**seg) for seg in output.segments],
            words=[mod.Word(**word) for word in output.words],
            suspect_segment_count=output.suspect_segment_count,
            batching=mod._batching_body(output.batching),
        )

    response = TestClient(app).post("/v1/transcribe")
    assert response.status_code == 200, response.text
    return response.content


def _representative(output: Any) -> Any:
    """Non-ASCII text, nulls and ordinary floats in one unprompted body."""
    output.segments[0]["text"] = " Grüße aus Köln, 東京 and café"
    output.segments[1]["confidence"] = None
    output.segments[1]["suspect"] = True
    output.segments[1]["suspect_score"] = 0.3333333333333333
    output.segments[1]["suspect_span"] = "naïve naïve naïve"
    output.transcript = " ".join(seg["text"].strip() for seg in output.segments)
    return output


@pytest.mark.parametrize("engine", ENGINES)
def test_unprompted_body_matches_fastapis_pre_837_render(
    engine: str, whisper_main: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = _representative(_output(engine, monkeypatch, prompt=None))
    body = _serve(whisper_main, monkeypatch, output)
    assert "missed_speech" not in json.loads(body)
    assert list(json.loads(body)) == PRE_837_KEYS
    assert body == _pre_837_render(whisper_main, output)


def test_float_spelling_rests_on_the_pinned_fastapi(
    whisper_main: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The new endpoint renders with ``JSONResponse`` (``json.dumps``), which is
    what the pinned fastapi 0.104.1 uses for ``response_model`` too. Newer
    FastAPI releases serialize ``response_model`` with pydantic's JSON writer
    instead, which spells some floats differently (measured: ``1e-7`` against
    ``json.dumps``'s ``1e-07`` under fastapi 0.168 and pydantic 2.14). So the
    byte identity holds for the pinned fastapi only: this fails when a pin
    moves, and checks the exact bytes whenever the pinned version is installed
    (as in the service image). See docs/gpu-contracts.md."""
    service = Path(__file__).resolve().parents[2] / "services" / "whisper"
    pins = {
        line.strip()
        for req in service.glob("requirements*.txt")
        for line in req.read_text().splitlines()
        if line.startswith(("fastapi==", "pydantic=="))
    }
    assert pins == {"fastapi==0.104.1", "pydantic==2.5.0"}
    output = _output("ct2", monkeypatch, prompt=None)
    output.segments[1]["suspect"] = True
    output.segments[1]["suspect_score"] = 1e-7
    body = _serve(whisper_main, monkeypatch, output)
    assert b'"suspect_score":1e-07' in body
    if fastapi.__version__ == "0.104.1":
        assert body == _pre_837_render(whisper_main, output)


@pytest.mark.parametrize("engine", ENGINES)
def test_prompted_body_carries_the_field(
    engine: str, whisper_main: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = _output(engine, monkeypatch, prompt="Ada")
    parsed = json.loads(_serve(whisper_main, monkeypatch, output))
    assert list(parsed) == [*PRE_837_KEYS, "missed_speech"]
    assert parsed["missed_speech"] == output.missed_speech
    schemas.MissedSpeech.model_validate(parsed["missed_speech"])


@pytest.mark.parametrize("engine", ENGINES)
def test_an_injected_detector_exception_still_returns_the_full_transcription(
    engine: str, whisper_main: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    """End to end through /v1/transcribe: a prompted request whose check
    raises gets a 200 with the full transcription and no missed_speech key,
    the same body as the unprompted response for the same decode, apart
    from #743's prompt provenance, which a prompted response reports."""
    failed = _output(engine, monkeypatch, prompt="Ada", detector=_raising)
    body = _serve(whisper_main, monkeypatch, failed)
    parsed = json.loads(body)
    assert list(parsed) == PRE_837_KEYS
    assert [s["text"] for s in parsed["segments"]] == [" fine", " short", " end"]
    unprompted = json.loads(
        _serve(whisper_main, monkeypatch, _output(engine, monkeypatch, prompt=None))
    )
    provenance = ("initial_prompt_used", "prompt_tokens")
    assert {k: v for k, v in parsed.items() if k not in provenance} == {
        k: v for k, v in unprompted.items() if k not in provenance
    }
    assert list(parsed) == list(unprompted)


def test_the_response_drops_a_field_that_slipped_past_an_engine(
    whisper_main: ModuleType, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """main.py validates again at the response: a result that never went
    through the engine guard costs the field, never a 500."""
    output = _output("ct2", monkeypatch, prompt="Ada")
    output.missed_speech = {"detector_version": 1, "windows": "not a list"}
    with caplog.at_level("ERROR"):
        parsed = json.loads(_serve(whisper_main, monkeypatch, output))
    assert list(parsed) == PRE_837_KEYS
    assert any(r.levelname == "ERROR" for r in caplog.records)


def test_openapi_still_documents_the_response(whisper_main: ModuleType) -> None:
    components = whisper_main.app.openapi()["components"]["schemas"]
    assert "missed_speech" in components["TranscribeResponse"]["properties"]
    assert "MissedSpeechWindow" in components


@pytest.mark.parametrize(
    "patch",
    [
        {"reasons": ["prompt_echo"]},
        {"word_count": -1},
        {"speech_seconds": 0.0},
        {"gap_edges": ["middle"]},
    ],
)
def test_schema_rejects_out_of_contract_windows(patch: dict[str, Any]) -> None:
    from pydantic import ValidationError

    window = {
        "window_index": 0,
        "start_seconds": 0.0,
        "end_seconds": 1.0,
        "speech_seconds": 1.0,
        "word_count": 2,
        "words_per_speech_second": 2.0,
        "lead_gap_seconds": 0.0,
        "tail_gap_seconds": 0.0,
        "reasons": [],
        "gap_edges": [],
    }
    schemas.MissedSpeechWindow.model_validate(window)
    with pytest.raises(ValidationError):
        schemas.MissedSpeechWindow.model_validate({**window, **patch})


# --- /healthz and the decode identity -----------------------------------------


def _identity(*, change_detector: bool = False) -> dict[str, Any]:
    backend = SimpleNamespace(
        kind="legacy_file",
        engine="faster-whisper",
        engine_version="1.2.1",
        runtime="ctranslate2",
        runtime_version="4.4.0",
        device="cpu",
        model_name="large-v2",
        compute_type="int8",
        batch_size=16,
    )
    with service_package("whisper"):
        if change_detector:
            import app.backends.vad_plan as vad_plan_mod

            vad_plan_mod.MISSED_SPEECH_PARAMS = {  # type: ignore[attr-defined]
                **vad_plan_mod.MISSED_SPEECH_PARAMS,
                "min_words_per_speech_second": 9.0,
            }
            vad_plan_mod.MISSED_SPEECH_DETECTOR_VERSION = 99  # type: ignore[attr-defined]
        result: dict[str, Any] = transcription.WhisperTranscriber(
            backend=backend
        ).decode_identity()
    return result


def test_healthz_identity_lists_the_detector_outside_the_digest() -> None:
    identity = _identity()
    assert identity["missed_speech_detector"] == {
        "detector_version": 1,
        "min_words_per_speech_second": 1.5,
        "min_speech_seconds": 3.0,
        "long_edge_gap_seconds": 3.0,
    }
    # The check reads the decode, so its thresholds never move the digest.
    # (service_package re-imports a fresh module, so the edit is local.)
    changed = _identity(change_detector=True)
    assert changed["missed_speech_detector"]["detector_version"] == 99
    assert changed["missed_speech_detector"]["min_words_per_speech_second"] == 9.0
    assert changed["decode_config_hash"] == identity["decode_config_hash"]


def test_healthz_serves_the_detector(
    whisper_main: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    detector = {"detector_version": 1, **vad_plan.MISSED_SPEECH_PARAMS}
    monkeypatch.setattr(
        whisper_main,
        "transcriber",
        SimpleNamespace(
            is_initialized=True,
            model_name="large-v2",
            device="cpu",
            engine="faster-whisper",
            engine_version="1.2.1",
            runtime="ctranslate2",
            runtime_version="4.4.0",
            decode_identity=lambda: {
                "vad_plan_version": "fw-1.2.1-batched-v1",
                "vad_params": {},
                "decode_config_hash": "deadbeef",
                "model_revision": None,
                "missed_speech_detector": detector,
            },
        ),
    )
    body = TestClient(whisper_main.app).get("/healthz").json()
    assert body["missed_speech_detector"] == detector
    assert body["contract_version"] == "v1"
