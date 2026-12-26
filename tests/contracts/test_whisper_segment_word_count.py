"""Whisper segment ``word_count`` (#832): the additive per-segment field.

Each segment says how many consecutive entries of the flat ``words`` list it
produced, counted in the same loop that builds the list. These tests pin it on
the shared assembly, on both engines (``ct2-legacy`` and ``ct2``, the latter
through the VAD front layer with restored, overlapping segments) and on the
serialized ``/v1/transcribe`` body. Nothing else in the response moves: the
words, texts, timings and contract version are unchanged.

Fakes keep the suite torch- and CTranslate2-free, as in
``test_whisper_oom_retry.py``.
"""

from __future__ import annotations

import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from tests.contracts.conftest import load_service_main, load_service_module, service_package

transcription = load_service_module("whisper", "transcription")
whisper_backends = load_service_module("whisper", "backends")
whisper_ct2 = load_service_module("whisper", "backends.ct2")
whisper_ct2_legacy = load_service_module("whisper", "backends.ct2_legacy")

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")


def _word(start: float, end: float, text: str) -> SimpleNamespace:
    return SimpleNamespace(start=start, end=end, word=text, probability=0.9)


def _segment(
    start: float, end: float, words: list[SimpleNamespace] | None, text: str | None = None
) -> SimpleNamespace:
    """A faster-whisper Segment as assembly reads it."""
    return SimpleNamespace(
        start=start,
        end=end,
        text=text if text is not None else "".join(w.word for w in words or []),
        avg_logprob=-0.1,
        words=words,
    )


# Segment 1 starts (26.06 s) before segment 0 ends (26.52 s), the shape #832
# measured on the batched VAD path. Segment 2 has no words at all (None),
# segment 3 an empty list: both contribute 0.
SEGMENTS = [
    _segment(20.0, 26.52, [_word(20.0, 22.0, " we"), _word(22.0, 26.0, " got there")]),
    _segment(26.06, 30.0, [_word(26.06, 26.5, " so"), _word(26.6, 30.0, " then")]),
    _segment(30.0, 31.0, None, text=" mm"),
    _segment(31.0, 32.0, [], text=""),
    _segment(32.0, 34.0, [_word(32.0, 34.0, " done")]),
]


def _assert_partition(out: Any, expected: list[list[str]]) -> None:
    """Counts are ordered, present on every segment, add up to the flat list,
    and cutting the list by them gives each segment back the words it
    produced (``expected``, per segment)."""
    counts = [segment["word_count"] for segment in out.segments]
    assert counts == [len(words) for words in expected]
    assert sum(counts) == len(out.words)
    offset = 0
    for count, own_words in zip(counts, expected, strict=True):
        assert [w["word"] for w in out.words[offset : offset + count]] == own_words
        offset += count


SEGMENT_WORDS = [[" we", " got there"], [" so", " then"], [], [], [" done"]]


class TestAssembly:
    def test_every_segment_carries_its_count(self) -> None:
        out = transcription.assemble_transcription_output(
            SEGMENTS, language="en", duration_seconds=40.0
        )
        _assert_partition(out, SEGMENT_WORDS)

    def test_flat_words_are_unchanged(self) -> None:
        # The field is additive: the flat list is exactly what it was before.
        out = transcription.assemble_transcription_output(
            SEGMENTS, language="en", duration_seconds=40.0
        )
        assert [w["word"] for w in out.words] == [" we", " got there", " so", " then", " done"]
        assert out.words[2] == {
            "start_seconds": 26.06,
            "end_seconds": 26.5,
            "word": " so",
            "confidence": 0.9,
        }
        # Only one key is new on a segment record.
        assert set(out.segments[0]) == {
            "start_seconds",
            "end_seconds",
            "text",
            "confidence",
            "suspect",
            "suspect_score",
            "suspect_span",
            "word_count",
        }

    def test_no_speech_has_no_segments_and_no_words(self) -> None:
        out = transcription.assemble_transcription_output(
            [], language="en", duration_seconds=5.0
        )
        assert out.segments == []
        assert out.words == []

    def test_segments_without_word_timings_count_zero(self) -> None:
        out = transcription.assemble_transcription_output(
            [_segment(0.0, 1.0, None, text=" hi"), _segment(1.0, 2.0, [], text=" yo")],
            language="en",
            duration_seconds=2.0,
        )
        assert [s["word_count"] for s in out.segments] == [0, 0]
        assert out.words == []


# --- ct2-legacy engine ------------------------------------------------------


class _LegacyPipeline:
    """BatchedInferencePipeline.transcribe returning SEGMENTS."""

    def transcribe(self, audio_path: str, **kwargs: Any) -> tuple[Iterator[Any], Any]:
        info = SimpleNamespace(language="en", language_probability=1.0, duration=40.0)
        return iter(SEGMENTS), info


def _install_av(monkeypatch: pytest.MonkeyPatch) -> None:
    av = ModuleType("av")

    @contextmanager
    def _open(path: str) -> Iterator[Any]:
        yield SimpleNamespace(streams=SimpleNamespace(audio=[object()]))

    av.open = _open  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "av", av)


def _legacy_output(monkeypatch: pytest.MonkeyPatch) -> Any:
    _install_av(monkeypatch)
    backend = whisper_ct2_legacy.Ct2LegacyBackend(device="cpu", batch_size=4)
    backend.pipeline = _LegacyPipeline()
    backend.model = SimpleNamespace(model=SimpleNamespace(is_multilingual=False))
    backend.is_initialized = True
    return transcription.WhisperTranscriber(backend=backend).transcribe("x.wav")


def test_ct2_legacy_engine_emits_counts(monkeypatch: pytest.MonkeyPatch) -> None:
    _assert_partition(_legacy_output(monkeypatch), SEGMENT_WORDS)


# --- ct2 engine (shared windows, VAD front layer) ----------------------------


def _shift(segment: SimpleNamespace, by: float) -> SimpleNamespace:
    return _segment(
        segment.start + by,
        segment.end + by,
        [_word(w.start + by, w.end + by, w.word) for w in segment.words]
        if segment.words is not None
        else None,
        text=segment.text,
    )


def _ct2_output(monkeypatch: pytest.MonkeyPatch, packed: list[SimpleNamespace]) -> Any:
    """Run the real front layer over a stub decode stack.

    The stub restoration moves every packed segment by +20 s, then pulls the
    second one 0.46 s earlier, so the restored timeline has two overlapping
    segments, as the real restoration can produce on the batched path."""
    av = ModuleType("av")

    @contextmanager
    def _open(path: str) -> Iterator[Any]:
        yield SimpleNamespace(streams=SimpleNamespace(audio=[object()]))

    av.open = _open  # type: ignore[attr-defined]
    fw = ModuleType("faster_whisper")
    fw_audio = ModuleType("faster_whisper.audio")
    fw_audio.decode_audio = (  # type: ignore[attr-defined]
        lambda path, sampling_rate: np.zeros(16000, dtype="float32")
    )
    fw_transcribe = ModuleType("faster_whisper.transcribe")

    def _restore(segments: list[Any], chunks: Any, sampling_rate: int) -> Iterator[Any]:
        for i, segment in enumerate(segments):
            yield _shift(segment, 20.0 - (0.46 if i == 1 else 0.0))

    fw_transcribe.restore_speech_timestamps = _restore  # type: ignore[attr-defined]
    fw.audio = fw_audio  # type: ignore[attr-defined]
    fw.transcribe = fw_transcribe  # type: ignore[attr-defined]
    for name, module in (
        ("av", av),
        ("faster_whisper", fw),
        ("faster_whisper.audio", fw_audio),
        ("faster_whisper.transcribe", fw_transcribe),
    ):
        monkeypatch.setitem(sys.modules, name, module)

    raw = whisper_ct2.RawResult(segments=packed, language="en", duration=40.0)
    backend = SimpleNamespace(
        kind="shared_windows",
        decode_windows=lambda windows, options: raw,
        transcribe_raw=lambda path, options: raw,
    )
    transcriber = transcription.WhisperTranscriber(backend=backend)
    options = whisper_backends.TranscribeOptions(
        language="en", initial_prompt=None, vad_filter=True
    )
    with service_package("whisper"):
        import app.backends.vad_plan as vad_plan_mod

        monkeypatch.setattr(
            vad_plan_mod,
            "build_vad_plan",
            lambda audio: SimpleNamespace(windows=[], speech_chunks=[], duration_seconds=40.0),
        )
        return transcriber._transcribe_shared_windows("x.wav", options)


def test_ct2_engine_counts_survive_overlapping_restored_segments(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    packed = [
        _segment(0.0, 6.52, [_word(0.0, 2.0, " we"), _word(2.0, 6.0, " got there")]),
        _segment(6.52, 10.46, [_word(6.52, 6.96, " so"), _word(7.06, 10.46, " then")]),
        _segment(10.46, 11.0, None, text=" mm"),
    ]
    out = _ct2_output(monkeypatch, packed)
    # The restored timeline overlaps: segment 1 starts before segment 0 ends.
    assert out.segments[1]["start_seconds"] < out.segments[0]["end_seconds"]
    # The counts follow which segment produced each word, not where it fell.
    _assert_partition(out, [[" we", " got there"], [" so", " then"], []])


def test_ct2_engine_no_speech_emits_no_segments(monkeypatch: pytest.MonkeyPatch) -> None:
    out = _ct2_output(monkeypatch, [])
    assert out.segments == []
    assert out.words == []


# --- the serialized /v1/transcribe body -------------------------------------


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


def _serve(mod: ModuleType, monkeypatch: pytest.MonkeyPatch, output: Any) -> dict[str, Any]:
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
    body: dict[str, Any] = response.json()
    return body


@pytest.mark.parametrize("engine", ["ct2-legacy", "ct2"])
def test_response_body_carries_counts_on_both_engines(
    engine: str, whisper_main: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    if engine == "ct2-legacy":
        output, expected = _legacy_output(monkeypatch), [2, 2, 0, 0, 1]
    else:
        output = _ct2_output(
            monkeypatch,
            [
                _segment(0.0, 6.52, [_word(0.0, 6.0, " we")]),
                _segment(6.52, 10.46, [_word(6.52, 6.96, " so"), _word(7.0, 9.0, " on")]),
                _segment(10.46, 11.0, None, text=" mm"),
            ],
        )
        expected = [1, 2, 0]
    body = _serve(whisper_main, monkeypatch, output)
    # Present on every segment, 0 included (never dropped as a default).
    assert [s["word_count"] for s in body["segments"]] == expected
    assert sum(expected) == len(body["words"])


def test_older_payload_without_counts_still_validates(whisper_schemas: ModuleType) -> None:
    # Additive within v1: a segment without the field parses to None.
    segment = whisper_schemas.Segment.model_validate(
        {"start_seconds": 0.0, "end_seconds": 1.0, "text": "hi"}
    )
    assert segment.word_count is None
    assert whisper_schemas.CONTRACT_VERSION == "v1"


@pytest.mark.parametrize("bad", [-1, 1.5, "many"])
def test_schema_rejects_out_of_contract_counts(whisper_schemas: ModuleType, bad: Any) -> None:
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        whisper_schemas.Segment.model_validate(
            {"start_seconds": 0.0, "end_seconds": 1.0, "text": "hi", "word_count": bad}
        )
