"""Route-level tests against the real FastAPI apps with fake model backends.

TestClient is used without its context manager on purpose: entering it runs
the lifespan, which loads real GPU models. These tests inject fakes instead
and exercise the error mapping the schema tests can't see.
"""

from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

from tests.contracts.conftest import load_service_main

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")


@pytest.fixture
def media_root(tmp_path: Path) -> Path:
    root = tmp_path / "media"
    root.mkdir()
    (root / "audio.wav").write_bytes(b"RIFF0000WAVE")
    return root


def _client(mod: ModuleType) -> TestClient:
    return TestClient(mod.app, raise_server_exceptions=False)


class TestWhisperRoutes:
    @pytest.fixture
    def mod(self, media_root: Path, monkeypatch: pytest.MonkeyPatch) -> ModuleType:
        mod = load_service_main("whisper")
        monkeypatch.setattr(mod, "MEDIA_ROOT", media_root)
        monkeypatch.setattr(mod, "MAX_PENDING_REQUESTS", 8)
        monkeypatch.setattr(mod, "_pending", 0)
        fake_output = SimpleNamespace(
            language="en",
            language_probability=0.87,
            duration_seconds=2.0,
            transcript="hello",
            confidence=0.9,
            segments=[
                {
                    "start_seconds": 0.0,
                    "end_seconds": 2.0,
                    "text": "hello",
                    "confidence": 0.9,
                    "suspect": False,
                    "suspect_score": None,
                    "suspect_span": None,
                }
            ],
            words=[],
            suspect_segment_count=0,
            initial_prompt_used="Foo, Bar",
            prompt_tokens=4,
            batching=None,
            # An unprompted decode: the #837 check did not run.
            missed_speech=None,
        )
        monkeypatch.setattr(
            mod,
            "transcriber",
            SimpleNamespace(
                is_initialized=True,
                model_name="large-v2",
                device="cpu",
                engine="faster-whisper",
                engine_version="test-engine-ver",
                runtime="ctranslate2",
                runtime_version="test-runtime-ver",
                transcribe=lambda *a, **k: fake_output,
                cleanup_memory=lambda: None,
                decode_identity=lambda: {
                    "vad_plan_version": "fw-1.2.1-batched-v1",
                    "vad_params": {"threshold": 0.5, "min_silence_duration_ms": 160},
                    "decode_config_hash": "deadbeef",
                    "model_revision": "test-rev",
                },
            ),
        )
        return mod

    def test_success_shape(self, mod: ModuleType) -> None:
        response = _client(mod).post("/v1/transcribe", json={"path": "audio.wav"})
        assert response.status_code == 200
        body = response.json()
        assert body["transcript"] == "hello"
        assert body["segments"][0]["suspect"] is False
        # Additive v1 field (#124): the response carries the transcriber's
        # detection score verbatim.
        assert body["language_probability"] == 0.87

    def test_request_language_reaches_transcriber_verbatim(
        self, mod: ModuleType, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The route passes the request's language through unchanged — an
        omitted field resolves to the v1 default "en", and an explicit null
        stays None (the auto-detect opt-in Voxint's client uses, #124)."""
        seen: list[Any] = []
        original = mod.transcriber.transcribe

        def capture(path: str, language: Any, *rest: Any, **kwargs: Any) -> Any:
            seen.append(language)
            return original(path, language, *rest, **kwargs)

        monkeypatch.setattr(mod.transcriber, "transcribe", capture)
        assert (
            _client(mod).post("/v1/transcribe", json={"path": "audio.wav"}).status_code
            == 200
        )
        assert (
            _client(mod)
            .post("/v1/transcribe", json={"path": "audio.wav", "language": None})
            .status_code
            == 200
        )
        assert seen == ["en", None]

    def test_response_carries_prompt_provenance(self, mod: ModuleType) -> None:
        # #743: the prompt the engine got and its token count, always emitted.
        body = _client(mod).post("/v1/transcribe", json={"path": "audio.wav"}).json()
        assert body["initial_prompt_used"] == "Foo, Bar"
        assert body["prompt_tokens"] == 4

    def test_prompt_terms_reach_transcriber(
        self, mod: ModuleType, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        seen: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
        original = mod.transcriber.transcribe

        def capture(*args: Any, **kwargs: Any) -> Any:
            seen.append((args, kwargs))
            return original(*args, **kwargs)

        monkeypatch.setattr(mod.transcriber, "transcribe", capture)
        payload = {"path": "audio.wav", "prompt_terms": ["a", "b"], "reserved_terms": ["c"]}
        assert _client(mod).post("/v1/transcribe", json=payload).status_code == 200
        assert _client(mod).post(
            "/v1/transcribe", json={"path": "audio.wav", "initial_prompt": "Foo"}
        ).status_code == 200
        (terms_args, terms_kwargs), (legacy_args, legacy_kwargs) = seen
        assert terms_args[2] is None
        assert terms_kwargs == {"prompt_terms": ["a", "b"], "reserved_terms": ["c"]}
        # The legacy string request is passed through as before.
        assert legacy_args[2] == "Foo"
        assert legacy_kwargs == {"prompt_terms": None, "reserved_terms": None}

    def test_terms_with_initial_prompt_is_422(self, mod: ModuleType) -> None:
        payload = {"path": "audio.wav", "initial_prompt": "Foo", "prompt_terms": ["a"]}
        assert _client(mod).post("/v1/transcribe", json=payload).status_code == 422

    def test_healthz_ok(self, mod: ModuleType) -> None:
        response = _client(mod).get("/healthz")
        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "ok"
        assert body["model"] == "large-v2"
        assert body["contract_version"] == "v1"
        assert body["engine"] == "faster-whisper"
        assert body["engine_version"] == "test-engine-ver"
        assert body["runtime"] == "ctranslate2"
        assert body["runtime_version"] == "test-runtime-ver"
        # Decode identity (#33 Slice 2b) surfaced once loaded.
        assert body["vad_plan_version"] == "fw-1.2.1-batched-v1"
        assert body["vad_params"]["min_silence_duration_ms"] == 160
        assert body["decode_config_hash"] == "deadbeef"
        assert body["model_revision"] == "test-rev"

    def test_healthz_degraded_503_null_model(
        self, mod: ModuleType, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(mod.transcriber, "is_initialized", False)
        response = _client(mod).get("/healthz")
        assert response.status_code == 503
        body = response.json()
        assert body["status"] == "degraded"
        assert body["model"] is None
        # Decode identity is null until the model is loaded.
        assert body["decode_config_hash"] is None
        assert body["vad_plan_version"] is None

    def test_model_unavailable(
        self, mod: ModuleType, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(mod.transcriber, "is_initialized", False)
        response = _client(mod).post("/v1/transcribe", json={"path": "audio.wav"})
        assert response.status_code == 503
        detail = response.json()["detail"]
        assert detail["code"] == "model_unavailable"
        assert detail["retryable"] is True

    def test_absolute_path_400(self, mod: ModuleType) -> None:
        response = _client(mod).post("/v1/transcribe", json={"path": "/etc/passwd"})
        assert response.status_code == 400
        assert response.json()["detail"]["code"] == "path_violation"

    def test_missing_file_404(self, mod: ModuleType) -> None:
        response = _client(mod).post("/v1/transcribe", json={"path": "nope.wav"})
        assert response.status_code == 404
        assert response.json()["detail"]["code"] == "file_not_found"

    def test_unknown_field_422(self, mod: ModuleType) -> None:
        response = _client(mod).post(
            "/v1/transcribe", json={"path": "audio.wav", "beam_size": 5}
        )
        assert response.status_code == 422

    def test_saturated_503(self, mod: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(mod, "MAX_PENDING_REQUESTS", 0)
        response = _client(mod).post("/v1/transcribe", json={"path": "audio.wav"})
        assert response.status_code == 503
        detail = response.json()["detail"]
        assert detail["code"] == "saturated"
        assert detail["retryable"] is True

    def test_decode_error_maps_to_invalid_media(
        self, mod: ModuleType, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def boom(*a: object, **k: object) -> None:
            raise mod.DecodeError("Could not decode audio: not audio")

        monkeypatch.setattr(mod.transcriber, "transcribe", boom)
        response = _client(mod).post("/v1/transcribe", json={"path": "audio.wav"})
        assert response.status_code == 400
        assert response.json()["detail"]["code"] == "invalid_media"

    def test_inference_failure_500_not_retryable(
        self, mod: ModuleType, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def boom(*a: object, **k: object) -> None:
            raise RuntimeError("CUDA error")

        monkeypatch.setattr(mod.transcriber, "transcribe", boom)
        response = _client(mod).post("/v1/transcribe", json={"path": "audio.wav"})
        assert response.status_code == 500
        detail = response.json()["detail"]
        assert detail["code"] == "inference_failed"
        assert detail["retryable"] is False

    def test_success_without_batching_reports_null(self, mod: ModuleType) -> None:
        # The non-VAD sequential decode does not batch (#838).
        body = _client(mod).post("/v1/transcribe", json={"path": "audio.wav"}).json()
        assert body["batching"] is None

    def test_success_reports_first_attempt_batching(
        self, mod: ModuleType, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        output = mod.transcriber.transcribe()
        monkeypatch.setattr(
            output, "batching", mod.DecodeBatching(batch_size_requested=16, batch_size_used=16)
        )
        body = _client(mod).post("/v1/transcribe", json={"path": "audio.wav"}).json()
        assert body["batching"] == {
            "batch_size_requested": 16,
            "batch_size_used": 16,
            "attempts": 1,
            "oom_retry": None,
        }

    def test_success_reports_the_oom_retry(
        self, mod: ModuleType, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        output = mod.transcriber.transcribe()
        monkeypatch.setattr(
            output,
            "batching",
            mod.DecodeBatching(
                batch_size_requested=16,
                batch_size_used=8,
                attempts=2,
                first_attempt_error="CUDA failed with error out of memory",
                first_attempt_wall_seconds=41.25,
            ),
        )
        body = _client(mod).post("/v1/transcribe", json={"path": "audio.wav"}).json()
        assert body["batching"] == {
            "batch_size_requested": 16,
            "batch_size_used": 8,
            "attempts": 2,
            "oom_retry": {
                "first_attempt_error": "CUDA failed with error out of memory",
                "first_attempt_wall_seconds": 41.25,
            },
        }

    def test_gpu_out_of_memory_is_non_retryable_with_plain_message(
        self, mod: ModuleType, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        message = (
            "The GPU ran out of memory. A long vocabulary can increase memory use; "
            "a shorter one may help. Other programs using the same GPU can also "
            "cause this. "
            "(tried batch sizes 16 and 8: CUDA failed with error out of memory)"
        )

        def boom(*a: object, **k: object) -> None:
            raise mod.GpuOutOfMemoryError(message, batch_sizes=(16, 8))

        monkeypatch.setattr(mod.transcriber, "transcribe", boom)
        response = _client(mod).post("/v1/transcribe", json={"path": "audio.wav"})
        assert response.status_code == 500
        # Same error shape as any inference failure, with the message verbatim
        # (no "Transcription failed:" prefix around it).
        assert response.json()["detail"] == {
            "code": "inference_failed",
            "message": message,
            "retryable": False,
        }

    def test_pending_counter_released_after_failure(
        self, mod: ModuleType, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def boom(*a: object, **k: object) -> None:
            raise RuntimeError("CUDA error")

        monkeypatch.setattr(mod.transcriber, "transcribe", boom)
        client = _client(mod)
        for _ in range(3):
            client.post("/v1/transcribe", json={"path": "audio.wav"})
        assert mod._pending == 0


class TestPyannoteRoutes:
    @pytest.fixture
    def mod(self, media_root: Path, monkeypatch: pytest.MonkeyPatch) -> ModuleType:
        mod = load_service_main("pyannote")
        monkeypatch.setattr(mod, "MEDIA_ROOT", media_root)
        monkeypatch.setattr(mod, "_pending", 0)
        result = {
            "duration_seconds": 9.0,
            "num_speakers": 1,
            "turns": [
                {
                    "start_seconds": 0.0,
                    "end_seconds": 9.0,
                    "label": "SPEAKER_00",
                    "overlap": False,
                    "overlap_seconds": 0.0,
                }
            ],
            "speakers": [{"label": "SPEAKER_00", "total_seconds": 9.0, "num_turns": 1}],
        }
        monkeypatch.setattr(
            mod,
            "diarizer",
            SimpleNamespace(
                model_loaded=True,
                model_name="pyannote/speaker-diarization-3.1",
                device_name="cpu",
                engine="pyannote.audio",
                engine_version="test-engine-ver",
                runtime="torch",
                runtime_version="test-runtime-ver",
                model_revision=None,
                checkpoint_fingerprint="a" * 64,
                diarization_config_hash="b" * 64,
                diarize=lambda *a, **k: result,
            ),
        )
        return mod

    def test_success_shape(self, mod: ModuleType) -> None:
        response = _client(mod).post("/v1/diarize", json={"path": "audio.wav"})
        assert response.status_code == 200
        assert response.json()["turns"][0]["label"] == "SPEAKER_00"

    def test_cross_field_validation_422(self, mod: ModuleType) -> None:
        response = _client(mod).post(
            "/v1/diarize",
            json={"path": "audio.wav", "min_speakers": 5, "max_speakers": 2},
        )
        assert response.status_code == 422

    def test_decode_error_maps_to_invalid_media(
        self, mod: ModuleType, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def boom(*a: object, **k: object) -> None:
            raise mod.DecodeError("Could not decode audio: not audio")

        monkeypatch.setattr(mod.diarizer, "diarize", boom)
        response = _client(mod).post("/v1/diarize", json={"path": "audio.wav"})
        assert response.status_code == 400
        assert response.json()["detail"]["code"] == "invalid_media"

    def test_healthz_ok(self, mod: ModuleType) -> None:
        response = _client(mod).get("/healthz")
        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "ok"
        assert body["model"] == "pyannote/speaker-diarization-3.1"
        assert body["engine"] == "pyannote.audio"
        assert body["model_revision"] is None
        assert body["model_loaded"] is True
        # #125: the loaded-checkpoint fingerprint is on the identity contract.
        assert body["checkpoint_fingerprint"] == "a" * 64
        # #129: the effective-config hash is a second, orthogonal identity axis.
        assert body["diarization_config_hash"] == "b" * 64

    def test_healthz_degraded(self, mod: ModuleType, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(mod.diarizer, "model_loaded", False)
        response = _client(mod).get("/healthz")
        assert response.status_code == 503
        assert response.json()["model"] is None
        # Degraded: no identity field is read from the (possibly unset) diarizer —
        # the revision, like both hashes, is null until the model is loaded.
        assert response.json()["model_revision"] is None
        assert response.json()["checkpoint_fingerprint"] is None
        assert response.json()["diarization_config_hash"] is None


class TestTitanetRoutes:
    @pytest.fixture
    def mod(self, media_root: Path, monkeypatch: pytest.MonkeyPatch) -> ModuleType:
        mod = load_service_main("titanet")
        monkeypatch.setattr(mod, "MEDIA_ROOT", media_root)
        monkeypatch.setattr(mod, "_pending", 0)

        def fake_embed(path: str, windows: list[tuple[float, float]]) -> list[object]:
            outcomes: list[object] = []
            for start, end in windows:
                if end - start < 1.0:
                    outcomes.append(
                        SimpleNamespace(embedding=None, snr_db=None, skip_reason="too_short")
                    )
                else:
                    outcomes.append(
                        SimpleNamespace(
                            embedding=[0.01] * 192, snr_db=20.0, skip_reason=None
                        )
                    )
            return outcomes

        monkeypatch.setattr(
            mod,
            "embedder",
            SimpleNamespace(
                model_loaded=True,
                model_name="nvidia/speakerverification_en_titanet_large",
                device_name="cpu",
                engine="nemo",
                engine_version="test-engine-ver",
                runtime="torch",
                runtime_version="test-runtime-ver",
                window_cap_seconds=30.0,
                embed_windows=fake_embed,
                cleanup_memory=lambda: None,
            ),
        )
        return mod

    def test_positional_alignment_with_skips(self, mod: ModuleType) -> None:
        response = _client(mod).post(
            "/v1/embed",
            json={
                "path": "audio.wav",
                "windows": [
                    {"start_seconds": 0.0, "end_seconds": 5.0},
                    {"start_seconds": 5.0, "end_seconds": 5.5},
                ],
            },
        )
        assert response.status_code == 200
        body = response.json()
        assert body["embedding_space"] == "titanet-large-v2"
        assert len(body["results"]) == 2
        assert body["results"][0]["skip_reason"] is None
        assert body["results"][1]["skip_reason"] == "too_short"
        assert body["results"][1]["embedding"] is None

    def test_empty_windows_422(self, mod: ModuleType) -> None:
        response = _client(mod).post("/v1/embed", json={"path": "audio.wav", "windows": []})
        assert response.status_code == 422

    def test_traversal_400(self, mod: ModuleType) -> None:
        response = _client(mod).post(
            "/v1/embed",
            json={
                "path": "../audio.wav",
                "windows": [{"start_seconds": 0.0, "end_seconds": 5.0}],
            },
        )
        assert response.status_code == 400
        assert response.json()["detail"]["code"] == "path_violation"
