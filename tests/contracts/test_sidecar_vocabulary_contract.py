"""Sidecar hint bounds and the ASR wire shape (#741, #743).

The four-path frozen JSON golden lives in test_config_resolution_freeze.py,
where the real database fixtures are available. Since #743 the app sends the
vocabulary as terms and the whisper service renders the prompt; the rendering
goldens live in test_whisper_prompt_window.py.
"""

import json
from pathlib import Path

import httpx
import pytest
import yaml

from tests.contracts.conftest import load_service_module
from voxint.clients.asr import HttpASRClient
from voxint.ingest import sidecar

prompt = load_service_module("whisper", "prompt")
whisper_schemas = load_service_module("whisper", "schemas")
CHARS_ONLY = prompt.PromptBudget(count_tokens=lambda text: 0, token_window=0)


def test_sidecar_vocabulary_bounds_and_applied_key() -> None:
    assert sidecar.MAX_VOCABULARY_CHARS == prompt.INITIAL_PROMPT_MAX_CHARS
    assert "vocabulary" in sidecar._APPLIED_KEYS


@pytest.mark.parametrize("vocabulary, reserved, expected_payload", [
    ((), (), {"path": "test.wav", "language": None}),
    (("alpha", "beta"), (), {
        "path": "test.wav", "language": None,
        "prompt_terms": ["alpha", "beta"], "reserved_terms": [],
    }),
    (("pack-term", "beta"), ("beta",), {
        "path": "test.wav", "language": None,
        "prompt_terms": ["pack-term", "beta"], "reserved_terms": ["beta"],
    }),
])
def test_app_sends_structured_terms_the_service_accepts(
    vocabulary: tuple[str, ...], reserved: tuple[str, ...],
    expected_payload: dict[str, object],
) -> None:
    """The app's request carries terms, never a rendered ``initial_prompt``,
    and every payload it builds validates against the service schema."""
    seen: list[bytes] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.content)
        return httpx.Response(
            200, json={"language": "en", "segments": [], "initial_prompt_used": None}
        )

    with httpx.Client(base_url="http://test", transport=httpx.MockTransport(handler)) as http:
        client = HttpASRClient("http://test", Path("/media"), timeout_seconds=5, client=http)
        client.transcribe(
            Path("/media/test.wav"), prompt_terms=vocabulary, reserved_terms=reserved
        )
    payload = json.loads(seen[0])
    assert payload == expected_payload
    assert "initial_prompt" not in payload
    whisper_schemas.TranscribeRequest.model_validate(payload)
    if not vocabulary and not reserved:
        assert seen[0] == b'{"path":"test.wav","language":null}'


def test_every_accepted_sidecar_term_fits_the_char_budget() -> None:
    # The sidecar bound is the char cap. The engine's token window can still
    # drop some of these terms (#743); that is the service's call, measured
    # with its own tokenizer.
    terms = [f"{i:02}" + "x" * 118 for i in range(16)] + ["y" * 48]
    parsed = sidecar.parse_sidecar(yaml.safe_dump({"vocabulary": terms}), source_name="x.yaml")
    assert len(", ".join(parsed.vocabulary)) == 2000
    assert prompt.render_prompt(
        ("pack-term", *parsed.vocabulary), parsed.vocabulary, CHARS_ONLY
    ) == ", ".join(terms)
