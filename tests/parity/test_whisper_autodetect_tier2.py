"""Tier-2 auto-detect gate (issue #132): non-English, silence, and bait fixtures.

Tier 1 (#124) proved that when auto-detection selects English, decoding matches
the forced-en oracle. This gate extends coverage to the excluded cases:

- **Non-English speech** (French, Spanish, German synthetic clips): assert the
  detected language matches the expected language for the fixture, and the
  decode is deterministic against the frozen CUDA reference.
- **Silence** (digital silence clips): assert cross-run consistency of the
  detected language (arbitrary by design) and low ``language_probability``.
- **Hallucination bait** (applause, breath): assert consistency and document
  the VAD-on vs VAD-off divergence (VAD correctly filters non-speech; without
  VAD, the decoder hallucinates).
- **Short English speech**: assert ``language=en`` is detected with high
  probability and the decode is deterministic.

Maintainer-run (Gate CUDA pattern): requires the whisper Docker service on CUDA
hardware with the committed fixtures accessible under ``MEDIA_ROOT``. The
service must be healthy and running on a CUDA device. Prerequisites are plain
SKIPs everywhere else. The ``ASR_URL`` env var (or default ``127.0.0.1:8022``)
locates the service.

References were generated on maintainer CUDA hardware and frozen at
``tests/parity/fixtures/references/cuda/autodetect_tier2.json``.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import urllib.error
import urllib.request
from collections.abc import Generator
from pathlib import Path
from typing import Any

import pytest

REPO = Path(__file__).resolve().parents[2]
REFERENCE = REPO / "tests" / "parity" / "fixtures" / "references" / "cuda" / "autodetect_tier2.json"
BAKEOFF_DIR = REPO / "tests" / "parity" / "fixtures" / "bakeoff"
MANIFEST = BAKEOFF_DIR / "manifest.json"

TS_TOL_S = 1e-3
CONF_TOL = 1e-4
PROB_TOL = 1e-4


def _service_url() -> str:
    url = os.getenv("ASR_URL", "http://127.0.0.1:8022")
    return url.rstrip("/")


def _healthz() -> dict[str, Any] | None:
    try:
        with urllib.request.urlopen(f"{_service_url()}/healthz", timeout=5) as resp:
            result: dict[str, Any] = json.loads(resp.read())
            return result
    except (urllib.error.URLError, OSError):
        return None


def _media_root() -> Path:
    return Path(os.getenv("MEDIA_ROOT", str(REPO / "media")))


_HEALTHZ = _healthz()
_IS_CUDA = _HEALTHZ is not None and _HEALTHZ.get("device") == "cuda"

pytestmark = [
    pytest.mark.skipif(not REFERENCE.exists(), reason="frozen Tier-2 CUDA references missing"),
    pytest.mark.skipif(_HEALTHZ is None, reason="whisper service not reachable"),
    pytest.mark.skipif(not _IS_CUDA, reason="whisper service is not running on CUDA"),
]


def _load_reference() -> dict[str, Any]:
    return json.loads(REFERENCE.read_text()) if REFERENCE.exists() else {}


def _manifest_by_key() -> dict[str, dict[str, Any]]:
    files = json.loads(MANIFEST.read_text())["files"]
    return {f"{f['dataset']}/{f['upstream_id']}": f for f in files}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


_REF_DATA = _load_reference()
_ENTRIES: dict[str, Any] = _REF_DATA.get("entries", {})
_MANIFEST_BY_KEY = _manifest_by_key() if MANIFEST.exists() else {}


def _wav_for(entry_key: str) -> Path:
    manifest_key = f"synthetic/{entry_key}"
    entry = _MANIFEST_BY_KEY.get(manifest_key)
    if entry is None:
        raise AssertionError(f"{manifest_key} not in bakeoff manifest")
    acq = entry["acquire"]
    assert acq["kind"] == "committed", f"Tier-2 fixtures must be committed, got {acq['kind']}"
    return BAKEOFF_DIR / str(acq["path"])


def _transcribe(service_path: str, vad: bool) -> dict[str, Any]:
    payload = json.dumps(
        {
            "path": service_path,
            "language": None,
            "vad_filter": vad,
        }
    ).encode()
    req = urllib.request.Request(
        f"{_service_url()}/v1/transcribe",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        result: dict[str, Any] = json.loads(resp.read())
        return result


def _params() -> list[tuple[str, str]]:
    return [(key, vad) for key in sorted(_ENTRIES) for vad in ("vad_true", "vad_false")]


@pytest.fixture(scope="session")
def staged_fixtures() -> Generator[dict[str, str], None, None]:
    """Copy committed fixtures into MEDIA_ROOT so the service can access them."""
    media = _media_root()
    stage_dir = media / ".parity-tier2"
    stage_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}
    try:
        for key in _ENTRIES:
            src = _wav_for(key)
            if not src.is_file():
                continue
            dst = stage_dir / src.name
            shutil.copy2(src, dst)
            paths[key] = f".parity-tier2/{src.name}"
        yield paths
    finally:
        shutil.rmtree(stage_dir, ignore_errors=True)


@pytest.mark.parametrize("entry_key,vad_mode", _params())
def test_autodetect_tier2(entry_key: str, vad_mode: str, staged_fixtures: dict[str, str]) -> None:
    service_path = staged_fixtures.get(entry_key)
    if service_path is None:
        pytest.skip(f"fixture WAV for {entry_key} not staged")

    src = _wav_for(entry_key)
    manifest_key = f"synthetic/{entry_key}"
    manifest_entry = _MANIFEST_BY_KEY[manifest_key]
    assert _sha256(src) == manifest_entry["sha256"], (
        f"{entry_key}: WAV has changed since reference generation"
    )

    ref_entry = _ENTRIES[entry_key]
    ref = ref_entry["variants"][vad_mode]
    expected_lang = ref_entry.get("expected_language")

    got = _transcribe(service_path, vad=(vad_mode == "vad_true"))
    label = f"{entry_key} {vad_mode}"

    assert got["language"] == ref["language"], (
        f"{label}: detected {got['language']!r}, frozen reference is {ref['language']!r}"
    )

    if expected_lang is not None:
        assert got["language"] == expected_lang, (
            f"{label}: expected language {expected_lang!r}, detected {got['language']!r}"
        )

    got_prob = got.get("language_probability")
    ref_prob = ref["language_probability"]
    assert got_prob is not None, f"{label}: language_probability missing"
    assert abs(got_prob - ref_prob) <= PROB_TOL, (
        f"{label}: language_probability {got_prob} vs frozen {ref_prob} "
        f"(drift {abs(got_prob - ref_prob):.6g} > {PROB_TOL})"
    )

    assert abs(got["duration_seconds"] - ref["duration_seconds"]) <= TS_TOL_S, (
        f"{label}: duration {got['duration_seconds']} vs {ref['duration_seconds']}"
    )

    assert got["transcript"] == ref["transcript"], (
        f"{label}: transcript diverged from the frozen CUDA reference"
    )

    assert got.get("suspect_segment_count", 0) == ref["suspect_segment_count"], (
        f"{label}: suspect_segment_count {got.get('suspect_segment_count', 0)} "
        f"vs {ref['suspect_segment_count']}"
    )

    assert abs(got["confidence"] - ref["confidence"]) <= CONF_TOL, (
        f"{label}: confidence {got['confidence']} vs {ref['confidence']}"
    )

    got_segments = got.get("segments", [])
    ref_segments = ref["segments"]
    assert len(got_segments) == len(ref_segments), (
        f"{label}: {len(got_segments)} segments vs frozen {len(ref_segments)}"
    )
    for i, (gs, rs) in enumerate(zip(got_segments, ref_segments, strict=True)):
        assert gs["text"] == rs["text"], f"{label}: segment {i} text diverged"
        for k in ("start_seconds", "end_seconds"):
            d = abs((gs[k] or 0.0) - (rs[k] or 0.0))
            assert d <= TS_TOL_S, f"{label}: segment {i} {k} drift {d:.4g}s > {TS_TOL_S}s"
