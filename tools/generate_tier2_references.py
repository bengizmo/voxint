#!/usr/bin/env python3
"""Generate frozen CUDA auto-detect references for the Tier-2 parity gate (#132).

Hits the running whisper service with ``language=null`` on each Tier-2 fixture
(non-English speech, silence, hallucination bait, short English) and writes the
frozen reference JSON to ``tests/parity/fixtures/references/cuda/autodetect_tier2.json``.

Prerequisites:
  - Whisper Docker service running on CUDA hardware
  - ``ASR_URL`` env var (default ``http://127.0.0.1:8022``)
  - Fixture WAVs committed under ``tests/parity/fixtures/bakeoff/synthetic/``

Usage::

    python tools/generate_tier2_references.py          # default ASR_URL
    ASR_URL=http://host:8022 python tools/generate_tier2_references.py
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import urllib.request
from datetime import date
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
BAKEOFF_DIR = REPO / "tests" / "parity" / "fixtures" / "bakeoff"
MANIFEST = BAKEOFF_DIR / "manifest.json"
OUT = REPO / "tests" / "parity" / "fixtures" / "references" / "cuda" / "autodetect_tier2.json"

FIXTURES: list[dict[str, str | None]] = [
    {"wav": "lang_fr_00.wav", "expected_language": "fr", "strata": "synthetic_lang"},
    {"wav": "lang_es_00.wav", "expected_language": "es", "strata": "synthetic_lang"},
    {"wav": "lang_de_00.wav", "expected_language": "de", "strata": "synthetic_lang"},
    {"wav": "silence_00.wav", "expected_language": None, "strata": "synthetic_silence"},
    {"wav": "silence_01.wav", "expected_language": None, "strata": "synthetic_silence"},
    {"wav": "bait_00_applause.wav", "expected_language": None, "strata": "synthetic_bait"},
    {"wav": "bait_01_breath.wav", "expected_language": None, "strata": "synthetic_bait"},
    {"wav": "short_clean_00.wav", "expected_language": "en", "strata": "synthetic_short_clean"},
]


def _service_url() -> str:
    return os.getenv("ASR_URL", "http://127.0.0.1:8022").rstrip("/")


def _healthz() -> dict[str, Any]:
    with urllib.request.urlopen(f"{_service_url()}/healthz", timeout=10) as resp:
        result: dict[str, Any] = json.loads(resp.read())
        return result


def _transcribe(service_path: str, vad: bool) -> dict[str, Any]:
    payload = json.dumps({"path": service_path, "language": None, "vad_filter": vad}).encode()
    req = urllib.request.Request(
        f"{_service_url()}/v1/transcribe",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        result: dict[str, Any] = json.loads(resp.read())
        return result


def main() -> None:
    healthz = _healthz()
    if healthz.get("device") != "cuda":
        raise SystemExit(f"Service device is {healthz.get('device')!r}, not cuda")

    media_root = Path(os.getenv("MEDIA_ROOT", str(REPO / "media")))
    stage_dir = media_root / ".parity-tier2"
    stage_dir.mkdir(parents=True, exist_ok=True)

    try:
        entries: dict[str, Any] = {}
        for fx in FIXTURES:
            key = str(fx["wav"]).removesuffix(".wav")
            src = BAKEOFF_DIR / "synthetic" / str(fx["wav"])
            if not src.is_file():
                raise FileNotFoundError(f"Missing fixture: {src}")

            sha = hashlib.sha256(src.read_bytes()).hexdigest()
            shutil.copy2(src, stage_dir / str(fx["wav"]))
            service_path = f".parity-tier2/{fx['wav']}"

            variants: dict[str, Any] = {}
            for vad in [True, False]:
                vad_label = "vad_true" if vad else "vad_false"
                data = _transcribe(service_path, vad)
                segments = [
                    {
                        "text": s["text"],
                        "start_seconds": s["start_seconds"],
                        "end_seconds": s["end_seconds"],
                    }
                    for s in data.get("segments", [])
                ]
                variants[vad_label] = {
                    "language": data["language"],
                    "language_probability": data.get("language_probability"),
                    "duration_seconds": data["duration_seconds"],
                    "transcript": data["transcript"],
                    "confidence": data["confidence"],
                    "suspect_segment_count": data.get("suspect_segment_count", 0),
                    "segments": segments,
                }
                prob = data.get("language_probability", 0)
                print(f"  {key} {vad_label}: lang={data['language']} prob={prob:.4f}")

            entries[key] = {
                "expected_language": fx["expected_language"],
                "strata": fx["strata"],
                "fixture_sha256": sha,
                "variants": variants,
            }

        reference: dict[str, Any] = {
            "meta": {
                "generated_on": str(date.today()),
                "tier": "cuda",
                "gate": "autodetect-tier2",
                "description": (
                    "Frozen auto-detect (language=null) references for Tier-2 "
                    "fixtures: non-English speech, silence, hallucination bait, "
                    "and short English. Generated on maintainer CUDA hardware "
                    "via the whisper service."
                ),
                "corpus": {
                    "manifest_sha256": hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
                },
                "service_healthz": {
                    "engine": healthz["engine"],
                    "engine_version": healthz["engine_version"],
                    "runtime": healthz["runtime"],
                    "runtime_version": healthz["runtime_version"],
                    "model": healthz["model"],
                    "device": healthz["device"],
                    "model_revision": healthz.get("model_revision"),
                    "decode_config_hash": healthz.get("decode_config_hash"),
                },
            },
            "entries": entries,
        }

        OUT.parent.mkdir(parents=True, exist_ok=True)
        with open(OUT, "w") as f:
            json.dump(reference, f, indent=2, ensure_ascii=False)
            f.write("\n")
        print(f"\nWrote {OUT} ({len(entries)} entries)")

    finally:
        shutil.rmtree(stage_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
