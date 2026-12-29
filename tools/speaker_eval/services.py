"""Diarize and embed every recording of a subset through the model services.

Mirrors the pipeline's ``diarize_embed`` stage with the production HTTP
clients: one diarize call per recording, then one embedding per returned turn
over the whole turn window. The services are addressed by URL (flags or
environment); they must see the work directory's ``media`` folder as their
media root, because the clients send paths relative to it.

Use eval copies of the services, not a live stack's: a long batch would hold
the live GPU queue, and the live services only read the live media root.
"""

from __future__ import annotations

import json
import time
import wave
from pathlib import Path
from typing import Any

from voxint.clients.diarize import HttpDiarizerClient
from voxint.clients.embed import HttpEmbedderClient

DIARIZER_URL_ENV = "VOXINT_SPEAKER_EVAL_DIARIZER_URL"
EMBEDDER_URL_ENV = "VOXINT_SPEAKER_EVAL_EMBEDDER_URL"


def _duration(wav: Path) -> float | None:
    try:
        with wave.open(str(wav), "rb") as w:
            return w.getnframes() / float(w.getframerate())
    except (wave.Error, EOFError):
        return None


def run_subset(
    *,
    media_root: Path,
    subset: str,
    out_dir: Path,
    diarizer_url: str,
    embedder_url: str,
    timeout_seconds: float,
    max_speakers: int | None = None,
    num_speakers: int | None = None,
) -> int:
    """Write ``out_dir/<recording>.json`` for each WAV not already done; returns the count."""
    out_dir.mkdir(parents=True, exist_ok=True)
    wavs = sorted((media_root / subset).glob("*.wav"))
    if not wavs:
        raise SystemExit(f"no WAV files under {media_root / subset}")
    done = 0
    diarizer = HttpDiarizerClient(diarizer_url, media_root, timeout_seconds)
    embedder = HttpEmbedderClient(embedder_url, media_root, timeout_seconds)
    try:
        for wav in wavs:
            dest = out_dir / f"{wav.stem}.json"
            if dest.exists():
                continue
            audio = wav.resolve()
            t0 = time.monotonic()
            result = diarizer.diarize(audio, max_speakers=max_speakers, num_speakers=num_speakers)
            t1 = time.monotonic()
            turns: list[dict[str, Any]] = [
                {
                    "start_seconds": t.start_seconds,
                    "end_seconds": t.end_seconds,
                    "label": t.label,
                    "overlap": t.overlap,
                    "overlap_seconds": t.overlap_seconds,
                    "embedding": None,
                    "snr_db": None,
                    "skip_reason": None,
                }
                for t in result.turns
            ]
            space: str | None = None
            if result.turns:
                embedded = embedder.embed(
                    audio, tuple((t.start_seconds, t.end_seconds) for t in result.turns)
                )
                space = embedded.embedding_space
                for row, entry in zip(turns, embedded.entries, strict=True):
                    row["embedding"] = None if entry.embedding is None else list(entry.embedding)
                    row["snr_db"] = entry.snr_db
                    row["skip_reason"] = entry.skip_reason
            t2 = time.monotonic()
            body = {
                "recording": wav.stem,
                "duration_seconds": _duration(wav),
                "num_speakers": result.num_speakers,
                "embedding_space": space,
                "turns": turns,
                "timing": {"diarize_s": t1 - t0, "embed_s": t2 - t1},
            }
            part = dest.with_name(dest.name + ".part")
            part.write_text(json.dumps(body))
            part.replace(dest)
            done += 1
            print(
                f"{wav.stem}: speakers={result.num_speakers} turns={len(turns)} "
                f"diarize={t1 - t0:.0f}s embed={t2 - t1:.0f}s",
                flush=True,
            )
    finally:
        diarizer.close()
        embedder.close()
    return done
