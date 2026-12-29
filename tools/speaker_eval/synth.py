"""Synthesise multi-recording conversations from LibriSpeech test-clean.

The 40 speakers each appear in several conversations with disjoint
utterances, so cross-recording identification has exact ground truth. The
same script is rendered twice: ``libri_clean`` as is, and ``libri_mixed``,
where each conversation gets a random channel (clean, telephone band with
noise at 20 dB, or room noise at 12 dB) to probe channel mismatch.

The generator is seeded: the same LibriSpeech release gives the same set.
Decoding the FLAC sources needs ``ffmpeg`` on PATH.
"""

from __future__ import annotations

import json
import random
import shutil
import subprocess
import wave
from pathlib import Path
from typing import Any

import numpy as np
from tools.speaker_eval.data import RefSegment, format_rttm, media_dir, refs_dir

SAMPLE_RATE = 16000
SEED = 20261229
N_RECORDINGS = 54
APPEARANCES = 4  # conversations per speaker
SECONDS_PER_APPEARANCE = 95.0
SUBSETS = ("libri_clean", "libri_mixed")


def _ffmpeg() -> str:
    path = shutil.which("ffmpeg")
    if path is None:
        raise SystemExit("ffmpeg is required on PATH to decode LibriSpeech FLAC")
    return path


def _load(ffmpeg: str, flac: Path) -> np.ndarray:
    raw = subprocess.run(
        [ffmpeg, "-v", "error", "-i", str(flac), "-f", "s16le", "-ac", "1",
         "-ar", str(SAMPLE_RATE), "-"],
        check=True,
        capture_output=True,
    ).stdout
    samples: np.ndarray = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    return samples


def trim(x: np.ndarray) -> np.ndarray:
    """Trim leading and trailing silence (energy gate) so reference boundaries are honest."""
    frame = 320
    n = len(x) // frame
    energy = np.sqrt((x[: n * frame].reshape(n, frame) ** 2).mean(axis=1))
    active = np.where(energy > max(0.01, 0.1 * np.percentile(energy, 90)))[0]
    if len(active) == 0:
        return x
    return x[max(0, active[0] - 1) * frame : min(n, active[-1] + 2) * frame]


def _assign(rng: random.Random, speakers: list[str]) -> list[list[str]]:
    """Each speaker in APPEARANCES conversations, 2 to 4 speakers per conversation."""
    while True:
        slots: list[list[str]] = [[] for _ in range(N_RECORDINGS)]
        order = [s for s in speakers for _ in range(APPEARANCES)]
        rng.shuffle(order)
        ok = True
        for s in order:
            candidates = [i for i, r in enumerate(slots) if s not in r and len(r) < 4]
            if not candidates:
                ok = False
                break
            fewest = min(len(slots[i]) for i in candidates)
            slots[rng.choice([i for i in candidates if len(slots[i]) == fewest])].append(s)
        if ok and all(len(r) >= 2 for r in slots):
            rng.shuffle(slots)
            return slots


def _write_wav(path: Path, pcm: bytes) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(pcm)


def synthesise(source: Path, workdir: Path) -> list[dict[str, Any]]:
    """Render both subsets from a LibriSpeech ``test-clean`` directory.

    Writes ``media/<subset>/recNN.wav``, ``refs/<subset>/recNN.rttm`` and
    ``refs/libri_manifest.json`` (speakers and channel condition per conversation).
    """
    ffmpeg = _ffmpeg()
    rng = random.Random(SEED)
    noise_rng = np.random.default_rng(SEED)
    speakers = sorted(p.name for p in source.iterdir() if p.is_dir())
    utterances = {s: sorted((source / s).rglob("*.flac")) for s in speakers}
    for s in speakers:
        rng.shuffle(utterances[s])
    slots = _assign(rng, speakers)
    for subset in SUBSETS:
        media_dir(workdir, subset).mkdir(parents=True, exist_ok=True)
        refs_dir(workdir, subset).mkdir(parents=True, exist_ok=True)

    cursor = dict.fromkeys(speakers, 0)
    manifest: list[dict[str, Any]] = []
    for index, present in enumerate(slots):
        rec_id = f"rec{index:02d}"
        pools: dict[str, list[np.ndarray]] = {}
        for s in present:
            got: list[np.ndarray] = []
            duration = 0.0
            while duration < SECONDS_PER_APPEARANCE and cursor[s] < len(utterances[s]):
                x = trim(_load(ffmpeg, utterances[s][cursor[s]]))
                cursor[s] += 1
                got.append(x)
                duration += len(x) / SAMPLE_RATE
            pools[s] = got
        # Interleave: random speaker order, never the same speaker twice running
        # when avoidable. 30% of long utterances are split around a short
        # interjection from someone else.
        sequence: list[tuple[str, np.ndarray]] = []
        last: str | None = None
        while any(pools.values()):
            candidates = [s for s in present if pools[s] and s != last] or [
                s for s in present if pools[s]
            ]
            s = rng.choice(candidates)
            x = pools[s].pop()
            if len(x) > 8 * SAMPLE_RATE and rng.random() < 0.3:
                cut = rng.randint(int(1.2 * SAMPLE_RATE), int(3.0 * SAMPLE_RATE))
                sequence.append((s, x[:cut]))
                others = [o for o in present if o != s and pools[o]]
                if others:
                    o = rng.choice(others)
                    y = pools[o].pop()
                    k = rng.randint(int(0.7 * SAMPLE_RATE), int(1.8 * SAMPLE_RATE))
                    sequence.append((o, y[:k]))
                    if len(y) - k > 2 * SAMPLE_RATE:
                        pools[o].append(y[k:])
                sequence.append((s, x[cut:]))
            else:
                sequence.append((s, x))
            last = s
        # Timeline with gaps; 12% of boundaries overlap by 0.2 to 0.6 s.
        pos = int(0.5 * SAMPLE_RATE)
        segments: list[RefSegment] = []
        total = sum(len(x) for _, x in sequence) + len(sequence) * SAMPLE_RATE + SAMPLE_RATE
        mix = np.zeros(total, dtype=np.float32)
        for s, x in sequence:
            gain = 10 ** (rng.uniform(-3, 3) / 20)
            if segments and rng.random() < 0.12:
                pos -= int(rng.uniform(0.2, 0.6) * SAMPLE_RATE)
            else:
                pos += int(rng.uniform(0.15, 0.7) * SAMPLE_RATE)
            mix[pos : pos + len(x)] += x * gain
            segments.append((pos / SAMPLE_RATE, (pos + len(x)) / SAMPLE_RATE, s))
            pos += len(x)
        mix = mix[: pos + SAMPLE_RATE // 2]
        condition = rng.choice(["clean", "phone", "noisy"])
        manifest.append(
            {
                "id": rec_id,
                "speakers": present,
                "mixed_condition": condition,
                "duration": len(mix) / SAMPLE_RATE,
            }
        )
        rttm = format_rttm(rec_id, segments)
        for subset in SUBSETS:
            (refs_dir(workdir, subset) / f"{rec_id}.rttm").write_text(rttm)
            y = mix.copy()
            if subset == "libri_mixed" and condition != "clean":
                white = noise_rng.standard_normal(len(y)).astype(np.float32)
                noise = np.convolve(white, np.ones(8) / 8, mode="same")  # brown-ish room noise
                speech_rms = np.sqrt((y**2).mean())
                noise_rms = np.sqrt((noise**2).mean())
                snr_db = 12.0 if condition == "noisy" else 20.0
                y = y + noise * (speech_rms / noise_rms) * 10 ** (-snr_db / 20)
            y = np.clip(y, -1, 1)
            out = media_dir(workdir, subset) / f"{rec_id}.wav"
            pcm = (y * 32767).astype(np.int16).tobytes()
            if subset == "libri_mixed" and condition == "phone":
                # Telephone band, 300 to 3400 Hz at 8 kHz, back to 16 kHz.
                subprocess.run(
                    [ffmpeg, "-v", "error", "-y", "-f", "s16le", "-ar", str(SAMPLE_RATE),
                     "-ac", "1", "-i", "-",
                     "-af", "highpass=f=300,lowpass=f=3400,aresample=8000,aresample=16000",
                     "-ar", str(SAMPLE_RATE), "-ac", "1", str(out)],
                    input=pcm,
                    check=True,
                )
            else:
                _write_wav(out, pcm)
        print(rec_id, present, condition, f"{len(mix) / SAMPLE_RATE:.0f}s", flush=True)

    (workdir / "refs" / "libri_manifest.json").write_text(json.dumps(manifest, indent=1))
    return manifest
