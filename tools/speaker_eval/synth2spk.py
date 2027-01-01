"""Synthesise two-speaker conversations from LibriSpeech dev-clean (#935).

A held-out check for automatic per-speaker lines: each conversation has two
speakers who take turns, often with a short pause, so one Whisper line can
hold both voices. Turns are whole utterances, so every reference turn carries
its exact words: ``refs/<subset>/<rec>.rttm`` holds the turns and
``<rec>.words.json`` the same turns with their transcripts, as SegLST rows
(``session_id``, ``speaker``, ``start_time``, ``end_time``, ``words``).

About a third of the turns are followed by a short reply (an utterance of at
most ``REPLY_WORDS`` words) from the other speaker, after which the first
speaker goes on. A tenth of the speaker changes overlap by 0.1 to 0.3 s.
Utterances are trimmed of leading and trailing silence and levelled to one
loudness. Speakers come from dev-clean, not the test-clean set the matching
harness uses. The generator is seeded: one release gives one set.
"""

from __future__ import annotations

import json
import random
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from tools.speaker_eval.data import RefSegment, format_rttm, media_dir, refs_dir
from tools.speaker_eval.synth import SAMPLE_RATE, _ffmpeg, _load, _write_wav, trim

SUBSET = "libri2spk"
SEED = 20270101
N_CONVERSATIONS = 24
SECONDS_PER_CONVERSATION = 180.0
REPLY_WORDS = 6
MIN_REPLIES = 4  # short utterances a speaker needs to take part
REPLY_SHARE = 0.35
OVERLAP_SHARE = 0.10
TARGET_RMS = 0.05


@dataclass(frozen=True)
class Utterance:
    speaker: str
    path: Path
    words: str

    @property
    def short(self) -> bool:
        return len(self.words.split()) <= REPLY_WORDS


def read_utterances(source: Path) -> dict[str, list[Utterance]]:
    """Every utterance of a LibriSpeech split, by speaker, in file order."""
    out: dict[str, list[Utterance]] = {}
    for trans in sorted(source.glob("*/*/*.trans.txt")):
        speaker = trans.parent.parent.name
        for line in trans.read_text().splitlines():
            utt, _, words = line.partition(" ")
            if words:
                out.setdefault(speaker, []).append(
                    Utterance(speaker, trans.parent / f"{utt}.flac", words)
                )
    return out


def pair_speakers(rng: random.Random, speakers: list[str]) -> list[tuple[str, str]]:
    """``N_CONVERSATIONS`` distinct pairs, each speaker in about as many as the next."""
    if len(speakers) * (len(speakers) - 1) // 2 < N_CONVERSATIONS:
        raise ValueError(
            f"{len(speakers)} speakers give fewer than {N_CONVERSATIONS} distinct pairs"
        )
    pairs: list[tuple[str, str]] = []
    seen: set[frozenset[str]] = set()
    while len(pairs) < N_CONVERSATIONS:
        order = speakers[:]
        rng.shuffle(order)
        for a, b in zip(order[::2], order[1::2], strict=False):
            key = frozenset((a, b))
            if key not in seen and len(pairs) < N_CONVERSATIONS:
                seen.add(key)
                pairs.append((a, b))
    return pairs


def script(
    rng: random.Random,
    pair: tuple[str, str],
    long_pool: dict[str, list[Utterance]],
    short_pool: dict[str, list[Utterance]],
    seconds_of: Callable[[Utterance], float],
) -> list[Utterance]:
    """The order of utterances in one conversation."""
    out: list[Utterance] = []
    total = 0.0
    turn = rng.randrange(2)
    while total < SECONDS_PER_CONVERSATION:
        speaker, other = pair[turn], pair[1 - turn]
        if not long_pool[speaker]:
            break
        for _ in range(rng.choice((1, 1, 2))):
            if long_pool[speaker]:
                out.append(long_pool[speaker].pop())
                total += seconds_of(out[-1])
        if short_pool[other] and long_pool[speaker] and rng.random() < REPLY_SHARE:
            out.append(short_pool[other].pop())
            out.append(long_pool[speaker].pop())
            total += seconds_of(out[-2]) + seconds_of(out[-1])
        turn = 1 - turn
    return out


def synthesise_two_speaker(source: Path, workdir: Path) -> list[dict[str, object]]:
    """Write ``media/libri2spk/convNN.wav`` with its RTTM and SegLST words."""
    ffmpeg = _ffmpeg()
    rng = random.Random(SEED)
    by_speaker = read_utterances(source)
    speakers = sorted(
        s for s, utts in by_speaker.items() if sum(u.short for u in utts) >= MIN_REPLIES
    )
    long_pool: dict[str, list[Utterance]] = {}
    short_pool: dict[str, list[Utterance]] = {}
    for s in speakers:
        utts = by_speaker[s][:]
        rng.shuffle(utts)
        long_pool[s] = [u for u in utts if not u.short]
        short_pool[s] = [u for u in utts if u.short]
    media, refs = media_dir(workdir, SUBSET), refs_dir(workdir, SUBSET)
    media.mkdir(parents=True, exist_ok=True)
    refs.mkdir(parents=True, exist_ok=True)

    audio: dict[Path, np.ndarray] = {}

    def load(u: Utterance) -> np.ndarray:
        if u.path not in audio:
            x = trim(_load(ffmpeg, u.path))
            rms = float(np.sqrt((x**2).mean())) or 1.0
            audio[u.path] = x * (TARGET_RMS / rms)
        return audio[u.path]

    def seconds_of(u: Utterance) -> float:
        return len(load(u)) / SAMPLE_RATE

    manifest: list[dict[str, object]] = []
    for index, pair in enumerate(pair_speakers(rng, speakers)):
        rec = f"conv{index:02d}"
        order = script(rng, pair, long_pool, short_pool, seconds_of)
        pos = int(0.5 * SAMPLE_RATE)
        segments: list[RefSegment] = []
        rows: list[dict[str, object]] = []
        pieces: list[tuple[int, np.ndarray]] = []
        previous: str | None = None
        for u in order:
            x = load(u)
            if previous is not None and previous != u.speaker and rng.random() < OVERLAP_SHARE:
                pos -= int(rng.uniform(0.1, 0.3) * SAMPLE_RATE)
            elif previous is not None and previous != u.speaker:
                pos += int(rng.uniform(0.05, 0.4) * SAMPLE_RATE)
            elif previous is not None:
                pos += int(rng.uniform(0.2, 0.6) * SAMPLE_RATE)
            pieces.append((pos, x))
            start, end = pos / SAMPLE_RATE, (pos + len(x)) / SAMPLE_RATE
            segments.append((start, end, u.speaker))
            rows.append(
                {
                    "session_id": rec,
                    "speaker": u.speaker,
                    "start_time": round(start, 3),
                    "end_time": round(end, 3),
                    "words": u.words,
                }
            )
            pos += len(x)
            previous = u.speaker
        mix = np.zeros(pos + SAMPLE_RATE // 2, dtype=np.float32)
        for at, x in pieces:
            mix[at : at + len(x)] += x
        pcm = (np.clip(mix, -1, 1) * 32767).astype(np.int16).tobytes()
        _write_wav(media / f"{rec}.wav", pcm)
        (refs / f"{rec}.rttm").write_text(format_rttm(rec, segments))
        (refs / f"{rec}.words.json").write_text(json.dumps(rows))
        manifest.append({"id": rec, "speakers": list(pair), "duration": len(mix) / SAMPLE_RATE})
        print(rec, pair, f"{len(mix) / SAMPLE_RATE:.0f}s", f"{len(order)} turns", flush=True)
    (workdir / "refs" / f"{SUBSET}_manifest.json").write_text(json.dumps(manifest, indent=1))
    return manifest
