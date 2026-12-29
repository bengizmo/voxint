"""On-disk formats of the speaker-eval harness: references, cached runs, layout.

Work directory layout (``--workdir``, default ``$VOXINT_SPEAKER_EVAL_DIR``)::

    media/<subset>/<recording>.wav     audio the model services read
    refs/<subset>/<recording>.rttm     reference speaker turns
    refs/<subset>/<recording>.uem      scored region (AMI only)
    runs/<tag>/<recording>.json        diarization + per-turn embeddings
    downloads/                         archives fetched by ``fetch-*``

A *tag* names one set of runs, for example ``ami`` or ``ami@upstream``; the
part before ``@`` is the subset whose references score it.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

WORKDIR_ENV = "VOXINT_SPEAKER_EVAL_DIR"

# Space id for run files written before the field existed (the analysis caches
# this harness was ported from). Runs written by ``run`` record the service's id.
LEGACY_EMBEDDING_SPACE = "titanet-large-v2"

RefSegment = tuple[float, float, str]
Uem = tuple[float, float]


@dataclass(frozen=True)
class Turn:
    """One diarization turn with its embedding, as ``diarization_turns`` stores it.

    The embedding is held as float32, the precision pgvector stores, so the
    replay sees the same vectors the database path does.
    """

    start_seconds: float
    end_seconds: float
    label: str
    overlap: bool
    overlap_seconds: float
    snr_db: float | None
    skip_reason: str | None
    embedding: np.ndarray | None
    embedding_space: str | None

    @property
    def duration(self) -> float:
        return self.end_seconds - self.start_seconds


@dataclass(frozen=True)
class RunRecord:
    recording: str
    turns: tuple[Turn, ...]
    num_speakers: int | None
    duration_seconds: float | None


def resolve_workdir(value: str | None) -> Path:
    raw = value or os.environ.get(WORKDIR_ENV)
    if not raw:
        raise SystemExit(f"no work directory: pass --workdir or set {WORKDIR_ENV}")
    return Path(raw).expanduser().resolve()


def subset_of(tag: str) -> str:
    return tag.split("@", 1)[0]


def runs_dir(workdir: Path, tag: str) -> Path:
    return workdir / "runs" / tag


def refs_dir(workdir: Path, subset: str) -> Path:
    return workdir / "refs" / subset


def media_dir(workdir: Path, subset: str) -> Path:
    return workdir / "media" / subset


def recordings(workdir: Path, tag: str) -> list[str]:
    """Recording ids with a cached run under ``tag``, in name order."""
    return sorted(p.stem for p in runs_dir(workdir, tag).glob("*.json"))


# ---------------------------------------------------------------- references


def parse_rttm(text: str) -> list[RefSegment]:
    """SPEAKER lines of an RTTM file as (start, end, speaker)."""
    segments: list[RefSegment] = []
    for line in text.splitlines():
        parts = line.split()
        if parts and parts[0] == "SPEAKER":
            start = float(parts[3])
            segments.append((start, start + float(parts[4]), parts[7]))
    return segments


def format_rttm(recording: str, segments: list[RefSegment]) -> str:
    return "".join(
        f"SPEAKER {recording} 1 {start:.3f} {end - start:.3f} <NA> <NA> {speaker} <NA> <NA>\n"
        for start, end, speaker in segments
    )


def parse_uem(text: str) -> Uem:
    """The first scored region of a UEM file (one region per AMI meeting)."""
    for line in text.splitlines():
        parts = line.split()
        if len(parts) >= 4:
            return float(parts[2]), float(parts[3])
    raise ValueError("UEM file has no region")


def load_reference(
    workdir: Path, subset: str, recording: str
) -> tuple[list[RefSegment], Uem | None]:
    base = refs_dir(workdir, subset)
    segments = parse_rttm((base / f"{recording}.rttm").read_text())
    uem_path = base / f"{recording}.uem"
    uem = parse_uem(uem_path.read_text()) if uem_path.exists() else None
    return segments, uem


# ---------------------------------------------------------------- runs


def turn_from_json(raw: dict[str, Any], default_space: str | None) -> Turn:
    vector = raw.get("embedding")
    embedding = None if vector is None else np.asarray(vector, dtype=np.float32)
    space = raw.get("embedding_space", default_space) if embedding is not None else None
    return Turn(
        start_seconds=float(raw["start_seconds"]),
        end_seconds=float(raw["end_seconds"]),
        label=str(raw["label"]),
        overlap=bool(raw.get("overlap", False)),
        overlap_seconds=float(raw.get("overlap_seconds", 0.0)),
        snr_db=None if raw.get("snr_db") is None else float(raw["snr_db"]),
        skip_reason=raw.get("skip_reason"),
        embedding=embedding,
        embedding_space=space,
    )


def run_from_json(recording: str, body: dict[str, Any]) -> RunRecord:
    default_space = body.get("embedding_space", LEGACY_EMBEDDING_SPACE)
    turns = tuple(turn_from_json(t, default_space) for t in body["turns"])
    return RunRecord(
        recording=recording,
        turns=turns,
        num_speakers=body.get("num_speakers"),
        duration_seconds=body.get("duration_seconds"),
    )


def load_run(workdir: Path, tag: str, recording: str) -> RunRecord:
    path = runs_dir(workdir, tag) / f"{recording}.json"
    return run_from_json(recording, json.loads(path.read_text()))


def hypothesis_segments(run: RunRecord) -> list[RefSegment]:
    return [(t.start_seconds, t.end_seconds, t.label) for t in run.turns]
