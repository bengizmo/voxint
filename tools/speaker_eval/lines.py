"""Line and word speaker attribution against the reference (slice 8).

``transcribe`` sends each recording through a whisper service with the
production client and stores the segments with their words, split per segment
the way the transcribe stage splits them. ``lines`` then joins those
transcripts with a cached diarization run and scores, per meeting:

* **Line speaker.** The share of lines (and of line time) whose label maps to
  a reference speaker who talks longest inside the line, under the shipped
  rule (:func:`line_label`, the label with the most total time) and the old
  one (the single longest turn). Labels map to reference speakers by the
  optimal one-to-one assignment the DER scorer uses. Tied reference leaders
  all count as correct; lines with no reference speech are counted apart.
* **Words.** Each word's speaker comes from the production projection
  (:func:`project_turns` on an unruled run). A word is wrong when its label
  does not map to a reference speaker talking longest inside it. ``clean``
  words are those with a single reference speaker within the collar either
  side, so whisper's timing slop at a handover does not count against the
  rule.
* **Uncertain words.** For each reason the share of words flagged, the error
  rate among flagged and unflagged words, and how many of the wrong words the
  flags catch. ``--grid`` sweeps the two thresholds.

Transcripts live in ``transcripts/<subset>/<recording>.json``: they depend
only on the audio, so one transcript serves every diarization tag.
"""

from __future__ import annotations

import json
import time
import uuid
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from unittest.mock import patch

from tools.speaker_eval.data import RefSegment, Uem, media_dir
from tools.speaker_eval.scoring import der

from voxint.adjudication.attribution import Emission
from voxint.adjudication.transcript import TranscriptText
from voxint.adjudication.turns import (
    SpeakerDoubt,
    SpeakerTurn,
    TurnPiece,
    _TurnLookup,
    _Unit,
    project_turns,
    speaker_doubt,
)
from voxint.adjudication.voice_names import VoiceNames
from voxint.clients.asr import HttpASRClient
from voxint.clients.base import DiarizationTurn as TurnResult
from voxint.db.models import TranscriptSegment
from voxint.pipeline.stages.diarize_embed import line_label
from voxint.pipeline.stages.transcribe import _word_payload, partition_words

ASR_URL_ENV = "VOXINT_SPEAKER_EVAL_ASR_URL"
MATERIAL_SECONDS = 10.0


def transcripts_dir(workdir: Path, subset: str) -> Path:
    return workdir / "transcripts" / subset


def transcribe_subset(
    *, workdir: Path, media_root: Path, subset: str, asr_url: str, timeout_seconds: float
) -> int:
    """Write one transcript per WAV not already done; returns the count."""
    out_dir = transcripts_dir(workdir, subset)
    out_dir.mkdir(parents=True, exist_ok=True)
    wavs = sorted(media_dir(workdir, subset).glob("*.wav"))
    if not wavs:
        raise SystemExit(f"no WAV files under {media_dir(workdir, subset)}")
    client = HttpASRClient(asr_url, media_root, timeout_seconds)
    done = 0
    try:
        for wav in wavs:
            dest = out_dir / f"{wav.stem}.json"
            if dest.exists():
                continue
            t0 = time.monotonic()
            result = client.transcribe(wav.resolve())
            buckets, method = partition_words(result.segments, result.words)
            body = {
                "recording": wav.stem,
                "language": result.language,
                "partition": method,
                "segments": [
                    {
                        "start_seconds": seg.start_seconds,
                        "end_seconds": seg.end_seconds,
                        "text": seg.text,
                        "words": _word_payload(words),
                    }
                    for seg, words in zip(result.segments, buckets, strict=True)
                ],
            }
            part = dest.with_name(dest.name + ".part")
            part.write_text(json.dumps(body))
            part.replace(dest)
            done += 1
            print(
                f"{wav.stem}: segments={len(result.segments)} words={len(result.words)} "
                f"transcribe={time.monotonic() - t0:.0f}s",
                flush=True,
            )
    finally:
        client.close()
    return done


def load_transcript(workdir: Path, subset: str, recording: str) -> list[dict[str, Any]] | None:
    path = transcripts_dir(workdir, subset) / f"{recording}.json"
    if not path.exists():
        return None
    segments: list[dict[str, Any]] = json.loads(path.read_text())["segments"]
    return segments


# ---------------------------------------------------------------- rules


def legacy_line_label(start: float, end: float, turns: Sequence[TurnResult]) -> str | None:
    """The rule before slice 8: the single turn with the longest overlap."""
    best_label: str | None = None
    best_overlap = 0.0
    for turn in turns:
        overlap = min(end, turn.end_seconds) - max(start, turn.start_seconds)
        if overlap > best_overlap:
            best_overlap = overlap
            best_label = turn.label
    return best_label


@dataclass(frozen=True)
class _Span:
    turn_index: int
    start_seconds: float
    end_seconds: float
    label: str


def _speaker_time(reference: Sequence[RefSegment], start: float, end: float) -> dict[str, float]:
    spans: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for lo, hi, speaker in reference:
        a, b = max(lo, start), min(hi, end)
        if b > a:
            spans[speaker].append((a, b))
    out: dict[str, float] = {}
    for speaker, intervals in spans.items():
        total, cur = 0.0, None
        for a, b in sorted(intervals):
            if cur is None or a > cur[1]:
                if cur is not None:
                    total += cur[1] - cur[0]
                cur = (a, b)
            else:
                cur = (cur[0], max(cur[1], b))
        if cur is not None:
            total += cur[1] - cur[0]
        out[speaker] = total
    return out


def _leaders(times: dict[str, float]) -> set[str]:
    if not times:
        return set()
    top = max(times.values())
    return {s for s, t in times.items() if top - t < 1e-6}


def _inside(uem: Uem | None, start: float, end: float) -> bool:
    if uem is None:
        return True
    mid = (start + end) / 2
    return uem[0] <= mid < uem[1]


# ---------------------------------------------------------------- scoring


@dataclass
class LineScore:
    lines: int = 0
    no_reference: int = 0
    correct_new: int = 0
    correct_old: int = 0
    seconds: float = 0.0
    seconds_new: float = 0.0
    seconds_old: float = 0.0
    changed: int = 0
    changed_new_right: int = 0
    changed_old_right: int = 0
    # Labels with 10 s or more of turns that own at least one line under each
    # rule, and those that own a line under the old rule only.
    material_labels: int = 0
    material_with_lines_new: int = 0
    material_with_lines_old: int = 0
    material_lost: int = 0

    def add(self, other: LineScore) -> None:
        for name in self.__dataclass_fields__:
            setattr(self, name, getattr(self, name) + getattr(other, name))


@dataclass
class WordRow:
    """One scored word: whether its speaker is wrong, and its doubt features."""

    clean: bool
    wrong: bool
    rule: str
    inferred: bool
    unsupported: bool
    covering: list[_Span] = field(default_factory=list)
    start: float = 0.0
    end: float = 0.0
    label_differs_by_union: bool = False
    # A reference speaker talks inside the word, so wrong/right means something.
    scorable: bool = True
    # No turn covers the word and none covers its line either (no doubt shown).
    quiet_line: bool = False


def score_recording(
    turns: Sequence[TurnResult],
    segments: list[dict[str, Any]],
    reference: Sequence[RefSegment],
    uem: Uem | None,
    *,
    collar: float,
) -> tuple[LineScore, list[WordRow]]:
    hyp = [(t.start_seconds, t.end_seconds, t.label) for t in turns]
    mapping = der(reference, hyp, uem).mapping
    score = LineScore()
    run_id = uuid.uuid4()
    owned_new: set[str] = set()
    owned_old: set[str] = set()
    talk: dict[str, float] = defaultdict(float)
    for t in turns:
        talk[t.label] += t.end_seconds - t.start_seconds
    emissions: list[Emission] = []
    for index, raw in enumerate(segments):
        start, end = float(raw["start_seconds"]), float(raw["end_seconds"])
        new = line_label(start, end, turns)
        legacy = legacy_line_label(start, end, turns)
        owned_new.update([new] if new else [])
        owned_old.update([legacy] if legacy else [])
        if _inside(uem, start, end) and end > start:
            leaders = _leaders(_speaker_time(reference, start, end))
            if not leaders:
                score.no_reference += 1
            else:
                old = legacy
                right_new = mapping.get(new or "") in leaders
                right_old = mapping.get(old or "") in leaders
                score.lines += 1
                score.seconds += end - start
                score.correct_new += right_new
                score.correct_old += right_old
                score.seconds_new += (end - start) * right_new
                score.seconds_old += (end - start) * right_old
                if new != old:
                    score.changed += 1
                    score.changed_new_right += right_new
                    score.changed_old_right += right_old
        seg = TranscriptSegment(
            id=uuid.uuid4(),
            pipeline_run_id=run_id,
            segment_index=index,
            start_seconds=start,
            end_seconds=end,
            raw_text=raw["text"],
            enhanced_text=None,
            diarization_label=new,
            words=raw["words"] or None,
        )
        emissions.append(Emission(seg, None, None, None, None, None, None, VoiceNames()))
    material = {label for label, secs in talk.items() if secs >= MATERIAL_SECONDS}
    score.material_labels = len(material)
    score.material_with_lines_new = len(material & owned_new)
    score.material_with_lines_old = len(material & owned_old)
    score.material_lost = len((material & owned_old) - owned_new)
    spans = [
        _Span(i, t.start_seconds, t.end_seconds, t.label) for i, t in enumerate(turns)
    ]
    lookup = _TurnLookup(spans)
    shipped = _word_pieces(project_turns(emissions, spans, {}, text=TranscriptText.RAW))
    # The same projection with each word's speaker from its labels' unioned
    # time: every downstream step (bracket inference included) runs again.
    with patch.object(_TurnLookup, "label", _union_label):
        unioned = _word_pieces(project_turns(emissions, spans, {}, text=TranscriptText.RAW))
    rows: list[WordRow] = []
    for (label, piece), (union_label, _) in zip(shipped, unioned, strict=True):
        if not _inside(uem, piece.start_seconds, piece.end_seconds):
            continue
        start, end = piece.start_seconds, piece.end_seconds
        mid_lo, mid_hi = (start, end) if end > start else (start - 0.01, start + 0.01)
        leaders = _leaders(_speaker_time(reference, mid_lo, mid_hi))
        around = _speaker_time(reference, start - collar, end + collar)
        covering = lookup.covering(_Unit(start, end, piece.text, 0, 1))
        rows.append(
            WordRow(
                clean=len(around) == 1,
                wrong=bool(leaders) and mapping.get(label or "") not in leaders,
                rule=piece.rule.value,
                inferred=piece.doubt is SpeakerDoubt.INFERRED,
                unsupported=piece.doubt is SpeakerDoubt.UNSUPPORTED,
                covering=list(covering),  # type: ignore[arg-type]
                start=start,
                end=end,
                label_differs_by_union=label != union_label,
                scorable=bool(leaders),
                quiet_line=piece.doubt is None and not covering,
            )
        )
    return score, rows


def _word_pieces(turns: Iterable[SpeakerTurn]) -> list[tuple[str | None, TurnPiece]]:
    return [
        (turn.identity_key[1] if turn.identity_key[0] == "label" else None, piece)
        for turn in turns
        for piece in turn.pieces
        if piece.timed
    ]


def _union_label(
    self: _TurnLookup, unit: _Unit, covering: Sequence[Any] | None = None
) -> str | None:
    found = self.covering(unit) if covering is None else covering
    if unit.end <= unit.start or not found:
        return _ORIGINAL_LABEL(self, unit, found)
    # line_label breaks ties by position, so pass the turns in ledger order.
    ordered = sorted(found, key=lambda t: t.turn_index)
    return line_label(
        unit.start, unit.end, [TurnResult(t.start_seconds, t.end_seconds, t.label) for t in ordered]
    )


_ORIGINAL_LABEL = _TurnLookup.label


def doubt_of(row: WordRow, overlap_share: float, handoff_margin: float) -> SpeakerDoubt | None:
    if row.quiet_line:
        return None
    if row.inferred:
        return SpeakerDoubt.INFERRED
    if row.unsupported:
        return SpeakerDoubt.UNSUPPORTED
    return speaker_doubt(
        row.start,
        row.end,
        row.covering,
        lambda label: ("label", label),
        overlap_share=overlap_share,
        handoff_margin=handoff_margin,
    )


def flag_summary(
    rows: Iterable[WordRow], overlap_share: float, handoff_margin: float, shown: set[SpeakerDoubt]
) -> dict[str, Any]:
    every = list(rows)
    by_reason: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
    flagged_all = 0
    flagged = flagged_wrong = wrong = 0
    for row in every:
        reason = doubt_of(row, overlap_share, handoff_margin)
        if reason is not None:
            by_reason[reason.value][0] += 1
            by_reason[reason.value][1] += row.wrong
            by_reason[reason.value][2] += not row.scorable
        if reason in shown:
            flagged_all += 1
        if not row.scorable:
            continue
        wrong += row.wrong
        if reason in shown:
            flagged += 1
            flagged_wrong += row.wrong
    rows = [r for r in every if r.scorable]
    n = len(rows)
    unflagged = n - flagged
    return {
        # Flag share counts every word the editor shows; error figures count
        # only words a reference speaker talks in.
        "all_words": len(every),
        "words": n,
        "wrong": wrong,
        "error_rate": wrong / n if n else 0.0,
        "flagged_share": flagged_all / len(every) if every else 0.0,
        "flagged_error_rate": flagged_wrong / flagged if flagged else 0.0,
        "unflagged_error_rate": (wrong - flagged_wrong) / unflagged if unflagged else 0.0,
        "recall": flagged_wrong / wrong if wrong else 0.0,
        "caught_per_100_flags": 100 * flagged_wrong / flagged if flagged else 0.0,
        "by_reason": {
            k: {"words": v[0], "wrong": v[1], "no_reference": v[2]}
            for k, v in sorted(by_reason.items())
        },
    }
