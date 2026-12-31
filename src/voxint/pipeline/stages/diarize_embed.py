"""Diarize + embed stage: turn ledger, per-window embeddings, segment labels.

Persists one ``diarization_turns`` row per turn — including skipped windows,
whose ``skip_reason`` stays auditable — and stamps each transcript segment
with the label that speaks longest inside it (:func:`line_label`). No Speaker
rows are created here:
identity is P4's matching problem, fed by these observations.
"""

import logging
import uuid
from bisect import bisect_left, bisect_right
from collections.abc import Sequence

from sqlalchemy import delete, select, update
from sqlalchemy.orm import Session

from voxint.clients.base import DiarizationTurn as TurnResult
from voxint.db.models import DiarizationTurn, TranscriptSegment
from voxint.pipeline.stages.context import StageContext, StageDataError, normalized_audio_path

logger = logging.getLogger(__name__)


def run(ctx: StageContext, session: Session, run_id: uuid.UUID) -> None:
    audio = normalized_audio_path(session, run_id, ctx.media_root)
    result = ctx.diarizer.diarize(
        audio,
        max_speakers=ctx.diarization_max_speakers,
        num_speakers=ctx.diarization_num_speakers,
    )
    turns = result.turns
    # Diagnostic for the #128 speaker-count hint: whether the constraint took
    # effect. On hard audio pyannote may still land below an exact count (it is
    # best-effort), so surfacing requested-vs-returned helps an operator see it.
    if ctx.diarization_max_speakers is not None or ctx.diarization_num_speakers is not None:
        logger.info(
            "run %s diarization speaker hint (max=%s num=%s); service reported %s",
            run_id,
            ctx.diarization_max_speakers,
            ctx.diarization_num_speakers,
            result.num_speakers,
        )

    session.execute(
        delete(DiarizationTurn).where(DiarizationTurn.pipeline_run_id == run_id)
    )
    session.execute(
        update(TranscriptSegment)
        .where(TranscriptSegment.pipeline_run_id == run_id)
        .values(diarization_label=None)
    )

    if not turns:
        return  # nothing spoke; segments keep NULL labels

    embedding = ctx.embedder.embed(
        audio, tuple((t.start_seconds, t.end_seconds) for t in turns)
    )
    if len(embedding.entries) != len(turns):
        # The HTTP client already enforces this per batch; fakes must too.
        raise StageDataError(
            f"run {run_id}: {len(embedding.entries)} embedding entries"
            f" for {len(turns)} turns"
        )

    for index, (turn, entry) in enumerate(zip(turns, embedding.entries, strict=True)):
        session.add(
            DiarizationTurn(
                pipeline_run_id=run_id,
                turn_index=index,
                start_seconds=turn.start_seconds,
                end_seconds=turn.end_seconds,
                label=turn.label,
                overlap=turn.overlap,
                overlap_seconds=turn.overlap_seconds,
                snr_db=entry.snr_db,
                skip_reason=entry.skip_reason,
                embedding=list(entry.embedding) if entry.embedding is not None else None,
                embedding_space=(
                    embedding.embedding_space if entry.embedding is not None else None
                ),
            )
        )

    segments = (
        session.execute(
            select(TranscriptSegment)
            .where(TranscriptSegment.pipeline_run_id == run_id)
            .order_by(TranscriptSegment.segment_index)
        )
        .scalars()
        .all()
    )
    labeler = LineLabeler(turns)
    for segment in segments:
        segment.diarization_label = labeler.label(segment.start_seconds, segment.end_seconds)


# Summed durations are compared at microsecond resolution, so two labels whose
# fragments add up to the same time tie exactly despite float addition.
_TIME_RESOLUTION = 1_000_000


def line_label(start: float, end: float, turns: Sequence[TurnResult]) -> str | None:
    """The label that speaks longest inside ``[start, end)``.

    Each label's turns are clipped to the line and unioned, so a voice that
    speaks in several short turns is credited with all of them, and a label's
    own overlapping turns are never counted twice. Ties go to the label whose
    first intersecting turn comes earliest in the ledger, which is stable
    across retries. A line no turn overlaps (touching a boundary is not
    overlap) gets None.

    One label per line is still a simplification: the turn ledger keeps every
    turn, and the word-level projection in ``adjudication/turns.py`` divides
    lines that hold several voices.
    """
    return LineLabeler(turns).label(start, end)


class LineLabeler:
    """:func:`line_label` over one turn ledger, indexed once for many lines.

    Turns are sorted by start with a running maximum of their ends, so each
    line visits only the turns that can reach it, as ``_TurnLookup`` does for
    words. The ledger index used for ties is the turn's position in ``turns``.
    """

    def __init__(self, turns: Sequence[TurnResult]) -> None:
        self._order = sorted(range(len(turns)), key=lambda i: turns[i].start_seconds)
        self._turns = turns
        self._starts = [turns[i].start_seconds for i in self._order]
        self._ends: list[float] = []
        maximum = float("-inf")
        for i in self._order:
            maximum = max(maximum, turns[i].end_seconds)
            self._ends.append(maximum)

    def label(self, start: float, end: float) -> str | None:
        lo = bisect_right(self._ends, start)
        hi = bisect_left(self._starts, end)
        spans: dict[str, list[tuple[float, float]]] = {}
        first: dict[str, int] = {}
        for position in range(lo, hi):
            index = self._order[position]
            turn = self._turns[index]
            a, b = max(start, turn.start_seconds), min(end, turn.end_seconds)
            if b <= a:
                continue
            spans.setdefault(turn.label, []).append((a, b))
            first[turn.label] = min(first.get(turn.label, index), index)
        best: str | None = None
        best_key: tuple[int, int] | None = None
        for label, intervals in spans.items():
            ordered = sorted(intervals)
            total = 0.0
            run_lo, run_hi = ordered[0]
            for a, b in ordered[1:]:
                if a > run_hi:
                    total += run_hi - run_lo
                    run_lo, run_hi = a, b
                else:
                    run_hi = max(run_hi, b)
            total += run_hi - run_lo
            # Larger time first, then the earlier first turn.
            key = (-round(total * _TIME_RESOLUTION), first[label])
            if best_key is None or key < best_key:
                best, best_key = label, key
        return best
