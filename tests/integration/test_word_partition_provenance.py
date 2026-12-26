"""Stored word timings and their placement provenance (#832).

The transcribe stage splits the whisper service's flat word list into segments
by each segment's ``word_count`` when the service sends it, and by time
(``bucket_words``) when it is older than #832. These tests drive the real stage
through the engine and read back what was stored: the per-segment words, the
``asr_word_partition`` stage metric, and, for inconsistent counts, the failed
attempt and the run error an operator sees.
"""

import dataclasses
import uuid
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from tests.fakes import FakeASR, FakeDiarizer, FakeEmbedder
from voxint.api.presentation import normalize_error
from voxint.clients.base import TranscriptionResult, TranscriptionSegment, TranscriptionWord
from voxint.db.models import (
    ArtifactKind,
    AudioArtifact,
    MediaItem,
    PipelineRun,
    RunStatus,
    Stage,
    StageRun,
    StageStatus,
    TranscriptSegment,
)
from voxint.domain_packs.base import load_default
from voxint.pipeline.engine import StageFailedError, StageFn, execute_run, submit
from voxint.pipeline.stages import transcribe
from voxint.pipeline.stages.context import StageContext


class _FixedASR:
    """Returns one prepared result, as the HTTP client would have parsed it."""

    def __init__(self, result: TranscriptionResult) -> None:
        self.result = result

    def transcribe(
        self,
        audio_path: Path,
        *,
        prompt_terms: tuple[str, ...] = (),
        reserved_terms: tuple[str, ...] = (),
    ) -> TranscriptionResult:
        return self.result


def _w(start: float, end: float, word: str) -> TranscriptionWord:
    return TranscriptionWord(start_seconds=start, end_seconds=end, word=word, confidence=0.9)


# Segment 1 starts before segment 0 ends; its first word "so" sits in the
# overlap, and the time placement gives it to segment 0 (the #832 bug).
OVERLAP = TranscriptionResult(
    segments=(
        TranscriptionSegment(20.0, 26.52, " we got there", word_count=3),
        TranscriptionSegment(26.06, 30.0, " so then what", word_count=3),
    ),
    language="en",
    words=(
        _w(20.0, 22.0, " we"),
        _w(22.0, 24.0, " got"),
        _w(24.0, 26.0, " there"),
        _w(26.06, 26.5, " so"),
        _w(26.6, 28.0, " then"),
        _w(28.0, 30.0, " what"),
    ),
)


def _without_counts(result: TranscriptionResult) -> TranscriptionResult:
    return dataclasses.replace(
        result,
        segments=tuple(dataclasses.replace(s, word_count=None) for s in result.segments),
    )


def _make_run(session_factory: sessionmaker[Session], name: str = "words") -> uuid.UUID:
    with session_factory() as session:
        media = MediaItem(source_path=f"/data/media/{name}.wav")
        session.add(media)
        session.flush()
        run = submit(session, media.id, domain_pack=load_default().to_mapping())
        session.flush()
        session.add(
            AudioArtifact(
                pipeline_run_id=run.id,
                kind=ArtifactKind.PREPROCESSED_AUDIO.value,
                path="runs/words/normalized.wav",
            )
        )
        run_id = run.id
        session.commit()
    return run_id


def _fns(tmp_path: Path, asr: object) -> dict[Stage, StageFn]:
    ctx = StageContext(
        asr=asr,  # type: ignore[arg-type]
        diarizer=FakeDiarizer(),
        embedder=FakeEmbedder(),
        llm=None,
        media_root=tmp_path,
    )
    fns: dict[Stage, StageFn] = {stage: (lambda s, r: None) for stage in Stage}
    fns[Stage.TRANSCRIBE] = lambda s, r: transcribe.run(ctx, s, r)
    return fns


def _stored_words(
    session_factory: sessionmaker[Session], run_id: uuid.UUID
) -> list[list[str] | None]:
    with session_factory() as session:
        rows = session.execute(
            select(TranscriptSegment)
            .where(TranscriptSegment.pipeline_run_id == run_id)
            .order_by(TranscriptSegment.segment_index)
        ).scalars()
        return [
            None if row.words is None else [w["word"] for w in row.words] for row in rows
        ]


def _transcribe_attempt(session_factory: sessionmaker[Session], run_id: uuid.UUID) -> StageRun:
    with session_factory() as session:
        row = session.execute(
            select(StageRun).where(
                StageRun.pipeline_run_id == run_id,
                StageRun.stage == Stage.TRANSCRIBE.value,
            )
        ).scalar_one()
        session.expunge(row)
        return row


def test_service_counts_store_each_segments_own_words(
    session_factory: sessionmaker[Session], tmp_path: Path
) -> None:
    run_id = _make_run(session_factory)
    final = execute_run(session_factory, run_id, _fns(tmp_path, _FixedASR(OVERLAP)))
    assert final.status is RunStatus.COMPLETED
    assert _stored_words(session_factory, run_id) == [
        [" we", " got", " there"],
        [" so", " then", " what"],
    ]
    attempt = _transcribe_attempt(session_factory, run_id)
    assert attempt.metrics == {"asr_word_partition": {"v": 1, "method": "service"}}


def test_older_service_keeps_the_time_placement(
    session_factory: sessionmaker[Session], tmp_path: Path
) -> None:
    run_id = _make_run(session_factory)
    execute_run(session_factory, run_id, _fns(tmp_path, _FixedASR(_without_counts(OVERLAP))))
    # Unchanged from before #832, misassignment included.
    assert _stored_words(session_factory, run_id) == [
        [" we", " got", " there", " so"],
        [" then", " what"],
    ]
    attempt = _transcribe_attempt(session_factory, run_id)
    assert attempt.metrics == {"asr_word_partition": {"v": 1, "method": "time_overlap"}}


def test_fake_service_with_and_without_counts_stores_the_same_words(
    session_factory: sessionmaker[Session], tmp_path: Path
) -> None:
    # Disjoint segments with every word inside its own segment: both methods
    # store identical rows, words and timings included.
    stored: list[list[object]] = []
    for word_counts in (True, False):
        run_id = _make_run(session_factory, f"words-{word_counts}")
        execute_run(session_factory, run_id, _fns(tmp_path, FakeASR(word_counts=word_counts)))
        with session_factory() as session:
            rows = session.execute(
                select(TranscriptSegment)
                .where(TranscriptSegment.pipeline_run_id == run_id)
                .order_by(TranscriptSegment.segment_index)
            ).scalars()
            stored.append([row.words for row in rows])
    assert stored[0] == stored[1]
    assert all(words for words in stored[0])


def test_run_without_word_timings_records_no_placement(
    session_factory: sessionmaker[Session], tmp_path: Path
) -> None:
    result = TranscriptionResult(
        segments=(TranscriptionSegment(0.0, 1.0, " mm", word_count=0),), language="en"
    )
    run_id = _make_run(session_factory)
    execute_run(session_factory, run_id, _fns(tmp_path, _FixedASR(result)))
    assert _stored_words(session_factory, run_id) == [None]
    assert _transcribe_attempt(session_factory, run_id).metrics is None


def test_inconsistent_counts_fail_the_stage_and_store_nothing(
    session_factory: sessionmaker[Session], tmp_path: Path
) -> None:
    broken = dataclasses.replace(
        OVERLAP,
        segments=(OVERLAP.segments[0], dataclasses.replace(OVERLAP.segments[1], word_count=2)),
    )
    run_id = _make_run(session_factory)
    try:
        execute_run(session_factory, run_id, _fns(tmp_path, _FixedASR(broken)))
    except StageFailedError as exc:
        assert exc.stage is Stage.TRANSCRIBE
    else:
        raise AssertionError("inconsistent word counts must fail the transcribe stage")

    assert _stored_words(session_factory, run_id) == []
    attempt = _transcribe_attempt(session_factory, run_id)
    assert attempt.status == StageStatus.FAILED.value
    assert attempt.metrics is None
    with session_factory() as session:
        run = session.get(PipelineRun, run_id)
        assert run is not None
        assert run.status == RunStatus.FAILED.value
        assert run.error is not None
        assert transcribe.WORD_COUNT_MISMATCH_MESSAGE in run.error
        assert "adding up to 5, but the response lists 6 words" in run.error
        shown = normalize_error(run.error)
    assert shown is not None
    assert shown.label == "transcription service sent inconsistent word timings"
