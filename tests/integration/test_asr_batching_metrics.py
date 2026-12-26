"""ASR batch provenance (#838) on the transcribe attempt's StageRun.metrics.

The whisper service reports how its batched decode ran (requested vs used
batch size, and an out-of-memory retry). The transcribe stage records it, and
the engine stores it on the attempt that completed, in the same transaction.
A failed attempt stores nothing.
"""

import uuid
from pathlib import Path

import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from tests.fakes import FakeASR, FakeDiarizer, FakeEmbedder
from voxint.clients.base import TranscriptionBatching
from voxint.db.models import (
    ArtifactKind,
    AudioArtifact,
    MediaItem,
    PipelineRun,
    RunStatus,
    Stage,
    StageRun,
    StageStatus,
)
from voxint.domain_packs.base import load_default
from voxint.pipeline.engine import StageFailedError, StageFn, execute_run, submit
from voxint.pipeline.stage_metrics import record_stage_metric
from voxint.pipeline.stages import transcribe
from voxint.pipeline.stages.context import StageContext
from voxint.pipeline.transitions import cas_update_run, snapshot

RETRIED = TranscriptionBatching(
    batch_size_requested=16,
    batch_size_used=8,
    attempts=2,
    first_attempt_error="CUDA failed with error out of memory",
    first_attempt_wall_seconds=41.25,
)


def _make_run(session_factory: sessionmaker[Session]) -> uuid.UUID:
    with session_factory() as session:
        media = MediaItem(source_path="/data/media/batching.wav")
        session.add(media)
        session.flush()
        run = submit(session, media.id, domain_pack=load_default().to_mapping())
        session.flush()
        # transcribe locates its input through this artifact; FakeASR ignores
        # the path, so the file need not exist.
        session.add(
            AudioArtifact(
                pipeline_run_id=run.id,
                kind=ArtifactKind.PREPROCESSED_AUDIO.value,
                path="runs/batching/normalized.wav",
            )
        )
        run_id = run.id
        session.commit()
    return run_id


def _fns(
    tmp_path: Path, asr: FakeASR, *, prompt_terms: tuple[str, ...] = ()
) -> dict[Stage, StageFn]:
    ctx = StageContext(
        asr=asr,
        diarizer=FakeDiarizer(),
        embedder=FakeEmbedder(),
        llm=None,
        media_root=tmp_path,
        vocabulary=prompt_terms,
    )
    fns: dict[Stage, StageFn] = {stage: (lambda s, r: None) for stage in Stage}
    fns[Stage.TRANSCRIBE] = lambda s, r: transcribe.run(ctx, s, r)
    return fns


def _transcribe_attempts(
    session_factory: sessionmaker[Session], run_id: uuid.UUID
) -> dict[int, StageRun]:
    with session_factory() as session:
        rows = session.execute(
            select(StageRun).where(
                StageRun.pipeline_run_id == run_id,
                StageRun.stage == Stage.TRANSCRIBE.value,
            )
        ).scalars()
        attempts = {row.attempt: row for row in rows}
        for row in attempts.values():
            session.expunge(row)
    return attempts


def test_retried_decode_is_stored_on_the_completed_attempt(
    session_factory: sessionmaker[Session], tmp_path: Path
) -> None:
    run_id = _make_run(session_factory)
    final = execute_run(
        session_factory, run_id, _fns(tmp_path, FakeASR(batching=RETRIED), prompt_terms=("Ada",))
    )
    assert final.status is RunStatus.COMPLETED

    attempts = _transcribe_attempts(session_factory, run_id)
    assert list(attempts) == [1]
    assert attempts[1].status == StageStatus.COMPLETED.value
    assert attempts[1].metrics == {
        "asr_batching": {
            "v": 1,
            "batch_size_requested": 16,
            "batch_size_used": 8,
            "attempts": 2,
            "first_attempt_error": "CUDA failed with error out of memory",
            "first_attempt_wall_seconds": 41.25,
        },
        "asr_word_partition": {"v": 1, "method": "service"},
    }
    # The decode still stamps its prompt as before.
    with session_factory() as session:
        run = session.get(PipelineRun, run_id)
        assert run is not None
        assert run.initial_prompt == "Ada"


def test_first_attempt_decode_records_its_batch(
    session_factory: sessionmaker[Session], tmp_path: Path
) -> None:
    run_id = _make_run(session_factory)
    asr = FakeASR(batching=TranscriptionBatching(16, 16))
    execute_run(session_factory, run_id, _fns(tmp_path, asr))
    attempts = _transcribe_attempts(session_factory, run_id)
    assert attempts[1].metrics == {
        "asr_batching": {
            "v": 1,
            "batch_size_requested": 16,
            "batch_size_used": 16,
            "attempts": 1,
        },
        "asr_word_partition": {"v": 1, "method": "service"},
    }


def test_service_without_batching_records_nothing(
    session_factory: sessionmaker[Session], tmp_path: Path
) -> None:
    # An older service, or the non-VAD decode: no asr_batching key. The word
    # placement (#832) is recorded either way.
    run_id = _make_run(session_factory)
    execute_run(session_factory, run_id, _fns(tmp_path, FakeASR()))
    attempts = _transcribe_attempts(session_factory, run_id)
    assert attempts[1].metrics == {"asr_word_partition": {"v": 1, "method": "service"}}


def test_failed_attempt_discards_recorded_metrics(
    session_factory: sessionmaker[Session], tmp_path: Path
) -> None:
    """Metrics recorded before a stage body fails describe a rolled-back result:
    the failed attempt stores none, and the retried attempt stores its own."""
    run_id = _make_run(session_factory)
    calls = {"n": 0}
    good = _fns(tmp_path, FakeASR(batching=TranscriptionBatching(16, 16)))

    def flaky(session: Session, rid: uuid.UUID) -> None:
        calls["n"] += 1
        if calls["n"] == 1:
            record_stage_metric(session, "asr_batching", RETRIED.as_metrics())
            raise RuntimeError("ASR service unavailable")
        good[Stage.TRANSCRIBE](session, rid)

    fns = dict(good)
    fns[Stage.TRANSCRIBE] = flaky
    with pytest.raises(StageFailedError):
        execute_run(session_factory, run_id, fns)
    with session_factory() as session:
        run = session.get(PipelineRun, run_id)
        assert run is not None
        cas_update_run(
            session, snapshot(run), status=RunStatus.QUEUED, current_stage=Stage.TRANSCRIBE
        )
        session.commit()
    assert execute_run(session_factory, run_id, fns).status is RunStatus.COMPLETED

    attempts = _transcribe_attempts(session_factory, run_id)
    assert attempts[1].status == StageStatus.FAILED.value
    assert attempts[1].metrics is None
    assert attempts[2].status == StageStatus.COMPLETED.value
    assert attempts[2].metrics == {
        "asr_batching": {
            "v": 1,
            "batch_size_requested": 16,
            "batch_size_used": 16,
            "attempts": 1,
        },
        "asr_word_partition": {"v": 1, "method": "service"},
    }


def test_recorded_metrics_never_replace_the_identity_stamp(
    session_factory: sessionmaker[Session],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The engine's merge is additive: a key a stage put on the session (here
    smuggled past record_stage_metric's guard) cannot clobber model_identity."""
    from voxint.pipeline import engine

    identity = {"v": 1, "observed_before_attempt": True, "asr": {"reachable": False}}
    monkeypatch.setattr(
        engine,
        "_observe_stage_identity",
        lambda settings, stage: identity if stage is Stage.TRANSCRIBE else None,
    )
    run_id = _make_run(session_factory)
    good = _fns(tmp_path, FakeASR(batching=TranscriptionBatching(16, 16)))

    def clobbering(session: Session, rid: uuid.UUID) -> None:
        good[Stage.TRANSCRIBE](session, rid)
        session.info["voxint.stage_metrics"]["model_identity"] = {"forged": True}

    fns = dict(good)
    fns[Stage.TRANSCRIBE] = clobbering
    execute_run(session_factory, run_id, fns)
    attempts = _transcribe_attempts(session_factory, run_id)
    assert attempts[1].metrics is not None
    assert attempts[1].metrics["model_identity"] == identity
    assert attempts[1].metrics["asr_batching"]["attempts"] == 1


def test_returned_and_recorded_metrics_compose(
    session_factory: sessionmaker[Session], tmp_path: Path
) -> None:
    """The two stage-metrics channels compose (merge of #769 and #838): metrics a
    stage returns are stored as on #769, metrics it records on the session are
    stored beside them, and a recorded key never replaces a returned one."""
    run_id = _make_run(session_factory)
    good = _fns(tmp_path, FakeASR(batching=TranscriptionBatching(16, 16)))

    def both(session: Session, rid: uuid.UUID) -> dict[str, object]:
        good[Stage.TRANSCRIBE](session, rid)
        return {"returned": {"v": 1}, "asr_batching": {"from": "return"}}

    fns = dict(good)
    fns[Stage.TRANSCRIBE] = both
    assert execute_run(session_factory, run_id, fns).status is RunStatus.COMPLETED
    attempts = _transcribe_attempts(session_factory, run_id)
    assert attempts[1].metrics == {
        "returned": {"v": 1},
        "asr_batching": {"from": "return"},
        "asr_word_partition": {"v": 1, "method": "service"},
    }


def test_recorded_metrics_land_beside_returned_ones(
    session_factory: sessionmaker[Session], tmp_path: Path
) -> None:
    run_id = _make_run(session_factory)
    good = _fns(tmp_path, FakeASR(batching=TranscriptionBatching(16, 16)))

    def beside(session: Session, rid: uuid.UUID) -> dict[str, object]:
        good[Stage.TRANSCRIBE](session, rid)
        return {"returned": {"v": 1}}

    fns = dict(good)
    fns[Stage.TRANSCRIBE] = beside
    assert execute_run(session_factory, run_id, fns).status is RunStatus.COMPLETED
    attempts = _transcribe_attempts(session_factory, run_id)
    assert attempts[1].metrics == {
        "returned": {"v": 1},
        "asr_batching": {
            "v": 1,
            "batch_size_requested": 16,
            "batch_size_used": 16,
            "attempts": 1,
        },
        "asr_word_partition": {"v": 1, "method": "service"},
    }
