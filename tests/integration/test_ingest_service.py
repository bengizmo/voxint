"""The shared DB-only submission + requeue service (voxint.ingest.service).

Exercised against real Postgres — the service owns no broker, so these tests
never touch Redis; the caller's lazy publish is out of scope here.
"""

import threading
import time
import uuid
from pathlib import Path

import pytest
import yaml
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from voxint.app_settings import get_or_create
from voxint.config import Settings
from voxint.db.models import (
    STAGE_ORDER,
    MediaFolder,
    MediaItem,
    PipelineRun,
    RunStatus,
    Stage,
)
from voxint.domain_packs.base import DomainPackError
from voxint.ingest import (
    MissingStageError,
    RunNotCancellableError,
    RunNotFailedError,
    RunNotFoundError,
    RunNotPausableError,
    RunNotPausedError,
    RunNotRestartableError,
    UploadConflictError,
    UploadValidationError,
    UrlValidationError,
    cancel_run,
    pause_run,
    requeue_failed_run,
    restart_run,
    resume_run,
    submit_media_item,
    submit_media_item_if_new,
    submit_url,
)
from voxint.pipeline.transitions import (
    RunSnapshot,
    StaleRevisionError,
    cas_update_run,
    next_stage,
    snapshot,
)


def _write_pack(root: Path, name: str, **fields: object) -> None:
    pack_dir = root / name
    pack_dir.mkdir(parents=True)
    (pack_dir / "manifest.yaml").write_text(yaml.safe_dump({"name": name, **fields}))


def _drive_to_failed(session: Session, run_id: uuid.UUID, stage: Stage) -> RunSnapshot:
    """Walk a QUEUED run to FAILED at ``stage`` through real CAS transitions.

    Using the actual state machine (rather than hand-setting columns) means the
    run's ``revision`` reflects the path it took, so requeue/CAS assertions test
    a state the machine can genuinely produce. Works from a fresh run or one
    just requeued (QUEUED with its stage already held).
    """
    held = snapshot(session.get(PipelineRun, run_id))  # type: ignore[arg-type]
    held = cas_update_run(
        session, held, status=RunStatus.RUNNING, current_stage=held.current_stage or STAGE_ORDER[0]
    )
    while held.current_stage is not stage:
        nxt = next_stage(held.current_stage)
        assert nxt is not None, f"{stage!r} not reachable in STAGE_ORDER"
        held = cas_update_run(session, held, status=RunStatus.RUNNING, current_stage=nxt)
    held = cas_update_run(session, held, status=RunStatus.FAILED, current_stage=stage, error="boom")
    session.commit()
    return held


def _corrupt_to_failed_without_stage(session: Session, run_id: uuid.UUID) -> None:
    """Fabricate the impossible FAILED-with-no-stage state via a direct write.

    The state machine can never produce this, so we bypass it deliberately to
    prove requeue refuses to guess. This is the ONLY test that side-steps CAS.
    """
    run = session.get(PipelineRun, run_id)
    assert run is not None
    run.status = RunStatus.FAILED.value
    run.current_stage = None
    session.commit()


def test_submit_media_item_creates_media_and_queued_run(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as session:
        run = submit_media_item(session, "incoming/a.wav")
        session.commit()
        run_id = run.run_id

    with session_factory() as session:
        media = session.execute(select(MediaItem)).scalar_one()
        assert media.source_path == "incoming/a.wav"
        stored = session.get(PipelineRun, run_id)
        assert stored is not None
        assert stored.status == RunStatus.QUEUED.value
        assert stored.current_stage is None  # fresh run resolves to STAGE_ORDER[0]
        assert stored.media_item_id == media.id


def test_submit_stamps_default_domain_pack(
    session_factory: sessionmaker[Session],
) -> None:
    # With no per-folder mapping the run freezes the default (bundled generic) pack.
    with session_factory() as session:
        run = submit_media_item(session, "incoming/a.wav")
        session.commit()
        run_id = run.run_id
    with session_factory() as session:
        stored = session.get(PipelineRun, run_id)
        assert stored is not None
        assert stored.domain_pack is not None
        assert stored.domain_pack["name"] == "generic"


def test_submit_stamps_explicit_domain_pack(
    session_factory: sessionmaker[Session],
    tmp_path: Path,
) -> None:
    _write_pack(tmp_path, "podcast", vocabulary=["cold open"])
    settings = Settings(_env_file=None, domain_packs_dir=tmp_path)
    with session_factory() as session:
        run = submit_media_item(
            session, "incoming/a.wav", settings=settings, domain_pack_name="podcast"
        )
        session.commit()
        run_id = run.run_id
    with session_factory() as session:
        stored = session.get(PipelineRun, run_id)
        assert stored is not None
        assert stored.domain_pack["name"] == "podcast"
        assert stored.domain_pack["vocabulary"] == ["cold open"]


def test_submit_stamps_from_folder_mapping(
    session_factory: sessionmaker[Session],
    tmp_path: Path,
) -> None:
    _write_pack(tmp_path, "interview", name_seeds=["Jane Doe"])
    settings = Settings(_env_file=None, domain_packs_dir=tmp_path)
    # Since #153 the per-folder pack lives on the media_folders relation, which is
    # where the submit-time snapshot now reads it from.
    with session_factory() as session:
        session.add(MediaFolder(path="interviews", domain_pack="interview"))
        session.commit()
    with session_factory() as session:
        mapped = submit_media_item(session, "interviews/ep1.wav", settings=settings)
        unmapped = submit_media_item(session, "misc/x.wav", settings=settings)
        session.commit()
        mapped_id, unmapped_id = mapped.run_id, unmapped.run_id
    with session_factory() as session:
        assert session.get(PipelineRun, mapped_id).domain_pack["name"] == "interview"
        assert session.get(PipelineRun, unmapped_id).domain_pack["name"] == "generic"


def test_submit_unions_operator_corrections_into_snapshot(
    session_factory: sessionmaker[Session],
) -> None:
    """Console-authored corrections (#84) are frozen into the run's domain_pack.

    They union AFTER the pack's own rules, so #82 compose and #83 provenance read
    them off pipeline_runs.domain_pack unchanged. The generic default pack has no
    corrections of its own, so the operator rule is the whole list here.
    """
    with session_factory() as session:
        row = get_or_create(session, llm_enabled_default=False)
        row.corrections = [
            {
                "id": "zb",
                "match": "zoom board",
                "replace": "Zoning Board",
                "case_sensitive": True,
                "whole_word": True,
            }
        ]
        session.commit()
    with session_factory() as session:
        run = submit_media_item(session, "incoming/a.wav")
        session.commit()
        run_id = run.run_id
    with session_factory() as session:
        stored = session.get(PipelineRun, run_id)
        assert stored is not None
        assert stored.domain_pack["name"] == "generic"
        assert stored.domain_pack["corrections"] == [
            {
                "id": "zb",
                "match": "zoom board",
                "replace": "Zoning Board",
                "case_sensitive": True,
                "whole_word": True,
            }
        ]


def test_submit_unions_operator_corrections_onto_default_pack(
    session_factory: sessionmaker[Session],
    tmp_path: Path,
) -> None:
    # The GLOBAL-BASELINE path (no explicit name, no folder pack) still unions the
    # operator's console corrections onto the default pack, pack rules first
    # (ADR 0002 leaves the baseline unioning the glossary exactly as before). Here
    # civic is the configured default pack.
    _write_pack(
        tmp_path,
        "civic",
        corrections=[{"id": "cd", "match": "c d b g", "replace": "CDBG"}],
    )
    settings = Settings(_env_file=None, domain_pack_path=tmp_path / "civic")
    with session_factory() as session:
        row = get_or_create(session, llm_enabled_default=False)
        row.corrections = [
            {
                "id": "teh",
                "match": "teh",
                "replace": "the",
                "case_sensitive": True,
                "whole_word": True,
            }
        ]
        session.commit()
    with session_factory() as session:
        run = submit_media_item(session, "incoming/a.wav", settings=settings)
        session.commit()
        run_id = run.run_id
    with session_factory() as session:
        stored = session.get(PipelineRun, run_id)
        assert stored is not None
        assert [rule["id"] for rule in stored.domain_pack["corrections"]] == ["cd", "teh"]


def test_submit_raises_on_operator_default_pack_correction_collision(
    session_factory: sessionmaker[Session],
    tmp_path: Path,
) -> None:
    """A DEFAULT (global-baseline) pack whose rules collide with a stored operator
    rule is a visible freeze-time DomainPackError — never a silent drop. Only the
    global baseline unions the glossary now, so this is where a submit-time
    collision can still surface (ADR 0002)."""
    _write_pack(
        tmp_path,
        "civic",
        corrections=[{"id": "zb", "match": "zoom board", "replace": "Zoning Board"}],
    )
    settings = Settings(_env_file=None, domain_pack_path=tmp_path / "civic")
    with session_factory() as session:
        row = get_or_create(session, llm_enabled_default=False)
        # "Board" would re-fire on the pack's "Zoning Board" replacement.
        row.corrections = [
            {
                "id": "b",
                "match": "Board",
                "replace": "Committee",
                "case_sensitive": True,
                "whole_word": True,
            }
        ]
        session.commit()
    with session_factory() as session, pytest.raises(DomainPackError):
        submit_media_item(session, "incoming/a.wav", settings=settings)


def test_submit_explicit_pack_drops_operator_corrections(
    session_factory: sessionmaker[Session],
    tmp_path: Path,
) -> None:
    """An explicit CLI/sidecar pack override is layer 1 (ADR 0002) and stops
    inheriting the global glossary/corrections: a stored operator rule is NOT
    unioned onto the named pack, so it can neither extend nor collide with it. The
    frozen list is the pack's own rules alone."""
    _write_pack(
        tmp_path,
        "civic",
        corrections=[{"id": "zb", "match": "zoom board", "replace": "Zoning Board"}],
    )
    settings = Settings(_env_file=None, domain_packs_dir=tmp_path)
    with session_factory() as session:
        row = get_or_create(session, llm_enabled_default=False)
        # Would collide with the pack's "Zoning Board" replacement if unioned; it
        # is dropped instead, so the submit succeeds.
        row.corrections = [
            {
                "id": "b",
                "match": "Board",
                "replace": "Committee",
                "case_sensitive": True,
                "whole_word": True,
            }
        ]
        session.commit()
    with session_factory() as session:
        run = submit_media_item(
            session, "incoming/a.wav", settings=settings, domain_pack_name="civic"
        )
        session.commit()
        run_id = run.run_id
    with session_factory() as session:
        stored = session.get(PipelineRun, run_id)
        assert stored is not None
        assert [rule["id"] for rule in stored.domain_pack["corrections"]] == ["zb"]


def test_submit_media_item_reuses_media_but_mints_new_run(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as session:
        first = submit_media_item(session, "incoming/a.wav").run_id
        second = submit_media_item(session, "incoming/a.wav").run_id
        session.commit()

    assert first != second
    with session_factory() as session:
        assert len(session.execute(select(MediaItem)).scalars().all()) == 1
        assert len(session.execute(select(PipelineRun)).scalars().all()) == 2


def test_submit_media_item_if_new_creates_once_then_skips(
    session_factory: sessionmaker[Session],
) -> None:
    """The scan-confirm primitive: a fresh path queues one run; an existing path
    returns None (no duplicate run), unlike submit_media_item which always mints one."""
    with session_factory() as session:
        run = submit_media_item_if_new(session, "scan/a.wav")
        assert run is not None
        session.commit()
        run_id = run.run_id

    with session_factory() as session:
        # Same path again → skip, so a double-clicked/re-scanned confirm can't spam runs.
        assert submit_media_item_if_new(session, "scan/a.wav") is None
        session.commit()

    with session_factory() as session:
        assert len(session.execute(select(MediaItem)).scalars().all()) == 1
        runs = session.execute(select(PipelineRun)).scalars().all()
        assert len(runs) == 1 and runs[0].id == run_id


def test_submit_media_item_if_new_recovers_from_concurrent_insert(
    session_factory: sessionmaker[Session],
) -> None:
    """Two racers on the same brand-new path: the loser's SAVEPOINT conflict is
    reported as None (skip), never an error, and only one run is created."""
    path = f"scan/{uuid.uuid4()}.wav"
    barrier = threading.Barrier(2)
    outcomes: dict[str, bool] = {}
    errors: list[BaseException] = []
    lock = threading.Lock()

    def racer(key: str) -> None:
        try:
            with session_factory() as session:
                barrier.wait(timeout=10)
                run = submit_media_item_if_new(session, path)
                session.commit()
                with lock:
                    outcomes[key] = run is not None
        except BaseException as exc:  # surfaced to the test body
            with lock:
                errors.append(exc)

    threads = [threading.Thread(target=racer, args=(k,)) for k in ("a", "b")]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=15)

    assert not errors, errors
    assert sorted(outcomes.values()) == [False, True]  # exactly one created a run
    with session_factory() as session:
        assert len(session.execute(select(PipelineRun)).scalars().all()) == 1


def test_submit_media_item_recovers_from_concurrent_insert(
    session_factory: sessionmaker[Session],
) -> None:
    """A concurrent creator of the same brand-new path forces the second
    submission's INSERT to conflict on the UNIQUE constraint. Savepoint recovery
    must adopt the winner's MediaItem and still mint this submission's own run —
    one MediaItem, two distinct runs, no error.

    The winner holds the unique-index lock (flushed, uncommitted) while the loser
    is released, so the loser's INSERT blocks then conflicts on commit: this
    drives the recovery branch deterministically rather than by lucky timing.
    """
    path = "incoming/race.wav"
    loser_released = threading.Event()
    loser_out: dict[str, object] = {}

    def loser() -> None:
        loser_released.wait(timeout=10)
        try:
            with session_factory() as session:
                loser_out["run_id"] = submit_media_item(session, path).run_id
                session.commit()
        except Exception as exc:  # pragma: no cover - only on a real failure
            loser_out["error"] = exc

    thread = threading.Thread(target=loser)
    thread.start()
    with session_factory() as winner:
        winner_run = submit_media_item(winner, path).run_id  # INSERT holds the index lock
        loser_released.set()
        time.sleep(0.5)  # let the loser reach its blocking INSERT before we commit
        winner.commit()  # release the lock -> loser conflicts -> recovery re-reads
    thread.join(timeout=20)

    assert "error" not in loser_out, f"loser raised: {loser_out.get('error')}"
    assert loser_out["run_id"] != winner_run
    with session_factory() as session:
        media = (
            session.execute(select(MediaItem).where(MediaItem.source_path == path)).scalars().all()
        )
        assert len(media) == 1
        assert len(session.execute(select(PipelineRun)).scalars().all()) == 2


def test_requeue_missing_run_raises_not_found(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as session, pytest.raises(RunNotFoundError):
        requeue_failed_run(session, uuid.uuid4())


def test_requeue_non_failed_run_raises_not_failed(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as session:
        run_id = submit_media_item(session, "incoming/q.wav").run_id
        session.commit()
    with session_factory() as session:
        with pytest.raises(RunNotFailedError) as exc:
            requeue_failed_run(session, run_id)
        assert exc.value.status is RunStatus.QUEUED


def test_requeue_failed_without_stage_raises_missing_stage(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as session:
        run_id = submit_media_item(session, "incoming/corrupt.wav").run_id
        session.commit()
        _corrupt_to_failed_without_stage(session, run_id)
    with session_factory() as session, pytest.raises(MissingStageError):
        requeue_failed_run(session, run_id)


def test_requeue_failed_run_returns_to_queued_at_same_stage(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as session:
        run_id = submit_media_item(session, "incoming/r.wav").run_id
        session.commit()
        failed = _drive_to_failed(session, run_id, Stage.TRANSCRIBE)
        prior_revision = failed.revision

    with session_factory() as session:
        result = requeue_failed_run(session, run_id)
        session.commit()
        assert result.status is RunStatus.QUEUED
        assert result.current_stage is Stage.TRANSCRIBE
        assert result.revision == prior_revision + 1

    with session_factory() as session:
        stored = session.get(PipelineRun, run_id)
        assert stored is not None
        assert stored.status == RunStatus.QUEUED.value
        assert stored.current_stage == Stage.TRANSCRIBE.value


def test_requeue_with_stale_expected_revision_rejects(
    session_factory: sessionmaker[Session],
) -> None:
    """A caller acting on a revision the run has moved past is rejected before any
    write — models a stale browser tab requeuing a run that changed underneath it."""
    with session_factory() as session:
        run_id = submit_media_item(session, "incoming/stale.wav").run_id
        session.commit()
        failed = _drive_to_failed(session, run_id, Stage.PREPARE)
        live_revision = failed.revision

    with session_factory() as session:
        with pytest.raises(StaleRevisionError):
            requeue_failed_run(session, run_id, expected_revision=live_revision - 1)
        # A rejected requeue writes nothing — the run stays FAILED.
        stored = session.get(PipelineRun, run_id)
        assert stored is not None
        assert stored.status == RunStatus.FAILED.value

    # The matching revision is accepted.
    with session_factory() as session:
        result = requeue_failed_run(session, run_id, expected_revision=live_revision)
        session.commit()
        assert result.status is RunStatus.QUEUED


def test_requeue_two_operators_second_sees_run_no_longer_failed(
    session_factory: sessionmaker[Session],
) -> None:
    """Two operators requeue the same FAILED run from the same revision: exactly
    one wins; the other is cleanly told the run is no longer FAILED (not a crash,
    not a double-enqueue). Proves the CAS serialises concurrent requeues."""
    with session_factory() as session:
        run_id = submit_media_item(session, "incoming/two.wav").run_id
        session.commit()
    with session_factory() as session:
        rev = _drive_to_failed(session, run_id, Stage.PREPARE).revision

    first = session_factory()
    second = session_factory()
    try:
        won = requeue_failed_run(first, run_id, expected_revision=rev)
        first.commit()
        assert won.status is RunStatus.QUEUED
        # Second operator held the same (now stale) revision; its fresh read sees
        # the run already QUEUED, so it is refused as not-failed rather than
        # requeued a second time.
        with pytest.raises(RunNotFailedError):
            requeue_failed_run(second, run_id, expected_revision=rev)
    finally:
        first.close()
        second.close()


# --- submit_url: URL ingestion registration (slice 6b) ------------------------
# submit_url stays broker-free like the rest of the service: it only registers a
# MediaItem (source_url set, source_path pre-assigned) + a QUEUED run; the worker's
# ACQUIRE stage does the yt-dlp download later (slice 6c). No file is written here.

_URL = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"


def test_submit_url_creates_media_with_source_url_and_queued_run(
    session_factory: sessionmaker[Session],
) -> None:
    submission_id = str(uuid.uuid4())
    with session_factory() as session:
        run = submit_url(session, url=_URL, submission_id=submission_id)
        session.commit()
        run_id = run.run_id

    with session_factory() as session:
        media = session.execute(select(MediaItem)).scalar_one()
        assert media.source_url == _URL
        # source_path is uuid-namespaced (unique) and not yet materialized on disk.
        assert media.source_path == f"incoming/{uuid.UUID(submission_id).hex}/source"
        assert media.size_bytes is None and media.sha256 is None
        stored = session.get(PipelineRun, run_id)
        assert stored is not None
        assert stored.status == RunStatus.QUEUED.value
        assert stored.current_stage is None  # fresh run resolves to STAGE_ORDER[0] = acquire
        assert stored.media_item_id == media.id


def test_submit_url_distinct_submission_ids_mint_distinct_runs(
    session_factory: sessionmaker[Session],
) -> None:
    """source_url is non-unique: the SAME url under two submission_ids yields two
    independent immutable MediaItems + runs (distinct uuid-namespaced paths)."""
    with session_factory() as session:
        first = submit_url(session, url=_URL, submission_id=str(uuid.uuid4())).run_id
        second = submit_url(session, url=_URL, submission_id=str(uuid.uuid4())).run_id
        session.commit()

    assert first != second
    with session_factory() as session:
        assert len(session.execute(select(MediaItem)).scalars().all()) == 2
        assert len(session.execute(select(PipelineRun)).scalars().all()) == 2


def test_submit_url_same_submission_id_same_url_is_idempotent(
    session_factory: sessionmaker[Session],
) -> None:
    """A form re-POST (same server-issued submission_id, same url) returns the run
    created the first time — no duplicate MediaItem, no duplicate run."""
    submission_id = str(uuid.uuid4())
    with session_factory() as session:
        first = submit_url(session, url=_URL, submission_id=submission_id).run_id
        session.commit()
    with session_factory() as session:
        second = submit_url(session, url=_URL, submission_id=submission_id).run_id
        session.commit()

    assert first == second
    with session_factory() as session:
        assert len(session.execute(select(MediaItem)).scalars().all()) == 1
        assert len(session.execute(select(PipelineRun)).scalars().all()) == 1


def test_submit_url_same_submission_id_different_url_conflicts(
    session_factory: sessionmaker[Session],
) -> None:
    """Reusing a submission_id with a DIFFERENT url is refused (409): silently
    acquiring a URL the operator never pasted is the divergence we reject, and the
    first submission's url wins. Nothing is written on the conflicting attempt."""
    submission_id = str(uuid.uuid4())
    with session_factory() as session:
        submit_url(session, url=_URL, submission_id=submission_id)
        session.commit()
    with session_factory() as session:
        with pytest.raises(UploadConflictError):
            submit_url(session, url="https://example.com/other.mp3", submission_id=submission_id)
        session.rollback()

    with session_factory() as session:
        media = session.execute(select(MediaItem)).scalar_one()
        assert media.source_url == _URL  # unchanged — first url wins
        assert len(session.execute(select(PipelineRun)).scalars().all()) == 1


def test_submit_url_replay_heals_media_with_no_run(
    session_factory: sessionmaker[Session],
) -> None:
    """A stored MediaItem whose run never materialized (a partial first attempt)
    is healed on replay: the same url mints the missing run rather than 409-ing."""
    submission_id = str(uuid.uuid4())
    rel = f"incoming/{uuid.UUID(submission_id).hex}/source"
    with session_factory() as session:
        session.add(MediaItem(source_path=rel, source_url=_URL))  # media, but no run
        session.commit()

    with session_factory() as session:
        run = submit_url(session, url=_URL, submission_id=submission_id)
        session.commit()
        run_id = run.run_id

    with session_factory() as session:
        assert len(session.execute(select(MediaItem)).scalars().all()) == 1
        stored = session.get(PipelineRun, run_id)
        assert stored is not None
        assert stored.status == RunStatus.QUEUED.value


def test_submit_url_invalid_url_writes_nothing(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as session:
        with pytest.raises(UrlValidationError):
            submit_url(session, url="ftp://example.com/f.mp3", submission_id=str(uuid.uuid4()))
        session.rollback()
    with session_factory() as session:
        assert session.execute(select(MediaItem)).scalars().all() == []
        assert session.execute(select(PipelineRun)).scalars().all() == []


def test_submit_url_invalid_submission_id_writes_nothing(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as session:
        with pytest.raises(UploadValidationError):
            submit_url(session, url=_URL, submission_id="not-a-uuid")
        session.rollback()
    with session_factory() as session:
        assert session.execute(select(MediaItem)).scalars().all() == []
        assert session.execute(select(PipelineRun)).scalars().all() == []


# --- cancel_run (issue #5) ----------------------------------------------------


def _drive_to_running(session: Session, run_id: uuid.UUID, stage: Stage) -> RunSnapshot:
    """Walk a QUEUED run to RUNNING at ``stage`` through real CAS transitions."""
    held = snapshot(session.get(PipelineRun, run_id))  # type: ignore[arg-type]
    held = cas_update_run(
        session, held, status=RunStatus.RUNNING, current_stage=held.current_stage or STAGE_ORDER[0]
    )
    while held.current_stage is not stage:
        nxt = next_stage(held.current_stage)
        assert nxt is not None, f"{stage!r} not reachable in STAGE_ORDER"
        held = cas_update_run(session, held, status=RunStatus.RUNNING, current_stage=nxt)
    session.commit()
    return held


def test_cancel_missing_run_raises_not_found(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as session, pytest.raises(RunNotFoundError):
        cancel_run(session, uuid.uuid4())


def test_cancel_queued_run_cancels_keeping_no_stage(
    session_factory: sessionmaker[Session],
) -> None:
    # A fresh QUEUED run carries no current_stage; cancelling it before dispatch
    # keeps that None (it never started a stage).
    with session_factory() as session:
        run_id = submit_media_item(session, "incoming/q-cancel.wav").run_id
        session.commit()

    with session_factory() as session:
        result = cancel_run(session, run_id)
        session.commit()
        assert result.status is RunStatus.CANCELLED
        assert result.current_stage is None

    with session_factory() as session:
        stored = session.get(PipelineRun, run_id)
        assert stored is not None
        assert stored.status == RunStatus.CANCELLED.value
        assert stored.current_stage is None


def test_cancel_running_run_keeps_stage(
    session_factory: sessionmaker[Session],
) -> None:
    # Cancelling a RUNNING run preserves current_stage so the console shows where
    # it stopped.
    with session_factory() as session:
        run_id = submit_media_item(session, "incoming/run-cancel.wav").run_id
        session.commit()
        _drive_to_running(session, run_id, Stage.TRANSCRIBE)

    with session_factory() as session:
        result = cancel_run(session, run_id)
        session.commit()
        assert result.status is RunStatus.CANCELLED
        assert result.current_stage is Stage.TRANSCRIBE

    with session_factory() as session:
        stored = session.get(PipelineRun, run_id)
        assert stored is not None
        assert stored.status == RunStatus.CANCELLED.value
        assert stored.current_stage == Stage.TRANSCRIBE.value


def test_cancel_awaiting_adjudication_run(
    session_factory: sessionmaker[Session],
) -> None:
    # A human-paused run (no live worker) is cancellable; stage is kept.
    with session_factory() as session:
        run_id = submit_media_item(session, "incoming/await-cancel.wav").run_id
        session.commit()
        held = _drive_to_running(session, run_id, Stage.DIARIZE_EMBED)
        held = cas_update_run(
            session,
            held,
            status=RunStatus.AWAITING_ADJUDICATION,
            current_stage=Stage.DIARIZE_EMBED,
        )
        session.commit()

    with session_factory() as session:
        result = cancel_run(session, run_id)
        session.commit()
        assert result.status is RunStatus.CANCELLED
        assert result.current_stage is Stage.DIARIZE_EMBED


def test_cancel_failed_run_raises_not_cancellable(
    session_factory: sessionmaker[Session],
) -> None:
    # FAILED is requeueable, not cancellable — a distinct refusal.
    with session_factory() as session:
        run_id = submit_media_item(session, "incoming/failed-cancel.wav").run_id
        session.commit()
        _drive_to_failed(session, run_id, Stage.TRANSCRIBE)

    with session_factory() as session:
        with pytest.raises(RunNotCancellableError) as exc:
            cancel_run(session, run_id)
        assert exc.value.status is RunStatus.FAILED
        stored = session.get(PipelineRun, run_id)
        assert stored is not None
        assert stored.status == RunStatus.FAILED.value  # untouched


def test_cancel_completed_run_raises_not_cancellable(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as session:
        run_id = submit_media_item(session, "incoming/done-cancel.wav").run_id
        session.commit()
        held = _drive_to_running(session, run_id, STAGE_ORDER[-1])
        cas_update_run(session, held, status=RunStatus.COMPLETED, current_stage=None)
        session.commit()

    with session_factory() as session:
        with pytest.raises(RunNotCancellableError) as exc:
            cancel_run(session, run_id)
        assert exc.value.status is RunStatus.COMPLETED


def test_cancel_already_cancelled_is_idempotent(
    session_factory: sessionmaker[Session],
) -> None:
    # A second cancel (double-click / stale tab) is a no-op success, not an
    # error and not a second revision bump.
    with session_factory() as session:
        run_id = submit_media_item(session, "incoming/idem-cancel.wav").run_id
        session.commit()

    with session_factory() as session:
        first = cancel_run(session, run_id)
        session.commit()
        first_revision = first.revision

    with session_factory() as session:
        again = cancel_run(session, run_id)
        session.commit()
        assert again.status is RunStatus.CANCELLED
        assert again.revision == first_revision  # no extra write

    with session_factory() as session:
        stored = session.get(PipelineRun, run_id)
        assert stored is not None
        assert stored.revision == first_revision


def test_cancel_with_stale_expected_revision_rejects(
    session_factory: sessionmaker[Session],
) -> None:
    # A stale browser tab acting on a revision the run moved past is rejected
    # before any write; the matching revision is accepted.
    with session_factory() as session:
        run_id = submit_media_item(session, "incoming/stale-cancel.wav").run_id
        session.commit()
        held = _drive_to_running(session, run_id, Stage.PREPARE)
        live_revision = held.revision

    with session_factory() as session:
        with pytest.raises(StaleRevisionError):
            cancel_run(session, run_id, expected_revision=live_revision - 1)
        stored = session.get(PipelineRun, run_id)
        assert stored is not None
        assert stored.status == RunStatus.RUNNING.value  # untouched

    with session_factory() as session:
        result = cancel_run(session, run_id, expected_revision=live_revision)
        session.commit()
        assert result.status is RunStatus.CANCELLED


def test_cancel_loser_of_concurrent_cas_is_idempotent(
    session_factory: sessionmaker[Session],
) -> None:
    """Two cancels racing on the SAME live revision: one wins the CAS, the other
    loses it — but must still return success (CANCELLED), not StaleRevisionError.
    A genuine double-click / racing POST is idempotent, not a spurious 409."""
    with session_factory() as session:
        run_id = submit_media_item(session, "incoming/concurrent-cancel.wav").run_id
        session.commit()

    first = session_factory()
    second = session_factory()
    try:
        # STRONG ref: keep `second`'s live copy alive in its (weak) identity map
        # so cancel_run below reads THIS cached LIVE snapshot at the shared
        # revision rather than re-querying a fresh already-cancelled row — that is
        # what genuinely exercises the CAS-loss (idempotent) branch.
        live = second.get(PipelineRun, run_id)
        assert live is not None
        rev = snapshot(live).revision
        # `first` cancels and commits — the DB is now CANCELLED at rev + 1.
        cancel_run(first, run_id, expected_revision=rev)
        first.commit()
        # `second` still holds the pre-cancel snapshot; its CAS loses, but the run
        # is now CANCELLED, so cancel_run returns success rather than raising.
        result = cancel_run(second, run_id, expected_revision=rev)
        second.commit()
        assert result.status is RunStatus.CANCELLED
        assert live is not None  # keep the strong ref alive to here
    finally:
        first.close()
        second.close()


def test_cancel_cas_loss_to_non_cancel_reraises(
    session_factory: sessionmaker[Session],
) -> None:
    """The idempotent-loss branch is NARROW: if the cancel CAS loses to a
    non-cancel change (the run advanced a stage under us) the re-read is not
    CANCELLED, so cancel_run re-raises StaleRevisionError rather than falsely
    reporting success — mirrors the engine-level narrowing."""
    with session_factory() as session:
        run_id = submit_media_item(session, "incoming/advanced-cancel.wav").run_id
        session.commit()
    with session_factory() as session:
        _drive_to_running(session, run_id, Stage.PREPARE)

    first = session_factory()
    second = session_factory()
    try:
        live = second.get(PipelineRun, run_id)  # strong ref → live cached snapshot
        assert live is not None
        rev = snapshot(live).revision
        # `first` ADVANCES the run to the next stage (RUNNING, revision + 1) — not
        # a cancel — and commits.
        held = snapshot(first.get(PipelineRun, run_id))  # type: ignore[arg-type]
        cas_update_run(
            first,
            held,
            status=RunStatus.RUNNING,
            current_stage=next_stage(held.current_stage),
        )
        first.commit()
        # `second`'s cancel CAS loses; the run is RUNNING (not cancelled), so it
        # must re-raise rather than swallow.
        with pytest.raises(StaleRevisionError):
            cancel_run(second, run_id, expected_revision=rev)
        assert live is not None
    finally:
        first.close()
        second.close()


# --- sidecar threading at the service seam (issue #104) --------------------------


def test_submit_media_item_applies_sidecar(
    session_factory: sessionmaker[Session],
    tmp_path: Path,
) -> None:
    # The generic submit path (future CLI adoption) threads the sidecar exactly
    # like the sweep's if_new path: pack from the sidecar's explicit name,
    # speakers unioned into the frozen snapshot, notes seeded, raw stamped.
    from voxint.ingest.sidecar import parse_sidecar

    _write_pack(tmp_path, "podcast", name_seeds=["Pack Seed"])
    settings = Settings(_env_file=None, domain_packs_dir=tmp_path)
    sidecar = parse_sidecar(
        "title: T\nspeakers: [Jane Doe]\ndomain_pack: podcast\nnotes: from sidecar\nextra: kept\n",
        source_name="a.wav.yaml",
    )
    with session_factory() as session:
        run = submit_media_item(session, "incoming/a.wav", settings=settings, sidecar=sidecar)
        session.commit()
        run_id = run.run_id
    with session_factory() as session:
        stored = session.get(PipelineRun, run_id)
        assert stored is not None
        assert stored.domain_pack["name"] == "podcast"
        assert stored.domain_pack["name_seeds"] == ["Pack Seed", "Jane Doe"]
        assert stored.operator_notes == "from sidecar"
        assert stored.sidecar["extra"] == "kept"


def test_caller_pack_name_beats_sidecar_pack_name(
    session_factory: sessionmaker[Session],
    tmp_path: Path,
) -> None:
    # Precedence pin: caller explicit name > sidecar > folder mapping > default
    # (explicit is-not-None tests, so this cannot regress to a boolean-or).
    from voxint.ingest.sidecar import parse_sidecar

    _write_pack(tmp_path, "podcast")
    _write_pack(tmp_path, "lecture")
    settings = Settings(_env_file=None, domain_packs_dir=tmp_path)
    sidecar = parse_sidecar("domain_pack: podcast\n", source_name="a.wav.yaml")
    with session_factory() as session:
        run = submit_media_item(
            session,
            "incoming/a.wav",
            settings=settings,
            domain_pack_name="lecture",
            sidecar=sidecar,
        )
        session.commit()
        run_id = run.run_id
    with session_factory() as session:
        assert session.get(PipelineRun, run_id).domain_pack["name"] == "lecture"


# --- diarization speaker-count hint (issue #128) ------------------------------


def test_submit_persists_explicit_speaker_hint(
    session_factory: sessionmaker[Session],
) -> None:
    # A CLI-style explicit exact count is frozen on the run; the bound is dropped
    # because an exact count subsumes it (num wins at diarize time).
    with session_factory() as session:
        run = submit_media_item(session, "incoming/a.wav", diarization_num_speakers=2)
        session.commit()
        run_id = run.run_id
    with session_factory() as session:
        stored = session.get(PipelineRun, run_id)
        assert stored.diarization_num_speakers == 2
        assert stored.diarization_max_speakers is None


def test_submit_persists_explicit_bound(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as session:
        run = submit_media_item(session, "incoming/b.wav", diarization_max_speakers=4)
        session.commit()
        run_id = run.run_id
    with session_factory() as session:
        stored = session.get(PipelineRun, run_id)
        assert stored.diarization_max_speakers == 4
        assert stored.diarization_num_speakers is None


def test_submit_without_hint_leaves_columns_null(
    session_factory: sessionmaker[Session],
) -> None:
    # No hint ⇒ NULL columns ⇒ the worker falls back to the install-wide default.
    with session_factory() as session:
        run = submit_media_item(session, "incoming/c.wav")
        session.commit()
        run_id = run.run_id
    with session_factory() as session:
        stored = session.get(PipelineRun, run_id)
        assert stored.diarization_max_speakers is None
        assert stored.diarization_num_speakers is None


def test_submit_reads_speaker_hint_from_sidecar(
    session_factory: sessionmaker[Session],
) -> None:
    from voxint.ingest.sidecar import parse_sidecar

    sidecar = parse_sidecar("num_speakers: 3\n", source_name="a.wav.yaml")
    with session_factory() as session:
        run = submit_media_item(session, "incoming/d.wav", sidecar=sidecar)
        session.commit()
        run_id = run.run_id
    with session_factory() as session:
        stored = session.get(PipelineRun, run_id)
        assert stored.diarization_num_speakers == 3
        assert stored.diarization_max_speakers is None


def test_explicit_speaker_hint_beats_sidecar(
    session_factory: sessionmaker[Session],
) -> None:
    # Per-field precedence: an explicit caller bound wins over the sidecar's.
    from voxint.ingest.sidecar import parse_sidecar

    sidecar = parse_sidecar("max_speakers: 8\n", source_name="a.wav.yaml")
    with session_factory() as session:
        run = submit_media_item(
            session, "incoming/e.wav", sidecar=sidecar, diarization_max_speakers=2
        )
        session.commit()
        run_id = run.run_id
    with session_factory() as session:
        stored = session.get(PipelineRun, run_id)
        assert stored.diarization_max_speakers == 2


def test_if_new_persists_sidecar_speaker_hint(
    session_factory: sessionmaker[Session],
) -> None:
    # The watch-folder primitive threads the sidecar hint the same way.
    from voxint.ingest.sidecar import parse_sidecar

    sidecar = parse_sidecar("max_speakers: 5\n", source_name="a.wav.yaml")
    with session_factory() as session:
        run = submit_media_item_if_new(session, "incoming/f.wav", sidecar=sidecar)
        session.commit()
        assert run is not None
        run_id = run.run_id
    with session_factory() as session:
        stored = session.get(PipelineRun, run_id)
        assert stored.diarization_max_speakers == 5
        assert stored.diarization_num_speakers is None


# ── pause_run ────────────────────────────────────────────────────────────


def test_pause_missing_run_raises_not_found(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as session, pytest.raises(RunNotFoundError):
        pause_run(session, uuid.uuid4())


def test_pause_queued_run(session_factory: sessionmaker[Session]) -> None:
    with session_factory() as session:
        run_id = submit_media_item(session, "incoming/pause-q.wav").run_id
        session.commit()

    with session_factory() as session:
        result = pause_run(session, run_id)
        session.commit()
        assert result.status is RunStatus.PAUSED
        assert result.current_stage is None

    with session_factory() as session:
        stored = session.get(PipelineRun, run_id)
        assert stored.status == RunStatus.PAUSED.value


def test_pause_running_run_keeps_stage(session_factory: sessionmaker[Session]) -> None:
    with session_factory() as session:
        run_id = submit_media_item(session, "incoming/pause-run.wav").run_id
        session.commit()
        _drive_to_running(session, run_id, Stage.TRANSCRIBE)

    with session_factory() as session:
        result = pause_run(session, run_id)
        session.commit()
        assert result.status is RunStatus.PAUSED
        assert result.current_stage is Stage.TRANSCRIBE


def test_pause_already_paused_is_idempotent(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as session:
        run_id = submit_media_item(session, "incoming/pause-idem.wav").run_id
        session.commit()

    with session_factory() as session:
        pause_run(session, run_id)
        session.commit()

    with session_factory() as session:
        result = pause_run(session, run_id)
        assert result.status is RunStatus.PAUSED


def test_pause_completed_run_raises_not_pausable(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as session:
        run_id = submit_media_item(session, "incoming/pause-done.wav").run_id
        session.commit()
        held = _drive_to_running(session, run_id, Stage.FINALIZE)
        cas_update_run(session, held, status=RunStatus.COMPLETED, current_stage=None)
        session.commit()

    with session_factory() as session, pytest.raises(RunNotPausableError):
        pause_run(session, run_id)


def test_pause_with_stale_revision_rejects(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as session:
        run_id = submit_media_item(session, "incoming/pause-stale.wav").run_id
        session.commit()

    with session_factory() as session, pytest.raises(StaleRevisionError):
        pause_run(session, run_id, expected_revision=999)


# ── resume_run ───────────────────────────────────────────────────────────


def test_resume_missing_run_raises_not_found(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as session, pytest.raises(RunNotFoundError):
        resume_run(session, uuid.uuid4())


def test_resume_paused_run_transitions_to_queued(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as session:
        run_id = submit_media_item(session, "incoming/resume.wav").run_id
        session.commit()
        _drive_to_running(session, run_id, Stage.TRANSCRIBE)

    with session_factory() as session:
        pause_run(session, run_id)
        session.commit()

    with session_factory() as session:
        result = resume_run(session, run_id)
        session.commit()
        assert result.status is RunStatus.QUEUED
        assert result.current_stage is Stage.TRANSCRIBE


def test_resume_non_paused_raises_not_paused(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as session:
        run_id = submit_media_item(session, "incoming/resume-bad.wav").run_id
        session.commit()

    with session_factory() as session, pytest.raises(RunNotPausedError):
        resume_run(session, run_id)


def test_cancel_paused_run_succeeds(session_factory: sessionmaker[Session]) -> None:
    with session_factory() as session:
        run_id = submit_media_item(session, "incoming/cancel-paused.wav").run_id
        session.commit()

    with session_factory() as session:
        pause_run(session, run_id)
        session.commit()

    with session_factory() as session:
        result = cancel_run(session, run_id)
        session.commit()
        assert result.status is RunStatus.CANCELLED


# ── restart_run ──────────────────────────────────────────────────────────


def test_restart_missing_run_raises_not_found(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as session, pytest.raises(RunNotFoundError):
        restart_run(session, uuid.uuid4())


def test_restart_completed_run_queues_at_none(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as session:
        run_id = submit_media_item(session, "incoming/restart-done.wav").run_id
        session.commit()
        held = _drive_to_running(session, run_id, Stage.FINALIZE)
        cas_update_run(session, held, status=RunStatus.COMPLETED, current_stage=None)
        session.commit()

    with session_factory() as session:
        result = restart_run(session, run_id)
        session.commit()
        assert result.status is RunStatus.QUEUED
        assert result.current_stage is None

    with session_factory() as session:
        stored = session.get(PipelineRun, run_id)
        assert stored.status == RunStatus.QUEUED.value
        assert stored.current_stage is None
        assert stored.error is None


def test_restart_failed_run_clears_error(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as session:
        run_id = submit_media_item(session, "incoming/restart-fail.wav").run_id
        session.commit()
        _drive_to_failed(session, run_id, Stage.TRANSCRIBE)

    with session_factory() as session:
        stored = session.get(PipelineRun, run_id)
        assert stored.error is not None

    with session_factory() as session:
        result = restart_run(session, run_id)
        session.commit()
        assert result.status is RunStatus.QUEUED
        assert result.current_stage is None

    with session_factory() as session:
        stored = session.get(PipelineRun, run_id)
        assert stored.error is None


def test_restart_cancelled_run(session_factory: sessionmaker[Session]) -> None:
    with session_factory() as session:
        run_id = submit_media_item(session, "incoming/restart-cancel.wav").run_id
        session.commit()

    with session_factory() as session:
        cancel_run(session, run_id)
        session.commit()

    with session_factory() as session:
        result = restart_run(session, run_id)
        session.commit()
        assert result.status is RunStatus.QUEUED
        assert result.current_stage is None


def test_restart_running_run_raises_not_restartable(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as session:
        run_id = submit_media_item(session, "incoming/restart-run.wav").run_id
        session.commit()
        _drive_to_running(session, run_id, Stage.PREPARE)

    with session_factory() as session, pytest.raises(RunNotRestartableError):
        restart_run(session, run_id)


def test_restart_archived_run_raises_archived(
    session_factory: sessionmaker[Session],
) -> None:
    from voxint.ingest import RunArchivedError, archive_run

    with session_factory() as session:
        run_id = submit_media_item(session, "incoming/restart-arch.wav").run_id
        session.commit()
        held = _drive_to_running(session, run_id, Stage.FINALIZE)
        cas_update_run(session, held, status=RunStatus.COMPLETED, current_stage=None)
        session.commit()

    with session_factory() as session:
        archive_run(session, run_id)
        session.commit()

    with session_factory() as session, pytest.raises(RunArchivedError):
        restart_run(session, run_id)


# ── restart_run preflight (#422) ──────────────────────────────────────────


def _completed_run_with_segments(
    session: Session, path: str, segment_count: int = 2
) -> tuple[uuid.UUID, list[uuid.UUID]]:
    """Create a COMPLETED run with transcript segments, return (run_id, segment_ids)."""
    from voxint.db.models import TranscriptSegment

    run_id = submit_media_item(session, path).run_id
    session.commit()
    held = _drive_to_running(session, run_id, Stage.FINALIZE)
    cas_update_run(session, held, status=RunStatus.COMPLETED, current_stage=None)
    session.commit()

    seg_ids: list[uuid.UUID] = []
    for i in range(segment_count):
        seg = TranscriptSegment(
            pipeline_run_id=run_id,
            segment_index=i,
            start_seconds=float(i * 10),
            end_seconds=float(i * 10 + 8),
            raw_text=f"segment {i}",
            diarization_label=f"S{i}",
        )
        session.add(seg)
        session.flush()
        seg_ids.append(seg.id)
    session.commit()
    return run_id, seg_ids


def test_restart_blocked_by_segment_scope_ruling(
    session_factory: sessionmaker[Session],
) -> None:
    from voxint.db.models import AdjudicationDecision, Speaker
    from voxint.ingest import RunRestartVoidRequiredError

    with session_factory() as session:
        run_id, seg_ids = _completed_run_with_segments(session, "incoming/restart-seg.wav")
        speaker = Speaker(display_name="test-spk")
        session.add(speaker)
        session.flush()
        session.add(
            AdjudicationDecision(
                pipeline_run_id=run_id,
                diarization_label="S0",
                decision="assign",
                speaker_id=speaker.id,
                transcript_segment_id=seg_ids[0],
                operator="reviewer",
                idempotency_key=uuid.uuid4().hex,
            )
        )
        session.commit()

    with session_factory() as session:
        with pytest.raises(RunRestartVoidRequiredError) as exc_info:
            restart_run(session, run_id)
        assert exc_info.value.impact.segment_scope_decisions == 1
        assert exc_info.value.impact.requires_void


def test_restart_blocked_by_word_range_ruling(
    session_factory: sessionmaker[Session],
) -> None:
    from voxint.db.models import AdjudicationDecision, Speaker
    from voxint.ingest import RunRestartVoidRequiredError

    with session_factory() as session:
        run_id, seg_ids = _completed_run_with_segments(session, "incoming/restart-word.wav")
        speaker = Speaker(display_name="test-spk")
        session.add(speaker)
        session.flush()
        session.add(
            AdjudicationDecision(
                pipeline_run_id=run_id,
                diarization_label="S0",
                decision="assign",
                speaker_id=speaker.id,
                transcript_segment_id=seg_ids[0],
                start_word_index=0,
                end_word_index=3,
                operator="reviewer",
                idempotency_key=uuid.uuid4().hex,
            )
        )
        session.commit()

    with session_factory() as session:
        with pytest.raises(RunRestartVoidRequiredError) as exc_info:
            restart_run(session, run_id)
        assert exc_info.value.impact.segment_scope_decisions == 1
        assert exc_info.value.impact.requires_void


def _segment_ruling(
    session: Session,
    run_id: uuid.UUID,
    segment_id: uuid.UUID,
    decision: str,
    speaker_id: uuid.UUID | None = None,
    word_range: tuple[int, int] | None = None,
) -> uuid.UUID:
    """Record one segment-scope ruling in its own transaction.

    created_at is the transaction start, so one commit per ruling keeps the
    newest-wins order deterministic. The row is inserted directly because these
    segments carry no word timings for the ledger's word-range validation.
    """
    from voxint.db.models import AdjudicationDecision

    row = AdjudicationDecision(
        pipeline_run_id=run_id,
        diarization_label="S0",
        decision=decision,
        operator="reviewer",
        idempotency_key=uuid.uuid4().hex,
        speaker_id=speaker_id,
        transcript_segment_id=segment_id,
        start_word_index=word_range[0] if word_range else None,
        end_word_index=word_range[1] if word_range else None,
    )
    session.add(row)
    session.commit()
    return row.id


def test_restart_impact_ignores_an_undone_segment_ruling(
    session_factory: sessionmaker[Session],
) -> None:
    """Assign then undo leaves no override in effect, so nothing gates the
    restart; the two rows are still voided and detached so the segments go."""
    from voxint.adjudication.undo import undo_segment_decision
    from voxint.db.models import AdjudicationDecision, Decision, Speaker
    from voxint.ingest import restart_impact

    with session_factory() as session:
        run_id, seg_ids = _completed_run_with_segments(session, "incoming/restart-undone.wav")
        speaker = Speaker(display_name="test-spk")
        session.add(speaker)
        session.commit()
        assigned = _segment_ruling(session, run_id, seg_ids[0], "assign", speaker.id)
        undo_segment_decision(
            session,
            run_id=run_id,
            decision_id=assigned,
            operator="reviewer",
            idempotency_key=f"undo:{assigned}",
            grace_seconds=300,
        )
        session.commit()

    with session_factory() as session:
        impact = restart_impact(session, run_id)
        assert impact.segment_scope_decisions == 0
        assert not impact.requires_void

        result = restart_run(session, run_id)
        session.commit()
        assert result.status is RunStatus.QUEUED

    with session_factory() as session:
        rulings = session.execute(
            select(AdjudicationDecision).where(
                AdjudicationDecision.pipeline_run_id == run_id,
                AdjudicationDecision.decision != Decision.REVOKE.value,
            )
        ).scalars().all()
        assert len(rulings) == 2
        assert all(r.transcript_segment_id is None for r in rulings)
        assert all(r.detached_at is not None for r in rulings)
        revoked = set(
            session.execute(
                select(AdjudicationDecision.voids_decision_id).where(
                    AdjudicationDecision.pipeline_run_id == run_id,
                    AdjudicationDecision.decision == Decision.REVOKE.value,
                )
            ).scalars()
        )
        assert revoked == {r.id for r in rulings}


def test_restart_impact_counts_one_override_per_scope(
    session_factory: sessionmaker[Session],
) -> None:
    """Only the newest row per exact scope counts, and only when it assigns."""
    from voxint.db.models import Speaker
    from voxint.ingest import RunRestartVoidRequiredError

    with session_factory() as session:
        run_id, seg_ids = _completed_run_with_segments(
            session, "incoming/restart-per-scope.wav", segment_count=3
        )
        alice = Speaker(display_name="test-alice")
        bob = Speaker(display_name="test-bob")
        session.add_all([alice, bob])
        session.commit()
        # Segment 0: re-ruled to another speaker, one override in effect.
        _segment_ruling(session, run_id, seg_ids[0], "assign", alice.id)
        _segment_ruling(session, run_id, seg_ids[0], "assign", bob.id)
        # A word range of segment 0 is its own scope.
        _segment_ruling(session, run_id, seg_ids[0], "assign", alice.id, (0, 1))
        # Segment 1: reset after an assign, nothing in effect.
        _segment_ruling(session, run_id, seg_ids[1], "assign", alice.id)
        _segment_ruling(session, run_id, seg_ids[1], "inherit")
        # Segment 2: reset, then assigned again.
        _segment_ruling(session, run_id, seg_ids[2], "inherit")
        _segment_ruling(session, run_id, seg_ids[2], "assign", bob.id)

    with session_factory() as session:
        with pytest.raises(RunRestartVoidRequiredError) as exc_info:
            restart_run(session, run_id)
        assert exc_info.value.impact.segment_scope_decisions == 3
        # The warning counts lines (#872): segment 0's whole-line and
        # word-range choices are one line, plus segment 2.
        assert exc_info.value.impact.segment_scope_lines == 2
        assert "for just 2 lines." in str(exc_info.value)


def test_restart_blocked_by_enrichment_evidence(
    session_factory: sessionmaker[Session],
) -> None:
    from datetime import UTC, datetime

    from voxint.db.models import (
        EnrichmentCandidate,
        EnrichmentCandidateEvidence,
        EnrichmentProducerRun,
        Speaker,
    )
    from voxint.ingest import RunRestartVoidRequiredError

    with session_factory() as session:
        run_id, seg_ids = _completed_run_with_segments(session, "incoming/restart-evid.wav")
        speaker = Speaker(display_name="test-spk")
        session.add(speaker)
        session.flush()
        now = datetime.now(UTC)
        producer_run = EnrichmentProducerRun(
            producer="test",
            producer_version="1.0",
            target_kind="speaker",
            speaker_id=speaker.id,
            covered_fields=["name"],
            generation=1,
            outcome="found",
            idempotency_key=uuid.uuid4().hex,
            started_at=now,
            completed_at=now,
        )
        session.add(producer_run)
        session.flush()
        candidate = EnrichmentCandidate(
            producer_run_id=producer_run.id,
            target_kind="speaker",
            speaker_id=speaker.id,
            field="name",
            value="Test Speaker",
        )
        session.add(candidate)
        session.flush()
        session.add(
            EnrichmentCandidateEvidence(
                candidate_id=candidate.id,
                ordinal=0,
                kind="transcript_segment",
                transcript_segment_id=seg_ids[0],
            )
        )
        session.commit()

    with session_factory() as session:
        with pytest.raises(RunRestartVoidRequiredError) as exc_info:
            restart_run(session, run_id)
        assert exc_info.value.impact.enrichment_evidence == 1
        assert exc_info.value.impact.requires_void


def test_restart_label_risk_requires_acknowledgement(
    session_factory: sessionmaker[Session],
) -> None:
    from voxint.db.models import AdjudicationDecision
    from voxint.ingest import RunRestartLabelRiskError

    with session_factory() as session:
        run_id, _ = _completed_run_with_segments(session, "incoming/restart-label.wav")
        session.add(
            AdjudicationDecision(
                pipeline_run_id=run_id,
                diarization_label="S0",
                decision="exclude",
                operator="reviewer",
                idempotency_key=uuid.uuid4().hex,
            )
        )
        session.commit()

    with session_factory() as session:
        with pytest.raises(RunRestartLabelRiskError) as exc_info:
            restart_run(session, run_id)
        assert exc_info.value.count == 1

    with session_factory() as session:
        result = restart_run(session, run_id, acknowledge_label_risk=True)
        session.commit()
        assert result.status is RunStatus.QUEUED


def test_restart_ack_does_not_bypass_segment_blockers(
    session_factory: sessionmaker[Session],
) -> None:
    """acknowledge_label_risk=True must NOT bypass RunRestartVoidRequiredError."""
    from voxint.db.models import AdjudicationDecision, Speaker
    from voxint.ingest import RunRestartVoidRequiredError

    with session_factory() as session:
        run_id, seg_ids = _completed_run_with_segments(session, "incoming/restart-ack-block.wav")
        session.add(
            AdjudicationDecision(
                pipeline_run_id=run_id,
                diarization_label="S0",
                decision="exclude",
                operator="reviewer",
                idempotency_key=uuid.uuid4().hex,
            )
        )
        speaker = Speaker(display_name="test-spk")
        session.add(speaker)
        session.flush()
        session.add(
            AdjudicationDecision(
                pipeline_run_id=run_id,
                diarization_label="S0",
                decision="assign",
                speaker_id=speaker.id,
                transcript_segment_id=seg_ids[0],
                operator="reviewer",
                idempotency_key=uuid.uuid4().hex,
            )
        )
        session.commit()

    with session_factory() as session:
        with pytest.raises(RunRestartVoidRequiredError) as exc_info:
            restart_run(session, run_id, acknowledge_label_risk=True)
        assert exc_info.value.impact.segment_scope_decisions == 1
        assert exc_info.value.impact.label_scope_decisions == 1


def test_restart_clean_run_succeeds(
    session_factory: sessionmaker[Session],
) -> None:
    """A completed run with segments but no rulings restarts without issue."""
    with session_factory() as session:
        run_id, _ = _completed_run_with_segments(session, "incoming/restart-clean.wav")

    with session_factory() as session:
        result = restart_run(session, run_id)
        session.commit()
        assert result.status is RunStatus.QUEUED


def test_restart_unrelated_run_rulings_do_not_block(
    session_factory: sessionmaker[Session],
) -> None:
    """Segment rulings on a DIFFERENT run do not block this run's restart."""
    from voxint.db.models import AdjudicationDecision, Speaker, TranscriptSegment

    with session_factory() as session:
        run_id, _ = _completed_run_with_segments(session, "incoming/restart-other-a.wav")
        other_id, _ = _completed_run_with_segments(session, "incoming/restart-other-b.wav")

        other_segs = session.scalars(
            select(TranscriptSegment.id).where(TranscriptSegment.pipeline_run_id == other_id)
        ).all()
        speaker = Speaker(display_name="test-spk")
        session.add(speaker)
        session.flush()
        session.add(
            AdjudicationDecision(
                pipeline_run_id=other_id,
                diarization_label="S0",
                decision="assign",
                speaker_id=speaker.id,
                transcript_segment_id=other_segs[0],
                operator="reviewer",
                idempotency_key=uuid.uuid4().hex,
            )
        )
        session.commit()

    with session_factory() as session:
        result = restart_run(session, run_id)
        session.commit()
        assert result.status is RunStatus.QUEUED
