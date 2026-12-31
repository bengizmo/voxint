"""Moving a recording to the trash ends its review claim.

A single operator's editor never releases its claim on leaving (#722), and
Empty trash refuses a recording whose run holds a live claim (#904). These
tests pin that every path into the trash ends the claim, that a claim cannot
land on a trashed recording, and that restoring gives a claim back.
"""

from __future__ import annotations

import threading
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from sqlalchemy import func, text, update
from sqlalchemy.orm import Session, sessionmaker

from voxint.adjudication.slots import (
    ClaimMismatchError,
    ClaimUnavailableError,
    claim_run,
    refresh_run_claim,
    verify_claim,
)
from voxint.db.models import (
    MediaItem,
    MediaOperation,
    OperationState,
    PipelineRun,
    RunStatus,
)
from voxint.media.executor import (
    end_review_claims,
    execute_operation,
    plan_restore,
    plan_trash,
)
from voxint.media.integrity import sha256_file
from voxint.media.reconcile import reconcile_operations

_TTL = 600


def _recording(session: Session, media_root: Path) -> tuple[uuid.UUID, uuid.UUID]:
    """A live recording on disk with one completed run, both ids returned."""
    source = media_root / "incoming" / f"{uuid.uuid4().hex}.wav"
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_bytes(b"test audio content")
    rel = str(source.relative_to(media_root))
    media = MediaItem(source_path=rel, current_path=rel)
    session.add(media)
    session.flush()
    run = PipelineRun(media_item_id=media.id, status=RunStatus.COMPLETED.value)
    session.add(run)
    session.flush()
    return media.id, run.id


def _claim_fields(session: Session, run_id: uuid.UUID) -> tuple[object, ...]:
    session.expire_all()
    run = session.get(PipelineRun, run_id)
    assert run is not None
    return (
        run.review_claim_token,
        run.review_claimed_by,
        run.review_claimed_at,
        run.review_claim_expires_at,
    )


def _trash(session_factory: sessionmaker[Session], media_root: Path, media_id: uuid.UUID) -> None:
    with session_factory() as session:
        token = uuid.uuid4().hex
        operation = plan_trash(session, media_id, token)
        session.commit()
        execute_operation(session, media_root, operation, token)
        session.expire_all()
        assert session.get(MediaOperation, operation.id).state == OperationState.COMPLETED.value  # type: ignore[union-attr]


def test_trash_ends_the_claim_and_the_old_token_stops_working(
    session_factory: sessionmaker[Session], tmp_path: Path
) -> None:
    with session_factory() as session:
        media_id, run_id = _recording(session, tmp_path)
        old = claim_run(session, run_id, reviewer="reviewer", ttl_seconds=_TTL)
        session.commit()

    _trash(session_factory, tmp_path, media_id)

    with session_factory() as session:
        assert _claim_fields(session, run_id) == (None, None, None, None)
        with pytest.raises(ClaimMismatchError):
            verify_claim(session, run_id, old, for_update=True)


def test_trash_leaves_an_unclaimed_run_untouched(
    session_factory: sessionmaker[Session], tmp_path: Path
) -> None:
    with session_factory() as session:
        media_id, run_id = _recording(session, tmp_path)
        session.commit()
        run = session.get(PipelineRun, run_id)
        assert run is not None
        revision = run.revision

    _trash(session_factory, tmp_path, media_id)

    with session_factory() as session:
        run = session.get(PipelineRun, run_id)
        assert run is not None
        assert run.revision == revision


def test_no_claim_lands_on_a_trashed_recording_and_restore_gives_one_back(
    session_factory: sessionmaker[Session], tmp_path: Path
) -> None:
    with session_factory() as session:
        media_id, run_id = _recording(session, tmp_path)
        session.commit()

    _trash(session_factory, tmp_path, media_id)

    with session_factory() as session:
        with pytest.raises(ClaimUnavailableError, match="in the trash"):
            claim_run(session, run_id, reviewer="reviewer", ttl_seconds=_TTL)
        session.rollback()
        assert _claim_fields(session, run_id) == (None, None, None, None)

    with session_factory() as session:
        trash_op = (
            session.query(MediaOperation).filter_by(media_id=media_id, operation_type="trash").one()
        )
        token = uuid.uuid4().hex
        restore = plan_restore(session, media_id, trash_op.id, token)
        session.commit()
        execute_operation(session, tmp_path, restore, token)

    with session_factory() as session:
        claim_run(session, run_id, reviewer="reviewer", ttl_seconds=_TTL)
        session.commit()
        assert _claim_fields(session, run_id)[0] is not None


def test_a_trash_finished_by_the_reconciler_also_ends_the_claim(
    session_factory: sessionmaker[Session], tmp_path: Path
) -> None:
    """The worker crashed after publishing the trashed copy but before the
    database step, so the reconciler, not the executor, finishes the trash."""
    with session_factory() as session:
        media_id, run_id = _recording(session, tmp_path)
        claim_run(session, run_id, reviewer="reviewer", ttl_seconds=_TTL)
        media = session.get(MediaItem, media_id)
        assert media is not None and media.current_path is not None
        source = tmp_path / media.current_path
        operation = plan_trash(session, media_id, "crashed-worker")
        operation.lease_expires_at = datetime.now(tz=UTC) - timedelta(seconds=1)
        operation.origin_digest = sha256_file(source)
        assert operation.destination_path is not None
        destination = tmp_path / operation.destination_path
        destination.parent.mkdir(parents=True)
        destination.hardlink_to(source)
        session.commit()

    summary = reconcile_operations(session_factory, tmp_path, batch_limit=10)

    assert summary.completed == 1
    with session_factory() as session:
        media = session.get(MediaItem, media_id)
        assert media is not None and media.trashed_at is not None
        assert _claim_fields(session, run_id) == (None, None, None, None)


def test_a_claim_waits_for_a_trash_in_flight_and_then_refuses(
    session_factory: sessionmaker[Session], tmp_path: Path
) -> None:
    """The trash's database step updates the recording row; a claim that
    arrives meanwhile must wait for it and then see the trash, not read the
    old row and land a claim on a run the trash never touches."""
    with session_factory() as session:
        media_id, run_id = _recording(session, tmp_path)
        session.commit()

    trasher = session_factory()
    trasher.execute(update(MediaItem).where(MediaItem.id == media_id).values(trashed_at=func.now()))
    outcome: dict[str, str] = {}

    def claim() -> None:
        with session_factory() as session:
            session.execute(text("SET lock_timeout = '20s'"))
            try:
                claim_run(session, run_id, reviewer="reviewer", ttl_seconds=_TTL)
                session.commit()
                outcome["claimed"] = "yes"
            except ClaimUnavailableError as exc:
                session.rollback()
                outcome["refused"] = str(exc)

    worker = threading.Thread(target=claim)
    worker.start()
    try:
        worker.join(1.0)
        assert worker.is_alive(), outcome  # waiting on the recording row
        end_review_claims(trasher, media_id)
        trasher.commit()
    finally:
        trasher.close()
    worker.join(30)
    assert not worker.is_alive()
    assert "in the trash" in outcome.get("refused", ""), outcome
    with session_factory() as session:
        assert _claim_fields(session, run_id) == (None, None, None, None)


def test_a_claim_left_on_a_trashed_recording_cannot_be_renewed(
    session_factory: sessionmaker[Session], tmp_path: Path
) -> None:
    """A claim from before trashing ended claims, or a tab left open on it,
    must lapse rather than block Empty trash for ever."""
    with session_factory() as session:
        media_id, run_id = _recording(session, tmp_path)
        token = claim_run(session, run_id, reviewer="reviewer", ttl_seconds=_TTL)
        session.execute(
            update(MediaItem).where(MediaItem.id == media_id).values(trashed_at=func.now())
        )
        session.commit()

    with session_factory() as session, pytest.raises(ClaimMismatchError):
        refresh_run_claim(session, run_id, token, ttl_seconds=_TTL)
