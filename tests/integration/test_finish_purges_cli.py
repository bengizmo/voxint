"""``voxint media finish-purges`` (#901): recordings emptied from the trash when
that deleted the audio only still have their runs and transcripts in the
database. The command deletes them the way "Empty trash" now does, after a
prompt, and leaves alone a recording that is still in use."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime

import pytest
from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import Session, sessionmaker

from voxint.cli import main
from voxint.db.models import CleanupJob, MediaItem, PipelineRun, RunStatus, TranscriptSegment

WHEN = datetime(2026, 12, 1, 12, 0, tzinfo=UTC)


@pytest.fixture(autouse=True)
def cli_db(session_factory: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "voxint.cli._engine_or_report",
        lambda **_kwargs: (create_engine(session_factory.kw["bind"].url), 0),
    )


def _recording(sf: sessionmaker[Session], *, purged: bool) -> tuple[uuid.UUID, uuid.UUID]:
    """A recording with one completed run and one line; ``purged`` marks it
    purged the old way (audio gone, rows kept, path kept)."""
    with sf() as session:
        media = MediaItem(source_path=f"incoming/{uuid.uuid4().hex}/talk.wav")
        if purged:
            media.trashed_at = WHEN
            media.purged_at = WHEN
            media.current_path = None
        session.add(media)
        session.flush()
        run = PipelineRun(media_item_id=media.id, status=RunStatus.COMPLETED.value)
        session.add(run)
        session.flush()
        session.add(
            TranscriptSegment(
                pipeline_run_id=run.id,
                segment_index=0,
                start_seconds=0.0,
                end_seconds=4.0,
                raw_text="a line nobody should read again",
            )
        )
        session.commit()
        return media.id, run.id


def _runs(sf: sessionmaker[Session], media_id: uuid.UUID) -> int:
    with sf() as session:
        return (
            session.scalar(
                select(func.count())
                .select_from(PipelineRun)
                .where(PipelineRun.media_item_id == media_id)
            )
            or 0
        )


def test_nothing_to_finish(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["media", "finish-purges", "--yes"]) == 0
    assert "nothing to finish" in capsys.readouterr().out


def test_finishes_old_purges_and_leaves_live_recordings(
    session_factory: sessionmaker[Session], capsys: pytest.CaptureFixture[str]
) -> None:
    old, _ = _recording(session_factory, purged=True)
    live, _ = _recording(session_factory, purged=False)

    assert main(["media", "finish-purges", "--yes"]) == 0
    out = capsys.readouterr().out
    assert "1 deleted recording(s) still have transcripts" in out
    assert "voxint backup" in out
    assert f"{old}: deleted" in out
    assert _runs(session_factory, old) == 0
    assert _runs(session_factory, live) == 1
    with session_factory() as session:
        tombstone = session.get_one(MediaItem, old)
        assert tombstone.source_path == f"voxint-purged:{old}"

    # Idempotent: a second pass finds nothing.
    assert main(["media", "finish-purges", "--yes"]) == 0
    assert "nothing to finish" in capsys.readouterr().out


def test_a_recording_in_use_is_left_and_reported(
    session_factory: sessionmaker[Session], capsys: pytest.CaptureFixture[str]
) -> None:
    busy, run_id = _recording(session_factory, purged=True)
    done, _ = _recording(session_factory, purged=True)
    with session_factory() as session:
        session.add(
            CleanupJob(
                pipeline_run_id=run_id,
                status="running",
                config={},
                source_content_hash="0" * 64,
            )
        )
        session.commit()

    assert main(["media", "finish-purges", "--yes"]) == 1
    out = capsys.readouterr().out
    assert f"{busy}: left for now" in out
    assert "finished 1 of 2" in out
    assert _runs(session_factory, busy) == 1
    assert _runs(session_factory, done) == 0


def test_without_a_terminal_it_asks_for_yes(
    session_factory: sessionmaker[Session],
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    old, _ = _recording(session_factory, purged=True)
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    assert main(["media", "finish-purges"]) == 2
    assert "pass --yes" in capsys.readouterr().out
    assert _runs(session_factory, old) == 1


def test_declining_the_prompt_deletes_nothing(
    session_factory: sessionmaker[Session],
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    old, _ = _recording(session_factory, purged=True)
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda _prompt: "n")
    assert main(["media", "finish-purges"]) == 2
    assert "nothing deleted" in capsys.readouterr().out
    assert _runs(session_factory, old) == 1
