"""CLI commands against real Postgres; the broker is stubbed at the task seam."""

import io
import uuid
from pathlib import Path

import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from voxint.cli import main
from voxint.db.models import (
    DiarizationTurn,
    MediaItem,
    PipelineRun,
    RunStatus,
    SegmentEmbedding,
    Stage,
    StageRun,
    StageStatus,
    TranscriptSegment,
)
from voxint.domain_packs.base import load_default
from voxint.pipeline.engine import submit


def _seed_completed_run(session: Session) -> uuid.UUID:
    """A completed run with two transcript segments and two diarization turns."""
    media = MediaItem(source_path="incoming/talk.wav")
    session.add(media)
    session.flush()
    run = PipelineRun(media_item_id=media.id, status=RunStatus.COMPLETED.value)
    session.add(run)
    session.flush()
    for index, (label, text) in enumerate([("SPEAKER_00", "hello"), ("SPEAKER_01", "hi")]):
        session.add(
            TranscriptSegment(
                pipeline_run_id=run.id,
                segment_index=index,
                start_seconds=float(index),
                end_seconds=float(index) + 1.0,
                raw_text=text,
                diarization_label=label,
            )
        )
        session.add(
            DiarizationTurn(
                pipeline_run_id=run.id,
                turn_index=index,
                start_seconds=float(index),
                end_seconds=float(index) + 1.0,
                label=label,
                skip_reason="too_short",
            )
        )
    session.commit()
    return run.id


@pytest.fixture()
def enqueued(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Capture run ids handed to the broker instead of touching Redis.

    The CLI publishes via ``apply_async((run_id,), ignore_result=True)`` — not
    ``.delay()`` — so a dead broker surfaces as OperationalError (the guard in
    ``_publish_or_defer`` relies on this); the stub captures the first arg."""
    calls: list[str] = []
    from voxint.worker import tasks

    def _capture(args: object = None, **_kwargs: object) -> None:
        assert isinstance(args, tuple)
        calls.append(str(args[0]))

    monkeypatch.setattr(tasks.run_pipeline, "apply_async", _capture)
    return calls


@pytest.fixture()
def media_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    (tmp_path / "incoming").mkdir()
    (tmp_path / "incoming" / "a.wav").write_bytes(b"RIFF")
    monkeypatch.setenv("MEDIA_ROOT", str(tmp_path))
    return tmp_path


def test_submit_creates_run_and_enqueues(
    session_factory: sessionmaker[Session],
    enqueued: list[str],
    media_env: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["submit", "incoming/a.wav"]) == 0
    printed = capsys.readouterr().out.strip()
    assert enqueued == [printed]
    with session_factory() as session:
        run = session.get(PipelineRun, uuid.UUID(printed))
        assert run is not None
        assert run.status == RunStatus.QUEUED.value
        media = session.execute(select(MediaItem)).scalar_one()
        assert media.source_path == "incoming/a.wav"


def test_submit_reuses_existing_media_item(
    session_factory: sessionmaker[Session], enqueued: list[str], media_env: Path
) -> None:
    assert main(["submit", "incoming/a.wav"]) == 0
    assert main(["submit", "incoming/a.wav"]) == 0
    with session_factory() as session:
        assert len(session.execute(select(MediaItem)).scalars().all()) == 1
        assert len(session.execute(select(PipelineRun)).scalars().all()) == 2


def test_submit_rejects_escape_and_missing(
    enqueued: list[str], media_env: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["submit", "../outside.wav"]) == 2
    assert main(["submit", "incoming/absent.wav"]) == 2
    assert enqueued == []


def test_fetch_creates_source_url_run_and_enqueues(
    session_factory: sessionmaker[Session],
    enqueued: list[str],
    capsys: pytest.CaptureFixture[str],
) -> None:
    url = "https://www.youtube.com/watch?v=abc"
    assert main(["fetch", url]) == 0
    printed = capsys.readouterr().out.strip()
    assert enqueued == [printed]  # commit-before-publish: enqueued after commit
    with session_factory() as session:
        run = session.get(PipelineRun, uuid.UUID(printed))
        assert run is not None
        assert run.status == RunStatus.QUEUED.value
        media = session.execute(select(MediaItem)).scalar_one()
        assert media.source_url == url
        assert media.source_path.endswith("/source")  # pre-assigned, no file yet


def test_fetch_bad_url_errors_without_enqueue(
    session_factory: sessionmaker[Session],
    enqueued: list[str],
    capsys: pytest.CaptureFixture[str],
) -> None:
    # A rejected URL exits 2 with a URL-free message and writes no rows; the
    # rollback in session_scope leaves nothing behind, and nothing is enqueued.
    assert main(["fetch", "ftp://example.com/f.mp3"]) == 2
    assert "error:" in capsys.readouterr().out
    assert enqueued == []
    with session_factory() as session:
        assert session.execute(select(PipelineRun)).first() is None
        assert session.execute(select(MediaItem)).first() is None


def test_fetch_reads_url_from_stdin_when_omitted(
    session_factory: sessionmaker[Session],
    enqueued: list[str],
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Piping the URL (no positional arg) keeps a signed URL off argv and shell
    # history; the stdin path creates the same source_url run as the positional.
    url = "https://podcast.example.com/ep/42.mp3"
    monkeypatch.setattr("sys.stdin", io.StringIO(url + "\n"))
    assert main(["fetch"]) == 0
    printed = capsys.readouterr().out.strip()
    assert enqueued == [printed]
    with session_factory() as session:
        run = session.get(PipelineRun, uuid.UUID(printed))
        assert run is not None
        media = session.execute(select(MediaItem)).scalar_one()
        assert media.source_url == url


def test_fetch_degrades_cleanly_on_broker_outage(
    session_factory: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """fetch mirrors submit: a broker outage exits 0, keeps the id on stdout,
    warns on stderr, and leaves the run QUEUED for the sweep (issue #31)."""
    from celery.exceptions import OperationalError

    from voxint.worker import tasks

    def boom(args: tuple[str, ...], **_kwargs: object) -> None:
        raise OperationalError("broker unreachable")

    monkeypatch.setattr(tasks.run_pipeline, "apply_async", boom)
    assert main(["fetch", "https://www.youtube.com/watch?v=abc"]) == 0
    captured = capsys.readouterr()
    printed_id = captured.out.strip()
    assert "warning: the job queue (Redis) is unavailable" in captured.err
    with session_factory() as session:
        run = session.execute(select(PipelineRun)).scalar_one()
        assert str(run.id) == printed_id
        assert run.status == RunStatus.QUEUED.value


def test_status_shows_run_and_ledger(
    session_factory: sessionmaker[Session], capsys: pytest.CaptureFixture[str]
) -> None:
    with session_factory() as session:
        media = MediaItem(source_path="incoming/s.wav")
        session.add(media)
        session.flush()
        run_id = submit(session, media.id, domain_pack=load_default().to_mapping()).id
        session.commit()
    assert main(["status", str(run_id)]) == 0
    out = capsys.readouterr().out
    assert "status: queued" in out
    assert main(["status", str(uuid.uuid4())]) == 2


def test_requeue_only_failed_runs(
    session_factory: sessionmaker[Session],
    enqueued: list[str],
    capsys: pytest.CaptureFixture[str],
) -> None:
    with session_factory() as session:
        media = MediaItem(source_path="incoming/r.wav")
        session.add(media)
        session.flush()
        run = submit(session, media.id, domain_pack=load_default().to_mapping())
        run_id = run.id
        session.commit()

    assert main(["requeue", str(run_id)]) == 2  # queued, not failed
    assert capsys.readouterr().out.strip() == (
        "error: run is queued, only failed runs can be requeued"
    )
    assert enqueued == []

    with session_factory() as session:
        run = session.get(PipelineRun, run_id)
        assert run is not None
        run.status = RunStatus.FAILED.value
        run.current_stage = Stage.TRANSCRIBE.value
        session.commit()

    assert main(["requeue", str(run_id)]) == 0
    assert capsys.readouterr().out.strip() == f"requeued {run_id}"
    assert enqueued == [str(run_id)]
    with session_factory() as session:
        run = session.get(PipelineRun, run_id)
        assert run is not None
        assert run.status == RunStatus.QUEUED.value
        assert run.current_stage == Stage.TRANSCRIBE.value


def test_requeue_routes_post_stage_to_finish_pipeline(
    session_factory: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from voxint.worker import tasks

    with session_factory() as session:
        media = MediaItem(source_path="incoming/requeue-post.wav")
        session.add(media)
        session.flush()
        run = submit(session, media.id, domain_pack=load_default().to_mapping())
        run.status = RunStatus.FAILED.value
        run.current_stage = Stage.ENHANCE_MATCH.value
        run_id = run.id
        session.commit()

    calls: list[tuple[str, str]] = []
    monkeypatch.setattr(
        tasks.run_pipeline,
        "apply_async",
        lambda args, **kwargs: calls.append(("gpu", args[0])),
    )
    monkeypatch.setattr(
        tasks.finish_pipeline,
        "apply_async",
        lambda args, **kwargs: calls.append(("post", args[0])),
    )

    assert main(["requeue", str(run_id)]) == 0
    assert capsys.readouterr().out.strip() == f"requeued {run_id}"
    assert calls == [("post", str(run_id))]


def test_requeue_unknown_run_errors_without_enqueue(
    session_factory: sessionmaker[Session],
    enqueued: list[str],
    capsys: pytest.CaptureFixture[str],
) -> None:
    missing = uuid.uuid4()
    assert main(["requeue", str(missing)]) == 2
    assert capsys.readouterr().out.strip() == f"error: no run {missing}"
    assert enqueued == []


def test_requeue_failed_without_stage_refuses_to_guess(
    session_factory: sessionmaker[Session],
    enqueued: list[str],
    capsys: pytest.CaptureFixture[str],
) -> None:
    with session_factory() as session:
        media = MediaItem(source_path="incoming/corrupt.wav")
        session.add(media)
        session.flush()
        run_id = submit(session, media.id, domain_pack=load_default().to_mapping()).id
        session.commit()
    with session_factory() as session:  # fabricate the impossible FAILED-with-no-stage state
        run = session.get(PipelineRun, run_id)
        assert run is not None
        run.status = RunStatus.FAILED.value
        run.current_stage = None
        session.commit()

    assert main(["requeue", str(run_id)]) == 2
    assert capsys.readouterr().out.strip() == (
        f"error: run {run_id} is FAILED with no current_stage; refusing to guess"
    )
    assert enqueued == []


def test_requeue_degrades_cleanly_on_broker_outage(
    session_factory: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """requeue mirrors submit: the durable FAILED->QUEUED transition commits,
    the confirmation prints, and a broker outage only warns on stderr and exits
    0 — the run stays QUEUED for the recovery sweep (issue #31)."""
    from celery.exceptions import OperationalError

    from voxint.worker import tasks

    with session_factory() as session:
        media = MediaItem(source_path="incoming/rq.wav")
        session.add(media)
        session.flush()
        run_id = submit(session, media.id, domain_pack=load_default().to_mapping()).id
        session.commit()
    with session_factory() as session:
        run = session.get(PipelineRun, run_id)
        assert run is not None
        run.status = RunStatus.FAILED.value
        run.current_stage = Stage.TRANSCRIBE.value
        session.commit()

    def boom(args: tuple[str, ...], **_kwargs: object) -> None:
        raise OperationalError("broker unreachable")

    monkeypatch.setattr(tasks.run_pipeline, "apply_async", boom)
    assert main(["requeue", str(run_id)]) == 0
    captured = capsys.readouterr()
    assert captured.out.strip() == f"requeued {run_id}"
    assert "warning: the job queue (Redis) is unavailable" in captured.err
    with session_factory() as session:
        run = session.get(PipelineRun, run_id)
        assert run is not None
        assert run.status == RunStatus.QUEUED.value
        assert run.current_stage == Stage.TRANSCRIBE.value


def test_list_shows_runs_table_and_json(
    session_factory: sessionmaker[Session], capsys: pytest.CaptureFixture[str]
) -> None:
    with session_factory() as session:
        run_id = _seed_completed_run(session)

    assert main(["list"]) == 0
    table = capsys.readouterr().out
    assert str(run_id) in table
    assert "completed" in table
    assert "incoming/talk.wav" in table

    import json

    assert main(["list", "--json", "--status", "completed"]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert [r["run_id"] for r in rows] == [str(run_id)]
    assert rows[0]["source_path"] == "incoming/talk.wav"


def test_list_empty_reports_no_runs(
    session_factory: sessionmaker[Session], capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["list"]) == 0
    assert "(no runs)" in capsys.readouterr().out


def test_export_formats_and_file_output(
    session_factory: sessionmaker[Session], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with session_factory() as session:
        run_id = _seed_completed_run(session)

    assert main(["export", str(run_id), "--format", "srt"]) == 0
    srt = capsys.readouterr().out
    assert "1\n00:00:00,000 --> 00:00:01,000\nVoice 1: hello\n" in srt

    # RTTM reads the diarization turns (raw labels, run-uuid file id).
    assert main(["export", str(run_id), "--format", "rttm"]) == 0
    rttm = capsys.readouterr().out
    assert rttm.splitlines()[0] == f"SPEAKER {run_id} 1 0.000 1.000 <NA> <NA> SPEAKER_00 <NA> <NA>"

    # -o writes the file and reports the path (no stdout payload).
    out = tmp_path / "t.json"
    assert main(["export", str(run_id), "--format", "json", "-o", str(out)]) == 0
    assert f"wrote {out}" in capsys.readouterr().out
    import json

    assert [r["text"] for r in json.loads(out.read_text())] == ["hello", "hi"]


def test_export_txt_no_timestamps(
    session_factory: sessionmaker[Session], capsys: pytest.CaptureFixture[str]
) -> None:
    # issue #52: --no-timestamps drops the [start end] column (txt only); the
    # default keeps it.
    with session_factory() as session:
        run_id = _seed_completed_run(session)

    assert main(["export", str(run_id), "--format", "txt", "--no-timestamps"]) == 0
    plain = capsys.readouterr().out
    assert plain == "Voice 1: hello\nVoice 2: hi\n"
    assert "[" not in plain

    assert main(["export", str(run_id), "--format", "txt"]) == 0
    assert "[" in capsys.readouterr().out  # default still bracketed


def test_export_unknown_run_errors(
    session_factory: sessionmaker[Session], capsys: pytest.CaptureFixture[str]
) -> None:
    missing = uuid.uuid4()
    assert main(["export", str(missing), "--format", "json"]) == 2
    assert f"no run {missing}" in capsys.readouterr().out


def test_submit_publishes_only_after_commit(
    session_factory: sessionmaker[Session],
    media_env: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When the broker publish runs, the run must already be durably committed —
    an independent session opened from inside delay() sees it as QUEUED."""
    from voxint.worker import tasks

    seen: dict[str, str | None] = {}

    def fake_publish(args: tuple[str, ...], **_kwargs: object) -> None:
        with session_factory() as session:
            run = session.get(PipelineRun, uuid.UUID(args[0]))
            seen["status"] = run.status if run is not None else None

    monkeypatch.setattr(tasks.run_pipeline, "apply_async", fake_publish)
    assert main(["submit", "incoming/a.wav"]) == 0
    assert seen["status"] == RunStatus.QUEUED.value


def test_submit_degrades_cleanly_on_broker_outage(
    session_factory: sessionmaker[Session],
    media_env: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A broker outage at publish time must not roll back the durable run or
    cost the operator the run id: submit exits 0, prints the id on stdout, warns
    on stderr, and the QUEUED row survives for the recovery sweep (issue #31)."""
    from celery.exceptions import OperationalError

    from voxint.worker import tasks

    def boom(args: tuple[str, ...], **_kwargs: object) -> None:
        raise OperationalError("broker unreachable")

    monkeypatch.setattr(tasks.run_pipeline, "apply_async", boom)
    assert main(["submit", "incoming/a.wav"]) == 0
    captured = capsys.readouterr()
    printed_id = captured.out.strip()
    assert "warning: the job queue (Redis) is unavailable" in captured.err
    with session_factory() as session:
        run = session.execute(select(PipelineRun)).scalar_one()
        assert str(run.id) == printed_id  # the id reached stdout despite the outage
        assert run.status == RunStatus.QUEUED.value


def test_submit_reraises_non_broker_publish_bug(
    session_factory: sessionmaker[Session],
    media_env: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The guard is OperationalError-only: a genuine bug in the publish path
    must still raise, never be silently swallowed as a deferred enqueue."""
    from voxint.worker import tasks

    def boom(args: tuple[str, ...], **_kwargs: object) -> None:
        raise RuntimeError("bug, not a broker outage")

    monkeypatch.setattr(tasks.run_pipeline, "apply_async", boom)
    with pytest.raises(RuntimeError):
        main(["submit", "incoming/a.wav"])


def _seed_run_with_stages(session: Session) -> uuid.UUID:
    """A completed run with finished stage attempts, incl. one transcribe failure."""
    from datetime import UTC, datetime, timedelta

    media = MediaItem(source_path="incoming/stats.wav")
    session.add(media)
    session.flush()
    run = PipelineRun(media_item_id=media.id, status=RunStatus.COMPLETED.value)
    session.add(run)
    session.flush()

    base = datetime(2026, 8, 14, 12, 0, 0, tzinfo=UTC)
    # A failed transcribe attempt (attempt 1) then a completed one (attempt 2):
    # proves failures and durations count attempts, not distinct runs.
    session.add(
        StageRun(
            pipeline_run_id=run.id,
            stage=Stage.TRANSCRIBE.value,
            status=StageStatus.FAILED.value,
            attempt=1,
            started_at=base,
            finished_at=base + timedelta(seconds=5),
            error="boom",
        )
    )
    session.add(
        StageRun(
            pipeline_run_id=run.id,
            stage=Stage.TRANSCRIBE.value,
            status=StageStatus.COMPLETED.value,
            attempt=2,
            started_at=base + timedelta(seconds=10),
            finished_at=base + timedelta(seconds=25),
        )
    )
    session.commit()
    return run.id


def test_stats_text_and_json(
    session_factory: sessionmaker[Session], capsys: pytest.CaptureFixture[str]
) -> None:
    with session_factory() as session:
        _seed_run_with_stages(session)

    assert main(["stats"]) == 0
    text = capsys.readouterr().out
    assert "completed" in text
    assert "transcribe" in text  # both a failure line and a duration line

    import json

    assert main(["stats", "--json", "--since", "7d"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status_counts"]["completed"] == 1
    assert payload["stage_failure_counts"]["transcribe"] == 1  # one failed attempt
    durations = {d["stage"]: d for d in payload["stage_durations"]}
    # two finished transcribe attempts (5s + 15s) → avg 10s
    assert durations["transcribe"]["attempt_count"] == 2
    assert durations["transcribe"]["avg_seconds"] == 10.0


def test_stats_includes_resource_section(
    session_factory: sessionmaker[Session],
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`voxint stats` renders the hardware snapshot in both text and --json,
    from the same aggregation the dashboard uses. The probe is patched so the
    test does not depend on live model services."""
    from voxint.api.resource_status import (
        AdmissionInfo,
        AggregatedGpu,
        ResourceSnapshot,
        ServiceResourceView,
    )

    snap = ResourceSnapshot(
        gpus=(
            AggregatedGpu(
                gpu_uuid="GPU-aaaaaaaa-1111-2222-3333-444444444444",
                utilization_percent=71,
                vram_used_bytes=4_000_000_000,
                vram_total_bytes=12_000_000_000,
                temperature_celsius=60,
                throttle_active=False,
                throttle_reasons=(),
                max_temperature_celsius=70,
                throttle_events_since_start=0,
                sample_age_seconds=1.0,
                services=("transcription",),
            ),
        ),
        services=(
            ServiceResourceView(
                name="transcription",
                up=True,
                device="cuda",
                telemetry_available=True,
                gpu_uuid="GPU-aaaaaaaa-1111-2222-3333-444444444444",
                admission=AdmissionInfo(
                    pending=2,
                    max_pending=8,
                    rejected_since_start=0,
                    process_started_at="2026-01-01T00:00:00+00:00",
                ),
                cpu=None,
            ),
        ),
        collected_age_seconds=0.0,
    )
    monkeypatch.setattr(
        "voxint.api.resource_status.collect_resource_status",
        lambda settings, **kw: snap,
    )

    assert main(["stats"]) == 0
    text = capsys.readouterr().out
    assert "Resource telemetry:" in text
    assert "util 71%" in text

    import json

    assert main(["stats", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["resources"]["gpus"][0]["utilization_percent"] == 71
    assert payload["resources"]["services"][0]["admission"]["pending"] == 2


def test_watch_sees_committed_status_flip(
    session_factory: sessionmaker[Session], capsys: pytest.CaptureFixture[str]
) -> None:
    import threading
    import time

    media = MediaItem(source_path="incoming/watch.wav")
    with session_factory() as session:
        session.add(media)
        session.flush()
        run = PipelineRun(
            media_item_id=media.id,
            status=RunStatus.RUNNING.value,
            current_stage=Stage.TRANSCRIBE.value,
        )
        session.add(run)
        session.commit()
        run_id = run.id

    errors: list[BaseException] = []

    def flip() -> None:
        # Capture any failure so it surfaces as a clear assertion below instead
        # of an opaque 124 timeout in the main thread.
        try:
            time.sleep(0.4)
            with session_factory() as s:
                row = s.get(PipelineRun, run_id)
                assert row is not None
                row.status = RunStatus.COMPLETED.value
                row.current_stage = None
                s.commit()
        except BaseException as exc:  # re-raised in the main thread
            errors.append(exc)

    worker = threading.Thread(target=flip)
    worker.start()
    try:
        # A fresh session per poll must observe the other transaction's commit.
        code = main(["watch", str(run_id), "--interval", "0.1", "--timeout", "10"])
    finally:
        worker.join()
    if errors:
        raise errors[0]
    assert code == 0
    assert "completed" in capsys.readouterr().err


def test_watch_missing_run_exits_two(
    session_factory: sessionmaker[Session], capsys: pytest.CaptureFixture[str]
) -> None:
    del session_factory
    code = main(["watch", str(uuid.uuid4()), "--interval", "0.1", "--timeout", "1"])
    assert code == 2
    assert "no run" in capsys.readouterr().err


def test_collect_stats_query_semantics(session_factory: sessionmaker[Session]) -> None:
    """Direct query checks the pure renderers can't catch: tz-aware cutoff
    inclusivity, negative-duration exclusion, and empty-stage behavior."""
    from datetime import UTC, datetime, timedelta

    from voxint.api.stats_query import collect_stats

    now = datetime(2026, 8, 14, 12, 0, 0, tzinfo=UTC)
    cutoff = now - timedelta(hours=24)  # since = 2026-08-13T12:00:00Z

    with session_factory() as session:
        # Three runs straddling the cutoff: strictly before, exactly on, after.
        for created, tag in [
            (cutoff - timedelta(seconds=1), "before"),
            (cutoff, "on"),
            (cutoff + timedelta(seconds=1), "after"),
        ]:
            media = MediaItem(source_path=f"incoming/{tag}.wav")
            session.add(media)
            session.flush()
            run = PipelineRun(
                media_item_id=media.id, status=RunStatus.COMPLETED.value, created_at=created
            )
            session.add(run)
            session.flush()
            # A negative-duration attempt (clock skew) must be excluded from the
            # average; a normal 4s attempt must be included.
            base = datetime(2026, 8, 14, 10, 0, 0, tzinfo=UTC)
            session.add(
                StageRun(
                    pipeline_run_id=run.id,
                    stage=Stage.PREPARE.value,
                    status=StageStatus.COMPLETED.value,
                    attempt=1,
                    started_at=base,
                    finished_at=base + timedelta(seconds=4),
                )
            )
            session.add(
                StageRun(
                    pipeline_run_id=run.id,
                    stage=Stage.PREPARE.value,
                    status=StageStatus.FAILED.value,
                    attempt=2,
                    started_at=base + timedelta(seconds=10),
                    finished_at=base,  # finished_at < started_at → excluded
                )
            )
        session.commit()

        stats = collect_stats(session, since=cutoff, now=now)

    # created_at >= since is inclusive: the "on" and "after" runs count, "before" does not.
    assert stats.runs_created_count == 2
    # Negative-duration attempts excluded → only the 4s attempts averaged.
    prepare = {d.stage: d for d in stats.stage_durations}["prepare"]
    assert prepare.attempt_count == 3  # one valid attempt per run, skew rows dropped
    assert prepare.avg_seconds == 4.0
    # Stages with no finished attempts don't appear in the list at all.
    assert "finalize" not in {d.stage for d in stats.stage_durations}


def test_collect_stats_empty_database(session_factory: sessionmaker[Session]) -> None:
    from datetime import UTC, datetime, timedelta

    from voxint.api.stats_query import collect_stats

    now = datetime(2026, 8, 14, 12, 0, 0, tzinfo=UTC)
    with session_factory() as session:
        stats = collect_stats(session, since=now - timedelta(hours=24), now=now)
    assert stats.status_counts == {}
    assert stats.stage_durations == ()
    assert stats.stage_failure_counts == ()
    assert stats.roster_size == 0
    assert stats.runs_created_count == 0


# ---------------------------------------------------------------------------
# enrich names (issue #38)
# ---------------------------------------------------------------------------


def _seed_completed_run_with_intro(session: Session, text: str) -> uuid.UUID:
    media = MediaItem(source_path=f"incoming/enrich-{uuid.uuid4()}.wav")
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
            end_seconds=5.0,
            raw_text=text,
            diarization_label="SPEAKER_00",
        )
    )
    session.commit()
    return run.id


def test_enrich_names_single_run(
    session_factory: sessionmaker[Session], capsys: pytest.CaptureFixture[str]
) -> None:
    with session_factory() as session:
        run_id = _seed_completed_run_with_intro(session, "hi my name is jane doe")
    assert main(["enrich", "names", str(run_id)]) == 0
    out = capsys.readouterr().out
    assert f"{run_id}: outcome=found generation=1 candidates=1" in out


def test_enrich_names_requires_exactly_one_target(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["enrich", "names"]) == 2
    assert main(["enrich", "names", str(uuid.uuid4()), "--all-completed"]) == 2
    err = capsys.readouterr().err
    assert "exactly one" in err


def test_enrich_names_unknown_run_exits_two(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["enrich", "names", str(uuid.uuid4())]) == 2
    assert "not found" in capsys.readouterr().err


def test_enrich_names_disabled_flag_refuses(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("ENRICHMENT_NAMES_ENABLED", "false")
    assert main(["enrich", "names", str(uuid.uuid4())]) == 2
    assert "disabled" in capsys.readouterr().err


def test_enrich_names_all_completed_isolates_failures(
    session_factory: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    with session_factory() as session:
        first = _seed_completed_run_with_intro(session, "my name is jane doe")
        second = _seed_completed_run_with_intro(session, "my name is bob smith")

    from voxint.enrichment.producers import names as names_module

    real = names_module.run_offline_name_producer

    def flaky(session, *, run_id, settings):  # type: ignore[no-untyped-def]
        if run_id == first:
            raise names_module.NameProducerError("boom")
        return real(session, run_id=run_id, settings=settings)

    monkeypatch.setattr(names_module, "run_offline_name_producer", flaky)
    assert main(["enrich", "names", "--all-completed"]) == 1
    captured = capsys.readouterr()
    assert f"{first}: error: boom" in captured.err
    assert f"{second}: outcome=found" in captured.out


def test_enrich_names_all_completed_empty(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["enrich", "names", "--all-completed"]) == 0
    assert "no completed runs" in capsys.readouterr().out


def test_enrich_names_llm_flag_requires_both_settings(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["enrich", "names", str(uuid.uuid4()), "--llm"]) == 2
    # Field-style copy under row-over-env resolution (#74): names the field, not
    # the env var (a console override can be the cause too).
    assert "enrichment_names_llm_enabled" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# enrich assets (issue #41)
# ---------------------------------------------------------------------------


def test_enrich_assets_requires_gates(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["enrich", "assets", str(uuid.uuid4())]) == 2
    assert "ENRICHMENT_RUN_ASSETS_ENABLED" in capsys.readouterr().out


def test_enrich_assets_single_kind_inline(
    session_factory: sessionmaker[Session],
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with session_factory() as session:
        run_id = _seed_completed_run(session)
    monkeypatch.setenv("LLM_ENABLED", "true")
    monkeypatch.setenv("ENRICHMENT_RUN_ASSETS_ENABLED", "true")

    class FakeClient:
        def __init__(self, *args: object, **kwargs: object) -> None: ...

        def chat_json(self, messages: object) -> dict[str, object]:
            return {"summary": "An abstract of the talk."}

        def close(self) -> None: ...

    monkeypatch.setattr("voxint.enrichment.asset_jobs.HttpLLMClient", FakeClient)
    assert main(["enrich", "assets", str(run_id), "--kind", "summary"]) == 0
    assert "summary: succeeded" in capsys.readouterr().out


def test_enrich_assets_reports_failed_kind(
    session_factory: sessionmaker[Session],
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with session_factory() as session:
        run_id = _seed_completed_run(session)
    monkeypatch.setenv("LLM_ENABLED", "true")
    monkeypatch.setenv("ENRICHMENT_RUN_ASSETS_ENABLED", "true")

    class EmptyTopicsClient:
        def __init__(self, *args: object, **kwargs: object) -> None: ...

        def chat_json(self, messages: object) -> dict[str, object]:
            return {"topics": []}

        def close(self) -> None: ...

    monkeypatch.setattr("voxint.enrichment.asset_jobs.HttpLLMClient", EmptyTopicsClient)
    assert main(["enrich", "assets", str(run_id), "--kind", "topics"]) == 1
    out = capsys.readouterr().out
    assert "topics: failed" in out
    assert "no usable topics" in out


def test_embed_backfill_refuses_without_weights(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Refuse up front (exit 2) with the one actionable fix, not a failed job per
    # run, when the vendored MiniLM weights are absent (a native install that
    # never fetched the minilm-onnx-v1 asset).
    monkeypatch.setattr(
        "voxint.embeddings.onnx_embedder.minilm_artifacts_available", lambda: False
    )
    assert main(["embed", "backfill"]) == 2
    assert "weights not found" in capsys.readouterr().out


def test_embed_backfill_indexes_stale_runs(
    session_factory: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # The same job lane the worker runs, driven synchronously: a stale-only
    # sweep indexes the completed run; a second sweep finds nothing to do. A
    # weightless fake embedder keeps this CI-safe.
    from .test_embedding_jobs import FakeEmbedder

    with session_factory() as session:
        run_id = _seed_completed_run(session)

    monkeypatch.setattr(
        "voxint.embeddings.onnx_embedder.minilm_artifacts_available", lambda: True
    )
    monkeypatch.setattr(
        "voxint.enrichment.embedding_jobs.get_text_embedder", lambda: FakeEmbedder()
    )

    assert main(["embed", "backfill"]) == 0
    out = capsys.readouterr().out
    assert f"{run_id}: succeeded" in out
    with session_factory() as session:
        rows = (
            session.execute(
                select(SegmentEmbedding).where(
                    SegmentEmbedding.pipeline_run_id == run_id
                )
            )
            .scalars()
            .all()
        )
    assert len(rows) >= 1

    # Nothing is stale now.
    assert main(["embed", "backfill"]) == 0
    assert "up to date" in capsys.readouterr().out


def _seed_stranded_queued_job(session: Session, run_id: uuid.UUID) -> uuid.UUID:
    """A QUEUED embedding job holding the run's one-active slot — the state a
    dispatch that evaporated leaves behind (issue #130)."""
    from voxint.config import Settings
    from voxint.enrichment.embedding_jobs import create_jobs

    job, already = create_jobs(
        session, pipeline_run_id=run_id, settings=Settings(_env_file=None)
    )
    session.commit()
    assert job is not None and already is False
    return job.id


def test_embed_backfill_recovers_stranded_queued_job(
    session_factory: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # A run whose embedding job stranded in QUEUED (dispatch lost) is skipped by
    # `create_jobs` as already-active. Backfill must adopt and run that exact job
    # inline rather than skip it, so the run finally gets indexed (issue #130).
    from .test_embedding_jobs import FakeEmbedder

    with session_factory() as session:
        run_id = _seed_completed_run(session)
        job_id = _seed_stranded_queued_job(session, run_id)

    monkeypatch.setattr(
        "voxint.embeddings.onnx_embedder.minilm_artifacts_available", lambda: True
    )
    monkeypatch.setattr(
        "voxint.enrichment.embedding_jobs.get_text_embedder", lambda: FakeEmbedder()
    )

    assert main(["embed", "backfill"]) == 0
    out = capsys.readouterr().out
    assert f"recovering stranded run {run_id}" in out
    assert f"{run_id}: succeeded" in out

    from voxint.db.models import EmbeddingJob, EmbeddingJobStatus

    with session_factory() as session:
        finished = session.get(EmbeddingJob, job_id)
        assert finished is not None
        assert finished.status == EmbeddingJobStatus.SUCCEEDED.value
        rows = (
            session.execute(
                select(SegmentEmbedding).where(SegmentEmbedding.pipeline_run_id == run_id)
            )
            .scalars()
            .all()
        )
    assert len(rows) >= 1


def test_embed_backfill_skips_a_running_active_job(
    session_factory: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # A RUNNING job has a live executor; backfill must NOT touch it (force-cancel
    # is its lever) and must not count it as a failure — exit 0 (issue #130).
    from voxint.enrichment.embedding_jobs import claim_job

    with session_factory() as session:
        run_id = _seed_completed_run(session)
        job_id = _seed_stranded_queued_job(session, run_id)
        claim_job(session, job_id)  # queued → running

    monkeypatch.setattr(
        "voxint.embeddings.onnx_embedder.minilm_artifacts_available", lambda: True
    )

    assert main(["embed", "backfill"]) == 0
    out = capsys.readouterr().out
    assert f"{run_id}: skipped, a job is already running" in out


def test_embed_backfill_reports_lost_claim_race_not_failure(
    session_factory: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # The active job is QUEUED at lookup but a live worker claims it before the
    # inline execute. The resulting RUNNING status means another worker won, NOT a
    # failed embedding attempt: report it and exit 0 (issue #130).
    from datetime import UTC, datetime

    from voxint.config import Settings
    from voxint.db.models import EmbeddingJob, EmbeddingJobStatus

    with session_factory() as session:
        run_id = _seed_completed_run(session)
        job_id = _seed_stranded_queued_job(session, run_id)

    def racing_execute_job(
        factory: sessionmaker[Session],
        target: uuid.UUID,
        *,
        settings: Settings,
        embedder: object | None = None,
    ) -> None:
        # Our inline claim lost to a live worker: the row is RUNNING, not terminal.
        with factory() as session:
            row = session.get(EmbeddingJob, target)
            assert row is not None
            row.status = EmbeddingJobStatus.RUNNING.value
            row.started_at = datetime.now(UTC)
            session.commit()

    monkeypatch.setattr(
        "voxint.embeddings.onnx_embedder.minilm_artifacts_available", lambda: True
    )
    monkeypatch.setattr(
        "voxint.enrichment.embedding_jobs.execute_job", racing_execute_job
    )

    assert main(["embed", "backfill"]) == 0
    out = capsys.readouterr().out
    assert f"recovering stranded run {run_id}" in out
    assert f"{run_id}: skipped, another worker picked it up" in out
    assert str(job_id) in out


def test_embed_backfill_reports_active_job_changed(
    session_factory: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # The stranded slot resolves terminal (a worker finished it) between the
    # create_jobs collision and the active_job lookup: report "active job changed"
    # and exit 0, counting no failure (issue #130).
    with session_factory() as session:
        run_id = _seed_completed_run(session)
        _seed_stranded_queued_job(session, run_id)

    monkeypatch.setattr(
        "voxint.embeddings.onnx_embedder.minilm_artifacts_available", lambda: True
    )
    # active_job resolves to None as if the slot cleared in the race window.
    monkeypatch.setattr(
        "voxint.enrichment.embedding_jobs.active_job",
        lambda session, run_id, **kwargs: None,
    )

    assert main(["embed", "backfill"]) == 0
    assert f"{run_id}: active job changed" in capsys.readouterr().out


@pytest.mark.parametrize("configured", [False, True])
def test_fillers_show(
    session_factory: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str], tmp_path: Path, configured: bool,
) -> None:
    from voxint.app_settings import get_or_create

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("VOXINT_FILLERS_ADD", "I mean" if configured else "")
    monkeypatch.setenv("VOXINT_FILLERS_KEEP", "um,hmm" if configured else "")
    with session_factory() as session:
        row = get_or_create(session, llm_enabled_default=False)
        row.fillers_add = {"en": ["you see"]} if configured else None
        row.fillers_keep = None
        session.commit()
    assert main(["fillers", "show"]) == 0
    captured = capsys.readouterr()
    suggestions = (
        "tier 2 (suggestions, * = added): hm, mm, mmm, you know, kind of, sort of, "
        "I mean, I guess, I suppose, or something, you know what I mean, you see"
        + ("*" if configured else "")
    )
    expected = [
        "preset: en-1",
        "tier 1 (preset): um, uh, umm, uhh, uhm, erm",
        suggestions,
    ]
    if configured:
        expected += [
            "added (from settings, overriding the environment): you see",
            "kept (from the environment): um, hmm",
            "kept with no effect: hmm",
            "effective list: erm, uh, uhh, uhm, umm, you see",
        ]
    else:
        expected += ["added: none", "kept: none", "effective list: erm, uh, uhh, uhm, um, umm"]
    assert captured.out == "\n".join(expected) + "\n"
    assert captured.err == ""


def test_fillers_show_malformed_row(
    session_factory: sessionmaker[Session], capsys: pytest.CaptureFixture[str],
) -> None:
    from voxint.app_settings import get_or_create

    with session_factory() as session:
        row = get_or_create(session, llm_enabled_default=False)
        row.fillers_add = {"en": "um"}
        session.commit()
    assert main(["fillers", "show"]) == 2
    assert capsys.readouterr().out == (
        "error: The saved filler word list is not valid. Save it again in settings.\n"
    )


def test_fillers_show_empty_saved_list_overrides_environment(
    session_factory: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str], tmp_path: Path,
) -> None:
    from voxint.app_settings import get_or_create

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("VOXINT_FILLERS_ADD", "I mean")
    monkeypatch.setenv("VOXINT_FILLERS_KEEP", "")
    with session_factory() as session:
        row = get_or_create(session, llm_enabled_default=False)
        row.fillers_add = {"en": []}
        row.fillers_keep = None
        session.commit()
    assert main(["fillers", "show"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert "added (from settings, overriding the environment): (empty)" in out
    assert out[-1] == "effective list: erm, uh, uhh, uhm, um, umm"


def test_fillers_show_marks_environment_tier_2_addition(
    session_factory: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str], tmp_path: Path,
) -> None:
    from voxint.app_settings import get_or_create

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("VOXINT_FILLERS_ADD", "I mean")
    monkeypatch.setenv("VOXINT_FILLERS_KEEP", "um,uh,umm,uhh,uhm,erm,I mean")
    with session_factory() as session:
        row = get_or_create(session, llm_enabled_default=False)
        row.fillers_add = row.fillers_keep = None
        session.commit()
    assert main(["fillers", "show"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert "I mean*," in out[2]
    assert "added (from the environment): I mean" in out
    assert out[-1] == "effective list: (empty)"
