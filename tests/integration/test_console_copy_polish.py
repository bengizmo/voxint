"""First-time-user copy fixes (UX audit 2026-12-25, batch 1) through real routes.

Pins what the pure helpers cannot see: that the templates call them. A finished
run's Summary says when it finished, the media root never shows as ".", short
totals are not rounded to zero, and each transcript download has its own name.
"""

import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from urllib.parse import unquote

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session, sessionmaker

from tests.integration.conftest import seed_onboarded
from voxint.api.app import create_app
from voxint.config import Settings
from voxint.db.models import (
    MediaFolder,
    MediaItem,
    PipelineRun,
    RunStatus,
    Stage,
    StageRun,
    StageStatus,
    TranscriptSegment,
)

CREDS = ("reviewer", "s3cret")
BASE = datetime(2026, 8, 1, 12, 0, 0, tzinfo=UTC)


@pytest.fixture()
def client(session_factory: sessionmaker[Session], tmp_path: Path) -> TestClient:
    settings = Settings(voxint_user=CREDS[0], voxint_password=CREDS[1], media_root=tmp_path)
    test_client = TestClient(create_app(settings=settings, session_factory=session_factory))
    test_client.auth = CREDS
    seed_onboarded(session_factory)
    return test_client


def _seed(
    session_factory: sessionmaker[Session],
    *,
    status: RunStatus = RunStatus.COMPLETED,
    current_stage: str | None = None,
    stage_finished: list[datetime] | None = None,
    source_path: str | None = None,
    folder_path: str | None = None,
    duration_seconds: float | None = None,
    segments: int = 0,
) -> uuid.UUID:
    with session_factory() as session:
        folder_id = None
        if folder_path is not None:
            folder = MediaFolder(path=folder_path)
            session.add(folder)
            session.flush()
            folder_id = folder.id
        media = MediaItem(
            source_path=source_path or f"incoming/{uuid.uuid4().hex}/clip.wav",
            media_folder_id=folder_id,
            duration_seconds=duration_seconds,
        )
        session.add(media)
        session.flush()
        run = PipelineRun(
            media_item_id=media.id, status=status.value, current_stage=current_stage
        )
        session.add(run)
        session.flush()
        for attempt, finished in enumerate(stage_finished or [], start=1):
            session.add(StageRun(
                pipeline_run_id=run.id,
                stage=Stage.TRANSCRIBE.value,
                status=StageStatus.COMPLETED.value,
                attempt=attempt,
                started_at=finished - timedelta(seconds=30),
                finished_at=finished,
            ))
        for index in range(segments):
            session.add(TranscriptSegment(
                pipeline_run_id=run.id,
                segment_index=index,
                start_seconds=float(index),
                end_seconds=float(index) + 0.9,
                raw_text=f"line {index}",
                diarization_label="SPEAKER_00",
            ))
        session.commit()
        return run.id


def _summary(html: str) -> str:
    start = html.index("<h2>Summary</h2>")
    return html[start : html.index("</dl>", start)]


# ---- B2: a finished run's Summary card --------------------------------------


def test_completed_run_says_when_it_finished(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    last = BASE + timedelta(minutes=5)
    run_id = _seed(session_factory, stage_finished=[BASE, last])
    summary = _summary(client.get(f"/runs/{run_id}").text)
    assert "Not started" not in summary
    assert "Current stage" not in summary
    assert "<dt>Finished</dt>" in summary
    assert f'<time datetime="{last.isoformat()}">2026-08-01 12:05 UTC</time>' in summary


def test_completed_run_without_stage_times_says_so(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    summary = _summary(client.get(f"/runs/{_seed(session_factory)}").text)
    assert "<dt>Finished</dt>" in summary
    assert "Time not recorded" in summary
    assert "Not started" not in summary


def test_failed_run_says_where_it_stopped(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    run_id = _seed(
        session_factory, status=RunStatus.FAILED, current_stage=Stage.TRANSCRIBE.value,
        stage_finished=[BASE],
    )
    summary = _summary(client.get(f"/runs/{run_id}").text)
    assert "<dt>Stopped at</dt>" in summary
    assert "Finished" not in summary
    assert "Not started" not in summary


def test_cancelled_run_before_any_stage_has_no_stage_row(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    summary = _summary(
        client.get(f"/runs/{_seed(session_factory, status=RunStatus.CANCELLED)}").text
    )
    assert "Not started" not in summary
    assert "Current stage" not in summary
    assert "Stopped at" not in summary


def test_queued_run_still_shows_its_current_stage(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    summary = _summary(
        client.get(f"/runs/{_seed(session_factory, status=RunStatus.QUEUED)}").text
    )
    assert "<dt>Current stage</dt>" in summary
    assert "Not started" in summary


# ---- B4: the media root under each run on /runs -----------------------------


def test_runs_list_hides_the_media_root_folder_line(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    _seed(session_factory, folder_path=".", source_path="root-clip.wav")
    _seed(session_factory, folder_path="interviews", source_path="interviews/mayor.wav")
    body = client.get("/runs").text
    folder_lines = 'class="oc-muted" style="font-size:var(--t-sm)">'
    assert f"{folder_lines}interviews</span>" in body
    assert f"{folder_lines}.</span>" not in body


# ---- B7: short totals are not rounded to zero -------------------------------


def test_home_and_explore_count_seconds_below_a_minute(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    _seed(session_factory, duration_seconds=11.0, segments=1)
    home = client.get("/").text
    assert '<div class="tile-value">11<span class="tile-unit">s</span></div>' in home
    explore = client.get("/explore").text
    assert "1 recording · 11 s" in explore
    assert "0 hours" not in explore


# ---- P9: every download from the menu has its own filename -----------------


def test_export_downloads_are_named_after_the_recording(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    run_id = _seed(
        session_factory, source_path="incoming/3f9a/Entrevista José.wav", segments=2
    )

    def disposition(path: str, **params: str) -> str:
        resp = client.get(f"/review/{run_id}/{path}", params=params)
        assert resp.status_code == 200, resp.text
        value = resp.headers["content-disposition"]
        assert value.startswith("attachment; filename=\"")
        return unquote(value.split("filename*=UTF-8''", 1)[1])

    names = {
        "reading txt": disposition("export.txt", text="corrected", timestamps="false"),
        "timed txt": disposition("export.txt", text="corrected"),
        "reading md": disposition("export.md", text="corrected", timestamps="false"),
        "timed md": disposition("export.md", text="corrected"),
        "raw reading txt": disposition("export.txt", text="raw", timestamps="false"),
        "srt": disposition("export.srt", text="corrected"),
        "vtt": disposition("export.vtt", text="corrected"),
        "json": disposition("export.json", text="corrected"),
        "rttm": disposition("export.rttm"),
    }
    assert names == {
        "reading txt": "Entrevista José - reading.txt",
        "timed txt": "Entrevista José - timed.txt",
        "reading md": "Entrevista José - reading.md",
        "timed md": "Entrevista José - timed.md",
        "raw reading txt": "Entrevista José - reading (raw).txt",
        "srt": "Entrevista José.srt",
        "vtt": "Entrevista José.vtt",
        "json": "Entrevista José.json",
        "rttm": "Entrevista José.rttm",
    }
    ascii_name = client.get(f"/review/{run_id}/export.srt").headers["content-disposition"]
    assert 'filename="Entrevista Jose.srt"' in ascii_name


def test_export_menu_leaves_the_filename_to_the_server(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    # The old run-id stem made "Reading copy .txt" and "Timed transcript .txt"
    # save under the same name; the links now carry a bare download attribute.
    run_id = _seed(session_factory, segments=1)
    body = client.get(f"/runs/{run_id}/transcript").text
    assert "export-menu" in body
    assert f'download="voxint-{run_id.hex[:8]}' not in body
