"""The editor page's run-progress card and its polled fragment (UX audit P2).

GET /media/{media_id}/editor/progress?run=<id> renders the stepper while a run
is live, HX-Refresh once it has completed, and a settled, non-polling card for
failed and cancelled runs. The editor page itself renders the same card in
place of the old "No completed runs yet" text.
"""

import re
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from fastapi.testclient import TestClient
from httpx import Response
from sqlalchemy import update
from sqlalchemy.orm import Session, sessionmaker

from tests.integration.conftest import ModelServices, seed_onboarded
from voxint.api.app import create_app
from voxint.config import Settings
from voxint.db.models import MediaItem, PipelineRun, RunStatus, Stage, StageRun, StageStatus

CREDS = ("reviewer", "s3cret")


def _app(session_factory: sessionmaker[Session]) -> TestClient:
    with TemporaryDirectory() as tmpdir:
        settings = Settings(
            _env_file=None,  # type: ignore[call-arg]
            voxint_user=CREDS[0],
            voxint_password=CREDS[1],
            media_root=Path(tmpdir),
            csrf_secret="progress-test-csrf-key",
        )
        seed_onboarded(session_factory)
        return TestClient(create_app(settings=settings, session_factory=session_factory))


def _new_media(session_factory: sessionmaker[Session]) -> uuid.UUID:
    with session_factory() as session:
        media = MediaItem(source_path=f"/audio/{uuid.uuid4()}.wav")
        session.add(media)
        session.commit()
        return media.id


def _add_run(
    session_factory: sessionmaker[Session],
    media_id: uuid.UUID,
    *,
    status: RunStatus,
    current_stage: Stage | None = None,
    stages: tuple[tuple[Stage, StageStatus, float], ...] = (),
    error: str | None = None,
    age: float = 120,
    queued_for: float | None = None,
    archived: bool = False,
    cycle: int = 1,
    stage_cycle: int | None = None,
) -> uuid.UUID:
    """One run created ``age`` seconds ago; ``stages`` rows start ``age`` s ago.

    ``queued_for`` sets ``updated_at`` that many seconds back (the queue entry
    time the card reads). ``stage_cycle`` writes the ledger rows under another
    processing cycle than the run's own.
    """
    now = datetime.now(tz=UTC)
    with session_factory() as session:
        run = PipelineRun(
            media_item_id=media_id,
            status=status.value,
            current_stage=current_stage.value if current_stage else None,
            error=error,
            created_at=now - timedelta(seconds=age),
            processing_cycle=cycle,
            archived_at=now if archived else None,
        )
        session.add(run)
        session.flush()
        for stage, stage_status, started_ago in stages:
            started = now - timedelta(seconds=started_ago)
            session.add(
                StageRun(
                    pipeline_run_id=run.id,
                    stage=stage.value,
                    status=stage_status.value,
                    processing_cycle=stage_cycle or cycle,
                    started_at=started,
                    finished_at=None
                    if stage_status is StageStatus.RUNNING
                    else started + timedelta(seconds=1),
                )
            )
        session.commit()
        if queued_for is not None:
            session.execute(
                update(PipelineRun)
                .where(PipelineRun.id == run.id)
                .values(updated_at=now - timedelta(seconds=queued_for))
            )
            session.commit()
        return run.id


def _seed(
    session_factory: sessionmaker[Session],
    *,
    status: RunStatus,
    current_stage: Stage | None = None,
    stages: tuple[tuple[Stage, StageStatus, float], ...] = (),
    error: str | None = None,
) -> tuple[uuid.UUID, uuid.UUID]:
    """A media item with one run."""
    media_id = _new_media(session_factory)
    run_id = _add_run(
        session_factory,
        media_id,
        status=status,
        current_stage=current_stage,
        stages=stages,
        error=error,
    )
    return media_id, run_id


def _editor(client: TestClient, media_id: uuid.UUID, query: str = "") -> str:
    resp = client.get(f"/media/{media_id}/editor{query}", auth=CREDS, follow_redirects=False)
    assert resp.status_code == 200
    return resp.text


def _polled_run(body: str, media_id: uuid.UUID) -> str | None:
    marker = f'hx-get="/media/{media_id}/editor/progress?run='
    if marker not in body:
        return None
    return body.split(marker, 1)[1].split("&", 1)[0]


def _fragment(
    client: TestClient,
    media_id: uuid.UUID,
    run_id: uuid.UUID,
    *,
    htmx: bool = True,
    seen: str | None = None,
) -> Response:
    headers = {"HX-Request": "true"} if htmx else {}
    query = f"run={run_id}" + (f"&seen={seen}" if seen else "")
    return client.get(
        f"/media/{media_id}/editor/progress?{query}",
        auth=CREDS,
        headers=headers,
        follow_redirects=False,
    )


def test_fragment_queued_waits_to_start_and_polls(
    session_factory: sessionmaker[Session],
) -> None:
    media_id, run_id = _seed(session_factory, status=RunStatus.QUEUED)
    resp = _fragment(_app(session_factory), media_id, run_id)
    assert resp.status_code == 200
    assert "HX-Refresh" not in resp.headers
    body = resp.text
    assert "Waiting for <a href=\"/runs/" in body and "to start." in body
    assert f'href="/runs/{run_id}"' in body
    assert f'hx-get="/media/{media_id}/editor/progress?run={run_id}&amp;seen=queued"' in body
    assert 'hx-trigger="every 3s"' in body
    assert body.count("run-step-waiting") == 6
    assert "Time so far: 2 min" in body
    assert (
        "If this is the first run since Voxint started, it can take a few minutes longer"
        " while models load." in body
    )


def test_fragment_running_mid_stage_shows_stage_and_elapsed(
    session_factory: sessionmaker[Session],
) -> None:
    media_id, run_id = _seed(
        session_factory,
        status=RunStatus.RUNNING,
        current_stage=Stage.DIARIZE_EMBED,
        stages=(
            (Stage.ACQUIRE, StageStatus.COMPLETED, 100),
            (Stage.PREPARE, StageStatus.COMPLETED, 99),
            (Stage.TRANSCRIBE, StageStatus.COMPLETED, 90),
            (Stage.DIARIZE_EMBED, StageStatus.RUNNING, 47),
        ),
    )
    resp = _fragment(_app(session_factory), media_id, run_id)
    assert resp.status_code == 200
    body = resp.text
    # The stage started 47 s before the request; allow a slow runner up to
    # 12 s between seeding and rendering, while still pinning the format.
    now_line = r"Now: <strong>Separating voices</strong>, running for (4[7-9]|5[0-9]) s\."
    assert re.search(now_line, body), body
    assert body.count("run-step-done") == 3
    assert body.count('aria-current="step"') == 1
    assert body.count("run-step-waiting") == 2
    assert 'hx-trigger="every 3s"' in body


def test_fragment_refreshes_the_page_when_the_status_changed(
    session_factory: sessionmaker[Session],
) -> None:
    media_id, run_id = _seed(
        session_factory, status=RunStatus.RUNNING, current_stage=Stage.PREPARE
    )
    client = _app(session_factory)
    # Same status as the card on screen: swap the card in place, no reload.
    same = _fragment(client, media_id, run_id, seen="running")
    assert "HX-Refresh" not in same.headers
    # The card was rendered while queued: reload so the header chips match.
    moved = _fragment(client, media_id, run_id, seen="queued")
    assert moved.headers["HX-Refresh"] == "true"


def test_fragment_completed_sends_hx_refresh(
    session_factory: sessionmaker[Session],
) -> None:
    media_id, run_id = _seed(
        session_factory, status=RunStatus.COMPLETED, current_stage=Stage.FINALIZE
    )
    client = _app(session_factory)
    resp = _fragment(client, media_id, run_id)
    assert resp.status_code == 200
    assert resp.headers["HX-Refresh"] == "true"
    assert "hx-trigger" not in resp.text
    # A plain GET gets no htmx header, only a link to the transcript.
    plain = _fragment(client, media_id, run_id, htmx=False)
    assert "HX-Refresh" not in plain.headers
    assert f'href="/media/{media_id}/editor?run={run_id}"' in plain.text


def test_fragment_failed_says_so_and_polls_slowly(
    session_factory: sessionmaker[Session],
) -> None:
    media_id, run_id = _seed(
        session_factory,
        status=RunStatus.FAILED,
        current_stage=Stage.TRANSCRIBE,
        stages=((Stage.TRANSCRIBE, StageStatus.FAILED, 30),),
        error="interrupted: lease expired",
    )
    resp = _fragment(_app(session_factory), media_id, run_id)
    assert resp.status_code == 200
    assert "HX-Refresh" not in resp.headers
    # A card that was polling a running run reloads the page on failure.
    moved = _fragment(_app(session_factory), media_id, run_id, seen="running")
    assert moved.headers["HX-Refresh"] == "true"
    body = resp.text
    assert "The run stopped" in body
    assert (
        "It stopped at Transcribing because of an error: a processing step took too long."
        in body
    )
    retry = f'<a href="/runs/{run_id}">Open the run page</a> to see what happened and try again'
    assert retry in body
    # Still polled, slowly: a worker retry or a requeue can revive it.
    assert f'hx-get="/media/{media_id}/editor/progress?run={run_id}&amp;seen=failed"' in body
    assert 'hx-trigger="every 15s"' in body
    assert "run-step-failed" in body
    assert "models load" not in body


def test_fragment_cancelled_says_so_and_stops_polling(
    session_factory: sessionmaker[Session],
) -> None:
    media_id, run_id = _seed(
        session_factory, status=RunStatus.CANCELLED, current_stage=Stage.PREPARE
    )
    body = _fragment(_app(session_factory), media_id, run_id).text
    assert "The run was cancelled" in body
    assert f'href="/runs/{run_id}"' in body
    assert "hx-get" not in body


def test_fragment_rejects_a_run_of_another_media_item(
    session_factory: sessionmaker[Session],
) -> None:
    media_id, _ = _seed(session_factory, status=RunStatus.QUEUED)
    _, other_run = _seed(session_factory, status=RunStatus.QUEUED)
    client = _app(session_factory)
    assert _fragment(client, media_id, other_run).status_code == 404
    assert _fragment(client, media_id, uuid.uuid4()).status_code == 404


def test_editor_renders_stepper_for_an_in_progress_first_run(
    session_factory: sessionmaker[Session],
) -> None:
    media_id, run_id = _seed(
        session_factory,
        status=RunStatus.RUNNING,
        current_stage=Stage.TRANSCRIBE,
        stages=((Stage.TRANSCRIBE, StageStatus.RUNNING, 5),),
    )
    resp = _app(session_factory).get(
        f"/media/{media_id}/editor", auth=CREDS, follow_redirects=False
    )
    assert resp.status_code == 200
    body = resp.text
    assert 'id="run-progress"' in body
    assert "Now: <strong>Transcribing</strong>" in body
    assert f'hx-get="/media/{media_id}/editor/progress?run={run_id}&amp;seen=running"' in body
    assert "No completed runs yet" not in body
    assert 'data-island="media-editor"' not in body


def test_editor_renders_stepper_for_a_selected_queued_run(
    session_factory: sessionmaker[Session],
) -> None:
    media_id, run_id = _seed(session_factory, status=RunStatus.QUEUED)
    resp = _app(session_factory).get(
        f"/media/{media_id}/editor?run={run_id}", auth=CREDS, follow_redirects=False
    )
    assert resp.status_code == 200
    assert 'id="run-progress"' in resp.text
    assert "Waiting for <a href=\"/runs/" in resp.text and "to start." in resp.text


def test_editor_renders_the_editor_for_a_completed_run(
    session_factory: sessionmaker[Session],
) -> None:
    media_id, _ = _seed(session_factory, status=RunStatus.COMPLETED, current_stage=Stage.FINALIZE)
    resp = _app(session_factory).get(
        f"/media/{media_id}/editor", auth=CREDS, follow_redirects=False
    )
    assert resp.status_code == 200
    assert 'data-island="media-editor"' in resp.text
    assert 'id="run-progress"' not in resp.text


def test_fragment_failed_then_requeued_refreshes_back_to_the_stepper(
    session_factory: sessionmaker[Session],
) -> None:
    media_id, run_id = _seed(
        session_factory,
        status=RunStatus.FAILED,
        current_stage=Stage.TRANSCRIBE,
        error="interrupted: lease expired",
    )
    client = _app(session_factory)
    with session_factory() as session:
        session.execute(
            update(PipelineRun)
            .where(PipelineRun.id == run_id)
            .values(status=RunStatus.QUEUED.value, error=None)
        )
        session.commit()
    resp = _fragment(client, media_id, run_id, seen="failed")
    assert resp.headers["HX-Refresh"] == "true"
    body = _editor(client, media_id)
    assert "Waiting to start the next step: Transcribing." in body
    assert 'hx-trigger="every 3s"' in body


def test_archived_failed_run_is_not_polled_and_offers_no_retry(
    session_factory: sessionmaker[Session],
) -> None:
    media_id = _new_media(session_factory)
    run_id = _add_run(
        session_factory,
        media_id,
        status=RunStatus.FAILED,
        current_stage=Stage.PREPARE,
        archived=True,
    )
    body = _fragment(_app(session_factory), media_id, run_id).text
    assert "hx-get" not in body
    assert "try again" not in body
    assert f'<a href="/runs/{run_id}">Open the run page</a> to see what happened.' in body


# -- run selection (which run the page shows when there is no ?run=) ---------


def test_selection_completed_plus_newer_running_opens_the_transcript(
    session_factory: sessionmaker[Session],
) -> None:
    media_id = _new_media(session_factory)
    _add_run(session_factory, media_id, status=RunStatus.COMPLETED,
             current_stage=Stage.FINALIZE, age=600)
    _add_run(session_factory, media_id, status=RunStatus.RUNNING,
             current_stage=Stage.TRANSCRIBE, age=30)
    body = _editor(_app(session_factory), media_id)
    assert 'data-island="media-editor"' in body
    assert 'id="run-progress"' not in body


def test_selection_newer_live_run_beats_an_older_failed_one(
    session_factory: sessionmaker[Session],
) -> None:
    media_id = _new_media(session_factory)
    _add_run(session_factory, media_id, status=RunStatus.FAILED,
             current_stage=Stage.PREPARE, age=600)
    live = _add_run(session_factory, media_id, status=RunStatus.QUEUED, age=30)
    body = _editor(_app(session_factory), media_id)
    assert _polled_run(body, media_id) == str(live)
    assert "Waiting for <a href=\"/runs/" in body and "to start." in body


def test_selection_older_live_run_beats_a_newer_failed_one(
    session_factory: sessionmaker[Session],
) -> None:
    media_id = _new_media(session_factory)
    live = _add_run(session_factory, media_id, status=RunStatus.RUNNING,
                    current_stage=Stage.TRANSCRIBE, age=600)
    _add_run(session_factory, media_id, status=RunStatus.FAILED,
             current_stage=Stage.PREPARE, age=30)
    body = _editor(_app(session_factory), media_id)
    assert _polled_run(body, media_id) == str(live)
    assert "Now: <strong>Transcribing</strong>" in body


def test_selection_only_finished_runs_shows_the_newest(
    session_factory: sessionmaker[Session],
) -> None:
    media_id = _new_media(session_factory)
    _add_run(session_factory, media_id, status=RunStatus.FAILED,
             current_stage=Stage.PREPARE, age=600)
    newest = _add_run(session_factory, media_id, status=RunStatus.CANCELLED,
                      current_stage=Stage.TRANSCRIBE, age=30)
    body = _editor(_app(session_factory), media_id)
    assert "The run was cancelled" in body
    assert f'href="/runs/{newest}"' in body


def test_selection_skips_an_archived_newest_run(
    session_factory: sessionmaker[Session],
) -> None:
    media_id = _new_media(session_factory)
    kept = _add_run(session_factory, media_id, status=RunStatus.FAILED,
                    current_stage=Stage.PREPARE, age=600)
    _add_run(session_factory, media_id, status=RunStatus.CANCELLED,
             current_stage=Stage.TRANSCRIBE, age=30, archived=True)
    body = _editor(_app(session_factory), media_id)
    assert "The run stopped" in body
    assert _polled_run(body, media_id) == str(kept)


def test_restarted_run_ignores_first_cycle_rows(
    session_factory: sessionmaker[Session],
) -> None:
    media_id = _new_media(session_factory)
    run_id = _add_run(
        session_factory,
        media_id,
        status=RunStatus.RUNNING,
        current_stage=Stage.ACQUIRE,
        cycle=2,
        stage_cycle=1,
        stages=(
            (Stage.ACQUIRE, StageStatus.COMPLETED, 100),
            (Stage.PREPARE, StageStatus.COMPLETED, 99),
        ),
    )
    body = _fragment(_app(session_factory), media_id, run_id).text
    # Cycle-1 rows are not this cycle's: nothing is done, no stage time, no total.
    assert "run-step-done" not in body
    assert "Now: <strong>Getting the recording</strong>." in body
    assert "Time so far" not in body


# -- copy for runs that need the operator, and long queue waits -------------


def test_paused_run_says_what_to_do_and_promises_no_finish(
    session_factory: sessionmaker[Session],
) -> None:
    media_id = _new_media(session_factory)
    run_id = _add_run(session_factory, media_id, status=RunStatus.PAUSED,
                      current_stage=Stage.TRANSCRIBE)
    body = _editor(_app(session_factory), media_id)
    assert "The run is paused" in body
    assert "waiting at Transcribing and will not go on by itself" in body
    assert "<strong>Resume run</strong>" in body
    assert f'<a href="/runs/{run_id}">the run page</a>' in body
    assert "opens the transcript when the run finishes" not in body
    assert "models load" not in body


def test_needs_review_run_says_it_waits_for_the_operator(
    session_factory: sessionmaker[Session],
) -> None:
    media_id = _new_media(session_factory)
    run_id = _add_run(session_factory, media_id, status=RunStatus.AWAITING_ADJUDICATION,
                      current_stage=Stage.ENHANCE_MATCH)
    body = _editor(_app(session_factory), media_id)
    assert "The run is on hold" in body
    assert "waiting at Identifying voices and will not go on by itself" in body
    assert f'<a href="/runs/{run_id}">Open the run page</a> to see what it needs.' in body
    assert "opens the transcript when the run finishes" not in body


def test_long_queue_wait_points_at_the_status_page(
    session_factory: sessionmaker[Session],
) -> None:
    media_id = _new_media(session_factory)
    run_id = _add_run(session_factory, media_id, status=RunStatus.QUEUED,
                      age=900, queued_for=900)
    client = _app(session_factory)
    assert 'href="/settings/status"' in _fragment(client, media_id, run_id).text
    fresh_media = _new_media(session_factory)
    fresh = _add_run(session_factory, fresh_media, status=RunStatus.QUEUED,
                     age=20, queued_for=20)
    assert 'href="/settings/status"' not in _fragment(client, fresh_media, fresh).text


def test_run_card_uses_the_lay_stage_label_beside_the_stepper(
    session_factory: sessionmaker[Session],
) -> None:
    media_id = _new_media(session_factory)
    run_id = _add_run(session_factory, media_id, status=RunStatus.RUNNING,
                      current_stage=Stage.DIARIZE_EMBED)
    body = _editor(_app(session_factory), media_id, f"?run={run_id}")
    assert '<span class="muted text-sm">Separating voices</span>' in body
    assert "diarize_embed" not in body


# ---- a model service the run still needs is down (#893) ---------------------------


def test_queued_run_with_the_transcriber_down_says_it_will_stop(
    session_factory: sessionmaker[Session], model_services: ModelServices
) -> None:
    model_services.down = {"transcription"}
    media_id, run_id = _seed(session_factory, status=RunStatus.QUEUED)
    client = _app(session_factory)
    for body in (_fragment(client, media_id, run_id).text, _editor(client, media_id)):
        assert "<strong>Transcription is paused.</strong>" in body
        assert (
            "The transcription service is not ready. Runs retry for a few minutes,"
            " then stop before they are transcribed. Try them again once it is back."
        ) in body
        assert 'href="/settings/status">View system status</a>' in body
        # The polled card must not re-announce the banner every few seconds.
        card = body.split('id="run-progress"', 1)[1]
        assert 'data-degraded="transcription"' in card
        assert 'role="alert" data-degraded' not in card
        assert "while models load" not in body
        assert "worker" not in card.split("</section>", 1)[0]


def test_run_past_transcription_is_not_warned_about_the_transcriber(
    session_factory: sessionmaker[Session], model_services: ModelServices
) -> None:
    model_services.down = {"transcription"}
    media_id, run_id = _seed(
        session_factory,
        status=RunStatus.RUNNING,
        current_stage=Stage.DIARIZE_EMBED,
        stages=((Stage.DIARIZE_EMBED, StageStatus.RUNNING, 5),),
    )
    body = _fragment(_app(session_factory), media_id, run_id).text
    assert "data-degraded" not in body
    assert "while models load" in body

    model_services.down = {"transcription", "speaker embedding"}
    body = _fragment(_app(session_factory), media_id, run_id).text
    assert "<strong>Speaker matching is paused.</strong>" in body
    assert "The speaker matching service is not ready." in body
    assert "transcription service" not in body


def test_settled_run_shows_no_service_warning(
    session_factory: sessionmaker[Session], model_services: ModelServices
) -> None:
    model_services.down = {"transcription", "diarization", "speaker embedding"}
    media_id, run_id = _seed(
        session_factory,
        status=RunStatus.FAILED,
        current_stage=Stage.TRANSCRIBE,
        stages=((Stage.TRANSCRIBE, StageStatus.FAILED, 30),),
        error="interrupted: lease expired",
    )
    assert "data-degraded" not in _fragment(_app(session_factory), media_id, run_id).text


def test_a_quick_run_shows_no_warm_up_note(session_factory: sessionmaker[Session]) -> None:
    # #901 item 9: the note about models loading is for a slow first run, not
    # for one a few seconds in.
    media_id = _new_media(session_factory)
    run_id = _add_run(session_factory, media_id, status=RunStatus.QUEUED, age=3, queued_for=3)
    body = _fragment(_app(session_factory), media_id, run_id).text
    assert "Time so far:" in body
    assert "while models load" not in body


@pytest.mark.parametrize(("age", "shown"), [(10, False), (21, True)])
def test_the_warm_up_note_starts_at_20_seconds(
    session_factory: sessionmaker[Session], age: float, shown: bool
) -> None:
    media_id = _new_media(session_factory)
    run_id = _add_run(session_factory, media_id, status=RunStatus.QUEUED, age=age, queued_for=age)
    body = _fragment(_app(session_factory), media_id, run_id).text
    assert ("while models load" in body) is shown


def test_the_read_only_notice_is_the_fallbacks_own_text(
    session_factory: sessionmaker[Session],
) -> None:
    # #901 item 9: with JS on, the island replaces the fallback; its notice waits
    # 2 s (CSS) so it does not flash, and is not a live region.
    media_id, _run_id = _seed(session_factory, status=RunStatus.COMPLETED)
    body = _editor(_app(session_factory), media_id)
    island = body[body.index('id="transcript-editor"') :]
    notice = (
        '<p class="notice readonly-fallback-notice">Read-only view. Editing needs JavaScript;'
        " turn it on or reload the page.</p>"
    )
    assert notice in island, "the notice sits inside the island the editor replaces"
    assert 'role="status">Read-only view' not in body
    assert ":root.js .readonly-fallback-notice { visibility: hidden;" in body
