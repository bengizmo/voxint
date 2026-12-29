"""A trashed or purged recording's runs and lines are hidden everywhere (#901).

Item 1: every reader that lists runs or lines leaves out a recording in the
trash (``MediaItem.trashed_at``) or permanently deleted (``purged_at``), and
restoring a trashed one brings everything back. The editor answers with a
plain page instead of the transcript, and Restart is refused.

Item 5: Explore reads each recording's current run only (#848's rule), so a
line is not repeated once per older run and the counts agree with Media.
"""

from __future__ import annotations

import hashlib
import re
import uuid
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from tests.integration.conftest import seed_onboarded
from tests.integration.test_explore_tags import _add_annotation, _add_tag
from tests.integration.test_explore_tags import _seed_run as _seed_tagged_run
from voxint.api import explore_query, home_query, runs_query, saved_quotes, semantic_layout
from voxint.api.app import create_app
from voxint.api.csrf import CSRF_CLAIM, CSRF_RESTART, mint_csrf_token
from voxint.api.explore_query import KWICFilters, corpus_stats, kwic_search, tag_stats
from voxint.api.meaning_query import base_columns, with_run_joins
from voxint.config import Settings
from voxint.db.models import (
    TEXT_EMBEDDING_DIM,
    MediaFolder,
    MediaItem,
    PipelineRun,
    Project,
    RunStatus,
    SavedQuote,
    SegmentEmbedding,
    TranscriptSegment,
)
from voxint.embeddings.onnx_embedder import EMBEDDING_SPACE
from voxint.ingest import RunMediaGoneError, restart_run
from voxint.media.purge_data import delete_recording_data
from voxint.speakers.matching import MatchingGates

CREDS = ("reviewer", "s3cret")
API_KEY = "hidden-recordings-api-key"
SECRET = "Zanzibarquill"
_CSRF_KEY = "hidden-recordings-test-csrf-key"
BASE = datetime(2026, 12, 1, 12, 0, tzinfo=UTC)
GATES = MatchingGates()


def _trash(media: MediaItem) -> None:
    media.trashed_at = BASE + timedelta(days=5)


def _purge(media: MediaItem) -> None:
    media.trashed_at = BASE + timedelta(days=5)
    media.purged_at = BASE + timedelta(days=6)


# How a recording is hidden; each test also checks that undoing it restores.
HIDE: dict[str, Callable[[MediaItem], None]] = {"trashed": _trash, "purged": _purge}


def _add_run(
    session: Session,
    media: MediaItem,
    lines: list[str],
    *,
    created_at: datetime = BASE,
    status: RunStatus = RunStatus.COMPLETED,
) -> uuid.UUID:
    run = PipelineRun(
        media_item_id=media.id,
        status=status.value,
        created_at=created_at,
        updated_at=created_at,
    )
    session.add(run)
    session.flush()
    for index, text in enumerate(lines):
        session.add(
            TranscriptSegment(
                pipeline_run_id=run.id,
                segment_index=index,
                start_seconds=index * 5.0,
                end_seconds=index * 5.0 + 4.0,
                raw_text=text,
                diarization_label="S0",
            )
        )
    session.flush()
    return run.id


def _media(session: Session, name: str = "interview") -> MediaItem:
    media = MediaItem(source_path=f"incoming/{uuid.uuid4().hex}/{name}.wav")
    session.add(media)
    session.flush()
    return media


def _hide(sf: sessionmaker[Session], media_id: uuid.UUID, how: str) -> None:
    with sf() as session:
        HIDE[how](session.get_one(MediaItem, media_id))
        session.commit()


def _restore(sf: sessionmaker[Session], media_id: uuid.UUID) -> None:
    with sf() as session:
        media = session.get_one(MediaItem, media_id)
        media.trashed_at = None
        media.purged_at = None
        session.commit()


def _hits(sf: sessionmaker[Session], query: str) -> tuple[list[uuid.UUID], int]:
    with sf() as session:
        result = kwic_search(session, KWICFilters(query=query))
        return [row.run_id for row in result.rows], result.total


def _seed_one(sf: sessionmaker[Session], lines: list[str]) -> tuple[uuid.UUID, uuid.UUID]:
    with sf() as session:
        media = _media(session)
        run_id = _add_run(session, media, lines)
        session.commit()
        return media.id, run_id


# ---------------------------------------------------------------------------
# Explore: concordance, corpus counts, term and tag stats, meaning search, map
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("how", ["trashed", "purged"])
def test_explore_search_and_counts_hide_a_hidden_recording(
    session_factory: sessionmaker[Session], how: str
) -> None:
    media_id, run_id = _seed_one(session_factory, ["The emerald city glowed.", "Other words."])
    with session_factory() as session:
        other = _media(session, "other")
        _add_run(session, other, ["An emerald ring."])
        session.commit()

    assert len(_hits(session_factory, "emerald")[0]) == 2
    _hide(session_factory, media_id, how)

    runs, total = _hits(session_factory, "emerald")
    assert run_id not in runs
    assert total == 1
    # The exact-phrase path reads the same scope.
    assert _hits(session_factory, '"the emerald city"') == ([], 0)
    with session_factory() as session:
        stats = corpus_stats(session)
        assert (stats.total_runs, stats.total_segments) == (1, 1)
        docs = {run for run, _ in explore_query._corpus_documents(session)}
        assert run_id not in docs

    if how == "trashed":
        _restore(session_factory, media_id)
        runs, total = _hits(session_factory, "emerald")
        assert run_id in runs and total == 2
        with session_factory() as session:
            assert corpus_stats(session).total_segments == 3


@pytest.mark.parametrize("how", ["trashed", "purged"])
def test_tag_stats_leave_out_a_hidden_recordings_highlights(
    session_factory: sessionmaker[Session], how: str
) -> None:
    with session_factory() as session:
        run_id, seg_id, _ = _seed_tagged_run(session)
        tag = _add_tag(session, "Key")
        _add_annotation(session, run_id, seg_id, [tag])
        media_id = session.get_one(PipelineRun, run_id).media_item_id
        session.commit()

    def count() -> int:
        with session_factory() as session:
            return sum(stat.count for stat in tag_stats(session))

    assert count() == 1
    _hide(session_factory, media_id, how)
    assert count() == 0
    _restore(session_factory, media_id)
    assert count() == 1


def _index(session: Session, run_id: uuid.UUID, text: str, chunk: int = 0) -> None:
    vector = [0.0] * TEXT_EMBEDDING_DIM
    vector[chunk % TEXT_EMBEDDING_DIM] = 1.0
    vector[(chunk * 7 + 3) % TEXT_EMBEDDING_DIM] += 0.5
    session.add(
        SegmentEmbedding(
            pipeline_run_id=run_id,
            embedding_space=EMBEDDING_SPACE,
            generation=1,
            chunk_index=chunk,
            start_seconds=0.0,
            end_seconds=4.0,
            speaker_label="S0",
            text_rendering="corrected",
            chunk_text=text,
            content_hash=hashlib.sha256(f"{chunk}:{text}".encode()).hexdigest(),
            embedding=vector,
        )
    )
    session.flush()


@pytest.mark.parametrize("how", ["trashed", "purged"])
def test_meaning_search_and_the_map_hide_a_hidden_recording(
    session_factory: sessionmaker[Session], how: str
) -> None:
    media_id, run_id = _seed_one(session_factory, ["The emerald city glowed."])
    points = semantic_layout.MIN_POINTS
    with session_factory() as session:
        for chunk in range(points):
            _index(session, run_id, "The emerald city glowed.", chunk)
        session.commit()

    def shown() -> tuple[set[uuid.UUID], int]:
        with session_factory() as session:
            meaning = {
                row.pipeline_run_id
                for row in session.execute(
                    with_run_joins(select(*base_columns(), SegmentEmbedding.pipeline_run_id))
                )
            }
            _points, total = semantic_layout._load_points(session, None)
            return meaning, total

    assert shown() == ({run_id}, points)
    with session_factory() as session:
        before = semantic_layout._layout_fingerprint(session, None)
    _hide(session_factory, media_id, how)
    assert shown() == (set(), 0)
    with session_factory() as session:
        # The cached map goes stale, so it is rebuilt without the recording.
        assert semantic_layout._layout_fingerprint(session, None) != before
    _restore(session_factory, media_id)
    assert shown() == ({run_id}, points)


# ---------------------------------------------------------------------------
# Item 5: Explore reads each recording's current run only
# ---------------------------------------------------------------------------


def test_explore_shows_a_line_once_for_a_recording_run_three_times(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as session:
        media = _media(session)
        older = [
            _add_run(
                session, media, ["Emerald at noon.", "Filler."], created_at=BASE + timedelta(i)
            )
            for i in range(2)
        ]
        current = _add_run(
            session, media, ["Emerald at noon.", "Filler."], created_at=BASE + timedelta(days=3)
        )
        # A newer run that failed replaces nothing.
        _add_run(
            session,
            media,
            ["Emerald at noon."],
            created_at=BASE + timedelta(days=4),
            status=RunStatus.FAILED,
        )
        session.commit()

    assert _hits(session_factory, "emerald") == ([current], 1)
    assert _hits(session_factory, '"emerald at noon"') == ([current], 1)
    with session_factory() as session:
        stats = corpus_stats(session)
        assert (stats.total_runs, stats.total_segments) == (1, 2)
        assert [run for run, _ in explore_query._corpus_documents(session)] == [current]

    # Archiving the current run hands the recording back to the newest older one.
    with session_factory() as session:
        session.get_one(PipelineRun, current).archived_at = BASE + timedelta(days=5)
        session.commit()
    assert _hits(session_factory, "emerald") == ([older[1]], 1)


# ---------------------------------------------------------------------------
# Quote board, Runs list, Home feed
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("how", ["trashed", "purged"])
def test_quote_board_hides_a_hidden_recordings_quotes(
    session_factory: sessionmaker[Session], how: str
) -> None:
    with session_factory() as session:
        project = Project(name=f"Project {uuid.uuid4()}")
        session.add(project)
        session.flush()
        folder = MediaFolder(path=f"folder-{uuid.uuid4()}", project_id=project.id)
        session.add(folder)
        session.flush()
        media = _media(session)
        media.media_folder_id = folder.id
        run_id = _add_run(session, media, ["The council debated."])
        seg_id = session.scalars(
            select(TranscriptSegment.id).where(TranscriptSegment.pipeline_run_id == run_id)
        ).one()
        session.add(
            SavedQuote(
                project_id=project.id,
                segment_id=seg_id,
                run_id=run_id,
                search_query="council",
                left_context="The ",
                hit="council",
                right_context=" debated.",
                speaker_name=None,
                media_title="interview",
                start_seconds=0.0,
                operator="op",
            )
        )
        session.commit()
        project_id, media_id = project.id, media.id

    def quotes() -> tuple[int, int]:
        with session_factory() as session:
            rows, total = saved_quotes.list_quotes(session, project_id)
            return len(rows), total

    assert quotes() == (1, 1)
    _hide(session_factory, media_id, how)
    assert quotes() == (0, 0)
    _restore(session_factory, media_id)
    assert quotes() == (1, 1)


@pytest.mark.parametrize("how", ["trashed", "purged"])
def test_runs_list_and_home_feed_hide_a_hidden_recording(
    session_factory: sessionmaker[Session], how: str
) -> None:
    media_id, run_id = _seed_one(session_factory, ["Hello."])
    with session_factory() as session:
        other = _media(session, "other")
        other_run = _add_run(session, other, ["Hi."])
        session.commit()

    def listed() -> tuple[set[uuid.UUID], set[uuid.UUID]]:
        with session_factory() as session:
            page = runs_query.list_runs(
                session, status=None, review=None, cursor=None, page_size=50, gates=GATES
            )
            feed = home_query.recent_activity(session, limit=20, gates=GATES)
            return {item.run_id for item in page.items}, {
                item.run_id for item in feed if item.run_id is not None
            }

    assert listed() == ({run_id, other_run}, {run_id, other_run})
    _hide(session_factory, media_id, how)
    assert listed() == ({other_run}, {other_run})
    with session_factory() as session:
        archived_view = runs_query.list_runs(
            session,
            status=None,
            review=None,
            cursor=None,
            page_size=50,
            gates=GATES,
            archived=True,
        )
        assert archived_view.items == []
    _restore(session_factory, media_id)
    assert listed() == ({run_id, other_run}, {run_id, other_run})


# ---------------------------------------------------------------------------
# Editor, claim and Restart
# ---------------------------------------------------------------------------


@pytest.fixture()
def client(session_factory: sessionmaker[Session], tmp_path: Path) -> TestClient:
    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        voxint_user=CREDS[0],
        voxint_password=CREDS[1],
        media_root=tmp_path,
        csrf_secret=_CSRF_KEY,
        voxint_api_key=API_KEY,
    )
    test_client = TestClient(create_app(settings=settings, session_factory=session_factory))
    test_client.auth = CREDS
    seed_onboarded(session_factory)
    return test_client


def test_editor_says_the_recording_is_in_the_trash(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    media_id, run_id = _seed_one(session_factory, ["A secret line."])
    _hide(session_factory, media_id, "trashed")

    page = client.get(f"/media/{media_id}/editor")
    assert page.status_code == 200
    assert "This recording is in the trash" in page.text
    assert 'href="/media?trashed=1"' in page.text
    assert "A secret line." not in page.text
    assert 'id="export-menu"' not in page.text
    # The old run link lands on the same page.
    assert "This recording is in the trash" in client.get(f"/runs/{run_id}/transcript").text

    claim = client.post(
        f"/media/{media_id}/editor/claim",
        data={"run_id": str(run_id), "csrf_token": mint_csrf_token(_CSRF_KEY, CSRF_CLAIM)},
    )
    assert claim.status_code == 409
    assert "in the trash" in claim.text

    _restore(session_factory, media_id)
    restored = client.get(f"/media/{media_id}/editor")
    assert restored.status_code == 200
    assert "This recording is in the trash" not in restored.text
    assert "A secret line." in restored.text


def test_editor_says_the_recording_was_permanently_deleted(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    media_id, _run_id = _seed_one(session_factory, ["A secret line."])
    _hide(session_factory, media_id, "purged")

    page = client.get(f"/media/{media_id}/editor")
    assert page.status_code == 410
    assert "This recording was permanently deleted" in page.text
    assert "A secret line." not in page.text
    assert 'id="export-menu"' not in page.text


def test_editor_of_a_fully_deleted_recording_names_no_path(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    # Emptying the trash now deletes the rows and scrubs the path (#901).
    media_id, _run_id = _seed_one(session_factory, ["A secret line."])
    _hide(session_factory, media_id, "purged")
    with session_factory() as session:
        delete_recording_data(session, media_id)
        session.commit()

    page = client.get(f"/media/{media_id}/editor")
    assert page.status_code == 410
    assert "Deleted recording" in page.text
    assert "voxint-purged" not in page.text
    assert "Its audio, transcript, rulings and quotes were deleted" in page.text


@pytest.mark.parametrize(
    ("how", "copy"),
    [
        ("trashed", "This recording is in the trash. Restore it from the trash"),
        ("purged", "This recording was permanently deleted, so it cannot be restarted"),
    ],
)
def test_restart_is_refused_for_a_hidden_recording(
    client: TestClient, session_factory: sessionmaker[Session], how: str, copy: str
) -> None:
    media_id, run_id = _seed_one(session_factory, ["Line."])
    _hide(session_factory, media_id, how)

    with session_factory() as session, pytest.raises(RunMediaGoneError) as exc:
        restart_run(session, run_id, from_stage=None)
    assert str(exc.value).startswith(copy)

    page = client.get(f"/runs/{run_id}")
    assert page.status_code == (410 if how == "purged" else 200)
    assert 'id="restart-form"' not in page.text
    assert 'id="media-gone"' in page.text

    response = client.post(
        f"/runs/{run_id}/restart",
        data={"revision": "0", "csrf_token": mint_csrf_token(_CSRF_KEY, CSRF_RESTART)},
    )
    assert response.status_code == 409
    assert copy in response.text
    with session_factory() as session:
        assert session.get_one(PipelineRun, run_id).status == RunStatus.COMPLETED.value

    _restore(session_factory, media_id)
    assert 'id="restart-form"' in client.get(f"/runs/{run_id}").text


def test_empty_trash_copy_says_everything_is_deleted(client: TestClient) -> None:
    page = client.get("/media?empty_trash_done=2&trashed=1&skipped=1")
    assert re.search(
        r"Permanently deleted 2 files, with their transcripts, rulings and quotes\. "
        r"1 file left in the trash: still processing, open in the editor, or running "
        r"a job\. Try again once that is done\.",
        page.text,
    )


# ---------------------------------------------------------------------------
# By-id access (#901 review): no content for a hidden recording's run
# ---------------------------------------------------------------------------

_BY_ID_READS = (
    "/runs/{run}/export.json",
    "/runs/{run}/transcript?read=1",
    "/runs/{run}/assets",
    "/runs/{run}/translation",
    "/runs/{run}/cleanup",
    "/runs/{run}/cleanup/status",
    "/media/{run}",
    "/media/{run}/peaks",
    "/review/{run}/export.txt",
    "/review/{run}/export.md",
    "/review/{run}/export.srt",
    "/review/{run}/export.vtt",
    "/review/{run}/export.json",
    "/review/{run}/export.rttm",
    "/review/{run}/annotations",
    "/review/{run}/annotations/export.md",
    "/review/{run}/word-marks",
    "/review/{run}/labels",
)
_RESTORED_READS = (
    "/runs/{run}/export.json",
    "/runs/{run}/transcript?read=1",
    "/review/{run}/export.txt",
    "/review/{run}/export.json",
)
_API_HEADERS = {"Authorization": f"Bearer {API_KEY}"}


@pytest.mark.parametrize(("how", "status"), [("trashed", 404), ("purged", 410)])
def test_by_id_reads_answer_without_content(
    client: TestClient, session_factory: sessionmaker[Session], how: str, status: int
) -> None:
    media_id, run_id = _seed_one(session_factory, [f"The {SECRET} spoke."])
    for path in _RESTORED_READS:
        shown = client.get(path.format(run=run_id))
        assert shown.status_code == 200, path
        assert SECRET in shown.text, path
    _hide(session_factory, media_id, how)

    for path in _BY_ID_READS:
        response = client.get(path.format(run=run_id))
        assert response.status_code == status, path
        assert SECRET not in response.text, path
    api = TestClient(client.app, headers=_API_HEADERS)
    api_reads = (f"/api/v1/runs/{run_id}", f"/api/v1/runs/{run_id}/transcript")
    for path in api_reads:
        response = api.get(path)
        assert response.status_code == status, path
        assert SECRET not in response.text, path
    # The run page is the gone page, and the redirects still land there.
    page = client.get(f"/runs/{run_id}")
    assert 'id="media-gone"' in page.text and SECRET not in page.text
    assert 'id="media-gone"' in client.get(f"/review/{run_id}").text
    assert 'id="media-gone"' in client.get(f"/runs/{run_id}/transcript").text

    _restore(session_factory, media_id)
    for path in _RESTORED_READS:
        response = client.get(path.format(run=run_id))
        assert response.status_code == 200, path
        assert SECRET in response.text, path
    for path in api_reads:
        assert api.get(path).status_code == 200, path


@pytest.mark.parametrize("how", ["trashed", "purged"])
def test_by_id_writes_are_refused_with_the_plain_reason(
    client: TestClient, session_factory: sessionmaker[Session], how: str
) -> None:
    with session_factory() as session:
        media = _media(session)
        run_id = _add_run(session, media, [f"The {SECRET} spoke."], status=RunStatus.FAILED)
        run = session.get_one(PipelineRun, run_id)
        run.current_stage = "transcribe"
        session.commit()
        media_id = media.id
    _hide(session_factory, media_id, how)

    for path, data in (
        (f"/runs/{run_id}/requeue", {"revision": "0"}),
        (f"/runs/{run_id}/assets/generate", {"kind": "summary"}),
        (f"/runs/{run_id}/translation/generate", {"target_language": "fr"}),
        (f"/runs/{run_id}/cleanup/generate", {}),
        (f"/review/{run_id}/claim", {}),
    ):
        response = client.post(path, data=data)
        assert response.status_code == 409, path
        assert "permanently deleted" in response.text or "in the trash" in response.text
        assert SECRET not in response.text
    # The service refuses Retry too (CLI and bulk retry call it directly).
    from voxint.ingest import requeue_failed_run

    with session_factory() as session, pytest.raises(RunMediaGoneError):
        requeue_failed_run(session, run_id)

    _restore(session_factory, media_id)
    with session_factory() as session:
        requeue_failed_run(session, run_id)
        session.commit()
        assert session.get_one(PipelineRun, run_id).status == RunStatus.QUEUED.value


# ---------------------------------------------------------------------------
# Project page, speaker profile, current-run rule for tags and meaning (#901
# review), and the tutorial's gone page
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("how", ["trashed", "purged"])
def test_project_insights_leave_out_a_hidden_recording(
    session_factory: sessionmaker[Session], how: str
) -> None:
    from voxint.api.project_insights import _canonical_project_runs

    with session_factory() as session:
        project = Project(name=f"Project {uuid.uuid4()}")
        session.add(project)
        session.flush()
        folder = MediaFolder(path=f"folder-{uuid.uuid4()}", project_id=project.id)
        session.add(folder)
        session.flush()
        media = _media(session)
        media.media_folder_id = folder.id
        run_id = _add_run(session, media, ["The council debated."])
        session.commit()
        project_id, media_id = project.id, media.id

    def runs() -> list[uuid.UUID]:
        with session_factory() as session:
            return [run for run, _, _ in _canonical_project_runs(session, project_id)]

    assert runs() == [run_id]
    _hide(session_factory, media_id, how)
    assert runs() == []
    _restore(session_factory, media_id)
    assert runs() == [run_id]


def test_speaker_profile_heard_in_leaves_out_a_trashed_recording(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    from tests.integration.test_review_counts_agree import _ground
    from tests.integration.test_review_counts_agree import _run as _labelled_run
    from voxint.db.models import Speaker

    with session_factory() as session:
        media = _media(session, "heardrecording")
        run_id = _labelled_run(session, media.id, at=BASE, labels=("S0",))
        speaker = Speaker(display_name="Audit Person")
        session.add(speaker)
        session.flush()
        _ground(session, run_id, "S0", speaker.id)
        session.commit()
        media_id, speaker_id = media.id, speaker.id

    def heard() -> bool:
        page = client.get(f"/speakers/{speaker_id}")
        assert page.status_code == 200
        return f"editor?run={run_id}" in page.text

    assert heard()
    _hide(session_factory, media_id, "trashed")
    assert not heard()
    _restore(session_factory, media_id)
    assert heard()


def test_tag_counts_and_meaning_search_read_the_current_run_only(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as session:
        media = _media(session)
        older = _add_run(session, media, ["Emerald at noon."], created_at=BASE)
        current = _add_run(
            session, media, ["Emerald at noon."], created_at=BASE + timedelta(days=1)
        )
        tag = _add_tag(session, "Key")
        for run in (older, current):
            seg = session.scalars(
                select(TranscriptSegment.id).where(TranscriptSegment.pipeline_run_id == run)
            ).one()
            _add_annotation(session, run, seg, [tag])
            _index(session, run, "Emerald at noon.")
        session.commit()

    with session_factory() as session:
        assert sum(stat.count for stat in tag_stats(session)) == 1
        found = {
            row.pipeline_run_id
            for row in session.execute(
                with_run_joins(select(*base_columns(), SegmentEmbedding.pipeline_run_id))
            )
        }
        assert found == {current}


def test_a_trashed_tutorial_says_how_to_take_the_tour(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    from voxint.tutorial.seed import TUTORIAL_SOURCE_PATH

    with session_factory() as session:
        media = MediaItem(source_path=TUTORIAL_SOURCE_PATH)
        session.add(media)
        session.flush()
        _add_run(session, media, ["Tour line."])
        _trash(media)
        session.commit()
        media_id = media.id
    page = client.get(f"/media/{media_id}/editor")
    assert "guided tour's recording. The tour cannot run" in page.text
    assert 'href="/media?trashed=1"' in page.text


@pytest.mark.parametrize("how", ["trashed", "purged"])
def test_voice_suggestions_never_name_a_hidden_recording(
    session_factory: sessionmaker[Session], how: str
) -> None:
    from types import SimpleNamespace
    from typing import cast

    from tests.integration.test_review_counts_agree import _auto_created
    from voxint.adjudication.resolver import LabelState
    from voxint.api.voice_suggestions import unnamed_suggestion_sources
    from voxint.db.models import Speaker

    with session_factory() as session:
        source = _media(session, "sourcerecording")
        source_run = _add_run(session, source, ["Hello."])
        here = _media(session, "thisrecording")
        here_run = _add_run(session, here, ["Hi."])
        voice = Speaker(display_name="Voice 3")
        session.add(voice)
        session.flush()
        _auto_created(session, source_run, "S0", voice.id)
        session.commit()
        source_id, here_run_id, voice_id = source.id, here_run, voice.id

    states = [
        cast(
            LabelState,
            SimpleNamespace(candidate_speaker_id=voice_id, candidate_speaker_name="Voice 3"),
        )
    ]

    def named() -> dict[uuid.UUID, str]:
        with session_factory() as session:
            run = session.get_one(PipelineRun, here_run_id)
            return unnamed_suggestion_sources(session, run, states)

    assert voice_id in named()
    _hide(session_factory, source_id, how)
    assert named() == {}
    _restore(session_factory, source_id)
    assert voice_id in named()


# ---------------------------------------------------------------------------
# Stopping work on a hidden recording (#901 delta review)
# ---------------------------------------------------------------------------


def test_a_trashed_recordings_open_job_can_be_cancelled(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    from voxint.api.csrf import CSRF_ASSETS_CANCEL
    from voxint.api.jobs_query import recent_aux_jobs
    from voxint.db.models import RunAssetJob

    media_id, run_id = _seed_one(session_factory, [f"The {SECRET} spoke."])
    with session_factory() as session:
        job = RunAssetJob(pipeline_run_id=run_id, asset_kind="summary", config={})
        session.add(job)
        session.commit()
        job_id = job.id
    _hide(session_factory, media_id, "trashed")

    with session_factory() as session:
        # Still listed, so the operator can find it and stop it.
        assert job_id in {j.id for j in recent_aux_jobs(session)}
    response = client.post(
        f"/runs/{run_id}/assets/{job_id}/cancel",
        data={"csrf_token": mint_csrf_token(_CSRF_KEY, CSRF_ASSETS_CANCEL)},
    )
    assert response.status_code == 200
    assert response.json() == {"cancelled": True}
    assert SECRET not in response.text
    with session_factory() as session:
        assert session.get_one(RunAssetJob, job_id).status == "cancelled"
        # A finished job of a hidden recording leaves the panel.
        assert job_id not in {j.id for j in recent_aux_jobs(session)}


def test_an_open_tab_can_release_its_claim_after_a_trash(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    from voxint.adjudication.slots import claim_run

    media_id, run_id = _seed_one(session_factory, ["Line."])
    with session_factory() as session:
        token = claim_run(session, run_id, reviewer=CREDS[0], ttl_seconds=600)
        session.commit()
    _hide(session_factory, media_id, "trashed")

    response = client.post(
        f"/review/{run_id}/release", data={"token": str(token)}, follow_redirects=False
    )
    assert response.status_code == 303
    with session_factory() as session:
        assert session.get_one(PipelineRun, run_id).review_claimed_by is None
