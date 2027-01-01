"""The media library page and its query (Console 2.0 P2a, #153) end to end.

The library lists every media file with its folder membership and latest-run
status. These tests pin the wiring the pure helpers cannot see: auth and the
onboarding gate, the aggregate's latest-run-per-file and archived-run exclusion,
the folder join, the sort allowlist's honest degrade, and the card/table view
toggle.
"""

import re
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session, sessionmaker

from tests.integration.conftest import ModelServices, seed_onboarded
from voxint.api.app import create_app
from voxint.api.media_query import media_library
from voxint.config import Settings
from voxint.db.models import (
    MediaFolder,
    MediaItem,
    MediaSourceMetadata,
    PipelineRun,
    RunStatus,
    SourceKind,
)
from voxint.speakers.matching import MatchingGates

_GATES = MatchingGates()

CREDS = ("reviewer", "s3cret")


def _make_client(
    session_factory: sessionmaker[Session],
    tmp_path: Path,
) -> TestClient:
    settings = Settings(
        voxint_user=CREDS[0],
        voxint_password=CREDS[1],
        media_root=tmp_path,
    )
    client = TestClient(create_app(settings=settings, session_factory=session_factory))
    client.auth = CREDS
    seed_onboarded(session_factory)
    return client


@pytest.fixture()
def client(session_factory: sessionmaker[Session], tmp_path: Path) -> TestClient:
    return _make_client(session_factory, tmp_path)


def _add_media(
    session: Session,
    *,
    source_path: str,
    title: str | None = None,
    folder_id: uuid.UUID | None = None,
    duration_seconds: float | None = None,
    size_bytes: int | None = None,
    created_at: datetime | None = None,
) -> MediaItem:
    media = MediaItem(
        source_path=source_path,
        media_folder_id=folder_id,
        duration_seconds=duration_seconds,
        size_bytes=size_bytes,
    )
    if created_at is not None:
        media.created_at = created_at
    session.add(media)
    session.flush()
    if title is not None:
        session.add(
            MediaSourceMetadata(
                media_item_id=media.id,
                source_kind=SourceKind.YTDLP.value,
                title=title,
                raw_schema_version=1,
                acquired_at=datetime.now(UTC),
            )
        )
    return media


def _add_run(
    session: Session,
    media: MediaItem,
    *,
    status: RunStatus,
    created_at: datetime | None = None,
    archived: bool = False,
) -> PipelineRun:
    run = PipelineRun(media_item_id=media.id, status=status.value)
    if created_at is not None:
        run.created_at = created_at
    if archived:
        run.archived_at = datetime.now(UTC)
    session.add(run)
    session.flush()
    return run


# ---- auth and onboarding ----------------------------------------------------


def test_media_requires_auth(session_factory: sessionmaker[Session], tmp_path: Path) -> None:
    client = _make_client(session_factory, tmp_path)
    client.auth = None
    assert client.get("/media").status_code == 401


def test_media_redirects_when_not_onboarded(
    session_factory: sessionmaker[Session], tmp_path: Path
) -> None:
    settings = Settings(
        voxint_user=CREDS[0],
        voxint_password=CREDS[1],
        media_root=tmp_path,
    )
    client = TestClient(create_app(settings=settings, session_factory=session_factory))
    client.auth = CREDS
    # No seed_onboarded: the onboarding gate sends an ordinary navigation to /setup.
    resp = client.get("/media", follow_redirects=False)
    assert resp.status_code == 303
    assert resp.headers["location"] == "/setup"


# ---- the page ---------------------------------------------------------------


def test_empty_library_states_it_honestly(client: TestClient) -> None:
    resp = client.get("/media")
    assert resp.status_code == 200
    assert "No media yet" in resp.text


def test_trashing_the_only_file_leaves_the_trash_reachable(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    # With every file trashed the active view is empty. The Trash and Archived
    # links must still render, or the operator has no way back to restore.
    with session_factory() as session:
        media = _add_media(session, source_path="incoming/only.wav")
        media.trashed_at = datetime.now(UTC)
        session.commit()

    resp = client.get("/media")
    assert resp.status_code == 200
    assert "only.wav" not in resp.text
    assert "Trash →" in resp.text
    assert "Archived →" in resp.text
    assert re.search(r'href="/media\?[^"]*trashed=1"', resp.text)
    assert re.search(r'href="/media\?[^"]*archived=1"', resp.text)

    trash = client.get("/media?sort=added&view=table&trashed=1")
    assert trash.status_code == 200
    assert "only.wav" in trash.text


def test_empty_trash_asks_before_deleting_permanently(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    with session_factory() as session:
        media = _add_media(session, source_path="incoming/doomed.wav")
        media.trashed_at = datetime.now(UTC)
        session.commit()

    resp = client.get("/media?trashed=1")
    assert resp.status_code == 200
    action = resp.text.index('action="/media/empty-trash"')
    form_tag = resp.text[resp.text.rindex("<form", 0, action) : resp.text.index(">", action)]
    # A permanent delete needs a confirm step, like the run page's derived-audio delete.
    assert 'onsubmit="return confirm(' in form_tag
    assert "cannot be undone" in form_tag


def test_library_lists_a_file_with_folder_and_status(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    with session_factory() as session:
        folder = MediaFolder(path="interviews", domain_pack="interview")
        session.add(folder)
        session.flush()
        media = _add_media(
            session,
            source_path="interviews/mayor.wav",
            title="Mayor interview",
            folder_id=folder.id,
            duration_seconds=3661.0,
            size_bytes=1024 * 1024,
        )
        _add_run(session, media, status=RunStatus.COMPLETED)
        session.commit()

    resp = client.get("/media")
    assert resp.status_code == 200
    body = resp.text
    assert "Mayor interview" in body
    assert "interviews" in body
    assert "1:01:01" in body  # format_duration
    # R3 grid table does not show file size (mockup omits the column).
    assert "reviewed" in body  # completed run with no unresolved labels


# ---- search + status filters -----------------------------------------------


def test_search_by_title(client: TestClient, session_factory: sessionmaker[Session]) -> None:
    with session_factory() as session:
        _add_media(session, source_path="incoming/alpha.wav", title="Alpha interview")
        _add_media(session, source_path="incoming/bravo.wav", title="Bravo briefing")
        session.commit()

    resp = client.get("/media?q=Alpha")
    assert "Alpha interview" in resp.text
    assert "Bravo briefing" not in resp.text


def test_search_by_source_path(client: TestClient, session_factory: sessionmaker[Session]) -> None:
    with session_factory() as session:
        _add_media(session, source_path="incoming/council-session.wav", title="Council audio")
        _add_media(session, source_path="incoming/other.wav", title="Other audio")
        session.commit()

    resp = client.get("/media?q=council-session")
    assert "Council audio" in resp.text
    assert "Other audio" not in resp.text


def test_search_by_folder_name(client: TestClient, session_factory: sessionmaker[Session]) -> None:
    with session_factory() as session:
        folder = MediaFolder(path="field-recordings")
        session.add(folder)
        session.flush()
        _add_media(
            session,
            source_path="incoming/one.wav",
            title="Field recording one",
            folder_id=folder.id,
        )
        _add_media(
            session,
            source_path="incoming/two.wav",
            title="Field recording two",
            folder_id=folder.id,
        )
        _add_media(session, source_path="incoming/studio.wav", title="Studio recording")
        session.commit()

    resp = client.get("/media?q=field-recordings")
    assert "Field recording one" in resp.text
    assert "Field recording two" in resp.text
    assert "Studio recording" not in resp.text


def test_search_case_insensitive(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    with session_factory() as session:
        _add_media(session, source_path="incoming/lower.wav", title="lowercase title")
        session.commit()

    resp = client.get("/media?q=LOWERCASE")
    assert "lowercase title" in resp.text


def test_search_empty_result(client: TestClient, session_factory: sessionmaker[Session]) -> None:
    with session_factory() as session:
        _add_media(session, source_path="incoming/present.wav", title="Present title")
        session.commit()

    resp = client.get("/media?q=does-not-exist")
    assert "No recordings match" in resp.text


def test_status_filter_needs_review(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    with session_factory() as session:
        review = _add_media(session, source_path="incoming/review.wav", title="Review me")
        done = _add_media(session, source_path="incoming/done.wav", title="Already done")
        _add_run(session, review, status=RunStatus.AWAITING_ADJUDICATION)
        _add_run(session, done, status=RunStatus.COMPLETED)
        session.commit()

    resp = client.get("/media?status=needs_review")
    assert "Review me" in resp.text
    assert "Already done" not in resp.text


def test_status_filter_failed(client: TestClient, session_factory: sessionmaker[Session]) -> None:
    with session_factory() as session:
        failed = _add_media(session, source_path="incoming/failed.wav", title="Failed item")
        running = _add_media(session, source_path="incoming/running.wav", title="Running item")
        _add_run(session, failed, status=RunStatus.FAILED)
        _add_run(session, running, status=RunStatus.RUNNING)
        session.commit()

    resp = client.get("/media?status=failed")
    assert "Failed item" in resp.text
    assert "Running item" not in resp.text


def test_status_filter_reviewed(client: TestClient, session_factory: sessionmaker[Session]) -> None:
    with session_factory() as session:
        done = _add_media(session, source_path="incoming/done.wav", title="Reviewed item")
        queued = _add_media(session, source_path="incoming/queued.wav", title="Queued item")
        _add_run(session, done, status=RunStatus.COMPLETED)
        _add_run(session, queued, status=RunStatus.QUEUED)
        session.commit()

    resp = client.get("/media?status=reviewed")
    assert "Reviewed item" in resp.text
    assert "Queued item" not in resp.text


def test_search_and_status_compose(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    with session_factory() as session:
        matching = _add_media(session, source_path="incoming/match.wav", title="Council match")
        wrong_status = _add_media(
            session, source_path="incoming/done.wav", title="Council completed"
        )
        wrong_search = _add_media(session, source_path="incoming/other.wav", title="Other failure")
        _add_run(session, matching, status=RunStatus.FAILED)
        _add_run(session, wrong_status, status=RunStatus.COMPLETED)
        _add_run(session, wrong_search, status=RunStatus.FAILED)
        session.commit()

    resp = client.get("/media?q=Council&status=failed")
    assert "Council match" in resp.text
    assert "Council completed" not in resp.text
    assert "Other failure" not in resp.text


def test_row_action_review_verb(client: TestClient, session_factory: sessionmaker[Session]) -> None:
    with session_factory() as session:
        media = _add_media(session, source_path="incoming/review.wav", title="Review action")
        _add_run(session, media, status=RunStatus.AWAITING_ADJUDICATION)
        session.commit()

    assert "Review →" in client.get("/media").text


def test_row_action_retry_verb(client: TestClient, session_factory: sessionmaker[Session]) -> None:
    with session_factory() as session:
        media = _add_media(session, source_path="incoming/retry.wav", title="Retry action")
        _add_run(session, media, status=RunStatus.FAILED)
        session.commit()

    assert "Retry →" in client.get("/media").text


def test_row_action_open_verb(client: TestClient, session_factory: sessionmaker[Session]) -> None:
    with session_factory() as session:
        media = _add_media(session, source_path="incoming/open.wav", title="Open action")
        _add_run(session, media, status=RunStatus.COMPLETED)
        session.commit()

    assert "Open →" in client.get("/media").text


def test_file_missing_plain_language(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    with session_factory() as session:
        _add_media(session, source_path="incoming/missing.wav", title="Missing original")
        session.commit()

    assert "Original file not found" in client.get("/media").text


# ---- the aggregate ----------------------------------------------------------


def test_latest_run_per_file_wins(
    session_factory: sessionmaker[Session],
) -> None:
    now = datetime.now(UTC)
    with session_factory() as session:
        media = _add_media(session, source_path="incoming/a.wav")
        _add_run(session, media, status=RunStatus.FAILED, created_at=now - timedelta(hours=2))
        _add_run(
            session,
            media,
            status=RunStatus.COMPLETED,
            created_at=now - timedelta(minutes=5),
        )
        session.commit()

        rows = media_library(session, gates=_GATES, limit=50).items
    assert len(rows) == 1
    # The newer (completed) run, not the older failed one.
    assert rows[0].latest_run_status == RunStatus.COMPLETED.value


def test_archived_runs_are_excluded(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as session:
        media = _add_media(session, source_path="incoming/b.wav")
        _add_run(session, media, status=RunStatus.COMPLETED, archived=True)
        session.commit()

        rows = media_library(session, gates=_GATES, limit=50).items
    assert len(rows) == 1
    # A file whose only run is archived reads as "not processed yet".
    assert rows[0].latest_run_id is None
    assert rows[0].latest_run_status is None


def test_media_with_no_run_has_no_status(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as session:
        _add_media(session, source_path="incoming/c.wav")
        session.commit()
        rows = media_library(session, gates=_GATES, limit=50).items
    assert rows[0].latest_run_id is None


def test_limit_truncates(session_factory: sessionmaker[Session]) -> None:
    with session_factory() as session:
        _add_media(session, source_path="incoming/d1.wav")
        _add_media(session, source_path="incoming/d2.wav")
        session.commit()
        rows = media_library(session, gates=_GATES, limit=1).items
    assert len(rows) == 1


# ---- sort + view ------------------------------------------------------------


def test_sort_by_name_orders_alphabetically(
    session_factory: sessionmaker[Session],
) -> None:
    now = datetime.now(UTC)
    with session_factory() as session:
        # Zed added most recently (would lead the default "added" sort); Alpha
        # added first. Sorting by name must put Alpha before Zed regardless.
        _add_media(
            session,
            source_path="incoming/zed.wav",
            title="Zed",
            created_at=now,
        )
        _add_media(
            session,
            source_path="incoming/alpha.wav",
            title="Alpha",
            created_at=now - timedelta(hours=1),
        )
        session.commit()
        by_name = [
            r.source_title
            for r in media_library(session, gates=_GATES, sort="name", limit=50).items
        ]
        by_added = [
            r.source_title
            for r in media_library(session, gates=_GATES, sort="added", limit=50).items
        ]
    assert by_name == ["Alpha", "Zed"]
    assert by_added == ["Zed", "Alpha"]


def test_unknown_sort_degrades_to_default_not_422(client: TestClient) -> None:
    resp = client.get("/media?sort=bogus")
    assert resp.status_code == 200


def test_table_view_renders_a_table(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    with session_factory() as session:
        _add_media(session, source_path="incoming/e.wav", title="Table me")
        session.commit()
    resp = client.get("/media?view=table")
    assert resp.status_code == 200
    assert "grid-table" in resp.text


def test_table_hides_the_items_column_without_folder_rows(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    """#893: ITEMS counts a folder's recordings. With no folder rows it was a
    column of dashes, so it is left out, header and cells alike."""
    with session_factory() as session:
        _add_media(session, source_path="incoming/g.wav", title="No folder")
        session.commit()
    body = client.get("/media?view=table").text
    assert "<span>ITEMS</span>" not in body
    assert "grid-template-columns: 2.2rem 1fr auto auto auto auto;" in body
    grid = body[body.index('aria-label="Media library"') :]
    assert 'class="num gt-narrow-hide"' not in grid


def test_table_items_column_counts_folders_and_leaves_files_empty(
    client: TestClient, _seeded_folders: tuple[uuid.UUID, uuid.UUID]
) -> None:
    body = client.get("/media?view=table").text
    assert "<span>ITEMS</span>" in body
    assert "grid-template-columns: 2.2rem 1fr auto auto auto auto auto;" in body
    assert '<span class="num" data-label="Items">3</span>' in body
    assert '<span class="num gt-narrow-hide">—</span>' not in body
    assert '<span class="num gt-narrow-hide"></span>' in body


def test_unknown_view_degrades_to_table(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    with session_factory() as session:
        _add_media(session, source_path="incoming/f.wav", title="Card me")
        session.commit()
    resp = client.get("/media?view=bogus")
    assert resp.status_code == 200
    assert "grid-table" in resp.text


# ---- cards drill-down (PR #341) ---------------------------------------------


@pytest.fixture()
def _seeded_folders(
    session_factory: sessionmaker[Session],
) -> tuple[uuid.UUID, uuid.UUID]:
    """Two folders with media items; returns (interviews_id, lectures_id)."""
    with session_factory() as session:
        f_int = MediaFolder(path="interviews")
        f_lec = MediaFolder(path="lectures")
        session.add_all([f_int, f_lec])
        session.flush()
        for i in range(3):
            _add_media(
                session,
                source_path=f"interviews/rec_{i}.wav",
                folder_id=f_int.id,
                duration_seconds=60.0 * (i + 1),
            )
        _add_media(
            session,
            source_path="lectures/lec_1.mp3",
            folder_id=f_lec.id,
            duration_seconds=3600.0,
        )
        _add_media(session, source_path="misc/unfiled.flac")
        session.commit()
        return f_int.id, f_lec.id


def test_cards_top_level_shows_folder_cards(
    client: TestClient, _seeded_folders: tuple[uuid.UUID, uuid.UUID]
) -> None:
    f_int, f_lec = _seeded_folders
    resp = client.get("/media?view=cards")
    assert resp.status_code == 200
    body = resp.text
    assert "media-folder-card" in body
    assert f"open={f_int}" in body
    assert f"open={f_lec}" in body
    assert "Unfiled" in body
    # Top-level: no drill-down back link or folder-contents region
    assert "All folders" not in body
    assert 'aria-label="Folder contents"' not in body


def test_cards_drilldown_valid_folder(
    client: TestClient, _seeded_folders: tuple[uuid.UUID, uuid.UUID]
) -> None:
    f_int, _ = _seeded_folders
    resp = client.get(f"/media?view=cards&open={f_int}")
    assert resp.status_code == 200
    body = resp.text
    assert 'aria-label="Folder contents"' in body
    assert "interviews" in body
    assert "All folders" in body
    assert "rec_0.wav" in body
    assert "rec_1.wav" in body
    assert "rec_2.wav" in body
    assert "unfiled.flac" not in body


def test_cards_drilldown_invalid_uuid_falls_back(
    client: TestClient, _seeded_folders: tuple[uuid.UUID, uuid.UUID]
) -> None:
    bogus = uuid.uuid4()
    resp = client.get(f"/media?view=cards&open={bogus}")
    assert resp.status_code == 200
    body = resp.text
    assert "All folders" not in body
    assert "media-folder-card" in body


def test_cards_drilldown_non_uuid_falls_back(
    client: TestClient, _seeded_folders: tuple[uuid.UUID, uuid.UUID]
) -> None:
    resp = client.get("/media?view=cards&open=not-a-uuid")
    assert resp.status_code == 200
    body = resp.text
    assert "All folders" not in body
    assert "media-folder-card" in body


def test_cards_drilldown_sort_links_carry_open(
    client: TestClient, _seeded_folders: tuple[uuid.UUID, uuid.UUID]
) -> None:
    f_int, _ = _seeded_folders
    resp = client.get(f"/media?view=cards&sort=name&open={f_int}")
    assert resp.status_code == 200
    body = resp.text
    for sort_key in ("added", "name", "duration", "size"):
        assert f"sort={sort_key}&view=cards&open={f_int}" in body


def test_cards_drilldown_hidden_input_preserves_open(
    client: TestClient, _seeded_folders: tuple[uuid.UUID, uuid.UUID]
) -> None:
    f_int, _ = _seeded_folders
    resp = client.get(f"/media?view=cards&open={f_int}")
    assert resp.status_code == 200
    assert f'name="open" value="{f_int}"' in resp.text


def test_cards_open_ignored_in_table_view(
    client: TestClient, _seeded_folders: tuple[uuid.UUID, uuid.UUID]
) -> None:
    f_int, _ = _seeded_folders
    resp = client.get(f"/media?view=table&open={f_int}")
    assert resp.status_code == 200
    body = resp.text
    assert "All folders" not in body
    assert 'aria-label="Folder contents"' not in body
    assert "grid-table" in body


def test_cards_top_level_has_selection_affordances(
    client: TestClient, _seeded_folders: tuple[uuid.UUID, uuid.UUID]
) -> None:
    resp = client.get("/media?view=cards")
    assert resp.status_code == 200
    body = resp.text
    # The unfiled item card carries its own checkbox inside the bulk form,
    # and the section has a select-all box plus the (hidden) action bar.
    assert 'class="media-card-check"' in body
    assert 'name="media_id"' in body
    assert 'data-select-all-box aria-label="Select all"' in body
    assert "data-action-bar" in body


def test_cards_drilldown_has_selection_affordances(
    client: TestClient, _seeded_folders: tuple[uuid.UUID, uuid.UUID]
) -> None:
    f_int, _ = _seeded_folders
    resp = client.get(f"/media?view=cards&open={f_int}")
    assert resp.status_code == 200
    body = resp.text
    # Every in-folder row is selectable and the folder view has select-all.
    assert body.count('name="media_id"') == 3
    assert 'data-select-all-box aria-label="Select all"' in body
    assert "data-action-bar" in body


@pytest.mark.parametrize("sort", ["added", "name", "duration", "size"])
def test_keyset_pages_cover_ties_and_nulls(
    session_factory: sessionmaker[Session],
    sort: str,
) -> None:
    """Small pages retain every row once, including ties and the NULL tail."""
    from voxint.api.media_query import MediaCursor, media_library_count

    with session_factory() as session:
        for index in range(7):
            _add_media(
                session,
                source_path=f"pagination-{index}.wav",
                title="Same" if index < 4 else None,
                duration_seconds=10.0 if index < 4 else None,
                size_bytes=100 if index < 4 else None,
                created_at=datetime(2026, 9, 17, tzinfo=UTC),
            )
        session.commit()
        expected = media_library(session, gates=_GATES, sort=sort, limit=50)
        assert expected.total_count == media_library_count(session, gates=_GATES) == 7
        assert expected.next_cursor is None
        seen = []
        cursor = None
        for _ in range(4):
            page = media_library(session, gates=_GATES, sort=sort, limit=2, cursor=cursor)
            seen.extend(row.id for row in page.items)
            assert page.total_count == 7
            cursor = page.next_cursor
            if cursor is None:
                break
            assert cursor.created_at.tzinfo == UTC
            cursor = MediaCursor.decode(cursor.encode())
        assert cursor is None
        assert seen == [row.id for row in expected.items]
        assert len(set(seen)) == 7
        mismatch = MediaCursor(
            "size" if sort != "size" else "name", "0", datetime.now(UTC), uuid.uuid4()
        )
        first = media_library(session, gates=_GATES, sort=sort, limit=2, cursor=mismatch)
        assert first.items == expected.items[:2]
        filtered = media_library(session, gates=_GATES, sort=sort, limit=2, search="Same")
        assert filtered.total_count == 4
        assert len(filtered.items) == 2


# ---- the media root as a folder (UX audit B4) -------------------------------


def test_media_root_folder_reads_as_media_folder_and_opens(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    # The media root is registered as path "."; it must never show as a bare
    # dot, and its "Open" link must lead somewhere without JavaScript.
    with session_factory() as session:
        root = MediaFolder(path=".")
        session.add(root)
        session.flush()
        media = _add_media(
            session, source_path="clip.wav", folder_id=root.id, duration_seconds=11.0
        )
        _add_run(session, media, status=RunStatus.COMPLETED)
        session.commit()
        root_id = root.id

    body = client.get("/media").text
    assert "<span>Media folder</span>" in body
    assert "<span>.</span>" not in body
    assert 'aria-label="Expand Media folder"' in body
    assert 'href="#"' not in body
    assert f'href="/media?view=cards&amp;open={root_id}"' in body
    # The upload picker names it the same way.
    assert f'<option value="{root_id}">Media folder</option>' in body
    # An 11 s library reads "11 s", not "0 min" (UX audit B7).
    assert "1 recording · 11 s" in body

    opened = client.get(f"/media?view=cards&open={root_id}")
    assert opened.status_code == 200
    assert ">.<" not in opened.text


# ---- same-name recordings and the upload panel copy (#872) -------------------


@pytest.mark.parametrize("view", ["table", "cards"])
def test_two_recordings_with_one_name_show_when_each_was_added(
    client: TestClient, session_factory: sessionmaker[Session], view: str
) -> None:
    first = datetime(2026, 12, 26, 14, 5, tzinfo=UTC)
    with session_factory() as session:
        a = _add_media(session, source_path="incoming/aaa/smoke.wav", created_at=first)
        b = _add_media(
            session,
            source_path="incoming/bbb/smoke.wav",
            created_at=first + timedelta(minutes=9),
        )
        _add_media(session, source_path="incoming/ccc/only.wav", created_at=first)
        for media in (a, b):
            _add_run(session, media, status=RunStatus.COMPLETED)
        session.commit()

    page = client.get(f"/media?view={view}")

    assert page.status_code == 200
    assert "smoke.wav (added 26 Dec 2026, 14:05 UTC)" in page.text
    assert "smoke.wav (added 26 Dec 2026, 14:14 UTC)" in page.text
    assert "only.wav (added" not in page.text


def test_upload_panel_copy_is_plain(client: TestClient) -> None:
    page = client.get("/media?add=upload")

    assert page.status_code == 200
    assert "Use a folder's settings (optional)" in page.text
    assert "No folder: use your main settings" in page.text
    assert "Settings folder (optional)" not in page.text
    assert "global settings" not in page.text
    # The upload row reports what it did, not a run state that goes stale
    # while the library row moves on to Running.
    assert "'Sent for transcription'" in page.text
    assert "Queued for transcription" not in page.text
    # A deferred upload is not counted as sent (review L3): the summary
    # reports it as saved to start later, as its row does (#893).
    assert "' saved to start later'" in page.text
    assert "waiting for the worker" not in page.text
    # One added file is "it", not "them"; the deferred row ends with a period.
    assert "' The library below now lists it.'" in page.text
    assert (
        "so it stays queued and starts on its own once the job queue is back,"
        " within about an hour.'" in page.text
    )
    assert "(queued - waiting) + ' of ' + batch.length + ' sent for transcription'" in page.text


# ---- phone layout (#872) -------------------------------------------------------


def test_table_view_keeps_select_all_outside_the_hidden_header(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    """Phones hide the table header, so the table view also renders a
    phone-only Select all above the rows, bound by the same hook."""
    with session_factory() as session:
        _add_media(session, source_path="incoming/p1.wav")
        session.commit()
    body = client.get("/media?view=table").text

    phone_select = re.search(
        r'<label class="gt-phone-only[^"]*">\s*<input type="checkbox" data-select-all-box[^>]*>'
        r"\s*Select all\s*</label>",
        body,
    )
    assert phone_select is not None
    assert body.count('<input type="checkbox" data-select-all-box') == 2
    # Every select-all box drives the selection, not only the first one.
    assert "querySelectorAll('[data-select-all-box]')" in body


def test_trash_rows_label_their_age_on_phones(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    with session_factory() as session:
        media = _add_media(session, source_path="incoming/gone.wav")
        media.trashed_at = datetime.now(UTC)
        session.commit()
    body = client.get("/media?view=table&trashed=1").text

    assert 'data-label="Trashed"' in body


@pytest.mark.parametrize("view", ["table", "cards"])
def test_trash_rows_only_open(
    client: TestClient, session_factory: sessionmaker[Session], view: str
) -> None:
    """#901: the trash asks for nothing, so a failed or unreviewed run there
    offers neither Retry nor Review, only Open."""
    with session_factory() as session:
        for name, status in (
            ("failed", RunStatus.FAILED),
            ("review", RunStatus.AWAITING_ADJUDICATION),
        ):
            media = _add_media(session, source_path=f"incoming/{name}.wav")
            _add_run(session, media, status=status)
            media.trashed_at = datetime.now(UTC)
        session.commit()
    body = client.get(f"/media?view={view}&trashed=1").text

    assert "Retry →" not in body and "Review →" not in body
    if view == "table":
        assert body.count("Open →</a>") == 2


def test_folder_rows_label_their_item_count_on_phones(
    client: TestClient, _seeded_folders: tuple[uuid.UUID, uuid.UUID]
) -> None:
    body = client.get("/media?view=table").text

    assert re.search(r'<span class="num" data-label="Items">3</span>', body)


def test_a_same_named_recording_on_another_page_still_qualifies(
    session_factory: sessionmaker[Session], tmp_path: Path
) -> None:
    """Kimi review (#872): the match uses the whole library, not the page."""
    first = datetime(2026, 12, 26, 14, 5, tzinfo=UTC)
    with session_factory() as session:
        _add_media(session, source_path="incoming/aaa/smoke.wav", created_at=first)
        for i in range(3):
            _add_media(
                session,
                source_path=f"incoming/f{i}/filler{i}.wav",
                created_at=first + timedelta(hours=1 + i),
            )
        _add_media(
            session,
            source_path="incoming/bbb/smoke.wav",
            created_at=first + timedelta(hours=9),
        )
        session.commit()
    settings = Settings(
        voxint_user=CREDS[0],
        voxint_password=CREDS[1],
        media_root=tmp_path,
        media_page_size=2,
    )
    client = TestClient(create_app(settings=settings, session_factory=session_factory))
    client.auth = CREDS
    seed_onboarded(session_factory)

    page = client.get("/media?view=table").text

    # Newest first: page one holds the later smoke.wav and one filler, so the
    # earlier smoke.wav is on a later page.
    assert "smoke.wav (added 26 Dec 2026, 23:05 UTC)" in page
    assert "14:05 UTC" not in page


def test_folder_options_name_the_project_without_an_em_dash(
    session_factory: sessionmaker[Session], tmp_path: Path
) -> None:
    """Review L6 (#872): "day1, Oral history", not "day1 \u2014 Oral history"."""
    from voxint.db.models import Project

    with session_factory() as session:
        project = Project(name="Oral history")
        session.add(project)
        session.flush()
        session.add(MediaFolder(path="day1", project_id=project.id))
        _add_media(session, source_path="day1/a.wav")
        session.commit()
    settings = Settings(
        voxint_user=CREDS[0],
        voxint_password=CREDS[1],
        media_root=tmp_path,
        console_projects_enabled=True,
    )
    client = TestClient(create_app(settings=settings, session_factory=session_factory))
    client.auth = CREDS
    seed_onboarded(session_factory)

    page = client.get("/media?add=upload").text

    assert re.search(r"<option value=\"[^\"]+\">day1, Oral history</option>", page)
    assert "day1 \u2014 Oral history" not in page


def test_upload_panel_warns_before_a_file_is_sent_when_transcription_is_down(
    client: TestClient, model_services: ModelServices
) -> None:
    """#893: the upload panel said nothing while the transcriber was down."""
    model_services.down = {"transcription"}
    page = client.get("/media?add=upload").text
    panel = page.split('id="upload-panel"', 1)[1].split("</div>\n\n", 1)[0]
    assert 'data-degraded="transcription"' in panel
    assert "<strong>Transcription is paused.</strong>" in panel
    assert "The transcription service is not ready." in panel
    assert panel.index("data-degraded") < panel.index('action="/media/submit"')

    model_services.down = set()
    assert "data-degraded" not in client.get("/media?add=upload").text


def test_a_typed_media_trash_address_opens_the_trash(client: TestClient) -> None:
    # #935: /media/trash fell through to the audio route's uuid check and
    # answered with raw JSON.
    resp = client.get("/media/trash", follow_redirects=False)
    assert resp.status_code == 303
    assert resp.headers["location"] == "/media?trashed=1"
    page = client.get("/media/trash")
    assert page.status_code == 200
    assert "text/html" in page.headers["content-type"]
    # The trash view itself, not the library: its empty state is the trash's.
    assert "Trash is empty." in page.text
