"""POST /media/submit and /media/fetch — the P2b library ingest (issue #154).

Acceptance AC-1: upload and URL ingestion from /media produce IDENTICAL
media_items/pipeline_runs rows to the broker-free backends they wrap
(submit_upload/submit_url). These tests submit the same bytes/URL through the
route and straight through the backend and diff the durable columns (the legacy
/runs forms this once compared against were removed in #682). They also pin the
/media redirect (back to the library, not /runs) and the JSON contract. Needs the
real Postgres test DB, so skipped without VOXINT_TEST_DATABASE_URL.
"""

import hashlib
import io
import re
import uuid
import wave
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from tests.integration.conftest import seed_onboarded
from voxint.api.app import create_app
from voxint.api.csrf import CSRF_MEDIA_FETCH, CSRF_MEDIA_SUBMIT, mint_csrf_token
from voxint.config import Settings
from voxint.db.models import MediaItem, PipelineRun, RunStatus
from voxint.ingest import submit_upload, submit_url

CREDS = ("reviewer", "s3cret")
_CSRF_KEY = "media-ingest-test-csrf-key"
_URL = "https://example.com/audio.mp3"
_MAX_BYTES = 10 * 1024 * 1024


def _data(action: str, **fields: str) -> dict[str, str]:
    """Form fields with a valid CSRF token for ``action`` merged in."""
    return {"csrf_token": mint_csrf_token(_CSRF_KEY, action), **fields}


def _wav_bytes(seconds: float = 0.02) -> bytes:
    frames = int(16000 * seconds)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(b"\x00\x00" * frames)
    return buf.getvalue()


def _make_client(
    session_factory: sessionmaker[Session],
    media_root: Path,
) -> TestClient:
    settings = Settings(
        voxint_user=CREDS[0],
        voxint_password=CREDS[1],
        media_root=media_root,
        upload_max_bytes=_MAX_BYTES,
        ytdlp_enabled=True,
        csrf_secret=_CSRF_KEY,
    )
    client = TestClient(create_app(settings=settings, session_factory=session_factory))
    client.auth = CREDS
    seed_onboarded(session_factory)
    return client


@pytest.fixture()
def client(session_factory: sessionmaker[Session], tmp_path: Path) -> TestClient:
    return _make_client(session_factory, tmp_path)


@pytest.fixture()
def published(monkeypatch: pytest.MonkeyPatch) -> list[uuid.UUID]:
    calls: list[uuid.UUID] = []
    monkeypatch.setattr(
        "voxint.api.routers.deps._publish_run",
        lambda run_id, **_kwargs: calls.append(run_id),
    )

    from voxint.ingest.service import SubmissionResult

    def _record_publish(self: SubmissionResult) -> bool:
        calls.append(self.run_id)
        return True

    monkeypatch.setattr(SubmissionResult, "publish", _record_publish)
    return calls


def _media_and_run(
    session: Session, source_path: str
) -> tuple[MediaItem, PipelineRun]:
    media = session.execute(
        select(MediaItem).where(MediaItem.source_path == source_path)
    ).scalar_one()
    run = session.execute(
        select(PipelineRun)
        .where(PipelineRun.media_item_id == media.id)
        .order_by(PipelineRun.created_at.desc())
        .limit(1)
    ).scalar_one()
    return media, run


def test_media_upload_matches_the_ingest_backend(
    client: TestClient,
    session_factory: sessionmaker[Session],
    tmp_path: Path,
    published: list[uuid.UUID],
) -> None:
    body = _wav_bytes()
    reference_sub, media_sub = uuid.uuid4().hex, uuid.uuid4().hex

    # The reference: the same bytes straight through the backend the route wraps.
    with session_factory() as session:
        submit_upload(
            session,
            stream=io.BytesIO(body),
            filename="clip.wav",
            submission_id=reference_sub,
            media_root=tmp_path,
            max_bytes=_MAX_BYTES,
        )
        session.commit()

    media = client.post(
        "/media/submit",
        files={"file": ("clip.wav", body, "audio/wav")},
        data=_data(CSRF_MEDIA_SUBMIT, submission_id=media_sub),
        follow_redirects=False,
    )
    assert media.status_code == 303
    # The library ingest returns to /media, not the run page.
    assert media.headers["location"] == "/media?submitted=1"

    with session_factory() as session:
        m_ref, r_ref = _media_and_run(session, f"incoming/{reference_sub}/clip.wav")
        m_media, r_media = _media_and_run(session, f"incoming/{media_sub}/clip.wav")
        # Identical durable content: the differing leg is only the uuid namespace.
        assert m_media.sha256 == m_ref.sha256 == hashlib.sha256(body).hexdigest()
        assert m_media.size_bytes == m_ref.size_bytes == len(body)
        assert m_media.media_folder_id is None and m_ref.media_folder_id is None
        assert r_media.status == r_ref.status == RunStatus.QUEUED.value
        assert r_media.domain_pack == r_ref.domain_pack
        media_run_id = r_media.id
    # Only the route publishes (the reference never enqueued), exactly once.
    assert published == [media_run_id]


def test_media_fetch_matches_the_ingest_backend(
    client: TestClient,
    session_factory: sessionmaker[Session],
    published: list[uuid.UUID],
) -> None:
    reference_sub, media_sub = uuid.uuid4().hex, uuid.uuid4().hex

    with session_factory() as session:
        submit_url(session, url=_URL, submission_id=reference_sub)
        session.commit()

    media = client.post(
        "/media/fetch",
        data=_data(CSRF_MEDIA_FETCH, url=_URL, submission_id=media_sub),
        follow_redirects=False,
    )
    assert media.status_code == 303
    assert media.headers["location"] == "/media?submitted=1"

    with session_factory() as session:
        m_ref, r_ref = _media_and_run(session, f"incoming/{reference_sub}/source")
        m_media, r_media = _media_and_run(session, f"incoming/{media_sub}/source")
        assert m_media.source_url == m_ref.source_url == _URL
        assert m_media.media_folder_id is None and m_ref.media_folder_id is None
        assert r_media.status == r_ref.status == RunStatus.QUEUED.value
        assert r_media.domain_pack == r_ref.domain_pack
        media_run_id = r_media.id
    assert published == [media_run_id]


def test_media_upload_json_replay_returns_same_media_id(
    client: TestClient, published: list[uuid.UUID]
) -> None:
    """A same-submission re-POST (a retried upload) names the same recording."""
    body = _wav_bytes()
    sub_id = uuid.uuid4().hex
    ids = []
    for _ in range(2):
        resp = client.post(
            "/media/submit",
            files={"file": ("clip.wav", body, "audio/wav")},
            data=_data(CSRF_MEDIA_SUBMIT, submission_id=sub_id),
            headers={"Accept": "application/json"},
            follow_redirects=False,
        )
        assert resp.status_code == 200
        ids.append((resp.json()["media_id"], resp.json()["run_id"]))
    assert ids[0] == ids[1]
    # The library region the panel re-fetches now lists the upload.
    page = client.get("/media").text
    assert "clip.wav" in page[page.index('<div id="media-library">') :]


def _panel_tag(body: str, panel_id: str) -> str:
    start = body.index(f'<div id="{panel_id}"')
    return body[start : body.index(">", start) + 1]


@pytest.mark.parametrize("add", ["upload", "server", "fetch"])
def test_media_add_param_opens_that_panel(client: TestClient, add: str) -> None:
    """?add=<panel> renders that Add-media panel open server-side (no JS needed);
    the other panels stay hidden."""
    body = client.get(f"/media?add={add}").text
    for panel in ("upload", "server", "fetch"):
        tag = _panel_tag(body, f"{panel}-panel")
        assert ("hidden" in tag) is (panel != add), tag


@pytest.mark.parametrize("add", ["", "bogus", "upload-panel"])
def test_media_add_param_unknown_opens_nothing(client: TestClient, add: str) -> None:
    body = client.get(f"/media?add={add}").text
    for panel in ("upload", "server", "fetch"):
        assert "hidden" in _panel_tag(body, f"{panel}-panel")


def test_media_upload_choose_button_markup(client: TestClient) -> None:
    """The styled "Choose files" control is a real button, rendered hidden for the
    no-JS page (the script reveals it). The drop zone is a div and only its text
    is the file input's label, since a label may not also contain the button."""
    body = client.get("/media?add=upload").text
    assert (
        '<button type="button" class="dropzone-button" data-dropzone-button '
        'data-panel-focus hidden>Choose files</button>'
    ) in body
    assert (
        '<div class="dropzone" data-dropzone><label for="upload-file" data-dropzone-label>'
    ) in body
    assert (
        '<input id="upload-file" type="file" name="file" required data-panel-focus autofocus>'
    ) in body


def _panel_html(body: str, panel_id: str) -> str:
    """One Add-media panel's markup: they render in order, the fetch panel last."""
    start = body.index(f'<div id="{panel_id}"')
    following = {"upload-panel": '<div id="server-panel"', "server-panel": '<div id="fetch-panel"'}
    end = body.index(following[panel_id], start) if panel_id in following else body.index(
        "</form>", start
    )
    return body[start:end]


def _focus_targets(html: str) -> list[str]:
    """The tags a panel marks as where keyboard focus lands (#901)."""
    return re.findall(r"<[a-z]+ [^>]*\bdata-panel-focus\b[^>]*>", html)


# The control each panel focuses, with and without JavaScript (#901). The upload
# panel's script-made button takes focus when the script runs; the file input
# it hides takes it without JavaScript.
_PANEL_FOCUS = {
    "upload": ['data-dropzone-button', 'id="upload-file"'],
    "server": ['id="register-folder-path"'],
    "fetch": ['type="url"'],
}


@pytest.mark.parametrize("add", ["upload", "server", "fetch"])
def test_media_panels_mark_where_focus_lands(client: TestClient, add: str) -> None:
    """#901: each panel marks its own control, and the panel ?add= opens also
    autofocuses it, so focus lands there without JavaScript too."""
    body = client.get(f"/media?add={add}").text
    for panel, expected in _PANEL_FOCUS.items():
        targets = _focus_targets(_panel_html(body, f"{panel}-panel"))
        assert len(targets) == len(expected), targets
        for tag, marker in zip(targets, expected, strict=True):
            assert marker in tag
        # Only the open panel's native control autofocuses: never the button
        # the script reveals, and never a closed panel's control.
        autofocused = [tag for tag in targets if re.search(r"\bautofocus\b", tag)]
        assert len(autofocused) == (1 if panel == add else 0), autofocused
        if autofocused:
            assert expected[-1] in autofocused[0]
    assert len(re.findall(r"<[a-z]+ [^>]*\bautofocus\b[^>]*>", body)) == 1


def test_media_library_region_wraps_empty_state(client: TestClient) -> None:
    """The upload panel re-fetches #media-library after a batch, so the region
    must exist even for an empty library (a first upload) and hold the rows."""
    body = client.get("/media").text
    assert '<div id="media-library">' in body
    region = body[body.index('<div id="media-library">') :]
    assert "No media yet." in region


def test_media_forms_render_with_picker(client: TestClient) -> None:
    body = client.get("/media").text
    assert 'action="/media/submit"' in body
    assert 'action="/media/fetch"' in body
    # The settings-folder picker says where each mode saves the recording:
    # both land in Voxint's incoming folder, never in the folder picked (#901).
    assert 'name="media_folder_id"' in body
    assert "The file stays where it is." not in body
    upload = body[body.index('id="upload-panel"') : body.index('id="server-panel"')]
    fetch = body[body.index('id="fetch-panel"') :]
    assert "The upload is saved in Voxint's incoming folder, not in the folder you pick." in upload
    assert "The download is saved in Voxint's incoming folder" in fetch
    assert "The upload is saved" not in fetch


def test_media_upload_json_success(
    client: TestClient,
    session_factory: sessionmaker[Session],
    published: list[uuid.UUID],
) -> None:
    """Accept: application/json returns a JSON body instead of a 303 redirect."""
    body = _wav_bytes()
    sub_id = uuid.uuid4().hex
    resp = client.post(
        "/media/submit",
        files={"file": ("clip.wav", body, "audio/wav")},
        data=_data(CSRF_MEDIA_SUBMIT, submission_id=sub_id),
        headers={"Accept": "application/json"},
        follow_redirects=False,
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["ok"] is True
    assert data["enqueue"] == "published"
    run_id = uuid.UUID(data["run_id"])
    with session_factory() as session:
        media, run = _media_and_run(session, f"incoming/{sub_id}/clip.wav")
        assert run.id == run_id
        assert run.status == RunStatus.QUEUED.value
        # The upload panel builds each finished row's "Open" link from this id.
        assert data["media_id"] == str(media.id)


def test_media_upload_json_deferred(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When the broker is unavailable, the JSON response says enqueue=deferred."""
    from voxint.ingest.service import SubmissionResult

    monkeypatch.setattr(SubmissionResult, "publish", lambda self: False)
    resp = client.post(
        "/media/submit",
        files={"file": ("clip.wav", _wav_bytes(), "audio/wav")},
        data=_data(CSRF_MEDIA_SUBMIT, submission_id=uuid.uuid4().hex),
        headers={"Accept": "application/json"},
        follow_redirects=False,
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["ok"] is True
    assert data["enqueue"] == "deferred"


def test_media_upload_html_redirect_unchanged(
    client: TestClient,
    published: list[uuid.UUID],
) -> None:
    """Without Accept: application/json, the redirect behavior is unchanged."""
    resp = client.post(
        "/media/submit",
        files={"file": ("clip.wav", _wav_bytes(), "audio/wav")},
        data=_data(CSRF_MEDIA_SUBMIT, submission_id=uuid.uuid4().hex),
        follow_redirects=False,
    )
    assert resp.status_code == 303
    assert resp.headers["location"] == "/media?submitted=1"


def test_media_upload_json_413_too_large(
    session_factory: sessionmaker[Session], tmp_path: Path
) -> None:
    """A file exceeding upload_max_bytes returns 413 with a detail message."""
    settings = Settings(
        voxint_user=CREDS[0],
        voxint_password=CREDS[1],
        media_root=tmp_path,
        upload_max_bytes=100,
        csrf_secret=_CSRF_KEY,
    )
    c = TestClient(create_app(settings=settings, session_factory=session_factory))
    c.auth = CREDS
    seed_onboarded(session_factory)
    resp = c.post(
        "/media/submit",
        files={"file": ("clip.wav", _wav_bytes(0.5), "audio/wav")},
        data=_data(CSRF_MEDIA_SUBMIT, submission_id=uuid.uuid4().hex),
        headers={"Accept": "application/json"},
        follow_redirects=False,
    )
    assert resp.status_code == 413
    assert "detail" in resp.json()


def test_media_upload_json_422_bad_submission_id(
    client: TestClient,
) -> None:
    """An invalid submission_id returns 422."""
    resp = client.post(
        "/media/submit",
        files={"file": ("clip.wav", _wav_bytes(), "audio/wav")},
        data=_data(CSRF_MEDIA_SUBMIT, submission_id="not-a-uuid"),
        headers={"Accept": "application/json"},
        follow_redirects=False,
    )
    assert resp.status_code == 422
    assert "detail" in resp.json()


def test_media_upload_json_409_conflict(
    client: TestClient,
    published: list[uuid.UUID],
) -> None:
    """Re-uploading the same submission_id with different bytes returns 409."""
    sub_id = uuid.uuid4().hex
    resp1 = client.post(
        "/media/submit",
        files={"file": ("clip.wav", _wav_bytes(0.02), "audio/wav")},
        data=_data(CSRF_MEDIA_SUBMIT, submission_id=sub_id),
        headers={"Accept": "application/json"},
        follow_redirects=False,
    )
    assert resp1.status_code == 200
    resp2 = client.post(
        "/media/submit",
        files={"file": ("clip.wav", _wav_bytes(0.05), "audio/wav")},
        data=_data(CSRF_MEDIA_SUBMIT, submission_id=sub_id),
        headers={"Accept": "application/json"},
        follow_redirects=False,
    )
    assert resp2.status_code == 409
    assert "detail" in resp2.json()


def test_media_upload_json_replay_idempotent(
    client: TestClient,
    published: list[uuid.UUID],
) -> None:
    """Re-uploading the same submission_id + same bytes is idempotent."""
    sub_id = uuid.uuid4().hex
    body = _wav_bytes()
    resp1 = client.post(
        "/media/submit",
        files={"file": ("clip.wav", body, "audio/wav")},
        data=_data(CSRF_MEDIA_SUBMIT, submission_id=sub_id),
        headers={"Accept": "application/json"},
        follow_redirects=False,
    )
    assert resp1.status_code == 200
    run_id1 = resp1.json()["run_id"]
    resp2 = client.post(
        "/media/submit",
        files={"file": ("clip.wav", body, "audio/wav")},
        data=_data(CSRF_MEDIA_SUBMIT, submission_id=sub_id),
        headers={"Accept": "application/json"},
        follow_redirects=False,
    )
    assert resp2.status_code == 200
    assert resp2.json()["run_id"] == run_id1


def test_media_upload_json_403_bad_csrf(
    client: TestClient,
) -> None:
    """A bad CSRF token returns 403 with a JSON detail (the batch-stop contract)."""
    resp = client.post(
        "/media/submit",
        files={"file": ("clip.wav", _wav_bytes(), "audio/wav")},
        data={"csrf_token": "invalid-token", "submission_id": uuid.uuid4().hex},
        headers={"Accept": "application/json"},
        follow_redirects=False,
    )
    assert resp.status_code == 403
    assert "detail" in resp.json()
