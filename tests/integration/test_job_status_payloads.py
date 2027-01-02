"""Job statuses reach the console as the enums' lowercase ``.value``.

The review console's islands compare ``jobStatus`` against the server's
values (``frontend/src/lib/enrichment-polling.ts``'s ``JobStatus`` union). A
failed or cancelled job read in the wrong case looked stuck or done, so every
payload that carries ``jobStatus`` is pinned here: the editor page's
``assetControls`` props, the run-asset poll and the translation poll.

The same payloads carry ``jobError``: the finished job's error text, exactly
as the ``run_assets.html`` / ``run_translation.html`` fragments show it (only
for a job that is not active and did not succeed), so the editor can say why
a job failed without sending the user anywhere else.
"""

import html
import json
import uuid
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session, sessionmaker

from tests.integration.conftest import seed_onboarded
from tests.integration.test_run_assets import seed_run
from voxint.api.app import create_app
from voxint.config import Settings
from voxint.db.models import (
    PipelineRun,
    RunAssetJob,
    RunAssetJobStatus,
    TranslationJob,
    TranslationJobStatus,
)

CREDS = ("reviewer", "s3cret")
_JSON = {"Accept": "application/json"}


def _client(session_factory: sessionmaker[Session], tmp_path: Path) -> TestClient:
    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        voxint_user=CREDS[0],
        voxint_password=CREDS[1],
        csrf_secret="job-status-payloads-csrf",
        media_root=tmp_path,
        llm_enabled=True,
        enrichment_run_assets_enabled=True,
    )
    client = TestClient(create_app(settings=settings, session_factory=session_factory))
    client.auth = CREDS
    seed_onboarded(session_factory, llm_enabled=True)
    return client


def _island_props(body: str, island: str) -> dict[str, Any]:
    anchor = body.find(f'data-island="{island}"')
    assert anchor >= 0, island
    start = body.find("data-props='", anchor) + len("data-props='")
    end = body.find("'", start)
    props: dict[str, Any] = json.loads(html.unescape(body[start:end]))
    return props


@pytest.mark.parametrize("status", list(RunAssetJobStatus))
def test_run_asset_job_status_is_the_enum_value(
    session_factory: sessionmaker[Session], tmp_path: Path, status: RunAssetJobStatus
) -> None:
    with session_factory() as session:
        run_id = seed_run(session)
        media_id = session.get(PipelineRun, run_id).media_item_id  # type: ignore[union-attr]
        session.add(
            RunAssetJob(
                pipeline_run_id=run_id, asset_kind="summary", status=status.value, config={}
            )
        )
        session.commit()
    client = _client(session_factory, tmp_path)

    polled = client.get(f"/runs/{run_id}/assets", headers=_JSON)
    assert polled.status_code == 200
    by_kind = {entry["kind"]: entry for entry in polled.json()["kinds"]}
    assert by_kind["summary"]["jobStatus"] == status.value
    assert by_kind["summary"]["jobStatus"].islower()

    page = client.get(f"/media/{media_id}/editor?run={run_id}")
    assert page.status_code == 200
    kinds = _island_props(page.text, "media-editor")["assetControls"]["kinds"]
    assert {entry["kind"]: entry for entry in kinds}["summary"]["jobStatus"] == status.value


@pytest.mark.parametrize("status", list(TranslationJobStatus))
def test_translation_job_status_is_the_enum_value(
    session_factory: sessionmaker[Session], tmp_path: Path, status: TranslationJobStatus
) -> None:
    with session_factory() as session:
        run_id = seed_run(session)
        session.add(
            TranslationJob(
                pipeline_run_id=run_id,
                target_language="es",
                status=status.value,
                config={},
                source_content_hash=uuid.uuid4().hex * 2,
            )
        )
        session.commit()
    client = _client(session_factory, tmp_path)

    polled = client.get(f"/runs/{run_id}/translation", headers=_JSON)
    assert polled.status_code == 200
    assert polled.json()["jobStatus"] == status.value
    assert polled.json()["jobStatus"].islower()


_ERROR = "LLM said <no> & gave up"
_FINISHED = {"failed", "cancelled"}


def _asset_payloads(
    session_factory: sessionmaker[Session], tmp_path: Path, status: str, error: str | None
) -> tuple[dict[str, Any], dict[str, Any], str]:
    with session_factory() as session:
        run_id = seed_run(session)
        media_id = session.get(PipelineRun, run_id).media_item_id  # type: ignore[union-attr]
        session.add(
            RunAssetJob(
                pipeline_run_id=run_id,
                asset_kind="summary",
                status=status,
                error=error,
                config={},
            )
        )
        session.commit()
    client = _client(session_factory, tmp_path)
    polled = client.get(f"/runs/{run_id}/assets", headers=_JSON).json()["kinds"]
    page = client.get(f"/media/{media_id}/editor?run={run_id}").text
    props = _island_props(page, "media-editor")["assetControls"]["kinds"]
    fragment = client.get(f"/runs/{run_id}/assets").text
    summary = {entry["kind"]: entry for entry in polled}["summary"]
    prop = {entry["kind"]: entry for entry in props}["summary"]
    return summary, prop, fragment


@pytest.mark.parametrize("status", sorted(_FINISHED))
def test_finished_asset_job_carries_the_fragments_error_text(
    session_factory: sessionmaker[Session], tmp_path: Path, status: str
) -> None:
    polled, prop, fragment = _asset_payloads(session_factory, tmp_path, status, _ERROR)
    assert polled["jobError"] == _ERROR
    assert prop["jobError"] == _ERROR
    # The fragment shows the very same text (HTML-escaped by Jinja).
    assert f'<span class="error">{html.escape(_ERROR)}</span>' in fragment


@pytest.mark.parametrize(
    ("status", "error"),
    [
        ("failed", None),
        ("failed", ""),
        ("succeeded", _ERROR),
        ("running", _ERROR),
        ("queued", _ERROR),
    ],
)
def test_asset_job_error_is_null_when_the_fragment_shows_none(
    session_factory: sessionmaker[Session], tmp_path: Path, status: str, error: str | None
) -> None:
    polled, prop, fragment = _asset_payloads(session_factory, tmp_path, status, error)
    assert polled["jobError"] is None
    assert prop["jobError"] is None
    assert '<span class="error">' not in fragment


def _translation_payload(
    session_factory: sessionmaker[Session], tmp_path: Path, status: str, error: str | None
) -> tuple[dict[str, Any], str]:
    with session_factory() as session:
        run_id = seed_run(session)
        session.add(
            TranslationJob(
                pipeline_run_id=run_id,
                target_language="es",
                status=status,
                error=error,
                config={},
                source_content_hash=uuid.uuid4().hex * 2,
            )
        )
        session.commit()
    client = _client(session_factory, tmp_path)
    polled = client.get(f"/runs/{run_id}/translation", headers=_JSON).json()
    fragment = client.get(f"/runs/{run_id}/translation").text
    return polled, fragment


@pytest.mark.parametrize("status", sorted(_FINISHED))
def test_finished_translation_job_carries_the_fragments_error_text(
    session_factory: sessionmaker[Session], tmp_path: Path, status: str
) -> None:
    polled, fragment = _translation_payload(session_factory, tmp_path, status, _ERROR)
    assert polled["jobError"] == _ERROR
    assert f'<span class="error">{html.escape(_ERROR)}</span>' in fragment


@pytest.mark.parametrize(
    ("status", "error"),
    [
        ("failed", None),
        ("failed", ""),
        ("succeeded", _ERROR),
        ("running", _ERROR),
        ("queued", _ERROR),
    ],
)
def test_translation_job_error_is_null_when_the_fragment_shows_none(
    session_factory: sessionmaker[Session], tmp_path: Path, status: str, error: str | None
) -> None:
    polled, fragment = _translation_payload(session_factory, tmp_path, status, error)
    assert polled["jobError"] is None
    assert '<span class="error">' not in fragment


def test_translation_props_link_no_missing_run_page_anchor(
    session_factory: sessionmaker[Session], tmp_path: Path
) -> None:
    """The run page has no ``#run-translation-…`` block since #567."""
    with session_factory() as session:
        run_id = seed_run(session)
        media_id = session.get(PipelineRun, run_id).media_item_id  # type: ignore[union-attr]
    client = _client(session_factory, tmp_path)
    page = client.get(f"/media/{media_id}/editor?run={run_id}")
    translate = _island_props(page.text, "media-editor")["translate"]
    assert translate is not None
    assert "runAnchor" not in translate
    assert "run-translation-" not in json.dumps(translate)


def test_translation_props_link_the_reading_view(
    session_factory: sessionmaker[Session], tmp_path: Path
) -> None:
    """The translating message's link opens the reading view, whose Download menu lists the
    translation. Without ``read=1`` the transcript route redirects back to the
    editor, so the link went nowhere."""
    with session_factory() as session:
        run_id = seed_run(session)
        media_id = session.get(PipelineRun, run_id).media_item_id  # type: ignore[union-attr]
    client = _client(session_factory, tmp_path)
    page = client.get(f"/media/{media_id}/editor?run={run_id}")
    url = _island_props(page.text, "media-editor")["translate"]["transcriptUrl"]
    assert url == f"/runs/{run_id}/transcript?read=1"
    reading = client.get(url, follow_redirects=False)
    assert reading.status_code == 200
    assert 'aria-label="Reading view options"' in reading.text
