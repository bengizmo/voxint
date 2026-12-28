"""Jobs compatibility redirects (#382, S13).

After the canonical /runs surface replaced the Jobs pages, /jobs and
/jobs/{run_id} redirect with 303 so old bookmarks and links keep working.
The query-vocabulary mapping preserves intent: /jobs?filter=failed lands on
/runs?view=failed, not just /runs.

Tests that exercised the old page content (run table, detail sections) are
removed: the canonical /runs surface carries those now. The pipeline board and
helpers imported from jobs.py (_detect_degraded, _pipeline_summary) are still
tested via the /runs page and their unit tests here.
"""

from __future__ import annotations

import re
import uuid
from collections.abc import Iterator
from pathlib import Path
from secrets import token_urlsafe

import httpx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session, sessionmaker

from tests.integration.conftest import seed_onboarded
from voxint.api.app import create_app
from voxint.api.auth import SESSION_COOKIE, create_session, new_session_token
from voxint.api.resource_status import (
    _reset_cache_for_tests,
    collect_resource_status,
)
from voxint.app_settings import get_or_create
from voxint.config import Settings
from voxint.db.models import MediaItem, PipelineRun, RunStatus, UserRole
from voxint.users import create_user

CREDS = ("reviewer", "s3cret")

_ASR_PORT = 8022
_DIARIZER_PORT = 8024
_EMBEDDER_PORT = 8021


def _client(
    session_factory: sessionmaker[Session],
    tmp_path: Path,
) -> TestClient:
    settings = Settings(
        voxint_user=CREDS[0],
        voxint_password=CREDS[1],
        media_root=tmp_path,
    )
    client = TestClient(
        create_app(settings=settings, session_factory=session_factory),
        follow_redirects=False,
    )
    client.auth = CREDS
    seed_onboarded(session_factory)
    return client


def _make_run(
    session_factory: sessionmaker[Session],
    *,
    status: RunStatus,
) -> uuid.UUID:
    with session_factory() as session:
        media = MediaItem(source_path=f"incoming/{uuid.uuid4()}.wav")
        session.add(media)
        session.flush()
        run = PipelineRun(
            media_item_id=media.id,
            status=status.value,
        )
        session.add(run)
        session.commit()
        return run.id


def _prime_resource_cache(
    settings: Settings,
    *,
    transcription_up: bool = True,
    diarization_up: bool = True,
    embedding_up: bool = True,
) -> None:
    """Fill the resource cache from fake /healthz answers; a down service
    answers 503 (reachable, model not loaded)."""
    def healthy(service: str) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "status": "ok",
                "service": service,
                "model": f"{service}-model",
                "model_loaded": True,
            },
        )

    def answer(service: str, up: bool) -> httpx.Response:
        if up:
            return healthy(service)
        return httpx.Response(503, json={"status": "degraded", "model": None})

    responses = {
        _ASR_PORT: answer("whisper", transcription_up),
        _DIARIZER_PORT: answer("pyannote", diarization_up),
        _EMBEDDER_PORT: answer("titanet", embedding_up),
    }

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/healthz"
        return responses[request.url.port or 0]

    with httpx.Client(transport=httpx.MockTransport(handler)) as probe_client:
        collect_resource_status(settings, client=probe_client, force=True)


def _progress_client(
    session_factory: sessionmaker[Session], tmp_path: Path
) -> tuple[TestClient, Settings]:
    settings = Settings(
        voxint_user=CREDS[0],
        voxint_password=CREDS[1],
        media_root=tmp_path,
        llm_enabled=True,
        # Keep the primed snapshot stable between setup and the GET on slow CI.
        resource_status_ttl_seconds=3600.0,
    )
    client = TestClient(
        create_app(settings=settings, session_factory=session_factory),
        follow_redirects=False,
    )
    client.auth = CREDS
    seed_onboarded(session_factory, llm_enabled=True)
    return client, settings


@pytest.fixture()
def clean_resource_cache() -> Iterator[None]:
    _reset_cache_for_tests()
    try:
        yield
    finally:
        _reset_cache_for_tests()


@pytest.fixture()
def client(session_factory: sessionmaker[Session], tmp_path: Path) -> TestClient:
    return _client(session_factory, tmp_path)


# ---- /runs progress strip degradation ----


def test_progress_strip_degrades_and_recovers_on_cached_service_health(
    session_factory: sessionmaker[Session],
    tmp_path: Path,
    clean_resource_cache: None,
) -> None:
    client, settings = _progress_client(session_factory, tmp_path)
    _make_run(session_factory, status=RunStatus.RUNNING)

    _prime_resource_cache(settings, transcription_up=False)
    degraded = client.get("/runs/progress-strip")
    assert degraded.status_code == 200
    transcribe_marker = '<span class="ps-stage-name">Transcribe</span>'
    marker_at = degraded.text.index(transcribe_marker)
    stage_classes = re.findall(r'<div class="(ps-stage(?: [^"]*)?)"', degraded.text[:marker_at])
    assert "is-degraded" in stage_classes[-1].split()
    assert "paused: transcriber is down" in degraded.text[marker_at:]
    assert degraded.text.count("is-degraded") == 1

    _reset_cache_for_tests()
    _prime_resource_cache(settings, transcription_up=True)
    recovered = client.get("/runs/progress-strip")
    assert recovered.status_code == 200
    assert "is-degraded" not in recovered.text


def test_runs_page_uses_cached_service_degradation_for_banner_and_strip(
    session_factory: sessionmaker[Session],
    tmp_path: Path,
    clean_resource_cache: None,
) -> None:
    client, settings = _progress_client(session_factory, tmp_path)
    _prime_resource_cache(settings, transcription_up=False)

    response = client.get("/runs")

    assert response.status_code == 200
    assert "Pipeline idle" in response.text
    assert "Transcription is paused." in response.text
    # #893: while idle the banner alone carries the news; the strip does not
    # repeat it.
    assert "paused: transcriber is down" not in response.text
    assert "Transcribe paused" not in response.text


def test_runs_page_shows_one_banner_for_every_down_model_service(
    session_factory: sessionmaker[Session],
    tmp_path: Path,
    clean_resource_cache: None,
) -> None:
    """#893: three down services used to give three banners plus a strip
    listing each again. Now one banner names them all."""
    client, settings = _progress_client(session_factory, tmp_path)
    _prime_resource_cache(
        settings, transcription_up=False, diarization_up=False, embedding_up=False
    )

    body = client.get("/runs").text

    # One model-service banner; the AI clean-up one (llm_enabled, no model) is
    # separate news and stays.
    assert body.count('data-degraded="transcription"') == 1
    assert body.count("data-degraded=") == 2 and 'data-degraded="enrichment"' in body
    assert 'data-degraded="diarization"' not in body
    assert "<strong>Transcription is paused.</strong>" in body
    assert (
        "The transcription, voice separation and speaker matching services are not"
        " ready. Runs retry for a few minutes, then stop before they are transcribed."
        " Try them again once they are back." in body
    )
    assert "Voice separation is paused." not in body
    assert "Speaker matching is paused." not in body
    assert 'class="ps-degraded"' not in body
    assert 'href="/settings/status">View system status</a>' in body


# ---- /runs AI clean-up note vs warning (UX audit P8) ----


def _ai_client(
    session_factory: sessionmaker[Session],
    tmp_path: Path,
    *,
    row_llm_enabled: bool,
    env_llm_enabled: bool,
    **endpoint: str,
) -> TestClient:
    settings = Settings(
        voxint_user=CREDS[0],
        voxint_password=CREDS[1],
        media_root=tmp_path,
        llm_enabled=env_llm_enabled,
        **endpoint,  # type: ignore[arg-type]
    )
    client = TestClient(
        create_app(settings=settings, session_factory=session_factory),
        follow_redirects=False,
    )
    client.auth = CREDS
    seed_onboarded(session_factory, llm_enabled=row_llm_enabled)
    return client


_OLD_BANNERS = ("Enrichment is paused", "local AI model is off")


def test_runs_ai_off_by_choice_shows_one_muted_note(
    session_factory: sessionmaker[Session], tmp_path: Path
) -> None:
    # The row says off even though env says on: the row wins (issue #10), so
    # the page must read the effective value, not the env default.
    client = _ai_client(session_factory, tmp_path, row_llm_enabled=False, env_llm_enabled=True)
    response = client.get("/runs")
    assert response.status_code == 200
    body = response.text
    assert body.count("data-ai-cleanup-off") == 1
    assert "Optional AI clean-up is off." in body
    assert 'href="http://testserver/settings/ai">Settings &gt; AI</a>' in body
    assert "AI clean-up has no model to use." not in body
    for old in _OLD_BANNERS:
        assert old not in body
    strip = client.get("/runs/progress-strip")
    assert "Enhance &amp; match paused" not in strip.text


def test_runs_ai_on_without_a_model_warns(
    session_factory: sessionmaker[Session], tmp_path: Path
) -> None:
    # Enabled in the UI, env off, default endpoint and no key: nothing to run on.
    client = _ai_client(session_factory, tmp_path, row_llm_enabled=True, env_llm_enabled=False)
    body = client.get("/runs").text
    assert "AI clean-up has no model to use." in body
    assert 'href="/settings/ai">Open AI settings</a>' in body
    assert "data-ai-cleanup-off" not in body
    for old in _OLD_BANNERS:
        assert old not in body


def test_runs_ai_on_with_a_configured_endpoint_shows_nothing(
    session_factory: sessionmaker[Session], tmp_path: Path
) -> None:
    client = _ai_client(
        session_factory,
        tmp_path,
        row_llm_enabled=True,
        env_llm_enabled=True,
        llm_base_url="http://127.0.0.1:9/v1",
    )
    body = client.get("/runs").text
    assert "AI clean-up has no model to use." not in body
    assert "data-ai-cleanup-off" not in body
    for old in _OLD_BANNERS:
        assert old not in body



@pytest.mark.parametrize(
    ("bundled_endpoint", "warns"),
    [
        # The bundle flag alone is inert: compose never injected its endpoint.
        ({}, True),
        (
            {
                "llm_bundled_base_url": "http://127.0.0.1:9/v1",
                "llm_bundled_model": "bundled-model",
            },
            False,
        ),
    ],
)
def test_runs_ai_bundle_counts_only_when_its_endpoint_is_injected(
    session_factory: sessionmaker[Session],
    tmp_path: Path,
    bundled_endpoint: dict[str, str],
    warns: bool,
) -> None:
    """Review of UX batch 2: the READY vs NO_MODEL boundary for the bundle."""
    client = _ai_client(
        session_factory,
        tmp_path,
        row_llm_enabled=True,
        env_llm_enabled=False,
        **bundled_endpoint,
    )
    with session_factory() as session:
        row = get_or_create(session, llm_enabled_default=False)
        row.llm_bundled_enabled = True
        session.commit()
    body = client.get("/runs").text
    assert ("AI clean-up has no model to use." in body) is warns


def test_runs_ai_warns_when_the_budget_no_longer_fits(
    session_factory: sessionmaker[Session], tmp_path: Path
) -> None:
    """Review of UX batch 2: with the run budget past the stage lease the worker
    skips clean-up on every run (apply_run_preferences), so the page says so."""
    client = _ai_client(
        session_factory,
        tmp_path,
        row_llm_enabled=True,
        env_llm_enabled=False,
        llm_base_url="http://127.0.0.1:9/v1",
        llm_run_budget_seconds=10**7,  # type: ignore[arg-type]
    )
    body = client.get("/runs").text
    assert "AI clean-up is skipped on every run." in body
    assert "LLM_RUN_BUDGET_SECONDS" in body
    assert "AI clean-up has no model to use." not in body


def _member_client(
    session_factory: sessionmaker[Session], tmp_path: Path, role: UserRole
) -> TestClient:
    seed_onboarded(session_factory, llm_enabled=False)
    with session_factory() as session:
        # The first account is always made an admin, so seed one first.
        create_user(session, username="owner", password=token_urlsafe(16))
        member = create_user(
            session, username="member", password=token_urlsafe(16), role=role
        )
        session.commit()
        cookie = new_session_token()
        create_session(session, user_id=member.id, token=cookie, ttl_seconds=3600)
        session.commit()
    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        voxint_multi_user=True,
        voxint_user="ignored",
        voxint_password="ignored",
        media_root=tmp_path,
    )
    return TestClient(
        create_app(settings=settings, session_factory=session_factory),
        cookies={SESSION_COOKIE: cookie},
        follow_redirects=False,
    )


@pytest.mark.parametrize("role", [UserRole.REVIEWER, UserRole.VIEWER])
def test_runs_settings_links_are_admin_only(
    session_factory: sessionmaker[Session], tmp_path: Path, role: UserRole
) -> None:
    """Review of UX batch 2: Settings (Status included) is admin-only, so other
    roles get "ask an admin" text instead of links that would 403."""
    client = _member_client(session_factory, tmp_path, role)
    assert client.get("/settings/status").status_code == 403
    body = client.get("/runs").text
    assert "Optional AI clean-up is off. An admin can turn it on in Settings &gt; AI." in body
    assert 'href="http://testserver/settings/ai"' not in body
    assert 'href="http://testserver/settings/status"' not in body
    assert 'href="/settings/status"' not in body
    assert 'href="/settings/ai"' not in body


def test_runs_settings_links_show_for_admins(
    session_factory: sessionmaker[Session], tmp_path: Path
) -> None:
    client = _member_client(session_factory, tmp_path, UserRole.ADMIN)
    body = client.get("/runs").text
    assert 'href="http://testserver/settings/ai">Settings &gt; AI</a>' in body
    assert 'href="http://testserver/settings/status">Pipeline status</a>' in body


# ---- /jobs redirect tests ----


def test_jobs_redirects_to_runs(client: TestClient) -> None:
    """GET /jobs → 303 /runs."""
    resp = client.get("/jobs")
    assert resp.status_code == 303
    assert resp.headers["location"] == "/runs"


def test_jobs_filter_all_redirects_to_runs(client: TestClient) -> None:
    """/jobs?filter=all → /runs (the 'all' filter is the default)."""
    resp = client.get("/jobs?filter=all")
    assert resp.status_code == 303
    assert resp.headers["location"] == "/runs"


def test_jobs_filter_active_maps_to_view(client: TestClient) -> None:
    """/jobs?filter=active → /runs?view=active."""
    resp = client.get("/jobs?filter=active")
    assert resp.status_code == 303
    assert resp.headers["location"] == "/runs?view=active"


def test_jobs_filter_needs_review_maps_to_needs_attention(client: TestClient) -> None:
    """/jobs?filter=needs_review → /runs?view=needs_attention."""
    resp = client.get("/jobs?filter=needs_review")
    assert resp.status_code == 303
    assert resp.headers["location"] == "/runs?view=needs_attention"


def test_jobs_filter_failed_maps_to_view(client: TestClient) -> None:
    """/jobs?filter=failed → /runs?view=failed."""
    resp = client.get("/jobs?filter=failed")
    assert resp.status_code == 303
    assert resp.headers["location"] == "/runs?view=failed"


def test_jobs_unknown_filter_falls_through(client: TestClient) -> None:
    """An unknown filter value redirects to /runs with no query params."""
    resp = client.get("/jobs?filter=bogus")
    assert resp.status_code == 303
    assert resp.headers["location"] == "/runs"


def test_jobs_requires_auth(session_factory: sessionmaker[Session], tmp_path: Path) -> None:
    """Like every console page, /jobs is behind operator auth."""
    settings = Settings(voxint_user=CREDS[0], voxint_password=CREDS[1], media_root=tmp_path)
    client = TestClient(
        create_app(settings=settings, session_factory=session_factory),
        follow_redirects=False,
    )
    seed_onboarded(session_factory)
    assert client.get("/jobs").status_code == 401


# ---- /jobs/{run_id} redirect tests ----


def test_job_detail_redirects_to_run_detail(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    """GET /jobs/{run_id} → 303 /runs/{run_id}."""
    run_id = _make_run(session_factory, status=RunStatus.COMPLETED)
    resp = client.get(f"/jobs/{run_id}")
    assert resp.status_code == 303
    assert resp.headers["location"] == f"/runs/{run_id}"


def test_job_detail_invalid_uuid_is_422(client: TestClient) -> None:
    """A non-UUID path segment returns 422 (FastAPI UUID validation)."""
    resp = client.get("/jobs/not-a-uuid")
    assert resp.status_code == 422


# ---- sidebar nav tests ----


def test_sidebar_runs_entry_always_points_at_runs(client: TestClient) -> None:
    """The sidebar Runs entry always points at /runs (no flag branch)."""
    home = client.get("/", follow_redirects=True)
    assert home.status_code == 200
    assert 'href="/runs"' in home.text
    assert 'aria-label="Runs"' in home.text


# ---- follow-through redirect tests ----


@pytest.mark.parametrize(
    "filter_param,expected_view",
    [
        ("active", "active"),
        ("needs_review", "needs_attention"),
        ("failed", "failed"),
    ],
)
def test_jobs_filter_redirects_render_200(
    session_factory: sessionmaker[Session],
    tmp_path: Path,
    filter_param: str,
    expected_view: str,
) -> None:
    """Each /jobs?filter=X redirect lands on a valid /runs?view=Y page (200)."""
    settings = Settings(voxint_user=CREDS[0], voxint_password=CREDS[1], media_root=tmp_path)
    follow_client = TestClient(
        create_app(settings=settings, session_factory=session_factory),
        follow_redirects=True,
    )
    follow_client.auth = CREDS
    seed_onboarded(session_factory)
    resp = follow_client.get(f"/jobs?filter={filter_param}")
    assert resp.status_code == 200


# ---- helper unit tests (kept from the old file) ----


def test_pipeline_summary_includes_gpu_busy() -> None:
    """#244 Delta 8: GPU busy appears in the pipeline summary."""
    from voxint.api.resource_status import GpuActivity, ResourceStripView
    from voxint.api.routers.jobs import _pipeline_summary

    strip = ResourceStripView(
        telemetry_present=True,
        gpus=(
            GpuActivity(
                gpu_uuid="GPU-abc",
                short_uuid="abc",
                state="busy",
                utilization_percent=95,
                services=("transcription",),
            ),
        ),
        warnings=(),
        unavailable_services=(),
        collected_age_seconds=1.0,
    )
    summary = _pipeline_summary({"running": 1}, resource_strip=strip)
    assert "GPU busy" in summary


def test_pipeline_summary_no_gpu_when_idle() -> None:
    """GPU busy is omitted when GPUs are idle."""
    from voxint.api.resource_status import GpuActivity, ResourceStripView
    from voxint.api.routers.jobs import _pipeline_summary

    strip = ResourceStripView(
        telemetry_present=True,
        gpus=(
            GpuActivity(
                gpu_uuid="GPU-abc",
                short_uuid="abc",
                state="idle",
                utilization_percent=5,
                services=("transcription",),
            ),
        ),
        warnings=(),
        unavailable_services=(),
        collected_age_seconds=1.0,
    )
    summary = _pipeline_summary({"running": 1}, resource_strip=strip)
    assert "GPU busy" not in summary


# test_legacy_transcript_crumb_uses_runs was removed in issue #158 (interactive
# transcript retired; breadcrumb rendering now in the media editor).
