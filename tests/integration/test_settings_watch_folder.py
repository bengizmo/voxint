"""Settings → Automatic ingest toggle + status line (issue #60), end to end.

Covers the ``/settings/watch-folder`` route on the Settings mount against real
Postgres: the tri-state toggle writes the nullable ``app_settings.watch_folder_enabled``
column (On/Off/inherit → True/False/None), an unrecognized value is rejected, CSRF
is enforced, the toggle renders beside the folder panel, and the persisted last-sweep
summary renders as a plain-language status line.
"""

from datetime import UTC, datetime
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session, sessionmaker

from tests.integration.conftest import seed_onboarded
from voxint.api.app import create_app
from voxint.api.csrf import CSRF_SETTINGS, mint_csrf_token
from voxint.app_settings import get_app_settings, get_or_create
from voxint.config import Settings

CREDS = ("reviewer", "s3cret")
_CSRF_KEY = "settings-watch-folder-test-csrf-key"


@pytest.fixture()
def media_root(tmp_path: Path) -> Path:
    return tmp_path


def make_client(
    session_factory: sessionmaker[Session], media_root: Path, **overrides: object
) -> tuple[TestClient, Settings]:
    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        voxint_user=CREDS[0],
        voxint_password=CREDS[1],
        csrf_secret=_CSRF_KEY,
        media_root=media_root,
        **overrides,
    )
    client = TestClient(create_app(settings=settings, session_factory=session_factory))
    client.auth = CREDS
    seed_onboarded(session_factory)
    return client, settings


def _form(
    rendered: list[str] | None = None, **fields: str
) -> dict[str, str | list[str]]:
    """Build form data supporting repeated ``_rendered`` keys."""
    result: dict[str, str | list[str]] = {
        "csrf_token": mint_csrf_token(_CSRF_KEY, CSRF_SETTINGS),
    }
    if rendered:
        result["_rendered"] = rendered
    result.update(fields)
    return result


def _flag(session_factory: sessionmaker[Session]) -> bool | None:
    with session_factory() as s:
        row = get_app_settings(s)
        return row.watch_folder_enabled if row else None


def test_toggle_section_renders_beside_folders(
    session_factory: sessionmaker[Session], media_root: Path
) -> None:
    client, _ = make_client(session_factory, media_root)
    body = client.get("/settings/media").text
    assert 'id="watch-folder"' in body
    # The watch-folder switch is inside the tab-level media form (#379).
    assert 'action="/settings/media"' in body
    assert 'id="sw-watch_folder_enabled"' in body
    assert 'role="switch"' in body


def test_toggle_on_off_inherit_write_the_tristate(
    session_factory: sessionmaker[Session], media_root: Path
) -> None:
    client, _ = make_client(session_factory, media_root)

    resp = client.post(
        "/settings/watch-folder",
        data=_form(rendered=["watch_folder_enabled"], watch_folder_enabled="on"),
    )
    assert resp.status_code == 200
    assert _flag(session_factory) is True

    client.post(
        "/settings/watch-folder",
        data=_form(rendered=["watch_folder_enabled"]),
    )
    assert _flag(session_factory) is False  # unchecked → off


def test_malformed_choice_treated_as_off(
    session_factory: sessionmaker[Session], media_root: Path
) -> None:
    # _reconcile_switches sanitises rendered values: anything != "on" is off.
    client, _ = make_client(session_factory, media_root)
    client.post(
        "/settings/watch-folder",
        data=_form(rendered=["watch_folder_enabled"], watch_folder_enabled="on"),
    )
    assert _flag(session_factory) is True
    resp = client.post(
        "/settings/watch-folder",
        data=_form(
            rendered=["watch_folder_enabled"], watch_folder_enabled="sometimes"
        ),
        follow_redirects=False,
    )
    assert resp.status_code == 303
    assert _flag(session_factory) is False


def test_toggle_requires_csrf(
    session_factory: sessionmaker[Session], media_root: Path
) -> None:
    client, _ = make_client(session_factory, media_root)
    resp = client.post(
        "/settings/watch-folder", data={"watch_folder_enabled": "on"}, follow_redirects=False
    )
    assert resp.status_code == 403
    assert _flag(session_factory) is None


def test_status_line_renders_persisted_summary(
    session_factory: sessionmaker[Session], media_root: Path
) -> None:
    client, _ = make_client(session_factory, media_root, watch_folder_enabled=True)
    with session_factory() as s:
        row = get_or_create(s, llm_enabled_default=False)
        row.watch_folder_last_sweep = {
            "picked_up": 3,
            "already_known": 12,
            "settling": 2,
            "deferred": 0,
            "stat_errors": 0,
            "hit_entry_cap": False,
            "hit_file_cap": False,
            "completed_at": datetime(2026, 8, 18, 10, 42, tzinfo=UTC).isoformat(),
        }
        s.commit()

    body = client.get("/settings/media").text
    assert "picked up 3 new files" in body
    assert "12 already known" in body
    assert "2 waiting to settle" in body
    assert "2026-08-18 10:42 UTC" in body


def _cap_summary(**caps: bool) -> dict[str, object]:
    return {
        "picked_up": 0,
        "already_known": 0,
        "settling": 0,
        "deferred": 0,
        "stat_errors": 0,
        "hit_entry_cap": caps.get("hit_entry_cap", False),
        "hit_file_cap": caps.get("hit_file_cap", False),
        "root_missing": False,
        "completed_at": datetime(2026, 8, 18, 10, 42, tzinfo=UTC).isoformat(),
    }


def test_status_line_file_cap_warning_promises_eventual_pickup(
    session_factory: sessionmaker[Session], media_root: Path
) -> None:
    # hit_file_cap only bounds NET-NEW, so the leftover really is picked up next pass.
    client, _ = make_client(session_factory, media_root, watch_folder_enabled=True)
    with session_factory() as s:
        row = get_or_create(s, llm_enabled_default=False)
        row.watch_folder_last_sweep = _cap_summary(hit_file_cap=True)
        s.commit()
    body = client.get("/settings/media").text
    assert "only the first batch was queued" in body
    assert "picked up over the next few checks" in body


def test_status_line_entry_cap_warning_is_honest_about_starvation(
    session_factory: sessionmaker[Session], media_root: Path
) -> None:
    # hit_entry_cap spends the walk budget on ALL entries, so the tail can be starved
    # forever — the copy must NOT promise eventual pickup, unlike the file-cap case.
    client, _ = make_client(session_factory, media_root, watch_folder_enabled=True)
    with session_factory() as s:
        row = get_or_create(s, llm_enabled_default=False)
        row.watch_folder_last_sweep = _cap_summary(hit_entry_cap=True)
        s.commit()
    body = client.get("/settings/media").text
    assert "may not be picked up" in body
    assert "picked up over the next few checks" not in body


def test_status_line_root_missing_warning(
    session_factory: sessionmaker[Session], media_root: Path
) -> None:
    client, _ = make_client(session_factory, media_root, watch_folder_enabled=True)
    with session_factory() as s:
        row = get_or_create(s, llm_enabled_default=False)
        summary = _cap_summary()
        summary["root_missing"] = True
        row.watch_folder_last_sweep = summary
        s.commit()
    body = client.get("/settings/media").text
    assert "Voxint couldn't find the media folder during the check." in body


def test_status_line_sidecar_errors_warning(
    session_factory: sessionmaker[Session], media_root: Path
) -> None:
    # Media held over a broken companion sidecar (issue #104): the line names
    # the cause and the fix, and promises the retry.
    client, _ = make_client(session_factory, media_root, watch_folder_enabled=True)
    with session_factory() as s:
        row = get_or_create(s, llm_enabled_default=False)
        summary = _cap_summary()
        summary["sidecar_errors"] = 2
        row.watch_folder_last_sweep = summary
        s.commit()
    body = client.get("/settings/media").text
    assert "companion .yaml sidecar has a problem" in body
    assert "next check will pick the recording up" in body


def test_status_line_pre_sidecar_blob_renders_safely(
    session_factory: sessionmaker[Session], media_root: Path
) -> None:
    # A summary persisted BEFORE the sidecar feature has no sidecar_errors key;
    # the page must render without the sidecar sentence and without erroring.
    client, _ = make_client(session_factory, media_root, watch_folder_enabled=True)
    with session_factory() as s:
        row = get_or_create(s, llm_enabled_default=False)
        row.watch_folder_last_sweep = _cap_summary()  # no sidecar_errors key
        s.commit()
    resp = client.get("/settings/media")
    assert resp.status_code == 200
    assert "companion .yaml sidecar" not in resp.text
