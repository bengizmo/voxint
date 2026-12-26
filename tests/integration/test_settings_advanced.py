"""Settings "Advanced" disclosures (UX audit P10).

Each tabbed settings page groups its expert sections under one closed
``<details class="settings-advanced">``. Those sections may sit outside their
tab's ``<form>`` element, so these tests parse the page the way a browser
associates controls (descendants of the form, plus any control whose ``form``
attribute names it) and pin that every setting field still belongs to its form,
then submit the browser-built form to prove the save still works end to end.
"""

from __future__ import annotations

import re
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session, sessionmaker

from tests.integration.conftest import seed_onboarded
from voxint.api.app import create_app
from voxint.app_settings import get_app_settings
from voxint.config import Settings

CREDS = ("reviewer", "s3cret")
_CONTROLS = {"input", "select", "textarea", "button"}


class _FormParser(HTMLParser):
    """Collect, per form id, the controls a browser would submit with it, and
    which named controls sit inside a ``settings-advanced`` disclosure."""

    def __init__(self) -> None:
        super().__init__()
        self.forms: dict[str, list[dict[str, str]]] = {}
        self.advanced_names: set[str] = set()
        self.advanced_count = 0
        self._form_stack: list[str] = []
        self._details_depth = 0
        self._advanced_at: list[int] = []
        self._textarea: dict[str, str] | None = None

    def handle_starttag(self, tag: str, attrs_list: list[tuple[str, str | None]]) -> None:
        attrs = {k: (v or "") for k, v in attrs_list}
        if tag == "form":
            form_id = attrs.get("id") or f"anon-{len(self.forms)}"
            self.forms.setdefault(form_id, [])
            self._form_stack.append(form_id)
        elif tag == "details":
            self._details_depth += 1
            if "settings-advanced" in attrs.get("class", "").split():
                self.advanced_count += 1
                self._advanced_at.append(self._details_depth)
        elif tag in _CONTROLS:
            owner = attrs.get("form") or (self._form_stack[-1] if self._form_stack else None)
            if self._advanced_at and attrs.get("name"):
                self.advanced_names.add(attrs["name"])
            if owner is not None:
                control = dict(attrs, _tag=tag)
                self.forms.setdefault(owner, []).append(control)
                if tag == "textarea":
                    control["value"] = ""
                    self._textarea = control

    def handle_data(self, data: str) -> None:
        if self._textarea is not None:
            self._textarea["value"] += data

    def handle_endtag(self, tag: str) -> None:
        if tag == "form" and self._form_stack:
            self._form_stack.pop()
        elif tag == "details":
            if self._advanced_at and self._advanced_at[-1] == self._details_depth:
                self._advanced_at.pop()
            self._details_depth -= 1
        elif tag == "textarea":
            self._textarea = None


def _parse(body: str) -> _FormParser:
    parser = _FormParser()
    parser.feed(body)
    return parser


def _as_form(pairs: list[tuple[str, str]]) -> dict[str, list[str]]:
    form: dict[str, list[str]] = {}
    for name, value in pairs:
        form.setdefault(name, []).append(value)
    return form


def _submission(controls: list[dict[str, str]]) -> list[tuple[str, str]]:
    """What a browser posts for an untouched form (no submit button pressed)."""
    data: list[tuple[str, str]] = []
    for c in controls:
        name = c.get("name")
        if not name or "disabled" in c or c["_tag"] == "button":
            continue
        kind = c.get("type", "text")
        if kind in ("checkbox", "radio") and "checked" not in c:
            continue
        if c["_tag"] == "select":
            continue  # none of the pages under test leave a select unhandled
        data.append((name, c.get("value", "on" if kind == "checkbox" else "")))
    return data


@pytest.fixture()
def client(session_factory: sessionmaker[Session], tmp_path: Path) -> TestClient:
    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        voxint_user=CREDS[0],
        voxint_password=CREDS[1],
        media_root=tmp_path,
        console_settings_enabled=True,
    )
    test_client = TestClient(
        create_app(settings=settings, session_factory=session_factory),
        follow_redirects=False,
    )
    test_client.auth = CREDS
    seed_onboarded(session_factory)
    return test_client


@pytest.mark.parametrize(
    ("path", "form_id", "advanced_fields"),
    [
        (
            "/settings",
            "settings-general-form",
            {
                "enrichment_names_llm_enabled",
                "enrichment_run_assets_enabled",
                "enrichment_run_assets_autogenerate",
                "llm_bundled_enabled",
            },
        ),
        ("/settings/ai", "settings-ai-form", {"llm_base_url", "llm_model", "llm_api_key"}),
        (
            "/settings/media",
            "settings-media-form",
            {
                "enrichment_web_research_enabled",
                "web_search_base_url",
                "web_search_api_key",
                "source_authority_domains",
            },
        ),
    ],
)
def test_advanced_fields_stay_in_their_form(
    client: TestClient, path: str, form_id: str, advanced_fields: set[str]
) -> None:
    body = client.get(path).text
    parsed = _parse(body)
    assert parsed.advanced_count == 1
    assert "<summary>Advanced" in body
    # Closed by default: the plain settings lead.
    assert "data-settings-advanced>" in body
    assert advanced_fields <= parsed.advanced_names
    names = {c.get("name") for c in parsed.forms[form_id]}
    assert advanced_fields <= names
    # The hidden reconcile markers of enabled advanced switches travel too.
    rendered = {c.get("value") for c in parsed.forms[form_id] if c.get("name") == "_rendered"}
    assert rendered & advanced_fields or path == "/settings/ai"


@pytest.mark.parametrize("path", ["/settings/hardware", "/settings/database"])
def test_read_only_tabs_put_env_keys_under_advanced(client: TestClient, path: str) -> None:
    body = client.get(path).text
    assert _parse(body).advanced_count == 1
    head, _, advanced = body.partition("data-settings-advanced")
    env_key = "ASR_URL" if path.endswith("hardware") else "MEDIA_RETENTION_SECONDS"
    assert env_key not in head
    assert env_key in advanced


def test_ai_endpoint_saved_from_the_advanced_disclosure(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    body = client.get("/settings/ai").text
    data = [
        (name, "http://127.0.0.1:9/v1" if name == "llm_base_url" else value)
        for name, value in _submission(_parse(body).forms["settings-ai-form"])
    ]
    assert ("llm_base_url", "http://127.0.0.1:9/v1") in data
    response = client.post("/settings/ai", data=_as_form(data))
    assert response.status_code == 303, response.text[:500]
    with session_factory() as session:
        row = get_app_settings(session)
        assert row is not None
        assert row.llm_base_url == "http://127.0.0.1:9/v1"


def test_general_advanced_switch_saves_with_the_features_form(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    body = client.get("/settings").text
    data = _submission(_parse(body).forms["settings-general-form"])
    data = [(n, v) for n, v in data if n != "llm_bundled_enabled"]
    data.append(("llm_bundled_enabled", "on"))
    response = client.post("/settings", data=_as_form(data))
    assert response.status_code == 303, response.text[:500]
    with session_factory() as session:
        row = get_app_settings(session)
        assert row is not None
        assert row.llm_bundled_enabled is True


def test_filler_and_glossary_labels_sit_above_their_boxes(client: TestClient) -> None:
    body = client.get("/settings").text
    assert ".settings .field textarea { display: block;" in body
    assert '<label for="fillers-add">' in body
    assert '<label for="fillers-keep">' in body


@pytest.mark.parametrize(
    "path",
    [
        "/settings",
        "/settings/ai",
        "/settings/media",
        "/settings/hardware",
        "/settings/database",
        "/settings/plugins",
        "/settings/status",
    ],
)
def test_settings_copy_has_no_dash_separators(client: TestClient, path: str) -> None:
    body = client.get(path).text
    main = body[body.index('aria-label="Settings pages"') :]
    # Drop inline scripts (the tab strip's disclosure opener and the hash
    # redirect): code, not copy. Everything else on the page is still checked.
    main = re.sub(r"<script>.*?</script>", "", main, flags=re.DOTALL)
    assert " -- " not in main
    # Table cells use a lone em dash for "no value"; no sentence uses one.
    for line in main.splitlines():
        text = line.strip()
        if "\u2014" in text:
            assert text in {"\u2014", "<td>\u2014</td>"}, text


def test_general_advanced_opens_on_a_features_error(client: TestClient) -> None:
    """Review of UX batch 2: turning on an AI feature while AI clean-up is off is
    refused, and the switch the error names sits under Advanced, so the
    disclosure opens on the error render. The page renders that switch disabled
    while AI clean-up is off, so this posts what a page loaded before AI clean-up
    was turned off (in another tab) would send."""
    body = client.get("/settings").text
    data = _submission(_parse(body).forms["settings-general-form"])
    data = [(n, v) for n, v in data if n != "enrichment_run_assets_enabled"]
    data.append(("enrichment_run_assets_enabled", "on"))
    data.append(("_rendered", "enrichment_run_assets_enabled"))
    response = client.post("/settings", data=_as_form(data))
    assert response.status_code == 200
    assert "“Summaries and topics” (under Advanced) needs AI clean-up" in response.text
    assert "data-settings-advanced open>" in response.text
    # A clean render stays closed.
    assert "data-settings-advanced>" in client.get("/settings").text


def _media_post(client: TestClient, overrides: dict[str, str]) -> Any:
    body = client.get("/settings/media").text
    data = [
        (n, v) for n, v in _submission(_parse(body).forms["settings-media-form"])
        if n not in overrides
    ]
    data.extend(overrides.items())
    return client.post("/settings/media", data=_as_form(data))


def test_media_advanced_saves_endpoint_and_producer(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    """Review of UX batch 2: the Media tab's Advanced fields (search endpoint and
    the "Research each recording" switch) persist with the tab's one Save."""
    with session_factory() as session:
        row = get_app_settings(session)
        assert row is not None
        row.llm_enabled = True
        row.llm_base_url = "http://127.0.0.1:9/v1"
        session.commit()
    response = _media_post(
        client,
        {
            "voxint_web_research": "on",
            "web_search_base_url": "http://127.0.0.1:9/search",
            "enrichment_web_research_enabled": "on",
        },
    )
    assert response.status_code == 303, response.text[:800]
    with session_factory() as session:
        row = get_app_settings(session)
        assert row is not None
        assert row.web_search_base_url == "http://127.0.0.1:9/search"
        assert row.voxint_web_research is True
        assert row.enrichment_web_research_enabled is True


def test_media_advanced_opens_on_a_web_research_error(client: TestClient) -> None:
    """Web research on with no endpoint is refused; the endpoint field is under
    Advanced, so the disclosure opens on the error render."""
    response = _media_post(client, {"voxint_web_research": "on", "web_search_base_url": ""})
    assert response.status_code == 200
    assert "Enter one under Advanced" in response.text
    assert "data-settings-advanced open>" in response.text


def test_tab_strip_opens_a_disclosure_for_a_fragment_link(client: TestClient) -> None:
    """A fragment into a closed Advanced section (old deep links, a reset's
    #sw-<flag> redirect) opens it; the new section anchors redirect to their tab."""
    body = client.get("/settings").text
    assert 'el.closest("details")' in body
    assert '"llm-endpoint": "ai"' in body
    assert '"sources-advanced": "media"' in body
    assert 'id="features-advanced"' in body
