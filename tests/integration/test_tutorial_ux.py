"""The guided-tutorial UX (issue #3, slice 6) end to end against real Postgres.

Server-rendered ``?tutorial=<step>`` banners are injected into the EXISTING
run/review/workbench pages ONLY for the real seeded tutorial run and only on the
step's bound page; a spoofed param, the wrong page, or a non-tutorial run shows
nothing. Claiming the tutorial run continues the walkthrough on RUN IDENTITY (any
claim control, not a hidden form field), the adjudicate→export link preserves the
claim token, htmx label swaps never clobber the banner, completion is an explicit
idempotent CSRF-guarded POST, and replay clears completion without touching prior
rulings. The setup finish launches the tutorial only after onboarding commits.
"""

import uuid
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session, sessionmaker

from tests.integration.conftest import seed_onboarded
from voxint.adjudication.resolver import adjudication_queue, label_states
from voxint.api.app import create_app
from voxint.api.csrf import (
    CSRF_CLAIM,
    CSRF_LOGIN,
    CSRF_SETTINGS,
    CSRF_SETUP,
    CSRF_TUTORIAL,
    mint_csrf_token,
)
from voxint.app_settings import get_app_settings, ready_tutorial_run_id
from voxint.config import Settings
from voxint.db.models import MediaItem, PipelineRun, RunStatus, UserRole
from voxint.db.session import session_scope
from voxint.speakers.matching import MatchingGates
from voxint.tutorial.seed import seed_tutorial_run
from voxint.users import create_user

CREDS = ("reviewer", "s3cret")
_CSRF_KEY = "tutorial-ux-test-csrf-key"  # low-entropy; a known secret lets tests mint

# Labels of the committed three-speaker sample (see tutorial/assets/utterance.json).
GROUNDED_LABEL = "SPEAKER_00"  # grounded cosine → Jordan Rivera (Tutorial)
HEARD_LABEL = "SPEAKER_01"  # unresolved, heard name "Priya"
UNRESOLVED_LABEL = "SPEAKER_02"  # purely unresolved

# The rendered walkthrough banner carries this aria-label — a marker that appears
# only in the fragment partial, never in the base stylesheet or the settings-page
# "Tutorial complete" celebration, so its presence/absence is an exact banner test.
BANNER = 'aria-label="Guided tutorial"'


@pytest.fixture()
def settings(tmp_path: Path) -> Settings:
    return Settings(
        voxint_user=CREDS[0],
        voxint_password=CREDS[1],
        media_root=tmp_path,
        csrf_secret=_CSRF_KEY,
        review_claim_ttl_seconds=600,
    )


def _client(
    session_factory: sessionmaker[Session], settings: Settings, *, onboarded: bool
) -> TestClient:
    client = TestClient(create_app(settings=settings, session_factory=session_factory))
    client.auth = CREDS
    if onboarded:
        seed_onboarded(session_factory)
    return client


@pytest.fixture()
def client(
    session_factory: sessionmaker[Session], settings: Settings
) -> TestClient:
    return _client(session_factory, settings, onboarded=True)


@pytest.fixture()
def tutorial_run_id(
    session_factory: sessionmaker[Session], settings: Settings
) -> uuid.UUID:
    with session_scope(session_factory) as session:
        return seed_tutorial_run(
            session, media_root=settings.media_root, settings=settings
        )


def _media_id(session_factory: sessionmaker[Session], run_id: uuid.UUID) -> uuid.UUID:
    with session_scope(session_factory) as session:
        run = session.get(PipelineRun, run_id)
        assert run is not None
        return run.media_item_id


def _tour_start(session_factory: sessionmaker[Session], run_id: uuid.UUID) -> str:
    """The tour's first step: the editor for the tutorial recording (P4)."""
    return f"/media/{_media_id(session_factory, run_id)}/editor?run={run_id}&tutorial=review"


def _plain_completed_run(session_factory: sessionmaker[Session]) -> uuid.UUID:
    """A minimal COMPLETED run that is NOT the tutorial run."""
    with session_scope(session_factory) as session:
        media = MediaItem(source_path=f"incoming/{uuid.uuid4()}.wav", media_type="audio/wav")
        session.add(media)
        session.flush()
        run = PipelineRun(media_item_id=media.id, status=RunStatus.COMPLETED.value)
        session.add(run)
        session.flush()
        return run.id


def _claim(client: TestClient, run_id: uuid.UUID) -> str:
    """Claim a run the ordinary way (no tutorial-specific form field).

    Tutorial continuation is keyed on run identity in the claim route, so an
    ordinary claim of the tutorial run continues the walkthrough — that IS the
    behaviour under test, not a special form field.
    """
    resp = client.post(
        f"/review/{run_id}/claim",
        data={"csrf_token": mint_csrf_token(_CSRF_KEY, CSRF_CLAIM)},
        follow_redirects=False,
    )
    assert resp.status_code == 303, resp.text
    return resp.headers["location"]


def _token(location: str) -> str:
    return location.split("token=")[1].split("&")[0]


def _decide(client: TestClient, run_id: uuid.UUID, label: str, token: str, action: str) -> None:
    resp = client.post(
        f"/review/{run_id}/labels/{label}/decision",
        data={"rematch_seen": 0, "token": token, "nonce": uuid.uuid4().hex, "action": action},
        follow_redirects=False,
    )
    assert resp.status_code in (200, 303), resp.text


def _finish_post(client: TestClient) -> None:
    resp = client.post(
        "/settings/tutorial/complete",
        data={"csrf_token": mint_csrf_token(_CSRF_KEY, CSRF_TUTORIAL)},
        follow_redirects=False,
    )
    assert resp.status_code == 303


# ---------------------------------------------------------------- banner gating


def test_run_step_is_the_last_step_with_finish(
    client: TestClient, tutorial_run_id: uuid.UUID
) -> None:
    # The run page is the tour's LAST stop (P4), described in plain words, and it
    # carries the explicit Finish control.
    resp = client.get(f"/runs/{tutorial_run_id}?tutorial=record")
    assert resp.status_code == 200
    assert BANNER in resp.text
    assert "Where the processing record lives" in resp.text
    assert "step 5 of 5" in resp.text
    assert "stage ledger" not in resp.text
    assert 'action="/settings/tutorial/complete"' in resp.text
    assert "Finish tutorial" in resp.text


# The run page's Manage card (restart / archive / delete derived files) is hidden
# while the tour's banner shows, and only then.
MANAGE = "<h2>Manage</h2>"


def test_manage_hidden_during_tour(
    client: TestClient, tutorial_run_id: uuid.UUID
) -> None:
    resp = client.get(f"/runs/{tutorial_run_id}?tutorial=record")
    assert resp.status_code == 200
    assert MANAGE not in resp.text
    assert f'action="/runs/{tutorial_run_id}/restart"' not in resp.text
    assert f'action="/runs/{tutorial_run_id}/archive"' not in resp.text
    assert f'action="/runs/{tutorial_run_id}/media/delete"' not in resp.text


def test_manage_present_outside_tour(
    client: TestClient,
    tutorial_run_id: uuid.UUID,
    session_factory: sessionmaker[Session],
) -> None:
    # The tutorial run without the tour param keeps its Manage card.
    resp = client.get(f"/runs/{tutorial_run_id}")
    assert MANAGE in resp.text
    assert f'action="/runs/{tutorial_run_id}/restart"' in resp.text
    assert f'action="/runs/{tutorial_run_id}/media/delete"' in resp.text
    # A spoofed tour param on any other run changes nothing either.
    other = _plain_completed_run(session_factory)
    resp = client.get(f"/runs/{other}?tutorial=record")
    assert MANAGE in resp.text
    assert f'action="/runs/{other}/archive"' in resp.text
    # Nor does a tour step bound to a different page.
    resp = client.get(f"/runs/{tutorial_run_id}?tutorial=review")
    assert MANAGE in resp.text


# ----------------------------------------------------------- tour starts in editor


def test_tour_first_step_is_the_editor(
    client: TestClient,
    tutorial_run_id: uuid.UUID,
    session_factory: sessionmaker[Session],
) -> None:
    start = _tour_start(session_factory, tutorial_run_id)
    resp = client.get(start)
    assert resp.status_code == 200
    assert BANNER in resp.text
    assert "step 1 of 5" in resp.text
    assert "Start in the editor" in resp.text
    # #893: a single operator's editor claims the run by itself on load, so
    # step 1 offers no claim and does not talk about other people. It links
    # straight on to naming the voices (the next page claims again).
    media_id = _media_id(session_factory, tutorial_run_id)
    assert f'action="/media/{media_id}/editor/claim"' not in resp.text
    assert "Claim the tutorial run" not in resp.text
    assert "anyone else" not in resp.text
    assert "Claim it first" not in resp.text
    assert "Claim the recording first" not in resp.text
    nxt = f"/media/{media_id}/editor?run={tutorial_run_id}&amp;tutorial=adjudicate"
    assert f'href="{nxt}"' in resp.text
    assert "Continue to naming the voices" in resp.text


def test_single_user_later_editor_steps_continue_without_a_token(
    client: TestClient,
    tutorial_run_id: uuid.UUID,
    session_factory: sessionmaker[Session],
) -> None:
    # #893: the steps a single operator reaches from step 1's link carry no
    # token; each still links on instead of asking for a claim.
    media_id = _media_id(session_factory, tutorial_run_id)
    base = f"/media/{media_id}/editor?run={tutorial_run_id}"
    for step, nxt in (("adjudicate", "check_words"), ("check_words", "export")):
        resp = client.get(f"{base}&tutorial={step}")
        assert resp.status_code == 200
        assert f'href="{base.replace("&", "&amp;")}&amp;tutorial={nxt}"' in resp.text
        assert f'action="/media/{media_id}/editor/claim"' not in resp.text


def test_single_user_step_link_keeps_a_live_token(
    client: TestClient,
    tutorial_run_id: uuid.UUID,
    session_factory: sessionmaker[Session],
) -> None:
    token = _token(_claim(client, tutorial_run_id))
    media_id = _media_id(session_factory, tutorial_run_id)
    resp = client.get(
        f"/media/{media_id}/editor?run={tutorial_run_id}&token={token}&tutorial=review"
    )
    assert (
        f"?run={tutorial_run_id}&amp;token={token}&amp;tutorial=adjudicate" in resp.text
    )


def test_export_step_continues_to_run_page(
    client: TestClient,
    tutorial_run_id: uuid.UUID,
    session_factory: sessionmaker[Session],
) -> None:
    token = _token(_claim(client, tutorial_run_id))
    media_id = _media_id(session_factory, tutorial_run_id)
    resp = client.get(
        f"/media/{media_id}/editor?run={tutorial_run_id}&token={token}&tutorial=export"
    )
    assert resp.status_code == 200
    assert "step 4 of 5" in resp.text
    assert f'href="/runs/{tutorial_run_id}?tutorial=record"' in resp.text
    # Finish moved to the last step; export no longer carries it.
    assert 'action="/settings/tutorial/complete"' not in resp.text


def test_no_banner_without_param(
    client: TestClient, tutorial_run_id: uuid.UUID
) -> None:
    resp = client.get(f"/runs/{tutorial_run_id}")
    assert resp.status_code == 200
    assert BANNER not in resp.text


def test_no_banner_on_non_tutorial_run_even_with_param(
    client: TestClient,
    tutorial_run_id: uuid.UUID,
    session_factory: sessionmaker[Session],
) -> None:
    other = _plain_completed_run(session_factory)
    resp = client.get(f"/runs/{other}?tutorial=record")
    assert resp.status_code == 200
    assert BANNER not in resp.text


def test_wrong_step_for_page_renders_no_banner(
    client: TestClient, tutorial_run_id: uuid.UUID
) -> None:
    # adjudicate is bound to the workbench, not the run-detail page.
    resp = client.get(f"/runs/{tutorial_run_id}?tutorial=adjudicate")
    assert resp.status_code == 200
    assert BANNER not in resp.text


def test_unknown_param_is_ignored_not_422(
    client: TestClient, tutorial_run_id: uuid.UUID
) -> None:
    resp = client.get(f"/runs/{tutorial_run_id}?tutorial=bogus")
    assert resp.status_code == 200
    assert BANNER not in resp.text


def test_done_step_on_run_page_renders_no_banner(
    client: TestClient, tutorial_run_id: uuid.UUID
) -> None:
    # DONE binds to the Home page; on a run page it is a clean page-mismatch
    # (no banner), never a KeyError on the step→page map.
    resp = client.get(f"/runs/{tutorial_run_id}?tutorial=done")
    assert resp.status_code == 200
    assert BANNER not in resp.text



# Tests for tutorial banner rendering on retired review pages (workbench, queue,
# transcript stepper) were removed in issue #158. The tutorial now renders
# banners on the media editor page.


# ------------------------------------------------------ claim continuity + token


def test_claim_of_tutorial_run_lands_on_adjudicate(
    client: TestClient, tutorial_run_id: uuid.UUID
) -> None:
    # ANY ordinary claim of the (active) tutorial run continues the walkthrough —
    # no special form field — so a user can't fall out by using the queue's own
    # Review button instead of the banner's button.
    location = _claim(client, tutorial_run_id)
    assert "token=" in location
    assert "tutorial=adjudicate" in location


def test_claim_of_completed_tutorial_has_no_suffix(
    client: TestClient, tutorial_run_id: uuid.UUID
) -> None:
    # Once the tutorial is completed, the run claims normally (no banner) — the
    # continuation is gated on the walkthrough still being active.
    client.post(
        "/settings/tutorial/complete",
        data={"csrf_token": mint_csrf_token(_CSRF_KEY, CSRF_TUTORIAL)},
        follow_redirects=False,
    )
    location = _claim(client, tutorial_run_id)
    assert "token=" in location
    assert "tutorial=" not in location


def test_claim_of_non_tutorial_run_has_no_suffix(
    client: TestClient,
    tutorial_run_id: uuid.UUID,
    session_factory: sessionmaker[Session],
) -> None:
    other = _plain_completed_run(session_factory)
    location = _claim(client, other)
    # The marker is only appended for the REAL tutorial run — never an arbitrary one.
    assert "tutorial=" not in location



# Tests for tutorial step banners on retired review pages (workbench, transcript
# stepper) and htmx fragment banner exclusion (now JSON responses) were removed
# in issue #158. The tutorial flow now renders banners on the media editor page.


# --------------------------------------------------------------- settings states


def test_settings_unseeded_offers_seed_button(client: TestClient) -> None:
    # #75: the CLI-only "voxint tutorial seed" instruction is replaced by a real
    # in-UI seed button so a non-technical operator never needs the command line.
    resp = client.get("/settings")
    assert resp.status_code == 200
    assert "voxint tutorial seed" not in resp.text
    assert 'action="/settings/tutorial/seed"' in resp.text
    assert "Set up" in resp.text


def test_settings_seeded_offers_start(
    client: TestClient,
    tutorial_run_id: uuid.UUID,
    session_factory: sessionmaker[Session],
) -> None:
    resp = client.get("/settings")
    assert resp.status_code == 200
    assert "Start the guided tutorial" in resp.text
    assert _tour_start(session_factory, tutorial_run_id).replace("&", "&amp;") in resp.text


def test_settings_completed_offers_replay(
    client: TestClient, tutorial_run_id: uuid.UUID
) -> None:
    resp = client.post(
        "/settings/tutorial/complete",
        data={"csrf_token": mint_csrf_token(_CSRF_KEY, CSRF_TUTORIAL)},
        follow_redirects=False,
    )
    assert resp.status_code == 303
    page = client.get("/settings")
    assert "Replay tutorial" in page.text


FINISHED = "You finished the tour."


def test_home_done_spoof_hidden_when_incomplete(
    client: TestClient, tutorial_run_id: uuid.UUID
) -> None:
    # A bookmarked/spoofed ?tutorial=done must NOT show the finish message
    # while the tutorial is seeded-but-incomplete: Home would then claim a
    # finish and offer the tour card at once.
    resp = client.get("/?tutorial=done")
    assert resp.status_code == 200
    assert FINISHED not in resp.text
    assert TOUR_CARD in resp.text


def test_home_done_spoof_hidden_when_unseeded(client: TestClient) -> None:
    resp = client.get("/?tutorial=done")
    assert resp.status_code == 200
    assert FINISHED not in resp.text


def test_settings_never_shows_the_finish_message(
    client: TestClient, tutorial_run_id: uuid.UUID
) -> None:
    # #893: the finish message moved to Home. A Settings bookmark from before
    # shows the plain Settings page, with the tour's state and Replay.
    _finish_post(client)
    resp = client.get("/settings?tutorial=done")
    assert resp.status_code == 200
    assert FINISHED not in resp.text
    assert "You finished the tutorial" not in resp.text
    assert "You finished the tour, or hid its card on Home, on" in resp.text
    assert "Finished or closed" not in resp.text


# --------------------------------------------------------- completion + replay


def test_complete_sets_timestamp_and_redirects_to_done(
    client: TestClient,
    tutorial_run_id: uuid.UUID,
    session_factory: sessionmaker[Session],
) -> None:
    resp = client.post(
        "/settings/tutorial/complete",
        data={"csrf_token": mint_csrf_token(_CSRF_KEY, CSRF_TUTORIAL)},
        follow_redirects=False,
    )
    assert resp.status_code == 303
    assert resp.headers["location"] == "/?tutorial=done"
    with session_scope(session_factory) as session:
        row = get_app_settings(session)
        assert row is not None
        assert row.tutorial_completed_at is not None
    # #893: the finish message renders on the redirect target, Home, and the
    # tour card is gone there.
    home = client.get("/?tutorial=done").text
    assert FINISHED in home
    assert 'id="tour-done"' in home
    assert TOUR_CARD not in home
    # Plain Home (no param) does not repeat it.
    assert FINISHED not in client.get("/").text


def test_complete_is_idempotent(
    client: TestClient,
    tutorial_run_id: uuid.UUID,
    session_factory: sessionmaker[Session],
) -> None:
    token = {"csrf_token": mint_csrf_token(_CSRF_KEY, CSRF_TUTORIAL)}
    client.post("/settings/tutorial/complete", data=token, follow_redirects=False)
    with session_scope(session_factory) as session:
        first = get_app_settings(session).tutorial_completed_at  # type: ignore[union-attr]
    client.post("/settings/tutorial/complete", data=token, follow_redirects=False)
    with session_scope(session_factory) as session:
        second = get_app_settings(session).tutorial_completed_at  # type: ignore[union-attr]
    # A repost preserves the original completion time rather than rewriting it.
    assert first == second


def test_complete_requires_csrf(
    client: TestClient, tutorial_run_id: uuid.UUID
) -> None:
    resp = client.post(
        "/settings/tutorial/complete", data={"csrf_token": "bad"}, follow_redirects=False
    )
    assert resp.status_code == 403


def test_complete_409_when_unseeded(client: TestClient) -> None:
    resp = client.post(
        "/settings/tutorial/complete",
        data={"csrf_token": mint_csrf_token(_CSRF_KEY, CSRF_TUTORIAL)},
        follow_redirects=False,
    )
    assert resp.status_code == 409


def test_replay_clears_completion_preserves_rulings(
    client: TestClient,
    tutorial_run_id: uuid.UUID,
    session_factory: sessionmaker[Session],
) -> None:
    # Make a ruling, complete, then replay: completion clears, the ruling remains.
    token = _token(_claim(client, tutorial_run_id))
    _decide(client, tutorial_run_id, HEARD_LABEL, token, "exclude")
    client.post(
        "/settings/tutorial/complete",
        data={"csrf_token": mint_csrf_token(_CSRF_KEY, CSRF_TUTORIAL)},
        follow_redirects=False,
    )
    resp = client.post(
        "/settings/tutorial/replay",
        data={"csrf_token": mint_csrf_token(_CSRF_KEY, CSRF_TUTORIAL)},
        follow_redirects=False,
    )
    assert resp.status_code == 303
    assert resp.headers["location"] == _tour_start(session_factory, tutorial_run_id)
    with session_scope(session_factory) as session:
        row = get_app_settings(session)
        assert row is not None
        assert row.tutorial_completed_at is None  # cleared
        # The exclude ruling is preserved — replay is non-destructive.
        states = {s.label: s for s in label_states(session, tutorial_run_id)}
        assert states[HEARD_LABEL].resolution.value == "human_exclude"


def test_replay_requires_csrf(
    client: TestClient, tutorial_run_id: uuid.UUID
) -> None:
    resp = client.post(
        "/settings/tutorial/replay", data={"csrf_token": "bad"}, follow_redirects=False
    )
    assert resp.status_code == 403


def test_replay_409_when_unseeded(client: TestClient) -> None:
    resp = client.post(
        "/settings/tutorial/replay",
        data={"csrf_token": mint_csrf_token(_CSRF_KEY, CSRF_TUTORIAL)},
        follow_redirects=False,
    )
    assert resp.status_code == 409


# ----------------------------------------------------- launch after onboarding


def test_finish_launches_tutorial_when_requested_and_seeded(
    session_factory: sessionmaker[Session],
    settings: Settings,
    tutorial_run_id: uuid.UUID,
) -> None:
    # #75: the "Finish setup & start tutorial" button posts start_tutorial=1, which
    # drives the launch — a seeded run is entered directly.
    client = _client(session_factory, settings, onboarded=False)
    resp = client.post(
        "/setup/finish",
        data={"csrf_token": mint_csrf_token(_CSRF_KEY, CSRF_SETUP), "start_tutorial": "1"},
        follow_redirects=False,
    )
    assert resp.status_code == 303
    assert resp.headers["location"] == _tour_start(session_factory, tutorial_run_id)


def test_finish_plain_does_not_launch_seeded_tutorial(
    session_factory: sessionmaker[Session],
    settings: Settings,
    tutorial_run_id: uuid.UUID,
) -> None:
    # #75 (label-never-lies): a plain "Finish setup" must NOT launch a tutorial even
    # when one is already seeded — the redirect follows the operator's intent
    # (start_tutorial), never mere availability.
    client = _client(session_factory, settings, onboarded=False)
    resp = client.post(
        "/setup/finish",
        data={"csrf_token": mint_csrf_token(_CSRF_KEY, CSRF_SETUP)},
        follow_redirects=False,
    )
    assert resp.status_code == 303
    assert resp.headers["location"] == "/media"


def test_finish_plain_falls_back_to_media_when_unseeded(
    session_factory: sessionmaker[Session], settings: Settings
) -> None:
    client = _client(session_factory, settings, onboarded=False)
    resp = client.post(
        "/setup/finish",
        data={"csrf_token": mint_csrf_token(_CSRF_KEY, CSRF_SETUP)},
        follow_redirects=False,
    )
    assert resp.status_code == 303
    assert resp.headers["location"] == "/media"


# ------------------------------------------------------------- full walkthrough


def test_full_walkthrough_resolves_and_leaves_queue(
    client: TestClient,
    tutorial_run_id: uuid.UUID,
    session_factory: sessionmaker[Session],
) -> None:
    # run → review (claim, continue) → adjudicate the two unresolved voices → the
    # run is fully resolved and drops out of the adjudication queue → finish.
    location = _claim(client, tutorial_run_id)
    assert "tutorial=adjudicate" in location
    token = _token(location)
    _decide(client, tutorial_run_id, HEARD_LABEL, token, "exclude")
    _decide(client, tutorial_run_id, UNRESOLVED_LABEL, token, "exclude")
    with session_scope(session_factory) as session:
        assert not any(
            e.run_id == tutorial_run_id
            for e in adjudication_queue(session, gates=MatchingGates())
        )
    finish = client.post(
        "/settings/tutorial/complete",
        data={"csrf_token": mint_csrf_token(_CSRF_KEY, CSRF_TUTORIAL)},
        follow_redirects=False,
    )
    assert finish.status_code == 303
    assert finish.headers["location"] == "/?tutorial=done"


# ------------------------------------------------------------- Home tour card

TOUR_CARD = 'id="tour-card"'


def test_home_card_shown_while_tour_untaken(
    client: TestClient,
    tutorial_run_id: uuid.UUID,
    session_factory: sessionmaker[Session],
) -> None:
    resp = client.get("/")
    assert resp.status_code == 200
    assert TOUR_CARD in resp.text
    assert "New here? Take the 5-minute tour" in resp.text
    # Its start link is the tour's first step, in the editor.
    start = _tour_start(session_factory, tutorial_run_id).replace("&", "&amp;")
    assert f'href="{start}"' in resp.text
    assert 'action="/settings/tutorial/dismiss"' in resp.text


def test_home_card_hidden_after_dismissal_and_stays_hidden(
    client: TestClient,
    tutorial_run_id: uuid.UUID,
    session_factory: sessionmaker[Session],
) -> None:
    resp = client.post(
        "/settings/tutorial/dismiss",
        data={"csrf_token": mint_csrf_token(_CSRF_KEY, CSRF_TUTORIAL)},
        follow_redirects=False,
    )
    assert resp.status_code == 303
    assert resp.headers["location"] == "/"
    # Persisted server-side (not per browser): a fresh client sees no card either.
    with session_scope(session_factory) as session:
        row = get_app_settings(session)
        assert row is not None
        assert row.tutorial_completed_at is not None
    assert TOUR_CARD not in client.get("/").text
    fresh = TestClient(client.app)
    fresh.auth = CREDS
    assert TOUR_CARD not in fresh.get("/").text
    # Settings keeps the entry point, worded honestly for a closed (not finished)
    # tour, and replaying brings the card back.
    settings_page = client.get("/settings").text
    assert "You finished the tour, or hid its card on Home, on" in settings_page
    assert "Replay tutorial" in settings_page
    client.post(
        "/settings/tutorial/replay",
        data={"csrf_token": mint_csrf_token(_CSRF_KEY, CSRF_TUTORIAL)},
        follow_redirects=False,
    )
    assert TOUR_CARD in client.get("/").text


def test_home_card_hidden_when_tour_finished(
    client: TestClient, tutorial_run_id: uuid.UUID
) -> None:
    client.post(
        "/settings/tutorial/complete",
        data={"csrf_token": mint_csrf_token(_CSRF_KEY, CSRF_TUTORIAL)},
        follow_redirects=False,
    )
    assert TOUR_CARD not in client.get("/").text


def test_home_card_hidden_when_tutorial_absent(client: TestClient) -> None:
    resp = client.get("/")
    assert resp.status_code == 200
    assert TOUR_CARD not in resp.text


def test_home_card_hidden_when_tutorial_recording_purged(
    client: TestClient,
    tutorial_run_id: uuid.UUID,
    session_factory: sessionmaker[Session],
) -> None:
    # A permanently deleted tutorial recording is "not available" (#676).
    from datetime import UTC, datetime

    media_id = _media_id(session_factory, tutorial_run_id)
    with session_scope(session_factory) as session:
        media = session.get(MediaItem, media_id)
        assert media is not None
        media.purged_at = datetime.now(tz=UTC)
    assert TOUR_CARD not in client.get("/").text


def _dismiss_location(client: TestClient, csrf: str | None = None) -> str:
    resp = client.post(
        "/settings/tutorial/dismiss",
        data={"csrf_token": csrf or mint_csrf_token(_CSRF_KEY, CSRF_TUTORIAL)},
        follow_redirects=False,
    )
    assert resp.status_code == 303, resp.text
    return str(resp.headers["location"])


def _completed_at(session_factory: sessionmaker[Session]) -> object:
    with session_scope(session_factory) as session:
        row = get_app_settings(session)
        return row.tutorial_completed_at if row is not None else None


@pytest.mark.parametrize(
    "csrf",
    [
        "bad",
        # The broad Settings token and a claim token are both refused: dismiss
        # has its own CSRF action (CSRF_TUTORIAL).
        mint_csrf_token(_CSRF_KEY, CSRF_SETTINGS),
        mint_csrf_token(_CSRF_KEY, CSRF_CLAIM),
    ],
    ids=["garbage", "settings-token", "claim-token"],
)
def test_dismiss_refuses_wrong_token_with_plain_home_notice(
    client: TestClient,
    tutorial_run_id: uuid.UUID,
    session_factory: sessionmaker[Session],
    csrf: str,
) -> None:
    assert _dismiss_location(client, csrf=csrf) == "/?tour=expired"
    assert _completed_at(session_factory) is None
    home = client.get("/?tour=expired").text
    assert "was not hidden" in home
    assert TOUR_CARD in home  # still offered, with a fresh token


def test_dismiss_when_unseeded_goes_home_with_notice(client: TestClient) -> None:
    assert _dismiss_location(client) == "/?tour=unavailable"
    assert "not set up any more" in client.get("/?tour=unavailable").text


def test_home_ignores_unknown_tour_notice(client: TestClient) -> None:
    # Only the closed set of outcome codes renders; the raw value is never echoed.
    resp = client.get("/?tour=made-up")
    assert resp.status_code == 200
    assert '<p class="notice" role="status">' not in resp.text
    assert "made-up" not in resp.text


def test_repeated_dismiss_is_idempotent(
    client: TestClient,
    tutorial_run_id: uuid.UUID,
    session_factory: sessionmaker[Session],
) -> None:
    assert _dismiss_location(client) == "/"
    first = _completed_at(session_factory)
    assert first is not None
    assert _dismiss_location(client) == "/"
    assert _completed_at(session_factory) == first


# ------------------------------------------------- stale links and finished tour


def test_legacy_start_link_redirects_to_tour_start(
    client: TestClient,
    tutorial_run_id: uuid.UUID,
    session_factory: sessionmaker[Session],
) -> None:
    # Before #833 P4, /runs/<id>?tutorial=run was the first step. A bookmark must
    # land on the tour's start, not on the last step and its Finish.
    resp = client.get(f"/runs/{tutorial_run_id}?tutorial=run", follow_redirects=False)
    assert resp.status_code == 303
    assert resp.headers["location"] == _tour_start(session_factory, tutorial_run_id)


def test_legacy_start_link_is_plain_run_page_once_finished(
    client: TestClient, tutorial_run_id: uuid.UUID
) -> None:
    _dismiss_location(client)
    resp = client.get(f"/runs/{tutorial_run_id}?tutorial=run", follow_redirects=False)
    assert resp.status_code == 200
    assert BANNER not in resp.text
    assert MANAGE in resp.text


def test_legacy_start_link_on_other_run_is_ignored(
    client: TestClient,
    tutorial_run_id: uuid.UUID,
    session_factory: sessionmaker[Session],
) -> None:
    other = _plain_completed_run(session_factory)
    resp = client.get(f"/runs/{other}?tutorial=run", follow_redirects=False)
    assert resp.status_code == 200
    assert MANAGE in resp.text


def test_manage_returns_once_tour_finished_even_with_param(
    client: TestClient, tutorial_run_id: uuid.UUID
) -> None:
    client.post(
        "/settings/tutorial/complete",
        data={"csrf_token": mint_csrf_token(_CSRF_KEY, CSRF_TUTORIAL)},
        follow_redirects=False,
    )
    resp = client.get(f"/runs/{tutorial_run_id}?tutorial=record")
    assert resp.status_code == 200
    assert BANNER not in resp.text
    assert MANAGE in resp.text


def test_finish_refuses_settings_token(
    client: TestClient,
    tutorial_run_id: uuid.UUID,
    session_factory: sessionmaker[Session],
) -> None:
    resp = client.post(
        "/settings/tutorial/complete",
        data={"csrf_token": mint_csrf_token(_CSRF_KEY, CSRF_SETTINGS)},
        follow_redirects=False,
    )
    assert resp.status_code == 403
    assert _completed_at(session_factory) is None


# ------------------------------------------------------- multi-user roles


_PASSWORDS = {
    "admin": "admin-pass-123",
    "reviewer": "reviewer-pass-456",
    "viewer": "viewer-pass-789",
}


@pytest.fixture()
def multi_user(
    session_factory: sessionmaker[Session], tmp_path: Path
) -> dict[str, TestClient]:
    """Logged-in clients for an admin, a reviewer and a viewer, plus a seeded tour."""
    settings = Settings(
        voxint_multi_user=True,
        voxint_user="ignored",
        voxint_password="ignored",
        media_root=tmp_path,
        csrf_secret=_CSRF_KEY,
        review_claim_ttl_seconds=600,
    )
    seed_onboarded(session_factory)
    with session_scope(session_factory) as session:
        create_user(session, username="admin", password=_PASSWORDS["admin"])
        create_user(
            session, username="reviewer", password=_PASSWORDS["reviewer"], role=UserRole.REVIEWER
        )
        create_user(
            session, username="viewer", password=_PASSWORDS["viewer"], role=UserRole.VIEWER
        )
        seed_tutorial_run(session, media_root=tmp_path, settings=settings)
    app = create_app(settings=settings, session_factory=session_factory)
    clients: dict[str, TestClient] = {}
    for name, password in _PASSWORDS.items():
        c = TestClient(app, follow_redirects=False)
        resp = c.post(
            "/login",
            data={
                "username": name,
                "password": password,
                "csrf_token": mint_csrf_token(_CSRF_KEY, CSRF_LOGIN),
                "next": "/",
            },
        )
        assert resp.status_code == 303, resp.text
        clients[name] = c
    return clients


def _tutorial_run(session_factory: sessionmaker[Session]) -> uuid.UUID:
    with session_scope(session_factory) as session:
        run_id = ready_tutorial_run_id(session)
        assert run_id is not None
        return run_id


@pytest.mark.parametrize("role", ["reviewer", "viewer"])
def test_non_admin_cannot_dismiss_and_sees_no_card(
    multi_user: dict[str, TestClient],
    session_factory: sessionmaker[Session],
    role: str,
) -> None:
    client = multi_user[role]
    home = client.get("/")
    assert home.status_code == 200
    assert TOUR_CARD not in home.text
    resp = client.post(
        "/settings/tutorial/dismiss",
        data={"csrf_token": mint_csrf_token(_CSRF_KEY, CSRF_TUTORIAL)},
    )
    assert resp.status_code == 403
    assert _completed_at(session_factory) is None
    # The admin still gets the card.
    assert TOUR_CARD in multi_user["admin"].get("/").text


def test_reviewer_last_step_has_no_finish_and_keeps_manage(
    multi_user: dict[str, TestClient], session_factory: sessionmaker[Session]
) -> None:
    run_id = _tutorial_run(session_factory)
    resp = multi_user["reviewer"].get(f"/runs/{run_id}?tutorial=record")
    assert resp.status_code == 200
    assert BANNER in resp.text
    assert "An admin can finish the tour" in resp.text
    assert "hidden during the tour" not in resp.text
    assert 'action="/settings/tutorial/complete"' not in resp.text
    assert MANAGE in resp.text


def test_admin_last_step_has_finish_and_hides_manage(
    multi_user: dict[str, TestClient], session_factory: sessionmaker[Session]
) -> None:
    run_id = _tutorial_run(session_factory)
    resp = multi_user["admin"].get(f"/runs/{run_id}?tutorial=record")
    assert resp.status_code == 200
    assert 'action="/settings/tutorial/complete"' in resp.text
    assert MANAGE not in resp.text


def test_multi_user_step_one_offers_the_claim(
    multi_user: dict[str, TestClient], session_factory: sessionmaker[Session]
) -> None:
    # With several users the editor waits for a claim, so step 1 offers it and
    # says why: other people really can change the recording (#893).
    run_id = _tutorial_run(session_factory)
    media_id = _media_id(session_factory, run_id)
    resp = multi_user["admin"].get(f"/media/{media_id}/editor?run={run_id}&tutorial=review")
    assert resp.status_code == 200
    assert f'action="/media/{media_id}/editor/claim"' in resp.text
    assert "Claim the tutorial run" in resp.text
    assert "Claim the recording first: claiming saves your changes" in resp.text
    assert "stops other people changing the recording" in resp.text
    assert "anyone else" not in resp.text
    # No continue link until the claim: the next steps need it.
    assert "Continue to naming the voices" not in resp.text


def _finish(client: TestClient) -> str:
    _finish_post(client)
    return client.get("/?tutorial=done").text


def test_finish_message_says_what_was_done_when_nothing_was(
    client: TestClient, tutorial_run_id: uuid.UUID
) -> None:
    # #880: clicking straight through the tour must not read as a full run.
    page = _finish(client)
    assert FINISHED in page
    assert "You have completed one full run" not in page
    assert "You have not decided on any of the 3 voices yet." in page
    assert "Voxint matched 1 by itself." in page
    assert "2 still need you, and you can finish the sample any time from Media." in page


def test_finish_message_counts_the_voices_decided(
    client: TestClient, tutorial_run_id: uuid.UUID
) -> None:
    token = _token(_claim(client, tutorial_run_id))
    _decide(client, tutorial_run_id, UNRESOLVED_LABEL, token, "unknown")
    page = _finish(client)
    assert "You decided on 1 of the 3 voices." in page
    assert "1 still needs you" in page
    _decide(client, tutorial_run_id, HEARD_LABEL, token, "exclude")
    assert "Every voice in the sample is settled." in client.get("/?tutorial=done").text
