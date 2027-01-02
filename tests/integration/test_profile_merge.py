"""Merging two people from a speaker's profile page (Bug C).

The default Speakers pages had only a placeholder "Merge" menu; the one merge
form lived on the legacy roster. The profile now posts the same roster merge,
lands on the speaker that absorbed this one with a note, and shows a refusal
on the profile the operator came from.
"""

import html
import re
import uuid

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from tests.integration.auto_saved import store_auto_save
from tests.integration.conftest import seed_onboarded
from tests.integration.test_roster_api import seed_roster
from voxint.adjudication.ledger import record_decision
from voxint.api.app import create_app
from voxint.api.csrf import CSRF_ROSTER_MERGE, mint_csrf_token
from voxint.config import Settings
from voxint.db.models import Decision, MediaItem, PipelineRun, RunStatus, Speaker, SpeakerEmbedding
from voxint.speakers.roster import archive_speaker

CREDS = ("reviewer", "s3cret")
_CSRF_KEY = "profile-merge-test-csrf-key"


def token() -> str:
    return mint_csrf_token(_CSRF_KEY, CSRF_ROSTER_MERGE)


@pytest.fixture()
def client(session_factory: sessionmaker[Session]) -> TestClient:
    settings = Settings(voxint_user=CREDS[0], voxint_password=CREDS[1], csrf_secret=_CSRF_KEY)
    test_client = TestClient(create_app(settings=settings, session_factory=session_factory))
    test_client.auth = CREDS
    seed_onboarded(session_factory)
    return test_client


def _form_data(client: TestClient, source: uuid.UUID, target: uuid.UUID) -> dict[str, str]:
    """What the profile's merge form posts for ``target``, as the browser
    would: the hidden source line, and the chosen option's data-expect that
    the onsubmit handler copies in."""
    page = client.get(f"/speakers/{source}").text
    expected_source = page.split('name="expected_source" value="', 1)[1].split('"', 1)[0]
    found = re.search(rf'value="{target}" data-name="[^"]*" data-expect="([^"]*)"', page)
    return {
        "target_id": str(target),
        "csrf_token": token(),
        "expected_source": html.unescape(expected_source),
        "expected_target": html.unescape(found.group(1)) if found else "",
    }


def _merge_form(html: str) -> str:
    start = html.index("data-merge")
    return html[start : html.index("</details>", start)]


def test_the_profile_offers_every_other_active_speaker(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    alice, bob = seed_roster(session_factory)
    with session_factory() as session:
        carol = Speaker(display_name="Carol")
        session.add(carol)
        session.commit()
        archive_speaker(session, carol.id)
        session.commit()
    page = client.get(f"/speakers/{bob}")
    assert page.status_code == 200
    form = _merge_form(page.text)
    assert f'action="/speakers/{bob}/merge?return=profile"' in form
    assert f'value="{alice}" data-name="Alice"' in form
    assert f'value="{bob}"' not in form  # never itself
    assert "Carol" not in form  # archived
    assert "This can&rsquo;t be undone." in form
    assert " open" not in form.split(">", 1)[0]  # closed until asked


def test_an_unnamed_saved_voice_is_marked_in_the_picker(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    alice, _bob = seed_roster(session_factory)
    with session_factory() as session:
        media = MediaItem(source_path=f"incoming/{uuid.uuid4()}.wav")
        session.add(media)
        session.flush()
        run = PipelineRun(media_item_id=media.id, status=RunStatus.COMPLETED.value)
        session.add(run)
        session.flush()
        voice = Speaker(display_name="Voice 4")
        session.add(voice)
        session.flush()
        store_auto_save(
            session,
            record_decision(
                session,
                pipeline_run_id=run.id,
                diarization_label="S0",
                decision=Decision.AUTO_ENROLL,
                operator="system:auto_enroll",
                idempotency_key=f"auto_enroll:{run.id}:S0",
                speaker_id=voice.id,
            ),
        )
        session.commit()
    form = _merge_form(client.get(f"/speakers/{alice}").text)
    group = form.index('<optgroup label="Saved automatically, no name yet">')
    assert form.index(f'value="{voice.id}"') > group > form.index('data-name="Bob"')
    # Merging Alice into it would rename her, so the confirm says so.
    assert (
        'data-warn=" Voice 4 has no name yet, so the merged speaker will be called '
        'Voice 4 instead of Alice."' in form
    )
    # From the unnamed voice's own page there is nothing to warn about.
    own = _merge_form(client.get(f"/speakers/{voice.id}").text)
    assert "data-warn" not in own


def test_merging_lands_on_the_survivor_with_a_note(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    alice, bob = seed_roster(session_factory)
    resp = client.post(
        f"/speakers/{bob}/merge?return=profile",
        data=_form_data(client, bob, alice),
        follow_redirects=False,
    )
    assert resp.status_code == 303
    assert resp.headers["location"] == f"/speakers/{alice}?merged_from={bob}"
    page = client.get(resp.headers["location"])
    assert (
        "Merged Bob into Alice. Their recordings and voice samples belong to Alice now."
        in page.text
    )
    with session_factory() as session:
        source = session.get(Speaker, bob)
        assert source is not None and source.merged_into_id == alice
        owners = set(session.execute(select(SpeakerEmbedding.speaker_id).distinct()).scalars())
        assert owners == {alice}
    # The tombstone's own profile follows the merge.
    old = client.get(f"/speakers/{bob}", follow_redirects=False)
    assert old.status_code == 303 and old.headers["location"] == f"/speakers/{alice}"


def test_the_note_needs_a_real_merge_into_this_speaker(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    alice, bob = seed_roster(session_factory)
    for raw in (str(bob), str(uuid.uuid4()), "not-a-uuid"):
        page = client.get(f"/speakers/{alice}?merged_from={raw}")
        assert page.status_code == 200
        assert "data-merge-notice" not in page.text


def test_a_refused_merge_shows_on_the_profile(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    alice, bob = seed_roster(session_factory)
    data = _form_data(client, bob, alice)
    with session_factory() as session:
        archive_speaker(session, alice)  # the form went stale
        session.commit()
    resp = client.post(f"/speakers/{bob}/merge?return=profile", data=data)
    assert resp.status_code == 409
    assert "data-merge-error" in resp.text
    assert "The speaker you chose is no longer on your list." in resp.text
    with session_factory() as session:
        source = session.get(Speaker, bob)
        assert source is not None and source.merged_into_id is None


def test_a_preset_applies_only_from_an_unnamed_voice(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    """``?merge_into=`` is what the "sound alike" link sends from an unnamed
    voice. On a named person's page (an old link after a rename, say) it
    presets nothing, so the form never suggests a direction between two
    named people."""
    alice, bob = seed_roster(session_factory)
    form = _merge_form(client.get(f"/speakers/{bob}?merge_into={alice}").text)
    assert " open" not in form.split(">", 1)[0]
    assert " selected" in form.split("Choose a speaker", 1)[0]


def test_merging_into_itself_is_refused_on_the_profile(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    _alice, bob = seed_roster(session_factory)
    resp = client.post(
        f"/speakers/{bob}/merge?return=profile",
        data={**_form_data(client, bob, bob), "target_id": str(bob)},
    )
    assert resp.status_code == 409
    assert "A speaker can&#39;t be merged into itself." in resp.text


def test_a_name_with_quotes_reaches_the_confirm_intact(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    _alice, bob = seed_roster(session_factory)
    with session_factory() as session:
        row = session.get(Speaker, bob)
        assert row is not None
        row.display_name = "O'Brien \"Bo\""
        session.commit()
    form = _merge_form(client.get(f"/speakers/{bob}").text)
    handler = form.split("onsubmit='", 1)[1].split("'>", 1)[0]
    # tojson escapes both quote kinds, so the single-quoted attribute holds.
    assert "'" not in handler and "&#39;" not in handler
    assert 'confirm("Merge O\\u0027Brien \\"Bo\\" into " + o.dataset.name' in handler


def test_a_rename_after_the_form_loaded_refuses_the_merge(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    """The confirm quoted the names as they were, so a rename meanwhile (in
    another tab, say) sends the operator back to the form."""
    alice, bob = seed_roster(session_factory)
    data = _form_data(client, bob, alice)
    with session_factory() as session:
        row = session.get(Speaker, alice)
        assert row is not None
        row.display_name = "Alicia"
        session.commit()
    resp = client.post(f"/speakers/{bob}/merge?return=profile", data=data)
    assert resp.status_code == 409
    assert "A name changed since this page loaded." in resp.text
    assert 'data-name="Alicia"' in _merge_form(resp.text)  # the fresh form
    with session_factory() as session:
        source = session.get(Speaker, bob)
        assert source is not None and source.merged_into_id is None


def test_a_source_merged_elsewhere_shows_on_the_survivor(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    alice, bob = seed_roster(session_factory)
    with session_factory() as session:
        carol = Speaker(display_name="Carol")
        session.add(carol)
        session.commit()
        carol_id = carol.id
    stale = _form_data(client, bob, carol_id)
    client.post(f"/speakers/{bob}/merge?return=profile", data=_form_data(client, bob, alice))
    resp = client.post(f"/speakers/{bob}/merge?return=profile", data=stale)
    assert resp.status_code == 409
    assert "Bob was already merged into Alice, so nothing was changed." in resp.text
    assert "<h1 class=\"spk-profile-name\">Alice</h1>" in resp.text


def test_a_shown_target_deleted_meanwhile_gets_its_own_message(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    """The fingerprint changes when a shown target goes, but the operator is
    told which thing changed: the speaker they chose."""
    _alice, bob = seed_roster(session_factory)
    with session_factory() as session:
        carol = Speaker(display_name="Carol")
        session.add(carol)
        session.commit()
        carol_id = carol.id
    data = _form_data(client, bob, carol_id)
    with session_factory() as session:
        row = session.get(Speaker, carol_id)
        session.delete(row)
        session.commit()
    resp = client.post(f"/speakers/{bob}/merge?return=profile", data=data)
    assert resp.status_code == 409
    assert "The speaker you chose is no longer on your list." in resp.text


def test_a_merge_waiting_on_the_lock_sees_the_merge_that_won(
    session_factory: sessionmaker[Session],
) -> None:
    """A route that loaded the source before the merge's row lock (the
    profile's own checks) must not merge it again on stale state."""
    from voxint.speakers.roster import RosterConflictError, merge_speakers

    alice, bob = seed_roster(session_factory)
    with session_factory() as session:
        carol = Speaker(display_name="Carol")
        session.add(carol)
        session.commit()
        carol_id = carol.id
    with session_factory() as late:
        cached = late.get(Speaker, bob)  # loaded before the lock
        assert cached is not None and cached.merged_into_id is None
        late.commit()  # end the snapshot, keep the cached object
        with session_factory() as first:
            merge_speakers(first, bob, alice)
            first.commit()
        with pytest.raises(RosterConflictError):
            merge_speakers(late, bob, carol_id)
        late.rollback()
    with session_factory() as session:
        row = session.get(Speaker, bob)
        assert row is not None and row.merged_into_id == alice


def test_a_target_deleted_meanwhile_shows_on_the_profile(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    _alice, bob = seed_roster(session_factory)
    resp = client.post(
        f"/speakers/{bob}/merge?return=profile",
        data={**_form_data(client, bob, bob), "target_id": str(uuid.uuid4())},
    )
    assert resp.status_code == 409
    assert "no longer on your list" in resp.text


def test_merge_without_its_token_is_refused(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    alice, bob = seed_roster(session_factory)
    resp = client.post(f"/speakers/{bob}/merge?return=profile", data={"target_id": str(alice)})
    assert resp.status_code == 403


@pytest.mark.parametrize("swap", [False, True])
def test_sound_alike_pairs_link_to_a_merge_that_keeps_the_name(
    client: TestClient,
    session_factory: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
    swap: bool,
) -> None:
    """The Speakers page's "sound alike" pairs each link to the merge form,
    and an unnamed saved voice is the one merged away, whichever side of the
    pair it is on (and even while it is hidden as unused)."""
    import dataclasses

    from voxint.api import speakers_query

    found = speakers_query.find_possible_duplicates

    def ordered(session: Session, threshold: float) -> list[speakers_query.DuplicatePair]:
        pairs = found(session, threshold)
        if not swap:
            return pairs
        return [
            dataclasses.replace(p, speaker_a_id=p.speaker_b_id, speaker_b_id=p.speaker_a_id)
            for p in pairs
        ]

    monkeypatch.setattr(speakers_query, "find_possible_duplicates", ordered)
    from tests.integration.test_speaker_enrollment import (
        add_turn,
        make_completed_run,
        unit,
    )
    from tests.integration.test_speaker_roster import enroll
    from voxint.db.models import AdjudicationDecision

    with session_factory() as session:
        run_id = make_completed_run(session)
        for index, label in enumerate(["S0", "S0", "S1", "S1"]):
            add_turn(session, run_id, index, label, vector=unit(0))
        session.commit()
        alice = enroll(session, run_id, "S0", "Alice")
        # Enrolled under another name, then given the "Voice 2" auto-enrollment
        # would: a person can't choose that name (#935).
        voice = enroll(session, run_id, "S1", "Unnamed S1")
        session.get_one(Speaker, voice).display_name = "Voice 2"
        session.commit()
        # Make "Voice 2" what auto-enrollment leaves: its own auto-enroll row,
        # created with it.
        ruling = record_decision(
            session,
            pipeline_run_id=run_id,
            diarization_label="S1",
            decision=Decision.AUTO_ENROLL,
            operator="system:auto_enroll",
            idempotency_key=f"auto_enroll:{run_id}:S1",
            speaker_id=voice,
        )
        session.flush()
        made = session.scalars(
            select(AdjudicationDecision.created_at).where(
                AdjudicationDecision.idempotency_key == f"auto_enroll:{run_id}:S1"
            )
        ).one()
        row = session.get(Speaker, voice)
        assert row is not None
        row.created_at = made
        store_auto_save(session, ruling)
        session.commit()
    page = client.get("/speakers")
    assert page.status_code == 200
    assert f'href="/speakers/{voice}?merge_into={alice}#merge" data-merge-pair' in page.text
    form = _merge_form(client.get(f"/speakers/{voice}?merge_into={alice}").text)
    assert form.split(">", 1)[0].endswith(" open")
    assert re.search(rf'value="{alice}" data-name="Alice" data-expect="[^"]*" selected', form)


def test_two_named_sound_alikes_get_no_preset_merge(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    """Which of two named people to keep is the operator's call: the pair
    links to both profiles and presets no merge."""
    from tests.integration.test_speaker_enrollment import add_turn, make_completed_run, unit
    from tests.integration.test_speaker_roster import enroll

    with session_factory() as session:
        run_id = make_completed_run(session)
        for index, label in enumerate(["S0", "S0", "S1", "S1"]):
            add_turn(session, run_id, index, label, vector=unit(0))
        session.commit()
        enroll(session, run_id, "S0", "Maria")
        enroll(session, run_id, "S1", "Maria Chen")
        session.commit()
    page = client.get("/speakers").text
    assert "1 pair of voices sound alike" in page
    assert "data-merge-pair" not in page


def test_a_profile_merge_with_the_pages_switched_off_is_refused(
    session_factory: sessionmaker[Session],
) -> None:
    """A profile form posted after the console's speakers pages were turned
    off was checked against names this path doesn't check: refuse it. The
    legacy roster's own merge (no ``return=profile``) is unchanged."""
    settings = Settings(
        voxint_user=CREDS[0],
        voxint_password=CREDS[1],
        csrf_secret=_CSRF_KEY,
        console_speakers_enabled=False,
    )
    legacy = TestClient(create_app(settings=settings, session_factory=session_factory))
    legacy.auth = CREDS
    seed_onboarded(session_factory)
    alice, bob = seed_roster(session_factory)
    resp = legacy.post(
        f"/speakers/{bob}/merge?return=profile",
        data={"target_id": str(alice), "csrf_token": token()},
    )
    assert resp.status_code == 409
    with session_factory() as session:
        source = session.get(Speaker, bob)
        assert source is not None and source.merged_into_id is None
    ok = legacy.post(
        f"/speakers/{bob}/merge",
        data={"target_id": str(alice), "csrf_token": token()},
        follow_redirects=False,
    )
    assert ok.status_code == 303
