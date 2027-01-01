"""Slice 2 of the placeholder-voice lifecycle (#935 findings 3, 5, 9 and 10):
naming a saved voice is naming, the "Voice N" shape is kept for voices Voxint
saves by itself, and a naming's undo survives a reload.

- Every human entry point refuses a ``Voice N`` name.
- Plan and undo JSON say ``action: "name"`` for a first naming.
- :func:`undo_eligibility` is the one rule the card and the server share;
  :func:`live_name_undos` lists, per label, the undo the card can offer.
- The label shapes carry ``nameUndo``; a reload still offers the undo.
- "Clear my ruling" on a first naming points at the undo, and after the
  window at the Speakers page.
"""

from __future__ import annotations

import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select, text
from sqlalchemy.orm import Session, sessionmaker

from tests.integration.conftest import seed_onboarded
from tests.integration.test_review_api import _CSRF_KEY, claim_token
from tests.integration.test_shared_naming import (
    CREDS,
    WINDOWS,
    _form,
    _seed_completed_run,
    backdate,
    confirmed,
    placeholder_in,
    undo,
)
from tests.integration.test_speakers_name_cli import rule
from voxint.adjudication.ledger import record_decision
from voxint.adjudication.naming import (
    RESERVED_NAME_TEXT,
    NamingError,
    live_name_undos,
    name_event,
    plan_naming,
    plan_rename,
    rename_speaker_recorded,
    undo_eligibility,
)
from voxint.adjudication.undo import UndoDriftError, UndoError, UndoExpiredError
from voxint.api.app import create_app
from voxint.api.csrf import CSRF_ROSTER_CREATE, CSRF_ROSTER_RENAME, mint_csrf_token
from voxint.cli import main
from voxint.config import Settings
from voxint.db.models import Decision, PipelineRun, Speaker, SpeakerNameEvent
from voxint.speakers.roster import RosterError, create_speaker, merge_speakers

JSON = {"accept": "application/json"}


@pytest.fixture()
def client(session_factory: sessionmaker[Session], tmp_path: Path) -> Iterator[TestClient]:
    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        voxint_user=CREDS[0],
        voxint_password=CREDS[1],
        media_root=tmp_path,
        review_claim_ttl_seconds=600,
        csrf_secret=_CSRF_KEY,
    )
    test_client = TestClient(create_app(settings=settings, session_factory=session_factory))
    test_client.auth = CREDS
    seed_onboarded(session_factory)
    yield test_client


def _rename(s: Session, speaker_id: uuid.UUID, new: str, run_id: uuid.UUID | None) -> Any:
    expected = plan_rename(s, speaker_id, new, run_id=run_id).fingerprint
    return rename_speaker_recorded(
        s, speaker_id, new, run_id=run_id, operator="ben", user_id=None,
        idempotency_key=uuid.uuid4().hex, expected=expected, windows=WINDOWS,
    )


# ---- the reserved shape --------------------------------------------------------


def test_every_human_naming_path_refuses_the_reserved_shape(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as s:
        run, placeholder, _ = placeholder_in(s, linked_runs=0)
        sam = Speaker(display_name="Sam")
        s.add(sam)
        s.commit()
        # Naming a saved voice, and making a new person from an unnamed one.
        for label in ("SPEAKER_00", "SPEAKER_01"):
            with pytest.raises(NamingError, match=RESERVED_NAME_TEXT):
                plan_naming(s, run, label, "Voice 1", existing="refuse")
        # Renaming a person, from a recording or the Speakers page.
        for where in (run, None):
            with pytest.raises(NamingError, match=RESERVED_NAME_TEXT):
                plan_rename(s, sam.id, "Voice 2", run_id=where)
        # Adding a person on the Speakers page.
        with pytest.raises(RosterError, match=RESERVED_NAME_TEXT):
            create_speaker(s, "Voice 9")
        s.rollback()
        assert s.get_one(Speaker, placeholder).display_name == "Voice 7"


def test_the_console_and_cli_refuse_it_too(
    client: TestClient,
    session_factory: sessionmaker[Session],
    capsys: pytest.CaptureFixture[str],
) -> None:
    with session_factory() as s:
        run, _placeholder, _ = placeholder_in(s, linked_runs=0)
        sam = Speaker(display_name="Sam")
        s.add(sam)
        s.flush()
        rule(s, run, sam, label="SPEAKER_01")
        s.commit()
    token = claim_token(client, run)
    named = client.post(
        f"/review/{run}/labels/SPEAKER_00/name",
        data=_form(token, display_name="Voice 3"), headers=JSON,
    )
    assert named.status_code == 400 and named.json()["detail"] == RESERVED_NAME_TEXT
    enrolled = client.post(
        f"/review/{run}/labels/SPEAKER_01/enroll",
        data=_form(token, display_name="Voice 3"), headers=JSON,
    )
    assert enrolled.status_code == 400 and enrolled.json()["detail"] == RESERVED_NAME_TEXT
    renamed = client.post(
        f"/review/{run}/speakers/{sam.id}/rename",
        data=_form(token, display_name="Voice 3"), headers=JSON,
    )
    assert renamed.status_code == 400 and renamed.json()["detail"] == RESERVED_NAME_TEXT
    page = client.post(
        f"/speakers/{sam.id}/rename",
        data={
            "display_name": "Voice 3",
            "csrf_token": mint_csrf_token(_CSRF_KEY, CSRF_ROSTER_RENAME),
        },
        follow_redirects=False,
    )
    assert RESERVED_NAME_TEXT.replace('"', "&#34;") in page.text or (
        RESERVED_NAME_TEXT in page.text
    )
    created = client.post(
        "/speakers",
        data={
            "display_name": "Voice 3",
            "csrf_token": mint_csrf_token(_CSRF_KEY, CSRF_ROSTER_CREATE),
        },
        follow_redirects=False,
    )
    assert RESERVED_NAME_TEXT.replace('"', "&#34;") in created.text or (
        RESERVED_NAME_TEXT.replace('"', "&quot;") in created.text
    )
    with session_factory() as s:
        assert s.query(Speaker).filter(Speaker.display_name == "Voice 3").count() == 0
    client.post(f"/review/{run}/release", data={"token": token})
    assert main(["speakers", "name", str(run), "SPEAKER_00", "Voice 3", "--everywhere"]) == 2
    assert RESERVED_NAME_TEXT in capsys.readouterr().out


def test_a_hand_made_voice_40_keeps_its_name(session_factory: sessionmaker[Session]) -> None:
    """Existing speakers with the shape are left alone, and can still be
    renamed to something else or picked by id."""
    with session_factory() as s:
        run = _seed_completed_run(s)
        old = Speaker(display_name="Voice 40")
        s.add(old)
        s.flush()
        rule(s, run, old)
        s.commit()
        outcome = _rename(s, old.id, "Dana", run)
        s.commit()
        assert outcome.speaker_name == "Dana"
        # Its undo restores the old name: the refusal is for new names only.
        undo(s, outcome.event_id, run_id=run)
        s.commit()
        assert s.get_one(Speaker, old.id).display_name == "Voice 40"


# ---- "name", not "rename" -------------------------------------------------------


def test_a_first_naming_reads_as_naming_in_plan_and_undo_json(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    with session_factory() as s:
        run, _placeholder, _ = placeholder_in(s, linked_runs=0)
    token = claim_token(client, run)
    plan = client.get(
        f"/review/{run}/labels/SPEAKER_00/name-plan",
        params={"rematch_seen": 0, "token": token, "display_name": "Priya"},
    ).json()
    assert plan["action"] == "name" and plan["placeholder"] is True
    applied = client.post(
        f"/review/{run}/labels/SPEAKER_00/name",
        data=_form(token, display_name="Priya", expected=plan["fingerprint"]),
        headers=JSON,
    ).json()
    assert applied["undo"]["action"] == "name" and applied["undo"]["placeholder"] is True
    # A person's rename stays a rename.
    speaker_id = applied["undo"]["speakerId"]
    person = client.get(
        f"/review/{run}/speakers/{speaker_id}/rename-plan",
        params={"rematch_seen": 0, "token": token, "display_name": "Priyanka"},
    ).json()
    assert person["action"] == "rename" and person["placeholder"] is False


# ---- one undo rule ---------------------------------------------------------------


def _reason(s: Session, event_id: uuid.UUID, run_id: uuid.UUID | None) -> str | None:
    refusal = undo_eligibility(s, name_event(s, event_id), run_id)
    return None if refusal is None else str(refusal)


def test_undo_eligibility_gives_each_reason(session_factory: sessionmaker[Session]) -> None:
    with session_factory() as s:
        # Eligible.
        run, placeholder, others = placeholder_in(s)
        named = confirmed(s, run, "Priya")
        s.commit()
        assert _reason(s, named.event_id, run) is None
        # From another recording.
        assert "another recording" in (_reason(s, named.event_id, others[0]) or "")
        # Renamed again since.
        later = _rename(s, placeholder, "Priyanka", None)
        s.commit()
        assert "renamed again" in (_reason(s, named.event_id, run) or "")
        # Its own undo still is: the later rename is the newest.
        assert _reason(s, later.event_id, None) is None

        # Expired.
        run2, _p2, _ = placeholder_in(s, name="Voice 8", linked_runs=0)
        expired = confirmed(s, run2, "Quinn")
        s.commit()
        backdate(s, expired.event_id, 10)
        s.commit()
        assert "time to undo has passed" in (_reason(s, expired.event_id, run2) or "")

        # Voided: undone already.
        run3, _p3, _ = placeholder_in(s, name="Voice 9", linked_runs=0)
        done = confirmed(s, run3, "Rae")
        s.commit()
        undo(s, done.event_id, run_id=run3)
        s.commit()
        assert "already undone" in (_reason(s, done.event_id, run3) or "")

        # The ruling it came with was changed in that recording since.
        run4, _, _ = placeholder_in(s, name="Voice 10", linked_runs=0)
        moved = confirmed(s, run4, "Sol")
        s.commit()
        record_decision(
            s, pipeline_run_id=run4, diarization_label="SPEAKER_00",
            decision=Decision.EXCLUDE, operator="ben", idempotency_key=uuid.uuid4().hex,
        )
        s.commit()
        assert "changed again in this recording" in (_reason(s, moved.event_id, run4) or "")

        # The speaker was merged away since.
        run5, p5, _ = placeholder_in(s, name="Voice 11", linked_runs=0)
        merged = confirmed(s, run5, "Tam")
        s.commit()
        uma = Speaker(display_name="Uma")
        s.add(uma)
        s.flush()
        merge_speakers(s, p5, uma.id)
        s.commit()
        assert "merged or archived" in (_reason(s, merged.event_id, run5) or "")

        # Its recording was deleted.
        run6, _p6, _ = placeholder_in(s, name="Voice 12", linked_runs=0)
        gone = confirmed(s, run6, "Val")
        s.commit()
        s.execute(text("ALTER TABLE adjudication_decisions DISABLE TRIGGER USER"))
        s.execute(text("DELETE FROM adjudication_decisions WHERE pipeline_run_id = :r"),
                  {"r": run6})
        s.execute(text("ALTER TABLE adjudication_decisions ENABLE TRIGGER USER"))
        for table in ("diarization_turns", "transcript_segments", "speaker_embeddings"):
            column = "source_pipeline_run_id" if table == "speaker_embeddings" else (
                "pipeline_run_id"
            )
            s.execute(text(f"DELETE FROM {table} WHERE {column} = :r"), {"r": run6})
        s.execute(text("DELETE FROM pipeline_runs WHERE id = :r"), {"r": run6})
        s.commit()
        assert "has been deleted" in (_reason(s, gone.event_id, None) or "")


def test_undo_naming_refuses_by_the_same_rule(session_factory: sessionmaker[Session]) -> None:
    with session_factory() as s:
        run, placeholder, _ = placeholder_in(s, linked_runs=0)
        named = confirmed(s, run, "Priya")
        s.commit()
        _rename(s, placeholder, "Priyanka", None)
        s.commit()
        reason = _reason(s, named.event_id, run)
        with pytest.raises(UndoDriftError) as refused:
            undo(s, named.event_id, run_id=run)
        assert str(refused.value) == reason
        s.rollback()
        run2, _p2, _ = placeholder_in(s, name="Voice 8", linked_runs=0)
        expired = confirmed(s, run2, "Quinn")
        s.commit()
        backdate(s, expired.event_id, 10)
        s.commit()
        with pytest.raises(UndoExpiredError) as late:
            undo(s, expired.event_id, run_id=run2)
        assert str(late.value) == _reason(s, expired.event_id, run2)
        s.rollback()
        with pytest.raises(UndoError, match="another recording"):
            undo(s, expired.event_id, run_id=run)


# ---- the card's undo, after a reload ------------------------------------------


def test_live_undos_list_the_newest_eligible_naming_per_label(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as s:
        run, placeholder, _ = placeholder_in(s, linked_runs=0)
        assert live_name_undos(s, run) == {}
        named = confirmed(s, run, "Priya")
        s.commit()
        live = live_name_undos(s, run)
        assert set(live) == {"SPEAKER_00"}
        view = live["SPEAKER_00"]
        assert view.event_id == named.event_id and view.placeholder is True
        assert view.old_name == "Voice 7" and view.shown_name == "Voice 1"
        assert view.expires_at == named.undo_expires_at
        # Renamed again from this recording (the popover): the card offers
        # that rename's undo, which restores the first name.
        again = _rename(s, placeholder, "Priyanka", run)
        s.commit()
        view = live_name_undos(s, run)["SPEAKER_00"]
        assert view.event_id == again.event_id and view.placeholder is False
        assert view.old_name == "Priya"
        # Renamed on the Speakers page: nothing to undo here any more.
        _rename(s, placeholder, "Pia", None)
        s.commit()
        assert live_name_undos(s, run) == {}


def test_a_reload_still_offers_the_undo_and_it_works(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    with session_factory() as s:
        run, placeholder, _ = placeholder_in(s, linked_runs=0)
        named = confirmed(s, run, "Priya")
        s.commit()
    labels = client.get(f"/review/{run}/labels").json()["labels"]
    card = next(x for x in labels if x["label"] == "SPEAKER_00")
    assert card["nameUndo"] == {
        "eventId": str(named.event_id),
        "expiresAt": named.undo_expires_at.isoformat(),
        "oldName": "Voice 7",
        "shownName": "Voice 1",
        "placeholder": True,
    }
    assert next(x for x in labels if x["label"] == "SPEAKER_01")["nameUndo"] is None
    token = claim_token(client, run)
    undone = client.post(
        f"/review/{run}/undo/name",
        data=_form(token, event_id=str(named.event_id)), headers=JSON,
    )
    assert undone.status_code == 200
    card = next(x for x in undone.json()["labels"] if x["label"] == "SPEAKER_00")
    assert card["nameUndo"] is None and card["resolution"] == "auto_enroll"
    with session_factory() as s:
        restored = s.get_one(Speaker, placeholder)
        assert (restored.display_name, restored.is_placeholder) == ("Voice 7", True)


def test_an_undo_that_expired_while_the_card_was_open_is_refused_with_the_reason(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    with session_factory() as s:
        run, _placeholder, _ = placeholder_in(s, linked_runs=0)
        named = confirmed(s, run, "Priya")
        s.commit()
        backdate(s, named.event_id, 10)
        s.commit()
    token = claim_token(client, run)
    refused = client.post(
        f"/review/{run}/undo/name",
        data=_form(token, event_id=str(named.event_id)), headers=JSON,
    )
    assert refused.status_code == 409
    assert "time to undo has passed" in refused.json()["detail"]
    labels = client.get(f"/review/{run}/labels").json()["labels"]
    assert next(x for x in labels if x["label"] == "SPEAKER_00")["nameUndo"] is None


def test_the_editor_page_carries_the_undo_too(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    with session_factory() as s:
        run, _placeholder, _ = placeholder_in(s, linked_runs=0)
        named = confirmed(s, run, "Priya")
        s.commit()
        from voxint.db.models import PipelineRun

        media = s.get_one(PipelineRun, run).media_item_id
    page = client.get(f"/media/{media}/editor")
    assert page.status_code == 200
    assert str(named.event_id) in page.text and "nameUndo" in page.text


# ---- Clear my ruling and the Speakers page ---------------------------------------


def test_clear_my_ruling_on_a_first_naming_points_at_the_undo_then_the_speakers_page(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    with session_factory() as s:
        run, _placeholder, _ = placeholder_in(s, linked_runs=0)
        named = confirmed(s, run, "Priya")
        s.commit()

    def clear() -> dict[str, Any]:
        labels = client.get(f"/review/{run}/labels").json()["labels"]
        card = next(x for x in labels if x["label"] == "SPEAKER_00")
        return dict(card["clearRuling"])

    assert "Undo naming" in clear()["blocked"]
    with session_factory() as s:
        backdate(s, named.event_id, 10)
        s.commit()
    blocked = clear()["blocked"]
    assert "Undo naming" not in blocked and "Speakers page" in blocked


def test_the_speakers_page_links_a_recording_naming_to_its_undo(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    """An ordinary visit to the profile finds the naming made in a recording
    and links to that recording's editor, pinned to the run (review M)."""
    with session_factory() as s:
        run, placeholder, _ = placeholder_in(s, linked_runs=0)
        named = confirmed(s, run, "Priya")
        s.commit()
        media = s.get_one(PipelineRun, run).media_item_id
    page = client.get(f"/speakers/{placeholder}")
    assert page.status_code == 200
    assert "Named Voice 7: Priya" in page.text
    assert "Undo it in" in page.text
    assert f'href="/media/{media}/editor?run={run}"' in page.text
    # The recording went to the trash: no link to a page without a transcript.
    with session_factory() as s:
        s.execute(text("UPDATE media_items SET trashed_at = now() WHERE id = :m"), {"m": media})
        s.commit()
    assert "Undo it in" not in client.get(f"/speakers/{placeholder}").text
    with session_factory() as s:
        s.execute(text("UPDATE media_items SET trashed_at = NULL WHERE id = :m"), {"m": media})
        backdate(s, named.event_id, 10)
        s.commit()
    page = client.get(f"/speakers/{placeholder}")
    assert "Undo it in" not in page.text and "Named Voice 7" not in page.text


def test_the_speakers_page_offers_undo_only_when_it_would_work(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    """A rename's notice revisited after a later rename offers no Undo: the
    server would refuse it (review M, shared eligibility)."""
    with session_factory() as s:
        sam = Speaker(display_name="Sam")
        s.add(sam)
        s.commit()
        first = _rename(s, sam.id, "Sam Lee", None).event_id
        s.commit()
    page = client.get(f"/speakers/{sam.id}?renamed={first}")
    assert f"/speakers/name-events/{first}/undo" in page.text
    with session_factory() as s:
        _rename(s, sam.id, "Samuel Lee", None)
        s.commit()
    page = client.get(f"/speakers/{sam.id}?renamed={first}")
    assert 'data-name-notice="renamed"' in page.text
    assert f"/speakers/name-events/{first}/undo" not in page.text


def test_the_speakers_page_names_an_unused_saved_voice_without_asking(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    """No recording uses the voice, so there is nothing to check: the name is
    applied under the plan's fingerprint and the Undo is on the profile."""
    with session_factory() as s:
        voice = Speaker(display_name="Voice 30", is_placeholder=True)
        s.add(voice)
        s.commit()
    csrf = mint_csrf_token(_CSRF_KEY, CSRF_ROSTER_RENAME)
    form = client.get(f"/speakers/{voice.id}").text
    assert 'name="shown_name" value="Voice 30"' in form
    assert 'name="shown_placeholder" value="1"' in form
    sent = client.post(
        f"/speakers/{voice.id}/rename?return=profile",
        data={
            "display_name": "Priya", "csrf_token": csrf, "nonce": uuid.uuid4().hex,
            "shown_name": "Voice 30", "shown_placeholder": "1",
        },
        follow_redirects=False,
    )
    assert sent.status_code == 303
    assert sent.headers["location"].startswith(f"/speakers/{voice.id}?renamed=")
    with session_factory() as s:
        assert s.get_one(Speaker, voice.id).display_name == "Priya"
    profile = client.get(sent.headers["location"])
    assert "Named Voice 30: Priya" in profile.text and ">Undo<" in profile.text


def test_two_tabs_naming_an_unused_saved_voice_never_overwrite_each_other(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    """Both tabs showed "Voice 31". The first names it; the second, sent from
    the same page, would now rename Priya, so it is refused (delta review)."""
    with session_factory() as s:
        voice = Speaker(display_name="Voice 31", is_placeholder=True)
        s.add(voice)
        s.commit()
    csrf = mint_csrf_token(_CSRF_KEY, CSRF_ROSTER_RENAME)
    shown = {"shown_name": "Voice 31", "shown_placeholder": "1", "csrf_token": csrf}
    first = client.post(
        f"/speakers/{voice.id}/rename?return=profile",
        data={**shown, "display_name": "Priya", "nonce": uuid.uuid4().hex},
        follow_redirects=False,
    )
    assert first.status_code == 303
    second = client.post(
        f"/speakers/{voice.id}/rename?return=profile",
        data={**shown, "display_name": "Quinn", "nonce": uuid.uuid4().hex},
    )
    assert "This voice was named in another tab meanwhile. Nothing was changed." in second.text
    with session_factory() as s:
        assert s.get_one(Speaker, voice.id).display_name == "Priya"
        events = s.scalars(
            select(SpeakerNameEvent).where(SpeakerNameEvent.speaker_id == voice.id)
        ).all()
        assert [(e.old_name, e.new_name) for e in events] == [("Voice 31", "Priya")]


def test_a_recording_naming_notice_shows_its_deadline_with_the_link(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    with session_factory() as s:
        run, placeholder, _ = placeholder_in(s, linked_runs=0)
        named = confirmed(s, run, "Priya")
        s.commit()
    page = client.get(f"/speakers/{placeholder}").text
    assert named.undo_expires_at is not None
    deadline = named.undo_expires_at.strftime("%H:%M UTC")
    link = page.index("Undo it in")
    assert f"You can undo this until {deadline}." in page[link : link + 400]


def test_the_speakers_page_confirm_says_name_for_a_saved_voice(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    with session_factory() as s:
        _run, placeholder, _ = placeholder_in(s)
    page = client.get(f"/speakers/{placeholder}/rename?display_name=Priya")
    assert page.status_code == 200
    assert "Name Voice 7 Priya?" in page.text and "Name it Priya everywhere" in page.text
    assert "Rename" not in page.text.split("<h1>", 1)[1].split("</form>", 1)[0]


@pytest.mark.parametrize(
    "drift,message",
    [
        ("used", "this name has been used since"),
        ("matched", "has been matched in another recording since"),
        ("taken", "another voice is now called Voice 7"),
    ],
)
def test_undo_eligibility_refuses_drift_like_the_undo(
    session_factory: sessionmaker[Session], drift: str, message: str
) -> None:
    with session_factory() as s:
        run, placeholder, others = placeholder_in(s)
        named = confirmed(s, run, "Priya")
        s.commit()
        assert _reason(s, named.event_id, run) is None
        if drift == "used":
            rule(s, others[0], s.get_one(Speaker, placeholder), label="SPEAKER_01")
        elif drift == "matched":
            later = _seed_completed_run(s)
            rule(s, later, s.get_one(Speaker, placeholder), Decision.AUTO_ENROLL,
                 evidence="linked")
        else:
            s.add(Speaker(display_name="Voice 7"))
        s.commit()
        assert message in (_reason(s, named.event_id, run) or "")
        assert live_name_undos(s, run) == {}


def test_undo_eligibility_refuses_the_rename_of_a_standing_merge(
    session_factory: sessionmaker[Session],
) -> None:
    from tests.integration.test_merge_placeholder import merge, seed

    with session_factory() as s:
        run, _voice, _ = seed(s)
        merge(s, run)
        s.commit()
        event = s.scalars(
            select(SpeakerNameEvent).where(SpeakerNameEvent.pipeline_run_id == run)
        ).one()
        assert "Undo the merge instead" in (_reason(s, event.id, run) or "")
        assert live_name_undos(s, run) == {}


def test_a_popover_rename_offers_its_undo_on_every_label_of_the_person(
    session_factory: sessionmaker[Session],
) -> None:
    """A rename made from this recording's popover has no label: each label
    showing the person gets the undo."""
    with session_factory() as s:
        run = _seed_completed_run(s)
        sam = Speaker(display_name="Sam")
        s.add(sam)
        s.flush()
        rule(s, run, sam, label="SPEAKER_00")
        rule(s, run, sam, label="SPEAKER_01")
        s.commit()
        renamed = _rename(s, sam.id, "Sam Lee", run)
        s.commit()
        live = live_name_undos(s, run)
        assert set(live) == {"SPEAKER_00", "SPEAKER_01"}
        assert {view.event_id for view in live.values()} == {renamed.event_id}
        assert all(view.placeholder is False for view in live.values())


def test_an_ineligible_newest_naming_hides_an_older_one(
    session_factory: sessionmaker[Session],
) -> None:
    """The newest naming decides a label: an older one behind it is never
    offered, even when the newest can't be undone, because undoing the older
    one would skip the newer name."""
    with session_factory() as s:
        run, placeholder, others = placeholder_in(s)
        named = confirmed(s, run, "Priya")
        s.commit()
        newer = _rename(s, placeholder, "Priyanka", run)
        s.commit()
        assert live_name_undos(s, run)["SPEAKER_00"].event_id == newer.event_id
        # The newer name is used elsewhere since: it can't be undone, and the
        # first naming isn't offered in its place.
        rule(s, others[0], s.get_one(Speaker, placeholder), label="SPEAKER_01")
        s.commit()
        assert _reason(s, newer.event_id, run) is not None
        assert live_name_undos(s, run) == {}
        assert named.event_id is not None


def test_a_speakers_page_naming_of_a_placeholder_says_named(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    with session_factory() as s:
        _run, placeholder, _ = placeholder_in(s, linked_runs=0)
        event = _rename(s, placeholder, "Priya", None).event_id
        s.commit()
    page = client.get(f"/speakers/{placeholder}?renamed={event}")
    assert "Named Voice 7: Priya" in page.text and "Renamed Voice 7" not in page.text
