"""Voice samples on a speaker's page, with Remove (slice 10).

Only the legacy roster listed a person's stored samples and could remove one.
The default speaker page now lists them, says which count toward matching now
(and why one does not), and removes one through the roster's own delete,
landing back on the page with a note.
"""

import html
import uuid
from datetime import UTC, datetime

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select
from sqlalchemy.orm import Session, sessionmaker

from tests.integration.conftest import seed_onboarded
from tests.integration.test_roster_api import seed_roster
from tests.integration.test_speaker_enrollment import make_completed_run
from voxint.adjudication.ledger import record_decision
from voxint.api.app import create_app
from voxint.api.csrf import CSRF_ROSTER_EMBEDDING_DELETE, mint_csrf_token
from voxint.config import Settings
from voxint.db.models import (
    Decision,
    MediaItem,
    PipelineRun,
    Speaker,
    SpeakerAssignment,
    SpeakerEmbedding,
    SpeakerRosterEvent,
)
from voxint.speakers.roster import archive_speaker, merge_speakers

CREDS = ("reviewer", "s3cret")
_CSRF_KEY = "profile-samples-test-csrf-key"


def token() -> str:
    return mint_csrf_token(_CSRF_KEY, CSRF_ROSTER_EMBEDDING_DELETE)


@pytest.fixture()
def client(session_factory: sessionmaker[Session]) -> TestClient:
    settings = Settings(voxint_user=CREDS[0], voxint_password=CREDS[1], csrf_secret=_CSRF_KEY)
    test_client = TestClient(create_app(settings=settings, session_factory=session_factory))
    test_client.auth = CREDS
    seed_onboarded(session_factory)
    return test_client


def _sample_of(session_factory: sessionmaker[Session], speaker_id: uuid.UUID) -> SpeakerEmbedding:
    with session_factory() as session:
        return session.execute(
            select(SpeakerEmbedding).where(SpeakerEmbedding.speaker_id == speaker_id)
        ).scalar_one()


def _section(page: str) -> str:
    start = page.index('id="samples"')
    return page[start : page.index("</section>", start)]


def test_the_page_lists_a_counting_sample_with_its_recording(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    _alice, bob = seed_roster(session_factory)
    sample = _sample_of(session_factory, bob)
    section = _section(client.get(f"/speakers/{bob}").text)
    assert "VOICE SAMPLES" in section
    assert f'data-sample="{sample.id}"' in section
    assert f'/editor?run={sample.source_pipeline_run_id}"' in section
    assert ">Yes" in section
    assert "Remove" in section
    # The only sample that counts: the confirm says Voxint stops recognising Bob.
    assert "This is the last sample that counts" in section
    assert "This can\\u2019t be undone." in section


@pytest.mark.parametrize("how", ["trashed", "purged"])
def test_a_sample_from_a_recording_in_the_trash_says_why_it_is_not_used(
    client: TestClient, session_factory: sessionmaker[Session], how: str
) -> None:
    _alice, bob = seed_roster(session_factory)
    sample = _sample_of(session_factory, bob)
    with session_factory() as session:
        run = session.get(PipelineRun, sample.source_pipeline_run_id)
        assert run is not None
        media = session.get(MediaItem, run.media_item_id)
        assert media is not None
        title = media.source_path
        if how == "trashed":
            media.trashed_at = datetime.now(UTC)
        else:
            media.trashed_at = datetime.now(UTC)
            media.purged_at = datetime.now(UTC)
        session.commit()
    section = _section(client.get(f"/speakers/{bob}").text)
    assert ">No<" in section
    assert "Not used: its recording is in the trash or was deleted." in section
    assert "This is the last sample that counts" not in section
    # A hidden recording is never named or linked (#903), confirm included.
    assert ("A recording in the trash" if how == "trashed" else "A deleted recording") in section
    assert f"editor?run={sample.source_pipeline_run_id}" not in section
    stem = title.rsplit("/", 1)[-1] if title else None
    assert not stem or stem not in section


def test_a_sample_whose_voice_was_given_to_someone_else_is_not_used(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    alice, bob = seed_roster(session_factory)
    sample = _sample_of(session_factory, bob)
    with session_factory() as session:
        assert sample.source_pipeline_run_id is not None
        assert sample.source_diarization_label is not None
        record_decision(
            session,
            pipeline_run_id=sample.source_pipeline_run_id,
            diarization_label=sample.source_diarization_label,
            decision=Decision.ASSIGN,
            operator="ben",
            idempotency_key=f"k-{uuid.uuid4()}",
            speaker_id=alice,
        )
        session.commit()
    section = _section(client.get(f"/speakers/{bob}").text)
    assert ">No<" in section
    assert "this voice is no longer Bob" in section


def test_remove_lands_back_on_the_page_with_a_note(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    _alice, bob = seed_roster(session_factory)
    sample = _sample_of(session_factory, bob)
    resp = client.post(
        f"/speakers/{bob}/embeddings/{sample.id}/delete?return=profile",
        data={"csrf_token": token()},
        follow_redirects=False,
    )
    assert resp.status_code == 303
    assert resp.headers["location"] == f"/speakers/{bob}?sample_removed={sample.id}#samples"
    with session_factory() as session:
        assert session.get(SpeakerEmbedding, sample.id) is None
    page = client.get(resp.headers["location"])
    section = _section(page.text)
    assert "Removed the voice sample. Voxint is working out Bob" in section
    assert "No voice samples yet." in section


def test_remove_clears_the_persons_voice_matches_and_tells_propagation(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    """What the confirm promises: this person's voice matches are cleared and
    worked out again; another person's stay."""
    alice, bob = seed_roster(session_factory)
    sample = _sample_of(session_factory, bob)
    with session_factory() as session:
        run_id = sample.source_pipeline_run_id
        other_run = make_completed_run(session)
        for run, label, who in (
            (run_id, "S0", alice),
            (run_id, "S1", bob),
            (other_run, "S3", bob),  # another recording: cleared too
        ):
            session.add(
                SpeakerAssignment(
                    pipeline_run_id=run, diarization_label=label, speaker_id=who,
                    method="cosine", confidence=0.9, grounded=True,
                )
            )
        session.commit()
        events_before = session.execute(
            select(func.count()).select_from(SpeakerRosterEvent)
        ).scalar_one()
    resp = client.post(
        f"/speakers/{bob}/embeddings/{sample.id}/delete?return=profile",
        data={"csrf_token": token()},
        follow_redirects=False,
    )
    assert resp.status_code == 303
    with session_factory() as session:
        left = session.execute(select(SpeakerAssignment.speaker_id)).scalars().all()
        assert left == [alice]
        events = session.execute(
            select(SpeakerRosterEvent.reason).order_by(SpeakerRosterEvent.id)
        ).scalars().all()
        assert len(events) == events_before + 1 and events[-1] == "sample_removed"


def test_an_old_note_link_says_nothing_while_the_sample_is_there(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    _alice, bob = seed_roster(session_factory)
    sample = _sample_of(session_factory, bob)
    for raw in (str(sample.id), "1", "nonsense"):
        page = client.get(f"/speakers/{bob}?sample_removed={raw}")
        assert "data-sample-notice" not in _section(page.text)


def test_removing_a_sample_already_removed_says_so_on_the_page(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    _alice, bob = seed_roster(session_factory)
    sample = _sample_of(session_factory, bob)
    url = f"/speakers/{bob}/embeddings/{sample.id}/delete?return=profile"
    client.post(url, data={"csrf_token": token()}, follow_redirects=False)
    again = client.post(url, data={"csrf_token": token()}, follow_redirects=False)
    assert again.status_code == 409
    assert "That voice sample was already removed." in _section(again.text)


def test_a_sample_of_someone_else_is_not_removed_from_this_page(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    alice, bob = seed_roster(session_factory)
    alices = _sample_of(session_factory, alice)
    resp = client.post(
        f"/speakers/{bob}/embeddings/{alices.id}/delete?return=profile",
        data={"csrf_token": token()},
        follow_redirects=False,
    )
    assert resp.status_code == 409
    assert "That voice sample is not Bob's. Nothing was removed." in html.unescape(
        _section(resp.text)
    )
    with session_factory() as session:
        assert session.get(SpeakerEmbedding, alices.id) is not None


def test_a_tab_left_open_across_an_archive_removes_nothing(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    _alice, bob = seed_roster(session_factory)
    sample = _sample_of(session_factory, bob)
    with session_factory() as session:
        archive_speaker(session, bob)
        session.commit()
    resp = client.post(
        f"/speakers/{bob}/embeddings/{sample.id}/delete?return=profile",
        data={"csrf_token": token()},
        follow_redirects=False,
    )
    assert resp.status_code == 409
    assert "Bob is archived, so their voice samples can't be changed." in html.unescape(
        _section(resp.text)
    )
    with session_factory() as session:
        assert session.get(SpeakerEmbedding, sample.id) is not None


def test_a_tab_left_open_across_a_merge_shows_the_merged_page(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    alice, bob = seed_roster(session_factory)
    sample = _sample_of(session_factory, bob)
    with session_factory() as session:
        merge_speakers(session, bob, alice)
        session.commit()
    resp = client.post(
        f"/speakers/{bob}/embeddings/{sample.id}/delete?return=profile",
        data={"csrf_token": token()},
        follow_redirects=False,
    )
    assert resp.status_code == 409
    assert "<h1" in resp.text and "Alice" in resp.text.split("<h1", 1)[1].split("</h1>", 1)[0]
    assert "Bob was merged into Alice, so their voice samples are listed here now." in resp.text
    with session_factory() as session:
        assert session.get(SpeakerEmbedding, sample.id) is not None


def test_the_confirm_quotes_a_name_safely_and_says_less_for_an_unused_sample(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    _alice, bob = seed_roster(session_factory)
    sample = _sample_of(session_factory, bob)
    with session_factory() as session:
        row = session.get(Speaker, bob)
        assert row is not None
        row.display_name = "O'Brien <b>"
        run = session.get(PipelineRun, sample.source_pipeline_run_id)
        assert run is not None
        media = session.get(MediaItem, run.media_item_id)
        assert media is not None
        media.trashed_at = datetime.now(UTC)
        session.commit()
    section = _section(client.get(f"/speakers/{bob}").text)
    form = section.split("onsubmit=", 1)[1].split(">", 1)[0]
    # tojson escapes the quote and the angle brackets inside the attribute.
    assert "O\\u0027Brien \\u003cb\\u003e" in form
    # Already unused: no claim that removing it stops anything.
    assert "stops using it" not in form
    assert " · S1" in section


def test_a_diarizer_label_reads_as_the_editor_names_it(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    _alice, bob = seed_roster(session_factory)
    sample = _sample_of(session_factory, bob)
    with session_factory() as session:
        row = session.get(SpeakerEmbedding, sample.id)
        assert row is not None
        row.source_diarization_label = "SPEAKER_05"
        session.commit()
    section = _section(client.get(f"/speakers/{bob}").text)
    assert " · Voice 6" in section
    assert "(Voice 6)?" in section
    assert "SPEAKER_05" not in section


def test_the_confirm_of_a_counting_sample_says_voxint_stops_using_it(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    _alice, bob = seed_roster(session_factory)
    form = _section(client.get(f"/speakers/{bob}").text).split("onsubmit=", 1)[1].split(">", 1)[0]
    assert "Voxint stops using it to recognise Bob." in form
    assert "Voices already linked to Bob in a recording stay linked" in form


def test_remove_needs_its_token(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    _alice, bob = seed_roster(session_factory)
    sample = _sample_of(session_factory, bob)
    resp = client.post(f"/speakers/{bob}/embeddings/{sample.id}/delete?return=profile")
    assert resp.status_code == 403
    with session_factory() as session:
        assert session.get(SpeakerEmbedding, sample.id) is not None


def test_a_profile_remove_with_the_pages_switched_off_is_refused(
    session_factory: sessionmaker[Session],
) -> None:
    settings = Settings(
        voxint_user=CREDS[0],
        voxint_password=CREDS[1],
        csrf_secret=_CSRF_KEY,
        console_speakers_enabled=False,
    )
    legacy = TestClient(create_app(settings=settings, session_factory=session_factory))
    legacy.auth = CREDS
    seed_onboarded(session_factory)
    _alice, bob = seed_roster(session_factory)
    sample = _sample_of(session_factory, bob)
    resp = legacy.post(
        f"/speakers/{bob}/embeddings/{sample.id}/delete?return=profile",
        data={"csrf_token": token()},
    )
    assert resp.status_code == 409
    with session_factory() as session:
        assert session.get(SpeakerEmbedding, sample.id) is not None


def test_an_archived_speaker_lists_samples_without_remove(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    _alice, bob = seed_roster(session_factory)
    with session_factory() as session:
        archive_speaker(session, bob)
        session.commit()
    page = client.get(f"/speakers/{bob}")
    assert page.status_code == 200
    section = _section(page.text)
    assert "data-sample=" in section
    assert "Remove</button>" not in section


def test_a_speaker_with_no_samples_says_how_one_is_saved(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    with session_factory() as session:
        carol = Speaker(display_name="Carol")
        session.add(carol)
        session.commit()
        carol_id = carol.id
    section = _section(client.get(f"/speakers/{carol_id}").text)
    assert "No voice samples yet." in section
