"""Home's activity keeps the name a speaker was added with (#935 finding 10).

The feed's "Voice saved automatically" and "Speaker added" rows title a
speaker by its name at creation, not its current name. A voice Voxint saved
reads by where it was saved, in one numbering system: "Voice 2 in
design-meeting-part1.wav", this recording's own number, never the stored
"Voice 5". A speaker named since adds "now Anna Audit6". The link still goes
to the current speaker.
"""

import html
import os
import re
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session, sessionmaker

from tests.integration.conftest import seed_onboarded
from voxint.api.app import create_app
from voxint.api.home_query import recent_activity
from voxint.config import Settings
from voxint.db.models import (
    MediaItem,
    Speaker,
    SpeakerNameEvent,
    SpeakerNameEventKind,
)
from voxint.speakers.matching import MatchingGates

CREDS = ("reviewer", "s3cret")
BASE = datetime(2026, 12, 1, 9, tzinfo=UTC)
GATES = MatchingGates()


@pytest.fixture()
def client(
    session_factory: sessionmaker[Session], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> TestClient:
    for name in list(os.environ):
        if name.upper().startswith("CONSOLE_"):
            monkeypatch.delenv(name)
    settings = Settings(
        voxint_user=CREDS[0],
        voxint_password=CREDS[1],
        media_root=tmp_path,
        _env_file=None,  # type: ignore[call-arg]
    )
    test_client = TestClient(create_app(settings=settings, session_factory=session_factory))
    test_client.auth = CREDS
    seed_onboarded(session_factory)
    return test_client


def _media(session: Session, path: str) -> MediaItem:
    media = MediaItem(source_path=path)
    session.add(media)
    session.flush()
    return media


def _speaker(
    session: Session,
    name: str,
    *,
    at: datetime,
    media: MediaItem | None = None,
    label: str | None = None,
    placeholder: bool = False,
) -> Speaker:
    speaker = Speaker(
        display_name=name,
        is_placeholder=placeholder,
        source_media_id=media.id if media is not None else None,
        source_label=label,
    )
    session.add(speaker)
    session.flush()
    speaker.created_at = at
    return speaker


def _rename(
    session: Session, speaker: Speaker, new: str, *, at: datetime, placeholder: bool = False
) -> None:
    """A name change as the naming path records it."""
    session.add(
        SpeakerNameEvent(
            speaker_id=speaker.id,
            kind=SpeakerNameEventKind.RENAME.value,
            old_name=speaker.display_name,
            new_name=new,
            placeholder=placeholder,
            affected_run_ids=[],
            operator="reviewer",
            idempotency_key=f"rename-{uuid.uuid4()}",
            undo_expires_at=at + timedelta(minutes=5),
            created_at=at,
        )
    )
    speaker.display_name = new
    if placeholder:
        speaker.is_placeholder = False
    session.flush()


def _feed_line(page: str, speaker_id: uuid.UUID) -> str:
    """The feed row that links to ``speaker_id``, as plain text."""
    link = page.index(f'href="/speakers/{speaker_id}"')
    start = page.rfind("<div", 0, link)
    end = page.index("</div>", link)
    text = re.sub(r"<[^>]+>", "", page[start:end])
    return html.unescape(" ".join(text.split()))


def test_a_voice_named_since_reads_as_saved_then_now(
    session_factory: sessionmaker[Session], client: TestClient
) -> None:
    with session_factory() as session:
        media = _media(session, "incoming/design-meeting-part1.wav")
        voice = _speaker(
            session, "Voice 5", at=BASE, media=media, label="SPEAKER_01", placeholder=True
        )
        _rename(session, voice, "Anna Audit6", at=BASE + timedelta(hours=1), placeholder=True)
        session.commit()
        voice_id = voice.id
    line = _feed_line(client.get("/").text, voice_id)
    assert line == (
        "Voice saved automatically: Voice 2 in design-meeting-part1.wav, now Anna Audit6"
    )


def test_an_unnamed_voice_reads_by_where_it_was_saved(
    session_factory: sessionmaker[Session], client: TestClient
) -> None:
    with session_factory() as session:
        media = _media(session, "incoming/e-5min.wav")
        voice = _speaker(
            session, "Voice 5", at=BASE, media=media, label="SPEAKER_00", placeholder=True
        )
        session.commit()
        voice_id = voice.id
    page = client.get("/").text
    assert _feed_line(page, voice_id) == "Voice saved automatically: Voice 1 in e-5min.wav"
    assert "Voice 5" not in page


@pytest.mark.parametrize("gone", ["trashed", "purged", "unknown"])
def test_a_voice_whose_source_is_hidden_or_unknown_reads_unnamed(
    session_factory: sessionmaker[Session], client: TestClient, gone: str
) -> None:
    with session_factory() as session:
        media = _media(session, "incoming/design-meeting-part1.wav")
        if gone != "unknown":
            media.trashed_at = BASE
        if gone == "purged":
            media.purged_at = BASE
        named = _speaker(
            session,
            "Voice 5",
            at=BASE,
            media=None if gone == "unknown" else media,
            label=None if gone == "unknown" else "SPEAKER_01",
            placeholder=gone != "unknown",
        )
        if gone != "unknown":
            _rename(session, named, "Anna Audit6", at=BASE + timedelta(hours=1), placeholder=True)
        unnamed = _speaker(
            session,
            "Voice 6",
            at=BASE + timedelta(minutes=1),
            media=media if gone != "unknown" else None,
            label="SPEAKER_02" if gone != "unknown" else None,
            placeholder=True,
        )
        session.commit()
        named_id, unnamed_id = named.id, unnamed.id
    page = client.get("/").text
    if gone == "unknown":
        # No stored source: a speaker that is not a placeholder was added by
        # a person, as far as anything can tell.
        assert _feed_line(page, named_id) == "Speaker added: Voice 5"
        assert _feed_line(page, unnamed_id) == "Voice saved automatically: Unnamed voice"
    else:
        assert _feed_line(page, named_id) == (
            "Voice saved automatically: Unnamed voice, now Anna Audit6"
        )
        assert _feed_line(page, unnamed_id) == "Voice saved automatically: Unnamed voice"
    assert "Voice 6" not in page


def test_a_speaker_added_by_hand_keeps_the_name_it_was_added_with(
    session_factory: sessionmaker[Session], client: TestClient
) -> None:
    with session_factory() as session:
        dana = _speaker(session, "Dana", at=BASE)
        _rename(session, dana, "Dana L", at=BASE + timedelta(hours=1))
        _rename(session, dana, "Dana Lopez", at=BASE + timedelta(hours=2))
        kept = _speaker(session, "Priya", at=BASE + timedelta(minutes=5))
        session.commit()
        dana_id, kept_id = dana.id, kept.id
    page = client.get("/").text
    assert _feed_line(page, dana_id) == "Speaker added: Dana, now Dana Lopez"
    assert _feed_line(page, kept_id) == "Speaker added: Priya"


def test_the_feed_titles_speakers_in_a_fixed_number_of_queries(
    session_factory: sessionmaker[Session],
) -> None:
    """The titles come from two batched reads, however many speakers show."""
    from sqlalchemy import event

    with session_factory() as session:
        media = _media(session, "incoming/many.wav")
        for index in range(8):
            voice = _speaker(
                session,
                f"Voice {index + 1}",
                at=BASE + timedelta(minutes=index),
                media=media,
                label=f"SPEAKER_0{index}",
                placeholder=True,
            )
            if index % 2:
                _rename(session, voice, f"Person {index}", at=BASE + timedelta(hours=1))
        session.commit()
        counts: list[int] = []
        for limit in (2, 8):
            statements: list[str] = []
            bind = session.connection()

            def count(*_args: object, _s: list[str] = statements) -> None:
                _s.append("q")

            event.listen(bind, "before_cursor_execute", count)
            try:
                items = recent_activity(session, limit=limit, gates=GATES, activity=False)
            finally:
                event.remove(bind, "before_cursor_execute", count)
            assert sum(1 for i in items if i.kind == "speaker_enrolled") == limit
            counts.append(len(statements))
        assert counts[0] == counts[1]


def test_a_voice_proven_auto_saved_without_a_stored_source_reads_unnamed(
    session_factory: sessionmaker[Session], client: TestClient
) -> None:
    """Review M1: the 0079 backfill leaves the source empty when it cannot
    single it out. The creating ruling still proves Voxint saved the voice,
    so once named it reads "Unnamed voice, now Anna", never "Speaker added"
    with its stored "Voice 5"."""
    from tests.integration.test_speakers_name_cli import rule
    from voxint.db.models import Decision, PipelineRun, RunStatus

    with session_factory() as session:
        media = _media(session, "incoming/ambiguous.wav")
        run = PipelineRun(media_item_id=media.id, status=RunStatus.COMPLETED.value)
        session.add(run)
        session.flush()
        voice = Speaker(display_name="Voice 5")
        session.add(voice)
        session.flush()
        rule(session, run.id, voice, Decision.AUTO_ENROLL, label="SPEAKER_00")
        # As the backfill leaves an ambiguous one: no source, not a placeholder.
        voice.source_media_id = None
        voice.source_label = None
        voice.is_placeholder = False
        session.flush()
        _rename(session, voice, "Anna Audit6", at=datetime.now(UTC))
        session.commit()
        voice_id = voice.id
    page = client.get("/").text
    assert _feed_line(page, voice_id) == "Voice saved automatically: Unnamed voice, now Anna Audit6"
    assert "Voice 5" not in page
