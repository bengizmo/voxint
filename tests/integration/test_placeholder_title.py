"""One numbering system: how a saved voice reads outside its recording (#935).

Inside a recording an unnamed voice shows that recording's own "Voice N".
Outside it, an unnamed voice Voxint saved reads "Unnamed voice (Voice 2 in
design-meeting-part1.wav)", built from the provenance stored on the speaker
(migration 0079). When that source is unknown, or its recording is in the
trash or permanently deleted, it reads plain "Unnamed voice". The stored
"Voice 5" is only a key and is never shown.
"""

import uuid
from datetime import UTC, datetime

import pytest
from sqlalchemy import event
from sqlalchemy.orm import Session, sessionmaker

from voxint.adjudication.placeholder_title import (
    UNNAMED_VOICE,
    placeholder_origin,
    placeholder_origins,
    placeholder_title,
    placeholder_titles,
)
from voxint.db.models import MediaItem, MediaSourceMetadata, SourceKind, Speaker

NOW = datetime(2027, 1, 1, 12, tzinfo=UTC)


def _media(session: Session, path: str, *, title: str | None = None) -> MediaItem:
    media = MediaItem(source_path=path)
    session.add(media)
    session.flush()
    if title is not None:
        session.add(
            MediaSourceMetadata(
                media_item_id=media.id,
                source_kind=SourceKind.YTDLP.value,
                title=title,
                raw_schema_version=1,
                acquired_at=NOW,
            )
        )
        session.flush()
    return media


def _voice(
    session: Session,
    name: str,
    media: MediaItem | None,
    label: str | None,
    *,
    placeholder: bool = True,
) -> Speaker:
    speaker = Speaker(
        display_name=name,
        is_placeholder=placeholder,
        source_media_id=media.id if media is not None else None,
        source_label=label,
    )
    session.add(speaker)
    session.flush()
    return speaker


def test_a_live_source_names_the_recording_and_its_own_number(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as session:
        media = _media(session, "incoming/design-meeting-part1.wav")
        voice = _voice(session, "Voice 5", media, "SPEAKER_01")
        assert placeholder_title(session, voice) == (
            "Unnamed voice (Voice 2 in design-meeting-part1.wav)"
        )
        assert placeholder_origin(session, voice) == "Voice 2 in design-meeting-part1.wav"


def test_the_recording_reads_by_its_title_when_it_has_one(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as session:
        media = _media(session, "incoming/abc123.wav", title="Design meeting, part 1")
        voice = _voice(session, "Voice 5", media, "SPEAKER_00")
        assert placeholder_title(session, voice) == (
            "Unnamed voice (Voice 1 in Design meeting, part 1)"
        )


@pytest.mark.parametrize("state", ["trashed", "purged"])
def test_a_trashed_or_purged_source_reads_plain(
    session_factory: sessionmaker[Session], state: str
) -> None:
    with session_factory() as session:
        media = _media(session, "incoming/design-meeting-part1.wav")
        voice = _voice(session, "Voice 5", media, "SPEAKER_01")
        if state == "trashed":
            media.trashed_at = NOW
        else:
            media.trashed_at = NOW
            media.purged_at = NOW
        session.flush()
        assert placeholder_title(session, voice) == UNNAMED_VOICE == "Unnamed voice"
        assert placeholder_origin(session, voice) is None


def test_a_null_source_reads_plain(session_factory: sessionmaker[Session]) -> None:
    """No recording (a voice whose source was purged before 0079), or a
    recording whose label the backfill could not single out."""
    with session_factory() as session:
        no_media = _voice(session, "Voice 5", None, None)
        media = _media(session, "incoming/design-meeting-part1.wav")
        no_label = _voice(session, "Voice 6", media, None)
        assert placeholder_title(session, no_media) == "Unnamed voice"
        assert placeholder_title(session, no_label) == "Unnamed voice"
        assert placeholder_origin(session, no_media) is None
        assert placeholder_origin(session, no_label) is None


def test_many_voices_read_in_one_query(
    session_factory: sessionmaker[Session], engine: object
) -> None:
    with session_factory() as session:
        one = _media(session, "incoming/one.wav")
        two = _media(session, "incoming/two.wav")
        gone = _media(session, "incoming/gone.wav")
        gone.trashed_at = NOW
        voices = [
            _voice(session, "Voice 1", one, "SPEAKER_00"),
            _voice(session, "Voice 2", two, "SPEAKER_02"),
            _voice(session, "Voice 3", gone, "SPEAKER_00"),
            _voice(session, "Voice 4", None, None),
        ]
        session.flush()
        ids = [v.id for v in voices] + [uuid.uuid4()]
        statements: list[str] = []
        bind = session.connection()

        def count(*_args: object) -> None:
            statements.append("q")

        event.listen(bind, "before_cursor_execute", count)
        try:
            titles = placeholder_titles(session, ids[:-1])
            # An id with no speaker row has no origin.
            origins = placeholder_origins(session, ids)
        finally:
            event.remove(bind, "before_cursor_execute", count)
        assert len(statements) == 2
        assert titles == {
            voices[0].id: "Unnamed voice (Voice 1 in one.wav)",
            voices[1].id: "Unnamed voice (Voice 3 in two.wav)",
            voices[2].id: "Unnamed voice",
            voices[3].id: "Unnamed voice",
        }
        assert origins == {
            voices[0].id: "Voice 1 in one.wav",
            voices[1].id: "Voice 3 in two.wav",
        }


def test_no_ids_issue_no_query(session_factory: sessionmaker[Session]) -> None:
    with session_factory() as session:
        assert placeholder_titles(session, []) == {}
        assert placeholder_origins(session, []) == {}


def test_a_frozen_sidecar_title_comes_first_as_the_console_lists_it(
    session_factory: sessionmaker[Session],
) -> None:
    """The console's display precedence (review M2): the newest run's frozen
    sidecar title, then the acquisition title, then the file name."""
    from voxint.db.models import PipelineRun, RunStatus

    with session_factory() as session:
        media = _media(session, "incoming/interview-03.wav", title="Scraped title")
        older = PipelineRun(
            media_item_id=media.id,
            status=RunStatus.COMPLETED.value,
            sidecar={"title": "Old title"},
            created_at=NOW,
        )
        newer = PipelineRun(
            media_item_id=media.id,
            status=RunStatus.COMPLETED.value,
            sidecar={"title": "Board interview"},
            created_at=datetime(2027, 1, 2, tzinfo=UTC),
        )
        session.add_all([older, newer])
        session.flush()
        voice = _voice(session, "Voice 5", media, "SPEAKER_00")
        assert placeholder_title(session, voice) == "Unnamed voice (Voice 1 in Board interview)"
        newer.sidecar = {}
        session.flush()
        assert placeholder_title(session, voice) == "Unnamed voice (Voice 1 in Scraped title)"
