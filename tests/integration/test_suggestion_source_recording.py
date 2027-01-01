"""A voice card's suggested match names where an unnamed saved voice came from (#872).

Another recording's auto-saved "Voice 7" suggested in this recording read as
this recording's own Voice 7. Both label-state payloads (the editor page and
the labels JSON) now carry ``candidateFromRecording``: the recording that
saved the voice, when the match is an unnamed placeholder from elsewhere.
"""

import uuid
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from tests.integration.auto_saved import renamed_before_the_reservation
from tests.integration.test_editor_ux_batch3 import (
    CREDS,
    _auto_enroll,
    _client,
    _props,
    _seed,
)
from voxint.db.models import MatchCandidate, MediaItem, Speaker


def _suggest(session: Session, run_id: uuid.UUID, label: str, speaker_id: uuid.UUID) -> None:
    """A recorded near miss: the label's closest roster voice, below the threshold."""
    session.add(
        MatchCandidate(
            pipeline_run_id=run_id,
            diarization_label=label,
            decision="rejected",
            reason="below_cosine",
            embedding_space="titanet-large-v2",
            top_speaker_id=speaker_id,
            similarity=0.3,
            margin=0.2,
            vote_agreement=0.5,
            eligible_turns=3,
            eligible_seconds=8.0,
            roster_size=3,
        )
    )
    session.commit()


def _states(session_factory: sessionmaker[Session], media_id: uuid.UUID) -> dict[str, Any]:
    html = _client(session_factory).get(f"/media/{media_id}/editor", auth=CREDS).text
    props = _props(html, "media-editor")
    return {s["label"]: s for s in props["labelStates"]}  # type: ignore[attr-defined]


def _json_states(session_factory: sessionmaker[Session], run_id: uuid.UUID) -> dict[str, Any]:
    body = _client(session_factory).get(f"/review/{run_id}/labels", auth=CREDS).json()
    return {s["label"]: s for s in body["labels"]}


def test_an_unnamed_voice_from_another_recording_names_that_recording(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as session:
        media_id, run_id, ids = _seed(session)
        _suggest(session, run_id, "SPEAKER_00", ids["placeholder"])
        other = session.scalars(
            select(MediaItem).where(MediaItem.id != media_id)
        ).one()
        expected = other.source_path.rsplit("/", 1)[-1]
    for states in (_states(session_factory, media_id), _json_states(session_factory, run_id)):
        state = states["SPEAKER_00"]
        assert state["candidateSpeakerName"] == "Voice 7"
        assert state["candidateFromRecording"] == expected
        assert states["SPEAKER_01"]["candidateFromRecording"] is None


def test_a_named_suggestion_keeps_its_name(session_factory: sessionmaker[Session]) -> None:
    with session_factory() as session:
        media_id, run_id, ids = _seed(session)
        _suggest(session, run_id, "SPEAKER_00", ids["priya"])
    state = _states(session_factory, media_id)["SPEAKER_00"]
    assert state["candidateSpeakerName"] == "Priya"
    assert state["candidateFromRecording"] is None


def test_a_renamed_saved_voice_is_a_person_again(session_factory: sessionmaker[Session]) -> None:
    with session_factory() as session:
        media_id, run_id, ids = _seed(session)
        _suggest(session, run_id, "SPEAKER_00", ids["placeholder"])
        # Before #935 reserved the shape, a person could choose "Voice 12".
        renamed_before_the_reservation(session, ids["placeholder"], "Voice 12")
        session.commit()
    state = _states(session_factory, media_id)["SPEAKER_00"]
    assert state["candidateSpeakerName"] == "Voice 12"
    assert state["candidateFromRecording"] is None


def test_a_voice_saved_from_this_recording_keeps_its_own_name(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as session:
        media_id, run_id, _ids = _seed(session)
        own = Speaker(display_name="Voice 2")
        session.add(own)
        session.flush()
        _auto_enroll(session, run_id, "SPEAKER_01", own, "created")
        session.commit()
        _suggest(session, run_id, "SPEAKER_00", own.id)
    state = _states(session_factory, media_id)["SPEAKER_00"]
    assert state["candidateSpeakerName"] == "Voice 2"
    assert state["candidateFromRecording"] is None


def test_a_suggestion_saved_here_reads_by_its_local_number(
    session_factory: sessionmaker[Session],
) -> None:
    """Medium review 3: a suggested unnamed voice saved from this recording
    reads by this recording's number ("Voice 2" for SPEAKER_01), never its
    stored name."""
    with session_factory() as session:
        media_id, run_id, _ids = _seed(session)
        own = Speaker(display_name="Voice 9")
        session.add(own)
        session.flush()
        _auto_enroll(session, run_id, "SPEAKER_01", own, "created")
        session.commit()
        _suggest(session, run_id, "SPEAKER_00", own.id)
    for states in (_states(session_factory, media_id), _json_states(session_factory, run_id)):
        state = states["SPEAKER_00"]
        assert (
            state["candidateUnnamed"],
            state["candidateLocalName"],
            state["candidateFromRecording"],
        ) == (True, "Voice 2", None)


def test_a_suggestion_from_a_hidden_recording_reads_as_unnamed(
    session_factory: sessionmaker[Session],
) -> None:
    """Medium review 3: with the recording it was saved from in the trash,
    the suggestion is still an unnamed voice, with no recording and no
    number to show."""
    from datetime import UTC, datetime

    with session_factory() as session:
        media_id, run_id, ids = _seed(session)
        _suggest(session, run_id, "SPEAKER_00", ids["placeholder"])
        other = session.scalars(select(MediaItem).where(MediaItem.id != media_id)).one()
        other.trashed_at = datetime.now(UTC)
        session.commit()
    for states in (_states(session_factory, media_id), _json_states(session_factory, run_id)):
        state = states["SPEAKER_00"]
        assert (
            state["candidateUnnamed"],
            state["candidateLocalName"],
            state["candidateFromRecording"],
        ) == (True, None, None)
    named = _states(session_factory, media_id)
    assert named["SPEAKER_01"]["candidateUnnamed"] is False


def test_a_voice_saved_from_an_earlier_run_of_this_recording_reads_as_unnamed(
    session_factory: sessionmaker[Session],
) -> None:
    """#935 delta review M3: after the recording is processed again, the
    label it was saved from can be someone else in the current run. With no
    label of the current run resolving to it, it reads "an unnamed voice",
    never the stored label's number."""
    from datetime import UTC, datetime

    from voxint.db.models import PipelineRun, RunStatus

    with session_factory() as session:
        media_id, run_id, _ids = _seed(session)
        earlier = PipelineRun(
            media_item_id=media_id,
            status=RunStatus.COMPLETED.value,
            created_at=datetime(2026, 11, 1, tzinfo=UTC),
        )
        session.add(earlier)
        own = Speaker(display_name="Voice 9")
        session.add(own)
        session.flush()
        _auto_enroll(session, earlier.id, "SPEAKER_01", own, "created")
        session.flush()
        assert (own.source_media_id, own.source_label) == (media_id, "SPEAKER_01")
        _suggest(session, run_id, "SPEAKER_00", own.id)
        session.commit()
    for states in (_states(session_factory, media_id), _json_states(session_factory, run_id)):
        state = states["SPEAKER_00"]
        assert (
            state["candidateUnnamed"],
            state["candidateLocalName"],
            state["candidateFromRecording"],
        ) == (True, None, None)


def test_a_source_with_no_label_is_an_unknown_source(
    session_factory: sessionmaker[Session],
) -> None:
    """#935 delta review M4: a shown recording with no stored label is an
    unknown source (plan): no recording named."""
    with session_factory() as session:
        media_id, run_id, ids = _seed(session)
        _suggest(session, run_id, "SPEAKER_00", ids["placeholder"])
        voice = session.get_one(Speaker, ids["placeholder"])
        assert voice.source_media_id is not None
        voice.source_label = None
        session.commit()
    for states in (_states(session_factory, media_id), _json_states(session_factory, run_id)):
        state = states["SPEAKER_00"]
        assert (
            state["candidateUnnamed"],
            state["candidateLocalName"],
            state["candidateFromRecording"],
        ) == (True, None, None)
