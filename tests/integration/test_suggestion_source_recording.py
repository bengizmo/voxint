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

from tests.integration.test_editor_ux_batch3 import (
    CREDS,
    _auto_enroll,
    _client,
    _props,
    _seed,
)
from tests.integration.test_shared_naming import WINDOWS
from voxint.adjudication.naming import plan_rename, rename_speaker_recorded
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
        rename_speaker_recorded(
            session, ids["placeholder"], "Voice 12", run_id=None, operator="test",
            user_id=None, idempotency_key=uuid.uuid4().hex, windows=WINDOWS,
            expected=plan_rename(session, ids["placeholder"], "Voice 12").fingerprint,
        )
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
