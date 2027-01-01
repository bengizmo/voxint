"""An auto-saved voice is never offered as a match for itself.

Once the "Voice N" a label was auto-saved as gains samples from other
recordings, the matcher can rank it first for that same label. "Possibly
Voice 3" on a voice saved as Voice 3 asks nothing, so the editor offers no
candidate and the recording does not wait for review. A named person, or a
different saved voice, keeps the prompt. The SQL review counts must agree with
the Python resolver in every case.
"""

import uuid
from datetime import UTC, datetime, timedelta

from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from tests.integration.auto_saved import store_auto_save
from tests.integration.test_adjudication_resolver import (
    DEFAULT_GATES,
    add_candidate,
    add_speaker,
    add_turn,
    make_completed_run,
)
from voxint.adjudication.ledger import record_decision
from voxint.adjudication.resolver import (
    Resolution,
    label_states,
    label_states_for_runs,
    labels_needing_ruling,
    review_needed_label_count,
)
from voxint.db.models import Decision, Speaker, SpeakerNameEvent, SpeakerNameEventKind


def _auto_saved_run(
    session_factory: sessionmaker[Session], name: str
) -> tuple[uuid.UUID, uuid.UUID]:
    """A run whose S0 auto-enrollment CREATED ``name`` (same transaction, the
    ``system:auto_enroll`` operator), as the real pass does."""
    with session_factory() as session:
        run_id = make_completed_run(session)
        for index in range(4):
            add_turn(session, run_id, index, "S0")
        voice = add_speaker(session, name)
        store_auto_save(
            session,
            record_decision(
                session,
                pipeline_run_id=run_id,
                diarization_label="S0",
                decision=Decision.AUTO_ENROLL,
                operator="system:auto_enroll",
                idempotency_key=f"auto_enroll:{run_id}:S0",
                speaker_id=voice,
            ),
        )
        session.commit()
    return run_id, voice


def _top_candidate(
    session_factory: sessionmaker[Session], run_id: uuid.UUID, speaker_id: uuid.UUID
) -> None:
    """A confirmable (review band) candidate for S0."""
    with session_factory() as session:
        add_candidate(
            session,
            run_id,
            "S0",
            decision="accepted",
            reason="accepted",
            top_speaker_id=speaker_id,
            similarity=0.65,
            margin=0.10,
            vote_agreement=0.8,
            grounded=False,
        )
        session.commit()


def _needs(session: Session, run_id: uuid.UUID) -> tuple[int, int]:
    """(Python, SQL) count of labels needing review."""
    states = label_states(session, run_id, gates=DEFAULT_GATES)
    python = len(labels_needing_ruling(session, run_id, states))
    sql = session.execute(select(review_needed_label_count(run_id, DEFAULT_GATES, {}))).scalar_one()
    return python, sql


def test_a_saved_voice_matching_itself_offers_nothing(
    session_factory: sessionmaker[Session],
) -> None:
    run_id, voice = _auto_saved_run(session_factory, "Voice 3")
    _top_candidate(session_factory, run_id, voice)
    with session_factory() as session:
        (s0,) = label_states(session, run_id, gates=DEFAULT_GATES)
        assert s0.resolution is Resolution.AUTO_ENROLL
        assert s0.speaker_id == voice
        assert s0.candidate_speaker_id is None
        assert s0.candidate_speaker_name is None
        assert _needs(session, run_id) == (0, 0)
        # The batch loader resolves the same way.
        (batch,) = label_states_for_runs(session, [run_id], gates=DEFAULT_GATES)[run_id]
        assert batch == s0


def test_a_merged_away_candidate_that_is_now_the_saved_voice_offers_nothing(
    session_factory: sessionmaker[Session],
) -> None:
    """The candidate was a second placeholder the operator merged into this
    one: both follow the merge to the same identity."""
    run_id, voice = _auto_saved_run(session_factory, "Voice 3")
    with session_factory() as session:
        other = add_speaker(session, "Voice 8")
        row = session.get(Speaker, other)
        assert row is not None
        row.merged_into_id = voice
        row.merged_at = datetime.now(tz=UTC)
        session.commit()
    _top_candidate(session_factory, run_id, other)
    with session_factory() as session:
        (s0,) = label_states(session, run_id, gates=DEFAULT_GATES)
        assert s0.candidate_speaker_id is None
        assert _needs(session, run_id) == (0, 0)


def test_a_saved_voice_merged_into_its_candidate_offers_nothing(
    session_factory: sessionmaker[Session],
) -> None:
    """The label's own placeholder was merged into another placeholder that is
    now the top candidate: the label resolves to that survivor, which is the
    candidate, and the survivor is still an unnamed placeholder."""
    run_id, voice = _auto_saved_run(session_factory, "Voice 3")
    _, survivor = _auto_saved_run(session_factory, "Voice 4")
    with session_factory() as session:
        row = session.get(Speaker, voice)
        assert row is not None
        row.merged_into_id = survivor
        row.merged_at = datetime.now(tz=UTC)
        session.commit()
    _top_candidate(session_factory, run_id, survivor)
    with session_factory() as session:
        (s0,) = label_states(session, run_id, gates=DEFAULT_GATES)
        assert s0.speaker_id == survivor
        assert s0.candidate_speaker_id is None
        assert _needs(session, run_id) == (0, 0)


def test_a_different_saved_voice_keeps_the_prompt(
    session_factory: sessionmaker[Session],
) -> None:
    run_id, _voice = _auto_saved_run(session_factory, "Voice 3")
    _, other = _auto_saved_run(session_factory, "Voice 4")
    _top_candidate(session_factory, run_id, other)
    with session_factory() as session:
        (s0,) = label_states(session, run_id, gates=DEFAULT_GATES)
        assert s0.candidate_speaker_id == other
        assert s0.candidate_speaker_name == "Voice 4"
        assert _needs(session, run_id) == (1, 1)


def test_a_named_person_matching_its_own_auto_link_keeps_the_prompt(
    session_factory: sessionmaker[Session],
) -> None:
    """Auto-enrollment linked S0 to Alice, who existed before (not a
    placeholder): Confirm Alice still turns the link into the operator's
    ruling."""
    with session_factory() as session:
        alice = add_speaker(session, "Alice")
        session.commit()
    with session_factory() as session:
        run_id = make_completed_run(session)
        for index in range(4):
            add_turn(session, run_id, index, "S0")
        store_auto_save(
            session,
            record_decision(
                session,
                pipeline_run_id=run_id,
                diarization_label="S0",
                decision=Decision.AUTO_ENROLL,
                operator="system:auto_enroll",
                idempotency_key=f"auto_enroll:{run_id}:S0",
                speaker_id=alice,
            ),
        )
        session.commit()
    _top_candidate(session_factory, run_id, alice)
    with session_factory() as session:
        (s0,) = label_states(session, run_id, gates=DEFAULT_GATES)
        assert s0.candidate_speaker_id == alice
        assert _needs(session, run_id) == (1, 1)


def test_a_voice_a_person_named_voice_9_keeps_the_prompt(
    session_factory: sessionmaker[Session],
) -> None:
    """A person renamed the placeholder (here to a name of the same shape):
    it is a person's name now, not a placeholder."""
    run_id, voice = _auto_saved_run(session_factory, "Voice 3")
    with session_factory() as session:
        row = session.get(Speaker, voice)
        assert row is not None
        row.display_name = "Voice 9"
        # What the naming path writes with the event below (migration 0079).
        row.is_placeholder = False
        session.add(
            SpeakerNameEvent(
                speaker_id=voice,
                kind=SpeakerNameEventKind.RENAME.value,
                old_name="Voice 3",
                new_name="Voice 9",
                placeholder=True,
                undo_expires_at=datetime.now(tz=UTC) + timedelta(hours=1),
                operator="reviewer",
                idempotency_key=f"rename-{voice}",
            )
        )
        session.commit()
    _top_candidate(session_factory, run_id, voice)
    with session_factory() as session:
        (s0,) = label_states(session, run_id, gates=DEFAULT_GATES)
        assert s0.candidate_speaker_id == voice
        assert _needs(session, run_id) == (1, 1)


def test_a_recording_only_linked_to_the_saved_voice_keeps_the_prompt(
    session_factory: sessionmaker[Session],
) -> None:
    """Auto-enrollment in a second recording linked S0 to the existing unnamed
    Voice 3 instead of creating it. "Possibly Voice 3" there still asks
    whether this is the voice saved from the first recording."""
    _first, voice = _auto_saved_run(session_factory, "Voice 3")
    with session_factory() as session:
        run_id = make_completed_run(session)
        for index in range(4):
            add_turn(session, run_id, index, "S0")
        store_auto_save(
            session,
            record_decision(
                session,
                pipeline_run_id=run_id,
                diarization_label="S0",
                decision=Decision.AUTO_ENROLL,
                operator="system:auto_enroll",
                idempotency_key=f"auto_enroll:{run_id}:S0",
                speaker_id=voice,
            ),
        )
        session.commit()
    _top_candidate(session_factory, run_id, voice)
    with session_factory() as session:
        (s0,) = label_states(session, run_id, gates=DEFAULT_GATES)
        assert s0.resolution is Resolution.AUTO_ENROLL
        assert s0.candidate_speaker_id == voice
        assert _needs(session, run_id) == (1, 1)
