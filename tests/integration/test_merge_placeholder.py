"""Merging voices into a new name when one is an auto-saved placeholder (#856).

Real Postgres. The merge renames the placeholder in place through the shared
naming path, merges the other voices into it, adds the primary voice's
centroid as a second enrollment embedding, and undoes all of it as one action
within the rename's window.
"""

import json
import uuid
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select, text
from sqlalchemy.orm import Session, sessionmaker

from tests.integration.conftest import seed_onboarded
from tests.integration.test_review_api import _CSRF_KEY, SPACE, claim_token, unit
from tests.integration.test_speaker_enrollment import GATES, make_completed_run
from tests.integration.test_speakers_name_cli import rule
from voxint.adjudication.merge import (
    MergeError,
    MergeNamingChanged,
    apply_merge,
    plan_merge_naming,
    undo_inline_merge,
)
from voxint.adjudication.naming import (
    NamingConfirmRequired,
    NamingPlanChanged,
    UndoWindows,
    is_placeholder,
    rename_speaker_recorded,
    undo_naming,
)
from voxint.adjudication.resolver import Resolution, effective_decisions, label_states
from voxint.adjudication.undo import UndoDriftError, UndoError, UndoExpiredError
from voxint.api.app import create_app
from voxint.api.csrf import CSRF_CLAIM, mint_csrf_token
from voxint.config import Settings
from voxint.db.models import (
    ActivityEvent,
    ActivityKind,
    AdjudicationDecision,
    Decision,
    DiarizationTurn,
    Speaker,
    SpeakerAssignment,
    SpeakerEmbedding,
    SpeakerNameEvent,
    TranscriptSegment,
)
from voxint.speakers.roster import active_speakers

WINDOWS = UndoWindows(grace_seconds=300, cross_recording_seconds=3600)
CREDS = ("reviewer", "s3cret")


# ---- seeding ----------------------------------------------------------------


def _voices(session: Session, run: uuid.UUID, turns: dict[str, int]) -> None:
    """Give each label ``turns[label]`` embedded turns and one segment per turn.

    A label's turns embed along the axis of its number (SPEAKER_02 -> 2)."""
    index = (
        session.scalar(
            select(func.count())
            .select_from(DiarizationTurn)
            .where(DiarizationTurn.pipeline_run_id == run)
        )
        or 0
    )
    for label, count in sorted(turns.items()):
        dim = int(label.rsplit("_", 1)[1])
        for _ in range(count):
            session.add(
                DiarizationTurn(
                    pipeline_run_id=run,
                    turn_index=index,
                    start_seconds=float(index * 20),
                    end_seconds=float(index * 20) + 8.0,
                    label=label,
                    overlap=False,
                    overlap_seconds=0.0,
                    embedding=unit(dim),
                    embedding_space=SPACE,
                )
            )
            session.add(
                TranscriptSegment(
                    pipeline_run_id=run,
                    segment_index=index,
                    start_seconds=float(index * 20),
                    end_seconds=float(index * 20) + 8.0,
                    raw_text=f"line {index}",
                    diarization_label=label,
                )
            )
            index += 1
    session.flush()


def _placeholder(session: Session, run: uuid.UUID, name: str, label: str, dim: int) -> Speaker:
    """``name`` auto-enrolled (created) from ``label`` in ``run``."""
    voice = Speaker(display_name=name)
    session.add(voice)
    session.flush()
    rule(session, run, voice, Decision.AUTO_ENROLL, label=label)
    session.add(
        SpeakerEmbedding(
            speaker_id=voice.id,
            embedding=unit(dim),
            embedding_space=SPACE,
            source_pipeline_run_id=run,
            source_diarization_label=label,
        )
    )
    session.flush()
    return voice


def seed(
    session: Session,
    *,
    placeholder_turns: int = 2,
    other_turns: int = 3,
    linked_runs: int = 0,
) -> tuple[uuid.UUID, uuid.UUID, list[uuid.UUID]]:
    """A run: SPEAKER_00 auto-saved as "Voice 7", SPEAKER_01 unresolved.

    "Voice 7" is also linked into ``linked_runs`` other completed runs."""
    run = make_completed_run(session)
    _voices(session, run, {"SPEAKER_00": placeholder_turns, "SPEAKER_01": other_turns})
    voice = _placeholder(session, run, "Voice 7", "SPEAKER_00", 0)
    others = []
    for _ in range(linked_runs):
        other = make_completed_run(session)
        _voices(session, other, {"SPEAKER_00": 1})
        rule(session, other, voice, Decision.AUTO_ENROLL, evidence="linked")
        others.append(other)
    session.commit()
    assert is_placeholder(session, voice)
    return run, voice.id, others


def expected_of(session: Session, run: uuid.UUID, labels: list[str]) -> dict[str, uuid.UUID | None]:
    current = effective_decisions(session, run)
    return {label: (d.id if (d := current.get(label)) else None) for label in labels}


def merge(
    session: Session,
    run: uuid.UUID,
    *,
    name: str = "Alice",
    labels: tuple[str, ...] = ("SPEAKER_00", "SPEAKER_01"),
    nonce: str | None = None,
    confirm: bool = True,
    naming_expected: str | None = None,
    expected: dict[str, uuid.UUID | None] | None = None,
) -> Any:
    if confirm and naming_expected is None:
        plan = plan_merge_naming(session, run, list(labels), name)
        naming_expected = plan.fingerprint if plan is not None else None
    return apply_merge(
        session,
        run_id=run,
        labels=list(labels),
        operator="ben",
        nonce=nonce or uuid.uuid4().hex,
        gates=GATES,
        target_name=name,
        expected=expected if expected is not None else expected_of(session, run, list(labels)),
        windows=WINDOWS,
        naming_expected=naming_expected,
    )


def undo(session: Session, run: uuid.UUID, nonce: str, *, grace: float = 300) -> Any:
    return undo_inline_merge(
        session,
        run_id=run,
        merge_nonce=nonce,
        operator="ben",
        idempotency_key=f"undo:{nonce}",
        grace_seconds=grace,
    )


def embeddings(session: Session, speaker_id: uuid.UUID) -> list[SpeakerEmbedding]:
    return list(
        session.scalars(
            select(SpeakerEmbedding)
            .where(SpeakerEmbedding.speaker_id == speaker_id)
            .order_by(SpeakerEmbedding.created_at, SpeakerEmbedding.id)
        )
    )


def counts(session: Session) -> tuple[int, int, int, int]:
    return (
        session.scalar(select(func.count()).select_from(AdjudicationDecision)) or 0,
        session.scalar(select(func.count()).select_from(SpeakerNameEvent)) or 0,
        session.scalar(select(func.count()).select_from(SpeakerEmbedding)) or 0,
        session.scalar(select(func.count()).select_from(Speaker)) or 0,
    )


def backdate(session: Session, event_id: uuid.UUID) -> None:
    """Move a rename's deadline into the past (the table is append-only)."""
    session.execute(text("ALTER TABLE speaker_name_events DISABLE TRIGGER USER"))
    session.execute(
        text(
            "UPDATE speaker_name_events SET undo_expires_at = now() - interval '1 second'"
            " WHERE id = :id"
        ),
        {"id": event_id},
    )
    session.execute(text("ALTER TABLE speaker_name_events ENABLE TRIGGER USER"))
    session.expire_all()


# ---- the merge -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("placeholder_turns", "other_turns"),
    [(2, 3), (3, 2)],
    ids=["placeholder-not-primary", "placeholder-is-primary"],
)
def test_merge_into_new_name_renames_the_placeholder(
    session_factory: sessionmaker[Session], placeholder_turns: int, other_turns: int
) -> None:
    with session_factory() as s:
        run, voice_id, _ = seed(s, placeholder_turns=placeholder_turns, other_turns=other_turns)
        result = merge(s, run)
        s.commit()

        assert result.survivor_speaker_id == voice_id
        assert result.created_speaker is False
        assert result.renamed_from == "Voice 7" and result.survivor_name == "Alice"
        # The undo toast names it as the recording showed it (#880 review M3).
        assert result.renamed_shown == "Voice 1"
        assert {st.speaker_name for st in label_states(s, run)} == {"Alice"}
        assert sorted(sp.display_name for sp in active_speakers(s)) == ["Alice"]
        rows = embeddings(s, voice_id)
        decisions = effective_decisions(s, run)
        if placeholder_turns < other_turns:
            # The survivor keeps its own voiceprint and gains SPEAKER_01's,
            # sourced from SPEAKER_01's merge ruling.
            assert len(rows) == 2
            assert rows[0].source_adjudication_decision_id is None
            assert rows[0].source_diarization_label == "SPEAKER_00"
            assert rows[1].source_diarization_label == "SPEAKER_01"
            assert rows[1].source_adjudication_decision_id == decisions["SPEAKER_01"].id
            # SPEAKER_01's own centroid: its turns embed along axis 1.
            assert rows[1].embedding_space == SPACE
            assert list(rows[1].embedding) == pytest.approx(unit(1))
            assert decisions["SPEAKER_01"].idempotency_key.startswith("merge:")
        else:
            # The primary is the placeholder's own voice: its centroid is there.
            assert len(rows) == 1
            assert rows[0].source_adjudication_decision_id is None


def test_without_a_placeholder_a_new_speaker_is_created_as_before(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as s:
        run = make_completed_run(s)
        _voices(s, run, {"SPEAKER_00": 2, "SPEAKER_01": 3})
        s.commit()
        assert plan_merge_naming(s, run, ["SPEAKER_00", "SPEAKER_01"], "Alice") is None
        result = merge(s, run)
        s.commit()
        assert result.created_speaker is True and result.renamed_from is None
        assert result.undo_expires_at is None
        assert s.scalar(select(func.count()).select_from(SpeakerNameEvent)) == 0
        rows = embeddings(s, result.survivor_speaker_id)
        assert [r.source_diarization_label for r in rows] == ["SPEAKER_01"]


def test_a_name_already_taken_keeps_the_merge_refusal(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as s:
        run, _, _ = seed(s)
        s.add(Speaker(display_name="Alice"))
        s.commit()
        assert plan_merge_naming(s, run, ["SPEAKER_00", "SPEAKER_01"], "Alice") is None
        with pytest.raises(MergeError, match="already exists"):
            merge(s, run)


def test_two_placeholders_are_refused_and_nothing_is_written(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as s:
        run, _, _ = seed(s)
        _voices(s, run, {"SPEAKER_02": 1})
        _placeholder(s, run, "Voice 9", "SPEAKER_02", 2)
        s.commit()
        before = counts(s)
        labels = ("SPEAKER_00", "SPEAKER_01", "SPEAKER_02")
        with pytest.raises(MergeError, match="Name one of these voices first, then merge"):
            plan_merge_naming(s, run, list(labels), "Alice")
        # Named as the recording shows them (#880 review M3): "Voice 7" and
        # "Voice 9" are their speakers-list names, SPEAKER_00 and SPEAKER_02
        # read "Voice 1" and "Voice 3" here.
        with pytest.raises(MergeError, match="Voice 1 and Voice 3 are each"):
            merge(s, run, labels=labels, confirm=False)
        s.rollback()
        assert counts(s) == before


def test_two_labels_on_one_placeholder_count_once(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as s:
        run, voice_id, _ = seed(s)
        _voices(s, run, {"SPEAKER_02": 1})
        voice = s.get(Speaker, voice_id)
        assert voice is not None
        rule(s, run, voice, Decision.ASSIGN, label="SPEAKER_02")
        s.commit()
        result = merge(s, run, labels=("SPEAKER_00", "SPEAKER_01", "SPEAKER_02"))
        s.commit()
        assert result.survivor_speaker_id == voice_id
        assert {st.speaker_name for st in label_states(s, run)} == {"Alice"}


def test_a_linked_placeholder_needs_the_confirm_and_reaches_its_recordings(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as s:
        run, _, others = seed(s, linked_runs=1)
        plan = plan_merge_naming(s, run, ["SPEAKER_00", "SPEAKER_01"], "Alice")
        assert plan is not None and plan.needs_confirmation
        assert [o.run_id for o in plan.others] == others
        with pytest.raises(NamingConfirmRequired):
            merge(s, run, confirm=False)
        s.rollback()
        result = merge(s, run, naming_expected=plan.fingerprint)
        s.commit()
        assert result.other_recordings == 1
        assert [st.speaker_name for st in label_states(s, others[0])] == ["Alice"]
        event = s.scalars(select(SpeakerNameEvent)).one()
        assert event.undo_expires_at is not None
        window = (event.undo_expires_at - event.created_at).total_seconds()
        assert 3590 < window <= 3600
        assert result.undo_expires_at == event.undo_expires_at


def test_a_placeholder_alone_gets_the_short_window(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as s:
        run, _, _ = seed(s)
        result = merge(s, run)
        s.commit()
        event = s.scalars(select(SpeakerNameEvent)).one()
        assert event.undo_expires_at is not None
        window = (event.undo_expires_at - event.created_at).total_seconds()
        assert 290 < window <= 300
        assert result.other_recordings == 0


def test_drift_between_preview_and_apply_is_refused(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as s:
        run, voice_id, _ = seed(s)
        labels = ["SPEAKER_00", "SPEAKER_01"]
        plan = plan_merge_naming(s, run, labels, "Alice")
        assert plan is not None
        expected = expected_of(s, run, labels)
        # The placeholder is linked into another recording after the preview.
        other = make_completed_run(s)
        _voices(s, other, {"SPEAKER_00": 1})
        voice = s.get(Speaker, voice_id)
        assert voice is not None
        rule(s, other, voice, Decision.AUTO_ENROLL, evidence="linked")
        s.commit()
        before = counts(s)
        with pytest.raises(NamingPlanChanged):
            merge(s, run, naming_expected=plan.fingerprint, expected=expected)
        s.rollback()
        assert counts(s) == before

        # The placeholder is renamed after the preview: no longer one to rename.
        rename_speaker_recorded(
            s,
            voice_id,
            "Bea",
            run_id=None,
            operator="ben",
            user_id=None,
            idempotency_key=uuid.uuid4().hex,
            expected=_person_fingerprint(s, voice_id, "Bea"),
            windows=WINDOWS,
        )
        s.commit()
        before = counts(s)
        with pytest.raises(MergeNamingChanged, match="Preview again") as changed:
            merge(s, run, naming_expected=plan.fingerprint, expected=expected)
        s.rollback()
        assert changed.value.plan is None
        assert counts(s) == before


def _person_fingerprint(s: Session, speaker_id: uuid.UUID, name: str) -> str:
    from voxint.adjudication.naming import plan_rename

    return plan_rename(s, speaker_id, name).fingerprint


def test_replaying_the_apply_writes_nothing_new(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as s:
        run, voice_id, _ = seed(s, linked_runs=1)
        labels = ["SPEAKER_00", "SPEAKER_01"]
        plan = plan_merge_naming(s, run, labels, "Alice")
        assert plan is not None
        expected = expected_of(s, run, labels)
        nonce = uuid.uuid4().hex
        first = merge(s, run, nonce=nonce, naming_expected=plan.fingerprint, expected=expected)
        s.commit()
        after = counts(s)
        again = merge(s, run, nonce=nonce, naming_expected=plan.fingerprint, expected=expected)
        s.commit()
        assert again.is_replay is True and first.is_replay is False
        assert again.survivor_speaker_id == voice_id
        assert again.decision_ids == first.decision_ids
        assert again.renamed_from == "Voice 7"
        # The replay still names the voice as the recording showed it (#880).
        assert again.renamed_shown == first.renamed_shown == "Voice 1"
        assert again.undo_expires_at == first.undo_expires_at
        assert counts(s) == after


def test_a_replay_after_the_undo_writes_nothing(session_factory: sessionmaker[Session]) -> None:
    with session_factory() as s:
        run, voice_id, _ = seed(s)
        labels = ["SPEAKER_00", "SPEAKER_01"]
        plan = plan_merge_naming(s, run, labels, "Alice")
        assert plan is not None
        expected = expected_of(s, run, labels)
        nonce = uuid.uuid4().hex
        merge(s, run, nonce=nonce, naming_expected=plan.fingerprint, expected=expected)
        s.commit()
        undo(s, run, nonce)
        s.commit()
        after = counts(s)
        again = merge(s, run, nonce=nonce, naming_expected=plan.fingerprint, expected=expected)
        s.commit()
        assert again.is_replay is True
        assert counts(s) == after
        assert len(embeddings(s, voice_id)) == 1
        voice = s.get(Speaker, voice_id)
        assert voice is not None and voice.display_name == "Voice 7"
        assert is_placeholder(s, voice)


def test_a_placeholder_reached_by_a_grounded_match_gains_the_primary_centroid(
    session_factory: sessionmaker[Session],
) -> None:
    """The placeholder was created in another recording and matched here: its
    voiceprint holds none of this recording's audio, so the primary's centroid
    is added even when the primary is the placeholder's own voice here."""
    with session_factory() as s:
        origin = make_completed_run(s)
        _voices(s, origin, {"SPEAKER_00": 1})
        voice = _placeholder(s, origin, "Voice 7", "SPEAKER_00", 0)
        run = make_completed_run(s)
        _voices(s, run, {"SPEAKER_00": 3, "SPEAKER_01": 2})
        s.add(
            SpeakerAssignment(
                pipeline_run_id=run,
                diarization_label="SPEAKER_00",
                speaker_id=voice.id,
                method="cosine",
                confidence=0.9,
                grounded=True,
            )
        )
        s.commit()
        states = {st.label: st for st in label_states(s, run)}
        assert states["SPEAKER_00"].resolution is Resolution.GROUNDED_COSINE
        result = merge(s, run)
        s.commit()
        assert result.survivor_speaker_id == voice.id and result.other_recordings == 1
        rows = embeddings(s, voice.id)
        assert len(rows) == 2
        assert rows[1].source_pipeline_run_id == run
        assert rows[1].source_diarization_label == "SPEAKER_00"
        assert rows[1].source_adjudication_decision_id == result.decision_ids["SPEAKER_00"]


# ---- the undo ------------------------------------------------------------------


def test_one_undo_restores_the_placeholder_and_drops_the_added_voiceprint(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as s:
        run, voice_id, others = seed(s, linked_runs=1)
        nonce = uuid.uuid4().hex
        merge(s, run, nonce=nonce)
        s.commit()
        assert len(embeddings(s, voice_id)) == 2

        result = undo(s, run, nonce)
        s.commit()
        assert result.is_replay is False and result.name_undo is not None
        assert result.archived_speaker_ids == []
        voice = s.get(Speaker, voice_id)
        assert voice is not None and voice.display_name == "Voice 7"
        assert is_placeholder(s, voice)
        states = {st.label: st for st in label_states(s, run)}
        assert states["SPEAKER_00"].resolution is Resolution.AUTO_ENROLL
        assert states["SPEAKER_00"].speaker_name == "Voice 7"
        assert states["SPEAKER_01"].resolution is Resolution.UNRESOLVED
        assert [st.speaker_name for st in label_states(s, others[0])] == ["Voice 7"]
        rows = embeddings(s, voice_id)
        assert len(rows) == 1 and rows[0].source_adjudication_decision_id is None
        assert sorted(sp.display_name for sp in active_speakers(s)) == ["Voice 7"]

        after = counts(s)
        replay = undo(s, run, nonce, grace=0)
        s.commit()
        assert replay.is_replay is True
        assert replay.name_undo is not None and replay.name_undo.replay is True
        assert counts(s) == after


def test_the_undo_window_is_the_renames(session_factory: sessionmaker[Session]) -> None:
    with session_factory() as s:
        run, _, _ = seed(s, linked_runs=1)
        nonce = uuid.uuid4().hex
        merge(s, run, nonce=nonce)
        s.commit()
        # The merge's own 300 s would have passed; the rename's hour has not.
        result = undo(s, run, nonce, grace=0)
        s.rollback()
        assert result.is_replay is False

        event = s.scalars(select(SpeakerNameEvent)).one()
        backdate(s, event.id)
        s.commit()
        with pytest.raises(UndoExpiredError):
            undo(s, run, nonce)
        s.rollback()
        voice = s.get(Speaker, event.speaker_id)
        assert voice is not None and voice.display_name == "Alice"


def test_the_rename_alone_cannot_be_undone_while_the_merge_stands(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as s:
        run, voice_id, _ = seed(s)
        merge(s, run)
        s.commit()
        event = s.scalars(select(SpeakerNameEvent)).one()
        with pytest.raises(UndoError, match="Undo the merge instead"):
            undo_naming(
                s,
                event.id,
                operator="ben",
                user_id=None,
                idempotency_key=f"undo:{uuid.uuid4().hex}",
                run_id=run,
                allow_decision=True,
            )
        s.rollback()
        # The command line's shape: no recording, decisions allowed.
        with pytest.raises(UndoError, match="Undo the merge instead"):
            undo_naming(
                s,
                event.id,
                operator="ben",
                user_id=None,
                idempotency_key=f"undo:{uuid.uuid4().hex}",
                run_id=None,
                allow_decision=True,
            )
        s.rollback()
        voice = s.get(Speaker, voice_id)
        assert voice is not None and voice.display_name == "Alice"


def test_past_the_window_the_standalone_undo_says_the_time_passed(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as s:
        run, _, _ = seed(s)
        merge(s, run)
        s.commit()
        event = s.scalars(select(SpeakerNameEvent)).one()
        backdate(s, event.id)
        s.commit()
        with pytest.raises(UndoExpiredError, match="the time to undo has passed"):
            undo_naming(
                s,
                event.id,
                operator="ben",
                user_id=None,
                idempotency_key=f"undo:{uuid.uuid4().hex}",
                run_id=None,
                allow_decision=True,
            )


def test_a_later_ruling_refuses_the_whole_undo(session_factory: sessionmaker[Session]) -> None:
    with session_factory() as s:
        run, voice_id, _ = seed(s)
        nonce = uuid.uuid4().hex
        merge(s, run, nonce=nonce)
        s.commit()
        other = Speaker(display_name="Bob")
        s.add(other)
        s.flush()
        rule(s, run, other, Decision.ASSIGN, label="SPEAKER_01")
        s.commit()
        before = counts(s)
        with pytest.raises(UndoDriftError) as refused:
            undo(s, run, nonce)
        s.rollback()
        # Naming-style copy (#856 review): no label ids, no em dash, and what
        # the operator can still do.
        assert str(refused.value) == (
            "Can't undo: one of the merged voices was changed again in this recording"
            " since. To change the name back, rename Alice on the Speakers page."
        )
        assert counts(s) == before
        voice = s.get(Speaker, voice_id)
        assert voice is not None and voice.display_name == "Alice"


def test_a_closed_window_on_the_merge_half_says_how_to_rename(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as s:
        run, _, _ = seed(s)
        nonce = uuid.uuid4().hex
        merge(s, run, nonce=nonce)
        s.commit()
        backdate(s, s.scalars(select(SpeakerNameEvent)).one().id)
        s.commit()
        with pytest.raises(UndoExpiredError) as refused:
            undo(s, run, nonce)
        s.rollback()
        assert str(refused.value) == (
            "Can't undo: the time to undo has passed. To change the name back,"
            " rename Alice on the Speakers page."
        )


def test_the_rename_hint_names_the_speaker_as_it_is_now(
    session_factory: sessionmaker[Session],
) -> None:
    # Renamed on the Speakers page after the merge: the hint must not send the
    # operator looking for a name that no longer exists (#856 delta review).
    with session_factory() as s:
        run, voice_id, _ = seed(s)
        nonce = uuid.uuid4().hex
        merge(s, run, nonce=nonce)
        s.commit()
        voice = s.get(Speaker, voice_id)
        assert voice is not None
        voice.display_name = "Bea"
        backdate(s, s.scalars(select(SpeakerNameEvent)).one().id)
        s.commit()
        with pytest.raises(UndoExpiredError) as refused:
            undo(s, run, nonce)
        s.rollback()
        assert str(refused.value).endswith("rename Bea on the Speakers page.")


def test_a_refused_rename_undo_leaves_the_merge_standing(
    session_factory: sessionmaker[Session],
) -> None:
    """The naming half refuses after the merge half has written: the caller's
    rollback leaves nothing half undone."""
    with session_factory() as s:
        run, voice_id, _ = seed(s)
        nonce = uuid.uuid4().hex
        merge(s, run, nonce=nonce)
        s.commit()
        rename_speaker_recorded(
            s,
            voice_id,
            "Bea",
            run_id=None,
            operator="ben",
            user_id=None,
            idempotency_key=uuid.uuid4().hex,
            expected=_person_fingerprint(s, voice_id, "Bea"),
            windows=WINDOWS,
        )
        s.commit()
        before = counts(s)
        with pytest.raises(UndoError, match="renamed again"):
            undo(s, run, nonce)
        s.rollback()
        assert counts(s) == before
        assert {st.speaker_name for st in label_states(s, run)} == {"Bea"}
        assert len(embeddings(s, voice_id)) == 2


# ---- the console routes --------------------------------------------------------


@pytest.fixture()
def client(session_factory: sessionmaker[Session], tmp_path: Path) -> Iterator[TestClient]:
    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        voxint_user=CREDS[0],
        voxint_password=CREDS[1],
        media_root=tmp_path,
        review_claim_ttl_seconds=600,
        csrf_secret=_CSRF_KEY,
        console_activity_enabled=True,
    )
    test_client = TestClient(create_app(settings=settings, session_factory=session_factory))
    test_client.auth = CREDS
    seed_onboarded(session_factory)
    yield test_client


JSON = {"accept": "application/json"}


def _preview(client: TestClient, run: uuid.UUID, token: str) -> Any:
    return client.post(
        f"/review/{run}/merge/preview",
        data={
            "rematch_seen": 0,
            "token": token,
            "labels": ["SPEAKER_00", "SPEAKER_01"],
            "target": "new",
            "new_name": "Alice",
        },
        headers=JSON,
    )


def _apply(
    client: TestClient, run: uuid.UUID, token: str, preview: dict[str, Any], **extra: str
) -> Any:
    return client.post(
        f"/review/{run}/merge",
        data={
            "rematch_seen": 0,
            "token": token,
            "nonce": extra.pop("nonce", uuid.uuid4().hex),
            "labels": preview["labels"],
            "expected": json.dumps(preview["expected"]),
            "display_name": preview["speakerName"],
            **extra,
        },
        headers=JSON,
    )


def test_console_preview_confirm_apply_and_one_undo(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    with session_factory() as s:
        run, voice_id, others = seed(s, linked_runs=1)
    token = claim_token(client, run)
    preview = _preview(client, run, token)
    assert preview.status_code == 200, preview.text
    body = preview.json()
    # Each voice's current resolution, which the "Same voice?" toast checks
    # against the suggestion before it merges (#935).
    assert set(body["resolutions"]) == {"SPEAKER_00", "SPEAKER_01"}
    assert all(isinstance(value, str) for value in body["resolutions"].values())
    naming = body["naming"]
    # Naming a saved voice reads "name", not "rename" (#935).
    assert naming["action"] == "name" and naming["oldName"] == "Voice 7"
    assert naming["needsConfirmation"] is True and naming["undoSeconds"] == 3600
    assert [o["runId"] for o in naming["otherRecordings"]] == [str(others[0])]

    unconfirmed = _apply(client, run, token, body)
    assert unconfirmed.status_code == 409
    assert unconfirmed.headers["X-Voxint-Conflict"] == "naming-plan"
    assert unconfirmed.json()["plan"]["fingerprint"] == naming["fingerprint"]

    nonce = uuid.uuid4().hex
    applied = _apply(client, run, token, body, naming_expected=naming["fingerprint"], nonce=nonce)
    assert applied.status_code == 200, applied.text
    payload = applied.json()["undo"]
    assert payload["kind"] == "merge" and payload["mergeNonce"] == nonce
    assert payload["oldName"] == "Voice 7" and payload["speakerName"] == "Alice"
    assert payload["otherRecordings"] == 1
    left = (datetime.fromisoformat(payload["expiresAt"]) - datetime.now(UTC)).total_seconds()
    assert 3500 < left <= 3600

    # A replay is not announced again and offers no second undo.
    replay = _apply(client, run, token, body, naming_expected=naming["fingerprint"], nonce=nonce)
    assert replay.status_code == 200 and replay.json().get("undo") is None
    with session_factory() as s:
        events = s.scalars(
            select(ActivityEvent).where(
                ActivityEvent.pipeline_run_id == run,
                ActivityEvent.kind == ActivityKind.SPEAKER_IDENTIFIED.value,
            )
        ).all()
        assert len(events) == 1 and events[0].occurrence_key.startswith("merge:")

    undone = client.post(
        f"/review/{run}/undo/merge",
        data={
            "token": token,
            "csrf_token": mint_csrf_token(_CSRF_KEY, CSRF_CLAIM),
            "merge_nonce": nonce,
            "nonce": f"undo:{nonce}",
        },
        headers=JSON,
    )
    assert undone.status_code == 200, undone.text
    with session_factory() as s:
        voice = s.get(Speaker, voice_id)
        assert voice is not None and voice.display_name == "Voice 7"
        assert len(embeddings(s, voice_id)) == 1


def test_console_an_unlinked_placeholder_still_needs_the_fingerprint(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    with session_factory() as s:
        run, voice_id, _ = seed(s)
    token = claim_token(client, run)
    body = _preview(client, run, token).json()
    assert body["naming"]["otherRecordings"] == [] and body["naming"]["undoSeconds"] == 300
    with session_factory() as s:
        before = counts(s)
    unconfirmed = _apply(client, run, token, body)
    assert unconfirmed.status_code == 409
    assert unconfirmed.headers["X-Voxint-Conflict"] == "naming-plan"
    assert unconfirmed.json()["plan"]["fingerprint"] == body["naming"]["fingerprint"]
    # No other recording: the refusal does not claim the name changes elsewhere.
    assert unconfirmed.json()["detail"] == "confirm this rename first"
    with session_factory() as s:
        assert counts(s) == before
        voice = s.get(Speaker, voice_id)
        assert voice is not None and voice.display_name == "Voice 7"


def test_console_a_placeholder_renamed_since_the_preview_is_a_naming_conflict(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    with session_factory() as s:
        run, voice_id, _ = seed(s)
    token = claim_token(client, run)
    body = _preview(client, run, token).json()
    with session_factory() as s:
        rename_speaker_recorded(
            s,
            voice_id,
            "Bea",
            run_id=None,
            operator="ben",
            user_id=None,
            idempotency_key=uuid.uuid4().hex,
            expected=_person_fingerprint(s, voice_id, "Bea"),
            windows=WINDOWS,
        )
        s.commit()
        before = counts(s)
    applied = _apply(client, run, token, body, naming_expected=body["naming"]["fingerprint"])
    assert applied.status_code == 409
    assert applied.headers["X-Voxint-Conflict"] == "naming-plan"
    # No rename would happen now: the plan is null, and the island previews again.
    assert applied.json()["plan"] is None
    assert "Preview again" in applied.json()["detail"]
    with session_factory() as s:
        assert counts(s) == before


def test_console_a_refused_naming_half_keeps_everything(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    with session_factory() as s:
        run, voice_id, _ = seed(s)
    token = claim_token(client, run)
    body = _preview(client, run, token).json()
    nonce = uuid.uuid4().hex
    applied = _apply(
        client, run, token, body, naming_expected=body["naming"]["fingerprint"], nonce=nonce
    )
    assert applied.status_code == 200
    with session_factory() as s:
        rename_speaker_recorded(
            s,
            voice_id,
            "Bea",
            run_id=None,
            operator="ben",
            user_id=None,
            idempotency_key=uuid.uuid4().hex,
            expected=_person_fingerprint(s, voice_id, "Bea"),
            windows=WINDOWS,
        )
        s.commit()
        before = counts(s)
    undone = client.post(
        f"/review/{run}/undo/merge",
        data={
            "token": token,
            "csrf_token": mint_csrf_token(_CSRF_KEY, CSRF_CLAIM),
            "merge_nonce": nonce,
            "nonce": f"undo:{nonce}",
        },
        headers=JSON,
    )
    assert undone.status_code == 409
    assert undone.json()["detail"] == "Can't undo: Alice was renamed again since."
    with session_factory() as s:
        assert counts(s) == before
        assert {st.speaker_name for st in label_states(s, run)} == {"Bea"}
        assert len(embeddings(s, voice_id)) == 2


def test_console_two_placeholders_preview_is_refused(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    with session_factory() as s:
        run, _, _ = seed(s)
        _voices(s, run, {"SPEAKER_02": 1})
        _placeholder(s, run, "Voice 9", "SPEAKER_02", 2)
        s.commit()
    token = claim_token(client, run)
    preview = client.post(
        f"/review/{run}/merge/preview",
        data={
            "rematch_seen": 0,
            "token": token,
            "labels": ["SPEAKER_00", "SPEAKER_01", "SPEAKER_02"],
            "target": "new",
            "new_name": "Alice",
        },
        headers=JSON,
    )
    assert preview.status_code == 400
    assert "Name one of these voices first, then merge" in preview.json()["detail"]


def test_console_preview_without_a_placeholder_has_no_naming(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    with session_factory() as s:
        run = make_completed_run(s)
        _voices(s, run, {"SPEAKER_00": 2, "SPEAKER_01": 3})
        s.commit()
    token = claim_token(client, run)
    preview = _preview(client, run, token)
    assert preview.status_code == 200 and preview.json()["naming"] is None
    applied = _apply(client, run, token, preview.json())
    assert applied.status_code == 200
    payload = applied.json()["undo"]
    assert payload["oldName"] is None and payload["otherRecordings"] == 0
    left = (datetime.fromisoformat(payload["expiresAt"]) - datetime.now(UTC)).total_seconds()
    assert 290 < left <= 300


def test_console_preview_counts_only_lines_off_the_renamed_placeholder(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    """#872: renaming the placeholder in place keeps its own lines on the same
    speaker, so only the other voice's lines change speaker."""
    with session_factory() as s:
        run, _voice_id, _ = seed(s, placeholder_turns=2, other_turns=3)
    token = claim_token(client, run)
    preview = _preview(client, run, token)
    assert preview.status_code == 200, preview.text
    body = preview.json()
    assert body["naming"]["action"] == "name"  # a saved voice's naming (#935)
    assert body["linesMoved"] == 3


def test_console_preview_without_a_placeholder_moves_every_line(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    with session_factory() as s:
        run = make_completed_run(s)
        _voices(s, run, {"SPEAKER_00": 2, "SPEAKER_01": 3})
        s.commit()
    token = claim_token(client, run)
    preview = _preview(client, run, token)
    assert preview.status_code == 200, preview.text
    assert preview.json()["linesMoved"] == 5


def test_console_merge_into_the_placeholder_keeps_it_unnamed(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    """#901 "Keep as Voice N": the placeholder as the target assigns the other
    voice to it and names no one. It stays an unnamed auto-saved voice, with
    its one voiceprint, and no speaker is created."""
    with session_factory() as s:
        run, voice_id, _ = seed(s, placeholder_turns=2, other_turns=3)
        speakers_before = s.scalar(select(func.count()).select_from(Speaker))
    token = claim_token(client, run)
    preview = client.post(
        f"/review/{run}/merge/preview",
        data={
            "rematch_seen": 0,
            "token": token,
            "labels": ["SPEAKER_00", "SPEAKER_01"],
            "target": str(voice_id),
        },
        headers=JSON,
    )
    assert preview.status_code == 200, preview.text
    body = preview.json()
    assert body["naming"] is None and body["speakerId"] == str(voice_id)
    # SPEAKER_00's two lines already show the placeholder; SPEAKER_01's three move.
    assert (body["linesMoved"], body["passagesMoved"]) == (3, 0)
    applied = client.post(
        f"/review/{run}/merge",
        data={
            "rematch_seen": 0,
            "token": token,
            "nonce": uuid.uuid4().hex,
            "labels": body["labels"],
            "expected": json.dumps(body["expected"]),
            "speaker_id": str(voice_id),
        },
        headers=JSON,
    )
    assert applied.status_code == 200, applied.text
    with session_factory() as s:
        voice = s.get(Speaker, voice_id)
        assert voice is not None and voice.display_name == "Voice 7"
        assert is_placeholder(s, voice)
        assert {st.speaker_id for st in label_states(s, run)} == {voice_id}
        assert s.scalar(select(func.count()).select_from(Speaker)) == speakers_before
        assert s.scalar(select(func.count()).select_from(SpeakerNameEvent)) == 0
        # Its own voiceprint, plus SPEAKER_01's sample: the merged voice now
        # teaches the target (speaker-matching plan, slice 2), tied to no decision.
        own, learned = embeddings(s, voice_id)
        assert own.source_diarization_label == "SPEAKER_00"
        assert learned.source_diarization_label == "SPEAKER_01"
        assert learned.source_adjudication_decision_id is None
