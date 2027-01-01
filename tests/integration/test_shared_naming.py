"""The shared, undoable naming path against real Postgres.

Covers the service (plans, the confirm fingerprint, rename in place, undo and
every refusal), its side effects (run-asset staleness, the search index's
speaker labels, the voice-number counter, the #846 qualifier), and the console
and Speakers page routes that call it.
"""

import hashlib
import json
import re
import uuid
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select, text
from sqlalchemy.exc import DBAPIError
from sqlalchemy.orm import Session, sessionmaker

from tests.integration.auto_saved import renamed_before_the_reservation
from tests.integration.conftest import seed_onboarded
from tests.integration.test_review_api import _CSRF_KEY, SPACE, claim_token, unit
from tests.integration.test_speaker_enrollment import GATES, add_turn, make_completed_run
from tests.integration.test_speakers_name_cli import cli_db, rule  # noqa: F401
from voxint.adjudication.ledger import record_decision
from voxint.adjudication.naming import (
    NameTakenError,
    NamingConfirmRequired,
    NamingError,
    NamingPlanChanged,
    UndoWindows,
    is_placeholder,
    name_label,
    plan_naming,
    plan_rename,
    rename_speaker_recorded,
    undo_naming,
)
from voxint.adjudication.resolver import Resolution, label_states
from voxint.adjudication.undo import UndoDriftError, UndoError, UndoExpiredError, undo_enrollment
from voxint.adjudication.voice_names import run_voice_names, unnamed_placeholder_ids
from voxint.api.app import create_app
from voxint.api.csrf import CSRF_CLAIM, CSRF_ROSTER_RENAME, mint_csrf_token
from voxint.cli import main
from voxint.config import Settings
from voxint.db.models import (
    TEXT_EMBEDDING_DIM,
    AdjudicationDecision,
    Decision,
    DiarizationTurn,
    MediaItem,
    PipelineRun,
    RunAssetKind,
    RunStatus,
    SegmentEmbedding,
    Speaker,
    SpeakerEmbedding,
    SpeakerNameEvent,
    TranscriptSegment,
)
from voxint.embeddings.onnx_embedder import EMBEDDING_SPACE
from voxint.enrichment.asset_jobs import kinds_needing_generation
from voxint.enrichment.producers.segment_embeddings import load_embedding_source
from voxint.enrichment.run_assets import load_source, record_asset, source_content_hash
from voxint.speakers.auto_enroll import _next_voice_number
from voxint.speakers.roster import archive_speaker, merge_speakers

WINDOWS = UndoWindows(grace_seconds=300, cross_recording_seconds=3600)
NOW = datetime(2026, 12, 1, tzinfo=UTC)


# ---- seeding ----------------------------------------------------------------


def _seed_completed_run(session: Session) -> uuid.UUID:
    """A completed run with two lines (SPEAKER_00 "hello", SPEAKER_01 "hi")."""
    media = MediaItem(source_path=f"incoming/talk-{uuid.uuid4().hex[:8]}.wav")
    session.add(media)
    session.flush()
    run = PipelineRun(media_item_id=media.id, status=RunStatus.COMPLETED.value)
    session.add(run)
    session.flush()
    for index, (label, words) in enumerate([("SPEAKER_00", "hello"), ("SPEAKER_01", "hi")]):
        session.add(
            TranscriptSegment(
                pipeline_run_id=run.id,
                segment_index=index,
                start_seconds=float(index),
                end_seconds=float(index) + 1.0,
                raw_text=words,
                diarization_label=label,
            )
        )
        session.add(
            DiarizationTurn(
                pipeline_run_id=run.id,
                turn_index=index,
                start_seconds=float(index),
                end_seconds=float(index) + 1.0,
                label=label,
                skip_reason="too_short",
            )
        )
    session.flush()
    return run.id


def placeholder_in(
    session: Session, *, name: str = "Voice 7", linked_runs: int = 1
) -> tuple[uuid.UUID, uuid.UUID, list[uuid.UUID]]:
    """A run whose SPEAKER_00 auto-enrollment created ``name``, linked (auto
    enroll "linked") into ``linked_runs`` other completed runs."""
    run = _seed_completed_run(session)
    # What auto-enrollment writes when it saves a voice (migration 0079).
    speaker = Speaker(
        display_name=name,
        is_placeholder=True,
        source_media_id=session.get_one(PipelineRun, run).media_item_id,
        source_label="SPEAKER_00",
    )
    session.add(speaker)
    session.flush()
    rule(session, run, speaker, Decision.AUTO_ENROLL)
    session.add(
        SpeakerEmbedding(
            speaker_id=speaker.id,
            embedding=unit(0),
            embedding_space=SPACE,
            source_pipeline_run_id=run,
            source_diarization_label="SPEAKER_00",
        )
    )
    others = []
    for _ in range(linked_runs):
        other = _seed_completed_run(session)
        rule(session, other, speaker, Decision.AUTO_ENROLL, evidence="linked")
        others.append(other)
    session.commit()
    return run, speaker.id, others


def name(
    session: Session,
    run: uuid.UUID,
    new_name: str,
    *,
    label: str = "SPEAKER_00",
    expected: str | None = None,
    existing: str = "refuse",
    nonce: str | None = None,
) -> Any:
    return name_label(
        session,
        run,
        label,
        new_name,
        operator="ben",
        user_id=None,
        idempotency_key=nonce or uuid.uuid4().hex,
        existing=existing,  # type: ignore[arg-type]
        expected=expected,
        gates=GATES,
        windows=WINDOWS,
        activity_enabled=False,
    )


def confirmed(session: Session, run: uuid.UUID, new_name: str, **kwargs: Any) -> Any:
    plan = plan_naming(session, run, "SPEAKER_00", new_name, existing="refuse")
    return name(session, run, new_name, expected=plan.fingerprint, **kwargs)


def undo(session: Session, event_id: uuid.UUID, *, run_id: uuid.UUID | None = None) -> Any:
    return undo_naming(
        session,
        event_id,
        operator="ben",
        user_id=None,
        idempotency_key=f"undo:{uuid.uuid4().hex}",
        run_id=run_id,
        allow_decision=True,
    )


def backdate(session: Session, event_id: uuid.UUID, seconds: int) -> None:
    """Move an event's window into the past (the table is append-only, so the
    test disables its trigger for this one write)."""
    session.execute(text("ALTER TABLE speaker_name_events DISABLE TRIGGER USER"))
    session.execute(
        text(
            "UPDATE speaker_name_events SET undo_expires_at = now() - make_interval(secs => :s)"
            " WHERE id = :id"
        ),
        {"s": seconds, "id": event_id},
    )
    session.execute(text("ALTER TABLE speaker_name_events ENABLE TRIGGER USER"))


# ---- plans -------------------------------------------------------------------


def rename_target(session: Session, run: uuid.UUID) -> uuid.UUID | None:
    return plan_naming(session, run, "SPEAKER_00", "Priya", existing="refuse").speaker_id


def test_plan_branches(session_factory: sessionmaker[Session]) -> None:
    with session_factory() as s:
        run, placeholder, others = placeholder_in(s, linked_runs=2)
        assert rename_target(s, run) == placeholder
        sam = Speaker(display_name="Sam")
        gone = Speaker(display_name="Gone", deleted_at=NOW)
        s.add_all([sam, gone])
        s.commit()
        rename = plan_naming(s, run, "SPEAKER_00", " Priya ", existing="refuse")
        assert rename.action == "rename" and rename.placeholder and rename.needs_confirmation
        assert rename.name == "Priya" and rename.old_name == "Voice 7"
        assert {o.run_id for o in rename.others} == set(others)
        assert all(o.title.startswith("talk-") for o in rename.others)
        assert all(o.href.startswith("/media/") for o in rename.others)
        assert plan_naming(s, run, "SPEAKER_01", "Priya", existing="refuse").action == "enroll"
        assert plan_naming(s, run, "SPEAKER_01", "Sam", existing="assign").action == "assign"
        with pytest.raises(NameTakenError) as taken:
            plan_naming(s, run, "SPEAKER_01", "sam".title(), existing="refuse")
        assert taken.value.speaker_id == sam.id and "choose Sam in the list" in str(taken.value)
        with pytest.raises(NamingError, match="archived"):
            plan_naming(s, run, "SPEAKER_01", "Gone", existing="assign")
        assert plan_naming(s, run, "SPEAKER_00", "Voice 7", existing="refuse").action == "noop"
        with pytest.raises(NamingError, match="no voice"):
            plan_naming(s, run, "SPEAKER_09", "Priya", existing="refuse")
        # Reads only.
        assert s.scalar(select(func.count()).select_from(SpeakerNameEvent)) == 0


def test_placeholder_rename_needs_the_confirmed_plan(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as s:
        run, placeholder, others = placeholder_in(s)
        with pytest.raises(NamingConfirmRequired) as needed:
            name(s, run, "Priya")
        s.rollback()
        assert needed.value.plan.others[0].run_id == others[0]
        outcome = confirmed(s, run, "Priya")
        s.commit()
        assert outcome.renamed and outcome.speaker_id == placeholder
        # One identity, its original centroid, no new embedding.
        assert s.scalar(select(func.count()).select_from(Speaker)) == 1
        embeddings = list(s.scalars(select(SpeakerEmbedding)))
        assert [e.speaker_id for e in embeddings] == [placeholder]
        state = next(x for x in label_states(s, run) if x.label == "SPEAKER_00")
        assert state.resolution is Resolution.HUMAN_ASSIGN and state.speaker_name == "Priya"
        other_state = next(x for x in label_states(s, others[0]) if x.label == "SPEAKER_00")
        assert other_state.speaker_name == "Priya"
        event = s.get(SpeakerNameEvent, outcome.event_id)
        assert event is not None and event.decision_id == outcome.decision_id
        assert event.placeholder and event.affected_run_ids == [str(others[0])]
        assert event.old_name == "Voice 7" and event.new_name == "Priya"
        # Other recordings reached: the long window.
        assert event.undo_expires_at is not None
        left = event.undo_expires_at - datetime.now(UTC)
        assert timedelta(minutes=55) < left <= timedelta(hours=1)
        assert not is_placeholder(s, s.get(Speaker, placeholder))  # type: ignore[arg-type]


def test_a_placeholder_alone_gets_the_short_window(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as s:
        run, _placeholder, _ = placeholder_in(s, linked_runs=0)
        outcome = confirmed(s, run, "Priya")
        left = outcome.undo_expires_at - datetime.now(UTC)
        assert timedelta(minutes=4) < left <= timedelta(minutes=5)


@pytest.mark.parametrize("drift", ["name", "other_run", "ruling", "enroll_ruled"])
def test_any_change_to_the_confirmed_plan_is_refused(
    session_factory: sessionmaker[Session], drift: str
) -> None:
    with session_factory() as s:
        run, placeholder, _others = placeholder_in(s)
        label = "SPEAKER_01" if drift == "enroll_ruled" else "SPEAKER_00"
        plan = plan_naming(s, run, label, "Priya", existing="refuse")
        new_name = "Priyanka" if drift == "name" else "Priya"
        if drift == "other_run":
            extra = _seed_completed_run(s)
            rule(s, extra, s.get(Speaker, placeholder))  # type: ignore[arg-type]
        if drift == "ruling":
            record_decision(
                s, pipeline_run_id=run, diarization_label="SPEAKER_00",
                decision=Decision.ASSIGN, speaker_id=placeholder, operator="ben",
                idempotency_key=uuid.uuid4().hex,
            )
        if drift == "enroll_ruled":
            record_decision(
                s, pipeline_run_id=run, diarization_label="SPEAKER_01",
                decision=Decision.EXCLUDE, operator="ben", idempotency_key=uuid.uuid4().hex,
            )
        s.commit()
        before = s.scalar(select(func.count()).select_from(AdjudicationDecision))
        with pytest.raises(NamingPlanChanged) as changed:
            name(s, run, new_name, label=label, expected=plan.fingerprint)
        s.rollback()
        assert changed.value.plan.fingerprint != plan.fingerprint
        assert s.scalar(select(func.count()).select_from(AdjudicationDecision)) == before
        assert s.get(Speaker, placeholder).display_name == "Voice 7"  # type: ignore[union-attr]


def test_replay_returns_the_original_rename(session_factory: sessionmaker[Session]) -> None:
    with session_factory() as s:
        run, _placeholder, _ = placeholder_in(s)
        first = confirmed(s, run, "Priya", nonce="nonce-replay-1")
        s.commit()
        again = name(s, run, "Priya", nonce="nonce-replay-1", expected="stale")
        assert again.replay and again.event_id == first.event_id
        assert s.scalar(select(func.count()).select_from(SpeakerNameEvent)) == 1


# ---- undo ---------------------------------------------------------------------


def test_undo_restores_name_ruling_placeholder_and_hashes(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as s:
        run, placeholder, others = placeholder_in(s)
        hashes = {r: source_content_hash(load_source(s, r)) for r in (run, *others)}
        outcome = confirmed(s, run, "Priya")
        s.commit()
        assert all(source_content_hash(load_source(s, r)) != h for r, h in hashes.items())
        result = undo(s, outcome.event_id, run_id=run)
        s.commit()
        assert result.restored_name == "Voice 7" and not result.replay
        speaker = s.get(Speaker, placeholder)
        assert speaker is not None and speaker.display_name == "Voice 7"
        assert is_placeholder(s, speaker)
        state = next(x for x in label_states(s, run) if x.label == "SPEAKER_00")
        assert state.resolution is Resolution.AUTO_ENROLL
        assert {r: source_content_hash(load_source(s, r)) for r in hashes} == hashes
        # A retried undo replays, even after the window.
        backdate(s, outcome.event_id, 10)
        s.commit()
        assert undo(s, outcome.event_id).replay


def test_naming_clears_the_stored_placeholder_flag_and_undo_sets_it(
    session_factory: sessionmaker[Session],
) -> None:
    """#935: the flag is written where the state changes. Naming a saved voice
    from its recording clears it; undoing that naming sets it again."""
    with session_factory() as s:
        run, placeholder, _others = placeholder_in(s)
        outcome = confirmed(s, run, "Priya")
        s.commit()
        assert s.get_one(Speaker, placeholder).is_placeholder is False
        undo(s, outcome.event_id, run_id=run)
        s.commit()
        assert s.get_one(Speaker, placeholder).is_placeholder is True


def test_person_rename_of_a_placeholder_writes_the_flag_too(
    session_factory: sessionmaker[Session],
) -> None:
    """The Speakers page names a saved voice through the same writer."""
    with session_factory() as s:
        _run, placeholder, _others = placeholder_in(s)
        plan = plan_rename(s, placeholder, "Priya", run_id=None)
        outcome = rename_speaker_recorded(
            s, placeholder, "Priya", run_id=None, operator="ben", user_id=None,
            idempotency_key=uuid.uuid4().hex, expected=plan.fingerprint, windows=WINDOWS,
        )
        s.commit()
        assert s.get_one(Speaker, placeholder).is_placeholder is False
        undo(s, outcome.event_id)
        s.commit()
        assert s.get_one(Speaker, placeholder).is_placeholder is True


def test_renaming_a_person_never_makes_a_placeholder(
    session_factory: sessionmaker[Session],
) -> None:
    """A person's rename and its undo leave the flag false."""
    with session_factory() as s:
        run = _seed_completed_run(s)
        sam = Speaker(display_name="Sam")
        s.add(sam)
        s.flush()
        rule(s, run, sam)
        s.commit()
        outcome = rename_speaker_recorded(
            s, sam.id, "Sam Lee", run_id=run, operator="ben", user_id=None,
            idempotency_key=uuid.uuid4().hex, expected=None, windows=WINDOWS,
        )
        s.commit()
        undo(s, outcome.event_id, run_id=run)
        s.commit()
        assert s.get_one(Speaker, sam.id).is_placeholder is False


def test_the_stored_flag_is_the_placeholder_rule(
    session_factory: sessionmaker[Session],
) -> None:
    """Readers go by the stored flag, not by the creating ruling or the
    rename history: the audit's voice renamed back to its "Voice N" (flag
    backfilled true) reads unnamed, and a "Voice N" auto-enrollment created
    whose flag is false reads as named."""
    with session_factory() as s:
        run, placeholder, _others = placeholder_in(s)
        outcome = confirmed(s, run, "Priya")
        s.commit()
        # History as 0079 found it: renamed, then renamed back by hand.
        renamed_before_the_reservation(s, placeholder, "Voice 7")
        s.execute(
            text("UPDATE speakers SET is_placeholder = true WHERE id = :id"),
            {"id": placeholder},
        )
        s.commit()
        assert outcome.event_id is not None
        restored = s.get_one(Speaker, placeholder)
        assert restored.display_name == "Voice 7"
        assert is_placeholder(s, restored)
        assert unnamed_placeholder_ids(s, [placeholder]) == {placeholder}
        state = next(x for x in label_states(s, run) if x.label == "SPEAKER_00")
        # In its own recording it shows its label's number, as unnamed voices do.
        assert run_voice_names(s, run).label(state, "SPEAKER_00") == "Voice 1"

        other_run, other, _ = placeholder_in(s, name="Voice 8", linked_runs=0)
        s.execute(
            text("UPDATE speakers SET is_placeholder = false WHERE id = :id"), {"id": other}
        )
        s.commit()
        assert not is_placeholder(s, s.get_one(Speaker, other))
        assert unnamed_placeholder_ids(s, [other]) == frozenset()
        state = next(x for x in label_states(s, other_run) if x.label == "SPEAKER_00")
        assert run_voice_names(s, other_run).label(state, "SPEAKER_00") == "Voice 8"


def test_summary_made_after_the_rename_stays_stale_after_undo(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as s:
        run, _placeholder, _ = placeholder_in(s, linked_runs=0)
        outcome = confirmed(s, run, "Priya")
        s.commit()
        record_asset(
            s,
            source=load_source(s, run),
            kind=RunAssetKind.SUMMARY,
            payload={"summary": "Priya talks."},
            payload_schema_version=1,
            producer="run_assets.llm",
            producer_version="2",
            model="test-model",
            idempotency_key="k-sum-after-rename",
            started_at=NOW,
            completed_at=NOW + timedelta(seconds=1),
        )
        s.commit()
        assert RunAssetKind.SUMMARY not in kinds_needing_generation(s, run)
        undo(s, outcome.event_id, run_id=run)
        s.commit()
        assert RunAssetKind.SUMMARY in kinds_needing_generation(s, run)


@pytest.mark.parametrize(
    "drift,message",
    [
        ("renamed", "renamed again since"),
        ("aba", "renamed again since"),
        ("old_name_taken", "another voice is now called Voice 7"),
        ("reruled", "changed again in this recording"),
        ("used", "this name has been used since"),
        ("merged_into", "this name has been used since"),
        ("archived", "merged or archived since"),
        ("expired", "time to undo has passed"),
    ],
)
def test_undo_refusals(session_factory: sessionmaker[Session], drift: str, message: str) -> None:
    with session_factory() as s:
        run, placeholder, others = placeholder_in(s)
        outcome = confirmed(s, run, "Priya")
        s.commit()
        if drift in ("renamed", "aba"):
            later = rename_speaker_recorded(
                s, placeholder, "Sam", run_id=None, operator="ben", user_id=None,
                idempotency_key=uuid.uuid4().hex, expected=None, windows=WINDOWS,
            )
            if drift == "aba":
                undo(s, later.event_id)
                rename_speaker_recorded(
                    s, placeholder, "Sam", run_id=None, operator="ben", user_id=None,
                    idempotency_key=uuid.uuid4().hex, expected=None, windows=WINDOWS,
                )
                rename_speaker_recorded(
                    s, placeholder, "Priya", run_id=None, operator="ben", user_id=None,
                    idempotency_key=uuid.uuid4().hex, expected=None, windows=WINDOWS,
                )
        elif drift == "old_name_taken":
            s.add(Speaker(display_name="Voice 7"))
        elif drift == "reruled":
            record_decision(
                s, pipeline_run_id=run, diarization_label="SPEAKER_00",
                decision=Decision.UNKNOWN, operator="ben", idempotency_key=uuid.uuid4().hex,
            )
        elif drift == "used":
            rule(s, others[0], s.get(Speaker, placeholder), label="SPEAKER_01")  # type: ignore[arg-type]
        elif drift == "merged_into":
            alias = Speaker(display_name="Pri")
            s.add(alias)
            s.flush()
            merge_speakers(s, alias.id, placeholder)
        elif drift == "archived":
            archive_speaker(s, placeholder)
        elif drift == "expired":
            backdate(s, outcome.event_id, 1)
        s.commit()
        error = UndoExpiredError if drift == "expired" else UndoDriftError
        with pytest.raises(error, match=message):
            undo(s, outcome.event_id, run_id=run)
        s.rollback()
        assert s.scalar(
            select(func.count()).select_from(SpeakerNameEvent).where(
                SpeakerNameEvent.voids_event_id == outcome.event_id
            )
        ) == 0


def test_undo_scope(session_factory: sessionmaker[Session]) -> None:
    with session_factory() as s:
        run, _placeholder, others = placeholder_in(s)
        outcome = confirmed(s, run, "Priya")
        s.commit()
        with pytest.raises(UndoError, match="another recording"):
            undo(s, outcome.event_id, run_id=others[0])
        with pytest.raises(UndoError, match="from the recording"):
            undo_naming(
                s, outcome.event_id, operator="ben", user_id=None,
                idempotency_key=uuid.uuid4().hex, run_id=None, allow_decision=False,
            )
        with pytest.raises(UndoError, match="no such rename"):
            undo(s, uuid.uuid4())


def test_person_rename_needs_no_confirm_and_undoes(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as s:
        run = _seed_completed_run(s)
        sam = Speaker(display_name="Sam")
        s.add(sam)
        s.flush()
        rule(s, run, sam)
        other = _seed_completed_run(s)
        rule(s, other, sam)
        s.commit()
        plan = plan_rename(s, sam.id, "Sam Lee", run_id=run)
        assert plan.action == "rename" and not plan.needs_confirmation
        assert [o.run_id for o in plan.others] == [other]
        outcome = rename_speaker_recorded(
            s, sam.id, "Sam Lee", run_id=run, operator="ben", user_id=None,
            idempotency_key=uuid.uuid4().hex, expected=None, windows=WINDOWS,
        )
        s.commit()
        left = outcome.undo_expires_at - datetime.now(UTC)
        assert left <= timedelta(minutes=5)
        undo(s, outcome.event_id, run_id=run)
        s.commit()
        assert s.get(Speaker, sam.id).display_name == "Sam"  # type: ignore[union-attr]
        # Collisions keep the roster's wording.
        s.add(Speaker(display_name="Alex"))
        s.commit()
        with pytest.raises(NamingError, match="already exists"):
            plan_rename(s, sam.id, "Alex")


def test_enroll_undo_now_has_a_window(session_factory: sessionmaker[Session]) -> None:
    with session_factory() as s:
        run = make_completed_run(s)
        add_turn(s, run, 0, "SPEAKER_00")
        s.commit()
        outcome = name(s, run, "Priya")
        s.commit()
        assert outcome.plan.action == "enroll"
        s.execute(text("ALTER TABLE adjudication_decisions DISABLE TRIGGER USER"))
        s.execute(
            text("UPDATE adjudication_decisions SET created_at = now() - interval '10 minutes'")
        )
        s.execute(text("ALTER TABLE adjudication_decisions ENABLE TRIGGER USER"))
        s.commit()
        with pytest.raises(UndoExpiredError):
            undo_enrollment(
                s, run_id=run, decision_id=outcome.decision_id, operator="ben",
                idempotency_key=uuid.uuid4().hex, grace_seconds=300,
            )


# ---- side effects -----------------------------------------------------------


def test_placeholder_numbers_are_never_reused(session_factory: sessionmaker[Session]) -> None:
    with session_factory() as s:
        run, _placeholder, _ = placeholder_in(s, name="Voice 7", linked_runs=0)
        assert _next_voice_number(s) == 8
        confirmed(s, run, "Priya")
        s.commit()
        # Voice 7 and Voice 8 are retired: the next is 9, not MAX(name)+1 = 1.
        assert _next_voice_number(s) == 9
        s.add(Speaker(display_name="Voice 40"))
        s.flush()
        assert _next_voice_number(s) == 41


def _index_run(s: Session, run: uuid.UUID) -> None:
    source = load_embedding_source(s, run)
    for index, para in enumerate(source.paragraphs):
        s.add(
            SegmentEmbedding(
                pipeline_run_id=run,
                embedding_space=EMBEDDING_SPACE,
                generation=1,
                chunk_index=index,
                start_seconds=para.start_seconds,
                end_seconds=para.end_seconds,
                speaker_label=para.speaker or None,
                text_rendering=para.text_rendering,
                chunk_text=para.text,
                content_hash=hashlib.sha256(para.text.encode()).hexdigest(),
                embedding=[1.0] + [0.0] * (TEXT_EMBEDDING_DIM - 1),
            )
        )
    s.flush()


def _labels(s: Session, run: uuid.UUID) -> list[str | None]:
    return list(
        s.scalars(
            select(SegmentEmbedding.speaker_label)
            .where(SegmentEmbedding.pipeline_run_id == run)
            .order_by(SegmentEmbedding.chunk_index)
        )
    )


def _three_voice_run(s: Session, speaker: Speaker, *, created: bool) -> uuid.UUID:
    """Lines by SPEAKER_00 (the placeholder), SPEAKER_02, then SPEAKER_01, so
    no two neighbouring lines share a name before or after the rename."""
    run = make_completed_run(s)
    for index, (label, words) in enumerate(
        [("SPEAKER_00", "hello"), ("SPEAKER_02", "middle"), ("SPEAKER_01", "hi")]
    ):
        s.add(
            TranscriptSegment(
                pipeline_run_id=run,
                segment_index=index,
                start_seconds=float(index),
                end_seconds=float(index) + 1.0,
                raw_text=words,
                diarization_label=label,
            )
        )
        s.add(
            DiarizationTurn(
                pipeline_run_id=run,
                turn_index=index,
                start_seconds=float(index),
                end_seconds=float(index) + 1.0,
                label=label,
                skip_reason="too_short",
            )
        )
    rule(s, run, speaker, Decision.AUTO_ENROLL, evidence="created" if created else "linked")
    s.flush()
    return run


def test_search_index_labels_follow_rename_and_undo(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as s:
        speaker = Speaker(display_name="Voice 2", is_placeholder=True)
        s.add(speaker)
        s.flush()
        run = _three_voice_run(s, speaker, created=True)
        other = _three_voice_run(s, speaker, created=False)
        _index_run(s, run)
        _index_run(s, other)
        s.commit()
        # #880: the unnamed auto-saved "Voice 2" reads as its own label,
        # "Voice 1", so it no longer clashes with SPEAKER_01's "Voice 2".
        assert _labels(s, run) == ["Voice 1", "Voice 3", "Voice 2"]
        outcome = confirmed(s, run, "Priya")
        s.commit()
        # Only the renamed voice's chunk changes; the namesake keeps its label.
        assert _labels(s, run) == ["Priya", "Voice 3", "Voice 2"]
        assert _labels(s, other) == ["Priya", "Voice 3", "Voice 2"]
        undo(s, outcome.event_id, run_id=run)
        s.commit()
        # Unnamed again, the saved voice reads as its own label once more.
        assert _labels(s, run) == ["Voice 1", "Voice 3", "Voice 2"]
        assert _labels(s, other) == ["Voice 1", "Voice 3", "Voice 2"]


def test_regrouped_paragraphs_are_left_for_the_next_rebuild(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as s:
        # SPEAKER_00 (placeholder "Voice 2") and SPEAKER_01 (unnamed, "Voice 2")
        # are neighbours. An index built before #846 merged them into one
        # "Voice 2" paragraph; the transcript now reads two, so the chunk maps
        # to no paragraph and the rename leaves it for the next rebuild.
        run, _placeholder, _ = placeholder_in(s, name="Voice 2", linked_runs=0)
        s.add(
            SegmentEmbedding(
                pipeline_run_id=run,
                embedding_space=EMBEDDING_SPACE,
                generation=1,
                chunk_index=0,
                start_seconds=0.0,
                end_seconds=2.0,
                speaker_label="Voice 2",
                text_rendering="raw",
                chunk_text="hello hi",
                content_hash=hashlib.sha256(b"hello hi").hexdigest(),
                embedding=[1.0] + [0.0] * (TEXT_EMBEDDING_DIM - 1),
            )
        )
        s.commit()
        assert _labels(s, run) == ["Voice 2"]
        confirmed(s, run, "Priya")
        s.commit()
        assert _labels(s, run) == ["Voice 2"]


def test_a_stale_index_is_left_for_the_next_rebuild(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as s:
        run, _placeholder, _ = placeholder_in(s, linked_runs=0)
        _index_run(s, run)
        s.execute(
            text("UPDATE segment_embeddings SET speaker_label = 'Somebody' WHERE chunk_index = 0")
        )
        s.commit()
        confirmed(s, run, "Priya")
        s.commit()
        assert _labels(s, run) == ["Somebody", "Voice 2"]


def test_a_saved_voice_on_its_own_label_needs_no_qualifier(
    session_factory: sessionmaker[Session],
) -> None:
    """#880: the unnamed auto-saved "Voice 2" shows its own label, "Voice 1",
    so it never reads like the unnamed SPEAKER_01's "Voice 2". Named, it
    shows the name."""
    with session_factory() as s:
        run, _placeholder, _ = placeholder_in(s, name="Voice 2", linked_runs=0)
        names = run_voice_names(s, run)
        states = label_states(s, run)
        assert names.qualifiers == {}
        assert {st.label: names.label(st, st.label) for st in states} == {
            "SPEAKER_00": "Voice 1",
            "SPEAKER_01": "Voice 2",
        }
        assert {st.label: names.saved_as(st) for st in states} == {
            "SPEAKER_00": "Voice 2",
            "SPEAKER_01": None,
        }
        confirmed(s, run, "Priya")
        s.commit()
        names = run_voice_names(s, run)
        states = label_states(s, run)
        assert names.qualifiers == {}
        assert {st.label: names.label(st, st.label) for st in states} == {
            "SPEAKER_00": "Priya",
            "SPEAKER_01": "Voice 2",
        }
        assert {names.saved_as(st) for st in states} == {None}


def test_name_events_are_append_only(session_factory: sessionmaker[Session]) -> None:
    with session_factory() as s:
        run, _placeholder, _ = placeholder_in(s, linked_runs=0)
        outcome = confirmed(s, run, "Priya")
        s.commit()
        for statement in (
            "UPDATE speaker_name_events SET new_name = 'X'",
            "DELETE FROM speaker_name_events",
        ):
            with pytest.raises(DBAPIError, match="append-only"):
                s.execute(text(statement))
            s.rollback()
        assert s.get(SpeakerNameEvent, outcome.event_id) is not None


# ---- CLI --------------------------------------------------------------------


def person_called_voice_2(s: Session) -> uuid.UUID:
    """A run whose SPEAKER_00 is a person someone called "Voice 2", next to
    the unnamed SPEAKER_01's own "Voice 2". (An unnamed auto-saved "Voice 2"
    would show its own label instead, #880, so it would not clash.)"""
    run = _seed_completed_run(s)
    person = Speaker(display_name="Voice 2")
    s.add(person)
    s.flush()
    rule(s, run, person, Decision.ASSIGN)
    s.commit()
    return run


def case_twins(s: Session) -> uuid.UUID:
    """A run whose two voices are people named "Priya" and "priya": shown
    names that differ only in case, which the qualifier leaves alone (#846)."""
    run = _seed_completed_run(s)
    upper, lower = Speaker(display_name="Priya"), Speaker(display_name="priya")
    s.add_all([upper, lower])
    s.flush()
    rule(s, run, upper, Decision.ASSIGN)
    rule(s, run, lower, Decision.ASSIGN, label="SPEAKER_01")
    s.commit()
    return run


def test_cli_refuses_casefold_ambiguity_even_everywhere(
    session_factory: sessionmaker[Session], capsys: pytest.CaptureFixture[str]
) -> None:
    with session_factory() as s:
        run = person_called_voice_2(s)
    for voice in ("Voice 2", "voice 2"):
        assert main(["speakers", "name", str(run), voice, "Priya", "--everywhere"]) == 2
        out = capsys.readouterr().out
        # #846: the list shows each voice as the console does.
        assert "ambiguous" in out and 'SPEAKER_00 "Voice 2 (saved voice)"' in out
        assert 'SPEAKER_01 "Voice 2"' in out


def test_cli_refuses_case_twins_in_any_case(
    session_factory: sessionmaker[Session], capsys: pytest.CaptureFixture[str]
) -> None:
    # Two shown names that differ only in case get no qualifier and stay
    # ambiguous, in any case typed.
    with session_factory() as s:
        run = case_twins(s)
    for voice in ("Priya", "priya", "PRIYA"):
        assert main(["speakers", "name", str(run), voice, "Sam", "--everywhere"]) == 2
        out = capsys.readouterr().out
        assert "ambiguous" in out and 'SPEAKER_00 "Priya"' in out
        assert 'SPEAKER_01 "priya"' in out


def test_cli_json_plan_then_everywhere_then_undo(
    session_factory: sessionmaker[Session], capsys: pytest.CaptureFixture[str]
) -> None:
    with session_factory() as s:
        run, placeholder, others = placeholder_in(s)
    assert main(["speakers", "name", str(run), "SPEAKER_00", "Priya", "--json"]) == 2
    refused = json.loads(capsys.readouterr().out)
    assert refused["applied"] is False
    assert refused["plan"]["otherRecordings"][0]["runId"] == str(others[0])
    assert main(["speakers", "name", str(run), "SPEAKER_00", "Priya", "--everywhere"]) == 0
    out = capsys.readouterr().out
    match = re.search(r"voxint speakers undo-name ([0-9a-f-]{36})", out)
    assert match and 'renamed "Voice 7" -> "Priya"' in out
    assert main(["speakers", "undo-name", match.group(1)]) == 0
    assert '"Priya" is "Voice 7" again' in capsys.readouterr().out
    assert main(["speakers", "undo-name", match.group(1)]) == 0
    assert "already undone" in capsys.readouterr().out
    with session_factory() as s:
        assert s.get(Speaker, placeholder).display_name == "Voice 7"  # type: ignore[union-attr]


# ---- routes -----------------------------------------------------------------

CREDS = ("reviewer", "s3cret")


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


def _form(token: str, **fields: str) -> dict[str, str]:
    return {
        "token": token,
        "csrf_token": mint_csrf_token(_CSRF_KEY, CSRF_CLAIM),
        "nonce": uuid.uuid4().hex,
        "rematch_seen": "0",
        **fields,
    }


def test_console_name_route_confirm_apply_and_undo(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    with session_factory() as s:
        run, placeholder, others = placeholder_in(s)
    token = claim_token(client, run)
    json_headers = {"accept": "application/json"}
    plan = client.get(
        f"/review/{run}/labels/SPEAKER_00/name-plan",
        params={"rematch_seen": 0, "token": token, "display_name": "Priya"},
    )
    assert plan.status_code == 200 and plan.json()["needsConfirmation"] is True
    assert plan.json()["otherRecordings"][0]["runId"] == str(others[0])
    # Who the voice resolves to as planned, so the editor can check it is
    # still the voice it offered the naming for.
    assert plan.json()["currentSpeakerId"] == str(placeholder)
    unconfirmed = client.post(
        f"/review/{run}/labels/SPEAKER_00/name",
        data=_form(token, display_name="Priya"),
        headers=json_headers,
    )
    assert unconfirmed.status_code == 409
    assert unconfirmed.headers["X-Voxint-Conflict"] == "naming-plan"
    assert unconfirmed.json()["plan"]["fingerprint"] == plan.json()["fingerprint"]
    applied = client.post(
        f"/review/{run}/labels/SPEAKER_00/name",
        data=_form(token, display_name="Priya", expected=plan.json()["fingerprint"]),
        headers=json_headers,
    )
    assert applied.status_code == 200
    undo_payload = applied.json()["undo"]
    assert undo_payload["kind"] == "name" and undo_payload["otherRecordings"] == 1
    assert undo_payload["oldName"] == "Voice 7" and undo_payload["speakerName"] == "Priya"
    undone = client.post(
        f"/review/{run}/undo/name",
        data=_form(token, event_id=undo_payload["eventId"]),
        headers=json_headers,
    )
    assert undone.status_code == 200
    with session_factory() as s:
        assert s.get(Speaker, placeholder).display_name == "Voice 7"  # type: ignore[union-attr]


def test_console_refused_undo_says_why(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    with session_factory() as s:
        run, placeholder, others = placeholder_in(s)
        outcome = confirmed(s, run, "Priya")
        s.commit()
        rule(s, others[0], s.get(Speaker, placeholder), label="SPEAKER_01")  # type: ignore[arg-type]
        s.commit()
    token = claim_token(client, run)
    refused = client.post(
        f"/review/{run}/undo/name",
        data=_form(token, event_id=str(outcome.event_id)),
        headers={"accept": "application/json"},
    )
    assert refused.status_code == 409
    assert "this name has been used since" in refused.json()["detail"]
    assert "X-Voxint-Conflict" not in refused.headers


def test_card_create_on_a_namesake_is_refused_with_the_picker_hint(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    with session_factory() as s:
        run, _placeholder, _ = placeholder_in(s, linked_runs=0)
        sam = Speaker(display_name="Sam")
        s.add(sam)
        s.commit()
    token = claim_token(client, run)
    resp = client.post(
        f"/review/{run}/labels/SPEAKER_01/name",
        data=_form(token, display_name="Sam"),
        headers={"accept": "application/json"},
    )
    assert resp.status_code == 400
    assert resp.json()["nameTaken"] == {"speakerId": str(sam.id), "name": "Sam"}


def test_popover_person_rename_route(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    with session_factory() as s:
        run = _seed_completed_run(s)
        sam = Speaker(display_name="Sam")
        s.add(sam)
        s.flush()
        rule(s, run, sam)
        s.commit()
    token = claim_token(client, run)
    plan = client.get(
        f"/review/{run}/speakers/{sam.id}/rename-plan",
        params={"rematch_seen": 0, "token": token, "display_name": "Sam Lee"},
    )
    assert plan.status_code == 200
    assert plan.json()["needsConfirmation"] is False and plan.json()["undoSeconds"] == 300
    resp = client.post(
        f"/review/{run}/speakers/{sam.id}/rename",
        data=_form(token, display_name="Sam Lee"),
        headers={"accept": "application/json"},
    )
    assert resp.status_code == 200
    assert resp.json()["undo"]["kind"] == "name"
    assert resp.json()["labels"][0]["speakerName"] == "Sam Lee"


def test_speakers_page_confirm_rename_and_undo(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    with session_factory() as s:
        _run, placeholder, others = placeholder_in(s)
    csrf = mint_csrf_token(_CSRF_KEY, CSRF_ROSTER_RENAME)
    page = client.get(f"/speakers/{placeholder}")
    assert page.status_code == 200 and "Rename ▾" in page.text
    sent = client.post(
        f"/speakers/{placeholder}/rename?return=profile",
        data={"display_name": "Priya", "csrf_token": csrf, "nonce": uuid.uuid4().hex},
        follow_redirects=False,
    )
    assert sent.status_code == 303
    assert sent.headers["location"].startswith(f"/speakers/{placeholder}/rename?display_name=Priya")
    confirm = client.get(sent.headers["location"])
    assert confirm.status_code == 200
    assert "Voice 7 is in 2 recordings" in confirm.text
    # Naming a saved voice reads as naming (#935).
    assert "Name it Priya everywhere" in confirm.text
    expected = re.search(r'name="expected" value="([0-9a-f]+)"', confirm.text)
    nonce = re.search(r'name="nonce" value="([^"]+)"', confirm.text)
    assert expected and nonce and len(others) == 1
    done = client.post(
        f"/speakers/{placeholder}/rename?return=profile",
        data={
            "display_name": "Priya",
            "csrf_token": csrf,
            "nonce": nonce.group(1),
            "expected": expected.group(1),
        },
        follow_redirects=False,
    )
    assert done.status_code == 303 and "?renamed=" in done.headers["location"]
    profile = client.get(done.headers["location"])
    assert 'data-name-notice="renamed"' in profile.text and ">Undo<" in profile.text
    event_id = done.headers["location"].split("renamed=")[1]
    undone = client.post(
        f"/speakers/name-events/{event_id}/undo",
        data={"csrf_token": csrf},
        follow_redirects=False,
    )
    assert undone.status_code == 303
    after = client.get(undone.headers["location"])
    assert "Priya is Voice 7 again" in after.text
    again = client.post(
        f"/speakers/{placeholder}/rename?return=profile",
        data={"display_name": "Sam", "csrf_token": csrf, "nonce": uuid.uuid4().hex},
        follow_redirects=False,
    )
    assert again.status_code == 303  # a placeholder again: back to the confirm page


def test_speakers_page_refused_undo(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    with session_factory() as s:
        sam = Speaker(display_name="Sam")
        s.add(sam)
        s.commit()
        outcome = rename_speaker_recorded(
            s, sam.id, "Sam Lee", run_id=None, operator="ben", user_id=None,
            idempotency_key=uuid.uuid4().hex, expected=None, windows=WINDOWS,
        )
        rename_speaker_recorded(
            s, sam.id, "Samuel", run_id=None, operator="ben", user_id=None,
            idempotency_key=uuid.uuid4().hex, expected=None, windows=WINDOWS,
        )
        s.commit()
    refused = client.post(
        f"/speakers/name-events/{outcome.event_id}/undo",
        data={"csrf_token": mint_csrf_token(_CSRF_KEY, CSRF_ROSTER_RENAME)},
    )
    assert refused.status_code == 409
    assert "Sam Lee was renamed again since" in refused.text


def test_naming_a_voice_as_an_existing_person_teaches_their_voiceprint(
    session_factory: sessionmaker[Session],
) -> None:
    """Speaker-matching plan slice 2: the placeholder's sample of this label is
    copied to the person, tied to no decision, so the next recording of the
    voice matches them."""
    with session_factory() as s:
        run, placeholder, _others = placeholder_in(s, linked_runs=0)
        sam = Speaker(display_name="Sam")
        s.add(sam)
        s.commit()
        outcome = name(s, run, "Sam", existing="assign")
        s.commit()
        assert outcome.plan.action == "assign"
        (learned,) = s.scalars(
            select(SpeakerEmbedding).where(SpeakerEmbedding.speaker_id == sam.id)
        ).all()
        assert learned.source_pipeline_run_id == run
        assert learned.source_diarization_label == "SPEAKER_00"
        assert learned.source_adjudication_decision_id is None
        assert list(learned.embedding) == unit(0)
        assert placeholder != sam.id
