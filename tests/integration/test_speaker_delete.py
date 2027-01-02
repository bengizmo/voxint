"""Permanently deleting a speaker no recording uses (#901).

Real Postgres (migrated): the append-only guards are live, so a delete that
touched a guarded table would fail here rather than pass by accident.
"""

from __future__ import annotations

import threading
import uuid

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError
from sqlalchemy.orm import Session, sessionmaker

from tests.integration.conftest import seed_onboarded
from tests.integration.test_shared_naming import WINDOWS, confirmed, placeholder_in, undo
from tests.integration.test_speaker_enrollment import add_turn, make_completed_run, unit
from tests.integration.test_speaker_roster import add_cosine_assignment, enroll
from voxint.adjudication.naming import plan_rename, rename_speaker_recorded, undo_naming
from voxint.api.app import create_app
from voxint.api.csrf import (
    CSRF_RESEARCH_START,
    CSRF_ROSTER_DELETE,
    CSRF_SPEAKER_PROFILE_EDIT,
    mint_csrf_token,
)
from voxint.config import Settings
from voxint.db.models import (
    PipelineRun,
    ResearchJob,
    ResearchJobStatus,
    Speaker,
    SpeakerAssignment,
    SpeakerEmbedding,
)
from voxint.enrichment.research_jobs import ResearchSpeakerGoneError, create_job
from voxint.enrichment.review import SpeakerGoneError
from voxint.media.purge_data import delete_recording_data
from voxint.speakers.auto_enroll import AutoEnrollMatchResult, _persist_evidence
from voxint.speakers.deletion import delete_speaker, speaker_deletion
from voxint.speakers.matching import (
    evaluate_run,
    gates_from_settings,
    replace_run_match_candidates,
    replace_run_proposals,
)
from voxint.speakers.profile import set_profile_field
from voxint.speakers.roster import (
    RosterError,
    RosterNotFoundError,
    archive_speaker,
    create_speaker,
    lock_existing_speakers,
    merge_speakers,
)

SPACE = "titanet-large-v2"
CREDS = ("reviewer", "s3cret")
_CSRF_KEY = "speaker-delete-test-csrf-key"


def _count(session: Session, sql: str, **params: object) -> int:
    return int(session.execute(text(sql), params).scalar_one())


def _bare(session: Session, name: str = "Audit Person") -> uuid.UUID:
    """A hand-made speaker with a voice sample of no recording, profile
    details, notes and a failed research attempt."""
    speaker = create_speaker(session, name)
    speaker.notes = "met at the audit"
    session.add(SpeakerEmbedding(speaker_id=speaker.id, embedding_space=SPACE, embedding=unit(3)))
    session.flush()
    set_profile_field(
        session, speaker_id=speaker.id, field="bio", value="An auditor", operator="ben"
    )
    session.add(
        ResearchJob(
            speaker_id=speaker.id,
            status=ResearchJobStatus.FAILED.value,
            budget={},
        )
    )
    session.flush()
    return speaker.id


def _near_miss(session: Session, speaker_id: uuid.UUID, table: str) -> uuid.UUID:
    """A run whose matching (or auto-enroll) named the speaker as top candidate."""
    run_id = make_completed_run(session)
    decision = "rejected" if table == "match_candidates" else "created"
    session.execute(
        text(
            f"INSERT INTO {table} (id, pipeline_run_id, diarization_label,"
            " decision, reason, embedding_space, top_speaker_id, similarity,"
            " vote_agreement, eligible_turns, eligible_seconds)"
            " VALUES (:id, :run, 'S0', :decision, 'below threshold', :space,"
            " :speaker, 0.2, 0.5, 3, 30)"
        ),
        {
            "id": uuid.uuid4(),
            "run": run_id,
            "decision": decision,
            "space": SPACE,
            "speaker": speaker_id,
        },
    )
    session.flush()
    return run_id


def _enrolled(session: Session, name: str = "Alice") -> tuple[uuid.UUID, uuid.UUID]:
    run_id = make_completed_run(session)
    add_turn(session, run_id, 0, "S0", vector=unit(0))
    add_turn(session, run_id, 1, "S0", vector=unit(0))
    session.commit()
    speaker_id = enroll(session, run_id, "S0", name)
    session.commit()
    return run_id, speaker_id


def _media_of(session: Session, run_id: uuid.UUID) -> uuid.UUID:
    run = session.get(PipelineRun, run_id)
    assert run is not None
    return run.media_item_id


def _trash(session: Session, media_id: uuid.UUID) -> None:
    session.execute(
        text("UPDATE media_items SET trashed_at = now() WHERE id = :id"), {"id": media_id}
    )


def test_unused_speaker_is_deleted_with_everything_it_owns(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as session:
        speaker_id = _bare(session)
        session.commit()
        speaker = session.get(Speaker, speaker_id)
        assert speaker is not None
        plan = speaker_deletion(session, speaker)
        assert plan.allowed, plan.blockers
        assert plan.voice_samples == 1
        assert plan.profile_fields == ("bio",)
        assert plan.has_notes
        assert plan.research_jobs == 1
        confirm = plan.confirm_text()
        assert confirm.startswith("Permanently delete Audit Person?")
        for part in (
            "1 voice sample",
            "profile details (bio)",
            "notes",
            "1 past web research attempt",
        ):
            assert part in confirm
        assert "\u2014" not in confirm

        counts = delete_speaker(session, speaker_id)
        session.commit()
        assert counts["speakers"] == 1
        assert counts["speaker_embeddings"] == 1
        assert counts["speaker_profiles"] == 1
        assert counts["research_jobs"] == 1
    with session_factory() as session:
        for table, column in (
            ("speakers", "id"),
            ("speaker_embeddings", "speaker_id"),
            ("speaker_profiles", "speaker_id"),
            ("research_jobs", "speaker_id"),
        ):
            assert (
                _count(session, f"SELECT count(*) FROM {table} WHERE {column} = :s", s=speaker_id)
                == 0
            ), table


@pytest.mark.parametrize("table", ["match_candidates", "auto_enroll_evidence"])
def test_matching_diagnostics_keep_the_speaker(
    session_factory: sessionmaker[Session], table: str
) -> None:
    """A run's record of how its voices were matched is never trimmed: the
    speaker stays while any existing run, trashed or not, names it."""
    with session_factory() as session:
        speaker_id = _bare(session)
        run_id = _near_miss(session, speaker_id, table)
        session.commit()
        speaker = session.get(Speaker, speaker_id)
        assert speaker is not None
        expected = (
            "Voxint still uses this speaker to match voices in 1 recording."
            " Archive it instead, or empty those recordings from the trash."
        )
        assert speaker_deletion(session, speaker).reason == expected
        with pytest.raises(RosterError):
            delete_speaker(session, speaker_id)
        session.rollback()
        _trash(session, _media_of(session, run_id))
        archive_speaker(session, speaker_id)
        session.commit()
        speaker = session.get(Speaker, speaker_id)
        assert speaker is not None
        assert speaker_deletion(session, speaker).reason == (
            "Voxint still uses this speaker to match voices in 1 recording."
            " Keep it archived, or empty those recordings from the trash."
        )
        assert _count(session, f"SELECT count(*) FROM {table}") == 1


def test_cosine_proposal_keeps_the_speaker(session_factory: sessionmaker[Session]) -> None:
    with session_factory() as session:
        speaker_id = _bare(session)
        run_id = make_completed_run(session)
        add_turn(session, run_id, 0, "S0", vector=unit(3))
        add_cosine_assignment(session, run_id, "S0", speaker_id)
        session.commit()
        speaker = session.get(Speaker, speaker_id)
        assert speaker is not None
        assert speaker_deletion(session, speaker).reason.startswith(
            "Voxint still uses this speaker to match voices in 1 recording."
        )


def test_archived_unused_speaker_can_be_deleted(session_factory: sessionmaker[Session]) -> None:
    with session_factory() as session:
        speaker_id = create_speaker(session, "Audit Person").id
        archive_speaker(session, speaker_id)
        session.commit()
        delete_speaker(session, speaker_id)
        session.commit()
        assert session.get(Speaker, speaker_id) is None


def test_speaker_named_in_a_recording_is_kept(session_factory: sessionmaker[Session]) -> None:
    with session_factory() as session:
        run_id, speaker_id = _enrolled(session)
        speaker = session.get(Speaker, speaker_id)
        assert speaker is not None
        plan = speaker_deletion(session, speaker)
        assert not plan.allowed
        assert plan.reason == ("This speaker is named in 1 recording. Archive the speaker instead.")
        with pytest.raises(RosterError, match="can't be deleted"):
            delete_speaker(session, speaker_id)
        session.rollback()

        # In the trash it still counts, with a different way out.
        _trash(session, _media_of(session, run_id))
        session.commit()
        speaker = session.get(Speaker, speaker_id)
        assert speaker is not None
        assert speaker_deletion(session, speaker).reason == (
            "This speaker is named in 1 recording in the trash. Empty the trash first."
        )
        assert _count(session, "SELECT count(*) FROM speakers WHERE id = :s", s=speaker_id) == 1


def test_revoked_ruling_still_keeps_the_speaker(session_factory: sessionmaker[Session]) -> None:
    """A REVOKE voids the ruling but both ledger rows stay, so the speaker
    still appears in a guarded table."""
    with session_factory() as session:
        run_id, speaker_id = _enrolled(session)
        session.execute(
            text("DELETE FROM speaker_embeddings WHERE speaker_id = :s"), {"s": speaker_id}
        )
        session.execute(
            text(
                "INSERT INTO adjudication_decisions (id, pipeline_run_id, diarization_label,"
                " decision, voids_decision_id, operator, idempotency_key)"
                " SELECT :id, pipeline_run_id, diarization_label, 'revoke', id, 'ben', :key"
                " FROM adjudication_decisions WHERE speaker_id = :s"
            ),
            {"id": uuid.uuid4(), "s": speaker_id, "key": f"k-{uuid.uuid4()}"},
        )
        session.commit()
        speaker = session.get(Speaker, speaker_id)
        assert speaker is not None
        assert speaker_deletion(session, speaker).reason.startswith(
            "This speaker is named in 1 recording."
        )
        assert run_id


def test_speaker_is_deletable_once_its_recording_is_purged(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as session:
        run_id, speaker_id = _enrolled(session)
        media_id = _media_of(session, run_id)
        _trash(session, media_id)
        session.commit()
        delete_recording_data(session, media_id)
        session.commit()
        speaker = session.get(Speaker, speaker_id)
        assert speaker is not None  # the purge keeps named speakers
        assert speaker_deletion(session, speaker).allowed
        delete_speaker(session, speaker_id)
        session.commit()
        assert session.get(Speaker, speaker_id) is None


def _rename_and_undo(session: Session, speaker_id: uuid.UUID, new_name: str) -> None:
    """A Speakers-page rename and its undo: two name events, no ruling."""
    plan = plan_rename(session, speaker_id, new_name, run_id=None)
    outcome = rename_speaker_recorded(
        session, speaker_id, new_name, run_id=None, operator="ben", user_id=None,
        idempotency_key=uuid.uuid4().hex, expected=plan.fingerprint, windows=WINDOWS,
    )
    session.commit()
    undo_naming(
        session, outcome.event_id, operator="ben", user_id=None,
        idempotency_key=f"undo:{uuid.uuid4().hex}", run_id=None, allow_decision=False,
    )
    session.commit()


def _events(session: Session, speaker_id: uuid.UUID) -> int:
    return _count(
        session, "SELECT count(*) FROM speaker_name_events WHERE speaker_id = :s", s=speaker_id
    )


def test_name_history_goes_with_an_unused_speaker(
    session_factory: sessionmaker[Session],
) -> None:
    """#935 finding 5: a name change no longer keeps a speaker forever. The
    delete counts the history in its confirm and removes it."""
    with session_factory() as session:
        speaker_id = create_speaker(session, "Dana").id
        session.commit()
        _rename_and_undo(session, speaker_id, "Dana Audit6")
        assert _events(session, speaker_id) == 2
        speaker = session.get_one(Speaker, speaker_id)
        deletion = speaker_deletion(session, speaker)
        assert deletion.allowed
        assert deletion.name_changes == 2
        assert deletion.confirm_text().startswith(
            "Permanently delete Dana? This also deletes its 2 name changes."
        )
        counts = delete_speaker(session, speaker_id)
        session.commit()
        assert counts["speaker_name_events"] == 2
        assert session.get(Speaker, speaker_id) is None
        assert _events(session, speaker_id) == 0


def test_merge_family_is_deleted_together(session_factory: sessionmaker[Session]) -> None:
    """A merge target whose merged speakers are unused goes with all of them,
    a deeper chain left by older data included, in one transaction."""
    with session_factory() as session:
        target = create_speaker(session, "Real").id
        source = create_speaker(session, "Dup").id
        older = create_speaker(session, "Old").id
        session.commit()
        _rename_and_undo(session, source, "Dup Two")
        merge_speakers(session, source, target)
        session.commit()
        # Merges collapse chains to depth 1; a depth-2 chain only exists in
        # older data, so it is written directly.
        session.execute(
            text("UPDATE speakers SET merged_into_id = :up, merged_at = now() WHERE id = :s"),
            {"up": source, "s": older},
        )
        session.commit()
        deletion = speaker_deletion(session, session.get_one(Speaker, target))
        assert deletion.allowed, deletion.blockers
        assert deletion.merged == ("Dup", "Old")
        assert deletion.name_changes == 2
        assert deletion.confirm_text().startswith(
            "Permanently delete Real, together with Dup and Old (merged into Real)?"
            " This also deletes their 2 name changes."
        )
        counts = delete_speaker(session, target)
        session.commit()
        assert counts["speakers"] == 3
        for speaker_id in (target, source, older):
            assert session.get(Speaker, speaker_id) is None
            assert _events(session, speaker_id) == 0


def test_a_merged_speaker_is_not_deleted_alone(session_factory: sessionmaker[Session]) -> None:
    with session_factory() as session:
        source = create_speaker(session, "Dup").id
        target = create_speaker(session, "Real").id
        merge_speakers(session, source, target)
        session.commit()
        speaker = session.get_one(Speaker, source)
        assert "merged into another speaker" in speaker_deletion(session, speaker).reason
        with pytest.raises(RosterError, match="merged into another speaker"):
            delete_speaker(session, source)
        session.rollback()
        assert session.get(Speaker, source) is not None


def test_a_used_alias_keeps_the_whole_family(session_factory: sessionmaker[Session]) -> None:
    """The target is unused, but a speaker merged into it is named in a
    recording: nothing is deleted, and the reason names that speaker."""
    with session_factory() as session:
        _run_id, alias = _enrolled(session, "Alice")
        target = create_speaker(session, "Real").id
        session.commit()
        merge_speakers(session, alias, target)
        session.commit()
        speaker = session.get_one(Speaker, target)
        reason = (
            "Alice (merged into this speaker) is named in 1 recording."
            " Archive the speaker instead."
        )
        assert reason in speaker_deletion(session, speaker).blockers
        with pytest.raises(RosterError, match="can't be deleted"):
            delete_speaker(session, target)
        session.rollback()
        assert session.get(Speaker, target) is not None
        assert session.get(Speaker, alias) is not None


def test_a_family_that_changes_while_locking_is_refused(
    session_factory: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The family is read, locked, then read again: a member that joined in
    between (a merge that committed first) makes the delete refuse."""
    from voxint.speakers import deletion

    with session_factory() as session:
        target = create_speaker(session, "Real").id
        session.commit()
        real = deletion._family
        calls = {"n": 0}

        def _growing(session: Session, speaker_id: uuid.UUID) -> dict[uuid.UUID, int]:
            calls["n"] += 1
            family = real(session, speaker_id)
            return family if calls["n"] == 1 else {**family, uuid.uuid4(): 1}

        monkeypatch.setattr(deletion, "_family", _growing)
        with pytest.raises(RosterError, match="changed while you were deleting it"):
            delete_speaker(session, target)
        session.rollback()
        assert session.get(Speaker, target) is not None


def test_a_merge_into_a_family_being_deleted_waits_then_fails_cleanly(
    session_factory: sessionmaker[Session],
) -> None:
    """The delete holds the family; a merge into the target waits on its
    lock, then finds the target gone and raises the roster's not-found."""
    with session_factory() as setup:
        target = create_speaker(setup, "Real").id
        newcomer = create_speaker(setup, "Newcomer").id
        setup.commit()

    deleting = session_factory()
    delete_speaker(deleting, target)
    outcome: dict[str, BaseException | None] = {}

    def _merge() -> None:
        with session_factory() as session:
            session.execute(text("SET lock_timeout = '20s'"))
            try:
                merge_speakers(session, newcomer, target)
                session.commit()
                outcome["error"] = None
            except BaseException as exc:  # reported to the test thread
                outcome["error"] = exc

    worker = threading.Thread(target=_merge)
    worker.start()
    worker.join(timeout=1.0)
    assert worker.is_alive(), "the merge must wait for the delete's lock"
    deleting.commit()
    deleting.close()
    worker.join(timeout=30)
    assert not worker.is_alive()
    assert isinstance(outcome["error"], RosterNotFoundError)
    with session_factory() as session:
        assert session.get(Speaker, target) is None
        assert session.get_one(Speaker, newcomer).merged_into_id is None


def test_emptying_the_trash_keeps_a_placeholder_history_with_the_guard_on(
    session_factory: sessionmaker[Session],
) -> None:
    """Purge never deletes name events: with the 0080 guard installed it still
    succeeds for a saved voice named and un-named in the recording, and keeps
    that history. The voice can then be deleted, history and all."""
    with session_factory() as session:
        run_id, placeholder, _others = placeholder_in(session, linked_runs=0)
        outcome = confirmed(session, run_id, "Priya")
        session.commit()
        undo(session, outcome.event_id, run_id=run_id)
        session.commit()
        assert _events(session, placeholder) == 2
        media_id = _media_of(session, run_id)
        _trash(session, media_id)
        session.commit()
        delete_recording_data(session, media_id)
        session.commit()
        assert _events(session, placeholder) == 2
        speaker = session.get_one(Speaker, placeholder)
        deletion = speaker_deletion(session, speaker)
        assert deletion.allowed, deletion.blockers
        delete_speaker(session, placeholder)
        session.commit()
        assert session.get(Speaker, placeholder) is None
        assert _events(session, placeholder) == 0


def test_running_research_job_keeps_the_speaker(session_factory: sessionmaker[Session]) -> None:
    with session_factory() as session:
        speaker_id = create_speaker(session, "Researched").id
        session.add(
            ResearchJob(speaker_id=speaker_id, status=ResearchJobStatus.QUEUED.value, budget={})
        )
        session.commit()
        speaker = session.get(Speaker, speaker_id)
        assert speaker is not None
        assert speaker_deletion(session, speaker).reason == (
            "A web research job for this speaker is still running."
        )


def test_missing_speaker_is_not_found(session_factory: sessionmaker[Session]) -> None:
    with session_factory() as session, pytest.raises(RosterNotFoundError):
        delete_speaker(session, uuid.uuid4())


def test_ruling_that_commits_under_the_lock_wins(
    session_factory: sessionmaker[Session],
) -> None:
    """A ruling path holds the speaker FOR SHARE; the delete waits for it and
    then re-checks, finds the ruling, and refuses."""
    with session_factory() as setup:
        run_id = make_completed_run(setup)
        add_turn(setup, run_id, 0, "S0", vector=unit(0))
        add_turn(setup, run_id, 1, "S0", vector=unit(0))
        speaker_id = create_speaker(setup, "Contested").id
        setup.commit()

    ruling = session_factory()
    ruling.execute(text("SELECT id FROM speakers WHERE id = :s FOR SHARE"), {"s": speaker_id})
    outcome: dict[str, BaseException | None] = {}

    def _delete() -> None:
        with session_factory() as session:
            session.execute(text("SET lock_timeout = '20s'"))
            try:
                delete_speaker(session, speaker_id)
                session.commit()
                outcome["error"] = None
            except BaseException as exc:  # reported to the test thread
                outcome["error"] = exc

    worker = threading.Thread(target=_delete)
    worker.start()
    worker.join(timeout=1.0)
    assert worker.is_alive(), "the delete must wait for the ruling's lock"
    ruling.execute(
        text(
            "INSERT INTO adjudication_decisions (id, pipeline_run_id, diarization_label,"
            " decision, speaker_id, operator, idempotency_key)"
            " VALUES (:id, :run, 'S0', 'assign', :s, 'ben', :key)"
        ),
        {"id": uuid.uuid4(), "run": run_id, "s": speaker_id, "key": f"k-{uuid.uuid4()}"},
    )
    ruling.commit()
    ruling.close()
    worker.join(timeout=30)
    assert not worker.is_alive()
    assert isinstance(outcome["error"], RosterError)
    with session_factory() as session:
        assert session.get(Speaker, speaker_id) is not None


# ---- HTTP ------------------------------------------------------------------


@pytest.fixture()
def client(session_factory: sessionmaker[Session]) -> TestClient:
    settings = Settings(
        voxint_user=CREDS[0],
        voxint_password=CREDS[1],
        csrf_secret=_CSRF_KEY,
        console_speakers_enabled=True,
    )
    test_client = TestClient(create_app(settings=settings, session_factory=session_factory))
    test_client.auth = CREDS
    seed_onboarded(session_factory)
    return test_client


def test_profile_offers_delete_with_a_confirm_naming_what_goes(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    with session_factory() as session:
        speaker_id = _bare(session)
        session.commit()
    page = client.get(f"/speakers/{speaker_id}")
    assert page.status_code == 200
    assert "data-speaker-delete" in page.text
    assert f'action="/speakers/{speaker_id}/delete"' in page.text
    assert "Permanently delete Audit Person?" in page.text
    assert "1 voice sample" in page.text


def test_profile_disables_delete_with_the_reason(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    with session_factory() as session:
        _run_id, speaker_id = _enrolled(session)
    page = client.get(f"/speakers/{speaker_id}")
    assert page.status_code == 200
    assert "data-speaker-delete-disabled" in page.text
    assert "This speaker is named in 1 recording." in page.text
    assert f'action="/speakers/{speaker_id}/delete"' not in page.text


def test_archived_profile_still_offers_delete(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    with session_factory() as session:
        speaker_id = create_speaker(session, "Audit Person").id
        archive_speaker(session, speaker_id)
        session.commit()
    page = client.get(f"/speakers/{speaker_id}")
    assert f'action="/speakers/{speaker_id}/delete"' in page.text
    assert "Archive speaker" not in page.text
    roster = client.get("/speakers")
    assert "(archived)" in roster.text
    assert "Audit Person \u2014" not in roster.text


def test_delete_route_needs_csrf_and_deletes(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    with session_factory() as session:
        speaker_id = _bare(session)
        session.commit()
    refused = client.post(f"/speakers/{speaker_id}/delete", data={}, follow_redirects=False)
    assert refused.status_code == 403
    with session_factory() as session:
        assert session.get(Speaker, speaker_id) is not None
    done = client.post(
        f"/speakers/{speaker_id}/delete",
        data={"csrf_token": mint_csrf_token(_CSRF_KEY, CSRF_ROSTER_DELETE)},
        follow_redirects=False,
    )
    assert done.status_code == 303
    assert done.headers["location"].startswith("/speakers")
    with session_factory() as session:
        assert session.get(Speaker, speaker_id) is None
    assert "notice=deleted" in done.headers["location"]
    assert "Speaker deleted." in client.get(done.headers["location"]).text
    # A double submit or a refresh lands on the roster with a notice.
    gone = client.post(
        f"/speakers/{speaker_id}/delete",
        data={"csrf_token": mint_csrf_token(_CSRF_KEY, CSRF_ROSTER_DELETE)},
        follow_redirects=False,
    )
    assert gone.status_code == 303
    assert "notice=already-deleted" in gone.headers["location"]
    page = client.get(gone.headers["location"])
    assert "That speaker was already deleted." in page.text
    # An unknown notice key shows nothing (never reflected).
    assert "data-roster-notice" not in client.get("/speakers?notice=%3Cb%3E").text


def test_delete_route_refusal_shows_the_reason(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    with session_factory() as session:
        _run_id, speaker_id = _enrolled(session)
    resp = client.post(
        f"/speakers/{speaker_id}/delete",
        data={"csrf_token": mint_csrf_token(_CSRF_KEY, CSRF_ROSTER_DELETE)},
        follow_redirects=False,
    )
    assert resp.status_code == 200
    assert "Alice can&#39;t be deleted. This speaker is named in 1 recording." in resp.text
    with session_factory() as session:
        assert session.get(Speaker, speaker_id) is not None


# ---- Writers racing a delete (review M1, L1) --------------------------------


def _matchable(session_factory: sessionmaker[Session]) -> tuple[uuid.UUID, uuid.UUID]:
    """A hand-made speaker with a voice sample, and a run whose voice is close
    enough that the matcher names it."""
    with session_factory() as session:
        speaker = create_speaker(session, "Hand Made")
        session.add(
            SpeakerEmbedding(speaker_id=speaker.id, embedding_space=SPACE, embedding=unit(3))
        )
        run_id = make_completed_run(session)
        for index in range(6):
            add_turn(session, run_id, index, "S0", vector=unit(3))
        session.commit()
        return speaker.id, run_id


def test_matcher_snapshot_then_delete_skips_the_speaker(
    session_factory: sessionmaker[Session],
) -> None:
    """The matcher read the roster, then the speaker was deleted: its write
    leaves that label out instead of failing on the foreign key."""
    speaker_id, run_id = _matchable(session_factory)
    gates = gates_from_settings(Settings())
    with session_factory() as matcher:
        decisions = evaluate_run(matcher, run_id, gates)
        assert any(d.top_speaker_id == speaker_id for d in decisions)
        with session_factory() as operator:
            delete_speaker(operator, speaker_id)
            operator.commit()
        proposals = tuple(d.proposal for d in decisions if d.proposal is not None)
        replace_run_proposals(matcher, run_id, proposals, ())
        replace_run_match_candidates(matcher, run_id, decisions)
        matcher.commit()
    with session_factory() as session:
        assert _count(
            session, "SELECT count(*) FROM match_candidates WHERE pipeline_run_id = :r", r=run_id
        ) == sum(1 for d in decisions if d.top_speaker_id != speaker_id)
        assert session.get(Speaker, speaker_id) is None


def test_match_write_under_lock_blocks_a_delete(
    session_factory: sessionmaker[Session],
) -> None:
    """The other order: the matcher holds the speaker FOR KEY SHARE and
    commits its candidates first, so the waiting delete re-checks and refuses."""
    speaker_id, run_id = _matchable(session_factory)
    gates = gates_from_settings(Settings())
    matcher = session_factory()
    decisions = evaluate_run(matcher, run_id, gates)
    replace_run_match_candidates(matcher, run_id, decisions)
    outcome: dict[str, BaseException | None] = {}

    def _delete() -> None:
        with session_factory() as session:
            session.execute(text("SET lock_timeout = '20s'"))
            try:
                delete_speaker(session, speaker_id)
                session.commit()
                outcome["error"] = None
            except BaseException as exc:  # reported to the test thread
                outcome["error"] = exc

    worker = threading.Thread(target=_delete)
    worker.start()
    worker.join(timeout=1.0)
    assert worker.is_alive(), "the delete must wait for the matcher's lock"
    matcher.commit()
    matcher.close()
    worker.join(timeout=30)
    assert not worker.is_alive()
    assert isinstance(outcome["error"], RosterError)


def test_auto_enroll_evidence_skips_a_deleted_top_candidate(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as session:
        run_id = make_completed_run(session)
        session.commit()
    match = AutoEnrollMatchResult(
        matched_speaker_id=None,
        reason="below threshold",
        top_speaker_id=uuid.uuid4(),  # a speaker deleted since the roster read
        similarity=0.3,
        margin=None,
        vote_agreement=0.5,
        roster_size=1,
    )
    with session_factory() as session:
        _persist_evidence(session, run_id, "S0", "created", "new voice", SPACE, match, 3, 30.0)
        session.commit()
        assert _count(session, "SELECT count(*) FROM auto_enroll_evidence") == 0


def test_profile_edit_of_a_deleted_speaker_is_refused(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as session:
        speaker_id = create_speaker(session, "Gone Soon").id
        session.commit()
        with pytest.raises(SpeakerGoneError):
            # The lock is what a racing edit reaches after the delete commits.
            delete_speaker(session, speaker_id)
            set_profile_field(
                session, speaker_id=speaker_id, field="bio", value="x", operator="ben"
            )
        session.rollback()


def test_research_start_for_a_deleted_speaker_is_refused(
    session_factory: sessionmaker[Session],
) -> None:
    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        voxint_web_research=True,
        web_search_base_url="http://searx.lan:8888",
        llm_enabled=True,
        enrichment_web_research_enabled=True,
    )
    with session_factory() as session, pytest.raises(ResearchSpeakerGoneError):
        create_job(session, speaker_id=uuid.uuid4(), settings=settings)


def test_rematch_and_merge_do_not_deadlock(session_factory: sessionmaker[Session]) -> None:
    """Review D1: a re-match whose rejected top candidate holds an assignment
    on the run locks that speaker before deleting the run's assignments, so a
    concurrent merge (speaker rows, then assignments) waits instead of
    deadlocking."""
    with session_factory() as session:
        source = create_speaker(session, "Src")
        target = create_speaker(session, "Tgt")
        run_id = make_completed_run(session)
        add_turn(session, run_id, 0, "S0")
        session.flush()
        session.add(
            SpeakerAssignment(
                pipeline_run_id=run_id,
                diarization_label="S0",
                speaker_id=source.id,
                method="cosine",
                confidence=0.9,
                grounded=True,
            )
        )
        session.commit()
        source_id, target_id = source.id, target.id
    matcher = session_factory()
    replace_run_proposals(matcher, run_id, (), (), candidate_speaker_ids={source_id})
    matcher.flush()
    errors: list[str] = []

    def _merge() -> None:
        with session_factory() as session:
            session.execute(text("SET lock_timeout = '20s'"))
            try:
                merge_speakers(session, source_id, target_id)
                session.commit()
            except DBAPIError as exc:
                errors.append(str(exc.orig).splitlines()[0])

    worker = threading.Thread(target=_merge)
    worker.start()
    worker.join(timeout=1.0)
    assert worker.is_alive(), "the merge must wait for the matcher's speaker lock"
    lock_existing_speakers(matcher, {source_id})
    matcher.commit()
    matcher.close()
    worker.join(timeout=30)
    assert not worker.is_alive()
    assert errors == []
    with session_factory() as session:
        merged = session.get(Speaker, source_id)
        assert merged is not None and merged.merged_into_id == target_id


def test_htmx_profile_edit_of_a_deleted_speaker_goes_to_the_roster(
    client: TestClient, session_factory: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review D3: htmx swaps no error, so a speaker deleted while the edit
    waited for its lock sends the form to the roster with a notice."""
    with session_factory() as session:
        speaker_id = create_speaker(session, "Gone Soon").id
        session.commit()

    def _gone(*_args: object, **_kwargs: object) -> None:
        raise SpeakerGoneError(speaker_id)

    monkeypatch.setattr("voxint.api.routers.speakers.set_profile_field", _gone)
    data = {
        "field": "bio",
        "value": "x",
        "csrf_token": mint_csrf_token(_CSRF_KEY, CSRF_SPEAKER_PROFILE_EDIT),
    }
    htmx = client.post(f"/speakers/{speaker_id}/profile", data=data, headers={"HX-Request": "true"})
    assert htmx.status_code == 200
    assert htmx.headers["HX-Redirect"] == "/speakers?notice=already-deleted"
    plain = client.post(f"/speakers/{speaker_id}/profile", data=data, follow_redirects=False)
    assert plain.status_code == 404


def test_htmx_research_start_for_a_deleted_speaker_goes_to_the_roster(
    client: TestClient, session_factory: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    with session_factory() as session:
        speaker_id = create_speaker(session, "Gone Soon").id
        session.commit()

    def _gone(*_args: object, **_kwargs: object) -> None:
        raise ResearchSpeakerGoneError("gone")

    monkeypatch.setattr("voxint.api.routers.speakers.create_job", _gone)
    data = {"csrf_token": mint_csrf_token(_CSRF_KEY, CSRF_RESEARCH_START)}
    htmx = client.post(
        f"/speakers/{speaker_id}/research/start", data=data, headers={"HX-Request": "true"}
    )
    assert htmx.status_code == 200
    assert htmx.headers["HX-Redirect"] == "/speakers?notice=already-deleted"
    plain = client.post(f"/speakers/{speaker_id}/research/start", data=data, follow_redirects=False)
    assert plain.status_code == 404
