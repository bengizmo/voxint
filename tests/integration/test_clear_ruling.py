"""Clearing a voice's ruling after the undo window (issue #901 item 7).

A clear revokes every live label ruling of a voice when each one is safe to
take back (Not a person, Can't tell, an assign to a person who already
existed), and refuses otherwise. Afterwards the voice reads exactly as if it
had never been ruled on, on every surface: the Python resolver, the SQL
mirrors behind Media, Runs and the queue counts, speaker search, exports and
Explore. Real Postgres.
"""

import threading
import time
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select
from sqlalchemy.orm import Session, sessionmaker

from tests.integration.auto_saved import store_auto_save
from tests.integration.conftest import seed_onboarded
from tests.integration.test_review_api import CREDS, claim_token, seed_run
from tests.integration.test_undo_review_counts import (
    GATES,
    Scenario,
    _assert_surfaces_agree,
    _auto_enroll_confirm,
    _decide,
    _enrollment_embedding,
    _run,
    _speaker,
)
from voxint.adjudication.clear_ruling import (
    ClearRefusedError,
    ClearRulingError,
    ClearStaleError,
    clear_label_ruling,
    clear_views,
)
from voxint.adjudication.ledger import ConflictingReplayError, record_decision
from voxint.adjudication.resolver import Resolution, label_states
from voxint.adjudication.transcript import TranscriptText
from voxint.api.app import create_app
from voxint.api.csrf import CSRF_CLAIM, mint_csrf_token
from voxint.api.explore_query import KWICFilters, kwic_search
from voxint.config import Settings
from voxint.db.models import (
    AdjudicationDecision,
    Decision,
    PipelineRun,
    SpeakerNameEvent,
    SpeakerNameEventKind,
)
from voxint.export import TranscriptFormat
from voxint.export.service import render_run_transcript
from voxint.speakers.roster import archive_speaker

_CSRF_KEY = "review-api-test-csrf-key"


def _state(session: Session, run_id: uuid.UUID, label: str = "S0") -> Resolution:
    return {s.label: s for s in label_states(session, run_id, gates=GATES)}[label].resolution


def _revokes(session: Session, run_id: uuid.UUID) -> int:
    return session.scalar(
        select(func.count())
        .select_from(AdjudicationDecision)
        .where(
            AdjudicationDecision.pipeline_run_id == run_id,
            AdjudicationDecision.decision == Decision.REVOKE.value,
        )
    ) or 0


def _clear(
    session: Session, scenario: Scenario, expected: uuid.UUID, nonce: str = "clear-nonce-1"
) -> tuple[uuid.UUID, ...]:
    outcome = clear_label_ruling(
        session,
        scenario.run_id,
        "S0",
        expected_decision_id=expected,
        operator="ben",
        nonce=nonce,
    )
    return outcome.revoked_decision_ids


# --- Allowed kinds: the voice is unresolved again on every surface ---


@pytest.mark.parametrize("kind", [Decision.ASSIGN, Decision.EXCLUDE, Decision.UNKNOWN])
def test_a_cleared_ruling_leaves_the_voice_unresolved_everywhere(
    session_factory: sessionmaker[Session], kind: Decision
) -> None:
    with session_factory() as session:
        scenario = _run(session)
        if kind is Decision.ASSIGN:
            scenario.speaker_id = _speaker(session, "Existing person")
        row = _decide(
            session, scenario.run_id, "S0", kind, f"r-{uuid.uuid4()}", scenario.speaker_id
        )
        session.commit()
        assert clear_views(session, scenario.run_id)["S0"].blocked is None
        assert _assert_surfaces_agree(session, scenario, "ruled") == 1

        assert _clear(session, scenario, row.id) == (row.id,)
        session.commit()

        assert _state(session, scenario.run_id) is Resolution.UNRESOLVED
        assert _assert_surfaces_agree(session, scenario, "cleared") == 2
        assert "S0" not in clear_views(session, scenario.run_id)


def test_stacked_allowed_rulings_are_all_cleared_and_none_revives(
    session_factory: sessionmaker[Session],
) -> None:
    """Not a person, then Bob, then Can't tell: clearing revokes all three, so
    neither Bob nor Not a person comes back."""
    with session_factory() as session:
        scenario = _run(session)
        bob = _speaker(session, "Bob")
        scenario.speaker_id = bob
        rows = []
        for decision, speaker in (
            (Decision.EXCLUDE, None),
            (Decision.ASSIGN, bob),
            (Decision.UNKNOWN, None),
        ):
            rows.append(
                _decide(session, scenario.run_id, "S0", decision, f"s-{uuid.uuid4()}", speaker)
            )
            session.commit()  # distinct created_at, so the order is by time

        revoked = _clear(session, scenario, rows[-1].id)
        session.commit()

        assert set(revoked) == {row.id for row in rows}
        assert _revokes(session, scenario.run_id) == 3
        assert _state(session, scenario.run_id) is Resolution.UNRESOLVED
        assert _assert_surfaces_agree(session, scenario, "stacked cleared") == 2


def test_a_voice_with_a_grounded_match_shows_the_match_after_the_clear(
    session_factory: sessionmaker[Session], tmp_path: Path
) -> None:
    with session_factory() as session:
        run_id = seed_run(session, tmp_path)  # S0 has a grounded match
        session.commit()
        scenario = Scenario(
            run_id=run_id,
            media_id=session.get_one(PipelineRun, run_id).media_item_id,
        )
        row = _decide(session, run_id, "S0", Decision.EXCLUDE, "exclude-grounded")
        session.commit()
        assert _state(session, run_id) is Resolution.HUMAN_EXCLUDE

        _clear(session, scenario, row.id)
        session.commit()

        assert _state(session, run_id) is Resolution.GROUNDED_COSINE
        _assert_surfaces_agree(session, scenario, "grounded after clear")


# --- Refusals: nothing is written ---


def _refused(session: Session, scenario: Scenario, expected: uuid.UUID, words: str) -> None:
    before = _revokes(session, scenario.run_id)
    with pytest.raises(ClearRefusedError) as caught:
        _clear(session, scenario, expected)
    message = str(caught.value)
    assert words in message
    assert "Reassign to" in message and "Not a person" in message
    assert clear_views(session, scenario.run_id)["S0"].blocked == message
    session.rollback()
    assert _revokes(session, scenario.run_id) == before


def test_an_assign_that_saved_a_new_person_is_refused(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as session:
        scenario = _run(session)
        speaker = _speaker(session, "Enrolled")
        row = _decide(session, scenario.run_id, "S0", Decision.ASSIGN, "enroll-1", speaker)
        _enrollment_embedding(session, speaker, row)
        session.commit()
        _refused(session, scenario, row.id, "saved this voice as a new person")


def test_an_enrolment_under_a_newer_allowed_ruling_is_still_refused(
    session_factory: sessionmaker[Session],
) -> None:
    """Every live ruling must pass: clearing only the newer one would revive
    the enrolment, and clearing both would orphan its voice sample."""
    with session_factory() as session:
        scenario = _run(session)
        speaker = _speaker(session, "Enrolled")
        enrol = _decide(session, scenario.run_id, "S0", Decision.ASSIGN, "enroll-2", speaker)
        _enrollment_embedding(session, speaker, enrol)
        session.commit()
        newer = _decide(session, scenario.run_id, "S0", Decision.EXCLUDE, "exclude-2")
        session.commit()
        _refused(session, scenario, newer.id, "saved this voice as a new person")
        assert _state(session, scenario.run_id) is Resolution.HUMAN_EXCLUDE


def test_a_merge_assign_is_refused(session_factory: sessionmaker[Session]) -> None:
    with session_factory() as session:
        scenario = _run(session)
        speaker = _speaker(session, "Merged")
        row = _decide(
            session, scenario.run_id, "S0", Decision.ASSIGN, "merge:n0nce:digest:S0", speaker
        )
        session.commit()
        _refused(session, scenario, row.id, "merging voices")


def test_a_rename_assign_is_refused(session_factory: sessionmaker[Session]) -> None:
    with session_factory() as session:
        scenario = _run(session)
        speaker = _speaker(session, "Renamed")
        row = _decide(session, scenario.run_id, "S0", Decision.ASSIGN, "rename-1", speaker)
        session.add(
            SpeakerNameEvent(
                speaker_id=speaker,
                kind=SpeakerNameEventKind.RENAME.value,
                old_name="Voice 1",
                new_name="Renamed",
                pipeline_run_id=scenario.run_id,
                diarization_label="S0",
                decision_id=row.id,
                undo_expires_at=datetime.now(UTC) - timedelta(hours=2),
                affected_run_ids=[],
                operator="ben",
                idempotency_key="rename-1",
            )
        )
        session.commit()
        _refused(session, scenario, row.id, "renaming a person")


def _auto_saved(session: Session, name: str = "Voice 1") -> tuple[Scenario, uuid.UUID]:
    """A voice Voxint saved automatically, committed so later rulings are newer."""
    scenario = _run(session)
    saved = _speaker(session, name)
    # The system's own row, in the transaction that created the speaker: what
    # proves auto-enrollment saved the voice; store_auto_save adds what the
    # pass stores on the speaker (migration 0079).
    store_auto_save(
        session,
        record_decision(
            session,
            pipeline_run_id=scenario.run_id,
            diarization_label="S0",
            decision=Decision.AUTO_ENROLL,
            speaker_id=saved,
            operator="system:auto_enroll",
            idempotency_key=f"auto-{uuid.uuid4()}",
        ),
    )
    session.commit()
    return scenario, saved


def test_a_reassign_over_an_auto_save_clears_back_to_the_auto_save(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as session:
        scenario, saved = _auto_saved(session, "Ada Roster")
        alice = _speaker(session, "Alice")
        scenario.speaker_id = alice
        row = _decide(session, scenario.run_id, "S0", Decision.ASSIGN, "over-auto", alice)
        session.commit()
        view = clear_views(session, scenario.run_id)["S0"]
        assert (view.blocked, view.auto_saved, view.returns_to) == (None, True, "Ada Roster")

        assert _clear(session, scenario, row.id) == (row.id,)
        session.commit()

        states = {s.label: s for s in label_states(session, scenario.run_id, gates=GATES)}
        assert states["S0"].resolution is Resolution.AUTO_ENROLL
        assert states["S0"].speaker_id == saved
        assert _revokes(session, scenario.run_id) == 1  # the auto-save stays live
        assert "S0" not in clear_views(session, scenario.run_id)
        _assert_surfaces_agree(session, scenario, "back to the auto-save (Alice)")
        scenario.speaker_id = saved
        _assert_surfaces_agree(session, scenario, "back to the auto-save (saved)")


def test_not_a_person_over_an_auto_save_clears_back_to_the_auto_save(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as session:
        scenario, saved = _auto_saved(session)
        scenario.speaker_id = saved
        row = _decide(session, scenario.run_id, "S0", Decision.EXCLUDE, "exclude-over-auto")
        session.commit()
        # An unnamed "Voice N" is named by the console's own rule, not here.
        view = clear_views(session, scenario.run_id)["S0"]
        assert (view.auto_saved, view.returns_to) == (True, None)
        before = _assert_surfaces_agree(session, scenario, "excluded over auto-save")

        _clear(session, scenario, row.id)
        session.commit()

        assert _state(session, scenario.run_id) is Resolution.AUTO_ENROLL
        _assert_surfaces_agree(session, scenario, "cleared to auto-save")
        assert before == 1


def test_stacked_rulings_over_an_auto_save_all_go_and_the_auto_save_stays(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as session:
        scenario, saved = _auto_saved(session)
        bob = _speaker(session, "Bob")
        rows = []
        for decision, speaker in ((Decision.ASSIGN, bob), (Decision.UNKNOWN, None)):
            rows.append(
                _decide(session, scenario.run_id, "S0", decision, f"st-{uuid.uuid4()}", speaker)
            )
            session.commit()

        revoked = _clear(session, scenario, rows[-1].id)
        session.commit()

        assert set(revoked) == {row.id for row in rows}
        states = {s.label: s for s in label_states(session, scenario.run_id, gates=GATES)}
        assert states["S0"].resolution is Resolution.AUTO_ENROLL
        assert states["S0"].speaker_id == saved
        scenario.speaker_id = bob
        _assert_surfaces_agree(session, scenario, "stacked over auto-save cleared")


def test_a_clear_back_to_an_archived_auto_save_is_refused(
    session_factory: sessionmaker[Session],
) -> None:
    """Auto-save Ada, reassign to Alice, archive Ada: clearing would attribute
    the voice to someone no longer on the roster, so nothing is written."""
    with session_factory() as session:
        scenario, ada = _auto_saved(session, "Ada Roster")
        alice = _speaker(session, "Alice")
        row = _decide(session, scenario.run_id, "S0", Decision.ASSIGN, "alice-over-ada", alice)
        session.commit()
        archive_speaker(session, ada)
        session.commit()
        _refused(session, scenario, row.id, "Voxint's match, Ada Roster, is archived")
        states = {s.label: s for s in label_states(session, scenario.run_id, gates=GATES)}
        assert states["S0"].speaker_id == alice


def test_a_merge_over_an_auto_save_is_still_refused(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as session:
        scenario, _saved = _auto_saved(session)
        target = _speaker(session, "Merged Over")
        row = _decide(
            session, scenario.run_id, "S0", Decision.ASSIGN, "merge:n1nce:digest:S0", target
        )
        session.commit()
        _refused(session, scenario, row.id, "undo the merge")


def test_the_confirm_over_a_confirmable_auto_save_clears(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as session:
        scenario = _auto_enroll_confirm(session)
        session.commit()
        _clear(session, scenario, scenario.decision_ids[0])
        session.commit()
        assert _state(session, scenario.run_id) is Resolution.AUTO_ENROLL
        _assert_surfaces_agree(session, scenario, "confirm cleared")


def test_an_auto_saved_voice_offers_no_clear(session_factory: sessionmaker[Session]) -> None:
    with session_factory() as session:
        scenario = _run(session)
        placeholder = _speaker(session, "Voice 1")
        row = _decide(session, scenario.run_id, "S0", Decision.AUTO_ENROLL, "auto-1", placeholder)
        session.commit()
        assert clear_views(session, scenario.run_id) == {}
        with pytest.raises(ClearStaleError):
            _clear(session, scenario, row.id)


# --- Idempotency and races ---


def test_a_replay_returns_the_same_clear_and_a_second_clear_is_stale(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as session:
        scenario = _run(session)
        row = _decide(session, scenario.run_id, "S0", Decision.UNKNOWN, "unknown-r")
        other = _run(session)
        other_row = _decide(session, other.run_id, "S0", Decision.UNKNOWN, "unknown-o")
        session.commit()
        first = clear_label_ruling(
            session, scenario.run_id, "S0", expected_decision_id=row.id,
            operator="ben", nonce="nonce-replay",
        )
        session.commit()
        again = clear_label_ruling(
            session, scenario.run_id, "S0", expected_decision_id=row.id,
            operator="ben", nonce="nonce-replay",
        )
        assert again.is_replay and again.revoked_decision_ids == first.revoked_decision_ids
        assert _revokes(session, scenario.run_id) == 1
        # The same nonce in another recording is its own request, not a replay.
        elsewhere = clear_label_ruling(
            session, other.run_id, "S0", expected_decision_id=other_row.id,
            operator="ben", nonce="nonce-replay",
        )
        assert not elsewhere.is_replay and elsewhere.revoked_decision_ids == (other_row.id,)
        session.commit()
        with pytest.raises(ConflictingReplayError):
            clear_label_ruling(
                session, scenario.run_id, "S0", expected_decision_id=uuid.uuid4(),
                operator="ben", nonce="nonce-replay",
            )
        with pytest.raises(ClearStaleError):
            _clear(session, scenario, row.id, nonce="nonce-other")


@pytest.mark.parametrize("nonce", ["short", "has:colon-1", "x" * 65, "spaces here!"])
def test_a_malformed_nonce_is_refused(
    session_factory: sessionmaker[Session], nonce: str
) -> None:
    with session_factory() as session:
        scenario = _run(session)
        row = _decide(session, scenario.run_id, "S0", Decision.UNKNOWN, f"u-{uuid.uuid4()}")
        session.commit()
        with pytest.raises(ClearRulingError):
            _clear(session, scenario, row.id, nonce=nonce)
        assert _revokes(session, scenario.run_id) == 0


def test_a_clear_of_a_ruling_superseded_since_is_stale(
    session_factory: sessionmaker[Session],
) -> None:
    """The console showed Not a person; a newer ruling landed since. The clear
    must not wipe a ruling the operator never saw."""
    with session_factory() as session:
        scenario = _run(session)
        shown = _decide(session, scenario.run_id, "S0", Decision.EXCLUDE, "shown")
        session.commit()
        _decide(session, scenario.run_id, "S0", Decision.UNKNOWN, "newer")
        session.commit()
        with pytest.raises(ClearStaleError):
            _clear(session, scenario, shown.id)
        session.rollback()
        assert _state(session, scenario.run_id) is Resolution.HUMAN_UNKNOWN


def test_two_concurrent_clears_serialize_on_the_run_lock(
    session_factory: sessionmaker[Session],
) -> None:
    """Both hold the run row lock the routes take; the second waits, then
    finds nothing left to clear instead of writing a second set of REVOKEs."""
    with session_factory() as setup:
        scenario = _run(setup)
        row = _decide(setup, scenario.run_id, "S0", Decision.EXCLUDE, "race")
        setup.commit()

    def lock(session: Session) -> None:
        session.execute(
            select(PipelineRun).where(PipelineRun.id == scenario.run_id).with_for_update()
        ).scalar_one()

    errors: list[BaseException] = []

    def second() -> None:
        with session_factory() as other:
            try:
                lock(other)
                _clear(other, scenario, row.id, nonce="nonce-second")
                other.commit()
            except BaseException as exc:  # reported to the main thread
                errors.append(exc)

    with session_factory() as first:
        lock(first)
        _clear(first, scenario, row.id, nonce="nonce-first")
        thread = threading.Thread(target=second)
        thread.start()
        time.sleep(0.3)
        assert thread.is_alive()  # blocked on the run lock
        first.commit()
    thread.join(timeout=10)
    assert len(errors) == 1 and isinstance(errors[0], ClearStaleError)
    with session_factory() as check:
        assert _revokes(check, scenario.run_id) == 1


# --- Over HTTP: auth, CSRF, payload, exports and Explore ---


@pytest.fixture()
def client(session_factory: sessionmaker[Session], tmp_path: Path) -> TestClient:
    settings = Settings(
        voxint_user=CREDS[0],
        voxint_password=CREDS[1],
        media_root=tmp_path,
        review_claim_ttl_seconds=600,
        csrf_secret=_CSRF_KEY,
        UNDO_GRACE_SECONDS=300,
    )
    test_client = TestClient(create_app(settings=settings, session_factory=session_factory))
    test_client.auth = CREDS
    seed_onboarded(session_factory)
    return test_client


def _post_clear(
    client: TestClient,
    run_id: uuid.UUID,
    token: str,
    decision_id: str,
    *,
    label: str = "S1",
    csrf: str | None = None,
    nonce: str | None = None,
) -> tuple[int, dict[str, object]]:
    resp = client.post(
        f"/review/{run_id}/labels/{label}/clear",
        data={
            "rematch_seen": 0,
            "token": token,
            "csrf_token": csrf if csrf is not None else mint_csrf_token(_CSRF_KEY, CSRF_CLAIM),
            "decision_id": decision_id,
            "nonce": nonce or uuid.uuid4().hex,
        },
    )
    body: dict[str, object] = resp.json()
    return resp.status_code, body


def _label(body: dict[str, object], label: str) -> dict[str, object]:
    labels = body["labels"]
    assert isinstance(labels, list)
    found: dict[str, object] = next(item for item in labels if item["label"] == label)
    return found


def test_the_clear_route_returns_the_voice_to_no_ruling(
    client: TestClient, session_factory: sessionmaker[Session], tmp_path: Path
) -> None:
    with session_factory() as session:
        run_id = seed_run(session, tmp_path)
        alice = _speaker(session, "Alice Existing")
        session.commit()
    token = claim_token(client, run_id)
    resp = client.post(
        f"/review/{run_id}/labels/S1/decision",
        data={"rematch_seen": 0, "token": token, "nonce": uuid.uuid4().hex, "action": "assign",
              "speaker_id": str(alice)},
    )
    assert resp.status_code == 200
    ruled = _label(resp.json(), "S1")
    clear = ruled["clearRuling"]
    assert isinstance(clear, dict) and clear["blocked"] is None
    decision_id = str(clear["decisionId"])

    with session_factory() as session:
        export = render_run_transcript(
            session, run_id, TranscriptFormat.TXT, text=TranscriptText.CORRECTED
        )
        assert "Alice Existing" in export
        hits = kwic_search(session, KWICFilters(query="back", speaker_id=alice))
        assert [row.run_id for row in hits.rows] == [run_id]

    # Auth: no CSRF token, then a wrong claim token. Neither writes.
    status, _ = _post_clear(client, run_id, token, decision_id, csrf="bogus")
    assert status == 403
    status, _ = _post_clear(client, run_id, str(uuid.uuid4()), decision_id)
    assert status == 409

    nonce = uuid.uuid4().hex
    status, body = _post_clear(client, run_id, token, decision_id, nonce=nonce)
    assert status == 200, body
    assert "undo" not in body
    after = _label(body, "S1")
    assert after["resolution"] == Resolution.UNRESOLVED.value
    assert after["clearRuling"] is None

    with session_factory() as session:
        export = render_run_transcript(
            session, run_id, TranscriptFormat.TXT, text=TranscriptText.CORRECTED
        )
        assert "Alice Existing" not in export
        assert kwic_search(session, KWICFilters(query="back", speaker_id=alice)).rows == []
        scenario = Scenario(
            run_id=run_id, media_id=session.get_one(PipelineRun, run_id).media_item_id,
            speaker_id=alice,
        )
        _assert_surfaces_agree(session, scenario, "after the route's clear")

    # A retry of the same request succeeds; a fresh one finds nothing to clear.
    status, _ = _post_clear(client, run_id, token, decision_id, nonce=nonce)
    assert status == 200
    status, body = _post_clear(client, run_id, token, decision_id)
    assert status == 409
    assert "no ruling to clear" in str(body["detail"])


def test_the_clear_route_refuses_with_the_reason(
    client: TestClient, session_factory: sessionmaker[Session], tmp_path: Path
) -> None:
    with session_factory() as session:
        run_id = seed_run(session, tmp_path)
        speaker = _speaker(session, "Merged Person")
        row = _decide(session, run_id, "S1", Decision.ASSIGN, "merge:abc12345:d:S1", speaker)
        session.commit()
        decision_id = str(row.id)
    token = claim_token(client, run_id)
    status, body = _post_clear(client, run_id, token, decision_id)
    assert status == 400
    assert "merging voices" in str(body["detail"])
    status, _ = _post_clear(client, run_id, token, decision_id, label="S9")
    assert status == 404
    status, _ = _post_clear(client, run_id, token, decision_id, nonce="bad:nonce-12")
    assert status == 422
