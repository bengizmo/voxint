"""Slice 2 of #935: claimed recordings are re-matched, and say so.

Single-operator, an open editor no longer holds its recording back from
speaker propagation: the tick re-matches it and bumps ``rematch_seq`` (the
editor adopts the change, slice 1). Multi-user mode keeps the old skip. A
voice the tick grounds to a person is announced once, as a
``speaker_recognised`` activity row, and shown on Home.
"""

from __future__ import annotations

import math
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from httpx import Response
from sqlalchemy import create_engine, delete, select, text, update
from sqlalchemy.orm import Session, sessionmaker

from tests.integration.conftest import seed_onboarded
from tests.integration.test_auto_enroll import _add_turns, _make_run, _unit
from tests.integration.test_review_api import CREDS, claim_token, seed_run
from voxint.adjudication.resolver import Resolution, label_states
from voxint.api.app import create_app
from voxint.api.csrf import CSRF_CLAIM, CSRF_ROSTER_EMBEDDING_DELETE, mint_csrf_token
from voxint.cli import main
from voxint.config import Settings
from voxint.db.models import (
    ActivityEvent,
    ActivityKind,
    MediaItem,
    PipelineRun,
    RunStatus,
    Speaker,
    SpeakerAssignment,
    SpeakerEmbedding,
)
from voxint.speakers.matching import MatchingGates
from voxint.speakers.propagation import (
    PROPAGATE_LOCK_KEY,
    propagate_run,
    propagate_tick,
    recognition_key,
    roster_fingerprint,
    stale_run_ids,
    tick_from_settings,
)

GATES = MatchingGates()
SPACE = "titanet-large-v2"


def _speaker(session: Session, name: str, vector: list[float]) -> uuid.UUID:
    speaker = Speaker(display_name=name)
    session.add(speaker)
    session.flush()
    session.add(SpeakerEmbedding(speaker_id=speaker.id, embedding_space=SPACE, embedding=vector))
    session.flush()
    return speaker.id


def _recording(
    factory: sessionmaker[Session],
    *,
    label: str = "S0",
    vector: list[float] | None = None,
    name: str = "meeting.wav",
) -> uuid.UUID:
    with factory() as s:
        run_id = _make_run(s)
        run = s.get(PipelineRun, run_id)
        assert run is not None
        media = s.get(MediaItem, run.media_item_id)
        assert media is not None
        media.source_path = f"incoming/{uuid.uuid4()}/{name}"
        _add_turns(s, run_id, label, vector=vector or _unit(0))
        s.commit()
        return run_id


def _name_alice(factory: sessionmaker[Session]) -> uuid.UUID:
    """Two people, so the margin gate applies and unit(0) grounds to Alice."""
    with factory() as s:
        alice = _speaker(s, "Alice", _unit(0))
        _speaker(s, "Carol", _unit(5))
        s.commit()
        return alice


def _claim(factory: sessionmaker[Session], run_id: uuid.UUID) -> None:
    now = datetime.now(UTC)
    with factory() as s:
        s.execute(
            update(PipelineRun)
            .where(PipelineRun.id == run_id)
            .values(
                review_claim_token=uuid.uuid4(),
                review_claimed_by="ben",
                review_claimed_at=now,
                review_claim_expires_at=now + timedelta(minutes=10),
            )
        )
        s.commit()


def _seq(factory: sessionmaker[Session], run_id: uuid.UUID) -> int:
    with factory() as s:
        value = s.scalar(select(PipelineRun.rematch_seq).where(PipelineRun.id == run_id))
        assert value is not None
        return value


def _recognitions(factory: sessionmaker[Session]) -> list[ActivityEvent]:
    with factory() as s:
        return list(
            s.scalars(
                select(ActivityEvent).where(
                    ActivityEvent.kind == ActivityKind.SPEAKER_RECOGNISED.value
                )
            )
        )


def test_single_operator_a_claimed_recording_is_rematched_and_its_counter_moves(
    session_factory: sessionmaker[Session],
) -> None:
    run_id = _recording(session_factory)
    _claim(session_factory, run_id)
    _name_alice(session_factory)
    with session_factory() as s:
        assert stale_run_ids(s, roster_fingerprint(s, GATES), 10, multi_user=False) == [run_id]
        assert stale_run_ids(s, roster_fingerprint(s, GATES), 10, multi_user=True) == []

    [result] = propagate_tick(session_factory, GATES, multi_user=False)
    assert (result.outcome, result.labels) == ("rematched", 1)
    assert _seq(session_factory, run_id) == 1


def test_in_multi_user_mode_a_claim_taken_after_selection_is_still_skipped(
    session_factory: sessionmaker[Session],
) -> None:
    run_id = _recording(session_factory)
    _name_alice(session_factory)
    with session_factory() as s:
        fingerprint = roster_fingerprint(s, GATES)
        assert stale_run_ids(s, fingerprint, 10, multi_user=True) == [run_id]
    # The operator opens the recording between the tick's selection and its lock.
    _claim(session_factory, run_id)
    with session_factory() as s:
        result = propagate_run(s, run_id, GATES, fingerprint, multi_user=True)
        s.commit()
    assert result.outcome == "skipped"
    assert _seq(session_factory, run_id) == 0


def test_a_recognition_is_announced_once_however_often_the_tick_runs(
    session_factory: sessionmaker[Session],
) -> None:
    run_id = _recording(session_factory, name="interview.wav")
    alice = _name_alice(session_factory)
    [result] = propagate_tick(session_factory, GATES, multi_user=False, activity=True)
    assert result.outcome == "rematched"
    [event] = _recognitions(session_factory)
    assert event.pipeline_run_id == run_id
    assert event.title == "Alice recognised in interview.wav"
    assert event.href.endswith(f"/editor?run={run_id}")
    with session_factory() as s:
        fingerprint = roster_fingerprint(s, GATES)
    assert event.occurrence_key == recognition_key(run_id, "S0", alice, fingerprint)

    # Nothing changed: a second tick is a no-op.
    assert propagate_tick(session_factory, GATES, multi_user=False, activity=True) == []
    # The same recognition against the same roster again (its assignment
    # cleared and the stamp reset): the occurrence key keeps it to one row.
    with session_factory() as s:
        s.execute(delete(SpeakerAssignment).where(SpeakerAssignment.pipeline_run_id == run_id))
        s.execute(
            update(PipelineRun)
            .where(PipelineRun.id == run_id)
            .values(matched_roster_fingerprint=None)
        )
        s.commit()
    [again] = propagate_tick(session_factory, GATES, multi_user=False, activity=True)
    assert (again.outcome, again.labels) == ("rematched", 1)
    assert len(_recognitions(session_factory)) == 1


def test_a_long_label_keeps_its_occurrence_key_inside_the_column(
    session_factory: sessionmaker[Session],
) -> None:
    label = "SPEAKER_" + "X" * 400
    run_id = _recording(session_factory, label=label)
    _name_alice(session_factory)
    propagate_tick(session_factory, GATES, multi_user=False, activity=True)
    [event] = _recognitions(session_factory)
    assert len(event.occurrence_key) == len("rematch:") + 64
    assert event.pipeline_run_id == run_id


def test_a_suggestion_is_not_announced(session_factory: sessionmaker[Session]) -> None:
    # Cosine 0.65 to Alice: past the suggestion gate, short of grounding.
    near = [0.0] * len(_unit(0))
    near[0], near[1] = 0.65, math.sqrt(1 - 0.65**2)
    _recording(session_factory, vector=near)
    _name_alice(session_factory)
    [result] = propagate_tick(session_factory, GATES, multi_user=False, activity=True)
    assert result.outcome == "rematched"
    assert _recognitions(session_factory) == []


def test_with_activity_off_no_recognition_is_written(
    session_factory: sessionmaker[Session],
) -> None:
    _recording(session_factory)
    _name_alice(session_factory)
    [result] = propagate_tick(session_factory, GATES, multi_user=False, activity=False)
    assert (result.outcome, result.labels) == ("rematched", 1)
    assert _recognitions(session_factory) == []


@pytest.mark.parametrize(("multi_user", "rematched"), [(False, True), (True, False)])
def test_the_settings_tick_reads_multi_user_and_activity(
    session_factory: sessionmaker[Session],
    tmp_path: Path,
    multi_user: bool,
    rematched: bool,
) -> None:
    run_id = _recording(session_factory)
    _claim(session_factory, run_id)
    _name_alice(session_factory)
    settings = Settings(
        voxint_user=CREDS[0],
        voxint_password=CREDS[1],
        media_root=tmp_path,
        voxint_multi_user=multi_user,
        console_activity_enabled=True,
    )
    results = tick_from_settings(session_factory, settings)
    assert [r.outcome for r in results] == (["rematched"] if rematched else [])
    assert len(_recognitions(session_factory)) == (1 if rematched else 0)


_CSRF_KEY = "review-api-test-csrf-key"  # claim_token mints with this key


def _client(
    session_factory: sessionmaker[Session], tmp_path: Path, *, activity: bool = True
) -> TestClient:
    settings = Settings(
        voxint_user=CREDS[0],
        voxint_password=CREDS[1],
        media_root=tmp_path,
        review_claim_ttl_seconds=600,
        csrf_secret=_CSRF_KEY,
        console_activity_enabled=activity,
        console_speakers_enabled=True,
    )
    test_client = TestClient(create_app(settings=settings, session_factory=session_factory))
    test_client.auth = CREDS
    seed_onboarded(session_factory)
    return test_client


@pytest.fixture()
def client(session_factory: sessionmaker[Session], tmp_path: Path) -> Iterator[TestClient]:
    yield _client(session_factory, tmp_path)


def test_home_lists_a_recognition_with_a_link_to_the_recording(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    run_id = _recording(session_factory, name="standup.wav")
    _name_alice(session_factory)
    propagate_tick(session_factory, GATES, multi_user=False, activity=True)
    resp = client.get("/")
    assert resp.status_code == 200
    assert "Alice recognised in standup.wav" in resp.text
    assert f"/editor?run={run_id}" in resp.text

    # A recording moved to the trash drops out of the feed.
    with session_factory() as s:
        run = s.get(PipelineRun, run_id)
        assert run is not None
        s.execute(
            update(MediaItem)
            .where(MediaItem.id == run.media_item_id)
            .values(trashed_at=datetime.now(UTC))
        )
        s.commit()
    assert "Alice recognised in" not in client.get("/").text


def test_the_cli_runs_one_tick_and_says_what_it_did(
    session_factory: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(
        "voxint.cli._engine_or_report",
        lambda **_kwargs: (create_engine(session_factory.kw["bind"].url), 0),
    )
    monkeypatch.setenv("VOXINT_USER", "synthetic-operator")
    monkeypatch.setenv("CONSOLE_ACTIVITY_ENABLED", "true")
    run_id = _recording(session_factory)
    _claim(session_factory, run_id)
    _name_alice(session_factory)

    assert main(["speakers", "propagate", "--once"]) == 0
    out = capsys.readouterr().out
    assert "checked 1 recording(s): 1 re-matched, 1 voice(s) changed" in out
    assert _seq(session_factory, run_id) == 1
    assert len(_recognitions(session_factory)) == 1

    assert main(["speakers", "propagate", "--once", "--json"]) == 0
    assert '"runs": 0' in capsys.readouterr().out


def _resolution(factory: sessionmaker[Session], run_id: uuid.UUID) -> Resolution:
    with factory() as s:
        [state] = [st for st in label_states(s, run_id, GATES) if st.label == "S0"]
        return state.resolution


def test_undoing_an_enrollment_tells_other_open_recordings(
    client: TestClient, session_factory: sessionmaker[Session], tmp_path: Path
) -> None:
    # B is open in another tab and heard as the voice A is about to name.
    other = _recording(session_factory)
    _claim(session_factory, other)
    with session_factory() as s:
        _speaker(s, "Carol", _unit(5))
        named_in = seed_run(s, tmp_path)
        s.commit()
    token = claim_token(client, named_in)
    enrolled = client.post(
        f"/review/{named_in}/labels/S0/enroll",
        data={"rematch_seen": "0", "token": token, "nonce": uuid.uuid4().hex,
              "display_name": "Alice"},
        headers={"accept": "application/json"},
    )
    assert enrolled.status_code == 200, enrolled.text
    propagate_tick(session_factory, GATES, multi_user=False)
    assert _resolution(session_factory, other) is Resolution.GROUNDED_COSINE
    seen = _seq(session_factory, other)

    undone = client.post(
        f"/review/{named_in}/undo/enroll",
        data={
            "token": token,
            "csrf_token": mint_csrf_token(_CSRF_KEY, CSRF_CLAIM),
            "decision_id": enrolled.json()["undo"]["decisionId"],
            "nonce": uuid.uuid4().hex,
        },
        headers={"accept": "application/json"},
    )
    assert undone.status_code == 200, undone.text
    # Alice is archived with her assignments: B's label is open again, and
    # its counter moved in the same transaction, so B's editor adopts it.
    assert _resolution(session_factory, other) is Resolution.UNRESOLVED
    assert _seq(session_factory, other) == seen + 1


def test_removing_a_sample_tells_the_recordings_it_grounded(
    session_factory: sessionmaker[Session],
) -> None:
    from voxint.speakers.roster import delete_embedding

    other = _recording(session_factory)
    _claim(session_factory, other)
    alice = _name_alice(session_factory)
    propagate_tick(session_factory, GATES, multi_user=False)
    assert _seq(session_factory, other) == 1
    with session_factory() as s:
        [sample] = s.scalars(
            select(SpeakerEmbedding.id).where(SpeakerEmbedding.speaker_id == alice)
        ).all()
        delete_embedding(s, alice, sample)
        s.commit()
    assert _resolution(session_factory, other) is Resolution.UNRESOLVED
    assert _seq(session_factory, other) == 2


# --- High review of slice 2: lock order, contention, merge, Home, CLI ---


def _hold(factory: sessionmaker[Session], run_id: uuid.UUID) -> Session:
    """Another transaction holding a run row, as a re-match or a console
    write on it does. The caller rolls it back."""
    other = factory()
    other.execute(text("SET LOCAL lock_timeout = '3s'"))
    other.execute(text("SET LOCAL deadlock_timeout = '5s'"))
    other.execute(select(PipelineRun.id).where(PipelineRun.id == run_id).with_for_update()).one()
    return other


def _blocked(factory: sessionmaker[Session], thread: threading.Thread) -> bool:
    """Whether *thread* is waiting for a row lock (polled for up to 10 s):
    alive alone could mean it has not reached its first lock yet."""
    deadline = time.monotonic() + 10
    with factory() as probe:
        while time.monotonic() < deadline and thread.is_alive():
            if probe.scalar(
                text(
                    "SELECT count(*) FROM pg_stat_activity"
                    " WHERE datname = current_database() AND wait_event_type = 'Lock'"
                )
            ):
                return True
            probe.rollback()
            time.sleep(0.05)
    return False


def _in_thread(call: Callable[[], Response]) -> tuple[threading.Thread, list[object]]:
    out: list[object] = []

    def run() -> None:
        try:
            out.append(call())
        except Exception as exc:  # the server error, kept for the assertion
            out.append(exc)

    thread = threading.Thread(target=run)
    thread.start()
    return thread, out


def test_a_sample_removal_locks_the_recordings_before_the_person(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    other_run = _recording(session_factory)
    alice = _name_alice(session_factory)
    propagate_tick(session_factory, GATES, multi_user=False)
    with session_factory() as s:
        [sample] = s.scalars(
            select(SpeakerEmbedding.id).where(SpeakerEmbedding.speaker_id == alice)
        ).all()
    # A re-match of the other recording holds its run and is about to read
    # Alice FOR SHARE (matching.py). The removal must wait for that run
    # before it takes Alice, or the two deadlock.
    rematch = _hold(session_factory, other_run)
    # From the speaker's page: the path that checks the form under the
    # speaker's lock before removing.
    thread, out = _in_thread(
        lambda: client.post(
            f"/speakers/{alice}/embeddings/{sample}/delete?return=profile",
            data={"csrf_token": mint_csrf_token(_CSRF_KEY, CSRF_ROSTER_EMBEDDING_DELETE)},
            follow_redirects=False,
        )
    )
    waited = _blocked(session_factory, thread)
    try:
        rematch.execute(
            select(Speaker.id).where(Speaker.id == alice).with_for_update(read=True)
        ).one()
    finally:
        rematch.rollback()
        rematch.close()
    thread.join(timeout=20)
    assert waited, "the removal did not wait for the recording"
    [resp] = out
    assert isinstance(resp, Response), resp
    assert resp.status_code == 303, resp.text
    assert _resolution(session_factory, other_run) is Resolution.UNRESOLVED
    assert _seq(session_factory, other_run) == 2


def _enrolled_and_heard_elsewhere(
    client: TestClient, session_factory: sessionmaker[Session], tmp_path: Path
) -> tuple[uuid.UUID, uuid.UUID, str, str, uuid.UUID]:
    """Alice enrolled in one recording and grounded in another (open) one:
    (named_in, other, token, enroll decision id, alice)."""
    other = _recording(session_factory)
    _claim(session_factory, other)
    with session_factory() as s:
        _speaker(s, "Carol", _unit(5))
        named_in = seed_run(s, tmp_path)
        s.commit()
    token = claim_token(client, named_in)
    enrolled = client.post(
        f"/review/{named_in}/labels/S0/enroll",
        data={
            "rematch_seen": "0",
            "token": token,
            "nonce": uuid.uuid4().hex,
            "display_name": "Alice",
        },
        headers={"accept": "application/json"},
    )
    assert enrolled.status_code == 200, enrolled.text
    propagate_tick(session_factory, GATES, multi_user=False)
    assert _resolution(session_factory, other) is Resolution.GROUNDED_COSINE
    with session_factory() as s:
        alice = s.scalars(select(Speaker.id).where(Speaker.display_name == "Alice")).one()
    return named_in, other, token, enrolled.json()["undo"]["decisionId"], alice


def _undo_enroll(
    client: TestClient, run_id: uuid.UUID, token: str, decision_id: str, nonce: str
) -> Response:
    return client.post(
        f"/review/{run_id}/undo/enroll",
        data={
            "token": token,
            "csrf_token": mint_csrf_token(_CSRF_KEY, CSRF_CLAIM),
            "decision_id": decision_id,
            "nonce": nonce,
        },
        headers={"accept": "application/json"},
    )


def _archived(factory: sessionmaker[Session], speaker_id: uuid.UUID) -> bool:
    with factory() as s:
        speaker = s.get(Speaker, speaker_id)
        assert speaker is not None
        return speaker.deleted_at is not None


def test_an_enrollment_undo_never_waits_for_another_recording(
    client: TestClient, session_factory: sessionmaker[Session], tmp_path: Path
) -> None:
    named_in, other, token, decision_id, alice = _enrolled_and_heard_elsewhere(
        client, session_factory, tmp_path
    )
    nonce = uuid.uuid4().hex
    # The undo already holds its own recording; waiting for the other one
    # could deadlock, so it is refused as busy and retried.
    holder = _hold(session_factory, other)
    thread, out = _in_thread(lambda: _undo_enroll(client, named_in, token, decision_id, nonce))
    thread.join(timeout=5)
    waited = thread.is_alive()
    holder.rollback()
    holder.close()
    thread.join(timeout=20)
    assert not waited, "the undo waited for another recording"
    [resp] = out
    assert isinstance(resp, Response), resp
    assert resp.status_code == 409, resp.text
    assert resp.headers["X-Voxint-Conflict"] == "busy"
    assert not _archived(session_factory, alice)

    retried = _undo_enroll(client, named_in, token, decision_id, nonce)
    assert retried.status_code == 200, retried.text
    assert _archived(session_factory, alice)
    assert _resolution(session_factory, other) is Resolution.UNRESOLVED


def test_an_enrollment_undo_under_a_long_rematch_read_is_busy_not_left_active(
    client: TestClient,
    session_factory: sessionmaker[Session],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from voxint.adjudication import undo

    monkeypatch.setattr(undo, "SPEAKER_LOCK_WAIT", "200ms")
    named_in, _other, token, decision_id, alice = _enrolled_and_heard_elsewhere(
        client, session_factory, tmp_path
    )
    nonce = uuid.uuid4().hex
    # A re-match elsewhere reads Alice FOR SHARE for longer than the undo
    # waits for her.
    reader = session_factory()
    reader.execute(select(Speaker.id).where(Speaker.id == alice).with_for_update(read=True)).one()
    try:
        resp = _undo_enroll(client, named_in, token, decision_id, nonce)
    finally:
        reader.rollback()
        reader.close()
    assert resp.status_code == 409, resp.text
    assert resp.headers["X-Voxint-Conflict"] == "busy"
    assert not _archived(session_factory, alice)

    retried = _undo_enroll(client, named_in, token, decision_id, nonce)
    assert retried.status_code == 200, retried.text
    assert _archived(session_factory, alice)


def test_an_enrollment_undo_waits_out_a_short_rematch_read(
    client: TestClient, session_factory: sessionmaker[Session], tmp_path: Path
) -> None:
    """Right after an enrollment the tick reads the new person FOR SHARE
    while it matches each recording, for a fraction of a second. The undo
    waits for that (speaker after runs is the lock order) and lands."""
    named_in, other, token, decision_id, alice = _enrolled_and_heard_elsewhere(
        client, session_factory, tmp_path
    )
    reader = session_factory()
    reader.execute(select(Speaker.id).where(Speaker.id == alice).with_for_update(read=True)).one()
    release = threading.Timer(0.5, lambda: (reader.rollback(), reader.close()))
    release.start()
    try:
        resp = _undo_enroll(client, named_in, token, decision_id, uuid.uuid4().hex)
    finally:
        release.join()
    assert resp.status_code == 200, resp.text
    assert _archived(session_factory, alice)
    assert _resolution(session_factory, other) is Resolution.UNRESOLVED


def test_a_merge_on_the_speakers_page_refuses_an_open_editors_stale_preview(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    from voxint.speakers.roster import merge_speakers

    open_run = _recording(session_factory)
    with session_factory() as s:
        _add_turns(s, open_run, "S1", vector=_unit(9), start_index=10)
        s.commit()
    alice = _name_alice(session_factory)
    with session_factory() as s:
        bob = _speaker(s, "Bob", _unit(20))
        s.commit()
    propagate_tick(session_factory, GATES, multi_user=False)
    token = claim_token(client, open_run)
    seen = _seq(session_factory, open_run)

    # Another tab merges Alice into Bob.
    with session_factory() as s:
        merge_speakers(s, alice, bob)
        s.commit()
    assert _seq(session_factory, open_run) == seen + 1

    resp = client.post(
        f"/review/{open_run}/merge/preview",
        data={
            "token": token,
            "labels": ["S0", "S1"],
            "target": str(alice),
            "rematch_seen": str(seen),
        },
    )
    assert resp.status_code == 409, resp.text
    assert resp.headers["X-Voxint-Conflict"] == "rematched"


def test_a_merge_locks_the_sources_recordings_before_the_speakers(
    session_factory: sessionmaker[Session],
) -> None:
    from voxint.speakers.roster import merge_speakers

    other_run = _recording(session_factory)
    alice = _name_alice(session_factory)
    with session_factory() as s:
        bob = _speaker(s, "Bob", _unit(20))
        s.commit()
    propagate_tick(session_factory, GATES, multi_user=False)
    rematch = _hold(session_factory, other_run)
    errors: list[BaseException] = []

    def merge() -> None:
        try:
            with session_factory() as s:
                merge_speakers(s, alice, bob)
                s.commit()
        except BaseException as exc:
            errors.append(exc)

    thread = threading.Thread(target=merge)
    thread.start()
    waited = _blocked(session_factory, thread)
    try:
        # The re-match now reads both people; the merge holds neither yet.
        rematch.execute(
            select(Speaker.id)
            .where(Speaker.id.in_([alice, bob]))
            .order_by(Speaker.id)
            .with_for_update(read=True)
        ).all()
    finally:
        rematch.rollback()
        rematch.close()
    thread.join(timeout=20)
    assert waited, "the merge did not wait for the recording"
    assert errors == []
    assert _seq(session_factory, other_run) == 2


def test_a_recording_gaining_a_match_under_the_persons_lock_is_refused_not_waited_for(
    session_factory: sessionmaker[Session],
) -> None:
    """An assignment committed after the runs were locked (the recheck
    under the speaker lock finds a run it does not hold)."""
    from voxint.speakers.roster import RosterBusyError, archive_speaker

    first = _recording(session_factory)
    alice = _name_alice(session_factory)
    propagate_tick(session_factory, GATES, multi_user=False)
    late = _recording(session_factory)
    with session_factory() as s:
        # The archive locked the runs it knew about: only `first`.
        known = frozenset({first})
        s.execute(select(PipelineRun.id).where(PipelineRun.id == first).with_for_update()).one()
        propagate_tick(session_factory, GATES, multi_user=False)  # grounds `late` meanwhile
        holder = _hold(session_factory, late)
        try:
            with pytest.raises(RosterBusyError):
                archive_speaker(s, alice, runs_locked=known)
        finally:
            holder.rollback()
            holder.close()
        s.rollback()
    assert not _archived(session_factory, alice)


def test_home_shows_recognitions_only_while_activity_is_on_and_for_the_current_run(
    session_factory: sessionmaker[Session], tmp_path: Path
) -> None:
    run_id = _recording(session_factory, name="standup.wav")
    _name_alice(session_factory)
    propagate_tick(session_factory, GATES, multi_user=False, activity=True)
    assert "Alice recognised in standup.wav" in _client(session_factory, tmp_path).get("/").text
    off = _client(session_factory, tmp_path, activity=False)
    assert "Alice recognised in" not in off.get("/").text

    # A re-run replaces the recording's run: the old recognition's link
    # would open the replaced run, so it drops out.
    with session_factory() as s:
        old = s.get(PipelineRun, run_id)
        assert old is not None
        s.add(PipelineRun(media_item_id=old.media_item_id, status=RunStatus.COMPLETED.value))
        s.commit()
    assert "Alice recognised in" not in _client(session_factory, tmp_path).get("/").text


def test_the_cli_says_when_another_pass_is_running(
    session_factory: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(
        "voxint.cli._engine_or_report",
        lambda **_kwargs: (create_engine(session_factory.kw["bind"].url), 0),
    )
    monkeypatch.setenv("VOXINT_USER", "synthetic-operator")
    run_id = _recording(session_factory)
    _name_alice(session_factory)
    beat = session_factory()
    beat.execute(text(f"SELECT pg_advisory_lock({PROPAGATE_LOCK_KEY})"))
    try:
        assert main(["speakers", "propagate", "--once"]) == 1
    finally:
        beat.execute(text(f"SELECT pg_advisory_unlock({PROPAGATE_LOCK_KEY})"))
        beat.close()
    assert (
        capsys.readouterr().out.strip()
        == "Another re-match pass is running; try again in a minute."
    )
    assert _seq(session_factory, run_id) == 0
    assert main(["speakers", "propagate", "--once"]) == 0


def test_a_recognition_with_no_name_to_show_is_skipped(
    session_factory: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    import dataclasses

    import voxint.adjudication.resolver as resolver

    states = resolver.label_states

    def nameless(
        session: Session, run_id: uuid.UUID, gates: MatchingGates | None = None
    ) -> list[resolver.LabelState]:
        return [
            dataclasses.replace(st, speaker_name=None)
            for st in states(session, run_id, gates=gates)
        ]

    _recording(session_factory)
    _name_alice(session_factory)
    monkeypatch.setattr(resolver, "label_states", nameless)
    [result] = propagate_tick(session_factory, GATES, multi_user=False, activity=True)
    assert (result.outcome, result.labels) == ("rematched", 1)
    assert _recognitions(session_factory) == []


def test_the_cli_says_when_every_stale_recording_is_open_elsewhere(
    session_factory: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(
        "voxint.cli._engine_or_report",
        lambda **_kwargs: (create_engine(session_factory.kw["bind"].url), 0),
    )
    monkeypatch.setenv("VOXINT_USER", "synthetic-operator")
    monkeypatch.setenv("VOXINT_MULTI_USER", "true")
    for _ in range(2):
        _claim(session_factory, _recording(session_factory))
    _name_alice(session_factory)
    assert main(["speakers", "propagate", "--once"]) == 0
    assert (
        capsys.readouterr().out.strip()
        == "No eligible recordings right now; 2 are open in someone else's editor."
    )
