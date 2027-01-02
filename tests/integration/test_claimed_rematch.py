"""The re-match counter and the speaker-write precondition (#935 finding 2,
slice 1). Real Postgres, real app.

A re-match that rewrote a label bumps ``pipeline_runs.rematch_seq``; every
labels payload, the editor page and the heartbeat carry it; a speaker write
must post the value it last saw (``rematch_seen``) and is refused, with
nothing written, when it is missing or stale. A console write that loses a
deadlock is answered 409 ``busy`` and its retry lands once.
"""

from __future__ import annotations

import threading
import time
import uuid
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from httpx import Response
from sqlalchemy import func, select, text, update
from sqlalchemy.orm import Session, sessionmaker

from tests.integration.conftest import seed_onboarded
from tests.integration.test_auto_enroll import _add_turns, _make_run, _unit
from tests.integration.test_review_api import CREDS, claim_token, seed_run
from voxint.adjudication.slots import bracketed_snapshot, verify_claim
from voxint.api.app import create_app
from voxint.api.csrf import CSRF_CLAIM, mint_csrf_token
from voxint.config import Settings
from voxint.db.models import (
    AdjudicationDecision,
    PipelineRun,
    SegmentReviewState,
    Speaker,
    SpeakerEmbedding,
    TranscriptSegment,
)
from voxint.speakers.matching import MatchingGates
from voxint.speakers.propagation import (
    FAILED_PREFIX,
    propagate_run,
    propagate_tick,
    roster_fingerprint,
)

GATES = MatchingGates()
SPACE = "titanet-large-v2"
_CSRF_KEY = "review-api-test-csrf-key"


@pytest.fixture()
def client(session_factory: sessionmaker[Session], tmp_path: Path) -> Iterator[TestClient]:
    settings = Settings(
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


def _seq(factory: sessionmaker[Session], run_id: uuid.UUID) -> int:
    with factory() as s:
        value = s.scalar(select(PipelineRun.rematch_seq).where(PipelineRun.id == run_id))
        assert value is not None
        return value


def _bump(factory: sessionmaker[Session], run_id: uuid.UUID) -> None:
    """What a re-match that rewrote a label commits, without the roster work."""
    with factory() as s:
        s.execute(
            update(PipelineRun)
            .where(PipelineRun.id == run_id)
            .values(rematch_seq=PipelineRun.rematch_seq + 1)
        )
        s.commit()


def _speaker(session: Session, name: str, vector: list[float]) -> uuid.UUID:
    speaker = Speaker(display_name=name)
    session.add(speaker)
    session.flush()
    session.add(SpeakerEmbedding(speaker_id=speaker.id, embedding_space=SPACE, embedding=vector))
    session.flush()
    return speaker.id


def _decisions(factory: sessionmaker[Session], run_id: uuid.UUID) -> int:
    with factory() as s:
        return s.scalar(
            select(func.count())
            .select_from(AdjudicationDecision)
            .where(AdjudicationDecision.pipeline_run_id == run_id)
        ) or 0


def _decide(
    client: TestClient,
    run_id: uuid.UUID,
    token: str,
    *,
    rematch_seen: int | None,
    nonce: str | None = None,
) -> Response:
    data = {"token": token, "nonce": nonce or uuid.uuid4().hex, "action": "unknown"}
    if rematch_seen is not None:
        data["rematch_seen"] = str(rematch_seen)
    return client.post(f"/review/{run_id}/labels/S1/decision", data=data)


# --- The counter ---


def test_a_rematch_that_changes_a_label_bumps_the_counter_and_a_noop_does_not(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as s:
        earlier = _make_run(s)
        _add_turns(s, earlier, "S0", vector=_unit(0))
        s.commit()
        _speaker(s, "Alice", _unit(0))
        _speaker(s, "Carol", _unit(5))
        s.commit()
    [result] = propagate_tick(session_factory, GATES, multi_user=False)
    assert (result.outcome, result.labels) == ("rematched", 1)
    assert _seq(session_factory, earlier) == 1

    # A roster change that leaves this run's labels as they are: re-matched,
    # stamped, but the counter stays.
    with session_factory() as s:
        _speaker(s, "Dana", _unit(9))
        s.commit()
        before = s.get(PipelineRun, earlier)
        assert before is not None
        updated_at = before.updated_at
    [again] = propagate_tick(session_factory, GATES, multi_user=False)
    assert (again.outcome, again.labels) == ("rematched", 0)
    assert _seq(session_factory, earlier) == 1
    with session_factory() as s:
        run = s.get(PipelineRun, earlier)
        assert run is not None
        # Bookkeeping: the bump keeps updated_at, as the stamp does.
        assert run.updated_at == updated_at


def test_the_tutorial_run_is_stamped_and_not_bumped(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as s:
        tutorial = _make_run(s)
        _add_turns(s, tutorial, "S0", vector=_unit(0))
        s.commit()
        _speaker(s, "Alice", _unit(0))
        _speaker(s, "Carol", _unit(5))
        s.commit()
        fingerprint = roster_fingerprint(s, GATES)
        result = propagate_run(
            s, tutorial, GATES, fingerprint, multi_user=False, tutorial_run_id=tutorial
        )
        s.commit()
    assert result.outcome == "skipped"
    assert _seq(session_factory, tutorial) == 0


# --- Fresh reads ---


def test_a_locked_verify_sees_a_rematch_committed_while_it_waited(
    session_factory: sessionmaker[Session], tmp_path: Path
) -> None:
    with session_factory() as s:
        run_id = seed_run(s, tmp_path)
        token = uuid.uuid4()
        s.execute(
            update(PipelineRun)
            .where(PipelineRun.id == run_id)
            .values(
                review_claim_token=token,
                review_claimed_by="ben",
                review_claimed_at=func.now(),
                review_claim_expires_at=func.now() + text("interval '10 minutes'"),
            )
        )
        s.commit()

    waiter = session_factory()
    # Loaded before the wait: without populate_existing the identity map's
    # copy (rematch_seq 0) would come back after the lock is granted.
    preloaded = waiter.get(PipelineRun, run_id)
    assert preloaded is not None and preloaded.rematch_seq == 0
    holder = session_factory()
    holder.execute(
        select(PipelineRun.id).where(PipelineRun.id == run_id).with_for_update()
    ).one()
    holder.execute(
        update(PipelineRun)
        .where(PipelineRun.id == run_id)
        .values(rematch_seq=PipelineRun.rematch_seq + 1)
    )
    seen: list[int] = []

    def verify() -> None:
        seen.append(verify_claim(waiter, run_id, token, for_update=True).rematch_seq)

    thread = threading.Thread(target=verify)
    thread.start()
    time.sleep(0.5)
    assert thread.is_alive(), "verify_claim did not wait for the row lock"
    holder.commit()
    thread.join(timeout=10)
    holder.close()
    waiter.rollback()
    waiter.close()
    assert seen == [1]


def test_a_commit_between_snapshot_reads_rebuilds_the_snapshot(
    session_factory: sessionmaker[Session], tmp_path: Path
) -> None:
    with session_factory() as s:
        run_id = seed_run(s, tmp_path)
    builds: list[int] = []

    with session_factory() as s:

        def build() -> int:
            builds.append(1)
            if len(builds) == 1:
                _bump(session_factory, run_id)
            return len(builds)

        result, state = bracketed_snapshot(s, run_id, build)
    assert (result, state.seq) == (2, 1)


def test_a_counter_still_moving_reports_the_older_value(
    session_factory: sessionmaker[Session], tmp_path: Path
) -> None:
    with session_factory() as s:
        run_id = seed_run(s, tmp_path)
    with session_factory() as s:
        _, state = bracketed_snapshot(
            s, run_id, lambda: _bump(session_factory, run_id)
        )
    # Four builds (one plus three retries), each followed by a commit: the
    # value reported is the one read before the last build.
    assert _seq(session_factory, run_id) == 4
    assert state.seq == 3


# --- Payloads ---


def test_payloads_carry_the_sequence_and_the_last_good_check(
    client: TestClient, session_factory: sessionmaker[Session], tmp_path: Path
) -> None:
    with session_factory() as s:
        run_id = seed_run(s, tmp_path)
        run = s.get(PipelineRun, run_id)
        assert run is not None
        media_id = run.media_item_id
        run.rematch_seq = 3
        run.matched_roster_fingerprint = "abc"
        run.matched_roster_at = datetime(2027, 1, 1, 10, 7, tzinfo=UTC)
        s.commit()
    token = claim_token(client, run_id)

    labels = client.get(f"/review/{run_id}/labels").json()
    assert labels["rematchSeq"] == 3
    assert labels["matchedRosterAt"].startswith("2027-01-01T10:07:00")

    beat = client.post(
        f"/media/{media_id}/editor/refresh",
        data={
            "run_id": str(run_id),
            "token": token,
            "csrf_token": mint_csrf_token(_CSRF_KEY, CSRF_CLAIM),
        },
    )
    assert beat.status_code == 200, beat.text
    assert beat.json()["rematchSeq"] == 3

    # The heartbeat's value comes from its own UPDATE, not an earlier read.
    _bump(session_factory, run_id)
    with session_factory() as s:
        s.execute(
            update(PipelineRun)
            .where(PipelineRun.id == run_id)
            .values(matched_roster_fingerprint=FAILED_PREFIX + "abc")
        )
        s.commit()
    beat = client.post(
        f"/review/{run_id}/refresh",
        data={"token": token, "csrf_token": mint_csrf_token(_CSRF_KEY, CSRF_CLAIM)},
    )
    # A failed check leaves the last good check's time standing (#935 slice 3
    # review): the reasons on the cards still come from that check.
    assert beat.json()["rematchSeq"] == 4
    assert beat.json()["matchedRosterAt"].startswith("2027-01-01T10:07:00")

    page = client.get(f"/media/{media_id}/editor?run={run_id}&token={token}")
    assert page.status_code == 200
    assert '"rematchSeq": 4' in page.text or "&#34;rematchSeq&#34;: 4" in page.text

    plan = client.get(
        f"/review/{run_id}/labels/S1/name-plan",
        params={"token": token, "display_name": "Norma Newvoice", "rematch_seen": 4},
    )
    assert plan.status_code == 200, plan.text
    assert plan.json()["rematchSeq"] == 4


# --- The precondition ---


def test_a_speaker_write_without_rematch_seen_is_refused_as_reload(
    client: TestClient, session_factory: sessionmaker[Session], tmp_path: Path
) -> None:
    with session_factory() as s:
        run_id = seed_run(s, tmp_path)
    token = claim_token(client, run_id)

    resp = _decide(client, run_id, token, rematch_seen=None)

    assert resp.status_code == 409
    assert resp.headers["X-Voxint-Conflict"] == "reload"
    assert resp.json()["detail"] == (
        "This page is out of date. Reload to keep working. Nothing was saved."
    )
    assert _decisions(session_factory, run_id) == 0


def test_a_stale_rematch_seen_is_refused_with_the_fresh_labels(
    client: TestClient, session_factory: sessionmaker[Session], tmp_path: Path
) -> None:
    with session_factory() as s:
        run_id = seed_run(s, tmp_path)
    token = claim_token(client, run_id)
    _bump(session_factory, run_id)

    resp = _decide(client, run_id, token, rematch_seen=0)

    assert resp.status_code == 409
    assert resp.headers["X-Voxint-Conflict"] == "rematched"
    body = resp.json()
    assert body["rematchSeq"] == 1
    assert {label["label"] for label in body["labels"]} == {"S0", "S1"}
    assert body["segments"] and "speakers" in body
    assert _decisions(session_factory, run_id) == 0

    # The fresh sequence goes through.
    ok = _decide(client, run_id, token, rematch_seen=1)
    assert ok.status_code == 200, ok.text
    assert ok.json()["rematchSeq"] == 1
    assert _decisions(session_factory, run_id) == 1


def test_a_verify_is_a_speaker_write_and_a_text_edit_is_not(
    client: TestClient, session_factory: sessionmaker[Session], tmp_path: Path
) -> None:
    with session_factory() as s:
        run_id = seed_run(s, tmp_path)
        segment_id = s.scalars(
            select(TranscriptSegment.id)
            .where(TranscriptSegment.pipeline_run_id == run_id)
            .order_by(TranscriptSegment.segment_index)
        ).first()
    token = claim_token(client, run_id)
    _bump(session_factory, run_id)

    verify = client.post(
        f"/review/{run_id}/segments/{segment_id}/verify",
        data={"token": token, "rematch_seen": "0"},
    )
    assert verify.status_code == 409
    assert verify.headers["X-Voxint-Conflict"] == "rematched"
    with session_factory() as s:
        assert s.get(SegmentReviewState, segment_id) is None

    edit = client.post(
        f"/review/{run_id}/segments/{segment_id}/text",
        data={
            "token": token,
            "nonce": uuid.uuid4().hex,
            "text": "hello over there",
            "csrf_token": mint_csrf_token(_CSRF_KEY, CSRF_CLAIM),
        },
    )
    assert edit.status_code == 200, edit.text
    assert edit.json()["text"] == "hello over there"
    assert edit.json()["rematchSeq"] == 1


def test_a_writer_waiting_while_a_rematch_commits_is_refused(
    client: TestClient, session_factory: sessionmaker[Session], tmp_path: Path
) -> None:
    with session_factory() as s:
        run_id = seed_run(s, tmp_path)
    token = claim_token(client, run_id)
    # The re-match holds the run row and has bumped the counter, uncommitted.
    rematch = session_factory()
    rematch.execute(
        select(PipelineRun.id).where(PipelineRun.id == run_id).with_for_update()
    ).one()
    rematch.execute(
        update(PipelineRun)
        .where(PipelineRun.id == run_id)
        .values(rematch_seq=PipelineRun.rematch_seq + 1)
    )
    responses: list[Response] = []
    thread = threading.Thread(
        target=lambda: responses.append(_decide(client, run_id, token, rematch_seen=0))
    )
    thread.start()
    time.sleep(0.5)
    assert thread.is_alive(), "the write did not wait for the run lock"
    rematch.commit()
    rematch.close()
    thread.join(timeout=20)

    [resp] = responses
    assert resp.status_code == 409
    assert resp.headers["X-Voxint-Conflict"] == "rematched"
    assert _decisions(session_factory, run_id) == 0


# --- Lock-order victims ---


def test_a_rematch_behind_a_console_write_is_retried(
    session_factory: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("voxint.speakers.propagation.LOCK_TIMEOUT", "200ms")
    with session_factory() as s:
        earlier = _make_run(s)
        _add_turns(s, earlier, "S0", vector=_unit(0))
        s.commit()
        _speaker(s, "Alice", _unit(0))
        _speaker(s, "Carol", _unit(5))
        s.commit()
    # A console write holds the run row, as verify_claim(for_update=True) does.
    console = session_factory()
    console.execute(
        select(PipelineRun.id).where(PipelineRun.id == earlier).with_for_update()
    ).one()
    try:
        [result] = propagate_tick(session_factory, GATES, multi_user=False)
    finally:
        console.rollback()
        console.close()
    assert result.outcome == "retry"
    assert _seq(session_factory, earlier) == 0


def test_a_console_write_that_loses_a_deadlock_is_busy_and_its_retry_lands_once(
    client: TestClient, session_factory: sessionmaker[Session], tmp_path: Path
) -> None:
    with session_factory() as s:
        run_id = seed_run(s, tmp_path)
        speaker_id = s.scalars(select(Speaker.id)).one()
    token = claim_token(client, run_id)
    nonce = uuid.uuid4().hex

    def assign() -> Response:
        return client.post(
            f"/review/{run_id}/labels/S1/decision",
            data={
                "token": token,
                "nonce": nonce,
                "action": "assign",
                "speaker_id": str(speaker_id),
                "rematch_seen": "0",
            },
        )

    # The other side takes the two rows in the opposite order: the speaker,
    # then (once the write waits on it) the run. Postgres aborts the writer,
    # which has waited longest.
    other = session_factory()
    other.execute(text("SET LOCAL deadlock_timeout = '5s'"))
    other.execute(
        select(Speaker.id).where(Speaker.id == speaker_id).with_for_update()
    ).one()
    responses: list[Response] = []
    thread = threading.Thread(target=lambda: responses.append(assign()))
    thread.start()
    time.sleep(0.5)
    assert thread.is_alive(), "the write did not wait for the speaker row"
    other.execute(
        select(PipelineRun.id).where(PipelineRun.id == run_id).with_for_update()
    ).one()
    thread.join(timeout=20)
    other.rollback()
    other.close()

    [lost] = responses
    assert lost.status_code == 409, lost.text
    assert lost.headers["X-Voxint-Conflict"] == "busy"
    assert lost.json()["detail"] == "Voxint was updating this recording. Nothing was saved."
    assert _decisions(session_factory, run_id) == 0

    retried = assign()
    assert retried.status_code == 200, retried.text
    again = assign()
    assert again.status_code == 200, again.text
    assert _decisions(session_factory, run_id) == 1


# --- Review fixes: previews answer the checked value, reconcile payloads,
# busy on exempt writes, the editor page's own bracket ---


def _first_segment(factory: sessionmaker[Session], run_id: uuid.UUID) -> uuid.UUID:
    with factory() as s:
        segment_id = s.scalars(
            select(TranscriptSegment.id)
            .where(TranscriptSegment.pipeline_run_id == run_id)
            .order_by(TranscriptSegment.segment_index)
        ).first()
        assert segment_id is not None
        return segment_id


def test_a_merge_preview_moved_while_built_is_refused(
    client: TestClient,
    session_factory: sessionmaker[Session],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import voxint.api.routers.adjudication_api as api

    with session_factory() as s:
        run_id = seed_run(s, tmp_path)
        speaker_id = s.scalars(select(Speaker.id)).one()
    token = claim_token(client, run_id)
    form = {
        "token": token,
        "labels": ["S0", "S1"],
        "target": str(speaker_id),
        "rematch_seen": "0",
    }
    calm = client.post(f"/review/{run_id}/merge/preview", data=form)
    assert calm.status_code == 200, calm.text
    assert calm.json()["rematchSeq"] == 0

    real = api.preview_merge

    def preview_while_a_rematch_commits(*args: object, **kwargs: object) -> object:
        _bump(session_factory, run_id)
        return real(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(api, "preview_merge", preview_while_a_rematch_commits)
    moved = client.post(f"/review/{run_id}/merge/preview", data=form)
    assert moved.status_code == 409
    assert moved.headers["X-Voxint-Conflict"] == "rematched"
    assert moved.json()["rematchSeq"] == 1


def test_a_name_plan_answers_the_checked_value_or_is_refused(
    client: TestClient,
    session_factory: sessionmaker[Session],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import voxint.api.routers.adjudication_api as api

    with session_factory() as s:
        run_id = seed_run(s, tmp_path)
    token = claim_token(client, run_id)
    params = {"token": token, "display_name": "Norma Newvoice", "rematch_seen": 0}
    real = api.plan_naming

    def plan_while_a_rematch_commits(*args: object, **kwargs: object) -> object:
        _bump(session_factory, run_id)
        return real(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(api, "plan_naming", plan_while_a_rematch_commits)
    moved = client.get(f"/review/{run_id}/labels/S1/name-plan", params=params)
    assert moved.status_code == 409
    assert moved.headers["X-Voxint-Conflict"] == "rematched"
    assert moved.json()["rematchSeq"] == 1


def test_a_relabel_reconcile_carries_the_sequence(
    client: TestClient, session_factory: sessionmaker[Session], tmp_path: Path
) -> None:
    with session_factory() as s:
        run_id = seed_run(s, tmp_path)
    segment_id = _first_segment(session_factory, run_id)
    token = claim_token(client, run_id)
    with session_factory() as s:
        s.execute(update(PipelineRun).where(PipelineRun.id == run_id).values(rematch_seq=2))
        s.commit()
    resp = client.post(
        f"/review/{run_id}/segments/{segment_id}/relabel",
        data={"token": token, "nonce": uuid.uuid4().hex, "action": "inherit", "rematch_seen": "2"},
        headers={"Accept": "application/json"},
    )
    assert resp.status_code == 200, resp.text
    assert resp.json()["rematchSeq"] == 2
    assert "matchedRosterAt" in resp.json()


def test_a_text_save_that_loses_a_lock_is_busy_and_other_errors_stay_500(
    client: TestClient,
    session_factory: sessionmaker[Session],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from sqlalchemy.exc import OperationalError

    import voxint.api.routers.adjudication_api as api

    with session_factory() as s:
        run_id = seed_run(s, tmp_path)
    segment_id = _first_segment(session_factory, run_id)
    token = claim_token(client, run_id)

    def failing(sqlstate: str) -> object:
        class PgError(Exception):
            pass

        err = PgError("lost")
        err.sqlstate = sqlstate  # type: ignore[attr-defined]

        def raise_it(*_args: object, **_kwargs: object) -> None:
            raise OperationalError("UPDATE ...", {}, err)

        return raise_it

    def save() -> Response:
        return client.post(
            f"/review/{run_id}/segments/{segment_id}/text",
            data={
                "token": token,
                "nonce": uuid.uuid4().hex,
                "text": "hello over there",
                "csrf_token": mint_csrf_token(_CSRF_KEY, CSRF_CLAIM),
            },
        )

    # A text save is exempt from the precondition, but still a console
    # write: a lost lock is the transient 409 the editor retries.
    monkeypatch.setattr(api, "set_correction", failing("55P03"))
    busy = save()
    assert busy.status_code == 409
    assert busy.headers["X-Voxint-Conflict"] == "busy"

    monkeypatch.setattr(api, "set_correction", failing("42P01"))
    with TestClient(client.app, raise_server_exceptions=False) as quiet:
        quiet.auth = CREDS
        other = quiet.post(
            f"/review/{run_id}/segments/{segment_id}/text",
            data={
                "token": token,
                "nonce": uuid.uuid4().hex,
                "text": "hello over there",
                "csrf_token": mint_csrf_token(_CSRF_KEY, CSRF_CLAIM),
            },
        )
    assert other.status_code == 500
    assert "X-Voxint-Conflict" not in other.headers


def test_the_editor_page_reads_one_snapshot_a_rematch_cannot_split(
    client: TestClient,
    session_factory: sessionmaker[Session],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import voxint.api.routers.editor as editor

    with session_factory() as s:
        run_id = seed_run(s, tmp_path)
        run = s.get(PipelineRun, run_id)
        assert run is not None
        media_id = run.media_item_id
    real = editor.label_states
    calls: list[int] = []

    def states_while_a_rematch_commits(*args: object, **kwargs: object) -> object:
        calls.append(1)
        if len(calls) == 1:
            _bump(session_factory, run_id)
        return real(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(editor, "label_states", states_while_a_rematch_commits)
    page = client.get(f"/media/{media_id}/editor?run={run_id}")
    assert page.status_code == 200
    # Slice 3 reads the page in one REPEATABLE READ snapshot: the re-match
    # that committed mid-build is not in it, so there is nothing to rebuild,
    # and the page carries the rematchSeq its labels and lines were read at.
    # The editor's heartbeat then sees the newer value and refetches.
    assert len(calls) == 1
    assert '"rematchSeq": 0' in page.text or "&#34;rematchSeq&#34;: 0" in page.text
    with session_factory() as s:
        assert s.scalar(select(PipelineRun.rematch_seq).where(PipelineRun.id == run_id)) == 1


def test_a_merge_refusal_built_on_moved_labels_answers_with_fresh_ones(
    client: TestClient,
    session_factory: sessionmaker[Session],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import voxint.api.routers.adjudication_api as api

    with session_factory() as s:
        run_id = seed_run(s, tmp_path)
        speaker_id = s.scalars(select(Speaker.id)).one()
    token = claim_token(client, run_id)

    def refuse_while_a_rematch_commits(*_args: object, **_kwargs: object) -> object:
        _bump(session_factory, run_id)
        raise api.MergeError("those voices can't be merged")

    monkeypatch.setattr(api, "preview_merge", refuse_while_a_rematch_commits)
    resp = client.post(
        f"/review/{run_id}/merge/preview",
        data={
            "token": token,
            "labels": ["S0", "S1"],
            "target": str(speaker_id),
            "rematch_seen": "0",
        },
    )
    assert resp.status_code == 409
    assert resp.headers["X-Voxint-Conflict"] == "rematched"
    assert resp.json()["rematchSeq"] == 1
