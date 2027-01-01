"""Fixes from the shared naming path's High review, each pinned here.

Asset freshness across rename and undo, the fingerprint's asset state, replay
compatibility, links made after a rename, the popover's placeholder rename,
the bounded index relabel, the voice counter through auto-enrollment, lock
order under concurrency, and the cheap Lows (write-time ordering, concurrent
undos, a roster race in undo, JSON errors from the CLI).
"""

import json
import threading
import time
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select, text
from sqlalchemy.orm import Session, sessionmaker

from tests.integration.test_review_api import _CSRF_KEY, claim_token
from tests.integration.test_shared_naming import (
    WINDOWS,
    _seed_completed_run,
    case_twins,
    client,  # noqa: F401
    confirmed,
    name,
    person_called_voice_2,
    placeholder_in,
    undo,
)
from tests.integration.test_speaker_enrollment import GATES
from tests.integration.test_speakers_name_cli import cli_db, rule  # noqa: F401
from voxint.adjudication import naming
from voxint.adjudication.ledger import ConflictingReplayError
from voxint.adjudication.naming import (
    NamingError,
    NamingPlanChanged,
    plan_naming,
    rename_speaker_recorded,
    undo_naming,
)
from voxint.adjudication.resolver import Resolution, label_states
from voxint.adjudication.undo import UndoDriftError
from voxint.api.csrf import CSRF_CLAIM, CSRF_ROSTER_RENAME, mint_csrf_token
from voxint.cli import _engine_or_report as real_engine_or_report
from voxint.cli import main
from voxint.db.models import (
    Decision,
    RunAssetKind,
    Speaker,
    SpeakerNameEvent,
)
from voxint.enrichment import index_speakers
from voxint.enrichment.asset_jobs import kinds_needing_generation
from voxint.enrichment.run_assets import load_source, record_asset
from voxint.speakers.auto_enroll import auto_enroll_run
from voxint.speakers.matching import MatchingGates
from voxint.speakers.roster import RosterConflictError, merge_speakers

NOW = datetime(2026, 12, 1, tzinfo=UTC)


def summary(session: Session, run: uuid.UUID, text: str) -> None:
    record_asset(
        session,
        source=load_source(session, run),
        kind=RunAssetKind.SUMMARY,
        payload={"summary": text},
        payload_schema_version=1,
        producer="run_assets.llm",
        producer_version="2",
        model="test-model",
        idempotency_key=uuid.uuid4().hex,
        started_at=NOW,
        completed_at=NOW + timedelta(seconds=1),
    )


def stale(session: Session, run: uuid.UUID) -> bool:
    return RunAssetKind.SUMMARY in kinds_needing_generation(session, run)


# ---- Kimi High: asset freshness --------------------------------------------


def test_rename_records_assets_and_undo_restores_only_untouched_ones(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as s:
        run, _placeholder, others = placeholder_in(s)
        other = others[0]
        summary(s, run, "Voice 7 talks.")
        summary(s, other, "Voice 7 again.")
        s.commit()
        assert not stale(s, run) and not stale(s, other)
        plan = plan_naming(s, run, "SPEAKER_00", "Priya", existing="refuse")
        assert plan.asset_runs == 2
        outcome = name(s, run, "Priya", expected=plan.fingerprint)
        # Stale in the same transaction as the rename, here and elsewhere.
        assert stale(s, run) and stale(s, other)
        s.commit()
        event = s.get(SpeakerNameEvent, outcome.event_id)
        assert event is not None
        assert {(e["run"], e["kind"], e["fresh"]) for e in event.asset_snapshot} == {
            (str(run), RunAssetKind.SUMMARY.value, True),
            (str(other), RunAssetKind.SUMMARY.value, True),
        }
        # The other recording's summary is made again under the new name.
        summary(s, other, "Priya again.")
        s.commit()
        assert not stale(s, other)
        result = undo(s, outcome.event_id, run_id=run)
        s.commit()
        assert (result.assets_restored, result.assets_regenerated) == (1, 1)
        # Untouched: up to date again. Regenerated under "Priya": stays stale.
        assert not stale(s, run)
        assert stale(s, other)


def test_the_fingerprint_covers_the_assets_the_confirm_shows(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as s:
        run, _placeholder, others = placeholder_in(s)
        plan = plan_naming(s, run, "SPEAKER_00", "Priya", existing="refuse")
        assert plan.asset_runs == 0
        summary(s, others[0], "Made while the confirm was open.")
        s.commit()
        with pytest.raises(NamingPlanChanged) as changed:
            name(s, run, "Priya", expected=plan.fingerprint)
        s.rollback()
        assert changed.value.plan.asset_runs == 1


# ---- Kimi Mediums: replays --------------------------------------------------


def test_a_reused_nonce_with_another_name_is_a_conflict(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as s:
        run, placeholder, _ = placeholder_in(s)
        first = confirmed(s, run, "Priya", nonce="nonce-review-1")
        s.commit()
        replay = name(s, run, "Priya", nonce="nonce-review-1")
        assert replay.replay and replay.plan.action == "rename"
        assert replay.plan.old_name == "Voice 7" and replay.event_id == first.event_id
        with pytest.raises(ConflictingReplayError):
            name(s, run, "Priyanka", nonce="nonce-review-1")
        with pytest.raises(ConflictingReplayError):
            rename_speaker_recorded(
                s, placeholder, "Priya", run_id=run, operator="ben", user_id=None,
                idempotency_key="nonce-review-1", expected=None, windows=WINDOWS,
            )
        # A plain assignment's replay checks the name too.
        s.add_all([Speaker(display_name="Sam"), Speaker(display_name="Alex")])
        s.commit()
        name(s, run, "Sam", label="SPEAKER_01", nonce="nonce-review-2", existing="assign")
        s.commit()
        again = name(s, run, "Sam", label="SPEAKER_01", nonce="nonce-review-2", existing="assign")
        assert again.replay
        with pytest.raises(ConflictingReplayError):
            name(s, run, "Alex", label="SPEAKER_01", nonce="nonce-review-2", existing="assign")


def test_speakers_page_rename_with_a_reused_nonce_is_409(
    client: TestClient, session_factory: sessionmaker[Session]  # noqa: F811
) -> None:
    with session_factory() as s:
        sam, alex = Speaker(display_name="Sam"), Speaker(display_name="Alex")
        s.add_all([sam, alex])
        s.commit()
    csrf = mint_csrf_token(_CSRF_KEY, CSRF_ROSTER_RENAME)
    headers = {"accept": "application/json"}
    form = {"csrf_token": csrf, "nonce": "nonce-roster-1"}
    ok = client.post(f"/speakers/{sam.id}/rename", data={**form, "display_name": "Sam Lee"},
                     headers=headers)
    assert ok.status_code == 200
    reused = client.post(f"/speakers/{alex.id}/rename",
                         data={**form, "display_name": "Alex Kim"}, headers=headers)
    assert reused.status_code == 409
    with session_factory() as s:
        assert s.get(Speaker, alex.id).display_name == "Alex"  # type: ignore[union-attr]


# ---- Worker Medium 1: links made after the rename -----------------------------


def test_undo_refuses_when_the_voice_reached_another_recording_since(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as s:
        run, placeholder, _ = placeholder_in(s)
        outcome = confirmed(s, run, "Priya")
        s.commit()
        later = _seed_completed_run(s)
        rule(s, later, s.get(Speaker, placeholder), Decision.AUTO_ENROLL, evidence="linked")  # type: ignore[arg-type]
        s.commit()
        with pytest.raises(UndoDriftError, match="matched in another recording since"):
            undo(s, outcome.event_id, run_id=run)
        s.rollback()
        assert s.get(Speaker, placeholder).display_name == "Priya"  # type: ignore[union-attr]


# ---- Worker Medium 2: popover Rename on a placeholder -----------------------


def test_popover_rename_of_a_placeholder_rules_the_voice(
    client: TestClient, session_factory: sessionmaker[Session]  # noqa: F811
) -> None:
    with session_factory() as s:
        run, placeholder, _ = placeholder_in(s)
    token = claim_token(client, run)
    plan = client.get(
        f"/review/{run}/speakers/{placeholder}/rename-plan",
        params={"rematch_seen": 0, "token": token, "display_name": "Priya"},
    ).json()
    assert plan["label"] == "SPEAKER_00" and plan["needsConfirmation"] is True
    resp = client.post(
        f"/review/{run}/speakers/{placeholder}/rename",
        data={
            "rematch_seen": 0,
            "token": token,
            "csrf_token": mint_csrf_token(_CSRF_KEY, CSRF_CLAIM),
            "nonce": uuid.uuid4().hex,
            "display_name": "Priya",
            "expected": plan["fingerprint"],
        },
        headers={"accept": "application/json"},
    )
    assert resp.status_code == 200 and resp.json()["undo"]["kind"] == "name"
    with session_factory() as s:
        state = next(x for x in label_states(s, run) if x.label == "SPEAKER_00")
        assert state.resolution is Resolution.HUMAN_ASSIGN and state.speaker_name == "Priya"
        event = s.scalars(select(SpeakerNameEvent)).one()
        assert event.decision_id is not None and event.diarization_label == "SPEAKER_00"


# ---- Worker Medium 3: the index relabel stays within the rename's reach ------


def test_index_relabel_reads_only_the_speakers_recordings(
    session_factory: sessionmaker[Session],
) -> None:
    from tests.integration.test_shared_naming import _index_run

    with session_factory() as s:
        run, _placeholder, _ = placeholder_in(s, name="Voice 2", linked_runs=0)
        stranger = _seed_completed_run(s)  # its SPEAKER_01 also reads "Voice 2"
        _index_run(s, run)
        _index_run(s, stranger)
        s.commit()
        assert index_speakers.indexed_runs(s, {run}) == {run}
        assert index_speakers.indexed_runs(s, set()) == set()


# ---- Worker Medium 4: the counter through auto-enrollment, lock order -------


def _voice_run(session: Session, dim: int) -> uuid.UUID:
    from tests.integration.test_auto_enroll import _add_turns, _make_run, _unit

    run = _make_run(session)
    _add_turns(session, run, "S0", vector=_unit(dim))
    return run


def test_auto_enroll_never_reuses_a_renamed_voice_number(
    session_factory: sessionmaker[Session],
) -> None:
    gates = MatchingGates()
    with session_factory() as s:
        first = _voice_run(s, 0)
        s.commit()
        auto_enroll_run(s, first, gates)
        s.commit()
        voice = s.scalars(select(Speaker)).one()
        assert voice.display_name == "Voice 1"
        plan = plan_naming(s, first, "S0", "Priya", existing="refuse")
        name(s, first, "Priya", label="S0", expected=plan.fingerprint)
        s.commit()
        second = _voice_run(s, 1)
        s.commit()
        auto_enroll_run(s, second, gates)
        s.commit()
        names = sorted(sp.display_name for sp in s.scalars(select(Speaker)))
        assert names == ["Priya", "Voice 2"]
        # A hand-made "Voice 9" lifts the floor: the next one is 10.
        s.add(Speaker(display_name="Voice 9"))
        third = _voice_run(s, 2)
        s.commit()
        auto_enroll_run(s, third, gates)
        s.commit()
        assert "Voice 10" in {sp.display_name for sp in s.scalars(select(Speaker))}


def _in_thread(fn: Any) -> tuple[threading.Thread, dict[str, Any]]:
    box: dict[str, Any] = {}

    def run() -> None:
        try:
            box["result"] = fn()
        except Exception as exc:  # the test inspects it
            box["error"] = exc

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    return thread, box


def test_naming_waits_for_a_merge_holding_the_speaker_and_sees_it(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as s:
        run, placeholder, _ = placeholder_in(s, linked_runs=0)
        sam = Speaker(display_name="Sam")
        s.add(sam)
        s.commit()
        plan = plan_naming(s, run, "SPEAKER_00", "Priya", existing="refuse")
    holder = session_factory()
    merge_speakers(holder, placeholder, sam.id)  # holds the speaker rows, uncommitted

    def apply() -> Any:
        with session_factory() as s2:
            return name(s2, run, "Priya", expected=plan.fingerprint)

    thread, box = _in_thread(apply)
    time.sleep(0.5)
    assert thread.is_alive(), "naming did not wait for the speaker lock"
    holder.commit()
    holder.close()
    thread.join(10)
    # After the wait it reads the merged state: the plan changed (the voice is
    # Sam now), so nothing is renamed.
    assert isinstance(box.get("error"), NamingError)
    with session_factory() as s:
        assert s.get(Speaker, sam.id).display_name == "Sam"  # type: ignore[union-attr]
        assert s.scalars(select(SpeakerNameEvent)).all() == []


# ---- Cheap Lows ---------------------------------------------------------------


def test_name_events_order_by_write_time_within_a_transaction(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as s:
        sam = Speaker(display_name="Sam")
        s.add(sam)
        s.flush()
        first = rename_speaker_recorded(
            s, sam.id, "Sam Lee", run_id=None, operator="ben", user_id=None,
            idempotency_key=uuid.uuid4().hex, expected=None, windows=WINDOWS,
        )
        time.sleep(0.01)
        second = rename_speaker_recorded(
            s, sam.id, "Samuel", run_id=None, operator="ben", user_id=None,
            idempotency_key=uuid.uuid4().hex, expected=None, windows=WINDOWS,
        )
        s.commit()
        a = s.get(SpeakerNameEvent, first.event_id)
        b = s.get(SpeakerNameEvent, second.event_id)
        assert a is not None and b is not None and b.created_at > a.created_at
        with pytest.raises(UndoDriftError, match="renamed again since"):
            undo(s, first.event_id)


def test_two_undos_at_once_give_one_undo_and_one_replay(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as s:
        sam = Speaker(display_name="Sam")
        s.add(sam)
        s.flush()
        outcome = rename_speaker_recorded(
            s, sam.id, "Sam Lee", run_id=None, operator="ben", user_id=None,
            idempotency_key=uuid.uuid4().hex, expected=None, windows=WINDOWS,
        )
        s.commit()
    first = session_factory()
    undo(first, outcome.event_id)  # holds the speaker lock, uncommitted

    def second() -> Any:
        with session_factory() as s2:
            result = undo_naming(
                s2, outcome.event_id, operator="ben", user_id=None,
                idempotency_key=uuid.uuid4().hex, run_id=None, allow_decision=True,
            )
            s2.commit()
            return result

    thread, box = _in_thread(second)
    time.sleep(0.5)
    assert thread.is_alive()
    first.commit()
    first.close()
    thread.join(10)
    assert "error" not in box, box.get("error")
    assert box["result"].replay


def test_a_roster_race_in_undo_is_a_refusal_not_a_crash(
    session_factory: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    with session_factory() as s:
        sam = Speaker(display_name="Sam")
        s.add(sam)
        s.flush()
        outcome = rename_speaker_recorded(
            s, sam.id, "Sam Lee", run_id=None, operator="ben", user_id=None,
            idempotency_key=uuid.uuid4().hex, expected=None, windows=WINDOWS,
        )
        s.commit()

        def raced(*_args: object, **_kwargs: object) -> None:
            raise RosterConflictError("a speaker named 'Sam' already exists")

        monkeypatch.setattr(naming, "rename_speaker", raced)
        with pytest.raises(UndoDriftError, match="another voice is now called Sam"):
            undo(s, outcome.event_id)


def test_cli_json_errors_are_json(
    session_factory: sessionmaker[Session], capsys: pytest.CaptureFixture[str]
) -> None:
    with session_factory() as s:
        run = person_called_voice_2(s)
    assert main(["speakers", "name", str(run), "Voice 2", "Priya", "--json"]) == 2
    body = json.loads(capsys.readouterr().out)
    assert body["applied"] is False and "ambiguous" in body["error"]
    with session_factory() as s:
        twins = case_twins(s)
    assert main(["speakers", "name", str(twins), "priya", "Sam", "--json"]) == 2
    body = json.loads(capsys.readouterr().out)
    assert body["applied"] is False and "ambiguous" in body["error"]


def test_cli_undo_reports_asset_freshness(
    session_factory: sessionmaker[Session], capsys: pytest.CaptureFixture[str]
) -> None:
    with session_factory() as s:
        run, _placeholder, _ = placeholder_in(s, linked_runs=0)
        summary(s, run, "Voice 7 talks.")
        s.commit()
        outcome = confirmed(s, run, "Priya")
        s.commit()
    assert main(["speakers", "undo-name", str(outcome.event_id)]) == 0
    assert "1 up to date again, 0 made again" in capsys.readouterr().out



# ---- Round 2 ------------------------------------------------------------------


def _drop_run(session: Session, run: uuid.UUID) -> None:
    """Delete a run and the rows that hang off it, as a purge would."""
    for table in ("transcript_segments", "diarization_turns"):
        session.execute(text(f"DELETE FROM {table} WHERE pipeline_run_id = :r"), {"r": run})
    session.execute(text("DELETE FROM pipeline_runs WHERE id = :r"), {"r": run})


def test_name_events_never_block_deleting_a_run_and_keep_its_id(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as s:
        run = _seed_completed_run(s)
        sam = Speaker(display_name="Sam")
        s.add(sam)
        s.flush()
        outcome = rename_speaker_recorded(
            s, sam.id, "Sam Lee", run_id=run, operator="ben", user_id=None,
            idempotency_key=uuid.uuid4().hex, expected=None, windows=WINDOWS,
        )
        s.commit()
        _drop_run(s, run)
        s.commit()
        event = s.get(SpeakerNameEvent, outcome.event_id)
        assert event is not None and event.pipeline_run_id == run
        with pytest.raises(UndoDriftError, match="the recording this rename was made in has"):
            undo(s, outcome.event_id)
        s.rollback()
        assert s.get(Speaker, sam.id).display_name == "Sam Lee"  # type: ignore[union-attr]


def test_name_events_never_block_deleting_their_decision(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as s:
        run, _placeholder, _ = placeholder_in(s, linked_runs=0)
        outcome = confirmed(s, run, "Priya")
        s.commit()
        # The ledger is append-only; a maintenance purge would lift its guard.
        s.execute(text("ALTER TABLE adjudication_decisions DISABLE TRIGGER USER"))
        s.execute(text("DELETE FROM adjudication_decisions WHERE id = :d"),
                  {"d": outcome.decision_id})
        s.execute(text("ALTER TABLE adjudication_decisions ENABLE TRIGGER USER"))
        s.commit()
        event = s.get(SpeakerNameEvent, outcome.event_id)
        assert event is not None and event.decision_id == outcome.decision_id
        with pytest.raises(UndoDriftError, match="the ruling this rename came from has been"):
            undo(s, outcome.event_id, run_id=run)


def _popover_rename(
    client: TestClient,  # noqa: F811
    run: uuid.UUID, speaker: uuid.UUID, token: str, *,
    nonce: str, label: str | None = None, expected: str | None = None,
) -> Any:
    data = {
        "token": token,
        "csrf_token": mint_csrf_token(_CSRF_KEY, CSRF_CLAIM),
        "nonce": nonce,
        "display_name": "Priya",
        "rematch_seen": "0",
    }
    if label:
        data["label"] = label
    if expected:
        data["expected"] = expected
    return client.post(
        f"/review/{run}/speakers/{speaker}/rename", data=data,
        headers={"accept": "application/json"},
    )


def test_a_retried_popover_rename_of_a_placeholder_replays(
    client: TestClient, session_factory: sessionmaker[Session]  # noqa: F811
) -> None:
    with session_factory() as s:
        run, placeholder, _ = placeholder_in(s, linked_runs=0)
    token = claim_token(client, run)
    plan = client.get(
        f"/review/{run}/speakers/{placeholder}/rename-plan",
        params={"rematch_seen": 0, "token": token, "display_name": "Priya"},
    ).json()
    first = _popover_rename(client, run, placeholder, token, nonce="nonce-pop-1",
                            expected=plan["fingerprint"])
    assert first.status_code == 200
    again = _popover_rename(client, run, placeholder, token, nonce="nonce-pop-1",
                            expected=plan["fingerprint"])
    assert again.status_code == 200
    with session_factory() as s:
        assert len(s.scalars(select(SpeakerNameEvent)).all()) == 1


def test_popover_rename_names_the_voice_it_was_opened_on(
    client: TestClient, session_factory: sessionmaker[Session]  # noqa: F811
) -> None:
    with session_factory() as s:
        run, placeholder, _ = placeholder_in(s, linked_runs=0)
        rule(s, run, s.get(Speaker, placeholder), Decision.AUTO_ENROLL,  # type: ignore[arg-type]
             label="SPEAKER_01", evidence="linked")
        s.commit()
    token = claim_token(client, run)
    plan = client.get(
        f"/review/{run}/speakers/{placeholder}/rename-plan",
        params={"rematch_seen": 0, "token": token, "display_name": "Priya", "label": "SPEAKER_01"},
    ).json()
    assert plan["label"] == "SPEAKER_01"
    resp = _popover_rename(client, run, placeholder, token, nonce=uuid.uuid4().hex,
                           label="SPEAKER_01", expected=plan["fingerprint"])
    assert resp.status_code == 200
    with session_factory() as s:
        states = {x.label: x.resolution for x in label_states(s, run)}
        assert states["SPEAKER_01"] is Resolution.HUMAN_ASSIGN
        assert states["SPEAKER_00"] is Resolution.AUTO_ENROLL


def test_cli_json_reports_early_failures_as_json(
    session_factory: sessionmaker[Session],
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run = uuid.uuid4()
    assert main(["speakers", "name", str(run), "SPEAKER_00", "--json"]) == 2
    assert json.loads(capsys.readouterr().out)["error"] == "provide both voice and name"

    def broken(**_kwargs: object) -> None:
        raise RuntimeError("bad url with secret")

    monkeypatch.setattr("voxint.db.session.build_engine", broken)
    monkeypatch.setattr("voxint.cli._engine_or_report", real_engine_or_report)
    code = main(["speakers", "name", str(run), "SPEAKER_00", "Priya", "--json"])
    body = json.loads(capsys.readouterr().out)
    assert code == 2 and body["applied"] is False
    assert "secret" not in body["error"] and "DATABASE_URL" in body["error"]


def test_undo_answers_say_what_happened_to_summaries(
    client: TestClient, session_factory: sessionmaker[Session]  # noqa: F811
) -> None:
    with session_factory() as s:
        run, _placeholder, _ = placeholder_in(s, linked_runs=0)
        summary(s, run, "Voice 7 talks.")
        s.commit()
        outcome = confirmed(s, run, "Priya")
        s.commit()
    token = claim_token(client, run)
    resp = client.post(
        f"/review/{run}/undo/name",
        data={"token": token, "csrf_token": mint_csrf_token(_CSRF_KEY, CSRF_CLAIM),
              "event_id": str(outcome.event_id), "nonce": f"undo:{outcome.event_id}"},
        headers={"accept": "application/json"},
    )
    assert resp.status_code == 200
    assert resp.json()["undone"] == {
        "assetsRestored": 1, "assetsRegenerated": 0,
        "note": "1 summary or topic list is up to date again.",
    }


def test_speakers_page_undo_notice_says_what_happened_to_summaries(
    client: TestClient, session_factory: sessionmaker[Session]  # noqa: F811
) -> None:
    with session_factory() as s:
        run = _seed_completed_run(s)
        sam = Speaker(display_name="Sam")
        s.add(sam)
        s.flush()
        rule(s, run, sam)
        summary(s, run, "Sam talks.")
        s.commit()
        outcome = rename_speaker_recorded(
            s, sam.id, "Sam Lee", run_id=None, operator="ben", user_id=None,
            idempotency_key=uuid.uuid4().hex, expected=None, windows=WINDOWS,
        )
        s.commit()
    undone = client.post(
        f"/speakers/name-events/{outcome.event_id}/undo",
        data={"csrf_token": mint_csrf_token(_CSRF_KEY, CSRF_ROSTER_RENAME)},
        follow_redirects=False,
    )
    assert undone.status_code == 303
    page = client.get(undone.headers["location"])
    assert "Sam Lee is Sam again" in page.text
    assert "1 summary or topic list is up to date again." in page.text


def test_a_replay_with_the_name_in_another_case_is_a_conflict(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as s:
        run, _placeholder, _ = placeholder_in(s, linked_runs=0)
        confirmed(s, run, "Priya", nonce="nonce-case-1")
        s.commit()
        assert name(s, run, "Priya", nonce="nonce-case-1").replay
        with pytest.raises(ConflictingReplayError):
            name(s, run, "PRIYA", nonce="nonce-case-1")


def test_a_label_replay_must_be_for_the_same_speaker(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as s:
        run, placeholder, _ = placeholder_in(s, linked_runs=0)
        confirmed(s, run, "Priya", nonce="nonce-who-1")
        s.commit()
        assert (
            naming.placeholder_label(s, run, placeholder, idempotency_key="nonce-who-1")
            == "SPEAKER_00"
        )
        other = Speaker(display_name="Sam")
        s.add(other)
        s.flush()
        # The nonce belongs to another speaker's naming: no early match here.
        assert naming.placeholder_label(s, run, other.id, idempotency_key="nonce-who-1") is None
        with pytest.raises(ConflictingReplayError):
            naming.name_label(
                s, run, "SPEAKER_00", "Priya", operator="ben", user_id=None,
                idempotency_key="nonce-who-1", existing="refuse", expected=None,
                gates=GATES, windows=WINDOWS, activity_enabled=False,
                speaker_id=other.id,
            )


def test_popover_rename_reusing_another_speakers_nonce_is_409(
    client: TestClient, session_factory: sessionmaker[Session]  # noqa: F811
) -> None:
    with session_factory() as s:
        run, _placeholder, _ = placeholder_in(s, linked_runs=0)
        confirmed(s, run, "Priya", nonce="nonce-pop-other")
        sam = Speaker(display_name="Sam")
        s.add(sam)
        s.flush()
        rule(s, run, sam, label="SPEAKER_01")
        s.commit()
        sam_id = sam.id
    token = claim_token(client, run)
    resp = _popover_rename(client, run, sam_id, token, nonce="nonce-pop-other")
    assert resp.status_code == 409
    assert "X-Voxint-Conflict" not in resp.headers
    with session_factory() as s:
        assert s.get(Speaker, sam_id).display_name == "Sam"  # type: ignore[union-attr]
        assert len(s.scalars(select(SpeakerNameEvent)).all()) == 1
