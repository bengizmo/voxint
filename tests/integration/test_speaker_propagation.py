"""Speaker propagation (slice 7): naming carries over to earlier recordings."""

from __future__ import annotations

import dataclasses
import uuid
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import func, select, text
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session, sessionmaker

from tests.integration.test_auto_enroll import _add_turns, _make_run, _unit
from voxint.adjudication.ledger import record_decision
from voxint.adjudication.resolver import Resolution, label_states
from voxint.db.models import (
    AdjudicationDecision,
    Decision,
    MatchCandidate,
    MediaItem,
    PipelineRun,
    Speaker,
    SpeakerAssignment,
    SpeakerEmbedding,
)
from voxint.speakers import propagation
from voxint.speakers.auto_enroll import auto_enroll_run
from voxint.speakers.matching import MatchingGates
from voxint.speakers.propagation import (
    FAILED_PREFIX,
    PROPAGATE_LOCK_KEY,
    propagate_tick,
    roster_fingerprint,
)
from voxint.speakers.roster import archive_speaker

GATES = MatchingGates()
SPACE = "titanet-large-v2"


def _speaker(session: Session, name: str, vector: list[float]) -> uuid.UUID:
    speaker = Speaker(display_name=name)
    session.add(speaker)
    session.flush()
    session.add(SpeakerEmbedding(speaker_id=speaker.id, embedding_space=SPACE, embedding=vector))
    session.flush()
    return speaker.id


def _earlier_recording(session: Session, vector: list[float], label: str = "S0") -> uuid.UUID:
    run_id = _make_run(session)
    _add_turns(session, run_id, label, vector=vector)
    session.commit()
    return run_id


def _state(factory: sessionmaker[Session], run_id: uuid.UUID, label: str = "S0"):  # type: ignore[no-untyped-def]
    with factory() as s:
        return next(st for st in label_states(s, run_id, GATES) if st.label == label)


def _stamp(factory: sessionmaker[Session], run_id: uuid.UUID) -> str | None:
    with factory() as s:
        run = s.get(PipelineRun, run_id)
        assert run is not None
        return run.matched_roster_fingerprint


def test_naming_a_voice_settles_it_in_an_earlier_recording(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as s:
        earlier = _earlier_recording(s, _unit(0))
        assert _state(session_factory, earlier).resolution is Resolution.UNRESOLVED
        # Named later, from another recording: two people, so a margin applies.
        alice = _speaker(s, "Alice", _unit(0))
        _speaker(s, "Carol", _unit(5))
        s.commit()

    results = propagate_tick(session_factory, GATES, multi_user=False)

    assert [(r.run_id, r.outcome) for r in results] == [(earlier, "rematched")]
    state = _state(session_factory, earlier)
    assert state.resolution is Resolution.GROUNDED_COSINE
    assert state.speaker_id == alice
    # Matched against today's roster: the next tick has nothing to do.
    assert _stamp(session_factory, earlier) is not None
    assert propagate_tick(session_factory, GATES, multi_user=False) == []


def _candidate_rows(s: Session, run_id: uuid.UUID) -> set[tuple[object, ...]]:
    return {
        (m.id, m.diarization_label, m.top_speaker_id, m.created_at)
        for m in s.scalars(select(MatchCandidate).where(MatchCandidate.pipeline_run_id == run_id))
    } | {
        (a.id, a.diarization_label, a.speaker_id, a.created_at)
        for a in s.scalars(
            select(SpeakerAssignment).where(SpeakerAssignment.pipeline_run_id == run_id)
        )
    }


def test_a_ruled_voice_keeps_its_rows_until_the_ruling_is_cleared(
    session_factory: sessionmaker[Session],
) -> None:
    from voxint.adjudication.clear_ruling import clear_label_ruling

    with session_factory() as s:
        earlier = _earlier_recording(s, _unit(0))
        ruling = record_decision(
            s,
            pipeline_run_id=earlier,
            diarization_label="S0",
            decision=Decision.UNKNOWN,
            operator="ben",
            idempotency_key=f"k-{uuid.uuid4()}",
        )
        s.add(
            MatchCandidate(
                pipeline_run_id=earlier,
                diarization_label="S0",
                decision="ineligible",
                reason="no_roster",
                eligible_turns=4,
                eligible_seconds=32.0,
            )
        )
        alice = _speaker(s, "Alice", _unit(0))
        _speaker(s, "Carol", _unit(5))
        s.commit()
        before = _candidate_rows(s, earlier)
        ledger = s.scalar(select(func.count()).select_from(AdjudicationDecision))

    [result] = propagate_tick(session_factory, GATES, multi_user=False)

    assert (result.outcome, result.labels) == ("rematched", 0)
    assert _state(session_factory, earlier).resolution is Resolution.HUMAN_UNKNOWN
    with session_factory() as s:
        # What the machine showed when the person ruled stays on record.
        assert _candidate_rows(s, earlier) == before
        assert s.scalar(select(func.count()).select_from(AdjudicationDecision)) == ledger
        clear_label_ruling(
            s,
            earlier,
            "S0",
            expected_decision_id=ruling.id,
            operator="ben",
            nonce=f"n-{uuid.uuid4()}",
        )
        s.commit()
        # The clear moves the fingerprint, though no sample changed.
        assert _stamp(session_factory, earlier) != roster_fingerprint(s, GATES)

    [result] = propagate_tick(session_factory, GATES, multi_user=False)
    assert result.outcome == "rematched"
    state = _state(session_factory, earlier)
    assert state.resolution is Resolution.GROUNDED_COSINE
    assert state.speaker_id == alice


def test_an_unchanged_voice_is_not_rewritten(session_factory: sessionmaker[Session]) -> None:
    with session_factory() as s:
        earlier = _earlier_recording(s, _unit(0))
        _speaker(s, "Alice", _unit(0))
        _speaker(s, "Carol", _unit(5))
        s.commit()
    propagate_tick(session_factory, GATES, multi_user=False)
    with session_factory() as s:
        before = _candidate_rows(s, earlier)
        assert before
        # Someone unrelated joins: the roster moves, this voice's match does not.
        _speaker(s, "Dana", _unit(9))
        s.commit()

    [result] = propagate_tick(session_factory, GATES, multi_user=False)

    assert (result.outcome, result.labels) == ("rematched", 0)
    with session_factory() as s:
        assert _candidate_rows(s, earlier) == before
        assert _stamp(session_factory, earlier) == roster_fingerprint(s, GATES)


def test_archive_then_restore_before_a_tick_still_rematches(
    session_factory: sessionmaker[Session],
) -> None:
    from voxint.speakers.roster import restore_speaker

    with session_factory() as s:
        earlier = _earlier_recording(s, _unit(0))
        alice = _speaker(s, "Alice", _unit(0))
        _speaker(s, "Carol", _unit(5))
        s.commit()
    propagate_tick(session_factory, GATES, multi_user=False)
    assert _state(session_factory, earlier).speaker_id == alice
    with session_factory() as s:
        archive_speaker(s, alice)
        restore_speaker(s, alice)
        s.commit()
    # The archive deleted the grounding; the fingerprint is back where it was.
    assert _state(session_factory, earlier).resolution is Resolution.UNRESOLVED

    [result] = propagate_tick(session_factory, GATES, multi_user=False)
    assert result.outcome == "rematched"
    assert _state(session_factory, earlier).speaker_id == alice


def test_a_superseded_run_is_left_alone(session_factory: sessionmaker[Session]) -> None:
    with session_factory() as s:
        old = _earlier_recording(s, _unit(0))
        old_run = s.get(PipelineRun, old)
        assert old_run is not None
        newer = PipelineRun(media_item_id=old_run.media_item_id, status="completed")
        s.add(newer)
        s.flush()
        _add_turns(s, newer.id, "S0", vector=_unit(0))
        _speaker(s, "Alice", _unit(0))
        s.commit()
        newer_id = newer.id

    results = propagate_tick(session_factory, GATES, multi_user=False)

    assert [r.run_id for r in results] == [newer_id]
    assert _stamp(session_factory, old) is None


def test_a_running_auto_enroll_pass_ends_the_tick(session_factory: sessionmaker[Session]) -> None:
    from voxint.speakers.auto_enroll import LOCK_KEY

    with session_factory() as s:
        earlier = _earlier_recording(s, _unit(0))
        _speaker(s, "Alice", _unit(0))
        s.commit()
    with session_factory() as holder:
        holder.execute(text(f"SELECT pg_advisory_xact_lock({LOCK_KEY})"))
        [result] = propagate_tick(session_factory, GATES, multi_user=False)
        holder.rollback()
    assert result.outcome == "busy"
    assert _stamp(session_factory, earlier) is None


def test_a_grounded_voice_keeps_its_person_until_that_person_is_archived(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as s:
        alice = _speaker(s, "Alice", _unit(0))
        carol = _speaker(s, "Carol", _unit(5))
        earlier = _earlier_recording(s, _unit(5))
        # Grounded to Alice by an earlier match; today's roster says Carol.
        s.add(
            SpeakerAssignment(
                pipeline_run_id=earlier,
                diarization_label="S0",
                speaker_id=alice,
                method="cosine",
                confidence=0.9,
                grounded=True,
            )
        )
        s.commit()

    propagate_tick(session_factory, GATES, multi_user=False)
    assert _state(session_factory, earlier).speaker_id == alice

    with session_factory() as s:
        archive_speaker(s, alice)
        s.commit()
    propagate_tick(session_factory, GATES, multi_user=False)

    state = _state(session_factory, earlier)
    assert state.resolution is Resolution.GROUNDED_COSINE
    assert state.speaker_id == carol


def test_in_multi_user_mode_a_recording_under_review_waits_until_the_claim_ends(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as s:
        earlier = _earlier_recording(s, _unit(0))
        run = s.get(PipelineRun, earlier)
        assert run is not None
        run.review_claim_token = uuid.uuid4()
        run.review_claimed_by = "ben"
        run.review_claimed_at = datetime.now(UTC)
        run.review_claim_expires_at = datetime.now(UTC) + timedelta(minutes=10)
        _speaker(s, "Alice", _unit(0))
        _speaker(s, "Carol", _unit(5))
        s.commit()

    assert propagate_tick(session_factory, GATES, multi_user=True) == []
    assert _state(session_factory, earlier).resolution is Resolution.UNRESOLVED

    with session_factory() as s:
        run = s.get(PipelineRun, earlier)
        assert run is not None
        run.review_claim_expires_at = datetime.now(UTC) - timedelta(seconds=1)
        s.commit()
    [result] = propagate_tick(session_factory, GATES, multi_user=True)
    assert result.outcome == "rematched"
    assert _state(session_factory, earlier).resolution is Resolution.GROUNDED_COSINE


def test_trashed_and_tutorial_recordings_keep_their_matches(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as s:
        trashed = _earlier_recording(s, _unit(0))
        tutorial = _earlier_recording(s, _unit(0))
        run = s.get(PipelineRun, trashed)
        assert run is not None
        media = s.get(MediaItem, run.media_item_id)
        assert media is not None
        media.trashed_at = datetime.now(UTC)
        _speaker(s, "Alice", _unit(0))
        _speaker(s, "Carol", _unit(5))
        s.commit()

    results = propagate_tick(session_factory, GATES, multi_user=False, tutorial_run_id=tutorial)

    assert [(r.run_id, r.outcome) for r in results] == [(tutorial, "skipped")]
    assert _state(session_factory, tutorial).resolution is Resolution.UNRESOLVED
    assert _state(session_factory, trashed).resolution is Resolution.UNRESOLVED
    assert propagate_tick(session_factory, GATES, multi_user=False, tutorial_run_id=tutorial) == []


def test_a_failed_recording_waits_for_the_next_roster_change(
    session_factory: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    with session_factory() as s:
        earlier = _earlier_recording(s, _unit(0))
        _speaker(s, "Alice", _unit(0))
        _speaker(s, "Carol", _unit(5))
        s.commit()

        tried = roster_fingerprint(s, GATES)

    def boom(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("matcher broke")

    monkeypatch.setattr("voxint.speakers.reembed.refresh_run_matches", boom)
    [result] = propagate_tick(session_factory, GATES, multi_user=False)
    assert result.outcome == "failed"
    assert _stamp(session_factory, earlier) == FAILED_PREFIX + tried
    # Not retried in a loop against the same roster.
    assert propagate_tick(session_factory, GATES, multi_user=False) == []

    monkeypatch.undo()
    with session_factory() as s:
        _speaker(s, "Dana", _unit(9))
        s.commit()
    [result] = propagate_tick(session_factory, GATES, multi_user=False)
    assert result.outcome == "rematched"
    assert _state(session_factory, earlier).resolution is Resolution.GROUNDED_COSINE


def _checked_at(factory: sessionmaker[Session], run_id: uuid.UUID) -> datetime | None:
    with factory() as s:
        run = s.get(PipelineRun, run_id)
        assert run is not None
        return run.matched_roster_at


def test_a_failed_check_keeps_the_last_good_check_time(
    session_factory: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The editor's "When Voxint last checked" reads this time: a failed
    attempt rewrote no reasons, so it must not replace (or erase) the time
    of the check that did (#935 slice 3 review)."""
    with session_factory() as s:
        earlier = _earlier_recording(s, _unit(0))
        _speaker(s, "Alice", _unit(3))
        _speaker(s, "Carol", _unit(5))
        s.commit()
    [result] = propagate_tick(session_factory, GATES, multi_user=False)
    assert result.outcome == "rematched"
    good = _checked_at(session_factory, earlier)
    assert good is not None

    def boom(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("matcher broke")

    monkeypatch.setattr("voxint.speakers.reembed.refresh_run_matches", boom)
    with session_factory() as s:
        _speaker(s, "Dana", _unit(9))
        s.commit()
    [result] = propagate_tick(session_factory, GATES, multi_user=False)
    assert result.outcome == "failed"
    assert (_stamp(session_factory, earlier) or "").startswith(FAILED_PREFIX)
    assert _checked_at(session_factory, earlier) == good


def test_a_run_that_failed_waits_behind_healthy_ones(
    session_factory: sessionmaker[Session],
) -> None:
    """A failed attempt keeps the last good check's time (often none), which
    would otherwise sort it first after every roster change: runs that always
    fail must not take the batch from healthy stale ones (#935 slice 3)."""
    with session_factory() as s:
        failing = _earlier_recording(s, _unit(0))
        healthy = _earlier_recording(s, _unit(0))
        _speaker(s, "Alice", _unit(3))
        _speaker(s, "Carol", _unit(5))
        s.commit()
        old = roster_fingerprint(s, GATES)
        for run_id, fingerprint, at in (
            (failing, FAILED_PREFIX + old, None),
            (healthy, old, datetime(2027, 1, 1, 9, 0, tzinfo=UTC)),
        ):
            run = s.get(PipelineRun, run_id)
            assert run is not None
            run.matched_roster_fingerprint = fingerprint
            run.matched_roster_at = at
        _speaker(s, "Dana", _unit(9))
        s.commit()

    [result] = propagate_tick(session_factory, GATES, multi_user=False, max_runs=1)
    assert result.run_id == healthy


def test_the_tutorial_is_stamped_but_never_reads_as_checked(
    session_factory: sessionmaker[Session],
) -> None:
    """The walkthrough keeps its authored reasons, so it gets no check time,
    and a time 0.56 stamped on it is cleared."""
    with session_factory() as s:
        tutorial = _earlier_recording(s, _unit(0))
        run = s.get(PipelineRun, tutorial)
        assert run is not None
        run.matched_roster_fingerprint = "from-0.56"
        run.matched_roster_at = datetime(2026, 12, 31, 9, 0, tzinfo=UTC)
        _speaker(s, "Alice", _unit(0))
        _speaker(s, "Carol", _unit(5))
        s.commit()
        fingerprint = roster_fingerprint(s, GATES)
    propagate_tick(session_factory, GATES, multi_user=False, tutorial_run_id=tutorial)
    assert _stamp(session_factory, tutorial) == fingerprint
    assert _checked_at(session_factory, tutorial) is None


def test_a_tick_stops_at_its_run_ceiling(session_factory: sessionmaker[Session]) -> None:
    with session_factory() as s:
        runs = [_earlier_recording(s, _unit(0)) for _ in range(3)]
        _speaker(s, "Alice", _unit(0))
        _speaker(s, "Carol", _unit(5))
        s.commit()

    first = propagate_tick(session_factory, GATES, multi_user=False, max_runs=2)
    second = propagate_tick(session_factory, GATES, multi_user=False, max_runs=2)

    assert len(first) == 2
    assert {r.run_id for r in first} | {r.run_id for r in second} == set(runs)


def test_only_one_tick_runs_at_a_time(session_factory: sessionmaker[Session]) -> None:
    with session_factory() as s:
        _earlier_recording(s, _unit(0))
        _speaker(s, "Alice", _unit(0))
        s.commit()
    with session_factory() as holder:
        holder.execute(text(f"SELECT pg_advisory_lock({PROPAGATE_LOCK_KEY})"))
        try:
            assert propagate_tick(session_factory, GATES, multi_user=False) == []
        finally:
            holder.execute(text(f"SELECT pg_advisory_unlock({PROPAGATE_LOCK_KEY})"))
            holder.commit()
    assert len(propagate_tick(session_factory, GATES, multi_user=False)) == 1


def test_the_fingerprint_follows_what_matching_reads(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as s:
        alice = _speaker(s, "Alice", _unit(0))
        s.commit()
        base = roster_fingerprint(s, GATES)
        assert roster_fingerprint(s, GATES) == base
        # A rename is display only.
        speaker = s.get(Speaker, alice)
        assert speaker is not None
        speaker.display_name = "Alice B"
        s.commit()
        assert roster_fingerprint(s, GATES) == base
        assert roster_fingerprint(s, dataclasses.replace(GATES, min_cosine=0.65)) != base
        sample = s.scalars(select(SpeakerEmbedding)).one()
        sample.embedding = _unit(3)
        s.commit()
        moved = roster_fingerprint(s, GATES)
        assert moved != base
        archive_speaker(s, alice)
        s.commit()
        assert roster_fingerprint(s, GATES) not in (base, moved)


def test_a_restart_meanwhile_is_skipped(
    session_factory: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    with session_factory() as s:
        earlier = _earlier_recording(s, _unit(0))
        _speaker(s, "Alice", _unit(0))
        s.commit()
    real = propagation.stale_run_ids

    def picked_then_restarted(session: Session, *args, **kwargs):  # type: ignore[no-untyped-def]
        ids = real(session, *args, **kwargs)
        with session_factory() as other:
            run = other.get(PipelineRun, earlier)
            assert run is not None
            run.status = "running"
            other.commit()
        return ids

    monkeypatch.setattr(propagation, "stale_run_ids", picked_then_restarted)
    [result] = propagate_tick(session_factory, GATES, multi_user=False)
    assert result.outcome == "skipped"
    assert _stamp(session_factory, earlier) is None


def test_a_mixed_recording_rewrites_only_the_open_voices(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as s:
        alice = _speaker(s, "Alice", _unit(0))
        carol = _speaker(s, "Carol", _unit(5))
        run_id = _make_run(s)
        _add_turns(s, run_id, "S0", vector=_unit(5), start_index=0)
        _add_turns(s, run_id, "S1", vector=_unit(5), start_index=10)
        # S0 grounded to Alice by an earlier match, with a name hint beside it.
        s.add_all(
            [
                SpeakerAssignment(
                    pipeline_run_id=run_id,
                    diarization_label="S0",
                    speaker_id=alice,
                    method="cosine",
                    confidence=0.9,
                    grounded=True,
                ),
                SpeakerAssignment(
                    pipeline_run_id=run_id,
                    diarization_label="S0",
                    speaker_id=None,
                    method="llm_hint",
                    proposed_name="Al",
                    grounded=False,
                ),
                SpeakerAssignment(
                    pipeline_run_id=run_id,
                    diarization_label="S1",
                    speaker_id=None,
                    method="llm_hint",
                    proposed_name="Caz",
                    grounded=False,
                ),
            ]
        )
        s.commit()

        def rows(label: str) -> set[tuple[object, ...]]:
            return {
                (r.method, r.speaker_id, r.proposed_name, r.confidence, r.grounded)
                for r in s.scalars(
                    select(SpeakerAssignment).where(
                        SpeakerAssignment.pipeline_run_id == run_id,
                        SpeakerAssignment.diarization_label == label,
                    )
                )
            }

        before = rows("S0")

    propagate_tick(session_factory, GATES, multi_user=False)

    with session_factory() as s:
        assert rows("S0") == before
        assert ("llm_hint", None, "Caz", None, False) in rows("S1")
    assert _state(session_factory, run_id, "S0").speaker_id == alice
    s1 = _state(session_factory, run_id, "S1")
    assert s1.resolution is Resolution.GROUNDED_COSINE
    assert s1.speaker_id == carol


def test_an_auto_saved_voice_keeps_its_identity_and_gains_a_candidate(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as s:
        earlier = _earlier_recording(s, _unit(0))
        auto_enroll_run(s, earlier, GATES)
        s.commit()
        saved = _state(session_factory, earlier)
        assert saved.resolution is Resolution.AUTO_ENROLL
        alice = _speaker(s, "Alice", _unit(0))
        _speaker(s, "Carol", _unit(5))
        s.commit()

    propagate_tick(session_factory, GATES, multi_user=False)

    state = _state(session_factory, earlier)
    assert state.resolution is Resolution.AUTO_ENROLL
    assert state.speaker_id == saved.speaker_id
    assert state.candidate_speaker_id == alice


def test_a_roster_change_mid_rematch_rolls_back_and_retries(
    session_factory: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    from voxint.speakers import reembed

    with session_factory() as s:
        earlier = _earlier_recording(s, _unit(0))
        _speaker(s, "Alice", _unit(0))
        _speaker(s, "Carol", _unit(5))
        s.commit()
    real = reembed.refresh_run_matches
    moved: list[bool] = []

    def refresh_then_move(*args: object, **kwargs: object) -> frozenset[str]:
        changed = real(*args, **kwargs)  # type: ignore[arg-type]
        if not moved:
            with session_factory() as other:
                _speaker(other, "Dana", _unit(9))
                other.commit()
            moved.append(True)
        return changed

    monkeypatch.setattr(reembed, "refresh_run_matches", refresh_then_move)
    [result] = propagate_tick(session_factory, GATES, multi_user=False)
    assert result.outcome == "moved"
    assert _stamp(session_factory, earlier) is None
    assert _state(session_factory, earlier).resolution is Resolution.UNRESOLVED

    [result] = propagate_tick(session_factory, GATES, multi_user=False)
    assert result.outcome == "rematched"
    with session_factory() as s:
        assert _stamp(session_factory, earlier) == roster_fingerprint(s, GATES)


def test_a_deadlock_is_retried_not_marked_failed(
    session_factory: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    with session_factory() as s:
        earlier = _earlier_recording(s, _unit(0))
        _speaker(s, "Alice", _unit(0))
        s.commit()

    class Deadlock(Exception):
        sqlstate = "40P01"

    def deadlock(*_args: object, **_kwargs: object) -> None:
        raise OperationalError("UPDATE ...", {}, Deadlock("deadlock detected"))

    monkeypatch.setattr("voxint.speakers.reembed.refresh_run_matches", deadlock)
    [result] = propagate_tick(session_factory, GATES, multi_user=False)
    assert result.outcome == "retry"
    assert _stamp(session_factory, earlier) is None


def test_the_first_run_goes_even_past_the_budget(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as s:
        for _ in range(2):
            _earlier_recording(s, _unit(0))
        _speaker(s, "Alice", _unit(0))
        s.commit()
    assert len(propagate_tick(session_factory, GATES, multi_user=False, max_seconds=0.0)) == 1


def test_an_unchanged_proposal_survives_a_roster_size_change(
    session_factory: sessionmaker[Session],
) -> None:
    import numpy as np

    vec = np.asarray(_unit(0)) + 1.1 * np.asarray(_unit(1))
    proposal_tier = [float(x) for x in vec / np.linalg.norm(vec)]  # cosine 0.67
    with session_factory() as s:
        earlier = _earlier_recording(s, proposal_tier)
        alice = _speaker(s, "Alice", _unit(0))
        _speaker(s, "Carol", _unit(5))
        s.commit()
    propagate_tick(session_factory, GATES, multi_user=False)
    with session_factory() as s:
        [proposal] = s.scalars(
            select(SpeakerAssignment).where(SpeakerAssignment.pipeline_run_id == earlier)
        ).all()
        assert (proposal.speaker_id, proposal.grounded) == (alice, False)
        kept = (proposal.id, proposal.created_at)
        _speaker(s, "Dana", _unit(9))
        s.commit()

    propagate_tick(session_factory, GATES, multi_user=False)

    with session_factory() as s:
        [proposal] = s.scalars(
            select(SpeakerAssignment).where(SpeakerAssignment.pipeline_run_id == earlier)
        ).all()
        assert (proposal.id, proposal.created_at) == kept
        [candidate] = s.scalars(
            select(MatchCandidate).where(MatchCandidate.pipeline_run_id == earlier)
        ).all()
        assert candidate.roster_size == 3


def test_archive_and_restore_during_a_rematch_are_caught(
    session_factory: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    from voxint.speakers import reembed
    from voxint.speakers.roster import restore_speaker

    with session_factory() as s:
        earlier = _earlier_recording(s, _unit(0))
        alice = _speaker(s, "Alice", _unit(0))
        _speaker(s, "Carol", _unit(5))
        s.commit()
    real = reembed.evaluate_run
    done: list[bool] = []

    def score_then_flicker(*args: object, **kwargs: object) -> object:
        # Scored; Alice leaves and comes back before the write locks her.
        decisions = real(*args, **kwargs)  # type: ignore[arg-type]
        if not done:
            with session_factory() as other:
                archive_speaker(other, alice)
                restore_speaker(other, alice)
                other.commit()
            done.append(True)
        return decisions

    monkeypatch.setattr(reembed, "evaluate_run", score_then_flicker)
    [result] = propagate_tick(session_factory, GATES, multi_user=False)
    assert result.outcome == "moved"
    assert _stamp(session_factory, earlier) is None


def test_revoking_a_ruling_anywhere_moves_the_fingerprint(
    session_factory: sessionmaker[Session],
) -> None:
    from voxint.adjudication.undo import undo_decision, undo_key

    with session_factory() as s:
        run_id = _earlier_recording(s, _unit(0))
        ruling = record_decision(
            s,
            pipeline_run_id=run_id,
            diarization_label="S0",
            decision=Decision.EXCLUDE,
            operator="ben",
            idempotency_key=f"k-{uuid.uuid4()}",
        )
        s.commit()
        before = roster_fingerprint(s, GATES)
        undo_decision(s, run_id, ruling.id, "ben", undo_key(ruling.id), grace_seconds=300)
        s.commit()
        assert roster_fingerprint(s, GATES) != before


def test_an_event_committed_after_a_later_one_still_counts(
    session_factory: sessionmaker[Session],
) -> None:
    from voxint.speakers.propagation import note_roster_event, stale_run_ids

    with session_factory() as s:
        earlier = _earlier_recording(s, _unit(0))
        _speaker(s, "Alice", _unit(0))
        s.commit()
    with session_factory() as first, session_factory() as second:
        note_roster_event(first, "sample_removed")
        first.flush()  # takes the lower id, commits last
        note_roster_event(second, "speaker_archived")
        second.commit()
        propagate_tick(session_factory, GATES, multi_user=False)
        assert _stamp(session_factory, earlier) is not None
        first.commit()
    with session_factory() as s:
        assert stale_run_ids(s, roster_fingerprint(s, GATES), 10, multi_user=False) == [earlier]
