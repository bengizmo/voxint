"""Integration tests for the speakers dedup CLI merge flow.

Covers the atomic rollback guarantee: if any merge in a batch fails,
all preceding merges in the same transaction are also rolled back.
"""

from __future__ import annotations

import uuid
from unittest.mock import patch

import numpy as np
import pytest
from sqlalchemy.orm import Session, sessionmaker

from voxint.db.models import Speaker, SpeakerEmbedding

SPACE = "test-dedup-v1"


def _unit(dim: int, index: int) -> list[float]:
    v = np.zeros(dim)
    v[index % dim] = 1.0
    return v.tolist()


def _add_speaker(
    session: Session, name: str, embedding: list[float], *, placeholder: bool = False
) -> uuid.UUID:
    speaker = Speaker(display_name=name, is_placeholder=placeholder)
    session.add(speaker)
    session.flush()
    session.add(
        SpeakerEmbedding(
            speaker_id=speaker.id, embedding_space=SPACE, embedding=embedding
        )
    )
    session.flush()
    return speaker.id


E0 = _unit(192, 0)
E0_CLOSE = (np.array(E0) * 0.99 + np.array(_unit(192, 1)) * 0.01).tolist()


def test_batch_rollback_on_mid_merge_error(
    session_factory: sessionmaker[Session],
) -> None:
    """When the second merge raises RosterError, the first merge must
    also be rolled back (no partial batch)."""
    from voxint.cli import main
    from voxint.speakers.roster import RosterError

    with session_factory() as session:
        voice1 = _add_speaker(session, "Voice 1", E0, placeholder=True)
        alice = _add_speaker(session, "Alice", E0_CLOSE)
        voice2 = _add_speaker(session, "Voice 2", E0, placeholder=True)
        bob = _add_speaker(session, "Bob", E0_CLOSE)
        session.commit()

    call_count = 0
    original_merge = None

    def _merge_with_second_failure(session, source_id, target_id, **kwargs):  # type: ignore[no-untyped-def]
        nonlocal call_count
        call_count += 1
        if call_count == 2:
            raise RosterError("simulated conflict on second merge")
        return original_merge(session, source_id, target_id, **kwargs)

    import voxint.speakers.roster as roster_mod

    original_merge = roster_mod.merge_speakers
    with patch.object(roster_mod, "merge_speakers", side_effect=_merge_with_second_failure):
        exit_code = main([
            "speakers", "dedup",
            "--threshold", "0.50",
            "--merge", "--merge-threshold", "0.50", "--yes",
        ])

    assert exit_code == 1

    with session_factory() as session:
        for sid in (voice1, alice, voice2, bob):
            speaker = session.get(Speaker, sid)
            assert speaker is not None
            assert speaker.merged_into_id is None and speaker.deleted_at is None, (
                f"Speaker {speaker.display_name} should still be active after rollback"
            )
        for sid in (voice1, voice2):
            count = (
                session.query(SpeakerEmbedding)
                .filter(SpeakerEmbedding.speaker_id == sid)
                .count()
            )
            assert count >= 1, (
                f"Embeddings for {sid} should not have been repointed after rollback"
            )


E1 = _unit(192, 5)
E1_CLOSE = (np.array(E1) * 0.99 + np.array(_unit(192, 6)) * 0.01).tolist()


def test_a_voice_shaped_name_that_is_not_a_placeholder_is_never_merged(
    session_factory: sessionmaker[Session],
) -> None:
    """#935: direction comes from the stored flag. A hand-made "Voice 40" and a
    voice a person renamed to "Voice 41" are people, so neither is merged into
    the person it sounds like; a real placeholder still is."""
    from voxint.cli import main

    with session_factory() as session:
        hand_made = _add_speaker(session, "Voice 40", E0)
        anna = _add_speaker(session, "Anna", E0_CLOSE)
        renamed = _add_speaker(session, "Voice 41", E1)
        bea = _add_speaker(session, "Bea", E1_CLOSE)
        session.commit()
    assert main([
        "speakers", "dedup", "--threshold", "0.50",
        "--merge", "--merge-threshold", "0.50", "--yes",
    ]) == 0
    with session_factory() as session:
        for sid in (hand_made, anna, renamed, bea):
            assert session.get_one(Speaker, sid).merged_into_id is None


def test_the_direction_is_checked_again_under_the_merge_locks(
    session_factory: sessionmaker[Session],
) -> None:
    """A voice named between the plan and the merge is no longer merged away."""
    from voxint.speakers.dedup import PlannedMerge, lock_merge_direction
    from voxint.speakers.matching import DuplicatePair
    from voxint.speakers.roster import RosterError

    with session_factory() as session:
        voice = _add_speaker(session, "Voice 3", E0, placeholder=True)
        anna = _add_speaker(session, "Anna", E0_CLOSE)
        session.commit()
    merge = PlannedMerge(voice, anna, DuplicatePair(voice, anna, 0.99))
    with session_factory() as session:
        lock_merge_direction(session, merge)
        session.rollback()
    with session_factory() as session:
        session.get_one(Speaker, voice).is_placeholder = False
        session.commit()
    with session_factory() as session, pytest.raises(RosterError, match="changed since the plan"):
        lock_merge_direction(session, merge)


def _grounded_run(session: Session, speaker_id: uuid.UUID) -> uuid.UUID:
    """A completed recording whose one voice is grounded to *speaker_id*."""
    from tests.integration.test_auto_enroll import _make_run
    from voxint.db.models import SpeakerAssignment

    run_id = _make_run(session)
    session.add(
        SpeakerAssignment(
            pipeline_run_id=run_id,
            diarization_label="S0",
            speaker_id=speaker_id,
            method="cosine",
            confidence=0.9,
            grounded=True,
        )
    )
    session.flush()
    return run_id


def test_a_batch_merge_takes_every_recording_before_any_speaker(
    session_factory: sessionmaker[Session],
) -> None:
    """#935 lock order across a batch: the second merge's recordings are
    locked before the first merge's speakers, so a writer holding one of
    them and then reading a first-merge speaker cannot deadlock the batch."""
    import threading
    import time

    from sqlalchemy import select, text

    from voxint.cli import main
    from voxint.db.models import PipelineRun

    e5 = _unit(192, 5)
    e5_near = (np.array(e5) * 0.9 + np.array(_unit(192, 6)) * 0.44).tolist()
    with session_factory() as session:
        voice1 = _add_speaker(session, "Voice 1", E0, placeholder=True)
        alice = _add_speaker(session, "Alice", E0_CLOSE)  # merged first: closest pair
        voice2 = _add_speaker(session, "Voice 2", e5, placeholder=True)
        bob = _add_speaker(session, "Bob", e5_near)
        _grounded_run(session, voice1)
        second = _grounded_run(session, voice2)
        session.commit()

    # A re-match of the second merge's recording holds its run.
    other = session_factory()
    other.execute(text("SET LOCAL lock_timeout = '5s'"))
    other.execute(text("SET LOCAL deadlock_timeout = '5s'"))
    other.execute(select(PipelineRun.id).where(PipelineRun.id == second).with_for_update()).one()
    outcome: list[object] = []

    def batch() -> None:
        try:
            outcome.append(
                main([
                    "speakers", "dedup",
                    "--threshold", "0.50",
                    "--merge", "--merge-threshold", "0.50", "--yes",
                ])
            )
        except Exception as exc:
            outcome.append(exc)

    thread = threading.Thread(target=batch)
    thread.start()
    deadline = time.monotonic() + 10
    blocked = False
    with session_factory() as probe:
        while time.monotonic() < deadline and not blocked:
            blocked = bool(
                probe.scalar(
                    text(
                        "SELECT count(*) FROM pg_stat_activity"
                        " WHERE datname = current_database() AND wait_event_type = 'Lock'"
                    )
                )
            )
            probe.rollback()
            time.sleep(0.05)
    try:
        # ... and now reads the first merge's target, as matching does.
        other.execute(
            select(Speaker.id).where(Speaker.id == alice).with_for_update(read=True)
        ).one()
    finally:
        other.rollback()
        other.close()
    thread.join(timeout=30)
    assert blocked, "the batch never waited for the held recording"
    assert outcome == [0]
    with session_factory() as session:
        merged = {
            sid: session.get(Speaker, sid).merged_into_id  # type: ignore[union-attr]
            for sid in (voice1, voice2)
        }
    assert merged == {voice1: alice, voice2: bob}
