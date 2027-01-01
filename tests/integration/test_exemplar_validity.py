"""Voiceprint samples follow the ledger (speaker-matching plan, slice 1).

A stored sample counts toward a speaker's roster centroid only while the
effective ruling of its source label still names that speaker, its recording is
not in the trash, and (for an auto-enroll link) the link was grounded or a
person confirmed it. Steps commit between rulings: rulings in one transaction
share a timestamp, and the effective ruling is the newest by (created_at, id).
"""

import uuid
from datetime import UTC, datetime, timedelta

import numpy as np
import pytest
from sqlalchemy import delete, func, select, update
from sqlalchemy.orm import Session, sessionmaker

from tests.integration.test_auto_enroll import (
    SPACE,
    _add_turns,
    _make_run,
    _rediarize,
    _restart,
    _unit,
)
from voxint.adjudication.clear_ruling import clear_label_ruling
from voxint.adjudication.enrollment import enroll_new_speaker, remember_label_sample
from voxint.adjudication.ledger import record_decision
from voxint.adjudication.undo import undo_decision, undo_key
from voxint.db.models import (
    AdjudicationDecision,
    AutoEnrollEvidence,
    Decision,
    MediaItem,
    PipelineRun,
    RunStatus,
    Speaker,
    SpeakerEmbedding,
    Stage,
)
from voxint.speakers.auto_enroll import (
    AE_DECISION_CREATED,
    AE_DECISION_LINKED,
    AE_DECISION_SKIPPED,
    AE_REASON_EXISTING_DECISION,
    _persist_evidence,
    auto_enroll_run,
)
from voxint.speakers.exemplar_validity import SampleSource, _Evidence, _grounded, counting_samples
from voxint.speakers.matching import MatchingGates, roster_centroids
from voxint.speakers.roster import merge_speakers

GATES = MatchingGates()


def _mix(a: int, b: int, weight: float) -> list[float]:
    """A unit vector mostly along *a* with *weight* along *b*."""
    vec = np.asarray(_unit(a)) + weight * np.asarray(_unit(b))
    return [float(x) for x in vec / np.linalg.norm(vec)]


# Cosine 0.67 with unit(0): a proposal-tier link (>= 0.60) below the grounded 0.70.
PROPOSAL = _mix(0, 1, 1.1)
# Cosine 0.98 with unit(0): a grounded-tier link.
GROUNDED = _mix(0, 1, 0.2)


def _seed_speaker(session: Session, name: str, vector: list[float]) -> uuid.UUID:
    speaker = Speaker(display_name=name)
    session.add(speaker)
    session.flush()
    session.add(SpeakerEmbedding(speaker_id=speaker.id, embedding_space=SPACE, embedding=vector))
    session.flush()
    return speaker.id


def _bob_and_carol(session: Session) -> tuple[uuid.UUID, uuid.UUID]:
    """Two roster speakers, so a link needs a margin (no singleton guard)."""
    bob = _seed_speaker(session, "Bob", _unit(0))
    carol = _seed_speaker(session, "Carol", _unit(5))
    session.commit()
    return bob, carol


def _sample_for(session: Session, run_id: uuid.UUID, label: str) -> SpeakerEmbedding:
    return session.execute(
        select(SpeakerEmbedding).where(
            SpeakerEmbedding.source_pipeline_run_id == run_id,
            SpeakerEmbedding.source_diarization_label == label,
        )
    ).scalar_one()


def _sources(rows: list[SpeakerEmbedding]) -> list[SampleSource]:
    return [
        SampleSource(
            embedding_id=row.id,
            speaker_id=row.speaker_id,
            run_id=row.source_pipeline_run_id,
            label=row.source_diarization_label,
            created_at=row.created_at,
        )
        for row in rows
    ]


def _counted(session: Session) -> set[uuid.UUID]:
    """Every stored sample judged together, as ``roster_centroids`` judges them."""
    rows = list(session.execute(select(SpeakerEmbedding)).scalars())
    return counting_samples(session, _sources(rows), GATES)


def _counts(session: Session, embedding: SpeakerEmbedding) -> bool:
    return embedding.id in _counted(session)


def _ruling(
    session: Session,
    run_id: uuid.UUID,
    label: str,
    decision: Decision,
    speaker_id: uuid.UUID | None = None,
) -> uuid.UUID:
    row = record_decision(
        session,
        pipeline_run_id=run_id,
        diarization_label=label,
        decision=decision,
        operator="ben",
        idempotency_key=f"k-{uuid.uuid4()}",
        speaker_id=speaker_id,
    )
    session.commit()
    return row.id


def _assign(session: Session, run_id: uuid.UUID, label: str, speaker_id: uuid.UUID) -> uuid.UUID:
    return _ruling(session, run_id, label, Decision.ASSIGN, speaker_id)


def _evidence(session: Session, run_id: uuid.UUID) -> AutoEnrollEvidence:
    return session.execute(
        select(AutoEnrollEvidence).where(AutoEnrollEvidence.pipeline_run_id == run_id)
    ).scalar_one()


def _linked_run(
    session: Session, speaker_id: uuid.UUID, vector: list[float]
) -> tuple[uuid.UUID, SpeakerEmbedding]:
    run_id = _make_run(session)
    _add_turns(session, run_id, "S0", vector=vector)
    session.commit()
    auto_enroll_run(session, run_id, GATES)
    session.commit()
    sample = _sample_for(session, run_id, "S0")
    assert sample.speaker_id == speaker_id
    assert _evidence(session, run_id).decision == AE_DECISION_LINKED
    return run_id, sample


def _created_run(session: Session, vector: list[float]) -> tuple[uuid.UUID, SpeakerEmbedding]:
    run_id = _make_run(session)
    _add_turns(session, run_id, "S0", vector=vector)
    session.commit()
    auto_enroll_run(session, run_id, GATES)
    session.commit()
    assert _evidence(session, run_id).decision == AE_DECISION_CREATED
    return run_id, _sample_for(session, run_id, "S0")


def test_proposal_tier_link_does_not_teach_until_confirmed(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as session:
        bob, _carol = _bob_and_carol(session)
        run_id, sample = _linked_run(session, bob, PROPOSAL)

        # Bob's profile is still his seed alone: the proposal waits for a confirm.
        assert not _counts(session, sample)
        assert np.allclose(roster_centroids(session, SPACE, GATES)[bob], _unit(0))

        _assign(session, run_id, "S0", bob)
        assert _counts(session, sample)
        assert not np.allclose(roster_centroids(session, SPACE, GATES)[bob], _unit(0))


def test_grounded_link_teaches_unconfirmed_and_stops_when_reassigned(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as session:
        bob, carol = _bob_and_carol(session)
        run_id, sample = _linked_run(session, bob, GROUNDED)
        assert _counts(session, sample)

        reassign = _assign(session, run_id, "S0", carol)
        assert not _counts(session, sample)
        assert np.allclose(roster_centroids(session, SPACE, GATES)[bob], _unit(0))

        undo_decision(
            session,
            run_id,
            reassign,
            operator="ben",
            idempotency_key=undo_key(reassign),
            grace_seconds=3600,
        )
        session.commit()
        assert _counts(session, sample)


def test_singleton_roster_link_at_the_grounded_cosine_counts(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as session:
        bob = _seed_speaker(session, "Bob", _unit(0))
        session.commit()
        run_id, sample = _linked_run(session, bob, GROUNDED)
        assert _evidence(session, run_id).margin is None
        assert _counts(session, sample)


@pytest.mark.parametrize("ruling", [Decision.EXCLUDE, Decision.UNKNOWN])
def test_exclude_and_unknown_stop_a_confirmed_sample(
    session_factory: sessionmaker[Session], ruling: Decision
) -> None:
    with session_factory() as session:
        bob, _carol = _bob_and_carol(session)
        run_id, sample = _linked_run(session, bob, PROPOSAL)
        _assign(session, run_id, "S0", bob)
        _ruling(session, run_id, "S0", ruling)
        assert not _counts(session, sample)


def test_clearing_a_confirm_falls_back_to_the_untaught_link(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as session:
        bob, _carol = _bob_and_carol(session)
        run_id, sample = _linked_run(session, bob, PROPOSAL)
        confirm = _assign(session, run_id, "S0", bob)
        assert _counts(session, sample)
        clear_label_ruling(
            session,
            run_id,
            "S0",
            expected_decision_id=confirm,
            operator="ben",
            nonce=f"n-{uuid.uuid4()}",
        )
        session.commit()
        assert not _counts(session, sample)


def test_created_voice_counts_and_leaves_the_roster_once_assigned_elsewhere(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as session:
        bob = _seed_speaker(session, "Bob", _unit(0))
        session.commit()
        run_id, sample = _created_run(session, _unit(3))
        voice = sample.speaker_id
        assert voice != bob
        assert _counts(session, sample)
        assert voice in roster_centroids(session, SPACE, GATES)

        # The operator says this voice is Bob: "Voice N" must stop attracting
        # the next recording (UX walk-through, bug B).
        _assign(session, run_id, "S0", bob)
        assert voice not in roster_centroids(session, SPACE, GATES)


def test_trashed_or_purged_recording_stops_counting_and_restore_brings_it_back(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as session:
        run_id, sample = _created_run(session, _unit(3))
        media = session.get(MediaItem, session.get(PipelineRun, run_id).media_item_id)
        assert media is not None

        media.trashed_at = datetime.now(UTC)
        session.commit()
        assert not _counts(session, sample)

        media.trashed_at = None
        session.commit()
        assert _counts(session, sample)

        media.purged_at = datetime.now(UTC)
        session.commit()
        assert not _counts(session, sample)


def test_label_less_sample_counts_unless_its_recording_is_trashed(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as session:
        run_id = _make_run(session)
        speaker = Speaker(display_name="Dana")
        session.add(speaker)
        session.flush()
        row = SpeakerEmbedding(
            speaker_id=speaker.id,
            embedding_space=SPACE,
            embedding=_unit(4),
            source_pipeline_run_id=run_id,
        )
        session.add(row)
        session.commit()
        assert _counts(session, row)
        media = session.get(MediaItem, session.get(PipelineRun, run_id).media_item_id)
        assert media is not None
        media.trashed_at = datetime.now(UTC)
        session.commit()
        assert not _counts(session, row)


def test_chained_merges_count_toward_the_survivor(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as session:
        bob = _seed_speaker(session, "Bob", _unit(0))
        robert = _seed_speaker(session, "Robert", _unit(0))
        session.commit()
        run_id, created = _created_run(session, _unit(3))
        voice = created.speaker_id

        merge_speakers(session, voice, bob)
        session.commit()
        merge_speakers(session, bob, robert)
        session.commit()
        sample = _sample_for(session, run_id, "S0")
        assert sample.speaker_id == robert
        assert _counts(session, sample)
        roster = roster_centroids(session, SPACE, GATES)
        assert robert in roster and voice not in roster and bob not in roster


def test_restart_from_transcribe_drops_the_old_sample_and_counts_the_new(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as session:
        run_id, old = _created_run(session, _unit(3))
        old_id = old.id
    _restart(session_factory, run_id)
    with session_factory() as session:
        assert session.get(SpeakerEmbedding, old_id) is None
    _rediarize(session_factory, run_id, {"S0": _unit(3)})
    with session_factory() as session:
        auto_enroll_run(session, run_id, GATES)
        session.commit()
        new = _sample_for(session, run_id, "S0")
        assert new.id != old_id
        assert _counts(session, new)


def test_existing_decision_skip_keeps_the_link_outcome_and_figures(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as session:
        bob, _carol = _bob_and_carol(session)
        run_id, _sample = _linked_run(session, bob, PROPOSAL)
        before = _evidence(session, run_id)
        similarity = before.similarity

        # Drive the conflicting upsert directly: a later pass that finds the
        # label already ruled must not erase how auto-enroll decided it.
        _persist_evidence(
            session,
            run_id,
            "S0",
            AE_DECISION_SKIPPED,
            AE_REASON_EXISTING_DECISION,
            SPACE,
            None,
            0,
            0.0,
        )
        session.commit()
        session.expire_all()
        after = _evidence(session, run_id)
        assert after.decision == AE_DECISION_LINKED
        assert after.similarity == similarity


def test_other_skips_still_overwrite_evidence(session_factory: sessionmaker[Session]) -> None:
    with session_factory() as session:
        run_id, _sample = _created_run(session, _unit(3))
        _persist_evidence(
            session, run_id, "S0", AE_DECISION_SKIPPED, "too_few_turns", SPACE, None, 1, 1.0
        )
        session.commit()
        session.expire_all()
        assert _evidence(session, run_id).decision == AE_DECISION_SKIPPED


def test_without_evidence_timing_tells_a_link_from_a_creation(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as session:
        bob, _carol = _bob_and_carol(session)
        linked_run, linked = _linked_run(session, bob, PROPOSAL)
        created_run, created = _created_run(session, _unit(3))

        # Installs from before the evidence table: no rows to read.
        session.execute(
            delete(AutoEnrollEvidence).where(
                AutoEnrollEvidence.pipeline_run_id.in_((linked_run, created_run))
            )
        )
        session.commit()
        assert not _counts(session, linked)
        assert _counts(session, created)


def test_without_evidence_a_same_pass_link_is_not_read_as_a_creation(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as session:
        _bob_and_carol(session)
        run_id = _make_run(session)
        # Two labels of one voice: the first creates "Voice N", the second
        # links to it in the same transaction.
        _add_turns(session, run_id, "S0", vector=_unit(3))
        _add_turns(session, run_id, "S1", vector=_unit(3), start_index=10)
        session.commit()
        auto_enroll_run(session, run_id, GATES)
        session.commit()
        first, second = _sample_for(session, run_id, "S0"), _sample_for(session, run_id, "S1")
        assert first.speaker_id == second.speaker_id
        session.execute(
            delete(AutoEnrollEvidence).where(AutoEnrollEvidence.pipeline_run_id == run_id)
        )
        session.commit()
        # Neither ruling can be proven the creator, so neither teaches.
        assert not _counts(session, first) and not _counts(session, second)

        # Re-ruling the creating label leaves one effective AUTO_ENROLL at that
        # moment; the ledger still holds two, so the link stays untrusted.
        _ruling(session, run_id, "S0", Decision.EXCLUDE)
        assert not _counts(session, second)


def _restart_created(
    session_factory: sessionmaker[Session],
) -> tuple[uuid.UUID, uuid.UUID, uuid.UUID]:
    """A "Voice N" created in recording A and linked (proposal tier) from B."""
    with session_factory() as session:
        first, created = _created_run(session, _unit(3))
        voice = created.speaker_id
        _seed_speaker(session, "Carol", _unit(5))
        session.commit()
        _second, link = _linked_run(session, voice, _mix(3, 4, 1.1))
        assert not _counts(session, link)
        return first, voice, link.id


def test_a_restart_keeps_a_placeholder_on_the_roster_through_its_links(
    session_factory: sessionmaker[Session],
) -> None:
    first, voice, link_id = _restart_created(session_factory)
    _restart(session_factory, first)
    with session_factory() as session:
        link = session.get(SpeakerEmbedding, link_id)
        assert link is not None
        assert _counts(session, link)
        assert voice in roster_centroids(session, SPACE, GATES)


def test_trashing_the_creating_recording_does_not_promote_links(
    session_factory: sessionmaker[Session],
) -> None:
    first, voice, link_id = _restart_created(session_factory)
    with session_factory() as session:
        media = session.get(MediaItem, session.get(PipelineRun, first).media_item_id)
        assert media is not None
        media.trashed_at = datetime.now(UTC)
        session.commit()
        link = session.get(SpeakerEmbedding, link_id)
        assert link is not None
        assert not _counts(session, link)
        assert voice not in roster_centroids(session, SPACE, GATES)


def test_assigning_a_linked_placeholder_to_a_person_takes_it_out_of_matching(
    session_factory: sessionmaker[Session],
) -> None:
    """Bug B when the "Voice N" has links of its own: its proposal-tier links
    must not keep it competing with the person it turned out to be."""
    first, voice, _link_id = _restart_created(session_factory)
    with session_factory() as session:
        bob = _seed_speaker(session, "Bob", _unit(0))
        session.commit()
        _assign_and_remember(session, first, "S0", bob)
        roster = roster_centroids(session, SPACE, GATES)
        assert voice not in roster
        assert float(roster[bob] @ np.asarray(_unit(3))) > 0.7


def test_a_restart_does_not_archive_a_person_known_only_through_an_assign(
    session_factory: sessionmaker[Session],
) -> None:
    """A person added on the Speakers page (no sample of their own) is assigned
    a voice in recording R; restarting R removes that learned sample and the
    ruling, but the person stays on the roster."""
    with session_factory() as session:
        alice = Speaker(display_name="Alice")
        session.add(alice)
        session.commit()
        alice_id = alice.id
        run_id = _make_run(session)
        _add_turns(session, run_id, "S0", vector=_unit(2))
        session.commit()
        _assign_and_remember(session, run_id, "S0", alice_id)
    _restart(session_factory, run_id)
    with session_factory() as session:
        alice_row = session.get(Speaker, alice_id)
        assert alice_row is not None and alice_row.deleted_at is None


def test_a_named_person_never_falls_back_to_unvetted_links(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as session:
        first = _make_run(session)
        _add_turns(session, first, "S0", vector=_unit(0))
        session.commit()
        bob = enroll_new_speaker(
            session,
            run_id=first,
            diarization_label="S0",
            display_name="Bob",
            operator="ben",
            idempotency_key=f"k-{uuid.uuid4()}",
            gates=GATES,
        ).speaker_id
        _seed_speaker(session, "Carol", _unit(5))
        session.commit()
        _second, link = _linked_run(session, bob, PROPOSAL)

        media = session.get(MediaItem, session.get(PipelineRun, first).media_item_id)
        assert media is not None
        media.trashed_at = datetime.now(UTC)
        session.commit()
        assert not _counts(session, link)
        assert bob not in roster_centroids(session, SPACE, GATES)


def test_one_recording_counts_once_per_speaker_and_the_newest_wins(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as session:
        bob, _carol = _bob_and_carol(session)
        run_id, sample = _linked_run(session, bob, PROPOSAL)
        _assign(session, run_id, "S0", bob)
        newer = SpeakerEmbedding(
            speaker_id=bob,
            embedding_space=SPACE,
            embedding=_unit(6),
            source_pipeline_run_id=run_id,
            source_diarization_label="S0",
            created_at=sample.created_at + timedelta(seconds=5),
        )
        session.add(newer)
        session.commit()
        counted = _counted(session)
        assert newer.id in counted
        assert sample.id not in counted


def test_grounded_needs_every_figure(session_factory: sessionmaker[Session]) -> None:
    del session_factory
    good = _Evidence("linked", 0.9, 0.2, 0.9, 5, 30.0, 3)
    assert _grounded(good, GATES)
    for changed in (
        _Evidence("linked", 0.65, 0.2, 0.9, 5, 30.0, 3),
        _Evidence("linked", 0.9, 0.05, 0.9, 5, 30.0, 3),
        _Evidence("linked", 0.9, 0.2, 0.6, 5, 30.0, 3),
        _Evidence("linked", 0.9, 0.2, 0.9, 2, 30.0, 3),
        _Evidence("linked", 0.9, 0.2, 0.9, 5, 8.0, 3),
        _Evidence("linked", 0.9, None, 0.9, 5, 30.0, 3),
        _Evidence("linked", None, 0.2, 0.9, 5, 30.0, 3),
    ):
        assert not _grounded(changed, GATES), changed
    assert _grounded(_Evidence("linked", 0.9, None, 0.9, 5, 30.0, 1), GATES)


def test_seed_without_a_source_run_always_counts(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as session:
        bob = _seed_speaker(session, "Bob", _unit(0))
        session.commit()
        assert bob in roster_centroids(session, SPACE, GATES)
        assert session.execute(select(AdjudicationDecision.id)).first() is None


# -- Slice 2: a person's ruling teaches the voiceprint ---------------------------


def _assign_and_remember(
    session: Session, run_id: uuid.UUID, label: str, speaker_id: uuid.UUID
) -> uuid.UUID:
    decision = _assign(session, run_id, label, speaker_id)
    remember_label_sample(
        session, run_id=run_id, diarization_label=label, speaker_id=speaker_id, gates=GATES
    )
    session.commit()
    return decision


def test_assigning_a_voice_to_a_person_teaches_them_the_voice(
    session_factory: sessionmaker[Session],
) -> None:
    """UX walk-through bug B: the next recording of the voice lands on Bob."""
    with session_factory() as session:
        bob = _seed_speaker(session, "Bob", _unit(0))
        session.commit()
        first, created = _created_run(session, _unit(3))
        voice = created.speaker_id
        _assign_and_remember(session, first, "S0", bob)

        roster = roster_centroids(session, SPACE, GATES)
        assert voice not in roster
        assert float(roster[bob] @ np.asarray(_unit(3))) > 0.7

        later = _make_run(session)
        _add_turns(session, later, "S0", vector=_unit(3))
        session.commit()
        result = auto_enroll_run(session, later, GATES)
        session.commit()
        assert (result.created, result.matched) == (0, 1)
        assert _sample_for(session, later, "S0").speaker_id == bob


def test_undoing_the_assign_unteaches_it_and_restores_the_placeholder(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as session:
        bob = _seed_speaker(session, "Bob", _unit(0))
        session.commit()
        first, created = _created_run(session, _unit(3))
        voice = created.speaker_id
        decision = _assign_and_remember(session, first, "S0", bob)

        # A plain assign, not an enrollment: undo accepts it and archives no one.
        undo_decision(
            session,
            first,
            decision,
            operator="ben",
            idempotency_key=undo_key(decision),
            grace_seconds=3600,
        )
        session.commit()
        roster = roster_centroids(session, SPACE, GATES)
        assert np.allclose(roster[bob], _unit(0))
        assert voice in roster
        assert session.get(Speaker, bob) is not None
        assert session.get(Speaker, bob).deleted_at is None  # type: ignore[union-attr]


def test_a_label_with_no_stored_sample_is_derived_from_its_turns(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as session:
        bob = _seed_speaker(session, "Bob", _unit(0))
        session.commit()
        run_id = _make_run(session)
        _add_turns(session, run_id, "S0", vector=_unit(2))
        session.commit()
        _assign_and_remember(session, run_id, "S0", bob)
        sample = _sample_for(session, run_id, "S0")
        assert sample.speaker_id == bob
        assert sample.source_adjudication_decision_id is None
        assert np.allclose(list(sample.embedding), _unit(2))
        assert _counts(session, sample)


def test_remembering_twice_writes_one_sample(session_factory: sessionmaker[Session]) -> None:
    with session_factory() as session:
        bob = _seed_speaker(session, "Bob", _unit(0))
        session.commit()
        run_id = _make_run(session)
        _add_turns(session, run_id, "S0", vector=_unit(2))
        session.commit()
        _assign_and_remember(session, run_id, "S0", bob)
        again = remember_label_sample(
            session, run_id=run_id, diarization_label="S0", speaker_id=bob, gates=GATES
        )
        assert again == 0


def test_a_label_with_no_eligible_turns_writes_nothing(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as session:
        bob = _seed_speaker(session, "Bob", _unit(0))
        session.commit()
        run_id = _make_run(session)
        session.commit()
        _assign(session, run_id, "S0", bob)
        written = remember_label_sample(
            session, run_id=run_id, diarization_label="S0", speaker_id=bob, gates=GATES
        )
        assert written == 0


def test_a_restart_after_a_person_reassigned_the_creating_voice_revives_nothing(
    session_factory: sessionmaker[Session],
) -> None:
    first, voice, link_id = _restart_created(session_factory)
    with session_factory() as session:
        bob = _seed_speaker(session, "Bob", _unit(0))
        session.commit()
        _assign_and_remember(session, first, "S0", bob)
    _restart(session_factory, first)
    with session_factory() as session:
        link = session.get(SpeakerEmbedding, link_id)
        assert link is not None
        assert not _counts(session, link)
        assert voice not in roster_centroids(session, SPACE, GATES)


def test_restarting_a_recording_that_only_linked_a_person_does_not_archive_them(
    session_factory: sessionmaker[Session],
) -> None:
    """Alice exists only through an assign in A and an auto-link in B. Neither
    recording created her, so restarting both leaves her on the roster."""
    with session_factory() as session:
        alice = Speaker(display_name="Alice")
        session.add(alice)
        session.commit()
        alice_id = alice.id
        first = _make_run(session)
        _add_turns(session, first, "S0", vector=_unit(2))
        session.commit()
        _assign_and_remember(session, first, "S0", alice_id)
        _seed_speaker(session, "Carol", _unit(5))
        session.commit()
        second, _link = _linked_run(session, alice_id, _unit(2))
    _restart(session_factory, first)
    _restart(session_factory, second)
    with session_factory() as session:
        alice_row = session.get(Speaker, alice_id)
        assert alice_row is not None and alice_row.deleted_at is None


def test_a_recording_is_not_scored_against_its_own_voices(
    session_factory: sessionmaker[Session],
) -> None:
    """Slice 4: re-scoring recording A must not match A's voice against the
    "Voice N" made from that same voice (cosine 1.0, self-confirmation).
    Another recording of the voice still matches it."""
    from voxint.speakers.matching import evaluate_run

    with session_factory() as session:
        first, created = _created_run(session, _unit(3))
        voice = created.speaker_id
        _seed_speaker(session, "Carol", _unit(5))
        session.commit()
        (own,) = [d for d in evaluate_run(session, first, GATES) if d.diarization_label == "S0"]
        assert own.top_speaker_id != voice
        assert voice not in roster_centroids(session, SPACE, GATES, exclude_run_id=first)
        assert voice in roster_centroids(session, SPACE, GATES)

        second = _make_run(session)
        _add_turns(session, second, "S0", vector=_unit(3))
        session.commit()
        (other,) = [d for d in evaluate_run(session, second, GATES) if d.diarization_label == "S0"]
        assert other.top_speaker_id == voice


def test_a_recordings_own_voices_do_not_flag_it_for_reconcile(
    session_factory: sessionmaker[Session],
) -> None:
    """Cold-start detection compares like with like: a run scored without its
    own samples is not flagged just because it saved a voice, and reconciling
    a flagged run clears it."""
    from voxint.speakers.reconcile import cold_start_affected_runs, reconcile_run
    from voxint.speakers.reembed import refresh_run_matches

    with session_factory() as session:
        _seed_speaker(session, "Carol", _unit(5))
        session.commit()
        first, _created = _created_run(session, _unit(3))
        refresh_run_matches(session, first, GATES)
        session.commit()
        # Scored against Carol only (its own "Voice N" left out): roster 1,
        # and today's roster for it, without its own voice, is also 1.
        assert first not in cold_start_affected_runs(session).affected_run_ids

        _seed_speaker(session, "Dave", _unit(6))
        session.commit()
        assert first in cold_start_affected_runs(session).affected_run_ids
        reconcile_run(session, first, GATES)
        session.commit()
        assert first not in cold_start_affected_runs(session).affected_run_ids


def _with_line(session: Session, run_id: uuid.UUID) -> uuid.UUID:
    """One transcript line on S0, and every stage completed, so the run can
    restart from Diarize."""
    from voxint.db.models import STAGE_ORDER, StageRun, StageStatus, TranscriptSegment

    for stage in STAGE_ORDER:
        session.add(
            StageRun(pipeline_run_id=run_id, stage=stage.value, status=StageStatus.COMPLETED.value)
        )
    segment = TranscriptSegment(
        pipeline_run_id=run_id,
        segment_index=0,
        start_seconds=0.0,
        end_seconds=8.0,
        raw_text="hello there",
        diarization_label="S0",
    )
    session.add(segment)
    session.flush()
    return segment.id


def _label_rulings(session: Session, run_id: uuid.UUID) -> list[AdjudicationDecision]:
    """Label-scope rulings not voided (label scope honours REVOKE)."""
    return [d for d in _effective(session, run_id) if d.transcript_segment_id is None]


def _effective(session: Session, run_id: uuid.UUID) -> list[AdjudicationDecision]:
    revoked = select(AdjudicationDecision.voids_decision_id).where(
        AdjudicationDecision.pipeline_run_id == run_id,
        AdjudicationDecision.voids_decision_id.is_not(None),
    )
    return list(
        session.scalars(
            select(AdjudicationDecision).where(
                AdjudicationDecision.pipeline_run_id == run_id,
                AdjudicationDecision.decision != Decision.REVOKE.value,
                AdjudicationDecision.id.not_in(revoked),
            )
        )
    )


def test_a_diarize_restart_clears_voice_rulings_and_samples_but_keeps_line_rulings(
    session_factory: sessionmaker[Session],
) -> None:
    """Slice 5: a new diarization can hand S0 to someone else, so the label's
    ruling and the sample it gave go; a ruling on one line stays."""
    from voxint.ingest.service import restart_run

    with session_factory() as session:
        bob = _seed_speaker(session, "Bob", _unit(0))
        session.commit()
        run_id = _make_run(session)
        _add_turns(session, run_id, "S0", vector=_unit(3))
        segment_id = _with_line(session, run_id)
        session.commit()
        auto_enroll_run(session, run_id, GATES)
        session.commit()
        voice = _sample_for(session, run_id, "S0").speaker_id
        record_decision(
            session,
            pipeline_run_id=run_id,
            diarization_label="S0",
            transcript_segment_id=segment_id,
            decision=Decision.ASSIGN,
            operator="ben",
            idempotency_key=f"line-{uuid.uuid4()}",
            speaker_id=bob,
        )
        session.commit()

    with session_factory() as session:
        restart_run(
            session,
            run_id,
            from_stage=Stage.DIARIZE_EMBED,
            acknowledge_label_risk=True,
            acknowledge_editorial=True,
        )
        session.commit()

    with session_factory() as session:
        from voxint.adjudication.resolver import segment_states

        assert _label_rulings(session, run_id) == []
        assert {k: v.speaker_id for k, v in segment_states(session, run_id).items()} == {
            segment_id: bob
        }
        assert not session.scalars(
            select(SpeakerEmbedding).where(SpeakerEmbedding.source_pipeline_run_id == run_id)
        ).all()
        voice_row = session.get(Speaker, voice)
        assert voice_row is not None and voice_row.deleted_at is not None
        bob_row = session.get(Speaker, bob)
        assert bob_row is not None and bob_row.deleted_at is None


def test_a_diarize_restart_removes_what_an_assign_taught_but_keeps_the_person(
    session_factory: sessionmaker[Session],
) -> None:
    from voxint.ingest.service import restart_run

    with session_factory() as session:
        bob = _seed_speaker(session, "Bob", _unit(0))
        session.commit()
        run_id = _make_run(session)
        _add_turns(session, run_id, "S0", vector=_unit(3))
        _with_line(session, run_id)
        session.commit()
        _assign_and_remember(session, run_id, "S0", bob)
        assert _sample_for(session, run_id, "S0").speaker_id == bob

    with session_factory() as session:
        restart_run(
            session,
            run_id,
            from_stage=Stage.DIARIZE_EMBED,
            acknowledge_label_risk=True,
            acknowledge_editorial=True,
        )
        session.commit()
        assert _label_rulings(session, run_id) == []
        rows = session.scalars(
            select(SpeakerEmbedding).where(SpeakerEmbedding.speaker_id == bob)
        ).all()
        assert [r.source_pipeline_run_id for r in rows] == [None]
        bob_row = session.get(Speaker, bob)
        assert bob_row is not None and bob_row.deleted_at is None


def _restart_from_diarize(session_factory: sessionmaker[Session], run_id: uuid.UUID) -> None:
    from voxint.ingest.service import restart_run

    with session_factory() as session:
        restart_run(
            session,
            run_id,
            from_stage=Stage.DIARIZE_EMBED,
            acknowledge_label_risk=True,
            acknowledge_editorial=True,
        )
        session.commit()


def test_a_diarize_restart_clears_a_line_given_to_a_voice_it_created(
    session_factory: sessionmaker[Session],
) -> None:
    """A line given to the "Voice N" this recording created would keep that
    voice with no sample, so the new pass would save the person again as
    another "Voice N". The line ruling goes with the voice."""
    with session_factory() as session:
        _seed_speaker(session, "Bob", _unit(0))
        session.commit()
        run_id = _make_run(session)
        _add_turns(session, run_id, "S0", vector=_unit(3))
        segment_id = _with_line(session, run_id)
        session.commit()
        auto_enroll_run(session, run_id, GATES)
        session.commit()
        voice = _sample_for(session, run_id, "S0").speaker_id
        record_decision(
            session,
            pipeline_run_id=run_id,
            diarization_label="S0",
            transcript_segment_id=segment_id,
            decision=Decision.ASSIGN,
            operator="ben",
            idempotency_key=f"line-{uuid.uuid4()}",
            speaker_id=voice,
        )
        session.commit()
    _restart_from_diarize(session_factory, run_id)
    with session_factory() as session:
        from voxint.adjudication.resolver import segment_states

        assert _label_rulings(session, run_id) == []
        assert segment_states(session, run_id) == {}
        voice_row = session.get(Speaker, voice)
        assert voice_row is not None and voice_row.deleted_at is not None
        # Restarting again (the run finished meanwhile) writes nothing more.
        session.execute(
            update(PipelineRun)
            .where(PipelineRun.id == run_id)
            .values(status=RunStatus.COMPLETED.value, current_stage=None)
        )
        session.commit()
        before = session.scalar(
            select(func.count()).select_from(AdjudicationDecision).where(
                AdjudicationDecision.pipeline_run_id == run_id
            )
        )
    _restart_from_diarize(session_factory, run_id)
    with session_factory() as session:
        assert session.scalar(
            select(func.count()).select_from(AdjudicationDecision).where(
                AdjudicationDecision.pipeline_run_id == run_id
            )
        ) == before


def test_a_diarize_restart_keeps_a_line_given_to_a_voice_heard_elsewhere(
    session_factory: sessionmaker[Session],
) -> None:
    """The "Voice N" this recording created also has a sample from another
    recording, so it stays matchable: the line given to it stays."""
    from voxint.adjudication.resolver import segment_states

    with session_factory() as session:
        _seed_speaker(session, "Bob", _unit(0))
        session.commit()
        run_id = _make_run(session)
        _add_turns(session, run_id, "S0", vector=_unit(3))
        segment_id = _with_line(session, run_id)
        session.commit()
        auto_enroll_run(session, run_id, GATES)
        session.commit()
        voice = _sample_for(session, run_id, "S0").speaker_id
        session.add(SpeakerEmbedding(speaker_id=voice, embedding_space=SPACE, embedding=_unit(3)))
        record_decision(
            session,
            pipeline_run_id=run_id,
            diarization_label="S0",
            transcript_segment_id=segment_id,
            decision=Decision.ASSIGN,
            operator="ben",
            idempotency_key=f"line-{uuid.uuid4()}",
            speaker_id=voice,
        )
        session.commit()
    _restart_from_diarize(session_factory, run_id)
    with session_factory() as session:
        assert {k: v.speaker_id for k, v in segment_states(session, run_id).items()} == {
            segment_id: voice
        }
        voice_row = session.get(Speaker, voice)
        assert voice_row is not None and voice_row.deleted_at is None


def test_a_diarize_restart_keeps_a_person_named_from_this_recording(
    session_factory: sessionmaker[Session],
) -> None:
    """Alice was created and named from this recording alone. Her ruling and
    sample go, but she stays on the roster, so naming the new voice "Alice"
    reuses her instead of being refused as archived."""
    with session_factory() as session:
        run_id = _make_run(session)
        _add_turns(session, run_id, "S0", vector=_unit(3))
        _with_line(session, run_id)
        session.commit()
        alice = enroll_new_speaker(
            session,
            run_id=run_id,
            diarization_label="S0",
            display_name="Alice",
            operator="ben",
            idempotency_key=f"k-{uuid.uuid4()}",
            gates=GATES,
        ).speaker_id
        session.commit()
    _restart_from_diarize(session_factory, run_id)
    with session_factory() as session:
        assert _label_rulings(session, run_id) == []
        alice_row = session.get(Speaker, alice)
        assert alice_row is not None and alice_row.deleted_at is None
        assert not session.scalars(
            select(SpeakerEmbedding).where(SpeakerEmbedding.speaker_id == alice)
        ).all()


def test_a_diarize_restart_keeps_a_line_given_to_a_voice_ruled_in_another_recording(
    session_factory: sessionmaker[Session],
) -> None:
    from voxint.adjudication.resolver import segment_states

    with session_factory() as session:
        _seed_speaker(session, "Bob", _unit(0))
        session.commit()
        run_id = _make_run(session)
        _add_turns(session, run_id, "S0", vector=_unit(3))
        segment_id = _with_line(session, run_id)
        session.commit()
        auto_enroll_run(session, run_id, GATES)
        session.commit()
        voice = _sample_for(session, run_id, "S0").speaker_id
        other = _make_run(session)
        for target, label in ((run_id, "S0"), (other, "S9")):
            record_decision(
                session,
                pipeline_run_id=target,
                diarization_label=label,
                transcript_segment_id=segment_id if target == run_id else None,
                decision=Decision.ASSIGN,
                operator="ben",
                idempotency_key=f"k-{uuid.uuid4()}",
                speaker_id=voice,
            )
        session.commit()
    _restart_from_diarize(session_factory, run_id)
    with session_factory() as session:
        assert {k: v.speaker_id for k, v in segment_states(session, run_id).items()} == {
            segment_id: voice
        }


def test_a_restart_whose_clean_up_stays_contended_is_refused_not_left_orphaned(
    session_factory: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    """#935: the clean-up waits for the person a little, retries, and then
    refuses the whole restart. The sample stays, so the next restart finds
    the person again; a silent skip would leave them on the roster with
    nothing pointing at them."""
    from voxint.adjudication import undo
    from voxint.ingest.service import RestartSpeakersBusyError, restart_run

    monkeypatch.setattr(undo, "SPEAKER_LOCK_WAIT", "100ms")
    with session_factory() as session:
        run_id = _make_run(session)
        _add_turns(session, run_id, "S0", vector=_unit(3))
        _with_line(session, run_id)
        session.commit()
        auto_enroll_run(session, run_id, GATES)
        session.commit()
        voice = _sample_for(session, run_id, "S0").speaker_id

    def restart() -> None:
        with session_factory() as session:
            restart_run(
                session,
                run_id,
                from_stage=Stage.DIARIZE_EMBED,
                acknowledge_label_risk=True,
                acknowledge_editorial=True,
            )
            session.commit()

    # A re-match elsewhere reads the voice FOR SHARE for the whole attempt.
    reader = session_factory()
    reader.execute(select(Speaker.id).where(Speaker.id == voice).with_for_update(read=True)).one()
    try:
        with pytest.raises(RestartSpeakersBusyError):
            restart()
    finally:
        reader.rollback()
        reader.close()
    with session_factory() as session:
        row = session.get(Speaker, voice)
        assert row is not None and row.deleted_at is None
        assert session.scalars(
            select(SpeakerEmbedding).where(SpeakerEmbedding.source_pipeline_run_id == run_id)
        ).all()

    restart()
    with session_factory() as session:
        row = session.get(Speaker, voice)
        assert row is not None and row.deleted_at is not None
