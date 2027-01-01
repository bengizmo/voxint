"""Integration tests for auto_enroll_run() (#275).

Exercises the DB-coupled auto-enrollment flow against a real Postgres session:
idempotency, human-decision preemption (pre-filter and mid-run recheck),
naming offset, intra-run consolidation, per-label failure containment,
archived-speaker skipping, and grounding-floor enforcement.
"""

import uuid
from datetime import UTC, datetime

import pytest
from sqlalchemy import func, select
from sqlalchemy.orm import Session, sessionmaker

from voxint.adjudication.ledger import record_decision
from voxint.adjudication.resolver import Resolution, label_states
from voxint.db.models import (
    EMBEDDING_DIM,
    AdjudicationDecision,
    AutoEnrollEvidence,
    Decision,
    DiarizationTurn,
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
    AE_REASON_BELOW_COSINE,
    AE_REASON_BELOW_MARGIN,
    AE_REASON_BELOW_VOTE_AGREEMENT,
    AE_REASON_EXCEPTION,
    AE_REASON_MATCHED,
    AE_REASON_NO_ROSTER,
    AE_REASON_TOO_FEW_TURNS,
    AE_REASON_TOO_LITTLE_SPEECH,
    auto_enroll_run,
)
from voxint.speakers.matching import MatchingGates

SPACE = "titanet-large-v2"
GATES = MatchingGates()


def _unit(dim: int) -> list[float]:
    vector = [0.0] * EMBEDDING_DIM
    vector[dim % EMBEDDING_DIM] = 1.0
    return vector


def _make_run(session: Session) -> uuid.UUID:
    media = MediaItem(source_path=f"incoming/{uuid.uuid4()}.wav")
    session.add(media)
    session.flush()
    run = PipelineRun(media_item_id=media.id, status=RunStatus.COMPLETED.value)
    session.add(run)
    session.flush()
    return run.id


def _add_turns(
    session: Session,
    run_id: uuid.UUID,
    label: str,
    *,
    count: int = 4,
    vector: list[float] | None = None,
    duration: float = 8.0,
    start_index: int = 0,
) -> None:
    vec = vector or _unit(0)
    for i in range(count):
        idx = start_index + i
        session.add(
            DiarizationTurn(
                pipeline_run_id=run_id,
                turn_index=idx,
                start_seconds=float(idx * 20),
                end_seconds=float(idx * 20) + duration,
                label=label,
                overlap=False,
                overlap_seconds=0.0,
                embedding=vec,
                embedding_space=SPACE,
            )
        )


def _enroll_speaker(
    session: Session,
    name: str,
    vector: list[float] | None = None,
) -> uuid.UUID:
    """Pre-seed an active roster speaker (no provenance FK -- these represent
    hand-enrolled speakers, not auto-enrolled ones)."""
    speaker = Speaker(display_name=name)
    session.add(speaker)
    session.flush()
    session.add(
        SpeakerEmbedding(
            speaker_id=speaker.id,
            embedding_space=SPACE,
            embedding=vector or _unit(0),
        )
    )
    session.flush()
    return speaker.id


# -- Basic enrollment ---------------------------------------------------------


def test_auto_enroll_creates_speakers_for_unresolved_labels(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as session:
        run_id = _make_run(session)
        _add_turns(session, run_id, "S0", vector=_unit(0), start_index=0)
        _add_turns(session, run_id, "S1", vector=_unit(1), start_index=10)
        session.commit()

    with session_factory() as session:
        result = auto_enroll_run(session, run_id, GATES)
        session.commit()

    assert result.created == 2
    assert result.matched == 0
    assert result.skipped == 0

    with session_factory() as session:
        speakers = (
            session.execute(select(Speaker).where(Speaker.display_name.like("Voice %")))
            .scalars()
            .all()
        )
        assert len(speakers) == 2
        names = sorted(s.display_name for s in speakers)
        assert names == ["Voice 1", "Voice 2"]

        decisions = (
            session.execute(
                select(AdjudicationDecision).where(
                    AdjudicationDecision.pipeline_run_id == run_id,
                    AdjudicationDecision.decision == Decision.AUTO_ENROLL.value,
                )
            )
            .scalars()
            .all()
        )
        assert len(decisions) == 2

        for d in decisions:
            assert d.speaker_id is not None
            assert d.operator == "system:auto_enroll"
            assert d.idempotency_key.startswith("auto_enroll:")

        embeddings = (
            session.execute(
                select(SpeakerEmbedding).where(SpeakerEmbedding.source_pipeline_run_id == run_id)
            )
            .scalars()
            .all()
        )
        assert len(embeddings) == 2
        for e in embeddings:
            assert e.embedding_space == SPACE
            assert e.source_diarization_label in ("S0", "S1")
            assert e.source_adjudication_decision_id is not None

        states = label_states(session, run_id)
        for s in states:
            assert s.resolution is Resolution.AUTO_ENROLL
            assert s.speaker_id is not None


# -- Idempotency --------------------------------------------------------------


def test_auto_enroll_second_invocation_is_noop(
    session_factory: sessionmaker[Session],
) -> None:
    """Second call finds all labels already resolved; returns (0, 0, 0)."""
    with session_factory() as session:
        run_id = _make_run(session)
        _add_turns(session, run_id, "S0", vector=_unit(0), start_index=0)
        _add_turns(session, run_id, "S1", vector=_unit(1), start_index=10)
        session.commit()

    with session_factory() as session:
        first = auto_enroll_run(session, run_id, GATES)
        session.commit()

    assert first.created == 2

    with session_factory() as session:
        second = auto_enroll_run(session, run_id, GATES)
        session.commit()

    assert second.created == 0
    assert second.matched == 0
    assert second.skipped == 0

    with session_factory() as session:
        speaker_count = session.scalar(
            select(func.count()).select_from(Speaker).where(Speaker.display_name.like("Voice %"))
        )
        assert speaker_count == 2

        decision_count = session.scalar(
            select(func.count())
            .select_from(AdjudicationDecision)
            .where(
                AdjudicationDecision.pipeline_run_id == run_id,
            )
        )
        assert decision_count == 2


# -- Human decision preemption ------------------------------------------------


def test_auto_enroll_skips_label_with_human_decision(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as session:
        run_id = _make_run(session)
        _add_turns(session, run_id, "S0", vector=_unit(0), start_index=0)
        _add_turns(session, run_id, "S1", vector=_unit(1), start_index=10)

        human_speaker = Speaker(display_name="Alice")
        session.add(human_speaker)
        session.flush()

        record_decision(
            session,
            pipeline_run_id=run_id,
            diarization_label="S0",
            decision=Decision.ASSIGN,
            operator="ben",
            idempotency_key="human-assign-s0",
            speaker_id=human_speaker.id,
        )
        session.commit()

    with session_factory() as session:
        result = auto_enroll_run(session, run_id, GATES)
        session.commit()

    assert result.created == 1
    assert result.skipped == 0
    assert result.matched == 0

    with session_factory() as session:
        voices = (
            session.execute(select(Speaker).where(Speaker.display_name.like("Voice %")))
            .scalars()
            .all()
        )
        assert len(voices) == 1
        assert voices[0].display_name == "Voice 1"

        states = label_states(session, run_id)
        s0 = next(s for s in states if s.label == "S0")
        s1 = next(s for s in states if s.label == "S1")
        assert s0.resolution is Resolution.HUMAN_ASSIGN
        assert s1.resolution is Resolution.AUTO_ENROLL


# -- Decision injected after candidate selection (exercises _label_has_decision)


def test_auto_enroll_decision_injected_after_candidate_selection(
    session_factory: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A human decision committed (from another session) after candidates are
    selected but before per-label processing: _label_has_decision() catches it
    and the label is skipped."""
    with session_factory() as session:
        run_id = _make_run(session)
        _add_turns(session, run_id, "S0", vector=_unit(0), start_index=0)
        session.commit()

    from voxint.speakers import auto_enroll as _ae
    from voxint.speakers.matching import eligible_label_vectors as _real_elv

    def _elv_with_injection(session: Session, rid: uuid.UUID, gates: MatchingGates) -> dict:  # type: ignore[type-arg]
        result = _real_elv(session, rid, gates)
        with session_factory() as s2:
            speaker = Speaker(display_name="Injected")
            s2.add(speaker)
            s2.flush()
            record_decision(
                s2,
                pipeline_run_id=rid,
                diarization_label="S0",
                decision=Decision.ASSIGN,
                operator="ben",
                idempotency_key="injected-decision",
                speaker_id=speaker.id,
            )
            s2.commit()
        return result

    monkeypatch.setattr(_ae, "eligible_label_vectors", _elv_with_injection)

    with session_factory() as session:
        result = auto_enroll_run(session, run_id, GATES)
        session.commit()

    assert result.created == 0
    assert result.matched == 0
    assert result.skipped == 1

    with session_factory() as session:
        voice_count = session.scalar(
            select(func.count()).select_from(Speaker).where(Speaker.display_name.like("Voice %"))
        )
        assert voice_count == 0

        auto_decisions = (
            session.execute(
                select(AdjudicationDecision).where(
                    AdjudicationDecision.pipeline_run_id == run_id,
                    AdjudicationDecision.decision == Decision.AUTO_ENROLL.value,
                )
            )
            .scalars()
            .all()
        )
        assert len(auto_decisions) == 0

        states = label_states(session, run_id)
        s0 = next(s for s in states if s.label == "S0")
        assert s0.resolution is Resolution.HUMAN_ASSIGN


# -- Naming offset with pre-existing Voice N ----------------------------------


def test_auto_enroll_names_past_existing_voice_numbers(
    session_factory: sessionmaker[Session],
) -> None:
    """_next_voice_number returns MAX(N)+1; tests the gap-skipping SQL."""
    with session_factory() as session:
        session.add(Speaker(display_name="Voice 1"))
        session.add(Speaker(display_name="Voice 3"))
        session.flush()

        run_id = _make_run(session)
        _add_turns(session, run_id, "S0", vector=_unit(0), start_index=0)
        session.commit()

    with session_factory() as session:
        result = auto_enroll_run(session, run_id, GATES)
        session.commit()

    assert result.created == 1

    with session_factory() as session:
        new_speaker = session.execute(
            select(Speaker).where(
                Speaker.display_name.like("Voice %"),
                Speaker.display_name.notin_(["Voice 1", "Voice 3"]),
            )
        ).scalar_one()
        assert new_speaker.display_name == "Voice 4"


# -- Intra-run consolidation --------------------------------------------------


def test_auto_enroll_two_labels_same_voice_consolidate(
    session_factory: sessionmaker[Session],
) -> None:
    """Two unresolved labels with identical embeddings: the first creates a
    speaker, the second matches it (roster re-read per label)."""
    vec = _unit(5)
    with session_factory() as session:
        run_id = _make_run(session)
        _add_turns(session, run_id, "S0", vector=vec, start_index=0)
        _add_turns(session, run_id, "S1", vector=vec, start_index=10)
        session.commit()

    with session_factory() as session:
        result = auto_enroll_run(session, run_id, GATES)
        session.commit()

    assert result.created == 1
    assert result.matched == 1
    assert result.skipped == 0

    with session_factory() as session:
        voices = (
            session.execute(select(Speaker).where(Speaker.display_name.like("Voice %")))
            .scalars()
            .all()
        )
        assert len(voices) == 1

        decisions = (
            session.execute(
                select(AdjudicationDecision).where(
                    AdjudicationDecision.pipeline_run_id == run_id,
                    AdjudicationDecision.decision == Decision.AUTO_ENROLL.value,
                )
            )
            .scalars()
            .all()
        )
        assert len(decisions) == 2
        speaker_ids = {d.speaker_id for d in decisions}
        assert len(speaker_ids) == 1

        embeddings = (
            session.execute(
                select(SpeakerEmbedding).where(SpeakerEmbedding.source_pipeline_run_id == run_id)
            )
            .scalars()
            .all()
        )
        assert len(embeddings) == 2
        labels = {e.source_diarization_label for e in embeddings}
        assert labels == {"S0", "S1"}


# -- Per-label failure containment --------------------------------------------


def test_auto_enroll_per_label_failure_containment(
    session_factory: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An exception inside one label's savepoint does not roll back siblings."""
    with session_factory() as session:
        run_id = _make_run(session)
        _add_turns(session, run_id, "S0", vector=_unit(0), start_index=0)
        _add_turns(session, run_id, "S1", vector=_unit(1), start_index=10)
        session.commit()

    from voxint.speakers import auto_enroll as _ae

    real_record = record_decision

    def _fail_on_s0(*args: object, **kwargs: object) -> object:
        if kwargs.get("diarization_label") == "S0":
            raise RuntimeError("injected failure for S0")
        return real_record(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(_ae, "record_decision", _fail_on_s0)

    with session_factory() as session:
        result = auto_enroll_run(session, run_id, GATES)
        session.commit()

    assert result.created == 1
    assert result.skipped == 1

    with session_factory() as session:
        voices = (
            session.execute(select(Speaker).where(Speaker.display_name.like("Voice %")))
            .scalars()
            .all()
        )
        assert len(voices) == 1

        decisions = (
            session.execute(
                select(AdjudicationDecision).where(
                    AdjudicationDecision.pipeline_run_id == run_id,
                    AdjudicationDecision.decision == Decision.AUTO_ENROLL.value,
                )
            )
            .scalars()
            .all()
        )
        assert len(decisions) == 1
        assert decisions[0].diarization_label == "S1"

        states = label_states(session, run_id)
        s0 = next(s for s in states if s.label == "S0")
        s1 = next(s for s in states if s.label == "S1")
        assert s0.resolution is Resolution.UNRESOLVED
        assert s1.resolution is Resolution.AUTO_ENROLL


# -- Archived speaker not matched ---------------------------------------------


def test_auto_enroll_does_not_match_archived_speaker(
    session_factory: sessionmaker[Session],
) -> None:
    vec = _unit(7)
    with session_factory() as session:
        archived_id = _enroll_speaker(session, "Archived Person", vector=vec)
        archived = session.get(Speaker, archived_id)
        assert archived is not None
        archived.deleted_at = datetime.now(UTC)
        session.flush()

        run_id = _make_run(session)
        _add_turns(session, run_id, "S0", vector=vec, start_index=0)
        session.commit()

    with session_factory() as session:
        result = auto_enroll_run(session, run_id, GATES)
        session.commit()

    assert result.created == 1
    assert result.matched == 0

    with session_factory() as session:
        new_speaker = session.execute(
            select(Speaker).where(Speaker.display_name == "Voice 1")
        ).scalar_one()
        assert new_speaker.id != archived_id


# -- Matching an existing active speaker --------------------------------------


def test_auto_enroll_matches_active_roster_speaker(
    session_factory: sessionmaker[Session],
) -> None:
    vec = _unit(3)
    with session_factory() as session:
        existing_id = _enroll_speaker(session, "Known Speaker", vector=vec)

        run_id = _make_run(session)
        _add_turns(session, run_id, "S0", vector=vec, start_index=0)
        session.commit()

    with session_factory() as session:
        result = auto_enroll_run(session, run_id, GATES)
        session.commit()

    assert result.created == 0
    assert result.matched == 1
    assert result.skipped == 0

    with session_factory() as session:
        decision = session.execute(
            select(AdjudicationDecision).where(
                AdjudicationDecision.pipeline_run_id == run_id,
                AdjudicationDecision.decision == Decision.AUTO_ENROLL.value,
            )
        ).scalar_one()
        assert decision.speaker_id == existing_id

        voice_count = session.scalar(
            select(func.count()).select_from(Speaker).where(Speaker.display_name.like("Voice %"))
        )
        assert voice_count == 0


# -- Grounding floor: independent gate predicates -----------------------------


def test_auto_enroll_skips_label_below_turn_floor(
    session_factory: sessionmaker[Session],
) -> None:
    """Enough seconds but too few turns: grounded_min_turns gate fires."""
    with session_factory() as session:
        run_id = _make_run(session)
        _add_turns(session, run_id, "S0", vector=_unit(0), count=4, start_index=0)
        _add_turns(
            session,
            run_id,
            "S1",
            vector=_unit(1),
            count=GATES.grounded_min_turns - 1,
            duration=GATES.grounded_min_seconds + 1.0,
            start_index=10,
        )
        session.commit()

    with session_factory() as session:
        result = auto_enroll_run(session, run_id, GATES)
        session.commit()

    assert result.created == 1
    assert result.skipped == 1

    with session_factory() as session:
        states = label_states(session, run_id)
        s0 = next(s for s in states if s.label == "S0")
        s1 = next(s for s in states if s.label == "S1")
        assert s0.resolution is Resolution.AUTO_ENROLL
        assert s1.resolution is Resolution.UNRESOLVED


def test_auto_enroll_skips_label_below_seconds_floor(
    session_factory: sessionmaker[Session],
) -> None:
    """Enough turns but too few seconds: grounded_min_seconds gate fires."""
    seconds_per_turn = (GATES.grounded_min_seconds - 1.0) / (GATES.grounded_min_turns + 1)
    with session_factory() as session:
        run_id = _make_run(session)
        _add_turns(session, run_id, "S0", vector=_unit(0), count=4, start_index=0)
        _add_turns(
            session,
            run_id,
            "S1",
            vector=_unit(1),
            count=GATES.grounded_min_turns + 1,
            duration=seconds_per_turn,
            start_index=10,
        )
        session.commit()

    with session_factory() as session:
        result = auto_enroll_run(session, run_id, GATES)
        session.commit()

    assert result.created == 1
    assert result.skipped == 1

    with session_factory() as session:
        states = label_states(session, run_id)
        s0 = next(s for s in states if s.label == "S0")
        s1 = next(s for s in states if s.label == "S1")
        assert s0.resolution is Resolution.AUTO_ENROLL
        assert s1.resolution is Resolution.UNRESOLVED


# -- Evidence persistence (#434) -----------------------------------------------


def _evidence_for(session: Session, run_id: uuid.UUID) -> dict[str, AutoEnrollEvidence]:
    rows = (
        session.execute(
            select(AutoEnrollEvidence).where(AutoEnrollEvidence.pipeline_run_id == run_id)
        )
        .scalars()
        .all()
    )
    return {r.diarization_label: r for r in rows}


def test_evidence_created_for_new_speakers(
    session_factory: sessionmaker[Session],
) -> None:
    """Created labels store the match rejection reason, not a generic 'created'."""
    with session_factory() as session:
        run_id = _make_run(session)
        _add_turns(session, run_id, "S0", vector=_unit(0), start_index=0)
        _add_turns(session, run_id, "S1", vector=_unit(1), start_index=10)
        session.commit()

    with session_factory() as session:
        auto_enroll_run(session, run_id, GATES)
        session.commit()

    with session_factory() as session:
        evidence = _evidence_for(session, run_id)
        assert len(evidence) == 2
        for label in ("S0", "S1"):
            e = evidence[label]
            assert e.decision == AE_DECISION_CREATED
            assert e.embedding_space == SPACE
            assert e.eligible_turns >= GATES.grounded_min_turns
            assert e.eligible_seconds >= GATES.grounded_min_seconds
        # S0 is created first with no roster
        assert evidence["S0"].reason == AE_REASON_NO_ROSTER
        # S1 runs after S0 created a speaker; orthogonal vector => below cosine
        assert evidence["S1"].reason == AE_REASON_BELOW_COSINE


def test_evidence_linked_for_matched_speaker(
    session_factory: sessionmaker[Session],
) -> None:
    """A linked label produces evidence with the matched speaker and cosine."""
    vec = _unit(3)
    with session_factory() as session:
        existing_id = _enroll_speaker(session, "Known Speaker", vector=vec)
        run_id = _make_run(session)
        _add_turns(session, run_id, "S0", vector=vec, start_index=0)
        session.commit()

    with session_factory() as session:
        auto_enroll_run(session, run_id, GATES)
        session.commit()

    with session_factory() as session:
        evidence = _evidence_for(session, run_id)
        assert len(evidence) == 1
        e = evidence["S0"]
        assert e.decision == AE_DECISION_LINKED
        assert e.reason == AE_REASON_MATCHED
        assert e.top_speaker_id == existing_id
        assert e.similarity is not None
        assert e.similarity > GATES.min_cosine
        assert e.vote_agreement is not None


def test_evidence_skipped_for_eligibility_failures(
    session_factory: sessionmaker[Session],
) -> None:
    """Labels failing eligibility produce skipped evidence with the right reason."""
    with session_factory() as session:
        run_id = _make_run(session)
        _add_turns(session, run_id, "S0", vector=_unit(0), count=4, start_index=0)
        _add_turns(
            session,
            run_id,
            "S1",
            vector=_unit(1),
            count=GATES.grounded_min_turns - 1,
            duration=GATES.grounded_min_seconds + 1.0,
            start_index=10,
        )
        session.commit()

    with session_factory() as session:
        auto_enroll_run(session, run_id, GATES)
        session.commit()

    with session_factory() as session:
        evidence = _evidence_for(session, run_id)
        assert "S0" in evidence
        assert "S1" in evidence
        e_s1 = evidence["S1"]
        assert e_s1.decision == AE_DECISION_SKIPPED
        assert e_s1.reason == AE_REASON_TOO_FEW_TURNS
        assert e_s1.top_speaker_id is None
        assert e_s1.similarity is None


def test_evidence_skipped_below_seconds(
    session_factory: sessionmaker[Session],
) -> None:
    seconds_per_turn = (GATES.grounded_min_seconds - 1.0) / (GATES.grounded_min_turns + 1)
    with session_factory() as session:
        run_id = _make_run(session)
        _add_turns(session, run_id, "S0", vector=_unit(0), count=4, start_index=0)
        _add_turns(
            session,
            run_id,
            "S1",
            vector=_unit(1),
            count=GATES.grounded_min_turns + 1,
            duration=seconds_per_turn,
            start_index=10,
        )
        session.commit()

    with session_factory() as session:
        auto_enroll_run(session, run_id, GATES)
        session.commit()

    with session_factory() as session:
        evidence = _evidence_for(session, run_id)
        e_s1 = evidence["S1"]
        assert e_s1.decision == AE_DECISION_SKIPPED
        assert e_s1.reason == AE_REASON_TOO_LITTLE_SPEECH


def test_evidence_skipped_existing_decision(
    session_factory: sessionmaker[Session],
) -> None:
    """Labels with an existing human decision produce skipped/existing_decision evidence."""
    with session_factory() as session:
        run_id = _make_run(session)
        _add_turns(session, run_id, "S0", vector=_unit(0), start_index=0)

        human_speaker = Speaker(display_name="Alice")
        session.add(human_speaker)
        session.flush()
        record_decision(
            session,
            pipeline_run_id=run_id,
            diarization_label="S0",
            decision=Decision.ASSIGN,
            operator="ben",
            idempotency_key="human-assign-s0",
            speaker_id=human_speaker.id,
        )
        session.commit()

    with session_factory() as session:
        auto_enroll_run(session, run_id, GATES)
        session.commit()

    with session_factory() as session:
        evidence = _evidence_for(session, run_id)
        # S0 already resolved pre-filter, so no evidence (not even a candidate)
        assert len(evidence) == 0


def test_evidence_skipped_mid_run_decision_injection(
    session_factory: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A decision injected between candidate selection and the advisory lock
    is caught by the post-lock re-derivation: the label drops from the
    candidate list entirely, so no evidence row is written (the concurrent
    worker's own evidence, if any, is preserved)."""
    with session_factory() as session:
        run_id = _make_run(session)
        _add_turns(session, run_id, "S0", vector=_unit(0), start_index=0)
        session.commit()

    from voxint.speakers import auto_enroll as _ae
    from voxint.speakers.matching import eligible_label_vectors as _real_elv

    def _elv_with_injection(session: Session, rid: uuid.UUID, gates: MatchingGates) -> dict:  # type: ignore[type-arg]
        result = _real_elv(session, rid, gates)
        with session_factory() as s2:
            speaker = Speaker(display_name="Injected")
            s2.add(speaker)
            s2.flush()
            record_decision(
                s2,
                pipeline_run_id=rid,
                diarization_label="S0",
                decision=Decision.ASSIGN,
                operator="ben",
                idempotency_key="injected-decision",
                speaker_id=speaker.id,
            )
            s2.commit()
        return result

    monkeypatch.setattr(_ae, "eligible_label_vectors", _elv_with_injection)

    with session_factory() as session:
        auto_enroll_run(session, run_id, GATES)
        session.commit()

    with session_factory() as session:
        evidence = _evidence_for(session, run_id)
        # Post-lock re-derivation drops the resolved label; no evidence written
        assert len(evidence) == 0


def test_evidence_for_exception(
    session_factory: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An exception during processing produces skipped/exception evidence."""
    with session_factory() as session:
        run_id = _make_run(session)
        _add_turns(session, run_id, "S0", vector=_unit(0), start_index=0)
        _add_turns(session, run_id, "S1", vector=_unit(1), start_index=10)
        session.commit()

    from voxint.speakers import auto_enroll as _ae

    real_record = record_decision

    def _fail_on_s0(*args: object, **kwargs: object) -> object:
        if kwargs.get("diarization_label") == "S0":
            raise RuntimeError("injected failure for S0")
        return real_record(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(_ae, "record_decision", _fail_on_s0)

    with session_factory() as session:
        auto_enroll_run(session, run_id, GATES)
        session.commit()

    with session_factory() as session:
        evidence = _evidence_for(session, run_id)
        assert len(evidence) == 2
        e_s0 = evidence["S0"]
        assert e_s0.decision == AE_DECISION_SKIPPED
        assert e_s0.reason == AE_REASON_EXCEPTION
        e_s1 = evidence["S1"]
        assert e_s1.decision == AE_DECISION_CREATED
        # S0 failed (exception); S1 created with no roster (S0 never enrolled)
        assert e_s1.reason == AE_REASON_NO_ROSTER


def test_evidence_consolidation_first_created_second_linked(
    session_factory: sessionmaker[Session],
) -> None:
    """Intra-run: first label creates, second links. Evidence reflects both."""
    vec = _unit(5)
    with session_factory() as session:
        run_id = _make_run(session)
        _add_turns(session, run_id, "S0", vector=vec, start_index=0)
        _add_turns(session, run_id, "S1", vector=vec, start_index=10)
        session.commit()

    with session_factory() as session:
        auto_enroll_run(session, run_id, GATES)
        session.commit()

    with session_factory() as session:
        evidence = _evidence_for(session, run_id)
        assert len(evidence) == 2
        decisions = {e.decision for e in evidence.values()}
        assert AE_DECISION_CREATED in decisions
        assert AE_DECISION_LINKED in decisions
        linked = [e for e in evidence.values() if e.decision == AE_DECISION_LINKED]
        assert len(linked) == 1
        assert linked[0].top_speaker_id is not None
        assert linked[0].similarity is not None


def test_evidence_idempotent_second_run_no_duplicates(
    session_factory: sessionmaker[Session],
) -> None:
    """Second invocation is a no-op and does not duplicate evidence rows."""
    with session_factory() as session:
        run_id = _make_run(session)
        _add_turns(session, run_id, "S0", vector=_unit(0), start_index=0)
        session.commit()

    with session_factory() as session:
        auto_enroll_run(session, run_id, GATES)
        session.commit()

    with session_factory() as session:
        auto_enroll_run(session, run_id, GATES)
        session.commit()

    with session_factory() as session:
        evidence = _evidence_for(session, run_id)
        assert len(evidence) == 1
        assert evidence["S0"].decision == AE_DECISION_CREATED


def test_evidence_near_miss_captures_diagnostics(
    session_factory: sessionmaker[Session],
) -> None:
    """A near-miss (cosine between accept and noise floor) persists diagnostics."""
    import numpy as np

    near_miss_vec = [0.0] * EMBEDDING_DIM
    near_miss_vec[0] = 0.55
    near_miss_vec[1] = np.sqrt(1 - 0.55**2)
    roster_vec = _unit(0)

    with session_factory() as session:
        _enroll_speaker(session, "Roster Person", vector=roster_vec)
        run_id = _make_run(session)
        _add_turns(session, run_id, "S0", vector=near_miss_vec, start_index=0)
        session.commit()

    with session_factory() as session:
        auto_enroll_run(session, run_id, GATES)
        session.commit()

    with session_factory() as session:
        evidence = _evidence_for(session, run_id)
        e = evidence["S0"]
        assert e.decision == AE_DECISION_CREATED
        assert e.reason == AE_REASON_BELOW_COSINE
        assert e.top_speaker_id is not None
        assert e.similarity is not None
        assert e.similarity < GATES.min_cosine
        assert e.similarity > 0.0
        assert e.roster_size == 1


def test_evidence_check_constraints_reject_bad_decision(
    session_factory: sessionmaker[Session],
) -> None:
    """The decision CHECK constraint rejects values outside the taxonomy."""
    from sqlalchemy.exc import IntegrityError as SAIntegrityError

    with session_factory() as session:
        run_id = _make_run(session)
        session.commit()

    with session_factory() as session:
        session.add(
            AutoEnrollEvidence(
                pipeline_run_id=run_id,
                diarization_label="BAD",
                decision="invalid_decision",
                reason="test",
                eligible_turns=0,
                eligible_seconds=0.0,
            )
        )
        with pytest.raises(SAIntegrityError, match="auto_enroll_evidence_decision_check"):
            session.flush()


# -- An undone ruling (issue #880) ---------------------------------------------


def _assign_then_undo(
    session_factory: sessionmaker[Session], run_id: uuid.UUID, label: str
) -> None:
    """A human assign on ``label`` and its Undo, committed apart so the two
    rows never share ``created_at`` (newest-wins would fall to the uuid)."""
    from voxint.adjudication.undo import undo_decision

    with session_factory() as session:
        speaker = Speaker(display_name="Mis-click")
        session.add(speaker)
        session.flush()
        row = record_decision(
            session,
            pipeline_run_id=run_id,
            diarization_label=label,
            decision=Decision.ASSIGN,
            operator="ben",
            idempotency_key=f"misclick-{label}",
            speaker_id=speaker.id,
        )
        session.commit()
        undo_decision(
            session,
            run_id=run_id,
            decision_id=row.id,
            operator="ben",
            idempotency_key=f"undo-misclick-{label}",
            grace_seconds=600.0,
        )
        session.commit()


def test_auto_enroll_treats_an_undone_label_as_never_decided(
    session_factory: sessionmaker[Session],
) -> None:
    """Undo restores "as if never decided" (effective_decisions), so the
    per-label re-check must not see the voided assign or its REVOKE. It used
    to read them with scalar_one_or_none and raise MultipleResultsFound."""
    with session_factory() as session:
        run_id = _make_run(session)
        _add_turns(session, run_id, "S0", vector=_unit(0), start_index=0)
        session.commit()
    _assign_then_undo(session_factory, run_id, "S0")

    with session_factory() as session:
        result = auto_enroll_run(session, run_id, GATES)
        session.commit()

    assert (result.created, result.matched, result.skipped) == (1, 0, 0)
    with session_factory() as session:
        assert _evidence_for(session, run_id)["S0"].decision == AE_DECISION_CREATED
        (state,) = label_states(session, run_id)
        assert state.resolution is Resolution.AUTO_ENROLL


def test_backfill_cli_enrolls_an_undone_label_without_a_traceback(
    session_factory: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """`voxint speakers auto-enroll-backfill` selects a run whose only open
    voice was undone (the SQL mirror now agrees it is open), and enrolls it
    like any other unresolved voice. A second pass finds nothing to do."""
    from sqlalchemy import create_engine

    from voxint.cli import main

    monkeypatch.setattr(
        "voxint.cli._engine_or_report",
        lambda **_kwargs: (create_engine(session_factory.kw["bind"].url), 0),
    )
    with session_factory() as session:
        run_id = _make_run(session)
        _add_turns(session, run_id, "S0", vector=_unit(0), start_index=0)
        session.commit()
    _assign_then_undo(session_factory, run_id, "S0")

    assert main(["speakers", "auto-enroll-backfill"]) == 0
    out = capsys.readouterr().out
    assert f"{run_id}: 1 created, 0 matched, 0 skipped" in out
    assert "0 failed" in out
    assert not [r for r in caplog.records if r.exc_info], "a label raised"
    with session_factory() as session:
        assert _evidence_for(session, run_id)["S0"].decision == AE_DECISION_CREATED
        (state,) = label_states(session, run_id)
        assert state.resolution is Resolution.AUTO_ENROLL

    assert main(["speakers", "auto-enroll-backfill"]) == 0
    assert "summary: 0 run(s)" in capsys.readouterr().out


# -- A restart from transcription and the cycle-keyed ruling (issue #881) -----


def _restart(
    session_factory: sessionmaker[Session],
    run_id: uuid.UUID,
    from_stage: Stage | None = None,
) -> None:
    """A real restart (``restart_run``) of a completed run, committed. From
    transcription or earlier it voids every ruling with restart-void REVOKEs,
    deletes the run's speaker embeddings and diarization turns, and bumps
    ``processing_cycle``, all in one transaction."""
    from voxint.ingest.service import restart_run

    with session_factory() as session:
        restart_run(
            session,
            run_id,
            from_stage=from_stage,
            acknowledge_void=True,
            acknowledge_label_risk=True,
            acknowledge_editorial=True,
        )
        session.commit()


def _rediarize(
    session_factory: sessionmaker[Session],
    run_id: uuid.UUID,
    labels: dict[str, list[float]],
) -> None:
    """Stand in for the restarted pipeline: new turns under the SAME label
    names, then the run is completed again."""
    from sqlalchemy import update

    with session_factory() as session:
        for index, (label, vector) in enumerate(labels.items()):
            _add_turns(session, run_id, label, vector=vector, start_index=index * 10)
        session.execute(
            update(PipelineRun)
            .where(PipelineRun.id == run_id)
            .values(status=RunStatus.COMPLETED.value, current_stage=None)
        )
        session.commit()


def _ae_rows(session: Session, run_id: uuid.UUID, label: str) -> list[AdjudicationDecision]:
    return list(
        session.scalars(
            select(AdjudicationDecision)
            .where(
                AdjudicationDecision.pipeline_run_id == run_id,
                AdjudicationDecision.diarization_label == label,
                AdjudicationDecision.decision == Decision.AUTO_ENROLL.value,
            )
            .order_by(AdjudicationDecision.created_at)
        )
    )


def _cycle(session: Session, run_id: uuid.UUID) -> int:
    return session.scalars(
        select(PipelineRun.processing_cycle).where(PipelineRun.id == run_id)
    ).one()


def _revoke(
    session_factory: sessionmaker[Session], target_id: uuid.UUID, *, key: str | None = None
) -> None:
    """A REVOKE of ``target_id`` as an operator's undo writes it (``undo:<id>``).
    No console route undoes an auto-save today; the ledger allows it, and
    auto-enroll must treat it as "undone, do not redo"."""
    with session_factory() as session:
        target = session.get(AdjudicationDecision, target_id)
        assert target is not None
        record_decision(
            session,
            pipeline_run_id=target.pipeline_run_id,
            diarization_label=target.diarization_label,
            decision=Decision.REVOKE,
            operator="ben",
            idempotency_key=key or f"undo:{target_id}",
            voids_decision_id=target_id,
            is_undo=True,
        )
        session.commit()


def _legacy_auto_enroll(
    session_factory: sessionmaker[Session], run_id: uuid.UUID, label: str, vector: list[float]
) -> uuid.UUID:
    """What auto-enrollment wrote before #881: the uncycled key, a new
    "Voice N", its centroid and "created" evidence. Returns the ruling's id."""
    from voxint.speakers.auto_enroll import legacy_auto_enroll_key

    with session_factory() as session:
        speaker = Speaker(display_name="Voice 1")
        session.add(speaker)
        session.flush()
        row = record_decision(
            session,
            pipeline_run_id=run_id,
            diarization_label=label,
            decision=Decision.AUTO_ENROLL,
            operator="system:auto_enroll",
            idempotency_key=legacy_auto_enroll_key(run_id, label),
            speaker_id=speaker.id,
        )
        session.add(
            SpeakerEmbedding(
                speaker_id=speaker.id,
                embedding_space=SPACE,
                embedding=vector,
                source_pipeline_run_id=run_id,
                source_diarization_label=label,
                source_adjudication_decision_id=row.id,
            )
        )
        session.add(
            AutoEnrollEvidence(
                pipeline_run_id=run_id,
                diarization_label=label,
                decision=AE_DECISION_CREATED,
                reason=AE_REASON_NO_ROSTER,
                embedding_space=SPACE,
                eligible_turns=4,
                eligible_seconds=32.0,
            )
        )
        session.commit()
        return row.id


def _no_errors(caplog: pytest.LogCaptureFixture) -> None:
    assert not [r for r in caplog.records if r.levelname in ("ERROR", "CRITICAL")]


def _enrolled_run(session_factory: sessionmaker[Session], vector: list[float]) -> uuid.UUID:
    with session_factory() as session:
        run_id = _make_run(session)
        _add_turns(session, run_id, "S0", vector=vector)
        session.commit()
    with session_factory() as session:
        assert auto_enroll_run(session, run_id, GATES).created == 1
        session.commit()
    return run_id


def test_created_voice_stores_placeholder_state_and_provenance(
    session_factory: sessionmaker[Session],
) -> None:
    """#935: the pass that saves a voice stores, on the speaker, that it is an
    unnamed placeholder and the recording and label it came from. A voice it
    only links keeps its own values."""
    with session_factory() as session:
        run_id = _make_run(session)
        media_id = session.get_one(PipelineRun, run_id).media_item_id
        person = _enroll_speaker(session, "Anna", _unit(9))
        _add_turns(session, run_id, "S0", vector=_unit(0))
        _add_turns(session, run_id, "S1", vector=_unit(9), start_index=10)
        session.commit()
    with session_factory() as session:
        result = auto_enroll_run(session, run_id, GATES)
        session.commit()
    assert (result.created, result.matched) == (1, 1)
    with session_factory() as session:
        (created_row,) = _ae_rows(session, run_id, "S0")
        assert created_row.speaker_id is not None
        saved = session.get_one(Speaker, created_row.speaker_id)
        assert (saved.is_placeholder, saved.source_media_id, saved.source_label) == (
            True,
            media_id,
            "S0",
        )
        linked = session.get_one(Speaker, person)
        assert (linked.is_placeholder, linked.source_media_id, linked.source_label) == (
            False,
            None,
            None,
        )


def test_auto_enroll_key_carries_the_processing_cycle(
    session_factory: sessionmaker[Session],
) -> None:
    from voxint.speakers.auto_enroll import auto_enroll_key

    run_id = _enrolled_run(session_factory, _unit(0))
    with session_factory() as session:
        (row,) = _ae_rows(session, run_id, "S0")
        assert row.idempotency_key == auto_enroll_key(run_id, "S0", 1)
        assert row.idempotency_key.endswith(":c1")


def test_restart_fate_of_the_old_placeholder_and_its_embedding(
    session_factory: sessionmaker[Session],
) -> None:
    """Pinned fact (#881): a restart from transcription deletes the speaker
    embeddings its run produced, and a placeholder left with no embedding and
    no live ruling is archived. So the next cycle cannot match it and saves a
    new, higher-numbered "Voice N"."""
    run_id = _enrolled_run(session_factory, _unit(0))
    with session_factory() as session:
        (row,) = _ae_rows(session, run_id, "S0")
        old_speaker = row.speaker_id
    _restart(session_factory, run_id)
    with session_factory() as session:
        assert _cycle(session, run_id) == 2
        assert (
            session.scalar(
                select(func.count())
                .select_from(SpeakerEmbedding)
                .where(SpeakerEmbedding.speaker_id == old_speaker)
            )
            == 0
        )
        speaker = session.get(Speaker, old_speaker)
        assert speaker is not None and speaker.deleted_at is not None

    _rediarize(session_factory, run_id, {"S0": _unit(0)})
    with session_factory() as session:
        result = auto_enroll_run(session, run_id, GATES)
        session.commit()
    assert (result.created, result.matched, result.skipped) == (1, 0, 0)
    with session_factory() as session:
        old, new = _ae_rows(session, run_id, "S0")
        assert old.speaker_id == old_speaker
        assert new.speaker_id != old_speaker
        fresh = session.get(Speaker, new.speaker_id)
        assert fresh is not None and fresh.display_name == "Voice 2"


def test_restart_same_voice_is_saved_again_under_the_new_cycle_key(
    session_factory: sessionmaker[Session],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Before #881 the label was skipped forever after a restart; the fixed
    key would have replayed the voided row."""
    from voxint.speakers.auto_enroll import auto_enroll_key

    run_id = _enrolled_run(session_factory, _unit(0))
    _restart(session_factory, run_id)
    _rediarize(session_factory, run_id, {"S0": _unit(0)})
    caplog.clear()

    with session_factory() as session:
        result = auto_enroll_run(session, run_id, GATES)
        session.commit()

    assert (result.created, result.matched, result.skipped, result.stale) == (1, 0, 0, False)
    _no_errors(caplog)
    with session_factory() as session:
        _old, new = _ae_rows(session, run_id, "S0")
        assert new.idempotency_key == auto_enroll_key(run_id, "S0", 2)
        evidence = _evidence_for(session, run_id)["S0"]
        assert evidence.decision == AE_DECISION_CREATED
        (state,) = label_states(session, run_id)
        assert state.resolution is Resolution.AUTO_ENROLL
        assert state.speaker_id == new.speaker_id
        assert (
            session.scalar(
                select(func.count())
                .select_from(SpeakerEmbedding)
                .where(SpeakerEmbedding.source_adjudication_decision_id == new.id)
            )
            == 1
        )


def test_restart_different_voice_links_without_a_conflicting_replay(
    session_factory: sessionmaker[Session],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The re-diarized label now sounds like a known speaker: a ruling for
    another speaker. Under the fixed key that was a ConflictingReplayError and
    "exception" evidence."""
    run_id = _enrolled_run(session_factory, _unit(0))
    with session_factory() as session:
        alice = _enroll_speaker(session, "Alice", _unit(7))
        session.commit()
    _restart(session_factory, run_id)
    _rediarize(session_factory, run_id, {"S0": _unit(7)})
    caplog.clear()

    with session_factory() as session:
        result = auto_enroll_run(session, run_id, GATES)
        session.commit()

    assert (result.created, result.matched, result.skipped) == (0, 1, 0)
    _no_errors(caplog)
    with session_factory() as session:
        old, new = _ae_rows(session, run_id, "S0")
        assert new.speaker_id == alice != old.speaker_id
        evidence = _evidence_for(session, run_id)["S0"]
        assert evidence.decision == AE_DECISION_LINKED
        assert evidence.reason != AE_REASON_EXCEPTION


def test_legacy_row_voided_by_a_restart_does_not_block(
    session_factory: sessionmaker[Session],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A row from before #881 (uncycled key) that a restart voided: the label
    is saved again in the new cycle, without touching the old key."""
    from voxint.speakers.auto_enroll import auto_enroll_key

    with session_factory() as session:
        run_id = _make_run(session)
        _add_turns(session, run_id, "S0", vector=_unit(0))
        session.commit()
    _legacy_auto_enroll(session_factory, run_id, "S0", _unit(0))
    _restart(session_factory, run_id)
    _rediarize(session_factory, run_id, {"S0": _unit(0)})
    caplog.clear()

    with session_factory() as session:
        result = auto_enroll_run(session, run_id, GATES)
        session.commit()

    assert result.created == 1
    _no_errors(caplog)
    with session_factory() as session:
        _legacy, new = _ae_rows(session, run_id, "S0")
        assert new.idempotency_key == auto_enroll_key(run_id, "S0", 2)


def test_same_cycle_undo_is_not_redone(
    session_factory: sessionmaker[Session],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Undo restores "as if never decided", but auto-enroll never redoes an
    undone auto-save: no new ruling, no new embedding, and the voided row is
    never replayed."""
    run_id = _enrolled_run(session_factory, _unit(0))
    with session_factory() as session:
        (row,) = _ae_rows(session, run_id, "S0")
        embeddings_before = session.scalar(select(func.count()).select_from(SpeakerEmbedding))
        evidence_before = _evidence_for(session, run_id)["S0"].decision
    _revoke(session_factory, row.id)
    caplog.clear()

    with session_factory() as session:
        (state,) = label_states(session, run_id)
        assert state.resolution is Resolution.UNRESOLVED
        result = auto_enroll_run(session, run_id, GATES)
        session.commit()

    assert (result.created, result.matched, result.skipped) == (0, 0, 0)
    _no_errors(caplog)
    with session_factory() as session:
        assert [r.id for r in _ae_rows(session, run_id, "S0")] == [row.id]
        assert (
            session.scalar(select(func.count()).select_from(SpeakerEmbedding)) == embeddings_before
        )
        assert _evidence_for(session, run_id)["S0"].decision == evidence_before


def test_undo_committed_while_enrolling_is_honoured_under_the_lock(
    session_factory: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The authoritative tombstone check runs under the run lock: an undo the
    first (unlocked) check missed still wins, so the voided row is never
    replayed (a replay would also collide on its embedding)."""
    from voxint.speakers import auto_enroll as _ae

    run_id = _enrolled_run(session_factory, _unit(0))
    with session_factory() as session:
        (row,) = _ae_rows(session, run_id, "S0")
        _add_turns(session, run_id, "S1", vector=_unit(3), start_index=40)
        session.commit()
    _revoke(session_factory, row.id)

    real_tombstoned = _ae._tombstoned_labels
    calls: list[list[str]] = []

    def _first_check_ran_before_the_undo(
        session: Session, rid: uuid.UUID, cycle: int, labels: list[str]
    ) -> set[str]:
        calls.append(sorted(labels))
        return set() if len(calls) == 1 else real_tombstoned(session, rid, cycle, labels)

    monkeypatch.setattr(_ae, "_tombstoned_labels", _first_check_ran_before_the_undo)
    caplog.clear()
    with session_factory() as session:
        result = auto_enroll_run(session, run_id, GATES)
        session.commit()

    assert calls == [["S0", "S1"], ["S0", "S1"]]
    assert (result.created, result.matched, result.skipped) == (1, 0, 1)
    _no_errors(caplog)
    with session_factory() as session:
        assert [r.id for r in _ae_rows(session, run_id, "S0")] == [row.id]
        assert len(_ae_rows(session, run_id, "S1")) == 1
        assert "S0" in _evidence_for(session, run_id)
        assert _evidence_for(session, run_id)["S0"].reason != AE_REASON_EXCEPTION


def test_legacy_row_undone_before_deploy_is_still_skipped(
    session_factory: sessionmaker[Session],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """An uncycled row an operator undid (a REVOKE that is not a restart's)
    keeps the label from being saved again."""
    with session_factory() as session:
        run_id = _make_run(session)
        _add_turns(session, run_id, "S0", vector=_unit(0))
        session.commit()
    legacy_id = _legacy_auto_enroll(session_factory, run_id, "S0", _unit(0))
    _revoke(session_factory, legacy_id)
    caplog.clear()

    with session_factory() as session:
        result = auto_enroll_run(session, run_id, GATES)
        session.commit()

    assert (result.created, result.matched, result.skipped) == (0, 0, 0)
    _no_errors(caplog)
    with session_factory() as session:
        assert [r.id for r in _ae_rows(session, run_id, "S0")] == [legacy_id]


def test_older_cycle_undo_does_not_block_the_next_cycle(
    session_factory: sessionmaker[Session],
) -> None:
    """A cycled row undone in cycle 1, then a restart (which leaves an
    already-voided row alone): cycle 2 is a new diarization, so it saves."""
    run_id = _enrolled_run(session_factory, _unit(0))
    with session_factory() as session:
        (row,) = _ae_rows(session, run_id, "S0")
    _revoke(session_factory, row.id)
    _restart(session_factory, run_id)
    _rediarize(session_factory, run_id, {"S0": _unit(0)})

    with session_factory() as session:
        result = auto_enroll_run(session, run_id, GATES)
        session.commit()
    assert result.created == 1


def test_cycle_bump_without_void_skips_the_live_row(
    session_factory: sessionmaker[Session],
) -> None:
    """A restart past transcription (here from Enhance + match) bumps the
    cycle but keeps the label ruling: the live auto-enroll row still resolves
    the label, so nothing is written twice."""
    from voxint.db.models import StageRun, StageStatus, TranscriptSegment

    run_id = _enrolled_run(session_factory, _unit(0))
    with session_factory() as session:
        session.add(
            StageRun(
                pipeline_run_id=run_id,
                stage=Stage.DIARIZE_EMBED.value,
                status=StageStatus.COMPLETED.value,
            )
        )
        session.add(
            TranscriptSegment(
                pipeline_run_id=run_id,
                segment_index=0,
                start_seconds=0.0,
                end_seconds=8.0,
                raw_text="hello",
                diarization_label="S0",
            )
        )
        session.commit()
    _restart(session_factory, run_id, Stage.ENHANCE_MATCH)
    _rediarize(session_factory, run_id, {})

    with session_factory() as session:
        assert _cycle(session, run_id) == 2
        result = auto_enroll_run(session, run_id, GATES)
        session.commit()
    assert (result.created, result.matched, result.skipped) == (0, 0, 0)
    with session_factory() as session:
        (row,) = _ae_rows(session, run_id, "S0")
        assert row.idempotency_key.endswith(":c1")


def test_retry_in_the_same_cycle_replays_without_a_second_write(
    session_factory: sessionmaker[Session],
) -> None:
    from voxint.speakers.auto_enroll import auto_enroll_key

    run_id = _enrolled_run(session_factory, _unit(0))
    with session_factory() as session:
        (row,) = _ae_rows(session, run_id, "S0")
        replay = record_decision(
            session,
            pipeline_run_id=run_id,
            diarization_label="S0",
            decision=Decision.AUTO_ENROLL,
            operator="system:auto_enroll",
            idempotency_key=auto_enroll_key(run_id, "S0", _cycle(session, run_id)),
            speaker_id=row.speaker_id,
        )
        assert replay.id == row.id
        again = auto_enroll_run(session, run_id, GATES)
        session.commit()
    assert (again.created, again.matched, again.skipped) == (0, 0, 0)
    with session_factory() as session:
        assert len(_ae_rows(session, run_id, "S0")) == 1
        assert session.scalar(select(func.count()).select_from(SpeakerEmbedding)) == 1


def test_restart_committed_during_prelock_work_stops_the_stale_pass(
    session_factory: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The labels and centroids were read from a diarization a restart then
    replaced: the pass writes nothing (no ruling, speaker, embedding or
    evidence) and says it went stale."""
    from voxint.speakers import auto_enroll as _ae
    from voxint.speakers.matching import eligible_label_vectors as _real_elv

    with session_factory() as session:
        run_id = _make_run(session)
        _add_turns(session, run_id, "S0", vector=_unit(0))
        _add_turns(session, run_id, "S1", vector=_unit(1), start_index=10, count=1)
        session.commit()

    def _elv_then_restart(session: Session, rid: uuid.UUID, gates: MatchingGates) -> dict:  # type: ignore[type-arg]
        out = _real_elv(session, rid, gates)
        _restart(session_factory, rid)
        return out

    monkeypatch.setattr(_ae, "eligible_label_vectors", _elv_then_restart)
    with session_factory() as session:
        result = auto_enroll_run(session, run_id, GATES)
        session.commit()

    assert result.stale
    assert (result.created, result.matched, result.skipped) == (0, 0, 0)
    with session_factory() as session:
        assert _cycle(session, run_id) == 2
        assert session.scalar(select(func.count()).select_from(AdjudicationDecision)) == 0
        assert session.scalar(select(func.count()).select_from(Speaker)) == 0
        assert _evidence_for(session, run_id) == {}


def test_restart_waits_for_auto_enroll_holding_the_run_lock(
    session_factory: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Lock order: auto-enroll holds the advisory lock and the run row; a
    restart queues on the run row (it never takes the advisory lock), so the
    two serialize instead of deadlocking, and the restart voids what the pass
    committed."""
    import threading

    from voxint.speakers import auto_enroll as _ae
    from voxint.speakers.matching import roster_centroids as _real_roster

    with session_factory() as session:
        run_id = _make_run(session)
        _add_turns(session, run_id, "S0", vector=_unit(0))
        session.commit()

    locked = threading.Event()
    release = threading.Event()

    def _roster_and_wait(session: Session, space: str, *args: object) -> dict:  # type: ignore[type-arg]
        locked.set()
        assert release.wait(30)
        return _real_roster(session, space, *args)  # type: ignore[arg-type]

    monkeypatch.setattr(_ae, "roster_centroids", _roster_and_wait)
    box: dict[str, object] = {}

    def _enroll() -> None:
        try:
            with session_factory() as session:
                box["enroll"] = auto_enroll_run(session, run_id, GATES)
                session.commit()
        except Exception as exc:
            box["enroll_error"] = exc

    def _restart_now() -> None:
        try:
            _restart(session_factory, run_id)
        except Exception as exc:
            box["restart_error"] = exc

    enroller = threading.Thread(target=_enroll, daemon=True)
    enroller.start()
    assert locked.wait(30)
    restarter = threading.Thread(target=_restart_now, daemon=True)
    restarter.start()
    restarter.join(1.0)
    assert restarter.is_alive(), "the restart should wait on the run row"
    release.set()
    enroller.join(30)
    restarter.join(30)
    assert not enroller.is_alive() and not restarter.is_alive()
    assert "enroll_error" not in box and "restart_error" not in box, box
    with session_factory() as session:
        assert _cycle(session, run_id) == 2
        (row,) = _ae_rows(session, run_id, "S0")
        assert row.idempotency_key.endswith(":c1")
        assert (
            session.scalar(
                select(func.count())
                .select_from(AdjudicationDecision)
                .where(AdjudicationDecision.voids_decision_id == row.id)
            )
            == 1
        )


def _backfill(session_factory: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch) -> int:
    from sqlalchemy import create_engine

    from voxint.cli import main

    monkeypatch.setattr(
        "voxint.cli._engine_or_report",
        lambda **_kwargs: (create_engine(session_factory.kw["bind"].url), 0),
    )
    return main(["speakers", "auto-enroll-backfill"])


def test_backfill_saves_restart_voided_labels_old_and_new_format(
    session_factory: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Two restarted runs, one whose voided row has the legacy key and one the
    cycled key: the backfill saves both labels in cycle 2. A second pass has
    nothing to do."""
    from voxint.speakers.auto_enroll import auto_enroll_key

    with session_factory() as session:
        legacy_run = _make_run(session)
        _add_turns(session, legacy_run, "S0", vector=_unit(0))
        session.commit()
    _legacy_auto_enroll(session_factory, legacy_run, "S0", _unit(0))
    cycled_run = _enrolled_run(session_factory, _unit(4))
    for run_id, vector in ((legacy_run, _unit(0)), (cycled_run, _unit(4))):
        _restart(session_factory, run_id)
        _rediarize(session_factory, run_id, {"S0": vector})
    caplog.clear()

    assert _backfill(session_factory, monkeypatch) == 0
    out = capsys.readouterr().out
    assert f"{legacy_run}: 1 created, 0 matched, 0 skipped" in out
    assert f"{cycled_run}: 1 created, 0 matched, 0 skipped" in out
    assert "0 failed" in out
    _no_errors(caplog)
    with session_factory() as session:
        for run_id in (legacy_run, cycled_run):
            newest = _ae_rows(session, run_id, "S0")[-1]
            assert newest.idempotency_key == auto_enroll_key(run_id, "S0", 2)

    assert _backfill(session_factory, monkeypatch) == 0
    assert "summary: 0 run(s)" in capsys.readouterr().out


def test_backfill_leaves_undone_labels_alone_old_and_new_format(
    session_factory: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    with session_factory() as session:
        legacy_run = _make_run(session)
        _add_turns(session, legacy_run, "S0", vector=_unit(0))
        session.commit()
    _revoke(session_factory, _legacy_auto_enroll(session_factory, legacy_run, "S0", _unit(0)))
    cycled_run = _enrolled_run(session_factory, _unit(4))
    with session_factory() as session:
        (row,) = _ae_rows(session, cycled_run, "S0")
    _revoke(session_factory, row.id)

    assert _backfill(session_factory, monkeypatch) == 0
    assert "summary: 0 run(s)" in capsys.readouterr().out
    with session_factory() as session:
        assert len(_ae_rows(session, legacy_run, "S0")) == 1
        assert len(_ae_rows(session, cycled_run, "S0")) == 1


def test_backfill_leaves_a_run_restarted_mid_pass_alone(
    session_factory: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The run was completed when the backfill listed it and restarted before
    its pass took the lock: the backfill says so and writes nothing."""
    from voxint.speakers import auto_enroll as _ae
    from voxint.speakers.matching import eligible_label_vectors as _real_elv

    with session_factory() as session:
        run_id = _make_run(session)
        _add_turns(session, run_id, "S0", vector=_unit(0))
        session.commit()

    def _elv_then_restart(session: Session, rid: uuid.UUID, gates: MatchingGates) -> dict:  # type: ignore[type-arg]
        out = _real_elv(session, rid, gates)
        _restart(session_factory, rid)
        return out

    monkeypatch.setattr(_ae, "eligible_label_vectors", _elv_then_restart)
    assert _backfill(session_factory, monkeypatch) == 0
    out = capsys.readouterr().out
    assert f"{run_id}: left alone" in out
    assert "1 left alone (restarted or processing)" in out
    with session_factory() as session:
        assert session.scalar(select(func.count()).select_from(AdjudicationDecision)) == 0


def test_auto_enroll_leaves_a_run_that_is_not_completed_alone(
    session_factory: sessionmaker[Session],
) -> None:
    """A run being processed again (its diarization in progress) is not
    auto-enrolled, even in the cycle the pass read."""
    from sqlalchemy import update

    with session_factory() as session:
        run_id = _make_run(session)
        _add_turns(session, run_id, "S0", vector=_unit(0))
        session.execute(
            update(PipelineRun)
            .where(PipelineRun.id == run_id)
            .values(status=RunStatus.RUNNING.value)
        )
        session.commit()
    with session_factory() as session:
        result = auto_enroll_run(session, run_id, GATES)
        session.commit()
    assert result.stale
    with session_factory() as session:
        assert session.scalar(select(func.count()).select_from(AdjudicationDecision)) == 0


# -- Readers with two auto-enroll rows for one (run, label) across cycles -------


def test_placeholder_reader_resolves_two_rows_across_cycles(
    session_factory: sessionmaker[Session],
) -> None:
    """Cycle 1 linked the label to a person a human named, then cycle 2
    created a "Voice N" for it. The evidence row now says "created", but only
    of the cycle-2 row: the named person is not an auto-created placeholder."""
    from voxint.adjudication.voice_names import auto_created_speaker_ids

    with session_factory() as session:
        run_id = _make_run(session)
        voice_one = _enroll_speaker(session, "Voice 1", _unit(9))
        _add_turns(session, run_id, "S0", vector=_unit(9))
        session.commit()
    with session_factory() as session:
        assert auto_enroll_run(session, run_id, GATES).matched == 1
        session.commit()
    # Voice 1 keeps an embedding from elsewhere (its hand enrollment), so the
    # restart does not archive it; cycle 2 hears a different voice.
    _restart(session_factory, run_id)
    _rediarize(session_factory, run_id, {"S0": _unit(2)})
    with session_factory() as session:
        result = auto_enroll_run(session, run_id, GATES)
        session.commit()
    assert result.created == 1
    with session_factory() as session:
        old, new = _ae_rows(session, run_id, "S0")
        assert old.speaker_id == voice_one
        assert new.speaker_id is not None
        assert auto_created_speaker_ids(session, [voice_one, new.speaker_id]) == {new.speaker_id}


def test_placeholder_survives_a_restart_relink_as_a_placeholder(
    session_factory: sessionmaker[Session],
) -> None:
    """A placeholder created in run R and matched in run T keeps T's embedding
    through R's restart, so R's next cycle links back to it (no new "Voice N").
    R's evidence now says "linked", yet the cycle-1 row still proves the
    speaker was auto-created, so it stays an unnamed placeholder."""
    from voxint.adjudication.voice_names import unnamed_placeholder_ids

    first = _enrolled_run(session_factory, _unit(0))
    with session_factory() as session:
        (created_row,) = _ae_rows(session, first, "S0")
        placeholder = created_row.speaker_id
        assert placeholder is not None
        second = _make_run(session)
        _add_turns(session, second, "S0", vector=_unit(0))
        session.commit()
    with session_factory() as session:
        assert auto_enroll_run(session, second, GATES).matched == 1
        session.commit()

    _restart(session_factory, first)
    _rediarize(session_factory, first, {"S0": _unit(0)})
    with session_factory() as session:
        speaker = session.get(Speaker, placeholder)
        assert speaker is not None and speaker.deleted_at is None
        result = auto_enroll_run(session, first, GATES)
        session.commit()
    assert (result.created, result.matched) == (0, 1)
    with session_factory() as session:
        old, new = _ae_rows(session, first, "S0")
        assert old.speaker_id == new.speaker_id == placeholder
        assert _evidence_for(session, first)["S0"].decision == AE_DECISION_LINKED
        assert unnamed_placeholder_ids(session, [placeholder]) == {placeholder}


def test_placeholder_stays_one_when_the_restarted_cycle_skips_its_label(
    session_factory: sessionmaker[Session],
) -> None:
    """Review M1: a placeholder kept alive by another run's embedding, whose
    label is too short to enroll in the restarted cycle. That pass rewrites
    the label's evidence to "skipped" and writes no new row; the cycle-1 row
    still proves auto-enrollment created the speaker."""
    from voxint.adjudication.voice_names import unnamed_placeholder_ids

    first = _enrolled_run(session_factory, _unit(0))
    with session_factory() as session:
        (created_row,) = _ae_rows(session, first, "S0")
        placeholder = created_row.speaker_id
        assert placeholder is not None
        second = _make_run(session)
        _add_turns(session, second, "S0", vector=_unit(0))
        session.commit()
    with session_factory() as session:
        assert auto_enroll_run(session, second, GATES).matched == 1
        session.commit()

    _restart(session_factory, first)
    with session_factory() as session:
        _add_turns(session, first, "S0", vector=_unit(0), count=1)
        session.commit()
    _rediarize(session_factory, first, {})
    with session_factory() as session:
        result = auto_enroll_run(session, first, GATES)
        session.commit()
    assert (result.created, result.matched, result.skipped) == (0, 0, 1)
    with session_factory() as session:
        assert len(_ae_rows(session, first, "S0")) == 1
        assert _evidence_for(session, first)["S0"].decision == AE_DECISION_SKIPPED
        assert unnamed_placeholder_ids(session, [placeholder]) == {placeholder}


def test_ruling_committed_before_the_lock_keeps_stale_eligibility_evidence_out(
    session_factory: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Review (Kimi Medium, worker L4): a label found too short to enroll, then
    ruled on by an operator while the pass waited for the lock. The pass must
    not write its stale "skipped" evidence over the label; the label still
    counts as skipped because it was open when the pass began."""
    from voxint.speakers import auto_enroll as _ae
    from voxint.speakers.matching import eligible_label_vectors as _real_elv

    with session_factory() as session:
        run_id = _make_run(session)
        _add_turns(session, run_id, "S0", vector=_unit(0), count=1)
        session.commit()

    def _elv_then_rule(session: Session, rid: uuid.UUID, gates: MatchingGates) -> dict:  # type: ignore[type-arg]
        out = _real_elv(session, rid, gates)
        with session_factory() as s2:
            speaker = Speaker(display_name="Priya")
            s2.add(speaker)
            s2.flush()
            record_decision(
                s2,
                pipeline_run_id=rid,
                diarization_label="S0",
                decision=Decision.ASSIGN,
                operator="ben",
                idempotency_key="ruled-while-waiting",
                speaker_id=speaker.id,
            )
            s2.commit()
        return out

    monkeypatch.setattr(_ae, "eligible_label_vectors", _elv_then_rule)
    with session_factory() as session:
        result = auto_enroll_run(session, run_id, GATES)
        session.commit()

    assert (result.created, result.matched, result.skipped) == (0, 0, 1)
    with session_factory() as session:
        assert _evidence_for(session, run_id) == {}


# -- Ambiguous matches stay unresolved (speaker-matching plan, slice 3) ---------


def _between(a: int, b: int, weight: float) -> list[float]:
    vec = [0.0] * EMBEDDING_DIM
    vec[a], vec[b] = 1.0, weight
    norm = (1.0 + weight * weight) ** 0.5
    return [x / norm for x in vec]


def _assert_left_for_review(
    session: Session, run_id: uuid.UUID, reason: str, candidates: set[uuid.UUID]
) -> None:
    evidence = session.execute(
        select(AutoEnrollEvidence).where(AutoEnrollEvidence.pipeline_run_id == run_id)
    ).scalar_one()
    assert (evidence.decision, evidence.reason) == (AE_DECISION_SKIPPED, reason)
    assert evidence.top_speaker_id in candidates
    (state,) = label_states(session, run_id)
    assert state.resolution is Resolution.UNRESOLVED
    assert session.scalar(select(func.count()).select_from(Speaker)) == len(candidates)


def test_a_voice_between_two_people_creates_no_new_voice(
    session_factory: sessionmaker[Session],
) -> None:
    """Below margin: the voice is as close to Bob as to Carol (cosine 0.71
    each), so it is probably one of them. A new "Voice N" would be a duplicate."""
    with session_factory() as session:
        bob = _enroll_speaker(session, "Bob", _unit(0))
        carol = _enroll_speaker(session, "Carol", _unit(1))
        run_id = _make_run(session)
        _add_turns(session, run_id, "SPEAKER_00", vector=_between(0, 1, 1.0))
        session.commit()
        result = auto_enroll_run(session, run_id, GATES)
        session.commit()
        assert (result.created, result.matched, result.skipped) == (0, 0, 1)
        _assert_left_for_review(session, run_id, AE_REASON_BELOW_MARGIN, {bob, carol})


def test_a_voice_whose_turns_split_between_two_people_creates_no_new_voice(
    session_factory: sessionmaker[Session],
) -> None:
    """Below vote agreement: the centroid leans to Bob, but most of the
    voice's turns sound like Carol."""
    with session_factory() as session:
        bob = _enroll_speaker(session, "Bob", _unit(0))
        carol = _enroll_speaker(session, "Carol", _unit(1))
        run_id = _make_run(session)
        _add_turns(session, run_id, "SPEAKER_00", count=2, vector=_unit(0))
        _add_turns(
            session, run_id, "SPEAKER_00", count=3, vector=_between(1, 0, 0.85), start_index=2
        )
        session.commit()
        result = auto_enroll_run(session, run_id, GATES)
        session.commit()
        assert result.created == 0 and result.matched == 0
        _assert_left_for_review(session, run_id, AE_REASON_BELOW_VOTE_AGREEMENT, {bob, carol})


def test_a_voice_unlike_anyone_still_creates_a_new_voice(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as session:
        _enroll_speaker(session, "Bob", _unit(0))
        _enroll_speaker(session, "Carol", _unit(1))
        run_id = _make_run(session)
        _add_turns(session, run_id, "SPEAKER_00", vector=_unit(2))
        session.commit()
        result = auto_enroll_run(session, run_id, GATES)
        session.commit()
        assert result.created == 1
        evidence = session.execute(
            select(AutoEnrollEvidence).where(AutoEnrollEvidence.pipeline_run_id == run_id)
        ).scalar_one()
        assert (evidence.decision, evidence.reason) == (AE_DECISION_CREATED, AE_REASON_BELOW_COSINE)
