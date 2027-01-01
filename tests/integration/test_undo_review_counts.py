"""An undone voice decision counts as open again on every surface (issue #880).

Undo appends a REVOKE that voids the original ruling. The Python resolver
(``label_states``, which drives the editor, Home's queue and its backlog
count) drops both rows. The SQL mirrors that Media, Runs and their "Needs
review" filters use must agree, or one mis-click plus Undo silently files a
recording as reviewed. Each scenario runs a real decision and its real undo
path, then compares every SQL surface to the Python resolver, before and after
the undo.
"""

import uuid
from collections.abc import Callable
from dataclasses import dataclass

import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from voxint.adjudication.ledger import record_decision
from voxint.adjudication.resolver import (
    Resolution,
    adjudication_queue,
    label_states,
    labels_needing_ruling,
    review_needed_label_count,
    review_needed_label_exists,
    speaker_attributed_exists,
    split_run_review_counts,
    unresolved_label_count,
    unresolved_label_exists,
)
from voxint.adjudication.undo import undo_decision, undo_enrollment, undo_merge
from voxint.api.media_query import media_library
from voxint.api.runs_query import ReviewFilter, list_runs
from voxint.db.models import (
    EMBEDDING_DIM,
    AdjudicationDecision,
    Decision,
    DiarizationTurn,
    MatchCandidate,
    MediaItem,
    PipelineRun,
    RunStatus,
    Speaker,
    SpeakerAssignment,
    SpeakerEmbedding,
)
from voxint.speakers.matching import MatchingGates

SPACE = "titanet-large-v2"
GATES = MatchingGates()
LABELS = ("S0", "S1")


@dataclass
class Scenario:
    run_id: uuid.UUID
    media_id: uuid.UUID
    speaker_id: uuid.UUID | None = None
    decision_ids: tuple[uuid.UUID, ...] = ()
    merge_nonce: str | None = None


def _run(session: Session) -> Scenario:
    media = MediaItem(source_path=f"incoming/{uuid.uuid4()}.wav")
    session.add(media)
    session.flush()
    run = PipelineRun(media_item_id=media.id, status=RunStatus.COMPLETED.value)
    session.add(run)
    session.flush()
    for index, label in enumerate(LABELS * 2):
        vector = [0.0] * EMBEDDING_DIM
        vector[index] = 1.0
        session.add(
            DiarizationTurn(
                pipeline_run_id=run.id,
                turn_index=index,
                start_seconds=float(index * 10),
                end_seconds=float(index * 10 + 8),
                label=label,
                embedding=vector,
                embedding_space=SPACE,
            )
        )
    session.flush()
    return Scenario(run_id=run.id, media_id=media.id)


def _speaker(session: Session, name: str) -> uuid.UUID:
    speaker = Speaker(display_name=name)
    session.add(speaker)
    session.flush()
    return speaker.id


# Commit between two rulings on one label: rows written in one transaction
# share ``created_at = now()``, so newest-wins would fall to the random uuid
# ``id`` and an undo could refuse with UndoDriftError (review L4).
def _decide(
    session: Session,
    run_id: uuid.UUID,
    label: str,
    decision: Decision,
    key: str,
    speaker_id: uuid.UUID | None = None,
) -> AdjudicationDecision:
    return record_decision(
        session,
        pipeline_run_id=run_id,
        diarization_label=label,
        decision=decision,
        speaker_id=speaker_id,
        operator="ben",
        idempotency_key=key,
    )


def _enrollment_embedding(
    session: Session, speaker_id: uuid.UUID, decision: AdjudicationDecision
) -> None:
    session.add(
        SpeakerEmbedding(
            speaker_id=speaker_id,
            embedding_space=SPACE,
            embedding=[0.0] * EMBEDDING_DIM,
            source_pipeline_run_id=decision.pipeline_run_id,
            source_diarization_label=decision.diarization_label,
            source_adjudication_decision_id=decision.id,
        )
    )


def _plain(kind: Decision) -> Callable[[Session], Scenario]:
    def build(session: Session) -> Scenario:
        scenario = _run(session)
        speaker = _speaker(session, f"{kind.value} target") if kind is Decision.ASSIGN else None
        row = _decide(session, scenario.run_id, "S0", kind, f"plain-{uuid.uuid4()}", speaker)
        scenario.speaker_id = speaker
        scenario.decision_ids = (row.id,)
        return scenario

    return build


def _enrollment(session: Session) -> Scenario:
    scenario = _run(session)
    speaker = _speaker(session, "Enrolled voice")
    row = _decide(
        session, scenario.run_id, "S0", Decision.ASSIGN, f"enroll-{uuid.uuid4()}", speaker
    )
    _enrollment_embedding(session, speaker, row)
    scenario.speaker_id = speaker
    scenario.decision_ids = (row.id,)
    return scenario


def _auto_enroll_confirm(session: Session) -> Scenario:
    """A confirmable auto-enrolled voice, then the operator's Confirm (an ASSIGN)."""
    scenario = _run(session)
    candidate = _speaker(session, "Policy candidate")
    placeholder = _speaker(session, "Voice 1")
    session.add(
        MatchCandidate(
            pipeline_run_id=scenario.run_id,
            diarization_label="S0",
            decision="accepted",
            reason="accepted",
            embedding_space=SPACE,
            top_speaker_id=candidate,
            similarity=0.65,
            margin=0.10,
            vote_agreement=0.75,
            grounded=False,
            eligible_turns=3,
            eligible_seconds=15.0,
            roster_size=2,
        )
    )
    _decide(
        session,
        scenario.run_id,
        "S0",
        Decision.AUTO_ENROLL,
        f"auto-{uuid.uuid4()}",
        placeholder,
    )
    session.commit()
    confirm = _decide(
        session, scenario.run_id, "S0", Decision.ASSIGN, f"confirm-{uuid.uuid4()}", candidate
    )
    scenario.speaker_id = candidate
    scenario.decision_ids = (confirm.id,)
    return scenario


def _merge(session: Session) -> Scenario:
    scenario = _run(session)
    speaker = _speaker(session, "Merged voice")
    nonce = f"nonce-{uuid.uuid4().hex[:12]}"
    children = [
        _decide(
            session,
            scenario.run_id,
            label,
            Decision.ASSIGN,
            f"merge:{nonce}:digest:{label}",
            speaker,
        )
        for label in LABELS
    ]
    _enrollment_embedding(session, speaker, children[0])
    scenario.speaker_id = speaker
    scenario.decision_ids = tuple(child.id for child in children)
    scenario.merge_nonce = nonce
    return scenario


def _undo(session: Session, kind: str, scenario: Scenario) -> None:
    run_id = scenario.run_id
    if kind == "merge":
        assert scenario.merge_nonce is not None
        undo_merge(
            session,
            run_id=run_id,
            merge_nonce=scenario.merge_nonce,
            operator="ben",
            idempotency_key="undo-merge",
            grace_seconds=600.0,
        )
        return
    decision_id = scenario.decision_ids[0]
    if kind == "enrollment":
        undo_enrollment(
            session,
            run_id=run_id,
            decision_id=decision_id,
            operator="ben",
            idempotency_key=f"undo-{decision_id}",
            grace_seconds=600.0,
        )
        return
    undo_decision(
        session,
        run_id=run_id,
        decision_id=decision_id,
        operator="ben",
        idempotency_key=f"undo-{decision_id}",
        grace_seconds=600.0,
    )


SCENARIOS: dict[str, Callable[[Session], Scenario]] = {
    "assign": _plain(Decision.ASSIGN),
    "exclude": _plain(Decision.EXCLUDE),
    "unknown": _plain(Decision.UNKNOWN),
    "enrollment": _enrollment,
    "auto_enroll_confirm": _auto_enroll_confirm,
    "merge": _merge,
}

# What the Python resolver must report after the undo: every voice open again.
EXPECTED_OPEN_AFTER_UNDO = {
    "assign": 2,
    "exclude": 2,
    "unknown": 2,
    "enrollment": 2,
    # S1 is unresolved; S0 is back to a confirmable auto-enroll.
    "auto_enroll_confirm": 2,
    "merge": 2,
}


def _assert_surfaces_agree(session: Session, scenario: Scenario, stage: str) -> int:
    states = label_states(session, scenario.run_id, gates=GATES)
    python_open = len(labels_needing_ruling(session, scenario.run_id, states))
    python_unresolved = sum(1 for state in states if state.resolution is Resolution.UNRESOLVED)
    run_id = scenario.run_id

    split = split_run_review_counts(session, GATES, select(PipelineRun.id))
    for ref in (run_id, PipelineRun.id):
        # A literal run id and the correlated column both take split runs
        # from Python and every other run from SQL (#935).
        where = [PipelineRun.id == run_id] if ref is PipelineRun.id else []
        count = select(review_needed_label_count(ref, GATES, split)).where(*where)
        exists = select(review_needed_label_exists(ref, GATES, split)).where(*where)
        assert session.scalar(count) == python_open, stage
        assert session.scalar(exists) is (python_open > 0), stage
    assert session.scalar(select(unresolved_label_count(run_id))) == python_unresolved, stage
    assert session.scalar(select(unresolved_label_exists(run_id))) is (
        python_unresolved > 0
    ), stage

    # Speaker search: attributed in SQL exactly when the resolver names them.
    if scenario.speaker_id is not None:
        attributed = session.scalar(
            select(speaker_attributed_exists(run_id, [scenario.speaker_id]))
        )
        assert attributed is any(s.speaker_id == scenario.speaker_id for s in states), stage

    # Media: the row's count and the "Needs review" / "Reviewed" filters.
    media_rows = {
        row.id: row
        for row in media_library(session, limit=100, gates=GATES).items
    }
    assert media_rows[scenario.media_id].unresolved_count == python_open, stage
    needs_review = {
        row.id
        for row in media_library(session, limit=100, gates=GATES, status="needs_review").items
    }
    reviewed = {
        row.id
        for row in media_library(session, limit=100, gates=GATES, status="reviewed").items
    }
    assert (scenario.media_id in needs_review) is (python_open > 0), stage
    assert (scenario.media_id in reviewed) is (python_open == 0), stage

    # Runs: the row's count and the review filters.
    def runs(review: ReviewFilter | None) -> dict[uuid.UUID, int]:
        page = list_runs(
            session, status=None, review=review, cursor=None, page_size=100, gates=GATES
        )
        return {item.run_id: item.unresolved_count for item in page.items}

    assert runs(None)[run_id] == python_open, stage
    assert (run_id in runs(ReviewFilter.NEEDED)) is (python_open > 0), stage
    assert (run_id in runs(ReviewFilter.RESOLVED)) is (python_open == 0), stage

    # Home's queue is Python-backed; it is the reference the others must match.
    queued = {
        entry.run_id: entry.unresolved_labels
        for entry in adjudication_queue(session, gates=GATES)
    }
    assert queued.get(run_id, 0) == python_open, stage
    return python_open


@pytest.mark.parametrize("kind", sorted(SCENARIOS))
def test_undo_reopens_the_voice_on_every_surface(
    session_factory: sessionmaker[Session], kind: str
) -> None:
    with session_factory() as session:
        scenario = SCENARIOS[kind](session)
        session.commit()
        before = _assert_surfaces_agree(session, scenario, f"{kind}: after the decision")

        _undo(session, kind, scenario)
        session.commit()
        after = _assert_surfaces_agree(session, scenario, f"{kind}: after the undo")

        assert after == EXPECTED_OPEN_AFTER_UNDO[kind]
        assert after > before


def test_a_revoked_auto_enroll_is_unresolved_in_sql_too(
    session_factory: sessionmaker[Session],
) -> None:
    """A REVOKE that voids the auto-enroll itself (a re-run voiding the ledger)
    leaves the voice with no decision at all: unresolved in both resolvers."""
    with session_factory() as session:
        scenario = _auto_enroll_confirm(session)
        session.commit()
        undo_decision(
            session,
            run_id=scenario.run_id,
            decision_id=scenario.decision_ids[0],
            operator="ben",
            idempotency_key="undo-confirm",
            grace_seconds=600.0,
        )
        auto = session.execute(
            select(AdjudicationDecision).where(
                AdjudicationDecision.pipeline_run_id == scenario.run_id,
                AdjudicationDecision.decision == Decision.AUTO_ENROLL.value,
            )
        ).scalar_one()
        record_decision(
            session,
            pipeline_run_id=scenario.run_id,
            diarization_label="S0",
            decision=Decision.REVOKE,
            operator="ben",
            idempotency_key="void-auto-enroll",
            voids_decision_id=auto.id,
        )
        session.commit()
        states = {s.label: s for s in label_states(session, scenario.run_id, gates=GATES)}
        assert states["S0"].resolution is Resolution.UNRESOLVED
        assert _assert_surfaces_agree(session, scenario, "auto-enroll voided") == 2


def _runs_attributed_to(session: Session, speaker_id: uuid.UUID) -> set[uuid.UUID]:
    """Speaker search over every run at once: the correlated form Runs uses,
    where a cross-run correlation slip would leak one run's ledger into another."""
    return set(
        session.scalars(
            select(PipelineRun.id).where(speaker_attributed_exists(PipelineRun.id, [speaker_id]))
        )
    )


def test_an_undo_in_one_run_leaves_a_run_sharing_its_speaker_alone(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as session:
        undone, kept = _run(session), _run(session)
        alice = _speaker(session, "Alice")
        undone.speaker_id = kept.speaker_id = alice
        ruling = _decide(session, undone.run_id, "S0", Decision.ASSIGN, "a-undone", alice)
        _decide(session, kept.run_id, "S0", Decision.ASSIGN, "a-kept", alice)
        session.commit()
        assert _runs_attributed_to(session, alice) == {undone.run_id, kept.run_id}

        undo_decision(
            session,
            run_id=undone.run_id,
            decision_id=ruling.id,
            operator="ben",
            idempotency_key="undo-a-undone",
            grace_seconds=600.0,
        )
        session.commit()

        assert _assert_surfaces_agree(session, undone, "the undone run") == 2
        assert _assert_surfaces_agree(session, kept, "the run that kept its ruling") == 1
        assert _runs_attributed_to(session, alice) == {kept.run_id}


def test_undoing_the_newer_ruling_falls_back_to_the_earlier_one(
    session_factory: sessionmaker[Session],
) -> None:
    """Bob, then Alice, then undo Alice: the label is Bob's again everywhere."""
    with session_factory() as session:
        scenario = _run(session)
        bob, alice = _speaker(session, "Bob"), _speaker(session, "Alice")
        _decide(session, scenario.run_id, "S0", Decision.ASSIGN, "bob", bob)
        session.commit()
        newer = _decide(session, scenario.run_id, "S0", Decision.ASSIGN, "alice", alice)
        session.commit()
        assert _runs_attributed_to(session, alice) == {scenario.run_id}
        assert _runs_attributed_to(session, bob) == set()

        undo_decision(
            session,
            run_id=scenario.run_id,
            decision_id=newer.id,
            operator="ben",
            idempotency_key="undo-alice",
            grace_seconds=600.0,
        )
        session.commit()

        states = {s.label: s for s in label_states(session, scenario.run_id, gates=GATES)}
        assert states["S0"].resolution is Resolution.HUMAN_ASSIGN
        assert states["S0"].speaker_id == bob
        for speaker in (bob, alice):
            scenario.speaker_id = speaker
            assert _assert_surfaces_agree(session, scenario, f"after the undo ({speaker})") == 1
        assert _runs_attributed_to(session, bob) == {scenario.run_id}
        assert _runs_attributed_to(session, alice) == set()


def test_a_grounded_match_counts_again_after_its_overriding_ruling_is_undone(
    session_factory: sessionmaker[Session],
) -> None:
    """A ruling hides machine evidence; undoing it brings the grounded match back."""
    with session_factory() as session:
        scenario = _run(session)
        carol = _speaker(session, "Carol")
        scenario.speaker_id = carol
        session.add(
            SpeakerAssignment(
                pipeline_run_id=scenario.run_id,
                diarization_label="S0",
                speaker_id=carol,
                method="cosine",
                confidence=0.9,
                grounded=True,
            )
        )
        session.commit()
        assert _assert_surfaces_agree(session, scenario, "grounded only") == 1
        assert _runs_attributed_to(session, carol) == {scenario.run_id}

        ruling = _decide(session, scenario.run_id, "S0", Decision.EXCLUDE, "not-a-person")
        session.commit()
        assert _assert_surfaces_agree(session, scenario, "excluded") == 1
        assert _runs_attributed_to(session, carol) == set()

        undo_decision(
            session,
            run_id=scenario.run_id,
            decision_id=ruling.id,
            operator="ben",
            idempotency_key="undo-not-a-person",
            grace_seconds=600.0,
        )
        session.commit()

        states = {s.label: s for s in label_states(session, scenario.run_id, gates=GATES)}
        assert states["S0"].resolution is Resolution.GROUNDED_COSINE
        assert _assert_surfaces_agree(session, scenario, "after the undo") == 1
        assert _runs_attributed_to(session, carol) == {scenario.run_id}
