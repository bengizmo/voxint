"""#769: a partial LLM clean-up is recorded on its attempt and shown in the console."""

import uuid
from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from tests.integration.conftest import seed_onboarded
from voxint.api.app import create_app
from voxint.config import Settings
from voxint.db.models import (
    MediaItem,
    PipelineRun,
    RunStatus,
    Stage,
    StageRun,
    StageStatus,
)
from voxint.domain_packs.base import load_default
from voxint.pipeline.engine import StageFailedError, StageFn, _finish_claim, execute_run, submit
from voxint.pipeline.enhancement_outcome import (
    METRICS_KEY,
    EnhancementOutcome,
    enhancement_summary,
)
from voxint.pipeline.model_identity import METRICS_KEY as IDENTITY_KEY

CREDS = ("reviewer", "s3cret")
BASE = datetime(2026, 12, 1, 12, 0, 0, tzinfo=UTC)


def _outcome(
    *, ok: int, failed: int = 0, total: int = 10, stopped: str | None = None
) -> EnhancementOutcome:
    unprocessed = ((ok, total - 1),) if ok < total else ()
    return EnhancementOutcome(
        batches_total=total, batches_succeeded=ok, batches_failed=failed,
        segments_total=total, segments_succeeded=ok, segments_failed=failed,
        stopped=stopped,  # type: ignore[arg-type]
        unprocessed=unprocessed,
    )


def _attempt(
    *,
    attempt: int,
    status: StageStatus,
    outcome: EnhancementOutcome | None,
    cycle: int = 1,
    stage: Stage = Stage.ENHANCE_MATCH,
) -> StageRun:
    return StageRun(
        stage=stage.value,
        status=status.value,
        attempt=attempt,
        processing_cycle=cycle,
        started_at=BASE + timedelta(minutes=10 * cycle + attempt),
        finished_at=(
            None if status is StageStatus.RUNNING
            else BASE + timedelta(minutes=10 * cycle + attempt, seconds=30)
        ),
        metrics=None if outcome is None else {METRICS_KEY: outcome.as_metrics()},
    )


def _seed(session_factory: sessionmaker[Session], attempts: list[StageRun]) -> uuid.UUID:
    return _seed_media(session_factory, attempts)[1]


def _seed_media(
    session_factory: sessionmaker[Session], attempts: list[StageRun]
) -> tuple[uuid.UUID, uuid.UUID]:
    with session_factory() as session:
        media = MediaItem(source_path=f"incoming/{uuid.uuid4().hex}/source")
        session.add(media)
        session.flush()
        run = PipelineRun(
            media_item_id=media.id, status=RunStatus.COMPLETED.value,
            created_at=BASE, updated_at=BASE,
            # The run sits in its newest attempt's cycle, as after a restart.
            processing_cycle=max((a.processing_cycle or 1 for a in attempts), default=1),
        )
        session.add(run)
        session.flush()
        for attempt in attempts:
            attempt.pipeline_run_id = run.id
            session.add(attempt)
        session.commit()
        return media.id, run.id


# ------------------------------------------------------------------ engine


def _stage_fns(enhance: StageFn) -> dict[Stage, StageFn]:
    def noop(session: Session, run_id: uuid.UUID) -> None:
        return None

    return {stage: (enhance if stage is Stage.ENHANCE_MATCH else noop) for stage in Stage}


def _submit(session_factory: sessionmaker[Session]) -> uuid.UUID:
    with session_factory() as session:
        media = MediaItem(source_path=f"incoming/{uuid.uuid4()}.wav")
        session.add(media)
        session.flush()
        run_id = submit(session, media.id, domain_pack=load_default().to_mapping()).id
        session.commit()
    return run_id


def test_stage_metrics_land_on_the_completed_attempt(
    session_factory: sessionmaker[Session],
) -> None:
    record = _outcome(ok=4, failed=3, stopped="circuit").as_metrics()
    run_id = _submit(session_factory)
    final = execute_run(
        session_factory, run_id, _stage_fns(lambda _s, _r: {METRICS_KEY: record})
    )
    assert final.status is RunStatus.COMPLETED
    with session_factory() as session:
        claim = session.execute(
            select(StageRun).where(
                StageRun.pipeline_run_id == run_id, StageRun.stage == Stage.ENHANCE_MATCH.value
            )
        ).scalar_one()
        assert claim.metrics == {METRICS_KEY: record}
        summary = enhancement_summary(session, run_id)
    assert summary is not None and summary.stopped == "circuit" and not summary.complete


def test_a_stage_may_not_claim_the_identity_key(
    session_factory: sessionmaker[Session],
) -> None:
    run_id = _submit(session_factory)
    with pytest.raises(StageFailedError):
        execute_run(session_factory, run_id, _stage_fns(lambda _s, _r: {IDENTITY_KEY: {}}))
    with session_factory() as session:
        claim = session.execute(
            select(StageRun).where(
                StageRun.pipeline_run_id == run_id, StageRun.stage == Stage.ENHANCE_MATCH.value
            )
        ).scalar_one()
        assert claim.status == StageStatus.FAILED.value
        assert claim.error is not None and "reserved key" in claim.error


def test_finish_merges_stage_metrics_beside_model_identity(
    session_factory: sessionmaker[Session],
) -> None:
    run_id = _seed(session_factory, [_attempt(attempt=1, status=StageStatus.RUNNING, outcome=None)])
    record = _outcome(ok=10).as_metrics()
    identity = {"v": 1, "observed_before_attempt": True}
    with session_factory() as session:
        claim_id = session.execute(
            select(StageRun.id).where(StageRun.pipeline_run_id == run_id)
        ).scalar_one()
        _finish_claim(
            session, claim_id, StageStatus.COMPLETED,
            model_identity=identity, stage_metrics={METRICS_KEY: record},
        )
        session.commit()
        claim = session.get(StageRun, claim_id)
        assert claim is not None
        assert claim.metrics == {METRICS_KEY: record, IDENTITY_KEY: identity}
        summary = enhancement_summary(session, run_id)
    assert summary is not None and summary.complete


# ------------------------------------------------------------ attempt choice


@pytest.mark.parametrize(
    "attempts, expect_partial",
    [
        # One completed partial pass.
        ([_attempt(attempt=1, status=StageStatus.COMPLETED, outcome=_outcome(ok=3))], True),
        # A later complete retry clears it.
        (
            [
                _attempt(attempt=1, status=StageStatus.COMPLETED, outcome=_outcome(ok=3)),
                _attempt(attempt=1, status=StageStatus.COMPLETED, outcome=_outcome(ok=10), cycle=2),
            ],
            False,
        ),
        # A newer running or failed attempt hides the stale record.
        (
            [
                _attempt(attempt=1, status=StageStatus.COMPLETED, outcome=_outcome(ok=3)),
                _attempt(attempt=1, status=StageStatus.RUNNING, outcome=None, cycle=2),
            ],
            False,
        ),
        (
            [
                _attempt(attempt=1, status=StageStatus.COMPLETED, outcome=_outcome(ok=3)),
                _attempt(attempt=2, status=StageStatus.FAILED, outcome=None),
            ],
            False,
        ),
        # The language model was off: no record, no notice.
        ([_attempt(attempt=1, status=StageStatus.COMPLETED, outcome=None)], False),
    ],
)
def test_only_the_newest_completed_attempt_counts(
    session_factory: sessionmaker[Session], attempts: list[StageRun], expect_partial: bool
) -> None:
    run_id = _seed(session_factory, attempts)
    with session_factory() as session:
        summary = enhancement_summary(session, run_id)
    assert (summary is not None and not summary.complete) is expect_partial


# --------------------------------------------------------------------- pages


@pytest.fixture()
def client(session_factory: sessionmaker[Session]) -> TestClient:
    settings = Settings(voxint_user=CREDS[0], voxint_password=CREDS[1])
    test_client = TestClient(create_app(settings=settings, session_factory=session_factory))
    test_client.auth = CREDS
    seed_onboarded(session_factory)
    return test_client


def _text(html: str) -> str:
    return " ".join(html.split())


@pytest.mark.parametrize(
    "outcome, says",
    [
        (_outcome(ok=4, failed=3, stopped="circuit"),
         "The language model stopped answering partway through. It processed 4 of 10"),
        (_outcome(ok=6, stopped="budget"), "Clean-up ran out of time"),
        (_outcome(ok=9, failed=1),
         "The language model could not process 1 of 10 transcript segments. That segment shows"),
    ],
)
def test_run_page_says_why_and_how_to_retry(
    client: TestClient, session_factory: sessionmaker[Session],
    outcome: EnhancementOutcome, says: str,
) -> None:
    run_id = _seed(
        session_factory, [_attempt(attempt=1, status=StageStatus.COMPLETED, outcome=outcome)]
    )
    body = _text(client.get(f"/runs/{run_id}").text)
    assert "Text clean-up is incomplete." in body
    assert says in body
    manage = '<a href="#restart-form">Manage</a>'
    # #893: the notice names the Restart choice by its own plain label.
    assert (
        f"restart, choosing <strong>From the clean-up and speaker matching</strong> "
        f"under {manage}"
    ) in body
    assert "<strong>Enhance + match</strong>" not in body
    assert "LLM clean-up partial" in body
    # The Restart control starts on the stage the notice names.
    assert '<option value="enhance_match" selected' in body


def test_notice_does_not_promise_review_work_is_kept(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    # #830: the restart rewrites every line's clean-up text, so reviewed lines
    # can change; the notice says so and that the restart asks first.
    run_id = _seed(
        session_factory,
        [_attempt(attempt=1, status=StageStatus.COMPLETED, outcome=_outcome(ok=9, failed=1))],
    )
    body = _text(client.get(f"/runs/{run_id}").text)
    assert "your review work" not in body
    assert (
        "That keeps the transcription, your text corrections and your speaker decisions,"
        " and redoes the clean-up and the speaker suggestions. Every line can get new"
        " clean-up text, so lines you have verified, split, marked or highlighted may"
        " need another look. If any have, the restart asks you to confirm first."
    ) in body


def test_run_page_is_quiet_after_a_full_pass(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    run_id = _seed(
        session_factory,
        [_attempt(attempt=1, status=StageStatus.COMPLETED, outcome=_outcome(ok=10))],
    )
    body = client.get(f"/runs/{run_id}").text
    assert "enhancement-partial" not in body
    assert "LLM clean-up partial" not in body
    assert '<option value="enhance_match" selected' not in body


def test_editor_points_to_the_run_page(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    media_id, run_id = _seed_media(
        session_factory,
        [_attempt(attempt=1, status=StageStatus.COMPLETED,
                  outcome=_outcome(ok=4, failed=3, stopped="circuit"))],
    )
    body = _text(client.get(f"/media/{media_id}/editor", follow_redirects=False).text)
    assert "Text clean-up is incomplete:</strong> 6 of 10 transcript segments show" in body
    assert f'<a href="/runs/{run_id}#restart-form">See why and how to try again</a>' in body


def test_editor_is_quiet_without_a_record(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    media_id, _ = _seed_media(
        session_factory, [_attempt(attempt=1, status=StageStatus.COMPLETED, outcome=None)]
    )
    body = client.get(f"/media/{media_id}/editor", follow_redirects=False).text
    assert "enhancement-partial" not in body


def test_a_restart_hides_the_previous_cycles_record(
    session_factory: sessionmaker[Session],
) -> None:
    # Cycle 1 ended partial; the run was restarted (cycle 2) and has not
    # reached enhance_match yet, or failed before it (review High).
    run_id = _seed(
        session_factory,
        [_attempt(attempt=1, status=StageStatus.COMPLETED, outcome=_outcome(ok=3))],
    )
    with session_factory() as session:
        assert enhancement_summary(session, run_id) is not None
        run = session.get(PipelineRun, run_id)
        assert run is not None
        run.processing_cycle = 2
        session.commit()
        assert enhancement_summary(session, run_id) is None


def test_archived_run_says_how_to_retry_without_a_restart_control(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    run_id = _seed(
        session_factory,
        [_attempt(attempt=1, status=StageStatus.COMPLETED, outcome=_outcome(ok=3, failed=7,
                                                                             stopped="circuit"))],
    )
    with session_factory() as session:
        run = session.get(PipelineRun, run_id)
        assert run is not None
        run.archived_at = BASE
        session.commit()
    body = _text(client.get(f"/runs/{run_id}").text)
    assert "speaker matching</strong> once this run is un-archived." in body
    assert 'href="#restart-form"' not in body


@pytest.mark.parametrize(
    ("restart_stage", "visible"),
    [(Stage.FINALIZE, True), (Stage.ENHANCE_MATCH, False), (Stage.TRANSCRIBE, False)],
)
def test_a_restart_keeps_the_record_only_when_it_kept_the_text(
    session_factory: sessionmaker[Session], restart_stage: Stage, visible: bool
) -> None:
    # Cycle 1 ended partial. Cycle 2 restarted at restart_stage and its first
    # attempt failed there. Only a Finalize restart keeps cycle 1's cleaned text.
    run_id = _seed(
        session_factory,
        [
            _attempt(attempt=1, status=StageStatus.COMPLETED, outcome=_outcome(ok=3)),
            _attempt(attempt=1, status=StageStatus.FAILED, outcome=None, cycle=2,
                     stage=restart_stage),
        ],
    )
    with session_factory() as session:
        assert (enhancement_summary(session, run_id) is not None) is visible


@pytest.mark.parametrize(("restart_stage", "visible"), [(Stage.FINALIZE, True),
                                                         (Stage.TRANSCRIBE, False)])
def test_a_queued_restart_reads_its_restart_point(
    session_factory: sessionmaker[Session], restart_stage: Stage, visible: bool
) -> None:
    run_id = _seed(
        session_factory,
        [_attempt(attempt=1, status=StageStatus.COMPLETED, outcome=_outcome(ok=3))],
    )
    with session_factory() as session:
        run = session.get(PipelineRun, run_id)
        assert run is not None
        run.processing_cycle = 2
        run.current_stage = restart_stage.value
        session.commit()
        assert (enhancement_summary(session, run_id) is not None) is visible
