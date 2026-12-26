"""#830: the public run API says whether the LLM clean-up covered everything."""

import uuid
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import event
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from tests.integration.conftest import seed_onboarded
from tests.integration.test_enhancement_outcome import _attempt, _outcome, _seed
from voxint.api.app import create_app
from voxint.config import Settings
from voxint.db.models import PipelineRun, Stage, StageStatus, TranscriptSegment
from voxint.pipeline.enhancement_outcome import EnhancementOutcome, enhancement_summary

API_KEY = "synthetic-api-key"
HEADERS = {"Authorization": f"Bearer {API_KEY}"}


@pytest.fixture()
def client(session_factory: sessionmaker[Session]) -> TestClient:
    settings = Settings(
        _env_file=None, voxint_user="reviewer", voxint_password="s3cret",
        voxint_api_key=API_KEY,
    )
    seed_onboarded(session_factory)
    return TestClient(create_app(settings=settings, session_factory=session_factory))


def _segments(
    session_factory: sessionmaker[Session], run_id: uuid.UUID, count: int,
    offset: float = 0.0,
) -> None:
    with session_factory() as session:
        for index in range(count):
            session.add(TranscriptSegment(
                pipeline_run_id=run_id, segment_index=index,
                start_seconds=offset + 2.0 * index, end_seconds=offset + 2.0 * index + 1.5,
                raw_text=f"segment {index}",
            ))
        session.commit()


def _get(client: TestClient, run_id: uuid.UUID) -> Any:
    response = client.get(f"/api/v1/runs/{run_id}", headers=HEADERS)
    assert response.status_code == 200, response.text
    return response.json()["enhancement"]


def _listed(client: TestClient) -> dict[str, Any]:
    response = client.get("/api/v1/runs", headers=HEADERS)
    assert response.status_code == 200, response.text
    return {item["id"]: item["enhancement"] for item in response.json()["items"]}


@pytest.mark.parametrize(
    "attempts",
    [
        # Never reached Enhance + match.
        [],
        # The language model was off: the attempt completed but recorded nothing.
        [_attempt(attempt=1, status=StageStatus.COMPLETED, outcome=None)],
    ],
)
def test_no_recorded_outcome_is_null(
    client: TestClient, session_factory: sessionmaker[Session], attempts: list[Any]
) -> None:
    run_id = _seed(session_factory, attempts)
    assert _get(client, run_id) is None
    assert _listed(client)[str(run_id)] is None


def test_a_full_pass_is_complete(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    run_id = _seed(
        session_factory,
        [_attempt(attempt=1, status=StageStatus.COMPLETED, outcome=_outcome(ok=10))],
    )
    expected = {
        "complete": True,
        "stopped": None,
        "segments": {"total": 10, "succeeded": 10, "failed": 0, "skipped": 0},
        "unprocessed": [],
    }
    assert _get(client, run_id) == expected
    assert _listed(client)[str(run_id)] == expected


def test_a_partial_pass_names_what_was_left_and_when(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    run_id = _seed(
        session_factory,
        [_attempt(attempt=1, status=StageStatus.COMPLETED,
                  outcome=_outcome(ok=4, failed=3, stopped="circuit"))],
    )
    _segments(session_factory, run_id, 10)
    expected = {
        "complete": False,
        "stopped": "circuit",
        "segments": {"total": 10, "succeeded": 4, "failed": 3, "skipped": 3},
        # _outcome leaves segments 4..9 unprocessed.
        "unprocessed": [
            {"start_seconds": 8.0, "end_seconds": 19.5, "segments": 6},
        ],
    }
    assert _get(client, run_id) == expected
    assert _listed(client)[str(run_id)] == expected


@pytest.mark.parametrize("retry", [StageStatus.RUNNING, StageStatus.FAILED])
def test_a_retry_that_has_not_completed_hides_the_older_record(
    client: TestClient, session_factory: sessionmaker[Session], retry: StageStatus
) -> None:
    run_id = _seed(
        session_factory,
        [
            _attempt(attempt=1, status=StageStatus.COMPLETED,
                     outcome=_outcome(ok=4, failed=3, stopped="circuit")),
            _attempt(attempt=2, status=retry, outcome=None),
        ],
    )
    assert _get(client, run_id) is None
    assert _listed(client)[str(run_id)] is None


def test_api_and_console_reader_agree(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    run_id = _seed(
        session_factory,
        [_attempt(attempt=1, status=StageStatus.COMPLETED,
                  outcome=_outcome(ok=6, stopped="budget"))],
    )
    with session_factory() as session:
        summary = enhancement_summary(session, run_id)
    body = _get(client, run_id)
    assert summary is not None and body is not None
    assert body["complete"] is summary.complete is False
    assert body["stopped"] == summary.stopped == "budget"
    assert body["segments"]["skipped"] == summary.segments_skipped == 4


def test_lifecycle_actions_carry_the_outcome(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    run_id = _seed(
        session_factory,
        [_attempt(attempt=1, status=StageStatus.COMPLETED,
                  outcome=_outcome(ok=4, failed=3, stopped="circuit"))],
    )
    # A completed run cannot be paused; the 409 path never serializes a run,
    # so seed a running one to exercise the success path.
    with session_factory() as session:
        run = session.get(PipelineRun, run_id)
        assert run is not None
        run.status = "running"
        run.current_stage = "finalize"
        session.commit()
    response = client.post(f"/api/v1/runs/{run_id}/pause", json={}, headers=HEADERS)
    assert response.status_code == 200, response.text
    assert response.json()["enhancement"]["stopped"] == "circuit"


def test_a_mixed_page_gives_each_run_its_own_outcome(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    never = _seed(session_factory, [])
    full = _seed(
        session_factory,
        [_attempt(attempt=1, status=StageStatus.COMPLETED, outcome=_outcome(ok=10))],
    )
    # Two partial runs share segment indexes 4..9 but not their times, so a
    # lookup keyed on the index alone would hand one run the other's times.
    partial_a = _seed(
        session_factory,
        [_attempt(attempt=1, status=StageStatus.COMPLETED,
                  outcome=_outcome(ok=4, failed=3, stopped="circuit"))],
    )
    _segments(session_factory, partial_a, 10)
    partial_b = _seed(
        session_factory,
        [_attempt(attempt=1, status=StageStatus.COMPLETED,
                  outcome=_outcome(ok=6, stopped="budget"))],
    )
    _segments(session_factory, partial_b, 10, offset=1000.0)
    retrying = _seed(
        session_factory,
        [
            _attempt(attempt=1, status=StageStatus.COMPLETED,
                     outcome=_outcome(ok=4, failed=3, stopped="circuit")),
            _attempt(attempt=2, status=StageStatus.RUNNING, outcome=None),
        ],
    )
    # Restarted from Transcribe (cycle 2), not yet claimed: the text cycle 1
    # cleaned is gone, so its record no longer applies.
    restarted = _seed(
        session_factory,
        [_attempt(attempt=1, status=StageStatus.COMPLETED,
                  outcome=_outcome(ok=4, failed=3, stopped="circuit"))],
    )
    with session_factory() as session:
        run = session.get(PipelineRun, restarted)
        assert run is not None
        run.processing_cycle = 2
        run.current_stage = Stage.TRANSCRIBE.value
        session.commit()

    listed = _listed(client)
    assert listed[str(never)] is None
    assert listed[str(full)]["complete"] is True
    assert listed[str(partial_a)]["stopped"] == "circuit"
    assert listed[str(partial_a)]["unprocessed"] == [
        {"start_seconds": 8.0, "end_seconds": 19.5, "segments": 6},
    ]
    assert listed[str(partial_b)]["stopped"] == "budget"
    assert listed[str(partial_b)]["unprocessed"] == [
        {"start_seconds": 1012.0, "end_seconds": 1019.5, "segments": 4},
    ]
    assert listed[str(retrying)] is None
    assert listed[str(restarted)] is None
    # Each item matches what the detail route (and the console's reader) says.
    with session_factory() as session:
        for run_id in (never, full, partial_a, partial_b, retrying, restarted):
            summary = enhancement_summary(session, run_id)
            assert (summary is None) is (listed[str(run_id)] is None)
            assert listed[str(run_id)] == _get(client, run_id)


def _count_list_queries(client: TestClient, engine: Engine) -> int:
    statements: list[str] = []

    def record(
        conn: object, cursor: object, statement: str, parameters: object,
        context: object, executemany: bool,
    ) -> None:
        statements.append(statement)

    event.listen(engine, "before_cursor_execute", record)
    try:
        response = client.get("/api/v1/runs", headers=HEADERS)
    finally:
        event.remove(engine, "before_cursor_execute", record)
    assert response.status_code == 200
    return len(statements)


def test_listing_reads_outcomes_in_a_fixed_number_of_queries(
    client: TestClient, session_factory: sessionmaker[Session], engine: Engine
) -> None:
    def partial_run() -> None:
        run_id = _seed(
            session_factory,
            [_attempt(attempt=1, status=StageStatus.COMPLETED,
                      outcome=_outcome(ok=4, failed=3, stopped="circuit"))],
        )
        _segments(session_factory, run_id, 10)

    partial_run()
    one = _count_list_queries(client, engine)
    for _ in range(5):
        partial_run()
    six = _count_list_queries(client, engine)
    assert len(_listed(client)) == 6
    assert six == one


def test_range_lookup_parameters_do_not_grow_with_ranges(
    client: TestClient, session_factory: sessionmaker[Session], engine: Engine
) -> None:
    # Every other segment unprocessed: 1000 single-segment ranges in one run.
    total = 2000
    ranges = tuple((index, index) for index in range(1, total, 2))
    fragmented = EnhancementOutcome(
        batches_total=total, batches_succeeded=1000, batches_failed=1000,
        segments_total=total, segments_succeeded=1000, segments_failed=1000,
        stopped=None, unprocessed=ranges,
    )
    run_id = _seed(
        session_factory,
        [_attempt(attempt=1, status=StageStatus.COMPLETED, outcome=fragmented)],
    )
    _segments(session_factory, run_id, total)
    lookups: list[object] = []

    def record(
        conn: object, cursor: object, statement: str, parameters: object,
        context: object, executemany: bool,
    ) -> None:
        if "FROM transcript_segments" in statement:
            lookups.append(parameters)

    event.listen(engine, "before_cursor_execute", record)
    try:
        body = _get(client, run_id)
    finally:
        event.remove(engine, "before_cursor_execute", record)
    assert len(body["unprocessed"]) == 1000
    assert body["unprocessed"][-1] == {
        "start_seconds": 3998.0, "end_seconds": 3999.5, "segments": 1,
    }
    # One run id plus one array of endpoint indexes.
    assert len(lookups) == 1
    params = lookups[0]
    assert isinstance(params, dict | tuple | list) and len(params) == 2
