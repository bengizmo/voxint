"""#830: how a run's LLM clean-up outcome reads in the public API."""

import uuid

from voxint.api.routers.api_v1.runs import _enhancement_to_response
from voxint.pipeline.enhancement_outcome import EnhancementOutcome

RUN = uuid.uuid4()


def _outcome(
    *, ok: int, failed: int, total: int, stopped: str | None,
    unprocessed: tuple[tuple[int, int], ...],
) -> EnhancementOutcome:
    return EnhancementOutcome(
        batches_total=total, batches_succeeded=ok, batches_failed=failed,
        segments_total=total, segments_succeeded=ok, segments_failed=failed,
        stopped=stopped,  # type: ignore[arg-type]
        unprocessed=unprocessed,
    )


def test_no_record_reads_as_null() -> None:
    assert _enhancement_to_response(RUN, None, {}) is None


def test_full_pass_is_complete_with_no_ranges() -> None:
    response = _enhancement_to_response(
        RUN, _outcome(ok=5, failed=0, total=5, stopped=None, unprocessed=()), {}
    )
    assert response is not None
    assert response.model_dump() == {
        "complete": True,
        "stopped": None,
        "segments": {"total": 5, "succeeded": 5, "failed": 0, "skipped": 0},
        "unprocessed": [],
    }


def test_partial_pass_carries_counts_reason_and_timed_ranges() -> None:
    outcome = _outcome(ok=4, failed=3, total=10, stopped="circuit",
                       unprocessed=((1, 1), (5, 9)))
    spans = {
        (RUN, 1): (2.0, 3.5),
        (RUN, 5): (10.0, 11.0),
        (RUN, 9): (18.0, 19.25),
        # Another run's segment at the same index must not leak in.
        (uuid.uuid4(), 9): (99.0, 99.5),
    }
    response = _enhancement_to_response(RUN, outcome, spans)
    assert response is not None
    assert response.model_dump() == {
        "complete": False,
        "stopped": "circuit",
        "segments": {"total": 10, "succeeded": 4, "failed": 3, "skipped": 3},
        "unprocessed": [
            {"start_seconds": 2.0, "end_seconds": 3.5, "segments": 1},
            {"start_seconds": 10.0, "end_seconds": 19.25, "segments": 5},
        ],
    }


def test_failed_batches_without_a_stop_are_incomplete() -> None:
    response = _enhancement_to_response(
        RUN, _outcome(ok=9, failed=1, total=10, stopped=None, unprocessed=((3, 3),)),
        {(RUN, 3): (6.0, 7.0)},
    )
    assert response is not None
    assert response.complete is False and response.stopped is None


def test_a_missing_segment_row_leaves_its_time_null() -> None:
    response = _enhancement_to_response(
        RUN, _outcome(ok=0, failed=0, total=2, stopped="budget", unprocessed=((0, 1),)),
        {(RUN, 0): (0.0, 1.0)},
    )
    assert response is not None
    assert response.unprocessed[0].start_seconds == 0.0
    assert response.unprocessed[0].end_seconds is None
    assert response.unprocessed[0].segments == 2
