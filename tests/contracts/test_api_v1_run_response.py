"""The public run response is a contract scripts poll (#830).

Fields may be added, never renamed or removed without a deliberate break. This
pins the current field sets so a change to them shows up as a failing test
that has to be updated on purpose, together with the API docs."""

from pydantic import BaseModel

from voxint.api.routers.api_v1.runs import (
    EnhancementResponse,
    EnhancementSegmentCounts,
    RunResponse,
    UnprocessedRange,
)
from voxint.pipeline.enhancement_outcome import EnhancementOutcome


def _fields(model: type[BaseModel]) -> list[str]:
    return list(model.model_fields)


def test_run_response_fields() -> None:
    assert _fields(RunResponse) == [
        "id",
        "media_item_id",
        "status",
        "current_stage",
        "revision",
        "error",
        "created_at",
        "updated_at",
        "detected_language",
        "enhancement",
    ]


def test_enhancement_fields() -> None:
    assert _fields(EnhancementResponse) == ["complete", "stopped", "segments", "unprocessed"]
    assert _fields(EnhancementSegmentCounts) == ["total", "succeeded", "failed", "skipped"]
    # Segment numbering is internal; ranges are public as times and a count.
    assert _fields(UnprocessedRange) == ["start_seconds", "end_seconds", "segments"]


def test_enhancement_is_nullable() -> None:
    field = RunResponse.model_fields["enhancement"]
    assert field.is_required()
    assert RunResponse.model_json_schema()["properties"]["enhancement"]["anyOf"][1] == {
        "type": "null"
    }


def test_a_v1_record_stays_readable() -> None:
    """Runs recorded under schema v1 must keep their outcome on the API. A
    schema bump that drops this reader would turn them all to null, which
    scripts read as "the model never ran"."""
    stored = {
        "version": 1,
        "batches": {"total": 4, "succeeded": 2, "failed": 1},
        "segments": {"total": 100, "succeeded": 60, "failed": 25},
        "stopped": "circuit",
        "unprocessed": [[30, 54], [85, 99]],
    }
    assert EnhancementOutcome.from_metrics(stored) == EnhancementOutcome(
        batches_total=4, batches_succeeded=2, batches_failed=1,
        segments_total=100, segments_succeeded=60, segments_failed=25,
        stopped="circuit", unprocessed=((30, 54), (85, 99)),
    )
