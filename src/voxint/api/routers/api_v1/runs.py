"""Public API: pipeline run listing, detail, and lifecycle actions."""

import base64
import json
import uuid
from collections.abc import Callable, Mapping
from datetime import datetime
from typing import Any, Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from sqlalchemy import Integer, any_, bindparam, select
from sqlalchemy.dialects import postgresql
from sqlalchemy.orm import Session

from voxint.adjudication.review_scope import run_media_shown
from voxint.api.api_app import ApiKeyDep, ApiSessionDep, ApiWriteDep
from voxint.db.models import PipelineRun, TranscriptSegment
from voxint.ingest.service import (
    IngestError,
    RunNotFoundError,
    cancel_run,
    pause_run,
    resume_run,
)
from voxint.pipeline.enhancement_outcome import EnhancementOutcome, enhancement_summaries
from voxint.pipeline.transitions import StaleRevisionError

router = APIRouter(prefix="/runs", tags=["runs"])

_DEFAULT_PAGE_SIZE = 50
_MAX_PAGE_SIZE = 200


# ---- Response schemas ----

class EnhancementSegmentCounts(BaseModel):
    total: int
    succeeded: int
    failed: int
    skipped: int


class UnprocessedRange(BaseModel):
    """Consecutive transcript segments the language model did not process:
    the first segment's start, the last segment's end, and how many segments
    the range covers. Segment numbering stays internal on purpose."""

    start_seconds: float | None
    end_seconds: float | None
    segments: int


class EnhancementResponse(BaseModel):
    """What the run's LLM clean-up (Enhance + match) covered (#769, #830).

    ``complete`` is true when the model processed every segment. ``stopped``
    says why a pass ended early ("circuit": the model stopped answering;
    "budget": the run's time budget ran out); it is null when the pass ran to
    the end, even if some batches failed along the way."""

    complete: bool
    stopped: Literal["circuit", "budget"] | None
    segments: EnhancementSegmentCounts
    unprocessed: list[UnprocessedRange]


class RunResponse(BaseModel):
    id: str
    media_item_id: str
    status: str
    current_stage: str | None
    revision: int
    error: str | None
    created_at: str
    updated_at: str
    detected_language: str | None
    # Null when there is no outcome to report: the model never ran, the run
    # has not reached Enhance + match, a retry of it has not completed, or the
    # stored record is unreadable.
    enhancement: EnhancementResponse | None


class RunsListResponse(BaseModel):
    items: list[RunResponse]
    next_cursor: str | None
    has_more: bool


class LifecycleRequest(BaseModel):
    expected_revision: int | None = None


_Span = tuple[float, float]


def _segment_spans(
    session: Session, outcomes: Mapping[uuid.UUID, EnhancementOutcome | None]
) -> dict[tuple[uuid.UUID, int], _Span]:
    """Start and end times of every segment that opens or closes an
    unprocessed range, for all the given runs in one query.

    The statement's bind parameters grow with the number of runs (a page is
    at most _MAX_PAGE_SIZE), never with the number of ranges: the endpoint
    indexes travel as one array, and rows another run needed are dropped here."""
    keys = {
        (run_id, index)
        for run_id, outcome in outcomes.items()
        if outcome is not None
        for pair in outcome.unprocessed
        for index in pair
    }
    if not keys:
        return {}
    rows = session.execute(
        select(
            TranscriptSegment.pipeline_run_id,
            TranscriptSegment.segment_index,
            TranscriptSegment.start_seconds,
            TranscriptSegment.end_seconds,
        ).where(
            TranscriptSegment.pipeline_run_id.in_(sorted({run_id for run_id, _ in keys})),
            TranscriptSegment.segment_index
            == any_(
                bindparam(
                    "range_endpoints",
                    sorted({index for _, index in keys}),
                    type_=postgresql.ARRAY(Integer),
                )
            ),
        )
    ).all()
    return {
        (row[0], row[1]): (row[2], row[3]) for row in rows if (row[0], row[1]) in keys
    }


def _enhancement_to_response(
    run_id: uuid.UUID,
    outcome: EnhancementOutcome | None,
    spans: Mapping[tuple[uuid.UUID, int], _Span],
) -> EnhancementResponse | None:
    if outcome is None:
        return None
    ranges = []
    for first, last in outcome.unprocessed:
        start, end = spans.get((run_id, first)), spans.get((run_id, last))
        ranges.append(
            UnprocessedRange(
                start_seconds=None if start is None else start[0],
                end_seconds=None if end is None else end[1],
                segments=last - first + 1,
            )
        )
    return EnhancementResponse(
        complete=outcome.complete,
        stopped=outcome.stopped,
        segments=EnhancementSegmentCounts(
            total=outcome.segments_total,
            succeeded=outcome.segments_succeeded,
            failed=outcome.segments_failed,
            skipped=outcome.segments_skipped,
        ),
        unprocessed=ranges,
    )


def _runs_to_responses(session: Session, runs: list[PipelineRun]) -> list[RunResponse]:
    """Serialize runs with their clean-up outcome in a fixed number of
    queries however many runs there are."""
    outcomes = enhancement_summaries(session, runs)
    spans = _segment_spans(session, outcomes)
    return [
        _run_to_response(run, _enhancement_to_response(run.id, outcomes[run.id], spans))
        for run in runs
    ]


def _run_to_response(run: PipelineRun, enhancement: EnhancementResponse | None) -> RunResponse:
    return RunResponse(
        id=str(run.id),
        media_item_id=str(run.media_item_id),
        status=run.status,
        current_stage=run.current_stage,
        revision=run.revision,
        error=run.error,
        created_at=run.created_at.isoformat() if run.created_at else "",
        updated_at=run.updated_at.isoformat() if run.updated_at else "",
        detected_language=run.detected_language,
        enhancement=enhancement,
    )


# ---- Cursor helpers ----

def _encode_cursor(created_at: datetime, run_id: uuid.UUID) -> str:
    payload = json.dumps(
        {"t": created_at.isoformat(), "id": str(run_id)}, separators=(",", ":")
    )
    return base64.urlsafe_b64encode(payload.encode()).decode().rstrip("=")


def _decode_cursor(raw: str) -> tuple[datetime, uuid.UUID]:
    padded = raw + "=" * (-len(raw) % 4)
    try:
        data = json.loads(base64.urlsafe_b64decode(padded))
        return datetime.fromisoformat(data["t"]), uuid.UUID(data["id"])
    except Exception:
        raise HTTPException(status_code=422, detail="invalid cursor") from None


# ---- Routes ----

@router.get("")
def list_runs(
    identity: ApiKeyDep,
    session: ApiSessionDep,
    status: str | None = None,
    media_id: uuid.UUID | None = None,
    cursor: str | None = None,
    limit: int = _DEFAULT_PAGE_SIZE,
) -> RunsListResponse:
    limit = max(1, min(limit, _MAX_PAGE_SIZE))
    stmt = (
        select(PipelineRun)
        # Archived runs and runs of a recording in the trash or permanently
        # deleted are left out, as on /runs (#901). GET /runs/{id} still
        # answers for any run by id.
        .where(PipelineRun.archived_at.is_(None), run_media_shown(PipelineRun))
        .order_by(PipelineRun.created_at.desc(), PipelineRun.id.desc())
    )
    if status:
        stmt = stmt.where(PipelineRun.status == status)
    if media_id:
        stmt = stmt.where(PipelineRun.media_item_id == media_id)
    if cursor:
        ts, cid = _decode_cursor(cursor)
        stmt = stmt.where(
            (PipelineRun.created_at < ts)
            | ((PipelineRun.created_at == ts) & (PipelineRun.id < cid))
        )

    rows = list(session.scalars(stmt.limit(limit + 1)))
    has_more = len(rows) > limit
    items = rows[:limit]
    next_cursor = (
        _encode_cursor(items[-1].created_at, items[-1].id) if has_more else None
    )
    return RunsListResponse(
        items=_runs_to_responses(session, items),
        next_cursor=next_cursor,
        has_more=has_more,
    )


@router.get("/{run_id}")
def get_run(
    run_id: uuid.UUID,
    identity: ApiKeyDep,
    session: ApiSessionDep,
) -> RunResponse:
    run = session.get(PipelineRun, run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="run not found")
    return _runs_to_responses(session, [run])[0]


def _lifecycle_action(
    session: ApiSessionDep,
    run_id: uuid.UUID,
    body: LifecycleRequest,
    action_fn: Callable[..., Any],
) -> RunResponse:
    try:
        action_fn(session, run_id, expected_revision=body.expected_revision)
    except RunNotFoundError as exc:
        raise HTTPException(status_code=404, detail="run not found") from exc
    except StaleRevisionError as exc:
        raise HTTPException(status_code=409, detail="stale revision") from exc
    except IngestError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    run = session.get(PipelineRun, run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="run not found")
    return _runs_to_responses(session, [run])[0]


@router.post("/{run_id}/cancel")
def cancel(
    run_id: uuid.UUID,
    body: LifecycleRequest,
    identity: ApiWriteDep,
    session: ApiSessionDep,
) -> RunResponse:
    return _lifecycle_action(session, run_id, body, cancel_run)


@router.post("/{run_id}/pause")
def pause(
    run_id: uuid.UUID,
    body: LifecycleRequest,
    identity: ApiWriteDep,
    session: ApiSessionDep,
) -> RunResponse:
    return _lifecycle_action(session, run_id, body, pause_run)


@router.post("/{run_id}/resume")
def do_resume(
    run_id: uuid.UUID,
    body: LifecycleRequest,
    identity: ApiWriteDep,
    session: ApiSessionDep,
) -> RunResponse:
    return _lifecycle_action(session, run_id, body, resume_run)
