"""Explore: corpus-wide evidence browser (issue #331, #333)."""

from __future__ import annotations

import csv
import dataclasses
import io
import math
import re
import unicodedata
import uuid
from collections.abc import Callable
from datetime import date
from typing import Any
from urllib.parse import urlencode

from fastapi import APIRouter, Depends, Query, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from sqlalchemy import select
from sqlalchemy.orm import Session

from voxint.api.csrf import CSRF_QUOTE_SAVE, mint_csrf_token
from voxint.api.explore_query import (
    PHRASE_SCAN_CAP,
    KWICFilters,
    KWICRow,
    corpus_stats,
    kwic_search,
    tag_stats,
    term_stats,
)
from voxint.api.routers.deps import (
    OperatorDep,
    SessionDep,
    get_session_factory,
    require_onboarded,
    templates,
)
from voxint.api.semantic_layout import semantic_layout
from voxint.api.similar_query import similar_passages
from voxint.db.models import MediaFolder, MediaItem, PipelineRun, Project, Speaker

explore_router = APIRouter(dependencies=[Depends(require_onboarded)])
router = explore_router

_PAGE_SIZE = 50

# The Explore CSV is named after its search (#893): "voxint-explore-the-budget.csv".
_CSV_STEM = "voxint-explore"
_SLUG_MAX = 60
_NOT_SLUG = re.compile(r"[^a-z0-9]+")


def _csv_filename(query: str) -> str:
    """The download name for a search's CSV: the query as an ASCII slug, or
    the plain stem when nothing of it survives (an empty or non-Latin query)."""
    ascii_text = unicodedata.normalize("NFKD", query).encode("ascii", "ignore").decode()
    slug = _NOT_SLUG.sub("-", ascii_text.lower()).strip("-")
    slug = slug[:_SLUG_MAX].rstrip("-")
    return f"{_CSV_STEM}-{slug}.csv" if slug else f"{_CSV_STEM}.csv"


def _filters(
    *,
    q: str,
    project: uuid.UUID | None,
    speaker: uuid.UUID | None,
    date_from: date | None,
    date_to: date | None,
    confidence: bool,
    suspect: bool,
) -> KWICFilters:
    return KWICFilters(
        query=q,
        project_id=project,
        speaker_id=speaker,
        date_from=date_from,
        date_to=date_to,
        low_confidence_only=confidence,
        suspect_only=suspect,
    )


def _row_to_dict(row: KWICRow, savable_runs: frozenset[uuid.UUID]) -> dict[str, Any]:
    return {
        "left_context": row.left_context,
        "hit": row.hit,
        "right_context": row.right_context,
        "speaker_name": row.speaker_name,
        "speaker_saved_as": row.speaker_saved_as,
        "speaker_id": str(row.speaker_id) if row.speaker_id else None,
        "run_id": str(row.run_id),
        "media_title": row.media_title,
        "segment_id": str(row.segment_id),
        "start_seconds": row.start_seconds,
        "confidence": row.confidence,
        "suspect": row.suspect,
        # Saving a quote files it under the recording's project, so only a
        # hit from a recording in a project offers it (#893).
        "can_save_quote": row.run_id in savable_runs,
    }


def _runs_in_a_project(
    request: Request, session: Session, rows: list[KWICRow]
) -> frozenset[uuid.UUID]:
    """The runs among ``rows`` whose recording belongs to a project, or none
    while projects are off.

    Projects ship dark (``console_projects_enabled``): with the flag off no
    one can reach a quote board, so Explore offers no save at all. Same chain
    as :func:`~voxint.api.saved_quotes.resolve_project_id`, batched for the
    page.
    """
    if not request.app.state.settings.console_projects_enabled or not rows:
        return frozenset()
    run_ids = {row.run_id for row in rows}
    found = session.execute(
        select(PipelineRun.id)
        .join(MediaItem, PipelineRun.media_item_id == MediaItem.id)
        .join(MediaFolder, MediaItem.media_folder_id == MediaFolder.id)
        .where(PipelineRun.id.in_(run_ids), MediaFolder.project_id.isnot(None))
    ).scalars()
    return frozenset(found)


def _filter_projects(session: Session) -> list[dict[str, Any]]:
    rows = session.execute(
        select(Project.id, Project.name, Project.archived_at)
        .order_by(Project.archived_at.isnot(None), Project.name)
    ).all()
    return [
        {
            "id": str(r.id),
            "name": f"{r.name} (archived)" if r.archived_at else r.name,
        }
        for r in rows
    ]


def _filter_speakers(session: Session) -> list[dict[str, Any]]:
    rows = session.execute(
        select(Speaker.id, Speaker.display_name)
        .where(Speaker.merged_into_id.is_(None), Speaker.deleted_at.is_(None))
        .order_by(Speaker.display_name)
    ).all()
    return [{"id": str(r.id), "display_name": r.display_name} for r in rows]


def _pagination_qs_factory(request: Request) -> Callable[[int], str]:
    """Return a callable that builds a pagination query string preserving filters."""
    base_params = dict(request.query_params)

    def pagination_qs(target_page: int) -> str:
        params = dict(base_params)
        params["page"] = str(target_page)
        return urlencode(params)

    return pagination_qs


@explore_router.get("/explore", name="explore")
def explore(
    request: Request,
    operator: OperatorDep,
    session: SessionDep,
    q: str = "",
    project: str = "",
    speaker: str = "",
    date_from: date | None = None,
    date_to: date | None = None,
    confidence: bool = False,
    suspect: bool = False,
    page: int = Query(default=1, ge=1),
) -> Response:
    project_id = uuid.UUID(project) if project else None
    speaker_id = uuid.UUID(speaker) if speaker else None
    filters = _filters(
        q=q,
        project=project_id,
        speaker=speaker_id,
        date_from=date_from,
        date_to=date_to,
        confidence=confidence,
        suspect=suspect,
    )
    results = kwic_search(
        session,
        filters,
        limit=_PAGE_SIZE,
        offset=(page - 1) * _PAGE_SIZE,
    )
    stats = corpus_stats(session, project_id)
    ts = term_stats(session, project_id)
    savable_runs = _runs_in_a_project(request, session, results.rows)
    explore_props = {
        "rows": [_row_to_dict(r, savable_runs) for r in results.rows],
        "total": results.total,
        "query": results.query,
        "page": page,
        "pageSize": _PAGE_SIZE,
        "stats": dataclasses.asdict(stats),
        "filters": {
            "project_id": str(filters.project_id) if filters.project_id else None,
            "speaker_id": str(filters.speaker_id) if filters.speaker_id else None,
            "date_from": filters.date_from.isoformat() if filters.date_from else None,
            "date_to": filters.date_to.isoformat() if filters.date_to else None,
            "low_confidence_only": filters.low_confidence_only,
            "suspect_only": filters.suspect_only,
        },
        "termStats": ts.terms[:200],
        "tagStats": [dataclasses.asdict(t) for t in tag_stats(session, project_id)],
        # Minted only when some hit on the page can be saved (#893).
        "csrfQuoteSave": (
            mint_csrf_token(request.app.state.csrf_secret, CSRF_QUOTE_SAVE)
            if savable_runs
            else None
        ),
    }
    context = {
        "request": request,
        "active_nav": "explore",
        "query": results.query,
        "total": results.total,
        "total_capped": results.total_capped,
        "match_mode": results.match_mode,
        "phrase_scan_cap": PHRASE_SCAN_CAP,
        "rows": results.rows,
        "stats": stats,
        "filters": filters,
        "page": page,
        "page_size": _PAGE_SIZE,
        "total_pages": max(1, math.ceil(results.total / _PAGE_SIZE)),
        "explore_props": explore_props,
        "projects": _filter_projects(session),
        "speakers": _filter_speakers(session),
        "pagination_qs": _pagination_qs_factory(request),
        "top_terms": ts.terms[:3] if ts.terms else [],
    }
    return templates.TemplateResponse(request, "explore/explore.html", context)


@explore_router.get("/explore/csv", name="explore_csv")
def explore_csv(
    request: Request,
    operator: OperatorDep,
    session: SessionDep,
    q: str = "",
    project: str = "",
    speaker: str = "",
    date_from: date | None = None,
    date_to: date | None = None,
    confidence: bool = False,
    suspect: bool = False,
) -> StreamingResponse:
    project_id = uuid.UUID(project) if project else None
    speaker_id = uuid.UUID(speaker) if speaker else None
    filters = _filters(
        q=q,
        project=project_id,
        speaker=speaker_id,
        date_from=date_from,
        date_to=date_to,
        confidence=confidence,
        suspect=suspect,
    )
    def _csv_safe(value: str) -> str:
        if value and value[0] in ("=", "+", "-", "@"):
            return "'" + value
        return value

    results = kwic_search(session, filters, limit=500, offset=0)
    output = io.StringIO(newline="")
    writer = csv.writer(output)
    writer.writerow(
        (
            "left_context",
            "hit",
            "right_context",
            "speaker_name",
            "run_id",
            "media_title",
            "start_seconds",
            "confidence",
            "suspect",
            "speaker_list_name",
        )
    )
    for row in results.rows:
        writer.writerow(
            (
                _csv_safe(row.left_context),
                _csv_safe(row.hit),
                _csv_safe(row.right_context),
                _csv_safe(row.speaker_name or ""),
                row.run_id,
                _csv_safe(row.media_title),
                row.start_seconds,
                "" if row.confidence is None else f"{row.confidence:.3f}",
                "true" if row.suspect else "false",
                _csv_safe(row.speaker_list_name or ""),
            )
        )
    headers = {"Content-Disposition": f'attachment; filename="{_csv_filename(q)}"'}
    return StreamingResponse(
        iter((output.getvalue(),)),
        media_type="text/csv",
        headers=headers,
    )


@explore_router.get("/explore/segments/{segment_id}/similar", name="explore_similar")
def explore_similar(
    request: Request,
    operator: OperatorDep,
    segment_id: uuid.UUID,
) -> JSONResponse:
    """Passages nearest this segment in the embedding space (#357).

    Read-only GET; the segment id is the only client input — text and run are
    resolved server-side. Uses the app session factory directly (not
    SessionDep) because the scan controls its own REPEATABLE READ snapshot.
    """
    page = similar_passages(
        get_session_factory(request),
        settings=request.app.state.settings,
        segment_id=segment_id,
    )
    return JSONResponse(
        {
            "state": page.state.value,
            "items": [
                {
                    "run_id": str(item.run_id),
                    "title": item.title,
                    "speaker_label": item.speaker_label,
                    "start_seconds": item.start_seconds,
                    "end_seconds": item.end_seconds,
                    "preview": item.preview,
                    "jump_url": item.jump_url,
                }
                for item in page.items
            ],
        }
    )


@explore_router.get("/explore/meaning-map", name="explore_meaning_map")
def explore_meaning_map(
    request: Request,
    operator: OperatorDep,
    session: SessionDep,
    project: uuid.UUID | None = None,
) -> JSONResponse:
    """The semantic meaning map for this scope, computed and cached on read (#357).

    This GET intentionally materializes derived cache (an advisory-locked,
    idempotent artifact write an attacker cannot influence) — not a pattern to
    copy for operator-owned state, which belongs on CSRF-checked POSTs.
    """
    result = semantic_layout(session, request.app.state.settings, project)
    return JSONResponse({"state": result.state, **result.payload})


@explore_router.get("/explore/terms", name="explore_terms")
def explore_terms(
    request: Request,
    operator: OperatorDep,
    session: SessionDep,
    project: str = "",
) -> JSONResponse:
    """Return precomputed term statistics as JSON."""
    project_id = uuid.UUID(project) if project else None
    ts = term_stats(session, project_id)
    return JSONResponse({"terms": ts.terms, "stale": ts.stale})
