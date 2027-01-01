"""Legacy runs area: browsing, run actions, dashboards, media.

Moved verbatim from ``api/app.py`` in the P0b router decomposition (#151).
Four routers, all behind the router-level onboarding gate, because the run
routes interleave with the review family in registration order (which the P0b
order contract pins): ``core_router`` (/ index, /runs browsing + search +
run detail and transcript), ``actions_router`` (requeue,
cancel, archive, media delete, notes, export), ``dashboards_router``
(/metrics, /dashboard, /resources), and ``tail_router`` (run assets,
translation, media streaming + peaks). Console 2.0 later phases fold these
surfaces into the new home and media areas, hence "legacy".
"""

from __future__ import annotations

import contextlib
import json
import logging
import uuid
from collections.abc import Iterator, Sequence
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any, BinaryIO
from urllib.parse import urlencode

from fastapi import APIRouter, Depends, Form, HTTPException, Request
from fastapi.responses import JSONResponse, RedirectResponse, Response, StreamingResponse
from sqlalchemy import exists, func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from voxint.adjudication.review_scope import media_gone, media_gone_text, run_media_gone
from voxint.adjudication.transcript import (
    TranscriptText,
    attributed_transcript,
    parse_transcript_text,
)
from voxint.adjudication.turns import export_lines, load_turn_inputs, project_turns
from voxint.adjudication.word_marks import effective_marks
from voxint.api.clip_service import ClipServiceError, resolve_servable_clip
from voxint.api.csrf import (
    CSRF_ASSETS_CANCEL,
    CSRF_ASSETS_GENERATE,
    CSRF_BULK_RETRY,
    CSRF_CANCEL,
    CSRF_CLEANUP_CANCEL,
    CSRF_CLEANUP_GENERATE,
    CSRF_NOTES,
    CSRF_PAUSE,
    CSRF_PLUGIN,
    CSRF_QUEUE_PAUSE,
    CSRF_QUEUE_RESUME,
    CSRF_REQUEUE,
    CSRF_RESTART,
    CSRF_RESUME,
    CSRF_RUN_ARCHIVE,
    CSRF_RUN_MEDIA_DELETE,
    CSRF_RUN_UNARCHIVE,
    CSRF_TRANSLATION_CANCEL,
    CSRF_TRANSLATION_GENERATE,
    mint_csrf_token,
)
from voxint.api.export_menu import export_menu_facts
from voxint.api.languages import LANGUAGE_NAMES, language_label
from voxint.api.missed_speech import run_missed_speech
from voxint.api.model_provenance import select_run_model_identity
from voxint.api.pipeline_dashboard_query import (
    PipelineDashboardState,
    RunStageProgress,
    degraded_stages,
    estimate_run_stage_progress,
    pipeline_dashboard_state,
)
from voxint.api.playback import MediaResolutionError, playback_capability, resolve_servable_media
from voxint.api.presentation import friendly_media_label, title_from_snapshot
from voxint.api.resource_status import (
    ResourceSnapshot,
    collect_resource_status_or_empty,
    render_resource_prometheus,
)
from voxint.api.routers import deps
from voxint.api.routers.deps import (
    _TRANSLATION_ACTIVE_STATUSES,
    OperatorDep,
    SessionDep,
    _get_media_gate,
    _reject_if_archived,
    _require_csrf,
    _run_or_404,
    hidden_run_guard,
    require_onboarded,
    templates,
)
from voxint.api.runs_query import (
    Cursor,
    InvalidCursorError,
    LifecycleView,
    ReviewFilter,
    RunListItem,
    group_failed_runs,
    list_runs,
    parse_review_filter,
    parse_search_filters,
    parse_status_filter,
    runs_url,
    searchable_languages,
)
from voxint.api.speaker_colors import run_label_universe, speaker_palette
from voxint.api.speaker_timeline import build_speaker_timeline  # noqa: F401
from voxint.api.stats_query import (
    DEFAULT_WINDOW,
    collect_stats,
    render_prometheus,
    run_status_counts,
)
from voxint.api.transcript_view import _transcript_island_props, _wants_island_json
from voxint.api.tutorial_view import _tutorial_banner, legacy_start_redirect
from voxint.app_settings import (
    byo_llm_configured,
    get_app_settings,
    is_queue_paused,
    llm_bundled_active,
    resolve_effective_llm_enabled,
    resolve_effective_translation_target_language,
    resolve_run_filler_list,
    set_queue_paused,
)
from voxint.config import Settings, llm_budget_fits_stage_lease
from voxint.db.models import (
    GPU_SEGMENT,
    CleanupJob,
    CleanupJobStatus,
    PipelineRun,
    RunAssetJob,
    RunAssetJobStatus,
    RunAssetKind,
    RunStatus,
    Stage,
    StageRun,
    TranscriptSegment,
    TranslationJob,
)
from voxint.enrichment.asset_jobs import (
    RunAssetJobError,
    active_or_last_jobs,
    create_jobs,
    run_asset_gates_open,
)
from voxint.enrichment.asset_jobs import request_cancel as request_asset_cancel
from voxint.enrichment.cleanup import REJECT_REASONS
from voxint.enrichment.cleanup_jobs import (
    CleanupJobError,
    cleanup_gates_open,
    cleanup_offered,
    language_refusal,
)
from voxint.enrichment.cleanup_jobs import active_or_last_job as active_or_last_cleanup_job
from voxint.enrichment.cleanup_jobs import create_job as create_cleanup_job
from voxint.enrichment.cleanup_jobs import is_active as cleanup_job_active
from voxint.enrichment.cleanup_jobs import request_cancel as request_cleanup_cancel
from voxint.enrichment.cleanups import cleanup_diff, current_cleanup, has_cleanup
from voxint.enrichment.run_assets import (
    RunAssetError,
    latest_assets,
    load_source,
    source_content_hash,
)
from voxint.enrichment.translation_jobs import (
    TranslationJobError,
    normalized_language,
    translation_gates_open,
)
from voxint.enrichment.translation_jobs import active_or_last_job as active_or_last_translation_job
from voxint.enrichment.translation_jobs import create_job as create_translation_job
from voxint.enrichment.translation_jobs import request_cancel as request_translation_cancel
from voxint.enrichment.translations import (
    TranslationError,
    current_translations,
    load_translation_source,
    translation_source_hash,
    translation_texts,
)
from voxint.export import MEDIA_TYPES, format_clock, transcript_payload
from voxint.export.filler_lists import NO_FILLER_LIST, FillerListError
from voxint.export.fillers import UnplaceableWordMarkError
from voxint.export.reading import layout_turns
from voxint.export.service import (
    WordMarkPlacementError,
    marks_in_turns,
    omit_marks,
    parse_filter_value,
    recording_name,
)
from voxint.export.turn_filters import apply_turn_filters
from voxint.gpu_phase.dispatch import open_lanes, redispatch_queued_runs
from voxint.gpu_phase.state import gpu_lane_demand, post_lane_queued, queued_llm_jobs
from voxint.gpu_phase.visibility import GpuSharingState, GpuSharingView, build_view
from voxint.gpu_phase.visibility import read_state as read_gpu_sharing_state
from voxint.ingest import (
    MissingStageError,
    RestartImpact,
    RestartPrerequisiteError,
    RestartSpeakersBusyError,
    RunArchivedError,
    RunMediaGoneError,
    RunMediaNotDeletableError,
    RunNotArchivableError,
    RunNotCancellableError,
    RunNotFailedError,
    RunNotFoundError,
    RunNotPausableError,
    RunNotPausedError,
    RunNotRestartableError,
    RunRestartBlockedError,
    RunRestartEditorialLossError,
    RunRestartLabelRiskError,
    RunRestartVoidRequiredError,
    archive_run,
    cancel_run,
    delete_run_derived_media,
    pause_run,
    requeue_failed_run,
    restart_editorial_loss_text,
    restart_impact,
    restart_label_risk_text,
    restart_run,
    restart_stage_profiles,
    restart_void_suffix,
    restart_void_text,
    resume_run,
    review_lines_rewritten_text,
    review_work_line_count,
    unarchive_run,
    unlink_media_paths,
)
from voxint.media.peaks import (
    CachedPeaks,
    PeaksError,
    SourceFingerprint,
    compute_peaks,
    load_cached_peaks,
    store_peaks,
)
from voxint.media.reclaim import run_intermediate_reclaimed_at
from voxint.media.redaction import provenance_host
from voxint.media.serving import RangeNotSatisfiableError, parse_range
from voxint.media.source_metadata import RAW_URL_KEYS
from voxint.pipeline.enhancement_outcome import (
    METRICS_KEY as ENHANCEMENT_METRICS_KEY,
)
from voxint.pipeline.enhancement_outcome import (
    EnhancementOutcome,
    enhancement_summary,
)
from voxint.pipeline.stages.context import StageDataError, normalized_audio_path
from voxint.pipeline.transitions import InvalidTransitionError, StaleRevisionError
from voxint.plugins.registry import PluginRegistry
from voxint.speakers.matching import gates_from_settings
from voxint.speakers.roster import searchable_speakers
from voxint.tutorial.seed import language_set_for_sample
from voxint.tutorial.steps import TutorialPage

logger = logging.getLogger(__name__)


core_router = APIRouter(dependencies=[Depends(require_onboarded), Depends(hidden_run_guard)])
actions_router = APIRouter(
    dependencies=[Depends(require_onboarded), Depends(hidden_run_guard)]
)
dashboards_router = APIRouter(dependencies=[Depends(require_onboarded)])
tail_router = APIRouter(dependencies=[Depends(require_onboarded), Depends(hidden_run_guard)])


RUNS_LIVE_ROWS_MAX = 100
_LIVE_STATUSES = frozenset({RunStatus.QUEUED.value, RunStatus.RUNNING.value})
_FINISHED_STATUSES = frozenset(
    {RunStatus.COMPLETED.value, RunStatus.FAILED.value, RunStatus.CANCELLED.value}
)


def _run_ids_with_status(items: Sequence[RunListItem], statuses: frozenset[str]) -> list[uuid.UUID]:
    """Select ids in page order for polling or terminal highlighting."""
    return [item.run_id for item in items if item.status in statuses]


def _poll_seconds(items: Sequence[RunListItem], live_ids: Sequence[uuid.UUID]) -> int:
    """5s while any polled run is running; 15s when only queued runs are polled."""
    tracked = set(live_ids)
    return (
        5
        if any(item.status == RunStatus.RUNNING.value and item.run_id in tracked for item in items)
        else 15
    )


_MEDIA_CHUNK_BYTES = 256 * 1024
# Bound on the per-run operator notes (issue #36) — hygiene for a TEXT column,
# generous enough for real operator prose.
MAX_OPERATOR_NOTES_CHARS = 10_000


def _export_raw_host_only(raw: dict[str, Any] | None) -> dict[str, Any] | None:
    """Reduce the URL keys in an exported ``raw`` snapshot to host-only (D4).

    ``raw`` is an allowlisted scalar subset — only ``RAW_URL_KEYS`` hold URLs — so
    those are reduced to a bare host (matching the run-detail provenance policy)
    while every other key passes through unchanged."""
    if raw is None:
        return None
    return {
        key: (provenance_host(value) if key in RAW_URL_KEYS else value)
        for key, value in raw.items()
    }


def _publish_translation_job(job_id: uuid.UUID) -> bool:
    """Enqueue a committed translation job, returning False on a broker outage.

    The recovery sweep republishes stale QUEUED jobs after the grace period."""
    from celery.exceptions import OperationalError

    from voxint.worker.tasks import translate_run

    try:
        translate_run.apply_async((str(job_id),), ignore_result=True)
    except OperationalError:
        logger.warning(
            "broker unavailable — translation job %s stays QUEUED",
            job_id,
            exc_info=True,
        )
        return False
    return True


def _publish_cleanup_job(job_id: uuid.UUID) -> bool:
    """Enqueue a committed clean-up job, returning False on a broker outage.

    The recovery sweep republishes stale QUEUED jobs after the grace period."""
    from celery.exceptions import OperationalError

    from voxint.worker.tasks import cleanup_run

    try:
        cleanup_run.apply_async((str(job_id),), ignore_result=True)
    except OperationalError:
        logger.warning(
            "broker unavailable: clean-up job %s stays QUEUED", job_id, exc_info=True
        )
        return False
    return True


def _publish_run_asset_job(job_id: uuid.UUID) -> bool:
    """Enqueue a committed run-asset job, returning False on a broker outage.

    The recovery sweep republishes stale QUEUED jobs after the grace period."""
    from celery.exceptions import OperationalError

    from voxint.worker.tasks import generate_run_asset

    try:
        generate_run_asset.apply_async((str(job_id),), ignore_result=True)
    except OperationalError:
        logger.warning(
            "run-asset enqueue deferred (broker unavailable); job %s stays QUEUED",
            job_id,
            exc_info=True,
        )
        return False
    return True


def _run_redirect(run_id: uuid.UUID, *, published: bool) -> RedirectResponse:
    """303 back to the run detail; a deferred publish flags the QUEUED banner.

    The ``enqueue=deferred`` marker is read only as a boolean by the detail
    route — never echoed — and worded historically there, since a refresh or
    bookmark can carry the parameter past the point the sweep already published."""
    suffix = "" if published else "?enqueue=deferred"
    return RedirectResponse(f"/runs/{run_id}{suffix}", status_code=303)


def _media_delete_banner(request: Request) -> dict[str, int] | None:
    """Parse the post-delete PRG counters into a banner dict, or None.

    A derived-media deletion (issue #5) redirects back with ``?media=deleted``
    and non-negative ``files``/``missing``/``failed`` counts. They are read as
    bare ints and never echoed as text; a malformed/absent value yields no
    banner (a refresh or bookmark can carry the parameter past its meaning)."""
    if request.query_params.get("media") != "deleted":
        return None

    def _count(name: str) -> int:
        raw = request.query_params.get(name, "0")
        return int(raw) if raw.isdigit() else 0

    return {
        "files": _count("files"),
        "missing": _count("missing"),
        "failed": _count("failed"),
    }


_RUN_ASSET_KINDS = tuple(kind.value for kind in RunAssetKind)
# Asset jobs have their own enum — do not borrow the research tuple just
# because the string values coincide today.
_ASSET_ACTIVE_STATUSES = (
    RunAssetJobStatus.QUEUED.value,
    RunAssetJobStatus.RUNNING.value,
)
_ASSET_KIND_TITLES = {
    "summary": "Summary",
    "topics": "Topics",
    "entity_mentions": "Entity mentions",
}


def _finished_job_error(job: RunAssetJob | TranslationJob | None, *, active: bool) -> str | None:
    """A finished job's error text, exactly as ``run_assets.html`` and
    ``run_translation.html`` show it: only for a job that is neither active
    nor succeeded, and only when it recorded a non-empty error. The island
    JSON carries it as ``jobError`` so the editor can say why a job failed."""
    # Both job enums share their values (tests/contracts/test_job_status_contract.py).
    if job is None or active or job.status == RunAssetJobStatus.SUCCEEDED.value:
        return None
    return job.error or None


def _run_assets_state(
    session: Session, settings: Settings, run_id: uuid.UUID, error: str | None = None
) -> dict[str, Any]:
    """The run's asset block: per kind, the current asset (with staleness
    against the freshly recomputed source hash) and the active/last job."""
    assets = latest_assets(session, run_id)
    jobs = active_or_last_jobs(session, run_id)
    current_hash: str | None = None
    source_problem: str | None = None
    try:
        current_hash = source_content_hash(load_source(session, run_id))
    except RunAssetError as exc:
        source_problem = str(exc)
    kinds = []
    any_active = False
    for kind in _RUN_ASSET_KINDS:
        asset = assets.get(kind)
        job = jobs.get(kind)
        active = job is not None and job.status in _ASSET_ACTIVE_STATUSES
        any_active = any_active or active
        kinds.append(
            {
                "kind": kind,
                "title": _ASSET_KIND_TITLES[kind],
                "asset": asset,
                "stale": (
                    asset is not None
                    and current_hash is not None
                    and asset.source_content_hash != current_hash
                ),
                "job": job,
                "job_active": active,
            }
        )
    return {
        "run_id": run_id,
        "kinds": kinds,
        "any_active": any_active,
        "gates_open": run_asset_gates_open(settings, get_app_settings(session)),
        "source_problem": source_problem,
        "error": error,
    }


def _run_assets_response(
    request: Request, session: Session, run_id: uuid.UUID, error: str | None = None
) -> Response:
    """The per-run assets fragment — the polling target and every asset
    mutation's response."""
    secret = request.app.state.csrf_secret
    return templates.TemplateResponse(
        request,
        "legacy_runs/run_assets.html",
        {
            "request": request,
            "assets": _run_assets_state(session, request.app.state.settings, run_id, error),
            "csrf_assets_generate": mint_csrf_token(secret, CSRF_ASSETS_GENERATE),
            "csrf_assets_cancel": mint_csrf_token(secret, CSRF_ASSETS_CANCEL),
        },
    )


def _run_translation_state(
    session: Session, settings: Settings, run_id: uuid.UUID, error: str | None = None
) -> dict[str, Any]:
    """The run's translation block: every current generation (with staleness
    against the freshly recomputed source hash) and the active/last job."""
    row = get_app_settings(session)
    heads = current_translations(session, run_id)
    job = active_or_last_translation_job(session, run_id)
    job_active = job is not None and job.status in _TRANSLATION_ACTIVE_STATUSES
    current_hash: str | None = None
    source_problem: str | None = None
    try:
        current_hash = translation_source_hash(load_translation_source(session, run_id))
    except TranslationError as exc:
        source_problem = str(exc)
    run = session.get(PipelineRun, run_id)
    detected = normalized_language(run.detected_language) if run is not None else None
    preferred = normalized_language(resolve_effective_translation_target_language(row, settings))
    # The generate select defaults to the preferred language; with none set,
    # the operator picks one per run (blank forces an explicit choice). A
    # preferred language MATCHING the detected one also defaults to blank:
    # the template drops the detected language from the options, so keeping
    # it as the default would leave no option selected and the browser would
    # silently submit the first arbitrary language instead.
    default_target = preferred if preferred and preferred != detected else ""
    return {
        "run_id": run_id,
        "translations": [
            {
                "translation": head,
                # Fail closed like the transcript view and exports: an
                # unreadable source (current_hash None) marks every generation
                # out of date rather than dressing it up as viewable (review
                # finding — the card must never promise a view the transcript
                # page and ?lang= exports would refuse).
                "stale": current_hash is None or head.source_content_hash != current_hash,
            }
            for head in heads
        ],
        "job": job,
        "job_active": job_active,
        "any_active": job_active,
        "gates_open": translation_gates_open(settings, row),
        "source_problem": source_problem,
        "error": error,
        "default_target": default_target,
        "detected_language": detected,
        "language_options": sorted(LANGUAGE_NAMES.items(), key=lambda item: item[1]),
    }


def _run_translation_response(
    request: Request, session: Session, run_id: uuid.UUID, error: str | None = None
) -> Response:
    """The per-run translation fragment — the polling target and every
    translation mutation's response."""
    secret = request.app.state.csrf_secret
    return templates.TemplateResponse(
        request,
        "legacy_runs/run_translation.html",
        {
            "request": request,
            "translation_state": _run_translation_state(
                session, request.app.state.settings, run_id, error
            ),
            "csrf_translation_generate": mint_csrf_token(secret, CSRF_TRANSLATION_GENERATE),
            "csrf_translation_cancel": mint_csrf_token(secret, CSRF_TRANSLATION_CANCEL),
        },
    )


def _transcript_translation_context(
    session: Session,
    run_id: uuid.UUID,
    variant: TranscriptText,
    line_count: int,
    requested: str | None,
) -> dict[str, Any]:
    """The read-only transcript page's translation state (issue #133).

    ``views`` lists every current generation with its freshness so the page can
    offer a toggle; ``active`` carries the selected FRESH generation's texts for
    interleaving (island props + server fallback); ``note`` is the honest
    explanation when a requested translation cannot be shown. A stale or
    missing generation never interleaves — the whole generation is stale as one
    unit, matching the export policy. Only the reviewed (corrected) variant
    pairs with a translation; on raw/enhanced the toggle is absent and a
    hand-typed ``?translation=`` gets a note, not silently-mismatched lines.
    """
    heads = current_translations(session, run_id)
    if not heads and requested is None:
        return {"views": [], "active": None, "note": None, "fresh": []}
    current_hash: str | None = None
    # No readable source ⇒ every generation renders as out of date.
    with contextlib.suppress(TranslationError):
        current_hash = translation_source_hash(load_translation_source(session, run_id))
    heads_by_code = {head.target_language: head for head in heads}
    # The hash is the ONLY freshness signal (issue #133 invariant): no readable
    # source fails closed to stale. The displayed variant's line count must NOT
    # feed this — raw/enhanced/read renders could differ from the corrected
    # translation source and would falsely stale a fresh generation (review
    # finding); the count defense lives at interleave time below, where the
    # variant is provably CORRECTED.
    views = [
        {
            "code": head.target_language,
            "label": language_label(head.target_language),
            "stale": current_hash is None or head.source_content_hash != current_hash,
        }
        for head in heads
    ]
    active: dict[str, Any] | None = None
    note: str | None = None
    if requested is not None:
        target = normalized_language(requested)
        view = next((v for v in views if v["code"] == target), None)
        if view is None or target is None:
            note = (
                "This run has no translation in that language. To make one, open the"
                " recording in the editor, pick the language, and click Translate."
            )
        elif variant is not TranscriptText.CORRECTED:
            note = (
                "Translations go with the edited text only, so the original is shown."
                " Switch to \"With your edits\" to see the translation."
            )
        elif view["stale"]:
            note = (
                f"The {view['label']} translation is out of date: the transcript"
                " changed after it was made. Open the recording in the editor and click"
                " Re-translate. The old translation is not shown next to the changed"
                " transcript."
            )
        else:
            head = heads_by_code[target]
            texts = translation_texts(head)
            # Defensive count check, HERE only: the variant is CORRECTED on
            # this branch, so line_count is the translation source's own
            # geometry. Hash equality implies equality; a corrupt row must
            # degrade to "out of date", never misalign.
            if len(texts) != line_count:
                note = (
                    f"The {view['label']} translation is out of date: the"
                    " transcript changed after it was made. Open the recording in"
                    " the editor and click Re-translate."
                )
            else:
                active = {
                    "language": head.target_language,
                    "label": language_label(head.target_language),
                    "texts": texts,
                    "model": head.model,
                    "completed_at": head.completed_at,
                    "source_language": head.source_language,
                }
    return {
        "views": views,
        "active": active,
        "note": note,
        # Fresh generations only — the export menu's translated links (a stale
        # generation gets NO link; its export would 409).
        "fresh": [{"code": v["code"], "label": v["label"]} for v in views if not v["stale"]],
    }


# Why a line kept its words (#758), in the operator's terms.
_CLEANUP_REASON_LABELS = {
    "not_deletion": "reworded, not only shortened",
    "protected": "would remove a number, a negation or a name",
    "whole_line": "would remove the whole line",
    "unanchored": "no word timings to anchor the change",
    "malformed": "no usable reply from the model",
}


def _sentence(message: str) -> str:
    """A job-layer refusal (lowercase clause) as a sentence for the page."""
    return message[:1].upper() + message[1:]


def _cleanup_status(
    session: Session, settings: Settings, run: PipelineRun, error: str | None = None
) -> dict[str, Any]:
    """The Cleaned page's status block (#758): the job, the gates and the D6
    language state. Small on purpose: it is the polling target."""
    job = active_or_last_cleanup_job(session, run.id)
    job_active = job is not None and cleanup_job_active(job)
    gates_open = cleanup_gates_open(settings, get_app_settings(session))
    refusal = language_refusal(run.detected_language)
    return {
        "run_id": run.id,
        "job": job,
        "job_active": job_active,
        "last_job": (
            job
            if job is not None and not job_active and job.status != CleanupJobStatus.SUCCEEDED.value
            else None
        ),
        "gates_open": gates_open,
        "language_refusal": _sentence(refusal) if refusal else None,
        "language_unverified": normalized_language(run.detected_language) is None,
        "can_generate": gates_open and refusal is None and not job_active,
        "has_cleanup": has_cleanup(session, run.id),
        "error": error,
    }


def _cleanup_head(session: Session, run_id: uuid.UUID) -> dict[str, Any] | None:
    """The current generation drawn as a diff, with its counts, provenance
    and freshness. Freshness is the export's rule: the stored source hash
    against the live one, failing closed to stale when the source is
    unreadable."""
    head = current_cleanup(session, run_id)
    if head is None:
        return None
    source_problem: str | None = None
    try:
        current_hash: str | None = translation_source_hash(
            load_translation_source(session, run_id)
        )
    except TranslationError as exc:
        current_hash = None
        source_problem = str(exc)
    fillers = head.config.get("filler_list") or {}
    return {
        "cleanup": head,
        "stale": head.source_content_hash != current_hash,
        "source_problem": source_problem,
        "lines": [
            {
                "parts": cleanup_diff(line),
                "outcome": line["outcome"],
                "reason": (
                    _CLEANUP_REASON_LABELS[line["reason"]] if line["reason"] else None
                ),
            }
            for line in head.lines
        ],
        "rejected": [
            (_CLEANUP_REASON_LABELS[reason], head.counts["rejected"][reason])
            for reason in REJECT_REASONS
            if head.counts["rejected"].get(reason)
        ],
        "prompt_version": head.config.get("prompt_version"),
        "filler_words": list(fillers.get("words", [])),
        "filler_phrases": list(fillers.get("phrases", [])),
    }


def _cleanup_page(
    request: Request,
    session: Session,
    run: PipelineRun,
    *,
    error: str | None = None,
    status_code: int = 200,
) -> Response:
    secret = request.app.state.csrf_secret
    return templates.TemplateResponse(
        request,
        "legacy_runs/cleanup.html",
        {
            "request": request,
            "run": run,
            "status": _cleanup_status(session, request.app.state.settings, run, error),
            "head": _cleanup_head(session, run.id),
            "csrf_cleanup_generate": mint_csrf_token(secret, CSRF_CLEANUP_GENERATE),
            "csrf_cleanup_cancel": mint_csrf_token(secret, CSRF_CLEANUP_CANCEL),
            "active_nav": "runs",
        },
        status_code=status_code,
    )


def _peaks_cache_trusted(
    session: Session, run_id: uuid.UUID, media_root: Path, cached: CachedPeaks
) -> bool:
    """Whether a cached envelope may be served for this run.

    Fail-closed: trusted ONLY when the WAV is formally reclaimed (nothing left
    to verify against — the static waveform is honest derived evidence) OR the
    live WAV's fstat fingerprint still matches what the peaks were computed
    from. Any other live-media state — no resolvable preprocessed row, a stat
    failure, a malformed stored fingerprint — is untrusted, so the route falls
    through to ``resolve_servable_media`` and answers the honest 404/410 (or
    recomputes) rather than serving unverified bytes.
    """
    if run_intermediate_reclaimed_at(session, run_id) is not None:
        return True
    try:
        wav_path = normalized_audio_path(session, run_id, media_root)
    except StageDataError:
        return False
    live = SourceFingerprint.of_path(wav_path)
    return live is not None and live == cached.source_fingerprint


def _peaks_cache_response(request: Request, body: bytes, artifact_id: uuid.UUID) -> Response:
    """Serve the cached envelope with real conditional-GET semantics.

    The artifact row UUID is a valid strong ETag because a row's bytes are
    immutable once published — every refresh (re-prepare, stale-fingerprint
    recompute) mints a new row or rewrites meta+file together before this is
    called. ``no-cache`` forces revalidation, so a requeued run can never show
    a stale waveform from the browser cache; the 304 makes that revalidation
    cost one conditional GET.

    ``If-None-Match`` uses the weak comparison RFC 9110 §13.1.2 mandates, so a
    ``W/"<uuid>"`` validator from an intermediary still matches our strong tag.
    """
    etag = f'"{artifact_id}"'
    headers = {"ETag": etag, "Cache-Control": "private, no-cache"}
    if_none_match = request.headers.get("if-none-match")
    if if_none_match is not None:
        # Strip an optional weak-validator prefix before comparing (weak match).
        candidates = {
            v.strip()[2:] if v.strip().startswith("W/") else v.strip()
            for v in if_none_match.split(",")
        }
        if "*" in candidates or etag in candidates:
            return Response(status_code=304, headers=headers)
    return Response(content=body, media_type="application/json", headers=headers)


def _stream_file(fh: BinaryIO, start: int, length: int) -> Iterator[bytes]:
    """Stream from the gate-validated descriptor — never reopen by path."""
    remaining = length
    with fh:
        fh.seek(start)
        while remaining > 0:
            chunk = fh.read(min(_MEDIA_CHUNK_BYTES, remaining))
            if not chunk:
                return  # file shrank mid-stream; truncate rather than hang
            remaining -= len(chunk)
            yield chunk


def _stage_progress_for(
    items: Sequence[RunListItem], dashboard: PipelineDashboardState | None, now: datetime
) -> dict[uuid.UUID, RunStageProgress]:
    """Estimate current stages identically for the page and live-row fragment."""
    stage_progress: dict[uuid.UUID, RunStageProgress] = {}
    if dashboard is not None:
        progress_by_stage = {stage.stage: stage for stage in dashboard.stages}
        for item in items:
            if item.status != RunStatus.RUNNING.value or item.current_stage is None:
                continue
            stage_state = progress_by_stage.get(item.current_stage)
            progress = estimate_run_stage_progress(
                item.current_stage,
                item.stage_started_at,
                stage_state.avg_seconds if stage_state is not None else None,
                now,
                using_heuristic=(stage_state.using_heuristic if stage_state is not None else False),
            )
            if progress is not None:
                stage_progress[item.run_id] = progress
    return stage_progress


def _degraded_with_gpu_sharing(
    session: Session, settings: Settings, snapshot: ResourceSnapshot
) -> tuple[GpuSharingState | None, dict[str, str], frozenset[str]]:
    """GPU-sharing state (None when off, with no phase query), the strip's
    degraded stages, and the services GPU sharing stopped on purpose (#748).

    A service counts as stopped on purpose only when the stored phase is present
    and fresh and the service did not answer at all; anything else keeps its
    "is down" reason. One primary-key read; no lane counts.
    """
    from voxint.api.routers.jobs import expected_stop_services

    state = read_gpu_sharing_state(session, settings)
    reason = state.stage_reason if state is not None else None
    expected = expected_stop_services(snapshot, state)
    degraded = degraded_stages(
        ((service.name, service.up) for service in snapshot.services),
        expected_stop_reason=reason,
        expected_stop_services=expected,
    )
    return state, degraded, expected


def _gpu_waiting(dashboard: PipelineDashboardState) -> int:
    """Queued GPU-lane runs, from counts the dashboard already holds."""
    gpu_stages = {stage.value for stage in GPU_SEGMENT}
    return sum(s.queued for s in dashboard.stages if s.stage in gpu_stages)


@core_router.get("/runs")
def runs(
    request: Request,
    operator: OperatorDep,
    session: SessionDep,
    view: str | None = None,
    status: str | None = None,
    review: str | None = None,
    cursor: str | None = None,
    q: str | None = None,
    speaker: str | None = None,
    source: str | None = None,
    created_from: str | None = None,
    created_to: str | None = None,
    language: str | None = None,
    archived: str | None = None,
) -> Response:
    from voxint.api.jobs_query import recent_aux_jobs
    from voxint.api.routers.jobs import (
        AiCleanupState,
        _detect_degraded,
        _pipeline_summary,
        ai_cleanup_state,
    )

    settings: Settings = request.app.state.settings
    # Effective (row-over-env) enablement, the same source every LLM gate uses,
    # so the page never warns about a feature the operator switched off.
    _app_row = get_app_settings(session)
    ai_cleanup = ai_cleanup_state(
        enabled=resolve_effective_llm_enabled(_app_row, settings),
        has_model=llm_bundled_active(_app_row, settings) or byo_llm_configured(_app_row, settings),
        budget_ok=llm_budget_fits_stage_lease(settings),
    )
    # ?archived=1 flips to the archived-only view (issue #5); anything else
    # (absent / "0" / blank) is the default listing that hides archived runs.
    show_archived = archived == "1"
    try:
        active_view = LifecycleView(view or LifecycleView.ALL.value)
        status_filter = parse_status_filter(status)
        review_filter = parse_review_filter(review)
        search_filters = parse_search_filters(
            q=q,
            speaker=speaker,
            source=source,
            created_from=created_from,
            created_to=created_to,
            language=language,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    parsed_cursor: Cursor | None = None
    # A blank cursor means "start at page 1", mirroring blank status/review
    # meaning "all"; only a non-empty but malformed token is a 400.
    if cursor:
        try:
            parsed_cursor = Cursor.decode(cursor)
        except InvalidCursorError as exc:
            raise HTTPException(status_code=400, detail="invalid cursor") from exc
    page = list_runs(
        session,
        lifecycle=active_view,
        status=status_filter,
        review=review_filter,
        cursor=parsed_cursor,
        page_size=settings.runs_page_size,
        filters=search_filters,
        archived=show_archived,
        gates=gates_from_settings(settings),
    )
    next_url = (
        runs_url(
            lifecycle=active_view,
            status=status_filter,
            review=review_filter,
            filters=search_filters,
            archived=show_archived,
            cursor=page.next_cursor,
        )
        if page.next_cursor
        else None
    )
    grouped_items = group_failed_runs(page.items) if active_view is LifecycleView.FAILED else None
    _queue_paused = is_queue_paused(session)
    _now = datetime.now(UTC)
    # Degraded stage cells read the cached resource snapshot (short-TTL,
    # single-flight); never a fresh probe on the page or the strip poll.
    snapshot = collect_resource_status_or_empty(settings)
    gpu_state, degraded, expected_stops = _degraded_with_gpu_sharing(session, settings, snapshot)
    dashboard = (
        pipeline_dashboard_state(
            session, _now, settings.compute_tier, _queue_paused, degraded=degraded
        )
        if not show_archived
        else None
    )
    gpu_sharing: GpuSharingView | None = None
    if gpu_state is not None:
        gpu_sharing = build_view(
            gpu_state,
            _gpu_waiting(dashboard) if dashboard is not None else gpu_lane_demand(session),
            post_lane_queued(session) + queued_llm_jobs(session)
            if not gpu_state.post_ready
            else 0,
        )
        if dashboard is not None:
            dashboard = replace(dashboard, gpu_sharing_note=gpu_sharing.note)
    gpu_note = gpu_sharing.note if gpu_sharing is not None else None
    stage_progress = _stage_progress_for(page.items, dashboard, _now)
    live_ids = (
        _run_ids_with_status(page.items, _LIVE_STATUSES)[:RUNS_LIVE_ROWS_MAX]
        if grouped_items is None and not show_archived
        else []
    )
    return templates.TemplateResponse(
        request,
        "legacy_runs/runs.html",
        {
            "request": request,
            "page": page,
            "dashboard": dashboard,
            "stage_progress": stage_progress,
            "live_ids": live_ids,
            "poll_seconds": _poll_seconds(page.items, live_ids),
            "grouped_items": grouped_items,
            "active_view": active_view,
            "view_tabs": tuple(
                (
                    lv,
                    label,
                    runs_url(
                        lifecycle=lv,
                        status=status_filter,
                        review=review_filter,
                        filters=search_filters,
                        archived=show_archived,
                    ),
                )
                for lv, label in (
                    (LifecycleView.NEEDS_ATTENTION, "Needs attention"),
                    (LifecycleView.ACTIVE, "Active"),
                    (LifecycleView.FAILED, "Failed"),
                    (LifecycleView.ALL, "All"),
                )
            ),
            "status": status_filter,
            "review": review_filter,
            "statuses": list(RunStatus),
            "reviews": list(ReviewFilter),
            "filters": search_filters,
            "show_archived": show_archived,
            # Toggle target: the same listing in the opposite archive view,
            # preserving the active status/review/search facets.
            "archived_toggle_url": runs_url(
                lifecycle=active_view,
                status=status_filter,
                review=review_filter,
                filters=search_filters,
                archived=not show_archived,
            ),
            "facet_speakers": searchable_speakers(session),
            "facet_languages": searchable_languages(
                session,
                archived=show_archived,
                include=search_filters.language,
            ),
            "LifecycleView": LifecycleView,
            # Rows name who holds a recording open only with several operators.
            "multi_user": settings.voxint_multi_user,
            "clear_url": runs_url(lifecycle=active_view, archived=show_archived),
            "pipeline_summary": _pipeline_summary(
                run_status_counts(session),
                queue_paused=_queue_paused,
                gpu_sharing_note=gpu_note,
            ),
            "degraded": _detect_degraded(
                ((service.name, service.up) for service in snapshot.services),
                ai_cleanup=ai_cleanup,
                expected_stop_services=expected_stops,
            ),
            "ai_cleanup_off": ai_cleanup is AiCleanupState.OFF,
            "settings_ai_url": str(request.url_for("settings_ai")),
            "gpu_sharing": gpu_sharing,
            "aux_jobs": recent_aux_jobs(session),
            "settings_status_url": str(request.url_for("settings_status")),
            "next_url": next_url,
            "csrf_bulk_retry": (
                mint_csrf_token(request.app.state.csrf_secret, CSRF_BULK_RETRY)
                if grouped_items is not None
                else None
            ),
            "csrf_requeue": mint_csrf_token(request.app.state.csrf_secret, CSRF_REQUEUE),
            "queue_paused": _queue_paused,
            "csrf_queue_pause": mint_csrf_token(request.app.state.csrf_secret, CSRF_QUEUE_PAUSE),
            "csrf_queue_resume": mint_csrf_token(request.app.state.csrf_secret, CSRF_QUEUE_RESUME),
            # Injected clock for the relative-age render (format_age(now=…)).
            "now": _now,
            "active_nav": "runs",
        },
    )


@core_router.get("/search")
def search(
    request: Request,
    operator: OperatorDep,
    q: str | None = None,
) -> Response:
    # Redirect to /explore (#331). The corpus Explore page subsumes the old
    # semantic search surface; preserve the query parameter for continuity.
    from urllib.parse import urlencode

    target = "/explore"
    if q:
        target = f"/explore?{urlencode({'q': q})}"
    return RedirectResponse(target, status_code=302)


@core_router.get("/runs/progress-strip")
def runs_progress_strip(
    request: Request,
    operator: OperatorDep,
    session: SessionDep,
) -> Response:
    """htmx-polled pipeline progress strip fragment (#423)."""
    settings: Settings = request.app.state.settings
    now = datetime.now(UTC)
    _queue_paused = is_queue_paused(session)
    snapshot = collect_resource_status_or_empty(settings)
    gpu_state, degraded, _ = _degraded_with_gpu_sharing(session, settings, snapshot)
    dashboard = pipeline_dashboard_state(
        session, now, settings.compute_tier, _queue_paused, degraded=degraded
    )
    if gpu_state is not None:
        # The waiting count comes from the dashboard's own stage counts: the
        # 15 s poll adds no lane-demand query.
        note = build_view(gpu_state, _gpu_waiting(dashboard)).note
        dashboard = replace(dashboard, gpu_sharing_note=note)
    response = templates.TemplateResponse(
        request,
        "legacy_runs/_progress_strip.html",
        {"request": request, "dashboard": dashboard},
    )
    response.headers["Cache-Control"] = "no-store"
    return response


@core_router.get("/runs/live-rows")
def runs_live_rows(
    request: Request,
    operator: OperatorDep,
    session: SessionDep,
    ids: str | None = None,
) -> Response:
    """htmx-polled live rows fragment (#496).

    ``ids`` is the comma-separated set of run ids the page is tracking. The
    response is the re-rendered poller (still polling only while some of them
    are queued or running) followed by one out-of-band row per run that still
    exists, so a run that finished since the last tick is rendered once more in
    its terminal form and then dropped from the tracked set.
    """
    run_ids: list[uuid.UUID] = []
    if ids:
        raw_ids = ids.split(",")
        if len(raw_ids) > RUNS_LIVE_ROWS_MAX:
            raise HTTPException(status_code=400, detail="too many run ids")
        try:
            for raw in raw_ids:
                parsed = uuid.UUID(raw)
                if str(parsed) != raw:
                    raise ValueError("non-canonical UUID")
                if parsed not in run_ids:
                    run_ids.append(parsed)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="invalid run id") from exc
    now = datetime.now(UTC)
    items: list[RunListItem] = []
    dashboard = None
    if run_ids:
        settings: Settings = request.app.state.settings
        items = list_runs(
            session,
            run_ids=run_ids,
            status=None,
            review=None,
            lifecycle=None,
            cursor=None,
            page_size=len(run_ids),
            archived=False,
            gates=gates_from_settings(settings),
        ).items
    # The dashboard read model only feeds the stage chip, so a queued-only or
    # all-terminal tick skips it (the strip polls it on its own schedule).
    if any(item.status == RunStatus.RUNNING.value for item in items):
        snapshot = collect_resource_status_or_empty(settings)
        _, degraded, _ = _degraded_with_gpu_sharing(session, settings, snapshot)
        dashboard = pipeline_dashboard_state(
            session, now, settings.compute_tier, is_queue_paused(session), degraded=degraded
        )
    live_ids = _run_ids_with_status(items, _LIVE_STATUSES)
    response = templates.TemplateResponse(
        request,
        "legacy_runs/_live_rows.html",
        {
            "request": request,
            "items": items,
            "stage_progress": _stage_progress_for(items, dashboard, now),
            "live_ids": live_ids,
            "poll_seconds": _poll_seconds(items, live_ids),
            "now": now,
            "csrf_requeue": mint_csrf_token(request.app.state.csrf_secret, CSRF_REQUEUE),
            "finished_ids": _run_ids_with_status(items, _FINISHED_STATUSES),
            "multi_user": request.app.state.settings.voxint_multi_user,
        },
    )
    response.headers["Cache-Control"] = "no-store"
    return response


def run_finished_at(run: PipelineRun, stage_runs: list[StageRun]) -> datetime | None:
    """When a completed run's last stage attempt finished; ``None`` otherwise.

    Only a completed run gets a finish time: a failed or cancelled run did not
    finish, and its latest stage timestamp would not say when it stopped.
    ``None`` also covers a completed run with no recorded stage times (a seeded
    tutorial run), which the template renders as "not recorded".
    """
    if run.status != RunStatus.COMPLETED.value:
        return None
    finished = [s.finished_at for s in stage_runs if s.finished_at is not None]
    return max(finished) if finished else None


def build_run_detail_context(
    run_id: uuid.UUID,
    request: Request,
    session: Session,
    *,
    active_nav: str = "runs",
    tutorial: bool = True,
) -> dict[str, Any]:
    """Build the full ``/runs/{id}`` render context.

    ``active_nav`` selects the highlighted sidebar entry; ``tutorial`` gates the
    guided-tour banner.
    """
    run = _run_or_404(session, run_id)
    # The attempt ledger, chronological — matches `voxint status`.
    stage_runs = list(
        session.execute(
            select(StageRun).where(StageRun.pipeline_run_id == run_id).order_by(StageRun.started_at)
        ).scalars()
    )
    settings: Settings = request.app.state.settings
    # Present-only links, decided in Postgres (no filesystem on the read path).
    # Audio reuses the SAME exactly-one-artifact predicate /media serves through
    # (normalized_audio_path resolves iff there is exactly one preprocessed-audio
    # row), so the link never promises a page that would 404; a transcript link
    # needs only that TRANSCRIBE wrote at least one segment.
    try:
        normalized_audio_path(session, run_id, settings.media_root)
        audio_available = True
    except StageDataError:
        audio_available = False
    # GC (issue #15) may have reclaimed the normalized-audio intermediate.
    # The DB row survives, so normalized_audio_path still resolves — but the
    # file is gone. Suppress the dead audio link and show a reclaimed notice.
    media_reclaimed_at = run_intermediate_reclaimed_at(session, run_id)
    if media_reclaimed_at is not None:
        audio_available = False
    transcript_available = bool(
        session.scalar(select(exists().where(TranscriptSegment.pipeline_run_id == run_id)))
    )
    run_archived = run.archived_at is not None
    run_terminal = run.status in (
        RunStatus.COMPLETED.value,
        RunStatus.FAILED.value,
        RunStatus.CANCELLED.value,
    )
    # A trashed or purged recording's run cannot be restarted (#901): the
    # page says why and leaves the Restart form out.
    media_gone_state = media_gone(run.media_item)
    ri: RestartImpact | None = None
    review_lines = 0
    if run_terminal and not run_archived and media_gone_state is None:
        # One word-mark load serves the full-restart count and the #830
        # reviewed-lines count shared by the Diarize + embed and Enhance +
        # match rows (both clear and rewrite the clean-up text).
        marks = effective_marks(session, run.id)
        ri = restart_impact(session, run.id, marks=marks)
        review_lines = review_work_line_count(session, run.id, marks)
    context: dict[str, Any] = {
        "request": request,
        "run": run,
        "stage_runs": stage_runs,
        # When a completed run's last stage finished, for the Summary card. A
        # completed run has no current stage, so "Current stage" would only ever
        # read "Not started" there.
        "run_finished_at": run_finished_at(run, stage_runs),
        # Which model actually answered each stage, from that stage's
        # latest completed attempt (A1 provenance). "Not recorded" for
        # legacy runs stamped before this existed.
        "model_provenance": select_run_model_identity(stage_runs),
        # #769: the newest clean-up pass, when it left segments unprocessed.
        "enhancement": _incomplete_enhancement(session, run_id),
        "partial_enhance_attempts": _partial_enhance_attempts(stage_runs),
        # "Possible missed speech" (#837): the latest transcribe attempt's
        # check, None when it did not run (no vocabulary, older service).
        "missed_speech": run_missed_speech(session, run_id),
        # The frozen sidecar title (issue #104), shown as the run's
        # display name above the raw path. Tolerant read: None when the
        # run has no sidecar (or a tampered one).
        "sidecar_title": title_from_snapshot(run.sidecar),
        # Provenance for a URL run, reduced to a bare host — the raw
        # source_url (which can carry a signed token in its query) is
        # NEVER passed to the template; None for a local/uploaded run
        # renders as a neutral placeholder.
        "provenance": provenance_host(run.media_item.source_url),
        "audio_available": audio_available,
        "media_reclaimed_at": media_reclaimed_at,
        "transcript_available": transcript_available,
        # Read as a bare boolean (never echoed): a submit/requeue whose
        # enqueue was deferred by a broker outage redirects here with it.
        "enqueue_deferred": request.query_params.get("enqueue") == "deferred",
        # CSRF token for the requeue form (rendered only when FAILED).
        "csrf_requeue": mint_csrf_token(request.app.state.csrf_secret, CSRF_REQUEUE),
        "csrf_cancel": mint_csrf_token(request.app.state.csrf_secret, CSRF_CANCEL),
        "csrf_pause": mint_csrf_token(request.app.state.csrf_secret, CSRF_PAUSE),
        "csrf_resume": mint_csrf_token(request.app.state.csrf_secret, CSRF_RESUME),
        "csrf_restart": mint_csrf_token(request.app.state.csrf_secret, CSRF_RESTART),
        # Plain restart warnings (#872), shared with the restart errors and the CLI.
        "restart_void_text": restart_void_text,
        "restart_void_suffix": restart_void_suffix,
        "restart_label_risk_text": restart_label_risk_text,
        "restart_editorial_text": restart_editorial_loss_text,
        # Soft-archive + derived-media deletion (issue #5, slice 2). The
        # buttons render only for a terminal run; un-archive replaces
        # archive once the run carries a stamp.
        "run_archived": run_archived,
        "run_terminal": run_terminal,
        "media_gone": media_gone_state,
        "media_gone_text": (
            media_gone_text(media_gone_state) if media_gone_state is not None else None
        ),
        "restart_impact": ri,
        "restart_stages": (restart_stage_profiles(ri, review_lines=review_lines) if ri else None),
        "review_lines_text": review_lines_rewritten_text,
        "csrf_run_archive": mint_csrf_token(request.app.state.csrf_secret, CSRF_RUN_ARCHIVE),
        "csrf_run_unarchive": mint_csrf_token(request.app.state.csrf_secret, CSRF_RUN_UNARCHIVE),
        "csrf_run_media_delete": mint_csrf_token(
            request.app.state.csrf_secret, CSRF_RUN_MEDIA_DELETE
        ),
        # Post-redirect banner after a derived-media deletion (PRG): the
        # non-negative counts are read as bare ints, never echoed as text.
        "media_delete_result": _media_delete_banner(request),
        # Acquisition context (issue #36): the write-once snapshot, or
        # None for uploads / pre-capture URL runs. Scraped metadata and
        # the operator's own notes render in separate sections.
        "source_metadata": run.media_item.source_metadata,
        # Some callers suppress the guided-tour banner explicitly.
        "tutorial": (
            _tutorial_banner(request, session, page=TutorialPage.RUN_DETAIL, run_id=run_id)
            if tutorial
            else None
        ),
        "active_nav": active_nav,
        # The tutorial sample's language is set, not detected (#880).
        "language_set_for_sample": language_set_for_sample(session, run),
        # Plugin run-detail panels (issue #138): each active plugin's
        # fragments, ordered by (slot, order), rendered by the panel loop
        # in run_detail.html. Empty registry => () => nothing rendered.
        "plugin_run_detail_panels": request.app.state.plugins.run_detail_panels(),
        # Plugin CSRF token (issue #138): shared by every plugin's mutating
        # route on the run-detail page (score buttons, etc.).
        "csrf_plugin": mint_csrf_token(request.app.state.csrf_secret, CSRF_PLUGIN),
    }
    # Plugin run-detail context (#145): each active plugin contributes its own
    # template variables. Empty registry => no iterations => context unchanged.
    registry: PluginRegistry = request.app.state.plugins
    for plugin in registry.plugins:
        context.update(plugin.run_detail_context(run_id, session, settings))
    return context


def _incomplete_enhancement(session: Session, run_id: uuid.UUID) -> EnhancementOutcome | None:
    outcome = enhancement_summary(session, run_id)
    return outcome if outcome is not None and not outcome.complete else None


def _partial_enhance_attempts(stage_runs: Sequence[StageRun]) -> frozenset[uuid.UUID]:
    """Completed enhance_match attempts whose clean-up left segments unprocessed."""
    partial: set[uuid.UUID] = set()
    for attempt in stage_runs:
        if attempt.stage != Stage.ENHANCE_MATCH.value or not isinstance(attempt.metrics, dict):
            continue
        outcome = EnhancementOutcome.from_metrics(attempt.metrics.get(ENHANCEMENT_METRICS_KEY))
        if outcome is not None and not outcome.complete:
            partial.add(attempt.id)
    return frozenset(partial)


@core_router.get("/runs/{run_id}", name="run_detail")
def run_detail(
    run_id: uuid.UUID, request: Request, operator: OperatorDep, session: SessionDep
) -> Response:
    # A pre-#833 tour link (`?tutorial=run`, the old first step) goes to the
    # tour's start in the editor while the tour is live, never to its last step.
    legacy = legacy_start_redirect(request, session, run_id)
    if legacy is not None:
        return RedirectResponse(legacy, status_code=303)
    # A trashed or purged recording's run shows the editor's gone page and
    # nothing of the run (#901).
    run = _run_or_404(session, run_id)
    gone = media_gone(run.media_item)
    if gone is not None:
        return templates.TemplateResponse(
            request,
            "editor/gone.html",
            {
                "request": request,
                "media_label": friendly_media_label(None, run.media_item.source_path),
                "gone": gone,
                "active_nav": "runs",
            },
            status_code=410 if gone == "purged" else 200,
        )
    return templates.TemplateResponse(
        request,
        "legacy_runs/run_detail.html",
        build_run_detail_context(run_id, request, session),
    )


def read_filter_note(
    *, drop_fillers: bool, drop_repeats: bool, fillers_removed: int, repeats_removed: int,
    omitted: int = 0, kept: int = 0,
) -> str | None:
    """Describe active reading filters using word counts, including zero."""
    parts = [
        f"{count if count else 'no'} {name} {'word' if count == 1 else 'words'}"
        for active, count, name in (
            (drop_fillers, fillers_removed, "filler"),
            (drop_repeats, repeats_removed, "repeated"),
        )
        if active
    ]
    # #880: the Omit marks apply with the filters off too, so the note may
    # start with them.
    sentences = [f"Left out {' and '.join(parts)}."] if parts else []
    if omitted:
        sentences.append(f"Words you left out: {omitted}.")
    if kept:
        sentences.append(f"Fillers you kept: {kept}.")
    return " ".join([*sentences, "The saved transcript is unchanged."]) if sentences else None


@core_router.get("/runs/{run_id}/transcript")
def run_transcript(
    run_id: uuid.UUID,
    request: Request,
    operator: OperatorDep,
    session: SessionDep,
    text: str | None = None,
    read: bool = False,
    timestamps: bool = True,
    translation: str | None = None,
    fillers: str | None = None,
    repeats: str | None = None,
) -> Response:
    run = _run_or_404(session, run_id)
    if not read:
        # Issue #158: the interactive transcript stepper is retired; redirect
        # to the media editor. The read-mode shareable view is preserved.
        from urllib.parse import urlencode

        params: dict[str, str] = {}
        for k in ("t", "token", "tutorial"):
            v = request.query_params.get(k)
            if v:
                params[k] = v
        target = f"/media/{run.media_item_id}/editor?run={run_id}"
        if params:
            target = f"{target}&{urlencode(params)}"
        return RedirectResponse(target, status_code=302)
    try:
        variant = parse_transcript_text(text)
        drop_fillers = parse_filter_value("fillers", fillers)
        drop_repeats = parse_filter_value("repeats", repeats)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    settings: Settings = request.app.state.settings
    if read:
        # Read mode (issues #65, #741): the same paragraphs as the Markdown
        # export, from the word-level turn projection, rendered server-side.
        # Grouping, clocks and minute markers are decided in Python; the
        # template only lays out rows, and Jinja autoescape keeps hostile
        # transcript text literal. One attribution walk: the segment-level
        # lines are not loaded here.
        try:
            filler_list = (
                resolve_run_filler_list(session, run_id, settings)
                if drop_fillers
                else None
            )
        except FillerListError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        try:
            # One walk serves the page and the download menu: speaker
            # attribution is read from the corrected turns the downloads print.
            states, spans, emissions = load_turn_inputs(session, run_id)
            turns = project_turns(emissions, spans, states, text=variant)
            corrected_turns = (
                turns if variant is TranscriptText.CORRECTED
                else project_turns(emissions, spans, states, text=TranscriptText.CORRECTED)
            )
            # #880: the reviewed page always leaves out the words marked Omit,
            # as the reviewed downloads in its menu do. With the filler switch
            # on, the filler pass applies every mark (a Keep overrides the
            # list). Either way a mark the shown text cannot place is skipped,
            # as marks=apply skips it. The raw and enhanced pages show the
            # words as transcribed, so no mark applies there, as in their
            # downloads; their filler toggle still works on screen.
            reviewed = variant is TranscriptText.CORRECTED
            if filler_list is not None:
                filtered = apply_turn_filters(
                    turns, fillers=filler_list, drop_repeats=drop_repeats,
                    marks=marks_in_turns(turns, effective_marks(session, run_id))
                    if reviewed else None,
                )
            else:
                omits = marks_in_turns(turns, omit_marks(session, run_id)) if reviewed else {}
                filtered = apply_turn_filters(
                    turns, fillers=NO_FILLER_LIST if omits else None,
                    drop_repeats=drop_repeats, marks=omits or None,
                )
        except UnplaceableWordMarkError as exc:
            detail = str(WordMarkPlacementError(session, exc))
            raise HTTPException(status_code=409, detail=detail) from exc
        read_rows = [
            {
                "speaker": None if para.continuation else para.speaker,
                "clock": format_clock(para.start_seconds) if timestamps else None,
                "runs": [
                    {
                        "marker": (
                            format_clock(run.marker_seconds)
                            if timestamps and run.marker_seconds is not None else None
                        ),
                        "text": run.text,
                    }
                    for run in para.runs
                ],
            }
            for para in layout_turns(filtered.turns)
        ]
        return templates.TemplateResponse(
            request,
            "legacy_runs/transcript.html",
            {
                "request": request,
                "run": run,
                # The recording's name, as the Markdown export's title reads it.
                "recording_title": recording_name(run),
                "menu_facts": export_menu_facts(
                    session, run, emissions, corrected_turns, count_marks=True,
                ),
                "lines": None,
                "read": True,
                "read_rows": read_rows,
                "read_timestamps": timestamps,
                "custom_fillers": (
                    drop_fillers and filler_list is not None
                    and filler_list.preset_version is not None and not filler_list.is_default
                ),
                # #756: a language with no preset says so in place of the list link.
                "filler_language_note": (
                    filler_list.no_preset_note if filler_list is not None else None
                ),
                "drop_fillers": drop_fillers,
                "drop_repeats": drop_repeats,
                "fillers_removed": filtered.fillers_removed,
                "repeats_removed": filtered.repeats_removed,
                "omitted": filtered.omitted, "kept": filtered.kept,
                "all_filtered": (
                    not read_rows
                    and filtered.fillers_removed + filtered.repeats_removed + filtered.omitted > 0
                ),
                "filter_note": read_filter_note(
                    drop_fillers=drop_fillers, drop_repeats=drop_repeats,
                    fillers_removed=filtered.fillers_removed,
                    repeats_removed=filtered.repeats_removed,
                    omitted=filtered.omitted, kept=filtered.kept,
                ),
                "text": variant,
                "variants": list(TranscriptText),
                # Reading view stays original-language (no interleave), but
                # the export menu still lists fresh translated downloads.
                # The line count only matters for an interleaved translation,
                # which the reading view never shows.
                "translation_ctx": _transcript_translation_context(
                    session, run_id, variant, 0, None
                ),
                "cleanup_offered": cleanup_offered(session, settings, run_id),
                "active_nav": "media",
            },
        )
    # Compute once, reuse for both the server-rendered fallback (`lines`) and
    # the island props (avoids a double query). The transcript-player island
    # (issue #48) reuses the already-auth-gated, Range-capable GET /media
    # for its <audio src>; no new backend route.
    lines = attributed_transcript(session, run_id, text=variant)
    # Fail-closed seek gating (issue #55): the island only offers per-line
    # playback when GET /media would truly serve and the timeline is sound.
    capability = playback_capability(session, run, settings, _get_media_gate(request))
    # Per-speaker identity color (issue #50): derive the palette from the run's
    # canonical label universe (turns and segments) — the SAME universe the
    # workbench card uses — so a label's color agrees across both surfaces and
    # the JS-off fallback matches the hydrated island. The union also colors a
    # transcript-only label (a segment whose label has no turn). Two cheap
    # DISTINCT queries, kept explicit so the shared universe is provable here.
    palette = speaker_palette(run_label_universe(session, run_id))
    island_props = _transcript_island_props(session, run_id, lines, palette, capability, settings)
    # Navigable outline (issue #87) pairs with the reviewed/corrected transcript,
    # like the interleaved translation view below: its quotes and summary/topics
    # are built from the corrected rendition (build_outline reads the effective
    # source), so on the raw/enhanced variants they could disagree with the
    # visible text WITHOUT assetStale firing — a silent honesty violation. Show it
    # only on the corrected variant (the review surface is always corrected); drop
    # it otherwise so both the island panel and the JS-off fallback hide.
    if variant is not TranscriptText.CORRECTED:
        island_props["outline"] = None
    # Interleaved translation view (issue #133): a fresh generation the
    # operator selected renders each translated line beneath its original —
    # in the island props AND the JS-off fallback, from the same texts.
    translation_ctx = _transcript_translation_context(
        session, run_id, variant, len(lines), translation
    )
    if translation_ctx["active"] is not None:
        island_props["translation"] = {
            "language": translation_ctx["active"]["language"],
            "label": translation_ctx["active"]["label"],
            "lines": translation_ctx["active"]["texts"],
        }
    return templates.TemplateResponse(
        request,
        "legacy_runs/transcript.html",
        {
            "request": request,
            "run": run,
            "recording_title": recording_name(run),
            "lines": lines,
            "read": False,
            "island_props": island_props,
            "palette": palette,
            "low_confidence_threshold": settings.review_low_confidence_threshold,
            "text": variant,
            "variants": list(TranscriptText),
            "translation_ctx": translation_ctx,
            "active_nav": "media",
        },
    )


# /review/{run_id}/transcript registers between core_router and actions_router
# (legacy_review.transcript_router, included in app.py's registration order).

_BULK_RETRY_MAX = 100


@actions_router.post("/runs/bulk-retry")
def bulk_retry(
    request: Request,
    operator: OperatorDep,
    session: SessionDep,
    item: Annotated[list[str] | None, Form()] = None,
    csrf_token: Annotated[str | None, Form()] = None,
) -> Response:
    """Bulk-retry a group of failed runs with per-item CAS safety."""
    _require_csrf(request, CSRF_BULK_RETRY, csrf_token)
    raw_items = item or []

    if not raw_items:
        raise HTTPException(status_code=400, detail="Select at least one run to retry.")
    if len(raw_items) > _BULK_RETRY_MAX:
        raise HTTPException(
            status_code=400,
            detail=(
                f"You selected {len(raw_items)} runs. You can retry up to"
                f" {_BULK_RETRY_MAX} at once."
            ),
        )

    seen: set[uuid.UUID] = set()
    pairs: list[tuple[uuid.UUID, int]] = []
    for entry in raw_items:
        raw_id, sep, raw_rev = entry.partition(":")
        if not sep:
            raise HTTPException(
                status_code=400,
                detail="Part of this form was not valid. Reload the page and try again.",
            )
        try:
            run_uuid = uuid.UUID(raw_id)
            revision = int(raw_rev)
            if revision < 0 or revision > 2_147_483_647:
                raise ValueError("revision out of range")
        except ValueError as exc:
            raise HTTPException(
                status_code=400,
                detail="Part of this form was not valid. Reload the page and try again.",
            ) from exc
        if run_uuid not in seen:
            seen.add(run_uuid)
            pairs.append((run_uuid, revision))

    _SKIP_REASONS: dict[type, str] = {
        RunNotFoundError: "run not found",
        RunArchivedError: "run is archived",
        RunMediaGoneError: "the recording is in the trash or was permanently deleted",
        RunNotFailedError: "run is not in a failed state",
        MissingStageError: "run has no failed stage to retry",
        StaleRevisionError: "run changed since this page loaded",
        InvalidTransitionError: "run is not in a retryable state",
    }

    results: list[dict[str, Any]] = []
    pending_publishes: list[tuple[uuid.UUID, Stage | None]] = []

    for run_id, expected_revision in pairs:
        run = session.get(PipelineRun, run_id)
        if run is None:
            results.append(
                {
                    "run_id": run_id,
                    "label": run_id.hex[:8],
                    "status": "skipped",
                    "reason": "run not found",
                }
            )
            continue
        try:
            failed_stage = Stage(run.current_stage) if run.current_stage else None
            source_path = run.media_item.source_path if run.media_item else ""
            label = friendly_media_label(title_from_snapshot(run.sidecar), source_path)
        except (ValueError, AttributeError):
            failed_stage = None
            label = run_id.hex[:8]
        try:
            with session.begin_nested():
                requeue_failed_run(session, run_id, expected_revision=expected_revision)
        except (
            RunNotFoundError,
            RunArchivedError,
            RunMediaGoneError,
            RunNotFailedError,
            MissingStageError,
            StaleRevisionError,
            InvalidTransitionError,
            IntegrityError,
        ) as exc:
            results.append(
                {
                    "run_id": run_id,
                    "label": label,
                    "status": "skipped",
                    "reason": _SKIP_REASONS.get(type(exc), "cannot requeue"),
                }
            )
            continue
        results.append(
            {
                "run_id": run_id,
                "label": label,
                "status": "requeued",
            }
        )
        pending_publishes.append((run_id, failed_stage))

    try:
        session.commit()
    except IntegrityError:
        session.rollback()
        return templates.TemplateResponse(
            request,
            "legacy_runs/bulk_retry_result.html",
            {
                "request": request,
                "active_nav": "runs",
                "results": [],
                "requeued": 0,
                "skipped": 0,
                "error": (
                    "Something changed while the runs were being retried. "
                    "Nothing was started; reload and try again."
                ),
                "any_deferred": False,
            },
            status_code=409,
        )

    for run_id, stage in pending_publishes:
        published = deps._publish_or_defer(run_id, stage=stage)
        for r in results:
            if r.get("run_id") == run_id and r["status"] == "requeued":
                r["published"] = published
                break

    requeued_count = sum(1 for r in results if r["status"] == "requeued")
    skipped_count = sum(1 for r in results if r["status"] == "skipped")

    return templates.TemplateResponse(
        request,
        "legacy_runs/bulk_retry_result.html",
        {
            "request": request,
            "active_nav": "runs",
            "results": results,
            "requeued": requeued_count,
            "skipped": skipped_count,
            "any_deferred": any(
                r["status"] == "requeued" and not r.get("published") for r in results
            ),
        },
    )


@actions_router.post("/queue/pause")
def queue_pause_route(
    request: Request,
    operator: OperatorDep,
    session: SessionDep,
    csrf_token: Annotated[str | None, Form()] = None,
) -> RedirectResponse:
    """Pause the global pipeline dispatch queue (#419)."""
    settings: Settings = request.app.state.settings
    _require_csrf(request, CSRF_QUEUE_PAUSE, csrf_token)
    set_queue_paused(session, True, llm_enabled_default=settings.llm_enabled)
    session.commit()
    return RedirectResponse("/runs", status_code=303)


@actions_router.post("/queue/resume")
def queue_resume_route(
    request: Request,
    operator: OperatorDep,
    session: SessionDep,
    csrf_token: Annotated[str | None, Form()] = None,
) -> RedirectResponse:
    """Resume the global pipeline dispatch queue and re-dispatch QUEUED runs (#419)."""
    from celery.exceptions import OperationalError

    from voxint.worker.tasks import pipeline_task_for_stage

    settings: Settings = request.app.state.settings
    _require_csrf(request, CSRF_QUEUE_RESUME, csrf_token)
    set_queue_paused(session, False, llm_enabled_default=settings.llm_enabled)
    session.commit()
    def publish(run_id: uuid.UUID, stage: Stage | None) -> bool:
        pipeline_task_for_stage(stage).apply_async((str(run_id),), ignore_result=True)
        return True

    try:
        redispatch_queued_runs(
            session,
            lanes=open_lanes(session, settings),
            limit=settings.recovery_publish_batch_size,
            publish=publish,
        )
    except OperationalError:
        logger.warning("queue resume: broker unavailable; remaining runs deferred to sweep")
    return RedirectResponse("/runs", status_code=303)


@actions_router.post("/runs/{run_id}/requeue")
def requeue_run(
    run_id: uuid.UUID,
    request: Request,
    operator: OperatorDep,
    session: SessionDep,
    revision: Annotated[int, Form()],
    csrf_token: Annotated[str | None, Form()] = None,
) -> RedirectResponse:
    _require_csrf(request, CSRF_REQUEUE, csrf_token)
    # An archived run is read-only — refuse before touching pipeline state so
    # a stale tab can't drive a hidden run live (issue #5).
    run = _run_or_404(session, run_id)
    _reject_if_archived(run)
    # Stable across this operation: FAILED -> QUEUED keeps the stage, and
    # QUEUED can leave only for RUNNING at that same stage or CANCELLED.
    failed_stage = Stage(run.current_stage) if run.current_stage else None
    # Exact-revision CAS from the form's hidden field: a stale browser tab
    # holding an older revision 409s rather than requeuing a run that already
    # moved on. FAILED-only, at the failed stage (the service enforces both).
    try:
        requeue_failed_run(session, run_id, expected_revision=revision)
    except RunNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (RunArchivedError, RunMediaGoneError, RunNotFailedError, MissingStageError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except (StaleRevisionError, InvalidTransitionError) as exc:
        # StaleRevisionError: the tab's revision lost the CAS.
        # InvalidTransitionError: defensive — this FAILED→QUEUED-same-stage
        # path cannot trip it, but the CAS contract permits it.
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    # Commit-before-publish, mirroring /media/submit: the durable QUEUED run must
    # exist before the enqueue, and a broker outage leaves it QUEUED for the
    # recovery sweep rather than failing the request.
    session.commit()
    return _run_redirect(run_id, published=deps._publish_or_defer(run_id, stage=failed_stage))


@actions_router.post("/runs/{run_id}/cancel")
def cancel_run_route(
    run_id: uuid.UUID,
    request: Request,
    operator: OperatorDep,
    session: SessionDep,
    revision: Annotated[int, Form()],
    csrf_token: Annotated[str | None, Form()] = None,
) -> RedirectResponse:
    """Cancel a live run (QUEUED / RUNNING / AWAITING_ADJUDICATION) — issue #5.

    Exact-revision CAS from the form's hidden field, mirroring /requeue: a
    stale tab holding an older revision 409s rather than cancelling a run
    that already moved on. Cancellation is pure DB state (the existing
    ``→ CANCELLED`` transition), so unlike /media/submit and /requeue there is
    NOTHING to publish — a worker mid-run observes the cancel at its next
    stage boundary (the currently executing stage body finishes first), and
    a QUEUED run simply never starts. Cancelling an already-cancelled run is
    an idempotent 303, not a 409 (a double-click is success)."""
    _require_csrf(request, CSRF_CANCEL, csrf_token)
    try:
        cancel_run(session, run_id, expected_revision=revision)
    except RunNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (RunNotCancellableError, StaleRevisionError, InvalidTransitionError) as exc:
        # RunNotCancellableError: a COMPLETED/FAILED run can't be cancelled.
        # StaleRevisionError: the tab's revision lost the CAS.
        # InvalidTransitionError: defensive — the cancellable-status guard
        # already excludes the states the CAS would reject, but the CAS
        # contract permits raising it.
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    # Pure DB state, no enqueue — commit and return to the run detail (PRG).
    session.commit()
    return RedirectResponse(f"/runs/{run_id}", status_code=303)


@actions_router.post("/runs/{run_id}/pause")
def pause_run_route(
    run_id: uuid.UUID,
    request: Request,
    operator: OperatorDep,
    session: SessionDep,
    revision: Annotated[int, Form()],
    csrf_token: Annotated[str | None, Form()] = None,
) -> RedirectResponse:
    """Pause a live run (QUEUED / RUNNING) — cooperative, at stage boundary."""
    _require_csrf(request, CSRF_PAUSE, csrf_token)
    try:
        pause_run(session, run_id, expected_revision=revision)
    except RunNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (RunNotPausableError, StaleRevisionError, InvalidTransitionError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    session.commit()
    return RedirectResponse(f"/runs/{run_id}", status_code=303)


@actions_router.post("/runs/{run_id}/resume")
def resume_run_route(
    run_id: uuid.UUID,
    request: Request,
    operator: OperatorDep,
    session: SessionDep,
    revision: Annotated[int, Form()],
    csrf_token: Annotated[str | None, Form()] = None,
) -> RedirectResponse:
    """Resume a PAUSED run — re-enqueues it for worker pickup."""
    _require_csrf(request, CSRF_RESUME, csrf_token)
    run = _run_or_404(session, run_id)
    _reject_if_archived(run)
    paused_stage = Stage(run.current_stage) if run.current_stage else None
    try:
        resume_run(session, run_id, expected_revision=revision)
    except RunNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (RunNotPausedError, RunArchivedError, StaleRevisionError, InvalidTransitionError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    session.commit()
    return _run_redirect(run_id, published=deps._publish_or_defer(run_id, stage=paused_stage))


@actions_router.post("/runs/{run_id}/restart")
def restart_run_route(
    run_id: uuid.UUID,
    request: Request,
    operator: OperatorDep,
    session: SessionDep,
    revision: Annotated[int, Form()],
    csrf_token: Annotated[str | None, Form()] = None,
    acknowledge_label_risk: Annotated[bool, Form()] = False,
    acknowledge_void: Annotated[bool, Form()] = False,
    acknowledge_editorial: Annotated[bool, Form()] = False,
    from_stage: Annotated[str | None, Form()] = None,
) -> RedirectResponse:
    """Restart a terminal run, optionally from a selected pipeline stage.

    When *from_stage* is omitted or empty, restarts from ACQUIRE (full restart).
    When set to a valid stage name (e.g. ``enhance_match``), restarts from that
    stage, keeping upstream outputs intact and eagerly deleting downstream
    outputs.

    Returns 409 when voiding is required and *acknowledge_void* is not set,
    when label-scope rulings exist and *acknowledge_label_risk* is not set, or
    when upstream prerequisites are missing.
    """
    _require_csrf(request, CSRF_RESTART, csrf_token)
    run = _run_or_404(session, run_id)
    _reject_if_archived(run)

    parsed_stage: Stage | None = None
    if from_stage:
        try:
            parsed_stage = Stage(from_stage)
        except ValueError:
            raise HTTPException(status_code=422, detail=f"unknown stage: {from_stage}") from None

    try:
        restart_run(
            session,
            run_id,
            from_stage=parsed_stage,
            expected_revision=revision,
            acknowledge_label_risk=acknowledge_label_risk,
            acknowledge_void=acknowledge_void,
            acknowledge_editorial=acknowledge_editorial,
        )
    except RunNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (
        RunMediaGoneError,
        RunRestartBlockedError,
        RunRestartEditorialLossError,
        RunRestartLabelRiskError,
        RunRestartVoidRequiredError,
        RestartPrerequisiteError,
        RestartSpeakersBusyError,
    ) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except (
        RunNotRestartableError,
        RunArchivedError,
        StaleRevisionError,
        InvalidTransitionError,
    ) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    session.commit()
    return _run_redirect(run_id, published=deps._publish_or_defer(run_id, stage=parsed_stage))


@actions_router.post("/runs/{run_id}/archive")
def archive_run_route(
    run_id: uuid.UUID,
    request: Request,
    operator: OperatorDep,
    session: SessionDep,
    csrf_token: Annotated[str | None, Form()] = None,
) -> RedirectResponse:
    """Soft-archive a terminal run — hide it from /runs and /review while
    keeping every row intact (issue #5). Last-write-wins operator-visibility
    metadata, so — unlike /requeue and /cancel — there is NO revision field
    and no CAS: a stale tab never 409s, and re-archiving is an idempotent
    303. Only terminal runs archive; a live run 409s (cancel it first)."""
    _require_csrf(request, CSRF_RUN_ARCHIVE, csrf_token)
    try:
        archive_run(session, run_id)
    except RunNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except RunNotArchivableError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    session.commit()
    return RedirectResponse(f"/runs/{run_id}", status_code=303)


@actions_router.post("/runs/{run_id}/unarchive")
def unarchive_run_route(
    run_id: uuid.UUID,
    request: Request,
    operator: OperatorDep,
    session: SessionDep,
    csrf_token: Annotated[str | None, Form()] = None,
) -> RedirectResponse:
    """Reverse an archive — the run reappears in /runs and /review. Always
    allowed and idempotent (un-archiving a non-archived run is a no-op 303).
    Last-write-wins, no CAS (issue #5)."""
    _require_csrf(request, CSRF_RUN_UNARCHIVE, csrf_token)
    try:
        unarchive_run(session, run_id)
    except RunNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    session.commit()
    return RedirectResponse(f"/runs/{run_id}", status_code=303)


@actions_router.post("/runs/{run_id}/media/delete")
def delete_run_media_route(
    run_id: uuid.UUID,
    request: Request,
    operator: OperatorDep,
    session: SessionDep,
    csrf_token: Annotated[str | None, Form()] = None,
) -> RedirectResponse:
    """Delete a terminal run's DERIVED audio files — the preprocessed wav and
    per-chunk files — and their rows (issue #5). Irreversible, but scoped:
    it NEVER touches the shared original source (that would orphan a sibling
    run) or the evidence ledger. Commit-before-side-effect: the row delete
    commits first, THEN the files are unlinked (a rolled-back request must
    not leave the DB pointing at a file already gone). A live run 409s."""
    _require_csrf(request, CSRF_RUN_MEDIA_DELETE, csrf_token)
    settings: Settings = request.app.state.settings
    try:
        plan = delete_run_derived_media(session, run_id, media_root=settings.media_root)
    except RunNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except RunMediaNotDeletableError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    session.commit()
    # Post-commit unlink (best-effort, idempotent): the rows are already gone,
    # so a partial filesystem failure is reported in the banner (the file stays
    # on disk for the operator to remove) and never fails the action.
    result = unlink_media_paths(plan.paths)
    params = urlencode(
        {
            "media": "deleted",
            "files": result.files_deleted,
            "missing": result.files_missing,
            "failed": result.files_failed,
        }
    )
    return RedirectResponse(f"/runs/{run_id}?{params}", status_code=303)


@actions_router.post("/runs/{run_id}/notes")
def save_operator_notes(
    run_id: uuid.UUID,
    request: Request,
    operator: OperatorDep,
    session: SessionDep,
    notes: Annotated[str, Form()] = "",
    csrf_token: Annotated[str | None, Form()] = None,
) -> RedirectResponse:
    """Save the run's operator notes (issue #36) — human context, stored
    apart from scraped source metadata and deliberately OUTSIDE the CAS
    revision: notes are operator prose, not pipeline state, so a plain
    last-write-wins update is the honest single-operator semantics (unlike
    /requeue, where a stale tab acting on pipeline state must 409)."""
    _require_csrf(request, CSRF_NOTES, csrf_token)
    run = _run_or_404(session, run_id)
    cleaned = notes.strip()
    if len(cleaned) > MAX_OPERATOR_NOTES_CHARS:
        raise HTTPException(
            status_code=422,
            detail=f"Notes can be at most {MAX_OPERATOR_NOTES_CHARS} characters.",
        )
    run.operator_notes = cleaned or None
    session.commit()
    return RedirectResponse(f"/media/{run.media_item_id}/editor?run={run_id}", status_code=303)


@actions_router.get("/runs/{run_id}/export.json")
def export_run_json(
    run_id: uuid.UUID,
    operator: OperatorDep,
    session: SessionDep,
    text: str | None = None,
) -> Response:
    """Run-level JSON export (issue #36): an object envelope carrying the
    run, its acquisition metadata snapshot, the operator notes, and the
    same segment objects as the pinned transcript export. A NEW endpoint on
    purpose — /review/{run_id}/export.json is a frozen bare-array contract
    consumed as-is, so context rides a versioned envelope here instead of a
    breaking shape change there."""
    run = _run_or_404(session, run_id)
    try:
        variant = parse_transcript_text(text)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    snapshot = run.media_item.source_metadata
    # Finding D4: the export's URL fields are reduced to host-only, matching
    # the run-detail UI's provenance_host policy — the full page/uploader/
    # channel URLs (and raw's webpage_url) are the acquisition surface the
    # operator should not re-share by handing off an export. Descriptive
    # metadata (title, uploader/channel names, tags, description) is the
    # operator's own data and stays. `raw` is already an allowlisted scalar
    # subset (no signed URLs), so only its known URL keys need reducing.
    source_metadata = (
        {
            "source_kind": snapshot.source_kind,
            "title": snapshot.title,
            "uploader": snapshot.uploader,
            "uploader_url": provenance_host(snapshot.uploader_url),
            "channel": snapshot.channel,
            "channel_url": provenance_host(snapshot.channel_url),
            "description": snapshot.description,
            "upload_date": (snapshot.upload_date.isoformat() if snapshot.upload_date else None),
            "duration_seconds": snapshot.duration_seconds,
            "tags": snapshot.tags,
            "canonical_url": provenance_host(snapshot.canonical_url),
            "extractor": snapshot.extractor,
            "extractor_version": snapshot.extractor_version,
            "raw": _export_raw_host_only(snapshot.raw),
            "raw_schema_version": snapshot.raw_schema_version,
            "acquired_at": snapshot.acquired_at.isoformat(),
        }
        if snapshot is not None
        else None
    )
    # Run-level assets (issue #41): latest successful asset per kind with
    # full provenance + freshness. An ADDITIVE key under schema_version 1
    # (nullable; absent kinds are simply missing) — failed/running attempts
    # are operational state and stay off the portable export.
    assets = latest_assets(session, run_id)
    current_hash: str | None = None
    # No transcript yet → staleness is simply unknown.
    with contextlib.suppress(RunAssetError):
        current_hash = source_content_hash(load_source(session, run_id))
    enrichment_assets = (
        {
            kind: {
                "payload": asset.payload,
                "payload_schema_version": asset.payload_schema_version,
                "producer": asset.producer,
                "producer_version": asset.producer_version,
                "model": asset.model,
                "generation": asset.generation,
                "source_content_hash": asset.source_content_hash,
                "stale": (
                    asset.source_content_hash != current_hash if current_hash is not None else None
                ),
                "machine_generated": True,
                "completed_at": asset.completed_at.isoformat(),
            }
            for kind, asset in sorted(assets.items())
        }
        if assets
        else None
    )
    envelope = {
        # v2 (finding D4): source_metadata URL fields are host-only. v1 emitted
        # full uploader/channel/canonical URLs and raw.webpage_url verbatim.
        "schema_version": 2,
        "run": {
            "id": str(run.id),
            "status": run.status,
            "created_at": run.created_at.isoformat(),
            "operator_notes": run.operator_notes,
        },
        "source_metadata": source_metadata,
        "segments": transcript_payload(export_lines(session, run_id, text=variant)),
        "enrichment_assets": enrichment_assets,
    }
    return Response(
        content=json.dumps(envelope, ensure_ascii=False, indent=2) + "\n",
        media_type=MEDIA_TYPES["json"],
    )


# ---- Prometheus metrics ----------------------------------------------------
# Read-only aggregate exposition on the *protected* router: Prometheus scrapes
# it with basic_auth, so the "everything but /healthz authenticates" invariant
# holds without a new flag or token path. The one windowed series
# (voxint_runs_created_24h) bakes its window into the metric name.


def _resource_snapshot(request: Request) -> ResourceSnapshot:
    """The cached hardware snapshot for a render, guarded to never raise.

    ``/metrics`` and the dashboard/resource pages read this cached value
    (never ``force``): a 15s poll across tabs shares one probe, and a probe
    failure degrades to an empty snapshot rather than breaking the page. The
    guard lives in :func:`collect_resource_status_or_empty` so the Runs page
    (#160) shares one never-raise contract with this one.
    """
    return collect_resource_status_or_empty(request.app.state.settings)


@dashboards_router.get("/metrics")
def metrics(request: Request, operator: OperatorDep, session: SessionDep) -> Response:
    now = datetime.now(UTC)
    stats = collect_stats(session, since=now - DEFAULT_WINDOW, now=now)
    # Append the hardware gauges from the same cached snapshot the dashboard
    # and resource page render, so a scrape and the UI cannot disagree.
    body = render_prometheus(stats) + render_resource_prometheus(_resource_snapshot(request))
    return Response(
        content=body,
        media_type="text/plain; version=0.0.4; charset=utf-8",
    )


# ---- Operator dashboard (issue #13) ----------------------------------------
# The dashboard folded into Home (Console 2.0 P1, #152): the task cards and
# stat figures live at / now, and the fuller hardware view is at /settings/status
# (Console 2.0 P6b, #161). The route remains as a permanent authenticated redirect
# so bookmarks and muscle memory keep working (REDIRECT_MAP row in the
# characterization contract).


@dashboards_router.get("/dashboard")
def dashboard(operator: OperatorDep) -> RedirectResponse:
    return RedirectResponse("/", status_code=303)


# ---- Hardware resource page (hardware-aware W3) -----------------------------
# The fuller live view (aggregated GPU card, per-service admission, curated
# warnings, and its 15s htmx self-poll) folded into /settings/status at Console
# 2.0 P6b (#161): the settings status sub-page renders the same snapshot fragment
# and answers HX-Request with the bare fragment, so the auto-refresh survives.
# The route remains as a permanent authenticated redirect so bookmarks, muscle
# memory, and an already-open Resources tab's in-flight poll keep working
# (REDIRECT_MAP row in the characterization contract).


@dashboards_router.get("/resources")
def resources(operator: OperatorDep) -> RedirectResponse:
    return RedirectResponse("/settings/status", status_code=303)


@tail_router.get("/runs/{run_id}/assets")
def run_assets_fragment(
    run_id: uuid.UUID, request: Request, operator: OperatorDep, session: SessionDep
) -> Response:
    _run_or_404(session, run_id)
    if _wants_island_json(request):
        assets = _run_assets_state(session, request.app.state.settings, run_id)
        return JSONResponse({
            "gatesOpen": assets["gates_open"],
            "sourceProblem": assets["source_problem"],
            "anyActive": assets["any_active"],
            "kinds": [
                {
                    "kind": entry["kind"],
                    "title": _ASSET_KIND_TITLES[entry["kind"]],
                    "hasAsset": entry["asset"] is not None,
                    "stale": entry["stale"],
                    "jobActive": entry["job_active"],
                    "jobId": str(entry["job"].id) if entry["job"] is not None else None,
                    "jobStatus": entry["job"].status if entry["job"] is not None else None,
                    "jobError": _finished_job_error(entry["job"], active=entry["job_active"]),
                }
                for entry in assets["kinds"]
            ],
        })
    return _run_assets_response(request, session, run_id)


@tail_router.post("/runs/{run_id}/assets/generate")
def run_assets_generate(
    run_id: uuid.UUID,
    request: Request,
    operator: OperatorDep,
    session: SessionDep,
    kind: Annotated[str | None, Form()] = None,
    csrf_token: Annotated[str | None, Form()] = None,
) -> Response:
    """Start generation jobs — one kind, or all three when none is named.

    Kinds with an active job are skipped (create_jobs maps the partial
    unique index to a per-kind skip), so "generate all" degrades per kind.
    Commit-before-publish like every enqueue."""
    _require_csrf(request, CSRF_ASSETS_GENERATE, csrf_token)
    _run_or_404(session, run_id)
    settings: Settings = request.app.state.settings

    def respond(error: str | None, *, started: bool, created: int = 0) -> Response:
        if _wants_island_json(request):
            return JSONResponse({"started": started, "error": error, "created": created})
        return _run_assets_response(request, session, run_id, error=error)

    if kind is None:
        kinds = tuple(RunAssetKind)
    else:
        try:
            kinds = (RunAssetKind(kind),)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=f"unknown asset kind {kind!r}") from exc
    try:
        created, _skipped = create_jobs(
            session, pipeline_run_id=run_id, kinds=kinds, settings=settings
        )
    except RunAssetJobError as exc:
        session.rollback()
        return respond(str(exc), started=False)
    job_ids = [job.id for job in created]
    session.commit()
    deferred = sum(1 for job_id in job_ids if not _publish_run_asset_job(job_id))
    # Honest UX: a broker outage leaves real QUEUED rows with no recovery
    # sweep — say so instead of rendering a silently-stuck spinner.
    notice = (
        "Voxint couldn't reach its job queue, so the queued jobs won't start."
        " Cancel them and try again once the job queue is running."
        if deferred
        else None
    )
    return respond(notice, started=True, created=len(created))


@tail_router.post("/runs/{run_id}/assets/{job_id}/cancel")
def run_assets_cancel(
    run_id: uuid.UUID,
    job_id: uuid.UUID,
    request: Request,
    operator: OperatorDep,
    session: SessionDep,
    csrf_token: Annotated[str | None, Form()] = None,
) -> Response:
    """Cancel: resolves a QUEUED job outright; a RUNNING one is re-checked
    after its LLM call, and a provably-dead one is force-cancelled."""
    _require_csrf(request, CSRF_ASSETS_CANCEL, csrf_token)
    _run_or_404(session, run_id)
    job = session.get(RunAssetJob, job_id)
    if job is None or job.pipeline_run_id != run_id:
        raise HTTPException(status_code=404, detail="no such asset job")
    request_asset_cancel(session, job_id)
    # Commit now so the executor's post-call check sees it immediately.
    session.commit()
    # A hidden recording's cancel answers without the panel's content (#901).
    if _wants_island_json(request) or run_media_gone(session, run_id) is not None:
        return JSONResponse({"cancelled": True})
    return _run_assets_response(request, session, run_id)


@tail_router.get("/runs/{run_id}/translation")
def run_translation_fragment(
    run_id: uuid.UUID, request: Request, operator: OperatorDep, session: SessionDep
) -> Response:
    _run_or_404(session, run_id)
    if _wants_island_json(request):
        state = _run_translation_state(session, request.app.state.settings, run_id)
        return JSONResponse({
            "active": state["job_active"],
            "hasTranslation": bool(state["translations"]),
            "activeJobId": (
                str(state["job"].id)
                if state["job"] is not None and state["job_active"]
                else None
            ),
            "jobStatus": state["job"].status if state["job"] is not None else None,
            "jobError": _finished_job_error(state["job"], active=state["job_active"]),
        })
    return _run_translation_response(request, session, run_id)


@tail_router.post("/runs/{run_id}/translation/generate")
def run_translation_generate(
    run_id: uuid.UUID,
    request: Request,
    operator: OperatorDep,
    session: SessionDep,
    target_language: Annotated[str | None, Form(max_length=64)] = None,
    csrf_token: Annotated[str | None, Form()] = None,
) -> Response:
    """Start one translation job for the run (#133).

    The form's language select defaults to the installation's preferred
    language; a per-run choice overrides it for this generation only.
    Same-language, no-transcript, and gates-off requests come back as
    plain-language card errors, not HTTP failures — the card is the
    operator's surface. The review stepper's Translate action (issue #133
    Slice B) asks for JSON instead (the island-json convention) and gets
    ``{started, error}`` — the same truthful outcomes, without parsing the
    card fragment. Commit-before-publish like every enqueue."""
    _require_csrf(request, CSRF_TRANSLATION_GENERATE, csrf_token)
    _run_or_404(session, run_id)
    settings: Settings = request.app.state.settings

    def respond(error: str | None, *, started: bool) -> Response:
        if _wants_island_json(request):
            return JSONResponse({"started": started, "error": error})
        return _run_translation_response(request, session, run_id, error=error)

    target = normalized_language(target_language)
    if target is None:
        target = normalized_language(
            resolve_effective_translation_target_language(get_app_settings(session), settings)
        )
    if target is None:
        return respond(
            "Pick a language to translate into, or set a preferred language"
            " in Settings → AI, under Translation.",
            started=False,
        )
    try:
        job, already_active = create_translation_job(
            session, pipeline_run_id=run_id, target_language=target, settings=settings
        )
    except TranslationJobError as exc:
        session.rollback()
        return respond(str(exc), started=False)
    if already_active or job is None:
        session.rollback()
        return respond("A translation is already in progress.", started=False)
    job_id = job.id
    session.commit()
    # Honest UX: a broker outage leaves a real QUEUED row with no recovery
    # sweep — say so instead of rendering a silently-stuck spinner.
    if _publish_translation_job(job_id):
        return respond(None, started=True)
    return respond(
        "Voxint couldn't reach its job queue, so the translation won't start."
        " Cancel it and try again once the job queue is running.",
        started=False,
    )


@tail_router.post("/runs/{run_id}/translation/{job_id}/cancel")
def run_translation_cancel(
    run_id: uuid.UUID,
    job_id: uuid.UUID,
    request: Request,
    operator: OperatorDep,
    session: SessionDep,
    csrf_token: Annotated[str | None, Form()] = None,
) -> Response:
    """Cancel: resolves a QUEUED job outright; a RUNNING one is re-checked
    between LLM batches, and a provably-dead one is force-cancelled."""
    _require_csrf(request, CSRF_TRANSLATION_CANCEL, csrf_token)
    _run_or_404(session, run_id)
    job = session.get(TranslationJob, job_id)
    if job is None or job.pipeline_run_id != run_id:
        raise HTTPException(status_code=404, detail="no such translation job")
    request_translation_cancel(session, job_id)
    # Commit now so the executor's post-call check sees it immediately.
    session.commit()
    # A hidden recording's cancel answers without the panel's content (#901).
    if _wants_island_json(request) or run_media_gone(session, run_id) is not None:
        return JSONResponse({"cancelled": True})
    return _run_translation_response(request, session, run_id)


@tail_router.get("/runs/{run_id}/cleanup")
def run_cleanup_page(
    run_id: uuid.UUID, request: Request, operator: OperatorDep, session: SessionDep
) -> Response:
    """The Cleaned page (#758 D4): the current generation as a diff against
    the reviewed text, its counts and provenance, Generate and Cancel, and
    the ``text=cleaned`` downloads while it is current."""
    return _cleanup_page(request, session, _run_or_404(session, run_id))


@tail_router.get("/runs/{run_id}/cleanup/status")
def run_cleanup_status(
    run_id: uuid.UUID, request: Request, operator: OperatorDep, session: SessionDep
) -> Response:
    """The polled status block. Once the job it was polling has ended, an htmx
    poll gets ``HX-Redirect`` to the page: a GET, so a page that was rendered
    from a refused Generate POST never reloads into a resubmission."""
    run = _run_or_404(session, run_id)
    secret = request.app.state.csrf_secret
    status = _cleanup_status(session, request.app.state.settings, run)
    response = templates.TemplateResponse(
        request,
        "legacy_runs/cleanup_status.html",
        {
            "request": request,
            "status": status,
            "csrf_cleanup_generate": mint_csrf_token(secret, CSRF_CLEANUP_GENERATE),
            "csrf_cleanup_cancel": mint_csrf_token(secret, CSRF_CLEANUP_CANCEL),
        },
    )
    if request.headers.get("HX-Request") == "true" and not status["job_active"]:
        response.headers["HX-Redirect"] = f"/runs/{run_id}/cleanup"
    return response


@tail_router.post("/runs/{run_id}/cleanup/generate")
def run_cleanup_generate(
    run_id: uuid.UUID,
    request: Request,
    operator: OperatorDep,
    session: SessionDep,
    csrf_token: Annotated[str | None, Form()] = None,
) -> Response:
    """Start one clean-up job for the run (#758). Refusals (LLM off, another
    language, no transcript, a job already running) re-render the page with
    the reason and 409. Commit before publish, like every enqueue."""
    _require_csrf(request, CSRF_CLEANUP_GENERATE, csrf_token)
    run = _run_or_404(session, run_id)
    try:
        job, already_active = create_cleanup_job(
            session, pipeline_run_id=run_id, settings=request.app.state.settings
        )
    except CleanupJobError as exc:
        session.rollback()
        return _cleanup_page(request, session, run, error=_sentence(str(exc)), status_code=409)
    if already_active or job is None:
        session.rollback()
        return _cleanup_page(
            request, session, run, error="A clean-up is already in progress.", status_code=409
        )
    job_id = job.id
    session.commit()
    if not _publish_cleanup_job(job_id):
        return _cleanup_page(
            request,
            session,
            run,
            error=(
                "The clean-up is queued, but Voxint couldn't reach its job queue."
                " It starts once the job queue is running, or you can cancel it."
            ),
            status_code=503,
        )
    return RedirectResponse(f"/runs/{run_id}/cleanup", status_code=303)


@tail_router.post("/runs/{run_id}/cleanup/{job_id}/cancel")
def run_cleanup_cancel(
    run_id: uuid.UUID,
    job_id: uuid.UUID,
    request: Request,
    operator: OperatorDep,
    session: SessionDep,
    csrf_token: Annotated[str | None, Form()] = None,
) -> Response:
    """Cancel works whatever the LLM setting: a queued job ends at once; a
    running one stops before its next model call and stores nothing."""
    _require_csrf(request, CSRF_CLEANUP_CANCEL, csrf_token)
    _run_or_404(session, run_id)
    job = session.get(CleanupJob, job_id)
    if job is None or job.pipeline_run_id != run_id:
        raise HTTPException(status_code=404, detail="no such clean-up job")
    request_cleanup_cancel(session, job_id)
    # Commit now so the executor's next cancel check sees it.
    session.commit()
    if run_media_gone(session, run_id) is not None:
        # The clean-up page is hidden for this recording (#901).
        return JSONResponse({"cancelled": True})
    return RedirectResponse(f"/runs/{run_id}/cleanup", status_code=303)


@tail_router.get("/media/{run_id}")
@tail_router.head("/media/{run_id}")
def media(
    run_id: uuid.UUID, request: Request, operator: OperatorDep, session: SessionDep
) -> Response:
    settings: Settings = request.app.state.settings
    _run_or_404(session, run_id)
    gate = _get_media_gate(request)
    # ONE servability seam (issue #55): resolve_servable_media runs the same
    # reclaimed -> artifact -> gate checks the playback-capability predicate
    # uses, and carries the honest HTTP status on each failure (410 reclaimed,
    # 404 missing/unservable). Capability can therefore never advertise
    # seek_enabled while this route would 404/410.
    try:
        fh, size = resolve_servable_media(session, run_id, settings, gate)
    except MediaResolutionError as exc:
        raise HTTPException(status_code=exc.http_status, detail=str(exc)) from exc
    try:
        byte_range = parse_range(request.headers.get("range"), size)
    except RangeNotSatisfiableError:
        fh.close()
        return Response(status_code=416, headers={"Content-Range": f"bytes */{size}"})
    headers = {"Accept-Ranges": "bytes", "Content-Type": "audio/wav"}
    if byte_range is None:
        status, start, length = 200, 0, size
    else:
        status, start, length = 206, byte_range.start, byte_range.length
        headers["Content-Range"] = f"bytes {byte_range.start}-{byte_range.end}/{size}"
    headers["Content-Length"] = str(length)
    if request.method == "HEAD":
        fh.close()
        return Response(status_code=status, headers=headers)
    return StreamingResponse(_stream_file(fh, start, length), status_code=status, headers=headers)


@tail_router.get("/runs/{run_id}/clips/{clip_id}")
@tail_router.head("/runs/{run_id}/clips/{clip_id}")
def run_clip(
    run_id: uuid.UUID,
    clip_id: uuid.UUID,
    request: Request,
    operator: OperatorDep,
    session: SessionDep,
) -> Response:
    """Serve one attributed audio clip (issue #88) as a downloadable WAV.

    Byte-range capable like /media so a browser can scrub the clip, but ALWAYS
    ``Content-Disposition: attachment`` — a clip is an artifact the operator
    saves, not the run's inline player source. A clip serves from its own file,
    so it is unaffected by the normalized audio being reclaimed. UUID opacity is
    not authorization (the route runs behind OperatorDep): a reclaimed clip is
    410, a missing row/file or a gate refusal is 404.
    """
    settings: Settings = request.app.state.settings
    _run_or_404(session, run_id)
    gate = _get_media_gate(request)
    try:
        clip = resolve_servable_clip(session, run_id, clip_id, settings, gate)
    except ClipServiceError as exc:
        raise HTTPException(status_code=exc.http_status, detail=exc.message) from exc
    try:
        byte_range = parse_range(request.headers.get("range"), clip.size)
    except RangeNotSatisfiableError:
        clip.handle.close()
        return Response(status_code=416, headers={"Content-Range": f"bytes */{clip.size}"})
    headers = {
        "Accept-Ranges": "bytes",
        "Content-Type": "audio/wav",
        "Content-Disposition": f'attachment; filename="{clip.filename}"',
    }
    if byte_range is None:
        status, start, length = 200, 0, clip.size
    else:
        status, start, length = 206, byte_range.start, byte_range.length
        headers["Content-Range"] = f"bytes {byte_range.start}-{byte_range.end}/{clip.size}"
    headers["Content-Length"] = str(length)
    if request.method == "HEAD":
        clip.handle.close()
        return Response(status_code=status, headers=headers)
    return StreamingResponse(
        _stream_file(clip.handle, start, length), status_code=status, headers=headers
    )


@tail_router.get("/media/{run_id}/peaks")
def media_peaks(
    run_id: uuid.UUID, request: Request, operator: OperatorDep, session: SessionDep
) -> Response:
    """Waveform amplitude envelope (issue #57): lazy compute, cached artifact.

    Cache trust: while the WAV is live, the cached row's source fingerprint
    is fstat-verified (prepare replaces the WAV before its DB commit, so a
    crash can strand a stale row) and a mismatch recomputes. A reclaimed WAV
    cannot be verified — the cache is served as-is so a static waveform
    still renders (derived evidence, like the transcript itself survives
    reclamation). No cache + no servable WAV answers with /media's honest
    status (410 reclaimed, 404 missing/unservable); a WAV that cannot yield
    trustworthy peaks answers 404 and caches nothing (fail closed).
    """
    settings = request.app.state.settings
    _run_or_404(session, run_id)
    media_root: Path = settings.media_root

    # Fast path: a trusted cache hit, no lock.
    cached = load_cached_peaks(session, run_id, media_root)
    if cached is not None and _peaks_cache_trusted(session, run_id, media_root, cached):
        return _peaks_cache_response(request, cached.body, cached.artifact_id)

    # Slow path: serialize compute+publish per run with a transaction-scoped
    # advisory lock, so two first-paint tabs (possibly straddling a prepare
    # re-run) can never publish divergent bytes under one row/ETag. Held
    # until this request's transaction ends (the commit below). Key: a
    # stable 63-bit digest of the run UUID — same run, same lock, any worker.
    lock_key = run_id.int & 0x7FFFFFFFFFFFFFFF
    session.execute(select(func.pg_advisory_xact_lock(lock_key)))

    # Re-check under the lock: a racing request may have just populated the
    # cache while we waited, and its committed row is the canonical one.
    cached = load_cached_peaks(session, run_id, media_root)
    if cached is not None and _peaks_cache_trusted(session, run_id, media_root, cached):
        return _peaks_cache_response(request, cached.body, cached.artifact_id)

    gate = _get_media_gate(request)
    try:
        fh, _size = resolve_servable_media(session, run_id, settings, gate)
    except MediaResolutionError as exc:
        raise HTTPException(
            status_code=exc.http_status, detail=f"waveform unavailable: {exc}"
        ) from exc
    try:
        fingerprint = SourceFingerprint.of_descriptor(fh)
        try:
            payload = compute_peaks(fh)
        except PeaksError as exc:
            raise HTTPException(status_code=404, detail=f"waveform unavailable: {exc}") from exc
    finally:
        fh.close()
    row_id = store_peaks(session, run_id, media_root, payload, fingerprint)
    session.commit()
    return _peaks_cache_response(request, payload.to_json_bytes(), row_id)
