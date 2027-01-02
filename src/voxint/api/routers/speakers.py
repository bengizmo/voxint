"""Speakers area: roster curation (issue #7) and web research review (#42).

Moved verbatim from ``api/app.py`` in the P0b router decomposition (#151).
Every route rides the router-level onboarding gate; each mutation verifies its
per-action CSRF token before any write.
"""

from __future__ import annotations

import json
import logging
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Annotated, Any
from urllib.parse import urlencode

from fastapi import APIRouter, Depends, Form, HTTPException, Query, Request, Response
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, aliased, selectinload

from voxint.activity import resolve_run_completed_snapshot
from voxint.adjudication.ledger import ConflictingReplayError
from voxint.adjudication.naming import (
    NamingConfirmRequired,
    NamingError,
    NamingOutcome,
    NamingPlanChanged,
    UndoWindows,
    is_placeholder,
    name_event,
    placeholder_speaker_ids,
    plan_rename,
    rename_speaker_recorded,
    undo_asset_text,
    undo_eligibility,
    undo_naming,
)
from voxint.adjudication.review_scope import run_media_gone
from voxint.adjudication.undo import UndoError
from voxint.adjudication.voice_names import humanize_label
from voxint.api.csrf import (
    CSRF_PROFILE_DECISION,
    CSRF_RESEARCH_CANCEL,
    CSRF_RESEARCH_START,
    CSRF_ROSTER_ARCHIVE,
    CSRF_ROSTER_CREATE,
    CSRF_ROSTER_DELETE,
    CSRF_ROSTER_EMBEDDING_DELETE,
    CSRF_ROSTER_MERGE,
    CSRF_ROSTER_RENAME,
    CSRF_ROSTER_RESTORE,
    CSRF_SPEAKER_PROFILE_EDIT,
    mint_csrf_token,
)
from voxint.api.routers.deps import (
    CurrentUserDep,
    OperatorDep,
    SessionDep,
    _require_csrf,
    require_onboarded,
    require_speakers_enabled,
    templates,
)
from voxint.api.speaker_insights import get_speaker_insights
from voxint.api.speakers_query import (
    SORT_LABELS,
    VIEWS,
    hide_unused_voices,
    normalize_sort,
    normalize_view,
    speakers_overview,
)
from voxint.api.triage_view import _triage_for
from voxint.app_settings import (
    get_app_settings,
    resolve_effective_source_authority_domains,
)
from voxint.config import Settings
from voxint.db.models import (
    ClaimField,
    EnrichmentCandidate,
    MediaItem,
    PipelineRun,
    ProfileDecision,
    ResearchJob,
    ResearchJobStatus,
    Speaker,
    SpeakerEmbedding,
    SpeakerNameEvent,
    SpeakerNameEventKind,
    UserRole,
)
from voxint.enrichment.queries import (
    CandidateState,
    candidates_for_speaker,
)
from voxint.enrichment.research_jobs import (
    ResearchJobError,
    ResearchSpeakerGoneError,
    budget_snapshot,
    create_job,
    request_cancel,
    research_gates_open,
)
from voxint.enrichment.review import ConflictingReplayError as EnrichmentReplayError
from voxint.enrichment.review import (
    SpeakerGoneError,
    StaleCandidateError,
    record_profile_decision,
)
from voxint.enrichment.triage import TriageScore, parse_authority_domains
from voxint.speakers.aggregate import aggregate_for_speaker, enrollment_count
from voxint.speakers.deletion import delete_speaker, speaker_deletion
from voxint.speakers.matching import counting_roster_samples, gates_from_settings
from voxint.speakers.profile import (
    ProfileFieldError,
    clear_profile_field,
    profile_for,
    set_profile_field,
)
from voxint.speakers.roster import (
    RosterError,
    RosterNotFoundError,
    alias_ids,
    archive_speaker,
    canonicalize,
    create_speaker,
    delete_embedding,
    lock_grounded_runs,
    merge_map,
    merge_speakers,
    restore_speaker,
    roster_overview,
    voiceprint_bars,
)
from voxint.speakers.tiers import evidence_for, tier_for

logger = logging.getLogger(__name__)


def _oob_shell(request: Request) -> dict[str, Any]:
    """Minimal ``shell`` dict for OOB fragment renders that bypass the normal
    template context. Only ``can_write`` is needed by the gated templates."""
    cu = getattr(request.state, "current_user", None)
    return {"can_write": cu is not None and cu.role != UserRole.VIEWER.value}


router = APIRouter(dependencies=[Depends(require_onboarded)])


def _publish_research_job(job_id: uuid.UUID) -> bool:
    """Enqueue a committed research job, returning False on a broker outage.

    Mirrors ``_publish_or_defer``, minus the recovery sweep: research jobs have
    none (v1 — hidden re-execution of a non-deterministic loop is worse than a
    visible stall), so the console shows a deferred job as queued with its age
    and the operator cancels and retries."""
    from celery.exceptions import OperationalError

    from voxint.worker.tasks import research_speaker

    try:
        research_speaker.apply_async((str(job_id),), ignore_result=True)
    except OperationalError:
        logger.warning(
            "research enqueue deferred (broker unavailable); job %s stays QUEUED",
            job_id,
            exc_info=True,
        )
        return False
    return True


# The claim fields the web-research review surface serves; NAME stays on the
# workbench's dedicated suggestion flow.
_PROFILE_FIELDS = (ClaimField.BIO.value, ClaimField.AFFILIATION.value, ClaimField.LINK.value)
_ACTIVE_JOB_STATUSES = (ResearchJobStatus.QUEUED.value, ResearchJobStatus.RUNNING.value)


def _research_state(
    session: Session,
    settings: Settings,
    speaker: Speaker,
    error: str | None = None,
    *,
    include_aliases: bool = False,
) -> dict[str, Any]:
    """One speaker's research block: latest job, budgets, reviewable drafts.

    ``include_aliases`` (the Console 2.0 surfaces, #159) also gathers drafts
    recorded under ids since merged into this speaker — the accept path
    canonicalizes on write anyway. The legacy roster keeps the single-id read
    so the flag-off page stays exactly as it always rendered.
    """
    job = session.execute(
        select(ResearchJob)
        .where(ResearchJob.speaker_id == speaker.id)
        .order_by(ResearchJob.created_at.desc(), ResearchJob.id.desc())
        .limit(1)
    ).scalar_one_or_none()
    sids = sorted(alias_ids(session, speaker.id), key=str) if include_aliases else [speaker.id]
    views = [
        view
        for sid in sids
        for view in candidates_for_speaker(session, sid)
        if view.candidate.field in _PROFILE_FIELDS
    ]
    row = get_app_settings(session)
    authority = parse_authority_domains(resolve_effective_source_authority_domains(row, settings))
    triage: dict[uuid.UUID, TriageScore] = {
        view.candidate.id: _triage_for(view, voice=None, peer_count=1, authority=authority)
        for view in views
        if view.state is CandidateState.PROPOSED
    }
    # The unresolved bucket: proposed (undecided) drafts, highest review priority
    # first (#42). No score floor — a floor is an uncalibrated implicit reject.
    proposed = sorted(
        (v for v in views if v.state is CandidateState.PROPOSED),
        key=lambda v: (
            -triage[v.candidate.id].priority,
            v.candidate.value.casefold(),
            v.candidate.created_at,
        ),
    )
    return {
        "speaker": speaker,
        "job": job,
        "job_active": job is not None and job.status in _ACTIVE_JOB_STATUSES,
        "gates_open": research_gates_open(settings, row),
        "budget": budget_snapshot(settings),
        "proposed": proposed,
        "triage": triage,
        "decided_count": sum(
            1 for v in views if v.state in (CandidateState.ACCEPTED, CandidateState.REJECTED)
        ),
        "error": error,
    }


def _research_csrf(request: Request) -> dict[str, Any]:
    secret = request.app.state.csrf_secret
    return {
        "csrf_research_start": mint_csrf_token(secret, CSRF_RESEARCH_START),
        "csrf_research_cancel": mint_csrf_token(secret, CSRF_RESEARCH_CANCEL),
        "csrf_profile_decision": mint_csrf_token(secret, CSRF_PROFILE_DECISION),
        "nonce": lambda: uuid.uuid4().hex,
    }


def _research_qs(request: Request) -> str:
    """The page-context query string research URLs round-trip (#159): the
    profile page's research forms carry ``?page=profile`` so their responses
    keep rendering profile-aware URLs (and the decision response knows to
    refresh the profile panel). Everywhere else: empty, markup unchanged."""
    return "?page=profile" if request.query_params.get("page") == "profile" else ""


def _research_response(
    request: Request, session: Session, speaker: Speaker, error: str | None = None
) -> Response:
    """The per-speaker research fragment — the polling target and every
    research mutation's response."""
    return templates.TemplateResponse(
        request,
        "speakers/research.html",
        {
            "request": request,
            "research": _research_state(
                session,
                request.app.state.settings,
                speaker,
                error,
                include_aliases=_speakers_flag_on(request),
            ),
            "research_qs": _research_qs(request),
            **_research_csrf(request),
        },
    )


# Fixed roster notices, chosen by key from the query string (never reflected).
_ROSTER_NOTICES = {
    "deleted": "Speaker deleted.",
    "already-deleted": "That speaker was already deleted.",
}


def _roster_notice(request: Request) -> str | None:
    return _ROSTER_NOTICES.get(request.query_params.get("notice") or "")


def _roster_context(request: Request, session: Session, error: str | None = None) -> dict[str, Any]:
    """Template context for the roster page and its htmx fragment."""
    overview = roster_overview(session)
    secret = request.app.state.csrf_secret
    settings: Settings = request.app.state.settings
    return {
        "request": request,
        "overview": overview,
        "voiceprints": {
            entry.speaker.id: voiceprint_bars(entry.embeddings) for entry in overview.active
        },
        "roster_error": error,
        "roster_notice": _roster_notice(request),
        "active_nav": "speakers",
        "csrf_rename": mint_csrf_token(secret, CSRF_ROSTER_RENAME),
        "csrf_merge": mint_csrf_token(secret, CSRF_ROSTER_MERGE),
        "csrf_archive": mint_csrf_token(secret, CSRF_ROSTER_ARCHIVE),
        "csrf_restore": mint_csrf_token(secret, CSRF_ROSTER_RESTORE),
        "csrf_embedding_delete": mint_csrf_token(secret, CSRF_ROSTER_EMBEDDING_DELETE),
        "research_by_speaker": {
            entry.speaker.id: _research_state(session, settings, entry.speaker)
            for entry in overview.active
        },
        **_research_csrf(request),
    }


def _speakers_flag_on(request: Request) -> bool:
    settings: Settings = request.app.state.settings
    return bool(settings.console_speakers_enabled)


def _overview_context(
    request: Request, session: Session, error: str | None = None
) -> dict[str, Any]:
    """Template context for the Console 2.0 overview page and its fragment.

    Sort/view come from the query string (POST forms carry them in their
    action URLs so a mutation re-render preserves both); unknown values
    degrade to the defaults, never a 422.
    """
    sort = normalize_sort(request.query_params.get("sort"))
    view = normalize_view(request.query_params.get("view"))
    settings: Settings = request.app.state.settings
    secret = request.app.state.csrf_secret
    overview = speakers_overview(session, gates_from_settings(settings), sort=sort)
    # Unused placeholder voices (no current recording, no name) sit behind
    # "Show unused voices"; nothing is deleted (UX audit P12).
    show_unused = request.query_params.get("unused") == "1"
    unused_count = 0
    if not show_unused:
        overview, unused_count = hide_unused_voices(overview)
    return {
        "request": request,
        "overview": overview,
        "voiceprints": {
            row.entry.speaker.id: voiceprint_bars(row.entry.embeddings) for row in overview.rows
        },
        "sort": sort,
        "sorts": SORT_LABELS,
        "view": view,
        "views": VIEWS,
        "show_unused": show_unused,
        "unused_count": unused_count,
        "roster_error": error,
        "roster_notice": _roster_notice(request),
        "active_nav": "speakers",
        "now": datetime.now(UTC),
        "csrf_create": mint_csrf_token(secret, CSRF_ROSTER_CREATE),
        "csrf_rename": mint_csrf_token(secret, CSRF_ROSTER_RENAME),
        "csrf_merge": mint_csrf_token(secret, CSRF_ROSTER_MERGE),
        "csrf_archive": mint_csrf_token(secret, CSRF_ROSTER_ARCHIVE),
        "csrf_restore": mint_csrf_token(secret, CSRF_ROSTER_RESTORE),
    }


def _roster_response(
    request: Request, session: Session, error: str | None = None, notice: str | None = None
) -> Response:
    """Post-mutation response, mirroring ``_labels_response``: htmx gets the
    refreshed roster fragment (operator errors rendered inline), a plain form
    POST gets a 303 back to the page — or the full page when it carries an
    error to show. CSRF/auth failures never come here; they stay real 403s.

    Flag-aware (#159): with ``console_speakers_enabled`` on, every branch
    renders the new overview skin (fragment / page / redirect), preserving the
    normalized ``?sort``/``?view`` the mutating form carried; off, the legacy
    roster renders exactly as it always has.
    """
    # Only the redirects carry a notice: an htmx render reads the POST's own
    # query string, so a notice passed here is dropped there (review D4).
    notice_qs = f"notice={notice}" if notice in _ROSTER_NOTICES else ""
    if not _speakers_flag_on(request):
        if request.headers.get("HX-Request"):
            return templates.TemplateResponse(
                request, "speakers/roster.html", _roster_context(request, session, error)
            )
        if error is not None:
            return templates.TemplateResponse(
                request, "speakers/speakers.html", _roster_context(request, session, error)
            )
        return RedirectResponse(
            f"/speakers?{notice_qs}" if notice_qs else "/speakers", status_code=303
        )
    if request.headers.get("HX-Request"):
        return templates.TemplateResponse(
            request,
            "speakers/overview_roster.html",
            _overview_context(request, session, error),
        )
    if error is not None:
        return templates.TemplateResponse(
            request, "speakers/overview.html", _overview_context(request, session, error)
        )
    sort = normalize_sort(request.query_params.get("sort"))
    view = normalize_view(request.query_params.get("view"))
    unused = "&unused=1" if request.query_params.get("unused") == "1" else ""
    extra = f"&{notice_qs}" if notice_qs else ""
    return RedirectResponse(
        f"/speakers?sort={sort}&view={view}{unused}{extra}", status_code=303
    )


# ---- Speaker roster curation (issue #7) ------------------------------------
# View, rename, merge, archive/restore, and remove enrollment embeddings.
# The append-only decision ledger is never written here — every mutation goes
# through speakers.roster, which curates only the mutable side. Each POST
# verifies its own per-action CSRF token before any write; operator-level
# refusals (RosterError) re-render the roster with the message inline, while
# missing speakers/embeddings stay real 404s.


@router.get("/speakers")
def speakers_page(request: Request, operator: OperatorDep, session: SessionDep) -> Response:
    # Content branch, not an access gate (#159): /speakers shipped long before
    # Console 2.0, so the flag swaps WHICH page renders — off keeps the legacy
    # roster byte-identical, on renders the new overview.
    if _speakers_flag_on(request):
        return templates.TemplateResponse(
            request, "speakers/overview.html", _overview_context(request, session)
        )
    return templates.TemplateResponse(
        request, "speakers/speakers.html", _roster_context(request, session)
    )


@router.post("/speakers")
def speaker_create(
    request: Request,
    operator: OperatorDep,
    session: SessionDep,
    display_name: Annotated[str, Form()],
    csrf_token: Annotated[str | None, Form()] = None,
) -> Response:
    _require_csrf(request, CSRF_ROSTER_CREATE, csrf_token)
    try:
        speaker = create_speaker(session, display_name)
    except RosterError as exc:
        session.rollback()
        return _roster_response(request, session, error=str(exc))
    if request.headers.get("HX-Request"):
        return _roster_response(request, session)
    target = f"/speakers/{speaker.id}" if _speakers_flag_on(request) else "/speakers"
    return RedirectResponse(target, status_code=303)


def _roster_windows(request: Request) -> UndoWindows:
    settings: Settings = request.app.state.settings
    return UndoWindows(
        grace_seconds=settings.UNDO_GRACE_SECONDS,
        cross_recording_seconds=settings.UNDO_CROSS_RECORDING_GRACE_SECONDS,
    )


def _confirm_url(speaker_id: uuid.UUID, display_name: str) -> str:
    return f"/speakers/{speaker_id}/rename?{urlencode({'display_name': display_name})}"


@router.post("/speakers/{speaker_id}/rename")
def speaker_rename(
    speaker_id: uuid.UUID,
    request: Request,
    identity: CurrentUserDep,
    operator: OperatorDep,
    session: SessionDep,
    display_name: Annotated[str, Form()],
    csrf_token: Annotated[str | None, Form()] = None,
    nonce: Annotated[str | None, Form(max_length=64)] = None,
    expected: Annotated[str | None, Form()] = None,
    shown_name: Annotated[str | None, Form()] = None,
    shown_placeholder: Annotated[str | None, Form()] = None,
) -> Response:
    """Rename a speaker with history and undo (the shared naming path).

    Naming an auto-saved "Voice N" that other recordings use needs the
    confirm page first: without ``expected`` the form is sent there (JSON
    callers get a 409 with the plan). One no recording uses is named straight
    away, under the plan's fingerprint (#935), when the form says what it
    showed (``shown_name``, ``shown_placeholder``) and that still holds under
    the speaker's lock: another tab that named the voice meanwhile turns
    this into a rename of their name, which is refused instead."""
    _require_csrf(request, CSRF_ROSTER_RENAME, csrf_token)
    wants_json = "application/json" in request.headers.get("accept", "")
    if session.get(Speaker, speaker_id) is None:
        raise HTTPException(status_code=404, detail="speaker not found")

    def still_shown() -> bool:
        """Whether the speaker, locked, is still what the form showed."""
        locked = session.get(Speaker, speaker_id, with_for_update=True, populate_existing=True)
        return (
            locked is not None
            and locked.display_name == shown_name
            and locked.is_placeholder == (shown_placeholder == "1")
        )

    def named_meanwhile() -> Response:
        session.rollback()
        if wants_json:
            return JSONResponse({"detail": NAMED_MEANWHILE}, status_code=409)
        return _roster_response(request, session, error=NAMED_MEANWHILE)

    shown_checked = shown_name is not None
    if shown_checked and not still_shown():
        return named_meanwhile()
    idempotency_key = nonce or str(uuid.uuid4())

    def apply(fingerprint: str | None) -> NamingOutcome:
        return rename_speaker_recorded(
            session,
            speaker_id,
            display_name,
            run_id=None,
            operator=operator,
            user_id=identity.user_id,
            idempotency_key=idempotency_key,
            expected=fingerprint,
            windows=_roster_windows(request),
        )

    try:
        try:
            outcome = apply(expected or None)
        except NamingConfirmRequired as exc:
            # Naming a saved voice no recording uses reaches nothing to
            # check (#935): the page applies the plan it was just given,
            # fingerprint and all, instead of asking. The undo takes it back.
            if wants_json or exc.plan.others or expected or not shown_checked:
                raise
            session.rollback()
            # The rollback let go of the lock: check again before applying.
            if not still_shown():
                return named_meanwhile()
            outcome = apply(exc.plan.fingerprint)
    except (NamingConfirmRequired, NamingPlanChanged) as exc:
        session.rollback()
        if wants_json:
            return JSONResponse(
                {"detail": str(exc), "plan": exc.plan.to_json()},
                status_code=409,
                headers={"X-Voxint-Conflict": "naming-plan"},
            )
        target = _confirm_url(speaker_id, display_name)
        if isinstance(exc, NamingPlanChanged):
            target += "&changed=1"
        if request.query_params.get("return") == "profile":
            target += "&return=profile"
        if request.headers.get("HX-Request"):
            return Response(status_code=200, headers={"HX-Redirect": target})
        return RedirectResponse(target, status_code=303)
    except NamingError as exc:
        session.rollback()
        if wants_json:
            return JSONResponse({"detail": str(exc)}, status_code=400)
        return _roster_response(request, session, error=str(exc))
    except ConflictingReplayError as exc:
        # The nonce was already used for a different rename: refuse, write nothing.
        session.rollback()
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    session.commit()
    if wants_json:
        return JSONResponse(
            {
                "id": str(speaker_id),
                "displayName": outcome.speaker_name,
                "eventId": str(outcome.event_id) if outcome.event_id else None,
                "undoExpiresAt": (
                    outcome.undo_expires_at.isoformat() if outcome.undo_expires_at else None
                ),
            }
        )
    if (
        _speakers_flag_on(request)
        and request.query_params.get("return") == "profile"
        and not request.headers.get("HX-Request")
    ):
        suffix = f"?renamed={outcome.event_id}" if outcome.event_id else ""
        return RedirectResponse(f"/speakers/{speaker_id}{suffix}", status_code=303)
    return _roster_response(request, session)


NAMED_MEANWHILE = "This voice was named in another tab meanwhile. Nothing was changed."


@router.get("/speakers/{speaker_id}/rename")
def speaker_rename_confirm(
    speaker_id: uuid.UUID,
    request: Request,
    operator: OperatorDep,
    session: SessionDep,
    display_name: str,
    changed: int = 0,
    return_: Annotated[str | None, Query(alias="return")] = None,
) -> Response:
    """The confirm step for renaming an auto-saved voice: what it reaches."""
    speaker = _speaker_or_404(session, speaker_id)
    error: str | None = None
    plan = None
    try:
        plan = plan_rename(session, speaker.id, display_name)
    except NamingError as exc:
        error = str(exc)
    return_profile = return_ == "profile" and _speakers_flag_on(request)
    back = f"/speakers/{speaker.id}" if return_profile else "/speakers"
    return templates.TemplateResponse(
        request,
        "speakers/rename_confirm.html",
        {
            "request": request,
            "speaker": speaker,
            "plan": plan,
            "error": error,
            "changed": bool(changed),
            "back_href": back,
            "return_profile": return_profile,
            "active_nav": "speakers",
            "nonce": str(uuid.uuid4()),
            "csrf_rename": mint_csrf_token(request.app.state.csrf_secret, CSRF_ROSTER_RENAME),
        },
        status_code=200 if error is None else 400,
    )


@router.post("/speakers/name-events/{event_id}/undo")
def speaker_rename_undo(
    event_id: uuid.UUID,
    request: Request,
    identity: CurrentUserDep,
    operator: OperatorDep,
    session: SessionDep,
    csrf_token: Annotated[str | None, Form()] = None,
) -> Response:
    """Undo a rename made on the Speakers page, or say why it cannot be."""
    _require_csrf(request, CSRF_ROSTER_RENAME, csrf_token)
    try:
        event = name_event(session, event_id)
    except UndoError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    speaker_id = event.speaker_id
    try:
        undo_naming(
            session,
            event_id,
            operator=operator,
            user_id=identity.user_id,
            idempotency_key=f"undo-name:{event_id}",
            run_id=None,
            allow_decision=False,
        )
    except (UndoError, NamingError) as exc:
        session.rollback()
        if not _speakers_flag_on(request):
            return _roster_response(request, session, error=str(exc))
        speaker = _speaker_or_404(session, speaker_id)
        context = _profile_context(request, session, speaker)
        context["name_notice"] = {"kind": "undo_error", "text": str(exc)}
        return templates.TemplateResponse(
            request, "speakers/profile.html", context, status_code=409
        )
    session.commit()
    if not _speakers_flag_on(request):
        return _roster_response(request, session)
    return RedirectResponse(f"/speakers/{speaker_id}?undone={event_id}", status_code=303)


@router.post("/speakers/{speaker_id}/merge")
def speaker_merge(
    speaker_id: uuid.UUID,
    request: Request,
    operator: OperatorDep,
    session: SessionDep,
    target_id: Annotated[uuid.UUID, Form()],
    csrf_token: Annotated[str | None, Form()] = None,
    return_: Annotated[str | None, Query(alias="return")] = None,
    expected_source: Annotated[str | None, Form()] = None,
    expected_target: Annotated[str | None, Form()] = None,
) -> Response:
    _require_csrf(request, CSRF_ROSTER_MERGE, csrf_token)
    # From a profile page (Bug C), the operator lands on the speaker that
    # absorbed this one, and a refusal shows on a profile with HTTP 409.
    if return_ == "profile" and not _speakers_flag_on(request):
        # The form came from a profile page that is switched off now: it was
        # checked against names this path does not check, so refuse.
        raise HTTPException(
            status_code=409, detail="This page is out of date. Reload it and merge again."
        )
    return_profile = return_ == "profile"
    # The source's grounded recordings first, then the speakers: the lock
    # order every writer of a run's speaker state follows (#935).
    runs_locked = lock_grounded_runs(session, [speaker_id])
    if return_profile:
        # Take the merge's own row locks first (same sorted order), so the
        # names checked here are the names merged: a rename can't land in
        # between. merge_speakers takes them again in this transaction.
        for lock_id in sorted({speaker_id, target_id}):
            session.execute(select(Speaker.id).where(Speaker.id == lock_id).with_for_update())
        source = _speaker_or_404(session, speaker_id)
        session.refresh(source)
        chosen = session.get(Speaker, target_id, populate_existing=True)
        # Merging into itself falls through to merge_speakers' own refusal.
        if source.merged_into_id is None and target_id != speaker_id:
            if chosen is None or chosen.deleted_at is not None or chosen.merged_into_id is not None:
                return _merge_refused(
                    request,
                    session,
                    source,
                    "The speaker you chose is no longer on your list. Choose again.",
                )
            unnamed = placeholder_speaker_ids(session, [source, chosen])
            if (expected_source, expected_target) != (
                _merge_expect(source, source.id in unnamed),
                _merge_expect(chosen, chosen.id in unnamed),
            ):
                # A name changed since the form was drawn, so the confirm
                # quoted people as they were. Show the form again.
                return _merge_refused(
                    request,
                    session,
                    source,
                    "A name changed since this page loaded. Check the names and merge again.",
                )
    try:
        merge_speakers(session, speaker_id, target_id, runs_locked=runs_locked)
    except RosterNotFoundError as exc:
        session.rollback()
        if return_profile and session.get(Speaker, speaker_id) is not None:
            source = _speaker_or_404(session, speaker_id)
            return _merge_refused(
                request,
                session,
                source,
                "The speaker you chose is no longer on your list. Choose again.",
            )
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except RosterError as exc:
        session.rollback()
        if return_profile:
            return _merge_refused(request, session, _speaker_or_404(session, speaker_id), str(exc))
        return _roster_response(request, session, error=str(exc))
    if return_profile:
        return RedirectResponse(
            f"/speakers/{target_id}?merged_from={speaker_id}", status_code=303
        )
    return _roster_response(request, session)


def _merge_refused(
    request: Request, session: Session, source: Speaker, message: str
) -> Response:
    """A refused profile merge: the source's profile, or the profile of the
    speaker it was merged into meanwhile, with the reason and HTTP 409."""
    if source.merged_into_id is not None:
        survivor = session.get(Speaker, canonicalize(source.id, merge_map(session)))
        if survivor is not None:
            message = (
                f"{source.display_name} was already merged into {survivor.display_name}, "
                "so nothing was changed."
            )
            source = survivor
    context = _profile_context(request, session, source)
    context["merge_error"] = message
    return templates.TemplateResponse(request, "speakers/profile.html", context, status_code=409)


@router.post("/speakers/{speaker_id}/archive")
def speaker_archive(
    speaker_id: uuid.UUID,
    request: Request,
    operator: OperatorDep,
    session: SessionDep,
    csrf_token: Annotated[str | None, Form()] = None,
) -> Response:
    _require_csrf(request, CSRF_ROSTER_ARCHIVE, csrf_token)
    try:
        archive_speaker(session, speaker_id)
    except RosterNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except RosterError as exc:
        session.rollback()
        return _roster_response(request, session, error=str(exc))
    return _roster_response(request, session)


@router.post("/speakers/{speaker_id}/restore")
def speaker_restore(
    speaker_id: uuid.UUID,
    request: Request,
    operator: OperatorDep,
    session: SessionDep,
    csrf_token: Annotated[str | None, Form()] = None,
) -> Response:
    _require_csrf(request, CSRF_ROSTER_RESTORE, csrf_token)
    try:
        restore_speaker(session, speaker_id)
    except RosterNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except RosterError as exc:
        session.rollback()
        return _roster_response(request, session, error=str(exc))
    return _roster_response(request, session)


@router.post("/speakers/{speaker_id}/delete")
def speaker_delete(
    speaker_id: uuid.UUID,
    request: Request,
    operator: OperatorDep,
    session: SessionDep,
    csrf_token: Annotated[str | None, Form()] = None,
    scope: Annotated[str | None, Form()] = None,
) -> Response:
    """Permanently delete a speaker no recording uses (#901), with the merge
    family its confirm showed (``scope``, #935). Refusals (the speaker is still
    named somewhere, or the family changed) re-render the roster with the
    reason."""
    _require_csrf(request, CSRF_ROSTER_DELETE, csrf_token)
    try:
        delete_speaker(session, speaker_id, expected_scope=scope)
    except RosterNotFoundError:
        # A double submit, a second tab, or a refresh of the POST.
        session.rollback()
        return _roster_response(request, session, notice="already-deleted")
    except RosterError as exc:
        session.rollback()
        return _roster_response(request, session, error=str(exc))
    session.commit()
    return _roster_response(request, session, notice="deleted")


@router.post("/speakers/{speaker_id}/embeddings/{embedding_id}/delete")
def speaker_embedding_delete(
    speaker_id: uuid.UUID,
    embedding_id: uuid.UUID,
    request: Request,
    operator: OperatorDep,
    session: SessionDep,
    csrf_token: Annotated[str | None, Form()] = None,
    return_: Annotated[str | None, Query(alias="return")] = None,
) -> Response:
    _require_csrf(request, CSRF_ROSTER_EMBEDDING_DELETE, csrf_token)
    if return_ == "profile" and not _speakers_flag_on(request):
        raise HTTPException(
            status_code=409, detail="This page is out of date. Reload it and try again."
        )
    # From a speaker's page (slice 10): back to that page, with a note.
    return_profile = return_ == "profile"
    # The speaker's grounded recordings before the speaker (#935 lock order).
    runs_locked = lock_grounded_runs(session, [speaker_id])
    if return_profile:
        refused = _sample_remove_refusal(request, session, speaker_id, embedding_id)
        if refused is not None:
            return refused
    try:
        delete_embedding(session, speaker_id, embedding_id, runs_locked=runs_locked)
    except RosterNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except RosterError as exc:
        session.rollback()
        if return_profile:
            return _sample_refused(request, session, _speaker_or_404(session, speaker_id), str(exc))
        return _roster_response(request, session, error=str(exc))
    if return_profile:
        return RedirectResponse(
            f"/speakers/{speaker_id}?sample_removed={embedding_id}#samples", status_code=303
        )
    return _roster_response(request, session)


def _sample_remove_refusal(
    request: Request, session: Session, speaker_id: uuid.UUID, embedding_id: uuid.UUID
) -> Response | None:
    """Why a Remove posted from a speaker's page must not run, shown on the
    page the operator should be on, or None to go ahead. Checked under the
    speaker's row lock, the one delete_embedding takes again, so a tab left
    open across an archive or a merge can't delete what it no longer shows."""
    session.execute(select(Speaker.id).where(Speaker.id == speaker_id).with_for_update())
    speaker = _speaker_or_404(session, speaker_id)
    session.refresh(speaker)
    if speaker.merged_into_id is not None:
        survivor = session.get(Speaker, canonicalize(speaker.id, merge_map(session)))
        if survivor is not None:
            return _sample_refused(
                request,
                session,
                survivor,
                f"{speaker.display_name} was merged into {survivor.display_name}, so their "
                "voice samples are listed here now. Nothing was removed.",
            )
        raise HTTPException(status_code=404, detail="no such speaker")
    if speaker.deleted_at is not None:
        return _sample_refused(
            request,
            session,
            speaker,
            f"{speaker.display_name} is archived, so their voice samples can't be changed. "
            "Nothing was removed.",
        )
    sample = session.get(SpeakerEmbedding, embedding_id)
    if sample is None:
        return _sample_refused(request, session, speaker, "That voice sample was already removed.")
    if sample.speaker_id != speaker.id:
        return _sample_refused(
            request,
            session,
            speaker,
            f"That voice sample is not {speaker.display_name}'s. Nothing was removed.",
        )
    return None


def _sample_refused(
    request: Request, session: Session, speaker: Speaker, message: str
) -> Response:
    """A refused sample removal from a speaker's page: the page with the
    reason and HTTP 409."""
    session.rollback()
    context = _profile_context(request, session, speaker)
    context["sample_error"] = message
    return templates.TemplateResponse(request, "speakers/profile.html", context, status_code=409)


# ---- Web-research jobs + profile-draft review (issue #40) -----------------
# All research mutations answer with the per-speaker fragment; the fragment
# re-polls itself (hx-trigger="every 3s") only while its job is active, so
# polling stops the moment a terminal render goes out.


def _speaker_gone(request: Request, exc: Exception) -> Response:
    """The speaker was deleted (#901) while this request waited for its lock.
    htmx does not swap an error, so an htmx form is sent to the roster with a
    notice; a plain request gets the 404."""
    if request.headers.get("HX-Request"):
        return Response(
            status_code=200, headers={"HX-Redirect": "/speakers?notice=already-deleted"}
        )
    raise HTTPException(status_code=404, detail="no such speaker") from exc


def _speaker_or_404(session: Session, speaker_id: uuid.UUID) -> Speaker:
    speaker = session.get(Speaker, speaker_id)
    if speaker is None:
        raise HTTPException(status_code=404, detail="no such speaker")
    return speaker


@router.get("/speakers/{speaker_id}/research")
def research_fragment(
    speaker_id: uuid.UUID, request: Request, operator: OperatorDep, session: SessionDep
) -> Response:
    return _research_response(request, session, _speaker_or_404(session, speaker_id))


@router.post("/speakers/{speaker_id}/research/start")
def research_start(
    speaker_id: uuid.UUID,
    request: Request,
    operator: OperatorDep,
    session: SessionDep,
    operator_note: Annotated[str | None, Form(max_length=1000)] = None,
    csrf_token: Annotated[str | None, Form()] = None,
) -> Response:
    """Start one budgeted research job for this speaker.

    The rendered form is the budget preview the operator approved; those
    budgets are snapshotted onto the job. Commit-before-publish like every
    enqueue: a broker outage leaves an honest QUEUED job (no hidden
    recovery — the operator cancels and retries)."""
    _require_csrf(request, CSRF_RESEARCH_START, csrf_token)
    speaker = _speaker_or_404(session, speaker_id)
    # Archived speakers are read-only (#159 review): the pages hide the form,
    # and a stale tab's POST must not spend research budget on one either.
    if speaker.deleted_at is not None:
        raise HTTPException(
            status_code=409,
            detail=(
                "This speaker is archived. Restore them on the Speakers page to run web"
                " research."
            ),
        )
    settings: Settings = request.app.state.settings
    if (
        session.execute(
            select(ResearchJob.id)
            .where(
                ResearchJob.speaker_id == speaker_id,
                ResearchJob.status.in_(_ACTIVE_JOB_STATUSES),
            )
            .limit(1)
        ).scalar_one_or_none()
        is not None
    ):
        return _research_response(
            request, session, speaker, error="Web research for this speaker is already running."
        )
    try:
        job = create_job(
            session,
            speaker_id=speaker_id,
            settings=settings,
            operator_note=operator_note,
        )
    except ResearchSpeakerGoneError as exc:
        session.rollback()
        return _speaker_gone(request, exc)
    except ResearchJobError as exc:
        session.rollback()
        return _research_response(request, session, speaker, error=str(exc))
    except IntegrityError:
        # The DB's one-active-job-per-speaker partial unique index caught a
        # start the friendly pre-check raced past (double-submit, two tabs).
        session.rollback()
        return _research_response(
            request, session, speaker, error="Web research for this speaker is already running."
        )
    job_id = job.id
    session.commit()
    _publish_research_job(job_id)
    return _research_response(request, session, speaker)


@router.post("/speakers/{speaker_id}/research/{job_id}/cancel")
def research_cancel(
    speaker_id: uuid.UUID,
    job_id: uuid.UUID,
    request: Request,
    operator: OperatorDep,
    session: SessionDep,
    csrf_token: Annotated[str | None, Form()] = None,
) -> Response:
    """Cooperative cancel: the loop stops before its next round."""
    _require_csrf(request, CSRF_RESEARCH_CANCEL, csrf_token)
    speaker = _speaker_or_404(session, speaker_id)
    job = session.get(ResearchJob, job_id)
    if job is None or job.speaker_id != speaker_id:
        raise HTTPException(status_code=404, detail="no such research job")
    request_cancel(session, job_id)
    # Commit now so the worker's between-rounds check sees it immediately,
    # not after this response finishes rendering.
    session.commit()
    return _research_response(request, session, speaker)


@router.post("/speakers/{speaker_id}/research/candidates/{candidate_id}/decision")
def decide_profile_candidate(
    speaker_id: uuid.UUID,
    candidate_id: uuid.UUID,
    request: Request,
    identity: CurrentUserDep,
    operator: OperatorDep,
    session: SessionDep,
    nonce: Annotated[str, Form(min_length=8, max_length=64)],
    verdict: Annotated[str, Form()],
    csrf_token: Annotated[str | None, Form()] = None,
) -> Response:
    """Accept/reject one profile claim — a review record, never identity.

    Field-by-field: each candidate row carries one field/value and gets
    its own terminal ruling. Writes the profile-review trail only."""
    _require_csrf(request, CSRF_PROFILE_DECISION, csrf_token)
    speaker = _speaker_or_404(session, speaker_id)
    # Archived speakers are read-only (#159 review): rulings that could
    # materialize profile rows wait until the speaker is restored. Cancelling
    # an already-running job stays allowed.
    if speaker.deleted_at is not None:
        raise HTTPException(
            status_code=409,
            detail=(
                "This speaker is archived. Restore them on the Speakers page to accept or"
                " reject drafts."
            ),
        )
    try:
        decision = ProfileDecision(verdict)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=f"unknown verdict {verdict!r}") from exc
    candidate = session.get(EnrichmentCandidate, candidate_id)
    # This surface serves speaker-scoped profile fields only; NAME stays on
    # the workbench's suggestion flow. Alias-aware (#159): a draft recorded
    # under an id since merged into this speaker is still this speaker's.
    if (
        candidate is None
        or candidate.speaker_id is None
        or candidate.speaker_id not in alias_ids(session, speaker_id)
        or candidate.field not in _PROFILE_FIELDS
    ):
        raise HTTPException(status_code=404, detail="no such candidate for this speaker")
    try:
        record_profile_decision(
            session,
            candidate_id=candidate_id,
            decision=decision,
            operator=operator,
            idempotency_key=nonce,
            user_id=identity.user_id,
        )
    except StaleCandidateError as exc:
        raise HTTPException(
            status_code=409,
            detail=(
                "A newer web research run replaced this draft. Reload the page and review"
                " the new drafts."
            ),
        ) from exc
    except EnrichmentReplayError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    if _research_qs(request):
        # Profile-page context (#159): an accept may have materialized a
        # profile field, so the htmx response carries the refreshed profile
        # panel out-of-band alongside the research fragment; without JS the
        # 303 re-renders the whole page.
        if not request.headers.get("HX-Request"):
            return RedirectResponse(f"/speakers/{speaker.id}", status_code=303)
        shell = _oob_shell(request)
        research_html = templates.env.get_template("speakers/research.html").render(
            research=_research_state(
                session, request.app.state.settings, speaker, include_aliases=True
            ),
            research_qs=_research_qs(request),
            shell=shell,
            **_research_csrf(request),
        )
        panel_html = templates.env.get_template("speakers/profile_panel.html").render(
            _profile_panel_context(request, session, speaker),
            profile_oob=True,
            shell=shell,
        )
        return HTMLResponse(research_html + panel_html)
    return _research_response(request, session, speaker)


# ---- Speaker profile page (Console 2.0 P4, issue #159) ---------------------
# New routes, so they ride the area gate (404 while console_speakers_enabled
# is off) — unlike GET /speakers, which is live and branches skins instead.


def _profile_panel_context(
    request: Request, session: Session, speaker: Speaker, error: str | None = None
) -> dict[str, Any]:
    """Context for the profile-panel fragment (page include, htmx re-render,
    and the research-decision out-of-band refresh)."""
    secret = request.app.state.csrf_secret
    return {
        "speaker": speaker,
        "profile": profile_for(session, speaker.id),
        "profile_fields": _PROFILE_FIELDS,
        "archived": speaker.deleted_at is not None,
        "profile_error": error,
        "csrf_profile_edit": mint_csrf_token(secret, CSRF_SPEAKER_PROFILE_EDIT),
    }


def _profile_context(
    request: Request, session: Session, speaker: Speaker, error: str | None = None
) -> dict[str, Any]:
    """The full profile page's context: stats, tier evidence, profile panel,
    research block, and the associated-recordings table."""
    settings: Settings = request.app.state.settings
    aggregate = aggregate_for_speaker(session, speaker.id)
    gates = gates_from_settings(settings)
    evidence = evidence_for(session, aggregate.grounded_keys)
    run_ids = {a.run_id for a in aggregate.appearances}
    runs_by_id = (
        {
            run.id: run
            for run in session.execute(
                select(PipelineRun)
                .where(PipelineRun.id.in_(run_ids))
                .options(
                    selectinload(PipelineRun.media_item).selectinload(MediaItem.source_metadata),
                    selectinload(PipelineRun.media_item).selectinload(MediaItem.media_folder),
                )
            ).scalars()
        }
        if run_ids
        else {}
    )
    insights = get_speaker_insights(session, speaker.id) if aggregate.files > 0 else None
    insights_eligible = aggregate.files >= 2 and aggregate.segments >= 10
    merge_targets = _merge_targets(session, speaker)
    merge_source_unnamed = is_placeholder(session, speaker)
    return {
        "request": request,
        "aggregate": aggregate,
        "tier": tier_for(evidence, gates),
        "gates": gates,
        "enrollments": enrollment_count(session, speaker.id),
        "runs_by_id": runs_by_id,
        # HEARD IN, like every number above, leaves out a recording in the
        # trash; purged media is never an appearance (#901, #903).
        "heard_in": list(aggregate.appearances),
        "insights": insights,
        "insights_eligible": insights_eligible,
        "research": _research_state(session, settings, speaker, include_aliases=True),
        "research_qs": "?page=profile",
        "active_nav": "speakers",
        "now": datetime.now(UTC),
        "csrf_archive": mint_csrf_token(request.app.state.csrf_secret, CSRF_ROSTER_ARCHIVE),
        "csrf_delete": mint_csrf_token(request.app.state.csrf_secret, CSRF_ROSTER_DELETE),
        "deletion": speaker_deletion(session, speaker),
        "csrf_rename": mint_csrf_token(request.app.state.csrf_secret, CSRF_ROSTER_RENAME),
        "rename_nonce": str(uuid.uuid4()),
        "voice_samples": _voice_samples(session, settings, speaker),
        "csrf_embedding_delete": mint_csrf_token(
            request.app.state.csrf_secret, CSRF_ROSTER_EMBEDDING_DELETE
        ),
        "csrf_merge": mint_csrf_token(request.app.state.csrf_secret, CSRF_ROSTER_MERGE),
        "merge_targets": merge_targets,
        "merge_expected_source": _merge_expect(speaker, merge_source_unnamed),
        "merge_source_unnamed": merge_source_unnamed,
        # A "sound alike" preset only in its safe direction: this unnamed
        # voice into a named person. An old link after a rename presets nothing.
        "merge_into": _merge_into(request) if merge_source_unnamed else None,
        **_profile_panel_context(request, session, speaker, error),
        **_research_csrf(request),
    }


@dataclass(frozen=True)
class MergeTarget:
    speaker_id: uuid.UUID
    name: str
    # An auto-saved "Voice N" nobody has named: merging into it keeps that
    # placeholder name, so the picker says so.
    unnamed: bool

    @property
    def expect(self) -> str:
        """The form's record of how this target was shown (:func:`_merge_expect`)."""
        return _merge_expect_parts(self.name, self.unnamed)


def _merge_targets(session: Session, speaker: Speaker) -> list[MergeTarget]:
    """Every other active speaker, by name: who this one can be merged into."""
    others = list(
        session.execute(
            select(Speaker)
            .where(
                Speaker.id != speaker.id,
                Speaker.deleted_at.is_(None),
                Speaker.merged_into_id.is_(None),
            )
            .order_by(func.lower(Speaker.display_name), Speaker.id)
        ).scalars()
    )
    unnamed = placeholder_speaker_ids(session, others)
    targets = [MergeTarget(other.id, other.display_name, other.id in unnamed) for other in others]
    # Named people first: merging a named person into an unnamed voice
    # replaces the name, so those are listed apart and warned about.
    return sorted(targets, key=lambda target: target.unnamed)


def _merge_expect_parts(name: str, unnamed: bool) -> str:
    # JSON, not a newline-joined pair: a form submission turns "\n" into
    # "\r\n", so a browser would never match.
    return json.dumps([name, unnamed], ensure_ascii=True)


def _merge_expect(speaker: Speaker, unnamed: bool) -> str:
    """How the profile's merge form showed one speaker: its name and whether
    it was an unnamed saved voice. The confirm quotes the source and the
    chosen target this way (and warns on an unnamed one), so the merge only
    runs on those two as shown."""
    return _merge_expect_parts(speaker.display_name, unnamed)


def _merge_into(request: Request) -> uuid.UUID | None:
    """``?merge_into=`` from a "sound alike" link: the target to preselect."""
    raw = request.query_params.get("merge_into")
    try:
        return uuid.UUID(raw) if raw else None
    except ValueError:
        return None


@dataclass(frozen=True)
class VoiceSample:
    """One stored voice sample on a speaker's page (slice 10)."""

    embedding_id: uuid.UUID
    created_at: datetime
    # The source recording's run, only while that recording is shown: one in
    # the trash or deleted is never named or linked (#903).
    run: PipelineRun | None
    # Where it came from when that is not shown: "trash", "deleted", or None
    # (shown, or saved outside any recording).
    hidden: str | None
    # The voice it was taken from in that recording ("S1"), so two samples
    # from one recording can be told apart.
    label: str | None
    # Whether it counts toward matching now (exemplar_validity), and if not,
    # why, in a sentence. None for a speaker that is not active.
    counts: bool | None
    why_not: str | None
    # The only sample of its kind left that counts: removing it means Voxint
    # stops recognising this person in new recordings.
    last_counting: bool


def _voice_samples(session: Session, settings: Settings, speaker: Speaker) -> list[VoiceSample]:
    """The speaker's stored voice samples, newest first, each with whether it
    counts toward matching now and, when it does not, why."""
    rows = list(
        session.execute(
            select(SpeakerEmbedding)
            .where(SpeakerEmbedding.speaker_id == speaker.id)
            .order_by(SpeakerEmbedding.created_at.desc(), SpeakerEmbedding.id)
        ).scalars()
    )
    if not rows:
        return []
    run_ids = {row.source_pipeline_run_id for row in rows if row.source_pipeline_run_id}
    runs = (
        {
            run.id: run
            for run in session.execute(
                select(PipelineRun)
                .where(PipelineRun.id.in_(run_ids))
                .options(
                    selectinload(PipelineRun.media_item).selectinload(MediaItem.source_metadata)
                )
            ).scalars()
        }
        if run_ids
        else {}
    )
    active = speaker.merged_into_id is None and speaker.deleted_at is None
    counting: set[uuid.UUID] = set()
    if active:
        gates = gates_from_settings(settings)
        for space in {row.embedding_space for row in rows}:
            counting.update(
                sample.embedding_id
                for sample in counting_roster_samples(
                    session, space, gates=gates, speaker_ids=[speaker.id]
                )
            )
    # "The last sample that counts" only when it is the last in every space,
    # so two models' samples never both claim to be the last.
    counting_total = sum(1 for row in rows if row.id in counting)
    # A newer sample of the same voice in the same recording is the one that
    # counts (exemplar_validity keeps the newest per recording and voice).
    counted_voices = {
        (row.embedding_space, row.source_pipeline_run_id, row.source_diarization_label)
        for row in rows
        if row.id in counting and row.source_pipeline_run_id is not None
    }

    def why_not(row: SpeakerEmbedding, run: PipelineRun | None) -> str | None:
        if not active or row.id in counting:
            return None
        media = run.media_item if run is not None else None
        if row.source_pipeline_run_id is not None and (
            media is None or media.trashed_at is not None or media.purged_at is not None
        ):
            return "Not used: its recording is in the trash or was deleted."
        voice = (row.embedding_space, row.source_pipeline_run_id, row.source_diarization_label)
        if voice in counted_voices:
            return "Not used: a newer sample of the same voice in that recording counts instead."
        return (
            f"Not used: in that recording, this voice is no longer {speaker.display_name}, "
            "or its match is still waiting for you to confirm it."
        )

    def hidden(row: SpeakerEmbedding, run: PipelineRun | None) -> str | None:
        if row.source_pipeline_run_id is None:
            return None
        media = run.media_item if run is not None else None
        if media is None or media.purged_at is not None:
            return "deleted"
        return "trash" if media.trashed_at is not None else None

    samples: list[VoiceSample] = []
    for row in rows:
        run = runs.get(row.source_pipeline_run_id) if row.source_pipeline_run_id else None
        where = hidden(row, run)
        counts = (row.id in counting) if active else None
        samples.append(
            VoiceSample(
                embedding_id=row.id,
                created_at=row.created_at,
                run=run if where is None else None,
                hidden=where,
                label=(
                    humanize_label(row.source_diarization_label)
                    if row.source_diarization_label
                    else None
                ),
                counts=counts,
                why_not=why_not(row, run),
                last_counting=bool(counts) and counting_total == 1,
            )
        )
    return samples


def _sample_notice(request: Request, session: Session, speaker: Speaker) -> str | None:
    """The note after a sample was removed from this page
    (``?sample_removed=<sample id>``): only while that sample is gone."""
    raw = request.query_params.get("sample_removed")
    if not raw:
        return None
    try:
        removed = uuid.UUID(raw)
    except ValueError:
        return None
    if session.get(SpeakerEmbedding, removed) is not None:
        return None
    return (
        f"Removed the voice sample. Voxint is working out {speaker.display_name}'s "
        "voice matches in your recordings again from the samples left."
    )


def _merge_notice(request: Request, session: Session, speaker: Speaker) -> str | None:
    """The note after a profile merge (``?merged_from=``): only when that
    speaker really was merged into this one."""
    raw = request.query_params.get("merged_from")
    if not raw:
        return None
    try:
        source = session.get(Speaker, uuid.UUID(raw))
    except ValueError:
        return None
    if source is None or source.merged_into_id is None:
        return None
    if canonicalize(source.id, merge_map(session)) != speaker.id:
        return None
    return (
        f"Merged {source.display_name} into {speaker.display_name}. Their recordings "
        f"and voice samples belong to {speaker.display_name} now."
    )


@router.get("/speakers/{speaker_id}", dependencies=[Depends(require_speakers_enabled)])
def speaker_profile_page(
    speaker_id: uuid.UUID, request: Request, operator: OperatorDep, session: SessionDep
) -> Response:
    speaker = _speaker_or_404(session, speaker_id)
    if speaker.merged_into_id is not None:
        # A merged-away id is a tombstone, not a page: follow the merge chain
        # so old bookmarks land on the speaker that absorbed it.
        canonical = canonicalize(speaker.id, merge_map(session))
        return RedirectResponse(f"/speakers/{canonical}", status_code=303)
    context = _profile_context(request, session, speaker)
    context["name_notice"] = _name_notice(request, session, speaker)
    context["merge_notice"] = _merge_notice(request, session, speaker)
    context["sample_notice"] = _sample_notice(request, session, speaker)
    return templates.TemplateResponse(request, "speakers/profile.html", context)


def _name_notice(
    request: Request, session: Session, speaker: Speaker
) -> dict[str, Any] | None:
    """The rename / undo notice after a Speakers page rename (?renamed= / ?undone=)."""
    for key in ("renamed", "undone"):
        raw = request.query_params.get(key)
        if not raw:
            continue
        try:
            event = name_event(session, uuid.UUID(raw))
        except (ValueError, UndoError):
            return None
        if event.speaker_id != speaker.id:
            return None
        others = len(event.affected_run_ids)
        where = (
            f" here and in {others} other recording{'s' if others != 1 else ''}"
            if others
            else ""
        )
        if key == "undone":
            text = f"{event.new_name} is {event.old_name} again{where}."
            assets = undo_asset_text(session, event)
            return {"kind": "undone", "text": f"{text} {assets}" if assets else text}
        return _renamed_notice(request, session, event)
    recording = _recording_naming(session, speaker)
    return _renamed_notice(request, session, recording) if recording is not None else None


def _recording_naming(session: Session, speaker: Speaker) -> SpeakerNameEvent | None:
    """The newest naming or rename of ``speaker`` made in a recording that
    can still be undone there (#935), so an ordinary visit to the profile
    shows where to undo it. None when there is none, or its recording is in
    the trash or deleted."""
    undo = aliased(SpeakerNameEvent)
    events = session.scalars(
        select(SpeakerNameEvent)
        .where(
            SpeakerNameEvent.speaker_id == speaker.id,
            SpeakerNameEvent.kind == SpeakerNameEventKind.RENAME.value,
            SpeakerNameEvent.decision_id.is_not(None),
            SpeakerNameEvent.pipeline_run_id.is_not(None),
            SpeakerNameEvent.undo_expires_at > datetime.now(UTC),
            ~select(undo.id).where(undo.voids_event_id == SpeakerNameEvent.id).exists(),
        )
        .order_by(SpeakerNameEvent.created_at.desc(), SpeakerNameEvent.id.desc())
    ).all()
    for event in events:
        assert event.pipeline_run_id is not None
        if run_media_gone(session, event.pipeline_run_id) is not None:
            continue
        if undo_eligibility(session, event, event.pipeline_run_id) is None:
            return event
    return None


def _renamed_notice(
    request: Request, session: Session, event: SpeakerNameEvent
) -> dict[str, Any]:
    """The notice for a naming or rename: what changed and where to undo it.
    The Speakers page undoes a rename made here; one made in a recording
    wrote that recording's ruling, so it is undone there, under its claim
    (#935), and the notice links to that recording while it can be."""
    others = len(event.affected_run_ids)
    undoable = event.decision_id is None and undo_eligibility(session, event, None) is None
    undo_in: dict[str, str] | None = None
    if (
        event.decision_id is not None
        and event.pipeline_run_id is not None
        and run_media_gone(session, event.pipeline_run_id) is None
        and undo_eligibility(session, event, event.pipeline_run_id) is None
    ):
        run = session.get_one(PipelineRun, event.pipeline_run_id)
        title, _ = resolve_run_completed_snapshot(session, run.id)
        # Pinned to the run: a newer run of the same recording has its own
        # ledger, without this undo.
        undo_in = {"title": title, "href": f"/media/{run.media_item_id}/editor?run={run.id}"}
    in_recordings = f" in {others} recording{'s' if others != 1 else ''}" if others else ""
    text = (
        f"Named {event.old_name}: {event.new_name}{in_recordings}."
        if event.placeholder
        else f"Renamed {event.old_name} to {event.new_name}{in_recordings}."
    )
    return {
        "kind": "renamed",
        "text": f"{text} Their transcripts and future exports use the new name.",
        "event_id": str(event.id),
        "undoable": undoable,
        "undo_in": undo_in,
        "expires": event.undo_expires_at,
        "csrf_rename": mint_csrf_token(request.app.state.csrf_secret, CSRF_ROSTER_RENAME),
    }


@router.get(
    "/speakers/{speaker_id}/insights",
    dependencies=[Depends(require_speakers_enabled)],
)
def speaker_insights_fragment(
    speaker_id: uuid.UUID,
    request: Request,
    operator: OperatorDep,
    session: SessionDep,
    poll: int = 0,
) -> Response:
    """Insights section fragment for bounded htmx polling (#383)."""
    speaker = _speaker_or_404(session, speaker_id)
    if speaker.merged_into_id is not None:
        canonical = canonicalize(speaker.id, merge_map(session))
        speaker = _speaker_or_404(session, canonical)
    aggregate = aggregate_for_speaker(session, speaker.id)
    insights = get_speaker_insights(session, speaker.id) if aggregate.files > 0 else None
    insights_eligible = aggregate.files >= 2 and aggregate.segments >= 10
    return templates.TemplateResponse(
        request,
        "speakers/insights_fragment.html",
        {
            "request": request,
            "speaker": speaker,
            "insights": insights,
            "insights_eligible": insights_eligible,
            "aggregate": aggregate,
            "poll_remaining": max(0, min(poll, 3)),
        },
    )


@router.post("/speakers/{speaker_id}/profile", dependencies=[Depends(require_speakers_enabled)])
def speaker_profile_edit(
    speaker_id: uuid.UUID,
    request: Request,
    operator: OperatorDep,
    session: SessionDep,
    field: Annotated[str, Form()],
    value: Annotated[str | None, Form()] = None,
    action: Annotated[str, Form()] = "save",
    csrf_token: Annotated[str | None, Form()] = None,
) -> Response:
    """Manually set or clear one profile field (#159).

    ``action=clear`` removes the field; anything else saves ``value``. Writes
    go through ``speakers/profile.py`` (canonical-speaker lock inside), so a
    concurrent accept, merge, or second edit serializes cleanly. Operator
    mistakes (bad field, empty value) re-render the panel inline; archived
    speakers are read-only and refuse with a 409."""
    _require_csrf(request, CSRF_SPEAKER_PROFILE_EDIT, csrf_token)
    speaker = _speaker_or_404(session, speaker_id)
    if speaker.merged_into_id is not None:
        speaker = _speaker_or_404(session, canonicalize(speaker.id, merge_map(session)))
    if speaker.deleted_at is not None:
        raise HTTPException(
            status_code=409,
            detail=(
                "This speaker is archived. Restore them on the Speakers page to edit the"
                " profile."
            ),
        )
    try:
        if action == "clear" or not (value or "").strip():
            clear_profile_field(session, speaker_id=speaker.id, field=field, operator=operator)
        else:
            set_profile_field(
                session,
                speaker_id=speaker.id,
                field=field,
                value=value or "",
                operator=operator,
            )
    except ProfileFieldError as exc:
        session.rollback()
        return _profile_edit_response(request, session, speaker, error=str(exc))
    except SpeakerGoneError as exc:
        # Deleted (#901) while this edit waited for the speaker lock.
        session.rollback()
        return _speaker_gone(request, exc)
    return _profile_edit_response(request, session, speaker)


def _profile_edit_response(
    request: Request, session: Session, speaker: Speaker, error: str | None = None
) -> Response:
    """Post-edit response: htmx swaps the refreshed panel (errors inline), a
    plain form POST gets a 303 back to the page — or the full page when it
    carries an error to show. Mirrors ``_roster_response``."""
    if request.headers.get("HX-Request"):
        return templates.TemplateResponse(
            request,
            "speakers/profile_panel.html",
            _profile_panel_context(request, session, speaker, error),
        )
    if error is not None:
        return templates.TemplateResponse(
            request, "speakers/profile.html", _profile_context(request, session, speaker, error)
        )
    return RedirectResponse(f"/speakers/{speaker.id}", status_code=303)
