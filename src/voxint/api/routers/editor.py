"""Media detail and editor page (Console 2.0 P3a/P3b, issues #156/#157).

``GET /media/{media_id}/editor`` serves the media-editor island: run metadata,
a run chooser, and — for a completed run — the editor with transcript, speaker
rail, annotations, and waveform. The existing ``/review/{run_id}/*`` endpoints
are the mutation surface; the island calls them directly.
"""

from __future__ import annotations

import io
import uuid
from datetime import UTC, datetime
from typing import Annotated

from fastapi import APIRouter, Depends, Form, HTTPException, Request
from fastapi.responses import JSONResponse, RedirectResponse, Response
from sqlalchemy.orm import Session

from voxint.adjudication.clear_ruling import clear_ruling_shape, clear_views
from voxint.adjudication.naming import live_name_undos
from voxint.adjudication.placeholder_title import saved_elsewhere
from voxint.adjudication.resolver import label_states
from voxint.adjudication.review_scope import media_gone, media_gone_text
from voxint.adjudication.review_state import verified_progress
from voxint.adjudication.slots import (
    SNAPSHOT_RETRIES,
    ClaimMismatchError,
    ClaimUnavailableError,
    claim_run,
    read_rematch_state,
    refresh_run_claim,
    release_run,
    verify_claim,
)
from voxint.adjudication.transcript import (
    TranscriptText,
    attributed_transcript,
)
from voxint.adjudication.turns import load_turn_inputs, project_turns, walk_lines
from voxint.adjudication.voice_names import run_voice_names
from voxint.api.annotation_view import annotation_limits, annotations_payload
from voxint.api.csrf import (
    CSRF_ANNOTATION_TAGS,
    CSRF_ASSETS_CANCEL,
    CSRF_ASSETS_GENERATE,
    CSRF_CLAIM,
    CSRF_CLIP_EXTRACT,
    CSRF_NOTES,
    CSRF_TRANSLATION_CANCEL,
    CSRF_TRANSLATION_GENERATE,
    mint_csrf_token,
)
from voxint.api.editor_query import MediaDetail, media_detail
from voxint.api.export_menu import ExportMenuFacts, export_menu_facts
from voxint.api.heard_names_view import heard_name_payloads
from voxint.api.languages import LANGUAGE_NAMES, language_label
from voxint.api.palette import PaletteCommand, palette_actions
from voxint.api.playback import MediaResolutionError, playback_capability, resolve_servable_media
from voxint.api.presentation import friendly_media_label
from voxint.api.routers.deps import (
    _TRANSLATION_ACTIVE_STATUSES,
    OperatorDep,
    SessionDep,
    _get_media_gate,
    _reject_if_archived,
    _require_csrf,
    require_onboarded,
    templates,
)
from voxint.api.routers.jobs import DegradedService, current_service_outage
from voxint.api.routers.legacy_runs import (
    _ASSET_KIND_TITLES,
    _finished_job_error,
    _run_assets_state,
)
from voxint.api.routers.speaker_writes import NOT_SPEAKER_WRITE
from voxint.api.run_progress import LIVE_STATUSES, RunProgress, load_run_progress
from voxint.api.speaker_colors import run_label_universe, speaker_palette
from voxint.api.speaker_timeline import build_speaker_timeline
from voxint.api.transcript_view import (
    _transcript_island_props,
    begin_read_snapshot,
    speaker_choices,
)
from voxint.api.tutorial_view import _tutorial_banner
from voxint.api.voice_suggestions import suggestion_fields, unnamed_suggestion_sources
from voxint.app_settings import get_app_settings, resolve_effective_translation_target_language
from voxint.config import Settings
from voxint.db.models import MediaItem, PipelineRun, RunStatus, Stage, UserRole
from voxint.enrichment.cleanup_jobs import cleanup_offered
from voxint.enrichment.translation_jobs import (
    active_or_last_job as active_or_last_translation_job,
)
from voxint.enrichment.translation_jobs import (
    normalized_language,
    translation_gates_open,
)
from voxint.enrichment.translations import current_translations
from voxint.export.service import marked_export_turns, omit_marks
from voxint.media.clips import (
    ClipBoundsError,
    ClipSourceError,
    cap_bounds,
    read_clip_frames,
    read_total_frames,
    resolve_sample_bounds,
    write_clip_wav,
)
from voxint.media.normalize import TARGET_SAMPLE_RATE
from voxint.media.purge_data import TOMBSTONE_PREFIX
from voxint.pipeline.enhancement_outcome import enhancement_summary
from voxint.speakers.matching import eligible_label_vectors, gates_from_settings
from voxint.speakers.same_voice import same_voice_shapes
from voxint.speakers.sample_problems import voice_sample_problems
from voxint.speakers.voice_sample import (
    VOICE_SAMPLE_MAX_SECONDS,
    voice_sample_availability,
    voice_sample_candidates,
)
from voxint.tutorial.seed import TUTORIAL_SOURCE_PATH
from voxint.tutorial.steps import TutorialPage

router = APIRouter(dependencies=[Depends(require_onboarded)])


_OUTAGE_PHASES = frozenset({"waiting_to_start", "waiting_for_worker", "running"})
_STAGE_VALUES = frozenset(stage.value for stage in Stage)


def _progress_outage(
    session: Session, settings: Settings, run: PipelineRun, progress: RunProgress
) -> DegradedService | None:
    """The model-service banner for a run still waiting or working (#893).

    Only services a remaining step needs count, from the run's current step on
    (all of them before the first step starts), so a run past Transcribe is not
    warned about a down transcriber.
    """
    if progress.phase not in _OUTAGE_PHASES:
        return None
    stage = Stage(run.current_stage) if run.current_stage in _STAGE_VALUES else None
    return current_service_outage(session, settings, from_stage=stage)


def _progress_roles(request: Request) -> dict[str, bool]:
    """What the progress card may tell this user to do.

    The Status page is admin-only, and Resume/retry need a role that can
    write; in single-operator mode the operator is both.
    """
    settings: Settings = request.app.state.settings
    user = getattr(request.state, "current_user", None)
    if not settings.voxint_multi_user:
        return {"progress_is_admin": True, "progress_can_write": True}
    role = getattr(user, "role", None)
    return {
        "progress_is_admin": role == UserRole.ADMIN.value,
        "progress_can_write": role is not None and role != UserRole.VIEWER.value,
    }


def _progress_run_id(detail: MediaDetail) -> uuid.UUID | None:
    """The run whose progress the page shows in place of the editor, if any.

    A selected run that has not completed is shown as-is. With no selection
    (no completed run and no ``?run=``), the newest live run wins, then the
    newest unarchived run, so a failed or cancelled first run says so plainly.
    An archived run is the last resort: it is hidden from the run lists and
    cannot be retried.
    """
    if detail.selected_run is not None:
        if detail.selected_run.status == RunStatus.COMPLETED.value:
            return None
        return detail.selected_run.id
    for candidates in (
        [e for e in detail.chooser if e.status in LIVE_STATUSES],
        [e for e in detail.chooser if not e.archived],
        detail.chooser,
    ):
        if candidates:
            return candidates[0].id
    return None


@router.get("/media/{media_id}/editor", name="media_detail", openapi_extra=NOT_SPEAKER_WRITE)
def media_detail_page(
    media_id: uuid.UUID,
    request: Request,
    operator: OperatorDep,
    session: SessionDep,
    run: uuid.UUID | None = None,
    token: uuid.UUID | None = None,
) -> Response:
    """The media detail page with run selection and transcript display.

    Defaults to the latest completed run; ``?run=`` overrides. An optional
    ``?token=`` is verified against the selected run for edit capability;
    stale or absent tokens render read-only.
    """
    detail = media_detail(session, media_id, run_override=run)
    if detail is None:
        raise HTTPException(status_code=404, detail="not found")

    settings: Settings = request.app.state.settings
    # A fully deleted recording's path is scrubbed (#901): name it plainly.
    fully_deleted = detail.media.source_path.startswith(TOMBSTONE_PREFIX)
    media_label = (
        "Deleted recording"
        if fully_deleted
        else friendly_media_label(None, detail.media.source_path)
    )

    # A recording in the trash or permanently deleted shows no transcript,
    # claim or downloads (#901): a plain page says where it went instead.
    media_row = session.get(MediaItem, media_id)
    gone = media_gone(media_row) if media_row is not None else None
    if gone is not None:
        return templates.TemplateResponse(
            request,
            "editor/gone.html",
            {
                "request": request,
                "media_label": media_label,
                "gone": gone,
                "fully_deleted": fully_deleted,
                # The bundled tour's recording says what restoring it gives back.
                "tutorial_media": media_row is not None
                and media_row.source_path == TUTORIAL_SOURCE_PATH,
                "active_nav": "media",
            },
            status_code=410 if gone == "purged" else 200,
        )

    island_props: dict[str, object] | None = None
    verified_n = 0
    total = 0
    selected_run_obj: PipelineRun | None = None
    claim_valid = False
    speaker_timeline = None
    assets = None
    menu_facts: ExportMenuFacts | None = None

    if detail.selected_run is not None:
        run_id = detail.selected_run.id
        # The editor's state in one snapshot (slice 3): its lines, split
        # revisions, pieces tokens and progress must agree, or a piece edit
        # committing mid-build pairs old text with a token that covers it.
        begin_read_snapshot(session)
        selected_run_obj = session.get(PipelineRun, run_id)
        if selected_run_obj is None:
            raise HTTPException(status_code=404, detail="not found")

        if detail.selected_run.status == RunStatus.COMPLETED.value:
            # Labels and lines are one snapshot no re-match split (#935), and
            # the editor gets the rematchSeq it was read at. The REPEATABLE
            # READ snapshot above already guarantees that; the rebuild loop
            # stays as the check it was before (it finds nothing to redo).
            rematch = read_rematch_state(session, run_id)
            for _attempt in range(SNAPSHOT_RETRIES + 1):
                speaker_timeline = build_speaker_timeline(session, run_id)
                assets = _run_assets_state(session, settings, run_id)
                if token is not None:
                    try:
                        verify_claim(session, run_id, token)
                        claim_valid = True
                    except ClaimMismatchError:
                        token = None

                lines = attributed_transcript(session, run_id, text=TranscriptText.CORRECTED)
                palette = speaker_palette(run_label_universe(session, run_id))
                verified_n, total = verified_progress(session, run_id)
                capability = playback_capability(
                    session, selected_run_obj, settings, _get_media_gate(request)
                )

                # One turn walk feeds both the editor's turn notes and the
                # download menu's unnamed-voice note. The turn notes follow the
                # editor's own downloads, which apply the Omit marks (#872).
                turn_states, spans, emissions = load_turn_inputs(session, run_id)
                turns = project_turns(emissions, spans, turn_states, text=TranscriptText.CORRECTED)
                island_props = _transcript_island_props(
                    session, run_id, lines, palette, capability, settings,
                    export_turns=marked_export_turns(
                        emissions,
                        walk_lines(emissions, turns, text=TranscriptText.CORRECTED),
                        omit_marks(session, run_id),
                    ),
                )
                menu_facts = export_menu_facts(
                    session, selected_run_obj, emissions, turns, count_marks=True,
                )
                island_props["mediaId"] = str(media_id)
                island_props["reviewToken"] = str(token) if claim_valid else None
                island_props["initialProgress"] = {
                    "verified": verified_n,
                    "total": total,
                }
                island_props["speakers"] = speaker_choices(session)

                ann_payload = annotations_payload(session, run_id, [])
                island_props["annotations"] = ann_payload["annotations"]
                island_props["annotationTags"] = ann_payload["tags"]
                island_props["annotationLimits"] = annotation_limits()
                states = label_states(session, run_id, gates=gates_from_settings(settings))
                names = run_voice_names(session, run_id, states=states)
                heard = heard_name_payloads(
                    session, selected_run_obj, states, settings, lines, names
                )
                suggestion_sources = unnamed_suggestion_sources(
                    session, selected_run_obj, states, names.placeholder_labels
                )
                gates = gates_from_settings(settings)
                eligible = eligible_label_vectors(session, run_id, gates)
                sample_problems = voice_sample_problems(session, run_id, gates, eligible)
                clears = clear_views(session, run_id)
                same_voice = same_voice_shapes(session, states, names, eligible, gates)
                name_undos = live_name_undos(session, run_id, states)
                saved_from = saved_elsewhere(
                    session, selected_run_obj.media_item_id, names.placeholder_labels
                )
                island_props["labelStates"] = [
                    {
                        "label": s.label,
                        "displayName": names.label(s, s.label),
                        "paletteIndex": palette.get(s.label),
                        "turnCount": s.turn_count,
                        "totalSeconds": s.total_seconds,
                        "resolution": s.resolution.value,
                        "speakerId": str(s.speaker_id) if s.speaker_id else None,
                        # An unnamed saved voice goes by its number here; its
                        # stored name is a search key only, never shown (#935).
                        "speakerName": (
                            names.plain(s, s.label)
                            if names.unnamed_saved(s) is not None
                            else s.speaker_name
                        ),
                        "speakerSearchName": (
                            s.speaker_name if names.unnamed_saved(s) is not None else None
                        ),
                        "cosineConfidence": s.cosine_confidence,
                        "cosineSpeakerId": (
                            str(s.cosine_speaker_id) if s.cosine_speaker_id else None
                        ),
                        "cosineSpeakerName": s.cosine_speaker_name,
                        "cosineGrounded": s.cosine_grounded,
                        "llmHintName": s.llm_hint_name,
                        "band": s.band.value if s.band else None,
                        "bandReason": s.band_reason,
                        "candidatePromptAllowed": s.candidate_prompt_allowed,
                        "candidateSpeakerId": (
                            str(s.candidate_speaker_id) if s.candidate_speaker_id else None
                        ),
                        "candidateSpeakerName": s.candidate_speaker_name,
                        **suggestion_fields(
                            suggestion_sources.get(s.candidate_speaker_id)
                            if s.candidate_speaker_id else None
                        ),
                        "matchDecision": s.match_decision,
                        "matchReason": s.match_reason,
                        "matchSimilarity": s.match_similarity,
                        "matchMargin": s.match_margin,
                        "matchVoteAgreement": s.match_vote_agreement,
                        "matchEligibleSeconds": s.match_eligible_seconds,
                        "heardName": heard.get(s.label),
                        "displayQualifier": names.label_qualifier(s),
                        # Whether this shows an unnamed auto-saved voice by this
                        # recording's own "Voice N" (#880), and where it was
                        # saved when that is another recording (#935). Its
                        # stored name is never sent.
                        "unnamedSaved": names.unnamed_saved(s) is not None,
                        "savedFrom": (
                            saved_from.get(unnamed)
                            if (unnamed := names.unnamed_saved(s)) is not None
                            else None
                        ),
                        # Why the voice can't be saved as a new person, or None
                        # (#880): the card says so before a name is typed.
                        "sampleProblem": sample_problems.get(s.label),
                        # Whether "Clear my ruling" applies, and why it would be
                        # refused (#901).
                        "clearRuling": clear_ruling_shape(clears.get(s.label)),
                        # The voice here it sounds like (slice 9), or None.
                        "sameVoiceAs": same_voice.get(s.label),
                        # The naming or rename made here the card can still
                        # undo, after a reload too (#935).
                        "nameUndo": (
                            name_undos[s.label].to_json() if s.label in name_undos else None
                        ),
                    }
                    for s in states
                ]
                after = read_rematch_state(session, run_id)
                # Still moving after the last rebuild: keep the older value,
                # so the editor refetches on its next heartbeat.
                if after.seq == rematch.seq or _attempt == SNAPSHOT_RETRIES:
                    break
                rematch = after
            # The loop body always runs, so the props are set.
            assert island_props is not None
            island_props.update(rematch.to_json())

            if claim_valid:
                island_props["tagCsrf"] = mint_csrf_token(
                    request.app.state.csrf_secret, CSRF_ANNOTATION_TAGS
                )
                island_props["clipCsrf"] = mint_csrf_token(
                    request.app.state.csrf_secret, CSRF_CLIP_EXTRACT
                )

            translate_row = get_app_settings(session)
            if translation_gates_open(settings, translate_row):
                detected = normalized_language(selected_run_obj.detected_language)
                preferred = normalized_language(
                    resolve_effective_translation_target_language(translate_row, settings)
                )
                translate_job = active_or_last_translation_job(session, run_id)
                default_target = (
                    preferred if preferred is not None and preferred != detected else None
                )
                island_props["translate"] = {
                    "csrf": mint_csrf_token(
                        request.app.state.csrf_secret, CSRF_TRANSLATION_GENERATE
                    ),
                    "defaultTarget": default_target,
                    "defaultTargetLabel": (
                        language_label(default_target) if default_target else None
                    ),
                    "active": translate_job is not None
                    and translate_job.status in _TRANSLATION_ACTIVE_STATUSES,
                    "hasTranslation": bool(current_translations(session, run_id)),
                    "activeJobId": str(translate_job.id)
                    if translate_job is not None
                    and translate_job.status in _TRANSLATION_ACTIVE_STATUSES
                    else None,
                    "csrfCancel": mint_csrf_token(
                        request.app.state.csrf_secret, CSRF_TRANSLATION_CANCEL
                    )
                    if translate_job is not None
                    and translate_job.status in _TRANSLATION_ACTIVE_STATUSES
                    else None,
                    "transcriptUrl": f"/runs/{run_id}/transcript?read=1",
                    "languageOptions": [
                        {"code": code, "name": name}
                        for code, name in sorted(LANGUAGE_NAMES.items(), key=lambda item: item[1])
                        if code != detected
                    ],
                    "detectedLanguage": detected,
                }
            else:
                island_props["translate"] = None

    if island_props is not None:
        island_props["claimCsrf"] = mint_csrf_token(request.app.state.csrf_secret, CSRF_CLAIM)
        island_props["multiUser"] = settings.voxint_multi_user
        if assets is not None:
            island_props["assetControls"] = {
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
                        "jobError": _finished_job_error(
                            entry["job"], active=entry["job_active"]
                        ),
                    }
                    for entry in assets["kinds"]
                ],
                "csrfGenerate": mint_csrf_token(
                    request.app.state.csrf_secret, CSRF_ASSETS_GENERATE
                ),
                "csrfCancel": mint_csrf_token(request.app.state.csrf_secret, CSRF_ASSETS_CANCEL),
            }

    progress: RunProgress | None = None
    progress_outage: DegradedService | None = None
    progress_run_id = _progress_run_id(detail)
    if progress_run_id is not None:
        progress_run = session.get(PipelineRun, progress_run_id)
        if progress_run is not None:
            progress = load_run_progress(session, progress_run, now=datetime.now(tz=UTC))
            progress_outage = _progress_outage(session, settings, progress_run, progress)

    run_id_for_tutorial = detail.selected_run.id if detail.selected_run else None
    # #769: say so when the newest clean-up pass left segments unprocessed.
    enhancement = (
        enhancement_summary(session, detail.selected_run.id) if detail.selected_run else None
    )
    if enhancement is not None and enhancement.complete:
        enhancement = None
    tutorial = _tutorial_banner(
        request,
        session,
        page=TutorialPage.EDITOR,
        run_id=run_id_for_tutorial,
        token=token if claim_valid else None,
    )

    return templates.TemplateResponse(
        request,
        "editor/detail.html",
        {
            "request": request,
            "detail": detail,
            "enhancement": enhancement,
            "menu_facts": menu_facts,
            "media_label": media_label,
            "selected_run": selected_run_obj,
            "source_metadata": selected_run_obj.media_item.source_metadata
            if selected_run_obj
            else None,
            "operator_notes": selected_run_obj.operator_notes if selected_run_obj else None,
            "csrf_notes": mint_csrf_token(request.app.state.csrf_secret, CSRF_NOTES)
            if selected_run_obj
            else None,
            "speaker_timeline": speaker_timeline,
            "cleanup_offered": (
                cleanup_offered(session, settings, selected_run_obj.id)
                if selected_run_obj
                else False
            ),
            "island_props": island_props,
            "token": token if claim_valid else None,
            "progress": {"verified": verified_n, "total": total},
            "run_progress": progress,
            "progress_outage": progress_outage,
            **_progress_roles(request),
            "active_nav": "media",
            "tutorial": tutorial,
            "palette_actions": palette_actions(
                PaletteCommand("Download transcript", "#export-menu", "action", "d"),
            ),
        },
    )


@router.get("/media/{media_id}/editor/progress")
def editor_run_progress(
    media_id: uuid.UUID,
    run: uuid.UUID,
    request: Request,
    operator: OperatorDep,
    session: SessionDep,
    seen: str | None = None,
) -> Response:
    """The polled run-progress card for a run of this media item.

    ``seen`` is the run status the polling card was rendered with. When the
    run has completed, or its status differs from ``seen``, an htmx poll gets
    ``HX-Refresh`` so the whole page re-renders: the editor for a completed
    run, and status chips that match the card otherwise. The body still
    renders (with a transcript link once completed) for a non-htmx caller.
    Failed and cancelled renders carry no poll attributes.
    """
    pipeline_run = session.get(PipelineRun, run)
    if pipeline_run is None or pipeline_run.media_item_id != media_id:
        raise HTTPException(status_code=404, detail="not found")
    progress = load_run_progress(session, pipeline_run, now=datetime.now(tz=UTC))
    settings: Settings = request.app.state.settings
    response = templates.TemplateResponse(
        request,
        "editor/_run_progress.html",
        {
            "request": request,
            "progress": progress,
            "progress_outage": _progress_outage(session, settings, pipeline_run, progress),
            "media_id": media_id,
            **_progress_roles(request),
        },
    )
    changed = seen is not None and seen != progress.status
    if request.headers.get("HX-Request") == "true" and (
        progress.phase == "completed" or changed
    ):
        response.headers["HX-Refresh"] = "true"
    return response


@router.post("/media/{media_id}/editor/claim")
def editor_claim(
    media_id: uuid.UUID,
    request: Request,
    operator: OperatorDep,
    session: SessionDep,
    run_id: Annotated[uuid.UUID, Form()],
    csrf_token: Annotated[str | None, Form()] = None,
    tutorial: Annotated[str | None, Form()] = None,
) -> Response:
    """Claim a run for editing from the editor island (ADR 0004).

    CSRF-gated (no prior token exists to guard the POST). Returns the
    claim token as JSON so the island can adopt it without a page reload.

    When the ``tutorial`` form field carries a step name (from the guided-
    tutorial banner's claim form), the response is a redirect to the editor
    page with the token and next tutorial step in the query string, matching
    the server-rendered flow the tutorial banner expects.
    """
    _require_csrf(request, CSRF_CLAIM, csrf_token)
    run = session.get(PipelineRun, run_id)
    if run is None or run.media_item_id != media_id:
        raise HTTPException(status_code=404, detail="not found")
    _reject_if_archived(run)
    gone = media_gone(run.media_item)
    if gone is not None:
        raise HTTPException(status_code=409, detail=media_gone_text(gone))
    settings: Settings = request.app.state.settings
    try:
        token = claim_run(
            session,
            run_id,
            reviewer=operator,
            ttl_seconds=settings.review_claim_ttl_seconds,
        )
    except ClaimUnavailableError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc

    if tutorial:
        return RedirectResponse(
            f"/media/{media_id}/editor?run={run_id}&token={token}&tutorial={tutorial}",
            status_code=303,
        )

    return JSONResponse(
        {
            "token": str(token),
            "tagCsrf": mint_csrf_token(request.app.state.csrf_secret, CSRF_ANNOTATION_TAGS),
            "clipCsrf": mint_csrf_token(request.app.state.csrf_secret, CSRF_CLIP_EXTRACT),
        }
    )


@router.post("/media/{media_id}/editor/refresh", openapi_extra=NOT_SPEAKER_WRITE)
def editor_refresh(
    media_id: uuid.UUID,
    request: Request,
    operator: OperatorDep,
    session: SessionDep,
    run_id: Annotated[uuid.UUID, Form()],
    token: Annotated[uuid.UUID, Form()],
    csrf_token: Annotated[str | None, Form()] = None,
) -> JSONResponse:
    """Extend the active editor claim's TTL, and tell the editor the run's
    ``rematchSeq``: when it moved, the editor refetches its labels (#935)."""
    _require_csrf(request, CSRF_CLAIM, csrf_token)
    run = session.get(PipelineRun, run_id)
    if run is None or run.media_item_id != media_id:
        raise HTTPException(status_code=404, detail="not found")
    _reject_if_archived(run)
    settings: Settings = request.app.state.settings
    try:
        # The re-match state comes from the UPDATE itself, never the row
        # loaded above, which may predate a re-match this call waited on.
        rematch = refresh_run_claim(
            session,
            run_id,
            token,
            ttl_seconds=settings.review_claim_ttl_seconds,
        )
    except ClaimMismatchError as exc:
        raise HTTPException(
            status_code=409,
            detail=str(exc),
            headers={"X-Voxint-Conflict": "claim"},
        ) from exc
    return JSONResponse({"ok": True, **rematch.to_json()})


@router.post("/media/{media_id}/editor/release", openapi_extra=NOT_SPEAKER_WRITE)
def editor_release(
    media_id: uuid.UUID,
    operator: OperatorDep,
    session: SessionDep,
    run_id: Annotated[uuid.UUID, Form()],
    token: Annotated[uuid.UUID, Form()],
) -> Response:
    """Release a held claim from the editor island."""
    run = session.get(PipelineRun, run_id)
    if run is None or run.media_item_id != media_id:
        raise HTTPException(status_code=404, detail="not found")
    try:
        release_run(session, run_id, token)
    except ClaimMismatchError:
        return Response(status_code=204)
    except ClaimUnavailableError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return JSONResponse({"released": True})


@router.get("/media/{media_id}/editor/voice-samples")
def editor_voice_samples(
    media_id: uuid.UUID,
    operator: OperatorDep,
    session: SessionDep,
) -> JSONResponse:
    """List canonical identities with confirmed audio in another recording."""
    if session.get(MediaItem, media_id) is None:
        raise HTTPException(status_code=404, detail="not found")
    availability = voice_sample_availability(session, exclude_media_id=media_id)
    return JSONResponse({"speakerIds": sorted(str(speaker) for speaker in availability)})


@router.get("/media/{media_id}/editor/voice-sample/{speaker_id}")
def editor_voice_sample(
    media_id: uuid.UUID,
    speaker_id: uuid.UUID,
    request: Request,
    operator: OperatorDep,
    session: SessionDep,
) -> Response:
    """Serve a bounded, metadata-free WAV from the first playable candidate."""
    if session.get(MediaItem, media_id) is None:
        raise HTTPException(status_code=404, detail="not found")
    settings: Settings = request.app.state.settings
    found = False
    max_frames = int(VOICE_SAMPLE_MAX_SECONDS * TARGET_SAMPLE_RATE)
    for candidate in voice_sample_candidates(
        session, exclude_media_id=media_id, speaker_id=speaker_id
    ):
        found = True
        if candidate.availability == "gone":
            continue
        try:
            source, _ = resolve_servable_media(
                session, candidate.run_id, settings, _get_media_gate(request)
            )
            try:
                total = read_total_frames(source)
                bounds = cap_bounds(
                    resolve_sample_bounds(*candidate.window, total, max_clip_frames=max_frames + 1),
                    max_frames,
                )
                frames = read_clip_frames(source, bounds)
            finally:
                source.close()
        except (MediaResolutionError, ClipSourceError, ClipBoundsError):
            continue
        dest = io.BytesIO()
        write_clip_wav(dest, frames)
        return Response(
            dest.getvalue(),
            media_type="audio/wav",
            headers={"Content-Disposition": "inline", "Cache-Control": "no-store"},
        )
    raise HTTPException(
        status_code=410 if found else 404,
        detail="voice_sample_gone" if found else "no_voice_sample",
    )
