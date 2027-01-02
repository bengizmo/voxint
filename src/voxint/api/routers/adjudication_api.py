"""Run-scoped adjudication API: segment mutations, speaker decisions,
merge, enrollment, transcript exports, and annotations.

Extracted from the legacy review router (issue #158). The mutation
endpoints keep their ``/review/{run_id}/...`` URLs — "review" names the
adjudication domain, not the retired page UI.
"""

from __future__ import annotations

import json
import logging
import shutil
import tempfile
import uuid
import zipfile
from collections.abc import Iterator, Mapping, Sequence
from datetime import UTC, datetime, timedelta
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, Form, HTTPException, Query, Request
from fastapi.responses import JSONResponse, RedirectResponse, Response, StreamingResponse
from sqlalchemy import select
from sqlalchemy.orm import Session
from starlette.background import BackgroundTask

from voxint.activity import record_speaker_identified, record_speaker_merge
from voxint.adjudication.annotations import (
    TIMING_WORD,
    AnnotationError,
    AnnotationIdempotencyError,
    AnnotationNotFoundError,
    AnnotationStaleError,
    AnnotationTagConflictError,
    AnnotationValidationError,
    CaptureEndpoint,
    CapturePayload,
    ResolvedAnnotation,
    annotations_for_run,
    capture_annotation,
    clip_lines_for_export,
    create_tag,
    derive_live_anchor,
    list_tags,
    live_annotation_or_404,
    load_covered_segments,
    normalize_note,
    reanchor_annotation,
    refresh_annotation,
    resolve_annotation_spans,
    resolve_tag_names,
    resolved_order_key,
    soft_delete_annotation,
    stored_anchor_from_derived,
    stored_anchor_from_row,
    tags_for_annotations,
    update_annotation,
    update_tag,
)
from voxint.adjudication.clear_ruling import (
    NONCE_PATTERN as CLEAR_NONCE_PATTERN,
)
from voxint.adjudication.clear_ruling import (
    ClearRulingError,
    ClearStaleError,
    ClearView,
    clear_label_ruling,
    clear_ruling_shape,
    clear_views,
)
from voxint.adjudication.enrollment import (
    EnrollmentError,
    enroll_new_speaker,
    remember_label_sample,
)
from voxint.adjudication.learned_corrections import observe_segment_edit
from voxint.adjudication.ledger import (
    ConflictingReplayError,
    WordRangeError,
    decision_exists,
    record_decision,
)
from voxint.adjudication.merge import (
    MergeConflictError,
    MergeError,
    MergeNamingChanged,
    apply_merge,
    check_new_person_sample,
    merge_moves,
    plan_merge_naming,
    preview_merge,
    undo_inline_merge,
)
from voxint.adjudication.naming import (
    NameTakenError,
    NameUndoView,
    NamingConfirmRequired,
    NamingError,
    NamingOutcome,
    NamingPlan,
    NamingPlanChanged,
    TooLittleSpeechError,
    UndoWindows,
    asset_report_text,
    live_name_undos,
    name_label,
    placeholder_label,
    plan_naming,
    plan_rename,
    rename_speaker_recorded,
    undo_naming,
)
from voxint.adjudication.piece_state import (
    PieceConflictError,
    PieceLineEditedError,
    PieceTextTooLongError,
    line_pieces_verified,
    piece_view,
    save_piece_text,
    set_line_pieces_verified,
    set_piece_verified,
)
from voxint.adjudication.piece_text import applied_rows, derived_pieces, live_rows
from voxint.adjudication.placeholder_title import saved_elsewhere
from voxint.adjudication.resolver import (
    LabelState,
    label_states,
)
from voxint.adjudication.review_state import set_correction, set_verified, verified_progress
from voxint.adjudication.slots import (
    ClaimMismatchError,
    ClaimUnavailableError,
    bracketed_snapshot,
    claim_run,
    read_rematch_state,
    refresh_run_claim,
    release_run,
    verify_claim,
)
from voxint.adjudication.split_join import (
    RESERVED_KEY_PREFIXES,
    JoinTooLongError,
    SplitDriftError,
    join_boundary,
    join_revision,
    join_split,
    join_undoable,
    split_revision,
    undo_join,
)
from voxint.adjudication.split_join import pieces_token as pieces_token_of
from voxint.adjudication.splits import (
    UNSPLITTABLE_NO_TIMINGS,
    CutInEditedPieceError,
    SplitReplayConflictError,
    UnsplittableError,
    active_cut_indices,
    record_split,
    splittable_words,
    unsplittable_reason,
)
from voxint.adjudication.transcript import (
    TranscriptLine,
    TranscriptText,
    attributed_transcript,
    effective_text,
    parse_transcript_text,
)
from voxint.adjudication.turns import (
    UNMARKABLE_NO_TIMINGS,
    emission_anchors,
    load_turn_inputs,
)
from voxint.adjudication.undo import (
    UndoArchivedSpeakerError,
    UndoDriftError,
    UndoError,
    UndoExpiredError,
    undo_decision,
    undo_enrollment,
    undo_segment_decision,
)
from voxint.adjudication.voice_names import VoiceNames, run_voice_names
from voxint.adjudication.word_marks import effective_marks, record_word_mark, undo_word_mark
from voxint.api.annotation_view import (
    annotation_shapes as _annotation_shapes,
)
from voxint.api.annotation_view import (
    annotations_payload as _annotations_payload,
)
from voxint.api.annotation_view import (
    tag_shape as _tag_shape,
)
from voxint.api.clip_service import (
    ClipServiceError,
    _confined_clip_path,
    clip_download_filename,
    generate_or_adopt_clip,
    resolve_servable_clip,
)
from voxint.api.csrf import (
    CSRF_ANNOTATION_TAGS,
    CSRF_CLAIM,
    CSRF_CLIP_EXTRACT,
)
from voxint.api.export_filenames import export_disposition
from voxint.api.heard_names_view import heard_name_payloads
from voxint.api.languages import LANGUAGE_NAMES, language_label
from voxint.api.model_provenance import select_run_model_identity
from voxint.api.routers.deps import (
    _TRANSLATION_ACTIVE_STATUSES,
    CurrentUserDep,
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
from voxint.api.routers.deps import run_source_title as _run_source_title
from voxint.api.routers.speaker_writes import (
    NOT_SPEAKER_WRITE,
    REMATCHED_DETAIL,
    REMATCHED_HEADERS,
    SPEAKER_WRITE,
    reload_response,
)
from voxint.api.transcript_view import (
    _run_island_segments,
    _run_reconcile_response,
    _segment_child_ranges,
    _segment_is_corrected,
    _segment_is_split,
    begin_read_snapshot,
    begin_refusal_snapshot,
    ensure_read_snapshot,
    speaker_choices,
)
from voxint.api.voice_suggestions import (
    UnnamedSuggestion,
    suggestion_fields,
    unnamed_suggestion_sources,
)
from voxint.api.word_marks_view import build_word_marks_payload
from voxint.app_settings import (
    get_app_settings,
    ready_tutorial_run_id,
    resolve_effective_enrichment_names_enabled,
    resolve_run_filler_list,
)
from voxint.config import Settings
from voxint.db.models import (
    MAX_CORRECTED_TEXT_CHARS,
    AdjudicationDecision,
    AnnotationTag,
    ArtifactKind,
    AudioArtifact,
    ClaimField,
    Decision,
    EnrichmentCandidate,
    PipelineRun,
    ProfileDecision,
    SegmentReviewState,
    SegmentSplitBoundary,
    SegmentWordMark,
    Speaker,
    StageRun,
    TranscriptAnnotation,
    TranscriptSegment,
    WordMarkAction,
)
from voxint.enrichment.cleanup_jobs import active_or_last_job as active_or_last_cleanup_job
from voxint.enrichment.cleanup_jobs import is_active as cleanup_job_active
from voxint.enrichment.cleanups import (
    CLEANED_TEXT,
    cleanup_omits,
    cleanup_texts,
    current_cleanup,
)
from voxint.enrichment.producers.names import NameProducerError, run_offline_name_producer
from voxint.enrichment.review import ConflictingReplayError as EnrichmentReplayError
from voxint.enrichment.review import (
    StaleCandidateError,
    record_profile_decision,
)
from voxint.enrichment.translation_jobs import active_or_last_job as active_or_last_translation_job
from voxint.enrichment.translation_jobs import normalized_language
from voxint.enrichment.translations import (
    TranslationError,
    current_translation,
    load_translation_source,
    translation_source_hash,
    translation_texts,
)
from voxint.export import (
    ANNOTATION_BULK_SEPARATOR,
    ANNOTATION_MEDIA_TYPES,
    MEDIA_TYPES,
    TranscriptFormat,
    annotation_pull_quote,
)
from voxint.export.filler_lists import FillerListError
from voxint.export.fillers import UnplaceableWordMarkError
from voxint.export.manifest import (
    ClipRef,
    QuoteLine,
    StageProvenance,
    StageRole,
    build_quote_bundle,
    build_quote_manifest,
)
from voxint.export.service import (
    CleanedVariant,
    ExportOptionError,
    TranslationMismatchError,
    TxtProfile,
    WordMarkPlacementError,
    parse_fillers,
    parse_marks,
    parse_repeats,
    parse_style,
    render_run_rttm,
    render_run_transcript,
)
from voxint.speakers.matching import eligible_label_vectors, gates_from_settings
from voxint.speakers.roster import is_active as roster_is_active
from voxint.speakers.roster import new_person_name
from voxint.speakers.same_voice import same_voice_shapes
from voxint.speakers.sample_problems import (
    naming_refusal_text,
    voice_sample_problems,
)

logger = logging.getLogger(__name__)


router = APIRouter(dependencies=[Depends(require_onboarded), Depends(hidden_run_guard)])


# Response header marking a 409 as a lost/again-taken claim (issue #59), so the
# island can distinguish it from a segment-STATE 409 the same route raises (a
# non-child range, an already-split parent). A claim loss must stop the review
# loop and prompt a re-claim; a state conflict shows an inline reason and keeps
# the claim. The value is opaque; only presence + "claim" matters to the client.
_CLAIM_CONFLICT_HEADERS = {"X-Voxint-Conflict": "claim"}

# Why an edited line can't be split, in the console's words (#872). Split cuts
# at the stored word timings, which match the words as first heard; an edit's
# free-form text can't be divided across them.
EDITED_LINE_SPLIT_REASON = (
    "You changed the words in this line. Split cuts the line at the words as "
    "they were first heard, so undo your edit before you split it."
)


def _claim_conflict(exc: ClaimMismatchError) -> HTTPException:
    """The 409 for a lost claim, always marked: a route that can also raise a
    plain 409 (a merge whose preview drifted, a conflicting replay) must never
    be read as a claim loss, and vice versa (issue #728)."""
    return HTTPException(status_code=409, detail=str(exc), headers=_CLAIM_CONFLICT_HEADERS)


# Annotation-layer 409 markers (issue #86), mirroring _CLAIM_CONFLICT_HEADERS so
# the console can tell a stale-quote/anchor conflict, a replayed-nonce idempotency
# conflict, and a duplicate tag name apart from a lost claim. The taxonomy lives in
# docs/annotations.md ("API surface and error taxonomy").
_ANNOTATION_STALE_HEADERS = {"X-Voxint-Conflict": "stale"}
# A segment undo refused because the speaker it would restore is archived. Unlike
# drift, restoring that speaker lets the same undo succeed (issue #726).
_UNDO_ARCHIVED_SPEAKER_HEADERS = {"X-Voxint-Conflict": "archived-speaker"}
_ANNOTATION_IDEMPOTENCY_HEADERS = {"X-Voxint-Conflict": "idempotency"}
_ANNOTATION_TAG_CONFLICT_HEADERS = {"X-Voxint-Conflict": "duplicate-tag"}


def _annotation_http_error(exc: AnnotationError) -> HTTPException:
    """Map an annotation-domain error to its HTTP shape (docs/annotations.md error
    taxonomy). 422 validation, 404 not-found (fail closed — forged is not
    distinguished from missing), and three distinctly-marked 409s."""
    if isinstance(exc, AnnotationValidationError):
        return HTTPException(status_code=422, detail=str(exc))
    if isinstance(exc, AnnotationNotFoundError):
        return HTTPException(status_code=404, detail=str(exc))
    if isinstance(exc, AnnotationStaleError):
        return HTTPException(status_code=409, detail=str(exc), headers=_ANNOTATION_STALE_HEADERS)
    if isinstance(exc, AnnotationIdempotencyError):
        return HTTPException(
            status_code=409, detail=str(exc), headers=_ANNOTATION_IDEMPOTENCY_HEADERS
        )
    if isinstance(exc, AnnotationTagConflictError):
        return HTTPException(
            status_code=409, detail=str(exc), headers=_ANNOTATION_TAG_CONFLICT_HEADERS
        )
    # Defensive: an unmapped AnnotationError is a validation-class failure, never a 500.
    return HTTPException(status_code=422, detail=str(exc))


def _require_filter_tags_exist(session: Session, tag_ids: list[uuid.UUID]) -> None:
    """Fail closed (404) when a ``?tag=`` filter names a tag that does not exist — a
    mistyped or forged id (docs/annotations.md: an unknown tag is a 404, never
    silently indistinguishable from a valid filter that matched nothing)."""
    if not tag_ids:
        return
    found = set(
        session.execute(select(AnnotationTag.id).where(AnnotationTag.id.in_(tag_ids))).scalars()
    )
    missing = [t for t in tag_ids if t not in found]
    if missing:
        raise HTTPException(status_code=404, detail=f"unknown tag id {missing[0]}")


def _pull_quote_markdown(
    resolved: ResolvedAnnotation,
    lines: Sequence[TranscriptLine],
    *,
    source_title: str,
    tags: Sequence[str],
    note: str | None,
) -> str:
    """Assemble one highlight's pull-quote Markdown, refusing a stale or otherwise
    unresolvable highlight with a 409 ``X-Voxint-Conflict: stale`` (docs/annotations.md):
    the captured copy alone cannot reconstruct the live speaker attribution and
    per-line geometry a faithful quote needs, so the export never fabricates it from
    ``quote_text``."""
    clipped = clip_lines_for_export(resolved, lines)
    if (
        resolved.stale
        or not clipped
        or resolved.start_seconds is None
        or resolved.end_seconds is None
    ):
        raise HTTPException(
            status_code=409,
            detail="This highlight is stale. Refresh or re-anchor it, then export again.",
            headers=_ANNOTATION_STALE_HEADERS,
        )
    return annotation_pull_quote(
        clipped,
        source_title=source_title,
        start_seconds=resolved.start_seconds,
        end_seconds=resolved.end_seconds,
        timing_precision=resolved.timing_precision,
        tags=tags,
        note=note,
    )


def _capture_payload_from_form(
    start_segment_id: uuid.UUID,
    start_offset: int,
    start_child_word_start: int | None,
    start_child_word_end: int | None,
    end_segment_id: uuid.UUID,
    end_offset: int,
    end_child_word_start: int | None,
    end_child_word_end: int | None,
    client_quote: str,
) -> CapturePayload:
    """Assemble a :class:`CapturePayload` from the flat form sextuple (x2). The service
    normalizes direction and classifies; the route never picks the anchor kind."""
    return CapturePayload(
        start=CaptureEndpoint(
            segment_id=start_segment_id,
            offset=start_offset,
            child_word_start=start_child_word_start,
            child_word_end=start_child_word_end,
        ),
        end=CaptureEndpoint(
            segment_id=end_segment_id,
            offset=end_offset,
            child_word_start=end_child_word_start,
            child_word_end=end_child_word_end,
        ),
        client_quote=client_quote,
    )


def _verify_annotation_claim(session: Session, run_id: uuid.UUID, token: uuid.UUID) -> PipelineRun:
    """Gate a run-scoped annotation write. An unknown run is a 404 (docs/annotations.md
    fail-closed taxonomy, checked before the claim so a missing run never masquerades
    as a claim conflict); a lost claim is a 409 marked ``X-Voxint-Conflict: claim`` so
    the island stops the loop and re-claims. Holds the row lock (``for_update``) so a
    concurrent re-claim serializes against the write."""
    _run_or_404(session, run_id)
    try:
        return verify_claim(session, run_id, token, for_update=True)
    except ClaimMismatchError as exc:
        raise HTTPException(
            status_code=409, detail=str(exc), headers=_CLAIM_CONFLICT_HEADERS
        ) from exc


def _label_state_shape(
    s: LabelState,
    names: VoiceNames,
    heard_name: dict[str, Any] | None = None,
    suggestion_from: UnnamedSuggestion | None = None,
    sample_problem: str | None = None,
    clear: ClearView | None = None,
    same_voice: dict[str, Any] | None = None,
    name_undo: NameUndoView | None = None,
    saved_from: Mapping[uuid.UUID, str] | None = None,
) -> dict[str, Any]:
    """One label's island/JSON shape (camelCase, matching the frontend SpeakerRail).

    ``displayName`` is the name the transcript shows, qualifier included;
    ``displayQualifier`` repeats the qualifier alone so a card can style it.
    ``unnamedSaved`` is whether ``displayName`` shows an unnamed auto-saved
    voice by this recording's own "Voice N" (#880); ``savedFrom`` is where it
    was saved, "Voice 1 in e-5min.wav", when that is another recording still
    shown (``saved_from``, :func:`saved_elsewhere`). Its stored name is never
    sent: one numbering system (#935).
    ``suggestion_from`` says how to name an unnamed suggested match: the
    recording it was saved from, or its number here (#872, #935,
    :func:`unnamed_suggestion_sources`). ``sample_problem``
    is why the voice has no voice sample to save as a new person, or None
    when it has one (#880, :func:`voice_sample_problems`). ``clear`` is
    whether "Clear my ruling" applies (#901, :func:`clear_views`).
    ``same_voice`` is the voice in this recording it sounds like (slice 9,
    :func:`same_voice_suggestions`). ``name_undo`` is the naming or rename
    made here that the card can still undo, after a reload too (#935,
    :func:`live_name_undos`).
    """
    unnamed = names.unnamed_saved(s)
    return {
        "label": s.label,
        "displayName": names.label(s, s.label),
        "turnCount": s.turn_count,
        "totalSeconds": s.total_seconds,
        "resolution": s.resolution.value,
        "speakerId": str(s.speaker_id) if s.speaker_id else None,
        # An unnamed saved voice goes by its number here; its stored name is a
        # search key only (the picker finds it by that), never shown (#935).
        "speakerName": names.plain(s, s.label) if unnamed is not None else s.speaker_name,
        "speakerSearchName": s.speaker_name if unnamed is not None else None,
        "cosineConfidence": s.cosine_confidence,
        "cosineSpeakerId": str(s.cosine_speaker_id) if s.cosine_speaker_id else None,
        "cosineSpeakerName": s.cosine_speaker_name,
        "cosineGrounded": s.cosine_grounded,
        "llmHintName": s.llm_hint_name,
        "band": s.band.value if s.band else None,
        "bandReason": s.band_reason,
        "candidatePromptAllowed": s.candidate_prompt_allowed,
        "candidateSpeakerId": str(s.candidate_speaker_id) if s.candidate_speaker_id else None,
        "candidateSpeakerName": s.candidate_speaker_name,
        **suggestion_fields(suggestion_from),
        "matchDecision": s.match_decision,
        "matchReason": s.match_reason,
        "matchSimilarity": s.match_similarity,
        "matchMargin": s.match_margin,
        "matchVoteAgreement": s.match_vote_agreement,
        "matchEligibleSeconds": s.match_eligible_seconds,
        "heardName": heard_name,
        "displayQualifier": names.label_qualifier(s),
        "unnamedSaved": unnamed is not None,
        "savedFrom": (saved_from or {}).get(unnamed) if unnamed is not None else None,
        "sampleProblem": sample_problem,
        "clearRuling": clear_ruling_shape(clear),
        "sameVoiceAs": same_voice,
        "nameUndo": name_undo.to_json() if name_undo is not None else None,
    }


def _labels_response(
    request: Request,
    session: Session,
    run: PipelineRun,
    *,
    undo: dict[str, Any] | None = None,
    include_speakers: bool = False,
    undone: dict[str, Any] | None = None,
    extra: dict[str, Any] | None = None,
    status_code: int = 200,
    headers: dict[str, str] | None = None,
) -> Response:
    """Return updated label states and segments for the editor island.
    ``undone`` reports what an undo restored (a rename's asset counts).

    The labels and lines are one snapshot no re-match split, with the
    ``rematchSeq`` they were read at (:func:`bracketed_snapshot`, #935): a
    route that committed before calling this no longer holds the run lock.
    The lines and the pieces tokens must agree (slice 3), so the build runs
    under the run lock or in one REPEATABLE READ snapshot
    (:func:`ensure_read_snapshot` says which)."""
    ensure_read_snapshot(session, run.id)
    payload, rematch = bracketed_snapshot(
        session, run.id, lambda: _labels_payload(request, session, run)
    )
    payload.update(rematch.to_json())
    if undo is not None:
        payload["undo"] = undo
    if include_speakers:
        payload["speakers"] = speaker_choices(session)
    if undone is not None:
        payload["undone"] = undone
    if extra:
        payload.update(extra)
    return JSONResponse(payload, status_code=status_code, headers=headers)


def _labels_payload(request: Request, session: Session, run: PipelineRun) -> dict[str, Any]:
    settings: Settings = request.app.state.settings
    states = label_states(session, run.id, gates=gates_from_settings(settings))
    verified_n, total = verified_progress(session, run.id)
    # One attributed walk feeds both the island's lines and the heard-name chip.
    lines = attributed_transcript(session, run.id, text=TranscriptText.CORRECTED)
    names = run_voice_names(session, run.id, states=states)
    heard = heard_name_payloads(session, run, states, settings, lines, names)
    sources = unnamed_suggestion_sources(session, run, states, names.placeholder_labels)
    gates = gates_from_settings(settings)
    eligible = eligible_label_vectors(session, run.id, gates)
    problems = voice_sample_problems(session, run.id, gates, eligible)
    clears = clear_views(session, run.id)
    same = same_voice_shapes(session, states, names, eligible, gates)
    undos = live_name_undos(session, run.id, states)
    saved_from = saved_elsewhere(session, run.media_item_id, names.placeholder_labels)
    payload: dict[str, Any] = {
        "labels": [
            _label_state_shape(
                s, names, heard.get(s.label),
                sources.get(s.candidate_speaker_id) if s.candidate_speaker_id else None,
                problems.get(s.label),
                clears.get(s.label),
                same.get(s.label),
                undos.get(s.label),
                saved_from,
            )
            for s in states
        ],
        "segments": _run_island_segments(session, run.id, lines),
        "progress": {"verified": verified_n, "total": total},
    }
    return payload


def _check_rematch_seen(
    request: Request, session: Session, run: PipelineRun, rematch_seen: int | None
) -> Response | None:
    """The mandatory precondition on a speaker write (#935), checked after
    the claim: None to go ahead, else the 409 to return with nothing written.
    A missing value is a tab from before the check (``reload``); a different
    one means a re-match changed the labels the operator was looking at
    (``rematched``, with the fresh labels so the editor can show what
    changed)."""
    if rematch_seen is None:
        return reload_response()
    if rematch_seen != run.rematch_seq:
        return _rematched_response(request, session, run)
    return None


def _rematched_response(request: Request, session: Session, run: PipelineRun) -> Response:
    """The 409 ``rematched`` with the fresh labels: nothing was written, so
    the answer is read in a fresh REPEATABLE READ snapshot (slice 3), whether
    or not the route took the run lock."""
    begin_refusal_snapshot(session)
    return _labels_response(
        request,
        session,
        run,
        include_speakers=True,
        extra={"detail": REMATCHED_DETAIL},
        status_code=409,
        headers=REMATCHED_HEADERS,
    )


def _rematched_since(
    request: Request, session: Session, run: PipelineRun, checked: int
) -> Response | None:
    """For a preview or plan built without the run lock (#935): the checked
    sequence is the one it answers with, and if a re-match committed while
    it was built, the preview may mix both states, so it is refused as
    ``rematched`` rather than returned under either value."""
    if read_rematch_state(session, run.id).seq != checked:
        return _rematched_response(request, session, run)
    return None


# --- Run claim / refresh / release (restored from legacy review) ---


@router.post("/review/{run_id}/claim")
def claim(
    run_id: uuid.UUID,
    request: Request,
    operator: OperatorDep,
    session: SessionDep,
    csrf_token: Annotated[str | None, Form()] = None,
) -> RedirectResponse:
    _require_csrf(request, CSRF_CLAIM, csrf_token)
    settings: Settings = request.app.state.settings
    _reject_if_archived(_run_or_404(session, run_id))
    try:
        token = claim_run(
            session,
            run_id,
            reviewer=operator,
            ttl_seconds=settings.review_claim_ttl_seconds,
        )
    except ClaimUnavailableError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    run = _run_or_404(session, run_id)
    suffix = ""
    if ready_tutorial_run_id(session) == run_id:
        row = get_app_settings(session)
        if row is not None and row.tutorial_completed_at is None:
            suffix = "&tutorial=adjudicate"
    target = f"/media/{run.media_item_id}/editor?run={run_id}&token={token}{suffix}"
    return RedirectResponse(target, status_code=303)


@router.post("/review/{run_id}/refresh", openapi_extra=NOT_SPEAKER_WRITE)
def refresh(
    run_id: uuid.UUID,
    request: Request,
    operator: OperatorDep,
    session: SessionDep,
    token: Annotated[uuid.UUID, Form()],
    csrf_token: Annotated[str | None, Form()] = None,
) -> JSONResponse:
    """Extend the active claim's TTL."""
    _require_csrf(request, CSRF_CLAIM, csrf_token)
    settings: Settings = request.app.state.settings
    try:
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
            headers=_CLAIM_CONFLICT_HEADERS,
        ) from exc
    return JSONResponse({"ok": True, **rematch.to_json()})


@router.post("/review/{run_id}/release", openapi_extra=NOT_SPEAKER_WRITE)
def release(
    run_id: uuid.UUID,
    operator: OperatorDep,
    session: SessionDep,
    token: Annotated[uuid.UUID, Form()],
) -> Response:
    try:
        release_run(session, run_id, token)
    except ClaimMismatchError:
        return Response(status_code=204)
    except ClaimUnavailableError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return RedirectResponse("/media", status_code=303)


# --- Name enrichment routes (restored from legacy review) ---


@router.post("/review/{run_id}/enrich/names", openapi_extra=NOT_SPEAKER_WRITE)
def enrich_names(
    run_id: uuid.UUID,
    request: Request,
    operator: OperatorDep,
    session: SessionDep,
    token: Annotated[uuid.UUID, Form()],
) -> Response:
    settings: Settings = request.app.state.settings
    if not resolve_effective_enrichment_names_enabled(get_app_settings(session), settings):
        raise HTTPException(status_code=404, detail="Name suggestions are turned off.")
    try:
        # The run lock, as every review writer takes it first: the labels
        # answer is then built with no piece write able to commit (slice 3).
        run = verify_claim(session, run_id, token, for_update=True)
    except ClaimMismatchError as exc:
        raise _claim_conflict(exc) from exc
    try:
        run_offline_name_producer(session, run_id=run_id, settings=settings)
    except NameProducerError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return _labels_response(request, session, run)


@router.post("/review/{run_id}/candidates/{candidate_id}/decision", openapi_extra=NOT_SPEAKER_WRITE)
def decide_name_candidate(
    run_id: uuid.UUID,
    candidate_id: uuid.UUID,
    request: Request,
    identity: CurrentUserDep,
    operator: OperatorDep,
    session: SessionDep,
    token: Annotated[uuid.UUID, Form()],
    nonce: Annotated[str, Form(min_length=8, max_length=64)],
    verdict: Annotated[str, Form()],
) -> Response:
    settings: Settings = request.app.state.settings
    if not resolve_effective_enrichment_names_enabled(get_app_settings(session), settings):
        raise HTTPException(status_code=404, detail="Name suggestions are turned off.")
    try:
        # The run lock first, as for enrich_names (slice 3).
        run = verify_claim(session, run_id, token, for_update=True)
    except ClaimMismatchError as exc:
        raise _claim_conflict(exc) from exc
    try:
        decision = ProfileDecision(verdict)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=f"unknown verdict {verdict!r}") from exc
    candidate = session.get(EnrichmentCandidate, candidate_id)
    if (
        candidate is None
        or candidate.pipeline_run_id != run_id
        or candidate.field != ClaimField.NAME.value
    ):
        raise HTTPException(status_code=404, detail="no such candidate in this run")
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
                "This name suggestion was replaced by a newer one or already"
                " decided. Reload the page to see the current suggestions."
            ),
        ) from exc
    except EnrichmentReplayError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return _labels_response(request, session, run)


# --- Label decisions ---


@router.post("/review/{run_id}/labels/{label}/decision", openapi_extra=SPEAKER_WRITE)
def decide(
    run_id: uuid.UUID,
    label: str,
    request: Request,
    identity: CurrentUserDep,
    operator: OperatorDep,
    session: SessionDep,
    token: Annotated[uuid.UUID, Form()],
    nonce: Annotated[str, Form(min_length=8, max_length=64)],
    action: Annotated[str, Form()],
    speaker_id: Annotated[uuid.UUID | None, Form()] = None,
    rematch_seen: Annotated[int | None, Form()] = None,
) -> Response:
    try:
        run = verify_claim(session, run_id, token, for_update=True)
    except ClaimMismatchError as exc:
        raise _claim_conflict(exc) from exc
    if (refused := _check_rematch_seen(request, session, run, rematch_seen)) is not None:
        return refused
    try:
        decision = Decision(action)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=f"unknown action {action!r}") from exc
    # `inherit` is a segment-scope reset only — never a whole-label ruling
    # (the DB CHECK would otherwise reject it as a raw 500).
    if decision not in (Decision.ASSIGN, Decision.EXCLUDE, Decision.UNKNOWN):
        raise HTTPException(status_code=422, detail=f"invalid label action {action!r}")
    if (decision is Decision.ASSIGN) != (speaker_id is not None):
        raise HTTPException(
            status_code=422, detail="choose a speaker to assign, or pick a different action"
        )
    speaker: Speaker | None = None
    if speaker_id is not None:
        # FOR SHARE: a concurrent archive/merge takes FOR UPDATE on this
        # row, so the active check and the ledger append below serialize
        # with roster curation instead of racing it.
        speaker = session.execute(
            select(Speaker).where(Speaker.id == speaker_id).with_for_update(read=True)
        ).scalar_one_or_none()
        if speaker is None:
            raise HTTPException(status_code=422, detail=f"no speaker {speaker_id}")
        if not roster_is_active(speaker):
            raise HTTPException(
                status_code=400,
                detail=(
                    f"{speaker.display_name} was archived or merged into another"
                    " speaker. Reload the page and choose someone else."
                ),
            )
    states = label_states(session, run_id)
    if label not in {s.label for s in states}:
        raise HTTPException(status_code=404, detail=f"no label {label!r} in run")
    # The label's effective speaker BEFORE this ruling: an assign that re-asserts
    # it identifies nothing new and must not toast (issue #162 activity).
    prior_speaker_id = next((s.speaker_id for s in states if s.label == label), None)
    # A replay returns the existing row without changing effective attribution, so
    # it must not toast (a stale/superseded identification); only a fresh ruling.
    is_replay = decision_exists(session, nonce)
    try:
        row = record_decision(
            session,
            pipeline_run_id=run_id,
            diarization_label=label,
            decision=decision,
            operator=operator,
            idempotency_key=nonce,
            speaker_id=speaker_id,
            user_id=identity.user_id,
        )
    except ConflictingReplayError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    settings: Settings = request.app.state.settings
    if not is_replay and decision is Decision.ASSIGN and speaker_id is not None:
        # A person ruled this voice theirs: it now teaches their voiceprint.
        remember_label_sample(
            session,
            run_id=run_id,
            diarization_label=label,
            speaker_id=speaker_id,
            gates=gates_from_settings(settings),
        )
    if (
        settings.console_activity_enabled
        and not is_replay
        and decision is Decision.ASSIGN
        and speaker is not None  # ASSIGN <=> speaker_id set (checked above)
        and speaker_id != prior_speaker_id  # effective attribution actually changed
    ):
        record_speaker_identified(
            session,
            run_id=run_id,
            decision_id=row.id,
            speaker_name=speaker.display_name,
            speaker_id=speaker.id,
        )
    undo = None
    if not is_replay:
        undo = {
            "kind": "decide",
            "decisionId": str(row.id),
            "expiresAt": _undo_expires_at(row, settings),
        }
    return _labels_response(request, session, run, undo=undo)


def _undo_expires_at(row: AdjudicationDecision | SegmentWordMark, settings: Settings) -> str:
    """When a fresh ruling's undo window closes: the window the undo service
    enforces, measured from the row's own ``created_at``."""
    created_at = row.created_at
    if created_at.tzinfo is None:
        created_at = created_at.replace(tzinfo=UTC)
    return (created_at + timedelta(seconds=settings.UNDO_GRACE_SECONDS)).isoformat()


@router.post("/review/{run_id}/merge/preview", openapi_extra=SPEAKER_WRITE)
def merge_preview(
    run_id: uuid.UUID,
    request: Request,
    operator: OperatorDep,
    session: SessionDep,
    token: Annotated[uuid.UUID, Form()],
    labels: Annotated[list[str], Form()],
    target: Annotated[str, Form()],
    new_name: Annotated[str | None, Form()] = None,
    rematch_seen: Annotated[int | None, Form()] = None,
) -> Response:
    """Server-computed impact of merging labels — reads only, writes nothing.

    The confirm step the operator sees before applying: the exact turns and
    segments the merge touches (never an advisory client count), plus the
    optimistic-concurrency token (each label's current effective ruling id)
    echoed into the confirm form so :func:`merge_apply` can reject a stale
    confirm. Claim-gated like every workbench mutation; JS-off never reaches
    here.

    ``target`` is the single unambiguous survivor chooser from the panel: the
    sentinel ``"new"`` (enroll ``new_name``) or an existing speaker's UUID.
    The confirm form it renders echoes the resolved speaker_id XOR
    display_name, so :func:`merge_apply` never has to disambiguate.

    ``naming`` is the shared naming path's plan when the new name renames an
    auto-saved placeholder among the voices (#856): the placeholder, the other
    recordings the rename reaches, and the fingerprint the apply echoes as
    ``naming_expected``. Null otherwise.
    """
    try:
        run = verify_claim(session, run_id, token)
    except ClaimMismatchError as exc:
        raise _claim_conflict(exc) from exc
    if (refused := _check_rematch_seen(request, session, run, rematch_seen)) is not None:
        return refused
    # The value checked above is the one the preview answers with; a
    # re-match committing while it is built refuses it (_rematched_since).
    checked = run.rematch_seq
    target_speaker: Speaker | None = None
    display_name: str | None = None
    if target == "new":
        display_name = (new_name or "").strip() or None
        if display_name is None:
            raise HTTPException(status_code=400, detail="enter a name for the new speaker")
        try:
            display_name = new_person_name(display_name)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    else:
        try:
            target_speaker = session.get(Speaker, uuid.UUID(target))
        except ValueError as exc:
            raise HTTPException(status_code=422, detail="Choose which speaker to keep.") from exc
        if target_speaker is None:
            raise HTTPException(status_code=400, detail="that speaker no longer exists")
    try:
        preview = preview_merge(session, run_id, labels)
        naming = (
            plan_merge_naming(session, run_id, labels, display_name)
            if display_name is not None
            else None
        )
        if display_name is not None and naming is None:
            # A brand-new person needs a voice sample: refuse here, as the
            # apply would, so Confirm never promises a merge it can't make.
            check_new_person_sample(
                session, run_id, labels, gates_from_settings(request.app.state.settings)
            )
    except MergeError as exc:
        # A refusal built on labels a re-match changed meanwhile may be
        # obsolete: answer with the fresh labels instead, as the plans do.
        if (moved := _rematched_since(request, session, run, checked)) is not None:
            return moved
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    settings: Settings = request.app.state.settings
    expected = json.dumps(
        {
            impact.label: (
                str(impact.expected_decision_id)
                if impact.expected_decision_id is not None
                else None
            )
            for impact in preview.labels
        }
    )
    moves = merge_moves(
        session,
        run_id,
        [impact.label for impact in preview.labels],
        target_speaker.id
        if target_speaker is not None
        else (naming.speaker_id if naming is not None else None),
    )
    if (moved := _rematched_since(request, session, run, checked)) is not None:
        return moved
    return JSONResponse(
        {
            "labels": [impact.label for impact in preview.labels],
            # Each voice's current resolution, so a suggestion made earlier
            # can tell a voice another tab has ruled since (#935).
            "resolutions": {
                impact.label: impact.resolution.value for impact in preview.labels
            },
            "speakerId": str(target_speaker.id) if target_speaker else None,
            "speakerName": target_speaker.display_name if target_speaker else display_name,
            "turnsMoved": preview.total_turns,
            # The editor lines whose speaker the merge changes (#872), counted
            # per line and split piece, and the runs of words inside other
            # lines that change speaker (#901): see merge.merge_moves.
            "linesMoved": moves.lines,
            "passagesMoved": moves.passages,
            "expected": json.loads(expected),
            "naming": _plan_json(naming, settings) if naming is not None else None,
            "rematchSeq": checked,
        }
    )


@router.post("/review/{run_id}/merge", openapi_extra=SPEAKER_WRITE)
def merge_apply(
    run_id: uuid.UUID,
    request: Request,
    identity: CurrentUserDep,
    operator: OperatorDep,
    session: SessionDep,
    token: Annotated[uuid.UUID, Form()],
    nonce: Annotated[str, Form(min_length=8, max_length=64)],
    labels: Annotated[list[str], Form()],
    expected: Annotated[str, Form()],
    speaker_id: Annotated[uuid.UUID | None, Form()] = None,
    display_name: Annotated[str | None, Form()] = None,
    naming_expected: Annotated[str | None, Form()] = None,
    rematch_seen: Annotated[int | None, Form()] = None,
) -> Response:
    """Rule that several labels are one speaker in this run — atomically.

    Run-local: records one assign ruling per label to a single survivor; it
    never calls the roster-wide merge_speakers. Under the claim lock it
    re-verifies the previewed rulings still hold (409 if they drifted) and
    appends every ruling in one transaction with deterministic child
    idempotency keys, so a replay returns the original outcome and a partial
    apply is impossible.

    A new name that renames a placeholder (#856) needs ``naming_expected``, the
    fingerprint of the naming plan the preview showed. A missing or stale one
    is a 409 carrying the fresh plan, marked as a naming-plan conflict.
    """
    try:
        run = verify_claim(session, run_id, token, for_update=True)
    except ClaimMismatchError as exc:
        raise _claim_conflict(exc) from exc
    if (refused := _check_rematch_seen(request, session, run, rematch_seen)) is not None:
        return refused
    # An untouched text field posts "" not None; the confirm form omits the
    # unused target entirely, but normalise defensively so the XOR check sees
    # a clean None rather than an empty string.
    display_name = (display_name or "").strip() or None
    try:
        raw = json.loads(expected)
        if not isinstance(raw, dict):
            raise TypeError("expected-state must be a JSON object")
        expected_ids: dict[str, uuid.UUID | None] = {
            str(label): (uuid.UUID(value) if value is not None else None)
            for label, value in raw.items()
        }
    except (ValueError, AttributeError, TypeError) as exc:
        raise HTTPException(status_code=422, detail="malformed expected-state") from exc
    settings: Settings = request.app.state.settings
    try:
        result = apply_merge(
            session,
            run_id=run_id,
            labels=labels,
            operator=operator,
            nonce=nonce,
            gates=gates_from_settings(settings),
            target_speaker_id=speaker_id,
            target_name=display_name,
            expected=expected_ids,
            windows=_undo_windows(settings),
            naming_expected=naming_expected or None,
            user_id=identity.user_id,
        )
    except (NamingConfirmRequired, NamingPlanChanged) as exc:
        seq = run.rematch_seq
        session.rollback()
        return _naming_error(exc, settings, seq)
    except MergeNamingChanged as exc:
        # The same envelope as a changed naming plan; a null plan means the
        # merge would rename no voice now (#856).
        seq = run.rematch_seq
        session.rollback()
        return JSONResponse(
            {
                "detail": str(exc),
                "plan": _plan_json(exc.plan, settings, seq) if exc.plan is not None else None,
                "rematchSeq": seq,
            },
            status_code=409,
            headers=_NAMING_CONFLICT_HEADERS,
        )
    except MergeConflictError as exc:
        session.rollback()
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ConflictingReplayError as exc:
        session.rollback()
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except MergeError as exc:
        session.rollback()
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    # One event per merge (server-side coalescing): a merge is one operator
    # consolidation, keyed on a stable per-merge decision id (issue #162 activity).
    # A replayed merge (double-click / retry) never re-announces.
    if settings.console_activity_enabled and not result.is_replay and result.decision_ids:
        record_speaker_merge(
            session,
            run_id=run_id,
            occurrence_decision_id=min(result.decision_ids.values()),
            survivor_name=result.survivor_name,
            label_count=len(result.labels),
        )
    undo: dict[str, Any] | None = None
    if not result.is_replay:
        # A merge that renamed a placeholder shares the rename's stamped
        # window (#856): one hour when it reached other recordings.
        expires_at = result.undo_expires_at or (
            datetime.now(UTC) + timedelta(seconds=settings.UNDO_GRACE_SECONDS)
        )
        undo = {
            "kind": "merge",
            "mergeNonce": nonce,
            "expiresAt": expires_at.isoformat(),
            "speakerName": result.survivor_name,
            "oldName": result.renamed_from,
            # The renamed voice as this recording showed it (#880).
            "shownName": result.renamed_shown,
            "otherRecordings": result.other_recordings,
        }
    return _labels_response(
        request, session, run, undo=undo, include_speakers=True,
    )


@router.post("/review/{run_id}/segments/{segment_id}/relabel", openapi_extra=SPEAKER_WRITE)
def relabel_segment(
    run_id: uuid.UUID,
    segment_id: uuid.UUID,
    request: Request,
    identity: CurrentUserDep,
    operator: OperatorDep,
    session: SessionDep,
    token: Annotated[uuid.UUID, Form()],
    nonce: Annotated[str, Form(min_length=8, max_length=64)],
    action: Annotated[str, Form()],
    speaker_id: Annotated[uuid.UUID | None, Form()] = None,
    start_word_index: Annotated[int | None, Form()] = None,
    end_word_index: Annotated[int | None, Form()] = None,
    rematch_seen: Annotated[int | None, Form()] = None,
) -> Response:
    """Two-scope relabel, THIS-SEGMENT scope (issue #54 Phase B), optionally
    narrowed to a word-range (issue #59 slice 3).

    Overrides one transcript segment's attribution without touching the rest
    of its label. ``action`` is ``assign`` (a speaker just for this segment)
    or ``inherit`` (append-only reset: the segment follows its label's
    resolution again). The diarization label is derived from the segment row
    server-side, never trusted from the client. Claim-gated and idempotent
    like every workbench ruling; a later whole-label ruling leaves the
    override intact, and inherit tracks the label live rather than freezing.

    With ``start_word_index``/``end_word_index`` the ruling scopes just that
    half-open ``[start, end)`` word-range — reassigning ONE derived split
    child. The range must match a child that currently exists (validated
    against the segment's live cut set), so a ruling can only target a real
    partition, never an arbitrary span the read path would ignore. Both
    indices are set together or both omitted (whole-segment scope).
    """
    try:
        run = verify_claim(session, run_id, token, for_update=True)
    except ClaimMismatchError as exc:
        # Marked so the island can tell a lost claim from the segment-STATE 409
        # this route also raises (a non-child range): the picker treats a plain
        # 409 as a state conflict, but a claim loss must stop the loop.
        raise HTTPException(
            status_code=409, detail=str(exc), headers=_CLAIM_CONFLICT_HEADERS
        ) from exc
    if (refused := _check_rematch_seen(request, session, run, rematch_seen)) is not None:
        return refused
    try:
        decision = Decision(action)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=f"unknown action {action!r}") from exc
    if decision not in (Decision.ASSIGN, Decision.INHERIT):
        raise HTTPException(status_code=422, detail="segment scope allows only assign or inherit")
    if (decision is Decision.ASSIGN) != (speaker_id is not None):
        raise HTTPException(
            status_code=422,
            detail="choose a speaker to assign this segment to, or use inherit to follow the label",
        )
    if (start_word_index is None) != (end_word_index is None):
        raise HTTPException(
            status_code=422,
            detail=(
                "provide both word-range boundaries together, or omit both for whole-segment scope"
            ),
        )
    segment = session.get(TranscriptSegment, segment_id)
    if segment is None or segment.pipeline_run_id != run_id:
        raise HTTPException(status_code=404, detail="no such segment in this run")
    if segment.diarization_label is None:
        raise HTTPException(status_code=400, detail="segment has no diarization label to override")
    if (
        start_word_index is None
        and _segment_is_split(session, segment_id)
        and not decision_exists(session, nonce)
    ):
        # The console offers a whole-line choice only on a whole line (issue
        # #833); on a split line each piece has its own picker. Refuse a NEW
        # whole-line ruling here too. A retry of one that succeeded before the
        # split falls through to record_decision, which adopts an identical
        # replay and refuses a key reused for anything else.
        raise HTTPException(
            status_code=409,
            detail=(
                "This line is split. Choose a speaker for each piece with its own "
                "picker, or join it back into one line first."
            ),
        )
    if start_word_index is not None and end_word_index is not None:
        # A ranged ruling may only target a child that exists right now, so it
        # can never write a row the read path silently drops.
        child_ranges = _segment_child_ranges(session, segment)
        if (start_word_index, end_word_index) not in child_ranges:
            raise HTTPException(
                status_code=409,
                detail=(
                    "Those words are not one piece of this line any more. Reload"
                    " the page, split the line at that word, then try again."
                ),
            )
    speaker: Speaker | None = None
    if speaker_id is not None:
        speaker = session.execute(
            select(Speaker).where(Speaker.id == speaker_id).with_for_update(read=True)
        ).scalar_one_or_none()
        if speaker is None:
            raise HTTPException(status_code=422, detail=f"no speaker {speaker_id}")
        if not roster_is_active(speaker):
            raise HTTPException(
                status_code=400,
                detail=(
                    f"{speaker.display_name} was archived or merged into another"
                    " speaker. Reload the page and choose someone else."
                ),
            )
    # Only a fresh ruling announces; a replay returns the existing row unchanged.
    is_replay = decision_exists(session, nonce)
    try:
        row = record_decision(
            session,
            pipeline_run_id=run_id,
            diarization_label=segment.diarization_label,
            decision=decision,
            operator=operator,
            idempotency_key=nonce,
            speaker_id=speaker_id,
            transcript_segment_id=segment_id,
            start_word_index=start_word_index,
            end_word_index=end_word_index,
            user_id=identity.user_id,
        )
    except ConflictingReplayError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except WordRangeError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    settings: Settings = request.app.state.settings
    # A per-segment override to a named speaker is a positive identification
    # (INHERIT is a reset, never announced — issue #162 activity).
    if (
        settings.console_activity_enabled
        and not is_replay
        and decision is Decision.ASSIGN
        and speaker is not None
    ):
        record_speaker_identified(
            session,
            run_id=run_id,
            decision_id=row.id,
            speaker_name=speaker.display_name,
            speaker_id=speaker.id,
        )
    undo = None
    if not is_replay:
        undo = {
            "kind": "relabel",
            "decisionId": str(row.id),
            "expiresAt": _undo_expires_at(row, settings),
        }
    return _run_reconcile_response(session, run_id, undo=undo)


def _segment_review_json(
    session: Session, run_id: uuid.UUID, segment: TranscriptSegment,
    *, marks_cleared: int | None = None,
) -> JSONResponse:
    """The state a triage-loop write returns to the island: this segment's
    verified/corrected flags + effective text, the run's N-of-M counter, and
    its ``rematchSeq`` (#935; the caller holds the run lock)."""
    row = session.get(SegmentReviewState, segment.id)
    corrected = row.corrected_text if row is not None else None
    verified_n, total = verified_progress(session, run_id)
    # A line whose pieces derive is verified when every piece is (slice 3).
    pieces_verified = line_pieces_verified(session, segment)
    return JSONResponse(
        {
            "segmentId": str(segment.id),
            "verified": (
                pieces_verified if pieces_verified is not None
                else row is not None and row.verified_at is not None
            ),
            "corrected": corrected is not None,
            "text": effective_text(segment, corrected),
            # A split line's fresh pieces token (slice 3), which the console
            # adopts so its next verify or join isn't refused. None unsplit.
            "piecesToken": pieces_token_of(session, segment),
            # Each piece's own state after a line write (a line verify raises
            # every piece row's revision), or None on a line shown whole.
            "pieces": _pieces_state(session, segment),
            "progress": {"verified": verified_n, "total": total},
            **({"marksCleared": marks_cleared} if marks_cleared is not None else {}),
            **read_rematch_state(session, run_id).to_json(),
        }
    )


def _pieces_state(session: Session, segment: TranscriptSegment) -> list[dict[str, Any]] | None:
    """Each derived piece's ``wordStart``, ``pieceRevision`` and
    ``pieceVerified``, or ``None`` when the line's pieces don't derive."""
    pieces = derived_pieces(session, segment)
    if pieces is None:
        return None
    rows = applied_rows(pieces, live_rows(session, segment.id))
    out: list[dict[str, Any]] = []
    for piece in pieces:
        row = rows.get((piece.word_start, piece.word_end))
        out.append({
            "wordStart": piece.word_start,
            "pieceRevision": row.revision if row is not None else 0,
            "pieceVerified": row is not None and row.verified_at is not None,
        })
    return out


@router.post("/review/{run_id}/segments/{segment_id}/verify", openapi_extra=SPEAKER_WRITE)
def verify_segment(
    run_id: uuid.UUID,
    segment_id: uuid.UUID,
    request: Request,
    operator: OperatorDep,
    session: SessionDep,
    token: Annotated[uuid.UUID, Form()],
    verified: Annotated[bool, Form()] = True,
    rematch_seen: Annotated[int | None, Form()] = None,
    pieces_token: Annotated[str | None, Form(max_length=64)] = None,
) -> Response:
    """Mark (or unmark) a segment verified — the verify-and-advance step
    (issue #53). Claim-gated; a mutable UPSERT, so idempotent without a nonce.
    Returns the updated state and N-of-M progress as JSON.

    On a split line whose pieces derive, the mark lives on the pieces (slice
    3): this verifies (or unverifies) every piece at once, and needs the
    line's ``piecesToken`` the console showed. A missing or stale one (a piece
    another tab changed since) is a 409 with nothing written. A split line
    whose cuts no longer derive pieces keeps the line's own mark.

    A speaker write (#935): verifying confirms the line's speaker too, so a
    verify against labels a re-match has since changed is refused."""
    try:
        run = verify_claim(session, run_id, token, for_update=True)
    except ClaimMismatchError as exc:
        raise _claim_conflict(exc) from exc
    if (refused := _check_rematch_seen(request, session, run, rematch_seen)) is not None:
        return refused
    segment = session.get(TranscriptSegment, segment_id)
    if segment is None or segment.pipeline_run_id != run_id:
        raise HTTPException(status_code=404, detail="no such segment in this run")
    try:
        on_pieces = set_line_pieces_verified(
            session, segment=segment, verified=verified, expected_pieces_token=pieces_token
        )
    except PieceConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    if not on_pieces:
        set_verified(session, segment=segment, verified=verified)
    return _segment_review_json(session, run_id, segment)


@router.post("/review/{run_id}/segments/{segment_id}/text", openapi_extra=NOT_SPEAKER_WRITE)
def correct_segment(
    run_id: uuid.UUID,
    segment_id: uuid.UUID,
    identity: CurrentUserDep,
    operator: OperatorDep,
    session: SessionDep,
    token: Annotated[uuid.UUID, Form()],
    text: Annotated[str, Form(max_length=MAX_CORRECTED_TEXT_CHARS)] = "",
) -> JSONResponse:
    """Set or clear the operator's corrected text for a segment (issue #58).
    Empty text, or text equal to the pipeline rendering, reverts to no
    correction. Editing clears the segment's verified mark in the same
    transaction. Claim-gated; the corrected text is written beside raw_text,
    never over it (raw stays the immutable ASR evidence)."""
    try:
        verify_claim(session, run_id, token, for_update=True)
    except ClaimMismatchError as exc:
        raise _claim_conflict(exc) from exc
    segment = session.get(TranscriptSegment, segment_id)
    if segment is None or segment.pipeline_run_id != run_id:
        raise HTTPException(status_code=404, detail="no such segment in this run")
    # A split parent renders as word-derived children, which free-form
    # corrected text cannot be partitioned across (issue #59, deferred). Refuse
    # correcting a split segment — the mirror of forbidding a split on an
    # already-corrected segment, so the two never coexist.
    if _segment_is_split(session, segment_id):
        raise HTTPException(
            status_code=409,
            detail=(
                "This line is split, so its words can't be edited. Join it back "
                "into one line, edit it, then split it again."
            ),
        )
    old_row = session.get(SegmentReviewState, segment.id)
    old_corrected = old_row.corrected_text if old_row else None
    set_correction(session, segment=segment, text=text)
    marks_cleared = 0
    segment_marks = [key for key in effective_marks(session, run_id) if key[0] == segment_id]
    # Only a segment with marks pays for the walk that re-anchors them.
    anchored = {
        (a.segment_id, a.token_start, a.token_end)
        for emission in (load_turn_inputs(session, run_id)[2] if segment_marks else [])
        if emission.seg.id == segment_id
        for a in emission_anchors(emission, text=TranscriptText.CORRECTED).anchors
    }
    for key in segment_marks:
        if key not in anchored:
            record_word_mark(
                session, run_id=run_id, segment_id=segment_id,
                start=key[1], end=key[2], action=WordMarkAction.CLEAR,
                operator=operator, user_id=identity.user_id,
                idempotency_key=f"text-clear:{uuid.uuid4()}",
            )
            marks_cleared += 1
    new_row = session.get(SegmentReviewState, segment.id)
    new_corrected = new_row.corrected_text if new_row else None
    if old_corrected != new_corrected:
        observe_segment_edit(session, segment)
    return _segment_review_json(session, run_id, segment, marks_cleared=marks_cleared)


def _piece_segment(
    session: Session, run_id: uuid.UUID, segment_id: uuid.UUID
) -> TranscriptSegment:
    segment = session.get(TranscriptSegment, segment_id)
    if segment is None or segment.pipeline_run_id != run_id:
        raise HTTPException(status_code=404, detail="no such segment in this run")
    return segment


def _piece_conflict(
    session: Session, segment: TranscriptSegment, word_start: int, detail: str
) -> JSONResponse:
    """A stale piece write's 409: nothing was written, and the body carries
    the piece as it is now (``None`` when the line has no such piece any more)
    so the editor can reload it."""
    fresh = piece_view(session, segment, word_start)
    return JSONResponse(
        status_code=409,
        content={"detail": detail, "piece": fresh.to_json() if fresh is not None else None},
    )


def _piece_json(
    session: Session, run_id: uuid.UUID, segment: TranscriptSegment,
    piece: dict[str, object], *, marks_cleared: int | None = None,
) -> JSONResponse:
    verified_n, total = verified_progress(session, run_id)
    return JSONResponse(
        {
            "segmentId": str(segment.id),
            "piece": piece,
            # The line's fresh pieces token: a piece write changes it, and the
            # console's next line verify or join sends it back.
            "piecesToken": pieces_token_of(session, segment),
            "progress": {"verified": verified_n, "total": total},
            **({"marksCleared": marks_cleared} if marks_cleared is not None else {}),
            **read_rematch_state(session, run_id).to_json(),
        }
    )


@router.post(
    "/review/{run_id}/segments/{segment_id}/pieces/{word_start}/text",
    openapi_extra=NOT_SPEAKER_WRITE,
)
def correct_segment_piece(
    run_id: uuid.UUID,
    segment_id: uuid.UUID,
    word_start: int,
    request: Request,
    identity: CurrentUserDep,
    operator: OperatorDep,
    session: SessionDep,
    token: Annotated[uuid.UUID, Form()],
    csrf_token: Annotated[str, Form()],
    word_end: Annotated[int, Form(ge=1)],
    split_revision: Annotated[str, Form(min_length=8, max_length=64)],
    piece_revision: Annotated[int, Form(ge=0)],
    pieces_token: Annotated[str, Form(min_length=8, max_length=64)],
    text: Annotated[str, Form(max_length=MAX_CORRECTED_TEXT_CHARS)] = "",
) -> JSONResponse:
    """Set or clear the corrected text of one piece of a split line (plan
    2026-12-31-09-54, slice 3), the piece starting at word ``word_start``.

    Mirrors the line's text route: trimmed, and empty text or the piece's own
    words reverts to no correction. A change clears the piece's verified mark
    and the clean-up marks inside the piece's words that no longer line up;
    marks in the other pieces stay. Claim- and CSRF-gated. ``split_revision``
    and ``piece_revision`` are the pair the editor showed (``piece_revision``
    0 for a piece with no row yet), and ``word_end`` the end of the range it
    showed, and ``pieces_token`` the line's token it showed; a stale pair or
    token, or a piece the line no longer has at that range, is a 409 that
    writes nothing and carries the piece as it is now."""
    try:
        verify_claim(session, run_id, token, for_update=True)
    except ClaimMismatchError as exc:
        raise _claim_conflict(exc) from exc
    _require_csrf(request, CSRF_CLAIM, csrf_token)
    segment = _piece_segment(session, run_id, segment_id)
    try:
        write = save_piece_text(
            session,
            segment=segment,
            word_start=word_start,
            word_end=word_end,
            text=text,
            expected_split_revision=split_revision,
            expected_revision=piece_revision,
            expected_pieces_token=pieces_token,
        )
    except PieceConflictError as exc:
        return _piece_conflict(session, segment, word_start, str(exc))
    except PieceTextTooLongError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except PieceLineEditedError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    marks_cleared = 0
    if write.changed:
        piece = write.piece
        inside = [
            key for key in effective_marks(session, run_id)
            if key[0] == segment_id and piece.word_start <= key[1] and key[2] <= piece.word_end
        ]
        # Only a piece with marks pays for the walk that re-anchors them.
        anchored = {
            (a.segment_id, a.token_start, a.token_end)
            for emission in (load_turn_inputs(session, run_id)[2] if inside else [])
            if emission.seg.id == segment_id
            and emission.child is not None
            and emission.child.word_start == piece.word_start
            for a in emission_anchors(emission, text=TranscriptText.CORRECTED).anchors
        }
        for key in inside:
            if key not in anchored:
                record_word_mark(
                    session, run_id=run_id, segment_id=segment_id,
                    start=key[1], end=key[2], action=WordMarkAction.CLEAR,
                    operator=operator, user_id=identity.user_id,
                    idempotency_key=f"text-clear:{uuid.uuid4()}",
                )
                marks_cleared += 1
    return _piece_json(
        session, run_id, segment, write.piece.to_json(), marks_cleared=marks_cleared
    )


@router.post(
    "/review/{run_id}/segments/{segment_id}/pieces/{word_start}/verify",
    openapi_extra=SPEAKER_WRITE,
)
def verify_segment_piece(
    run_id: uuid.UUID,
    segment_id: uuid.UUID,
    word_start: int,
    request: Request,
    operator: OperatorDep,
    session: SessionDep,
    token: Annotated[uuid.UUID, Form()],
    csrf_token: Annotated[str, Form()],
    word_end: Annotated[int, Form(ge=1)],
    split_revision: Annotated[str, Form(min_length=8, max_length=64)],
    piece_revision: Annotated[int, Form(ge=0)],
    pieces_token: Annotated[str, Form(min_length=8, max_length=64)],
    verified: Annotated[bool, Form()] = True,
    rematch_seen: Annotated[int | None, Form()] = None,
) -> Response:
    """Mark (or unmark) one piece of a split line verified (slice 3). Claim-
    and CSRF-gated, with the same stale-pair and range 409 as the piece text
    route. A
    speaker write like the line's verify (#935): refused against labels a
    re-match has changed since."""
    try:
        run = verify_claim(session, run_id, token, for_update=True)
    except ClaimMismatchError as exc:
        raise _claim_conflict(exc) from exc
    _require_csrf(request, CSRF_CLAIM, csrf_token)
    if (refused := _check_rematch_seen(request, session, run, rematch_seen)) is not None:
        return refused
    segment = _piece_segment(session, run_id, segment_id)
    try:
        write = set_piece_verified(
            session,
            segment=segment,
            word_start=word_start,
            word_end=word_end,
            verified=verified,
            expected_split_revision=split_revision,
            expected_revision=piece_revision,
            expected_pieces_token=pieces_token,
        )
    except PieceConflictError as exc:
        return _piece_conflict(session, segment, word_start, str(exc))
    return _piece_json(session, run_id, segment, write.piece.to_json())


@router.post("/review/{run_id}/segments/{segment_id}/split", openapi_extra=NOT_SPEAKER_WRITE)
def split_segment(
    run_id: uuid.UUID,
    segment_id: uuid.UUID,
    request: Request,
    operator: OperatorDep,
    session: SessionDep,
    token: Annotated[uuid.UUID, Form()],
    word_index: Annotated[int, Form()],
    nonce: Annotated[str | None, Form(min_length=8, max_length=64)] = None,
) -> JSONResponse:
    """Split a segment at a word boundary (issue #59), inserting one cut
    "before word ``word_index``". Claim-gated and idempotent: a known ``nonce``
    adopts the split it made (even after a join, so a retry never re-cuts the
    line), and without one the active cut's partial UNIQUE index makes a
    replayed split a no-op.

    Refuses a corrected segment (mutually exclusive with correction) and an
    unsplittable one (no aligned word timings, or materially-enhanced text) with
    the operator-facing reason. A new cut clears the line's verified mark: its
    speakers now need a fresh listen (issue #833). Returns the run's re-rendered
    island segments so the console reconciles against server truth (the same
    shape as hydration, with the parent now expanded into its derived children),
    plus an ``undo`` that joins the line back while nothing else changed."""
    try:
        verify_claim(session, run_id, token, for_update=True)
    except ClaimMismatchError as exc:
        # Marked so the island distinguishes a lost claim from the segment-STATE
        # 409 this route also raises (already-split / corrected): the split
        # handler treats a plain 409 as a state conflict, a claim loss must stop.
        raise HTTPException(
            status_code=409, detail=str(exc), headers=_CLAIM_CONFLICT_HEADERS
        ) from exc
    if nonce is not None:
        _refuse_reserved_key(nonce)
    segment = session.get(TranscriptSegment, segment_id)
    if segment is None or segment.pipeline_run_id != run_id:
        raise HTTPException(status_code=404, detail="no such segment in this run")
    if nonce is not None:
        # A known key adopts the split it made, before every state guard below:
        # a retry of a split that succeeded never cuts again or fails, even
        # after the line was joined, corrected, or re-split elsewhere since.
        prior = session.execute(
            select(SegmentSplitBoundary).where(SegmentSplitBoundary.idempotency_key == nonce)
        ).scalar_one_or_none()
        if prior is not None:
            if prior.parent_segment_id != segment_id or prior.word_index != word_index:
                raise HTTPException(
                    status_code=409, detail=f"split key {nonce!r} was used for another split"
                )
            response = _run_reconcile_response(session, run_id)
            session.commit()
            return response
    row = session.get(SegmentReviewState, segment_id)
    if row is not None and row.corrected_text is not None:
        raise HTTPException(status_code=409, detail=EDITED_LINE_SPLIT_REASON)
    # This release supports a SINGLE active cut per parent (two children). A
    # second, DISTINCT cut would re-derive the children and orphan any word-range
    # reassignment keyed on the old child coordinates — a written ruling the
    # read path then silently ignores (issue #59 slice 3). The UI already
    # disables further splits, but a second tab sharing the claim could still
    # POST one; refuse it server-side.
    existing_cuts = active_cut_indices(session, segment_id)
    if nonce is not None and word_index in existing_cuts:
        # A keyed request for a cut another request made: refuse rather than
        # succeed without storing this key, which a retry after a join would
        # then miss and cut the line again.
        raise HTTPException(
            status_code=409,
            detail="This line is already split at that word. Reload to see it.",
        )
    if existing_cuts and word_index not in existing_cuts:
        raise HTTPException(
            status_code=409,
            detail=(
                "This line is already split. Join it back into one line first, "
                "then split it at a different word."
            ),
        )
    try:
        if any(
            key[0] == segment_id and key[1] < word_index < key[2]
            for key in effective_marks(session, run_id)
        ):
            raise HTTPException(
                status_code=409,
                detail="This word has a clean-up mark. Clear it first, then split.",
            )
        inserted = record_split(
            session,
            parent=segment,
            word_index=word_index,
            operator=operator,
            idempotency_key=nonce,
        )
    except (SplitReplayConflictError, CutInEditedPieceError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except UnsplittableError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    undo: dict[str, str | int] | None = None
    if inserted:
        if row is not None and row.verified_at is not None:
            set_verified(session, segment=segment, verified=False)
        revision = split_revision(session, segment)
        assert revision is not None  # a cut was just written
        settings: Settings = request.app.state.settings
        undo = {
            "kind": "split",
            "segmentId": str(segment_id),
            # The undo joins only the cut this split made.
            "wordIndex": word_index,
            "revision": revision,
            "piecesToken": pieces_token_of(session, segment) or "",
            "expiresAt": (
                datetime.now(UTC) + timedelta(seconds=settings.UNDO_GRACE_SECONDS)
            ).isoformat(),
        }
    response = _run_reconcile_response(session, run_id, undo=undo)
    session.commit()
    return response


def _refuse_reserved_key(nonce: str) -> None:
    """A split or join nonce may not sit in a key space only the server writes
    (voice cuts, a join's resets, its undo's cuts, a ruling's undo), where it
    could pass for those writes."""
    if nonce.startswith(RESERVED_KEY_PREFIXES):
        raise HTTPException(status_code=422, detail="this request key is reserved")


@router.post("/review/{run_id}/undo/split", openapi_extra=NOT_SPEAKER_WRITE)
def join_split_line(
    run_id: uuid.UUID,
    request: Request,
    identity: CurrentUserDep,
    operator: OperatorDep,
    session: SessionDep,
    token: Annotated[uuid.UUID, Form()],
    csrf_token: Annotated[str, Form()],
    segment_id: Annotated[uuid.UUID, Form()],
    revision: Annotated[str, Form(min_length=8, max_length=64)],
    pieces_token: Annotated[str, Form(min_length=8, max_length=64)],
    nonce: Annotated[str, Form(min_length=8, max_length=64)],
    word_index: Annotated[int | None, Form()] = None,
) -> Response:
    """Join a split line back into one line (issue #833): the split's undo, and
    the line's own "Join back into one line" control.

    With ``word_index``, join only the cut before that word (the split's undo,
    and "Join with the line above"): the pieces on either side become one and
    every other piece keeps its cut and speaker. Without it, join every piece
    ("Join all parts"). ``joined`` in the response says whether the requested
    cut (or every cut) is gone.

    Claim- and CSRF-gated like every undo. ``revision`` is the line's split
    revision the console showed; a newer cut or speaker ruling on the line since
    is a 409 (nothing written), the drift treatment every undo uses.
    ``pieces_token`` is the line's pieces token the console showed (slice 3):
    a piece another tab edited or verified since is the same 409. ``nonce``
    makes a retry adopt the first join. Returns the label-states shape every
    undo returns, so the island adopts it the same way. No grace window: joining
    is always available while the line is split; only the toast expires.

    A join that wrote something also returns an ``undo`` (issue #880) that
    splits the line again with its pieces' own speakers, within the ordinary
    undo window (``POST /review/{run}/undo/join``)."""
    try:
        run = verify_claim(session, run_id, token, for_update=True)
    except ClaimMismatchError as exc:
        raise HTTPException(
            status_code=409, detail=str(exc), headers=_CLAIM_CONFLICT_HEADERS
        ) from exc
    _require_csrf(request, CSRF_CLAIM, csrf_token)
    _refuse_reserved_key(nonce)
    segment = session.get(TranscriptSegment, segment_id)
    if segment is None or segment.pipeline_run_id != run_id:
        raise HTTPException(status_code=404, detail="no such segment in this run")
    try:
        if word_index is None:
            result = join_split(
                session,
                segment=segment,
                expected_revision=revision,
                expected_pieces_token=pieces_token,
                join_key=nonce,
                operator=operator,
                user_id=identity.user_id,
            )
        else:
            result = join_boundary(
                session,
                segment=segment,
                word_index=word_index,
                expected_revision=revision,
                expected_pieces_token=pieces_token,
                join_key=nonce,
                operator=operator,
                user_id=identity.user_id,
            )
    except (SplitDriftError, JoinTooLongError, ConflictingReplayError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    # The line's true state: a replayed join after a re-split leaves it split,
    # and the console announces a join only when this is true.
    remaining = active_cut_indices(session, segment_id)
    joined = not remaining if word_index is None else word_index not in remaining
    undo: dict[str, Any] | None = None
    # No undo for a line its undo could never split again (corrected, or
    # re-enhanced so its words no longer derive): it could only be refused.
    if (
        not result.replay
        and joined
        and join_undoable(session, segment, composed_line_text=result.composed_line_text)
    ):
        assert result.joined_at is not None  # a join that wrote stamps its cuts
        settings: Settings = request.app.state.settings
        undo = {
            "kind": "join",
            "segmentId": str(segment_id),
            "joinKey": nonce,
            "revision": join_revision(
                session, segment, nonce, was_verified=result.was_verified
            ),
            "restoreVerified": result.was_verified,
            # Whose words the join moved to another speaker, for the note.
            "speakerChange": (
                result.speaker_change.to_json() if result.speaker_change is not None else None
            ),
            # The window runs from the join's database stamp, the clock the
            # undo checks it against.
            "expiresAt": (
                result.joined_at + timedelta(seconds=settings.UNDO_GRACE_SECONDS)
            ).isoformat(),
        }
    # ``recovered``: Join all put back the edited parts of a line whose words
    # changed since the split, which can't be undone (the console says so).
    response = _labels_response(
        request, session, run, undo=undo,
        extra={"joined": joined, "recovered": result.recovered},
    )
    session.commit()
    return response


@router.post("/review/{run_id}/undo/join", openapi_extra=NOT_SPEAKER_WRITE)
def undo_join_line(
    run_id: uuid.UUID,
    request: Request,
    identity: CurrentUserDep,
    operator: OperatorDep,
    session: SessionDep,
    token: Annotated[uuid.UUID, Form()],
    csrf_token: Annotated[str, Form()],
    segment_id: Annotated[uuid.UUID, Form()],
    join_key: Annotated[str, Form(min_length=8, max_length=64)],
    revision: Annotated[str, Form(min_length=8, max_length=64)],
    restore_verified: Annotated[bool, Form()] = False,
) -> Response:
    """Undo a join (issue #880): split the line again at the joined words and
    give each piece back the speaker it had, within the ordinary undo window.

    Claim- and CSRF-gated like every undo. ``revision`` is the token the join
    returned; a speaker ruling on the line since, a new cut, an edit to its
    text, or a clean-up mark across a joined word is a 409 and writes nothing.
    ``restore_verified`` is whether the line was verified before the join, as
    the join returned it; the undo sets the mark back to that (a wrong value
    changes the revision, so it is a 409). A retry
    adopts the first undo. Returns the label-states shape every undo returns."""
    try:
        run = verify_claim(session, run_id, token, for_update=True)
    except ClaimMismatchError as exc:
        raise HTTPException(
            status_code=409, detail=str(exc), headers=_CLAIM_CONFLICT_HEADERS
        ) from exc
    _require_csrf(request, CSRF_CLAIM, csrf_token)
    segment = session.get(TranscriptSegment, segment_id)
    if segment is None or segment.pipeline_run_id != run_id:
        raise HTTPException(status_code=404, detail="no such segment in this run")
    settings: Settings = request.app.state.settings
    try:
        undo_join(
            session,
            segment=segment,
            join_key=join_key,
            expected_revision=revision,
            operator=operator,
            grace_seconds=settings.UNDO_GRACE_SECONDS,
            restore_verified=restore_verified,
            user_id=identity.user_id,
        )
    except UndoArchivedSpeakerError as exc:
        raise HTTPException(
            status_code=409, detail=str(exc), headers=_UNDO_ARCHIVED_SPEAKER_HEADERS
        ) from exc
    except (UndoDriftError, UndoExpiredError, ConflictingReplayError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except UndoError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    response = _labels_response(request, session, run)
    session.commit()
    return response


def _word_marks_payload(
    session: Session, run_id: uuid.UUID, settings: Settings, *,
    focus_segment_id: uuid.UUID | None,
) -> dict[str, Any]:
    """Map an unplaceable-mark backstop to the export's operator-facing 409."""
    try:
        return build_word_marks_payload(
            session, run_id, settings, focus_segment_id=focus_segment_id,
        )
    except UnplaceableWordMarkError as exc:
        raise HTTPException(
            status_code=409, detail=str(WordMarkPlacementError(session, exc)),
        ) from exc


@router.get("/review/{run_id}/word-marks")
def run_word_marks(
    run_id: uuid.UUID, request: Request, operator: OperatorDep, session: SessionDep,
    segment: Annotated[uuid.UUID | None, Query()] = None,
) -> dict[str, Any]:
    """Read clean-up status, optionally including every word of a parent."""
    # One snapshot for text, marks and settings: GET takes no claim lock, so a
    # write committing mid-build must not mix old text with new marks.
    session.commit()
    session.connection(execution_options={"isolation_level": "REPEATABLE READ"})
    _run_or_404(session, run_id)
    if segment is not None:
        row = session.get(TranscriptSegment, segment)
        if row is None or row.pipeline_run_id != run_id:
            raise HTTPException(status_code=404, detail="no such segment in this run")
    return _word_marks_payload(
        session, run_id, request.app.state.settings, focus_segment_id=segment,
    )


@router.post("/review/{run_id}/segments/{segment_id}/word-marks", openapi_extra=NOT_SPEAKER_WRITE)
def mark_segment_word(
    run_id: uuid.UUID, segment_id: uuid.UUID, request: Request,
    identity: CurrentUserDep, operator: OperatorDep, session: SessionDep,
    token: Annotated[uuid.UUID, Form()],
    nonce: Annotated[str, Form(min_length=8, max_length=64)],
    action: Annotated[Literal["keep", "omit", "clear"], Form()],
    start: Annotated[int, Form()], end: Annotated[int, Form()],
) -> dict[str, Any]:
    """Append a unit-aligned ruling; replays return current state without undo."""
    try:
        verify_claim(session, run_id, token, for_update=True)
    except ClaimMismatchError as exc:
        raise _claim_conflict(exc) from exc
    segment = session.get(TranscriptSegment, segment_id)
    if segment is None or segment.pipeline_run_id != run_id:
        raise HTTPException(status_code=404, detail="no such segment in this run")
    settings: Settings = request.app.state.settings
    replay = session.scalar(select(SegmentWordMark.id).where(
        SegmentWordMark.idempotency_key == nonce,
    ))
    # A clear removes its validation target, and later writes can change the
    # shown text/list. The writer checks the complete immutable replay payload.
    if replay is None:
        if action == "clear":
            if (segment_id, start, end) not in effective_marks(session, run_id):
                raise HTTPException(
                    status_code=409, detail="This word has no clean-up mark to clear.",
                )
        else:
            before = _word_marks_payload(session, run_id, settings, focus_segment_id=segment_id)
            emissions = [e for e in before["emissions"] if e["segmentId"] == str(segment_id)]
            if not any(e["markable"] for e in emissions):
                reason = emissions[0]["reason"] if emissions else UNMARKABLE_NO_TIMINGS
                raise HTTPException(status_code=409, detail=reason)
            unit = next((
                u for e in emissions for u in e["units"]
                if (u["start"], u["end"]) == (start, end)
            ), None)
            if unit is None:
                # A word in a piece that takes no marks (an edited piece,
                # slice 3) gets that piece's reason, not a bad-word error.
                closed = next((
                    e for e in emissions
                    if not e["markable"] and e["wordStart"] is not None
                    and e["wordStart"] <= start and end <= e["wordEnd"]
                ), None)
                if closed is not None:
                    raise HTTPException(status_code=409, detail=closed["reason"])
                raise HTTPException(status_code=422, detail="choose a whole word")
            # Only a word the filler list removes can be kept. listRemoves also
            # covers a kept word and an omitted filler word (#872), so a keep
            # supersedes an omit there; an omitted ordinary word is brought
            # back with clear instead, leaving no keep behind.
            if action == "keep" and not unit["listRemoves"]:
                raise HTTPException(
                    status_code=409, detail="Only a word the filler list removes can be kept.",
                )
    try:
        row, adopted = record_word_mark(
            session, run_id=run_id, segment_id=segment_id, start=start, end=end,
            action=WordMarkAction(action), operator=operator, user_id=identity.user_id,
            idempotency_key=nonce,
        )
    except ConflictingReplayError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except WordRangeError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    session.flush()
    session.refresh(row)
    undo = None if adopted else {
        "kind": "word-mark", "markId": str(row.id), "expiresAt": _undo_expires_at(row, settings),
    }
    # Built before the commit, so a failed response never hides a committed write.
    payload = _word_marks_payload(session, run_id, settings, focus_segment_id=segment_id)
    payload["undo"] = undo
    session.commit()
    return payload


@router.post("/review/{run_id}/undo/word-mark", openapi_extra=NOT_SPEAKER_WRITE)
def undo_segment_word_mark(
    run_id: uuid.UUID, request: Request, identity: CurrentUserDep,
    operator: OperatorDep, session: SessionDep,
    token: Annotated[uuid.UUID, Form()], csrf_token: Annotated[str, Form()],
    mark_id: Annotated[uuid.UUID, Form()], nonce: Annotated[str | None, Form()] = None,
) -> dict[str, Any]:
    """Undo a recent, still-current mark and reconcile its parent words."""
    try:
        verify_claim(session, run_id, token, for_update=True)
    except ClaimMismatchError as exc:
        raise _claim_conflict(exc) from exc
    _require_csrf(request, CSRF_CLAIM, csrf_token)
    settings: Settings = request.app.state.settings
    original = session.get(SegmentWordMark, mark_id)
    focus = original.segment_id if original is not None else None
    try:
        undo_word_mark(
            session, run_id=run_id, mark_id=mark_id, operator=operator,
            user_id=identity.user_id, grace_seconds=settings.UNDO_GRACE_SECONDS,
        )
    except (UndoDriftError, UndoExpiredError, ConflictingReplayError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except UndoError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    payload = _word_marks_payload(session, run_id, settings, focus_segment_id=focus)
    session.commit()
    return payload


@router.get("/review/{run_id}/segments/{segment_id}/words")
def segment_words(
    run_id: uuid.UUID,
    segment_id: uuid.UUID,
    operator: OperatorDep,
    session: SessionDep,
) -> JSONResponse:
    """The active segment's word tokens for the split UI (issue #59), fetched
    LAZILY only when the operator enters split mode — never bloating the shared
    read payload with every run's words. Reports ``splittable`` (+ a reason when
    not) so the console shows an honest disabled affordance rather than a
    split that would fail, and ``blockedBy: "edited"`` when the operator's own
    edit is the only obstacle, so the console can offer to undo it (#872)."""
    segment = session.get(TranscriptSegment, segment_id)
    if segment is None or segment.pipeline_run_id != run_id:
        raise HTTPException(status_code=404, detail="no such segment in this run")
    words = splittable_words(segment)
    if words is None:
        # The real cause, even when the line is also edited: undoing an edit
        # would not make it splittable, so the console must not offer that.
        reason = unsplittable_reason(segment) or UNSPLITTABLE_NO_TIMINGS
        return JSONResponse(
            {
                "segmentId": str(segment_id),
                "splittable": False,
                "reason": reason,
                "blockedBy": None,
                "words": [],
            }
        )
    if _segment_is_corrected(session, segment_id):
        # Only the operator's edit stands in the way; "blockedBy" lets the
        # console offer to undo it (#872).
        return JSONResponse(
            {
                "segmentId": str(segment_id),
                "splittable": False,
                "reason": EDITED_LINE_SPLIT_REASON,
                "blockedBy": "edited",
                "words": [],
            }
        )
    return JSONResponse(
        {
            "segmentId": str(segment_id),
            "splittable": True,
            "reason": None,
            "blockedBy": None,
            "words": [{"start": w.start, "end": w.end, "word": w.text} for w in words],
        }
    )


@router.post("/review/{run_id}/labels/{label}/enroll", openapi_extra=SPEAKER_WRITE)
def enroll(
    run_id: uuid.UUID,
    label: str,
    request: Request,
    identity: CurrentUserDep,
    operator: OperatorDep,
    session: SessionDep,
    token: Annotated[uuid.UUID, Form()],
    nonce: Annotated[str, Form(min_length=8, max_length=64)],
    display_name: Annotated[str, Form()],
    rematch_seen: Annotated[int | None, Form()] = None,
) -> Response:
    try:
        run = verify_claim(session, run_id, token, for_update=True)
    except ClaimMismatchError as exc:
        raise _claim_conflict(exc) from exc
    if (refused := _check_rematch_seen(request, session, run, rematch_seen)) is not None:
        return refused
    settings: Settings = request.app.state.settings
    # Only a fresh enrollment announces, never a replay of one.
    is_replay = decision_exists(session, nonce)
    try:
        enrollment = enroll_new_speaker(
            session,
            run_id=run_id,
            diarization_label=label,
            display_name=display_name,
            operator=operator,
            idempotency_key=nonce,
            gates=gates_from_settings(settings),
            user_id=identity.user_id,
        )
    except EnrollmentError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ConflictingReplayError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    if settings.console_activity_enabled and not is_replay:
        # Resolve the authoritative roster name from the speaker row, never the
        # submitted display_name: a replay reuses an existing (maybe renamed)
        # speaker and enroll deliberately ignores the posted name then.
        enrolled = session.get(Speaker, enrollment.speaker_id)
        if enrolled is not None:
            record_speaker_identified(
                session,
                run_id=run_id,
                decision_id=enrollment.decision_id,
                speaker_name=enrolled.display_name,
                speaker_id=enrolled.id,
            )
    undo = None
    if not is_replay:
        undo = {
            "kind": "enroll",
            "decisionId": str(enrollment.decision_id),
            "expiresAt": (
                datetime.now(UTC) + timedelta(seconds=settings.UNDO_GRACE_SECONDS)
            ).isoformat(),
        }
    return _labels_response(
        request, session, run, undo=undo, include_speakers=True,
    )


_NAMING_CONFLICT_HEADERS = {"X-Voxint-Conflict": "naming-plan"}


def _undo_windows(settings: Settings) -> UndoWindows:
    return UndoWindows(
        grace_seconds=settings.UNDO_GRACE_SECONDS,
        cross_recording_seconds=settings.UNDO_CROSS_RECORDING_GRACE_SECONDS,
    )


def _plan_json(
    plan: NamingPlan, settings: Settings, rematch_seq: int | None = None
) -> dict[str, Any]:
    """The plan for the island, with the undo window its confirm step names
    and, for a naming confirm, the ``rematchSeq`` it was planned at (#935),
    which the confirm posts back as ``rematch_seen``."""
    body = plan.to_json()
    if rematch_seq is not None:
        body["rematchSeq"] = rematch_seq
    body["undoSeconds"] = (
        settings.UNDO_CROSS_RECORDING_GRACE_SECONDS
        if plan.placeholder and plan.others
        else settings.UNDO_GRACE_SECONDS
    )
    return body


def _naming_error(
    exc: NamingError, settings: Settings, rematch_seq: int | None = None
) -> Response:
    """A refusal, or a plan the operator must (re)confirm: 409 with the fresh
    plan, marked so the island never reads it as a claim loss."""
    if isinstance(exc, NamingConfirmRequired | NamingPlanChanged):
        return JSONResponse(
            {"detail": str(exc), "plan": _plan_json(exc.plan, settings, rematch_seq)},
            status_code=409,
            headers=_NAMING_CONFLICT_HEADERS,
        )
    body: dict[str, Any] = {"detail": str(exc)}
    if isinstance(exc, TooLittleSpeechError):
        # The voice has no voice sample to save (#880): its real reason, in
        # the console's words, and the code the card note uses.
        body["detail"] = naming_refusal_text(exc.code)
        body["reason"] = exc.code
    if isinstance(exc, NameTakenError):
        body["nameTaken"] = {"speakerId": str(exc.speaker_id), "name": exc.name}
    return JSONResponse(body, status_code=400)


def _name_undo_payload(outcome: NamingOutcome) -> dict[str, Any] | None:
    if outcome.event_id is None or outcome.undo_expires_at is None or outcome.replay:
        return None
    return {
        "kind": "name",
        # "name" for a first naming of a saved voice, "rename" otherwise (#935).
        "action": outcome.plan.shown_action,
        "placeholder": outcome.plan.placeholder,
        "eventId": str(outcome.event_id),
        "expiresAt": outcome.undo_expires_at.isoformat(),
        "speakerId": str(outcome.speaker_id) if outcome.speaker_id else None,
        "speakerName": outcome.speaker_name,
        "oldName": outcome.plan.old_name,
        "shownName": outcome.plan.shown_name,
        "otherRecordings": len(outcome.plan.others),
    }


@router.get("/review/{run_id}/labels/{label}/name-plan", openapi_extra=SPEAKER_WRITE)
def name_plan(
    run_id: uuid.UUID,
    label: str,
    request: Request,
    operator: OperatorDep,
    session: SessionDep,
    token: Annotated[uuid.UUID, Query()],
    display_name: Annotated[str, Query()],
    rematch_seen: Annotated[int | None, Query()] = None,
) -> Response:
    """What naming this voice would do, for the confirm step. Reads only."""
    try:
        run = verify_claim(session, run_id, token)
    except ClaimMismatchError as exc:
        raise _claim_conflict(exc) from exc
    if (refused := _check_rematch_seen(request, session, run, rematch_seen)) is not None:
        return refused
    # The checked value is the one the plan answers with; a re-match
    # committing while it is planned refuses it (_rematched_since).
    seq = run.rematch_seq
    try:
        # "refuse" for the chip too, by maintainer decision: a heard name an
        # active person already has shows the quote with no button (#833).
        plan = plan_naming(session, run_id, label, display_name, existing="refuse")
    except NamingError as exc:
        answer = _naming_error(exc, request.app.state.settings, seq)
    else:
        answer = JSONResponse(_plan_json(plan, request.app.state.settings, seq))
    if (moved := _rematched_since(request, session, run, seq)) is not None:
        return moved
    return answer


@router.get("/review/{run_id}/speakers/{speaker_id}/rename-plan", openapi_extra=SPEAKER_WRITE)
def rename_plan(
    run_id: uuid.UUID,
    speaker_id: uuid.UUID,
    request: Request,
    operator: OperatorDep,
    session: SessionDep,
    token: Annotated[uuid.UUID, Query()],
    display_name: Annotated[str, Query()],
    label: Annotated[str | None, Query()] = None,
    rematch_seen: Annotated[int | None, Query()] = None,
) -> Response:
    """What renaming this person would do, for the confirm step. Reads only.
    ``label`` is the voice the popover was opened on."""
    try:
        run = verify_claim(session, run_id, token)
    except ClaimMismatchError as exc:
        raise _claim_conflict(exc) from exc
    if (refused := _check_rematch_seen(request, session, run, rematch_seen)) is not None:
        return refused
    seq = run.rematch_seq
    try:
        voice = placeholder_label(session, run_id, speaker_id, preferred=label)
        plan = (
            plan_naming(session, run_id, voice, display_name, existing="refuse")
            if voice is not None
            else plan_rename(session, speaker_id, display_name, run_id=run_id)
        )
    except NamingError as exc:
        answer = _naming_error(exc, request.app.state.settings, seq)
    else:
        answer = JSONResponse(_plan_json(plan, request.app.state.settings, seq))
    if (moved := _rematched_since(request, session, run, seq)) is not None:
        return moved
    return answer


@router.post("/review/{run_id}/labels/{label}/name", openapi_extra=SPEAKER_WRITE)
def name_voice_route(
    run_id: uuid.UUID,
    label: str,
    request: Request,
    identity: CurrentUserDep,
    operator: OperatorDep,
    session: SessionDep,
    token: Annotated[uuid.UUID, Form()],
    csrf_token: Annotated[str, Form()],
    nonce: Annotated[str, Form(min_length=8, max_length=64)],
    display_name: Annotated[str, Form()],
    expected: Annotated[str | None, Form()] = None,
    rematch_seen: Annotated[int | None, Form()] = None,
) -> Response:
    """Name one voice through the shared naming path (card Create, the chip,
    and Rename on an auto-saved voice). A placeholder rename needs ``expected``,
    the fingerprint of the plan the operator confirmed."""
    try:
        run = verify_claim(session, run_id, token, for_update=True)
    except ClaimMismatchError as exc:
        raise _claim_conflict(exc) from exc
    _require_csrf(request, CSRF_CLAIM, csrf_token)
    if (refused := _check_rematch_seen(request, session, run, rematch_seen)) is not None:
        return refused
    settings: Settings = request.app.state.settings
    try:
        outcome = name_label(
            session,
            run_id,
            label,
            display_name,
            operator=operator,
            user_id=identity.user_id,
            idempotency_key=nonce,
            # "refuse" for the chip too (maintainer decision, #833): a namesake
            # is chosen in the picker, never assigned by a typed or heard name.
            existing="refuse",
            expected=expected or None,
            gates=gates_from_settings(settings),
            windows=_undo_windows(settings),
            activity_enabled=settings.console_activity_enabled,
        )
    except NamingError as exc:
        seq = run.rematch_seq
        session.rollback()
        return _naming_error(exc, request.app.state.settings, seq)
    except ConflictingReplayError as exc:
        session.rollback()
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    undo: dict[str, Any] | None = _name_undo_payload(outcome)
    if undo is None and not outcome.replay and outcome.decision_id is not None:
        kind = "enroll" if outcome.plan.action == "enroll" else "decide"
        undo = {
            "kind": kind,
            "decisionId": str(outcome.decision_id),
            "expiresAt": (
                datetime.now(UTC) + timedelta(seconds=settings.UNDO_GRACE_SECONDS)
            ).isoformat(),
            "speakerName": outcome.speaker_name,
        }
    session.commit()
    return _labels_response(request, session, run, undo=undo, include_speakers=True)


@router.post("/review/{run_id}/speakers/{speaker_id}/rename", openapi_extra=SPEAKER_WRITE)
def rename_person_route(
    run_id: uuid.UUID,
    speaker_id: uuid.UUID,
    request: Request,
    identity: CurrentUserDep,
    operator: OperatorDep,
    session: SessionDep,
    token: Annotated[uuid.UUID, Form()],
    csrf_token: Annotated[str, Form()],
    nonce: Annotated[str, Form(min_length=8, max_length=64)],
    display_name: Annotated[str, Form()],
    expected: Annotated[str | None, Form()] = None,
    label: Annotated[str | None, Form()] = None,
    rematch_seen: Annotated[int | None, Form()] = None,
) -> Response:
    """Rename a person from the transcript popover, with history and undo."""
    try:
        run = verify_claim(session, run_id, token, for_update=True)
    except ClaimMismatchError as exc:
        raise _claim_conflict(exc) from exc
    _require_csrf(request, CSRF_CLAIM, csrf_token)
    if (refused := _check_rematch_seen(request, session, run, rematch_seen)) is not None:
        return refused
    settings: Settings = request.app.state.settings
    try:
        # An unnamed placeholder shown in this recording is named through its
        # voice, like the card, so the rename also writes the human ASSIGN.
        voice = placeholder_label(
            session, run_id, speaker_id, preferred=label, idempotency_key=nonce
        )
        if voice is not None:
            outcome = name_label(
                session,
                run_id,
                voice,
                display_name,
                operator=operator,
                user_id=identity.user_id,
                idempotency_key=nonce,
                existing="refuse",
                expected=expected or None,
                gates=gates_from_settings(settings),
                windows=_undo_windows(settings),
                activity_enabled=settings.console_activity_enabled,
                speaker_id=speaker_id,
            )
        else:
            outcome = rename_speaker_recorded(
                session,
                speaker_id,
                display_name,
                run_id=run_id,
                operator=operator,
                user_id=identity.user_id,
                idempotency_key=nonce,
                expected=expected or None,
                windows=_undo_windows(settings),
            )
    except NamingError as exc:
        seq = run.rematch_seq
        session.rollback()
        return _naming_error(exc, request.app.state.settings, seq)
    except ConflictingReplayError as exc:
        session.rollback()
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    session.commit()
    return _labels_response(
        request, session, run, undo=_name_undo_payload(outcome), include_speakers=True
    )


@router.post("/review/{run_id}/undo/name", openapi_extra=NOT_SPEAKER_WRITE)
def undo_name_route(
    run_id: uuid.UUID,
    request: Request,
    identity: CurrentUserDep,
    operator: OperatorDep,
    session: SessionDep,
    token: Annotated[uuid.UUID, Form()],
    csrf_token: Annotated[str, Form()],
    event_id: Annotated[uuid.UUID, Form()],
    nonce: Annotated[str, Form(min_length=8, max_length=64)],
) -> Response:
    """Undo a rename made in this recording. A refusal is a 409 whose detail is
    the operator-facing reason; the toast shows it as is."""
    try:
        run = verify_claim(session, run_id, token, for_update=True)
    except ClaimMismatchError as exc:
        raise _claim_conflict(exc) from exc
    _require_csrf(request, CSRF_CLAIM, csrf_token)
    try:
        result = undo_naming(
            session,
            event_id,
            operator=operator,
            user_id=identity.user_id,
            idempotency_key=nonce,
            run_id=run_id,
            allow_decision=True,
        )
    except (UndoDriftError, UndoExpiredError) as exc:
        session.rollback()
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except (UndoError, NamingError) as exc:
        session.rollback()
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    session.commit()
    return _labels_response(
        request,
        session,
        run,
        include_speakers=True,
        undone={
            "assetsRestored": result.assets_restored,
            "assetsRegenerated": result.assets_regenerated,
            "note": asset_report_text(result),
        },
    )


# Transcript downloads: one attributed read shaped by a pure formatter (see
# voxint/export). The sibling extensions (.txt/.srt/.vtt/.json) share the CLI's
# exact byte output through render_transcript, so a download and a piped
# `voxint export … --format …` can never disagree. RTTM lives on its own route
# (it reads diarization turns, not attributed lines). All accept
# ?text=corrected|enhanced|raw (default corrected: operator corrections applied
# over enhanced/raw; enhanced = pipeline text, no corrections; raw = immutable
# ASR evidence), except RTTM which is speaker-label-only.
def _export_translated_texts(
    session: Session,
    run_id: uuid.UUID,
    lang: str,
    variant: TranscriptText,
) -> list[str]:
    """Validated translated texts in emission order, or a fail-closed HTTP error.

    Fail-closed policy: 422 for an unknown code or a raw/enhanced variant
    (a translation is a rendition of the reviewed transcript only), 409
    when no current generation exists or the transcript has changed since
    it was generated. Substitution is by line order within the generation;
    the hash equality is what proves the order still describes this
    transcript. Subtitle cue timing is untouched (no reflow) — translated
    captions may read fast, and the docs say so.
    """
    target = normalized_language(lang)
    if target is None or target not in LANGUAGE_NAMES:
        raise HTTPException(status_code=422, detail=f"unknown translation language code {lang!r}")
    if variant is not TranscriptText.CORRECTED:
        raise HTTPException(
            status_code=422,
            detail=(
                "A translation covers the reviewed transcript only. Leave out"
                " text= (or use text=corrected) when you set lang=."
            ),
        )
    label = language_label(target)
    head = current_translation(session, run_id, target)
    if head is None:
        # Job lookup only on the failure path (review finding): a
        # successful export must not scan the run's job history just to
        # phrase a 409 it will never raise.
        job = active_or_last_translation_job(session, run_id)
        running = (
            job is not None
            and job.status in _TRANSLATION_ACTIVE_STATUSES
            and job.target_language == target
        )
        raise HTTPException(
            status_code=409,
            detail=(
                f"The {label} translation is still being generated. Try again"
                " when it finishes."
                if running
                else f"This recording has no {label} translation yet. Translate it"
                f" into {label} in the editor first, then try again."
            ),
        )
    try:
        current_hash = translation_source_hash(load_translation_source(session, run_id))
    except TranslationError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    texts = translation_texts(head)
    if head.source_content_hash != current_hash:
        raise HTTPException(status_code=409, detail=_translation_stale_detail(target))
    return texts


def _export_cleaned_variant(session: Session, run_id: uuid.UUID) -> CleanedVariant:
    """The run's fresh cleaned variant (#758), or a fail-closed 409.

    Like a translation: 409 when no generation exists, one is being
    generated, or the transcript changed since. A current generation stays
    exportable while a regeneration runs. The caller reads this check and
    the render in one REPEATABLE READ snapshot, so an edit committing in
    between cannot pair one generation with another transcript.
    """
    head = current_cleanup(session, run_id)
    if head is not None:
        try:
            current_hash = translation_source_hash(load_translation_source(session, run_id))
        except TranslationError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        if head.source_content_hash == current_hash:
            return CleanedVariant(cleanup_texts(head), cleanup_omits(head))
    job = active_or_last_cleanup_job(session, run_id)
    if job is not None and cleanup_job_active(job):
        detail = (
            "The LLM clean-up is still being generated. Try again when it finishes."
        )
    elif head is None:
        detail = (
            "This recording has no LLM clean-up yet. Generate one on the LLM"
            " clean-up page first."
        )
    else:
        detail = _CLEANED_STALE_DETAIL
    raise HTTPException(status_code=409, detail=detail)


_CLEANED_STALE_DETAIL = (
    "The LLM clean-up is out of date because the transcript changed after it"
    " was made. Generate it again on the LLM clean-up page, then try again."
)


def _export_transcript(
    request: Request,
    run_id: uuid.UUID,
    session: Session,
    fmt: TranscriptFormat,
    text: str | None,
    *,
    timestamps: bool = True,
    lang: str | None = None,
    style: str | None = None,
    fillers: str | None = None,
    repeats: str | None = None,
    marks: str | None = None,
) -> Response:
    # text=cleaned (#758) is console-only and never a TranscriptText member,
    # so it is recognised here, before the shared parser refuses it.
    cleaned = text == CLEANED_TEXT
    # Read before the cleaned variant's snapshot commit below.
    source_path = _run_or_404(session, run_id).media_item.source_path
    try:
        variant = TranscriptText.CORRECTED if cleaned else parse_transcript_text(text)
        if cleaned and lang is not None:
            raise ExportOptionError("a translation cannot be combined with the cleaned variant")
        selected_style = parse_style(style, fmt)
        drop_fillers = parse_fillers(fillers, fmt, selected_style)
        if drop_fillers and lang is not None:
            raise ExportOptionError("fillers cannot be combined with a translation")
        if drop_fillers and cleaned:
            raise ExportOptionError("fillers cannot be combined with the cleaned variant")
        drop_repeats = parse_repeats(repeats, fmt, selected_style)
        if drop_repeats and lang is not None:
            raise ExportOptionError("repeats cannot be combined with a translation")
        if drop_repeats and cleaned:
            raise ExportOptionError("repeats cannot be combined with the cleaned variant")
        # marks=apply (#872, console only): the editor's downloads leave out
        # the words marked Omit, without the filler list.
        apply_marks = parse_marks(marks, fmt)
        if apply_marks and lang is not None:
            raise ExportOptionError("marks cannot be combined with a translation")
        if apply_marks and cleaned:
            raise ExportOptionError("marks cannot be combined with the cleaned variant")
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    try:
        filler_list = (
            resolve_run_filler_list(session, run_id, request.app.state.settings)
            if drop_fillers
            else None
        )
    except FillerListError as exc:
        # A broken saved list is server state the operator repairs in settings,
        # not a bad request: 409, like the stale-translation refusal.
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    texts = _export_translated_texts(session, run_id, lang, variant) if lang is not None else None
    cleaned_variant = None
    if cleaned:
        # One snapshot for the freshness check and the render, as for the
        # word-marks GET: an export takes no claim lock. Only after every
        # refusal above, so a refused request never ends the transaction.
        session.commit()
        session.connection(execution_options={"isolation_level": "REPEATABLE READ"})
        cleaned_variant = _export_cleaned_variant(session, run_id)
    try:
        content = render_run_transcript(
            session,
            run_id,
            fmt,
            text=variant,
            timestamps=timestamps,
            style=selected_style,
            translated_texts=texts,
            fillers=filler_list,
            drop_repeats=drop_repeats,
            cleaned=cleaned_variant,
            apply_marks=apply_marks,
        )
    except ExportOptionError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except WordMarkPlacementError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except TranslationMismatchError as exc:
        detail = _CLEANED_STALE_DETAIL if cleaned else _translation_stale_detail(lang or "")
        raise HTTPException(status_code=409, detail=detail) from exc
    # Named after the recording and the copy it is, so the menu's downloads
    # never share a filename (a copy without fillers says so, #880). Only txt
    # and md honor the timestamps flag; a named txt profile fixes its own
    # timing, and its name says which.
    timed = timestamps
    if selected_style is TxtProfile.READING:
        timed = False
    elif selected_style is TxtProfile.CLOCK:
        timed = True
    disposition = export_disposition(
        source_path,
        fmt.value,
        timestamps=timed,
        variant=CLEANED_TEXT if cleaned else variant.value,
        lang=lang,
        no_fillers=drop_fillers,
    )
    return Response(
        content=content,
        media_type=MEDIA_TYPES[fmt.value],
        headers={"Content-Disposition": disposition},
    )


def _translation_stale_detail(lang: str) -> str:
    """Use the same stale response for content and emission-count mismatches."""
    label = language_label(normalized_language(lang) or lang)
    return (
        f"The {label} translation is out of date because the transcript"
        " changed after it was made. Use Re-translate, then try again."
    )


@router.get("/review/{run_id}/export.txt")
def export_transcript_txt(
    request: Request,
    run_id: uuid.UUID,
    operator: OperatorDep,
    session: SessionDep,
    text: str | None = None,
    timestamps: bool = True,
    lang: str | None = None,
    style: str | None = None,
    fillers: str | None = None,
    repeats: str | None = None,
    marks: str | None = None,
) -> Response:
    # ?timestamps=false drops the [start end] bracket column for a clean
    # reading copy (issue #52). Only txt and md honor the flag.
    # ?lang=<code> substitutes the current fresh translation (issue #133) —
    # fail closed, see _export_translated_texts. All five formats take it.
    return _export_transcript(
        request,
        run_id,
        session,
        TranscriptFormat.TXT,
        text,
        timestamps=timestamps,
        lang=lang,
        style=style,
        fillers=fillers,
        repeats=repeats,
        marks=marks,
    )


@router.get("/review/{run_id}/export.md")
def export_transcript_md(
    request: Request,
    run_id: uuid.UUID,
    operator: OperatorDep,
    session: SessionDep,
    text: str | None = None,
    timestamps: bool = True,
    lang: str | None = None,
    style: str | None = None,
    fillers: str | None = None,
    repeats: str | None = None,
    marks: str | None = None,
) -> Response:
    # Readable Markdown (issue #65): ## speaker headings + merged blockquotes.
    # ?timestamps=false drops the per-paragraph time range for a clean copy.
    return _export_transcript(
        request,
        run_id,
        session,
        TranscriptFormat.MARKDOWN,
        text,
        timestamps=timestamps,
        lang=lang,
        style=style,
        fillers=fillers,
        repeats=repeats,
        marks=marks,
    )


@router.get("/review/{run_id}/export.srt")
def export_transcript_srt(
    request: Request,
    run_id: uuid.UUID,
    operator: OperatorDep,
    session: SessionDep,
    text: str | None = None,
    lang: str | None = None,
    style: str | None = None,
    fillers: str | None = None,
    repeats: str | None = None,
    marks: str | None = None,
) -> Response:
    return _export_transcript(
        request,
        run_id,
        session,
        TranscriptFormat.SRT,
        text,
        lang=lang,
        style=style,
        fillers=fillers,
        repeats=repeats,
        marks=marks,
    )


@router.get("/review/{run_id}/export.vtt")
def export_transcript_vtt(
    request: Request,
    run_id: uuid.UUID,
    operator: OperatorDep,
    session: SessionDep,
    text: str | None = None,
    lang: str | None = None,
    style: str | None = None,
    fillers: str | None = None,
    repeats: str | None = None,
    marks: str | None = None,
) -> Response:
    return _export_transcript(
        request,
        run_id,
        session,
        TranscriptFormat.VTT,
        text,
        lang=lang,
        style=style,
        fillers=fillers,
        repeats=repeats,
        marks=marks,
    )


@router.get("/review/{run_id}/export.json")
def export_transcript_json(
    request: Request,
    run_id: uuid.UUID,
    operator: OperatorDep,
    session: SessionDep,
    text: str | None = None,
    lang: str | None = None,
    style: str | None = None,
    fillers: str | None = None,
    repeats: str | None = None,
    marks: str | None = None,
) -> Response:
    return _export_transcript(
        request,
        run_id,
        session,
        TranscriptFormat.JSON,
        text,
        lang=lang,
        style=style,
        fillers=fillers,
        repeats=repeats,
        marks=marks,
    )


@router.get("/review/{run_id}/export.rttm")
def export_transcript_rttm(
    run_id: uuid.UUID,
    operator: OperatorDep,
    session: SessionDep,
    style: str | None = None,
    fillers: str | None = None,
    repeats: str | None = None,
    marks: str | None = None,
) -> Response:
    run = _run_or_404(session, run_id)
    try:
        selected_style = parse_style(style, None)
        parse_fillers(fillers, None, selected_style)
        parse_repeats(repeats, None, selected_style)
        parse_marks(marks, None)
    except ExportOptionError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return Response(
        content=render_run_rttm(session, run_id),
        media_type=MEDIA_TYPES["rttm"],
        headers={"Content-Disposition": export_disposition(run.media_item.source_path, "rttm")},
    )


# ---- Operator annotation layer (issue #86) --------------------------------
# Thin handlers over voxint.adjudication.annotations: the service owns all
# coordinate math, classification, idempotency, and staleness; routes only
# parse the wire shape, gate auth/claim/CSRF, and map AnnotationError to HTTP
# (docs/annotations.md). Reads need onboarding only; run-scoped writes need the
# live review claim; global tag writes are CSRF-gated like run notes.


@router.get("/review/{run_id}/annotations")
def list_annotations(
    run_id: uuid.UUID,
    operator: OperatorDep,
    session: SessionDep,
    tag: Annotated[list[uuid.UUID] | None, Query()] = None,
) -> JSONResponse:
    """The run's live annotations (transcript order) resolved against the current
    render, plus the tag universe. Onboarding-auth only — no claim, so a reviewer
    can read annotations without holding the slot. Repeated ``?tag=`` is an
    OR-union filter, identically in the panel and exports; an unknown tag id in
    the filter fails closed (404)."""
    _run_or_404(session, run_id)
    tag_ids = tag or []
    _require_filter_tags_exist(session, tag_ids)
    return JSONResponse(_annotations_payload(session, run_id, tag_ids))


@router.get("/review/{run_id}/annotations/export.md")
def export_annotations_md(
    run_id: uuid.UUID,
    operator: OperatorDep,
    session: SessionDep,
    tag: Annotated[list[uuid.UUID] | None, Query()] = None,
) -> Response:
    """All (filtered) highlights as Markdown pull-quotes in canonical transcript
    order (issue #86), joined by a thematic-break separator. Onboarding-auth only,
    NO claim — Copy is a read, available in a read-only review tab. Repeated
    ``?tag=`` is the same OR-union filter as the panel; an unknown tag id is 404.
    Fails ATOMICALLY with 409 ``X-Voxint-Conflict: stale`` if ANY matched highlight
    is stale (it is never silently omitted). An empty match is an empty body (200)."""
    run = _run_or_404(session, run_id)
    tag_ids = tag or []
    _require_filter_tags_exist(session, tag_ids)
    rows = annotations_for_run(session, run_id, tag_ids=tag_ids or None)
    if not rows:
        return Response(content="", media_type=ANNOTATION_MEDIA_TYPES["md"])
    lines = attributed_transcript(session, run_id, text=TranscriptText.CORRECTED)
    covered = load_covered_segments(session, run_id)
    resolved = {
        r.annotation_id: r
        for r in resolve_annotation_spans(
            lines, covered, [stored_anchor_from_row(row) for row in rows]
        )
    }
    tags_by_id = tags_for_annotations(session, [row.id for row in rows])
    source_title = _run_source_title(run)
    ordered = sorted(rows, key=lambda row: resolved_order_key(resolved[row.id]))
    quotes = [
        _pull_quote_markdown(
            resolved[row.id],
            lines,
            source_title=source_title,
            tags=[t.name for t in tags_by_id.get(row.id, [])],
            note=row.note,
        )
        for row in ordered
    ]
    return Response(
        content=ANNOTATION_BULK_SEPARATOR.join(quotes),
        media_type=ANNOTATION_MEDIA_TYPES["md"],
    )


@router.get("/review/{run_id}/annotations/{annotation_id}/export.md")
def export_annotation_md(
    run_id: uuid.UUID,
    annotation_id: uuid.UUID,
    operator: OperatorDep,
    session: SessionDep,
) -> Response:
    """One highlight as a Markdown pull-quote (issue #86). Onboarding-auth only,
    NO claim. A foreign, forged, or soft-deleted id is 404 (fail closed). A stale
    highlight is refused 409 ``X-Voxint-Conflict: stale`` — the operator refreshes
    or re-anchors it first."""
    run = _run_or_404(session, run_id)
    try:
        row = live_annotation_or_404(session, run_id, annotation_id)
    except AnnotationError as exc:
        raise _annotation_http_error(exc) from exc
    lines = attributed_transcript(session, run_id, text=TranscriptText.CORRECTED)
    covered = load_covered_segments(session, run_id)
    resolved = resolve_annotation_spans(lines, covered, [stored_anchor_from_row(row)])[0]
    tags = [t.name for t in tags_for_annotations(session, [row.id]).get(row.id, [])]
    markdown = _pull_quote_markdown(
        resolved,
        lines,
        source_title=_run_source_title(run),
        tags=tags,
        note=row.note,
    )
    return Response(content=markdown, media_type=ANNOTATION_MEDIA_TYPES["md"])


# ---------------------------------------------------------------------------
# JSON provenance manifest (issue #122)
# ---------------------------------------------------------------------------


def _stage_provenance_from_run(session: Session, run_id: uuid.UUID) -> dict[str, StageProvenance]:
    """Read per-stage model identity from the latest completed attempt."""
    stage_runs = (
        session.execute(select(StageRun).where(StageRun.pipeline_run_id == run_id)).scalars().all()
    )
    stages: dict[str, StageProvenance] = {}
    for sm in select_run_model_identity(stage_runs):
        if not sm.recorded:
            stages[sm.stage] = StageProvenance(
                attempt=sm.attempt or 0,
                finished_at=None,
                roles={},
            )
            continue
        best = None
        for sr in stage_runs:
            if sr.stage == sm.stage and sr.attempt == sm.attempt:
                best = sr
                break
        roles: dict[str, StageRole] = {}
        for mr in sm.roles:
            roles[mr.role] = StageRole(
                reachable=mr.reachable,
                model=mr.model,
                revision=mr.revision,
                engine=mr.engine,
            )
        stages[sm.stage] = StageProvenance(
            attempt=sm.attempt or 0,
            finished_at=best.finished_at if best else None,
            roles=roles,
        )
    return stages


def _clip_sha256(settings: Settings, stored_path: str) -> str:
    """Digest a clip file through the same media-root confinement the serving
    path applies (a stored path that escapes the root is never followed), read
    incrementally rather than whole-file. Unreadable or escaping paths yield
    the empty digest the manifest already uses for a missing file."""
    import hashlib

    try:
        path = _confined_clip_path(settings.media_root, stored_path)
    except ClipServiceError:
        return ""
    try:
        digest = hashlib.sha256()
        with path.open("rb") as fh:
            for block in iter(lambda: fh.read(1 << 20), b""):
                digest.update(block)
    except OSError:
        return ""
    return digest.hexdigest()


def _clip_ref_from_artifact(
    run_id: uuid.UUID, artifact: AudioArtifact, settings: Settings
) -> ClipRef:
    meta = artifact.meta or {}
    return ClipRef(
        id=artifact.id,
        download_url=f"/runs/{run_id}/clips/{artifact.id}",
        filename=clip_download_filename(run_id, artifact.id),
        sha256=_clip_sha256(settings, artifact.path),
        sample_rate=meta.get("sample_rate", 16000),
        channels=1,
        start_sample=meta.get("start_sample", 0),
        end_sample=meta.get("end_sample", 0),
    )


def _clip_ref_for_annotation(
    session: Session,
    run_id: uuid.UUID,
    annotation_id: uuid.UUID,
    settings: Settings,
) -> ClipRef | None:
    """Look up the latest non-reclaimed clip for an annotation."""
    row = (
        session.execute(
            select(AudioArtifact)
            .where(
                AudioArtifact.pipeline_run_id == run_id,
                AudioArtifact.kind == ArtifactKind.AUDIO_CLIP.value,
                AudioArtifact.reclaimed_at.is_(None),
                AudioArtifact.meta["annotation_id"].as_string() == str(annotation_id),
            )
            .order_by(AudioArtifact.created_at.desc(), AudioArtifact.id.desc())
            .limit(1)
        )
        .scalars()
        .first()
    )
    if row is None:
        return None
    return _clip_ref_from_artifact(run_id, row, settings)


def _clip_refs_for_run(
    session: Session, run_id: uuid.UUID, settings: Settings
) -> dict[str, ClipRef]:
    """Latest non-reclaimed clip per annotation, one query for the whole run.

    Keyed by the annotation id as a string (the ``meta`` JSON stores it that
    way). Shared by the bulk manifest, the ZIP bundle, and the evidence pack.
    """
    clip_rows = (
        session.execute(
            select(AudioArtifact).where(
                AudioArtifact.pipeline_run_id == run_id,
                AudioArtifact.kind == ArtifactKind.AUDIO_CLIP.value,
                AudioArtifact.reclaimed_at.is_(None),
            )
        )
        .scalars()
        .all()
    )
    latest: dict[str, AudioArtifact] = {}
    # (created_at, id) sort makes the "latest" pick deterministic on ties.
    for cr in sorted(clip_rows, key=lambda cr: (cr.created_at, cr.id.hex)):
        ann_id_str = (cr.meta or {}).get("annotation_id")
        if ann_id_str:
            latest[ann_id_str] = cr
    return {
        ann_id_str: _clip_ref_from_artifact(run_id, artifact, settings)
        for ann_id_str, artifact in latest.items()
    }


def _manifest_for_resolved(
    resolved: ResolvedAnnotation,
    row: TranscriptAnnotation,
    lines: Sequence[TranscriptLine],
    *,
    source_title: str,
    tags: Sequence[str],
    clip: ClipRef | None,
    media_id: uuid.UUID,
    run_id: uuid.UUID,
    media_sha256: str | None,
    app_version: str,
    stages: dict[str, StageProvenance],
    exported_at: datetime,
) -> dict[str, Any]:
    """Build a manifest dict for one resolved annotation."""
    clipped = clip_lines_for_export(resolved, lines)
    if (
        resolved.stale
        or not clipped
        or resolved.start_seconds is None
        or resolved.end_seconds is None
    ):
        raise HTTPException(
            status_code=409,
            detail="This highlight is stale. Refresh or re-anchor it, then export again.",
            headers=_ANNOTATION_STALE_HEADERS,
        )
    quote_lines = [
        QuoteLine(
            text=ln.text,
            speaker=ln.speaker,
            start_seconds=ln.start_seconds,
            end_seconds=ln.end_seconds,
        )
        for ln in clipped
    ]
    return build_quote_manifest(
        exported_at=exported_at,
        annotation_id=row.id,
        source_text_hash=row.source_text_hash,
        annotation_updated_at=row.updated_at,
        lines=quote_lines,
        timing_precision=resolved.timing_precision,
        tags=list(tags),
        note=row.note,
        clip=clip,
        media_id=media_id,
        run_id=run_id,
        source_title=source_title,
        media_sha256=media_sha256,
        app_version=app_version,
        stages=stages,
    )


@router.get("/review/{run_id}/annotations/{annotation_id}/export.json")
def export_annotation_json(
    run_id: uuid.UUID,
    annotation_id: uuid.UUID,
    request: Request,
    operator: OperatorDep,
    session: SessionDep,
) -> JSONResponse:
    """One highlight as a JSON provenance manifest (issue #122)."""
    from voxint import __version__

    run = _run_or_404(session, run_id)
    try:
        row = live_annotation_or_404(session, run_id, annotation_id)
    except AnnotationError as exc:
        raise _annotation_http_error(exc) from exc
    lines = attributed_transcript(session, run_id, text=TranscriptText.CORRECTED)
    covered = load_covered_segments(session, run_id)
    resolved = resolve_annotation_spans(lines, covered, [stored_anchor_from_row(row)])[0]
    tags = [t.name for t in tags_for_annotations(session, [row.id]).get(row.id, [])]
    settings: Settings = request.app.state.settings
    clip = _clip_ref_for_annotation(session, run_id, annotation_id, settings)
    stages = _stage_provenance_from_run(session, run_id)
    media_item = run.media_item
    manifest = _manifest_for_resolved(
        resolved,
        row,
        lines,
        source_title=_run_source_title(run),
        tags=tags,
        clip=clip,
        media_id=media_item.id,
        run_id=run_id,
        media_sha256=media_item.sha256,
        app_version=__version__,
        stages=stages,
        exported_at=datetime.now(UTC),
    )
    fn = f"voxint-{run_id.hex[:8]}-manifest-{annotation_id.hex[:8]}.json"
    return JSONResponse(
        content=manifest,
        headers={"Content-Disposition": f'attachment; filename="{fn}"'},
    )


@router.get("/review/{run_id}/annotations/export.json")
def export_annotations_json(
    run_id: uuid.UUID,
    operator: OperatorDep,
    session: SessionDep,
    request: Request,
    tag: Annotated[list[uuid.UUID] | None, Query()] = None,
) -> JSONResponse:
    """All (filtered) highlights as a JSON provenance bundle (issue #122)."""
    from voxint import __version__

    run = _run_or_404(session, run_id)
    tag_ids = tag or []
    _require_filter_tags_exist(session, tag_ids)
    rows = annotations_for_run(session, run_id, tag_ids=tag_ids or None)
    if not rows:
        empty = {
            "schema_version": 1,
            "kind": "quote_provenance_bundle",
            "quotes": [],
        }
        return JSONResponse(content=empty)
    lines = attributed_transcript(session, run_id, text=TranscriptText.CORRECTED)
    covered = load_covered_segments(session, run_id)
    resolved_map = {
        r.annotation_id: r
        for r in resolve_annotation_spans(
            lines, covered, [stored_anchor_from_row(row) for row in rows]
        )
    }
    tags_by_id = tags_for_annotations(session, [row.id for row in rows])
    settings: Settings = request.app.state.settings
    stages = _stage_provenance_from_run(session, run_id)
    media_item = run.media_item
    exported_at = datetime.now(UTC)

    # Batch clip lookup: one query for all annotation clips in this run.
    clips_by_ann = _clip_refs_for_run(session, run_id, settings)

    ordered = sorted(rows, key=lambda row: resolved_order_key(resolved_map[row.id]))
    quote_entries: list[dict[str, Any]] = []
    for row in ordered:
        resolved = resolved_map[row.id]
        ann_clip = clips_by_ann.get(str(row.id))
        entry = _manifest_for_resolved(
            resolved,
            row,
            lines,
            source_title=_run_source_title(run),
            tags=[t.name for t in tags_by_id.get(row.id, [])],
            clip=ann_clip,
            media_id=media_item.id,
            run_id=run_id,
            media_sha256=media_item.sha256,
            app_version=__version__,
            stages=stages,
            exported_at=exported_at,
        )
        quote_entries.append({"quote": entry["quote"], "clip": entry["clip"]})

    bundle = build_quote_bundle(
        exported_at=exported_at,
        media_id=media_item.id,
        run_id=run_id,
        source_title=_run_source_title(run),
        media_sha256=media_item.sha256,
        app_version=__version__,
        stages=stages,
        quotes=quote_entries,
    )
    fn = f"voxint-{run_id.hex[:8]}-manifests.json"
    return JSONResponse(
        content=bundle,
        headers={"Content-Disposition": f'attachment; filename="{fn}"'},
    )


# ---------------------------------------------------------------------------
# Bundled quote ZIP export (issue #281)
# ---------------------------------------------------------------------------

# Past this, the archive spools to disk instead of RAM (clips are tens of MB).
_ZIP_SPOOL_MAX_BYTES = 32 * 1024 * 1024
_ZIP_STREAM_CHUNK = 256 * 1024


# Member names carry the FULL annotation uuid (unlike the 8-hex attachment
# names): a bulk archive holds one member per annotation, and truncated ids
# could birthday-collide into duplicate ZIP entries that extractors silently
# overwrite (review finding, 2 engines).
def _quote_md_member_name(run_id: uuid.UUID, annotation_id: uuid.UUID) -> str:
    return f"voxint-{run_id.hex[:8]}-quote-{annotation_id.hex}.md"


def _manifest_member_name(run_id: uuid.UUID, annotation_id: uuid.UUID) -> str:
    return f"voxint-{run_id.hex[:8]}-manifest-{annotation_id.hex}.json"


def _zip_writestr(archive: zipfile.ZipFile, name: str, data: bytes | memoryview[int]) -> None:
    """Deflated text member with the deterministic 1980 epoch ZipInfo stamp."""
    archive.writestr(zipfile.ZipInfo(name), bytes(data), compress_type=zipfile.ZIP_DEFLATED)


def _zip_add_clip(
    archive: zipfile.ZipFile,
    session: Session,
    run_id: uuid.UUID,
    clip: ClipRef,
    settings: Settings,
    request: Request,
) -> None:
    """Copy one clip WAV into the archive, STORED (WAV PCM barely deflates and
    the CPU is better spent elsewhere). FAIL CLOSED when a manifest-referenced
    clip cannot be served (reclaimed or missing since the ref was built): a
    "defensible package" whose manifest names a clip must contain it, so the
    whole export carries the clip service's honest status instead of shipping
    a bundle that silently lacks the audio (review finding)."""
    try:
        servable = resolve_servable_clip(
            session, run_id, clip.id, settings, _get_media_gate(request)
        )
    except ClipServiceError as exc:
        raise HTTPException(status_code=exc.http_status, detail=exc.message) from exc
    try:
        if clip.filename in archive.namelist():
            raise HTTPException(
                status_code=500,
                detail=(
                    "Two clips in this download have the same file name. This is"
                    " a bug in Voxint; please report it."
                ),
            )
        with archive.open(zipfile.ZipInfo(clip.filename), mode="w") as dest:
            shutil.copyfileobj(servable.handle, dest)
    finally:
        servable.handle.close()


def _zip_response(spool: tempfile.SpooledTemporaryFile[bytes], filename: str) -> StreamingResponse:
    size = spool.tell()
    spool.seek(0)

    def _iter_spool() -> Iterator[bytes]:
        while True:
            block = spool.read(_ZIP_STREAM_CHUNK)
            if not block:
                return
            yield block

    return StreamingResponse(
        _iter_spool(),
        media_type="application/zip",
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
            "Content-Length": str(size),
        },
        background=BackgroundTask(spool.close),
    )


@router.get("/review/{run_id}/annotations/{annotation_id}/export.zip")
def export_annotation_zip(
    run_id: uuid.UUID,
    annotation_id: uuid.UUID,
    request: Request,
    operator: OperatorDep,
    session: SessionDep,
) -> StreamingResponse:
    """One highlight as a defensible package (issue #281): the Markdown
    pull-quote, the JSON provenance manifest, and the audio clip when one has
    been extracted, in a single ZIP. The .md member is byte-identical to the
    standalone export endpoint; the .json member is identical apart from its
    ``exported_at`` timestamp, which is stamped per request (contract-tested,
    same serializer as the standalone route). Onboarding-auth only,
    NO claim and no CSRF — a GET download, like every other export; clip
    GENERATION stays on its CSRF-gated POST and is never triggered from here.
    404/409 semantics match the single manifest export."""
    from voxint import __version__

    run = _run_or_404(session, run_id)
    try:
        row = live_annotation_or_404(session, run_id, annotation_id)
    except AnnotationError as exc:
        raise _annotation_http_error(exc) from exc
    lines = attributed_transcript(session, run_id, text=TranscriptText.CORRECTED)
    covered = load_covered_segments(session, run_id)
    resolved = resolve_annotation_spans(lines, covered, [stored_anchor_from_row(row)])[0]
    tags = [t.name for t in tags_for_annotations(session, [row.id]).get(row.id, [])]
    settings: Settings = request.app.state.settings
    clip = _clip_ref_for_annotation(session, run_id, annotation_id, settings)
    stages = _stage_provenance_from_run(session, run_id)
    media_item = run.media_item
    source_title = _run_source_title(run)
    manifest = _manifest_for_resolved(
        resolved,
        row,
        lines,
        source_title=source_title,
        tags=tags,
        clip=clip,
        media_id=media_item.id,
        run_id=run_id,
        media_sha256=media_item.sha256,
        app_version=__version__,
        stages=stages,
        exported_at=datetime.now(UTC),
    )
    markdown = _pull_quote_markdown(
        resolved, lines, source_title=source_title, tags=tags, note=row.note
    )
    spool = tempfile.SpooledTemporaryFile[bytes](max_size=_ZIP_SPOOL_MAX_BYTES)
    try:
        with zipfile.ZipFile(spool, mode="w") as archive:
            _zip_writestr(
                archive, _quote_md_member_name(run_id, annotation_id), markdown.encode("utf-8")
            )
            _zip_writestr(
                archive,
                _manifest_member_name(run_id, annotation_id),
                JSONResponse(content=manifest).body,
            )
            if clip is not None:
                _zip_add_clip(archive, session, run_id, clip, settings, request)
    except BaseException:
        # A failure between spool creation and handing it to the response
        # would otherwise strand the (possibly disk-backed) temp file until GC.
        spool.close()
        raise
    return _zip_response(spool, f"voxint-{run_id.hex[:8]}-quote-{annotation_id.hex[:8]}.zip")


@router.get("/review/{run_id}/annotations/export.zip")
def export_annotations_zip(
    run_id: uuid.UUID,
    request: Request,
    operator: OperatorDep,
    session: SessionDep,
    tag: Annotated[list[uuid.UUID] | None, Query()] = None,
) -> StreamingResponse:
    """All (filtered) highlights as one ZIP (issue #281): a per-highlight
    Markdown pull-quote, the run's provenance bundle (the same
    ``voxint-{run}-manifests.json`` the standalone bulk export serves), and
    every extracted clip. Repeated ``?tag=`` is the same OR-union filter as the
    panel. Fails ATOMICALLY with 409 ``X-Voxint-Conflict: stale`` if ANY
    matched highlight is stale. An empty match is a ZIP holding only the empty
    bundle manifest (200)."""
    from voxint import __version__

    run = _run_or_404(session, run_id)
    tag_ids = tag or []
    _require_filter_tags_exist(session, tag_ids)
    rows = annotations_for_run(session, run_id, tag_ids=tag_ids or None)
    settings: Settings = request.app.state.settings
    exported_at = datetime.now(UTC)
    bundle_member = f"voxint-{run_id.hex[:8]}-manifests.json"
    if not rows:
        empty = {
            "schema_version": 1,
            "kind": "quote_provenance_bundle",
            "quotes": [],
        }
        spool = tempfile.SpooledTemporaryFile[bytes](max_size=_ZIP_SPOOL_MAX_BYTES)
        try:
            with zipfile.ZipFile(spool, mode="w") as archive:
                _zip_writestr(archive, bundle_member, JSONResponse(content=empty).body)
        except BaseException:
            spool.close()
            raise
        return _zip_response(spool, f"voxint-{run_id.hex[:8]}-quotes.zip")

    lines = attributed_transcript(session, run_id, text=TranscriptText.CORRECTED)
    covered = load_covered_segments(session, run_id)
    resolved_map = {
        r.annotation_id: r
        for r in resolve_annotation_spans(
            lines, covered, [stored_anchor_from_row(row) for row in rows]
        )
    }
    tags_by_id = tags_for_annotations(session, [row.id for row in rows])
    stages = _stage_provenance_from_run(session, run_id)
    media_item = run.media_item
    source_title = _run_source_title(run)
    clips_by_ann = _clip_refs_for_run(session, run_id, settings)
    ordered = sorted(rows, key=lambda row: resolved_order_key(resolved_map[row.id]))

    # Build every member BEFORE opening the archive so a stale 409 raises
    # cleanly (atomic, like the bulk .md/.json exports) with nothing written.
    quote_entries: list[dict[str, Any]] = []
    md_members: list[tuple[str, bytes]] = []
    for row in ordered:
        resolved = resolved_map[row.id]
        row_tags = [t.name for t in tags_by_id.get(row.id, [])]
        entry = _manifest_for_resolved(
            resolved,
            row,
            lines,
            source_title=source_title,
            tags=row_tags,
            clip=clips_by_ann.get(str(row.id)),
            media_id=media_item.id,
            run_id=run_id,
            media_sha256=media_item.sha256,
            app_version=__version__,
            stages=stages,
            exported_at=exported_at,
        )
        quote_entries.append({"quote": entry["quote"], "clip": entry["clip"]})
        markdown = _pull_quote_markdown(
            resolved, lines, source_title=source_title, tags=row_tags, note=row.note
        )
        md_members.append((_quote_md_member_name(run_id, row.id), markdown.encode("utf-8")))

    bundle = build_quote_bundle(
        exported_at=exported_at,
        media_id=media_item.id,
        run_id=run_id,
        source_title=source_title,
        media_sha256=media_item.sha256,
        app_version=__version__,
        stages=stages,
        quotes=quote_entries,
    )
    spool = tempfile.SpooledTemporaryFile[bytes](max_size=_ZIP_SPOOL_MAX_BYTES)
    try:
        with zipfile.ZipFile(spool, mode="w") as archive:
            for name, data in md_members:
                _zip_writestr(archive, name, data)
            _zip_writestr(archive, bundle_member, JSONResponse(content=bundle).body)
            for row in ordered:
                matched = clips_by_ann.get(str(row.id))
                if matched is not None:
                    _zip_add_clip(archive, session, run_id, matched, settings, request)
    except BaseException:
        spool.close()
        raise
    return _zip_response(spool, f"voxint-{run_id.hex[:8]}-quotes.zip")


# ---------------------------------------------------------------------------
# Print/PDF evidence pack (issue #331 Phase 7)
# ---------------------------------------------------------------------------


@router.get("/review/{run_id}/annotations/evidence-pack")
def evidence_pack(
    run_id: uuid.UUID,
    request: Request,
    operator: OperatorDep,
    session: SessionDep,
    tag: Annotated[list[uuid.UUID] | None, Query()] = None,
) -> Response:
    """A print-optimized page of the run's highlights with their provenance:
    quote lines with live speaker attribution and timing, tags, notes, the
    source text hash, clip references, and the run's pipeline provenance. The
    browser's Print / Save as PDF is the PDF engine — deliberately no
    server-side PDF dependency.

    Repeated ``?tag=`` is the panel's OR-union filter. Unlike the exports,
    a STALE highlight renders WITH a visible warning instead of failing the
    whole document with a 409: a human-readable evidence pack should degrade
    honestly, not refuse to print. The stale card shows the captured quote
    verbatim, labeled as unverified against the current transcript."""
    from voxint import __version__

    run = _run_or_404(session, run_id)
    tag_ids = tag or []
    _require_filter_tags_exist(session, tag_ids)
    rows = annotations_for_run(session, run_id, tag_ids=tag_ids or None)
    settings: Settings = request.app.state.settings
    lines = attributed_transcript(session, run_id, text=TranscriptText.CORRECTED)
    covered = load_covered_segments(session, run_id)
    resolved_map = {
        r.annotation_id: r
        for r in resolve_annotation_spans(
            lines, covered, [stored_anchor_from_row(row) for row in rows]
        )
    }
    tags_by_id = tags_for_annotations(session, [row.id for row in rows])
    clips_by_ann = _clip_refs_for_run(session, run_id, settings)
    stages = _stage_provenance_from_run(session, run_id)
    media_item = run.media_item

    quotes: list[dict[str, Any]] = []
    for row in sorted(rows, key=lambda r: resolved_order_key(resolved_map[r.id])):
        resolved = resolved_map[row.id]
        clipped = [] if resolved.stale else clip_lines_for_export(resolved, lines)
        clip = clips_by_ann.get(str(row.id))
        quotes.append(
            {
                "id": str(row.id),
                # "stale" gets the changed-since-capture copy; a non-stale
                # highlight that still resolved to no lines falls back to the
                # captured quote WITHOUT that (wrong) explanation.
                "stale": resolved.stale,
                "renderable": bool(clipped),
                "quote_lines": [
                    {
                        "speaker": ln.speaker,
                        "text": ln.text,
                        "start_seconds": ln.start_seconds,
                        "end_seconds": ln.end_seconds,
                    }
                    for ln in clipped
                ],
                "captured_quote": row.quote_text,
                "timing_precision": resolved.timing_precision,
                "start_seconds": resolved.start_seconds,
                "end_seconds": resolved.end_seconds,
                "speakers": list(resolved.speakers),
                "tags": [{"name": t.name, "color": t.color} for t in tags_by_id.get(row.id, [])],
                "note": row.note,
                "operator": row.operator,
                "source_text_hash": row.source_text_hash,
                "updated_at": row.updated_at,
                "clip": (
                    {"filename": clip.filename, "sha256": clip.sha256} if clip is not None else None
                ),
            }
        )
    context = {
        "request": request,
        "run": run,
        "source_title": _run_source_title(run),
        "media_sha256": media_item.sha256,
        "app_version": __version__,
        "stages": stages,
        "generated_at": datetime.now(UTC),
        "quotes": quotes,
        "filtered": bool(tag_ids),
    }
    return templates.TemplateResponse(request, "adjudication/evidence_pack.html", context)


@router.post("/review/{run_id}/annotations/{annotation_id}/clips")
def extract_annotation_clip(
    run_id: uuid.UUID,
    annotation_id: uuid.UUID,
    request: Request,
    operator: OperatorDep,
    session: SessionDep,
    csrf_token: Annotated[str | None, Form()] = None,
) -> JSONResponse:
    """Extract (or adopt the cached) attributed audio clip for one highlight
    (issue #88). CSRF-gated, onboarding-auth, NO claim — extraction is idempotent
    and content-addressed, so a same-span replay adopts the one canonical clip.

    A foreign, forged, or soft-deleted id is 404 (fail closed). A stale highlight
    is 409 ``X-Voxint-Conflict: stale`` (refresh or re-anchor it first). A
    highlight with no precise word timing is 422 (nothing to cut). A clip that
    cannot be generated carries the service's honest status (409 the processed
    audio is gone, 422 the span is unclippable). Returns the clip id + its
    download URL (201)."""
    _require_csrf(request, CSRF_CLIP_EXTRACT, csrf_token)
    _run_or_404(session, run_id)
    try:
        row = live_annotation_or_404(session, run_id, annotation_id)
    except AnnotationError as exc:
        raise _annotation_http_error(exc) from exc
    lines = attributed_transcript(session, run_id, text=TranscriptText.CORRECTED)
    covered = load_covered_segments(session, run_id)
    resolved = resolve_annotation_spans(lines, covered, [stored_anchor_from_row(row)])[0]
    if resolved.stale:
        raise HTTPException(
            status_code=409,
            detail="This highlight is stale. Refresh or re-anchor it, then extract the clip.",
            headers=_ANNOTATION_STALE_HEADERS,
        )
    if (
        resolved.start_seconds is None
        or resolved.end_seconds is None
        or resolved.timing_precision != TIMING_WORD
    ):
        raise HTTPException(
            status_code=422,
            detail="This highlight has no word-level timing, so it can't be clipped.",
        )
    try:
        clip_id = generate_or_adopt_clip(
            session,
            run_id,
            annotation_id=row.id,
            annotation_source_text_hash=row.source_text_hash,
            start_seconds=resolved.start_seconds,
            end_seconds=resolved.end_seconds,
            settings=request.app.state.settings,
            gate=_get_media_gate(request),
        )
        session.commit()
    except ClipServiceError as exc:
        raise HTTPException(status_code=exc.http_status, detail=exc.message) from exc
    return JSONResponse(
        {
            "clipId": str(clip_id),
            "downloadUrl": f"/runs/{run_id}/clips/{clip_id}",
            "filename": clip_download_filename(run_id, clip_id),
        },
        status_code=201,
    )


@router.post("/review/{run_id}/annotations/export/live.md")
def export_live_pull_quote(
    run_id: uuid.UUID,
    operator: OperatorDep,
    session: SessionDep,
    start_segment_id: Annotated[uuid.UUID, Form()],
    start_offset: Annotated[int, Form()],
    end_segment_id: Annotated[uuid.UUID, Form()],
    end_offset: Annotated[int, Form()],
    client_quote: Annotated[str, Form()],
    start_child_word_start: Annotated[int | None, Form()] = None,
    start_child_word_end: Annotated[int | None, Form()] = None,
    end_child_word_start: Annotated[int | None, Form()] = None,
    end_child_word_end: Annotated[int | None, Form()] = None,
    note: Annotated[str | None, Form()] = None,
    tags: Annotated[list[uuid.UUID] | None, Form()] = None,
) -> Response:
    """A live pull-quote for an UNSAVED selection (issue #86, docs/annotations.md):
    classify + validate exactly as create, but persist NOTHING and return the
    Markdown. Onboarding-auth only — no claim, no nonce, no CSRF, because nothing is
    written. Same caps/validation as create (422 on a bad anchor or cap; 409 stale on
    a drifted client quote). The optional ``note``/``tags`` are echoed into the quote
    trailer, never stored; unknown tag ids are 404."""
    run = _run_or_404(session, run_id)
    payload = _capture_payload_from_form(
        start_segment_id,
        start_offset,
        start_child_word_start,
        start_child_word_end,
        end_segment_id,
        end_offset,
        end_child_word_start,
        end_child_word_end,
        client_quote,
    )
    try:
        tag_names = resolve_tag_names(session, list(tags) if tags else [])
        normalized_note = normalize_note(note)
        derived, covered = derive_live_anchor(session, run_id, payload)
    except AnnotationError as exc:
        raise _annotation_http_error(exc) from exc
    lines = attributed_transcript(session, run_id, text=TranscriptText.CORRECTED)
    anchor = stored_anchor_from_derived(derived, uuid.uuid4())
    resolved = resolve_annotation_spans(lines, covered, [anchor])[0]
    markdown = _pull_quote_markdown(
        resolved,
        lines,
        source_title=_run_source_title(run),
        tags=tag_names,
        note=normalized_note,
    )
    return Response(content=markdown, media_type=ANNOTATION_MEDIA_TYPES["md"])


@router.post("/review/{run_id}/annotations", openapi_extra=NOT_SPEAKER_WRITE)
def create_annotation(
    run_id: uuid.UUID,
    session: SessionDep,
    operator: OperatorDep,
    token: Annotated[uuid.UUID, Form()],
    nonce: Annotated[str, Form(min_length=8, max_length=64)],
    start_segment_id: Annotated[uuid.UUID, Form()],
    start_offset: Annotated[int, Form()],
    end_segment_id: Annotated[uuid.UUID, Form()],
    end_offset: Annotated[int, Form()],
    client_quote: Annotated[str, Form()],
    color_index: Annotated[int, Form()],
    start_child_word_start: Annotated[int | None, Form()] = None,
    start_child_word_end: Annotated[int | None, Form()] = None,
    end_child_word_start: Annotated[int | None, Form()] = None,
    end_child_word_end: Annotated[int | None, Form()] = None,
    note: Annotated[str | None, Form()] = None,
    tags: Annotated[list[uuid.UUID] | None, Form()] = None,
) -> JSONResponse:
    """Create an annotation (the sole create path). Claim-gated and idempotent by
    the client ``nonce``: a same-payload replay returns the original row, a
    different payload is a 409 idempotency conflict. The server classifies the
    anchor kind and derives the quote/hash/seconds; the client never picks the
    kind. Returns the created annotation's island shape (201)."""
    run = _verify_annotation_claim(session, run_id, token)
    _reject_if_archived(run)
    payload = _capture_payload_from_form(
        start_segment_id,
        start_offset,
        start_child_word_start,
        start_child_word_end,
        end_segment_id,
        end_offset,
        end_child_word_start,
        end_child_word_end,
        client_quote,
    )
    try:
        row = capture_annotation(
            session,
            run_id=run_id,
            payload=payload,
            operator=operator,
            nonce=nonce,
            color_index=color_index,
            note=note,
            tag_ids=list(tags) if tags else None,
        )
    except AnnotationError as exc:
        raise _annotation_http_error(exc) from exc
    return JSONResponse(_annotation_shapes(session, run_id, [row])[0], status_code=201)


@router.patch("/review/{run_id}/annotations/{annotation_id}", openapi_extra=NOT_SPEAKER_WRITE)
def patch_annotation(
    run_id: uuid.UUID,
    annotation_id: uuid.UUID,
    session: SessionDep,
    operator: OperatorDep,
    token: Annotated[uuid.UUID, Form()],
    op: Annotated[str, Form()],
    color_index: Annotated[int | None, Form()] = None,
    note: Annotated[str | None, Form()] = None,
    tags: Annotated[list[uuid.UUID] | None, Form()] = None,
    start_segment_id: Annotated[uuid.UUID | None, Form()] = None,
    start_offset: Annotated[int | None, Form()] = None,
    end_segment_id: Annotated[uuid.UUID | None, Form()] = None,
    end_offset: Annotated[int | None, Form()] = None,
    start_child_word_start: Annotated[int | None, Form()] = None,
    start_child_word_end: Annotated[int | None, Form()] = None,
    end_child_word_start: Annotated[int | None, Form()] = None,
    end_child_word_end: Annotated[int | None, Form()] = None,
    client_quote: Annotated[str | None, Form()] = None,
) -> JSONResponse:
    """Mutate an existing annotation. ``op`` is one of three mutually-exclusive
    operations (docs/annotations.md): ``edit`` replaces metadata (colour/note/
    tags), ``refresh`` re-derives the quote/hash/seconds when the anchor still
    deterministically identifies its span, and ``reanchor`` atomically replaces
    the anchor from a fresh capture payload. Claim-gated; a deleted or foreign id
    is 404. Returns the updated annotation's island shape."""
    run = _verify_annotation_claim(session, run_id, token)
    _reject_if_archived(run)
    try:
        if op == "edit":
            if color_index is None:
                raise HTTPException(status_code=422, detail="edit requires color_index")
            row = update_annotation(
                session,
                run_id=run_id,
                annotation_id=annotation_id,
                color_index=color_index,
                note=note,
                tag_ids=list(tags) if tags else None,
            )
        elif op == "refresh":
            row = refresh_annotation(session, run_id=run_id, annotation_id=annotation_id)
        elif op == "reanchor":
            if (
                start_segment_id is None
                or start_offset is None
                or end_segment_id is None
                or end_offset is None
                or client_quote is None
            ):
                raise HTTPException(
                    status_code=422,
                    detail="reanchor requires a full capture payload",
                )
            payload = _capture_payload_from_form(
                start_segment_id,
                start_offset,
                start_child_word_start,
                start_child_word_end,
                end_segment_id,
                end_offset,
                end_child_word_start,
                end_child_word_end,
                client_quote,
            )
            row = reanchor_annotation(
                session,
                run_id=run_id,
                annotation_id=annotation_id,
                payload=payload,
            )
        else:
            raise HTTPException(
                status_code=422,
                detail=f"unknown op {op!r}; expected edit, refresh, or reanchor",
            )
    except AnnotationError as exc:
        raise _annotation_http_error(exc) from exc
    return JSONResponse(_annotation_shapes(session, run_id, [row])[0])


@router.delete("/review/{run_id}/annotations/{annotation_id}", openapi_extra=NOT_SPEAKER_WRITE)
def delete_annotation(
    run_id: uuid.UUID,
    annotation_id: uuid.UUID,
    session: SessionDep,
    operator: OperatorDep,
    token: Annotated[uuid.UUID, Form()],
) -> Response:
    """Soft-delete an annotation (idempotent): a repeat DELETE of an already-
    deleted row is a no-op 204, never a 404 — the row still exists and a create
    replay still finds it. An unknown/foreign id is 404. Claim-gated."""
    run = _verify_annotation_claim(session, run_id, token)
    _reject_if_archived(run)
    try:
        soft_delete_annotation(session, run_id=run_id, annotation_id=annotation_id)
    except AnnotationError as exc:
        raise _annotation_http_error(exc) from exc
    return Response(status_code=204)


@router.get("/annotations/tags")
def list_annotation_tags(operator: OperatorDep, session: SessionDep) -> JSONResponse:
    """The global tag universe (all tags, archived included), in display order.
    Onboarding-auth only; tags are not run-scoped."""
    return JSONResponse({"tags": [_tag_shape(t) for t in list_tags(session)]})


@router.post("/annotations/tags")
def create_annotation_tag(
    request: Request,
    operator: OperatorDep,
    session: SessionDep,
    name: Annotated[str, Form()],
    color: Annotated[int, Form()],
    csrf_token: Annotated[str | None, Form()] = None,
) -> JSONResponse:
    """Create a global tag (name + palette colour). CSRF-gated like run notes —
    tag writes have no run or claim context. A normalized-name duplicate is a 409;
    a blank/over-cap name or bad colour is a 422. Returns the created tag (201)."""
    _require_csrf(request, CSRF_ANNOTATION_TAGS, csrf_token)
    try:
        tag = create_tag(session, name=name, color=color)
    except AnnotationError as exc:
        raise _annotation_http_error(exc) from exc
    return JSONResponse(_tag_shape(tag), status_code=201)


@router.patch("/annotations/tags/{tag_id}")
def update_annotation_tag(
    tag_id: uuid.UUID,
    request: Request,
    operator: OperatorDep,
    session: SessionDep,
    name: Annotated[str | None, Form()] = None,
    color: Annotated[int | None, Form()] = None,
    archived: Annotated[bool | None, Form()] = None,
    csrf_token: Annotated[str | None, Form()] = None,
) -> JSONResponse:
    """Rename / recolour / archive / restore a tag. Each field is independently
    optional (absent leaves it untouched; ``archived`` is a tri-state). CSRF-gated.
    A rename colliding with a different tag is a 409; an unknown id is 404."""
    _require_csrf(request, CSRF_ANNOTATION_TAGS, csrf_token)
    try:
        tag = update_tag(session, tag_id=tag_id, name=name, color=color, archived=archived)
    except AnnotationError as exc:
        raise _annotation_http_error(exc) from exc
    return JSONResponse(_tag_shape(tag))


@router.post("/review/{run_id}/undo/enroll", openapi_extra=NOT_SPEAKER_WRITE)
def undo_enroll(
    run_id: uuid.UUID,
    request: Request,
    identity: CurrentUserDep,
    operator: OperatorDep,
    session: SessionDep,
    token: Annotated[uuid.UUID, Form()],
    csrf_token: Annotated[str, Form()],
    decision_id: Annotated[uuid.UUID, Form()],
    nonce: Annotated[str, Form(min_length=8, max_length=64)],
) -> Response:
    try:
        run = verify_claim(session, run_id, token, for_update=True)
    except ClaimMismatchError as exc:
        raise HTTPException(
            status_code=409, detail=str(exc), headers=_CLAIM_CONFLICT_HEADERS
        ) from exc
    _require_csrf(request, CSRF_CLAIM, csrf_token)
    try:
        undo_enrollment(
            session,
            run_id=run_id,
            decision_id=decision_id,
            operator=operator,
            idempotency_key=nonce,
            user_id=identity.user_id,
            grace_seconds=request.app.state.settings.UNDO_GRACE_SECONDS,
        )
    except (UndoDriftError, UndoExpiredError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ConflictingReplayError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except UndoError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    session.commit()
    return _labels_response(request, session, run, include_speakers=True)


@router.post("/review/{run_id}/undo/merge", openapi_extra=NOT_SPEAKER_WRITE)
def undo_merge_action(
    run_id: uuid.UUID,
    request: Request,
    identity: CurrentUserDep,
    operator: OperatorDep,
    session: SessionDep,
    token: Annotated[uuid.UUID, Form()],
    csrf_token: Annotated[str, Form()],
    merge_nonce: Annotated[str, Form(min_length=8, max_length=64)],
    nonce: Annotated[str, Form(min_length=8, max_length=64)],
) -> Response:
    try:
        run = verify_claim(session, run_id, token, for_update=True)
    except ClaimMismatchError as exc:
        raise HTTPException(
            status_code=409, detail=str(exc), headers=_CLAIM_CONFLICT_HEADERS
        ) from exc
    _require_csrf(request, CSRF_CLAIM, csrf_token)
    settings: Settings = request.app.state.settings
    try:
        # One undo for the whole merge, including a placeholder rename it made
        # (#856); any refusal rolls all of it back.
        result = undo_inline_merge(
            session,
            run_id=run_id,
            merge_nonce=merge_nonce,
            operator=operator,
            idempotency_key=nonce,
            grace_seconds=settings.UNDO_GRACE_SECONDS,
            user_id=identity.user_id,
        )
    except (UndoDriftError, UndoExpiredError) as exc:
        session.rollback()
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ConflictingReplayError as exc:
        session.rollback()
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except (UndoError, NamingError) as exc:
        session.rollback()
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    session.commit()
    if result.name_undo is None:
        return _labels_response(request, session, run, include_speakers=True)
    return _labels_response(
        request,
        session,
        run,
        include_speakers=True,
        undone={
            "assetsRestored": result.name_undo.assets_restored,
            "assetsRegenerated": result.name_undo.assets_regenerated,
            "note": asset_report_text(result.name_undo),
        },
    )


@router.post("/review/{run_id}/undo/decide", openapi_extra=NOT_SPEAKER_WRITE)
def undo_decide(
    run_id: uuid.UUID,
    request: Request,
    identity: CurrentUserDep,
    operator: OperatorDep,
    session: SessionDep,
    token: Annotated[uuid.UUID, Form()],
    csrf_token: Annotated[str, Form()],
    decision_id: Annotated[uuid.UUID, Form()],
    nonce: Annotated[str, Form(min_length=8, max_length=64)],
) -> Response:
    try:
        run = verify_claim(session, run_id, token, for_update=True)
    except ClaimMismatchError as exc:
        raise HTTPException(
            status_code=409, detail=str(exc), headers=_CLAIM_CONFLICT_HEADERS
        ) from exc
    _require_csrf(request, CSRF_CLAIM, csrf_token)
    settings: Settings = request.app.state.settings
    try:
        undo_decision(
            session,
            run_id=run_id,
            decision_id=decision_id,
            operator=operator,
            idempotency_key=nonce,
            grace_seconds=settings.UNDO_GRACE_SECONDS,
            user_id=identity.user_id,
        )
    except (UndoDriftError, UndoExpiredError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ConflictingReplayError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except UndoError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    session.commit()
    return _labels_response(request, session, run)


@router.post("/review/{run_id}/labels/{label}/clear", openapi_extra=SPEAKER_WRITE)
def clear_label(
    run_id: uuid.UUID,
    label: str,
    request: Request,
    identity: CurrentUserDep,
    operator: OperatorDep,
    session: SessionDep,
    token: Annotated[uuid.UUID, Form()],
    csrf_token: Annotated[str, Form()],
    decision_id: Annotated[uuid.UUID, Form()],
    nonce: Annotated[str, Form(pattern=CLEAR_NONCE_PATTERN)],
    rematch_seen: Annotated[int | None, Form()] = None,
) -> Response:
    """Return a voice to "no ruling" (issue #901 item 7).

    Revokes every live label ruling of the voice when each is safe to take
    back (see :mod:`voxint.adjudication.clear_ruling`), else refuses with why.
    Claim- and CSRF-gated like every undo; the claim's row lock serializes it
    with other rulings on the run. ``decision_id`` is the voice's effective
    ruling as the console showed it: anything newer is a 409. A clear cannot
    be undone, so the response carries no undo."""
    try:
        run = verify_claim(session, run_id, token, for_update=True)
    except ClaimMismatchError as exc:
        raise HTTPException(
            status_code=409, detail=str(exc), headers=_CLAIM_CONFLICT_HEADERS
        ) from exc
    _require_csrf(request, CSRF_CLAIM, csrf_token)
    if (refused := _check_rematch_seen(request, session, run, rematch_seen)) is not None:
        return refused
    if label not in {s.label for s in label_states(session, run_id)}:
        raise HTTPException(status_code=404, detail=f"no label {label!r} in run")
    try:
        clear_label_ruling(
            session,
            run_id,
            label,
            expected_decision_id=decision_id,
            operator=operator,
            nonce=nonce,
            user_id=identity.user_id,
        )
    except (ClearStaleError, ConflictingReplayError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ClearRulingError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    session.commit()
    return _labels_response(request, session, run)


@router.post("/review/{run_id}/undo/relabel", openapi_extra=NOT_SPEAKER_WRITE)
def undo_relabel(
    run_id: uuid.UUID,
    request: Request,
    identity: CurrentUserDep,
    operator: OperatorDep,
    session: SessionDep,
    token: Annotated[uuid.UUID, Form()],
    csrf_token: Annotated[str, Form()],
    decision_id: Annotated[uuid.UUID, Form()],
    nonce: Annotated[str, Form(min_length=8, max_length=64)],
) -> Response:
    """Undo a segment- or word-range-scope relabel (issue #573). Returns the
    label-states shape every undo returns, so the island adopts it the same way."""
    try:
        run = verify_claim(session, run_id, token, for_update=True)
    except ClaimMismatchError as exc:
        raise HTTPException(
            status_code=409, detail=str(exc), headers=_CLAIM_CONFLICT_HEADERS
        ) from exc
    _require_csrf(request, CSRF_CLAIM, csrf_token)
    settings: Settings = request.app.state.settings
    try:
        undo_segment_decision(
            session,
            run_id=run_id,
            decision_id=decision_id,
            operator=operator,
            idempotency_key=nonce,
            grace_seconds=settings.UNDO_GRACE_SECONDS,
            user_id=identity.user_id,
        )
    except UndoArchivedSpeakerError as exc:
        raise HTTPException(
            status_code=409, detail=str(exc), headers=_UNDO_ARCHIVED_SPEAKER_HEADERS
        ) from exc
    except (UndoDriftError, UndoExpiredError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ConflictingReplayError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except UndoError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    session.commit()
    return _labels_response(request, session, run)


@router.get("/review/{run_id}/labels")
def run_labels(
    run_id: uuid.UUID,
    request: Request,
    operator: OperatorDep,
    session: SessionDep,
) -> Response:
    """The whole-run state every undo returns (labels, segments, progress,
    speakers), read without a claim. The editor refetches it after an undo is
    refused with a 409, so it shows what the server now holds (issue #718).
    Read in one snapshot: without the run lock, a piece write committing
    mid-build must not pair old text with a newer pieces token."""
    begin_read_snapshot(session)
    return _labels_response(
        request, session, _run_or_404(session, run_id), include_speakers=True
    )


# --- Legacy review page redirects (issue #158) ---
#
# The review queue, workbench, and transcript pages are retired. Bookmarks
# and muscle memory redirect to the media editor. Run-keyed routes do a
# DB lookup to resolve the media_item_id.


def _preserve_query(request: Request, base: str) -> str:
    """Append preserved query params (?t=, ?token=, ?tutorial=) to a redirect."""
    params = {
        k: v
        for k, v in request.query_params.items()
        if k in ("t", "token", "tutorial")
    }
    if not params:
        return base
    from urllib.parse import urlencode

    sep = "&" if "?" in base else "?"
    return f"{base}{sep}{urlencode(params)}"


@router.get("/review", name="review_queue_redirect")
def review_queue_redirect(
    request: Request, operator: OperatorDep
) -> RedirectResponse:
    """Retired review queue → the media library's "Needs review" filter."""
    return RedirectResponse(
        _preserve_query(request, "/media?status=needs_review"), status_code=303
    )


@router.get("/review/{run_id}", name="workbench_redirect")
def workbench_redirect(
    run_id: uuid.UUID,
    request: Request,
    operator: OperatorDep,
    session: SessionDep,
) -> RedirectResponse:
    """Retired workbench → media editor."""
    run = _run_or_404(session, run_id)
    target = f"/media/{run.media_item_id}/editor?run={run_id}"
    return RedirectResponse(_preserve_query(request, target), status_code=302)


redirect_transcript_router = APIRouter(dependencies=[Depends(require_onboarded)])


@redirect_transcript_router.get(
    "/review/{run_id}/transcript", name="review_transcript_redirect"
)
def review_transcript_redirect(
    run_id: uuid.UUID,
    request: Request,
    operator: OperatorDep,
    session: SessionDep,
) -> RedirectResponse:
    """Retired transcript stepper → media editor."""
    run = _run_or_404(session, run_id)
    target = f"/media/{run.media_item_id}/editor?run={run_id}"
    return RedirectResponse(_preserve_query(request, target), status_code=302)
