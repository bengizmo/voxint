"""The editor's heard-name chip payload (#833): reads lines, applies the rule.

Computed on every render of the voice cards, never stored, from the
attributed transcript the response already built for the island. Which text
counts as evidence, which voices may show a chip, and why a chip is shown
without its button live here; the detection rule itself is the pure
:mod:`voxint.adjudication.heard_names`.
"""

import uuid
from collections.abc import Sequence
from typing import Any, Literal

from sqlalchemy import select
from sqlalchemy.orm import Session

from voxint.adjudication.heard_names import HeardLine, fold_name, heard_names, language_allows
from voxint.adjudication.resolver import LabelState, Resolution
from voxint.adjudication.transcript import TranscriptLine
from voxint.adjudication.voice_names import (
    VoiceNames,
    placeholder_name,
    unnamed_placeholder_ids,
)
from voxint.app_settings import get_app_settings, resolve_effective_enrichment_names_enabled
from voxint.config import Settings
from voxint.db.models import PipelineRun, Speaker, TranscriptSegment
from voxint.tutorial.seed import language_set_for_sample

# Why a suggestion shows its line but no button:
# - name_taken: an active person already has the name; the picker names them.
# - name_unavailable: a merged or archived person owns the name.
# - voice_match: the voice sounds like someone else, whom Confirm would name.
# - voice_agrees: the voice sounds like the person with this name; Confirm names them.
Blocked = Literal["name_taken", "name_unavailable", "voice_match", "voice_agrees"]


def heard_lines(
    session: Session,
    run_id: uuid.UUID,
    lines: Sequence[TranscriptLine],
    states: Sequence[LabelState],
    names: VoiceNames,
) -> list[HeardLine]:
    """Every line still attributed to its own voice, with its evidence text.

    ``lines`` is the CORRECTED attributed transcript the response already has.
    A line a per-line ruling gave to someone else shows another speaker than
    its voice's and is left out. Evidence is the operator's correction when
    one exists, else the raw ASR text (a split piece's text comes from the raw
    words), never the LLM-enhanced text. ``shown_text`` is the line as shown.
    ``names`` is the run's shown-name rule, built once by the caller.
    """
    by_label = {state.label: state for state in states}
    raw = {
        row.id: (row.raw_text, bool(row.suspect))
        for row in session.execute(
            select(TranscriptSegment.id, TranscriptSegment.raw_text, TranscriptSegment.suspect)
            .where(TranscriptSegment.pipeline_run_id == run_id)
        )
    }
    heard: list[HeardLine] = []
    for line in lines:
        label = line.diarization_label
        if label is None or line.segment_id is None or line.segment_id not in raw:
            continue
        if line.speaker != names.label(by_label.get(label), label):
            continue
        raw_text, suspect = raw[line.segment_id]
        split_piece = line.word_start is not None
        heard.append(
            HeardLine(
                label=label,
                segment_id=line.segment_id,
                word_start=line.word_start,
                start_seconds=line.start_seconds,
                text=line.text if split_piece or line.corrected else raw_text,
                shown_text=line.text,
                suspect=suspect,
            )
        )
    return heard


def _owners(session: Session) -> dict[str, bool]:
    """Every roster name, folded, mapped to whether an ACTIVE person has it."""
    owners: dict[str, bool] = {}
    for name, merged_into, deleted_at in session.execute(
        select(Speaker.display_name, Speaker.merged_into_id, Speaker.deleted_at)
    ):
        key = fold_name(name)
        owners[key] = owners.get(key, False) or (merged_into is None and deleted_at is None)
    return owners


def heard_name_payloads(
    session: Session,
    run: PipelineRun,
    states: Sequence[LabelState],
    settings: Settings,
    lines: Sequence[TranscriptLine],
    names: VoiceNames,
) -> dict[str, dict[str, Any]]:
    """The chip for each voice that may show one, keyed by diarization label.

    Only voices no person has ruled on qualify: unresolved voices, and voices
    that resolve to an unnamed auto-saved "Voice N" (``placeholder`` in the
    payload). Naming a placeholder renames it in place through the shared
    naming path, which asks the operator to confirm first.
    """
    # The tutorial sample's language is set, not detected (#880): it has no
    # detection score, so the rule takes it as known English.
    known = language_set_for_sample(session, run)
    if not language_allows(run.detected_language, run.detected_language_probability, known=known):
        return {}
    machine = [
        s
        for s in states
        if s.resolution in (Resolution.AUTO_ENROLL, Resolution.GROUNDED_COSINE)
        and s.speaker_id is not None
        and s.speaker_name is not None
        and placeholder_name(s.speaker_name)
    ]
    placeholders = unnamed_placeholder_ids(session, [s.speaker_id for s in machine if s.speaker_id])
    unresolved = {
        s.label: s
        for s in states
        if s.resolution is Resolution.UNRESOLVED or (s in machine and s.speaker_id in placeholders)
    }
    if not unresolved:
        return {}
    if not resolve_effective_enrichment_names_enabled(get_app_settings(session), settings):
        return {}
    found = heard_names(
        heard_lines(session, run.id, lines, states, names),
        language=run.detected_language,
        language_probability=run.detected_language_probability,
        language_known=known,
    )
    found = {label: heard for label, heard in found.items() if label in unresolved}
    if not found:
        return {}
    owners = _owners(session)
    payloads: dict[str, dict[str, Any]] = {}
    for label, heard in found.items():
        state = unresolved[label]
        blocked: Blocked | None = None
        candidate = state.candidate_speaker_name
        confirmable = state.candidate_speaker_id is not None and state.candidate_prompt_allowed
        if confirmable and candidate is not None:
            agrees = fold_name(candidate) == fold_name(heard.name)
            blocked = "voice_agrees" if agrees else "voice_match"
        elif fold_name(heard.name) in owners:
            blocked = "name_taken" if owners[fold_name(heard.name)] else "name_unavailable"
        payloads[label] = {
            "name": heard.name,
            # Three pieces, not offsets: Python and JS index strings differently.
            "quote": {
                "before": heard.quote_before,
                "name": heard.quote_name,
                "after": heard.quote_after,
            },
            "start": heard.start_seconds,
            "segmentId": str(heard.segment_id),
            "wordStart": heard.word_start,
            "lineText": heard.shown_text,
            "blocked": blocked,
            "placeholder": state.resolution is not Resolution.UNRESOLVED,
        }
    return payloads
