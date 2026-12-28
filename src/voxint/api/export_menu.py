"""What the download menu says about a run before anything is downloaded (#833).

Two facts, computed from attribution walks the page already ran:

* **Has enhanced text.** The "Enhanced" downloads are offered only when some
  segment's ``enhanced_text`` differs from its ``raw_text``. Enhanced text
  comes from the language model or from the corrections list; current runs
  store it only when the composed text differs from the raw words, and runs
  from before #82 may store a copy equal to raw, which the query compares
  away. Without such a segment the enhanced copy is the raw words under
  another name. A partial #769 pass that changed some segments still has an
  enhanced variant; a pass that processed segments but changed none does not.
* **Unnamed voices.** The speakers a transcript download would still print
  without a name, decided per identity, never by matching name strings: a
  label with no speaker (unresolved, or a ruling that names nobody) or a
  speaker that is still an auto-enrolled placeholder
  (:func:`~voxint.adjudication.naming.placeholder_speaker_ids`). Identities
  come from both layouts a download uses: each emission's segment-level
  attribution (timed text, subtitles, JSON) and the word-level speaker turns
  (the reading copies, where a voice that only talks inside another voice's
  line gets its own turn). ``... (can't tell)`` and ``... (not a person)`` rulings are
  deliberate, and a segment with no diarization label prints ``(no speaker)``
  for no voice at all, so neither is counted. Voices are counted by identity,
  so two voices that both print "Voice 2" count as two.
* **Marked words** (#872). How many words the operator marked Omit, and how
  many of those the reviewed text can no longer place. The editor's menu
  applies them (``marks=apply``) and says how many words its downloads leave
  out.
"""

from __future__ import annotations

import uuid
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from sqlalchemy import exists, select
from sqlalchemy.orm import Session

from voxint.adjudication.attribution import Emission
from voxint.adjudication.naming import placeholder_speaker_ids
from voxint.adjudication.resolver import Resolution
from voxint.adjudication.transcript import TranscriptText
from voxint.adjudication.turns import (
    IdentityKey,
    SpeakerTurn,
    emission_anchors,
    emission_identity,
)
from voxint.db.models import (
    PipelineRun,
    RunStatus,
    Speaker,
    Stage,
    StageRun,
    StageStatus,
    TranscriptSegment,
)
from voxint.export.service import omit_marks

# Label rulings that say on purpose who (or what) a voice is not.
_DELIBERATE = frozenset({Resolution.HUMAN_EXCLUDE.value, Resolution.HUMAN_UNKNOWN.value})
_STOPPED = frozenset({
    RunStatus.COMPLETED.value, RunStatus.FAILED.value, RunStatus.CANCELLED.value,
})


@dataclass(frozen=True)
class ExportMenuFacts:
    """The download menu's run-specific copy decisions."""

    has_enhanced: bool
    # Distinct printed names of the unnamed voices, and how many voices that is
    # (two voices can print the same "Voice N").
    unnamed_voices: tuple[str, ...]
    unnamed_count: int
    # "No enhanced text" is final rather than "not yet": the run has stopped
    # (completed, failed or cancelled), or its enhance step already ran.
    finished: bool
    # Effective Omit marks the reviewed text places, and those it cannot (#872).
    marked_omits: int = 0
    stale_omits: int = 0


def run_has_enhanced_text(session: Session, run_id: uuid.UUID) -> bool:
    """True when some segment's enhanced text differs from its raw words.

    Compared in the query, not just ``IS NOT NULL``: runs from before #82 stored
    the model's reply even when it repeated the raw text.
    """
    return bool(session.scalar(select(exists().where(
        TranscriptSegment.pipeline_run_id == run_id,
        TranscriptSegment.enhanced_text.is_not(None),
        TranscriptSegment.enhanced_text.is_distinct_from(TranscriptSegment.raw_text),
    ))))


def enhancement_is_final(session: Session, run: PipelineRun) -> bool:
    """Whether a missing enhanced variant will stay missing for this run."""
    if run.status in _STOPPED:
        return True
    return bool(session.scalar(select(exists().where(
        StageRun.pipeline_run_id == run.id,
        StageRun.processing_cycle == run.processing_cycle,
        StageRun.stage == Stage.ENHANCE_MATCH.value,
        StageRun.status == StageStatus.COMPLETED.value,
    ))))


def export_identities(
    emissions: Iterable[Emission], turns: Iterable[SpeakerTurn],
) -> list[tuple[IdentityKey, str]]:
    """Every (identity, printed name) a corrected download can contain, in order."""
    return [emission_identity(e) for e in emissions] + [
        (turn.identity_key, turn.speaker) for turn in turns
    ]


def unnamed_voices(
    session: Session, identities: Iterable[tuple[IdentityKey, str]],
) -> list[tuple[IdentityKey, str]]:
    """Each still-unnamed voice once, with its printed name, in order of first appearance.

    A segment with no diarization label (it overlapped no turn) prints
    ``(no speaker)``; it is not a voice anyone can name, so it is skipped.
    """
    distinct = list(dict.fromkeys(identities))
    speaker_ids = {uuid.UUID(key[1]) for key, _ in distinct if key[0] == "speaker"}
    speakers = (
        session.scalars(select(Speaker).where(Speaker.id.in_(speaker_ids))).all()
        if speaker_ids else []
    )
    placeholders = {str(sp_id) for sp_id in placeholder_speaker_ids(session, speakers)}
    voices: dict[IdentityKey, str] = {}
    for key, name in distinct:
        if key[0] == "speaker":
            nameless = key[1] in placeholders
        else:
            nameless = key[0] == "label" and key[1] != "" and key[-1] not in _DELIBERATE
        if nameless:
            voices.setdefault(key, name)
    return list(voices.items())


def unnamed_voice_names(
    session: Session, identities: Iterable[tuple[IdentityKey, str]],
) -> tuple[str, ...]:
    """The distinct printed names of the unnamed voices."""
    return tuple(dict.fromkeys(name for _key, name in unnamed_voices(session, identities)))


def export_menu_facts(
    session: Session,
    run: PipelineRun,
    emissions: Sequence[Emission],
    corrected_turns: Sequence[SpeakerTurn],
    *,
    count_marks: bool = False,
) -> ExportMenuFacts:
    """The facts for one run, from the caller's own walk.

    ``corrected_turns`` are the unfiltered turns over the corrected text, the
    attribution every corrected download prints. ``count_marks`` (the editor,
    whose menu applies the marks) loads the Omit marks; other callers get 0.
    """
    voices = unnamed_voices(session, export_identities(emissions, corrected_turns))
    omits = omit_marks(session, run.id) if count_marks else {}
    marked = {key[0] for key in omits}
    placed = {
        (anchor.segment_id, anchor.token_start, anchor.token_end)
        for emission in emissions
        if emission.seg.id in marked
        for anchor in emission_anchors(emission, text=TranscriptText.CORRECTED).anchors
    }
    marked_omits = sum(key in placed for key in omits)
    return ExportMenuFacts(
        has_enhanced=run_has_enhanced_text(session, run.id),
        unnamed_voices=tuple(dict.fromkeys(name for _key, name in voices)),
        unnamed_count=len(voices),
        finished=enhancement_is_final(session, run),
        marked_omits=marked_omits,
        stale_omits=len(omits) - marked_omits,
    )
