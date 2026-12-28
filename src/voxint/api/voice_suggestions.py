"""Where a voice card's suggested match was saved, when it has no name yet (#872).

A suggestion names its candidate speaker. When that candidate is an unnamed
auto-saved placeholder ("Voice 3") from another recording, the bare name reads
as this recording's own Voice 3. The card names the recording instead: "Possibly
an unnamed voice from interview.wav". This module finds that recording, in two
queries for the whole run: which candidates are unnamed placeholders, and which
run created each one.
"""

import uuid
from collections.abc import Iterable

from sqlalchemy import select
from sqlalchemy.orm import Session, joinedload

from voxint.adjudication.resolver import LabelState
from voxint.adjudication.review_scope import media_shown
from voxint.adjudication.voice_names import (
    auto_created_decisions,
    placeholder_name,
    unnamed_placeholder_ids,
)
from voxint.db.models import AdjudicationDecision, MediaItem, PipelineRun
from voxint.export.service import recording_name


def unnamed_suggestion_sources(
    session: Session, run: PipelineRun, states: Iterable[LabelState],
) -> dict[uuid.UUID, str]:
    """Each suggested unnamed placeholder from another recording, with that recording's name.

    A named person, a placeholder a person renamed, and a voice saved from this
    same recording (any run of it) are left out: their name already reads right.
    """
    candidates = {
        state.candidate_speaker_id
        for state in states
        if state.candidate_speaker_id is not None
        and state.candidate_speaker_name is not None
        and placeholder_name(state.candidate_speaker_name)
    }
    unnamed = unnamed_placeholder_ids(session, candidates) if candidates else frozenset()
    if not unnamed:
        return {}
    created = session.execute(
        auto_created_decisions()
        .add_columns(AdjudicationDecision.pipeline_run_id)
        .where(
            AdjudicationDecision.speaker_id.in_(list(unnamed)),
            # Never name a recording in the trash or permanently deleted
            # (#901): the next creating run that is shown names it instead.
            select(1)
            .select_from(PipelineRun)
            .join(MediaItem, MediaItem.id == PipelineRun.media_item_id)
            .where(
                PipelineRun.id == AdjudicationDecision.pipeline_run_id,
                media_shown(MediaItem),
            )
            .exists(),
        )
        .order_by(AdjudicationDecision.created_at, AdjudicationDecision.id)
    ).all()
    first_run: dict[uuid.UUID, uuid.UUID] = {}
    for speaker_id, run_id in created:
        if speaker_id is not None:
            first_run.setdefault(speaker_id, run_id)
    runs = {
        source.id: source
        for source in session.scalars(
            select(PipelineRun)
            .options(joinedload(PipelineRun.media_item))
            .where(PipelineRun.id.in_(set(first_run.values())))
        )
    }
    return {
        speaker_id: recording_name(runs[run_id])
        for speaker_id, run_id in first_run.items()
        if runs[run_id].media_item_id != run.media_item_id
    }
