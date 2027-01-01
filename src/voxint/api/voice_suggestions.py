"""Where a voice card's suggested match was saved, when it has no name yet (#872).

A suggestion names its candidate speaker. When that candidate is an unnamed
auto-saved placeholder ("Voice 3") from another recording, the bare name reads
as this recording's own Voice 3. The card names the recording instead: "Possibly
an unnamed voice from interview.wav". The recording is the source stored on the
speaker (migration 0079, :mod:`voxint.adjudication.placeholder_title`), so it
takes two queries for the whole run: which candidates are unnamed placeholders,
and where each was saved.
"""

import uuid
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from sqlalchemy.orm import Session

from voxint.adjudication.placeholder_title import placeholder_sources
from voxint.adjudication.resolver import LabelState
from voxint.adjudication.voice_names import (
    humanize_label,
    placeholder_name,
    unnamed_placeholder_ids,
)
from voxint.db.models import PipelineRun


@dataclass(frozen=True)
class UnnamedSuggestion:
    """How a card names a suggested voice nobody has named (#872, #935).

    ``from_recording`` is the other recording it was saved from, while that
    recording is shown. ``local_name`` is this recording's own number for it
    ("Voice 2") when it was saved from this recording and the label is known.
    With neither, it reads as an unnamed voice. Its stored name is never
    shown."""

    from_recording: str | None = None
    local_name: str | None = None


def unnamed_suggestion_sources(
    session: Session,
    run: PipelineRun,
    states: Iterable[LabelState],
    placeholder_labels: Mapping[uuid.UUID, str],
) -> dict[uuid.UUID, UnnamedSuggestion]:
    """Each suggested unnamed placeholder, with how the card names it.

    A named person, and a placeholder a person renamed, have no entry: their
    name reads right. A voice whose recording is in the trash, permanently
    deleted (#901) or unknown (no stored label either) has an empty entry.

    ``placeholder_labels`` is the run's :attr:`VoiceNames.placeholder_labels`.
    A voice saved from this recording reads by the label of the current run
    that shows it, never by its stored label: processing the recording again
    can give that label to someone else (#935).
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
    sources = placeholder_sources(session, unnamed)
    out: dict[uuid.UUID, UnnamedSuggestion] = {}
    for speaker_id in unnamed:
        source = sources.get(speaker_id)
        if source is None or source.label is None:
            out[speaker_id] = UnnamedSuggestion()
        elif source.media_item_id != run.media_item_id:
            out[speaker_id] = UnnamedSuggestion(from_recording=source.recording)
        else:
            shown = placeholder_labels.get(speaker_id)
            out[speaker_id] = UnnamedSuggestion(
                local_name=humanize_label(shown) if shown is not None else None
            )
    return out


def suggestion_fields(view: UnnamedSuggestion | None) -> dict[str, object]:
    """The label payload's candidate fields for ``view`` (both payloads)."""
    return {
        "candidateFromRecording": view.from_recording if view is not None else None,
        "candidateUnnamed": view is not None,
        "candidateLocalName": view.local_name if view is not None else None,
    }
