"""How a voice Voxint saved reads outside its own recording (#935).

One numbering system: the only "Voice N" a person sees is a recording's own,
taken from the label's number (``SPEAKER_01`` is "Voice 2"). Inside a
recording :mod:`voxint.adjudication.voice_names` shows it. Outside, an unnamed
voice reads "Unnamed voice (Voice 2 in design-meeting-part1.wav)", naming the
recording and label auto-enrollment saved it from, as stored on the speaker
(``source_media_id`` and ``source_label``, migration 0079). The stored name
("Voice 5") is the roster's unique key and counter and is never shown.

When that source is unknown (no recording, or a recording whose label the
0079 backfill could not single out), or the recording is in the trash or
permanently deleted, the voice reads plain "Unnamed voice": a trashed
recording is hidden everywhere else too.
"""

import uuid
from collections.abc import Iterable
from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.orm import Session

from voxint.adjudication.review_scope import media_shown
from voxint.adjudication.voice_names import humanize_label
from voxint.api.presentation import friendly_media_label, title_from_snapshot
from voxint.db.models import MediaItem, MediaSourceMetadata, PipelineRun, Speaker

UNNAMED_VOICE = "Unnamed voice"


@dataclass(frozen=True)
class PlaceholderSource:
    """The shown recording a voice was saved from: its media item, its name as
    the console lists recordings, and the label, when the backfill could
    single it out."""

    media_item_id: uuid.UUID
    recording: str
    label: str | None

    @property
    def origin(self) -> str | None:
        """"Voice 2 in design-meeting-part1.wav", or None without a label."""
        if self.label is None:
            return None
        return f"{humanize_label(self.label)} in {self.recording}"


def placeholder_sources(
    session: Session, speaker_ids: Iterable[uuid.UUID]
) -> dict[uuid.UUID, PlaceholderSource]:
    """Each speaker's stored source, for those saved from a recording that is
    still shown (not in the trash, not purged). One query.

    It reads only the stored source, not whether the voice is still unnamed:
    Home's feed says where a voice it now calls Anna was first saved."""
    ids = list(dict.fromkeys(speaker_ids))
    if not ids:
        return {}
    # The console's display precedence (``resolve_run_completed_snapshot``):
    # the newest run's frozen sidecar title, then the acquisition title, then
    # the file name.
    newest_sidecar = (
        select(PipelineRun.sidecar)
        .where(PipelineRun.media_item_id == MediaItem.id)
        .order_by(PipelineRun.created_at.desc(), PipelineRun.id.desc())
        .limit(1)
        .correlate(MediaItem)
        .scalar_subquery()
    )
    rows = session.execute(
        select(
            Speaker.id,
            Speaker.source_label,
            MediaItem.id,
            newest_sidecar,
            MediaSourceMetadata.title,
            MediaItem.source_path,
        )
        .join(MediaItem, MediaItem.id == Speaker.source_media_id)
        .outerjoin(MediaSourceMetadata, MediaSourceMetadata.media_item_id == MediaItem.id)
        .where(Speaker.id.in_(ids), media_shown(MediaItem))
    ).all()
    return {
        speaker_id: PlaceholderSource(
            media_id, friendly_media_label(title_from_snapshot(sidecar) or title, path), label
        )
        for speaker_id, label, media_id, sidecar, title, path in rows
    }


def placeholder_origins(
    session: Session, speaker_ids: Iterable[uuid.UUID]
) -> dict[uuid.UUID, str]:
    """Where each speaker was saved from, as "Voice 2 in design-meeting-part1.wav",
    for those whose source recording and label are known and the recording
    shown. One query."""
    return {
        speaker_id: source.origin
        for speaker_id, source in placeholder_sources(session, speaker_ids).items()
        if source.origin is not None
    }


def saved_elsewhere(
    session: Session, media_item_id: uuid.UUID, speaker_ids: Iterable[uuid.UUID]
) -> dict[uuid.UUID, str]:
    """:func:`placeholder_origins` for the voices saved from a recording other
    than ``media_item_id``: a card in that recording says "Same voice as
    Voice 1 in e-5min.wav". A voice saved from this recording already shows
    its own number here, so it has no entry."""
    return {
        speaker_id: source.origin
        for speaker_id, source in placeholder_sources(session, speaker_ids).items()
        if source.origin is not None and source.media_item_id != media_item_id
    }


def placeholder_origin(session: Session, speaker: Speaker) -> str | None:
    """:func:`placeholder_origins` for one speaker, or None."""
    return placeholder_origins(session, [speaker.id]).get(speaker.id)


def title_from_origin(origin: str | None) -> str:
    """"Unnamed voice (<origin>)", or plain "Unnamed voice" without one."""
    return f"{UNNAMED_VOICE} ({origin})" if origin else UNNAMED_VOICE


def placeholder_titles(
    session: Session, speaker_ids: Iterable[uuid.UUID]
) -> dict[uuid.UUID, str]:
    """Each speaker's title as an unnamed voice, in one query: "Unnamed voice
    (Voice 2 in X.wav)", or "Unnamed voice" when its source is unknown or
    hidden. Callers pass the speakers they show as unnamed."""
    ids = list(dict.fromkeys(speaker_ids))
    origins = placeholder_origins(session, ids)
    return {speaker_id: title_from_origin(origins.get(speaker_id)) for speaker_id in ids}


def placeholder_title(session: Session, speaker: Speaker) -> str:
    """:func:`placeholder_titles` for one speaker."""
    return title_from_origin(placeholder_origin(session, speaker))
