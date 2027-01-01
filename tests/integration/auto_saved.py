"""What auto-enrollment stores on a voice it saves, for fixtures that write
the ``system:auto_enroll`` ruling by hand (migration 0079).

The pass creates the speaker and its ruling in one transaction and stores
``is_placeholder``, ``source_media_id`` and ``source_label`` on the speaker.
A fixture that writes the ruling itself calls :func:`store_auto_save` after
it, so its speaker reads as the real pass would leave it.
"""

from __future__ import annotations

import json
import uuid

from sqlalchemy import text
from sqlalchemy.orm import Session

from voxint.adjudication.naming import other_run_ids
from voxint.adjudication.voice_names import placeholder_name
from voxint.db.models import AdjudicationDecision, PipelineRun, Speaker


def store_auto_save(session: Session, ruling: AdjudicationDecision) -> None:
    """Store the placeholder state and provenance when ``ruling`` is the one
    that saved its voice: a "Voice N" created in the ruling's own transaction.
    A ruling that links an older speaker changes nothing, as in the pass."""
    session.flush()
    speaker = session.get_one(Speaker, ruling.speaker_id)
    session.refresh(speaker, ["created_at", "source_label"])
    session.refresh(ruling, ["created_at"])
    if speaker.source_label is not None or speaker.created_at != ruling.created_at:
        return
    run = session.get_one(PipelineRun, ruling.pipeline_run_id)
    speaker.is_placeholder = placeholder_name(speaker.display_name)
    speaker.source_media_id = run.media_item_id
    speaker.source_label = ruling.diarization_label
    session.flush()


def renamed_before_the_reservation(
    session: Session, speaker_id: uuid.UUID, new_name: str
) -> uuid.UUID:
    """A Speakers-page rename to a "Voice N" name, as one made before such
    names were kept for saved voices (#935) left it: the rename event with a
    five-minute undo, the new name, and the flag cleared. The naming paths
    refuse the name now, so a fixture for that older history writes it here.
    Returns the event's id."""
    session.flush()
    speaker = session.get_one(Speaker, speaker_id)
    reached = sorted(str(r) for r in other_run_ids(session, None, speaker_id))
    event_id = uuid.uuid4()
    session.execute(
        text(
            "INSERT INTO speaker_name_events (id, speaker_id, kind, old_name, new_name,"
            " operator, idempotency_key, affected_run_ids, placeholder, undo_expires_at)"
            " VALUES (:id, :speaker, 'rename', :old, :new, 'ben', :key, CAST(:affected AS jsonb),"
            " :placeholder, now() + interval '5 minutes')"
        ),
        {
            "id": event_id,
            "speaker": speaker_id,
            "old": speaker.display_name,
            "new": new_name,
            "key": uuid.uuid4().hex,
            "placeholder": speaker.is_placeholder,
            # The recordings the rename reached, as the writer records them.
            "affected": json.dumps(reached),
        },
    )
    session.execute(
        text("UPDATE speakers SET display_name = :name, is_placeholder = false WHERE id = :id"),
        {"name": new_name, "id": speaker_id},
    )
    session.expire(speaker)
    return event_id
