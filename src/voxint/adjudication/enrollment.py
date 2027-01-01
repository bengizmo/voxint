"""Speaker enrollment: turn an unmatched voice into a roster identity.

The operator names a voice; this module creates the ``speakers`` row, one
duration-weighted enrollment centroid in ``speaker_embeddings`` (built from
exactly the same eligibility rules and centroid math as cosine matching, via
``speakers.matching``), and the ``assign`` ledger ruling — atomically. Raw
per-turn vectors stay in ``diarization_turns``; the centroid is a derived
convenience, fully re-derivable.

Replay safety is layered: the ledger's idempotency key makes the decision
append-once; checking it *first* means a duplicate POST returns the original
outcome without touching the roster; and the unique constraint on
``speaker_embeddings.source_adjudication_decision_id`` backstops the invariant
at the database.
"""

import uuid
from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from voxint.adjudication.ledger import ConflictingReplayError, record_decision
from voxint.db.models import (
    AdjudicationDecision,
    Decision,
    Speaker,
    SpeakerEmbedding,
)
from voxint.speakers.matching import (
    MatchingGates,
    centroid_for_label,
)
from voxint.speakers.roster import (
    describe_name_owner,
    is_active,
    new_person_name,
)


class EnrollmentError(Exception):
    """The enrollment cannot proceed as requested — operator-visible."""


class NoSpeakerAudioError(EnrollmentError):
    """The voice has no eligible speech to build a voice sample from: its
    turns are too short, overlapped, or were never embedded."""


@dataclass(frozen=True)
class EnrollmentResult:
    speaker_id: uuid.UUID
    decision_id: uuid.UUID
    created_speaker: bool


def enroll_new_speaker(
    session: Session,
    *,
    run_id: uuid.UUID,
    diarization_label: str,
    display_name: str,
    operator: str,
    idempotency_key: str,
    gates: MatchingGates,
    user_id: uuid.UUID | None = None,
) -> EnrollmentResult:
    """Create a named speaker from a run's label and rule it assigned.

    Caller owns the transaction: everything here commits or rolls back as one.
    """
    try:
        name = new_person_name(display_name)
    except ValueError as exc:
        raise EnrollmentError(str(exc)) from exc

    # Replay first: a duplicate POST of a completed enrollment must return the
    # original outcome, not attempt a second speaker. Only an exact replay
    # qualifies — the same run, label, and operator; anything else reusing the
    # key is a bug or a stale form, never a silent success. The submitted name
    # is deliberately NOT compared: display_name is mutable (roster rename), so
    # a replay arriving after a rename must still resolve to the original
    # outcome — the durable identity is the ledger row, not the name.
    existing = session.execute(
        select(AdjudicationDecision).where(
            AdjudicationDecision.idempotency_key == idempotency_key
        )
    ).scalar_one_or_none()
    if existing is not None:
        if existing.speaker_id is None:
            raise EnrollmentError(
                "This conflicts with an earlier change. Reload the page and try again."
            )
        if (
            existing.pipeline_run_id != run_id
            or existing.diarization_label != diarization_label
            or existing.operator != operator
            # A segment-scope ruling reusing this key is NOT a label enrollment
            # replay (issue #54 Phase B) — never adopt it as this enrollment's
            # outcome.
            or existing.transcript_segment_id is not None
        ):
            raise ConflictingReplayError(idempotency_key)
        return EnrollmentResult(
            speaker_id=existing.speaker_id,
            decision_id=existing.id,
            created_speaker=False,
        )

    owner = session.execute(
        select(Speaker).where(Speaker.display_name == name)
    ).scalar_one_or_none()
    if owner is not None:
        # Enrolling means a NEW voice; attaching to an existing identity is
        # the plain assign flow, which needs no centroid. Names are globally
        # unique across the whole lifecycle — a merged or archived owner gets
        # lifecycle-specific guidance instead.
        if is_active(owner):
            raise EnrollmentError(
                f"A speaker named {name} already exists. If this is them, choose them"
                f" from the list instead."
            )
        raise EnrollmentError(describe_name_owner(owner))

    derived = centroid_for_label(session, run_id, diarization_label, gates)
    if derived is None:
        raise NoSpeakerAudioError(
            f"label {diarization_label!r} has no speaker audio to create an identity from"
        )
    space, centroid = derived

    speaker = Speaker(display_name=name)
    try:
        # Savepoint: the pre-check above races a concurrent enrollment of the
        # same name; the unique index decides, and the loser gets the same
        # operator-visible error as the sequential case.
        with session.begin_nested():
            session.add(speaker)  # flushes on savepoint exit; id assigned
    except IntegrityError as exc:
        raise EnrollmentError(
            f"A speaker named {name} already exists. If this is them, choose them"
                f" from the list instead."
        ) from exc

    decision = record_decision(
        session,
        pipeline_run_id=run_id,
        diarization_label=diarization_label,
        decision=Decision.ASSIGN,
        operator=operator,
        idempotency_key=idempotency_key,
        speaker_id=speaker.id,
        user_id=user_id,
    )
    session.add(
        SpeakerEmbedding(
            speaker_id=speaker.id,
            embedding_space=space,
            embedding=centroid,
            source_pipeline_run_id=run_id,
            source_diarization_label=diarization_label,
            source_adjudication_decision_id=decision.id,
        )
    )
    session.flush()
    return EnrollmentResult(
        speaker_id=speaker.id, decision_id=decision.id, created_speaker=True
    )


def remember_label_sample(
    session: Session,
    *,
    run_id: uuid.UUID,
    diarization_label: str,
    speaker_id: uuid.UUID,
    gates: MatchingGates,
) -> int:
    """Teach *speaker_id*'s voiceprint the voice a person just ruled theirs.

    Called after a human label-scope ASSIGN to an existing speaker (a confirm,
    an assign, a naming that reuses a person). The sample is the label's own:
    copied from a stored sample of the same label when one exists (a "Voice N"
    auto-enroll made, or a proposal-tier link), else derived from the label's
    turns. Whether it counts is decided at read time
    (:mod:`voxint.speakers.exemplar_validity`): only while the label's
    effective ruling still names this speaker, so undoing the ruling, or ruling
    the label to someone else, takes it out of matching again.

    The row carries no ``source_adjudication_decision_id``: that column marks
    the sample an enrollment or merge created alongside its ruling, which undo
    and clear read as "this ruling created the person". Returns the number of
    rows written (one per embedding space still missing for this speaker).
    """
    existing = list(
        session.execute(
            select(SpeakerEmbedding)
            .where(
                SpeakerEmbedding.source_pipeline_run_id == run_id,
                SpeakerEmbedding.source_diarization_label == diarization_label,
            )
            .order_by(SpeakerEmbedding.created_at.desc(), SpeakerEmbedding.id.desc())
        ).scalars()
    )
    have = {row.embedding_space for row in existing if row.speaker_id == speaker_id}
    sources: dict[str, list[float]] = {}
    for row in existing:
        if row.embedding_space not in have and row.embedding_space not in sources:
            sources[row.embedding_space] = list(row.embedding)
    # The label's turns in their current space, when no stored row covers it
    # (none at all, or only rows from an older embedding space).
    derived = centroid_for_label(session, run_id, diarization_label, gates)
    if derived is not None:
        space, centroid = derived
        if space not in have and space not in sources:
            sources[space] = [float(x) for x in centroid]
    for space, vector in sources.items():
        session.add(
            SpeakerEmbedding(
                speaker_id=speaker_id,
                embedding_space=space,
                embedding=vector,
                source_pipeline_run_id=run_id,
                source_diarization_label=diarization_label,
            )
        )
    if sources:
        session.flush()
    return len(sources)
