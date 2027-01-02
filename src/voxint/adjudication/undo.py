"""Compensating undo for enroll and merge (issue #158).

Undo appends a REVOKE decision that voids the original ruling. The resolver
excludes both the voided row and the REVOKE row from effective_decisions, so
the pre-void effective state is restored automatically. No snapshot storage
needed.

Segment-scope rulings (issue #573) cannot carry a REVOKE: the schema keeps
REVOKE label-scope only, and the segment resolvers reduce newest-wins without
consulting voids. Their undo instead appends a compensating ruling in the same
scope that re-asserts what the scope followed before: the prior ASSIGN's
speaker, or INHERIT when there was no earlier ruling or the earlier one was
an INHERIT. Newest-wins then yields the pre-ruling state.
"""

import time
import uuid
from datetime import UTC, datetime, timedelta
from typing import Literal

from sqlalchemy import func, or_, select, text
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session, aliased

from voxint.adjudication.ledger import (
    UNDO_KEY_PREFIX,
    ConflictingReplayError,
    record_decision,
)
from voxint.adjudication.resolver import effective_decisions, newest_in_scope
from voxint.adjudication.splits import active_cut_indices, child_ranges
from voxint.db.models import (
    AdjudicationDecision,
    Decision,
    Speaker,
    SpeakerEmbedding,
    TranscriptSegment,
)
from voxint.speakers.roster import (
    RosterBusyError,
    alias_ids,
    archive_speaker,
    canonicalize,
    is_active,
    lock_grounded_runs,
    merge_map,
)


class UndoError(Exception):
    """The requested action cannot be undone."""


class UndoDriftError(UndoError):
    """A label was re-ruled after the action."""


class UndoArchivedSpeakerError(UndoDriftError):
    """The undo would restore a speaker archived since. Restoring that speaker
    makes the undo possible again within the grace window."""


class UndoExpiredError(UndoError):
    """The undo grace window has passed."""


def _revoke_for(
    session: Session, decision_id: uuid.UUID
) -> AdjudicationDecision | None:
    return session.execute(
        select(AdjudicationDecision).where(
            AdjudicationDecision.decision == Decision.REVOKE.value,
            AdjudicationDecision.voids_decision_id == decision_id,
        )
    ).scalar_one_or_none()


def _has_live_decisions(session: Session, speaker_id: uuid.UUID) -> bool:
    """Whether any label- or segment-scope speaker ruling remains active.

    Rulings stored against a merged tombstone count for the identity it
    merged into. A label-scope ruling stays live until it is voided, because
    revoking a newer label ruling brings the older one back. A segment-scope
    ruling counts only while it is the newest in its exact scope (issue #718):
    a later ruling or an undo's compensating row supersedes it, and an undo
    that would re-assert it refuses an archived speaker (see
    :func:`undo_segment_decision`).
    """
    ruling = aliased(AdjudicationDecision)
    revoke = aliased(AdjudicationDecision)
    count = session.execute(
        select(func.count())
        .select_from(ruling)
        .where(
            ruling.speaker_id.in_(alias_ids(session, speaker_id)),
            ruling.detached_at.is_(None),
            or_(ruling.transcript_segment_id.is_(None), newest_in_scope(ruling)),
            ~select(revoke.id)
            .where(
                revoke.decision == Decision.REVOKE.value,
                revoke.voids_decision_id == ruling.id,
            )
            .exists(),
        )
    ).scalar_one()
    return bool(count)


def _orphaned(session: Session, speaker_id: uuid.UUID) -> bool:
    # A sample tied to a recording label counts only while a live ruling names
    # this speaker (voxint.speakers.exemplar_validity), so with no live
    # decision only a sample outside the ledger (a seed, a label-less row)
    # still gives the speaker a voiceprint. A learned sample left behind by an
    # undone assign must not keep an otherwise empty speaker on the roster.
    embedding_count = session.execute(
        select(func.count())
        .select_from(SpeakerEmbedding)
        .where(
            SpeakerEmbedding.speaker_id == speaker_id,
            or_(
                SpeakerEmbedding.source_pipeline_run_id.is_(None),
                SpeakerEmbedding.source_diarization_label.is_(None),
            ),
        )
    ).scalar_one()
    return not embedding_count and not _has_live_decisions(session, speaker_id)


# How long an orphan clean-up waits for the speaker once it holds the runs:
# a re-match or an auto-enroll pass holds a speaker FOR SHARE only while it
# matches one recording (about 0.15 to 0.6 s, docs/operations.md), so an undo
# right after an enrollment succeeds while a tick runs. Speaker after runs
# is the binding lock order, so this wait cannot deadlock.
SPEAKER_LOCK_WAIT = "2s"
# A re-run's clean-up tries this often before it refuses the restart.
CLEANUP_ATTEMPTS = 3
_CONTENDED = frozenset({"55P03", "40P01"})


def _archive_if_orphaned(
    session: Session,
    speaker_id: uuid.UUID | None,
    *,
    on_contention: Literal["busy", "retry"] = "busy",
) -> bool:
    """Archive a speaker nothing holds on the roster any more; True when
    archived.

    Lock order (:mod:`voxint.speakers.propagation`): the runs grounded to the
    speaker, then the speaker, which is waited for at most
    :data:`SPEAKER_LOCK_WAIT`. A lock still held after that means the answer
    is not known yet; the clean-up never reports done with the speaker left
    active.

    - ``"busy"`` (the console undos): the caller holds its own run, so the
      other runs are locked NOWAIT. Contention raises, the write is answered
      ``busy`` and the editor retries it.
    - ``"retry"`` (a re-run's clean-up): tries :data:`CLEANUP_ATTEMPTS` times,
      each in a savepoint, then raises :class:`RosterBusyError` so the whole
      restart rolls back. Its sample is not deleted either, so the next
      restart finds the speaker again."""
    if speaker_id is None or not _orphaned(session, speaker_id):
        return False
    if on_contention == "busy":
        return _archive_locked(session, speaker_id, runs_nowait=True)
    for attempt in range(CLEANUP_ATTEMPTS):
        try:
            with session.begin_nested():
                return _archive_locked(session, speaker_id, runs_nowait=False)
        except RosterBusyError:
            pass
        except OperationalError as exc:
            if getattr(exc.orig, "sqlstate", None) not in _CONTENDED:
                raise
        if attempt + 1 < CLEANUP_ATTEMPTS:
            time.sleep(0.2)
    raise RosterBusyError(
        "A recording or person this restart changes was busy. Nothing was restarted."
        " Try again in a moment."
    )


def _archive_locked(session: Session, speaker_id: uuid.UUID, *, runs_nowait: bool) -> bool:
    session.execute(text(f"SET LOCAL lock_timeout = '{SPEAKER_LOCK_WAIT}'"))
    runs = lock_grounded_runs(session, [speaker_id], nowait=runs_nowait)
    speaker = session.execute(
        select(Speaker).where(Speaker.id == speaker_id).with_for_update()
    ).scalar_one_or_none()
    # Reached only when both locks were granted (a failure aborts the
    # transaction or savepoint, which undoes the SET LOCAL with it).
    session.execute(text("SET LOCAL lock_timeout = DEFAULT"))
    if speaker is None or speaker.merged_into_id is not None:
        return False
    session.refresh(speaker)
    if speaker.deleted_at is not None or not _orphaned(session, speaker_id):
        return False
    archive_speaker(session, speaker_id, runs_locked=runs)
    return True


def undo_key(decision_id: uuid.UUID) -> str:
    """The idempotency key of the undo of ruling ``decision_id``."""
    return f"{UNDO_KEY_PREFIX}{decision_id}"


def _check_label_undo_key(idempotency_key: str, decision_id: uuid.UUID) -> None:
    """A label-scope undo may use any key outside the undo namespace, but one
    inside it must name this ruling. Otherwise a REVOKE could take a segment
    ruling's undo key, and that ruling could never be undone (#726)."""
    if idempotency_key.startswith(UNDO_KEY_PREFIX) and idempotency_key != undo_key(
        decision_id
    ):
        raise ConflictingReplayError(idempotency_key)


def _append_revoke(
    session: Session,
    *,
    original: AdjudicationDecision,
    operator: str,
    idempotency_key: str,
    user_id: uuid.UUID | None,
) -> AdjudicationDecision:
    return record_decision(
        session,
        pipeline_run_id=original.pipeline_run_id,
        diarization_label=original.diarization_label,
        decision=Decision.REVOKE,
        operator=operator,
        idempotency_key=idempotency_key,
        voids_decision_id=original.id,
        user_id=user_id,
        is_undo=True,
    )


def undo_enrollment(
    session: Session,
    run_id: uuid.UUID,
    decision_id: uuid.UUID,
    operator: str,
    idempotency_key: str,
    user_id: uuid.UUID | None = None,
    *,
    grace_seconds: float,
) -> dict[str, object]:
    """Undo one label enrollment; the caller owns the transaction.

    A replay of a completed undo succeeds after the window, like every undo;
    a fresh undo past ``grace_seconds`` is refused, so an old toast can never
    revoke a name that has been relied on since."""
    original = session.get(AdjudicationDecision, decision_id)
    if original is None:
        raise UndoError(f"no adjudication decision {decision_id}")
    _check_label_undo_key(idempotency_key, decision_id)
    if (
        original.pipeline_run_id != run_id
        or original.transcript_segment_id is not None
        or original.decision != Decision.ASSIGN.value
    ):
        raise UndoError("only a label-scope enrollment assignment from this run can be undone")
    if original.idempotency_key.startswith("merge:"):
        raise UndoError("use the merge undo endpoint")

    existing = _revoke_for(session, decision_id)
    if existing is not None:
        return {
            "revoke_decision_id": existing.id,
            "voided_decision_id": decision_id,
            "speaker_id": original.speaker_id,
            "speaker_archived": bool(
                original.speaker_id
                and (speaker := session.get(Speaker, original.speaker_id)) is not None
                and speaker.deleted_at is not None
            ),
            "is_replay": True,
        }

    _check_grace(original.created_at, grace_seconds, "The time to undo this has passed.")

    current = effective_decisions(session, run_id).get(original.diarization_label)
    if current is None or current.id != original.id:
        raise UndoDriftError(
            "This voice was changed again since, so this can't be undone."
        )

    revoke = _append_revoke(
        session,
        original=original,
        operator=operator,
        idempotency_key=idempotency_key,
        user_id=user_id,
    )
    embedding = session.execute(
        select(SpeakerEmbedding).where(
            SpeakerEmbedding.source_adjudication_decision_id == decision_id
        )
    ).scalar_one_or_none()
    if embedding is not None:
        session.delete(embedding)
    session.flush()
    # Only an enrollment-minted assignment has this provenance row. An
    # arbitrary ASSIGN may be revoked, but must never archive a pre-existing
    # roster identity merely because it currently has no embeddings.
    archived = embedding is not None and _archive_if_orphaned(
        session, original.speaker_id
    )
    session.flush()
    return {
        "revoke_decision_id": revoke.id,
        "voided_decision_id": decision_id,
        "speaker_id": original.speaker_id,
        "speaker_archived": archived,
        "is_replay": False,
    }


def undo_decision(
    session: Session,
    run_id: uuid.UUID,
    decision_id: uuid.UUID,
    operator: str,
    idempotency_key: str,
    grace_seconds: float,
    user_id: uuid.UUID | None = None,
) -> dict[str, object]:
    """Undo a plain label-scope decision; the caller owns the transaction."""
    original = session.get(AdjudicationDecision, decision_id)
    if original is None:
        raise UndoError(f"no adjudication decision {decision_id}")
    _check_label_undo_key(idempotency_key, decision_id)
    if (
        original.pipeline_run_id != run_id
        or original.transcript_segment_id is not None
        or original.decision not in (
            Decision.ASSIGN.value, Decision.EXCLUDE.value, Decision.UNKNOWN.value
        )
    ):
        raise UndoError("only a plain label-scope decision from this run can be undone")

    if original.idempotency_key.startswith("merge:"):
        raise UndoError("use the merge undo endpoint")
    embedding = session.execute(
        select(SpeakerEmbedding).where(
            SpeakerEmbedding.source_adjudication_decision_id == decision_id
        )
    ).scalar_one_or_none()
    if embedding is not None:
        raise UndoError("use the enrollment undo endpoint")

    existing = _revoke_for(session, decision_id)
    if existing is not None:
        return {
            "revoke_decision_id": existing.id,
            "voided_decision_id": decision_id,
            "is_replay": True,
        }

    created_at = original.created_at
    if created_at.tzinfo is None:
        created_at = created_at.replace(tzinfo=UTC)
    if created_at + timedelta(seconds=grace_seconds) <= datetime.now(UTC):
        raise UndoExpiredError("The time to undo this has passed.")

    current = effective_decisions(session, run_id).get(original.diarization_label)
    if current is None or current.id != original.id:
        raise UndoDriftError(
            "This voice was changed again since, so this can't be undone."
        )

    revoke = _append_revoke(
        session,
        original=original,
        operator=operator,
        idempotency_key=idempotency_key,
        user_id=user_id,
    )
    session.flush()
    return {
        "revoke_decision_id": revoke.id,
        "voided_decision_id": decision_id,
        "is_replay": False,
    }


def _check_grace(
    created_at: datetime, grace_seconds: float, message: str, *, now: datetime | None = None
) -> None:
    """Refuse an undo past its window. ``now`` is the clock to check against;
    the app's when not given. A caller whose stamp came from the database
    passes the database's time, so both ends use one clock."""
    if created_at.tzinfo is None:
        created_at = created_at.replace(tzinfo=UTC)
    current = now if now is not None else datetime.now(UTC)
    if created_at + timedelta(seconds=grace_seconds) <= current:
        raise UndoExpiredError(message)


def _scope_history(
    session: Session, original: AdjudicationDecision
) -> list[AdjudicationDecision]:
    """Every ruling in ``original``'s exact scope, newest first.

    The same reduction order as ``segment_states`` / ``word_range_states``
    (created_at, then id, descending), so ``[0]`` is what the read path applies.
    """
    start = AdjudicationDecision.start_word_index
    end = AdjudicationDecision.end_word_index
    return list(
        session.execute(
            select(AdjudicationDecision)
            .where(
                AdjudicationDecision.pipeline_run_id == original.pipeline_run_id,
                AdjudicationDecision.transcript_segment_id
                == original.transcript_segment_id,
                start.is_(None)
                if original.start_word_index is None
                else start == original.start_word_index,
                end.is_(None)
                if original.end_word_index is None
                else end == original.end_word_index,
            )
            .order_by(
                AdjudicationDecision.created_at.desc(),
                AdjudicationDecision.id.desc(),
            )
        ).scalars()
    )


def undo_segment_decision(
    session: Session,
    run_id: uuid.UUID,
    decision_id: uuid.UUID,
    operator: str,
    idempotency_key: str,
    grace_seconds: float,
    user_id: uuid.UUID | None = None,
) -> dict[str, object]:
    """Undo a segment- or word-range-scope relabel; the caller owns the transaction.

    Appends a compensating ruling in the original's exact scope (see the module
    docstring). Replaying the same ``idempotency_key`` returns the compensating
    row it already wrote, even after the grace window, so a retried request
    whose first attempt committed reports success.

    The key must be ``undo:<decision_id>``. The compensating row records no link
    to the ruling it undoes, so the key is that link: a ruling is undone at most
    once, and only undo writes may store a key in that namespace (#726).
    """
    original = session.get(AdjudicationDecision, decision_id)
    if original is None:
        raise UndoError(f"no adjudication decision {decision_id}")
    if idempotency_key != undo_key(decision_id):
        raise ConflictingReplayError(idempotency_key)
    if original.pipeline_run_id != run_id:
        raise UndoError("only a segment-scope ruling from this run can be undone")
    if original.detached_at is not None:
        raise UndoDriftError("This line no longer exists, so the change can't be undone.")
    if original.transcript_segment_id is None or original.decision not in (
        Decision.ASSIGN.value,
        Decision.INHERIT.value,
    ):
        raise UndoError("only a segment-scope ruling from this run can be undone")

    history = _scope_history(session, original)
    position = next(i for i, row in enumerate(history) if row.id == original.id)
    prior = history[position + 1] if position + 1 < len(history) else None
    restore_speaker = (
        prior.speaker_id
        if prior is not None and prior.decision == Decision.ASSIGN.value
        else None
    )
    restore = Decision.ASSIGN if restore_speaker is not None else Decision.INHERIT

    existing = session.execute(
        select(AdjudicationDecision).where(
            AdjudicationDecision.idempotency_key == idempotency_key
        )
    ).scalar_one_or_none()
    if existing is not None:
        # A replay must be this original's compensation: newer than it in the
        # same scope and re-asserting exactly what preceded it. Anything else
        # is the key reused for a different ruling.
        later = {row.id for row in history[:position]}
        if (
            existing.id not in later
            or existing.decision != restore.value
            or existing.speaker_id != restore_speaker
        ):
            raise ConflictingReplayError(idempotency_key)
        return {
            "compensating_decision_id": existing.id,
            "undone_decision_id": decision_id,
            "is_replay": True,
        }

    _check_grace(original.created_at, grace_seconds, "The time to undo this has passed.")

    if position != 0:
        raise UndoDriftError(
            "This line's speaker was changed again since, so"
            " this can't be undone."
        )
    if restore_speaker is not None:
        # The relabel route only assigns active roster identities; an undo must
        # not re-assert one archived since (an enrollment undo can archive the
        # speaker a superseded ruling named). Check the canonical identity but
        # write the historical id, which the replay comparison above expects.
        restored = session.get(Speaker, canonicalize(restore_speaker, merge_map(session)))
        if restored is None:
            raise UndoDriftError(
                "The speaker this line had before no longer exists, so"
                " this can't be undone."
            )
        if not is_active(restored):
            # Name the canonical identity: a merged speaker cannot be restored,
            # but the one it was merged into can, and that makes the undo work.
            raise UndoArchivedSpeakerError(
                f"{restored.display_name} is archived. Restore them on the Speakers"
                " page, then undo again."
            )
    segment = session.get(TranscriptSegment, original.transcript_segment_id)
    if segment is None:
        # Unreachable while the FK's ON DELETE SET NULL detaches rulings (0066);
        # fail closed rather than write a ruling nothing would apply.
        raise UndoDriftError("This line no longer exists, so the change can't be undone.")
    if (
        original.start_word_index is not None
        and (original.start_word_index, original.end_word_index)
        not in child_ranges(session, segment)
    ):
        raise UndoDriftError(
            "This part of the line was split again since, so"
            " this can't be undone."
        )
    if original.start_word_index is None and active_cut_indices(session, segment.id):
        # A whole-line ruling is refused on a split line (issue #833); its undo
        # would write one, so refuse that too.
        raise UndoDriftError(
            "This line was split after this change. Join it back into one line,"
            " then change its speaker."
        )

    compensating = record_decision(
        session,
        pipeline_run_id=run_id,
        diarization_label=original.diarization_label,
        decision=restore,
        operator=operator,
        idempotency_key=idempotency_key,
        speaker_id=restore_speaker,
        transcript_segment_id=original.transcript_segment_id,
        start_word_index=original.start_word_index,
        end_word_index=original.end_word_index,
        user_id=user_id,
        is_undo=True,
    )
    session.flush()
    return {
        "compensating_decision_id": compensating.id,
        "undone_decision_id": decision_id,
        "is_replay": False,
    }


def undo_merge(
    session: Session,
    run_id: uuid.UUID,
    merge_nonce: str,
    operator: str,
    idempotency_key: str,
    grace_seconds: float,
    user_id: uuid.UUID | None = None,
    expires_at: datetime | None = None,
) -> dict[str, object]:
    """Undo every child ruling of a run-local merge; caller owns the transaction.

    ``expires_at``, when given, is the deadline stamped when the merge was
    applied (a merge that renamed a placeholder takes the rename's window,
    #856); otherwise the window is ``grace_seconds`` from each child ruling.
    """
    children = list(
        session.execute(
            select(AdjudicationDecision)
            .where(
                AdjudicationDecision.pipeline_run_id == run_id,
                AdjudicationDecision.idempotency_key.startswith(
                    f"merge:{merge_nonce}:", autoescape=True
                ),
            )
            .order_by(AdjudicationDecision.diarization_label)
        ).scalars()
    )
    if not children:
        raise UndoError(f"no merge {merge_nonce!r} exists for this run")
    if any(
        child.decision != Decision.ASSIGN.value
        or child.transcript_segment_id is not None
        for child in children
    ):
        raise UndoError("the merge contains an invalid child ruling")

    existing = {child.id: _revoke_for(session, child.id) for child in children}
    if all(revoke is not None for revoke in existing.values()):
        replay_archived_ids = [
            speaker_id
            for speaker_id in {
                child.speaker_id for child in children if child.speaker_id is not None
            }
            if (speaker := session.get(Speaker, speaker_id)) is not None
            and speaker.deleted_at is not None
        ]
        return {
            "merge_nonce": merge_nonce,
            "revoke_decision_ids": {
                child.diarization_label: revoke.id
                for child in children
                if (revoke := existing[child.id]) is not None
            },
            "child_decision_ids": [child.id for child in children],
            "archived_speaker_ids": replay_archived_ids,
            "is_replay": True,
        }

    now = datetime.now(UTC)
    if expires_at is not None:
        if expires_at.tzinfo is None:
            expires_at = expires_at.replace(tzinfo=UTC)
        if expires_at <= now:
            raise UndoExpiredError("The time to undo this merge has passed.")
    for child in children if expires_at is None else ():
        created_at = child.created_at
        if created_at.tzinfo is None:
            created_at = created_at.replace(tzinfo=UTC)
        if created_at + timedelta(seconds=grace_seconds) <= now:
            raise UndoExpiredError("The time to undo this merge has passed.")

    current = effective_decisions(session, run_id)
    for child in children:
        actual = current.get(child.diarization_label)
        if actual is None or actual.id != child.id:
            raise UndoDriftError(
                "One of the merged voices was changed again since, so the merge can't be"
                    " undone."
            )

    revokes: dict[str, AdjudicationDecision] = {}
    for child in children:
        revokes[child.diarization_label] = _append_revoke(
            session,
            original=child,
            operator=operator,
            idempotency_key=f"{idempotency_key}:{child.id}",
            user_id=user_id,
        )

    child_ids = [child.id for child in children]
    merge_embeddings = list(
        session.execute(
            select(SpeakerEmbedding).where(
                SpeakerEmbedding.source_adjudication_decision_id.in_(child_ids),
                SpeakerEmbedding.source_pipeline_run_id == run_id,
            )
        ).scalars()
    )
    created_speaker_ids = {embedding.speaker_id for embedding in merge_embeddings}
    for embedding in merge_embeddings:
        session.delete(embedding)
    session.flush()

    archived_ids: list[uuid.UUID] = []
    # An existing target can legitimately have no embeddings. Only the speaker
    # carrying a merge-child enrollment embedding was created by this merge.
    for speaker_id in created_speaker_ids:
        if _archive_if_orphaned(session, speaker_id):
            archived_ids.append(speaker_id)
    session.flush()
    return {
        "merge_nonce": merge_nonce,
        "revoke_decision_ids": {
            label: revoke.id for label, revoke in revokes.items()
        },
        "child_decision_ids": child_ids,
        "archived_speaker_ids": archived_ids,
        "is_replay": False,
    }
