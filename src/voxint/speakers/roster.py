"""Roster curation: rename, merge, archive/restore, remove embeddings (issue #7).

The append-only ``adjudication_decisions`` ledger is never written here — every
operation curates the mutable side of the roster only:

- **Merge** repoints the source's embeddings and machine assignments to the
  target and keeps the source row as a tombstone (``merged_into_id``), so
  historical ledger FKs stay valid and readers canonicalize through
  :func:`merge_map`. Writes collapse chains to depth 1; readers still follow
  chains defensively and fail loudly on a cycle instead of misattributing.
- **Archive** is reversible (``deleted_at``) and deletes the speaker's cosine
  assignments — stale machine grounding must not survive the operator saying
  "this identity is wrong". Embeddings and human decisions are preserved.
- **Removing an embedding** hard-deletes the derived centroid row (the ledger
  decision and the raw ``diarization_turns`` vectors survive, so it is fully
  re-derivable) and deletes the speaker's cosine assignments — assignments do
  not record centroid lineage, so narrower invalidation would be a guess.

The *active* predicate (not merged, not archived) defined here is the single
definition used by matching, the workbench dropdown, and the decide route.
Callers own the transaction, exactly like ``adjudication.enrollment``.
"""

import logging
import re
import uuid
from collections.abc import Collection
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, cast

import numpy as np
from sqlalchemy import ColumnElement, CursorResult, and_, delete, func, or_, select, update
from sqlalchemy.exc import IntegrityError, OperationalError
from sqlalchemy.orm import Session, object_session

from voxint.adjudication.review_scope import media_shown, run_media_shown
from voxint.db.models import (
    MediaItem,
    PipelineRun,
    Speaker,
    SpeakerAssignment,
    SpeakerEmbedding,
    SpeakerProfile,
)

logger = logging.getLogger(__name__)

MAX_DISPLAY_NAME_LENGTH = 120


class RosterError(Exception):
    """The operation cannot proceed as requested. Operator-visible: the API
    re-renders the roster with this message inline (htmx swaps need a 2xx)."""


class RosterConflictError(RosterError):
    """The roster changed under the operator's form — rendered inline like any
    ``RosterError``; the refreshed roster the response carries IS the retry."""


class RosterBusyError(RosterError):
    """A recording the write must change is locked by another writer, and
    waiting for it while holding the speaker could deadlock (#935). Nothing
    was changed; trying again works once the other writer commits."""


class RosterNotFoundError(RosterError):
    """The referenced speaker or embedding does not exist (HTTP 404)."""


def normalize_display_name(raw: str) -> str:
    """The one trim + length rule for speaker names (enrollment shares it)."""
    name = raw.strip()
    if not name or len(name) > MAX_DISPLAY_NAME_LENGTH:
        raise ValueError("A name must be 1 to 120 characters long.")
    return name


# The console shows a saved voice as "Voice 2 (saved voice)" while another
# voice in the recording reads "Voice 2" (#846, ``adjudication.voice_names``).
SAVED_VOICE_QUALIFIER = "saved voice"
QUALIFIER_SUFFIX = f" ({SAVED_VOICE_QUALIFIER})"
_QUALIFIER_TAIL = f"({SAVED_VOICE_QUALIFIER})"


def ends_with_qualifier(name: str) -> bool:
    """Whether ``name`` ends in "(saved voice)", ignoring case and whitespace."""
    return name.strip().casefold().endswith(_QUALIFIER_TAIL)


def new_display_name(raw: str) -> str:
    """A name about to be stored or looked up for storing: the trim and length
    rule, plus no "(saved voice)" ending. Stored that way, a name would read as
    the qualifier once the clash it mimics is gone, so every naming path
    (create, rename, enroll, merge, the CLI) refuses it here."""
    name = normalize_display_name(raw)
    if ends_with_qualifier(name):
        raise ValueError(
            f'"{name}" ends with "{_QUALIFIER_TAIL}", which Voxint adds on screen to tell '
            "two voices with the same name apart. Choose a name without it."
        )
    return name


# The name shape Voxint gives a voice it saves by itself ("Voice 3"). A person
# never chooses it (#935): a human-given "Voice N" read as a saved voice.
RESERVED_NAME_TEXT = 'Names like "Voice 3" are kept for voices Voxint saved by itself.'
_RESERVED_NAME = re.compile(r"Voice [0-9]+")


def is_reserved_name(name: str) -> bool:
    """Whether ``name`` (already normalized) has the saved-voice shape."""
    return _RESERVED_NAME.fullmatch(name) is not None


def new_person_name(raw: str) -> str:
    """:func:`new_display_name` for a name a person gives: it also refuses the
    saved-voice shape. Every human entry point (create, rename, enroll, name,
    merge into a new name, the CLI) goes through it; system writers
    (auto-enrollment, the tutorial seed) and an undo, which restores a name
    that was already stored, do not."""
    name = new_display_name(raw)
    if is_reserved_name(name):
        raise ValueError(RESERVED_NAME_TEXT)
    return name


def active_speaker_clause() -> ColumnElement[bool]:
    """SQL predicate for a curatable, matchable roster identity."""
    return and_(Speaker.merged_into_id.is_(None), Speaker.deleted_at.is_(None))


def is_active(speaker: Speaker) -> bool:
    return speaker.merged_into_id is None and speaker.deleted_at is None


def active_speakers(session: Session) -> list[Speaker]:
    """Active roster identities, display-name order — dropdowns and matching."""
    return list(
        session.execute(
            select(Speaker).where(active_speaker_clause()).order_by(Speaker.display_name)
        ).scalars()
    )


def create_speaker(session: Session, raw_name: str) -> Speaker:
    """Create a bare roster entry with just a display name (no embeddings)."""
    try:
        name = new_person_name(raw_name)
    except ValueError as exc:
        raise RosterError(str(exc)) from exc
    owner = session.execute(
        select(Speaker).where(Speaker.display_name == name)
    ).scalar_one_or_none()
    if owner is not None:
        raise RosterConflictError(describe_name_owner(owner))
    speaker = Speaker(display_name=name)
    try:
        with session.begin_nested():
            session.add(speaker)
    except IntegrityError as exc:
        raise RosterConflictError(
            f"A speaker called {name} already exists. Choose another name."
        ) from exc
    return speaker


def describe_name_owner(owner: Speaker) -> str:
    """Operator guidance when a name is taken: what owns it and what to do.

    Names are globally unique across every lifecycle state — the fix is always
    restore or merge, never re-creating the identity.
    """
    name = owner.display_name
    if owner.deleted_at is not None:
        return (
            f"{name} is archived. Restore them on the Speakers page if this is them, "
            "or choose another name."
        )
    if owner.merged_into_id is not None:
        target = merge_target(owner)
        if target is not None:
            return (
                f"{name} was merged into {target.display_name}. Choose "
                f"{target.display_name} instead, or choose another name."
            )
        return (
            f"{name} was merged into another person. Choose that person instead, "
            "or choose another name."
        )
    return f"A speaker called {name} already exists. Choose another name."


def describe_saved_voice(speaker: Speaker) -> str:
    """Why a voice saved as an unnamed placeholder ("Voice 3") can't be named.

    The placeholder itself was archived or merged, so the name is not taken:
    the voice's own saved identity is out of reach (#880 delta D5).
    """
    name = speaker.display_name
    if speaker.merged_into_id is not None:
        target = merge_target(speaker)
        if target is not None:
            return (
                f"This voice was saved as {name}, which was merged into "
                f"{target.display_name}. Choose {target.display_name} for this voice instead."
            )
        return (
            f"This voice was saved as {name}, which was merged into another person. "
            "Choose that person for this voice instead."
        )
    return (
        f"This voice was saved as {name}, which is archived. Restore {name} on the "
        "Speakers page, then name this voice."
    )


def merge_target(speaker: Speaker) -> Speaker | None:
    """The active person a merged speaker went into, when its session can say.

    Merges repoint older tombstones at the new target, so one hop is enough.
    """
    session = object_session(speaker)
    if session is None or speaker.merged_into_id is None:
        return None
    target = session.get(Speaker, speaker.merged_into_id)
    return target if target is not None and is_active(target) else None


def searchable_speakers(session: Session) -> list[Speaker]:
    """Canonical identities for the runs search facet: active, then archived.

    Archived speakers stay listed (the UI marks them) because their human
    decisions remain effective — hiding them would make those runs
    undiscoverable. Merge tombstones are excluded; their history is found
    through the canonical target via ``alias_ids``.
    """
    return list(
        session.execute(
            select(Speaker)
            .where(Speaker.merged_into_id.is_(None))
            .order_by(Speaker.deleted_at.is_not(None), Speaker.display_name)
        ).scalars()
    )


def merge_map(session: Session) -> dict[uuid.UUID, uuid.UUID]:
    """Every tombstone's target, for read-time canonicalization."""
    return {
        source: target
        for source, target in session.execute(
            select(Speaker.id, Speaker.merged_into_id).where(
                Speaker.merged_into_id.is_not(None)
            )
        )
        if target is not None  # guaranteed by the WHERE; narrows the type
    }


def canonicalize(
    speaker_id: uuid.UUID, mapping: dict[uuid.UUID, uuid.UUID]
) -> uuid.UUID:
    """Follow merge tombstones to the canonical identity.

    Writes keep chains at depth 1, but readers follow arbitrary chains
    defensively — historical rows and future migrations make a one-hop
    assumption fragile. A cycle is corrupt data: fail loudly, never
    misattribute silently.
    """
    current = speaker_id
    visited = {current}
    while current in mapping:
        current = mapping[current]
        if current in visited:
            raise RosterError(f"speaker merge chain contains a cycle at {current}")
        visited.add(current)
    return current


def alias_ids(session: Session, speaker_id: uuid.UUID) -> set[uuid.UUID]:
    """Every id whose merge chain lands on ``speaker_id``'s canonical identity.

    The inverse of ``canonicalize``, for SQL predicates that compare stored
    ``speaker_id`` columns against a search target: historical ledger rows
    keep the merged source's id (canonicalization is presentation, never a
    rewrite), so "attributed to X" must match X plus every tombstone that
    canonicalizes into X — chain-safe, like the reader side. The input is
    itself canonicalized first, so a stale reference to a since-merged
    speaker resolves to the same set as its target.
    """
    mapping = merge_map(session)
    target = canonicalize(speaker_id, mapping)
    return {target} | {
        source for source in mapping if canonicalize(source, mapping) == target
    }


@dataclass(frozen=True)
class EmbeddingInfo:
    """One enrollment centroid with its provenance, for the roster page."""

    id: uuid.UUID
    embedding_space: str
    created_at: datetime
    source_pipeline_run_id: uuid.UUID | None
    source_diarization_label: str | None
    # Loaded only for ACTIVE speakers (voiceprint rendering); None on tombstones
    # and archived entries, whose vectors the page never shows.
    vector: tuple[float, ...] | None


@dataclass(frozen=True)
class RosterEntry:
    speaker: Speaker
    embeddings: tuple[EmbeddingInfo, ...]
    assignment_count: int
    last_seen_at: datetime | None
    # Set on tombstones: the display name of the merge target.
    merged_into_name: str | None


@dataclass(frozen=True)
class RosterOverview:
    active: tuple[RosterEntry, ...]
    inactive: tuple[RosterEntry, ...]


def roster_overview(session: Session) -> RosterOverview:
    """Everything the roster page shows, active first, in display-name order."""
    speakers = list(
        session.execute(select(Speaker).order_by(Speaker.display_name)).scalars()
    )
    by_id = {s.id: s for s in speakers}

    # Vectors are heavy (192 floats each) and only the active entries' voiceprints
    # consume them — fetch provenance for everyone, vectors for active speakers only.
    vectors: dict[uuid.UUID, tuple[float, ...]] = {
        embedding_id: tuple(float(v) for v in embedding)
        for embedding_id, embedding in session.execute(
            select(SpeakerEmbedding.id, SpeakerEmbedding.embedding)
            .join(Speaker, Speaker.id == SpeakerEmbedding.speaker_id)
            .where(active_speaker_clause())
        )
    }
    embeddings: dict[uuid.UUID, list[EmbeddingInfo]] = {}
    # Voiceprints whose source recording is shown (or that have no source
    # run): only these date "last seen", so a recording in the trash adds
    # nothing to it (#903). The voiceprint itself still lists and matches.
    seen_from: set[uuid.UUID] = set()
    for row in session.execute(
        select(
            SpeakerEmbedding.id,
            SpeakerEmbedding.speaker_id,
            SpeakerEmbedding.embedding_space,
            SpeakerEmbedding.created_at,
            SpeakerEmbedding.source_pipeline_run_id,
            SpeakerEmbedding.source_diarization_label,
            or_(MediaItem.id.is_(None), media_shown(MediaItem)).label("shown"),
        )
        .outerjoin(PipelineRun, PipelineRun.id == SpeakerEmbedding.source_pipeline_run_id)
        .outerjoin(MediaItem, MediaItem.id == PipelineRun.media_item_id)
        .order_by(SpeakerEmbedding.created_at)
    ):
        if row.shown:
            seen_from.add(row.id)
        embeddings.setdefault(row.speaker_id, []).append(
            EmbeddingInfo(
                id=row.id,
                embedding_space=row.embedding_space,
                created_at=row.created_at,
                source_pipeline_run_id=row.source_pipeline_run_id,
                source_diarization_label=row.source_diarization_label,
                vector=vectors.get(row.id),
            )
        )

    # Machine proposals on shown recordings only: a recording in the trash
    # (or purged) adds nothing to the count or "last seen" (#903).
    assignment_stats = {
        speaker_id: (int(count), last_seen)
        for speaker_id, count, last_seen in session.execute(
            select(
                SpeakerAssignment.speaker_id,
                func.count(),
                func.max(SpeakerAssignment.created_at),
            )
            .join(PipelineRun, PipelineRun.id == SpeakerAssignment.pipeline_run_id)
            .where(SpeakerAssignment.speaker_id.is_not(None), run_media_shown(PipelineRun))
            .group_by(SpeakerAssignment.speaker_id)
        )
    }

    active: list[RosterEntry] = []
    inactive: list[RosterEntry] = []
    for speaker in speakers:
        count, assignment_seen = assignment_stats.get(speaker.id, (0, None))
        own_embeddings = tuple(embeddings.get(speaker.id, ()))
        seen_candidates = [assignment_seen] + [
            e.created_at for e in own_embeddings if e.id in seen_from
        ]
        seen = [t for t in seen_candidates if t is not None]
        target = by_id.get(speaker.merged_into_id) if speaker.merged_into_id else None
        entry = RosterEntry(
            speaker=speaker,
            embeddings=own_embeddings,
            assignment_count=count,
            last_seen_at=max(seen) if seen else None,
            merged_into_name=target.display_name if target else None,
        )
        (active if is_active(speaker) else inactive).append(entry)
    return RosterOverview(active=tuple(active), inactive=tuple(inactive))


def lock_existing_speakers(
    session: Session, speaker_ids: set[uuid.UUID] | frozenset[uuid.UUID]
) -> set[uuid.UUID]:
    """``FOR KEY SHARE`` on each speaker row a writer is about to reference,
    in id order; returns the ids that still exist.

    For writers that record a speaker id from an earlier roster snapshot
    (match diagnostics, auto-enroll evidence). The lock waits for a concurrent
    ``speakers.deletion.delete_speaker`` (which holds the row ``FOR UPDATE``),
    and a speaker it deleted comes back missing, so the caller skips it
    instead of failing on the foreign key. Take it before touching any child
    row (speaker locks first, child rows second, as the delete and the merge
    do); the matcher's stage does so in ``matching.replace_run_proposals``,
    and this call is then a no-op re-lock. Id order keeps two such writers
    from deadlocking with each other.
    """
    if not speaker_ids:
        return set()
    return set(
        session.execute(
            select(Speaker.id)
            .where(Speaker.id.in_(speaker_ids))
            .order_by(Speaker.id)
            .with_for_update(key_share=True)
        ).scalars()
    )


def _require_speaker(
    session: Session, speaker_id: uuid.UUID, *, for_update: bool = False
) -> Speaker:
    """Fetch a speaker or raise. ``for_update`` takes the row lock every
    lifecycle mutation must hold, so archive/restore/embedding-delete serialize
    with merge (which locks the same rows) instead of racing the not-merged-
    and-deleted CHECK into an IntegrityError 500."""
    if for_update:
        session.execute(
            select(Speaker.id).where(Speaker.id == speaker_id).with_for_update()
        )
    # populate_existing: a speaker this session loaded before the lock (a
    # route's own check, say) is re-read, so a merge or archive another
    # transaction committed while we waited is seen, not the cached row.
    session.flush()  # pending changes first: populate_existing would overwrite them
    speaker = session.get(Speaker, speaker_id, populate_existing=True)
    if speaker is None:
        raise RosterNotFoundError("speaker not found")
    return speaker


def rename_speaker(session: Session, speaker_id: uuid.UUID, new_name: str) -> Speaker:
    """Rename an active speaker. Pure metadata — decisions store ids, never
    names, so historical attribution re-renders under the new name."""
    speaker = _require_speaker(session, speaker_id, for_update=True)
    if not is_active(speaker):
        raise RosterError("An archived or merged speaker can't be renamed.")
    try:
        name = new_display_name(new_name)
    except ValueError as exc:
        raise RosterError(str(exc)) from exc
    if name == speaker.display_name:
        return speaker

    owner = session.execute(
        select(Speaker).where(Speaker.display_name == name, Speaker.id != speaker.id)
    ).scalar_one_or_none()
    if owner is not None:
        raise RosterConflictError(describe_name_owner(owner))
    try:
        # Savepoint: the pre-check races a concurrent write; the unique index
        # decides and the loser gets the same operator-visible conflict.
        with session.begin_nested():
            speaker.display_name = name
    except IntegrityError as exc:
        raise RosterConflictError(
            f"A speaker called {name} already exists. Choose another name."
        ) from exc
    return speaker


@dataclass(frozen=True)
class MergeResult:
    source_id: uuid.UUID
    target_id: uuid.UUID
    embeddings_moved: int
    assignments_moved: int
    aliases_collapsed: int
    already_merged: bool


def merge_speakers(
    session: Session,
    source_id: uuid.UUID,
    target_id: uuid.UUID,
    *,
    runs_locked: frozenset[uuid.UUID] | None = None,
) -> MergeResult:
    """Merge the source identity into the target ("these were always the same
    person"): embeddings and machine assignments move; the ledger is untouched;
    the source stays as a tombstone that readers canonicalize through.

    The runs grounded to the source are locked before the speakers
    (*runs_locked* when the caller took them before its own speaker locks)
    and their ``rematch_seq`` moves with the assignments (#935)."""
    if source_id == target_id:
        raise RosterError("A speaker can't be merged into itself.")
    if runs_locked is None:
        runs_locked = lock_grounded_runs(session, [source_id])

    # Deterministic lock order so two concurrent merges can't deadlock.
    for lock_id in sorted((source_id, target_id)):
        session.execute(
            select(Speaker.id).where(Speaker.id == lock_id).with_for_update()
        )
    source = _require_speaker(session, source_id)
    target = _require_speaker(session, target_id)

    if source.merged_into_id is not None:
        # Replay of a completed merge is success; merged elsewhere is a stale form.
        if canonicalize(source_id, merge_map(session)) == target_id:
            return MergeResult(
                source_id=source_id,
                target_id=target_id,
                embeddings_moved=0,
                assignments_moved=0,
                aliases_collapsed=0,
                already_merged=True,
            )
        raise RosterConflictError(
            f"{source.display_name} was already merged into another speaker."
        )
    if source.deleted_at is not None:
        raise RosterError(
            f"{source.display_name} is archived. Restore them before merging."
        )
    if not is_active(target):
        raise RosterConflictError(
            f"{target.display_name} was archived or merged meanwhile. Reload the page"
            " and try again."
        )

    embeddings_moved = cast(CursorResult[Any], session.execute(
        update(SpeakerEmbedding)
        .where(SpeakerEmbedding.speaker_id == source_id)
        .values(speaker_id=target_id)
    )).rowcount
    _lock_late_runs(session, [source_id], runs_locked)
    moved_runs = list(
        session.scalars(
            update(SpeakerAssignment)
            .where(SpeakerAssignment.speaker_id == source_id)
            .values(speaker_id=target_id)
            .returning(SpeakerAssignment.pipeline_run_id)
        )
    )
    assignments_moved = len(moved_runs)
    _bump_runs(session, moved_runs)
    # Profile rows follow the identity (issue #159): repoint each source field
    # to the target unless the target already holds that field — target wins a
    # conflict (the losing source value stays recoverable from the immutable
    # enrichment tables + decision trail), and the (speaker, field) UNIQUE
    # stays satisfied. Same transaction, same speaker locks as the merge.
    target_fields = set(
        session.execute(
            select(SpeakerProfile.field).where(SpeakerProfile.speaker_id == target_id)
        ).scalars()
    )
    for profile_row in session.execute(
        select(SpeakerProfile).where(SpeakerProfile.speaker_id == source_id)
    ).scalars():
        if profile_row.field in target_fields:
            session.delete(profile_row)
        else:
            profile_row.speaker_id = target_id
    now = datetime.now(tz=UTC)
    # Collapse existing aliases of the source so chains stay depth 1.
    aliases_collapsed = cast(CursorResult[Any], session.execute(
        update(Speaker)
        .where(Speaker.merged_into_id == source_id)
        .values(merged_into_id=target_id)
    )).rowcount
    source.merged_into_id = target_id
    source.merged_at = now
    session.flush()
    logger.info(
        "merged speaker %s (%r) into %s (%r): %d embeddings, %d assignments, %d aliases",
        source_id,
        source.display_name,
        target_id,
        target.display_name,
        embeddings_moved,
        assignments_moved,
        aliases_collapsed,
    )
    return MergeResult(
        source_id=source_id,
        target_id=target_id,
        embeddings_moved=embeddings_moved,
        assignments_moved=assignments_moved,
        aliases_collapsed=aliases_collapsed,
        already_merged=False,
    )


def lock_grounded_runs(
    session: Session, speaker_ids: Collection[uuid.UUID], *, nowait: bool = False
) -> frozenset[uuid.UUID]:
    """Lock, in id order, the runs holding a cosine assignment to any of
    *speaker_ids*, and return them. Call it before the first lock on those
    speakers: the lock order in :mod:`voxint.speakers.propagation` puts run
    rows before speaker rows, and a write that moves or deletes assignments
    bumps those runs' ``rematch_seq`` (#935). *nowait* raises
    ``lock_not_available`` instead of waiting, for a caller that already
    holds another run and must never wait."""
    runs = select(SpeakerAssignment.pipeline_run_id).where(
        SpeakerAssignment.speaker_id.in_(list(speaker_ids))
    )
    return frozenset(
        session.scalars(
            select(PipelineRun.id)
            .where(PipelineRun.id.in_(runs))
            .order_by(PipelineRun.id)
            .with_for_update(nowait=nowait)
        )
    )


def _lock_late_runs(
    session: Session, speaker_ids: Collection[uuid.UUID], locked: frozenset[uuid.UUID]
) -> None:
    """Under the speakers' locks: a run that gained an assignment to them
    after :func:`lock_grounded_runs` is locked without waiting, since
    waiting for a run while holding a speaker would invert the lock order.
    Held elsewhere, the write is refused with :class:`RosterBusyError`; the
    caller rolls back and nothing changes."""
    late = sorted(
        set(
            session.scalars(
                select(SpeakerAssignment.pipeline_run_id)
                .where(SpeakerAssignment.speaker_id.in_(list(speaker_ids)))
                .distinct()
            )
        )
        - locked
    )
    if not late:
        return
    try:
        with session.begin_nested():
            session.execute(
                select(PipelineRun.id)
                .where(PipelineRun.id.in_(late))
                .order_by(PipelineRun.id)
                .with_for_update(nowait=True)
            ).all()
    except OperationalError as exc:
        if getattr(exc.orig, "sqlstate", None) == "55P03":
            raise RosterBusyError(
                "Another change to this person's recordings was saving. Nothing was"
                " changed. Try again."
            ) from exc
        raise


def _bump_runs(session: Session, run_ids: Collection[uuid.UUID]) -> None:
    """Move ``rematch_seq`` on runs whose labels a roster write changed, so
    an open editor adopts them (#935). ``updated_at`` keeps its value, as the
    propagation stamp does."""
    if run_ids:
        session.execute(
            update(PipelineRun)
            .where(PipelineRun.id.in_(set(run_ids)))
            .values(rematch_seq=PipelineRun.rematch_seq + 1, updated_at=PipelineRun.updated_at)
            .execution_options(synchronize_session=False)
        )


def _delete_assignments(
    session: Session, speaker_id: uuid.UUID, reason: str, locked: frozenset[uuid.UUID]
) -> int:
    """Delete a speaker's cosine assignments and tell speaker propagation,
    which re-derives them: the counting samples may not move (a sample that
    did not count, or an archive undone by a restore before the next tick).

    The caller holds the speaker and the runs in *locked*
    (:func:`lock_grounded_runs`). Each run that lost an assignment has its
    labels changed under any open editor, so its ``rematch_seq`` moves in
    this transaction."""
    from voxint.speakers.propagation import note_roster_event

    _lock_late_runs(session, [speaker_id], locked)
    run_ids = list(
        session.scalars(
            delete(SpeakerAssignment)
            .where(SpeakerAssignment.speaker_id == speaker_id)
            .returning(SpeakerAssignment.pipeline_run_id)
        )
    )
    _bump_runs(session, run_ids)
    note_roster_event(session, reason)
    return len(run_ids)


def archive_speaker(
    session: Session,
    speaker_id: uuid.UUID,
    *,
    runs_locked: frozenset[uuid.UUID] | None = None,
) -> int:
    """Reversibly archive a speaker and delete its cosine assignments (stale
    machine grounding must not survive). Returns assignments deleted.

    *runs_locked*: the caller already holds the speaker, having locked its
    grounded runs first (:func:`lock_grounded_runs`). Otherwise they are
    locked here, before the speaker."""
    if runs_locked is None:
        runs_locked = lock_grounded_runs(session, [speaker_id])
    speaker = _require_speaker(session, speaker_id, for_update=True)
    if speaker.merged_into_id is not None:
        raise RosterError(
            "This speaker was merged into another one, so there is nothing to archive."
        )
    if speaker.deleted_at is not None:
        return 0  # replayed archive — already done
    speaker.deleted_at = datetime.now(tz=UTC)
    deleted = _delete_assignments(session, speaker_id, "speaker_archived", runs_locked)
    session.flush()
    logger.info(
        "archived speaker %s (%r): deleted %d machine assignments",
        speaker_id,
        speaker.display_name,
        deleted,
    )
    return deleted


def restore_speaker(session: Session, speaker_id: uuid.UUID) -> Speaker:
    """Reverse an archive. Deleted machine assignments are NOT resurrected —
    matching re-proposes on future runs."""
    speaker = _require_speaker(session, speaker_id, for_update=True)
    if speaker.merged_into_id is not None:
        raise RosterError(
            "This speaker was merged into another one, so it can't be restored. Its"
            " recordings and voice samples belong to that speaker now."
        )
    if speaker.deleted_at is None:
        return speaker  # replayed restore — already active
    speaker.deleted_at = None
    from voxint.speakers.propagation import note_roster_event

    note_roster_event(session, "speaker_restored")
    session.flush()
    return speaker


@dataclass(frozen=True)
class EmbeddingRemoval:
    embedding_id: uuid.UUID
    speaker_id: uuid.UUID
    embedding_space: str
    assignments_deleted: int
    remaining_in_space: int


def delete_embedding(
    session: Session,
    speaker_id: uuid.UUID,
    embedding_id: uuid.UUID,
    *,
    runs_locked: frozenset[uuid.UUID] | None = None,
) -> EmbeddingRemoval:
    """Remove one bad enrollment centroid.

    Safe to hard-delete: the ledger decision that minted it survives (append
    only), the raw turn vectors survive in ``diarization_turns``, and a replayed
    enrollment POST returns at the idempotency check before ever re-minting.
    All of the speaker's cosine assignments are deleted with it — they may have
    been grounded through this centroid and carry no lineage to prove otherwise.
    *runs_locked* as for :func:`archive_speaker`.
    """
    if runs_locked is None:
        runs_locked = lock_grounded_runs(session, [speaker_id])
    speaker = _require_speaker(session, speaker_id, for_update=True)
    embedding = session.get(SpeakerEmbedding, embedding_id)
    if embedding is None or embedding.speaker_id != speaker_id:
        raise RosterNotFoundError("embedding not found for this speaker")

    space = embedding.embedding_space
    provenance = (
        embedding.source_pipeline_run_id,
        embedding.source_diarization_label,
        embedding.source_adjudication_decision_id,
    )
    session.delete(embedding)
    assignments_deleted = _delete_assignments(
        session, speaker_id, "sample_removed", runs_locked
    )
    session.flush()
    remaining = int(session.execute(
        select(func.count())
        .select_from(SpeakerEmbedding)
        .where(
            SpeakerEmbedding.speaker_id == speaker_id,
            SpeakerEmbedding.embedding_space == space,
        )
    ).scalar_one())
    logger.info(
        "removed embedding %s of speaker %s (%r) in space %s"
        " (source run=%s label=%r decision=%s): deleted %d assignments, %d left in space",
        embedding_id,
        speaker_id,
        speaker.display_name,
        space,
        *provenance,
        assignments_deleted,
        remaining,
    )
    return EmbeddingRemoval(
        embedding_id=embedding_id,
        speaker_id=speaker_id,
        embedding_space=space,
        assignments_deleted=assignments_deleted,
        remaining_in_space=remaining,
    )


def voiceprint_bars(
    entries: tuple[EmbeddingInfo, ...] | list[EmbeddingInfo], bars: int = 48
) -> list[float] | None:
    """Deterministic bar heights (0..1) derived from a speaker's centroid.

    Presentation, not comparison — but the one-space rule still applies: a
    speaker enrolled in several spaces gets its strip from the space with the
    most embeddings (ties break lexicographically), never from a cross-space
    mean, so "same voice → same strip" holds within the chosen space.
    Entries without a loaded vector (inactive speakers) are ignored.
    """
    with_vectors = [e for e in entries if e.vector is not None]
    if not with_vectors:
        return None
    by_space: dict[str, list[EmbeddingInfo]] = {}
    for entry in with_vectors:
        by_space.setdefault(entry.embedding_space, []).append(entry)
    chosen = min(by_space, key=lambda space: (-len(by_space[space]), space))
    vectors = np.asarray([e.vector for e in by_space[chosen]], dtype=np.float64)
    mean = vectors.mean(axis=0)
    norm = float(np.linalg.norm(mean))
    if norm > 0.0:
        mean = mean / norm
    heights = np.asarray([float(np.abs(c).mean()) for c in np.array_split(mean, bars)])
    peak = float(heights.max())
    if peak <= 0.0:
        return [0.0] * bars
    return [float(h / peak) for h in heights]
