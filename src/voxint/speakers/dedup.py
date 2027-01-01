"""Merge-direction planning for probable duplicate speakers."""

from __future__ import annotations

import uuid
from collections.abc import Sequence, Set
from dataclasses import dataclass
from typing import Literal

from sqlalchemy import select
from sqlalchemy.orm import Session

from voxint.db.models import Speaker
from voxint.speakers.matching import DuplicatePair
from voxint.speakers.roster import RosterError

SkipReason = Literal["ambiguous_direction", "overlaps_prior"]


@dataclass(frozen=True, slots=True)
class PlannedMerge:
    source_id: uuid.UUID
    target_id: uuid.UUID
    pair: DuplicatePair


@dataclass(frozen=True, slots=True)
class SkippedPair:
    pair: DuplicatePair
    reason: SkipReason


@dataclass(frozen=True, slots=True)
class MergePlanResult:
    merges: tuple[PlannedMerge, ...]
    skipped: tuple[SkippedPair, ...]


def plan_dedup_merges(
    pairs: Sequence[DuplicatePair],
    placeholder_ids: Set[uuid.UUID],
    merge_threshold: float,
) -> MergePlanResult:
    """Build a safe merge plan from duplicate pairs.

    Pure function: no DB access, no side effects.  Pairs are processed in
    descending similarity order (UUID tie-breaker for determinism).  A pair
    is planned only when exactly one speaker is an unnamed placeholder
    (``placeholder_ids``: the stored ``speakers.is_placeholder``, never the
    name shape); the placeholder becomes the merge source.  If either
    speaker already appears in a prior planned merge the pair is skipped
    (disjoint-pair safety).
    """
    planned: list[PlannedMerge] = []
    skipped: list[SkippedPair] = []
    seen: set[uuid.UUID] = set()

    sorted_pairs = sorted(
        pairs,
        key=lambda p: (-p.similarity, p.speaker_a_id, p.speaker_b_id),
    )

    for pair in sorted_pairs:
        if pair.similarity < merge_threshold:
            continue

        a_placeholder = pair.speaker_a_id in placeholder_ids
        b_placeholder = pair.speaker_b_id in placeholder_ids

        if a_placeholder == b_placeholder:
            skipped.append(SkippedPair(pair, "ambiguous_direction"))
            continue

        if pair.speaker_a_id in seen or pair.speaker_b_id in seen:
            skipped.append(SkippedPair(pair, "overlaps_prior"))
            continue

        if a_placeholder:
            source_id, target_id = pair.speaker_a_id, pair.speaker_b_id
        else:
            source_id, target_id = pair.speaker_b_id, pair.speaker_a_id

        planned.append(PlannedMerge(source_id, target_id, pair))
        seen.update((source_id, target_id))

    return MergePlanResult(tuple(planned), tuple(skipped))


def lock_merge_direction(session: Session, merge: PlannedMerge) -> None:
    """Lock both speakers (id order, as :func:`roster.merge_speakers` does) and
    check the plan's direction still holds: the source is still an unnamed
    placeholder and the target is not. Raises :class:`RosterError` when a
    naming or undo changed either since the plan was read."""
    rows = session.execute(
        select(Speaker.id, Speaker.is_placeholder)
        .where(Speaker.id.in_((merge.source_id, merge.target_id)))
        .order_by(Speaker.id)
        .with_for_update()
    ).all()
    flags = {speaker_id: flag for speaker_id, flag in rows}
    if flags.get(merge.source_id) is not True or flags.get(merge.target_id) is not False:
        raise RosterError("a speaker in this merge changed since the plan was made")
