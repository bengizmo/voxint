"""In-recording "same voice?" suggestions (speaker-matching plan, slice 9).

Diarization sometimes splits one person into two labels in the same
recording. Inside one recording, different people's label centroids almost
never come close (on AMI none passed cosine 0.56), so a pair at or above the
matching floor is offered to the operator as one voice. Nothing is written:
the suggestion is computed fresh for every labels response, so a ruling, an
undo or a restart can never leave a stale one behind.
"""

from __future__ import annotations

import itertools
import uuid
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from voxint.adjudication.resolver import Resolution
from voxint.db.models import Speaker
from voxint.speakers.matching import MatchingGates, label_centroid
from voxint.speakers.roster import active_speaker_clause

if TYPE_CHECKING:
    from voxint.adjudication.resolver import LabelState
    from voxint.adjudication.voice_names import VoiceNames

# A human said these are not someone to match: never pair them.
_NOT_PAIRABLE = frozenset({Resolution.HUMAN_EXCLUDE, Resolution.HUMAN_UNKNOWN})


class PairableLabel(Protocol):
    @property
    def label(self) -> str: ...
    @property
    def resolution(self) -> Resolution: ...
    @property
    def speaker_id(self) -> uuid.UUID | None: ...
    @property
    def total_seconds(self) -> float: ...


@dataclass(frozen=True)
class SameVoice:
    """The voice in this recording that a label sounds like.

    ``speaker_id`` is who that voice already is, so the label can be given to
    them in one step; None when the partner is not settled either."""

    partner: str
    speaker_id: uuid.UUID | None
    similarity: float


def label_centroids(
    by_label: Mapping[str, tuple[str, list[tuple[np.ndarray, float]]]],
    gates: MatchingGates,
) -> dict[str, tuple[str, np.ndarray]]:
    """Each label's matching centroid with its embedding space, for labels
    with enough clean speech to be matched at all (the matching floor: a
    one-turn fragment can sound like anyone)."""
    out: dict[str, tuple[str, np.ndarray]] = {}
    for label, (space, entries) in by_label.items():
        if len(entries) < gates.min_turns or sum(u for _, u in entries) < gates.min_seconds:
            continue
        centroid = label_centroid(entries, gates.turn_weight_cap_seconds)
        if centroid is not None:
            out[label] = (space, centroid)
    return out


def same_voice_suggestions(
    centroids: Mapping[str, tuple[str, np.ndarray]],
    states: Iterable[PairableLabel],
    threshold: float,
    active_speakers: frozenset[uuid.UUID] | None = None,
) -> dict[str, SameVoice]:
    """For each unsettled label, the most similar other voice at or above
    *threshold*, if any.

    A partner whose speaker is not in *active_speakers* (archived since) is
    still named, but offers no one to give the label to.

    Only an unresolved label gets a suggestion: a settled one already has
    someone. When both labels of a pair are unresolved, the one with less
    speech carries it, so the operator sees it once."""
    by_label = {s.label: s for s in states}
    best: dict[str, SameVoice] = {}

    def offer(owner: str, partner: str, similarity: float) -> None:
        # Highest similarity wins; a tie goes to the first label by name.
        current = best.get(owner)
        if current is None or (-similarity, partner) < (-current.similarity, current.partner):
            speaker = by_label[partner].speaker_id
            if active_speakers is not None and speaker not in active_speakers:
                speaker = None
            best[owner] = SameVoice(partner, speaker, similarity)

    labels = sorted(label for label in centroids if label in by_label)
    for a, b in itertools.combinations(labels, 2):
        space_a, vec_a = centroids[a]
        space_b, vec_b = centroids[b]
        if space_a != space_b:
            continue
        sa, sb = by_label[a], by_label[b]
        if sa.resolution in _NOT_PAIRABLE or sb.resolution in _NOT_PAIRABLE:
            continue
        a_open = sa.resolution is Resolution.UNRESOLVED
        b_open = sb.resolution is Resolution.UNRESOLVED
        if not (a_open or b_open):
            continue
        similarity = float(vec_a @ vec_b)
        if similarity < threshold:
            continue
        if a_open and b_open:
            # The voice with less speech carries it; ties go to the later label.
            owner, partner = (a, b) if (sa.total_seconds, b) < (sb.total_seconds, a) else (b, a)
            offer(owner, partner, similarity)
        elif a_open:
            offer(a, b, similarity)
        else:
            offer(b, a, similarity)
    return best


def same_voice_shapes(
    session: Session,
    states: list[LabelState],
    names: VoiceNames,
    eligible: Mapping[str, tuple[str, list[tuple[np.ndarray, float]]]],
    gates: MatchingGates,
) -> dict[str, dict[str, Any]]:
    """Each unsettled label's "same voice?" partner, in the island's shape
    (``sameVoiceAs``). *eligible* is the run's ``eligible_label_vectors``."""
    by_label = {s.label: s for s in states}
    ids = {s.speaker_id for s in states if s.speaker_id is not None}
    active = frozenset(
        session.scalars(select(Speaker.id).where(Speaker.id.in_(ids), active_speaker_clause()))
    ) if ids else frozenset()
    found = same_voice_suggestions(
        label_centroids(eligible, gates), states, gates.min_cosine, active
    )
    return {
        label: {
            "label": hit.partner,
            "displayName": names.label(by_label[hit.partner], hit.partner),
            "speakerId": str(hit.speaker_id) if hit.speaker_id else None,
            "similarity": round(hit.similarity, 3),
        }
        for label, hit in found.items()
    }
