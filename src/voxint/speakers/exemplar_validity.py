"""Which stored voiceprint samples still count toward matching.

A ``SpeakerEmbedding`` row is the centroid of one diarization label of one run,
stored under the speaker that label was ruled to when it was written. The
ledger can move on afterwards: the operator reassigns, excludes or clears the
label, undoes the ruling, merges people, or moves the recording to the trash.
Matching must follow the ledger, so validity is decided here at read time from
the effective ruling rather than by deleting rows at each correction (which
could not be undone and would need every correction path to remember it).

A sample counts when it has no source run (a tutorial seed), or when all of:

- its source recording is shown (not in the trash, not purged);
- the effective label ruling of (source run, source label) is an ASSIGN or an
  AUTO_ENROLL whose speaker, followed through merge tombstones, is the
  sample's own speaker;
- when that ruling is an AUTO_ENROLL, it either created the speaker (a new
  "Voice N") or linked to an existing one on grounded-tier evidence. A link
  below the grounded tier is a proposal waiting for the operator's confirm: it
  shows under the person's name but only teaches their voiceprint once a person
  confirms it (an ASSIGN).

One exception keeps an unnamed "Voice N" on the roster: when a restart voided
the ruling that created it and it has no other counting sample, its
proposal-tier links count, so the restarted recording's next pass links back to
it instead of creating a duplicate. Nothing else revives links: not a person
reassigning or excluding the creating voice, not a deleted sample, not the
trash (restoring the recording brings its sample back), and never for a named
person.

A sample with a source run but no label counts unless the recording is in the
trash (no production writer stores one; older rows and tools may).

At most one sample counts per (source run, source label, speaker): the newest,
so a confirm on top of an auto-link does not count one recording twice.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import datetime

from sqlalchemy import func, select
from sqlalchemy.orm import Session, aliased

from voxint.adjudication.ledger import RESTART_VOID_KEY_PREFIX
from voxint.adjudication.resolver import effective_label_ruling
from voxint.adjudication.review_scope import media_shown
from voxint.db.models import (
    AdjudicationDecision,
    AutoEnrollEvidence,
    Decision,
    MediaItem,
    PipelineRun,
    Speaker,
)
from voxint.speakers.matching import MatchingGates
from voxint.speakers.roster import canonicalize, merge_map

# Mirrors auto_enroll.AE_DECISION_*: importing them would make this module
# depend on the auto-enroll pass, which itself reads the roster through here.
_EVIDENCE_LINKED = "linked"
_EVIDENCE_CREATED = "created"


@dataclass(frozen=True)
class SampleSource:
    """The provenance of one stored sample, as ``roster_centroids`` reads it."""

    embedding_id: uuid.UUID
    speaker_id: uuid.UUID
    run_id: uuid.UUID | None
    label: str | None
    created_at: datetime


@dataclass(frozen=True)
class _Ruling:
    decision: str
    speaker_id: uuid.UUID | None
    created_at: datetime
    decision_id: uuid.UUID


@dataclass(frozen=True)
class _Evidence:
    decision: str
    similarity: float | None
    margin: float | None
    vote_agreement: float | None
    eligible_turns: int
    eligible_seconds: float
    roster_size: int | None


_Key = tuple[uuid.UUID, str, uuid.UUID]


def counting_samples(
    session: Session, samples: list[SampleSource], gates: MatchingGates
) -> set[uuid.UUID]:
    """The embedding ids among *samples* that count toward matching now.

    *samples* must hold every sample of each speaker it mentions: whether a
    placeholder falls back to its links depends on its other samples.
    """
    sourced = [s for s in samples if s.run_id is not None and s.label is not None]
    pairs = {(s.run_id, s.label) for s in sourced if s.run_id is not None and s.label is not None}
    run_ids = {s.run_id for s in samples if s.run_id is not None}
    rulings = _effective_rulings(session, pairs) if pairs else {}
    shown_runs = _shown_runs(session, run_ids) if run_ids else set()
    evidence = _link_evidence(session, pairs) if pairs else {}
    auto_rulings = [r for r in rulings.values() if r.decision == Decision.AUTO_ENROLL.value]
    auto_speakers = {r.speaker_id for r in auto_rulings if r.speaker_id is not None}
    creators = _speaker_created(session, set(auto_speakers))
    same_moment = _auto_rulings_per_moment(session, auto_speakers)
    mapping = merge_map(session)

    # No source run (a seed), or a run but no label to rule on: nothing in the
    # ledger speaks to it, so only the recording's trash state applies.
    counted: set[uuid.UUID] = {
        s.embedding_id
        for s in samples
        if s.run_id is None or (s.label is None and s.run_id in shown_runs)
    }
    trusted: dict[_Key, SampleSource] = {}
    links: dict[_Key, SampleSource] = {}
    for sample in sourced:
        assert sample.run_id is not None and sample.label is not None
        key_pair = (sample.run_id, sample.label)
        if sample.run_id not in shown_runs:
            continue
        ruling = rulings.get(key_pair)
        if ruling is None or ruling.speaker_id is None:
            continue
        if ruling.decision not in (Decision.ASSIGN.value, Decision.AUTO_ENROLL.value):
            continue
        owner = canonicalize(sample.speaker_id, mapping)
        if canonicalize(ruling.speaker_id, mapping) != owner:
            continue
        key = (sample.run_id, sample.label, owner)
        proposal = ruling.decision == Decision.AUTO_ENROLL.value and not _trusted_auto(
            ruling,
            evidence.get(key_pair),
            creators.get(ruling.speaker_id),
            same_moment.get((ruling.speaker_id, ruling.created_at), 0),
            gates,
        )
        _keep_newest(links if proposal else trusted, key, sample)
    counted.update(s.embedding_id for s in trusted.values())

    owners = {owner for _run, _label, owner in trusted} | {
        canonicalize(s.speaker_id, mapping) for s in samples if s.embedding_id in counted
    }
    orphans = {owner for _run, _label, owner in links if owner not in owners}
    if orphans:
        placeholders = _unnamed_placeholders(session, orphans) & _restart_voided_creators(
            session, orphans
        )
        counted.update(
            s.embedding_id
            for (_run, _label, owner), s in links.items()
            if owner in placeholders
        )
    return counted


def _trusted_auto(
    ruling: _Ruling,
    evidence: _Evidence | None,
    speaker_created_at: datetime | None,
    rulings_at_that_moment: int,
    gates: MatchingGates,
) -> bool:
    """Whether an AUTO_ENROLL ruling may teach its speaker's voiceprint unconfirmed.

    It may when it created the speaker, or linked on grounded-tier evidence.
    The per-label evidence row says which when it still holds the pass's
    outcome. Rows from before the evidence existed fall back to timing: a pass
    creates a speaker and its ruling in one transaction, so both carry that
    transaction's ``now()`` (the proof ``voice_names.auto_created_decisions``
    relies on). When two rulings of one pass name the speaker at that moment
    (the second label linked to the voice the first created), counted over the
    whole ledger whether still effective or not, the creator can't be told
    apart, so neither is trusted.
    """
    if evidence is not None and evidence.decision == _EVIDENCE_CREATED:
        return True
    if evidence is not None and evidence.decision == _EVIDENCE_LINKED:
        return _grounded(evidence, gates)
    return (
        speaker_created_at is not None
        and speaker_created_at == ruling.created_at
        and rulings_at_that_moment == 1
    )


def _grounded(evidence: _Evidence, gates: MatchingGates) -> bool:
    """The link's stored figures meet the grounded tier ``evaluate_run`` uses.

    With a single roster speaker there is no runner-up, so no margin; the
    auto-enroll pass then already demanded the grounded cosine.
    """
    if evidence.similarity is None or evidence.vote_agreement is None:
        return False
    if evidence.margin is None:
        margin_ok = evidence.roster_size == 1
    else:
        margin_ok = evidence.margin >= gates.grounded_min_margin
    return (
        margin_ok
        and evidence.similarity >= gates.grounded_min_cosine
        and evidence.vote_agreement >= gates.grounded_min_vote_agreement
        and evidence.eligible_turns >= gates.grounded_min_turns
        and evidence.eligible_seconds >= gates.grounded_min_seconds
    )


def _keep_newest(kept: dict[_Key, SampleSource], key: _Key, sample: SampleSource) -> None:
    """One sample per (run, label, speaker): the newest, ties broken by id."""
    current = kept.get(key)
    if current is None or (sample.created_at, sample.embedding_id) > (
        current.created_at,
        current.embedding_id,
    ):
        kept[key] = sample


def _effective_rulings(
    session: Session, pairs: set[tuple[uuid.UUID, str]]
) -> dict[tuple[uuid.UUID, str], _Ruling]:
    run_ids = {run for run, _ in pairs}
    rows = session.execute(
        select(
            AdjudicationDecision.pipeline_run_id,
            AdjudicationDecision.diarization_label,
            AdjudicationDecision.decision,
            AdjudicationDecision.speaker_id,
            AdjudicationDecision.created_at,
            AdjudicationDecision.id,
        ).where(
            AdjudicationDecision.pipeline_run_id.in_(run_ids),
            effective_label_ruling(AdjudicationDecision),
        )
    ).all()
    out: dict[tuple[uuid.UUID, str], _Ruling] = {}
    for run_id, label, decision, speaker_id, created_at, decision_id in rows:
        if label is None or (run_id, label) not in pairs:
            continue
        out[(run_id, label)] = _Ruling(decision, speaker_id, created_at, decision_id)
    return out


def _shown_runs(session: Session, run_ids: set[uuid.UUID]) -> set[uuid.UUID]:
    return set(
        session.scalars(
            select(PipelineRun.id)
            .join(MediaItem, MediaItem.id == PipelineRun.media_item_id)
            .where(PipelineRun.id.in_(run_ids), media_shown(MediaItem))
        )
    )


def _link_evidence(
    session: Session, pairs: set[tuple[uuid.UUID, str]]
) -> dict[tuple[uuid.UUID, str], _Evidence]:
    # Filter by run and match the label here: a row-value IN over thousands of
    # (run, label) pairs exceeds Postgres's expression depth limit.
    rows = session.execute(
        select(
            AutoEnrollEvidence.pipeline_run_id,
            AutoEnrollEvidence.diarization_label,
            AutoEnrollEvidence.decision,
            AutoEnrollEvidence.similarity,
            AutoEnrollEvidence.margin,
            AutoEnrollEvidence.vote_agreement,
            AutoEnrollEvidence.eligible_turns,
            AutoEnrollEvidence.eligible_seconds,
            AutoEnrollEvidence.roster_size,
        ).where(AutoEnrollEvidence.pipeline_run_id.in_({run for run, _ in pairs}))
    ).all()
    return {
        (row[0], row[1]): _Evidence(*row[2:])
        for row in rows
        if (row[0], row[1]) in pairs
    }


def _speaker_created(
    session: Session, speaker_ids: set[uuid.UUID | None]
) -> dict[uuid.UUID, datetime]:
    ids = {sid for sid in speaker_ids if sid is not None}
    if not ids:
        return {}
    rows = session.execute(select(Speaker.id, Speaker.created_at).where(Speaker.id.in_(ids)))
    return {speaker_id: created_at for speaker_id, created_at in rows}


def _auto_rulings_per_moment(
    session: Session, speaker_ids: set[uuid.UUID]
) -> dict[tuple[uuid.UUID | None, datetime], int]:
    """How many AUTO_ENROLL rulings ever named each speaker at each instant.

    Read from the whole ledger, voided or superseded rows included: a later
    ruling over the creating label must not make a same-pass link look like
    the only ruling of its pass.
    """
    if not speaker_ids:
        return {}
    rows = session.execute(
        select(
            AdjudicationDecision.speaker_id,
            AdjudicationDecision.created_at,
            func.count(),
        )
        .where(
            AdjudicationDecision.decision == Decision.AUTO_ENROLL.value,
            AdjudicationDecision.speaker_id.in_(speaker_ids),
        )
        .group_by(AdjudicationDecision.speaker_id, AdjudicationDecision.created_at)
    )
    return {(speaker_id, created_at): count for speaker_id, created_at, count in rows}


def _restart_voided_creators(
    session: Session, speaker_ids: set[uuid.UUID]
) -> frozenset[uuid.UUID]:
    """Speakers whose creating AUTO_ENROLL ruling was still in force when a
    restart voided it.

    A restart voids every live ruling of the run, superseded ones included, so
    the creating ruling must not have been overtaken first: a person who had
    already reassigned, excluded or confirmed the label made a choice the
    restart does not undo, and the placeholder's links stay unvetted.
    """
    revoke = aliased(AdjudicationDecision)
    newer = aliased(AdjudicationDecision)
    overtaken = (
        select(newer.id)
        .where(
            newer.pipeline_run_id == AdjudicationDecision.pipeline_run_id,
            newer.diarization_label == AdjudicationDecision.diarization_label,
            newer.transcript_segment_id.is_(None),
            newer.decision != Decision.REVOKE.value,
            newer.id != AdjudicationDecision.id,
            newer.created_at >= AdjudicationDecision.created_at,
            newer.created_at < revoke.created_at,
        )
        .correlate(AdjudicationDecision, revoke)
        .exists()
    )
    rows = session.scalars(
        select(AdjudicationDecision.speaker_id)
        .join(Speaker, Speaker.id == AdjudicationDecision.speaker_id)
        .join(revoke, revoke.voids_decision_id == AdjudicationDecision.id)
        .where(
            AdjudicationDecision.decision == Decision.AUTO_ENROLL.value,
            AdjudicationDecision.speaker_id.in_(speaker_ids),
            AdjudicationDecision.created_at == Speaker.created_at,
            revoke.decision == Decision.REVOKE.value,
            revoke.idempotency_key.startswith(RESTART_VOID_KEY_PREFIX),
            ~overtaken,
        )
        .distinct()
    )
    return frozenset(sid for sid in rows if sid is not None)


def _unnamed_placeholders(session: Session, speaker_ids: set[uuid.UUID]) -> frozenset[uuid.UUID]:
    """Which of *speaker_ids* are still an unnamed "Voice N" auto-enroll made."""
    # Imported here: voice_names imports the auto-enroll pass, which imports
    # the matcher that imports this module.
    from voxint.adjudication.voice_names import placeholder_name, unnamed_placeholder_ids

    shaped = {
        speaker_id
        for speaker_id, name in session.execute(
            select(Speaker.id, Speaker.display_name).where(Speaker.id.in_(speaker_ids))
        )
        if placeholder_name(name)
    }
    return unnamed_placeholder_ids(session, shaped) if shaped else frozenset()
