"""Cosine speaker matching + the single proposal writer.

Everything vector-shaped lives here — turn eligibility, label centroids, roster
centroids, similarity, gates — and every ``speaker_assignments`` row in the
system is written through :func:`replace_run_proposals`. Both queries filter by
``embedding_space``: vectors from different spaces are never compared (the
invariant named in docs/architecture.md).

Method (v1, thresholds in docs/quality-gates.md):

- Label side: eligible turns (embedding present, overlap ratio within gate) are
  L2-normalized and averaged, weighted by usable non-overlap seconds capped per
  turn, then re-normalized.
- Roster side: each speaker's enrollment embeddings (same space) are normalized,
  averaged, re-normalized — one centroid per speaker, never max-over-rows,
  which would let one anomalous enrollment dominate.
- Decision: top-1 cosine must clear the similarity gate, the top-1 vs top-2
  margin gate, and a duration-weighted per-turn vote-agreement gate. Grounding
  applies the same shape of gates with stricter values.
- Unmatched or ineligible labels produce **no row** — absence of evidence is
  not a low-confidence proposal.
"""

import itertools
import logging
import math
import uuid
from collections.abc import Callable, Collection, Iterable
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from voxint.db.models import (
    AssignmentMethod,
    DiarizationTurn,
    MatchCandidate,
    Speaker,
    SpeakerAssignment,
    SpeakerEmbedding,
)
from voxint.speakers.roster import active_speaker_clause, lock_existing_speakers

if TYPE_CHECKING:
    from voxint.config import Settings

logger = logging.getLogger(__name__)

MAX_PROPOSED_NAME_LENGTH = 120

# Match-candidate decision taxonomy (issue #113 observational capture). One
# ``decision`` per label; ``reason`` refines it. Mirrored by the DB CHECK on
# ``match_candidates.decision`` and by the 0032 migration literals.
DECISION_ACCEPTED = "accepted"
DECISION_REJECTED = "rejected"
DECISION_INELIGIBLE = "ineligible"
MATCH_CANDIDATE_DECISIONS = frozenset(
    {DECISION_ACCEPTED, DECISION_REJECTED, DECISION_INELIGIBLE}
)

# Reasons. ``accepted`` proposals carry REASON_ACCEPTED; ineligible labels name
# the eligibility gate that stopped them before a roster comparison; rejected
# labels name the FIRST acceptance gate they failed (cosine, then margin, then
# vote-agreement — the order of the accept conjunction).
REASON_ACCEPTED = "accepted"
REASON_NO_ELIGIBLE_TURNS = "no_eligible_turns"  # every turn skipped/over-overlapped
REASON_TOO_FEW_TURNS = "too_few_turns"
REASON_TOO_LITTLE_SPEECH = "too_little_speech"
REASON_NO_ROSTER = "no_roster"  # no enrolled speaker in this embedding space
REASON_DEGENERATE_CENTROID = "degenerate_centroid"  # zero-vector label centroid
REASON_BELOW_COSINE = "below_cosine"
REASON_BELOW_MARGIN = "below_margin"
REASON_BELOW_VOTE_AGREEMENT = "below_vote_agreement"


@dataclass(frozen=True)
class MatchingGates:
    """Eligibility and acceptance thresholds; defaults mirror ``Settings``."""

    max_overlap_ratio: float = 0.20
    turn_weight_cap_seconds: float = 10.0
    min_turns: int = 2
    min_seconds: float = 6.0
    min_cosine: float = 0.60
    min_margin: float = 0.05
    min_vote_agreement: float = 0.60
    grounded_min_turns: int = 3
    grounded_min_seconds: float = 10.0
    grounded_min_cosine: float = 0.70
    grounded_min_margin: float = 0.08
    grounded_min_vote_agreement: float = 0.67


def gates_from_settings(settings: "Settings") -> MatchingGates:
    """The one Settings -> MatchingGates mapping (worker and review UI share it)."""
    return MatchingGates(
        max_overlap_ratio=settings.match_max_overlap_ratio,
        turn_weight_cap_seconds=settings.match_turn_weight_cap_seconds,
        min_turns=settings.match_min_turns,
        min_seconds=settings.match_min_seconds,
        min_cosine=settings.match_min_cosine,
        min_margin=settings.match_min_margin,
        min_vote_agreement=settings.match_min_vote_agreement,
        grounded_min_turns=settings.grounded_min_turns,
        grounded_min_seconds=settings.grounded_min_seconds,
        grounded_min_cosine=settings.grounded_min_cosine,
        grounded_min_margin=settings.grounded_min_margin,
        grounded_min_vote_agreement=settings.grounded_min_vote_agreement,
    )


@dataclass(frozen=True)
class CosineProposal:
    diarization_label: str
    speaker_id: uuid.UUID
    similarity: float  # raw cosine, [-1, 1]
    margin: float  # top-1 minus top-2 similarity (inf with a 1-speaker roster)
    vote_agreement: float  # duration-weighted fraction of turns voting top-1
    grounded: bool


@dataclass(frozen=True)
class LabelDecision:
    """Observational per-label match evidence (issue #113).

    Records what the matcher decided for one diarization label — accepted,
    rejected, or ineligible — and the numbers behind it, for EVERY label,
    including the near-misses that produce no ``speaker_assignments`` row. Purely
    diagnostic: for an accepted label ``proposal`` is the *identical*
    :class:`CosineProposal` (so :func:`match_speakers` derives its output from
    these records), and None otherwise. Nothing here feeds the resolver,
    centroids, or thresholds — capturing it does not change matching.

    ``margin`` is None with a single-speaker roster (top-1 vs top-2 is undefined;
    the proposal itself still carries ``math.inf`` there, unchanged). ``grounded``
    is meaningful only for accepted labels; ``roster_size`` is None for labels
    that stop before the roster is consulted.
    """

    diarization_label: str
    decision: str  # one of MATCH_CANDIDATE_DECISIONS
    reason: str
    embedding_space: str | None
    top_speaker_id: uuid.UUID | None
    similarity: float | None  # raw cosine top-1, clamped [-1, 1]
    margin: float | None
    vote_agreement: float | None
    grounded: bool | None
    eligible_turns: int
    eligible_seconds: float
    roster_size: int | None
    proposal: CosineProposal | None


@dataclass(frozen=True)
class NameHintProposal:
    diarization_label: str
    proposed_name: str


class ProposalError(Exception):
    """A proposal violates a matching invariant — a pipeline bug, never data."""


def confidence_from_similarity(similarity: float) -> float:
    """Map raw cosine [-1, 1] to the stored [0, 1] score. A transformed
    similarity, NOT a calibrated probability — documented as such."""
    return min(1.0, max(0.0, (similarity + 1.0) / 2.0))


class EligibilityTurn(Protocol):
    """The turn fields eligibility reads; a ``DiarizationTurn`` row has them."""

    @property
    def label(self) -> str: ...
    @property
    def start_seconds(self) -> float: ...
    @property
    def end_seconds(self) -> float: ...
    @property
    def overlap_seconds(self) -> float: ...
    @property
    def embedding(self) -> Any: ...
    @property
    def embedding_space(self) -> str | None: ...


def eligible_label_vectors(
    session: Session, run_id: uuid.UUID, gates: MatchingGates
) -> dict[str, tuple[str, list[tuple[np.ndarray, float]]]]:
    """Per label: its embedding space and eligible (unit vector, usable seconds)
    pairs. The single definition of turn eligibility — matching and P5 speaker
    enrollment both build centroids from exactly this."""
    turns = (
        session.execute(
            select(DiarizationTurn)
            .where(
                DiarizationTurn.pipeline_run_id == run_id,
                DiarizationTurn.embedding.is_not(None),
            )
            .order_by(DiarizationTurn.turn_index)
        )
        .scalars()
        .all()
    )
    by_label, mixed_space_labels = eligible_vectors_from_turns(turns, gates)
    for label in sorted(mixed_space_labels):
        logger.error("run %s label %s spans embedding spaces; skipped", run_id, label)
    return by_label


def eligible_vectors_from_turns(
    turns: Iterable[EligibilityTurn], gates: MatchingGates
) -> tuple[dict[str, tuple[str, list[tuple[np.ndarray, float]]]], set[str]]:
    """The pure core of :func:`eligible_label_vectors`, over turns in turn order.

    Returns the per-label eligible vectors and the labels dropped for spanning
    two embedding spaces. Turns without an embedding are skipped here too, so a
    caller may pass a run's whole turn ledger (the speaker-eval replay does)."""
    # label -> (space, [(unit vector, usable non-overlap seconds)])
    by_label: dict[str, tuple[str, list[tuple[np.ndarray, float]]]] = {}
    mixed_space_labels: set[str] = set()
    for turn in turns:
        if turn.embedding is None:
            continue
        duration = turn.end_seconds - turn.start_seconds
        if duration <= 0 or turn.overlap_seconds / duration > gates.max_overlap_ratio:
            continue
        vector = _unit(np.asarray(turn.embedding, dtype=np.float64))
        if vector is None:
            continue  # zero vector — nothing to compare
        usable = duration - turn.overlap_seconds  # > 0: overlap ratio gate passed
        space = turn.embedding_space
        assert space is not None  # DB CHECK: embedding implies embedding_space
        entry = by_label.setdefault(turn.label, (space, []))
        if entry[0] != space:
            # One label spanning two spaces means mixed embedder output — a
            # pipeline bug; drop the label rather than blend spaces.
            mixed_space_labels.add(turn.label)
            continue
        entry[1].append((vector, usable))
    for label in mixed_space_labels:
        del by_label[label]
    return by_label, mixed_space_labels


def label_centroid(
    entries: list[tuple[np.ndarray, float]], cap_seconds: float
) -> np.ndarray | None:
    """Duration-weighted unit centroid of a label's eligible vectors (per-turn
    weight capped so one long monologue can't dominate)."""
    weighted = [(v, min(usable, cap_seconds)) for v, usable in entries]
    return _unit(
        sum((v * w for v, w in weighted), start=np.zeros_like(weighted[0][0]))
    )


def centroid_for_label(
    session: Session,
    run_id: uuid.UUID,
    label: str,
    gates: MatchingGates,
) -> tuple[str, np.ndarray] | None:
    """Return one label's eligible centroid using the canonical matching policy."""
    by_label = eligible_label_vectors(session, run_id, gates)
    if label not in by_label:
        return None
    space, entries = by_label[label]
    centroid = label_centroid(entries, gates.turn_weight_cap_seconds)
    return (space, centroid) if centroid is not None else None


def match_speakers(
    session: Session, run_id: uuid.UUID, gates: MatchingGates
) -> tuple[CosineProposal, ...]:
    """Propose roster speakers for this run's diarization labels.

    A thin projection over :func:`evaluate_run`: the accepted labels' proposals,
    in label order. Deriving the tuple from the shared evaluator keeps proposal
    values and ordering byte-identical to the pre-instrumentation matcher (issue
    #113); callers that also want the near-miss evidence use ``evaluate_run``.
    """
    return tuple(
        decision.proposal
        for decision in evaluate_run(session, run_id, gates)
        if decision.proposal is not None
    )


def _run_labels(session: Session, run_id: uuid.UUID) -> set[str]:
    """Every diarization label in this run's turn ledger (proposed or not)."""
    return set(
        session.execute(
            select(DiarizationTurn.label).where(
                DiarizationTurn.pipeline_run_id == run_id
            )
        )
        .scalars()
        .all()
    )


def evaluate_run(
    session: Session, run_id: uuid.UUID, gates: MatchingGates
) -> tuple[LabelDecision, ...]:
    """The single matcher core: one :class:`LabelDecision` per diarization label.

    Reproduces the exact acceptance logic and, for every label — accepted,
    rejected, or ineligible — records the decision evidence (top candidate,
    cosine, margin, vote-agreement, eligibility). Accepted labels carry the
    identical :class:`CosineProposal` in ``decision.proposal``; everything else
    carries None. This is pure computation — no writes, no behavior change; the
    observational rows are persisted separately by
    :func:`replace_run_match_candidates`.
    """
    by_label = eligible_label_vectors(session, run_id, gates)
    all_labels = _run_labels(session, run_id)

    rosters: dict[str, dict[uuid.UUID, np.ndarray]] = {}

    def _roster(space: str) -> dict[uuid.UUID, np.ndarray]:
        if space not in rosters:
            # Leave out this recording's own samples: a "Voice N" created
            # from one of its labels would otherwise match that label at
            # cosine 1.0 and confirm itself.
            rosters[space] = roster_centroids(session, space, gates, exclude_run_id=run_id)
        return rosters[space]

    decisions: list[LabelDecision] = []
    for label in sorted(all_labels):
        if label not in by_label:
            # No eligible turns (all skipped or over the overlap ratio), or the
            # label was dropped for spanning embedding spaces (a pipeline bug,
            # already error-logged in eligible_label_vectors). Observational.
            decisions.append(
                _ineligible(label, REASON_NO_ELIGIBLE_TURNS, space=None, roster_size=None)
            )
            continue

        space, entries = by_label[label]
        decision = decide_label(label, space, entries, partial(_roster, space), gates)
        if decision.similarity is not None:
            # Near-misses matter for threshold calibration — keep the numbers.
            logger.debug(
                "run %s label %s: cosine=%.4f margin=%.4f agreement=%.4f -> %s",
                run_id,
                label,
                decision.similarity,
                math.inf if decision.margin is None else decision.margin,
                decision.vote_agreement,
                "proposed" if decision.proposal is not None else "rejected",
            )
        decisions.append(decision)
    return tuple(decisions)


def decide_label(
    label: str,
    space: str,
    entries: list[tuple[np.ndarray, float]],
    roster_for_space: Callable[[], dict[uuid.UUID, np.ndarray]],
    gates: MatchingGates,
) -> LabelDecision:
    """The pure per-label core of :func:`evaluate_run`, for a label with eligible turns.

    ``entries`` are the label's eligible (unit vector, usable seconds) pairs from
    :func:`eligible_label_vectors`. ``roster_for_space`` returns the roster
    centroids of ``space``; it is called only once the label clears the
    eligibility floors, so an ineligible label never loads a roster. The
    speaker-eval replay (``tools/speaker_eval``) calls this directly.
    """
    eligible_turns = len(entries)
    eligible_seconds = sum(usable for _, usable in entries)
    if eligible_turns < gates.min_turns:
        return _ineligible(
            label,
            REASON_TOO_FEW_TURNS,
            space=space,
            roster_size=None,
            eligible_turns=eligible_turns,
            eligible_seconds=eligible_seconds,
        )
    if eligible_seconds < gates.min_seconds:
        return _ineligible(
            label,
            REASON_TOO_LITTLE_SPEECH,
            space=space,
            roster_size=None,
            eligible_turns=eligible_turns,
            eligible_seconds=eligible_seconds,
        )
    roster = roster_for_space()
    roster_size = len(roster)
    if not roster:
        return _ineligible(
            label,
            REASON_NO_ROSTER,
            space=space,
            roster_size=0,
            eligible_turns=eligible_turns,
            eligible_seconds=eligible_seconds,
        )

    weighted = [
        (v, min(usable, gates.turn_weight_cap_seconds)) for v, usable in entries
    ]
    centroid = label_centroid(entries, gates.turn_weight_cap_seconds)
    if centroid is None:
        return _ineligible(
            label,
            REASON_DEGENERATE_CENTROID,
            space=space,
            roster_size=roster_size,
            eligible_turns=eligible_turns,
            eligible_seconds=eligible_seconds,
        )

    # Deterministic ordering: similarity desc, then speaker id.
    ranked = sorted(
        ((float(centroid @ c), sid) for sid, c in roster.items()),
        key=lambda pair: (-pair[0], pair[1]),
    )
    top_sim, top_speaker = ranked[0]
    top_sim = max(-1.0, min(1.0, top_sim))  # unit-vector dot, modulo float error
    margin = top_sim - ranked[1][0] if len(ranked) > 1 else math.inf
    # Stored margin is None with a single-speaker roster (top-1 vs top-2 is
    # undefined); the proposal keeps math.inf, unchanged.
    evidence_margin = None if len(ranked) < 2 else margin

    agree_weight = sum(w for v, w in weighted if _nearest(v, roster) == top_speaker)
    vote_agreement = agree_weight / sum(w for _, w in weighted)

    accepted = (
        top_sim >= gates.min_cosine
        and margin >= gates.min_margin
        and vote_agreement >= gates.min_vote_agreement
    )
    if not accepted:
        return LabelDecision(
            diarization_label=label,
            decision=DECISION_REJECTED,
            reason=_rejection_reason(top_sim, margin, gates),
            embedding_space=space,
            top_speaker_id=top_speaker,
            similarity=top_sim,
            margin=evidence_margin,
            vote_agreement=vote_agreement,
            grounded=None,
            eligible_turns=eligible_turns,
            eligible_seconds=eligible_seconds,
            roster_size=roster_size,
            proposal=None,
        )
    grounded = (
        eligible_turns >= gates.grounded_min_turns
        and eligible_seconds >= gates.grounded_min_seconds
        and top_sim >= gates.grounded_min_cosine
        and margin >= gates.grounded_min_margin
        and vote_agreement >= gates.grounded_min_vote_agreement
    )
    proposal = CosineProposal(
        diarization_label=label,
        speaker_id=top_speaker,
        similarity=top_sim,
        margin=margin,
        vote_agreement=vote_agreement,
        grounded=grounded,
    )
    return LabelDecision(
        diarization_label=label,
        decision=DECISION_ACCEPTED,
        reason=REASON_ACCEPTED,
        embedding_space=space,
        top_speaker_id=top_speaker,
        similarity=top_sim,
        margin=evidence_margin,
        vote_agreement=vote_agreement,
        grounded=grounded,
        eligible_turns=eligible_turns,
        eligible_seconds=eligible_seconds,
        roster_size=roster_size,
        proposal=proposal,
    )


def _ineligible(
    label: str,
    reason: str,
    *,
    space: str | None,
    roster_size: int | None,
    eligible_turns: int = 0,
    eligible_seconds: float = 0.0,
) -> LabelDecision:
    """A LabelDecision for a label that never reached a roster comparison."""
    return LabelDecision(
        diarization_label=label,
        decision=DECISION_INELIGIBLE,
        reason=reason,
        embedding_space=space,
        top_speaker_id=None,
        similarity=None,
        margin=None,
        vote_agreement=None,
        grounded=None,
        eligible_turns=eligible_turns,
        eligible_seconds=eligible_seconds,
        roster_size=roster_size,
        proposal=None,
    )


def _rejection_reason(top_sim: float, margin: float, gates: MatchingGates) -> str:
    """The first acceptance gate the label failed, in accept-conjunction order.

    Called only for a rejected label, so if cosine and margin both cleared, the
    vote-agreement gate is the one that failed (no need to read it again)."""
    if top_sim < gates.min_cosine:
        return REASON_BELOW_COSINE
    if margin < gates.min_margin:
        return REASON_BELOW_MARGIN
    return REASON_BELOW_VOTE_AGREEMENT


def replace_run_proposals(
    session: Session,
    run_id: uuid.UUID,
    cosine: tuple[CosineProposal, ...],
    name_hints: tuple[NameHintProposal, ...],
    *,
    candidate_speaker_ids: Iterable[uuid.UUID] = (),
    only_labels: Collection[str] | None = None,
) -> None:
    """The single choke point writing ``speaker_assignments`` — validates every
    proposal against the matching invariants, then delete-then-inserts the
    run's rows (idempotent under stage retry).

    ``candidate_speaker_ids`` are the other speakers the caller will name next
    (every decision's top candidate, for :func:`replace_run_match_candidates`).
    They are locked together with the proposals' speakers, in one statement in
    id order, before the run's assignments are touched: the lock order every
    speaker writer uses (speaker rows first, child rows second), so a
    concurrent merge or delete cannot deadlock with this run's re-match.

    ``only_labels`` limits the rewrite to those labels' cosine rows (speaker
    propagation): every other label keeps its rows, name hints are never
    touched, and proposals for other labels are ignored."""
    if only_labels is not None:
        keep = set(only_labels)
        cosine = tuple(cp for cp in cosine if cp.diarization_label in keep)
        name_hints = ()
    known_labels = set(
        session.execute(
            select(DiarizationTurn.label).where(DiarizationTurn.pipeline_run_id == run_id)
        )
        .scalars()
        .all()
    )
    seen: set[tuple[str, str]] = set()
    proposals: list[CosineProposal | NameHintProposal] = [*cosine, *name_hints]
    for proposal in proposals:
        method = (
            AssignmentMethod.COSINE
            if isinstance(proposal, CosineProposal)
            else AssignmentMethod.LLM_HINT
        )
        key = (proposal.diarization_label, method.value)
        if key in seen:
            raise ProposalError(f"duplicate proposal for {key}")
        seen.add(key)
        if proposal.diarization_label not in known_labels:
            raise ProposalError(
                f"label {proposal.diarization_label!r} not in run {run_id}'s turn ledger"
            )
    for cp in cosine:
        if not (math.isfinite(cp.similarity) and -1.0 <= cp.similarity <= 1.0):
            raise ProposalError(f"similarity out of range: {cp.similarity}")
        if not (0.0 <= cp.vote_agreement <= 1.0):
            raise ProposalError(f"vote_agreement out of range: {cp.vote_agreement}")
    for hint in name_hints:
        name = hint.proposed_name.strip()
        if not name or len(name) > MAX_PROPOSED_NAME_LENGTH:
            raise ProposalError(f"invalid proposed name: {hint.proposed_name!r:.200}")

    # Roster lifecycle race guard: proposals were computed from a snapshot of
    # the roster, but archive/merge/embedding-removal may have landed since.
    # Re-check activity here, under FOR SHARE locks so a concurrent lifecycle
    # mutation (which takes FOR UPDATE) serializes with this write — a stale
    # proposal for a curated-away speaker is dropped, mirroring what the
    # curation itself would have purged.
    proposal_speaker_ids = {cp.speaker_id for cp in cosine}
    lock_ids = proposal_speaker_ids | set(candidate_speaker_ids)
    locked: dict[uuid.UUID, bool] = {}
    if lock_ids:
        # FOR SHARE for all of them (KEY SHARE would do for the candidates, but
        # one statement keeps the order total). The row values come back as
        # locked, so the active test sees any archive or merge that won.
        locked = {
            row.id: bool(row.active)
            for row in session.execute(
                select(Speaker.id, active_speaker_clause().label("active"))
                .where(Speaker.id.in_(lock_ids))
                .order_by(Speaker.id)
                .with_for_update(read=True)
            )
        }
    if proposal_speaker_ids:
        active_ids = {sid for sid in proposal_speaker_ids if locked.get(sid, False)}
        stale = tuple(cp for cp in cosine if cp.speaker_id not in active_ids)
        if stale:
            for cp in stale:
                logger.warning(
                    "run %s label %s: dropping proposal for speaker %s —"
                    " no longer an active roster identity",
                    run_id,
                    cp.diarization_label,
                    cp.speaker_id,
                )
            cosine = tuple(cp for cp in cosine if cp.speaker_id in active_ids)

    assignments = delete(SpeakerAssignment).where(SpeakerAssignment.pipeline_run_id == run_id)
    if only_labels is not None:
        assignments = assignments.where(
            SpeakerAssignment.diarization_label.in_(list(only_labels)),
            SpeakerAssignment.method == AssignmentMethod.COSINE.value,
        )
    session.execute(assignments)
    for cp in cosine:
        session.add(
            SpeakerAssignment(
                pipeline_run_id=run_id,
                diarization_label=cp.diarization_label,
                speaker_id=cp.speaker_id,
                method=AssignmentMethod.COSINE.value,
                confidence=confidence_from_similarity(cp.similarity),
                proposed_name=None,
                grounded=cp.grounded,
            )
        )
    for hint in name_hints:
        session.add(
            SpeakerAssignment(
                pipeline_run_id=run_id,
                diarization_label=hint.diarization_label,
                speaker_id=None,
                method=AssignmentMethod.LLM_HINT.value,
                confidence=None,  # LLM self-reported confidence is not calibrated
                proposed_name=hint.proposed_name.strip(),
                grounded=False,
            )
        )


def top_candidate_ids(decisions: tuple[LabelDecision, ...]) -> set[uuid.UUID]:
    """Every speaker the decisions name as top candidate (accepted or not)."""
    return {d.top_speaker_id for d in decisions if d.top_speaker_id is not None}


def replace_run_match_candidates(
    session: Session,
    run_id: uuid.UUID,
    decisions: tuple[LabelDecision, ...],
    *,
    only_labels: Collection[str] | None = None,
) -> None:
    """Persist this run's observational match-candidate evidence (issue #113).

    Delete-then-insert, idempotent under stage retry, mirroring
    :func:`replace_run_proposals`. Diagnostics only — these rows never feed
    attribution, so nothing here re-validates the matcher's decisions. The DB
    CHECK constraints mirror the matcher's own numeric guarantees (clamped
    cosine, bounded vote-agreement), so a violation would be a bug, not data.

    The decisions name speakers from an earlier roster snapshot. Their rows
    are locked ``FOR KEY SHARE`` first (:func:`lock_existing_speakers`), and a
    label whose top candidate was deleted since is left out rather than
    failing the stage on the foreign key (#901).

    ``only_labels`` limits the rewrite to those labels, as for
    :func:`replace_run_proposals`.
    """
    if only_labels is not None:
        keep = set(only_labels)
        decisions = tuple(d for d in decisions if d.diarization_label in keep)
    # Already held FOR SHARE when the caller passed these to
    # replace_run_proposals; re-locking is a no-op then, and the lock a
    # caller that did not still needs.
    existing = lock_existing_speakers(session, top_candidate_ids(decisions))
    candidates = delete(MatchCandidate).where(MatchCandidate.pipeline_run_id == run_id)
    if only_labels is not None:
        candidates = candidates.where(MatchCandidate.diarization_label.in_(list(only_labels)))
    session.execute(candidates)
    for decision in decisions:
        if decision.top_speaker_id is not None and decision.top_speaker_id not in existing:
            # Accepted gap (review D2): the label keeps no row until its next re-match.
            logger.warning(
                "run %s label %s: not recording the match candidate, speaker %s"
                " was deleted",
                run_id,
                decision.diarization_label,
                decision.top_speaker_id,
            )
            continue
        session.add(
            MatchCandidate(
                pipeline_run_id=run_id,
                diarization_label=decision.diarization_label,
                decision=decision.decision,
                reason=decision.reason,
                embedding_space=decision.embedding_space,
                top_speaker_id=decision.top_speaker_id,
                similarity=decision.similarity,
                margin=decision.margin,
                vote_agreement=decision.vote_agreement,
                grounded=decision.grounded,
                eligible_turns=decision.eligible_turns,
                eligible_seconds=decision.eligible_seconds,
                roster_size=decision.roster_size,
            )
        )


@dataclass(frozen=True)
class CountingSample:
    """One stored sample that counts toward its speaker's roster centroid."""

    embedding_id: uuid.UUID
    speaker_id: uuid.UUID
    embedding: np.ndarray
    source_pipeline_run_id: uuid.UUID | None


def counting_roster_samples(
    session: Session,
    space: str,
    gates: MatchingGates | None = None,
    speaker_ids: Collection[uuid.UUID] | None = None,
    exclude_run_id: uuid.UUID | None = None,
) -> list[CountingSample]:
    """The stored samples of active speakers that count toward matching now.

    See :mod:`voxint.speakers.exemplar_validity`: a sample whose label was
    re-ruled, whose recording is in the trash, or that came from an unconfirmed
    proposal-tier auto-link is left out. *gates* default to the configured ones;
    *speaker_ids* limits the read to those speakers (all of their samples are
    still judged together). *exclude_run_id* drops the samples taken from that
    recording after they are judged, so a recording is never scored against
    its own voices.
    """
    # Imported here: the resolver this reads the ledger through imports this module.
    from voxint.config import get_settings
    from voxint.speakers.exemplar_validity import SampleSource, counting_samples

    query = (
        select(
            SpeakerEmbedding.id,
            SpeakerEmbedding.speaker_id,
            SpeakerEmbedding.embedding,
            SpeakerEmbedding.source_pipeline_run_id,
            SpeakerEmbedding.source_diarization_label,
            SpeakerEmbedding.created_at,
        )
        .join(Speaker, Speaker.id == SpeakerEmbedding.speaker_id)
        .where(SpeakerEmbedding.embedding_space == space, active_speaker_clause())
    )
    if speaker_ids is not None:
        query = query.where(SpeakerEmbedding.speaker_id.in_(list(speaker_ids)))
    rows = session.execute(query).all()
    counted = counting_samples(
        session,
        [
            SampleSource(
                embedding_id=row.id,
                speaker_id=row.speaker_id,
                run_id=row.source_pipeline_run_id,
                label=row.source_diarization_label,
                created_at=row.created_at,
            )
            for row in rows
        ],
        gates if gates is not None else gates_from_settings(get_settings()),
    )
    return [
        CountingSample(
            embedding_id=row.id,
            speaker_id=row.speaker_id,
            embedding=np.asarray(row.embedding, dtype=np.float64),
            source_pipeline_run_id=row.source_pipeline_run_id,
        )
        for row in rows
        if row.id in counted
        and (exclude_run_id is None or row.source_pipeline_run_id != exclude_run_id)
    ]


def roster_centroids(
    session: Session,
    space: str,
    gates: MatchingGates | None = None,
    speaker_ids: Collection[uuid.UUID] | None = None,
    exclude_run_id: uuid.UUID | None = None,
) -> dict[uuid.UUID, np.ndarray]:
    """One unit centroid per active enrolled speaker, within one embedding space.

    Built from :func:`counting_roster_samples` only. A speaker with no counting
    sample has no centroid.

    Merged and archived speakers leave the matching roster: a merge repoints
    its embeddings anyway (belt and braces here), and an archived speaker must
    stop attracting proposals until restored.
    """
    return centroids_from_samples(
        counting_roster_samples(session, space, gates, speaker_ids, exclude_run_id)
    )


def centroids_from_samples(samples: Iterable[CountingSample]) -> dict[uuid.UUID, np.ndarray]:
    """Each speaker's centroid (:func:`speaker_centroid`) over its counting samples."""
    grouped: dict[uuid.UUID, list[np.ndarray]] = {}
    for sample in samples:
        grouped.setdefault(sample.speaker_id, []).append(sample.embedding)
    centroids: dict[uuid.UUID, np.ndarray] = {}
    for speaker_id, embeddings in grouped.items():
        centroid = speaker_centroid(embeddings)
        if centroid is not None:
            centroids[speaker_id] = centroid
    return centroids


def speaker_centroid(embeddings: Iterable[Any]) -> np.ndarray | None:
    """One speaker's roster centroid: the unweighted mean of its unit-normalised
    enrollment embeddings, re-normalised. Zero vectors are left out; None when
    nothing usable remains. The pure core of :func:`roster_centroids`."""
    vectors = [
        vector
        for vector in (_unit(np.asarray(e, dtype=np.float64)) for e in embeddings)
        if vector is not None
    ]
    if not vectors:
        return None
    return _unit(np.mean(vectors, axis=0))


def _nearest(vector: np.ndarray, roster: dict[uuid.UUID, np.ndarray]) -> uuid.UUID:
    """This turn's nearest roster speaker; ties break on speaker id."""
    return min(
        ((float(vector @ c), sid) for sid, c in roster.items()),
        key=lambda pair: (-pair[0], pair[1]),
    )[1]


def _unit(vector: np.ndarray) -> np.ndarray | None:
    norm = float(np.linalg.norm(vector))
    if not math.isfinite(norm) or norm == 0.0:
        return None
    unit: np.ndarray = vector / norm
    return unit


@dataclass(frozen=True)
class DuplicatePair:
    speaker_a_id: uuid.UUID
    speaker_b_id: uuid.UUID
    similarity: float


def find_possible_duplicates(
    session: Session, threshold: float
) -> list[DuplicatePair]:
    """Active speaker pairs whose enrollment centroids exceed *threshold*.

    Computes pairwise cosine within each embedding space separately (cross-space
    comparisons are meaningless). O(active-roster^2) per space — fine at
    single-operator scale. If the same pair appears in multiple spaces the
    highest cosine wins.
    """
    spaces: list[str] = list(
        session.scalars(
            select(SpeakerEmbedding.embedding_space)
            .join(Speaker, Speaker.id == SpeakerEmbedding.speaker_id)
            .where(active_speaker_clause())
            .distinct()
        )
    )
    best: dict[tuple[uuid.UUID, uuid.UUID], float] = {}
    for space in spaces:
        centroids = roster_centroids(session, space)
        for (id_a, vec_a), (id_b, vec_b) in itertools.combinations(
            centroids.items(), 2
        ):
            cos = float(vec_a @ vec_b)
            if cos < threshold:
                continue
            key = (min(id_a, id_b), max(id_a, id_b))
            if key not in best or cos > best[key]:
                best[key] = cos
    return sorted(
        (DuplicatePair(k[0], k[1], v) for k, v in best.items()),
        key=lambda p: (-p.similarity, p.speaker_a_id, p.speaker_b_id),
    )
