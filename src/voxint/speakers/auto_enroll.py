"""Post-completion auto-enrollment of unmatched voices (#275).

When a pipeline run finishes, labels that passed through the whole pipeline
with no human decision and no grounded cosine match are candidates for
auto-enrollment. Eligible candidates become unnamed roster speakers
("Voice 1", "Voice 2", ...) so the operator can see and name them on the
speakers page. Cross-run consolidation happens naturally: once enrolled,
the centroid participates in future runs' ``evaluate_run()`` matching.

Failure here never fails the run (caller catches and logs).
"""

import logging
import uuid
from dataclasses import dataclass
from typing import Any

import numpy as np
from sqlalchemy import (
    ColumnElement,
    ColumnExpressionArgument,
    String,
    cast,
    delete,
    func,
    literal,
    or_,
    select,
    text,
)
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, aliased

from voxint.adjudication.ledger import RESTART_VOID_KEY_PREFIX, record_decision
from voxint.adjudication.resolver import (
    Resolution,
    RunIdRef,
    active_label_ruling,
    label_states,
)
from voxint.db.models import (
    AdjudicationDecision,
    AutoEnrollEvidence,
    Decision,
    DiarizationTurn,
    PipelineRun,
    RunStatus,
    Speaker,
    SpeakerEmbedding,
    SpeakerVoiceCounter,
)
from voxint.speakers.matching import (
    MatchingGates,
    eligible_label_vectors,
    label_centroid,
    roster_centroids,
)
from voxint.speakers.roster import is_active, lock_existing_speakers

logger = logging.getLogger(__name__)

OPERATOR = "system:auto_enroll"
NAME_PREFIX = "Voice "
MAX_NAME_RETRIES = 3
LOCK_KEY = 0x_564F_5849_4E54  # "VOXINT" in hex, fits a pg bigint

# Auto-enroll evidence decisions (issue #434)
AE_DECISION_LINKED = "linked"
AE_DECISION_CREATED = "created"
AE_DECISION_SKIPPED = "skipped"

# Reasons
AE_REASON_MATCHED = "matched"
AE_REASON_NO_ELIGIBLE_TURNS = "no_eligible_turns"
AE_REASON_TOO_FEW_TURNS = "too_few_turns"
AE_REASON_TOO_LITTLE_SPEECH = "too_little_speech"
AE_REASON_DEGENERATE_CENTROID = "degenerate_centroid"
AE_REASON_NO_ROSTER = "no_roster"
AE_REASON_BELOW_COSINE = "below_cosine"
AE_REASON_BELOW_MARGIN = "below_margin"
AE_REASON_BELOW_VOTE_AGREEMENT = "below_vote_agreement"
AE_REASON_EXISTING_DECISION = "existing_decision"
AE_REASON_SPEAKER_INACTIVE = "speaker_inactive"
AE_REASON_NAMING_COLLISION = "naming_collision"
AE_REASON_EXCEPTION = "exception"

# A candidate passed the cosine bar but the match is not distinct: these leave
# the label unresolved instead of creating a new speaker.
AMBIGUOUS_REASONS = frozenset({AE_REASON_BELOW_MARGIN, AE_REASON_BELOW_VOTE_AGREEMENT})


@dataclass(frozen=True)
class AutoEnrollResult:
    created: int
    matched: int
    skipped: int
    # The pass stopped without writing: the run was restarted, or is no
    # longer completed, while its labels were being read (issue #881).
    stale: bool = False


@dataclass(frozen=True)
class AutoEnrollMatchResult:
    """What _cosine_match decided and why, preserving all diagnostic numbers."""

    matched_speaker_id: uuid.UUID | None
    reason: str
    top_speaker_id: uuid.UUID | None
    similarity: float | None
    margin: float | None
    vote_agreement: float | None
    roster_size: int


def _next_voice_number(session: Session) -> int:
    """Hand out the next "Voice N" number; numbers are never reused.

    The persisted counter (``speaker_voice_counter``) remembers the highest
    number ever handed out, so renaming the top placeholder does not let the
    next run mint its old name again. The floor is the highest current
    ``Voice N`` name, so a hand-made "Voice 40" or a counter row lost to a
    restore can never cause a collision. The upsert's row lock serializes
    concurrent allocations until commit. Numbers retired before migration 0075
    are unknowable and may be handed out once.
    """
    floor: int = session.execute(
        text(
            "SELECT COALESCE(MAX("
            "  CAST((regexp_match(display_name, '^Voice (\\d{1,9})$'))[1] AS int)"
            "), 0)"
            " FROM speakers"
        )
    ).scalar_one()
    stmt = (
        pg_insert(SpeakerVoiceCounter)
        .values(id=1, last_number=int(floor) + 1)
        .on_conflict_do_update(
            index_elements=[SpeakerVoiceCounter.id],
            set_={
                "last_number": func.greatest(SpeakerVoiceCounter.last_number, int(floor)) + 1
            },
        )
        .returning(SpeakerVoiceCounter.last_number)
    )
    return int(session.execute(stmt).scalar_one())


def _cosine_match(
    centroid: np.ndarray,
    roster: dict[uuid.UUID, np.ndarray],
    entries: list[tuple[np.ndarray, float]],
    gates: MatchingGates,
) -> AutoEnrollMatchResult:
    """Check if a label centroid matches an existing roster speaker.

    Uses standard-tier thresholds for the link-or-create decision (grounding
    tier is reserved for the ``grounded`` flag in ``evaluate_run``). When the
    roster has only one speaker, the margin gate is meaningless so the cosine
    bar rises to the grounding tier as a singleton guard.
    """
    if not roster:
        return AutoEnrollMatchResult(
            matched_speaker_id=None,
            reason=AE_REASON_NO_ROSTER,
            top_speaker_id=None,
            similarity=None,
            margin=None,
            vote_agreement=None,
            roster_size=0,
        )

    ranked = sorted(
        ((float(centroid @ c), sid) for sid, c in roster.items()),
        key=lambda pair: (-pair[0], pair[1]),
    )
    top_sim, top_speaker = ranked[0]
    top_sim = max(-1.0, min(1.0, top_sim))

    # Singleton guard: with only one roster speaker the margin is infinite
    # and provides no discrimination, so require the higher grounding cosine.
    if len(ranked) == 1 and gates.min_cosine <= top_sim < gates.grounded_min_cosine:
        # Like the one known speaker, but not enough to link without a margin
        # to measure: no clear winner, so leave it for review rather than
        # create a likely duplicate of that speaker.
        return AutoEnrollMatchResult(
            matched_speaker_id=None,
            reason=AE_REASON_BELOW_MARGIN,
            top_speaker_id=top_speaker,
            similarity=top_sim,
            margin=None,
            vote_agreement=None,
            roster_size=1,
        )
    cosine_floor = gates.grounded_min_cosine if len(ranked) == 1 else gates.min_cosine
    if top_sim < cosine_floor:
        return AutoEnrollMatchResult(
            matched_speaker_id=None,
            reason=AE_REASON_BELOW_COSINE,
            top_speaker_id=top_speaker,
            similarity=top_sim,
            margin=None,
            vote_agreement=None,
            roster_size=len(ranked),
        )

    margin: float | None = None
    if len(ranked) > 1:
        margin = top_sim - ranked[1][0]
        if margin < gates.min_margin:
            return AutoEnrollMatchResult(
                matched_speaker_id=None,
                reason=AE_REASON_BELOW_MARGIN,
                top_speaker_id=top_speaker,
                similarity=top_sim,
                margin=margin,
                vote_agreement=None,
                roster_size=len(ranked),
            )

    weighted = [(v, min(usable, gates.turn_weight_cap_seconds)) for v, usable in entries]

    def _nearest(vector: np.ndarray) -> uuid.UUID:
        return min(
            ((float(vector @ c), sid) for sid, c in roster.items()),
            key=lambda pair: (-pair[0], pair[1]),
        )[1]

    agree_weight = sum(w for v, w in weighted if _nearest(v) == top_speaker)
    total_weight = sum(w for _, w in weighted)
    vote_agreement = agree_weight / total_weight if total_weight > 0 else 0.0

    if vote_agreement < gates.min_vote_agreement:
        return AutoEnrollMatchResult(
            matched_speaker_id=None,
            reason=AE_REASON_BELOW_VOTE_AGREEMENT,
            top_speaker_id=top_speaker,
            similarity=top_sim,
            margin=margin,
            vote_agreement=vote_agreement,
            roster_size=len(ranked),
        )

    return AutoEnrollMatchResult(
        matched_speaker_id=top_speaker,
        reason=AE_REASON_MATCHED,
        top_speaker_id=top_speaker,
        similarity=top_sim,
        margin=margin,
        vote_agreement=vote_agreement,
        roster_size=len(ranked),
    )


def auto_enroll_key(run_id: uuid.UUID, label: str, processing_cycle: int) -> str:
    """The idempotency key of auto-enrollment's ruling on one label in one cycle.

    Format: ``auto_enroll:{run_id}:{label}:c{processing_cycle}`` (issue #881).
    The cycle is part of the key because a restart from transcription keeps the
    run id, voids every ruling in place, bumps ``PipelineRun.processing_cycle``
    and re-diarizes with the same label names. Without the cycle the new ruling
    would collide with the voided one: a replay of it (same speaker) or a
    ConflictingReplayError (another speaker). A retry of the same attempt keeps
    the cycle, so it reproduces the key and replays. Rows written before #881
    carry the legacy key, :func:`legacy_auto_enroll_key`, and stay as they are
    (no migration). Labels are diarizer names such as ``SPEAKER_00``, with no
    colon, so a legacy key never equals a cycled one. Nothing reads speakers
    or outcomes out of this text; the
    only readers compare whole keys (:func:`auto_enroll_tombstone_exists`).
    Do not "clean up" the suffix away.
    """
    return f"{legacy_auto_enroll_key(run_id, label)}:c{processing_cycle}"


def legacy_auto_enroll_key(run_id: uuid.UUID, label: str) -> str:
    """The key auto-enrollment used before issue #881, with no cycle suffix."""
    return f"auto_enroll:{run_id}:{label}"


def _run_cycle(session: Session, run_id: uuid.UUID) -> int | None:
    """The run's ``processing_cycle`` as of now, read without a lock."""
    return session.execute(
        select(PipelineRun.processing_cycle).where(PipelineRun.id == run_id)
    ).scalar_one_or_none()


def _lock_run(session: Session, run_id: uuid.UUID) -> tuple[int, str] | None:
    """Acquire FOR UPDATE on the run row, serializing with operator rulings
    and with a restart (which locks the same row first). Returns the run's
    ``(processing_cycle, status)`` as committed when the lock was granted, or
    None when the run is gone."""
    row = session.execute(
        select(PipelineRun.processing_cycle, PipelineRun.status)
        .where(PipelineRun.id == run_id)
        .with_for_update()
    ).one_or_none()
    return None if row is None else (int(row[0]), str(row[1]))


def _lock_speaker(session: Session, speaker_id: uuid.UUID) -> Speaker | None:
    """FOR SHARE on the speaker row, preventing concurrent archive/merge.

    Returns the Speaker if still active, None if archived/merged since the
    roster was read.
    """
    speaker = session.execute(
        select(Speaker).where(Speaker.id == speaker_id).with_for_update(read=True)
    ).scalar_one_or_none()
    if speaker is None or not is_active(speaker):
        return None
    return speaker


def auto_enroll_tombstone_exists(
    run_id: RunIdRef,
    label: ColumnExpressionArgument[str] | str,
    processing_cycle: ColumnExpressionArgument[int] | int,
) -> ColumnElement[bool]:
    """EXISTS an undone auto-save of (run, label) that keeps it from being saved again.

    Undo restores "as if never decided", and auto-enrollment must not redo an
    auto-save the operator undid. A restart (from Transcribe, or from Diarize
    for rulings on whole voices) is not an undo: it voids those rulings and
    re-diarizes, so the label may be saved again
    (issue #881). The label is blocked when either holds:

    (a) the current cycle's auto-enroll row (:func:`auto_enroll_key`) exists
        and a REVOKE voids it. A restart bumps the cycle in the same
        transaction that voids, so this is an undo in this cycle. It also means
        a voided row is never replayed.
    (b) a legacy row (:func:`legacy_auto_enroll_key`, written before #881)
        exists and a REVOKE that is not a restart's void
        (``RESTART_VOID_KEY_PREFIX``) voids it: an operator undid it before
        the key carried a cycle. A legacy row voided by a restart does not
        block.

    A row from an older cycle, voided by a restart or by an undo in that
    cycle, does not block. Live rulings are :func:`_label_has_decision`'s job.

    This is defensive only: no undo path accepts an AUTO_ENROLL row today
    (``undo_decision`` and ``undo_enrollment`` refuse it), so in practice only
    restarts void these rows. It assumes a new cycle means a new diarization,
    which a restart from Enhance + match breaks (it bumps the cycle and keeps
    the turns and rulings). If an undo of an auto-save is ever added, an undo
    followed by such a restart would let the label be saved again on the
    same diarization; that undo path should then block on a non-restart
    REVOKE of any cycle's row, as rule (b) does for legacy rows.
    ``run_id``, ``label`` and ``processing_cycle`` are literals or outer
    columns (``PipelineRun.id``, ``DiarizationTurn.label``,
    ``PipelineRun.processing_cycle``) the predicate correlates to.
    """
    run_text: ColumnElement[str] = (
        literal(str(run_id), String)
        if isinstance(run_id, uuid.UUID)
        else cast(run_id, String)
    )
    label_text: ColumnElement[str] = (
        literal(label, String) if isinstance(label, str) else cast(label, String)
    )
    cycle_text: ColumnElement[str] = (
        literal(str(processing_cycle), String)
        if isinstance(processing_cycle, int)
        else cast(processing_cycle, String)
    )
    legacy_key = literal("auto_enroll:", String) + run_text + ":" + label_text
    current_key = legacy_key + ":c" + cycle_text

    ae = aliased(AdjudicationDecision)
    revoke = aliased(AdjudicationDecision)

    def _voided(*extra: ColumnElement[bool]) -> ColumnElement[bool]:
        return (
            select(1)
            .where(
                revoke.pipeline_run_id == ae.pipeline_run_id,
                revoke.voids_decision_id == ae.id,
                revoke.decision == Decision.REVOKE.value,
                *extra,
            )
            .correlate(ae)
            .exists()
        )

    def _row(key: ColumnElement[str], voided: ColumnElement[bool]) -> ColumnElement[bool]:
        return (
            select(1)
            .select_from(ae)
            .where(
                ae.idempotency_key == key,
                ae.decision == Decision.AUTO_ENROLL.value,
                voided,
            )
            .correlate(PipelineRun, DiarizationTurn)
            .exists()
        )

    return or_(
        _row(current_key, _voided()),
        _row(
            legacy_key,
            _voided(~revoke.idempotency_key.startswith(RESTART_VOID_KEY_PREFIX)),
        ),
    )


def _tombstoned_labels(
    session: Session, run_id: uuid.UUID, processing_cycle: int, labels: list[str]
) -> set[str]:
    """Which of ``labels`` :func:`auto_enroll_tombstone_exists` blocks."""
    return {
        label
        for label in labels
        if session.execute(
            select(auto_enroll_tombstone_exists(run_id, label, processing_cycle))
        ).scalar_one()
    }


def _label_has_decision(session: Session, run_id: uuid.UUID, label: str) -> bool:
    """Re-check: does this label have an effective ruling since we started?

    The same semantics as ``effective_decisions``: REVOKE rows and the rulings
    they void do not count, so a label whose ruling was undone is unresolved
    and is auto-enrolled like any other (issue #880). An undone label holds
    several label-scope rows, so this is an existence check.
    """
    return bool(
        session.execute(
            select(
                select(AdjudicationDecision.id)
                .where(
                    AdjudicationDecision.pipeline_run_id == run_id,
                    AdjudicationDecision.diarization_label == label,
                    active_label_ruling(AdjudicationDecision),
                )
                .exists()
            )
        ).scalar_one()
    )


def _persist_evidence(
    session: Session,
    run_id: uuid.UUID,
    label: str,
    decision: str,
    reason: str,
    embedding_space: str | None,
    match_result: AutoEnrollMatchResult | None,
    eligible_turns: int,
    eligible_seconds: float,
) -> None:
    """Upsert one auto_enroll_evidence row (per-label, not run-wide).

    The top candidate comes from an earlier roster snapshot: its row is locked
    ``FOR KEY SHARE`` first, and if it was deleted since (#901) the label's
    evidence is left out (any older row for the label is removed) rather than
    failing on the foreign key.
    """
    top = match_result.top_speaker_id if match_result else None
    if top is not None and not lock_existing_speakers(session, {top}):
        # Accepted gap (review D2): no evidence for the label until its next run.
        logger.warning(
            "run %s label %s: not recording auto-enroll evidence, speaker %s was deleted",
            run_id,
            label,
            top,
        )
        session.execute(
            delete(AutoEnrollEvidence).where(
                AutoEnrollEvidence.pipeline_run_id == run_id,
                AutoEnrollEvidence.diarization_label == label,
            )
        )
        return
    values: dict[str, Any] = {
        "id": uuid.uuid4(),
        "pipeline_run_id": run_id,
        "diarization_label": label,
        "decision": decision,
        "reason": reason,
        "embedding_space": embedding_space,
        "top_speaker_id": match_result.top_speaker_id if match_result else None,
        "similarity": match_result.similarity if match_result else None,
        "margin": match_result.margin if match_result else None,
        "vote_agreement": match_result.vote_agreement if match_result else None,
        "eligible_turns": eligible_turns,
        "eligible_seconds": eligible_seconds,
        "roster_size": match_result.roster_size if match_result else None,
    }
    stmt = pg_insert(AutoEnrollEvidence).values(**values)
    # A later pass that finds the label already ruled keeps the earlier
    # linked/created outcome: voiceprint validity reads it to tell a link
    # (which waits for a confirm) from the creation of a new voice.
    keep_outcome = (
        AutoEnrollEvidence.decision.not_in((AE_DECISION_LINKED, AE_DECISION_CREATED))
        if reason == AE_REASON_EXISTING_DECISION
        else None
    )
    stmt = stmt.on_conflict_do_update(
        constraint="auto_enroll_evidence_label_key",
        set_={
            key: stmt.excluded[key]
            for key in values
            if key not in ("id", "pipeline_run_id", "diarization_label")
        },
        where=keep_outcome,
    )
    session.execute(stmt)


def auto_enroll_run(
    session: Session,
    run_id: uuid.UUID,
    gates: MatchingGates,
) -> AutoEnrollResult:
    """Auto-enroll unmatched voices from a completed run.

    Must be called inside a transaction the caller will commit. Acquires a
    pg advisory lock to serialize across concurrent workers.

    Lock order (issue #881): the advisory lock, then the run row FOR UPDATE,
    then speaker rows. A restart takes the run row FOR UPDATE first and never
    the advisory lock, and everything here before the run lock only reads, so
    a pass and a restart of the SAME run cannot deadlock: whichever holds the
    run row finishes first. Across two runs they can: a pass on run T holding
    FOR SHARE on speaker X while a restart of run R, having archived an
    orphaned speaker Y, waits for X, and the pass then tries to lock Y.
    Postgres aborts one side (an "exception" evidence row, or a restart error
    the operator retries). That predates #881 and is left as it is. The
    run's ``processing_cycle`` is read before the labels and centroids are
    computed and again under the run lock; a restart committed in between
    changes it, and this pass then stops without writing anything
    (``AutoEnrollResult.stale``), as it does for a run that is no longer
    completed. The restarted run auto-enrolls again when it completes.
    """
    cycle = _run_cycle(session, run_id)
    if cycle is None:
        return AutoEnrollResult(created=0, matched=0, skipped=0)
    states = label_states(session, run_id)
    unresolved = [s for s in states if s.resolution is Resolution.UNRESOLVED]
    if unresolved:
        # An undone auto-save stays undone: left out silently, not counted as
        # skipped. Re-checked under the lock below.
        tombstoned = _tombstoned_labels(session, run_id, cycle, [s.label for s in unresolved])
        unresolved = [s for s in unresolved if s.label not in tombstoned]
    if not unresolved:
        return AutoEnrollResult(created=0, matched=0, skipped=0)

    by_label = eligible_label_vectors(session, run_id, gates)
    centroids_by_label: dict[str, tuple[str, np.ndarray, list[tuple[np.ndarray, float]]]] = {}
    candidate_labels: list[str] = []
    eligibility_skips: dict[str, tuple[str, str | None, int, float]] = {}
    for s in sorted(unresolved, key=lambda s: -s.total_seconds):
        if s.label not in by_label:
            eligibility_skips[s.label] = (AE_REASON_NO_ELIGIBLE_TURNS, None, 0, 0.0)
            continue
        space, entries = by_label[s.label]
        eligible_turns = len(entries)
        eligible_seconds = sum(usable for _, usable in entries)
        if eligible_turns < gates.grounded_min_turns:
            eligibility_skips[s.label] = (
                AE_REASON_TOO_FEW_TURNS,
                space,
                eligible_turns,
                eligible_seconds,
            )
            continue
        if eligible_seconds < gates.grounded_min_seconds:
            eligibility_skips[s.label] = (
                AE_REASON_TOO_LITTLE_SPEECH,
                space,
                eligible_turns,
                eligible_seconds,
            )
            continue
        centroid = label_centroid(entries, gates.turn_weight_cap_seconds)
        if centroid is None:
            eligibility_skips[s.label] = (
                AE_REASON_DEGENERATE_CENTROID,
                space,
                eligible_turns,
                eligible_seconds,
            )
            continue
        centroids_by_label[s.label] = (space, centroid, entries)
        candidate_labels.append(s.label)

    session.execute(text(f"SELECT pg_advisory_xact_lock({LOCK_KEY})"))
    run_lock = _lock_run(session, run_id)
    if run_lock is None or run_lock[0] != cycle or run_lock[1] != RunStatus.COMPLETED.value:
        # Everything above describes a diarization the run no longer has (a
        # restart committed meanwhile), or one still being rebuilt. Write
        # nothing: no ruling, no embedding, no evidence.
        logger.info(
            "auto-enroll run %s: run changed while enrolling (cycle %s, now %s); stopped",
            run_id,
            cycle,
            "gone" if run_lock is None else f"cycle {run_lock[0]} {run_lock[1]}",
        )
        return AutoEnrollResult(created=0, matched=0, skipped=0, stale=True)

    # Re-derive the open labels under the lock, before writing anything: a
    # concurrent worker or an operator may have ruled on a label, or an undo
    # may have landed, since the first label_states() read. Without this,
    # stale "skipped" evidence (eligibility or existing_decision) would
    # overwrite what that ruling's own pass recorded. A label dropped here
    # still counts as skipped: it was open when this pass began. A label
    # tombstoned before the pass began is not in ``unresolved`` at all.
    looked_at = [s.label for s in unresolved]
    still_unresolved = {
        s.label
        for s in label_states(session, run_id)
        if s.resolution is Resolution.UNRESOLVED
    }
    undone = _tombstoned_labels(
        session, run_id, cycle, [lbl for lbl in looked_at if lbl in still_unresolved]
    )
    open_now = {lbl for lbl in looked_at if lbl in still_unresolved and lbl not in undone}
    eligibility_skips = {
        lbl: skip for lbl, skip in eligibility_skips.items() if lbl in open_now
    }
    candidate_labels = [lbl for lbl in candidate_labels if lbl in open_now]

    for label, (
        reason,
        skipped_space,
        eligible_turns,
        eligible_seconds,
    ) in eligibility_skips.items():
        try:
            with session.begin_nested():
                _persist_evidence(
                    session,
                    run_id,
                    label,
                    AE_DECISION_SKIPPED,
                    reason,
                    skipped_space,
                    None,
                    eligible_turns,
                    eligible_seconds,
                )
        except Exception:
            logger.exception(
                "auto-enroll run %s label %s: failed to persist eligibility evidence",
                run_id,
                label,
            )

    created = 0
    matched = 0
    # One roster read per embedding space for the pass, refreshed for the one
    # speaker each write touches: validity is judged against the ledger, so a
    # full re-read per label costs a whole-roster check while the pass holds
    # the auto-enroll lock. Dropped on any failure, as its savepoint rolled back.
    rosters: dict[str, dict[uuid.UUID, np.ndarray]] = {}

    def _refresh(space: str, speaker_id: uuid.UUID) -> None:
        fresh = roster_centroids(session, space, gates, {speaker_id})
        roster = rosters.setdefault(space, {})
        if speaker_id in fresh:
            roster[speaker_id] = fresh[speaker_id]
        else:
            roster.pop(speaker_id, None)

    # The recording a voice saved here came from, stored on the speaker.
    source_media_id = session.scalar(
        select(PipelineRun.media_item_id).where(PipelineRun.id == run_id)
    )
    for label in candidate_labels:
        space, centroid, entries = centroids_by_label[label]
        eligible_turns = len(entries)
        eligible_seconds = sum(usable for _, usable in entries)
        match_result: AutoEnrollMatchResult | None = None

        try:
            with session.begin_nested():
                if _label_has_decision(session, run_id, label):
                    _persist_evidence(
                        session,
                        run_id,
                        label,
                        AE_DECISION_SKIPPED,
                        AE_REASON_EXISTING_DECISION,
                        space,
                        None,
                        eligible_turns,
                        eligible_seconds,
                    )
                    continue

                if space not in rosters:
                    rosters[space] = roster_centroids(session, space, gates)
                match_result = _cosine_match(centroid, rosters[space], entries, gates)
                # The cached roster may predate a correction another session
                # committed during this pass: re-read each winner's samples and
                # match again, until the winner is one already re-read.
                refreshed: set[uuid.UUID] = set()
                while (
                    match_result.matched_speaker_id is not None
                    and match_result.matched_speaker_id not in refreshed
                ):
                    refreshed.add(match_result.matched_speaker_id)
                    _refresh(space, match_result.matched_speaker_id)
                    match_result = _cosine_match(centroid, rosters[space], entries, gates)
                match_speaker_id = match_result.matched_speaker_id

                if match_speaker_id is not None:
                    locked = _lock_speaker(session, match_speaker_id)
                    if locked is None:
                        _persist_evidence(
                            session,
                            run_id,
                            label,
                            AE_DECISION_SKIPPED,
                            AE_REASON_SPEAKER_INACTIVE,
                            space,
                            match_result,
                            eligible_turns,
                            eligible_seconds,
                        )
                        continue
                    decision = record_decision(
                        session,
                        pipeline_run_id=run_id,
                        diarization_label=label,
                        decision=Decision.AUTO_ENROLL,
                        operator=OPERATOR,
                        idempotency_key=auto_enroll_key(run_id, label, cycle),
                        speaker_id=match_speaker_id,
                    )
                    session.add(
                        SpeakerEmbedding(
                            speaker_id=match_speaker_id,
                            embedding_space=space,
                            embedding=centroid,
                            source_pipeline_run_id=run_id,
                            source_diarization_label=label,
                            source_adjudication_decision_id=decision.id,
                        )
                    )
                    session.flush()
                    _persist_evidence(
                        session,
                        run_id,
                        label,
                        AE_DECISION_LINKED,
                        AE_REASON_MATCHED,
                        space,
                        match_result,
                        eligible_turns,
                        eligible_seconds,
                    )
                    _refresh(space, match_speaker_id)
                    matched += 1
                    logger.debug(
                        "auto-enroll run %s label %s: matched existing speaker %s",
                        run_id,
                        label,
                        match_speaker_id,
                    )
                elif match_result.reason in AMBIGUOUS_REASONS:
                    # A candidate passed the cosine bar but did not stand out
                    # (margin or vote): this is probably someone on the roster,
                    # so a new "Voice N" would be a duplicate. Leave the label
                    # for the operator, with the top candidate in the evidence.
                    _persist_evidence(
                        session,
                        run_id,
                        label,
                        AE_DECISION_SKIPPED,
                        match_result.reason,
                        space,
                        match_result,
                        eligible_turns,
                        eligible_seconds,
                    )
                    logger.debug(
                        "auto-enroll run %s label %s: ambiguous (%s), left for review",
                        run_id,
                        label,
                        match_result.reason,
                    )
                else:
                    speaker: Speaker | None = None
                    for _attempt in range(MAX_NAME_RETRIES):
                        name = f"{NAME_PREFIX}{_next_voice_number(session)}"
                        try:
                            with session.begin_nested():
                                # An unnamed voice saved from this recording and
                                # label (migration 0079): the state and its source
                                # are stored here, at the cause.
                                speaker = Speaker(
                                    display_name=name,
                                    is_placeholder=True,
                                    source_media_id=source_media_id,
                                    source_label=label,
                                )
                                session.add(speaker)
                                session.flush()
                            break
                        except IntegrityError:
                            speaker = None
                    if speaker is None:
                        logger.warning(
                            "auto-enroll run %s label %s: naming collision after %d retries",
                            run_id,
                            label,
                            MAX_NAME_RETRIES,
                        )
                        _persist_evidence(
                            session,
                            run_id,
                            label,
                            AE_DECISION_SKIPPED,
                            AE_REASON_NAMING_COLLISION,
                            space,
                            match_result,
                            eligible_turns,
                            eligible_seconds,
                        )
                        continue

                    decision = record_decision(
                        session,
                        pipeline_run_id=run_id,
                        diarization_label=label,
                        decision=Decision.AUTO_ENROLL,
                        operator=OPERATOR,
                        idempotency_key=auto_enroll_key(run_id, label, cycle),
                        speaker_id=speaker.id,
                    )
                    session.add(
                        SpeakerEmbedding(
                            speaker_id=speaker.id,
                            embedding_space=space,
                            embedding=centroid,
                            source_pipeline_run_id=run_id,
                            source_diarization_label=label,
                            source_adjudication_decision_id=decision.id,
                        )
                    )
                    session.flush()
                    _persist_evidence(
                        session,
                        run_id,
                        label,
                        AE_DECISION_CREATED,
                        match_result.reason,
                        space,
                        match_result,
                        eligible_turns,
                        eligible_seconds,
                    )
                    _refresh(space, speaker.id)
                    created += 1
                    logger.debug(
                        "auto-enroll run %s label %s: created speaker %s (%s)",
                        run_id,
                        label,
                        speaker.id,
                        speaker.display_name,
                    )
        except Exception:
            rosters.clear()
            logger.exception(
                "auto-enroll run %s label %s: failed, continuing",
                run_id,
                label,
            )
            try:
                with session.begin_nested():
                    _persist_evidence(
                        session,
                        run_id,
                        label,
                        AE_DECISION_SKIPPED,
                        AE_REASON_EXCEPTION,
                        space,
                        match_result,
                        eligible_turns,
                        eligible_seconds,
                    )
            except Exception:
                logger.exception(
                    "auto-enroll run %s label %s: failed to persist exception evidence",
                    run_id,
                    label,
                )

    # Every label open when the pass began and not enrolled by it.
    skipped = len(unresolved) - created - matched
    logger.info(
        "auto-enroll run %s: %d created, %d matched, %d skipped",
        run_id,
        created,
        matched,
        skipped,
    )
    return AutoEnrollResult(created=created, matched=matched, skipped=skipped)
