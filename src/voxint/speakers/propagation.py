"""Speaker propagation: re-match earlier recordings after the roster changes
(speaker-matching plan, slice 7).

Naming a voice in recording 10 should settle that voice in recordings 1 to 9
without the operator opening them. Label resolution is read-time: a grounded
match candidate resolves an unresolved label, below every ruling. So a
re-match, which re-derives a run's match candidates from today's roster, is
enough; it writes no ruling and no voice sample.

What changes, and what never does:

- Only unresolved and auto-saved labels are re-derived, plus a grounded one
  whose person was archived. A ruled label keeps its rows (the harness export
  reports what the machine showed when the person ruled), and a grounded one
  keeps its person, so a re-match never silently swaps who a voice is. An
  auto-saved voice can gain a "possibly X" candidate. A label whose derived
  rows come out the same is not rewritten.
- Revoking a label ruling (clear, any undo), archiving or restoring a person
  and removing a sample each record a :class:`SpeakerRosterEvent`
  (:func:`note_roster_event`). The event count is part of the fingerprint,
  so those changes reach every run even when the counting samples stay the
  same. Events are never deleted and an insert takes no lock propagation
  holds, so a change and its reversal inside one re-match are still caught,
  and so is an event that commits after a later one.
- Each run records the roster fingerprint it was re-matched against. The
  fingerprint covers every counting sample (its speaker, source recording and
  vector), the matching gates and the matcher version, so anything that
  changes what matching would see marks every run stale.
- A tick reads the fingerprint once. Each run is re-matched, its speaker rows
  locked by the write, and the fingerprint read again before commit: if the
  roster moved meanwhile the run is rolled back and the tick ends, so a run is
  never stamped with a roster it was not scored against. Sample removal locks
  the speaker FOR UPDATE, so it cannot slip in after that second read.
- Only the current run of each shown recording is re-matched: not one a
  re-run replaced, an archived run, a recording in the trash or purged, a run
  under a live review claim while multi-user mode is on (single-operator, a
  claimed run is re-matched and its open editor told through
  ``rematch_seq``), or the tutorial. A lock
  conflict or deadlock is retried on the next tick. Any other failure marks
  the run ``failed:<fingerprint>`` with the roster it was tried against:
  retried once the roster changes again, never in a tight loop.
- A re-match that rewrote at least one label bumps the run's
  ``rematch_seq`` in the same transaction. The open editor compares it with
  the value it last saw: it refetches when it moved, and a speaker write
  posting an older value is refused (``rematch_seen``, #935).

Lock order, binding for every writer of a run's speaker state (#935):

    [auto-enroll advisory LOCK_KEY] -> run row FOR UPDATE -> media row
    FOR SHARE -> speaker rows in id order -> child rows

Propagation try-locks the advisory lock and takes the run row with
``lock_timeout``; auto-enroll takes the advisory lock, then the run. Console
writes take the run row first (``verify_claim(..., for_update=True)``) and
never the advisory lock. A write that moves or deletes a speaker's machine
assignments (archive, merge and sample removal on the Speakers page, and the
console undos that archive the person they made) locks the runs grounded to
that speaker first, in id order (``roster.lock_grounded_runs``), then the
speaker, and bumps those runs' ``rematch_seq``. Under the speaker lock it
re-reads the run set; a run that gained an assignment since is locked NOWAIT
and, if held, the write is refused (``RosterBusyError``), never waited for
while holding the speaker. The console undos already hold their own run, so
they lock the other runs and the speaker NOWAIT too. Other Speakers-page
writes (rename) take speaker rows and never a run row afterwards. A console write
that still loses a deadlock or lock wait is answered 409
``X-Voxint-Conflict: busy`` and retried once by the editor with the same
nonce.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import time
import uuid
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Literal

from sqlalchemy import ColumnElement, and_, func, or_, select, text, update
from sqlalchemy.exc import DBAPIError, InterfaceError, OperationalError
from sqlalchemy.exc import TimeoutError as PoolTimeoutError
from sqlalchemy.orm import Session, sessionmaker

from voxint.adjudication.review_scope import is_current_run, run_media_shown
from voxint.db.models import (
    AppSettings,
    MediaItem,
    PipelineRun,
    RunStatus,
    Speaker,
    SpeakerEmbedding,
    SpeakerRosterEvent,
)
from voxint.speakers.matching import MatchingGates, counting_roster_samples
from voxint.speakers.roster import active_speaker_clause

if TYPE_CHECKING:
    from voxint.adjudication.resolver import LabelState
    from voxint.config import Settings

logger = logging.getLogger(__name__)

# Bump when matching changes in a way the stored candidates should not
# outlive (a new scoring rule, a new eligibility rule).
MATCHER_VERSION = 1
FAILED_PREFIX = "failed:"
# One tick's ceilings: whichever comes first.
BATCH_RUNS = 50
BATCH_SECONDS = 10.0
# Serializes ticks across workers (session-level, on one pinned connection).
PROPAGATE_LOCK_KEY = 0x_564F_5850_524F  # "VOXPRO"
# A re-match never waits long on a lock held by a ruling, merge or restart.
LOCK_TIMEOUT = "5s"
# Lock conflict, deadlock, serialization failure: retry on a later tick.
_RETRYABLE_SQLSTATES = frozenset({"55P03", "40P01", "40001"})


def roster_fingerprint(session: Session, gates: MatchingGates) -> str:
    """A digest of everything matching reads from the roster."""
    spaces = sorted(
        s for s in session.scalars(select(SpeakerEmbedding.embedding_space).distinct()) if s
    )
    entries: list[tuple[str, str, str, str, str]] = []
    for space in spaces:
        for sample in counting_roster_samples(session, space, gates):
            entries.append(
                (
                    space,
                    str(sample.speaker_id),
                    str(sample.embedding_id),
                    str(sample.source_pipeline_run_id),
                    hashlib.sha256(sample.embedding.astype("<f8").tobytes()).hexdigest(),
                )
            )
    entries.sort()
    payload = {
        "matcher": MATCHER_VERSION,
        "gates": dataclasses.asdict(gates),
        # The count, not just the newest id: identity values can commit out of
        # order, so a late commit of a lower id still moves the count.
        "events": list(
            session.execute(
                select(func.count(), func.max(SpeakerRosterEvent.id)).select_from(
                    SpeakerRosterEvent
                )
            ).one()
        ),
        "samples": entries,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def _live_claim(run: PipelineRun, now: datetime) -> bool:
    return (
        run.review_claim_token is not None
        and run.review_claim_expires_at is not None
        and run.review_claim_expires_at > now
    )


def stale_run_ids(
    session: Session, fingerprint: str, limit: int, *, multi_user: bool
) -> list[uuid.UUID]:
    """Completed runs of shown recordings not yet matched against
    *fingerprint*: never successfully checked first, then least recently
    checked. A run whose last attempt failed goes last: it keeps its last
    good check's time (often none), and runs that always fail must not take
    the batch from healthy ones after every roster change.

    With *multi_user* on, a run under a live review claim is left out, so
    claimed runs do not take up the batch: the tick cannot tell whose change
    it carries. Single-operator, a claimed run is re-matched too; its open
    editor picks the change up through ``rematch_seq`` (#935)."""
    conditions = _stale_conditions(fingerprint)
    if multi_user:
        conditions.append(~_claim_live(datetime.now(UTC)))
    query = (
        select(PipelineRun.id)
        .where(*conditions)
        .order_by(
            func.coalesce(
                PipelineRun.matched_roster_fingerprint.startswith(FAILED_PREFIX), False
            ),
            PipelineRun.matched_roster_at.is_not(None),
            PipelineRun.matched_roster_at,
            PipelineRun.id,
        )
        .limit(limit)
    )
    return list(session.scalars(query))


def _stale_conditions(fingerprint: str) -> list[ColumnElement[bool]]:
    return [
        PipelineRun.status == RunStatus.COMPLETED.value,
        is_current_run(PipelineRun),
        run_media_shown(PipelineRun),
        or_(
            PipelineRun.matched_roster_fingerprint.is_(None),
            PipelineRun.matched_roster_fingerprint.not_in(
                [fingerprint, FAILED_PREFIX + fingerprint]
            ),
        ),
    ]


def _claim_live(now: datetime) -> ColumnElement[bool]:
    return and_(
        PipelineRun.review_claim_token.is_not(None),
        PipelineRun.review_claim_expires_at.is_not(None),
        PipelineRun.review_claim_expires_at > now,
    )


def claimed_stale_count(session: Session, gates: MatchingGates) -> int:
    """Recordings not yet matched against today's roster that multi-user
    mode leaves out because someone has them open (for the CLI's report)."""
    fingerprint = roster_fingerprint(session, gates)
    return int(
        session.scalar(
            select(func.count())
            .select_from(PipelineRun)
            .where(*_stale_conditions(fingerprint), _claim_live(datetime.now(UTC)))
        )
        or 0
    )


@dataclass(frozen=True)
class PropagateResult:
    run_id: uuid.UUID
    # "rematched" | "skipped" | "retry" (lock conflict) | "moved" (the roster
    # changed during the re-match) | "busy" (auto-enroll holds the roster) |
    # "failed"
    outcome: str
    labels: int = 0


class PassRunning(Exception):
    """Another propagation pass holds the tick lock."""


class RosterMoved(Exception):
    """The roster changed while a run was being re-matched."""


def propagate_run(
    session: Session,
    run_id: uuid.UUID,
    gates: MatchingGates,
    fingerprint: str,
    *,
    multi_user: bool,
    activity: bool = False,
    tutorial_run_id: uuid.UUID | None = None,
) -> PropagateResult:
    """Re-match one run against the roster *fingerprint* names, in the
    caller's transaction. The caller commits; on an exception it rolls back.
    Raises :class:`RosterMoved` when the roster no longer matches
    *fingerprint* after the write.

    *multi_user*: skip a run under a live claim (see :func:`stale_run_ids`;
    rechecked here under the run lock). *activity*: record a
    ``speaker_recognised`` event for each voice the re-match grounded to a
    person (:func:`_record_recognitions`)."""
    from voxint.adjudication.resolver import Resolution, label_states
    from voxint.speakers.auto_enroll import LOCK_KEY
    from voxint.speakers.reembed import refresh_run_matches

    session.execute(text(f"SET LOCAL lock_timeout = '{LOCK_TIMEOUT}'"))
    # The auto-enroll pass's lock, then the run row: the order auto-enroll
    # and a restart take them, so a re-match never interleaves with either.
    # Not waited for: a pass holding it is writing samples, which will move
    # the roster anyway.
    if not session.execute(text(f"SELECT pg_try_advisory_xact_lock({LOCK_KEY})")).scalar_one():
        return PropagateResult(run_id, "busy")
    run = session.execute(
        select(PipelineRun)
        .where(PipelineRun.id == run_id)
        .with_for_update()
        .execution_options(populate_existing=True)
    ).scalar_one_or_none()
    if (
        run is None
        or run.status != RunStatus.COMPLETED.value
        or (multi_user and _live_claim(run, datetime.now(UTC)))
        or run.matched_roster_fingerprint in (fingerprint, FAILED_PREFIX + fingerprint)
    ):
        return PropagateResult(run_id, "skipped")
    shown = session.scalar(
        select(MediaItem.id).where(MediaItem.id == run.media_item_id).with_for_update(read=True)
    )
    if shown is None or not session.scalar(
        select(run_media_shown(PipelineRun) & is_current_run(PipelineRun)).where(
            PipelineRun.id == run_id
        )
    ):
        return PropagateResult(run_id, "skipped")
    # Read here, under the run lock, so a tutorial seeded since the tick began
    # is still recognised.
    if run_id in (tutorial_run_id, session.scalar(select(AppSettings.tutorial_run_id))):
        # The walkthrough's examples stay as authored; stamp it so it is not
        # picked again.
        _stamp(session, run_id, fingerprint, checked_at="clear")
        return PropagateResult(run_id, "skipped")
    states = label_states(session, run_id, gates=gates)
    grounded = {s.speaker_id for s in states if s.resolution is Resolution.GROUNDED_COSINE}
    active = (
        set(
            session.scalars(
                select(Speaker.id).where(
                    Speaker.id.in_([g for g in grounded if g is not None]),
                    active_speaker_clause(),
                )
            )
        )
        if grounded
        else set()
    )
    # A grounded voice keeps who it is, unless that person left the roster
    # (archived): then the match it stood on is withdrawn rather than left
    # pointing at no one.
    open_labels = {
        s.label
        for s in states
        if s.resolution in (Resolution.UNRESOLVED, Resolution.AUTO_ENROLL)
        or (s.resolution is Resolution.GROUNDED_COSINE and s.speaker_id not in active)
    }
    changed: Collection[str] = ()
    if open_labels:
        changed = refresh_run_matches(
            session, run_id, gates, only_labels=open_labels, skip_unchanged=True
        )
        session.flush()
        # The write above holds its speakers FOR SHARE, so a sample removal
        # (FOR UPDATE on the speaker) now waits for this commit; anything that
        # committed before shows up here.
        if roster_fingerprint(session, gates) != fingerprint:
            raise RosterMoved
        if activity and changed:
            _record_recognitions(session, run, states, gates, fingerprint)
    # A re-match that rewrote a label moves the run's rematch_seq, in this
    # transaction, so an open editor refetches; a no-op one does not.
    _stamp(session, run_id, fingerprint, checked_at="now", bump=bool(changed))
    return PropagateResult(run_id, "rematched", len(changed))


def recognition_key(
    run_id: uuid.UUID, label: str, speaker_id: uuid.UUID, fingerprint: str
) -> str:
    """The activity occurrence key of one recognition: 71 characters however
    long the label, under the column's 200 limit. A repeat tick against the
    same roster writes no second row."""
    digest = hashlib.sha256(
        json.dumps([str(run_id), label, str(speaker_id), fingerprint]).encode()
    ).hexdigest()
    return "rematch:" + digest


def _record_recognitions(
    session: Session,
    run: PipelineRun,
    before: Sequence[LabelState],
    gates: MatchingGates,
    fingerprint: str,
) -> None:
    """One ``speaker_recognised`` event per voice whose effective speaker
    went from no one to a person this re-match grounded it to. Confirmed
    matches only: a new suggestion ("may be") is not announced, and neither
    is a person with no name to show."""
    from voxint.activity import record_speaker_recognised
    from voxint.adjudication.resolver import Resolution, label_states

    had = {s.label: s.speaker_id for s in before}
    for state in label_states(session, run.id, gates=gates):
        if (
            state.resolution is Resolution.GROUNDED_COSINE
            and state.speaker_id is not None
            and state.speaker_name
            and state.label in had
            and had[state.label] is None
        ):
            record_speaker_recognised(
                session,
                run_id=run.id,
                occurrence_key=recognition_key(
                    run.id, state.label, state.speaker_id, fingerprint
                ),
                speaker_name=state.speaker_name,
            )


def _stamp(
    session: Session,
    run_id: uuid.UUID,
    fingerprint: str,
    *,
    checked_at: Literal["now", "keep", "clear"],
    bump: bool = False,
) -> None:
    """Bookkeeping only: ``updated_at`` keeps its value, since media reclaim
    and run durations read it. *bump* moves ``rematch_seq``, the editor's
    signal that the labels changed (never the claim ``revision``).

    *checked_at* sets ``matched_roster_at``, which the editor's "When Voxint
    last checked" reads (#935): ``now`` after a re-match that re-derived the
    labels; ``keep`` after a failed attempt, which re-derived nothing, so the
    last good check's time stands; ``clear`` for the tutorial, whose authored
    reasons no check ever wrote (clearing also mends a 0.56 stamp)."""
    values: dict[str, object] = {
        "matched_roster_fingerprint": fingerprint,
        "updated_at": PipelineRun.updated_at,
    }
    if checked_at == "now":
        values["matched_roster_at"] = datetime.now(UTC)
    elif checked_at == "clear":
        values["matched_roster_at"] = None
    if bump:
        values["rematch_seq"] = PipelineRun.rematch_seq + 1
    session.execute(
        update(PipelineRun)
        .where(PipelineRun.id == run_id)
        .values(values)
        .execution_options(synchronize_session=False)
    )


def note_roster_event(session: Session, reason: str) -> None:
    """Record, in the caller's transaction, a change propagation must see
    that leaves the counting samples alone (see :class:`SpeakerRosterEvent`)."""
    session.add(SpeakerRosterEvent(reason=reason))


def mark_failed(session: Session, run_id: uuid.UUID, fingerprint: str) -> None:
    """Record a failed re-match against *fingerprint* (own transaction)."""
    session.execute(text(f"SET LOCAL lock_timeout = '{LOCK_TIMEOUT}'"))
    status = session.scalar(
        select(PipelineRun.status).where(PipelineRun.id == run_id).with_for_update()
    )
    if status == RunStatus.COMPLETED.value:
        _stamp(session, run_id, FAILED_PREFIX + fingerprint, checked_at="keep")


def _retryable(exc: BaseException) -> bool:
    """Database trouble rather than trouble with this run: a lock conflict,
    a deadlock, a lost connection or an exhausted pool."""
    if isinstance(exc, (OperationalError, InterfaceError, PoolTimeoutError)):
        return True
    if isinstance(exc, DBAPIError):
        return exc.connection_invalidated or (
            getattr(exc.orig, "sqlstate", None) in _RETRYABLE_SQLSTATES
        )
    return False


def propagate_tick(
    factory: sessionmaker[Session],
    gates: MatchingGates,
    *,
    multi_user: bool,
    activity: bool = False,
    tutorial_run_id: uuid.UUID | None = None,
    max_runs: int = BATCH_RUNS,
    max_seconds: float = BATCH_SECONDS,
    raise_when_locked: bool = False,
) -> list[PropagateResult]:
    """One bounded pass. Returns nothing when another tick holds the lock,
    or raises :class:`PassRunning` with *raise_when_locked* (the CLI, which
    must not report a pass it did not run)."""
    with factory() as lock_session:
        # A session-level lock lives on one connection: this session holds
        # that connection for the whole tick and unlocks it at the end.
        conn = lock_session.connection()
        if not conn.execute(
            text(f"SELECT pg_try_advisory_lock({PROPAGATE_LOCK_KEY})")
        ).scalar_one():
            if raise_when_locked:
                raise PassRunning
            return []
        try:
            return _tick(
                factory, gates, tutorial_run_id, max_runs, max_seconds, multi_user, activity
            )
        finally:
            conn.execute(text(f"SELECT pg_advisory_unlock({PROPAGATE_LOCK_KEY})"))
            lock_session.commit()


def _tick(
    factory: sessionmaker[Session],
    gates: MatchingGates,
    tutorial_run_id: uuid.UUID | None,
    max_runs: int,
    max_seconds: float,
    multi_user: bool,
    activity: bool,
) -> list[PropagateResult]:
    with factory() as session:
        fingerprint = roster_fingerprint(session, gates)
        candidates = stale_run_ids(session, fingerprint, max_runs, multi_user=multi_user)
    # The budget starts after selection, and the first run always goes, so a
    # slow roster read on a large library cannot stall propagation.
    started = time.monotonic()
    results: list[PropagateResult] = []
    for run_id in candidates:
        if results and time.monotonic() - started >= max_seconds:
            break
        result = _one(factory, run_id, gates, fingerprint, tutorial_run_id, multi_user, activity)
        results.append(result)
        if result.outcome in ("moved", "busy"):
            # Today's roster is not the one this tick read: the next tick
            # starts over from a fresh fingerprint.
            break
    return results


def _one(
    factory: sessionmaker[Session],
    run_id: uuid.UUID,
    gates: MatchingGates,
    fingerprint: str,
    tutorial_run_id: uuid.UUID | None,
    multi_user: bool,
    activity: bool,
) -> PropagateResult:
    with factory() as session:
        try:
            result = propagate_run(
                session,
                run_id,
                gates,
                fingerprint,
                multi_user=multi_user,
                activity=activity,
                tutorial_run_id=tutorial_run_id,
            )
            session.commit()
            return result
        except RosterMoved:
            session.rollback()
            return PropagateResult(run_id, "moved")
        except Exception as exc:
            session.rollback()
            if _retryable(exc):
                logger.info("speaker propagation: run %s busy (%s); retrying later", run_id, exc)
                return PropagateResult(run_id, "retry")
            logger.exception("speaker propagation: re-matching run %s failed", run_id)
    try:
        with factory() as fail_session:
            mark_failed(fail_session, run_id, fingerprint)
            fail_session.commit()
    except Exception:
        logger.exception("speaker propagation: could not mark run %s failed", run_id)
    return PropagateResult(run_id, "failed")


def tick_from_settings(
    factory: sessionmaker[Session], settings: Settings, *, raise_when_locked: bool = False
) -> list[PropagateResult]:
    """One tick as the beat task and ``voxint speakers propagate --once`` run
    it: the configured gates, multi-user mode and activity setting, and the
    tutorial run from app settings."""
    from voxint.speakers.matching import gates_from_settings

    with factory() as session:
        row = session.get(AppSettings, 1)
        tutorial_run_id = row.tutorial_run_id if row is not None else None
    return propagate_tick(
        factory,
        gates_from_settings(settings),
        multi_user=settings.voxint_multi_user,
        activity=settings.console_activity_enabled,
        tutorial_run_id=tutorial_run_id,
        raise_when_locked=raise_when_locked,
    )


def tick_summary(results: Sequence[PropagateResult]) -> dict[str, int]:
    """Counts for the log line and the CLI."""
    return {
        "rematched": sum(r.outcome == "rematched" for r in results),
        "labels": sum(r.labels for r in results),
        "failed": sum(r.outcome == "failed" for r in results),
        "skipped": sum(r.outcome == "skipped" for r in results),
        "retry": sum(r.outcome in ("retry", "moved", "busy") for r in results),
    }
