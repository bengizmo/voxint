"""The guarded reviewer slot: one adjudication claim per run.

Adjudication is post-hoc — only COMPLETED runs can be claimed, and claiming
never touches the pipeline state machine. The claim rides the same CAS
``revision`` column as pipeline transitions, so a concurrent claim, release,
or (hypothetically) pipeline write can never be lost — one of the writers gets
zero rows and re-reads.

The claim token is an opaque per-claim secret returned to the browser and
required on every mutation. A stale tab holding yesterday's token gets a
:class:`ClaimMismatchError` (HTTP 409 upstream) rather than silently acting on
a slot someone else re-claimed.
"""

import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, TypeVar, cast

from sqlalchemy import CursorResult, event, select, update
from sqlalchemy.orm import Session, SessionTransaction

from voxint.adjudication.review_scope import media_gone, media_gone_text, run_media_shown
from voxint.db.models import MediaItem, PipelineRun, RunStatus


class ClaimUnavailableError(Exception):
    """The run is not claimable: not COMPLETED, actively claimed by someone
    else, or moved concurrently — re-read and re-render."""


class ClaimMismatchError(Exception):
    """The presented claim token does not match the run's live, unexpired
    claim. The tab must re-claim before deciding anything."""


def claim_run(
    session: Session,
    run_id: uuid.UUID,
    *,
    reviewer: str,
    ttl_seconds: int,
) -> uuid.UUID:
    """Claim a COMPLETED run for review; returns the claim token.

    Re-claiming a run the same reviewer already holds issues a fresh token
    (the old tab's token dies with it — exactly one live token per run).
    """
    run = session.execute(
        select(PipelineRun).where(PipelineRun.id == run_id)
    ).scalar_one_or_none()
    if run is None:
        raise ClaimUnavailableError(f"no run {run_id}")
    # Share-lock the recording and read it fresh: moving it to the trash
    # updates this row, so a trash in flight finishes first and is seen here,
    # and a trash that starts later waits for this claim and then ends it
    # (media.executor.end_review_claims). Without the lock a claim racing the
    # trash of an unclaimed run (whose revision the trash does not touch)
    # could land on the trashed recording and block Empty trash. The revision
    # compare-and-set below still guards against a concurrent claim.
    media = session.execute(
        select(MediaItem)
        .where(MediaItem.id == run.media_item_id)
        .with_for_update(read=True)
        .execution_options(populate_existing=True)
    ).scalar_one_or_none()
    gone = media_gone(media) if media is not None else "purged"
    if gone is not None:
        raise ClaimUnavailableError(media_gone_text(gone))
    now = datetime.now(tz=UTC)
    claim_live = (
        run.review_claim_token is not None
        and run.review_claim_expires_at is not None
        and run.review_claim_expires_at > now
    )
    if run.status != RunStatus.COMPLETED.value:
        raise ClaimUnavailableError(f"run {run_id} is {run.status}, not completed")
    if claim_live and run.review_claimed_by != reviewer:
        raise ClaimUnavailableError(
            f"run {run_id} is claimed by {run.review_claimed_by!r}"
        )
    token = uuid.uuid4()
    result = cast(
        CursorResult[Any],
        session.execute(
            update(PipelineRun)
            .where(PipelineRun.id == run_id, PipelineRun.revision == run.revision)
            .values(
                review_claim_token=token,
                review_claimed_by=reviewer,
                review_claimed_at=now,
                review_claim_expires_at=now + timedelta(seconds=ttl_seconds),
                revision=run.revision + 1,
            )
        ),
    )
    if result.rowcount != 1:
        raise ClaimUnavailableError(f"run {run_id} moved concurrently; retry")
    return token


def require_unclaimed(
    session: Session, run_id: uuid.UUID, *, for_update: bool = True
) -> PipelineRun:
    """Lock a completed run and refuse every live claim, including our own."""
    stmt = select(PipelineRun).where(PipelineRun.id == run_id)
    if for_update:
        stmt = stmt.with_for_update()
    run = session.execute(stmt.execution_options(populate_existing=True)).scalar_one_or_none()
    if run is None:
        raise ClaimUnavailableError(f"no run {run_id}")
    if run.status != RunStatus.COMPLETED.value:
        raise ClaimUnavailableError(f"run {run_id} is {run.status}, not completed")
    if (
        run.review_claim_token is not None
        and run.review_claim_expires_at is not None
        and run.review_claim_expires_at > datetime.now(tz=UTC)
    ):
        raise ClaimUnavailableError(
            f"run {run_id} is claimed by {run.review_claimed_by!r} "
            f"until {run.review_claim_expires_at.isoformat()}"
        )
    return run


# What a transaction is known to hold, for the builders of the editor state
# (slice 3): the run ids it locked FOR UPDATE, and whether it is a REPEATABLE
# READ snapshot. Both end with the transaction.
RUN_LOCKS_KEY = "voxint.run_locks"
READ_SNAPSHOT_KEY = "voxint.read_snapshot"


@event.listens_for(Session, "after_transaction_end")
def _forget_transaction_state(session: Session, transaction: SessionTransaction) -> None:
    if transaction.parent is None:
        session.info.pop(RUN_LOCKS_KEY, None)
        session.info.pop(READ_SNAPSHOT_KEY, None)


def holds_run_lock(session: Session, run_id: uuid.UUID) -> bool:
    """Whether this session's transaction locked the run row FOR UPDATE."""
    return session.in_transaction() and run_id in session.info.get(RUN_LOCKS_KEY, set())


def lock_run(session: Session, run_id: uuid.UUID) -> None:
    """Lock the run row FOR UPDATE for the rest of the transaction, the lock
    every review writer takes first, and record that it is held."""
    session.execute(
        select(PipelineRun.id).where(PipelineRun.id == run_id).with_for_update()
    )
    session.info.setdefault(RUN_LOCKS_KEY, set()).add(run_id)


def verify_claim(
    session: Session, run_id: uuid.UUID, token: uuid.UUID, *, for_update: bool = False
) -> PipelineRun:
    """The gate every decision POST passes: run exists, is COMPLETED, and the
    presented token is its live unexpired claim.

    Mutating callers pass ``for_update=True``: the row lock is held until
    their transaction ends, so a concurrent re-claim/release serializes
    against the write — a token that verifies cannot go stale between the
    check and the commit (the re-claim waits, or this verify sees its token).
    """
    stmt = select(PipelineRun).where(PipelineRun.id == run_id)
    if for_update:
        stmt = stmt.with_for_update()
    # Fresh, not the identity map's copy: a session that loaded the run before
    # waiting on the lock must see what the holder committed (a re-match's
    # ``rematch_seq``, #935).
    run = session.execute(stmt.execution_options(populate_existing=True)).scalar_one_or_none()
    if for_update and run is not None:
        session.info.setdefault(RUN_LOCKS_KEY, set()).add(run_id)
    if run is None or run.status != RunStatus.COMPLETED.value:
        raise ClaimMismatchError(f"run {run_id} is not open for review")
    now = datetime.now(tz=UTC)
    if (
        run.review_claim_token != token
        or run.review_claim_expires_at is None
        or run.review_claim_expires_at <= now
    ):
        raise ClaimMismatchError(f"claim on run {run_id} is stale; re-claim")
    return run


@dataclass(frozen=True)
class RematchState:
    """What the editor needs to know about a run's latest re-match (#935):
    the counter a re-match that changed labels bumps, and when the roster
    was last checked successfully (None when never; a failed attempt keeps
    the last good check's time, see ``propagation._stamp``)."""

    seq: int
    checked_at: datetime | None

    def to_json(self) -> dict[str, Any]:
        return {
            "rematchSeq": self.seq,
            "matchedRosterAt": self.checked_at.isoformat() if self.checked_at else None,
        }




def read_rematch_state(session: Session, run_id: uuid.UUID) -> RematchState:
    """The committed re-match state, read by its own statement (never the
    identity map), so a bracketed snapshot sees a commit between reads."""
    row = session.execute(
        select(
            PipelineRun.rematch_seq,
            PipelineRun.matched_roster_at,
        ).where(PipelineRun.id == run_id)
    ).one()
    return RematchState(seq=row[0], checked_at=row[1])


_T = TypeVar("_T")

# How many times an unlocked snapshot is rebuilt when a re-match commits
# while it is being assembled.
SNAPSHOT_RETRIES = 3


def bracketed_snapshot(
    session: Session, run_id: uuid.UUID, build: Callable[[], _T]
) -> tuple[_T, RematchState]:
    """Build a run's labels-and-lines snapshot that no re-match split.

    Reads ``rematch_seq`` before and after *build*; if it moved, a re-match
    committed in between and the snapshot may mix both states, so it is
    rebuilt, at most :data:`SNAPSHOT_RETRIES` times. The state returned is
    the one read before the last build: if the counter is still moving, the
    editor sees an older sequence and refetches on its next heartbeat. A
    response built while the run row is locked ``FOR UPDATE`` never retries,
    since the counter cannot move under that lock.
    """
    before = read_rematch_state(session, run_id)
    result = build()
    for _ in range(SNAPSHOT_RETRIES):
        after = read_rematch_state(session, run_id)
        if after.seq == before.seq:
            break
        before = after
        result = build()
    return result, before


def refresh_run_claim(
    session: Session,
    run_id: uuid.UUID,
    token: uuid.UUID,
    *,
    ttl_seconds: int,
) -> RematchState:
    """Extend the TTL of an active claim without rotating the token, and
    return the run's re-match state from the same statement.

    Used by the heartbeat: a stale tab whose token no longer matches gets
    ClaimMismatchError (409 upstream) and drops to claim-lost state.
    Unlike claim_run this never issues a new token and never bumps revision.
    """
    now = datetime.now(tz=UTC)
    result = cast(
        CursorResult[Any],
        session.execute(
            update(PipelineRun)
            .where(
                PipelineRun.id == run_id,
                PipelineRun.review_claim_token == token,
                PipelineRun.review_claim_expires_at > now,
                PipelineRun.status == RunStatus.COMPLETED.value,
                # A tab left open on a recording that went to the trash (or
                # a claim from before trashing ended claims) cannot keep its
                # claim alive: it would block Empty trash indefinitely.
                run_media_shown(PipelineRun),
            )
            .values(
                review_claim_expires_at=now + timedelta(seconds=ttl_seconds),
            )
            .returning(
                PipelineRun.rematch_seq,
                PipelineRun.matched_roster_at,
            )
            .execution_options(synchronize_session=False)
        ),
    )
    row = cast(tuple[int, datetime | None] | None, result.one_or_none())
    if row is None:
        raise ClaimMismatchError(
            f"claim on run {run_id} is stale or expired; re-claim"
        )
    return RematchState(seq=row[0], checked_at=row[1])


def release_run(session: Session, run_id: uuid.UUID, token: uuid.UUID) -> None:
    """Release a held claim; token must match (idempotent for a dead claim)."""
    run = session.execute(
        select(PipelineRun).where(PipelineRun.id == run_id)
    ).scalar_one_or_none()
    if run is None or run.review_claim_token is None:
        return  # nothing held — release is idempotent
    if run.review_claim_token != token:
        raise ClaimMismatchError(f"claim on run {run_id} is held by another token")
    result = cast(
        CursorResult[Any],
        session.execute(
            update(PipelineRun)
            .where(PipelineRun.id == run_id, PipelineRun.revision == run.revision)
            .values(
                review_claim_token=None,
                review_claimed_by=None,
                review_claimed_at=None,
                review_claim_expires_at=None,
                revision=run.revision + 1,
            )
        ),
    )
    if result.rowcount != 1:
        raise ClaimUnavailableError(f"run {run_id} moved concurrently; retry")
