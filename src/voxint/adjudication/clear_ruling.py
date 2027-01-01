"""Clear a voice's ruling: take back the operator's rulings on it (issue #901 item 7).

Undo takes a ruling back only inside its window. After that the operator could
change a ruling but never return the voice to how Voxint had it. A clear does
that, by appending a REVOKE for each of the operator's live label-scope rulings
in one transaction. The resolver drops every voided ruling and its REVOKE, so
the voice then reads as it did before the operator ruled on it. Segment and
word-range rulings are not touched.

**What is taken back.** The operator's live rulings newer than the voice's
newest live auto-save (``auto_enroll``), or all of its live rulings when it has
no auto-save. The auto-save itself is never revoked: the voice returns to it,
which is how Voxint matched the voice. Auto-enrollment skips a label that
already has a ruling, so an auto-save always sits below every operator ruling
it could revive under. Without an auto-save the voice reads as never ruled on:
a grounded machine match shows again, otherwise the voice is back in the review
queue. Revoking only the newest ruling would bring an older one back, so every
ruling above the auto-save goes.

**When it is refused.** Each ruling being taken back must be safe to take back
at any time: "Not a person" (exclude), "Can't tell" (unknown), or an assign to
a person who already existed. It is refused when one of them is an assign that
saved the voice as a new person (a voice sample was taken from it, as
:func:`undo_enrollment` handles), or an assign a merge or a rename wrote (each
has its own undo). Taking those back means deleting a sample or reversing a
name, which only their undo paths do. It is refused too when the auto-save it
would return to names a person archived since: the voice would be attributed
to someone no longer on the roster.

A clear cannot itself be undone: a REVOKE of a REVOKE resurrects nothing. The
console therefore asks for confirmation and offers no undo toast.

The caller holds the run's claim lock (``verify_claim(..., for_update=True)``),
the same lock every label ruling and undo takes, so a clear serializes with a
concurrent ruling or a second clear on the same run.
"""

import re
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.orm import Session

from voxint.adjudication.ledger import ConflictingReplayError, record_decision
from voxint.adjudication.resolver import active_label_ruling
from voxint.adjudication.voice_names import placeholder_name, unnamed_placeholder_ids
from voxint.db.models import (
    AdjudicationDecision,
    Decision,
    Speaker,
    SpeakerEmbedding,
    SpeakerNameEvent,
)
from voxint.speakers.roster import canonicalize, is_active, merge_map

# The REVOKE rows one clear writes are keyed
# ``clear:<run id>:<label>:<nonce>:<decision id>``: one per ruling it takes
# back, all sharing the request's prefix, so a retried request finds them (by
# run and label, then prefix) and replays. The nonce may not contain ":", so
# one prefix can never be the start of another request's.
CLEAR_KEY_PREFIX = "clear:"
NONCE_PATTERN = r"^[A-Za-z0-9_-]{8,64}$"

_STILL_WORKS = " You can still use Reassign to… or Not a person."

_OPERATOR_RULINGS = frozenset(
    {Decision.ASSIGN.value, Decision.EXCLUDE.value, Decision.UNKNOWN.value}
)


class ClearRulingError(Exception):
    """The ruling cannot be cleared."""


class ClearRefusedError(ClearRulingError):
    """A ruling the clear would take back is not safe to take back this way."""


class ClearStaleError(ClearRulingError):
    """The voice changed since the console showed it."""


@dataclass(frozen=True)
class ClearView:
    """What the console needs to offer "Clear my ruling" on one voice.

    ``decision_id`` is the voice's effective ruling, echoed back as the
    optimistic-concurrency token; ``blocked`` is why the server would refuse,
    or None when it would clear. ``auto_saved`` is set when the voice returns
    to an auto-save, and ``returns_to`` is then the name of the person it
    returns to, or None for an unnamed auto-saved voice."""

    decision_id: uuid.UUID
    blocked: str | None
    auto_saved: bool = False
    returns_to: str | None = None


def clear_ruling_shape(view: ClearView | None) -> dict[str, object] | None:
    """A voice's ``clearRuling`` field in the console's label-state JSON."""
    if view is None:
        return None
    return {
        "decisionId": str(view.decision_id),
        "blocked": view.blocked,
        "autoSaved": view.auto_saved,
        "returnsTo": view.returns_to,
    }


@dataclass(frozen=True)
class ClearOutcome:
    revoked_decision_ids: tuple[uuid.UUID, ...]
    is_replay: bool


@dataclass(frozen=True)
class _Plan:
    """One voice's clear: the rulings it takes back (newest first) and the
    auto-save it returns to, if any."""

    revoke: list[AdjudicationDecision]
    auto_save: AdjudicationDecision | None


def _live_rulings(
    session: Session, run_id: uuid.UUID, label: str | None = None
) -> dict[str, list[AdjudicationDecision]]:
    """Every live label-scope ruling per label, newest first.

    "Live" is the resolver's own :func:`active_label_ruling`: not a REVOKE and
    not voided by one. The first row per label is the effective ruling."""
    query = select(AdjudicationDecision).where(
        AdjudicationDecision.pipeline_run_id == run_id,
        active_label_ruling(AdjudicationDecision),
    )
    if label is not None:
        query = query.where(AdjudicationDecision.diarization_label == label)
    rows = session.execute(
        query.order_by(
            AdjudicationDecision.diarization_label,
            AdjudicationDecision.created_at.desc(),
            AdjudicationDecision.id.desc(),
        )
    ).scalars()
    out: dict[str, list[AdjudicationDecision]] = {}
    for row in rows:
        out.setdefault(row.diarization_label, []).append(row)
    return out


def _plan(rulings: Sequence[AdjudicationDecision]) -> _Plan:
    """The rulings above the newest auto-save, and that auto-save."""
    revoke: list[AdjudicationDecision] = []
    for row in rulings:
        if row.decision == Decision.AUTO_ENROLL.value:
            return _Plan(revoke=revoke, auto_save=row)
        revoke.append(row)
    return _Plan(revoke=revoke, auto_save=None)


def _refusals(session: Session, rulings: Sequence[AdjudicationDecision]) -> dict[uuid.UUID, str]:
    """Why each ruling that may not be taken back can't be, by its id."""
    ids = [row.id for row in rulings]
    if not ids:
        return {}
    # An enrolment is recognised by the voice sample taken from it. If the
    # operator deleted that sample on the Speakers page, the enrolment reads as
    # a plain assign and may be cleared, leaving the person with no sample and
    # this ruling gone. Accepted (#901 review): the person stays on the roster,
    # where the operator can archive them, and nothing else depends on it.
    sampled = set(
        session.execute(
            select(SpeakerEmbedding.source_adjudication_decision_id).where(
                SpeakerEmbedding.source_adjudication_decision_id.in_(ids)
            )
        ).scalars()
    )
    renamed = {
        event.decision_id: event
        for event in session.scalars(
            select(SpeakerNameEvent).where(SpeakerNameEvent.decision_id.in_(ids))
        )
    }
    out: dict[uuid.UUID, str] = {}
    for row in rulings:
        if row.decision not in _OPERATOR_RULINGS:  # pragma: no cover - _plan stops first
            reason = "This voice has a ruling a clear can't take back."
        elif row.idempotency_key.startswith("merge:"):
            reason = (
                "Your ruling came from merging voices. To change it, undo the merge or merge again."
            )
        elif row.id in sampled:
            reason = (
                "Your ruling saved this voice as a new person, and clearing it would"
                " leave their voice sample behind."
            )
        elif row.id in renamed and renamed[row.id].placeholder:
            reason = _naming_reason(session, renamed[row.id])
        elif row.id in renamed:
            reason = "Your ruling came with renaming a person."
        else:
            continue
        out[row.id] = f"Can't clear this ruling. {reason}{_STILL_WORKS}"
    return out


def _naming_reason(session: Session, event: SpeakerNameEvent) -> str:
    """Why a ruling that named a saved voice isn't cleared (#935): its undo
    takes it back while it can, and after that the Speakers page."""
    # Imported here: naming imports the resolver, which this module's
    # callers load first.
    from voxint.adjudication.naming import undo_eligibility

    if undo_eligibility(session, event, event.pipeline_run_id) is None:
        return "Your ruling named this voice. Use Undo naming to take it back."
    return (
        "Your ruling named this voice, and it can't be undone any more. To change "
        f"the name, rename {event.new_name} on the Speakers page."
    )


@dataclass(frozen=True)
class _Target:
    """The person an auto-save returns a voice to: ``name`` is None for an
    unnamed "Voice N", which the console names by its own rule."""

    name: str | None
    archived: bool


def _targets(
    session: Session, plans: Mapping[str, _Plan], *, lock: bool = False
) -> dict[str, _Target]:
    """Per label, the canonical person its auto-save names, in a fixed number
    of queries for every voice. ``lock`` takes each person FOR SHARE, as the
    decide route does, so an archive (FOR UPDATE) can't slip in between the
    check and the write."""
    saved = {
        label: plan.auto_save.speaker_id
        for label, plan in plans.items()
        if plan.auto_save is not None and plan.auto_save.speaker_id is not None
    }
    if not saved:
        return {}
    tombstones = merge_map(session)
    canonical = {label: canonicalize(sid, tombstones) for label, sid in saved.items()}
    query = select(Speaker).where(Speaker.id.in_(set(canonical.values())))
    if lock:
        query = query.with_for_update(read=True)
    speakers = {speaker.id: speaker for speaker in session.execute(query).scalars()}
    unnamed = unnamed_placeholder_ids(
        session, [sid for sid, sp in speakers.items() if placeholder_name(sp.display_name)]
    )
    return {
        label: _Target(
            name=None if sid in unnamed else speaker.display_name,
            archived=not is_active(speaker),
        )
        for label, sid in canonical.items()
        if (speaker := speakers.get(sid)) is not None
    }


def _archived_reason(target: _Target | None) -> str | None:
    """Why a clear may not return a voice to an archived auto-saved person:
    the voice would be attributed to someone no longer on the roster."""
    if target is None or not target.archived:
        return None
    who = (
        f"Voxint's match, {target.name}, is archived."
        if target.name
        else "The voice Voxint saved automatically is archived."
    )
    return (
        f"Can't clear this ruling. {who} Restore them on the Speakers page,"
        " or use Reassign to… or Not a person."
    )


def clear_views(session: Session, run_id: uuid.UUID) -> dict[str, ClearView]:
    """Per label, whether "Clear my ruling" applies and why it might be refused.

    Only a voice with an operator ruling above any auto-save has an entry; an
    auto-saved or unruled voice has none. ``blocked`` gives the newest refused
    ruling's reason, as :func:`clear_label_ruling` would."""
    plans = {
        label: plan
        for label, rows in _live_rulings(session, run_id).items()
        if (plan := _plan(rows)).revoke
    }
    refusals = _refusals(session, [row for plan in plans.values() for row in plan.revoke])
    targets = _targets(session, plans)
    return {
        label: ClearView(
            decision_id=plan.revoke[0].id,
            blocked=next((refusals[row.id] for row in plan.revoke if row.id in refusals), None)
            or _archived_reason(targets.get(label)),
            auto_saved=plan.auto_save is not None,
            returns_to=target.name if (target := targets.get(label)) else None,
        )
        for label, plan in plans.items()
    }


def clear_label_ruling(
    session: Session,
    run_id: uuid.UUID,
    label: str,
    *,
    expected_decision_id: uuid.UUID,
    operator: str,
    nonce: str,
    user_id: uuid.UUID | None = None,
) -> ClearOutcome:
    """Revoke the operator's live label rulings of ``label`` above any
    auto-save; the caller owns the transaction and holds the run lock.

    ``expected_decision_id`` is the effective ruling the console showed: a
    newer ruling, an undo or another clear since then is a stale request.
    Replaying ``nonce`` for the same run and label returns the clear it
    already made."""
    if re.fullmatch(NONCE_PATTERN, nonce) is None:
        raise ClearRulingError("this request is malformed; reload the page and try again")
    prefix = f"{CLEAR_KEY_PREFIX}{run_id}:{label}:{nonce}:"
    earlier = list(
        session.execute(
            select(AdjudicationDecision).where(
                AdjudicationDecision.pipeline_run_id == run_id,
                AdjudicationDecision.diarization_label == label,
                AdjudicationDecision.decision == Decision.REVOKE.value,
                AdjudicationDecision.idempotency_key.startswith(prefix, autoescape=True),
            )
        ).scalars()
    )
    if earlier:
        if expected_decision_id not in {row.voids_decision_id for row in earlier}:
            raise ConflictingReplayError(nonce)
        return ClearOutcome(
            revoked_decision_ids=tuple(
                row.voids_decision_id for row in earlier if row.voids_decision_id
            ),
            is_replay=True,
        )

    plan = _plan(_live_rulings(session, run_id, label).get(label, []))
    if not plan.revoke:
        raise ClearStaleError(
            "This voice has no ruling to clear now. Reload the page to see it as it is."
        )
    if plan.revoke[0].id != expected_decision_id:
        raise ClearStaleError(
            "This voice was changed since the page showed it. Reload the page and try again."
        )
    refusals = _refusals(session, plan.revoke)
    refused = next(
        (refusals[row.id] for row in plan.revoke if row.id in refusals), None
    ) or _archived_reason(_targets(session, {label: plan}, lock=True).get(label))
    if refused is not None:
        raise ClearRefusedError(refused)
    for row in plan.revoke:
        record_decision(
            session,
            pipeline_run_id=run_id,
            diarization_label=label,
            decision=Decision.REVOKE,
            operator=operator,
            idempotency_key=f"{prefix}{row.id}",
            voids_decision_id=row.id,
            user_id=user_id,
        )
    session.flush()
    return ClearOutcome(revoked_decision_ids=tuple(row.id for row in plan.revoke), is_replay=False)
