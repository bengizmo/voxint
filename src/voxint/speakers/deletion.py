"""Permanently delete a speaker that no recording uses (#901).

Archive (``roster.archive_speaker``) is the reversible way to retire a speaker.
Delete is for a speaker nothing keeps: one created by hand and never used, or
one left behind after its recordings were emptied from the trash (the purge in
:mod:`voxint.media.purge_data` deletes a recording's runs, and with them its
rulings, voice samples and match diagnostics, but keeps the speaker).

A speaker is deleted together with its merge family: itself and every speaker
whose ``merged_into_id`` chain reaches it (Ben, 2027-01-01). Every member must
be unused. A member is used when it appears in a table that refuses a DELETE
(the append-only ledgers):

- ``adjudication_decisions``: any ruling naming it, revoked ones included, on
  any recording still in the database (a trashed one too). A purged
  recording's rulings are already gone.
- ``enrichment_producer_runs`` and ``enrichment_candidates`` (and through them
  ``enrichment_candidate_evidence`` and ``profile_review_decisions``): web
  research findings about it.

Nor may any existing run (trashed ones included) still use it for matching: a
``speaker_assignments`` proposal, or a ``match_candidates`` or
``auto_enroll_evidence`` row naming it as the top candidate. Those rows are a
run's record of how its voices were matched; deleting the speaker would leave
the run's diagnostics with holes and nothing re-matches it. The purge's own
orphan test (``purge_data._SPEAKER_REFERENCES``) counts the same tables as
keeping a speaker; keep the two rules in step. A voice sample taken from a
recording that still exists, or a research job still queued or running, also
blocks it. A speaker merged into another one is deleted only with its target,
never by itself.

Its name history (``speaker_name_events``) does not keep it: naming a voice is
not a reason to keep it forever (#935 finding 5). The history has a DELETE
guard (migration 0080) that lets a row go only while the transaction-local
setting ``voxint.delete_speaker_ids`` lists its speaker and no ruling names
that speaker, and a deferred check refuses a commit that removed history but
kept the speaker. :func:`delete_speaker` sets the list for the family and
clears it before returning.

What goes, all in one transaction: each member's voice samples (none of them
from a recording, by the rule above), profile details and notes, finished
research jobs and cached speaker summary; the corpus summary cache; the
family's name events; then the speakers, the deepest alias first and the
target last.

Concurrency: :func:`delete_speaker` waits only for the family's root (the
speaker being deleted), holding nothing, then takes the aliases ``NOWAIT`` in
id order in one statement: a replayed merge, a rename to an alias's name or a
matcher's stale snapshot can lock an alias before the root, so waiting for one
while holding the root could deadlock. A busy alias refuses with
:class:`RosterBusyError`. It then reads the family again and refuses if it
changed, or if the family, a name or the name history differs from what the
operator's confirm showed (``expected_scope``, a fingerprint). It
re-checks every member under the locks, so a reference that committed first
makes it refuse. A merge locks its target ``FOR UPDATE`` too, so none can add a
member while the delete holds the root, and a merge into an alias is refused
because the alias is not active. The
writers that can add one lock the row before writing and re-read it: rulings
(assign, merge, auto-enroll's link) and research-job starts ``FOR SHARE``,
profile edits ``FOR UPDATE``, match diagnostics and auto-enroll evidence ``FOR
KEY SHARE`` (``roster.lock_existing_speakers``). Each waits for the delete,
finds the speaker gone, and refuses or skips it instead of failing on the
foreign key. Each takes its speaker locks before any child row, the order the
delete and ``roster.merge_speakers`` use too: the matcher locks every top
candidate, in id order and in one statement, before it rewrites a run's
assignments (``matching.replace_run_proposals``), so it cannot deadlock with a
merge that moves those assignments.
"""

from __future__ import annotations

import hashlib
import json
import logging
import uuid
from collections.abc import Iterable
from dataclasses import dataclass

from sqlalchemy import select, text
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from voxint.db.models import ResearchJobStatus, Speaker
from voxint.speakers.roster import RosterBusyError, RosterError, RosterNotFoundError

logger = logging.getLogger(__name__)

_ACTIVE_RESEARCH = (ResearchJobStatus.QUEUED.value, ResearchJobStatus.RUNNING.value)


# The merge family of a speaker: itself (depth 0) and every speaker whose
# ``merged_into_id`` chain reaches it. Merges collapse chains to depth 1, but a
# deeper chain left by older data is followed too. The bound stops a corrupt
# cycle from recursing forever; a family that reaches it is refused, never
# truncated (_MAX_DEPTH).
_FAMILY_SQL = text(
    "WITH RECURSIVE family(id, depth) AS ("
    " SELECT id, 0 FROM speakers WHERE id = :speaker"
    " UNION"
    " SELECT s.id, f.depth + 1 FROM speakers s JOIN family f ON s.merged_into_id = f.id"
    " WHERE f.depth < 64"
    ") SELECT id, max(depth) AS depth FROM family GROUP BY id ORDER BY id"
)


_MAX_DEPTH = 64
_TOO_DEEP = (
    "Its merge history is too deep to delete safely. Archive the speaker instead."
)


def _family(session: Session, speaker_id: uuid.UUID) -> dict[uuid.UUID, int]:
    """``{speaker id: depth}`` of ``speaker_id``'s merge family, or ``{}``
    when the speaker does not exist."""
    return {
        row.id: int(row.depth)
        for row in session.execute(_FAMILY_SQL, {"speaker": speaker_id})
    }


@dataclass(frozen=True)
class _Shown:
    """One member as a confirm shows it: its name and name-change count."""

    speaker_id: uuid.UUID
    display_name: str
    events: int


def _shown(session: Session, ids: Iterable[uuid.UUID]) -> dict[uuid.UUID, _Shown]:
    """Names and name-change counts of ``ids``, in one statement, so the
    confirm's text and its fingerprint come from the same snapshot."""
    rows = session.execute(
        text(
            "SELECT s.id, s.display_name,"
            " (SELECT count(*) FROM speaker_name_events e WHERE e.speaker_id = s.id) AS events"
            " FROM speakers s WHERE s.id = ANY(:ids)"
        ),
        {"ids": list(ids)},
    ).all()
    return {row.id: _Shown(row.id, row.display_name, int(row.events)) for row in rows}


def scope_token(shown: dict[uuid.UUID, _Shown]) -> str:
    """A fingerprint of what a confirm showed, which the delete form posts
    back: each member's id and name, and how many name changes it has. A
    merge, a rename or a naming in another tab changes it, so the delete then
    refuses instead of removing something the operator was not shown."""
    payload = json.dumps(
        [[str(m.speaker_id), m.display_name, m.events] for _, m in sorted(shown.items())]
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class SpeakerDeletion:
    """Whether a speaker can be deleted, why not, and what a delete removes."""

    speaker_id: uuid.UUID
    display_name: str
    blockers: tuple[str, ...]
    voice_samples: int
    profile_fields: tuple[str, ...]
    has_notes: bool
    research_jobs: int
    # Names of the speakers merged into this one, deleted with it.
    merged: tuple[str, ...] = ()
    # Rows of name history (namings, renames and their undos) deleted with it.
    name_changes: int = 0
    # The family this preview describes (scope_token), posted back by the
    # confirm so a delete never removes a speaker the operator was not shown.
    scope: str = ""

    @property
    def allowed(self) -> bool:
        return not self.blockers

    @property
    def reason(self) -> str:
        """The first blocker, for a disabled menu item's explanation."""
        return self.blockers[0] if self.blockers else ""

    def removed_items(self) -> list[str]:
        """What a delete removes, in operator words, for the confirm."""
        items: list[str] = []
        if self.name_changes:
            items.append(_plural(self.name_changes, "name change", "name changes"))
        if self.voice_samples:
            items.append(_plural(self.voice_samples, "voice sample", "voice samples"))
        if self.profile_fields:
            fields = [_FIELD_WORDS.get(field, field) for field in self.profile_fields]
            items.append("profile details (" + ", ".join(fields) + ")")
        if self.has_notes:
            items.append("notes")
        if self.research_jobs:
            items.append(
                _plural(
                    self.research_jobs, "past web research attempt", "past web research attempts"
                )
            )
        return items

    def confirm_text(self) -> str:
        items = self.removed_items()
        what = (
            f"This also deletes {'their' if self.merged else 'its'} " + _join(items) + "."
            if items
            else "It has no voice samples or profile details."
        )
        who = self.display_name
        if self.merged:
            who += (
                ", together with "
                + _join(list(self.merged))
                + " (merged into "
                + self.display_name
                + ")"
            )
        return (
            f"Permanently delete {who}? {what} "
            "This cannot be undone. Backups you already made keep their copies."
        )


# Profile fields in the words the profile panel heads them with.
_FIELD_WORDS = {"bio": "role", "affiliation": "organization", "link": "links"}


def _plural(count: int, one: str, many: str) -> str:
    return f"{count} {one if count == 1 else many}"


def _join(items: list[str]) -> str:
    if len(items) <= 2:
        return " and ".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


def _count(session: Session, sql: str, speaker_id: uuid.UUID) -> int:
    return int(session.execute(text(sql), {"speaker": speaker_id}).scalar_one())


def _recordings(session: Session, runs_sql: str, speaker_id: uuid.UUID) -> tuple[int, int]:
    """(not trashed, trashed) recordings owning the runs ``runs_sql`` selects."""
    rows = session.execute(
        text(
            "SELECT m.trashed_at IS NOT NULL AS trashed, count(DISTINCT m.id) AS n"
            " FROM media_items m JOIN pipeline_runs r ON r.media_item_id = m.id"
            f" WHERE r.id IN ({runs_sql}) GROUP BY 1"
        ),
        {"speaker": speaker_id},
    ).all()
    live = sum(int(row.n) for row in rows if not row.trashed)
    trashed = sum(int(row.n) for row in rows if row.trashed)
    return live, trashed


def _blockers(
    session: Session, speaker: Speaker, *, target: Speaker | None = None
) -> list[str]:
    """Why ``speaker`` keeps its family from being deleted. ``target`` is the
    speaker being deleted when ``speaker`` is one merged into it (an alias);
    the reasons then name the alias. The target itself passes ``None``."""
    sid = speaker.id
    archived = (target or speaker).deleted_at is not None
    instead = " Keep it archived." if archived else " Archive the speaker instead."
    if target is None:
        subject, obj = "This speaker", "this speaker"
    else:
        subject = obj = f"{speaker.display_name} (merged into this speaker)"
    reasons: list[str] = []
    if target is None and speaker.merged_into_id is not None:
        reasons.append("This speaker was merged into another speaker.")
        return reasons
    # Recordings that name the speaker: a ruling (any, revoked ones too) or a
    # voice sample taken from one of its runs.
    live, trashed = _recordings(
        session,
        "SELECT pipeline_run_id FROM adjudication_decisions WHERE speaker_id = :speaker"
        " UNION SELECT source_pipeline_run_id FROM speaker_embeddings"
        " WHERE speaker_id = :speaker AND source_pipeline_run_id IS NOT NULL",
        sid,
    )
    if live:
        reasons.append(
            f"{subject} is named in {_plural(live, 'recording', 'recordings')}." + instead
        )
    if trashed:
        reasons.append(
            f"{subject} is named in "
            f"{_plural(trashed, 'recording', 'recordings')} in the trash."
            " Empty the trash first."
        )
    # Recordings whose matching still uses it: a proposal, or a diagnostic row
    # naming it as the top candidate.
    live, trashed = _recordings(
        session,
        "SELECT pipeline_run_id FROM speaker_assignments WHERE speaker_id = :speaker"
        " UNION SELECT pipeline_run_id FROM match_candidates WHERE top_speaker_id = :speaker"
        " UNION SELECT pipeline_run_id FROM auto_enroll_evidence"
        " WHERE top_speaker_id = :speaker",
        sid,
    )
    if live + trashed:
        way_out = (
            "Keep it archived, or empty those recordings from the trash."
            if archived
            else "Archive it instead, or empty those recordings from the trash."
        )
        reasons.append(
            f"Voxint still uses {obj} to match voices in "
            f"{_plural(live + trashed, 'recording', 'recordings')}. {way_out}"
        )
    findings = _count(
        session,
        "SELECT (SELECT count(*) FROM enrichment_candidates WHERE speaker_id = :speaker)"
        " + (SELECT count(*) FROM enrichment_producer_runs WHERE speaker_id = :speaker)",
        sid,
    )
    if findings:
        reasons.append(f"{subject} has web research findings, which Voxint keeps." + instead)
    running = int(
        session.execute(
            text(
                "SELECT count(*) FROM research_jobs WHERE speaker_id = :speaker"
                " AND status = ANY(:active)"
            ),
            {"speaker": sid, "active": list(_ACTIVE_RESEARCH)},
        ).scalar_one()
    )
    if running:
        reasons.append(f"A web research job for {obj} is still running.")
    return reasons


def _members(
    session: Session, speaker: Speaker, family: dict[uuid.UUID, int]
) -> list[Speaker]:
    """The family's other speakers (aliases), by name, then id."""
    alias_ids = [sid for sid in family if sid != speaker.id]
    if not alias_ids:
        return []
    return list(
        session.scalars(
            select(Speaker)
            .where(Speaker.id.in_(alias_ids))
            .order_by(Speaker.display_name, Speaker.id)
            .execution_options(populate_existing=True)
        )
    )


def _family_blockers(
    session: Session, speaker: Speaker, aliases: list[Speaker], family: dict[uuid.UUID, int]
) -> list[str]:
    reasons = _blockers(session, speaker)
    if speaker.merged_into_id is not None:
        return reasons
    if max(family.values(), default=0) >= _MAX_DEPTH:
        return [*reasons, _TOO_DEEP]
    for alias in aliases:
        reasons.extend(_blockers(session, alias, target=speaker))
    return reasons


def _count_in(session: Session, sql: str, ids: list[uuid.UUID]) -> int:
    return int(session.execute(text(sql), {"ids": ids}).scalar_one())


def speaker_deletion(session: Session, speaker: Speaker) -> SpeakerDeletion:
    """Read-only: can ``speaker`` be deleted, and what would go with it (its
    merge family's samples, profile details, research jobs and name history)."""
    family = _family(session, speaker.id) or {speaker.id: 0}
    aliases = _members(session, speaker, family) if speaker.merged_into_id is None else []
    ids = [speaker.id, *(alias.id for alias in aliases)]
    profile_fields = tuple(
        str(field)
        for field in session.execute(
            text(
                "SELECT DISTINCT field FROM speaker_profiles WHERE speaker_id = ANY(:ids)"
                " AND value IS NOT NULL ORDER BY field"
            ),
            {"ids": ids},
        ).scalars()
    )
    shown = _shown(session, ids)
    root = shown.get(speaker.id)
    return SpeakerDeletion(
        speaker_id=speaker.id,
        display_name=root.display_name if root is not None else speaker.display_name,
        blockers=tuple(_family_blockers(session, speaker, aliases, family)),
        voice_samples=_count_in(
            session, "SELECT count(*) FROM speaker_embeddings WHERE speaker_id = ANY(:ids)", ids
        ),
        profile_fields=profile_fields,
        has_notes=any((member.notes or "").strip() for member in (speaker, *aliases)),
        research_jobs=_count_in(
            session, "SELECT count(*) FROM research_jobs WHERE speaker_id = ANY(:ids)", ids
        ),
        merged=tuple(shown[alias.id].display_name for alias in aliases if alias.id in shown),
        name_changes=sum(member.events for member in shown.values()),
        scope=scope_token(shown),
    )


# Ordered so no statement deletes a row something still points at. Each runs
# once for the whole family. None of the tables before the name history has a
# DELETE guard; the blockers above keep every guarded table (and everything
# that points into one) out of the way. The name history's guard (0080) lets
# its rows go for the speakers listed in ``voxint.delete_speaker_ids``.
_DELETES: tuple[tuple[str, str], ...] = (
    # Every corpus summary goes, not only the ones naming this family: a
    # corpus artifact's payload can name any speaker, nothing indexes which,
    # and it is recomputed from its sources on the next read. The purge clears
    # it for the same reason.
    (
        "corpus_analysis_artifacts",
        "DELETE FROM corpus_analysis_artifacts WHERE scope_kind = 'corpus'"
        " OR (scope_kind = 'speaker' AND scope_id = ANY(:ids))",
    ),
    ("research_jobs", "DELETE FROM research_jobs WHERE speaker_id = ANY(:ids)"),
    ("speaker_profiles", "DELETE FROM speaker_profiles WHERE speaker_id = ANY(:ids)"),
    ("speaker_embeddings", "DELETE FROM speaker_embeddings WHERE speaker_id = ANY(:ids)"),
    # One statement for renames and their undos together: an undo points at
    # the rename it voids, and the self-reference is checked at statement end.
    ("speaker_name_events", "DELETE FROM speaker_name_events WHERE speaker_id = ANY(:ids)"),
)
# Accepted gap: another speaker's cached insights (scope_kind = 'speaker') can
# still name a deleted one in its conversation transitions, by name only and
# with no link, until that cache is recomputed. Clearing every speaker cache
# for one delete would cost more than the stale name.

_PERMIT = "SELECT set_config('voxint.delete_speaker_ids', :ids, true)"


def delete_speaker(
    session: Session, speaker_id: uuid.UUID, *, expected_scope: str | None = None
) -> dict[str, int]:
    """Permanently delete a speaker no recording uses, with its merge family,
    inside the caller's transaction. Raises :class:`RosterNotFoundError` for a
    missing speaker and :class:`RosterError` (having deleted nothing) when
    something still keeps a member, or the family, a name or the name history
    changed since the operator's confirm showed it (``expected_scope``, a
    :func:`scope_token`; ``None`` means the speaker alone with no name
    history, all a form from before families were shown could have shown).
    Raises :class:`RosterBusyError` when another writer holds an alias.
    Returns the rows each table lost. The caller commits."""
    family = _family(session, speaker_id)
    if not family:
        raise RosterNotFoundError("speaker not found")
    # The root is the one lock this waits for, holding nothing. The aliases are
    # then taken without waiting: a replayed merge, a rename to an alias's name
    # or a matcher's stale snapshot can lock an alias before the root, and
    # waiting for one while holding the root could deadlock. A busy alias
    # refuses the delete; trying again works once the other writer commits.
    session.execute(
        select(Speaker.id).where(Speaker.id == speaker_id).with_for_update()
    ).all()
    alias_ids = sorted(sid for sid in family if sid != speaker_id)
    if alias_ids:
        try:
            with session.begin_nested():
                session.execute(
                    select(Speaker.id).where(Speaker.id.in_(alias_ids)).order_by(Speaker.id)
                    .with_for_update(nowait=True)
                ).all()
        except OperationalError as exc:
            if getattr(exc.orig, "sqlstate", None) == "55P03":
                raise RosterBusyError(
                    "Another change to this speaker was saving. Nothing was deleted."
                    " Try again."
                ) from exc
            raise
    speaker = session.execute(
        select(Speaker).where(Speaker.id == speaker_id).execution_options(populate_existing=True)
    ).scalar_one_or_none()
    if speaker is None:
        raise RosterNotFoundError("speaker not found")
    if speaker.merged_into_id is not None:
        raise RosterError(
            f"{speaker.display_name} can't be deleted. This speaker was merged into another"
            " speaker."
        )
    current = _family(session, speaker_id)
    if expected_scope is None:
        # A form that posts no scope showed the speaker alone, with no history.
        unchanged = current == family and len(family) == 1 and not _count(
            session, "SELECT count(*) FROM speaker_name_events WHERE speaker_id = :speaker",
            speaker_id,
        )
    else:
        unchanged = current == family and scope_token(_shown(session, family)) == expected_scope
    if not unchanged:
        raise RosterError(
            f"{speaker.display_name} can't be deleted. This speaker changed while you were"
            " deleting it. Reload the page and try again."
        )
    aliases = _members(session, speaker, family) if speaker.merged_into_id is None else []
    blockers = _family_blockers(session, speaker, aliases, family)
    if blockers:
        raise RosterError(f"{speaker.display_name} can't be deleted. {blockers[0]}")
    name = speaker.display_name
    merged = [alias.display_name for alias in aliases]
    for member in (speaker, *aliases):
        session.expunge(member)
    # Deepest alias first, the target last: an alias's merged_into_id points
    # up the chain.
    order = sorted(family, key=lambda sid: (-family[sid], str(sid)))
    ids = list(family)
    counts: dict[str, int] = {}
    # Transaction-local: a failure below leaves the caller to roll back, which
    # drops the setting with everything else. On success it is cleared here, so
    # nothing later in the caller's transaction inherits the permission.
    session.execute(text(_PERMIT), {"ids": ",".join(str(sid) for sid in ids)})
    for table, statement in _DELETES:
        result = session.execute(text(statement), {"ids": ids})
        counts[table] = int(getattr(result, "rowcount", 0) or 0)
    removed = 0
    for sid in order:
        result = session.execute(
            text("DELETE FROM speakers WHERE id = :speaker"), {"speaker": sid}
        )
        removed += int(getattr(result, "rowcount", 0) or 0)
    counts["speakers"] = removed
    session.execute(text(_PERMIT), {"ids": ""})
    logger.info("deleted speaker %s (%r) with %r: %s", speaker_id, name, merged, counts)
    return counts
