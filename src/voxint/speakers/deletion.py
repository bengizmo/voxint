"""Permanently delete a speaker that no recording uses (#901).

Archive (``roster.archive_speaker``) is the reversible way to retire a speaker.
Delete is for a speaker nothing keeps: one created by hand and never used, or
one left behind after its recordings were emptied from the trash (the purge in
:mod:`voxint.media.purge_data` deletes a recording's runs, and with them its
rulings, voice samples and match diagnostics, but keeps the speaker).

A speaker can be deleted only when it appears in none of the tables that
refuse a DELETE (the append-only ledgers):

- ``adjudication_decisions``: any ruling naming it, revoked ones included, on
  any recording still in the database (a trashed one too). A purged
  recording's rulings are already gone.
- ``speaker_name_events``: its name history. Voxint keeps every rename.
- ``enrichment_producer_runs`` and ``enrichment_candidates`` (and through them
  ``enrichment_candidate_evidence`` and ``profile_review_decisions``): web
  research findings about it.

Nor may any existing run (trashed ones included) still use it for matching: a
``speaker_assignments`` proposal, or a ``match_candidates`` or
``auto_enroll_evidence`` row naming it as the top candidate. Those rows are a
run's record of how its voices were matched; deleting the speaker would leave
the run's diagnostics with holes and nothing re-matches it. The purge's own
orphan test (``purge_data._SPEAKER_REFERENCES``) counts the same tables as
keeping a speaker; keep the two rules in step.

It must also not be part of a merge: neither merged into another speaker (a
tombstone the ledger still points at) nor the target other speakers were
merged into (their ``merged_into_id`` points here). A voice sample taken from a
recording that still exists, or a research job still queued or running, also
blocks it.

What goes, all from tables without a guard: its voice samples (none of them
from a recording, by the rule above), its profile details and notes, its
finished research jobs, its cached speaker summary, and the corpus summary
cache.

Concurrency: :func:`delete_speaker` takes the speaker row ``FOR UPDATE`` and
re-checks under it, so a reference that committed first makes it refuse. The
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

import logging
import uuid
from dataclasses import dataclass

from sqlalchemy import select, text
from sqlalchemy.orm import Session

from voxint.db.models import ResearchJobStatus, Speaker
from voxint.speakers.roster import RosterError, RosterNotFoundError

logger = logging.getLogger(__name__)

_ACTIVE_RESEARCH = (ResearchJobStatus.QUEUED.value, ResearchJobStatus.RUNNING.value)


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
        if self.voice_samples:
            items.append(_plural(self.voice_samples, "voice sample", "voice samples"))
        if self.profile_fields:
            items.append("profile details (" + ", ".join(self.profile_fields) + ")")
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
            "This also deletes its " + _join(items) + "."
            if items
            else "It has no voice samples or profile details."
        )
        return (
            f"Permanently delete {self.display_name}? {what} "
            "This cannot be undone. Backups you already made keep their copies."
        )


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


def _blockers(session: Session, speaker: Speaker) -> list[str]:
    sid = speaker.id
    archived = speaker.deleted_at is not None
    instead = " Keep it archived." if archived else " Archive the speaker instead."
    reasons: list[str] = []
    if speaker.merged_into_id is not None:
        reasons.append("This speaker was merged into another speaker.")
        return reasons
    if _count(session, "SELECT count(*) FROM speakers WHERE merged_into_id = :speaker", sid):
        reasons.append("Other speakers were merged into this one, and their history points here.")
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
            f"This speaker is named in {_plural(live, 'recording', 'recordings')}." + instead
        )
    if trashed:
        reasons.append(
            "This speaker is named in "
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
            "Voxint still uses this speaker to match voices in "
            f"{_plural(live + trashed, 'recording', 'recordings')}. {way_out}"
        )
    if _count(session, "SELECT count(*) FROM speaker_name_events WHERE speaker_id = :speaker", sid):
        reasons.append(
            "This speaker has been renamed, and Voxint keeps every name change." + instead
        )
    findings = _count(
        session,
        "SELECT (SELECT count(*) FROM enrichment_candidates WHERE speaker_id = :speaker)"
        " + (SELECT count(*) FROM enrichment_producer_runs WHERE speaker_id = :speaker)",
        sid,
    )
    if findings:
        reasons.append("This speaker has web research findings, which Voxint keeps." + instead)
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
        reasons.append("A web research job for this speaker is still running.")
    return reasons


def speaker_deletion(session: Session, speaker: Speaker) -> SpeakerDeletion:
    """Read-only: can ``speaker`` be deleted, and what would go with it."""
    sid = speaker.id
    profile_fields = tuple(
        str(field)
        for field in session.execute(
            text(
                "SELECT field FROM speaker_profiles WHERE speaker_id = :speaker"
                " AND value IS NOT NULL ORDER BY field"
            ),
            {"speaker": sid},
        ).scalars()
    )
    return SpeakerDeletion(
        speaker_id=sid,
        display_name=speaker.display_name,
        blockers=tuple(_blockers(session, speaker)),
        voice_samples=_count(
            session, "SELECT count(*) FROM speaker_embeddings WHERE speaker_id = :speaker", sid
        ),
        profile_fields=profile_fields,
        has_notes=bool((speaker.notes or "").strip()),
        research_jobs=_count(
            session, "SELECT count(*) FROM research_jobs WHERE speaker_id = :speaker", sid
        ),
    )


# Ordered so no statement deletes a row something still points at. None of
# these tables has a DELETE guard; the blockers above keep every guarded table
# (and everything that points into one) out of the way.
_DELETES: tuple[tuple[str, str], ...] = (
    # Every corpus summary goes, not only the ones naming this speaker: a
    # corpus artifact's payload can name any speaker, nothing indexes which,
    # and it is recomputed from its sources on the next read. The purge clears
    # it for the same reason.
    (
        "corpus_analysis_artifacts",
        "DELETE FROM corpus_analysis_artifacts WHERE scope_kind = 'corpus'"
        " OR (scope_kind = 'speaker' AND scope_id = :speaker)",
    ),
    ("research_jobs", "DELETE FROM research_jobs WHERE speaker_id = :speaker"),
    ("speaker_profiles", "DELETE FROM speaker_profiles WHERE speaker_id = :speaker"),
    ("speaker_embeddings", "DELETE FROM speaker_embeddings WHERE speaker_id = :speaker"),
    ("speakers", "DELETE FROM speakers WHERE id = :speaker"),
)
# Accepted gap: another speaker's cached insights (scope_kind = 'speaker') can
# still name this one in its conversation transitions, by name only and with
# no link, until that cache is recomputed. Clearing every speaker cache for one
# delete would cost more than the stale name.


def delete_speaker(session: Session, speaker_id: uuid.UUID) -> dict[str, int]:
    """Permanently delete a speaker no recording uses, inside the caller's
    transaction. Raises :class:`RosterNotFoundError` for a missing speaker and
    :class:`RosterError` (having deleted nothing) when something still keeps it.
    Returns the rows each statement removed. The caller commits."""
    session.execute(select(Speaker.id).where(Speaker.id == speaker_id).with_for_update())
    speaker = session.execute(
        select(Speaker).where(Speaker.id == speaker_id).execution_options(populate_existing=True)
    ).scalar_one_or_none()
    if speaker is None:
        raise RosterNotFoundError("speaker not found")
    blockers = _blockers(session, speaker)
    if blockers:
        raise RosterError(f"{speaker.display_name} can't be deleted. {blockers[0]}")
    name = speaker.display_name
    session.expunge(speaker)
    counts: dict[str, int] = {}
    for table, statement in _DELETES:
        result = session.execute(text(statement), {"speaker": speaker_id})
        counts[table] = int(getattr(result, "rowcount", 0) or 0)
    logger.info("deleted speaker %s (%r): %s", speaker_id, name, counts)
    return counts
