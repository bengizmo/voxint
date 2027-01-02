"""Delete everything of a purged recording from the database (#901, ADR 0007).

Emptying the trash deletes a recording's audio files first (the purge journal
in :mod:`voxint.media.purge`), then calls :func:`delete_recording_data` in the
same transaction that marks the item purged. The admin command
``voxint media finish-purges`` calls it for items purged before this rule,
whose files are already gone.

What goes: every run of the recording and everything hanging off a run
(transcripts, word marks, rulings, splits, annotations, saved quotes, run
assets, translations, clean-ups, search and voice indexes, jobs, activity and
notifications), the voice samples taken from it, the enrichment candidates and
evidence drawn from it, its source metadata, the project and speaker summary
caches that could quote it, and an unnamed "Voice N" speaker that only it used
(archived, since its name history must stay). The media row stays as a
tombstone with its identifying columns scrubbed, so a link to it still answers
"deleted" and the purge journal keeps its history.

What stays: named speakers and their samples from other recordings, accepted
speaker-profile values (they belong to the speaker), speaker name history,
accepted project correction rules, and voice samples with no recorded source.

Eight tables reject DELETE with a trigger. Migration 0076 lets a DELETE through
only for a row of the recording named in the transaction-local setting
``voxint.purge_media_id``, which this function sets first.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field

from sqlalchemy import text
from sqlalchemy.orm import Session

from voxint.adjudication.voice_names import placeholder_name, unnamed_placeholder_ids

TOMBSTONE_PREFIX = "voxint-purged:"

# (table, label, whether a running job blocks the purge). Embedding and
# synthdetect jobs have no outside effect and are fenced by their terminal CAS,
# so a running one (possibly a dead worker's, which they never sweep) is
# deleted like a queued one; the worker's late write then fails harmlessly.
_JOB_TABLES: tuple[tuple[str, str, bool], ...] = (
    ("cleanup_jobs", "a clean-up", True),
    ("translation_jobs", "a translation", True),
    ("run_asset_jobs", "a summary or other run asset", True),
    ("embedding_jobs", "a search index job", False),
    ("synthdetect_jobs", "a synthetic-voice check", False),
)

_RUNS = "(SELECT id FROM pipeline_runs WHERE media_item_id = :media)"
_SEGMENTS = f"(SELECT id FROM transcript_segments WHERE pipeline_run_id IN {_RUNS})"
_PRODUCERS = f"(SELECT id FROM enrichment_producer_runs WHERE pipeline_run_id IN {_RUNS})"
_METADATA = "(SELECT id FROM media_source_metadata WHERE media_item_id = :media)"
# Evidence drawn from the recording: it cites one of its lines (live or
# detached) or its source metadata.
_FROM_RECORDING = (
    f"(e.transcript_segment_id IN {_SEGMENTS} OR e.original_transcript_segment_id IN"
    f" {_SEGMENTS} OR e.source_metadata_id IN {_METADATA})"
)
# A candidate about a speaker (not a voice of the recording) whose every piece
# of evidence comes from the recording, and that no profile field currently
# holds: nothing else supports it, so its value is the recording's content. One
# a profile field holds stays with the speaker, like the value itself.
_SOLE_SOURCE_CANDIDATES = (
    "SELECT c.id FROM enrichment_candidates c WHERE c.pipeline_run_id IS NULL"
    " AND EXISTS (SELECT 1 FROM enrichment_candidate_evidence e"
    f"  WHERE e.candidate_id = c.id AND {_FROM_RECORDING})"
    " AND NOT EXISTS (SELECT 1 FROM enrichment_candidate_evidence e"
    f"  WHERE e.candidate_id = c.id AND NOT COALESCE({_FROM_RECORDING}, false))"
    " AND NOT EXISTS (SELECT 1 FROM speaker_profiles p WHERE p.accepted_candidate_id = c.id)"
)
# The candidates the purge deletes: those about the recording's voices, and the
# sole-source ones, listed in :sole by delete_recording_data.
_ALL_CANDIDATES = (
    f"(SELECT id FROM enrichment_candidates WHERE pipeline_run_id IN {_RUNS}"
    " OR id = ANY(CAST(:sole AS uuid[])))"
)

# Ordered so no statement deletes a row something still points at. One DELETE
# per table covers every run at once, so self-references inside a table (a
# REVOKE voiding a ruling, a superseded generation) are checked at statement
# end, when both rows are gone.
_DELETES: tuple[tuple[str, str], ...] = (
    (
        "speaker_embeddings",
        f"DELETE FROM speaker_embeddings WHERE source_pipeline_run_id IN {_RUNS}"
        " OR source_adjudication_decision_id IN"
        f" (SELECT id FROM adjudication_decisions WHERE pipeline_run_id IN {_RUNS})",
    ),
    (
        "enrichment_candidate_evidence",
        "DELETE FROM enrichment_candidate_evidence"
        f" WHERE candidate_id IN {_ALL_CANDIDATES}"
        f" OR transcript_segment_id IN {_SEGMENTS}"
        f" OR original_transcript_segment_id IN {_SEGMENTS}"
        f" OR source_metadata_id IN {_METADATA}",
    ),
    (
        "profile_review_decisions",
        f"DELETE FROM profile_review_decisions WHERE candidate_id IN {_ALL_CANDIDATES}",
    ),
    (
        "research_jobs",
        f"DELETE FROM research_jobs WHERE pipeline_run_id IN {_RUNS}"
        f" OR producer_run_id IN {_PRODUCERS}",
    ),
    (
        "enrichment_candidates",
        f"DELETE FROM enrichment_candidates WHERE id IN {_ALL_CANDIDATES}",
    ),
    (
        "enrichment_producer_runs",
        f"DELETE FROM enrichment_producer_runs WHERE id IN {_PRODUCERS}",
    ),
    (
        "media_source_metadata",
        "DELETE FROM media_source_metadata WHERE media_item_id = :media",
    ),
    ("cleanup_jobs", f"DELETE FROM cleanup_jobs WHERE pipeline_run_id IN {_RUNS}"),
    ("translation_jobs", f"DELETE FROM translation_jobs WHERE pipeline_run_id IN {_RUNS}"),
    ("run_asset_jobs", f"DELETE FROM run_asset_jobs WHERE pipeline_run_id IN {_RUNS}"),
    ("run_cleanups", f"DELETE FROM run_cleanups WHERE pipeline_run_id IN {_RUNS}"),
    ("run_translations", f"DELETE FROM run_translations WHERE pipeline_run_id IN {_RUNS}"),
    (
        "run_enrichment_assets",
        f"DELETE FROM run_enrichment_assets WHERE pipeline_run_id IN {_RUNS}",
    ),
    # Rulings go before the segments: a segment's ON DELETE SET NULL would
    # otherwise try to detach a ruling, which the ledger refuses without a
    # REVOKE.
    (
        "adjudication_decisions",
        f"DELETE FROM adjudication_decisions WHERE pipeline_run_id IN {_RUNS}",
    ),
    # Cascades: word marks, review states, split boundaries, annotations and
    # their tag links, saved quotes, learned-correction evidence.
    (
        "transcript_segments",
        f"DELETE FROM transcript_segments WHERE pipeline_run_id IN {_RUNS}",
    ),
    # A suggested correction learned only from these lines goes with them, as
    # when an edit is undone (learned_corrections._retract_evidence). Accepted
    # rules are the operator's and stay.
    (
        "learned_corrections",
        "DELETE FROM learned_corrections c WHERE c.status = 'suggested'"
        " AND c.id = ANY(CAST(:learned AS uuid[]))"
        " AND NOT EXISTS (SELECT 1 FROM learned_correction_evidence e"
        "  WHERE e.learned_correction_id = c.id)",
    ),
    ("synthdetect_scores", f"DELETE FROM synthdetect_scores WHERE pipeline_run_id IN {_RUNS}"),
    ("diarization_turns", f"DELETE FROM diarization_turns WHERE pipeline_run_id IN {_RUNS}"),
    (
        "speaker_assignments",
        f"DELETE FROM speaker_assignments WHERE pipeline_run_id IN {_RUNS}",
    ),
    ("stage_runs", f"DELETE FROM stage_runs WHERE pipeline_run_id IN {_RUNS}"),
    ("audio_chunks", f"DELETE FROM audio_chunks WHERE pipeline_run_id IN {_RUNS}"),
    ("audio_artifacts", f"DELETE FROM audio_artifacts WHERE pipeline_run_id IN {_RUNS}"),
    # Cascades: activity events, notification deliveries, auto-enroll
    # evidence, match candidates, embedding and synthdetect jobs, segment
    # embeddings. SET NULL: the tutorial pointer, benchmark items.
    ("pipeline_runs", "DELETE FROM pipeline_runs WHERE media_item_id = :media"),
)

# Every table that can name a speaker. A placeholder still named by any of
# these after the deletes is used elsewhere and stays. Deleting a speaker by
# hand (speakers.deletion, #901) follows the same list: the rows a recording
# or a ledger owns (rulings, assignments, match diagnostics, research findings)
# block it, and the speaker's own rows (profile, research jobs, voice samples
# of no recording) go with it, for every member of its merge family
# (``merged_into_id``, #935). Its name history (``speaker_name_events``, not
# listed here) goes with a hand delete too, but never with a purge: the
# history's delete guard (0080) ignores the purge's setting. A table added
# here needs a decision there too.
_SPEAKER_REFERENCES: tuple[tuple[str, str], ...] = (
    ("speaker_embeddings", "speaker_id"),
    ("speaker_assignments", "speaker_id"),
    ("adjudication_decisions", "speaker_id"),
    ("match_candidates", "top_speaker_id"),
    ("auto_enroll_evidence", "top_speaker_id"),
    ("enrichment_candidates", "speaker_id"),
    ("enrichment_producer_runs", "speaker_id"),
    ("research_jobs", "speaker_id"),
    ("speaker_profiles", "speaker_id"),
    ("speakers", "merged_into_id"),
)


class PurgeBlocked(Exception):
    """The recording is still in use; nothing was deleted."""


@dataclass
class PurgeCounts:
    """How many rows each statement removed, for the CLI's report and tests."""

    rows: dict[str, int] = field(default_factory=dict)
    archived_speakers: list[uuid.UUID] = field(default_factory=list)


def purge_blockers(session: Session, media_id: uuid.UUID) -> list[str]:
    """What still uses the recording. Locks its runs and their open jobs, so a
    worker's claim (an UPDATE from queued to running) waits for this
    transaction and then finds no row."""
    params = {"media": media_id}
    reasons: list[str] = []
    runs = session.execute(
        text(
            "SELECT status, review_claim_expires_at > now() AS claimed"
            " FROM pipeline_runs WHERE media_item_id = :media FOR UPDATE"
        ),
        params,
    ).all()
    if any(row.status not in ("completed", "failed", "cancelled") for row in runs):
        reasons.append("a run is still processing")
    if any(row.claimed for row in runs):
        reasons.append("someone has it open for review")
    for table, label, blocks in _JOB_TABLES:
        statuses = session.execute(
            text(
                f"SELECT status FROM {table} WHERE pipeline_run_id IN {_RUNS}"
                " AND status IN ('queued', 'running') FOR UPDATE"
            ),
            params,
        ).scalars()
        if blocks and "running" in set(statuses):
            reasons.append(f"{label} is running")
    # Lock the producer runs too: a research job inserted through one must wait
    # for this transaction (its foreign key needs the row), then fail.
    session.execute(
        text(f"SELECT id FROM enrichment_producer_runs WHERE id IN {_PRODUCERS} FOR UPDATE"),
        params,
    )
    research = session.execute(
        text(
            f"SELECT status FROM research_jobs WHERE (pipeline_run_id IN {_RUNS}"
            f" OR producer_run_id IN {_PRODUCERS}) AND status IN ('queued', 'running')"
            " FOR UPDATE"
        ),
        params,
    ).scalars()
    if "running" in set(research):
        reasons.append("a speaker research job is running")
    return reasons


def stop_running_jobs(session: Session, media_id: uuid.UUID) -> None:
    """Ask the recording's running clean-up, translation, run-asset and research
    jobs to stop, through each lane's own cancel. A live job stops at its next
    check; one left running by a dead worker, past its lane's worst case, is
    force-cancelled, so it cannot block the purge for good."""
    from voxint.enrichment import asset_jobs, cleanup_jobs, research_jobs, translation_jobs

    lanes = (
        ("cleanup_jobs", "pipeline_run_id", cleanup_jobs.request_cancel),
        ("translation_jobs", "pipeline_run_id", translation_jobs.request_cancel),
        ("run_asset_jobs", "pipeline_run_id", asset_jobs.request_cancel),
    )
    params = {"media": media_id}
    for table, column, request_cancel in lanes:
        ids = session.execute(
            text(f"SELECT id FROM {table} WHERE {column} IN {_RUNS} AND status = 'running'"),
            params,
        ).scalars()
        for job_id in list(ids):
            request_cancel(session, job_id)
    research = session.execute(
        text(
            "SELECT id FROM research_jobs WHERE (pipeline_run_id IN"
            f" {_RUNS} OR producer_run_id IN {_PRODUCERS}) AND status = 'running'"
        ),
        params,
    ).scalars()
    for job_id in list(research):
        research_jobs.request_cancel(session, job_id)


def cancel_queued_jobs(session: Session, media_id: uuid.UUID) -> None:
    """Cancel the recording's queued jobs when its purge is planned, so none
    starts between deleting the files and deleting the rows: every job's claim
    refuses a cancelled or cancel-requested row."""
    params = {"media": media_id}
    for table, _label, _blocks in _JOB_TABLES:
        session.execute(
            text(
                f"UPDATE {table} SET status = 'cancelled', cancel_requested = true"
                f" WHERE pipeline_run_id IN {_RUNS} AND status = 'queued'"
            ),
            params,
        )
    session.execute(
        text(
            "UPDATE research_jobs SET status = 'cancelled', cancel_requested = true"
            f" WHERE (pipeline_run_id IN {_RUNS} OR producer_run_id IN {_PRODUCERS})"
            " AND status = 'queued'"
        ),
        params,
    )


# Every speaker the recording names: its voices' assignments and rulings, the
# samples taken from it, and its match and auto-enroll candidates.
_SPEAKERS_OF_RECORDING = " UNION ".join(
    f"SELECT {column} FROM {table} WHERE {run_column} IN {_RUNS}"
    for table, column, run_column in (
        ("speaker_assignments", "speaker_id", "pipeline_run_id"),
        ("adjudication_decisions", "speaker_id", "pipeline_run_id"),
        ("speaker_embeddings", "speaker_id", "source_pipeline_run_id"),
        ("match_candidates", "top_speaker_id", "pipeline_run_id"),
        ("auto_enroll_evidence", "top_speaker_id", "pipeline_run_id"),
    )
)


def _speakers_of(session: Session, media_id: uuid.UUID) -> list[tuple[uuid.UUID, str]]:
    """Active speakers the recording names, read before the deletes."""
    rows = session.execute(
        text(
            "SELECT s.id, s.display_name FROM speakers s WHERE s.deleted_at IS NULL"
            f" AND s.merged_into_id IS NULL AND s.id IN ({_SPEAKERS_OF_RECORDING})"
        ),
        {"media": media_id},
    ).all()
    return [(row.id, row.display_name) for row in rows]


def _unnamed_placeholders(
    session: Session, speakers: list[tuple[uuid.UUID, str]]
) -> frozenset[uuid.UUID]:
    """The unnamed "Voice N" speakers among them (the stored
    ``is_placeholder``, migration 0079)."""
    shaped = [speaker_id for speaker_id, name in speakers if placeholder_name(name)]
    return unnamed_placeholder_ids(session, shaped)


def _archive_orphans(session: Session, candidates: frozenset[uuid.UUID]) -> list[uuid.UUID]:
    if not candidates:
        return []
    still_used = " OR ".join(
        f"EXISTS (SELECT 1 FROM {table} t WHERE t.{column} = s.id)"
        for table, column in _SPEAKER_REFERENCES
    )
    archived = session.execute(
        text(
            f"UPDATE speakers s SET deleted_at = now() WHERE s.id = ANY(:ids)"
            f" AND s.deleted_at IS NULL AND NOT ({still_used}) RETURNING s.id"
        ),
        {"ids": list(candidates)},
    ).scalars()
    return sorted(archived)


def _projects_of(session: Session, media_id: uuid.UUID) -> list[uuid.UUID]:
    """The projects whose summaries could draw on the recording: its folder's
    project, and every project holding a saved quote from it. Read before the
    deletes, which take the quotes."""
    rows = session.execute(
        text(
            "SELECT f.project_id FROM media_folders f JOIN media_items m"
            " ON m.media_folder_id = f.id WHERE m.id = :media AND f.project_id IS NOT NULL"
            f" UNION SELECT project_id FROM saved_quotes WHERE run_id IN {_RUNS}"
        ),
        {"media": media_id},
    ).scalars()
    return list(rows)


def _clear_summary_caches(
    session: Session, projects: list[uuid.UUID], speakers: frozenset[uuid.UUID]
) -> int:
    """Project, corpus and speaker summaries are recomputed from their sources;
    a cached one could still quote the recording."""
    deleted = session.execute(
        text(
            "DELETE FROM corpus_analysis_artifacts WHERE scope_kind = 'corpus'"
            " OR (scope_kind = 'project' AND scope_id = ANY(CAST(:projects AS uuid[])))"
            " OR (scope_kind = 'speaker' AND scope_id = ANY(CAST(:speakers AS uuid[])))"
        ),
        {"projects": projects, "speakers": list(speakers)},
    )
    return int(getattr(deleted, "rowcount", 0) or 0)


def delete_recording_data(session: Session, media_id: uuid.UUID) -> PurgeCounts:
    """Delete every database row of a trashed or purged recording, inside the
    caller's transaction, and scrub its media row to a tombstone. Raises
    :class:`PurgeBlocked` (having deleted nothing) while it is still in use.

    The caller commits. Running it again on a finished item deletes nothing."""
    media = session.execute(
        text(
            "SELECT trashed_at IS NOT NULL OR purged_at IS NOT NULL AS gone"
            " FROM media_items WHERE id = :media FOR UPDATE"
        ),
        {"media": media_id},
    ).one_or_none()
    if media is None:
        raise PurgeBlocked("the recording does not exist")
    if not media.gone:
        raise PurgeBlocked("the recording is not in the trash")
    reasons = purge_blockers(session, media_id)
    if reasons:
        raise PurgeBlocked("; ".join(reasons))

    session.execute(
        text("SELECT set_config('voxint.purge_media_id', :media, true)"),
        {"media": str(media_id)},
    )
    speakers = _speakers_of(session, media_id)
    placeholders = _unnamed_placeholders(session, speakers)
    projects = _projects_of(session, media_id)
    learned = [
        str(correction_id)
        for correction_id in session.execute(
            text(
                "SELECT DISTINCT learned_correction_id FROM learned_correction_evidence"
                f" WHERE segment_id IN {_SEGMENTS}"
            ),
            {"media": media_id},
        ).scalars()
    ]
    # Lock every speaker candidate citing the recording first, so no evidence or
    # acceptance can land on one while it is judged; then judge under the lock.
    session.execute(
        text(
            "SELECT c.id FROM enrichment_candidates c WHERE c.pipeline_run_id IS NULL"
            " AND EXISTS (SELECT 1 FROM enrichment_candidate_evidence e"
            f"  WHERE e.candidate_id = c.id AND {_FROM_RECORDING}) FOR UPDATE OF c"
        ),
        {"media": media_id},
    )
    sole = [
        str(candidate_id)
        for candidate_id in session.execute(
            text(_SOLE_SOURCE_CANDIDATES), {"media": media_id}
        ).scalars()
    ]
    # Migration 0076's guard lets these through by id, for this transaction.
    session.execute(
        text("SELECT set_config('voxint.purge_candidate_ids', :ids, true)"),
        {"ids": ",".join(sole)},
    )
    counts = PurgeCounts()
    params: dict[str, object] = {"media": media_id, "sole": sole, "learned": learned}
    for table, statement in _DELETES:
        result = session.execute(text(statement), params)
        counts.rows[table] = counts.rows.get(table, 0) + int(
            getattr(result, "rowcount", 0) or 0
        )
    counts.archived_speakers = _archive_orphans(session, placeholders)
    counts.rows["corpus_analysis_artifacts"] = _clear_summary_caches(
        session, projects, frozenset(speaker_id for speaker_id, _ in speakers)
    )
    # The journal's own rows name the file paths; the operations stay as
    # history without them.
    session.execute(
        text(
            "DELETE FROM media_operation_files WHERE operation_id IN"
            " (SELECT id FROM media_operations WHERE media_id = :media)"
        ),
        params,
    )
    session.execute(
        text(
            "UPDATE media_operations SET origin_path = NULL, destination_path = NULL,"
            " origin_digest = NULL WHERE media_id = :media"
        ),
        params,
    )
    session.execute(
        text(
            "UPDATE media_items SET source_path = :tombstone, current_path = NULL,"
            " sha256 = NULL, size_bytes = NULL, duration_seconds = NULL,"
            " source_url = NULL, picked_up_from_folder = NULL, recorded_on = NULL,"
            " purged_at = COALESCE(purged_at, now()) WHERE id = :media"
        ),
        {"media": media_id, "tombstone": f"{TOMBSTONE_PREFIX}{media_id}"},
    )
    session.execute(text("SELECT set_config('voxint.purge_media_id', '', true)"))
    session.execute(text("SELECT set_config('voxint.purge_candidate_ids', '', true)"))
    session.flush()
    return counts


def unfinished_purges(session: Session) -> list[uuid.UUID]:
    """Recordings purged when that deleted the audio only: their media row is
    purged but not yet a scrubbed tombstone, or runs or metadata remain."""
    rows = session.execute(
        text(
            "SELECT m.id FROM media_items m WHERE m.purged_at IS NOT NULL AND ("
            " m.source_path NOT LIKE :prefix"
            " OR EXISTS (SELECT 1 FROM pipeline_runs r WHERE r.media_item_id = m.id)"
            " OR EXISTS (SELECT 1 FROM media_source_metadata md WHERE md.media_item_id = m.id))"
            " ORDER BY m.purged_at, m.id"
        ),
        {"prefix": f"{TOMBSTONE_PREFIX}%"},
    ).scalars()
    return list(rows)
