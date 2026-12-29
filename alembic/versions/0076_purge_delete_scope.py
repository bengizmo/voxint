"""Let "Empty trash" delete a recording's ledger rows, and only that recording's

Eight tables guard their rows with a trigger that rejects DELETE: the
adjudication ledger, the run assets, translations and clean-ups, and the
enrichment candidates, their evidence, their producer runs and the profile
review decisions. Emptying the trash now deletes everything of a recording
(#901), so those rows must be deletable by the purge and by nothing else.

Each guard trigger is split in two, both calling the unchanged trigger
function:

- ``<old name>``: the same trigger for INSERT/UPDATE (whichever it had). Its
  UPDATE and INSERT rules are untouched.
- ``<table>_delete_guard_trigger``: BEFORE DELETE, with a WHEN clause that
  skips the guard only for a row of the recording being purged. The function
  still rejects every other DELETE, as before.

A row counts as the purged recording's when the transaction-local setting
``voxint.purge_media_id`` names a media item that is trashed or purged, and
the row belongs to one of that item's runs: directly (``pipeline_run_id``),
through its enrichment candidate, through a transcript segment of the run, or
through that item's source metadata. A candidate about a speaker whose only
evidence is the recording's is listed by id in a second transaction-local
setting, ``voxint.purge_candidate_ids``, honoured only while the first names a
trashed or purged item (the purge code attributes them; the guard trusts its
list). ``set_config(..., true)`` scopes the
setting to the purge's own transaction; it is gone at COMMIT or ROLLBACK. The
setting is a guard against application bugs, not an authorization boundary:
the application role can already drop these triggers.

``speaker_name_events`` keeps its guard unchanged: purge never deletes names.
``segment_word_marks`` already allows a DELETE once its segment is gone.

Revision ID: 0076
Revises: 0075
Create Date: 2026-12-29 05:00:00.000000
"""

from collections.abc import Sequence

from alembic import op

revision: str = "0076"
down_revision: str | None = "0075"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


# (table, original trigger name, original events, function, delete WHEN predicate)
_GUARDS: tuple[tuple[str, str, str, str, str], ...] = (
    (
        "adjudication_decisions",
        "adjudication_decisions_append_only_trigger",
        "DELETE OR UPDATE",
        "adjudication_decisions_append_only",
        "voxint_purge_permits_run(OLD.pipeline_run_id)",
    ),
    (
        "run_enrichment_assets",
        "run_enrichment_assets_content_immutable_trigger",
        "INSERT OR DELETE OR UPDATE",
        "run_enrichment_assets_content_immutable",
        "voxint_purge_permits_run(OLD.pipeline_run_id)",
    ),
    (
        "run_translations",
        "run_translations_content_immutable_trigger",
        "INSERT OR DELETE OR UPDATE",
        "run_translations_content_immutable",
        "voxint_purge_permits_run(OLD.pipeline_run_id)",
    ),
    (
        "run_cleanups",
        "run_cleanups_content_immutable_trigger",
        "INSERT OR DELETE OR UPDATE",
        "run_cleanups_content_immutable",
        "voxint_purge_permits_run(OLD.pipeline_run_id)",
    ),
    (
        "enrichment_producer_runs",
        "enrichment_producer_runs_append_only_trigger",
        "DELETE OR UPDATE",
        "enrichment_producer_runs_append_only",
        "voxint_purge_permits_run(OLD.pipeline_run_id)",
    ),
    (
        "enrichment_candidates",
        "enrichment_candidates_content_immutable_trigger",
        "INSERT OR DELETE OR UPDATE",
        "enrichment_candidates_content_immutable",
        "voxint_purge_permits_candidate(OLD.id)",
    ),
    (
        "profile_review_decisions",
        "profile_review_decisions_append_only_trigger",
        "DELETE OR UPDATE",
        "profile_review_decisions_append_only",
        "voxint_purge_permits_candidate(OLD.candidate_id)",
    ),
    (
        "enrichment_candidate_evidence",
        "enrichment_candidate_evidence_append_only_trigger",
        "DELETE OR UPDATE",
        "enrichment_candidate_evidence_append_only",
        "voxint_purge_permits_evidence(OLD.candidate_id, OLD.transcript_segment_id,"
        " OLD.original_transcript_segment_id, OLD.source_metadata_id)",
    ),
)

_FUNCTIONS = """
CREATE FUNCTION voxint_purge_media() RETURNS uuid
LANGUAGE sql STABLE AS $$
    SELECT m.id FROM media_items m
     WHERE m.id = NULLIF(current_setting('voxint.purge_media_id', true), '')::uuid
       AND (m.trashed_at IS NOT NULL OR m.purged_at IS NOT NULL)
$$;

CREATE FUNCTION voxint_purge_permits_run(run_id uuid) RETURNS boolean
LANGUAGE sql STABLE AS $$
    SELECT run_id IS NOT NULL AND EXISTS (
        SELECT 1 FROM pipeline_runs r
         WHERE r.id = run_id AND r.media_item_id = voxint_purge_media()
    )
$$;

CREATE FUNCTION voxint_purge_permits_candidate(candidate_id uuid) RETURNS boolean
LANGUAGE sql STABLE AS $$
    SELECT EXISTS (
        SELECT 1 FROM enrichment_candidates c
         WHERE c.id = candidate_id AND voxint_purge_permits_run(c.pipeline_run_id)
    ) OR COALESCE(
        -- ANY over an unset (NULL) list is NULL, and NOT NULL in the WHEN
        -- clause would skip the guard: fail closed.
        voxint_purge_media() IS NOT NULL
        AND candidate_id = ANY(string_to_array(
            NULLIF(current_setting('voxint.purge_candidate_ids', true), ''), ','
        )::uuid[]),
        false
    )
$$;

CREATE FUNCTION voxint_purge_permits_evidence(
    candidate_id uuid, segment_id uuid, original_segment_id uuid, metadata_id uuid
) RETURNS boolean
LANGUAGE sql STABLE AS $$
    SELECT voxint_purge_permits_candidate(candidate_id)
        OR EXISTS (
            SELECT 1 FROM transcript_segments s
             WHERE s.id IN (segment_id, original_segment_id)
               AND voxint_purge_permits_run(s.pipeline_run_id)
        )
        OR EXISTS (
            SELECT 1 FROM media_source_metadata md
             WHERE md.id = metadata_id AND md.media_item_id = voxint_purge_media()
        )
$$;
"""


def _delete_trigger(table: str) -> str:
    return f"{table}_delete_guard_trigger"


def upgrade() -> None:
    op.execute(_FUNCTIONS)
    for table, name, events, function, predicate in _GUARDS:
        kept = " OR ".join(e for e in events.split(" OR ") if e != "DELETE")
        op.execute(f"DROP TRIGGER {name} ON {table}")
        op.execute(
            f"CREATE TRIGGER {name} BEFORE {kept} ON {table}"
            f" FOR EACH ROW EXECUTE FUNCTION {function}()"
        )
        op.execute(
            f"CREATE TRIGGER {_delete_trigger(table)} BEFORE DELETE ON {table}"
            f" FOR EACH ROW WHEN (NOT COALESCE({predicate}, false))"
            f" EXECUTE FUNCTION {function}()"
        )


def downgrade() -> None:
    for table, name, events, function, _predicate in _GUARDS:
        op.execute(f"DROP TRIGGER {_delete_trigger(table)} ON {table}")
        op.execute(f"DROP TRIGGER {name} ON {table}")
        op.execute(
            f"CREATE TRIGGER {name} BEFORE {events} ON {table}"
            f" FOR EACH ROW EXECUTE FUNCTION {function}()"
        )
    op.execute("DROP FUNCTION voxint_purge_permits_evidence(uuid, uuid, uuid, uuid)")
    op.execute("DROP FUNCTION voxint_purge_permits_candidate(uuid)")
    op.execute("DROP FUNCTION voxint_purge_permits_run(uuid)")
    op.execute("DROP FUNCTION voxint_purge_media()")
