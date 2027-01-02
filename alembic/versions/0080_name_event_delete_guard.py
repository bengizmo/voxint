"""Let deleting an unused speaker take its name history with it (#935 finding 5)

``speaker_name_events`` has been append-only since 0075: its trigger rejects
every DELETE, so a speaker with any name change (a first naming included) could
never be deleted. Ben's decision (2027-01-01): an unused named speaker can be
deleted, merge families included, and its name events go with it.

The 0075 trigger is split as 0076 split the other guards, both halves calling
the unchanged ``speaker_name_events_append_only()``:

- ``speaker_name_events_append_only_trigger``: now BEFORE UPDATE only. Its
  UPDATE rule (the users FK's ON DELETE SET NULL, nothing else) is untouched.
- ``speaker_name_events_delete_guard_trigger``: BEFORE DELETE, skipped only
  when ``voxint_speaker_delete_permits(OLD.speaker_id)``. That is true when the
  transaction-local setting ``voxint.delete_speaker_ids`` lists the speaker and
  no ``adjudication_decisions`` row names it. ``speakers.deletion`` sets the
  list with ``set_config(..., true)``, so it is gone at COMMIT or ROLLBACK, and
  clears it before returning.
- ``speaker_name_events_speaker_gone_trigger``: a constraint trigger, AFTER
  DELETE, DEFERRABLE INITIALLY DEFERRED. At commit it raises if the deleted
  event's speaker row still exists, so no transaction can commit a speaker
  with part or all of its history removed.

The guard does not honour 0076's ``voxint.purge_media_id``: emptying the trash
never deletes name events (it archives an orphaned placeholder instead), and
honouring it would let a purge erase a surviving speaker's history. As in 0076,
the setting guards against application bugs; it is not an authorization
boundary, since the application role can drop these triggers.

Revision ID: 0080
Revises: 0079
Create Date: 2027-01-02 06:00:00.000000
"""

from collections.abc import Sequence

from alembic import op

revision: str = "0080"
down_revision: str | None = "0079"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


_FUNCTIONS = """
CREATE FUNCTION voxint_speaker_delete_permits(target_speaker_id uuid) RETURNS boolean
LANGUAGE sql STABLE AS $$
    -- ANY over an unset (NULL) list is NULL, and NOT NULL in the WHEN clause
    -- would skip the guard: fail closed.
    SELECT COALESCE(
        target_speaker_id = ANY(string_to_array(
            NULLIF(current_setting('voxint.delete_speaker_ids', true), ''), ','
        )::uuid[]),
        false
    ) AND NOT EXISTS (
        SELECT 1 FROM adjudication_decisions d WHERE d.speaker_id = target_speaker_id
    )
$$;

CREATE FUNCTION speaker_name_events_speaker_gone() RETURNS trigger
LANGUAGE plpgsql AS $$
BEGIN
    IF EXISTS (SELECT 1 FROM speakers s WHERE s.id = OLD.speaker_id) THEN
        RAISE EXCEPTION
            'speaker_name_events: history of speaker % deleted while the speaker remains',
            OLD.speaker_id;
    END IF;
    RETURN NULL;
END $$;
"""


def upgrade() -> None:
    op.execute(_FUNCTIONS)
    op.execute(
        "DROP TRIGGER speaker_name_events_append_only_trigger ON speaker_name_events"
    )
    op.execute(
        "CREATE TRIGGER speaker_name_events_append_only_trigger"
        " BEFORE UPDATE ON speaker_name_events"
        " FOR EACH ROW EXECUTE FUNCTION speaker_name_events_append_only()"
    )
    op.execute(
        "CREATE TRIGGER speaker_name_events_delete_guard_trigger"
        " BEFORE DELETE ON speaker_name_events"
        " FOR EACH ROW WHEN (NOT COALESCE(voxint_speaker_delete_permits(OLD.speaker_id), false))"
        " EXECUTE FUNCTION speaker_name_events_append_only()"
    )
    op.execute(
        "CREATE CONSTRAINT TRIGGER speaker_name_events_speaker_gone_trigger"
        " AFTER DELETE ON speaker_name_events"
        " DEFERRABLE INITIALLY DEFERRED"
        " FOR EACH ROW EXECUTE FUNCTION speaker_name_events_speaker_gone()"
    )


def downgrade() -> None:
    op.execute(
        "DROP TRIGGER speaker_name_events_speaker_gone_trigger ON speaker_name_events"
    )
    op.execute(
        "DROP TRIGGER speaker_name_events_delete_guard_trigger ON speaker_name_events"
    )
    op.execute(
        "DROP TRIGGER speaker_name_events_append_only_trigger ON speaker_name_events"
    )
    op.execute(
        "CREATE TRIGGER speaker_name_events_append_only_trigger"
        " BEFORE UPDATE OR DELETE ON speaker_name_events"
        " FOR EACH ROW EXECUTE FUNCTION speaker_name_events_append_only()"
    )
    op.execute("DROP FUNCTION speaker_name_events_speaker_gone()")
    op.execute("DROP FUNCTION voxint_speaker_delete_permits(uuid)")
