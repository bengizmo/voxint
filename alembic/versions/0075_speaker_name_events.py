"""Speaker rename history and the "Voice N" counter (shared naming path)

Two additive tables:

- ``speaker_name_events``: append-only history of speaker renames and their
  undos. A rename row records the old and new name, the recording and label it
  was made from (if any), the human ASSIGN written with it, the recordings the
  operator was warned about, and the undo deadline. An undo row voids exactly
  one rename (partial unique index). A trigger rejects DELETE and every UPDATE
  except the ``users.id`` ON DELETE SET NULL cascade, as on the ledger.
- ``speaker_voice_counter``: one row holding the highest "Voice N" number ever
  handed out, so a renamed placeholder's number is never minted again. It
  starts at the highest current "Voice N" name. Numbers retired before this
  migration cannot be known from current data and may be reused once.

No backfill: renames made before this migration have no history.

Chaining note: this revision is numbered 0075 but revises 0073, the head of the
branch it was written on. Revision 0074 (#854) is in flight on another branch.
Once 0074 merges, re-chain this file (``down_revision = "0074"``) before this
change merges, or alembic will report two heads.

Revision ID: 0075
Revises: 0073
Create Date: 2026-12-26 09:00:00.000000
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision: str = "0075"
down_revision: str | None = "0073"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "speaker_name_events",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("speaker_id", sa.Uuid(), sa.ForeignKey("speakers.id"), nullable=False),
        sa.Column("kind", sa.Text(), nullable=False),
        sa.Column("old_name", sa.Text(), nullable=False),
        sa.Column("new_name", sa.Text(), nullable=False),
        sa.Column(
            "voids_event_id",
            sa.Uuid(),
            sa.ForeignKey("speaker_name_events.id"),
            nullable=True,
        ),
        # The recording and the ASSIGN are audit ids with no foreign key: a
        # history row must never block deleting a run (or the rows a run's
        # cleanup removes), and must keep the id after it. An undo whose run or
        # decision is gone refuses.
        sa.Column("pipeline_run_id", sa.Uuid(), nullable=True),
        sa.Column("diarization_label", sa.Text(), nullable=True),
        sa.Column("decision_id", sa.Uuid(), nullable=True),
        sa.Column("placeholder", sa.Boolean(), nullable=False),
        sa.Column("affected_run_ids", JSONB(), nullable=False),
        # The run assets the rename made stale, with the hash each was made from
        # and whether it was fresh: what the confirm showed and what an undo
        # reports as restored. Empty on undo rows.
        sa.Column(
            "asset_snapshot", JSONB(), nullable=False, server_default=sa.text("'[]'::jsonb")
        ),
        sa.Column("undo_expires_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("operator", sa.Text(), nullable=False),
        sa.Column(
            "user_id",
            sa.Uuid(),
            sa.ForeignKey("users.id", ondelete="SET NULL"),
            nullable=True,
        ),
        sa.Column("idempotency_key", sa.Text(), nullable=False),
        # clock_timestamp(), not now(): two renames in overlapping transactions
        # must order by when each was written, for the "renamed again" check.
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("clock_timestamp()"),
            nullable=False,
        ),
        sa.UniqueConstraint("idempotency_key", name="speaker_name_events_idempotency_key"),
        sa.CheckConstraint(
            "kind IN ('rename', 'undo')", name="speaker_name_events_kind_check"
        ),
        sa.CheckConstraint(
            "(kind = 'undo') = (voids_event_id IS NOT NULL)",
            name="speaker_name_events_voids_check",
        ),
        sa.CheckConstraint(
            "(kind = 'rename') = (undo_expires_at IS NOT NULL)",
            name="speaker_name_events_window_check",
        ),
        sa.CheckConstraint(
            "decision_id IS NULL OR (kind = 'rename' AND pipeline_run_id IS NOT NULL)",
            name="speaker_name_events_decision_check",
        ),
        sa.CheckConstraint(
            "user_id IS NULL OR operator NOT LIKE 'system:%'",
            name="speaker_name_events_user_not_system_check",
        ),
        sa.CheckConstraint(
            "jsonb_typeof(affected_run_ids) = 'array'",
            name="speaker_name_events_affected_array_check",
        ),
        sa.CheckConstraint(
            "jsonb_typeof(asset_snapshot) = 'array'",
            name="speaker_name_events_assets_array_check",
        ),
    )
    op.create_index(
        "ix_speaker_name_events_speaker_id", "speaker_name_events", ["speaker_id"]
    )
    op.create_index(
        "ix_speaker_name_events_voids",
        "speaker_name_events",
        ["voids_event_id"],
        unique=True,
        postgresql_where=sa.text("voids_event_id IS NOT NULL"),
    )
    op.execute(
        """
        CREATE FUNCTION speaker_name_events_append_only() RETURNS trigger
        LANGUAGE plpgsql AS $$
        BEGIN
            IF TG_OP = 'DELETE' THEN
                RAISE EXCEPTION 'speaker_name_events is append-only (DELETE blocked)';
            END IF;
            -- The only permitted UPDATE is the users FK's ON DELETE SET NULL.
            IF NEW.user_id IS NULL
               AND OLD.user_id IS NOT NULL
               AND (to_jsonb(NEW) - 'user_id') = (to_jsonb(OLD) - 'user_id') THEN
                RETURN NEW;
            END IF;
            RAISE EXCEPTION 'speaker_name_events is append-only (UPDATE blocked)';
        END $$
        """
    )
    op.execute(
        """
        CREATE TRIGGER speaker_name_events_append_only_trigger
        BEFORE UPDATE OR DELETE ON speaker_name_events
        FOR EACH ROW EXECUTE FUNCTION speaker_name_events_append_only()
        """
    )

    op.create_table(
        "speaker_voice_counter",
        sa.Column("id", sa.SmallInteger(), primary_key=True),
        sa.Column("last_number", sa.Integer(), nullable=False),
        sa.CheckConstraint("id = 1", name="speaker_voice_counter_singleton_check"),
        sa.CheckConstraint("last_number >= 0", name="speaker_voice_counter_nonneg_check"),
    )
    op.execute(
        """
        INSERT INTO speaker_voice_counter (id, last_number)
        SELECT 1, COALESCE(MAX(
            CAST((regexp_match(display_name, '^Voice (\\d{1,9})$'))[1] AS int)
        ), 0)
        FROM speakers
        """
    )


def downgrade() -> None:
    op.drop_table("speaker_voice_counter")
    op.execute(
        "DROP TRIGGER IF EXISTS speaker_name_events_append_only_trigger"
        " ON speaker_name_events"
    )
    op.execute("DROP FUNCTION IF EXISTS speaker_name_events_append_only()")
    op.drop_index("ix_speaker_name_events_voids", table_name="speaker_name_events")
    op.drop_index("ix_speaker_name_events_speaker_id", table_name="speaker_name_events")
    op.drop_table("speaker_name_events")
