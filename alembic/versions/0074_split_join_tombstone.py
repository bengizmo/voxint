"""segment_split_boundaries: join a split back without deleting its cut (#833)

Issue #833 (first-run audit, Split). A split could not be undone. Joining a
line back must not delete its cut row: the table is append-only, and a deleted
cut would let a later identical split pick up the old pieces' speaker rulings.
Instead a join stamps a tombstone on the cut, once:

- ``joined_at`` / ``joined_by``: when and by whom the cut was joined back. Set
  together (CHECK). A cut with ``joined_at`` NULL is active; the read path
  derives a line's pieces from its active cuts only.
- ``join_key``: the join request's idempotency key, so a replayed join adopts
  the earlier one instead of failing. Set only with ``joined_at`` (CHECK).
- ``idempotency_key``: the split request's key (nullable: rows written before
  this revision, and callers that send none, rely on the structural no-op).
  Unique, so a replayed split never cuts a line that was joined since.
- The old ``UNIQUE(parent_segment_id, word_index)`` becomes a partial unique
  index over active cuts, so the same word can be split again after a join and
  the structural no-op still holds for a live cut.
- A trigger keeps rows append-only in place: an UPDATE may only set the three
  join columns from NULL, once; every other column is immutable. DELETE stays
  allowed because re-transcription removes a segment and its cuts by cascade.

Downgrade refuses while any joined cut exists: the earlier schema cannot
represent one, and dropping it would lose the record of the operator's split
and join. With no joined cuts it restores the full unique constraint and drops
the new columns (split keys are lost; active cuts are kept). To downgrade
anyway, an operator must first delete the joined rows by hand, accepting that
loss.

Revision ID: 0074
Revises: 0073
Create Date: 2026-12-25 12:00:00.000000
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0074"
down_revision: str | None = "0073"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_TABLE = "segment_split_boundaries"


def upgrade() -> None:
    op.add_column(_TABLE, sa.Column("idempotency_key", sa.Text(), nullable=True))
    op.add_column(_TABLE, sa.Column("joined_at", sa.DateTime(timezone=True), nullable=True))
    op.add_column(_TABLE, sa.Column("joined_by", sa.Text(), nullable=True))
    op.add_column(_TABLE, sa.Column("join_key", sa.Text(), nullable=True))
    op.create_unique_constraint(
        "segment_split_boundaries_idempotency_key_key", _TABLE, ["idempotency_key"]
    )
    op.create_check_constraint(
        "segment_split_boundaries_joined_pair_check",
        _TABLE,
        "(joined_at IS NULL) = (joined_by IS NULL)",
    )
    op.create_check_constraint(
        "segment_split_boundaries_join_key_check",
        _TABLE,
        "join_key IS NULL OR joined_at IS NOT NULL",
    )
    op.drop_constraint("segment_split_boundaries_parent_word_key", _TABLE, type_="unique")
    op.create_index(
        "uq_segment_split_boundaries_active_cut",
        _TABLE,
        ["parent_segment_id", "word_index"],
        unique=True,
        postgresql_where=sa.text("joined_at IS NULL"),
    )
    op.execute(
        """
        CREATE FUNCTION segment_split_boundaries_append_only() RETURNS trigger
        LANGUAGE plpgsql AS $$
        BEGIN
            IF NEW.id IS DISTINCT FROM OLD.id
               OR NEW.pipeline_run_id IS DISTINCT FROM OLD.pipeline_run_id
               OR NEW.parent_segment_id IS DISTINCT FROM OLD.parent_segment_id
               OR NEW.word_index IS DISTINCT FROM OLD.word_index
               OR NEW.operator IS DISTINCT FROM OLD.operator
               OR NEW.created_at IS DISTINCT FROM OLD.created_at
               OR NEW.idempotency_key IS DISTINCT FROM OLD.idempotency_key
            THEN
                RAISE EXCEPTION 'segment_split_boundaries cuts are immutable';
            END IF;
            IF OLD.joined_at IS NOT NULL AND (
                NEW.joined_at IS DISTINCT FROM OLD.joined_at
                OR NEW.joined_by IS DISTINCT FROM OLD.joined_by
                OR NEW.join_key IS DISTINCT FROM OLD.join_key
            ) THEN
                RAISE EXCEPTION 'segment_split_boundaries join stamp is write-once';
            END IF;
            RETURN NEW;
        END;
        $$
        """
    )
    op.execute(
        f"""
        CREATE TRIGGER segment_split_boundaries_append_only_trigger
        BEFORE UPDATE ON {_TABLE}
        FOR EACH ROW EXECUTE FUNCTION segment_split_boundaries_append_only()
        """
    )


def downgrade() -> None:
    joined = op.get_bind().execute(
        sa.text(f"SELECT count(*) FROM {_TABLE} WHERE joined_at IS NOT NULL")
    ).scalar_one()
    if joined:
        raise RuntimeError(
            f"refusing to downgrade 0074: {joined} joined split cut(s) exist, which "
            "revision 0073 cannot represent. Delete them first to accept losing "
            f"that history: DELETE FROM {_TABLE} WHERE joined_at IS NOT NULL"
        )
    op.execute(f"DROP TRIGGER segment_split_boundaries_append_only_trigger ON {_TABLE}")
    op.execute("DROP FUNCTION segment_split_boundaries_append_only()")
    op.drop_index("uq_segment_split_boundaries_active_cut", table_name=_TABLE)
    op.create_unique_constraint(
        "segment_split_boundaries_parent_word_key", _TABLE, ["parent_segment_id", "word_index"]
    )
    op.drop_constraint("segment_split_boundaries_join_key_check", _TABLE, type_="check")
    op.drop_constraint("segment_split_boundaries_joined_pair_check", _TABLE, type_="check")
    op.drop_constraint("segment_split_boundaries_idempotency_key_key", _TABLE, type_="unique")
    op.drop_column(_TABLE, "join_key")
    op.drop_column(_TABLE, "joined_by")
    op.drop_column(_TABLE, "joined_at")
    op.drop_column(_TABLE, "idempotency_key")
