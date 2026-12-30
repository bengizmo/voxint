"""Remember which roster a run's match candidates were computed against

Speaker propagation (speaker-matching plan, slice 7) re-matches earlier
recordings after the roster changes: a name, a merge, a removed sample or a
change in which samples count. Two nullable columns on ``pipeline_runs``:

- ``matched_roster_fingerprint``: the roster fingerprint the run was last
  re-matched against, or ``failed:<fingerprint>`` when that re-match failed
  (retried once the roster changes again). NULL means never re-matched.
- ``matched_roster_at``: when that happened, for least-recently-matched order.

And one table, ``speaker_roster_events``: one row per change that reopens a
label or deletes derived match rows without changing which samples count (a
label ruling revoked by a clear or an undo, a speaker archived or restored, a
sample removed). The roster fingerprint includes the row count, so those
changes reach propagation too. Rows are never deleted (one per such change).

All of it is derived bookkeeping: dropping it only means every run is
re-matched once more.

Revision ID: 0077
Revises: 0076
Create Date: 2026-12-30 18:00:00.000000
"""

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision: str = "0077"
down_revision: str | None = "0076"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("pipeline_runs", sa.Column("matched_roster_fingerprint", sa.Text(), nullable=True))
    op.add_column(
        "pipeline_runs", sa.Column("matched_roster_at", sa.DateTime(timezone=True), nullable=True)
    )
    op.create_table(
        "speaker_roster_events",
        sa.Column("id", sa.BigInteger(), sa.Identity(), primary_key=True),
        sa.Column("reason", sa.Text(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
    )


def downgrade() -> None:
    op.drop_table("speaker_roster_events")
    op.drop_column("pipeline_runs", "matched_roster_at")
    op.drop_column("pipeline_runs", "matched_roster_fingerprint")
