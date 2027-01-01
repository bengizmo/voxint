"""Count the re-matches that changed a run's labels (#935 finding 2)

Speaker propagation re-derives a run's match candidates when the roster
changes. An open editor needs to know when that changed what it shows, so it
can refetch and say what changed. The claim ``revision`` cannot carry that
signal (it is the claim's compare-and-set), so the run gets its own counter:

- ``pipeline_runs.rematch_seq``: bumped, in the re-match's own transaction,
  only when the re-match rewrote at least one label. A no-op re-match leaves
  it alone. Speaker writes from the editor post the value they last saw and
  are refused when it moved.

And one activity kind, ``speaker_recognised``: a re-match that grounded a
voice to a person. The CHECK is dropped and re-added in this migration's
transaction, which holds a short exclusive lock on ``activity_events`` while
the existing rows (a bounded, pruned outbox) are checked. That is acceptable
for a single-operator install.

Downgrade deletes ``speaker_recognised`` rows first (the narrow CHECK cannot
hold while they exist), restores the old CHECK and drops the column.

Revision ID: 0078
Revises: 0077
Create Date: 2027-01-01 09:00:00.000000
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0078"
down_revision: str | None = "0077"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_CHECK = "activity_events_kind_check"
_WIDE = "'run_completed', 'speaker_identified', 'speaker_recognised'"
_NARROW = "'run_completed', 'speaker_identified'"


def upgrade() -> None:
    op.add_column(
        "pipeline_runs",
        sa.Column("rematch_seq", sa.Integer(), server_default="0", nullable=False),
    )
    op.drop_constraint(_CHECK, "activity_events", type_="check")
    op.create_check_constraint(_CHECK, "activity_events", f"kind IN ({_WIDE})")


def downgrade() -> None:
    op.execute("DELETE FROM activity_events WHERE kind = 'speaker_recognised'")
    op.drop_constraint(_CHECK, "activity_events", type_="check")
    op.create_check_constraint(_CHECK, "activity_events", f"kind IN ({_NARROW})")
    op.drop_column("pipeline_runs", "rematch_seq")
