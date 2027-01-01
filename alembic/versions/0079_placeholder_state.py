"""Store placeholder state and provenance on the speaker (#935 findings 3, 5, 9, 10)

Until now "placeholder" (an unnamed ``Voice N`` that auto-enrollment saved) was
derived at read time from the name shape, the creating auto-enroll ruling and
the absence of an unvoided rename. That rule disagreed with itself (a voice
renamed back to its ``Voice N`` read as named), and its proof, the creating
ruling, cascades away when the source recording is purged. So the state and
its source are stored at the cause:

- ``speakers.is_placeholder``: true while the speaker is an unnamed voice
  auto-enrollment saved. Auto-enrollment sets it on create; naming clears it;
  undoing a first naming sets it again.
- ``speakers.source_media_id`` and ``source_label``: the recording and label
  auto-enrollment saved the voice from. ``source_media_id`` is set to NULL if
  that media row is ever deleted (purge keeps it as a tombstone).

Backfill, under ``LOCK TABLE speakers IN SHARE ROW EXCLUSIVE MODE`` with a
bounded ``lock_timeout`` (stop api, worker and beat first; see
docs/operations.md): a speaker is a placeholder when auto-enrollment created
it (its label-scope ``system:auto_enroll`` ruling shares the speaker's
``created_at``, the same proof the read-time rule used), its name has the
``Voice N`` shape, and either no unvoided rename exists or its current name
equals the ``old_name`` of its earliest rename. Provenance comes from that
ruling's run and label. When one pass ruled two labels onto the voice it
created (both rulings share the speaker's ``created_at``), the label is the
one whose evidence row the creating pass itself wrote as ``created`` (the
row's ``created_at``, which later passes never rewrite, equals the ruling's,
and no later pass ruled that label again, since its rewrite could say
``created`` for another voice). If that does not single one out, because a
restarted run's later pass rewrote the rows, ``source_label`` stays NULL
rather than guessed; the
recording is still known. A speaker whose creating ruling is gone (its
recording purged) cannot be proven auto-created and backfills as not a
placeholder, with no provenance, as the read-time rule already read it. The
earliest rename is ordered by ``created_at`` then ``id``; one transaction
never writes two renames of one speaker, so the ``id`` only makes the order
total.

Downgrade drops the three columns and the index. What the new code wrote in
them is lost: after a downgrade and a re-upgrade the backfill derives them
again from the ledger, so a voice saved after this revision whose recording
was purged in between comes back as named, with no source, and a voice a
person named and then undid reads by the rule above.

Revision ID: 0079
Revises: 0078
Create Date: 2027-01-01 12:00:00.000000
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0079"
down_revision: str | None = "0078"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

# How long the backfill waits for its table lock before failing the upgrade.
_LOCK_TIMEOUT = "30s"

_BACKFILL = r"""
WITH creating AS (
    SELECT
        s.id AS speaker_id,
        d.pipeline_run_id,
        d.diarization_label,
        EXISTS (
            SELECT 1 FROM auto_enroll_evidence e
            WHERE e.pipeline_run_id = d.pipeline_run_id
            AND e.diarization_label = d.diarization_label
            AND e.decision = 'created'
            AND e.created_at = d.created_at
        )
        -- A later pass that ruled this label again may have rewritten its
        -- evidence to "created" for another voice: the row no longer speaks
        -- for this one.
        AND NOT EXISTS (
            SELECT 1 FROM adjudication_decisions later
            WHERE later.pipeline_run_id = d.pipeline_run_id
            AND later.diarization_label = d.diarization_label
            AND later.decision = 'auto_enroll'
            AND later.operator = 'system:auto_enroll'
            AND later.transcript_segment_id IS NULL
            AND later.created_at > d.created_at
        ) AS proven
    FROM speakers s
    JOIN adjudication_decisions d
        ON d.speaker_id = s.id
        AND d.decision = 'auto_enroll'
        AND d.operator = 'system:auto_enroll'
        AND d.transcript_segment_id IS NULL
        AND d.created_at = s.created_at
),
chosen AS (
    SELECT
        speaker_id,
        count(DISTINCT pipeline_run_id) AS runs,
        min(pipeline_run_id::text)::uuid AS run_id,
        CASE
            WHEN count(*) = 1 THEN min(diarization_label)
            WHEN count(*) FILTER (WHERE proven) = 1
                THEN min(diarization_label) FILTER (WHERE proven)
        END AS label
    FROM creating
    GROUP BY speaker_id
)
UPDATE speakers s
SET
    source_media_id = CASE WHEN c.runs = 1 THEN r.media_item_id END,
    source_label = CASE WHEN c.runs = 1 THEN c.label END,
    is_placeholder = (
        s.display_name ~ '^Voice [0-9]+$'
        AND (
            NOT EXISTS (
                SELECT 1 FROM speaker_name_events ev
                WHERE ev.speaker_id = s.id
                AND ev.kind = 'rename'
                AND NOT EXISTS (
                    SELECT 1 FROM speaker_name_events u WHERE u.voids_event_id = ev.id
                )
            )
            OR s.display_name = (
                SELECT first.old_name FROM speaker_name_events first
                WHERE first.speaker_id = s.id AND first.kind = 'rename'
                ORDER BY first.created_at, first.id
                LIMIT 1
            )
        )
    )
FROM chosen c
LEFT JOIN pipeline_runs r ON r.id = c.run_id
WHERE c.speaker_id = s.id
"""


def upgrade() -> None:
    # A bounded wait for the speakers lock (the first ALTER takes it), restored
    # afterwards so later migrations in this transaction keep the connection's
    # own setting.
    op.execute(
        "SELECT set_config('voxint.prev_lock_timeout', current_setting('lock_timeout'), true)"
    )
    op.execute(f"SET LOCAL lock_timeout = '{_LOCK_TIMEOUT}'")
    op.add_column(
        "speakers",
        sa.Column("is_placeholder", sa.Boolean(), server_default=sa.false(), nullable=False),
    )
    op.add_column(
        "speakers",
        sa.Column(
            "source_media_id",
            sa.Uuid(),
            sa.ForeignKey(
                "media_items.id",
                name="speakers_source_media_id_fkey",
                ondelete="SET NULL",
            ),
            nullable=True,
        ),
    )
    op.add_column("speakers", sa.Column("source_label", sa.Text(), nullable=True))
    # A media row delete sets the pointer NULL; without an index it scans speakers.
    op.create_index("ix_speakers_source_media_id", "speakers", ["source_media_id"])
    # The ALTERs already hold an exclusive lock; the explicit one states what
    # the backfill relies on: no speaker row or name changes under it.
    op.execute("LOCK TABLE speakers IN SHARE ROW EXCLUSIVE MODE")
    op.execute(_BACKFILL)
    op.execute(
        "SELECT set_config('lock_timeout', current_setting('voxint.prev_lock_timeout'), true)"
    )


def downgrade() -> None:
    op.drop_index("ix_speakers_source_media_id", table_name="speakers")
    op.drop_column("speakers", "source_label")
    op.drop_column("speakers", "source_media_id")
    op.drop_column("speakers", "is_placeholder")
