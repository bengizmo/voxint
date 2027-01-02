"""Per-piece review state for split lines (plan 2026-12-31-09-54, slice 3)

A split line's pieces each get their own corrected text and verified mark, in
one new table, ``segment_piece_states``:

- the segment (``ON DELETE CASCADE``, so a restart from transcription removes
  the rows with their segment), the run, and the piece's half-open word range
  ``[start_word_index, end_word_index)``;
- ``corrected_text``/``corrected_at`` (paired, at most 20,000 characters, as
  on ``segment_review_states``) and ``verified_at``;
- ``revision``, raised by every write, which the writers compare against the
  revision the editor saw;
- ``superseded_at``/``superseded_by`` (paired): a cut write that changed the
  piece retires the row, naming its key. One live row per range (a partial
  unique index).

``segment_review_states`` gains ``effective_text``: a split line's text with
its piece corrections applied, NULL while none applies. It gets its own
partial GIN index (``segment_review_states_effective_fts_idx``); the 0020
index on ``corrected_text`` is left as it is.

Backfill, in Python, because the checks that say whether a line's cuts still
derive pieces live in ``voxint.adjudication.splits``. Every split parent whose
pieces derive and whose line is verified gets a verified row per piece, with
the line's timestamp, and the line's own mark is cleared in the same
transaction (a later join must not bring it back). Row ids are uuid5 of the
segment and range, so upgrade, downgrade, upgrade gives the same rows. Split
parents whose pieces no longer derive, and split parents that hold a line
correction, are skipped; both counts go to the migration log.

Downgrade refuses while any live row holds corrected text: that text has
nowhere to go in 0080's schema. Otherwise it puts the line's mark back where
every derived piece is verified (the latest piece timestamp) and drops the
table, the column and the index.

The backfill rewrites rows and the index build locks the table briefly: stop
the stack before upgrading.

Revision ID: 0081
Revises: 0080
Create Date: 2027-01-02 12:00:00.000000
"""

from __future__ import annotations

import logging
import uuid
from collections.abc import Sequence
from datetime import datetime
from types import SimpleNamespace
from typing import Any, cast

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0081"
down_revision: str | None = "0080"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

logger = logging.getLogger("alembic.runtime.migration")

# The uuid5 namespace of backfilled piece rows. Fixed forever: a re-run of the
# backfill (after a downgrade) must give the same ids.
PIECE_ROW_NAMESPACE = uuid.UUID("6f1d3c8e-2a44-5b7e-9c1f-0b8a1e5d0081")


def piece_row_id(segment_id: uuid.UUID, start: int, end: int) -> uuid.UUID:
    """The id a backfilled row of this piece gets."""
    return uuid.uuid5(PIECE_ROW_NAMESPACE, f"{segment_id}:{start}:{end}")


def _derived_pieces(
    conn: sa.Connection, segment_id: uuid.UUID, cuts: list[int]
) -> list[tuple[int, int]] | None:
    """The pieces the parent's cuts derive, as ``(start, end)``, or ``None``
    when they don't derive two or more (the line renders whole)."""
    from voxint.adjudication.splits import derive_children
    from voxint.db.models import TranscriptSegment

    row = conn.execute(
        sa.text(
            "SELECT words, raw_text, enhanced_text, correction_trace, start_seconds,"
            " end_seconds FROM transcript_segments WHERE id = :id"
        ),
        {"id": segment_id},
    ).one()
    seg = SimpleNamespace(
        words=row.words,
        raw_text=row.raw_text,
        enhanced_text=row.enhanced_text,
        correction_trace=row.correction_trace,
        start_seconds=row.start_seconds,
        end_seconds=row.end_seconds,
    )
    children = derive_children(cast(TranscriptSegment, seg), cuts)
    if children is None or len(children) < 2:
        return None
    return [(child.word_start, child.word_end) for child in children]


def _active_cuts(conn: sa.Connection) -> dict[uuid.UUID, list[int]]:
    cuts: dict[uuid.UUID, list[int]] = {}
    for parent_id, word_index in conn.execute(
        sa.text(
            "SELECT parent_segment_id, word_index FROM segment_split_boundaries"
            " WHERE joined_at IS NULL ORDER BY parent_segment_id, word_index"
        )
    ):
        cuts.setdefault(parent_id, []).append(word_index)
    return cuts


def _backfill(conn: sa.Connection) -> None:
    moved = skipped_underivable = skipped_corrected = 0
    for segment_id, cuts in _active_cuts(conn).items():
        review = conn.execute(
            sa.text(
                "SELECT pipeline_run_id, verified_at, corrected_text"
                " FROM segment_review_states WHERE transcript_segment_id = :id"
            ),
            {"id": segment_id},
        ).one_or_none()
        pieces = _derived_pieces(conn, segment_id, cuts)
        if pieces is None:
            skipped_underivable += 1
            continue
        if review is not None and review.corrected_text is not None:
            skipped_corrected += 1
            continue
        if review is None or review.verified_at is None:
            continue
        verified_at: datetime = review.verified_at
        for start, end in pieces:
            conn.execute(
                sa.text(
                    "INSERT INTO segment_piece_states (id, transcript_segment_id,"
                    " pipeline_run_id, start_word_index, end_word_index, verified_at,"
                    " revision) VALUES (:id, :seg, :run, :start, :end, :verified, 1)"
                ),
                {
                    "id": piece_row_id(segment_id, start, end),
                    "seg": segment_id,
                    "run": review.pipeline_run_id,
                    "start": start,
                    "end": end,
                    "verified": verified_at,
                },
            )
        conn.execute(
            sa.text(
                "UPDATE segment_review_states SET verified_at = NULL"
                " WHERE transcript_segment_id = :id"
            ),
            {"id": segment_id},
        )
        moved += 1
    logger.info(
        "0081: moved the verified mark of %d split lines to their pieces; skipped %d"
        " split lines whose pieces no longer derive and %d that hold a line correction",
        moved, skipped_underivable, skipped_corrected,
    )


def upgrade() -> None:
    op.create_table(
        "segment_piece_states",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("transcript_segment_id", sa.Uuid(), nullable=False),
        sa.Column("pipeline_run_id", sa.Uuid(), nullable=False),
        sa.Column("start_word_index", sa.Integer(), nullable=False),
        sa.Column("end_word_index", sa.Integer(), nullable=False),
        sa.Column("corrected_text", sa.Text(), nullable=True),
        sa.Column("corrected_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("verified_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("revision", sa.Integer(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("superseded_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("superseded_by", sa.Text(), nullable=True),
        sa.CheckConstraint(
            "start_word_index >= 0 AND end_word_index > start_word_index",
            name="segment_piece_states_word_range_check",
        ),
        sa.CheckConstraint(
            "(corrected_text IS NULL) = (corrected_at IS NULL)",
            name="segment_piece_states_corrected_pair_check",
        ),
        sa.CheckConstraint(
            "corrected_text IS NULL OR char_length(corrected_text) <= 20000",
            name="segment_piece_states_corrected_len_check",
        ),
        sa.CheckConstraint(
            "(superseded_at IS NULL) = (superseded_by IS NULL)",
            name="segment_piece_states_superseded_pair_check",
        ),
        sa.CheckConstraint("revision >= 1", name="segment_piece_states_revision_check"),
        sa.ForeignKeyConstraint(["pipeline_run_id"], ["pipeline_runs.id"]),
        sa.ForeignKeyConstraint(
            ["transcript_segment_id"], ["transcript_segments.id"], ondelete="CASCADE"
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "uq_segment_piece_states_live_range",
        "segment_piece_states",
        ["transcript_segment_id", "start_word_index", "end_word_index"],
        unique=True,
        postgresql_where=sa.text("superseded_at IS NULL"),
    )
    op.create_index("ix_segment_piece_states_run", "segment_piece_states", ["pipeline_run_id"])
    op.add_column("segment_review_states", sa.Column("effective_text", sa.Text(), nullable=True))
    # Partial GIN: only lines with a piece correction carry lexemes. The DDL
    # literal is pinned to voxint.db.search by a contract test.
    op.execute(
        "CREATE INDEX segment_review_states_effective_fts_idx "
        "ON segment_review_states USING gin (to_tsvector('english', effective_text)) "
        "WHERE effective_text IS NOT NULL"
    )
    _backfill(op.get_bind())


def _restore_line_marks(conn: sa.Connection) -> int:
    """Put the line's verified mark back on every split parent whose derived
    pieces are all verified by live rows. Returns how many lines got it."""
    live: dict[uuid.UUID, dict[tuple[int, int], Any]] = {}
    runs: dict[uuid.UUID, uuid.UUID] = {}
    for row in conn.execute(
        sa.text(
            "SELECT transcript_segment_id, pipeline_run_id, start_word_index,"
            " end_word_index, verified_at FROM segment_piece_states"
            " WHERE superseded_at IS NULL"
        )
    ):
        live.setdefault(row.transcript_segment_id, {})[
            (row.start_word_index, row.end_word_index)
        ] = row.verified_at
        runs[row.transcript_segment_id] = row.pipeline_run_id
    cuts = _active_cuts(conn)
    restored = 0
    for segment_id, rows in live.items():
        if segment_id not in cuts:
            continue
        pieces = _derived_pieces(conn, segment_id, cuts[segment_id])
        if pieces is None:
            continue
        marks = [rows.get(piece) for piece in pieces]
        if any(mark is None for mark in marks):
            continue
        conn.execute(
            postgresql.insert(
                sa.table(
                    "segment_review_states",
                    sa.column("transcript_segment_id"),
                    sa.column("pipeline_run_id"),
                    sa.column("verified_at"),
                )
            )
            .values(
                transcript_segment_id=segment_id,
                pipeline_run_id=runs[segment_id],
                verified_at=max(marks),
            )
            .on_conflict_do_update(
                index_elements=["transcript_segment_id"],
                set_={"verified_at": max(marks)},
            )
        )
        restored += 1
    return restored


def downgrade() -> None:
    conn = op.get_bind()
    corrected = conn.execute(
        sa.text(
            "SELECT count(*) FROM segment_piece_states"
            " WHERE superseded_at IS NULL AND corrected_text IS NOT NULL"
        )
    ).scalar_one()
    if corrected:
        raise RuntimeError(
            f"0081 downgrade refused: {corrected} split-line pieces hold edited text,"
            " which the older schema has nowhere to keep. Join those lines back into"
            " one line, or clear their edits, first."
        )
    restored = _restore_line_marks(conn)
    logger.info("0081 downgrade: put the verified mark back on %d split lines", restored)
    op.execute("DROP INDEX segment_review_states_effective_fts_idx")
    op.drop_column("segment_review_states", "effective_text")
    op.drop_index("ix_segment_piece_states_run", table_name="segment_piece_states")
    op.drop_index("uq_segment_piece_states_live_range", table_name="segment_piece_states")
    op.drop_table("segment_piece_states")
