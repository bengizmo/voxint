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

Backfill, in Python, because it needs the checks that say whether a line's
cuts still derive pieces. This file carries a frozen copy of them (it imports
nothing from voxint, so a later release's rules can't change what it does).
Every split parent whose pieces derive and whose line is verified gets a
verified row per piece, with the line's timestamp, and the line's own mark is
cleared in the same transaction (a later join must not bring it back). A
parent that also holds a line correction gets the same rows; its correction
stays on the line. Row ids are uuid5 of the segment and range, so upgrade,
downgrade, upgrade gives the same rows. Split parents whose pieces no longer
derive are skipped. The counts go to the migration log.

Downgrade refuses while any live row holds corrected text: that text has
nowhere to go in 0080's schema. Otherwise it puts the line's mark back where
every derived piece is verified (the latest piece timestamp) and drops the
table, the column and the index. A verified piece on a line that is only
partly verified, or whose pieces no longer derive, has no mark to go back to
and is dropped; the migration log gives the count of such lines and of the
part marks dropped.

The backfill rewrites rows and the index build locks the table briefly: stop
the stack before upgrading.

Revision ID: 0081
Revises: 0080
Create Date: 2027-01-02 12:00:00.000000
"""

from __future__ import annotations

import logging
import math
import uuid
from collections.abc import Sequence
from datetime import datetime
from itertools import pairwise
from typing import Any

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


# -- Frozen derivation ----------------------------------------------------------
#
# A copy of voxint.adjudication.splits (validated_words, trace_has_entries,
# reconcatenates, splittable_words and derive_children's partition) as it stood
# when this migration was written. A migration must behave the same on every
# later release, so it imports nothing from voxint: the app's rules may change
# and the two copies may drift apart by design. A test checks they agree on
# today's fixtures.

_WORD_TIME_TOLERANCE = 1e-6


def _validated_word_texts(
    raw: object, lo: float, hi: float, *, min_words: int
) -> list[str] | None:
    if not isinstance(raw, list) or len(raw) < min_words:
        return None
    out: list[str] = []
    prev_start = -math.inf
    for item in raw:
        if not isinstance(item, dict):
            return None
        text = item.get("word")
        if not isinstance(text, str) or text == "":
            return None
        raw_start = item.get("start")
        raw_end = item.get("end")
        if isinstance(raw_start, bool) or isinstance(raw_end, bool):
            return None
        if not isinstance(raw_start, (int, float)) or not isinstance(raw_end, (int, float)):
            return None
        start = float(raw_start)
        end = float(raw_end)
        if not (math.isfinite(start) and math.isfinite(end)) or end < start:
            return None
        if (
            start < prev_start
            or start < lo - _WORD_TIME_TOLERANCE
            or end > hi + _WORD_TIME_TOLERANCE
        ):
            return None
        prev_start = start
        out.append(text)
    return out


def _trace_has_entries(trace: object) -> bool:
    if not isinstance(trace, dict):
        return False
    entries = trace.get("entries")
    return isinstance(entries, list) and len(entries) > 0


def frozen_piece_ranges(
    *,
    words: object,
    raw_text: str,
    enhanced_text: str | None,
    correction_trace: object,
    start_seconds: float,
    end_seconds: float,
    cuts: list[int],
) -> list[tuple[int, int]] | None:
    """The pieces a line's cuts derive, as ``(start, end)`` word ranges, or
    ``None`` when they don't derive two or more (the line renders whole)."""
    texts = _validated_word_texts(words, start_seconds, end_seconds, min_words=2)
    if texts is None or _trace_has_entries(correction_trace):
        return None
    joined = "".join(texts)
    if joined != raw_text and joined.strip() != raw_text.strip():
        return None
    if enhanced_text is not None and enhanced_text.strip() != raw_text.strip():
        return None
    n = len(texts)
    bounds = [0, *sorted({c for c in cuts if 0 < c < n}), n]
    ranges = list(pairwise(bounds))
    return ranges if len(ranges) >= 2 else None


def _derived_pieces(
    conn: sa.Connection, segment_id: uuid.UUID, cuts: list[int]
) -> list[tuple[int, int]] | None:
    row = conn.execute(
        sa.text(
            "SELECT words, raw_text, enhanced_text, correction_trace, start_seconds,"
            " end_seconds FROM transcript_segments WHERE id = :id"
        ),
        {"id": segment_id},
    ).one()
    return frozen_piece_ranges(
        words=row.words,
        raw_text=row.raw_text,
        enhanced_text=row.enhanced_text,
        correction_trace=row.correction_trace,
        start_seconds=row.start_seconds,
        end_seconds=row.end_seconds,
        cuts=cuts,
    )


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
            # The line correction stays on the line (it has no piece to go
            # to); only its verified mark moves, so it stays counted and shown.
            skipped_corrected += 1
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
        " split lines whose pieces no longer derive; left the line correction of %d"
        " split lines on the line",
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


def _restore_line_marks(conn: sa.Connection) -> tuple[int, int, int]:
    """Put the line's verified mark back on every split parent whose derived
    pieces are all verified by live rows. Returns how many lines got it, how
    many lines hold a verified piece whose mark can't go back (partly
    verified, or pieces that no longer derive), and how many piece marks
    those lines hold."""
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
    restored = dropped = dropped_marks = 0
    for segment_id, rows in live.items():
        marked = sum(mark is not None for mark in rows.values())
        any_mark = marked > 0
        pieces = (
            _derived_pieces(conn, segment_id, cuts[segment_id])
            if segment_id in cuts
            else None
        )
        if pieces is None:
            dropped += any_mark
            dropped_marks += marked
            continue
        marks = [rows.get(piece) for piece in pieces]
        if any(mark is None for mark in marks):
            dropped += any_mark
            dropped_marks += marked
            continue
        latest = max(mark for mark in marks if mark is not None)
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
                verified_at=latest,
            )
            .on_conflict_do_update(
                index_elements=["transcript_segment_id"],
                set_={"verified_at": latest},
            )
        )
        restored += 1
    return restored, dropped, dropped_marks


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
    restored, dropped, dropped_marks = _restore_line_marks(conn)
    logger.info(
        "0081 downgrade: put the verified mark back on %d split lines; %d split lines"
        " had verified parts whose mark can't go back (partly verified, or parts that"
        " no longer derive), and their %d part marks are dropped",
        restored, dropped, dropped_marks,
    )
    op.execute("DROP INDEX segment_review_states_effective_fts_idx")
    op.drop_column("segment_review_states", "effective_text")
    op.drop_index("ix_segment_piece_states_run", table_name="segment_piece_states")
    op.drop_index("uq_segment_piece_states_live_range", table_name="segment_piece_states")
    op.drop_table("segment_piece_states")
