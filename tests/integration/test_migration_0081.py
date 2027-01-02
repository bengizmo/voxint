"""Migration 0081: per-piece review state for split lines (plan 2026-12-31-09-54,
slice 3).

Real Postgres. The upgrade moves a verified split line's mark onto one row per
derived piece (uuid5 ids, the line's timestamp) and clears the line's mark; it
skips split lines whose pieces no longer derive and split lines holding a line
correction. The downgrade refuses while a live piece row holds edited text,
puts the line's mark back only where every piece is verified, and a second
upgrade gives the same rows.
"""

from __future__ import annotations

import importlib.util
import uuid
from collections.abc import Iterator
from datetime import UTC, datetime
from types import ModuleType

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import Engine, inspect, text
from sqlalchemy.orm import Session

from tests.integration.conftest import REPO_ROOT
from tests.integration.test_speaker_enrollment import make_completed_run
from voxint.db.models import SegmentSplitBoundary, TranscriptSegment

pytestmark = pytest.mark.usefixtures("session_factory")

_WORDS = [
    {"start": 0.0, "end": 0.4, "word": "One"},
    {"start": 0.5, "end": 0.9, "word": " two"},
    {"start": 1.0, "end": 1.4, "word": " three"},
    {"start": 1.5, "end": 1.9, "word": " four"},
]
_RAW = "One two three four"
_STAMP = datetime(2026, 12, 30, 9, 15, 0, tzinfo=UTC)


def _migration() -> ModuleType:
    path = REPO_ROOT / "alembic" / "versions" / "0081_segment_piece_states.py"
    spec = importlib.util.spec_from_file_location("migration_0081", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture()
def alembic_cfg(engine: Engine) -> Iterator[Config]:
    cfg = Config(str(REPO_ROOT / "alembic.ini"))
    cfg.set_main_option("script_location", str(REPO_ROOT / "alembic"))
    try:
        yield cfg
    finally:
        with engine.connect() as conn:
            conn.execute(text("DROP SCHEMA public CASCADE"))
            conn.execute(text("CREATE SCHEMA public"))
            conn.commit()
        command.upgrade(cfg, "head")


def _segment(
    session: Session, run_id: uuid.UUID, index: int, *, cuts: tuple[int, ...] = (),
    enhanced: str | None = None,
) -> uuid.UUID:
    seg = TranscriptSegment(
        pipeline_run_id=run_id, segment_index=index, start_seconds=0.0, end_seconds=2.0,
        raw_text=_RAW, enhanced_text=enhanced, diarization_label="S0", words=_WORDS,
    )
    session.add(seg)
    session.flush()
    for word in cuts:
        session.add(
            SegmentSplitBoundary(
                pipeline_run_id=run_id, parent_segment_id=seg.id, word_index=word,
                operator="reviewer",
            )
        )
    session.flush()
    return seg.id


def _review(
    session: Session, run_id: uuid.UUID, seg_id: uuid.UUID, *,
    verified: datetime | None = _STAMP, corrected: str | None = None,
) -> None:
    # Raw SQL: the ORM model already has 0081's effective_text column.
    session.execute(
        text(
            "INSERT INTO segment_review_states (transcript_segment_id, pipeline_run_id,"
            " verified_at, corrected_text, corrected_at) VALUES (:s, :r, :v, :c, :ca)"
        ),
        {"s": seg_id, "r": run_id, "v": verified, "c": corrected,
         "ca": _STAMP if corrected is not None else None},
    )


def _line_mark(engine: Engine, seg_id: uuid.UUID) -> datetime | None:
    with engine.connect() as conn:
        value: datetime | None = conn.execute(
            text("SELECT verified_at FROM segment_review_states WHERE transcript_segment_id = :s"),
            {"s": seg_id},
        ).scalar_one_or_none()
        return value


def _piece_rows(engine: Engine, seg_id: uuid.UUID) -> list[tuple[uuid.UUID, int, int, datetime]]:
    with engine.connect() as conn:
        return [
            (row.id, row.start_word_index, row.end_word_index, row.verified_at)
            for row in conn.execute(
                text(
                    "SELECT id, start_word_index, end_word_index, verified_at"
                    " FROM segment_piece_states WHERE transcript_segment_id = :s"
                    " ORDER BY start_word_index"
                ),
                {"s": seg_id},
            )
        ]


def _seed_at_0080(engine: Engine) -> dict[str, uuid.UUID]:
    with Session(engine) as session:
        run_id = make_completed_run(session)
        segs = {
            # Three derivable pieces, verified: moves to the pieces.
            "split": _segment(session, run_id, 0, cuts=(1, 3)),
            # Re-worded after the split: its cuts derive nothing, stays.
            "underivable": _segment(session, run_id, 1, cuts=(2,), enhanced="Won too free for"),
            # A split line holding a line correction: skipped, stays.
            "corrected": _segment(session, run_id, 2, cuts=(2,)),
            # Unsplit and verified: untouched.
            "whole": _segment(session, run_id, 3),
            # Split, not verified: no rows.
            "unverified": _segment(session, run_id, 4, cuts=(2,)),
        }
        for key in ("split", "underivable", "whole"):
            _review(session, run_id, segs[key])
        _review(session, run_id, segs["corrected"], corrected="One two, three four")
        _review(session, run_id, segs["unverified"], verified=None)
        session.commit()
    segs["run"] = run_id
    return segs


def test_upgrade_moves_verified_split_lines_onto_their_pieces(
    engine: Engine, alembic_cfg: Config, caplog: pytest.LogCaptureFixture
) -> None:
    command.downgrade(alembic_cfg, "0080")
    assert "segment_piece_states" not in inspect(engine).get_table_names()
    segs = _seed_at_0080(engine)
    with caplog.at_level("INFO", logger="alembic.runtime.migration"):
        command.upgrade(alembic_cfg, "0081")
    module = _migration()
    split = segs["split"]
    assert _piece_rows(engine, split) == [
        (module.piece_row_id(split, 0, 1), 0, 1, _STAMP),
        (module.piece_row_id(split, 1, 3), 1, 3, _STAMP),
        (module.piece_row_id(split, 3, 4), 3, 4, _STAMP),
    ]
    assert _line_mark(engine, split) is None
    for key in ("underivable", "corrected", "whole"):
        assert _piece_rows(engine, segs[key]) == []
        assert _line_mark(engine, segs[key]) == _STAMP
    assert _piece_rows(engine, segs["unverified"]) == []
    assert "moved the verified mark of 1 split lines" in caplog.text
    assert "skipped 1 split lines whose pieces no longer derive and 1 that hold" in caplog.text
    with engine.connect() as conn:
        assert conn.execute(
            text("SELECT count(*) FROM segment_review_states WHERE effective_text IS NOT NULL")
        ).scalar_one() == 0


def test_downgrade_restores_fully_verified_lines_and_reupgrade_gives_the_same_rows(
    engine: Engine, alembic_cfg: Config
) -> None:
    command.downgrade(alembic_cfg, "0080")
    segs = _seed_at_0080(engine)
    command.upgrade(alembic_cfg, "0081")
    first = _piece_rows(engine, segs["split"])
    # Unverify one piece of another split line: it must not get a line mark.
    with engine.begin() as conn:
        conn.execute(
            text(
                "INSERT INTO segment_piece_states (id, transcript_segment_id, pipeline_run_id,"
                " start_word_index, end_word_index, verified_at, revision)"
                " VALUES (:id, :s, :r, 0, 2, :v, 1)"
            ),
            {"id": uuid.uuid4(), "s": segs["unverified"], "r": segs["run"], "v": _STAMP},
        )
    command.downgrade(alembic_cfg, "0080")
    assert "segment_piece_states" not in inspect(engine).get_table_names()
    columns = {c["name"] for c in inspect(engine).get_columns("segment_review_states")}
    assert "effective_text" not in columns
    assert _line_mark(engine, segs["split"]) == _STAMP
    assert _line_mark(engine, segs["unverified"]) is None
    command.upgrade(alembic_cfg, "0081")
    assert _piece_rows(engine, segs["split"]) == first
    assert _line_mark(engine, segs["split"]) is None


def test_downgrade_refuses_while_a_piece_holds_edited_text(
    engine: Engine, alembic_cfg: Config
) -> None:
    command.downgrade(alembic_cfg, "0080")
    segs = _seed_at_0080(engine)
    command.upgrade(alembic_cfg, "0081")
    with engine.begin() as conn:
        conn.execute(
            text(
                "UPDATE segment_piece_states SET corrected_text = 'Three.', corrected_at = now()"
                " WHERE transcript_segment_id = :s AND start_word_index = 1"
            ),
            {"s": segs["split"]},
        )
    with pytest.raises(RuntimeError, match="1 split-line pieces hold edited text"):
        command.downgrade(alembic_cfg, "0080")
    # Nothing changed: the table, the text and the rows are all still there.
    assert "segment_piece_states" in inspect(engine).get_table_names()
    with engine.connect() as conn:
        assert conn.execute(
            text("SELECT corrected_text FROM segment_piece_states WHERE start_word_index = 1"
                 " AND transcript_segment_id = :s"),
            {"s": segs["split"]},
        ).scalar_one() == "Three."
    assert _line_mark(engine, segs["split"]) is None
