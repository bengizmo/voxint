"""Migration 0081: per-piece review state for split lines (plan 2026-12-31-09-54,
slice 3).

Real Postgres. The upgrade moves a verified split line's mark onto one row per
derived piece (uuid5 ids, the line's timestamp) and clears the line's mark; it
skips split lines whose pieces no longer derive, and leaves a line correction
on its line while still moving that line's mark. The downgrade refuses while
a live piece row holds edited text, puts the line's mark back only where every
piece is verified, and a second upgrade gives the same rows.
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
            # A split line holding a line correction: the mark moves, the
            # correction stays on the line.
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
    corrected = segs["corrected"]
    assert _piece_rows(engine, corrected) == [
        (module.piece_row_id(corrected, 0, 2), 0, 2, _STAMP),
        (module.piece_row_id(corrected, 2, 4), 2, 4, _STAMP),
    ]
    assert _line_mark(engine, corrected) is None
    with engine.connect() as conn:
        assert conn.execute(
            text(
                "SELECT corrected_text FROM segment_review_states"
                " WHERE transcript_segment_id = :s"
            ),
            {"s": corrected},
        ).scalar_one() == "One two, three four"
    for key in ("underivable", "whole"):
        assert _piece_rows(engine, segs[key]) == []
        assert _line_mark(engine, segs[key]) == _STAMP
    assert _piece_rows(engine, segs["unverified"]) == []
    assert "moved the verified mark of 2 split lines" in caplog.text
    assert "skipped 1 split lines whose pieces no longer derive" in caplog.text
    assert "left the line correction of 1 split lines on the line" in caplog.text
    with engine.connect() as conn:
        assert conn.execute(
            text("SELECT count(*) FROM segment_review_states WHERE effective_text IS NOT NULL")
        ).scalar_one() == 0


def test_downgrade_restores_fully_verified_lines_and_reupgrade_gives_the_same_rows(
    engine: Engine, alembic_cfg: Config, caplog: pytest.LogCaptureFixture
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
        # Two verified parts on a line whose pieces no longer derive: both
        # marks are dropped too.
        for start, end in ((0, 2), (2, 4)):
            conn.execute(
                text(
                    "INSERT INTO segment_piece_states (id, transcript_segment_id,"
                    " pipeline_run_id, start_word_index, end_word_index, verified_at,"
                    " revision) VALUES (:id, :s, :r, :start, :end, :v, 1)"
                ),
                {"id": uuid.uuid4(), "s": segs["underivable"], "r": segs["run"],
                 "start": start, "end": end, "v": _STAMP},
            )
    with caplog.at_level("INFO", logger="alembic.runtime.migration"):
        command.downgrade(alembic_cfg, "0080")
    # "split" and "corrected" get their mark back; the partly verified line's
    # mark can't go back, and the log says so.
    assert "put the verified mark back on 2 split lines; 2 split lines" in caplog.text
    assert "their 3 part marks are dropped" in caplog.text
    assert "segment_piece_states" not in inspect(engine).get_table_names()
    columns = {c["name"] for c in inspect(engine).get_columns("segment_review_states")}
    assert "effective_text" not in columns
    assert _line_mark(engine, segs["split"]) == _STAMP
    assert _line_mark(engine, segs["unverified"]) is None
    assert _line_mark(engine, segs["corrected"]) == _STAMP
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


# Lines the frozen derivation must agree with today's derive_children on: the
# fixtures above plus each reason a line stops deriving.
_PARITY_CASES: list[tuple[str, dict[str, object], list[int]]] = [
    ("three pieces", {}, [1, 3]),
    ("duplicate and unordered cuts", {}, [3, 1, 3]),
    ("out-of-range cuts only", {}, [0, 4, 9]),
    ("one cut", {}, [2]),
    ("re-worded", {"enhanced_text": "Won too free for"}, [2]),
    ("same words re-spaced", {"enhanced_text": " One two three four "}, [2]),
    ("a rule fired", {"correction_trace": {"entries": [{"id": "r"}]}}, [2]),
    ("pure LLM trace", {"correction_trace": {"entries": []}}, [2]),
    ("no words", {"words": None}, [2]),
    ("one word", {"words": _WORDS[:1], "raw_text": "One"}, [2]),
    ("not reconcatenating", {"raw_text": "One two three five"}, [2]),
    ("word outside the line", {"end_seconds": 1.0}, [2]),
    ("timings going back", {"words": [_WORDS[1], _WORDS[0], *_WORDS[2:]]}, [2]),
    ("boolean timing", {"words": [{"start": True, "end": 0.4, "word": "One"}, *_WORDS[1:]]},
     [2]),
    ("empty word", {"words": [{"start": 0.0, "end": 0.4, "word": ""}, *_WORDS[1:]]}, [2]),
]


@pytest.mark.parametrize(
    ("overrides", "cuts"),
    [(case[1], case[2]) for case in _PARITY_CASES],
    ids=[case[0] for case in _PARITY_CASES],
)
def test_frozen_derivation_agrees_with_todays_derive_children(
    overrides: dict[str, object], cuts: list[int]
) -> None:
    """The migration's frozen copy and the app's derivation agree today. They
    may drift apart by design once the app's rules change: then this test is
    updated to the cases where they still agree, never the migration."""
    from voxint.adjudication.splits import derive_children

    fields: dict[str, object] = {
        "words": _WORDS, "raw_text": _RAW, "enhanced_text": None,
        "correction_trace": [], "start_seconds": 0.0, "end_seconds": 2.0,
    }
    fields.update(overrides)
    seg = TranscriptSegment(**fields)
    children = derive_children(seg, cuts)
    expected = (
        [(child.word_start, child.word_end) for child in children]
        if children is not None and len(children) >= 2
        else None
    )
    frozen = _migration().frozen_piece_ranges(cuts=cuts, **fields)
    assert frozen == expected
