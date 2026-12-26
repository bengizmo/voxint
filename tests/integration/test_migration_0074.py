"""Migration 0074 (split join tombstone), up/down and its DB invariants (#833).

Real alembic against the worker's test database (head restored in teardown): a
joined cut stays as a row, the same word can be cut again once the earlier cut
is joined, the join stamp is set together and once, cut columns are immutable,
the parent cascade still deletes cuts, and downgrade to 0073 refuses while
joined cuts exist and otherwise keeps active cuts and restores the full unique
constraint.
"""

import uuid
from collections.abc import Iterator
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import Engine, inspect, text
from sqlalchemy.exc import DBAPIError, IntegrityError

from tests.integration.test_migration_0023 import _seed_segment

REPO_ROOT = Path(__file__).resolve().parents[2]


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


def _cut(engine: Engine, run_id: uuid.UUID, seg_id: uuid.UUID, word_index: int) -> uuid.UUID:
    cut_id = uuid.uuid4()
    with engine.connect() as conn:
        conn.execute(
            text(
                "INSERT INTO segment_split_boundaries"
                " (id, pipeline_run_id, parent_segment_id, word_index, operator)"
                " VALUES (:id, :r, :p, :w, 'ben')"
            ),
            {"id": cut_id, "r": run_id, "p": seg_id, "w": word_index},
        )
        conn.commit()
    return cut_id


def _join(engine: Engine, cut_id: uuid.UUID, key: str | None = "k1") -> None:
    with engine.connect() as conn:
        conn.execute(
            text(
                "UPDATE segment_split_boundaries"
                " SET joined_at = now(), joined_by = 'ben', join_key = :k WHERE id = :i"
            ),
            {"i": cut_id, "k": key},
        )
        conn.commit()


def _count(engine: Engine, seg_id: uuid.UUID) -> int:
    with engine.connect() as conn:
        return int(
            conn.execute(
                text("SELECT count(*) FROM segment_split_boundaries WHERE parent_segment_id = :p"),
                {"p": seg_id},
            ).scalar_one()
        )


def test_joined_cut_frees_the_word_for_a_new_cut(engine: Engine, alembic_cfg: Config) -> None:
    run_id, seg_id = _seed_segment(engine)
    first = _cut(engine, run_id, seg_id, 1)
    with pytest.raises(IntegrityError):
        _cut(engine, run_id, seg_id, 1)  # one active cut per word
    _join(engine, first)
    _cut(engine, run_id, seg_id, 1)
    assert _count(engine, seg_id) == 2  # the joined cut stays as history


def test_join_stamp_shape_and_write_once(engine: Engine, alembic_cfg: Config) -> None:
    run_id, seg_id = _seed_segment(engine)
    cut_id = _cut(engine, run_id, seg_id, 1)
    with engine.connect() as conn, pytest.raises(IntegrityError):
        conn.execute(
            text("UPDATE segment_split_boundaries SET joined_at = now() WHERE id = :i"),
            {"i": cut_id},
        )  # joined_at without joined_by
    with engine.connect() as conn, pytest.raises(IntegrityError):
        conn.execute(
            text("UPDATE segment_split_boundaries SET join_key = 'x' WHERE id = :i"),
            {"i": cut_id},
        )  # a join key on an active cut
    _join(engine, cut_id)
    with engine.connect() as conn, pytest.raises(DBAPIError, match="write-once"):
        conn.execute(
            text("UPDATE segment_split_boundaries SET joined_by = 'other' WHERE id = :i"),
            {"i": cut_id},
        )


@pytest.mark.parametrize(
    "assignment",
    ["word_index = 2", "operator = 'x'", "idempotency_key = 'late'", "created_at = now()"],
)
def test_cut_columns_are_immutable(
    engine: Engine, alembic_cfg: Config, assignment: str
) -> None:
    run_id, seg_id = _seed_segment(engine)
    cut_id = _cut(engine, run_id, seg_id, 1)
    with engine.connect() as conn, pytest.raises(DBAPIError, match="immutable"):
        conn.execute(
            text(f"UPDATE segment_split_boundaries SET {assignment} WHERE id = :i"),
            {"i": cut_id},
        )


def test_split_key_is_unique(engine: Engine, alembic_cfg: Config) -> None:
    run_id, seg_id = _seed_segment(engine)
    with engine.connect() as conn:
        insert = text(
            "INSERT INTO segment_split_boundaries"
            " (id, pipeline_run_id, parent_segment_id, word_index, operator, idempotency_key)"
            " VALUES (:id, :r, :p, :w, 'ben', 'same')"
        )
        conn.execute(insert, {"id": uuid.uuid4(), "r": run_id, "p": seg_id, "w": 1})
        conn.commit()
        with pytest.raises(IntegrityError):
            conn.execute(insert, {"id": uuid.uuid4(), "r": run_id, "p": seg_id, "w": 2})


def test_parent_delete_still_cascades_joined_cuts(engine: Engine, alembic_cfg: Config) -> None:
    run_id, seg_id = _seed_segment(engine)
    _join(engine, _cut(engine, run_id, seg_id, 1))
    _cut(engine, run_id, seg_id, 1)
    with engine.connect() as conn:
        conn.execute(text("DELETE FROM transcript_segments WHERE id = :p"), {"p": seg_id})
        conn.commit()
    assert _count(engine, seg_id) == 0


def test_downgrade_refuses_while_joined_cuts_exist(
    engine: Engine, alembic_cfg: Config
) -> None:
    run_id, seg_id = _seed_segment(engine)
    _join(engine, _cut(engine, run_id, seg_id, 1))
    _cut(engine, run_id, seg_id, 1)  # an active cut at the same word as the joined one
    with pytest.raises(RuntimeError, match="joined split cut"):
        command.downgrade(alembic_cfg, "0073")
    cols = {c["name"] for c in inspect(engine).get_columns("segment_split_boundaries")}
    assert "joined_at" in cols  # nothing was changed
    assert _count(engine, seg_id) == 2


def test_downgrade_without_joined_cuts_keeps_active_cuts(
    engine: Engine, alembic_cfg: Config
) -> None:
    run_id, seg_id = _seed_segment(engine)
    _cut(engine, run_id, seg_id, 1)
    command.downgrade(alembic_cfg, "0073")
    cols = {c["name"] for c in inspect(engine).get_columns("segment_split_boundaries")}
    assert {"joined_at", "joined_by", "join_key", "idempotency_key"}.isdisjoint(cols)
    assert _count(engine, seg_id) == 1
    with pytest.raises(IntegrityError):
        _cut(engine, run_id, seg_id, 1)  # the full unique constraint is back
    command.upgrade(alembic_cfg, "head")
    assert _count(engine, seg_id) == 1
