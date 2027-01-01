"""Migration 0078 (re-match counter, speaker_recognised activity kind), up and
down over populated tables (#935).

Real alembic against the shared test database (head restored in teardown).
Existing runs get ``rematch_seq`` 0; the widened CHECK admits
``speaker_recognised`` and matches :class:`ActivityKind`; downgrade deletes
only the recognition rows, restores the old CHECK and drops the column.
"""

from __future__ import annotations

import re
import uuid
from collections.abc import Iterator
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import Connection, Engine, inspect, text
from sqlalchemy.exc import IntegrityError

from voxint.db.models import ActivityKind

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


def _run(conn: Connection) -> uuid.UUID:
    media_id, run_id = uuid.uuid4(), uuid.uuid4()
    conn.execute(
        text("INSERT INTO media_items (id, source_path) VALUES (:id, :p)"),
        {"id": media_id, "p": f"incoming/{media_id}.wav"},
    )
    conn.execute(
        text(
            "INSERT INTO pipeline_runs (id, media_item_id, status, revision)"
            " VALUES (:id, :m, 'completed', 0)"
        ),
        {"id": run_id, "m": media_id},
    )
    return run_id


def _event(conn: Connection, kind: str, run_id: uuid.UUID) -> None:
    conn.execute(
        text(
            "INSERT INTO activity_events (kind, pipeline_run_id, title, href, occurrence_key)"
            " VALUES (:k, :r, 't', '/h', :key)"
        ),
        {"k": kind, "r": run_id, "key": f"{kind}:{uuid.uuid4().hex}"},
    )


def _check_kinds(conn: Connection) -> set[str]:
    definition = conn.scalar(
        text(
            "SELECT pg_get_constraintdef(oid) FROM pg_constraint"
            " WHERE conname = 'activity_events_kind_check'"
        )
    )
    assert definition is not None
    return set(re.findall(r"'([a-z_]+)'", definition))


def test_activity_kind_matches_the_check_at_head(engine: Engine) -> None:
    with engine.connect() as conn:
        assert _check_kinds(conn) == {k.value for k in ActivityKind}


def test_upgrade_and_downgrade_over_populated_tables(
    engine: Engine, alembic_cfg: Config
) -> None:
    command.downgrade(alembic_cfg, "0077")
    with engine.begin() as conn:
        run_id = _run(conn)
        _event(conn, "run_completed", run_id)
        _event(conn, "speaker_identified", run_id)
        with pytest.raises(IntegrityError), conn.begin_nested():
            _event(conn, "speaker_recognised", run_id)

    command.upgrade(alembic_cfg, "0078")
    with engine.begin() as conn:
        assert conn.scalar(
            text("SELECT rematch_seq FROM pipeline_runs WHERE id = :id"), {"id": run_id}
        ) == 0
        # A plain, validated CHECK: no NOT VALID leftover.
        assert conn.scalar(
            text(
                "SELECT convalidated FROM pg_constraint"
                " WHERE conname = 'activity_events_kind_check'"
            )
        )
        _event(conn, "speaker_recognised", run_id)
        # A new run defaults to 0 without naming the column.
        assert conn.scalar(
            text("SELECT rematch_seq FROM pipeline_runs WHERE id = :id"), {"id": _run(conn)}
        ) == 0

    command.downgrade(alembic_cfg, "0077")
    assert "rematch_seq" not in {c["name"] for c in inspect(engine).get_columns("pipeline_runs")}
    with engine.begin() as conn:
        kinds = set(conn.scalars(text("SELECT kind FROM activity_events")))
        assert kinds == {"run_completed", "speaker_identified"}
        assert _check_kinds(conn) == {"run_completed", "speaker_identified"}
