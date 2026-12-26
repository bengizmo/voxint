"""Migration 0075 (speaker naming history), up/down and its DB invariants.

Real alembic against the shared test database (head restored in teardown):
the voice counter starts at the highest "Voice N" already on the roster, the
name history is append-only apart from a user's deletion clearing user_id,
and downgrade to 0074 drops both tables and the trigger function.
"""

import uuid
from collections.abc import Iterator
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import Engine, inspect, text
from sqlalchemy.exc import DBAPIError, IntegrityError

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


def _speaker(conn: object, name: str) -> uuid.UUID:
    speaker_id = uuid.uuid4()
    conn.execute(  # type: ignore[attr-defined]
        text("INSERT INTO speakers (id, display_name) VALUES (:id, :n)"),
        {"id": speaker_id, "n": name},
    )
    return speaker_id


def test_upgrade_seeds_the_counter_and_downgrade_drops_everything(
    engine: Engine, alembic_cfg: Config
) -> None:
    command.downgrade(alembic_cfg, "0074")
    with engine.begin() as conn:
        _speaker(conn, "Voice 3")
        _speaker(conn, "Voice 12")
        _speaker(conn, "Voice 12b")
        _speaker(conn, "Sam")
    command.upgrade(alembic_cfg, "0075")
    with engine.connect() as conn:
        assert conn.scalar(text("SELECT last_number FROM speaker_voice_counter")) == 12
        with pytest.raises(IntegrityError):
            conn.execute(text("INSERT INTO speaker_voice_counter (id, last_number) VALUES (2, 0)"))
        conn.rollback()
    command.downgrade(alembic_cfg, "0074")
    tables = set(inspect(engine).get_table_names())
    assert not {"speaker_name_events", "speaker_voice_counter"} & tables
    with engine.connect() as conn:
        assert (
            conn.scalar(
                text(
                    "SELECT count(*) FROM pg_proc"
                    " WHERE proname = 'speaker_name_events_append_only'"
                )
            )
            == 0
        )


def test_name_history_is_append_only_except_clearing_a_user(
    engine: Engine, alembic_cfg: Config
) -> None:
    with engine.begin() as conn:
        speaker = _speaker(conn, "Priya")
        user = uuid.uuid4()
        conn.execute(
            text(
                "INSERT INTO users (id, username, password_hash, role)"
                " VALUES (:id, 'ann', 'x', 'admin')"
            ),
            {"id": user},
        )
        event = uuid.uuid4()
        conn.execute(
            text(
                "INSERT INTO speaker_name_events (id, speaker_id, kind, old_name, new_name,"
                " placeholder, affected_run_ids, undo_expires_at, operator, user_id,"
                " idempotency_key) VALUES (:id, :s, 'rename', 'Voice 1', 'Priya', true,"
                " '[]', now(), 'ann', :u, :k)"
            ),
            {"id": event, "s": speaker, "u": user, "k": uuid.uuid4().hex},
        )
    for statement in (
        "UPDATE speaker_name_events SET new_name = 'X'",
        "DELETE FROM speaker_name_events",
    ):
        with engine.connect() as conn, pytest.raises(DBAPIError, match="append-only"):
            conn.execute(text(statement))
    # An undo row must name the rename it voids; a rename must carry a window.
    with engine.connect() as conn, pytest.raises(IntegrityError):
        conn.execute(
            text(
                "INSERT INTO speaker_name_events (id, speaker_id, kind, old_name, new_name,"
                " placeholder, affected_run_ids, operator, idempotency_key)"
                " VALUES (:id, :s, 'rename', 'a', 'b', false, '[]', 'ann', 'k2')"
            ),
            {"id": uuid.uuid4(), "s": speaker},
        )
    with engine.begin() as conn:
        conn.execute(text("UPDATE speaker_name_events SET user_id = NULL"))
        assert conn.scalar(text("SELECT user_id FROM speaker_name_events")) is None
