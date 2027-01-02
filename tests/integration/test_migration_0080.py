"""Migration 0080: the speaker_name_events delete guard (#935 finding 5).

Real Postgres: the guard lets a name event go only while the transaction-local
``voxint.delete_speaker_ids`` lists its speaker and no ruling names that
speaker, and a deferred check refuses a commit that deleted history but kept
the speaker. The UPDATE rule from 0075 is unchanged.
"""

from __future__ import annotations

import uuid
from collections.abc import Iterator

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import Connection, Engine, text
from sqlalchemy.exc import DBAPIError
from sqlalchemy.orm import Session

from tests.integration.conftest import REPO_ROOT
from tests.integration.test_speaker_enrollment import make_completed_run

# Every test here writes through the engine directly; the session_factory
# fixture's teardown truncates what they leave for the next test.
pytestmark = pytest.mark.usefixtures("session_factory")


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


def _speaker(conn: Connection, name: str) -> uuid.UUID:
    speaker_id = uuid.uuid4()
    conn.execute(
        text("INSERT INTO speakers (id, display_name) VALUES (:id, :n)"),
        {"id": speaker_id, "n": name},
    )
    return speaker_id


def _event(conn: Connection, speaker_id: uuid.UUID) -> uuid.UUID:
    event_id = uuid.uuid4()
    conn.execute(
        text(
            "INSERT INTO speaker_name_events (id, speaker_id, kind, old_name, new_name,"
            " placeholder, affected_run_ids, undo_expires_at, operator, idempotency_key)"
            " VALUES (:id, :s, 'rename', 'Voice 1', 'Priya', true, '[]', now(), 'ben', :k)"
        ),
        {"id": event_id, "s": speaker_id, "k": uuid.uuid4().hex},
    )
    return event_id


def _permit(conn: Connection, *speaker_ids: uuid.UUID) -> None:
    conn.execute(
        text("SELECT set_config('voxint.delete_speaker_ids', :ids, true)"),
        {"ids": ",".join(str(s) for s in speaker_ids)},
    )


def _seeded(engine: Engine) -> uuid.UUID:
    """A speaker with one name event, committed."""
    with engine.begin() as conn:
        speaker = _speaker(conn, f"Priya {uuid.uuid4().hex[:6]}")
        _event(conn, speaker)
    return speaker


def _events(engine: Engine, speaker_id: uuid.UUID) -> int:
    with engine.connect() as conn:
        return int(
            conn.execute(
                text("SELECT count(*) FROM speaker_name_events WHERE speaker_id = :s"),
                {"s": speaker_id},
            ).scalar_one()
        )


def test_delete_without_the_setting_is_refused(engine: Engine) -> None:
    speaker = _seeded(engine)
    with engine.connect() as conn, pytest.raises(DBAPIError, match="append-only"):
        conn.execute(text("DELETE FROM speaker_name_events"))
    assert _events(engine, speaker) == 1


def test_delete_for_a_speaker_not_listed_is_refused(engine: Engine) -> None:
    speaker = _seeded(engine)
    with engine.connect() as conn, pytest.raises(DBAPIError, match="append-only"):
        _permit(conn, uuid.uuid4())
        conn.execute(text("DELETE FROM speaker_name_events"))
    assert _events(engine, speaker) == 1


def test_delete_for_a_speaker_a_ruling_names_is_refused(engine: Engine) -> None:
    speaker = _seeded(engine)
    with Session(engine) as session:
        run = make_completed_run(session)
        session.execute(
            text(
                "INSERT INTO adjudication_decisions (id, pipeline_run_id, diarization_label,"
                " decision, speaker_id, operator, idempotency_key)"
                " VALUES (:id, :run, 'S0', 'assign', :s, 'ben', :k)"
            ),
            {"id": uuid.uuid4(), "run": run, "s": speaker, "k": uuid.uuid4().hex},
        )
        session.commit()
    with engine.connect() as conn, pytest.raises(DBAPIError, match="append-only"):
        _permit(conn, speaker)
        conn.execute(text("DELETE FROM speaker_name_events WHERE speaker_id = :s"), {"s": speaker})
    assert _events(engine, speaker) == 1


def test_deleting_history_but_keeping_the_speaker_cannot_commit(engine: Engine) -> None:
    speaker = _seeded(engine)
    with engine.connect() as conn:
        _permit(conn, speaker)
        conn.execute(text("DELETE FROM speaker_name_events WHERE speaker_id = :s"), {"s": speaker})
        with pytest.raises(DBAPIError, match="while the speaker remains"):
            conn.commit()
    assert _events(engine, speaker) == 1


def test_history_and_speaker_go_together(engine: Engine) -> None:
    speaker = _seeded(engine)
    with engine.begin() as conn:
        _permit(conn, speaker)
        conn.execute(text("DELETE FROM speaker_name_events WHERE speaker_id = :s"), {"s": speaker})
        conn.execute(text("DELETE FROM speakers WHERE id = :s"), {"s": speaker})
    assert _events(engine, speaker) == 0


def test_the_setting_ends_with_its_transaction(engine: Engine) -> None:
    """A pooled connection reused after a delete carries no permission."""
    first = _seeded(engine)
    second = _seeded(engine)
    with engine.connect() as conn:
        _permit(conn, first, second)
        conn.execute(text("DELETE FROM speaker_name_events WHERE speaker_id = :s"), {"s": first})
        conn.execute(text("DELETE FROM speakers WHERE id = :s"), {"s": first})
        conn.commit()
        with pytest.raises(DBAPIError, match="append-only"):
            conn.execute(
                text("DELETE FROM speaker_name_events WHERE speaker_id = :s"), {"s": second}
            )
        conn.rollback()
    assert _events(engine, second) == 1


def test_update_rule_is_unchanged(engine: Engine) -> None:
    speaker = _seeded(engine)
    with engine.connect() as conn, pytest.raises(DBAPIError, match="append-only"):
        _permit(conn, speaker)
        conn.execute(text("UPDATE speaker_name_events SET new_name = 'X'"))


def test_downgrade_restores_the_full_block(engine: Engine, alembic_cfg: Config) -> None:
    command.downgrade(alembic_cfg, "0079")
    with engine.begin() as conn:
        speaker = _speaker(conn, "Priya")
        _event(conn, speaker)
    with engine.connect() as conn, pytest.raises(DBAPIError, match=r"append-only \(DELETE"):
        _permit(conn, speaker)
        conn.execute(text("DELETE FROM speaker_name_events"))
    with engine.connect() as conn:
        names = set(
            conn.execute(
                text(
                    "SELECT proname FROM pg_proc WHERE proname IN"
                    " ('voxint_speaker_delete_permits', 'speaker_name_events_speaker_gone')"
                )
            ).scalars()
        )
    assert names == set()
    command.upgrade(alembic_cfg, "0080")
    with engine.begin() as conn:
        _permit(conn, speaker)
        conn.execute(text("DELETE FROM speaker_name_events WHERE speaker_id = :s"), {"s": speaker})
        conn.execute(text("DELETE FROM speakers WHERE id = :s"), {"s": speaker})
