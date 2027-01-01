"""Migration 0079 (stored placeholder state and provenance), up and down over
seeded history (#935 findings 3, 5, 9 and 10).

Real alembic against the shared test database (head restored in teardown).
The backfill marks a speaker a placeholder when auto-enrollment created it,
its name has the ``Voice N`` shape, and either no unvoided rename exists or its
name is back to the original placeholder name (the audit's restored Voice 1).
Provenance comes from the creating ruling's run and label where that ruling
still exists; a speaker whose source recording was purged keeps none.
"""

from __future__ import annotations

import json
import re
import uuid
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import Connection, Engine, inspect, text
from sqlalchemy.orm import Session

REPO_ROOT = Path(__file__).resolve().parents[2]
_T0 = datetime(2026, 12, 1, 9, 0, tzinfo=UTC)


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


@dataclass(frozen=True)
class _Run:
    media_id: uuid.UUID
    run_id: uuid.UUID


def _run(conn: Connection) -> _Run:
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
    return _Run(media_id, run_id)


def _speaker(conn: Connection, name: str, created_at: datetime) -> uuid.UUID:
    speaker_id = uuid.uuid4()
    conn.execute(
        text("INSERT INTO speakers (id, display_name, created_at) VALUES (:id, :n, :c)"),
        {"id": speaker_id, "n": name, "c": created_at},
    )
    return speaker_id


def _auto_enroll(
    conn: Connection, run: _Run, label: str, speaker_id: uuid.UUID, created_at: datetime
) -> None:
    """A ``system:auto_enroll`` label ruling; it proves creation when
    ``created_at`` is the speaker's own."""
    conn.execute(
        text(
            "INSERT INTO adjudication_decisions (id, pipeline_run_id, diarization_label,"
            " decision, speaker_id, operator, idempotency_key, created_at)"
            " VALUES (:id, :r, :l, 'auto_enroll', :s, 'system:auto_enroll', :k, :c)"
        ),
        {
            "id": uuid.uuid4(),
            "r": run.run_id,
            "l": label,
            "s": speaker_id,
            "k": f"auto:{uuid.uuid4().hex}",
            "c": created_at,
        },
    )


def _rename(
    conn: Connection,
    speaker_id: uuid.UUID,
    old: str,
    new: str,
    *,
    placeholder: bool,
    expires: datetime = _T0 + timedelta(days=1),
    affected: tuple[uuid.UUID, ...] = (),
) -> uuid.UUID:
    event_id = uuid.uuid4()
    conn.execute(
        text(
            "INSERT INTO speaker_name_events (id, speaker_id, kind, old_name, new_name,"
            " placeholder, affected_run_ids, undo_expires_at, operator, idempotency_key)"
            " VALUES (:id, :s, 'rename', :o, :n, :p, CAST(:a AS jsonb), :e, 'anna', :k)"
        ),
        {
            "id": event_id,
            "s": speaker_id,
            "o": old,
            "n": new,
            "p": placeholder,
            "a": json.dumps([str(r) for r in affected]),
            "e": expires,
            "k": f"rename:{uuid.uuid4().hex}",
        },
    )
    conn.execute(
        text("UPDATE speakers SET display_name = :n WHERE id = :s"), {"n": new, "s": speaker_id}
    )
    return event_id


def _undo(conn: Connection, speaker_id: uuid.UUID, event_id: uuid.UUID, old: str, new: str) -> None:
    conn.execute(
        text(
            "INSERT INTO speaker_name_events (id, speaker_id, kind, old_name, new_name,"
            " voids_event_id, placeholder, affected_run_ids, operator, idempotency_key)"
            " VALUES (:id, :s, 'undo', :o, :n, :v, true, '[]'::jsonb, 'anna', :k)"
        ),
        {
            "id": uuid.uuid4(),
            "s": speaker_id,
            "o": old,
            "n": new,
            "v": event_id,
            "k": f"undo:{uuid.uuid4().hex}",
        },
    )
    conn.execute(
        text("UPDATE speakers SET display_name = :n WHERE id = :s"), {"n": new, "s": speaker_id}
    )


def _state(conn: Connection, speaker_id: uuid.UUID) -> tuple[bool, uuid.UUID | None, str | None]:
    row = conn.execute(
        text(
            "SELECT is_placeholder, source_media_id, source_label FROM speakers WHERE id = :id"
        ),
        {"id": speaker_id},
    ).one()
    return (row.is_placeholder, row.source_media_id, row.source_label)


def test_upgrade_backfills_and_downgrade_drops(engine: Engine, alembic_cfg: Config) -> None:
    command.downgrade(alembic_cfg, "0078")
    with engine.begin() as conn:
        source = _run(conn)
        other = _run(conn)

        # Saved by auto-enrollment, never named.
        untouched = _speaker(conn, "Voice 1", _T0)
        _auto_enroll(conn, source, "SPEAKER_00", untouched, _T0)
        # Matched in another recording later: that ruling did not create it.
        _auto_enroll(conn, other, "SPEAKER_03", untouched, _T0 + timedelta(hours=1))

        # Named by a person.
        named = _speaker(conn, "Voice 2", _T0 + timedelta(minutes=1))
        _auto_enroll(conn, source, "SPEAKER_01", named, _T0 + timedelta(minutes=1))
        _rename(conn, named, "Voice 2", "Anna Audit6", placeholder=True)

        # The audit's restored Voice 1: named, then renamed back by hand.
        restored = _speaker(conn, "Voice 3", _T0 + timedelta(minutes=2))
        _auto_enroll(conn, source, "SPEAKER_02", restored, _T0 + timedelta(minutes=2))
        _rename(conn, restored, "Voice 3", "Bea", placeholder=True)
        _rename(conn, restored, "Bea", "Voice 3", placeholder=False)

        # Named, then the naming undone.
        undone = _speaker(conn, "Voice 4", _T0 + timedelta(minutes=3))
        _auto_enroll(conn, other, "SPEAKER_00", undone, _T0 + timedelta(minutes=3))
        first = _rename(conn, undone, "Voice 4", "Cleo", placeholder=True)
        _undo(conn, undone, first, "Cleo", "Voice 4")

        # Renamed by a person to a different Voice-shaped name.
        reshaped = _speaker(conn, "Voice 5", _T0 + timedelta(minutes=4))
        _auto_enroll(conn, other, "SPEAKER_01", reshaped, _T0 + timedelta(minutes=4))
        _rename(conn, reshaped, "Voice 5", "Voice 50", placeholder=True)

        # Its source recording was purged: the creating ruling is gone.
        orphan = _speaker(conn, "Voice 6", _T0 + timedelta(minutes=5))

        # Added by hand and renamed twice.
        by_hand = _speaker(conn, "Dana", _T0 + timedelta(minutes=6))
        _rename(conn, by_hand, "Dana", "Dana Audit6", placeholder=False)
        _rename(conn, by_hand, "Dana Audit6", "Dana Audit7", placeholder=False)

        # A hand-made "Voice 40" that auto-enrollment only linked to.
        hand_voice = _speaker(conn, "Voice 40", _T0 + timedelta(minutes=7))
        _auto_enroll(conn, other, "SPEAKER_02", hand_voice, _T0 + timedelta(minutes=8))

    command.upgrade(alembic_cfg, "0079")
    with engine.begin() as conn:
        assert _state(conn, untouched) == (True, source.media_id, "SPEAKER_00")
        assert _state(conn, named) == (False, source.media_id, "SPEAKER_01")
        assert _state(conn, restored) == (True, source.media_id, "SPEAKER_02")
        assert _state(conn, undone) == (True, other.media_id, "SPEAKER_00")
        assert _state(conn, reshaped) == (False, other.media_id, "SPEAKER_01")
        assert _state(conn, orphan) == (False, None, None)
        assert _state(conn, by_hand) == (False, None, None)
        assert _state(conn, hand_voice) == (False, None, None)

        # A new speaker defaults to no placeholder and no provenance.
        fresh = _speaker(conn, "Eve", _T0 + timedelta(minutes=9))
        assert _state(conn, fresh) == (False, None, None)

        # The source pointer lets go if its media row itself is ever deleted.
        loose = _run(conn)
        conn.execute(text("DELETE FROM pipeline_runs WHERE id = :r"), {"r": loose.run_id})
        conn.execute(
            text("UPDATE speakers SET source_media_id = :m WHERE id = :s"),
            {"m": loose.media_id, "s": fresh},
        )
        conn.execute(text("DELETE FROM media_items WHERE id = :m"), {"m": loose.media_id})
        assert _state(conn, fresh) == (False, None, None)

    command.downgrade(alembic_cfg, "0078")
    columns = {c["name"] for c in inspect(engine).get_columns("speakers")}
    assert not columns & {"is_placeholder", "source_media_id", "source_label"}



def _evidence(
    conn: Connection,
    run: _Run,
    label: str,
    decision: str,
    created_at: datetime,
    speaker_id: uuid.UUID,
) -> None:
    """The pass's per-label row; a later pass rewrites ``decision`` in place but
    never ``created_at``."""
    conn.execute(
        text(
            "INSERT INTO auto_enroll_evidence (id, pipeline_run_id, diarization_label, decision,"
            " reason, top_speaker_id, similarity, eligible_turns, eligible_seconds, created_at)"
            " VALUES (:id, :r, :l, :d, 'synthetic', :top, :sim, 4, 30, :c)"
        ),
        {
            "id": uuid.uuid4(),
            "r": run.run_id,
            "l": label,
            "d": decision,
            "top": speaker_id if decision == "linked" else None,
            "sim": 0.9 if decision == "linked" else None,
            "c": created_at,
        },
    )


def test_more_backfill_histories(engine: Engine, alembic_cfg: Config) -> None:
    command.downgrade(alembic_cfg, "0078")
    t = _T0 + timedelta(days=2)
    with engine.begin() as conn:
        source = _run(conn)
        restarted = _run(conn)

        # Merged into a person: the tombstone keeps its state, the target is a person.
        anna = _speaker(conn, "Anna", t)
        merged = _speaker(conn, "Voice 10", t + timedelta(minutes=1))
        _auto_enroll(conn, source, "SPEAKER_00", merged, t + timedelta(minutes=1))
        conn.execute(
            text("UPDATE speakers SET merged_into_id = :a, merged_at = :at WHERE id = :m"),
            {"a": anna, "m": merged, "at": t + timedelta(minutes=2)},
        )

        # Named, undone, named again.
        again = _speaker(conn, "Voice 11", t + timedelta(minutes=3))
        _auto_enroll(conn, source, "SPEAKER_01", again, t + timedelta(minutes=3))
        first = _rename(conn, again, "Voice 11", "Cleo", placeholder=True)
        _undo(conn, again, first, "Cleo", "Voice 11")
        _rename(conn, again, "Voice 11", "Dara", placeholder=True)

        # Named, renamed back, and the rename back undone.
        back = _speaker(conn, "Voice 12", t + timedelta(minutes=4))
        _auto_enroll(conn, source, "SPEAKER_02", back, t + timedelta(minutes=4))
        _rename(conn, back, "Voice 12", "Eve", placeholder=True)
        second = _rename(conn, back, "Eve", "Voice 12", placeholder=False)
        _undo(conn, back, second, "Voice 12", "Eve")

        # One pass created a voice on S1 and linked S0 to it: the evidence the
        # creating pass wrote says which label saved it.
        tied_at = t + timedelta(minutes=5)
        tied = _speaker(conn, "Voice 13", tied_at)
        _auto_enroll(conn, source, "SPEAKER_03", tied, tied_at)
        _auto_enroll(conn, source, "SPEAKER_04", tied, tied_at)
        _evidence(conn, source, "SPEAKER_03", "linked", tied_at, tied)
        _evidence(conn, source, "SPEAKER_04", "created", tied_at, tied)

        # The same, in a run restarted since: the later pass rewrote both rows
        # to "linked", so the label can't be told and stays unknown.
        lost_at = t + timedelta(minutes=6)
        lost = _speaker(conn, "Voice 14", lost_at)
        _auto_enroll(conn, restarted, "SPEAKER_00", lost, lost_at)
        _auto_enroll(conn, restarted, "SPEAKER_01", lost, lost_at)
        _evidence(conn, restarted, "SPEAKER_00", "linked", lost_at, lost)
        _evidence(conn, restarted, "SPEAKER_01", "linked", lost_at, lost)

        # Evidence first written by an earlier pass (created_at differs) is not
        # the creating pass's word.
        early_at = t + timedelta(minutes=7)
        early = _speaker(conn, "Voice 15", early_at)
        _auto_enroll(conn, restarted, "SPEAKER_02", early, early_at)
        _auto_enroll(conn, restarted, "SPEAKER_03", early, early_at)
        _evidence(conn, restarted, "SPEAKER_02", "created", t, early)
        _evidence(conn, restarted, "SPEAKER_03", "linked", early_at, early)

        # A restarted run ruled a label again and created a new voice for it:
        # that pass rewrote the label's evidence to "created" in place (the
        # row keeps the first pass's created_at), and the other label's row
        # to "linked". The rewrite speaks for the new voice, not this one.
        redone_at = t + timedelta(minutes=8)
        redone = _speaker(conn, "Voice 16", redone_at)
        _auto_enroll(conn, restarted, "SPEAKER_04", redone, redone_at)
        _auto_enroll(conn, restarted, "SPEAKER_05", redone, redone_at)
        _evidence(conn, restarted, "SPEAKER_04", "linked", redone_at, redone)
        _evidence(conn, restarted, "SPEAKER_05", "created", redone_at, redone)
        newer_at = t + timedelta(minutes=9)
        newer = _speaker(conn, "Voice 17", newer_at)
        _auto_enroll(conn, restarted, "SPEAKER_05", newer, newer_at)

    command.upgrade(alembic_cfg, "0079")
    with engine.begin() as conn:
        assert _state(conn, merged) == (True, source.media_id, "SPEAKER_00")
        assert _state(conn, anna) == (False, None, None)
        assert _state(conn, again) == (False, source.media_id, "SPEAKER_01")
        assert _state(conn, back) == (False, source.media_id, "SPEAKER_02")
        assert _state(conn, tied) == (True, source.media_id, "SPEAKER_04")
        assert _state(conn, lost) == (True, restarted.media_id, None)
        assert _state(conn, early) == (True, restarted.media_id, None)
        assert _state(conn, redone) == (True, restarted.media_id, None)
        assert _state(conn, newer) == (True, restarted.media_id, "SPEAKER_05")


def test_undoing_a_rename_back_after_the_upgrade_leaves_a_person(
    engine: Engine, alembic_cfg: Config
) -> None:
    """Voice 3 -> Bea -> Voice 3 before the upgrade backfills as a placeholder.
    Undoing the rename back afterwards restores Bea, a person: the undo writes
    the state the undone event recorded, not just "placeholder again"."""
    from voxint.adjudication.naming import undo_naming
    from voxint.db.models import Speaker

    command.downgrade(alembic_cfg, "0078")
    with engine.begin() as conn:
        source = _run(conn)
        voice = _speaker(conn, "Voice 3", _T0)
        _auto_enroll(conn, source, "SPEAKER_00", voice, _T0)
        soon = datetime.now(UTC) + timedelta(hours=1)
        _rename(
            conn, voice, "Voice 3", "Bea", placeholder=True, expires=soon,
            affected=(source.run_id,),
        )
        back = _rename(
            conn, voice, "Bea", "Voice 3", placeholder=False, expires=soon,
            affected=(source.run_id,),
        )
    command.upgrade(alembic_cfg, "0079")
    with engine.begin() as conn:
        assert _state(conn, voice)[0] is True
    with Session(engine) as session:
        undo_naming(
            session, back, operator="ben", user_id=None,
            idempotency_key=f"undo:{uuid.uuid4().hex}", run_id=None, allow_decision=False,
        )
        session.commit()
        restored = session.get_one(Speaker, voice)
        assert (restored.display_name, restored.is_placeholder) == ("Bea", False)


def test_the_upgrade_restores_the_connections_lock_timeout(
    engine: Engine, alembic_cfg: Config
) -> None:
    """The backfill's bounded lock wait ends with the migration."""
    import importlib.util

    from alembic.migration import MigrationContext
    from alembic.operations import Operations

    command.downgrade(alembic_cfg, "0078")
    path = REPO_ROOT / "alembic" / "versions" / "0079_placeholder_state.py"
    spec = importlib.util.spec_from_file_location("migration_0079", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    with engine.connect() as conn:
        conn.execute(text("SET lock_timeout = '7s'"))
        conn.commit()
        with conn.begin():
            with Operations.context(MigrationContext.configure(conn)):
                module.upgrade()
            assert conn.scalar(text("SHOW lock_timeout")) == "7s"
        assert conn.scalar(text("SHOW lock_timeout")) == "7s"
        conn.execute(text("RESET lock_timeout"))
        conn.commit()
    command.stamp(alembic_cfg, "0079")


def _operations_sql() -> list[str]:
    """The check and repair statements docs/operations.md gives for 0079."""
    doc = (REPO_ROOT / "docs" / "operations.md").read_text(encoding="utf-8")
    section = doc[doc.index("Before upgrading to 0079") :]
    return re.findall(r'-c \\\n  "([^"]+)"', section)[:2]


def test_the_documented_check_finds_and_repairs_a_voice_an_old_worker_saved(
    engine: Engine,
) -> None:
    check, repair = _operations_sql()
    assert check.startswith("SELECT") and repair.startswith("WITH")
    assert "UPDATE speakers" in repair
    with engine.begin() as conn:
        source = _run(conn)
        at = datetime.now(UTC)
        # What a pre-0079 worker writes after the upgrade: no flag, no source.
        missed = _speaker(conn, "Voice 90", at)
        _auto_enroll(conn, source, "SPEAKER_00", missed, at)
        # A person the operator named stays out of it.
        named = _speaker(conn, "Voice 91", at + timedelta(seconds=1))
        _auto_enroll(conn, source, "SPEAKER_01", named, at + timedelta(seconds=1))
        _rename(conn, named, "Voice 91", "Nia", placeholder=True)
        conn.execute(text("UPDATE speakers SET display_name = 'Voice 91' WHERE id = :s"),
                     {"s": named})
        # One old pass created a voice on S3 and linked S2 to it; its own
        # evidence says which label saved it.
        pair_at = at + timedelta(seconds=2)
        pair = _speaker(conn, "Voice 92", pair_at)
        _auto_enroll(conn, source, "SPEAKER_02", pair, pair_at)
        _auto_enroll(conn, source, "SPEAKER_03", pair, pair_at)
        _evidence(conn, source, "SPEAKER_02", "linked", pair_at, pair)
        _evidence(conn, source, "SPEAKER_03", "created", pair_at, pair)
        # The same without evidence that tells them apart: no label is guessed.
        blind_at = at + timedelta(seconds=3)
        blind = _speaker(conn, "Voice 93", blind_at)
        _auto_enroll(conn, source, "SPEAKER_04", blind, blind_at)
        _auto_enroll(conn, source, "SPEAKER_05", blind, blind_at)
        assert sorted(str(row.id) for row in conn.execute(text(check))) == sorted(
            str(x) for x in (missed, pair, blind)
        )
        conn.execute(text(repair))
        assert _state(conn, missed) == (True, source.media_id, "SPEAKER_00")
        assert _state(conn, pair) == (True, source.media_id, "SPEAKER_03")
        assert _state(conn, blind) == (True, source.media_id, None)
        assert _state(conn, named) == (False, None, None)
        assert list(conn.execute(text(check))) == []
