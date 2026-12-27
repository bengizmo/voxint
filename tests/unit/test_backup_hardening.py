"""Hardening of ``voxint restore`` after the #872 High review.

Pure pieces: the scan of the dump's SQL for commands a Voxint backup never
holds, the TOC schema gate, manifest number checks, credentials kept off the
command line, the client-version floor, redacted error details, signal
deferral around COMMIT and the outcome markers psql reports. The database
round trips are in tests/integration/test_backup_restore.py.
"""

from __future__ import annotations

import json
import os
import signal
from collections.abc import Iterator
from pathlib import Path

import pytest

from voxint.backup import archive as archive_mod
from voxint.backup.archive import open_archive
from voxint.backup.checks import (
    GUARD_MARKER,
    OUTSIDE_MARKER,
    check_toc,
    describe_sessions,
    postlude_sql,
    prelude_sql,
    rewrite_lock_timeout,
    scan_restore_sql,
)
from voxint.backup.errors import Failed, Refused
from voxint.backup.manifest import DumpPart, Manifest, parse_manifest
from voxint.backup.pgtools import require_tools, target_from_url
from voxint.backup.run import SignalDeferral, error_lines, read_markers

HEADER = (
    b"--\n-- PostgreSQL database dump\n--\n\n"
    b"\\restrict XEZ59uHDGTcZy198Ybksv6x3gFaBBFSYX4SjxF8ob4ce35FgC7U01TFcClsEO82\n\n"
    b"SET statement_timeout = 0;\nSET lock_timeout = 0;\n"
    b"SET client_encoding = 'UTF8';\nSET standard_conforming_strings = on;\n"
    b"SELECT pg_catalog.set_config('search_path', '', false);\n"
)
FOOTER = b"\n\\unrestrict XEZ59uHDGTcZy198Ybksv6x3gFaBBFSYX4SjxF8ob4ce35FgC7U01TFcClsEO82\n\n"

FUNCTION = b"""
CREATE FUNCTION public.adjudication_decisions_append_only() RETURNS trigger
    LANGUAGE plpgsql
    AS $$
        BEGIN
            IF TG_OP = 'DELETE' THEN
                RAISE EXCEPTION 'append-only; COMMIT; is not allowed';
            END IF;
            COMMIT;
            RETURN NEW;
        END;
        $$;
"""
COPY = (
    b"COPY public.transcript_segments (id, raw_text) FROM stdin;\n"
    b"1\tCOMMIT;\n2\t\\\\! echo hi\n3\tit''s 'quoted\n\\.\n"
)


def _scan(*parts: bytes, chunk: int = 0) -> None:
    data = b"".join(parts)
    if chunk:
        scan_restore_sql(data[i : i + chunk] for i in range(0, len(data), chunk))
    else:
        scan_restore_sql([data])


# --------------------------------------------------------------------------- #
# The SQL scan (worker H1: a dump with its own transaction control)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("chunk", [0, 1, 7, 4096])
def test_scan_accepts_what_pg_restore_writes(chunk: int) -> None:
    _scan(
        HEADER,
        FUNCTION,
        b"CREATE TABLE public.t (\n    note text DEFAULT 'a;b' NOT NULL, \"we;ird\" int\n);\n",
        b"/* a /* nested */ comment; COMMIT; */\n-- COMMIT;\n",
        b"COMMENT ON TABLE public.t IS E'it\\'s; COMMIT;';\n",
        b"CREATE FUNCTION public.f() RETURNS int LANGUAGE sql AS $body$ SELECT 1; $body$;\n",
        b"CREATE VIEW public.v AS SELECT x$y FROM public.t WHERE $1 = 2;\n",
        b"SELECT pg_catalog.setval('public.s_id_seq', 4, true);\n",
        COPY,
        FOOTER,
        chunk=chunk,
    )


@pytest.mark.parametrize(
    "statement",
    [
        b"COMMIT;\n",
        b"commit;\n",
        b"END;\n",
        b"ROLLBACK;\n",
        b"ABORT;\n",
        b"BEGIN;\n",
        b"START TRANSACTION;\n",
        b"SAVEPOINT a;\n",
        b"RELEASE SAVEPOINT a;\n",
        b"PREPARE TRANSACTION 'x';\n",
        b"  /* hidden */ COMMIT ;\n",
        b"CREATE TABLE public.x (a int); COMMIT;\n",
        b"CREATE TABLE public.x (a int);" + b" " * 9000 + b"\nCOMMIT;\n",
        b" " * 9000 + b"COMMIT;\n",
    ],
)
def test_scan_refuses_transaction_control(statement: bytes) -> None:
    with pytest.raises(Refused, match="transaction"):
        _scan(HEADER, statement, FOOTER)


def test_scan_refuses_a_commit_after_a_string_that_ends_early() -> None:
    # Plain strings take '' as the only escape (standard_conforming_strings is
    # on), so the backslash does not hide the quote and COMMIT is top level.
    with pytest.raises(Refused, match="transaction"):
        _scan(HEADER, b"COMMENT ON TABLE public.t IS 'a\\'; COMMIT; --';\n", FOOTER)


@pytest.mark.parametrize(
    "line",
    [
        b"\\! touch /tmp/pwned\n",
        b"SELECT 1 \\gexec\n",
        b"\\connect other\n",
        b"\\set ON_ERROR_STOP 0\n",
        b"\\unrestrict\n",
        b"\\.\n",  # an end-of-data line outside COPY is a psql command too
    ],
)
def test_scan_refuses_psql_commands(line: bytes) -> None:
    with pytest.raises(Refused, match="psql"):
        _scan(HEADER, line, FOOTER)


@pytest.mark.parametrize(
    "statement",
    [
        b"COPY public.t (a) FROM PROGRAM 'id';\n",
        b"COPY public.t (a) TO '/tmp/out';\n",
        b"COPY public.t (a) FROM '/etc/passwd';\n",
        b"COPY public.t (a) FROM stdin; SELECT 1;\n1\n\\.\n",
        # A statement longer than the text the scan keeps is still checked whole.
        b" " * 9000 + b"COPY (SELECT 1) TO PROGRAM 'touch /tmp/x';\n",
        b"COPY public.t (" + b" " * 9000 + b"a) FROM stdin;\n1\n\\.\n",
    ],
)
def test_scan_refuses_copy_that_is_not_from_the_dump(statement: bytes) -> None:
    with pytest.raises(Refused, match="COPY"):
        _scan(HEADER, statement, FOOTER)


@pytest.mark.parametrize(
    ("statement", "message"),
    [
        (b"DO $$ BEGIN EXECUTE 'COPY (SELECT 1) TO PROGRAM ''id'''; END $$;\n", "DO command"),
        (b"do $x$ BEGIN NULL; END $x$;\n", "DO command"),
        (b"CALL public.p();\n", "CALL command"),
        (b"SELECT pg_catalog.pg_read_file('/etc/passwd');\n", "SELECT command"),
        (b"SELECT 1;\n", "SELECT command"),
        (b"CREATE TABLE public.x (a int); /* \x00 */\n", "NUL"),
        (b"SELECT 1 AS a \x00'\n; COMMIT; --';\n", "NUL"),
    ],
)
def test_scan_refuses_what_pg_dump_never_writes(statement: bytes, message: str) -> None:
    with pytest.raises(Refused, match=message):
        _scan(HEADER, statement, FOOTER)


def test_scan_allows_escaped_bytes_inside_copy_data() -> None:
    _scan(HEADER, b"COPY public.t (a) FROM stdin;\nx\\000y\n\\.\n", FOOTER)


@pytest.mark.parametrize(
    "statement",
    [
        b"SET standard_conforming_strings = off;\n",
        b"SELECT pg_catalog.set_config('standard_conforming_strings', 'off', false);\n",
        b"SET client_encoding = 'SJIS';\n",
    ],
)
def test_scan_refuses_settings_that_change_how_psql_reads_the_rest(statement: bytes) -> None:
    with pytest.raises(Refused, match="setting"):
        _scan(HEADER, statement, FOOTER)


@pytest.mark.parametrize(
    "tail",
    [b"SELECT 'unterminated\n", b"SELECT 1\n", b"COPY public.t (a) FROM stdin;\n1\n", b"/* open\n"],
)
def test_scan_refuses_a_dump_that_does_not_end_cleanly(tail: bytes) -> None:
    # Whatever follows the dump (Voxint's own checks and COMMIT) must start a
    # fresh statement, never land inside the dump's last one.
    with pytest.raises(Refused, match="end"):
        _scan(HEADER, tail)


def test_lock_timeout_is_kept_for_the_whole_restore() -> None:
    first = HEADER + b"CREATE TABLE public.t (a int);\n"
    out = rewrite_lock_timeout(first)
    assert b"SET lock_timeout = 0;" not in out
    assert b"SET lock_timeout = '10s';" in out
    assert out.replace(b"SET lock_timeout = '10s';", b"SET lock_timeout = 0;") == first
    # Only the dump's own header line is touched, never data further on.
    later = b"x" * 9000 + b"\nSET lock_timeout = 0;\n"
    assert rewrite_lock_timeout(later) == later


# --------------------------------------------------------------------------- #
# Guards inside the transaction
# --------------------------------------------------------------------------- #
def test_prelude_and_postlude_carry_the_transaction_guards() -> None:
    m = Manifest(
        voxint_version="0.54.0",
        alembic_revision="0075",
        created_at="2026-12-26T20:00:00+00:00",
        server_version_num=170012,
        pg_dump_version="17.12",
        encoding="UTF8",
        datcollate="en_US.utf8",
        datctype="en_US.utf8",
        datcollversion="2.41",
        vector_version="0.8.1",
        dump=DumpPart(bytes=1, sha256="a" * 64),
        counts={"speakers": 2},
        embedding_spaces={},
    )
    pre = prelude_sql("n0nce")
    post = postlude_sql(m, "n0nce", "0123abcd")
    assert "set_config('voxint.restore_xact', pg_catalog.pg_current_xact_id()::text, true)" in pre
    assert "voxint-restore-started n0nce" in pre
    assert pre.index("voxint-restore-started") < pre.index("DROP TABLE")
    assert GUARD_MARKER in post and OUTSIDE_MARKER in post
    assert "voxint-restore-verified n0nce" in post
    assert post.index(GUARD_MARKER) < post.index("voxint-restore-verified")
    # The dump may lower client_min_messages; the marker must still reach psql.
    assert "SET LOCAL client_min_messages = warning" in post
    # Kimi H2: the expected outside digest is Python's literal, not a setting
    # the dump could overwrite.
    assert "IS DISTINCT FROM '0123abcd'" in post
    assert "voxint.restore_outside" not in pre + post


def test_markers_are_safe_inside_sql_strings() -> None:
    from voxint.backup import checks

    for name in dir(checks):
        if name.endswith("_MARKER"):
            assert "'" not in getattr(checks, name), name


def test_read_markers_needs_the_same_transaction_and_nonce() -> None:
    err = (
        "psql:<stdin>:3: WARNING:  voxint-restore-started abc 7781\n"
        "psql:<stdin>:9: WARNING:  voxint-restore-verified abc 7781\n"
    )
    assert read_markers(err, "abc") == (7781, True)
    assert read_markers(err, "zzz") == (None, False)
    forged = err.replace("verified abc 7781", "verified abc 9999")
    assert read_markers(forged, "abc") == (7781, False)
    assert read_markers("", "abc") == (None, False)


def test_error_details_never_quote_row_data() -> None:
    err = (
        "psql:<stdin>:4012: ERROR:  invalid input syntax for type integer\n"
        'CONTEXT:  COPY app_settings, line 1: "1\tsk-live-secret"\n'
        "DETAIL:  Key (id)=(sk-live-secret) already exists.\n"
        "LINE 1: SELECT 'sk-live-secret'\n"
        "        ^\n"
        "psql:<stdin>:3: WARNING:  voxint-restore-started abc 7781\n"
        "HINT:  Check the file.\n"
        "pg_restore: error: could not read from input file: end of file\n"
    )
    out = error_lines(err)
    assert "sk-live-secret" not in out
    assert "voxint-restore" not in out
    assert "invalid input syntax" in out and "HINT" in out and "end of file" in out


def test_signal_deferral_holds_ctrl_c_and_sigterm_until_it_ends() -> None:
    deferral = SignalDeferral()
    with deferral:
        os.kill(os.getpid(), signal.SIGINT)
        os.kill(os.getpid(), signal.SIGTERM)
        assert deferral.received == signal.SIGINT
    # Handlers are back to what they were: Ctrl-C raises again.
    with pytest.raises(KeyboardInterrupt):
        os.kill(os.getpid(), signal.SIGINT)


# --------------------------------------------------------------------------- #
# TOC: only Voxint's own schema
# --------------------------------------------------------------------------- #
GOOD_TOC = """;
409; 1255 61244420 FUNCTION public adjudication_decisions_append_only() test
218; 1259 61244238 TABLE public alembic_version test
230; 1259 61244300 TABLE public pipeline_runs test
4600; 0 61244238 TABLE DATA public alembic_version test
4704; 0 0 SEQUENCE OWNED BY public activity_events_id_seq test
3806; 2604 64029758 DEFAULT public activity_events id test
3669; 0 0 COMMENT public TABLE a test
"""


@pytest.mark.parametrize(
    "entry",
    [
        "7; 2615 64059816 SCHEMA - other test\n",
        "219; 1259 64059817 TABLE other t test\n",
        "3662; 0 64059817 TABLE DATA other t test\n",
        "8; 1255 5 FUNCTION pg_catalog evil() test\n",
        "9; 0 0 EVENT TRIGGER - grab test\n",
        "10; 0 0 PUBLICATION - pub test\n",
    ],
)
def test_toc_refuses_entries_outside_public(entry: str) -> None:
    check_toc(GOOD_TOC)
    with pytest.raises(Refused, match="outside Voxint's own tables"):
        check_toc(GOOD_TOC + entry)


# --------------------------------------------------------------------------- #
# Manifest numbers (Kimi M)
# --------------------------------------------------------------------------- #
def _body() -> dict[str, object]:
    fixture = Path(__file__).resolve().parents[1] / "contracts/fixtures/backup-manifest-v1.json"
    body: dict[str, object] = json.loads(fixture.read_text())
    return body


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("pg_dump_version", "x"),
        ("pg_dump_version", "17"),
        ("pg_dump_version", "17.12.1; DROP"),
        ("server_version_num", -1),
        ("server_version_num", 0),
        ("server_version_num", 10**12),
    ],
)
def test_manifest_numbers_are_checked(key: str, value: object) -> None:
    body = _body()
    body[key] = value
    with pytest.raises(Refused, match=key):
        parse_manifest(json.dumps(body).encode())


def test_manifest_gives_the_dump_tools_major() -> None:
    assert parse_manifest(json.dumps(_body()).encode()).pg_dump_major == 17


# --------------------------------------------------------------------------- #
# Credentials stay off the command line (Kimi M)
# --------------------------------------------------------------------------- #
def test_a_password_in_the_query_moves_to_the_environment() -> None:
    target = target_from_url("postgresql+psycopg://voxint@db/voxint?password=hunter2")
    assert "hunter2" not in target.conninfo
    assert target.env()["PGPASSWORD"] == "hunter2"


@pytest.mark.parametrize(
    "url",
    [
        "postgresql+psycopg://voxint@db/voxint?sslpassword=hunter2",
        "postgresql+psycopg://voxint:a@db/voxint?password=hunter2",
    ],
)
def test_credentials_that_cannot_move_are_refused(url: str) -> None:
    with pytest.raises(Refused) as exc:
        target_from_url(url)
    assert "hunter2" not in str(exc.value)


def test_extra_environment_reaches_the_tools() -> None:
    target = target_from_url("postgresql+psycopg://voxint:pw@db/voxint")
    env = target.env({"PGAPPNAME": "voxint-restore-x"})
    assert env["PGAPPNAME"] == "voxint-restore-x" and env["PGPASSWORD"] == "pw"


# --------------------------------------------------------------------------- #
# Client floor: pg_restore and psql that understand \restrict (worker L3)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("version", "ok"),
    [
        ("17.5", False),
        ("17.6", True),
        ("17.12", True),
        ("16.9", False),
        ("16.10", True),
        ("12.22", False),
        ("18.0", True),
    ],
)
def test_restore_tools_must_know_restrict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, version: str, ok: bool
) -> None:
    for name in ("pg_restore", "psql"):
        fake = tmp_path / name
        fake.write_text(f"#!/bin/sh\necho '{name} (PostgreSQL) {version}'\n")
        fake.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path))
    if ok:
        require_tools(("pg_restore", "psql"), 12)
    else:
        with pytest.raises(Refused, match=r"or newer"):
            require_tools(("pg_restore", "psql"), 12)


# --------------------------------------------------------------------------- #
# Who else is connected (round trip finding 2)
# --------------------------------------------------------------------------- #
def test_session_wording_names_what_is_connected() -> None:
    assert describe_sessions(["voxint", "voxint"]).startswith("Voxint is still running")
    psql = describe_sessions(["psql"])
    assert psql.startswith("Another program is connected to the database (psql)")
    assert "Voxint" not in psql.split(".")[0]
    mixed = describe_sessions(["voxint", "pgAdmin 4"])
    assert "(pgAdmin 4)" in mixed and "Voxint is also still running" in mixed
    unnamed = describe_sessions([""])
    assert "without giving a program name" in unnamed


# --------------------------------------------------------------------------- #
# A backup name another backup took first (Kimi L / worker L2)
# --------------------------------------------------------------------------- #
def test_a_name_taken_between_choosing_and_opening_is_retried(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = archive_mod.unique_path
    calls: list[Path] = []

    def racing(directory: Path, stem: str) -> Path:
        chosen = real(directory, stem)
        if not calls:  # another backup grabs this name before we open it
            chosen.with_name(chosen.name + ".partial").write_bytes(b"")
        calls.append(chosen)
        return chosen

    monkeypatch.setattr(archive_mod, "unique_path", racing)
    with open_archive(tmp_path, "voxint-backup-x") as writer:
        writer.write_dump(b"data")
    assert len(calls) == 2 and calls[0] != calls[1]
    assert writer.final_path == calls[1]


def test_open_archive_gives_up_after_many_taken_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def always_taken(directory: Path, stem: str) -> Path:
        path = directory / f"{stem}.tar"
        path.with_name(path.name + ".partial").touch()
        return path

    monkeypatch.setattr(archive_mod, "unique_path", always_taken)
    with pytest.raises(Failed, match="free file name"):
        open_archive(tmp_path, "voxint-backup-x")


@pytest.fixture(autouse=True)
def _default_signals() -> Iterator[None]:
    yield
    signal.signal(signal.SIGINT, signal.default_int_handler)
    signal.signal(signal.SIGTERM, signal.SIG_DFL)


def test_only_workers_running_voxint_tasks_count() -> None:
    from voxint.backup.queue import voxint_workers

    replies = {
        "celery@voxint": ["celery.ping", "voxint.run_pipeline"],
        "gpu-phase@host": ["voxint.gpu_phase_tick"],
        "celery@other-app": ["celery.ping", "emails.send"],
        "celery@empty": [],
    }
    assert voxint_workers(replies) == ["celery@voxint", "gpu-phase@host"]
    assert voxint_workers(None) == []


def test_drain_marker_is_a_warning_psql_prints() -> None:
    from voxint.backup.checks import DRAINED_MARKER, drain_sql

    sql = drain_sql("n0nce")
    assert f"RAISE WARNING '{DRAINED_MARKER} n0nce'" in sql


def test_a_held_signal_says_to_wait_at_once() -> None:
    from voxint.backup.run import HOLD_MESSAGE, SignalDeferral

    told: list[str] = []
    deferral = SignalDeferral(on_signal=lambda: told.append(HOLD_MESSAGE))
    with deferral:
        os.kill(os.getpid(), signal.SIGINT)
        os.kill(os.getpid(), signal.SIGTERM)
    assert deferral.received == signal.SIGINT
    assert told == [HOLD_MESSAGE]  # once, not per signal
    assert "please wait" in HOLD_MESSAGE
