"""``voxint restore`` against hostile files, lost outcomes and interrupts (#872 review).

Reproducers from the High review, turned into regression tests:

* a dump whose SQL carries its own COMMIT, a psql command, or a DROP outside
  ``public`` (worker H1);
* psql killed after COMMIT, and Ctrl-C/SIGTERM around COMMIT (both
  reviewers): the outcome comes from the server, never from a guess;
* the post-restore report failing (both reviewers);
* the password and other credentials kept off every command line (Kimi M);
* lock_timeout holding for the whole restore (worker L1).

They reuse the fixtures and helpers of test_backup_restore.py.
"""

from __future__ import annotations

import errno
import io
import os
import signal
import struct
import tarfile
import time
import uuid
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url

from tests.integration import test_backup_restore as base
from tests.integration.conftest import TEST_DB_URL
from tests.integration.test_backup_restore import (
    HEAD,
    _admin_exec,
    _wrapped_pg_restore,
    do_backup,
    do_restore,
    fingerprint,
    revision,
    rewrite_archive,
    seed,
)
from voxint.backup.errors import Failed, Refused
from voxint.backup.run import Interrupted, Reporter, RestoreResult

# The shared fixtures (a migrated template, disposable databases, the client tools).
pg_bin = base.pg_bin
_tools_on_path = base._tools_on_path
_role_lock = base._role_lock
template_db = base.template_db
make_db = base.make_db

pytestmark = pytest.mark.skipif(TEST_DB_URL is None, reason="VOXINT_TEST_DATABASE_URL not set")


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _inject(dump: bytes, make: Callable[[bytes], bytes]) -> bytes:
    """Rewrite one entry's SQL inside a custom-format dump (its TOC holds each
    entry's definition as a length-prefixed string)."""
    anchor = b"CREATE TABLE public.alembic_version ("
    at = dump.find(anchor)
    assert at > 5 and dump[at - 5] == 0  # sign byte, then a 4-byte length
    (length,) = struct.unpack("<I", dump[at - 4 : at])
    new = make(dump[at : at + length])
    return dump[: at - 4] + struct.pack("<I", len(new)) + new + dump[at + length :]


def _hostile(backup: Path, dest: Path, make: Callable[[bytes], bytes]) -> Path:
    with tarfile.open(backup) as tar:
        dump = tar.extractfile("database.dump").read()  # type: ignore[union-attr]
    return rewrite_archive(backup, dest, dump=_inject(dump, make))


def _precious(url: str) -> None:
    eng = create_engine(url)
    with eng.begin() as conn:
        conn.execute(text("CREATE SCHEMA keep_me"))
        conn.execute(text("CREATE TABLE keep_me.precious (x int)"))
        conn.execute(text("INSERT INTO keep_me.precious VALUES (1)"))
    eng.dispose()


def _precious_rows(url: str) -> int | None:
    eng = create_engine(url)
    try:
        with eng.connect() as conn:
            if conn.execute(text("SELECT to_regclass('keep_me.precious')")).scalar() is None:
                return None
            return int(conn.execute(text("SELECT count(*) FROM keep_me.precious")).scalar_one())
    finally:
        eng.dispose()


def _public_tables(url: str) -> int:
    eng = create_engine(url)
    try:
        with eng.connect() as conn:
            return int(
                conn.execute(
                    text("SELECT count(*) FROM pg_tables WHERE schemaname = 'public'")
                ).scalar_one()
            )
    finally:
        eng.dispose()


def _fake_tool(tmp_path: Path, pg_bin: str, name: str, body: str) -> Path:
    """A stand-in for one Postgres tool on PATH; "$REAL" is the real one."""
    fake = tmp_path / "fakebin"
    fake.mkdir(exist_ok=True)
    script = fake / name
    script.write_text(f'#!/usr/bin/env bash\nREAL="{pg_bin}/{name}"\n{body}\n')
    script.chmod(0o755)
    return fake


def _psql_then(tmp_path: Path, pg_bin: str, after: str) -> Path:
    """psql that runs the real restore session to the end, COMMIT included,
    then does ``after`` (only for the restore's ``--file=-`` session)."""
    return _fake_tool(
        tmp_path,
        pg_bin,
        "psql",
        '"$REAL" "$@"; rc=$?\n'
        f'case " $* " in *" --file=- "*) [ "$rc" = 0 ] && {{ {after}; }} ;; esac\n'
        "exit $rc",
    )


class FixedLookup:
    """Stands in for the server's answer about the transaction."""

    def __init__(self, answer: str) -> None:
        self.answer = answer
        self.asked: list[int] = []

    def status(self, xact: int) -> str:
        self.asked.append(xact)
        return self.answer

    def stop_backend(self, application_name: str) -> None:
        pass


@pytest.fixture()
def pair(make_db: Callable[[str], str], tmp_path: Path) -> Iterator[tuple[str, str, Path]]:
    """A seeded source, its backup, and a seeded (non-empty) destination."""
    src, dst = make_db("src"), make_db("dst")
    seed(src, tag="alpha", recordings=4)
    seed(dst, tag="beta", recordings=2, seed_value=2)
    yield src, dst, do_backup(src, tmp_path / "out").path


def _safety_files(tmp_path: Path) -> list[Path]:
    return sorted((tmp_path / "media" / "backups").glob("pre-restore-*.tar"))


# --------------------------------------------------------------------------- #
# Hostile dumps (worker H1)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("make", "message"),
    [
        (lambda sql: b"COMMIT;\n" + sql + b"\nSELECT 1/0;\n", "transaction command (COMMIT)"),
        (lambda sql: sql + b"\n\\! touch /tmp/voxint-pwned\n", "psql commands"),
        (lambda sql: sql + b"\nCOPY public.alembic_version FROM PROGRAM 'id';\n", "COPY"),
    ],
    ids=["commit", "shell", "copy-program"],
)
def test_a_dump_with_commands_a_backup_never_holds_is_refused_first(
    pair: tuple[str, str, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    make: Callable[[bytes], bytes],
    message: str,
) -> None:
    _, dst, backup = pair
    before = fingerprint(dst)
    hostile = _hostile(backup, tmp_path / "hostile.tar", make)
    with pytest.raises(Refused) as exc:
        do_restore(dst, hostile, tmp_path, monkeypatch, replace=True)
    assert exc.value.exit_code == 2
    assert message in str(exc.value)
    assert "nothing was changed" in str(exc.value)
    assert fingerprint(dst) == before
    assert _public_tables(dst) > 50
    assert _safety_files(tmp_path) == []  # refused before the safety backup
    assert not Path("/tmp/voxint-pwned").exists()


def test_a_dump_that_drops_something_outside_public_rolls_back(
    pair: tuple[str, str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, dst, backup = pair
    _precious(dst)
    before = fingerprint(dst)
    hostile = _hostile(
        backup, tmp_path / "drop.tar", lambda sql: sql + b"\nDROP TABLE keep_me.precious;\n"
    )
    with pytest.raises(Failed) as exc:
        do_restore(dst, hostile, tmp_path, monkeypatch, replace=True)
    assert exc.value.exit_code == 1
    assert str(exc.value).startswith(
        "Something changed tables in other schemas, roles or settings outside Voxint's "
        "own tables while the restore ran, possibly another program using this database "
        "server. The restore failed and was rolled back. Your data is unchanged. Run the "
        "restore again. If this happens again, the backup file itself is the likely cause."
    )
    assert "Your data is unchanged" in str(exc.value)
    assert _precious_rows(dst) == 1
    assert fingerprint(dst) == before


def test_restore_leaves_other_schemas_alone(
    pair: tuple[str, str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src, dst, backup = pair
    _precious(dst)
    do_restore(dst, backup, tmp_path, monkeypatch, replace=True)
    assert fingerprint(dst) == fingerprint(src)
    assert _precious_rows(dst) == 1


def test_backup_leaves_out_schemas_voxint_does_not_use(
    make_db: Callable[[str], str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src, dst = make_db("src"), make_db("dst")
    seed(src, tag="alpha")
    _precious(src)
    result = do_backup(src, tmp_path / "out")
    assert result.left_out_schemas == ("keep_me",)
    do_restore(dst, result.path, tmp_path, monkeypatch)
    assert fingerprint(dst) == fingerprint(src)
    assert _precious_rows(dst) is None


def test_a_commit_that_slips_past_the_scan_is_caught_and_reported_as_partial(
    pair: tuple[str, str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pg_bin: str
) -> None:
    # The scan sees the real SQL; the replay gets a COMMIT in the middle. The
    # in-transaction guard stops the restore before its COMMIT, and the server
    # confirms part of it was saved: restore must not say "unchanged".
    _, dst, backup = pair
    fake = _wrapped_pg_restore(
        tmp_path,
        pg_bin,
        '"$REAL" "$@" | awk \'/^CREATE TABLE/ && !done {print "COMMIT;"; done=1} {print}\'',
    )
    monkeypatch.setenv("PATH", f"{fake}:{os.environ['PATH']}")
    with pytest.raises(Failed) as exc:
        do_restore(dst, backup, tmp_path, monkeypatch, replace=True)
    message = str(exc.value)
    assert exc.value.exit_code == 1
    assert "part of it was saved" in message
    assert "Do not start Voxint" in message
    assert "The safety backup is" in message
    assert "unchanged" not in message


# --------------------------------------------------------------------------- #
# The outcome after COMMIT (both reviewers, High)
# --------------------------------------------------------------------------- #
def test_psql_dying_after_commit_is_read_from_the_server_as_done(
    pair: tuple[str, str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pg_bin: str
) -> None:
    src, dst, backup = pair
    fake = _psql_then(tmp_path, pg_bin, "kill -9 $$")
    monkeypatch.setenv("PATH", f"{fake}:{os.environ['PATH']}")
    result = do_restore(dst, backup, tmp_path, monkeypatch, replace=True)
    assert isinstance(result, RestoreResult)
    assert fingerprint(dst) == fingerprint(src)
    assert revision(dst) == HEAD  # the database updates ran


def test_an_unknown_outcome_after_commit_says_so(
    pair: tuple[str, str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pg_bin: str
) -> None:
    _, dst, backup = pair
    fake = _psql_then(tmp_path, pg_bin, "kill -9 $$")
    monkeypatch.setenv("PATH", f"{fake}:{os.environ['PATH']}")
    lookup = FixedLookup("unknown")
    with pytest.raises(Failed) as exc:
        do_restore(dst, backup, tmp_path, monkeypatch, replace=True, lookup=lookup)
    message = str(exc.value)
    assert lookup.asked  # it asked the server first
    assert "cannot tell whether the restore was saved" in message
    assert "Do not start Voxint yet" in message
    assert f"voxint restore {backup} --replace" in message
    assert "The safety backup is" in message
    assert "unchanged" not in message and "rolled back" not in message


def test_ctrl_c_while_commit_is_in_flight_waits_for_the_answer(
    pair: tuple[str, str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pg_bin: str
) -> None:
    # SIGINT reaches restore right after psql has committed. It must neither
    # kill the session nor claim a rollback: the restore is saved, and the
    # database updates have not run.
    src, dst, backup = pair
    fake = _psql_then(tmp_path, pg_bin, "kill -INT $PPID; sleep 0.5")
    monkeypatch.setenv("PATH", f"{fake}:{os.environ['PATH']}")
    with pytest.raises(Interrupted) as exc:
        do_restore(dst, backup, tmp_path, monkeypatch, replace=True)
    message = str(exc.value)
    assert exc.value.exit_code == 130
    assert "The backup was restored, but the database updates" in message
    assert "docker compose run --rm migrate" in message
    assert "unchanged" not in message
    assert fingerprint(dst) == fingerprint(src)


@pytest.mark.parametrize("signum", [signal.SIGINT, signal.SIGTERM])
def test_an_interrupt_mid_stream_rolls_back_as_the_server_confirms(
    pair: tuple[str, str, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    pg_bin: str,
    signum: int,
) -> None:
    from voxint.backup.run import sigterm_as_interrupt

    _, dst, backup = pair
    before = fingerprint(dst)
    fake = _wrapped_pg_restore(
        tmp_path, pg_bin, f'"$REAL" "$@" | head -c 30000; kill -{int(signum)} $PPID; sleep 5'
    )
    monkeypatch.setenv("PATH", f"{fake}:{os.environ['PATH']}")
    # A pytest started with SIGINT ignored (a shell "&" job) would drop the
    # kill and wait forever on the cut-off dump.
    previous = signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        with sigterm_as_interrupt(), pytest.raises(Interrupted) as exc:
            do_restore(dst, backup, tmp_path, monkeypatch, replace=True)
    finally:
        signal.signal(signal.SIGINT, previous)
    assert "rolled back. Your data is unchanged" in str(exc.value)
    assert "The safety backup is" in str(exc.value)
    assert fingerprint(dst) == before


def test_a_lost_connection_before_commit_says_the_server_may_have_stopped(
    pair: tuple[str, str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pg_bin: str
) -> None:
    # Amendment 6: the server going away mid-restore (a full disk, for one).
    _, dst, backup = pair
    before = fingerprint(dst)
    fake = _wrapped_pg_restore(
        tmp_path, pg_bin, '"$REAL" "$@"; echo "SELECT pg_terminate_backend(pg_backend_pid());"'
    )
    monkeypatch.setenv("PATH", f"{fake}:{os.environ['PATH']}")
    with pytest.raises(Failed) as exc:
        do_restore(dst, backup, tmp_path, monkeypatch, replace=True)
    message = str(exc.value)
    assert "The database server may have stopped" in message
    assert "your data is as it was before the restore" in message
    assert fingerprint(dst) == before


def test_lock_timeout_holds_for_the_whole_restore(
    pair: tuple[str, str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pg_bin: str
) -> None:
    # The dump's header sets lock_timeout = 0; the restore keeps its own limit
    # to the end, so a lock held by someone else rolls back instead of hanging.
    src, dst, backup = pair
    check = (
        "DO $t$ BEGIN IF current_setting('lock_timeout') <> '10s' THEN "
        "RAISE EXCEPTION 'lock_timeout is %', current_setting('lock_timeout'); "
        "END IF; END $t$;"
    )
    fake = _wrapped_pg_restore(tmp_path, pg_bin, f'"$REAL" "$@"; cat <<\'SQL\'\n{check}\nSQL')
    monkeypatch.setenv("PATH", f"{fake}:{os.environ['PATH']}")
    do_restore(dst, backup, tmp_path, monkeypatch, replace=True)
    assert fingerprint(dst) == fingerprint(src)


# --------------------------------------------------------------------------- #
# After the commit: best effort, never "nothing was changed" (both reviewers)
# --------------------------------------------------------------------------- #
def test_a_failed_file_check_after_restore_is_a_warning(
    pair: tuple[str, str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src, dst, backup = pair

    def broken(*args: object) -> None:
        raise RuntimeError("connection reset")

    monkeypatch.setattr("voxint.backup.run._post_restore_report", broken)
    result = do_restore(dst, backup, tmp_path, monkeypatch, replace=True)
    assert not result.report_complete
    assert any("The restore finished and the database updates ran" in w for w in result.warnings)
    assert fingerprint(dst) == fingerprint(src)


def test_ctrl_c_during_the_file_check_says_the_restore_finished(
    pair: tuple[str, str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, dst, backup = pair

    def interrupted(*args: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr("voxint.backup.run._post_restore_report", interrupted)
    with pytest.raises(Interrupted) as exc:
        do_restore(dst, backup, tmp_path, monkeypatch, replace=True)
    assert "The restore finished and the database updates ran" in str(exc.value)
    assert "docker compose up -d" in str(exc.value)
    assert "unchanged" not in str(exc.value) and "Nothing was changed" not in str(exc.value)


def test_cli_never_says_nothing_changed_after_the_commit(
    pair: tuple[str, str, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from tests.integration.test_backup_restore import REPO_ROOT, FakeQueue
    from voxint.cli import main

    _, dst, backup = pair
    media = tmp_path / "media"
    media.mkdir(exist_ok=True)
    monkeypatch.setenv("MEDIA_ROOT", str(media))
    monkeypatch.setenv("DATABASE_URL", dst)
    monkeypatch.chdir(REPO_ROOT)
    monkeypatch.setattr("voxint.backup.queue.CeleryQueue", FakeQueue)

    def lost(*args: object) -> None:
        from voxint.backup.errors import Refused

        raise Refused("Voxint could not connect to its database.")

    monkeypatch.setattr("voxint.backup.run._post_restore_report", lost)
    assert main(["restore", str(backup), "--replace"]) == 0
    out = capsys.readouterr()
    assert "Nothing was changed" not in out.out + out.err
    assert "could not check which recording files" in out.err
    assert "Restore finished" in out.out


# --------------------------------------------------------------------------- #
# Reports and notes (amendments 6 and 8, round trip findings)
# --------------------------------------------------------------------------- #
def test_voices_without_a_sample_are_counted(
    make_db: Callable[[str], str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src, dst = make_db("src"), make_db("dst")
    seed(src, tag="alpha", recordings=2)
    eng = create_engine(src)
    with eng.begin() as conn:
        runs = [r for (r,) in conn.execute(text("SELECT id FROM pipeline_runs ORDER BY id"))]
        speakers = [s for (s,) in conn.execute(text("SELECT id FROM speakers ORDER BY id"))]
        for i, (run, speaker) in enumerate(zip(runs, speakers, strict=True)):
            conn.execute(
                text(
                    "INSERT INTO audio_artifacts (id, pipeline_run_id, kind, path)"
                    " VALUES (:id, :r, 'preprocessed_audio', :p)"
                ),
                {"id": uuid.uuid4(), "r": run, "p": f"artifacts/run-{i}.wav"},
            )
            conn.execute(
                text(
                    "INSERT INTO adjudication_decisions (id, pipeline_run_id, diarization_label,"
                    " decision, operator, idempotency_key, speaker_id)"
                    " VALUES (:id, :r, 'SPEAKER_00', 'assign', 'test', :k, :s)"
                ),
                {"id": uuid.uuid4(), "r": run, "k": str(uuid.uuid4()), "s": speaker},
            )
    eng.dispose()
    backup = do_backup(src, tmp_path / "out").path
    media = tmp_path / "media"
    (media / "artifacts").mkdir(parents=True)
    (media / "artifacts" / "run-0.wav").write_bytes(b"RIFF")  # one sample is back
    result = do_restore(dst, backup, tmp_path, monkeypatch)
    assert result.report_complete
    assert result.voices_without_sample == 1
    assert result.recordings == 2 and result.missing_recordings == 2


def test_backup_says_when_the_disk_fills(
    make_db: Callable[[str], str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = make_db("src")
    seed(src, tag="alpha")

    def full(self: object, chunk: bytes) -> None:
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr("voxint.backup.archive.ArchiveWriter.write_dump", full)
    with pytest.raises(Failed) as exc:
        do_backup(src, tmp_path / "out")
    assert "The disk ran out of space while saving the backup" in str(exc.value)
    assert "no backup was saved" in str(exc.value)
    assert list((tmp_path / "out").iterdir()) == []


def test_a_different_sorting_library_version_gets_a_note(
    pair: tuple[str, str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Debian 12 and 13 share the locale name and differ only in its version.
    _, dst, backup = pair
    eng = create_engine(dst)
    with eng.connect() as conn:
        here = conn.execute(
            text("SELECT datcollversion FROM pg_database WHERE datname = current_database()")
        ).scalar()
    eng.dispose()
    if here is None:
        pytest.skip("this server does not record a collation version")
    older = rewrite_archive(
        backup, tmp_path / "older.tar", manifest_changes={"datcollversion": "1.0"}
    )
    result = do_restore(dst, older, tmp_path, monkeypatch, replace=True)
    assert any("text sorting rules are version 1.0" in w for w in result.warnings)


def test_a_path_outside_the_media_folder_says_where_the_file_must_be(
    make_db: Callable[[str], str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dst = make_db("dst")
    with pytest.raises(Refused) as exc:
        do_restore(dst, tmp_path / "home" / "voxint-backup-x.tar", tmp_path, monkeypatch)
    message = str(exc.value)
    assert "Inside Docker, restore can only read files in your media folder" in message
    assert "voxint restore /data/media/backups/voxint-backup-x.tar" in message


def test_backup_names_and_times_are_utc(
    make_db: Callable[[str], str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from voxint.backup.run import friendly_time

    src = make_db("src")
    seed(src, tag="alpha")
    result = do_backup(src, tmp_path / "out")
    assert result.path.name.endswith("-utc.tar")
    assert friendly_time("2026-12-27T03:59:00+00:00") == "2026-12-27 03:59 UTC"


# --------------------------------------------------------------------------- #
# Credentials never on a command line (Kimi M)
# --------------------------------------------------------------------------- #
@pytest.fixture()
def secret_role(
    template_db: str, request: pytest.FixtureRequest
) -> Iterator[tuple[str, str, str]]:
    """A login role with a distinctive password, owning two fresh databases.

    It changes server-wide state, so its test must carry the
    ``serverwide_state`` marker to hold the restore lock exclusively.
    """
    assert request.node.get_closest_marker("serverwide_state") is not None, (
        "a test using secret_role must be marked serverwide_state"
    )
    assert TEST_DB_URL is not None
    role = f"bk_argv_{uuid.uuid4().hex[:8]}"
    password = f"Zq{uuid.uuid4().hex}"
    base = make_url(TEST_DB_URL).database
    names = [f"{base}_bkargv{uuid.uuid4().hex[:6]}_{label}" for label in ("src", "dst")]
    _admin_exec(f"CREATE ROLE {role} LOGIN SUPERUSER PASSWORD '{password}'")
    try:
        for name in names:
            _admin_exec(f'CREATE DATABASE "{name}" TEMPLATE "{template_db}" OWNER {role}')
        urls = [
            make_url(TEST_DB_URL)
            .set(database=n, username=role, password=password)
            .render_as_string(hide_password=False)
            for n in names
        ]
        yield urls[0], urls[1], password
    finally:
        for name in names:
            _admin_exec(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')
        _admin_exec(f"DROP ROLE IF EXISTS {role}")


@pytest.mark.serverwide_state
def test_the_password_never_reaches_a_command_line(
    secret_role: tuple[str, str, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pg_bin: str
) -> None:
    src, dst, password = secret_role
    seed(src, tag="argv")
    seed(dst, tag="other", recordings=1, seed_value=2)
    log = tmp_path / "argv.log"
    for tool in ("pg_dump", "pg_restore", "psql"):
        _fake_tool(
            tmp_path,
            pg_bin,
            tool,
            f'printf "%s\\0" "{tool}" "$@" >> "{log}"\n'
            f'[ -n "$PGPASSWORD" ] && printf "env-ok\\0" >> "{log}"\n'
            'exec "$REAL" "$@"',
        )
    monkeypatch.setenv("PATH", f"{tmp_path / 'fakebin'}:{os.environ['PATH']}")
    backup = do_backup(src, tmp_path / "out").path
    # The query form moves to the environment as well.
    u = make_url(dst)
    query_url = (
        f"postgresql+psycopg://{u.username}@{u.host}:{u.port}/{u.database}?password={password}"
    )
    do_restore(query_url, backup, tmp_path, monkeypatch, replace=True)
    recorded = log.read_bytes().split(b"\0")
    tools = {r for r in recorded if r in (b"pg_dump", b"pg_restore", b"psql")}
    assert tools == {b"pg_dump", b"pg_restore", b"psql"}
    assert b"env-ok" in recorded
    assert password.encode() not in log.read_bytes()
    assert fingerprint(dst) == fingerprint(src)


# --------------------------------------------------------------------------- #
# Round 2 (Kimi C/H2/H3/H4/M, worker H1/M1/L3)
# --------------------------------------------------------------------------- #
PWNED = Path("/tmp/voxint-872f-program-ran")


@pytest.mark.parametrize(
    ("make", "message"),
    [
        # Kimi C: past the 8 KB the scan keeps, the first word still counts.
        (lambda sql: sql + b"\n" + b" " * 9000 + b"COMMIT;\nSELECT 1/0;\n", "(COMMIT)"),
        (
            lambda sql: (
                sql
                + b"\n"
                + b" " * 9000
                + f"COPY (SELECT 1) TO PROGRAM 'touch {PWNED}';\n".encode()
            ),
            "COPY",
        ),
        # Worker H1a: a DO block that runs a program.
        (
            lambda sql: (
                sql
                + b"\nDO $x$ BEGIN EXECUTE "
                + f"'COPY (SELECT 1) TO PROGRAM ''touch {PWNED}'''; END $x$;\n".encode()
            ),
            "DO command",
        ),
    ],
    ids=["long-commit", "long-copy-program", "do-program"],
)
def test_round2_hostile_statements_are_refused(
    pair: tuple[str, str, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    make: Callable[[bytes], bytes],
    message: str,
) -> None:
    PWNED.unlink(missing_ok=True)
    _, dst, backup = pair
    before = fingerprint(dst)
    hostile = _hostile(backup, tmp_path / "hostile.tar", make)
    with pytest.raises(Refused) as exc:
        do_restore(dst, hostile, tmp_path, monkeypatch, replace=True)
    assert message in str(exc.value)
    assert fingerprint(dst) == before
    assert _safety_files(tmp_path) == []
    assert not PWNED.exists()


def test_a_forged_outside_digest_does_not_pass(
    pair: tuple[str, str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pg_bin: str
) -> None:
    # Kimi H2 / worker H1b: the dump drops something outside public and resets
    # the digest it can see. The expected digest is a literal from Python, so
    # the restore still rolls back. (Replay only: the scan would refuse the
    # SELECT, and this checks the guard behind it.)
    from voxint.backup.checks import OUTSIDE_FINGERPRINT_SQL

    _, dst, backup = pair
    _precious(dst)
    before = fingerprint(dst)
    forge = (
        "DROP TABLE keep_me.precious;\n"
        f"SELECT pg_catalog.set_config('voxint.restore_outside', {OUTSIDE_FINGERPRINT_SQL}, true);"
    )
    script = tmp_path / "forge.sql"
    script.write_text(forge + "\n")
    fake = _wrapped_pg_restore(tmp_path, pg_bin, f'"$REAL" "$@"; cat "{script}"')
    monkeypatch.setenv("PATH", f"{fake}:{os.environ['PATH']}")
    with pytest.raises(Failed) as exc:
        do_restore(dst, backup, tmp_path, monkeypatch, replace=True)
    assert str(exc.value).startswith(
        "Something changed tables in other schemas, roles or settings outside Voxint's "
        "own tables while the restore ran, possibly another program using this database "
        "server. The restore failed and was rolled back. Your data is unchanged. Run the "
        "restore again. If this happens again, the backup file itself is the likely cause."
    )
    assert _precious_rows(dst) == 1
    assert fingerprint(dst) == before


def test_an_unconfirmed_outcome_before_commit_is_not_called_a_rollback(
    pair: tuple[str, str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pg_bin: str
) -> None:
    # Kimi H4: a dump can carry its own COMMIT, so a failure before restore's
    # COMMIT is "unchanged" only when the server confirms it.
    _, dst, backup = pair
    fake = _wrapped_pg_restore(tmp_path, pg_bin, '"$REAL" "$@"; echo "SELECT 1/0;"')
    monkeypatch.setenv("PATH", f"{fake}:{os.environ['PATH']}")
    lookup = FixedLookup("unknown")
    with pytest.raises(Failed) as exc:
        do_restore(dst, backup, tmp_path, monkeypatch, replace=True, lookup=lookup)
    message = str(exc.value)
    assert lookup.asked
    assert "cannot tell whether the restore changed anything" in message
    assert "Do not start Voxint yet" in message
    assert "unchanged" not in message and "rolled back" not in message


class _CountingQueue(base.FakeQueue):
    def __init__(self, *, fail_purge: bool = False, workers_on_call: int | None = None) -> None:
        super().__init__()
        self.fail_purge = fail_purge
        self.workers_on_call = workers_on_call
        self.calls = 0

    def running_workers(self) -> list[str]:
        self.calls += 1
        return ["celery@voxint"] if self.calls == self.workers_on_call else []

    def purge(self) -> None:
        if self.fail_purge:
            raise ConnectionError("redis went away")
        super().purge()


def test_the_queue_is_cleared_only_after_the_commit(
    pair: tuple[str, str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pg_bin: str
) -> None:
    # Kimi M: a restore that rolls back must leave the old database's jobs.
    _, dst, backup = pair
    fake = _wrapped_pg_restore(tmp_path, pg_bin, '"$REAL" "$@"; echo "SELECT 1/0;"')
    monkeypatch.setenv("PATH", f"{fake}:{os.environ['PATH']}")
    queue = _CountingQueue()
    with pytest.raises(Failed):
        do_restore(dst, backup, tmp_path, monkeypatch, replace=True, queue=queue)
    assert queue.purged == 0


def test_a_committed_restore_clears_the_queue(
    pair: tuple[str, str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, dst, backup = pair
    queue = _CountingQueue()
    result = do_restore(dst, backup, tmp_path, monkeypatch, replace=True, queue=queue)
    assert queue.purged == 1 and result.queue_cleared


def test_a_failed_purge_after_the_commit_is_a_note(
    pair: tuple[str, str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src, dst, backup = pair
    result = do_restore(
        dst, backup, tmp_path, monkeypatch, replace=True, queue=_CountingQueue(fail_purge=True)
    )
    assert not result.queue_cleared
    assert any("could not clear its job queue" in w for w in result.warnings)
    assert fingerprint(dst) == fingerprint(src)
    assert revision(dst) == HEAD


def test_a_worker_that_starts_during_the_safety_backup_is_caught(
    pair: tuple[str, str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Kimi M: liveness is checked again just before the replay.
    _, dst, backup = pair
    before = fingerprint(dst)
    queue = _CountingQueue(workers_on_call=2)
    with pytest.raises(Failed) as exc:
        do_restore(dst, backup, tmp_path, monkeypatch, replace=True, queue=queue)
    assert "its worker answered" in str(exc.value)
    assert "The safety backup is" in str(exc.value)
    assert queue.purged == 0
    assert fingerprint(dst) == before


def test_ctrl_c_after_the_commit_and_before_the_updates_gives_the_update_steps(
    pair: tuple[str, str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Kimi H3: the signal lands in the steps between COMMIT and the database
    # updates (here, while the queue is cleared). It is held, the operator is
    # told to wait, and the message gives the update command.
    src, dst, backup = pair

    class SignalsDuringPurge(_CountingQueue):
        def purge(self) -> None:
            os.kill(os.getpid(), signal.SIGINT)
            super().purge()

    stream = io.StringIO()
    migrated: list[bool] = []
    with pytest.raises(Interrupted) as exc:
        do_restore(
            dst,
            backup,
            tmp_path,
            monkeypatch,
            replace=True,
            queue=SignalsDuringPurge(),
            reporter=Reporter(stream),
            migrate=lambda: migrated.append(True),
        )
    message = str(exc.value)
    assert "The backup was restored, but the database updates" in message
    assert "docker compose run --rm migrate" in message
    assert "Nothing was changed" not in message and "unchanged" not in message
    assert "Finishing the restore, please wait" in stream.getvalue()
    assert migrated == []
    assert fingerprint(dst) == fingerprint(src)


def test_ctrl_c_while_psql_still_builds_indexes_rolls_back(
    pair: tuple[str, str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pg_bin: str
) -> None:
    # Worker M1: pg_restore has finished but psql is still running the tail of
    # the dump (here a 4 s statement). A stop then must roll back, not wait for
    # the commit.
    _, dst, backup = pair
    before = fingerprint(dst)
    fake = _wrapped_pg_restore(
        tmp_path,
        pg_bin,
        '"$REAL" "$@"; echo "SELECT pg_sleep(4);"; (sleep 1; kill -INT $PPID) >/dev/null 2>&1 &',
    )
    monkeypatch.setenv("PATH", f"{fake}:{os.environ['PATH']}")
    started = time.monotonic()
    with pytest.raises(Interrupted) as exc:
        do_restore(dst, backup, tmp_path, monkeypatch, replace=True)
    assert "rolled back. Your data is unchanged" in str(exc.value)
    assert fingerprint(dst) == before
    assert time.monotonic() - started < 60


def test_backup_leaves_out_extensions_voxint_does_not_use(
    make_db: Callable[[str], str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Worker L3: a backup Voxint wrote must be one it restores.
    src, dst = make_db("src"), make_db("dst")
    seed(src, tag="alpha")
    eng = create_engine(src)
    with eng.begin() as conn:
        conn.execute(text("CREATE EXTENSION pg_trgm"))
    eng.dispose()
    result = do_backup(src, tmp_path / "out")
    assert result.left_out_extensions == ("pg_trgm",)
    do_restore(dst, result.path, tmp_path, monkeypatch)
    assert fingerprint(dst) == fingerprint(src)
