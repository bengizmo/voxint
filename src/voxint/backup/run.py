"""``voxint backup`` and ``voxint restore``: the orchestration.

Backup stops nothing. ``pg_dump`` reads one consistent snapshot, the same one
the manifest's revision and counts are read from (``pg_export_snapshot``), so
the file describes exactly one instant even while the worker is busy.

Restore runs every check before it changes anything (file, revision, tools,
an empty database or ``--replace``, no other sessions, free space). Then it
takes a safety backup when it is about to replace data, clears the job queue,
and replays the dump inside ONE transaction: the prelude clears ``public``,
``pg_restore`` output is relayed into ``psql``, the postlude checks the
restored counts against the manifest, and only then is ``COMMIT`` sent. If
anything fails before that, the transaction never commits and the database is
as it was. Database updates (``alembic upgrade head``) run after the commit.

Once COMMIT may have been sent, Ctrl-C and SIGTERM wait until the outcome is
known, and the outcome comes from the database itself: psql reports the
transaction's id when it starts and again when the final checks pass, and
after any failure restore asks the server for that transaction's status
(``pg_xact_status``). Restore never says "unchanged" about a transaction the
server may have committed.
"""

import errno
import os
import re
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import IO, Protocol

from sqlalchemy import Connection, Engine, create_engine, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.pool import NullPool

from voxint import __version__
from voxint.backup import checks
from voxint.backup.archive import (
    CHUNK,
    ArchiveWriter,
    ensure_private_dir,
    extract_dump,
    open_archive,
    read_archive,
)
from voxint.backup.checks import ExistingData, human_bytes
from voxint.backup.commands import commands_for
from voxint.backup.errors import Failed, Refused
from voxint.backup.manifest import DumpPart, Manifest
from voxint.backup.pgtools import PgTarget, Tool, require_tools, target_from_url

#: pg_dump gives up instead of queueing behind a schema change (a migration).
DUMP_LOCK_WAIT = "30s"
#: Seconds between progress lines on a terminal.
PROGRESS_SECONDS = 2.0
#: How long restore waits for the server to settle a transaction's outcome
#: (a statement still finishing, a server coming back) before it says it
#: cannot tell.
RESOLVE_SECONDS = 30.0


class JobQueue(Protocol):
    """The Celery broker, as restore needs it: reachable, then emptied."""

    def check(self) -> None:
        """Raise if the broker cannot be reached."""

    def running_workers(self) -> list[str]:
        """The names of Voxint workers that answer a ping (a running Voxint)."""

    def purge(self) -> None:
        """Drop the queued messages (they name runs in the database being replaced)."""


class Interrupted(Failed):
    """Ctrl-C or SIGTERM. The message says what state the data is in."""

    exit_code = 130


# --------------------------------------------------------------------------- #
# Progress
# --------------------------------------------------------------------------- #
class Reporter:
    """Stage lines to stderr; byte progress only on a terminal."""

    def __init__(self, stream: IO[str] | None = None) -> None:
        self.stream = stream if stream is not None else sys.stderr
        self._tty = self.stream.isatty()
        self._last = 0.0

    def stage(self, message: str) -> None:
        print(message, file=self.stream, flush=True)

    def progress(self, done: int, verb: str = "written") -> None:
        if not self._tty:
            return
        now = time.monotonic()
        if now - self._last >= PROGRESS_SECONDS:
            self._last = now
            print(f"  {human_bytes(done)} {verb}", file=self.stream, flush=True)


# --------------------------------------------------------------------------- #
# Shared helpers
# --------------------------------------------------------------------------- #
def _engine(database_url: str) -> Engine:
    try:
        return create_engine(database_url, poolclass=NullPool, connect_args={"connect_timeout": 10})
    except Exception:
        # Never interpolate: a SQLAlchemy URL error can carry the password.
        raise Refused("DATABASE_URL is not a valid database address.") from None


@contextmanager
def _connect(engine: Engine) -> Iterator[Connection]:
    try:
        conn = engine.connect()
    except SQLAlchemyError:
        raise Refused(
            "Voxint could not connect to its database. Check that the database is "
            "running, then try again."
        ) from None
    try:
        yield conn
    finally:
        conn.close()


def _stamp(now: datetime | None = None) -> str:
    """The time in file names: UTC, and labelled so."""
    return (now or datetime.now(UTC)).astimezone(UTC).strftime("%Y-%m-%d-%H%M%S-utc")


def _read_all(fh: IO[bytes]) -> str:
    fh.seek(0)
    return fh.read().decode("utf-8", errors="replace")


#: Error lines worth showing. CONTEXT, DETAIL and LINE quote the statement or
#: the row being loaded, which can hold a saved API key, so they never show.
_SHOWN = re.compile(r"(^|\s)(ERROR|FATAL|PANIC|HINT):|^pg_(restore|dump): error:")


def error_lines(stderr: str, limit: int = 600) -> str:
    """The last few error lines from a tool, without quoted data."""
    lines = [
        line.strip()
        for line in stderr.splitlines()
        if _SHOWN.search(line.strip())
        and checks.STARTED_MARKER not in line
        and checks.VERIFIED_MARKER not in line
    ]
    return "\n".join(lines[-3:])[-limit:]


def _details(tool: str, err: IO[bytes]) -> str:
    tail = error_lines(_read_all(err))
    return f"\nDetails from {tool}:\n{tail}" if tail else ""


def _kill(proc: "subprocess.Popen[bytes]") -> None:
    if proc.poll() is None:
        proc.kill()
    proc.wait()


class SignalDeferral:
    """Hold Ctrl-C and SIGTERM while COMMIT may be in flight.

    Inside the block both signals are recorded in :attr:`received` instead of
    interrupting; the previous handlers come back when it ends. Off the main
    thread signals cannot be handled here, so it does nothing there.
    """

    def __init__(self, on_signal: Callable[[], None] | None = None) -> None:
        self.received: int | None = None
        self._saved: dict[int, object] = {}
        self._on_signal = on_signal

    def _record(self, signum: int, frame: object) -> None:
        if self.received is None:
            self.received = signum
            if self._on_signal is not None:
                self._on_signal()

    def __enter__(self) -> "SignalDeferral":
        if not self._saved and threading.current_thread() is threading.main_thread():
            for signum in (signal.SIGINT, signal.SIGTERM):
                self._saved[signum] = signal.signal(signum, self._record)
        return self

    def __exit__(self, *exc: object) -> None:
        for signum, handler in self._saved.items():
            # None means a handler set outside Python; the default is closest.
            signal.signal(signum, signal.SIG_DFL if handler is None else handler)  # type: ignore[arg-type]
        self._saved.clear()


@contextmanager
def sigterm_as_interrupt() -> Iterator[None]:
    """Treat SIGTERM like Ctrl-C so cleanup runs (a stop from Docker, launchd)."""

    def _raise(signum: int, frame: object) -> None:
        raise KeyboardInterrupt

    previous = signal.signal(signal.SIGTERM, _raise)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, previous)


# --------------------------------------------------------------------------- #
# Backup
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class SourceInfo:
    server_version_num: int
    encoding: str
    datcollate: str
    datctype: str
    datcollversion: str | None
    vector_version: str | None
    revision: str
    size: int
    counts: dict[str, int]
    embedding_spaces: dict[str, int]
    other_schemas: tuple[str, ...] = ()
    other_extensions: tuple[str, ...] = ()

    @property
    def server_major(self) -> int:
        return self.server_version_num // 10000


#: Schemas other than Voxint's ``public`` and the system's own. Voxint never
#: makes any; a backup leaves them out, and restore never touches them.
OTHER_SCHEMAS_SQL = (
    "SELECT nspname FROM pg_catalog.pg_namespace"
    " WHERE nspname NOT IN ('public', 'pg_catalog', 'information_schema')"
    " AND nspname !~ '^pg_(toast|temp_)' ORDER BY nspname"
)


#: Extensions other than pgvector (left out of every backup and set up first)
#: and plpgsql (built in, never dumped). Voxint uses none; a backup leaves
#: them out, as restore refuses a backup that holds one.
OTHER_EXTENSIONS_SQL = (
    "SELECT extname FROM pg_catalog.pg_extension"
    " WHERE extname NOT IN ('vector', 'plpgsql') ORDER BY extname"
)


def _read_source(conn: Connection) -> SourceInfo:
    if not checks.table_exists(conn, "alembic_version"):
        raise Refused("This database has no Voxint tables yet, so there is nothing to back up.")
    revisions = [r[0] for r in conn.execute(text("SELECT version_num FROM public.alembic_version"))]
    if len(revisions) != 1:
        raise Refused("This database's version record is damaged, so no backup was made.")
    if conn.execute(
        text("SELECT EXISTS (SELECT 1 FROM pg_catalog.pg_largeobject_metadata)")
    ).scalar():
        raise Refused(
            "This database holds Postgres large objects, which Voxint does not use. "
            "A Voxint backup cannot include them safely, so no backup was made."
        )
    row = conn.execute(
        text(
            "SELECT pg_catalog.pg_encoding_to_char(encoding), datcollate, datctype, "
            "datcollversion FROM pg_catalog.pg_database WHERE datname = current_database()"
        )
    ).one()
    spaces: dict[str, int] = {}
    if checks.table_exists(conn, "speaker_embeddings"):
        spaces = {
            str(space): int(n)
            for space, n in conn.execute(
                text(
                    "SELECT embedding_space, count(*) FROM public.speaker_embeddings "
                    "GROUP BY embedding_space ORDER BY embedding_space"
                )
            )
        }
    return SourceInfo(
        server_version_num=int(conn.execute(text("SHOW server_version_num")).scalar_one()),
        encoding=row[0],
        datcollate=row[1],
        datctype=row[2],
        datcollversion=row[3],
        vector_version=conn.execute(
            text("SELECT extversion FROM pg_catalog.pg_extension WHERE extname = 'vector'")
        ).scalar(),
        revision=revisions[0],
        size=int(conn.execute(text("SELECT pg_database_size(current_database())")).scalar_one()),
        counts=checks.table_counts(conn),
        embedding_spaces=spaces,
        other_schemas=tuple(str(n) for (n,) in conn.execute(text(OTHER_SCHEMAS_SQL))),
        other_extensions=tuple(str(n) for (n,) in conn.execute(text(OTHER_EXTENSIONS_SQL))),
    )


@dataclass(frozen=True)
class BackupResult:
    path: Path
    size: int
    manifest: Manifest
    left_out_schemas: tuple[str, ...] = ()
    left_out_extensions: tuple[str, ...] = ()


def _schema_pattern(name: str) -> str:
    """A pg_dump pattern that matches exactly ``name`` (quotes stop wildcards)."""
    return '"' + name.replace('"', '""') + '"'


def _stream_dump(
    tool: Tool,
    target: PgTarget,
    snapshot: str,
    writer: ArchiveWriter,
    reporter: Reporter,
    left_out: tuple[str, ...] = (),
    left_out_extensions: tuple[str, ...] = (),
) -> None:
    args = [
        tool.path,
        "--format=custom",
        "--exclude-extension=vector",
        "--no-owner",
        "--no-privileges",
        f"--lock-wait-timeout={DUMP_LOCK_WAIT}",
        f"--snapshot={snapshot}",
        *(f"--exclude-schema={_schema_pattern(n)}" for n in left_out),
        *(f"--exclude-extension={_schema_pattern(n)}" for n in left_out_extensions),
        "--dbname",
        target.conninfo,
    ]
    with tempfile.TemporaryFile() as err:
        proc = subprocess.Popen(
            args,
            stdout=subprocess.PIPE,
            stderr=err,
            env=target.env(),
            start_new_session=True,  # Ctrl-C reaches us, and we stop it in order
        )
        assert proc.stdout is not None
        try:
            while chunk := proc.stdout.read(CHUNK):
                writer.write_dump(chunk)
                reporter.progress(writer.dump_bytes)
            rc = proc.wait()
        except BaseException:
            _kill(proc)
            raise
        finally:
            proc.stdout.close()
        if rc != 0:
            raise Failed(
                "The database could not be saved, so no backup was written."
                + _details("pg_dump", err)
            )


def verify_archive(path: Path) -> Manifest:
    """Read the finished file back and check its checksum."""
    import hashlib

    with path.open("rb") as fh:
        opened = read_archive(fh)
        fh.seek(opened.dump_offset)
        sha = hashlib.sha256()
        remaining = opened.dump_size
        while remaining > 0:
            chunk = fh.read(min(CHUNK, remaining))
            if not chunk:
                raise Failed(f"The backup file {path} is cut short. Make the backup again.")
            sha.update(chunk)
            remaining -= len(chunk)
    if sha.hexdigest() != opened.manifest.dump.sha256:
        raise Failed(f"The backup file {path} did not read back correctly. Make the backup again.")
    return opened.manifest


def create_backup(
    *,
    database_url: str,
    output_dir: Path,
    reporter: Reporter,
    purpose: str = "backup",
    stem: str = "voxint-backup",
) -> BackupResult:
    target = target_from_url(database_url)
    engine = _engine(database_url)
    try:
        with _connect(engine) as raw:
            conn = raw.execution_options(
                isolation_level="REPEATABLE READ", postgresql_readonly=True
            )
            with conn.begin():
                snapshot = str(conn.execute(text("SELECT pg_export_snapshot()")).scalar_one())
                info = _read_source(conn)
                tool = require_tools(("pg_dump",), info.server_major)["pg_dump"]
                try:
                    ensure_private_dir(output_dir)
                except OSError as exc:
                    raise Refused(
                        f"Could not create the folder {output_dir}: {exc.strerror}."
                    ) from None
                checks.check_free_space(
                    needed=checks.backup_space_needed(info.size),
                    free=shutil.disk_usage(output_dir).free,
                    where=f"the backups folder ({output_dir})",
                )
                reporter.stage(f"Saving the database (about {human_bytes(info.size)})...")
                created_at = datetime.now(UTC).isoformat(timespec="seconds")

                def build(part: DumpPart) -> Manifest:
                    return Manifest(
                        voxint_version=__version__,
                        alembic_revision=info.revision,
                        created_at=created_at,
                        server_version_num=info.server_version_num,
                        pg_dump_version=tool.version,
                        encoding=info.encoding,
                        datcollate=info.datcollate,
                        datctype=info.datctype,
                        datcollversion=info.datcollversion,
                        vector_version=info.vector_version,
                        dump=part,
                        counts=info.counts,
                        embedding_spaces=info.embedding_spaces,
                        purpose=purpose,
                    )

                try:
                    with open_archive(output_dir, f"{stem}-{_stamp()}") as writer:
                        _stream_dump(
                            tool,
                            target,
                            snapshot,
                            writer,
                            reporter,
                            info.other_schemas,
                            info.other_extensions,
                        )
                        final = writer.finish(build)
                except OSError as exc:
                    if exc.errno == errno.ENOSPC:
                        raise Failed(
                            "The disk ran out of space while saving the backup. The "
                            "unfinished file was deleted, so no backup was saved."
                        ) from None
                    raise Failed(
                        f"Could not write the backup file ({exc.strerror}). The unfinished "
                        "file was deleted, so no backup was saved."
                    ) from None
    finally:
        engine.dispose()
    reporter.stage("Checking the file...")
    manifest = verify_archive(final)
    return BackupResult(
        path=final,
        size=final.stat().st_size,
        manifest=manifest,
        left_out_schemas=info.other_schemas,
        left_out_extensions=info.other_extensions,
    )


# --------------------------------------------------------------------------- #
# Restore
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class TargetInfo:
    server_version_num: int
    size: int
    existing: ExistingData
    others: list[str]
    has_vector: bool
    datcollate: str
    datcollversion: str | None = None

    @property
    def server_major(self) -> int:
        return self.server_version_num // 10000


def _tutorial_markers() -> tuple[str, str]:
    from voxint.tutorial import resources
    from voxint.tutorial.seed import TUTORIAL_SOURCE_PATH

    return TUTORIAL_SOURCE_PATH, str(resources.load_layout()["embedding_space"])


def _read_target(conn: Connection) -> TargetInfo:
    source_path, space = _tutorial_markers()
    collate, collversion = conn.execute(
        text(
            "SELECT datcollate, datcollversion FROM pg_catalog.pg_database"
            " WHERE datname = current_database()"
        )
    ).one()
    return TargetInfo(
        server_version_num=int(conn.execute(text("SHOW server_version_num")).scalar_one()),
        size=int(conn.execute(text("SELECT pg_database_size(current_database())")).scalar_one()),
        existing=checks.existing_operator_data(
            conn, tutorial_source_path=source_path, tutorial_space=space
        ),
        others=checks.other_sessions(conn),
        has_vector=bool(
            conn.execute(
                text(
                    "SELECT EXISTS (SELECT 1 FROM pg_catalog.pg_extension WHERE extname = 'vector')"
                )
            ).scalar()
        ),
        datcollate=str(collate),
        datcollversion=None if collversion is None else str(collversion),
    )


def _stop_instructions(install_kind: str) -> str:
    steps = commands_for(install_kind).stop
    return "\n".join(f"  {s}" for s in steps)


def _sessions_message(names: list[str], install_kind: str) -> str:
    message = checks.describe_sessions(names)
    if any(n in (checks.VOXINT_APPLICATION_NAME, "") for n in names):
        return message + ", then run the restore again:\n" + _stop_instructions(install_kind)
    return message + ", then run the restore again."


def collation_warnings(
    manifest: Manifest, datcollate: str, datcollversion: str | None
) -> list[str]:
    """A note when text may sort differently here: another locale, or the same
    locale from another version of the system's sorting library."""
    if manifest.datcollate != datcollate:
        return [
            f"The backup's text sorting setting ({manifest.datcollate}) differs from "
            f"this database's ({datcollate}). Lists may sort a little differently; "
            "nothing is lost."
        ]
    if (
        manifest.datcollversion is not None
        and datcollversion is not None
        and manifest.datcollversion != datcollversion
    ):
        return [
            f"The backup comes from a system whose text sorting rules are version "
            f"{manifest.datcollversion}; this one uses version {datcollversion}. "
            "Restore rebuilt every index for this system, so nothing is broken, but "
            "lists may sort a little differently."
        ]
    return []


@dataclass
class RestoreResult:
    manifest: Manifest
    safety_backup: Path | None
    replaced: ExistingData
    recordings: int = 0
    missing_recordings: int = 0
    voices_without_sample: int = 0
    #: False when the file check after the restore could not finish.
    report_complete: bool = True
    #: True once the old job queue was cleared (after the commit).
    queue_cleared: bool = False
    warnings: list[str] = field(default_factory=list)


def _toc(tool: Tool, dump: Path) -> str:
    proc = subprocess.run(
        [tool.path, "--list", str(dump)], capture_output=True, check=False, timeout=600
    )
    if proc.returncode != 0:
        raise Refused("The database part of this backup cannot be read, so nothing was changed.")
    return proc.stdout.decode("utf-8", errors="replace")


def _restore_args(tool: Tool, dump: Path) -> list[str]:
    return [tool.path, "--file=-", "--no-owner", "--no-privileges", str(dump)]


def _scan_sql(tool: Tool, target: PgTarget, dump: Path) -> None:
    """Read the SQL the restore will run, and refuse what a backup never holds."""
    with tempfile.TemporaryFile() as err:
        proc = subprocess.Popen(
            _restore_args(tool, dump),
            stdout=subprocess.PIPE,
            stderr=err,
            env=target.env(),
            start_new_session=True,
        )
        assert proc.stdout is not None
        try:
            checks.scan_restore_sql(iter(lambda: proc.stdout.read(CHUNK), b""))  # type: ignore[union-attr]
            rc = proc.wait()
        except BaseException:
            _kill(proc)
            raise
        finally:
            proc.stdout.close()
    if rc != 0:
        raise Refused("The database part of this backup cannot be read, so nothing was changed.")


def _write(stdin: IO[bytes], data: bytes) -> bool:
    """Write to psql; False if it has already stopped (it reported an error)."""
    try:
        stdin.write(data)
        stdin.flush()
    except BrokenPipeError:
        return False
    return True


def read_markers(stderr: str, nonce: str) -> tuple[int | None, bool]:
    """``(transaction id, checks passed)`` from psql's output for this restore.

    The id comes from the prelude's first statement. "Checks passed" is true
    only when the postlude reported the same id: its checks then ran to the end
    inside the prelude's transaction, and only COMMIT followed.
    """
    started = re.search(rf"{checks.STARTED_MARKER} {re.escape(nonce)} (\d+)", stderr)
    if started is None:
        return None, False
    xact = int(started.group(1))
    verified = re.search(rf"{checks.VERIFIED_MARKER} {re.escape(nonce)} (\d+)", stderr)
    return xact, verified is not None and int(verified.group(1)) == xact


class XactLookup(Protocol):
    """Asks the server what became of the restore's transaction."""

    def status(self, xact: int) -> str:
        """``"committed"``, ``"aborted"`` or ``"unknown"`` (waits a while first)."""

    def stop_backend(self, application_name: str) -> None:
        """End the server session psql left behind (before COMMIT only)."""


class DatabaseXactLookup:
    def __init__(self, database_url: str, wait_seconds: float = RESOLVE_SECONDS) -> None:
        self.database_url = database_url
        self.wait_seconds = wait_seconds

    def _query(self, sql: str, params: dict[str, object]) -> object:
        engine = create_engine(
            self.database_url, poolclass=NullPool, connect_args={"connect_timeout": 5}
        )
        try:
            with engine.connect() as conn:
                return conn.execute(text(sql), params).scalar()
        finally:
            engine.dispose()

    def status(self, xact: int) -> str:
        deadline = time.monotonic() + self.wait_seconds
        while True:
            try:
                found = self._query(
                    "SELECT pg_catalog.pg_xact_status(CAST(:x AS text)::xid8)", {"x": str(xact)}
                )
            except Exception:
                found = None  # the server is not back yet
            if found in ("committed", "aborted"):
                return str(found)
            if time.monotonic() >= deadline:
                return "unknown"
            time.sleep(1.0)

    def stop_backend(self, application_name: str) -> None:
        with suppress(Exception):
            self._query(
                "SELECT count(pg_catalog.pg_terminate_backend(pid))"
                " FROM pg_catalog.pg_stat_activity"
                " WHERE datname = current_database() AND application_name = :a",
                {"a": application_name},
            )


_ROLLED_BACK = "The restore failed and was rolled back. Your data is unchanged."
#: Printed at once when Ctrl-C or SIGTERM arrives while restore holds it.
HOLD_MESSAGE = "Finishing the restore, please wait. Stopping now could leave it half done."


@dataclass(frozen=True)
class ReplayOutcome:
    """A replay that committed. ``interrupted`` is set when Ctrl-C or SIGTERM
    arrived while the outcome was being settled."""

    interrupted: bool


def _not_finished(restore_command: str, commit_sent: bool) -> str:
    if commit_sent:
        head = (
            "Voxint cannot tell whether the restore was saved: the database did not "
            "answer in time. "
        )
    else:
        head = (
            "Voxint cannot tell whether the restore changed anything: the database "
            "did not answer in time. Restore never sent its final save, so normally "
            "nothing changed, but it cannot confirm that. "
        )
    return head + (
        "Do not start Voxint yet. Once the database is running again, run the same "
        "restore command again with --replace:\n"
        f"  {restore_command}\n"
        "That replaces the data from the same file, whichever way this one ended."
    )


def _wait_for(psql: "subprocess.Popen[bytes]", err: IO[bytes], marker: str) -> bool:
    """Wait until psql prints ``marker`` (True) or exits first (False).

    Reads the stderr file with ``pread`` so the offset psql writes at is not
    moved under it.
    """
    needle = marker.encode()
    fd = err.fileno()
    while True:
        exited = psql.poll() is not None
        data = os.pread(fd, os.fstat(fd).st_size, 0)
        if needle in data:
            return True
        if exited:
            return False
        time.sleep(0.05)


_PARTIAL = (
    "The restore stopped part way, and part of it was saved: the backup file "
    "ended the database transaction itself, which a Voxint backup never does. "
    "Do not start Voxint. To put your data back, restore a backup you made "
    "yourself (the safety backup, if one is named below) with --replace."
)


def _replay(
    tools: dict[str, Tool],
    target: PgTarget,
    dump: Path,
    manifest: Manifest,
    install_kind: str,
    lookup: XactLookup,
    restore_command: str,
    deferral: SignalDeferral,
    outside: str,
) -> ReplayOutcome:
    """The one transaction. Returns only once the server has committed it.

    Signals stay live while psql replays the dump, so Ctrl-C then rolls back.
    Once psql reports it has run everything (the drain marker), ``deferral``
    holds them, the checks and COMMIT are written, and the outcome is settled.
    ``deferral`` is left holding on return: the caller releases it only where
    it can say what a stop means (before the database updates).
    """
    nonce = secrets.token_hex(8)
    application_name = f"voxint-restore-{nonce}"
    env = target.env({"PGAPPNAME": application_name, "PGCLIENTENCODING": "UTF8"})
    psql_args = [
        tools["psql"].path,
        "--no-psqlrc",
        "--quiet",
        "--set=ON_ERROR_STOP=1",
        "--dbname",
        target.conninfo,
        "--file=-",
    ]
    commit_sent = False
    stream_failed = False
    interrupted = False
    psql_rc: int | None = None
    with tempfile.TemporaryFile() as psql_err, tempfile.TemporaryFile() as restore_err:
        psql = subprocess.Popen(
            psql_args,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=psql_err,
            env=env,
            start_new_session=True,
        )
        restore = subprocess.Popen(
            _restore_args(tools["pg_restore"], dump),
            stdout=subprocess.PIPE,
            stderr=restore_err,
            env=target.env(),
            start_new_session=True,
        )
        assert psql.stdin is not None and restore.stdout is not None
        try:
            try:
                alive = _write(psql.stdin, b"BEGIN;\n" + checks.prelude_sql(nonce).encode())
                first = True
                while alive and (chunk := restore.stdout.read(CHUNK)):
                    if first:
                        chunk = checks.rewrite_lock_timeout(chunk, checks.LOCK_TIMEOUT)
                        first = False
                    alive = _write(psql.stdin, chunk)
                if not alive:
                    _kill(restore)
                restore_rc = restore.wait()
                if alive and restore_rc != 0:
                    # pg_restore stopped part way. Never let psql reach COMMIT.
                    stream_failed = True
                    _kill(psql)
                elif alive:
                    # Wait, with signals live, until psql has run the whole
                    # dump (its indexes and keys can take a while). A stop
                    # until then rolls back.
                    alive = _write(psql.stdin, checks.drain_sql(nonce).encode())
                    drained = f"{checks.DRAINED_MARKER} {nonce}"
                    if alive and _wait_for(psql, psql_err, drained):
                        # From here COMMIT may reach the server: hold signals
                        # until the outcome is known.
                        deferral.__enter__()
                        commit_sent = _write(
                            psql.stdin,
                            checks.postlude_sql(manifest, nonce, outside).encode() + b"COMMIT;\n",
                        )
                with suppress(BrokenPipeError):
                    psql.stdin.close()
                psql_rc = psql.wait()
            except KeyboardInterrupt:
                interrupted = True
                _kill(restore)
                _kill(psql)
            finally:
                restore.stdout.close()
            deferral.__enter__()  # settling the outcome is not interrupted
            xact, verified = read_markers(_read_all(psql_err), nonce)
            if psql_rc == 0 and commit_sent and verified:
                status = "committed"
            elif xact is None:
                status = "aborted"  # nothing from the backup reached the server
            else:
                if not commit_sent:
                    lookup.stop_backend(application_name)
                # Only the server's answer counts: a dump can carry its own
                # COMMIT, so "no COMMIT sent" does not prove a rollback.
                status = lookup.status(xact)
            interrupted = interrupted or deferral.received is not None
        except BaseException:
            _kill(restore)
            _kill(psql)
            raise
        if status == "committed":
            if verified:
                return ReplayOutcome(interrupted=interrupted)
            raise Failed(_PARTIAL)
        if status == "unknown":
            unknown = Interrupted if interrupted else Failed
            lost = (
                "The connection to the database was lost during the restore. The "
                "database server may have stopped (for example, its disk is full). "
                if psql_rc == 2
                else ""
            )
            raise unknown(lost + _not_finished(restore_command, commit_sent))
        # Rolled back, as the server confirmed (or nothing reached it).
        detail = error_lines(_read_all(psql_err))
        if interrupted:
            raise Interrupted("Stopped. The restore was rolled back. Your data is unchanged.")
        if stream_failed:
            raise Failed(
                "The backup's database part could not be read to the end. "
                + _ROLLED_BACK
                + _details("pg_restore", restore_err)
            )
        if checks.BUSY_MARKER in detail or "lock timeout" in detail:
            raise Failed(
                "Another program was still using the database, so the restore stopped. "
                + _ROLLED_BACK
                + "\nStop Voxint and close any other program using the database, then "
                "run the restore again:\n" + _stop_instructions(install_kind)
            )
        if checks.COUNT_MARKER in detail or checks.REVISION_MARKER in detail:
            raise Failed(
                "The restored data did not match what the backup's manifest records, "
                "so the backup file may be damaged. " + _ROLLED_BACK
            )
        if checks.OUTSIDE_MARKER in detail:
            raise Failed(
                "Something changed roles, settings or other things outside Voxint's own "
                "tables while the restore ran, possibly another program using this "
                "database server. "
                + _ROLLED_BACK
                + " Nothing was restored. Run the restore again. If this happens again, "
                "the backup file itself is the likely cause."
            )
        if checks.GUARD_MARKER in detail:
            raise Failed(
                "The backup file tried to end the database transaction itself, which a "
                "Voxint backup never does. " + _ROLLED_BACK
            )
        if psql_rc == 2:
            # psql's exit 2: the connection to the server went away.
            raise Failed(
                "The connection to the database was lost during the restore. The "
                "database server may have stopped (for example, its disk is full). "
                "Start it again, and your data is as it was before the restore."
            )
        raise Failed(_ROLLED_BACK + (f"\nDetails from psql:\n{detail}" if detail else ""))


def _post_restore_report(conn: Connection, media_root: Path, result: RestoreResult) -> None:
    from voxint.db.models import ArtifactKind, Decision

    paths = [
        str(p)
        for (p,) in conn.execute(
            text(
                "SELECT coalesce(current_path, source_path) FROM public.media_items "
                "WHERE trashed_at IS NULL AND purged_at IS NULL"
            )
        )
    ]
    recordings = len(paths)
    missing = sum(1 for p in paths if not (media_root / p).is_file())
    samples: dict[str, bool] = {}
    for speaker_id, artifact_path in conn.execute(
        text(
            "SELECT DISTINCT d.speaker_id, a.path FROM public.adjudication_decisions d "
            "JOIN public.speakers s ON s.id = d.speaker_id "
            " AND s.merged_into_id IS NULL AND s.deleted_at IS NULL "
            "LEFT JOIN public.audio_artifacts a ON a.pipeline_run_id = d.pipeline_run_id "
            " AND a.kind = :kind "
            "WHERE d.decision = :assign"
        ),
        {"kind": ArtifactKind.PREPROCESSED_AUDIO.value, "assign": Decision.ASSIGN.value},
    ):
        present = artifact_path is not None and (media_root / str(artifact_path)).is_file()
        samples[str(speaker_id)] = samples.get(str(speaker_id), False) or present
    result.recordings = recordings
    result.missing_recordings = missing
    result.voices_without_sample = sum(1 for ok in samples.values() if not ok)


def _open_message(file: Path, exc: OSError, media_root: Path, install_kind: str) -> str:
    message = f"Could not open {file}: {exc.strerror}."
    if install_kind != "docker":
        return message
    try:
        file.resolve().relative_to(media_root.resolve())
        return message
    except ValueError:
        pass
    line = next(t for t in commands_for(install_kind).restore if "<file>" in t)
    return (
        f"{message}\nInside Docker, restore can only read files in your media folder, "
        f"which the container sees as {media_root}. Copy the backup into the backups "
        "folder inside your media folder on this computer, then run:\n"
        f"  {line.replace('<file>', file.stem)}"
    )


def restore_backup(
    *,
    database_url: str,
    file: Path,
    replace: bool,
    backups_dir: Path,
    media_root: Path,
    alembic_root: Path,
    install_kind: str,
    queue: JobQueue,
    migrate: Callable[[], None],
    reporter: Reporter,
    lookup: XactLookup | None = None,
) -> RestoreResult:
    """Restore a backup file. See the module docstring for the order of steps.

    A stop that lands in a gap the steps do not cover (between two of them)
    still gets an honest message: what it means depends on how far it got.
    """
    phase = _Phase()
    try:
        return _restore_backup(
            phase=phase,
            database_url=database_url,
            file=file,
            replace=replace,
            backups_dir=backups_dir,
            media_root=media_root,
            alembic_root=alembic_root,
            install_kind=install_kind,
            queue=queue,
            migrate=migrate,
            reporter=reporter,
            lookup=lookup,
        )
    except KeyboardInterrupt:
        if phase.migrated:
            raise Interrupted(
                "Stopped. The restore finished and the database updates ran. Start "
                f"Voxint again with:\n  {phase.start}"
            ) from None
        if phase.committed:
            raise Interrupted("Stopped. " + phase.not_migrated) from None
        raise


@dataclass
class _Phase:
    committed: bool = False
    migrated: bool = False
    not_migrated: str = ""
    start: str = ""


def _restore_backup(
    *,
    phase: _Phase,
    database_url: str,
    file: Path,
    replace: bool,
    backups_dir: Path,
    media_root: Path,
    alembic_root: Path,
    install_kind: str,
    queue: JobQueue,
    migrate: Callable[[], None],
    reporter: Reporter,
    lookup: XactLookup | None = None,
) -> RestoreResult:
    target = target_from_url(database_url)
    cmds = commands_for(install_kind)
    lookup = lookup or DatabaseXactLookup(database_url)
    deferral = SignalDeferral(on_signal=lambda: reporter.stage(HOLD_MESSAGE))
    try:
        fh = file.open("rb")
    except OSError as exc:
        raise Refused(_open_message(file, exc, media_root, install_kind)) from None
    with fh:
        reporter.stage(f"Checking {file.name}...")
        opened = read_archive(fh)
        manifest = opened.manifest
        checks.check_revision(manifest, alembic_root)

        engine = _engine(database_url)
        try:
            with _connect(engine) as conn:
                info = _read_target(conn)
        finally:
            engine.dispose()

        needs_safety = not info.existing.empty
        names: tuple[str, ...] = ("pg_restore", "psql") + (("pg_dump",) if needs_safety else ())
        tools = require_tools(names, info.server_major)
        dump_major = manifest.pg_dump_major
        if tools["pg_restore"].major < dump_major:
            raise Refused(
                f"This backup was written by Postgres {dump_major} tools, newer than the "
                f"ones here (version {tools['pg_restore'].major}). Update Voxint first, "
                "then restore."
            )
        if needs_safety and not replace:
            raise Refused(
                f"This Voxint already holds {info.existing.describe()}. Restoring replaces "
                "all of it. To go ahead, run the same command with --replace."
            )
        if info.others:
            raise Refused(_sessions_message(info.others, install_kind))
        try:
            ensure_private_dir(backups_dir)
        except OSError as exc:
            raise Refused(f"Could not create the folder {backups_dir}: {exc.strerror}.") from None
        needed = manifest.dump.bytes + checks.SPACE_HEADROOM_BYTES
        if needs_safety:
            needed += checks.backup_space_needed(info.size)
        checks.check_free_space(
            needed=needed,
            free=shutil.disk_usage(backups_dir).free,
            where=f"the backups folder ({backups_dir})",
        )

        warnings = collation_warnings(manifest, info.datcollate, info.datcollversion)

        work = backups_dir / f".restore-{os.getpid()}-{_stamp()}.dump"
        safety: Path | None = None
        restore_command = _restore_command(cmds.restore, file, media_root, install_kind)
        try:
            reporter.stage("Checking the backup's checksum...")
            extract_dump(fh, opened, work, on_progress=lambda n: reporter.progress(n, "checked"))
            checks.check_toc(_toc(tools["pg_restore"], work))
            reporter.stage("Checking the backup's contents...")
            _scan_sql(tools["pg_restore"], target, work)
            _check_queue(queue, install_kind, Refused)

            # ---- every check has passed; changes start here -----------------
            try:
                if not info.has_vector:
                    _create_vector(database_url)
                if needs_safety:
                    reporter.stage("Making a safety backup of the current data first...")
                    try:
                        safety = create_backup(
                            database_url=database_url,
                            output_dir=backups_dir,
                            reporter=reporter,
                            purpose="pre-restore",
                            stem="pre-restore",
                        ).path
                    except (Failed, Refused) as exc:
                        raise Failed(
                            f"The safety backup failed, so nothing was changed.\n{exc}"
                        ) from None
                    reporter.stage(f"Safety backup saved: {safety}")
                # A worker may have started while the safety backup ran: check
                # again just before the replay.
                _check_queue(queue, install_kind, Failed, safety)
                engine = _engine(database_url)
                try:
                    with _connect(engine) as conn:
                        outside = checks.outside_digest(conn)
                finally:
                    engine.dispose()
            except KeyboardInterrupt:
                raise Interrupted(
                    "Stopped. Your data is unchanged."
                    + (f"\nThe safety backup is {safety}." if safety else "")
                ) from None

            reporter.stage(
                "Restoring the database. This needs room for the old and new copies "
                "together until it finishes..."
            )
            try:
                outcome = _replay(
                    tools,
                    target,
                    work,
                    manifest,
                    install_kind,
                    lookup,
                    restore_command,
                    deferral,
                    outside,
                )
            except Failed as exc:
                deferral.__exit__()
                if safety is not None:
                    raise type(exc)(f"{exc}\nThe safety backup is {safety}.") from None
                raise
            except BaseException:
                deferral.__exit__()
                raise
        finally:
            work.unlink(missing_ok=True)

    # ---- committed: the database now holds the backup's data ----------------
    # Signals are still held (the replay left them so): everything up to the
    # database updates runs before a stop can land, and a stop from here on
    # gets the updates' instructions, never "nothing was changed".
    result = RestoreResult(
        manifest=manifest, safety_backup=safety, replaced=info.existing, warnings=warnings
    )
    not_migrated = (
        "The backup was restored, but the database updates for this version of "
        "Voxint did not finish. Do not start Voxint yet. To try the updates again, run:\n"
        f"  {cmds.migrate}\n"
    ) + (f"Your data from before the restore is in {safety}." if safety else "")
    phase.not_migrated, phase.start, phase.committed = not_migrated, cmds.start, True
    try:
        # Old jobs name runs in the database just replaced: clear them now that
        # the replacement is certain. A failure leaves stale jobs, which stop
        # at once when they find no run, so it is only a note.
        queue.purge()
        result.queue_cleared = True
    except Exception:
        result.warnings.append(
            "Voxint could not clear its job queue (Redis). Jobs left there from before "
            "the restore stop at once when Voxint starts, which does no harm."
        )
    try:
        deferral.__exit__()
        if outcome.interrupted or deferral.received is not None:
            raise KeyboardInterrupt
        reporter.stage("Applying database updates...")
        migrate()
    except KeyboardInterrupt:
        raise Interrupted("Stopped. " + not_migrated) from None
    except Exception:
        raise Failed(not_migrated) from None
    phase.migrated = True

    # ---- best effort from here: the restore itself is finished --------------
    finished = (
        "The restore finished and the database updates ran, but Voxint could not "
        "check which recording files are in your media folder."
    )
    try:
        engine = _engine(database_url)
        try:
            with _connect(engine) as conn:
                _post_restore_report(conn, media_root, result)
        finally:
            engine.dispose()
    except KeyboardInterrupt:
        raise Interrupted(f"Stopped. {finished} Start Voxint again with:\n  {cmds.start}") from None
    except Exception:
        result.report_complete = False
        result.warnings.append(finished)
    return result


def _restore_command(templates: tuple[str, ...], file: Path, media_root: Path, kind: str) -> str:
    """The restore line to repeat for this same file, with --replace."""
    line = next((t for t in templates if "<file>" in t), templates[-1])
    return (
        line.replace("/data/media/backups/<file>.tar", str(file)).replace("<file>.tar", str(file))
        + " --replace"
    )


def _check_queue(
    queue: JobQueue,
    install_kind: str,
    error: type[Failed] | type[Refused],
    safety: Path | None = None,
) -> None:
    """Redis must answer, and no Voxint worker may be running.

    An idle Voxint holds no database connection, so the session check alone
    misses it; a running worker answers a ping through the broker.
    """
    suffix = f"\nThe safety backup is {safety}." if safety else ""
    try:
        queue.check()
        workers = queue.running_workers()
    except Exception:
        raise error(
            "Voxint could not reach its job queue (Redis), so nothing was changed. Check "
            "that Redis is running, then try again." + suffix
        ) from None
    if workers:
        raise error(
            "Voxint is still running (its worker answered), so nothing was changed. "
            "Stop it first, then run the restore again:\n"
            + _stop_instructions(install_kind)
            + suffix
        )


def _create_vector(database_url: str) -> None:
    engine = _engine(database_url)
    try:
        with _connect(engine) as raw:
            conn = raw.execution_options(isolation_level="AUTOCOMMIT")
            try:
                conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
            except SQLAlchemyError:
                raise Refused(
                    "This database does not have the pgvector extension, and this account "
                    "is not allowed to add it. Nothing was changed. Ask whoever set up "
                    "the database to run: CREATE EXTENSION vector;"
                ) from None
    finally:
        engine.dispose()


def describe_result_counts(manifest: Manifest) -> str:
    """ "3 recordings, 2 voices and 1 user account" from the manifest's counts."""
    c = manifest.counts
    return ExistingData(
        recordings=c.get("media_items", 0),
        runs=0,
        voices=c.get("speakers", 0),
        users=c.get("users", 0),
    ).describe()


def friendly_time(iso: str) -> str:
    """The manifest's timestamp to the minute, in UTC and labelled so."""
    try:
        return datetime.fromisoformat(iso).astimezone(UTC).strftime("%Y-%m-%d %H:%M UTC")
    except ValueError:
        return iso
