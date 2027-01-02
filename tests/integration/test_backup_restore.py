"""``voxint backup`` / ``voxint restore`` against a real Postgres (#872 item 14).

Each test works on its own disposable databases, copied from a migrated
template, so a restore can drop and replace a whole schema without touching
the shared worker database. The Postgres client tools must be at least the
server's major version: the test uses ``/usr/lib/postgresql/<major>/bin``
when present (Debian/Ubuntu PGDG layout), else the tools on PATH. Without
them the tests skip locally; CI sets ``VOXINT_BACKUP_TESTS_REQUIRED=1`` so a
missing client fails instead.
"""

from __future__ import annotations

import io
import json
import os
import random
import shutil
import stat
import subprocess
import tarfile
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from alembic import command
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session

from tests.integration.conftest import REPO_ROOT, TEST_DB_URL
from voxint.backup.archive import read_manifest_only
from voxint.backup.checks import alembic_config
from voxint.backup.errors import Failed, Refused
from voxint.backup.run import BackupResult, Reporter, RestoreResult, create_backup, restore_backup

pytestmark = pytest.mark.skipif(TEST_DB_URL is None, reason="VOXINT_TEST_DATABASE_URL not set")

HEAD = "0080"
KEY_TABLES = (
    "media_items",
    "pipeline_runs",
    "transcript_segments",
    "speakers",
    "speaker_embeddings",
    "users",
    "app_settings",
    "alembic_version",
)


# --------------------------------------------------------------------------- #
# Tools and databases
# --------------------------------------------------------------------------- #
def _url_for(name: str) -> str:
    assert TEST_DB_URL is not None
    return make_url(TEST_DB_URL).set(database=name).render_as_string(hide_password=False)


def _admin_exec(sql: str) -> None:
    eng = create_engine(_url_for("postgres"), isolation_level="AUTOCOMMIT")
    try:
        with eng.connect() as conn:
            conn.execute(text(sql))
    finally:
        eng.dispose()


#: Any fixed number; every run on one Postgres server must use the same one.
_ROLE_LOCK_KEY = 872_0079


@pytest.fixture(autouse=True)
def _role_lock(request: pytest.FixtureRequest) -> Iterator[None]:
    """Keep a test that creates a role apart from every test that restores.

    Roles belong to the whole Postgres server, not to one database, and restore
    rolls back if any role changed while it ran. So a role made by another
    xdist worker, or by another pytest run on the same server, fails a restore
    here.

    The rule: any test that changes roles, role memberships or database
    settings must be marked ``@pytest.mark.serverwide_state``. A marked test
    takes this lock alone; the others share it. It is held in the ``postgres``
    database because advisory locks are per database.
    """
    mode = "" if request.node.get_closest_marker("serverwide_state") else "_shared"
    eng = create_engine(_url_for("postgres"), isolation_level="AUTOCOMMIT")
    try:
        with eng.connect() as conn:  # dispose() below releases the lock
            # A hung run elsewhere fails this test instead of blocking it forever.
            conn.execute(text("SET lock_timeout = '5min'"))
            conn.execute(text(f"SELECT pg_advisory_lock{mode}({_ROLE_LOCK_KEY})"))
            yield
    finally:
        eng.dispose()


def _server_major() -> int:
    assert TEST_DB_URL is not None
    eng = create_engine(TEST_DB_URL)
    try:
        with eng.connect() as conn:
            return int(conn.execute(text("SHOW server_version_num")).scalar_one()) // 10000
    finally:
        eng.dispose()


def _tool_major(path: str) -> int:
    out = subprocess.run([path, "--version"], capture_output=True, text=True, check=True).stdout
    return int(out.split("(PostgreSQL)")[1].split()[0].split(".")[0])


@pytest.fixture(scope="module")
def pg_bin() -> str:
    major = _server_major()
    pinned = Path(f"/usr/lib/postgresql/{major}/bin")
    if (pinned / "pg_dump").is_file() and (pinned / "psql").is_file():
        return str(pinned)
    found = shutil.which("pg_dump")
    if found and _tool_major(found) >= major and shutil.which("psql"):
        return str(Path(found).parent)
    reason = f"no Postgres {major} client tools (pg_dump, pg_restore, psql) installed"
    if os.environ.get("VOXINT_BACKUP_TESTS_REQUIRED") == "1":
        pytest.fail(reason)
    pytest.skip(reason)


@pytest.fixture(autouse=True)
def _tools_on_path(pg_bin: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PATH", f"{pg_bin}:{os.environ['PATH']}")


def _migrate(url: str, revision: str = "head") -> None:
    old = os.environ.get("DATABASE_URL")
    os.environ["DATABASE_URL"] = url
    try:
        command.upgrade(alembic_config(REPO_ROOT), revision)
    finally:
        if old is not None:
            os.environ["DATABASE_URL"] = old


@pytest.fixture(scope="module")
def template_db(pg_bin: str) -> Iterator[str]:
    assert TEST_DB_URL is not None
    base = make_url(TEST_DB_URL).database
    name = f"{base}_bktpl_{uuid.uuid4().hex[:8]}"
    _admin_exec(f'CREATE DATABASE "{name}"')
    try:
        eng = create_engine(_url_for(name))
        with eng.begin() as conn:
            conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        eng.dispose()
        _migrate(_url_for(name))
        yield name
    finally:
        _admin_exec(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')


@pytest.fixture()
def make_db(template_db: str) -> Iterator[Callable[[str], str]]:
    """``make_db("src")`` -> URL of a fresh copy of the migrated template."""
    assert TEST_DB_URL is not None
    base = make_url(TEST_DB_URL).database
    created: list[str] = []

    def _make(label: str) -> str:
        name = f"{base}_bk{uuid.uuid4().hex[:8]}_{label}"
        assert "test" in name
        _admin_exec(f'CREATE DATABASE "{name}" TEMPLATE "{template_db}"')
        created.append(name)
        return _url_for(name)

    yield _make
    for name in created:
        _admin_exec(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')


# --------------------------------------------------------------------------- #
# Seed data and fingerprints
# --------------------------------------------------------------------------- #
def _vector(rng: random.Random) -> str:
    return "[" + ",".join(f"{rng.uniform(-1, 1):.6f}" for _ in range(192)) + "]"


def seed(url: str, *, tag: str, recordings: int = 3, seed_value: int = 1) -> None:
    rng = random.Random(seed_value)
    eng = create_engine(url)
    with Session(eng) as s:
        for i in range(recordings):
            mid, rid = uuid.uuid4(), uuid.uuid4()
            s.execute(
                text("INSERT INTO media_items (id, source_path) VALUES (:m, :p)"),
                {"m": mid, "p": f"{tag}/recording-{i}.wav"},
            )
            s.execute(
                text(
                    "INSERT INTO pipeline_runs (id, media_item_id, status, revision)"
                    " VALUES (:r, :m, 'completed', 0)"
                ),
                {"r": rid, "m": mid},
            )
            for j in range(2):
                s.execute(
                    text(
                        "INSERT INTO transcript_segments (id, pipeline_run_id, segment_index,"
                        " start_seconds, end_seconds, raw_text)"
                        " VALUES (:id, :r, :j, :a, :b, :t)"
                    ),
                    {
                        "id": uuid.uuid4(),
                        "r": rid,
                        "j": j,
                        "a": j,
                        "b": j + 1,
                        "t": f"{tag} {i}.{j}",
                    },
                )
        for k in range(2):
            sid = uuid.uuid4()
            s.execute(
                text("INSERT INTO speakers (id, display_name) VALUES (:s, :n)"),
                {"s": sid, "n": f"{tag} speaker {k}"},
            )
            s.execute(
                text(
                    "INSERT INTO speaker_embeddings (id, speaker_id, embedding_space, embedding)"
                    " VALUES (:id, :s, 'titanet-large-v2', CAST(:v AS vector))"
                ),
                {"id": uuid.uuid4(), "s": sid, "v": _vector(rng)},
            )
        s.execute(
            text("INSERT INTO users (id, username, password_hash) VALUES (:id, :u, 'x')"),
            {"id": uuid.uuid4(), "u": f"{tag}-admin"},
        )
        s.execute(
            text(
                "INSERT INTO app_settings (id, llm_api_key) VALUES (1, :k)"
                " ON CONFLICT (id) DO UPDATE SET llm_api_key = EXCLUDED.llm_api_key"
            ),
            {"k": f"sk-{tag}-secret"},
        )
        s.commit()
    eng.dispose()


def fingerprint(url: str) -> dict[str, tuple[int, str]]:
    """Per key table: (row count, md5 of every row's text, in a stable order)."""
    eng = create_engine(url)
    out: dict[str, tuple[int, str]] = {}
    try:
        with eng.connect() as conn:
            for table in KEY_TABLES:
                n, digest = conn.execute(
                    text(
                        "SELECT count(*),"
                        " md5(coalesce(string_agg(t::text, '|' ORDER BY t::text), ''))"
                        f" FROM public.{table} t"
                    )
                ).one()
                out[table] = (int(n), str(digest))
    finally:
        eng.dispose()
    return out


def revision(url: str) -> str:
    eng = create_engine(url)
    try:
        with eng.connect() as conn:
            return str(conn.execute(text("SELECT version_num FROM alembic_version")).scalar_one())
    finally:
        eng.dispose()


# --------------------------------------------------------------------------- #
# Running backup / restore
# --------------------------------------------------------------------------- #
def do_backup(url: str, out: Path) -> BackupResult:
    return create_backup(database_url=url, output_dir=out, reporter=Reporter(io.StringIO()))


def do_restore(
    url: str,
    file: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    replace: bool = False,
    migrate: Callable[[], None] | None = None,
    queue: object | None = None,
    lookup: object | None = None,
    reporter: Reporter | None = None,
) -> RestoreResult:
    monkeypatch.setenv("DATABASE_URL", url)  # alembic's env.py reads it
    media = tmp_path / "media"
    media.mkdir(exist_ok=True)
    return restore_backup(
        database_url=url,
        file=file,
        replace=replace,
        backups_dir=media / "backups",
        media_root=media,
        alembic_root=REPO_ROOT,
        install_kind="docker",
        queue=queue or FakeQueue(),  # type: ignore[arg-type]
        migrate=migrate or (lambda: _migrate(url)),
        reporter=reporter or Reporter(io.StringIO()),
        lookup=lookup,  # type: ignore[arg-type]
    )


class FakeQueue:
    """Stands in for the Celery broker: no Redis in these tests (the real
    broker calls are tested in test_backup_queue.py)."""

    def __init__(self, *, reachable: bool = True, workers: list[str] | None = None) -> None:
        self.reachable = reachable
        self.workers = workers or []
        self.purged = 0

    def check(self) -> None:
        if not self.reachable:
            raise ConnectionError("broker down")

    def running_workers(self) -> list[str]:
        return list(self.workers)

    def purge(self) -> None:
        self.purged += 1


def rewrite_archive(
    src: Path,
    dest: Path,
    *,
    manifest_changes: dict[str, object] | None = None,
    dump: bytes | None = None,
) -> Path:
    """A copy of a backup with a changed manifest and/or dump (sha kept honest
    when ``dump`` is given, so only the change under test trips a gate)."""
    import hashlib

    with tarfile.open(src) as tar:
        dump_bytes = tar.extractfile("database.dump").read()  # type: ignore[union-attr]
        manifest = json.loads(tar.extractfile("manifest.json").read())  # type: ignore[union-attr]
    if dump is not None:
        dump_bytes = dump
        manifest["parts"]["database.dump"] = {
            "bytes": len(dump),
            "sha256": hashlib.sha256(dump).hexdigest(),
        }
    for key, value in (manifest_changes or {}).items():
        manifest[key] = value
    raw = json.dumps(manifest).encode()
    with tarfile.open(dest, "w", format=tarfile.GNU_FORMAT) as tar:
        for name, data in (("database.dump", dump_bytes), ("manifest.json", raw)):
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return dest


# --------------------------------------------------------------------------- #
# Tests
# --------------------------------------------------------------------------- #
def test_round_trip_into_empty_database(
    make_db: Callable[[str], str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src, dst = make_db("src"), make_db("dst")
    seed(src, tag="alpha")
    before = fingerprint(src)

    result = do_backup(src, tmp_path / "out")
    assert result.path.name.startswith("voxint-backup-") and result.path.suffix == ".tar"
    assert stat.S_IMODE(result.path.stat().st_mode) == 0o600
    assert not list((tmp_path / "out").glob("*.partial"))
    manifest = result.manifest
    assert manifest.alembic_revision == HEAD
    assert manifest.counts["media_items"] == 3
    assert manifest.counts["speaker_embeddings"] == 2
    assert manifest.embedding_spaces == {"titanet-large-v2": 2}
    assert manifest.purpose == "backup"
    # GNU tar lists it: a plain archive any tool can open.
    listing = subprocess.run(
        ["tar", "-tvf", str(result.path)], capture_output=True, text=True, check=True
    ).stdout
    assert "database.dump" in listing and "manifest.json" in listing

    restored = do_restore(dst, result.path, tmp_path, monkeypatch)
    assert restored.safety_backup is None
    assert restored.replaced.empty
    assert fingerprint(dst) == before  # includes the vector embeddings and the API key
    assert revision(dst) == HEAD
    # No recordings were copied, so all three point at missing files.
    assert restored.recordings == 3 and restored.missing_recordings == 3
    # The work copy of the dump is always cleaned up.
    assert not list((tmp_path / "media" / "backups").glob(".restore-*"))


def test_backup_and_restore_through_the_cli(
    make_db: Callable[[str], str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from voxint.cli import main

    src, dst = make_db("src"), make_db("dst")
    seed(src, tag="cli")
    media = tmp_path / "media"
    media.mkdir()
    monkeypatch.setenv("MEDIA_ROOT", str(media))
    monkeypatch.setenv("DATABASE_URL", src)
    monkeypatch.chdir(REPO_ROOT)
    assert main(["backup"]) == 0
    out = capsys.readouterr()
    files = list((media / "backups").glob("voxint-backup-*.tar"))
    assert len(files) == 1
    assert str(files[0]) in out.out
    assert "Not in the backup" in out.out
    password = make_url(src).password
    assert password and f":{password}@" not in out.out + out.err
    assert "PGPASSWORD" not in out.out + out.err

    monkeypatch.setenv("DATABASE_URL", dst)
    monkeypatch.setattr("voxint.backup.queue.CeleryQueue", FakeQueue)
    assert main(["restore", str(files[0])]) == 0
    out = capsys.readouterr()
    assert "Restore finished" in out.out
    assert fingerprint(dst) == fingerprint(src)

    # A second restore into the now non-empty database is refused (exit 2).
    assert main(["restore", str(files[0])]) == 2
    out = capsys.readouterr()
    assert "--replace" in out.err


def test_refuses_non_empty_database_without_replace(
    make_db: Callable[[str], str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src, dst = make_db("src"), make_db("dst")
    seed(src, tag="alpha")
    seed(dst, tag="beta", recordings=2, seed_value=2)
    before = fingerprint(dst)
    backup = do_backup(src, tmp_path / "out").path

    with pytest.raises(Refused) as exc:
        do_restore(dst, backup, tmp_path, monkeypatch)
    assert exc.value.exit_code == 2
    assert "already holds 2 recordings, 2 voices and 1 user account" in str(exc.value)
    assert "--replace" in str(exc.value)
    assert fingerprint(dst) == before
    assert not list((tmp_path / "media" / "backups").glob("pre-restore-*"))


def test_tutorial_alone_counts_as_empty(
    make_db: Callable[[str], str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from voxint.config import get_settings
    from voxint.tutorial.seed import seed_tutorial_run

    src, dst = make_db("src"), make_db("dst")
    seed(src, tag="alpha")
    monkeypatch.setenv("DATABASE_URL", dst)
    eng = create_engine(dst)
    with Session(eng) as s:
        seed_tutorial_run(s, media_root=tmp_path, settings=get_settings())
        s.commit()
    eng.dispose()
    backup = do_backup(src, tmp_path / "out").path
    restored = do_restore(dst, backup, tmp_path, monkeypatch)
    assert restored.replaced.empty and restored.safety_backup is None
    assert fingerprint(dst) == fingerprint(src)


def test_replace_takes_a_safety_backup_that_restores(
    make_db: Callable[[str], str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src, dst = make_db("src"), make_db("dst")
    seed(src, tag="alpha")
    seed(dst, tag="beta", recordings=2, seed_value=2)
    original_dst = fingerprint(dst)
    backup = do_backup(src, tmp_path / "out").path
    queue = FakeQueue()

    restored = do_restore(dst, backup, tmp_path, monkeypatch, replace=True, queue=queue)
    assert queue.purged == 1
    assert fingerprint(dst) == fingerprint(src)
    safety = restored.safety_backup
    assert safety is not None and safety.name.startswith("pre-restore-")
    assert stat.S_IMODE(safety.stat().st_mode) == 0o600
    assert read_manifest_only(safety).purpose == "pre-restore"

    # The safety backup brings the replaced data back.
    do_restore(dst, safety, tmp_path, monkeypatch, replace=True)
    assert fingerprint(dst) == original_dst


def test_restores_an_older_revision_and_migrates_to_head(
    make_db: Callable[[str], str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src, dst = make_db("src"), make_db("dst")
    seed(src, tag="alpha")
    monkeypatch.setenv("DATABASE_URL", src)
    command.downgrade(alembic_config(REPO_ROOT), "-1")
    older = revision(src)
    assert older != HEAD
    backup = do_backup(src, tmp_path / "out").path
    assert read_manifest_only(backup).alembic_revision == older

    do_restore(dst, backup, tmp_path, monkeypatch)
    assert revision(dst) == HEAD
    assert fingerprint(dst)["speaker_embeddings"] == fingerprint(src)["speaker_embeddings"]


def test_refuses_a_newer_revision(
    make_db: Callable[[str], str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src, dst = make_db("src"), make_db("dst")
    seed(src, tag="alpha")
    backup = do_backup(src, tmp_path / "out").path
    newer = rewrite_archive(
        backup,
        tmp_path / "newer.tar",
        manifest_changes={"alembic_revision": "9999", "voxint_version": "9.9.0"},
    )
    before = fingerprint(dst)
    with pytest.raises(Refused) as exc:
        do_restore(dst, newer, tmp_path, monkeypatch)
    assert "made by Voxint 9.9.0, which is newer than this one" in str(exc.value)
    assert fingerprint(dst) == before


def test_refuses_a_bad_checksum(
    make_db: Callable[[str], str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src, dst = make_db("src"), make_db("dst")
    seed(src, tag="alpha")
    backup = do_backup(src, tmp_path / "out").path
    data = bytearray(backup.read_bytes())
    data[512 + 200] ^= 0xFF  # a byte inside database.dump
    backup.write_bytes(bytes(data))
    seed(dst, tag="beta", recordings=1)
    before = fingerprint(dst)
    with pytest.raises(Refused) as exc:
        do_restore(dst, backup, tmp_path, monkeypatch, replace=True)
    assert "checksum does not match" in str(exc.value)
    assert fingerprint(dst) == before
    backups = tmp_path / "media" / "backups"
    assert not list(backups.glob("pre-restore-*")) and not list(backups.glob(".restore-*"))


def test_refuses_a_truncated_file(
    make_db: Callable[[str], str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src, dst = make_db("src"), make_db("dst")
    seed(src, tag="alpha")
    backup = do_backup(src, tmp_path / "out").path
    data = backup.read_bytes()
    backup.write_bytes(data[: len(data) // 2])
    with pytest.raises(Refused) as exc:
        do_restore(dst, backup, tmp_path, monkeypatch)
    assert "not a Voxint backup, or it is damaged" in str(exc.value)


def test_backup_refuses_large_objects(make_db: Callable[[str], str], tmp_path: Path) -> None:
    src = make_db("src")
    eng = create_engine(src)
    with eng.begin() as conn:
        conn.execute(text("SELECT lo_from_bytea(0, 'blob')"))
    eng.dispose()
    with pytest.raises(Refused) as exc:
        do_backup(src, tmp_path / "out")
    assert "large objects" in str(exc.value)
    assert not (tmp_path / "out").exists() or not list((tmp_path / "out").iterdir())


def test_restore_refuses_a_dump_with_large_objects(
    make_db: Callable[[str], str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pg_bin: str
) -> None:
    src, dst = make_db("src"), make_db("dst")
    seed(src, tag="alpha")
    backup = do_backup(src, tmp_path / "out").path
    eng = create_engine(src)
    with eng.begin() as conn:
        conn.execute(text("SELECT lo_from_bytea(0, 'blob')"))
    eng.dispose()
    raw_dump = tmp_path / "lo.dump"
    url = make_url(src)
    subprocess.run(
        [
            f"{pg_bin}/pg_dump",
            "-Fc",
            "--exclude-extension=vector",
            "-f",
            str(raw_dump),
            "-h",
            str(url.host),
            "-p",
            str(url.port),
            "-U",
            str(url.username),
            str(url.database),
        ],
        check=True,
        env={**os.environ, "PGPASSWORD": str(url.password)},
    )
    with_lo = rewrite_archive(backup, tmp_path / "lo.tar", dump=raw_dump.read_bytes())
    before = fingerprint(dst)
    with pytest.raises(Refused) as exc:
        do_restore(dst, with_lo, tmp_path, monkeypatch)
    assert "large objects" in str(exc.value)
    assert fingerprint(dst) == before


def _wrapped_pg_restore(tmp_path: Path, pg_bin: str, body: str, *, scan_clean: bool = True) -> Path:
    """A ``pg_restore`` stand-in on PATH: ``--list`` runs the real tool, a
    restore runs ``body`` (which can call "$REAL"). With ``scan_clean`` the
    first SQL run (restore's scan of the file) is the real tool, so ``body``
    reaches only the replay."""
    fake = tmp_path / "fakebin"
    fake.mkdir(exist_ok=True)
    script = fake / "pg_restore"
    marker = fake / "scanned"
    script.write_text(
        "#!/usr/bin/env bash\n"
        f'REAL="{pg_bin}/pg_restore"\n'
        'if [ "$1" = "--list" ] || [ "$1" = "--version" ]; then exec "$REAL" "$@"; fi\n'
        + (
            f'if [ ! -e "{marker}" ]; then touch "{marker}"; exec "$REAL" "$@"; fi\n'
            if scan_clean
            else ""
        )
        + f"{body}\n"
    )
    script.chmod(0o755)
    return fake


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        # The stream stops part way and pg_restore fails: COMMIT is never sent.
        ('"$REAL" "$@" | head -c 40000; exit 1', "could not be read to the end"),
        # A bad statement after the whole dump replayed: psql stops, rolls back.
        ('"$REAL" "$@"; echo "SELECT 1/0;"', "rolled back"),
    ],
    ids=["truncated-stream", "bad-statement"],
)
def test_mid_restore_failure_rolls_back(
    make_db: Callable[[str], str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    pg_bin: str,
    body: str,
    expected: str,
) -> None:
    src, dst = make_db("src"), make_db("dst")
    seed(src, tag="alpha", recordings=40)
    seed(dst, tag="beta", recordings=2, seed_value=2)
    before = fingerprint(dst)
    backup = do_backup(src, tmp_path / "out").path
    fake = _wrapped_pg_restore(tmp_path, pg_bin, body)
    monkeypatch.setenv("PATH", f"{fake}:{os.environ['PATH']}")
    with pytest.raises(Failed) as exc:
        do_restore(dst, backup, tmp_path, monkeypatch, replace=True)
    assert exc.value.exit_code == 1
    assert expected in str(exc.value)
    assert "Your data is unchanged" in str(exc.value)
    assert "The safety backup is" in str(exc.value)
    assert fingerprint(dst) == before
    assert revision(dst) == HEAD


def test_manifest_count_mismatch_rolls_back(
    make_db: Callable[[str], str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src, dst = make_db("src"), make_db("dst")
    seed(src, tag="alpha")
    seed(dst, tag="beta", recordings=1)
    before = fingerprint(dst)
    backup = do_backup(src, tmp_path / "out").path
    counts = dict(read_manifest_only(backup).counts)
    counts["speakers"] += 1
    lying = rewrite_archive(backup, tmp_path / "lying.tar", manifest_changes={"counts": counts})
    with pytest.raises(Failed) as exc:
        do_restore(dst, lying, tmp_path, monkeypatch, replace=True)
    assert "did not match what the backup's manifest records" in str(exc.value)
    assert fingerprint(dst) == before


@pytest.mark.parametrize(
    ("application_name", "expected", "stop_advice"),
    [
        ("voxint", "Voxint is still running, so nothing was changed", True),
        ("psql", "Another program is connected to the database (psql)", False),
        ("", "without giving a program name", True),
    ],
)
def test_refuses_while_another_session_is_connected(
    make_db: Callable[[str], str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    application_name: str,
    expected: str,
    stop_advice: bool,
) -> None:
    src, dst = make_db("src"), make_db("dst")
    seed(src, tag="alpha")
    backup = do_backup(src, tmp_path / "out").path
    eng = create_engine(dst, connect_args={"application_name": application_name})
    try:
        with eng.connect(), pytest.raises(Refused) as exc:
            do_restore(dst, backup, tmp_path, monkeypatch)
    finally:
        eng.dispose()
    assert expected in str(exc.value)
    assert ("docker compose stop" in str(exc.value)) is stop_advice


def test_voxint_names_its_own_database_sessions(make_db: Callable[[str], str]) -> None:
    from voxint.db.session import build_engine

    eng = build_engine(make_db("named"))
    try:
        with eng.connect() as conn:
            name = conn.execute(text("SHOW application_name")).scalar_one()
    finally:
        eng.dispose()
    assert name == "voxint"


def test_a_running_worker_is_refused_before_any_change(
    make_db: Callable[[str], str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # An idle Voxint holds no database connection; its worker still answers.
    src, dst = make_db("src"), make_db("dst")
    seed(src, tag="alpha")
    seed(dst, tag="beta", recordings=1)
    before = fingerprint(dst)
    backup = do_backup(src, tmp_path / "out").path
    queue = FakeQueue(workers=["celery@voxint-worker"])
    with pytest.raises(Refused) as exc:
        do_restore(dst, backup, tmp_path, monkeypatch, replace=True, queue=queue)
    assert "Voxint is still running (its worker answered)" in str(exc.value)
    assert "docker compose stop" in str(exc.value)
    assert queue.purged == 0
    assert fingerprint(dst) == before
    assert not list((tmp_path / "media" / "backups").glob("pre-restore-*"))


def test_unreachable_job_queue_is_refused_before_any_change(
    make_db: Callable[[str], str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src, dst = make_db("src"), make_db("dst")
    seed(src, tag="alpha")
    seed(dst, tag="beta", recordings=1)
    before = fingerprint(dst)
    backup = do_backup(src, tmp_path / "out").path
    with pytest.raises(Refused) as exc:
        do_restore(
            dst, backup, tmp_path, monkeypatch, replace=True, queue=FakeQueue(reachable=False)
        )
    assert "could not reach its job queue" in str(exc.value)
    assert fingerprint(dst) == before
    assert not list((tmp_path / "media" / "backups").glob("pre-restore-*"))


class _ConnectsDuringChecks(FakeQueue):
    """Opens a session to the target after the Python-side checks ran, so only
    the in-transaction re-check can catch it."""

    def __init__(self, url: str) -> None:
        super().__init__()
        self.engine = create_engine(url)
        self.conn: object | None = None

    def check(self) -> None:
        self.conn = self.engine.connect()


def test_a_session_that_appears_late_rolls_the_restore_back(
    make_db: Callable[[str], str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src, dst = make_db("src"), make_db("dst")
    seed(src, tag="alpha")
    seed(dst, tag="beta", recordings=1)
    before = fingerprint(dst)
    backup = do_backup(src, tmp_path / "out").path
    queue = _ConnectsDuringChecks(dst)
    try:
        with pytest.raises(Failed) as exc:
            do_restore(dst, backup, tmp_path, monkeypatch, replace=True, queue=queue)
    finally:
        queue.engine.dispose()
    assert "Another program was still using the database" in str(exc.value)
    assert "Your data is unchanged" in str(exc.value)
    assert fingerprint(dst) == before


def test_restores_into_a_bare_database_without_pgvector(
    make_db: Callable[[str], str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A database that was created but never migrated: no tables, no extension.
    assert TEST_DB_URL is not None
    src = make_db("src")
    seed(src, tag="alpha")
    backup = do_backup(src, tmp_path / "out").path
    name = f"{make_url(TEST_DB_URL).database}_bk{uuid.uuid4().hex[:8]}_bare"
    _admin_exec(f'CREATE DATABASE "{name}"')
    try:
        bare = _url_for(name)
        do_restore(bare, backup, tmp_path, monkeypatch)
        assert fingerprint(bare) == fingerprint(src)
        eng = create_engine(bare)
        with eng.connect() as conn:
            assert (
                conn.execute(
                    text("SELECT count(*) FROM pg_extension WHERE extname = 'vector'")
                ).scalar_one()
                == 1
            )
        eng.dispose()
    finally:
        _admin_exec(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')


def test_migration_failure_after_restore(
    make_db: Callable[[str], str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src, dst = make_db("src"), make_db("dst")
    seed(src, tag="alpha")
    seed(dst, tag="beta", recordings=1)
    backup = do_backup(src, tmp_path / "out").path

    def broken_migrate() -> None:
        raise RuntimeError("migration exploded")

    with pytest.raises(Failed) as exc:
        do_restore(dst, backup, tmp_path, monkeypatch, replace=True, migrate=broken_migrate)
    message = str(exc.value)
    assert exc.value.exit_code == 1
    assert "The backup was restored, but the database updates" in message
    assert "Do not start Voxint yet" in message
    assert "docker compose run --rm migrate" in message
    assert "pre-restore-" in message  # where the replaced data is
    assert "migration exploded" not in message
    # The data is the backup's, complete, at the backup's revision.
    assert fingerprint(dst) == fingerprint(src)


def test_backup_is_consistent_while_a_writer_runs(
    make_db: Callable[[str], str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src, dst = make_db("src"), make_db("dst")
    seed(src, tag="alpha", recordings=200)
    stop = threading.Event()
    written = 0

    def writer() -> None:
        nonlocal written
        eng = create_engine(src)
        try:
            while not stop.is_set():
                with eng.begin() as conn:
                    conn.execute(
                        text("INSERT INTO media_items (id, source_path) VALUES (:m, :p)"),
                        {"m": uuid.uuid4(), "p": f"live/{uuid.uuid4()}.wav"},
                    )
                written += 1
                time.sleep(0.002)
        finally:
            eng.dispose()

    thread = threading.Thread(target=writer)
    thread.start()
    try:
        time.sleep(0.2)
        backup = do_backup(src, tmp_path / "out")
        time.sleep(0.2)
    finally:
        stop.set()
        thread.join()
    assert written > 0
    # The restore's own in-transaction check would roll back on any mismatch.
    do_restore(dst, backup.path, tmp_path, monkeypatch)
    eng = create_engine(dst)
    with eng.connect() as conn:
        restored = conn.execute(text("SELECT count(*) FROM media_items")).scalar_one()
    eng.dispose()
    assert restored == backup.manifest.counts["media_items"]


def test_messages_never_carry_the_password(tmp_path: Path) -> None:
    assert TEST_DB_URL is not None
    bad = make_url(TEST_DB_URL).set(password="hunter2-not-real")
    with pytest.raises(Refused) as exc:
        do_backup(bad.render_as_string(hide_password=False), tmp_path / "out")
    assert "hunter2" not in str(exc.value)
    assert "could not connect" in str(exc.value)
