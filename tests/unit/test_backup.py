"""Pure pieces of ``voxint backup`` / ``voxint restore`` (#872 item 14).

The database-backed round trips live in tests/integration/test_backup_restore.py.
"""

from __future__ import annotations

import errno
import hashlib
import io
import json
import os
import shutil
import stat
import subprocess
import tarfile
from pathlib import Path

import pytest

from voxint.backup import archive as archive_mod
from voxint.backup.archive import (
    ArchiveWriter,
    extract_dump,
    open_private,
    read_archive,
    unique_path,
)
from voxint.backup.checks import (
    BUSY_MARKER,
    CLEAR_MARKER,
    COUNT_MARKER,
    ExistingData,
    backup_space_needed,
    check_free_space,
    check_revision,
    check_toc,
    human_bytes,
    postlude_sql,
    prelude_sql,
)
from voxint.backup.errors import Failed, Refused
from voxint.backup.manifest import FORMAT_VERSION, DumpPart, Manifest, parse_manifest
from voxint.backup.pgtools import require_tools, target_from_url

REPO_ROOT = Path(__file__).resolve().parents[2]


def _manifest(part: DumpPart, **changes: object) -> Manifest:
    base: dict[str, object] = {
        "voxint_version": "0.54.0",
        "alembic_revision": "0075",
        "created_at": "2026-12-26T20:00:00+00:00",
        "server_version_num": 170012,
        "pg_dump_version": "17.12",
        "encoding": "UTF8",
        "datcollate": "en_US.utf8",
        "datctype": "en_US.utf8",
        "datcollversion": "2.41",
        "vector_version": "0.8.1",
        "dump": part,
        "counts": {"media_items": 3, "speakers": 2},
        "embedding_spaces": {"titanet-large-v2": 2},
    }
    base.update(changes)
    return Manifest(**base)  # type: ignore[arg-type]


def _write(tmp_path: Path, payload: bytes, **changes: object) -> Path:
    path = unique_path(tmp_path, "voxint-backup-x")
    with ArchiveWriter(path) as writer:
        for i in range(0, len(payload), 7000):
            writer.write_dump(payload[i : i + 7000])
        writer.finish(lambda part: _manifest(part, **changes))
    return path


# --------------------------------------------------------------------------- #
# Archive
# --------------------------------------------------------------------------- #
def test_archive_round_trip_reads_with_tarfile_and_gnu_tar(tmp_path: Path) -> None:
    payload = os.urandom(70_001)
    path = _write(tmp_path, payload)
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    with tarfile.open(path) as tar:
        assert tar.getnames() == ["database.dump", "manifest.json"]
        assert tar.extractfile("database.dump").read() == payload  # type: ignore[union-attr]
    with path.open("rb") as fh:
        opened = read_archive(fh)
        assert opened.manifest.dump.sha256 == hashlib.sha256(payload).hexdigest()
        out = tmp_path / "dump.out"
        extract_dump(fh, opened, out)
    assert out.read_bytes() == payload
    assert stat.S_IMODE(out.stat().st_mode) == 0o600
    if shutil.which("tar"):
        listing = subprocess.run(["tar", "-tf", str(path)], capture_output=True, text=True)
        assert listing.returncode == 0
        assert listing.stdout.split() == ["database.dump", "manifest.json"]
    if shutil.which("bsdtar"):
        listing = subprocess.run(["bsdtar", "-tf", str(path)], capture_output=True, text=True)
        assert listing.stdout.split() == ["database.dump", "manifest.json"]


def test_header_stays_one_block_above_8_gib() -> None:
    header = archive_mod._member_header("database.dump", 9 * 1024**3, 0)
    assert len(header) == 512
    info = tarfile.TarInfo.frombuf(header, "utf-8", "strict")
    assert info.size == 9 * 1024**3


def test_partial_file_is_private_from_the_moment_it_opens(tmp_path: Path) -> None:
    old = os.umask(0)
    try:
        path = unique_path(tmp_path, "voxint-backup-x")
        with ArchiveWriter(path) as writer:
            writer.write_dump(b"x" * 10)
            assert stat.S_IMODE(writer.partial_path.stat().st_mode) == 0o600
            writer.finish(lambda part: _manifest(part))
        fd = open_private(tmp_path / "plain")
        os.close(fd)
        assert stat.S_IMODE((tmp_path / "plain").stat().st_mode) == 0o600
    finally:
        os.umask(old)


def test_disk_full_deletes_the_partial_and_never_renames(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_write = os.write
    budget = {"left": 4096}

    def full_disk(fd: int, data: object) -> int:
        if budget["left"] <= 0:
            raise OSError(errno.ENOSPC, "No space left on device")
        budget["left"] -= 1024
        return real_write(fd, bytes(data)[:1024])  # type: ignore[call-overload]

    monkeypatch.setattr(archive_mod.os, "write", full_disk)
    path = unique_path(tmp_path, "voxint-backup-x")
    with pytest.raises(OSError) as exc, ArchiveWriter(path) as writer:
        writer.write_dump(b"y" * 20_000)
    assert exc.value.errno == errno.ENOSPC
    assert list(tmp_path.iterdir()) == []


def test_an_empty_dump_is_never_saved(tmp_path: Path) -> None:
    path = unique_path(tmp_path, "voxint-backup-x")
    with pytest.raises(Failed), ArchiveWriter(path) as writer:
        writer.finish(lambda part: _manifest(part))
    assert list(tmp_path.iterdir()) == []


def test_unique_path_never_reuses_a_name(tmp_path: Path) -> None:
    first = unique_path(tmp_path, "voxint-backup-2026")
    first.write_bytes(b"")
    second = unique_path(tmp_path, "voxint-backup-2026")
    assert second.name == "voxint-backup-2026-2.tar"
    (tmp_path / "voxint-backup-2026-2.tar.partial").write_bytes(b"")
    assert unique_path(tmp_path, "voxint-backup-2026").name == "voxint-backup-2026-3.tar"


@pytest.mark.parametrize(
    "mangle",
    [
        lambda data: data[: len(data) // 2],  # truncated
        lambda data: b"not a tar at all" * 100,
        lambda data: data[:600] + bytes([data[600] ^ 0xFF]) + data[601:],  # dump byte
    ],
    ids=["truncated", "garbage", "flipped-byte"],
)
def test_damaged_files_are_refused(tmp_path: Path, mangle: object) -> None:
    path = _write(tmp_path, os.urandom(50_000))
    path.write_bytes(mangle(path.read_bytes()))  # type: ignore[operator]
    with pytest.raises(Refused), path.open("rb") as fh:
        opened = read_archive(fh)
        extract_dump(fh, opened, tmp_path / "out.dump")
    assert not (tmp_path / "out.dump").exists()


def test_extra_members_are_refused(tmp_path: Path) -> None:
    path = _write(tmp_path, b"z" * 1000)
    with tarfile.open(path, "a") as tar:
        info = tarfile.TarInfo("extra.txt")
        info.size = 1
        tar.addfile(info, io.BytesIO(b"!"))
    with pytest.raises(Refused, match="expected two parts"), path.open("rb") as fh:
        read_archive(fh)


# --------------------------------------------------------------------------- #
# Manifest
# --------------------------------------------------------------------------- #
FIXTURE = REPO_ROOT / "tests" / "contracts" / "fixtures" / "backup-manifest-v1.json"


def _fixture() -> dict[str, object]:
    loaded: dict[str, object] = json.loads(FIXTURE.read_text())
    return loaded


def test_manifest_round_trips() -> None:
    m = _manifest(DumpPart(bytes=10, sha256="a" * 64))
    assert parse_manifest(m.to_json()) == m


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"format": "something-else"}, "not a Voxint backup"),
        ({"format_version": FORMAT_VERSION + 1}, "newer file format"),
        ({"format_version": 0}, "unknown format version"),
        ({"parts": {"database.dump": {"bytes": 10, "sha256": "zz"}}}, "invalid checksum"),
        ({"counts": {"media_items": -1}}, "negative"),
        ({"counts": {"pg_authid; DROP": 1}}, "unknown tables"),
        ({"counts": {"media_items": True}}, "invalid 'counts'"),
        ({"alembic_revision": 75}, "'alembic_revision'"),
    ],
)
def test_manifest_validation(changes: dict[str, object], message: str) -> None:
    body = _fixture()
    body.update(changes)
    with pytest.raises(Refused, match=message):
        parse_manifest(json.dumps(body).encode())


def test_manifest_rejects_unreadable_json() -> None:
    with pytest.raises(Refused, match="not readable"):
        parse_manifest(b"\xff{")


# --------------------------------------------------------------------------- #
# Checks
# --------------------------------------------------------------------------- #
GOOD_TOC = """;
; Archive created at 2026-12-26
;
409; 1255 61244420 FUNCTION public adjudication_decisions_append_only() test
218; 1259 61244238 TABLE public alembic_version test
230; 1259 61244300 TABLE public pipeline_runs test
4600; 0 61244238 TABLE DATA public alembic_version test
"""


def test_toc_accepts_a_voxint_dump() -> None:
    check_toc(GOOD_TOC)


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        ("4698; 2613 61245662 BLOB METADATA - 61245662 test\n", "large objects"),
        ("4699; 0 0 BLOBS - 61245662 test\n", "large objects"),
        ("12; 2613 99 BLOB - 99 test\n", "large objects"),
        ("2; 3079 1 EXTENSION - vector\n", "vector"),
        ("3; 3079 2 EXTENSION - postgis\n", "postgis"),
    ],
)
def test_toc_refusals(extra: str, message: str) -> None:
    with pytest.raises(Refused, match=message):
        check_toc(GOOD_TOC + extra)


def test_toc_refuses_another_database() -> None:
    with pytest.raises(Refused, match="not a Voxint database"):
        check_toc("1; 1259 2 TABLE public alembic_version x\n")


def test_existing_data_wording() -> None:
    assert ExistingData(0, 0, 0, 0).empty
    assert ExistingData(312, 400, 48, 0).describe() == "312 recordings and 48 voices"
    assert ExistingData(1, 1, 1, 1).describe() == "1 recording, 1 voice and 1 user account"
    assert ExistingData(0, 0, 0, 2).describe() == "2 user accounts"
    assert not ExistingData(0, 0, 0, 2).empty


def test_space_math_and_wording() -> None:
    assert backup_space_needed(1_000_000_000) == 1_200_000_000
    check_free_space(needed=10, free=10, where="here")
    with pytest.raises(Refused) as exc:
        check_free_space(needed=2_300_000_000, free=1_100_000_000, where="the backups folder")
    assert str(exc.value).startswith(
        "Not enough free space in the backups folder: needs about 2.3 GB, 1.1 GB free."
    )
    assert human_bytes(999) == "999 bytes"
    assert human_bytes(239_600) == "239.6 KB"


def test_revision_gate_refuses_an_unknown_revision() -> None:
    known = _manifest(DumpPart(bytes=1, sha256="a" * 64))
    check_revision(known, REPO_ROOT)
    with pytest.raises(Refused, match=r"made by Voxint 9\.0\.0, which is newer than this one"):
        check_revision(
            _manifest(known.dump, alembic_revision="9999", voxint_version="9.0.0"), REPO_ROOT
        )
    from voxint import __version__

    with pytest.raises(Refused, match="development build"):
        check_revision(
            _manifest(known.dump, alembic_revision="9999", voxint_version=__version__),
            REPO_ROOT,
        )


def test_prelude_and_postlude_sql() -> None:
    prelude = prelude_sql("n")
    assert BUSY_MARKER in prelude and CLEAR_MARKER in prelude
    assert "lock_timeout = '10s'" in prelude
    assert "deptype = 'e'" in prelude  # extension members (pgvector) are kept
    post = postlude_sql(
        _manifest(DumpPart(bytes=1, sha256="a" * 64), alembic_revision="00'75"), "n", "d1g'st"
    )
    assert COUNT_MARKER in post
    assert "'d1g''st'" in post  # the digest from before the replay, as a literal
    assert "restore_outside" not in post and "restore_outside" not in prelude
    assert "version_num = '00''75'" in post  # quoted, never interpolated raw
    assert 'public."media_items"' in post and "IF n <> 3 THEN" in post


# --------------------------------------------------------------------------- #
# Tools and connection
# --------------------------------------------------------------------------- #
def test_conninfo_never_carries_the_password() -> None:
    target = target_from_url(
        "postgresql+psycopg://voxint:s3cr%27et@db.local:5433/voxint?sslmode=require"
    )
    assert "s3cr" not in target.conninfo
    assert target.password == "s3cr'et"
    assert target.conninfo == (
        "dbname='voxint' host='db.local' port='5433' user='voxint' sslmode='require'"
    )
    assert target.env()["PGPASSWORD"] == "s3cr'et"


@pytest.mark.parametrize(
    "url", ["not a url", "mysql://u:p@h/db", "postgresql+psycopg://u:hunter2@h/"]
)
def test_bad_database_urls_are_refused_without_echo(url: str) -> None:
    with pytest.raises(Refused) as exc:
        target_from_url(url)
    assert "hunter2" not in str(exc.value)


def test_missing_or_old_tools_are_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(Refused, match="pg_dump is not installed"):
        require_tools(("pg_dump",), 17)
    fake = tmp_path / "pg_dump"
    fake.write_text("#!/bin/sh\necho 'pg_dump (PostgreSQL) 16.4'\n")
    fake.chmod(0o755)
    with pytest.raises(Refused, match="version 16, older than the database server"):
        require_tools(("pg_dump",), 17)
    assert require_tools(("pg_dump",), 16)["pg_dump"].version == "16.4"


def test_sigterm_unwinds_like_ctrl_c_and_removes_the_partial(tmp_path: Path) -> None:
    import signal

    from voxint.backup.run import sigterm_as_interrupt

    path = unique_path(tmp_path, "voxint-backup-x")
    with pytest.raises(KeyboardInterrupt), sigterm_as_interrupt(), ArchiveWriter(path) as writer:
        writer.write_dump(b"x" * 100)
        os.kill(os.getpid(), signal.SIGTERM)
    assert list(tmp_path.iterdir()) == []
    assert signal.getsignal(signal.SIGTERM) is signal.SIG_DFL
