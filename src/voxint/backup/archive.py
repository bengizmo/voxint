"""Reading and writing the backup file: one plain (uncompressed) tar archive.

Layout, in order: ``database.dump`` (a ``pg_dump -Fc`` archive), then
``manifest.json``. Any tar tool can list or unpack it.

The writer is single pass, so a backup never needs twice its size in free
space: it writes a placeholder header, streams the dump straight into the file
while hashing it, then seeks back and writes the real header. GNU tar's
base-256 size field keeps that header at 512 bytes even above 8 GiB. The file
is created as ``<name>.partial`` with mode 0600 from the moment it is opened
(the dump holds every stored API key), and only renamed to its final name once
it is complete and flushed to disk. Any failure, including a full disk,
deletes the partial file.
"""

import contextlib
import hashlib
import os
import tarfile
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

from voxint.backup.errors import Failed, Refused
from voxint.backup.manifest import (
    DUMP_MEMBER,
    MANIFEST_MAX_BYTES,
    MANIFEST_MEMBER,
    DumpPart,
    Manifest,
    parse_manifest,
)

BLOCK = 512
CHUNK = 1024 * 1024
#: Owner read/write only. Applied at open, never with a later chmod.
PRIVATE_FILE_MODE = 0o600
PRIVATE_DIR_MODE = 0o700


def _member_header(name: str, size: int, mtime: float) -> bytes:
    info = tarfile.TarInfo(name)
    info.size = size
    info.mode = PRIVATE_FILE_MODE
    info.mtime = int(mtime)
    info.type = tarfile.REGTYPE
    header = info.tobuf(format=tarfile.GNU_FORMAT, encoding="utf-8", errors="strict")
    if len(header) != BLOCK:  # a long name would add blocks; ours are fixed and short
        raise AssertionError(f"unexpected tar header length {len(header)}")
    return header


def _padding(size: int) -> bytes:
    return b"\0" * (-size % BLOCK)


def _write_all(fd: int, data: bytes) -> None:
    view = memoryview(data)
    while view:
        written = os.write(fd, view)
        view = view[written:]


def open_private(path: Path) -> int:
    """Create ``path`` exclusively with mode 0600, whatever the umask."""
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, PRIVATE_FILE_MODE)
    try:
        os.fchmod(fd, PRIVATE_FILE_MODE)  # the umask can only narrow; make it exact
    except BaseException:
        os.close(fd)
        raise
    return fd


def ensure_private_dir(path: Path) -> None:
    """Create the backups folder (owner-only) if it is missing."""
    path.mkdir(mode=PRIVATE_DIR_MODE, parents=True, exist_ok=True)


def unique_path(directory: Path, stem: str) -> Path:
    """``<stem>.tar``, or ``<stem>-2.tar`` and so on if that name is taken."""
    candidate = directory / f"{stem}.tar"
    n = 2
    while candidate.exists() or candidate.with_name(candidate.name + ".partial").exists():
        candidate = directory / f"{stem}-{n}.tar"
        n += 1
    return candidate


def _fsync_dir(directory: Path) -> None:
    """Flush the rename to disk (POSIX: a directory fd can be fsynced)."""
    fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


class ArchiveWriter:
    """Write one backup file. Use as a context manager; call :meth:`finish`.

    Leaving the ``with`` block without a successful ``finish`` (an exception,
    Ctrl-C, a full disk) deletes the partial file, so no truncated backup is
    ever left looking like a good one.
    """

    def __init__(self, final_path: Path) -> None:
        self.final_path = final_path
        self.partial_path = final_path.with_name(final_path.name + ".partial")
        self._fd: int | None = None
        self._sha = hashlib.sha256()
        self._size = 0
        self._mtime = time.time()
        self._finished = False

    def __enter__(self) -> "ArchiveWriter":
        if self._fd is not None:  # already opened by open_archive()
            return self
        self._fd = open_private(self.partial_path)
        try:
            _write_all(self._fd, b"\0" * BLOCK)  # placeholder, rewritten by finish()
        except BaseException:
            self._abort()
            raise
        return self

    @property
    def dump_bytes(self) -> int:
        return self._size

    def write_dump(self, chunk: bytes) -> None:
        assert self._fd is not None
        self._sha.update(chunk)
        _write_all(self._fd, chunk)
        self._size += len(chunk)

    def finish(self, build_manifest: Callable[[DumpPart], Manifest]) -> Path:
        assert self._fd is not None
        fd = self._fd
        if self._size == 0:
            raise Failed("The database dump was empty, so no backup was saved.")
        part = DumpPart(bytes=self._size, sha256=self._sha.hexdigest())
        _write_all(fd, _padding(self._size))
        os.lseek(fd, 0, os.SEEK_SET)
        _write_all(fd, _member_header(DUMP_MEMBER, self._size, self._mtime))
        os.lseek(fd, 0, os.SEEK_END)
        manifest = build_manifest(part).to_json()
        _write_all(fd, _member_header(MANIFEST_MEMBER, len(manifest), self._mtime))
        _write_all(fd, manifest + _padding(len(manifest)))
        _write_all(fd, b"\0" * (2 * BLOCK))  # end-of-archive marker
        os.fsync(fd)
        os.close(fd)
        self._fd = None
        if self.final_path.exists():
            raise Failed(f"{self.final_path} appeared while the backup was being written.")
        os.rename(self.partial_path, self.final_path)
        _fsync_dir(self.final_path.parent)
        self._finished = True
        return self.final_path

    def _abort(self) -> None:
        if self._fd is not None:
            try:
                os.close(self._fd)
            finally:
                self._fd = None
        with contextlib.suppress(FileNotFoundError):
            self.partial_path.unlink()

    def __exit__(self, *exc: object) -> None:
        if not self._finished:
            self._abort()


#: How many fresh names to try when another backup takes each one first.
NAME_ATTEMPTS = 20


def open_archive(directory: Path, stem: str) -> ArchiveWriter:
    """An opened :class:`ArchiveWriter` on a name no other backup holds.

    :func:`unique_path` only looks; two backups started in the same second can
    pick the same name, and the exclusive open then fails for one of them. That
    one picks again instead of failing.
    """
    for _ in range(NAME_ATTEMPTS):
        writer = ArchiveWriter(unique_path(directory, stem))
        try:
            return writer.__enter__()
        except FileExistsError:
            continue
    raise Failed(f"Could not find a free file name for the backup in {directory}.")


@dataclass(frozen=True)
class OpenedArchive:
    manifest: Manifest
    dump_offset: int
    dump_size: int


_DAMAGED = "This file is not a Voxint backup, or it is damaged"


def read_archive(fh: BinaryIO) -> OpenedArchive:
    """Check the file's structure and parse its manifest, without reading the dump."""
    fh.seek(0, os.SEEK_END)
    file_size = fh.tell()
    fh.seek(0)
    try:
        with tarfile.open(fileobj=fh, mode="r:") as tar:
            members = tar.getmembers()
            names = [m.name for m in members]
            if names != [DUMP_MEMBER, MANIFEST_MEMBER]:
                raise Refused(f"{_DAMAGED} (it does not hold the expected two parts).")
            dump, manifest_member = members
            if not (dump.isreg() and manifest_member.isreg()):
                raise Refused(f"{_DAMAGED} (its parts are not plain files).")
            if manifest_member.size > MANIFEST_MAX_BYTES:
                raise Refused(f"{_DAMAGED} (its manifest is too large).")
            if manifest_member.offset_data + manifest_member.size > file_size:
                raise Refused(f"{_DAMAGED} (the file is cut short).")
            extracted = tar.extractfile(manifest_member)
            if extracted is None:
                raise Refused(f"{_DAMAGED} (its manifest cannot be read).")
            raw_manifest = extracted.read()
    except tarfile.TarError:
        raise Refused(f"{_DAMAGED} (it is not a readable tar file).") from None
    manifest = parse_manifest(raw_manifest)
    if dump.size != manifest.dump.bytes:
        raise Refused(f"{_DAMAGED} (the database part is not the size its manifest records).")
    if dump.offset_data + dump.size > file_size:
        raise Refused(f"{_DAMAGED} (the file is cut short).")
    return OpenedArchive(manifest=manifest, dump_offset=dump.offset_data, dump_size=dump.size)


def extract_dump(
    fh: BinaryIO,
    archive: OpenedArchive,
    dest: Path,
    *,
    on_progress: Callable[[int], None] | None = None,
) -> None:
    """Copy the dump to ``dest`` (created 0600), checking its sha256 on the way.

    A mismatch raises :class:`Refused` and deletes ``dest``: the file was
    damaged after it was written, and nothing has been changed yet.
    """
    sha = hashlib.sha256()
    fd = open_private(dest)
    ok = False
    try:
        fh.seek(archive.dump_offset)
        remaining = archive.dump_size
        copied = 0
        while remaining > 0:
            chunk = fh.read(min(CHUNK, remaining))
            if not chunk:
                raise Refused(f"{_DAMAGED} (the file is cut short).")
            sha.update(chunk)
            _write_all(fd, chunk)
            remaining -= len(chunk)
            copied += len(chunk)
            if on_progress is not None:
                on_progress(copied)
        os.fsync(fd)
        if sha.hexdigest() != archive.manifest.dump.sha256:
            raise Refused(
                f"{_DAMAGED}: its checksum does not match. Nothing was changed. "
                "Try another copy of this backup."
            )
        ok = True
    finally:
        os.close(fd)
        if not ok:
            dest.unlink(missing_ok=True)


def read_manifest_only(path: Path) -> Manifest:
    """Convenience for tests and tooling: the parsed manifest of a backup file."""
    with path.open("rb") as fh:
        return read_archive(fh).manifest


__all__ = [
    "ArchiveWriter",
    "OpenedArchive",
    "ensure_private_dir",
    "extract_dump",
    "open_private",
    "read_archive",
    "read_manifest_only",
    "unique_path",
]
