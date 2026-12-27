"""The ``manifest.json`` member of a Voxint backup file (format version 1).

The manifest is written last, after the database dump, and describes it: which
Voxint and schema revision made it, the source database's locale, the sha256
and size of ``database.dump``, and row counts taken in the same snapshot as the
dump. Restore reads it first and refuses anything it does not understand.

A committed fixture (``tests/contracts/fixtures/backup-manifest-v1.json``)
pins that a v1 manifest keeps parsing.
"""

import json
import re
from dataclasses import asdict, dataclass, field
from typing import Any

from voxint.backup.errors import Refused

FORMAT_NAME = "voxint-backup"
FORMAT_VERSION = 1
DUMP_MEMBER = "database.dump"
MANIFEST_MEMBER = "manifest.json"
#: The manifest is small; a member larger than this is not one we wrote.
MANIFEST_MAX_BYTES = 1024 * 1024

#: Tables whose exact row counts are recorded at backup and checked inside the
#: restore transaction (a mismatch rolls the restore back). Only tables present
#: in the backed-up schema are recorded, so an older backup lists fewer.
COUNTED_TABLES: tuple[str, ...] = (
    "pipeline_runs",
    "media_items",
    "transcript_segments",
    "adjudication_decisions",
    "speakers",
    "speaker_embeddings",
    "users",
)


@dataclass(frozen=True)
class DumpPart:
    bytes: int
    sha256: str


@dataclass(frozen=True)
class Manifest:
    voxint_version: str
    alembic_revision: str
    created_at: str
    server_version_num: int
    pg_dump_version: str
    encoding: str
    datcollate: str
    datctype: str
    datcollversion: str | None
    vector_version: str | None
    dump: DumpPart
    counts: dict[str, int]
    embedding_spaces: dict[str, int]
    #: "backup" for one the operator asked for, "pre-restore" for the safety copy
    #: restore takes before replacing a database.
    purpose: str = "backup"
    format: str = FORMAT_NAME
    format_version: int = FORMAT_VERSION
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def pg_dump_major(self) -> int:
        return int(self.pg_dump_version.split(".")[0])

    def to_json(self) -> bytes:
        body = asdict(self)
        body.pop("extra")
        body.pop("dump")
        body["parts"] = {DUMP_MEMBER: asdict(self.dump)}
        return (json.dumps(body, indent=2, sort_keys=True) + "\n").encode("utf-8")


_NOT_A_BACKUP = "This file is not a Voxint backup, or it is damaged."


def _require(body: dict[str, Any], key: str, kind: type | tuple[type, ...]) -> Any:
    value = body.get(key)
    # bool is an int subclass; a count or version of True is not one we wrote.
    if not isinstance(value, kind) or isinstance(value, bool):
        raise Refused(f"{_NOT_A_BACKUP} (its manifest has no valid {key!r}.)")
    return value


def _int_map(body: dict[str, Any], key: str) -> dict[str, int]:
    raw = _require(body, key, dict)
    out: dict[str, int] = {}
    for name, value in raw.items():
        if not isinstance(name, str) or not isinstance(value, int) or isinstance(value, bool):
            raise Refused(f"{_NOT_A_BACKUP} (its manifest has an invalid {key!r} entry.)")
        if value < 0:
            raise Refused(f"{_NOT_A_BACKUP} (its manifest has a negative {key!r} entry.)")
        out[name] = value
    return out


def parse_manifest(raw: bytes) -> Manifest:
    """Parse and validate a manifest, or raise :class:`Refused` in plain words."""
    try:
        body = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise Refused(f"{_NOT_A_BACKUP} (its manifest is not readable.)") from None
    if not isinstance(body, dict) or body.get("format") != FORMAT_NAME:
        raise Refused(_NOT_A_BACKUP)
    version = body.get("format_version")
    if not isinstance(version, int) or isinstance(version, bool):
        raise Refused(f"{_NOT_A_BACKUP} (its manifest has no format version.)")
    if version > FORMAT_VERSION:
        raise Refused(
            f"This backup uses a newer file format (version {version}) than this "
            f"Voxint understands (version {FORMAT_VERSION}). Update Voxint first, "
            "then restore."
        )
    if version != FORMAT_VERSION:
        raise Refused(f"{_NOT_A_BACKUP} (unknown format version {version}.)")
    parts = _require(body, "parts", dict)
    dump_raw = parts.get(DUMP_MEMBER)
    if not isinstance(dump_raw, dict):
        raise Refused(f"{_NOT_A_BACKUP} (its manifest does not describe the database.)")
    size = _require(dump_raw, "bytes", int)
    digest = _require(dump_raw, "sha256", str)
    if size <= 0 or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise Refused(f"{_NOT_A_BACKUP} (its manifest has an invalid checksum.)")
    collversion = body.get("datcollversion")
    if collversion is not None and not isinstance(collversion, str):
        raise Refused(f"{_NOT_A_BACKUP} (its manifest has no valid 'datcollversion'.)")
    vector_version = body.get("vector_version")
    if vector_version is not None and not isinstance(vector_version, str):
        raise Refused(f"{_NOT_A_BACKUP} (its manifest has no valid 'vector_version'.)")
    known = {
        "format",
        "format_version",
        "voxint_version",
        "alembic_revision",
        "created_at",
        "server_version_num",
        "pg_dump_version",
        "encoding",
        "datcollate",
        "datctype",
        "datcollversion",
        "vector_version",
        "parts",
        "counts",
        "embedding_spaces",
        "purpose",
    }
    server_version_num = _require(body, "server_version_num", int)
    if not 100000 <= server_version_num < 10000000:  # PostgreSQL 10 and later
        raise Refused(f"{_NOT_A_BACKUP} (its manifest has no valid 'server_version_num'.)")
    pg_dump_version = _require(body, "pg_dump_version", str)
    if not re.fullmatch(r"\d{1,3}\.\d{1,4}", pg_dump_version):
        raise Refused(f"{_NOT_A_BACKUP} (its manifest has no valid 'pg_dump_version'.)")
    counts = _int_map(body, "counts")
    unknown_tables = sorted(set(counts) - set(COUNTED_TABLES))
    if unknown_tables:
        # Restore builds its count check from these names; accept only ours.
        raise Refused(f"{_NOT_A_BACKUP} (its manifest counts unknown tables.)")
    return Manifest(
        voxint_version=_require(body, "voxint_version", str),
        alembic_revision=_require(body, "alembic_revision", str),
        created_at=_require(body, "created_at", str),
        server_version_num=server_version_num,
        pg_dump_version=pg_dump_version,
        encoding=_require(body, "encoding", str),
        datcollate=_require(body, "datcollate", str),
        datctype=_require(body, "datctype", str),
        datcollversion=collversion,
        vector_version=vector_version,
        dump=DumpPart(bytes=size, sha256=digest),
        counts=counts,
        embedding_spaces=_int_map(body, "embedding_spaces"),
        purpose=_require(body, "purpose", str),
        extra={k: v for k, v in body.items() if k not in known},
    )
