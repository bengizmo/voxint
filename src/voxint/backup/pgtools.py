"""Running the Postgres client tools (pg_dump, pg_restore, psql) safely.

The connection comes from ``DATABASE_URL``. The tools get it as a libpq
connection string *without* the password, and the password travels in the
child's ``PGPASSWORD`` environment variable, so it never appears on a command
line (visible to other users through ``ps``) or in any message. A password
given as a ``?password=`` option moves there too. Any other option that holds
a secret (``sslpassword``) has no environment variable in libpq, so it is
refused rather than put on a command line.
"""

import os
import re
import shutil
import subprocess
from dataclasses import dataclass

from sqlalchemy.engine import make_url
from sqlalchemy.exc import ArgumentError

from voxint.backup.errors import Refused

_VERSION_RE = re.compile(r"\(PostgreSQL\)\s+(\d+)(?:\.(\d+))?")


def _conninfo_value(value: str) -> str:
    escaped = value.replace("\\", "\\\\").replace("'", "\\'")
    return f"'{escaped}'"


@dataclass(frozen=True)
class PgTarget:
    """Where the tools connect. ``conninfo`` carries no password."""

    conninfo: str
    password: str | None
    database: str

    def env(self, extra: dict[str, str] | None = None) -> dict[str, str]:
        env = dict(os.environ)
        if self.password is not None:
            env["PGPASSWORD"] = self.password
        # Never let an ambient libpq setting point the tools somewhere else.
        for key in ("PGSERVICE", "PGSERVICEFILE", "PGDATABASE", "PGHOST", "PGPORT", "PGUSER"):
            env.pop(key, None)
        env.update(extra or {})
        return env


def target_from_url(url: str) -> PgTarget:
    """Build the tools' connection from a SQLAlchemy ``DATABASE_URL``.

    Errors never echo the URL: it can contain the password.
    """
    try:
        parsed = make_url(url)
    except ArgumentError:
        raise Refused("DATABASE_URL is not a valid database address.") from None
    if not parsed.drivername.startswith("postgresql"):
        raise Refused("DATABASE_URL does not point at a Postgres database.")
    if not parsed.database:
        raise Refused("DATABASE_URL does not name a database.")
    parts: list[tuple[str, str]] = [("dbname", parsed.database)]
    if parsed.host:
        parts.append(("host", parsed.host))
    if parsed.port is not None:
        parts.append(("port", str(parsed.port)))
    if parsed.username:
        parts.append(("user", parsed.username))
    password = parsed.password if parsed.password is None else str(parsed.password)
    for key, value in parsed.query.items():
        if not isinstance(value, str) or not re.fullmatch(r"[a-z_]+", key):
            raise Refused("DATABASE_URL has an option the backup tools cannot pass on.")
        if key == "password":
            if password is not None:
                raise Refused("DATABASE_URL gives the database password twice.")
            password = value
            continue
        if "password" in key:
            raise Refused(
                f"DATABASE_URL sets {key}, which the backup tools could only receive on "
                "their command line, where other programs on this computer can read it. "
                f"Remove {key} from DATABASE_URL (for example, use a key file without a "
                "passphrase), then try again."
            )
        parts.append((key, value))
    conninfo = " ".join(f"{k}={_conninfo_value(v)}" for k, v in parts)
    return PgTarget(conninfo=conninfo, password=password, database=parsed.database)


def tool_version(path: str) -> tuple[int, int]:
    """``(major, minor)`` from ``<tool> --version``."""
    try:
        proc = subprocess.run(
            [path, "--version"], capture_output=True, text=True, timeout=30, check=False
        )
    except (OSError, subprocess.TimeoutExpired):
        raise Refused(f"Could not run {os.path.basename(path)} to check its version.") from None
    match = _VERSION_RE.search(proc.stdout)
    if proc.returncode != 0 or match is None:
        raise Refused(f"Could not read the version of {os.path.basename(path)}.")
    return int(match.group(1)), int(match.group(2) or 0)


#: The first release of each major whose pg_restore writes ``\\restrict`` and
#: whose psql obeys it, so a psql command hidden in a dump cannot run. From
#: PostgreSQL 18 on, every release has it.
RESTRICT_SINCE = {13: 22, 14: 19, 15: 14, 16: 10, 17: 6}
_RESTRICT_TOOLS = ("pg_restore", "psql")


@dataclass(frozen=True)
class Tool:
    name: str
    path: str
    major: int
    minor: int

    @property
    def version(self) -> str:
        return f"{self.major}.{self.minor}"


def require_tools(names: tuple[str, ...], server_major: int) -> dict[str, Tool]:
    """Find each tool on PATH and check it is at least the server's major version.

    An older pg_dump cannot read a newer server; refusing here, before anything
    is written or changed, gives a plain message instead of a tool error.
    """
    found: dict[str, Tool] = {}
    for name in names:
        path = shutil.which(name)
        if path is None:
            raise Refused(
                f"The Postgres tool {name} is not installed where Voxint runs. "
                f"Voxint needs the Postgres {server_major} client tools "
                "(pg_dump, pg_restore and psql) for backups."
            )
        major, minor = tool_version(path)
        if major < server_major:
            raise Refused(
                f"The Postgres tools here are version {major}, older than the "
                f"database server (version {server_major}). Install the Postgres "
                f"{server_major} client tools, then try again."
            )
        if name in _RESTRICT_TOOLS and major < 18 and minor < RESTRICT_SINCE.get(major, 1 << 30):
            floor = RESTRICT_SINCE.get(major)
            need = f"{major}.{floor}" if floor is not None else "17.6"
            raise Refused(
                f"The Postgres tool {name} here is version {major}.{minor}. Restoring needs "
                f"version {need} or newer, which blocks commands hidden in a backup file. "
                f"Update the Postgres client tools, then try again."
            )
        found[name] = Tool(name=name, path=path, major=major, minor=minor)
    return found
