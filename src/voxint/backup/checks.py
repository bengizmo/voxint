"""The checks restore runs before it changes anything, plus the SQL it runs.

Everything here either reads (the database, the dump's table of contents, the
alembic scripts) or builds text. Nothing here writes.
"""

import re
from dataclasses import dataclass
from pathlib import Path

from alembic.config import Config
from alembic.script import ScriptDirectory
from alembic.script.revision import ResolutionError
from alembic.util.exc import CommandError
from sqlalchemy import Connection, text

from voxint import __version__
from voxint.backup.errors import Refused
from voxint.backup.manifest import COUNTED_TABLES, Manifest
from voxint.backup.sqlscan import rewrite_lock_timeout, scan_restore_sql
from voxint.db.session import APPLICATION_NAME

__all__ = ["rewrite_lock_timeout", "scan_restore_sql"]

MB = 1000 * 1000
#: Headroom added to every space estimate (the manifest, tar framing, slack).
SPACE_HEADROOM_BYTES = 100 * MB
#: A custom-format dump is compressed, but embeddings barely compress, so the
#: estimate is the live database size plus 10%. A heuristic, not a ceiling.
SPACE_FACTOR = 1.1


def human_bytes(n: int) -> str:
    """Decimal units, one decimal place: what a file manager shows."""
    value = float(n)
    for unit in ("bytes", "KB", "MB", "GB", "TB"):
        if value < 1000 or unit == "TB":
            return f"{int(value)} bytes" if unit == "bytes" else f"{value:.1f} {unit}"
        value /= 1000
    raise AssertionError("unreachable")


def backup_space_needed(database_size: int) -> int:
    return int(database_size * SPACE_FACTOR) + SPACE_HEADROOM_BYTES


def check_free_space(*, needed: int, free: int, where: str) -> None:
    if free < needed:
        raise Refused(
            f"Not enough free space in {where}: needs about {human_bytes(needed)}, "
            f"{human_bytes(free)} free. Free up some space, or choose another folder."
        )


# --------------------------------------------------------------------------- #
# The alembic scripts and the revision gate
# --------------------------------------------------------------------------- #
def find_alembic_root(candidates: list[Path]) -> Path:
    """The folder holding ``alembic.ini`` and ``alembic/``.

    The app image runs from ``/app``, the native launcher and a source checkout
    from the repository root; a source checkout also resolves from the package.
    """
    for root in candidates:
        if (root / "alembic.ini").is_file() and (root / "alembic" / "env.py").is_file():
            return root
    raise Refused(
        "Could not find Voxint's database update scripts. Run this command from the Voxint folder."
    )


def alembic_config(root: Path) -> Config:
    cfg = Config(str(root / "alembic.ini"))
    cfg.set_main_option("script_location", str(root / "alembic"))
    return cfg


def check_revision(manifest: Manifest, root: Path) -> None:
    """Refuse a backup whose schema revision this code does not know (a newer one)."""
    script = ScriptDirectory.from_config(alembic_config(root))
    try:
        known = script.get_revision(manifest.alembic_revision) is not None
    except (ResolutionError, CommandError):
        known = False
    if known:
        return
    if manifest.voxint_version != __version__:
        raise Refused(
            f"This backup was made by Voxint {manifest.voxint_version}, which is newer "
            f"than this one ({__version__}). Update Voxint first, then restore."
        )
    raise Refused(
        "This backup comes from a database version this Voxint does not know. It "
        "may have been made by a newer or development build. Update Voxint first, "
        "then restore."
    )


# --------------------------------------------------------------------------- #
# The dump's table of contents
# --------------------------------------------------------------------------- #
_TOC_ENTRY = re.compile(r"^\d+;\s+\d+\s+\d+\s+(?P<body>.+)$")
_LARGE_OBJECT = re.compile(r"^(BLOB|BLOBS|BLOB METADATA|LARGE OBJECT|LARGE OBJECTS)\s")
_EXTENSION = re.compile(r"^EXTENSION\s+-\s+(?P<name>\S+)")
#: Entry types a Voxint schema can hold, each followed by its schema name.
#: Longest first, so "TABLE DATA" is not read as "TABLE".
_TOC_TYPES = tuple(
    sorted(
        (
            "AGGREGATE",
            "CHECK CONSTRAINT",
            "COMMENT",
            "CONSTRAINT",
            "DEFAULT",
            "DOMAIN",
            "FK CONSTRAINT",
            "FUNCTION",
            "INDEX",
            "INDEX ATTACH",
            "MATERIALIZED VIEW",
            "MATERIALIZED VIEW DATA",
            "POLICY",
            "PROCEDURE",
            "ROW SECURITY",
            "RULE",
            "SEQUENCE",
            "SEQUENCE OWNED BY",
            "SEQUENCE SET",
            "STATISTICS",
            "TABLE",
            "TABLE ATTACH",
            "TABLE DATA",
            "TRIGGER",
            "TYPE",
            "VIEW",
        ),
        key=len,
        reverse=True,
    )
)


def _outside_public(body: str) -> bool:
    for kind in _TOC_TYPES:
        if body.startswith(kind + " "):
            return body[len(kind) + 1 :].split(" ", 1)[0] != "public"
    return True  # a kind of object Voxint never makes


def check_toc(listing: str) -> None:
    """Refuse a dump that is not Voxint's, holds large objects, or carries extensions.

    Large objects are refused because their restore is not covered by the
    one-transaction guarantee on every Postgres version. Extensions are refused
    because the restoring account may not be allowed to create them; Voxint's
    only extension, pgvector, is left out of every backup and set up first.
    """
    bodies = [m.group("body") for line in listing.splitlines() if (m := _TOC_ENTRY.match(line))]
    if not any(re.match(r"TABLE\s+public\s+alembic_version(\s|$)", b) for b in bodies) or not any(
        re.match(r"TABLE\s+public\s+pipeline_runs(\s|$)", b) for b in bodies
    ):
        raise Refused("This file's database is not a Voxint database, so it was not restored.")
    if any(_LARGE_OBJECT.match(b) for b in bodies):
        raise Refused(
            "This backup holds Postgres large objects, which Voxint does not use and "
            "cannot restore safely. It was not restored."
        )
    extensions = sorted({m.group("name") for b in bodies if (m := _EXTENSION.match(b))})
    if extensions:
        raise Refused(
            "This backup includes the Postgres extension(s) "
            f"{', '.join(extensions)}, which a Voxint backup never does. It was not restored."
        )
    outside = [b for b in bodies if _outside_public(b)]
    if outside:
        # Restore clears and checks only the public schema; anything else in
        # the file would run unchecked against the rest of the database.
        example = " ".join(outside[0].split()[:3])
        raise Refused(
            "This backup holds database objects outside Voxint's own tables "
            f"(for example: {example}). It was not restored."
        )


# --------------------------------------------------------------------------- #
# Reads against the live database
# --------------------------------------------------------------------------- #
def table_exists(conn: Connection, name: str) -> bool:
    found = conn.execute(text("SELECT to_regclass(:n)"), {"n": f"public.{name}"}).scalar()
    return found is not None


@dataclass(frozen=True)
class ExistingData:
    recordings: int
    runs: int
    voices: int
    users: int

    @property
    def empty(self) -> bool:
        return not (self.recordings or self.runs or self.voices or self.users)

    def describe(self) -> str:
        parts = []
        if self.recordings:
            parts.append(_plural(self.recordings, "recording"))
        if self.voices:
            parts.append(_plural(self.voices, "voice"))
        if self.runs and not self.recordings:
            parts.append(_plural(self.runs, "transcription run"))
        if self.users:
            parts.append(_plural(self.users, "user account"))
        if len(parts) > 1:
            return ", ".join(parts[:-1]) + " and " + parts[-1]
        return parts[0] if parts else "no data"


def _plural(n: int, word: str) -> str:
    return f"{n} {word}" if n == 1 else f"{n} {word}s"


def existing_operator_data(
    conn: Connection, *, tutorial_source_path: str, tutorial_space: str
) -> ExistingData:
    """What a restore would replace, ignoring the bundled tutorial.

    "Empty" means no recordings, runs, voices or accounts the operator made. A
    schema at head (the install's migrate step already ran), settings, media
    folders and the tutorial's own recording, run and voice do not count.
    """
    recordings = runs = voices = users = 0
    if table_exists(conn, "media_items"):
        recordings = conn.execute(
            text("SELECT count(*) FROM public.media_items WHERE source_path <> :t"),
            {"t": tutorial_source_path},
        ).scalar_one()
    if table_exists(conn, "pipeline_runs") and table_exists(conn, "media_items"):
        runs = conn.execute(
            text(
                "SELECT count(*) FROM public.pipeline_runs r "
                "JOIN public.media_items m ON m.id = r.media_item_id "
                "WHERE m.source_path <> :t"
            ),
            {"t": tutorial_source_path},
        ).scalar_one()
    if table_exists(conn, "speakers") and table_exists(conn, "speaker_embeddings"):
        # A tutorial voice has embeddings, all of them in the tutorial's space.
        voices = conn.execute(
            text(
                "SELECT count(*) FROM public.speakers s WHERE NOT ("
                " EXISTS (SELECT 1 FROM public.speaker_embeddings e"
                "  WHERE e.speaker_id = s.id AND e.embedding_space = :space)"
                " AND NOT EXISTS (SELECT 1 FROM public.speaker_embeddings e"
                "  WHERE e.speaker_id = s.id AND e.embedding_space <> :space))"
            ),
            {"space": tutorial_space},
        ).scalar_one()
    if table_exists(conn, "users"):
        users = conn.execute(text("SELECT count(*) FROM public.users")).scalar_one()
    return ExistingData(recordings=recordings, runs=runs, voices=voices, users=users)


OTHER_SESSIONS_SQL = (
    "SELECT count(*) FROM pg_catalog.pg_stat_activity"
    " WHERE datname = current_database() AND pid <> pg_backend_pid()"
    " AND backend_type = 'client backend'"
)
#: The application name Voxint's own processes connect with.
VOXINT_APPLICATION_NAME = APPLICATION_NAME


def other_sessions(conn: Connection) -> list[str]:
    """The application names of other client connections. Best effort, not a lock."""
    sql = OTHER_SESSIONS_SQL.replace("count(*)", "coalesce(application_name, '')")
    return sorted(str(name) for (name,) in conn.execute(text(sql)))


def describe_sessions(names: list[str]) -> str:
    """Say what is connected, in plain words. Only a session that names itself
    Voxint is called Voxint."""
    voxint = any(n == VOXINT_APPLICATION_NAME for n in names)
    named = sorted({n for n in names if n and n != VOXINT_APPLICATION_NAME})
    unnamed = any(not n for n in names)
    if not named and not unnamed:
        return "Voxint is still running, so nothing was changed. Stop it first"
    parts: list[str] = []
    if named:
        parts.append(
            f"Another program is connected to the database ({', '.join(named)}), so "
            "nothing was changed. Close it"
        )
    if unnamed:
        parts.append(
            ("Also, a" if named else "A")
            + " program is connected to the database without giving a program name "
            "(an older Voxint, or another program)"
            + ("" if named else ", so nothing was changed. Close it")
        )
    if voxint:
        parts.append("Voxint is also still running. Stop it first")
    return ". ".join(parts)


def table_counts(conn: Connection) -> dict[str, int]:
    """Exact row counts of the key tables that exist in this schema."""
    counts: dict[str, int] = {}
    for name in COUNTED_TABLES:
        if table_exists(conn, name):
            counts[name] = int(
                conn.execute(text(f'SELECT count(*) FROM public."{name}"')).scalar_one()
            )
    return counts


# --------------------------------------------------------------------------- #
# SQL run inside the restore transaction
# --------------------------------------------------------------------------- #
BUSY_MARKER = "voxint-restore: other sessions are connected"
CLEAR_MARKER = "voxint-restore: could not clear the database"
COUNT_MARKER = "voxint-restore: counts do not match the manifest"
REVISION_MARKER = "voxint-restore: revision does not match the manifest"
#: Raised when the checks no longer run inside the transaction the prelude
#: opened: something in the dump ended it early.
GUARD_MARKER = "voxint-restore: the restore transaction was ended early"
#: Raised when the dump changed the database outside the public schema.
OUTSIDE_MARKER = "voxint-restore: objects outside the Voxint tables changed"
#: psql prints these (as warnings, on stderr) so restore can tell afterwards
#: which transaction was its own and whether the final checks passed in it.
STARTED_MARKER = "voxint-restore-started"
VERIFIED_MARKER = "voxint-restore-verified"
#: Printed once psql has run everything the dump sent: restore holds signals
#: only from then on, while the checks and COMMIT run.
DRAINED_MARKER = "voxint-restore-drained"


def drain_sql(nonce: str) -> str:
    return f"\nDO $voxint$ BEGIN RAISE WARNING '{DRAINED_MARKER} {nonce}'; END $voxint$;\n"


#: How long the restore waits for a lock held by another session before it
#: gives up and rolls back.
LOCK_TIMEOUT = "10s"

_NOT_EXTENSION_MEMBER = (
    "NOT EXISTS (SELECT 1 FROM pg_catalog.pg_depend d"
    " WHERE d.classid = '{catalog}'::regclass AND d.objid = {oid} AND d.deptype = 'e')"
)


def _ext(catalog: str, oid: str) -> str:
    return _NOT_EXTENSION_MEMBER.format(catalog=catalog, oid=oid)


_NOT_SYSTEM = (
    "{n}.nspname <> 'public' AND {n}.nspname NOT LIKE 'pg\\_toast%'"
    " AND {n}.nspname NOT LIKE 'pg\\_temp\\_%'"
)

#: A digest of what a restore of ``public`` must never touch: other schemas and
#: their tables, functions and types, roles and memberships, extensions and
#: per-database settings. Same before the dump runs and after, or roll back.
OUTSIDE_FINGERPRINT_SQL = (
    "pg_catalog.md5(concat_ws('|',"
    " (SELECT string_agg(n.oid::text || ':' || n.nspname::text, ',' ORDER BY n.oid)"
    "  FROM pg_catalog.pg_namespace n WHERE " + _NOT_SYSTEM.format(n="n") + "),"
    " (SELECT string_agg(c.oid::text || ':' || c.relname::text || ':' || c.relkind::text,"
    "   ',' ORDER BY c.oid)"
    "  FROM pg_catalog.pg_class c JOIN pg_catalog.pg_namespace n ON n.oid = c.relnamespace"
    "  WHERE " + _NOT_SYSTEM.format(n="n") + "),"
    " (SELECT string_agg(p.oid::text, ',' ORDER BY p.oid)"
    "  FROM pg_catalog.pg_proc p JOIN pg_catalog.pg_namespace n ON n.oid = p.pronamespace"
    "  WHERE " + _NOT_SYSTEM.format(n="n") + "),"
    " (SELECT string_agg(t.oid::text, ',' ORDER BY t.oid)"
    "  FROM pg_catalog.pg_type t JOIN pg_catalog.pg_namespace n ON n.oid = t.typnamespace"
    "  WHERE " + _NOT_SYSTEM.format(n="n") + "),"
    " (SELECT string_agg(r.oid::text || ':' || r.rolname::text || ':' || r.rolsuper::text"
    "   || r.rolcanlogin::text || r.rolcreaterole::text || r.rolcreatedb::text"
    "   || r.rolreplication::text || r.rolbypassrls::text"
    "   || coalesce(r.rolvaliduntil::text, ''), ',' ORDER BY r.oid)"
    "  FROM pg_catalog.pg_roles r),"
    " (SELECT string_agg(m.roleid::text || ':' || m.member::text, ',' ORDER BY m.roleid, m.member)"
    "  FROM pg_catalog.pg_auth_members m),"
    " (SELECT string_agg(e.oid::text || ':' || e.extname::text || ':' || e.extversion, ','"
    "   ORDER BY e.oid) FROM pg_catalog.pg_extension e),"
    " (SELECT string_agg(s.setdatabase::text || ':' || s.setrole::text || ':'"
    "   || array_to_string(s.setconfig, ';'), ',' ORDER BY s.setdatabase, s.setrole)"
    "  FROM pg_catalog.pg_db_role_setting s)"
    "))"
)


def _literal(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def prelude_sql(nonce: str) -> str:
    """Runs first inside the restore transaction: re-check, then clear ``public``.

    Drops every object in ``public`` that is not part of an extension, so the
    pgvector types and functions stay and the dump replays onto a clean schema
    (``--clean`` alone would leave tables added by newer migrations behind). It
    then checks nothing is left. All of it is undone if the transaction fails.

    First it records this transaction's id (transaction-local, so it vanishes
    if the dump ends the transaction early) and prints it with ``nonce`` for
    restore to read.
    """
    return f"""
SET LOCAL client_min_messages = warning;
DO $voxint$
BEGIN
  PERFORM pg_catalog.set_config('voxint.restore_xact', pg_catalog.pg_current_xact_id()::text, true);
  RAISE WARNING '{STARTED_MARKER} {nonce} %', pg_catalog.pg_current_xact_id();
END
$voxint$;
SET LOCAL lock_timeout = '{LOCK_TIMEOUT}';
DO $voxint$
DECLARE
  r record;
  leftover bigint;
BEGIN
  IF EXISTS ({OTHER_SESSIONS_SQL.replace("SELECT count(*)", "SELECT 1")}) THEN
    RAISE EXCEPTION '{BUSY_MARKER}';
  END IF;
  FOR r IN SELECT c.relname FROM pg_catalog.pg_class c
           JOIN pg_catalog.pg_namespace n ON n.oid = c.relnamespace
           WHERE n.nspname = 'public' AND c.relkind IN ('r', 'p', 'f')
             AND {_ext("pg_class", "c.oid")} LOOP
    EXECUTE format('DROP TABLE IF EXISTS public.%I CASCADE', r.relname);
  END LOOP;
  FOR r IN SELECT c.relname, c.relkind FROM pg_catalog.pg_class c
           JOIN pg_catalog.pg_namespace n ON n.oid = c.relnamespace
           WHERE n.nspname = 'public' AND c.relkind IN ('v', 'm', 'S')
             AND {_ext("pg_class", "c.oid")} LOOP
    EXECUTE format(
      CASE r.relkind WHEN 'v' THEN 'DROP VIEW IF EXISTS public.%I CASCADE'
                     WHEN 'm' THEN 'DROP MATERIALIZED VIEW IF EXISTS public.%I CASCADE'
                     ELSE 'DROP SEQUENCE IF EXISTS public.%I CASCADE' END,
      r.relname);
  END LOOP;
  FOR r IN SELECT p.proname, pg_catalog.pg_get_function_identity_arguments(p.oid) AS args
           FROM pg_catalog.pg_proc p
           JOIN pg_catalog.pg_namespace n ON n.oid = p.pronamespace
           WHERE n.nspname = 'public' AND {_ext("pg_proc", "p.oid")} LOOP
    EXECUTE format('DROP ROUTINE IF EXISTS public.%I(%s) CASCADE', r.proname, r.args);
  END LOOP;
  FOR r IN SELECT t.typname, t.typtype FROM pg_catalog.pg_type t
           JOIN pg_catalog.pg_namespace n ON n.oid = t.typnamespace
           LEFT JOIN pg_catalog.pg_class c ON c.oid = t.typrelid
           WHERE n.nspname = 'public' AND {_ext("pg_type", "t.oid")}
             AND (t.typtype IN ('e', 'd', 'r') OR (t.typtype = 'c' AND c.relkind = 'c')) LOOP
    EXECUTE format(
      CASE r.typtype WHEN 'd' THEN 'DROP DOMAIN IF EXISTS public.%I CASCADE'
                     ELSE 'DROP TYPE IF EXISTS public.%I CASCADE' END,
      r.typname);
  END LOOP;
  SELECT
    (SELECT count(*) FROM pg_catalog.pg_class c
       JOIN pg_catalog.pg_namespace n ON n.oid = c.relnamespace
       WHERE n.nspname = 'public' AND {_ext("pg_class", "c.oid")})
  + (SELECT count(*) FROM pg_catalog.pg_proc p
       JOIN pg_catalog.pg_namespace n ON n.oid = p.pronamespace
       WHERE n.nspname = 'public' AND {_ext("pg_proc", "p.oid")})
  + (SELECT count(*) FROM pg_catalog.pg_type t
       JOIN pg_catalog.pg_namespace n ON n.oid = t.typnamespace
       WHERE n.nspname = 'public' AND t.typcategory <> 'A' AND {_ext("pg_type", "t.oid")})
  INTO leftover;
  IF leftover <> 0 THEN
    RAISE EXCEPTION '{CLEAR_MARKER} (% objects left)', leftover;
  END IF;
END
$voxint$;
"""


def outside_digest(conn: Connection) -> str:
    """The digest of everything outside ``public``, read before the replay.

    Restore keeps it in Python and writes it into the postlude as a literal,
    so nothing the dump runs can change what it is compared with.
    """
    return str(conn.execute(text(f"SELECT {OUTSIDE_FINGERPRINT_SQL}")).scalar_one())


def postlude_sql(manifest: Manifest, nonce: str, outside: str) -> str:
    """Runs last inside the restore transaction, before COMMIT.

    The restored rows must match the counts and revision the manifest recorded
    in the backup's own snapshot; otherwise the whole restore rolls back. It
    first checks it still runs in the prelude's transaction and that nothing
    outside ``public`` changed (``outside`` is :func:`outside_digest`, read by
    restore before the replay), and last prints the transaction id with
    ``nonce``: restore reads that as proof the checks passed in its own
    transaction, with only COMMIT left.
    """
    checks = []
    for name, expected in sorted(manifest.counts.items()):
        if name not in COUNTED_TABLES:  # parse_manifest already refuses these
            raise Refused("This backup's manifest counts unknown tables.")
        checks.append(
            f'  SELECT count(*) INTO n FROM public."{name}";\n'
            f"  IF n <> {int(expected)} THEN\n"
            f"    RAISE EXCEPTION '{COUNT_MARKER} ({name}: % rows, expected {int(expected)})', n;\n"
            "  END IF;"
        )
    return f"""
SET LOCAL client_min_messages = warning;
DO $voxint$
DECLARE
  n bigint;
BEGIN
  IF current_setting('voxint.restore_xact', true)
     IS DISTINCT FROM pg_catalog.pg_current_xact_id()::text THEN
    RAISE EXCEPTION '{GUARD_MARKER}';
  END IF;
  IF {OUTSIDE_FINGERPRINT_SQL} IS DISTINCT FROM {_literal(outside)} THEN
    RAISE EXCEPTION '{OUTSIDE_MARKER}';
  END IF;
  IF NOT EXISTS (SELECT 1 FROM public.alembic_version
                 WHERE version_num = {_literal(manifest.alembic_revision)}) THEN
    RAISE EXCEPTION '{REVISION_MARKER}';
  END IF;
{chr(10).join(checks)}
  RAISE WARNING '{VERIFIED_MARKER} {nonce} %', pg_catalog.pg_current_xact_id();
END
$voxint$;
"""
