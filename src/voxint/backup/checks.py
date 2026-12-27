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


def other_sessions(conn: Connection) -> int:
    """Other client connections to this database. Best effort, not a lock."""
    return int(conn.execute(text(OTHER_SESSIONS_SQL)).scalar_one())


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
#: How long the restore waits for a lock held by another session before it
#: gives up and rolls back.
LOCK_TIMEOUT = "10s"

_NOT_EXTENSION_MEMBER = (
    "NOT EXISTS (SELECT 1 FROM pg_catalog.pg_depend d"
    " WHERE d.classid = '{catalog}'::regclass AND d.objid = {oid} AND d.deptype = 'e')"
)


def _ext(catalog: str, oid: str) -> str:
    return _NOT_EXTENSION_MEMBER.format(catalog=catalog, oid=oid)


def _literal(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def prelude_sql() -> str:
    """Runs first inside the restore transaction: re-check, then clear ``public``.

    Drops every object in ``public`` that is not part of an extension, so the
    pgvector types and functions stay and the dump replays onto a clean schema
    (``--clean`` alone would leave tables added by newer migrations behind). It
    then checks nothing is left. All of it is undone if the transaction fails.
    """
    return f"""
SET LOCAL lock_timeout = '{LOCK_TIMEOUT}';
SET LOCAL client_min_messages = warning;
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


def postlude_sql(manifest: Manifest) -> str:
    """Runs last inside the restore transaction, before COMMIT.

    The restored rows must match the counts and revision the manifest recorded
    in the backup's own snapshot; otherwise the whole restore rolls back.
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
DO $voxint$
DECLARE
  n bigint;
BEGIN
  IF NOT EXISTS (SELECT 1 FROM public.alembic_version
                 WHERE version_num = {_literal(manifest.alembic_revision)}) THEN
    RAISE EXCEPTION '{REVISION_MARKER}';
  END IF;
{chr(10).join(checks)}
END
$voxint$;
"""
