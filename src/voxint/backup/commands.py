"""The exact commands an operator types, per install kind.

One source for the CLI's own messages and the Settings > Database page, so
the two never disagree. ``kind`` is :func:`voxint.api.settings_view.install_kind`:
``docker``, ``native`` or ``unknown`` (a source checkout).
"""

from dataclasses import dataclass

#: The backup folder as the app container sees it (compose mounts MEDIA_ROOT here).
DOCKER_BACKUPS = "/data/media/backups"
NATIVE_SCRIPT = "scripts/native/voxint-native.sh"


@dataclass(frozen=True)
class InstallCommands:
    label: str
    backup: str
    #: Run in order to restore. ``<file>`` stands for the backup's file name.
    restore: tuple[str, ...]
    #: Stops everything that holds the database open, leaving it reachable.
    stop: tuple[str, ...]
    start: str
    #: Applies database updates without starting Voxint.
    migrate: str


DOCKER = InstallCommands(
    label="Docker",
    backup="docker compose exec api voxint backup",
    restore=(
        "docker compose stop",
        "docker compose start postgres redis",
        f"docker compose run --rm --no-deps api voxint restore {DOCKER_BACKUPS}/<file>.tar",
        "docker compose up -d",
    ),
    stop=("docker compose stop", "docker compose start postgres redis"),
    start="docker compose up -d",
    migrate="docker compose run --rm migrate",
)

NATIVE = InstallCommands(
    label="Native macOS",
    backup=f"{NATIVE_SCRIPT} backup",
    restore=(
        f"{NATIVE_SCRIPT} down",
        f"{NATIVE_SCRIPT} restore <file>.tar",
        f"{NATIVE_SCRIPT} up",
    ),
    stop=(f"{NATIVE_SCRIPT} down",),
    # `up` applies database updates first and starts nothing if that fails.
    start=f"{NATIVE_SCRIPT} up",
    migrate=f"{NATIVE_SCRIPT} up",
)

SOURCE = InstallCommands(
    label="From source",
    backup="uv run voxint backup",
    restore=("uv run voxint restore <file>.tar",),
    stop=("Stop the Voxint api, worker and beat processes.",),
    start="Start the Voxint api, worker and beat processes again.",
    migrate="uv run alembic upgrade head",
)


def commands_for(kind: str) -> InstallCommands:
    if kind == "docker":
        return DOCKER
    if kind == "native":
        return NATIVE
    return SOURCE


def settings_commands(kind: str) -> tuple[InstallCommands, ...]:
    """What Settings > Database shows: the install's own, or every kind if unknown."""
    if kind in ("docker", "native"):
        return (commands_for(kind),)
    return (DOCKER, NATIVE, SOURCE)
