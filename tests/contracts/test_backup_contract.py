"""Invariants behind ``voxint backup`` / ``voxint restore`` (#872 item 14).

* The app image's Postgres client major equals the compose Postgres major, and
  CI installs the same major: an older pg_dump cannot dump a newer server, and
  a newer one writes archives the image's pg_restore cannot read.
* ``backups`` is a reserved MEDIA_ROOT tree, so the folder scanner never
  treats backup files as media.
* A committed format-v1 manifest keeps parsing.
* Every command Settings > Database shows parses with the real CLI parser.
"""

import json
import re
import shlex
import subprocess
import sys

import pytest
import yaml

from tests.contracts.conftest import REPO_ROOT
from voxint.api.setup_wizard import _RESERVED_TREES
from voxint.backup.commands import DOCKER, NATIVE, SOURCE, InstallCommands, settings_commands
from voxint.backup.manifest import FORMAT_VERSION, parse_manifest
from voxint.cli import build_parser


def _compose_postgres_major() -> int:
    compose = yaml.safe_load((REPO_ROOT / "compose.yaml").read_text())
    image = compose["services"]["postgres"]["image"]
    match = re.match(r"pgvector/pgvector:pg(\d+)-", image)
    assert match, image
    return int(match.group(1))


def test_image_client_matches_compose_postgres() -> None:
    dockerfile = (REPO_ROOT / "Dockerfile").read_text()
    majors = {int(m) for m in re.findall(r"postgresql-client-(\d+)", dockerfile)}
    assert majors == {_compose_postgres_major()}


def test_ci_client_matches_its_postgres_service() -> None:
    ci = yaml.safe_load((REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text())
    for job in ("lint-test", "coverage"):
        body = ci["jobs"][job]
        service = body["services"]["postgres"]["image"]
        service_major = int(re.match(r"pgvector/pgvector:pg(\d+)-", service).group(1))  # type: ignore[union-attr]
        assert service_major == _compose_postgres_major()
        runs = " ".join(step.get("run", "") for step in body["steps"])
        assert {int(m) for m in re.findall(r"postgresql-client-(\d+)", runs)} == {service_major}
        envs = [step.get("env", {}) for step in body["steps"]]
        assert any(e.get("VOXINT_BACKUP_TESTS_REQUIRED") == "1" for e in envs), job


def test_backups_is_a_reserved_media_tree() -> None:
    assert "backups" in _RESERVED_TREES


def test_v1_manifest_fixture_parses() -> None:
    raw = (REPO_ROOT / "tests" / "contracts" / "fixtures" / "backup-manifest-v1.json").read_bytes()
    manifest = parse_manifest(raw)
    assert manifest.format_version == FORMAT_VERSION == 1
    assert manifest.alembic_revision == "0075"
    assert manifest.counts["speaker_embeddings"] == 2


def _voxint_argv(command: str) -> list[str] | None:
    """The ``voxint ...`` part of a shown command, with ``<file>`` filled in."""
    argv = shlex.split(command.replace("<file>", "voxint-backup-2026-12-26-120000"))
    if "voxint" not in argv:
        return None
    return argv[argv.index("voxint") + 1 :]


@pytest.mark.parametrize("cmds", [DOCKER, NATIVE, SOURCE], ids=lambda c: c.label)
def test_shown_commands_parse_with_the_real_cli(cmds: InstallCommands) -> None:
    parser = build_parser()
    for command in (cmds.backup, *cmds.restore):
        argv = _voxint_argv(command)
        if argv is None:
            continue
        args = parser.parse_args(argv)
        assert args.command in ("backup", "restore")


def test_native_commands_name_real_launcher_subcommands() -> None:
    launcher = (REPO_ROOT / "scripts" / "native" / "voxint-native.sh").read_text()
    for command in (NATIVE.backup, *NATIVE.restore, NATIVE.start):
        sub = shlex.split(command)[1]
        assert re.search(rf"^\s+{sub}\)", launcher, re.MULTILINE), sub


def test_settings_shows_every_kind_when_unknown() -> None:
    assert settings_commands("unknown") == (DOCKER, NATIVE, SOURCE)
    assert settings_commands("docker") == (DOCKER,)
    assert settings_commands("native") == (NATIVE,)


def test_restore_knows_voxints_workers_by_their_task_names() -> None:
    # Restore refuses while a worker running a voxint.* task is up. Every task
    # Voxint's worker registers must carry the prefix, or a worker running
    # only unprefixed tasks would go unseen.
    # Loading every module the worker loads also registers plugin tasks on the
    # shared app, which would leak into later tests in this process (the task
    # inventory golden), so the check runs in a fresh interpreter.
    from voxint.backup.queue import VOXINT_TASK_PREFIX

    script = (
        "import json\n"
        "from voxint.worker.app import app\n"
        "app.loader.import_default_modules()\n"
        "print(json.dumps(sorted(t for t in app.tasks if not t.startswith('celery.'))))\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=True, timeout=120
    )
    own = json.loads(done.stdout.strip().splitlines()[-1])
    assert own, "the worker app registered no tasks"
    assert all(t.startswith(VOXINT_TASK_PREFIX) for t in own), own
