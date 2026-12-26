"""One naming path: renames go through the recorded, undoable service.

``speakers.display_name`` is global (a rename re-renders every linked
recording), so every rename must write a ``speaker_name_events`` row that its
undo and the placeholder rule read. These pins keep a new route or CLI command
from renaming a speaker around that history.
"""

import ast
from pathlib import Path

SRC = Path(__file__).resolve().parents[2] / "src" / "voxint"


def _python_files() -> list[Path]:
    return sorted(SRC.rglob("*.py"))


def test_only_the_naming_service_calls_rename_speaker() -> None:
    callers = set()
    for path in _python_files():
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                func = node.func
                name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)
                if name == "rename_speaker":
                    callers.add(path.relative_to(SRC).as_posix())
    assert callers == {"adjudication/naming.py"}


def test_only_the_roster_primitive_assigns_display_name() -> None:
    writers = set()
    for path in _python_files():
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            targets = node.targets if isinstance(node, ast.Assign) else (
                [node.target] if isinstance(node, ast.AugAssign | ast.AnnAssign) else []
            )
            for target in targets:
                if isinstance(target, ast.Attribute) and target.attr == "display_name":
                    writers.add(path.relative_to(SRC).as_posix())
    assert writers == {"speakers/roster.py"}
