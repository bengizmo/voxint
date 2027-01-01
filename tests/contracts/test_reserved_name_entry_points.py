"""Contract: every way a person names a voice refuses the saved-voice shape.

"Voice 3" is the name Voxint gives a voice it saves by itself. A person who
types it would make a voice that reads as auto-saved (#935), so each human
entry point that gives a new name refuses it: ``roster.new_person_name`` for
a new person, ``naming.refuse_reserved_name`` in the naming plans once they
know the name is a new one (typing an existing voice's "Voice 3" still picks
that voice). The system writers (auto-enrollment, the tutorial seed) and an
undo, which restores a name already stored, keep the plain
``new_display_name``. This pins the routing so a new entry point can't skip
the refusal silently.
"""

from __future__ import annotations

import ast
from pathlib import Path

SRC = Path(__file__).resolve().parents[2] / "src" / "voxint"

# (file, function) -> the normalizer it must call.
ENTRY_POINTS: dict[tuple[str, str], str] = {
    ("speakers/roster.py", "create_speaker"): "new_person_name",
    ("adjudication/enrollment.py", "enroll_new_speaker"): "new_person_name",
    # Naming a voice or renaming a person refuses the shape only where the
    # name is given as a new one: typing an existing voice's "Voice 3" still
    # picks that voice.
    ("adjudication/naming.py", "_label_plan"): "refuse_reserved_name",
    ("adjudication/naming.py", "_person_plan"): "refuse_reserved_name",
    ("adjudication/naming.py", "plan_naming"): "_label_plan",
    ("adjudication/naming.py", "plan_rename"): "_person_plan",
    ("adjudication/naming.py", "name_label"): "_label_plan",
    ("adjudication/naming.py", "rename_speaker_recorded"): "_person_plan",
    ("api/routers/adjudication_api.py", "merge_preview"): "new_person_name",
}

# Where the plain normalizer may still be called: inside new_person_name
# itself, and the low-level rename that undo and the naming writer share.
PLAIN_ALLOWED = {
    ("speakers/roster.py", "new_person_name"),
    ("speakers/roster.py", "rename_speaker"),
    # Normalizes only: the plans above refuse the shape once they know the
    # name is a new one.
    ("adjudication/naming.py", "_normalize"),
}


def _functions(path: Path) -> dict[str, ast.FunctionDef]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return {
        node.name: node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef)
    }


def _called(node: ast.AST) -> set[str]:
    names: set[str] = set()
    for call in ast.walk(node):
        if isinstance(call, ast.Call):
            if isinstance(call.func, ast.Name):
                names.add(call.func.id)
            elif isinstance(call.func, ast.Attribute):
                names.add(call.func.attr)
    return names


def test_each_human_entry_point_refuses_the_reserved_shape() -> None:
    for (rel, func), normalizer in ENTRY_POINTS.items():
        functions = _functions(SRC / rel)
        assert func in functions, f"{rel}: {func} is gone; update this contract"
        assert normalizer in _called(functions[func]), (
            f"{rel}:{func} must normalize the name through {normalizer}"
        )


def test_the_plain_normalizer_is_not_a_human_entry_point() -> None:
    offenders: list[str] = []
    for path in sorted(SRC.rglob("*.py")):
        rel = path.relative_to(SRC).as_posix()
        for name, node in _functions(path).items():
            if (rel, name) in PLAIN_ALLOWED:
                continue
            if "new_display_name" in _called(node):
                offenders.append(f"{rel}:{name}")
    assert offenders == [], (
        "a person's name must go through new_person_name, which refuses "
        f'"Voice N": {offenders}'
    )
