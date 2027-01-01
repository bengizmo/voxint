"""Placeholder state is stored at the cause (migration 0079, #935).

``speakers.is_placeholder`` replaced a read-time rule (name shape, creating
ruling, no unvoided rename). It stays true only if every writer keeps it:
auto-enrollment sets it, with the voice's source, when it saves a voice; the
naming path clears it when a placeholder is named, and an undo writes back
the state the undone rename recorded. These pins keep a new writer from
appearing anywhere in ``src/`` or ``tools/`` (ORM attribute, constructor,
SQLAlchemy ``values()``, ``setattr`` or raw SQL), and the old derived rule
from coming back. The 0079 backfill in ``alembic/`` is the one other writer.
"""

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_COLUMNS = {"is_placeholder", "source_media_id", "source_label"}

# The browser-lane seed stands in for auto-enrollment when it builds its
# fixture recording's saved "Voice 1"; it must store all three columns too.
_CREATORS = {"src/voxint/speakers/auto_enroll.py", "tools/e2e_browser_lifecycle.py"}


def _trees() -> list[tuple[str, ast.Module]]:
    paths = sorted((ROOT / "src" / "voxint").rglob("*.py")) + sorted(
        (ROOT / "tools").rglob("*.py")
    )
    return [
        (path.relative_to(ROOT).as_posix(), ast.parse(path.read_text(encoding="utf-8")))
        for path in paths
    ]


class _Writes(ast.NodeVisitor):
    """Every write to the placeholder columns, with the innermost function it
    sits in and the expression it writes."""

    def __init__(self, rel: str) -> None:
        self.rel = rel
        self.stack: list[str] = []
        self.assigned: set[tuple[str, str, str, str]] = set()
        self.other: list[str] = []

    def _where(self) -> str:
        return self.stack[-1] if self.stack else "<module>"

    def _function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        self.stack.append(node.name)
        self.generic_visit(node)
        self.stack.pop()

    visit_FunctionDef = _function
    visit_AsyncFunctionDef = _function

    def _targets(self, targets: list[ast.expr], value: ast.expr | None) -> None:
        for target in targets:
            if isinstance(target, ast.Attribute) and target.attr in _COLUMNS:
                shown = ast.unparse(value) if value is not None else "<aug>"
                self.assigned.add((self.rel, self._where(), target.attr, shown))

    def visit_Assign(self, node: ast.Assign) -> None:
        self._targets(node.targets, node.value)
        self.generic_visit(node)

    def visit_AugAssign(self, node: ast.AugAssign) -> None:
        self._targets([node.target], None)
        self.generic_visit(node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        self._targets([node.target], node.value)
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        func = node.func
        name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
        keywords = {k.arg for k in node.keywords if k.arg is not None}
        if name == "setattr" and len(node.args) >= 2:
            key = node.args[1]
            if isinstance(key, ast.Constant) and key.value in _COLUMNS:
                self.other.append(f"{self.rel}:{node.lineno} setattr")
        if name in {"values", "insert", "update"}:
            dict_keys = {
                key.value
                for arg in node.args
                if isinstance(arg, ast.Dict)
                for key in arg.keys
                if isinstance(key, ast.Constant)
            }
            if (keywords | dict_keys) & _COLUMNS:
                self.other.append(f"{self.rel}:{node.lineno} {name}()")
        if name == "Speaker" and any(k.arg is None for k in node.keywords):
            self.other.append(f"{self.rel}:{node.lineno} Speaker(**...)")
        self.generic_visit(node)

    def visit_Constant(self, node: ast.Constant) -> None:
        if isinstance(node.value, str):
            text = " ".join(node.value.split()).lower()
            if any(verb in text for verb in ("insert ", "update ")) and any(
                column in text for column in _COLUMNS
            ):
                self.other.append(f"{self.rel}:{node.lineno} raw SQL")


def _writes() -> _Writes:
    everything = _Writes("")
    for rel, tree in _trees():
        visitor = _Writes(rel)
        visitor.visit(tree)
        everything.assigned |= visitor.assigned
        everything.other += visitor.other
    return everything


def test_only_the_naming_path_assigns_the_flag_and_with_the_right_value() -> None:
    assert _writes().assigned == {
        # Naming a placeholder makes it a person.
        ("src/voxint/adjudication/naming.py", "_write_rename", "is_placeholder", "False"),
        # An undo writes back what the undone rename recorded.
        (
            "src/voxint/adjudication/naming.py",
            "undo_naming",
            "is_placeholder",
            "event.placeholder",
        ),
    }


def test_no_other_kind_of_write_reaches_the_columns() -> None:
    assert _writes().other == []


def test_only_auto_enrollment_creates_a_placeholder_and_always_with_its_source() -> None:
    creators: dict[str, list[dict[str, str]]] = {}
    for rel, tree in _trees():
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "Speaker"
            ):
                keywords = {
                    k.arg: ast.unparse(k.value) for k in node.keywords if k.arg is not None
                }
                if keywords.keys() & _COLUMNS:
                    creators.setdefault(rel, []).append(keywords)
    assert set(creators) <= _CREATORS
    assert "src/voxint/speakers/auto_enroll.py" in creators
    for rel, calls in creators.items():
        for keywords in calls:
            if keywords.get("is_placeholder") == "False":
                continue
            assert keywords.get("is_placeholder") == "True", rel
            for column in ("source_media_id", "source_label"):
                assert keywords.get(column) not in (None, "None"), (rel, column)


def test_the_derived_rule_is_gone() -> None:
    """``renamed_by_person`` decided "named" from the rename history; the
    stored flag replaced it (a voice renamed back to its "Voice N" read as
    named under it)."""
    for rel, tree in _trees():
        names = {
            node.name
            for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)
        } | {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
        assert "renamed_by_person" not in names, rel
