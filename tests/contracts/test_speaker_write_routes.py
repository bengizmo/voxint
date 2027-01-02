"""Contract: every claim-gated route says whether it is a speaker write (#935).

A speaker write changes who a voice or a line is, so it must carry
``rematch_seen`` and is refused when a re-match moved the run's labels since
the editor last looked. A new claim-gated route that forgets to say which it
is would silently skip that check, so this walks the app and fails on any
route whose endpoint takes the claim without an ``x-voxint-speaker-write``
marker. The pinned set is the second check: a route moving between the two
classes is a reviewed change, not a side effect.
"""

from __future__ import annotations

import ast
import inspect
import textwrap
from typing import Any

import pytest
from fastapi.routing import APIRoute

from tests.contracts.test_route_inventory import _iter_api_routes
from voxint.api.app import create_app
from voxint.api.routers.speaker_writes import SPEAKER_WRITE_KEY

# Any of these in an endpoint's source means it checks a review claim.
_CLAIM_GATES = (
    "verify_claim(",
    "_verify_annotation_claim(",
    "refresh_run_claim(",
    "release_run(",
)

SPEAKER_WRITES = {
    ("POST", "/review/{run_id}/labels/{label}/decision"),
    ("GET", "/review/{run_id}/labels/{label}/name-plan"),
    ("POST", "/review/{run_id}/labels/{label}/name"),
    ("GET", "/review/{run_id}/speakers/{speaker_id}/rename-plan"),
    ("POST", "/review/{run_id}/speakers/{speaker_id}/rename"),
    ("POST", "/review/{run_id}/labels/{label}/enroll"),
    ("POST", "/review/{run_id}/labels/{label}/clear"),
    ("POST", "/review/{run_id}/merge/preview"),
    ("POST", "/review/{run_id}/merge"),
    ("POST", "/review/{run_id}/segments/{segment_id}/relabel"),
    ("POST", "/review/{run_id}/segments/{segment_id}/verify"),
    # A piece's verify confirms its speaker, as the line's does (slice 3).
    ("POST", "/review/{run_id}/segments/{segment_id}/pieces/{word_start}/verify"),
}


# Speaker routes that only read: the plans and the merge preview.
_PREVIEWS = {
    ("GET", "/review/{run_id}/labels/{label}/name-plan"),
    ("GET", "/review/{run_id}/speakers/{speaker_id}/rename-plan"),
    ("POST", "/review/{run_id}/merge/preview"),
}


def _keys(route: APIRoute) -> list[tuple[str, str]]:
    return [(m, route.path) for m in sorted(route.methods) if m != "HEAD"]


def _claim_gated(route: APIRoute) -> bool:
    source = inspect.getsource(route.endpoint)
    return any(gate in source for gate in _CLAIM_GATES)


def _marker(route: APIRoute) -> object:
    return (route.openapi_extra or {}).get(SPEAKER_WRITE_KEY)


def test_every_claim_gated_route_is_classified() -> None:
    routes = _iter_api_routes(create_app().routes)
    gated = [r for r in routes if _claim_gated(r)]
    assert gated, "found no claim-gated routes: the gate names changed"
    unmarked = sorted(k for r in gated if not isinstance(_marker(r), bool) for k in _keys(r))
    assert not unmarked, (
        "claim-gated routes without openapi_extra=SPEAKER_WRITE or NOT_SPEAKER_WRITE "
        f"(voxint.api.routers.speaker_writes): {unmarked}"
    )


def test_speaker_writes_are_the_pinned_set() -> None:
    routes = _iter_api_routes(create_app().routes)
    marked = {k for r in routes if _marker(r) is True for k in _keys(r)}
    assert marked == SPEAKER_WRITES


def test_every_speaker_write_checks_rematch_seen() -> None:
    routes = _iter_api_routes(create_app().routes)
    missing = sorted(
        k
        for r in routes
        if _marker(r) is True
        and (
            "rematch_seen" not in inspect.signature(r.endpoint).parameters
            or "_check_rematch_seen(" not in inspect.getsource(r.endpoint)
        )
        for k in _keys(r)
    )
    assert not missing, f"speaker writes that skip the rematch_seen check: {missing}"


def _calls(node: ast.AST, name: str) -> list[ast.Call]:
    return [
        n
        for n in ast.walk(node)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id == name
    ]


def _precondition_misplaced(route: APIRoute) -> str | None:
    return _misplacement(
        inspect.getsource(route.endpoint),
        preview=any(k in _PREVIEWS for k in _keys(route)),
    )


def _is_verify_only(st: ast.stmt) -> bool:
    """``verify_claim(...)`` alone, or ``run = verify_claim(...)`` into one
    plain name, with no call hidden in its arguments."""
    if isinstance(st, ast.Expr) or (
        isinstance(st, ast.Assign)
        and len(st.targets) == 1
        and isinstance(st.targets[0], ast.Name)
    ):
        value = st.value
    else:
        return False
    return _bare_call(value, "verify_claim")


def _bare_call(node: ast.expr, name: str) -> bool:
    """``name(...)`` whose arguments are plain values: no call hides inside."""
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == name
        and not any(
            isinstance(inner, ast.Call)
            for arg in [*node.args, *(kw.value for kw in node.keywords)]
            for inner in ast.walk(arg)
        )
    )


def _is_plain_call(st: ast.stmt, name: str) -> bool:
    """The statement ``name(...)`` alone."""
    return isinstance(st, ast.Expr) and _bare_call(st.value, name)


def _is_precondition(st: ast.stmt) -> bool:
    """Exactly ``if (refused := _check_rematch_seen(...)) is not None:
    return refused``, with no else."""
    if not (isinstance(st, ast.If) and not st.orelse and len(st.body) == 1):
        return False
    test, [ret] = st.test, st.body
    return (
        isinstance(test, ast.Compare)
        and isinstance(test.left, ast.NamedExpr)
        and _bare_call(test.left.value, "_check_rematch_seen")
        and len(test.ops) == 1
        and isinstance(test.ops[0], ast.IsNot)
        and isinstance(test.comparators[0], ast.Constant)
        and test.comparators[0].value is None
        and isinstance(ret, ast.Return)
        and isinstance(ret.value, ast.Name)
        and ret.value.id == test.left.target.id
    )


def _misplacement(source: str, *, preview: bool) -> str | None:
    """Why the precondition is not where it must be, or None. In execution
    order: the claim check is a ``try`` that runs ``verify_claim`` and
    nothing else (its handlers only raise), then at most the CSRF check,
    then ``_check_rematch_seen``. A write's claim check takes the lock (a
    preview reads without it; its answer is re-checked before it returns,
    and its confirm locks)."""
    tree = ast.parse(textwrap.dedent(source))
    func = tree.body[0]
    assert isinstance(func, ast.FunctionDef)
    body = func.body
    claim = next((i for i, st in enumerate(body) if _calls(st, "verify_claim")), None)
    check = next((i for i, st in enumerate(body) if _calls(st, "_check_rematch_seen")), None)
    if claim is None or check is None:
        return "no verify_claim or no _check_rematch_seen at the top level"
    if check < claim:
        return "_check_rematch_seen runs before the claim check"
    block = body[claim]
    if not (
        isinstance(block, ast.Try)
        and len(block.body) == 1
        and _is_verify_only(block.body[0])
        and not block.orelse
        and not block.finalbody
        and all(
            all(isinstance(st, ast.Raise) for st in handler.body) for handler in block.handlers
        )
    ):
        return f"the claim check does more than verify_claim: line {block.lineno}"
    for st in body[claim + 1 : check]:
        if not _is_plain_call(st, "_require_csrf"):
            return f"statement between the claim and the precondition: line {st.lineno}"
    if not _is_precondition(body[check]):
        return f"the precondition is not the standalone refusal: line {body[check].lineno}"
    if not preview:
        [verify] = _calls(block, "verify_claim")
        locked = any(
            kw.arg == "for_update" and isinstance(kw.value, ast.Constant) and kw.value.value is True
            for kw in verify.keywords
        )
        if not locked:
            return "a write checks the precondition without verify_claim(for_update=True)"
    return None


_GOOD = """
def route(session, run_id, token, rematch_seen):
    try:
        run = verify_claim(session, run_id, token, for_update=True)
    except ClaimMismatchError as exc:
        raise _claim_conflict(exc) from exc
    _require_csrf(request, CSRF_CLAIM, csrf_token)
    if (refused := _check_rematch_seen(request, session, run, rematch_seen)) is not None:
        return refused
    record_decision(session)
"""


@pytest.mark.parametrize(
    ("source", "why"),
    [
        (_GOOD, None),
        (
            _GOOD.replace(
                "for_update=True)\n", "for_update=True)\n        record_decision(session)\n"
            ),
            "the claim check does more than verify_claim",
        ),
        (
            _GOOD.replace(
                "        raise _claim_conflict(exc) from exc\n",
                "        record_decision(session)\n        raise _claim_conflict(exc) from exc\n",
            ),
            "the claim check does more than verify_claim",
        ),
        (
            _GOOD.replace("    _require_csrf(", "    record_decision(session)\n    _require_csrf("),
            "statement between the claim and the precondition",
        ),
        (_GOOD.replace(", for_update=True", ""), "without verify_claim(for_update=True)"),
        (
            _GOOD.replace(
                "verify_claim(session, run_id, token,",
                "verify_claim(session, run_id, record_decision(session),",
            ),
            "the claim check does more than verify_claim",
        ),
        (
            _GOOD.replace(
                "        run = verify_claim(", "        run.cache[record(session)] = verify_claim("
            ),
            "the claim check does more than verify_claim",
        ),
        (
            _GOOD.replace("        run = verify_claim(", "        run = other = verify_claim("),
            "the claim check does more than verify_claim",
        ),
        (
            _GOOD.replace(
                "    _require_csrf(request, CSRF_CLAIM, csrf_token)",
                "    _require_csrf(request, CSRF_CLAIM, record_decision(session))",
            ),
            "statement between the claim and the precondition",
        ),
        (
            _GOOD.replace(
                "    _require_csrf(request, CSRF_CLAIM, csrf_token)",
                "    _require_csrf(request, CSRF_CLAIM, csrf_token) or record_decision(session)",
            ),
            "statement between the claim and the precondition",
        ),
        (
            _GOOD.replace(
                "_check_rematch_seen(request, session, run, rematch_seen)",
                "_check_rematch_seen(request, session, run, record_decision(session))",
            ),
            "not the standalone refusal",
        ),
        (
            _GOOD.replace(
                "        return refused\n",
                "        return refused\n    else:\n        record_decision(session)\n",
            ),
            "not the standalone refusal",
        ),
        (
            _GOOD.replace(
                "        return refused\n",
                "        record_decision(session)\n        return refused\n",
            ),
            "not the standalone refusal",
        ),
    ],
)
def test_the_gate_reads_execution_order(source: str, why: str | None) -> None:
    result = _misplacement(source, preview=False)
    if why is None:
        assert result is None
    else:
        assert result is not None and why in result


def test_every_preview_is_rechecked_before_it_answers() -> None:
    routes = _iter_api_routes(create_app().routes)
    unchecked = sorted(
        k
        for r in routes
        if any(k in _PREVIEWS for k in _keys(r))
        and "_rematched_since(" not in inspect.getsource(r.endpoint)
        for k in _keys(r)
    )
    assert not unchecked, unchecked


def test_the_precondition_runs_right_after_the_claim_check() -> None:
    routes = _iter_api_routes(create_app().routes)
    problems = sorted(
        (k, why)
        for r in routes
        if _marker(r) is True and (why := _precondition_misplaced(r)) is not None
        for k in _keys(r)
    )
    assert not problems, problems


# What writes a run's match state: the rows a re-match replaces. An undo
# route that wrote them would be restoring a snapshot a re-match may have
# moved past, so it would have to be a speaker write (#935 slice 2 audit).
# Undo routes revoke ledger rows and archive or delete roster rows; the
# next tick re-derives the match state from there.
_MATCH_WRITERS = (
    "replace_run_match_candidates",
    "refresh_run_matches",
    "MatchCandidate",
    "SpeakerAssignment",
    "match_candidates",
    "speaker_assignments",
)


def _undo_implementations() -> list[Any]:
    from voxint.adjudication import naming, split_join, undo, word_marks

    return [
        undo,
        naming.undo_naming,
        split_join.undo_join,
        word_marks.undo_word_mark,
    ]


def test_no_undo_route_restores_match_state() -> None:
    undo_routes = [
        route
        for route in _iter_api_routes(create_app().routes)
        if "/undo" in route.path and "POST" in route.methods
    ]
    assert len(undo_routes) >= 9, [r.path for r in undo_routes]
    sources = {r.path: inspect.getsource(r.endpoint) for r in undo_routes}
    for impl in _undo_implementations():
        sources[impl.__name__] = inspect.getsource(impl)
    offenders = {
        where: [name for name in _MATCH_WRITERS if name in source]
        for where, source in sources.items()
    }
    assert {k: v for k, v in offenders.items() if v} == {}
