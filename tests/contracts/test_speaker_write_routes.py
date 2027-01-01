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
    """Why the precondition is not where it must be, or None: right after
    the claim check, with only the CSRF check in between, and after a locked
    claim check on every write (a preview reads without the lock; its
    answer is re-checked before it returns, and its confirm locks)."""
    tree = ast.parse(textwrap.dedent(inspect.getsource(route.endpoint)))
    func = tree.body[0]
    assert isinstance(func, ast.FunctionDef)
    body = func.body
    claim = next((i for i, st in enumerate(body) if _calls(st, "verify_claim")), None)
    check = next((i for i, st in enumerate(body) if _calls(st, "_check_rematch_seen")), None)
    if claim is None or check is None:
        return "no verify_claim or no _check_rematch_seen at the top level"
    if check < claim:
        return "_check_rematch_seen runs before the claim check"
    for st in body[claim + 1 : check]:
        if not (isinstance(st, ast.Expr) and len(_calls(st, "_require_csrf")) == 1):
            return f"statement between the claim and the precondition: line {st.lineno}"
    if not any(k in _PREVIEWS for k in _keys(route)):
        [verify] = _calls(body[claim], "verify_claim")
        locked = any(
            kw.arg == "for_update" and isinstance(kw.value, ast.Constant) and kw.value.value is True
            for kw in verify.keywords
        )
        if not locked:
            return "a write checks the precondition without verify_claim(for_update=True)"
    return None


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
