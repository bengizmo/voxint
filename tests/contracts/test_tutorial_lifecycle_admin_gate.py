"""The guided tour's lifecycle routes are admin-only (#833 P4).

The route characterization golden records the onboarding gate and auth, not the
role, so moving a tour route onto a non-admin router would pass it. The Home card
and the tour's last banner render the Finish and Hide controls for admins only on
the strength of this gate; this contract pins it.
"""

from tests.contracts.test_console2_characterization import _iter_api_routes, _walk_calls
from voxint.api.app import create_app
from voxint.api.routers.deps import _require_admin

_TOUR_ROUTES = {
    "/settings/tutorial/complete",
    "/settings/tutorial/replay",
    "/settings/tutorial/dismiss",
}


def test_tour_lifecycle_routes_are_admin_gated() -> None:
    found: set[str] = set()
    for route in _iter_api_routes(create_app().routes):
        if route.path in _TOUR_ROUTES:
            found.add(route.path)
            calls = list(_walk_calls(route.dependant))
            assert any(c is _require_admin for c in calls), (
                f"{route.path} lost its admin gate (_require_admin)"
            )
    assert found == _TOUR_ROUTES
