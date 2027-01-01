"""Content-negotiated HTML and JSON error responses."""

import pytest
from fastapi import HTTPException, Request
from starlette.testclient import TestClient

from voxint.api.app import create_app
from voxint.api.routers.deps import CSRF_REJECTED_DETAIL
from voxint.config import Settings

SECRET = "sensitive traceback detail"


@pytest.fixture()
def app_client(tmp_path) -> TestClient:  # type: ignore[no-untyped-def]
    app = create_app(settings=Settings(media_root=tmp_path))

    async def http_error(request: Request) -> None:
        status_code = int(request.path_params["status_code"])
        raise HTTPException(status_code=status_code, detail=SECRET)

    async def unhandled_error() -> None:
        raise RuntimeError(SECRET)

    app.add_api_route("/_test/error/{status_code}", http_error)
    app.add_api_route("/_test/unhandled", unhandled_error)
    return TestClient(app, raise_server_exceptions=False)


def _assert_security_headers(response) -> None:  # type: ignore[no-untyped-def]
    assert response.headers["referrer-policy"] == "no-referrer"
    assert response.headers["x-content-type-options"] == "nosniff"


def test_http_exception_404_html(app_client: TestClient) -> None:
    response = app_client.get("/_test/error/404", headers={"accept": "text/html"})

    assert response.status_code == 404
    assert response.headers["content-type"].startswith("text/html")
    assert "Page not found" in response.text
    assert "This page doesn&#39;t exist. The link may be old or mistyped." in response.text


def test_http_exception_404_json(app_client: TestClient) -> None:
    response = app_client.get(
        "/_test/error/404", headers={"accept": "application/json"}
    )

    assert response.status_code == 404
    assert response.json() == {"detail": SECRET}


def test_http_exception_500_html_hides_detail(app_client: TestClient) -> None:
    response = app_client.get("/_test/error/500", headers={"accept": "text/html"})

    assert response.status_code == 500
    assert response.headers["content-type"].startswith("text/html")
    assert "Something went wrong" in response.text
    assert "Voxint ran into an unexpected error." in response.text
    assert SECRET not in response.text


def test_unhandled_exception_html_hides_traceback(app_client: TestClient) -> None:
    response = app_client.get("/_test/unhandled", headers={"accept": "text/html"})

    assert response.status_code == 500
    assert response.headers["content-type"].startswith("text/html")
    assert "Voxint ran into an unexpected error." in response.text
    assert SECRET not in response.text
    assert "Traceback" not in response.text


def test_unhandled_exception_json_hides_traceback(app_client: TestClient) -> None:
    response = app_client.get(
        "/_test/unhandled", headers={"accept": "application/json"}
    )

    assert response.status_code == 500
    assert response.json() == {"detail": "Internal Server Error"}
    assert SECRET not in response.text
    assert "Traceback" not in response.text


@pytest.mark.parametrize(
    ("path", "accept"),
    [
        ("/_test/error/404", "text/html"),
        ("/_test/error/404", "application/json"),
        ("/_test/error/500", "text/html"),
        ("/_test/unhandled", "text/html"),
        ("/_test/unhandled", "application/json"),
    ],
)
def test_security_headers_on_all_error_responses(
    app_client: TestClient, path: str, accept: str
) -> None:
    _assert_security_headers(app_client.get(path, headers={"accept": accept}))


def test_http_exception_500_json_hides_detail(app_client: TestClient) -> None:
    response = app_client.get(
        "/_test/error/500", headers={"accept": "application/json"}
    )

    assert response.status_code == 500
    assert response.json() == {"detail": "Internal Server Error"}
    assert SECRET not in response.text


def test_http_exception_403_html_shows_detail(app_client: TestClient) -> None:
    response = app_client.get("/_test/error/403", headers={"accept": "text/html"})

    assert response.status_code == 403
    assert response.headers["content-type"].startswith("text/html")
    assert "Not allowed" in response.text
    assert SECRET in response.text


def test_http_exception_403_csrf_html_is_plain_json_unchanged(app_client: TestClient) -> None:
    app = app_client.app

    async def csrf_error(request: Request) -> None:
        raise HTTPException(status_code=403, detail="invalid CSRF token")

    async def plugin_csrf_error(request: Request) -> None:
        raise HTTPException(status_code=403, detail="Invalid CSRF token")

    app.add_api_route("/_test/plugin-csrf", plugin_csrf_error)  # type: ignore[union-attr]
    plugin = app_client.get("/_test/plugin-csrf", headers={"accept": "text/html"})
    assert "This page expired" in plugin.text
    assert "Invalid CSRF token" not in plugin.text

    app.add_api_route("/_test/csrf", csrf_error)  # type: ignore[union-attr]
    html = app_client.get("/_test/csrf", headers={"accept": "text/html"})
    assert html.status_code == 403
    assert "This form expired. Go back, reload the page, and try again." in html.text
    assert "invalid CSRF token" not in html.text

    api = app_client.get("/_test/csrf", headers={"accept": "application/json"})
    assert api.json() == {"detail": "invalid CSRF token"}


def test_console_csrf_refusal_gets_the_expired_page(app_client: TestClient) -> None:
    """deps._require_csrf's detail must map to the expired-form page, not "Not allowed"."""
    app = app_client.app

    async def console_csrf_error(request: Request) -> None:
        raise HTTPException(status_code=403, detail=CSRF_REJECTED_DETAIL)

    app.add_api_route("/_test/console-csrf", console_csrf_error)  # type: ignore[union-attr]
    html = app_client.get("/_test/console-csrf", headers={"accept": "text/html"})
    assert html.status_code == 403
    assert "This page expired" in html.text
    assert "Not allowed" not in html.text
    api = app_client.get("/_test/console-csrf", headers={"accept": "application/json"})
    assert api.json() == {"detail": CSRF_REJECTED_DETAIL}


def test_html_error_detail_is_escaped(app_client: TestClient) -> None:
    app = app_client.app

    async def xss_error(request: Request) -> None:
        raise HTTPException(status_code=400, detail='<script>alert("xss")</script>')

    app.add_api_route("/_test/xss", xss_error)  # type: ignore[union-attr]
    response = app_client.get("/_test/xss", headers={"accept": "text/html"})

    assert response.status_code == 400
    assert "<script>" not in response.text
    assert "&lt;script&gt;" in response.text


def test_5xx_headers_not_leaked(app_client: TestClient) -> None:
    app = app_client.app

    async def leaky_500(request: Request) -> None:
        raise HTTPException(
            status_code=500,
            detail="secret",
            headers={"X-Debug": "leak"},
        )

    app.add_api_route("/_test/leaky500", leaky_500)  # type: ignore[union-attr]
    response = app_client.get(
        "/_test/leaky500", headers={"accept": "application/json"}
    )

    assert response.status_code == 500
    assert "X-Debug" not in response.headers


def test_4xx_headers_preserved(app_client: TestClient) -> None:
    app = app_client.app

    async def auth_error(request: Request) -> None:
        raise HTTPException(
            status_code=401,
            detail="unauthorized",
            headers={"WWW-Authenticate": "Bearer"},
        )

    app.add_api_route("/_test/auth", auth_error)  # type: ignore[union-attr]
    response = app_client.get(
        "/_test/auth", headers={"accept": "application/json"}
    )

    assert response.status_code == 401
    assert response.headers["WWW-Authenticate"] == "Bearer"


def test_non_error_status_preserves_empty_body(app_client: TestClient) -> None:
    app = app_client.app

    async def no_content(request: Request) -> None:
        raise HTTPException(
            status_code=204,
            headers={"HX-Redirect": "/setup"},
        )

    app.add_api_route("/_test/nocontent", no_content)  # type: ignore[union-attr]
    response = app_client.get("/_test/nocontent")

    assert response.status_code == 204
    assert response.text == ""
    assert response.headers["HX-Redirect"] == "/setup"


def test_nonexistent_route_returns_html_to_browser(app_client: TestClient) -> None:
    response = app_client.get("/definitely-not-a-route", headers={"accept": "text/html"})

    assert response.status_code == 404
    assert response.headers["content-type"].startswith("text/html")
    assert "Page not found" in response.text
    _assert_security_headers(response)


# ------------------------------------------------------- sign-in page (#872)

_CREDS = ("admin", "right-password")


def _basic_client(tmp_path, install_kind: str | None) -> TestClient:  # type: ignore[no-untyped-def]
    settings = Settings(
        media_root=tmp_path,
        voxint_user=_CREDS[0],
        voxint_password=_CREDS[1],
        voxint_install_kind=install_kind,
    )
    return TestClient(create_app(settings=settings), raise_server_exceptions=False)


@pytest.fixture()
def basic_client(tmp_path) -> TestClient:  # type: ignore[no-untyped-def]
    return _basic_client(tmp_path, "docker")


def _sign_in_page(client: TestClient, auth: tuple[str, str] | None) -> str:
    response = client.get("/review", auth=auth, headers={"accept": "text/html"})
    assert response.status_code == 401
    assert response.headers["content-type"].startswith("text/html")
    assert response.headers["www-authenticate"] == 'Basic realm="voxint-review"'
    _assert_security_headers(response)
    return response.text


@pytest.mark.parametrize("auth", [None, ("admin", "wrong-password")])
def test_browser_sign_in_failure_gets_a_plain_html_page(
    basic_client: TestClient, auth: tuple[str, str] | None
) -> None:
    """A wrong password, or Cancel on the browser's prompt (no credentials),
    shows a page that says where the password came from and how to reset it,
    and keeps the Basic challenge so the browser can prompt again."""
    text = _sign_in_page(basic_client, auth)

    assert "You are not signed in" in text
    assert "invalid credentials" not in text
    assert '{"detail"' not in text


def test_docker_sign_in_page_gives_the_env_steps_with_the_quoting_rule(
    basic_client: TestClient,
) -> None:
    """A Docker install keeps the password in .env, single-quoted by the
    installer: the steps show that shape and the characters it cannot hold."""
    text = _sign_in_page(basic_client, ("admin", "wrong"))

    assert "the one you chose when you installed Voxint" in text
    assert "file named .env in your Voxint folder" in text
    assert "VOXINT_PASSWORD=&#39;your-new-password&#39;" in text
    assert "Keep the quote marks" in text
    assert "end it with a backslash" in text
    assert "docker compose up -d" in text
    assert "state.env" not in text


def test_native_sign_in_page_points_at_state_env_not_docker(tmp_path) -> None:  # type: ignore[no-untyped-def]
    """The macOS install keeps its generated password in state.env and starts
    with the native launcher; Docker steps would not exist there."""
    text = _sign_in_page(_basic_client(tmp_path, "native"), ("admin", "wrong"))

    assert "~/.voxint-native/state.env" in text
    assert "VOXINT_PASSWORD=your-new-password" in text
    assert "without quote marks" in text
    assert "scripts/native/voxint-native.sh up" in text
    assert "docker compose" not in text
    assert ".env file" not in text
    assert "the one you chose when you installed" not in text


@pytest.mark.parametrize("kind", [None, "", "something-new"])
def test_unknown_install_sign_in_page_covers_each_install(
    tmp_path, kind: str | None  # type: ignore[no-untyped-def]
) -> None:
    """With no install marker (running from source), the page does not guess:
    it names where each install keeps the password and says to restart."""
    text = _sign_in_page(_basic_client(tmp_path, kind), ("admin", "wrong"))

    assert "VOXINT_PASSWORD" in text
    assert "the .env file in your Voxint folder" in text
    assert "~/.voxint-native/state.env" in text
    assert "restart Voxint" in text
    assert "docker compose up -d" not in text


@pytest.mark.parametrize("accept", ["application/json", "*/*", None])
def test_api_client_sign_in_failure_keeps_the_json(
    basic_client: TestClient, accept: str | None
) -> None:
    headers = {"accept": accept} if accept else {}
    response = basic_client.get("/review", auth=("admin", "wrong"), headers=headers)

    assert response.status_code == 401
    assert response.json() == {"detail": "invalid credentials"}
    assert response.headers["www-authenticate"] == 'Basic realm="voxint-review"'


def test_other_html_401_is_not_the_sign_in_page(app_client: TestClient) -> None:
    """Only the Basic challenge gets the password advice; another 401 (no
    challenge header) keeps the generic page."""
    response = app_client.get("/_test/error/401", headers={"accept": "text/html"})

    assert response.status_code == 401
    assert "VOXINT_PASSWORD" not in response.text
    assert "Go back" in response.text
