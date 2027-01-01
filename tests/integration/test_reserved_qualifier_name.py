"""No name may end in "(saved voice)" (#846), on any naming path.

The console adds " (saved voice)" to a saved voice's shown name while another
voice in the recording reads the same. A stored name ending that way would
look exactly like the qualifier once the clash ends, so the shared naming path
refuses it everywhere: the voice card and chip, the line popover, the merge
panel's new name, the Speakers page and the CLI. Each says the same thing and
writes nothing.
"""

import uuid

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select
from sqlalchemy.orm import Session, sessionmaker

from tests.integration.test_merge_api import HX, client, media_root  # noqa: F401
from tests.integration.test_review_api import claim_token, seed_run
from tests.integration.test_speakers_name_cli import cli_db  # noqa: F401
from voxint.api.csrf import CSRF_CLAIM, CSRF_ROSTER_CREATE, CSRF_ROSTER_RENAME, mint_csrf_token
from voxint.cli import main
from voxint.db.models import AdjudicationDecision, Speaker, SpeakerNameEvent

_CSRF_KEY = "review-api-test-csrf-key"
REFUSAL = "which Voxint adds on screen to tell two voices with the same name apart"
NAMES = ["Voice 2 (saved voice)", "Ana (Saved Voice)", "  Ana (saved voice)  ", "(saved voice)"]


def _writes(session_factory: sessionmaker[Session]) -> tuple[int, int, int]:
    with session_factory() as s:
        return (
            s.scalar(select(func.count()).select_from(Speaker)) or 0,
            s.scalar(select(func.count()).select_from(AdjudicationDecision)) or 0,
            s.scalar(select(func.count()).select_from(SpeakerNameEvent)) or 0,
        )


def _known(session_factory: sessionmaker[Session]) -> uuid.UUID:
    with session_factory() as s:
        return s.execute(select(Speaker.id)).scalars().one()


def _claim_form(token: str, **fields: str) -> dict[str, str]:
    return {
        "token": token,
        "csrf_token": mint_csrf_token(_CSRF_KEY, CSRF_CLAIM),
        "nonce": uuid.uuid4().hex,
        "rematch_seen": "0",
        **fields,
    }


@pytest.mark.parametrize("name", NAMES)
def test_every_console_route_refuses_the_qualifier(
    client: TestClient,  # noqa: F811
    session_factory: sessionmaker[Session],
    media_root,  # noqa: F811
    name: str,
) -> None:
    with session_factory() as s:
        run = seed_run(s, media_root)
    known = _known(session_factory)
    token = claim_token(client, run)
    before = _writes(session_factory)
    json_headers = {"accept": "application/json"}

    responses = {
        "name-plan": client.get(
            f"/review/{run}/labels/S0/name-plan", params={
                "rematch_seen": 0,
                "token": token,
                "display_name": name,
            }
        ),
        "name": client.post(
            f"/review/{run}/labels/S0/name",
            data=_claim_form(token, display_name=name),
            headers=json_headers,
        ),
        "enroll": client.post(
            f"/review/{run}/labels/S0/enroll",
            data={
                "rematch_seen": 0,
                "token": token,
                "nonce": uuid.uuid4().hex,
                "display_name": name,
            },
            headers=HX,
        ),
        "rename-plan": client.get(
            f"/review/{run}/speakers/{known}/rename-plan",
            params={"rematch_seen": 0, "token": token, "display_name": name},
        ),
        "rename": client.post(
            f"/review/{run}/speakers/{known}/rename",
            data=_claim_form(token, display_name=name),
            headers=json_headers,
        ),
        "merge-preview": client.post(
            f"/review/{run}/merge/preview",
            data={
                "rematch_seen": 0,
                "token": token,
                "labels": ["S0", "S1"],
                "target": "new",
                "new_name": name,
            },
            headers=HX,
        ),
        "merge": client.post(
            f"/review/{run}/merge",
            data={
                "rematch_seen": 0,
                "token": token,
                "nonce": uuid.uuid4().hex,
                "labels": ["S0", "S1"],
                "expected": '{"S0": null, "S1": null}',
                "display_name": name,
            },
            headers=HX,
        ),
    }
    for route, resp in responses.items():
        assert resp.status_code == 400, (route, resp.status_code, resp.text)
        assert REFUSAL in resp.text, (route, resp.text)

    create = client.post(
        "/speakers",
        data={"display_name": name, "csrf_token": mint_csrf_token(_CSRF_KEY, CSRF_ROSTER_CREATE)},
    )
    assert REFUSAL in create.text
    rename = client.post(
        f"/speakers/{known}/rename",
        data={
            "display_name": name,
            "csrf_token": mint_csrf_token(_CSRF_KEY, CSRF_ROSTER_RENAME),
            "nonce": uuid.uuid4().hex,
        },
        headers=json_headers,
    )
    assert rename.status_code == 400 and REFUSAL in rename.text, rename.text
    assert _writes(session_factory) == before


def test_the_cli_refuses_the_qualifier(
    session_factory: sessionmaker[Session],
    media_root,  # noqa: F811
    capsys: pytest.CaptureFixture[str],
) -> None:
    with session_factory() as s:
        run = seed_run(s, media_root)
    before = _writes(session_factory)
    assert main(["speakers", "name", str(run), "S0", "Ana (saved voice)"]) == 2
    assert REFUSAL in capsys.readouterr().out
    assert _writes(session_factory) == before


def test_a_name_that_only_mentions_it_is_fine(
    client: TestClient,  # noqa: F811
    session_factory: sessionmaker[Session],
    media_root,  # noqa: F811
) -> None:
    with session_factory() as s:
        seed_run(s, media_root)
    create = client.post(
        "/speakers",
        data={
            "display_name": "Ana (saved voice) Lee",
            "csrf_token": mint_csrf_token(_CSRF_KEY, CSRF_ROSTER_CREATE),
        },
        follow_redirects=False,
    )
    assert create.status_code == 303
