"""In-recording "same voice?" suggestions through the labels response (slice 9).

The slice-3 gap: auto-enrollment leaves a label unresolved when it sounds
like a voice it saved earlier in the same pass (cosine 0.60 to 0.69), and
cross-recording match candidates never include the recording's own voices,
so its card had no one to offer. The pair inside the recording covers it.
"""

import uuid

import numpy as np
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session, sessionmaker

from tests.integration.test_auto_enroll import _add_turns, _make_run, _unit
from tests.integration.test_voice_name_clash import client  # noqa: F401
from voxint.adjudication.ledger import record_decision
from voxint.db.models import Decision
from voxint.speakers.auto_enroll import auto_enroll_run
from voxint.speakers.matching import MatchingGates

GATES = MatchingGates()


def _mix(a: int, b: int, weight: float) -> list[float]:
    vec = np.asarray(_unit(a)) + weight * np.asarray(_unit(b))
    return [float(x) for x in vec / np.linalg.norm(vec)]


# Cosine 0.67 with unit(0): too far to link to a same-pass voice, close
# enough to be offered as the same voice.
NEAR = _mix(0, 1, 1.1)


def _labels(api: TestClient, run: uuid.UUID) -> dict[str, dict | None]:
    body = api.get(f"/review/{run}/labels").json()
    return {s["label"]: s["sameVoiceAs"] for s in body["labels"]}


def _over_split_run(session_factory: sessionmaker[Session]) -> uuid.UUID:
    """One person split into S0 and SPEAKER_01; auto-enrollment saves SPEAKER_00 as a voice
    and leaves SPEAKER_01 unresolved beside it."""
    with session_factory() as s:
        run = _make_run(s)
        _add_turns(s, run, "SPEAKER_00", vector=_unit(0), count=6)
        _add_turns(s, run, "SPEAKER_01", vector=NEAR, start_index=10)
        s.commit()
        auto_enroll_run(s, run, GATES)
        s.commit()
        return run


def test_an_over_split_voice_is_offered_the_voice_saved_beside_it(
    session_factory: sessionmaker[Session], client: TestClient  # noqa: F811
) -> None:
    run = _over_split_run(session_factory)
    same = _labels(client, run)
    assert same["SPEAKER_00"] is None
    offer = same["SPEAKER_01"]
    assert offer is not None
    assert offer["label"] == "SPEAKER_00"
    assert offer["speakerId"] is not None
    assert offer["displayName"] == "Voice 1"
    assert abs(offer["similarity"] - 0.673) < 0.01

    # Giving SPEAKER_01 to that voice settles it: the offer goes.
    with session_factory() as s:
        record_decision(
            s, pipeline_run_id=run, diarization_label="SPEAKER_01", decision=Decision.ASSIGN,
            operator="ben", idempotency_key=f"k-{uuid.uuid4()}",
            speaker_id=uuid.UUID(offer["speakerId"]),
        )
        s.commit()
    assert _labels(client, run) == {"SPEAKER_00": None, "SPEAKER_01": None}


def test_not_a_person_is_never_offered(
    session_factory: sessionmaker[Session], client: TestClient  # noqa: F811
) -> None:
    run = _over_split_run(session_factory)
    with session_factory() as s:
        record_decision(
            s, pipeline_run_id=run, diarization_label="SPEAKER_00", decision=Decision.EXCLUDE,
            operator="ben", idempotency_key=f"k-{uuid.uuid4()}",
        )
        s.commit()
    assert _labels(client, run)["SPEAKER_01"] is None


def test_the_editor_page_carries_the_offer_too(
    session_factory: sessionmaker[Session], client: TestClient  # noqa: F811
) -> None:
    import json

    from tests.integration.test_voice_name_clash import _media

    run = _over_split_run(session_factory)
    html = client.get(f"/media/{_media(session_factory, run)}/editor").text
    anchor = html.find('data-island="media-editor"')
    start = html.find("data-props='", anchor) + len("data-props='")
    props = json.loads(html[start : html.find("'", start)])
    same = {st["label"]: st["sameVoiceAs"] for st in props["labelStates"]}
    assert same["SPEAKER_00"] is None
    assert same["SPEAKER_01"] is not None and same["SPEAKER_01"]["label"] == "SPEAKER_00"


def test_an_archived_partner_offers_no_one_to_give_it_to(
    session_factory: sessionmaker[Session], client: TestClient  # noqa: F811
) -> None:
    from voxint.speakers.roster import archive_speaker

    run = _over_split_run(session_factory)
    speaker = _labels(client, run)["SPEAKER_01"]["speakerId"]  # type: ignore[index]
    with session_factory() as s:
        archive_speaker(s, uuid.UUID(speaker))
        s.commit()
    offer = _labels(client, run)["SPEAKER_01"]
    assert offer is not None and offer["label"] == "SPEAKER_00"
    assert offer["speakerId"] is None
