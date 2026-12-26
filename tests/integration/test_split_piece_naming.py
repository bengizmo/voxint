"""Giving a split piece to an unnamed voice (#872 item 3).

The console names the voice through the shared naming path, then assigns the
piece to the new speaker. No new endpoint: this pins the sequence of existing
ones (split, name-plan, name, relabel with a word range, undo of the relabel)
and what each undo covers.
"""

import uuid

from fastapi.testclient import TestClient
from sqlalchemy.orm import Session, sessionmaker

from tests.integration.test_review_api import _CSRF_KEY, claim_token
from tests.integration.test_shared_naming import _form, client  # noqa: F401
from tests.integration.test_speaker_enrollment import SPACE, unit
from voxint.api.csrf import CSRF_CLAIM, mint_csrf_token
from voxint.db.models import (
    DiarizationTurn,
    MediaItem,
    PipelineRun,
    RunStatus,
    TranscriptSegment,
)

_WORDS = [
    {"start": 0.0, "end": 1.0, "word": "Hello", "confidence": 0.9},
    {"start": 1.5, "end": 4.5, "word": " there", "confidence": 0.9},
    {"start": 5.2, "end": 6.0, "word": " Pearl", "confidence": 0.9},
    {"start": 6.0, "end": 12.5, "word": " saw", "confidence": 0.9},
]
JSON = {"accept": "application/json"}


def _seed(session_factory: sessionmaker[Session]) -> tuple[uuid.UUID, uuid.UUID]:
    """One line given to SPEAKER_00, with SPEAKER_01 talking inside it: a voice
    with no line of its own and no name."""
    with session_factory() as s:
        media = MediaItem(source_path=f"incoming/{uuid.uuid4()}.wav")
        s.add(media)
        s.flush()
        run = PipelineRun(media_item_id=media.id, status=RunStatus.COMPLETED.value)
        s.add(run)
        s.flush()
        seg = TranscriptSegment(
            pipeline_run_id=run.id, segment_index=0, start_seconds=0.0, end_seconds=13.0,
            raw_text="Hello there Pearl saw", diarization_label="SPEAKER_00", words=_WORDS,
        )
        s.add(seg)
        # Each voice has enough embedded speech to be named.
        for index, (label, start, end) in enumerate(
            [("SPEAKER_00", 0.0, 5.0), ("SPEAKER_01", 5.0, 13.0)]
        ):
            s.add(DiarizationTurn(
                pipeline_run_id=run.id, turn_index=index, start_seconds=start,
                end_seconds=end, label=label, embedding=unit(index), embedding_space=SPACE,
            ))
        s.commit()
        return run.id, seg.id


def test_name_an_unnamed_voice_then_give_it_the_piece(
    client: TestClient,  # noqa: F811
    session_factory: sessionmaker[Session],
) -> None:
    run, seg = _seed(session_factory)
    token = claim_token(client, run)
    split = client.post(
        f"/review/{run}/segments/{seg}/split", data={"token": token, "word_index": 2}
    )
    assert split.status_code == 200
    piece = split.json()["segments"][1]
    assert (piece["wordStart"], piece["wordEnd"]) == (2, 4)

    # The voice is unnamed: no speaker to give the piece to yet.
    labels = client.get(f"/review/{run}/labels", params={"token": token}, headers=JSON)
    voice = next(ls for ls in labels.json()["labels"] if ls["label"] == "SPEAKER_01")
    assert voice["resolution"] == "unresolved" and voice["speakerId"] is None

    # Step 1, the shared naming path: a fresh name needs no confirm step.
    plan = client.get(
        f"/review/{run}/labels/SPEAKER_01/name-plan",
        params={"token": token, "display_name": "Bob"},
    )
    assert plan.status_code == 200 and plan.json()["needsConfirmation"] is False
    named = client.post(
        f"/review/{run}/labels/SPEAKER_01/name",
        data=_form(token, display_name="Bob"),
        headers=JSON,
    )
    assert named.status_code == 200, named.text
    assert named.json()["undo"]["kind"] == "enroll"
    bob = next(ls for ls in named.json()["labels"] if ls["label"] == "SPEAKER_01")
    assert bob["speakerName"] == "Bob" and bob["speakerId"] is not None
    # Naming the voice alone leaves the piece following its line.
    still = next(s for s in named.json()["segments"] if s["wordStart"] == 2)
    assert still["wordRangeSpeakerId"] is None

    # Step 2: the piece goes to the new speaker.
    given = client.post(
        f"/review/{run}/segments/{seg}/relabel",
        data={
            "token": token, "nonce": uuid.uuid4().hex, "action": "assign",
            "speaker_id": bob["speakerId"], "start_word_index": "2", "end_word_index": "4",
        },
        headers=JSON,
    )
    assert given.status_code == 200
    body = given.json()
    after = next(s for s in body["segments"] if s["wordStart"] == 2)
    assert after["speaker"] == "Bob" and after["wordRangeSpeakerId"] == bob["speakerId"]

    # The toast left on screen is the piece's: undoing it takes the piece back
    # to the line's speaker, and Bob keeps his name.
    assert body["undo"]["kind"] == "relabel"
    undone = client.post(
        f"/review/{run}/undo/relabel",
        data={
            "token": token, "csrf_token": mint_csrf_token(_CSRF_KEY, CSRF_CLAIM),
            "decision_id": body["undo"]["decisionId"],
            "nonce": f"undo:{body['undo']['decisionId']}",
        },
        headers=JSON,
    )
    assert undone.status_code == 200, undone.text
    back = next(s for s in undone.json()["segments"] if s["wordStart"] == 2)
    assert back["wordRangeSpeakerId"] is None
    kept = next(ls for ls in undone.json()["labels"] if ls["label"] == "SPEAKER_01")
    assert kept["speakerName"] == "Bob"


def test_naming_a_voice_with_too_little_speech_says_what_to_do(
    client: TestClient,  # noqa: F811
    session_factory: sessionmaker[Session],
) -> None:
    # A voice inside another speaker's line often has only short turns, which
    # give no usable voice sample. The console's refusal says so plainly and
    # names the way out, never the raw label (review M2).
    run, _seg = _seed(session_factory)
    with session_factory() as s:
        s.query(DiarizationTurn).filter_by(pipeline_run_id=run, label="SPEAKER_01").update(
            {"embedding": None, "embedding_space": None, "skip_reason": "too_short"}
        )
        s.commit()
    token = claim_token(client, run)
    resp = client.post(
        f"/review/{run}/labels/SPEAKER_01/name",
        data=_form(token, display_name="Bob"),
        headers=JSON,
    )
    assert resp.status_code == 400
    assert resp.json()["detail"] == (
        "This voice has too little clear speech to save as a new person. "
        "Choose someone already named instead."
    )
