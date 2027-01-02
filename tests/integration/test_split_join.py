"""Joining a split line back, and the review state around a split (issue #833).

Real Postgres (migrated). Covers the join route (``POST /review/{run}/undo/split``):
it tombstones the cut instead of deleting it, restores the line's text and
speaker exactly, resets the pieces' own speakers so no later split (same word or
a different one) revives them, refuses a stale revision with a 409 and writes
nothing, and replays idempotently. Also: a new split clears the line's verified
mark, the counter never counts pieces twice, a split nonce never re-cuts a joined
line, and clean-up marks and highlights survive split and join unchanged.
"""

import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from httpx import Response
from sqlalchemy import func, select, text
from sqlalchemy.exc import DBAPIError
from sqlalchemy.orm import Session, sessionmaker

from tests.integration.conftest import seed_onboarded
from voxint.adjudication.annotations import (
    CaptureEndpoint,
    CapturePayload,
    annotations_for_run,
    capture_annotation,
    load_covered_segments,
    resolve_annotation_spans,
    stored_anchor_from_row,
)
from voxint.adjudication.transcript import TranscriptText, attributed_transcript
from voxint.api.app import create_app
from voxint.api.csrf import CSRF_CLAIM, mint_csrf_token
from voxint.config import Settings
from voxint.db.models import (
    AdjudicationDecision,
    MediaItem,
    PipelineRun,
    RunStatus,
    SegmentSplitBoundary,
    Speaker,
    TranscriptSegment,
)

CREDS = ("reviewer", "s3cret")
_CSRF_KEY = "split-join-test-csrf-key"

_WORDS = [
    {"start": 0.0, "end": 0.4, "word": "Hello"},
    {"start": 0.5, "end": 0.9, "word": " there"},
    {"start": 1.0, "end": 1.4, "word": " big"},
    {"start": 1.5, "end": 1.9, "word": " world"},
]
_RAW = "Hello there big world"


@pytest.fixture()
def client(session_factory: sessionmaker[Session], tmp_path: Path) -> TestClient:
    settings = Settings(
        voxint_user=CREDS[0],
        voxint_password=CREDS[1],
        media_root=tmp_path,
        review_claim_ttl_seconds=600,
        csrf_secret=_CSRF_KEY,
    )
    test_client = TestClient(create_app(settings=settings, session_factory=session_factory))
    test_client.auth = CREDS
    seed_onboarded(session_factory)
    return test_client


def _seed(session_factory: sessionmaker[Session]) -> tuple[uuid.UUID, uuid.UUID, uuid.UUID]:
    """A run with one splittable four-word line plus a spare roster speaker."""
    with session_factory() as session:
        media = MediaItem(source_path=f"incoming/{uuid.uuid4()}.wav")
        session.add(media)
        session.flush()
        run = PipelineRun(media_item_id=media.id, status=RunStatus.COMPLETED.value)
        session.add(run)
        session.flush()
        seg = TranscriptSegment(
            pipeline_run_id=run.id,
            segment_index=0,
            start_seconds=0.0,
            end_seconds=2.0,
            raw_text=_RAW,
            diarization_label="S0",
            words=_WORDS,
        )
        other = Speaker(display_name="Other Person")
        session.add_all([seg, other])
        session.commit()
        return run.id, seg.id, other.id


def _claim(client: TestClient, run_id: uuid.UUID) -> str:
    resp = client.post(
        f"/review/{run_id}/claim",
        data={"csrf_token": mint_csrf_token(_CSRF_KEY, CSRF_CLAIM)},
        follow_redirects=False,
    )
    assert resp.status_code == 303
    return resp.headers["location"].split("token=")[1].split("&")[0]


def _split(
    client: TestClient, run_id: uuid.UUID, seg_id: uuid.UUID, token: str, at: int,
    *, nonce: str | None = None,
) -> dict[str, Any]:
    data: dict[str, Any] = {"token": token, "word_index": at}
    if nonce is not None:
        data["nonce"] = nonce
    resp = client.post(f"/review/{run_id}/segments/{seg_id}/split", data=data)
    assert resp.status_code == 200, resp.text
    return resp.json()  # type: ignore[no-any-return]


def _join(
    client: TestClient, run_id: uuid.UUID, seg_id: uuid.UUID, token: str, revision: str,
    *, nonce: str | None = None, csrf: bool = True,
) -> Response:
    data = {
        "token": token,
        "segment_id": str(seg_id),
        "revision": revision,
        "pieces_token": _pieces_token(client, run_id, seg_id) or "stale-pieces-token",
        "nonce": nonce or f"join:{revision}",
    }
    if csrf:
        data["csrf_token"] = mint_csrf_token(_CSRF_KEY, CSRF_CLAIM)
    return client.post(f"/review/{run_id}/undo/split", data=data)


def _assign_piece(
    client: TestClient, run_id: uuid.UUID, seg_id: uuid.UUID, token: str,
    speaker_id: uuid.UUID, start: int, end: int,
) -> dict[str, Any]:
    resp = client.post(
        f"/review/{run_id}/segments/{seg_id}/relabel",
        data={
            "rematch_seen": 0,
            "token": token,
            "nonce": uuid.uuid4().hex,
            "action": "assign",
            "speaker_id": str(speaker_id),
            "start_word_index": str(start),
            "end_word_index": str(end),
        },
        headers={"Accept": "application/json"},
    )
    assert resp.status_code == 200, resp.text
    return resp.json()  # type: ignore[no-any-return]


def _pieces_token(client: TestClient, run_id: uuid.UUID, seg_id: uuid.UUID) -> str | None:
    """The line's pieces token as the editor shows it (slice 3), or None."""
    resp = client.get(f"/review/{run_id}/labels", headers={"Accept": "application/json"})
    assert resp.status_code == 200, resp.text
    return next(
        (
            s["piecesToken"] for s in resp.json()["segments"]
            if s["sourceSegmentId"] == str(seg_id) and s.get("piecesToken")
        ),
        None,
    )


def _verify_data(
    client: TestClient, run_id: uuid.UUID, seg_id: uuid.UUID, token: str, verified: bool = True
) -> dict[str, Any]:
    data: dict[str, Any] = {
        "rematch_seen": 0, "token": token, "verified": "true" if verified else "false",
    }
    if (pieces := _pieces_token(client, run_id, seg_id)) is not None:
        data["pieces_token"] = pieces
    return data


def _verify(client: TestClient, run_id: uuid.UUID, seg_id: uuid.UUID, token: str) -> None:
    resp = client.post(
        f"/review/{run_id}/segments/{seg_id}/verify",
        data=_verify_data(client, run_id, seg_id, token),
    )
    assert resp.status_code == 200, resp.text


def _lines(client: TestClient, run_id: uuid.UUID) -> list[dict[str, Any]]:
    resp = client.get(f"/review/{run_id}/labels", headers={"Accept": "application/json"})
    assert resp.status_code == 200, resp.text
    return resp.json()["segments"]  # type: ignore[no-any-return]


def _cuts(session_factory: sessionmaker[Session], seg_id: uuid.UUID) -> list[SegmentSplitBoundary]:
    with session_factory() as session:
        return list(
            session.execute(
                select(SegmentSplitBoundary)
                .where(SegmentSplitBoundary.parent_segment_id == seg_id)
                .order_by(SegmentSplitBoundary.created_at, SegmentSplitBoundary.id)
            ).scalars()
        )


# --------------------------------------------------------------------------- #
# split: plain-words fields, undo payload, verification
# --------------------------------------------------------------------------- #


def test_split_returns_undo_and_plain_piece_fields(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    run_id, seg_id, _ = _seed(session_factory)
    token = _claim(client, run_id)
    body = _split(client, run_id, seg_id, token, 2)
    undo = body["undo"]
    assert undo["kind"] == "split" and undo["segmentId"] == str(seg_id)
    pieces = body["segments"]
    assert [p["text"] for p in pieces] == ["Hello there", "big world"]
    # Each piece names the voice it follows and carries the line's revision.
    assert [p["lineSpeaker"] for p in pieces] == ["S0", "S0"]
    assert {p["splitRevision"] for p in pieces} == {undo["revision"]}
    # A replayed split writes nothing new, so it offers no second undo.
    assert "undo" not in _split(client, run_id, seg_id, token, 2)


def test_whole_line_has_no_piece_fields(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    run_id, _, _ = _seed(session_factory)
    [line] = _lines(client, run_id)
    assert line["lineSpeaker"] is None and line["splitRevision"] is None


def test_new_split_clears_verified_and_counter_counts_the_line_once(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    run_id, seg_id, _ = _seed(session_factory)
    token = _claim(client, run_id)
    _verify(client, run_id, seg_id, token)
    body = _split(client, run_id, seg_id, token, 2)
    assert [p["verified"] for p in body["segments"]] == [False, False]
    assert body["progress"] == {"verified": 0, "total": 1}
    _verify(client, run_id, seg_id, token)
    lines = _lines(client, run_id)
    assert [p["verified"] for p in lines] == [True, True]
    # Two pieces, one line: the counter never counts a piece on its own.
    resp = client.post(
        f"/review/{run_id}/segments/{seg_id}/verify",
        data=_verify_data(client, run_id, seg_id, token),
    )
    assert resp.json()["progress"] == {"verified": 1, "total": 1}
    # Replaying the same split is not a new split, so it keeps the mark.
    assert _split(client, run_id, seg_id, token, 2)["progress"] == {"verified": 1, "total": 1}


def test_editing_a_split_line_is_refused_in_plain_words(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    run_id, seg_id, _ = _seed(session_factory)
    token = _claim(client, run_id)
    _split(client, run_id, seg_id, token, 2)
    resp = client.post(
        f"/review/{run_id}/segments/{seg_id}/text", data={"token": token, "text": "Hi"}
    )
    assert resp.status_code == 409
    assert resp.json()["detail"] == (
        "This line is split, so its words can't be edited. Join it back into one "
        "line, edit it, then split it again."
    )


def test_second_distinct_cut_is_refused_in_plain_words(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    run_id, seg_id, _ = _seed(session_factory)
    token = _claim(client, run_id)
    _split(client, run_id, seg_id, token, 2)
    resp = client.post(
        f"/review/{run_id}/segments/{seg_id}/split", data={"token": token, "word_index": 1}
    )
    assert resp.status_code == 409
    assert "Join it back into one line first" in resp.json()["detail"]


# --------------------------------------------------------------------------- #
# join: tombstone, exact restore, resets
# --------------------------------------------------------------------------- #


def test_join_restores_the_line_and_keeps_the_cut_as_history(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    run_id, seg_id, _ = _seed(session_factory)
    token = _claim(client, run_id)
    before = _lines(client, run_id)
    revision = _split(client, run_id, seg_id, token, 2)["undo"]["revision"]
    resp = _join(client, run_id, seg_id, token, revision)
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert "labels" in body  # the label-states shape every undo returns
    assert body["joined"] is True
    assert body["segments"] == before  # text, speaker and every field restored
    [cut] = _cuts(session_factory, seg_id)
    assert cut.word_index == 2 and cut.joined_at is not None
    assert cut.joined_by == CREDS[0] and cut.join_key == f"join:{revision}"


def test_join_clears_verified_even_when_no_piece_had_its_own_speaker(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    # Slice 3 (Ben, 2026-12-31): a join always clears the verified state of
    # the pieces it changes. This replaces slice 2's rule that a join with no
    # voice moved kept the line's mark.
    run_id, seg_id, _ = _seed(session_factory)
    token = _claim(client, run_id)
    revision = _split(client, run_id, seg_id, token, 2)["undo"]["revision"]
    _verify(client, run_id, seg_id, token)
    body = _join(client, run_id, seg_id, token, revision).json()
    assert [s["verified"] for s in body["segments"]] == [False]
    assert body["progress"] == {"verified": 0, "total": 1}


def test_join_resets_piece_speakers_and_clears_verified(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    run_id, seg_id, other = _seed(session_factory)
    token = _claim(client, run_id)
    _split(client, run_id, seg_id, token, 2)
    pieces = _assign_piece(client, run_id, seg_id, token, other, 2, 4)["segments"]
    assert [p["speaker"] for p in pieces] == ["S0", "Other Person"]
    assert pieces[1]["lineSpeaker"] == "S0"
    _verify(client, run_id, seg_id, token)
    body = _join(client, run_id, seg_id, token, pieces[0]["splitRevision"]).json()
    [line] = body["segments"]
    assert line["text"] == _RAW and line["speaker"] == "S0"
    assert line["verified"] is False  # a word's speaker changed back
    with session_factory() as session:
        resets = list(
            session.execute(
                select(AdjudicationDecision).where(
                    AdjudicationDecision.transcript_segment_id == seg_id,
                    AdjudicationDecision.decision == "inherit",
                )
            ).scalars()
        )
    assert [(r.start_word_index, r.end_word_index) for r in resets] == [(2, 4)]


def test_undo_then_identical_resplit_does_not_revive_piece_speaker(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    run_id, seg_id, other = _seed(session_factory)
    token = _claim(client, run_id)
    _split(client, run_id, seg_id, token, 2)
    pieces = _assign_piece(client, run_id, seg_id, token, other, 2, 4)["segments"]
    assert _join(client, run_id, seg_id, token, pieces[0]["splitRevision"]).status_code == 200
    again = _split(client, run_id, seg_id, token, 2)["segments"]
    assert [p["speaker"] for p in again] == ["S0", "S0"]
    assert [p["wordRangeSpeakerId"] for p in again] == [None, None]
    # A new cut row, not the joined one revived.
    cuts = _cuts(session_factory, seg_id)
    assert [c.joined_at is None for c in cuts] == [False, True]
    assert cuts[0].id != cuts[1].id


def test_join_then_different_resplit_does_not_revive_any_earlier_range(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    run_id, seg_id, other = _seed(session_factory)
    token = _claim(client, run_id)
    _split(client, run_id, seg_id, token, 2)
    pieces = _assign_piece(client, run_id, seg_id, token, other, 0, 2)["segments"]
    _join(client, run_id, seg_id, token, pieces[0]["splitRevision"])
    different = _split(client, run_id, seg_id, token, 1)["segments"]
    assert [p["speaker"] for p in different] == ["S0", "S0"]
    _join(client, run_id, seg_id, token, different[0]["splitRevision"])
    # Back at the first word: the [0, 2) ruling from two splits ago stays reset.
    back = _split(client, run_id, seg_id, token, 2)["segments"]
    assert [p["speaker"] for p in back] == ["S0", "S0"]


def test_later_manual_change_wins_over_the_join_reset(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    run_id, seg_id, other = _seed(session_factory)
    token = _claim(client, run_id)
    _split(client, run_id, seg_id, token, 2)
    pieces = _assign_piece(client, run_id, seg_id, token, other, 2, 4)["segments"]
    _join(client, run_id, seg_id, token, pieces[0]["splitRevision"])
    _split(client, run_id, seg_id, token, 2)
    after = _assign_piece(client, run_id, seg_id, token, other, 2, 4)["segments"]
    assert [p["speaker"] for p in after] == ["S0", "Other Person"]
    assert after[1]["wordRangeSpeakerId"] == str(other)


def test_join_leaves_other_lines_rulings_alone(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    run_id, seg_id, other = _seed(session_factory)
    with session_factory() as session:
        second = TranscriptSegment(
            pipeline_run_id=run_id, segment_index=1, start_seconds=2.0, end_seconds=4.0,
            raw_text=_RAW, diarization_label="S0",
            words=[{**w, "start": w["start"] + 2, "end": w["end"] + 2} for w in _WORDS],  # type: ignore[operator]
        )
        session.add(second)
        session.commit()
        second_id = second.id
    token = _claim(client, run_id)
    _split(client, run_id, seg_id, token, 2)
    _split(client, run_id, second_id, token, 2)
    _assign_piece(client, run_id, second_id, token, other, 2, 4)
    revision = next(
        s["splitRevision"] for s in _lines(client, run_id) if s["sourceSegmentId"] == str(seg_id)
    )
    body = _join(client, run_id, seg_id, token, revision).json()
    assert [s["speaker"] for s in body["segments"]] == ["S0", "S0", "Other Person"]


# --------------------------------------------------------------------------- #
# join: drift, replay, gates
# --------------------------------------------------------------------------- #


def test_stale_join_after_a_newer_ruling_is_a_409_and_writes_nothing(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    run_id, seg_id, other = _seed(session_factory)
    token = _claim(client, run_id)
    stale = _split(client, run_id, seg_id, token, 2)["undo"]["revision"]
    _assign_piece(client, run_id, seg_id, token, other, 2, 4)
    resp = _join(client, run_id, seg_id, token, stale)
    assert resp.status_code == 409
    assert "changed since" in resp.json()["detail"]
    [cut] = _cuts(session_factory, seg_id)
    assert cut.joined_at is None
    assert [p["speaker"] for p in _lines(client, run_id)] == ["S0", "Other Person"]


def test_stale_join_after_a_newer_split_is_a_409(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    run_id, seg_id, _ = _seed(session_factory)
    token = _claim(client, run_id)
    first = _split(client, run_id, seg_id, token, 2)["undo"]["revision"]
    assert _join(client, run_id, seg_id, token, first).status_code == 200
    second = _split(client, run_id, seg_id, token, 2)["undo"]["revision"]
    assert second != first
    # The first split's toast, replayed under a new nonce: the line is split
    # again by a newer cut, so the old revision no longer matches.
    resp = _join(client, run_id, seg_id, token, first, nonce=uuid.uuid4().hex)
    assert resp.status_code == 409
    assert len(_lines(client, run_id)) == 2


def test_join_of_an_unsplit_line_is_a_409(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    run_id, seg_id, _ = _seed(session_factory)
    token = _claim(client, run_id)
    resp = _join(client, run_id, seg_id, token, "0" * 32)
    assert resp.status_code == 409
    assert "not split" in resp.json()["detail"]


def test_join_replay_adopts_the_first_join(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    run_id, seg_id, other = _seed(session_factory)
    token = _claim(client, run_id)
    _split(client, run_id, seg_id, token, 2)
    revision = _assign_piece(client, run_id, seg_id, token, other, 2, 4)["segments"][0][
        "splitRevision"
    ]
    first = _join(client, run_id, seg_id, token, revision)
    replay = _join(client, run_id, seg_id, token, revision)
    assert first.status_code == replay.status_code == 200
    assert replay.json()["segments"] == first.json()["segments"]
    with session_factory() as session:
        count = session.execute(
            text(
                "SELECT count(*) FROM adjudication_decisions"
                " WHERE transcript_segment_id = :s AND decision = 'inherit'"
            ),
            {"s": seg_id},
        ).scalar_one()
    assert count == 1  # the replay appended no second reset


def test_join_key_reused_for_another_line_is_a_409(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    run_id, seg_id, _ = _seed(session_factory)
    with session_factory() as session:
        second = TranscriptSegment(
            pipeline_run_id=run_id, segment_index=1, start_seconds=2.0, end_seconds=4.0,
            raw_text=_RAW, diarization_label="S0",
            words=[{**w, "start": w["start"] + 2, "end": w["end"] + 2} for w in _WORDS],  # type: ignore[operator]
        )
        session.add(second)
        session.commit()
        second_id = second.id
    token = _claim(client, run_id)
    first_rev = _split(client, run_id, seg_id, token, 2)["undo"]["revision"]
    second_rev = _split(client, run_id, second_id, token, 2)["undo"]["revision"]
    assert _join(client, run_id, seg_id, token, first_rev, nonce="shared-key").status_code == 200
    resp = _join(client, run_id, second_id, token, second_rev, nonce="shared-key")
    assert resp.status_code == 409


def test_join_requires_claim_and_csrf(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    run_id, seg_id, _ = _seed(session_factory)
    token = _claim(client, run_id)
    revision = _split(client, run_id, seg_id, token, 2)["undo"]["revision"]
    wrong = _join(client, run_id, seg_id, str(uuid.uuid4()), revision)
    assert wrong.status_code == 409
    assert _join(client, run_id, seg_id, token, revision, csrf=False).status_code in (403, 422)
    assert len(_lines(client, run_id)) == 2


def test_split_nonce_replayed_after_a_join_does_not_recut(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    run_id, seg_id, _ = _seed(session_factory)
    token = _claim(client, run_id)
    revision = _split(client, run_id, seg_id, token, 2, nonce="split-nonce-1")["undo"]["revision"]
    _join(client, run_id, seg_id, token, revision)
    replay = _split(client, run_id, seg_id, token, 2, nonce="split-nonce-1")
    assert len(replay["segments"]) == 1 and "undo" not in replay
    other_word = client.post(
        f"/review/{run_id}/segments/{seg_id}/split",
        data={"token": token, "word_index": 1, "nonce": "split-nonce-1"},
    )
    assert other_word.status_code == 409


# --------------------------------------------------------------------------- #
# the table stays append-only
# --------------------------------------------------------------------------- #


def test_cut_columns_are_immutable_and_the_join_stamp_is_write_once(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    run_id, seg_id, _ = _seed(session_factory)
    token = _claim(client, run_id)
    revision = _split(client, run_id, seg_id, token, 2)["undo"]["revision"]
    [cut] = _cuts(session_factory, seg_id)
    with session_factory() as session, pytest.raises(DBAPIError, match="immutable"):
        session.execute(
            text("UPDATE segment_split_boundaries SET word_index = 1 WHERE id = :i"),
            {"i": cut.id},
        )
    _join(client, run_id, seg_id, token, revision)
    with session_factory() as session, pytest.raises(DBAPIError, match="write-once"):
        session.execute(
            text("UPDATE segment_split_boundaries SET joined_at = now() WHERE id = :i"),
            {"i": cut.id},
        )


# --------------------------------------------------------------------------- #
# clean-up marks and highlights stay parent-scoped
# --------------------------------------------------------------------------- #


def test_marks_are_neither_duplicated_nor_dropped_by_split_and_join(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    run_id, seg_id, _ = _seed(session_factory)
    token = _claim(client, run_id)
    for start in (0, 3):
        resp = client.post(
            f"/review/{run_id}/segments/{seg_id}/word-marks",
            data={"token": token, "nonce": uuid.uuid4().hex, "action": "omit",
                  "start": start, "end": start + 1},
        )
        assert resp.status_code == 200, resp.text

    def marked() -> list[tuple[int, int, str]]:
        payload = client.get(
            f"/review/{run_id}/word-marks", params={"segment": str(seg_id)}
        ).json()
        return [
            (u["start"], u["end"], u["mark"])
            for e in payload["emissions"]
            for u in e["units"]
            if u["mark"] is not None
        ]

    before = marked()
    assert before == [(0, 1, "omit"), (3, 4, "omit")]
    revision = _split(client, run_id, seg_id, token, 2)["undo"]["revision"]
    assert marked() == before  # one mark per word, split across the pieces
    assert _join(client, run_id, seg_id, token, revision).status_code == 200
    assert marked() == before


def test_highlight_on_a_piece_survives_the_join(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    run_id, seg_id, _ = _seed(session_factory)
    token = _claim(client, run_id)
    revision = _split(client, run_id, seg_id, token, 2)["undo"]["revision"]
    with session_factory() as session:
        # "world" inside the second piece ("big world", words [2, 4)).
        row = capture_annotation(
            session,
            run_id=run_id,
            payload=CapturePayload(
                CaptureEndpoint(segment_id=seg_id, offset=4, child_word_start=2, child_word_end=4),
                CaptureEndpoint(segment_id=seg_id, offset=9, child_word_start=2, child_word_end=4),
                "world",
            ),
            operator="op",
            nonce="hl-1",
            color_index=0,
        )
        session.commit()
        anchor = stored_anchor_from_row(row)
    assert _join(client, run_id, seg_id, token, revision).status_code == 200
    with session_factory() as session:
        assert len(annotations_for_run(session, run_id)) == 1
        lines = attributed_transcript(session, run_id, text=TranscriptText.CORRECTED)
        covered = load_covered_segments(session, run_id)
        [resolved] = resolve_annotation_spans(lines, covered, [anchor])
        assert not resolved.stale
        assert [lines[s.line_index].text[s.start : s.end] for s in resolved.spans] == ["world"]


# --------------------------------------------------------------------------- #
# review round 1 (#833): nonces, re-enhanced lines, replays, whole-line rulings
# --------------------------------------------------------------------------- #


def test_keyed_split_on_a_cut_another_key_made_is_refused_and_stores_nothing(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    run_id, seg_id, _ = _seed(session_factory)
    token = _claim(client, run_id)
    revision = _split(client, run_id, seg_id, token, 2, nonce="split-key-1")["undo"]["revision"]
    other = client.post(
        f"/review/{run_id}/segments/{seg_id}/split",
        data={"token": token, "word_index": 2, "nonce": "split-key-2"},
    )
    assert other.status_code == 409
    assert "already split at that word" in other.json()["detail"]
    assert [c.idempotency_key for c in _cuts(session_factory, seg_id)] == ["split-key-1"]
    _join(client, run_id, seg_id, token, revision)
    # The successful request's retry after the join adopts; it does not re-cut.
    replay = _split(client, run_id, seg_id, token, 2, nonce="split-key-1")
    assert len(replay["segments"]) == 1 and "undo" not in replay


def test_split_retry_adopts_before_the_second_cut_guard(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    run_id, seg_id, _ = _seed(session_factory)
    token = _claim(client, run_id)
    revision = _split(client, run_id, seg_id, token, 2, nonce="split-key-a")["undo"]["revision"]
    _join(client, run_id, seg_id, token, revision)
    _split(client, run_id, seg_id, token, 1, nonce="split-key-b")
    replay = _split(client, run_id, seg_id, token, 2, nonce="split-key-a")
    assert "undo" not in replay
    assert [p["text"] for p in replay["segments"]] == ["Hello", "there big world"]


def test_a_re_enhanced_split_line_can_still_be_joined(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    run_id, seg_id, other = _seed(session_factory)
    token = _claim(client, run_id)
    _split(client, run_id, seg_id, token, 2)
    _assign_piece(client, run_id, seg_id, token, other, 2, 4)
    with session_factory() as session:
        seg = session.get(TranscriptSegment, seg_id)
        assert seg is not None
        seg.enhanced_text = "Hello there, big world!"  # re-enhanced: no pieces derive
        session.commit()
    [line] = _lines(client, run_id)
    assert line["text"] == "Hello there, big world!"
    assert line["wordStart"] is None and line["splitRevision"] is not None
    refused = client.post(
        f"/review/{run_id}/segments/{seg_id}/text", data={"token": token, "text": "Hi"}
    )
    assert refused.status_code == 409
    resp = _join(client, run_id, seg_id, token, line["splitRevision"])
    assert resp.status_code == 200, resp.text
    assert resp.json()["joined"] is True
    assert resp.json()["segments"][0]["splitRevision"] is None
    with session_factory() as session:
        reset = session.execute(
            select(AdjudicationDecision).where(
                AdjudicationDecision.transcript_segment_id == seg_id,
                AdjudicationDecision.decision == "inherit",
            )
        ).scalar_one()
    assert (reset.start_word_index, reset.end_word_index) == (2, 4)
    edited = client.post(
        f"/review/{run_id}/segments/{seg_id}/text", data={"token": token, "text": "Hi"}
    )
    assert edited.status_code == 200


def test_join_replay_after_a_resplit_reports_the_line_still_split(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    run_id, seg_id, _ = _seed(session_factory)
    token = _claim(client, run_id)
    revision = _split(client, run_id, seg_id, token, 2)["undo"]["revision"]
    assert _join(client, run_id, seg_id, token, revision).json()["joined"] is True
    _split(client, run_id, seg_id, token, 1)
    replay = _join(client, run_id, seg_id, token, revision)
    assert replay.status_code == 200
    body = replay.json()
    assert body["joined"] is False
    assert len(body["segments"]) == 2  # the true current state: split again
    assert [c.joined_at is None for c in _cuts(session_factory, seg_id)] == [False, True]


def test_whole_line_ruling_on_a_split_line_is_refused(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    run_id, seg_id, other = _seed(session_factory)
    token = _claim(client, run_id)
    _split(client, run_id, seg_id, token, 2)
    resp = client.post(
        f"/review/{run_id}/segments/{seg_id}/relabel",
        data={"rematch_seen": 0, "token": token, "nonce": uuid.uuid4().hex, "action": "assign",
              "speaker_id": str(other)},
        headers={"Accept": "application/json"},
    )
    assert resp.status_code == 409
    assert resp.json()["detail"] == (
        "This line is split. Choose a speaker for each piece with its own picker, "
        "or join it back into one line first."
    )
    assert [p["speaker"] for p in _lines(client, run_id)] == ["S0", "S0"]


def test_whole_line_ruling_made_before_a_split_survives_the_join(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    run_id, seg_id, other = _seed(session_factory)
    token = _claim(client, run_id)
    resp = client.post(
        f"/review/{run_id}/segments/{seg_id}/relabel",
        data={"rematch_seen": 0, "token": token, "nonce": uuid.uuid4().hex, "action": "assign",
              "speaker_id": str(other)},
        headers={"Accept": "application/json"},
    )
    assert resp.status_code == 200, resp.text
    pieces = _split(client, run_id, seg_id, token, 2)["segments"]
    assert [p["lineSpeaker"] for p in pieces] == ["Other Person", "Other Person"]
    _join(client, run_id, seg_id, token, pieces[0]["splitRevision"])
    rows = client.get(f"/review/{run_id}/export.json").json()
    assert [r["speaker"] for r in rows] == ["Other Person"]


def test_whole_line_ruling_retried_after_a_split_adopts(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    """A whole-line ruling that succeeded before the split, retried with its
    nonce after it, adopts; a new key, or the same key for another ruling, is
    still refused."""
    run_id, seg_id, other = _seed(session_factory)
    token = _claim(client, run_id)
    form = {
        "token": token,
        "nonce": "whole-line-1",
        "action": "assign",
        "speaker_id": str(other),
        "rematch_seen": "0",
    }
    url = f"/review/{run_id}/segments/{seg_id}/relabel"
    headers = {"Accept": "application/json"}
    assert client.post(url, data=form, headers=headers).status_code == 200
    _split(client, run_id, seg_id, token, 2)
    assert client.post(url, data=form, headers=headers).status_code == 200
    with session_factory() as session:
        assert session.execute(
            select(func.count()).select_from(AdjudicationDecision).where(
                AdjudicationDecision.transcript_segment_id == seg_id
            )
        ).scalar_one() == 1
    fresh = client.post(url, data={**form, "nonce": "whole-line-2"}, headers=headers)
    assert fresh.status_code == 409 and "This line is split" in fresh.json()["detail"]
    reused = client.post(
        url,
        data={"token": token, "nonce": "whole-line-1", "action": "inherit", "rematch_seen": "0"},
        headers=headers,
    )
    assert reused.status_code == 409  # the key named another ruling: a conflicting replay


def test_split_retry_adopts_after_the_line_was_joined_and_corrected(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    run_id, seg_id, _ = _seed(session_factory)
    token = _claim(client, run_id)
    revision = _split(client, run_id, seg_id, token, 2, nonce="split-key-c")["undo"]["revision"]
    _join(client, run_id, seg_id, token, revision)
    corrected = client.post(
        f"/review/{run_id}/segments/{seg_id}/text", data={"token": token, "text": "Hi there"}
    )
    assert corrected.status_code == 200
    replay = _split(client, run_id, seg_id, token, 2, nonce="split-key-c")
    assert "undo" not in replay
    assert [p["text"] for p in replay["segments"]] == ["Hi there"]
    fresh = client.post(
        f"/review/{run_id}/segments/{seg_id}/split",
        data={"token": token, "word_index": 1, "nonce": "split-key-d"},
    )
    assert fresh.status_code == 409  # a corrected line still can't be split anew


# --------------------------------------------------------------------------- #
# undoing a join (issue #880)
# --------------------------------------------------------------------------- #


def _undo_join(
    client: TestClient, run_id: uuid.UUID, token: str, undo: dict[str, Any],
    *, csrf: bool = True,
) -> Response:
    data = {
        "token": token,
        "segment_id": undo["segmentId"],
        "join_key": undo["joinKey"],
        "revision": undo["revision"],
        "restore_verified": "true" if undo["restoreVerified"] else "false",
    }
    if csrf:
        data["csrf_token"] = mint_csrf_token(_CSRF_KEY, CSRF_CLAIM)
    return client.post(f"/review/{run_id}/undo/join", data=data)


def _without_revision(lines: list[dict[str, Any]]) -> list[dict[str, Any]]:
    # A re-made cut is a new row, so the line's split revision is new by design,
    # and so are a restored piece row's revision and the line's pieces token
    # (slice 3).
    return [
        {
            k: v for k, v in line.items()
            if k not in ("splitRevision", "pieceRevision", "piecesToken")
        }
        for line in lines
    ]


def _split_assign_verify_join(
    client: TestClient, run_id: uuid.UUID, seg_id: uuid.UUID, token: str, other: uuid.UUID,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Split at word 2, give the second piece its own speaker, verify, join.
    Returns the lines before the join and the join's undo payload."""
    _split(client, run_id, seg_id, token, 2)
    _assign_piece(client, run_id, seg_id, token, other, 2, 4)
    _verify(client, run_id, seg_id, token)
    before = _lines(client, run_id)
    resp = _join(client, run_id, seg_id, token, before[0]["splitRevision"])
    assert resp.status_code == 200, resp.text
    return before, resp.json()["undo"]


def _ledger_counts(
    session_factory: sessionmaker[Session], seg_id: uuid.UUID
) -> tuple[int, int]:
    with session_factory() as session:
        cuts = session.execute(
            select(func.count()).select_from(SegmentSplitBoundary).where(
                SegmentSplitBoundary.parent_segment_id == seg_id
            )
        ).scalar_one()
        rulings = session.execute(
            select(func.count()).select_from(AdjudicationDecision).where(
                AdjudicationDecision.transcript_segment_id == seg_id
            )
        ).scalar_one()
    return cuts, rulings


def test_join_undo_restores_pieces_piece_speakers_and_verified(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    run_id, seg_id, other = _seed(session_factory)
    token = _claim(client, run_id)
    before, undo = _split_assign_verify_join(client, run_id, seg_id, token, other)
    assert [p["speaker"] for p in before] == ["S0", "Other Person"]
    assert undo["kind"] == "join" and undo["segmentId"] == str(seg_id)
    assert undo["joinKey"] == f"join:{before[0]['splitRevision']}"
    # The pieces hold their own marks (slice 3), so the line's own mark was
    # never set; the undo brings the pieces' marks back from their rows.
    assert undo["restoreVerified"] is False
    resp = _undo_join(client, run_id, token, undo)
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert "labels" in body  # the label-states shape every undo returns
    assert _without_revision(body["segments"]) == _without_revision(before)
    assert body["segments"][1]["wordRangeSpeakerId"] == str(other)
    assert body["progress"] == {"verified": 1, "total": 1}
    # The joined cut stays as history; a new active cut takes its place, and
    # the piece speaker comes back as an undo of the join's reset.
    cuts = _cuts(session_factory, seg_id)
    assert [(c.word_index, c.joined_at is None) for c in cuts] == [(2, False), (2, True)]
    with session_factory() as session:
        reset = session.execute(
            select(AdjudicationDecision).where(
                AdjudicationDecision.transcript_segment_id == seg_id,
                AdjudicationDecision.decision == "inherit",
            )
        ).scalar_one()
        restored = session.execute(
            select(AdjudicationDecision).where(
                AdjudicationDecision.idempotency_key == f"undo:{reset.id}"
            )
        ).scalar_one()
    assert restored.decision == "assign" and restored.speaker_id == other
    assert (restored.start_word_index, restored.end_word_index) == (2, 4)
    # The restored line joins again like any split line.
    again = _join(client, run_id, seg_id, token, body["segments"][0]["splitRevision"])
    assert again.status_code == 200
    assert [s["speaker"] for s in again.json()["segments"]] == ["S0"]


def test_join_undo_without_piece_speakers_restores_the_split(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    run_id, seg_id, _ = _seed(session_factory)
    token = _claim(client, run_id)
    pieces = _split(client, run_id, seg_id, token, 2)["segments"]
    undo = _join(client, run_id, seg_id, token, pieces[0]["splitRevision"]).json()["undo"]
    assert undo["restoreVerified"] is False
    body = _undo_join(client, run_id, token, undo).json()
    assert _without_revision(body["segments"]) == _without_revision(pieces)


def test_join_undo_replay_adopts_and_writes_nothing_more(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    run_id, seg_id, other = _seed(session_factory)
    token = _claim(client, run_id)
    _, undo = _split_assign_verify_join(client, run_id, seg_id, token, other)
    first = _undo_join(client, run_id, token, undo)
    counts = _ledger_counts(session_factory, seg_id)
    replay = _undo_join(client, run_id, token, undo)
    assert first.status_code == replay.status_code == 200
    assert replay.json()["segments"] == first.json()["segments"]
    assert _ledger_counts(session_factory, seg_id) == counts


def test_join_replay_offers_no_second_undo(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    run_id, seg_id, _ = _seed(session_factory)
    token = _claim(client, run_id)
    revision = _split(client, run_id, seg_id, token, 2)["undo"]["revision"]
    assert "undo" in _join(client, run_id, seg_id, token, revision).json()
    assert "undo" not in _join(client, run_id, seg_id, token, revision).json()


def test_join_undo_after_the_window_is_a_409_and_writes_nothing(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    run_id, seg_id, other = _seed(session_factory)
    token = _claim(client, run_id)
    _, undo = _split_assign_verify_join(client, run_id, seg_id, token, other)
    app = client.app
    app.state.settings = app.state.settings.model_copy(  # type: ignore[attr-defined]
        update={"UNDO_GRACE_SECONDS": 1}
    )
    counts = _ledger_counts(session_factory, seg_id)
    time.sleep(1.2)
    resp = _undo_join(client, run_id, token, undo)
    assert resp.status_code == 409
    assert "The time to undo this has passed." in resp.json()["detail"]
    assert _ledger_counts(session_factory, seg_id) == counts
    assert [s["speaker"] for s in _lines(client, run_id)] == ["S0"]


def test_join_undo_after_a_later_speaker_change_is_a_409(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    run_id, seg_id, other = _seed(session_factory)
    token = _claim(client, run_id)
    _, undo = _split_assign_verify_join(client, run_id, seg_id, token, other)
    relabel = client.post(
        f"/review/{run_id}/segments/{seg_id}/relabel",
        data={"rematch_seen": 0, "token": token, "nonce": uuid.uuid4().hex, "action": "assign",
              "speaker_id": str(other)},
        headers={"Accept": "application/json"},
    )
    assert relabel.status_code == 200, relabel.text
    counts = _ledger_counts(session_factory, seg_id)
    resp = _undo_join(client, run_id, token, undo)
    assert resp.status_code == 409
    assert "changed since" in resp.json()["detail"]
    assert _ledger_counts(session_factory, seg_id) == counts
    assert [s["speaker"] for s in _lines(client, run_id)] == ["Other Person"]


def test_join_undo_after_a_resplit_is_a_409(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    run_id, seg_id, other = _seed(session_factory)
    token = _claim(client, run_id)
    _, undo = _split_assign_verify_join(client, run_id, seg_id, token, other)
    _split(client, run_id, seg_id, token, 1)
    resp = _undo_join(client, run_id, token, undo)
    assert resp.status_code == 409
    assert "split again" in resp.json()["detail"]
    assert [p["text"] for p in _lines(client, run_id)] == ["Hello", "there big world"]


def test_join_undo_after_a_text_edit_is_a_409(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    run_id, seg_id, other = _seed(session_factory)
    token = _claim(client, run_id)
    _, undo = _split_assign_verify_join(client, run_id, seg_id, token, other)
    corrected = client.post(
        f"/review/{run_id}/segments/{seg_id}/text", data={"token": token, "text": "Hi there"}
    )
    assert corrected.status_code == 200
    resp = _undo_join(client, run_id, token, undo)
    assert resp.status_code == 409
    assert "edited" in resp.json()["detail"]
    assert len(_lines(client, run_id)) == 1


def test_join_undo_with_an_archived_piece_speaker_is_a_retryable_409(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    from voxint.speakers.roster import archive_speaker

    run_id, seg_id, other = _seed(session_factory)
    token = _claim(client, run_id)
    _, undo = _split_assign_verify_join(client, run_id, seg_id, token, other)
    with session_factory() as session:
        archive_speaker(session, other)
        session.commit()
    counts = _ledger_counts(session_factory, seg_id)
    resp = _undo_join(client, run_id, token, undo)
    assert resp.status_code == 409
    assert resp.headers["X-Voxint-Conflict"] == "archived-speaker"
    assert "Other Person is archived" in resp.json()["detail"]
    assert _ledger_counts(session_factory, seg_id) == counts


def test_join_undo_for_another_line_is_refused(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    run_id, seg_id, other = _seed(session_factory)
    with session_factory() as session:
        second = TranscriptSegment(
            pipeline_run_id=run_id, segment_index=1, start_seconds=2.0, end_seconds=4.0,
            raw_text=_RAW, diarization_label="S0",
            words=[{**w, "start": w["start"] + 2, "end": w["end"] + 2} for w in _WORDS],  # type: ignore[operator]
        )
        session.add(second)
        session.commit()
        second_id = second.id
    token = _claim(client, run_id)
    _, undo = _split_assign_verify_join(client, run_id, seg_id, token, other)
    resp = _undo_join(client, run_id, token, {**undo, "segmentId": str(second_id)})
    assert resp.status_code == 400


def test_join_undo_requires_claim_and_csrf(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    run_id, seg_id, other = _seed(session_factory)
    token = _claim(client, run_id)
    _, undo = _split_assign_verify_join(client, run_id, seg_id, token, other)
    assert _undo_join(client, run_id, token, undo, csrf=False).status_code in (403, 422)
    assert _undo_join(client, run_id, str(uuid.uuid4()), undo).status_code == 409
    assert len(_lines(client, run_id)) == 1


def test_join_undo_after_a_later_split_and_join_is_a_409(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    # Review M1: a later split and join that wrote no ruling still refuse the
    # first join's undo, so it never overrides the newer work.
    run_id, seg_id, other = _seed(session_factory)
    token = _claim(client, run_id)
    _, undo = _split_assign_verify_join(client, run_id, seg_id, token, other)
    revision = _split(client, run_id, seg_id, token, 1)["undo"]["revision"]
    assert _join(client, run_id, seg_id, token, revision).status_code == 200
    counts = _ledger_counts(session_factory, seg_id)
    resp = _undo_join(client, run_id, token, undo)
    assert resp.status_code == 409
    assert _ledger_counts(session_factory, seg_id) == counts
    assert len(_lines(client, run_id)) == 1


def test_join_undo_after_the_words_changed_is_a_409(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    # Review Kimi High 2: the words the cut and piece ranges index changed
    # after the join, without a correction or a ruling.
    run_id, seg_id, other = _seed(session_factory)
    token = _claim(client, run_id)
    _, undo = _split_assign_verify_join(client, run_id, seg_id, token, other)
    with session_factory() as session:
        seg = session.get(TranscriptSegment, seg_id)
        assert seg is not None
        seg.words = [{**_WORDS[0], "end": 0.9, "word": "Hello there"}, *_WORDS[2:]]
        session.commit()
    counts = _ledger_counts(session_factory, seg_id)
    resp = _undo_join(client, run_id, token, undo)
    assert resp.status_code == 409
    assert _ledger_counts(session_factory, seg_id) == counts


def test_join_of_a_corrected_split_line_offers_no_undo(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    # Review Kimi Medium: a line corrected before the join can't be split
    # again, so its join offers no undo that could only be refused.
    from voxint.db.models import SegmentReviewState

    run_id, seg_id, _ = _seed(session_factory)
    token = _claim(client, run_id)
    revision = _split(client, run_id, seg_id, token, 2)["undo"]["revision"]
    with session_factory() as session:
        session.add(SegmentReviewState(
            transcript_segment_id=seg_id, pipeline_run_id=run_id, corrected_text="Hi",
            corrected_at=datetime.now(UTC),
        ))
        session.commit()
    body = _join(client, run_id, seg_id, token, revision).json()
    assert body["joined"] is True and "undo" not in body


def test_join_of_a_re_enhanced_split_line_offers_no_undo(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    run_id, seg_id, _ = _seed(session_factory)
    token = _claim(client, run_id)
    revision = _split(client, run_id, seg_id, token, 2)["undo"]["revision"]
    with session_factory() as session:
        seg = session.get(TranscriptSegment, seg_id)
        assert seg is not None
        seg.enhanced_text = "Hello there, big world!"
        session.commit()
    body = _join(client, run_id, seg_id, token, revision).json()
    assert body["joined"] is True and "undo" not in body


def test_join_undo_with_a_wrong_verified_flag_is_a_409(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    # Review M2: the line was not verified before the join, so a client
    # asking the undo to verify it is refused, not trusted.
    run_id, seg_id, other = _seed(session_factory)
    token = _claim(client, run_id)
    _split(client, run_id, seg_id, token, 2)
    pieces = _assign_piece(client, run_id, seg_id, token, other, 2, 4)["segments"]
    undo = _join(client, run_id, seg_id, token, pieces[0]["splitRevision"]).json()["undo"]
    assert undo["restoreVerified"] is False
    resp = _undo_join(client, run_id, token, {**undo, "restoreVerified": True})
    assert resp.status_code == 409
    assert _lines(client, run_id)[0]["verified"] is False


def test_join_undo_puts_the_verified_mark_back_as_it_was(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    # Review L4: verifying the joined line, then undoing the join, leaves the
    # split line unverified, as it was before the join.
    run_id, seg_id, _ = _seed(session_factory)
    token = _claim(client, run_id)
    pieces = _split(client, run_id, seg_id, token, 2)["segments"]
    undo = _join(client, run_id, seg_id, token, pieces[0]["splitRevision"]).json()["undo"]
    _verify(client, run_id, seg_id, token)
    body = _undo_join(client, run_id, token, undo).json()
    assert [p["verified"] for p in body["segments"]] == [False, False]


def test_join_undo_unverifies_a_line_verified_after_the_join(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    run_id, seg_id, other = _seed(session_factory)
    token = _claim(client, run_id)
    _split(client, run_id, seg_id, token, 2)
    pieces = _assign_piece(client, run_id, seg_id, token, other, 2, 4)["segments"]
    undo = _join(client, run_id, seg_id, token, pieces[0]["splitRevision"]).json()["undo"]
    _verify(client, run_id, seg_id, token)
    body = _undo_join(client, run_id, token, undo).json()
    assert [p["speaker"] for p in body["segments"]] == ["S0", "Other Person"]
    assert body["progress"] == {"verified": 0, "total": 1}


def test_join_of_a_verified_line_without_piece_speakers_keeps_it_on_undo(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    run_id, seg_id, _ = _seed(session_factory)
    token = _claim(client, run_id)
    pieces = _split(client, run_id, seg_id, token, 2)["segments"]
    _verify(client, run_id, seg_id, token)
    undo = _join(client, run_id, seg_id, token, pieces[0]["splitRevision"]).json()["undo"]
    # The marks are the pieces' own (slice 3): the undo restores them with
    # their rows, not through the line's mark.
    assert undo["restoreVerified"] is False
    body = _undo_join(client, run_id, token, undo).json()
    assert [p["verified"] for p in body["segments"]] == [True, True]
    assert body["progress"] == {"verified": 1, "total": 1}


@pytest.mark.parametrize("prefix", ["unjoin:", "split-join:", "voice-cut:", "undo:"])
def test_split_and_join_refuse_nonces_in_the_undo_key_spaces(
    client: TestClient, session_factory: sessionmaker[Session], prefix: str
) -> None:
    # Review L3: those prefixes are the keys a join and its undo write.
    run_id, seg_id, _ = _seed(session_factory)
    token = _claim(client, run_id)
    split = client.post(
        f"/review/{run_id}/segments/{seg_id}/split",
        data={"token": token, "word_index": 2, "nonce": f"{prefix}abcdefgh:2"},
    )
    assert split.status_code == 422
    revision = _split(client, run_id, seg_id, token, 2)["undo"]["revision"]
    joined = _join(client, run_id, seg_id, token, revision, nonce=f"{prefix}abcdefgh")
    assert joined.status_code == 422
    assert len(_lines(client, run_id)) == 2


# --------------------------------------------------------------------------- #
# join undo: the branches the review listed as untested
# --------------------------------------------------------------------------- #


def test_join_undo_with_a_mark_across_the_old_cut_is_a_409(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    from voxint.db.models import SegmentWordMark

    run_id, seg_id, other = _seed(session_factory)
    token = _claim(client, run_id)
    _, undo = _split_assign_verify_join(client, run_id, seg_id, token, other)
    with session_factory() as session:
        # A two-word clean-up unit spanning words 1 and 2, across the old cut.
        session.add(SegmentWordMark(
            pipeline_run_id=run_id, segment_id=seg_id, start_word_index=1,
            end_word_index=3, action="omit", operator="reviewer",
            idempotency_key=uuid.uuid4().hex,
        ))
        session.commit()
    counts = _ledger_counts(session_factory, seg_id)
    resp = _undo_join(client, run_id, token, undo)
    assert resp.status_code == 409
    assert "clean-up mark" in resp.json()["detail"]
    assert _ledger_counts(session_factory, seg_id) == counts


def test_join_undo_replay_after_the_window_still_adopts(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    run_id, seg_id, other = _seed(session_factory)
    token = _claim(client, run_id)
    _, undo = _split_assign_verify_join(client, run_id, seg_id, token, other)
    first = _undo_join(client, run_id, token, undo)
    assert first.status_code == 200
    app = client.app
    app.state.settings = app.state.settings.model_copy(  # type: ignore[attr-defined]
        update={"UNDO_GRACE_SECONDS": 1}
    )
    time.sleep(1.2)
    replay = _undo_join(client, run_id, token, undo)
    assert replay.status_code == 200
    assert replay.json()["segments"] == first.json()["segments"]


def test_join_undo_restores_a_piece_speaker_merged_since(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    from voxint.speakers.roster import merge_speakers

    run_id, seg_id, other = _seed(session_factory)
    token = _claim(client, run_id)
    _, undo = _split_assign_verify_join(client, run_id, seg_id, token, other)
    with session_factory() as session:
        target = Speaker(display_name="Merged Target")
        session.add(target)
        session.flush()
        target_id = target.id
        merge_speakers(session, other, target_id)
        session.commit()
    body = _undo_join(client, run_id, token, undo).json()
    assert [p["speaker"] for p in body["segments"]] == ["S0", "Merged Target"]
    assert body["segments"][1]["wordRangeSpeakerId"] == str(target_id)


def test_join_undo_restores_a_reset_over_a_stale_range(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    from voxint.adjudication.ledger import record_decision
    from voxint.adjudication.resolver import word_range_states
    from voxint.db.models import Decision

    run_id, seg_id, other = _seed(session_factory)
    token = _claim(client, run_id)
    _split(client, run_id, seg_id, token, 2)
    with session_factory() as session:
        # A ruling on [1, 4), which is not a piece of the cut at word 2: the
        # join resets it too, and its undo brings it back as it was.
        record_decision(
            session, pipeline_run_id=run_id, diarization_label="S0",
            decision=Decision.ASSIGN, operator="reviewer", idempotency_key=uuid.uuid4().hex,
            speaker_id=other, transcript_segment_id=seg_id,
            start_word_index=1, end_word_index=4,
        )
        session.commit()
    revision = _lines(client, run_id)[0]["splitRevision"]
    undo = _join(client, run_id, seg_id, token, revision).json()["undo"]
    with session_factory() as session:
        assert (seg_id, 1, 4) not in word_range_states(session, run_id)
    assert _undo_join(client, run_id, token, undo).status_code == 200
    with session_factory() as session:
        held = word_range_states(session, run_id)[(seg_id, 1, 4)]
    assert held.speaker_id == other
    # The pieces themselves had no speaker of their own.
    assert [p["speaker"] for p in _lines(client, run_id)] == ["S0", "S0"]


def _undo_directly(
    session_factory: sessionmaker[Session], seg_id: uuid.UUID, undo: dict[str, Any],
) -> None:
    """Call the undo with a revision taken AFTER a change, so it gets past the
    revision check to the write step the change breaks."""
    from voxint.adjudication.split_join import join_revision, undo_join

    with session_factory() as session:
        seg = session.get(TranscriptSegment, seg_id)
        assert seg is not None
        revision = join_revision(
            session, seg, undo["joinKey"], was_verified=undo["restoreVerified"]
        )
        undo_join(
            session, segment=seg, join_key=undo["joinKey"], expected_revision=revision,
            operator="reviewer", grace_seconds=300,
            restore_verified=undo["restoreVerified"],
        )


def test_join_undo_of_a_line_that_became_unsplittable_is_drift(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    from voxint.adjudication.undo import UndoDriftError

    run_id, seg_id, other = _seed(session_factory)
    token = _claim(client, run_id)
    _, undo = _split_assign_verify_join(client, run_id, seg_id, token, other)
    with session_factory() as session:
        seg = session.get(TranscriptSegment, seg_id)
        assert seg is not None
        seg.enhanced_text = "Hello there, big world!"
        session.commit()
    with pytest.raises(UndoDriftError, match="can't be split at that word any more"):
        _undo_directly(session_factory, seg_id, undo)
    # The route refuses it earlier, on the revision.
    assert _undo_join(client, run_id, token, undo).status_code == 409


def test_join_undo_of_a_range_past_the_new_word_count_is_drift(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    from voxint.adjudication.undo import UndoDriftError

    run_id, seg_id, other = _seed(session_factory)
    token = _claim(client, run_id)
    _, undo = _split_assign_verify_join(client, run_id, seg_id, token, other)
    with session_factory() as session:
        seg = session.get(TranscriptSegment, seg_id)
        assert seg is not None
        seg.words = [{**_WORDS[0], "end": 0.9, "word": "Hello there"}, *_WORDS[2:]]
        session.commit()
    # Three words now: the cut at 2 still fits, the piece range [2, 4) doesn't.
    with pytest.raises(UndoDriftError, match="words changed since the join"):
        _undo_directly(session_factory, seg_id, undo)
