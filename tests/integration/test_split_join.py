"""Joining a split line back, and the review state around a split (issue #833).

Real Postgres (migrated). Covers the join route (``POST /review/{run}/undo/split``):
it tombstones the cut instead of deleting it, restores the line's text and
speaker exactly, resets the pieces' own speakers so no later split (same word or
a different one) revives them, refuses a stale revision with a 409 and writes
nothing, and replays idempotently. Also: a new split clears the line's verified
mark, the counter never counts pieces twice, a split nonce never re-cuts a joined
line, and clean-up marks and highlights survive split and join unchanged.
"""

import uuid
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


def _verify(client: TestClient, run_id: uuid.UUID, seg_id: uuid.UUID, token: str) -> None:
    resp = client.post(
        f"/review/{run_id}/segments/{seg_id}/verify",
        data={"token": token, "verified": "true"},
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
        f"/review/{run_id}/segments/{seg_id}/verify", data={"token": token, "verified": "true"}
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


def test_join_keeps_verified_when_no_piece_had_its_own_speaker(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    run_id, seg_id, _ = _seed(session_factory)
    token = _claim(client, run_id)
    revision = _split(client, run_id, seg_id, token, 2)["undo"]["revision"]
    _verify(client, run_id, seg_id, token)
    body = _join(client, run_id, seg_id, token, revision).json()
    assert [s["verified"] for s in body["segments"]] == [True]
    assert body["progress"] == {"verified": 1, "total": 1}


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
        data={"token": token, "nonce": uuid.uuid4().hex, "action": "assign",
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
        data={"token": token, "nonce": uuid.uuid4().hex, "action": "assign",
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
    form = {"token": token, "nonce": "whole-line-1", "action": "assign", "speaker_id": str(other)}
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
        url, data={"token": token, "nonce": "whole-line-1", "action": "inherit"}, headers=headers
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
