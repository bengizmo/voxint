"""One-boundary joins and cut provenance (plan 2026-12-31-09-54, slice 2).

Real Postgres (migrated). A line cut more than once (written with
``record_split`` directly, as automatic voice cuts will be) can be joined at one
boundary: that cut is retired, only the speaker rulings that touch the merged
range are reset, and every other piece keeps its cut and its ruling. An undo
restores each cut with the ``operator`` it was written by, so a system cut stays
a system cut. The routes refuse client keys in the reserved key spaces.
"""

import uuid
from datetime import datetime, timedelta, tzinfo
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from httpx import Response
from sqlalchemy import func, select
from sqlalchemy.orm import Session, sessionmaker

from tests.integration.conftest import seed_onboarded
from voxint.adjudication.ledger import ConflictingReplayError, record_decision
from voxint.adjudication.resolver import word_range_states
from voxint.adjudication.split_join import (
    SplitDriftError,
    join_boundary,
    join_revision,
    join_split,
    pieces_token,
    split_revision,
    undo_join,
)
from voxint.adjudication.splits import SYSTEM_CUT_OPERATOR, record_split
from voxint.api.app import create_app
from voxint.api.csrf import CSRF_CLAIM, mint_csrf_token
from voxint.config import Settings
from voxint.db.models import (
    AdjudicationDecision,
    Decision,
    DiarizationTurn,
    MediaItem,
    PipelineRun,
    RunStatus,
    SegmentSplitBoundary,
    Speaker,
    TranscriptSegment,
)

CREDS = ("reviewer", "s3cret")
_CSRF_KEY = "join-boundary-test-csrf-key"

_WORDS = [
    {"start": 0.0, "end": 0.4, "word": "One"},
    {"start": 0.5, "end": 0.9, "word": " two"},
    {"start": 1.0, "end": 1.4, "word": " three"},
    {"start": 1.5, "end": 1.9, "word": " four"},
    {"start": 2.0, "end": 2.4, "word": " five"},
    {"start": 2.5, "end": 2.9, "word": " six"},
]
_RAW = "One two three four five six"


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


def _seed(
    session_factory: sessionmaker[Session], cuts: tuple[int, ...] = (2, 4),
) -> tuple[uuid.UUID, uuid.UUID, uuid.UUID, uuid.UUID]:
    """A run with one six-word line cut by the system at ``cuts`` (three pieces
    by default: [0, 2), [2, 4), [4, 6)), plus two roster speakers."""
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
            end_seconds=3.0,
            raw_text=_RAW,
            diarization_label="S0",
            words=_WORDS,
        )
        bob = Speaker(display_name="Bob")
        carol = Speaker(display_name="Carol")
        session.add_all([seg, bob, carol])
        session.flush()
        for word in cuts:
            record_split(
                session, parent=seg, word_index=word, operator=SYSTEM_CUT_OPERATOR,
                idempotency_key=f"voice-cut:v1:{run.id}:{seg.id}:{word}:c0",
            )
        session.commit()
        return run.id, seg.id, bob.id, carol.id


def _assign(
    session_factory: sessionmaker[Session], run_id: uuid.UUID, seg_id: uuid.UUID,
    speaker_id: uuid.UUID, start: int, end: int,
) -> None:
    with session_factory() as session:
        record_decision(
            session, pipeline_run_id=run_id, diarization_label="S0",
            decision=Decision.ASSIGN, operator="reviewer", idempotency_key=uuid.uuid4().hex,
            speaker_id=speaker_id, transcript_segment_id=seg_id,
            start_word_index=start, end_word_index=end,
        )
        session.commit()


def _claim(client: TestClient, run_id: uuid.UUID) -> str:
    resp = client.post(
        f"/review/{run_id}/claim",
        data={"csrf_token": mint_csrf_token(_CSRF_KEY, CSRF_CLAIM)},
        follow_redirects=False,
    )
    assert resp.status_code == 303
    return resp.headers["location"].split("token=")[1].split("&")[0]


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


def _ptok(session: Session, seg: TranscriptSegment) -> str:
    """The line's pieces token, as the editor shows it (slice 3)."""
    token = pieces_token(session, seg)
    assert token is not None
    return token


def _lines(client: TestClient, run_id: uuid.UUID) -> list[dict[str, Any]]:
    resp = client.get(f"/review/{run_id}/labels", headers={"Accept": "application/json"})
    assert resp.status_code == 200, resp.text
    return resp.json()["segments"]  # type: ignore[no-any-return]


def _join_at(
    client: TestClient, run_id: uuid.UUID, seg_id: uuid.UUID, token: str, revision: str,
    word_index: int, *, nonce: str | None = None,
) -> Response:
    return client.post(
        f"/review/{run_id}/undo/split",
        data={
            "token": token,
            "csrf_token": mint_csrf_token(_CSRF_KEY, CSRF_CLAIM),
            "segment_id": str(seg_id),
            "revision": revision,
            "pieces_token": _pieces_token(client, run_id, seg_id) or "stale-pieces-token",
            "nonce": nonce or f"join:{revision}:{word_index}",
            "word_index": str(word_index),
        },
    )


def _undo_join(
    client: TestClient, run_id: uuid.UUID, token: str, undo: dict[str, Any],
) -> Response:
    return client.post(
        f"/review/{run_id}/undo/join",
        data={
            "token": token,
            "csrf_token": mint_csrf_token(_CSRF_KEY, CSRF_CLAIM),
            "segment_id": undo["segmentId"],
            "join_key": undo["joinKey"],
            "revision": undo["revision"],
            "restore_verified": "true" if undo["restoreVerified"] else "false",
        },
    )


def _cuts(
    session_factory: sessionmaker[Session], seg_id: uuid.UUID
) -> list[tuple[int, bool, str]]:
    """(word, active, operator) for every cut of the line, oldest first."""
    with session_factory() as session:
        return [
            (cut.word_index, cut.joined_at is None, cut.operator)
            for cut in session.execute(
                select(SegmentSplitBoundary)
                .where(SegmentSplitBoundary.parent_segment_id == seg_id)
                .order_by(SegmentSplitBoundary.created_at, SegmentSplitBoundary.word_index)
            ).scalars()
        ]


def _resets(session_factory: sessionmaker[Session], seg_id: uuid.UUID) -> list[tuple[int, int]]:
    with session_factory() as session:
        return sorted(
            (row.start_word_index, row.end_word_index)
            for row in session.execute(
                select(AdjudicationDecision).where(
                    AdjudicationDecision.transcript_segment_id == seg_id,
                    AdjudicationDecision.decision == "inherit",
                )
            ).scalars()
            if row.start_word_index is not None and row.end_word_index is not None
        )


# --------------------------------------------------------------------------- #
# join one boundary of several
# --------------------------------------------------------------------------- #


def test_join_one_boundary_keeps_the_other_piece_and_its_ruling(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    # The plan's scenario: pieces A, B, A with a range ruling on the last piece;
    # join the first two.
    run_id, seg_id, bob, carol = _seed(session_factory)
    _assign(session_factory, run_id, seg_id, bob, 2, 4)
    _assign(session_factory, run_id, seg_id, carol, 4, 6)
    token = _claim(client, run_id)
    before = _lines(client, run_id)
    assert [p["speaker"] for p in before] == ["S0", "Bob", "Carol"]
    resp = _join_at(client, run_id, seg_id, token, before[0]["splitRevision"], 2)
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["joined"] is True
    assert [(p["text"], p["speaker"]) for p in body["segments"]] == [
        ("One two three four", "S0"),
        ("five six", "Carol"),
    ]
    assert body["segments"][1]["wordRangeSpeakerId"] == str(carol)
    # One cut retired, the other still active and still the system's.
    assert _cuts(session_factory, seg_id) == [
        (2, False, SYSTEM_CUT_OPERATOR),
        (4, True, SYSTEM_CUT_OPERATOR),
    ]
    # Only the joined pieces' ruling was reset; the last piece's stays.
    assert _resets(session_factory, seg_id) == [(2, 4)]
    with session_factory() as session:
        held = word_range_states(session, run_id)
    assert held[(seg_id, 4, 6)].speaker_id == carol
    assert (seg_id, 2, 4) not in held


def test_join_boundary_resets_a_stale_ruling_on_the_merged_range(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    # A ruling left on [0, 4) by an earlier cut layout would apply again the
    # moment the join makes [0, 4) a piece. The join resets it.
    run_id, seg_id, bob, _ = _seed(session_factory)
    _assign(session_factory, run_id, seg_id, bob, 0, 4)
    token = _claim(client, run_id)
    revision = _lines(client, run_id)[0]["splitRevision"]
    body = _join_at(client, run_id, seg_id, token, revision, 2).json()
    assert [p["speaker"] for p in body["segments"]] == ["S0", "S0"]
    assert _resets(session_factory, seg_id) == [(0, 4)]


def test_join_boundary_leaves_a_ruling_outside_the_merged_range_alone(
    session_factory: sessionmaker[Session],
) -> None:
    # A stale ruling on [4, 5) sits outside [0, 4): it is not the join's to reset.
    run_id, seg_id, bob, _ = _seed(session_factory)
    _assign(session_factory, run_id, seg_id, bob, 4, 5)
    with session_factory() as session:
        seg = session.get(TranscriptSegment, seg_id)
        assert seg is not None
        revision = split_revision(session, seg)
        assert revision is not None
        join_boundary(
            session, segment=seg, expected_pieces_token=_ptok(session, seg),
            word_index=2, expected_revision=revision,
            join_key="join:stale-outside:2", operator="reviewer",
        )
        session.commit()
    assert _resets(session_factory, seg_id) == []


def test_join_boundary_of_the_last_boundary_reaches_the_line_end(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    run_id, seg_id, bob, carol = _seed(session_factory)
    _assign(session_factory, run_id, seg_id, bob, 0, 2)
    _assign(session_factory, run_id, seg_id, carol, 4, 6)
    token = _claim(client, run_id)
    revision = _lines(client, run_id)[0]["splitRevision"]
    body = _join_at(client, run_id, seg_id, token, revision, 4).json()
    assert [(p["text"], p["speaker"]) for p in body["segments"]] == [
        ("One two", "Bob"),
        ("three four five six", "S0"),
    ]
    assert _resets(session_factory, seg_id) == [(4, 6)]


def test_join_boundary_clears_verified_on_the_joined_pieces_only(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    # Slice 3 (Ben, 2026-12-31): a join always clears the verified state of
    # the pieces it changes, with or without resets; this replaces slice 2's
    # keep-when-nothing-moved rule. The piece outside the join keeps its mark.
    run_id, seg_id, bob, _ = _seed(session_factory)
    token = _claim(client, run_id)
    verify = client.post(
        f"/review/{run_id}/segments/{seg_id}/verify",
        data=_verify_data(client, run_id, seg_id, token),
    )
    assert verify.status_code == 200, verify.text
    revision = _lines(client, run_id)[0]["splitRevision"]
    joined = _join_at(client, run_id, seg_id, token, revision, 4).json()
    # Each piece's own mark; the first piece, the line's review target, says
    # whether the whole line is verified (slice 3, High review item 6).
    assert [p["pieceVerified"] for p in joined["segments"]] == [True, False]
    assert [p["verified"] for p in joined["segments"]] == [False, False]
    assert joined["progress"] == {"verified": 0, "total": 1}
    assert joined["undo"]["restoreVerified"] is False
    _assign(session_factory, run_id, seg_id, bob, 2, 4)
    revision = _lines(client, run_id)[0]["splitRevision"]
    cleared = _join_at(client, run_id, seg_id, token, revision, 2).json()
    assert [p["verified"] for p in cleared["segments"]] == [False]
    assert cleared["progress"] == {"verified": 0, "total": 1}


def test_join_boundary_at_a_word_with_no_active_cut_is_drift(
    session_factory: sessionmaker[Session],
) -> None:
    _run_id, seg_id, _, _ = _seed(session_factory)
    with session_factory() as session:
        seg = session.get(TranscriptSegment, seg_id)
        assert seg is not None
        revision = split_revision(session, seg)
        assert revision is not None
        with pytest.raises(SplitDriftError, match="not split at that word"):
            join_boundary(
                session, segment=seg, expected_pieces_token=_ptok(session, seg),
                word_index=3, expected_revision=revision,
                join_key="join:no-cut-here:3", operator="reviewer",
            )


def test_stale_join_boundary_is_a_409_and_writes_nothing(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    run_id, seg_id, bob, _ = _seed(session_factory)
    token = _claim(client, run_id)
    revision = _lines(client, run_id)[0]["splitRevision"]
    _assign(session_factory, run_id, seg_id, bob, 4, 6)  # a newer ruling
    resp = _join_at(client, run_id, seg_id, token, revision, 2)
    assert resp.status_code == 409
    assert [active for _, active, _ in _cuts(session_factory, seg_id)] == [True, True]
    assert _resets(session_factory, seg_id) == []


def test_join_boundary_replay_adopts_and_a_reused_key_elsewhere_conflicts(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    run_id, seg_id, bob, _ = _seed(session_factory)
    _assign(session_factory, run_id, seg_id, bob, 2, 4)
    token = _claim(client, run_id)
    revision = _lines(client, run_id)[0]["splitRevision"]
    first = _join_at(client, run_id, seg_id, token, revision, 2)
    replay = _join_at(client, run_id, seg_id, token, revision, 2)
    assert first.status_code == replay.status_code == 200
    assert replay.json()["segments"] == first.json()["segments"]
    assert "undo" not in replay.json() or replay.json()["undo"] is None
    assert _resets(session_factory, seg_id) == [(2, 4)]  # no second reset
    # The same key for the other boundary is a different join.
    conflict = _join_at(
        client, run_id, seg_id, token, revision, 4, nonce=f"join:{revision}:2"
    )
    assert conflict.status_code == 409
    with session_factory() as session:
        seg = session.get(TranscriptSegment, seg_id)
        assert seg is not None
        with pytest.raises(ConflictingReplayError):
            join_boundary(
                session, segment=seg, expected_pieces_token=_ptok(session, seg),
                word_index=4, expected_revision="x" * 32,
                join_key=f"join:{revision}:2", operator="reviewer",
            )


def test_whole_join_key_replayed_as_a_boundary_join_of_a_two_piece_line_adopts(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    # On a two-piece line the split's toast (a boundary join) and the line's
    # Join control may send the same key: one join, whichever arrives first.
    _run_id, seg_id, _, _ = _seed(session_factory, cuts=(3,))
    with session_factory() as session:
        seg = session.get(TranscriptSegment, seg_id)
        assert seg is not None
        revision = split_revision(session, seg)
        assert revision is not None
        join_split(
            session, segment=seg, expected_pieces_token=_ptok(session, seg),
            expected_revision=revision, join_key="join:shared-key",
            operator="reviewer",
        )
        session.commit()
        result = join_boundary(
            # A replay adopts before any check: the line has no token now.
            session, segment=seg, expected_pieces_token="x" * 32,
            word_index=3, expected_revision=revision,
            join_key="join:shared-key", operator="reviewer",
        )
    assert result.replay is True


# --------------------------------------------------------------------------- #
# undo keeps provenance
# --------------------------------------------------------------------------- #


def test_undo_of_a_boundary_join_restores_the_cut_as_a_system_cut(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    run_id, seg_id, bob, carol = _seed(session_factory)
    _assign(session_factory, run_id, seg_id, bob, 2, 4)
    _assign(session_factory, run_id, seg_id, carol, 4, 6)
    token = _claim(client, run_id)
    before = _lines(client, run_id)
    joined = _join_at(client, run_id, seg_id, token, before[0]["splitRevision"], 2).json()
    undo = joined["undo"]
    assert undo["kind"] == "join" and undo["segmentId"] == str(seg_id)
    resp = _undo_join(client, run_id, token, undo)
    assert resp.status_code == 200, resp.text
    after = resp.json()["segments"]
    assert [(p["text"], p["speaker"]) for p in after] == [
        ("One two", "S0"), ("three four", "Bob"), ("five six", "Carol"),
    ]
    # The restored cut is a new row that keeps the system's provenance.
    assert _cuts(session_factory, seg_id) == [
        (2, False, SYSTEM_CUT_OPERATOR),
        (4, True, SYSTEM_CUT_OPERATOR),
        (2, True, SYSTEM_CUT_OPERATOR),
    ]


def test_undo_of_a_whole_join_restores_each_cut_with_its_own_operator(
    session_factory: sessionmaker[Session],
) -> None:
    # One system cut and one operator cut; a third person joins and undoes.
    _run_id, seg_id, _, _ = _seed(session_factory, cuts=(2,))
    with session_factory() as session:
        seg = session.get(TranscriptSegment, seg_id)
        assert seg is not None
        record_split(session, parent=seg, word_index=4, operator="ana", idempotency_key=None)
        revision = split_revision(session, seg)
        assert revision is not None
        join_split(
            session, segment=seg, expected_pieces_token=_ptok(session, seg),
            expected_revision=revision, join_key="join:whole-prov",
            operator="ben",
        )
        session.commit()
        token = join_revision(session, seg, "join:whole-prov", was_verified=False)
        undo_join(
            session, segment=seg, join_key="join:whole-prov", expected_revision=token,
            operator="ben", grace_seconds=300,
        )
        session.commit()
    active = sorted(
        (word, operator) for word, live, operator in _cuts(session_factory, seg_id) if live
    )
    assert active == [(2, SYSTEM_CUT_OPERATOR), (4, "ana")]


def test_undo_of_an_earlier_boundary_join_after_a_later_one_is_refused(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    # Undo order: once the other boundary is joined too, the first join's undo
    # would restore a piece layout that no longer exists.
    run_id, seg_id, _, _ = _seed(session_factory)
    token = _claim(client, run_id)
    revision = _lines(client, run_id)[0]["splitRevision"]
    first = _join_at(client, run_id, seg_id, token, revision, 2).json()["undo"]
    revision = _lines(client, run_id)[0]["splitRevision"]
    second = _join_at(client, run_id, seg_id, token, revision, 4)
    assert second.status_code == 200, second.text
    resp = _undo_join(client, run_id, token, first)
    assert resp.status_code == 409
    assert len(_lines(client, run_id)) == 1


def test_undo_of_a_boundary_join_after_a_cut_inside_it_is_refused(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    run_id, seg_id, _, _ = _seed(session_factory)
    token = _claim(client, run_id)
    revision = _lines(client, run_id)[0]["splitRevision"]
    undo = _join_at(client, run_id, seg_id, token, revision, 2).json()["undo"]
    with session_factory() as session:
        seg = session.get(TranscriptSegment, seg_id)
        assert seg is not None
        record_split(session, parent=seg, word_index=1, operator="reviewer")
        session.commit()
    resp = _undo_join(client, run_id, token, undo)
    assert resp.status_code == 409
    assert "split again" in resp.json()["detail"]


# --------------------------------------------------------------------------- #
# split route: its undo joins only the cut it made
# --------------------------------------------------------------------------- #


def test_split_undo_names_the_cut_it_made(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    run_id, seg_id, _, _ = _seed(session_factory, cuts=())
    token = _claim(client, run_id)
    resp = client.post(
        f"/review/{run_id}/segments/{seg_id}/split", data={"token": token, "word_index": 3}
    )
    assert resp.status_code == 200, resp.text
    undo = resp.json()["undo"]
    assert undo["kind"] == "split" and undo["wordIndex"] == 3
    joined = _join_at(client, run_id, seg_id, token, undo["revision"], undo["wordIndex"])
    assert joined.status_code == 200, joined.text
    assert [p["text"] for p in joined.json()["segments"]] == [_RAW]
    # An operator's cut stays the operator's.
    assert _cuts(session_factory, seg_id) == [(3, False, CREDS[0])]


# --------------------------------------------------------------------------- #
# review fixes: verification follows the voices, scoped keys, one clock
# --------------------------------------------------------------------------- #


def _add_turns(
    session_factory: sessionmaker[Session], run_id: uuid.UUID,
    turns: list[tuple[float, float, str]],
) -> None:
    with session_factory() as session:
        for i, (start, end, label) in enumerate(turns):
            session.add(DiarizationTurn(
                pipeline_run_id=run_id, turn_index=i, start_seconds=start, end_seconds=end,
                label=label, skip_reason="too_short",
            ))
        session.commit()


def _verify_line(client: TestClient, run_id: uuid.UUID, seg_id: uuid.UUID, token: str) -> None:
    resp = client.post(
        f"/review/{run_id}/segments/{seg_id}/verify",
        data=_verify_data(client, run_id, seg_id, token),
    )
    assert resp.status_code == 200, resp.text


def test_join_that_moves_words_to_another_voice_clears_verified(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    # S0 speaks words 0-3 and S1 words 4-5. Pieces [0, 3) S0, [3, 4) S0 and
    # [4, 6) S1, none ruled. Joining at 4 gives [3, 6) to S1 (most of its
    # time), so word 3 changes voice: the verified mark can't stay.
    run_id, seg_id, _, _ = _seed(session_factory, cuts=(3, 4))
    _add_turns(session_factory, run_id, [(0.0, 1.95, "S0"), (2.0, 3.0, "S1")])
    token = _claim(client, run_id)
    before = _lines(client, run_id)
    assert [p["label"] for p in before] == ["S0", "S0", "S1"]
    _verify_line(client, run_id, seg_id, token)
    revision = _lines(client, run_id)[0]["splitRevision"]
    body = _join_at(client, run_id, seg_id, token, revision, 4).json()
    assert [p["label"] for p in body["segments"]] == ["S0", "S1"]
    assert body["progress"] == {"verified": 0, "total": 1}
    # The pieces hold the marks (slice 3); the line's own mark was never set.
    assert body["undo"]["restoreVerified"] is False


def test_whole_join_of_pieces_in_two_voices_clears_verified(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    run_id, seg_id, _, _ = _seed(session_factory, cuts=(4,))
    _add_turns(session_factory, run_id, [(0.0, 1.95, "S1"), (2.0, 3.0, "S0")])
    token = _claim(client, run_id)
    assert [p["label"] for p in _lines(client, run_id)] == ["S1", "S0"]
    _verify_line(client, run_id, seg_id, token)
    revision = _lines(client, run_id)[0]["splitRevision"]
    resp = client.post(
        f"/review/{run_id}/undo/split",
        data={
            "token": token, "csrf_token": mint_csrf_token(_CSRF_KEY, CSRF_CLAIM),
            "segment_id": str(seg_id), "revision": revision,
            "pieces_token": _pieces_token(client, run_id, seg_id), "nonce": f"join:{revision}:all",
        },
    )
    assert resp.status_code == 200, resp.text
    assert resp.json()["progress"] == {"verified": 0, "total": 1}


def test_join_that_keeps_every_words_voice_still_clears_the_joined_piece(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    # Slice 3 (Ben, 2026-12-31) replaces slice 2's rule, which kept the mark
    # here: a join always clears the verified state of the pieces it changes.
    # The piece outside the join keeps its own.
    run_id, seg_id, _, _ = _seed(session_factory, cuts=(2, 4))
    _add_turns(session_factory, run_id, [(0.0, 1.95, "S0"), (2.0, 3.0, "S1")])
    token = _claim(client, run_id)
    _verify_line(client, run_id, seg_id, token)
    revision = _lines(client, run_id)[0]["splitRevision"]
    body = _join_at(client, run_id, seg_id, token, revision, 2).json()
    assert [p["label"] for p in body["segments"]] == ["S0", "S1"]
    assert [p["verified"] for p in body["segments"]] == [False, True]
    assert body["progress"] == {"verified": 0, "total": 1}


@pytest.mark.parametrize("first", ["boundary", "all"])
def test_two_tabs_joining_one_boundary_and_all_parts_never_adopt_each_other(
    client: TestClient, session_factory: sessionmaker[Session], first: str
) -> None:
    # Both tabs saw the same revision. Each scope has its own key, so the
    # second request is refused as stale instead of replaying the other join.
    run_id, seg_id, _, _ = _seed(session_factory)
    token = _claim(client, run_id)
    revision = _lines(client, run_id)[0]["splitRevision"]

    def join_all() -> Response:
        return client.post(
            f"/review/{run_id}/undo/split",
            data={
                "token": token, "csrf_token": mint_csrf_token(_CSRF_KEY, CSRF_CLAIM),
                "segment_id": str(seg_id), "revision": revision,
                "pieces_token": _pieces_token(client, run_id, seg_id),
                "nonce": f"join:{revision}:all",
            },
        )

    def join_one() -> Response:
        return _join_at(client, run_id, seg_id, token, revision, 2)

    winner, loser = (join_one, join_all) if first == "boundary" else (join_all, join_one)
    assert winner().status_code == 200
    late = loser()
    assert late.status_code == 409
    expected = 2 if first == "boundary" else 1
    assert len(_lines(client, run_id)) == expected


def test_join_boundary_leaves_a_ruling_straddling_the_merged_range_alone(
    session_factory: sessionmaker[Session],
) -> None:
    # Cuts 2, 4, 5: joining at 4 merges [2, 5). A stale ruling on [1, 3) can't
    # match a piece before or after (cut 2 stands), so it is not reset, and
    # the verified mark is kept.
    run_id, seg_id, bob, _ = _seed(session_factory, cuts=(2, 4, 5))
    _assign(session_factory, run_id, seg_id, bob, 1, 3)
    _assign(session_factory, run_id, seg_id, bob, 2, 4)
    with session_factory() as session:
        seg = session.get(TranscriptSegment, seg_id)
        assert seg is not None
        revision = split_revision(session, seg)
        assert revision is not None
        result = join_boundary(
            session, segment=seg, expected_pieces_token=_ptok(session, seg),
            word_index=4, expected_revision=revision,
            join_key="join:straddle:4", operator="reviewer",
        )
        session.commit()
    assert result.resets == 1
    assert _resets(session_factory, seg_id) == [(2, 4)]


def test_undoing_joins_in_reverse_order_is_refused_for_the_earlier_one(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    # Join at 2, join at 4, undo the second: the first join's undo is then
    # refused for good, since the line changed after it.
    run_id, seg_id, _, _ = _seed(session_factory)
    token = _claim(client, run_id)
    revision = _lines(client, run_id)[0]["splitRevision"]
    first = _join_at(client, run_id, seg_id, token, revision, 2).json()["undo"]
    revision = _lines(client, run_id)[0]["splitRevision"]
    second = _join_at(client, run_id, seg_id, token, revision, 4).json()["undo"]
    assert _undo_join(client, run_id, token, second).status_code == 200
    assert len(_lines(client, run_id)) == 2
    resp = _undo_join(client, run_id, token, first)
    assert resp.status_code == 409
    # The second undo wrote a new cut after the first join.
    assert "split again since" in resp.json()["detail"]
    assert len(_lines(client, run_id)) == 2


def test_join_stamp_uses_the_database_clock(
    session_factory: sessionmaker[Session],
) -> None:
    # The cut's created_at is the database's transaction time; the join stamp
    # must come from the same clock, so "split again since" compares like
    # with like.
    _, seg_id, _, _ = _seed(session_factory)
    with session_factory() as session:
        seg = session.get(TranscriptSegment, seg_id)
        assert seg is not None
        revision = split_revision(session, seg)
        assert revision is not None
        join_boundary(
            session, segment=seg, expected_pieces_token=_ptok(session, seg),
            word_index=2, expected_revision=revision,
            join_key="join:clock:2", operator="reviewer",
        )
        db_now = session.execute(select(func.now())).scalar_one()
        joined_at = session.execute(
            select(SegmentSplitBoundary.joined_at).where(
                SegmentSplitBoundary.join_key == "join:clock:2"
            )
        ).scalar_one()
    assert joined_at == db_now


# --------------------------------------------------------------------------- #
# delta review: one clock for the undo window, server-side speaker changes,
# a straddling ruling on a verified line
# --------------------------------------------------------------------------- #


def test_join_undo_window_is_the_database_clock(
    client: TestClient, session_factory: sessionmaker[Session],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The join is stamped by the database, so its window is checked on the
    # database clock too: an app clock running ahead doesn't expire it early.
    from voxint.adjudication import undo as undo_module

    run_id, seg_id, _, _ = _seed(session_factory)
    token = _claim(client, run_id)
    revision = _lines(client, run_id)[0]["splitRevision"]
    undo = _join_at(client, run_id, seg_id, token, revision, 2).json()["undo"]

    class _Later(datetime):
        @classmethod
        def now(cls, tz: tzinfo | None = None) -> "_Later":
            moved = datetime.now(tz) + timedelta(hours=1)
            return cls.fromtimestamp(moved.timestamp(), tz)

    monkeypatch.setattr(undo_module, "datetime", _Later)
    resp = _undo_join(client, run_id, token, undo)
    assert resp.status_code == 200, resp.text


def test_join_undo_deadline_is_the_join_stamp_plus_the_window(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    run_id, seg_id, _, _ = _seed(session_factory)
    token = _claim(client, run_id)
    revision = _lines(client, run_id)[0]["splitRevision"]
    undo = _join_at(client, run_id, seg_id, token, revision, 2).json()["undo"]
    with session_factory() as session:
        joined_at = session.execute(
            select(SegmentSplitBoundary.joined_at).where(
                SegmentSplitBoundary.parent_segment_id == seg_id,
                SegmentSplitBoundary.joined_at.is_not(None),
            )
        ).scalar_one()
    grace = client.app.state.settings.UNDO_GRACE_SECONDS  # type: ignore[attr-defined]
    assert datetime.fromisoformat(undo["expiresAt"]) == joined_at + timedelta(seconds=grace)


def test_a_straddling_ruling_alone_is_not_reset_until_its_cut_joins(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    # Cuts 2, 4, 5 and one stale ruling on [1, 3), which straddles cut 2.
    run_id, seg_id, bob, _ = _seed(session_factory, cuts=(2, 4, 5))
    _assign(session_factory, run_id, seg_id, bob, 1, 3)
    token = _claim(client, run_id)
    _verify_line(client, run_id, seg_id, token)
    revision = _lines(client, run_id)[0]["splitRevision"]
    body = _join_at(client, run_id, seg_id, token, revision, 4).json()
    assert _resets(session_factory, seg_id) == []
    # Slice 3: the join clears only the joined pieces' marks (it used to keep
    # the line's mark when nothing was reset); the pieces either side keep theirs.
    assert [p["pieceVerified"] for p in body["segments"]] == [True, False, True]
    assert [p["verified"] for p in body["segments"]] == [False, False, True]
    assert body["progress"] == {"verified": 0, "total": 1}
    # Joining cut 2 puts [1, 3) inside the merged piece: now it is retired.
    revision = _lines(client, run_id)[0]["splitRevision"]
    assert _join_at(client, run_id, seg_id, token, revision, 2).status_code == 200
    assert _resets(session_factory, seg_id) == [(1, 3)]
    with session_factory() as session:
        assert (seg_id, 1, 3) not in word_range_states(session, run_id)


def test_join_reports_the_speaker_change_it_made(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    # Pieces [0, 3) S0, [3, 4) S0, [4, 6) S1: joining at 4 moves word 3 from
    # S0's voice to S1's. The server says so, from attribution, not names.
    run_id, seg_id, _, _ = _seed(session_factory, cuts=(3, 4))
    _add_turns(session_factory, run_id, [(0.0, 1.95, "S0"), (2.0, 3.0, "S1")])
    token = _claim(client, run_id)
    before = _lines(client, run_id)
    undo = _join_at(client, run_id, seg_id, token, before[0]["splitRevision"], 4).json()["undo"]
    assert undo["speakerChange"] == {
        "kept": before[2]["speaker"], "moved": [before[1]["speaker"]], "pieces": 1,
    }


def test_join_reports_a_ruled_piece_and_nothing_when_no_word_moves(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    run_id, seg_id, bob, _ = _seed(session_factory)
    _assign(session_factory, run_id, seg_id, bob, 2, 4)
    token = _claim(client, run_id)
    before = _lines(client, run_id)
    undo = _join_at(client, run_id, seg_id, token, before[0]["splitRevision"], 2).json()["undo"]
    assert undo["speakerChange"] == {"kept": before[0]["speaker"], "moved": ["Bob"], "pieces": 1}
    revision = _lines(client, run_id)[0]["splitRevision"]
    undo = _join_at(client, run_id, seg_id, token, revision, 4).json()["undo"]
    assert undo["speakerChange"] is None
