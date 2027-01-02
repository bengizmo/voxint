"""Per-piece text and verified state of split lines (plan 2026-12-31-09-54,
slice 3, backend).

Real Postgres (migrated). A line of eight words cut at 2, 4 and 6 (four
pieces, written with ``record_split`` as the automatic voice cuts will be).
Covers the piece writers and routes (trim, no-op, the stale pair, the first-row
race, the limit, marks, verified), the read rule, the line counter, join
compose and undo, cuts inside pieces, the ``effective_text`` cache after every
writer, lines whose cuts no longer derive, and the operator-work predicate.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from httpx import Response
from sqlalchemy import func, select
from sqlalchemy.orm import Session, sessionmaker

from tests.integration.conftest import seed_onboarded
from voxint.adjudication.operator_work import line_has_operator_work, lines_with_operator_work
from voxint.adjudication.piece_state import (
    PieceConflictError,
    PieceTextTooLongError,
    _create_row,
    save_piece_text,
    set_piece_verified,
)
from voxint.adjudication.piece_text import compose, compute_effective_text
from voxint.adjudication.split_join import (
    JOIN_TOO_LONG,
    JoinTooLongError,
    join_boundary,
    join_revision,
    join_split,
    pieces_token,
    split_revision,
    undo_join,
)
from voxint.adjudication.splits import (
    SYSTEM_CUT_OPERATOR,
    CutInEditedPieceError,
    active_cut_indices,
    derive_children,
    record_split,
)
from voxint.adjudication.transcript import TranscriptText, attributed_transcript
from voxint.adjudication.word_marks import effective_marks, record_word_mark
from voxint.api.app import create_app
from voxint.api.csrf import CSRF_CLAIM, mint_csrf_token
from voxint.config import Settings
from voxint.db.models import (
    MAX_CORRECTED_TEXT_CHARS,
    AdjudicationDecision,
    MediaItem,
    PipelineRun,
    RunStatus,
    SegmentPieceState,
    SegmentReviewState,
    SegmentSplitBoundary,
    TranscriptSegment,
    WordMarkAction,
)

CREDS = ("reviewer", "s3cret")
_CSRF_KEY = "piece-state-test-csrf-key"

_NAMES = ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel"]
_WORDS = [
    {"start": i * 0.5, "end": i * 0.5 + 0.4, "word": name if i == 0 else f" {name}"}
    for i, name in enumerate(_NAMES)
]
_RAW = " ".join(_NAMES)


# --------------------------------------------------------------------------- #
# fixtures and helpers
# --------------------------------------------------------------------------- #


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
    session_factory: sessionmaker[Session], cuts: tuple[int, ...] = (2, 4, 6),
) -> tuple[uuid.UUID, uuid.UUID]:
    with session_factory() as session:
        media = MediaItem(source_path=f"incoming/{uuid.uuid4()}.wav")
        session.add(media)
        session.flush()
        run = PipelineRun(media_item_id=media.id, status=RunStatus.COMPLETED.value)
        session.add(run)
        session.flush()
        seg = TranscriptSegment(
            pipeline_run_id=run.id, segment_index=0, start_seconds=0.0, end_seconds=4.0,
            raw_text=_RAW, diarization_label="S0", words=_WORDS,
        )
        session.add(seg)
        session.flush()
        for word in cuts:
            record_split(
                session, parent=seg, word_index=word, operator=SYSTEM_CUT_OPERATOR,
                idempotency_key=f"voice-cut:v1:{run.id}:{seg.id}:{word}:c0",
            )
        session.commit()
        return run.id, seg.id


def _end(session: Session, seg: TranscriptSegment, word_start: int) -> int:
    """The end of the derived piece at ``word_start``, as the editor shows it."""
    return next(
        child.word_end
        for child in derive_children(seg, sorted(active_cut_indices(session, seg.id))) or []
        if child.word_start == word_start
    )


def _ptok(session: Session, seg: TranscriptSegment) -> str:
    """The line's pieces token, as the editor shows it."""
    token = pieces_token(session, seg)
    assert token is not None
    return token


def _claim(client: TestClient, run_id: uuid.UUID) -> str:
    resp = client.post(
        f"/review/{run_id}/claim",
        data={"csrf_token": mint_csrf_token(_CSRF_KEY, CSRF_CLAIM)},
        follow_redirects=False,
    )
    assert resp.status_code == 303
    token: str = resp.headers["location"].split("token=")[1].split("&")[0]
    return token


def _lines(client: TestClient, run_id: uuid.UUID) -> list[dict[str, Any]]:
    resp = client.get(f"/review/{run_id}/labels", headers={"Accept": "application/json"})
    assert resp.status_code == 200, resp.text
    return resp.json()["segments"]  # type: ignore[no-any-return]


def _line_verify(
    client: TestClient, run_id: uuid.UUID, token: str, verified: bool
) -> dict[str, Any]:
    """A line verify's form, with the pieces token the editor shows."""
    data: dict[str, Any] = {
        "rematch_seen": 0, "token": token, "verified": "true" if verified else "false",
    }
    if (pieces := _lines(client, run_id)[0]["piecesToken"]) is not None:
        data["pieces_token"] = pieces
    return data


def _piece(client: TestClient, run_id: uuid.UUID, word_start: int) -> dict[str, Any]:
    return next(p for p in _lines(client, run_id) if p["wordStart"] == word_start)


def _word_end(client: TestClient, run_id: uuid.UUID, word_start: int) -> int:
    """The end of the piece at ``word_start`` as the editor shows it (the
    next word when it shows none there, for a request that must be refused)."""
    piece = next((p for p in _lines(client, run_id) if p["wordStart"] == word_start), None)
    return int(piece["wordEnd"]) if piece is not None else word_start + 1


def _line_token(client: TestClient, run_id: uuid.UUID) -> str:
    """The pieces token the editor shows for the run's line (a placeholder
    when it has none, for a request that must be refused)."""
    token = _lines(client, run_id)[0]["piecesToken"]
    return str(token) if token is not None else "no-pieces-token"


def _csrf() -> str:
    return mint_csrf_token(_CSRF_KEY, CSRF_CLAIM)


def _save(
    client: TestClient, run_id: uuid.UUID, seg_id: uuid.UUID, token: str, word_start: int,
    text: str, *, split_rev: str | None = None, piece_rev: int | None = None,
    word_end: int | None = None, pieces_tok: str | None = None,
) -> Response:
    piece = _piece(client, run_id, word_start) if split_rev is None or piece_rev is None else {}
    resp: Response = client.post(
        f"/review/{run_id}/segments/{seg_id}/pieces/{word_start}/text",
        data={
            "token": token, "csrf_token": _csrf(), "text": text,
            "word_end": word_end if word_end is not None else _word_end(client, run_id, word_start),
            "split_revision": split_rev if split_rev is not None else piece["splitRevision"],
            "piece_revision": piece_rev if piece_rev is not None else piece["pieceRevision"],
            "pieces_token": pieces_tok or _line_token(client, run_id),
        },
    )
    return resp


def _verify_piece(
    client: TestClient, run_id: uuid.UUID, seg_id: uuid.UUID, token: str, word_start: int,
    *, verified: bool = True, split_rev: str | None = None, piece_rev: int | None = None,
    word_end: int | None = None, pieces_tok: str | None = None,
) -> Response:
    piece = _piece(client, run_id, word_start)
    resp: Response = client.post(
        f"/review/{run_id}/segments/{seg_id}/pieces/{word_start}/verify",
        data={
            "token": token, "csrf_token": _csrf(), "rematch_seen": 0,
            "word_end": word_end if word_end is not None else piece["wordEnd"],
            "verified": "true" if verified else "false",
            "split_revision": split_rev if split_rev is not None else piece["splitRevision"],
            "piece_revision": piece_rev if piece_rev is not None else piece["pieceRevision"],
            "pieces_token": pieces_tok or _line_token(client, run_id),
        },
    )
    return resp


def _join(
    client: TestClient, run_id: uuid.UUID, seg_id: uuid.UUID, token: str,
    word_index: int | None,
) -> Response:
    line = _lines(client, run_id)[0]
    revision = line["splitRevision"]
    data: dict[str, Any] = {
        "token": token, "csrf_token": _csrf(), "segment_id": str(seg_id),
        "revision": revision, "pieces_token": line["piecesToken"],
        "nonce": f"join:{revision}:{word_index if word_index is not None else 'all'}",
    }
    if word_index is not None:
        data["word_index"] = word_index
    resp: Response = client.post(f"/review/{run_id}/undo/split", data=data)
    return resp


def _undo_join(
    client: TestClient, run_id: uuid.UUID, token: str, undo: dict[str, Any]
) -> Response:
    resp: Response = client.post(
        f"/review/{run_id}/undo/join",
        data={
            "token": token, "csrf_token": _csrf(), "segment_id": undo["segmentId"],
            "join_key": undo["joinKey"], "revision": undo["revision"],
            "restore_verified": "true" if undo["restoreVerified"] else "false",
        },
    )
    return resp


def _texts(client: TestClient, run_id: uuid.UUID) -> list[str]:
    return [p["text"] for p in _lines(client, run_id)]


def _rows(session_factory: sessionmaker[Session], seg_id: uuid.UUID) -> list[SegmentPieceState]:
    with session_factory() as session:
        return list(
            session.execute(
                select(SegmentPieceState)
                .where(SegmentPieceState.transcript_segment_id == seg_id)
                .order_by(SegmentPieceState.created_at, SegmentPieceState.start_word_index)
            ).scalars()
        )


def _live(session_factory: sessionmaker[Session], seg_id: uuid.UUID) -> list[SegmentPieceState]:
    return [r for r in _rows(session_factory, seg_id) if r.superseded_at is None]


def _review(session_factory: sessionmaker[Session], seg_id: uuid.UUID) -> SegmentReviewState | None:
    with session_factory() as session:
        return session.get(SegmentReviewState, seg_id)


def _assert_cache_fresh(session_factory: sessionmaker[Session], seg_id: uuid.UUID) -> str | None:
    """``effective_text`` equals a fresh recomputation from the live rows."""
    with session_factory() as session:
        seg = session.get(TranscriptSegment, seg_id)
        assert seg is not None
        review = session.get(SegmentReviewState, seg_id)
        cached = review.effective_text if review is not None else None
        assert cached == compute_effective_text(session, seg)
        return cached


# --------------------------------------------------------------------------- #
# composition
# --------------------------------------------------------------------------- #


def test_compose_keeps_recorded_spacing_and_spaces_only_at_corrected_seams() -> None:
    assert compose([("alpha bravo", False), (" charlie", False)]) == "alpha bravo charlie"
    assert compose([("Alpha!", True), (" charlie", False)]) == "Alpha! charlie"
    assert compose([("alpha", False), ("BRAVO", True)]) == "alpha BRAVO"
    assert compose([("  One  ", True), ("Two", True)]) == "One Two"
    # Glued tokens with no correction at the seam join exactly as recorded.
    assert compose([("don", False), ("'t", False)]) == "don't"


# --------------------------------------------------------------------------- #
# the piece text writer and route
# --------------------------------------------------------------------------- #


def test_edit_one_piece_shows_in_the_reading_view_and_downloads_only_for_that_piece(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    run_id, seg_id = _seed(session_factory)
    token = _claim(client, run_id)
    resp = _save(client, run_id, seg_id, token, 2, "  Charlie, Delta!  ")
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["piece"]["text"] == "Charlie, Delta!"  # trimmed
    assert body["piece"]["corrected"] is True
    assert body["piece"]["pieceRevision"] == 1
    assert _texts(client, run_id) == [
        "alpha bravo", "Charlie, Delta!", "echo foxtrot", "golf hotel",
    ]
    assert [p["corrected"] for p in _lines(client, run_id)] == [False, True, False, False]
    with session_factory() as session:
        reading = attributed_transcript(session, run_id, text=TranscriptText.CORRECTED)
        raw = attributed_transcript(session, run_id, text=TranscriptText.RAW)
    assert [ln.text for ln in reading][1] == "Charlie, Delta!"
    assert [ln.text for ln in raw][1] == "charlie delta"  # raw evidence untouched
    txt = client.get(f"/review/{run_id}/export.txt").text
    assert "Charlie, Delta!" in txt and "charlie delta" not in txt
    assert "echo foxtrot" in txt
    assert client.get(f"/review/{run_id}/export.txt", params={"text": "raw"}).text.count(
        "charlie delta"
    ) == 1
    with session_factory() as session:
        seg = session.get(TranscriptSegment, seg_id)
        assert seg is not None and seg.raw_text == _RAW and seg.words == _WORDS
    assert _assert_cache_fresh(session_factory, seg_id) == (
        "alpha bravo Charlie, Delta! echo foxtrot golf hotel"
    )


def test_resaving_the_same_text_is_a_no_op_and_a_revert_keeps_the_row(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    run_id, seg_id = _seed(session_factory)
    token = _claim(client, run_id)
    assert _save(client, run_id, seg_id, token, 4, "Echo Foxtrot").status_code == 200
    again = _save(client, run_id, seg_id, token, 4, " Echo Foxtrot ").json()
    assert again["piece"]["pieceRevision"] == 1  # nothing written
    # The piece's own words are no correction: a revert, the row kept.
    reverted = _save(client, run_id, seg_id, token, 4, "echo foxtrot").json()
    assert reverted["piece"] == {
        "wordStart": 4, "wordEnd": 6, "text": "echo foxtrot", "corrected": False,
        "verified": False, "pieceRevision": 2, "splitRevision": reverted["piece"]["splitRevision"],
    }
    [row] = _live(session_factory, seg_id)
    assert row.corrected_text is None and row.corrected_at is None and row.revision == 2
    assert _assert_cache_fresh(session_factory, seg_id) is None
    # Empty text on an uncorrected piece changes nothing at all.
    empty = _save(client, run_id, seg_id, token, 0, "   ").json()
    assert empty["piece"]["pieceRevision"] == 0
    assert len(_live(session_factory, seg_id)) == 1


def test_a_text_change_clears_the_pieces_verified_mark_only(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    run_id, seg_id = _seed(session_factory)
    token = _claim(client, run_id)
    for start in (0, 2):
        assert _verify_piece(client, run_id, seg_id, token, start).status_code == 200
    assert [p["pieceVerified"] for p in _lines(client, run_id)] == [True, True, False, False]
    _save(client, run_id, seg_id, token, 2, "Charlie")
    assert [p["pieceVerified"] for p in _lines(client, run_id)] == [True, False, False, False]


def test_a_stale_pair_is_a_409_with_the_fresh_piece_and_writes_nothing(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    run_id, seg_id = _seed(session_factory)
    token = _claim(client, run_id)
    seen = _piece(client, run_id, 2)
    # Another tab saves first: the row now has revision 1.
    assert _save(client, run_id, seg_id, token, 2, "Charlie").status_code == 200
    stale = _save(
        client, run_id, seg_id, token, 2, "CHARLIE",
        split_rev=seen["splitRevision"], piece_rev=seen["pieceRevision"],
    )
    assert stale.status_code == 409
    assert stale.json()["detail"] == "This part was changed in another tab. Reload to see it."
    assert stale.json()["piece"]["text"] == "Charlie"
    assert stale.json()["piece"]["pieceRevision"] == 1
    # The pair is checked before no-op detection: a stale no-op is refused too.
    noop = _save(
        client, run_id, seg_id, token, 2, "Charlie",
        split_rev=seen["splitRevision"], piece_rev=0,
    )
    assert noop.status_code == 409
    # A stale verify is refused the same way.
    verify = _verify_piece(client, run_id, seg_id, token, 2, piece_rev=0)
    assert verify.status_code == 409
    [row] = _live(session_factory, seg_id)
    assert row.corrected_text == "Charlie" and row.revision == 1 and row.verified_at is None


def test_the_cuts_changing_in_another_tab_refuses_the_save(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    run_id, seg_id = _seed(session_factory)
    token = _claim(client, run_id)
    seen = _piece(client, run_id, 4)
    assert _join(client, run_id, seg_id, token, 4).status_code == 200  # [2, 6) now
    moved = _save(
        client, run_id, seg_id, token, 4, "Echo",
        split_rev=seen["splitRevision"], piece_rev=seen["pieceRevision"],
    )
    assert moved.status_code == 409
    assert moved.json()["piece"] is None  # no piece starts at word 4 any more
    # A piece that still exists but whose line changed: split revision moved.
    stale = _save(
        client, run_id, seg_id, token, 0, "Alpha",
        split_rev=seen["splitRevision"], piece_rev=0,
    )
    assert stale.status_code == 409
    assert stale.json()["piece"]["text"] == "alpha bravo"
    assert _live(session_factory, seg_id) == []


def test_two_tabs_creating_a_pieces_first_row_get_a_conflict_not_a_500(
    session_factory: sessionmaker[Session],
) -> None:
    _, seg_id = _seed(session_factory)
    with session_factory() as first, session_factory() as second:
        seg1 = first.get(TranscriptSegment, seg_id)
        seg2 = second.get(TranscriptSegment, seg_id)
        assert seg1 is not None and seg2 is not None
        rev = split_revision(first, seg1)
        assert rev is not None
        # The second tab read revision 0 before the first committed its row.
        [_, piece, *_] = derive_children(seg2, [2, 4, 6]) or []
        save_piece_text(
            first, segment=seg1, word_start=2, word_end=_end(first, seg1, 2), text="Charlie",
            expected_split_revision=rev, expected_revision=0,
            expected_pieces_token=_ptok(first, seg1),
        )
        first.commit()
        with pytest.raises(PieceConflictError):
            _create_row(second, seg2, piece)
        second.rollback()
    assert [r.corrected_text for r in _live(session_factory, seg_id)] == ["Charlie"]


def test_piece_text_over_the_limit_is_refused(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    run_id, seg_id = _seed(session_factory)
    token = _claim(client, run_id)
    resp = _save(client, run_id, seg_id, token, 0, "x" * (MAX_CORRECTED_TEXT_CHARS + 1))
    assert resp.status_code == 422
    with session_factory() as session:
        seg = session.get(TranscriptSegment, seg_id)
        assert seg is not None
        rev = split_revision(session, seg)
        assert rev is not None
        with pytest.raises(PieceTextTooLongError):
            save_piece_text(
                session, segment=seg, word_start=0,
                word_end=_end(session, seg, 0), text="x" * (MAX_CORRECTED_TEXT_CHARS + 1),
                expected_split_revision=rev, expected_revision=0,
                expected_pieces_token=_ptok(session, seg),
            )
        at_limit = save_piece_text(
            session, segment=seg, word_start=0,
            word_end=_end(session, seg, 0), text="x" * MAX_CORRECTED_TEXT_CHARS,
            expected_split_revision=rev, expected_revision=0,
            expected_pieces_token=_ptok(session, seg),
        )
        assert at_limit.changed
    assert _live(session_factory, seg_id) == []  # that session never committed


def test_marks_inside_the_edited_piece_clear_and_the_others_stay(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    run_id, seg_id = _seed(session_factory)
    with session_factory() as session:
        for start in (2, 4):  # one in piece 2 ("charlie"), one in piece 3 ("echo")
            record_word_mark(
                session, run_id=run_id, segment_id=seg_id, start=start, end=start + 1,
                action=WordMarkAction.OMIT, operator="reviewer", user_id=None,
                idempotency_key=f"omit-{start}-{uuid.uuid4()}",
            )
        session.commit()
    token = _claim(client, run_id)
    body = _save(client, run_id, seg_id, token, 2, "Charlie Delta").json()
    assert body["marksCleared"] == 1
    with session_factory() as session:
        assert set(effective_marks(session, run_id)) == {(seg_id, 4, 5)}
    # No new mark may be placed on the corrected piece.
    placed = client.post(
        f"/review/{run_id}/segments/{seg_id}/word-marks",
        data={"token": token, "nonce": uuid.uuid4().hex, "action": "omit", "start": 3, "end": 4},
    )
    assert placed.status_code == 409
    assert "edited" in placed.json()["detail"]


# --------------------------------------------------------------------------- #
# verified per piece
# --------------------------------------------------------------------------- #


def test_the_counter_rises_on_the_last_pieces_verify(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    run_id, seg_id = _seed(session_factory)
    token = _claim(client, run_id)
    progress = [
        _verify_piece(client, run_id, seg_id, token, start).json()["progress"]
        for start in (0, 2, 4, 6)
    ]
    assert progress == [{"verified": v, "total": 1} for v in (0, 0, 0, 1)]
    unverified = _verify_piece(client, run_id, seg_id, token, 4, verified=False).json()
    assert unverified["progress"] == {"verified": 0, "total": 1}
    assert unverified["piece"]["verified"] is False
    assert unverified["piece"]["pieceRevision"] == 2  # the row kept, revision raised
    # Verifying a verified piece again changes nothing.
    again = _verify_piece(client, run_id, seg_id, token, 0).json()
    assert again["piece"]["pieceRevision"] == 1


def test_the_lines_own_verify_marks_every_piece(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    run_id, seg_id = _seed(session_factory)
    token = _claim(client, run_id)
    resp = client.post(
        f"/review/{run_id}/segments/{seg_id}/verify",
        data=_line_verify(client, run_id, token, True),
    )
    assert resp.status_code == 200, resp.text
    assert resp.json()["verified"] is True
    assert resp.json()["progress"] == {"verified": 1, "total": 1}
    assert [p["verified"] for p in _lines(client, run_id)] == [True] * 4
    review = _review(session_factory, seg_id)
    assert review is None or review.verified_at is None  # never the line's own mark
    off = client.post(
        f"/review/{run_id}/segments/{seg_id}/verify",
        data=_line_verify(client, run_id, token, False),
    )
    assert off.json()["verified"] is False
    assert [r.verified_at for r in _live(session_factory, seg_id)] == [None] * 4


def test_a_line_whose_cuts_no_longer_derive_keeps_its_own_mark(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    run_id, seg_id = _seed(session_factory)
    with session_factory() as session:
        seg = session.get(TranscriptSegment, seg_id)
        assert seg is not None
        seg.enhanced_text = "Alpha, bravo: a new wording entirely."
        session.commit()
    token = _claim(client, run_id)
    [line] = _lines(client, run_id)
    assert line["wordStart"] is None  # shown whole
    resp = client.post(
        f"/review/{run_id}/segments/{seg_id}/verify",
        data=_line_verify(client, run_id, token, True),
    )
    assert resp.json()["verified"] is True
    review = _review(session_factory, seg_id)
    assert review is not None and review.verified_at is not None
    assert _live(session_factory, seg_id) == []
    # Its piece routes find no piece.
    gone = _save(
        client, run_id, seg_id, token, 2, "X", split_rev=line["splitRevision"], piece_rev=0,
    )
    assert gone.status_code == 409 and gone.json()["piece"] is None


# --------------------------------------------------------------------------- #
# joins and their undo
# --------------------------------------------------------------------------- #


def _two_pieces(session_factory: sessionmaker[Session]) -> tuple[uuid.UUID, uuid.UUID]:
    return _seed(session_factory, cuts=(4,))


def test_a_last_cut_join_writes_the_composed_text_on_the_line_and_the_undo_brings_pieces_back(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    run_id, seg_id = _two_pieces(session_factory)
    token = _claim(client, run_id)
    _save(client, run_id, seg_id, token, 0, "Alpha, Bravo,")
    _verify_piece(client, run_id, seg_id, token, 4)
    before_rows = _live(session_factory, seg_id)
    resp = _join(client, run_id, seg_id, token, 4)
    assert resp.status_code == 200, resp.text
    body = resp.json()
    [line] = body["segments"]
    assert line["text"] == "Alpha, Bravo, echo foxtrot golf hotel"
    assert line["corrected"] is True and line["verified"] is False
    review = _review(session_factory, seg_id)
    assert review is not None and review.corrected_text == line["text"]
    assert _live(session_factory, seg_id) == []
    retired = _rows(session_factory, seg_id)
    assert {r.superseded_by for r in retired} == {f"join:{body['undo']['joinKey']}"}
    assert _assert_cache_fresh(session_factory, seg_id) is None
    undo = body["undo"]
    assert undo is not None  # a composed join still offers its undo
    undone = _undo_join(client, run_id, token, undo)
    assert undone.status_code == 200, undone.text
    pieces = undone.json()["segments"]
    assert [p["text"] for p in pieces] == ["Alpha, Bravo,", "echo foxtrot golf hotel"]
    assert [p["corrected"] for p in pieces] == [True, False]
    assert [p["verified"] for p in pieces] == [False, True]
    restored = _live(session_factory, seg_id)
    assert [(r.corrected_text, r.corrected_at, r.verified_at) for r in restored] == [
        (r.corrected_text, r.corrected_at, r.verified_at) for r in before_rows
    ]
    review = _review(session_factory, seg_id)
    assert review is not None and review.corrected_text is None
    assert _assert_cache_fresh(session_factory, seg_id) == (
        "Alpha, Bravo, echo foxtrot golf hotel"
    )


def test_a_partial_join_writes_one_composed_piece_and_leaves_the_others(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    run_id, seg_id = _seed(session_factory)
    token = _claim(client, run_id)
    _save(client, run_id, seg_id, token, 2, "Charlie!")
    _save(client, run_id, seg_id, token, 6, "Golf Hotel")
    _verify_piece(client, run_id, seg_id, token, 0)
    resp = _join(client, run_id, seg_id, token, 4)  # [2, 4) + [4, 6)
    assert resp.status_code == 200, resp.text
    assert _texts(client, run_id) == ["alpha bravo", "Charlie! echo foxtrot", "Golf Hotel"]
    lines = _lines(client, run_id)
    # Piece 1 keeps its mark; the joined rest are unverified. The first
    # piece is the line's review target, so its `verified` says the line is
    # not done, matching the server's counter (High review item 6).
    assert [p["pieceVerified"] for p in lines] == [True, False, False]
    assert [p["verified"] for p in lines] == [False, False, False]
    assert resp.json()["progress"]["verified"] == 0
    assert [p["corrected"] for p in lines] == [False, True, True]
    live = {(r.start_word_index, r.end_word_index): r for r in _live(session_factory, seg_id)}
    assert set(live) == {(0, 2), (2, 6), (6, 8)}
    assert live[(2, 6)].corrected_text == "Charlie! echo foxtrot"
    assert live[(2, 6)].revision == 1 and live[(2, 6)].verified_at is None
    review = _review(session_factory, seg_id)
    assert review is not None and review.corrected_text is None
    assert _assert_cache_fresh(session_factory, seg_id) == (
        "alpha bravo Charlie! echo foxtrot Golf Hotel"
    )
    undone = _undo_join(client, run_id, token, resp.json()["undo"])
    assert undone.status_code == 200, undone.text
    assert _texts(client, run_id) == ["alpha bravo", "Charlie!", "echo foxtrot", "Golf Hotel"]
    assert _assert_cache_fresh(session_factory, seg_id) == (
        "alpha bravo Charlie! echo foxtrot Golf Hotel"
    )


def test_a_join_with_no_corrected_piece_writes_no_text(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    run_id, seg_id = _seed(session_factory)
    token = _claim(client, run_id)
    _verify_piece(client, run_id, seg_id, token, 2)
    assert _join(client, run_id, seg_id, token, 4).status_code == 200
    assert [r.corrected_text for r in _live(session_factory, seg_id)] == []
    assert _join(client, run_id, seg_id, token, None).status_code == 200
    review = _review(session_factory, seg_id)
    assert review is None or review.corrected_text is None
    assert _texts(client, run_id) == [_RAW]


def test_an_edit_after_a_join_blocks_its_undo_and_the_edit_stays(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    run_id, seg_id = _seed(session_factory)
    token = _claim(client, run_id)
    _save(client, run_id, seg_id, token, 2, "Charlie!")
    undo = _join(client, run_id, seg_id, token, 4).json()["undo"]
    edited = _save(client, run_id, seg_id, token, 2, "Charlie! Echo. Foxtrot.")
    assert edited.status_code == 200
    refused = _undo_join(client, run_id, token, undo)
    assert refused.status_code == 409
    assert refused.json()["detail"] == (
        "This line's text was edited since the join, so it can't be undone."
    )
    assert _texts(client, run_id) == ["alpha bravo", "Charlie! Echo. Foxtrot.", "golf hotel"]


def test_an_edit_of_the_joined_line_blocks_a_last_cut_undo(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    run_id, seg_id = _two_pieces(session_factory)
    token = _claim(client, run_id)
    _save(client, run_id, seg_id, token, 4, "Echo")
    undo = _join(client, run_id, seg_id, token, 4).json()["undo"]
    edit = client.post(
        f"/review/{run_id}/segments/{seg_id}/text",
        data={"token": token, "text": "Alpha bravo charlie delta. Echo!"},
    )
    assert edit.status_code == 200, edit.text
    refused = _undo_join(client, run_id, token, undo)
    assert refused.status_code == 409
    assert "edited since the join" in refused.json()["detail"]
    assert _texts(client, run_id) == ["Alpha bravo charlie delta. Echo!"]


def test_a_verify_on_the_joined_piece_does_not_block_the_undo(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    run_id, seg_id = _seed(session_factory)
    token = _claim(client, run_id)
    _save(client, run_id, seg_id, token, 2, "Charlie!")
    undo = _join(client, run_id, seg_id, token, 4).json()["undo"]
    assert _verify_piece(client, run_id, seg_id, token, 2).status_code == 200
    undone = _undo_join(client, run_id, token, undo)
    assert undone.status_code == 200, undone.text
    # The undo drops the joined piece's mark and brings the two pieces back.
    assert [p["verified"] for p in undone.json()["segments"]] == [False] * 4
    assert _texts(client, run_id)[1:3] == ["Charlie!", "echo foxtrot"]


def test_an_over_long_join_is_refused_and_writes_nothing(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    run_id, seg_id = _seed(session_factory)
    token = _claim(client, run_id)
    half = MAX_CORRECTED_TEXT_CHARS // 2
    _save(client, run_id, seg_id, token, 2, "c" * half)
    _save(client, run_id, seg_id, token, 4, "e" * half)  # plus the space: one over
    with session_factory() as session:
        rulings_before = session.execute(
            select(func.count()).select_from(AdjudicationDecision)
        ).scalar_one()
    rows_before = [(r.id, r.revision, r.superseded_at) for r in _rows(session_factory, seg_id)]
    resp = _join(client, run_id, seg_id, token, 4)
    assert resp.status_code == 409
    assert resp.json()["detail"] == JOIN_TOO_LONG
    assert JOIN_TOO_LONG == (
        "The edited text of these parts is too long to join into one line. "
        "Shorten one of them first."
    )
    with session_factory() as session:
        assert session.execute(
            select(func.count()).select_from(SegmentSplitBoundary).where(
                SegmentSplitBoundary.parent_segment_id == seg_id,
                SegmentSplitBoundary.joined_at.is_not(None),
            )
        ).scalar_one() == 0
        assert session.execute(
            select(func.count()).select_from(AdjudicationDecision)
        ).scalar_one() == rulings_before
    assert [(r.id, r.revision, r.superseded_at) for r in _rows(session_factory, seg_id)] == (
        rows_before
    )
    # The function refuses before any write as well (Join all parts too).
    with session_factory() as session:
        seg = session.get(TranscriptSegment, seg_id)
        assert seg is not None
        rev = split_revision(session, seg)
        assert rev is not None
        with pytest.raises(JoinTooLongError):
            join_split(session, segment=seg,
                       expected_pieces_token=_ptok(session, seg),
                       expected_revision=rev, join_key="join:x:all",
                       operator="reviewer")
        assert not session.new and not session.dirty


def test_superseded_rows_stay_dead_after_a_re_split(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    run_id, seg_id = _two_pieces(session_factory)
    token = _claim(client, run_id)
    _save(client, run_id, seg_id, token, 4, "Echo!")
    assert _join(client, run_id, seg_id, token, 4).status_code == 200
    # Clear the composed line correction, then cut at the same word again.
    cleared = client.post(
        f"/review/{run_id}/segments/{seg_id}/text", data={"token": token, "text": ""},
    )
    assert cleared.status_code == 200
    split = client.post(
        f"/review/{run_id}/segments/{seg_id}/split",
        data={"token": token, "word_index": 4, "nonce": "re-split-at-4"},
    )
    assert split.status_code == 200, split.text
    assert _texts(client, run_id) == ["alpha bravo charlie delta", "echo foxtrot golf hotel"]
    assert _live(session_factory, seg_id) == []


def test_join_revision_binds_the_retired_piece_rows(
    session_factory: sessionmaker[Session],
) -> None:
    _, seg_id = _seed(session_factory)
    with session_factory() as session:
        seg = session.get(TranscriptSegment, seg_id)
        assert seg is not None
        rev = split_revision(session, seg)
        assert rev is not None
        save_piece_text(
            session, segment=seg, word_start=2, word_end=_end(session, seg, 2), text="Charlie!",
            expected_split_revision=rev, expected_revision=0,
            expected_pieces_token=_ptok(session, seg),
        )
        join_boundary(session, segment=seg,
                      expected_pieces_token=_ptok(session, seg),
                      word_index=4, expected_revision=rev,
                      join_key="join:k:4", operator="reviewer")
        token = join_revision(session, seg, "join:k:4", was_verified=False)
        [source] = [
            r for r in session.execute(select(SegmentPieceState)).scalars()
            if r.superseded_by == "join:join:k:4"  # prefixed by kind
        ]
        source.revision += 1  # never written in practice: a retired row is fixed
        session.flush()
        assert join_revision(session, seg, "join:k:4", was_verified=False) != token
        session.rollback()


# --------------------------------------------------------------------------- #
# cuts inside pieces
# --------------------------------------------------------------------------- #


def test_a_cut_inside_a_corrected_piece_is_refused_and_inside_a_verified_one_retires_it(
    session_factory: sessionmaker[Session],
) -> None:
    run_id, seg_id = _seed(session_factory, cuts=(4,))
    with session_factory() as session:
        seg = session.get(TranscriptSegment, seg_id)
        assert seg is not None
        rev = split_revision(session, seg)
        assert rev is not None
        save_piece_text(session, segment=seg, word_start=0,
                        word_end=_end(session, seg, 0), text="Alpha Bravo",
                        expected_split_revision=rev, expected_revision=0,
                        expected_pieces_token=_ptok(session, seg))
        set_piece_verified(session, segment=seg, word_start=4,
                           word_end=_end(session, seg, 4), verified=True,
                           expected_split_revision=rev, expected_revision=0,
                           expected_pieces_token=_ptok(session, seg))
        session.commit()
    with session_factory() as session:
        seg = session.get(TranscriptSegment, seg_id)
        assert seg is not None
        with pytest.raises(CutInEditedPieceError):
            record_split(session, parent=seg, word_index=2, operator="reviewer")
        session.rollback()
    with session_factory() as session:
        seg = session.get(TranscriptSegment, seg_id)
        assert seg is not None
        assert record_split(session, parent=seg, word_index=6, operator=SYSTEM_CUT_OPERATOR,
                            idempotency_key=f"voice-cut:v1:{run_id}:{seg_id}:6:c1")
        session.commit()
    rows = _rows(session_factory, seg_id)
    verified = next(r for r in rows if r.start_word_index == 4)
    assert verified.superseded_by == f"split:voice-cut:v1:{run_id}:{seg_id}:6:c1"
    assert [(r.start_word_index, r.corrected_text) for r in _live(session_factory, seg_id)] == [
        (0, "Alpha Bravo")
    ]
    assert _assert_cache_fresh(session_factory, seg_id) == (
        "Alpha Bravo echo foxtrot golf hotel"
    )


def test_the_split_route_refuses_a_cut_inside_an_edited_piece(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    run_id, seg_id = _two_pieces(session_factory)
    token = _claim(client, run_id)
    _save(client, run_id, seg_id, token, 4, "Echo Foxtrot Golf Hotel")
    # The route keeps one cut per line for now, so the cut at 4 is the only
    # one; the writer guard is what the next slices rely on.
    with session_factory() as session:
        seg = session.get(TranscriptSegment, seg_id)
        assert seg is not None
        with pytest.raises(CutInEditedPieceError, match="Clear the changes on this part first"):
            record_split(session, parent=seg, word_index=6, operator="reviewer")


# --------------------------------------------------------------------------- #
# the effective_text cache after every writer
# --------------------------------------------------------------------------- #


def test_effective_text_matches_a_fresh_recomputation_after_every_writer(
    session_factory: sessionmaker[Session],
) -> None:
    _, seg_id = _seed(session_factory)

    def step(write: Any) -> str | None:
        with session_factory() as session:
            seg = session.get(TranscriptSegment, seg_id)
            assert seg is not None
            write(session, seg)
            session.commit()
        return _assert_cache_fresh(session_factory, seg_id)

    def piece_text(word_start: int, text: str) -> Any:
        def write(session: Session, seg: TranscriptSegment) -> None:
            rev = split_revision(session, seg)
            assert rev is not None
            row = session.execute(
                select(SegmentPieceState).where(
                    SegmentPieceState.transcript_segment_id == seg.id,
                    SegmentPieceState.start_word_index == word_start,
                    SegmentPieceState.superseded_at.is_(None),
                )
            ).scalar_one_or_none()
            save_piece_text(
                session, segment=seg, word_start=word_start,
                word_end=_end(session, seg, word_start), text=text,
                expected_split_revision=rev,
                expected_revision=row.revision if row is not None else 0,
                expected_pieces_token=_ptok(session, seg),
            )
        return write

    assert step(piece_text(2, "Charlie")) == "alpha bravo Charlie echo foxtrot golf hotel"

    def join_at(word: int, key: str) -> Any:
        def write(session: Session, seg: TranscriptSegment) -> None:
            rev = split_revision(session, seg)
            assert rev is not None
            join_boundary(session, segment=seg,
                          expected_pieces_token=_ptok(session, seg),
                          word_index=word, expected_revision=rev,
                          join_key=key, operator="reviewer")
        return write

    assert step(join_at(4, "join:a:4")) == "alpha bravo Charlie echo foxtrot golf hotel"
    assert step(piece_text(6, "Golf!")) == "alpha bravo Charlie echo foxtrot Golf!"

    def undo(key: str) -> Any:
        def write(session: Session, seg: TranscriptSegment) -> None:
            undo_join(
                session, segment=seg, join_key=key,
                expected_revision=join_revision(session, seg, key, was_verified=False),
                operator="reviewer", grace_seconds=600,
            )
        return write

    assert step(undo("join:a:4")) == "alpha bravo Charlie echo foxtrot Golf!"
    assert step(piece_text(2, "")) == "alpha bravo charlie delta echo foxtrot Golf!"

    def split_at(word: int) -> Any:
        def write(session: Session, seg: TranscriptSegment) -> None:
            record_split(session, parent=seg, word_index=word, operator="reviewer")
        return write

    assert step(split_at(1)) == "alpha bravo charlie delta echo foxtrot Golf!"

    def join_all(key: str) -> Any:
        def write(session: Session, seg: TranscriptSegment) -> None:
            rev = split_revision(session, seg)
            assert rev is not None
            join_split(session, segment=seg,
                       expected_pieces_token=_ptok(session, seg),
                       expected_revision=rev, join_key=key,
                       operator="reviewer")
        return write

    # A last-cut join moves the text to the line's own correction: no pieces.
    assert step(join_all("join:b:all")) is None
    review = _review(session_factory, seg_id)
    assert review is not None
    assert review.corrected_text == "alpha bravo charlie delta echo foxtrot Golf!"


# --------------------------------------------------------------------------- #
# the slice 5 freeze predicate
# --------------------------------------------------------------------------- #


def test_any_live_piece_row_is_operator_work(
    session_factory: sessionmaker[Session],
) -> None:
    run_id, seg_id = _seed(session_factory)
    _, untouched = _seed(session_factory)
    with session_factory() as session:
        seg = session.get(TranscriptSegment, seg_id)
        assert seg is not None
        # System cuts alone are not operator work.
        assert not line_has_operator_work(session, seg)
        rev = split_revision(session, seg)
        assert rev is not None
        # A verified-only row counts.
        set_piece_verified(session, segment=seg, word_start=2,
                           word_end=_end(session, seg, 2), verified=True,
                           expected_split_revision=rev, expected_revision=0,
                           expected_pieces_token=_ptok(session, seg))
        assert line_has_operator_work(session, seg)
        # Still counts after the mark is taken off: the row stays live.
        set_piece_verified(session, segment=seg, word_start=2,
                           word_end=_end(session, seg, 2), verified=False,
                           expected_split_revision=rev, expected_revision=1,
                           expected_pieces_token=_ptok(session, seg))
        assert lines_with_operator_work(session, run_id) == {seg_id}
        other = session.get(TranscriptSegment, untouched)
        assert other is not None and not line_has_operator_work(session, other)
        # An operator's own cut counts; so does a join.
        record_split(session, parent=other, word_index=1, operator="reviewer")
        assert line_has_operator_work(session, other)
        session.rollback()


def test_a_join_tombstone_is_operator_work(session_factory: sessionmaker[Session]) -> None:
    _, seg_id = _seed(session_factory)
    with session_factory() as session:
        seg = session.get(TranscriptSegment, seg_id)
        assert seg is not None
        rev = split_revision(session, seg)
        assert rev is not None
        join_boundary(session, segment=seg,
                      expected_pieces_token=_ptok(session, seg),
                      word_index=4, expected_revision=rev,
                      join_key="join:t:4", operator="reviewer")
        # The join's resets are rulings too, but the tombstone alone freezes it.
        assert line_has_operator_work(session, seg)
        session.rollback()


@pytest.mark.parametrize("fmt", ["txt", "md", "srt", "vtt", "json"])
def test_every_download_shows_the_corrected_piece_and_not_its_words(
    client: TestClient, session_factory: sessionmaker[Session], fmt: str
) -> None:
    run_id, seg_id = _seed(session_factory)
    token = _claim(client, run_id)
    assert _save(client, run_id, seg_id, token, 2, "Charlie Dee").status_code == 200
    resp = client.get(f"/review/{run_id}/export.{fmt}")
    assert resp.status_code == 200, resp.text
    body = resp.text
    assert "Charlie Dee" in body
    assert "charlie" not in body and "delta" not in body
    for other in ("alpha", "bravo", "echo", "foxtrot", "golf", "hotel"):
        assert other in body


def test_a_restart_that_deletes_segments_counts_the_pieces_work(
    session_factory: sessionmaker[Session],
) -> None:
    from voxint.db.models import Stage
    from voxint.ingest.service import restart_impact, review_work_line_count

    run_id, seg_id = _seed(session_factory)
    with session_factory() as session:
        seg = session.get(TranscriptSegment, seg_id)
        assert seg is not None
        rev = split_revision(session, seg)
        assert rev is not None
        save_piece_text(session, segment=seg, word_start=2,
                        word_end=_end(session, seg, 2), text="Charlie",
                        expected_split_revision=rev, expected_revision=0,
                        expected_pieces_token=_ptok(session, seg))
        for start in (4, 6):
            set_piece_verified(session, segment=seg, word_start=start,
                               word_end=_end(session, seg, start), verified=True,
                               expected_split_revision=rev, expected_revision=0,
                               expected_pieces_token=_ptok(session, seg))
        session.commit()
    with session_factory() as session:
        impact = restart_impact(session, run_id, from_stage=Stage.TRANSCRIBE)
        assert impact.corrections == 1
        assert impact.verifications == 2
        assert review_work_line_count(session, run_id) == 1


# --------------------------------------------------------------------------- #
# High review round 1: re-enhancement, stale tabs, ranges, the first-row race
# --------------------------------------------------------------------------- #


def _reword(session_factory: sessionmaker[Session], seg_id: uuid.UUID) -> None:
    """New clean-up text, as a re-enhance writes: the line's pieces stop deriving."""
    with session_factory() as session:
        seg = session.get(TranscriptSegment, seg_id)
        assert seg is not None
        seg.enhanced_text = "Alpha, bravo: a new wording entirely."
        seg.correction_trace = {"version": 1, "input_base": "llm", "entries": []}
        seg.corrector_version = 1
        session.commit()


def test_join_all_recovers_the_edits_of_a_line_whose_pieces_no_longer_derive(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    run_id, seg_id = _seed(session_factory)
    token = _claim(client, run_id)
    assert _save(client, run_id, seg_id, token, 2, "Charlie, Delta!").status_code == 200
    _reword(session_factory, seg_id)
    # A one-cut join can't compose the edits: it is refused, nothing written.
    partial = _join(client, run_id, seg_id, token, 4)
    assert partial.status_code == 409
    assert "can only be joined all together" in partial.json()["detail"]
    assert [r.corrected_text for r in _live(session_factory, seg_id)] == ["Charlie, Delta!"]
    # Join all composes the edit with the stored words: the way out.
    resp = _join(client, run_id, seg_id, token, None)
    assert resp.status_code == 200, resp.text
    review = _review(session_factory, seg_id)
    assert review is not None
    assert review.corrected_text == "alpha bravo Charlie, Delta! echo foxtrot golf hotel"
    assert _live(session_factory, seg_id) == []
    assert _texts(client, run_id) == ["alpha bravo Charlie, Delta! echo foxtrot golf hotel"]
    assert _assert_cache_fresh(session_factory, seg_id) is None


def test_join_all_over_a_line_correction_is_refused_and_says_how_to_go_on(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    run_id, seg_id = _seed(session_factory)
    token = _claim(client, run_id)
    assert _save(client, run_id, seg_id, token, 2, "Charlie!").status_code == 200
    # A line correction from before the split (legacy data): hidden while split.
    with session_factory() as session:
        review = session.get(SegmentReviewState, seg_id)
        assert review is not None
        review.corrected_text = "An older line edit."
        review.corrected_at = datetime.now(UTC)
        session.commit()
    resp = _join(client, run_id, seg_id, token, None)
    assert resp.status_code == 409
    assert "Clear the edits on its parts first" in resp.json()["detail"]
    review = _review(session_factory, seg_id)
    assert review is not None and review.corrected_text == "An older line edit."
    assert [r.corrected_text for r in _live(session_factory, seg_id)] == ["Charlie!"]
    with session_factory() as session:
        assert session.execute(
            select(func.count()).select_from(SegmentSplitBoundary).where(
                SegmentSplitBoundary.parent_segment_id == seg_id,
                SegmentSplitBoundary.joined_at.is_not(None),
            )
        ).scalar_one() == 0


def _with_upstream_stages(session_factory: sessionmaker[Session], run_id: uuid.UUID) -> None:
    from voxint.db.models import Stage, StageRun, StageStatus

    with session_factory() as session:
        for stage in (Stage.TRANSCRIBE, Stage.DIARIZE_EMBED):
            session.add(StageRun(
                pipeline_run_id=run_id, stage=stage.value, status=StageStatus.COMPLETED.value,
            ))
        session.commit()


@pytest.mark.parametrize("from_stage", ["diarize_embed", "enhance_match"])
def test_a_restart_keeps_the_clean_up_text_of_a_line_with_edited_pieces(
    client: TestClient, session_factory: sessionmaker[Session], from_stage: str
) -> None:
    from voxint.db.models import Stage
    from voxint.ingest.service import restart_run

    run_id, seg_id = _seed(session_factory)
    token = _claim(client, run_id)
    assert _save(client, run_id, seg_id, token, 2, "Charlie!").status_code == 200
    _with_upstream_stages(session_factory, run_id)
    with session_factory() as session:
        plain = TranscriptSegment(
            pipeline_run_id=run_id, segment_index=1, start_seconds=4.0, end_seconds=8.0,
            raw_text=_RAW, diarization_label="S0", words=_WORDS,
        )
        session.add(plain)
        session.commit()
        plain_id = plain.id
    with session_factory() as session:
        for sid in (seg_id, plain_id):
            seg = session.get(TranscriptSegment, sid)
            assert seg is not None
            # Whitespace-only clean-up text: the pieces still derive.
            seg.enhanced_text = f" {_RAW} "
            seg.corrector_version = 1
        session.commit()
    with session_factory() as session:
        restart_run(session, run_id, from_stage=Stage(from_stage), acknowledge_editorial=True)
        session.commit()
    with session_factory() as session:
        seg = session.get(TranscriptSegment, seg_id)
        assert seg is not None
        assert seg.enhanced_text == f" {_RAW} " and seg.corrector_version == 1
        # A line without piece edits is reset as before.
        other = session.get(TranscriptSegment, plain_id)
        assert other is not None
        assert other.enhanced_text is None and other.corrector_version is None
    # The warning's claim holds: the edited piece still shows in the default view.
    with session_factory() as session:
        texts = [
            ln.text
            for ln in attributed_transcript(session, run_id, text=TranscriptText.CORRECTED)
        ]
    assert "Charlie!" in texts
    assert _assert_cache_fresh(session_factory, seg_id) == (
        "alpha bravo Charlie! echo foxtrot golf hotel"
    )


def test_the_enhance_stage_leaves_a_line_with_edited_pieces_as_it_is(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    from tests.fakes import FakeLLM
    from tests.integration.test_enhance_match_corrections import GENERIC, build_ctx
    from voxint.pipeline.stages import enhance_match

    run_id, seg_id = _seed(session_factory)
    token = _claim(client, run_id)
    assert _save(client, run_id, seg_id, token, 6, "Golf Hotel.").status_code == 200
    # A second line of the same run, with no edits, that the stage rewrites.
    with session_factory() as session:
        other = TranscriptSegment(
            pipeline_run_id=run_id, segment_index=1, start_seconds=4.0, end_seconds=8.0,
            raw_text="india juliet", diarization_label="S0",
        )
        session.add(other)
        session.commit()
        other_id = other.id
    with session_factory() as session:
        enhance_match.run(build_ctx(FakeLLM(), GENERIC), session, run_id)
        session.commit()
    with session_factory() as session:
        seg = session.get(TranscriptSegment, seg_id)
        assert seg is not None and seg.enhanced_text is None and seg.correction_trace == []
        rewritten = session.get(TranscriptSegment, other_id)
        assert rewritten is not None and rewritten.enhanced_text == "India juliet"
    assert _assert_cache_fresh(session_factory, seg_id) == (
        "alpha bravo charlie delta echo foxtrot Golf Hotel."
    )


def test_a_line_verify_from_a_stale_tab_is_refused_and_writes_nothing(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    run_id, seg_id = _seed(session_factory)
    token = _claim(client, run_id)
    stale = _line_verify(client, run_id, token, True)
    # Another tab edits piece 2, which clears its mark.
    assert _save(client, run_id, seg_id, token, 2, "Charlie").status_code == 200
    resp = client.post(f"/review/{run_id}/segments/{seg_id}/verify", data=stale)
    assert resp.status_code == 409
    assert "changed in another tab" in resp.json()["detail"]
    assert [r.verified_at for r in _live(session_factory, seg_id)] == [None]
    # No token at all is refused the same way.
    bare = {k: v for k, v in stale.items() if k != "pieces_token"}
    assert client.post(
        f"/review/{run_id}/segments/{seg_id}/verify", data=bare
    ).status_code == 409
    # A fresh token works, and the answer's token carries the next write.
    fresh = client.post(
        f"/review/{run_id}/segments/{seg_id}/verify",
        data=_line_verify(client, run_id, token, True),
    )
    assert fresh.status_code == 200, fresh.text
    again = client.post(
        f"/review/{run_id}/segments/{seg_id}/verify",
        data={**stale, "verified": "false", "pieces_token": fresh.json()["piecesToken"]},
    )
    assert again.status_code == 200, again.text
    assert [r.verified_at for r in _live(session_factory, seg_id)] == [None] * 4


def test_a_join_from_a_stale_tab_keeps_the_mark_another_tab_set(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    run_id, seg_id = _seed(session_factory)
    token = _claim(client, run_id)
    line = _lines(client, run_id)[0]
    assert _verify_piece(client, run_id, seg_id, token, 2).status_code == 200
    resp = client.post(
        f"/review/{run_id}/undo/split",
        data={
            "token": token, "csrf_token": _csrf(), "segment_id": str(seg_id),
            "revision": line["splitRevision"], "pieces_token": line["piecesToken"],
            "nonce": f"join:{line['splitRevision']}:4", "word_index": 4,
        },
    )
    assert resp.status_code == 409
    assert "changed in another tab" in resp.json()["detail"]
    [row] = _live(session_factory, seg_id)
    assert row.verified_at is not None and row.superseded_at is None


def test_a_piece_write_for_a_range_the_line_no_longer_has_is_refused(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    run_id, seg_id = _seed(session_factory)
    token = _claim(client, run_id)
    assert _join(client, run_id, seg_id, token, 4).status_code == 200  # [2, 6) now
    piece = _piece(client, run_id, 2)
    assert piece["wordEnd"] == 6
    # The pair is current; the range is the one an older snapshot showed.
    text = _save(
        client, run_id, seg_id, token, 2, "Charlie!", split_rev=piece["splitRevision"],
        piece_rev=piece["pieceRevision"], word_end=4,
    )
    assert text.status_code == 409
    verify = _verify_piece(client, run_id, seg_id, token, 2, word_end=4)
    assert verify.status_code == 409
    assert _live(session_factory, seg_id) == []


def test_a_second_tabs_first_row_insert_waits_then_gets_a_conflict(
    session_factory: sessionmaker[Session],
) -> None:
    import threading
    import time

    from sqlalchemy import text as sql_text

    _, seg_id = _seed(session_factory)
    outcome: list[BaseException | None] = []
    with session_factory() as first, session_factory() as watcher:
        seg1 = first.get(TranscriptSegment, seg_id)
        assert seg1 is not None
        [_, piece, *_] = derive_children(seg1, [2, 4, 6]) or []
        _create_row(first, seg1, piece)  # uncommitted
        holder = first.execute(sql_text("SELECT pg_backend_pid()")).scalar_one()

        def second_tab() -> None:
            with session_factory() as second:
                seg2 = second.get(TranscriptSegment, seg_id)
                assert seg2 is not None
                try:
                    _create_row(second, seg2, piece)
                    outcome.append(None)
                except PieceConflictError as exc:
                    outcome.append(exc)
                second.rollback()

        thread = threading.Thread(target=second_tab)
        thread.start()
        # Wait (bounded) until PostgreSQL shows a backend blocked by the
        # first session: the second insert is then really waiting on it.
        blocked = False
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            blocked = bool(watcher.execute(
                sql_text(
                    "SELECT count(*) FROM pg_stat_activity"
                    " WHERE :holder = ANY(pg_blocking_pids(pid))"
                ),
                {"holder": holder},
            ).scalar_one())
            watcher.rollback()
            if blocked:
                break
            time.sleep(0.05)
        assert blocked, "the second insert never waited on the first"
        assert not outcome  # still waiting
        first.commit()
    thread.join(timeout=10.0)
    assert not thread.is_alive()
    assert len(outcome) == 1 and isinstance(outcome[0], PieceConflictError)
    assert len(_live(session_factory, seg_id)) == 1


# --------------------------------------------------------------------------- #
# High review round 2
# --------------------------------------------------------------------------- #


def _edit_between_reads(
    monkeypatch: pytest.MonkeyPatch, session_factory: sessionmaker[Session],
    seg_id: uuid.UUID,
) -> list[bool]:
    """Commit a piece edit from a second session just before the editor state
    reads its pieces tokens: after the lines were read, the interleaving the
    one-snapshot read must make harmless."""
    import voxint.api.transcript_view as transcript_view
    from voxint.adjudication.split_join import pieces_tokens as real
    fired: list[bool] = []

    def racing(session: Session, run_id: uuid.UUID, segment_id: uuid.UUID | None = None) -> Any:
        if not fired:
            fired.append(True)
            with session_factory() as other:
                seg = other.get(TranscriptSegment, seg_id)
                assert seg is not None
                rev = split_revision(other, seg)
                assert rev is not None
                save_piece_text(
                    other, segment=seg, word_start=2, word_end=4, text="Charlie",
                    expected_split_revision=rev, expected_revision=0,
                    expected_pieces_token=_ptok(other, seg),
                )
                other.commit()
        return real(session, run_id, segment_id)

    monkeypatch.setattr(transcript_view, "pieces_tokens", racing)
    return fired


def test_a_refetch_pairs_its_text_with_the_token_of_the_same_snapshot(
    client: TestClient, session_factory: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    run_id, seg_id = _seed(session_factory)
    token = _claim(client, run_id)
    before = _lines(client, run_id)[0]["piecesToken"]
    fired = _edit_between_reads(monkeypatch, session_factory, seg_id)
    resp = client.get(f"/review/{run_id}/labels", headers={"Accept": "application/json"})
    assert resp.status_code == 200, resp.text
    assert fired == [True]
    segments = resp.json()["segments"]
    # The text read before the edit, and the token of that same state.
    assert segments[1]["text"] == "charlie delta"
    assert {s["piecesToken"] for s in segments} == {before}
    # So a verify from that page can't take in the edit it never showed.
    stale = client.post(
        f"/review/{run_id}/segments/{seg_id}/verify",
        data={"rematch_seen": 0, "token": token, "verified": "true", "pieces_token": before},
    )
    assert stale.status_code == 409
    assert [r.verified_at for r in _live(session_factory, seg_id)] == [None]


def test_the_editor_page_pairs_its_text_with_the_token_of_the_same_snapshot(
    client: TestClient, session_factory: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    run_id, seg_id = _seed(session_factory)
    before = _lines(client, run_id)[0]["piecesToken"]
    with session_factory() as session:
        run = session.get(PipelineRun, run_id)
        assert run is not None
        media_id = run.media_item_id
    fired = _edit_between_reads(monkeypatch, session_factory, seg_id)
    page = client.get(f"/media/{media_id}/editor")
    assert page.status_code == 200, page.text
    assert fired == [True]
    assert before in page.text
    assert "Charlie" not in page.text
    # The edit did land: a fresh read shows it with a new token.
    fresh = _lines(client, run_id)
    assert fresh[1]["text"] == "Charlie" and fresh[0]["piecesToken"] != before


def test_a_verify_from_before_a_join_all_is_refused_and_the_line_stays_unverified(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    run_id, seg_id = _seed(session_factory)
    token = _claim(client, run_id)
    stale = _line_verify(client, run_id, token, True)  # tab A, split view
    assert _save(client, run_id, seg_id, token, 2, "Charlie").status_code == 200
    assert _join(client, run_id, seg_id, token, None).status_code == 200  # tab B
    resp = client.post(f"/review/{run_id}/segments/{seg_id}/verify", data=stale)
    assert resp.status_code == 409
    assert "changed in another tab" in resp.json()["detail"]
    review = _review(session_factory, seg_id)
    assert review is not None and review.verified_at is None
    assert review.corrected_text == "alpha bravo Charlie echo foxtrot golf hotel"


def test_a_piece_of_a_line_with_its_own_edit_takes_no_text_but_can_be_cleared(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    run_id, seg_id = _seed(session_factory)
    token = _claim(client, run_id)
    assert _save(client, run_id, seg_id, token, 4, "Echo!").status_code == 200
    with session_factory() as session:
        review = session.get(SegmentReviewState, seg_id)
        assert review is not None
        review.corrected_text = "An older line edit."
        review.corrected_at = datetime.now(UTC)
        session.commit()
    refused = _save(client, run_id, seg_id, token, 2, "Charlie")
    assert refused.status_code == 409
    assert "Join it back into one line" in refused.json()["detail"]
    assert [r.start_word_index for r in _live(session_factory, seg_id)] == [4]
    # Clearing a part's edit stays allowed: the way out JOIN_LINE_EDITED names.
    assert _save(client, run_id, seg_id, token, 4, "").status_code == 200
    assert _join(client, run_id, seg_id, token, None).status_code == 200
    review = _review(session_factory, seg_id)
    assert review is not None and review.corrected_text == "An older line edit."


def test_piece_answers_carry_the_fresh_token_and_a_line_verify_the_piece_revisions(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    run_id, seg_id = _seed(session_factory)
    token = _claim(client, run_id)
    saved = _save(client, run_id, seg_id, token, 2, "Charlie")
    assert saved.status_code == 200
    assert saved.json()["piecesToken"] == _lines(client, run_id)[0]["piecesToken"]
    verified = _verify_piece(client, run_id, seg_id, token, 4)
    assert verified.json()["piecesToken"] == _lines(client, run_id)[0]["piecesToken"]
    # The line verify answers with each piece's new revision and mark, and
    # its token carries the next write.
    line = client.post(
        f"/review/{run_id}/segments/{seg_id}/verify",
        data={**_line_verify(client, run_id, token, True), "pieces_token": verified.json()[
            "piecesToken"]},
    )
    assert line.status_code == 200, line.text
    body = line.json()
    assert body["pieces"] == [
        {"wordStart": p["wordStart"], "pieceRevision": p["pieceRevision"], "pieceVerified": True}
        for p in _lines(client, run_id)
    ]
    # Piece 4 was verified already: the line verify leaves its row alone.
    assert [p["pieceRevision"] for p in body["pieces"]] == [1, 2, 1, 1]
    assert body["piecesToken"] == _lines(client, run_id)[0]["piecesToken"]


def test_a_recovering_join_all_offers_no_undo_and_says_so(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    run_id, seg_id = _seed(session_factory)
    token = _claim(client, run_id)
    assert _save(client, run_id, seg_id, token, 2, "Charlie!").status_code == 200
    _reword(session_factory, seg_id)
    body = _join(client, run_id, seg_id, token, None).json()
    assert body["joined"] is True and body["recovered"] is True
    assert "undo" not in body or body["undo"] is None
    # An ordinary join reports recovered False.
    other_run, other_seg = _seed(session_factory)
    other_token = _claim(client, other_run)
    plain = _join(client, other_run, other_seg, other_token, None).json()
    assert plain["recovered"] is False and plain["undo"] is not None


# --------------------------------------------------------------------------- #
# Round 3: label builds outside the snapshot, piece writes and the line token
# --------------------------------------------------------------------------- #


def _tab_b_edits_mid_build(
    monkeypatch: pytest.MonkeyPatch, session_factory: sessionmaker[Session],
    run_id: uuid.UUID, seg_id: uuid.UUID,
) -> tuple[list[bool], Any]:
    """While the answer is built, a second tab's piece edit (taking the run
    lock first, as the piece route does) tries to commit. Returns whether it
    had committed when the build read its tokens, and the thread to join."""
    import threading

    import voxint.api.transcript_view as transcript_view
    from voxint.adjudication.slots import lock_run
    from voxint.adjudication.split_join import pieces_tokens as real

    landed_mid_build: list[bool] = []
    done = threading.Event()

    def tab_b() -> None:
        with session_factory() as other:
            lock_run(other, run_id)
            seg = other.get(TranscriptSegment, seg_id)
            assert seg is not None
            rev = split_revision(other, seg)
            assert rev is not None
            save_piece_text(
                other, segment=seg, word_start=2, word_end=4, text="Charlie",
                expected_split_revision=rev, expected_revision=0,
                expected_pieces_token=_ptok(other, seg),
            )
            other.commit()
        done.set()

    thread = threading.Thread(target=tab_b)

    def racing(session: Session, rid: uuid.UUID, segment_id: uuid.UUID | None = None) -> Any:
        if not landed_mid_build:
            thread.start()
            landed_mid_build.append(done.wait(timeout=1.0))
        return real(session, rid, segment_id)

    monkeypatch.setattr(transcript_view, "pieces_tokens", racing)
    return landed_mid_build, thread


def test_a_mutation_building_labels_holds_the_run_lock_through_the_build(
    client: TestClient, session_factory: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    run_id, seg_id = _seed(session_factory)
    token = _claim(client, run_id)
    before = _lines(client, run_id)[0]["piecesToken"]
    landed, thread = _tab_b_edits_mid_build(monkeypatch, session_factory, run_id, seg_id)
    resp = client.post(
        f"/review/{run_id}/enrich/names", data={"token": token},
        headers={"Accept": "application/json"},
    )
    assert resp.status_code == 200, resp.text
    thread.join(timeout=10.0)
    assert not thread.is_alive()
    # Tab B waited on the run lock: the answer is the state before its edit.
    assert landed == [False]
    segments = resp.json()["segments"]
    assert segments[1]["text"] == "charlie delta"
    assert {s["piecesToken"] for s in segments} == {before}
    assert _texts(client, run_id)[1] == "Charlie"  # and then it landed


def test_a_refusal_building_labels_reads_one_fresh_snapshot(
    client: TestClient, session_factory: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    run_id, seg_id = _seed(session_factory)
    token = _claim(client, run_id)
    before = _lines(client, run_id)[0]["piecesToken"]
    landed, thread = _tab_b_edits_mid_build(monkeypatch, session_factory, run_id, seg_id)
    # An unlocked preview refused as re-matched answers with fresh labels.
    resp = client.post(
        f"/review/{run_id}/merge/preview",
        data={"token": token, "labels": ["S0"], "target": "new", "new_name": "Ann",
              "rematch_seen": 99},
    )
    assert resp.status_code == 409, resp.text
    thread.join(timeout=10.0)
    # Tab B committed mid-build, but the snapshot was taken before it.
    assert landed == [True]
    segments = resp.json()["segments"]
    assert segments[1]["text"] == "charlie delta"
    assert {s["piecesToken"] for s in segments} == {before}


def test_a_piece_write_from_a_tab_that_missed_a_siblings_edit_is_refused(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    run_id, seg_id = _seed(session_factory)
    token = _claim(client, run_id)
    tab_a = _lines(client, run_id)
    stale = tab_a[0]["piecesToken"]
    assert _save(client, run_id, seg_id, token, 0, "Alpha!").status_code == 200  # tab B
    piece = tab_a[1]
    for resp in (
        _save(client, run_id, seg_id, token, 2, "Charlie", split_rev=piece["splitRevision"],
              piece_rev=piece["pieceRevision"], word_end=4, pieces_tok=stale),
        _verify_piece(client, run_id, seg_id, token, 2, pieces_tok=stale),
    ):
        assert resp.status_code == 409
        assert "changed in another tab" in resp.json()["detail"]
    assert [(r.start_word_index, r.corrected_text) for r in _live(session_factory, seg_id)] == [
        (0, "Alpha!")
    ]


def test_a_replayed_recovering_join_all_still_says_it_recovered(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    run_id, seg_id = _seed(session_factory)
    token = _claim(client, run_id)
    assert _save(client, run_id, seg_id, token, 2, "Charlie!").status_code == 200
    _reword(session_factory, seg_id)
    line = _lines(client, run_id)[0]
    data = {
        "token": token, "csrf_token": _csrf(), "segment_id": str(seg_id),
        "revision": line["splitRevision"], "pieces_token": line["piecesToken"],
        "nonce": f"join:{line['splitRevision']}:all",
    }
    first = client.post(f"/review/{run_id}/undo/split", data=data)
    assert first.status_code == 200 and first.json()["recovered"] is True
    # The answer was lost; the same request again adopts the join and says so.
    again = client.post(f"/review/{run_id}/undo/split", data=data)
    assert again.status_code == 200, again.text
    assert again.json()["joined"] is True and again.json()["recovered"] is True
    assert again.json().get("undo") is None


def test_the_state_builder_locks_or_snapshots_by_an_explicit_rule(
    session_factory: sessionmaker[Session],
) -> None:
    """ensure_read_snapshot never reads a bare transaction as a locked one:
    an unlocked transaction takes the run lock, a fresh one is a snapshot."""
    import sqlalchemy as sa

    from voxint.adjudication.slots import holds_run_lock
    from voxint.api.transcript_view import ensure_read_snapshot

    run_id, _seg_id = _seed(session_factory)

    def locked_elsewhere() -> bool:
        with session_factory() as other:
            try:
                other.execute(sa.text(
                    "SELECT id FROM pipeline_runs WHERE id = :id FOR UPDATE NOWAIT"
                ), {"id": run_id})
            except sa.exc.OperationalError:
                return True
            return False

    with session_factory() as session:
        session.execute(sa.text("SELECT 1"))  # a transaction, no lock
        assert session.in_transaction() and not holds_run_lock(session, run_id)
        ensure_read_snapshot(session, run_id)
        assert holds_run_lock(session, run_id)
        assert locked_elsewhere()
        session.rollback()
        assert not holds_run_lock(session, run_id)
        ensure_read_snapshot(session, run_id)  # between transactions
        level = session.execute(sa.text("SHOW transaction_isolation")).scalar_one()
        assert level == "repeatable read"
        assert not locked_elsewhere()
