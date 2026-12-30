"""#830: a restart from Enhance + match, or from Diarize + embed (which keeps
the segments but clears their clean-up text and reruns Enhance + match),
rewrites every line's clean-up text, so lines that carry review work need the
editorial acknowledgement first."""

from __future__ import annotations

import re
import uuid
from datetime import UTC, datetime
from html.parser import HTMLParser

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import Engine, select
from sqlalchemy.orm import Session, sessionmaker

from tests.integration.test_translation_jobs import seed_run
from tests.integration.test_translation_view_export import _CSRF_KEY, _build_client
from tests.integration.test_word_mark_surfaces import mark
from voxint.adjudication.word_marks import undo_word_mark
from voxint.api.csrf import CSRF_RESTART, mint_csrf_token
from voxint.cli import main
from voxint.db.models import (
    STAGE_ORDER,
    PipelineRun,
    RunStatus,
    SegmentReviewState,
    SegmentSplitBoundary,
    Stage,
    StageRun,
    StageStatus,
    TranscriptAnnotation,
    TranscriptSegment,
    WordMarkAction,
)
from voxint.ingest.service import (
    RunRestartEditorialLossError,
    restart_impact,
    restart_run,
    restart_stage_profiles,
    review_lines_rewritten_text,
    review_work_line_count,
)

NOW = datetime(2026, 12, 26, 12, 0, 0, tzinfo=UTC)
TEXTS = tuple(f"Line number {i} has some words." for i in range(6))
# Every stage that keeps the segments but clears enhanced_text.
REWRITING = [Stage.DIARIZE_EMBED, Stage.ENHANCE_MATCH]


def _seed(session: Session) -> tuple[uuid.UUID, list[uuid.UUID]]:
    """A completed run with six plain segments, finished up to Diarize + embed."""
    run_id = seed_run(session, texts=TEXTS)
    segments = list(
        session.scalars(
            select(TranscriptSegment)
            .where(TranscriptSegment.pipeline_run_id == run_id)
            .order_by(TranscriptSegment.segment_index)
        )
    )
    for segment in segments:
        segment.words = [
            {"word": (" " if i else "") + w, "start": i * 0.5, "end": i * 0.5 + 0.4}
            for i, w in enumerate(segment.raw_text.split())
        ]
    for stage in (Stage.TRANSCRIBE, Stage.DIARIZE_EMBED):
        session.add(
            StageRun(
                pipeline_run_id=run_id, stage=stage.value, status=StageStatus.COMPLETED.value
            )
        )
    session.commit()
    return run_id, [segment.id for segment in segments]


def _verify(session: Session, run_id: uuid.UUID, segment_id: uuid.UUID) -> None:
    session.add(
        SegmentReviewState(
            transcript_segment_id=segment_id, pipeline_run_id=run_id, verified_at=NOW
        )
    )
    session.commit()


def _correct(session: Session, run_id: uuid.UUID, segment_id: uuid.UUID) -> None:
    session.add(
        SegmentReviewState(
            transcript_segment_id=segment_id,
            pipeline_run_id=run_id,
            corrected_text="An operator correction.",
            corrected_at=NOW,
        )
    )
    session.commit()


def _cut(
    session: Session, run_id: uuid.UUID, segment_id: uuid.UUID, *, joined: bool = False
) -> None:
    session.add(
        SegmentSplitBoundary(
            pipeline_run_id=run_id,
            parent_segment_id=segment_id,
            word_index=2,
            operator="test",
            joined_at=NOW if joined else None,
            joined_by="test" if joined else None,
        )
    )
    session.commit()


def _highlight(
    session: Session,
    run_id: uuid.UUID,
    ids: list[uuid.UUID],
    start: int,
    end: int,
    *,
    deleted: bool = False,
) -> None:
    session.add(
        TranscriptAnnotation(
            pipeline_run_id=run_id,
            anchor_schema_version=1,
            anchor_kind="segment_range",
            start_segment_id=ids[start],
            end_segment_id=ids[end],
            start_segment_index=start,
            end_segment_index=end,
            source_text_hash="0" * 64,
            quote_text="quoted",
            color_index=0,
            operator="test",
            deleted_at=NOW if deleted else None,
        )
    )
    session.commit()


def _lines(session: Session, run_id: uuid.UUID, stage: Stage = Stage.ENHANCE_MATCH) -> int:
    return restart_impact(session, run_id, from_stage=stage).review_lines_rewritten


def _stage_lines(session: Session, run_id: uuid.UUID) -> dict[Stage, int]:
    return {
        stage: restart_impact(session, run_id, from_stage=stage).review_lines_rewritten
        for stage in STAGE_ORDER
    }


# ------------------------------------------------------------------ counts


def test_no_review_work_counts_zero_and_stays_safe(session_factory: sessionmaker[Session]) -> None:
    with session_factory() as session:
        run_id, ids = _seed(session)
        # A correction alone is kept and wins in the default view: not counted.
        _correct(session, run_id, ids[0])
        _cut(session, run_id, ids[1], joined=True)
        _highlight(session, run_id, ids, 2, 3, deleted=True)
        undone = mark(session, run_id, ids[4], 0, WordMarkAction.OMIT)
        undo_word_mark(
            session, run_id=run_id, mark_id=undone.id, operator="test", user_id=None,
            grace_seconds=300,
        )
        mark(session, run_id, ids[5], 1, WordMarkAction.OMIT)
        mark(session, run_id, ids[5], 1, WordMarkAction.CLEAR)
        session.commit()
        for stage in REWRITING:
            impact = restart_impact(session, run_id, from_stage=stage)
            assert impact.review_lines_rewritten == 0
            assert not impact.has_editorial_work
        assert review_work_line_count(session, run_id) == 0
        profiles = restart_stage_profiles(restart_impact(session, run_id), review_lines=0)
        for profile in profiles[3:]:
            assert profile["review_lines"] == 0 and profile["safe"] is True


@pytest.mark.parametrize("kind", ["verified", "split", "word_mark", "highlight"])
def test_each_kind_of_review_work_counts(
    session_factory: sessionmaker[Session], kind: str
) -> None:
    with session_factory() as session:
        run_id, ids = _seed(session)
        if kind == "verified":
            _verify(session, run_id, ids[1])
        elif kind == "split":
            _cut(session, run_id, ids[1])
        elif kind == "word_mark":
            mark(session, run_id, ids[1], 0, WordMarkAction.KEEP)
        else:
            _highlight(session, run_id, ids, 1, 1)
        # Diarize + embed and Enhance + match rewrite the clean-up text.
        # Finalize leaves it alone; the earlier stages delete the segments and
        # have their own "permanently lost" warning, so they never add this one.
        assert _stage_lines(session, run_id) == {
            Stage.ACQUIRE: 0,
            Stage.PREPARE: 0,
            Stage.TRANSCRIBE: 0,
            Stage.DIARIZE_EMBED: 1,
            Stage.ENHANCE_MATCH: 1,
            Stage.FINALIZE: 0,
        }
        assert review_work_line_count(session, run_id) == 1


def test_lines_count_once_and_highlights_cover_their_span(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as session:
        run_id, ids = _seed(session)
        _verify(session, run_id, ids[0])
        _cut(session, run_id, ids[0])
        mark(session, run_id, ids[0], 0, WordMarkAction.OMIT)
        # One highlight over lines 2..4 counts three lines.
        _highlight(session, run_id, ids, 2, 4)
        _highlight(session, run_id, ids, 3, 3)
        # A corrected line with review work still counts.
        _correct(session, run_id, ids[5])
        mark(session, run_id, ids[5], 0, WordMarkAction.KEEP)
        assert _lines(session, run_id) == 5


def test_another_runs_work_does_not_count(session_factory: sessionmaker[Session]) -> None:
    with session_factory() as session:
        run_id, _ = _seed(session)
        other_id, other_ids = _seed(session)
        _verify(session, other_id, other_ids[0])
        _highlight(session, other_id, other_ids, 0, 5)
        assert _lines(session, run_id) == 0
        assert _lines(session, other_id) == 6


# ------------------------------------------------------------------ service gate


@pytest.mark.parametrize("stage", REWRITING)
def test_restart_requires_and_honours_the_acknowledgement(
    session_factory: sessionmaker[Session], stage: Stage
) -> None:
    with session_factory() as session:
        run_id, ids = _seed(session)
        _verify(session, run_id, ids[0])
        _cut(session, run_id, ids[1])
        with pytest.raises(RunRestartEditorialLossError) as caught:
            restart_run(session, run_id, from_stage=stage)
        error = caught.value
        assert error.review_lines_rewritten == 2
        assert error.corrections == error.verifications == error.word_marks == 0
        message = str(error)
        assert "2 lines with review work may get new clean-up text." in message
        assert "permanently" not in message
        session.rollback()
        restart_run(session, run_id, from_stage=stage, acknowledge_editorial=True)
        session.commit()
        run = session.get(PipelineRun, run_id)
        assert run is not None and run.status == RunStatus.QUEUED.value
        # The review work itself is kept.
        state = session.get(SegmentReviewState, ids[0])
        assert state is not None and state.verified_at is not None
        assert _lines(session, run_id, stage) == 2


def test_message_has_a_real_singular_and_plural() -> None:
    assert review_lines_rewritten_text(1) == (
        "1 line with review work may get new clean-up text. Splits on it can stop"
        " applying, its clean-up marks and highlights may need redoing, and if it is"
        " verified it may show new clean-up text."
    )
    assert review_lines_rewritten_text(3) == (
        "3 lines with review work may get new clean-up text. Splits on them can stop"
        " applying, their clean-up marks and highlights may need redoing, and verified"
        " lines may show new clean-up text."
    )


@pytest.mark.parametrize("stage", REWRITING)
def test_restart_without_review_work_needs_no_acknowledgement(
    session_factory: sessionmaker[Session], stage: Stage
) -> None:
    with session_factory() as session:
        run_id, _ = _seed(session)
        restart_run(session, run_id, from_stage=stage)
        session.commit()
        run = session.get(PipelineRun, run_id)
        assert run is not None and run.status == RunStatus.QUEUED.value


# ------------------------------------------------------------------ route + page


@pytest.fixture
def client(session_factory: sessionmaker[Session]) -> TestClient:
    return _build_client(session_factory)


def _post_restart(
    client: TestClient,
    session_factory: sessionmaker[Session],
    run_id: uuid.UUID,
    stage: Stage,
    **extra: str,
) -> int:
    with session_factory() as session:
        run = session.get(PipelineRun, run_id)
        assert run is not None
        revision = run.revision
    data = {
        "revision": str(revision),
        "csrf_token": mint_csrf_token(_CSRF_KEY, CSRF_RESTART),
        "from_stage": stage.value,
        **extra,
    }
    response = client.post(f"/runs/{run_id}/restart", data=data, follow_redirects=False)
    if response.status_code == 409:
        assert "1 line with review work may get new clean-up text" in response.text
    return response.status_code


@pytest.mark.parametrize("stage", REWRITING)
def test_route_requires_and_honours_the_acknowledgement(
    client: TestClient, session_factory: sessionmaker[Session], stage: Stage
) -> None:
    with session_factory() as session:
        run_id, ids = _seed(session)
        mark(session, run_id, ids[2], 0, WordMarkAction.OMIT)
    assert _post_restart(client, session_factory, run_id, stage) == 409
    ack = {"acknowledge_editorial": "true"}
    assert _post_restart(client, session_factory, run_id, stage, **ack) == 303


@pytest.mark.parametrize("stage", REWRITING)
def test_route_restart_stays_one_click_without_review_work(
    client: TestClient, session_factory: sessionmaker[Session], stage: Stage
) -> None:
    with session_factory() as session:
        run_id, _ = _seed(session)
    assert _post_restart(client, session_factory, run_id, stage) == 303


class _Options(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.options: dict[str, dict[str, str | None]] = {}
        self.text: dict[str, str] = {}
        self._current: str | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = dict(attrs)
        if tag == "option" and "data-word-marks" in values:
            self._current = values.get("value") or ""
            self.options[self._current] = values
            self.text[self._current] = ""

    def handle_data(self, data: str) -> None:
        if self._current is not None:
            self.text[self._current] += data

    def handle_endtag(self, tag: str) -> None:
        if tag == "option":
            self._current = None


def test_run_page_marks_the_rewriting_options(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    with session_factory() as session:
        run_id, ids = _seed(session)
        _verify(session, run_id, ids[0])
        _highlight(session, run_id, ids, 1, 2)
    response = client.get(f"/runs/{run_id}")
    assert response.status_code == 200
    parsed = _Options()
    parsed.feed(response.text)
    for stage in REWRITING:
        option = parsed.options[stage.value]
        assert option["data-review-lines"] == "3"
        assert option["data-review-msg"] == review_lines_rewritten_text(3)
        assert "(reviewed lines may change)" in parsed.text[stage.value]
    for stage in (Stage.PREPARE, Stage.TRANSCRIBE):
        assert parsed.options[stage.value]["data-review-lines"] == "0"
        assert "(deletes your edits)" in parsed.text[stage.value]
    # #893: Acquire is the full restart, offered once as the "" option.
    assert Stage.ACQUIRE.value not in parsed.options
    assert "data-review-lines" not in parsed.options[""]
    assert "(deletes your edits)" in parsed.text[""]
    assert parsed.options["finalize"]["data-review-lines"] == "0"
    assert "data-review-msg" not in parsed.options["finalize"]
    # The full restart's own editorial count is unchanged (1 verification).
    assert parsed.options[""]["data-verifications"] == "1"


def test_run_page_without_review_work_has_no_warning(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    with session_factory() as session:
        run_id, _ = _seed(session)
    body = client.get(f"/runs/{run_id}").text
    parsed = _Options()
    parsed.feed(body)
    for stage in REWRITING:
        assert parsed.options[stage.value]["data-review-lines"] == "0"
    assert "reviewed lines may change" not in body
    assert not re.search(r'id="restart-editorial-ack"\s+required', body)


def test_run_page_diarize_option_names_both_risks(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    from tests.integration.test_restart_template import _add_label_scope_decision

    with session_factory() as session:
        run_id, ids = _seed(session)
        _add_label_scope_decision(session, run_id)
        session.commit()
        _cut(session, run_id, ids[0])
    parsed = _Options()
    parsed.feed(client.get(f"/runs/{run_id}").text)
    assert parsed.options["diarize_embed"]["data-label-risk"] == "true"
    assert parsed.options["diarize_embed"]["data-review-lines"] == "1"
    assert "(clears voice choices, reviewed lines may change)" in parsed.text["diarize_embed"]
    assert "(reviewed lines may change)" in parsed.text["enhance_match"]


# ------------------------------------------------------------------ CLI


@pytest.mark.parametrize("stage", REWRITING)
def test_cli_restart_gates_rewriting_stages(
    stage: Stage,
    session_factory: sessionmaker[Session],
    engine: Engine,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr("voxint.db.session.build_engine", lambda: engine)
    with session_factory() as session:
        run_id, ids = _seed(session)
        _verify(session, run_id, ids[0])
    args = ["restart", str(run_id), "--from-stage", stage.value, "--yes"]
    assert main(args) == 2
    out = capsys.readouterr().out
    assert "1 line with review work may get new clean-up text." in out
    assert "--acknowledge-editorial" in out
    assert "permanently" not in out
    with session_factory() as session:
        run = session.get(PipelineRun, run_id)
        assert run is not None and run.status == RunStatus.COMPLETED.value

    assert main(["restart", "--all", "--from-stage", stage.value, "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "1 line with review work may get new clean-up text" in out
    assert "1 editorial-loss" in out

    assert main([*args, "--acknowledge-editorial"]) == 0
    capsys.readouterr()
    with session_factory() as session:
        run = session.get(PipelineRun, run_id)
        assert run is not None and run.status == RunStatus.QUEUED.value


@pytest.mark.parametrize("stage", REWRITING)
def test_cli_restart_without_review_work_needs_no_flag(
    stage: Stage,
    session_factory: sessionmaker[Session],
    engine: Engine,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr("voxint.db.session.build_engine", lambda: engine)
    with session_factory() as session:
        run_id, _ = _seed(session)
    assert main(["restart", str(run_id), "--from-stage", stage.value, "--yes"]) == 0
    assert "review work" not in capsys.readouterr().out
    with session_factory() as session:
        run = session.get(PipelineRun, run_id)
        assert run is not None and run.status == RunStatus.QUEUED.value
