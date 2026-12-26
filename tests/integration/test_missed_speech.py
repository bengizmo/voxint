"""The "possible missed speech" check (#837) through storage and the console.

The transcribe stage stores the whisper service's per-window check on the
attempt's ``StageRun.metrics`` (``asr_missed_speech``), with no migration. The
console reads the latest completed transcribe attempt's entry and hands the
shown windows to the editor island (which marks overlapping lines when it
renders), and the run page counts the flagged windows. Text and exports never
change.
"""

import json
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from tests.fakes import FakeASR, FakeDiarizer, FakeEmbedder
from tests.integration.conftest import seed_onboarded
from voxint.api.app import create_app
from voxint.api.missed_speech import run_missed_speech
from voxint.clients.base import MissedSpeechCheck, MissedSpeechWindow
from voxint.config import Settings
from voxint.db.models import (
    ArtifactKind,
    AudioArtifact,
    MediaItem,
    PipelineRun,
    RunStatus,
    Stage,
    StageRun,
    StageStatus,
    TranscriptSegment,
)
from voxint.domain_packs.base import load_default
from voxint.pipeline.engine import StageFn, execute_run, submit
from voxint.pipeline.stages import transcribe
from voxint.pipeline.stages.context import StageContext

CREDS = ("reviewer", "s3cret")
BASE = datetime(2026, 12, 1, 12, 0, 0, tzinfo=UTC)


def _window(index: int, start: float, end: float, *reasons: str) -> MissedSpeechWindow:
    return MissedSpeechWindow(
        window_index=index,
        start_seconds=start,
        end_seconds=end,
        speech_seconds=end - start,
        word_count=3 if "low_word_rate" in reasons else 60,
        words_per_speech_second=0.4 if "low_word_rate" in reasons else 2.5,
        lead_gap_seconds=5.0 if "long_edge_gap" in reasons else 0.1,
        tail_gap_seconds=0.1,
        reasons=reasons,
        gap_edges=("lead",) if "long_edge_gap" in reasons else (),
    )


CHECK = MissedSpeechCheck(
    detector_version=1,
    vad_plan_version="fw-1.2.1-batched-v1",
    thresholds=(
        ("long_edge_gap_seconds", 3.0),
        ("min_speech_seconds", 3.0),
        ("min_words_per_speech_second", 1.5),
    ),
    windows=(
        _window(0, 0.0, 9.5),
        # Flagged and shown: overlaps the line at 10-18 s.
        _window(1, 10.0, 19.0, "low_word_rate", "long_edge_gap"),
        # Recorded but never shown: overlaps the line at 20-28 s.
        _window(2, 20.0, 29.0, "long_edge_gap"),
    ),
)


# --- storage -------------------------------------------------------------------


def _make_run(session_factory: sessionmaker[Session]) -> uuid.UUID:
    with session_factory() as session:
        media = MediaItem(source_path="/data/media/missed.wav")
        session.add(media)
        session.flush()
        run = submit(session, media.id, domain_pack=load_default().to_mapping())
        session.flush()
        session.add(
            AudioArtifact(
                pipeline_run_id=run.id,
                kind=ArtifactKind.PREPROCESSED_AUDIO.value,
                path="runs/missed/normalized.wav",
            )
        )
        run_id = run.id
        session.commit()
    return run_id


def _fns(tmp_path: Path, asr: FakeASR) -> dict[Stage, StageFn]:
    ctx = StageContext(
        asr=asr,
        diarizer=FakeDiarizer(),
        embedder=FakeEmbedder(),
        llm=None,
        media_root=tmp_path,
        vocabulary=("Ada",),
    )
    fns: dict[Stage, StageFn] = {stage: (lambda s, r: None) for stage in Stage}
    fns[Stage.TRANSCRIBE] = lambda s, r: transcribe.run(ctx, s, r)
    return fns


def _transcribe_metrics(
    session_factory: sessionmaker[Session], run_id: uuid.UUID
) -> dict[str, object]:
    with session_factory() as session:
        row = session.execute(
            select(StageRun).where(
                StageRun.pipeline_run_id == run_id,
                StageRun.stage == Stage.TRANSCRIBE.value,
            )
        ).scalar_one()
        assert row.status == StageStatus.COMPLETED.value
        return dict(row.metrics or {})


def test_checked_result_is_stored_on_the_completed_attempt(
    session_factory: sessionmaker[Session], tmp_path: Path
) -> None:
    run_id = _make_run(session_factory)
    final = execute_run(session_factory, run_id, _fns(tmp_path, FakeASR(missed_speech=CHECK)))
    assert final.status is RunStatus.COMPLETED
    stored = _transcribe_metrics(session_factory, run_id)["asr_missed_speech"]
    assert stored == CHECK.as_metrics()
    assert isinstance(stored, dict)
    assert [w["reasons"] for w in stored["windows"]] == [
        [],
        ["low_word_rate", "long_edge_gap"],
        ["long_edge_gap"],
    ]
    with session_factory() as session:
        check = run_missed_speech(session, run_id)
    assert check is not None
    assert check.status == "checked"
    assert check.windows_checked == 3
    assert [(w.start_seconds, w.end_seconds) for w in check.flagged] == [(10.0, 19.0)]


def test_malformed_result_is_stored_as_such_and_the_run_completes(
    session_factory: sessionmaker[Session], tmp_path: Path
) -> None:
    run_id = _make_run(session_factory)
    asr = FakeASR(missed_speech_error="missed_speech.windows must be a list")
    final = execute_run(session_factory, run_id, _fns(tmp_path, asr))
    assert final.status is RunStatus.COMPLETED
    assert _transcribe_metrics(session_factory, run_id)["asr_missed_speech"] == {
        "v": 1,
        "status": "malformed",
        "error": "missed_speech.windows must be a list",
    }
    with session_factory() as session:
        check = run_missed_speech(session, run_id)
        segments = session.scalars(
            select(TranscriptSegment).where(TranscriptSegment.pipeline_run_id == run_id)
        ).all()
    assert check is not None and check.status == "malformed" and check.flagged == ()
    assert len(segments) == 3


def test_no_check_stores_nothing(
    session_factory: sessionmaker[Session], tmp_path: Path
) -> None:
    run_id = _make_run(session_factory)
    execute_run(session_factory, run_id, _fns(tmp_path, FakeASR()))
    assert "asr_missed_speech" not in _transcribe_metrics(session_factory, run_id)
    with session_factory() as session:
        assert run_missed_speech(session, run_id) is None


# --- which attempt the console reads --------------------------------------------


def _seed(
    session_factory: sessionmaker[Session],
    attempts: list[tuple[int, int, StageStatus, dict[str, object] | None]],
    *,
    segments: list[tuple[float, float, str]] | None = None,
) -> tuple[uuid.UUID, uuid.UUID]:
    """A completed run with transcribe attempts ``(cycle, attempt, status,
    missed_speech entry)`` and the given transcript lines."""
    with session_factory() as session:
        media = MediaItem(source_path=f"incoming/{uuid.uuid4().hex}/source.wav")
        session.add(media)
        session.flush()
        run = PipelineRun(
            media_item_id=media.id,
            status=RunStatus.COMPLETED.value,
            created_at=BASE,
            updated_at=BASE,
            initial_prompt="Ada",
        )
        session.add(run)
        session.flush()
        for n, (cycle, attempt, status, entry) in enumerate(attempts):
            session.add(
                StageRun(
                    pipeline_run_id=run.id,
                    stage=Stage.TRANSCRIBE.value,
                    status=status.value,
                    processing_cycle=cycle,
                    attempt=attempt,
                    started_at=BASE + timedelta(minutes=n),
                    finished_at=BASE + timedelta(minutes=n, seconds=30),
                    metrics=None if entry is None else {"asr_missed_speech": entry},
                )
            )
        for index, (start, end, text) in enumerate(segments or []):
            session.add(
                TranscriptSegment(
                    pipeline_run_id=run.id,
                    segment_index=index,
                    start_seconds=start,
                    end_seconds=end,
                    raw_text=text,
                )
            )
        session.commit()
        return media.id, run.id


STORED = CHECK.as_metrics()


def test_latest_completed_attempt_wins(session_factory: sessionmaker[Session]) -> None:
    _, with_later_failure = _seed(
        session_factory,
        [
            (1, 1, StageStatus.COMPLETED, STORED),
            (1, 2, StageStatus.FAILED, {"v": 1, "status": "malformed", "error": "x"}),
        ],
    )
    _, retranscribed_without = _seed(
        session_factory,
        [(1, 1, StageStatus.COMPLETED, STORED), (2, 1, StageStatus.COMPLETED, None)],
    )
    with session_factory() as session:
        kept = run_missed_speech(session, with_later_failure)
        cleared = run_missed_speech(session, retranscribed_without)
    assert kept is not None and kept.status == "checked"
    # A later re-transcription that recorded no check clears the flags.
    assert cleared is None


# --- the console ------------------------------------------------------------------


@pytest.fixture()
def client(session_factory: sessionmaker[Session], tmp_path: Path) -> TestClient:
    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        voxint_user=CREDS[0],
        voxint_password=CREDS[1],
        media_root=tmp_path,
    )
    test_client = TestClient(create_app(settings=settings, session_factory=session_factory))
    test_client.auth = CREDS
    seed_onboarded(session_factory)
    return test_client


LINES = [(0.0, 8.0, "first line"), (12.66, 18.5, "second line"), (20.0, 28.0, "third line")]


def _props(html: str, island: str) -> dict[str, object]:
    anchor = html.find(f'data-island="{island}"')
    assert anchor != -1, island
    start = html.find("data-props='", anchor) + len("data-props='")
    props: dict[str, object] = json.loads(html[start : html.find("'", start)])
    return props


def test_editor_props_carry_only_the_shown_windows(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    media_id, _ = _seed(
        session_factory, [(1, 1, StageStatus.COMPLETED, STORED)], segments=LINES
    )
    page = client.get(f"/media/{media_id}/editor")
    assert page.status_code == 200
    props = _props(page.text, "media-editor")
    assert props["missedSpeechWindows"] == [{"start": 10.0, "end": 19.0}]


def test_run_page_counts_flagged_windows(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    _, run_id = _seed(session_factory, [(1, 1, StageStatus.COMPLETED, STORED)])
    body = client.get(f"/runs/{run_id}").text
    assert 'id="missed-speech"' in body
    assert "<strong>1 part</strong> of this recording" in body
    assert "(out of 3 checked)" in body
    # The count also shows in the Summary card, outside the collapsed
    # Technical details section, so an operator sees it without expanding.
    summary = body.split('id="missed-speech-summary">', 1)[1].split("</dd>", 1)[0]
    assert " ".join(summary.split()).startswith("1 part flagged.")
    technical = body.index("<summary>Technical details</summary>")
    assert body.index('id="missed-speech-summary"') < technical
    assert "The editor marks the lines it overlaps" in " ".join(summary.split())
    parts = body.split('id="missed-speech-parts">', 1)[1].split("</ul>", 1)[0]
    assert [" ".join(li.split()) for li in parts.split("<li>")[1:]] == ["0:10 to 0:19</li>"]


def test_run_page_without_flags_says_so(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    clean = {**STORED, "windows": [STORED["windows"][0]]}  # type: ignore[index]
    _, run_id = _seed(session_factory, [(1, 1, StageStatus.COMPLETED, clean)])
    body = client.get(f"/runs/{run_id}").text
    assert "found no part of this recording" in body
    assert "(1 part checked)" in body
    assert 'id="missed-speech-summary"' not in body


def test_run_page_reports_a_malformed_result(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    _, run_id = _seed(
        session_factory,
        [(1, 1, StageStatus.COMPLETED, {"v": 1, "status": "malformed", "error": "x"})],
    )
    body = client.get(f"/runs/{run_id}").text
    assert "could not read, so no part of this recording is flagged" in body
    assert 'id="missed-speech-summary"' not in body


def test_run_page_hides_the_card_when_the_check_did_not_run(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    _, run_id = _seed(session_factory, [(1, 1, StageStatus.COMPLETED, None)])
    body = client.get(f"/runs/{run_id}").text
    assert 'id="missed-speech"' not in body
    assert 'id="missed-speech-summary"' not in body


# --- review fixes: an empty window and damaged numbers ----------------------------


def test_a_flagged_window_with_no_line_still_reaches_the_editor_and_run_page(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    """A window whose decode produced nothing overlaps no line. The editor
    still gets it (the island lists it on its own) and the run page names it."""
    empty = CHECK.as_metrics()
    empty["windows"] = [
        *empty["windows"],  # type: ignore[list-item]
        {
            **_window(3, 3600.0, 3725.4, "low_word_rate").__dict__,
            "word_count": 0,
            "words_per_speech_second": 0.0,
            "reasons": ["low_word_rate"],
            "gap_edges": [],
        },
    ]
    media_id, run_id = _seed(
        session_factory, [(1, 1, StageStatus.COMPLETED, empty)], segments=LINES
    )
    props = _props(client.get(f"/media/{media_id}/editor").text, "media-editor")
    assert props["missedSpeechWindows"] == [
        {"start": 10.0, "end": 19.0},
        {"start": 3600.0, "end": 3725.4},
    ]
    body = client.get(f"/runs/{run_id}").text
    assert "<strong>2 parts</strong> of this recording" in body
    assert "lists on its own any" in body
    parts = body.split('id="missed-speech-parts">', 1)[1].split("</ul>", 1)[0]
    assert "1:00:00 to 1:02:05" in parts


def test_a_stored_integer_too_large_for_a_float_reads_as_malformed(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    """JSONB keeps arbitrarily large numbers; float() on one raises
    OverflowError. The pages must render and flag nothing."""
    damaged = CHECK.as_metrics()
    damaged["windows"][1]["start_seconds"] = 10**400  # type: ignore[index]
    media_id, run_id = _seed(
        session_factory, [(1, 1, StageStatus.COMPLETED, damaged)], segments=LINES
    )
    editor = client.get(f"/media/{media_id}/editor")
    assert editor.status_code == 200
    assert _props(editor.text, "media-editor")["missedSpeechWindows"] == []
    page = client.get(f"/runs/{run_id}")
    assert page.status_code == 200
    assert "could not read, so no part of this recording is flagged" in page.text
    assert 'id="missed-speech-summary"' not in page.text

