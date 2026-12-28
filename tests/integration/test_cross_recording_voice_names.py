"""Explore hits and saved quotes name a voice the way its recording does (#880).

Auto-enrollment numbers its placeholders across every recording, so this
recording's ``SPEAKER_01`` ("Voice 2" in the recording) can be saved as
"Voice 1" in the speakers list. The recording calls it "Voice 2" (#890); a
search hit, a saved quote and both CSV files must too, with the speakers-list
name as secondary text. Once a person names the voice, the name shows and the
secondary text goes. A saved quote's stored ``speaker_name`` is the save-time
snapshot; the board and its CSV re-derive the name, so a rename shows.
"""

import csv
import html
import io
import json
import re
import uuid
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import event
from sqlalchemy.orm import Session, sessionmaker

from tests.integration.conftest import seed_onboarded
from tests.integration.test_shared_naming import name
from tests.integration.test_speakers_name_cli import cli_db, rule  # noqa: F401
from voxint.adjudication.ledger import record_decision
from voxint.adjudication.naming import plan_naming
from voxint.adjudication.voice_names import line_names
from voxint.api.app import create_app
from voxint.api.csrf import CSRF_QUOTE_SAVE, mint_csrf_token
from voxint.api.explore_query import KWICFilters, kwic_search
from voxint.config import Settings
from voxint.db.models import (
    Decision,
    DiarizationTurn,
    MediaFolder,
    MediaItem,
    PipelineRun,
    Project,
    RunStatus,
    Speaker,
    TranscriptSegment,
)

pytestmark = pytest.mark.usefixtures("cli_db")

CREDS = ("reviewer", "s3cret")
LABELS = ("SPEAKER_00", "SPEAKER_01", "SPEAKER_02")


@pytest.fixture()
def client(session_factory: sessionmaker[Session], tmp_path: Path) -> TestClient:
    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        voxint_user=CREDS[0],
        voxint_password=CREDS[1],
        media_root=tmp_path,
        console_projects_enabled=True,
    )
    test_client = TestClient(create_app(settings=settings, session_factory=session_factory))
    test_client.auth = CREDS
    seed_onboarded(session_factory)
    return test_client


def _run(s: Session, project: Project | None = None, lines_per_label: int = 1) -> uuid.UUID:
    """A completed run whose every line mentions the waterfront. SPEAKER_00 is
    the person "Ada Roster"; SPEAKER_02 stays unnamed."""
    folder = None
    if project is not None:
        folder = MediaFolder(path=f"folder-{uuid.uuid4()}", project_id=project.id)
        s.add(folder)
        s.flush()
    media = MediaItem(
        source_path=f"incoming/talk-{uuid.uuid4().hex[:8]}.wav",
        media_folder_id=folder.id if folder else None,
    )
    s.add(media)
    s.flush()
    run = PipelineRun(media_item_id=media.id, status=RunStatus.COMPLETED.value)
    s.add(run)
    s.flush()
    index = 0
    for label in LABELS:
        for _ in range(lines_per_label):
            s.add(
                TranscriptSegment(
                    pipeline_run_id=run.id,
                    segment_index=index,
                    start_seconds=float(index),
                    end_seconds=index + 1.0,
                    raw_text=f"the waterfront plan {label.lower()}",
                    diarization_label=label,
                )
            )
            index += 1
    for turn, label in enumerate(LABELS):
        s.add(
            DiarizationTurn(
                pipeline_run_id=run.id,
                turn_index=turn,
                start_seconds=float(turn),
                end_seconds=turn + 1.0,
                label=label,
                skip_reason="too_short",
            )
        )
    s.flush()
    ada = s.query(Speaker).filter_by(display_name="Ada Roster").one_or_none()
    if ada is None:
        ada = Speaker(display_name="Ada Roster")
        s.add(ada)
        s.flush()
    rule(s, run.id, ada, Decision.ASSIGN)
    return run.id


def _auto_saved(s: Session, run: uuid.UUID, stored: str = "Voice 1") -> Speaker:
    """Auto-enrollment saved SPEAKER_01 ("Voice 2" here) as ``stored``."""
    saved = Speaker(display_name=stored)
    s.add(saved)
    s.flush()
    rule(s, run, saved, Decision.AUTO_ENROLL, label="SPEAKER_01")
    s.commit()
    return saved


def _rename_saved(s: Session, run: uuid.UUID, new_name: str) -> None:
    plan = plan_naming(s, run, "SPEAKER_01", new_name, existing="refuse")
    name(s, run, new_name, label="SPEAKER_01", expected=plan.fingerprint)
    s.commit()


def _segment(s: Session, run: uuid.UUID, label: str) -> TranscriptSegment:
    return (
        s.query(TranscriptSegment)
        .filter_by(pipeline_run_id=run, diarization_label=label)
        .order_by(TranscriptSegment.segment_index)
        .first()
    )  # type: ignore[return-value]


def _hits(s: Session) -> dict[str, tuple[str | None, str | None]]:
    """Explore hit text tail (the label) -> (shown name, saved-as name)."""
    rows = kwic_search(s, KWICFilters(query="waterfront"), limit=200).rows
    return {
        f"{row.right_context.split()[-1]}": (row.speaker_name, row.speaker_saved_as)
        for row in rows
    }


# ---- Explore search ------------------------------------------------------------


def test_an_explore_hit_names_an_auto_saved_voice_as_its_recording_does(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as s:
        run = _run(s)
        _auto_saved(s, run)
        assert _hits(s) == {
            "speaker_00": ("Ada Roster", None),
            "speaker_01": ("Voice 2", "Voice 1"),
            # An unnamed label reads as the recording calls it, not blank.
            "speaker_02": ("Voice 3", None),
        }


def test_an_explore_hit_shows_the_name_once_the_saved_voice_is_named(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as s:
        run = _run(s)
        saved = _auto_saved(s, run)
        _rename_saved(s, run, "Priya Shah")
        s.refresh(saved)
        assert saved.display_name == "Priya Shah"
        assert _hits(s)["speaker_01"] == ("Priya Shah", None)


def test_a_line_override_to_the_saved_voice_uses_the_recordings_number(
    session_factory: sessionmaker[Session],
) -> None:
    """A per-line ruling that names the auto-saved voice reads as the
    recording's "Voice 2" too, with the speakers-list name beside it."""
    with session_factory() as s:
        run = _run(s)
        saved = _auto_saved(s, run)
        line = _segment(s, run, "SPEAKER_02")
        record_decision(
            s,
            pipeline_run_id=run,
            diarization_label="SPEAKER_02",
            decision=Decision.ASSIGN,
            operator="seed",
            idempotency_key=str(uuid.uuid4()),
            speaker_id=saved.id,
            transcript_segment_id=line.id,
        )
        s.commit()
        assert _hits(s)["speaker_02"] == ("Voice 2", "Voice 1")


def test_each_recording_names_its_own_hits(session_factory: sessionmaker[Session]) -> None:
    """The same stored placeholder can read differently in two recordings:
    each hit takes its own recording's number."""
    with session_factory() as s:
        run_a = _run(s)
        saved = _auto_saved(s, run_a, stored="Voice 1")
        run_b = _run(s)
        rule(s, run_b, saved, Decision.ASSIGN, label="SPEAKER_02")
        s.commit()
        rows = kwic_search(s, KWICFilters(query="waterfront"), limit=200).rows
        shown = {
            (row.run_id, row.right_context.split()[-1]): (row.speaker_name, row.speaker_saved_as)
            for row in rows
        }
        assert shown[(run_a, "speaker_01")] == ("Voice 2", "Voice 1")
        assert shown[(run_b, "speaker_02")] == ("Voice 3", "Voice 1")
        assert shown[(run_b, "speaker_01")] == ("Voice 2", None)


def test_naming_costs_per_recording_not_per_hit(session_factory: sessionmaker[Session]) -> None:
    """Names resolve once per distinct recording: tripling the hits in the
    same two recordings issues the same number of queries."""
    with session_factory() as s:
        few = [_run(s, lines_per_label=1) for _ in range(2)]
        many = [_run(s, lines_per_label=3) for _ in range(2)]
        s.commit()

        def lines(runs: list[uuid.UUID]) -> list[tuple[uuid.UUID, uuid.UUID]]:
            return [
                (seg.pipeline_run_id, seg.id)
                for seg in s.query(TranscriptSegment).filter(
                    TranscriptSegment.pipeline_run_id.in_(runs)
                )
            ]

        def count(pairs: list[tuple[uuid.UUID, uuid.UUID]]) -> int:
            seen = 0

            def tick(*_args: Any, **_kwargs: Any) -> None:
                nonlocal seen
                seen += 1

            bind = s.get_bind()
            event.listen(bind, "before_cursor_execute", tick)
            try:
                assert len(line_names(s, pairs)) == len(pairs)
            finally:
                event.remove(bind, "before_cursor_execute", tick)
            return seen

        few_pairs, many_pairs = lines(few), lines(many)
        assert len(many_pairs) == 3 * len(few_pairs)
        assert count(few_pairs) == count(many_pairs)


# ---- Explore page and CSV -------------------------------------------------------


def _explore_props(client: TestClient) -> dict[str, Any]:
    body = client.get("/explore", params={"q": "waterfront"}).text
    match = re.search(r"data-island=\"explore\" data-props='([^']+)'", body)
    assert match
    return json.loads(html.unescape(match.group(1)))  # type: ignore[no-any-return]


def test_the_explore_page_and_csv_carry_the_recordings_name(
    session_factory: sessionmaker[Session], client: TestClient
) -> None:
    with session_factory() as s:
        run = _run(s)
        _auto_saved(s, run)
    rows = {r["right_context"].split()[-1]: r for r in _explore_props(client)["rows"]}
    assert rows["speaker_01"]["speaker_name"] == "Voice 2"
    assert rows["speaker_01"]["speaker_saved_as"] == "Voice 1"
    assert rows["speaker_00"]["speaker_saved_as"] is None

    body = client.get("/explore", params={"q": "waterfront"}).text
    assert "Saved in your speakers list as &ldquo;Voice 1&rdquo;" in body

    exported = client.get("/explore/csv", params={"q": "waterfront"}).text
    reader = csv.DictReader(io.StringIO(exported))
    # The columns are unchanged; the speaker column holds the screen's name.
    assert reader.fieldnames == [
        "left_context", "hit", "right_context", "speaker_name", "run_id",
        "media_title", "start_seconds", "confidence", "suspect",
    ]
    by_tail = {row["right_context"].split()[-1]: row["speaker_name"] for row in reader}
    assert by_tail == {"speaker_00": "Ada Roster", "speaker_01": "Voice 2", "speaker_02": "Voice 3"}


# ---- saved quotes ---------------------------------------------------------------


def _save(client: TestClient, run: uuid.UUID, segment: uuid.UUID, speaker: str) -> None:
    form = {
        "segment_id": str(segment),
        "run_id": str(run),
        "search_query": "waterfront",
        "left_context": "the",
        "hit": "waterfront",
        "right_context": "plan",
        "media_title": "Council meeting",
        "start_seconds": 1.0,
        "speaker_name": speaker,
        "csrf_token": mint_csrf_token(client.app.state.csrf_secret, CSRF_QUOTE_SAVE),
    }
    assert client.post("/quotes", data=form).status_code == 201


def _board(client: TestClient, project_id: uuid.UUID) -> list[dict[str, Any]]:
    body = client.get(f"/projects/{project_id}").text
    match = re.search(r"data-island=\"quote-board\"\s+data-props='([^']+)'", body)
    assert match
    return json.loads(html.unescape(match.group(1)))["quotes"]  # type: ignore[no-any-return]


def _quote_csv(client: TestClient, project_id: uuid.UUID) -> list[dict[str, str]]:
    resp = client.get(f"/projects/{project_id}/quotes/csv")
    assert resp.status_code == 200
    return list(csv.DictReader(io.StringIO(resp.text)))


def test_a_saved_quote_names_the_voice_as_its_recording_does_now(
    session_factory: sessionmaker[Session], client: TestClient
) -> None:
    with session_factory() as s:
        project = Project(name=f"Project {uuid.uuid4()}")
        s.add(project)
        s.flush()
        run = _run(s, project)
        _auto_saved(s, run)
        segment = _segment(s, run, "SPEAKER_01").id
        project_id = project.id
    # Saved by an older page that sent the speakers-list name: the stored
    # snapshot is not what the board shows.
    _save(client, run, segment, "Voice 1")

    (quote,) = _board(client, project_id)
    assert (quote["speaker_name"], quote["speaker_saved_as"]) == ("Voice 2", "Voice 1")
    (row,) = _quote_csv(client, project_id)
    assert row["speaker_name"] == "Voice 2"
    assert list(row) == [
        "search_query", "left_context", "hit", "right_context", "speaker_name",
        "media_title", "start_seconds", "note", "saved_at",
    ]

    # A rename after saving shows on the board and in the CSV.
    with session_factory() as s:
        _rename_saved(s, run, "Priya Shah")
    (quote,) = _board(client, project_id)
    assert (quote["speaker_name"], quote["speaker_saved_as"]) == ("Priya Shah", None)
    (row,) = _quote_csv(client, project_id)
    assert row["speaker_name"] == "Priya Shah"
