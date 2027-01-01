"""The /runs execution-history browser end to end against real Postgres.

Covers resolver parity of the SQL classification, the orthogonal status/review
filters, keyset pagination (including identical-timestamp ties), and the route
rendering + error mapping.
"""

import html
import os
import re
import uuid
from collections.abc import Iterable
from datetime import UTC, datetime, timedelta
from html.parser import HTMLParser
from pathlib import Path
from secrets import token_urlsafe
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from tests.integration.conftest import seed_onboarded
from voxint.adjudication.resolver import (
    Resolution,
    label_count,
    label_states,
    unresolved_label_count,
    unresolved_label_exists,
)
from voxint.adjudication.transcript import TranscriptText, parse_transcript_text
from voxint.api.app import create_app
from voxint.api.auth import SESSION_COOKIE, create_session, new_session_token
from voxint.api.presentation import friendly_media_label
from voxint.api.runs_query import Cursor, list_runs
from voxint.config import Settings
from voxint.db.models import (
    EMBEDDING_DIM,
    AdjudicationDecision,
    ArtifactKind,
    AudioArtifact,
    DiarizationTurn,
    MediaItem,
    PipelineRun,
    RunStatus,
    Speaker,
    SpeakerAssignment,
    StageRun,
    TranscriptSegment,
)
from voxint.export import format_timespan
from voxint.export.filler_lists import DEFAULT_FILLER_LIST
from voxint.speakers.matching import MatchingGates
from voxint.users import create_user

_GATES = MatchingGates()

CREDS = ("reviewer", "s3cret")
SPACE = "titanet-large-v2"


def unit(dim: int) -> list[float]:
    vector = [0.0] * EMBEDDING_DIM
    vector[dim % EMBEDDING_DIM] = 1.0
    return vector


@pytest.fixture()
def client(
    session_factory: sessionmaker[Session], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> TestClient:
    # Shipped defaults: no .env file and no CONSOLE_* flag from the process
    # environment, so default-path assertions track the code default (#646).
    for name in list(os.environ):
        if name.upper().startswith("CONSOLE_"):
            monkeypatch.delenv(name)
    settings = Settings(
        voxint_user=CREDS[0],
        voxint_password=CREDS[1],
        media_root=tmp_path,
        runs_page_size=2,
        _env_file=None,
    )
    test_client = TestClient(create_app(settings=settings, session_factory=session_factory))
    test_client.auth = CREDS
    seed_onboarded(session_factory)
    return test_client


def make_run(
    session: Session,
    *,
    status: RunStatus = RunStatus.COMPLETED,
    created_at: datetime | None = None,
    labels: Iterable[str] = (),
    decided: Iterable[str] = (),
    grounded: Iterable[str] = (),
    ungrounded: Iterable[str] = (),
    orphan_decisions: Iterable[str] = (),
    orphan_grounded: Iterable[str] = (),
    claim: str | None = None,
    stages: Iterable[dict[str, Any]] = (),
    segments: Iterable[tuple[str | None, str, str | None]] = (),
    audio: bool = False,
    language: str | None = None,
    language_probability: float | None = None,
    error: str | None = None,
) -> uuid.UUID:
    """Seed one media item + run with controllable review state.

    ``labels`` become diarization turns. ``decided`` get a human decision,
    ``grounded``/``ungrounded`` a cosine proposal. ``orphan_*`` attach evidence
    for a label with NO turn (must be ignored). ``claim`` ∈ {None, live, expired}.
    ``stages`` are ``StageRun`` kwargs (the attempt ledger); ``segments`` are
    ``(diarization_label, raw_text, enhanced_text)`` transcript rows; ``audio``
    attaches a PREPROCESSED_AUDIO artifact row (path only — no file written).
    """
    media = MediaItem(source_path=f"incoming/{uuid.uuid4()}.wav")
    session.add(media)
    session.flush()
    run = PipelineRun(
        media_item_id=media.id,
        status=status.value,
        detected_language=language,
        detected_language_probability=language_probability,
        error=error,
    )
    if created_at is not None:
        run.created_at = created_at
    if claim is not None:
        now = datetime.now(tz=UTC)
        run.review_claim_token = uuid.uuid4()
        run.review_claimed_by = "reviewer"
        run.review_claimed_at = now
        run.review_claim_expires_at = (
            now + timedelta(hours=1) if claim == "live" else now - timedelta(hours=1)
        )
    session.add(run)
    session.flush()

    for index, label in enumerate(labels):
        session.add(
            DiarizationTurn(
                pipeline_run_id=run.id,
                turn_index=index,
                start_seconds=float(index * 10),
                end_seconds=float(index * 10 + 8),
                label=label,
                embedding=unit(index),
                embedding_space=SPACE,
            )
        )
    for label in (*decided, *orphan_decisions):
        session.add(
            AdjudicationDecision(
                pipeline_run_id=run.id,
                diarization_label=label,
                decision="exclude",
                operator="reviewer",
                idempotency_key=uuid.uuid4().hex,
            )
        )
    for label in (*grounded, *ungrounded, *orphan_grounded):
        speaker = Speaker(display_name=f"spk-{uuid.uuid4().hex[:10]}")
        session.add(speaker)
        session.flush()
        session.add(
            SpeakerAssignment(
                pipeline_run_id=run.id,
                diarization_label=label,
                speaker_id=speaker.id,
                method="cosine",
                confidence=0.9,
                grounded=label not in set(ungrounded),
            )
        )
    for spec in stages:
        session.add(StageRun(pipeline_run_id=run.id, **spec))
    for index, (seg_label, raw_text, enhanced_text) in enumerate(segments):
        session.add(
            TranscriptSegment(
                pipeline_run_id=run.id,
                segment_index=index,
                start_seconds=float(index * 10),
                end_seconds=float(index * 10 + 8),
                raw_text=raw_text,
                enhanced_text=enhanced_text,
                diarization_label=seg_label,
            )
        )
    if audio:
        session.add(
            AudioArtifact(
                pipeline_run_id=run.id,
                kind=ArtifactKind.PREPROCESSED_AUDIO.value,
                path=f"artifacts/{run.id}/normalized.wav",
            )
        )
    session.commit()
    return run.id


class _RunsGridParser(HTMLParser):
    """Collect text from each direct span child of a rendered runs row."""

    def __init__(self) -> None:
        super().__init__()
        self.rows: list[list[str]] = []
        # The row's id attribute ("run-row-<uuid>"), parallel to ``rows``: the
        # short run id is no longer visible row text, so tests match rows by it.
        self.row_ids: list[str] = []
        self._row_id = ""
        self._cells: list[list[str]] | None = None
        self._div_depth = 0
        self._span_depth = 0
        self._direct_cell: int | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "div":
            classes = dict(attrs).get("class", "") or ""
            if self._cells is None and "gt-row" in classes.split():
                self._cells = []
                self._row_id = dict(attrs).get("id", "") or ""
                self._div_depth = 1
            elif self._cells is not None:
                self._div_depth += 1
        elif tag == "span" and self._cells is not None:
            if self._div_depth == 1 and self._span_depth == 0:
                self._cells.append([])
                self._direct_cell = len(self._cells) - 1
            self._span_depth += 1

    def handle_endtag(self, tag: str) -> None:
        if self._cells is None:
            return
        if tag == "span":
            self._span_depth -= 1
            if self._span_depth == 0:
                self._direct_cell = None
        elif tag == "div":
            self._div_depth -= 1
            if self._div_depth == 0:
                self.rows.append([" ".join("".join(parts).split()) for parts in self._cells])
                self.row_ids.append(self._row_id)
                self._cells = None

    def handle_data(self, data: str) -> None:
        if self._cells is not None and self._direct_cell is not None:
            self._cells[self._direct_cell].append(data)


def _runs_grid_rows(body: str) -> list[list[str]]:
    parser = _RunsGridParser()
    parser.feed(body)
    return parser.rows


def _runs_grid_row(body: str, run_id: uuid.UUID) -> list[str]:
    parser = _RunsGridParser()
    parser.feed(body)
    return next(
        row for row, row_id in zip(parser.rows, parser.row_ids, strict=True)
        if row_id == f"run-row-{run_id}"
    )


# --- resolver parity: the SQL classification must match label_states() --------


def test_sql_classification_matches_resolver(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as session:
        cases = {
            "one_unresolved": make_run(
                session, labels=["S0", "S1"], grounded=["S0"]
            ),  # S1 needs a ruling
            "fully_resolved": make_run(
                session, labels=["S0", "S1"], decided=["S0"], grounded=["S1"]
            ),
            "ungrounded_is_unresolved": make_run(session, labels=["S0"], ungrounded=["S0"]),
            "zero_labels": make_run(session, labels=[]),
            "orphan_decision_ignored": make_run(
                session, labels=["S0"], orphan_decisions=["GHOST"]
            ),  # GHOST has no turn → still 1 unresolved
            "orphan_grounded_ignored": make_run(
                session, labels=["S0"], grounded=["S0"], orphan_grounded=["GHOST"]
            ),
        }

    with session_factory() as session:
        for name, run_id in cases.items():
            states = label_states(session, run_id)
            py_unresolved = sum(1 for s in states if s.resolution is Resolution.UNRESOLVED)
            py_labels = len(states)

            sql_exists = session.scalar(select(unresolved_label_exists(run_id)))
            sql_unresolved = session.scalar(select(unresolved_label_count(run_id)))
            sql_labels = session.scalar(select(label_count(run_id)))

            assert sql_exists is (py_unresolved > 0), name
            assert sql_unresolved == py_unresolved, name
            assert sql_labels == py_labels, name


# --- filters ------------------------------------------------------------------


def test_review_needed_and_resolved_partition_completed(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    with session_factory() as session:
        needs = make_run(session, labels=["S0", "S1"], grounded=["S0"])
        resolved = make_run(session, labels=["S0"], decided=["S0"])
        zero = make_run(session, labels=[])

    needed_page = client.get("/runs", params={"review": "needed"})
    assert needed_page.status_code == 200
    assert str(needs)[:8] in needed_page.text
    assert str(resolved)[:8] not in needed_page.text
    assert str(zero)[:8] not in needed_page.text

    resolved_page = client.get("/runs", params={"review": "resolved"}).text
    assert str(resolved)[:8] in resolved_page
    assert str(zero)[:8] in resolved_page  # zero-label completed is the complement
    assert str(needs)[:8] not in resolved_page


def test_shared_label_evidence_does_not_bleed_across_runs(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    # Regression: two completed runs share label "SHARED"; only one is grounded.
    # A mis-correlated EXISTS would let the grounded run's evidence resolve the
    # other run's identical label, hiding a run that genuinely needs a ruling.
    with session_factory() as session:
        needs = make_run(session, labels=["SHARED"])  # no evidence at all
        grounded = make_run(session, labels=["SHARED"], grounded=["SHARED"])

    needed = client.get("/runs", params={"review": "needed"}).text
    assert str(needs)[:8] in needed
    assert str(grounded)[:8] not in needed

    resolved = client.get("/runs", params={"review": "resolved"}).text
    assert str(grounded)[:8] in resolved
    assert str(needs)[:8] not in resolved


def test_zero_label_run_shows_no_speakers_badge(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    with session_factory() as session:
        make_run(session, labels=[])
    body = client.get("/runs", params={"review": "resolved"}).text
    assert "No speakers" in body


def test_source_path_is_html_escaped(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    # Guards the autoescape invariant against a future "linkify the path" change.
    payload = "incoming/<script>alert(1)</script>.wav"
    with session_factory() as session:
        media = MediaItem(source_path=payload)
        session.add(media)
        session.flush()
        session.add(PipelineRun(media_item_id=media.id, status=RunStatus.FAILED.value))
        session.commit()
    body = client.get("/runs").text
    assert "<script>alert(1)</script>" not in body
    assert "&lt;script&gt;" in body


def test_status_filter_and_orthogonal_empty_combo(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    with session_factory() as session:
        failed = make_run(session, status=RunStatus.FAILED, labels=["S0"])
        completed = make_run(session, labels=["S0"], grounded=["S0"])

    failed_page = client.get("/runs", params={"status": "failed"}).text
    assert str(failed)[:8] in failed_page
    assert str(completed)[:8] not in failed_page

    # status=failed & review=needed is intentionally empty (needed ⟹ completed).
    contradiction = client.get("/runs", params={"status": "failed", "review": "needed"})
    assert contradiction.status_code == 200
    assert str(failed)[:8] not in contradiction.text
    assert "No runs match" in contradiction.text


def test_claimed_filter_only_live_claims(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    with session_factory() as session:
        live = make_run(session, labels=["S0"], grounded=["S0"], claim="live")
        expired = make_run(session, labels=["S0"], grounded=["S0"], claim="expired")

    body = client.get("/runs", params={"review": "claimed"}).text
    assert str(live)[:8] in body
    assert str(expired)[:8] not in body
    # Single operator: the row is listed, but carries no claim pill (#935).
    assert _row(body, live) is not None
    assert not CLAIM_PILL.search(_row(body, live) or "")


CLAIM_PILL = re.compile(r'<span class="pill grounded">claimed(?: · reviewer)?</span>')


def _row(body: str, run_id: uuid.UUID) -> str | None:
    """The HTML of one run row, up to the next row (or the end)."""
    start = body.find(f'id="run-row-{run_id}"')
    if start < 0:
        return None
    end = body.find('id="run-row-', start + 1)
    return body[start:] if end < 0 else body[start:end]


def _multi_user_client(session_factory: sessionmaker[Session], tmp_path: Path) -> TestClient:
    seed_onboarded(session_factory)
    with session_factory() as session:
        admin = create_user(session, username="owner", password=token_urlsafe(16))
        session.commit()
        cookie = new_session_token()
        create_session(session, user_id=admin.id, token=cookie, ttl_seconds=3600)
        session.commit()
    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        voxint_multi_user=True,
        voxint_user="ignored",
        voxint_password="ignored",
        media_root=tmp_path,
    )
    return TestClient(
        create_app(settings=settings, session_factory=session_factory),
        cookies={SESSION_COOKIE: cookie},
        follow_redirects=False,
    )


# Every place a run row renders: the list, the Failed tab's singleton row,
# and the live-rows poll (which re-renders a row once after it finishes).
_ROW_PATHS = {
    "list": (RunStatus.COMPLETED, "/runs"),
    "failed singleton": (RunStatus.FAILED, "/runs?view=failed"),
    "live rows": (RunStatus.COMPLETED, "/runs/live-rows?ids={run_id}"),
}


@pytest.mark.parametrize("where", list(_ROW_PATHS))
def test_single_operator_runs_show_no_claim_pill(
    client: TestClient, session_factory: sessionmaker[Session], where: str
) -> None:
    """#935: with one operator, a live claim is only their own open editor,
    and re-matching no longer waits for it, so Runs does not mention it."""
    status, path = _ROW_PATHS[where]
    with session_factory() as session:
        live = make_run(session, status=status, labels=["S0"], grounded=["S0"], claim="live")
        session.commit()

    response = client.get(path.format(run_id=live))
    assert response.status_code == 200
    row = _row(response.text, live)
    assert row is not None
    assert not CLAIM_PILL.search(row)
    assert "claimed · reviewer" not in row


@pytest.mark.parametrize("where", list(_ROW_PATHS))
def test_multi_user_runs_keep_the_claim_pill(
    session_factory: sessionmaker[Session], tmp_path: Path, where: str
) -> None:
    """Another operator may hold the claim, so the pill still says who."""
    status, path = _ROW_PATHS[where]
    multi = _multi_user_client(session_factory, tmp_path)
    with session_factory() as session:
        live = make_run(session, status=status, labels=["S0"], grounded=["S0"], claim="live")
        session.commit()

    response = multi.get(path.format(run_id=live))
    assert response.status_code == 200
    row = _row(response.text, live)
    assert row is not None
    assert CLAIM_PILL.search(row)
    assert "claimed · reviewer" in row


def test_list_runs_elapsed_excludes_queue_wait_and_keeps_fallback(
    session_factory: sessionmaker[Session],
) -> None:
    created = datetime(2026, 8, 1, 12, 0, tzinfo=UTC)
    now = datetime.now(tz=UTC)
    with session_factory() as session:
        single_attempt = make_run(
            session,
            created_at=created,
            stages=(
                {
                    "stage": "acquire",
                    "status": "completed",
                    "started_at": created + timedelta(minutes=10),
                    "finished_at": created + timedelta(minutes=13, seconds=40),
                },
            ),
        )
        retried = make_run(
            session,
            created_at=created,
            stages=(
                {
                    "stage": "acquire",
                    "attempt": 1,
                    "status": "failed",
                    "started_at": created + timedelta(minutes=10),
                    "finished_at": created + timedelta(minutes=12),
                },
                {
                    "stage": "acquire",
                    "attempt": 2,
                    "status": "completed",
                    "started_at": created + timedelta(hours=9),
                    "finished_at": created + timedelta(hours=9, minutes=1, seconds=40),
                },
            ),
        )
        running = make_run(
            session,
            status=RunStatus.RUNNING,
            created_at=created,
            stages=(
                {
                    "stage": "acquire",
                    "attempt": 1,
                    "status": "running",
                    "started_at": created + timedelta(minutes=10),
                    "lease_expires_at": created + timedelta(minutes=11),
                },
                {
                    "stage": "acquire",
                    "attempt": 2,
                    "status": "running",
                    "started_at": now - timedelta(seconds=30),
                    "lease_expires_at": now + timedelta(minutes=10),
                },
            ),
        )
        queued = make_run(session, status=RunStatus.QUEUED, created_at=created)
        fallback = make_run(session, created_at=created)
        fallback_run = session.get(PipelineRun, fallback)
        assert fallback_run is not None
        fallback_run.updated_at = created + timedelta(seconds=75)
        session.commit()

        page = list_runs(
            session,
            status=None,
            review=None,
            cursor=None,
            page_size=10,
            gates=_GATES,
        )

    items = {item.run_id: item for item in page.items}
    assert items[single_attempt].elapsed_seconds == pytest.approx(220, abs=1)
    assert items[retried].elapsed_seconds == pytest.approx(220, abs=1)
    assert items[running].elapsed_seconds == pytest.approx(90, abs=5)
    assert items[queued].elapsed_seconds is None
    assert items[fallback].elapsed_seconds == pytest.approx(75, abs=1)


def test_runs_renders_took_for_completed_and_dash_for_queued(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    created = datetime(2026, 8, 1, 12, 0, tzinfo=UTC)
    with session_factory() as session:
        completed = make_run(
            session,
            created_at=created,
            stages=(
                {
                    "stage": "acquire",
                    "status": "completed",
                    "started_at": created + timedelta(minutes=10),
                    "finished_at": created + timedelta(minutes=13, seconds=40),
                },
            ),
        )
        queued = make_run(
            session,
            status=RunStatus.QUEUED,
            created_at=created + timedelta(minutes=1),
        )

    response = client.get("/runs")
    assert response.status_code == 200
    assert "<span>TOOK</span>" in response.text
    completed_row = _runs_grid_row(response.text, completed)
    queued_row = _runs_grid_row(response.text, queued)
    assert completed_row[4] == "3m40s"
    assert queued_row[4] == "—"


def _status_cell(body: str, run_id: uuid.UUID) -> str:
    return _runs_grid_row(body, run_id)[1]


def _percent(cell: str) -> int:
    return int(cell.rsplit("~", 1)[1].removesuffix("%"))


def test_running_status_chip_shows_stage_progress(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    now = datetime.now(tz=UTC)
    with session_factory() as session:
        run_id = make_run(
            session,
            status=RunStatus.RUNNING,
            stages=(
                {
                    "stage": "transcribe",
                    "status": "running",
                    "started_at": now - timedelta(seconds=300),
                },
            ),
        )
    _set_current_stage(session_factory, run_id, "transcribe")

    response = client.get("/runs")
    assert response.status_code == 200
    row = _runs_grid_row(response.text, run_id)
    assert len(row) == 7
    cell = row[1]
    assert cell.startswith("Transcribing ~")
    assert 50 <= _percent(cell) <= 55
    assert 'class="pill running"' in response.text
    assert (
        'title="Estimated from a typical time for this stage (not enough history '
        'yet), as of the last refresh"'
        in response.text
    )


def test_running_status_chip_uses_learned_stage_average(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    now = datetime.now(tz=UTC)
    history_start = now - timedelta(days=1)
    with session_factory() as session:
        make_run(
            session,
            status=RunStatus.COMPLETED,
            created_at=history_start,
            stages=tuple(
                {
                    "stage": "transcribe",
                    "attempt": attempt,
                    "status": "completed",
                    "started_at": history_start + timedelta(minutes=attempt * 20),
                    "finished_at": history_start
                    + timedelta(minutes=attempt * 20, seconds=1000),
                }
                for attempt in range(1, 4)
            ),
        )
        running = make_run(
            session,
            status=RunStatus.RUNNING,
            created_at=now,
            stages=(
                {
                    "stage": "transcribe",
                    "status": "running",
                    "started_at": now - timedelta(seconds=250),
                },
            ),
        )
    _set_current_stage(session_factory, running, "transcribe")

    body = client.get("/runs").text
    cell = _status_cell(body, running)
    assert cell.startswith("Transcribing ~")
    assert 25 <= _percent(cell) <= 27
    assert (
        'title="Estimated from recent finished attempts of this stage, as of the last refresh"'
        in body
    )


def test_running_status_chip_replaces_percentage_on_overrun(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    now = datetime.now(tz=UTC)
    with session_factory() as session:
        run_id = make_run(
            session,
            status=RunStatus.RUNNING,
            stages=(
                {
                    "stage": "transcribe",
                    "status": "running",
                    "started_at": now - timedelta(seconds=900),
                },
            ),
        )
    _set_current_stage(session_factory, run_id, "transcribe")

    status_cell = _status_cell(client.get("/runs").text, run_id)
    assert "Transcribing" in status_cell
    assert "taking longer" in status_cell
    assert "%" not in status_cell


def test_running_status_chip_stays_plain_without_matching_active_attempt(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    now = datetime.now(tz=UTC)
    with session_factory() as session:
        mismatched = make_run(
            session,
            status=RunStatus.RUNNING,
            created_at=now,
            stages=(
                {
                    "stage": "prepare",
                    "status": "running",
                    "started_at": now - timedelta(seconds=30),
                },
            ),
        )
        no_attempt = make_run(
            session,
            status=RunStatus.RUNNING,
            created_at=now + timedelta(seconds=1),
        )
    _set_current_stage(session_factory, mismatched, "transcribe")
    _set_current_stage(session_factory, no_attempt, "transcribe")

    body = client.get("/runs").text
    assert _status_cell(body, mismatched) == "Running"
    assert _status_cell(body, no_attempt) == "Running"


def test_running_status_chip_stays_plain_without_current_stage(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    now = datetime.now(tz=UTC)
    with session_factory() as session:
        run_id = make_run(
            session,
            status=RunStatus.RUNNING,
            stages=(
                {
                    "stage": "transcribe",
                    "status": "running",
                    "started_at": now - timedelta(seconds=30),
                },
            ),
        )

    assert _status_cell(client.get("/runs").text, run_id) == "Running"


def test_running_status_chip_uses_latest_active_attempt(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    now = datetime.now(tz=UTC)
    with session_factory() as session:
        run_id = make_run(
            session,
            status=RunStatus.RUNNING,
            stages=(
                {
                    "stage": "transcribe",
                    "attempt": 1,
                    "status": "running",
                    "started_at": now - timedelta(seconds=1800),
                },
                {
                    "stage": "transcribe",
                    "attempt": 2,
                    "status": "running",
                    "started_at": now - timedelta(seconds=60),
                },
            ),
        )
    _set_current_stage(session_factory, run_id, "transcribe")

    cell = _status_cell(client.get("/runs").text, run_id)
    assert cell.startswith("Transcribing ~")
    assert 10 <= _percent(cell) <= 15


def test_non_running_status_chips_are_unchanged(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    now = datetime.now(tz=UTC)
    active_attempt = {
        "stage": "transcribe",
        "status": "running",
        "started_at": now - timedelta(seconds=60),
    }
    with session_factory() as session:
        queued = make_run(
            session,
            status=RunStatus.QUEUED,
            created_at=now,
            stages=(active_attempt,),
        )
        awaiting = make_run(
            session,
            status=RunStatus.AWAITING_ADJUDICATION,
            created_at=now + timedelta(seconds=1),
            stages=(active_attempt,),
        )
    _set_current_stage(session_factory, queued, "transcribe")
    _set_current_stage(session_factory, awaiting, "transcribe")

    first = client.get("/runs").text
    assert _status_cell(first, queued) == "Queued"
    assert _status_cell(first, awaiting) == "Needs review"
    assert "%" not in _status_cell(first, queued)
    assert "%" not in _status_cell(first, awaiting)

    with session_factory() as session:
        paused = make_run(
            session,
            status=RunStatus.PAUSED,
            created_at=now + timedelta(seconds=2),
        )
        completed = make_run(
            session,
            status=RunStatus.COMPLETED,
            created_at=now + timedelta(seconds=3),
        )
    second = client.get("/runs").text
    assert _status_cell(second, paused) == "Paused"
    assert _status_cell(second, completed) == "Completed"


def test_archived_running_status_chip_stays_plain(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    now = datetime.now(tz=UTC)
    with session_factory() as session:
        run_id = make_run(
            session,
            status=RunStatus.RUNNING,
            stages=(
                {
                    "stage": "transcribe",
                    "status": "running",
                    "started_at": now - timedelta(seconds=300),
                },
            ),
        )
        run = session.get(PipelineRun, run_id)
        assert run is not None
        run.current_stage = "transcribe"
        run.archived_at = now
        session.commit()

    body = client.get("/runs?archived=1").text
    cell = _status_cell(body, run_id)
    assert cell.startswith("Running")
    assert "Transcribing" not in cell
    assert "%" not in cell
    assert "Estimated from" not in body


def test_failed_group_and_run_rows_have_seven_cells(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    with session_factory() as session:
        make_run(session, status=RunStatus.FAILED, error="decoder unavailable")
        make_run(session, status=RunStatus.FAILED, error="decoder unavailable")

    response = client.get("/runs?view=failed")
    assert response.status_code == 200
    rows = _runs_grid_rows(response.text)
    assert any("2 failed runs" in cell for row in rows for cell in row)
    assert rows
    assert all(len(row) == 7 for row in rows)


# --- keyset pagination --------------------------------------------------------


def _walk(session: Session) -> list[uuid.UUID]:
    seen: list[uuid.UUID] = []
    cursor: Cursor | None = None
    for _ in range(100):  # guard against a cursor that never terminates
        page = list_runs(
            session,
            status=None,
            review=None,
            cursor=cursor,
            page_size=2,
            gates=_GATES,
        )
        seen.extend(item.run_id for item in page.items)
        if page.next_cursor is None:
            break
        cursor = page.next_cursor
    return seen


def test_keyset_walks_all_runs_newest_first(
    session_factory: sessionmaker[Session],
) -> None:
    base = datetime(2026, 8, 1, 12, 0, 0, tzinfo=UTC)
    with session_factory() as session:
        ids = [
            make_run(session, labels=["S0"], created_at=base + timedelta(minutes=i))
            for i in range(5)
        ]
    with session_factory() as session:
        walked = _walk(session)
    assert walked == list(reversed(ids))  # newest first, every run exactly once


def test_list_runs_exposes_current_stage_and_latest_matching_attempt(
    session_factory: sessionmaker[Session],
) -> None:
    now = datetime.now(tz=UTC)
    later = now - timedelta(seconds=60)
    with session_factory() as session:
        matching = make_run(
            session,
            status=RunStatus.RUNNING,
            created_at=now,
            stages=(
                {
                    "stage": "transcribe",
                    "attempt": 1,
                    "status": "running",
                    "started_at": now - timedelta(seconds=1800),
                },
                {
                    "stage": "transcribe",
                    "attempt": 2,
                    "status": "running",
                    "started_at": later,
                },
            ),
        )
        no_match = make_run(
            session,
            status=RunStatus.RUNNING,
            created_at=now + timedelta(seconds=1),
            stages=(
                {
                    "stage": "prepare",
                    "status": "running",
                    "started_at": now - timedelta(seconds=30),
                },
            ),
        )
        for run_id in (matching, no_match):
            run = session.get(PipelineRun, run_id)
            assert run is not None
            run.current_stage = "transcribe"
        session.commit()

        page = list_runs(
            session,
            status=None,
            review=None,
            cursor=None,
            page_size=2,
            gates=_GATES,
        )

    items = {item.run_id: item for item in page.items}
    assert items[matching].current_stage == "transcribe"
    assert items[matching].stage_started_at == later
    assert items[no_match].current_stage == "transcribe"
    assert items[no_match].stage_started_at is None


def test_keyset_walk_unchanged_when_middle_run_has_multiple_active_attempts(
    session_factory: sessionmaker[Session],
) -> None:
    base = datetime(2026, 9, 14, 12, 0, tzinfo=UTC)
    later = base + timedelta(minutes=1, seconds=30)
    with session_factory() as session:
        oldest = make_run(session, created_at=base)
        middle = make_run(
            session,
            status=RunStatus.RUNNING,
            created_at=base + timedelta(minutes=1),
            stages=(
                {
                    "stage": "transcribe",
                    "attempt": 1,
                    "status": "running",
                    "started_at": base + timedelta(minutes=1, seconds=10),
                },
                {
                    "stage": "transcribe",
                    "attempt": 2,
                    "status": "running",
                    "started_at": later,
                },
            ),
        )
        newest = make_run(session, created_at=base + timedelta(minutes=2))
        middle_run = session.get(PipelineRun, middle)
        assert middle_run is not None
        middle_run.current_stage = "transcribe"
        session.commit()

        first_page = list_runs(
            session,
            status=None,
            review=None,
            cursor=None,
            page_size=2,
            gates=_GATES,
        )
        walked = _walk(session)

    assert [item.run_id for item in first_page.items] == [newest, middle]
    assert first_page.items[1].stage_started_at == later
    assert walked == [newest, middle, oldest]


def test_keyset_breaks_identical_timestamp_ties(
    session_factory: sessionmaker[Session],
) -> None:
    same = datetime(2026, 8, 1, 12, 0, 0, tzinfo=UTC)
    with session_factory() as session:
        ids = {make_run(session, labels=["S0"], created_at=same) for _ in range(5)}
    with session_factory() as session:
        walked = _walk(session)
    assert len(walked) == 5
    assert set(walked) == ids  # no drops, no duplicates across the tie boundary


def test_route_older_link_advances(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    base = datetime(2026, 8, 1, 12, 0, 0, tzinfo=UTC)
    with session_factory() as session:
        for i in range(3):
            make_run(session, labels=["S0"], created_at=base + timedelta(minutes=i))

    first = client.get("/runs")
    assert first.status_code == 200
    assert "Older →" in first.text
    # The "Older" anchor, not the nav links; unescape &amp; back to & for the request.
    match = re.search(r'href="([^"]+)"[^>]*>Older', first.text)
    assert match is not None
    href = html.unescape(match.group(1))
    assert href.startswith("/runs?cursor=")

    second = client.get(href)
    assert second.status_code == 200
    # Page 1 held 2 rows; page 2 holds the last and has no further page.
    assert "Older →" not in second.text


# --- error mapping ------------------------------------------------------------


def test_invalid_cursor_is_400(client: TestClient) -> None:
    assert client.get("/runs", params={"cursor": "!!garbage!!"}).status_code == 400


@pytest.mark.parametrize(
    "params",
    [{"status": "nonsense"}, {"review": "someday"}],
)
def test_invalid_filter_is_422(client: TestClient, params: dict[str, str]) -> None:
    assert client.get("/runs", params=params).status_code == 422


def test_empty_filters_render_all(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    with session_factory() as session:
        make_run(session, labels=["S0"], grounded=["S0"])
    # A blank select submission sends status=&review= — must mean "all", not 422.
    resp = client.get("/runs", params={"status": "", "review": ""})
    assert resp.status_code == 200


# --- run detail + stage ledger ------------------------------------------------


def test_run_detail_restart_choices_are_plain_words(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    """#893: the Restart menu names what each choice redoes, never a stage name,
    and does not offer "getting the recording" twice (it is the same as the start)."""
    with session_factory() as session:
        run_id = make_run(session, labels=["S0"], grounded=["S0"])
    body = client.get(f"/runs/{run_id}").text
    menu = body[body.index('id="restart-stage"') : body.index("</select>")]
    for label in (
        "From the start (redo everything)",
        "From preparing audio",
        "From transcribing",
        "From separating voices",
        "From the clean-up and speaker matching",
        "From the last step only",
    ):
        assert label in menu
    assert 'value="acquire"' not in menu
    for jargon in ("Acquire", "Diarize", "Enhance", "Finalize", "all stages"):
        assert jargon not in menu
    assert '<label for="restart-stage">Restart</label>' in body
    assert "Earlier attempts stay listed under\n    Processing steps below." in body


def test_run_detail_shows_stage_ledger(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    base = datetime(2026, 8, 1, 12, 0, 0, tzinfo=UTC)
    with session_factory() as session:
        run_id = make_run(
            session,
            labels=["S0"],
            grounded=["S0"],
            stages=[
                {
                    "stage": "prepare",
                    "status": "completed",
                    "attempt": 1,
                    "worker_id": "worker-a",
                    "started_at": base,
                    "finished_at": base + timedelta(seconds=5),
                },
                {
                    "stage": "transcribe",
                    "status": "failed",
                    "attempt": 1,
                    "worker_id": "worker-a",
                    "started_at": base + timedelta(seconds=10),
                    "error": "asr exploded",
                },
                {
                    "stage": "transcribe",
                    "status": "completed",
                    "attempt": 2,
                    "worker_id": "worker-b",
                    "started_at": base + timedelta(seconds=20),
                },
            ],
        )
    resp = client.get(f"/runs/{run_id}")
    assert resp.status_code == 200
    body = resp.text
    assert "prepare" in body and "transcribe" in body
    assert "asr exploded" in body  # the failed attempt's error surfaces
    assert "worker-a" in body and "worker-b" in body  # both attempts' workers
    # Chronological by started_at — prepare precedes the transcribe attempts.
    # Scoped to the ledger table: cards above it (pipeline models, glossary,
    # detected language) legitimately contain these stage words in prose.
    ledger = body[body.index("Processing steps</h2>") :]
    assert ledger.index("prepare") < ledger.index("transcribe")
    # V3 grid-table: the stage ledger renders as a CSS-grid data view with an
    # aria-labelled region.
    assert 'class="grid-table"' in body
    assert 'aria-label="Processing steps"' in body
    assert "Stage ledger" not in body
    assert "STAGE" in body
    # Status is never colour-only on the detail page: the run-status pill and each
    # stage-status pill carry their state word as text inside the span.
    assert 'class="chip chip-ok ">Completed</span>' in body
    assert 'class="chip chip-danger ">Failed</span>' in body


def test_run_detail_unknown_run_404(client: TestClient) -> None:
    assert client.get(f"/runs/{uuid.uuid4()}").status_code == 404


def _set_current_stage(
    session_factory: sessionmaker[Session], run_id: uuid.UUID, stage: str
) -> None:
    with session_factory() as session:
        run = session.get(PipelineRun, run_id)
        assert run is not None
        run.current_stage = stage
        session.commit()


def test_failed_model_stage_shows_service_hint(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    # A run failed at a model-service stage gets static guidance (start a
    # compute tier, then requeue) — no live probe on this page.
    with session_factory() as session:
        run_id = make_run(session, status=RunStatus.FAILED, labels=["S0"])
    _set_current_stage(session_factory, run_id, "transcribe")
    body = client.get(f"/runs/{run_id}").text
    assert "This stage needs Voxint's model services" in body
    assert "compose.cpu.yaml" in body and "compose.gpu.yaml" in body


def test_failed_non_model_stage_has_no_service_hint(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    with session_factory() as session:
        run_id = make_run(session, status=RunStatus.FAILED, labels=["S0"])
    _set_current_stage(session_factory, run_id, "acquire")
    body = client.get(f"/runs/{run_id}").text
    assert "This stage needs Voxint's model services" not in body


def test_run_detail_present_only_links(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    with session_factory() as session:
        full = make_run(
            session,
            labels=["S0"],
            grounded=["S0"],
            audio=True,
            segments=[("S0", "hello", None)],
        )
        bare = make_run(session, status=RunStatus.FAILED, labels=[])

    full_body = client.get(f"/runs/{full}").text
    assert f"/media/{full}" in full_body
    assert f"/runs/{full}/transcript" in full_body
    # Issue #567: /review link replaced by "Open in editor" + command-bar Editor link.
    assert "Open in editor" in full_body

    bare_body = client.get(f"/runs/{bare}").text
    assert f"/media/{bare}" not in bare_body
    assert f"/runs/{bare}/transcript" not in bare_body
    assert "No audio or transcript yet." in bare_body


def test_runs_list_links_to_detail(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    with session_factory() as session:
        run_id = make_run(session, labels=["S0"], grounded=["S0"])
    body = client.get("/runs").text
    assert f'href="/runs/{run_id}"' in body
    # V3 grid-table: the runs list renders as a CSS-grid data view with an
    # aria-labelled region, stacked into cards on phones (#872).
    assert 'class="grid-table gt-stack"' in body
    assert 'aria-label="Runs"' in body
    assert "RUN" in body
    # Status is never colour-only here either: the humanized label sits inside the
    # status pill span (the run is COMPLETED by default).
    assert 'class="chip chip-ok ">Completed</span>' in body


# --- transcript (shared resolver-attributed presenter) ------------------------


def test_parse_transcript_text_defaults_and_rejects() -> None:
    # Default is now 'corrected' (operator-effective) — issue #58. It renders
    # identically to 'enhanced' until a correction exists, so this is a contract
    # change, not a behavior change for uncorrected runs.
    assert parse_transcript_text(None) is TranscriptText.CORRECTED
    assert parse_transcript_text("") is TranscriptText.CORRECTED
    assert parse_transcript_text("corrected") is TranscriptText.CORRECTED
    assert parse_transcript_text("raw") is TranscriptText.RAW
    assert parse_transcript_text("enhanced") is TranscriptText.ENHANCED
    with pytest.raises(ValueError):
        parse_transcript_text("sideways")


# Interactive transcript page tests (variants, island props, fallback lines,
# color classes, text validation) were removed in issue #158: the interactive
# transcript stepper is retired and redirects to the media editor.


def test_transcript_unknown_run_404(client: TestClient) -> None:
    assert client.get(f"/runs/{uuid.uuid4()}/transcript").status_code == 404


def test_transcript_unknown_run_beats_bad_text(client: TestClient) -> None:
    # Run lookup precedes text parsing: an unknown run with invalid text is a
    # 404 (run-not-found), never a 422 (bad text) — the spec's ordering claim.
    resp = client.get(f"/runs/{uuid.uuid4()}/transcript", params={"text": "sideways"})
    assert resp.status_code == 404


def test_run_detail_multi_artifact_hides_audio_link(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    # Two PREPROCESSED_AUDIO rows: /media requires exactly one and 404s, so the
    # detail page must not offer an Audio link it cannot serve. audio_available
    # reuses the same exactly-one predicate, so the link is withheld.
    with session_factory() as session:
        run_id = make_run(session, labels=["S0"], grounded=["S0"], audio=True)
        session.add(
            AudioArtifact(
                pipeline_run_id=run_id,
                kind=ArtifactKind.PREPROCESSED_AUDIO.value,
                path=f"artifacts/{run_id}/normalized-2.wav",
            )
        )
        session.commit()
    assert f"/media/{run_id}" not in client.get(f"/runs/{run_id}").text


# test_export_bytes_exact_and_html_shares_lines and test_transcript_html_escaped
# were removed in issue #158 (interactive transcript retired; export byte-exact
# tests are covered by test_export_formats_content_types_and_payloads).


# --- read mode + Markdown export (issue #65) ----------------------------------


def test_transcript_read_mode_groups_and_drops_island(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    # Read mode renders paragraphs from the SAME resolver + the SAME grouping the
    # Markdown export uses: adjacent same-speaker lines merge into one paragraph,
    # a speaker change starts a new one, and no player island is mounted.
    with session_factory() as session:
        run_id = make_run(
            session,
            labels=["S0", "S1"],  # unresolved → speaker == bare label (predictable)
            segments=[
                ("S0", "hello", None),  # [0, 8]
                ("S0", "there", None),  # [10, 18]  merges with the line above
                ("S1", "bye", None),  # [20, 28]  new speaker → new paragraph
            ],
        )
    resp = client.get(f"/runs/{run_id}/transcript", params={"read": "1", "timestamps": "false"})
    assert resp.status_code == 200
    body = resp.text
    # Two paragraphs: S0's two lines merged, S1 alone.
    assert body.count('<strong class="read-speaker">S0:</strong>') == 1
    assert body.count('<p class="read-para">') == 2
    assert "<h2>" not in body
    assert body.count('<strong class="read-speaker">S1:</strong>') == 1
    assert "hello there" in body  # joined with a single ASCII space
    # Read mode is pure server-rendered HTML — no player island, no props JSON.
    assert 'data-island="transcript-player"' not in body
    # timestamps=false → no time-range bracket anywhere in the reading copy.
    assert "[00:00:" not in body


def test_transcript_read_mode_timestamps_toggle(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    with session_factory() as session:
        run_id = make_run(
            session,
            labels=["S0"],
            segments=[("S0", "hello", None), ("S0", "there", None)],  # [0,8]+[10,18]
        )
    # timestamps=true opens the merged paragraph with its start clock.
    on = client.get(f"/runs/{run_id}/transcript", params={"read": "1", "timestamps": "true"}).text
    assert '<span class="t">[00:00:00]</span>' in on
    assert format_timespan(0.0, 18.0) not in on
    # timestamps=false → no bracketed range.
    off = client.get(f"/runs/{run_id}/transcript", params={"read": "1", "timestamps": "false"}).text
    assert format_timespan(0.0, 18.0) not in off
    assert "[00:00:" not in off


@pytest.mark.parametrize("continuation", [True, False])
def test_transcript_read_mode_continuation_and_minute_marker(
    client: TestClient, session_factory: sessionmaker[Session], continuation: bool,
) -> None:
    with session_factory() as session:
        run_id = make_run(
            session, labels=["S0"],
            segments=[("S0", "hello", None), ("S0", "there", None)],
        )
        segments = session.scalars(select(TranscriptSegment).where(
            TranscriptSegment.pipeline_run_id == run_id,
        ).order_by(TranscriptSegment.segment_index)).all()
        segments[0].start_seconds = 55
        segments[0].end_seconds = 56 if continuation else 59
        segments[1].start_seconds = 61
        segments[1].end_seconds = 65
        session.commit()
    for timestamps in (True, False):
        body = client.get(f"/runs/{run_id}/transcript", params={
            "read": "1", "timestamps": str(timestamps).lower(),
        }).text
        clock = '<span class="t">[00:00:55]</span> ' if timestamps else ""
        speaker = '<strong class="read-speaker">S0:</strong> '
        if continuation:
            next_clock = '<span class="t">[00:01:01]</span> ' if timestamps else ""
            assert f'<p class="read-para">{clock}{speaker}hello</p>' in body
            assert f'<p class="read-para read-cont">{next_clock}there</p>' in body
            assert body.count('<p class="read-para') == 2
        else:
            marker = '<span class="t">[00:01:00]</span> ' if timestamps else ""
            assert f'<p class="read-para">{clock}{speaker}hello {marker}there</p>' in body
            assert body.count('<p class="read-para') == 1
        assert body.count(speaker) == 1
        assert "<h2>" not in body
        if not timestamps:
            assert '<span class="t">' not in body
            assert "[00:00:" not in body
            assert "[00:01:" not in body


def test_transcript_read_mode_word_timed_speaker_change(
    client: TestClient, session_factory: sessionmaker[Session],
) -> None:
    from tests.integration.test_turn_exports import seed_words

    with session_factory() as session:
        run_id = seed_words(session)
    body = client.get(f"/runs/{run_id}/transcript", params={"read": "1"}).text
    assert body.count('<p class="read-para">') == 2
    assert (
        '<p class="read-para"><span class="t">[00:00:00]</span> '
        '<strong class="read-speaker">Alex:</strong> Hello</p>'
    ) in body
    assert (
        '<p class="read-para"><span class="t">[00:00:01]</span> '
        '<strong class="read-speaker">Sam:</strong> there.</p>'
    ) in body
    assert "<h2>" not in body
    assert 'data-island="transcript-player"' not in body


def test_transcript_read_mode_preserves_query_in_toggles(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    with session_factory() as session:
        run_id = make_run(session, labels=["S0"], segments=[("S0", "raw hi", "enh hi")])
    body = client.get(
        f"/runs/{run_id}/transcript",
        params={"read": "1", "timestamps": "false", "text": "raw"},
    ).text
    base = f"/runs/{run_id}/transcript"
    # Exit drops read but keeps the text variant; the timestamps toggle flips the
    # flag while keeping read + variant; variant tabs keep read + timestamps.
    assert f'href="{base}?text=raw"' in body
    assert f'href="{base}?text=raw&read=1&timestamps=true"' in body
    assert f'href="{base}?text=raw&read=1&timestamps=false"' in body
    # #893: the tabs read in plain words; "raw" is "As transcribed".
    assert 'aria-current="page">As transcribed' in body


def test_transcript_tabs_and_file_name_are_plain(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    """#893: the version tabs say what sets each apart, and the page shows the
    file's name, never its folder path."""
    with session_factory() as session:
        run_id = make_run(session, labels=["S0"], segments=[("S0", "raw hi", "enh hi")])
        source_path = session.get(PipelineRun, run_id).media_item.source_path  # type: ignore[union-attr]
    body = client.get(f"/runs/{run_id}/transcript", params={"read": "1"}).text
    nav = body[body.index('aria-label="Transcript version"') :]
    nav = nav[: nav.index("</nav>")]
    assert ">With your edits</a>" in nav
    assert ">Before your edits</a>" in nav
    assert ">As transcribed</a>" in nav
    for old in (">corrected<", ">enhanced<", ">raw<"):
        assert old not in nav
    assert "Before your edits: Voxint's automatic corrections only." in body
    assert source_path.startswith("incoming/")
    assert "incoming/" not in body


# test_transcript_read_mode_entry_link_on_normal_view and
# test_export_menu_read_link_keeps_active_variant were removed in issue #158
# (interactive transcript retired; read mode entry is now via the editor).


def test_transcript_read_mode_attribution_matches_export(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    # Read mode shares speaker resolution with the exports: the SAME
    # corrected→enhanced→raw precedence and the SAME speaker attribution, so a
    # grounded name and an excluded label read identically across both surfaces.
    with session_factory() as session:
        run_id = make_run(
            session,
            labels=["S0", "S1"],
            grounded=["S0"],
            decided=["S1"],  # exclude
            segments=[("S0", "s0 raw", "s0 enh"), ("S1", "s1 raw", None)],
        )
        s0 = session.execute(
            select(Speaker.display_name)
            .join(SpeakerAssignment, SpeakerAssignment.speaker_id == Speaker.id)
            .where(
                SpeakerAssignment.pipeline_run_id == run_id,
                SpeakerAssignment.diarization_label == "S0",
            )
        ).scalar_one()
    read = client.get(f"/runs/{run_id}/transcript", params={"read": "1"}).text
    assert f'<strong class="read-speaker">{s0}:</strong>' in read  # grounded → display name
    assert "s0 enh" in read  # default corrected → enhanced fallback
    assert '<strong class="read-speaker">S1 (not a person):</strong>' in read
    assert "s1 raw" in read  # enhanced NULL → raw fallback
    export = client.get(f"/review/{run_id}/export.txt").text
    assert s0 in export and "S1 (not a person)" in export
    markdown = client.get(f"/review/{run_id}/export.md").text
    assert f"**{s0}:**" in markdown and "**S1 (not a person):**" in markdown
    # A raw read view ignores the enhancement, exactly like the raw export.
    raw = client.get(f"/runs/{run_id}/transcript", params={"read": "1", "text": "raw"}).text
    assert "s0 raw" in raw and "s0 enh" not in raw


def test_transcript_read_mode_escapes_hostile_text(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    payload = "<script>alert(1)</script>"
    with session_factory() as session:
        run_id = make_run(session, labels=["S0"], segments=[("S0", payload, None)])
    body = client.get(f"/runs/{run_id}/transcript", params={"read": "1", "text": "raw"}).text
    assert payload not in body  # Jinja autoescape neutralizes raw HTML
    assert "&lt;script&gt;" in body


def test_transcript_read_mode_empty_projection_shows_empty_message(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    # Read mode gates on its own rows: a run whose only segment renders no
    # text yields the empty message, never an empty reading container.
    with session_factory() as session:
        run_id = make_run(session, labels=["S0"], segments=[("S0", "   ", None)])
    body = client.get(f"/runs/{run_id}/transcript", params={"read": "1", "text": "raw"}).text
    assert "This run has no transcript lines." in body
    assert '<div class="read-mode">' not in body


def test_transcript_read_mode_empty_run(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    with session_factory() as session:
        run_id = make_run(session, labels=[])  # no segments
    body = client.get(f"/runs/{run_id}/transcript", params={"read": "1"}).text
    assert "This run has no transcript lines." in body
    assert "<h2>" not in body


def test_transcript_read_mode_rejects_bad_text(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    with session_factory() as session:
        run_id = make_run(session, labels=["S0"], grounded=["S0"])
    resp = client.get(f"/runs/{run_id}/transcript", params={"read": "1", "text": "sideways"})
    assert resp.status_code == 422


def _read_cleanup_run(session: Session) -> uuid.UUID:
    """Word-timed speaker changes, an F5 seam, a marker and continuations."""
    run_id = make_run(session, segments=[
        ("S0", "um we we go we uh we stay", None),
        ("S0", "Next", None), ("S0", "minute", None), ("S0", "Later", None),
    ])
    segments = session.scalars(select(TranscriptSegment).where(
        TranscriptSegment.pipeline_run_id == run_id,
    ).order_by(TranscriptSegment.segment_index)).all()
    segments[0].words = [
        {"word": word, "start": i, "end": i + 1}
        for i, word in enumerate(("um", " we", " we", " go", " we", " uh", " we", " stay"))
    ]
    for seg, start, end in zip(segments[1:], (59, 61, 70), (60, 62, 71), strict=True):
        seg.start_seconds, seg.end_seconds = start, end
    for i, (start, end, label) in enumerate(((0, 5, "S0"), (5, 6, "S1"), (6, 72, "S0"))):
        session.add(DiarizationTurn(
            pipeline_run_id=run_id, turn_index=i, start_seconds=start,
            end_seconds=end, label=label, skip_reason="too_short",
        ))
    session.commit()
    return run_id


def _read_paragraphs(body: str) -> list[dict[str, Any]]:
    rows = []
    for paragraph in re.findall(r'<p class="read-para[^"]*">(.*?)</p>', body):
        clock_match = re.match(r'<span class="t">(.*?)</span> ', paragraph)
        clock = clock_match[1] if clock_match else None
        if clock_match:
            paragraph = paragraph[clock_match.end():]
        speaker_match = re.match(r'<strong class="read-speaker">(.*?):</strong> ', paragraph)
        speaker = html.unescape(speaker_match[1]) if speaker_match else None
        if speaker_match:
            paragraph = paragraph[speaker_match.end():]
        chunks = re.split(r'<span class="t">(.*?)</span> ', paragraph)
        runs = [{"marker": None, "text": html.unescape(chunks[0].strip())}]
        runs.extend({"marker": chunks[i], "text": html.unescape(chunks[i + 1].strip())}
                    for i in range(1, len(chunks), 2))
        rows.append({"speaker": speaker, "clock": clock, "runs": runs})
    return rows


def _markdown_paragraphs(body: str) -> list[dict[str, Any]]:
    rows = []
    for paragraph in body.strip().split("\n\n")[1:]:
        clock_match = re.match(r"(\[\d\d:\d\d:\d\d\]) ", paragraph)
        clock = clock_match[1] if clock_match else None
        if clock_match:
            paragraph = paragraph[clock_match.end():]
        speaker_match = re.match(r"\*\*(.*?):\*\* ", paragraph)
        speaker = speaker_match[1] if speaker_match else None
        if speaker_match:
            paragraph = paragraph[speaker_match.end():]
        chunks = re.split(r"(\[\d\d:\d\d:\d\d\]) ", paragraph)
        runs = [{"marker": None, "text": chunks[0].strip()}]
        runs.extend({"marker": chunks[i], "text": chunks[i + 1].strip()}
                    for i in range(1, len(chunks), 2))
        rows.append({"speaker": speaker, "clock": clock, "runs": runs})
    return rows


@pytest.mark.parametrize("fillers,repeats", [(True, False), (False, True), (True, True)])
@pytest.mark.parametrize("timestamps", [True, False])
def test_read_cleanup_response_parity(
    client: TestClient, session_factory: sessionmaker[Session],
    fillers: bool, repeats: bool, timestamps: bool,
) -> None:
    from voxint.adjudication.turns import attributed_turns
    from voxint.export import format_clock
    from voxint.export.reading import layout_turns
    from voxint.export.turn_filters import apply_turn_filters

    with session_factory() as session:
        run_id = _read_cleanup_run(session)
    params = {"text": "raw", "timestamps": str(timestamps).lower(),
              "fillers": "drop" if fillers else "keep", "repeats": "drop" if repeats else "keep"}
    response = client.get(f"/runs/{run_id}/transcript", params={"read": "1", **params})
    markdown = client.get(f"/review/{run_id}/export.md", params=params)
    assert response.status_code == markdown.status_code == 200
    expected = []
    initial = (
        [("S0", "[00:00:01]", "We go we we stay" if repeats else "We we go we we stay")]
        if fillers else [
            ("S0", "[00:00:00]", "um we go we"),
            ("S1", "[00:00:05]", "uh"),
            ("S0", "[00:00:06]", "we stay"),
        ]
    )
    for speaker, clock, text in initial:
        expected.append({"speaker": speaker, "clock": clock if timestamps else None,
                         "runs": [{"marker": None, "text": text}]})
    expected.extend([
        {"speaker": None, "clock": "[00:00:59]" if timestamps else None,
         "runs": [{"marker": None, "text": "Next"},
                  {"marker": "[00:01:00]" if timestamps else None, "text": "minute"}]},
        {"speaker": None, "clock": "[00:01:10]" if timestamps else None,
         "runs": [{"marker": None, "text": "Later"}]},
    ])
    # Without clocks, response text has no boundary at the hidden minute marker.
    if not timestamps:
        expected[-2]["runs"] = [{"marker": None, "text": "Next minute"}]
    assert _read_paragraphs(response.text) == _markdown_paragraphs(markdown.text) == expected
    with session_factory() as session:
        paragraphs = layout_turns(apply_turn_filters(
            attributed_turns(session, run_id, text=TranscriptText.RAW),
            fillers=DEFAULT_FILLER_LIST if fillers else None, drop_repeats=repeats,
        ).turns)
    assert response.context["read_rows"] == [
        {"speaker": None if p.continuation else p.speaker,
         "clock": format_clock(p.start_seconds) if timestamps else None,
         "runs": [{"marker": format_clock(r.marker_seconds)
                   if timestamps and r.marker_seconds is not None else None, "text": r.text}
                  for r in p.runs]}
        for p in paragraphs
    ]


@pytest.mark.parametrize("value", [None, "keep", ""])
def test_read_cleanup_defaults(
    client: TestClient, session_factory: sessionmaker[Session], value: str | None,
) -> None:
    with session_factory() as session:
        run_id = make_run(session, segments=[("S0", "um we we go", None)])
    params = {"read": "1", "timestamps": "false"}
    if value is not None:
        params.update(fillers=value, repeats=value)
    response = client.get(f"/runs/{run_id}/transcript", params=params)
    assert response.status_code == 200
    assert _read_paragraphs(response.text) == [
        {"speaker": "S0", "clock": None, "runs": [{"marker": None, "text": "um we we go"}]},
    ]
    assert "Left out " not in response.text
    assert "fillers=keep" not in response.text and "repeats=keep" not in response.text


@pytest.mark.parametrize("fillers,repeats", [(False, False), (True, False),
                                           (False, True), (True, True)])
@pytest.mark.parametrize("timestamps", [True, False])
def test_read_cleanup_exact_links(
    client: TestClient, session_factory: sessionmaker[Session],
    fillers: bool, repeats: bool, timestamps: bool,
) -> None:
    with session_factory() as session:
        run_id = make_run(session, segments=[("S0", "hello", None)])
    base = f"/runs/{run_id}/transcript"
    body = client.get(base, params={
        "read": "1", "text": "raw", "timestamps": str(timestamps).lower(),
        "fillers": "drop" if fillers else "keep", "repeats": "drop" if repeats else "",
    }).text
    def url(text: str, times: bool, f: bool, r: bool) -> str:
        return (f"{base}?text={text}&read=1&timestamps={str(times).lower()}"
                + ("&fillers=drop" if f else "") + ("&repeats=drop" if r else ""))
    versions = re.search(r'aria-label="Transcript version">(.*?)</nav>', body, re.S)
    options = re.search(r'aria-label="Reading view options">(.*?)</nav>', body, re.S)
    assert versions is not None and options is not None
    # The run has no enhanced text, so its enhanced tab is hidden (#833).
    assert re.findall(r'href="([^"]+)"', versions[1]) == [
        url(v.value, timestamps, fillers, repeats)
        for v in TranscriptText if v is not TranscriptText.ENHANCED
    ]
    assert re.findall(r'href="([^"]+)"', options[1]) == [
        f"{base}?text=raw", url("raw", not timestamps, fillers, repeats),
        url("raw", timestamps, not fillers, repeats),
        url("raw", timestamps, fillers, not repeats),
    ]
    assert (">Show filler words</a>" if fillers else ">Remove filler words</a>") in options[1]
    assert (">Show repeated words</a>" if repeats else ">Remove repeated words</a>") in options[1]


@pytest.mark.parametrize("text,fillers,repeats,note", [
    ("um uh erm uhm we we go", True, True, "4 filler words and 1 repeated word"),
    ("hello", True, False, "no filler words"),
    ("um hello", True, False, "1 filler word"),
    ("hello", True, True, "no filler words and no repeated words"),
    ("we we go to to town", False, True, "2 repeated words"),
])
def test_read_cleanup_notes(
    client: TestClient, session_factory: sessionmaker[Session],
    text: str, fillers: bool, repeats: bool, note: str,
) -> None:
    with session_factory() as session:
        run_id = make_run(session, segments=[("S0", text, None)])
    response = client.get(f"/runs/{run_id}/transcript", params={
        "read": "1", "fillers": "drop" if fillers else "keep",
        "repeats": "drop" if repeats else "keep",
    })
    assert response.status_code == 200
    assert response.text.count(
        f'<p class="muted">Left out {note}. The saved transcript is unchanged.</p>'
    ) == 1


@pytest.mark.parametrize("empty", [True, False])
def test_read_cleanup_all_filtered_or_empty(
    client: TestClient, session_factory: sessionmaker[Session], empty: bool,
) -> None:
    with session_factory() as session:
        run_id = make_run(session, segments=[] if empty else [("S0", "um , !", None)])
    response = client.get(f"/runs/{run_id}/transcript?read=1&fillers=drop&repeats=drop")
    assert response.status_code == 200
    assert ("This run has no transcript lines." in response.text) is empty
    assert ("The filters left out every word. The saved transcript is unchanged."
            in response.text) is not empty
    assert "Left out " not in response.text
    assert response.context["all_filtered"] is not empty


@pytest.mark.parametrize("name", ["fillers", "repeats"])
def test_read_cleanup_error_precedence(
    client: TestClient, session_factory: sessionmaker[Session], name: str,
) -> None:
    with session_factory() as session:
        run_id = make_run(session)
    base = f"/runs/{run_id}/transcript"
    response = client.get(base, params={"read": "1", name: "bogus"})
    assert response.status_code == 422
    assert response.json()["detail"] == f"unknown {name} value 'bogus'; valid: keep, drop"
    assert client.get(f"/runs/{uuid.uuid4()}/transcript?read=1&{name}=bogus").status_code == 404
    redirect = client.get(f"{base}?{name}=bogus", follow_redirects=False)
    assert redirect.status_code == 302
    assert redirect.headers["location"].startswith("/media/")
    invalid_text = client.get(base, params={"read": "1", "text": "bogus", name: "bogus"})
    with pytest.raises(ValueError) as error:
        parse_transcript_text("bogus")
    assert invalid_text.status_code == 422
    assert invalid_text.json()["detail"] == str(error.value)
    both = client.get(f"{base}?read=1&fillers=bogus&repeats=bogus")
    assert both.status_code == 422
    assert both.json()["detail"] == "unknown fillers value 'bogus'; valid: keep, drop"


def test_read_cleanup_hostile_text(
    client: TestClient, session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as session:
        run_id = make_run(session, segments=[("S0", "um we we * # <b> & _", None)])
    response = client.get(f"/runs/{run_id}/transcript?read=1&fillers=drop&repeats=drop")
    assert response.status_code == 200
    assert "&lt;b&gt; &amp;" in response.text
    assert "<b>" not in response.text
    assert _read_paragraphs(response.text)[0]["runs"] == [
        {"marker": None, "text": "We * # <b> & _"},
    ]


def test_read_cleanup_preserves_storage(
    client: TestClient, session_factory: sessionmaker[Session],
) -> None:
    from voxint.db.models import SegmentReviewState

    with session_factory() as session:
        run_id = _read_cleanup_run(session)
        segment = session.scalars(select(TranscriptSegment).where(
            TranscriptSegment.pipeline_run_id == run_id,
        ).order_by(TranscriptSegment.segment_index)).first()
        assert segment is not None
        segment.enhanced_text = "um we we go we uh we stay"
        session.add(SegmentReviewState(
            transcript_segment_id=segment.id, pipeline_run_id=run_id,
            corrected_text="uh we we go we um we stay", corrected_at=datetime.now(UTC),
            verified_at=datetime.now(UTC),
        ))
        session.commit()

    def snapshot() -> tuple[list[tuple[object, ...]], list[tuple[object, ...]]]:
        with session_factory() as session:
            segments = session.scalars(select(TranscriptSegment).where(
                TranscriptSegment.pipeline_run_id == run_id,
            ).order_by(TranscriptSegment.segment_index)).all()
            reviews = session.scalars(select(SegmentReviewState).where(
                SegmentReviewState.pipeline_run_id == run_id,
            ).order_by(SegmentReviewState.transcript_segment_id)).all()
            return (
                [tuple(getattr(s, c.name) for c in TranscriptSegment.__table__.columns)
                 for s in segments],
                [tuple(getattr(r, c.name) for c in SegmentReviewState.__table__.columns)
                 for r in reviews],
            )
    before = snapshot()
    response = client.get(f"/runs/{run_id}/transcript?read=1&fillers=drop&repeats=drop")
    assert response.status_code == 200
    assert response.context["fillers_removed"] > 0
    assert response.context["repeats_removed"] > 0
    assert snapshot() == before


def test_export_md_route_bytes_and_media_type(
    client: TestClient, session_factory: sessionmaker[Session]
) -> None:
    # Pin both the deliberate turns default and the legacy blocks bytes.
    with session_factory() as session:
        run_id = make_run(
            session,
            labels=["S0", "S1"],
            segments=[("S0", "hello", None), ("S1", "bye", None)],
        )
        run = session.get(PipelineRun, run_id)
        assert run is not None
        title = friendly_media_label(None, run.media_item.source_path)
    ts0 = format_timespan(0.0, 8.0)
    ts1 = format_timespan(10.0, 18.0)
    expected = f"## S0\n\n> {ts0} hello\n\n## S1\n\n> {ts1} bye\n"
    resp = client.get(f"/review/{run_id}/export.md", params={"style": "blocks"})
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/markdown")
    assert resp.content == expected.encode()
    clean = client.get(
        f"/review/{run_id}/export.md", params={"style": "blocks", "timestamps": "false"},
    )
    assert clean.content == b"## S0\n\n> hello\n\n## S1\n\n> bye\n"
    for timestamps in (True, False):
        default = client.get(
            f"/review/{run_id}/export.md", params={"timestamps": str(timestamps).lower()},
        )
        assert default.status_code == 200
        assert default.headers["content-type"].startswith("text/markdown")
        a, b = ("[00:00:00] ", "[00:00:10] ") if timestamps else ("", "")
        assert default.content == f"# {title}\n\n{a}**S0:** hello\n\n{b}**S1:** bye\n".encode()


def test_list_runs_sidecar_title_wins_over_scraped(
    session_factory: sessionmaker[Session],
) -> None:
    """/runs display title precedence (issue #104): the frozen sidecar title
    beats the acquisition-metadata title; without one the scraped title holds."""
    from voxint.db.models import MediaSourceMetadata

    with session_factory() as session:
        media = MediaItem(source_path=f"incoming/{uuid.uuid4()}.wav")
        session.add(media)
        session.flush()
        session.add(
            MediaSourceMetadata(
                media_item_id=media.id,
                source_kind="ytdlp",
                title="Scraped title",
                raw={"id": "abc"},
                raw_schema_version=1,
                acquired_at=datetime(2026, 8, 1, 12, 0, tzinfo=UTC),
            )
        )
        with_sidecar = PipelineRun(
            media_item_id=media.id,
            status=RunStatus.COMPLETED.value,
            sidecar={"title": "Operator title"},
        )
        without_sidecar = PipelineRun(media_item_id=media.id, status=RunStatus.COMPLETED.value)
        session.add_all([with_sidecar, without_sidecar])
        session.commit()
        page = list_runs(
            session,
            status=None,
            review=None,
            cursor=None,
            page_size=10,
            gates=_GATES,
        )
        titles = {item.run_id: item.title for item in page.items}
        assert titles[with_sidecar.id] == "Operator title"
        assert titles[without_sidecar.id] == "Scraped title"


def test_runs_add_media_points_at_media_library(client: TestClient) -> None:
    """Media is added on /media (#646, #682): the Runs page's "+ Add media"
    action links there and it carries no upload or URL-fetch form of its own."""
    body = client.get("/runs").text
    assert '<a class="cb-btn cb-btn-primary" href="/media?add=upload">+ Add media</a>' in body
    assert 'id="add-media"' not in body
    assert 'action="/submit"' not in body
    assert 'action="/fetch"' not in body


def test_list_runs_explicit_ids(session_factory: sessionmaker[Session]) -> None:
    with session_factory() as session:
        first = make_run(session, status=RunStatus.RUNNING)
        second = make_run(session, status=RunStatus.COMPLETED)
        make_run(session, status=RunStatus.QUEUED)
        page = list_runs(
            session,
            run_ids=[first, second],
            status=None,
            review=None,
            cursor=None,
            page_size=10,
            gates=_GATES,
        )
        assert {item.run_id for item in page.items} == {first, second}
        assert not list_runs(
            session, run_ids=[], status=None, review=None, cursor=None, page_size=10, gates=_GATES
        ).items
        run = session.get(PipelineRun, second)
        assert run is not None
        run.archived_at = datetime.now(UTC)
        session.commit()
        page = list_runs(
            session,
            run_ids=[first, second],
            archived=True,
            status=None,
            review=None,
            cursor=None,
            page_size=10,
            gates=_GATES,
        )
        assert [item.run_id for item in page.items] == [second]


def _export_menu_html(body: str) -> str:
    menu = re.search(r'(<div class="export-menu".*?\n</div>)', body, re.S)
    assert menu is not None
    return menu[1]


@pytest.mark.parametrize("editor", [False, True])
def test_export_menu_unfiltered_unchanged(
    client: TestClient, session_factory: sessionmaker[Session], editor: bool,
) -> None:
    with session_factory() as session:
        run_id = _read_cleanup_run(session)
        run = session.get(PipelineRun, run_id)
        assert run is not None
        media_id = run.media_item_id
    response = client.get(
        f"/media/{media_id}/editor" if editor else
        f"/runs/{run_id}/transcript?read=1&text=corrected&timestamps=false"
    )
    assert response.status_code == 200
    menu = _export_menu_html(response.text).replace(str(run_id), "RUN_ID")
    menu = menu.replace(run_id.hex[:8], "RUN_STEM").replace(str(media_id), "MEDIA_ID")
    fixture = "export_menu_editor.html" if editor else "export_menu_read.html"
    expected = (Path(__file__).parent / "fixtures" / fixture).read_text()
    assert menu == expected
    assert "Reading copies leave out" not in menu


@pytest.mark.parametrize("variant", ["raw", "enhanced"])
def test_raw_reading_view_does_not_promise_matching_downloads(
    client: TestClient, session_factory: sessionmaker[Session], variant: str,
) -> None:
    """#880 delta D1: the raw and enhanced pages filter their own text, but
    their downloads keep every word, so the menu must not say the reading
    copies leave out the same words as this page."""
    with session_factory() as session:
        run_id = _read_cleanup_run(session)
        session.commit()
    response = client.get(
        f"/runs/{run_id}/transcript?read=1&text={variant}&timestamps=false&repeats=drop"
    )
    assert response.status_code == 200
    menu = _export_menu_html(response.text)
    assert "Reading copies leave out the same words as this page." not in menu


@pytest.mark.parametrize("fillers,repeats", [(True, False), (False, True), (True, True)])
def test_export_menu_filtered_links_and_downloads(
    client: TestClient, session_factory: sessionmaker[Session], fillers: bool, repeats: bool,
) -> None:
    from tests.integration.test_translation_jobs import record_spanish

    with session_factory() as session:
        run_id = _read_cleanup_run(session)
        record_spanish(session, run_id)
        session.commit()
    suffix = ("&amp;fillers=drop" if fillers else "") + (
        "&amp;repeats=drop" if repeats else ""
    )
    response = client.get(
        f"/runs/{run_id}/transcript?read=1&text=corrected&timestamps=false"
        + html.unescape(suffix)
    )
    assert response.status_code == 200
    menu = _export_menu_html(response.text)
    base = f"/review/{run_id}/export"
    links = re.findall(r'href="([^"]+)"', menu)
    # The seed's voices are unnamed, so the note links to the editor (#833);
    # the download links follow it.
    assert links[0].startswith("/media/") and links[0].endswith(f"/editor?run={run_id}")
    # #880: the menu mirrors the page's one filler toggle, linking to the same flip.
    flipped = ("" if fillers else "&amp;fillers=drop") + ("&amp;repeats=drop" if repeats else "")
    assert links[1] == (
        f"/runs/{run_id}/transcript?text=corrected&amp;read=1&amp;timestamps=false{flipped}"
    )
    links = links[2:]
    marks = "&amp;marks=apply"
    # The fixture run has no enhanced text, so the enhanced links are hidden (#833).
    # Every reviewed download applies the Omit marks, as the page does (#880).
    assert links == [
        f"/runs/{run_id}/transcript?read=1&amp;timestamps=false&amp;text=corrected{suffix}",
        f"{base}.txt?text=corrected&amp;style=reading{suffix}{marks}",
        f"{base}.txt?text=corrected&amp;style=clock{marks}",
        f"{base}.md?text=corrected&amp;timestamps=false{suffix}{marks}",
        f"{base}.md?text=corrected{suffix}{marks}",
        f"{base}.srt?text=corrected{marks}",
        f"{base}.vtt?text=corrected{marks}",
        f"{base}.json?text=corrected{marks}",
        f"{base}.rttm",
        f"{base}.txt?lang=es&amp;style=reading",
        f"{base}.md?lang=es&amp;timestamps=false",
        f"{base}.srt?lang=es",
        f"{base}.vtt?lang=es",
        f"{base}.json?lang=es",
        # Raw is the words as transcribed: no filters (#880).
        f"{base}.txt?text=raw&amp;style=reading",
        f"{base}.txt?text=raw&amp;style=clock",
        f"{base}.md?text=raw&amp;timestamps=false",
        f"{base}.md?text=raw",
        f"{base}.srt?text=raw",
        f"{base}.vtt?text=raw",
        f"{base}.json?text=raw",
    ]
    # The filler state line speaks for fillers; this line stays for repeats.
    assert menu.count(
        '<p class="muted text-sm">Reading copies leave out the same words as this page.</p>'
    ) == (1 if repeats else 0)
    state = "leave out filler words" if fillers else "Filler words stay on this page"
    assert state in menu
    markdown = client.get(html.unescape(links[3]))
    plain = client.get(html.unescape(links[1]))
    assert markdown.status_code == plain.status_code == 200
    rows = _read_paragraphs(response.text)
    assert _markdown_paragraphs(markdown.text) == rows
    expected_lines = [
        (f"{row['speaker']}: " if row["speaker"] is not None else "")
        + " ".join(run["text"] for run in row["runs"])
        for row in rows
    ]
    # The reading profile (#833) titles the copy with the reading view's name.
    from voxint.export.service import recording_name

    with session_factory() as session:
        run = session.get(PipelineRun, run_id)
        assert run is not None
        title = recording_name(run)
    assert f"<h1>{title}</h1>" in response.text
    assert plain.text == f"{title}\n\n" + "\n\n".join(expected_lines) + "\n"


@pytest.mark.parametrize("fillers,repeats", [(False, False), (True, False),
                                           (False, True), (True, True)])
def test_cleanup_browser_fixture_read_output(
    client: TestClient, session_factory: sessionmaker[Session], tmp_path: Path,
    fillers: bool, repeats: bool,
) -> None:
    from tools.e2e_browser_lifecycle import seed_browser_run

    with session_factory() as session:
        run_id, _ = seed_browser_run(session, tmp_path, fixture="cleanup")
        segments = session.scalars(select(TranscriptSegment).where(
            TranscriptSegment.pipeline_run_id == run_id,
        ).order_by(TranscriptSegment.segment_index)).all()
        assert len(segments) == 4
        assert segments[0].enhanced_text == "Hello everybody, um we we go we"
        assert segments[0].correction_trace["entries"]
        for segment in segments:
            assert "".join(word["word"] for word in segment.words) == segment.raw_text
            assert all(segment.start_seconds <= word["start"] < word["end"]
                       <= segment.end_seconds for word in segment.words)
    response = client.get(f"/runs/{run_id}/transcript", params={
        "read": "1", "text": "corrected", "timestamps": "false",
        "fillers": "drop" if fillers else "keep",
        "repeats": "drop" if repeats else "keep",
    })
    assert response.status_code == 200
    initial = "Hello everybody, " + ("" if fillers else "um ")
    initial += "we go we" if repeats else "we we go we"
    expected = [("S0", initial)]
    if not fillers:
        expected.append(("S1", "uh"))
    expected.append((None if fillers else "S0", "we stay."))
    expected.append(("S1", ("You" if repeats else "You you") + " know." if fillers
                     else ("erm you know." if repeats else "erm you you know.")))
    assert [(row["speaker"], " ".join(run["text"] for run in row["runs"]))
            for row in _read_paragraphs(response.text)] == expected
    assert response.context["fillers_removed"] == (3 if fillers else 0)
    assert response.context["repeats_removed"] == (2 if repeats else 0)
    assert response.context["all_filtered"] is False
