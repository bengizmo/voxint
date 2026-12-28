"""Explore concordance search (issue #880 items 2 and 11).

Word search runs Postgres full-text search with the ``english`` dictionary,
which ignores very common words ("the", "I", "had") and stems the rest. These
tests pin both halves of the contract:

- ordinary queries keep their full-text semantics (stemming, AND across
  unquoted words, relevance order);
- a query that word search reduces to nothing, a quoted phrase with a word it
  ignores, or a query word search misses entirely, falls back to an exact
  phrase match over the line's text, bounded by a row cap;
- the hit is the whole phrase, with the words before it as left context;
- the source names the recording by its display name.
"""

from __future__ import annotations

import csv
import html
import io
import json
import re
import uuid
from datetime import UTC, datetime
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session, sessionmaker

from tests.integration.conftest import seed_onboarded
from voxint.api import explore_query
from voxint.api.app import create_app
from voxint.api.explore_query import KWICFilters, KWICResult, kwic_search
from voxint.config import Settings
from voxint.db.models import (
    MediaItem,
    PipelineRun,
    RunStatus,
    SegmentReviewState,
    TranscriptSegment,
)

CREDS = ("reviewer", "s3cret")


def _seed(
    session: Session,
    lines: list[str],
    *,
    source_path: str = "e2e/interview.wav",
    sidecar: dict[str, object] | None = None,
    status: RunStatus = RunStatus.COMPLETED,
    start_step: float = 5.0,
) -> tuple[uuid.UUID, list[uuid.UUID]]:
    media = MediaItem(source_path=source_path)
    session.add(media)
    session.flush()
    run = PipelineRun(media_item_id=media.id, status=status.value)
    if sidecar is not None:
        run.sidecar = sidecar
    session.add(run)
    session.flush()
    ids: list[uuid.UUID] = []
    for index, text in enumerate(lines):
        seg = TranscriptSegment(
            pipeline_run_id=run.id,
            segment_index=index,
            start_seconds=index * start_step,
            end_seconds=index * start_step + 4.0,
            raw_text=text,
            diarization_label="S0",
        )
        session.add(seg)
        session.flush()
        ids.append(seg.id)
    return run.id, ids


def _search(sf: sessionmaker[Session], query: str, **kwargs: object) -> KWICResult:
    with sf() as session:
        return kwic_search(session, KWICFilters(query=query), **kwargs)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Ordinary word search keeps its semantics
# ---------------------------------------------------------------------------


def test_word_search_stems_and_ands_unquoted_words(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as session:
        _, ids = _seed(
            session,
            [
                "The budget questions came up twice.",
                "We cut the budget last spring.",
                "Questions about the schedule.",
            ],
        )
        session.commit()

    stemmed = _search(session_factory, "question")
    assert stemmed.match_mode == "words"
    assert {r.segment_id for r in stemmed.rows} == {ids[0], ids[2]}

    both = _search(session_factory, "budget question")
    assert both.match_mode == "words"
    assert [r.segment_id for r in both.rows] == [ids[0]]
    assert both.rows[0].hit == "budget questions"


def test_word_search_orders_by_relevance(session_factory: sessionmaker[Session]) -> None:
    with session_factory() as session:
        _, ids = _seed(
            session,
            [
                "Budget.",
                "Budget, budget, budget: the budget again.",
            ],
        )
        session.commit()
    result = _search(session_factory, "budget")
    assert [r.segment_id for r in result.rows] == [ids[1], ids[0]]
    assert result.total == 2


def test_corrected_text_wins_over_raw(session_factory: sessionmaker[Session]) -> None:
    with session_factory() as session:
        run_id, ids = _seed(session, ["the council voted no"])
        session.add(
            SegmentReviewState(
                transcript_segment_id=ids[0],
                pipeline_run_id=run_id,
                corrected_text="the counsel voted no",
                corrected_at=datetime.now(UTC),
            )
        )
        session.commit()
    # The phrase fallback reads the corrected text too, so a miss on word
    # search never resurfaces the raw rendering.
    assert _search(session_factory, "council").rows == []
    assert [r.segment_id for r in _search(session_factory, "counsel").rows] == [ids[0]]


# ---------------------------------------------------------------------------
# Common-word queries fall back to an exact phrase match
# ---------------------------------------------------------------------------


def test_common_word_only_query_matches_the_word(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as session:
        _, ids = _seed(
            session,
            [
                "The numbers are in.",
                "Over there, by the door.",
                "Nothing here at all.",
                "There it is.",
            ],
        )
        session.commit()
    result = _search(session_factory, "the")
    assert result.match_mode == "phrase"
    assert result.total == 2
    assert {r.segment_id for r in result.rows} == {ids[0], ids[1]}
    by_id = {r.segment_id: r for r in result.rows}
    assert by_id[ids[0]].hit == "The"
    assert by_id[ids[0]].left_context == ""
    assert by_id[ids[0]].right_context == "numbers are in."
    # The first whole-word "the", never the "the" inside "there".
    assert by_id[ids[1]].left_context == "Over there, by"
    assert by_id[ids[1]].hit == "the"
    assert by_id[ids[1]].right_context == "door."


def test_two_common_words_match_as_a_phrase(session_factory: sessionmaker[Session]) -> None:
    with session_factory() as session:
        _, ids = _seed(
            session,
            [
                "I had one question about the numbers.",
                "Had I known, I would have asked.",
            ],
        )
        session.commit()
    result = _search(session_factory, "I had")
    assert result.match_mode == "phrase"
    assert [r.segment_id for r in result.rows] == [ids[0]]
    row = result.rows[0]
    assert (row.left_context, row.hit, row.right_context) == (
        "",
        "I had",
        "one question about the numbers.",
    )


def test_phrase_highlight_spans_whole_phrase_with_left_context(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as session:
        _seed(session, ["Well, I had one question about the numbers."])
        session.commit()
    result = _search(session_factory, "had one question")
    assert result.match_mode == "words"
    row = result.rows[0]
    assert row.left_context == "Well, I"
    assert row.hit == "had one question"
    assert row.right_context == "about the numbers."


def test_quoted_phrase_with_common_word_matches_only_the_phrase(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as session:
        _, ids = _seed(
            session,
            [
                "I had one question about it.",
                "One question had come up earlier.",
            ],
        )
        session.commit()
    result = _search(session_factory, '"had one question"')
    assert result.match_mode == "phrase"
    assert [r.segment_id for r in result.rows] == [ids[0]]
    assert result.rows[0].hit == "had one question"


def test_word_search_miss_falls_back_to_phrase(
    session_factory: sessionmaker[Session],
) -> None:
    """Full-text search reads ``e-mail`` as one hyphenated lexeme the
    transcript's "e mail" never produces; the phrase fallback finds it."""
    with session_factory() as session:
        _, ids = _seed(session, ["Send me an e mail tomorrow.", "Nothing to see."])
        session.commit()
    result = _search(session_factory, "e-mail")
    assert result.match_mode == "phrase"
    assert [r.segment_id for r in result.rows] == [ids[0]]
    assert result.rows[0].hit == "e mail"


def test_left_context_keeps_the_nearest_words(session_factory: sessionmaker[Session]) -> None:
    words = " ".join(f"w{i}" for i in range(20))
    with session_factory() as session:
        _seed(session, [f"{words} budget and the rest of it"])
        session.commit()
    row = _search(session_factory, "budget").rows[0]
    assert row.hit == "budget"
    assert row.left_context.startswith("…")
    assert row.left_context.endswith("w18 w19")
    assert row.right_context == "and the rest of it"


def test_phrase_fallback_is_bounded(
    session_factory: sessionmaker[Session], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(explore_query, "PHRASE_SCAN_CAP", 3)
    with session_factory() as session:
        _seed(session, [f"the line {i}" for i in range(5)])
        session.commit()
    result = _search(session_factory, "the")
    assert result.match_mode == "phrase"
    assert result.total == 3
    assert result.total_capped is True
    assert len(result.rows) == 3


def test_phrase_fallback_respects_scope(session_factory: sessionmaker[Session]) -> None:
    with session_factory() as session:
        _seed(session, ["the running line"], status=RunStatus.RUNNING)
        _, ids = _seed(session, ["the finished line"], source_path="e2e/b.wav")
        session.commit()
    result = _search(session_factory, "the")
    assert [r.segment_id for r in result.rows] == [ids[0]]
    assert result.total_capped is False


def test_punctuation_only_query_matches_nothing(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as session:
        _seed(session, ["the line"])
        session.commit()
    result = _search(session_factory, "?!")
    assert result.total == 0
    assert result.rows == []


# ---------------------------------------------------------------------------
# Source names the recording (item 11)
# ---------------------------------------------------------------------------


def test_source_is_the_recordings_display_name(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as session:
        _seed(session, ["budget talk"], source_path="e2e/sub/council-7.wav")
        _seed(
            session,
            ["budget again"],
            source_path="e2e/sub/raw.wav",
            sidecar={"title": "Council meeting"},
        )
        session.commit()
    titles = {r.media_title for r in _search(session_factory, "budget").rows}
    assert titles == {"council-7.wav", "Council meeting"}


def _client(
    sf: sessionmaker[Session], tmp_path: Path, *, projects: bool = False
) -> TestClient:
    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        voxint_user=CREDS[0],
        voxint_password=CREDS[1],
        media_root=tmp_path,
        console_projects_enabled=projects,
    )
    client = TestClient(create_app(settings=settings, session_factory=sf))
    client.auth = CREDS
    seed_onboarded(sf)
    return client


def test_explore_page_explains_phrase_mode_and_shows_clock(
    session_factory: sessionmaker[Session], tmp_path: Path
) -> None:
    client = _client(session_factory, tmp_path)
    with session_factory() as session:
        _seed(session, ["filler", "filler", "filler", "Over there, by the door."],
              source_path="e2e/sub/hallway.wav")
        session.commit()
    body = client.get("/explore", params={"q": "the"}).text
    assert "1 match for" in body
    assert "exact words" in body
    assert "hallway.wav · 0:15" in body
    assert "e2e/sub/hallway.wav" not in body
    assert "15.0s" not in body

    plain = client.get("/explore", params={"q": "door"}).text
    assert "exact words" not in plain


def test_search_syntax_keeps_word_search_without_fallback(
    session_factory: sessionmaker[Session],
) -> None:
    """An exclusion or ``or`` query means what the full-text operators say; a
    miss is never retried as a literal phrase of its words."""
    with session_factory() as session:
        _, ids = _seed(session, ["budget and council", "budget alone", "budget minus council"])
        session.commit()
    excluded = _search(session_factory, "budget -council")
    assert excluded.match_mode == "words"
    assert [r.segment_id for r in excluded.rows] == [ids[1]]
    assert _search(session_factory, "alone -budget").total == 0
    either = _search(session_factory, "alone or minus")
    assert either.match_mode == "words"
    assert {r.segment_id for r in either.rows} == {ids[1], ids[2]}


def test_phrase_mode_honours_the_project_filter(
    session_factory: sessionmaker[Session],
) -> None:
    from voxint.db.models import MediaFolder, Project

    with session_factory() as session:
        project = Project(name="Kept")
        session.add(project)
        session.flush()
        folder = MediaFolder(path="kept", project_id=project.id)
        session.add(folder)
        session.flush()
        _seed(session, ["the outside line"], source_path="e2e/out.wav")
        _, ids = _seed(session, ["the inside line"], source_path="kept/in.wav")
        session.execute(
            MediaItem.__table__.update()
            .where(MediaItem.source_path == "kept/in.wav")
            .values(media_folder_id=folder.id)
        )
        session.commit()
        project_id = project.id
    with session_factory() as session:
        result = kwic_search(session, KWICFilters(query="the", project_id=project_id))
    assert result.match_mode == "phrase"
    assert [r.segment_id for r in result.rows] == [ids[0]]


def test_explore_page_says_when_the_phrase_scan_stopped(
    session_factory: sessionmaker[Session], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(explore_query, "PHRASE_SCAN_CAP", 2)
    client = _client(session_factory, tmp_path)
    with session_factory() as session:
        _seed(session, ["the a", "the b", "the c"])
        session.commit()
    body = client.get("/explore", params={"q": "the"}).text
    assert "2 or more matches for" in body
    assert "Showing the first" in body


def test_quoted_phrase_keeps_or_as_a_word(session_factory: sessionmaker[Session]) -> None:
    with session_factory() as session:
        _, ids = _seed(session, ["To be, or not to be.", "To be is enough."])
        session.commit()
    result = _search(session_factory, '"to be or not to be"')
    assert result.match_mode == "phrase"
    assert [r.segment_id for r in result.rows] == [ids[0]]
    assert result.rows[0].hit == "To be, or not to be"


def test_single_word_miss_is_not_retried_as_a_phrase(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as session:
        _seed(session, ["budget talk"])
        session.commit()
    result = _search(session_factory, "budgett")
    assert result.match_mode == "words"
    assert result.total == 0


# ---------------------------------------------------------------------------
# Saving a hit to a quote board (#893)
# ---------------------------------------------------------------------------


def _in_project(session: Session, source_path: str, *, archived: bool = False) -> None:
    from voxint.db.models import MediaFolder, Project

    project = Project(
        name=f"Project {uuid.uuid4()}", archived_at=datetime.now(UTC) if archived else None
    )
    session.add(project)
    session.flush()
    folder = MediaFolder(path=f"folder-{uuid.uuid4()}", project_id=project.id)
    session.add(folder)
    session.flush()
    session.execute(
        MediaItem.__table__.update()
        .where(MediaItem.source_path == source_path)
        .values(media_folder_id=folder.id)
    )


def _explore_props(client: TestClient, query: str) -> dict[str, object]:
    body = client.get("/explore", params={"q": query}).text
    match = re.search(r"data-island=\"explore\" data-props='([^']+)'", body)
    assert match
    return json.loads(html.unescape(match.group(1)))  # type: ignore[no-any-return]


def _savable(props: dict[str, object]) -> dict[str, bool]:
    rows = props["rows"]
    assert isinstance(rows, list)
    return {row["media_title"]: row["can_save_quote"] for row in rows}


@pytest.mark.parametrize("projects", [False, True])
def test_explore_offers_saving_only_where_a_quote_board_exists(
    session_factory: sessionmaker[Session], tmp_path: Path, projects: bool
) -> None:
    """With projects off (the default install) no hit offers saving and no save
    token is sent, even for a recording in a project; with them on, only the
    hits from a project's recording do."""
    client = _client(session_factory, tmp_path, projects=projects)
    with session_factory() as session:
        _seed(session, ["budget inside"], source_path="e2e/inside.wav")
        _seed(session, ["budget outside"], source_path="e2e/outside.wav")
        _in_project(session, "e2e/inside.wav")
        session.commit()
    props = _explore_props(client, "budget")
    if projects:
        assert _savable(props) == {"inside.wav": True, "outside.wav": False}
        assert isinstance(props["csrfQuoteSave"], str) and props["csrfQuoteSave"]
    else:
        assert _savable(props) == {"inside.wav": False, "outside.wav": False}
        assert props["csrfQuoteSave"] is None


def test_explore_offers_no_save_for_an_archived_projects_recording(
    session_factory: sessionmaker[Session], tmp_path: Path
) -> None:
    """save_quote refuses an archived project's recording, so Explore offers
    no save there either: both read saved_quotes.savable_runs (#893)."""
    client = _client(session_factory, tmp_path, projects=True)
    with session_factory() as session:
        _seed(session, ["budget archived"], source_path="e2e/archived.wav")
        _in_project(session, "e2e/archived.wav", archived=True)
        session.commit()
    props = _explore_props(client, "budget")
    assert _savable(props) == {"archived.wav": False}
    assert props["csrfQuoteSave"] is None


def test_the_token_explore_sends_saves_a_savable_hit(
    session_factory: sessionmaker[Session], tmp_path: Path
) -> None:
    """End to end: the island posts the row's fields with the page's token."""
    client = _client(session_factory, tmp_path, projects=True)
    with session_factory() as session:
        # Words before the hit: the island posts left_context, and the form
        # requires it.
        _seed(session, ["the budget inside"], source_path="e2e/inside.wav")
        _in_project(session, "e2e/inside.wav")
        session.commit()
    props = _explore_props(client, "budget")
    rows = props["rows"]
    assert isinstance(rows, list)
    (row,) = rows
    assert row["can_save_quote"] is True
    form = {
        key: row[key]
        for key in (
            "segment_id", "run_id", "left_context", "hit", "right_context",
            "media_title", "start_seconds",
        )
    }
    response = client.post(
        "/quotes",
        data={**form, "search_query": "budget", "csrf_token": props["csrfQuoteSave"]},
    )
    assert response.status_code == 201, response.text


def test_explore_csv_neutralizes_a_tab_or_carriage_return_leader(
    session_factory: sessionmaker[Session], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A cell starting with a tab or a CR can run as a formula (#893 review L4).

    Stored titles, names and line text are trimmed, so the row is handed to
    the CSV writer directly to reach every text column."""
    from voxint.api.routers import explore as explore_router

    row = explore_query.KWICRow(
        left_context="\tleft", hit="\rhit", right_context="\tright",
        speaker_name="\rname", speaker_id=None, run_id=uuid.uuid4(),
        media_title="\ttitle", segment_id=uuid.uuid4(), start_seconds=1.0,
        confidence=None, suspect=False, speaker_list_name="\rlisted",
    )
    monkeypatch.setattr(
        explore_router, "kwic_search", lambda *a, **k: KWICResult(rows=[row], total=1)
    )
    client = _client(session_factory, tmp_path)
    (written,) = csv.DictReader(
        io.StringIO(client.get("/explore/csv", params={"q": "x"}).text, newline="")
    )
    for column, value in {
        "left_context": "\tleft", "hit": "\rhit", "right_context": "\tright",
        "speaker_name": "\rname", "media_title": "\ttitle", "speaker_list_name": "\rlisted",
    }.items():
        assert written[column] == "'" + value, column


def test_explore_sends_no_save_token_when_no_hit_is_in_a_project(
    session_factory: sessionmaker[Session], tmp_path: Path
) -> None:
    client = _client(session_factory, tmp_path, projects=True)
    with session_factory() as session:
        _seed(session, ["budget outside"], source_path="e2e/outside.wav")
        session.commit()
    props = _explore_props(client, "budget")
    assert _savable(props) == {"outside.wav": False}
    assert props["csrfQuoteSave"] is None


# ---------------------------------------------------------------------------
# The Explore CSV (#893)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("query", "filename"),
    [
        ("the budget", "voxint-explore-the-budget.csv"),
        ('"Café" -noise / 2025', "voxint-explore-cafe-noise-2025.csv"),
        ("", "voxint-explore.csv"),
        ("会议", "voxint-explore.csv"),
        ("a" * 80, f"voxint-explore-{'a' * 60}.csv"),
    ],
)
def test_explore_csv_is_named_after_the_search(
    session_factory: sessionmaker[Session], tmp_path: Path, query: str, filename: str
) -> None:
    client = _client(session_factory, tmp_path)
    response = client.get("/explore/csv", params={"q": query})
    assert response.status_code == 200
    assert response.headers["content-disposition"] == f'attachment; filename="{filename}"'


def test_explore_csv_keeps_its_columns_and_writes_suspect_as_true_or_false(
    session_factory: sessionmaker[Session], tmp_path: Path
) -> None:
    client = _client(session_factory, tmp_path)
    with session_factory() as session:
        _, ids = _seed(session, ["budget clear", "budget unsure"])
        session.execute(
            TranscriptSegment.__table__.update()
            .where(TranscriptSegment.id == ids[1])
            .values(suspect=True)
        )
        session.commit()
    reader = csv.DictReader(io.StringIO(client.get("/explore/csv", params={"q": "budget"}).text))
    assert reader.fieldnames == [
        "left_context", "hit", "right_context", "speaker_name", "run_id",
        "media_title", "start_seconds", "confidence", "suspect", "speaker_list_name",
    ]
    assert {row["right_context"]: row["suspect"] for row in reader} == {
        "clear": "false",
        "unsure": "true",
    }
