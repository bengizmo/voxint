"""Split-run review counts are read only for the runs a page can show (#935).

A run with an active cut has its review count decided in Python
(:func:`~voxint.adjudication.resolver.split_run_review_counts`). The library,
Runs and Home's finished-runs feed must resolve only the split runs their
filters and page can reach, in one batch, and show exactly what they showed
when every split run in the database was resolved one by one.

The characterization tables below were recorded from the unscoped code
before the change; each page reads ``name:count`` in order. The
``split_divergent`` runs read 0 only when decided in Python (the SQL mirror
says 1), so a run the scope missed would change them.
"""

import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from sqlalchemy import event
from sqlalchemy.orm import Session, sessionmaker

from tests.integration.test_too_little_speech_counts import _give, _segment, _split_line
from tests.integration.test_undo_review_counts import (
    GATES,
    SPACE,
    Scenario,
    _decide,
    _run,
    _speaker,
)
from voxint.adjudication.splits import record_split
from voxint.api.home_query import _run_rows, recent_activity
from voxint.api.media_query import MediaCursor, media_library, media_library_count
from voxint.api.runs_query import (
    Cursor,
    LifecycleView,
    ReviewFilter,
    SearchFilters,
    list_runs,
)
from voxint.db.models import (
    Decision,
    MatchCandidate,
    MediaItem,
    PipelineRun,
    RunStatus,
    TranscriptSegment,
)

BASE = datetime(2026, 6, 1, tzinfo=UTC)


@dataclass(frozen=True)
class Spec:
    name: str
    # split_open / split_half: a split line whose piece keeps the short voice
    # open; split_closed: every piece given away; plain_open / plain_closed:
    # no cut, decided by the SQL mirror. split_divergent: an S1 line whose
    # words all lie in S0's turn, cut in two. Each piece goes to S0 (#935),
    # so S1 follows no line and needs no review; the SQL mirror, which
    # credits a piece to its line's label, would say it does. Only a run
    # decided in Python reads 0 here.
    kind: str
    trashed: bool = False
    archived: bool = False
    # A newer failed run: the completed one stays the recording's current run.
    newer_failed: bool = False


LIBRARY = [
    Spec("alpha-split", "split_open"),
    # Newest first, juliet opens page 2 of the "split" search, and each opens
    # a page of the one-a-page reviewed views, just past a cursor.
    Spec("india-split", "split_divergent"),
    Spec("bravo-split", "split_closed"),
    Spec("charlie-plain", "plain_open"),
    Spec("delta-split", "split_half", newer_failed=True),
    Spec("juliet-split", "split_divergent"),
    Spec("echo-plain", "plain_closed"),
    Spec("foxtrot-split", "split_open", trashed=True),
    Spec("golf-split", "split_open", archived=True),
    Spec("hotel-split", "split_open"),
]


def _short_voice(session: Session, reason: str) -> Scenario:
    """S0 named and shown on a line; S1 unresolved, matched with ``reason``
    (``_short_voice`` of test_too_little_speech_counts, one speaker each)."""
    scenario = _run(session)
    named = _speaker(session, f"Named {uuid.uuid4()}")
    _decide(session, scenario.run_id, "S0", Decision.ASSIGN, f"s0-{uuid.uuid4()}", named)
    _segment(session, scenario.run_id, 0, "S0")
    session.add(
        MatchCandidate(
            pipeline_run_id=scenario.run_id,
            diarization_label="S1",
            decision="ineligible",
            reason=reason,
            embedding_space=SPACE,
            eligible_turns=0,
            eligible_seconds=0.0,
            roster_size=2,
        )
    )
    session.flush()
    scenario.speaker_id = named
    return scenario


def _divergent_line(session: Session, scenario: Scenario) -> None:
    """An S1 line inside S0's first turn (0 to 8 s), cut after two words."""
    words = [
        {"word": " Hey,", "start": 1.0, "end": 1.4},
        {"word": " Pearl", "start": 1.5, "end": 1.9},
        {"word": " saw", "start": 2.0, "end": 2.3},
        {"word": " it.", "start": 2.4, "end": 2.8},
    ]
    segment = TranscriptSegment(
        pipeline_run_id=scenario.run_id, segment_index=1, start_seconds=1.0,
        end_seconds=2.8, raw_text="".join(w["word"] for w in words),
        diarization_label="S1", words=words,
    )
    session.add(segment)
    session.flush()
    assert record_split(session, parent=segment, word_index=2, operator="ben")
    session.flush()


def _recording(session: Session, spec: Spec, at: datetime) -> uuid.UUID:
    """One recording of ``spec``'s kind, added, run and finished at ``at``."""
    reason = "below_threshold" if spec.kind == "plain_open" else "too_little_speech"
    scenario = _short_voice(session, reason)
    if spec.kind == "split_divergent":
        _divergent_line(session, scenario)
    elif spec.kind.startswith("split"):
        segment = _split_line(session, scenario)
        if spec.kind == "split_closed":
            _give(session, scenario, segment, 0, 2)
            _give(session, scenario, segment, 2, 4)
        elif spec.kind == "split_half":
            _give(session, scenario, segment, 0, 2)
    media = session.get(MediaItem, scenario.media_id)
    run = session.get(PipelineRun, scenario.run_id)
    assert media is not None and run is not None
    media.source_path = f"incoming/{spec.name}.wav"
    media.created_at = at
    run.created_at = run.updated_at = at
    if spec.trashed:
        media.trashed_at = at
    if spec.archived:
        run.archived_at = at
    if spec.newer_failed:
        later = at + timedelta(seconds=30)
        session.add(
            PipelineRun(
                media_item_id=media.id,
                status=RunStatus.FAILED.value,
                created_at=later,
                updated_at=later,
            )
        )
    session.flush()
    return scenario.media_id


def _seed(sf: sessionmaker[Session], specs: list[Spec], start: int = 0) -> dict[uuid.UUID, str]:
    """Seed ``specs`` one minute apart; media ids and run ids to names."""
    names: dict[uuid.UUID, str] = {}
    with sf() as session:
        for i, spec in enumerate(specs, start=start):
            media_id = _recording(session, spec, BASE + timedelta(minutes=i))
            names[media_id] = spec.name
            for run in session.query(PipelineRun).filter_by(media_item_id=media_id):
                names[run.id] = spec.name
        session.commit()
    return names


def _media_pages(
    session: Session, names: dict[uuid.UUID, str], limit: int, **kwargs: Any
) -> str:
    """Every page of a library view, walked by cursor."""
    pages: list[str] = []
    cursor: MediaCursor | None = None
    total = None
    while True:
        page = media_library(session, limit=limit, gates=GATES, cursor=cursor, **kwargs)
        total = page.total_count
        pages.append(" ".join(f"{names[row.id]}:{row.unresolved_count}" for row in page.items))
        if page.next_cursor is None:
            break
        cursor = MediaCursor.decode(page.next_cursor.encode())
    count = media_library_count(session, gates=GATES, **kwargs)
    return f"total={total} count={count} | " + " | ".join(pages)


def _run_pages(
    session: Session, names: dict[uuid.UUID, str], page_size: int, **kwargs: Any
) -> str:
    pages: list[str] = []
    cursor: Cursor | None = None
    while True:
        page = list_runs(
            session, cursor=cursor, page_size=page_size, gates=GATES,
            **{"status": None, "review": None, **kwargs},
        )
        pages.append(
            " ".join(f"{names[item.run_id]}:{item.unresolved_count}" for item in page.items)
        )
        if page.next_cursor is None:
            break
        cursor = page.next_cursor
    return " | ".join(pages)


def _home(session: Session, names: dict[uuid.UUID, str], limit: int) -> str:
    """Home's finished-runs feed (the family ``recent_activity`` merges)."""
    items = _run_rows(session, limit=limit, terminal=True, gates=GATES)
    return " ".join(f"{item.kind}:{names[item.run_id]}:{item.unresolved_count}" for item in items)


MEDIA_VIEWS: dict[str, tuple[int, dict[str, Any]]] = {
    "all-by-2": (2, {}),
    "all-by-100": (100, {}),
    "by-name-3": (3, {"sort": "name"}),
    "needs-review-by-1": (1, {"status": "needs_review"}),
    "needs-review-by-100": (100, {"status": "needs_review"}),
    "reviewed-by-2": (2, {"status": "reviewed"}),
    "reviewed-by-1": (1, {"status": "reviewed"}),
    "failed": (100, {"status": "failed"}),
    "search-split-by-2": (2, {"search": "split"}),
    "search-split-needs-review": (100, {"search": "split", "status": "needs_review"}),
    "search-plain-reviewed": (100, {"search": "plain", "status": "reviewed"}),
    "trashed": (100, {"trashed": True}),
    "trashed-needs-review": (100, {"trashed": True, "status": "needs_review"}),
    "archived": (100, {"archived": True}),
    "archived-needs-review": (100, {"archived": True, "status": "needs_review"}),
}

MEDIA_EXPECTED: dict[str, str] = {
    "all-by-2": (
        "total=9 count=9 | "
        "hotel-split:1 golf-split:0 | "
        "echo-plain:0 juliet-split:0 | "
        "delta-split:1 charlie-plain:1 | "
        "bravo-split:0 india-split:0 | "
        "alpha-split:1"
    ),
    "all-by-100": (
        "total=9 count=9 | "
        "hotel-split:1 golf-split:0 echo-plain:0 juliet-split:0 delta-split:1 "
        "charlie-plain:1 bravo-split:0 india-split:0 alpha-split:1"
    ),
    "by-name-3": (
        "total=9 count=9 | "
        "alpha-split:1 bravo-split:0 charlie-plain:1 | "
        "delta-split:1 echo-plain:0 golf-split:0 | "
        "hotel-split:1 india-split:0 juliet-split:0"
    ),
    "needs-review-by-1": (
        "total=4 count=4 | "
        "hotel-split:1 | "
        "delta-split:1 | "
        "charlie-plain:1 | "
        "alpha-split:1"
    ),
    "needs-review-by-100": (
        "total=4 count=4 | "
        "hotel-split:1 delta-split:1 charlie-plain:1 alpha-split:1"
    ),
    "reviewed-by-2": (
        "total=4 count=4 | "
        "echo-plain:0 juliet-split:0 | "
        "bravo-split:0 india-split:0"
    ),
    "reviewed-by-1": (
        "total=4 count=4 | "
        "echo-plain:0 | "
        "juliet-split:0 | "
        "bravo-split:0 | "
        "india-split:0"
    ),
    "failed": (
        "total=1 count=1 | "
        "delta-split:1"
    ),
    "search-split-by-2": (
        "total=7 count=7 | "
        "hotel-split:1 golf-split:0 | "
        "juliet-split:0 delta-split:1 | "
        "bravo-split:0 india-split:0 | "
        "alpha-split:1"
    ),
    "search-split-needs-review": (
        "total=3 count=3 | "
        "hotel-split:1 delta-split:1 alpha-split:1"
    ),
    "search-plain-reviewed": (
        "total=1 count=1 | "
        "echo-plain:0"
    ),
    "trashed": (
        "total=1 count=1 | "
        "foxtrot-split:1"
    ),
    "trashed-needs-review": (
        "total=0 count=0 | "
        ""
    ),
    "archived": (
        "total=1 count=1 | "
        "golf-split:1"
    ),
    "archived-needs-review": (
        "total=0 count=0 | "
        ""
    ),
}

RUN_VIEWS: dict[str, tuple[int, dict[str, Any]]] = {
    "all-by-2": (2, {}),
    "all-by-100": (100, {}),
    "needed-by-1": (1, {"review": ReviewFilter.NEEDED}),
    "resolved-by-2": (2, {"review": ReviewFilter.RESOLVED}),
    "resolved-by-1": (1, {"review": ReviewFilter.RESOLVED}),
    "attention-by-2": (2, {"lifecycle": LifecycleView.NEEDS_ATTENTION}),
    "failed-tab": (100, {"lifecycle": LifecycleView.FAILED}),
    "source-split-needed": (
        100, {"review": ReviewFilter.NEEDED, "filters": SearchFilters(source="split")}
    ),
    "source-plain-by-1": (1, {"filters": SearchFilters(source="plain")}),
    "archived": (100, {"archived": True}),
    "archived-needed": (100, {"archived": True, "review": ReviewFilter.NEEDED}),
    "completed-by-3": (3, {"status": RunStatus.COMPLETED}),
}

RUN_EXPECTED: dict[str, str] = {
    "all-by-2": (
        "hotel-split:1 echo-plain:0 | "
        "juliet-split:0 delta-split:0 | "
        "delta-split:1 charlie-plain:1 | "
        "bravo-split:0 india-split:0 | "
        "alpha-split:1"
    ),
    "all-by-100": (
        "hotel-split:1 echo-plain:0 juliet-split:0 delta-split:0 delta-split:1 "
        "charlie-plain:1 bravo-split:0 india-split:0 alpha-split:1"
    ),
    "needed-by-1": (
        "hotel-split:1 | "
        "delta-split:1 | "
        "charlie-plain:1 | "
        "alpha-split:1"
    ),
    "resolved-by-2": (
        "echo-plain:0 juliet-split:0 | "
        "bravo-split:0 india-split:0"
    ),
    "resolved-by-1": (
        "echo-plain:0 | "
        "juliet-split:0 | "
        "bravo-split:0 | "
        "india-split:0"
    ),
    "attention-by-2": (
        "hotel-split:1 delta-split:1 | "
        "charlie-plain:1 alpha-split:1"
    ),
    "failed-tab": (
        "delta-split:0"
    ),
    "source-split-needed": (
        "hotel-split:1 delta-split:1 alpha-split:1"
    ),
    "source-plain-by-1": (
        "echo-plain:0 | "
        "charlie-plain:1"
    ),
    "archived": (
        "golf-split:1"
    ),
    "archived-needed": (
        ""
    ),
    "completed-by-3": (
        "hotel-split:1 echo-plain:0 juliet-split:0 | "
        "delta-split:1 charlie-plain:1 bravo-split:0 | "
        "india-split:0 alpha-split:1"
    ),
}

HOME_EXPECTED: dict[int, str] = {
    1: (
        "run_completed:hotel-split:1"
    ),
    2: (
        "run_completed:hotel-split:1 run_completed:echo-plain:0"
    ),
    3: (
        "run_completed:hotel-split:1 run_completed:echo-plain:0 "
        "run_completed:juliet-split:0"
    ),
    20: (
        "run_completed:hotel-split:1 run_completed:echo-plain:0 "
        "run_completed:juliet-split:0 run_failed:delta-split:0 "
        "run_completed:delta-split:1 run_completed:charlie-plain:1 "
        "run_completed:bravo-split:0 run_completed:india-split:0 "
        "run_completed:alpha-split:1"
    ),
}


@pytest.fixture()
def library(session_factory: sessionmaker[Session]) -> dict[uuid.UUID, str]:
    return _seed(session_factory, LIBRARY)


@pytest.mark.parametrize("view", sorted(MEDIA_VIEWS))
def test_library_pages_are_unchanged(
    session_factory: sessionmaker[Session], library: dict[uuid.UUID, str], view: str
) -> None:
    limit, kwargs = MEDIA_VIEWS[view]
    with session_factory() as session:
        assert _media_pages(session, library, limit, **kwargs) == MEDIA_EXPECTED[view]


@pytest.mark.parametrize("view", sorted(RUN_VIEWS))
def test_runs_pages_are_unchanged(
    session_factory: sessionmaker[Session], library: dict[uuid.UUID, str], view: str
) -> None:
    page_size, kwargs = RUN_VIEWS[view]
    with session_factory() as session:
        assert _run_pages(session, library, page_size, **kwargs) == RUN_EXPECTED[view]


@pytest.mark.parametrize("limit", [1, 2, 3, 20])
def test_home_feed_is_unchanged(
    session_factory: sessionmaker[Session], library: dict[uuid.UUID, str], limit: int
) -> None:
    with session_factory() as session:
        assert _home(session, library, limit) == HOME_EXPECTED[limit]


# ---- Query counts ---------------------------------------------------------------


@contextmanager
def _counted(session: Session) -> Iterator[list[str]]:
    seen: list[str] = []

    def tick(_conn: Any, _cursor: Any, statement: str, *_args: Any) -> None:
        seen.append(statement)

    bind = session.get_bind()
    event.listen(bind, "before_cursor_execute", tick)
    try:
        yield seen
    finally:
        event.remove(bind, "before_cursor_execute", tick)


READERS: dict[str, Callable[[Session], object]] = {
    "library-search": lambda s: media_library(s, limit=10, gates=GATES, search="inview"),
    "library-search-needs-review": lambda s: media_library(
        s, limit=10, gates=GATES, search="inview", status="needs_review"
    ),
    "library-first-page": lambda s: media_library(s, limit=1, gates=GATES),
    "runs-source": lambda s: list_runs(
        s, status=None, review=None, cursor=None, page_size=10, gates=GATES,
        filters=SearchFilters(source="inview"),
    ),
    "runs-source-needed": lambda s: list_runs(
        s, status=None, review=ReviewFilter.NEEDED, cursor=None, page_size=10, gates=GATES,
        filters=SearchFilters(source="inview"),
    ),
    "runs-first-page": lambda s: list_runs(
        s, status=None, review=None, cursor=None, page_size=1, gates=GATES
    ),
    "home": lambda s: recent_activity(s, limit=1, gates=GATES, activity=False),
}


def _reader_queries(sf: sessionmaker[Session], reader: str) -> int:
    with sf() as session, _counted(session) as seen:
        READERS[reader](session)
    return len(seen)


@pytest.mark.parametrize("reader", sorted(READERS))
def test_split_runs_outside_the_view_cost_no_queries(
    session_factory: sessionmaker[Session], reader: str
) -> None:
    """Out-of-view split runs (another name, older than the first page, or
    in the trash) add no query to a page that cannot show them."""
    # Older than the in-view recording, so outside every first page too.
    _seed(session_factory, [Spec("away-0", "split_open")], start=0)
    _seed(session_factory, [Spec("inview", "split_open")], start=100)
    before = _reader_queries(session_factory, reader)
    _seed(
        session_factory,
        [
            Spec("away-1", "split_open"),
            Spec("away-2", "split_half"),
            Spec("away-3", "split_open", trashed=True),
        ],
        start=1,
    )
    assert _reader_queries(session_factory, reader) == before


@pytest.mark.parametrize(
    "reader", ["library-search-needs-review", "runs-source-needed", "library-search"]
)
def test_split_runs_in_the_view_resolve_in_one_batch(
    session_factory: sessionmaker[Session], reader: str
) -> None:
    """More split runs a filter must decide add no query: they resolve together."""
    _seed(session_factory, [Spec("inview-0", "split_open")], start=0)
    before = _reader_queries(session_factory, reader)
    _seed(
        session_factory,
        [
            Spec("inview-1", "split_open"),
            Spec("inview-2", "split_half"),
            Spec("inview-3", "split_closed"),
        ],
        start=1,
    )
    assert _reader_queries(session_factory, reader) == before
