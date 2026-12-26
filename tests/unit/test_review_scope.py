"""The shared "counts toward review" rule (UX audit B1): which run is current."""

import uuid
from datetime import UTC, datetime, timedelta

from sqlalchemy.dialects import postgresql

from voxint.adjudication.review_scope import (
    RunKey,
    counts_toward_review,
    is_current_run,
    pick_current_runs,
    superseded_run_ids,
)
from voxint.db.models import PipelineRun

T0 = datetime(2026, 12, 1, tzinfo=UTC)
MEDIA_A = uuid.UUID(int=0xA)
MEDIA_B = uuid.UUID(int=0xB)


def run(
    n: int,
    *,
    media: uuid.UUID = MEDIA_A,
    status: str = "completed",
    archived: bool = False,
    at: datetime | None = None,
) -> RunKey:
    return RunKey(
        run_id=uuid.UUID(int=n),
        media_item_id=media,
        status=status,
        archived=archived,
        created_at=at if at is not None else T0 + timedelta(minutes=n),
    )


def test_newest_completed_run_is_current_and_older_ones_are_superseded() -> None:
    runs = [run(1), run(2), run(3)]
    assert pick_current_runs(runs) == {MEDIA_A: uuid.UUID(int=3)}
    assert superseded_run_ids(runs) == {uuid.UUID(int=1), uuid.UUID(int=2)}


def test_each_media_item_gets_its_own_current_run() -> None:
    runs = [run(1), run(2, media=MEDIA_B), run(3), run(4, media=MEDIA_B)]
    assert pick_current_runs(runs) == {MEDIA_A: uuid.UUID(int=3), MEDIA_B: uuid.UUID(int=4)}


def test_a_newer_run_that_has_not_completed_supersedes_nothing() -> None:
    # Until a re-run finishes, the previous transcript is still the one to review.
    for status in ("queued", "running", "failed", "cancelled", "paused"):
        runs = [run(1), run(2, status=status)]
        assert pick_current_runs(runs) == {MEDIA_A: uuid.UUID(int=1)}, status
        assert superseded_run_ids(runs) == frozenset(), status


def test_an_archived_run_is_never_current_and_never_superseded() -> None:
    runs = [run(1), run(2, archived=True)]
    assert pick_current_runs(runs) == {MEDIA_A: uuid.UUID(int=1)}
    assert superseded_run_ids(runs) == frozenset()


def test_media_without_a_completed_run_has_no_current_run() -> None:
    assert pick_current_runs([run(1, status="failed"), run(2, archived=True)]) == {}


def test_a_created_at_tie_goes_to_the_larger_id() -> None:
    # Postgres orders UUIDs bytewise, the same order as Python's int order; the
    # SQL rule's (created_at, id) tuple comparison picks the same run.
    low = uuid.UUID("00000000-0000-0000-0000-00000000000f")
    high = uuid.UUID("f0000000-0000-0000-0000-000000000000")
    tied = [
        RunKey(low, MEDIA_A, "completed", False, T0),
        RunKey(high, MEDIA_A, "completed", False, T0),
    ]
    assert pick_current_runs(tied) == {MEDIA_A: high}
    assert pick_current_runs(list(reversed(tied))) == {MEDIA_A: high}
    assert superseded_run_ids(tied) == {low}


def test_the_sql_rule_correlates_to_the_outer_run_on_the_indexed_media_column() -> None:
    sql = str(
        counts_toward_review(PipelineRun).compile(dialect=postgresql.dialect())
    )
    # The probe walks the same media item's runs (ix on media_item_id) and
    # compares (created_at, id) as a row, the tiebreak pick_current_runs uses.
    assert "pipeline_runs_1.media_item_id = pipeline_runs.media_item_id" in sql
    assert "(pipeline_runs_1.created_at, pipeline_runs_1.id) > " in sql
    assert "(pipeline_runs.created_at, pipeline_runs.id)" in sql
    assert "NOT (EXISTS" in sql
    # Library checks: trash, purge and benchmark media are out.
    assert "media_items_1.trashed_at IS NULL" in sql
    assert "media_items_1.purged_at IS NULL" in sql
    assert "LIKE" in sql


def test_is_current_run_requires_completed_and_live() -> None:
    sql = str(is_current_run(PipelineRun).compile(dialect=postgresql.dialect()))
    assert "pipeline_runs.status = " in sql
    assert "pipeline_runs.archived_at IS NULL" in sql
