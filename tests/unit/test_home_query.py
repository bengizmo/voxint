"""Unit tests for the Home feed query helpers (issue #152, #478).

Tests that need a DB live in ``tests/integration/test_home_api.py``.  These
cover the pure-Python helpers: sort determinism and the group_activity
combiner, which are testable without Postgres.
"""

import uuid
from datetime import UTC, datetime

from voxint.api.home_query import ActivityItem, group_activity


def _item(
    kind: str = "run_started",
    at: datetime | None = None,
    title: str | None = None,
    run_id: uuid.UUID | None = None,
    speaker_id: uuid.UUID | None = None,
    pickup_count: int = 0,
) -> ActivityItem:
    return ActivityItem(
        at=at or datetime.now(UTC),
        kind=kind,
        title=title,
        source_path="test.wav",
        run_id=run_id,
        speaker_id=speaker_id,
        pickup_count=pickup_count,
    )


def test_sort_key_deterministic_for_watch_pickup_items() -> None:
    """Two watch_pickup items at the same timestamp sort stably by title."""
    ts = datetime(2026, 9, 14, tzinfo=UTC)
    items = [
        _item(kind="watch_pickup", at=ts, title="meetings"),
        _item(kind="watch_pickup", at=ts, title="interviews"),
    ]
    # The sort key from recent_activity: (at, kind, str(run_id or speaker_id or title or ""))
    def sort_key(i: ActivityItem) -> tuple[datetime, str, str]:
        return (i.at, i.kind, str(i.run_id or i.speaker_id or i.title or ""))

    sorted_items = sorted(items, key=sort_key, reverse=True)
    assert sorted_items[0].title == "meetings"
    assert sorted_items[1].title == "interviews"
    # Same order on a second sort (deterministic).
    assert sorted(items, key=sort_key, reverse=True) == sorted_items


def test_group_activity_passes_watch_pickup_through() -> None:
    """Watch-pickup items are not run_failed, so group_activity passes them through."""
    pickup = _item(kind="watch_pickup", title="interviews", pickup_count=3)
    started = _item(kind="run_started", run_id=uuid.uuid4())
    result = group_activity([started, pickup])
    assert len(result) == 2
    assert result[1] is pickup


def test_pickup_count_zero_for_non_pickup_items() -> None:
    """Non-pickup ActivityItems default to pickup_count=0."""
    item = _item(kind="run_started")
    assert item.pickup_count == 0


def _finished(media_item_id: uuid.UUID | None, source_path: str = "a.wav") -> ActivityItem:
    return ActivityItem(
        at=datetime(2026, 12, 1, tzinfo=UTC),
        kind="run_completed",
        title=None,
        source_path=source_path,
        run_id=uuid.uuid4(),
        media_item_id=media_item_id,
    )


def test_group_activity_collapses_repeat_completions_of_one_recording() -> None:
    """UX audit P12: three "Processing finished" rows for one file read as one."""
    from voxint.api.home_query import GroupedActivityItem

    media = uuid.uuid4()
    rows = [_finished(media), _finished(media), _finished(media)]
    (grouped,) = group_activity(rows)
    assert isinstance(grouped, GroupedActivityItem)
    assert grouped.count == 3
    assert grouped.item is rows[0]  # the newest row drives the display and link
    assert grouped.run_ids == tuple(r.run_id for r in rows)


def test_group_activity_keeps_completions_of_different_recordings_apart() -> None:
    rows = [_finished(uuid.uuid4()), _finished(uuid.uuid4())]
    assert group_activity(rows) == rows


def test_group_activity_only_collapses_consecutive_completions() -> None:
    media = uuid.uuid4()
    started = _item(kind="run_started", run_id=uuid.uuid4())
    rows = [_finished(media), started, _finished(media)]
    assert group_activity(rows) == rows


def test_group_activity_falls_back_to_source_path_without_a_media_item() -> None:
    from voxint.api.home_query import GroupedActivityItem

    rows = [_finished(None, "x.wav"), _finished(None, "x.wav"), _finished(None, "y.wav")]
    grouped = group_activity(rows)
    assert isinstance(grouped[0], GroupedActivityItem)
    assert grouped[0].count == 2
    assert grouped[1] is rows[2]


def _started_for(run: ActivityItem) -> ActivityItem:
    return _item(kind="run_started", run_id=run.run_id)


def test_group_activity_folds_starts_of_sequential_reruns() -> None:
    """Review of UX batch 2: a file re-run after the last run finished reads
    newest-first as finished 2, started 2, finished 1, started 1. The two
    finishes still collapse, and the starts of those runs fold into the group."""
    from voxint.api.home_query import GroupedActivityItem

    media = uuid.uuid4()
    second, first = _finished(media), _finished(media)
    other = _item(kind="speaker_enrolled", speaker_id=uuid.uuid4())
    rows = [second, _started_for(second), first, _started_for(first), other]
    grouped = group_activity(rows)
    assert len(grouped) == 2
    head = grouped[0]
    assert isinstance(head, GroupedActivityItem)
    assert head.count == 2
    assert head.item is second
    assert head.run_ids == (second.run_id, first.run_id)
    assert grouped[1] is other


def test_group_activity_never_folds_the_start_of_another_run() -> None:
    """A start for a run outside the group (for example one still in progress)
    ends the stretch, so it is never hidden."""
    media = uuid.uuid4()
    second, first = _finished(media), _finished(media)
    in_progress = _item(kind="run_started", run_id=uuid.uuid4())
    rows = [second, in_progress, first]
    assert group_activity(rows) == rows


def test_group_activity_keeps_the_start_of_a_single_completion() -> None:
    media = uuid.uuid4()
    only = _finished(media)
    rows = [only, _started_for(only), _finished(uuid.uuid4())]
    assert group_activity(rows) == rows


def test_a_grouped_finish_shows_the_run_that_counts_toward_review() -> None:
    """UX audit B1: only the recording's current run carries a review count. If
    a superseded run finished last, the group still shows the counted run, so
    its chip and link agree with Home's cards."""
    from dataclasses import replace

    from voxint.api.home_query import GroupedActivityItem

    media = uuid.uuid4()
    late_old, current = _finished(media), replace(_finished(media), unresolved_count=2)
    (grouped,) = group_activity([late_old, current])
    assert isinstance(grouped, GroupedActivityItem)
    assert grouped.item is current
    assert grouped.count == 2
