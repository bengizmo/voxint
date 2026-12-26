"""Media folder badges count each file once (UX audit B1, review M2/L4)."""

import uuid
from datetime import UTC, datetime

import pytest

from voxint.api.media_query import MediaLibraryRow, group_by_folder

FOLDER = uuid.uuid4()


def _row(status: str | None, unresolved: int = 0) -> MediaLibraryRow:
    return MediaLibraryRow(
        id=uuid.uuid4(),
        source_path=f"interviews/{uuid.uuid4()}.wav",
        current_path=None,
        source_title=None,
        media_folder_id=FOLDER,
        folder_path="interviews",
        project_id=None,
        project_name=None,
        duration_seconds=10.0,
        size_bytes=1,
        added_at=datetime(2026, 12, 1, tzinfo=UTC),
        latest_run_id=uuid.uuid4() if status else None,
        latest_run_status=status,
        latest_run_at=None,
        trashed_at=None,
        unresolved_count=unresolved,
    )


@pytest.mark.parametrize(
    ("row", "archived", "failed", "needs_review"),
    [
        # Finished with open voices: needs review.
        (_row("completed", 2), False, 0, 1),
        # Newest run failed, the earlier run has open voices: failed, once.
        (_row("failed", 2), False, 1, 0),
        # Newest run still working over an earlier run with open voices: it
        # counts under "running", never also as needing review.
        (_row("running", 1), False, 0, 0),
        (_row("queued", 1), False, 0, 0),
        # Paused has no folder badge of its own, so it still needs review.
        (_row("paused", 1), False, 0, 1),
        # A cancelled newest run replaces nothing: the earlier run's voices.
        (_row("cancelled", 1), False, 0, 1),
        # Paused for a ruling.
        (_row("awaiting_adjudication"), False, 0, 1),
        # Archived view: archived runs never count toward review.
        (_row("completed", 3), True, 0, 0),
        (_row("awaiting_adjudication"), True, 0, 1),
        (_row("completed", 0), False, 0, 0),
    ],
)
def test_folder_badge_counts(
    row: MediaLibraryRow, archived: bool, failed: int, needs_review: int
) -> None:
    (group,), _ = group_by_folder([row], archived=archived)
    assert (group.failed_count, group.needs_review_count) == (failed, needs_review)
    if row.latest_run_status in ("running", "queued"):
        assert group.running_count == 1
