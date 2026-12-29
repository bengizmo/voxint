"""Which runs count toward "needs review": the one rule every page shares.

A recording can be processed more than once. Each re-run adds a new
``pipeline_runs`` row, and the older rows keep their voices and rulings. If
every completed run counted, a file processed three times would ask for three
reviews, and Home, Media, Runs and Speakers would disagree about how much work
is left (UX audit B1). So:

- The **current run** of a media item is its newest completed, non-archived
  run, ordered by ``(created_at, id)``. ``id`` breaks a tie between runs with
  the same timestamp, the same tiebreak the run listing and the speaker
  aggregates use.
- A completed, non-archived run that is not the current run is **superseded**
  (an "Older run" on ``/runs``). A newer run that is still processing or that
  failed supersedes nothing: until it completes, the previous transcript is
  still the one to review.
- A run **counts toward review** when it is the current run of a media item
  that is in the library: not in the trash, not purged, and not benchmark
  media (benchmark runs use a reserved ``benchmark/`` source path and are not
  operator recordings).

The rule exists twice, side by side here, the way the resolver keeps its SQL
mirror beside the Python state machine: :func:`pick_current_runs` for code that
already holds the rows (the speaker aggregates) and the correlated SQL
predicates for the page queries. Integration tests check that the two agree.

The SQL predicates are correlated ``NOT EXISTS`` probes keyed on
``pipeline_runs.media_item_id`` (indexed), so they cost one index lookup per
outer run and never a per-row query from Python.
"""

import uuid
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Final, Literal

from sqlalchemy import ColumnElement, and_, select, tuple_
from sqlalchemy.orm import Session, aliased
from sqlalchemy.orm.util import AliasedClass

from voxint.db.models import MediaItem, PipelineRun, RunStatus

# Media under this prefix belongs to the benchmark runner, not the operator.
BENCHMARK_SOURCE_PREFIX: Final[str] = "benchmark/"

RunEntity = type[PipelineRun] | AliasedClass[PipelineRun]


@dataclass(frozen=True)
class RunKey:
    """The fields the rule reads from one run."""

    run_id: uuid.UUID
    media_item_id: uuid.UUID
    status: str
    archived: bool
    created_at: datetime


def _order_key(run: RunKey) -> tuple[datetime, uuid.UUID]:
    # Python orders UUIDs by their 128-bit value and Postgres orders them
    # bytewise; the two agree, so the tiebreak matches ``ORDER BY id``.
    return (run.created_at, run.run_id)


def is_candidate(run: RunKey) -> bool:
    """A run that could be the current run: completed and not archived."""
    return run.status == RunStatus.COMPLETED.value and not run.archived


def pick_current_runs(runs: Iterable[RunKey]) -> dict[uuid.UUID, uuid.UUID]:
    """``media_item_id -> run_id`` of each media item's current run.

    Media with no completed, non-archived run has no entry.
    """
    best: dict[uuid.UUID, RunKey] = {}
    for run in runs:
        if not is_candidate(run):
            continue
        held = best.get(run.media_item_id)
        if held is None or _order_key(run) > _order_key(held):
            best[run.media_item_id] = run
    return {media_id: run.run_id for media_id, run in best.items()}


def superseded_run_ids(runs: Iterable[RunKey]) -> frozenset[uuid.UUID]:
    """Completed, non-archived runs that a newer completed run replaced."""
    materialized = list(runs)
    current = set(pick_current_runs(materialized).values())
    return frozenset(
        run.run_id for run in materialized if is_candidate(run) and run.run_id not in current
    )


def _candidate(run: RunEntity) -> ColumnElement[bool]:
    return and_(
        run.status == RunStatus.COMPLETED.value,
        run.archived_at.is_(None),
    )


def newer_completed_run_exists(run: RunEntity = PipelineRun) -> ColumnElement[bool]:
    """EXISTS a newer completed, non-archived run of the same media item.

    ``run`` is the outer run entity (``PipelineRun`` or an alias of it); the
    probe correlates to it.
    """
    newer = aliased(PipelineRun)
    return (
        select(1)
        .where(
            newer.media_item_id == run.media_item_id,
            _candidate(newer),
            tuple_(newer.created_at, newer.id) > tuple_(run.created_at, run.id),
        )
        .correlate(run)
        .exists()
    )


def is_superseded(run: RunEntity = PipelineRun) -> ColumnElement[bool]:
    """A completed, non-archived run that a newer completed run replaced."""
    return and_(_candidate(run), newer_completed_run_exists(run))


def is_current_run(run: RunEntity = PipelineRun) -> ColumnElement[bool]:
    """The newest completed, non-archived run of its media item."""
    return and_(_candidate(run), ~newer_completed_run_exists(run))


MediaEntity = type[MediaItem] | AliasedClass[MediaItem]

MediaGone = Literal["trash", "purged"]


def media_shown(media: MediaEntity = MediaItem) -> ColumnElement[bool]:
    """Media whose runs and transcripts may show: not trashed, not purged (#901).

    A trashed recording's runs, lines and quotes are hidden from every listing
    and search until it is restored; a purged one's stay hidden for good.
    """
    return and_(media.trashed_at.is_(None), media.purged_at.is_(None))


def run_media_shown(run: RunEntity = PipelineRun) -> ColumnElement[bool]:
    """EXISTS: the run's media item is shown (:func:`media_shown`).

    Correlates to ``run``, so callers need not join ``media_items``.
    """
    media = aliased(MediaItem)
    return (
        select(1)
        .where(media.id == run.media_item_id, media_shown(media))
        .correlate(run)
        .exists()
    )


def media_gone(media: MediaItem) -> MediaGone | None:
    """Why a loaded media item is hidden: ``"purged"``, ``"trash"`` or ``None``."""
    if media.purged_at is not None:
        return "purged"
    if media.trashed_at is not None:
        return "trash"
    return None


def run_media_gone(session: Session, run_id: uuid.UUID) -> MediaGone | None:
    """Why run ``run_id``'s recording is hidden, or ``None`` (also for no run)."""
    row = session.execute(
        select(MediaItem.trashed_at, MediaItem.purged_at)
        .join(PipelineRun, PipelineRun.media_item_id == MediaItem.id)
        .where(PipelineRun.id == run_id)
    ).one_or_none()
    if row is None:
        return None
    if row.purged_at is not None:
        return "purged"
    if row.trashed_at is not None:
        return "trash"
    return None


# What a by-id read of a hidden recording's run answers: no content, only the
# status (#901). A trashed run reads as missing until it is restored.
GONE_STATUS: Final[dict[str, int]] = {"trash": 404, "purged": 410}
GONE_DETAIL: Final[dict[str, str]] = {
    "trash": "not found",
    "purged": "This recording was permanently deleted.",
}


def media_gone_text(gone: MediaGone) -> str:
    """The plain refusal for an action on a hidden recording's run."""
    if gone == "trash":
        return (
            "This recording is in the trash. Restore it from the trash "
            "before you restart or edit it."
        )
    return "This recording was permanently deleted, so it cannot be restarted or edited."


# The reason a background job stores when it stops because its recording was
# hidden after the job was queued (#903). The job ends cancelled and sends
# nothing more to the language model or any other service. Worded to read
# right after a restore, the only time a cancelled job's card shows.
JOB_MEDIA_HIDDEN_REASON: Final = "The recording was in the trash when this ran. Start it again."


def run_hidden(run_id: Any) -> ColumnElement[bool]:
    """EXISTS: run ``run_id`` (a column or a value) has a hidden recording.

    For a job table's guarded UPDATE: correlates to the outer statement, and a
    NULL ``run_id`` is never hidden.
    """
    run = aliased(PipelineRun)
    media = aliased(MediaItem)
    return (
        select(1)
        .where(run.id == run_id, media.id == run.media_item_id, ~media_shown(media))
        .correlate_except(run, media)
        .exists()
    )


def runs_hidden(run_ids: Iterable[uuid.UUID]) -> ColumnElement[bool]:
    """EXISTS: any of ``run_ids`` has a hidden recording (false for none)."""
    run = aliased(PipelineRun)
    media = aliased(MediaItem)
    return (
        select(1)
        .where(run.id.in_(list(run_ids)), media.id == run.media_item_id, ~media_shown(media))
        .correlate_except(run, media)
        .exists()
    )


def any_run_hidden(session: Session, run_ids: Iterable[uuid.UUID | None]) -> bool:
    """Whether any of ``run_ids`` has a hidden recording (a fresh read)."""
    ids = [run_id for run_id in run_ids if run_id is not None]
    return bool(ids) and bool(session.execute(select(runs_hidden(ids))).scalar_one())


def media_in_library(media: MediaEntity = MediaItem) -> ColumnElement[bool]:
    """Media an operator reviews: not trashed, not purged, not benchmark."""
    return and_(
        media_shown(media),
        ~media.source_path.startswith(BENCHMARK_SOURCE_PREFIX),
    )


def counts_toward_review(run: RunEntity = PipelineRun) -> ColumnElement[bool]:
    """The run is its media item's current run and the media is in the library.

    Correlates to ``run`` and reaches the media item through its own probe, so
    callers need not join ``media_items``.
    """
    media = aliased(MediaItem)
    in_library = (
        select(1)
        .where(media.id == run.media_item_id, media_in_library(media))
        .correlate(run)
        .exists()
    )
    return and_(is_current_run(run), in_library)
