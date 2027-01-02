"""Read-only queries behind the Home page (Console 2.0 P1, issue #152).

Same shape as :mod:`voxint.api.runs_query` and :mod:`voxint.api.stats_query`:
frozen dataclasses plus functions that take a :class:`~sqlalchemy.orm.Session`
and issue bounded ``SELECT``s, no HTTP and no side effects. Home's stat counts
live in ``stats_query`` (shared with ``voxint stats``); this module carries only
what is Home-specific — the recent-activity feed.

The feed is derived entirely from existing tables (no event/outbox table; that
is a P7 concern if toasts ship): four bounded newest-first slices — runs
started, runs that reached a terminal outcome, speakers enrolled,
watch-folder pickups — merged and trimmed in Python. A fifth slice reads the
activity outbox's ``speaker_recognised`` rows (#935). Each slice is capped at
the feed limit, so the merge sees at most ``5 * limit`` rows regardless of
table sizes.
"""

import uuid
from dataclasses import dataclass
from datetime import UTC, datetime

from sqlalchemy import case, func
from sqlalchemy import select as sa_select
from sqlalchemy.orm import Session

from voxint.adjudication.placeholder_title import UNNAMED_VOICE, placeholder_origins
from voxint.adjudication.resolver import review_needed_label_count, split_run_review_counts
from voxint.adjudication.review_scope import (
    counts_toward_review,
    is_current_run,
    media_shown,
)
from voxint.adjudication.voice_names import auto_created_speaker_ids
from voxint.api.presentation import title_from_snapshot
from voxint.db.models import (
    ActivityEvent,
    ActivityKind,
    MediaItem,
    MediaSourceMetadata,
    PipelineRun,
    RunStatus,
    Speaker,
    SpeakerNameEvent,
    SpeakerNameEventKind,
    StageRun,
)
from voxint.speakers.matching import MatchingGates


@dataclass(frozen=True)
class ActivityItem:
    """One recent-activity row: what happened, when, and where to click.

    ``kind`` is one of ``run_started`` / ``run_completed`` / ``run_failed`` /
    ``speaker_enrolled`` / ``watch_pickup`` / ``speaker_recognised``. ``title``
    follows the run-listing display precedence (sidecar title over
    acquisition-metadata title, ``None`` otherwise -- the template falls back
    to a cleaned filename via ``friendly_media_label``); for a speaker it is
    the name it was added with (see :func:`_speaker_rows`) and
    ``source_path`` is empty; for a watch pickup it is the
    frozen folder path; for a recognition it is the frozen event title.
    """

    at: datetime
    kind: str
    title: str | None
    source_path: str
    run_id: uuid.UUID | None = None
    speaker_id: uuid.UUID | None = None
    media_item_id: uuid.UUID | None = None
    unresolved_count: int = 0
    error: str | None = None
    pickup_count: int = 0
    # A speaker row auto-enrollment created, as opposed to one a person added
    # or named. Neither is a verification: the feed says "added".
    auto_created: bool = False
    # A speaker's current name when it differs from the name ``title`` shows
    # it was added with ("now Anna Audit6", #935), else None.
    now_name: str | None = None


@dataclass(frozen=True)
class GroupedActivityItem:
    """One row standing for several nearby rows that report the same thing:
    identical failures, or repeat completions of one recording.

    ``count`` is always >1 (single failures pass through as plain
    ``ActivityItem``). ``item`` is the newest row (display data); ``run_ids``
    holds every grouped run's id so a template can link each if needed.
    """

    item: ActivityItem
    count: int
    run_ids: tuple[uuid.UUID, ...]


# One terminal-outcome entry per run, not per stage attempt: the feed reports
# that a recording finished or failed, not the retry history (that lives on the
# run detail's stage ledger).
_TERMINAL_STATUSES = (RunStatus.COMPLETED.value, RunStatus.FAILED.value)


def _run_rows(
    session: Session, *, limit: int, terminal: bool, gates: MatchingGates
) -> list[ActivityItem]:
    """Newest runs by start (``terminal=False``) or by last stage finish."""
    last_finished = (
        sa_select(func.max(StageRun.finished_at))
        .where(StageRun.pipeline_run_id == PipelineRun.id)
        .correlate(PipelineRun)
        .scalar_subquery()
    )
    # A terminal run's meaningful timestamp is when its last stage attempt
    # finished (the same convention as runs_query.latest_completed_run),
    # coalesced to updated_at for seeded/legacy runs with no stage rows.
    at = (
        func.coalesce(last_finished, PipelineRun.updated_at)
        if terminal
        else (PipelineRun.created_at)
    )
    columns = [
        PipelineRun.id,
        PipelineRun.media_item_id,
        PipelineRun.status,
        PipelineRun.sidecar,
        PipelineRun.error,
        MediaItem.source_path,
        MediaSourceMetadata.title.label("source_title"),
        at.label("at"),
    ]
    stmt = (
        sa_select(*columns)
        .join(MediaItem, MediaItem.id == PipelineRun.media_item_id)
        # Outer: most media has no metadata snapshot (uploads, pre-#36 runs).
        .outerjoin(
            MediaSourceMetadata,
            MediaSourceMetadata.media_item_id == MediaItem.id,
        )
        # A recording in the trash or permanently deleted leaves the feed (#901).
        .where(PipelineRun.archived_at.is_(None), media_shown(MediaItem))
        .order_by(at.desc(), PipelineRun.created_at.desc(), PipelineRun.id.desc())
        .limit(limit)
    )
    if terminal:
        stmt = stmt.where(PipelineRun.status.in_(_TERMINAL_STATUSES))
        # Only a run that counts toward review carries a "needs review" chip:
        # a superseded re-run's voices are not work (the shared rule, UX B1).
        # Split runs are decided in Python (#935), only those on this page.
        page = stmt.subquery()
        split = split_run_review_counts(session, gates, sa_select(page.c.id))
        stmt = stmt.add_columns(
            case(
                (
                    counts_toward_review(PipelineRun),
                    func.coalesce(review_needed_label_count(PipelineRun.id, gates, split), 0),
                ),
                else_=0,
            ).label("unresolved_count")
        )
    items: list[ActivityItem] = []
    for row in session.execute(stmt):
        if terminal:
            kind = "run_completed" if row.status == RunStatus.COMPLETED.value else "run_failed"
        else:
            kind = "run_started"
        items.append(
            ActivityItem(
                # TIMESTAMPTZ comes back in the session timezone; normalize so
                # the template's "... UTC" title label is always true.
                at=row.at.astimezone(UTC),
                kind=kind,
                title=title_from_snapshot(row.sidecar) or row.source_title,
                source_path=row.source_path,
                run_id=row.id,
                media_item_id=row.media_item_id,
                unresolved_count=row.unresolved_count if terminal else 0,
                error=row.error if terminal else None,
            )
        )
    return items


def _speaker_rows(session: Session, *, limit: int) -> list[ActivityItem]:
    """Newest speaker rows by creation, each titled by its name at the time
    (#935 finding 10).

    Creating a speaker row is not verifying anyone: auto-enrollment creates
    voices by itself, and a tutorial or a person adds named ones.
    ``auto_created`` lets the feed say which, from what auto-enrollment stored
    on the speaker (migration 0079): the placeholder flag or where it was
    saved from, else its creating ruling.

    A voice Voxint saved reads by where it was saved, in the recording's own
    numbering ("Voice 2 in design-meeting-part1.wav", see
    :mod:`voxint.adjudication.placeholder_title`), or "Unnamed voice" when
    that recording is hidden or unknown; its stored "Voice 5" is never shown.
    Anyone else reads by the name they were added with: the earliest name
    event's ``old_name``, else the current name. ``now_name`` is the current
    name when it differs (the voice was named or renamed since). Three batched
    reads serve the whole page.
    """
    rows = session.execute(
        sa_select(
            Speaker.id,
            Speaker.display_name,
            Speaker.created_at,
            Speaker.is_placeholder,
            Speaker.source_media_id,
            Speaker.source_label,
        )
        .order_by(Speaker.created_at.desc(), Speaker.id.desc())
        .limit(limit)
    ).all()
    auto = {
        row.id
        for row in rows
        if row.is_placeholder or row.source_media_id is not None or row.source_label is not None
    }
    # The 0079 backfill leaves the source empty when it cannot single it out;
    # the creating ruling still proves auto-enrollment saved the voice.
    auto |= auto_created_speaker_ids(session, (row.id for row in rows if row.id not in auto))
    origins = placeholder_origins(session, auto)
    people = [row.id for row in rows if row.id not in auto]
    first_names: dict[uuid.UUID, str] = (
        {
            speaker_id: old_name
            for speaker_id, old_name in session.execute(
                sa_select(SpeakerNameEvent.speaker_id, SpeakerNameEvent.old_name)
                .where(
                    SpeakerNameEvent.speaker_id.in_(people),
                    SpeakerNameEvent.kind == SpeakerNameEventKind.RENAME.value,
                )
                .distinct(SpeakerNameEvent.speaker_id)
                .order_by(
                    SpeakerNameEvent.speaker_id,
                    SpeakerNameEvent.created_at,
                    SpeakerNameEvent.id,
                )
            )
        }
        if people
        else {}
    )
    items = []
    for row in rows:
        if row.id in auto:
            title = origins.get(row.id) or UNNAMED_VOICE
            now_name = None if row.is_placeholder else row.display_name
        else:
            title = first_names.get(row.id, row.display_name)
            now_name = row.display_name if title != row.display_name else None
        items.append(
            ActivityItem(
                at=row.created_at.astimezone(UTC),
                kind="speaker_enrolled",
                title=title,
                source_path="",
                speaker_id=row.id,
                auto_created=row.id in auto,
                now_name=now_name,
            )
        )
    return items


def _recognition_rows(session: Session, *, limit: int) -> list[ActivityItem]:
    """Voices a speaker re-match recognised by itself (#935): the
    ``speaker_recognised`` rows of the activity outbox, newest first. The
    title was frozen when the event was written ("Carla recognised in
    meeting.wav"). A recording in the trash or purged drops out, like its
    other feed rows, and so does a run a re-run replaced (its link would open
    the old run). The caller reads this source only while console activity
    is on: switched off, past recognitions are not shown either."""
    rows = session.execute(
        sa_select(
            ActivityEvent.id,
            ActivityEvent.title,
            ActivityEvent.created_at,
            PipelineRun.id.label("run_id"),
            PipelineRun.media_item_id,
            MediaItem.source_path,
        )
        .join(PipelineRun, PipelineRun.id == ActivityEvent.pipeline_run_id)
        .join(MediaItem, MediaItem.id == PipelineRun.media_item_id)
        .where(
            ActivityEvent.kind == ActivityKind.SPEAKER_RECOGNISED.value,
            media_shown(MediaItem),
            is_current_run(PipelineRun),
        )
        .order_by(ActivityEvent.created_at.desc(), ActivityEvent.id.desc())
        .limit(limit)
    ).all()
    return [
        ActivityItem(
            at=row.created_at.astimezone(UTC),
            kind="speaker_recognised",
            title=row.title,
            source_path=row.source_path,
            run_id=row.run_id,
            media_item_id=row.media_item_id,
        )
        for row in rows
    ]


def _watch_pickup_rows(session: Session, *, limit: int) -> list[ActivityItem]:
    """Grouped watch-folder pickup entries (#478).

    Groups ``media_items`` by ``(picked_up_from_folder, picked_up_by_sweep_at)``
    where the sweep marker is set. One ``ActivityItem`` per group with
    ``kind="watch_pickup"`` and ``pickup_count`` holding the file count.

    Trashed media keep their pickup entry (historical activity). The pickup
    entry competes with its own ``run_started`` entries for the feed's display
    limit -- accepted, not suppressed (see plan).
    """
    stmt = (
        sa_select(
            MediaItem.picked_up_from_folder.label("folder"),
            MediaItem.picked_up_by_sweep_at.label("sweep_at"),
            func.count().label("cnt"),
        )
        .where(MediaItem.picked_up_by_sweep_at.isnot(None))
        .where(MediaItem.picked_up_from_folder.isnot(None))
        .group_by(MediaItem.picked_up_from_folder, MediaItem.picked_up_by_sweep_at)
        .order_by(
            MediaItem.picked_up_by_sweep_at.desc(),
            MediaItem.picked_up_from_folder.desc(),
        )
        .limit(limit)
    )
    return [
        ActivityItem(
            at=row.sweep_at.astimezone(UTC),
            kind="watch_pickup",
            title=row.folder,
            source_path="",
            pickup_count=row.cnt,
        )
        for row in session.execute(stmt)
    ]


def recent_activity(
    session: Session, *, limit: int = 10, gates: MatchingGates, activity: bool
) -> list[ActivityItem]:
    """The newest ``limit`` activity items across the source families: five
    with *activity* (``console_activity_enabled``) on, four with it off.

    Deterministic under equal timestamps: ties order by kind then by the row's
    own id (or title for watch-pickup items), so two page loads over unchanged
    data render identically.
    """
    merged = [
        *_run_rows(session, limit=limit, terminal=False, gates=gates),
        *_run_rows(session, limit=limit, terminal=True, gates=gates),
        *_speaker_rows(session, limit=limit),
        *_watch_pickup_rows(session, limit=limit),
        *(_recognition_rows(session, limit=limit) if activity else ()),
    ]
    merged.sort(
        key=lambda i: (i.at, i.kind, str(i.run_id or i.speaker_id or i.title or "")),
        reverse=True,
    )
    return merged[:limit]


def _group_key(item: ActivityItem) -> tuple[str, str] | None:
    """What makes nearby rows "the same event", or None when they never group.

    Failures group on their humanized error. Completions group on the recording
    (its media item, else its source path). The underlying runs and their events
    are untouched; only the feed's display collapses.
    """
    from voxint.api.presentation import humanize_error

    if item.kind == "run_failed":
        return ("run_failed", str(humanize_error(item.error)))
    if item.kind == "run_completed":
        return ("run_completed", str(item.media_item_id or item.source_path))
    return None


def group_activity(
    items: list[ActivityItem],
) -> list[ActivityItem | GroupedActivityItem]:
    """Collapse nearby rows that report the same thing.

    Two cases group: ``run_failed`` rows with identical humanized errors, and
    ``run_completed`` rows for the same recording. A stretch of N such rows
    becomes one :class:`GroupedActivityItem` carrying the newest row, the count
    and all run IDs so the template can link each.

    Completions group across the ``run_started`` rows of the runs already in the
    group. Re-running a file after the last run finished puts each run's start
    between two finishes (newest first: finished 2, started 2, finished 1), and
    the operator still reads that as one file processed several times. Those
    start rows fold into the group (it stands for the runs' whole story). A start
    for any other run, or any other row, ends the stretch, so a run still in
    progress is never hidden. A single completion passes through with its start
    row unchanged.
    """
    result: list[ActivityItem | GroupedActivityItem] = []
    i = 0
    while i < len(items):
        item = items[i]
        key = _group_key(item)
        if key is None:
            result.append(item)
            i += 1
            continue
        run_ids = [item.run_id]
        grouped_runs = {item.run_id}
        members = [item]
        j = i + 1
        end = j  # one past the last row the group covers
        while j < len(items):
            nxt = items[j]
            if _group_key(nxt) == key:
                run_ids.append(nxt.run_id)
                grouped_runs.add(nxt.run_id)
                members.append(nxt)
            elif not (
                key[0] == "run_completed"
                and nxt.kind == "run_started"
                and nxt.run_id is not None
                and nxt.run_id in grouped_runs
            ):
                break
            j += 1
            end = j
        if len(run_ids) == 1:
            result.append(item)
            i += 1
            continue
        # Only the recording's current run carries a review chip (the shared
        # rule). It is normally the newest finish, but a superseded run can
        # finish later; show the counted run so the chip and link stay true.
        shown = next((m for m in members if m.unresolved_count > 0), item)
        result.append(
            GroupedActivityItem(
                item=shown,
                count=len(run_ids),
                run_ids=tuple(rid for rid in run_ids if rid is not None),
            )
        )
        i = end
    return result
