"""Read-only query behind the media library page (Console 2.0 P2a, issue #153).

Same shape as :mod:`voxint.api.home_query` and :mod:`voxint.api.stats_query`:
a frozen dataclass plus a function that takes a :class:`~sqlalchemy.orm.Session`
and issues a bounded page query plus a filtered count, no HTTP or side effects.

The library lists every media item with its folder membership and the status of
its latest run. "Latest run per file" is resolved in a single window-function
subquery (``row_number() over (partition by media_item)``), not a per-row query,
so fetching a page and its count takes two queries regardless of library size.
Archived runs are excluded, matching the run listing and the Home feed, so a
file whose only runs were archived reads as "not processed yet".
"""

from __future__ import annotations

import base64
import math
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Final, TypeAlias, TypeGuard
from urllib.parse import urlencode

from sqlalchemy import ColumnElement, and_, func, or_
from sqlalchemy import select as sa_select
from sqlalchemy.orm import Session
from sqlalchemy.sql import Select, Subquery

from voxint.adjudication.resolver import (
    SplitReview,
    review_needed_label_count,
    split_run_review_counts,
)
from voxint.adjudication.review_scope import counts_toward_review, is_current_run
from voxint.api.presentation import format_total_duration
from voxint.db.models import (
    MediaFolder,
    MediaItem,
    MediaSourceMetadata,
    PipelineRun,
    Project,
)
from voxint.speakers.matching import MatchingGates


class InvalidMediaCursorError(ValueError):
    """A media pagination token cannot be decoded."""


@dataclass(frozen=True)
class MediaCursor:
    sort_key: str
    sort_value: str
    created_at: datetime
    item_id: uuid.UUID

    def encode(self) -> str:
        raw = f"{self.sort_key}|{self.sort_value}|{self.created_at.isoformat()}|{self.item_id}"
        return base64.urlsafe_b64encode(raw.encode()).decode()

    @classmethod
    def decode(cls, token: str) -> MediaCursor:
        try:
            raw = base64.urlsafe_b64decode(token.encode()).decode()
            # Split from the right: timestamp and UUID never contain "|", but
            # the sort_value (a title under name sort) can.
            head, sep1, raw_id = raw.rpartition("|")
            if not sep1:
                raise InvalidMediaCursorError(f"wrong field count in cursor {token!r}")
            head, sep2, raw_ts = head.rpartition("|")
            if not sep2:
                raise InvalidMediaCursorError(f"wrong field count in cursor {token!r}")
            sort_key, sep3, sort_value = head.partition("|")
            if not sep3:
                raise InvalidMediaCursorError(f"wrong field count in cursor {token!r}")
            if sort_key not in _SORT_KEYS:
                raise InvalidMediaCursorError(f"unknown sort key in cursor {token!r}")
            if sort_key in ("duration", "size") and sort_value != "__null__":
                try:
                    parsed_num = float(sort_value) if sort_key == "duration" else int(sort_value)
                except ValueError as exc:
                    raise InvalidMediaCursorError(
                        f"bad numeric value in cursor {token!r}"
                    ) from exc
                if sort_key == "duration" and not math.isfinite(parsed_num):
                    raise InvalidMediaCursorError(
                        f"non-finite duration in cursor {token!r}"
                    )
            created_at = datetime.fromisoformat(raw_ts)
            if created_at.tzinfo is None:
                raise InvalidMediaCursorError(f"cursor timestamp not tz-aware: {token!r}")
            parsed_id = uuid.UUID(raw_id)
        except Exception as exc:
            if isinstance(exc, InvalidMediaCursorError):
                raise
            raise InvalidMediaCursorError(f"unparseable cursor {token!r}") from exc
        return cls(sort_key, sort_value, created_at, parsed_id)


@dataclass(frozen=True)
class MediaLibraryRow:
    """One media file in the library, with its folder and latest-run status.

    ``source_title`` follows the run-listing display precedence's metadata leg
    (the acquisition-metadata title, ``None`` for uploads/pre-#36 media); the
    template falls back to a cleaned filename via ``friendly_media_label``.
    ``folder_path``/``project_name`` are the file's settings folder and that
    folder's project, or ``None`` for uploads/URLs/unmatched media; ``folder_path``
    is the folder whose settings apply, which may differ from where the bytes sit
    (ADR 0002 addendum). ``media_folder_id``/``project_id`` back the bulk-assign and
    grouping controls. The ``latest_run_*`` fields are ``None`` when the file has no
    run in the current view (no non-archived run by default; no archived run in the
    ``archived`` view, where such files are omitted entirely).
    """

    id: uuid.UUID
    source_path: str
    current_path: str | None
    source_title: str | None
    media_folder_id: uuid.UUID | None
    folder_path: str | None
    project_id: uuid.UUID | None
    project_name: str | None
    duration_seconds: float | None
    size_bytes: int | None
    added_at: datetime
    latest_run_id: uuid.UUID | None
    latest_run_status: str | None
    latest_run_at: datetime | None
    trashed_at: datetime | None
    unresolved_count: int = 0


@dataclass(frozen=True)
class FolderGroup:
    """A registered folder and its media items, with aggregate stats.

    Used by the R3 media overview to render expandable folder rows in the
    grid table. Review counts let the template pick the right chip.
    """

    folder_id: uuid.UUID
    folder_path: str
    project_name: str | None
    item_count: int
    total_duration_seconds: float
    failed_count: int
    running_count: int
    needs_review_count: int
    completed_count: int
    latest_date: datetime | None
    items: list[MediaLibraryRow]


@dataclass(frozen=True)
class MediaSummary:
    """Aggregate counts for the command-bar summary line."""

    folder_count: int
    file_count: int
    total_hours: str


@dataclass(frozen=True)
class MediaPage:
    items: list[MediaLibraryRow]
    next_cursor: MediaCursor | None
    total_count: int


def group_by_folder(
    rows: list[MediaLibraryRow],
    *,
    archived: bool = False,
) -> tuple[list[FolderGroup], list[MediaLibraryRow]]:
    """Group library rows by folder, computing per-folder aggregates.

    Returns ``(folder_groups, ungrouped)`` where ``ungrouped`` is media items
    with no settings folder. Folder groups are sorted by path (case-insensitive).

    A file is counted once: a newest run that failed counts as failed, and one
    queued or running counts as running, even when an earlier finished run
    still has voices to review (the row shows both chips). In the
    ``archived`` view the rows report archived runs, which never count toward
    review, so only a run paused for a ruling counts there.
    """
    by_folder: dict[uuid.UUID, list[MediaLibraryRow]] = {}
    ungrouped: list[MediaLibraryRow] = []
    for row in rows:
        if row.media_folder_id is not None:
            by_folder.setdefault(row.media_folder_id, []).append(row)
        else:
            ungrouped.append(row)

    groups: list[FolderGroup] = []
    for folder_id, items in by_folder.items():
        first = items[0]
        total_dur = sum(
            r.duration_seconds
            for r in items
            if r.duration_seconds is not None and math.isfinite(r.duration_seconds)
        )
        latest = max((r.added_at for r in items), default=None)
        groups.append(
            FolderGroup(
                folder_id=folder_id,
                folder_path=first.folder_path or "unknown",
                project_name=first.project_name,
                item_count=len(items),
                total_duration_seconds=total_dur,
                failed_count=sum(1 for r in items if r.latest_run_status == "failed"),
                running_count=sum(1 for r in items if r.latest_run_status in ("running", "queued")),
                # Same test as each row's chip: labels left on the current run
                # (or a run paused for a ruling). Counting only the paused state
                # left a folder of finished, unreviewed files "all reviewed".
                needs_review_count=sum(1 for r in items if _row_needs_review(r, archived)),
                completed_count=sum(1 for r in items if r.latest_run_status == "completed"),
                latest_date=latest,
                items=items,
            )
        )
    groups.sort(key=lambda g: g.folder_path.lower())
    return groups, ungrouped


def _row_needs_review(row: MediaLibraryRow, archived: bool) -> bool:
    if row.latest_run_status == "awaiting_adjudication":
        return True
    # Counted once: a newest run that failed, or one queued or running, puts
    # the file under that badge (failed_count / running_count) even when an
    # earlier finished run still has open voices (the row shows both chips).
    # Paused and cancelled runs have no badge of their own, so those files
    # still count as needing review.
    if archived or row.latest_run_status in ("failed", "running", "queued"):
        return False
    return row.unresolved_count > 0


def media_summary(
    folder_groups: list[FolderGroup],
    ungrouped: list[MediaLibraryRow],
) -> MediaSummary:
    """Compute the command-bar summary: folder count, file count, total hours."""
    folder_count = len(folder_groups)
    file_count = sum(g.item_count for g in folder_groups) + len(ungrouped)
    total_seconds = sum(g.total_duration_seconds for g in folder_groups) + sum(
        r.duration_seconds
        for r in ungrouped
        if r.duration_seconds is not None and math.isfinite(r.duration_seconds)
    )
    return MediaSummary(
        folder_count=folder_count,
        file_count=file_count,
        total_hours=format_total_duration(total_seconds),
    )


@dataclass(frozen=True)
class FolderOption:
    """One registered folder for the upload/assign settings-folder picker.

    ``project_name`` labels the folder by the project it joins (``None`` for a
    folder in no project). The picker sets a settings SCOPE, not a project
    membership, so it renders whether or not the projects area is enabled; the
    templates show the project label only while that area is on (#682).
    """

    id: uuid.UUID
    path: str
    project_name: str | None
    project_archived: bool = False


def folder_options(session: Session) -> list[FolderOption]:
    """Registered folders for the picker, path-sorted, each labelled by project."""
    stmt = (
        sa_select(
            MediaFolder.id,
            MediaFolder.path,
            Project.name.label("project_name"),
            Project.archived_at.label("project_archived_at"),
        )
        .outerjoin(Project, Project.id == MediaFolder.project_id)
        .order_by(func.lower(MediaFolder.path))
    )
    return [
        FolderOption(
            id=row.id,
            path=row.path,
            project_name=row.project_name,
            project_archived=row.project_archived_at is not None,
        )
        for row in session.execute(stmt)
    ]


# Allowlisted sort keys -> the ORDER BY columns. A ?sort= outside this map
# degrades to the default rather than 422-ing (the Home ?window= convention),
# so a bookmarked or hand-typed value never breaks the page. Every ordering
# ends with (created_at desc, id desc) as a stable, deterministic tiebreak, so
# two loads over unchanged data render identically. NULLS LAST keeps files with
# no duration/size (still-acquiring, uploads) from crowding the top.
name_key = func.lower(func.coalesce(MediaSourceMetadata.title, MediaItem.source_path))
_SORTS: Final[dict[str, tuple[Any, ...]]] = {
    "added": (MediaItem.created_at.desc(), MediaItem.id.desc()),
    "name": (
        name_key,
        MediaItem.created_at.desc(),
        MediaItem.id.desc(),
    ),
    "duration": (
        MediaItem.duration_seconds.desc().nulls_last(),
        MediaItem.created_at.desc(),
        MediaItem.id.desc(),
    ),
    "size": (
        MediaItem.size_bytes.desc().nulls_last(),
        MediaItem.created_at.desc(),
        MediaItem.id.desc(),
    ),
}
_SORT_KEYS: Final[frozenset[str]] = frozenset(_SORTS)
DEFAULT_SORT: Final[str] = "added"
SORT_LABELS: Final[tuple[tuple[str, str], ...]] = (
    ("added", "Newest"),
    ("name", "Name"),
    ("duration", "Longest"),
    ("size", "Largest"),
)

# Status filter keys — the allowlist. The WHERE clause is built in
# _media_base_stmt() because "needs_review" and "reviewed" depend on
# review_needed_label_count (a correlated subquery), not just run status.
_STATUS_FILTER_KEYS: Final[frozenset[str]] = frozenset({"needs_review", "failed", "reviewed"})
STATUS_LABELS: Final[tuple[tuple[str, str], ...]] = (
    ("", "All"),
    ("needs_review", "Needs review"),
    ("failed", "Failed"),
    ("reviewed", "Reviewed"),
)


def sort_is_known(sort: str | None) -> TypeGuard[str]:
    return sort in _SORTS


def status_is_known(status: str | None) -> bool:
    return status is not None and status in _STATUS_FILTER_KEYS


def _escape_like(term: str) -> str:
    """Escape ``%``, ``_``, and ``\\`` for use in ILIKE patterns."""
    return term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _media_base_stmt(
    *,
    sort: str = DEFAULT_SORT,
    archived: bool = False,
    trashed: bool = False,
    search: str | None = None,
    status: str | None = None,
    gates: MatchingGates,
) -> tuple[Select[*tuple[Any, ...]], Subquery, tuple[Any, ...], _ReviewCheck | None]:
    """Build the filtered library query without ordering or pagination.

    Its review count, and the status filter that reads it, wait for the split
    runs the query can reach (:func:`_with_review`): the count comes back as
    the last item, None when the filter reads none. ``review_run_id`` is the
    run the count is for."""
    order_by = _SORTS.get(sort, _SORTS[DEFAULT_SORT])

    # Latest run per media item within the chosen view (non-archived by default,
    # archived-only in the archived view), picked with a window rather than a
    # correlated per-row subquery for each item.
    run_view = (
        PipelineRun.archived_at.is_not(None) if archived else PipelineRun.archived_at.is_(None)
    )
    ranked = (
        sa_select(
            PipelineRun.media_item_id.label("media_item_id"),
            PipelineRun.id.label("run_id"),
            PipelineRun.status.label("status"),
            PipelineRun.created_at.label("run_created_at"),
            func.row_number()
            .over(
                partition_by=PipelineRun.media_item_id,
                order_by=(PipelineRun.created_at.desc(), PipelineRun.id.desc()),
            )
            .label("rn"),
        )
        .where(run_view)
        .subquery()
    )
    latest = sa_select(ranked).where(ranked.c.rn == 1).subquery()

    stmt = sa_select(
        MediaItem.id,
        MediaItem.source_path,
        MediaItem.current_path,
        MediaItem.media_folder_id,
        MediaItem.duration_seconds,
        MediaItem.size_bytes,
        MediaItem.created_at,
        MediaItem.trashed_at,
        MediaSourceMetadata.title.label("source_title"),
        MediaFolder.path.label("folder_path"),
        Project.id.label("project_id"),
        Project.name.label("project_name"),
        name_key.label("name_key"),
        latest.c.run_id,
        latest.c.status,
        latest.c.run_created_at,
        PipelineRun.id.label("review_run_id"),
    )
    # Outer: most media has no metadata snapshot (uploads, pre-#36 runs), sits under
    # no settings folder, or belongs to a folder with no project.
    stmt = (
        stmt.outerjoin(MediaSourceMetadata, MediaSourceMetadata.media_item_id == MediaItem.id)
        .outerjoin(MediaFolder, MediaFolder.id == MediaItem.media_folder_id)
        .outerjoin(Project, Project.id == MediaFolder.project_id)
    )
    if archived:
        # Archived view: only items that actually have an archived run — an INNER
        # join drops never-run and only-live media, which have nothing to unarchive.
        stmt = stmt.join(latest, latest.c.media_item_id == MediaItem.id)
    else:
        stmt = stmt.outerjoin(latest, latest.c.media_item_id == MediaItem.id)
    if archived:
        # The archived view reports the archived run it lists.
        stmt = stmt.outerjoin(PipelineRun, PipelineRun.id == latest.c.run_id)
    else:
        # Review counts come from the media item's CURRENT run (the shared rule,
        # review_scope): its newest completed, non-archived run. That is usually
        # the latest run shown, but a newer run still processing or one that
        # failed leaves the previous transcript as the one to review.
        stmt = stmt.outerjoin(
            PipelineRun,
            and_(
                PipelineRun.media_item_id == MediaItem.id,
                is_current_run(PipelineRun),
            ),
        )
    if trashed:
        item_view = (
            MediaItem.trashed_at.is_not(None),
            MediaItem.purged_at.is_(None),
        )
    else:
        item_view = (
            MediaItem.trashed_at.is_(None),
            MediaItem.purged_at.is_(None),
        )
    stmt = stmt.where(*item_view)

    if search and search.strip():
        pattern = f"%{_escape_like(search.strip())}%"
        stmt = stmt.where(
            or_(
                MediaItem.source_path.ilike(pattern, escape="\\"),
                MediaSourceMetadata.title.ilike(pattern, escape="\\"),
                MediaFolder.path.ilike(pattern, escape="\\"),
            )
        )

    review_check: _ReviewCheck | None = None
    if status and status in _STATUS_FILTER_KEYS:
        if status == "needs_review":
            # awaiting_adjudication OR a current run that counts toward review
            # with labels left to rule on: the same rule as Home and Runs.
            def review_check(split: SplitReview) -> ColumnElement[bool]:
                return or_(
                    latest.c.status == "awaiting_adjudication",
                    and_(_unresolved(gates, split) > 0, counts_toward_review(PipelineRun)),
                )

        elif status == "failed":
            stmt = stmt.where(latest.c.status == "failed")
        elif status == "reviewed":
            # completed AND no unresolved labels left.
            def review_check(split: SplitReview) -> ColumnElement[bool]:
                return and_(latest.c.status == "completed", _unresolved(gates, split) == 0)

    return stmt, latest, order_by, review_check


_ReviewCheck: TypeAlias = Callable[[SplitReview], ColumnElement[bool]]


def _unresolved(gates: MatchingGates, split: SplitReview) -> ColumnElement[int]:
    # Correlated via PipelineRun (joined in _media_base_stmt), NOT
    # latest.c.run_id or an alias: _label_unresolved's .correlate(PipelineRun,
    # DiarizationTurn) would re-add the subquery or alias into each nested
    # EXISTS.
    return func.coalesce(review_needed_label_count(PipelineRun.id, gates, split), 0)


def _with_review(
    session: Session,
    stmt: Select[*tuple[Any, ...]],
    gates: MatchingGates,
    review_check: _ReviewCheck | None,
) -> Select[*tuple[Any, ...]]:
    """``stmt`` with its review count and status filter. Runs with a split
    line have their counts decided in Python (#935): only those ``stmt`` can
    show, or, under a review status filter, every one the other filters leave
    for it to decide."""
    shown = (stmt.order_by(None).limit(None) if review_check else stmt).subquery()
    split = split_run_review_counts(session, gates, sa_select(shown.c.review_run_id))
    stmt = stmt.add_columns(_unresolved(gates, split).label("unresolved_count"))
    return stmt if review_check is None else stmt.where(review_check(split))


def media_library(
    session: Session,
    *,
    sort: str = DEFAULT_SORT,
    limit: int,
    archived: bool = False,
    trashed: bool = False,
    search: str | None = None,
    status: str | None = None,
    gates: MatchingGates,
    cursor: MediaCursor | None = None,
) -> MediaPage:
    """Return a bounded keyset page and the count of all matching media items.

    Unknown sorts fall back to newest first. A cursor for another sort is
    ignored. Archived views require an archived run; trashed views include
    only non-purged trashed items. Counts use the same filters as the page.
    """
    if limit < 1:
        raise ValueError("media page limit must be positive")
    sort = sort if sort in _SORT_KEYS else DEFAULT_SORT
    stmt, _latest, order_by, review_check = _media_base_stmt(
        sort=sort,
        archived=archived,
        trashed=trashed,
        search=search,
        status=status,
        gates=gates,
    )
    if cursor is not None and cursor.sort_key == sort:
        older = or_(
            MediaItem.created_at < cursor.created_at,
            and_(MediaItem.created_at == cursor.created_at, MediaItem.id < cursor.item_id),
        )
        if sort == "added":
            stmt = stmt.where(older)
        elif sort == "name":
            stmt = stmt.where(
                or_(
                    name_key > cursor.sort_value,
                    and_(name_key == cursor.sort_value, older),
                )
            )
        else:
            col = MediaItem.duration_seconds if sort == "duration" else MediaItem.size_bytes
            if cursor.sort_value == "__null__":
                stmt = stmt.where(col.is_(None), older)
            else:
                cursor_val = (
                    float(cursor.sort_value) if sort == "duration" else int(cursor.sort_value)
                )
                stmt = stmt.where(
                    or_(
                        col < cursor_val,
                        and_(col == cursor_val, older),
                        col.is_(None),
                    )
                )
    stmt = _with_review(session, stmt.order_by(*order_by).limit(limit + 1), gates, review_check)

    rows: list[MediaLibraryRow] = []
    name_keys: list[str] = []
    for row in session.execute(stmt):
        rows.append(
            MediaLibraryRow(
                id=row.id,
                source_path=row.source_path,
                current_path=row.current_path,
                source_title=row.source_title,
                media_folder_id=row.media_folder_id,
                folder_path=row.folder_path,
                project_id=row.project_id,
                project_name=row.project_name,
                duration_seconds=row.duration_seconds,
                size_bytes=row.size_bytes,
                added_at=row.created_at.astimezone(UTC),
                latest_run_id=row.run_id,
                latest_run_status=row.status,
                latest_run_at=(
                    row.run_created_at.astimezone(UTC) if row.run_created_at is not None else None
                ),
                trashed_at=(row.trashed_at.astimezone(UTC) if row.trashed_at is not None else None),
                unresolved_count=row.unresolved_count,
            )
        )
        name_keys.append(row.name_key)
    has_more = len(rows) > limit
    rows = rows[:limit]
    name_keys = name_keys[:limit]
    next_cursor = None
    if has_more:
        last = rows[-1]
        if sort == "added":
            sort_value = last.added_at.isoformat()
        elif sort == "name":
            sort_value = name_keys[-1]
        elif sort == "duration":
            sort_value = (
                str(last.duration_seconds) if last.duration_seconds is not None else "__null__"
            )
        else:
            sort_value = str(last.size_bytes) if last.size_bytes is not None else "__null__"
        next_cursor = MediaCursor(sort, sort_value, last.added_at, last.id)
    total_count = media_library_count(
        session,
        sort=sort,
        archived=archived,
        trashed=trashed,
        search=search,
        status=status,
        gates=gates,
    )
    return MediaPage(items=rows, next_cursor=next_cursor, total_count=total_count)


@dataclass(frozen=True)
class MediaLabelRow:
    """The fields :func:`~voxint.api.presentation.disambiguated_media_labels`
    compares, for one recording anywhere in the library (#872)."""

    id: uuid.UUID
    source_title: str | None
    source_path: str
    added_at: datetime
    folder_path: str | None


def media_label_rows(session: Session, *, trashed: bool = False) -> list[MediaLabelRow]:
    """Every recording in the list the operator is browsing: the Trash, or the
    library (whose archived view lists the same recordings), unfiltered and
    unpaginated, so a same-named recording on another page or outside a search
    still counts (#872). One narrow query: the name fields, the time added and
    the settings folder, no run or review joins."""
    stmt = (
        sa_select(
            MediaItem.id,
            MediaSourceMetadata.title,
            MediaItem.source_path,
            MediaItem.created_at,
            MediaFolder.path,
        )
        .outerjoin(MediaSourceMetadata, MediaSourceMetadata.media_item_id == MediaItem.id)
        .outerjoin(MediaFolder, MediaFolder.id == MediaItem.media_folder_id)
        .where(
            MediaItem.trashed_at.is_not(None) if trashed else MediaItem.trashed_at.is_(None),
            MediaItem.purged_at.is_(None),
        )
    )
    return [
        MediaLabelRow(
            id=row_id,
            source_title=title,
            source_path=source_path,
            added_at=created_at,
            folder_path=folder_path,
        )
        for row_id, title, source_path, created_at, folder_path in session.execute(stmt)
    ]


def media_library_count(
    session: Session,
    *,
    sort: str = DEFAULT_SORT,
    archived: bool = False,
    trashed: bool = False,
    search: str | None = None,
    status: str | None = None,
    gates: MatchingGates,
) -> int:
    """Count the filtered library independently of page size and cursor."""
    stmt, _latest, _order_by, review_check = _media_base_stmt(
        sort=sort,
        archived=archived,
        trashed=trashed,
        search=search,
        status=status,
        gates=gates,
    )
    if review_check is not None:
        # Only a review status filter reads the counts; a count without one
        # needs none of them.
        stmt = _with_review(session, stmt, gates, review_check)
    count_stmt = sa_select(func.count()).select_from(stmt.subquery())
    return session.execute(count_stmt).scalar_one()


def media_url(
    *,
    sort: str = DEFAULT_SORT,
    view: str = "table",
    archived: bool = False,
    trashed: bool = False,
    search: str = "",
    status: str = "",
    cursor: MediaCursor | None = None,
    open_folder: str = "",
) -> str:
    """Build a library URL preserving filters and an optional page cursor."""
    params: dict[str, str] = {"sort": sort, "view": view}
    if archived:
        params["archived"] = "1"
    if trashed:
        params["trashed"] = "1"
    if search:
        params["q"] = search
    if status:
        params["status"] = status
    if open_folder:
        params["open"] = open_folder
    if cursor is not None:
        params["cursor"] = cursor.encode()
    return f"/media?{urlencode(params)}"
