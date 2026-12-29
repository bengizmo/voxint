"""Per-speaker aggregates from effective resolution (issue #159).

The numbers on the speakers overview and profile pages — files, spoken
minutes, first/last seen, verified — computed by folding the structured
attribution seam (``adjudication.attribution.attributed_intervals``), never by
joining raw ``speaker_assignments`` (machine proposals are not attribution,
and ledger rows keep pre-merge ids).

Semantics:

- **Canonical run per media**: the newest completed, non-archived run per
  live (non-purged) media item (``created_at DESC, id DESC``), the shared pick
  in ``adjudication.review_scope``. Reprocessing a file never inflates its
  minutes; every aggregate counts a media item exactly once.
- **Shown recordings only** (#903): files, minutes, lines, first/last seen,
  the appearances list and the voice evidence leave out a recording in the
  trash, as every other list does (``review_scope.media_shown``); restoring
  it brings it back. Only ``verified`` (a person's confirmation is not undone
  by a trash) and ``hidden_files`` read the trashed ones. Benchmark
  recordings still count here; the ``review_*`` figures leave them out.
- **Coverage**: ALL canonical runs, exact lifetime stats — no sampling cap.
  Measured on maintainer hardware (commit-1 spike): ~12 statements and ~4.4 ms
  per run, 0.87 s for a 200-file library — acceptable for the single-operator
  scale this serves. If a much larger library ever misses budget, the fix is a
  request-scoped batch loader behind ``attributed_intervals``, not a cap (a
  newest-first cap cannot give a truthful ``first_seen``).
- **Attribution**: an interval counts for the speaker iff its WINNING ruling
  attributes them (human assign at any scope, or grounded cosine). ``verified``
  = at least one positive-duration interval whose winning ruling is a human
  assign — a label assignment fully displaced by narrower overrides verifies
  nobody, and a later exclude flips the badge off.
- **first/last seen** = min/max of ``media_items.created_at`` over the
  speaker's attributed files: when the material entered the archive (label it
  "file added" in UI copy — it is not when the speaker was recognized).
"""

import uuid
from dataclasses import dataclass
from datetime import datetime

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from voxint.adjudication.attribution import attributed_intervals
from voxint.adjudication.resolver import Resolution
from voxint.adjudication.review_scope import (
    RunKey,
    media_in_library,
    media_shown,
    pick_current_runs,
)
from voxint.db.models import MediaItem, PipelineRun, RunStatus
from voxint.speakers.roster import alias_ids, canonicalize, merge_map


@dataclass(frozen=True)
class SpeakerAppearance:
    """One media item a speaker is effectively attributed in (via its
    canonical run) — the profile page's associated-media row."""

    media_id: uuid.UUID
    run_id: uuid.UUID
    media_created_at: datetime
    seconds: float
    segments: int
    human_assigned: bool  # ≥1 surviving human-assign interval in this media
    auto_enrolled: bool = False
    # The media is in the library (not trashed or benchmark), so this
    # appearance counts toward review.
    in_library: bool = True
    # The media is shown (not in the trash). Hidden appearances never reach
    # ``SpeakerAggregate.appearances``; the flag exists for the fold.
    shown: bool = True


@dataclass(frozen=True)
class SpeakerAggregate:
    """Lifetime effective-resolution stats for one canonical speaker, over
    shown recordings (not in the trash, #903)."""

    speaker_id: uuid.UUID
    files: int
    seconds: float
    segments: int
    first_seen: datetime | None
    last_seen: datetime | None
    verified: bool
    appearances: tuple[SpeakerAppearance, ...]  # shown media only, newest first
    # The (run, raw label) pairs where a grounded-cosine attribution SURVIVED
    # (won ≥1 positive-duration interval) — the tier module's evidence keys
    # (issue #159): a fully overridden label contributes no voice evidence.
    grounded_keys: tuple[tuple[uuid.UUID, str], ...] = ()
    auto_enrolled: bool = False
    # Recordings in the trash that attribute speech to the speaker. They count
    # nowhere above; the unused-voice rule reads this so a voice heard only
    # there stays hidden as unused, not shown as never heard.
    hidden_files: int = 0

    # Review scope (UX audit B1): the same figures over library media only, so
    # the "waiting for a name" groups and strip agree with Home, which never
    # counts trashed or benchmark recordings. The lifetime numbers above keep
    # benchmark recordings.
    @property
    def review_appearances(self) -> tuple[SpeakerAppearance, ...]:
        return tuple(a for a in self.appearances if a.in_library)

    @property
    def review_files(self) -> int:
        return len(self.review_appearances)

    @property
    def review_seconds(self) -> float:
        return sum(a.seconds for a in self.review_appearances)

    @property
    def review_auto_enrolled(self) -> bool:
        return any(a.auto_enrolled for a in self.review_appearances)


@dataclass(frozen=True)
class AggregateResult:
    """All speakers' aggregates plus explicit coverage facts."""

    by_speaker: dict[uuid.UUID, SpeakerAggregate]
    runs_scanned: int


def _current_runs(
    session: Session, *, library_only: bool
) -> list[tuple[uuid.UUID, uuid.UUID, datetime, bool, bool]]:
    """(run_id, media_id, media_created_at, in_library, shown) for each media
    item's current run (:mod:`voxint.adjudication.review_scope`), newest media
    first. Purged media is always out; ``library_only`` also drops trashed and
    benchmark media. ``shown`` is :func:`~voxint.adjudication.review_scope.media_shown`."""
    stmt = (
        select(
            PipelineRun.id,
            PipelineRun.media_item_id,
            PipelineRun.status,
            PipelineRun.created_at,
            MediaItem.created_at.label("media_created_at"),
            media_in_library(MediaItem).label("in_library"),
            media_shown(MediaItem).label("shown"),
        )
        .join(MediaItem, MediaItem.id == PipelineRun.media_item_id)
        .where(
            PipelineRun.status == RunStatus.COMPLETED.value,
            PipelineRun.archived_at.is_(None),
            MediaItem.purged_at.is_(None),
        )
    )
    if library_only:
        stmt = stmt.where(media_in_library(MediaItem))
    rows = session.execute(stmt).all()
    current = pick_current_runs(
        RunKey(
            run_id=r.id,
            media_item_id=r.media_item_id,
            status=r.status,
            archived=False,
            created_at=r.created_at,
        )
        for r in rows
    )
    media = {
        r.media_item_id: (r.media_created_at, bool(r.in_library), bool(r.shown)) for r in rows
    }
    ordered = sorted(
        current.items(),
        key=lambda item: (media[item[0]][0], item[0]),
        reverse=True,
    )
    return [
        (run_id, media_id, *media[media_id]) for media_id, run_id in ordered
    ]


def canonical_runs(session: Session) -> list[tuple[uuid.UUID, uuid.UUID, datetime]]:
    """(run_id, media_id, media_created_at) for every live recording's current
    run (newest completed, non-archived; the shared pick in
    :mod:`voxint.adjudication.review_scope`), newest media first.

    "Live" means not purged. Trashed and benchmark recordings stay in, so
    callers that show anything filter trashed media themselves (insights and
    voice samples do). Review counts use :func:`review_runs` instead.
    """
    return [(r, m, at) for r, m, at, _, _ in _current_runs(session, library_only=False)]


def review_runs(session: Session) -> list[tuple[uuid.UUID, uuid.UUID, datetime]]:
    """The runs that count toward review: :func:`canonical_runs` restricted to
    library media (not trashed, purged or benchmark), exactly the set
    :func:`~voxint.adjudication.review_scope.counts_toward_review` selects."""
    return [(r, m, at) for r, m, at, _, _ in _current_runs(session, library_only=True)]


@dataclass
class _Tally:
    seconds: float = 0.0
    segments: int = 0
    human: bool = False
    auto_enrolled: bool = False


def aggregate_speakers(session: Session) -> AggregateResult:
    """Fold every canonical run's attributed intervals into per-speaker stats.

    Interval speaker ids come out of the resolver already canonical, so the
    fold groups by them directly; a merge performed after a run was resolved
    is still honored because canonicalization happens at read time.

    A run whose recording is in the trash is still folded (for ``verified``
    and ``hidden_files``) but adds nothing else (#903).
    """
    per_speaker: dict[uuid.UUID, list[SpeakerAppearance]] = {}
    grounded: dict[uuid.UUID, set[tuple[uuid.UUID, str]]] = {}
    runs = _current_runs(session, library_only=False)
    for run_id, media_id, media_created_at, in_library, shown in runs:
        tallies: dict[uuid.UUID, _Tally] = {}
        for interval in attributed_intervals(session, run_id):
            if interval.speaker_id is None:
                continue
            duration = interval.end_seconds - interval.start_seconds
            if duration <= 0:
                # A degenerate (empty or malformed) interval attributes
                # nothing and must not inflate the segment count or drag the
                # seconds total (#159 review).
                continue
            tally = tallies.setdefault(interval.speaker_id, _Tally())
            tally.seconds += duration
            tally.segments += 1
            if interval.resolution is Resolution.HUMAN_ASSIGN:
                tally.human = True
            elif interval.resolution is Resolution.AUTO_ENROLL:
                tally.auto_enrolled = True
            elif (
                interval.resolution is Resolution.GROUNDED_COSINE
                and interval.diarization_label is not None
                and shown
            ):
                grounded.setdefault(interval.speaker_id, set()).add(
                    (run_id, interval.diarization_label)
                )
        for speaker_id, tally in tallies.items():
            per_speaker.setdefault(speaker_id, []).append(
                SpeakerAppearance(
                    media_id=media_id,
                    run_id=run_id,
                    media_created_at=media_created_at,
                    seconds=tally.seconds,
                    segments=tally.segments,
                    human_assigned=tally.human,
                    auto_enrolled=tally.auto_enrolled,
                    in_library=in_library,
                    shown=shown,
                )
            )
    by_speaker = {
        speaker_id: _aggregate(speaker_id, appearances, grounded.get(speaker_id, set()))
        for speaker_id, appearances in per_speaker.items()
    }
    return AggregateResult(
        by_speaker=by_speaker, runs_scanned=sum(1 for *_, shown in runs if shown)
    )


def _aggregate(
    speaker_id: uuid.UUID,
    every: list[SpeakerAppearance],
    grounded: set[tuple[uuid.UUID, str]],
) -> SpeakerAggregate:
    """One speaker's figures over shown appearances; ``every`` adds the
    trashed ones, read only for ``verified`` and ``hidden_files``."""
    appearances = [a for a in every if a.shown]
    return SpeakerAggregate(
        speaker_id=speaker_id,
        files=len(appearances),
        seconds=sum(a.seconds for a in appearances),
        segments=sum(a.segments for a in appearances),
        first_seen=min((a.media_created_at for a in appearances), default=None),
        last_seen=max((a.media_created_at for a in appearances), default=None),
        verified=any(a.human_assigned for a in every),
        appearances=tuple(appearances),
        grounded_keys=tuple(sorted(grounded, key=str)),
        auto_enrolled=any(a.auto_enrolled for a in appearances),
        hidden_files=len(every) - len(appearances),
    )


def empty_aggregate(speaker_id: uuid.UUID) -> SpeakerAggregate:
    """The zero row for a roster speaker with no attributed intervals — the
    overview renders every active speaker, never silently drops one."""
    return SpeakerAggregate(
        speaker_id=speaker_id,
        files=0,
        seconds=0.0,
        segments=0,
        first_seen=None,
        last_seen=None,
        verified=False,
        appearances=(),
    )


def aggregate_for_speaker(session: Session, speaker_id: uuid.UUID) -> SpeakerAggregate:
    """One speaker's aggregate (profile page), canonicalized first.

    Runs the same full fold: the per-run resolver output is shared across all
    speakers, so a filtered walk would do the same work anyway — and the
    overview and profile can never disagree on a number.
    """
    canonical = canonicalize(speaker_id, merge_map(session))
    result = aggregate_speakers(session)
    return result.by_speaker.get(canonical) or empty_aggregate(canonical)


def enrollment_count(session: Session, speaker_id: uuid.UUID) -> int:
    """The speaker's enrolled voiceprints, across merge aliases."""
    from voxint.db.models import SpeakerEmbedding

    aliases = alias_ids(session, speaker_id)
    return int(
        session.execute(
            select(func.count())
            .select_from(SpeakerEmbedding)
            .where(SpeakerEmbedding.speaker_id.in_(aliases))
        ).scalar_one()
    )
