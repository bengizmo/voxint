"""Unused placeholder voices on the speakers overview (UX audit P12)."""

from __future__ import annotations

import uuid
from dataclasses import replace

import pytest

from voxint.api.speakers_query import (
    OverviewRow,
    SpeakersOverview,
    hide_unused_voices,
    is_unused_voice,
)
from voxint.db.models import Speaker
from voxint.speakers.aggregate import empty_aggregate
from voxint.speakers.roster import RosterEntry
from voxint.speakers.tiers import TierSummary


def _row(
    name: str, *, files: int = 0, verified: bool = False, auto_created: bool = True
) -> OverviewRow:
    speaker = Speaker(id=uuid.uuid4(), display_name=name)
    aggregate = replace(empty_aggregate(speaker.id), files=files, verified=verified)
    return OverviewRow(
        entry=RosterEntry(
            speaker=speaker,
            embeddings=(),
            assignment_count=0,
            last_seen_at=None,
            merged_into_name=None,
        ),
        aggregate=aggregate,
        tier=TierSummary(tier=None, strong=0, moderate=0, weak=0, unavailable=0, evidence=()),
        auto_created=auto_created,
    )


@pytest.mark.parametrize(
    ("row", "unused"),
    [
        (_row("Voice 2"), True),
        (_row("Voice 12"), True),
        (_row("Voice 2", files=1), False),  # a recording still uses it
        (_row("Voice 2", verified=True), False),  # an operator confirmed it
        (_row("Dana Lopez"), False),  # renamed by the operator
        # Created by hand and named "Voice 2" by the operator: not a placeholder.
        (_row("Voice 2", auto_created=False), False),
        (_row("Voice two"), False),
        (_row("Voice 2 (old)"), False),
    ],
)
def test_is_unused_voice(row: OverviewRow, unused: bool) -> None:
    assert is_unused_voice(row) is unused


def test_hide_unused_voices_keeps_order_and_counts() -> None:
    rows = (_row("Voice 1", files=2), _row("Voice 2"), _row("Dana Lopez"), _row("Voice 3"))
    overview = SpeakersOverview(
        rows=rows, inactive=(), runs_scanned=1, verified_count=0, total_seconds=0.0
    )
    kept, hidden = hide_unused_voices(overview)
    assert hidden == 2
    assert kept.rows == (rows[0], rows[2])
    assert overview.rows == rows  # the input is not mutated


def test_hide_unused_voices_leaves_the_unnamed_reminder_total_alone() -> None:
    """The "waiting for a name" total counts voices heard on a current run; an
    unused voice has none, so it was never in the total and hiding it must not
    lower it (a lowered total read "0 voices" beside a non-empty list). A
    duplicate pair can still name it, marked through hidden_voice_ids."""
    used, unused = _row("Voice 1", files=2), _row("Voice 2")
    overview = SpeakersOverview(
        rows=(used, unused),
        inactive=(),
        runs_scanned=1,
        verified_count=0,
        total_seconds=0.0,
        unverified_active=(used,),
        unverified_active_total=1,
    )
    kept, hidden = hide_unused_voices(overview)
    assert hidden == 1
    assert kept.rows == (used,)
    assert kept.unverified_active == (used,)
    assert kept.unverified_active_total == 1
    assert kept.hidden_voice_ids == frozenset({unused.entry.speaker.id})
