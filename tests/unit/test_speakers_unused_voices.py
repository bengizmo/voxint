"""Unused placeholder voices on the speakers overview (UX audit P12)."""

from __future__ import annotations

import uuid
from dataclasses import replace
from datetime import UTC, datetime

import pytest

from voxint.api.speakers_query import (
    OverviewRow,
    SpeakersOverview,
    hide_unused_voices,
    is_placeholder_name,
    is_unused_voice,
)
from voxint.db.models import Speaker
from voxint.speakers.aggregate import SpeakerAppearance, empty_aggregate
from voxint.speakers.roster import RosterEntry
from voxint.speakers.tiers import TierSummary


def _row(
    name: str,
    *,
    files: int = 0,
    verified: bool = False,
    unnamed: bool | None = None,
    in_library: bool = True,
) -> OverviewRow:
    """``files`` recordings that attribute speech to the speaker; with
    ``in_library=False`` they are all in the trash (or benchmark ones).
    ``unnamed`` is the naming path's verdict; by default an auto-created voice
    no person renamed, so it follows the "Voice N" shape."""
    speaker = Speaker(id=uuid.uuid4(), display_name=name)
    appearances = tuple(
        SpeakerAppearance(
            media_id=uuid.uuid4(),
            run_id=uuid.uuid4(),
            media_created_at=datetime(2026, 11, 1, tzinfo=UTC),
            seconds=10.0,
            segments=1,
            human_assigned=verified,
            in_library=in_library,
        )
        for _ in range(files)
    )
    aggregate = replace(
        empty_aggregate(speaker.id),
        files=files,
        seconds=10.0 * files,
        verified=verified,
        appearances=appearances,
    )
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
        unnamed=is_placeholder_name(name) if unnamed is None else unnamed,
    )


@pytest.mark.parametrize(
    ("row", "unused"),
    [
        (_row("Voice 2"), True),
        (_row("Voice 12"), True),
        (_row("Voice 2", files=1), False),  # a recording still uses it
        (_row("Voice 2", verified=True), False),  # an operator confirmed it
        (_row("Dana Lopez"), False),  # renamed by the operator
        # Created by hand as "Voice 2", or renamed to it by a person: named by
        # the naming path's rule (#861), so not hidden.
        (_row("Voice 2", unnamed=False), False),
        (_row("Voice two"), False),
        (_row("Voice 2 (old)"), False),
        # Heard only on recordings in the trash: out of review, as on Home,
        # whoever created it.
        (_row("Voice 2", files=1, in_library=False), True),
        (_row("Voice 2", files=1, in_library=False, unnamed=False), True),
        # A confirmed or named speaker is never hidden for it.
        (_row("Voice 2", files=1, in_library=False, verified=True), False),
        (_row("Dana Lopez", files=1, in_library=False), False),
    ],
)
def test_is_unused_voice(row: OverviewRow, unused: bool) -> None:
    assert is_unused_voice(row) is unused


@pytest.mark.parametrize(
    ("name", "unnamed", "verified", "unused"),
    [
        ("Voice 2", False, False, True),  # a person's "Voice N", heard only in the trash
        ("Voice 2", True, False, True),
        ("Voice 2", False, True, False),  # confirmed: never hidden
        ("Dana Lopez", False, False, False),
    ],
)
def test_a_voice_heard_only_in_the_trash(
    name: str, unnamed: bool, verified: bool, unused: bool
) -> None:
    """#903: trashed recordings count nowhere (``files == 0``), so the rule
    reads ``hidden_files`` to tell "heard only in the trash" from "never heard"."""
    row = _row(name, unnamed=unnamed, verified=verified)
    row = replace(row, aggregate=replace(row.aggregate, hidden_files=1))
    assert is_unused_voice(row) is unused
    never_heard = _row(name, unnamed=unnamed, verified=verified)
    assert is_unused_voice(never_heard) is (unnamed and not verified and name == "Voice 2")


def test_hide_unused_voices_keeps_order_and_counts() -> None:
    rows = (_row("Voice 1", files=2), _row("Voice 2"), _row("Dana Lopez"), _row("Voice 3"))
    overview = SpeakersOverview(
        rows=rows, inactive=(), runs_scanned=1, verified_count=0, total_seconds=0.0
    )
    kept, hidden = hide_unused_voices(overview)
    assert hidden == 2
    assert kept.rows == (rows[0], rows[2])
    assert overview.rows == rows  # the input is not mutated


def test_hide_unused_voices_recounts_the_groups_from_the_kept_rows() -> None:
    """Section headings count their own cards (UX audit B1), so hiding a voice
    removes it from its group. A duplicate pair can still name it, marked
    through hidden_voice_ids."""
    used, unused, named = _row("Voice 1", files=2), _row("Voice 2"), _row("Dana Lopez")
    overview = SpeakersOverview(
        rows=(used, unused, named),
        inactive=(),
        runs_scanned=1,
        verified_count=0,
        total_seconds=0.0,
        unnamed=(used, unused),
        named_unconfirmed=(named,),
        unverified_active=(used,),
        unverified_active_total=1,
    )
    kept, hidden = hide_unused_voices(overview)
    assert hidden == 1
    assert kept.rows == (used, named)
    assert kept.unnamed == (used,)
    assert kept.named_unconfirmed == (named,)
    # The strip's #159 nudge never counted the unused voice; its total stays.
    assert kept.unverified_active == (used,)
    assert kept.unverified_active_total == 1
    assert kept.hidden_voice_ids == frozenset({unused.entry.speaker.id})


@pytest.mark.parametrize(
    ("row", "group"),
    [
        (_row("Voice 1", files=1), "unnamed"),
        # A "Voice N" a person chose (created by hand or renamed to it) is
        # named, as in the editor (#861).
        (_row("Voice 7", files=0, unnamed=False), "named"),
        (_row("Voice 7", files=1, unnamed=False), "named"),
        # A named but unverified voice (the tutorial's seeded speaker, or one a
        # person typed) is not "unnamed".
        (_row("Jordan Rivera (Tutorial)", files=1), "named"),
        (_row("Dana Lopez", files=0, unnamed=False), "named"),
        (_row("Dana Lopez", files=1, verified=True), None),
        (_row("Voice 3", files=1, verified=True), None),
    ],
)
def test_unverified_rows_split_by_whether_they_have_a_name(
    row: OverviewRow, group: str | None
) -> None:
    overview = SpeakersOverview(
        rows=(row,), inactive=(), runs_scanned=1, verified_count=0, total_seconds=0.0
    )
    kept, _ = hide_unused_voices(overview)
    assert (row in kept.unnamed) is (group == "unnamed")
    assert (row in kept.named_unconfirmed) is (group == "named")
