"""The split and clean-up refusals, in the console's words (#880)."""

import pytest

from voxint.adjudication import splits, turns

_SPLIT = [
    splits.UNSPLITTABLE_NO_TIMINGS,
    splits.UNSPLITTABLE_ONE_WORD,
    splits.UNSPLITTABLE_CORRECTED,
    splits.UNSPLITTABLE_MISALIGNED,
    splits.UNSPLITTABLE_REWORDED,
]
_MARK = [
    turns.UNMARKABLE_NO_TIMINGS,
    turns.UNMARKABLE_EDITED,
    turns.UNMARKABLE_CORRECTED,
    turns.UNMARKABLE_MISALIGNED,
    turns.UNMARKABLE_REWORDED,
    turns.UNMARKABLE_PIECE,
]


@pytest.mark.parametrize("reason", _SPLIT + _MARK)
def test_every_refusal_is_plain_and_says_what_you_can_still_do(reason: str) -> None:
    assert "You can still" in reason
    for jargon in ("domain", "segment", "aligned", "enhanced", "\u2014"):
        assert jargon not in reason


@pytest.mark.parametrize("reason", [r for r in _SPLIT + _MARK if r != turns.UNMARKABLE_EDITED])
def test_only_the_edit_refusal_names_the_operator(reason: str) -> None:
    assert "You changed" not in reason
