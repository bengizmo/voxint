"""The speaker page's "not enough data" insights note names the real limits."""

from types import SimpleNamespace

import pytest

from voxint.api.app import templates


def _render(files: int, segments: int) -> str:
    return templates.env.get_template("speakers/insights_fragment.html").render(
        speaker=SimpleNamespace(id="s1"),
        insights=None,
        insights_eligible=False,
        aggregate=SimpleNamespace(files=files, segments=segments),
        poll_remaining=0,
    )


@pytest.mark.parametrize(
    ("files", "segments", "standing"),
    [(2, 4, "So far: 2 recordings, 4 lines."), (1, 1, "So far: 1 recording, 1 line.")],
)
def test_ineligible_note_names_both_limits_and_where_the_speaker_stands(
    files: int, segments: int, standing: str
) -> None:
    # #935: a speaker in 2 recordings was told it "needs at least 2 recordings".
    html = _render(files, segments)
    assert "in at least 2 recordings and on at least 10 lines" in html
    assert standing in html
    assert "needs at least 2 recordings with substantial speech" not in html
