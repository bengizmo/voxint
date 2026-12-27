"""The tutorial finish message's voice summary (#880), without a database."""

import pytest

from voxint.tutorial.progress import TutorialVoiceSummary


@pytest.mark.parametrize(
    ("summary", "text"),
    [
        (
            TutorialVoiceSummary(total=3, decided=0, matched=1, open=2),
            "You have not decided on any of the 3 voices yet. Voxint matched 1 by itself."
            " 2 still need you, and you can finish the sample any time from Media.",
        ),
        (
            TutorialVoiceSummary(total=3, decided=1, matched=1, open=1),
            "You decided on 1 of the 3 voices. Voxint matched 1 by itself."
            " 1 still needs you, and you can finish the sample any time from Media.",
        ),
        (
            TutorialVoiceSummary(total=3, decided=3, matched=0, open=0),
            "You decided on 3 of the 3 voices. Every voice in the sample is settled.",
        ),
        (
            TutorialVoiceSummary(total=1, decided=0, matched=0, open=1),
            "You have not decided on any of the 1 voice yet."
            " 1 still needs you, and you can finish the sample any time from Media.",
        ),
    ],
)
def test_summary_text_says_what_was_done(summary: TutorialVoiceSummary, text: str) -> None:
    assert summary.text == text
