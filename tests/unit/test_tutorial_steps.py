"""The guided-tutorial step model (pure domain, no DB/FastAPI).

Covers the lenient parser (unknown/blank → no banner, never a 422), the
step→page binding (REVIEW/ADJUDICATE/CHECK_WORDS/EXPORT all map to EDITOR
after #158), and the 1-of-5 walkthrough numbering that excludes the terminal
DONE step.
"""

import pytest

from voxint.tutorial.steps import (
    FIRST_STEP,
    REVIEW_CLAIM_NOTE_MULTI_USER,
    STEP_COPY,
    STEP_PAGE,
    WALKTHROUGH_STEPS,
    WALKTHROUGH_TOTAL,
    TutorialPage,
    TutorialStep,
    parse_tutorial_step,
    walkthrough_number,
)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("record", TutorialStep.RUN),
        ("review", TutorialStep.REVIEW),
        ("adjudicate", TutorialStep.ADJUDICATE),
        ("check_words", TutorialStep.CHECK_WORDS),
        ("export", TutorialStep.EXPORT),
        ("done", TutorialStep.DONE),
    ],
)
def test_parse_valid_steps(raw: str, expected: TutorialStep) -> None:
    assert parse_tutorial_step(raw) is expected


# "run" is the retired pre-#833 first-step token: it must not parse to the last
# step (the run page redirects it to the tour's start instead).
@pytest.mark.parametrize("raw", [None, "", "bogus", "RUN", "adjudicate ", "0", "run"])
def test_parse_absent_or_unknown_is_none(raw: str | None) -> None:
    # A stray/typo'd/absent value is a quiet no-banner, never an exception — the
    # tutorial is a navigational overlay that must not break the underlying page.
    assert parse_tutorial_step(raw) is None


def test_step_page_binds_every_step() -> None:
    # Every step must have a page (the resolver indexes STEP_PAGE unconditionally).
    assert set(STEP_PAGE) == set(TutorialStep)


def test_review_adjudicate_check_words_export_all_editor() -> None:
    assert STEP_PAGE[TutorialStep.REVIEW] is TutorialPage.EDITOR
    assert STEP_PAGE[TutorialStep.ADJUDICATE] is TutorialPage.EDITOR
    assert STEP_PAGE[TutorialStep.CHECK_WORDS] is TutorialPage.EDITOR
    assert STEP_PAGE[TutorialStep.EXPORT] is TutorialPage.EDITOR


def test_run_and_done_pages() -> None:
    assert STEP_PAGE[TutorialStep.RUN] is TutorialPage.RUN_DETAIL
    # #893: finishing the tour lands on Home, not Settings.
    assert STEP_PAGE[TutorialStep.DONE] is TutorialPage.HOME


def test_walkthrough_numbering() -> None:
    # The tour starts in the editor; the run page is the last numbered step.
    assert walkthrough_number(TutorialStep.REVIEW) == 1
    assert walkthrough_number(TutorialStep.ADJUDICATE) == 2
    assert walkthrough_number(TutorialStep.CHECK_WORDS) == 3
    assert walkthrough_number(TutorialStep.EXPORT) == 4
    assert walkthrough_number(TutorialStep.RUN) == 5
    # DONE is terminal — not one of the five numbered steps.
    assert walkthrough_number(TutorialStep.DONE) is None


def test_walkthrough_total_and_order() -> None:
    assert WALKTHROUGH_TOTAL == 5
    assert WALKTHROUGH_STEPS == (
        TutorialStep.REVIEW,
        TutorialStep.ADJUDICATE,
        TutorialStep.CHECK_WORDS,
        TutorialStep.EXPORT,
        TutorialStep.RUN,
    )
    assert TutorialStep.DONE not in WALKTHROUGH_STEPS


def test_first_step_is_in_the_editor() -> None:
    # P4: a new operator must land on the review loop, not the run admin page.
    assert FIRST_STEP is TutorialStep.REVIEW
    assert STEP_PAGE[FIRST_STEP] is TutorialPage.EDITOR


def test_every_step_has_nonempty_copy() -> None:
    for step in TutorialStep:
        copy = STEP_COPY[step]
        assert copy.title.strip()
        assert copy.body.strip()


def test_check_words_says_split_and_clean_up_need_real_word_timings() -> None:
    """#833: the sample clip has no word timings, so the tour says plainly that
    Split and Clean up need a real transcription instead of leaving them broken."""
    body = STEP_COPY[TutorialStep.CHECK_WORDS].body
    assert "Split and Clean up need word timings from a real transcription" in body
    assert "own recordings" in body


def test_attribute_step_names_the_buttons_on_screen() -> None:
    """#880: step 2 teaches with the voice cards' own button names, not
    engineering words for them."""
    body = STEP_COPY[TutorialStep.ADJUDICATE].body
    for button in ("It's Priya", "Name this voice\u2026", "Not a person", "Can't tell"):
        assert button in body
    for jargon in ("grounded", "enroll", "excluded", "speaker rail"):
        assert jargon not in body


def test_done_copy_never_claims_a_full_run() -> None:
    assert "completed one full run" not in STEP_COPY[TutorialStep.DONE].body


def test_done_title_is_the_home_finish_line() -> None:
    """#893: the finish message on Home reads "You finished the tour.", no emoji."""
    assert STEP_COPY[TutorialStep.DONE].title == "You finished the tour."


def test_review_step_never_asks_a_solo_user_to_claim() -> None:
    """#893: a single operator's editor has already claimed the run, and there is
    nobody else, so step 1's shared copy mentions neither. The multi-user claim
    sentence is separate and talks about other people, who exist there."""
    body = STEP_COPY[TutorialStep.REVIEW].body
    assert "laim" not in body
    assert "anyone else" not in body
    assert "other people" in REVIEW_CLAIM_NOTE_MULTI_USER
