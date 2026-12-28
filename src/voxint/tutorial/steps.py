"""The guided-tutorial step model — the server-rendered ``?tutorial=<step>`` mode.

Slice 6 teaches Voxint by walking a first-run operator through ONE full
adjudication on the pre-seeded three-speaker sample (see :mod:`voxint.tutorial.seed`).
Rather than client-side coach-marks (brittle under htmx fragment swaps), each step
is a server-rendered banner injected above the body of an EXISTING console page.

This module is the pure-domain half: the step enum, its order, the step→page
binding, and a lenient parser. It imports no FastAPI/DB — the API layer
(``voxint.api.app``) resolves whether a request actually shows the real tutorial
run and builds the per-step next-links/tokens; here we only say which step maps to
which page and how it is worded.

A banner renders only when BOTH the ``?tutorial=<step>`` value parses AND the page
the request hit is the step's bound page. ``CHECK_WORDS`` and ``EXPORT`` share the
transcript page (``/review/{id}/transcript``), so a page identity — not the run id
alone — disambiguates them; the API layer additionally requires the route's run id
to be the configured ``tutorial_run_id`` before rendering anything.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class TutorialStep(StrEnum):
    """The guided-tutorial steps; the value is the ``?tutorial=`` query token."""

    # "record", not "run": before #833 P4 the tour STARTED on the run page at
    # ``?tutorial=run``. A bookmark or open tab with that old value must not land
    # on the last step (and its Finish), so the old token is retired and the run
    # page sends it to the tour's start instead (see LEGACY_START_TOKEN).
    RUN = "record"
    REVIEW = "review"
    ADJUDICATE = "adjudicate"
    CHECK_WORDS = "check_words"
    EXPORT = "export"
    DONE = "done"


# The five numbered walkthrough steps, in order ("step N of 5"). DONE is terminal
# (a completion message on the Home page), not a numbered walkthrough step,
# so it is deliberately excluded from the count. CHECK_WORDS (issue #117 Phase B)
# sits between attributing the voices and export, so the guided tour teaches the
# two-step review sequence — who is speaking, then check the words — end to end.
#
# The tour starts in the editor (REVIEW), where the review loop lives, and visits
# the run page (RUN) only last, as a plain-words "where the processing record
# lives" stop that also carries the Finish control. A first-time operator is
# never landed on the run page's management controls first; the run page also
# hides its Manage card while the RUN step's banner is showing.
WALKTHROUGH_STEPS: tuple[TutorialStep, ...] = (
    TutorialStep.REVIEW,
    TutorialStep.ADJUDICATE,
    TutorialStep.CHECK_WORDS,
    TutorialStep.EXPORT,
    TutorialStep.RUN,
)

# The pre-#833 first-step token on the run page. The run page redirects it to the
# tour's start while the tour is active, and otherwise ignores it.
LEGACY_START_TOKEN = "run"

# The step every entry point (Home card, Settings link, seed / replay / setup
# redirects) launches the tour on.
FIRST_STEP: TutorialStep = WALKTHROUGH_STEPS[0]


class TutorialPage(StrEnum):
    """Stable identifiers for the console pages a banner can render on.

    Each GET handler passes its own page id to the banner resolver; a step renders
    only on its bound page (:data:`STEP_PAGE`), so a ``?tutorial=adjudicate`` value
    on the run-detail page — or an ``?tutorial=export`` on the queue — shows nothing.
    """

    RUN_DETAIL = "run_detail"
    EDITOR = "editor"
    HOME = "home"


# Which page each step is allowed to render on. The media editor (#158) absorbs
# review, adjudication, word-checking, and export — four steps on one page,
# disambiguated by the ``?tutorial=`` query param. The banner resolver renders the
# step matching the param; the other three are invisible.
#
# DONE binds to HOME (#893: finishing lands on Home, not Settings), but Home
# renders its terminal completion message INLINE (it needs a "submit your own
# media" link the walkthrough banner has no place for), NOT through
# ``_tutorial_banner``. DONE's entry here is still load-bearing: it makes
# ``?tutorial=done`` on a run/editor page a clean page-mismatch (no banner)
# instead of a ``KeyError`` on this dict.
STEP_PAGE: dict[TutorialStep, TutorialPage] = {
    TutorialStep.RUN: TutorialPage.RUN_DETAIL,
    TutorialStep.REVIEW: TutorialPage.EDITOR,
    TutorialStep.ADJUDICATE: TutorialPage.EDITOR,
    TutorialStep.CHECK_WORDS: TutorialPage.EDITOR,
    TutorialStep.EXPORT: TutorialPage.EDITOR,
    TutorialStep.DONE: TutorialPage.HOME,
}


# Which FastAPI route renders each tutorial page (Console 2.0 P1, issue #152).
# The banner's "continue" links resolve their paths through this map (via
# ``app.url_path_for``) instead of hardcoding URLs, so remapping the tutorial is
# a one-line change here, not a link hunt through the API layer. Each name is
# pinned explicitly (``name=...``) on its GET route; the contract test
# ``tests/contracts/test_tutorial_route_map.py`` asserts every mapped name
# resolves to exactly one GET route on the built app.
PAGE_ROUTE_NAME: dict[TutorialPage, str] = {
    TutorialPage.RUN_DETAIL: "run_detail",
    TutorialPage.EDITOR: "media_detail",
    TutorialPage.HOME: "home",
}


@dataclass(frozen=True)
class StepCopy:
    """Clean-room banner wording for one step (no real brands/PII)."""

    title: str
    body: str


# Banner copy per step. Clean-room by construction: no real people, brands, or
# private hostnames — only the tutorial's own reserved sample voices, which the
# committed fixtures already name. The ADJUDICATE body points the operator at the
# evidence the labels fragment already renders (the grounded-vs-heard contrast)
# rather than re-explaining it here.
STEP_COPY: dict[TutorialStep, StepCopy] = {
    TutorialStep.REVIEW: StepCopy(
        title="Start in the editor",
        body=(
            "This is the editor, where you review a recording. The sample is about "
            "a minute long with three speakers, and Voxint has already written out "
            "what they say and split it by voice. Next you will name the voices."
        ),
    ),
    TutorialStep.ADJUDICATE: StepCopy(
        title="Name the three voices",
        body=(
            "Voxint matched the first voice to Jordan Rivera (Tutorial), a person it "
            "already knew. The other two are yours to decide: until you do, each has "
            "a card under Needs you. Voice 2 says \"I'm Priya\": choose It's Priya on its "
            "card to name it, or type Priya in Name this voice\u2026 if that button "
            "is not there. For Voice 3, choose Name this voice\u2026 and type "
            "a name, or choose Not a person for background noise, or Can't tell if "
            "you are not sure. Then continue to checking the words."
        ),
    ),
    TutorialStep.CHECK_WORDS: StepCopy(
        title="Check the words",
        body=(
            "Now read through the transcript and confirm the words are right. Verify "
            "each line, and fix any the transcriber got wrong. Your speaker "
            "attributions are already saved, so this step is recommended, not "
            "required. Split and Clean up need word timings from a real "
            "transcription, which this sample does not have, so try them on your "
            "own recordings. When you have been through the lines, continue to "
            "export."
        ),
    ),
    TutorialStep.EXPORT: StepCopy(
        title="Export the transcript",
        body=(
            "Use Export transcript to save a copy as a text file. The editor's "
            "Download transcript menu has the other formats. That is the whole "
            "review: name the voices, check the words, export. One short stop "
            "is left."
        ),
    ),
    TutorialStep.RUN: StepCopy(
        title="Where the processing record lives",
        body=(
            "Every recording also has a page like this one. It records how Voxint "
            "processed the recording: when each step ran and, under Technical "
            "details, which models it used. You will rarely need it for everyday "
            "review. Its controls for re-processing a recording or deleting its "
            "working files are hidden during the tour. Finish the tutorial when you "
            "are ready."
        ),
    ),
    TutorialStep.DONE: StepCopy(
        title="You finished the tour.",
        body=(
            "You have seen each step of a review: naming the voices, checking the "
            "words, and exporting. When you are ready, submit your own audio or "
            "video and do the same with real speakers."
        ),
    ),
}


# The REVIEW step's extra sentence when the console has several users (#893).
# There the editor does not claim the run by itself, so the banner offers a
# claim, and other people really can change the recording. A single operator's
# editor claims the run on load, so this sentence and the claim button would be
# untrue for them.
REVIEW_CLAIM_NOTE_MULTI_USER = (
    "Claim the recording first: claiming saves your changes and stops other people "
    "changing the recording while you work."
)


# The RUN step's body for a non-admin (a reviewer who reached the tour by claiming
# the tutorial run). Finishing posts to an admin-only route, and such a user keeps
# the run page's Manage card, so the admin body's claims would be untrue for them.
RUN_BODY_NON_ADMIN = (
    "Every recording also has a page like this one. It records how Voxint "
    "processed the recording: when each step ran and, under Technical details, "
    "which models it used. You will rarely need it for everyday review. That is "
    "the end of the tour. An admin can finish the tour for everyone."
)


def parse_tutorial_step(raw: str | None) -> TutorialStep | None:
    """Map a ``?tutorial=`` value to a :class:`TutorialStep`, or ``None``.

    Lenient on purpose: an absent, blank, or unknown value yields ``None`` (no
    banner) rather than a 422 — the tutorial is a navigational overlay, and a
    stray/typo'd query param must never break the underlying page.
    """
    if not raw:
        return None
    try:
        return TutorialStep(raw)
    except ValueError:
        return None


def walkthrough_number(step: TutorialStep) -> int | None:
    """1-based position of ``step`` among the five numbered steps, else ``None``."""
    if step in WALKTHROUGH_STEPS:
        return WALKTHROUGH_STEPS.index(step) + 1
    return None


WALKTHROUGH_TOTAL = len(WALKTHROUGH_STEPS)
