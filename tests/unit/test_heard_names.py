"""The heard-name chip's detection rule (#833): a corpus, precision over recall.

Every negative must yield no suggestion. A missed name costs the operator one
typed name; a wrong suggestion invites a click that creates a person with a
voiceprint that later recordings match against.
"""

import json
import uuid
from pathlib import Path

import pytest

from voxint.adjudication.heard_names import (
    MIN_LANGUAGE_PROBABILITY,
    HeardLine,
    HeardName,
    fold_name,
    heard_names,
    language_allows,
)

V1 = "SPEAKER_00"
V2 = "SPEAKER_01"


def _line(
    text: str,
    *,
    label: str = V1,
    start: float = 3.0,
    suspect: bool = False,
    word_start: int | None = None,
    shown: str | None = None,
) -> HeardLine:
    return HeardLine(
        label=label,
        segment_id=uuid.uuid4(),
        word_start=word_start,
        start_seconds=start,
        text=text,
        shown_text=text if shown is None else shown,
        suspect=suspect,
    )


def _names(
    *lines: HeardLine, language: str | None = "en", probability: float | None = 0.97
) -> dict[str, HeardName]:
    return heard_names(lines, language=language, language_probability=probability)


def _one(text: str) -> str | None:
    found = _names(_line(text))
    return found[V1].name if V1 in found else None


_SUFFIX_LIKE_NAMES = ("Jared", "Wilfred", "Khaled", "Waleed", "Xiaoming", "Meiling")

POSITIVES = [
    ("Hi, I'm Priya.", "Priya"),
    ("Hi I'm Priya", "Priya"),
    ("Yes, I'm Priya. And you?", "Priya"),
    ("My name is Priya Sharma.", "Priya Sharma"),
    ("Good morning, my name's Jonas.", "Jonas"),
    ("Hello, this is Priya.", "Priya"),
    ("Hey, this is Dana from accounts.", "Dana"),
    ("Okay, so I'm Wen, and I run the lab.", "Wen"),
    ("I am Tomás Ortega, I teach history.", "Tomás Ortega"),
    ("I'm Priya Sharma from the county office.", "Priya Sharma"),
    ("I'm Mary Jane Watson.", "Mary Jane Watson"),
    # An ambiguous first name is kept only on the strongest pattern.
    ("My name is Grace.", "Grace"),
    # Capture stops at the first lowercase word.
    ("Hi, this is Priya calling back about the grant.", "Priya"),
    # A curly apostrophe, as in typed corrections.
    ("Hi, I\u2019m Priya.", "Priya"),
    ("Hi, I'm Liam O\u2019Neil.", "Liam O'Neil"),
    # Titles and suffixes are stripped.
    ("Hi, I'm Detective Sarah Lin.", "Sarah Lin"),
    ("I'm Dr. Sarah Chen.", "Sarah Chen"),
    ("My name is Alexander Hamilton Junior.", "Alexander Hamilton"),
    # Names that end like "-ed" / "-ing" words, and an identity word later on.
    ("I'm Ahmed.", "Ahmed"),
    ("I'm Alfred.", "Alfred"),
    ("I'm Charlie Brown.", "Charlie Brown"),
    # After "my name is", an ordinary-word first name is the speaker's.
    ("My name is Sterling.", "Sterling"),
    # -ed / -ing names: a greeting or a surname is evidence enough (D2).
    *[(f"Hi, I'm {n}.", n) for n in _SUFFIX_LIKE_NAMES],
    *[(f"I'm {n} Smith.", f"{n} Smith") for n in _SUFFIX_LIKE_NAMES],
    # "I'm X" opening its sentence, after a short opener or a greeting.
    ("Thanks for coming. I'm Priya.", "Priya"),
    ("Hi everyone, I'm Priya.", "Priya"),
    # An emoji before the name (a typed correction).
    ("\U0001f44b\U0001f44b Hi, I'm Priya.", "Priya"),
]


@pytest.mark.parametrize(("text", "expected"), POSITIVES)
def test_self_introductions_are_heard(text: str, expected: str) -> None:
    assert _one(text) == expected


NEGATIVES = [
    # Predicates and states after "I'm".
    "I'm sure that works.",
    "I'm not sure.",
    "I'm Sure.",
    "I'm home.",
    "I'm Home now.",
    "I'm Back.",
    "I'm Ready.",
    "I'm Fine.",
    "I'm Sorry.",
    "I'm happy to be here.",
    "I'm calling about Priya.",
    "I'm going to Priya's house.",
    "I'm Priya's mom.",
    # The name is read where the trigger said it, never a later repetition (D1).
    "She goes I'm Priya. Priya laughed.",
    # "I'm X" in the middle of a sentence is not an introduction (D3).
    "So I went to the lab and I'm Priya by the way.",
    "We met and I'm Priya now.",
    # Bare states, adjectives and nationalities (D3).
    "I'm Shy.",
    "I'm Drunk.",
    "I'm Famous.",
    "I'm Young.",
    "I'm Dead.",
    "I'm Lonely.",
    "I'm Sober.",
    "I'm Persian.",
    "I'm Israeli.",
    "I'm Filipino.",
    "I'm Nigerian.",
    "I'm Arab.",
    "I'm Vietnamese.",
    # A bare -ing / -ed word with no greeting and no surname.
    "I'm Jared.",
    # Accepted recall loss (D6): with no sentence breaks in the ASR text, a
    # "like" anywhere before the introduction reads as reported speech.
    "Hi everyone I'd like to welcome you my name is Priya",
    # Possessives name someone else.
    "I'm Priya's sister.",
    "I'm Priya\u2019s sister.",
    "I'm Tom's brother.",
    "Hi, this is Priya's mom.",
    # Reported speech: someone else's words.
    "And she goes, I'm Priya.",
    "And he was like, I'm Priya.",
    "She goes I'm Priya.",
    "He said, my name is Bob.",
    "She told me, \u201cI'm Priya.\u201d",
    '"I\'m Priya," she said.',
    # Capitalised -ing / -ed words and states after "I'm".
    "I'm Calling.",
    "I'm Telling you.",
    "I'm Starving.",
    "I'm Leaving.",
    "I'm Speaking.",
    "I'm Exhausted.",
    "I'm Confused.",
    "I'm Married.",
    "I'm Hungry.",
    "I'm Jealous.",
    "I'm Pregnant.",
    "I'm Honest.",
    "I'm Wrong.",
    "I'm Mad.",
    "I'm Bitter.",
    "I'm Vegan.",
    "I'm Republican.",
    "I'm Batman.",
    "I'm Jesus.",
    # Identity words.
    "I'm Gay.",
    "I'm Black.",
    "I'm White.",
    "I'm Straight.",
    # Nationalities, faiths, plain adjectives that ASR capitalises.
    "I'm British.",
    "I'm Canadian, actually.",
    "I'm Catholic.",
    "I'm Frank with you.",
    "I'm Christian.",
    # Ambiguous first names on a weak pattern.
    "I'm Will.",
    "I'm Mark.",
    "I'm June.",
    "I'm Hope.",
    # "This is" that is not a self-introduction.
    "This is great.",
    "This is it.",
    "This is Support, how can I help?",
    "This is Chicago.",
    "So this is Marcus, he runs the lab.",
    "This is Priya calling back.",
    "Hi, this is Marcus, he runs the lab.",
    "Okay this is the part",
    # "X here" is never a chip, whatever its casing.
    "Priya here.",
    "Well here we are.",
    "Well here",
    "Morning here.",
    # Names said to or about someone else.
    "Thank you, Priya.",
    "Welcome, Priya.",
    "Hey Priya, thanks for coming.",
    "Please welcome Priya Sharma.",
    "I'm here with Priya Shah.",
    "He said my name is Bob.",
    # All-caps tokens are not names.
    "I'm OK.",
    "This is CNN.",
    # Other languages, even on a run labelled English.
    "Je suis Priya.",
    "Mi nombre es Priya.",
    "Ich bin Priya.",
]


@pytest.mark.parametrize("text", NEGATIVES)
def test_non_introductions_give_no_suggestion(text: str) -> None:
    assert _one(text) is None


def test_lowercase_transcript_gives_no_suggestion() -> None:
    assert _names(_line("hi i'm priya"), _line("my name is priya sharma", label=V2)) == {}


def test_all_caps_transcript_gives_no_suggestion() -> None:
    assert _names(_line("HI, I'M PRIYA."), _line("OKAY.", label=V2)) == {}


def test_lowercase_name_in_a_mixed_case_transcript_is_not_heard() -> None:
    assert _names(_line("Hi, I'm priya."), _line("Okay.", label=V2)) == {}


def test_suspect_line_is_ignored() -> None:
    assert _names(_line("Hi, I'm Priya.", suspect=True)) == {}


@pytest.mark.parametrize(
    ("language", "probability", "allowed"),
    [
        ("en", 0.97, True),
        ("en", MIN_LANGUAGE_PROBABILITY, True),
        ("en", MIN_LANGUAGE_PROBABILITY - 0.01, False),
        ("en", None, False),
        (None, None, False),
        ("es", 0.99, False),
        ("fr", 0.99, False),
    ],
)
def test_language_gate(language: str | None, probability: float | None, allowed: bool) -> None:
    assert language_allows(language, probability) is allowed
    found = _names(_line("Hi, I'm Priya."), language=language, probability=probability)
    assert (V1 in found) is allowed


def test_only_the_voices_own_lines_count() -> None:
    found = _names(_line("Okay, let's start.", label=V1), _line("Hi, I'm Priya.", label=V2))
    assert set(found) == {V2}
    assert found[V2].name == "Priya"


def test_two_names_on_one_voice_give_no_suggestion() -> None:
    assert _names(_line("Hi, I'm Priya."), _line("My name is Sam.", start=9.0)) == {}


def test_a_first_name_and_full_name_agree_on_the_full_name() -> None:
    first = _line("Hi, I'm Priya.", start=2.0)
    full = _line("My name is Priya Sharma, by the way.", start=20.0)
    found = _names(first, full)
    assert found[V1].name == "Priya Sharma"
    assert found[V1].segment_id == full.segment_id


def test_repeated_introduction_uses_the_first_line() -> None:
    early = _line("Hi, I'm Priya.", start=2.0)
    late = _line("Again, I'm Priya.", start=40.0)
    found = _names(early, late)
    assert found[V1].segment_id == early.segment_id
    assert found[V1].start_seconds == 2.0


def test_same_name_on_two_voices_gives_no_suggestion_to_either() -> None:
    found = _names(_line("Hi, I'm Priya.", label=V1), _line("My name is Priya Sharma.", label=V2))
    assert found == {}


def test_different_names_on_two_voices_each_get_their_own() -> None:
    found = _names(_line("Hi, I'm Priya.", label=V1), _line("Hello, this is Sam.", label=V2))
    assert {label: hn.name for label, hn in found.items()} == {V1: "Priya", V2: "Sam"}


def test_evidence_fields_point_at_the_line() -> None:
    line = _line(
        "Thanks for having me. Hi, I'm Priya, I run the lab here in town.",
        start=42.5,
        word_start=7,
        shown="Thanks for having me. Hi, I'm Priya. I run the lab here in town.",
    )
    hn = _names(line)[V1]
    assert hn.label == V1
    assert hn.segment_id == line.segment_id
    assert hn.word_start == 7
    assert hn.start_seconds == 42.5
    assert "I'm Priya" in hn.quote
    assert hn.quote_name == "Priya"
    # The staleness key is the text the editor shows, not the evidence text.
    assert hn.shown_text == line.shown_text


def test_a_long_line_is_clipped_with_an_ellipsis_and_the_name_marked() -> None:
    before = "We drove for hours through the rain and the fog before we found the place. "
    after = " and I have looked after this archive for twelve long years now, with help."
    hn = _names(_line(before + "Hi, I\u2019m Priya," + after))[V1]
    assert hn.quote.startswith("\u2026 ")
    assert hn.quote.endswith(" \u2026")
    assert hn.quote_name == "Priya"
    # The quote keeps the line's own apostrophe.
    assert "I\u2019m Priya" in hn.quote


def test_fold_name_matches_apostrophes_case_and_spacing() -> None:
    assert fold_name("O\u2019Neil") == fold_name("o'neil")
    assert fold_name("Jos\u00e9") == fold_name("Jose\u0301")
    assert fold_name(" Priya   Sharma ") == fold_name("priya sharma")


def test_the_name_is_marked_where_the_trigger_said_it() -> None:
    hn = _names(_line("Hi, I'm Priya and Priya is my name."))[V1]
    assert (hn.quote_before, hn.quote_name) == ("Hi, I'm ", "Priya")
    assert hn.quote_after == " and Priya is my name."


def test_quote_pieces_survive_characters_outside_the_bmp() -> None:
    hn = _names(_line("\U0001f44b\U0001f44b Hi, I'm Priya."))[V1]
    assert hn.quote_name == "Priya"
    assert hn.quote_before == "\U0001f44b\U0001f44b Hi, I'm "


FOLD_CASES = Path(__file__).resolve().parents[2] / "frontend/src/lib/name-fold-cases.json"


@pytest.mark.parametrize(
    "case", json.loads(FOLD_CASES.read_text(encoding="utf-8"))["cases"], ids=repr
)
def test_fold_name_matches_the_shared_corpus(case: dict[str, str]) -> None:
    # The same file pins the console's foldName (heard-name.test.ts).
    assert fold_name(case["input"]) == case["folded"]


def test_language_set_for_a_recording_needs_no_detection_score() -> None:
    """#880: the tutorial sample's English is set, not detected; the rule takes
    it as known, and only English."""
    from voxint.adjudication.heard_names import language_allows

    assert language_allows("en", None, known=True)
    assert not language_allows("fr", None, known=True)
    assert not language_allows("en", None)
    assert not language_allows("en", 0.5)
    assert language_allows("en", 0.9)
