"""Filler presets keyed by the run's detected language (#756)."""

import json
from pathlib import Path
from typing import Any

import pytest

from tests.unit.test_fillers import piece, turn
from voxint.adjudication.turns import join_pieces
from voxint.app_settings import resolve_effective_filler_list
from voxint.config import Settings
from voxint.db.models import AppSettings
from voxint.export.filler_lists import (
    DEFAULT_FILLER_LIST,
    PRESETS,
    FillerListError,
    effective_filler_list,
    filler_language,
)
from voxint.export.fillers import drop_fillers
from voxint.export.service import filler_report_comment

FIXTURES = Path(__file__).with_name("fixtures") / "filler_languages"
NO_GERMAN = "No built-in filler list for German (de) yet, so no filler words were removed"


def _clean(text: str, language: str, add: tuple[str, ...] = ()) -> str:
    fillers = effective_filler_list(add, language=language)
    return "".join(
        join_pieces(t.pieces)
        for t in drop_fillers([turn(piece(text, coarse=True))], fillers=fillers)
    )


def _fixture_cases() -> list[tuple[str, dict[str, Any]]]:
    return [
        (code, case)
        for code in PRESETS
        for case in json.loads((FIXTURES / f"{code}.json").read_text(encoding="utf-8"))["cases"]
    ]


@pytest.mark.parametrize(("code", "case"), _fixture_cases())
def test_language_fixtures(code: str, case: dict[str, Any]) -> None:
    assert _clean(case["input"], code) == case["expected"]


@pytest.mark.parametrize(
    ("detected", "key"),
    [(None, "en"), ("", "en"), ("  ", "en"), ("en", "en"), (" EN ", "en"), ("de", "de"),
     ("xx", "xx")],
)
def test_filler_language(detected: str | None, key: str) -> None:
    assert filler_language(detected) == key


def test_english_is_the_unchanged_default() -> None:
    assert effective_filler_list(language="en") == DEFAULT_FILLER_LIST
    assert DEFAULT_FILLER_LIST.no_preset_note is None
    assert DEFAULT_FILLER_LIST.is_default


def test_german_run_gets_no_english_tier_1() -> None:
    german = effective_filler_list(language="de")
    assert german.language == "de"
    assert german.preset_version is None
    assert german.words == german.phrases == ()
    assert not german.is_default
    assert german.no_preset_note == NO_GERMAN
    assert _clean("Um, we left, uh, early.", "de") == "Um, we left, uh, early."


def test_unsupported_language_removes_only_its_additions() -> None:
    german = effective_filler_list(["äh", "ähm"], ["ähm"], language="de")
    assert german.words == ("äh",)
    assert german.kept_without_effect == ()
    assert german.no_preset_note == (
        "No built-in filler list for German (de) yet; only your own additions are removed: äh"
    )
    assert _clean("Äh, um, wir gehen.", "de", ("äh",)) == "Um, wir gehen."


def test_unknown_code_is_named_as_is() -> None:
    assert effective_filler_list(language="xx").no_preset_note == (
        "No built-in filler list for xx yet, so no filler words were removed"
    )


def test_report_comment_names_the_reason() -> None:
    assert filler_report_comment(effective_filler_list(language="de"), 0) == (
        f"<!-- Filler words left out: 0. {NO_GERMAN}. The saved transcript is unchanged. -->"
    )
    assert filler_report_comment(
        effective_filler_list(["äh"], ["um"], language="de"), 2, omitted=1,
    ) == (
        "<!-- Filler words left out: 2. No built-in filler list for German (de) yet; only your"
        " own additions are removed: äh; words you left out: 1. The saved transcript is"
        " unchanged. -->"
    )


def _settings() -> Settings:
    return Settings(_env_file=None, voxint_fillers_add="I mean", voxint_fillers_keep="uh")


def test_resolver_selects_the_language_entries_and_ignores_english_env() -> None:
    row = AppSettings(
        fillers_add={"en": ["you know"], "de": ["äh"]}, fillers_keep={"en": ["um"]},
    )
    english = resolve_effective_filler_list(row, _settings(), language="en")
    assert english.added == ("you know",) and english.kept == ("um",)
    german = resolve_effective_filler_list(row, _settings(), language="de")
    assert german.words == ("äh",) and german.phrases == ()
    assert german.kept == ()
    assert german.add_source == "settings" and german.keep_source == "none"
    assert german.env_overridden == ()
    # The environment holds English entries only, so a language with no saved
    # key has no additions at all.
    french = resolve_effective_filler_list(row, _settings(), language="fr")
    assert french.words == french.phrases == ()
    assert french.add_source == french.keep_source == "none"


def test_english_only_saved_shape_still_reads() -> None:
    """The #753 shape ``{"en": [...]}`` resolves exactly as before for English."""
    row = AppSettings(fillers_add={"en": ["you know"]}, fillers_keep={"en": ["um"]})
    resolved = resolve_effective_filler_list(row, _settings(), language="en")
    assert resolved == effective_filler_list(
        ["you know"], ["um"], add_source="settings", keep_source="settings",
        env_overridden=("add", "keep"),
    )
    assert resolve_effective_filler_list(row, _settings(), language="de").words == ()


def test_a_malformed_entry_fails_only_its_own_language() -> None:
    row = AppSettings(fillers_add={"en": ["you know"], "de": "äh"})
    assert resolve_effective_filler_list(row, _settings(), language="en").added == ("you know",)
    with pytest.raises(FillerListError, match="not valid"):
        resolve_effective_filler_list(row, _settings(), language="de")


@pytest.mark.parametrize("raw", ["de --> <b>x</b>", "en-US", "x", "d3", "abcd"])
def test_a_code_that_is_not_plain_letters_becomes_undetermined(raw: str) -> None:
    from voxint.export.filler_lists import UNDETERMINED, filler_language

    assert filler_language(raw) == UNDETERMINED


def test_the_note_for_an_undetermined_code_does_not_print_the_code() -> None:
    from voxint.export.filler_lists import UNDETERMINED

    resolved = resolve_effective_filler_list(AppSettings(), _settings(), language=UNDETERMINED)
    note = resolved.no_preset_note
    assert note == (
        "No built-in filler list for this recording's language yet,"
        " so no filler words were removed"
    )
