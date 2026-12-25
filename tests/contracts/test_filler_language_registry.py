"""The filler preset registry's languages, and their required fixtures (#756).

A language is enabled only by adding it to ``PRESETS``. This contract pins the
enabled set and refuses any enabled language that does not ship reviewed
fixtures covering the three cases issue #756 requires.
"""

import json
from pathlib import Path

from voxint.export.filler_lists import PRESETS, SUPPORTED_LANGUAGES

FIXTURES = Path(__file__).resolve().parents[1] / "unit" / "fixtures" / "filler_languages"
REQUIRED_KINDS = {"sentence_start", "mid_sentence_comma", "context_kept"}


def test_supported_languages_are_pinned() -> None:
    # Enabling a language changes exports for every run detected in it: do it
    # deliberately, here, with its fixtures.
    assert {"en"} == set(SUPPORTED_LANGUAGES)
    assert frozenset(PRESETS) == SUPPORTED_LANGUAGES


def test_every_enabled_language_ships_reviewed_fixtures() -> None:
    for code, preset in PRESETS.items():
        path = FIXTURES / f"{code}.json"
        assert path.is_file(), f"{code} is enabled without {path.name}"
        data = json.loads(path.read_text(encoding="utf-8"))
        assert data["language"] == code
        assert data["preset_version"] == preset.version
        assert preset.version.startswith(f"{code}-")
        assert isinstance(data["reviewed_by"], str) and data["reviewed_by"].strip()
        kinds = {case["kind"] for case in data["cases"]}
        assert kinds >= REQUIRED_KINDS, f"{code} lacks {sorted(REQUIRED_KINDS - kinds)}"
        assert all(
            isinstance(case["input"], str) and isinstance(case["expected"], str)
            for case in data["cases"]
        )
