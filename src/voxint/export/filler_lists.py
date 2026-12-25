"""Filler presets keyed by language code, and validated operator entries.

The registry (issue #756) holds one preset per supported language. Only English
is supported: a language is added here only together with native-speaker
reviewed fixtures under ``tests/unit/fixtures/filler_languages/`` (a contract
test enforces the pairing). A run detected in any other language gets no preset
entries, only the operator's own additions for that language, and every surface
says so. There is no silent fallback to English.
"""

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal

from voxint.api.languages import language_label

ENGLISH = "en"
PRESET_VERSION = "en-1"
TIER_1 = ("um", "uh", "umm", "uhh", "uhm", "erm")
TIER_2 = (
    "hm",
    "mm",
    "mmm",
    "you know",
    "kind of",
    "sort of",
    "I mean",
    "I guess",
    "I suppose",
    "or something",
    "you know what I mean",
    "you see",
)
NEVER = ("like", "so", "right", "well")


@dataclass(frozen=True)
class Preset:
    """One language's built-in list: tier 1 removed by default, tier 2 offered."""

    version: str
    tier_1: tuple[str, ...]
    tier_2: tuple[str, ...]


PRESETS: Mapping[str, Preset] = MappingProxyType(
    {ENGLISH: Preset(PRESET_VERSION, TIER_1, TIER_2)}
)
SUPPORTED_LANGUAGES = frozenset(PRESETS)


_LANGUAGE_CODE = re.compile(r"[a-z]{2,3}")
UNDETERMINED = "und"


def filler_language(detected_language: str | None) -> str:
    """The registry key for a run's stored detected language (#124).

    A run with no detected language (transcribed before #124 stored it) keeps
    the English preset it has always had, as the LLM clean-up treats it. Any
    detected code is used lowercased, so an unsupported one gets no preset
    rather than English. A value that is not a plain 2-3 letter code (whisper's
    codes are) becomes "und" (undetermined), so the export note never echoes
    arbitrary text into a Markdown comment.
    """
    code = (detected_language or "").strip().lower()
    if not code:
        return ENGLISH
    return code if _LANGUAGE_CODE.fullmatch(code) else UNDETERMINED


Source = Literal["settings", "environment", "none"]


class FillerListError(ValueError):
    """An invalid filler list, safe to describe to the operator."""


def normalize_entries(lines: Iterable[str]) -> tuple[str, ...]:
    """Validate entries and retain the first spelling of each identity."""
    entries: dict[str, str] = {}
    for line in lines:
        entry = " ".join(line.split())
        if not entry:
            continue
        if len(entry) > 40 or len(entry.split()) > 5:
            raise FillerListError("Use at most 5 words and 40 characters per entry.")
        for word in entry.split():
            for index, char in enumerate(word):
                previous = word[index - 1] if index else ""
                following = word[index + 1] if index + 1 < len(word) else ""
                if char.isalpha():
                    continue
                if (
                    char in "'\u2019"
                    and previous.isalpha()
                    and (not following or following.isalpha())
                ):
                    continue
                if char == "-" and previous.isalpha() and following.isalpha():
                    continue
                raise FillerListError(
                    "Use letters, apostrophes inside or after words, "
                    "and single hyphens between letters."
                )
        entries.setdefault(entry.casefold(), entry)
        if len(entries) > 100:
            raise FillerListError("Use at most 100 different entries per list.")
    return tuple(entries.values())


@dataclass(frozen=True)
class FillerList:
    language: str
    # None: the registry has no preset for this language (#756).
    preset_version: str | None
    words: tuple[str, ...]
    phrases: tuple[str, ...]
    added: tuple[str, ...]
    kept: tuple[str, ...]
    kept_without_effect: tuple[str, ...]
    add_source: Source
    keep_source: Source
    env_overridden: tuple[str, ...]

    @property
    def extra_entries(self) -> tuple[str, ...]:
        effective = {entry.casefold() for entry in (*self.words, *self.phrases)}
        preset = {entry.casefold() for entry in self.preset_tier_1}
        return tuple(
            entry for entry in self.added
            if entry.casefold() in effective and entry.casefold() not in preset
        )

    @property
    def effective_keeps(self) -> tuple[str, ...]:
        ineffective = {entry.casefold() for entry in self.kept_without_effect}
        return tuple(entry for entry in self.kept if entry.casefold() not in ineffective)

    @property
    def preset_tier_1(self) -> tuple[str, ...]:
        preset = PRESETS.get(self.language)
        return preset.tier_1 if preset is not None else ()

    @property
    def is_default(self) -> bool:
        """The language's untouched preset; never true without a preset."""
        return self.preset_version is not None and {
            entry.casefold() for entry in (*self.words, *self.phrases)
        } == {entry.casefold() for entry in self.preset_tier_1}

    @property
    def no_preset_note(self) -> str | None:
        """Plain words for a language without a preset, or None (no final period)."""
        if self.preset_version is not None:
            return None
        name = (
            "this recording's language"
            if self.language == UNDETERMINED
            else language_label(self.language)
        )
        if self.words or self.phrases:
            return (
                f"No built-in filler list for {name} yet; only your own additions"
                f" are removed: {', '.join((*self.words, *self.phrases))}"
            )
        return f"No built-in filler list for {name} yet, so no filler words were removed"


def effective_filler_list(
    add: Iterable[str] = (),
    keep: Iterable[str] = (),
    *,
    language: str = ENGLISH,
    add_source: Source = "none",
    keep_source: Source = "none",
    env_overridden: tuple[str, ...] = (),
) -> FillerList:
    """Resolve exact-entry keeps against the language's preset and additions.

    A language without a preset starts from no entries: only ``add`` applies.
    """
    preset = PRESETS.get(language)
    added, kept = normalize_entries(add), normalize_entries(keep)
    # Casefold decides identity; matching keeps the first spelling, because
    # IGNORECASE cannot match an expanded fold (weiß is not weiss, nor İ i̇).
    tier_1 = preset.tier_1 if preset is not None else ()
    available = {entry.casefold(): entry for entry in (*tier_1, *added)}
    removed = {entry.casefold() for entry in kept}
    effective = [spelling for key, spelling in available.items() if key not in removed]
    return FillerList(
        language=language,
        preset_version=preset.version if preset is not None else None,
        words=tuple(
            sorted(
                (entry for entry in effective if " " not in entry),
                key=lambda entry: (entry.casefold(), entry),
            )
        ),
        phrases=tuple(
            sorted(
                (entry for entry in effective if " " in entry),
                key=lambda entry: (-len(entry.split()), -len(entry), entry.casefold(), entry),
            )
        ),
        added=added,
        kept=kept,
        kept_without_effect=tuple(entry for entry in kept if entry.casefold() not in available),
        add_source=add_source,
        keep_source=keep_source,
        env_overridden=env_overridden,
    )


DEFAULT_FILLER_LIST = effective_filler_list()
# Every preset entry kept: the filler pass applies omit marks and nothing else.
NO_FILLER_LIST = effective_filler_list(keep=TIER_1)
