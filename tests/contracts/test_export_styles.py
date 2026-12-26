"""The accepted export ``style`` values are a public contract (#833).

The CLI (``voxint export --style``), the console export routes and
``/api/v1/runs/{id}/transcript?style=`` all resolve the value through
``voxint.export.service.parse_style``. These tests pin the accepted set per
format so a new value, a removed one, or a CLI that drifts from the parser is a
visible, deliberate change.
"""

import pytest

from voxint.export import TranscriptFormat
from voxint.export.service import (
    MARKDOWN_STYLES,
    TXT_STYLES,
    ExportOptionError,
    MarkdownStyle,
    TxtProfile,
    parse_style,
)


def test_style_sets_are_pinned() -> None:
    assert TXT_STYLES == ("turns", "reading", "clock")
    assert MARKDOWN_STYLES == ("turns", "blocks")
    assert {member.value for member in MarkdownStyle} == {"turns", "blocks"}
    assert {member.value for member in TxtProfile} == {"reading", "clock"}


def test_cli_style_choices_match_the_parser() -> None:
    from voxint.cli import build_parser

    export = build_parser()._subparsers._group_actions[0].choices["export"]  # type: ignore[union-attr]
    style = next(action for action in export._actions if "--style" in action.option_strings)
    assert set(style.choices or ()) == set(TXT_STYLES) | set(MARKDOWN_STYLES)


@pytest.mark.parametrize("fmt, accepted", [
    (TranscriptFormat.TXT, TXT_STYLES),
    (TranscriptFormat.MARKDOWN, MARKDOWN_STYLES),
])
def test_parser_accepts_exactly_the_pinned_set(
    fmt: TranscriptFormat, accepted: tuple[str, ...],
) -> None:
    for value in set(TXT_STYLES) | set(MARKDOWN_STYLES) | {"bogus"}:
        if value in accepted:
            assert parse_style(value, fmt) == value
        else:
            with pytest.raises(ExportOptionError):
                parse_style(value, fmt)


def test_txt_default_stays_unstyled() -> None:
    # No style keeps the original bracketed-seconds txt; md defaults to turns.
    assert parse_style(None, TranscriptFormat.TXT) is None
    assert parse_style(None, TranscriptFormat.MARKDOWN) is MarkdownStyle.TURNS
