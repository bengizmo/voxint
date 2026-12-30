"""Plain restart warnings (#872): what the operator loses, in their words,
with real singular and plural forms. One helper per warning feeds the restart
errors, the CLI and the run page."""

import uuid

import pytest

from voxint.ingest.service import (
    RestartImpact,
    RunRestartEditorialLossError,
    RunRestartLabelRiskError,
    RunRestartVoidRequiredError,
    restart_editorial_loss_text,
    restart_label_risk_text,
    restart_void_suffix,
    restart_void_text,
)

_JARGON = (
    "(s)",
    "adjudication",
    "ruling",
    "evidence",
    "embedding",
    "void",
    "ledger",
    "label-scope",
    "segment",
)


_RUN = uuid.uuid4()


def _assert_plain(text: str) -> None:
    for word in _JARGON:
        assert word not in text.lower(), (word, text)
    assert "\u2014" not in text


def test_void_text_singular() -> None:
    text = restart_void_text(
        RestartImpact(
            label_scope_decisions=2,
            segment_scope_decisions=1,
            enrichment_evidence=1,
            derived_embeddings=1,
            segment_scope_lines=1,
        )
    )
    assert text == (
        "Starting again from here clears every speaker choice made in this recording,"
        " including the names given to its voices. That includes the speaker you picked"
        " for just 1 line. 1 suggestion that points at a line loses that link."
        " 1 voice sample taken from this recording is deleted, so it no longer helps"
        " Voxint recognise that voice in other recordings. The people in your Speakers"
        " list stay."
    )
    _assert_plain(text)


def test_void_text_plural_and_skips_zero_counts() -> None:
    text = restart_void_text(
        RestartImpact(
            label_scope_decisions=0,
            segment_scope_decisions=3,
            enrichment_evidence=0,
            derived_embeddings=2,
            segment_scope_lines=3,
        )
    )
    assert "the speakers you picked for just 3 lines." in text
    assert "suggestion" not in text
    assert "2 voice samples taken from this recording are deleted" in text
    _assert_plain(text)


def test_void_text_counts_lines_not_word_range_choices() -> None:
    """Three choices for parts of one split line are one line (review L2)."""
    text = restart_void_text(
        RestartImpact(
            label_scope_decisions=0,
            segment_scope_decisions=3,
            enrichment_evidence=0,
            segment_scope_lines=1,
        )
    )
    assert "the speaker you picked for just 1 line." in text
    assert "3 lines" not in text


def test_void_text_with_no_speaker_choices_does_not_claim_any() -> None:
    """Only suggestions tie the recording to its lines: there is no speaker
    choice to clear, so the warning does not say there is (review L2)."""
    text = restart_void_text(
        RestartImpact(label_scope_decisions=0, segment_scope_decisions=0, enrichment_evidence=2)
    )
    assert text == (
        "Starting again from here replaces this recording's lines. 2 suggestions"
        " that point at lines lose those links. The people in your Speakers list stay."
    )
    assert "speaker choice" not in text
    _assert_plain(text)


@pytest.mark.parametrize(
    "count,fragment",
    [
        (1, "The 1 speaker choice made for this recording's voices will be cleared"),
        (4, "The 4 speaker choices made for this recording's voices will be cleared"),
    ],
)
def test_label_risk_text(count: int, fragment: str) -> None:
    text = restart_label_risk_text(count)
    assert fragment in text
    assert text.endswith("You may need to name some voices again.")
    assert "follows its voice again" in text
    _assert_plain(text)


@pytest.mark.parametrize(
    "counts,expected",
    [
        ((1, 0, 0), "Starting again from here deletes your 1 text edit. This can't be undone."),
        (
            (0, 1, 2),
            "Starting again from here deletes the Verified mark on 1 line and your 2"
            " clean-up marks. This can't be undone.",
        ),
        (
            (2, 3, 1),
            "Starting again from here deletes your 2 text edits, the Verified marks on 3"
            " lines and your 1 clean-up mark. This can't be undone.",
        ),
    ],
)
def test_editorial_loss_text(counts: tuple[int, int, int], expected: str) -> None:
    text = restart_editorial_loss_text(*counts)
    assert text == expected
    _assert_plain(text)


def test_errors_reuse_the_shared_copy() -> None:
    impact = RestartImpact(1, 2, 0, derived_embeddings=0)
    assert str(RunRestartVoidRequiredError(_RUN, impact)).startswith(restart_void_text(impact))
    assert str(RunRestartLabelRiskError(_RUN, 1)).startswith(restart_label_risk_text(1))
    assert str(RunRestartEditorialLossError(_RUN, 1, 0, 1)).startswith(
        restart_editorial_loss_text(1, 0, 1)
    )


def test_void_menu_suffix_names_what_is_lost() -> None:
    """The restart menu's short note matches the warning: speaker choices
    when there are some, otherwise the suggestions' links (review L2)."""
    choices = RestartImpact(1, 0, enrichment_evidence=1)
    links_only = RestartImpact(0, 0, enrichment_evidence=1)
    assert restart_void_suffix(choices) == "(clears your speaker choices)"
    assert restart_void_suffix(links_only) == "(suggestions lose their links)"
