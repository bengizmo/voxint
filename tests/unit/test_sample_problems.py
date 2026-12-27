"""Plain words for a voice with no voice sample (#880)."""

from voxint.speakers.sample_problems import (
    MERGE_NO_SAMPLE_TEXT,
    MERGE_NO_SAMPLES_IN_RECORDING_TEXT,
    SAMPLE_PROBLEM_TEXT,
    merge_refusal_text,
    naming_refusal_text,
)


def test_every_refusal_is_plain() -> None:
    for code, reason in SAMPLE_PROBLEM_TEXT.items():
        text = naming_refusal_text(code)
        assert text.startswith(reason)
        assert "\u2014" not in text and "label" not in text and "identity" not in text
    assert naming_refusal_text("unknown") == naming_refusal_text("no_sample")


def test_merge_refusal_names_the_shared_cause_when_there_is_one() -> None:
    assert merge_refusal_text(["no_samples_in_recording"] * 2) == MERGE_NO_SAMPLES_IN_RECORDING_TEXT
    assert merge_refusal_text(["too_short", "no_samples_in_recording"]) == MERGE_NO_SAMPLE_TEXT
    assert merge_refusal_text([]) == MERGE_NO_SAMPLE_TEXT
    for text in (MERGE_NO_SAMPLE_TEXT, MERGE_NO_SAMPLES_IN_RECORDING_TEXT):
        assert "\u2014" not in text and "label" not in text and "identity" not in text
