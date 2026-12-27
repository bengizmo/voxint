"""The setup wizard's plain-words readiness rows (#880), without a database."""

from voxint.api.routers.settings import wizard_row
from voxint.diagnostics import GPU_SHARING_CHECK, CheckResult


def test_a_failed_gpu_sharing_check_is_never_called_expected() -> None:
    row = wizard_row(
        CheckResult(GPU_SHARING_CHECK, False, False, "phase ERROR; run voxint gpu-phase release")
    )
    assert row["state_text"] == "not working"
    assert "expected" not in row["plain_fix"]
    assert "recordings may wait without being processed" in row["plain_fix"]
    assert "Advanced details below says how to fix it." in row["plain_fix"]
    assert row["plain_row"] is True


def test_a_service_gpu_sharing_stopped_reads_expected() -> None:
    row = wizard_row(
        CheckResult("transcription", False, False, "stopped", expected_stop=True, not_running=True)
    )
    assert row["state_text"] == "paused while the GPU does other work"
    assert row["plain_fix"] == "This is expected while GPU sharing is on."


def test_saved_voices_failures_are_worded_by_cause() -> None:
    unreadable = wizard_row(
        CheckResult("voice embedding spaces", False, False, "could not inspect stored spaces (X)")
    )
    assert "couldn't check your saved voices" in unreadable["plain_fix"]
    assert "different version" not in unreadable["plain_fix"]
    mixed = wizard_row(
        CheckResult("voice embedding spaces", False, False, "stored spaces: a, b; run re-embed")
    )
    assert "won't match new recordings until they are updated" in mixed["plain_fix"]
    ready = wizard_row(
        CheckResult("voice embedding spaces", True, False, "no stored voice vectors")
    )
    assert ready["plain_row"] is False


def test_a_model_service_that_is_down_says_so_plainly() -> None:
    row = wizard_row(CheckResult("transcription", False, True, "down", not_running=True))
    assert (row["label"], row["state_text"]) == ("Transcription", "not running yet")
    assert row["plain_fix"].startswith("Recordings can't be processed until this runs.")


def test_a_failed_gpu_sharing_chip_is_red_and_an_expected_stop_is_not() -> None:
    failed = wizard_row(CheckResult(GPU_SHARING_CHECK, False, False, "no row"))
    assert failed["chip"] == "chip-danger"
    stopped = wizard_row(
        CheckResult("transcription", False, False, "stopped", expected_stop=True, not_running=True)
    )
    assert stopped["chip"] == "chip-warn"
    assert wizard_row(CheckResult("postgres", True, True, "ok"))["chip"] == "chip-ok"
    assert wizard_row(CheckResult("transcription", False, True, "down"))["chip"] == "chip-danger"
