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


def _down_models_with(gpu: CheckResult) -> dict[str, dict[str, object]]:
    from voxint.api.routers.settings import wizard_rows

    stopped = [
        CheckResult(name, False, False, "stopped", expected_stop=True, not_running=True)
        for name in ("transcription", "diarization", "speaker embedding")
    ]
    return {row["name"]: row for row in wizard_rows([*stopped, gpu])}


def test_gpu_sharing_that_has_not_checked_in_yet_reads_starting() -> None:
    """Right after a fresh install the phase row exists but the GPU sharing task
    has not ticked: say "starting", and do not call the stopped services
    expected while nothing has confirmed GPU sharing works (#880 browser F2)."""
    from datetime import UTC, datetime

    from voxint.diagnostics import check_gpu_phase
    from voxint.gpu_phase.state import GpuPhase, GpuPhaseSnapshot

    now = datetime(2026, 12, 27, 12, 0, tzinfo=UTC)
    fresh_from_migration = GpuPhaseSnapshot(
        id=1,
        phase=GpuPhase.LLM,
        phase_since=now,
        lease_id=None,
        lease_expires_at=None,
        last_error=None,
        failures=0,
        retry_after=None,
        operator_request=None,
        updated_at=now,
        llm_ready=False,
        llm_checked_at=None,
    )
    gpu = check_gpu_phase(enabled=True, snapshot=fresh_from_migration, now=now, tick_seconds=30)
    assert gpu is not None and not gpu.ok
    rows = _down_models_with(gpu)
    sharing = rows[GPU_SHARING_CHECK]
    assert sharing["state_text"] == "starting"
    assert sharing["chip"] == "chip-warn"
    assert "stopped working" not in str(sharing["plain_fix"])
    assert "starting" in str(sharing["plain_fix"])
    for name in ("transcription", "diarization", "speaker embedding"):
        row = rows[name]
        assert row["state_text"] == "not running yet"
        assert "expected" not in str(row["plain_fix"])
        assert "GPU sharing" in str(row["plain_fix"])


def test_services_read_expected_only_when_gpu_sharing_is_confirmed_working() -> None:
    working = _down_models_with(
        CheckResult(GPU_SHARING_CHECK, True, False, "the GPU is serving the language model")
    )
    assert working["transcription"]["state_text"] == "paused while the GPU does other work"
    assert working["transcription"]["plain_fix"] == "This is expected while GPU sharing is on."
    broken = _down_models_with(
        CheckResult(GPU_SHARING_CHECK, False, False, "GPU sharing could not return the GPU")
    )
    assert broken[GPU_SHARING_CHECK]["state_text"] == "not working"
    assert broken[GPU_SHARING_CHECK]["chip"] == "chip-danger"
    for name in ("transcription", "diarization", "speaker embedding"):
        assert broken[name]["state_text"] == "not running yet"
        assert "expected" not in str(broken[name]["plain_fix"])
