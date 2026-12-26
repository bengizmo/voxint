"""Stage mapping for the editor's run-progress stepper (UX audit P2)."""

import uuid
from datetime import UTC, datetime, timedelta

import pytest

from voxint.api.run_progress import (
    FAILED_POLL_SECONDS,
    LIVE_POLL_SECONDS,
    LIVE_STATUSES,
    LONG_WAIT_SECONDS,
    STAGE_STEP_LABELS,
    LedgerRow,
    RunProgress,
    build_run_progress,
    format_elapsed,
)
from voxint.db.models import STAGE_ORDER, RunStatus, Stage, StageStatus

T0 = datetime(2026, 12, 25, 12, 0, tzinfo=UTC)


def _row(
    stage: Stage,
    *,
    start: float,
    end: float | None,
    status: StageStatus = StageStatus.COMPLETED,
    attempt: int = 1,
    cycle: int = 1,
) -> LedgerRow:
    return LedgerRow(
        stage=stage.value,
        status=status.value,
        attempt=attempt,
        processing_cycle=cycle,
        started_at=T0 + timedelta(seconds=start),
        finished_at=T0 + timedelta(seconds=end) if end is not None else None,
    )


def _build(
    status: RunStatus,
    current: Stage | None,
    ledger: list[LedgerRow],
    *,
    now: float,
    cycle: int = 1,
    error: str | None = None,
    updated: float | None = None,
    archived: bool = False,
) -> RunProgress:
    return build_run_progress(
        run_id=uuid.uuid4(),
        status=status.value,
        current_stage=current.value if current else None,
        processing_cycle=cycle,
        created_at=T0,
        ledger=ledger,
        error=error,
        now=T0 + timedelta(seconds=now),
        updated_at=T0 + timedelta(seconds=updated) if updated is not None else None,
        archived=archived,
    )


def _states(p: RunProgress) -> list[str]:
    return [s.state for s in p.steps]


def test_every_stage_has_a_lay_label_in_pipeline_order() -> None:
    assert set(STAGE_STEP_LABELS) == set(Stage)
    p = _build(RunStatus.QUEUED, None, [], now=0)
    assert [s.stage for s in p.steps] == [s.value for s in STAGE_ORDER]
    assert [s.label for s in p.steps] == [
        "Getting the recording",
        "Preparing audio",
        "Transcribing",
        "Separating voices",
        "Identifying voices",
        "Finishing",
    ]


def test_queued_not_started_waits_for_the_worker() -> None:
    p = _build(RunStatus.QUEUED, None, [], now=16)
    assert p.phase == "waiting_to_start"
    assert _states(p) == ["waiting"] * 6
    assert p.current_label is None
    assert p.stage_seconds is None
    assert p.total_seconds == 16
    assert p.live


def test_running_mid_stage_marks_done_current_waiting_with_times() -> None:
    ledger = [
        _row(Stage.ACQUIRE, start=16, end=16),
        _row(Stage.PREPARE, start=16, end=18),
        _row(Stage.TRANSCRIBE, start=18, end=30),
        _row(Stage.DIARIZE_EMBED, start=30, end=None, status=StageStatus.RUNNING),
    ]
    p = _build(RunStatus.RUNNING, Stage.DIARIZE_EMBED, ledger, now=77)
    assert p.phase == "running"
    assert _states(p) == ["done", "done", "done", "current", "waiting", "waiting"]
    assert [s.seconds for s in p.steps] == [0, 2, 12, 47, None, None]
    assert p.current_label == "Separating voices"
    assert p.stage_seconds == 47
    assert p.total_seconds == 77


def test_latest_attempt_of_a_retried_stage_wins() -> None:
    ledger = [
        _row(Stage.TRANSCRIBE, start=0, end=5, status=StageStatus.FAILED, attempt=1),
        _row(Stage.TRANSCRIBE, start=40, end=None, status=StageStatus.RUNNING, attempt=2),
    ]
    p = _build(RunStatus.RUNNING, Stage.TRANSCRIBE, ledger, now=50)
    assert p.stage_seconds == 10


def test_running_before_the_claim_lands_has_no_stage_time() -> None:
    ledger = [_row(Stage.ACQUIRE, start=1, end=1)]
    p = _build(RunStatus.RUNNING, Stage.PREPARE, ledger, now=2)
    assert _states(p)[:2] == ["done", "current"]
    assert p.stage_seconds is None


def test_lane_handoff_queued_mid_run_waits_for_the_next_step() -> None:
    ledger = [_row(s, start=i, end=i + 1) for i, s in enumerate(STAGE_ORDER[:4])]
    p = _build(RunStatus.QUEUED, Stage.ENHANCE_MATCH, ledger, now=9)
    assert p.phase == "waiting_for_worker"
    assert _states(p) == ["done"] * 4 + ["current", "waiting"]
    assert p.current_label == "Identifying voices"
    assert p.stage_seconds is None


def test_failed_marks_the_stage_and_humanizes_the_error() -> None:
    ledger = [
        _row(Stage.ACQUIRE, start=0, end=0),
        _row(Stage.PREPARE, start=0, end=1),
        _row(Stage.TRANSCRIBE, start=1, end=3, status=StageStatus.FAILED),
    ]
    p = _build(
        RunStatus.FAILED,
        Stage.TRANSCRIBE,
        ledger,
        now=10,
        error="Traceback\nServiceError: connection refused",
    )
    assert p.phase == "failed"
    assert not p.live
    assert _states(p) == ["done", "done", "failed", "waiting", "waiting", "waiting"]
    assert p.error is not None and p.error != ""


def test_cancelled_marks_the_stage_stopped() -> None:
    p = _build(RunStatus.CANCELLED, Stage.PREPARE, [], now=5)
    assert p.phase == "cancelled"
    assert not p.live
    assert _states(p)[1] == "stopped"
    assert p.error is None


def test_completed_marks_everything_done() -> None:
    ledger = [_row(s, start=i, end=i + 2) for i, s in enumerate(STAGE_ORDER)]
    p = _build(RunStatus.COMPLETED, Stage.FINALIZE, ledger, now=20)
    assert p.phase == "completed"
    assert not p.live
    assert _states(p) == ["done"] * 6
    assert all(s.seconds == 2 for s in p.steps)


def test_restarted_cycle_ignores_old_rows_and_times_from_its_first_stage() -> None:
    ledger = [
        _row(Stage.TRANSCRIBE, start=0, end=500, cycle=1),
        _row(Stage.DIARIZE_EMBED, start=1000, end=None, status=StageStatus.RUNNING, cycle=2),
    ]
    p = _build(RunStatus.RUNNING, Stage.DIARIZE_EMBED, ledger, now=1030, cycle=2)
    # Earlier stages are done, carried over from cycle 1, so they have no time.
    assert _states(p)[:3] == ["done", "done", "done"]
    assert p.steps[2].seconds is None
    assert p.stage_seconds == 30
    assert p.total_seconds == 30


def test_restarted_cycle_waiting_has_no_total() -> None:
    p = _build(RunStatus.QUEUED, None, [_row(Stage.ACQUIRE, start=0, end=1)], now=900, cycle=2)
    assert p.total_seconds is None


@pytest.mark.parametrize("status", [RunStatus.PAUSED, RunStatus.AWAITING_ADJUDICATION])
def test_paused_and_review_keep_polling(status: RunStatus) -> None:
    p = _build(status, Stage.TRANSCRIBE, [], now=5)
    assert p.live
    assert _states(p)[2] == "current"


def test_live_statuses_exclude_terminal_ones() -> None:
    terminal = {RunStatus.COMPLETED.value, RunStatus.FAILED.value, RunStatus.CANCELLED.value}
    assert {s.value for s in RunStatus} - terminal == LIVE_STATUSES


@pytest.mark.parametrize(
    ("seconds", "text"),
    [
        (None, ""),
        (-1.0, "0 s"),
        (0.4, "0 s"),
        (59.9, "59 s"),
        (65, "1 min 05 s"),
        (3599, "59 min 59 s"),
        (3720, "1 h 02 min"),
    ],
)
def test_format_elapsed(seconds: float | None, text: str) -> None:
    assert format_elapsed(seconds) == text


def test_clock_skew_clamps_every_duration_to_zero() -> None:
    # DB clock ahead of the API clock: rows and created_at look like the future.
    ledger = [
        _row(Stage.ACQUIRE, start=50, end=40),
        _row(Stage.PREPARE, start=60, end=None, status=StageStatus.RUNNING),
    ]
    p = _build(RunStatus.RUNNING, Stage.PREPARE, ledger, now=-5)
    assert p.steps[0].seconds == 0
    assert p.stage_seconds == 0
    assert p.total_seconds == 0
    assert format_elapsed(p.total_seconds) == "0 s"


@pytest.mark.parametrize(
    ("status", "stage", "archived", "expected"),
    [
        (RunStatus.QUEUED, None, False, LIVE_POLL_SECONDS),
        (RunStatus.RUNNING, Stage.PREPARE, False, LIVE_POLL_SECONDS),
        (RunStatus.PAUSED, Stage.PREPARE, False, LIVE_POLL_SECONDS),
        (RunStatus.FAILED, Stage.TRANSCRIBE, False, FAILED_POLL_SECONDS),
        (RunStatus.FAILED, Stage.TRANSCRIBE, True, None),
        (RunStatus.CANCELLED, Stage.PREPARE, False, None),
        (RunStatus.CANCELLED, Stage.PREPARE, True, None),
        (RunStatus.COMPLETED, Stage.FINALIZE, False, None),
    ],
)
def test_poll_interval_by_status(
    status: RunStatus, stage: Stage | None, archived: bool, expected: int | None
) -> None:
    assert _build(status, stage, [], now=5, archived=archived).poll_seconds == expected


def test_failed_polls_slower_than_live() -> None:
    assert FAILED_POLL_SECONDS > LIVE_POLL_SECONDS


def test_queued_time_comes_from_the_last_row_write_and_flags_a_long_wait() -> None:
    short = _build(RunStatus.QUEUED, None, [], now=100, updated=40)
    assert short.queued_seconds == 60
    assert not short.waiting_long
    long = _build(RunStatus.QUEUED, Stage.ENHANCE_MATCH, [], now=LONG_WAIT_SECONDS + 10, updated=10)
    assert long.waiting_long


@pytest.mark.parametrize(
    ("status", "stage"),
    [
        (RunStatus.RUNNING, Stage.PREPARE),
        (RunStatus.PAUSED, Stage.PREPARE),
        (RunStatus.FAILED, Stage.PREPARE),
    ],
)
def test_queued_time_only_applies_while_waiting(status: RunStatus, stage: Stage) -> None:
    p = _build(status, stage, [], now=LONG_WAIT_SECONDS * 2, updated=0)
    assert p.queued_seconds is None
    assert not p.waiting_long


@pytest.mark.parametrize(
    ("multi_user", "role", "admin", "write"),
    [
        (False, None, True, True),
        (True, "admin", True, True),
        (True, "reviewer", False, True),
        (True, "viewer", False, False),
        (True, None, False, False),
    ],
)
def test_progress_roles_follow_what_the_user_may_do(
    multi_user: bool, role: str | None, admin: bool, write: bool
) -> None:
    from types import SimpleNamespace

    from voxint.api.routers.editor import _progress_roles

    request = SimpleNamespace(
        app=SimpleNamespace(state=SimpleNamespace(settings=SimpleNamespace(voxint_multi_user=multi_user))),
        state=SimpleNamespace(current_user=SimpleNamespace(role=role) if role else None),
    )
    assert _progress_roles(request) == {  # type: ignore[arg-type]
        "progress_is_admin": admin,
        "progress_can_write": write,
    }
