"""Runs-page AI clean-up state (UX audit P8).

Switched off is the operator's choice and never raises a banner; switched on
with no model to run it on is a real problem and does.
"""

from __future__ import annotations

import pytest

from voxint.api.routers.jobs import AiCleanupState, _detect_degraded, ai_cleanup_state


@pytest.mark.parametrize(
    ("enabled", "has_model", "budget_ok", "expected"),
    [
        (False, False, True, AiCleanupState.OFF),
        (False, True, True, AiCleanupState.OFF),
        (False, True, False, AiCleanupState.OFF),
        (True, True, True, AiCleanupState.READY),
        (True, False, True, AiCleanupState.NO_MODEL),
        # No model is the first thing to fix, so it wins over the budget.
        (True, False, False, AiCleanupState.NO_MODEL),
        (True, True, False, AiCleanupState.BUDGET_TOO_LONG),
    ],
)
def test_ai_cleanup_state(
    enabled: bool, has_model: bool, budget_ok: bool, expected: AiCleanupState
) -> None:
    assert (
        ai_cleanup_state(enabled=enabled, has_model=has_model, budget_ok=budget_ok)
        is expected
    )


@pytest.mark.parametrize("state", [AiCleanupState.OFF, AiCleanupState.READY, None])
def test_off_or_ready_raises_no_banner(state: AiCleanupState | None) -> None:
    assert _detect_degraded([("transcription", True)], ai_cleanup=state) == []


def test_on_without_a_model_warns_and_points_at_ai_settings() -> None:
    (banner,) = _detect_degraded([("transcription", True)], ai_cleanup=AiCleanupState.NO_MODEL)
    assert banner.name == "enrichment"
    assert banner.consequence == "AI clean-up has no model to use."
    assert banner.action_url == "/settings/ai"
    assert "\u2014" not in banner.detail


def test_service_banners_keep_the_status_page_action() -> None:
    (banner,) = _detect_degraded([("transcription", False)], ai_cleanup=None)
    assert banner.action_url == "/settings/status"
    assert banner.action_label == "View system status"


def test_budget_too_long_warns_that_every_run_skips_clean_up() -> None:
    """Review of UX batch 2: the worker's per-run guard skips clean-up on every run
    when the budget no longer fits the stage lease, so the page must say so."""
    (banner,) = _detect_degraded(
        [("transcription", True)], ai_cleanup=AiCleanupState.BUDGET_TOO_LONG
    )
    assert banner.consequence == "AI clean-up is skipped on every run."
    assert "LLM_RUN_BUDGET_SECONDS" in banner.detail
    assert "STAGE_LEASE_SECONDS" in banner.detail
    assert banner.action_url == "/settings/ai"
    assert banner.admin_place == "Settings > AI"
    assert "\u2014" not in banner.detail
