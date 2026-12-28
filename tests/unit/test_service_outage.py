"""One plain-words banner for down model services (#893).

Runs, Home, the Media upload panel and the editor's run-progress card all
render the record ``routers/jobs.py`` builds, so the copy and its selection
rules are pinned here once.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from voxint.api.resource_status import ResourceSnapshot, ServiceResourceView
from voxint.api.routers import jobs
from voxint.api.routers.deps import templates
from voxint.api.routers.jobs import (
    current_service_outage,
    down_model_services,
    model_service_outage,
)
from voxint.config import Settings
from voxint.db.models import Stage

ALL = ("transcription", "diarization", "speaker embedding")


def _services(*down: str) -> list[tuple[str, bool]]:
    return [(name, name not in down) for name in ALL]


def test_down_services_come_back_in_pipeline_order_without_expected_stops() -> None:
    services = [("speaker embedding", False), ("transcription", False), ("diarization", True)]
    assert down_model_services(services) == ("transcription", "speaker embedding")
    assert down_model_services(
        services, expected_stop_services=frozenset({"transcription"})
    ) == ("speaker embedding",)
    # Services that are not model services never count.
    assert down_model_services([("postgres", False)]) == ()


def test_one_down_service_reads_in_the_singular() -> None:
    outage = model_service_outage(down_model_services(_services("transcription")))
    assert outage is not None
    assert outage.consequence == "Transcription is paused."
    assert outage.detail == (
        "The transcription service is not ready. Runs retry for a few minutes, then stop"
        " before they are transcribed. Try them again once it is back."
    )
    assert outage.stage == Stage.TRANSCRIBE.value
    assert outage.action_url == "/settings/status"


def test_every_down_service_shares_one_banner() -> None:
    outage = model_service_outage(down_model_services(_services(*ALL)))
    assert outage is not None
    assert outage.name == "transcription"
    assert outage.detail.startswith(
        "The transcription, voice separation and speaker matching services are not ready."
    )
    assert outage.detail.endswith("Try them again once they are back.")


def test_diarization_down_says_runs_are_transcribed_first() -> None:
    outage = model_service_outage(down_model_services(_services("diarization")))
    assert outage is not None
    assert outage.consequence == "Voice separation is paused."
    assert outage.detail.endswith(
        "Runs are transcribed, then retry for a few minutes and stop before speakers"
        " are identified. Try them again once it is back."
    )


def test_from_stage_keeps_only_services_a_run_still_needs() -> None:
    down = down_model_services(_services("transcription", "speaker embedding"))
    later = model_service_outage(down, from_stage=Stage.DIARIZE_EMBED)
    assert later is not None
    assert later.consequence == "Speaker matching is paused."
    assert "transcription" not in later.detail
    assert model_service_outage(("transcription",), from_stage=Stage.DIARIZE_EMBED) is None
    assert model_service_outage(("transcription",), from_stage=Stage.ACQUIRE) is not None
    assert model_service_outage(("diarization",), from_stage=Stage.ENHANCE_MATCH) is None


def test_nothing_down_means_no_banner() -> None:
    assert model_service_outage(()) is None


@pytest.mark.parametrize("outage_role", [None, ""])
def test_banner_partial_role(outage_role: str | None) -> None:
    outage = model_service_outage(("transcription",))
    template = templates.env.get_template("fragments/_service_outage.html")
    shell = {"can_open_settings": False}
    if outage_role is None:
        html = template.render(outage=outage, shell=shell)
        assert 'role="alert"' in html
    else:
        html = template.render(outage=outage, shell=shell, outage_role=outage_role)
        assert "role=" not in html
    # Roles that cannot open Settings get the ask-an-admin line, not a link.
    assert "Ask an admin to check the Status page in Settings." in html
    assert "/settings/status" not in html
    assert "\u2014" not in html


def _snapshot(*down: str) -> ResourceSnapshot:
    return ResourceSnapshot(
        gpus=(),
        services=tuple(
            ServiceResourceView(
                name=name,
                up=name not in down,
                device=None,
                telemetry_available=False,
                gpu_uuid=None,
                admission=None,
                cpu=None,
            )
            for name in ALL
        ),
        collected_age_seconds=0.0,
    )


def test_current_outage_reads_the_cached_snapshot(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    settings = Settings(_env_file=None, media_root=tmp_path)  # type: ignore[call-arg]
    snapshot = _snapshot("transcription")
    monkeypatch.setattr(jobs, "collect_resource_status_or_empty", lambda s: snapshot)
    # GPU sharing off: no phase read, so no session is needed.
    outage = current_service_outage(None, settings)  # type: ignore[arg-type]
    assert outage is not None and outage.name == "transcription"
    snapshot = _snapshot()
    assert current_service_outage(None, settings) is None  # type: ignore[arg-type]
    # Failed telemetry (an empty snapshot) claims nothing.
    snapshot = ResourceSnapshot(gpus=(), services=(), collected_age_seconds=0.0)
    assert current_service_outage(None, settings) is None  # type: ignore[arg-type]


def test_current_outage_excuses_services_gpu_sharing_stopped(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A service GPU sharing stopped on purpose (no answer at all, fresh phase)
    is not reported down; runs stay queued for the GPU instead (#748, #893)."""
    from voxint.gpu_phase.state import GpuPhase
    from voxint.gpu_phase.visibility import GpuSharingState

    settings = Settings(_env_file=None, media_root=tmp_path)  # type: ignore[call-arg]
    stopped = ResourceSnapshot(
        gpus=(),
        services=tuple(
            ServiceResourceView(
                name=name,
                up=False,
                device=None,
                telemetry_available=False,
                gpu_uuid=None,
                admission=None,
                cpu=None,
                not_running=name != "transcription",
            )
            for name in ALL
        ),
        collected_age_seconds=0.0,
    )
    monkeypatch.setattr(jobs, "collect_resource_status_or_empty", lambda s: stopped)
    monkeypatch.setattr(
        "voxint.gpu_phase.visibility.read_state",
        lambda session, settings: GpuSharingState(phase=GpuPhase.LLM, stale_since=None),
    )
    outage = current_service_outage(None, settings)  # type: ignore[arg-type]
    # The transcriber answered with an error, so it is still reported; the two
    # stopped on purpose are not.
    assert outage is not None
    assert outage.detail.startswith("The transcription service is not ready.")
