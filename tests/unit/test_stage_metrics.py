"""The stage-metrics hand-off between a stage body and the engine (#838)."""

from sqlalchemy.orm import Session

from voxint.pipeline.stage_metrics import record_stage_metric, take_stage_metrics


def test_take_without_records_is_empty() -> None:
    assert take_stage_metrics(Session()) == {}


def test_records_are_taken_once() -> None:
    session = Session()
    record_stage_metric(session, "asr_batching", {"attempts": 1})
    record_stage_metric(session, "other", {"x": 2})
    record_stage_metric(session, "asr_batching", {"attempts": 2})  # last write wins
    assert take_stage_metrics(session) == {"asr_batching": {"attempts": 2}, "other": {"x": 2}}
    assert take_stage_metrics(session) == {}


def test_records_survive_rollback_until_taken() -> None:
    # The engine relies on taking them explicitly on the failure path.
    session = Session()
    record_stage_metric(session, "asr_batching", {"attempts": 1})
    session.rollback()
    assert take_stage_metrics(session) == {"asr_batching": {"attempts": 1}}


def test_engine_owned_keys_cannot_be_recorded() -> None:
    import pytest

    session = Session()
    with pytest.raises(ValueError, match="reserved"):
        record_stage_metric(session, "model_identity", {"asr": {}})
    assert take_stage_metrics(session) == {}
