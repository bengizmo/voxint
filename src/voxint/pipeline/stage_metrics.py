"""Per-attempt metrics a stage body records on its own ``StageRun``.

Stage bodies take ``(session, run_id)`` and never see their claim row, so a
body that wants to record something about this attempt (the ASR batch sizes and
out-of-memory retry of #838, for one) parks it on the stage session with
:func:`record_stage_metric`. The engine reads it back with
:func:`take_stage_metrics` and merges it into ``StageRun.metrics`` in the same
transaction that completes the claim. A failed attempt rolls back and its
recorded metrics are discarded with it, so a stored entry always describes the
attempt that produced the stage's committed result.
"""

from typing import Any

from sqlalchemy.orm import Session

from voxint.pipeline.model_identity import METRICS_KEY as MODEL_IDENTITY_KEY

_SESSION_INFO_KEY = "voxint.stage_metrics"

# Keys the engine itself writes on StageRun.metrics. A stage can never record
# under them, and the engine never lets a recorded key replace one.
RESERVED_KEYS = frozenset({MODEL_IDENTITY_KEY})


def record_stage_metric(session: Session, key: str, value: dict[str, Any]) -> None:
    """Record ``value`` under ``key`` for the attempt running in ``session``.

    Raises ValueError for an engine-owned key (``model_identity``).
    """
    if key in RESERVED_KEYS:
        raise ValueError(f"stage metrics key {key!r} is reserved for the engine")
    session.info.setdefault(_SESSION_INFO_KEY, {})[key] = value


def take_stage_metrics(session: Session) -> dict[str, Any]:
    """Remove and return everything recorded on ``session`` (empty if none)."""
    recorded = session.info.pop(_SESSION_INFO_KEY, None)
    return dict(recorded) if isinstance(recorded, dict) else {}
