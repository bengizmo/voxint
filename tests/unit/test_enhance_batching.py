"""enhance_match internals: batching, hint selection, retry/circuit/budget —
pure objects, no database, no network."""

import uuid

import pytest

from tests.fakes import FakeLLM
from voxint.clients.base import (
    EnhancementBatchResult,
    EnhancementRequestSegment,
    SpeakerNameHint,
)
from voxint.clients.llm import LLMError
from voxint.db.models import TranscriptSegment
from voxint.pipeline.enhancement_outcome import EnhancementOutcome, index_ranges
from voxint.pipeline.stages.context import LLMPolicy
from voxint.pipeline.stages.enhance_match import _build_batches, _enhance, _select_hints

RUN_ID = uuid.uuid4()


def seg(index: int, text: str, label: str | None = "SPEAKER_00") -> TranscriptSegment:
    return TranscriptSegment(
        pipeline_run_id=RUN_ID,
        segment_index=index,
        start_seconds=float(index),
        end_seconds=float(index + 1),
        raw_text=text,
        diarization_label=label,
    )


# -------------------------------------------------------------------- batching


def test_batches_bounded_by_segment_count() -> None:
    policy = LLMPolicy(batch_max_segments=2, batch_max_chars=10_000)
    batches = _build_batches([seg(i, "x") for i in range(5)], policy)
    assert [len(b) for b in batches] == [2, 2, 1]
    # contiguity preserved
    assert [s.segment_index for b in batches for s in b] == [0, 1, 2, 3, 4]


def test_batches_bounded_by_chars() -> None:
    policy = LLMPolicy(batch_max_segments=100, batch_max_chars=10)
    batches = _build_batches([seg(0, "aaaa"), seg(1, "bbbb"), seg(2, "cccc")], policy)
    assert [len(b) for b in batches] == [2, 1]


def test_oversized_segment_travels_alone() -> None:
    policy = LLMPolicy(batch_max_segments=100, batch_max_chars=10)
    batches = _build_batches([seg(0, "y" * 50), seg(1, "z")], policy)
    assert [len(b) for b in batches] == [1, 1]


# -------------------------------------------------------------- hint selection


def hint(label: str, name: str, kind: str) -> SpeakerNameHint:
    return SpeakerNameHint(diarization_label=label, name=name, kind=kind)


def test_self_introduction_beats_other() -> None:
    chosen = _select_hints(
        [hint("A", "Misheard", "other"), hint("A", "Jane", "self"), hint("B", "Bob", "other")]
    )
    assert [(p.diarization_label, p.proposed_name) for p in chosen] == [
        ("A", "Jane"),
        ("B", "Bob"),
    ]


def test_earliest_wins_within_kind_and_self_not_displaced() -> None:
    chosen = _select_hints(
        [hint("A", "First", "self"), hint("A", "Second", "self"), hint("A", "Later", "other")]
    )
    assert [(p.diarization_label, p.proposed_name) for p in chosen] == [("A", "First")]


def test_unusable_names_dropped() -> None:
    assert _select_hints([hint("A", "   ", "self"), hint("B", "x" * 500, "self")]) == ()


# ------------------------------------------------- retry / circuit / budget


class ScriptedLLM:
    """Raises for the scripted number of leading calls, then succeeds."""

    def __init__(self, failures: int) -> None:
        self.failures = failures
        self.calls = 0

    def enhance_segments(
        self,
        segments: tuple[EnhancementRequestSegment, ...],
        context: str,
        *,
        name_attribution_context: str = "",
        want_name_hints: bool = True,
    ) -> EnhancementBatchResult:
        self.calls += 1
        if self.calls <= self.failures:
            raise LLMError("scripted failure")
        return EnhancementBatchResult(
            enhanced={s.segment_index: s.text.upper() for s in segments}
        )


def test_enhance_forwards_name_attribution_context_to_every_batch() -> None:
    # The #11 pack fragment must reach the client on every batch call, not just
    # the first — a run's attribution guidance holds for the whole transcript.
    llm = FakeLLM()
    policy = LLMPolicy(batch_max_segments=1, batch_max_chars=10_000)
    _enhance(
        llm,
        policy,
        "astronomy context",
        [seg(0, "hello"), seg(1, "world")],
        RUN_ID,
        name_attribution_context="Anchor the recurring host.",
    )
    assert llm.attribution_contexts == ["Anchor the recurring host.", "Anchor the recurring host."]
    assert llm.contexts == ["astronomy context", "astronomy context"]


def test_enhance_defaults_attribution_context_to_empty() -> None:
    llm = FakeLLM()
    _enhance(llm, LLMPolicy(), "", [seg(0, "hi")], RUN_ID)
    assert llm.attribution_contexts == [""]


def one_per_batch(**overrides: float | int) -> LLMPolicy:
    defaults: dict[str, float | int] = {"batch_max_segments": 1, "attempts_per_batch": 2}
    return LLMPolicy(**{**defaults, **overrides})  # type: ignore[arg-type]


def test_retry_recovers_single_batch() -> None:
    llm = ScriptedLLM(failures=1)
    segments = [seg(0, "hello")]
    _enhance(llm, one_per_batch(), "", segments, RUN_ID)
    assert llm.calls == 2
    assert segments[0].enhanced_text == "HELLO"


def test_failed_batch_leaves_null_but_later_batches_proceed() -> None:
    llm = ScriptedLLM(failures=2)  # batch 0 exhausts both attempts
    segments = [seg(0, "a"), seg(1, "b")]
    _enhance(llm, one_per_batch(), "", segments, RUN_ID)
    assert segments[0].enhanced_text is None
    assert segments[1].enhanced_text == "B"


def test_circuit_opens_after_consecutive_failures() -> None:
    llm = ScriptedLLM(failures=100)
    segments = [seg(i, "t") for i in range(10)]
    _enhance(llm, one_per_batch(consecutive_failure_limit=3), "", segments, RUN_ID)
    # 3 failed batches x 2 attempts, then the circuit opens — no further calls.
    assert llm.calls == 6
    assert all(s.enhanced_text is None for s in segments)


def test_budget_exhaustion_stops_before_any_call() -> None:
    llm = ScriptedLLM(failures=0)
    segments = [seg(0, "t")]
    _enhance(llm, one_per_batch(run_budget_seconds=-1.0), "", segments, RUN_ID)
    assert llm.calls == 0
    assert segments[0].enhanced_text is None


# ------------------------------------------------- recorded outcome (#769)


def test_outcome_of_a_full_pass_is_complete() -> None:
    segments = [seg(i, "t") for i in range(3)]
    _, outcome = _enhance(ScriptedLLM(failures=0), one_per_batch(), "", segments, RUN_ID)
    assert (outcome.batches_total, outcome.batches_succeeded, outcome.batches_failed) == (3, 3, 0)
    assert outcome.complete and outcome.stopped is None and outcome.unprocessed == ()


def test_outcome_counts_an_isolated_failed_batch_without_a_stop() -> None:
    segments = [seg(0, "a"), seg(1, "b"), seg(2, "c")]
    _, outcome = _enhance(ScriptedLLM(failures=2), one_per_batch(), "", segments, RUN_ID)
    assert (outcome.segments_succeeded, outcome.segments_failed, outcome.segments_skipped) == (
        2, 1, 0,
    )
    assert outcome.stopped is None and not outcome.complete
    assert outcome.unprocessed == ((0, 0),)


def test_outcome_records_the_circuit_and_the_skipped_tail() -> None:
    segments = [seg(i, "t") for i in range(10)]
    _, outcome = _enhance(
        ScriptedLLM(failures=100), one_per_batch(consecutive_failure_limit=3), "", segments,
        RUN_ID,
    )
    assert outcome.stopped == "circuit"
    assert (outcome.batches_failed, outcome.batches_skipped) == (3, 7)
    assert (outcome.segments_failed, outcome.segments_skipped) == (3, 7)
    assert outcome.unprocessed == ((0, 9),)


def test_outcome_records_the_budget_stop() -> None:
    _, outcome = _enhance(
        ScriptedLLM(failures=0), one_per_batch(run_budget_seconds=-1.0), "", [seg(0, "t")],
        RUN_ID,
    )
    assert outcome.stopped == "budget" and outcome.segments_skipped == 1


def test_outcome_counts_segments_by_batch_and_round_trips() -> None:
    policy = LLMPolicy(batch_max_segments=2, batch_max_chars=10_000, attempts_per_batch=1)
    segments = [seg(i, "t") for i in range(5)]
    _, outcome = _enhance(ScriptedLLM(failures=1), policy, "", segments, RUN_ID)
    assert outcome.batches_total == 3 and outcome.segments_total == 5
    assert (outcome.segments_succeeded, outcome.segments_failed) == (3, 2)
    assert outcome.unprocessed == ((0, 1),)
    assert EnhancementOutcome.from_metrics(outcome.as_metrics()) == outcome


@pytest.mark.parametrize(
    "data",
    [
        None,
        {},
        {"version": 2},
        {"version": 1, "batches": {"total": 1, "succeeded": 1, "failed": 0}},
        {
            "version": 1, "batches": {"total": 1, "succeeded": 2, "failed": 0},
            "segments": {"total": 1, "succeeded": 1, "failed": 0},
            "stopped": None, "unprocessed": [],
        },
        {
            "version": 1, "batches": {"total": 1, "succeeded": 1, "failed": 0},
            "segments": {"total": 1, "succeeded": 1, "failed": 0},
            "stopped": "tired", "unprocessed": [],
        },
        {
            "version": 1, "batches": {"total": 1, "succeeded": True, "failed": 0},
            "segments": {"total": 1, "succeeded": 1, "failed": 0},
            "stopped": None, "unprocessed": [],
        },
    ],
)
def test_malformed_records_read_as_no_record(data: object) -> None:
    assert EnhancementOutcome.from_metrics(data) is None


def _with_ranges(unprocessed: list[list[int]], total: int = 10) -> dict[str, object]:
    return {
        "version": 1, "batches": {"total": 2, "succeeded": 1, "failed": 1},
        "segments": {"total": total, "succeeded": 5, "failed": 5},
        "stopped": None, "unprocessed": unprocessed,
    }


@pytest.mark.parametrize(
    "unprocessed, total",
    [
        ([[7, 3]], 10),  # inverted
        ([[-1, 4]], 10),  # negative
        ([[5, 10]], 10),  # past the last segment (indexes run 0..total-1)
        ([[10, 10]], 10),
        ([[0, 4], [9, 2]], 10),  # one bad range rejects the whole record
        ([[0, 10**30]], 10**30 + 1),  # beyond any INTEGER segment_index
        ([[0, 2**31 - 1]], 2**31),
        ([[0, 1.5]], 10),  # non-integer endpoint
    ],
)
def test_out_of_bounds_ranges_reject_the_record(
    unprocessed: list[list[int]], total: int
) -> None:
    # #830: the public API binds these endpoints in a query and reports their
    # size, so a range that cannot describe this pass reads as no record.
    assert EnhancementOutcome.from_metrics(_with_ranges(unprocessed, total)) is None


def test_in_bounds_ranges_parse() -> None:
    outcome = EnhancementOutcome.from_metrics(_with_ranges([[0, 0], [5, 9]]))
    assert outcome is not None and outcome.unprocessed == ((0, 0), (5, 9))


def test_index_ranges_collapse_runs() -> None:
    assert index_ranges([5, 1, 2, 3, 9, 2]) == ((1, 3), (5, 5), (9, 9))
    assert index_ranges([]) == ()
