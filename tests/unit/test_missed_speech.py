"""The "possible missed speech" check (#837), app side.

The ASR client parses the whisper service's additive ``missed_speech`` field
leniently when absent and strictly when present: a malformed result is
reported (``missed_speech_error``) and never fails the transcription. The
console reads the stored check back and projects flagged windows onto lines
by time overlap (the projection itself is tested in
frontend/src/lib/missed-speech.test.ts).
"""

import copy
from pathlib import Path
from typing import Any

import httpx
import pytest

from voxint.api.missed_speech import FlaggedWindow, island_windows, parse_stored
from voxint.clients.asr import HttpASRClient
from voxint.clients.base import MissedSpeechCheck, MissedSpeechWindow

MEDIA_ROOT = Path("/data/media")
AUDIO = MEDIA_ROOT / "runs/abc/normalized.wav"


def _client(body: dict[str, Any]) -> HttpASRClient:
    http = httpx.Client(
        base_url="http://test",
        transport=httpx.MockTransport(lambda r: httpx.Response(200, json=body)),
    )
    return HttpASRClient("http://test", MEDIA_ROOT, timeout_seconds=5.0, client=http)


def _window(index: int, **overrides: Any) -> dict[str, Any]:
    window: dict[str, Any] = {
        "window_index": index,
        "start_seconds": 30.0 * index,
        "end_seconds": 30.0 * index + 29.5,
        "speech_seconds": 28.0,
        "word_count": 80,
        "words_per_speech_second": 2.857,
        "lead_gap_seconds": 0.1,
        "tail_gap_seconds": 0.4,
        "reasons": [],
        "gap_edges": [],
    }
    window.update(overrides)
    return window


CHECK: dict[str, Any] = {
    "detector_version": 1,
    "vad_plan_version": "fw-1.2.1-batched-v1",
    "thresholds": {
        "min_words_per_speech_second": 1.5,
        "min_speech_seconds": 3.0,
        "long_edge_gap_seconds": 3.0,
    },
    "windows": [
        _window(0),
        _window(
            1,
            word_count=7,
            words_per_speech_second=0.25,
            lead_gap_seconds=12.66,
            reasons=["low_word_rate", "long_edge_gap"],
            gap_edges=["lead"],
        ),
        _window(2, tail_gap_seconds=3.9, reasons=["long_edge_gap"], gap_edges=["tail"]),
    ],
}


def _body(check: object = None, *, present: bool = True) -> dict[str, Any]:
    body: dict[str, Any] = {
        "language": "en",
        "segments": [{"start_seconds": 0.0, "end_seconds": 1.0, "text": "hi"}],
        # A terms request must report the prompt it decoded with (#743).
        "initial_prompt_used": "Ada",
    }
    if present:
        body["missed_speech"] = check
    return body


# --- client parsing ------------------------------------------------------------


def test_absent_field_means_the_check_did_not_run() -> None:
    result = _client(_body(present=False)).transcribe(AUDIO)
    assert result.missed_speech is None
    assert result.missed_speech_error is None


def test_well_formed_check_is_parsed_and_stored_whole() -> None:
    result = _client(_body(CHECK)).transcribe(AUDIO, prompt_terms=("Ada",))
    check = result.missed_speech
    assert isinstance(check, MissedSpeechCheck)
    assert result.missed_speech_error is None
    assert check.detector_version == 1
    assert check.windows[1] == MissedSpeechWindow(
        window_index=1,
        start_seconds=30.0,
        end_seconds=59.5,
        speech_seconds=28.0,
        word_count=7,
        words_per_speech_second=0.25,
        lead_gap_seconds=12.66,
        tail_gap_seconds=0.4,
        reasons=("low_word_rate", "long_edge_gap"),
        gap_edges=("lead",),
    )
    # The stored metric keeps every window, flagged or not, field for field.
    assert check.as_metrics() == {"v": 1, "status": "checked", **CHECK}


def _broken(mutate: Any) -> dict[str, Any]:
    check = copy.deepcopy(CHECK)
    mutate(check)
    return check


MALFORMED = {
    "null": None,
    "not an object": [1, 2],
    "no version": _broken(lambda c: c.pop("detector_version")),
    "bool version": _broken(lambda c: c.update(detector_version=True)),
    "empty plan version": _broken(lambda c: c.update(vad_plan_version="")),
    "no thresholds": _broken(lambda c: c.update(thresholds={})),
    "string threshold": _broken(lambda c: c["thresholds"].update(min_speech_seconds="3")),
    "windows not a list": _broken(lambda c: c.update(windows={})),
    "out of order": _broken(lambda c: c["windows"].reverse()),
    "reasons not a list": _broken(lambda c: c["windows"][0].update(reasons="low_word_rate")),
    "reason not a string": _broken(lambda c: c["windows"][0].update(reasons=[1])),
    "gap without edges": _broken(lambda c: c["windows"][2].update(gap_edges=[])),
    "gap with only unknown edges": _broken(
        lambda c: c["windows"][2].update(gap_edges=["middle"])
    ),
    "edges without gap": _broken(lambda c: c["windows"][0].update(gap_edges=["lead"])),
    # JSON integers too large for a float (#837 review): float() raises
    # OverflowError, which must read as malformed, never fail the run.
    "huge threshold": _broken(lambda c: c["thresholds"].update(min_speech_seconds=10**400)),
    "huge start": _broken(lambda c: c["windows"][0].update(start_seconds=10**400)),
    "huge rate": _broken(lambda c: c["windows"][1].update(words_per_speech_second=10**400)),
    "huge gap": _broken(lambda c: c["windows"][1].update(lead_gap_seconds=-(10**400))),
    "end before start": _broken(lambda c: c["windows"][0].update(end_seconds=-1.0)),
    "zero speech": _broken(lambda c: c["windows"][0].update(speech_seconds=0.0)),
    "negative words": _broken(lambda c: c["windows"][0].update(word_count=-1)),
    "string words": _broken(lambda c: c["windows"][0].update(word_count="80")),
    "window not an object": _broken(lambda c: c["windows"].append("x")),
}


@pytest.mark.parametrize("bad", MALFORMED.values(), ids=MALFORMED.keys())
def test_malformed_check_is_reported_not_fatal(
    bad: object, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level("WARNING", logger="voxint.clients.asr"):
        result = _client(_body(bad)).transcribe(AUDIO, prompt_terms=("Ada",))
    assert result.missed_speech is None
    assert result.missed_speech_error
    # The transcription itself is untouched.
    assert result.segments[0].text == "hi"
    assert "ignoring a malformed whisper missed_speech result" in caplog.text


def test_unknown_reasons_and_edges_are_dropped_keeping_the_known_ones() -> None:
    """Forward compatibility: a newer service may add a reason. An older app
    keeps the flags it knows instead of storing the whole check as malformed."""
    check = copy.deepcopy(CHECK)
    check["windows"][1]["reasons"] = ["prompt_echo", "low_word_rate", "low_word_rate"]
    check["windows"][1]["gap_edges"] = ["lead"]  # used by the unknown reason
    check["windows"][2]["gap_edges"] = ["middle", "tail"]
    result = _client(_body(check)).transcribe(AUDIO, prompt_terms=("Ada",))
    assert result.missed_speech_error is None
    assert result.missed_speech is not None
    windows = result.missed_speech.windows
    assert windows[1].reasons == ("low_word_rate",)
    assert windows[1].gap_edges == ()  # no known reason uses them
    assert windows[2].reasons == ("long_edge_gap",)
    assert windows[2].gap_edges == ("tail",)
    assert parse_stored(result.missed_speech.as_metrics()).flagged == (  # type: ignore[union-attr]
        FlaggedWindow(30.0, 59.5),
    )


# --- reading the stored check back ------------------------------------------------


def test_stored_check_keeps_only_the_shown_reason() -> None:
    stored = {"v": 1, "status": "checked", **CHECK}
    check = parse_stored(stored)
    assert check is not None
    assert check.status == "checked"
    assert check.windows_checked == 3
    # long_edge_gap alone (window 2) is recorded, never shown.
    assert check.flagged == (FlaggedWindow(30.0, 59.5),)
    assert island_windows(check) == [{"start": 30.0, "end": 59.5}]


def test_no_entry_reads_as_not_run() -> None:
    assert parse_stored(None) is None
    assert island_windows(None) == []


@pytest.mark.parametrize(
    "entry",
    [
        {"v": 1, "status": "malformed", "error": "missed_speech must be an object"},
        "junk",
        {"v": 2, "status": "checked", "windows": []},
        {"v": 1, "status": "checked", "windows": "x"},
        {"v": 1, "status": "checked", "windows": [{"reasons": ["low_word_rate"]}]},
        # A stored integer too large for a float must not break page rendering.
        {
            "v": 1,
            "status": "checked",
            "windows": [
                {"reasons": ["low_word_rate"], "start_seconds": 10**400, "end_seconds": 10**401}
            ],
        },
        {
            "v": 1,
            "status": "checked",
            "windows": [
                {"reasons": ["low_word_rate"], "start_seconds": 1.0, "end_seconds": 10**400}
            ],
        },
    ],
)
def test_malformed_or_damaged_entry_flags_nothing(entry: object) -> None:
    check = parse_stored(entry)
    assert check is not None
    assert check.status == "malformed"
    assert check.flagged == ()
    assert island_windows(check) == []
