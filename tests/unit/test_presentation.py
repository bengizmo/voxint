"""Pure display helpers for the operator console (issue #56) — no DB."""

import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

import pytest

from voxint.api.home_query import ActivityItem
from voxint.api.presentation import (
    confidence_band,
    disambiguated_media_labels,
    folder_display_name,
    folder_label,
    format_age,
    format_duration,
    format_size,
    format_total_duration,
    friendly_media_label,
    humanize_stage,
    humanize_stage_progress,
    humanize_status,
    is_media_root_path,
    total_duration_parts,
)

# ---- friendly_media_label ---------------------------------------------------


def test_friendly_label_prefers_title() -> None:
    assert friendly_media_label("City Council 2026", "/media/a1b2.mp3") == "City Council 2026"


def test_friendly_label_strips_whitespace_title() -> None:
    # A whitespace-only title must NOT render blank — it falls through to the path.
    assert friendly_media_label("  Padded Talk  ", "/x/y.mp3") == "Padded Talk"
    assert friendly_media_label("   ", "/media/interview.wav") == "interview.wav"


def test_friendly_label_falls_back_to_basename_keeping_extension() -> None:
    assert friendly_media_label(None, "/srv/media/2026/interview.mp3") == "interview.mp3"


def test_friendly_label_percent_decodes_only_the_basename() -> None:
    assert friendly_media_label(None, "/media/My%20Council%20Talk.mp3") == "My Council Talk.mp3"


def test_friendly_label_uuid_source_path_is_the_honest_basename() -> None:
    # A pre-#36 URL run with a uuid path and no title: show the uuid, don't invent.
    label = friendly_media_label(None, "/store/3f2a9c14-0b7e-4d21-9a1a-abc123def456")
    assert label == "3f2a9c14-0b7e-4d21-9a1a-abc123def456"


def test_friendly_label_trailing_slash_uses_last_real_segment() -> None:
    # A trailing slash is trimmed, so the last real segment still names the row.
    assert friendly_media_label(None, "/media/folder/") == "folder"


def test_friendly_label_root_only_path_never_empties() -> None:
    # Pathological all-separator input still yields a non-empty string.
    assert friendly_media_label(None, "/") == "/"


def test_friendly_label_handles_windows_separators() -> None:
    assert friendly_media_label(None, "C:\\recordings\\board.mp3") == "board.mp3"


def test_friendly_label_collapses_control_chars() -> None:
    assert friendly_media_label(None, "/m/we%0Aird%09name.mp3") == "we ird name.mp3"


def test_friendly_label_cleans_bidi_and_zero_width_in_title() -> None:
    # The title is the most externally-controlled string (a fetched URL title);
    # a bidi override (U+202E) or zero-width char must be stripped, not rendered.
    rlo, zwsp, bom = chr(0x202E), chr(0x200B), chr(0xFEFF)
    # Each invisible run collapses to a single space (never glues or vanishes
    # silently), and a trailing one is stripped.
    assert friendly_media_label(f"Talk{rlo}evil{zwsp}", "/x/y.mp3") == "Talk evil"
    # A newline in the title collapses to a single space, not a broken line.
    assert friendly_media_label("line1\nline2", "/x/y.mp3") == "line1 line2"
    # A title that is only invisibles falls through to the path.
    assert friendly_media_label(f"{zwsp}{bom}", "/x/real.mp3") == "real.mp3"


# ---- format_duration --------------------------------------------------------


@pytest.mark.parametrize(
    ("seconds", "expected"),
    [
        (None, "—"),
        (-5.0, "—"),
        (float("nan"), "—"),
        (float("inf"), "—"),
        (0.0, "0:00"),
        (9.0, "0:09"),
        (65.0, "1:05"),
        (600.0, "10:00"),
        (3599.0, "59:59"),
        (3600.0, "1:00:00"),
        (3661.0, "1:01:01"),
        (7325.4, "2:02:05"),
    ],
)
def test_format_duration(seconds: float | None, expected: str) -> None:
    assert format_duration(seconds) == expected


# ---- format_size ------------------------------------------------------------


@pytest.mark.parametrize(
    ("size_bytes", "expected"),
    [
        (None, "—"),
        (-1, "—"),
        (0, "0 B"),
        (512, "512 B"),
        (1023, "1023 B"),
        (1024, "1.0 KB"),
        (1536, "1.5 KB"),
        (1024 * 1024, "1.0 MB"),
        (int(412.37 * 1024 * 1024), "412.4 MB"),
        (1024**3, "1.0 GB"),
        # Terabyte-scale still reads in GB (no TB unit): honest, if large.
        (5 * 1024**4, "5120.0 GB"),
    ],
)
def test_format_size(size_bytes: int | None, expected: str) -> None:
    assert format_size(size_bytes) == expected


# ---- format_age -------------------------------------------------------------


def _ago(**kw: float) -> tuple[datetime, datetime]:
    now = datetime(2026, 8, 17, 12, 0, 0, tzinfo=UTC)
    return now - timedelta(**kw), now


@pytest.mark.parametrize(
    ("delta", "expected"),
    [
        ({"seconds": 5}, "just now"),
        ({"seconds": 59}, "just now"),
        ({"minutes": 1}, "1 minute ago"),
        ({"minutes": 3}, "3 minutes ago"),
        ({"hours": 1}, "1 hour ago"),
        ({"hours": 5}, "5 hours ago"),
        ({"days": 1}, "1 day ago"),
        ({"days": 6}, "6 days ago"),
        ({"days": 8}, "1 week ago"),
        ({"days": 20}, "2 weeks ago"),
        ({"days": 45}, "1 month ago"),
        ({"days": 200}, "6 months ago"),
        ({"days": 400}, "1 year ago"),
    ],
)
def test_format_age_buckets(delta: dict[str, float], expected: str) -> None:
    created_at, now = _ago(**delta)
    assert format_age(created_at, now=now) == expected


@pytest.mark.parametrize(
    ("delta", "expected"),
    [
        ({"seconds": 60}, "1 minute ago"),
        ({"minutes": 60}, "1 hour ago"),
        ({"hours": 24}, "1 day ago"),
        ({"days": 7}, "1 week ago"),
        ({"days": 30}, "1 month ago"),
        ({"days": 365}, "1 year ago"),
    ],
)
def test_format_age_bucket_boundaries(delta: dict[str, float], expected: str) -> None:
    # Lock the exact edge where each unit rolls over to the next.
    created_at, now = _ago(**delta)
    assert format_age(created_at, now=now) == expected


def test_format_age_future_is_just_now() -> None:
    # Clock skew: a future timestamp never renders a negative age.
    now = datetime(2026, 8, 17, 12, 0, 0, tzinfo=UTC)
    assert format_age(now + timedelta(minutes=5), now=now) == "just now"


def test_format_age_normalizes_naive_operands() -> None:
    # A naive created_at (or now) must not raise TypeError and 500 the listing;
    # it is treated as UTC.
    aware_now = datetime(2026, 8, 17, 12, 0, 0, tzinfo=UTC)
    naive_created = datetime(2026, 8, 17, 9, 0, 0)  # deliberately tz-naive
    assert format_age(naive_created, now=aware_now) == "3 hours ago"
    # A naive `now` is normalized too (both operands guarded).
    naive_now = datetime(2026, 8, 17, 12, 0, 0)
    assert format_age(datetime(2026, 8, 17, 10, 0, 0, tzinfo=UTC), now=naive_now) == (
        "2 hours ago"
    )


# ---- humanize_stage / humanize_status ---------------------------------------


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("acquire", "Acquire"),
        ("transcribe", "Transcribe"),
        ("diarize_embed", "Diarize & embed"),
        ("enhance_match", "Enhance & match"),
        ("finalize", "Finalize"),
    ],
)
def test_humanize_stage(value: str, expected: str) -> None:
    assert humanize_stage(value) == expected


def test_humanize_stage_progress_labels_every_stage() -> None:
    from voxint.db.models import Stage

    expected = {
        Stage.ACQUIRE: "Acquiring",
        Stage.PREPARE: "Preparing",
        Stage.TRANSCRIBE: "Transcribing",
        Stage.DIARIZE_EMBED: "Diarizing & embedding",
        Stage.ENHANCE_MATCH: "Enhancing & matching",
        Stage.FINALIZE: "Finalizing",
    }
    assert {stage: humanize_stage_progress(stage.value) for stage in Stage} == expected
    assert all(
        label.endswith("ing") or "ing &" in label for label in expected.values()
    )


def test_humanize_unknown_stage_progress_falls_back() -> None:
    assert humanize_stage_progress("new_future_stage") == "New future stage"


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("queued", "Queued"),
        ("completed", "Completed"),
        ("failed", "Failed"),
        ("awaiting_adjudication", "Awaiting adjudication"),
    ],
)
def test_humanize_status(value: str, expected: str) -> None:
    assert humanize_status(value) == expected


def test_humanized_label_differs_from_raw_css_class_key() -> None:
    # Guards the load-bearing invariant: the humanized text is display-only and
    # never equals the raw enum a template still uses in class="pill {value}".
    for value in ("awaiting_adjudication", "diarize_embed"):
        assert humanize_status(value) != value
        assert humanize_stage(value) != value


def test_humanize_unknown_value_degrades_gracefully() -> None:
    # A future enum value renders acceptably with no code change here.
    assert humanize_stage("new_future_stage") == "New future stage"


def test_humanize_empty_string_is_returned_verbatim() -> None:
    # Degenerate input never raises — it round-trips to itself.
    assert humanize_stage("") == ""
    assert humanize_status("") == ""


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (None, None),
        ("", None),
        ("interrupted: lease expired", "a processing step took too long"),
        ("interrupted: worker died mid-stage", "processing was interrupted by a restart"),
        ("FileNotFoundError: /data/media/clip.wav", "file not found"),
        ("No such file or directory: '/tmp/audio.mp3'", "file not found"),
        ('{"code": "file_not_found"}', "file not found"),
        ("ConnectionError: [Errno 111] Connection refused", "service unreachable"),
        ("httpx.ConnectError: server disconnected", "service unreachable"),
        ("ECONNREFUSED", "service unreachable"),
        ("All connection attempts failed", "service unreachable"),
        ("connect ECONNREFUSED 127.0.0.1:8000", "service unreachable"),
        ("downloaded file is empty", "downloaded file was empty"),
        ("AcquisitionError: URL acquisition timed out", "download failed"),
        ("empty audio track detected", "audio track was empty"),
        ("audio file was empty after decode", "audio track was empty"),
        ("cancelled before commit", "cancelled"),
        ("RuntimeError: something unusual happened", "RuntimeError: something unusual happened"),
        ("x" * 100, "x" * 77 + "…"),
        ("ValueError: bad audio\n", "ValueError: bad audio"),
        ("traceback line 1\ntraceback line 2\nValueError: actual", "ValueError: actual"),
        ("   \n  \n  ", None),
    ],
)
def test_humanize_error(error: str | None, expected: str | None) -> None:
    from voxint.api.presentation import humanize_error

    assert humanize_error(error) == expected


@pytest.mark.parametrize(
    ("errors", "label", "hint"),
    [
        (
            ["PermissionError: clip.wav", "Permission denied", "EACCES"],
            "file access denied",
            "Check read access to the recording and write access to the output folder.",
        ),
        (
            ["worker saturated", "service at capacity", "HTTP 429"],
            "service is busy",
            "Wait for current processing to finish, then retry.",
        ),
        (
            [
                "httpx.ConnectTimeout", "httpx.ReadTimeout", "httpx.WriteTimeout",
                "httpx.PoolTimeout", "TimeoutError", "subprocess.TimeoutExpired",
                "request timed out", "HTTP 408", "HTTP 504",
            ],
            "processing timed out",
            "Try again. If it keeps timing out, check service health and recording size.",
        ),
        (
            ["model_unavailable", "service unavailable", "HTTP 502", "HTTP 503", "Bad Gateway"],
            "service is unavailable",
            "Check that the required service has started and its model has loaded.",
        ),
        (
            ["No space left on device", "ENOSPC"],
            "storage is full",
            "Free space on the media or temporary storage volume, then retry.",
        ),
        (
            ["no decodable audio stream", "invalid_media"],
            "recording could not be read",
            "Check that the recording contains playable audio, or upload another copy.",
        ),
        (
            ["ffmpeg failed on clip.wav", "ffprobe failed on clip.wav"],
            "audio preparation failed",
            "Check that the recording plays correctly and try another copy.",
        ),
        (
            [
                "download command failed (exit 1)",
                "download command failed (exit -9)",
                "expected exactly one downloaded file, found 0",
                "expected exactly one downloaded file, found 12",
            ],
            "download failed",
            "Check that the link opens a single accessible recording, then retry.",
        ),
        (
            ["path_violation"],
            "recording location is not accessible",
            "Ask an administrator to check the media folder configuration.",
        ),
        (
            [
                "protocol_violation: The transcription service sent word timings that "
                "do not line up with its segments: 1 of 2 segments carry a word count",
            ],
            "transcription service sent inconsistent word timings",
            "No transcript was saved from this attempt. Check that the whisper service "
            "runs the same Voxint release as the rest of the stack, then retry.",
        ),
        (
            ["inference_failed"],
            "model processing failed",
            "Retry once. If it fails again, check the model service logs for details.",
        ),
    ],
)
def test_humanize_error_service_patterns(errors: list[str], label: str, hint: str) -> None:
    from voxint.api.presentation import humanize_error, normalize_error

    for error in errors:
        for raw in (error, error.swapcase()):
            assert humanize_error(raw) == label
            result = normalize_error(raw)
            assert result is not None
            assert result.label == label
            assert result.hint == hint
            assert result.raw == raw


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        ("CUDA out of memory: inference_failed", "GPU ran out of memory"),
        ("torch.cuda error: timed out", "GPU error"),
        ("ConnectionError: service unavailable", "service unreachable"),
        ("FileNotFoundError: ffprobe failed on clip.wav", "file not found"),
        ("HTTP 4290", "HTTP 4290"),
        ("not_invalid_media", "not_invalid_media"),
        ("unsaturated", "unsaturated"),
    ],
)
def test_humanize_error_pattern_precedence_and_boundaries(error: str, expected: str) -> None:
    from voxint.api.presentation import humanize_error

    assert humanize_error(error) == expected


@pytest.mark.parametrize(
    ("error", "label", "hint"),
    [
        (None, None, None),
        ("", None, None),
        ("interrupted: lease expired", "a processing step took too long",
         "Try again. If it keeps timing out, check that the model service is running."),
        ("ConnectionError: refused", "service unreachable",
         "A model service is down. Check that all of Voxint's services are running."),
        ("cancelled before commit", "cancelled", None),
        ("paused before commit", "paused", None),
        ("CUDA out of memory", "GPU ran out of memory",
         "Try a shorter recording or restart the model service."),
        # The whisper service's own text after its smaller-batch retry also
        # ran out of memory (#838), as the run records it.
        ("inference_failed: The GPU ran out of memory. A long vocabulary can increase "
         "memory use; a shorter one may help. Other programs using the same GPU can "
         "also cause this. (tried batch sizes 16 and 8: CUDA failed with error out of "
         "memory)",
         "GPU ran out of memory",
         "A long vocabulary can increase memory use; a shorter one may help. "
         "Other programs using the same GPU can also cause this."),
        ("inference_failed: The GPU ran out of memory. Other programs using the same "
         "GPU can cause this, and a smaller BATCH_SIZE may help. (tried batch sizes 16 "
         "and 8: CUDA failed with error out of memory)",
         "GPU ran out of memory",
         "Other programs using the same GPU can cause this, and a smaller "
         "BATCH_SIZE may help."),
        # An older whisper service's bare CTranslate2 text.
        ("inference_failed: Transcription failed: CUDA failed with error out of memory",
         "GPU ran out of memory",
         "Try a shorter recording or restart the model service."),
        ("torch.cuda.CudaError: device-side assert", "GPU error",
         "Restart the model service and retry."),
        ("StageDeferError: active operation in progress", "waiting on another operation",
         "Retry after the other operation finishes."),
        (
            "RuntimeError: something unusual happened",
            "RuntimeError: something unusual happened",
            None,
        ),
    ],
)
def test_normalize_error(error: str | None, label: str | None, hint: str | None) -> None:
    from voxint.api.presentation import normalize_error

    result = normalize_error(error)
    if label is None:
        assert result is None
    else:
        assert result is not None
        assert result.label == label
        assert result.hint == hint
        if error is not None:
            assert result.raw == error


def test_normalize_error_preserves_raw() -> None:
    from voxint.api.presentation import normalize_error

    raw = "FileNotFoundError: /data/media/clip.wav"
    result = normalize_error(raw)
    assert result is not None
    assert result.label == "file not found"
    assert result.raw == raw


def test_title_from_snapshot_reads_and_cleans() -> None:
    from voxint.api.presentation import title_from_snapshot

    assert title_from_snapshot({"title": "Plain"}) == "Plain"
    # Same cleaning as friendly_media_label: padding stripped, zero-width and
    # bidi controls removed (a tampered snapshot must not be the one console
    # title path that skips the strip).
    assert title_from_snapshot({"title": "  padded  "}) == "padded"
    assert title_from_snapshot({"title": "a​b‮c"}) == "a b c"


@pytest.mark.parametrize(
    "snapshot",
    [None, [], "str", 42, {}, {"title": None}, {"title": 7}, {"title": "   "},
     {"title": "​"}],
)
def test_title_from_snapshot_tolerates_tampered_snapshots(snapshot: object) -> None:
    from voxint.api.presentation import title_from_snapshot

    assert title_from_snapshot(snapshot) is None


# ---------------------------------------------------------------------------
# group_activity (home_query) — pure function, no DB
# ---------------------------------------------------------------------------

_NOW = datetime(2026, 8, 31, 12, 0, 0, tzinfo=UTC)

def _fail(title: str, error: str) -> ActivityItem:
    return ActivityItem(
        at=_NOW, kind="run_failed", title=title,
        source_path=title, run_id=__import__("uuid").uuid4(),
        error=error,
    )


def _start(title: str) -> ActivityItem:
    return ActivityItem(
        at=_NOW, kind="run_started", title=title,
        source_path=title, run_id=__import__("uuid").uuid4(),
    )


def test_group_activity_collapses_consecutive_identical() -> None:
    from voxint.api.home_query import GroupedActivityItem, group_activity

    items = [
        _fail("a", "ConnectionError: x"),
        _fail("b", "ConnectionError: y"),
        _start("c"),
        _fail("d", "FileNotFoundError: z"),
    ]
    grouped = group_activity(items)
    assert len(grouped) == 3
    g = grouped[0]
    assert isinstance(g, GroupedActivityItem)
    assert g.count == 2
    assert len(g.run_ids) == 2
    assert grouped[1].kind == "run_started"  # type: ignore[union-attr]
    assert grouped[2].kind == "run_failed"  # type: ignore[union-attr]


def test_group_activity_no_grouping_for_different_errors() -> None:
    from voxint.api.home_query import group_activity

    items = [
        _fail("a", "ConnectionError: x"),
        _fail("b", "FileNotFoundError: z"),
    ]
    grouped = group_activity(items)
    assert len(grouped) == 2


def test_group_activity_empty() -> None:
    from voxint.api.home_query import group_activity

    assert group_activity([]) == []


def test_group_activity_single_failure_not_grouped() -> None:
    from voxint.api.home_query import GroupedActivityItem, group_activity

    grouped = group_activity([_fail("a", "ConnectionError: x")])
    assert len(grouped) == 1
    assert not isinstance(grouped[0], GroupedActivityItem)


# ---- confidence_band --------------------------------------------------------


@pytest.mark.parametrize(
    ("score", "expected"),
    [
        (None, "unknown"),
        (float("nan"), "unknown"),
        (float("inf"), "unknown"),
        (1.0, "likely"),
        (0.95, "likely"),
        (0.80, "likely"),
        (0.79, "possible"),
        (0.50, "possible"),
        (0.49, "low"),
        (0.0, "low"),
        (-0.1, "low"),
    ],
)
def test_confidence_band(score: float | None, expected: str) -> None:
    assert confidence_band(score) == expected


# ---- folder_label -----------------------------------------------------------


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("incoming/episode-42.mp3", "incoming"),
        ("/data/media/interviews/ep42.wav", "interviews"),
        ("episode.mp3", None),
        ("a/b/c/d.wav", "c"),
        ("top/file.mp3", "top"),
        ("", None),
    ],
)
def test_folder_label(path: str, expected: str | None) -> None:
    assert folder_label(path) == expected


@pytest.mark.parametrize("month, label", list(enumerate(
    ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"),
    start=1,
)))
def test_format_recorded_date(month: int, label: str) -> None:
    from datetime import date

    from voxint.api.presentation import format_recorded_date

    assert format_recorded_date(date(2026, month, 2)) == f"2 {label} 2026"
    assert format_recorded_date(date(1999, 12, 31)) == "31 Dec 1999"
    assert format_recorded_date(date(1, 1, 1)) == "1 Jan 0001"


@pytest.mark.parametrize("snapshot", [
    None, [], "date", {}, {"recorded": 123}, {"recorded": "2026-10-02T10:00"},
    {"recorded": "2026-02-30"}, {"recorded": " "},
])
def test_recorded_from_snapshot_tolerates_tampering(snapshot: object) -> None:
    from voxint.api.presentation import recorded_from_snapshot

    assert recorded_from_snapshot(snapshot) is None


def test_recorded_from_snapshot() -> None:
    from datetime import date

    from voxint.api.presentation import recorded_from_snapshot

    assert recorded_from_snapshot({"recorded": "2026-10-02"}) == date(2026, 10, 2)
    assert recorded_from_snapshot({"recorded": " 2026-10-02 "}) == date(2026, 10, 2)


# ---- folder_display_name / is_media_root_path (UX audit B4) ----------------


@pytest.mark.parametrize("path", [".", " . ", ""])
def test_media_root_reads_as_media_folder(path: str) -> None:
    assert is_media_root_path(path)
    assert folder_display_name(path) == "Media folder"


@pytest.mark.parametrize("path", ["interviews", "2026/council", "./x", ".hidden"])
def test_registered_subfolder_keeps_its_path(path: str) -> None:
    assert not is_media_root_path(path)
    assert folder_display_name(path) == path


def test_no_folder_is_not_the_media_root() -> None:
    assert not is_media_root_path(None)


# ---- total_duration_parts / format_total_duration (UX audit B7) ------------


@pytest.mark.parametrize(
    "seconds, expected",
    [
        (None, ("0", "min")),
        (0.0, ("0", "min")),
        (-3.0, ("0", "min")),
        (float("nan"), ("0", "min")),
        (float("inf"), ("0", "min")),
        (0.4, ("1", "s")),
        (11.2, ("11", "s")),
        (59.9, ("59", "s")),
        (60.0, ("1", "min")),
        (8 * 60 + 30, ("8", "min")),
        (3599.0, ("59", "min")),
        (3600.0, ("1", "hour")),
        (5400.0, ("1.5", "hours")),
        (9.99 * 3600, ("10", "hours")),
        (12.4 * 3600, ("12", "hours")),
        (1234 * 3600, ("1,234", "hours")),
    ],
)
def test_total_duration_parts(seconds: float | None, expected: tuple[str, str]) -> None:
    assert total_duration_parts(seconds) == expected


def test_format_total_duration_joins_value_and_unit() -> None:
    assert format_total_duration(11) == "11 s"
    assert format_total_duration(8 * 60) == "8 min"
    assert format_total_duration(2.5 * 3600) == "2.5 hours"


# ---- disambiguated_media_labels (#872) ---------------------------------------


@dataclass(frozen=True)
class _Row:
    id: uuid.UUID
    source_title: str | None
    source_path: str
    added_at: datetime
    folder_path: str | None = None


def _row(
    path: str, at: datetime, title: str | None = None, folder: str | None = None
) -> _Row:
    return _Row(uuid.uuid4(), title, path, at, folder)


def test_unique_names_are_unchanged() -> None:
    at = datetime(2026, 12, 26, 14, 5, tzinfo=UTC)
    a, b = _row("x/one.wav", at), _row("y/two.wav", at)
    assert disambiguated_media_labels([a, b]) == {a.id: "one.wav", b.id: "two.wav"}


def test_shared_names_gain_the_time_added() -> None:
    at = datetime(2026, 12, 26, 14, 5, 30, tzinfo=UTC)
    a = _row("x/smoke.wav", at)
    b = _row("y/smoke.wav", at + timedelta(hours=1))
    # A fetched title can collide with a file name too; this one was added in
    # the same minute as a, so both show seconds while b keeps minutes.
    c = _row("z/other.wav", at + timedelta(seconds=15), title="smoke.wav")
    labels = disambiguated_media_labels([a, b, c])
    assert labels[a.id] == "smoke.wav (added 26 Dec 2026, 14:05:30 UTC)"
    assert labels[c.id] == "smoke.wav (added 26 Dec 2026, 14:05:45 UTC)"
    assert labels[b.id] == "smoke.wav (added 26 Dec 2026, 15:05 UTC)"


def test_same_minute_shows_seconds() -> None:
    at = datetime(2026, 12, 6, 9, 0, 1, tzinfo=UTC)
    a = _row("x/smoke.wav", at)
    b = _row("y/smoke.wav", at + timedelta(seconds=20))
    labels = disambiguated_media_labels([a, b])
    assert labels[a.id] == "smoke.wav (added 6 Dec 2026, 09:00:01 UTC)"
    assert labels[b.id] == "smoke.wav (added 6 Dec 2026, 09:00:21 UTC)"


def test_shared_names_in_different_folders_name_the_folder() -> None:
    """A folder scan registers both files in one go; the folder, not the
    time, is what tells them apart."""
    at = datetime(2026, 12, 6, 9, 0, 1, tzinfo=UTC)
    a = _row("day1/talk.wav", at, folder="day1")
    b = _row("day2/talk.wav", at, folder="day2")
    root = _row("talk.wav", at, folder=".")
    labels = disambiguated_media_labels([a, b, root])
    assert labels[a.id] == "talk.wav (in day1)"
    assert labels[b.id] == "talk.wav (in day2)"
    assert labels[root.id] == "talk.wav (in Media folder)"


def test_a_shared_folder_or_an_upload_falls_back_to_the_time() -> None:
    at = datetime(2026, 12, 6, 9, 0, 1, tzinfo=UTC)
    a = _row("day1/talk.wav", at, folder="day1")
    upload = _row("incoming/u/talk.wav", at + timedelta(hours=2))
    labels = disambiguated_media_labels([a, upload])
    assert labels[a.id] == "talk.wav (added 6 Dec 2026, 09:00 UTC)"
    assert labels[upload.id] == "talk.wav (added 6 Dec 2026, 11:00 UTC)"


def test_same_second_adds_a_count_in_the_order_added() -> None:
    """Two same-named files in one upload batch can land in the same second."""
    at = datetime(2026, 12, 6, 9, 0, 1, tzinfo=UTC)
    first, second = sorted(
        [_row("incoming/a/take.wav", at), _row("incoming/b/take.wav", at)],
        key=lambda r: r.id,
    )
    later = _row("incoming/c/take.wav", at + timedelta(minutes=5))
    labels = disambiguated_media_labels([second, later, first])
    assert labels[first.id] == "take.wav (added 6 Dec 2026, 09:00:01 UTC, 1 of 2)"
    assert labels[second.id] == "take.wav (added 6 Dec 2026, 09:00:01 UTC, 2 of 2)"
    assert labels[later.id] == "take.wav (added 6 Dec 2026, 09:05 UTC)"


def test_only_limits_the_result_but_not_the_comparison() -> None:
    """The route passes the whole library and asks for the page's rows: a
    same-named file on another page still qualifies this one."""
    at = datetime(2026, 12, 6, 9, 0, 1, tzinfo=UTC)
    here = _row("x/smoke.wav", at)
    elsewhere = _row("y/smoke.wav", at + timedelta(hours=1))
    labels = disambiguated_media_labels([here, elsewhere], only={here.id})
    assert labels == {here.id: "smoke.wav (added 6 Dec 2026, 09:00 UTC)"}
