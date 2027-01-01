"""Pure display helpers for the operator-facing console (issue #56).

The console's data comes from :mod:`voxint.api.runs_query`,
:mod:`voxint.api.stats_query`, and :mod:`voxint.adjudication.resolver`; this
module holds the small, dependency-free formatting functions that turn that data
into text a non-technical operator can read. Every function is a pure transform
over primitives — no DB, no HTTP, no clock of its own — so the whole module
unit-tests without a database (like ``tests/unit/test_runs_cursor.py``).

.. versionchanged:: 0.29
   Added :func:`humanize_error` (#244).

Two rules the callers rely on:

- ``now`` is always injected (never read from the wall clock here) so relative
  times are deterministic under test, mirroring
  :func:`voxint.api.stats_query.parse_since`.
- The ``humanize_*`` helpers produce **display text only**. Their input is a raw
  enum ``value`` that also keys a CSS class and the machine-facing
  Prometheus/JSON/CLI outputs; templates must keep the raw value in ``class=``
  and only swap the visible label, and the machine renderers must not call these
  at all.
"""

import math
import re
import uuid
from collections import Counter
from collections.abc import Collection, Iterable
from dataclasses import dataclass
from datetime import UTC, date, datetime
from typing import Protocol
from urllib.parse import unquote

# Collapses any run of whitespace or non-printing character a display string can
# carry into a single space, so a name stays a single clean, non-spoofable line.
# Covers C0/DEL/C1 controls, zero-width and directionality marks, the bidi
# override/isolate ranges, and the BOM — the title of a fetched URL is the most
# externally-controlled string in the console, and a bidi override there would
# let a hostile title reorder how a filename reads.
_CONTROL_RUN = re.compile(
    "[\\s"  # any Unicode whitespace (newline, tab, NBSP, separators)
    "\\x00-\\x1f\\x7f-\\x9f"  # C0 controls, DEL, C1 controls
    "\\u200b-\\u200f"  # zero-width space/NJ/J + LRM/RLM
    "\\u202a-\\u202e"  # bidi embeddings + overrides (display-spoofing vector)
    "\\u2066-\\u2069"  # bidi isolates
    "\\ufeff"  # BOM / zero-width no-break space
    "]+"
)


def _clean_basename(source_path: str) -> str:
    """The last path segment of ``source_path``, percent-decoded and de-noised.

    Splits on both separators (a Windows-style path can reach a POSIX host),
    falls back to the whole value when there is no trailing segment (a path
    ending in a slash), and never returns an empty string.
    """
    segment = re.split(r"[\\/]", source_path.rstrip("\\/"))[-1]
    decoded = unquote(segment) if segment else source_path
    cleaned = _CONTROL_RUN.sub(" ", decoded).strip()
    return cleaned or source_path.strip() or source_path


_ENGLISH_MONTHS = (
    "Jan", "Feb", "Mar", "Apr", "May", "Jun",
    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
)


def recorded_from_snapshot(snapshot: object) -> date | None:
    """Read a strict ISO date from a possibly tampered stored snapshot."""
    if not isinstance(snapshot, dict):
        return None
    value = snapshot.get("recorded")
    if isinstance(value, str):
        # The sidecar parser strips before validating; the snapshot keeps the raw text.
        value = value.strip()
    if not isinstance(value, str) or not re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value):
        return None
    try:
        return date.fromisoformat(value)
    except ValueError:
        return None


def format_recorded_date(d: date) -> str:
    """Format a recording day with fixed English month names."""
    return f"{d.day} {_ENGLISH_MONTHS[d.month - 1]} {d.year:04d}"


def title_from_snapshot(snapshot: object) -> str | None:
    """The ``title`` of a run's frozen sidecar snapshot, read tolerantly.

    ``pipeline_runs.sidecar`` (issue #104) stores the whole sidecar mapping;
    the title was validated at submit, but this reader stays tamper-tolerant
    (an out-of-band-edited snapshot yields ``None``, never a crash): only a
    mapping with a non-blank string ``title`` produces a value. Display-only —
    enrichment keeps reading the scraped source-metadata title.
    """
    if not isinstance(snapshot, dict):
        return None
    title = snapshot.get("title")
    if isinstance(title, str):
        # Same cleaning as friendly_media_label: a tampered snapshot must not
        # be the one console title path that skips the bidi/zero-width strip.
        cleaned = _CONTROL_RUN.sub(" ", title).strip()
        if cleaned:
            return cleaned
    return None


def friendly_media_label(title: str | None, source_path: str) -> str:
    """A human name for a recording: the source title, else a cleaned filename.

    Prefers the acquisition-metadata ``title`` (issue #36) when it carries actual
    text — ``.strip()`` guards a whitespace-only title that would otherwise render
    blank (a latent bug in the pre-#56 ``runs.html`` ``{% if it.title %}``
    fallback). Otherwise it derives a readable name from ``source_path``'s
    basename (percent-decoded, extension kept — a non-technical operator
    recognizes ``.mp3``). For a pre-#36 URL run whose ``source_path`` is a bare
    uuid with no title, the honest result is that uuid basename; the caller keeps
    the raw path visible as ground truth rather than this inventing an origin.
    Never truncates — the template does that in CSS so copy/paste stays intact.
    """
    if title is not None:
        # Clean the title the same way as a basename: it is the most externally
        # controlled string in the console (a fetched URL's title), so strip the
        # bidi/zero-width family before it reaches the DOM, not just whitespace.
        cleaned = _CONTROL_RUN.sub(" ", title).strip()
        if cleaned:
            return cleaned
    return _clean_basename(source_path)


class _LabelledMedia(Protocol):
    @property
    def id(self) -> uuid.UUID: ...
    @property
    def source_title(self) -> str | None: ...
    @property
    def source_path(self) -> str: ...
    @property
    def added_at(self) -> datetime: ...
    @property
    def folder_path(self) -> str | None: ...


def disambiguated_media_labels(
    rows: Iterable[_LabelledMedia], *, only: Collection[uuid.UUID] | None = None
) -> dict[uuid.UUID, str]:
    """Each row's :func:`friendly_media_label`, told apart when two share one (#872).

    Two recordings with one file name otherwise read identically in the library.
    Pass every recording the operator could see side by side (the route passes
    the whole library), and ``only`` the ids to return, so a same-named file on
    another page still counts. A shared name gains, in order of preference:

    - its folder, ``"talk.wav (in day1)"``, when every recording sharing the
      name sits in a different settings folder (a folder scan adds them all in
      the same second, so the time would not help);
    - otherwise the time it was added, ``"talk.wav (added 26 Dec 2026, 14:05
      UTC)"``, with seconds when two share the minute, and ``", 1 of 2"`` in the
      order added when two share the second (one upload batch).

    A unique name is returned unchanged.
    """
    items = list(rows)
    labels = {row.id: friendly_media_label(row.source_title, row.source_path) for row in items}
    groups: dict[str, list[_LabelledMedia]] = {}
    for row in items:
        groups.setdefault(labels[row.id], []).append(row)

    def added(row: _LabelledMedia, clock: str) -> str:
        at = row.added_at if row.added_at.tzinfo else row.added_at.replace(tzinfo=UTC)
        at = at.astimezone(UTC)
        return f"{labels[row.id]} (added {at.day} {at:%b %Y}, {at.strftime(clock)} UTC"

    for name, group in groups.items():
        if len(group) < 2:
            continue
        folders = [row.folder_path for row in group]
        if None not in folders and len(set(folders)) == len(folders):
            for row in group:
                labels[row.id] = f"{name} (in {folder_display_name(row.folder_path or '')})"
            continue
        minute = {row.id: added(row, "%H:%M") for row in group}
        minute_counts = Counter(minute.values())
        second = {row.id: added(row, "%H:%M:%S") for row in group}
        same_second: dict[str, list[_LabelledMedia]] = {}
        for row in group:
            same_second.setdefault(second[row.id], []).append(row)
        for row in group:
            if minute_counts[minute[row.id]] == 1:
                labels[row.id] = minute[row.id] + ")"
                continue
            tied = sorted(same_second[second[row.id]], key=lambda r: (r.added_at, r.id))
            if len(tied) == 1:
                labels[row.id] = second[row.id] + ")"
            else:
                place = [r.id for r in tied].index(row.id) + 1
                labels[row.id] = f"{second[row.id]}, {place} of {len(tied)})"
    if only is None:
        return labels
    wanted = set(only)
    return {row_id: label for row_id, label in labels.items() if row_id in wanted}


def format_duration(seconds: float | None) -> str:
    """A recording length as ``H:MM:SS`` / ``M:SS``; ``"—"`` when unknown.

    Unknown (``None``) is the honest render for media that was never probed;
    a negative or non-finite value (the DB check-constraint forbids negatives,
    but Postgres accepts ``NaN`` in a ``float`` column, and ``NaN < 0`` is
    ``False``, so guard it explicitly) is treated as unknown rather than shown
    as a nonsense clock or crashing ``int()`` on ``NaN``/``inf``.
    """
    if seconds is None or not math.isfinite(seconds) or seconds < 0:
        return "—"
    total = int(seconds)
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes}:{secs:02d}"


def format_size(size_bytes: int | None) -> str:
    """A file size as a coarse ``B`` / ``KB`` / ``MB`` / ``GB``; ``"—"`` unknown.

    Binary units (1024) with the conventional ``KB``/``MB`` labels the way file
    managers show them; one decimal place above bytes, so a listing reads
    "412 MB", not "412.37 MB". Unknown (``None``, media that was never probed)
    and a negative size (the DB check-constraint forbids it, but guard anyway
    rather than render a nonsense value) both collapse to the em dash.
    """
    if size_bytes is None or size_bytes < 0:
        return "—"
    if size_bytes < 1024:
        return f"{size_bytes} B"
    value = float(size_bytes)
    for unit in ("KB", "MB", "GB"):
        value /= 1024
        if value < 1024 or unit == "GB":
            return f"{value:.1f} {unit}"
    return f"{value:.1f} GB"  # pragma: no cover - loop always returns at GB


def format_age(created_at: datetime, *, now: datetime) -> str:
    """A coarse, human relative age ("3 hours ago") for a timestamp.

    Deliberately coarse — a non-technical operator wants "how stale is this",
    not a precise interval — and single-unit (never "1 hour 3 minutes"). ``now``
    is injected so the output is deterministic under test. A ``created_at`` in
    the (clock-skewed) future collapses to "just now" rather than a negative age.
    Absolute wall-clock time stays available to the caller via a ``title=``
    tooltip; this is the at-a-glance label. Both operands are expected tz-aware
    (the DB columns are ``TIMESTAMPTZ`` and the route injects ``now`` as UTC); a
    naive value is normalized to UTC rather than raising a ``TypeError`` that
    would 500 the whole listing.
    """
    if created_at.tzinfo is None:
        created_at = created_at.replace(tzinfo=UTC)
    if now.tzinfo is None:
        now = now.replace(tzinfo=UTC)
    delta = now - created_at
    seconds = delta.total_seconds()
    if seconds < 60:
        return "just now"
    minutes = int(seconds // 60)
    if minutes < 60:
        return f"{minutes} minute{'s' if minutes != 1 else ''} ago"
    hours = minutes // 60
    if hours < 24:
        return f"{hours} hour{'s' if hours != 1 else ''} ago"
    days = hours // 24
    if days < 7:
        return f"{days} day{'s' if days != 1 else ''} ago"
    weeks = days // 7
    if days < 30:
        return f"{weeks} week{'s' if weeks != 1 else ''} ago"
    months = days // 30
    if days < 365:
        return f"{months} month{'s' if months != 1 else ''} ago"
    years = days // 365
    return f"{years} year{'s' if years != 1 else ''} ago"


def format_clock_time(at: datetime, *, now: datetime) -> str:
    """A mono-friendly timestamp: ``just now`` within 60 s, else ``HH:MM``.

    Today's events show the wall-clock time; older events fall back to
    ``format_age``. Both operands should be tz-aware UTC.
    """
    if at.tzinfo is None:
        at = at.replace(tzinfo=UTC)
    if now.tzinfo is None:
        now = now.replace(tzinfo=UTC)
    delta = now - at
    if delta.total_seconds() < 60:
        return "just now"
    if at.date() == now.date():
        return at.strftime("%H:%M")
    return format_age(at, now=now)


def total_duration_parts(seconds: float | None) -> tuple[str, str]:
    """A total amount of audio as a ``(value, unit)`` pair for stat tiles.

    Below a minute it counts seconds, below an hour whole minutes, and from an
    hour up hours (one decimal under ten hours). So an 11-second first upload
    reads "11 s", not "0 min", and eight minutes reads "8 min", not "0 hours".
    Nothing at all (zero, unknown or a nonsense value) reads "0 min".
    """
    if seconds is None or not math.isfinite(seconds) or seconds <= 0:
        return ("0", "min")
    if seconds < 60:
        return (str(max(1, int(seconds))), "s")
    if seconds < 3600:
        return (str(int(seconds // 60)), "min")
    hours = seconds / 3600
    value = f"{hours:.1f}".removesuffix(".0") if hours < 10 else f"{hours:,.0f}"
    return (value, "hour" if value == "1" else "hours")


def format_total_duration(seconds: float | None) -> str:
    """:func:`total_duration_parts` as one phrase: "11 s", "8 min", "2.5 hours"."""
    value, unit = total_duration_parts(seconds)
    return f"{value} {unit}"


def format_compact_duration(seconds: float | None) -> str:
    """A run wall-clock as ``XmYYs`` or ``XhYYm``; ``...`` when unknown."""
    if seconds is None or not math.isfinite(seconds) or seconds < 0:
        return "…"
    total = int(seconds)
    if total < 60:
        return f"{total}s"
    minutes, secs = divmod(total, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}h{minutes:02d}m"
    return f"{minutes}m{secs:02d}s"


def _humanize_enum(value: str) -> str:
    """``diarize_embed`` → ``Diarize embed``: split on ``_``, sentence-case.

    Only the first word is capitalized (sentence case, not Title Case) so a
    multi-word label reads as prose, not a header.
    """
    words = value.replace("_", " ").split()
    if not words:
        return value
    return " ".join([words[0].capitalize(), *words[1:]])


# Stage identifiers whose plain de-underscoring does not read well. Anything not
# listed falls through to the generic sentence-case above, so a new Stage enum
# value renders acceptably without a code change here.
_STAGE_LABELS = {
    "diarize_embed": "Diarize & embed",
    "enhance_match": "Enhance & match",
}

_STAGE_PROGRESS_LABELS = {
    "acquire": "Acquiring",
    "prepare": "Preparing",
    "transcribe": "Transcribing",
    "diarize_embed": "Diarizing & embedding",
    "enhance_match": "Enhancing & matching",
    "finalize": "Finalizing",
}


def humanize_stage(value: str) -> str:
    """A pipeline stage identifier as an operator-readable label. Display only.

    ``value`` is the raw ``Stage`` enum string, which also keys a CSS class and
    the Prometheus/JSON/CLI outputs — callers keep the raw value there and use
    this for the visible text alone.
    """
    return _STAGE_LABELS.get(value, _humanize_enum(value))


def humanize_stage_progress(value: str) -> str:
    """A stage identifier as a present-participle progress label."""
    return _STAGE_PROGRESS_LABELS.get(value, humanize_stage(value))


def humanize_status(value: str) -> str:
    """A run-status identifier as an operator-readable label. Display only.

    Same display-only contract as :func:`humanize_stage`: the raw ``RunStatus``
    value stays in ``class=`` and the machine outputs; this is the label text.
    """
    return _humanize_enum(value)


@dataclass(frozen=True)
class NormalizedError:
    """A pipeline error rendered for a non-technical operator.

    ``label`` is the plain-language one-liner, ``hint`` is an optional recovery
    suggestion, and ``raw`` is the original string (for a details fold).
    """

    label: str
    hint: str | None
    raw: str


_ERROR_PATTERNS: list[tuple[re.Pattern[str], str, str | None]] = [
    (re.compile(r"^interrupted: lease expired", re.IGNORECASE),
     "a processing step took too long",
     "Try again. If it keeps timing out, check that the model service is running."),
    (re.compile(r"^interrupted: worker died", re.IGNORECASE),
     "processing was interrupted by a restart", "The run can be retried safely."),
    (re.compile(r"downloaded file is empty", re.IGNORECASE),
     "downloaded file was empty", "Check that the source file exists and is not zero-length."),
    (re.compile(r"AcquisitionError|URL acquisition", re.IGNORECASE),
     "download failed", "Check that the URL is reachable and try again."),
    (re.compile(r"FileNotFoundError|No such file|\bfile_not_found\b", re.IGNORECASE),
     "file not found", "Check that the source file still exists at the expected path."),
    (re.compile(
        r"ConnectionError|ConnectError|connect.*refused|"
        r"\bECONNREFUSED\b|all connection attempts failed",
        re.IGNORECASE,
    ), "service unreachable",
     "A model service is down. Check that all of Voxint's services are running."),
    (re.compile(
        r"(?:empty|zero[- ]duration).*audio|audio.*(?:empty|zero[- ]duration)",
        re.IGNORECASE,
    ), "audio track was empty", "The file has no usable audio. Try a different recording."),
    (re.compile(r"paused before commit", re.IGNORECASE),
     "paused", None),
    (re.compile(r"cancelled before commit", re.IGNORECASE),
     "cancelled", None),
    (re.compile(r"StageDeferError|active operation", re.IGNORECASE),
     "waiting on another operation", "Retry after the other operation finishes."),
    # The whisper service's own out-of-memory text (#838), after its retry at a
    # smaller batch also failed. Its advice depends on whether a vocabulary
    # prompt was in play, and is hedged: neither cause is certain.
    (re.compile(r"GPU ran out of memory\. A long vocabulary can increase memory use",
                re.IGNORECASE),
     "GPU ran out of memory",
     "A long vocabulary can increase memory use; a shorter one may help. "
     "Other programs using the same GPU can also cause this."),
    (re.compile(r"The GPU ran out of memory\.", re.IGNORECASE),
     "GPU ran out of memory",
     "Other programs using the same GPU can cause this, and a smaller "
     "BATCH_SIZE may help."),
    (re.compile(
        r"CUDA out of memory|OutOfMemoryError|CUDA failed with error out of memory",
        re.IGNORECASE,
    ),
     "GPU ran out of memory", "Try a shorter recording or restart the model service."),
    (re.compile(r"torch\.cuda.*error|CUBLAS_STATUS|CUDNN", re.IGNORECASE),
     "GPU error", "Restart the model service and retry."),
    (
        re.compile(r"PermissionError|permission denied|\bEACCES\b", re.IGNORECASE),
        "file access denied",
        "Check read access to the recording and write access to the output folder.",
    ),
    (
        re.compile(r"\bsaturated\b|service at capacity|HTTP 429\b", re.IGNORECASE),
        "service is busy",
        "Wait for current processing to finish, then retry.",
    ),
    (
        re.compile(
            r"\b(?:Connect|Read|Write|Pool)Timeout\b|TimeoutError|"
            r"TimeoutExpired|\btimed out\b|HTTP (?:408|504)\b",
            re.IGNORECASE,
        ),
        "processing timed out",
        "Try again. If it keeps timing out, check service health and recording size.",
    ),
    (
        re.compile(
            r"\bmodel_unavailable\b|service unavailable|"
            r"HTTP (?:502|503)\b|bad gateway",
            re.IGNORECASE,
        ),
        "service is unavailable",
        "Check that the required service has started and its model has loaded.",
    ),
    (
        re.compile(r"No space left on device|\bENOSPC\b", re.IGNORECASE),
        "storage is full",
        "Free space on the media or temporary storage volume, then retry.",
    ),
    (
        re.compile(
            r"no decodable audio stream|\binvalid_media\b",
            re.IGNORECASE,
        ),
        "recording could not be read",
        "Check that the recording contains playable audio, or upload another copy.",
    ),
    (
        re.compile(r"\bff(?:mpeg|probe) failed on\b", re.IGNORECASE),
        "audio preparation failed",
        "Check that the recording plays correctly and try another copy.",
    ),
    (
        re.compile(
            r"download command failed \(exit -?\d+\)|"
            r"expected exactly one downloaded file, found \d+",
            re.IGNORECASE,
        ),
        "download failed",
        "Check that the link opens a single accessible recording, then retry.",
    ),
    (
        re.compile(r"\bpath_violation\b", re.IGNORECASE),
        "recording location is not accessible",
        "Ask an administrator to check the media folder configuration.",
    ),
    # The transcribe stage's check on the whisper service's per-segment word
    # counts (#832, voxint.clients.base.WORD_COUNT_MISMATCH_MESSAGE).
    # Retrying sends the same response back, so the advice is about versions.
    (
        re.compile(
            r"word timings that do not line up with its segments", re.IGNORECASE
        ),
        "transcription service sent inconsistent word timings",
        "No transcript was saved from this attempt. Check that the whisper service "
        "runs the same Voxint release as the rest of the stack, then retry.",
    ),
    (
        re.compile(r"\binference_failed\b", re.IGNORECASE),
        "model processing failed",
        "Retry once. If it fails again, check the model service logs for details.",
    ),
]


def normalize_error(error: str | None) -> NormalizedError | None:
    """Raw pipeline error text as a structured plain-language result.

    Returns ``None`` for blank/missing input. The ``label`` field is the same
    string ``humanize_error`` would return; ``hint`` adds a recovery suggestion
    for known patterns; ``raw`` preserves the original for a details fold.

    .. versionadded:: 0.32
    """
    if error is None:
        return None
    for pattern, label, hint in _ERROR_PATTERNS:
        if pattern.search(error):
            return NormalizedError(label=label, hint=hint, raw=error)
    lines = error.strip().splitlines()
    if not lines:
        return None
    cleaned = lines[-1].strip()
    if not cleaned:
        return None
    if len(cleaned) > 80:
        cleaned = cleaned[:77] + "…"
    return NormalizedError(label=cleaned, hint=None, raw=error)


def humanize_error(error: str | None) -> str | None:
    """Raw pipeline error text as a plain-language label. Display only.

    Thin wrapper around :func:`normalize_error` that returns just the label
    string, for templates that only need the one-liner.
    """
    result = normalize_error(error)
    return result.label if result is not None else None


def confidence_band(score: float | None) -> str:
    """A 0-1 score as a plain-language band: likely / possible / low / unknown."""
    if score is None or not math.isfinite(score):
        return "unknown"
    if score >= 0.8:
        return "likely"
    if score >= 0.5:
        return "possible"
    return "low"


MEDIA_ROOT_DISPLAY_NAME = "Media folder"


def is_media_root_path(path: str | None) -> bool:
    """True when a folder path is the media root itself (stored as ``"."``)."""
    return path is not None and path.strip() in ("", ".")


def folder_display_name(path: str) -> str:
    """A registered folder's media-root-relative path as the operator reads it.

    The media root itself is stored as ``"."`` (the relative path of the root),
    which reads as a stray dot in a table or a picker; it shows as "Media
    folder" instead. Every other folder keeps its path unchanged.
    """
    if is_media_root_path(path):
        return MEDIA_ROOT_DISPLAY_NAME
    return path


def folder_label(source_path: str) -> str | None:
    """The parent directory of a source path as a short folder name.

    Returns ``None`` for top-level files (no directory component). A
    non-technical operator sees "interviews" rather than
    ``/data/media/interviews/episode-42.mp3``.
    """
    last_sep = max(source_path.rfind("/"), source_path.rfind("\\"))
    if last_sep <= 0:
        return None
    parent = source_path[:last_sep]
    basename_sep = max(parent.rfind("/"), parent.rfind("\\"))
    name = parent[basename_sep + 1:] if basename_sep >= 0 else parent
    return name or None
