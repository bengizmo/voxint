"""Shared submission + requeue service used by the CLI and the API.

Every submit function returns a :class:`SubmissionResult` carrying the run id
and a :meth:`~SubmissionResult.publish` method. The caller commits the session
(creating the durable QUEUED row), then calls ``result.publish()`` to send
the run to the broker (commit-before-publish). ``publish`` never raises on a
broker outage — the run stays QUEUED for the beat recovery sweep.

The service itself **never** imports Celery at module level: the lazy import
lives inside ``SubmissionResult.publish()``. This keeps the API's read path
Postgres-only and guarantees a broker outage can never leave a half-written
run — the durable QUEUED row exists before anything is enqueued.

:func:`submit_upload` additionally finalizes an uploaded file onto disk (bounded
stream → atomic ``os.replace``) before creating its row; that is filesystem I/O,
not the broker, so the module's broker-free contract is intact.

Failure modes surface as typed exceptions so each caller maps them to its own
surface (the CLI prints a message + exit 2; the API returns 404/409/413/422).
The two ``cas_update_run`` errors (:class:`StaleRevisionError`,
:class:`InvalidTransitionError`) propagate unchanged.
"""

from __future__ import annotations

import contextlib
import hashlib
import logging
import os
import re
import tempfile
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any, BinaryIO

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, joinedload

from voxint.adjudication.review_scope import MediaGone, media_gone, media_gone_text
from voxint.app_settings import get_app_settings
from voxint.config import Settings, get_settings
from voxint.db.models import (
    STAGE_ORDER,
    AudioArtifact,
    AudioChunk,
    MediaFolder,
    MediaItem,
    PipelineRun,
    Project,
    RunStatus,
    Stage,
)
from voxint.domain_packs.base import dedup_order_preserving, union_pack_name_seeds
from voxint.domain_packs.corrections import parse_corrections, union_pack_corrections
from voxint.domain_packs.registry import default_domain_pack, resolve_domain_pack_by_name
from voxint.ingest.sidecar import Sidecar
from voxint.media.netcheck import UrlPolicyError, parse_http_url
from voxint.media.operations import has_active_operation, lock_media_row
from voxint.media.registration import resolve_media_folder_id
from voxint.pipeline.engine import submit
from voxint.pipeline.transitions import (
    RunSnapshot,
    StaleRevisionError,
    cas_update_run,
    snapshot,
)

if TYPE_CHECKING:
    from voxint.adjudication.word_marks import EffectiveMarks

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class SubmissionResult:
    """A committed-but-unpublished pipeline run.

    The contract: the caller commits the session (creating the durable QUEUED
    row), then calls :meth:`publish` to send the run to the broker.
    ``publish`` never raises on a broker outage — the run stays QUEUED for
    the beat recovery sweep.
    """

    run_id: uuid.UUID

    def publish(self) -> bool:
        """Enqueue the run's pipeline task; return False on a broker outage."""
        from celery.exceptions import OperationalError

        from voxint.worker.tasks import pipeline_task_for_stage

        try:
            pipeline_task_for_stage(None).apply_async((str(self.run_id),), ignore_result=True)
        except OperationalError:
            logger.warning(
                "pipeline enqueue deferred (broker unavailable); run %s stays "
                "QUEUED for the recovery sweep",
                self.run_id,
                exc_info=True,
            )
            return False
        return True


# Copy the upload in bounded chunks so a huge body never lands in one buffer;
# the authoritative size cap is checked against the running total, not read().
_UPLOAD_CHUNK_BYTES = 1024 * 1024
# Control characters (incl. NUL) are never valid in a stored/served filename.
_CONTROL_CHARS = re.compile(r"[\x00-\x1f\x7f]")
# ext4/xfs cap a single path component at 255 bytes; stay under it with margin
# for the ``.upload-XXXX.part`` sibling temp name mkstemp writes alongside it.
_MAX_FILENAME_BYTES = 200


class IngestError(Exception):
    """Base for submission/requeue failures a caller maps to a UI/exit code."""


class RestartSpeakersBusyError(IngestError):
    """A restart's speaker clean-up found a person, or a recording they are
    heard in, locked by another writer (#935). Nothing was restarted."""


class OperationInProgressError(IngestError):
    """A media item has an active byte operation."""


class ItemTrashedError(IngestError):
    """A media item is trashed or purged."""


class RunNotFoundError(IngestError):
    def __init__(self, run_id: uuid.UUID) -> None:
        super().__init__(f"no run {run_id}")
        self.run_id = run_id


class RunNotFailedError(IngestError):
    """Requeue attempted on a run that is not FAILED (only FAILED may requeue)."""

    def __init__(self, run_id: uuid.UUID, status: RunStatus) -> None:
        super().__init__(f"run is {status.value}, only failed runs can be requeued")
        self.run_id = run_id
        self.status = status


class RunArchivedError(IngestError):
    """Requeue attempted on an archived run (unarchive it first)."""

    def __init__(self, run_id: uuid.UUID) -> None:
        super().__init__("this run is archived and cannot be requeued -- unarchive it first")
        self.run_id = run_id


class RunMediaGoneError(IngestError):
    """Restart attempted on a run whose recording is trashed or purged (#901)."""

    def __init__(self, run_id: uuid.UUID, gone: MediaGone) -> None:
        super().__init__(media_gone_text(gone))
        self.run_id = run_id
        self.gone = gone


class MissingStageError(IngestError):
    """A FAILED run carrying no current_stage — the state machine was violated.

    A FAILED run always carries its failed stage; ``None`` means corruption, so
    we refuse to guess a stage rather than requeue into an arbitrary one.
    """

    def __init__(self, run_id: uuid.UUID) -> None:
        super().__init__(f"run {run_id} is FAILED with no current_stage; refusing to guess")
        self.run_id = run_id


class RunNotCancellableError(IngestError):
    """Cancel attempted on a run whose status forbids it (COMPLETED / FAILED).

    Only QUEUED, RUNNING, AWAITING_ADJUDICATION, and PAUSED are cancellable —
    the same states ``ALLOWED_TRANSITIONS`` permits ``→ CANCELLED`` from. FAILED
    is not terminal (it is requeueable), it is simply not *cancellable*;
    COMPLETED is done. An already-CANCELLED run is not an error —
    :func:`cancel_run` treats a repeat cancel as an idempotent no-op, not this
    exception.
    """

    def __init__(self, run_id: uuid.UUID, status: RunStatus) -> None:
        super().__init__("this run has already finished and can no longer be cancelled")
        self.run_id = run_id
        self.status = status


class RunNotPausableError(IngestError):
    """Pause attempted on a run whose status forbids it."""

    def __init__(self, run_id: uuid.UUID, status: RunStatus) -> None:
        super().__init__(f"run is {status.value}, only queued/running runs can be paused")
        self.run_id = run_id
        self.status = status


class RunNotPausedError(IngestError):
    """Resume attempted on a run that is not PAUSED."""

    def __init__(self, run_id: uuid.UUID, status: RunStatus) -> None:
        super().__init__(f"run is {status.value}, only paused runs can be resumed")
        self.run_id = run_id
        self.status = status


class RunNotRestartableError(IngestError):
    """Restart attempted on a run whose status forbids it."""

    def __init__(self, run_id: uuid.UUID, status: RunStatus) -> None:
        super().__init__(
            f"run is {status.value}, only completed/failed/cancelled runs"
            " can be restarted from scratch"
        )
        self.run_id = run_id
        self.status = status


@dataclass(frozen=True, slots=True)
class RestartImpact:
    """What a restart would destroy or invalidate for a given run."""

    label_scope_decisions: int
    segment_scope_decisions: int
    enrichment_evidence: int
    derived_embeddings: int = 0
    corrections: int = 0
    verifications: int = 0
    word_marks: int = 0
    # Restart from Diarize + embed or Enhance + match only (#830): both keep the
    # segments but clear and rewrite their clean-up text. Counts the lines
    # carrying review work (a verified mark, an active split cut, an effective
    # clean-up mark or a live highlight). The work itself is kept, but it can
    # stop matching the new text. Stages that delete segments report their
    # losses in the other counts instead, so the two warnings never overlap.
    review_lines_rewritten: int = 0
    # The distinct lines those segment-scope choices sit on (#872): several
    # word-range choices on one split line are one line in the warning.
    segment_scope_lines: int = 0

    @property
    def has_speaker_choices(self) -> bool:
        """The run carries a speaker choice a void would clear (#872)."""
        return self.label_scope_decisions + self.segment_scope_decisions > 0

    @property
    def requires_void(self) -> bool:
        """Restart requires voiding decisions to unblock segment deletion."""
        return self.segment_scope_decisions > 0 or self.enrichment_evidence > 0

    @property
    def has_editorial_work(self) -> bool:
        """Restart would destroy operator corrections, verifications or clean-up
        marks, or rewrite the text under lines that carry review work."""
        return (
            self.corrections > 0
            or self.verifications > 0
            or self.word_marks > 0
            or self.review_lines_rewritten > 0
        )


class RunRestartBlockedError(IngestError):
    """Restart blocked by immutable segment-scope data that cannot be deleted."""

    def __init__(self, run_id: uuid.UUID, impact: RestartImpact) -> None:
        parts: list[str] = []
        if impact.segment_scope_decisions > 0:
            parts.append(
                f"{impact.segment_scope_decisions} segment/word-range adjudication decision(s)"
            )
        if impact.enrichment_evidence > 0:
            parts.append(
                f"{impact.enrichment_evidence} enrichment evidence row(s)"
                " linked to transcript segments"
            )
        detail = " and ".join(parts)
        super().__init__(
            f"cannot restart: {detail} reference transcript segments that"
            " would be deleted. These rows are append-only and cannot be"
            " removed. Submit the media item as a new run instead."
        )
        self.run_id = run_id
        self.impact = impact


class RunRestartVoidRequiredError(IngestError):
    """Restart requires voiding decisions and detaching evidence."""

    def __init__(self, run_id: uuid.UUID, impact: RestartImpact) -> None:
        super().__init__(f"{restart_void_text(impact)} Acknowledge this to proceed.")
        self.run_id = run_id
        self.impact = impact


class RunRestartLabelRiskError(IngestError):
    """Restart has label-scope rulings that may be invalidated by re-diarization."""

    def __init__(self, run_id: uuid.UUID, count: int) -> None:
        super().__init__(f"{restart_label_risk_text(count)} Acknowledge this to proceed.")
        self.run_id = run_id
        self.count = count


class RunRestartEditorialLossError(IngestError):
    """Restart would destroy operator corrections, verifications or clean-up marks."""

    def __init__(
        self,
        run_id: uuid.UUID,
        corrections: int,
        verifications: int,
        word_marks: int = 0,
        review_lines_rewritten: int = 0,
    ) -> None:
        self.run_id = run_id
        self.corrections = corrections
        self.verifications = verifications
        self.word_marks = word_marks
        self.review_lines_rewritten = review_lines_rewritten
        if corrections == 0 and verifications == 0 and word_marks == 0:
            # Restart from Diarize + embed or Enhance + match (#830): nothing
            # is deleted, but the clean-up text under reviewed lines can change.
            super().__init__(
                f"{review_lines_rewritten_text(review_lines_rewritten)}"
                " Acknowledge this to proceed."
            )
            return
        super().__init__(
            f"{restart_editorial_loss_text(corrections, verifications, word_marks)}"
            " Acknowledge this to proceed."
        )


def _count_of(count: int, singular: str, plural: str) -> str:
    """``1 line`` / ``3 lines``: a count with the right noun form (#872)."""
    return f"1 {singular}" if count == 1 else f"{count} {plural}"


def _joined(parts: list[str]) -> str:
    """``a``, ``a and b``, ``a, b and c``."""
    if len(parts) <= 1:
        return "".join(parts)
    return f"{', '.join(parts[:-1])} and {parts[-1]}"


def restart_void_text(impact: RestartImpact) -> str:
    """Plain warning for a restart that must clear the run's speaker choices
    (#872): Acquire, Prepare audio or Transcribe over a run with per-line
    speaker choices or suggestions tied to lines.

    Shared by the restart error, the CLI and the run page. Every decision in
    the run is voided, the line-level ones included; suggestion evidence loses
    its line; voice samples taken from the run are deleted.
    """
    if impact.has_speaker_choices:
        text = (
            "Starting again from here clears every speaker choice made in this recording,"
            " including the names given to its voices."
        )
    else:
        # Only suggestions tie the run to its lines: no choice to clear.
        text = "Starting again from here replaces this recording's lines."
    if impact.segment_scope_lines == 1:
        text += " That includes the speaker you picked for just 1 line."
    elif impact.segment_scope_lines > 1:
        text += (
            f" That includes the speakers you picked for just {impact.segment_scope_lines}"
            " lines."
        )
    if impact.enrichment_evidence > 0:
        if impact.enrichment_evidence == 1:
            text += " 1 suggestion that points at a line loses that link."
        else:
            text += (
                f" {impact.enrichment_evidence} suggestions that point at lines lose those links."
            )
    if impact.derived_embeddings > 0:
        if impact.derived_embeddings == 1:
            text += (
                " 1 voice sample taken from this recording is deleted, so it no longer"
                " helps Voxint recognise that voice in other recordings."
            )
        else:
            text += (
                f" {impact.derived_embeddings} voice samples taken from this recording"
                " are deleted, so they no longer help Voxint recognise these voices"
                " in other recordings."
            )
    return text + " The people in your Speakers list stay."


def restart_void_suffix(impact: RestartImpact) -> str:
    """The restart menu's short note for a stage that needs the void
    acknowledgement (#872), matching :func:`restart_void_text`'s lead."""
    if impact.has_speaker_choices:
        return "(clears your speaker choices)"
    return "(suggestions lose their links)"


def restart_label_risk_text(count: int) -> str:
    """Plain warning for a restart that sorts the voices out again (#872):
    Diarize + embed, or an earlier stage with no line-level choices. The new
    pass can hand a voice label to a different person, so the run's choices
    for its voices, and the voice samples they gave, are cleared (speaker
    matching plan, slice 5); auto-enrollment then matches the new voices again.
    """
    tail = (
        " and Voxint will match the voices again. A line you gave to an unnamed"
        " voice from this recording that is left with no voice sample follows its"
        " voice again. You may need to name some voices again."
    )
    if count == 1:
        return (
            "Voxint will work out again who speaks when. The 1 speaker choice made"
            " for this recording's voices will be cleared, with any voice sample it"
            " gave," + tail
        )
    return (
        f"Voxint will work out again who speaks when. The {count} speaker choices"
        " made for this recording's voices will be cleared, with any voice samples"
        " they gave," + tail
    )


def restart_editorial_loss_text(corrections: int, verifications: int, word_marks: int) -> str:
    """Plain warning for a restart that deletes the run's lines and the review
    work on them (#872): text edits, Verified marks and clean-up marks.
    """
    parts: list[str] = []
    if corrections > 0:
        parts.append(f"your {_count_of(corrections, 'text edit', 'text edits')}")
    if verifications > 0:
        parts.append(
            "the Verified mark on 1 line"
            if verifications == 1
            else f"the Verified marks on {verifications} lines"
        )
    if word_marks > 0:
        parts.append(f"your {_count_of(word_marks, 'clean-up mark', 'clean-up marks')}")
    return f"Starting again from here deletes {_joined(parts)}. This can't be undone."


def review_lines_rewritten_text(count: int) -> str:
    """Plain warning for a restart that rewrites the clean-up text under
    reviewed lines (#830): from Diarize + embed or Enhance + match.

    Shared by the restart error, the CLI and the run page so the three say the
    same thing. "May show new clean-up text" rather than "will show text you
    have not checked": a corrected line keeps its correction in the default
    view (a split line with edited parts keeps its clean-up text too, so its
    parts and their edits stay; see ``_apply_restart_deletes``), and the pass
    can return the same text.
    """
    if count == 1:
        return (
            "1 line with review work may get new clean-up text. Splits on it can stop"
            " applying, its clean-up marks and highlights may need redoing, and if it is"
            " verified it may show new clean-up text."
        )
    return (
        f"{count} lines with review work may get new clean-up text. Splits on them can"
        " stop applying, their clean-up marks and highlights may need redoing, and"
        " verified lines may show new clean-up text."
    )


class RestartPrerequisiteError(IngestError):
    """Restart blocked because an upstream stage's outputs are missing."""

    def __init__(
        self,
        run_id: uuid.UUID,
        from_stage: Stage,
        reason: str,
        earliest_viable: Stage | None = None,
    ) -> None:
        hint = ""
        if earliest_viable is not None:
            hint = f" The earliest viable restart stage is {earliest_viable.value}."
        super().__init__(f"cannot restart from {from_stage.value}: {reason}.{hint}")
        self.run_id = run_id
        self.from_stage = from_stage
        self.earliest_viable = earliest_viable


class RunNotArchivableError(IngestError):
    """Archive attempted on a run whose status forbids it (issue #5).

    Only terminal runs — COMPLETED, FAILED, CANCELLED — may be soft-archived: a
    QUEUED/RUNNING/AWAITING_ADJUDICATION/PAUSED run is still live, so archiving
    (hiding) it is ambiguous; the operator must cancel it first. Un-archiving is
    always allowed and never raises this. An already-archived run is not an error
    either — :func:`archive_run` treats a repeat archive as an idempotent no-op.
    """

    def __init__(self, run_id: uuid.UUID, status: RunStatus) -> None:
        super().__init__(
            f"run is {status.value}, only completed/failed/cancelled runs can be "
            "archived; cancel a live run first"
        )
        self.run_id = run_id
        self.status = status


class RunMediaNotDeletableError(IngestError):
    """Derived-media deletion attempted on a non-terminal run (issue #5).

    Deleting a run's derived audio files is destructive; it is refused while the
    run is live (QUEUED/RUNNING/AWAITING_ADJUDICATION) so files are never
    unlinked out from under a worker mid-pipeline. Same terminal set as archive.
    """

    def __init__(self, run_id: uuid.UUID, status: RunStatus) -> None:
        super().__init__(
            f"run is {status.value}, derived media can only be deleted for a "
            "completed/failed/cancelled run"
        )
        self.run_id = run_id
        self.status = status


class UploadValidationError(IngestError):
    """The upload's filename or submission id is unusable (maps to HTTP 422)."""


class UploadTooLargeError(IngestError):
    """The upload exceeded ``upload_max_bytes`` while streaming (maps to HTTP 413)."""

    def __init__(self, max_bytes: int) -> None:
        super().__init__(f"upload exceeds the maximum of {max_bytes} bytes")
        self.max_bytes = max_bytes


class UploadConflictError(IngestError):
    """A replayed submission id carries different bytes than the stored one (HTTP 409).

    The ``submission_id`` namespaces the upload path, so re-POSTing the same form
    is meant to be idempotent — but only if the bytes match. A same-id upload of
    *different* content would silently diverge from the run already created for
    that id, so it is refused rather than guessed at.
    """

    def __init__(self, source_path: str) -> None:
        super().__init__(f"submission already exists with different content: {source_path}")
        self.source_path = source_path


class UrlValidationError(IngestError):
    """A submitted ingest URL failed string-level validation (maps to HTTP 422).

    Raised by :func:`validate_ingest_url` for a URL that is not an absolute
    http/https URL with a plain hostname — bad scheme, missing host, embedded
    credentials, whitespace/control characters, over-length, or a non-public IP
    literal. The message is deliberately generic (never echoes the offending URL)
    so a validation error can't leak a signed/secret query string into logs.
    """


def _folder_and_project(
    session: Session, media_folder_id: uuid.UUID
) -> tuple[MediaFolder | None, Project | None]:
    """The run's owning folder and its configuration-eligible project (#153, #477).

    One relational read (eager-joined project) so a concurrent folder/project
    edit under READ COMMITTED cannot assemble a hybrid config from separate
    point-reads. Returns ``(folder, project)``; ``project`` is ``None`` when the
    folder joins none OR when the joined project is archived (its config no
    longer applies to new runs), and ``(None, None)`` if the folder row is gone.
    """
    folder = session.execute(
        select(MediaFolder)
        .options(joinedload(MediaFolder.project))
        .where(MediaFolder.id == media_folder_id)
    ).scalar_one_or_none()
    if folder is None:
        return None, None
    project = folder.project
    if project is not None and project.archived_at is not None:
        return folder, None
    return folder, project


@dataclass(frozen=True)
class EffectiveConfigProvenance:
    """Which layer supplied each resolved field, for an honest config preview.

    ``vocabulary_source`` / ``corrections_source`` are one of ``"explicit"``,
    ``"project"``, ``"folder"``, or ``"global"`` — the precedence branch the ONE
    resolution walk (:func:`_resolve_run_config`) actually took, never re-derived.
    ``folder_path`` / ``project_name`` are the owning folder and its project, or
    ``None`` when the run resolves under no folder (uploads/URLs, global baseline).
    """

    pack_name: str
    vocabulary_source: str
    corrections_source: str
    folder_path: str | None
    project_name: str | None


@dataclass(frozen=True)
class EffectiveConfigPreview:
    """The config a fresh run WOULD freeze right now — advisory, read-only.

    Built by :func:`preview_effective_config` from the same walk the dispatch
    uses, so a given DB state previews exactly what it would freeze. Counts, not
    the raw lists: the operator sees the shape of what will apply (pack + how many
    glossary terms / correction rules, and which layer each came from) without a
    wall of words. Carries no ``config_resolution_version`` — it is never persisted.
    """

    pack_name: str
    vocabulary_count: int
    corrections_count: int
    vocabulary_source: str
    corrections_source: str
    folder_path: str | None
    project_name: str | None


def _resolve_run_config(
    session: Session,
    media_folder_id: uuid.UUID | None,
    *,
    settings: Settings | None,
    domain_pack_name: str | None,
    extra_name_seeds: tuple[str, ...] = (),
    extra_vocabulary: tuple[str, ...] = (),
) -> tuple[dict[str, Any], EffectiveConfigProvenance]:
    """The ONE config-resolution walk for a run — snapshot plus its provenance.

    Resolves the effective ``vocabulary`` and ``corrections`` by PER-FIELD
    REPLACEMENT (ADR 0002): each field independently takes its first present
    layer in the order explicit per-run pack override (a CLI/sidecar name) →
    project field → folder pack field → global baseline (the default pack unioned
    with the operator's ``app_settings`` glossary/corrections). Membership walks
    the relation, not the path: ``media_folder_id`` is the run's owning folder,
    read from the persisted ``MediaItem.media_folder_id`` so reused, moved, or
    operator-assigned media resolve against their stored folder, never a
    re-inferred path prefix (ADR 0002 addendum). It is ``None`` for an upload/URL
    submitted without a folder pick, which then takes the global baseline unless
    an explicit name is supplied.

    A project's ``vocabulary``/``corrections`` are nullable: NULL inherits the
    layer below, an empty list is "explicitly none" and wins. The pack IDENTITY
    (name, description, prompt fragments, name seeds) always comes from the
    resolved pack (explicit → folder → default); a project replaces ONLY its two
    fields. An explicit or folder-pack layer replaces the global baseline, so —
    unlike the pre-#153 behavior — it stops inheriting the global glossary and
    corrections.

    The snapshot is stamped ``config_resolution_version: 2`` so the worker uses
    the frozen vocabulary as-is instead of re-unioning the live glossary; every
    pre-#153 (unversioned) run keeps its live-union path, byte-identical. The
    returned :class:`EffectiveConfigProvenance` records which branch each field
    took so the re-run preview can show it without a second, drift-prone walk.

    ``extra_vocabulary`` adds sidecar terms after per-field resolution, moving
    duplicates to the tail and recording their transcription budget priority in
    ``sidecar_vocabulary``. An empty tuple leaves the snapshot unchanged.

    ``extra_name_seeds`` (issue #104) are sidecar speaker names, unioned onto the
    resolved pack's ``name_seeds`` inside this freeze. Raises
    :class:`~voxint.domain_packs.base.DomainPackError` on an unresolvable name or
    a malformed project correction — never a silent fallback.
    """
    resolved = settings or get_settings()
    # The global (app_settings) and relational (folder+project) layers are read in
    # separate statements under READ COMMITTED, so the frozen snapshot is "config
    # as of these reads": a concurrent edit that touches both layers between them is
    # not atomically isolated and could freeze a hybrid that was never simultaneously
    # effective. Accepted for a single-operator deployment (one operator, no
    # competing config writers); tighten to one joined read or a locking boundary
    # only if that assumption ever changes. _folder_and_project keeps folder+project
    # mutually consistent via its joinedload.
    row = get_app_settings(session)

    folder: MediaFolder | None = None
    project: Project | None = None
    if media_folder_id is not None:
        folder, project = _folder_and_project(session, media_folder_id)

    # Pack identity: an explicit name wins; else the owning folder's pack; else
    # the default. resolve_domain_pack_by_name raises on an unknown name (loud,
    # never a silent default) — the same posture as the pre-#153 path.
    is_explicit = domain_pack_name is not None
    if domain_pack_name is not None:
        base_pack = resolve_domain_pack_by_name(domain_pack_name, resolved)
        folder_pack_present = False
    elif folder is not None and folder.domain_pack is not None:
        base_pack = resolve_domain_pack_by_name(folder.domain_pack, resolved)
        folder_pack_present = True
    else:
        base_pack = default_domain_pack(resolved)
        folder_pack_present = False
    snapshot = base_pack.to_mapping()

    # Vocabulary, first present layer in the order explicit > project > folder >
    # global. dedup_order_preserving canonicalizes every branch so the frozen
    # list IS the effective list (the global-baseline union then equals what the
    # v1 worker computed live for a default-pack run: D(pack + D(app)) ==
    # D(pack + app)). An explicit or folder-pack layer keeps just the resolved
    # pack's words — it no longer inherits the global glossary.
    if is_explicit:
        vocab = dedup_order_preserving(snapshot["vocabulary"])
        vocabulary_source = "explicit"
    elif project is not None and project.vocabulary is not None:
        vocab = dedup_order_preserving(project.vocabulary)
        vocabulary_source = "project"
    elif folder_pack_present:
        vocab = dedup_order_preserving(snapshot["vocabulary"])
        vocabulary_source = "folder"
    else:
        glossary = row.vocabulary if row is not None and row.vocabulary else ()
        vocab = dedup_order_preserving((*snapshot["vocabulary"], *glossary))
        vocabulary_source = "global"
    snapshot["vocabulary"] = list(vocab)
    sidecar_terms = dedup_order_preserving(extra_vocabulary)
    if sidecar_terms:
        reserved = set(sidecar_terms)
        snapshot["vocabulary"] = [t for t in vocab if t not in reserved] + list(sidecar_terms)
        snapshot["sidecar_vocabulary"] = list(sidecar_terms)

    # Corrections, same precedence. An explicit or folder-pack layer keeps the
    # resolved pack's own rules (no app_settings union); a project REPLACES with
    # its own list, validated INTERNALLY (never unioned against the now-masked
    # pack, whose collisions are irrelevant); the global baseline unions the
    # operator's console corrections exactly as the pre-#153 freeze did.
    if is_explicit:
        corrections_source = "explicit"
    elif project is not None and project.corrections is not None:
        snapshot["corrections"] = [
            rule.to_mapping() for rule in parse_corrections(project.corrections)
        ]
        corrections_source = "project"
    elif folder_pack_present:
        corrections_source = "folder"
    else:
        if row is not None and row.corrections:
            snapshot = union_pack_corrections(snapshot, row.corrections)
        corrections_source = "global"

    if extra_name_seeds:
        snapshot = union_pack_name_seeds(snapshot, extra_name_seeds)
    # Stamp LAST, after every helper that rebuilds the mapping via dict(...), so
    # the version key can never be dropped by a copy inside union_pack_*.
    snapshot["config_resolution_version"] = 2
    provenance = EffectiveConfigProvenance(
        pack_name=snapshot["name"],
        vocabulary_source=vocabulary_source,
        corrections_source=corrections_source,
        folder_path=folder.path if folder is not None else None,
        project_name=project.name if project is not None else None,
    )
    return snapshot, provenance


def _run_domain_pack_snapshot(
    session: Session,
    media_folder_id: uuid.UUID | None,
    *,
    settings: Settings | None,
    domain_pack_name: str | None,
    extra_name_seeds: tuple[str, ...] = (),
    extra_vocabulary: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Freeze the config-resolution snapshot for a NEW run (issues #11, #153).

    Thin wrapper over :func:`_resolve_run_config` for the freeze path, which needs
    only the snapshot dict. The provenance leg feeds the read-only re-run preview.
    """
    snapshot, _ = _resolve_run_config(
        session,
        media_folder_id,
        settings=settings,
        domain_pack_name=domain_pack_name,
        extra_name_seeds=extra_name_seeds,
        extra_vocabulary=extra_vocabulary,
    )
    return snapshot


def preview_effective_config(
    session: Session,
    media_folder_id: uuid.UUID | None,
    *,
    settings: Settings | None = None,
    domain_pack_name: str | None = None,
) -> EffectiveConfigPreview:
    """The config a fresh run would freeze right now — read-only and advisory.

    Runs the SAME resolution walk the dispatch uses (:func:`_resolve_run_config`),
    so for a given DB state the preview matches exactly what a re-run would freeze.
    It commits nothing and has no side effects, so it is safe to call outside the
    submit transaction. It is ADVISORY, not a promise: preview and confirm are
    separate READ COMMITTED reads, so a config edit between them means the minted
    run reflects confirm-time config, not this preview (the re-run confirm
    re-resolves; the caller says so on the confirm screen).
    """
    snapshot, provenance = _resolve_run_config(
        session,
        media_folder_id,
        settings=settings,
        domain_pack_name=domain_pack_name,
    )
    return EffectiveConfigPreview(
        pack_name=provenance.pack_name,
        vocabulary_count=len(snapshot["vocabulary"]),
        corrections_count=len(snapshot["corrections"]),
        vocabulary_source=provenance.vocabulary_source,
        corrections_source=provenance.corrections_source,
        folder_path=provenance.folder_path,
        project_name=provenance.project_name,
    )


def _effective_pack_name(domain_pack_name: str | None, sidecar: Sidecar | None) -> str | None:
    """The explicit pack name for a submission (issue #104 precedence).

    A caller-supplied name wins over the sidecar's, which wins over the folder
    mapping and the default (the sidecar is the more specific intent than the
    folder it sits in). Explicit ``is not None`` tests — an explicit empty
    string still reaches the resolver and fails loudly, exactly as today.
    """
    if domain_pack_name is not None:
        return domain_pack_name
    if sidecar is not None and sidecar.domain_pack is not None:
        return sidecar.domain_pack
    return None


def _resolve_speaker_hint(
    diarization_max_speakers: int | None,
    diarization_num_speakers: int | None,
    sidecar: Sidecar | None,
) -> tuple[int | None, int | None]:
    """Resolve the effective per-run diarization speaker-count hint (issue #128).

    Explicit caller arguments (the ``voxint submit`` flags) take priority per
    field over the YAML sidecar keys. An exact count subsumes a bound: when a
    ``num_speakers`` is in force the ``max`` is dropped, so the frozen row is
    unambiguous (the exact count wins at diarize time regardless).
    """
    max_hint = diarization_max_speakers
    num_hint = diarization_num_speakers
    if sidecar is not None:
        if max_hint is None:
            max_hint = sidecar.max_speakers
        if num_hint is None:
            num_hint = sidecar.num_speakers
    if num_hint is not None:
        max_hint = None
    return max_hint, num_hint


def submit_media_item(
    session: Session,
    source_path: str,
    *,
    settings: Settings | None = None,
    domain_pack_name: str | None = None,
    sidecar: Sidecar | None = None,
    diarization_max_speakers: int | None = None,
    diarization_num_speakers: int | None = None,
) -> SubmissionResult:
    """Create-or-reuse the MediaItem for ``source_path`` and queue a fresh run.

    DB-only: the caller owns the commit and, once it commits, calls
    :meth:`SubmissionResult.publish` (commit-before-publish). ``source_path`` is UNIQUE,
    so a repeated local path reuses its MediaItem while every submission still
    mints a distinct run. The run's config snapshot is frozen by per-field
    resolution off the media row's folder membership (issues #11, #153);
    ``domain_pack_name`` overrides the pack explicitly.

    ``sidecar`` (issue #104) applies the file's parsed YAML sidecar at THIS
    freeze point: speakers union into the pack snapshot's ``name_seeds``, notes
    seed ``operator_notes``, the whole mapping is stamped write-once onto the
    run, and the sidecar's ``domain_pack`` acts as the explicit name unless the
    caller passed one. Frozen at submit — editing the sidecar file afterwards
    changes nothing (the #84 posture).
    """
    # Create-or-adopt the media row FIRST so the snapshot resolves config against
    # its persisted folder membership (issue #153, ADR 0002), not the raw path — a
    # reused or moved MediaItem keeps the folder it was created with.
    media = _get_or_create_media(session, source_path)
    _guard_run_admission(session, media)
    domain_pack = _run_domain_pack_snapshot(
        session,
        media.media_folder_id,
        settings=settings,
        domain_pack_name=_effective_pack_name(domain_pack_name, sidecar),
        extra_name_seeds=sidecar.speakers if sidecar is not None else (),
        extra_vocabulary=sidecar.vocabulary if sidecar is not None else (),
    )
    max_hint, num_hint = _resolve_speaker_hint(
        diarization_max_speakers, diarization_num_speakers, sidecar
    )
    run = submit(
        session,
        media.id,
        domain_pack=domain_pack,
        sidecar=sidecar.raw if sidecar is not None else None,
        operator_notes=sidecar.notes if sidecar is not None else None,
        diarization_max_speakers=max_hint,
        diarization_num_speakers=num_hint,
    )
    return SubmissionResult(run_id=run.id)


def submit_media_item_if_new(
    session: Session,
    source_path: str,
    *,
    settings: Settings | None = None,
    domain_pack_name: str | None = None,
    sidecar: Sidecar | None = None,
    diarization_max_speakers: int | None = None,
    diarization_num_speakers: int | None = None,
    picked_up_by_sweep_at: datetime | None = None,
    picked_up_from_folder: str | None = None,
) -> SubmissionResult | None:
    """Queue a run for ``source_path`` ONLY if no MediaItem claims it yet.

    Unlike :func:`submit_media_item` — which reuses an existing MediaItem and always
    mints a *fresh* run — this inserts the MediaItem and mints its run atomically,
    and returns ``None`` when ``source_path`` already exists. That makes it the safe
    primitive for the first-run wizard's "scan for existing media" confirm step: a
    double-clicked confirm, a re-scan, or two concurrent confirms cannot each queue
    another run for a file already ingested. The INSERT is contained in a SAVEPOINT
    so the losing racer's UNIQUE(source_path) conflict rolls back only that insert —
    not the caller's batch transaction — and is reported as ``None`` (skip), never an
    error (mirrors :func:`_get_or_create_media`).

    DB-only, like the rest of this module: the caller commits the whole batch once,
    then calls :meth:`SubmissionResult.publish` on each returned result
    (commit-before-publish).

    ``sidecar`` (issue #104) applies exactly as in :func:`submit_media_item`:
    frozen at THIS submit — a sidecar edited (or first appearing) after the
    media file is already known does nothing, by design.
    """
    # Insert the media row FIRST (in the SAVEPOINT), then freeze config against its
    # folder membership (issue #153). A losing race rolls the insert back and skips
    # (None) before any snapshot work; the winner's snapshot resolves off its
    # persisted media_folder_id, not the raw path.
    media = MediaItem(
        source_path=source_path,
        media_folder_id=resolve_media_folder_id(session, source_path),
    )
    try:
        with session.begin_nested():
            session.add(media)
            session.flush()
    except IntegrityError:
        # Only a UNIQUE(source_path) conflict is the expected "already ingested"
        # skip (a prior submission, an earlier scan, or a concurrent confirm won the
        # race). Re-read to confirm the row now exists; re-raise anything else rather
        # than masking an unrelated integrity failure as a silent skip (mirrors
        # _get_or_create_media).
        existing = session.execute(
            select(MediaItem).where(MediaItem.source_path == source_path)
        ).scalar_one_or_none()
        if existing is None:
            raise
        return None
    _guard_run_admission(session, media)
    domain_pack = _run_domain_pack_snapshot(
        session,
        media.media_folder_id,
        settings=settings,
        domain_pack_name=_effective_pack_name(domain_pack_name, sidecar),
        extra_name_seeds=sidecar.speakers if sidecar is not None else (),
        extra_vocabulary=sidecar.vocabulary if sidecar is not None else (),
    )
    max_hint, num_hint = _resolve_speaker_hint(
        diarization_max_speakers, diarization_num_speakers, sidecar
    )
    run = submit(
        session,
        media.id,
        domain_pack=domain_pack,
        sidecar=sidecar.raw if sidecar is not None else None,
        operator_notes=sidecar.notes if sidecar is not None else None,
        diarization_max_speakers=max_hint,
        diarization_num_speakers=num_hint,
    )
    if picked_up_by_sweep_at is not None:
        media.picked_up_by_sweep_at = picked_up_by_sweep_at
        media.picked_up_from_folder = picked_up_from_folder
    return SubmissionResult(run_id=run.id)


def _guard_run_admission(session: Session, media: MediaItem) -> None:
    """Refuse runs that conflict with the media item's lifecycle state."""
    lock_media_row(session, media.id)
    if media.trashed_at is not None:
        raise ItemTrashedError(f"media item {media.id} is trashed")
    if media.purged_at is not None:
        raise ItemTrashedError(f"media item {media.id} is purged")
    if has_active_operation(session, media.id):
        raise OperationInProgressError(f"media item {media.id} has an active operation")


def _get_or_create_media(session: Session, source_path: str) -> MediaItem:
    """Return the MediaItem for ``source_path``, inserting it if absent.

    ``source_path`` is UNIQUE. Two callers can both observe no row and both try
    to insert; the loser's INSERT violates the constraint. Containing that INSERT
    in a SAVEPOINT means the conflict rolls back only the insert — not the
    caller's outer transaction — so we can re-read and adopt the row the winner
    committed. A concurrent submission thus still gets a MediaItem to mint its
    own run against, honouring "each submission mints a distinct run". (The API's
    uploads/URLs use uuid-namespaced paths that never collide; this guards the
    CLI's reuse-by-path and any future shared caller.)

    A newly-created row is assigned its folder membership (issue #153,
    ``media_folder_id``) from the deepest registered folder that contains
    ``source_path`` — ``None`` when it sits under none. Assignment happens once, at
    creation; a reused row keeps the membership it was created with.
    """
    existing = session.execute(
        select(MediaItem).where(MediaItem.source_path == source_path)
    ).scalar_one_or_none()
    if existing is not None:
        return existing
    media = MediaItem(
        source_path=source_path,
        media_folder_id=resolve_media_folder_id(session, source_path),
    )
    try:
        # add() inside the savepoint so a rolled-back attempt is expunged and
        # cannot be re-INSERTed at the caller's later flush/commit.
        with session.begin_nested():
            session.add(media)
            session.flush()
    except IntegrityError:
        return session.execute(
            select(MediaItem).where(MediaItem.source_path == source_path)
        ).scalar_one()
    return media


def requeue_failed_run(
    session: Session,
    run_id: uuid.UUID,
    *,
    expected_revision: int | None = None,
) -> RunSnapshot:
    """CAS-requeue a FAILED run at its failed stage, guarded by exact revision.

    Pass ``expected_revision`` to enforce exact-revision CAS from a caller that
    already knows the revision it means to act on (e.g. the API's requeue form):
    a mismatch raises :class:`StaleRevisionError` before any write, so a stale
    browser tab can never requeue a run that moved on. The CLI reads fresh and
    omits it — there is no gap to race within a single transaction.

    DB-only: the caller commits then lazily publishes ``voxint.run_pipeline``.
    Raises :class:`RunNotFoundError`, :class:`RunArchivedError`,
    :class:`RunNotFailedError`, :class:`MissingStageError`, or — from the
    CAS — ``StaleRevisionError`` / ``InvalidTransitionError``, which callers
    map to their own responses.
    """
    run = session.get(PipelineRun, run_id)
    if run is None:
        raise RunNotFoundError(run_id)
    if run.archived_at is not None:
        raise RunArchivedError(run_id)
    # Retry is a restart too: never for a hidden recording (#901).
    gone = media_gone(run.media_item)
    if gone is not None:
        raise RunMediaGoneError(run_id, gone)
    held = snapshot(run)
    if held.status is not RunStatus.FAILED:
        raise RunNotFailedError(run_id, held.status)
    if held.current_stage is None:
        raise MissingStageError(run_id)
    if expected_revision is not None and held.revision != expected_revision:
        raise StaleRevisionError(run_id, expected_revision)
    return cas_update_run(
        session,
        held,
        status=RunStatus.QUEUED,
        current_stage=held.current_stage,
    )


_CANCELLABLE_STATUSES = frozenset(
    {RunStatus.QUEUED, RunStatus.RUNNING, RunStatus.AWAITING_ADJUDICATION, RunStatus.PAUSED}
)


def cancel_run(
    session: Session,
    run_id: uuid.UUID,
    *,
    expected_revision: int | None = None,
) -> RunSnapshot:
    """CAS-cancel a live run (QUEUED / RUNNING / AWAITING_ADJUDICATION / PAUSED),
    guarded by exact revision.

    Cancellation is *cooperative* and pure DB state: it drives the existing
    ``→ CANCELLED`` transition and the caller commits — there is nothing to
    publish (unlike submit/requeue). A worker mid-run observes the cancel only at
    its next stage boundary or when its post-stage CAS loses to this one; the
    currently executing stage body still runs to completion first, so cancel is
    not an immediate process kill. A QUEUED run cancelled before dispatch simply
    never starts. The run keeps its ``current_stage`` so the console shows where
    it stopped (a fresh QUEUED run naturally carries ``None``).

    Idempotent: cancelling an already-CANCELLED run is a no-op that returns the
    current snapshot (a double-click / stale tab gets success, not a 409). Pass
    ``expected_revision`` for exact-revision CAS from a form: a mismatch on a
    still-live run raises :class:`StaleRevisionError` before any write.

    Raises :class:`RunNotFoundError`, :class:`RunNotCancellableError` (COMPLETED /
    FAILED), or — from the CAS — ``StaleRevisionError`` / ``InvalidTransitionError``.
    """
    run = session.get(PipelineRun, run_id)
    if run is None:
        raise RunNotFoundError(run_id)
    held = snapshot(run)
    if held.status is RunStatus.CANCELLED:
        return held  # idempotent: already cancelled, nothing to do
    if held.status not in _CANCELLABLE_STATUSES:
        raise RunNotCancellableError(run_id, held.status)
    if expected_revision is not None and held.revision != expected_revision:
        raise StaleRevisionError(run_id, expected_revision)
    try:
        return cas_update_run(
            session,
            held,
            status=RunStatus.CANCELLED,
            current_stage=held.current_stage,
        )
    except StaleRevisionError:
        # A CONCURRENT cancel won the CAS between our read and write (two racing
        # POSTs that both passed the revision guard on the same live revision).
        # Re-read: if the run is now CANCELLED, this is still an idempotent
        # success — a genuine double-click must not leave one operator with a
        # spurious 409. Any other stale outcome (the run advanced under us) is a
        # real stale-view conflict and re-raises. This is the concurrent twin of
        # the already-CANCELLED short-circuit above.
        session.expire(run)
        fresh = snapshot(run)
        if fresh.status is RunStatus.CANCELLED:
            return fresh
        raise


_PAUSABLE_STATUSES = frozenset({RunStatus.QUEUED, RunStatus.RUNNING})


def pause_run(
    session: Session,
    run_id: uuid.UUID,
    *,
    expected_revision: int | None = None,
) -> RunSnapshot:
    """CAS-pause a live run (QUEUED / RUNNING), guarded by exact revision.

    Pause is cooperative and pure DB state (like cancel): a worker mid-run
    observes the pause at its next stage boundary. A QUEUED run paused before
    dispatch is held and will not start until resumed.

    Idempotent: pausing an already-PAUSED run returns the current snapshot.
    ``AWAITING_ADJUDICATION`` is excluded — it is already pipeline-paused.
    """
    run = session.get(PipelineRun, run_id)
    if run is None:
        raise RunNotFoundError(run_id)
    held = snapshot(run)
    if held.status is RunStatus.PAUSED:
        return held
    if held.status not in _PAUSABLE_STATUSES:
        raise RunNotPausableError(run_id, held.status)
    if expected_revision is not None and held.revision != expected_revision:
        raise StaleRevisionError(run_id, expected_revision)
    try:
        return cas_update_run(
            session,
            held,
            status=RunStatus.PAUSED,
            current_stage=held.current_stage,
        )
    except StaleRevisionError:
        session.expire(run)
        fresh = snapshot(run)
        if fresh.status is RunStatus.PAUSED:
            return fresh
        raise


def resume_run(
    session: Session,
    run_id: uuid.UUID,
    *,
    expected_revision: int | None = None,
) -> RunSnapshot:
    """CAS-resume a PAUSED run by transitioning it back to QUEUED.

    The caller commits then lazily publishes the appropriate Celery task.
    """
    run = session.get(PipelineRun, run_id)
    if run is None:
        raise RunNotFoundError(run_id)
    if run.archived_at is not None:
        raise RunArchivedError(run_id)
    held = snapshot(run)
    if held.status is not RunStatus.PAUSED:
        raise RunNotPausedError(run_id, held.status)
    if expected_revision is not None and held.revision != expected_revision:
        raise StaleRevisionError(run_id, expected_revision)
    return cas_update_run(
        session,
        held,
        status=RunStatus.QUEUED,
        current_stage=held.current_stage,
    )


_RESTARTABLE_STATUSES = frozenset({RunStatus.COMPLETED, RunStatus.FAILED, RunStatus.CANCELLED})


def restart_impact(
    session: Session,
    run_id: uuid.UUID,
    *,
    from_stage: Stage | None = None,
    marks: EffectiveMarks | None = None,
) -> RestartImpact:
    """Inspect what a restart would destroy or invalidate for *run_id*.

    When *from_stage* is ``None`` (full restart from ACQUIRE), all counts
    apply. Stage-aware gate profiles:

    - ACQUIRE / PREPARE / TRANSCRIBE: full counts (segments are deleted).
    - DIARIZE_EMBED: segments survive, so segment-scope decisions and
      enrichment evidence are zero; label-scope risk remains (labels
      may shift). The restart also clears every segment's clean-up text and
      reruns Enhance + match, so ``review_lines_rewritten`` is counted (#830).
    - ENHANCE_MATCH: no decisions or evidence are touched, but the pass
      rewrites every segment's clean-up text, so ``review_lines_rewritten``
      counts the lines whose review work can stop matching (#830).
    - FINALIZE: all zeros (safe for all runs).

    Voided decisions (those with a matching REVOKE) and REVOKE rows
    themselves are excluded from counts so runs whose decisions have
    already been revoked report accurate active-decision counts. The
    segment-scope count is of effective overrides: scopes whose newest row
    is an ASSIGN.

    *marks* is the run's effective word-mark overlay when the caller already
    loaded it (the run page reuses one load for several counts); ``None``
    loads it here when a count needs it.
    """
    from voxint.adjudication.resolver import newest_in_scope
    from voxint.adjudication.word_marks import effective_marks
    from voxint.db.models import (
        AdjudicationDecision,
        Decision,
        EnrichmentCandidateEvidence,
        SegmentPieceState,
        SegmentReviewState,
        SpeakerEmbedding,
        TranscriptSegment,
    )

    stage_idx = STAGE_ORDER.index(from_stage) if from_stage is not None else 0
    enhance_idx = STAGE_ORDER.index(Stage.ENHANCE_MATCH)
    diarize_idx = STAGE_ORDER.index(Stage.DIARIZE_EMBED)

    if stage_idx > enhance_idx:
        return RestartImpact(
            label_scope_decisions=0,
            segment_scope_decisions=0,
            enrichment_evidence=0,
            derived_embeddings=0,
        )
    if stage_idx == enhance_idx:
        return RestartImpact(
            label_scope_decisions=0,
            segment_scope_decisions=0,
            enrichment_evidence=0,
            derived_embeddings=0,
            review_lines_rewritten=_review_work_segment_count(session, run_id, marks),
        )

    revoked_ids = (
        select(AdjudicationDecision.voids_decision_id)
        .where(
            AdjudicationDecision.pipeline_run_id == run_id,
            AdjudicationDecision.decision == Decision.REVOKE.value,
            AdjudicationDecision.voids_decision_id.is_not(None),
        )
        .scalar_subquery()
    )

    label_scope = (
        session.scalar(
            select(func.count())
            .select_from(AdjudicationDecision)
            .where(
                AdjudicationDecision.pipeline_run_id == run_id,
                AdjudicationDecision.transcript_segment_id.is_(None),
                AdjudicationDecision.decision != Decision.REVOKE.value,
                AdjudicationDecision.id.not_in(revoked_ids),
                AdjudicationDecision.detached_at.is_(None),
            )
        )
        or 0
    )

    if stage_idx >= diarize_idx:
        return RestartImpact(
            label_scope_decisions=label_scope,
            segment_scope_decisions=0,
            enrichment_evidence=0,
            derived_embeddings=0,
            review_lines_rewritten=_review_work_segment_count(session, run_id, marks),
        )

    # Effective overrides only (issue #718): scopes whose newest row is an
    # ASSIGN, as segment_states reduces them. An assign then its undo leaves none.
    # A word range that no longer matches a current split child still counts,
    # as it would apply again if that boundary returned. The
    # superseded rows are still voided before the segments are deleted.
    # One pass: the choices, and the distinct lines they sit on (#872).
    segment_scope, segment_scope_lines = session.execute(
        select(
            func.count(),
            func.count(func.distinct(AdjudicationDecision.transcript_segment_id)),
        )
        .select_from(AdjudicationDecision)
        .where(
            AdjudicationDecision.pipeline_run_id == run_id,
            AdjudicationDecision.transcript_segment_id.is_not(None),
            AdjudicationDecision.decision == Decision.ASSIGN.value,
            AdjudicationDecision.speaker_id.is_not(None),
            AdjudicationDecision.id.not_in(revoked_ids),
            AdjudicationDecision.detached_at.is_(None),
            newest_in_scope(AdjudicationDecision),
        )
    ).one()
    evidence = (
        session.scalar(
            select(func.count())
            .select_from(EnrichmentCandidateEvidence)
            .join(
                TranscriptSegment,
                EnrichmentCandidateEvidence.transcript_segment_id == TranscriptSegment.id,
            )
            .where(TranscriptSegment.pipeline_run_id == run_id)
        )
        or 0
    )
    derived_embeddings = (
        session.scalar(
            select(func.count())
            .select_from(SpeakerEmbedding)
            .where(SpeakerEmbedding.source_pipeline_run_id == run_id)
        )
        or 0
    )
    # A split line's pieces carry their own text and marks (slice 3); a
    # restart that deletes the segments loses those too. One query per count:
    # the line rows plus the live piece rows.
    def _with_pieces(line_column: Any, piece_column: Any) -> int:
        lines = (
            select(func.count())
            .select_from(SegmentReviewState)
            .where(SegmentReviewState.pipeline_run_id == run_id, line_column.is_not(None))
            .scalar_subquery()
        )
        pieces = (
            select(func.count())
            .select_from(SegmentPieceState)
            .where(
                SegmentPieceState.pipeline_run_id == run_id,
                SegmentPieceState.superseded_at.is_(None),
                piece_column.is_not(None),
            )
            .scalar_subquery()
        )
        return int(session.scalar(select(lines + pieces)) or 0)

    corrections = _with_pieces(
        SegmentReviewState.corrected_text, SegmentPieceState.corrected_text
    )
    verifications = _with_pieces(SegmentReviewState.verified_at, SegmentPieceState.verified_at)
    return RestartImpact(
        label_scope_decisions=label_scope,
        segment_scope_decisions=segment_scope,
        segment_scope_lines=segment_scope_lines,
        enrichment_evidence=evidence,
        derived_embeddings=derived_embeddings,
        corrections=corrections,
        verifications=verifications,
        word_marks=len(marks if marks is not None else effective_marks(session, run_id)),
    )


def review_work_line_count(
    session: Session, run_id: uuid.UUID, marks: EffectiveMarks | None = None
) -> int:
    """The run's lines carrying review work that a restart from Diarize + embed
    or Enhance + match can strand (#830). The predicate does not depend on the
    stage, so the run page computes it once for both menu rows."""
    return _review_work_segment_count(session, run_id, marks)


def _review_work_segment_count(
    session: Session, run_id: uuid.UUID, marks: EffectiveMarks | None = None
) -> int:
    """Count the run's segments that carry review work a re-enhance can strand (#830).

    A segment counts once if it has any of: a verified mark, a live piece row
    (a split line's piece text or mark), an active split cut, an effective
    clean-up (word) mark, or a live highlight covering it.
    Every segment counts whatever its current clean-up state: the pass clears
    and rewrites ``enhanced_text`` on all of them, and a different model or
    endpoint can change text that was cleaned up before. Text corrections do
    not exempt a segment: splits read the parent's words and enhanced text,
    and the Enhanced view shows the pipeline text even on corrected lines.
    One UNION query plus the one-query word-mark overlay (skipped when the
    caller passes *marks*); no per-segment work.
    """
    from sqlalchemy import union

    from voxint.adjudication.splits import ACTIVE_CUT
    from voxint.adjudication.word_marks import effective_marks
    from voxint.db.models import (
        SegmentPieceState,
        SegmentReviewState,
        SegmentSplitBoundary,
        TranscriptAnnotation,
        TranscriptSegment,
    )

    verified = select(SegmentReviewState.transcript_segment_id.label("segment_id")).where(
        SegmentReviewState.pipeline_run_id == run_id,
        SegmentReviewState.verified_at.is_not(None),
    )
    # A split line's piece rows (slice 3): its pieces' marks and edits.
    pieces = select(SegmentPieceState.transcript_segment_id.label("segment_id")).where(
        SegmentPieceState.pipeline_run_id == run_id,
        SegmentPieceState.superseded_at.is_(None),
    )
    split = select(SegmentSplitBoundary.parent_segment_id.label("segment_id")).where(
        SegmentSplitBoundary.pipeline_run_id == run_id, ACTIVE_CUT
    )
    highlighted = (
        select(TranscriptSegment.id.label("segment_id"))
        .join(
            TranscriptAnnotation,
            (TranscriptAnnotation.pipeline_run_id == TranscriptSegment.pipeline_run_id)
            & (TranscriptSegment.segment_index >= TranscriptAnnotation.start_segment_index)
            & (TranscriptSegment.segment_index <= TranscriptAnnotation.end_segment_index),
        )
        .where(
            TranscriptSegment.pipeline_run_id == run_id,
            TranscriptAnnotation.deleted_at.is_(None),
        )
    )
    ids: set[uuid.UUID] = set(
        session.execute(union(verified, pieces, split, highlighted)).scalars()
    )
    overlay = marks if marks is not None else effective_marks(session, run_id)
    ids.update(segment_id for segment_id, _start, _end in overlay)
    return len(ids)


# The run page's Restart choices in plain words (#893), each naming what a
# restart from that stage redoes: that stage and every one after it. The words
# follow the progress card's (``voxint.api.run_progress.STAGE_STEP_LABELS``)
# where they say enough; Enhance + match also names the clean-up, which is what
# a retry of it is usually for. Acquire
# gets the recording again (a no-op for an uploaded or local file), Finalize only
# marks the run finished.
RESTART_POINT_LABELS: dict[Stage, str] = {
    Stage.ACQUIRE: "From getting the recording",
    Stage.PREPARE: "From preparing audio",
    Stage.TRANSCRIBE: "From transcribing",
    Stage.DIARIZE_EMBED: "From separating voices",
    Stage.ENHANCE_MATCH: "From the clean-up and speaker matching",
    Stage.FINALIZE: "From the last step only",
}


def restart_stage_profiles(
    full_impact: RestartImpact,
    *,
    review_lines: int = 0,
) -> list[dict[str, object]]:
    """Derive per-stage restart profiles from a full-restart impact.

    Returns one dict per STAGE_ORDER member with keys: stage, label,
    requires_void, label_risk, label_count, corrections, verifications,
    word_marks, review_lines, safe.  No DB queries -- pure projection of the
    counts in *full_impact* and *review_lines* (:func:`review_work_line_count`),
    which lands on the Diarize + embed and Enhance + match rows (#830).
    """
    _LABELS = RESTART_POINT_LABELS
    enhance_idx = STAGE_ORDER.index(Stage.ENHANCE_MATCH)
    diarize_idx = STAGE_ORDER.index(Stage.DIARIZE_EMBED)
    profiles: list[dict[str, object]] = []
    for i, stage in enumerate(STAGE_ORDER):
        if i >= enhance_idx:
            rewritten = review_lines if i == enhance_idx else 0
            profiles.append(
                {
                    "stage": stage.value,
                    "label": _LABELS[stage],
                    "requires_void": False,
                    "label_risk": False,
                    "label_count": 0,
                    "corrections": 0,
                    "verifications": 0,
                    "word_marks": 0,
                    "review_lines": rewritten,
                    "safe": rewritten == 0,
                }
            )
        elif i >= diarize_idx:
            profiles.append(
                {
                    "stage": stage.value,
                    "label": _LABELS[stage],
                    "requires_void": False,
                    "label_risk": full_impact.label_scope_decisions > 0,
                    "label_count": full_impact.label_scope_decisions,
                    "corrections": 0,
                    "verifications": 0,
                    "word_marks": 0,
                    "review_lines": review_lines,
                    "safe": full_impact.label_scope_decisions == 0 and review_lines == 0,
                }
            )
        else:
            profiles.append(
                {
                    "stage": stage.value,
                    "label": _LABELS[stage],
                    "requires_void": full_impact.requires_void,
                    "label_risk": (
                        not full_impact.requires_void and full_impact.label_scope_decisions > 0
                    ),
                    "label_count": full_impact.label_scope_decisions,
                    "corrections": full_impact.corrections,
                    "verifications": full_impact.verifications,
                    "word_marks": full_impact.word_marks,
                    "review_lines": 0,
                    "safe": (
                        not full_impact.requires_void
                        and full_impact.label_scope_decisions == 0
                        and not full_impact.has_editorial_work
                    ),
                }
            )
    return profiles


def _void_run_decisions(
    session: Session, run_id: uuid.UUID, *, label_scope_only: bool = False
) -> int:
    """Bulk-insert REVOKE rows for all unvoided decisions in this run.

    With *label_scope_only*, only rulings on a whole voice label (no
    transcript segment) are voided: a restart from Diarize keeps the lines, so
    a ruling on one line still holds, but a label can now be a different voice.

    Returns the count of newly voided decisions.  Idempotent: already-voided
    decisions (from prior undo or a retried restart) are skipped.
    """
    from voxint.adjudication.ledger import RESTART_VOID_KEY_PREFIX, record_decision
    from voxint.db.models import AdjudicationDecision, Decision

    voided_subq = select(AdjudicationDecision.voids_decision_id).where(
        AdjudicationDecision.pipeline_run_id == run_id,
        AdjudicationDecision.decision == Decision.REVOKE.value,
        AdjudicationDecision.voids_decision_id.is_not(None),
    )
    query = select(AdjudicationDecision).where(
        AdjudicationDecision.pipeline_run_id == run_id,
        AdjudicationDecision.decision != Decision.REVOKE.value,
        AdjudicationDecision.id.not_in(voided_subq),
    )
    if label_scope_only:
        query = query.where(AdjudicationDecision.transcript_segment_id.is_(None))
    targets = list(session.execute(query).scalars())
    for target in targets:
        record_decision(
            session,
            pipeline_run_id=run_id,
            diarization_label=target.diarization_label,
            decision=Decision.REVOKE,
            operator="system:restart-void",
            idempotency_key=f"{RESTART_VOID_KEY_PREFIX}{run_id}:{target.id}",
            voids_decision_id=target.id,
        )
    session.flush()
    return len(targets)


def _placeholder_ids(session: Session, speaker_ids: set[uuid.UUID]) -> frozenset[uuid.UUID]:
    """Which of *speaker_ids* are unnamed auto-saved "Voice N" placeholders."""
    from voxint.adjudication.voice_names import placeholder_name, unnamed_placeholder_ids
    from voxint.db.models import Speaker

    if not speaker_ids:
        return frozenset()
    shaped = {
        speaker.id
        for speaker in session.scalars(select(Speaker).where(Speaker.id.in_(list(speaker_ids))))
        if placeholder_name(speaker.display_name)
    }
    return unnamed_placeholder_ids(session, shaped)


def _emptied_placeholders(
    session: Session, run_id: uuid.UUID, placeholder_ids: set[uuid.UUID]
) -> set[uuid.UUID]:
    """The placeholders this restart leaves with nothing: no voice sample at all
    and no ruling in another recording. Each is locked first, skipping one that
    another transaction holds (a link being written elsewhere): it may be about
    to gain a sample, so its lines are left alone."""
    from voxint.db.models import AdjudicationDecision, Decision, Speaker, SpeakerEmbedding

    if not placeholder_ids:
        return set()
    locked = set(
        session.scalars(
            select(Speaker.id)
            .where(Speaker.id.in_(list(placeholder_ids)))
            .with_for_update(skip_locked=True)
        )
    )
    with_samples = set(
        session.scalars(
            select(SpeakerEmbedding.speaker_id).where(
                SpeakerEmbedding.speaker_id.in_(list(locked))
            )
        )
    )
    elsewhere = set(
        session.scalars(
            select(AdjudicationDecision.speaker_id).where(
                AdjudicationDecision.speaker_id.in_(list(locked)),
                AdjudicationDecision.pipeline_run_id != run_id,
                AdjudicationDecision.decision != Decision.REVOKE.value,
            )
        )
    )
    return locked - with_samples - elsewhere


def _reset_lines_naming(
    session: Session, run_id: uuid.UUID, speaker_ids: set[uuid.UUID]
) -> int:
    """Append an ``inherit`` in every line or word-range scope of this run whose
    effective ruling names one of *speaker_ids*, so those lines follow their
    voice label again. Returns the number of resets."""
    from voxint.adjudication.ledger import RESTART_VOID_KEY_PREFIX, record_decision
    from voxint.adjudication.resolver import segment_states, word_range_states
    from voxint.db.models import Decision

    if not speaker_ids:
        return 0
    resets = 0
    for segment_id, override in segment_states(session, run_id).items():
        if override.speaker_id in speaker_ids:
            record_decision(
                session,
                pipeline_run_id=run_id,
                diarization_label=override.decision.diarization_label,
                decision=Decision.INHERIT,
                operator="system:restart-void",
                idempotency_key=f"{RESTART_VOID_KEY_PREFIX}{run_id}:inherit:{override.decision.id}",
                transcript_segment_id=segment_id,
            )
            resets += 1
    for (segment_id, start, end), override in word_range_states(session, run_id).items():
        if override.speaker_id in speaker_ids:
            record_decision(
                session,
                pipeline_run_id=run_id,
                diarization_label=override.decision.diarization_label,
                decision=Decision.INHERIT,
                operator="system:restart-void",
                idempotency_key=f"{RESTART_VOID_KEY_PREFIX}{run_id}:inherit:{override.decision.id}",
                transcript_segment_id=segment_id,
                start_word_index=start,
                end_word_index=end,
                retires_existing_range=True,
            )
            resets += 1
    session.flush()
    return resets


def _invalidate_run_embeddings(
    session: Session, run_id: uuid.UUID, *, labelled_only: bool = False
) -> int:
    """Delete speaker embeddings sourced from this run's decisions.

    With *labelled_only*, only samples taken from one of the run's voice
    labels go (a restart from Diarize replaces the labels, not the lines), and
    only unnamed "Voice N" placeholders are archived: a person you named stays
    on the roster, so naming the new voice again reuses them.
    Archive any speakers left with no embeddings and no live decisions.
    Returns the count of deleted embeddings.
    """
    from voxint.adjudication.undo import _archive_if_orphaned
    from voxint.db.models import AdjudicationDecision, Speaker, SpeakerEmbedding
    from voxint.speakers.roster import RosterBusyError

    query = select(SpeakerEmbedding).where(SpeakerEmbedding.source_pipeline_run_id == run_id)
    if labelled_only:
        query = query.where(SpeakerEmbedding.source_diarization_label.is_not(None))
    embeddings = list(session.execute(query).scalars())
    # Only the sample of the ruling that CREATED its speaker (an enrollment or
    # an auto-enroll creation: speaker and ruling share one transaction's
    # now()) can be what made the speaker. A learned sample or an auto-link to
    # someone who already existed must not archive a person created elsewhere.
    sourced = {
        e.source_adjudication_decision_id: e.speaker_id
        for e in embeddings
        if e.source_adjudication_decision_id is not None
    }
    affected_speaker_ids: set[uuid.UUID] = set()
    if sourced:
        created_together = session.execute(
            select(Speaker.id)
            .join(AdjudicationDecision, AdjudicationDecision.speaker_id == Speaker.id)
            .where(
                AdjudicationDecision.id.in_(list(sourced)),
                AdjudicationDecision.created_at == Speaker.created_at,
            )
        ).scalars()
        affected_speaker_ids = set(created_together)
    for e in embeddings:
        session.delete(e)
    session.flush()
    if labelled_only:
        affected_speaker_ids = set(_placeholder_ids(session, affected_speaker_ids))
        # A "Voice N" left with no sample at all can't be matched again, so a
        # line still given to it would keep it alive while the new pass saves
        # the same person as another "Voice N". Those lines follow their voice
        # again; a placeholder still heard elsewhere keeps its lines.
        emptied = _emptied_placeholders(session, run_id, affected_speaker_ids)
        _reset_lines_naming(session, run_id, emptied)
    for speaker_id in affected_speaker_ids:
        try:
            _archive_if_orphaned(session, speaker_id, on_contention="retry")
        except RosterBusyError as exc:
            # The clean-up could not lock the person or a recording they
            # are heard in. Refuse the restart (the caller rolls back, the
            # sample stays) rather than leave an orphan no later pass finds.
            raise RestartSpeakersBusyError(str(exc)) from exc
    return len(embeddings)


def _eager_invalidate_downstream(
    session: Session,
    run_id: uuid.UUID,
    from_stage: Stage,
) -> None:
    """Delete all outputs of stages >= *from_stage* so the run restarts clean.

    Called inside the restart transaction, after the impact check has passed.
    The delete sets mirror what each stage body writes (delete-then-insert),
    but applied eagerly before the run is re-queued. The cascading structure
    is cumulative: each stage's delete set includes everything later stages
    would also delete.
    """
    from sqlalchemy import delete, update

    from voxint.db.models import (
        DiarizationTurn,
        MatchCandidate,
        SpeakerAssignment,
        SynthdetectScore,
        TranscriptSegment,
    )

    stage_idx = STAGE_ORDER.index(from_stage)
    transcribe_idx = STAGE_ORDER.index(Stage.TRANSCRIBE)
    segments_will_be_deleted = stage_idx <= transcribe_idx

    # ENHANCE_MATCH: reset enhancement columns, delete match outputs.
    if stage_idx <= STAGE_ORDER.index(Stage.ENHANCE_MATCH):
        if not segments_will_be_deleted:
            from voxint.adjudication.piece_text import (
                refresh_run_effective_text,
                segments_with_piece_edits,
            )

            # A split line with edited piece text keeps its clean-up text
            # (meeting-lines slice 3): a reset could stop its pieces deriving
            # and hide the edits. The enhance stage skips it the same way.
            frozen = segments_with_piece_edits(session, run_id)
            reset = update(TranscriptSegment).where(TranscriptSegment.pipeline_run_id == run_id)
            if frozen:
                reset = reset.where(TranscriptSegment.id.not_in(frozen))
            session.execute(
                reset.values(enhanced_text=None, correction_trace=[], corrector_version=None)
            )
            refresh_run_effective_text(session, run_id)
        session.execute(
            delete(SpeakerAssignment).where(SpeakerAssignment.pipeline_run_id == run_id)
        )
        session.execute(delete(MatchCandidate).where(MatchCandidate.pipeline_run_id == run_id))

    # DIARIZE_EMBED: delete turns + synthdetect scores, null segment labels.
    if stage_idx <= STAGE_ORDER.index(Stage.DIARIZE_EMBED):
        session.execute(delete(SynthdetectScore).where(SynthdetectScore.pipeline_run_id == run_id))
        session.execute(delete(DiarizationTurn).where(DiarizationTurn.pipeline_run_id == run_id))
        if not segments_will_be_deleted:
            session.execute(
                update(TranscriptSegment)
                .where(TranscriptSegment.pipeline_run_id == run_id)
                .values(diarization_label=None)
            )
            # The new pass can hand a label to a different voice, so rulings
            # on whole labels, and the voice samples taken from them, go with
            # the old labels. Rulings on single lines stay. (Before Transcribe
            # everything is voided below.)
            _void_run_decisions(session, run_id, label_scope_only=True)
            _invalidate_run_embeddings(session, run_id, labelled_only=True)

    # TRANSCRIBE: void decisions, invalidate embeddings, then delete segments.
    # Voiding inserts REVOKEs so the append-only trigger allows the ON DELETE
    # SET NULL cascade to detach transcript_segment_id on decision and evidence
    # rows. Segment deletion cascades review states, split boundaries,
    # annotations, saved quotes, and learned-correction evidence.
    if segments_will_be_deleted:
        _void_run_decisions(session, run_id)
        _invalidate_run_embeddings(session, run_id)
        session.execute(
            delete(TranscriptSegment).where(TranscriptSegment.pipeline_run_id == run_id)
        )
        session.execute(
            update(PipelineRun)
            .where(PipelineRun.id == run_id)
            .values(
                initial_prompt=None,
                detected_language=None,
                detected_language_probability=None,
            )
        )

    # PREPARE: delete audio artifacts and chunks.
    if stage_idx <= STAGE_ORDER.index(Stage.PREPARE):
        session.execute(delete(AudioArtifact).where(AudioArtifact.pipeline_run_id == run_id))
        session.execute(delete(AudioChunk).where(AudioChunk.pipeline_run_id == run_id))

    # Clear any active review claim -- a reprocessed run re-entering
    # adjudication needs a fresh claim.
    session.execute(
        update(PipelineRun)
        .where(PipelineRun.id == run_id)
        .values(
            review_claim_token=None,
            review_claimed_by=None,
            review_claimed_at=None,
            review_claim_expires_at=None,
        )
    )

    session.flush()


def _validate_prerequisites(
    session: Session,
    run_id: uuid.UUID,
    from_stage: Stage,
) -> None:
    """Verify the upstream stage completed and its outputs exist.

    Raises :class:`RestartPrerequisiteError` when the run cannot start from
    *from_stage* because an upstream stage's outputs are missing.
    """
    from voxint.db.models import (
        StageRun,
        StageStatus,
        TranscriptSegment,
    )
    from voxint.media.integrity import openable_current, openable_path

    stage_idx = STAGE_ORDER.index(from_stage)
    if stage_idx == 0:
        run = session.get(PipelineRun, run_id)
        if run is None:
            raise RunNotFoundError(run_id)
        item = session.get(MediaItem, run.media_item_id)
        if item is None or item.trashed_at is not None or item.purged_at is not None:
            raise RestartPrerequisiteError(run_id, from_stage, "media item is trashed or purged")
        return

    upstream = STAGE_ORDER[stage_idx - 1]

    upstream_completed = (
        session.scalar(
            select(func.count())
            .select_from(StageRun)
            .where(
                StageRun.pipeline_run_id == run_id,
                StageRun.stage == upstream.value,
                StageRun.status == StageStatus.COMPLETED.value,
            )
        )
        or 0
    )
    if upstream_completed == 0:
        raise RestartPrerequisiteError(
            run_id,
            from_stage,
            f"upstream stage {upstream.value} has not completed",
            earliest_viable=_find_earliest_viable(session, run_id),
        )

    if from_stage == Stage.PREPARE:
        run = session.get(PipelineRun, run_id)
        if run is None:
            raise RunNotFoundError(run_id)
        item = session.get(MediaItem, run.media_item_id)
        if item is None or openable_current(get_settings().media_root, item) is None:
            raise RestartPrerequisiteError(
                run_id,
                from_stage,
                "acquired media file is missing",
                earliest_viable=Stage.ACQUIRE,
            )

    if from_stage == Stage.TRANSCRIBE:
        audio_path = session.scalar(
            select(AudioArtifact.path).where(
                AudioArtifact.pipeline_run_id == run_id,
                AudioArtifact.kind == "preprocessed_audio",
                AudioArtifact.reclaimed_at.is_(None),
            )
        )
        if not audio_path or openable_path(get_settings().media_root, audio_path) is None:
            raise RestartPrerequisiteError(
                run_id,
                from_stage,
                "preprocessed audio artifact is missing or reclaimed",
                earliest_viable=Stage.PREPARE,
            )

    # DIARIZE_EMBED labels these segments; ENHANCE_MATCH creates assignments.
    if from_stage in (Stage.DIARIZE_EMBED, Stage.ENHANCE_MATCH):
        has_segments = (
            session.scalar(
                select(func.count())
                .select_from(TranscriptSegment)
                .where(TranscriptSegment.pipeline_run_id == run_id)
            )
            or 0
        )
        if has_segments == 0:
            raise RestartPrerequisiteError(
                run_id,
                from_stage,
                "no transcript segments exist",
                earliest_viable=Stage.TRANSCRIBE,
            )

    # FINALIZE is a completion checkpoint; zero matching proposals is valid.


def _find_earliest_viable(session: Session, run_id: uuid.UUID) -> Stage:
    """Return the earliest stage from which a restart can begin."""
    from voxint.db.models import StageRun, StageStatus

    for i, _stage in enumerate(STAGE_ORDER):
        if i == 0:
            continue
        upstream = STAGE_ORDER[i - 1]
        completed = (
            session.scalar(
                select(func.count())
                .select_from(StageRun)
                .where(
                    StageRun.pipeline_run_id == run_id,
                    StageRun.stage == upstream.value,
                    StageRun.status == StageStatus.COMPLETED.value,
                )
            )
            or 0
        )
        if completed == 0:
            return STAGE_ORDER[max(0, i - 1)]
    return STAGE_ORDER[-1]


def restart_run(
    session: Session,
    run_id: uuid.UUID,
    *,
    from_stage: Stage | None = None,
    expected_revision: int | None = None,
    acknowledge_label_risk: bool = False,
    acknowledge_void: bool = False,
    acknowledge_editorial: bool = False,
) -> RunSnapshot:
    """CAS-restart a terminal run, optionally from a selected stage.

    *from_stage* ``None`` (the default) restarts from ACQUIRE (full restart).
    A named stage restarts from that point, keeping upstream outputs intact and
    eagerly deleting downstream outputs in the same transaction.

    The caller commits then publishes via
    ``pipeline_task_for_stage(from_stage)``.

    Raises :class:`RunRestartVoidRequiredError` when segment-scope adjudication
    decisions or enrichment evidence would be affected and *acknowledge_void*
    is not set.  When acknowledged, all decisions are voided via REVOKE, derived
    speaker embeddings are deleted, and the ON DELETE SET NULL cascade detaches
    the FK references so segments can be deleted.

    Raises :class:`RunRestartLabelRiskError` when label-scope decisions exist,
    *acknowledge_void* is not set (voiding subsumes label risk), and
    *acknowledge_label_risk* is not set, since re-diarization may reassign labels.

    Raises :class:`RunRestartEditorialLossError` when *acknowledge_editorial*
    is not set and the restart would delete corrections, verifications or
    clean-up marks, or (from Enhance + match, #830) rewrite the clean-up text
    under lines that carry review work.

    Raises :class:`RestartPrerequisiteError` when upstream stage outputs are
    missing and the run cannot start from the requested stage.
    """
    run = session.get(PipelineRun, run_id)
    if run is None:
        raise RunNotFoundError(run_id)
    session.refresh(run, with_for_update=True)
    if run.archived_at is not None:
        raise RunArchivedError(run_id)
    # Before any impact check: a hidden recording's run is never restarted,
    # from any stage (#901). Restoring it from the trash lifts this.
    gone = media_gone(run.media_item)
    if gone is not None:
        raise RunMediaGoneError(run_id, gone)
    held = snapshot(run)
    if held.status not in _RESTARTABLE_STATUSES:
        raise RunNotRestartableError(run_id, held.status)
    if expected_revision is not None and held.revision != expected_revision:
        raise StaleRevisionError(run_id, expected_revision)

    impact = restart_impact(session, run_id, from_stage=from_stage)
    if impact.requires_void and not acknowledge_void:
        raise RunRestartVoidRequiredError(run_id, impact)
    if impact.label_scope_decisions > 0 and not acknowledge_void and not acknowledge_label_risk:
        raise RunRestartLabelRiskError(run_id, impact.label_scope_decisions)
    if impact.has_editorial_work and not acknowledge_editorial:
        raise RunRestartEditorialLossError(
            run_id,
            impact.corrections,
            impact.verifications,
            impact.word_marks,
            impact.review_lines_rewritten,
        )

    effective_stage = from_stage if from_stage is not None else Stage.ACQUIRE

    _validate_prerequisites(session, run_id, effective_stage)

    try:
        _eager_invalidate_downstream(session, run_id, effective_stage)
    except IntegrityError:
        session.rollback()
        fresh_impact = restart_impact(session, run_id, from_stage=from_stage)
        raise RunRestartVoidRequiredError(run_id, fresh_impact) from None

    return cas_update_run(
        session,
        held,
        status=RunStatus.QUEUED,
        current_stage=from_stage,
        error=None,
        processing_cycle=held.processing_cycle + 1,
    )


# Terminal statuses eligible for archive and derived-media deletion. FAILED is
# included: it is not cancellable, but it *is* a settled outcome an operator may
# want to hide or clear (it stays requeueable only until archived — see the
# archived-run guard on requeue). PAUSED is excluded: it is live (resume or
# cancel first).
_ARCHIVABLE_STATUSES = frozenset({RunStatus.COMPLETED, RunStatus.FAILED, RunStatus.CANCELLED})


def archive_run(session: Session, run_id: uuid.UUID) -> PipelineRun:
    """Soft-archive a terminal run: hide it from ``/runs`` and the review queue
    while keeping every row (incl. the append-only ledger) intact.

    Archive is operator-visibility metadata — a single ``archived_at`` stamp,
    deliberately OUTSIDE the CAS revision and orthogonal to ``status`` (mirrors
    :func:`save_operator_notes`' last-write-wins handling). No revision bump, so a
    stale tab never 409s on it. **Idempotent**: archiving an already-archived run
    returns it unchanged. Only terminal runs (COMPLETED / FAILED / CANCELLED) may
    be archived — a live run raises :class:`RunNotArchivableError` (cancel first).

    DB-only: the caller owns the commit. Raises :class:`RunNotFoundError`.
    """
    run = session.get(PipelineRun, run_id)
    if run is None:
        raise RunNotFoundError(run_id)
    if run.archived_at is not None:
        return run  # idempotent: already archived, nothing to do
    status = RunStatus(run.status)
    if status not in _ARCHIVABLE_STATUSES:
        raise RunNotArchivableError(run_id, status)
    run.archived_at = datetime.now(UTC)
    return run


def unarchive_run(session: Session, run_id: uuid.UUID) -> PipelineRun:
    """Reverse :func:`archive_run` — clear ``archived_at`` so the run reappears.

    Always allowed (reversibility is the whole point of soft-archive) and
    **idempotent**: un-archiving a run that is not archived is a no-op success.
    Last-write-wins, no revision bump, DB-only. Raises :class:`RunNotFoundError`.
    """
    run = session.get(PipelineRun, run_id)
    if run is None:
        raise RunNotFoundError(run_id)
    run.archived_at = None  # idempotent even when already NULL
    return run


@dataclass(frozen=True)
class MediaDeletePlan:
    """Outcome of the DB half of :func:`delete_run_derived_media`.

    ``paths`` are the confined absolute filesystem paths the CALLER must unlink
    *after committing* (commit-before-side-effect: a rolled-back transaction must
    never leave the DB pointing at a file already deleted). Pass them to
    :func:`unlink_media_paths` once the session has committed.
    """

    rows_deleted: int
    paths: tuple[Path, ...]


@dataclass(frozen=True)
class MediaUnlinkResult:
    """Result of the post-commit unlink pass. All counts are non-fatal — a
    partial filesystem failure never fails the operator's action."""

    files_deleted: int
    files_missing: int
    files_failed: int


def _confined_media_path(root: Path, rel_path: str) -> Path | None:
    """Resolve ``rel_path`` under ``root`` and return it only if it stays inside.

    Defense in depth: the stored ``AudioArtifact``/``AudioChunk`` paths are
    relative and trusted, but a malformed or absolute value must never let a
    delete escape ``MEDIA_ROOT``. ``resolve()`` also collapses any ``..`` and
    follows symlinks, so a link pointing outside the root is skipped, not
    followed. Returns ``None`` (skip) for anything that escapes.
    """
    candidate = (root / rel_path).resolve()
    try:
        candidate.relative_to(root)
    except ValueError:
        logger.warning("skipping media path outside MEDIA_ROOT: %r", rel_path)
        return None
    return candidate


def delete_run_derived_media(
    session: Session, run_id: uuid.UUID, *, media_root: Path
) -> MediaDeletePlan:
    """Delete a run's DERIVED audio (``AudioArtifact`` + ``AudioChunk``) rows and
    return their files for the caller to unlink after commit.

    Scope is deliberately narrow (issue #5, v1): only this run's own derived
    audio — the preprocessed 16 kHz wav and the per-chunk files. It **never**
    touches ``MediaItem``/``source_path`` (the original source is a single file
    shared by every run of that media item; deleting it would orphan a sibling
    run — that is a separate, refcount-guarded v2 action) and never touches the
    evidence ledger (adjudication / transcript / diarization rows stay intact).

    DB-only, mirroring the module's commit-before-side-effect contract: it
    deletes the rows in the session and returns the confined absolute paths in a
    :class:`MediaDeletePlan`; the caller commits, then calls
    :func:`unlink_media_paths`. Terminal-only — a live run raises
    :class:`RunMediaNotDeletableError`. Raises :class:`RunNotFoundError`.
    """
    run = session.get(PipelineRun, run_id)
    if run is None:
        raise RunNotFoundError(run_id)
    status = RunStatus(run.status)
    if status not in _ARCHIVABLE_STATUSES:
        raise RunMediaNotDeletableError(run_id, status)

    root = media_root.resolve()
    rows: list[AudioArtifact | AudioChunk] = [
        *session.execute(select(AudioArtifact).where(AudioArtifact.pipeline_run_id == run_id))
        .scalars()
        .all(),
        *session.execute(select(AudioChunk).where(AudioChunk.pipeline_run_id == run_id))
        .scalars()
        .all(),
    ]
    seen: set[Path] = set()
    paths: list[Path] = []
    for row in rows:
        confined = _confined_media_path(root, row.path)
        if confined is not None and confined not in seen:
            seen.add(confined)
            paths.append(confined)
        session.delete(row)
    return MediaDeletePlan(rows_deleted=len(rows), paths=tuple(paths))


def unlink_media_paths(paths: tuple[Path, ...]) -> MediaUnlinkResult:
    """Best-effort unlink of derived-media files AFTER the DB delete committed.

    Idempotent and non-fatal: an already-missing file is counted, not raised (a
    retry after a partial crash is clean); any other filesystem error is logged
    and counted as ``files_failed`` so the operator's action still succeeds — the
    DB row is already gone, so nothing retries it: the orphaned file stays under
    ``artifacts/<run id>/`` until the operator removes it by hand. Never
    unlinks a directory (only file paths are stored); a directory or other
    ``OSError`` lands in ``files_failed``.
    """
    deleted = missing = failed = 0
    for path in paths:
        try:
            path.unlink()
            deleted += 1
        except FileNotFoundError:
            missing += 1
        except OSError as exc:
            failed += 1
            logger.warning("failed to unlink derived-media file %s: %s", path, exc)
    return MediaUnlinkResult(files_deleted=deleted, files_missing=missing, files_failed=failed)


def sanitize_upload_filename(filename: str) -> str:
    """Reduce a client-supplied filename to a safe bare basename, or reject it.

    Rejects empty, ``.``/``..``, either slash, control characters (incl. NUL),
    and names too long for one path component. Anything surviving is a plain
    basename with no traversal potential — the uuid-namespaced parent dir plus a
    final containment check are the second and third lines of defence.
    """
    name = (filename or "").strip()
    if not name:
        raise UploadValidationError("upload filename is empty")
    if "/" in name or "\\" in name:
        raise UploadValidationError("upload filename must not contain path separators")
    if name in (".", ".."):
        raise UploadValidationError("upload filename must not be '.' or '..'")
    if _CONTROL_CHARS.search(name):
        raise UploadValidationError("upload filename contains control characters")
    if len(name.encode("utf-8")) > _MAX_FILENAME_BYTES:
        raise UploadValidationError(f"upload filename exceeds {_MAX_FILENAME_BYTES} bytes")
    # os.path.basename is a no-op once slashes are rejected; keep it as a belt so
    # a future relaxation of the slash rule can never let a directory through.
    if os.path.basename(name) != name:
        raise UploadValidationError("upload filename must be a bare basename")
    return name


def validate_ingest_url(url: str) -> str:
    """Validate an ingest URL at the string level, returning it whitespace-trimmed.

    A thin wrapper over the shared string-level gate
    :func:`voxint.media.netcheck.parse_http_url` — the SINGLE policy for every
    outbound-fetch capability (URL ingestion and web research), so the rules can
    never diverge between consumers. This is the FIRST SSRF guard and gates row
    creation; the authoritative "resolves to a public address" check is re-done
    worker-side at download time (slice 6g). Errors are re-raised as
    :class:`UrlValidationError` with the historical ``"ingest "`` message prefix
    preserved byte-for-byte; messages never echo the URL, so a signed/secret
    query string cannot leak into a 422 body or logs.
    """
    try:
        return parse_http_url(url).url
    except UrlPolicyError as exc:
        raise UrlValidationError(f"ingest {exc}") from None


def _submission_dir(submission_id: str) -> str:
    """Validate the client's hidden ``submission_id`` and return its hex form.

    It namespaces the upload path, so it must be a real UUID: a client-chosen
    string could otherwise carry separators or collide with an unrelated path.
    """
    try:
        return uuid.UUID(submission_id).hex
    except (ValueError, AttributeError, TypeError) as exc:
        raise UploadValidationError("submission_id is not a valid UUID") from exc


def _stream_to_temp(dest_dir: Path, stream: BinaryIO, max_bytes: int) -> tuple[Path, int, str]:
    """Copy ``stream`` into a temp file beside its final home, bounded + hashed.

    Returns ``(temp_path, size_bytes, sha256_hex)``. The temp lives in
    ``dest_dir`` (the eventual parent) so the later publish is an atomic
    same-filesystem ``os.replace``. The size cap is enforced against the running
    total — the moment it is crossed we stop, unlink, and raise, so a lying
    Content-Length cannot write past the bound. Any failure cleans the temp.
    """
    fd, temp_name = tempfile.mkstemp(dir=dest_dir, prefix=".upload-", suffix=".part")
    temp_path = Path(temp_name)
    size = 0
    digest = hashlib.sha256()
    try:
        with os.fdopen(fd, "wb") as temp:
            while True:
                chunk = stream.read(_UPLOAD_CHUNK_BYTES)
                if not chunk:
                    break
                size += len(chunk)
                if size > max_bytes:
                    raise UploadTooLargeError(max_bytes)
                digest.update(chunk)
                temp.write(chunk)
            temp.flush()
            os.fsync(temp.fileno())
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            temp_path.unlink()
        raise
    return temp_path, size, digest.hexdigest()


def _replay_run(
    session: Session, media: MediaItem, *, size: int, sha256: str, domain_pack: dict[str, Any]
) -> SubmissionResult:
    """Resolve a same-``submission_id`` re-POST to its original run, or 409.

    The uuid-namespaced ``source_path`` already exists, so this is a form replay:
    identical bytes return the run created the first time (no duplicate run, no
    file rewrite); different bytes are a conflict we refuse. A stored MediaItem
    with no run is a partially-completed first attempt — heal it by submitting
    with ``domain_pack`` (the default snapshot resolved by the caller).
    """
    if media.size_bytes != size or media.sha256 != sha256:
        raise UploadConflictError(media.source_path)
    run = session.execute(
        select(PipelineRun)
        .where(PipelineRun.media_item_id == media.id)
        .order_by(PipelineRun.created_at.desc())
        .limit(1)
    ).scalar_one_or_none()
    if run is None:
        run = submit(session, media.id, domain_pack=domain_pack)
    return SubmissionResult(run_id=run.id)


def submit_upload(
    session: Session,
    *,
    stream: BinaryIO,
    filename: str,
    submission_id: str,
    media_root: Path,
    max_bytes: int,
    settings: Settings | None = None,
    domain_pack_name: str | None = None,
    media_folder_id: uuid.UUID | None = None,
) -> SubmissionResult:
    """Finalize a browser upload into an immutable MediaItem and queue a run.

    The bytes land at ``incoming/{submission_id}/{safe_name}`` — the server-issued
    ``submission_id`` namespaces the path so re-uploading a name never overwrites
    history, and a re-POST of the *same* form (same id, same bytes) is idempotent
    (see :func:`_replay_run`). The file is streamed to a temp in the final dir,
    size-capped and hashed, then atomically ``os.replace``\\d into place; the
    MediaItem records the first ``sha256``/``size_bytes`` the schema ever stores.

    Pre-commit filesystem exception: this is the one submit path that writes to
    disk before the caller's commit. The file is in place before the MediaItem row
    is committed, so a crash in between leaves an ``incoming/`` file with no row.
    A same-bytes retry re-inserts the row and replaces the file identically, and
    :func:`reconcile_orphaned_incoming` removes any left over at app startup.

    ``media_folder_id`` (Console 2.0 P2b, ADR 0002 addendum) is an OPTIONAL
    settings-folder pick: the uploaded bytes still land under ``incoming/`` — never
    moved into the folder — but the folder's (and its project's) vocabulary and
    corrections apply, and the run freezes against it. ``None`` (the default) keeps
    the pre-P2b global baseline, byte-identical. The caller validates the id
    exists before calling; the first submission's pick wins on an idempotent replay
    (``_replay_run`` never re-homes an existing row).

    Broker-free: the caller commits, then calls :meth:`SubmissionResult.publish`
    (commit-before-publish). Raises :class:`UploadValidationError` (bad name/id),
    :class:`UploadTooLargeError` (over the cap), or :class:`UploadConflictError`
    (replayed id, different bytes).
    """
    domain_pack = _run_domain_pack_snapshot(
        session,
        media_folder_id,
        settings=settings,
        domain_pack_name=domain_pack_name,
    )
    safe_name = sanitize_upload_filename(filename)
    sub = _submission_dir(submission_id)
    # The idempotency key is the full source_path (submission_id + safe_name), per
    # the plan's incoming/{uuid}/{safe_name} scheme: a true form replay (same id,
    # same file) is idempotent. Reusing a stale submission_id with a DIFFERENT
    # filename mints a separate run — harmless, but looser than keying on the id
    # alone, which would need a UNIQUE submission_id column (the 0005 migration in
    # Slice 6). Deliberately deferred.
    rel = str(PurePosixPath("incoming") / sub / safe_name)

    root = media_root.resolve()
    dest = (root / "incoming" / sub / safe_name).resolve()
    if not dest.is_relative_to(root):  # defence-in-depth; validated inputs can't escape
        raise UploadValidationError("upload path escapes the media root")
    dest.parent.mkdir(parents=True, exist_ok=True)

    temp_path, size, sha256 = _stream_to_temp(dest.parent, stream, max_bytes)
    published = False
    try:
        # Claim the source_path row BEFORE publishing the file. The filesystem
        # write is gated on winning source_path's UNIQUE insert, so a competing
        # upload for the same submission_id — a sequential re-POST or a genuinely
        # concurrent one — can never os.replace over the winner's bytes and leave
        # the committed sha256/size describing a file that is no longer there. A
        # pre-existing row and a lost race BOTH surface here as IntegrityError and
        # route through _replay_run without ever touching dest. (SAVEPOINT so the
        # conflict rolls back only the insert, not the caller's transaction —
        # mirrors _get_or_create_media.)
        try:
            with session.begin_nested():
                media = MediaItem(
                    source_path=rel,
                    size_bytes=size,
                    sha256=sha256,
                    media_folder_id=media_folder_id,
                )
                session.add(media)
                session.flush()
        except IntegrityError:
            winner = session.execute(
                select(MediaItem).where(MediaItem.source_path == rel)
            ).scalar_one()
            return _replay_run(session, winner, size=size, sha256=sha256, domain_pack=domain_pack)
        os.replace(temp_path, dest)  # atomic publish; only the insert winner is here
        published = True
        # Orphan-on-crash (deferred to Slice 5 recovery): if submit() or the
        # caller's commit fails after this replace, the row rolls back but the file
        # stays — a self-healing orphan, since a same-bytes retry re-inserts and
        # re-replaces identically. Durable staging state is Slice 5's job.
        run = submit(session, media.id, domain_pack=domain_pack)
        return SubmissionResult(run_id=run.id)
    finally:
        if not published:
            with contextlib.suppress(FileNotFoundError):
                temp_path.unlink()


def _replay_url_run(
    session: Session, media: MediaItem, *, source_url: str, domain_pack: dict[str, Any]
) -> SubmissionResult:
    """Resolve a same-``submission_id`` URL re-POST to its original run, or 409.

    The uuid-namespaced ``source_path`` (``incoming/{uuid}/source``) already
    exists, so this is a form replay. The first submission's URL wins: a replay
    carrying the SAME url returns the run created the first time (idempotent, no
    duplicate run); a replay carrying a DIFFERENT url is refused, because
    silently acquiring a URL the operator never pasted is the same divergence the
    upload path refuses on mismatched bytes (hence the shared
    :class:`UploadConflictError`, keyed on the stable ``source_path``). A stored
    MediaItem with no run is a partially-completed first attempt — heal it by
    submitting.
    """
    if media.source_url != source_url:
        raise UploadConflictError(media.source_path)
    run = session.execute(
        select(PipelineRun)
        .where(PipelineRun.media_item_id == media.id)
        .order_by(PipelineRun.created_at.desc())
        .limit(1)
    ).scalar_one_or_none()
    if run is None:
        run = submit(session, media.id, domain_pack=domain_pack)
    return SubmissionResult(run_id=run.id)


def submit_url(
    session: Session,
    *,
    url: str,
    submission_id: str,
    settings: Settings | None = None,
    domain_pack_name: str | None = None,
    media_folder_id: uuid.UUID | None = None,
) -> SubmissionResult:
    """Register a URL for acquisition as an immutable MediaItem and queue a run.

    The origin ``url`` is validated (:func:`validate_ingest_url`) and stored as
    ``MediaItem.source_url``; ``source_path`` is PRE-ASSIGNED to the uuid-
    namespaced ``incoming/{submission_id}/source`` — unique by construction, so
    no schema relaxation is needed and the file the worker's ACQUIRE stage
    downloads (slice 6c) lands there. No filesystem write happens here: unlike an
    upload, the bytes do not exist yet, so ``source_path`` is an *intended*
    location until ACQUIRE materializes it.

    ``media_folder_id`` (Console 2.0 P2b, ADR 0002 addendum) is an OPTIONAL
    settings-folder pick, exactly as in :func:`submit_upload`: the acquired bytes
    still land under ``incoming/`` — never inside the folder — but the folder's and
    its project's vocabulary/corrections apply and the run freezes against it.
    ``None`` (the default) keeps the pre-P2b global baseline, byte-identical; the
    first submission's pick wins on an idempotent replay.

    The server-issued ``submission_id`` makes a form re-POST idempotent: the same
    id + same url returns the run created the first time; the same id + a
    DIFFERENT url is a conflict (see :func:`_replay_url_run`). **This module never
    invokes yt-dlp — only the worker's ACQUIRE stage does.**

    Broker-free: the caller commits, then calls :meth:`SubmissionResult.publish`
    (commit-before-publish). Raises :class:`UrlValidationError` (bad url) or
    :class:`UploadValidationError` (bad submission id) — both HTTP 422 — or
    :class:`UploadConflictError` (replayed id, different url) — HTTP 409.
    """
    domain_pack = _run_domain_pack_snapshot(
        session,
        media_folder_id,
        settings=settings,
        domain_pack_name=domain_pack_name,
    )
    validated_url = validate_ingest_url(url)
    sub = _submission_dir(submission_id)
    rel = str(PurePosixPath("incoming") / sub / "source")

    # Claim the uuid-namespaced source_path row; a re-POST of the same
    # submission_id collides on the UNIQUE constraint and routes through
    # _replay_url_run. (SAVEPOINT so the conflict rolls back only the insert, not
    # the caller's transaction — mirrors _get_or_create_media / submit_upload.)
    try:
        with session.begin_nested():
            media = MediaItem(
                source_path=rel,
                source_url=validated_url,
                media_folder_id=media_folder_id,
            )
            session.add(media)
            session.flush()
    except IntegrityError:
        winner = session.execute(select(MediaItem).where(MediaItem.source_path == rel)).scalar_one()
        return _replay_url_run(session, winner, source_url=validated_url, domain_pack=domain_pack)
    run = submit(session, media.id, domain_pack=domain_pack)
    return SubmissionResult(run_id=run.id)


def reconcile_orphaned_incoming(
    session: Session,
    media_root: Path,
) -> list[str]:
    """Remove files under ``incoming/`` that have no committed MediaItem.

    After a crash between ``os.replace`` (which publishes the uploaded file) and
    the caller's ``session.commit()`` (which persists the MediaItem row), the
    file exists on disk but has no DB row. A same-bytes retry re-inserts and
    re-replaces identically, so these orphans are self-healing for retries of
    the SAME file. But if the operator never retries, the orphan stays forever.

    Called once at app startup (before any new submissions) so there are no
    concurrent writers to race with. Returns the list of relative paths removed.
    """
    media_root = media_root.resolve()
    incoming = media_root / "incoming"
    if incoming.is_symlink():
        logger.warning("incoming is a symlink, refusing orphan cleanup")
        return []
    incoming = incoming.resolve()
    if not incoming.is_relative_to(media_root):
        return []
    if not incoming.is_dir():
        return []
    removed: list[str] = []
    for path in sorted(incoming.rglob("*")):
        if not path.resolve().is_relative_to(media_root):
            continue
        if not path.is_file():
            continue
        try:
            rel = str(PurePosixPath(path.relative_to(media_root)))
        except ValueError:
            continue
        exists_in_db = session.execute(
            select(MediaItem.id).where(MediaItem.source_path == rel).limit(1)
        ).scalar_one_or_none()
        if exists_in_db is None:
            path.unlink()
            removed.append(rel)
            logger.info("removed orphaned incoming file: %s", rel)
    for dirpath in sorted(incoming.rglob("*"), reverse=True):
        if not dirpath.resolve().is_relative_to(media_root):
            continue
        if dirpath.is_dir():
            with contextlib.suppress(OSError):
                dirpath.rmdir()
    return removed
