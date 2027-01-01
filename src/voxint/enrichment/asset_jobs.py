"""Run-asset job lifecycle (#41): durable state for one generation attempt.

The ``run_asset_jobs`` row is orchestration state only — queued → running
(guarded claim, so a duplicate Celery delivery no-ops) → succeeded | failed |
cancelled. The asset *result* is an immutable ``run_enrichment_assets`` row
written by ``run_assets.record_asset`` and linked via ``asset_id`` in the
same transaction that stamps the job SUCCEEDED. A failed or cancelled job
records NO asset and consumes NO generation — one kind failing never blocks
or retires the others (the issue's failure-isolation requirement, held
structurally).

There are no automatic execution retries. The recovery sweep only republishes
stale QUEUED jobs; cancel remains deadline-aware (one LLM call is the only
legitimate overrun), so a crashed RUNNING row can be cleared and the
one-active-per-(run, kind) slot recovered by the operator.
"""

import logging
import uuid
from datetime import UTC, datetime
from typing import Any, Protocol, cast

from sqlalchemy import CursorResult, case, func, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from voxint.adjudication.review_scope import JOB_MEDIA_HIDDEN_REASON, any_run_hidden, run_hidden
from voxint.app_settings import (
    byo_llm_configured,
    get_app_settings,
    llm_bundled_active,
    resolve_effective_enrichment_run_assets_enabled,
    resolve_effective_llm_api_key,
    resolve_effective_llm_enabled,
    resolve_effective_llm_endpoint,
)
from voxint.clients.llm import ChatMessage, HttpLLMClient, LLMError, SamplingProfile
from voxint.config import DEFAULT_LLM_TIMEOUT_SECONDS, Settings
from voxint.db.models import (
    POST_SEGMENT,
    AppSettings,
    PipelineRun,
    RunAssetJob,
    RunAssetJobStatus,
    RunAssetKind,
)
from voxint.domain_packs.registry import domain_pack_from_snapshot
from voxint.enrichment.producers.run_assets_llm import (
    CONFIG_SCHEMA_VERSION,
    PAYLOAD_SCHEMA_VERSION,
    PRODUCER_NAME,
    PRODUCER_VERSION,
    RunAssetProducerError,
    config_snapshot,
    generate_payload,
)
from voxint.enrichment.run_assets import (
    RunAssetError,
    latest_assets,
    load_source,
    record_asset,
    source_content_hash,
)
from voxint.gpu_phase.state import admit_lane

logger = logging.getLogger(__name__)

MAX_ERROR_CHARS = 500

# Grace a provably-dead RUNNING job gets past its one LLM call before the
# operator may force-cancel it.
STALE_RUNNING_GRACE_SECONDS = 60.0


class ChatJsonLLM(Protocol):
    """The only capability the executor needs from a client (injection seam)."""

    def chat_json(self, messages: "list[ChatMessage] | Any") -> dict[str, object]: ...


class RunAssetJobError(Exception):
    """A job cannot be created or started — gates off, bad target, unknown id."""


def run_asset_gates_open(settings: Settings, row: AppSettings | None) -> bool:
    """Checked at job creation AND again in the worker, so queued work cannot
    outlive a capability shutdown.

    Both the run-assets flag and LLM enablement are the effective (row-over-env)
    values — a UI toggle applies with no restart, matching transcript enhancement
    and ``voxint doctor`` (issues #10/#74). Callers pass the ``app_settings`` row
    they already hold via :func:`~voxint.app_settings.get_app_settings`.
    """
    return resolve_effective_enrichment_run_assets_enabled(
        row, settings
    ) and resolve_effective_llm_enabled(row, settings)


# snapshot key → the Settings field the executor actually reads. The worker
# reconstructs its execution settings from the job's snapshot through this
# map, so a settings change between enqueue and execution never silently
# applies (the #40 snapshot-executes doctrine).
_CONFIG_FIELDS: dict[str, str] = {
    "model": "llm_model",
    "base_url": "llm_base_url",
    "max_input_chars": "run_assets_max_input_chars",
    "llm_timeout_seconds": "llm_timeout_seconds",
}


def job_config_snapshot(settings: Settings) -> dict[str, object]:
    return {key: getattr(settings, field) for key, field in _CONFIG_FIELDS.items()}


def _settings_from_snapshot(settings: Settings, config: dict[str, object]) -> Settings:
    update_fields = {
        field: config[key]
        for key, field in _CONFIG_FIELDS.items()
        # bool is an int subclass — a corrupted snapshot must not smuggle
        # True into a numeric budget field.
        if isinstance(config.get(key), (int, float, str)) and not isinstance(config.get(key), bool)
    }
    return settings.model_copy(update=update_fields) if update_fields else settings


def create_jobs(
    session: Session,
    *,
    pipeline_run_id: uuid.UUID,
    kinds: tuple[RunAssetKind, ...],
    settings: Settings,
) -> tuple[list[RunAssetJob], list[RunAssetKind]]:
    """Validate and insert QUEUED jobs (the caller commits, then publishes).

    Returns ``(created, already_active)`` — a kind with an active job is
    skipped, not an error, so a "generate all" action degrades per kind
    instead of failing whole. The friendly pre-check is the partial unique
    index itself: each insert runs in a savepoint and an IntegrityError maps
    to the skip (check-then-insert would race).
    """
    row = get_app_settings(session)
    if not run_asset_gates_open(settings, row):
        raise RunAssetJobError(
            "run assets are disabled — they need ENRICHMENT_RUN_ASSETS_ENABLED"
            " and LLM enablement (env LLM_ENABLED or the in-UI toggle)"
        )
    if not kinds:
        raise RunAssetJobError("no asset kinds requested")
    if len(set(kinds)) != len(kinds):
        raise RunAssetJobError(f"duplicate asset kinds: {[k.value for k in kinds]}")
    # Scoped bundle (issue #67): the bundled local model powers summary +
    # entity_mentions only, never topics (#66 measured: it fails topic
    # extraction). This is the SINGLE chokepoint every request funnels through —
    # autogenerate, the API's "generate all", the CLI, and an explicit topics
    # request all reach create_jobs — so dropping TOPICS here, and only here, is
    # what guarantees the bundle never enqueues a kind it can't do. Topics stays
    # available on a BYO endpoint. Silent skip (not an error): "generate all"
    # degrades to summary+entities, exactly as an already-active kind is skipped.
    #
    # Drop topics ONLY when the bundle is active AND no distinct BYO endpoint is
    # configured to run them on. A scoped bundle serving enhancement does not
    # preclude a separate, capable BYO endpoint (e.g. a LAN model) that CAN do
    # topics — ``byo_llm_configured`` is true in that case and topics flow through
    # to their BYO endpoint (the execution gate already routes topics there).
    if llm_bundled_active(row, settings) and not byo_llm_configured(row, settings):
        kinds = tuple(k for k in kinds if k is not RunAssetKind.TOPICS)
        if not kinds:
            # The request was non-empty (validated just above) but was ALL topics:
            # an explicit "generate topics" while the bundle is the active endpoint.
            # "Generate all" never lands here — it keeps summary+entities and only
            # drops topics silently, the intended per-kind degrade. A topics-only
            # request has nothing left to do, so say why instead of a silent no-op.
            raise RunAssetJobError(
                "Topics need your own AI endpoint: the bundled local model can't"
                " make them. Turn off Use the bundled local model (Settings → General,"
                " under Advanced), or set up your own endpoint in Settings → AI."
            )
    try:
        load_source(session, pipeline_run_id)  # validates run + transcript exist
    except RunAssetError as exc:
        raise RunAssetJobError(str(exc)) from exc
    # Snapshot the ROW-resolved endpoint (issue #10): the operator's UI base_url /
    # model are the enqueue contract, so an env change between enqueue and execution
    # can't silently redirect the call (the #40 snapshot-executes doctrine). The API
    # KEY is never snapshotted — it is resolved live at execution from the row.
    base_url, model = resolve_effective_llm_endpoint(row, settings)
    snapshot = job_config_snapshot(
        settings.model_copy(update={"llm_base_url": base_url, "llm_model": model})
    )
    created: list[RunAssetJob] = []
    already_active: list[RunAssetKind] = []
    for kind in kinds:
        job = RunAssetJob(
            pipeline_run_id=pipeline_run_id,
            asset_kind=kind.value,
            status=RunAssetJobStatus.QUEUED.value,
            config=dict(snapshot),
        )
        try:
            with session.begin_nested():
                session.add(job)
                session.flush()
        except IntegrityError as exc:
            # Only the one-active partial unique index means "skip this kind";
            # any other integrity failure is a real bug and must surface.
            constraint = getattr(getattr(exc.orig, "diag", None), "constraint_name", None)
            if constraint != "run_asset_jobs_one_active_per_run_kind":
                raise
            already_active.append(kind)
            continue
        created.append(job)
    return created, already_active


def claim_job(session: Session, job_id: uuid.UUID) -> RunAssetJob | None:
    """queued → running, exactly once (duplicate delivery no-ops). A job whose
    cancel flag is already set is refused: a cancel that lands between enqueue
    and delivery must win even if the status write raced."""
    hidden = run_hidden(RunAssetJob.pipeline_run_id)
    status = session.execute(
        update(RunAssetJob)
        .where(
            RunAssetJob.id == job_id,
            RunAssetJob.status == RunAssetJobStatus.QUEUED.value,
            RunAssetJob.cancel_requested.is_(False),
        )
        .values(
            # A recording trashed after enqueue is cancelled in the claim
            # itself, with the stored reason (#903). DB clock for started_at,
            # like created_at: an app-clock value could trip the
            # started_at >= created_at CHECK under clock skew.
            status=case(
                (hidden, RunAssetJobStatus.CANCELLED.value),
                else_=RunAssetJobStatus.RUNNING.value,
            ),
            error=case((hidden, JOB_MEDIA_HIDDEN_REASON), else_=None),
            started_at=func.now(),
            finished_at=case((hidden, func.now()), else_=None),
        )
        .returning(RunAssetJob.status)
    ).scalar_one_or_none()
    session.commit()
    if status != RunAssetJobStatus.RUNNING.value:
        return None
    return session.get(RunAssetJob, job_id)


def request_cancel(session: Session, job_id: uuid.UUID) -> bool:
    """Cancel cooperatively — atomically, never clobbering a terminal state.

    One guarded UPDATE sets the flag and resolves QUEUED outright (its
    delivery will fail the claim and no-op); a RUNNING executor re-checks the
    flag after its LLM call returns. A RUNNING job that provably outlived its
    one LLM call (timeout + grace) has no live executor left — cancel it
    outright so a worker crash cannot hold the (run, kind) slot forever. The
    caller commits."""
    flagged = cast(
        CursorResult[Any],
        session.execute(
            update(RunAssetJob)
            .where(
                RunAssetJob.id == job_id,
                RunAssetJob.status.in_(
                    (RunAssetJobStatus.QUEUED.value, RunAssetJobStatus.RUNNING.value)
                ),
            )
            .values(
                cancel_requested=True,
                status=case(
                    (
                        RunAssetJob.status == RunAssetJobStatus.QUEUED.value,
                        RunAssetJobStatus.CANCELLED.value,
                    ),
                    else_=RunAssetJob.status,
                ),
            )
        ),
    )
    if flagged.rowcount != 1:
        return False
    # Column select (not session.get) so the identity map cannot serve a
    # pre-UPDATE snapshot of the row just mutated through Core.
    status, started_at, config = session.execute(
        select(RunAssetJob.status, RunAssetJob.started_at, RunAssetJob.config).where(
            RunAssetJob.id == job_id
        )
    ).one()
    if status == RunAssetJobStatus.RUNNING.value and started_at is not None:
        timeout = config.get("llm_timeout_seconds")
        bound = (
            float(timeout if isinstance(timeout, (int, float)) else DEFAULT_LLM_TIMEOUT_SECONDS)
            + STALE_RUNNING_GRACE_SECONDS
        )
        # DB clock on BOTH sides: started_at was stamped with now() at claim,
        # so an app-clock cutoff would reintroduce exactly the skew the claim
        # path avoided (make_interval's 7th positional argument is seconds).
        session.execute(
            update(RunAssetJob)
            .where(
                RunAssetJob.id == job_id,
                RunAssetJob.status == RunAssetJobStatus.RUNNING.value,
                RunAssetJob.started_at < func.now() - func.make_interval(0, 0, 0, 0, 0, 0, bound),
            )
            .values(
                status=RunAssetJobStatus.CANCELLED.value,
                finished_at=func.now(),
            )
        )
    return True


def _finish(
    session: Session,
    job_id: uuid.UUID,
    *,
    status: RunAssetJobStatus,
    error: str | None = None,
) -> None:
    """Guarded active→terminal CAS — a terminal row is never mutated again
    (a force-cancel that already resolved the job must not be overwritten by
    a late worker failure), and a FAILED verdict racing an operator cancel
    resolves to CANCELLED: the operator asked for exactly that outcome."""
    resolved: Any = status.value
    if status is RunAssetJobStatus.FAILED:
        resolved = case(
            (RunAssetJob.cancel_requested.is_(True), RunAssetJobStatus.CANCELLED.value),
            else_=status.value,
        )
    # A job whose recording is hidden by now resolves CANCELLED with the
    # stored reason, whatever stopped it (#903).
    hidden = run_hidden(RunAssetJob.pipeline_run_id)
    resolved = case((hidden, RunAssetJobStatus.CANCELLED.value), else_=resolved)
    message: Any = error[:MAX_ERROR_CHARS] if error else None
    message = case((hidden, JOB_MEDIA_HIDDEN_REASON), else_=message)
    session.execute(
        update(RunAssetJob)
        .where(
            RunAssetJob.id == job_id,
            RunAssetJob.status.in_(
                (RunAssetJobStatus.QUEUED.value, RunAssetJobStatus.RUNNING.value)
            ),
        )
        .values(
            status=resolved,
            error=message,
            finished_at=func.now(),
        )
    )
    session.commit()


def _stop_requested(session: Session, job_id: uuid.UUID, run_id: uuid.UUID) -> bool:
    """The operator cancelled, or the recording was trashed after the job
    was queued (#903); ``_finish`` names the reason. A column select, never the identity-mapped job,
    so a flag committed by another session is seen."""
    cancelled = bool(
        session.execute(
            select(RunAssetJob.cancel_requested).where(RunAssetJob.id == job_id)
        ).scalar_one()
    )
    return cancelled or any_run_hidden(session, [run_id])


def execute_job(
    session_factory: sessionmaker[Session],
    job_id: uuid.UUID,
    *,
    settings: Settings,
    llm: ChatJsonLLM | None = None,
) -> None:
    """The worker body: claim, generate, finalize. Never raises for job
    outcomes — failures land on the row as bounded, honest ``error`` text.
    ``llm`` is an injection seam (tests; the CLI's inline mode)."""
    with session_factory() as session:
        # GPU sharing (#748): the phase check shares the claim's transaction.
        if not admit_lane(session, settings, POST_SEGMENT):
            logger.info("GPU phase closed; job %s deferred (stays QUEUED)", job_id)
            return
        job = claim_job(session, job_id)
        if job is None:
            return
        run_id = job.pipeline_run_id
        app_row = get_app_settings(session)
        if not run_asset_gates_open(settings, app_row):
            _finish(
                session,
                job_id,
                status=RunAssetJobStatus.FAILED,
                error="run assets were disabled after this job was queued",
            )
            return
        kind = RunAssetKind(job.asset_kind)
        # The snapshot the operator saw at enqueue is the contract — never
        # settings changed since.
        exec_settings = _settings_from_snapshot(settings, job.config)
        # Scoped bundled local model (issue #67): when active, run-asset
        # summary/entities route to the keyless bundled endpoint instead of the
        # snapshotted BYO one. Resolved LIVE from the row (like the effective key)
        # — the bundled URL/model are compose-injected env constants, never
        # snapshotted. Overriding exec_settings here means both the built client
        # AND the provenance (model=/config_snapshot below, which read
        # exec_settings) reflect the bundled endpoint with no extra plumbing. The
        # dense bundled model is slow on CPU, so clamp the input-char cap down to
        # the bundled backstop to keep a large transcript's job under the stage
        # deadline.
        #
        # TOPICS is excluded HERE as well as in create_jobs, not only there: the
        # #66 measurement disqualifies the bundle for topics, and create_jobs'
        # suppression is evaluated at ENQUEUE — it cannot cover a job queued before
        # the bundle was activated (or, historically, one enqueued by a process
        # that did not see the bundle env). A topics job that reaches execution
        # therefore runs on its snapshotted BYO endpoint (with the live BYO key),
        # failing honestly if no key is configured, rather than being silently sent
        # to a model that cannot do the job.
        bundled = llm_bundled_active(app_row, settings) and kind is not RunAssetKind.TOPICS
        if bundled:
            exec_settings = exec_settings.model_copy(
                update={
                    "llm_base_url": settings.llm_bundled_base_url,
                    "llm_model": settings.llm_bundled_model,
                    "run_assets_max_input_chars": min(
                        exec_settings.run_assets_max_input_chars,
                        settings.llm_bundled_run_assets_max_input_chars,
                    ),
                }
            )
        try:
            source = load_source(session, job.pipeline_run_id)
        except RunAssetError as exc:
            _finish(session, job_id, status=RunAssetJobStatus.FAILED, error=str(exc))
            return
        # The run's frozen #11 pack snapshot (default for a legacy NULL run) may
        # append a ``summary_context`` fragment to the prompt. load_source has
        # already proven the run exists; session.get is identity-mapped so this
        # is not a second query.
        run = session.get(PipelineRun, job.pipeline_run_id)
        domain_context = (
            domain_pack_from_snapshot(run.domain_pack, settings).prompt_fragments.get(
                "summary_context", ""
            )
            if run is not None
            else ""
        )
        started_at = job.started_at or datetime.now(tz=UTC)
        owned_client: HttpLLMClient | None = None
        client: ChatJsonLLM
        if llm is None:
            # Resolve the effective key LIVE from the row (issue #10): a UI-stored
            # key wins over env and is never snapshotted into job.config, so a key
            # rotated after enqueue takes effect on execution with no restart. The
            # bundled endpoint (issue #67) is keyless and sends the pinned greedy
            # SamplingProfile; the BYO endpoint keeps today's default (None ⇒
            # byte-identical to before).
            effective_key = "" if bundled else resolve_effective_llm_api_key(app_row, settings)
            try:
                owned_client = HttpLLMClient(
                    exec_settings.llm_base_url,
                    exec_settings.llm_model,
                    effective_key,
                    exec_settings.llm_timeout_seconds,
                    sampling=SamplingProfile() if bundled else None,
                    disable_thinking=exec_settings.llm_disable_thinking,
                )
            except Exception:
                # Building the client can fail before any request: a malformed
                # base_url raises httpx.InvalidURL, and httpx.Client(trust_env=True)
                # also builds the SSL context eagerly, so a broken environment
                # (e.g. SSL_CERT_FILE pointing nowhere) raises a non-httpx error
                # here too. Construction sits OUTSIDE the generation try below, so
                # any escape strands the job RUNNING forever (there is no recovery
                # sweep). The try wraps construction ONLY, so this broad catch
                # cannot mislabel a generation error — it maps every init failure
                # to an honest terminal row. Closed-vocabulary message; the key
                # never appears in it, and the detail goes to the log.
                logger.exception("run-asset job %s LLM client init failed", job_id)
                _finish(
                    session,
                    job_id,
                    status=RunAssetJobStatus.FAILED,
                    error="LLM endpoint could not be initialized"
                    " (check the LLM endpoint setting or LLM_BASE_URL)",
                )
                return
            client = owned_client
        else:
            client = llm
        try:
            # Re-checked right before the one LLM call: a trash or cancel that
            # landed while the source loaded still sends nothing (#903).
            if _stop_requested(session, job_id, run_id):
                _finish(session, job_id, status=RunAssetJobStatus.CANCELLED)
                return
            payload, truncated = generate_payload(
                client, kind, source, settings=exec_settings, domain_context=domain_context
            )
        except LLMError as exc:
            # LLMError text can embed endpoint response bodies — persist only
            # the classification; the rest goes to the log (#40 doctrine).
            logger.warning("run-asset job %s LLM failure: %s", job_id, exc)
            _finish(
                session,
                job_id,
                status=RunAssetJobStatus.FAILED,
                error=str(exc).split(":", 1)[0],
            )
            return
        except (RunAssetProducerError, RunAssetError) as exc:
            _finish(session, job_id, status=RunAssetJobStatus.FAILED, error=str(exc))
            return
        except Exception as exc:
            # Last-resort honesty: an unexpected failure must never leave the
            # job RUNNING forever. Closed-vocabulary error only.
            logger.exception("run-asset job %s failed unexpectedly", job_id)
            session.rollback()
            _finish(
                session,
                job_id,
                status=RunAssetJobStatus.FAILED,
                error=f"unexpected error ({type(exc).__name__}) — see worker logs",
            )
            return
        finally:
            if owned_client is not None:
                owned_client.close()

        # Atomic finalization: the asset row and the job stamp commit
        # together, and only while the row is still RUNNING with no cancel
        # pending — a cancel that lands between the check below and this stamp
        # must win (the asset rolls back with the missed stamp), and so must a
        # force-cancel. The whole block — the final cancel read included —
        # sits under the same failure umbrella as generation: a DB error here
        # must land as an honest FAILED row, never a forever-RUNNING job
        # (there is no recovery sweep to save it).
        try:
            # A cancel that raced the LLM call wins: check the flag before
            # persisting anything (the single-call analogue of #40's
            # between-round checks).
            if _stop_requested(session, job_id, run_id):
                _finish(session, job_id, status=RunAssetJobStatus.CANCELLED)
                return
            asset = record_asset(
                session,
                source=source,
                kind=kind,
                payload=payload,
                payload_schema_version=PAYLOAD_SCHEMA_VERSION,
                producer=PRODUCER_NAME,
                producer_version=PRODUCER_VERSION,
                model=exec_settings.llm_model,
                idempotency_key=(
                    f"{PRODUCER_NAME}:{kind.value}:run:{job.pipeline_run_id}:{job_id}"
                ),
                started_at=started_at,
                completed_at=datetime.now(tz=UTC),
                config=config_snapshot(exec_settings, truncated=truncated),
                config_schema_version=CONFIG_SCHEMA_VERSION,
            )
            session.flush()
            stamped = cast(
                CursorResult[Any],
                session.execute(
                    update(RunAssetJob)
                    .where(
                        RunAssetJob.id == job_id,
                        RunAssetJob.status == RunAssetJobStatus.RUNNING.value,
                        RunAssetJob.cancel_requested.is_(False),
                        # A trash after the last check still drops the result.
                        ~run_hidden(RunAssetJob.pipeline_run_id),
                    )
                    .values(
                        status=RunAssetJobStatus.SUCCEEDED.value,
                        asset_id=asset.id,
                        finished_at=func.now(),
                    )
                ),
            )
            if stamped.rowcount != 1:
                # Cancel won the race; the asset insert rolls back with us and
                # the cooperative flag (if the row is still RUNNING) resolves.
                session.rollback()
                _finish(session, job_id, status=RunAssetJobStatus.CANCELLED)
                return
            session.commit()
        except RunAssetError as exc:
            session.rollback()
            _finish(session, job_id, status=RunAssetJobStatus.FAILED, error=str(exc))
        except Exception as exc:
            logger.exception("run-asset job %s failed during finalization", job_id)
            session.rollback()
            _finish(
                session,
                job_id,
                status=RunAssetJobStatus.FAILED,
                error=f"unexpected error ({type(exc).__name__}) — see worker logs",
            )


def active_or_last_jobs(session: Session, pipeline_run_id: uuid.UUID) -> dict[str, RunAssetJob]:
    """Per kind: the active job if one exists, else the most recent one."""
    rows = (
        session.execute(
            select(RunAssetJob)
            .where(RunAssetJob.pipeline_run_id == pipeline_run_id)
            .order_by(RunAssetJob.created_at.desc(), RunAssetJob.id.desc())
        )
        .scalars()
        .all()
    )
    picked: dict[str, RunAssetJob] = {}
    for row in rows:
        current = picked.get(row.asset_kind)
        if current is None or (
            current.status
            not in (
                RunAssetJobStatus.QUEUED.value,
                RunAssetJobStatus.RUNNING.value,
            )
            and row.status
            in (
                RunAssetJobStatus.QUEUED.value,
                RunAssetJobStatus.RUNNING.value,
            )
        ):
            picked[row.asset_kind] = row
    return picked


def kinds_needing_generation(
    session: Session, pipeline_run_id: uuid.UUID
) -> tuple[RunAssetKind, ...]:
    """Kinds with no current asset, or whose asset no longer matches the
    source (the post-finalize hash-skip: an idempotent re-finalize regenerates
    nothing that is already fresh)."""
    source = load_source(session, pipeline_run_id)
    current_hash = source_content_hash(source)
    current = latest_assets(session, pipeline_run_id)
    return tuple(
        kind
        for kind in RunAssetKind
        if kind.value not in current or current[kind.value].source_content_hash != current_hash
    )


def stale_queued_job_ids(
    session: Session, *, cutoff: datetime, limit: int | None = None
) -> list[uuid.UUID]:
    """Return oldest QUEUED job ids created before ``cutoff``."""
    query = (
        select(RunAssetJob.id)
        .where(
            RunAssetJob.status == RunAssetJobStatus.QUEUED.value,
            RunAssetJob.created_at < cutoff,
        )
        .order_by(RunAssetJob.created_at)
    )
    if limit is not None:
        query = query.limit(limit)
    return list(session.execute(query).scalars())


__all__ = [
    "RunAssetJobError",
    "active_or_last_jobs",
    "claim_job",
    "create_jobs",
    "execute_job",
    "job_config_snapshot",
    "kinds_needing_generation",
    "request_cancel",
    "run_asset_gates_open",
    "source_content_hash",
    "stale_queued_job_ids",
]
