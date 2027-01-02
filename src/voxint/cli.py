"""Voxint CLI: submit media, inspect runs, requeue failures.

Commands talk to the database directly and hand execution to the Celery
worker by enqueueing ``voxint.run_pipeline`` — the CLI never runs a stage
itself. The ``score`` group (:mod:`voxint.harness.score_cli`) is the
exception: file-based offline scoring that never touches settings or the DB.
"""

import argparse
import math
import sys
import time
import uuid
from pathlib import Path
from typing import TYPE_CHECKING

from voxint import __version__

if TYPE_CHECKING:
    from collections.abc import Callable

    from sqlalchemy import Engine
    from sqlalchemy.orm import Session, sessionmaker

    from voxint.app_settings import EffectiveWebResearch
    from voxint.config import Settings
    from voxint.db.models import MediaItem, Stage
    from voxint.speakers.dedup import SkippedPair

# Operational imports (settings, SQLAlchemy, DB models) live inside the
# handlers: `voxint score …` is file-only and must not pay for — or be able to
# touch — any of them.


def _engine_or_report(
    *, connect_timeout: int | None = None, as_json: bool = False
) -> "tuple[Engine | None, int]":
    """Build the DB engine, turning a config/URL failure into a sanitized exit 2.

    A malformed ``DATABASE_URL`` (bad driver, unparseable DSN) or an invalid
    ``Settings`` is a CLI/configuration error, not a down dependency — so it maps
    to exit 2, and the message never echoes the connection string (a SQLAlchemy
    URL error can embed the password). ``connect_timeout`` bounds the TCP connect
    (``voxint doctor`` uses it so a firewalled DB fails fast instead of hanging on
    the multi-minute OS default). Returns ``(engine, 0)`` or ``(None, 2)``.
    """
    from voxint.config import SettingsError, get_settings
    from voxint.db.session import APPLICATION_NAME, build_engine

    try:
        if connect_timeout is None:
            return build_engine(), 0
        from sqlalchemy import create_engine

        return (
            create_engine(
                get_settings().database_url,
                pool_pre_ping=True,
                connect_args={
                    "connect_timeout": connect_timeout,
                    "application_name": APPLICATION_NAME,
                },
            ),
            0,
        )
    except SettingsError as exc:
        _report_error(exc, as_json=as_json)  # already credential-sanitized by get_settings
        return None, 2
    except Exception:
        # Never interpolate the exception — a SQLAlchemy URL error can carry the DSN.
        _report_error(
            RuntimeError("could not set up the database connection (check DATABASE_URL)"),
            as_json=as_json,
        )
        return None, 2


def _effective_web_or_report(
    settings: "Settings",
) -> "tuple[EffectiveWebResearch | None, int]":
    """Resolve the effective (row-over-env) web-research config from the DB (#74).

    Returns ``(effective_web, 0)`` or ``(None, 2)`` on any DB failure — decision 6:
    the CLI participates in effective settings and FAILS HONESTLY on an unavailable
    DB rather than silently falling back to env (which could bypass a UI disable).
    ``_engine_or_report`` covers engine *construction*; the lazy connect first fails
    inside ``session_scope``, so a well-formed-but-unreachable DB is caught here.
    The message is DSN-free (a SQLAlchemy error can embed the connection string).
    """
    from sqlalchemy.exc import SQLAlchemyError

    from voxint.app_settings import get_app_settings, resolve_effective_web_research
    from voxint.db.session import build_session_factory, session_scope

    engine, code = _engine_or_report()
    if engine is None:
        return None, code
    try:
        with session_scope(build_session_factory(engine)) as session:
            return resolve_effective_web_research(get_app_settings(session), settings), 0
    except SQLAlchemyError:
        print("error: database unavailable, cannot read the current settings")
        return None, 2
    finally:
        engine.dispose()


def _publish_or_defer(run_id: uuid.UUID, *, stage: "Stage | None" = None) -> bool:
    """Enqueue the run's pipeline task, degrading cleanly on a broker outage.

    Mirrors the HTTP API's contract (``voxint.api.app._publish_or_defer``):
    commit-before-publish means the durable QUEUED run already exists, so a
    broker (Redis) outage is non-fatal — the run stays QUEUED for the beat
    recovery sweep to re-enqueue once the broker returns. Only kombu's
    ``OperationalError`` (its wrapper for every transport/connection failure)
    is swallowed, with a warning to stderr; a genuine bug in the publish path
    still raises. Returns ``True`` if published, ``False`` if deferred.
    """
    # apply_async(ignore_result=True), not .delay(): with a Redis result
    # backend a dead broker makes .delay() raise a vague RuntimeError from the
    # result consumer's reconnect loop, whereas ignoring the (unused) result
    # surfaces the broker connect failure itself as OperationalError — the exact
    # exception this guard catches. See voxint.api.app._publish_run.
    from celery.exceptions import OperationalError

    from voxint.worker.tasks import pipeline_task_for_stage

    try:
        pipeline_task_for_stage(stage).apply_async((str(run_id),), ignore_result=True)
    except OperationalError:
        print(
            f"warning: the job queue (Redis) is unavailable; run {run_id} stays queued"
            " and starts on its own once the job queue is back, within about an hour",
            file=sys.stderr,
        )
        return False
    return True


def _speaker_count(value: str) -> int:
    """argparse type for --max-speakers / --num-speakers: an int in 1..20,
    matching the pyannote service bounds and the DIARIZATION_MAX_SPEAKERS config."""
    try:
        count = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{value!r} is not a whole number") from None
    if count < 1 or count > 20:
        raise argparse.ArgumentTypeError(f"{count} is not between 1 and 20")
    return count


def _submit(args: argparse.Namespace) -> int:
    from voxint.config import get_settings
    from voxint.db.session import build_engine, build_session_factory, session_scope
    from voxint.domain_packs.base import DomainPackError
    from voxint.domain_packs.corrections import operator_correction_message
    from voxint.ingest import submit_media_item

    settings = get_settings()
    media_root = settings.media_root.resolve()
    source = Path(args.path)
    resolved = (media_root / source).resolve()
    try:
        relative = resolved.relative_to(media_root)
    except ValueError:
        print(f"error: {source} is outside media root {media_root}")
        return 2
    if not resolved.is_file():
        print(f"error: {resolved} is not a regular file")
        return 2

    if args.wait:
        code = _validate_poll_args(args)
        if code is not None:
            return code

    engine = build_engine()
    try:
        factory = build_session_factory(engine)
        try:
            with session_scope(factory) as session:
                result = submit_media_item(
                    session,
                    str(relative),
                    diarization_max_speakers=args.max_speakers,
                    diarization_num_speakers=args.num_speakers,
                )
                run_id = result.run_id
        except DomainPackError as exc:
            # Freeze-time domain-pack collision (issue #84) / unresolvable pack
            # (issue #11): fail honestly (exit 2) with a plain-language message
            # rather than a raw traceback (matches the URL-submit posture).
            print(
                "error: the domain pack for this media couldn't be applied: "
                f"{operator_correction_message(str(exc))}"
            )
            return 2
        # Print the id BEFORE publishing: the durable QUEUED run already exists,
        # so a broker outage must never cost the operator the run id. The id
        # stays alone on stdout; --wait progress and warnings go to stderr.
        print(run_id)
        # Publish AFTER the durable commit and OUTSIDE its transaction; a broker
        # outage degrades cleanly (run stays QUEUED for the recovery sweep).
        published = result.publish()
        if not published:
            print(
                f"warning: the job queue (Redis) is unavailable; run {run_id} stays"
                " queued and starts on its own once the job queue is back, within about"
                " an hour",
                file=sys.stderr,
            )
        if args.wait:
            if not published:
                print(
                    "note: still waiting; the run stays queued and starts on its own once"
                    " the job queue is back, within about an hour",
                    file=sys.stderr,
                )
            try:
                return _poll_until_stop(
                    factory, run_id, interval=args.interval, timeout=args.timeout
                )
            except KeyboardInterrupt:
                print("interrupted", file=sys.stderr)
                return 130
        return 0
    finally:
        engine.dispose()


def _status(args: argparse.Namespace) -> int:
    from sqlalchemy import select

    from voxint.db.models import PipelineRun, StageRun
    from voxint.db.session import build_engine, build_session_factory

    factory = build_session_factory(build_engine())
    run_id = uuid.UUID(args.run_id)
    with factory() as session:
        run = session.get(PipelineRun, run_id)
        if run is None:
            print(f"error: no run {run_id}")
            return 2
        print(f"status: {run.status}")
        print(f"stage: {run.current_stage or '-'}")
        if run.error:
            print(f"error: {run.error}")
        attempts = (
            session.execute(
                select(StageRun)
                .where(StageRun.pipeline_run_id == run_id)
                .order_by(StageRun.started_at)
            )
            .scalars()
            .all()
        )
        for attempt in attempts:
            line = f"  {attempt.stage} #{attempt.attempt}: {attempt.status}"
            if attempt.error:
                line += f": {attempt.error}"
            print(line)
    return 0


def _validate_poll_args(args: argparse.Namespace) -> int | None:
    """Range-check ``--interval``/``--timeout`` before any DB work. None = ok.

    ``argparse(type=float)`` accepts ``nan``/``inf``; both would corrupt the loop
    (``--timeout nan`` makes ``remaining <= 0`` always False so the 124 deadline
    never fires; ``--interval nan`` reaches ``time.sleep(nan)`` and raises), reject
    non-finite values here rather than mid-poll.
    """
    if not math.isfinite(args.interval) or args.interval <= 0:
        print("error: --interval must be a finite number greater than 0")
        return 2
    if not math.isfinite(args.timeout) or args.timeout < 0:
        print("error: --timeout must be a finite number 0 or greater")
        return 2
    return None


def _poll_until_stop(
    factory: "sessionmaker[Session]",
    run_id: uuid.UUID,
    *,
    interval: float,
    timeout: float,
    monotonic: "Callable[[], float]" = time.monotonic,
    sleep: "Callable[[float], None]" = time.sleep,
    write: "Callable[[str], object] | None" = None,
    isatty: bool | None = None,
) -> int:
    """Poll a run until it reaches a non-advancing state, or time out.

    Exit contract: 0 completed · 1 failed/cancelled · 2 missing run · 3
    awaiting_adjudication (paused, needs a human ruling — the state machine can
    still resume it, so it is NOT reported as success) · 124 timeout. Progress is
    written to ``write`` (stderr by default) so ``submit --wait`` keeps the run id
    alone on stdout; on a TTY the line is redrawn with ``\\r``, otherwise only
    transitions are printed. Each poll opens a fresh short session: the shared
    factory sets ``expire_on_commit=False``, so a reused session's identity map
    could hand back a stale run without re-querying.
    """
    from voxint.db.models import PipelineRun, RunStatus

    # Resolve stderr at call time, not import time: capsys (and any stderr
    # redirect) swaps sys.stderr per-call, and a default-bound method would keep
    # writing to the original stream.
    if write is None:
        write = sys.stderr.write

    stop_exit = {
        RunStatus.COMPLETED: 0,
        RunStatus.FAILED: 1,
        RunStatus.CANCELLED: 1,
        RunStatus.AWAITING_ADJUDICATION: 3,
    }
    if isatty is None:
        isatty = sys.stderr.isatty()

    deadline = monotonic() + timeout
    last_line: str | None = None
    warned_unknown: set[str] = set()

    def render(text: str, *, final: bool) -> None:
        nonlocal last_line
        if isatty:
            write("\r\033[K" + text)
            if final:
                write("\n")
        elif text != last_line:
            write(text + "\n")
        last_line = text

    while True:
        with factory() as session:
            run = session.get(PipelineRun, run_id)
        if run is None:
            if isatty and last_line is not None:
                write("\n")
            write(f"error: no run {run_id}\n")
            return 2

        status = run.status
        stage = run.current_stage or "-"
        line = f"{status}, stage {stage}"

        try:
            resolved = RunStatus(status)
        except ValueError:
            resolved = None
        if resolved in stop_exit:
            render(line, final=True)
            return stop_exit[resolved]

        # An unknown status is treated as still-advancing (forward-compatible with
        # a newer worker writing a status this CLI predates) rather than a stop —
        # but say so once, so a genuinely corrupt row isn't a silent wait to 124.
        if resolved is None and status not in warned_unknown:
            warned_unknown.add(status)
            if isatty and last_line is not None:
                write("\n")
                last_line = None
            write(f"note: unrecognized run status {status!r}; polling until timeout\n")

        render(line, final=False)
        remaining = deadline - monotonic()
        if remaining <= 0:
            if isatty and last_line is not None:
                write("\n")
            write(f"timeout after {timeout:g}s (last status: {status})\n")
            return 124
        sleep(min(interval, remaining))


def _watch(args: argparse.Namespace) -> int:
    """Follow a run until it stops advancing (see ``_poll_until_stop``)."""
    from voxint.db.session import build_session_factory

    code = _validate_poll_args(args)
    if code is not None:
        return code

    engine, code = _engine_or_report()
    if engine is None:
        return code
    try:
        factory = build_session_factory(engine)
        return _poll_until_stop(factory, args.run_id, interval=args.interval, timeout=args.timeout)
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130
    finally:
        engine.dispose()


def _requeue(args: argparse.Namespace) -> int:
    from voxint.db.models import PipelineRun, Stage
    from voxint.db.session import build_engine, build_session_factory, session_scope
    from voxint.ingest import IngestError, requeue_failed_run
    from voxint.pipeline.transitions import InvalidTransitionError, StaleRevisionError

    factory = build_session_factory(build_engine())
    run_id = uuid.UUID(args.run_id)
    try:
        with session_scope(factory) as session:
            run = session.get(PipelineRun, run_id)
            # Stable across this operation: FAILED -> QUEUED keeps the stage, and
            # QUEUED can leave only for RUNNING at that same stage or CANCELLED.
            failed_stage = Stage(run.current_stage) if run and run.current_stage else None
            requeue_failed_run(session, run_id)
    # InvalidTransitionError can't arise on this FAILED->QUEUED-same-stage path,
    # but cas_update_run's contract permits it — caught as defense-in-depth so a
    # future transition-map change surfaces as exit 2, never an uncaught traceback.
    except (IngestError, StaleRevisionError, InvalidTransitionError) as exc:
        print(f"error: {exc}")
        return 2
    # Confirm the durable requeue BEFORE publishing so a broker outage never
    # hides the fact that the run was re-queued; publish degrades cleanly.
    print(f"requeued {run_id}")
    _publish_or_defer(run_id, stage=failed_stage)
    return 0


def _restart(args: argparse.Namespace) -> int:
    if args.run_id is not None and (args.all_restartable or args.statuses or args.since):
        print("error: run_id cannot be combined with bulk selectors (--all, --status, --since)")
        return 2
    if args.run_id is None and not (args.all_restartable or args.statuses or args.since):
        print("error: provide a run_id or a bulk selector (--all, --status, --since)")
        return 2
    if args.all_restartable and args.statuses:
        print("error: --all cannot be combined with --status")
        return 2
    if args.dry_run and args.run_id is not None:
        print("error: --dry-run is only supported in bulk mode")
        return 2
    if args.run_id is None:
        return _restart_bulk(args)

    from voxint.db.models import STAGE_ORDER, PipelineRun, RunStatus, Stage
    from voxint.db.session import build_engine, build_session_factory, session_scope
    from voxint.ingest import (
        IngestError,
        RestartPrerequisiteError,
        restart_editorial_loss_text,
        restart_impact,
        restart_label_risk_text,
        restart_run,
        restart_void_text,
        review_lines_rewritten_text,
    )
    from voxint.pipeline.transitions import InvalidTransitionError, StaleRevisionError

    try:
        run_id = uuid.UUID(args.run_id)
    except ValueError:
        print(f"error: invalid run UUID: {args.run_id}")
        return 2
    parsed_stage = Stage(args.from_stage) if args.from_stage else None
    restart_description = (
        f"from {parsed_stage.value}" if parsed_stage is not None else "(full restart)"
    )
    factory = build_session_factory(build_engine())
    try:
        with session_scope(factory) as session:
            run = session.get(PipelineRun, run_id)
            if run is None:
                print(f"error: no run {run_id}")
                return 2
            _RESTART_OK = {
                RunStatus.COMPLETED.value,
                RunStatus.FAILED.value,
                RunStatus.CANCELLED.value,
            }
            if run.status not in _RESTART_OK:
                print(
                    f"error: run is {run.status},"
                    " only completed/failed/cancelled runs can be restarted"
                )
                return 2
            if run.archived_at is not None:
                print("error: run is archived; unarchive it first")
                return 2
            impact = restart_impact(session, run_id, from_stage=parsed_stage)
            if impact.requires_void and not args.acknowledge_void:
                print(f"warning: {restart_void_text(impact)}")
                if args.yes:
                    print("error: pass --acknowledge-void to acknowledge")
                    return 2
                try:
                    if input("Proceed? [y/N] ").strip().lower() not in {"y", "yes"}:
                        return 2
                except EOFError:
                    return 2
                args.acknowledge_void = True
            if (
                impact.label_scope_decisions > 0
                and not args.acknowledge_void
                and not args.acknowledge_label_risk
            ):
                print(f"warning: {restart_label_risk_text(impact.label_scope_decisions)}")
                if args.yes:
                    print("error: pass --acknowledge-label-risk to acknowledge this risk")
                    return 2
                try:
                    if input("Proceed? [y/N] ").strip().lower() not in {"y", "yes"}:
                        return 2
                except EOFError:
                    return 2
                args.acknowledge_label_risk = True
            if impact.review_lines_rewritten > 0 and not args.acknowledge_editorial:
                # #830: Diarize + embed and Enhance + match delete nothing but
                # rewrite the clean-up text under reviewed lines.
                print(f"warning: {review_lines_rewritten_text(impact.review_lines_rewritten)}")
                if args.yes:
                    print("error: pass --acknowledge-editorial to acknowledge this")
                    return 2
                try:
                    if input("Proceed? [y/N] ").strip().lower() not in {"y", "yes"}:
                        return 2
                except EOFError:
                    return 2
                args.acknowledge_editorial = True
            if impact.has_editorial_work and not args.acknowledge_editorial:
                print(
                    "warning: "
                    + restart_editorial_loss_text(
                        impact.corrections, impact.verifications, impact.word_marks
                    )
                )
                if args.yes:
                    print("error: pass --acknowledge-editorial to acknowledge this loss")
                    return 2
                try:
                    if input("Proceed? [y/N] ").strip().lower() not in {"y", "yes"}:
                        return 2
                except EOFError:
                    return 2
                args.acknowledge_editorial = True
            if not args.yes:
                effective_stage = parsed_stage if parsed_stage is not None else Stage.ACQUIRE
                stages = STAGE_ORDER[STAGE_ORDER.index(effective_stage) :]
                print(f"Restart run {run_id} {restart_description}.")
                print("Stages to rerun: " + ", ".join(stage.value for stage in stages))
                try:
                    if input("Restart? [y/N] ").strip().lower() not in {"y", "yes"}:
                        return 2
                except EOFError:
                    return 2
            restart_run(
                session,
                run_id,
                from_stage=parsed_stage,
                expected_revision=run.revision,
                acknowledge_label_risk=args.acknowledge_label_risk,
                acknowledge_void=args.acknowledge_void,
                acknowledge_editorial=args.acknowledge_editorial,
            )
    except (
        IngestError,
        StaleRevisionError,
        InvalidTransitionError,
        RestartPrerequisiteError,
    ) as exc:
        print(f"error: {exc}")
        return 2
    print(f"restarted {run_id} {restart_description}")
    _publish_or_defer(run_id, stage=parsed_stage)
    return 0


def _restart_bulk(args: argparse.Namespace) -> int:
    """Bulk restart: select runs by status/date, preview or execute."""
    import datetime

    from sqlalchemy import select

    from voxint.db.models import PipelineRun, RunStatus, Stage
    from voxint.db.session import build_engine, build_session_factory, session_scope

    parsed_stage = Stage(args.from_stage) if args.from_stage else None
    stage_label = parsed_stage.value if parsed_stage else "acquire"
    if args.statuses:
        target_statuses = list(dict.fromkeys(args.statuses))
    else:
        # --all or --since alone implies all restartable statuses.
        target_statuses = [
            RunStatus.COMPLETED.value,
            RunStatus.FAILED.value,
            RunStatus.CANCELLED.value,
        ]

    since_dt = None
    if args.since is not None:
        if not args.since:
            print("error: --since requires a non-empty date (YYYY-MM-DD)")
            return 2
        try:
            since_dt = datetime.datetime.strptime(args.since, "%Y-%m-%d").replace(
                tzinfo=datetime.UTC
            )
        except ValueError:
            print(f"error: invalid date format: {args.since} (expected YYYY-MM-DD)")
            return 2

    engine = build_engine()
    factory = build_session_factory(engine)
    try:
        with session_scope(factory) as session:
            q = (
                select(PipelineRun.id, PipelineRun.revision)
                .where(PipelineRun.status.in_(target_statuses))
                .where(PipelineRun.archived_at.is_(None))
            )
            if since_dt is not None:
                q = q.where(PipelineRun.created_at >= since_dt)
            q = q.order_by(PipelineRun.created_at, PipelineRun.id)
            candidates = [(run_id, revision) for run_id, revision in session.execute(q).all()]

        if not candidates:
            print("no matching runs")
            return 0
        if args.dry_run:
            return _restart_bulk_dry_run(
                candidates,
                factory,
                parsed_stage,
                args.acknowledge_label_risk,
                args.acknowledge_void,
                args.acknowledge_editorial,
            )
        if not args.yes:
            desc = f"from {stage_label}" if parsed_stage else "(full restart)"
            try:
                if input(f"Restart {len(candidates)} runs {desc}? [y/N] ").strip().lower() not in {
                    "y",
                    "yes",
                }:
                    return 2
            except EOFError:
                return 2
        return _restart_bulk_execute(
            candidates,
            factory,
            parsed_stage,
            args.acknowledge_label_risk,
            args.acknowledge_void,
            args.acknowledge_editorial,
        )
    finally:
        engine.dispose()


def _restart_bulk_dry_run(
    candidates: list[tuple[uuid.UUID, int]],
    factory: "sessionmaker[Session]",
    from_stage: "Stage | None",
    acknowledge_label_risk: bool,
    acknowledge_void: bool,
    acknowledge_editorial: bool = False,
) -> int:
    from voxint.db.models import PipelineRun, RunStatus
    from voxint.db.session import session_scope
    from voxint.ingest import restart_impact

    _RESTART_OK = {RunStatus.COMPLETED.value, RunStatus.FAILED.value, RunStatus.CANCELLED.value}
    stage_label = from_stage.value if from_stage else "acquire"
    counts = {
        "restart_ready": 0,
        "void_required": 0,
        "label_risk": 0,
        "ineligible": 0,
        "editorial_loss": 0,
    }
    for run_id, _revision in candidates:
        with session_scope(factory) as session:
            run = session.get(PipelineRun, run_id)
            if run is None or run.status not in _RESTART_OK or run.archived_at is not None:
                print(f"{run_id}: ineligible (status changed)")
                counts["ineligible"] += 1
                continue
            impact = restart_impact(session, run_id, from_stage=from_stage)
        if impact.requires_void and not acknowledge_void:
            print(
                f"{run_id}: void-required ({impact.segment_scope_decisions} segment"
                f" decisions, {impact.enrichment_evidence} enrichment rows,"
                f" {impact.derived_embeddings} embeddings)"
            )
            counts["void_required"] += 1
        elif (
            impact.label_scope_decisions > 0 and not acknowledge_void and not acknowledge_label_risk
        ):
            print(
                f"{run_id}: label-risk ({impact.label_scope_decisions} label decisions"
                " would be cleared)"
            )
            counts["label_risk"] += 1
        elif impact.has_editorial_work and not acknowledge_editorial:
            if impact.review_lines_rewritten > 0:
                # #830: Diarize + embed or Enhance + match; same gate, nothing deleted.
                lines = impact.review_lines_rewritten
                print(
                    f"{run_id}: editorial-loss ({lines} line{'' if lines == 1 else 's'}"
                    " with review work may get new clean-up text)"
                )
            else:
                print(
                    f"{run_id}: editorial-loss ({impact.corrections} text corrections,"
                    f" {impact.verifications} verifications"
                    + (f", {impact.word_marks} clean-up marks)" if impact.word_marks else ")")
                )
            counts["editorial_loss"] += 1
        else:
            print(f"{run_id}: restart-ready (from {stage_label})")
            counts["restart_ready"] += 1
    print(
        f"\n{counts['restart_ready']} restart-ready, {counts['void_required']} void-required,"
        f" {counts['label_risk']} label-risk, {counts['ineligible']} ineligible,"
        f" {counts['editorial_loss']} editorial-loss"
    )
    return 0


def _restart_bulk_execute(
    candidates: list[tuple[uuid.UUID, int]],
    factory: "sessionmaker[Session]",
    from_stage: "Stage | None",
    acknowledge_label_risk: bool,
    acknowledge_void: bool,
    acknowledge_editorial: bool = False,
) -> int:
    from sqlalchemy.exc import SQLAlchemyError

    from voxint.config import get_settings
    from voxint.db.models import PipelineRun, RunStatus
    from voxint.db.session import session_scope
    from voxint.ingest import IngestError, RestartPrerequisiteError, restart_impact, restart_run
    from voxint.pipeline.transitions import InvalidTransitionError, StaleRevisionError

    _RESTART_OK = {RunStatus.COMPLETED.value, RunStatus.FAILED.value, RunStatus.CANCELLED.value}
    per_run_errors = (
        IngestError,
        InvalidTransitionError,
        RestartPrerequisiteError,
        SQLAlchemyError,
    )
    restarted_ids: list[uuid.UUID] = []
    blocked = 0
    label_risk_skipped = 0
    editorial_loss_skipped = 0
    stale = 0
    errors = 0
    for run_id, revision in candidates:
        try:
            with session_scope(factory) as session:
                run = session.get(PipelineRun, run_id)
                if run is None or run.status not in _RESTART_OK or run.archived_at is not None:
                    stale += 1
                    print(f"{run_id}: skipped (no longer eligible)", file=sys.stderr)
                    continue
                impact = restart_impact(session, run_id, from_stage=from_stage)
                if impact.requires_void and not acknowledge_void:
                    blocked += 1
                    print(
                        f"{run_id}: skipped (void-required, pass --acknowledge-void)",
                        file=sys.stderr,
                    )
                    continue
                if (
                    impact.label_scope_decisions > 0
                    and not acknowledge_void
                    and not acknowledge_label_risk
                ):
                    label_risk_skipped += 1
                    print(
                        f"{run_id}: skipped (label-risk: its voice rulings and their samples"
                        " would be cleared; pass --acknowledge-label-risk)",
                        file=sys.stderr,
                    )
                    continue
                if impact.has_editorial_work and not acknowledge_editorial:
                    editorial_loss_skipped += 1
                    print(
                        f"{run_id}: skipped (editorial-loss, pass --acknowledge-editorial)",
                        file=sys.stderr,
                    )
                    continue
                restart_run(
                    session,
                    run_id,
                    from_stage=from_stage,
                    expected_revision=revision,
                    acknowledge_label_risk=acknowledge_label_risk,
                    acknowledge_void=acknowledge_void,
                    acknowledge_editorial=acknowledge_editorial,
                )
            restarted_ids.append(run_id)
        except StaleRevisionError:
            stale += 1
            print(f"{run_id}: skipped (concurrently modified)", file=sys.stderr)
        except per_run_errors as exc:
            errors += 1
            print(f"{run_id}: error: {exc}", file=sys.stderr)

    settings = get_settings()
    publish_cap = settings.rerun_publish_batch_size
    published = 0
    deferred = 0
    broker_down = False
    for i, run_id in enumerate(restarted_ids):
        if broker_down or i >= publish_cap:
            deferred += 1
            continue
        if _publish_or_defer(run_id, stage=from_stage):
            published += 1
        else:
            broker_down = True
            deferred += 1

    total_skipped = blocked + label_risk_skipped + editorial_loss_skipped + stale + errors
    print(
        f"restarted {len(restarted_ids)}, skipped {total_skipped}"
        f" ({blocked} blocked, {label_risk_skipped} label-risk,"
        f" {editorial_loss_skipped} editorial-loss, {stale} stale, {errors} errors),"
        f" published {published}, deferred {deferred}"
    )
    return 1 if errors else 0


def _cancel(args: argparse.Namespace) -> int:
    from sqlalchemy import select

    from voxint.db.models import PipelineRun, RunStatus
    from voxint.db.session import build_engine, build_session_factory, session_scope
    from voxint.ingest import IngestError, cancel_run
    from voxint.pipeline.transitions import InvalidTransitionError, StaleRevisionError

    factory = build_session_factory(build_engine())
    if args.all_queued:
        cancelled = 0
        skipped = 0
        with session_scope(factory) as session:
            run_ids = (
                session.execute(
                    select(PipelineRun.id).where(PipelineRun.status == RunStatus.QUEUED.value)
                )
                .scalars()
                .all()
            )
            for run_id in run_ids:
                run = session.get(PipelineRun, run_id)
                if run is None or run.status != RunStatus.QUEUED.value:
                    skipped += 1
                    continue
                try:
                    cancel_run(session, run_id)
                except (IngestError, StaleRevisionError, InvalidTransitionError):
                    skipped += 1
                else:
                    cancelled += 1
        print(f"cancelled {cancelled} runs ({skipped} skipped)")
        return 0

    if args.run_id is None:
        print("error: provide a run_id or --all-queued")
        return 2
    try:
        run_id = uuid.UUID(args.run_id)
    except ValueError:
        print(f"error: invalid run id {args.run_id!r}")
        return 2
    try:
        with session_scope(factory) as session:
            cancel_run(session, run_id)
    except (IngestError, StaleRevisionError, InvalidTransitionError) as exc:
        print(f"error: {exc}")
        return 2
    print(f"cancelled {run_id}")
    return 0


def _pause(args: argparse.Namespace) -> int:
    from voxint.db.session import build_engine, build_session_factory, session_scope
    from voxint.ingest import IngestError, pause_run
    from voxint.pipeline.transitions import InvalidTransitionError, StaleRevisionError

    factory = build_session_factory(build_engine())
    run_id: uuid.UUID = args.run_id
    try:
        with session_scope(factory) as session:
            pause_run(session, run_id)
    except (IngestError, StaleRevisionError, InvalidTransitionError) as exc:
        print(f"error: {exc}")
        return 2
    print(f"paused {run_id}")
    return 0


def _resume(args: argparse.Namespace) -> int:
    from voxint.db.models import PipelineRun, Stage
    from voxint.db.session import build_engine, build_session_factory, session_scope
    from voxint.ingest import IngestError, resume_run
    from voxint.pipeline.transitions import InvalidTransitionError, StaleRevisionError

    factory = build_session_factory(build_engine())
    run_id: uuid.UUID = args.run_id
    try:
        with session_scope(factory) as session:
            run = session.get(PipelineRun, run_id)
            paused_stage = Stage(run.current_stage) if run and run.current_stage else None
            resume_run(session, run_id)
    except (IngestError, StaleRevisionError, InvalidTransitionError) as exc:
        print(f"error: {exc}")
        return 2
    _publish_or_defer(run_id, stage=paused_stage)
    print(f"resumed {run_id}")
    return 0


def _queue_pause(args: argparse.Namespace) -> int:
    from voxint.app_settings import set_queue_paused
    from voxint.config import get_settings
    from voxint.db.session import build_engine, build_session_factory, session_scope

    settings = get_settings()
    factory = build_session_factory(build_engine())
    with session_scope(factory) as session:
        set_queue_paused(session, True, llm_enabled_default=settings.llm_enabled)
    print("queue paused; queued runs won't start until you run 'voxint queue resume'")
    return 0


def _queue_resume(args: argparse.Namespace) -> int:
    from voxint.app_settings import set_queue_paused
    from voxint.config import get_settings
    from voxint.db.session import build_engine, build_session_factory, session_scope
    from voxint.gpu_phase.dispatch import open_lanes, redispatch_queued_runs

    settings = get_settings()
    factory = build_session_factory(build_engine())
    with session_scope(factory) as session:
        set_queue_paused(session, False, llm_enabled_default=settings.llm_enabled)
    with factory() as session:
        result = redispatch_queued_runs(
            session,
            lanes=open_lanes(session, settings),
            limit=settings.recovery_publish_batch_size,
            publish=lambda run_id, stage: _publish_or_defer(run_id, stage=stage),
        )
    dispatched = result.dispatched
    # Runs remain only if the batch was full or a publish was deferred.
    more_remain = result.selected > 0 and (
        result.selected >= settings.recovery_publish_batch_size
        or dispatched < result.selected
    )
    remaining = "; the rest start on their own within about an hour" if more_remain else ""
    print(f"queue resumed; {dispatched} queued runs dispatched{remaining}")
    return 0


_GPU_SHARING_OFF = "GPU sharing is off (GPU_PHASE_ENABLED is not set)"


def _gpu_phase_status(args: argparse.Namespace) -> int:
    """Print the shared-GPU phase and lane counts. Read-only."""
    del args
    from datetime import UTC, datetime

    from voxint.config import get_settings
    from voxint.db.session import build_engine, build_session_factory
    from voxint.gpu_phase.state import (
        NEVER_TICKED,
        gpu_lane_demand,
        gpu_lane_in_flight,
        post_lane_in_flight,
        read_phase,
    )
    from voxint.gpu_phase.visibility import display_error, readiness_summary, snapshot_phase

    settings = get_settings()
    if not settings.gpu_phase_enabled:
        print(_GPU_SHARING_OFF)
        return 0

    def when(value: datetime | None) -> str:
        if value is None or value == NEVER_TICKED:
            return "-"
        return value.astimezone(UTC).strftime("%Y-%m-%d %H:%M:%S UTC")

    factory = build_session_factory(build_engine())
    with factory() as session:
        snapshot = read_phase(session)
        demand = gpu_lane_demand(session)
        gpu_running = gpu_lane_in_flight(session)
        post_running = post_lane_in_flight(session)
    phase = snapshot_phase(snapshot)
    if snapshot is not None and snapshot.updated_at == NEVER_TICKED:
        # Only an operator request has written the row; no phase was chosen yet.
        print("phase:            none (the GPU sharing task has not run yet)")
    else:
        summary = readiness_summary(snapshot, tick_seconds=settings.gpu_phase_tick_seconds)
        print(f"phase:            {phase.value if phase else 'none'} ({summary})")
    if snapshot is not None:
        print(f"since:            {when(snapshot.phase_since)}")
        last_run = (
            "never (the GPU sharing task has not run yet)"
            if snapshot.updated_at == NEVER_TICKED
            else when(snapshot.updated_at)
        )
        print(f"last task run:    {last_run}")
        print(f"lease expires:    {when(snapshot.lease_expires_at)}")
        last_error = display_error(snapshot.last_error) if snapshot.last_error else "-"
        print(f"last error:       {last_error}")
        print(f"failures:         {snapshot.failures}")
        print(f"retry after:      {when(snapshot.retry_after)}")
        request = snapshot.operator_request.value if snapshot.operator_request else "-"
        print(f"pending request:  {request}")
    print(f"waiting for GPU:  {demand} queued runs")
    print(f"in flight:        {gpu_running} on the GPU, {post_running} after it")
    return 0


def _gpu_phase_request(request_value: str) -> int:
    from datetime import UTC, datetime

    from voxint.config import get_settings
    from voxint.db.session import build_engine, build_session_factory, session_scope
    from voxint.gpu_phase.state import GpuPhase, OperatorRequest, read_phase, set_request
    from voxint.gpu_phase.visibility import is_fresh, not_run_text

    settings = get_settings()
    if not settings.gpu_phase_enabled:
        print(f"error: {_GPU_SHARING_OFF}; there is no phase to change")
        return 2
    request = OperatorRequest(request_value)
    factory = build_session_factory(build_engine())
    with session_scope(factory) as session:
        before = read_phase(session)
        # Upserts a missing row (phase llm) and never touches updated_at, which
        # only the phase task writes.
        set_request(session, request)
    watch = "watch with 'voxint gpu-phase status'"
    phase = before.phase if before is not None else None
    teardown = {GpuPhase.DRAINING, GpuPhase.STOPPING_SERVICES, GpuPhase.RELEASING, GpuPhase.ERROR}
    if phase is None:
        print(
            f"{request.value} requested; no GPU phase was recorded yet, so the request "
            f"waits for the GPU sharing task's first run ({watch})"
        )
    elif request == OperatorRequest.AUDIO:
        if phase == GpuPhase.AUDIO:
            print(f"audio work requested; the GPU is already doing audio work ({watch})")
        elif phase in teardown:
            print(
                "audio work requested; the GPU is being handed back first, and the "
                f"request is acted on once it serves the language model again ({watch})"
            )
        else:
            print(f"audio work requested; the GPU switches over the next few ticks ({watch})")
    elif phase == GpuPhase.ERROR:
        print(f"release requested; the next tick retries handing the GPU back ({watch})")
    elif phase == GpuPhase.LLM:
        print(
            "release requested; the GPU already serves the language model, and the next "
            f"switch to audio waits at least GPU_PHASE_MIN_DWELL_SECONDS ({watch})"
        )
    elif phase == GpuPhase.AUDIO:
        print(
            "release requested; the GPU goes back to the language model once audio "
            f"work in progress finishes ({watch})"
        )
    elif phase == GpuPhase.DRAINING:
        print(
            "release requested; the model services stop now, and audio runs still in "
            f"progress retry their stage in the next audio window ({watch})"
        )
    else:
        print(
            "release requested; the GPU goes back to the language model over the next "
            f"few ticks ({watch})"
        )
    if before is not None and not is_fresh(
        before, now=datetime.now(UTC), tick_seconds=settings.gpu_phase_tick_seconds
    ):
        print(
            f"note: {not_run_text(before.updated_at)}; "
            "nothing changes until the gpu-phase service runs"
        )
    return 0


def _gpu_phase_audio_now(args: argparse.Namespace) -> int:
    del args
    return _gpu_phase_request("audio")


def _gpu_phase_release(args: argparse.Namespace) -> int:
    del args
    return _gpu_phase_request("release")


def _fetch(args: argparse.Namespace) -> int:
    """Register a URL for acquisition and enqueue its run (mirrors ``_submit``).

    Refuses up front when ``ytdlp_enabled`` is off — URL ingestion is an
    authenticated egress capability gated at the submission surface (the worker's
    ACQUIRE stage never consults the flag, so an already-queued URL run still
    completes). A validation/conflict error prints a message and exits 2; the
    error text is URL-free by construction, so a signed query string can't leak
    to the terminal. The download itself happens later in the worker's ACQUIRE
    stage — this only creates the durable QUEUED run.
    """
    from sqlalchemy.exc import SQLAlchemyError

    from voxint.app_settings import get_app_settings, resolve_effective_ytdlp_enabled
    from voxint.config import get_settings
    from voxint.db.session import build_session_factory, session_scope
    from voxint.domain_packs.base import DomainPackError
    from voxint.domain_packs.corrections import operator_correction_message
    from voxint.ingest import (
        UploadConflictError,
        UploadValidationError,
        UrlValidationError,
        submit_url,
    )

    # Resolve the URL from argv or, when the positional is omitted, one line of
    # stdin. A URL passed positionally is exposed in ps / /proc/<pid>/cmdline and
    # persisted in shell history; a signed URL therefore leaks the same way the
    # rest of this arc works to prevent. Piping it (`… | voxint fetch`) keeps it
    # off both. submit_url still validates it either way.
    url = args.url if args.url is not None else sys.stdin.readline().strip()
    if not url:
        print("error: no URL provided (pass it as an argument or on stdin)")
        return 2

    engine, code = _engine_or_report()
    if engine is None:
        return code
    factory = build_session_factory(engine)
    settings = get_settings()
    # No form here, so mint the idempotency id per invocation; it namespaces the
    # pre-assigned source_path the worker's ACQUIRE stage will download into.
    submission_id = uuid.uuid4().hex
    try:
        with session_scope(factory) as session:
            # Effective (row-over-env) gate resolved from the DB so a UI disable
            # governs the CLI too (issue #74) — no silent env fallback. The DB is
            # already required to create the run, so an unavailable DB fails
            # honestly above rather than bypassing a UI-disabled capability.
            if not resolve_effective_ytdlp_enabled(get_app_settings(session), settings):
                print("error: URL ingestion is disabled (ytdlp_enabled is off)")
                return 2
            result = submit_url(session, url=url, submission_id=submission_id)
            run_id = result.run_id
    except (UrlValidationError, UploadValidationError, UploadConflictError) as exc:
        print(f"error: {exc}")
        return 2
    except DomainPackError as exc:
        # Freeze-time domain-pack collision (issue #84) / unresolvable pack (issue
        # #11): fail honestly (exit 2) with a plain-language message, not a traceback.
        print(
            "error: the domain pack for this media couldn't be applied: "
            f"{operator_correction_message(str(exc))}"
        )
        return 2
    except SQLAlchemyError:
        # A well-formed but unreachable DB fails here (lazy connect), not in
        # _engine_or_report — fail honestly (exit 2) with a DSN-free message
        # rather than a raw traceback (issue #74, decision 6).
        print("error: database unavailable, cannot read the current settings")
        return 2
    finally:
        engine.dispose()
    # Print the id BEFORE publishing so a broker outage never costs the operator
    # the run id (the durable QUEUED run already exists); publish degrades cleanly.
    print(run_id)
    if not result.publish():
        print(
            f"warning: the job queue (Redis) is unavailable; run {run_id} stays queued"
            " and starts on its own once the job queue is back, within about an hour",
            file=sys.stderr,
        )
    return 0


# A phase or readiness change before the claim leaves the job QUEUED.
# The claim rechecks under a lock; a later ready tick republishes the job.
_LLM_PHASE_DEFERRED = (
    "GPU sharing paused language-model work before this job started; it stays"
    " queued until the language-model lane is ready again"
)


def _llm_phase_blocked(factory: "sessionmaker[Session]", settings: "Settings") -> str | None:
    """Refuse inline LLM work while GPU sharing has the post lane closed (#748).

    The worker tasks defer such jobs; an inline command would instead claim the
    job and call a language model that is stopped, so it refuses up front and
    creates no job row."""
    from voxint.gpu_phase.state import llm_unavailable_message

    with factory() as session:
        return llm_unavailable_message(session, settings)


def _research_speaker(args: argparse.Namespace) -> int:
    """Run one web-research job for a speaker inline (issue #40).

    The same code path the worker runs — a durable job row, the budgeted tool
    loop, drafts via the #37 writer — executed synchronously so headless
    operation and integration tests need no broker. Requires all three gates
    (retrieval + LLM + the producer flag)."""
    import uuid as _uuid

    from voxint.config import SettingsError, get_settings
    from voxint.db.models import ResearchJob
    from voxint.db.session import build_engine, build_session_factory
    from voxint.enrichment.research_jobs import (
        ResearchJobError,
        create_job,
        execute_job,
    )

    try:
        settings = get_settings()
    except SettingsError as exc:
        print(f"error: {exc}")
        return 2
    try:
        speaker_id = _uuid.UUID(args.speaker_id)
    except ValueError:
        print(f"error: {args.speaker_id!r} is not a speaker id")
        return 2
    from sqlalchemy.exc import IntegrityError

    factory = build_session_factory(build_engine(settings.database_url))
    if (blocked := _llm_phase_blocked(factory, settings)) is not None:
        print(f"error: {blocked}")
        return 2
    with factory() as session:
        try:
            job = create_job(
                session,
                speaker_id=speaker_id,
                settings=settings,
                operator_note=args.note,
            )
            job_id = job.id
            session.commit()
        except ResearchJobError as exc:
            print(f"error: {exc}")
            return 2
        except IntegrityError:
            print("error: a research job is already active for this speaker")
            return 2
    print(f"job {job_id}: researching speaker {speaker_id} ...")
    execute_job(factory, job_id, settings=settings)
    with factory() as session:
        finished = session.get(ResearchJob, job_id)
        assert finished is not None
        print(
            f"job {finished.status}: {finished.searches_used} searches,"
            f" {finished.reads_used} reads, {finished.rounds_used} rounds"
        )
        if finished.error:
            print(f"error: {finished.error}")
            return 1
        if finished.status == "queued":
            print(f"deferred: {_LLM_PHASE_DEFERRED}")
            return 1
        if finished.producer_run_id is not None:
            print(
                "drafts recorded; review them on the speaker's card in the"
                " console, where you accept or reject each field"
            )
    return 0


def _enrich_assets(args: argparse.Namespace) -> int:
    """Generate run-level assets inline (issue #41).

    The same code path the worker runs — durable job rows, one strict-JSON
    LLM call per kind, immutable asset rows — executed synchronously so
    headless operation and integration tests need no broker. Kinds run
    independently: one failing is reported and the rest still run (exit 1 if
    any failed)."""
    from voxint.config import SettingsError, get_settings
    from voxint.db.models import RunAssetJob, RunAssetKind
    from voxint.db.session import build_engine, build_session_factory
    from voxint.enrichment.asset_jobs import RunAssetJobError, create_jobs, execute_job

    try:
        settings = get_settings()
    except SettingsError as exc:
        print(f"error: {exc}")
        return 2
    kinds = tuple(
        RunAssetKind(value) for value in (args.kind or ["summary", "topics", "entity_mentions"])
    )
    factory = build_session_factory(build_engine(settings.database_url))
    if (blocked := _llm_phase_blocked(factory, settings)) is not None:
        print(f"error: {blocked}")
        return 2
    with factory() as session:
        try:
            created, already_active = create_jobs(
                session, pipeline_run_id=args.run_id, kinds=kinds, settings=settings
            )
            session.commit()
            job_ids = [(job.id, job.asset_kind) for job in created]
        except RunAssetJobError as exc:
            print(f"error: {exc}")
            return 2
    for kind in already_active:
        print(f"{kind.value}: skipped, a job for this run is already queued or running")
    failures = 0
    for job_id, kind_value in job_ids:
        print(f"job {job_id}: generating {kind_value} ...")
        execute_job(factory, job_id, settings=settings)
        with factory() as session:
            finished = session.get(RunAssetJob, job_id)
            assert finished is not None
            print(f"{kind_value}: {finished.status}")
            if finished.error:
                print(f"error: {finished.error}")
            if finished.status == "queued":
                print(f"deferred: {_LLM_PHASE_DEFERRED}")
            if finished.status != "succeeded":
                failures += 1
    return 1 if failures else 0


def _embed_backfill(args: argparse.Namespace) -> int:
    """Build or refresh the transcript semantic-search index (issue #121).

    Runs the same job lane the worker uses — create → claim → resolve → embed →
    atomic publish — synchronously, so an operator can index the whole corpus
    with no broker (and a native install can catch up after fetching the
    weights). Stale-only by default (a run with no current index, or whose
    transcript changed since it was last indexed); ``--force`` reindexes every
    completed run; a single ``run_id`` (re)indexes just that run. Refuses up
    front when the feature is off or the weights are absent, so an operator sees
    the one fix rather than a failed job per run. Exit 1 if any run fails."""
    from sqlalchemy import select

    from voxint.app_settings import get_app_settings
    from voxint.config import SettingsError, get_settings
    from voxint.db.models import EmbeddingJob, EmbeddingJobStatus, PipelineRun, RunStatus
    from voxint.db.session import build_engine, build_session_factory
    from voxint.embeddings.onnx_embedder import minilm_artifacts_available
    from voxint.enrichment.embedding_jobs import (
        EmbeddingJobError,
        active_job,
        create_jobs,
        embedding_gates_open,
        execute_job,
        runs_needing_embeddings,
    )

    try:
        settings = get_settings()
    except SettingsError as exc:
        print(f"error: {exc}")
        return 2

    if not minilm_artifacts_available():
        print(
            "error: MiniLM ONNX weights not found; fetch the minilm-onnx-v1"
            " asset and set VOXINT_MINILM_ONNX_PATH and VOXINT_MINILM_TOKENIZER_PATH"
        )
        return 2

    factory = build_session_factory(build_engine(settings.database_url))
    with factory() as session:
        if not embedding_gates_open(settings, get_app_settings(session)):
            print(
                "error: semantic search is turned off (in Settings, or"
                " SEMANTIC_INDEX_ENABLED is off)"
            )
            return 2
        if args.run_id is not None:
            run_ids = [args.run_id]
        elif args.force:
            run_ids = list(
                session.execute(
                    select(PipelineRun.id)
                    .where(PipelineRun.status == RunStatus.COMPLETED.value)
                    .order_by(PipelineRun.created_at)
                ).scalars()
            )
        else:
            run_ids = runs_needing_embeddings(session)

    if not run_ids:
        print("nothing to index: every completed run is up to date")
        return 0

    failures = 0
    for run_id in run_ids:
        with factory() as session:
            try:
                job, already_active = create_jobs(
                    session, pipeline_run_id=run_id, settings=settings
                )
                session.commit()
            except EmbeddingJobError as exc:
                # A run with no resolvable transcript is a skip, not a hard
                # failure — a corpus sweep should not exit 1 for it.
                print(f"{run_id}: skipped ({exc})")
                continue
        if already_active:
            # A job already holds the run's one-active slot. If it is a stranded
            # QUEUED job (dispatch evaporated; issue #130) the operator asked to
            # index, so adopt and run it inline rather than skip — the same job
            # the background sweep would re-dispatch, run here with no broker. A
            # RUNNING job is left alone (force-cancel is its lever).
            with factory() as session:
                stranded = active_job(session, run_id)
                stranded_id = stranded.id if stranded is not None else None
                stranded_status = stranded.status if stranded is not None else None
            if stranded_id is None:
                # It resolved terminal between the slot conflict and this lookup.
                print(f"{run_id}: active job changed; run backfill again to index it")
                continue
            if stranded_status != EmbeddingJobStatus.QUEUED.value:
                # RUNNING has a live executor; leave it (force-cancel from the run
                # page is its lever, including for a job that never finishes).
                print(
                    f"{run_id}: skipped, a job is already running for this run"
                    " (cancel it from the run page if it is stuck)"
                )
                continue
            print(
                f"job {stranded_id}: recovering stranded run {run_id}"
                " (its job is still queued) ..."
            )
            execute_job(factory, stranded_id, settings=settings)
            with factory() as session:
                recovered_job = session.get(EmbeddingJob, stranded_id)
                assert recovered_job is not None
                # "Observed QUEUED" did not guarantee we won the claim — a live
                # worker can claim it between the lookup and execute_job. A
                # non-terminal status after inline execution means another worker
                # took it, not a failed embedding attempt.
                if recovered_job.status == EmbeddingJobStatus.RUNNING.value:
                    print(f"{run_id}: skipped, another worker picked it up")
                elif recovered_job.status == EmbeddingJobStatus.QUEUED.value:
                    print(f"{run_id}: not indexed yet; run backfill again to index it")
                else:
                    print(f"{run_id}: {recovered_job.status}")
                    if recovered_job.error:
                        print(f"error: {recovered_job.error}")
                    # Only a genuine FAILED embed counts toward exit 1. A CANCELLED
                    # outcome here means an operator cancelled the job during the
                    # inline run — their intent, not a backfill failure (this is
                    # deliberately narrower than the freshly-created path below,
                    # which treats any non-succeeded terminal as a failure).
                    if recovered_job.status == EmbeddingJobStatus.FAILED.value:
                        failures += 1
            continue
        assert job is not None
        job_id = job.id
        print(f"job {job_id}: indexing run {run_id} ...")
        execute_job(factory, job_id, settings=settings)
        with factory() as session:
            finished = session.get(EmbeddingJob, job_id)
            assert finished is not None
            print(f"{run_id}: {finished.status}")
            if finished.error:
                print(f"error: {finished.error}")
            if finished.status != "succeeded":
                failures += 1
    return 1 if failures else 0


def _research_search(args: argparse.Namespace) -> int:
    """One provider query via the controlled retrieval capability (issue #39).

    Refuses up front when ``voxint_web_research`` is off — before any DNS or
    network I/O, mirroring the ``_fetch``/``ytdlp_enabled`` precedent. Exists
    so an operator can verify the provider config and egress policy by hand
    before anything (issue #40) consumes the tools programmatically.
    """
    from voxint.config import SettingsError, get_settings
    from voxint.research import Attribution, ResearchBudget, web_search

    try:
        settings = get_settings()
    except SettingsError as exc:
        print(f"error: {exc}")
        return 2
    # Resolve the effective (row-over-env) web-research config from the DB before
    # any network I/O (issue #74) — a UI enable/endpoint must govern the CLI too,
    # and a UI disable must not be bypassed. Fails honestly (exit 2) if the DB is
    # unavailable rather than falling back to env.
    effective_web, code = _effective_web_or_report(settings)
    if effective_web is None:
        return code
    if not effective_web.enabled:
        print("error: web research is disabled (voxint_web_research is off)")
        return 2
    outcome = web_search(
        args.query,
        settings=settings,
        effective_web=effective_web,
        budget=ResearchBudget(max_searches=1, max_reads=0),
        attribution=Attribution(feature="cli", reason="operator-search"),
    )
    if not outcome.ok:
        print(f"error: {outcome.error}: {outcome.error_detail}")
        return 2
    if outcome.dropped_results:
        print(f"# {outcome.dropped_results} result(s) dropped by the egress URL policy")
    for result in outcome.results:
        print(result.url)
        if result.title:
            print(f"  {result.title}")
        if result.snippet:
            print(f"  {result.snippet}")
    if not outcome.results:
        print("# no results")
    return 0


def _research_read(args: argparse.Namespace) -> int:
    """Fetch one page as extracted text under the full egress policy (#39).

    The URL can be piped on stdin instead of passed positionally (the same
    rationale as ``voxint fetch``: argv leaks a signed URL to ps and shell
    history). Output shows the final URL WITHOUT its query — a redirect can
    mint a token the operator's terminal/scrollback must not retain.
    """
    from urllib.parse import urlsplit, urlunsplit

    from voxint.config import SettingsError, get_settings
    from voxint.research import Attribution, ResearchBudget, read_url

    try:
        settings = get_settings()
    except SettingsError as exc:
        print(f"error: {exc}")
        return 2
    # Effective (row-over-env) web-research config resolved from the DB before any
    # network I/O (issue #74) — a UI enable/endpoint governs the CLI, a UI disable
    # is honored, and an unavailable DB fails honestly (exit 2) rather than
    # env-fallback.
    effective_web, code = _effective_web_or_report(settings)
    if effective_web is None:
        return code
    if not effective_web.enabled:
        print("error: web research is disabled (voxint_web_research is off)")
        return 2
    url = args.url if args.url is not None else sys.stdin.readline().strip()
    if not url:
        print("error: no URL provided (pass it as an argument or on stdin)")
        return 2
    outcome = read_url(
        url,
        settings=settings,
        effective_web=effective_web,
        budget=ResearchBudget(max_searches=0, max_reads=1),
        attribution=Attribution(feature="cli", reason="operator-read"),
    )
    if not outcome.ok:
        print(f"error: {outcome.error}: {outcome.error_detail}")
        return 2
    if outcome.title:
        print(f"# {outcome.title}")
    parts = urlsplit(outcome.final_url)
    shown = urlunsplit((parts.scheme, parts.netloc, parts.path, "", ""))
    suffix = " [query omitted]" if parts.query else ""
    print(f"# {shown}{suffix} ({outcome.bytes_fetched} bytes, {outcome.hops} hop(s))")
    if outcome.truncated:
        print("# [truncated]")
    print(outcome.text)
    return 0


def _tutorial_seed(args: argparse.Namespace) -> int:
    """Idempotently seed the bundled guided-tutorial run and print its id.

    Safe to run repeatedly: an existing tutorial run is returned untouched (its
    WAV repaired if media_root was wiped), a deleted one is rebuilt.
    """
    del args
    from voxint.config import get_settings
    from voxint.db.session import build_engine, build_session_factory, session_scope
    from voxint.tutorial.seed import seed_tutorial_run

    settings = get_settings()
    factory = build_session_factory(build_engine())
    with session_scope(factory) as session:
        run_id = seed_tutorial_run(session, media_root=settings.media_root, settings=settings)
    print(run_id)
    return 0


def _devenv_apply(args: argparse.Namespace) -> int:
    """Seed the database from a development-environment bundle."""
    from voxint.config import SettingsError, get_settings
    from voxint.db.session import build_engine, build_session_factory, session_scope
    from voxint.dev_env.importer import apply_bundle

    try:
        settings = get_settings()
        with session_scope(build_session_factory(build_engine())) as session:
            result = apply_bundle(
                session,
                args.bundle,
                settings.media_root,
                settings,
                profile=args.profile,
                dry_run=args.dry_run,
            )
    except (OSError, SettingsError, ValueError) as exc:
        print(f"error: {exc}")
        return 2
    if not args.dry_run:
        print(
            f"created: settings={int(result.settings_created)}, "
            f"projects={len(result.projects_created)}, folders={len(result.folders_created)}; "
            f"skipped folders={len(result.folders_skipped)}"
        )
    return 0


def _devenv_verify(args: argparse.Namespace) -> int:
    """Check a development-environment bundle's integrity."""
    from voxint.config import SettingsError, get_settings
    from voxint.dev_env.importer import verify_bundle

    try:
        result = verify_bundle(args.bundle, get_settings().media_root)
    except SettingsError as exc:
        print(f"error: {exc}")
        return 2
    for warning in result.warnings:
        print(f"warning: {warning}")
    for error in result.errors:
        print(f"error: {error}")
    if result.ok:
        print("bundle verified")
        return 0
    return 2


def _media_backfill_hashes(args: argparse.Namespace) -> int:
    """Compute and store ``sha256`` for media rows missing it (issue #150).

    An integrity aid, never identity: content hashes let tooling detect a silent
    byte change and content-deduplicate, while ``media_items.id`` (anchored to
    the immutable ``source_path``) stays the identity. Idempotent — only rows
    with a NULL hash are read, so re-running after a full pass does nothing; a
    row whose bytes are absent under MEDIA_ROOT is reported and left NULL to be
    retried later, not treated as a failure. Exit 2 only on a settings error.
    """
    del args
    from voxint.config import SettingsError, get_settings
    from voxint.db.session import build_session_factory
    from voxint.media.integrity import backfill_sha256

    try:
        settings = get_settings()
    except SettingsError as exc:
        print(f"error: {exc}")
        return 2

    def _report(media: "MediaItem") -> None:
        print(f"{media.id}: {media.sha256[:12] if media.sha256 else '?'}...")

    # _engine_or_report maps a malformed DATABASE_URL to a sanitized exit 2 (the
    # DSN can carry a password), matching the other DB commands.
    engine, code = _engine_or_report()
    if engine is None:
        return code
    try:
        with build_session_factory(engine)() as session:
            result = backfill_sha256(session, settings.media_root, on_hashed=_report)
    finally:
        engine.dispose()

    if result.scanned == 0:
        print("nothing to backfill: every recording already has a sha256 checksum")
        return 0
    print(f"hashed {result.hashed} media row(s)")
    if result.skipped_missing:
        print(
            f"skipped {len(result.skipped_missing)} row(s) whose bytes could not be"
            " read under MEDIA_ROOT (left NULL, retried on the next run):"
        )
        for source_path in result.skipped_missing:
            print(f"  - {source_path}")
    return 0


def _media_finish_purges(args: argparse.Namespace) -> int:
    """Finish recordings deleted before "Empty trash" deleted everything (#901).

    Until this release, emptying the trash deleted a recording's audio only and
    kept its transcripts, rulings and voice samples hidden in the database.
    This deletes those rows too, the same way "Empty trash" now does. Each
    recording is its own transaction, so one still in use (reported) does not
    stop the rest. Exit 0 when every one finished, 1 when any was left, 2 on a
    settings error or a refused prompt."""
    from sqlalchemy.exc import SQLAlchemyError

    from voxint.db.session import build_session_factory
    from voxint.media.purge_data import (
        PurgeBlocked,
        delete_recording_data,
        stop_running_jobs,
        unfinished_purges,
    )

    engine, code = _engine_or_report()
    if engine is None:
        return code
    try:
        factory = build_session_factory(engine)
        with factory() as session:
            pending = unfinished_purges(session)
        if not pending:
            print("nothing to finish: every deleted recording is already fully deleted")
            return 0
        print(
            f"{len(pending)} deleted recording(s) still have transcripts, rulings or"
            " voice samples in the database."
        )
        print(
            "This deletes them for good. Backups you already made keep their copies;"
            " run `voxint backup` first if you may want them back."
        )
        if not args.yes:
            if not sys.stdin.isatty():
                print("error: no terminal to confirm in; pass --yes to go ahead")
                return 2
            if input("Delete them now? [y/N] ").strip().lower() not in {"y", "yes"}:
                print("nothing deleted")
                return 2
        left = 0
        for media_id in pending:
            with factory() as session:
                try:
                    # Its jobs first, so a dead worker's cannot block it.
                    stop_running_jobs(session, media_id)
                    session.commit()
                    delete_recording_data(session, media_id)
                    session.commit()
                except PurgeBlocked as exc:
                    session.rollback()
                    left += 1
                    print(f"{media_id}: left for now ({exc})")
                    continue
                except SQLAlchemyError as exc:
                    session.rollback()
                    left += 1
                    print(f"{media_id}: failed, nothing deleted ({type(exc).__name__})")
                    continue
            print(f"{media_id}: deleted")
        print(f"finished {len(pending) - left} of {len(pending)}")
        return 1 if left else 0
    finally:
        engine.dispose()


def _media_backfill_recorded_dates(args: argparse.Namespace) -> int:
    """Fill recording dates from source metadata for rows missing them."""
    from datetime import date

    from voxint.config import SettingsError, get_settings
    from voxint.db.session import build_session_factory
    from voxint.media.recorded_date import backfill_recorded_dates

    try:
        settings = get_settings()
    except SettingsError as exc:
        print(f"error: {exc}")
        return 2

    def _report(media_id: uuid.UUID, recorded: date) -> None:
        prefix = "would set " if args.dry_run else ""
        print(f"{media_id}: {prefix}{recorded.isoformat()}")

    engine, code = _engine_or_report()
    if engine is None:
        return code
    try:
        with build_session_factory(engine)() as session:
            result = backfill_recorded_dates(
                session, settings.media_root, ffprobe_bin=settings.ffprobe_bin,
                dry_run=args.dry_run, on_found=_report,
            )
    finally:
        engine.dispose()

    if not result.dated and not result.no_tag and not result.skipped_missing:
        print("nothing to backfill: every unpurged media row already has a recording date")
        return 0
    action = "would set" if args.dry_run else "set"
    suffix = " (dry run, nothing written)" if args.dry_run else ""
    print(f"{action} the recording date on {len(result.dated)} media row(s){suffix}")
    print(f"{result.no_tag} row(s) have no usable creation date tag (left empty)")
    if result.skipped_missing:
        print(
            f"skipped {len(result.skipped_missing)} row(s) whose bytes could not be"
            " read under MEDIA_ROOT (left NULL, retried on the next run):"
        )
        for source_path in result.skipped_missing:
            print(f"  - {source_path}")
    return 0


def _speakers_name(args: argparse.Namespace) -> int:
    """List voices or name one voice in a single transaction.

    Naming an auto-saved "Voice N" renames it in every recording it is linked
    to, so it needs ``--everywhere``. Without it the command prints what the
    rename would reach and refuses; ``--json`` prints that plan, or the outcome,
    as JSON. ``--everywhere`` never overrides the ambiguity refusal: a name
    that two voices share must be given as a label.
    """
    import json as _json

    from voxint.adjudication.naming import (
        NamingError,
        UndoWindows,
        list_voices,
        name_label,
        plan_naming,
        qualified_voice,
        refuse_ambiguous_name,
        resolve_voice,
    )
    from voxint.adjudication.resolver import label_states
    from voxint.adjudication.slots import ClaimUnavailableError, require_unclaimed
    from voxint.adjudication.voice_names import run_voice_names
    from voxint.config import SettingsError, get_settings
    from voxint.db.session import build_session_factory
    from voxint.speakers.matching import gates_from_settings

    # JSON mode first, so every failure below, the early ones too, is JSON.
    as_json = bool(getattr(args, "json", False))
    if (args.voice is None) != (args.name is None):
        _report_error(ValueError("provide both voice and name"), as_json=as_json)
        return 2
    try:
        settings = get_settings()
    except SettingsError as exc:
        _report_error(exc, as_json=as_json)
        return 2
    engine, code = _engine_or_report(as_json=as_json)
    if engine is None:
        return code
    try:
        factory = build_session_factory(engine)
        if args.voice is None:
            with factory.begin() as session:
                rows = list_voices(session, args.run_id)
            if as_json:
                print(_json.dumps([r.__dict__ for r in rows], indent=2))
                return 0
            table = [("Label", "Name", "Resolution", "Talk time")]
            # An auto-saved voice lists by this recording's "Voice N" and says
            # where it is saved (#880).
            table.extend(
                (
                    r.label,
                    f'{r.name}, saved as "{r.saved_as}"' if r.saved_as else r.name,
                    r.resolution,
                    r.talk_time,
                )
                for r in rows
            )
            widths = [max(len(row[i]) for row in table) for i in range(4)]
            for row in table:
                print("  ".join(
                    value.ljust(width) for value, width in zip(row, widths, strict=True)
                ).rstrip())
            return 0
        with factory() as session:
            try:
                require_unclaimed(session, args.run_id)
            except ClaimUnavailableError as exc:
                raise NamingError(str(exc)) from exc
            states = label_states(session, args.run_id)
            names = run_voice_names(session, args.run_id, states=states)
            state = resolve_voice(states, args.voice, names)
            # A name typed as a saved voice is listed, "(saved voice)" and all,
            # means that voice (#846): name the target its stored name.
            chosen = qualified_voice(states, args.name, names, target=state)
            new_name = chosen.speaker_name if chosen and chosen.speaker_name else args.name
            plan = plan_naming(session, args.run_id, state.label, new_name, existing="assign")
            refuse_ambiguous_name(
                session, states, state, plan,
                joined=chosen.speaker_id if chosen else None,
            )
            if plan.needs_confirmation and not args.everywhere:
                session.rollback()
                if as_json:
                    print(_json.dumps({"applied": False, "plan": plan.to_json()}, indent=2))
                else:
                    count = plan.reached_recordings
                    # An unnamed auto-saved voice is listed by its own label
                    # here (#880), so say where its stored name comes from.
                    saved_as = (
                        f' (saved as "{plan.old_name}" in the speakers list)'
                        if plan.shown_name
                        else ""
                    )
                    print(
                        f'"{plan.shown_name or plan.old_name}" is an auto-saved voice{saved_as}.'
                        f" Naming it renames it here and in {count} other"
                        f" recording{'s' if count != 1 else ''}"
                        " (in their transcripts and future exports):"
                    )
                    for other in plan.shown_others:
                        print(f"  - {other.title} ({other.run_id})")
                    # A reached recording in the trash is counted, never named (#935).
                    hidden = plan.hidden_recordings
                    if hidden:
                        print(f"  - and {hidden} in the trash or deleted")
                    print("add --everywhere to rename it")
                return 2
            outcome = name_label(
                session,
                args.run_id,
                state.label,
                new_name,
                operator=settings.voxint_user,
                user_id=None,
                idempotency_key=str(uuid.uuid4()),
                existing="assign",
                expected=plan.fingerprint,
                gates=gates_from_settings(settings),
                windows=UndoWindows(
                    grace_seconds=settings.UNDO_GRACE_SECONDS,
                    cross_recording_seconds=settings.UNDO_CROSS_RECORDING_GRACE_SECONDS,
                ),
                activity_enabled=settings.console_activity_enabled,
            )
            session.commit()
        if as_json:
            print(_json.dumps({
                "applied": True,
                "plan": outcome.plan.to_json(),
                "effects": list(outcome.effects),
                "eventId": str(outcome.event_id) if outcome.event_id else None,
                "undoExpiresAt": (
                    outcome.undo_expires_at.isoformat() if outcome.undo_expires_at else None
                ),
            }, indent=2))
            return 0
        closing = "a later ruling in the console supersedes this assignment"
        if outcome.renamed:
            closing += "; the rename stays"
        lines = [*outcome.effects, closing]
        if outcome.event_id is not None and outcome.undo_expires_at is not None:
            lines.append(
                f"to undo the rename until {outcome.undo_expires_at.isoformat(timespec='seconds')}:"
                f" voxint speakers undo-name {outcome.event_id}"
            )
        for line in lines:
            print(line.replace("\u2014", ";"))
        return 0
    except NamingError as exc:
        _report_error(exc, as_json=as_json)
        return 2
    except Exception as exc:
        _report_error(exc, as_json=as_json)
        return 1
    finally:
        engine.dispose()


def _report_error(exc: Exception, *, as_json: bool) -> None:
    """A refusal or failure, as JSON under ``--json`` so a script can parse it."""
    import json as _json

    message = str(exc).replace("\u2014", ";")
    if as_json:
        print(_json.dumps({"applied": False, "error": message}, indent=2))
    else:
        print(f"error: {message}")


def _speakers_undo_name(args: argparse.Namespace) -> int:
    """Undo one rename by its event id, within its undo window."""
    from voxint.adjudication.naming import NamingError, name_event, undo_naming
    from voxint.adjudication.slots import ClaimUnavailableError, require_unclaimed
    from voxint.adjudication.undo import UndoError
    from voxint.config import SettingsError, get_settings
    from voxint.db.session import build_session_factory

    try:
        settings = get_settings()
    except SettingsError as exc:
        print(f"error: {exc}")
        return 2
    engine, code = _engine_or_report()
    if engine is None:
        return code
    try:
        with build_session_factory(engine)() as session:
            event = name_event(session, args.event_id)
            if event.decision_id is not None and event.pipeline_run_id is not None:
                try:
                    require_unclaimed(session, event.pipeline_run_id)
                except ClaimUnavailableError as exc:
                    raise NamingError(str(exc)) from exc
            outcome = undo_naming(
                session,
                args.event_id,
                operator=settings.voxint_user,
                user_id=None,
                idempotency_key=f"undo-name:{args.event_id}",
                run_id=None,
                allow_decision=True,
            )
            session.commit()
        verb = "was already undone" if outcome.replay else "undone"
        print(
            f'rename {verb}: "{outcome.replaced_name}" is "{outcome.restored_name}" again'
        )
        if outcome.assets_restored or outcome.assets_regenerated:
            print(
                f"summaries and topic lists: {outcome.assets_restored} up to date again,"
                f" {outcome.assets_regenerated} made again since the rename (out of date now)"
            )
        return 0
    except (UndoError, NamingError) as exc:
        print(f"error: {exc}".replace("\u2014", ";"))
        return 2
    except Exception as exc:
        print(f"error: {exc}".replace("\u2014", ";"))
        return 1
    finally:
        engine.dispose()


def _speakers_propagate(args: argparse.Namespace) -> int:
    """Run one speaker propagation tick now, in the foreground (#935)."""
    import json as _json

    from voxint.config import SettingsError, get_settings
    from voxint.db.session import build_session_factory
    from voxint.speakers.matching import gates_from_settings
    from voxint.speakers.propagation import (
        PassRunning,
        claimed_stale_count,
        tick_from_settings,
        tick_summary,
    )

    try:
        settings = get_settings()
    except SettingsError as exc:
        print(f"error: {exc}")
        return 2
    engine, code = _engine_or_report()
    if engine is None:
        return code
    try:
        try:
            results = tick_from_settings(
                build_session_factory(engine), settings, raise_when_locked=True
            )
        except PassRunning:
            if args.json:
                print(_json.dumps({"running": True}))
            else:
                print("Another re-match pass is running; try again in a minute.")
            return 1
        summary = tick_summary(results)
        if args.json:
            print(_json.dumps({**summary, "runs": len(results)}))
        elif not results:
            claimed = 0
            if settings.voxint_multi_user:
                with build_session_factory(engine)() as session:
                    claimed = claimed_stale_count(session, gates_from_settings(settings))
            if claimed:
                print(
                    f"No eligible recordings right now; {claimed} are open in someone"
                    " else's editor."
                )
            else:
                print(
                    "nothing to re-match: no recording is waiting to be checked against"
                    " today's speakers"
                )
        else:
            print(
                f"checked {len(results)} recording(s): {summary['rematched']} re-matched,"
                f" {summary['labels']} voice(s) changed, {summary['skipped']} skipped,"
                f" {summary['retry']} to retry later, {summary['failed']} failed"
            )
        return 1 if summary["failed"] else 0
    finally:
        engine.dispose()


def _speakers_auto_enroll_backfill(args: argparse.Namespace) -> int:
    """Auto-enroll unresolved labels from completed pipeline runs (#280)."""
    from sqlalchemy import select

    from voxint.adjudication.resolver import _label_unresolved
    from voxint.config import SettingsError, get_settings
    from voxint.db.models import DiarizationTurn, PipelineRun, RunStatus
    from voxint.db.session import build_session_factory
    from voxint.speakers.auto_enroll import auto_enroll_run, auto_enroll_tombstone_exists
    from voxint.speakers.matching import gates_from_settings

    try:
        settings = get_settings()
    except SettingsError as exc:
        print(f"error: {exc}")
        return 2

    if not settings.auto_enroll:
        print("error: auto-enrollment is disabled (AUTO_ENROLL is off)")
        return 2
    if args.limit is not None and args.limit < 1:
        print("error: --limit must be at least 1")
        return 2

    engine, code = _engine_or_report()
    if engine is None:
        return code
    factory = build_session_factory(engine)
    try:
        query = (
            select(PipelineRun.id)
            .where(
                PipelineRun.status == RunStatus.COMPLETED.value,
                select(DiarizationTurn.id)
                .where(
                    DiarizationTurn.pipeline_run_id == PipelineRun.id,
                    _label_unresolved(PipelineRun.id, DiarizationTurn.label),
                    # An undone auto-save stays undone (issue #881): a run
                    # whose only open voices are these has nothing to do. Only
                    # a pre-filter; auto_enroll_run re-checks under its lock,
                    # against the cycle it reads there.
                    ~auto_enroll_tombstone_exists(
                        PipelineRun.id, DiarizationTurn.label, PipelineRun.processing_cycle
                    ),
                )
                .correlate(PipelineRun)
                .exists(),
            )
            .order_by(PipelineRun.id)
        )
        if args.run_id is not None:
            query = query.where(PipelineRun.id == args.run_id)
        if args.limit is not None:
            query = query.limit(args.limit)

        try:
            with factory() as session:
                run_ids = session.execute(query).scalars().all()
        except Exception:
            print("error: could not query runs needing auto-enrollment")
            return 1

        totals = {"created": 0, "matched": 0, "skipped": 0}
        failures = 0
        stale = 0
        gates = gates_from_settings(settings)
        for run_id in run_ids:
            with factory() as session:
                try:
                    result = auto_enroll_run(session, run_id, gates)
                    if args.dry_run:
                        session.rollback()
                    else:
                        session.commit()
                except Exception as exc:
                    session.rollback()
                    failures += 1
                    print(f"{run_id}: failed - {exc}")
                    continue
            if result.stale:
                stale += 1
                print(
                    f"{run_id}: left alone, it was restarted or is being processed again;"
                    " run the backfill again after it completes"
                )
                continue
            totals["created"] += result.created
            totals["matched"] += result.matched
            totals["skipped"] += result.skipped
            print(
                f"{run_id}: {result.created} created, {result.matched} matched, "
                f"{result.skipped} skipped"
            )

        print(
            f"summary: {len(run_ids)} run(s), {totals['created']} created, "
            f"{totals['matched']} matched, {totals['skipped']} skipped, "
            f"{failures} failed"
            + (f", {stale} left alone (restarted or processing)" if stale else "")
        )
        if args.dry_run:
            print("dry run: all changes rolled back")
        return 1 if failures else 0
    finally:
        engine.dispose()


def _speakers_reembed(args: argparse.Namespace) -> int:
    """Migrate turn vectors and their derived roster centroids in place."""
    from voxint.api.health_probe import probe_embedding_service
    from voxint.config import SettingsError, get_settings
    from voxint.db.session import build_session_factory
    from voxint.pipeline.stages.context import build_stage_context
    from voxint.speakers.reembed import (
        EmbeddingSpaceDriftError,
        build_plan,
        candidate_run_ids,
        discover_space_from_run,
        reembed_run,
        refresh_run_matches,
    )

    try:
        settings = get_settings()
    except SettingsError as exc:
        print(f"error: {exc}")
        return 2

    engine, code = _engine_or_report()
    if engine is None:
        return code
    factory = build_session_factory(engine)
    ctx = build_stage_context(settings)
    try:
        health = probe_embedding_service(settings)
        target_space = health.embedding_space if health.up else None
        with factory() as session:
            candidates = candidate_run_ids(session, args.run)
            if target_space is None:
                if not candidates:
                    print(
                        "error: the speaker embedding service did not report its embedding "
                        "space, and there is no completed run to work it out from"
                    )
                    return 2
                target_space = discover_space_from_run(
                    session, candidates[0], ctx.embedder, settings.media_root
                )
            plan = build_plan(session, target_space, args.run)

        print(f"target space: {plan.target_space}")
        print(
            f"summary: {len(plan.run_ids)} run(s), {plan.turn_count} turn(s), "
            f"{plan.enrollment_count} enrolment row(s) affected"
        )
        if plan.unmigratable_count:
            print(
                f"unmigratable: {plan.unmigratable_count} enrolment row(s) have no "
                "source pipeline run and will be left unchanged"
            )
        if args.dry_run:
            print("dry run: no changes written")
            return 0
        if not plan.run_ids:
            print("nothing to re-embed")
            return 0
        if not args.yes:
            try:
                confirmed = input("Proceed? [y/N] ").strip().lower() == "y"
            except EOFError:
                confirmed = False
            if not confirmed:
                print("aborted")
                return 1

        migrated_turns = 0
        migrated_enrollments = 0
        stale: list[uuid.UUID] = []
        failures = 0
        migrated_run_ids: list[uuid.UUID] = []
        for run_id in plan.run_ids:
            with factory() as session:
                try:
                    result = reembed_run(
                        session,
                        run_id,
                        plan.target_space,
                        ctx.embedder,
                        settings.media_root,
                        ctx.matching_gates,
                    )
                    session.commit()
                except EmbeddingSpaceDriftError as exc:
                    session.rollback()
                    print(f"error: embedding space changed during migration: {exc}")
                    print("stopped; run voxint speakers re-embed again to pick up the new space")
                    return 1
                except Exception as exc:
                    session.rollback()
                    failures += 1
                    print(f"{run_id}: failed - {exc}")
                    continue
            migrated_run_ids.append(run_id)
            migrated_turns += result.turns
            migrated_enrollments += result.enrollments
            stale.extend(result.stale_enrollment_ids)
            print(
                f"{run_id}: {result.turns} turn(s), {result.enrollments} enrolment row(s) updated"
            )
        for run_id in migrated_run_ids:
            with factory() as session:
                try:
                    refresh_run_matches(session, run_id, ctx.matching_gates)
                    session.commit()
                except Exception as exc:
                    session.rollback()
                    failures += 1
                    print(f"{run_id}: match refresh failed - {exc}")
        print(
            f"result: {migrated_turns} turn(s), {migrated_enrollments} enrolment "
            f"row(s) updated, {len(stale)} stale (manual attention), {failures} failed"
        )
        for row_id in stale:
            print(f"  stale enrolment: {row_id}")
        return 1 if failures else 0
    finally:
        engine.dispose()


def _format_skip(skip: "SkippedPair", speakers: dict[uuid.UUID, str]) -> str:
    """Format a skipped-pair reason for CLI display."""
    name_a = speakers.get(skip.pair.speaker_a_id, "<unknown>")
    name_b = speakers.get(skip.pair.speaker_b_id, "<unknown>")
    if skip.reason == "ambiguous_direction":
        return f"{name_a} / {name_b}: both named or both unnamed, so dedup can't tell which to keep"
    elif skip.reason == "overlaps_prior":
        return f"{name_a} / {name_b}: one of them is in a merge above; run dedup again after it"
    else:
        return f"{name_a} / {name_b}: {skip.reason}"


def _speakers_dedup(args: argparse.Namespace) -> int:
    """Report probable duplicate speakers and optionally merge safe pairs."""
    from sqlalchemy import func, select

    from voxint.adjudication.voice_names import unnamed_placeholder_ids
    from voxint.config import SettingsError, get_settings
    from voxint.db.models import Speaker, SpeakerEmbedding
    from voxint.db.session import build_session_factory
    from voxint.speakers.dedup import lock_merge_direction, plan_dedup_merges
    from voxint.speakers.matching import (
        DuplicatePair,
        find_possible_duplicates,
        gates_from_settings,
    )
    from voxint.speakers.roster import RosterError, lock_grounded_runs, merge_speakers

    if args.merge_threshold is not None and not args.merge:
        print("error: --merge-threshold requires --merge")
        return 2
    if args.yes and not args.merge:
        print("error: --yes requires --merge")
        return 2

    try:
        settings = get_settings()
    except SettingsError as exc:
        print(f"error: {exc}")
        return 2

    gates = gates_from_settings(settings)
    threshold = args.threshold if args.threshold is not None else gates.grounded_min_cosine
    if not 0.0 <= threshold <= 1.0:
        print("error: --threshold must be between 0 and 1")
        return 2

    merge_threshold: float | None = None
    if args.merge:
        merge_threshold = args.merge_threshold if args.merge_threshold is not None else 0.85
        if not 0.0 <= merge_threshold <= 1.0:
            print("error: --merge-threshold must be between 0 and 1")
            return 2
        if merge_threshold < threshold:
            print("error: --merge-threshold must be greater than or equal to --threshold")
            return 2

    engine, code = _engine_or_report()
    if engine is None:
        return code
    factory = build_session_factory(engine)
    try:
        with factory() as session:
            pairs: list[DuplicatePair] = find_possible_duplicates(session, threshold)
            if not pairs:
                print(f"no duplicate pairs found above threshold {threshold:.2f}")
                return 0

            speaker_ids = {
                speaker_id
                for pair in pairs
                for speaker_id in (pair.speaker_a_id, pair.speaker_b_id)
            }
            speakers = {
                speaker_id: display_name
                for speaker_id, display_name in session.execute(
                    select(Speaker.id, Speaker.display_name).where(Speaker.id.in_(speaker_ids))
                )
            }
            placeholder_ids = unnamed_placeholder_ids(session, speaker_ids)
            embedding_counts: dict[uuid.UUID, int] = {
                speaker_id: count
                for speaker_id, count in session.execute(
                    select(SpeakerEmbedding.speaker_id, func.count())
                    .where(SpeakerEmbedding.speaker_id.in_(speaker_ids))
                    .group_by(SpeakerEmbedding.speaker_id)
                )
            }

        def speaker_label(speaker_id: uuid.UUID) -> str:
            name = speakers.get(speaker_id) or "<unknown>"
            return f"{name} ({str(speaker_id)[:8]}...)"

        print(f"Duplicate pairs (threshold {threshold:.2f}):")
        print()
        print(f"  {'Similarity':<12}{'Speaker A':<39}{'Speaker B':<39}Embeddings")
        for pair in pairs:
            print(
                f"  {pair.similarity:<12.2f}"
                f"{speaker_label(pair.speaker_a_id):<39}"
                f"{speaker_label(pair.speaker_b_id):<39}"
                f"{embedding_counts.get(pair.speaker_a_id, 0)} / "
                f"{embedding_counts.get(pair.speaker_b_id, 0)}"
            )

        if not args.merge:
            print(f"{len(pairs)} duplicate pair(s) found")
            return 0

        assert merge_threshold is not None
        plan = plan_dedup_merges(pairs, placeholder_ids, merge_threshold)

        print()
        print(f"Merge plan (merge-threshold {merge_threshold:.2f}):")
        print()
        for merge in plan.merges:
            print(
                f"  {speaker_label(merge.source_id)} → {speaker_label(merge.target_id)}  "
                f"[{merge.pair.similarity:.2f}]"
            )
        if plan.skipped:
            print()
            print("Skipped:")
            for skip in plan.skipped:
                print(f"  {_format_skip(skip, speakers)}")
        if not plan.merges:
            print("no unambiguous merges planned")
            return 0

        if not args.yes:
            try:
                confirmed = (
                    input(f"Proceed with {len(plan.merges)} merge(s)? [y/N] ").strip().lower()
                    == "y"
                )
            except EOFError:
                confirmed = False
            if not confirmed:
                print("aborted")
                return 1

        results = []
        with factory() as session:
            # One transaction for the batch, in the lock order every writer
            # follows (#935): every source's grounded recordings first, then
            # every speaker the batch touches, sorted. Each merge is then
            # handed the runs already held, so none waits for a recording
            # while holding another merge's speakers.
            sources = [merge.source_id for merge in plan.merges]
            runs_locked = lock_grounded_runs(session, sources)
            participants = sorted(
                {*sources, *(merge.target_id for merge in plan.merges)}
            )
            session.execute(
                select(Speaker.id)
                .where(Speaker.id.in_(participants))
                .order_by(Speaker.id)
                .with_for_update()
            ).all()
            for merge in plan.merges:
                try:
                    # The plan's direction, checked again now the batch
                    # holds every speaker (the flag may have moved since).
                    lock_merge_direction(session, merge)
                    results.append(
                        merge_speakers(
                            session, merge.source_id, merge.target_id, runs_locked=runs_locked
                        )
                    )
                except RosterError as exc:
                    session.rollback()
                    print(f"error: conflict during merge: {exc}")
                    print("no merges were applied; rerun after resolving the conflict")
                    return 1
            session.commit()

        for result in results:
            status = "already merged" if result.already_merged else "merged"
            print(
                f"{status}: {speaker_label(result.source_id)} → "
                f"{speaker_label(result.target_id)} "
                f"({result.embeddings_moved} embedding(s), "
                f"{result.assignments_moved} assignment(s), "
                f"{result.aliases_collapsed} alias(es))"
            )
        return 0
    finally:
        engine.dispose()


def _speakers_reconcile(args: argparse.Namespace) -> int:
    """Re-derive proposals for runs matched against a cold roster."""
    from voxint.config import SettingsError, get_settings
    from voxint.db.session import build_session_factory
    from voxint.speakers.matching import gates_from_settings
    from voxint.speakers.reconcile import cold_start_affected_runs, reconcile_run

    try:
        settings = get_settings()
    except SettingsError as exc:
        print(f"error: {exc}")
        return 2

    gates = gates_from_settings(settings)
    engine, code = _engine_or_report()
    if engine is None:
        return code
    factory = build_session_factory(engine)
    try:
        with factory() as session:
            plan = cold_start_affected_runs(session, run_id=args.run)

        if not plan.affected_run_ids:
            print("no cold-start-affected runs found")
            return 0

        print(f"roster sizes: {plan.current_roster_sizes}")
        print(
            f"{len(plan.affected_run_ids)} run(s) matched against a smaller roster "
            f"(max deficit: {plan.max_deficit})"
        )

        if not args.yes and not args.dry_run:
            try:
                confirmed = (
                    input(f"Reconcile {len(plan.affected_run_ids)} run(s)? [y/N] ").strip().lower()
                    == "y"
                )
            except EOFError:
                confirmed = False
            if not confirmed:
                print("aborted")
                return 1

        failures = 0
        for run_id in plan.affected_run_ids:
            with factory() as session:
                try:
                    result = reconcile_run(session, run_id, gates)
                    if args.dry_run:
                        session.rollback()
                    else:
                        session.commit()
                except Exception as exc:
                    session.rollback()
                    failures += 1
                    print(f"{run_id}: failed - {exc}")
                    continue
            if result.unchanged:
                print(f"{run_id}: unchanged")
            else:
                print(
                    f"{run_id}: {result.added} added, {result.removed} removed, "
                    f"{result.changed} changed"
                )
        reconciled = len(plan.affected_run_ids) - failures
        if args.dry_run:
            print(f"dry run: {reconciled} run(s) would change, no writes applied")
        elif failures:
            print(f"result: {reconciled} reconciled, {failures} failed")
        else:
            print(f"result: {reconciled} run(s) reconciled")
        return 1 if failures else 0
    finally:
        engine.dispose()


def _serve(args: argparse.Namespace) -> int:
    """Run the review console. The bind host/port come from Settings, so the
    default-credentials-off-loopback refusal inspects the REAL bind address —
    containers set API_HOST=0.0.0.0 and must therefore set a password."""
    del args
    import uvicorn

    from voxint.config import get_settings

    settings = get_settings()  # validators run here, before any socket opens
    uvicorn.run("voxint.api.app:app", host=settings.api_host, port=settings.api_port)
    return 0


def _export(args: argparse.Namespace) -> int:
    """Write a run's transcript in a structured/subtitle format (or RTTM).

    Renders through the same ``voxint.export`` formatters the API export routes
    use, through the one ``voxint.export.service`` entry point, so a piped export
    and a downloaded file are byte-identical. RTTM reads diarization turns (raw
    labels); every other format reads the attributed transcript.
    """
    from voxint.adjudication.transcript import parse_transcript_text
    from voxint.app_settings import resolve_run_filler_list
    from voxint.config import SettingsError, get_settings
    from voxint.db.models import PipelineRun
    from voxint.db.session import build_session_factory
    from voxint.export import TranscriptFormat
    from voxint.export.filler_lists import FillerList, FillerListError
    from voxint.export.service import (
        WordMarkPlacementError,
        parse_fillers,
        parse_repeats,
        parse_style,
        render_run_rttm,
        render_run_transcript_report,
    )

    try:
        variant = parse_transcript_text(args.text)
        fmt = None if args.format == "rttm" else TranscriptFormat(args.format)
        style = parse_style(args.style, fmt)
        drop_fillers = parse_fillers("drop" if args.drop_fillers else None, fmt, style)
        drop_repeats = parse_repeats("drop" if args.drop_repeats else None, fmt, style)
    except ValueError as exc:
        print(f"error: {exc}")
        return 2

    # Refuse to clobber before touching the DB — a surprised operator keeps their
    # file (the write below re-checks atomically to close the check/write race).
    out_path = Path(args.output) if args.output else None
    if out_path is not None and out_path.exists() and not args.force:
        print(f"error: {out_path} exists (use --force to overwrite)")
        return 2

    engine, code = _engine_or_report()
    if engine is None:
        return code
    fillers: FillerList | None = None
    fillers_removed = omitted = kept = 0
    try:
        factory = build_session_factory(engine)
        with factory() as session:
            if session.get(PipelineRun, args.run_id) is None:
                print(f"error: no run {args.run_id}")
                return 2
            if fmt is None:
                output = render_run_rttm(session, args.run_id)
            else:
                fillers = (
                    resolve_run_filler_list(session, args.run_id, get_settings())
                    if drop_fillers else None
                )
                report = render_run_transcript_report(
                    session,
                    args.run_id,
                    fmt,
                    text=variant,
                    timestamps=args.timestamps,
                    style=style,
                    fillers=fillers,
                    drop_repeats=drop_repeats,
                )
                output = report.content
                fillers_removed = report.fillers_removed
                omitted, kept = report.omitted, report.kept
    except WordMarkPlacementError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except (SettingsError, FillerListError) as exc:
        print(f"error: {exc}")
        return 2
    finally:
        engine.dispose()

    # Write the formatter's exact UTF-8 bytes with LF — never a platform text
    # stream, whose newline translation would turn LF into CRLF on Windows and
    # break the byte-identity contract with the HTTP export routes (which always
    # emit LF). Both transports must produce the same file on every OS.
    if out_path is None:
        sys.stdout.buffer.write(output.encode("utf-8"))
        sys.stdout.buffer.flush()
    else:
        # Exclusive create rechecks the pre-DB clobber guard atomically.
        try:
            with open(out_path, "w" if args.force else "x", encoding="utf-8", newline="") as fh:
                fh.write(output)
        except FileExistsError:
            print(f"error: {out_path} exists (use --force to overwrite)")
            return 2
        print(f"wrote {out_path}", flush=True)
    if fillers is not None:
        extras = ""
        if fillers.extra_entries:
            extras += f", {len(fillers.extra_entries)} added"
        if fillers.effective_keeps:
            extras += f", {len(fillers.effective_keeps)} kept"
        operator_counts = ""
        if omitted:
            operator_counts += f"; words you left out: {omitted}"
        if kept:
            operator_counts += f"; fillers you kept: {kept}"
        count = fillers_removed
        words = f"Left out {count} filler word{'' if count == 1 else 's'}"
        note = fillers.no_preset_note
        if note is not None:
            kept_entries = (
                f" ({len(fillers.effective_keeps)} kept)" if fillers.effective_keeps else ""
            )
            print(f"{words}{kept_entries}{operator_counts}. {note}.", file=sys.stderr)
        else:
            print(
                f"{words} (preset {fillers.preset_version}{extras}){operator_counts}.",
                file=sys.stderr,
            )
    return 0


def _list(args: argparse.Namespace) -> int:
    """Browse the newest runs from the CLI (mirrors the /runs page's query)."""
    import json

    from voxint.api.runs_query import list_runs, parse_status_filter
    from voxint.config import SettingsError, get_settings
    from voxint.db.session import build_session_factory
    from voxint.speakers.matching import gates_from_settings

    try:
        status = parse_status_filter(args.status)
    except ValueError as exc:
        print(f"error: {exc}")
        return 2

    try:
        settings = get_settings()
    except SettingsError as exc:
        print(f"error: {exc}")  # credential-sanitized config error → exit 2
        return 2
    limit = args.limit if args.limit is not None else settings.runs_page_size
    if not 1 <= limit <= 500:
        print("error: --limit must be between 1 and 500")
        return 2

    engine, code = _engine_or_report()
    if engine is None:
        return code
    try:
        factory = build_session_factory(engine)
        with factory() as session:
            page = list_runs(
                session,
                status=status,
                review=None,
                cursor=None,
                page_size=limit,
                gates=gates_from_settings(settings),
            )
    finally:
        engine.dispose()

    if args.json:
        print(
            json.dumps(
                [
                    {
                        "run_id": str(item.run_id),
                        "status": item.status,
                        "source_path": item.source_path,
                        "created_at": item.created_at.isoformat(),
                        "unresolved_count": item.unresolved_count,
                        "label_count": item.label_count,
                        "claim_live": item.claim_live,
                        "claimed_by": item.claimed_by,
                    }
                    for item in page.items
                ],
                indent=2,
                ensure_ascii=False,  # keep Unicode source paths readable (matches to_json)
            )
        )
        return 0

    if not page.items:
        print("(no runs)")
        return 0
    for item in page.items:
        created = item.created_at.strftime("%Y-%m-%d %H:%M")
        print(
            f"{item.run_id}  {item.status:<10}  {created}"
            f"  {item.unresolved_count}/{item.label_count} unresolved  {item.source_path}"
        )
    return 0


def _fillers_show(args: argparse.Namespace) -> int:
    """Print the saved and effective filler lists and their sources."""
    from sqlalchemy.exc import SQLAlchemyError

    from voxint.app_settings import get_app_settings, resolve_effective_filler_list
    from voxint.config import SettingsError, get_settings
    from voxint.db.session import build_session_factory
    from voxint.export.filler_lists import ENGLISH, TIER_1, TIER_2, FillerListError

    try:
        settings = get_settings()
    except SettingsError as exc:
        print(f"error: {exc}")
        return 2
    engine, code = _engine_or_report()
    if engine is None:
        return code
    try:
        factory = build_session_factory(engine)
        with factory() as session:
            fillers = resolve_effective_filler_list(
                get_app_settings(session), settings, language=ENGLISH
            )
    except FillerListError as exc:
        print(f"error: {exc}")
        return 2
    except SQLAlchemyError:
        # DSN-free: a SQLAlchemy error can embed the connection string.
        print("error: database unavailable, cannot read the saved filler list")
        return 2
    finally:
        engine.dispose()

    print(f"preset: {fillers.preset_version}")
    print(f"tier 1 (preset): {', '.join(TIER_1)}")
    added = {entry.casefold() for entry in fillers.added}
    suggestions = ", ".join(entry + ("*" if entry.casefold() in added else "") for entry in TIER_2)
    print(f"tier 2 (suggestions, * = added): {suggestions}")
    for name, label, entries, source in (
        ("add", "added", fillers.added, fillers.add_source),
        ("keep", "kept", fillers.kept, fillers.keep_source),
    ):
        if source == "none":
            print(f"{label}: none")
        else:
            origin = "from settings" if source == "settings" else "from the environment"
            if name in fillers.env_overridden:
                origin += ", overriding the environment"
            print(f"{label} ({origin}): {', '.join(entries) or '(empty)'}")
    if fillers.kept_without_effect:
        print(f"kept with no effect: {', '.join(fillers.kept_without_effect)}")
    print(f"effective list: {', '.join((*fillers.words, *fillers.phrases)) or '(empty)'}")
    return 0


def _doctor(args: argparse.Namespace) -> int:
    """Preflight: check every dependency and report a single pass/fail verdict."""
    del args
    import httpx

    from voxint import diagnostics
    from voxint.config import SettingsError, get_settings

    try:
        settings = get_settings()
    except SettingsError as exc:
        print(f"error: {exc}")  # already sanitized of credentials by get_settings
        return 2

    # A bounded connect timeout so a firewalled DB fails fast (the command promises
    # a quick verdict); construction errors map to a sanitized exit 2.
    engine, code = _engine_or_report(connect_timeout=5)
    if engine is None:
        return code
    try:
        with httpx.Client(timeout=httpx.Timeout(settings.health_probe_timeout_seconds)) as client:
            results = diagnostics.run_diagnostics(settings, engine, http_client=client)
        results.append(diagnostics.check_filler_list(settings, engine))
    finally:
        engine.dispose()

    for result in results:
        if result.expected_stop:
            tag = "off "
        else:
            tag = "ok  " if result.ok else ("FAIL" if result.hard else "warn")
        print(f"[{tag}] {result.name}: {result.detail}")

    # Advisory hardware telemetry from the services' /healthz. Never gates the
    # verdict and never raises into the command: a probe failure just omits it.
    try:
        from voxint.api.resource_status import (
            collect_resource_status,
            format_resource_status_text,
        )

        with httpx.Client(timeout=httpx.Timeout(settings.health_probe_timeout_seconds)) as client:
            snapshot = collect_resource_status(settings, client=client, force=True)
        print()
        print(format_resource_status_text(snapshot))
    except Exception:
        # Telemetry is advisory; a probe failure must never fail doctor.
        pass

    # Plugin framework status (#137): active builtins + kill-switch state. Prints
    # nothing while the registry is empty, so doctor output is unchanged until a
    # plugin lands. A malformed builtin (which fails real startup) is surfaced
    # here rather than crashing the command.
    from voxint.plugins import PluginError, load_plugins
    from voxint.plugins.doctor import format_plugins_status

    plugins_ok = True
    plugins_warn = False
    try:
        registry = load_plugins(settings)
        plugins_status = format_plugins_status(registry)
        # format_plugins_status prints a [warn] line for unknown kill-switch ids.
        plugins_warn = bool(registry.unknown_disabled_ids)
    except PluginError as exc:
        print(f"\n[FAIL] plugins: {exc}")
        plugins_ok = False
    else:
        if plugins_status is not None:
            print()
            print(plugins_status)

    # A malformed builtin aborts real api/worker startup, so doctor must fail its
    # verdict too rather than reporting green while a plugin cannot load.
    code = diagnostics.exit_code(results)
    hard_dep_down = code != 0
    if not plugins_ok and code == 0:
        code = 1
    if not hard_dep_down and plugins_ok:
        # Only the hard checks gate this verdict, so name what is still flagged
        # rather than claim everything works.
        flagged = []
        if plugins_warn or any(
            not r.ok and not r.hard and not r.expected_stop for r in results
        ):
            flagged.append("warn")
        if any(r.expected_stop for r in results):
            flagged.append("off")
        verdict = "every required service is working"
        if flagged:
            verdict += f"; see the {' and '.join(flagged)} lines above"
    elif hard_dep_down and not plugins_ok:
        verdict = (
            "a required service is down and a plugin failed to load;"
            " see the FAIL lines above"
        )
    elif hard_dep_down:
        verdict = (
            "a required service is down; see the FAIL lines above."
            " Recordings can't be processed until it is fixed"
        )
    else:
        verdict = "a plugin failed to load, so Voxint won't start; see the FAIL line above"
    print(f"\ndoctor: {verdict}")
    return code


_BACKUP_LEAVES_OUT = (
    "Not in the backup: your recordings and the other files in your media folder,\n"
    "the files Voxint makes from them (such as voice sample clips), your .env file,\n"
    "cookie files and domain packs, the job queue, and the model files.\n"
    "Copy your media folder separately."
)


def _backup_settings() -> "tuple[Settings | None, str]":
    from voxint.api.settings_view import install_kind
    from voxint.config import SettingsError, get_settings

    try:
        settings = get_settings()
    except SettingsError as exc:
        print(f"error: {exc}", file=sys.stderr)  # already sanitized of credentials
        return None, "unknown"
    return settings, install_kind(settings)


def _backup(args: argparse.Namespace) -> int:
    """``voxint backup``: save the whole database to one file (#872)."""
    from voxint.backup.checks import human_bytes
    from voxint.backup.commands import DOCKER_BACKUPS
    from voxint.backup.errors import BackupError
    from voxint.backup.run import Reporter, create_backup, describe_result_counts

    settings, kind = _backup_settings()
    if settings is None:
        return 2
    output = args.output if args.output is not None else settings.media_root / "backups"
    from voxint.backup.run import sigterm_as_interrupt

    try:
        # SIGTERM (docker stop, launchd) unwinds like Ctrl-C, so the partial file
        # is deleted rather than left behind.
        with sigterm_as_interrupt():
            result = create_backup(
                database_url=settings.database_url, output_dir=output, reporter=Reporter()
            )
    except BackupError as exc:
        print(str(exc), file=sys.stderr)
        return exc.exit_code
    except KeyboardInterrupt:
        print("Stopped. No backup was saved.", file=sys.stderr)
        return 130
    print(f"Backup saved: {result.path} ({human_bytes(result.size)})")
    if kind == "docker" and str(result.path.parent) == DOCKER_BACKUPS:
        print("On this computer it is in the backups folder inside your media folder.")
    counts = describe_result_counts(result.manifest)
    print()
    print(
        f"It holds {counts},\nwith their transcripts, your edits and decisions, "
        "the voice library, and your settings."
    )
    print(_BACKUP_LEAVES_OUT)
    if result.left_out_schemas:
        print(
            "Also not in the backup: the database's other schemas "
            f"({', '.join(result.left_out_schemas)}), which Voxint does not use."
        )
    if result.left_out_extensions:
        print(
            "Also not in the backup: the Postgres extension(s) "
            f"{', '.join(result.left_out_extensions)}, which Voxint does not use. "
            "Anything that depends on them restores only into a database that has them."
        )
    print("The file includes any API keys saved in Settings, so keep it private.")
    return 0


def _restore(args: argparse.Namespace) -> int:
    """``voxint restore FILE [--replace]``: replace the database from a backup (#872)."""
    import voxint
    from voxint.backup import queue as backup_queue
    from voxint.backup.checks import find_alembic_root
    from voxint.backup.commands import commands_for
    from voxint.backup.errors import BackupError, Refused
    from voxint.backup.run import (
        Reporter,
        describe_result_counts,
        friendly_time,
        restore_backup,
        sigterm_as_interrupt,
    )

    settings, kind = _backup_settings()
    if settings is None:
        return 2
    reporter = Reporter()
    try:
        root = find_alembic_root([Path.cwd(), Path(voxint.__file__).resolve().parents[2]])

        def migrate() -> None:
            from alembic import command

            from voxint.backup.checks import alembic_config

            command.upgrade(alembic_config(root), "head")

        with sigterm_as_interrupt():
            result = restore_backup(
                database_url=settings.database_url,
                file=args.file,
                replace=args.replace,
                backups_dir=settings.media_root / "backups",
                media_root=settings.media_root,
                alembic_root=root,
                install_kind=kind,
                queue=backup_queue.CeleryQueue(),
                migrate=migrate,
                reporter=reporter,
            )
    except Refused as exc:
        message = str(exc)
        if "changed" not in message:
            message += "\nNothing was changed."
        print(message, file=sys.stderr)
        return exc.exit_code
    except BackupError as exc:
        print(str(exc), file=sys.stderr)
        return exc.exit_code
    except KeyboardInterrupt:
        print("Stopped. Nothing was changed.", file=sys.stderr)
        return 130
    for warning in result.warnings:
        reporter.stage(f"Note: {warning}")
    m = result.manifest
    print(
        f"Restore finished: {describe_result_counts(m)} from the backup made\n"
        f"{friendly_time(m.created_at)} by Voxint {m.voxint_version}."
    )
    if result.safety_backup is not None:
        print(
            f"The data that was here before is saved in {result.safety_backup}.\n"
            "Keep that file until you are sure the restore is right."
        )
    if result.report_complete and result.missing_recordings:
        print(
            f"{result.missing_recordings} of {result.recordings} recordings point to files "
            "that are not in your media folder yet.\nCopy your media folder from the old "
            "computer to bring them back."
        )
    if result.report_complete and result.voices_without_sample:
        n = result.voices_without_sample
        print(
            f"{n} {'voice has' if n == 1 else 'voices have'} no sample to play until the "
            "recordings they came from are back.\nThey still match new recordings."
        )
    if result.queue_cleared:
        print("Jobs that were waiting in this Voxint's queue were cleared.")
    print("Jobs that were waiting when the backup was made start again when Voxint starts.")
    print(f"Start Voxint again with:\n  {commands_for(kind).start}")
    return 0


def _stats(args: argparse.Namespace) -> int:
    """Aggregate, read-only system summary (run/stage health + throughput)."""
    import json
    from datetime import UTC, datetime

    from voxint.api.stats_query import (
        collect_stats,
        format_stats_text,
        parse_since,
        stats_to_json,
    )
    from voxint.db.session import build_session_factory

    now = datetime.now(UTC)
    try:
        since = parse_since(args.since, now=now)
    except ValueError as exc:
        print(f"error: {exc}")
        return 2

    engine, code = _engine_or_report()
    if engine is None:
        return code
    try:
        factory = build_session_factory(engine)
        with factory() as session:
            stats = collect_stats(session, since=since, now=now)
    finally:
        engine.dispose()

    # Advisory hardware telemetry from the services' /healthz, rendered from the
    # same snapshot the dashboard and /metrics use. A one-shot CLI, so force a
    # fresh probe; a probe failure omits the section rather than failing stats.
    snapshot = None
    try:
        import httpx

        from voxint.api.resource_status import collect_resource_status
        from voxint.config import get_settings

        with httpx.Client(
            timeout=httpx.Timeout(get_settings().health_probe_timeout_seconds)
        ) as client:
            snapshot = collect_resource_status(get_settings(), client=client, force=True)
    except Exception:
        snapshot = None

    if args.json:
        data = stats_to_json(stats)
        if snapshot is not None:
            from voxint.api.resource_status import resource_snapshot_to_json

            data["resources"] = resource_snapshot_to_json(snapshot)
        print(json.dumps(data, indent=2, ensure_ascii=False))
    else:
        sys.stdout.write(format_stats_text(stats))
        if snapshot is not None:
            from voxint.api.resource_status import format_resource_status_text

            print()
            print(format_resource_status_text(snapshot))
    return 0


def _enrich_names(args: argparse.Namespace) -> int:
    """Operator-triggered offline name-suggestion sweep (issue #38).

    Runs the ``names.offline`` producer for one run (or every completed run)
    and reports per-run outcomes. Batch mode isolates failures per run and
    exits 1 if any run failed; single-run mode maps a producer error to 2.
    """
    if (args.run_id is not None) == args.all_completed:
        print("error: provide exactly one of RUN_ID or --all-completed", file=sys.stderr)
        return 2

    engine, code = _engine_or_report()
    if engine is None:
        return code

    from sqlalchemy import func, select

    from voxint.app_settings import (
        get_app_settings,
        resolve_effective_enrichment_names_enabled,
        resolve_effective_enrichment_names_llm_enabled,
        resolve_effective_llm_enabled,
    )
    from voxint.config import get_settings
    from voxint.db.models import EnrichmentCandidate, PipelineRun, RunStatus
    from voxint.db.session import build_session_factory, session_scope
    from voxint.enrichment.producers.names import (
        NameProducerError,
        run_offline_name_producer,
    )

    settings = get_settings()
    factory = build_session_factory(engine)
    # Effective (row-over-env) gates resolved from the DB so a UI toggle governs
    # the CLI too (issue #74) — no silent env fallback (the DB is already required
    # for the sweep, so an unavailable DB fails honestly rather than bypassing a
    # UI-disabled capability).
    with session_scope(factory) as gate_session:
        gate_row = get_app_settings(gate_session)
        names_enabled = resolve_effective_enrichment_names_enabled(gate_row, settings)
        names_llm_enabled = resolve_effective_enrichment_names_llm_enabled(gate_row, settings)
        llm_enabled = resolve_effective_llm_enabled(gate_row, settings)
    if not names_enabled:
        # Field-style copy (not an env-var name): the gate is now the effective
        # row-over-env value, so a console disable can be the cause too (#74).
        print(
            "error: name enrichment is disabled"
            " (enrichment_names_enabled is off in the environment or in Settings)",
            file=sys.stderr,
        )
        return 2
    if args.llm and not (names_llm_enabled and llm_enabled):
        print(
            "error: the LLM name pass requires enrichment_names_llm_enabled and"
            " llm_enabled (in the environment or in Settings)",
            file=sys.stderr,
        )
        return 2

    try:
        if args.run_id is not None:
            run_ids = [args.run_id]
        else:
            with session_scope(factory) as session:
                run_ids = list(
                    session.execute(
                        select(PipelineRun.id)
                        .where(PipelineRun.status == RunStatus.COMPLETED.value)
                        .order_by(PipelineRun.created_at)
                    ).scalars()
                )
            if not run_ids:
                print("no completed runs")
                return 0

        from sqlalchemy.exc import SQLAlchemyError

        from voxint.enrichment.drafts import EnrichmentDraftError

        # Per-run failure isolation covers the families a single bad run can
        # raise (producer refusals, draft validation, per-run SQL errors) —
        # a programming error still propagates rather than being masked.
        per_run_errors = (NameProducerError, EnrichmentDraftError, SQLAlchemyError)

        failures = 0
        for run_id in run_ids:
            try:
                with session_scope(factory) as session:
                    producer_run = run_offline_name_producer(
                        session, run_id=run_id, settings=settings
                    )
                    count = session.execute(
                        select(func.count())
                        .select_from(EnrichmentCandidate)
                        .where(EnrichmentCandidate.producer_run_id == producer_run.id)
                    ).scalar_one()
                # Printed only after session_scope committed — a commit
                # failure must not leave a success line behind.
                print(
                    f"{run_id}: outcome={producer_run.outcome}"
                    f" generation={producer_run.generation} candidates={count}"
                )
                if args.llm:
                    # Separate session scope: an LLM failure must not roll
                    # back the already-successful offline sweep.
                    from voxint.enrichment.producers.names_llm import (
                        run_llm_name_producer,
                    )

                    with session_scope(factory) as session:
                        llm_run = run_llm_name_producer(session, run_id=run_id, settings=settings)
                        llm_count = session.execute(
                            select(func.count())
                            .select_from(EnrichmentCandidate)
                            .where(EnrichmentCandidate.producer_run_id == llm_run.id)
                        ).scalar_one()
                    print(
                        f"{run_id}: llm outcome={llm_run.outcome}"
                        f" generation={llm_run.generation} candidates={llm_count}"
                    )
            except per_run_errors as exc:
                failures += 1
                print(f"{run_id}: error: {exc}", file=sys.stderr)
        if failures:
            return 1 if args.all_completed else 2
        return 0
    finally:
        engine.dispose()


def _benchmark_run(args: argparse.Namespace) -> int:
    from voxint.benchmark.runner import run_benchmark, validate_timeout
    from voxint.config import SettingsError, get_settings

    timeout_err = validate_timeout(args.timeout)
    if timeout_err:
        print(f"error: {timeout_err}")
        return 2

    try:
        settings = get_settings()
    except SettingsError as exc:
        print(f"error: {exc}")
        return 2

    engine, code = _engine_or_report(connect_timeout=5)
    if engine is None:
        return code
    try:
        from voxint.db.session import build_session_factory

        factory = build_session_factory(engine)
        try:
            run_id, all_succeeded = run_benchmark(
                factory,
                settings.media_root.resolve(),
                tag=args.tag,
                timeout_per_file=args.timeout,
                quick=args.quick,
            )
        except KeyboardInterrupt:
            return 130
        print(run_id)
        return 0 if all_succeeded else 1
    finally:
        engine.dispose()


def _benchmark_list(args: argparse.Namespace) -> int:
    from sqlalchemy import select

    from voxint.db.models import BenchmarkRun

    if args.limit < 1 or args.limit > 500:
        print("error: --limit must be between 1 and 500")
        return 2

    engine, code = _engine_or_report()
    if engine is None:
        return code
    try:
        from voxint.db.session import build_session_factory

        factory = build_session_factory(engine)
        with factory() as session:
            runs = (
                session.execute(
                    select(BenchmarkRun).order_by(BenchmarkRun.created_at.desc()).limit(args.limit)
                )
                .scalars()
                .all()
            )

        if not runs:
            print("No benchmark runs found.")
            return 0

        print(f"{'TAG':<20} {'STATUS':<12} {'WER':>8} {'TIME':>8} {'FILES':>5} {'DATE':<20}")
        print("-" * 80)
        for run in runs:
            tag = (run.tag or "")[:20]
            wer_str = ""
            time_str = ""
            files_str = ""
            if run.summary:
                wer_val = run.summary.get("pooled_wer")
                if wer_val is not None:
                    wer_str = f"{wer_val:.1%}"
                time_val = run.summary.get("total_time_s")
                if time_val is not None:
                    time_str = f"{time_val:.0f}s"
                speech = run.summary.get("speech_file_count", 0)
                halluc = run.summary.get("hallucination_file_count", 0)
                files_str = str(speech + halluc)
            created = run.created_at.strftime("%Y-%m-%d %H:%M") if run.created_at else ""
            print(
                f"{tag:<20} {run.status:<12} {wer_str:>8} "
                f"{time_str:>8} {files_str:>5} {created:<20}"
            )
        return 0
    finally:
        engine.dispose()


def _benchmark_compare(args: argparse.Namespace) -> int:
    from sqlalchemy import select

    from voxint.db.models import BenchmarkItem, BenchmarkRun

    engine, code = _engine_or_report()
    if engine is None:
        return code
    try:
        from voxint.db.session import build_session_factory

        factory = build_session_factory(engine)
        with factory() as session:
            run1 = session.get(BenchmarkRun, args.run_id_1)
            run2 = session.get(BenchmarkRun, args.run_id_2)
            if run1 is None:
                print(f"error: run {args.run_id_1} not found")
                return 2
            if run2 is None:
                print(f"error: run {args.run_id_2} not found")
                return 2

            if run1.corpus_version != run2.corpus_version:
                print(
                    f"warning: different corpus versions "
                    f"({run1.corpus_version} vs {run2.corpus_version})",
                    file=sys.stderr,
                )
            if run1.protocol_hash != run2.protocol_hash:
                print(
                    f"warning: different scorer protocols "
                    f"({run1.protocol_hash} vs {run2.protocol_hash})",
                    file=sys.stderr,
                )

            items1 = {
                i.corpus_file_id: i
                for i in session.execute(
                    select(BenchmarkItem).where(BenchmarkItem.benchmark_run_id == run1.id)
                )
                .scalars()
                .all()
            }
            items2 = {
                i.corpus_file_id: i
                for i in session.execute(
                    select(BenchmarkItem).where(BenchmarkItem.benchmark_run_id == run2.id)
                )
                .scalars()
                .all()
            }

        tag1 = run1.tag or str(run1.id)[:8]
        tag2 = run2.tag or str(run2.id)[:8]

        print(f"Comparing: {tag1} vs {tag2}")
        print(f"{'FILE':<25} {'WER 1':>8} {'WER 2':>8} {'DELTA':>8}")
        print("-" * 55)

        all_ids = sorted(set(items1) | set(items2))
        for fid in all_ids:
            i1 = items1.get(fid)
            i2 = items2.get(fid)
            wer1 = ""
            wer2 = ""
            delta = ""
            w1_val = None
            w2_val = None
            if i1 and i1.wer_counts:
                ref = i1.wer_counts.get("reference_words", 0)
                if ref > 0:
                    errs = sum(
                        i1.wer_counts.get(k, 0)
                        for k in ("substitutions", "insertions", "deletions")
                    )
                    w1_val = errs / ref
                    wer1 = f"{w1_val:.1%}"
            if i2 and i2.wer_counts:
                ref = i2.wer_counts.get("reference_words", 0)
                if ref > 0:
                    errs = sum(
                        i2.wer_counts.get(k, 0)
                        for k in ("substitutions", "insertions", "deletions")
                    )
                    w2_val = errs / ref
                    wer2 = f"{w2_val:.1%}"
            if w1_val is not None and w2_val is not None:
                d = w2_val - w1_val
                sign = "+" if d > 0 else ""
                delta = f"{sign}{d:.1%}"
            print(f"{fid:<25} {wer1:>8} {wer2:>8} {delta:>8}")

        # Summary
        if run1.summary and run2.summary:
            s1 = run1.summary.get("pooled_wer", 0)
            s2 = run2.summary.get("pooled_wer", 0)
            d = s2 - s1
            sign = "+" if d > 0 else ""
            print("-" * 55)
            print(f"{'POOLED':<25} {s1:>7.1%} {s2:>7.1%} {sign}{d:>7.1%}")
            t1 = run1.summary.get("total_time_s", 0)
            t2 = run2.summary.get("total_time_s", 0)
            print(f"{'TIME':<25} {t1:>7.0f}s {t2:>7.0f}s")

        return 0
    finally:
        engine.dispose()


def _read_confirmed_password() -> str | None:
    """Read and confirm a password without exposing it in process arguments."""
    import getpass

    password = getpass.getpass("Password: ")
    confirmation = getpass.getpass("Confirm password: ")
    if password != confirmation:
        print("error: passwords do not match")
        return None
    return password


def _user_create(args: argparse.Namespace) -> int:
    from sqlalchemy.exc import IntegrityError, SQLAlchemyError

    from voxint.db.models import UserRole
    from voxint.db.session import build_session_factory, session_scope
    from voxint.users import create_user

    password = _read_confirmed_password()
    if password is None:
        return 1

    engine, code = _engine_or_report()
    if engine is None:
        return code
    factory = build_session_factory(engine)
    try:
        try:
            with session_scope(factory) as session:
                user = create_user(
                    session,
                    username=args.username,
                    password=password,
                    role=UserRole(args.role),
                )
                username, role = user.username, user.role
        except ValueError as exc:
            print(f"error: {exc}")
            return 1
        except IntegrityError:
            print(f"error: user {args.username!r} already exists")
            return 1
        except SQLAlchemyError:
            print("error: database operation failed")
            return 2
        print(f"created user {username} ({role})")
        return 0
    finally:
        engine.dispose()


def _user_list(args: argparse.Namespace) -> int:
    del args
    from sqlalchemy.exc import SQLAlchemyError

    from voxint.db.session import build_session_factory, session_scope
    from voxint.users import list_users

    engine, code = _engine_or_report()
    if engine is None:
        return code
    factory = build_session_factory(engine)
    try:
        try:
            with session_scope(factory) as session:
                users = list_users(session)
                rows = [
                    (
                        user.username,
                        user.role,
                        "yes" if user.disabled_at is not None else "no",
                        user.created_at.isoformat(),
                    )
                    for user in users
                ]
        except SQLAlchemyError:
            print("error: database operation failed")
            return 2

        table = [("USERNAME", "ROLE", "DISABLED", "CREATED_AT"), *rows]
        widths = [max(len(row[index]) for row in table) for index in range(4)]
        for row in table:
            print("  ".join(value.ljust(widths[index]) for index, value in enumerate(row)))
        return 0
    finally:
        engine.dispose()


def _user_delete(args: argparse.Namespace) -> int:
    from sqlalchemy import select
    from sqlalchemy.exc import SQLAlchemyError

    from voxint.db.models import User
    from voxint.db.session import build_session_factory, session_scope
    from voxint.users import set_disabled

    engine, code = _engine_or_report()
    if engine is None:
        return code
    factory = build_session_factory(engine)
    try:
        try:
            with session_scope(factory) as session:
                user = session.scalar(select(User).where(User.username == args.username))
                if user is None:
                    print(f"error: user {args.username!r} not found")
                    return 1
                set_disabled(session, user, disabled=True)
        except ValueError as exc:
            print(f"error: {exc}")
            return 1
        except SQLAlchemyError:
            print("error: database operation failed")
            return 2
        print(f"disabled user {args.username} and revoked all sessions")
        return 0
    finally:
        engine.dispose()


def _user_set_role(args: argparse.Namespace) -> int:
    from sqlalchemy import select
    from sqlalchemy.exc import SQLAlchemyError

    from voxint.db.models import User, UserRole
    from voxint.db.session import build_session_factory, session_scope
    from voxint.users import set_role

    engine, code = _engine_or_report()
    if engine is None:
        return code
    factory = build_session_factory(engine)
    try:
        try:
            with session_scope(factory) as session:
                user = session.scalar(select(User).where(User.username == args.username))
                if user is None:
                    print(f"error: user {args.username!r} not found")
                    return 1
                new_role = UserRole(args.role)
                set_role(session, user, new_role)
        except ValueError as exc:
            print(f"error: {exc}")
            return 1
        except SQLAlchemyError:
            print("error: database operation failed")
            return 2
        print(f"set user {args.username} role to {args.role}")
        return 0
    finally:
        engine.dispose()


def _user_set_password(args: argparse.Namespace) -> int:
    from sqlalchemy import select
    from sqlalchemy.exc import SQLAlchemyError

    from voxint.db.models import User
    from voxint.db.session import build_session_factory, session_scope
    from voxint.users import reset_password

    password = _read_confirmed_password()
    if password is None:
        return 1

    engine, code = _engine_or_report()
    if engine is None:
        return code
    factory = build_session_factory(engine)
    try:
        try:
            with session_scope(factory) as session:
                user = session.scalar(select(User).where(User.username == args.username))
                if user is None:
                    print(f"error: user {args.username!r} not found")
                    return 1
                reset_password(session, user, password)
        except ValueError as exc:
            print(f"error: {exc}")
            return 1
        except SQLAlchemyError:
            print("error: database operation failed")
            return 2
        print(f"updated password for user {args.username} and revoked all sessions")
        return 0
    finally:
        engine.dispose()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="voxint", description="Voxint audio pipeline")
    parser.add_argument("--version", action="version", version=f"voxint {__version__}")
    sub = parser.add_subparsers(dest="command")

    submit_p = sub.add_parser("submit", help="submit a media file (path relative to MEDIA_ROOT)")
    submit_p.add_argument("path")
    submit_p.add_argument(
        "--wait", action="store_true", help="after submitting, follow the run until it stops"
    )
    submit_p.add_argument(
        "--timeout",
        type=float,
        default=3600.0,
        help="--wait: give up after N seconds (default 3600)",
    )
    submit_p.add_argument(
        "--interval", type=float, default=2.0, help="--wait: poll every N seconds (default 2)"
    )
    submit_p.add_argument(
        "--max-speakers",
        type=_speaker_count,
        default=None,
        metavar="N",
        help="upper bound (1-20) on distinct speakers for diarization; the "
        "diarizer may still return fewer. Overrides DIARIZATION_MAX_SPEAKERS "
        "for this run",
    )
    submit_p.add_argument(
        "--num-speakers",
        type=_speaker_count,
        default=None,
        metavar="N",
        help="exact number of speakers (1-20) if you know it; pins diarization "
        "to that many. Takes precedence over --max-speakers",
    )
    submit_p.set_defaults(fn=_submit)

    status_p = sub.add_parser("status", help="show a run's status and each stage attempt")
    status_p.add_argument("run_id")
    status_p.set_defaults(fn=_status)

    watch_p = sub.add_parser("watch", help="follow a run until it stops advancing")
    watch_p.add_argument("run_id", type=uuid.UUID)
    watch_p.add_argument(
        "--timeout", type=float, default=3600.0, help="give up after N seconds (default 3600)"
    )
    watch_p.add_argument(
        "--interval", type=float, default=2.0, help="poll every N seconds (default 2)"
    )
    watch_p.set_defaults(fn=_watch)

    requeue_p = sub.add_parser("requeue", help="requeue a failed run at its failed stage")
    requeue_p.add_argument("run_id")
    requeue_p.set_defaults(fn=_requeue)

    restart_p = sub.add_parser(
        "restart",
        help="restart a completed, failed or cancelled run, optionally from a given stage",
    )
    restart_p.add_argument(
        "run_id", nargs="?", default=None, help="pipeline run UUID (single-run mode)"
    )
    restart_p.add_argument(
        "--status",
        action="append",
        dest="statuses",
        choices=["completed", "failed", "cancelled"],
        help="restart runs with this status (repeatable)",
    )
    restart_p.add_argument(
        "--all",
        action="store_true",
        dest="all_restartable",
        help="restart all completed/failed/cancelled runs",
    )
    restart_p.add_argument(
        "--since",
        default=None,
        help="only runs created on or after this date (YYYY-MM-DD, UTC)",
    )
    restart_p.add_argument(
        "--dry-run",
        action="store_true",
        help="show per-run restart impact without restarting",
    )
    restart_p.add_argument(
        "--from-stage",
        choices=["acquire", "prepare", "transcribe", "diarize_embed", "enhance_match", "finalize"],
        default=None,
        help="stage to restart from (default: full restart from acquire)",
    )
    restart_p.add_argument(
        "--acknowledge-label-risk",
        action="store_true",
        help=(
            "acknowledge clearing the run's rulings on whole voices and their voice"
            " samples (a restart from diarize_embed)"
        ),
    )
    restart_p.add_argument(
        "--acknowledge-void",
        action="store_true",
        help=(
            "acknowledge that a restart from acquire, prepare or transcribe clears"
            " every speaker choice in the run, unlinks suggestions from its lines and"
            " deletes voice samples taken from it"
        ),
    )
    restart_p.add_argument(
        "--acknowledge-editorial",
        action="store_true",
        help=(
            "acknowledge permanent loss of text corrections, verifications and clean-up"
            " marks, or (from diarize_embed or enhance_match) new clean-up text under"
            " reviewed lines"
        ),
    )
    restart_p.add_argument("--yes", "-y", action="store_true", help="skip the confirmation prompt")
    restart_p.set_defaults(fn=_restart)

    cancel_p = sub.add_parser(
        "cancel", help="cancel a live run (or all queued runs with --all-queued)"
    )
    cancel_p.add_argument("run_id", nargs="?", type=str, help="run UUID to cancel")
    cancel_p.add_argument("--all-queued", action="store_true", help="cancel every queued run")
    cancel_p.set_defaults(fn=_cancel)

    pause_p = sub.add_parser("pause", help="pause a live run at its next stage boundary")
    pause_p.add_argument("run_id", type=uuid.UUID, help="run UUID to pause")
    pause_p.set_defaults(fn=_pause)

    resume_p = sub.add_parser("resume", help="resume a paused run")
    resume_p.add_argument("run_id", type=uuid.UUID, help="run UUID to resume")
    resume_p.set_defaults(fn=_resume)

    queue_p = sub.add_parser("queue", help="global queue controls")
    queue_sub = queue_p.add_subparsers(dest="queue_command", required=True)
    qpause_p = queue_sub.add_parser("pause", help="pause the global processing queue")
    qpause_p.set_defaults(fn=_queue_pause)
    qresume_p = queue_sub.add_parser("resume", help="resume the global processing queue")
    qresume_p.set_defaults(fn=_queue_resume)

    gpu_phase_p = sub.add_parser(
        "gpu-phase", help="shared-GPU controls (GPU_PHASE_ENABLED; see docs/gpu-sharing.md)"
    )
    gpu_phase_sub = gpu_phase_p.add_subparsers(dest="gpu_phase_command", required=True)
    gstatus_p = gpu_phase_sub.add_parser(
        "status", help="show the GPU phase, lease, last error and waiting work"
    )
    gstatus_p.set_defaults(fn=_gpu_phase_status)
    gaudio_p = gpu_phase_sub.add_parser(
        "audio-now", help="switch the GPU to audio work on the next tick"
    )
    gaudio_p.set_defaults(fn=_gpu_phase_audio_now)
    grelease_p = gpu_phase_sub.add_parser(
        "release", help="hand the GPU back to the other service, or retry after an error"
    )
    grelease_p.set_defaults(fn=_gpu_phase_release)

    fetch_p = sub.add_parser(
        "fetch", help="download a recording from a URL (with yt-dlp) and process it"
    )
    fetch_p.add_argument(
        "url",
        nargs="?",
        help="URL to fetch; omit to read one line from stdin (keeps a signed "
        "URL out of argv and shell history)",
    )
    fetch_p.set_defaults(fn=_fetch)

    export_p = sub.add_parser("export", help="export a run's transcript (txt/md/srt/vtt/json/rttm)")
    export_p.add_argument("run_id", type=uuid.UUID)
    export_p.add_argument(
        "--format",
        choices=["txt", "md", "srt", "vtt", "json", "rttm"],
        default="txt",
        help="output format (default: txt)",
    )
    export_p.add_argument(
        "--style",
        choices=["turns", "blocks", "reading", "clock"],
        help=(
            "Layout. md: turns (default) or blocks; blocks uses a speaker"
            " heading over a blockquote per segment run, turns assigns"
            " speakers word by word and writes paragraphs with start clocks."
            " txt: turns (the same paragraphs, no header or Markdown emphasis),"
            " reading (the recording's name on the first line, then untimed"
            " turns) or clock (one line per segment with its m:ss start time)."
            " reading and clock fix their own timing and ignore --no-timestamps."
            " Without --style, txt keeps the start and end seconds per segment"
        ),
    )
    export_p.add_argument(
        "--drop-fillers",
        action="store_true",
        help="remove standalone um/uh and friends from md turns or txt --style turns/reading",
    )
    export_p.add_argument(
        "--drop-repeats",
        action="store_true",
        help=(
            "remove an immediately repeated word or word pair such as 'the the' from the"
            " md turns or txt --style turns/reading export"
        ),
    )
    export_p.add_argument(
        "--text",
        choices=["corrected", "enhanced", "raw"],
        help=(
            "which transcript text to render (default: corrected, your text edits"
            " applied over the enhanced or raw text; 'enhanced' is the pipeline"
            " text without your edits; 'raw' is the original speech-recognition"
            " output; ignored for rttm)"
        ),
    )
    export_p.add_argument(
        "--no-timestamps",
        dest="timestamps",
        action="store_false",
        default=True,
        help=(
            "omit timestamps (txt bracket column / md time range; ignored for other"
            " formats and for txt --style reading/clock)"
        ),
    )
    export_p.add_argument("-o", "--output", help="write to PATH instead of stdout")
    export_p.add_argument(
        "--force", action="store_true", help="overwrite an existing --output file"
    )
    export_p.set_defaults(fn=_export)

    list_p = sub.add_parser("list", help="list the most recent runs, newest first")
    list_p.add_argument("--status", help="filter by run status (e.g. completed, failed)")
    list_p.add_argument("--limit", type=int, help="max rows (1..500, default runs_page_size)")
    list_p.add_argument("--json", action="store_true", help="emit a JSON array instead of a table")
    list_p.set_defaults(fn=_list)

    fillers_p = sub.add_parser("fillers", help="inspect filler word lists")
    fillers_sub = fillers_p.add_subparsers(dest="fillers_command", required=True)
    fillers_show_p = fillers_sub.add_parser("show", help="show the effective filler list")
    fillers_show_p.set_defaults(fn=_fillers_show)

    backup_p = sub.add_parser(
        "backup",
        help="save the whole database (transcripts, decisions, voices, settings) to one file",
        description=(
            "Save everything Voxint keeps in its database to one .tar file, without "
            "stopping Voxint. Recordings are not included: copy your media folder "
            "separately. The file holds any API keys saved in Settings."
        ),
    )
    backup_p.add_argument(
        "--output",
        type=Path,
        default=None,
        help="folder to save into (default: the backups folder inside MEDIA_ROOT)",
    )
    backup_p.set_defaults(fn=_backup)
    restore_p = sub.add_parser(
        "restore",
        help="replace the database with a backup made by `voxint backup`",
        description=(
            "Restore a backup made by `voxint backup`. Stop Voxint first. Every check "
            "runs before anything changes, and the restore is all or nothing. Only "
            "restore backup files you made or trust: a backup file can run commands "
            "on the database server."
        ),
    )
    restore_p.add_argument("file", type=Path, help="the backup .tar file")
    restore_p.add_argument(
        "--replace",
        action="store_true",
        help="allow replacing a database that already holds data (a safety backup is made first)",
    )
    restore_p.set_defaults(fn=_restore)

    doctor_p = sub.add_parser(
        "doctor", help="check every service Voxint depends on and report any problems"
    )
    doctor_p.set_defaults(fn=_doctor)

    stats_p = sub.add_parser("stats", help="aggregate system health, throughput, and durations")
    stats_p.add_argument(
        "--since",
        default="24h",
        help="throughput window: '<n>h', '<n>d', or an ISO-8601 datetime (default: 24h)",
    )
    stats_p.add_argument("--json", action="store_true", help="emit a JSON object instead of text")
    stats_p.set_defaults(fn=_stats)

    serve_p = sub.add_parser(
        "serve", help="run the review console and API (address from API_HOST and API_PORT)"
    )
    serve_p.set_defaults(fn=_serve)

    enrich_p = sub.add_parser(
        "enrich", help="suggest speaker names, summaries and topics as drafts to review"
    )
    enrich_sub = enrich_p.add_subparsers(dest="enrich_command", required=True)
    names_p = enrich_sub.add_parser(
        "names",
        help="suggest speaker names from a run's stored metadata and transcript",
    )
    names_p.add_argument(
        "run_id", nargs="?", type=uuid.UUID, help="run to sweep (omit with --all-completed)"
    )
    names_p.add_argument(
        "--all-completed",
        action="store_true",
        help="sweep every completed run (per-run failures reported, exit 1 if any)",
    )
    names_p.add_argument(
        "--llm",
        action="store_true",
        help="also run the additive LLM name pass (requires"
        " ENRICHMENT_NAMES_LLM_ENABLED and LLM_ENABLED; uses the env LLM config)",
    )
    names_p.set_defaults(fn=_enrich_names)
    assets_p = enrich_sub.add_parser(
        "assets",
        help="generate a run's summary, topics and entity mentions"
        " (requires ENRICHMENT_RUN_ASSETS_ENABLED and LLM_ENABLED)",
    )
    assets_p.add_argument("run_id", type=uuid.UUID, help="pipeline run UUID")
    assets_p.add_argument(
        "--kind",
        action="append",
        choices=["summary", "topics", "entity_mentions"],
        help="asset kind to generate (repeatable; default: all three)",
    )
    assets_p.set_defaults(fn=_enrich_assets)

    embed_p = sub.add_parser(
        "embed",
        help="build or refresh the transcript index behind semantic search",
    )
    embed_sub = embed_p.add_subparsers(dest="embed_command", required=True)
    backfill_p = embed_sub.add_parser(
        "backfill",
        help="index completed runs for semantic search (stale-only by default;"
        " --force reindexes all)",
    )
    backfill_p.add_argument(
        "run_id",
        nargs="?",
        type=uuid.UUID,
        help="a single run to (re)index (omit to sweep every stale run)",
    )
    backfill_p.add_argument(
        "--force",
        action="store_true",
        help="reindex every completed run, not just the stale ones",
    )
    backfill_p.set_defaults(fn=_embed_backfill)

    research_p = sub.add_parser(
        "research",
        help="controlled web search and page reading (requires VOXINT_WEB_RESEARCH=true)",
    )
    research_sub = research_p.add_subparsers(dest="research_command", required=True)
    rsearch_p = research_sub.add_parser(
        "search", help="query the configured search provider (normalized results)"
    )
    rsearch_p.add_argument("query", help="search query (bounded; never logged)")
    rsearch_p.set_defaults(fn=_research_search)
    rread_p = research_sub.add_parser(
        "read", help="fetch one page as extracted text under the egress policy"
    )
    rread_p.add_argument(
        "url",
        nargs="?",
        default=None,
        help="absolute http(s) URL (public hosts only); omit to read one"
        " line from stdin (keeps a signed URL out of ps/shell history)",
    )
    rread_p.set_defaults(fn=_research_read)
    rspeaker_p = research_sub.add_parser(
        "speaker",
        help="run one budgeted research job for a speaker and record drafts"
        " (requires ENRICHMENT_WEB_RESEARCH_ENABLED and LLM_ENABLED)",
    )
    rspeaker_p.add_argument("speaker_id", help="roster speaker UUID")
    rspeaker_p.add_argument(
        "--note",
        default=None,
        help="optional bounded note handed to the researcher as seed context",
    )
    rspeaker_p.set_defaults(fn=_research_speaker)

    media_p = sub.add_parser("media", help="recording maintenance")
    media_sub = media_p.add_subparsers(dest="media_command", required=True)
    media_bf_p = media_sub.add_parser(
        "backfill-hashes",
        help="store a sha256 checksum for each recording that lacks one (safe to rerun)",
    )
    media_bf_p.set_defaults(fn=_media_backfill_hashes)
    media_dates_p = media_sub.add_parser(
        "backfill-recorded-dates",
        help=(
            "fill in missing recording dates from each file's creation date tag"
        ),
    )
    media_dates_p.add_argument(
        "--dry-run", action="store_true", help="show the dates without saving them"
    )
    media_dates_p.set_defaults(fn=_media_backfill_recorded_dates)
    media_finish_p = media_sub.add_parser(
        "finish-purges",
        help=(
            "delete the transcripts and other data still kept for recordings deleted"
            " from the trash when that removed the audio only (asks first)"
        ),
    )
    media_finish_p.add_argument("--yes", action="store_true", help="skip the prompt")
    media_finish_p.set_defaults(fn=_media_finish_purges)
    speakers_p = sub.add_parser("speakers", help="speaker roster maintenance")
    speakers_sub = speakers_p.add_subparsers(dest="speakers_command", required=True)
    name_p = speakers_sub.add_parser(
        "name",
        help="list a completed run's voices, or name one of them",
        description=(
            "With a run id alone, list each voice with its current name, how it was"
            " decided and its talk time. With a voice and a name, assign, rename or"
            " enroll through the same naming path the console uses. Naming an"
            " auto-saved \"Voice N\" renames it in every recording it is linked to:"
            " without --everywhere the command lists those recordings and changes"
            " nothing. A name two voices share is refused; give the label instead."
            " Refuses while anyone holds a review claim on the run."
        ),
    )
    name_p.add_argument("run_id", type=uuid.UUID)
    name_p.add_argument(
        "voice", nargs="?", help="a label (SPEAKER_01) or a name no other voice shares"
    )
    name_p.add_argument("name", nargs="?", help="the name to give the voice")
    name_p.add_argument(
        "--everywhere",
        action="store_true",
        help="confirm renaming an auto-saved voice in every recording it is linked to",
    )
    name_p.add_argument(
        "--json", action="store_true", help="print the voices, the plan or the outcome as JSON"
    )
    name_p.set_defaults(fn=_speakers_name)
    undo_name_p = speakers_sub.add_parser(
        "undo-name",
        help="undo a rename made by `speakers name`, within its undo window",
        description=(
            "Put a renamed voice's old name back and withdraw the assignment made"
            " with it. Refused once the window has passed, or when the name was"
            " changed or used since; rename the speaker again instead."
        ),
    )
    undo_name_p.add_argument("event_id", type=uuid.UUID, help="the id the rename printed")
    undo_name_p.set_defaults(fn=_speakers_undo_name)
    propagate_p = speakers_sub.add_parser(
        "propagate",
        help="re-match recordings against today's speakers now",
        description=(
            "Run one pass of speaker propagation in the foreground, the same pass"
            " the worker runs every minute: recordings not yet checked against"
            " today's speakers are matched again, at most 50 per pass, and a voice"
            " someone ruled is never changed. Prints what the pass did. Exits 1 if"
            " a recording failed, or without doing anything if another pass is"
            " running."
        ),
    )
    propagate_p.add_argument(
        "--once",
        action="store_true",
        required=True,
        help="run a single pass (the only mode)",
    )
    propagate_p.add_argument("--json", action="store_true", help="print the counts as JSON")
    propagate_p.set_defaults(fn=_speakers_propagate)
    backfill_ae_p = speakers_sub.add_parser(
        "auto-enroll-backfill",
        help="auto-enroll unmatched voices on completed runs",
    )
    backfill_ae_p.add_argument(
        "--dry-run",
        action="store_true",
        help="report changes without writing them",
    )
    backfill_ae_p.add_argument(
        "--run-id",
        type=uuid.UUID,
        help="process only this pipeline run UUID",
    )
    backfill_ae_p.add_argument(
        "--limit",
        type=int,
        help="process at most N runs",
    )
    backfill_ae_p.set_defaults(fn=_speakers_auto_enroll_backfill)
    reembed_p = speakers_sub.add_parser(
        "re-embed",
        help="migrate stored voice vectors to the embedder's current space",
    )
    reembed_p.add_argument(
        "--run",
        type=uuid.UUID,
        help="process only this pipeline run UUID",
    )
    reembed_p.add_argument(
        "--dry-run",
        action="store_true",
        help="report stale rows without writing them",
    )
    reembed_p.add_argument(
        "--yes",
        action="store_true",
        help="skip the interactive confirmation",
    )
    reembed_p.set_defaults(fn=_speakers_reembed)
    dedup_p = speakers_sub.add_parser(
        "dedup",
        help="find and optionally merge probable duplicate speakers",
    )
    dedup_p.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="detection threshold (default: configured grounded_min_cosine)",
    )
    dedup_p.add_argument(
        "--merge",
        action="store_true",
        help="merge safe duplicate pairs (default: report only)",
    )
    dedup_p.add_argument(
        "--merge-threshold",
        type=float,
        default=None,
        help="auto-merge floor (default: 0.85)",
    )
    dedup_p.add_argument(
        "--yes",
        action="store_true",
        help="skip the interactive confirmation in merge mode",
    )
    dedup_p.set_defaults(fn=_speakers_dedup)
    reconcile_p = speakers_sub.add_parser(
        "reconcile",
        help="redo speaker match suggestions for runs matched while the speaker list was smaller",
    )
    reconcile_p.add_argument(
        "--run",
        type=uuid.UUID,
        help="process only this pipeline run UUID (discovery filter)",
    )
    reconcile_p.add_argument(
        "--dry-run",
        action="store_true",
        help="report affected runs without writing changes",
    )
    reconcile_p.add_argument(
        "--yes",
        action="store_true",
        help="skip the interactive confirmation",
    )
    reconcile_p.set_defaults(fn=_speakers_reconcile)
    tutorial_p = sub.add_parser("tutorial", help="bundled guided-tutorial fixtures")
    tutorial_sub = tutorial_p.add_subparsers(dest="tutorial_command", required=True)
    seed_p = tutorial_sub.add_parser(
        "seed", help="create the bundled 3-speaker tutorial run (safe to rerun)"
    )
    seed_p.set_defaults(fn=_tutorial_seed)
    devenv_p = sub.add_parser("dev-env", help="development environment bundle tools")
    devenv_sub = devenv_p.add_subparsers(dest="devenv_command", required=True)
    apply_p = devenv_sub.add_parser("apply", help="seed DB from a dev-env bundle")
    apply_p.add_argument("--bundle", required=True, type=Path, help="path to the bundle directory")
    apply_p.add_argument(
        "--profile",
        default="all",
        choices=["smoke", "realistic", "all"],
        help="which media profile to register",
    )
    apply_p.add_argument(
        "--dry-run", action="store_true", help="show what would be created without writing"
    )
    apply_p.set_defaults(fn=_devenv_apply)
    verify_p = devenv_sub.add_parser("verify", help="check bundle integrity")
    verify_p.add_argument("--bundle", required=True, type=Path, help="path to the bundle directory")
    verify_p.set_defaults(fn=_devenv_verify)

    bench_p = sub.add_parser("benchmark", help="run/compare pipeline benchmarks")
    bench_sub = bench_p.add_subparsers(dest="benchmark_command", required=True)
    bench_run_p = bench_sub.add_parser("run", help="run the benchmark corpus through the pipeline")
    bench_run_p.add_argument(
        "--quick", action="store_true", help="speech files only (skip synthetics)"
    )
    bench_run_p.add_argument("--tag", help="label for this run (max 60 chars)")
    bench_run_p.add_argument(
        "--timeout", type=float, default=300.0, help="per-file timeout in seconds (default 300)"
    )
    bench_run_p.set_defaults(fn=_benchmark_run)
    bench_list_p = bench_sub.add_parser("list", help="list recent benchmark runs")
    bench_list_p.add_argument("--limit", type=int, default=10, help="max rows (default 10)")
    bench_list_p.set_defaults(fn=_benchmark_list)
    bench_cmp_p = bench_sub.add_parser("compare", help="compare two benchmark runs side by side")
    bench_cmp_p.add_argument("run_id_1", type=uuid.UUID, help="first run UUID")
    bench_cmp_p.add_argument("run_id_2", type=uuid.UUID, help="second run UUID")
    bench_cmp_p.set_defaults(fn=_benchmark_compare)

    # File-based scoring harness: no settings, no DB, no worker (docs/harness.md).
    from voxint.harness import score_cli

    score_cli.register(sub)

    # Plugin subcommands (issue #138): each active plugin registers its own
    # `voxint <cmd>` group after the core subparsers. Empty registry ⇒ no plugins
    # ⇒ no extra commands, an unchanged parser.
    #
    # Enumerate the builtins WITHOUT forcing full Settings validation. build_parser
    # runs for every invocation — including `--help`, `--version`, and the
    # settings-free `score` command above — which must work even under an invalid
    # deployment configuration (each plugin subcommand validates settings in its
    # own handler when it actually runs). So honor the kill switch from settings
    # when they load, and fall back to the environment directly when they do not,
    # rather than letting a bad config break the parser itself.
    import os

    from voxint.config import SettingsError, get_settings
    from voxint.plugins import BUILTIN, load_registry, parse_disabled_ids

    try:
        disabled = parse_disabled_ids(get_settings().voxint_plugins_disabled)
    except SettingsError:
        disabled = parse_disabled_ids(os.environ.get("VOXINT_PLUGINS_DISABLED", ""))
    for plugin in load_registry(BUILTIN, disabled_ids=disabled).plugins:
        plugin.add_cli_commands(sub)

    user_p = sub.add_parser("user", help="user account management (multi-user mode)")
    user_sub = user_p.add_subparsers(dest="user_command", required=True)
    create_user_p = user_sub.add_parser("create", help="create a new user account")
    create_user_p.add_argument("username")
    create_user_p.add_argument(
        "--role",
        choices=["admin", "reviewer", "viewer"],
        default="reviewer",
    )
    create_user_p.set_defaults(fn=_user_create)
    list_users_p = user_sub.add_parser("list", help="list user accounts")
    list_users_p.set_defaults(fn=_user_list)
    delete_user_p = user_sub.add_parser("delete", help="disable a user account")
    delete_user_p.add_argument("username")
    delete_user_p.set_defaults(fn=_user_delete)
    set_role_p = user_sub.add_parser("set-role", help="change a user's role")
    set_role_p.add_argument("username")
    set_role_p.add_argument("role", choices=["admin", "reviewer", "viewer"])
    set_role_p.set_defaults(fn=_user_set_role)
    set_password_p = user_sub.add_parser("set-password", help="change a user's password")
    set_password_p.add_argument("username")
    set_password_p.set_defaults(fn=_user_set_password)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not hasattr(args, "fn"):
        parser.print_help()
        return 0
    result: int = args.fn(args)
    return result


if __name__ == "__main__":
    raise SystemExit(main())
