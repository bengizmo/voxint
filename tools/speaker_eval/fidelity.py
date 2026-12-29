"""Fidelity gate: the replay must reproduce the real database path exactly.

Seeds each cached run into a disposable Postgres as a completed pipeline run
with its diarization turns, then runs what the pipeline runs, in processing
order: ``evaluate_run`` with ``replace_run_proposals`` and
``replace_run_match_candidates`` (the ``enhance_match`` stage), commit, then
``auto_enroll_run`` (the post-finalize side effect), commit. Each label's
``label_states`` resolution and speaker, with speakers numbered by first
appearance, must equal the replay's tuple for that label. Any difference fails
the gate; replay numbers are not to be trusted until it passes.

The database named in the URL is dropped and re-created, and dropped again at
the end. To keep that from ever reaching operator data, the URL must name a
database containing "test" and an explicit port other than 5432.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL, make_url
from sqlalchemy.orm import Session, sessionmaker
from tools.speaker_eval.data import RunRecord
from tools.speaker_eval.replay import OutcomeTuple, canonical_outcomes, replay, replay_outcomes

from voxint.speakers.matching import MatchingGates

REPO_ROOT = Path(__file__).resolve().parents[2]
LIVE_POSTGRES_PORT = 5432
OVERRIDING_QUERY_KEYS = frozenset({"dbname", "database", "port", "host", "hostaddr", "service"})


class UnsafeDatabaseError(ValueError):
    """The URL could point at a database that is not disposable."""


def check_disposable_url(raw: str) -> URL:
    """Refuse any URL that is not clearly a throwaway test database."""
    url = make_url(raw)
    # libpq query parameters override the netloc (``?dbname=voxint&port=5432``
    # would connect to the live database while the checks below read the path).
    overriding = sorted(k for k in url.query if k.lower() in OVERRIDING_QUERY_KEYS)
    if overriding:
        raise UnsafeDatabaseError(
            f"remove {', '.join(overriding)} from the URL query: put the database and port "
            "in the URL itself"
        )
    name = (url.database or "").lower()
    if "test" not in name:
        raise UnsafeDatabaseError(
            f"database name {url.database!r} must contain 'test': the gate drops and "
            "re-creates it"
        )
    if url.port is None or url.port == LIVE_POSTGRES_PORT:
        raise UnsafeDatabaseError(
            f"give an explicit port other than {LIVE_POSTGRES_PORT}; the gate never runs "
            "against the default Postgres port"
        )
    return url


@dataclass(frozen=True)
class Mismatch:
    recording: str
    label: str
    replay: OutcomeTuple | None
    database: OutcomeTuple | None


@dataclass(frozen=True)
class FidelityResult:
    labels: int
    mismatches: list[Mismatch]
    replay_speakers: int
    database_speakers: int

    @property
    def passed(self) -> bool:
        return not self.mismatches and self.replay_speakers == self.database_speakers


def compare(replayed: Sequence[OutcomeTuple], real: Sequence[OutcomeTuple]) -> list[Mismatch]:
    by_key_replay = {(t[0], t[1]): t for t in replayed}
    by_key_real = {(t[0], t[1]): t for t in real}
    out: list[Mismatch] = []
    for key in sorted(by_key_replay.keys() | by_key_real.keys()):
        a, b = by_key_replay.get(key), by_key_real.get(key)
        if a != b:
            out.append(Mismatch(key[0], key[1], a, b))
    return out


def _recreate(url: URL, *, drop_only: bool = False) -> None:
    admin = create_engine(url.set(database="postgres"), isolation_level="AUTOCOMMIT")
    try:
        name = admin.dialect.identifier_preparer.quote_identifier(url.database or "")
        with admin.connect() as conn:
            conn.execute(text(f"DROP DATABASE IF EXISTS {name} WITH (FORCE)"))
            if not drop_only:
                conn.execute(text(f"CREATE DATABASE {name}"))
    finally:
        admin.dispose()


def _migrate(url: URL) -> None:
    from alembic import command
    from alembic.config import Config

    # alembic/env.py reads the URL from Settings, which reads DATABASE_URL.
    os.environ["DATABASE_URL"] = url.render_as_string(hide_password=False)
    cfg = Config(str(REPO_ROOT / "alembic.ini"))
    cfg.set_main_option("script_location", str(REPO_ROOT / "alembic"))
    command.upgrade(cfg, "head")


def _database_outcomes(
    factory: sessionmaker[Session], runs: Sequence[RunRecord], gates: MatchingGates
) -> tuple[list[OutcomeTuple], int]:
    from sqlalchemy import func, select

    from voxint.adjudication.resolver import label_states
    from voxint.db.models import DiarizationTurn, MediaItem, PipelineRun, RunStatus, Speaker
    from voxint.speakers.auto_enroll import auto_enroll_run
    from voxint.speakers.matching import (
        evaluate_run,
        replace_run_match_candidates,
        replace_run_proposals,
        top_candidate_ids,
    )

    items: list[tuple[str, str, str, object | None]] = []
    for run in runs:
        with factory() as session:
            media = MediaItem(source_path=f"speaker-eval/{run.recording}.wav")
            session.add(media)
            session.flush()
            pipeline_run = PipelineRun(media_item_id=media.id, status=RunStatus.COMPLETED.value)
            session.add(pipeline_run)
            session.flush()
            run_id = pipeline_run.id
            for index, turn in enumerate(run.turns):
                session.add(
                    DiarizationTurn(
                        pipeline_run_id=run_id,
                        turn_index=index,
                        start_seconds=turn.start_seconds,
                        end_seconds=turn.end_seconds,
                        label=turn.label,
                        overlap=turn.overlap,
                        overlap_seconds=turn.overlap_seconds,
                        snr_db=turn.snr_db,
                        skip_reason=turn.skip_reason,
                        embedding=None if turn.embedding is None else turn.embedding.tolist(),
                        embedding_space=turn.embedding_space,
                    )
                )
            session.flush()
            decisions = evaluate_run(session, run_id, gates)
            proposals = tuple(d.proposal for d in decisions if d.proposal is not None)
            replace_run_proposals(
                session, run_id, proposals, (), candidate_speaker_ids=top_candidate_ids(decisions)
            )
            replace_run_match_candidates(session, run_id, decisions)
            session.commit()
        with factory() as session:
            auto_enroll_run(session, run_id, gates)
            session.commit()
        with factory() as session:
            for state in label_states(session, run_id):
                items.append((run.recording, state.label, state.resolution.value, state.speaker_id))
    with factory() as session:
        speakers = int(session.execute(select(func.count()).select_from(Speaker)).scalar_one())
    return canonical_outcomes(items), speakers


def run_gate(
    database_url: str,
    runs: Sequence[RunRecord],
    gates: MatchingGates,
    *,
    keep: bool = False,
) -> FidelityResult:
    url = check_disposable_url(database_url)
    _recreate(url)
    try:
        _migrate(url)
        engine = create_engine(url)
        try:
            real, db_speakers = _database_outcomes(sessionmaker(engine), runs, gates)
        finally:
            engine.dispose()
    finally:
        if not keep:
            _recreate(url, drop_only=True)
    result = replay([(run, {}) for run in runs], gates)
    replayed = replay_outcomes(result)
    return FidelityResult(
        labels=len(replayed),
        mismatches=compare(replayed, real),
        replay_speakers=result.roster_size,
        database_speakers=db_speakers,
    )
