"""Emptying the trash deletes everything of a recording, and nothing else (#901).

Pins, against the real migrated schema:

- ``delete_recording_data`` leaves no row anywhere that points at the purged
  recording's runs (found by introspecting ``pg_constraint``, so a new
  run-keyed table that the purge forgets fails here), scrubs the media row to a
  tombstone, and leaves a second, live recording byte-for-byte unchanged.
- Speakers: a named speaker keeps its other samples and stays; an unnamed
  "Voice N" placeholder only this recording used is archived; one another
  recording also uses stays.
- Migration 0076's delete guard: a DELETE of a ledger row passes only inside a
  transaction whose ``voxint.purge_media_id`` names a trashed item, and only
  for that item's rows.
- Blockers: a running job or an open review claim refuses the purge and
  deletes nothing; a queued job is deleted with the rest.
- A second purge of a finished item is a no-op.
- ``POST /media/empty-trash`` drives the whole path.
- Review follow-ups: pending speaker claims only the recording supports go
  (``voxint.purge_candidate_ids``), project caches found through saved quotes
  are cleared, research jobs found through a producer run block, index jobs
  never block, planning cancels queued jobs, learned corrections only the
  recording taught go, and a purge blocked after its files are gone waits in
  ``awaiting_retry`` until the reconciler finishes it.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest
import sqlalchemy.exc
from fastapi.testclient import TestClient
from sqlalchemy import Connection, Engine, text
from sqlalchemy.orm import Session, sessionmaker

from tests.integration.auto_saved import store_auto_save
from tests.integration.conftest import seed_onboarded
from voxint.api.app import create_app
from voxint.api.csrf import CSRF_MEDIA_EMPTY_TRASH, mint_csrf_token
from voxint.config import Settings
from voxint.db.models import AdjudicationDecision
from voxint.enrichment.cleanup_jobs import claim_job
from voxint.media.operations import OperationRefused
from voxint.media.purge import build_manifest, execute_purge, plan_purge
from voxint.media.purge_data import (
    TOMBSTONE_PREFIX,
    PurgeBlocked,
    PurgeCounts,
    delete_recording_data,
)

CREDS = ("reviewer", "s3cret")
_CSRF_KEY = "purge-everything-test-csrf-key"
_HASH = "a" * 64
_WORDS = json.dumps(
    [
        {"word": "hello", "start": 0.0, "end": 0.5},
        {"word": "there", "start": 0.5, "end": 1.0},
        {"word": "friend", "start": 1.0, "end": 1.5},
    ]
)


# ---- seeding ----------------------------------------------------------------


def _insert(session: Session, table: str, **values: Any) -> uuid.UUID | None:
    """INSERT one row from keyword columns; returns ``id`` when it has one.

    jsonb values are passed already encoded; the ``vector`` columns take their
    text form. Postgres casts both from the untyped parameter."""
    columns = ", ".join(values)
    params = ", ".join(f":{name}" for name in values)
    session.execute(text(f"INSERT INTO {table} ({columns}) VALUES ({params})"), values)
    value = values.get("id")
    return value if isinstance(value, uuid.UUID) else None


def _new(session: Session, table: str, **values: Any) -> uuid.UUID:
    """INSERT a row with a fresh uuid primary key and return it."""
    row_id = uuid.uuid4()
    _insert(session, table, id=row_id, **values)
    return row_id


def _vector(dims: int) -> str:
    return "[" + ",".join(["0.1"] * dims) + "]"


def _speaker(session: Session, name: str) -> uuid.UUID:
    return _new(session, "speakers", display_name=name)


@dataclass
class Recording:
    """The ids one seeded recording's rows hang off."""

    media_id: uuid.UUID
    run_id: uuid.UUID
    segment_ids: list[uuid.UUID]
    assign_id: uuid.UUID
    metadata_id: uuid.UUID
    speaker_candidate_id: uuid.UUID
    extra: dict[str, uuid.UUID] = field(default_factory=dict)


def _seed_recording(
    session: Session,
    *,
    key: str,
    trashed: bool,
    named: uuid.UUID,
    project_id: uuid.UUID,
) -> Recording:
    """A completed run with a row in as many run-keyed tables as practical.

    ``named`` is the roster speaker its SPEAKER_00 is ruled to; it also gets a
    voice sample, a match, a speaker-targeted enrichment claim citing this
    recording's first line, and a speaker summary cache."""
    media_id = _new(
        session,
        "media_items",
        source_path=f"/library/{key}.wav",
        current_path=f"{key}.wav",
        sha256=_HASH,
        size_bytes=1000,
        duration_seconds=3.0,
        source_url=f"https://example.invalid/{key}",
        picked_up_from_folder="/watch",
    )
    if trashed:
        session.execute(
            text("UPDATE media_items SET trashed_at = now() WHERE id = :id"), {"id": media_id}
        )
    metadata_id = _new(
        session,
        "media_source_metadata",
        media_item_id=media_id,
        source_kind="ytdlp",
        raw_schema_version=1,
        acquired_at=_now(session),
        title=f"Talk {key}",
    )
    operation_id = _new(
        session,
        "media_operations",
        media_id=media_id,
        operation_type="trash",
        state="completed",
        origin_path=f"{key}.wav",
        destination_path=f".trash/{key}.wav",
        origin_digest=_HASH,
    )
    session.execute(
        text(
            "INSERT INTO media_operation_files (operation_id, file_path, file_kind, status)"
            " VALUES (:op, :path, 'source', 'done')"
        ),
        {"op": operation_id, "path": f"{key}.wav"},
    )

    run_id = _new(session, "pipeline_runs", media_item_id=media_id, status="completed", revision=0)
    segment_ids = [
        _new(
            session,
            "transcript_segments",
            pipeline_run_id=run_id,
            segment_index=index,
            start_seconds=float(index),
            end_seconds=float(index) + 1.5,
            raw_text="hello there friend",
            diarization_label="SPEAKER_00",
            words=_WORDS,
        )
        for index in range(2)
    ]
    first, second = segment_ids

    # Review work on the lines.
    mark = _new(
        session,
        "segment_word_marks",
        pipeline_run_id=run_id,
        segment_id=first,
        start_word_index=0,
        end_word_index=1,
        action="omit",
        operator="reviewer",
        idempotency_key=f"{key}-mark",
    )
    _new(
        session,
        "segment_word_marks",
        pipeline_run_id=run_id,
        segment_id=first,
        start_word_index=0,
        end_word_index=1,
        action="undo",
        voids_mark_id=mark,
        operator="reviewer",
        idempotency_key=f"{key}-undo",
    )
    _insert(session, "segment_review_states", transcript_segment_id=first, pipeline_run_id=run_id)
    _new(
        session,
        "segment_split_boundaries",
        pipeline_run_id=run_id,
        parent_segment_id=second,
        word_index=1,
        operator="reviewer",
    )

    # Voices and the rulings on them: an ASSIGN later voided by a REVOKE, then
    # a fresh ASSIGN, plus a per-line ASSIGN.
    _new(
        session,
        "diarization_turns",
        pipeline_run_id=run_id,
        turn_index=0,
        start_seconds=0.0,
        end_seconds=3.0,
        label="SPEAKER_00",
        overlap=False,
        overlap_seconds=0.0,
        skip_reason="too_short",
    )
    _new(
        session,
        "speaker_assignments",
        pipeline_run_id=run_id,
        diarization_label="SPEAKER_00",
        method="cosine",
        speaker_id=named,
        grounded=True,
        confidence=0.9,
    )
    voided = _new(
        session,
        "adjudication_decisions",
        pipeline_run_id=run_id,
        diarization_label="SPEAKER_00",
        decision="assign",
        speaker_id=named,
        operator="reviewer",
        idempotency_key=f"{key}-assign-1",
    )
    _new(
        session,
        "adjudication_decisions",
        pipeline_run_id=run_id,
        diarization_label="SPEAKER_00",
        decision="revoke",
        voids_decision_id=voided,
        operator="reviewer",
        idempotency_key=f"{key}-revoke",
    )
    assign_id = _new(
        session,
        "adjudication_decisions",
        pipeline_run_id=run_id,
        diarization_label="SPEAKER_00",
        decision="assign",
        speaker_id=named,
        operator="reviewer",
        idempotency_key=f"{key}-assign-2",
    )
    line_decision = _new(
        session,
        "adjudication_decisions",
        pipeline_run_id=run_id,
        diarization_label="SPEAKER_00",
        decision="assign",
        speaker_id=named,
        transcript_segment_id=second,
        operator="reviewer",
        idempotency_key=f"{key}-line",
    )
    _new(
        session,
        "speaker_embeddings",
        speaker_id=named,
        embedding_space="titanet-large-v2",
        embedding=_vector(192),
        source_pipeline_run_id=run_id,
        source_diarization_label="SPEAKER_00",
        source_adjudication_decision_id=assign_id,
    )
    _new(
        session,
        "match_candidates",
        pipeline_run_id=run_id,
        diarization_label="SPEAKER_00",
        decision="accepted",
        reason="above threshold",
        eligible_turns=1,
        eligible_seconds=3.0,
        top_speaker_id=named,
        similarity=0.9,
        vote_agreement=1.0,
        grounded=True,
    )
    _new(
        session,
        "auto_enroll_evidence",
        pipeline_run_id=run_id,
        diarization_label="SPEAKER_00",
        decision="skipped",
        reason="already matched",
        eligible_turns=1,
        eligible_seconds=3.0,
    )

    # Pipeline bookkeeping.
    _new(
        session,
        "stage_runs",
        pipeline_run_id=run_id,
        stage="transcribe",
        status="completed",
        attempt=1,
    )
    _new(
        session,
        "audio_artifacts",
        pipeline_run_id=run_id,
        kind="preprocessed_audio",
        path=f"prep/{key}.wav",
    )
    _new(
        session,
        "audio_chunks",
        pipeline_run_id=run_id,
        chunk_index=0,
        start_seconds=0.0,
        end_seconds=3.0,
        path=f"chunks/{key}-0.wav",
    )
    _insert(
        session,
        "activity_events",
        kind="run_completed",
        pipeline_run_id=run_id,
        title=f"Talk {key} is ready",
        href=f"/runs/{run_id}",
        occurrence_key=f"{key}-done",
    )
    _new(
        session,
        "notification_deliveries",
        pipeline_run_id=run_id,
        transition_revision=1,
        event="completed",
        payload="{}",
    )
    embedding_job = _new(
        session,
        "embedding_jobs",
        pipeline_run_id=run_id,
        embedding_space="minilm",
        status="succeeded",
        cancel_requested=False,
        source_content_hash=_HASH,
    )
    _new(
        session,
        "segment_embeddings",
        pipeline_run_id=run_id,
        embedding_space="minilm",
        generation=1,
        chunk_index=0,
        start_seconds=0.0,
        end_seconds=1.5,
        text_rendering="plain",
        chunk_text="hello there friend",
        content_hash=_HASH,
        embedding=_vector(384),
    )
    synth_job = _new(
        session,
        "synthdetect_jobs",
        pipeline_run_id=run_id,
        inference_space="synth-v1",
        calibration_policy_id="policy-v1",
        status="succeeded",
    )
    _new(
        session,
        "synthdetect_scores",
        synthdetect_job_id=synth_job,
        pipeline_run_id=run_id,
        window_count=1,
        inference_space="synth-v1",
        calibration_policy_id="policy-v1",
        skip_reason="too_short",
    )

    # Clean-up: generation 1 superseded by generation 2, and its job.
    cleanups = [
        _new(
            session,
            "run_cleanups",
            pipeline_run_id=run_id,
            generation=generation,
            lines="[]",
            counts="{}",
            config="{}",
            payload_schema_version=1,
            producer="cleanup",
            producer_version="1",
            model="test-model",
            source_content_hash=_HASH,
            idempotency_key=f"{key}-cleanup-{generation}",
            replay_digest=_HASH,
            started_at=_now(session),
            completed_at=_now(session),
        )
        for generation in (1, 2)
    ]
    session.execute(
        text("UPDATE run_cleanups SET superseded_by_cleanup_id = :new WHERE id = :old"),
        {"new": cleanups[1], "old": cleanups[0]},
    )
    _new(
        session,
        "cleanup_jobs",
        pipeline_run_id=run_id,
        status="succeeded",
        cancel_requested=False,
        config="{}",
        source_content_hash=_HASH,
        cleanup_id=cleanups[1],
        started_at=_now(session),
        finished_at=_now(session),
    )
    translation_id = _new(
        session,
        "run_translations",
        pipeline_run_id=run_id,
        target_language="fr",
        generation=1,
        lines="[]",
        payload_schema_version=1,
        producer="translate",
        producer_version="1",
        model="test-model",
        source_content_hash=_HASH,
        started_at=_now(session),
        completed_at=_now(session),
    )
    _new(
        session,
        "translation_jobs",
        pipeline_run_id=run_id,
        target_language="fr",
        status="succeeded",
        cancel_requested=False,
        config="{}",
        source_content_hash=_HASH,
        translation_id=translation_id,
        started_at=_now(session),
        finished_at=_now(session),
    )
    asset_id = _new(
        session,
        "run_enrichment_assets",
        pipeline_run_id=run_id,
        asset_kind="summary",
        generation=1,
        payload="{}",
        payload_schema_version=1,
        producer="summary",
        producer_version="1",
        model="test-model",
        source_content_hash=_HASH,
        idempotency_key=f"{key}-summary",
        started_at=_now(session),
        completed_at=_now(session),
    )
    _new(
        session,
        "run_asset_jobs",
        pipeline_run_id=run_id,
        asset_kind="summary",
        config="{}",
        status="succeeded",
        asset_id=asset_id,
        started_at=_now(session),
        finished_at=_now(session),
    )

    # Research work on the transcript.
    _new(
        session,
        "saved_quotes",
        project_id=project_id,
        segment_id=first,
        run_id=run_id,
        search_query="hello",
        left_context="",
        hit="hello",
        right_context=" there friend",
        media_title=f"Talk {key}",
        start_seconds=0.0,
        operator="reviewer",
    )
    annotation = _new(
        session,
        "transcript_annotations",
        pipeline_run_id=run_id,
        anchor_schema_version=1,
        anchor_kind="segment_range",
        start_segment_id=first,
        end_segment_id=second,
        start_segment_index=0,
        end_segment_index=1,
        source_text_hash=_HASH,
        quote_text="hello there friend",
        color_index=0,
        operator="reviewer",
    )
    tag = _new(session, "annotation_tags", name=f"tag {key}", name_normalized=f"tag {key}", color=1)
    _insert(session, "annotation_tag_links", annotation_id=annotation, tag_id=tag)
    correction = _new(
        session,
        "learned_corrections",
        project_id=project_id,
        match=f"helo{key}",
        replace="hello",
        status="suggested",
    )
    _insert(
        session, "learned_correction_evidence", learned_correction_id=correction, segment_id=first
    )

    # Enrichment: a run-label claim with evidence and a verdict, and a
    # speaker-targeted claim whose evidence cites this recording's first line.
    producer = _new(
        session,
        "enrichment_producer_runs",
        producer="names",
        producer_version="1",
        target_kind="run_label",
        pipeline_run_id=run_id,
        diarization_label="SPEAKER_00",
        covered_fields=["name"],
        generation=1,
        outcome="found",
        idempotency_key=f"{key}-producer",
        started_at=_now(session),
        completed_at=_now(session),
    )
    candidate = _new(
        session,
        "enrichment_candidates",
        producer_run_id=producer,
        target_kind="run_label",
        pipeline_run_id=run_id,
        diarization_label="SPEAKER_00",
        field="name",
        value="Ada",
    )
    _new(
        session,
        "enrichment_candidate_evidence",
        candidate_id=candidate,
        ordinal=0,
        kind="transcript_segment",
        transcript_segment_id=first,
    )
    _new(
        session,
        "enrichment_candidate_evidence",
        candidate_id=candidate,
        ordinal=1,
        kind="metadata_field",
        source_metadata_id=metadata_id,
        source_field="title",
    )
    _new(
        session,
        "profile_review_decisions",
        candidate_id=candidate,
        decision="reject",
        operator="reviewer",
        idempotency_key=f"{key}-verdict",
    )
    _new(
        session,
        "research_jobs",
        speaker_id=named,
        pipeline_run_id=run_id,
        budget="{}",
        status="succeeded",
        started_at=_now(session),
        finished_at=_now(session),
    )
    speaker_producer = _new(
        session,
        "enrichment_producer_runs",
        producer="research",
        producer_version="1",
        target_kind="speaker",
        speaker_id=named,
        covered_fields=["bio"],
        generation=1,
        outcome="found",
        idempotency_key=f"{key}-speaker-producer",
        started_at=_now(session),
        completed_at=_now(session),
    )
    speaker_candidate = _new(
        session,
        "enrichment_candidates",
        producer_run_id=speaker_producer,
        target_kind="speaker",
        speaker_id=named,
        field="bio",
        value=f"Spoke at {key}",
    )
    _new(
        session,
        "enrichment_candidate_evidence",
        candidate_id=speaker_candidate,
        ordinal=0,
        kind="transcript_segment",
        transcript_segment_id=first,
    )
    return Recording(
        media_id=media_id,
        run_id=run_id,
        segment_ids=segment_ids,
        assign_id=assign_id,
        metadata_id=metadata_id,
        speaker_candidate_id=speaker_candidate,
        extra={"embedding_job": embedding_job, "line_decision": line_decision},
    )


def _now(session: Session) -> Any:
    return session.execute(text("SELECT now()")).scalar_one()


def _auto_created_placeholder(
    session_factory: sessionmaker[Session], run_id: uuid.UUID, name: str, label: str
) -> uuid.UUID:
    """A "Voice N" speaker as auto-enrollment makes one: the speaker and its
    ``system:auto_enroll`` ruling written in one transaction, and the
    placeholder state and source stored on the speaker (migration 0079)."""
    with session_factory() as session:
        speaker_id = _speaker(session, name)
        ruling = _new(
            session,
            "adjudication_decisions",
            pipeline_run_id=run_id,
            diarization_label=label,
            decision="auto_enroll",
            speaker_id=speaker_id,
            operator="system:auto_enroll",
            idempotency_key=f"auto-enroll-{speaker_id}",
        )
        store_auto_save(session, session.get_one(AdjudicationDecision, ruling))
        _new(
            session,
            "speaker_embeddings",
            speaker_id=speaker_id,
            embedding_space="titanet-large-v2",
            embedding=_vector(192),
            source_pipeline_run_id=run_id,
            source_diarization_label=label,
        )
        session.commit()
    return speaker_id


@dataclass
class World:
    a: Recording
    b: Recording
    named: uuid.UUID
    unrelated: uuid.UUID


def _seed_world(session_factory: sessionmaker[Session]) -> World:
    """Recording A (trashed) and B (live) sharing one named speaker."""
    with session_factory() as session:
        named = _speaker(session, "Ada Lovelace")
        unrelated = _speaker(session, "Zed")
        project_id = _new(session, "projects", name="Study")
        a = _seed_recording(session, key="a", trashed=True, named=named, project_id=project_id)
        b = _seed_recording(session, key="b", trashed=False, named=named, project_id=project_id)
        for scope_kind, scope_id in (("corpus", None), ("speaker", unrelated)):
            _new(
                session,
                "corpus_analysis_artifacts",
                scope_kind=scope_kind,
                scope_id=scope_id,
                artifact_kind="summary",
                generation=1,
                source_hash=_HASH,
                payload="{}",
            )
        session.commit()
    return World(a=a, b=b, named=named, unrelated=unrelated)


# ---- introspection ----------------------------------------------------------


def _referencing(session: Session, parent: str) -> list[tuple[str, str]]:
    """Every (table, column) with a foreign key into ``parent``."""
    rows = session.execute(
        text(
            "SELECT c.conrelid::regclass::text, a.attname FROM pg_constraint c"
            " JOIN pg_attribute a ON a.attrelid = c.conrelid AND a.attnum = ANY(c.conkey)"
            " WHERE c.contype = 'f' AND c.confrelid = CAST(:parent AS regclass)"
            " ORDER BY 1, 2"
        ),
        {"parent": parent},
    ).all()
    return [(row[0], row[1]) for row in rows]


def _has_id(session: Session, table: str) -> bool:
    return bool(
        session.execute(
            text(
                "SELECT EXISTS (SELECT 1 FROM information_schema.columns"
                " WHERE table_schema = 'public' AND table_name = :t AND column_name = 'id')"
            ),
            {"t": table},
        ).scalar_one()
    )


def _owned_ids(session: Session, run_ids: list[uuid.UUID]) -> dict[str, list[Any]]:
    """The ids of every row that names one of ``run_ids``, per table, plus the
    runs themselves: the parents whose children must also be gone."""
    owned: dict[str, list[Any]] = {"pipeline_runs": list(run_ids)}
    for table, column in _referencing(session, "pipeline_runs"):
        if not _has_id(session, table):
            continue
        ids = session.execute(
            text(f"SELECT id FROM {table} WHERE {column} = ANY(:ids)"), {"ids": run_ids}
        ).scalars()
        owned.setdefault(table, []).extend(ids)
    return owned


def _leftovers(session: Session, owned: dict[str, list[Any]]) -> dict[str, int]:
    """Rows still pointing at any owned id, or the owned rows themselves."""
    left: dict[str, int] = {}
    for parent, ids in owned.items():
        if not ids:
            continue
        count = session.execute(
            text(f"SELECT count(*) FROM {parent} WHERE id = ANY(:ids)"), {"ids": ids}
        ).scalar_one()
        if count:
            left[f"{parent}.id"] = count
        for table, column in _referencing(session, parent):
            count = session.execute(
                text(f"SELECT count(*) FROM {table} WHERE {column} = ANY(:ids)"), {"ids": ids}
            ).scalar_one()
            if count:
                left[f"{table}.{column}->{parent}"] = count
    # Detached provenance columns carry a segment id without a foreign key.
    segment_ids = owned.get("transcript_segments", [])
    for table in ("adjudication_decisions", "enrichment_candidate_evidence"):
        count = session.execute(
            text(f"SELECT count(*) FROM {table} WHERE original_transcript_segment_id = ANY(:ids)"),
            {"ids": segment_ids},
        ).scalar_one()
        if count:
            left[f"{table}.original_transcript_segment_id"] = count
    return left


def _snapshot(session: Session, recording: Recording) -> dict[str, list[str]]:
    """Every row that names the recording, its runs or its lines, as JSON."""
    owned = _owned_ids(session, [recording.run_id])
    owned["media_items"] = [recording.media_id]
    snap: dict[str, list[str]] = {}
    for parent, ids in owned.items():
        snap[f"{parent}.id"] = list(
            session.execute(
                text(f"SELECT to_jsonb(t)::text FROM {parent} t WHERE id = ANY(:ids) ORDER BY 1"),
                {"ids": ids},
            ).scalars()
        )
        for table, column in _referencing(session, parent):
            snap[f"{table}.{column}->{parent}"] = list(
                session.execute(
                    text(
                        f"SELECT to_jsonb(t)::text FROM {table} t"
                        f" WHERE {column} = ANY(:ids) ORDER BY 1"
                    ),
                    {"ids": ids},
                ).scalars()
            )
    return snap


def _purge(session_factory: sessionmaker[Session], media_id: uuid.UUID) -> PurgeCounts:
    with session_factory() as session:
        counts = delete_recording_data(session, media_id)
        session.commit()
    return counts


def _count(session: Session, sql: str, **params: Any) -> int:
    return int(session.execute(text(sql), params).scalar_one())


# ---- 1. everything of A goes, B is untouched --------------------------------


def test_purge_deletes_every_row_of_the_recording_and_nothing_of_another(
    session_factory: sessionmaker[Session],
) -> None:
    world = _seed_world(session_factory)
    with session_factory() as session:
        owned = _owned_ids(session, [world.a.run_id])
        before_b = _snapshot(session, world.b)
    # The seed reached the tables the purge is meant to clear.
    seeded = {table for table, ids in owned.items() if ids}
    assert {
        "transcript_segments",
        "segment_word_marks",
        "adjudication_decisions",
        "run_cleanups",
        "run_translations",
        "run_enrichment_assets",
        "enrichment_candidates",
        "enrichment_producer_runs",
        "segment_embeddings",
        "synthdetect_jobs",
    } <= seeded
    with session_factory() as session:
        assert _leftovers(session, owned), "sanity: the seeded rows are found"

    counts = _purge(session_factory, world.a.media_id)
    assert counts.rows["adjudication_decisions"] == 4
    assert counts.rows["pipeline_runs"] == 1

    with session_factory() as session:
        assert _leftovers(session, owned) == {}
        assert (
            _count(
                session,
                "SELECT count(*) FROM media_source_metadata WHERE media_item_id = :m",
                m=world.a.media_id,
            )
            == 0
        )
        # A pending claim about a speaker that only A's line supports goes
        # with its evidence; B's like claim is in B's snapshot below.
        assert (
            _count(
                session,
                "SELECT count(*) FROM enrichment_candidates WHERE id = :c",
                c=world.a.speaker_candidate_id,
            )
            == 0
        )

        media = session.execute(
            text("SELECT * FROM media_items WHERE id = :m"), {"m": world.a.media_id}
        ).one()
        assert media.source_path == f"{TOMBSTONE_PREFIX}{world.a.media_id}"
        assert media.current_path is None
        assert media.sha256 is None
        assert media.size_bytes is None
        assert media.duration_seconds is None
        assert media.source_url is None
        assert media.picked_up_from_folder is None
        assert media.purged_at is not None

        # The journal keeps its history without the file paths.
        operation = session.execute(
            text("SELECT * FROM media_operations WHERE media_id = :m"), {"m": world.a.media_id}
        ).one()
        assert (operation.origin_path, operation.destination_path, operation.origin_digest) == (
            None,
            None,
            None,
        )
        assert (
            _count(
                session,
                "SELECT count(*) FROM media_operation_files WHERE operation_id = :o",
                o=operation.id,
            )
            == 0
        )

        # The corpus summary could quote A; an unrelated speaker's stays.
        caches = session.execute(
            text("SELECT scope_kind, scope_id FROM corpus_analysis_artifacts")
        ).all()
        assert [(row.scope_kind, row.scope_id) for row in caches] == [("speaker", world.unrelated)]

        assert _snapshot(session, world.b) == before_b


# ---- 2. speakers ------------------------------------------------------------


def test_purge_archives_only_placeholders_the_recording_alone_used(
    session_factory: sessionmaker[Session],
) -> None:
    world = _seed_world(session_factory)
    only_a = _auto_created_placeholder(session_factory, world.a.run_id, "Voice 1", "SPEAKER_01")
    shared = _auto_created_placeholder(session_factory, world.a.run_id, "Voice 2", "SPEAKER_02")
    with session_factory() as session:
        # B rules one of its own voices to the placeholder A created.
        _new(
            session,
            "adjudication_decisions",
            pipeline_run_id=world.b.run_id,
            diarization_label="SPEAKER_03",
            decision="assign",
            speaker_id=shared,
            operator="reviewer",
            idempotency_key="b-uses-voice-2",
        )
        session.commit()

    counts = _purge(session_factory, world.a.media_id)
    assert counts.archived_speakers == [only_a]

    with session_factory() as session:
        status: dict[uuid.UUID, bool] = dict(
            session.execute(
                text("SELECT id, deleted_at IS NOT NULL FROM speakers WHERE id = ANY(:ids)"),
                {"ids": [world.named, only_a, shared]},
            ).all()
        )
        assert status == {world.named: False, only_a: True, shared: False}
        samples = session.execute(
            text("SELECT source_pipeline_run_id FROM speaker_embeddings WHERE speaker_id = :s"),
            {"s": world.named},
        ).scalars()
        assert list(samples) == [world.b.run_id]
        # The archived placeholder's own sample from A went with A.
        assert (
            _count(
                session,
                "SELECT count(*) FROM speaker_embeddings WHERE speaker_id = :s",
                s=only_a,
            )
            == 0
        )


# ---- 3. the delete guard's scope (migration 0076) ---------------------------


def _delete_raises(conn: Connection, sql: str, **params: Any) -> bool:
    """Run a DELETE in a savepoint; True when a trigger rejected it."""
    savepoint = conn.begin_nested()
    try:
        conn.execute(text(sql), params)
    except sqlalchemy.exc.DBAPIError as exc:
        savepoint.rollback()
        assert "DELETE blocked" in str(exc), exc
        return True
    savepoint.rollback()
    return False


def _set_purge(conn: Connection, media_id: uuid.UUID) -> None:
    conn.execute(text("SELECT set_config('voxint.purge_media_id', :m, true)"), {"m": str(media_id)})


_DELETE_DECISION = "DELETE FROM adjudication_decisions WHERE id = :id"


def test_delete_guard_lets_through_only_the_named_trashed_recording(
    session_factory: sessionmaker[Session], engine: Engine
) -> None:
    world = _seed_world(session_factory)
    # A plain ASSIGN with nothing pointing at it, so only the trigger decides.
    a_decision, b_decision = world.a.assign_id, world.b.assign_id
    with session_factory() as session:
        session.execute(
            text(
                "DELETE FROM speaker_embeddings WHERE source_adjudication_decision_id = ANY(:ids)"
            ),
            {"ids": [a_decision, b_decision]},
        )
        session.commit()

    with engine.connect() as conn, conn.begin():
        assert _delete_raises(conn, _DELETE_DECISION, id=a_decision), "no setting"
        _set_purge(conn, world.b.media_id)
        assert _delete_raises(conn, _DELETE_DECISION, id=b_decision), "B is not trashed"
        assert _delete_raises(conn, _DELETE_DECISION, id=a_decision), "setting names B"
        _set_purge(conn, world.a.media_id)
        assert _delete_raises(conn, _DELETE_DECISION, id=b_decision), "B's row under A"
        conn.execute(text(_DELETE_DECISION), {"id": a_decision})
        gone = conn.execute(
            text("SELECT count(*) FROM adjudication_decisions WHERE id = :id"), {"id": a_decision}
        ).scalar_one()
        assert gone == 0

    with engine.connect() as conn, conn.begin():
        setting = conn.execute(
            text("SELECT current_setting('voxint.purge_media_id', true)")
        ).scalar_one()
        assert setting in (None, "")
        assert _delete_raises(conn, _DELETE_DECISION, id=world.a.extra["line_decision"])

    with session_factory() as session:
        assert (
            _count(
                session, "SELECT count(*) FROM adjudication_decisions WHERE id = :id", id=b_decision
            )
            == 1
        )


def test_delete_guard_on_evidence_follows_the_cited_line(
    session_factory: sessionmaker[Session], engine: Engine
) -> None:
    """Evidence on a speaker's claim (no run of its own) is the purged
    recording's only when it cites one of that recording's lines."""
    world = _seed_world(session_factory)
    with session_factory() as session:
        evidence: dict[uuid.UUID, uuid.UUID] = dict(
            session.execute(
                text(
                    "SELECT e.candidate_id, e.id FROM enrichment_candidate_evidence e"
                    " WHERE e.candidate_id = ANY(:ids)"
                ),
                {"ids": [world.a.speaker_candidate_id, world.b.speaker_candidate_id]},
            ).all()
        )
    cites_a = evidence[world.a.speaker_candidate_id]
    cites_b = evidence[world.b.speaker_candidate_id]
    delete = "DELETE FROM enrichment_candidate_evidence WHERE id = :id"

    with engine.connect() as conn, conn.begin():
        assert _delete_raises(conn, delete, id=cites_a), "no setting"
        _set_purge(conn, world.a.media_id)
        assert _delete_raises(conn, delete, id=cites_b), "cites B's line"
        assert not _delete_raises(conn, delete, id=cites_a), "cites A's line"


# ---- 4. blockers ------------------------------------------------------------


def _segments_of(session: Session, run_id: uuid.UUID) -> int:
    return _count(
        session, "SELECT count(*) FROM transcript_segments WHERE pipeline_run_id = :r", r=run_id
    )


def test_running_job_blocks_the_purge_and_deletes_nothing(
    session_factory: sessionmaker[Session],
) -> None:
    world = _seed_world(session_factory)
    with session_factory() as session:
        _new(
            session,
            "cleanup_jobs",
            pipeline_run_id=world.a.run_id,
            status="running",
            cancel_requested=False,
            config="{}",
            source_content_hash=_HASH,
            started_at=_now(session),
        )
        session.commit()

    with session_factory() as session:
        with pytest.raises(PurgeBlocked, match="a clean-up is running"):
            delete_recording_data(session, world.a.media_id)
        session.rollback()
        assert _segments_of(session, world.a.run_id) == 2
        with pytest.raises(OperationRefused, match="a clean-up is running"):
            plan_purge(session, world.a.media_id, uuid.uuid4().hex)
        session.rollback()
        assert (
            _count(
                session,
                "SELECT count(*) FROM media_operations"
                " WHERE media_id = :m AND operation_type = 'purge'",
                m=world.a.media_id,
            )
            == 0
        )


def test_plan_purge_asks_a_live_job_to_stop_and_waits(
    session_factory: sessionmaker[Session],
) -> None:
    # A job that started a moment ago is flagged, not killed: the purge waits.
    world = _seed_world(session_factory)
    with session_factory() as session:
        job = _new(
            session,
            "cleanup_jobs",
            pipeline_run_id=world.a.run_id,
            status="running",
            cancel_requested=False,
            config="{}",
            source_content_hash=_HASH,
            started_at=_now(session),
        )
        session.commit()

    with session_factory() as session:
        with pytest.raises(OperationRefused, match="a clean-up is running"):
            plan_purge(session, world.a.media_id, uuid.uuid4().hex)
        session.rollback()
    with session_factory() as session:
        row = session.execute(
            text("SELECT status, cancel_requested FROM cleanup_jobs WHERE id = :j"),
            {"j": job},
        ).one()
        assert (row.status, row.cancel_requested) == ("running", True)


def test_plan_purge_clears_a_dead_workers_job_and_proceeds(
    session_factory: sessionmaker[Session],
) -> None:
    # A job "running" for a day was left by a dead worker: the lane's own
    # cancel force-cancels it, so it cannot block the purge for good.
    world = _seed_world(session_factory)
    with session_factory() as session:
        job = _new(
            session,
            "cleanup_jobs",
            pipeline_run_id=world.a.run_id,
            status="running",
            cancel_requested=False,
            config="{}",
            source_content_hash=_HASH,
            created_at=_now(session) - timedelta(days=1, minutes=1),
            started_at=_now(session) - timedelta(days=1),
        )
        session.commit()

    with session_factory() as session:
        operation = plan_purge(session, world.a.media_id, uuid.uuid4().hex)
        session.commit()
        assert operation.state == "planned"
        status = session.execute(
            text("SELECT status FROM cleanup_jobs WHERE id = :j"), {"j": job}
        ).scalar_one()
        assert status == "cancelled"


def test_open_review_claim_blocks_the_purge(session_factory: sessionmaker[Session]) -> None:
    world = _seed_world(session_factory)
    with session_factory() as session:
        session.execute(
            text(
                "UPDATE pipeline_runs SET review_claim_token = gen_random_uuid(),"
                " review_claimed_by = 'reviewer',"
                " review_claimed_at = now(), review_claim_expires_at = now() + interval '1 hour'"
                " WHERE id = :r"
            ),
            {"r": world.a.run_id},
        )
        session.commit()

    with session_factory() as session:
        with pytest.raises(PurgeBlocked, match="open for review"):
            delete_recording_data(session, world.a.media_id)
        session.rollback()
        assert _segments_of(session, world.a.run_id) == 2


def test_queued_job_is_deleted_not_blocking(session_factory: sessionmaker[Session]) -> None:
    world = _seed_world(session_factory)
    with session_factory() as session:
        queued = _new(
            session,
            "translation_jobs",
            pipeline_run_id=world.a.run_id,
            target_language="de",
            status="queued",
            cancel_requested=False,
            config="{}",
            source_content_hash=_HASH,
        )
        session.commit()

    _purge(session_factory, world.a.media_id)
    with session_factory() as session:
        assert _count(session, "SELECT count(*) FROM translation_jobs WHERE id = :j", j=queued) == 0
        assert _segments_of(session, world.a.run_id) == 0


def test_live_recording_is_refused(session_factory: sessionmaker[Session]) -> None:
    world = _seed_world(session_factory)
    with session_factory() as session, pytest.raises(PurgeBlocked, match="not in the trash"):
        delete_recording_data(session, world.b.media_id)


# ---- 5. idempotent ----------------------------------------------------------


def test_second_purge_deletes_nothing(session_factory: sessionmaker[Session]) -> None:
    world = _seed_world(session_factory)
    _purge(session_factory, world.a.media_id)
    with session_factory() as session:
        before_b = _snapshot(session, world.b)

    again = _purge(session_factory, world.a.media_id)
    assert sum(again.rows.values()) == 0, again.rows
    assert again.archived_speakers == []
    with session_factory() as session:
        assert _snapshot(session, world.b) == before_b
        source_path = session.execute(
            text("SELECT source_path FROM media_items WHERE id = :m"), {"m": world.a.media_id}
        ).scalar_one()
        assert source_path == f"{TOMBSTONE_PREFIX}{world.a.media_id}"


# ---- 6. end to end through the console --------------------------------------


def test_empty_trash_route_deletes_the_recording_data(
    session_factory: sessionmaker[Session], tmp_path: Path
) -> None:
    world = _seed_world(session_factory)
    source = tmp_path / "a.wav"
    source.write_bytes(b"RIFF")
    settings = Settings(
        voxint_user=CREDS[0],
        voxint_password=CREDS[1],
        media_root=tmp_path,
        csrf_secret=_CSRF_KEY,
    )
    client = TestClient(create_app(settings=settings, session_factory=session_factory))
    client.auth = CREDS
    seed_onboarded(session_factory)
    with session_factory() as session:
        owned = _owned_ids(session, [world.a.run_id])
        before_b = _snapshot(session, world.b)

    response = client.post(
        "/media/empty-trash",
        data={"csrf_token": mint_csrf_token(_CSRF_KEY, CSRF_MEDIA_EMPTY_TRASH)},
        follow_redirects=False,
    )
    assert response.status_code == 303
    assert "empty_trash_done=1" in response.headers["location"]
    assert not source.exists()
    with session_factory() as session:
        assert _leftovers(session, owned) == {}
        state = session.execute(
            text(
                "SELECT state FROM media_operations WHERE media_id = :m"
                " AND operation_type = 'purge'"
            ),
            {"m": world.a.media_id},
        ).scalar_one()
        assert state == "completed"
        assert _snapshot(session, world.b) == before_b


# ---- 7. sole-source speaker claims ------------------------------------------


def _speaker_claim(
    session: Session, speaker_id: uuid.UUID, value: str, evidence: list[dict[str, Any]]
) -> uuid.UUID:
    """A pending claim about a speaker (no run of its own) with the given
    evidence rows, each a dict of evidence columns."""
    producer = _new(
        session,
        "enrichment_producer_runs",
        producer="research",
        producer_version="1",
        target_kind="speaker",
        speaker_id=speaker_id,
        covered_fields=["bio"],
        generation=1,
        outcome="found",
        idempotency_key=f"producer-{uuid.uuid4()}",
        started_at=_now(session),
        completed_at=_now(session),
    )
    candidate = _new(
        session,
        "enrichment_candidates",
        producer_run_id=producer,
        target_kind="speaker",
        speaker_id=speaker_id,
        field="bio",
        value=value,
    )
    for ordinal, columns in enumerate(evidence):
        _new(
            session,
            "enrichment_candidate_evidence",
            candidate_id=candidate,
            ordinal=ordinal,
            **columns,
        )
    return candidate


def _cites(segment_id: uuid.UUID) -> dict[str, Any]:
    return {"kind": "transcript_segment", "transcript_segment_id": segment_id}


_URL = {"kind": "url", "url": "https://example.invalid/bio"}


def _evidence_of(session: Session, candidate_id: uuid.UUID) -> list[tuple[Any, ...]]:
    rows = session.execute(
        text(
            "SELECT kind, transcript_segment_id, url FROM enrichment_candidate_evidence"
            " WHERE candidate_id = :c ORDER BY ordinal"
        ),
        {"c": candidate_id},
    ).all()
    return [tuple(row) for row in rows]


def test_purge_deletes_pending_speaker_claims_only_the_recording_supports(
    session_factory: sessionmaker[Session],
) -> None:
    world = _seed_world(session_factory)
    a_line, b_line = world.a.segment_ids[0], world.b.segment_ids[0]
    with session_factory() as session:
        from_metadata = _speaker_claim(
            session,
            world.named,
            "From A's title",
            [
                {
                    "kind": "metadata_field",
                    "source_metadata_id": world.a.metadata_id,
                    "source_field": "title",
                }
            ],
        )
        _new(
            session,
            "profile_review_decisions",
            candidate_id=from_metadata,
            decision="reject",
            operator="reviewer",
            idempotency_key="reject-from-metadata",
        )
        with_url = _speaker_claim(session, world.named, "A and a web page", [_cites(a_line), _URL])
        with_b = _speaker_claim(session, world.named, "A and B", [_cites(a_line), _cites(b_line)])
        accepted = _speaker_claim(session, world.named, "Accepted from A", [_cites(a_line)])
        _new(
            session,
            "profile_review_decisions",
            candidate_id=accepted,
            decision="accept",
            operator="reviewer",
            idempotency_key="accept-from-a",
        )
        _new(
            session,
            "speaker_profiles",
            speaker_id=world.named,
            field="bio",
            value="Accepted from A",
            provenance="enrichment",
            accepted_candidate_id=accepted,
            operator="reviewer",
        )
        session.commit()

    _purge(session_factory, world.a.media_id)

    with session_factory() as session:
        left = set(
            session.execute(
                text("SELECT id FROM enrichment_candidates WHERE id = ANY(:ids)"),
                {
                    "ids": [
                        world.a.speaker_candidate_id,
                        world.b.speaker_candidate_id,
                        from_metadata,
                        with_url,
                        with_b,
                        accepted,
                    ]
                },
            ).scalars()
        )
        assert left == {world.b.speaker_candidate_id, with_url, with_b, accepted}
        assert (
            _count(
                session,
                "SELECT count(*) FROM profile_review_decisions WHERE candidate_id = :c",
                c=from_metadata,
            )
            == 0
        )
        assert _evidence_of(session, with_url) == [("url", None, _URL["url"])]
        assert _evidence_of(session, with_b) == [("transcript_segment", b_line, None)]
        assert _evidence_of(session, accepted) == []
        assert (
            _count(
                session,
                "SELECT count(*) FROM speaker_profiles WHERE accepted_candidate_id = :c",
                c=accepted,
            )
            == 1
        )


def _set(conn: Connection, name: str, value: str) -> None:
    conn.execute(text("SELECT set_config(:n, :v, true)"), {"n": name, "v": value})


_DELETE_CANDIDATE = "DELETE FROM enrichment_candidates WHERE id = :id"


def test_candidate_id_setting_alone_does_not_open_the_guard(
    session_factory: sessionmaker[Session], engine: Engine
) -> None:
    """``voxint.purge_candidate_ids`` counts only beside a purge_media_id that
    names a trashed recording."""
    world = _seed_world(session_factory)
    with session_factory() as session:
        claim = _speaker_claim(session, world.named, "No evidence", [])
        session.commit()

    with engine.connect() as conn, conn.begin():
        _set(conn, "voxint.purge_candidate_ids", str(claim))
        assert _delete_raises(conn, _DELETE_CANDIDATE, id=claim), "no purge_media_id"
        _set(conn, "voxint.purge_media_id", str(world.b.media_id))
        assert _delete_raises(conn, _DELETE_CANDIDATE, id=claim), "names live B"
        _set(conn, "voxint.purge_media_id", str(world.a.media_id))
        assert not _delete_raises(conn, _DELETE_CANDIDATE, id=claim), "both set"


def test_trashed_media_setting_alone_does_not_open_the_candidate_guard(
    session_factory: sessionmaker[Session], engine: Engine
) -> None:
    """With purge_media_id naming trashed A and no candidate list, a claim
    that is not A's (B's voice claim, a speaker claim) stays protected."""
    world = _seed_world(session_factory)
    with session_factory() as session:
        claim = _speaker_claim(session, world.named, "No evidence", [])
        b_voice_claim = session.execute(
            text("SELECT id FROM enrichment_candidates WHERE pipeline_run_id = :r"),
            {"r": world.b.run_id},
        ).scalar_one()
        session.commit()

    with engine.connect() as conn, conn.begin():
        _set(conn, "voxint.purge_media_id", str(world.a.media_id))
        assert _delete_raises(conn, _DELETE_CANDIDATE, id=claim), "speaker claim, unset list"
        _set(conn, "voxint.purge_candidate_ids", "")
        assert _delete_raises(conn, _DELETE_CANDIDATE, id=claim), "speaker claim, empty list"
        assert _delete_raises(
            conn,
            "DELETE FROM profile_review_decisions WHERE candidate_id = :id",
            id=b_voice_claim,
        ), "B's verdict"


# ---- 8. project caches found through saved quotes ---------------------------


def test_purge_clears_caches_of_projects_holding_a_quote_from_it(
    session_factory: sessionmaker[Session],
) -> None:
    world = _seed_world(session_factory)
    with session_factory() as session:
        quoted_in = _new(session, "projects", name="Quoted in")
        unrelated = _new(session, "projects", name="Unrelated")
        _new(
            session,
            "saved_quotes",
            project_id=quoted_in,
            segment_id=world.a.segment_ids[1],
            run_id=world.a.run_id,
            search_query="friend",
            left_context="hello there ",
            hit="friend",
            right_context="",
            media_title="Talk a",
            start_seconds=1.0,
            operator="reviewer",
        )
        for project in (quoted_in, unrelated):
            _new(
                session,
                "corpus_analysis_artifacts",
                scope_kind="project",
                scope_id=project,
                artifact_kind="summary",
                generation=1,
                source_hash=_HASH,
                payload="{}",
            )
        session.commit()

    _purge(session_factory, world.a.media_id)
    with session_factory() as session:
        projects = session.execute(
            text("SELECT scope_id FROM corpus_analysis_artifacts WHERE scope_kind = 'project'")
        ).scalars()
        assert list(projects) == [unrelated]


# ---- 9. jobs ----------------------------------------------------------------


def test_running_research_job_on_a_producer_of_the_recording_blocks(
    session_factory: sessionmaker[Session],
) -> None:
    world = _seed_world(session_factory)
    with session_factory() as session:
        producer = session.execute(
            text("SELECT id FROM enrichment_producer_runs WHERE pipeline_run_id = :r"),
            {"r": world.a.run_id},
        ).scalar_one()
        _new(
            session,
            "research_jobs",
            speaker_id=world.named,
            producer_run_id=producer,
            budget="{}",
            status="running",
            started_at=_now(session),
        )
        session.commit()

    with session_factory() as session:
        with pytest.raises(PurgeBlocked, match="a speaker research job is running"):
            delete_recording_data(session, world.a.media_id)
        session.rollback()
        assert _segments_of(session, world.a.run_id) == 2
        assert (
            _count(
                session,
                "SELECT count(*) FROM enrichment_producer_runs WHERE id = :p",
                p=producer,
            )
            == 1
        )


def test_running_index_jobs_do_not_block_and_are_deleted(
    session_factory: sessionmaker[Session],
) -> None:
    world = _seed_world(session_factory)
    with session_factory() as session:
        embedding = _new(
            session,
            "embedding_jobs",
            pipeline_run_id=world.a.run_id,
            embedding_space="other-space",
            status="running",
            cancel_requested=False,
            source_content_hash=_HASH,
            started_at=_now(session),
        )
        synth = _new(
            session,
            "synthdetect_jobs",
            pipeline_run_id=world.a.run_id,
            inference_space="synth-v2",
            calibration_policy_id="policy-v1",
            status="running",
            started_at=_now(session),
        )
        session.commit()

    _purge(session_factory, world.a.media_id)
    with session_factory() as session:
        assert (
            _count(session, "SELECT count(*) FROM embedding_jobs WHERE id = :j", j=embedding) == 0
        )
        assert _count(session, "SELECT count(*) FROM synthdetect_jobs WHERE id = :j", j=synth) == 0
        assert _segments_of(session, world.a.run_id) == 0


def test_blocker_message_names_the_job_in_plain_words(
    session_factory: sessionmaker[Session],
) -> None:
    world = _seed_world(session_factory)
    with session_factory() as session:
        _new(
            session,
            "cleanup_jobs",
            pipeline_run_id=world.a.run_id,
            status="running",
            cancel_requested=False,
            config="{}",
            source_content_hash=_HASH,
            started_at=_now(session),
        )
        session.commit()

    with session_factory() as session:
        with pytest.raises(PurgeBlocked) as blocked:
            delete_recording_data(session, world.a.media_id)
        assert str(blocked.value) == "a clean-up is running"


def test_plan_purge_cancels_queued_jobs(session_factory: sessionmaker[Session]) -> None:
    world = _seed_world(session_factory)
    with session_factory() as session:
        cleanup = _new(
            session,
            "cleanup_jobs",
            pipeline_run_id=world.a.run_id,
            status="queued",
            cancel_requested=False,
            config="{}",
            source_content_hash=_HASH,
        )
        translation = _new(
            session,
            "translation_jobs",
            pipeline_run_id=world.a.run_id,
            target_language="de",
            status="queued",
            cancel_requested=False,
            config="{}",
            source_content_hash=_HASH,
        )
        session.commit()

    with session_factory() as session:
        plan_purge(session, world.a.media_id, uuid.uuid4().hex)
        session.commit()

    with session_factory() as session:
        for table, job in (("cleanup_jobs", cleanup), ("translation_jobs", translation)):
            row = session.execute(
                text(f"SELECT status, cancel_requested FROM {table} WHERE id = :j"), {"j": job}
            ).one()
            assert (row.status, row.cancel_requested) == ("cancelled", True), table
        assert claim_job(session, cleanup) is None


# ---- 10. learned corrections ------------------------------------------------


def test_purge_deletes_suggested_corrections_only_the_recording_taught(
    session_factory: sessionmaker[Session],
) -> None:
    world = _seed_world(session_factory)
    a_line, b_line = world.a.segment_ids[1], world.b.segment_ids[1]
    with session_factory() as session:
        project = _new(session, "projects", name="Corrections")
        only_a = _new(
            session,
            "learned_corrections",
            project_id=project,
            match="teh",
            replace="the",
            status="suggested",
        )
        also_b = _new(
            session,
            "learned_corrections",
            project_id=project,
            match="adn",
            replace="and",
            status="suggested",
        )
        accepted = _new(
            session,
            "learned_corrections",
            project_id=project,
            match="recieve",
            replace="receive",
            status="accepted",
            accepted_rule_id="rule-1",
        )
        for correction, segment in (
            (only_a, a_line),
            (also_b, a_line),
            (also_b, b_line),
            (accepted, a_line),
        ):
            _insert(
                session,
                "learned_correction_evidence",
                learned_correction_id=correction,
                segment_id=segment,
            )
        session.commit()

    _purge(session_factory, world.a.media_id)
    with session_factory() as session:
        left = set(
            session.execute(
                text("SELECT id FROM learned_corrections WHERE project_id = :p"), {"p": project}
            ).scalars()
        )
        assert left == {also_b, accepted}
        evidence = session.execute(
            text(
                "SELECT learned_correction_id, segment_id FROM learned_correction_evidence"
                " WHERE learned_correction_id = ANY(:ids)"
            ),
            {"ids": [also_b, accepted]},
        ).all()
        assert [tuple(row) for row in evidence] == [(also_b, b_line)]


# ---- 11. blocked after the files are gone -----------------------------------


def test_purge_blocked_after_the_files_waits_and_the_reconciler_finishes_it(
    session_factory: sessionmaker[Session], tmp_path: Path
) -> None:
    from voxint.media.reconcile import reconcile_operations

    world = _seed_world(session_factory)
    files = [tmp_path / "a.wav", tmp_path / "prep" / "a.wav", tmp_path / "chunks" / "a-0.wav"]
    for path in files:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"RIFF")
    with session_factory() as session:
        owned = _owned_ids(session, [world.a.run_id])

    token = uuid.uuid4().hex
    with session_factory() as session:
        operation = plan_purge(session, world.a.media_id, token)
        session.commit()
        build_manifest(session, operation)
        session.commit()
        # Something starts using A between planning and the database step.
        job = _new(
            session,
            "cleanup_jobs",
            pipeline_run_id=world.a.run_id,
            status="running",
            cancel_requested=False,
            config="{}",
            source_content_hash=_HASH,
            started_at=_now(session),
        )
        session.commit()
        execute_purge(session, tmp_path, operation, token)
        operation_id = operation.id

    assert not any(path.exists() for path in files)
    with session_factory() as session:
        assert _segments_of(session, world.a.run_id) == 2
        op = session.execute(
            text(
                "SELECT state, error_code, attempt_count, next_attempt_at > now() AS later"
                " FROM media_operations WHERE id = :o"
            ),
            {"o": operation_id},
        ).one()
        assert (op.state, op.error_code, op.attempt_count, op.later) == (
            "awaiting_retry",
            "purge_blocked",
            1,
            True,
        )
        session.execute(
            text("UPDATE cleanup_jobs SET status = 'failed', finished_at = now() WHERE id = :j"),
            {"j": job},
        )
        session.execute(
            text(
                # Time passes: the backoff and the first attempt's lease lapse.
                "UPDATE media_operations SET next_attempt_at = now() - interval '1 minute',"
                " lease_expires_at = now() - interval '1 minute' WHERE id = :o"
            ),
            {"o": operation_id},
        )
        session.commit()

    reconcile_operations(session_factory, tmp_path, batch_limit=10)

    with session_factory() as session:
        state = session.execute(
            text("SELECT state FROM media_operations WHERE id = :o"), {"o": operation_id}
        ).scalar_one()
        assert state == "completed"
        assert _leftovers(session, owned) == {}


def test_library_notice_says_a_waiting_purge_finishes_by_itself(
    session_factory: sessionmaker[Session], tmp_path: Path
) -> None:
    settings = Settings(voxint_user=CREDS[0], voxint_password=CREDS[1], media_root=tmp_path)
    client = TestClient(create_app(settings=settings, session_factory=session_factory))
    client.auth = CREDS
    seed_onboarded(session_factory)

    page = client.get("/media?trashed=1&empty_trash_done=1&purge_waiting=1")
    assert page.status_code == 200
    assert (
        "1 file not finished yet. Voxint keeps deleting them by itself, and they"
        " leave the trash once done." in page.text
    )
