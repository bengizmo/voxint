"""Keep the search index's speaker names in step with a speaker rename.

``segment_embeddings.speaker_label`` is a copy of the attributed speaker name
of the paragraph each chunk came from. It never enters a vector (only
``chunk_text`` is embedded) and no query filters or matches on it, but search
results, the command palette, the meaning map and the legacy search page all
show it. A rename that left it alone would show the old name there until the
next re-index.

Chunks carry no speaker id, so a rename cannot be applied by matching the old
name: one recording can show "Voice 7" for two different voices (#846). This
module instead resolves the transcript before and after the rename and
rewrites a chunk's label only when the two readings line up exactly:

- the same paragraphs, with the same times, text and rendering, differing only
  in their speaker (a rename can merge or split paragraphs when neighbours end
  up with equal names; such a run is left to the next re-index);
- every paragraph's time span unique, so a chunk maps to one paragraph;
- every chunk in the run's index mapping, in order, to a paragraph whose
  speaker before the rename is the chunk's current label (so the index really
  reflects the state being renamed).

Anything else is skipped and keeps its old labels until ``voxint embed
backfill`` (or the next automatic re-index) rebuilds it. The vectors are
untouched either way. The run's stamped ``source_content_hash`` is left as it
is: it records what that job read.
"""

import uuid
from collections.abc import Iterable, Mapping

from sqlalchemy import select, update
from sqlalchemy.orm import Session

from voxint.db.models import SegmentEmbedding
from voxint.embeddings.chunking import ParagraphInput
from voxint.embeddings.onnx_embedder import EMBEDDING_SPACE
from voxint.enrichment.producers.segment_embeddings import (
    EmbeddingError,
    EmbeddingSource,
    load_embedding_source,
)

__all__ = ["EmbeddingSource", "indexed_runs", "relabel", "snapshot_sources"]


def indexed_runs(session: Session, run_ids: Iterable[uuid.UUID]) -> set[uuid.UUID]:
    """The given runs (the recordings the speaker is attributed in) that have
    an index. Runs that merely show the same name for another voice (#846) are
    not the speaker's and are left alone, which also keeps the work bounded by
    the rename's own reach, not by the library's size."""
    ids = set(run_ids)
    if not ids:
        return set()
    rows = session.scalars(
        select(SegmentEmbedding.pipeline_run_id)
        .where(
            SegmentEmbedding.embedding_space == EMBEDDING_SPACE,
            SegmentEmbedding.pipeline_run_id.in_(ids),
        )
        .distinct()
    )
    return set(rows)


def snapshot_sources(
    session: Session, run_ids: Iterable[uuid.UUID]
) -> dict[uuid.UUID, EmbeddingSource]:
    """Resolve each run's indexed transcript before the rename."""
    sources: dict[uuid.UUID, EmbeddingSource] = {}
    for run_id in run_ids:
        try:
            sources[run_id] = load_embedding_source(session, run_id)
        except EmbeddingError:
            continue
    return sources


def _shape(para: ParagraphInput) -> tuple[float, float, str, str]:
    return (para.start_seconds, para.end_seconds, para.text, para.text_rendering)


def relabel(session: Session, before: Mapping[uuid.UUID, EmbeddingSource]) -> set[uuid.UUID]:
    """Rewrite chunk speaker labels for every run whose readings line up.

    Call after the rename is flushed. Returns the runs that were rewritten.
    """
    rewritten: set[uuid.UUID] = set()
    for run_id, old in before.items():
        try:
            new = load_embedding_source(session, run_id)
        except EmbeddingError:
            continue
        if len(old.paragraphs) != len(new.paragraphs):
            continue
        if any(_shape(a) != _shape(b) for a, b in zip(old.paragraphs, new.paragraphs, strict=True)):
            continue
        spans = [(p.start_seconds, p.end_seconds) for p in old.paragraphs]
        if len(set(spans)) != len(spans):
            continue
        if all(a.speaker == b.speaker for a, b in zip(old.paragraphs, new.paragraphs, strict=True)):
            continue
        chunks = session.execute(
            select(
                SegmentEmbedding.id,
                SegmentEmbedding.start_seconds,
                SegmentEmbedding.end_seconds,
                SegmentEmbedding.speaker_label,
            )
            .where(
                SegmentEmbedding.pipeline_run_id == run_id,
                SegmentEmbedding.embedding_space == EMBEDDING_SPACE,
            )
            .order_by(SegmentEmbedding.generation, SegmentEmbedding.chunk_index)
        ).all()
        if not chunks:
            continue
        updates: list[tuple[uuid.UUID, str | None]] = []
        cursor = 0
        aligned = True
        for chunk in chunks:
            while cursor < len(spans) and spans[cursor] != (chunk.start_seconds, chunk.end_seconds):
                cursor += 1
            if (
                cursor == len(spans)
                or (old.paragraphs[cursor].speaker or None) != chunk.speaker_label
            ):
                aligned = False
                break
            target = new.paragraphs[cursor].speaker or None
            if target != chunk.speaker_label:
                updates.append((chunk.id, target))
        if not aligned or not updates:
            continue
        for chunk_id, target in updates:
            session.execute(
                update(SegmentEmbedding)
                .where(SegmentEmbedding.id == chunk_id)
                .values(speaker_label=target)
            )
        rewritten.add(run_id)
    session.flush()
    return rewritten
