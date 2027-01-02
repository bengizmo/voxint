"""Transcript-island payload assembly shared by the run and review transcripts.

Builds the props, per-segment shapes, and reconcile payload the React
transcript islands hydrate from, plus the split/correction lookups those
shapes need and the label universe both transcript surfaces render. Used by
the run transcript (routers/legacy_runs.py) and the review transcript and
mutations (routers/legacy_review.py), so it lives in a neutral module none
of them own.

Moved verbatim from ``api/app.py`` in the P0b router decomposition (#151).
"""

from __future__ import annotations

import logging
import uuid
from collections.abc import Mapping, Sequence
from typing import Any

from fastapi import Request
from fastapi.responses import JSONResponse
from sqlalchemy import select
from sqlalchemy.orm import Session

from voxint.adjudication.corrections_view import (
    DeclaredRuleIndex,
    build_declared_rule_index,
    resolve_segment_provenance,
)
from voxint.adjudication.naming import placeholder_speaker_ids
from voxint.adjudication.review_state import verified_progress
from voxint.adjudication.slots import (
    READ_SNAPSHOT_KEY,
    holds_run_lock,
    lock_run,
    read_rematch_state,
)
from voxint.adjudication.split_join import pieces_tokens, split_revisions
from voxint.adjudication.splits import ACTIVE_CUT, child_ranges
from voxint.adjudication.transcript import TranscriptLine, TranscriptText, attributed_transcript
from voxint.adjudication.turns import (
    LineKey,
    SegmentTurnSlice,
    attributed_turns,
    segment_turn_slices,
)
from voxint.api.missed_speech import island_windows, run_missed_speech
from voxint.api.playback import PlaybackCapability
from voxint.api.speaker_colors import run_label_universe, speaker_palette
from voxint.config import Settings
from voxint.db.models import (
    DiarizationTurn,
    PipelineRun,
    SegmentReviewState,
    SegmentSplitBoundary,
    TranscriptSegment,
)
from voxint.enrichment.outline import build_outline
from voxint.media.peaks import peaks_artifact_row
from voxint.speakers.roster import active_speakers

logger = logging.getLogger(__name__)


def _wants_island_json(request: Request) -> bool:
    """True only when the caller explicitly asks for JSON (the island's ``apiFetch``
    sets ``Accept: application/json``). Unlike ``not _wants_html``, this is a
    POSITIVE signal: the htmx labels workbench and the default ``*/*`` test client
    stay on the server-rendered path, so a route that also serves the island keeps
    its HTML-fragment contract byte-identical for every non-island caller."""
    return "application/json" in request.headers.get("accept", "")


# Capability reason codes meaning GET /media would not serve bytes at all (as
# opposed to a present-but-untrusted timeline). Mirrors MEDIA_UNAVAILABLE_CODES
# in frontend/src/components/PlaybackControls.tsx.
_MEDIA_UNAVAILABLE_CODES = frozenset({"media_missing", "media_reclaimed", "media_unservable"})


def speaker_choices(session: Session) -> list[dict[str, Any]]:
    """The active roster as the editor's pickers read it.

    ``placeholder`` marks an unnamed auto-enrolled voice (``Voice N``, see
    :func:`~voxint.adjudication.naming.placeholder_speaker_ids`), so a picker can
    leave out another recording's placeholders instead of offering a "Voice 2"
    that is not this recording's Voice 2.
    """
    speakers = active_speakers(session)
    placeholders = placeholder_speaker_ids(session, speakers)
    return [
        {
            "id": str(sp.id),
            "displayName": sp.display_name,
            "placeholder": sp.id in placeholders,
        }
        for sp in speakers
    ]


ExportTurns = Mapping[LineKey, tuple[SegmentTurnSlice, ...]]


def export_turn_slices(session: Session, run_id: uuid.UUID) -> ExportTurns:
    """Where the export's speaker turns give a line to other voices (#742, #901).

    The same word-level projection the exports and read mode use, over the
    corrected text the editor shows, so the editor can say what an export of
    that line will print. Read-only: nothing here writes a ruling.
    """
    return segment_turn_slices(
        attributed_turns(session, run_id, text=TranscriptText.CORRECTED)
    )


def _transcript_island_props(
    session: Session,
    run_id: uuid.UUID,
    lines: list[TranscriptLine],
    palette: dict[str, int],
    capability: PlaybackCapability,
    settings: Settings,
    export_turns: ExportTurns | None = None,
) -> dict[str, Any]:
    """Shared island props for the linear transcript surfaces (issues #48/#50/#53).

    Both the read-only ``transcript-player`` and the claim-gated ``review-stepper``
    read the SAME per-segment shape, so the hydrated island and the JS-off
    fallback flag/color identically and a segment's write id never drifts between
    the display and the review loop.
    """
    # Waveform strip (issue #57): the strip's colored regions come from the
    # DIARIZATION TURNS, not the transcript segments — a segment carries only
    # its dominant-overlap label, which is not an honest who-spoke-when map
    # (it hides overlaps and untranscribed speech). Same palette as the list
    # badges, so the colors can never disagree.
    turn_rows = session.execute(
        select(
            DiarizationTurn.start_seconds,
            DiarizationTurn.end_seconds,
            DiarizationTurn.label,
            DiarizationTurn.overlap,
        )
        .where(DiarizationTurn.pipeline_run_id == run_id)
        .order_by(DiarizationTurn.start_seconds, DiarizationTurn.turn_index)
    ).all()
    # peaksUrl is server-owned truth like mediaUrl: non-null only when the peaks
    # route could actually answer 200 — either the WAV is servable (a first
    # request computes the envelope) OR it was formally RECLAIMED and a cached
    # envelope survives (served unverified, by design). A cached row does NOT
    # rescue media_missing/media_unservable: with no reclamation stamp the route
    # cannot verify the (absent/unopenable) WAV, so it fails closed to 404/410 —
    # emitting the URL there would make the island fetch on a loop. Any capability
    # reason not about media servability (a bad timeline) still leaves the
    # amplitude route answerable, so it does not gate peaksUrl.
    reason_codes = {r.code for r in capability.reasons}
    media_unavailable = bool(reason_codes & _MEDIA_UNAVAILABLE_CODES)
    reclaimed_with_cache = (
        "media_reclaimed" in reason_codes
        and peaks_artifact_row(session, run_id) is not None
    )
    peaks_available = not media_unavailable or reclaimed_with_cache
    # The run's frozen pack, resolved once for every segment's correction
    # provenance (#83) — read-time, from the immutable per-run snapshot.
    rule_index = _load_run_rule_index(session, run_id)
    return {
        "runId": str(run_id),
        "mediaUrl": f"/media/{run_id}",
        "peaksUrl": f"/media/{run_id}/peaks" if peaks_available else None,
        "capability": capability.to_props(),
        "turns": [
            {
                "start": start,
                "end": end,
                "paletteIndex": palette.get(label),
                "overlap": overlap,
                "label": label,
            }
            for start, end, label, overlap in turn_rows
        ],
        # Low-confidence triage threshold (issue #53): the island and the JS-off
        # fallback compare against the SAME server setting, so they flag
        # identically. A segment with confidence None is never flagged.
        "lowConfidenceThreshold": settings.review_low_confidence_threshold,
        # "Possible missed speech" (#837): the windows the whisper service's
        # check flagged on a vocabulary run, on the original timeline. The
        # islands mark the lines that overlap one when they render, so splits
        # and merges keep the marks honest. Empty when nothing was flagged or
        # the check did not run.
        "missedSpeechWindows": island_windows(run_missed_speech(session, run_id)),
        "segments": _island_segments(
            session, run_id, lines, palette, rule_index, export_turns
        ),
        # Navigable outline (issue #87): grounded entity-mention jump targets plus
        # inert summary/topics context. Read-only navigation, so it rides in the
        # SHARED props both surfaces build; only the review-stepper renders the
        # panel today. The client resolves each target's startSeconds to a current
        # line at click time (segment ordinals can diverge from rendered lines
        # after a split), so no line index is baked here.
        "outline": build_outline(session, run_id, settings),
    }


def _load_run_rule_index(
    session: Session, run_id: uuid.UUID
) -> DeclaredRuleIndex | None:
    """The run's frozen domain-pack snapshot resolved into a declared-rule index
    for read-time provenance (#83), or ``None`` when the run is gone or its
    snapshot is absent/corrupt.

    Reads the ``domain_pack`` snapshot column DIRECTLY and hands it to
    :func:`build_declared_rule_index` — never through ``domain_pack_from_snapshot``,
    which would degrade a NULL/corrupt snapshot to the current default pack and
    fabricate declarations this run never had.
    """
    run = session.get(PipelineRun, run_id)
    if run is None:
        return None
    return build_declared_rule_index(run.domain_pack)


def _island_segment(
    ln: TranscriptLine,
    palette: dict[str, int],
    rule_index: DeclaredRuleIndex | None = None,
    export_turns: ExportTurns | None = None,
    *,
    split_revision: str | None = None,
    pieces_token: str | None = None,
) -> dict[str, Any]:
    """One transcript line as the island's per-segment shape — the ONE builder the
    hydrated props and the split-route response share, so a page reload and a live
    split can never disagree on a segment's fields.

    ``sourceSegmentId`` is the immutable PARENT id (issue #59): the verify / correct
    / split write target, identical to ``segmentId`` for an unsplit line and shared
    across a split parent's derived children. ``reviewTarget`` is true on exactly
    one line per parent — the queue entry — so the N-of-M loop counts one target
    per parent and never double-counts children.

    ``corrections`` (#83) carries deterministic domain-pack correction provenance.
    It is a whole-segment concern: a split child (``word_start`` set) never
    carries it (the parent's spans address its full enhanced text, not a child
    slice), and ``correction_trace`` is ``None`` there anyway (a corrected segment
    is never split). The raw ASR text is deliberately not in this payload (#674):
    the editor has no raw compare, and the raw variant stays available in the
    reading view and the export menu.

    ``exportTurns`` (#742) lists each speaker's share of a line that the
    export's speaker turns give to other voices, or is None. A whole line
    carries it when its words hold two or more voices. A split piece with no
    speaker ruling of its own and none on its line is projected over its own
    words (#901), so it carries it when those words hold any voice other than
    the piece's own (#935: usually two or more, since the piece already shows
    the voice that speaks most of its words).

    ``label`` and ``paletteIndex`` are the line's effective voice: on a split
    piece with no ruling, the voice that speaks most of its words (#935), which
    the rail's line counts and ``lineOwners`` read.

    On a split piece (issue #833), ``lineSpeaker`` is the line's speaker: the
    whole-line ruling's when there is one (what the picker names then), else
    the line's diarization voice. ``splitRevision`` is the line's revision a
    join sends back. ``splitRevision`` is also set on a whole line that still has an active cut
    (re-enhanced since the split, so it renders whole); both are None on a line
    that was never split or has been joined.
    """
    is_split_child = ln.word_start is not None
    slices = (
        export_turns.get((ln.segment_id, ln.word_start))
        if export_turns is not None and ln.segment_id is not None
        else None
    )
    # Operator edit supersedes pipeline provenance (#83): once the operator saves
    # their own text (`corrected`), the domain-pack trace's spans address the
    # PIPELINE-enhanced text, not the operator-effective text now shown — so the
    # "corrected by domain pack" marker would be stale and misleading. The client
    # clears it locally on a /text save, but the SERVER must own the rule too, or a
    # page reload (and any whole-run reconcile via /split or /relabel, which reuse
    # this builder) resurrects the stale marker.
    corrections = (
        None
        if is_split_child or ln.corrected
        else resolve_segment_provenance(
            ln.correction_trace, ln.corrector_version, rule_index
        )
    )
    return {
        "start": ln.start_seconds,
        "end": ln.end_seconds,
        "speaker": ln.speaker,
        "text": ln.text,
        "label": ln.diarization_label,
        "confidence": ln.confidence,
        # None short-circuits (palette is keyed on real labels only); keeps mypy
        # happy without changing the value (get(None) → None).
        "paletteIndex": (
            palette.get(ln.diarization_label) if ln.diarization_label is not None else None
        ),
        # Per-segment review state (issues #53/#58). segmentId is the write target
        # for verify/correct; verified/corrected drive the verify-and-advance loop
        # and the "edited" badge. None segmentId (a synthetic/blank line) is simply
        # never a review target.
        "segmentId": (str(ln.segment_id) if ln.segment_id is not None else None),
        "verified": ln.verified,
        "corrected": ln.corrected,
        # Split provenance (issue #59): the parent write target + the single
        # queue-entry flag. sourceSegmentId == segmentId for an unsplit line.
        "sourceSegmentId": (
            str(ln.source_segment_id) if ln.source_segment_id is not None else None
        ),
        "reviewTarget": ln.review_target,
        # Word-range coordinates of a split child (issue #59 slice 3): what the
        # per-child reassign picker posts to /relabel to scope a ruling to this
        # child. Both None on unsplit and synthetic lines.
        "wordStart": ln.word_start,
        "wordEnd": ln.word_end,
        # The child's OWN range-override speaker id (None ⇒ inheriting): the picker
        # binds its <select> to this so it shows a child-scoped assignment only when
        # one exists, never an inherited speaker mislabeled as a child ruling.
        "wordRangeSpeakerId": (
            str(ln.word_range_speaker_id) if ln.word_range_speaker_id is not None else None
        ),
        # The whole-segment override's speaker id (None when the line follows
        # its label): how the editor maps a line to a speaker (#846).
        "segmentSpeakerId": (
            str(ln.segment_speaker_id) if ln.segment_speaker_id is not None else None
        ),
        "lineSpeaker": ln.line_speaker if is_split_child else None,
        "splitRevision": split_revision,
        # A split piece's review-row revision (slice 3; 0 with no row), sent
        # back with ``splitRevision`` by the piece's text and verify routes.
        # None on whole lines.
        "pieceRevision": ln.piece_revision if is_split_child else None,
        # A split piece's own verified mark (slice 3). ``verified`` on the
        # line's first piece (its review target) says whether every piece is
        # verified instead. None on whole lines.
        "pieceVerified": ln.piece_verified if is_split_child else None,
        # The line's pieces token (slice 3, split_join.pieces_tokens): what
        # the line's verify and its joins send back, so a piece another tab
        # changed since is refused. Set wherever ``splitRevision`` is.
        "piecesToken": pieces_token,
        # Deterministic domain-pack correction provenance (#83): which pack/rule
        # produced each edit, or an honest unavailable state; None when no rule
        # materially fired (or on a split child). Never a text diff — driven by the
        # persisted trace (trace_has_entries) alone.
        "corrections": corrections,
        "exportTurns": (
            [
                {"speaker": part.speaker, "text": part.text, "start": part.start_seconds}
                for part in slices
            ]
            if slices
            else None
        ),
    }


def _run_island_segments(
    session: Session, run_id: uuid.UUID, lines: Sequence[TranscriptLine] | None = None
) -> list[dict[str, Any]]:
    """The run's island segment payload (issue #59) — CORRECTED variant, split
    parents expanded — for a live write to reconcile the console against server
    truth. Same builder as hydration, so a split response and a page reload agree.
    A caller that already walked the CORRECTED transcript passes its ``lines``."""
    palette = speaker_palette(run_label_universe(session, run_id))
    if lines is None:
        lines = attributed_transcript(session, run_id, text=TranscriptText.CORRECTED)
    rule_index = _load_run_rule_index(session, run_id)
    export_turns = export_turn_slices(session, run_id)
    return _island_segments(session, run_id, lines, palette, rule_index, export_turns)


def _island_segments(
    session: Session,
    run_id: uuid.UUID,
    lines: Sequence[TranscriptLine],
    palette: dict[str, int],
    rule_index: DeclaredRuleIndex | None,
    export_turns: ExportTurns | None,
) -> list[dict[str, Any]]:
    """Every line's island shape, with the run's split revisions batch-loaded
    (issue #833) so a join can be refused when the line changed since. A line
    with an active cut carries its revision even when it renders whole (its
    text was re-enhanced since the split), so it can still be joined."""
    revisions = split_revisions(session, run_id)
    tokens = pieces_tokens(session, run_id) if revisions else {}
    return [
        _island_segment(
            ln,
            palette,
            rule_index,
            export_turns,
            split_revision=(
                revisions.get(ln.source_segment_id) if ln.source_segment_id is not None else None
            ),
            pieces_token=(
                tokens.get(ln.source_segment_id) if ln.source_segment_id is not None else None
            ),
        )
        for ln in lines
    ]


def begin_read_snapshot(session: Session) -> None:
    """Make the rest of the request one REPEATABLE READ snapshot.

    The editor state a page or a refetch returns (lines, split revisions,
    pieces tokens, progress) must come from one database state: read without
    the run lock, a piece write committing between the text read and the
    token read would pair old text with a token that already covers the edit
    (slice 3). Ends the current transaction first, so call it before the
    reads and only in a request with nothing to write before it."""
    session.commit()
    _start_snapshot(session)


def begin_refusal_snapshot(session: Session) -> None:
    """For a refusal that wrote nothing and answers with the editor state:
    roll back whatever the request read (a lock it took included), then read
    the answer in a fresh REPEATABLE READ snapshot."""
    session.rollback()
    _start_snapshot(session)


def _start_snapshot(session: Session) -> None:
    session.connection(execution_options={"isolation_level": "REPEATABLE READ"})
    session.info[READ_SNAPSHOT_KEY] = True


def ensure_read_snapshot(session: Session, run_id: uuid.UUID) -> None:
    """Make sure the editor state built next is consistent, by an explicit
    rule rather than by guessing from the transaction (slice 3):

    - between transactions (the route committed first), it starts a
      REPEATABLE READ snapshot;
    - in a snapshot, or in a transaction that locked the run row FOR UPDATE
      (``verify_claim(..., for_update=True)`` or :func:`lock_run`), nothing
      is needed: every piece writer takes that lock first;
    - in any other transaction it takes the run lock now, so no piece write
      can commit while the state is built."""
    if not session.in_transaction():
        _start_snapshot(session)
        return
    if session.info.get(READ_SNAPSHOT_KEY) or holds_run_lock(session, run_id):
        return
    lock_run(session, run_id)


def _run_reconcile_response(
    session: Session, run_id: uuid.UUID, *, undo: Mapping[str, str | int] | None = None
) -> JSONResponse:
    """The whole-run island reconcile — every segment (split parents expanded) plus
    the run's N-of-M counter — the shape a STRUCTURAL write returns so the console
    adopts server truth wholesale rather than patching one line. Shared by /split
    and the island /relabel path (a reassignment changes a child's speaker string,
    which a per-segment patch cannot express, so both re-render the whole run).
    ``undo`` rides along for a fresh relabel (issue #573). The run's
    ``rematchSeq`` rides too (#935): the caller holds the run lock, and the
    console refetches its labels when the value is newer than its own."""
    ensure_read_snapshot(session, run_id)
    verified_n, total = verified_progress(session, run_id)
    payload: dict[str, Any] = {
        "segments": _run_island_segments(session, run_id),
        "progress": {"verified": verified_n, "total": total},
        **read_rematch_state(session, run_id).to_json(),
    }
    if undo is not None:
        payload["undo"] = dict(undo)
    return JSONResponse(payload)


def _segment_is_split(session: Session, segment_id: uuid.UUID) -> bool:
    """Whether a segment carries at least one operator split boundary (issue #59)."""
    return (
        session.execute(
            select(SegmentSplitBoundary.id)
            .where(SegmentSplitBoundary.parent_segment_id == segment_id, ACTIVE_CUT)
            .limit(1)
        ).first()
        is not None
    )


def _segment_child_ranges(
    session: Session, segment: TranscriptSegment
) -> set[tuple[int, int]]:
    """See :func:`voxint.adjudication.splits.child_ranges`."""
    return child_ranges(session, segment)


def _segment_is_corrected(session: Session, segment_id: uuid.UUID) -> bool:
    """Whether a segment has operator-corrected text (issues #58/#59)."""
    row = session.get(SegmentReviewState, segment_id)
    return row is not None and row.corrected_text is not None

