"""Corpus exploration queries: KWIC concordance and term statistics."""

from __future__ import annotations

import hashlib
import logging
import re
import uuid
from collections.abc import Callable, Collection, Iterable, Sequence
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Literal

from sqlalchemy import Date as SQLDate
from sqlalchemy import and_, case, cast, delete, func, or_, select, true
from sqlalchemy.orm import Session, aliased

from voxint.adjudication.resolver import active_label_ruling, newest_in_scope
from voxint.adjudication.review_scope import (
    is_current_run,
    media_shown,
    newer_completed_run_exists,
    run_media_shown,
)
from voxint.adjudication.splits import ACTIVE_CUT, WORD_TIME_TOLERANCE
from voxint.adjudication.voice_names import LineRef, line_names
from voxint.api.presentation import friendly_media_label, title_from_snapshot
from voxint.api.term_stats import TermStat, compute_tfidf, source_hash
from voxint.db import search
from voxint.db.models import (
    AdjudicationDecision,
    AnnotationTag,
    AnnotationTagLink,
    AssignmentMethod,
    CorpusAnalysisArtifact,
    CorpusAnalysisArtifactKind,
    Decision,
    DiarizationTurn,
    MediaFolder,
    MediaItem,
    MediaSourceMetadata,
    PipelineRun,
    SegmentReviewState,
    SegmentSplitBoundary,
    SpeakerAssignment,
    TranscriptAnnotation,
    TranscriptSegment,
)
from voxint.speakers.roster import alias_ids, canonicalize, merge_map

logger = logging.getLogger(__name__)

# ts_headline marks every matched lexeme across the whole line (HighlightAll),
# with private-use sentinels a transcript never contains, so the hit span and
# its context are cut in Python from the full text rather than from a
# fragment Postgres chose (a fragment can start at the hit and drop the words
# before it, #880).
_HL_START = "\ue000"
_HL_STOP = "\ue001"
_HEADLINE_OPTIONS = f"StartSel={_HL_START}, StopSel={_HL_STOP}, HighlightAll=true"

# Words of context kept on each side of the hit.
CONTEXT_WORDS = 8

# The exact-phrase path has no index to lean on (no pg_trgm), so it reads at
# most this many matching lines; the count then reads "N or more".
PHRASE_SCAN_CAP = 2000

# Under a speaker filter the capped scan reads lines in result order, as many
# as could still settle the count, and never fewer than this per batch.
PHRASE_SCAN_MIN_BATCH = 200

# A longer query is never a phrase anyone remembers word for word; it keeps
# plain word search only.
_MAX_PHRASE_WORDS = 32

_WORD_RE = re.compile(r"\w+(?:['\u2019]\w+)*")

MatchMode = Literal["words", "phrase"]


@dataclass
class KWICRow:
    """One concordance hit."""

    left_context: str
    hit: str
    right_context: str
    # The voice's name as its recording shows it (#880): the transcript's
    # rule, through VoiceNames, so an auto-saved voice reads "Voice 6" here
    # as it does in the recording, not its speakers-list "Voice 1".
    speaker_name: str | None
    speaker_id: uuid.UUID | None
    run_id: uuid.UUID
    media_title: str
    segment_id: uuid.UUID
    start_seconds: float
    confidence: float | None
    suspect: bool
    # Where an unnamed auto-saved voice shown by its recording's own number
    # was saved, when that is another recording ("Voice 1 in e-5min.wav",
    # #935), else None.
    speaker_saved_from: str | None = None
    # The resolved speaker's speakers-list name, the same in every recording,
    # or None when the line has no speaker (the CSV's speaker_list_name).
    speaker_list_name: str | None = None
    # Every piece's speaker, for a split line whose hit cannot be placed.
    piece_speakers: frozenset[uuid.UUID] = frozenset()
    # Where the hit starts in the line's text, when known: it places the hit
    # in a split line's piece even where its context repeats. Not shown.
    hit_offset: int | None = None


@dataclass
class KWICFilters:
    query: str = ""
    project_id: uuid.UUID | None = None
    speaker_id: uuid.UUID | None = None
    date_from: date | None = None
    date_to: date | None = None
    low_confidence_only: bool = False
    suspect_only: bool = False


@dataclass
class KWICResult:
    rows: list[KWICRow] = field(default_factory=list)
    total: int = 0
    query: str = ""
    filters: KWICFilters | None = None
    # "words": full-text word search (stemmed, common words ignored).
    # "phrase": the query's exact words in order, matched against the text.
    match_mode: MatchMode = "words"
    # True when the exact-phrase path stopped at PHRASE_SCAN_CAP lines.
    total_capped: bool = False


def _phrase_words(query: str) -> list[str] | None:
    """The query's words when it reads as a phrase, else ``None``.

    A phrase is plain words (``I had one question``) or one quoted phrase
    (``"had one question"``). A query using the search syntax (an extra quote,
    a ``-word`` exclusion, ``or``) is not a phrase: its meaning lives in the
    full-text operators, so it keeps plain word search.
    """
    text = query.strip()
    quoted = _is_quoted_phrase(text)
    if quoted:
        text = text[1:-1]
    elif '"' in text:
        return None
    words = _WORD_RE.findall(text)
    if not words or len(words) > _MAX_PHRASE_WORDS:
        return None
    # Inside one quoted phrase every word is literal ("to be or not to be").
    if not quoted and (
        any(tok.startswith("-") for tok in text.split())
        or any(word.lower() == "or" for word in words)
    ):
        return None
    return words


def _is_quoted_phrase(query: str) -> bool:
    text = query.strip()
    return text.count('"') == 2 and text.startswith('"') and text.endswith('"')


def _apostrophes(word: str, any_apostrophe: str) -> str:
    return word.replace("'", any_apostrophe).replace("\u2019", any_apostrophe)


def _pg_phrase_pattern(words: list[str]) -> str:
    """A Postgres ARE matching the words in order, as whole words, any spacing
    or punctuation between them (``\\m``/``\\M`` are its word boundaries)."""
    parts = [_apostrophes(word, "['\u2019]") for word in words]
    return r"\m" + r"[^[:alnum:]_]+".join(parts) + r"\M"


def _py_phrase_pattern(words: list[str]) -> re.Pattern[str]:
    """The same phrase as :func:`_pg_phrase_pattern`, for locating the hit."""
    parts = [_apostrophes(re.escape(word), "['\u2019]") for word in words]
    # \W excludes the underscore, as the Postgres gap class does.
    return re.compile(r"(?<!\w)" + r"\W+".join(parts) + r"(?!\w)", re.IGNORECASE)


def _headline_spans(
    headline: str, exclude: Sequence[tuple[int, int]] = ()
) -> tuple[str, list[tuple[int, int]]]:
    """The plain text of a HighlightAll headline and its hit spans, in order.

    Marks overlapping an ``exclude`` span (an exact occurrence already taken)
    are dropped. Neighbouring marked lexemes separated only by spaces or
    punctuation then merge into one span, so ``budget questions`` highlights
    as one hit.
    """
    plain: list[str] = []
    spans: list[tuple[int, int]] = []
    pos = 0
    start: int | None = None
    for char in headline:
        if char == _HL_START:
            start = pos
        elif char == _HL_STOP:
            if start is not None:
                spans.append((start, pos))
            start = None
        else:
            plain.append(char)
            pos += 1
    text = "".join(plain)
    spans = [
        (start, end) for start, end in spans
        if all(end <= s or start >= e for s, e in exclude)
    ]
    merged: list[tuple[int, int]] = []
    for span_start, span_end in spans:
        if merged:
            gap = text[merged[-1][1]:span_start]
            if gap and re.fullmatch(r"[\W_]+", gap):
                merged[-1] = (merged[-1][0], span_end)
                continue
        merged.append((span_start, span_end))
    return text, merged


def _trim_left(text: str) -> str:
    words = text.split()
    if len(words) > CONTEXT_WORDS:
        return "… " + " ".join(words[-CONTEXT_WORDS:])
    return " ".join(words)


def _trim_right(text: str) -> str:
    words = text.split()
    if len(words) > CONTEXT_WORDS:
        return " ".join(words[:CONTEXT_WORDS]) + " …"
    return " ".join(words)


@dataclass(frozen=True)
class _Cut:
    """One hit of a line: its KWIC parts, and where the hit starts in the
    line's text (None when the hit came from a headline whose text differs)."""

    parts: tuple[str, str, str]
    offset: int | None


def _kwic_cuts(text: str, headline: str | None, phrase: re.Pattern[str] | None) -> list[_Cut]:
    """Every hit of one line, the exact phrase's first.

    The exact phrase's occurrences come first (so ``had one question``
    highlights all three words, though word search ignores "had"), then the
    full-text marks that overlap none of them: a stemmed hit (``budgets`` for
    ``budget``) is a hit too, and may be the one a filtered speaker says. A
    line with no hit span gives one cut with an empty hit.
    """
    spans: list[tuple[int, int]] = []
    if phrase is not None:
        spans = [found.span() for found in phrase.finditer(text)]
    located = True
    if headline is not None:
        plain, marks = _headline_spans(headline, exclude=spans)
        if plain == text:
            spans = [*spans, *marks]
        elif not spans:
            # Offsets into the headline's text do not place a hit in the
            # line's; the cut alone must then find it.
            text, spans, located = plain, marks, False
    if not spans:
        return [_Cut(("", "", _trim_right(text)), None)]
    return [
        _Cut(
            (_trim_left(text[:start]), text[start:end], _trim_right(text[end:])),
            start if located else None,
        )
        for start, end in spans
    ]


def _kwic_parts(
    text: str, headline: str | None, phrase: re.Pattern[str] | None
) -> tuple[str, str, str]:
    """A line's first hit (:func:`_kwic_cuts`)."""
    return _kwic_cuts(text, headline, phrase)[0].parts


def _cut_ref(row: Any, cut: _Cut) -> LineRef:
    return LineRef(row.run_id, row.segment_id, cut.parts, offset=cut.offset)


def _speaker_hits(
    session: Session, filters: KWICFilters, split_stmt: Any, phrase: re.Pattern[str] | None
) -> dict[uuid.UUID, _Cut]:
    """The split lines (``split_stmt``, the first pass of :func:`_scoped_rows`)
    with a hit the filter speaker says, each with that hit's cut.

    Each hit is named as the transcript names its piece (:func:`line_names`),
    placed by its own offset, so two hits with the same context are told
    apart. A line keeps its first hit the speaker owns, so a line where
    another voice says the words first still shows the speaker's own hit.
    Every candidate is read, without a cap: a split line is a line someone
    cut, or a line of one recording's meetings, so the set stays small for
    one operator's library.
    """
    assert filters.speaker_id is not None
    wanted = canonicalize(filters.speaker_id, merge_map(session))
    return _verified_hits(session, wanted, session.execute(split_stmt), phrase)


def _verified_hits(
    session: Session, wanted: uuid.UUID, rows: Iterable[Any], phrase: re.Pattern[str] | None
) -> dict[uuid.UUID, _Cut]:
    """Of the split lines ``rows``, those with a hit ``wanted`` says, each with
    that hit's cut (:func:`_speaker_hits`)."""
    candidates = [
        (row, _kwic_cuts(row.text or "", getattr(row, "headline", None), phrase))
        for row in rows
    ]
    names = line_names(
        session,
        (_cut_ref(row, cut) for row, cuts in candidates for cut in cuts),
        locate=kwic_offset,
    )
    chosen: dict[uuid.UUID, _Cut] = {}
    for row, cuts in candidates:
        for cut in cuts:
            shown = names.get(_cut_ref(row, cut))
            if shown is not None and (
                shown.speaker_id == wanted or wanted in shown.piece_speakers
            ):
                chosen[row.segment_id] = cut
                break
    return chosen


def _scan_speaker_hits(
    session: Session,
    filters: KWICFilters,
    scan_stmt: Any,
    phrase: re.Pattern[str] | None,
    *,
    need: int,
    after: Callable[[Any], Any],
) -> dict[uuid.UUID, _Cut]:
    """:func:`_speaker_hits` for the capped phrase scan, read only as far as
    the result needs.

    ``scan_stmt`` (the ``scan_pass`` of :func:`_scoped_rows`, in result order,
    with a ``has_cut`` column) lists the lines the filtered result can hold:
    the unsplit ones it keeps and the split candidates. They are read in
    batches; each batch's candidates are verified together, and the scan
    stops once ``need`` lines are kept. The capped count reads no more than
    ``need`` lines and a page ends before the cap, so the lines behind that
    point change neither, and their candidates go unverified.

    Each batch starts after the last line read, by its place in the order
    (``after`` gives the predicate for a row), not at a row offset: a line
    that starts or stops matching between two batches then cannot shift a
    later candidate out of the scan.
    """
    assert filters.speaker_id is not None
    wanted = canonicalize(filters.speaker_id, merge_map(session))
    chosen: dict[uuid.UUID, _Cut] = {}
    kept = 0
    last: Any = None
    while kept < need:
        # Each line read adds at most one to the count, so a batch never
        # reads more than could still be needed, past a floor.
        size = max(need - kept, PHRASE_SCAN_MIN_BATCH)
        stmt = scan_stmt if last is None else scan_stmt.where(after(last))
        batch = session.execute(stmt.limit(size)).all()
        if batch:
            last = batch[-1]
        hits = _verified_hits(session, wanted, [row for row in batch if row.has_cut], phrase)
        for row in batch:
            if row.has_cut:
                cut = hits.get(row.segment_id)
                if cut is None:
                    continue
                chosen[row.segment_id] = cut
            kept += 1
            if kept == need:
                break
        if len(batch) < size:
            break
    return chosen


def _after_in_phrase_order(row: Any) -> Any:
    """Lines after ``row`` in the phrase path's order: newest run first, then
    run id, start time and segment id (a total order)."""
    return or_(
        PipelineRun.created_at < row.run_created_at,
        and_(
            PipelineRun.created_at == row.run_created_at,
            or_(
                PipelineRun.id > row.run_id,
                and_(
                    PipelineRun.id == row.run_id,
                    or_(
                        TranscriptSegment.start_seconds > row.start_seconds,
                        and_(
                            TranscriptSegment.start_seconds == row.start_seconds,
                            TranscriptSegment.id > row.segment_id,
                        ),
                    ),
                ),
            ),
        ),
    )


def kwic_search(
    session: Session,
    filters: KWICFilters,
    *,
    limit: int = 50,
    offset: int = 0,
) -> KWICResult:
    """Concordance search across the corpus, one row per matching line.

    Uses the effective transcript text: corrected > enhanced > raw.
    Resolves speaker identity through adjudication decisions.

    Matching (#880): a query runs as full-text word search (stemmed, the
    common words in the ``english`` stop list ignored, relevance order). It
    becomes an exact phrase match, the query's words in order over the line's
    text, when word search would ignore it or cannot match it as typed:

    - every word is a common one (``the``, ``I had``): word search would
      match nothing;
    - a quoted phrase contains a common word: word search would drop that
      word and match lines without the phrase, so the phrase is required on
      top of the word match;
    - word search finds nothing at all for a phrase of two or more words.

    The exact-phrase-only path scans the lines in scope with a regular
    expression (no index serves it), so it stops at :data:`PHRASE_SCAN_CAP`.

    Each hit's voice is named as its recording names it (#880), resolved once
    per distinct recording on the page.
    """
    aliases = (
        frozenset(alias_ids(session, filters.speaker_id))
        if filters.speaker_id is not None
        else frozenset()
    )
    result = _search(session, filters, limit=limit, offset=offset, aliases=aliases)
    result.rows = _name_voices(session, result.rows)
    if filters.speaker_id is not None:
        # The two passes of _scoped_rows already keep only lines (and, on a
        # split line, the hit) the speaker says, before the count and the
        # page. This check guards a line whose ruling changed between the
        # passes and the naming above; only then can a page come up short.
        wanted = canonicalize(filters.speaker_id, merge_map(session))
        result.rows = [row for row in result.rows if _speaks(row, wanted)]
    return result


def _speaks(row: KWICRow, speaker_id: uuid.UUID) -> bool:
    return row.speaker_id == speaker_id or speaker_id in row.piece_speakers


def kwic_offset(text: str, parts: tuple[str, str, str]) -> int | None:
    """Where the hit of a KWIC cut ``(left, hit, right)`` starts in ``text``:
    the one position whose cut, by :func:`_kwic_parts`' trimming, reads the
    same. None when no position or several do."""
    left, hit, right = parts
    if not hit:
        return None
    found: int | None = None
    at = text.find(hit)
    while at != -1:
        if _trim_left(text[:at]) == left and _trim_right(text[at + len(hit) :]) == right:
            if found is not None:
                return None
            found = at
        at = text.find(hit, at + 1)
    return found


def _ref(row: KWICRow) -> LineRef:
    return LineRef(
        row.run_id,
        row.segment_id,
        (row.left_context, row.hit, row.right_context),
        offset=row.hit_offset,
    )


def _name_voices(session: Session, rows: list[KWICRow]) -> list[KWICRow]:
    """Name each row's voice as its recording shows it. A row whose line was
    deleted after the search read it (a restart from transcription) has no
    name and is left out."""
    names = line_names(session, (_ref(row) for row in rows), locate=kwic_offset)
    kept: list[KWICRow] = []
    for row in rows:
        shown = names.get(_ref(row))
        if shown is None:
            continue
        kept.append(row)
        row.speaker_name = shown.name
        row.speaker_saved_from = shown.saved_from
        row.speaker_list_name = shown.list_name
        row.speaker_id = shown.speaker_id
        row.piece_speakers = shown.piece_speakers
    return kept


def _search(
    session: Session,
    filters: KWICFilters,
    *,
    limit: int,
    offset: int,
    aliases: frozenset[uuid.UUID],
) -> KWICResult:
    query_text = filters.query.strip()
    if not query_text:
        return KWICResult(query=filters.query, filters=filters)

    words = _phrase_words(query_text)
    tsquery = search.ts_query(query_text)
    nodes, ignored = _query_shape(session, query_text, words or [])

    if words is not None and nodes == 0:
        return _phrase_search(
            session, filters, words, limit=limit, offset=offset, aliases=aliases
        )
    if nodes == 0:
        return KWICResult(query=filters.query, filters=filters)

    require_phrase = words is not None and _is_quoted_phrase(query_text) and ignored > 0
    result = _word_search(
        session,
        filters,
        tsquery,
        words,
        require_phrase=require_phrase,
        limit=limit,
        offset=offset,
        aliases=aliases,
    )
    # A single word that word search indexes and misses is a real miss (or a
    # typo); retrying it as a phrase would only scan the corpus for nothing.
    if result.total == 0 and words is not None and len(words) > 1:
        return _phrase_search(
            session, filters, words, limit=limit, offset=offset, aliases=aliases
        )
    return result


def _query_shape(session: Session, query: str, words: list[str]) -> tuple[int, int]:
    """How word search reads the query: its tsquery node count, and how many
    of the phrase words it ignores (stop words, or nothing indexable)."""
    columns: list[Any] = [func.numnode(search.ts_query(query))]
    columns.extend(func.numnode(search.plain_ts_query(word)) for word in words)
    row = session.execute(select(*columns)).one()
    return int(row[0]), sum(1 for nodes in row[1:] if int(nodes) == 0)


def _effective_text() -> Any:
    return func.coalesce(
        SegmentReviewState.corrected_text,
        TranscriptSegment.enhanced_text,
        TranscriptSegment.raw_text,
    )


def _label_resolution(run_id: Any, label: Any, owner: Any, name: str) -> tuple[Any, Any]:
    """The SQL mirror of a label's resolved speaker, for a label column of
    ``owner`` (a row the lateral correlates to): the lateral to join, and the
    speaker id expression. The newest active label ruling first (an assign or
    auto-enroll names its speaker, any other ruling none), else a grounded
    voice match."""
    label_decision = (
        select(
            AdjudicationDecision.decision.label("decision"),
            AdjudicationDecision.speaker_id.label("speaker_id"),
        )
        .where(
            AdjudicationDecision.pipeline_run_id == run_id,
            AdjudicationDecision.diarization_label == label,
            active_label_ruling(AdjudicationDecision),
        )
        .order_by(
            AdjudicationDecision.created_at.desc(),
            AdjudicationDecision.id.desc(),
        )
        .limit(1)
        .correlate(owner)
        .lateral(name)
    )
    grounded_match = (
        select(SpeakerAssignment.speaker_id)
        .where(
            SpeakerAssignment.pipeline_run_id == run_id,
            SpeakerAssignment.diarization_label == label,
            SpeakerAssignment.method == AssignmentMethod.COSINE.value,
            SpeakerAssignment.grounded.is_(True),
        )
        .correlate(owner)
        .limit(1)
        .scalar_subquery()
    )
    speaker_id = case(
        (
            label_decision.c.decision.in_([Decision.ASSIGN.value, Decision.AUTO_ENROLL.value]),
            label_decision.c.speaker_id,
        ),
        (label_decision.c.decision.is_not(None), None),
        else_=grounded_match,
    )
    return label_decision, speaker_id


def _line_speaker() -> tuple[Any, Any, Any]:
    """The SQL mirror of a whole line's resolved speaker: the two laterals it
    reads (to join) and the speaker id expression."""
    segment_decision = (
        select(
            AdjudicationDecision.decision.label("decision"),
            AdjudicationDecision.speaker_id.label("speaker_id"),
        )
        .where(
            AdjudicationDecision.pipeline_run_id == TranscriptSegment.pipeline_run_id,
            AdjudicationDecision.transcript_segment_id == TranscriptSegment.id,
            AdjudicationDecision.start_word_index.is_(None),
        )
        .order_by(
            AdjudicationDecision.created_at.desc(),
            AdjudicationDecision.id.desc(),
        )
        .limit(1)
        .correlate(TranscriptSegment)
        .lateral("segment_decision")
    )
    label_decision, label_resolved = _label_resolution(
        TranscriptSegment.pipeline_run_id,
        TranscriptSegment.diarization_label,
        TranscriptSegment,
        "label_decision",
    )
    has_turn = (
        select(1)
        .where(
            DiarizationTurn.pipeline_run_id == TranscriptSegment.pipeline_run_id,
            DiarizationTurn.label == TranscriptSegment.diarization_label,
        )
        .correlate(TranscriptSegment)
        .exists()
    )
    label_speaker_id = case(
        # Before the turn check: an unlabelled line has no label state, and
        # turns are indexed by run only, so the check would scan the run's.
        (TranscriptSegment.diarization_label.is_(None), None),
        (~has_turn, None),
        else_=label_resolved,
    )
    effective_speaker_id = case(
        (
            segment_decision.c.decision == Decision.ASSIGN.value,
            segment_decision.c.speaker_id,
        ),
        else_=label_speaker_id,
    )
    return segment_decision, label_decision, effective_speaker_id


def _has_cut() -> Any:
    """The line has an active cut (it may show as pieces)."""
    return (
        select(1)
        .where(SegmentSplitBoundary.parent_segment_id == TranscriptSegment.id, ACTIVE_CUT)
        .correlate(TranscriptSegment)
        .exists()
    )


def _piece_voiced(segment_decision: Any, aliases: frozenset[uuid.UUID]) -> Any:
    """A split line whose pieces may follow a filter speaker's voice (#935).

    An unruled piece is credited to the label holding most of its words' time
    (:mod:`voxint.adjudication.piece_voice`), which SQL does not compute. This
    matches a superset: no whole-line assign, and some diarization turn that
    touches the line's interval carries a label that resolves to the speaker.
    The bounds are closed and widened by the words' validation tolerance, so
    a zero-length last word at the line's end, inside a turn that starts
    there, still counts. :func:`_speaker_hits` keeps only the hits whose
    piece really is that voice.
    """
    turn = aliased(DiarizationTurn)
    turn_decision, turn_speaker_id = _label_resolution(
        turn.pipeline_run_id, turn.label, turn, "turn_label_decision"
    )
    voiced = (
        select(1)
        .select_from(turn)
        .join(turn_decision, true(), isouter=True)
        .where(
            turn.pipeline_run_id == TranscriptSegment.pipeline_run_id,
            turn.start_seconds <= TranscriptSegment.end_seconds + WORD_TIME_TOLERANCE,
            turn.end_seconds >= TranscriptSegment.start_seconds - WORD_TIME_TOLERANCE,
            turn_speaker_id.in_(list(aliases)),
        )
        .correlate(TranscriptSegment)
        .exists()
    )
    return and_(
        segment_decision.c.decision.is_distinct_from(Decision.ASSIGN.value),
        voiced,
    )


def _scoped_rows(
    filters: KWICFilters,
    *columns: Any,
    aliases: frozenset[uuid.UUID] = frozenset(),
    split_pass: bool = False,
    scan_pass: bool = False,
    verified_split: Collection[uuid.UUID] = (),
) -> Any:
    """The concordance row select over lines in scope, before any match.

    The speaker filter follows the resolver (#880), through its SQL mirrors:
    the newest whole-segment ruling first (an assign wins, an inherit falls
    through); else the label's effective ruling, skipping REVOKEs and the
    rulings they void (:func:`active_label_ruling`); else, with no ruling, a
    grounded voice match. A label with no diarization turn has no state and
    so no speaker. ``aliases`` is the filter speaker with every id merged into
    it.

    That SQL is exact for a line with no active cut. A line with one shows as
    pieces, each with its own voice (#935), which SQL cannot decide, so it is
    settled in two passes. ``split_pass`` selects only such lines that may
    hold the speaker: a piece ruled to them, a line whose speaker they are,
    or a piece their voice may speak (:func:`_piece_voiced`).
    :func:`_speaker_hits` checks each of those hits in Python. The second
    pass keeps unsplit lines by the SQL and split lines only when their id is
    in ``verified_split``, so counts and pages are exact. ``scan_pass``
    selects both at once, the unsplit lines the SQL keeps and the split
    candidates, for a scan that verifies them in result order
    (:func:`_scan_speaker_hits`).
    """
    effective_date = func.coalesce(
        MediaSourceMetadata.upload_date,
        cast(MediaItem.created_at, SQLDate),
    )

    stmt = (
        select(
            *columns,
            _effective_text().label("text"),
            PipelineRun.id.label("run_id"),
            PipelineRun.sidecar.label("sidecar"),
            MediaSourceMetadata.title.label("source_title"),
            MediaItem.source_path.label("source_path"),
            TranscriptSegment.id.label("segment_id"),
            TranscriptSegment.start_seconds,
            TranscriptSegment.confidence,
            TranscriptSegment.suspect,
        )
        .select_from(TranscriptSegment)
        .outerjoin(
            SegmentReviewState,
            SegmentReviewState.transcript_segment_id == TranscriptSegment.id,
        )
        .join(PipelineRun, PipelineRun.id == TranscriptSegment.pipeline_run_id)
        .join(MediaItem, MediaItem.id == PipelineRun.media_item_id)
        .outerjoin(
            MediaSourceMetadata,
            MediaSourceMetadata.media_item_id == MediaItem.id,
        )
        # Each recording's current run only (#848's rule, #901 item 5), so a
        # line is not repeated once per older run, and nothing from a
        # recording in the trash or permanently deleted (#901 item 1).
        .where(is_current_run(PipelineRun), media_shown(MediaItem))
    )
    if filters.project_id is not None:
        stmt = stmt.join_from(
            MediaItem,
            MediaFolder,
            MediaFolder.id == MediaItem.media_folder_id,
        ).where(MediaFolder.project_id == filters.project_id)
    if filters.speaker_id is not None:
        # The per-line ruling lookups run only under a speaker filter: an
        # unfiltered search names its page's voices in Python (line_names).
        segment_decision, label_decision, effective_speaker_id = _line_speaker()
        stmt = stmt.join_from(
            TranscriptSegment, segment_decision, true(), isouter=True
        ).join_from(TranscriptSegment, label_decision, true(), isouter=True)
        ranged = aliased(AdjudicationDecision)
        piece_ruled = (
            select(1)
            .where(
                ranged.pipeline_run_id == TranscriptSegment.pipeline_run_id,
                ranged.transcript_segment_id == TranscriptSegment.id,
                ranged.start_word_index.is_not(None),
                ranged.decision == Decision.ASSIGN.value,
                ranged.speaker_id.in_(list(aliases)),
                newest_in_scope(ranged),
            )
            .correlate(TranscriptSegment)
            .exists()
        )
        unsplit = and_(~_has_cut(), effective_speaker_id.in_(list(aliases)))
        split_candidate = and_(
            _has_cut(),
            or_(
                effective_speaker_id.in_(list(aliases)),
                piece_ruled,
                _piece_voiced(segment_decision, aliases),
            ),
        )
        if split_pass:
            stmt = stmt.where(split_candidate)
        elif scan_pass:
            stmt = stmt.where(or_(unsplit, split_candidate))
        else:
            stmt = stmt.where(
                or_(unsplit, TranscriptSegment.id.in_(list(verified_split)))
            )
    if filters.date_from is not None:
        stmt = stmt.where(effective_date >= filters.date_from)
    if filters.date_to is not None:
        stmt = stmt.where(effective_date <= filters.date_to)
    if filters.low_confidence_only:
        stmt = stmt.where(TranscriptSegment.confidence < 0.7)
    if filters.suspect_only:
        stmt = stmt.where(TranscriptSegment.suspect.is_(True))
    return stmt


def _to_row(row: Any, phrase: re.Pattern[str] | None, cut: _Cut | None = None) -> KWICRow:
    """One result row; ``cut`` is the hit :func:`_speaker_hits` chose, else
    the line's first."""
    if cut is None:
        cut = _kwic_cuts(row.text or "", getattr(row, "headline", None), phrase)[0]
    left, hit, right = cut.parts
    # The run's display name, in the precedence every console surface uses
    # (run_source_title): sidecar title, source title, cleaned file name.
    title = title_from_snapshot(row.sidecar) or row.source_title
    return KWICRow(
        left_context=left,
        hit=hit,
        right_context=right,
        # Named, with the resolved speaker, by _name_voices.
        speaker_name=None,
        speaker_id=None,
        run_id=row.run_id,
        media_title=friendly_media_label(title, row.source_path),
        segment_id=row.segment_id,
        start_seconds=row.start_seconds,
        confidence=row.confidence,
        suspect=row.suspect,
        hit_offset=cut.offset,
    )


def _word_search(
    session: Session,
    filters: KWICFilters,
    tsquery: Any,
    words: list[str] | None,
    *,
    require_phrase: bool,
    limit: int,
    offset: int,
    aliases: frozenset[uuid.UUID],
) -> KWICResult:
    corrected_vector = search.ts_vector(SegmentReviewState.corrected_text)
    enhanced_vector = search.ts_vector(TranscriptSegment.enhanced_text)
    raw_vector = search.ts_vector(TranscriptSegment.raw_text)
    matches = or_(
        and_(
            SegmentReviewState.corrected_text.isnot(None),
            corrected_vector.op("@@")(tsquery),
        ),
        and_(
            SegmentReviewState.corrected_text.is_(None),
            TranscriptSegment.enhanced_text.isnot(None),
            enhanced_vector.op("@@")(tsquery),
        ),
        and_(
            SegmentReviewState.corrected_text.is_(None),
            TranscriptSegment.enhanced_text.is_(None),
            raw_vector.op("@@")(tsquery),
        ),
    )
    relevance = case(
        (SegmentReviewState.corrected_text.isnot(None), func.ts_rank(corrected_vector, tsquery)),
        (TranscriptSegment.enhanced_text.isnot(None), func.ts_rank(enhanced_vector, tsquery)),
        else_=func.ts_rank(raw_vector, tsquery),
    )
    phrase = _py_phrase_pattern(words) if words is not None else None

    def build(**scope: Any) -> Any:
        stmt = _scoped_rows(
            filters,
            search.ts_headline(_effective_text(), tsquery, _HEADLINE_OPTIONS).label("headline"),
            relevance.label("relevance"),
            aliases=aliases,
            **scope,
        ).where(matches)
        if require_phrase and words is not None:
            stmt = stmt.where(_effective_text().regexp_match(_pg_phrase_pattern(words), "i"))
        return stmt

    chosen = (
        _speaker_hits(session, filters, build(split_pass=True), phrase)
        if filters.speaker_id is not None
        else {}
    )
    stmt = build(verified_split=chosen)

    total_stmt = select(func.count()).select_from(stmt.order_by(None).subquery())
    total = int(session.execute(total_stmt).scalar_one())
    result_rows = session.execute(
        stmt.order_by(relevance.desc(), TranscriptSegment.id).limit(limit).offset(offset)
    )
    return KWICResult(
        rows=[_to_row(row, phrase, chosen.get(row.segment_id)) for row in result_rows],
        total=total,
        query=filters.query,
        filters=filters,
        match_mode="phrase" if require_phrase else "words",
    )


def _phrase_search(
    session: Session,
    filters: KWICFilters,
    words: list[str],
    *,
    limit: int,
    offset: int,
    aliases: frozenset[uuid.UUID],
) -> KWICResult:
    """Lines containing the words in order, newest recording first, capped."""
    cap = PHRASE_SCAN_CAP
    phrase = _py_phrase_pattern(words)

    order = (
        PipelineRun.created_at.desc(),
        PipelineRun.id,
        TranscriptSegment.start_seconds,
        TranscriptSegment.id,
    )

    def build(*columns: Any, **scope: Any) -> Any:
        return _scoped_rows(filters, *columns, aliases=aliases, **scope).where(
            _effective_text().regexp_match(_pg_phrase_pattern(words), "i")
        )

    chosen = (
        _scan_speaker_hits(
            session,
            filters,
            build(
                _has_cut().label("has_cut"),
                PipelineRun.created_at.label("run_created_at"),
                scan_pass=True,
            ).order_by(*order),
            phrase,
            need=cap + 1,
            after=_after_in_phrase_order,
        )
        if filters.speaker_id is not None
        else {}
    )
    stmt = build(verified_split=chosen)
    counted = int(
        session.execute(
            select(func.count()).select_from(stmt.order_by(None).limit(cap + 1).subquery())
        ).scalar_one()
    )
    total = min(counted, cap)
    page_limit = max(0, min(limit, cap - offset))
    rows: list[KWICRow] = []
    if page_limit:
        result_rows = session.execute(stmt.order_by(*order).limit(page_limit).offset(offset))
        rows = [_to_row(row, phrase, chosen.get(row.segment_id)) for row in result_rows]
    return KWICResult(
        rows=rows,
        total=total,
        query=filters.query,
        filters=filters,
        match_mode="phrase",
        total_capped=counted > cap,
    )


@dataclass
class CorpusStats:
    total_segments: int
    total_runs: int
    total_speakers: int
    total_hours: float


def corpus_stats(session: Session, project_id: uuid.UUID | None = None) -> CorpusStats:
    """Return headline counts for completed, non-archived corpus material."""
    run_ids = (
        select(PipelineRun.id.label("run_id"), PipelineRun.media_item_id)
        .join(MediaItem, MediaItem.id == PipelineRun.media_item_id)
        # The concordance's scope (_scoped_rows): current runs of shown media.
        .where(is_current_run(PipelineRun), media_shown(MediaItem))
    )
    if project_id is not None:
        run_ids = run_ids.join(MediaFolder, MediaFolder.id == MediaItem.media_folder_id).where(
            MediaFolder.project_id == project_id
        )
    scoped_runs = run_ids.subquery()

    total_runs = int(
        session.execute(
            select(func.count(func.distinct(scoped_runs.c.media_item_id))).select_from(scoped_runs)
        ).scalar_one()
    )
    total_segments = int(
        session.execute(
            select(func.count())
            .select_from(TranscriptSegment)
            .join(scoped_runs, scoped_runs.c.run_id == TranscriptSegment.pipeline_run_id)
        ).scalar_one()
    )
    revoke = aliased(AdjudicationDecision)
    total_speakers = int(
        session.execute(
            select(func.count(func.distinct(AdjudicationDecision.speaker_id)))
            .select_from(AdjudicationDecision)
            .join(
                scoped_runs,
                scoped_runs.c.run_id == AdjudicationDecision.pipeline_run_id,
            )
            .where(
                AdjudicationDecision.decision.in_([
                    Decision.ASSIGN.value,
                    Decision.AUTO_ENROLL.value,
                ]),
                AdjudicationDecision.speaker_id.isnot(None),
                ~select(revoke.id)
                .where(
                    revoke.decision == Decision.REVOKE.value,
                    revoke.voids_decision_id == AdjudicationDecision.id,
                )
                .exists(),
            )
        ).scalar_one()
    )
    scoped_media = select(scoped_runs.c.media_item_id).distinct().subquery()
    duration = session.execute(
        select(func.coalesce(func.sum(MediaItem.duration_seconds), 0.0))
        .select_from(MediaItem)
        .join(scoped_media, scoped_media.c.media_item_id == MediaItem.id)
    ).scalar_one()
    return CorpusStats(
        total_segments=total_segments,
        total_runs=total_runs,
        total_speakers=total_speakers,
        total_hours=float(duration or 0.0) / 3600.0,
    )


@dataclass
class TagStat:
    """Corpus-wide (or project-scoped) count of live annotations per tag."""

    tag_id: str
    name: str
    color: int
    count: int


def tag_stats(session: Session, project_id: uuid.UUID | None = None) -> list[TagStat]:
    """Count live annotations per active tag, optionally scoped to a project.

    Synchronous SQL by design (issue #331 Phase 7): one indexed join over at
    most 8 tags per annotation, nothing like the TF-IDF cost that justified
    caching term_stats. Archived tags, soft-deleted annotations, archived
    runs and runs of a trashed or purged recording (#901) are excluded (the
    run filter keeps the rollup consistent with every other Explore scope
    query); annotations on runs still under review DO
    count (a highlight is evidence the moment it exists, not once the run
    completes), so deliberately no run STATUS filter.
    """
    stmt = (
        select(
            AnnotationTag.id,
            AnnotationTag.name,
            AnnotationTag.color,
            func.count(AnnotationTagLink.annotation_id).label("annotation_count"),
        )
        .join(AnnotationTagLink, AnnotationTagLink.tag_id == AnnotationTag.id)
        .join(
            TranscriptAnnotation,
            TranscriptAnnotation.id == AnnotationTagLink.annotation_id,
        )
        .join(PipelineRun, PipelineRun.id == TranscriptAnnotation.pipeline_run_id)
        .where(
            AnnotationTag.archived_at.is_(None),
            TranscriptAnnotation.deleted_at.is_(None),
            PipelineRun.archived_at.is_(None),
            run_media_shown(PipelineRun),
            # A recording's older runs are not counted (#901 item 5); a run
            # still under review counts until a newer one completes.
            ~newer_completed_run_exists(PipelineRun),
        )
        .group_by(AnnotationTag.id, AnnotationTag.name, AnnotationTag.color)
        .order_by(func.count(AnnotationTagLink.annotation_id).desc(), AnnotationTag.name.asc())
    )
    if project_id is not None:
        stmt = (
            stmt.join(MediaItem, MediaItem.id == PipelineRun.media_item_id)
            .join(MediaFolder, MediaFolder.id == MediaItem.media_folder_id)
            .where(MediaFolder.project_id == project_id)
        )
    return [
        TagStat(
            tag_id=str(row.id), name=row.name, color=row.color, count=int(row.annotation_count)
        )
        for row in session.execute(stmt).all()
    ]


# ---------------------------------------------------------------------------
# Term statistics (issue #334): TF-IDF over the corpus, cached in
# corpus_analysis_artifacts.
# ---------------------------------------------------------------------------


@dataclass
class TermStatsResult:
    terms: list[dict[str, Any]]
    stale: bool


def _completed_runs_base(project_id: uuid.UUID | None = None) -> Any:
    """Base select of each shown recording's current run (+ project filter).

    The concordance's scope (_scoped_rows): an older run or a trashed or
    purged recording would count its words twice or show hidden text.
    """
    stmt = select(PipelineRun.id, PipelineRun.updated_at).where(
        is_current_run(PipelineRun),
        run_media_shown(PipelineRun),
    )
    if project_id is not None:
        stmt = (
            stmt.join(MediaItem, MediaItem.id == PipelineRun.media_item_id)
            .join(MediaFolder, MediaFolder.id == MediaItem.media_folder_id)
            .where(MediaFolder.project_id == project_id)
        )
    return stmt


def _corpus_fingerprint(session: Session, project_id: uuid.UUID | None = None) -> str:
    """Fast staleness check covering both run changes AND text corrections.

    Hashes (run_id, run.updated_at, max_corrected_at) so operator corrections
    in SegmentReviewState invalidate the cache, not just new/archived runs.
    """
    rows = session.execute(
        _completed_runs_base(project_id).order_by(PipelineRun.id)
    ).all()
    if not rows:
        return source_hash([("_algo", "tfidf_v2")])

    run_ids = [r.id for r in rows]
    corr_stmt = (
        select(
            TranscriptSegment.pipeline_run_id,
            func.max(SegmentReviewState.corrected_at),
        )
        .join(
            SegmentReviewState,
            SegmentReviewState.transcript_segment_id == TranscriptSegment.id,
        )
        .where(
            TranscriptSegment.pipeline_run_id.in_(run_ids),
            SegmentReviewState.corrected_text.isnot(None),
        )
        .group_by(TranscriptSegment.pipeline_run_id)
    )
    corr_by_run: dict[uuid.UUID, str] = {
        rid: str(ts) for rid, ts in session.execute(corr_stmt).all()
    }
    pairs: list[tuple[str, str]] = [("_algo", "tfidf_v2")]
    pairs.extend(
        (str(r.id), f"{r.updated_at}:{corr_by_run.get(r.id, '')}")
        for r in rows
    )
    return source_hash(pairs)


def _corpus_documents(
    session: Session, project_id: uuid.UUID | None = None
) -> list[tuple[uuid.UUID, str]]:
    """Return (run_id, concatenated effective text) for each completed run."""
    run_ids_stmt = _completed_runs_base(project_id)
    run_ids = [r.id for r in session.execute(run_ids_stmt).all()]
    if not run_ids:
        return []

    effective_text = func.coalesce(
        SegmentReviewState.corrected_text,
        TranscriptSegment.enhanced_text,
        TranscriptSegment.raw_text,
    )
    stmt = (
        select(
            TranscriptSegment.pipeline_run_id.label("run_id"),
            func.string_agg(effective_text, " ").label("text"),
        )
        .outerjoin(
            SegmentReviewState,
            SegmentReviewState.transcript_segment_id == TranscriptSegment.id,
        )
        .where(TranscriptSegment.pipeline_run_id.in_(run_ids))
        .group_by(TranscriptSegment.pipeline_run_id)
    )
    return [(row.run_id, row.text or "") for row in session.execute(stmt)]


def _get_cached_artifact(
    session: Session, project_id: uuid.UUID | None = None
) -> CorpusAnalysisArtifact | None:
    """Latest cached term_stats artifact for this scope."""
    stmt = select(CorpusAnalysisArtifact).where(
        CorpusAnalysisArtifact.artifact_kind == CorpusAnalysisArtifactKind.TERM_STATS.value,
    )
    if project_id is not None:
        stmt = stmt.where(
            CorpusAnalysisArtifact.scope_kind == "project",
            CorpusAnalysisArtifact.scope_id == project_id,
        )
    else:
        stmt = stmt.where(
            CorpusAnalysisArtifact.scope_kind == "corpus",
            CorpusAnalysisArtifact.scope_id.is_(None),
        )
    stmt = stmt.order_by(CorpusAnalysisArtifact.generation.desc()).limit(1)
    return session.execute(stmt).scalar_one_or_none()


def _artifact_lock_key(scope_kind: str, project_id: uuid.UUID | None) -> int:
    """Deterministic advisory-lock key for a (scope_kind, scope_id) pair."""
    raw = f"term_stats:{scope_kind}:{project_id or ''}"
    # Hash before truncating: the first 8 raw bytes are the constant prefix
    # "term_sta", which collapsed every scope onto one lock (over-serializing,
    # never under-locking). Same fix as semantic_layout._lock_key.
    return int.from_bytes(hashlib.sha256(raw.encode()).digest()[:8], "big") & 0x7FFFFFFF


def _write_artifact(
    session: Session,
    project_id: uuid.UUID | None,
    stats: list[TermStat],
    fingerprint: str,
) -> None:
    """Serialized delete-and-insert under an advisory lock.

    The advisory lock prevents concurrent requests from both deleting + both
    inserting (creating duplicate rows when scope_id IS NULL, where the
    unique constraint cannot help).
    """
    scope_kind = "project" if project_id is not None else "corpus"
    lock_key = _artifact_lock_key(scope_kind, project_id)
    session.execute(select(func.pg_advisory_xact_lock(lock_key)))

    # Recheck after lock: the winner may have already written a fresh artifact.
    existing = _get_cached_artifact(session, project_id)
    if existing is not None and existing.source_hash == fingerprint:
        return

    del_stmt = delete(CorpusAnalysisArtifact).where(
        CorpusAnalysisArtifact.artifact_kind == CorpusAnalysisArtifactKind.TERM_STATS.value,
        CorpusAnalysisArtifact.scope_kind == scope_kind,
    )
    if project_id is not None:
        del_stmt = del_stmt.where(CorpusAnalysisArtifact.scope_id == project_id)
    else:
        del_stmt = del_stmt.where(CorpusAnalysisArtifact.scope_id.is_(None))
    session.execute(del_stmt)

    session.add(
        CorpusAnalysisArtifact(
            scope_kind=scope_kind,
            scope_id=project_id,
            artifact_kind=CorpusAnalysisArtifactKind.TERM_STATS.value,
            generation=1,
            source_hash=fingerprint,
            payload={
                "terms": [
                    {
                        "term": s.term,
                        "count": s.count,
                        "doc_count": s.doc_count,
                        "tfidf": s.tfidf,
                    }
                    for s in stats
                ],
            },
        )
    )
    session.flush()


def term_stats(
    session: Session, project_id: uuid.UUID | None = None
) -> TermStatsResult:
    """Return term stats, computing and caching if stale or missing."""
    fingerprint = _corpus_fingerprint(session, project_id)
    cached = _get_cached_artifact(session, project_id)
    if cached is not None and cached.source_hash == fingerprint:
        return TermStatsResult(terms=cached.payload.get("terms", []), stale=False)

    docs = _corpus_documents(session, project_id)
    if not docs:
        return TermStatsResult(terms=[], stale=False)

    stats = compute_tfidf(docs, min_doc_count=1 if len(docs) <= 1 else 2)
    _write_artifact(session, project_id, stats, fingerprint)
    return TermStatsResult(
        terms=[
            {
                "term": s.term,
                "count": s.count,
                "doc_count": s.doc_count,
                "tfidf": s.tfidf,
            }
            for s in stats
        ],
        stale=False,
    )
