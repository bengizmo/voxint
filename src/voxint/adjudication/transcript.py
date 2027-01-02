"""Read-time transcript presentation: the one attributed view HTML + export share.

Both the ``/runs/{id}/transcript`` HTML page and the ``/review/{id}/export.txt``
download resolve speaker names the same way — through :func:`label_states` — so
the two can never disagree. Attribution lives here, once; each caller only owns
its own formatting (HTML vs plain text).
"""

import enum
import uuid
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field, replace

from sqlalchemy.orm import Session

from voxint.adjudication.attribution import Emission, walk_attributions
from voxint.db.models import TranscriptSegment


class TranscriptText(enum.StrEnum):
    """Which stored text a transcript view renders (precedence ladder).

    CORRECTED is the default: it applies the operator's per-segment corrections
    (issue #58) on top of the pipeline text. ENHANCED is the pipeline rendering
    with no corrections; RAW is the immutable ASR evidence. Order here is the
    order the variant switcher shows.
    """

    CORRECTED = "corrected"  # corrected → enhanced → raw (operator-effective; default)
    ENHANCED = "enhanced"  # prefer enhanced_text, fall back to raw when NULL
    RAW = "raw"  # the immutable ASR output, always


@dataclass(frozen=True)
class TimedWord:
    """One word with its recorded timing, its text as the line shows it.

    ``text`` keeps the word's own leading whitespace, so joining a line's words
    gives back the line's text (modulo whitespace). Only export lines carry
    these (#872).
    """

    text: str
    start_seconds: float
    end_seconds: float
    # The word's half-open token range in its segment's ``words``: the key a
    # clean-up mark names, so ``marks=apply`` can drop exactly that word.
    # Outside equality, like a turn piece's anchors.
    tokens: tuple[int, int] | None = field(default=None, compare=False)


@dataclass(frozen=True)
class VoicePart:
    """One speaker's share of a line the word-level speaker turns divide (#872).

    The first part starts where the line starts and the last ends where it
    ends; the boundaries between parts are word timings. ``text`` is the
    part's words joined, outer whitespace trimmed.
    """

    start_seconds: float
    end_seconds: float
    speaker: str
    text: str
    words: tuple[TimedWord, ...]
    # The part's canonical identity key (the turn projection's), so code that
    # merges or drops parts compares voices, never display names (#901).
    identity: tuple[str, ...] | None = field(default=None, compare=False)


@dataclass(frozen=True)
class TranscriptLine:
    """One attributed segment: interval, resolved speaker, and its text."""

    start_seconds: float
    end_seconds: float
    speaker: str
    text: str
    # The effective diarization label (identity key for #50 colors): a split
    # piece's own voice (#935), else the segment's raw label.
    diarization_label: str | None = None
    # ASR confidence (exp(avg_logprob), a transformed likelihood — NOT a
    # calibrated probability). None when unknown; the #53 review console flags
    # low-confidence segments. Carried on the resolved line so the JS-off
    # fallback and the island flag identically; exports ignore it.
    confidence: float | None = None
    # The transcript segment this line resolves — the write target for the
    # verify / correct routes (issues #53/#58). Always set by the resolver;
    # optional only so export-formatter tests can build a line without one.
    segment_id: uuid.UUID | None = None
    # Operator review state (issues #53/#58): whether this segment is verified,
    # and whether the rendered text is an operator correction (drives the
    # "edited" badge). Both default to the unreviewed state.
    verified: bool = False
    corrected: bool = False
    # Word-boundary split provenance (issue #59). A split parent expands into
    # several derived child lines: every child carries the immutable PARENT id as
    # ``source_segment_id`` (the verify/correct/split write target — a split's
    # verification stays PARENT-scoped, never per child), while exactly one child
    # per parent has ``review_target=True`` so the N-of-M queue counts one target
    # per parent and no child is double-counted. An unsplit line is its own source
    # and its own review target. ``None``/``False`` on a synthetic export line.
    source_segment_id: uuid.UUID | None = None
    review_target: bool = False
    # Word-range coordinates of a split child (issue #59 slice 3): the exact
    # ``[word_start, word_end)`` this line covers within its parent. Set only on
    # a split parent's derived children — the coordinate the per-child reassign
    # picker posts to ``/relabel`` to scope a ruling to this child alone. ``None``
    # on unsplit lines and synthetic/export lines (no partitionable range).
    word_start: int | None = None
    word_end: int | None = None
    # The canonical speaker id of the child's OWN active word-range override, if
    # any (issue #59 slice 3). ``None`` when the child has no range-scoped ruling
    # and merely inherits the segment's whole-segment/label speaker. The reassign
    # picker binds its ``<select>`` to this — so the control shows a child-scoped
    # assignment ONLY when one truly exists, never an inherited speaker dressed up
    # as a child ruling, and "inherit" is selected exactly when this is ``None``.
    word_range_speaker_id: uuid.UUID | None = None
    # The canonical speaker id of the line's active whole-segment override, or
    # ``None`` when the line follows its label (#846). The editor maps a line to
    # its speaker by this id, never by the shown name, which can carry the
    # "(saved voice)" qualifier.
    segment_speaker_id: uuid.UUID | None = None
    # On a split child (issue #833): the speaker the whole line resolves to. The
    # child follows it under a whole-line ruling; without one the child follows
    # its own voice (#935), shown in ``speaker``. ``None`` elsewhere.
    line_speaker: str | None = None
    # Deterministic domain-pack correction provenance (#83). Carried straight from
    # the segment so the console can show which pack/rule produced each edit. Set
    # on a WHOLE segment only — a split parent's derived children leave these
    # ``None`` (provenance is parent-scoped; a corrected segment is never split,
    # and a child slice must never claim the parent's enhanced-text-coordinate
    # spans). ``correction_trace`` is the persisted envelope (or ``[]``);
    # ``corrector_version`` gates read-time reconstruction.
    correction_trace: dict[str, object] | list[object] | None = None
    corrector_version: int | None = None
    # Export-only word evidence (#872), empty everywhere else. ``words`` are the
    # line's words with timings when its text lines up with the recorded words,
    # which lets subtitle files cut long captions; ``voice_parts`` holds each
    # speaker's share when the word-level speaker turns divide the line, so
    # every export gives each share to its own voice.
    words: tuple[TimedWord, ...] = ()
    voice_parts: tuple[VoicePart, ...] = ()
    # Export-only identity keys (#901). ``identity`` is the voice the line has
    # without the word-level projection (its ruling, else its label).
    # ``voiced_by`` is set only on a split piece whose words all belong to one
    # other voice: the piece then prints as an ordinary line under that voice,
    # and this records that the downloads moved it there.
    identity: tuple[str, ...] | None = field(default=None, compare=False)
    voiced_by: tuple[str, ...] | None = field(default=None, compare=False)
    # On a split piece (slice 3): its review row's revision, 0 with no row.
    # A piece write sends it back with the line's split revision. ``None``
    # on whole lines.
    piece_revision: int | None = None
    # On a split piece (slice 3): whether the piece's own row is verified.
    # ``verified`` says the same on every piece but the first (the line's
    # review target), where it says whether every piece of the line is
    # verified, so the queue counts the line done only then. ``None`` on
    # whole lines.
    piece_verified: bool | None = None


@dataclass(frozen=True)
class TranscriptParagraph:
    """Consecutive same-speaker lines merged into one reading paragraph.

    The single grouping unit shared by the on-screen read mode and the Markdown
    export, so the two can never drift on where a paragraph begins or ends.
    ``text`` is the constituent lines joined with the boundary rule below;
    ``start_seconds``/``end_seconds`` span the first line's start to the last
    line's end.
    """

    speaker: str
    start_seconds: float
    end_seconds: float
    text: str


def _join_segment_texts(texts: Sequence[str]) -> str:
    """Join consecutive segment texts into one paragraph body.

    Embedded newlines inside a segment are preserved. A single ASCII space is
    inserted at a segment boundary only when neither side already carries
    whitespace there, so ``"Hello." + "Still here."`` becomes
    ``"Hello. Still here."`` while a segment that already ends in a newline is
    not given an extra space. Empty segments contribute nothing (no double
    spaces).
    """
    out = ""
    for piece in texts:
        if not piece:
            continue
        if out and not out[-1].isspace() and not piece[0].isspace():
            out += " "
        out += piece
    return out


def paragraphize_transcript(
    lines: Sequence[TranscriptLine],
) -> list[TranscriptParagraph]:
    """Merge adjacent same-speaker lines into reading paragraphs.

    Grouping is on the already-resolved ``speaker`` (exact equality, never the
    diarization label), and only for lines that are adjacent in transcript order
    — a speaker returning after someone else starts a new paragraph, so
    chronology is preserved. Pure: no DB, no I/O.
    """
    paragraphs: list[TranscriptParagraph] = []
    group: list[TranscriptLine] = []

    def flush() -> None:
        if not group:
            return
        paragraphs.append(
            TranscriptParagraph(
                speaker=group[0].speaker,
                start_seconds=group[0].start_seconds,
                end_seconds=group[-1].end_seconds,
                text=_join_segment_texts([ln.text for ln in group]),
            )
        )

    for line in lines:
        if group and line.speaker != group[0].speaker:
            flush()
            group = []
        group.append(line)
    flush()
    return paragraphs


def parse_transcript_text(raw: str | None) -> TranscriptText:
    """A blank/absent value means the default 'corrected' (operator-effective)
    view; anything else must be a named variant."""
    if raw in (None, ""):
        return TranscriptText.CORRECTED
    try:
        return TranscriptText(raw)
    except ValueError as exc:
        raise ValueError(f"unknown transcript text {raw!r}") from exc


def effective_text(seg: TranscriptSegment, corrected_text: str | None) -> str:
    """The operator-effective rendering: corrected → enhanced → raw.

    ``IS NOT NULL``, never truthiness — the ONE selector shared by the CORRECTED
    display default, the exports, the search index, and the run-asset/enrichment
    generators, so those four can never drift. Callers with no review row pass
    ``corrected_text=None``.
    """
    if corrected_text is not None:
        return corrected_text
    if seg.enhanced_text is not None:
        return seg.enhanced_text
    return seg.raw_text


def attributed_transcript(
    session: Session, run_id: uuid.UUID, *, text: TranscriptText
) -> list[TranscriptLine]:
    """Every segment of a run in order, each attributed through the resolver.

    A per-segment override (issue #54 Phase B) wins for its own segment; every
    other segment falls through to its label's resolution — so a segment that
    inherits (or was never overridden) tracks later label rulings live, never a
    frozen copy. Both the HTML transcript page and the text export share this
    one function, so they can never disagree.

    The precedence walk itself (batch loads, split expansion, word-range >
    whole-segment > label) lives in :func:`walk_attributions`, shared with the
    identity-grade :func:`~voxint.adjudication.attribution.attributed_intervals`
    (issue #159) — this function only owns the display formatting.
    """
    return transcript_lines(walk_attributions(session, run_id), text=text)


def transcript_lines(
    emissions: Iterable[Emission], *, text: TranscriptText,
) -> list[TranscriptLine]:
    """One display line per emission, in walk order: :func:`attributed_transcript`'s formatting.

    Exposed so a caller that already holds the walk (the #872 segment exports
    pair each line with its emission's word anchors and word evidence) formats
    the same lines without walking twice.
    """
    lines: list[TranscriptLine] = []
    for emission in emissions:
        seg = emission.seg
        rs = emission.review
        corrected_text = rs.corrected_text if rs is not None else None
        # Most-specific scope wins for the rendered name: an active whole-segment
        # override beats the label's resolution (issue #54 Phase B); a word-range
        # override (below) beats both for its exact child range.
        # Names come from the run's VoiceNames, which qualifies a voice only
        # while another voice in the recording reads the same (#846).
        names = emission.names
        segment_speaker_id = (
            emission.seg_override.speaker_id if emission.seg_override is not None else None
        )
        # A split piece follows its own voice (#935, Emission.label) when no
        # ruling covers it; line_speaker below keeps the whole line's.
        if emission.seg_override is not None:
            speaker = names.override(emission.seg_override, seg)
            line_speaker = speaker
        else:
            speaker = names.label(emission.label_state, emission.label)
            line_speaker = names.label(emission.line_state, seg.diarization_label)
        verified = rs is not None and rs.verified_at is not None
        # Reflects whether a correction EXISTS, independent of which variant is
        # rendered — so a ?text=raw view still badges "this segment was corrected"
        # while showing the raw evidence.
        corrected = corrected_text is not None
        if emission.child is not None:
            child = emission.child
            child_override = emission.range_override
            child_speaker = (
                names.override(child_override, seg) if child_override is not None else speaker
            )
            # A piece's own review state (slice 3): its verified mark and
            # correction, never the line's.
            piece = emission.piece_state
            lines.append(
                TranscriptLine(
                    start_seconds=child.start_seconds,
                    end_seconds=child.end_seconds,
                    speaker=child_speaker,
                    text=emission_text(emission, text),
                    diarization_label=emission.label,
                    confidence=seg.confidence,
                    # Verify/correct/split all target the immutable parent;
                    # segment_id stays the parent id, and the piece's own
                    # routes address it by ``word_start``.
                    segment_id=seg.id,
                    verified=piece is not None and piece.verified_at is not None,
                    piece_verified=piece is not None and piece.verified_at is not None,
                    corrected=piece is not None and piece.corrected_text is not None,
                    piece_revision=piece.revision if piece is not None else 0,
                    source_segment_id=seg.id,
                    # One queue entry per parent: only the first child counts.
                    review_target=emission.child_index == 0,
                    # The child's exact word range — what the per-child
                    # reassign picker posts to scope a ruling to this child.
                    word_start=child.word_start,
                    word_end=child.word_end,
                    # The child's OWN range override id (None ⇒ inheriting) —
                    # what the picker's <select> binds to, so it reflects true
                    # child-scope, not the resolved (possibly inherited) speaker.
                    word_range_speaker_id=(
                        child_override.speaker_id if child_override is not None else None
                    ),
                    line_speaker=line_speaker,
                    segment_speaker_id=segment_speaker_id,
                )
            )
        else:
            lines.append(
                TranscriptLine(
                    start_seconds=seg.start_seconds,
                    end_seconds=seg.end_seconds,
                    speaker=speaker,
                    text=resolve_body(seg, corrected_text, text),
                    diarization_label=seg.diarization_label,
                    confidence=seg.confidence,
                    segment_id=seg.id,
                    verified=verified,
                    corrected=corrected,
                    source_segment_id=seg.id,
                    review_target=True,
                    # Whole-segment correction provenance (#83). Split children
                    # above deliberately omit these (parent-scoped).
                    correction_trace=seg.correction_trace,
                    corrector_version=seg.corrector_version,
                    segment_speaker_id=segment_speaker_id,
                )
            )
    return _line_verified_on_targets(lines)


def _line_verified_on_targets(lines: list[TranscriptLine]) -> list[TranscriptLine]:
    """Set ``verified`` on each split line's first piece (its review target)
    to whether every piece of the line is verified."""
    done: dict[uuid.UUID, bool] = {}
    for line in lines:
        if line.piece_verified is not None and line.source_segment_id is not None:
            done[line.source_segment_id] = (
                done.get(line.source_segment_id, True) and line.piece_verified
            )
    if not done:
        return lines
    return [
        replace(line, verified=done[line.source_segment_id])
        if line.piece_verified is not None
        and line.review_target
        and line.source_segment_id is not None
        else line
        for line in lines
    ]


def emission_text(emission: Emission, variant: TranscriptText) -> str:
    """The text one emission shows in ``variant``: a split piece's words, or
    under CORRECTED its own correction (slice 3; a line's pieces never
    follow the line's correction); a whole line's :func:`resolve_body`."""
    if emission.child is not None:
        corrected = emission.piece_corrected_text
        if variant is TranscriptText.CORRECTED and corrected is not None:
            return corrected
        return emission.child.text
    return resolve_body(
        emission.seg,
        emission.review.corrected_text if emission.review is not None else None,
        variant,
    )


def resolve_body(
    seg: TranscriptSegment, corrected_text: str | None, variant: TranscriptText
) -> str:
    """The text a variant renders for one segment. RAW is the immutable ASR
    evidence; ENHANCED is the pipeline text (no corrections); CORRECTED (default)
    applies the operator's correction via :func:`effective_text`."""
    if variant is TranscriptText.RAW:
        return seg.raw_text
    if variant is TranscriptText.ENHANCED:
        # IS NOT NULL (not truthiness), so an intentionally-emptied enhanced
        # segment does not resurrect raw text here while the default view shows
        # it empty — the two renderings must agree on the empty-enhanced edge.
        return seg.enhanced_text if seg.enhanced_text is not None else seg.raw_text
    return effective_text(seg, corrected_text)
