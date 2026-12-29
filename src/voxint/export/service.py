"""Shared run export loading and rendering for CLI and HTTP transports."""

import enum
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Literal, TypeVar

from sqlalchemy import select
from sqlalchemy.orm import Session

from voxint.adjudication.attribution import Emission
from voxint.adjudication.transcript import (
    TranscriptLine,
    TranscriptText,
    attributed_transcript,
)
from voxint.adjudication.turns import (
    EffectiveMarks,
    LineKey,
    SegmentTurnSlice,
    SpeakerTurn,
    WordMarkKey,
    attributed_turns,
    emission_anchors,
    export_walk,
    filter_export_line,
    line_key,
    translated_turns,
    word_unit_times,
)
from voxint.adjudication.word_marks import effective_marks
from voxint.api.presentation import (
    format_recorded_date,
    friendly_media_label,
    recorded_from_snapshot,
    title_from_snapshot,
)
from voxint.db.models import DiarizationTurn, PipelineRun, TranscriptSegment
from voxint.export import (
    TranscriptFormat,
    format_short_clock,
    render_transcript,
    to_markdown_turns,
    to_rttm,
    to_txt_clock,
    to_txt_reading,
    to_txt_turns,
)
from voxint.export.filler_lists import NO_FILLER_LIST, FillerList
from voxint.export.fillers import UnplaceableWordMarkError, delete_spans
from voxint.export.reading import layout_turns
from voxint.export.turn_filters import apply_turn_filters


class MarkdownStyle(enum.StrEnum):
    """Available Markdown layouts; txt uses TURNS only."""

    TURNS = "turns"
    BLOCKS = "blocks"


class TxtProfile(enum.StrEnum):
    """Named, complete txt layouts (#833) that never combine with another style.

    ``reading`` is a title line over the untimed speaker turns; ``clock`` is one
    line per segment stamped with its ``m:ss`` start. Each fixes its own timing,
    so the ``timestamps`` option does not change it.
    """

    READING = "reading"
    CLOCK = "clock"


ExportStyle = MarkdownStyle | TxtProfile

# Transcript Markdown defaults to the shared reading layout.
DEFAULT_MARKDOWN_STYLE = MarkdownStyle.TURNS

# The accepted ``style`` values per format, in the order errors list them. txt
# without a style keeps the original bracketed-seconds lines.
MARKDOWN_STYLES: tuple[str, ...] = tuple(MarkdownStyle)
TXT_STYLES: tuple[str, ...] = (MarkdownStyle.TURNS, *TxtProfile)

# The txt styles that take the speaker-turn filters (fillers, repeats).
_TXT_TURN_STYLES = (MarkdownStyle.TURNS, TxtProfile.READING)


class ExportOptionError(ValueError):
    """An invalid export option combination, safe to show to the operator."""


class TranslationMismatchError(Exception):
    """The translation no longer has one text per transcript emission.

    Also raised when a cleaned variant's lines or deletions no longer fit.
    """


@dataclass(frozen=True)
class CleanedVariant:
    """A fresh #758 generation: stored line texts and its deletions as omits."""

    texts: Sequence[str]
    omits: Mapping[WordMarkKey, Literal["omit"]]


class WordMarkPlacementError(Exception):
    """The requested text cannot place effective marks, safe to show to the operator."""

    def __init__(self, session: Session, error: UnplaceableWordMarkError) -> None:
        self.segment_ids = {mark[0] for mark in error.marks}
        starts = session.scalars(select(TranscriptSegment.start_seconds).where(
            TranscriptSegment.id.in_(self.segment_ids),
        ).order_by(TranscriptSegment.start_seconds)).all()

        clocks = ", ".join(dict.fromkeys(format_short_clock(start) for start in starts))
        location = f"segments at {clocks}" if clocks else "some segments"
        super().__init__(
            f"The requested text cannot place the clean-up marks on {location}."
            " Clear the marks in the review console, or export with fillers kept."
        )


def parse_style(raw: str | None, fmt: TranscriptFormat | None) -> ExportStyle | None:
    """Resolve md/txt layouts and reject styles for other formats, including RTTM.

    txt takes ``turns`` or one named profile (:class:`TxtProfile`); md takes
    ``turns`` or ``blocks``. One value per request: styles never compose.
    """
    if raw in (None, ""):
        return DEFAULT_MARKDOWN_STYLE if fmt is TranscriptFormat.MARKDOWN else None
    if fmt is TranscriptFormat.TXT:
        if raw == MarkdownStyle.TURNS:
            return MarkdownStyle.TURNS
        if raw in tuple(TxtProfile):
            return TxtProfile(raw)
        raise ExportOptionError(f"unknown style {raw!r} for txt; valid: {', '.join(TXT_STYLES)}")
    if fmt is not TranscriptFormat.MARKDOWN:
        raise ExportOptionError("style applies to the md and txt formats only")
    try:
        return MarkdownStyle(raw)
    except ValueError as exc:
        raise ExportOptionError(f"unknown style {raw!r}; valid: turns, blocks") from exc


def parse_filter_value(name: str, raw: str | None) -> bool:
    """Parse a keep/drop filter value independently of the export layout."""
    if raw in (None, "", "keep"):
        return False
    if raw == "drop":
        return True
    raise ExportOptionError(f"unknown {name} value {raw!r}; valid: keep, drop")


def parse_marks(raw: str | None, fmt: TranscriptFormat | None) -> bool:
    """Validate ``marks`` (#872): ``apply`` leaves out the words marked Omit.

    The default (absent, empty or ``ignore``) keeps every export as it was. The
    marks apply to every transcript format, never to RTTM, which has no words.
    """
    if raw in (None, "", "ignore"):
        return False
    if raw != "apply":
        raise ExportOptionError(f"unknown marks value {raw!r}; valid: ignore, apply")
    if fmt is None:
        raise ExportOptionError("marks apply to the transcript formats only, not rttm")
    return True


def omit_marks(session: Session, run_id: uuid.UUID) -> dict[WordMarkKey, Literal["omit"]]:
    """The run's effective Omit marks: all ``marks=apply`` uses.

    Keep marks only protect words a filler list would remove, so without one
    they change nothing and are left out.
    """
    return {key: "omit" for key, action in effective_marks(session, run_id).items()
            if action == "omit"}


_Action = TypeVar("_Action", bound=str)


def marks_in_turns(
    turns: Sequence[SpeakerTurn], marks: Mapping[WordMarkKey, _Action],
) -> dict[WordMarkKey, _Action]:
    """The marks these turns' pieces can place; ``marks=apply`` skips the rest.

    The reading view's text uses the same rule (#880), and so does
    ``marks=apply`` with ``fillers=drop`` (Keep marks included), so a mark the
    shown text can no longer place is skipped. The menu's stale note counts
    the skipped Omit marks only: a skipped Keep mark lets the filler list
    remove its word without a note.
    """
    if not marks:
        return {}
    in_pieces = {
        (anchor.segment_id, anchor.token_start, anchor.token_end)
        for turn in turns for piece in turn.pieces for anchor in piece.anchors
    }
    return {key: action for key, action in marks.items() if key in in_pieces}


def placed_keys(emissions: Sequence[Emission], text: TranscriptText) -> set[WordMarkKey]:
    """Every word identity the shown ``text`` of these emissions can place a mark on."""
    return {
        (anchor.segment_id, anchor.token_start, anchor.token_end)
        for emission in emissions
        for anchor in emission_anchors(emission, text=text).anchors
    }


def kept_word_time(
    times: Mapping[tuple[int, int], tuple[float, float]], tokens: tuple[int, int],
) -> tuple[float, float]:
    """A kept word's (start, end) by its token range.

    Anchors and word units both come from ``_word_units`` over the same words,
    so every anchor has a unit (pinned by a test). A miss is a projection bug:
    raise it plainly rather than guess a time.
    """
    span = times.get(tokens)
    if span is None:
        raise RuntimeError(
            f"no word timing for tokens {tokens[0]}-{tokens[1]}: the word anchors and"
            " word units of this line disagree"
        )
    return span


def _lines_without_omits(
    emissions: Sequence[Emission],
    lines: Sequence[TranscriptLine],
    omits: Mapping[WordMarkKey, Literal["omit"]],
    text: TranscriptText,
) -> list[TranscriptLine]:
    """Each emission's line with its Omit-marked words removed under the omit rules.

    See :func:`_line_without_omits`; a line left with no words is dropped, as
    the turn exports drop an empty turn. ``omits`` holds only marks the text
    places (the caller filters them).
    """
    out: list[TranscriptLine] = []
    for line, emission in zip(lines, emissions, strict=True):
        kept = _line_without_omits(emission, line, omits, text)
        if kept is not None:
            out.append(kept)
    return out


def _line_without_omits(
    emission: Emission,
    line: TranscriptLine,
    omits: Mapping[WordMarkKey, Literal["omit"]],
    text: TranscriptText,
) -> TranscriptLine | None:
    """One line with its Omit-marked words removed, or ``None`` when none are left.

    The same F2-F4 punctuation and capitalisation as the speaker-turn exports
    (:func:`~voxint.export.fillers.delete_spans`). When the line's first or
    last words go, its times narrow to the kept words'
    (:func:`word_unit_times`), as the turns exports time a turn by its pieces;
    a line or split piece under an operator ruling keeps its interval there
    and here.
    """
    anchors = emission_anchors(emission, text=text).anchors
    keys = [(a.segment_id, a.token_start, a.token_end) for a in anchors]
    mine = [key for key in keys if key in omits]
    if not mine:
        return line
    body = delete_spans(line.text, anchors, mine)
    if not any(char.isalnum() for char in body):
        return None
    start, end = line.start_seconds, line.end_seconds
    times = word_unit_times(emission)
    kept = [key for key in keys if key not in omits]
    if times and kept:
        if keys[0] in omits:
            start = kept_word_time(times, kept[0][1:])[0]
        if keys[-1] in omits:
            end = kept_word_time(times, kept[-1][1:])[1]
    return filter_export_line(
        replace(line, text=body, start_seconds=start, end_seconds=end),
        omitted={(key[1], key[2]) for key in mine},
    )


def marked_export_turns(
    emissions: Sequence[Emission],
    lines: Sequence[TranscriptLine],
    omits: Mapping[WordMarkKey, Literal["omit"]],
) -> dict[LineKey, tuple[SegmentTurnSlice, ...]]:
    """Where the editor's downloads give a line to other voices (#872, #901),
    keyed by segment and split child (:data:`~voxint.adjudication.turns.LineKey`).

    The editor's links ask for the reviewed text with ``marks=apply``, so its
    note follows the lines those downloads print: ``lines`` from the same walk
    (:func:`~voxint.adjudication.turns.walk_lines`, reviewed text) with the
    Omit marks removed by :func:`_line_without_omits`. A whole segment appears
    only while its line still has two or more voice parts; once the marks leave
    one voice, the download prints it whole and there is no split to name. A
    split piece appears while the downloads still give some of its words to a
    voice other than its line's: as two or more voice parts, or, when one other
    voice holds all of them, as that voice alone (its line's ``voiced_by``). Each
    slice starts where its part does in the files. ``omits`` are the run's
    effective Omit marks; any the reviewed text cannot place are skipped, as
    the downloads skip them.
    """
    text = TranscriptText.CORRECTED
    placed = placed_keys(emissions, text) if omits else set()
    placeable = {key: action for key, action in omits.items() if key in placed}
    out: dict[LineKey, tuple[SegmentTurnSlice, ...]] = {}
    for emission, line in zip(emissions, lines, strict=True):
        if not line.voice_parts and line.voiced_by is None:
            continue
        shown = _line_without_omits(emission, line, placeable, text) if placeable else line
        if shown is None:
            continue
        if shown.voiced_by is not None:
            # A piece the downloads print whole under one other voice (#901).
            out[line_key(emission)] = (
                SegmentTurnSlice(shown.speaker, shown.text.strip(), shown.start_seconds),
            )
        elif len(shown.voice_parts) >= 2:
            out[line_key(emission)] = tuple(
                SegmentTurnSlice(part.speaker, part.text, part.start_seconds)
                for part in shown.voice_parts
            )
    return out


def _parse_turn_filter(
    name: str,
    raw: str | None,
    fmt: TranscriptFormat | None,
    style: ExportStyle | None,
) -> bool:
    if raw in (None, ""):
        return False
    if not (
        (fmt is TranscriptFormat.MARKDOWN and style is MarkdownStyle.TURNS)
        or (fmt is TranscriptFormat.TXT and style in _TXT_TURN_STYLES)
    ):
        raise ExportOptionError(f"{name} applies to md turns, txt turns and txt reading only")
    return parse_filter_value(name, raw)


def parse_fillers(
    raw: str | None,
    fmt: TranscriptFormat | None,
    style: ExportStyle | None,
) -> bool:
    """Validate the opt-in filler filter before loading any transcript data."""
    return _parse_turn_filter("fillers", raw, fmt, style)


def parse_repeats(
    raw: str | None,
    fmt: TranscriptFormat | None,
    style: ExportStyle | None,
) -> bool:
    """Validate the opt-in repeated-word filter before loading any transcript data."""
    return _parse_turn_filter("repeats", raw, fmt, style)


def recording_name(run: PipelineRun) -> str:
    """The recording's display name: the frozen sidecar title, else the cleaned basename.

    The reading view's heading and the txt ``reading`` profile's title line both
    read it here, so they cannot disagree. Deterministic for a run: the
    snapshot is frozen at submit, and whitespace runs (line breaks included)
    collapse to one space.
    """
    return friendly_media_label(title_from_snapshot(run.sidecar), run.media_item.source_path)


def _run_recording_name(session: Session, run_id: uuid.UUID) -> str:
    run = session.get(PipelineRun, run_id)
    if run is None:
        raise ValueError(f"run {run_id} not found")
    return recording_name(run)


def export_title(session: Session, run_id: uuid.UUID) -> str:
    """Use :func:`recording_name` for the Markdown export header.

    A known recording date follows as ``<title> | <D Mon YYYY>``: the frozen
    sidecar ``recorded`` value first, else the source file's creation date. The
    Markdown renderer escapes the whole header, so the separator reads ``\\|``.
    """
    run = session.get(PipelineRun, run_id)
    if run is None:
        raise ValueError(f"run {run_id} not found")
    title = recording_name(run)
    recorded = recorded_from_snapshot(run.sidecar) or run.media_item.recorded_on
    return f"{title} | {format_recorded_date(recorded)}" if recorded is not None else title


@dataclass(frozen=True)
class RenderedTranscript:
    content: str
    fillers_removed: int
    repeats_removed: int
    omitted: int = 0
    kept: int = 0


def filler_report_comment(
    fillers: FillerList, removed: int, *, omitted: int = 0, kept: int = 0,
) -> str:
    """Describe the effective custom list and this export's removal count.

    A language without a preset (#756) names that reason instead of a preset.
    """
    detail = f"<!-- Filler words left out: {removed}. "
    note = fillers.no_preset_note
    if note is not None:
        detail += note
    else:
        detail += f"Preset {fillers.preset_version}"
        if fillers.extra_entries:
            detail += f"; also removed: {', '.join(fillers.extra_entries)}"
    if fillers.effective_keeps:
        detail += f"; kept: {', '.join(fillers.effective_keeps)}"
    if omitted:
        detail += f"; words you left out: {omitted}"
    if kept:
        detail += f"; fillers you kept: {kept}"
    return detail + ". The saved transcript is unchanged. -->"


def render_run_transcript(
    session: Session,
    run_id: uuid.UUID,
    fmt: TranscriptFormat,
    *,
    text: TranscriptText,
    timestamps: bool = True,
    style: ExportStyle | None = None,
    translated_texts: Sequence[str] | None = None,
    fillers: FillerList | None = None,
    drop_repeats: bool = False,
    cleaned: CleanedVariant | None = None,
    apply_marks: bool = False,
) -> str:
    """Render through the shared report without repeating attribution or filtering."""
    return render_run_transcript_report(
        session, run_id, fmt, text=text, timestamps=timestamps, style=style,
        translated_texts=translated_texts, fillers=fillers, drop_repeats=drop_repeats,
        cleaned=cleaned, apply_marks=apply_marks,
    ).content


def render_run_transcript_report(
    session: Session,
    run_id: uuid.UUID,
    fmt: TranscriptFormat,
    *,
    text: TranscriptText,
    timestamps: bool = True,
    style: ExportStyle | None = None,
    translated_texts: Sequence[str] | None = None,
    fillers: FillerList | None = None,
    drop_repeats: bool = False,
    cleaned: CleanedVariant | None = None,
    apply_marks: bool = False,
) -> RenderedTranscript:
    """Load one attributed view and report its render-time filter counts.

    ``cleaned`` renders the #758 variant over the CORRECTED text: segment
    formats substitute its stored lines, and turns apply its deletions as omit
    marks so speaker attribution matches the reviewed turns export.

    The txt ``reading`` profile takes the turns path (so the turn filters,
    translations and the cleaned variant work as for ``turns``) and the
    ``clock`` profile the segment path; both ignore ``timestamps``.

    ``apply_marks`` (#872) leaves out the words marked Omit and nothing else:
    the turn layouts run the filler pass with every filler kept, the segment
    layouts rewrite each line. With ``fillers`` the marks apply already. A run
    with no Omit mark renders exactly as without it. A mark the requested text
    cannot place is skipped, never refused.
    """
    resolved = parse_style(style, fmt)
    if apply_marks and translated_texts is not None:
        raise ExportOptionError("marks cannot be combined with a translation")
    if apply_marks and cleaned is not None:
        raise ExportOptionError("marks cannot be combined with the cleaned variant")
    # marks=apply skips an Omit mark the requested text can no longer place
    # (it stays in the file; the editor's menu says so), unlike fillers=drop,
    # which refuses. The turn layouts check their own pieces, the segment
    # layouts the walk's anchors.
    marked = omit_marks(session, run_id) if apply_marks and fillers is None else {}
    if cleaned is not None and (
        text is not TranscriptText.CORRECTED
        or translated_texts is not None
        or fillers is not None
        or drop_repeats
    ):
        raise ExportOptionError(
            "the cleaned variant renders the reviewed text alone, without"
            " a translation, fillers or repeats"
        )
    if fillers is not None:
        if translated_texts is not None:
            raise ExportOptionError("fillers cannot be combined with a translation")
        parse_fillers("drop", fmt, resolved)
    if drop_repeats:
        if translated_texts is not None:
            raise ExportOptionError("repeats cannot be combined with a translation")
        parse_repeats("drop", fmt, resolved)
    if fmt in (TranscriptFormat.MARKDOWN, TranscriptFormat.TXT) and resolved in (
        MarkdownStyle.TURNS, TxtProfile.READING,
    ):
        if cleaned is not None:
            turns = attributed_turns(session, run_id, text=text)
            try:
                filtered = apply_turn_filters(
                    turns, fillers=NO_FILLER_LIST, drop_repeats=False, marks=dict(cleaned.omits),
                )
            except UnplaceableWordMarkError as exc:
                raise TranslationMismatchError from exc
            paragraphs = layout_turns(filtered.turns)
            if resolved is TxtProfile.READING:
                content = to_txt_reading(_run_recording_name(session, run_id), paragraphs)
            elif fmt is TranscriptFormat.TXT:
                content = to_txt_turns(paragraphs, timestamps=timestamps)
            else:
                content = to_markdown_turns(
                    paragraphs, header=export_title(session, run_id), timestamps=timestamps,
                )
            return RenderedTranscript(content, 0, 0, filtered.omitted)
        if translated_texts is None:
            turns = attributed_turns(session, run_id, text=text)
        else:
            try:
                turns = translated_turns(session, run_id, translated_texts)
            except ValueError as exc:
                raise TranslationMismatchError from exc
        omits = marks_in_turns(turns, marked)
        if fillers is None:
            turn_marks: EffectiveMarks | None = omits or None
        elif apply_marks:
            # #880: the console's links send marks=apply with fillers=drop, and
            # skip a mark the text cannot place, as marks=apply alone does.
            turn_marks = marks_in_turns(turns, effective_marks(session, run_id))
        else:
            # fillers=drop alone (/api/v1, the CLI) still refuses such a mark.
            turn_marks = effective_marks(session, run_id)
        try:
            filtered = apply_turn_filters(
                turns,
                # Marks alone: the filler pass with every filler kept applies them.
                fillers=NO_FILLER_LIST if omits else fillers,
                drop_repeats=drop_repeats,
                marks=turn_marks,
            )
        except UnplaceableWordMarkError as exc:
            raise WordMarkPlacementError(session, exc) from exc
        paragraphs = layout_turns(filtered.turns)
        if resolved is TxtProfile.READING:
            content = to_txt_reading(_run_recording_name(session, run_id), paragraphs)
        elif fmt is TranscriptFormat.TXT:
            content = to_txt_turns(paragraphs, timestamps=timestamps)
        else:
            content = to_markdown_turns(
                paragraphs,
                header=export_title(session, run_id),
                timestamps=timestamps,
            )
            if fillers is not None and (
                not fillers.is_default or filtered.omitted or filtered.kept
            ):
                comment = filler_report_comment(
                    fillers, filtered.fillers_removed, omitted=filtered.omitted, kept=filtered.kept,
                )
                content += ("\n" if content else "") + comment + "\n"
        return RenderedTranscript(
            content, filtered.fillers_removed, filtered.repeats_removed,
            filtered.omitted, filtered.kept,
        )
    if cleaned is not None:
        translated_texts = cleaned.texts
    if translated_texts is not None:
        # A translation or the LLM clean-up replaces each line's text, so its
        # words no longer line up with the recorded timings: those lines stay
        # whole, under the line's speaker, as the reading layouts keep a
        # translation (#872). marks=apply is refused with either above.
        lines = attributed_transcript(session, run_id, text=text)
        if len(lines) != len(translated_texts):
            raise TranslationMismatchError
        lines = [
            replace(line, text=body) for line, body in zip(lines, translated_texts, strict=True)
        ]
    else:
        # One walk gives the lines with their word evidence (timed words and
        # each voice's share of a divided line) and the anchors marks need.
        emissions, lines = export_walk(session, run_id, text=text)
        placed = placed_keys(emissions, text) if marked else set()
        if omits := {key: action for key, action in marked.items() if key in placed}:
            lines = _lines_without_omits(emissions, lines, omits, text)
    if resolved is TxtProfile.CLOCK:
        return RenderedTranscript(to_txt_clock(lines), 0, 0)
    return RenderedTranscript(render_transcript(lines, fmt, timestamps=timestamps), 0, 0)


def render_run_rttm(session: Session, run_id: uuid.UUID) -> str:
    """Render raw diarization labels, loading only the required timing columns."""
    turns = session.execute(select(
        DiarizationTurn.start_seconds, DiarizationTurn.end_seconds, DiarizationTurn.label,
    ).where(DiarizationTurn.pipeline_run_id == run_id).order_by(DiarizationTurn.turn_index)).all()
    return to_rttm(turns, str(run_id))
