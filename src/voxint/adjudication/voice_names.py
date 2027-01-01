"""The one place a voice's shown name is decided, per recording (#846).

A label's plain name comes from :func:`label_display_name`: its speaker's name
when a ruling names one, otherwise "Voice N" from its own label number
(``SPEAKER_06`` is "Voice 7"), with excluded and unknown rulings annotated. A
per-line override shows its speaker's name (:func:`segment_speaker`).

Plain names can collide inside one recording. An unnamed label reads "Voice 7"
from its label number while another label resolves to a roster speaker a person
named "Voice 7", or a per-line override names an auto-saved "Voice 7" from a
different recording. :class:`VoiceNames` holds the run's qualifiers and the
placeholders it shows by their own labels (below), and every reader (the transcript, the editor and
its islands, every export, the run assets, the search index, the API,
``voxint speakers list``, Explore results and saved quotes) names voices
through it, so they all show the same
string.

The rule, comparing names with ``str.casefold`` as the CLI does:

- The voices of a recording are its label states, less excluded and unknown
  ones, plus every speaker an active per-line override names. Labels that
  resolve to the same speaker are one voice.
- A voice that shows its own label's "Voice N" (an unnamed label, or an
  unnamed placeholder shown by its label) never gets a qualifier.
- When a roster speaker's name reads the same as one of those "Voice N"
  names, every roster speaker with that name gets "(saved voice)".
- When only roster speakers share a name (names are unique as stored, so they
  differ in case, like a person named "voice 2" and a placeholder "Voice 2"
  that only an override names), the unnamed auto-saved placeholders get
  "(saved voice)" and a name a person chose stays as it is.

An unnamed auto-saved placeholder is a voice with no name yet, so in a
recording it shows that recording's own "Voice N" rather than the number
auto-enrollment gave it in the speakers list (#880): a voice saved as "Voice 1"
from this recording's ``SPEAKER_05`` reads "Voice 6" on its card, its lines, the
merge list and every export, and the card adds where it is saved. When several
labels resolve to the same placeholder they are one voice and share one name:
the label auto-enrollment recorded for that speaker in this recording (created
or linked), even if a later ruling on it replaced the auto-enroll one, else the
lowest-numbered one. Once a person
renames the placeholder it is no longer one and shows its name. A placeholder
that only a per-line override names has no label here, so it keeps its stored
name and the clash rule below.

The rule reads only who the voices are, never their order, so the same state
always gives the same text. With no clash every name is the plain one, byte for
byte, and stored names never change: a qualifier appears while the clash exists
and goes when it does.
"""

import re
import uuid
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime

from sqlalchemy import Select, select
from sqlalchemy.orm import Session, aliased

from voxint.adjudication.piece_voice import piece_labels, turn_lookups_for_runs
from voxint.adjudication.resolver import (
    LabelState,
    Resolution,
    SegmentOverride,
    WordRangeKey,
    label_states,
    label_states_for_runs,
    segment_states,
    segment_states_for_runs,
    word_range_states,
    word_range_states_for_runs,
)
from voxint.adjudication.splits import (
    DerivedChild,
    WordToken,
    boundaries_for_run,
    boundaries_for_runs,
    derive_children,
    splittable_words,
)
from voxint.db.models import (
    AdjudicationDecision,
    Decision,
    PipelineRun,
    SegmentReviewState,
    Speaker,
    TranscriptSegment,
)
from voxint.speakers.auto_enroll import NAME_PREFIX
from voxint.speakers.roster import QUALIFIER_SUFFIX as QUALIFIER_SUFFIX
from voxint.speakers.roster import SAVED_VOICE_QUALIFIER as SAVED_VOICE_QUALIFIER
from voxint.speakers.roster import ends_with_qualifier

# Rulings under which a label shows its speaker's name.
NAMED_RESOLUTIONS = frozenset(
    {Resolution.HUMAN_ASSIGN, Resolution.GROUNDED_COSINE, Resolution.AUTO_ENROLL}
)
_NOT_A_CLASH = frozenset({Resolution.HUMAN_EXCLUDE, Resolution.HUMAN_UNKNOWN})

# What an excluded or unknown label reads as, after its own name, in the words
# the rail's buttons use (#893): "Voice 3 (not a person)", "Voice 3 (can't tell)".
EXCLUDED_NOTE = "not a person"
UNKNOWN_NOTE = "can't tell"

_SPEAKER_RE = re.compile(r"^SPEAKER_(\d+)$")


def humanize_label(label: str) -> str:
    """Convert SPEAKER_00 to 'Voice 1'; pass through other labels."""
    m = _SPEAKER_RE.match(label)
    return f"Voice {int(m.group(1)) + 1}" if m else label


def label_display_name(state: LabelState | None, label: str | None) -> str:
    """A label's plain name, before the run's clash qualifier.

    Readers show :meth:`VoiceNames.label` instead; this is the input to the
    clash rule and to the CLI's voice lookup.
    """
    label = label or "(no speaker)"
    if state is None:
        return humanize_label(label)
    if state.resolution in NAMED_RESOLUTIONS:
        return state.speaker_name or humanize_label(label)
    if state.resolution is Resolution.HUMAN_EXCLUDE:
        return f"{humanize_label(label)} ({EXCLUDED_NOTE})"
    if state.resolution is Resolution.HUMAN_UNKNOWN:
        return f"{humanize_label(label)} ({UNKNOWN_NOTE})"
    return humanize_label(label)


def segment_speaker(override: SegmentOverride, seg: TranscriptSegment) -> str:
    """A per-line override's plain name, before the run's clash qualifier.

    Segment scope only assigns (inherit is filtered out upstream), so an override
    always names a speaker; fall back to the raw label only if the assigned
    speaker somehow has no name.
    """
    return override.speaker_name or seg.diarization_label or "(no speaker)"


def _override_plain(override: SegmentOverride, label: str | None) -> str:
    """:func:`segment_speaker` from the line's label alone."""
    return override.speaker_name or label or "(no speaker)"


def _qualified(plain: str, qualifier: str | None) -> str:
    return f"{plain} ({qualifier})" if qualifier else plain


def _named_speaker(state: LabelState | None) -> uuid.UUID | None:
    """The roster speaker whose name ``state`` would show, or None."""
    if (
        state is None
        or state.resolution not in NAMED_RESOLUTIONS
        or state.speaker_id is None
        or not state.speaker_name
    ):
        return None
    return state.speaker_id


@dataclass(frozen=True)
class VoiceNames:
    """One recording's qualifiers, keyed by the roster speaker they mark, and
    the unnamed placeholders it shows by one of its own labels.

    Only roster speakers are ever qualified; an unnamed label keeps its
    "Voice N". Empty when nothing clashes and no placeholder is shown here,
    so every name is the plain one.
    """

    qualifiers: Mapping[uuid.UUID, str] = field(default_factory=dict)
    # Unnamed placeholder speaker -> the label of this recording whose
    # "Voice N" it shows (#880).
    placeholder_labels: Mapping[uuid.UUID, str] = field(default_factory=dict)

    def label_qualifier(self, state: LabelState | None) -> str | None:
        """The qualifier a label's shown name carries, or None."""
        speaker_id = _named_speaker(state)
        return self.qualifiers.get(speaker_id) if speaker_id is not None else None

    def plain(self, state: LabelState | None, label: str | None) -> str:
        """A label's shown name without the clash qualifier."""
        speaker_id = _named_speaker(state)
        if speaker_id is not None and speaker_id in self.placeholder_labels:
            return humanize_label(self.placeholder_labels[speaker_id])
        return label_display_name(state, label)

    def label(self, state: LabelState | None, label: str | None) -> str:
        """The name a label shows in this recording."""
        return _qualified(self.plain(state, label), self.label_qualifier(state))

    def unnamed_saved(self, state: LabelState | None) -> uuid.UUID | None:
        """The unnamed placeholder a label shows by this recording's own
        "Voice N" (#880), or None when it shows a name."""
        speaker_id = _named_speaker(state)
        return speaker_id if speaker_id in self.placeholder_labels else None

    def saved_as(self, state: LabelState | None) -> str | None:
        """The speakers-list name of the unnamed placeholder a label shows by
        this recording's own "Voice N" (#880), or None when it shows that
        name itself."""
        speaker_id = _named_speaker(state)
        if state is None or speaker_id is None or speaker_id not in self.placeholder_labels:
            return None
        return state.speaker_name

    def override(self, override: SegmentOverride, seg: TranscriptSegment) -> str:
        """The name a per-line override shows in this recording."""
        return self.override_on(override, seg.diarization_label)

    def override_on(self, override: SegmentOverride, label: str | None) -> str:
        """:meth:`override` for a line known only by its diarization label."""
        if override.speaker_name and override.speaker_id in self.placeholder_labels:
            return humanize_label(self.placeholder_labels[override.speaker_id])
        qualifier = self.qualifiers.get(override.speaker_id) if override.speaker_name else None
        return _qualified(_override_plain(override, label), qualifier)

    def override_saved_as(self, override: SegmentOverride) -> str | None:
        """The speakers-list name of the unnamed placeholder a per-line
        override shows by this recording's "Voice N", or None when it shows
        that name itself."""
        if override.speaker_name and override.speaker_id in self.placeholder_labels:
            return override.speaker_name
        return None


def build_voice_names(
    session: Session,
    states: Iterable[LabelState],
    overrides: Iterable[SegmentOverride],
    segment_labels: Iterable[str | None] = (),
    *,
    run_id: uuid.UUID | None = None,
    lookups: "PlaceholderLookups | None" = None,
) -> VoiceNames:
    """Apply the module's clash rule to one recording's voices.

    ``overrides`` are the per-line overrides somebody can see (see
    :func:`visible_overrides`). ``segment_labels`` are the labels the run's
    lines carry: one with no resolver state still prints its "Voice N", so it
    counts as an unnamed voice. ``run_id`` lets a placeholder several labels
    resolve to keep the label auto-enrollment recorded for it. ``lookups``
    supplies the placeholder facts preloaded for many runs (see
    :func:`line_names`), so this issues no query.
    """
    rows = list(states)
    placeholder_labels = _placeholder_labels(session, rows, run_id, lookups)
    unnamed_labels: set[str] = {
        humanize_label(label).casefold() for label in placeholder_labels.values()
    }
    speakers: dict[uuid.UUID, str] = {}
    for state in rows:
        if state.resolution in _NOT_A_CLASH:
            continue
        if (
            state.resolution in NAMED_RESOLUTIONS
            and state.speaker_id is not None
            and state.speaker_name
        ):
            if state.speaker_id not in placeholder_labels:
                speakers[state.speaker_id] = state.speaker_name
        else:
            unnamed_labels.add(label_display_name(state, state.label).casefold())
    with_state = {state.label for state in rows}
    for label in segment_labels:
        if (label or "") not in with_state:
            unnamed_labels.add(label_display_name(None, label).casefold())
    for override in overrides:
        if override.speaker_name and override.speaker_id not in placeholder_labels:
            speakers[override.speaker_id] = override.speaker_name

    # A name stored before 0.54 can end in the qualifier ("Voice 2 (saved
    # voice)"). It is grouped by what it reads as without that tail, so it
    # meets the voices it would be mistaken for.
    by_name: dict[str, list[uuid.UUID]] = {}
    for speaker_id, name in speakers.items():
        by_name.setdefault(_base_name(name).casefold(), []).append(speaker_id)

    qualifiers: dict[uuid.UUID, str] = {}
    roster_only: list[uuid.UUID] = []
    for folded, ids in by_name.items():
        if folded in unnamed_labels:
            qualifiers.update(dict.fromkeys(ids, SAVED_VOICE_QUALIFIER))
        elif len(ids) > 1:
            roster_only.extend(i for i in ids if placeholder_name(speakers[i]))
            # A qualifier-looking stored name is marked too, so it can never
            # read as another voice's qualified name.
            qualifiers.update(
                (i, SAVED_VOICE_QUALIFIER) for i in ids if ends_with_qualifier(speakers[i])
            )
    if roster_only:
        placeholders = (
            lookups.unnamed.intersection(roster_only)
            if lookups is not None
            else unnamed_placeholder_ids(session, roster_only)
        )
        qualifiers.update(dict.fromkeys(placeholders, SAVED_VOICE_QUALIFIER))
    return VoiceNames(qualifiers, placeholder_labels)


def _label_order(label: str) -> tuple[float, str]:
    """Sort key for labels: by label number, then as text."""
    m = _SPEAKER_RE.match(label)
    return (int(m.group(1)) if m else float("inf"), label)


def _auto_enrolled_labels(
    session: Session, run_id: uuid.UUID, speaker_ids: Iterable[uuid.UUID]
) -> set[tuple[uuid.UUID, str]]:
    """(speaker, label) pairs auto-enrollment recorded in ``run_id``: the
    system's own auto-enroll decision, which stays in the ledger when a later
    ruling replaces it, so the pick does not move with later edits. A row a
    REVOKE voids (an undone auto-save, or a restart from transcription, which
    can reuse the label names) no longer counts."""
    recorded = _auto_enrolled_labels_for_runs(session, [run_id], speaker_ids)
    return recorded.get(run_id, set())


def _auto_enrolled_labels_for_runs(
    session: Session, run_ids: Iterable[uuid.UUID], speaker_ids: Iterable[uuid.UUID]
) -> dict[uuid.UUID, set[tuple[uuid.UUID, str]]]:
    """:func:`_auto_enrolled_labels` for many runs in one query, keyed by run."""
    ids = list(speaker_ids)
    runs = list(run_ids)
    if not ids or not runs:
        return {}
    revoke = aliased(AdjudicationDecision)
    voided = (
        select(1)
        .where(
            revoke.pipeline_run_id == AdjudicationDecision.pipeline_run_id,
            revoke.voids_decision_id == AdjudicationDecision.id,
            revoke.decision == Decision.REVOKE.value,
        )
        .correlate(AdjudicationDecision)
        .exists()
    )
    rows = session.execute(
        select(
            AdjudicationDecision.pipeline_run_id,
            AdjudicationDecision.speaker_id,
            AdjudicationDecision.diarization_label,
        ).where(
            AdjudicationDecision.pipeline_run_id.in_(runs),
            AdjudicationDecision.decision == Decision.AUTO_ENROLL.value,
            AdjudicationDecision.operator == "system:auto_enroll",
            AdjudicationDecision.speaker_id.in_(ids),
            ~voided,
        )
    ).all()
    out: dict[uuid.UUID, set[tuple[uuid.UUID, str]]] = {}
    for run, sid, label in rows:
        if sid is not None and label is not None:
            out.setdefault(run, set()).add((sid, label))
    return out


def placeholder_shown_name(
    session: Session,
    run_id: uuid.UUID,
    speaker_id: uuid.UUID,
    label: str,
    *,
    before: datetime | None,
) -> str:
    """The "Voice N" an unnamed placeholder showed in ``run_id`` when ``label``
    renamed it, rebuilt from the ledger for a replayed rename. ``before`` is
    when the rename's transaction began (its own decision's ``created_at``):
    only rulings written earlier count, so later rulings and undos cannot
    move the number. The labels that then named the speaker (``label``
    always among them) are the candidates; the one auto-enrollment recorded
    for it is preferred, else the lowest, as :func:`_placeholder_labels`
    picks. A label the speaker held only through a voice match is not in the
    ledger, so it is not a candidate. Without ``before``, ``label`` itself."""
    if before is None:
        return humanize_label(label)
    rows = session.scalars(
        select(AdjudicationDecision)
        .where(
            AdjudicationDecision.pipeline_run_id == run_id,
            AdjudicationDecision.transcript_segment_id.is_(None),
            AdjudicationDecision.created_at < before,
        )
        .order_by(AdjudicationDecision.created_at.desc(), AdjudicationDecision.id.desc())
    ).all()
    voided = {
        row.voids_decision_id
        for row in rows
        if row.decision == Decision.REVOKE.value and row.voids_decision_id is not None
    }
    live = [row for row in rows if row.decision != Decision.REVOKE.value and row.id not in voided]
    newest: dict[str, AdjudicationDecision] = {}
    for row in live:
        newest.setdefault(row.diarization_label, row)
    held = {lab for lab, row in newest.items() if row.speaker_id == speaker_id} | {label}
    recorded = {
        row.diarization_label
        for row in live
        if row.decision == Decision.AUTO_ENROLL.value
        and row.operator == "system:auto_enroll"
        and row.speaker_id == speaker_id
    } & held
    return humanize_label(min(recorded or held, key=_label_order))


def _placeholder_labels(
    session: Session,
    rows: list[LabelState],
    run_id: uuid.UUID | None,
    lookups: "PlaceholderLookups | None" = None,
) -> dict[uuid.UUID, str]:
    """Each unnamed placeholder a label of this recording resolves to, with
    the label whose "Voice N" it shows: the one auto-enrollment recorded for
    it here (the voice it was saved from, or matched), else the
    lowest-numbered. Without ``run_id``, a label whose current ruling is the
    auto-enroll one stands in for that record."""
    by_speaker: dict[uuid.UUID, list[LabelState]] = {}
    for state in rows:
        speaker_id = _named_speaker(state)
        if speaker_id is not None and state.speaker_name and placeholder_name(state.speaker_name):
            by_speaker.setdefault(speaker_id, []).append(state)
    if not by_speaker:
        return {}
    unnamed = (
        lookups.unnamed.intersection(by_speaker)
        if lookups is not None
        else unnamed_placeholder_ids(session, by_speaker)
    )
    shared = [sid for sid in unnamed if len(by_speaker[sid]) > 1]
    # Only a placeholder several labels share needs the ledger, so most
    # recordings pay no extra query.
    if lookups is not None:
        recorded = set(lookups.recorded.get(run_id, ())) if run_id is not None else set()
    else:
        recorded = (
            _auto_enrolled_labels(session, run_id, shared)
            if run_id is not None and shared
            else set()
        )

    def preferred(speaker_id: uuid.UUID, state: LabelState) -> bool:
        if run_id is not None:
            return (speaker_id, state.label) in recorded
        return state.resolution is Resolution.AUTO_ENROLL

    return {
        speaker_id: min(
            states,
            key=lambda s: (not preferred(speaker_id, s), *_label_order(s.label)),
        ).label
        for speaker_id, states in by_speaker.items()
        if speaker_id in unnamed
    }


def _base_name(name: str) -> str:
    """``name`` without any trailing "(saved voice)" tails."""
    base = name.strip()
    tail = QUALIFIER_SUFFIX.strip()
    while base.casefold().endswith(tail):
        base = base[: -len(tail)].rstrip()
    return base


def visible_overrides(
    overrides: Mapping[uuid.UUID, SegmentOverride],
    range_overrides: Mapping[WordRangeKey, SegmentOverride],
    children: Mapping[uuid.UUID, list[DerivedChild] | None],
) -> list[SegmentOverride]:
    """The per-line overrides somebody can see, given each split line's pieces.

    ``children`` maps a split line's id to its derived pieces (the walk emits a
    line whole when it has fewer than two). A word-range override shows only
    when its range is one of its line's current pieces; a whole-line override
    shows unless every piece has its own range override. The walk and
    :func:`run_voice_names` both call this, so they count the same voices.
    """
    visible: list[SegmentOverride] = []
    for segment_id, override in overrides.items():
        pieces = children.get(segment_id)
        if (
            pieces is None
            or len(pieces) < 2
            or any((segment_id, p.word_start, p.word_end) not in range_overrides for p in pieces)
        ):
            visible.append(override)
    for (segment_id, start, end), override in range_overrides.items():
        pieces = children.get(segment_id)
        if pieces is not None and len(pieces) > 1 and any(
            p.word_start == start and p.word_end == end for p in pieces
        ):
            visible.append(override)
    return visible


def run_voice_names(
    session: Session,
    run_id: uuid.UUID,
    *,
    states: Iterable[LabelState] | Mapping[str, LabelState] | None = None,
    overrides: Mapping[uuid.UUID, SegmentOverride] | None = None,
) -> VoiceNames:
    """A recording's qualifiers, for a reader that does not walk the transcript.

    ``states`` reuses the caller's label resolution, so a card's name matches
    the card's own ruling, and ``overrides`` the caller's
    :func:`segment_states`. The walk (:func:`walk_attributions`) builds the
    same object from what it already loaded; this loads the overrides, the
    split lines and the lines' labels in four bulk queries.
    """
    if states is None:
        rows: Iterable[LabelState] = label_states(session, run_id)
    elif isinstance(states, Mapping):
        rows = states.values()
    else:
        rows = states
    if overrides is None:
        overrides = segment_states(session, run_id)
    range_overrides = word_range_states(session, run_id)
    boundaries = boundaries_for_run(session, run_id)
    split_lines = (
        session.scalars(
            select(TranscriptSegment).where(TranscriptSegment.id.in_(list(boundaries)))
        ).all()
        if boundaries
        else []
    )
    children = {seg.id: derive_children(seg, boundaries[seg.id]) for seg in split_lines}
    labels = session.scalars(
        select(TranscriptSegment.diarization_label)
        .where(TranscriptSegment.pipeline_run_id == run_id)
        .distinct()
    ).all()
    return build_voice_names(
        session,
        rows,
        visible_overrides(overrides, range_overrides, children),
        labels,
        run_id=run_id,
    )


def run_voice_names_for_runs(
    session: Session,
    states_by_run: Mapping[uuid.UUID, Iterable[LabelState]],
) -> dict[uuid.UUID, VoiceNames]:
    """:func:`run_voice_names` for many runs at once, keyed by run: a fixed
    number of queries however many runs. ``states_by_run`` is each run's
    label resolution (:func:`label_states_for_runs`); every run in it gets an
    entry equal to what :func:`run_voice_names` returns for it."""
    run_ids = list(states_by_run)
    if not run_ids:
        return {}
    rows_by_run = {run_id: list(states) for run_id, states in states_by_run.items()}
    overrides_by_run = segment_states_for_runs(session, run_ids)
    ranges_by_run = word_range_states_for_runs(session, run_ids)
    boundaries = boundaries_for_runs(session, run_ids)
    split_lines = (
        session.scalars(
            select(TranscriptSegment).where(TranscriptSegment.id.in_(list(boundaries)))
        ).all()
        if boundaries
        else []
    )
    children = {seg.id: derive_children(seg, boundaries[seg.id]) for seg in split_lines}
    labels_by_run: dict[uuid.UUID, list[str | None]] = {}
    for run_id, label in session.execute(
        select(TranscriptSegment.pipeline_run_id, TranscriptSegment.diarization_label)
        .where(TranscriptSegment.pipeline_run_id.in_(run_ids))
        .distinct()
    ):
        labels_by_run.setdefault(run_id, []).append(label)
    # Every placeholder-shaped speaker any run names, as line_names loads them.
    candidates: set[uuid.UUID] = set()
    for rows in rows_by_run.values():
        for state in rows:
            sid = _named_speaker(state)
            if sid is not None and state.speaker_name and placeholder_name(state.speaker_name):
                candidates.add(sid)
    named_by_override = [o for by_seg in overrides_by_run.values() for o in by_seg.values()]
    named_by_override += [o for by_range in ranges_by_run.values() for o in by_range.values()]
    for named in named_by_override:
        if named.speaker_name and placeholder_name(named.speaker_name):
            candidates.add(named.speaker_id)
    lookups = PlaceholderLookups(
        unnamed=unnamed_placeholder_ids(session, candidates) if candidates else frozenset(),
        recorded=_auto_enrolled_labels_for_runs(session, run_ids, candidates),
    )
    return {
        run_id: build_voice_names(
            session,
            rows,
            visible_overrides(
                overrides_by_run.get(run_id, {}), ranges_by_run.get(run_id, {}), children
            ),
            labels_by_run.get(run_id, []),
            run_id=run_id,
            lookups=lookups,
        )
        for run_id, rows in rows_by_run.items()
    }


@dataclass(frozen=True)
class LineName:
    """The name one line's voice shows in its recording, and, for an unnamed
    auto-saved voice shown by this recording's "Voice N" (#880) that was
    saved in another recording, where: "Voice 1 in e-5min.wav" (#935). Its
    stored name is never shown."""

    name: str
    saved_from: str | None = None
    # The resolved speaker's name in the speakers list, the same in every
    # recording, or None when the line has no speaker (unnamed, excluded,
    # unknown). The CSV files carry it so a sheet can key on one voice.
    list_name: str | None = None
    # The resolved (canonical) speaker, or None when the line has no speaker
    # or names several pieces' voices at once.
    speaker_id: uuid.UUID | None = None
    # For a split-line hit naming several voices (it crosses pieces, or
    # cannot be placed): the speakers of the pieces it may cover.
    piece_speakers: frozenset[uuid.UUID] = frozenset()


@dataclass(frozen=True)
class PlaceholderLookups:
    """The placeholder facts :func:`build_voice_names` would query, loaded
    once for many runs. ``unnamed`` answers "auto-created and never renamed"
    for every placeholder-shaped speaker the runs name (the predicate is per
    speaker, so a superset answers each run's question exactly); ``recorded``
    holds each run's auto-enroll (speaker, label) pairs."""

    unnamed: frozenset[uuid.UUID]
    recorded: Mapping[uuid.UUID, set[tuple[uuid.UUID, str]]]


@dataclass(frozen=True)
class LineRef:
    """One line a cross-recording reader lists: its run and segment, and, for
    a search hit or a saved quote, the KWIC cut it shows (left context, hit,
    right context), which places the hit inside a split line."""

    run_id: uuid.UUID
    segment_id: uuid.UUID
    kwic: tuple[str, str, str] | None = None
    # Where the hit starts in the line's text, when the reader knows it (an
    # Explore search); else ``locate`` finds it from the cut.
    offset: int | None = None


# Finds the hit's character offset in a line's text from its KWIC cut, or None
# when the cut does not occur exactly once (the caller owns the cut rule).
Locate = Callable[[str, tuple[str, str, str]], int | None]


def _piece_at(words: list[WordToken], text: str, offset: int) -> int | None:
    """The index of the word holding character ``offset`` of ``text``, or
    None when ``text`` is not the words' own text (a corrected line)."""
    joined = "".join(w.text for w in words)
    core = joined.strip()
    if text.strip() != core:
        return None
    pos = offset - text.find(core) + joined.find(core)
    at = 0
    for index, word in enumerate(words):
        if at <= pos < at + len(word.text):
            return index
        at += len(word.text)
    return None


def _piece_of(pieces: list[DerivedChild], word: int) -> int:
    """The index of the piece holding word ``word``."""
    return next(i for i, p in enumerate(pieces) if p.word_start <= word < p.word_end)


def _combined(parts: list[LineName]) -> LineName:
    """One name for the pieces a hit may cover (all of them when it cannot be
    placed, else the ones it spans): one piece's name when they agree, else
    their distinct names in order ("Ada / Priya"), so the result never names
    one voice for words another voice speaks."""
    distinct = list(dict.fromkeys(parts))
    if len(distinct) == 1:
        return distinct[0]
    names = list(dict.fromkeys(part.name for part in distinct))
    listed = list(dict.fromkeys(part.list_name for part in distinct if part.list_name))
    return LineName(
        " / ".join(names),
        None,
        " / ".join(listed) or None,
        None,
        frozenset(part.speaker_id for part in distinct if part.speaker_id is not None),
    )


def _shown(
    names: VoiceNames,
    states: Mapping[str, LabelState],
    override: SegmentOverride | None,
    label: str | None,
    elsewhere: Mapping[uuid.UUID, str],
) -> LineName:
    """A line's (or piece's) name: its override if any, else its label.
    ``elsewhere`` holds where each unnamed placeholder was saved, for those
    saved in another recording (:func:`placeholder_title.saved_elsewhere`)."""
    speaker_id: uuid.UUID | None
    if override is not None:
        name = names.override_on(override, label)
        unnamed = override.speaker_id if names.override_saved_as(override) else None
        list_name, speaker_id = override.speaker_name, override.speaker_id
    else:
        state = states.get(label or "")
        speaker_id = _named_speaker(state)
        name, unnamed = names.label(state, label), names.unnamed_saved(state)
        list_name = state.speaker_name if state is not None and speaker_id is not None else None
    saved_from = elsewhere.get(unnamed) if unnamed is not None else None
    return LineName(name, saved_from, list_name, speaker_id)


def line_names(
    session: Session,
    lines: Iterable[LineRef],
    *,
    locate: Locate | None = None,
) -> dict[LineRef, LineName]:
    """Each line's shown name, for readers that list lines from many
    recordings (Explore results, saved quotes, their CSV files).

    A line reads as the recording's transcript shows it, through the same
    :class:`VoiceNames` the recording's own pages use, built from the same
    inputs :func:`run_voice_names` loads: a per-line override first, else its
    label. A split line shows the name of the piece that holds the hit (that
    piece's own range override, else the line's override, else the piece's own
    voice, #935);
    ``locate`` finds the hit from the ref's KWIC cut. A hit that crosses
    pieces whose voices differ lists their names, and so does one that cannot
    be placed (no cut, or text corrected after the split), over all pieces.
    Every input is loaded for all the runs at once, so the query count does
    not grow with the number of recordings.
    A ref whose line no longer exists (deleted while the request ran) has no
    entry.
    """
    refs = list(dict.fromkeys(lines))
    if not refs:
        return {}
    run_ids = list(dict.fromkeys(ref.run_id for ref in refs))
    wanted = {ref.segment_id for ref in refs}
    # Only the columns naming needs: a quote CSV can list 10,000 lines. Split
    # lines load in full below, for their words.
    by_id = {
        segment_id: (run_id, label)
        for segment_id, run_id, label in session.execute(
            select(
                TranscriptSegment.id,
                TranscriptSegment.pipeline_run_id,
                TranscriptSegment.diarization_label,
            ).where(TranscriptSegment.id.in_(list(wanted)))
        )
    }

    states_by_run = label_states_for_runs(session, run_ids)
    overrides_by_run = segment_states_for_runs(session, run_ids)
    ranges_by_run = word_range_states_for_runs(session, run_ids)
    boundaries = boundaries_for_runs(session, run_ids)
    split_lines = (
        session.scalars(
            select(TranscriptSegment).where(TranscriptSegment.id.in_(list(boundaries)))
        ).all()
        if boundaries
        else []
    )
    children = {seg.id: derive_children(seg, boundaries[seg.id]) for seg in split_lines}
    labels_by_run: dict[uuid.UUID, list[str | None]] = {}
    for run_id, label in session.execute(
        select(TranscriptSegment.pipeline_run_id, TranscriptSegment.diarization_label)
        .where(TranscriptSegment.pipeline_run_id.in_(run_ids))
        .distinct()
    ):
        labels_by_run.setdefault(run_id, []).append(label)

    # Every placeholder-shaped speaker any run's labels or overrides name.
    candidates: set[uuid.UUID] = set()
    for run_states in states_by_run.values():
        for run_state in run_states:
            sid = _named_speaker(run_state)
            if (
                sid is not None
                and run_state.speaker_name
                and placeholder_name(run_state.speaker_name)
            ):
                candidates.add(sid)
    named_by_override = [o for by_seg in overrides_by_run.values() for o in by_seg.values()]
    named_by_override += [o for by_range in ranges_by_run.values() for o in by_range.values()]
    for named in named_by_override:
        if named.speaker_name and placeholder_name(named.speaker_name):
            candidates.add(named.speaker_id)
    lookups = PlaceholderLookups(
        unnamed=unnamed_placeholder_ids(session, candidates) if candidates else frozenset(),
        recorded=_auto_enrolled_labels_for_runs(session, run_ids, candidates),
    )
    # Where each unnamed placeholder was saved, and each run's recording, so
    # a line can say "Voice 1 in e-5min.wav" for a voice saved elsewhere.
    # Imported here: placeholder_title reads this module's humanize_label.
    from voxint.adjudication.placeholder_title import placeholder_sources

    sources = placeholder_sources(session, lookups.unnamed)
    run_media: dict[uuid.UUID, uuid.UUID] = (
        {
            run_id: media_id
            for run_id, media_id in session.execute(
                select(PipelineRun.id, PipelineRun.media_item_id).where(
                    PipelineRun.id.in_(run_ids)
                )
            )
        }
        if sources
        else {}
    )

    split_ids = [seg_id for seg_id, pieces in children.items() if pieces and len(pieces) > 1]
    corrected: dict[uuid.UUID, str | None] = (
        {
            segment_id: text
            for segment_id, text in session.execute(
                select(
                    SegmentReviewState.transcript_segment_id, SegmentReviewState.corrected_text
                ).where(SegmentReviewState.transcript_segment_id.in_(split_ids))
            )
        }
        if split_ids and locate is not None
        else {}
    )
    split_by_id = {seg.id: seg for seg in split_lines}
    # Each split line's pieces are credited to their own voices (#935), as the
    # transcript shows them: the turns load only for runs with a split hit.
    split_set = set(split_ids)
    lookups_by_run = turn_lookups_for_runs(
        session,
        {
            split_by_id[ref.segment_id].pipeline_run_id
            for ref in refs
            if ref.segment_id in split_set
        },
    )

    refs_by_run: dict[uuid.UUID, list[LineRef]] = {}
    for ref in refs:
        refs_by_run.setdefault(ref.run_id, []).append(ref)
    out: dict[LineRef, LineName] = {}
    # A split line's pieces, each as shown, its text and its words: voted and
    # validated once per line, however many of its hits are asked about. Only
    # per-line inputs go in (a segment is one run's, so ``elsewhere`` is
    # fixed for it); the span each hit covers is worked out per hit below.
    split_shown: dict[uuid.UUID, tuple[list[LineName], str, list[WordToken] | None]] = {}
    for run_id, run_refs in refs_by_run.items():
        states = {state.label: state for state in states_by_run.get(run_id, [])}
        overrides = overrides_by_run.get(run_id, {})
        ranges = ranges_by_run.get(run_id, {})
        names = build_voice_names(
            session,
            states.values(),
            visible_overrides(overrides, ranges, children),
            labels_by_run.get(run_id, []),
            run_id=run_id,
            lookups=lookups,
        )
        elsewhere = {
            speaker_id: source.origin
            for speaker_id, source in sources.items()
            if source.origin is not None and source.media_item_id != run_media.get(run_id)
        }

        for ref in run_refs:
            found = by_id.get(ref.segment_id)
            if found is None or found[0] != run_id:
                continue
            label = found[1]
            line_override = overrides.get(ref.segment_id)
            pieces = children.get(ref.segment_id)
            if pieces is None or len(pieces) < 2:
                out[ref] = _shown(names, states, line_override, label, elsewhere)
                continue
            cached = split_shown.get(ref.segment_id)
            if cached is None:
                # A split line: each piece as the transcript shows it, its own
                # ruling, else the line's, else the piece's own voice.
                parent = split_by_id[ref.segment_id]
                voices = piece_labels(parent, pieces, lookups_by_run[run_id], states)
                per_piece = []
                for p, voice in zip(pieces, voices, strict=True):
                    override = (
                        ranges.get((ref.segment_id, p.word_start, p.word_end)) or line_override
                    )
                    per_piece.append(
                        _shown(
                            names,
                            states,
                            override,
                            label if override is not None else voice,
                            elsewhere,
                        )
                    )
                fixed = corrected.get(ref.segment_id)
                text = (
                    fixed
                    if fixed is not None
                    else parent.enhanced_text
                    if parent.enhanced_text is not None
                    else parent.raw_text
                )
                cached = (per_piece, text, splittable_words(parent))
                split_shown[ref.segment_id] = cached
            per_piece, text, words = cached
            # The pieces the hit spans, first to last; None when it cannot
            # be placed.
            span: tuple[int, int] | None = None
            placeable = locate is not None or ref.offset is not None
            if placeable and ref.kwic is not None and ref.kwic[1]:
                offset = (
                    ref.offset
                    if ref.offset is not None
                    else locate(text, ref.kwic)
                    if locate is not None
                    else None
                )
                if offset is not None and words is not None:
                    # The hit's first and last characters: a phrase can cross
                    # a split.
                    first = _piece_at(words, text, offset)
                    last = _piece_at(words, text, offset + len(ref.kwic[1]) - 1)
                    if first is not None and last is not None:
                        span = (_piece_of(pieces, first), _piece_of(pieces, last))
            if span is None:
                out[ref] = _combined(per_piece)
            else:
                out[ref] = _combined(per_piece[span[0] : span[1] + 1])
    return out


# ---- Placeholders --------------------------------------------------------------


def auto_created_decisions() -> Select[uuid.UUID | None]:
    """The ledger rows that prove auto-enrollment CREATED a speaker (not just
    matched it): the system's own label-scope auto_enroll decision whose
    speaker was created in the same transaction.

    Both ``created_at`` columns default to the database's ``now()``, the
    transaction's start, and only ``auto_enroll_run`` writes
    ``system:auto_enroll`` rows, one transaction per run. So a speaker that
    shares the row's ``created_at`` was created by that pass; a matched
    speaker existed before the pass began. The proof is fixed when the row is
    written. It does not read ``auto_enroll_evidence``, which each pass over a
    (run, label) rewrites (a restarted run can hold several auto-enroll rows
    for one label, issue #881), and it does not read the idempotency key,
    whose format changed in #881."""
    created_together = (
        select(1)
        .where(
            Speaker.id == AdjudicationDecision.speaker_id,
            Speaker.created_at == AdjudicationDecision.created_at,
        )
        .correlate(AdjudicationDecision)
        .exists()
    )
    return select(AdjudicationDecision.speaker_id).where(
        AdjudicationDecision.decision == Decision.AUTO_ENROLL.value,
        AdjudicationDecision.operator == "system:auto_enroll",
        AdjudicationDecision.transcript_segment_id.is_(None),
        created_together,
    )


def auto_created_speaker_ids(
    session: Session, speaker_ids: Iterable[uuid.UUID]
) -> frozenset[uuid.UUID]:
    """Which of ``speaker_ids`` auto-enrollment created: one query, same
    predicate as the naming path's placeholder check."""
    ids = list(speaker_ids)
    if not ids:
        return frozenset()
    rows = session.scalars(
        auto_created_decisions()
        .where(AdjudicationDecision.speaker_id.in_(ids))
        .distinct()
    )
    return frozenset(sid for sid in rows if sid is not None)


def placeholder_name(display_name: str) -> bool:
    """Whether a name has the auto-enrollment ``Voice N`` shape."""
    return re.fullmatch(re.escape(NAME_PREFIX) + r"[0-9]+", display_name) is not None


def unnamed_placeholder_ids(
    session: Session, speaker_ids: Iterable[uuid.UUID]
) -> frozenset[uuid.UUID]:
    """Which of ``speaker_ids`` are unnamed voices auto-enrollment saved: the
    stored ``speakers.is_placeholder`` (migration 0079), in one query.

    Callers may pre-filter on the ``Voice N`` name shape to skip the query;
    a placeholder always has it."""
    ids = list(speaker_ids)
    if not ids:
        return frozenset()
    return frozenset(
        session.scalars(select(Speaker.id).where(Speaker.id.in_(ids), Speaker.is_placeholder))
    )
