"""Inline speaker merge: rule that several diarization labels are one person.

The workbench's most common correction is fixing an *over-split* speaker — the
diarizer routinely splits one voice into ``SPEAKER_00`` + ``SPEAKER_03``. This
module is the composite mutation behind the workbench's "these labels are the
same speaker in this recording" action:

- It is **run-local**. It records one ``assign`` ledger ruling per label to a
  single survivor speaker within THIS run. It NEVER calls
  :func:`voxint.speakers.roster.merge_speakers` — roster-wide identity surgery
  (which touches other runs, embeddings, and aliases) stays the explicit,
  separately-confirmed ``/speakers`` action. A later deliberate roster merge
  still unifies these run-local rulings retroactively at read time, so deferring
  the global act never paints the operator into a corner.
- It is **atomic**. Every label's ruling commits or rolls back together, under
  the caller's claim lock, so a partial "some labels moved" state is impossible.
- Its idempotency is **composite-safe**. One operator nonce backs several ledger
  rows, so each row gets a deterministic child key derived from the nonce and the
  label set; replaying the whole request returns the original rulings, and
  reusing the nonce for a *different* label set fails loudly instead of silently
  half-applying.
- Its impact is **server-computed**. :func:`preview_merge` reports the exact
  turns/segments a merge touches; the UI shows that, never an advisory client
  count.

Reset/undo is the same as any ruling: append a corrective decision. Nothing here
is destructive.

**Merging into a new name when one voice is a placeholder (#856).** If exactly
one merged voice resolves to an unnamed auto-saved ``Voice N`` placeholder, the
merge names that placeholder through the shared naming path (rename in place,
with its confirmation and undo window) and merges the other voices into it,
instead of creating a second identity next to it. The survivor keeps the
placeholder's voiceprint and also gains the centroid of the merged voice with
the most eligible turns, sourced from that voice's merge ruling so the merge
undo removes it. Two or more placeholders are refused: the operator names one
first. The merge undo (:func:`undo_inline_merge`) then voids the rename too,
in the same transaction and within the rename's window.
"""

import hashlib
import uuid
from dataclasses import dataclass, replace
from datetime import datetime

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from voxint.adjudication.attribution import restate
from voxint.adjudication.enrollment import (
    EnrollmentError,
    enroll_new_speaker,
    remember_label_sample,
)
from voxint.adjudication.ledger import record_decision
from voxint.adjudication.naming import (
    NamingConfirmRequired,
    NamingError,
    NamingPlan,
    NamingPlanChanged,
    UndoNamingOutcome,
    UndoWindows,
    name_label,
    placeholder_speaker_ids,
    plan_naming,
    undo_naming,
)
from voxint.adjudication.resolver import (
    LabelState,
    Resolution,
    effective_decisions,
    label_states,
)
from voxint.adjudication.transcript import TranscriptLine, TranscriptText
from voxint.adjudication.turns import (
    IdentityKey,
    LineKey,
    emission_identity,
    line_key,
    load_turn_inputs,
    project_turns,
    walk_lines,
)
from voxint.adjudication.undo import UndoDriftError, UndoExpiredError, undo_merge
from voxint.adjudication.voice_names import run_voice_names
from voxint.db.models import (
    AdjudicationDecision,
    Decision,
    Speaker,
    SpeakerEmbedding,
    SpeakerNameEvent,
    SpeakerNameEventKind,
    TranscriptSegment,
)
from voxint.speakers.matching import MatchingGates, centroid_for_label, eligible_label_vectors
from voxint.speakers.roster import alias_ids, is_active, normalize_display_name
from voxint.speakers.sample_problems import merge_refusal_text, voice_sample_problems


class MergeError(Exception):
    """The merge cannot proceed as requested — operator-visible."""


class MergeConflictError(Exception):
    """A label's ruling changed since the operator previewed the merge.

    The preview the operator confirmed no longer matches the ledger — applying
    would override a decision they never saw. The route maps this to 409 so the
    operator refreshes and re-previews rather than silently clobbering.
    """


class MergeNamingChanged(MergeConflictError):
    """The rename the preview showed is no longer what applying would do.

    ``plan`` is the fresh naming plan, or None when the merge would rename no
    voice now (the placeholder was renamed or stopped being one). The route
    answers with the naming path's conflict envelope, so the island handles
    it like any changed naming plan (#856)."""

    def __init__(self, plan: NamingPlan | None) -> None:
        self.plan = plan
        super().__init__("This voice changed since you previewed. Preview again before merging.")


@dataclass(frozen=True)
class LabelImpact:
    """What a merge would touch for one label, computed server-side."""

    label: str
    turn_count: int
    total_seconds: float
    segment_count: int
    resolution: Resolution
    current_speaker_id: uuid.UUID | None
    current_speaker_name: str | None
    # The effective ledger row id for this label right now, or None. The
    # optimistic-concurrency token: the confirm form echoes it, apply re-checks.
    expected_decision_id: uuid.UUID | None


@dataclass(frozen=True)
class MergePreview:
    """The exact, server-computed effect of a proposed merge."""

    labels: list[LabelImpact]
    total_turns: int
    total_segments: int
    # True when >=2 of the merged labels currently resolve to DISTINCT active
    # roster speakers — the UI shows the "does not merge them on the roster" note.
    distinct_roster_speakers: bool


@dataclass(frozen=True)
class MergeResult:
    """The committed outcome of an applied merge."""

    survivor_speaker_id: uuid.UUID
    survivor_name: str
    created_speaker: bool
    decision_ids: dict[str, uuid.UUID]
    labels: list[str]
    total_turns: int
    total_segments: int
    # True when this apply was an idempotent replay (every child ruling already
    # existed) rather than a fresh consolidation. The activity emit (issue #162)
    # announces only a fresh merge, never a replay of one. Defaults False for the
    # roster-wide merge path, which does not feed the activity feed.
    is_replay: bool = False
    # Set when the merge renamed a placeholder in place (#856): the name it
    # replaced, how many other recordings the rename reached, and the undo
    # deadline the rename stamped, which the merge undo also uses.
    renamed_from: str | None = None
    # What the renamed voice read as in this recording when that was not
    # ``renamed_from`` (#880), on a replay too.
    renamed_shown: str | None = None
    other_recordings: int = 0
    undo_expires_at: datetime | None = None


def _labels_digest(labels: list[str]) -> str:
    """Stable 64-bit-hex digest of the label SET (order-independent).

    Folded into each child idempotency key so the key set for a merge of one
    label set is disjoint from the key set for any other label set under the same
    nonce — different merges never share a child row. 64 bits keeps a chance
    collision between two distinct sets negligible.
    """
    joined = "\x00".join(sorted(set(labels)))
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()[:16]


def _child_key(nonce: str, labels: list[str], label: str) -> str:
    # ``merge:`` namespaces these keys away from the bare nonce the single-label
    # decide/enroll routes use, so a merge child row can never be mistaken for a
    # decide row (or vice versa) in the replay probe.
    return f"merge:{nonce}:{_labels_digest(labels)}:{label}"


def _validate_labels(states: dict[str, LabelState], labels: list[str]) -> list[str]:
    """A cleaned, de-duplicated label list, all present in the run and >=2 distinct."""
    seen: list[str] = []
    for label in labels:
        if label not in states:
            raise MergeError(
                "One of these voices is no longer in this recording. Reload the page"
                " and try again."
            )
        if label not in seen:
            seen.append(label)
    if len(seen) < 2:
        raise MergeError("Choose at least two different voices to merge.")
    return seen


def _segment_counts(session: Session, run_id: uuid.UUID) -> dict[str, int]:
    rows = session.execute(
        select(TranscriptSegment.diarization_label, func.count())
        .where(TranscriptSegment.pipeline_run_id == run_id)
        .group_by(TranscriptSegment.diarization_label)
    ).all()
    return {label: int(count) for label, count in rows if label is not None}


def _impacts(
    session: Session, run_id: uuid.UUID, labels: list[str]
) -> tuple[list[LabelImpact], bool]:
    """Per-label impact rows + whether >=2 labels hold distinct roster speakers."""
    states = {s.label: s for s in label_states(session, run_id)}
    decisions = effective_decisions(session, run_id)
    seg_counts = _segment_counts(session, run_id)
    impacts: list[LabelImpact] = []
    distinct_speakers: set[uuid.UUID] = set()
    for label in labels:
        state = states[label]
        decision = decisions.get(label)
        if state.resolution in (
            Resolution.HUMAN_ASSIGN,
            Resolution.AUTO_ENROLL,
            Resolution.GROUNDED_COSINE,
        ) and state.speaker_id is not None:
            distinct_speakers.add(state.speaker_id)
        impacts.append(
            LabelImpact(
                label=label,
                turn_count=state.turn_count,
                total_seconds=state.total_seconds,
                segment_count=seg_counts.get(label, 0),
                resolution=state.resolution,
                current_speaker_id=state.speaker_id,
                current_speaker_name=state.speaker_name,
                expected_decision_id=decision.id if decision is not None else None,
            )
        )
    return impacts, len(distinct_speakers) >= 2


def preview_merge(
    session: Session, run_id: uuid.UUID, labels: list[str]
) -> MergePreview:
    """Compute the exact effect of merging ``labels`` — reads only, no writes."""
    states = {s.label: s for s in label_states(session, run_id)}
    clean = _validate_labels(states, labels)
    impacts, distinct = _impacts(session, run_id, clean)
    return MergePreview(
        labels=impacts,
        total_turns=sum(i.turn_count for i in impacts),
        total_segments=sum(i.segment_count for i in impacts),
        distinct_roster_speakers=distinct,
    )


def check_new_person_sample(
    session: Session, run_id: uuid.UUID, labels: list[str], gates: MatchingGates
) -> None:
    """Refuse a merge into a brand-new person when no merged voice has a voice
    sample to save, the apply's own test (#880). The preview runs it, so the
    operator sees the refusal before Confirm, in the merge box."""
    states = {s.label: s for s in label_states(session, run_id)}
    clean = _validate_labels(states, labels)
    problems = voice_sample_problems(session, run_id, gates)
    if all(label in problems for label in clean):
        raise MergeError(merge_refusal_text([problems[label] for label in clean]))


@dataclass(frozen=True)
class MergeMoves:
    """What a merge would give another speaker, as the preview reports it.

    ``lines`` counts editor lines (split pieces included) of the merged voices
    that change speaker (#872). ``passages`` counts runs of words inside other
    lines that change speaker (#901): a merged voice's words the projection
    places inside a line the merge does not move, which the downloads then
    print under the survivor."""

    lines: int
    passages: int


def merge_moves(
    session: Session, run_id: uuid.UUID, labels: list[str], survivor_id: uuid.UUID | None
) -> MergeMoves:
    """How many lines and in-line passages the merge gives another speaker.

    Lines: walks every line the editor shows, split pieces included, through
    the same precedence the transcript uses. The merge writes a label-scope
    ruling, so a line or piece with its own speaker (a "Just this line"
    choice) keeps it; every other line of the merged voices moves unless its
    label already resolves to the survivor.

    Passages: the word-level turn projection, run once as the ledger stands
    and once with the merged voices resolved to the survivor, read the way
    the segment downloads (srt, vtt, json, docx) print it: a line's voice
    parts, or the line's own speaker. In each line the first count leaves
    alone, every run of consecutive words printed under a different speaker
    in the two is one passage. A whole line the turn layouts alone give to
    another voice is not divided in those downloads, so it never counts; nor
    does a ruled line or piece, which stays one coarse piece in both runs.
    Counted on the corrected text, the downloads' default: another text
    variant whose words no longer line up can print fewer passages.

    ``survivor_id`` is the chosen speaker, the placeholder a new name renames
    in place (#856), or None for a brand-new speaker. Reads only; one walk and
    two projections, whatever the number of voices merged.

    A split piece counts by its own voice (#935): one credited to an unmerged
    voice is not a moved line, though its line's label is merged. In the
    "after" walk every piece votes again, since the merged voices pool their
    time, so a piece the merged voices win together is a moved line too.

    Known overcount, rare and accepted (#901 item 8 review): a passage made
    only of words marked Omit counts, though a download with marks applied
    drops those words."""
    merged = set(labels)
    states, spans, emissions = load_turn_inputs(session, run_id)
    # A brand-new speaker has no id yet: any id no voice holds stands in.
    target = survivor_id if survivor_id is not None else uuid.uuid4()
    after_states = {
        label: (
            replace(state, resolution=Resolution.HUMAN_ASSIGN, speaker_id=target)
            if label in merged
            else state
        )
        for label, state in states.items()
    }
    # Every piece votes again: the merged voices pool their time (#935).
    after_emissions = restate(emissions, after_states, spans)
    # A line moves when no ruling holds it and the speaker it shows changes.
    # Its labels before and after need not be merged ones: pooling the merged
    # voices' time with a voice the survivor already holds can carry a piece
    # from a third voice to the survivor under that other label.
    moved_lines: set[LineKey] = set()
    for emission, after_emission in zip(emissions, after_emissions, strict=True):
        if emission.seg_override is not None or emission.range_override is not None:
            continue
        if emission_identity(emission)[0] != emission_identity(after_emission)[0]:
            moved_lines.add(line_key(emission))

    text = TranscriptText.CORRECTED
    before = walk_lines(emissions, project_turns(emissions, spans, states, text=text), text=text)
    after = walk_lines(
        after_emissions,
        project_turns(after_emissions, spans, after_states, text=text),
        text=text,
    )
    passages = 0
    for emission, old_line, new_line in zip(emissions, before, after, strict=True):
        if line_key(emission) in moved_lines:
            continue
        changed = [
            old != new
            for old, new in zip(
                _printed_voices(old_line), _printed_voices(new_line), strict=True
            )
        ]
        passages += sum(
            1 for i, flag in enumerate(changed) if flag and (i == 0 or not changed[i - 1])
        )
    return MergeMoves(lines=len(moved_lines), passages=passages)


def _printed_voices(line: TranscriptLine) -> list[IdentityKey | None]:
    """The voice the segment downloads print each of a line's words under, in
    order: its voice part's when the line is divided, else the line's own (a
    split piece another voice holds prints under that voice). One entry for a
    line with no timed words. The words come from the walk, never from the
    label states, so two walks of one recording give lists of one length."""
    own = line.voiced_by or line.identity
    if not line.voice_parts:
        return [own] * max(len(line.words), 1)
    by_tokens: dict[tuple[int, int] | None, IdentityKey | None] = {
        word.tokens: part.identity or own
        for part in line.voice_parts
        for word in part.words
        if word.tokens is not None
    }
    return [by_tokens.get(word.tokens, own) for word in line.words] or [own]


def _placeholder_labels(
    session: Session, states: dict[str, LabelState], labels: list[str]
) -> dict[uuid.UUID, list[str]]:
    """The merged labels grouped by the unnamed placeholder each resolves to.

    Counted by speaker, not label: two labels on one placeholder are one."""
    ids = {states[label].speaker_id for label in labels} - {None}
    if not ids:
        return {}
    speakers = session.scalars(select(Speaker).where(Speaker.id.in_(ids))).all()
    return {
        speaker_id: sorted(label for label in labels if states[label].speaker_id == speaker_id)
        for speaker_id in placeholder_speaker_ids(session, speakers)
    }


def _merge_naming_plan(
    session: Session,
    run_id: uuid.UUID,
    states: dict[str, LabelState],
    labels: list[str],
    name: str,
) -> NamingPlan | None:
    """The naming plan for merging ``labels`` into the new name ``name``.

    None when the merge creates a new speaker as before: no merged voice is a
    placeholder, or the name already belongs to someone (that keeps the
    existing new-name refusal and its wording). Refuses two or more
    placeholders. Reads only."""
    try:
        normalized = normalize_display_name(name)
    except ValueError as exc:
        raise MergeError(str(exc)) from exc
    if session.scalar(select(Speaker.id).where(Speaker.display_name == normalized)):
        return None
    found = _placeholder_labels(session, states, labels)
    if not found:
        return None
    if len(found) > 1:
        # As the recording shows them: an unnamed auto-saved voice reads as
        # its own label's "Voice N" here, not its speakers-list name (#880).
        shown = run_voice_names(session, run_id, states=states)
        names = sorted(
            {shown.plain(states[group[0]], group[0]) for group in found.values()}
        )
        listed = ", ".join(names[:-1]) + f" and {names[-1]}"
        raise MergeError(
            f"{listed} are each a voice Voxint saved automatically. "
            "Name one of these voices first, then merge."
        )
    (group,) = found.values()
    try:
        plan = plan_naming(session, run_id, group[0], normalized, existing="refuse")
    except NamingError as exc:
        raise MergeError(str(exc)) from exc
    return plan if plan.action == "rename" else None


def plan_merge_naming(
    session: Session, run_id: uuid.UUID, labels: list[str], name: str
) -> NamingPlan | None:
    """What a merge into the new name ``name`` would rename, for the preview.

    Reads only. See :func:`_merge_naming_plan`."""
    states = {s.label: s for s in label_states(session, run_id)}
    clean = _validate_labels(states, labels)
    return _merge_naming_plan(session, run_id, states, clean, name)


def _merge_name_event(
    session: Session, nonce: str, labels: list[str]
) -> SpeakerNameEvent | None:
    """The rename an earlier apply of this exact merge made, if any."""
    return session.scalar(
        select(SpeakerNameEvent).where(
            SpeakerNameEvent.kind == SpeakerNameEventKind.RENAME.value,
            SpeakerNameEvent.idempotency_key.in_(
                [_child_key(nonce, labels, label) for label in labels]
            ),
        )
    )


def _check_expected(
    session: Session, run_id: uuid.UUID, expected: dict[str, uuid.UUID | None]
) -> None:
    """Reject if any label's effective ruling drifted from what was previewed."""
    current = effective_decisions(session, run_id)
    for label, expected_id in expected.items():
        actual = current.get(label)
        actual_id = actual.id if actual is not None else None
        if actual_id != expected_id:
            raise MergeConflictError(
                "One of these voices changed since the preview. Preview again before"
                " merging."
            )


def apply_merge(
    session: Session,
    *,
    run_id: uuid.UUID,
    labels: list[str],
    operator: str,
    nonce: str,
    gates: MatchingGates,
    target_speaker_id: uuid.UUID | None = None,
    target_name: str | None = None,
    expected: dict[str, uuid.UUID | None],
    windows: UndoWindows,
    naming_expected: str | None = None,
    user_id: uuid.UUID | None = None,
) -> MergeResult:
    """Rule that ``labels`` are one speaker in this run, atomically.

    Exactly one of ``target_speaker_id`` (assign to an existing active roster
    identity) or ``target_name`` (enroll a new speaker from the labels) must be
    given. ``expected`` is the per-label effective-ruling snapshot the operator
    saw at preview — its keys MUST be exactly the merged label set. The caller
    owns the transaction and MUST already hold the run's claim lock; everything
    here commits or rolls back as one.

    ``naming_expected`` is the fingerprint of the naming plan the preview
    showed when a new name renames a placeholder (#856); the shared naming
    path re-plans under its locks and refuses any difference
    (:class:`NamingPlanChanged`) or a missing confirm
    (:class:`NamingConfirmRequired`). ``windows`` are the rename's undo windows.
    """
    if (target_speaker_id is None) == (target_name is None):
        raise MergeError("Choose either an existing speaker or a new name.")

    states = {s.label: s for s in label_states(session, run_id)}
    clean = _validate_labels(states, labels)

    # The expected-state snapshot must describe EXACTLY the labels being merged —
    # not a subset (which would let a drifted label slip through unchecked) and
    # not a superset (stale form). Anything else means the confirm no longer
    # matches its preview.
    if set(expected) != set(clean):
        raise MergeConflictError(
            "This merge no longer matches its preview. Preview again before merging."
        )

    # Optimistic concurrency, replay-aware ordering. The claim token proves
    # ownership, not that the ledger is unchanged since the preview — so on a
    # FRESH apply we verify the previewed rulings still hold. But a genuine
    # replay (double-click, network retry) arrives after this operation already
    # rewrote these labels to its OWN rulings, so the previewed expected-state no
    # longer matches; enforcing it then would 409 a legitimate retry. A replay is
    # ONLY when EVERY child ruling of this exact (nonce, label set) already
    # exists; a partial or single-row match (e.g. one pre-existing row) is NOT a
    # replay and must still be drift-checked, so a stale label can never slip
    # through on the back of one colliding row.
    existing_children = session.execute(
        select(func.count())
        .select_from(AdjudicationDecision)
        .where(
            AdjudicationDecision.idempotency_key.in_(
                [_child_key(nonce, clean, label) for label in clean]
            )
        )
    ).scalar_one()
    is_replay = existing_children == len(clean)
    if not is_replay:
        _check_expected(session, run_id, expected)

    created_speaker = False
    decision_ids: dict[str, uuid.UUID] = {}
    renamed: SpeakerNameEvent | None = None
    renamed_shown: str | None = None
    rename_label: str | None = None

    if target_name is not None:
        # A replay of a merge that renamed a placeholder finds its own rename;
        # the placeholder is no longer one, so it cannot be re-planned.
        renamed = _merge_name_event(session, nonce, clean)
        if renamed is not None:
            rename_label = renamed.diarization_label
        elif not is_replay:
            naming = _merge_naming_plan(session, run_id, states, clean, target_name)
            if naming is not None:
                rename_label = naming.label
            elif naming_expected is not None:
                raise MergeNamingChanged(None)

    if target_speaker_id is not None:
        # FOR SHARE, exactly as the single-label assign route does: a concurrent
        # archive/merge takes FOR UPDATE, so the active check and the appends
        # below serialize with roster curation instead of racing it.
        survivor = session.execute(
            select(Speaker).where(Speaker.id == target_speaker_id).with_for_update(read=True)
        ).scalar_one_or_none()
        if survivor is None:
            raise MergeError(f"no speaker {target_speaker_id}")
        if not is_active(survivor):
            raise MergeError(
                f"{survivor.display_name} was archived or merged into another "
                "speaker. Reload the page and choose someone else."
            )
        assign_labels = clean
    elif rename_label is not None:
        assert target_name is not None
        try:
            outcome = name_label(
                session,
                run_id,
                rename_label,
                target_name,
                operator=operator,
                user_id=user_id,
                idempotency_key=_child_key(nonce, clean, rename_label),
                existing="refuse",
                expected=naming_expected,
                gates=gates,
                windows=windows,
                # The route announces the merge as one event; the naming step
                # must not add a second.
                activity_enabled=False,
            )
        except (NamingConfirmRequired, NamingPlanChanged):
            raise
        except NamingError as exc:
            raise MergeError(str(exc)) from exc
        if outcome.event_id is None or outcome.speaker_id is None:
            # Under the locks the voice is no longer a placeholder to rename.
            raise MergeNamingChanged(None)
        if renamed is None:
            renamed = session.get(SpeakerNameEvent, outcome.event_id)
        # A replayed rename recovers the shown name from the ledger (#880).
        renamed_shown = outcome.plan.shown_name
        survivor = session.get(Speaker, outcome.speaker_id)
        assert survivor is not None and outcome.decision_id is not None
        decision_ids[rename_label] = outcome.decision_id
        assign_labels = [label for label in clean if label != rename_label]
    else:
        # Enroll a new speaker from a label that actually has embedded turns to
        # build a centroid from, preferring the one with the most turns. Choosing
        # blindly by turn count could pick a label with NO eligible turns and 400
        # a merge another selected label could have enrolled. If none is eligible
        # the whole merge is refused cleanly (before any speaker is created).
        problems = voice_sample_problems(session, run_id, gates)
        enrollable = [label for label in clean if label not in problems]
        if not enrollable:
            raise MergeError(merge_refusal_text([problems[label] for label in clean]))
        primary = max(enrollable, key=lambda label: states[label].turn_count)
        try:
            enrolled = enroll_new_speaker(
                session,
                run_id=run_id,
                diarization_label=primary,
                display_name=target_name or "",
                operator=operator,
                idempotency_key=_child_key(nonce, clean, primary),
                gates=gates,
                user_id=user_id,
            )
        except EnrollmentError as exc:
            raise MergeError(str(exc)) from exc
        survivor = session.get(Speaker, enrolled.speaker_id)
        assert survivor is not None
        created_speaker = enrolled.created_speaker
        decision_ids[primary] = enrolled.decision_id
        assign_labels = [label for label in clean if label != primary]

    for label in assign_labels:
        row = record_decision(
            session,
            pipeline_run_id=run_id,
            diarization_label=label,
            decision=Decision.ASSIGN,
            operator=operator,
            idempotency_key=_child_key(nonce, clean, label),
            speaker_id=survivor.id,
            user_id=user_id,
        )
        decision_ids[label] = row.id
        if target_speaker_id is not None and not is_replay:
            # Merged into an existing person: each voice now teaches their
            # voiceprint (undoing the merge revokes the ruling, so the sample
            # stops counting). A new person or a renamed placeholder gets its
            # primary's centroid from its own writer instead.
            remember_label_sample(
                session,
                run_id=run_id,
                diarization_label=label,
                speaker_id=survivor.id,
                gates=gates,
            )

    # A replay writes nothing, so a retry after the merge was undone cannot
    # re-add a voiceprint sourced from a revoked ruling.
    if renamed is not None and not is_replay:
        _enroll_primary_centroid(
            session,
            run_id=run_id,
            survivor=survivor,
            labels=clean,
            states=states,
            decision_ids=decision_ids,
            gates=gates,
        )

    impacts, _ = _impacts(session, run_id, clean)
    return MergeResult(
        survivor_speaker_id=survivor.id,
        survivor_name=survivor.display_name,
        created_speaker=created_speaker,
        decision_ids=decision_ids,
        labels=clean,
        total_turns=sum(i.turn_count for i in impacts),
        total_segments=sum(i.segment_count for i in impacts),
        is_replay=is_replay,
        renamed_from=renamed.old_name if renamed is not None else None,
        renamed_shown=renamed_shown,
        other_recordings=len(renamed.affected_run_ids) if renamed is not None else 0,
        undo_expires_at=renamed.undo_expires_at if renamed is not None else None,
    )


def _enroll_primary_centroid(
    session: Session,
    *,
    run_id: uuid.UUID,
    survivor: Speaker,
    labels: list[str],
    states: dict[str, LabelState],
    decision_ids: dict[str, uuid.UUID],
    gates: MatchingGates,
) -> None:
    """Add the primary voice's centroid to a renamed placeholder (#856).

    The primary is the merged voice with the most turns among those with
    eligible audio, as for a new speaker. Its centroid becomes one more
    enrollment embedding on the survivor, sourced from the primary's merge
    ruling, so matching (which averages a speaker's embeddings) covers this
    person's audio across the merged voices, and the merge undo deletes it.
    Nothing is added when the survivor already has a centroid from that voice
    in this recording (the primary is the placeholder's own voice), when no
    merged voice has eligible audio, or on a replay."""
    eligible = eligible_label_vectors(session, run_id, gates)
    enrollable = [label for label in labels if label in eligible]
    if not enrollable:
        return
    primary = max(enrollable, key=lambda label: states[label].turn_count)
    source = decision_ids[primary]
    already = session.scalar(
        select(SpeakerEmbedding.id).where(
            (SpeakerEmbedding.source_adjudication_decision_id == source)
            | (
                SpeakerEmbedding.speaker_id.in_(alias_ids(session, survivor.id))
                & (SpeakerEmbedding.source_pipeline_run_id == run_id)
                & (SpeakerEmbedding.source_diarization_label == primary)
            )
        )
    )
    if already is not None:
        return
    derived = centroid_for_label(session, run_id, primary, gates)
    if derived is None:  # pragma: no cover - eligible_label_vectors said it has audio
        return
    space, centroid = derived
    session.add(
        SpeakerEmbedding(
            speaker_id=survivor.id,
            embedding_space=space,
            embedding=centroid,
            source_pipeline_run_id=run_id,
            source_diarization_label=primary,
            source_adjudication_decision_id=source,
        )
    )
    session.flush()


@dataclass(frozen=True)
class MergeUndo:
    """What undoing an inline merge did."""

    revoke_decision_ids: dict[str, uuid.UUID]
    archived_speaker_ids: list[uuid.UUID]
    is_replay: bool
    # The rename the merge made, voided with it (#856), or None.
    name_undo: UndoNamingOutcome | None = None


def merge_rename_event(
    session: Session, run_id: uuid.UUID, merge_nonce: str
) -> SpeakerNameEvent | None:
    """The placeholder rename an inline merge made, whose undo deadline the
    merge undo shares."""
    return session.scalar(
        select(SpeakerNameEvent).where(
            SpeakerNameEvent.pipeline_run_id == run_id,
            SpeakerNameEvent.kind == SpeakerNameEventKind.RENAME.value,
            SpeakerNameEvent.idempotency_key.startswith(
                f"merge:{merge_nonce}:", autoescape=True
            ),
        )
    )


def _rename_hint(session: Session, event: SpeakerNameEvent) -> str:
    # The speaker's name now, not the merge's: it may have been renamed since.
    speaker = session.get(Speaker, event.speaker_id)
    name = speaker.display_name if speaker is not None else event.new_name
    return f"To change the name back, rename {name} on the Speakers page."


def undo_inline_merge(
    session: Session,
    *,
    run_id: uuid.UUID,
    merge_nonce: str,
    operator: str,
    idempotency_key: str,
    grace_seconds: float,
    user_id: uuid.UUID | None = None,
) -> MergeUndo:
    """Undo an inline merge as one action; the caller owns the transaction.

    Revokes every child ruling and deletes the embeddings sourced from them
    (:func:`voxint.adjudication.undo.undo_merge`). When the merge renamed a
    placeholder (#856), it also voids that rename through the naming path's
    undo, and the whole undo uses the rename's stamped deadline. Any refusal
    raises, and the caller rolls back, so nothing is half undone."""
    event = merge_rename_event(session, run_id, merge_nonce)
    try:
        result = undo_merge(
            session,
            run_id=run_id,
            merge_nonce=merge_nonce,
            operator=operator,
            idempotency_key=idempotency_key,
            grace_seconds=grace_seconds,
            user_id=user_id,
            expires_at=event.undo_expires_at if event is not None else None,
        )
    except UndoExpiredError as exc:
        if event is None:
            raise
        raise UndoExpiredError(
            f"Can't undo: the time to undo has passed. {_rename_hint(session, event)}"
        ) from exc
    except UndoDriftError as exc:
        if event is None:
            raise
        # Once a merged voice was re-ruled, the rename can only be changed by
        # hand: the toast says so in the naming path's words, not label ids.
        raise UndoDriftError(
            "Can't undo: one of the merged voices was changed again in this "
            f"recording since. {_rename_hint(session, event)}"
        ) from exc
    name_undo: UndoNamingOutcome | None = None
    if event is not None:
        children = result["child_decision_ids"]
        assert isinstance(children, list)
        name_undo = undo_naming(
            session,
            event.id,
            operator=operator,
            user_id=user_id,
            idempotency_key=f"{idempotency_key}:name",
            run_id=run_id,
            allow_decision=True,
            merge_children=frozenset(children),
        )
    revokes = result["revoke_decision_ids"]
    archived = result["archived_speaker_ids"]
    assert isinstance(revokes, dict) and isinstance(archived, list)
    return MergeUndo(
        revoke_decision_ids=revokes,
        archived_speaker_ids=archived,
        is_replay=bool(result["is_replay"]),
        name_undo=name_undo,
    )
