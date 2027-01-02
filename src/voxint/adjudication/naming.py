"""One shared, undoable path for naming voices and renaming speakers.

The voice card's Create, the "It's <name>" chip, the transcript popover's
Rename, the Speakers page Rename and ``voxint speakers name`` all come here, so
naming a voice means the same thing everywhere.

**Naming a voice** (:func:`plan_naming`, :func:`name_label`) addresses one
(run, label), never a display name. Branches, in order: the name belongs to an
active roster speaker (assign it, or refuse when the caller asked for that; a
no-op when the label already resolves to that speaker); the name belongs to a
merged or archived speaker (refuse with the roster's wording); the label's
speaker is an unnamed auto-enrolled placeholder (rename it in place and add a
human ASSIGN, so the voice keeps its one identity and centroid); otherwise
enroll a new speaker from the voice's audio.

**Renaming a speaker** (:func:`rename_speaker_recorded`) changes a person's
name from the Speakers page or the popover.

Every rename writes a ``speaker_name_events`` row and can be undone
(:func:`undo_naming`) until its stamped deadline. A placeholder rename always
needs confirmation: the caller passes the plan's ``fingerprint`` as
``expected``, and any difference between that plan and a fresh one under the
locks is refused with the fresh plan (:class:`NamingPlanChanged`), whatever the
action. A placeholder is a speaker whose stored ``is_placeholder`` is true
(migration 0079): auto-enrollment sets it when it saves a voice, a rename of a
placeholder clears it (:func:`_write_rename`), and undoing that rename sets it
again (:func:`undo_naming`).

Locks: the caller locks the run first (``verify_claim(for_update=True)`` in
the console, ``require_unclaimed`` in the CLI); this module then locks the
name's owner (shared) and the speaker (update). The cross-recording checks are
snapshots, not guarantees: another recording can gain a ruling for the speaker
after the impact list or an undo's "used since" check is read. Claims are per
recording and a rename writes nothing in other recordings' ledgers, so it
proceeds while another reviewer holds one of them; their editor shows the old
name until it reloads. The caller owns commit and rollback.
"""

import hashlib
import json
import uuid
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Literal

from sqlalchemy import and_, or_, select, true
from sqlalchemy.orm import Session, aliased

from voxint.activity import record_speaker_identified
from voxint.adjudication.enrollment import (
    EnrollmentError,
    NoSpeakerAudioError,
    enroll_new_speaker,
    remember_label_sample,
)
from voxint.adjudication.ledger import (
    ConflictingReplayError,
    record_decision,
)
from voxint.adjudication.placeholder_title import saved_elsewhere
from voxint.adjudication.resolver import (
    LabelState,
    Resolution,
    effective_decisions,
    label_states,
    newest_in_scope,
)
from voxint.adjudication.review_scope import media_shown
from voxint.adjudication.slots import ClaimUnavailableError
from voxint.adjudication.undo import (
    UndoDriftError,
    UndoError,
    UndoExpiredError,
    _append_revoke,
    undo_key,
)
from voxint.adjudication.voice_names import (
    VoiceNames,
    build_voice_names,
    placeholder_shown_name,
    run_voice_names,
    unnamed_placeholder_ids,
)
from voxint.api.presentation import friendly_media_label, title_from_snapshot
from voxint.db.models import (
    AdjudicationDecision,
    Decision,
    MediaItem,
    MediaSourceMetadata,
    PipelineRun,
    RunEnrichmentAsset,
    Speaker,
    SpeakerAssignment,
    SpeakerNameEvent,
    SpeakerNameEventKind,
)
from voxint.enrichment import index_speakers
from voxint.enrichment.run_assets import RunAssetError, load_sources, source_content_hash
from voxint.speakers.matching import MatchingGates
from voxint.speakers.roster import (
    RESERVED_NAME_TEXT,
    RosterConflictError,
    RosterError,
    alias_ids,
    describe_name_owner,
    describe_saved_voice,
    is_active,
    is_reserved_name,
    new_display_name,
    rename_speaker,
)
from voxint.speakers.sample_problems import voice_sample_problems

SYSTEM_OPERATOR = "system:auto_enroll"
NamingAction = Literal["noop", "assign", "rename", "enroll"]
ExistingPolicy = Literal["assign", "refuse"]


class NamingError(ValueError):
    """An operator-visible naming refusal."""


@dataclass(frozen=True)
class VoiceRow:
    label: str
    name: str
    resolution: str
    talk_time: str
    # The speakers-list name of an unnamed auto-saved voice listed by this
    # recording's own "Voice N" (#880), else None.
    saved_as: str | None = None


def list_voices(session: Session, run_id: uuid.UUID) -> list[VoiceRow]:
    if session.get(PipelineRun, run_id) is None:
        raise NamingError(f"no run {run_id}")
    states = sorted(label_states(session, run_id), key=lambda s: s.label)
    names = run_voice_names(session, run_id, states=states)
    rows = []
    for state in states:
        minutes, seconds = divmod(int(state.total_seconds), 60)
        rows.append(
            VoiceRow(
                state.label,
                names.label(state, state.label),
                state.resolution.value,
                f"{minutes}:{seconds:02}",
                names.saved_as(state),
            )
        )
    return rows


def _listed(state: LabelState, names: VoiceNames) -> str:
    """A voice as a refusal lists it: label, shown name, and where an
    auto-saved one is saved (#880)."""
    saved = names.saved_as(state)
    where = f' (saved as "{saved}")' if saved else ""
    return f'{state.label} "{names.label(state, state.label)}"{where}'


def resolve_voice(states: list[LabelState], voice: str, names: VoiceNames) -> LabelState:
    """The one voice ``voice`` names: a label id, or a name that no other voice
    in the recording shares, ignoring case (#846).

    A voice answers to its name with and without the "(saved voice)"
    qualifier ``list_voices`` prints (``names``). So in a clash the plain
    "Voice 2" still matches both voices and is refused, as before the
    qualifier existed, while "Voice 2 (saved voice)", typed as listed, picks
    the saved one.

    Exact case never short-circuits: "Voice 7" and "voice 7" both refuse when
    two voices read "Voice 7" in any casing, and the refusal lists every voice
    as shown, by label, so the operator can name one unambiguously. Neither
    does a label: "SPEAKER_01" refuses when another voice is shown under that
    name.
    """
    folded = voice.casefold()
    matches = [s for s in states if s.label == voice]
    # An auto-saved voice also answers to its speakers-list name (#880), so a
    # name that is one voice's "Voice N" here and another's saved name
    # refuses as ambiguous instead of picking the voice shown under it.
    matches += [
        s
        for s in states
        if s.label != voice
        and folded
        in (
            names.plain(s, s.label).casefold(),
            names.label(s, s.label).casefold(),
            (names.saved_as(s) or "").casefold(),
        )
    ]
    if len(matches) == 1:
        return matches[0]
    voices = ", ".join(_listed(s, names) for s in states)
    if matches and any(s.label == voice for s in matches):
        others = ", ".join(s.label for s in matches if s.label != voice)
        raise NamingError(
            f"ambiguous voice {voice!r}: it is a label, and {others} is shown under "
            f"that name too; rename {others} first, then name {voice}; voices: {voices}"
        )
    if matches:
        qualified = [
            names.label(s, s.label) for s in matches if names.label_qualifier(s) is not None
        ]
        how = (
            f'type its label, or its name exactly as listed, such as "{qualified[0]}"'
            if qualified
            else "name one by its label instead"
        )
        raise NamingError(
            f"ambiguous voice {voice!r}: {len(matches)} voices are called that; "
            f"{how}; voices: {voices}"
        )
    raise NamingError(f"unknown voice {voice!r}; voices: {voices}")


def qualified_voice(
    states: list[LabelState],
    name: str,
    names: VoiceNames,
    target: LabelState | None = None,
) -> LabelState | None:
    """The voice whose qualified shown name ``name`` is, ignoring case and
    surrounding whitespace, or None (#846). A new name typed that way means
    joining that saved voice, since the qualifier is never part of a name.

    Raises :class:`NamingError` when the name matches voices of more than one
    saved speaker (a saved "Voice 2" and a person "voice 2" are both marked),
    listing their labels: letter case alone must not decide which to join.
    The exception is ``target``'s own speaker: typing the name a voice is
    already listed under means that voice, so it changes nothing.
    """
    folded = name.strip().casefold()
    matches = [
        state
        for state in states
        if names.label_qualifier(state) is not None
        and state.speaker_name
        and names.label(state, state.label).casefold() == folded
    ]
    if target is not None and target.speaker_id is not None:
        own = [state for state in matches if state.speaker_id == target.speaker_id]
        if own:
            return own[0]
    if len({state.speaker_id for state in matches}) > 1:
        labels = ", ".join(state.label for state in matches)
        raise NamingError(
            f'"{name.strip()}" is how more than one saved voice here is listed '
            f"({labels}), in different letter case, so it does not say which to "
            "join; assign this voice to one of them in the review console instead"
        )
    return matches[0] if matches else None


def _shown_speaker_id(state: LabelState, names: VoiceNames) -> uuid.UUID | None:
    """The roster speaker whose name ``state`` shows, or None when it shows a
    name built from a label number (see ``label_display_name``), as an
    unnamed placeholder does (#880)."""
    if names.saved_as(state) is not None:
        return None
    if state.speaker_name and state.resolution in (
        Resolution.HUMAN_ASSIGN,
        Resolution.GROUNDED_COSINE,
        Resolution.AUTO_ENROLL,
    ):
        return state.speaker_id
    return None


def refuse_ambiguous_name(
    session: Session,
    states: list[LabelState],
    target: LabelState,
    plan: "NamingPlan",
    *,
    joined: uuid.UUID | None = None,
) -> None:
    """Refuse a naming that would leave two voices reading the same while
    meaning different ones (#846). Call it with the plan the write will apply.

    A no-op passes untouched, and naming a voice after a person another voice
    already shows still joins them (two labels can be one person). Refused:
    a name that is another voice's label; a name another voice shows without
    being that saved speaker, such as an unnamed voice's label-number name; a
    name that matches another voice's only in letter case; a name the target
    shows only from its label number (that is not a name yet, and a saved
    voice from another recording may already be called that); and a rename
    that would clash in any other recording it reaches. (A name ending in
    "(saved voice)" never gets here: the shared path refuses it.)

    Names compare without the "(saved voice)" qualifier (#846), so a saved
    "Voice 9" listed as "Voice 9 (saved voice)" still refuses "voice 9".
    ``joined`` is the saved voice the operator picked by typing its qualified
    name (:func:`qualified_voice`): assigning the target to it is the join they
    asked for, so the in-recording name checks pass it.
    """
    if plan.action == "noop":
        return
    joining = joined is not None and plan.action == "assign" and plan.speaker_id == joined
    name = plan.name
    folded = name.casefold()
    owner = _owner(session, name, lock=False)
    owner_id = owner.id if owner is not None and is_active(owner) else None
    for state in states:
        if state.label != target.label and state.label.casefold() == folded:
            raise NamingError(
                f'"{name}" is the label of another voice in this recording; '
                "give this voice a different name"
            )
    names = build_voice_names(session, states, (), run_id=plan.run_id)
    for state in states:
        shown_name = names.plain(state, state.label)
        if joining or shown_name.casefold() != folded:
            continue
        shown = _shown_speaker_id(state, names)
        if state.label == target.label:
            if shown is None:
                would_join = (
                    f'; a saved voice is already called "{name}", so naming it that '
                    "would join the two"
                    if owner_id is not None
                    else ""
                )
                # A saved voice shown by a label may show another label's
                # number, so say where "Voice N" comes from (#880).
                source = (
                    "as this recording's name for an unnamed saved voice"
                    if names.saved_as(state) is not None
                    else "from its label number"
                )
                raise NamingError(
                    f'{target.label} only shows "{shown_name}" {source}, '
                    f"which is not a name yet{would_join}. Give this voice a person's name"
                )
            raise NamingError(
                f'{target.label} already shows "{shown_name}"; type it exactly as shown '
                "to keep it, or give this voice a different name"
            )
        if shown is not None and shown == owner_id and shown_name == name:
            continue
        if shown is not None and shown_name != name:
            raise NamingError(
                f'{state.label} shows "{shown_name}"; to name this voice the same '
                "person, type the name exactly as shown"
            )
        raise NamingError(
            f'"{name}" already means another voice in this recording '
            f"({state.label}); give this voice a different name"
        )
    if plan.action == "rename" and plan.speaker_id is not None:
        renamed = alias_ids(session, plan.speaker_id)
        for other in plan.others:
            other_states = label_states(session, other.run_id)
            other_names = build_voice_names(session, other_states, (), run_id=other.run_id)
            # A recording in the trash or deleted is still checked, but never
            # named or identified (#935).
            where = (
                f'"{other.title}" ({other.run_id})'
                if other.shown
                else "a recording in the trash or deleted"
            )
            for state in other_states:
                if state.label.casefold() == folded:
                    raise NamingError(
                        f'"{name}" is the label of a voice in {where}, '
                        "which this rename reaches; give this voice "
                        "a different name"
                    )
                if other_names.plain(state, state.label).casefold() != folded:
                    continue
                # A voice of the renamed speaker shows the new name afterwards,
                # even one shown by its label while it was a placeholder.
                if _shown_speaker_id(state, VoiceNames()) in renamed:
                    continue
                raise NamingError(
                    f'renaming it "{name}" would make two voices read "{name}" in '
                    f"{where}; give this voice a different name"
                )


def _other_runs(session: Session, run_id: uuid.UUID, speaker_id: uuid.UUID) -> int:
    """How many other recordings a rename reaches (see :func:`other_run_ids`)."""
    return len(other_run_ids(session, run_id, speaker_id))


def other_run_ids(
    session: Session, run_id: uuid.UUID | None, speaker_id: uuid.UUID
) -> set[uuid.UUID]:
    """Approximate rename impact in two queries, including canonical aliases.

    Count current label rulings, latest segment/range rulings and unopposed
    grounded machine assignments. This is not a transcript projection: it does
    not check surviving split geometry or whether overrides cover all text.
    A machine assignment counts only while no effective label ruling exists.
    """
    ids = alias_ids(session, speaker_id)
    ruling = aliased(AdjudicationDecision)
    newer = aliased(AdjudicationDecision)
    revoke = aliased(AdjudicationDecision)
    newer_revoke = aliased(AdjudicationDecision)
    opposing = aliased(AdjudicationDecision)
    opposing_revoke = aliased(AdjudicationDecision)
    newer_label = (
        select(newer.id)
        .where(
            newer.pipeline_run_id == ruling.pipeline_run_id,
            newer.diarization_label == ruling.diarization_label,
            newer.transcript_segment_id.is_(None),
            newer.detached_at.is_(None),
            newer.decision != Decision.REVOKE.value,
            ~select(newer_revoke.id).where(newer_revoke.voids_decision_id == newer.id).exists(),
            or_(
                newer.created_at > ruling.created_at,
                and_(newer.created_at == ruling.created_at, newer.id > ruling.id),
            ),
        )
        .exists()
    )
    live = select(ruling.pipeline_run_id).where(
        ruling.speaker_id.in_(ids),
        ruling.pipeline_run_id != run_id if run_id is not None else true(),
        ruling.detached_at.is_(None),
        ruling.decision.in_((Decision.ASSIGN.value, Decision.AUTO_ENROLL.value)),
        or_(
            and_(ruling.transcript_segment_id.is_(None), ~newer_label),
            and_(ruling.transcript_segment_id.is_not(None), newest_in_scope(ruling)),
        ),
        ~select(revoke.id).where(revoke.voids_decision_id == ruling.id).exists(),
    )
    machine = select(SpeakerAssignment.pipeline_run_id).where(
        SpeakerAssignment.speaker_id.in_(ids),
        SpeakerAssignment.pipeline_run_id != run_id if run_id is not None else true(),
        SpeakerAssignment.grounded.is_(True),
        SpeakerAssignment.method == "cosine",
        # A machine assignment renders only while no EFFECTIVE label ruling
        # exists: a revoked or detached ruling hands the label back to it.
        ~select(opposing.id)
        .where(
            opposing.pipeline_run_id == SpeakerAssignment.pipeline_run_id,
            opposing.diarization_label == SpeakerAssignment.diarization_label,
            opposing.transcript_segment_id.is_(None),
            opposing.detached_at.is_(None),
            opposing.decision != Decision.REVOKE.value,
            ~select(opposing_revoke.id)
            .where(opposing_revoke.voids_decision_id == opposing.id)
            .exists(),
        )
        .exists(),
    )
    return set(session.scalars(live.union(machine)).all())


def placeholder_speaker_ids(session: Session, speakers: Iterable[Speaker]) -> set[uuid.UUID]:
    """The speakers that are still unnamed auto-enrolled placeholders: the
    stored ``speakers.is_placeholder`` (migration 0079), read in one query."""
    return set(unnamed_placeholder_ids(session, [speaker.id for speaker in speakers]))


def is_placeholder(session: Session, speaker: Speaker) -> bool:
    return bool(unnamed_placeholder_ids(session, [speaker.id]))


# ---- Plans -----------------------------------------------------------------


def placeholder_label(
    session: Session,
    run_id: uuid.UUID,
    speaker_id: uuid.UUID,
    *,
    preferred: str | None = None,
    idempotency_key: str | None = None,
) -> str | None:
    """The voice in ``run_id`` to name when renaming ``speaker_id`` from the
    recording, or None for a plain person rename.

    Renaming an unnamed placeholder from the recording is naming one of its
    voices: the shared path also writes the human ASSIGN, so the popover leaves
    the same ledger state as the card. ``preferred`` is the voice the popover
    was opened on, used when it shows this speaker; without it (or when it does
    not) the first such label by name. A retry of a request that already named
    a voice (``idempotency_key`` matches a label event) goes back to that
    voice, so it replays instead of being read as a person rename now that
    the speaker has a name."""
    if idempotency_key is not None:
        event = _event_replay(session, idempotency_key)
        # Only a retry of the same voice in the same recording. Any other reuse
        # of the nonce falls through, and the write refuses it as a conflict.
        if (
            event is not None
            and event.diarization_label is not None
            and event.pipeline_run_id == run_id
            and event.speaker_id == speaker_id
        ):
            return event.diarization_label
    speaker = session.get(Speaker, speaker_id)
    if speaker is None or not is_placeholder(session, speaker):
        return None
    labels = sorted(s.label for s in label_states(session, run_id) if s.speaker_id == speaker_id)
    if preferred in labels:
        return preferred
    return labels[0] if labels else None


@dataclass(frozen=True)
class OtherRecording:
    run_id: uuid.UUID
    title: str
    href: str
    # False for a recording in the trash or permanently deleted: it is still
    # affected (and counted), but its name and link are never shown, and
    # ``title`` and ``href`` are empty.
    shown: bool = True
    # A hidden run's recording, so two runs of one recording count once.
    media_item_id: uuid.UUID | None = None


@dataclass(frozen=True)
class AssetState:
    """One current run asset a rename would make stale, as it stands now."""

    asset_id: uuid.UUID
    run_id: uuid.UUID
    kind: str
    source_hash: str
    fresh: bool

    def to_json(self) -> dict[str, object]:
        return {
            "asset": str(self.asset_id),
            "run": str(self.run_id),
            "kind": self.kind,
            "hash": self.source_hash,
            "fresh": self.fresh,
        }


@dataclass(frozen=True)
class NamingPlan:
    """What a naming or rename would do, read under the same rules as the write.

    ``fingerprint`` covers everything the operator confirms: the recording,
    label, normalized target name, action, speaker and its current name, the
    label's current ruling and resolution, the other recordings, and the run
    assets the rename would make stale (each one's id, hash and freshness). A
    write given ``expected`` applies only when the fresh plan's fingerprint is
    equal.
    """

    run_id: uuid.UUID | None
    label: str | None
    name: str
    action: NamingAction
    speaker_id: uuid.UUID | None
    old_name: str | None
    placeholder: bool
    others: tuple[OtherRecording, ...]
    assets: tuple[AssetState, ...]
    fingerprint: str
    # What the voice reads as in this recording when that differs from
    # ``old_name``: an unnamed auto-saved voice shows its own label's
    # "Voice N" (#880). Display only, so not in the fingerprint.
    shown_name: str | None = None
    # Who the label resolves to as planned, or None: a caller that offered
    # the naming for an unnamed voice checks it is still that voice. The
    # fingerprint already covers it through the label's ruling and resolution.
    current_speaker_id: uuid.UUID | None = None
    # Where an unnamed voice was saved when that is another recording, "Voice
    # 1 in e-5min.wav" (#935): the confirm says so instead of its stored
    # name. Display only, so not in the fingerprint.
    saved_from: str | None = None

    @property
    def asset_runs(self) -> int:
        """Recordings with an up-to-date summary or topic list the rename makes stale."""
        return len({a.run_id for a in self.assets if a.fresh})

    @property
    def shown_action(self) -> str:
        """The action as callers see it: naming a voice Voxint saved by itself
        is naming, not renaming (#935). Internally it stays ``"rename"``, so
        the rename and merge branches are unchanged."""
        return "name" if self.action == "rename" and self.placeholder else self.action

    @property
    def shown_others(self) -> tuple[OtherRecording, ...]:
        """The other recordings the confirm may name and link: not in the
        trash, not purged."""
        return tuple(o for o in self.others if o.shown)

    @property
    def hidden_recordings(self) -> int:
        """How many recordings in the trash or deleted the naming reaches,
        counted by recording: two runs of one recording are one."""
        return len({o.media_item_id for o in self.others if not o.shown})

    @property
    def reached_recordings(self) -> int:
        """The other recordings the naming reaches, as the confirm counts
        them: each shown run, and each hidden recording once."""
        return len(self.shown_others) + self.hidden_recordings

    @property
    def needs_confirmation(self) -> bool:
        return self.action == "rename" and self.placeholder

    def to_json(self) -> dict[str, object]:
        return {
            "runId": str(self.run_id) if self.run_id else None,
            "label": self.label,
            "name": self.name,
            "action": self.shown_action,
            "speakerId": str(self.speaker_id) if self.speaker_id else None,
            "oldName": self.old_name,
            "shownName": self.shown_name,
            "savedFrom": self.saved_from,
            "currentSpeakerId": str(self.current_speaker_id) if self.current_speaker_id else None,
            "placeholder": self.placeholder,
            "needsConfirmation": self.needs_confirmation,
            "otherRecordings": [
                {"runId": str(o.run_id), "title": o.title, "href": o.href}
                for o in self.shown_others
            ],
            # Reached recordings in the trash or deleted: counted, never named.
            "hiddenRecordings": self.hidden_recordings,
            "assetRecordings": self.asset_runs,
            "fingerprint": self.fingerprint,
        }


class TooLittleSpeechError(NamingError):
    """A new person can't be made from this voice: it has no voice sample.
    The message keeps the technical cause; the console says it plainly.
    ``code`` is the voice's :mod:`voxint.speakers.sample_problems` code, the
    real reason (#880)."""

    def __init__(self, message: str, code: str = "no_sample") -> None:
        super().__init__(message)
        self.code = code


class NameTakenError(NamingError):
    """The typed name belongs to an active person and the caller refuses to
    assign by name (the card: choosing a namesake goes through the picker)."""

    def __init__(self, owner: Speaker) -> None:
        self.speaker_id = owner.id
        self.name = owner.display_name
        super().__init__(
            f"{owner.display_name} is already on your list of people. "
            f"If this is them, choose {owner.display_name} in the list instead."
        )


class NamingConfirmRequired(NamingError):
    """A placeholder rename was sent without the confirmed plan."""

    def __init__(self, plan: NamingPlan) -> None:
        self.plan = plan
        super().__init__(
            "confirm this rename first"
            + (": it changes the name in every recording" if plan.others else "")
        )


class NamingPlanChanged(NamingError):
    """The confirmed plan no longer matches what the write would do."""

    def __init__(self, plan: NamingPlan) -> None:
        self.plan = plan
        super().__init__(
            "This voice changed while you were deciding. Check what naming it does now."
        )


def _fingerprint(
    *,
    run_id: uuid.UUID | None,
    label: str | None,
    name: str,
    action: str,
    speaker: Speaker | None,
    state: LabelState | None,
    others: Iterable[uuid.UUID],
    assets: Iterable[AssetState] = (),
) -> str:
    payload = {
        "v": 2,
        "run": str(run_id) if run_id else None,
        "label": label,
        "name": name,
        "action": action,
        "speaker": str(speaker.id) if speaker else None,
        "speaker_name": speaker.display_name if speaker else None,
        "ruling": (
            str(state.effective_decision.id)
            if state is not None and state.effective_decision is not None
            else None
        ),
        "resolution": state.resolution.value if state is not None else None,
        "resolved_speaker": str(state.speaker_id) if state and state.speaker_id else None,
        "others": sorted(str(run) for run in others),
        "assets": sorted(f"{a.asset_id}:{a.source_hash}:{a.fresh}" for a in assets),
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _recordings(session: Session, run_ids: Iterable[uuid.UUID]) -> tuple[OtherRecording, ...]:
    """The recordings a naming reaches, in one query. Each is titled as
    :func:`resolve_run_completed_snapshot` titles it (sidecar title, then
    acquisition title, then file name); one in the trash or purged keeps its
    id, so the naming, its undo and the stale-asset count still cover it,
    but no title or link."""
    ids = list(dict.fromkeys(run_ids))
    if not ids:
        return ()
    rows = []
    for run_id, media_id, sidecar, source_title, path, shown in session.execute(
        select(
            PipelineRun.id,
            PipelineRun.media_item_id,
            PipelineRun.sidecar,
            MediaSourceMetadata.title,
            MediaItem.source_path,
            media_shown(MediaItem),
        )
        .join(MediaItem, MediaItem.id == PipelineRun.media_item_id)
        .outerjoin(MediaSourceMetadata, MediaSourceMetadata.media_item_id == MediaItem.id)
        .where(PipelineRun.id.in_(ids))
    ):
        if shown:
            title = friendly_media_label(title_from_snapshot(sidecar) or source_title, path)
            rows.append(
                OtherRecording(run_id, title, f"/media/{media_id}/editor?run={run_id}")
            )
        else:
            rows.append(OtherRecording(run_id, "", "", shown=False, media_item_id=media_id))
    return tuple(sorted(rows, key=lambda r: (not r.shown, r.title.casefold(), str(r.run_id))))


def _asset_states(session: Session, run_ids: Iterable[uuid.UUID]) -> tuple[AssetState, ...]:
    """The current run assets of ``run_ids``. Freshness is the assets' own rule:
    the hash an asset was made from against the run's source now. Attributed
    names are part of that source, so the rename itself, in the same
    transaction, is what makes them stale; an undo that restores the names
    makes the untouched ones fresh again."""
    ids = sorted(set(run_ids))
    if not ids:
        return ()
    rows = session.scalars(
        select(RunEnrichmentAsset).where(
            RunEnrichmentAsset.pipeline_run_id.in_(ids),
            RunEnrichmentAsset.superseded_by_asset_id.is_(None),
        )
    ).all()
    # Every run's source loads at once (#935 delta review): the confirm
    # reaches any number of recordings.
    current: dict[uuid.UUID, str | None] = {
        run: None if isinstance(source, RunAssetError) else source_content_hash(source)
        for run, source in load_sources(session, {r.pipeline_run_id for r in rows}).items()
    }
    states = []
    for row in sorted(rows, key=lambda r: (str(r.pipeline_run_id), r.asset_kind, str(r.id))):
        run = row.pipeline_run_id
        states.append(
            AssetState(
                asset_id=row.id,
                run_id=run,
                kind=row.asset_kind,
                source_hash=row.source_content_hash,
                fresh=row.source_content_hash == current[run],
            )
        )
    return tuple(states)


def refuse_reserved_name(name: str) -> None:
    """Refuse a person's name with the saved-voice shape ("Voice 3")."""
    if is_reserved_name(name):
        raise NamingError(RESERVED_NAME_TEXT)


def _normalize(name: str) -> str:
    try:
        return new_display_name(name)
    except ValueError as exc:
        raise NamingError(str(exc)) from exc


def _state(session: Session, run_id: uuid.UUID, label: str) -> LabelState:
    for state in label_states(session, run_id):
        if state.label == label:
            return state
    raise NamingError(f"this recording has no voice {label!r}")


def _owner(session: Session, name: str, *, lock: bool) -> Speaker | None:
    stmt = select(Speaker).where(Speaker.display_name == name)
    if lock:
        stmt = stmt.with_for_update(read=True).execution_options(populate_existing=True)
    return session.scalar(stmt)


def _speaker(session: Session, speaker_id: uuid.UUID | None, *, lock: bool) -> Speaker | None:
    if speaker_id is None:
        return None
    stmt = select(Speaker).where(Speaker.id == speaker_id)
    if lock:
        stmt = stmt.with_for_update().execution_options(populate_existing=True)
    return session.scalar(stmt)


def _label_plan(
    session: Session,
    run_id: uuid.UUID,
    state: LabelState,
    name: str,
    *,
    existing: ExistingPolicy,
    owner: Speaker | None,
    speaker: Speaker | None,
    reserve: bool = True,
) -> NamingPlan:
    action: NamingAction
    target: Speaker | None
    placeholder = False
    others: set[uuid.UUID] = set()
    old_name: str | None = None
    shown_name: str | None = None
    saved_from: str | None = None
    if owner is not None:
        if not is_active(owner):
            raise NamingError(describe_name_owner(owner))
        if state.speaker_id == owner.id:
            action, target = "noop", owner
        elif existing == "refuse":
            raise NameTakenError(owner)
        else:
            action, target = "assign", owner
    elif speaker is not None and is_placeholder(session, speaker):
        if not is_active(speaker):
            raise NamingError(describe_saved_voice(speaker))
        action, target, placeholder = "rename", speaker, True
        old_name = speaker.display_name
        others = other_run_ids(session, run_id, speaker.id)
        shown = run_voice_names(session, run_id).plain(state, state.label)
        shown_name = shown if shown != old_name else None
        run = session.get_one(PipelineRun, run_id)
        saved_from = saved_elsewhere(session, run.media_item_id, [speaker.id]).get(speaker.id)
    else:
        action, target = "enroll", None
    if reserve and action in ("rename", "enroll"):
        # Typing an existing voice's "Voice 3" picks that voice (assign or
        # no-op); giving the shape as a new name is refused (#935).
        refuse_reserved_name(name)
    assets = _asset_states(session, {run_id} | others) if action == "rename" else ()
    return NamingPlan(
        run_id=run_id,
        label=state.label,
        name=name,
        action=action,
        speaker_id=target.id if target else None,
        old_name=old_name,
        placeholder=placeholder,
        others=_recordings(session, others),
        assets=assets,
        shown_name=shown_name,
        saved_from=saved_from,
        current_speaker_id=state.speaker_id,
        fingerprint=_fingerprint(
            run_id=run_id,
            label=state.label,
            name=name,
            action=action,
            speaker=target,
            state=state,
            others=others,
            assets=assets,
        ),
    )


def plan_naming(
    session: Session,
    run_id: uuid.UUID,
    label: str,
    name: str,
    *,
    existing: ExistingPolicy,
) -> NamingPlan:
    """What naming ``label`` as ``name`` would do. Reads only."""
    name = _normalize(name)
    state = _state(session, run_id, label)
    return _label_plan(
        session,
        run_id,
        state,
        name,
        existing=existing,
        owner=_owner(session, name, lock=False),
        speaker=_speaker(session, state.speaker_id, lock=False),
    )


def _person_plan(
    session: Session, speaker: Speaker, name: str, *, run_id: uuid.UUID | None
) -> NamingPlan:
    if not is_active(speaker):
        raise NamingError("An archived or merged speaker can't be renamed.")
    owner = _owner(session, name, lock=False)
    if owner is not None and owner.id != speaker.id:
        raise NamingError(describe_name_owner(owner))
    noop = name == speaker.display_name
    if not noop:
        refuse_reserved_name(name)
    placeholder = not noop and is_placeholder(session, speaker)
    others = set() if noop else other_run_ids(session, run_id, speaker.id)
    action: NamingAction = "noop" if noop else "rename"
    affected = others | ({run_id} if run_id is not None else set())
    assets = () if noop else _asset_states(session, affected)
    return NamingPlan(
        run_id=run_id,
        label=None,
        name=name,
        action=action,
        speaker_id=speaker.id,
        old_name=None if noop else speaker.display_name,
        placeholder=placeholder,
        others=_recordings(session, others),
        assets=assets,
        fingerprint=_fingerprint(
            run_id=run_id,
            label=None,
            name=name,
            action=action,
            speaker=speaker,
            state=None,
            others=others,
            assets=assets,
        ),
    )


def plan_rename(
    session: Session, speaker_id: uuid.UUID, name: str, *, run_id: uuid.UUID | None = None
) -> NamingPlan:
    """What renaming a person would do. Reads only."""
    speaker = _speaker(session, speaker_id, lock=False)
    if speaker is None:
        raise NamingError("speaker not found")
    return _person_plan(session, speaker, _normalize(name), run_id=run_id)


# ---- Writes ----------------------------------------------------------------


@dataclass(frozen=True)
class UndoWindows:
    """How long a rename stays undoable: ``cross_recording_seconds`` for a
    placeholder rename that reached other recordings, ``grace_seconds`` for
    everything else."""

    grace_seconds: int
    cross_recording_seconds: int


@dataclass(frozen=True)
class NamingOutcome:
    plan: NamingPlan
    speaker_id: uuid.UUID | None
    speaker_name: str | None
    decision_id: uuid.UUID | None = None
    event_id: uuid.UUID | None = None
    undo_expires_at: datetime | None = None
    effects: tuple[str, ...] = field(default_factory=tuple)
    replay: bool = False

    @property
    def renamed(self) -> bool:
        return self.event_id is not None


def _check_expected(plan: NamingPlan, expected: str | None) -> None:
    if expected is not None and expected != plan.fingerprint:
        raise NamingPlanChanged(plan)
    if plan.needs_confirmation and expected is None:
        raise NamingConfirmRequired(plan)


def _check_operator(operator: str) -> None:
    if operator.startswith("system:"):
        raise NamingError("configure VOXINT_USER as a human operator identity")


def _write_rename(
    session: Session,
    speaker: Speaker,
    plan: NamingPlan,
    *,
    decision_id: uuid.UUID | None,
    operator: str,
    user_id: uuid.UUID | None,
    idempotency_key: str,
    windows: UndoWindows,
    before_index: dict[uuid.UUID, index_speakers.EmbeddingSource],
) -> SpeakerNameEvent:
    old_name = plan.old_name
    assert old_name is not None  # a rename plan always records the name it replaces
    window = (
        windows.cross_recording_seconds
        if plan.placeholder and plan.others
        else windows.grace_seconds
    )
    event = SpeakerNameEvent(
        speaker_id=speaker.id,
        kind=SpeakerNameEventKind.RENAME.value,
        old_name=old_name,
        new_name=plan.name,
        pipeline_run_id=plan.run_id,
        diarization_label=plan.label,
        decision_id=decision_id,
        placeholder=plan.placeholder,
        affected_run_ids=[str(o.run_id) for o in plan.others],
        asset_snapshot=[a.to_json() for a in plan.assets],
        undo_expires_at=datetime.now(UTC) + timedelta(seconds=window),
        operator=operator,
        user_id=user_id,
        idempotency_key=idempotency_key,
    )
    if plan.placeholder:
        # Naming a saved voice makes it a person (migration 0079).
        speaker.is_placeholder = False
    session.add(event)
    session.flush()
    index_speakers.relabel(session, before_index)
    return event


def _index_before(
    session: Session, speaker: Speaker, plan: NamingPlan
) -> dict[uuid.UUID, index_speakers.EmbeddingSource]:
    runs = {o.run_id for o in plan.others} | ({plan.run_id} if plan.run_id else set())
    return index_speakers.snapshot_sources(session, index_speakers.indexed_runs(session, runs))


def _noun(count: int) -> str:
    return "recording" if count == 1 else "recordings"


def _event_replay(session: Session, idempotency_key: str) -> SpeakerNameEvent | None:
    return session.scalar(
        select(SpeakerNameEvent).where(SpeakerNameEvent.idempotency_key == idempotency_key)
    )


def _decision_time(session: Session, decision_id: uuid.UUID | None) -> datetime | None:
    """When a ruling was written: its transaction's start (``now()``)."""
    if decision_id is None:
        return None
    row = session.get(AdjudicationDecision, decision_id)
    return row.created_at if row is not None else None


def _event_shown_name(session: Session, event: SpeakerNameEvent) -> str | None:
    """What a placeholder read as in its recording when ``event`` named it,
    from the ledger (#880), or None when that was its ``old_name``."""
    shown = (
        placeholder_shown_name(
            session,
            event.pipeline_run_id,
            event.speaker_id,
            event.diarization_label,
            before=_decision_time(session, event.decision_id),
        )
        if event.placeholder
        and event.pipeline_run_id is not None
        and event.diarization_label is not None
        else None
    )
    return shown if shown != event.old_name else None


def _event_plan(session: Session, event: SpeakerNameEvent) -> NamingPlan:
    """The plan a rename event applied, for its replay. A placeholder's name as
    the recording showed it comes back from the ledger, so a replayed undo
    toast names the voice as the first response did (#880)."""
    return NamingPlan(
        run_id=event.pipeline_run_id,
        label=event.diarization_label,
        name=event.new_name,
        action="rename",
        speaker_id=event.speaker_id,
        old_name=event.old_name,
        placeholder=event.placeholder,
        others=_recordings(session, (uuid.UUID(r) for r in event.affected_run_ids)),
        assets=(),
        shown_name=_event_shown_name(session, event),
        fingerprint="",
    )


def _check_replay(
    event: SpeakerNameEvent,
    idempotency_key: str,
    *,
    name: str,
    run_id: uuid.UUID | None,
    label: str | None,
    speaker_id: uuid.UUID | None = None,
) -> None:
    """A retried request replays only the same operation: the same recording,
    the same voice (a label naming) or person (a rename), the same name."""
    same = (
        event.pipeline_run_id == run_id
        and event.diarization_label == label
        # Exact: a case-only correction is a new request with a new nonce.
        and event.new_name == name
        and (speaker_id is None or event.speaker_id == speaker_id)
    )
    if not same:
        raise ConflictingReplayError(idempotency_key)


def _replayed(session: Session, event: SpeakerNameEvent) -> NamingOutcome:
    return NamingOutcome(
        plan=_event_plan(session, event),
        speaker_id=event.speaker_id,
        speaker_name=event.new_name,
        decision_id=event.decision_id,
        event_id=event.id,
        undo_expires_at=event.undo_expires_at,
        effects=(f'renamed "{event.old_name}" -> "{event.new_name}"',),
        replay=True,
    )


def name_label(
    session: Session,
    run_id: uuid.UUID,
    label: str,
    name: str,
    *,
    operator: str,
    user_id: uuid.UUID | None,
    idempotency_key: str,
    existing: ExistingPolicy,
    expected: str | None,
    gates: MatchingGates,
    windows: UndoWindows,
    activity_enabled: bool,
    speaker_id: uuid.UUID | None = None,
) -> NamingOutcome:
    """Name one voice. The caller has locked the run (claim or unclaimed).
    ``speaker_id`` is the speaker the request was made on (the popover's), if
    any: a replay must be for that speaker too."""
    try:
        name = _normalize(name)
        _check_operator(operator)
        replay = _event_replay(session, idempotency_key)
        if replay is not None:
            _check_replay(
                replay, idempotency_key, name=name, run_id=run_id, label=label,
                speaker_id=speaker_id,
            )
            return _replayed(session, replay)
        prior = session.scalar(
            select(AdjudicationDecision).where(
                AdjudicationDecision.idempotency_key == idempotency_key
            )
        )
        if prior is not None:
            named = session.get(Speaker, prior.speaker_id) if prior.speaker_id else None
            if (
                prior.pipeline_run_id != run_id
                or prior.diarization_label != label
                or prior.transcript_segment_id is not None
                or prior.decision != Decision.ASSIGN.value
                or named is None
                or named.display_name.casefold() != name.casefold()
            ):
                raise ConflictingReplayError(idempotency_key)
            replayed_state = _state(session, run_id, label)
            replayed_plan = _label_plan(
                session, run_id, replayed_state, name, existing="assign",
                owner=None, speaker=None, reserve=False,
            )
            return NamingOutcome(
                plan=replayed_plan,
                speaker_id=prior.speaker_id,
                speaker_name=replayed_state.speaker_name,
                decision_id=prior.id,
                effects=(f"{label} already named",),
                replay=True,
            )
        state = _state(session, run_id, label)
        owner = _owner(session, name, lock=True)
        speaker = _speaker(session, state.speaker_id, lock=True)
        plan = _label_plan(
            session, run_id, state, name, existing=existing, owner=owner, speaker=speaker
        )
        _check_expected(plan, expected)
        if plan.action == "noop":
            return NamingOutcome(
                plan=plan,
                speaker_id=plan.speaker_id,
                speaker_name=name,
                effects=(f'{label} already assigned to "{name}"',),
            )
        effects: list[str] = []
        event: SpeakerNameEvent | None = None
        decision_id: uuid.UUID
        if plan.action == "enroll":
            enrolled = enroll_new_speaker(
                session,
                run_id=run_id,
                diarization_label=label,
                display_name=name,
                operator=operator,
                idempotency_key=idempotency_key,
                gates=gates,
                user_id=user_id,
            )
            target = session.get(Speaker, enrolled.speaker_id)
            if target is None:  # pragma: no cover - enroll just wrote it
                raise RuntimeError(f"enrolled speaker {enrolled.speaker_id} not found")
            decision_id = enrolled.decision_id
            effects.append(f'enrolled "{name}" as a new speaker')
        else:
            target = owner if plan.action == "assign" else speaker
            if target is None:  # pragma: no cover - the plan named it
                raise RuntimeError("naming resolved no speaker")
            before_index = _index_before(session, target, plan) if plan.action == "rename" else {}
            if plan.action == "rename":
                rename_speaker(session, target.id, name)
            row = record_decision(
                session,
                pipeline_run_id=run_id,
                diarization_label=label,
                decision=Decision.ASSIGN,
                speaker_id=target.id,
                operator=operator,
                idempotency_key=idempotency_key,
                user_id=user_id,
            )
            decision_id = row.id
            if plan.action == "assign":
                # The person ruled this voice an existing speaker's: it now
                # teaches their voiceprint. A rename keeps the placeholder's own
                # samples; a merge that renames adds its primary's centroid
                # itself, tied to the ruling its undo revokes.
                remember_label_sample(
                    session,
                    run_id=run_id,
                    diarization_label=label,
                    speaker_id=target.id,
                    gates=gates,
                )
            if plan.action == "rename":
                event = _write_rename(
                    session,
                    target,
                    plan,
                    decision_id=decision_id,
                    operator=operator,
                    user_id=user_id,
                    idempotency_key=idempotency_key,
                    windows=windows,
                    before_index=before_index,
                )
                count = plan.reached_recordings
                effects.append(
                    f'renamed "{plan.old_name}" -> "{name}" '
                    f"(also appears in {count} other {_noun(count)})"
                )
        effects.append(f'assigned {label} -> "{name}"')
        if activity_enabled:
            record_speaker_identified(
                session,
                run_id=run_id,
                decision_id=decision_id,
                speaker_name=target.display_name,
                speaker_id=target.id,
            )
        return NamingOutcome(
            plan=plan,
            speaker_id=target.id,
            speaker_name=target.display_name,
            decision_id=decision_id,
            event_id=event.id if event else None,
            undo_expires_at=event.undo_expires_at if event else None,
            effects=tuple(effects),
        )
    except NoSpeakerAudioError as exc:
        code = voice_sample_problems(session, run_id, gates).get(label, "no_sample")
        raise TooLittleSpeechError(str(exc), code) from exc
    except (ClaimUnavailableError, EnrollmentError, RosterError) as exc:
        raise NamingError(str(exc).replace("\u2014", ";")) from exc


def rename_speaker_recorded(
    session: Session,
    speaker_id: uuid.UUID,
    name: str,
    *,
    run_id: uuid.UUID | None,
    operator: str,
    user_id: uuid.UUID | None,
    idempotency_key: str,
    expected: str | None,
    windows: UndoWindows,
) -> NamingOutcome:
    """Rename a person, with history and undo. ``run_id`` is the recording the
    rename was made from (the popover), or None (the Speakers page); the caller
    has locked it when given."""
    try:
        name = _normalize(name)
        _check_operator(operator)
        replay = _event_replay(session, idempotency_key)
        if replay is not None:
            _check_replay(
                replay, idempotency_key, name=name, run_id=run_id, label=None,
                speaker_id=speaker_id,
            )
            return _replayed(session, replay)
        _owner(session, name, lock=True)
        speaker = _speaker(session, speaker_id, lock=True)
        if speaker is None:
            raise NamingError("speaker not found")
        plan = _person_plan(session, speaker, name, run_id=run_id)
        _check_expected(plan, expected)
        if plan.action == "noop":
            return NamingOutcome(plan=plan, speaker_id=speaker.id, speaker_name=name)
        before_index = _index_before(session, speaker, plan)
        rename_speaker(session, speaker.id, name)
        event = _write_rename(
            session,
            speaker,
            plan,
            decision_id=None,
            operator=operator,
            user_id=user_id,
            idempotency_key=idempotency_key,
            windows=windows,
            before_index=before_index,
        )
        count = plan.reached_recordings
        return NamingOutcome(
            plan=plan,
            speaker_id=speaker.id,
            speaker_name=name,
            event_id=event.id,
            undo_expires_at=event.undo_expires_at,
            effects=(
                f'renamed "{plan.old_name}" -> "{name}" '
                f"(also appears in {count} other {_noun(count)})",
            ),
        )
    except RosterError as exc:
        raise NamingError(str(exc).replace("\u2014", ";")) from exc


# ---- Undo ------------------------------------------------------------------


@dataclass(frozen=True)
class UndoNamingOutcome:
    event_id: uuid.UUID
    undo_event_id: uuid.UUID
    speaker_id: uuid.UUID
    restored_name: str
    replaced_name: str
    run_id: uuid.UUID | None
    other_recordings: int
    replay: bool
    # Of the up-to-date run assets the rename made stale: how many are up to
    # date again, and how many were made again under the new name since (those
    # stay as made, so they are out of date after the undo).
    assets_restored: int = 0
    assets_regenerated: int = 0


def name_event(session: Session, event_id: uuid.UUID) -> SpeakerNameEvent:
    event = session.get(SpeakerNameEvent, event_id)
    if event is None or event.kind != SpeakerNameEventKind.RENAME.value:
        raise UndoError("there is no such rename to undo")
    return event


def _voiding(session: Session, event_id: uuid.UUID) -> SpeakerNameEvent | None:
    return session.scalar(
        select(SpeakerNameEvent).where(SpeakerNameEvent.voids_event_id == event_id)
    )


def merge_key_prefix(event: SpeakerNameEvent) -> str | None:
    """The child-key prefix of the inline merge that wrote ``event``, or None.

    A merge names its placeholder under the merge's child key for that voice,
    ``merge:{nonce}:{digest}:{label}`` (see :mod:`voxint.adjudication.merge`),
    so every child of the same merge shares the key up to the label."""
    label = event.diarization_label
    key = event.idempotency_key
    if label is None or not key.startswith("merge:") or not key.endswith(f":{label}"):
        return None
    return key[: -len(label)]


def _merge_children_live(session: Session, event: SpeakerNameEvent, prefix: str) -> bool:
    revoke = aliased(AdjudicationDecision)
    return bool(
        session.scalar(
            select(
                select(AdjudicationDecision.id)
                .where(
                    AdjudicationDecision.pipeline_run_id == event.pipeline_run_id,
                    AdjudicationDecision.idempotency_key.startswith(prefix, autoescape=True),
                    ~select(revoke.id).where(revoke.voids_decision_id == AdjudicationDecision.id)
                    .exists(),
                )
                .exists()
            )
        )
    )


def _used_since(
    session: Session,
    speaker: Speaker,
    event: SpeakerNameEvent,
    ignore: frozenset[uuid.UUID] = frozenset(),
) -> bool:
    """Whether a person ruled for this speaker, or merged someone into it,
    after the rename. A snapshot, like every cross-recording check here.

    Decisions are stamped with ``now()`` (transaction start), name events with
    ``clock_timestamp()``. A ruling whose transaction began before the rename
    committed can be missed, but such a request could only have read the old
    name, so restoring it matches what that operator chose. A ruling made
    knowing the new name starts after the commit and is always counted."""
    ids = alias_ids(session, speaker.id)
    ruled = session.scalar(
        select(
            select(AdjudicationDecision.id)
            .where(
                AdjudicationDecision.speaker_id.in_(ids),
                AdjudicationDecision.created_at > event.created_at,
                AdjudicationDecision.operator.not_like("system:%"),
                AdjudicationDecision.id != event.decision_id
                if event.decision_id is not None
                else true(),
                AdjudicationDecision.id.not_in(ignore) if ignore else true(),
            )
            .exists()
        )
    )
    merged = session.scalar(
        select(
            select(Speaker.id)
            .where(Speaker.merged_into_id.in_(ids), Speaker.merged_at > event.created_at)
            .exists()
        )
    )
    return bool(ruled) or bool(merged)


@dataclass(frozen=True)
class _UndoCheck:
    refusal: UndoError | None
    speaker: Speaker | None = None
    decision: AdjudicationDecision | None = None


def _undo_check(
    session: Session,
    event: SpeakerNameEvent,
    run_id: uuid.UUID | None,
    *,
    allow_decision: bool,
    merge_children: frozenset[uuid.UUID] | None,
    lock: bool,
) -> _UndoCheck:
    """Every reason an undo of ``event`` is refused, in the order the undo
    reports them; with none, the speaker and the ruling the undo revokes.
    ``lock`` takes the speaker and the old name's holder, as the undo does."""
    if run_id is not None and event.pipeline_run_id != run_id:
        return _UndoCheck(UndoError("this rename was made in another recording; undo it there"))
    if event.decision_id is not None and not allow_decision:
        return _UndoCheck(UndoError("undo this rename from the recording it was made in"))
    expires = event.undo_expires_at
    assert expires is not None  # CHECK: every rename row carries its deadline
    if expires.tzinfo is None:
        expires = expires.replace(tzinfo=UTC)
    if datetime.now(UTC) >= expires:
        return _UndoCheck(
            UndoExpiredError(
                f"Can't undo: the time to undo has passed. To change the name back, "
                f"rename {event.new_name} on the Speakers page."
            )
        )
    # After the window the expiry above is the true reason; within it, the
    # rename of a merge goes with that merge (#856).
    prefix = merge_key_prefix(event)
    if (
        merge_children is None
        and prefix is not None
        and _merge_children_live(session, event, prefix)
    ):
        return _UndoCheck(
            UndoError(
                f"Can't undo: this name came from a merge. Undo the merge instead, or "
                f"rename {event.new_name} on the Speakers page."
            )
        )
    speaker = _speaker(session, event.speaker_id, lock=lock)
    assert speaker is not None
    if event.pipeline_run_id is not None and session.get(
        PipelineRun, event.pipeline_run_id
    ) is None:
        return _UndoCheck(
            UndoDriftError(
                f"Can't undo: the recording this rename was made in has been deleted. "
                f"To change the name back, rename {event.new_name} on the Speakers page."
            )
        )
    if _voiding(session, event.id) is not None:
        return _UndoCheck(UndoError("Can't undo: this change was already undone."))
    name = event.new_name
    hint = f"To change the name back, rename {name} on the Speakers page."
    if not is_active(speaker):
        return _UndoCheck(
            UndoDriftError(f"Can't undo: {name} was merged or archived since. {hint}")
        )
    later = session.scalar(
        select(
            select(SpeakerNameEvent.id)
            .where(
                SpeakerNameEvent.speaker_id == speaker.id,
                SpeakerNameEvent.kind == SpeakerNameEventKind.RENAME.value,
                SpeakerNameEvent.created_at > event.created_at,
            )
            .exists()
        )
    )
    if speaker.display_name != name or later:
        return _UndoCheck(UndoDriftError(f"Can't undo: {name} was renamed again since."))
    holder = _owner(session, event.old_name, lock=lock)
    if holder is not None and holder.id != speaker.id:
        return _UndoCheck(
            UndoDriftError(f"Can't undo: another voice is now called {event.old_name}.")
        )
    decision: AdjudicationDecision | None = None
    composite = merge_children if merge_children is not None else frozenset()
    if event.decision_id is not None and event.decision_id not in composite:
        decision = session.get(AdjudicationDecision, event.decision_id)
        if decision is None or event.pipeline_run_id is None:
            return _UndoCheck(
                UndoDriftError(
                    "Can't undo: the ruling this rename came from has been deleted. "
                    f"To change the name back, rename {event.new_name} on the Speakers page."
                )
            )
        current = effective_decisions(session, event.pipeline_run_id).get(
            decision.diarization_label
        )
        if current is None or current.id != decision.id:
            return _UndoCheck(
                UndoDriftError(
                    "Can't undo: this voice was changed again in this recording since."
                )
            )
    if _used_since(session, speaker, event, composite):
        return _UndoCheck(UndoDriftError(f"Can't undo: this name has been used since. {hint}"))
    # A recording linked to the speaker since the rename (a pipeline match or
    # an auto-enroll link) was never in the warning: undoing would silently
    # rename it too, so refuse instead.
    warned = {uuid.UUID(r) for r in event.affected_run_ids}
    if event.pipeline_run_id is not None:
        warned.add(event.pipeline_run_id)
    if other_run_ids(session, event.pipeline_run_id, speaker.id) - warned:
        return _UndoCheck(
            UndoDriftError(
                f"Can't undo: {name} has been matched in another recording since. {hint}"
            )
        )
    return _UndoCheck(None, speaker, decision)


def undo_eligibility(
    session: Session, event: SpeakerNameEvent, run_id: uuid.UUID | None
) -> UndoError | None:
    """Why an undo of ``event`` asked from ``run_id`` (None: the Speakers page)
    would be refused now, or None when it would go through. The one rule the
    card's undo and :func:`undo_naming` share: voided, expired, renamed
    since, a live merge, a changed or deleted ruling, a deleted recording, a
    merged or archived speaker, the name used or matched elsewhere since.
    Reads only, without locks; the undo checks again under them."""
    return _undo_check(
        session, event, run_id, allow_decision=True, merge_children=None, lock=False
    ).refusal


@dataclass(frozen=True)
class NameUndoView:
    """The undo a voice card offers after a reload (``nameUndo``)."""

    event_id: uuid.UUID
    expires_at: datetime
    old_name: str
    shown_name: str | None
    placeholder: bool

    def to_json(self) -> dict[str, object]:
        return {
            "eventId": str(self.event_id),
            "expiresAt": self.expires_at.isoformat(),
            "oldName": self.old_name,
            "shownName": self.shown_name,
            "placeholder": self.placeholder,
        }


def live_name_undos(
    session: Session, run_id: uuid.UUID, states: Iterable[LabelState] | None = None
) -> dict[str, NameUndoView]:
    """Per label of ``run_id``, the newest naming or rename made in this
    recording that can still be undone: a label's own naming, or a rename of
    the person the label shows made from this recording. Labels with none
    are left out. ``states`` are the run's label states when already read."""
    now = datetime.now(UTC)
    undo = aliased(SpeakerNameEvent)
    events = session.scalars(
        select(SpeakerNameEvent)
        .where(
            SpeakerNameEvent.pipeline_run_id == run_id,
            SpeakerNameEvent.kind == SpeakerNameEventKind.RENAME.value,
            SpeakerNameEvent.undo_expires_at > now,
            ~select(undo.id).where(undo.voids_event_id == SpeakerNameEvent.id).exists(),
        )
        .order_by(SpeakerNameEvent.created_at.desc(), SpeakerNameEvent.id.desc())
    ).all()
    if not events:
        return {}
    label_states_now = list(states) if states is not None else label_states(session, run_id)
    labels_of: dict[uuid.UUID, list[str]] = {}
    for state in label_states_now:
        if state.speaker_id is not None:
            labels_of.setdefault(state.speaker_id, []).append(state.label)
    out: dict[str, NameUndoView | None] = {}
    for event in events:
        labels = (
            [event.diarization_label]
            if event.diarization_label is not None
            else labels_of.get(event.speaker_id, [])
        )
        labels = [label for label in labels if label not in out]
        if not labels:
            continue
        refusal = undo_eligibility(session, event, run_id)
        view: NameUndoView | None = None
        if refusal is None:
            assert event.undo_expires_at is not None
            view = NameUndoView(
                event_id=event.id,
                expires_at=event.undo_expires_at,
                old_name=event.old_name,
                shown_name=_event_shown_name(session, event),
                placeholder=event.placeholder,
            )
        for label in labels:
            # The newest event decides a label: an older one behind it is
            # never offered (undoing it would skip the newer name).
            out.setdefault(label, view)
    return {label: view for label, view in out.items() if view is not None}


def undo_naming(
    session: Session,
    event_id: uuid.UUID,
    *,
    operator: str,
    user_id: uuid.UUID | None,
    idempotency_key: str,
    run_id: uuid.UUID | None,
    allow_decision: bool,
    merge_children: frozenset[uuid.UUID] | None = None,
) -> UndoNamingOutcome:
    """Undo one rename: restore the old name and revoke its ASSIGN, or refuse.

    ``run_id`` is the recording the undo is asked from (it must be the one the
    rename was made in) or None (the Speakers page or the CLI). A rename that
    wrote an ASSIGN is undone only where ``allow_decision`` holds, because the
    revoke writes that recording's ledger and the caller must hold its lock.

    A rename an inline merge made (#856) is undone only with that merge:
    ``merge_children`` is the merge's child rulings, which the merge undo has
    already checked and revoked in this transaction, so this neither checks
    nor revokes the rename's ASSIGN again and does not count the other
    children as a later use of the name. Without it, the undo is refused
    while any of the merge's rulings is live.
    """
    _check_operator(operator)
    event = name_event(session, event_id)

    def replayed(previous: SpeakerNameEvent) -> UndoNamingOutcome:
        return UndoNamingOutcome(
            event_id=event.id,
            undo_event_id=previous.id,
            speaker_id=event.speaker_id,
            restored_name=event.old_name,
            replaced_name=event.new_name,
            run_id=event.pipeline_run_id,
            other_recordings=len(event.affected_run_ids),
            replay=True,
        )

    previous = _voiding(session, event_id)
    if previous is not None:
        return replayed(previous)
    check = _undo_check(
        session,
        event,
        run_id,
        allow_decision=allow_decision,
        merge_children=merge_children,
        lock=True,
    )
    if check.refusal is not None:
        # A concurrent undo of the same rename may have committed while this
        # one waited for the speaker lock: it is a replay, not drift.
        previous = _voiding(session, event_id)
        if previous is not None:
            return replayed(previous)
        raise check.refusal
    speaker, decision = check.speaker, check.decision
    assert speaker is not None
    name = event.new_name
    plan = NamingPlan(
        run_id=event.pipeline_run_id,
        label=event.diarization_label,
        name=event.old_name,
        action="rename",
        speaker_id=speaker.id,
        old_name=name,
        placeholder=False,
        others=tuple(
            OtherRecording(uuid.UUID(r), "", "") for r in event.affected_run_ids
        ),
        assets=(),
        fingerprint="",
    )
    before_index = _index_before(session, speaker, plan)
    try:
        rename_speaker(session, speaker.id, event.old_name)
    except RosterConflictError as exc:
        raise UndoDriftError(
            f"Can't undo: another voice is now called {event.old_name}."
        ) from exc
    if decision is not None:
        _append_revoke(
            session,
            original=decision,
            operator=operator,
            idempotency_key=undo_key(decision.id),
            user_id=user_id,
        )
    # The undone event recorded whether it named a placeholder: undoing a
    # first naming makes the voice unnamed again, and undoing any other rename
    # leaves a person (a rename back to "Voice N" backfilled as a placeholder
    # by 0079 included).
    speaker.is_placeholder = event.placeholder
    undo = SpeakerNameEvent(
        speaker_id=speaker.id,
        kind=SpeakerNameEventKind.UNDO.value,
        old_name=name,
        new_name=event.old_name,
        voids_event_id=event.id,
        pipeline_run_id=event.pipeline_run_id,
        diarization_label=event.diarization_label,
        placeholder=event.placeholder,
        affected_run_ids=list(event.affected_run_ids),
        operator=operator,
        user_id=user_id,
        idempotency_key=idempotency_key,
    )
    session.add(undo)
    session.flush()
    index_speakers.relabel(session, before_index)
    restored, regenerated = _asset_report(session, event)
    return UndoNamingOutcome(
        event_id=event.id,
        undo_event_id=undo.id,
        speaker_id=speaker.id,
        restored_name=event.old_name,
        replaced_name=name,
        run_id=event.pipeline_run_id,
        other_recordings=len(event.affected_run_ids),
        replay=False,
        assets_restored=restored,
        assets_regenerated=regenerated,
    )


def undo_asset_text(session: Session, event: SpeakerNameEvent) -> str | None:
    """What undoing ``event`` did to summaries and topic lists, read now."""
    restored, regenerated = _asset_report(session, event)
    return _asset_words(restored, regenerated)


def asset_report_text(outcome: UndoNamingOutcome) -> str | None:
    """What an undo did to summaries and topic lists, in plain words, or None."""
    return _asset_words(outcome.assets_restored, outcome.assets_regenerated)


def _asset_words(restored: int, regenerated: int) -> str | None:
    parts = []
    if restored:
        parts.append(
            "1 summary or topic list is up to date again."
            if restored == 1
            else f"{restored} summaries or topic lists are up to date again."
        )
    if regenerated:
        parts.append(
            "1 summary or topic list was made again under the new name, so it is out of date now."
            if regenerated == 1
            else f"{regenerated} summaries or topic lists were made again under the new name,"
            " so they are out of date now."
        )
    return " ".join(parts) or None


def _asset_report(session: Session, event: SpeakerNameEvent) -> tuple[int, int]:
    """Check the undo against the rename's asset snapshot.

    An asset that was up to date before the rename and has not been made again
    since is up to date again once the names are back (its hash matches the
    restored source): that is the restore, and it needs no write. One made again
    under the new name since was superseded; the new one stays as made, so it
    is out of date after the undo, which is honest. Returns ``(restored,
    regenerated)`` counts over the snapshot's up-to-date assets.
    """
    snapshot = [entry for entry in event.asset_snapshot if entry.get("fresh")]
    if not snapshot:
        return 0, 0
    now = {
        state.asset_id: state
        for state in _asset_states(session, {uuid.UUID(str(e["run"])) for e in snapshot})
    }
    restored = regenerated = 0
    for entry in snapshot:
        state = now.get(uuid.UUID(str(entry["asset"])))
        if state is None:
            regenerated += 1
        elif state.fresh:
            restored += 1
    return restored, regenerated
