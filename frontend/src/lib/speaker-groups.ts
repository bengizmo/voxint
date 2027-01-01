/**
 * Group the roster for the editor's speaker pickers (audit P3).
 *
 * "In this recording" lists the people this transcript already shows: a
 * voice's resolved speaker, or a line's own speaker override. "Named people"
 * lists everyone else on the roster except unnamed placeholder voices
 * ("Voice N", created automatically for other recordings), which would read
 * as this recording's voices. Pure functions, tested with vitest.
 */
import { sampleProblemOf } from "./sample-problems";
import type { LabelStateShape } from "./speaker-bands";

export interface PickerSpeaker {
  id: string;
  displayName: string;
  // An unnamed auto-enrolled voice; the server's naming rule decides.
  placeholder?: boolean;
  // Set on a row that only holds its number in the line menu (a voice ruled
  // out or given to someone, delta D2): the row can't be chosen, and this is
  // the short note its 1-9 key shows instead.
  unavailable?: string;
  // Secondary text after the name, so two rows that read alike never look
  // the same (#880): where an auto-saved voice is saved, or that a row is a
  // speakers-list name and not this recording's voice.
  hint?: string;
  // Another name the row answers to when typed: an auto-saved voice's
  // speakers-list name, which its hint shows (#880).
  alias?: string;
}

// The heading for the people this transcript already shows.
export const IN_THIS_RECORDING = "In this recording";

// The hint a speakers-list row carries when a voice here reads the same.
export const SPEAKERS_LIST_HINT = "in your speakers list";

export interface SpeakerGroup<S extends PickerSpeaker = PickerSpeaker> {
  heading: string;
  speakers: S[];
}

// Resolutions whose label shows its speaker's name (the server's
// label_display_name rule).
export const NAMED_RESOLUTIONS: ReadonlySet<string> = new Set([
  "human_assign",
  "grounded_cosine",
  "auto_enroll",
]);

// The word the server adds to a roster voice's shown name while another voice
// in the same recording reads the same (#846): "Voice 2 (saved voice)".
const SAVED_VOICE_SUFFIX = " (saved voice)";

/**
 * The name a label's own lines show (no per-line override): the server's
 * displayName for a voice that resolves to a named speaker, qualifier
 * included, else the stored speaker name. A line showing anything else is a
 * per-line override. Without a clash this is exactly the speaker's name.
 */
export function labelLineName(state: LabelStateShape): string | null {
  return NAMED_RESOLUTIONS.has(state.resolution) && state.speakerName != null
    ? state.displayName
    : state.speakerName;
}

/**
 * The roster id a line's shown name stands for, for payloads without line
 * ids only, and never a guess. The name must match a roster speaker exactly,
 * and when it ends in "(saved voice)" the name without that tail must not be
 * a different speaker: either could be the one shown, since a clash adds the
 * tail and a name stored before such names were refused can carry it (#846).
 */
export function rosterIdForShownName(
  idByName: ReadonlyMap<string, string>,
  shown: string,
): string | null {
  const exact = idByName.get(shown);
  if (exact === undefined) return null;
  if (shown.endsWith(SAVED_VOICE_SUFFIX)) {
    const base = idByName.get(shown.slice(0, -SAVED_VOICE_SUFFIX.length));
    if (base !== undefined && base !== exact) return null;
  }
  return exact;
}

export interface LineSpeakerIds {
  wordRangeSpeakerId: string | null;
  segmentSpeakerId?: string | null;
}

/**
 * The speaker id a line's own override names: the piece's word-range
 * override, else the whole-line override. null means the line follows its
 * label; undefined means the payload predates segmentSpeakerId and only the
 * shown name can tell.
 */
export function overrideSpeakerId(line: LineSpeakerIds): string | null | undefined {
  if (line.wordRangeSpeakerId) return line.wordRangeSpeakerId;
  return line.segmentSpeakerId;
}

/** Whether a voice's name here differs from its speaker's stored name: an
 *  unnamed auto-saved voice shows its own "Voice N" (#880), and a clashing
 *  name carries "(saved voice)" (#846). */
function renamedHere(state: LabelStateShape): boolean {
  return Boolean(state.unnamedSaved || state.displayQualifier);
}

/**
 * The voice here that shows each speaker under another name than their
 * stored one (see renamedHere), by id. A picker row for that speaker shows
 * the name this recording uses, so two rows never read the same for
 * different people.
 */
function shownStatesHere(labelStates: readonly LabelStateShape[]): Map<string, LabelStateShape> {
  const shown = new Map<string, LabelStateShape>();
  for (const state of labelStates) {
    if (
      state.speakerId && state.speakerName != null && NAMED_RESOLUTIONS.has(state.resolution)
      && renamedHere(state) && !shown.has(state.speakerId)
    ) {
      shown.set(state.speakerId, state);
    }
  }
  return shown;
}

/** A speaker as a voice here shows them: an unnamed auto-saved voice by its
 *  own "Voice N" (#880), with where it was saved when that is another
 *  recording and never its stored name (#935), a clashing name with its
 *  "(saved voice)" mark (#846). */
function asShownHere<S extends PickerSpeaker>(person: S, state: LabelStateShape): S {
  if (!renamedHere(state)) return person;
  return {
    ...person,
    displayName: state.displayName,
    ...(state.unnamedSaved && state.savedFrom ? { hint: `same voice as ${state.savedFrom}` } : {}),
    // Typing its stored name still finds it (the Speakers page shows that
    // name), and a row here that reads the same makes Enter ask: a search
    // key only, never shown (#935).
    ...(state.unnamedSaved && state.speakerSearchName ? { alias: state.speakerSearchName } : {}),
  };
}

/** The name a row reads as, without an unnamed voice's "(no name yet)". */
export function rowNameKey(displayName: string): string {
  return displayName.replace(/ \(no name yet\)$/, "").toLowerCase();
}

/** Mark a speakers-list row that reads like a row in this recording (worker
 *  L4): a person really called "Voice 6" next to a voice here shown as
 *  "Voice 6". */
function markListedClashes<S extends PickerSpeaker>(here: readonly PickerSpeaker[], named: S[]): S[] {
  const shown = new Set(here.map((row) => rowNameKey(row.displayName)));
  return named.map((row) =>
    shown.has(rowNameKey(row.displayName)) && !row.unavailable
      ? { ...row, hint: SPEAKERS_LIST_HINT }
      : row,
  );
}

export function groupSpeakers<S extends PickerSpeaker>(
  speakers: readonly S[],
  labelStates: readonly LabelStateShape[],
  segments: readonly {
    speaker: string;
    label: string | null;
    wordRangeSpeakerId: string | null;
    segmentSpeakerId?: string | null;
  }[],
): SpeakerGroup<S>[] {
  const present = new Set<string>();
  for (const state of labelStates) {
    if (state.speakerId && NAMED_RESOLUTIONS.has(state.resolution)) present.add(state.speakerId);
  }
  // A line maps to its override's speaker by id. Only an older payload
  // without segmentSpeakerId falls back to names: a line showing another name
  // than its voice's is a per-line override and maps to the roster by that
  // name. Lines of unnamed voices never map by
  // name, so this recording's "Voice 2" cannot claim a roster "Voice 2". A
  // name two roster speakers share, or a placeholder's name, is ambiguous and
  // maps to no one.
  const shown = new Map(labelStates.map((state) => [state.label, state.displayName]));
  const nameCount = new Map<string, number>();
  for (const speaker of speakers) {
    nameCount.set(speaker.displayName, (nameCount.get(speaker.displayName) ?? 0) + 1);
  }
  const idByName = new Map(
    speakers
      .filter((speaker) => !speaker.placeholder && nameCount.get(speaker.displayName) === 1)
      .map((speaker) => [speaker.displayName, speaker.id]),
  );
  for (const segment of segments) {
    const byId = overrideSpeakerId(segment);
    if (byId) present.add(byId);
    if (byId !== undefined) continue;
    const voiceName = segment.label != null ? shown.get(segment.label) : undefined;
    if (voiceName !== undefined && segment.speaker !== voiceName) {
      const id = rosterIdForShownName(idByName, segment.speaker);
      if (id) present.add(id);
    }
  }
  const shownBy = shownStatesHere(labelStates);
  const inRecording = speakers
    .filter((speaker) => present.has(speaker.id))
    .map((speaker) => {
      const state = shownBy.get(speaker.id);
      return state === undefined ? speaker : asShownHere(speaker, state);
    });
  const named = markListedClashes(
    inRecording,
    speakers.filter((speaker) => !present.has(speaker.id) && !speaker.placeholder),
  );
  return [
    { heading: IN_THIS_RECORDING, speakers: inRecording },
    { heading: "Named people", speakers: named },
  ].filter((group) => group.speakers.length > 0);
}

/**
 * A key that changes only when the groups' content does, so the editor can
 * keep one array identity across verifies and edits and memoized rows skip
 * re-rendering.
 */
export function speakerGroupsKey(groups: readonly SpeakerGroup[]): string {
  return JSON.stringify(
    groups.map((group) => [
      group.heading,
      group.speakers.map((speaker) => [
        speaker.id,
        speaker.displayName,
        Boolean(speaker.placeholder),
        speaker.unavailable ?? null,
        speaker.hint ?? null,
        speaker.alias ?? null,
      ]),
    ]),
  );
}

// A picker choice that stands for one of this recording's unnamed voices, not
// a roster speaker: choosing it names the voice first (#872). Roster ids are
// UUIDs, so the prefix never collides with one.
const UNNAMED_VOICE_PREFIX = "voice:";

/** The diarization label an unnamed-voice choice stands for, else null. */
export function unnamedVoiceLabel(id: string): string | null {
  return id.startsWith(UNNAMED_VOICE_PREFIX) ? id.slice(UNNAMED_VOICE_PREFIX.length) : null;
}

/** The name an unnamed-voice choice shows, without "(no name yet)". */
export function unnamedVoiceName(
  groups: readonly SpeakerGroup<PickerSpeaker>[] | undefined,
  id: string,
): string {
  const shown = groups?.flatMap((group) => group.speakers).find((s) => s.id === id)?.displayName;
  return (shown ?? unnamedVoiceLabel(id) ?? id).replace(/ \(no name yet\)$/, "");
}

/**
 * The line and piece pickers' groups with this recording's unnamed voices
 * added under "In this recording", as "Voice 2 (no name yet)". A line or a
 * split piece can only go to a roster speaker, so picking one names the voice
 * through the shared naming path, then gives it the line or piece (#872,
 * #880). Only voices still waiting for a ruling are listed: one ruled "not a
 * person" or "can't tell" was decided already. A voice with no voice sample
 * to save (its sampleProblem) is left out too, because naming it would be
 * refused.
 */
export function withUnnamedVoices<S extends PickerSpeaker>(
  groups: readonly SpeakerGroup<S>[],
  labelStates: readonly LabelStateShape[],
): readonly SpeakerGroup<S | PickerSpeaker>[] {
  const voices: PickerSpeaker[] = labelStates
    .filter(
      (state) =>
        state.resolution === "unresolved" &&
        state.speakerId == null &&
        sampleProblemOf(state) == null,
    )
    .map((state) => ({
      id: `${UNNAMED_VOICE_PREFIX}${state.label}`,
      displayName: `${state.displayName} (no name yet)`,
    }));
  if (voices.length === 0) return groups;
  const here = groups.find((group) => group.heading === "In this recording");
  if (here) {
    return groups.map((group) =>
      group === here ? { heading: group.heading, speakers: [...group.speakers, ...voices] } : group,
    );
  }
  return [{ heading: "In this recording", speakers: voices }, ...groups];
}

/** The server's name for an unnamed label (humanize_label): SPEAKER_00 is "Voice 1". */
export function humanizeLabel(label: string): string {
  const match = /^SPEAKER_(\d+)$/.exec(label);
  return match ? `Voice ${Number(match[1]) + 1}` : label;
}

/**
 * One numbered place in the line menu (delta D2): a voice of this recording,
 * or a person on the roster. MediaEditor keeps the list for the whole
 * session, so a number never moves to someone else.
 */
export type LineMenuSlot =
  | { kind: "voice"; label: string; voice: string }
  | { kind: "person"; id: string; name: string };

/** The line menu's groups and the slots they fill. */
export interface LineMenu<S extends PickerSpeaker> {
  slots: readonly LineMenuSlot[];
  groups: SpeakerGroup<S | PickerSpeaker>[];
}

/** A voice still waiting for a ruling that a new name can save (it has a voice sample). */
export function nameableVoice(state: LabelStateShape): boolean {
  return state.resolution === "unresolved" && state.speakerId == null && sampleProblemOf(state) == null;
}

/**
 * The groups for the menus that give a line or a piece a speaker: the line's
 * "Assign speaker" menu (numbered for the 1-9 keys), the line popover and the
 * split-piece picker (#880). Membership depends on the voices alone, never on
 * a line's own speaker, so giving a line to someone moves no one (review H1).
 *
 * The rows fill `previous`, the slots from the session's earlier renders, so
 * a number keeps naming the same voice or person (delta D2). With no previous
 * slots the first render makes them, one per row it can show: "In this
 * recording" has the voices, in the order they first speak (voices with no
 * line after, in label order), each as the person it resolves to (once per
 * person) or as itself while it waits for a ruling and has a voice sample;
 * "Named people" has the rest of the roster in roster order, placeholders
 * left out. A voice ruled out before the session has no slot.
 *
 * A voice's slot shows the person it resolves to, or the voice itself as
 * "Voice 2 (no name yet)" while it waits for a ruling and can be named.
 * Otherwise the slot stays as a row that can't be chosen: "Voice 2, can't
 * tell", "Voice 2, not a person", or "Voice 2, given to Ada" when Ada already
 * has a row. A person who has no row (new on the roster, or no longer shown by
 * a voice) gets a new slot at the end, so only new rows add numbers.
 */
export function lineMenu<S extends PickerSpeaker>(
  previous: readonly LineMenuSlot[] | null,
  speakers: readonly S[],
  labelStates: readonly LabelStateShape[],
  segments: readonly { label: string | null }[],
): LineMenu<S> {
  const byId = new Map(speakers.map((speaker) => [speaker.id, speaker]));
  const stateOf = new Map(labelStates.map((state) => [state.label, state]));
  let slots: LineMenuSlot[];
  if (previous) {
    slots = [...previous];
  } else {
    const first = new Map<string, number>();
    segments.forEach((segment, index) => {
      if (segment.label != null && !first.has(segment.label)) first.set(segment.label, index);
    });
    const ordered = [...labelStates].sort((a, b) => {
      const fa = first.get(a.label) ?? Number.POSITIVE_INFINITY;
      const fb = first.get(b.label) ?? Number.POSITIVE_INFINITY;
      return fa - fb || a.label.localeCompare(b.label);
    });
    slots = [];
    const resolvedTo = new Set<string>();
    for (const state of ordered) {
      const person = state.speakerId != null && NAMED_RESOLUTIONS.has(state.resolution)
        ? byId.get(state.speakerId)
        : undefined;
      if (nameableVoice(state)) {
        slots.push({ kind: "voice", label: state.label, voice: state.displayName });
      } else if (person && !resolvedTo.has(person.id)) {
        resolvedTo.add(person.id);
        slots.push({ kind: "voice", label: state.label, voice: humanizeLabel(state.label) });
      }
    }
    for (const speaker of speakers) {
      if (!speaker.placeholder && !resolvedTo.has(speaker.id)) {
        slots.push({ kind: "person", id: speaker.id, name: speaker.displayName });
      }
    }
  }
  // A voice that can be named now but has no slot (it had no voice sample
  // when the slots were made) joins the voices.
  const slotted = new Set(slots.map((slot) => (slot.kind === "voice" ? `voice:${slot.label}` : slot.id)));
  for (const state of labelStates) {
    if (nameableVoice(state) && !slotted.has(`${UNNAMED_VOICE_PREFIX}${state.label}`)) {
      const at = slots.findIndex((slot) => slot.kind === "person");
      const slot: LineMenuSlot = { kind: "voice", label: state.label, voice: state.displayName };
      if (at < 0) slots.push(slot);
      else slots.splice(at, 0, slot);
    }
  }
  const personSlots = new Set(slots.flatMap((slot) => (slot.kind === "person" ? [slot.id] : [])));
  const shown = new Set<string>();
  const here: (S | PickerSpeaker)[] = [];
  for (const slot of slots) {
    if (slot.kind !== "voice") continue;
    const state = stateOf.get(slot.label);
    const id = `${UNNAMED_VOICE_PREFIX}${slot.label}`;
    if (!state) continue;
    if (nameableVoice(state)) {
      here.push({ id, displayName: `${state.displayName} (no name yet)` });
      continue;
    }
    const person = state.speakerId != null && NAMED_RESOLUTIONS.has(state.resolution)
      ? byId.get(state.speakerId)
      : undefined;
    if (person && !shown.has(person.id) && !personSlots.has(person.id)) {
      shown.add(person.id);
      // The person reads as this recording shows them: an unnamed auto-saved
      // voice by its own "Voice N" (#880), a clashing name with its
      // "(saved voice)" mark (#846).
      here.push(asShownHere(person, state));
      continue;
    }
    const givenTo = state.speakerId != null && NAMED_RESOLUTIONS.has(state.resolution)
      ? (renamedHere(state) ? state.displayName : (person?.displayName ?? state.speakerName))
      : null;
    here.push(heldVoiceRow(id, slot.voice, state, givenTo));
  }
  const named: (S | PickerSpeaker)[] = [];
  for (const slot of slots) {
    if (slot.kind !== "person") continue;
    const person = byId.get(slot.id);
    if (person) {
      shown.add(person.id);
      named.push(person);
    } else {
      named.push({
        id: `gone:${slot.id}`,
        displayName: `${slot.name}, no longer listed`,
        unavailable: `${slot.name} is no longer on the list of people, so this key does nothing.`,
      });
    }
  }
  for (const speaker of speakers) {
    if (!speaker.placeholder && !shown.has(speaker.id)) {
      shown.add(speaker.id);
      slots.push({ kind: "person", id: speaker.id, name: speaker.displayName });
      named.push(speaker);
    }
  }
  return {
    slots,
    groups: [
      { heading: "In this recording", speakers: here },
      { heading: "Named people", speakers: markListedClashes(here, named) },
    ].filter((group) => group.speakers.length > 0),
  };
}

// The row that holds a voice's number once it can't be chosen (delta D2).
function heldVoiceRow(
  id: string,
  voice: string,
  state: LabelStateShape,
  givenTo: string | null,
): PickerSpeaker {
  if (state.resolution === "human_unknown") {
    return { id, displayName: `${voice}, can't tell`, unavailable: `${voice} is marked Can't tell, so this key does nothing.` };
  }
  if (state.resolution === "human_exclude") {
    return { id, displayName: `${voice}, not a person`, unavailable: `${voice} is marked Not a person, so this key does nothing.` };
  }
  if (givenTo != null) {
    return { id, displayName: `${voice}, given to ${givenTo}`, unavailable: `${voice} was given to ${givenTo}. Choose ${givenTo} in this menu instead.` };
  }
  if (sampleProblemOf(state) != null) {
    return { id, displayName: `${voice}, no voice sample`, unavailable: `${voice} has no voice sample to save, so this key does nothing.` };
  }
  return { id, displayName: `${voice}, can't be chosen`, unavailable: `${voice} can't be chosen here, so this key does nothing.` };
}

/** lineMenu's groups for one render, with no earlier slots. */
export function lineMenuGroups<S extends PickerSpeaker>(
  speakers: readonly S[],
  labelStates: readonly LabelStateShape[],
  segments: readonly { label: string | null }[],
): SpeakerGroup<S | PickerSpeaker>[] {
  return lineMenu(null, speakers, labelStates, segments).groups;
}

/**
 * The line menu's choices in the order it lists them (#880): the `1`-`9`
 * keys pick the first nine, and the menu shows each one's number. With
 * lineMenu's session slots a number keeps its row on every line and through
 * every ruling; only a new row adds a number, at the end (delta D2).
 */
export function numberedChoices<S extends PickerSpeaker>(
  groups: readonly SpeakerGroup<S>[],
): readonly S[] {
  return groups.flatMap((group) => group.speakers);
}

/**
 * How a picked speaker reads in a toast or a confirm, the way its picker row
 * read (#880): the row's name, "(saved voice)" mark included, and ", in your
 * speakers list" when it is a speakers-list name that reads like a voice
 * here. A speaker no row lists (another recording's voice) gets the same
 * mark when a row here reads like it.
 */
export function pickedName(
  groups: readonly SpeakerGroup<PickerSpeaker>[] | undefined,
  speakers: readonly PickerSpeaker[],
  id: string,
  separator = ", ",
): string | null {
  const rows = groups?.flatMap((group) => group.speakers) ?? [];
  const row = rows.find((s) => s.id === id);
  if (row) {
    return row.hint === SPEAKERS_LIST_HINT ? `${row.displayName}${separator}${SPEAKERS_LIST_HINT}` : row.displayName;
  }
  const stored = speakers.find((s) => s.id === id)?.displayName;
  if (stored === undefined) return null;
  const key = rowNameKey(stored);
  return rows.some((s) => rowNameKey(s.displayName) === key)
    ? `${stored}${separator}${SPEAKERS_LIST_HINT}`
    : stored;
}
