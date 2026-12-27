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
}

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
  const inRecording = speakers.filter((speaker) => present.has(speaker.id));
  const named = speakers.filter((speaker) => !present.has(speaker.id) && !speaker.placeholder);
  return [
    { heading: "In this recording", speakers: inRecording },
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
      group.speakers.map((speaker) => [speaker.id, speaker.displayName, Boolean(speaker.placeholder)]),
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

/**
 * The groups for the menus that give a line or a piece a speaker: the line's
 * "Assign speaker" menu (numbered for the 1-9 keys), the line popover and the
 * split-piece picker (#880). Unlike groupSpeakers, membership depends on the
 * voices alone, never on a line's own speaker, so giving a line to someone
 * moves no one and a number keeps naming the same person (review H1).
 *
 * "In this recording" has one row per voice, in the order the voices first
 * speak (voices with no line after, in label order): the person a voice
 * resolves to, or the voice itself as "Voice 2 (no name yet)" while it waits
 * for a ruling and has a voice sample (withUnnamedVoices' rule). Naming a
 * voice keeps its row in place. "Named people" is the rest of the roster in
 * roster order, placeholders left out. A voice ruled "not a person" or
 * "can't tell" has no row.
 */
export function lineMenuGroups<S extends PickerSpeaker>(
  speakers: readonly S[],
  labelStates: readonly LabelStateShape[],
  segments: readonly { label: string | null }[],
): SpeakerGroup<S | PickerSpeaker>[] {
  const first = new Map<string, number>();
  segments.forEach((segment, index) => {
    if (segment.label != null && !first.has(segment.label)) first.set(segment.label, index);
  });
  const ordered = [...labelStates].sort((a, b) => {
    const fa = first.get(a.label) ?? Number.POSITIVE_INFINITY;
    const fb = first.get(b.label) ?? Number.POSITIVE_INFINITY;
    return fa - fb || a.label.localeCompare(b.label);
  });
  const byId = new Map(speakers.map((speaker) => [speaker.id, speaker]));
  const seen = new Set<string>();
  const here: (S | PickerSpeaker)[] = [];
  for (const state of ordered) {
    if (state.speakerId != null && NAMED_RESOLUTIONS.has(state.resolution)) {
      const speaker = byId.get(state.speakerId);
      if (speaker && !seen.has(speaker.id)) {
        seen.add(speaker.id);
        here.push(speaker);
      }
    } else if (state.resolution === "unresolved" && state.speakerId == null && sampleProblemOf(state) == null) {
      here.push({ id: `${UNNAMED_VOICE_PREFIX}${state.label}`, displayName: `${state.displayName} (no name yet)` });
    }
  }
  const named = speakers.filter((speaker) => !seen.has(speaker.id) && !speaker.placeholder);
  return [
    { heading: "In this recording", speakers: here },
    { heading: "Named people", speakers: named },
  ].filter((group) => group.speakers.length > 0);
}

/**
 * The line menu's choices in the order it lists them (#880): the `1`-`9`
 * keys pick the first nine, and the menu shows each one's number. With
 * lineMenuGroups the order is the same on every line and survives line-level
 * writes; only a voice-level ruling (a voice ruled out, or given to someone
 * listed under "Named people") changes it, and the menu shows the new
 * numbers.
 */
export function numberedChoices<S extends PickerSpeaker>(
  groups: readonly SpeakerGroup<S>[],
): readonly S[] {
  return groups.flatMap((group) => group.speakers);
}
