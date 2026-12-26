/**
 * Group the roster for the editor's speaker pickers (audit P3).
 *
 * "In this recording" lists the people this transcript already shows: a
 * voice's resolved speaker, or a line's own speaker override. "Named people"
 * lists everyone else on the roster except unnamed placeholder voices
 * ("Voice N", created automatically for other recordings), which would read
 * as this recording's voices. Pure functions, tested with vitest.
 */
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

export function groupSpeakers<S extends PickerSpeaker>(
  speakers: readonly S[],
  labelStates: readonly LabelStateShape[],
  segments: readonly {
    speaker: string;
    label: string | null;
    wordRangeSpeakerId: string | null;
  }[],
): SpeakerGroup<S>[] {
  const present = new Set<string>();
  for (const state of labelStates) {
    if (state.speakerId && NAMED_RESOLUTIONS.has(state.resolution)) present.add(state.speakerId);
  }
  // A line showing another name than its voice's is a per-line override; it
  // maps to the roster by that name. Lines of unnamed voices never map by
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
    if (segment.wordRangeSpeakerId) present.add(segment.wordRangeSpeakerId);
    const voiceName = segment.label != null ? shown.get(segment.label) : undefined;
    if (voiceName !== undefined && segment.speaker !== voiceName) {
      const id = idByName.get(segment.speaker);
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
