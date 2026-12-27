/**
 * Voices that can't be saved as a new person (#880 item 6).
 *
 * Naming a voice as a new person stores a voice sample of it. The server
 * sends `sampleProblem` on each voice: a code when the voice has no usable
 * sample, else null, by the same test naming runs
 * (voxint.speakers.sample_problems). The console uses it to leave Create out
 * and say why before a name is typed. The sentences match the server's, which
 * a contract test pins (tests/contracts/test_sample_problem_copy.py).
 */
import type { LabelStateShape } from "./speaker-bands";

export const SAMPLE_PROBLEM_TEXT: Readonly<Record<string, string>> = {
  too_short: "Every turn of this voice is too short to take a voice sample from.",
  noisy: "Every turn of this voice has too much background noise to take a voice sample from.",
  short_or_noisy: "Every turn of this voice is too short or too noisy to take a voice sample from.",
  overlapped: "Every turn of this voice overlaps someone else's speech, so Voxint has no clean sample of it.",
  no_samples_in_recording: "Voxint took no voice samples from this recording.",
  no_sample: "Voxint has no voice sample of this voice.",
  unusable: "Voxint couldn't get a usable voice sample from this voice.",
};

// A payload from before #880 has no sampleProblem: the match reasons that
// mean the same thing stand in (#872's rule).
const LEGACY_REASON_CODES: Readonly<Record<string, string>> = {
  no_eligible_turns: "no_sample",
  degenerate_centroid: "unusable",
};

type SampleFields = Pick<LabelStateShape, "matchReason"> & { sampleProblem?: string | null };

/** The voice's sample problem code, or null when it has a voice sample. */
export function sampleProblemOf(state: SampleFields): string | null {
  if (state.sampleProblem !== undefined) return state.sampleProblem;
  return state.matchReason != null ? (LEGACY_REASON_CODES[state.matchReason] ?? null) : null;
}

/**
 * Whether a typed new name can save this voice as a new person. A voice
 * already saved as an unnamed placeholder ("Voice 3") is renamed in place and
 * needs no sample; any other new name does.
 */
export function canSaveAsNewPerson(
  state: SampleFields & Pick<LabelStateShape, "speakerId">,
  speakers: readonly { id: string; placeholder?: boolean }[],
): boolean {
  if (sampleProblemOf(state) == null) return true;
  return state.speakerId != null && speakers.some((s) => s.id === state.speakerId && s.placeholder);
}

/**
 * The card's note for a voice that can't be saved as a new person.
 * `anotherNameable`: some other voice of the recording can still be named, so
 * naming it first gives this card someone to choose (delta D3).
 */
export function noSampleNote(code: string, someoneNamed: boolean, anotherNameable: boolean): string {
  const reason = SAMPLE_PROBLEM_TEXT[code] ?? SAMPLE_PROBLEM_TEXT.no_sample;
  if (someoneNamed) {
    return `${reason} This voice can't be saved as a new person, so choose someone already named, or choose Can't tell.`;
  }
  return anotherNameable
    ? `${reason} This voice can't be saved as a new person. Choose Can't tell, or name another voice first and then choose that person here.`
    : `${reason} This voice can't be saved as a new person, so choose Can't tell.`;
}
