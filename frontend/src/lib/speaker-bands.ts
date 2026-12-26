export interface LabelStateShape {
  label: string;
  // This recording's name for the voice, by the server's transcript rule
  // (label_display_name): the person's name, or "Voice N" while unnamed.
  displayName: string;
  paletteIndex: number | null;
  turnCount: number;
  totalSeconds: number;
  resolution: string;
  speakerId: string | null;
  speakerName: string | null;
  cosineConfidence: number | null;
  cosineSpeakerId: string | null;
  cosineSpeakerName: string | null;
  cosineGrounded: boolean;
  llmHintName: string | null;
  band: string | null;
  bandReason: string | null;
  candidatePromptAllowed: boolean;
  candidateSpeakerId: string | null;
  candidateSpeakerName: string | null;
  matchDecision: string | null;
  matchReason: string | null;
  matchSimilarity: number | null;
  matchMargin: number | null;
  matchVoteAgreement: number | null;
  matchEligibleSeconds: number;
  // A self-introduction heard in this voice's own lines (#833), or null. The
  // server's rule decides; see lib/heard-name.ts for when the card shows it.
  heardName?: HeardNameShape | null;
  // A word the console adds to the voice's name when two voices in this
  // recording read the same (#846): "saved voice" on the auto-saved one.
  displayQualifier?: string | null;
  // When the suggested match is another recording's unnamed auto-saved voice
  // (#872), that recording's name: "Voice 3" alone would read as this
  // recording's own Voice 3. Null for a named person or a voice saved from
  // this recording.
  candidateFromRecording?: string | null;
}

export interface HeardQuote {
  before: string;
  name: string;
  after: string;
}

export interface HeardNameShape {
  name: string;
  // The words around the introduction, from the correction or the raw ASR text,
  // in three pieces (an ellipsis where clipped): pieces, not offsets, because
  // Python and JS index strings differently.
  quote: HeardQuote;
  start: number;
  // The line it was heard in: its parent segment, plus the word offset of a
  // split piece (null on a whole line).
  segmentId: string;
  wordStart: number | null;
  // The line's text as the editor showed it when the server looked.
  lineText: string;
  // Why the card shows the line without the button, or null for the button.
  blocked: "name_taken" | "name_unavailable" | "voice_match" | "voice_agrees" | null;
  // The voice is an auto-saved "Voice N": the chip renames it, after a
  // confirm that names the other recordings it is in.
  placeholder?: boolean;
}

export type Group = "needsYou" | "tooShort" | "matchedAutomatically" | "yourRulings";

export const TOO_SHORT_REASONS: ReadonlySet<string> = new Set([
  "too_few_turns",
  "too_little_speech",
  "no_eligible_turns",
]);

export function isHumanRuling(state: LabelStateShape): boolean {
  return ["human_assign", "human_exclude", "human_unknown"].includes(state.resolution);
}

export function isConfirmable(state: LabelStateShape): boolean {
  return (
    !isHumanRuling(state) &&
    state.candidateSpeakerId !== null &&
    state.candidatePromptAllowed
  );
}

export function isAmbiguous(state: LabelStateShape): boolean {
  return !isHumanRuling(state) && state.band === "review" && !state.candidatePromptAllowed;
}

export function groupOf(state: LabelStateShape): Group {
  if (isHumanRuling(state)) {
    return "yourRulings";
  }
  if (state.resolution === "grounded_cosine") {
    return "matchedAutomatically";
  }
  if (state.resolution === "auto_enroll") {
    return isConfirmable(state) ? "needsYou" : "matchedAutomatically";
  }
  if (!isConfirmable(state) && state.matchReason !== null && TOO_SHORT_REASONS.has(state.matchReason)) {
    return "tooShort";
  }
  return "needsYou";
}

export interface RailPartition {
  needsYou: LabelStateShape[];
  tooShort: LabelStateShape[];
  matchedAutomatically: LabelStateShape[];
  yourRulings: LabelStateShape[];
}

function needsYouRank(state: LabelStateShape): number {
  if (isConfirmable(state) && state.resolution === "unresolved") {
    return 0;
  }
  if (isConfirmable(state) && state.resolution === "auto_enroll") {
    return 1;
  }
  if (isAmbiguous(state)) {
    return 2;
  }
  return 3;
}

export function partition(states: LabelStateShape[]): RailPartition {
  const result: RailPartition = {
    needsYou: [],
    tooShort: [],
    matchedAutomatically: [],
    yourRulings: [],
  };

  for (const state of states) {
    result[groupOf(state)].push(state);
  }

  result.needsYou.sort(
    (left, right) => needsYouRank(left) - needsYouRank(right) || left.label.localeCompare(right.label),
  );
  result.tooShort.sort((left, right) => left.label.localeCompare(right.label));
  result.matchedAutomatically.sort((left, right) => left.label.localeCompare(right.label));
  result.yourRulings.sort((left, right) => left.label.localeCompare(right.label));
  return result;
}

export interface Headline {
  title: string;
  detail: string;
  linkSpeakerId: string | null;
  /** The title names this voice's own speaker, so its "(saved voice)" mark
   *  belongs after it (#846). */
  namesVoice?: boolean;
}

function voiceName(name: string | null): string {
  return name ?? "this voice";
}

/** How a card names its suggested match: "an unnamed voice from <recording>"
 *  for another recording's unnamed saved voice (#872), else its name. */
export function suggestionName(state: LabelStateShape): string {
  return state.candidateFromRecording
    ? `an unnamed voice from ${state.candidateFromRecording}`
    : voiceName(state.candidateSpeakerName);
}

/** The voice's own name as the transcript shows it, "(saved voice)" mark
 *  included when two voices in the recording would read the same (#846). */
function shownVoiceName(state: LabelStateShape): string {
  const name = voiceName(state.speakerName);
  return state.displayQualifier ? `${name} (${state.displayQualifier})` : name;
}

export function headline(state: LabelStateShape): Headline {
  if (isConfirmable(state) && state.resolution === "unresolved") {
    return {
      title: `Possibly ${suggestionName(state)}`,
      detail: state.bandReason ?? "Not strong enough to confirm without your check.",
      linkSpeakerId: state.candidateSpeakerId,
    };
  }
  if (isConfirmable(state) && state.resolution === "auto_enroll") {
    return {
      title: `Possibly ${suggestionName(state)}`,
      detail: `Saved as ${shownVoiceName(state)} for now. Confirm if this is ${suggestionName(state)}.`,
      linkSpeakerId: state.candidateSpeakerId,
    };
  }
  if (isAmbiguous(state)) {
    return {
      title: "Similar voices found",
      detail: "Two known speakers sound close to this voice. Listen, then choose.",
      linkSpeakerId: null,
    };
  }
  if (state.resolution === "grounded_cosine") {
    return {
      title: `Shown as ${voiceName(state.speakerName)}`,
      namesVoice: true,
      detail: "Matched by voice.",
      linkSpeakerId: state.speakerId,
    };
  }
  if (state.resolution === "auto_enroll") {
    return {
      title: `Saved as ${voiceName(state.speakerName)}`,
      namesVoice: true,
      detail: "Saved automatically so Voxint can recognise this voice later. To name them, choose Change and type their name.",
      linkSpeakerId: state.speakerId,
    };
  }
  if (state.resolution === "human_assign") {
    return {
      title: voiceName(state.speakerName),
      namesVoice: true,
      detail: "Your ruling.",
      linkSpeakerId: state.speakerId,
    };
  }
  if (state.resolution === "human_exclude") {
    return { title: "Left out", detail: "Your ruling: not a person.", linkSpeakerId: null };
  }
  if (state.resolution === "human_unknown") {
    return { title: "Could not tell", detail: "Your ruling.", linkSpeakerId: null };
  }
  return {
    title: "Who is this?",
    detail: state.bandReason ?? "Not enough evidence to suggest a speaker.",
    linkSpeakerId: null,
  };
}

export type Coverage = { kind: "not_run" } | { kind: "no_roster" } | { kind: "ok" };

export function coverage(states: LabelStateShape[]): Coverage {
  if (states.length > 0 && states.every((state) => state.matchDecision === null)) {
    return { kind: "not_run" };
  }
  if (
    states.some((state) => state.matchReason === "no_roster") &&
    !states.some((state) => state.candidateSpeakerId !== null)
  ) {
    return { kind: "no_roster" };
  }
  return { kind: "ok" };
}

export function summary(rail: RailPartition, matchCoverage: Coverage): string {
  const needsYou = rail.needsYou.length + rail.tooShort.length;
  if (needsYou === 0) {
    return "Every voice has a ruling.";
  }
  if (matchCoverage.kind === "not_run") {
    return "Voice matching did not run on this recording.";
  }
  if (matchCoverage.kind === "no_roster") {
    return "No known speakers were on your roster when this recording was matched. Add people below so Voxint can recognise their voices on later recordings.";
  }
  const short = rail.tooShort.length
    ? `, ${rail.tooShort.length} with very little speech`
    : "";
  return `${needsYou} voice${needsYou === 1 ? "" : "s"} need${needsYou === 1 ? "s" : ""} you${short}. ${rail.matchedAutomatically.length} matched automatically.`;
}

export interface WhyExplanation {
  /** Plain sentences for anyone. */
  summary: string;
  /** The raw evidence numbers, shown under a "Details" disclosure. */
  details: string[];
}

function evidenceDetails(state: LabelStateShape, oneKnown: boolean): string[] {
  const details: string[] = [];
  const similarity = state.matchSimilarity ?? state.cosineConfidence;
  if (similarity !== null) {
    details.push(`Voice similarity: ${similarity.toFixed(2)}`);
  }
  if (state.matchMargin !== null) {
    details.push(`Lead over the next closest person: ${state.matchMargin.toFixed(2)}`);
  } else if (oneKnown) {
    details.push("Lead over the next closest person: none, Voxint knew only one person then");
  }
  if (state.matchVoteAgreement !== null) {
    details.push(`Agreement across this voice's speech: ${state.matchVoteAgreement.toFixed(2)}`);
  }
  return details;
}

/**
 * Explain a card's match outcome in plain words, from the evidence recorded
 * when the recording was processed. Nothing here changes a threshold.
 *
 * The "no match" sentences follow the reason code stored then (the first
 * check the voice failed at that time: similarity, then lead, then
 * agreement), so they speak in the past tense: the roster and the gates may
 * have changed since, and a later recalibration can make a different check
 * the blocker today. The Details numbers are the recorded ones. The
 * confirmable and "two people sound close" cases follow the live band, which
 * applies today's gates to those recorded numbers.
 */
export function whyExplanation(state: LabelStateShape): WhyExplanation | null {
  // A recorded comparison with no lead means the roster held one person; a run
  // with no match row at all says nothing about the roster.
  const compared = state.matchDecision === "accepted" || state.matchDecision === "rejected";
  const oneKnown = compared && state.matchMargin === null;
  const details = evidenceDetails(state, oneKnown);
  const name = state.candidateSpeakerName === null ? null : suggestionName(state);
  const explain = (summary: string): WhyExplanation => ({ summary, details });

  if (isAmbiguous(state)) {
    return explain("Two people Voxint knows sound close to this voice. Listen, then choose.");
  }
  if (isConfirmable(state)) {
    return explain(
      state.band === "auto_attribute"
        ? `This voice sounds very like ${voiceName(name)}. Confirm it to be sure.`
        : `This voice sounds like ${voiceName(name)}, but not clearly enough for Voxint to name them without your check.`,
    );
  }
  switch (state.matchReason) {
    case "no_roster":
      return explain(
        "When this recording was processed, Voxint didn't know anyone yet, so there was no one to compare this voice with.",
      );
    case "too_few_turns":
    case "too_little_speech":
    case "no_eligible_turns":
      return explain(
        "This voice has too little clear speech for Voxint to compare it with the people it knows.",
      );
    case "degenerate_centroid":
      return explain("Voxint couldn't get a usable sample of this voice to compare.");
    case "below_cosine":
      if (oneKnown) {
        return explain(
          name
            ? `When this recording was processed, Voxint knew only one person, ${name}, and this voice didn't sound like them.`
            : "When this recording was processed, Voxint knew only one person, and this voice didn't sound like them.",
        );
      }
      return explain(
        name
          ? `When this recording was processed, this voice didn't sound enough like anyone Voxint knew. The closest was ${name}, and that was not close enough to suggest.`
          : "When this recording was processed, this voice didn't sound enough like anyone Voxint knew.",
      );
    case "below_margin":
      return explain(
        name
          ? `When this recording was processed, this voice sounded almost as much like another person as it did like ${name}, so Voxint didn't guess.`
          : "When this recording was processed, this voice sounded almost equally like two people Voxint knew, so Voxint didn't guess.",
      );
    case "below_vote_agreement":
      return explain(
        name
          ? `When this recording was processed, only part of this voice's speech sounded like ${name}, so Voxint didn't guess.`
          : "When this recording was processed, different parts of this voice's speech sounded like different people, so Voxint didn't guess.",
      );
    default:
      break;
  }
  if (details.length === 0) {
    return null;
  }
  return explain(state.bandReason ?? "Not enough evidence to suggest a speaker.");
}
