import type { LabelNameUndo } from "./naming";
import { overrideSpeakerId, type LineSpeakerIds } from "./speaker-groups";

/** Another voice in this recording that a voice sounds like (slice 9). */
export interface SameVoiceShape {
  label: string;
  // That voice's name in this recording.
  displayName: string;
  // Who that voice already is, so this one can be given to them in one
  // step; null when it is not settled either.
  speakerId: string | null;
  similarity: number;
}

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
  // Whether the suggested match is a voice nobody has named (#935), and its
  // number in this recording when it was saved from here ("Voice 2"). With
  // neither a recording nor a number it reads "an unnamed voice"; its stored
  // name is never shown.
  candidateUnnamed?: boolean;
  candidateLocalName?: string | null;
  // Diarization can split one person into two voices: the voice here this
  // one sounds like, or null (slice 9).
  sameVoiceAs?: SameVoiceShape | null;
  // For an unnamed saved voice, its stored name as a search key only: typing
  // it in a picker still finds the voice, but it is never shown (#935).
  speakerSearchName?: string | null;
  // Whether this voice is an unnamed voice Voxint saved, shown by this
  // recording's own "Voice N" (#880). Its stored name is never sent: one
  // numbering system (#935).
  unnamedSaved?: boolean;
  // Where that voice was saved when it is another recording still shown,
  // "Voice 1 in e-5min.wav" (#935). Null when it was saved here, or its
  // recording is in the trash, deleted or unknown.
  savedFrom?: string | null;
  // Why the voice can't be saved as a new person (no voice sample), as a
  // code, or null when it can (#880). See lib/sample-problems.ts.
  sampleProblem?: string | null;
  // Whether "Clear my ruling" applies (#901): null unless the voice's
  // ruling is yours. decisionId is that ruling, sent back so a voice changed
  // since is refused; blocked is why the server would refuse, else null.
  // autoSaved: the clear returns the voice to the voice Voxint saved
  // automatically, named returnsTo (null while that voice is unnamed).
  clearRuling?: {
    decisionId: string;
    blocked: string | null;
    autoSaved?: boolean;
    returnsTo?: string | null;
  } | null;
  // The naming or rename made in this recording that the card can still
  // undo, or null (#935). It comes with the labels, so it survives a reload.
  nameUndo?: LabelNameUndo | null;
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

/**
 * The rail group a voice belongs to. "needsYou" is the editor's one meaning of
 * "a voice that needs you" (#872): the banner, the rail's headline and heading,
 * and the all-lines-checked message all count this group. "tooShort" holds
 * only voices the matcher could not compare AND that own no line: a voice
 * whose name a line shows (`ownsLine`) is never tucked away there.
 */
export function groupOf(state: LabelStateShape, ownsLine = false): Group {
  if (isHumanRuling(state)) {
    return "yourRulings";
  }
  if (state.resolution === "grounded_cosine") {
    return "matchedAutomatically";
  }
  if (state.resolution === "auto_enroll") {
    return isConfirmable(state) ? "needsYou" : "matchedAutomatically";
  }
  if (
    !ownsLine &&
    !isConfirmable(state) &&
    state.matchReason !== null &&
    TOO_SHORT_REASONS.has(state.matchReason)
  ) {
    return "tooShort";
  }
  return "needsYou";
}

export interface OwnedLine extends LineSpeakerIds {
  label: string | null;
}

/**
 * The voices (labels) whose speaker the transcript shows on at least one line
 * or split piece (#872). A line that follows its label belongs to that label;
 * a line or piece given to a speaker belongs to the voices that resolve to that
 * speaker, never to the label it was diarized under. A payload older than
 * segmentSpeakerId has only the label to go on.
 */
export function lineOwners(
  lines: readonly OwnedLine[],
  states: readonly LabelStateShape[],
): Set<string> {
  const owners = new Set<string>();
  for (const line of lines) {
    const override = overrideSpeakerId(line);
    if (override == null) {
      if (line.label != null) owners.add(line.label);
      continue;
    }
    for (const state of states) {
      if (state.speakerId === override) owners.add(state.label);
    }
  }
  return owners;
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

/** Sort voices into the rail's groups. `owners` is lineOwners() over the
 *  editor's lines: required, so every count of "needs you" agrees (#872). */
export function partition(
  states: readonly LabelStateShape[],
  owners: ReadonlySet<string>,
): RailPartition {
  const result: RailPartition = {
    needsYou: [],
    tooShort: [],
    matchedAutomatically: [],
    yourRulings: [],
  };

  for (const state of states) {
    result[groupOf(state, owners.has(state.label))].push(state);
  }

  result.needsYou.sort(
    (left, right) => needsYouRank(left) - needsYouRank(right) || left.label.localeCompare(right.label),
  );
  result.tooShort.sort((left, right) => left.label.localeCompare(right.label));
  result.matchedAutomatically.sort((left, right) => left.label.localeCompare(right.label));
  result.yourRulings.sort((left, right) => left.label.localeCompare(right.label));
  return result;
}

/**
 * The voices Voxint matched or saved by itself to an auto-saved speaker that
 * has no name yet ("Voice 3"), and that a line or piece shows. Nothing needs
 * a ruling, so they sit under "Matched automatically", but the transcript and
 * every download say "Voice 3" until someone names them. The rail lists them
 * apart under "Name the voices" (slice 10), optional and never counted as
 * needing you.
 */
export function voicesToName(
  rail: RailPartition,
  owners: ReadonlySet<string>,
  placeholderIds: ReadonlySet<string>,
): LabelStateShape[] {
  // One card per saved voice: two voices here matched to the same "Voice 3"
  // are named together, so they are listed (and counted) once.
  const seen = new Set<string>();
  return rail.matchedAutomatically.filter((state) => {
    if (!owners.has(state.label) || state.speakerId == null) return false;
    if (!placeholderIds.has(state.speakerId) || seen.has(state.speakerId)) return false;
    seen.add(state.speakerId);
    return true;
  });
}

/** "1 saved voice can be named" / "3 saved voices can be named": optional,
 *  and worded apart from the finish line's "still has no name", which counts
 *  voices that need you. */
export function noNameYetText(count: number): string {
  return count === 1 ? "1 saved voice can be named" : `${count} saved voices can be named`;
}

/** The DOM id of a voice's card under "Needs you", for jumping to it (#872). */
export function voiceCardId(label: string): string {
  return `rail-voice-${label}`;
}

/** The id of the name in that card's heading, which names the card. */
export function voiceCardNameId(label: string): string {
  return `rail-voice-name-${label}`;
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
 *  for another recording's unnamed saved voice (#872), its number here for
 *  one saved from this recording, "an unnamed voice" when neither is known
 *  (#935), else its name. */
export function suggestionName(state: LabelStateShape): string {
  if (state.candidateFromRecording) return `an unnamed voice from ${state.candidateFromRecording}`;
  if (state.candidateUnnamed) return state.candidateLocalName ?? "an unnamed voice";
  return voiceName(state.candidateSpeakerName);
}

/** Whether the suggested match has no name of its own to put on a button. */
export function suggestionIsNameless(state: LabelStateShape): boolean {
  return Boolean(
    state.candidateFromRecording || (state.candidateUnnamed && !state.candidateLocalName),
  );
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
      detail: state.unnamedSaved
        ? `Shown as ${state.displayName} here, ${state.savedFrom ? `the same voice as ${state.savedFrom}` : "saved automatically"}. Confirm if this is ${suggestionName(state)}.`
        : `Saved as ${shownVoiceName(state)} for now. Confirm if this is ${suggestionName(state)}.`,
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
  // An unnamed auto-saved voice: the headline is this recording's name for
  // it, and where it is saved comes second (#880).
  if (state.resolution === "grounded_cosine" && state.unnamedSaved) {
    return {
      title: `Shown as ${state.displayName}`,
      detail: `${state.savedFrom ? `Same voice as ${state.savedFrom}` : "Matched by voice to a voice Voxint saved earlier"}, which has no name yet. To name them, choose Change and type their name.`,
      linkSpeakerId: state.speakerId,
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
  if (state.resolution === "auto_enroll" && state.unnamedSaved) {
    return {
      title: `Shown as ${state.displayName}`,
      detail: state.savedFrom
        ? `Same voice as ${state.savedFrom}, saved automatically so Voxint can recognise it later. To name them, choose Change and type their name.`
        : "Saved automatically so Voxint can recognise this voice later. To name them, choose Change and type their name.",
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
  if (state.resolution === "human_assign" && state.unnamedSaved) {
    return {
      title: state.displayName,
      detail: `Your ruling: ${state.savedFrom ? `the same voice as ${state.savedFrom}` : "a voice Voxint saved automatically"}, which has no name yet.`,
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

/** "1 voice needs you" / "3 voices need you": the editor's one count (#872). */
export function needsYouText(count: number): string {
  return count === 1 ? "1 voice needs you" : `${count} voices need you`;
}

/** The voices the finish line still waits on (#872): those that need you
 *  AND that a line or piece shows, so the download would print them as
 *  "Voice N". A comparable voice whose every line went to someone else stays
 *  under Needs you in the rail, but nothing downloaded names it. */
export function unfinishedVoices(
  rail: RailPartition,
  owners: ReadonlySet<string>,
): LabelStateShape[] {
  return rail.needsYou.filter((state) => owners.has(state.label));
}

/** The progress line once every line is checked, given unfinishedVoices().
 *  A voice has no name while it is unresolved or its speaker is an auto-saved
 *  placeholder ("Voice 4", `placeholderIds`): its line downloads as "Voice N".
 *  When any of them has a real name (a confirmable auto-saved voice renamed on
 *  Speakers), the line says they "still need you" instead. */
export function allLinesChecked(
  voices: readonly LabelStateShape[],
  placeholderIds: ReadonlySet<string>,
): string {
  const count = voices.length;
  if (count === 0) {
    return "You have checked every line.";
  }
  const unnamed = (state: LabelStateShape): boolean =>
    state.speakerName == null || (state.speakerId != null && placeholderIds.has(state.speakerId));
  if (voices.every(unnamed)) {
    return `All lines checked. ${count} voice${count === 1 ? " still has" : "s still have"} no name.`;
  }
  return `All lines checked. ${count} voice${count === 1 ? " still needs" : "s still need"} you.`;
}

/** A voice's name as its card and lines show it, "(saved voice)" mark
 *  included when two voices in the recording read the same (#846). */
export function shownName(state: LabelStateShape): string {
  // The server's displayName already carries the qualifier.
  return state.displayName;
}

// Voices in "Too little speech to identify": none owns a line, so they are
// counted apart from the voices that need you ("1 more" when both show).
function tooShortText(count: number, more: boolean): string {
  const amount = more ? `${count} more` : `${count}`;
  return count === 1
    ? `${amount} voice speaks too little to identify`
    : `${amount} voices speak too little to identify`;
}

/** The rail's one-line summary. `toName` counts the voices listed under
 *  "Name the voices" (voicesToName): they are taken out of the matched count
 *  and said apart, since each still shows as "Voice N". */
export function summary(rail: RailPartition, matchCoverage: Coverage, toName = 0): string {
  const needsYou = rail.needsYou.length;
  const tooShort = rail.tooShort.length;
  const unnamed = toName > 0 ? ` ${noNameYetText(toName)}.` : "";
  if (needsYou === 0 && tooShort === 0) {
    // True whoever ruled: the operator, or Voxint's own matches (#935).
    return `No voice needs you.${unnamed}`;
  }
  if (matchCoverage.kind === "not_run") {
    return "Voice matching did not run on this recording.";
  }
  if (matchCoverage.kind === "no_roster") {
    return "No known speakers were on your roster when this recording was matched. Add people below so Voxint can recognise their voices on later recordings.";
  }
  const lead = needsYou === 0 ? "No voice needs you." : `${needsYouText(needsYou)}.`;
  const short = tooShort === 0 ? "" : ` ${tooShortText(tooShort, needsYou > 0)}.`;
  const matched = rail.matchedAutomatically.length - toName;
  // "0 matched automatically" says nothing (#935).
  const matchedText = matched > 0 ? ` ${matched} matched automatically.` : "";
  return `${lead}${short}${matchedText}${unnamed}`;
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

const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];

/**
 * When a check happened, in the reader's local time: "10:07" for today,
 * "31 Dec, 10:07" for an earlier day this year, "31 Dec 2026, 10:07" for an
 * earlier year. Null for a value that is not a time. `now` is read when the
 * card renders, so an editor left open past midnight says "10:07" for
 * yesterday's check until its next re-render.
 */
export function checkedTimeText(iso: string, now: Date = new Date()): string | null {
  const at = new Date(iso);
  if (Number.isNaN(at.getTime())) return null;
  const pad = (n: number) => String(n).padStart(2, "0");
  const time = `${pad(at.getHours())}:${pad(at.getMinutes())}`;
  const sameDay =
    at.getFullYear() === now.getFullYear() &&
    at.getMonth() === now.getMonth() &&
    at.getDate() === now.getDate();
  if (sameDay) return time;
  const year = at.getFullYear() === now.getFullYear() ? "" : ` ${at.getFullYear()}`;
  return `${at.getDate()} ${MONTHS[at.getMonth()]}${year}, ${time}`;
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
 *
 * `checkedAt`: when Voxint last checked the recording's voices against the
 * people it knows (#935), null when it never has or the last check failed.
 * A check re-derives the reasons of the voices without a ruling (unresolved
 * or auto-saved), so theirs then date from it; a ruled voice keeps the
 * reasons recorded at processing.
 */
export function whyExplanation(
  state: LabelStateShape,
  checkedAt?: string | null,
  now: Date = new Date(),
): WhyExplanation | null {
  // A recorded comparison with no lead means the roster held one person; a run
  // with no match row at all says nothing about the roster.
  const compared = state.matchDecision === "accepted" || state.matchDecision === "rejected";
  const oneKnown = compared && state.matchMargin === null;
  const details = evidenceDetails(state, oneKnown);
  const name = state.candidateSpeakerName === null ? null : suggestionName(state);
  const explain = (summary: string): WhyExplanation => ({ summary, details });
  const rechecked = state.resolution === "unresolved" || state.resolution === "auto_enroll";
  const checkedTime = checkedAt && rechecked ? checkedTimeText(checkedAt, now) : null;
  // "When ..., Voxint" and, after the opener names Voxint, "it".
  const when = checkedTime
    ? { opener: `When Voxint last checked (${checkedTime}),`, subject: "it" }
    : { opener: "When this recording was processed,", subject: "Voxint" };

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
        `${when.opener} ${when.subject} didn't know anyone yet, so there was no one to compare this voice with.`,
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
            ? `${when.opener} ${when.subject} knew only one person, ${name}, and this voice didn't sound like them.`
            : `${when.opener} ${when.subject} knew only one person, and this voice didn't sound like them.`,
        );
      }
      return explain(
        name
          ? `${when.opener} this voice didn't sound enough like anyone Voxint knew. The closest was ${name}, and that was not close enough to suggest.`
          : `${when.opener} this voice didn't sound enough like anyone Voxint knew.`,
      );
    case "below_margin":
      return explain(
        name
          ? `${when.opener} this voice sounded almost as much like another person as it did like ${name}, so Voxint didn't guess.`
          : `${when.opener} this voice sounded almost equally like two people Voxint knew, so Voxint didn't guess.`,
      );
    case "below_vote_agreement":
      return explain(
        name
          ? `${when.opener} only part of this voice's speech sounded like ${name}, so Voxint didn't guess.`
          : `${when.opener} different parts of this voice's speech sounded like different people, so Voxint didn't guess.`,
      );
    default:
      break;
  }
  if (details.length === 0) {
    return null;
  }
  return explain(state.bandReason ?? "Not enough evidence to suggest a speaker.");
}
