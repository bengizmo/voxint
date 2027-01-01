import { countNoun } from "./format";
import {
  IN_THIS_RECORDING,
  rowNameKey,
  SPEAKERS_LIST_HINT,
  type PickerSpeaker,
  type SpeakerGroup,
} from "./speaker-groups";
import { isHumanRuling, type LabelStateShape } from "./speaker-bands";

export interface MergeSuggestion {
  candidateLabels: string[];
  // The same voices by this recording's names, for the prompt.
  candidateNames: string[];
  targetSpeakerId: string;
  targetSpeakerName: string;
  assignedLabel: string;
  // The operator's ruling that gave assignedLabel to the target, when the
  // labels name it (#935): the merge is refused once that voice was ruled
  // again, by another tab say. Null when unknown.
  assignedDecisionId?: string | null;
}

export function findMergeCandidates(
  labels: LabelStateShape[],
  assignedLabel: string,
  assignedSpeakerId: string,
): MergeSuggestion | null {
  const candidates: string[] = [];
  const names: string[] = [];
  let speakerName: string | null = null;
  let assignedDecisionId: string | null = null;

  for (const ls of labels) {
    if (ls.label === assignedLabel) {
      assignedDecisionId = ls.clearRuling?.decisionId ?? null;
      // This recording's name for the speaker, as its card and lines show
      // it: an unnamed auto-saved voice reads as its own "Voice N" (#880),
      // and a clashing name keeps its "(saved voice)" mark (#846).
      speakerName = ls.speakerName != null ? ls.displayName : null;
      continue;
    }
    if (isHumanRuling(ls)) continue;
    if (ls.resolution === "grounded_cosine") continue;
    if (ls.cosineSpeakerId !== assignedSpeakerId) continue;
    candidates.push(ls.label);
    names.push(ls.displayName);
  }

  if (candidates.length === 0) return null;

  return {
    candidateLabels: candidates,
    candidateNames: names,
    targetSpeakerId: assignedSpeakerId,
    targetSpeakerName: speakerName ?? "speaker",
    assignedLabel,
    ...(assignedDecisionId !== null ? { assignedDecisionId } : {}),
  };
}

/**
 * Whether a suggestion still holds for fresh labels (#935): its voice still
 * belongs to the target under the ruling that made it, and every voice it
 * offers still qualifies by the same
 * rules it was made by (a re-match can move a voice's cosine match without
 * touching its speaker). One that no longer holds is dismissed.
 */
export function suggestionHolds(
  suggestion: MergeSuggestion,
  labels: LabelStateShape[],
): boolean {
  const assigned = labels.find((ls) => ls.label === suggestion.assignedLabel);
  if (!assigned || assigned.speakerId !== suggestion.targetSpeakerId) return false;
  // Ruled again since, even to the same person: the merge would refuse it,
  // so the suggestion goes now rather than offer a merge that fails.
  if (
    suggestion.assignedDecisionId &&
    (assigned.clearRuling?.decisionId ?? null) !== suggestion.assignedDecisionId
  ) {
    return false;
  }
  const fresh = findMergeCandidates(labels, suggestion.assignedLabel, suggestion.targetSpeakerId);
  if (!fresh) return false;
  const still = new Set(fresh.candidateLabels);
  return suggestion.candidateLabels.every((label) => still.has(label));
}

/**
 * The merge preview's name for its target, as this recording shows it: a
 * voice that resolves to the target supplies its displayName, so an
 * auto-saved voice reads as its own "Voice N" (#880) and a clashing name
 * keeps its "(saved voice)" mark (#846). A target no voice here shows (a new
 * name, or someone from the roster) keeps the server's name.
 */
export function mergeTargetName(
  labels: readonly LabelStateShape[],
  speakerId: string | null,
  fallback: string,
): string {
  if (speakerId == null) return fallback;
  const shown = labels.find(
    (ls) => ls.speakerId === speakerId && ls.speakerName != null && NAMED.has(ls.resolution),
  );
  if (shown) return shown.displayName;
  // A speakers-list target that reads like a voice here says so, or the
  // preview could not tell the two apart (#880).
  const key = rowNameKey(fallback);
  return labels.some((ls) => rowNameKey(ls.displayName) === key)
    ? `${fallback}, ${SPEAKERS_LIST_HINT}`
    : fallback;
}

const NAMED: ReadonlySet<string> = new Set(["human_assign", "grounded_cosine", "auto_enroll"]);

/**
 * What the merge preview says moves (#901): the lines that change speaker
 * and the passages inside other lines that do, counted by the server. A
 * passage is a run of a merged voice's words inside a line the merge leaves
 * alone, which the downloads then print under the new speaker.
 */
export function mergeMovesCopy(lines: number, passages: number): string {
  if (lines === 0 && passages === 0) return "no line changes speaker";
  const passagesText =
    passages === 1 ? "1 passage inside a line" : `${passages} passages inside lines`;
  if (passages === 0) return `${countNoun(lines, "line")} ${lines === 1 ? "changes" : "change"} speaker`;
  if (lines === 0) return `${passagesText} ${passages === 1 ? "changes" : "change"} speaker`;
  return `${countNoun(lines, "line")} and ${passagesText} change speaker`;
}

// The hint on a merge target that is an unnamed voice Voxint saved (#901).
export const KEEP_UNNAMED_HINT = "keeps this voice unnamed";

// Shown when the voices ticked to merge have no saved voice to keep (#901).
export const CANNOT_KEEP_UNNAMED =
  "An unnamed voice can't be kept as it is yet, because Voxint saved no voice for it. " +
  "Type a name for this person, or choose someone already named.";

/**
 * The merge picker's rows, with each unnamed auto-saved voice this recording
 * shows marked as keeping the voice unnamed (#901): merging into it assigns
 * the other voices to it and names no one.
 */
export function withKeepUnnamed<S extends PickerSpeaker>(
  groups: readonly SpeakerGroup<S>[],
): SpeakerGroup<S>[] {
  return groups.map((group) =>
    group.heading !== IN_THIS_RECORDING
      ? group
      : {
          ...group,
          speakers: group.speakers.map((row) =>
            row.placeholder
              ? { ...row, hint: row.hint ? `${row.hint}; ${KEEP_UNNAMED_HINT}` : KEEP_UNNAMED_HINT }
              : row,
          ),
        },
  );
}

/** Whether a merge target is an unnamed auto-saved voice: its Confirm reads
 *  "Keep as Voice N" (#901). */
export function keepsUnnamed(
  groups: readonly SpeakerGroup[] | undefined,
  speakerId: string | null,
): boolean {
  if (speakerId == null || !groups) return false;
  return groups.some(
    (group) =>
      group.heading === IN_THIS_RECORDING &&
      group.speakers.some((row) => row.id === speakerId && row.placeholder),
  );
}

/**
 * Whether to say an unnamed voice can't be kept as it is (#901): two or more
 * voices are ticked, at least one has no name, no target is picked yet, and
 * the picker offers no unnamed saved voice to keep (review M2: the note would
 * contradict a "keeps this voice unnamed" row).
 */
export function cannotKeepUnnamed(
  labels: readonly LabelStateShape[],
  selected: ReadonlySet<string>,
  groups: readonly SpeakerGroup[] | undefined,
  target: string,
): boolean {
  if (target !== "") return false;
  const chosen = labels.filter((state) => selected.has(state.label));
  if (chosen.length < 2) return false;
  const keepOffered = (groups ?? []).some(
    (group) => group.heading === IN_THIS_RECORDING && group.speakers.some((row) => row.placeholder),
  );
  if (keepOffered) return false;
  return chosen.some((state) => state.speakerId == null || !NAMED.has(state.resolution));
}
