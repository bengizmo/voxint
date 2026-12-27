import { rowNameKey, SPEAKERS_LIST_HINT } from "./speaker-groups";
import { isHumanRuling, type LabelStateShape } from "./speaker-bands";

export interface MergeSuggestion {
  candidateLabels: string[];
  // The same voices by this recording's names, for the prompt.
  candidateNames: string[];
  targetSpeakerId: string;
  targetSpeakerName: string;
  assignedLabel: string;
}

export function findMergeCandidates(
  labels: LabelStateShape[],
  assignedLabel: string,
  assignedSpeakerId: string,
): MergeSuggestion | null {
  const candidates: string[] = [];
  const names: string[] = [];
  let speakerName: string | null = null;

  for (const ls of labels) {
    if (ls.label === assignedLabel) {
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
  };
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
    ? `${fallback} · ${SPEAKERS_LIST_HINT}`
    : fallback;
}

const NAMED: ReadonlySet<string> = new Set(["human_assign", "grounded_cosine", "auto_enroll"]);
