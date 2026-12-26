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
      speakerName = ls.speakerName;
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
