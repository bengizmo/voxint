/**
 * The one line the editor announces when Voxint re-matched this recording
 * under an open editor (#935 finding 2): which voices it now recognises and
 * which it suggests. Pure, tested with vitest.
 */
import { NAMED_RESOLUTIONS } from "./speaker-groups";
import { suggestionName, type LabelStateShape } from "./speaker-bands";
import { nameList } from "./naming";

/** Added when a write was refused because the voices moved under it. */
export const REFUSED_SUFFIX = "Nothing was saved. Check the voice and try again.";

// Said on a refusal when no voice visibly changed (only its diagnostics did).
const REFUSED_LEAD = "Voxint checked this recording again while you worked.";

const GROUNDED_LEAD = "Voxint checked this recording again after you named a voice:";

function named(state: LabelStateShape): boolean {
  return NAMED_RESOLUTIONS.has(state.resolution) && state.speakerId != null;
}

export interface RematchChange {
  label: string;
  kind: "grounded" | "suggested" | "unmatched";
  voice: string;
  name: string;
}

/** The label changes a reader can see, in the new payload's order. A change
 *  to scores or reasons alone is not one. */
export function rematchChanges(
  before: readonly LabelStateShape[],
  after: readonly LabelStateShape[],
): RematchChange[] {
  const old = new Map(before.map((state) => [state.label, state]));
  const changes: RematchChange[] = [];
  for (const now of after) {
    const was = old.get(now.label);
    if (!was) continue;
    const voice = was.displayName;
    if (named(now)) {
      const moved = !named(was) || was.speakerId !== now.speakerId;
      if (moved && now.displayName !== was.displayName) {
        changes.push({ label: now.label, kind: "grounded", voice, name: now.displayName });
      }
      continue;
    }
    if (named(was)) {
      // Named by what it reads as now: its old name is the person it lost.
      changes.push({ label: now.label, kind: "unmatched", voice: now.displayName, name: was.displayName });
      continue;
    }
    if (
      now.candidateSpeakerId != null &&
      now.candidateSpeakerName != null &&
      now.candidateSpeakerId !== was.candidateSpeakerId
    ) {
      // Named as the card names it: an unnamed voice never by its stored name.
      changes.push({ label: now.label, kind: "suggested", voice, name: suggestionName(now) });
    }
  }
  return changes;
}

/**
 * The polite live-region line for a re-match, or null when nothing a reader
 * can see changed. `refused`: the adoption came from a write the server
 * refused, so the line always says nothing was saved.
 */
export function rematchNotice(
  before: readonly LabelStateShape[],
  after: readonly LabelStateShape[],
  { refused = false }: { refused?: boolean } = {},
): string | null {
  const changes = rematchChanges(before, after);
  const of = (kind: RematchChange["kind"]) => changes.filter((change) => change.kind === kind);
  const sentences: string[] = [];
  const grounded = of("grounded");
  if (grounded.length > 0) {
    sentences.push(
      `${GROUNDED_LEAD} ${nameList(grounded.map((c) => `${c.voice} is now ${c.name}`))}.`,
    );
  }
  const unmatched = of("unmatched");
  if (unmatched.length > 0) {
    sentences.push(
      `${nameList(unmatched.map((c) => `${c.voice} is no longer matched to ${c.name}`))}.`,
    );
  }
  const suggested = of("suggested");
  if (suggested.length > 0) {
    sentences.push(
      `${nameList(suggested.map((c) => `${c.voice} may be ${c.name}`))}. ` +
        `Check ${suggested.length === 1 ? "it" : "them"} in the rail.`,
    );
  }
  if (refused) {
    if (sentences.length === 0) sentences.push(REFUSED_LEAD);
    sentences.push(REFUSED_SUFFIX);
  }
  return sentences.length > 0 ? sentences.join(" ") : null;
}
