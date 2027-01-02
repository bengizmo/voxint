/**
 * When a voice card shows a heard self-introduction (#833), and in which form.
 *
 * The server finds the introduction; this decides, against the editor's live
 * state, whether it still holds. The suggestion is dropped as soon as its line
 * changes (an edit, a split, a reassignment) or the voice is ruled on, until the
 * next server answer recomputes it. A name someone on the roster already has
 * (any case) shows the line without the button. Pure functions, tested with
 * vitest.
 */
import type {
  HeardNameShape,
  HeardQuote,
  LabelStateShape,
} from "./speaker-bands";

export interface HeardNameSegment {
  segmentId: string | null;
  wordStart?: number | null;
  label: string | null;
  speaker: string;
  text: string;
}

export interface HeardNameView {
  label: string;
  name: string;
  quote: HeardQuote;
  start: number;
  // Index of the evidence line in the editor's segments.
  segmentIndex: number;
  blocked: HeardNameShape["blocked"];
  placeholder: boolean;
}

/** The server's name comparison key, ``fold_name`` in Python: NFKC, straight
 * apostrophes, single spaces, then Python's casefold. JS has no casefold, so the
 * full case foldings toLowerCase lacks are added (sharp s, final sigma). The
 * shared corpus in name-fold-cases.json pins both sides to the same output. */
export function foldName(name: string): string {
  return name
    .normalize("NFKC")
    .replace(/[\u2018\u2019]/g, "'")
    .split(/\s+/)
    .filter(Boolean)
    .join(" ")
    .toLowerCase()
    .replace(/\u00df/g, "ss")
    .replace(/\u03c2/g, "\u03c3");
}

export function heardNameKey(
  view: Pick<HeardNameView, "label" | "name">,
): string {
  return `${view.label}\u0000${view.name}`;
}

export function heardNameViews(
  labelStates: readonly LabelStateShape[],
  segments: readonly HeardNameSegment[],
  speakers: readonly { displayName: string }[],
): Map<string, HeardNameView> {
  const views = new Map<string, HeardNameView>();
  const taken = new Set(
    speakers.map((speaker) => foldName(speaker.displayName)),
  );
  for (const state of labelStates) {
    const heard = state.heardName;
    // The server sends a suggestion only for a voice the operator can name:
    // an unresolved one, or an auto-saved "Voice N" (heard.placeholder).
    if (!heard) continue;
    if (state.resolution !== "unresolved" && !heard.placeholder) continue;
    const index = segments.findIndex(
      (segment) =>
        segment.segmentId === heard.segmentId &&
        (segment.wordStart ?? null) === heard.wordStart,
    );
    if (index < 0) continue;
    const line = segments[index];
    if (
      line.label !== state.label ||
      line.speaker !== state.displayName ||
      line.text !== heard.lineText
    ) {
      continue;
    }
    views.set(state.label, {
      label: state.label,
      name: heard.name,
      quote: heard.quote,
      start: heard.start,
      segmentIndex: index,
      blocked:
        heard.blocked ??
        (taken.has(foldName(heard.name)) ? "name_taken" : null),
      placeholder: heard.placeholder ?? false,
    });
  }
  return views;
}

/** The card's plain-words note for a suggestion shown without its button. */
export function heardNameBlockedText(
  view: HeardNameView,
  candidateName: string | null,
): string | null {
  const other = candidateName ?? "someone else";
  switch (view.blocked) {
    case "name_taken":
      return `Someone named ${view.name} is already on your list of people. If this is them, choose them in the list below.`;
    case "name_unavailable":
      return `The name ${view.name} belongs to a merged or archived person, so it can't be used here. The Speakers page can restore them.`;
    case "voice_match":
      return `This voice sounds like ${other}, but in this recording it says its name is ${view.name}. Play the line before you choose.`;
    case "voice_agrees":
      return `Heard \u201c${view.name}\u201d in this recording, and the voice sounds like ${other} too.`;
    default:
      return null;
  }
}
