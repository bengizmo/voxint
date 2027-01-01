/**
 * The shared naming path's client side: the plan the server returns, the
 * plain-words confirm copy, and the undo toast's wording. Every console way of
 * naming a voice (the card's Create, the "It's <name>" chip, the popover's
 * Create and Rename) asks the server for a plan first, shows the confirm step
 * when the name reaches other recordings (naming an auto-saved "Voice N" that
 * other recordings use), then sends the
 * plan's fingerprint back, so what is applied is exactly what was confirmed.
 * Pure functions, tested with vitest.
 */
import { ApiError } from "./api-client";

export interface OtherRecording {
  runId: string;
  title: string;
  href: string;
}

export interface NamingPlan {
  runId: string | null;
  label: string | null;
  name: string;
  // "name" is the first naming of a voice Voxint saved by itself ("Voice 3");
  // "rename" changes a person's name (#935).
  action: "noop" | "assign" | "name" | "rename" | "enroll";
  // Who the label resolves to as planned (label naming only), or null.
  currentSpeakerId?: string | null;
  speakerId: string | null;
  oldName: string | null;
  // What the voice reads as in this recording when that is not oldName: an
  // unnamed auto-saved voice shows its own "Voice N" here (#880).
  shownName?: string | null;
  // Where that voice was saved when it is another recording, "Voice 1 in
  // e-5min.wav" (#935). The copy says this, never the stored oldName.
  savedFrom?: string | null;
  placeholder: boolean;
  needsConfirmation: boolean;
  otherRecordings: OtherRecording[];
  // Reached recordings in the trash or deleted: counted, never named (#935).
  hiddenRecordings?: number;
  assetRecordings: number;
  fingerprint: string;
  // How long the rename stays undoable, as the server will stamp it.
  undoSeconds?: number;
  // The run's re-match sequence the plan was made at (#935): the write posts
  // it back, so a voice Voxint re-matched since is refused, not renamed.
  rematchSeq?: number;
}

export interface NameUndo {
  kind: "name";
  // "name" when this named a voice Voxint saved by itself (#935).
  action?: "name" | "rename";
  placeholder?: boolean;
  eventId: string;
  expiresAt: string;
  speakerId?: string | null;
  speakerName?: string | null;
  oldName?: string | null;
  // What the renamed voice read as in this recording, when not oldName (#880).
  shownName?: string | null;
  otherRecordings: number;
}

/** A naming or rename made in this recording that a voice card can still
 *  undo, as the labels carry it, so it survives a reload (#935). */
export interface LabelNameUndo {
  eventId: string;
  expiresAt: string;
  oldName: string;
  shownName: string | null;
  placeholder: boolean;
}

/** Whether a plan shows the confirm step: only when the name reaches other
 *  recordings (#935). Naming a voice no other recording uses is sent with
 *  the plan's fingerprint straight away, and the undo takes it back. */
export function asksFirst(plan: NamingPlan): boolean {
  return plan.needsConfirmation && otherCount(plan) > 0;
}

/** Every other recording the naming reaches, the hidden ones included. */
function otherCount(plan: NamingPlan): number {
  return plan.otherRecordings.length + (plan.hiddenRecordings ?? 0);
}

/** The line that counts reached recordings in the trash, or null. */
function hiddenLine(plan: NamingPlan): string | null {
  const hidden = plan.hiddenRecordings ?? 0;
  if (hidden === 0) return null;
  return `${hidden} of them ${hidden === 1 ? "is" : "are"} in the trash or deleted.`;
}

/** The voice card's undo button: "Undo naming, until 14:05" after naming a
 *  saved voice, "Undo rename" after renaming a person. */
export function cardUndoLabel(undo: LabelNameUndo, timeOf: (iso: string) => string): string {
  return undo.placeholder ? `Undo naming, until ${timeOf(undo.expiresAt)}` : "Undo rename";
}

// A merge's undo (#856). When the merge renamed an auto-saved voice, the
// server says which name it replaced and how many other recordings it reached;
// one undo puts all of it back.
export interface MergeUndo {
  kind: "merge";
  mergeNonce: string;
  expiresAt: string;
  speakerName?: string | null;
  oldName?: string | null;
  shownName?: string | null;
  otherRecordings?: number;
  // Filled in client-side (#893): the merged voices as this recording numbers
  // them, so the toast can say "S0 and S1 are now Ada Roster."
  voices?: string[];
}

export interface NameTaken {
  speakerId: string;
  name: string;
}

const SHOWN = 5;

function recordings(count: number): string {
  return `${count} other recording${count === 1 ? "" : "s"}`;
}

export interface ConfirmCopy {
  title: string;
  lines: string[];
  recordings: OtherRecording[];
  more: number;
  confirmLabel: string;
}

function undoWindow(minutes: number): string {
  return minutes >= 60 && minutes % 60 === 0
    ? `${minutes / 60} hour${minutes === 60 ? "" : "s"}`
    : `${minutes} minutes`;
}

/** How the copy names the voice: as this recording shows it (#880), plus
 *  where it was saved when that is another recording. Its stored name is
 *  never shown: one numbering system (#935). */
function savedVoice(plan: NamingPlan): { shown: string; saved: string; whereSaved: string | null } {
  const shown = plan.shownName ?? plan.oldName ?? "This voice";
  if (plan.savedFrom) {
    const whereSaved = `${shown} is the same voice as ${plan.savedFrom}, saved automatically.`;
    return { shown, saved: whereSaved, whereSaved };
  }
  return { shown, saved: `${shown} is a voice Voxint saved automatically.`, whereSaved: null };
}

/** The confirm step for a placeholder rename, in plain words. */
export function confirmCopy(plan: NamingPlan, undoMinutes: number): ConfirmCopy {
  const { shown: old, saved, whereSaved } = savedVoice(plan);
  const others = plan.otherRecordings;
  const total = otherCount(plan);
  const lines: string[] = [];
  if (total > 0) {
    if (whereSaved) lines.push(whereSaved);
    const hidden = hiddenLine(plan);
    if (hidden) lines.push(hidden);
    lines.push(
      `Naming it ${plan.name} changes the name in their transcripts and future exports too.`,
    );
  } else {
    lines.push(
      `${saved} No other recording uses it now; recordings that match this voice later will use the new name.`,
    );
  }
  if (plan.assetRecordings > 0) {
    lines.push(
      `Summaries and topic lists already made for ${plan.assetRecordings} of these recordings will be marked out of date.`,
    );
  }
  lines.push(
    `You can undo this for ${undoWindow(undoMinutes)}, unless the name is changed or used before then.`,
  );
  return {
    title: total > 0 ? `${old} is also in ${recordings(total)}:` : `Name ${old} ${plan.name}?`,
    lines,
    recordings: others.slice(0, SHOWN),
    more: Math.max(0, others.length - SHOWN),
    confirmLabel: total > 0 ? `Name it ${plan.name} everywhere` : `Name it ${plan.name}`,
  };
}

export interface MergeRenameCopy {
  title: string | null;
  lines: string[];
  recordings: OtherRecording[];
  more: number;
  confirmLabel: string;
}

/**
 * The merge preview's words when merging into a new name names an
 * auto-saved voice instead of adding a second person (#856, #935).
 */
export function mergeRenameCopy(plan: NamingPlan): MergeRenameCopy {
  const { shown: old, saved, whereSaved } = savedVoice(plan);
  const others = plan.otherRecordings;
  const total = otherCount(plan);
  const lines: string[] = [];
  if (total > 0) {
    if (whereSaved) lines.push(whereSaved);
    const hidden = hiddenLine(plan);
    if (hidden) lines.push(hidden);
    lines.push(
      `Merging names ${old} ${plan.name} there too, in their transcripts and future exports.`,
    );
  } else {
    lines.push(
      `${saved} Merging names it ${plan.name}, so there is one ${plan.name}, not two.`,
    );
  }
  if (plan.assetRecordings > 0) {
    lines.push(
      `Summaries and topic lists already made for ${plan.assetRecordings} of these recordings will be marked out of date.`,
    );
  }
  const minutes = Math.round((plan.undoSeconds ?? 300) / 60);
  lines.push(
    `You can undo the merge for ${undoWindow(minutes)}, unless the name is changed or used before then.`,
  );
  return {
    title: total > 0 ? `${old} is also in ${recordings(total)}:` : null,
    lines,
    recordings: others.slice(0, SHOWN),
    more: Math.max(0, others.length - SHOWN),
    confirmLabel: total > 0 ? `Name ${old} everywhere and merge` : "Confirm merge",
  };
}

/** "S0", "S0 and S1", "S0, S1 and S2". */
export function nameList(names: readonly string[]): string {
  if (names.length <= 1) return names.join("");
  return `${names.slice(0, -1).join(", ")} and ${names[names.length - 1]}`;
}

/** The undo toast's line after a merge: which voices became whom (#893). */
export function mergeUndoText(undo: MergeUndo): string {
  const name = undo.speakerName ?? null;
  const voices = undo.voices ?? [];
  const lead =
    name && voices.length > 1
      ? `${nameList(voices)} are now ${name}.`
      : name
        ? `Merged into ${name}.`
        : "Voices merged.";
  if (!undo.oldName) return lead;
  const target = name ?? "one speaker";
  const others = undo.otherRecordings ?? 0;
  const where = others > 0 ? ` here and in ${recordings(others)}` : "";
  // The voice as this recording showed it, not its speakers-list name (#880).
  // A merge only ever names a voice Voxint saved by itself: naming (#935).
  return `${lead} Named ${undo.shownName ?? undo.oldName}: ${target}${where}.`;
}

/** The undo toast's line after a naming or a rename. Naming a voice Voxint
 *  saved by itself reads "Named Voice 2: Anna" (#935). */
export function nameUndoText(undo: NameUndo): string {
  const name = undo.speakerName ?? "this voice";
  const old = undo.shownName ?? undo.oldName;
  const named =
    undo.placeholder && old
      ? `Named ${old}: ${name}`
      : old
        ? `Renamed ${old} to ${name}`
        : `Renamed to ${name}`;
  return undo.otherRecordings > 0
    ? `${named} here and in ${recordings(undo.otherRecordings)}.`
    : `${named}.`;
}

/** The fresh plan a 409 carries (confirm required, or the plan changed). */
export function planFromConflict(err: unknown): NamingPlan | null {
  if (!(err instanceof ApiError) || err.conflictKind !== "naming-plan") return null;
  const body = err.body as { plan?: NamingPlan } | undefined;
  return body?.plan ?? null;
}

/** The owner a 400 names when the typed name belongs to an active person. */
export function nameTakenFrom(err: unknown): NameTaken | null {
  if (!(err instanceof ApiError) || err.status !== 400) return null;
  const body = err.body as { nameTaken?: NameTaken } | undefined;
  return body?.nameTaken ?? null;
}
