import type { ExportTurn, Segment } from "../components/TranscriptPlayer";

export interface WordMarkUnit {
  start: number;
  end: number;
  from: number;
  to: number;
  removed: "filler" | "phrase" | "omit" | null;
  protected: boolean;
  mark: "keep" | "omit" | null;
  // The filler list removes this word when it has no Omit (#872): true for a
  // removed or kept filler word, and for an omitted word the list removes too.
  listRemoves: boolean;
  // Why the speaker of this word is uncertain (slice 8), or null. Absent from
  // an older server.
  speakerDoubt?: SpeakerDoubt | null;
}
export type SpeakerDoubt = "overlap" | "handoff" | "inferred" | "unsupported";
export interface WordMarkEmission {
  segmentId: string;
  wordStart: number | null;
  wordEnd: number | null;
  markable: boolean;
  reason: string | null;
  units: WordMarkUnit[];
}
export interface StaleWordMark {
  segmentId: string;
  start: number;
  end: number;
  action: "keep" | "omit";
  segmentStart: number;
}
export interface WordMarkUndo {
  kind: "word-mark";
  markId: string;
  expiresAt: string;
  // Filled in client-side (#893): "Kept 'uh'." or "Left out 'stay.'".
  summary?: string;
}
export interface WordMarksPayload {
  runId: string;
  fillerListDefault: boolean | null;
  detectionError: string | null;
  emissions: WordMarkEmission[];
  stale: StaleWordMark[];
  // Where the editor's downloads (reviewed text, marks applied) split a whole
  // segment between voices, by segment id; absent means they print it whole.
  // Absent from a payload an older server sent.
  exportTurns?: Record<string, ExportTurn[]>;
  version: string;
}
export interface WordMarksResult extends WordMarksPayload {
  undo: WordMarkUndo | null;
}
export type WordMarkAction = "keep" | "omit" | "clear";

// word_marks_view.py emits null for an unsplit parent, NOT token index zero.
// Split children carry child.word_start, matching the island's wordStart exactly.
export function emissionKey(segmentId: string | null, wordStart: number | null): string {
  return JSON.stringify([segmentId, wordStart]);
}
export function indexEmissions(payload: WordMarksPayload): Map<string, WordMarkEmission> {
  return new Map(payload.emissions.map((e) => [emissionKey(e.segmentId, e.wordStart), e]));
}
export function wordMarksByLine(segments: Segment[], payload: WordMarksPayload): Map<number, WordMarkEmission> {
  const index = indexEmissions(payload);
  const lines = new Map<number, WordMarkEmission>();
  segments.forEach((seg, i) => {
    const emission = index.get(emissionKey(seg.sourceSegmentId, seg.wordStart));
    if (emission) lines.set(i, emission);
  });
  return lines;
}
// word_marks_view.py keys a whole line by its segment id and a split piece by
// "<segment id>:<first word>" (#901).
export function exportTurnsKey(segmentId: string, wordStart: number | null): string {
  return wordStart === null ? segmentId : `${segmentId}:${wordStart}`;
}
// The split note for one line as the editor's own downloads give it (#872):
// they apply the Omit marks, so a mark that removes every word of one voice
// prints the line whole. Until the marks load, the line keeps the note it came
// with; the marks never add a note the line does not carry (a text save or a
// ruling the marks have not caught up with yet drops it).
export function markedExportTurns(
  seg: Pick<Segment, "sourceSegmentId" | "wordStart" | "exportTurns">, payload: WordMarksPayload | undefined,
): ExportTurn[] | null | undefined {
  // A payload without the map at all (an older server) says nothing about the
  // note, so the line keeps its own; a missing key means the marks removed it.
  if (!payload?.exportTurns || !seg.exportTurns || seg.sourceSegmentId === null) return seg.exportTurns;
  return payload.exportTurns[exportTurnsKey(seg.sourceSegmentId, seg.wordStart)] ?? null;
}
export function markedExportTurnsByLine(
  segments: Segment[], payload: WordMarksPayload,
): Map<number, ExportTurn[] | null | undefined> {
  return new Map(segments.map((seg, i) => [i, markedExportTurns(seg, payload)]));
}
export function staleMarksByLine(segments: Segment[], payload: WordMarksPayload): Map<number, StaleWordMark[]> {
  const lines = new Map<number, StaleWordMark[]>();
  for (const mark of payload.stale) {
    // One notice per parent, even when its stale range no longer fits a child.
    const i = segments.findIndex((s) => s.sourceSegmentId === mark.segmentId);
    if (i >= 0) lines.set(i, [...(lines.get(i) ?? []), mark]);
  }
  return lines;
}
export function wordMarkStyle(unit: WordMarkUnit): { className: string; title: string } | null {
  if (unit.mark === "omit") return { className: "wm-omit", title: "omitted" };
  if (unit.mark === "keep") return { className: "wm-keep", title: "kept" };
  if (unit.removed === "filler" || unit.removed === "phrase") {
    // #880: downloads keep filler words unless the menu's switch is on, so the
    // title says what is true by default rather than "removed".
    return { className: "wm-removed", title: "filler word, kept in downloads unless you turn on Remove filler words" };
  }
  return null;
}
const DOUBT_REASONS: Record<SpeakerDoubt, string> = {
  overlap: "two voices talk at once here",
  handoff: "one voice hands over to another in this word",
  inferred: "no voice was detected here, so the speaker comes from the words around it",
  unsupported: "no voice was detected here, so the word keeps its line's speaker",
};
export function speakerDoubtTitle(doubt: SpeakerDoubt): string {
  return `Speaker unclear: ${DOUBT_REASONS[doubt]}`;
}
// The word without the quotes and sentence punctuation around it, so the note
// reads “threshold”, not “threshold.”; a word that is all punctuation stays.
function bareWord(text: string): string {
  const trimmed = text.trim();
  // Only quotes, brackets and sentence punctuation: "-5%" and "C#" keep theirs.
  return trimmed.replace(/^[“”‘’"'«»([]+|[.,!?;:…“”‘’"'«»)\]]+$/gu, "") || trimmed;
}
/** The uncertain words of one line, for its note: the word as shown and why. */
export function uncertainWords(text: string, units: readonly WordMarkUnit[]): { word: string; doubt: SpeakerDoubt }[] {
  const points = Array.from(text);
  return units.flatMap((unit) => unit.speakerDoubt
    ? [{ word: bareWord(points.slice(unit.from, unit.to).join("")), doubt: unit.speakerDoubt }]
    : []);
}
export function toggleWordMark(unit: WordMarkUnit, key: "f" | "o", detectionError: string | null):
  { action: WordMarkAction; error?: never } | { action?: never; error: string } {
  if (key === "o") return { action: unit.mark === "omit" ? "clear" : "omit" };
  if (unit.mark === "keep") return { action: "clear" };
  // Keep on an omitted word keeps it in (#872). A filler word gets a keep,
  // which supersedes the omit (the newest mark per word wins); an ordinary
  // word just loses its omit, so no "kept" mark is left on it.
  if (unit.mark === "omit") return { action: unit.listRemoves ? "keep" : "clear" };
  if (detectionError) return { error: "Filler detection is unavailable, so no word can be kept right now." };
  if (unit.removed === "filler" || unit.removed === "phrase" || unit.protected) return { action: "keep" };
  return { error: "Only a word the filler list removes can be kept." };
}
export function marksClearedNotice(count: number): string | null {
  if (count <= 0) return null;
  return `${count} clean-up ${count === 1 ? "mark was" : "marks were"} cleared because the text changed.`;
}

/** How many words the editor's downloads leave out (placed Omit marks) and how
 *  many Omit marks the reviewed text can no longer place, which they skip (#872). */
export function markedWordCounts(payload: WordMarksPayload): { omitted: number; stale: number } {
  return {
    omitted: payload.emissions.reduce(
      (total, e) => total + e.units.filter((u) => u.mark === "omit").length, 0),
    stale: payload.stale.filter((m) => m.action === "omit").length,
  };
}
// The download menu's two notes, worded as fragments/export_menu.html renders them.
// ``canEdit`` false (a read-only viewer) drops "you marked" and the Clear advice.
export function downloadMarksNote(omitted: number, canEdit = true): string | null {
  if (omitted <= 0) return null;
  const words = omitted === 1 ? "word" : "words";
  return canEdit
    ? `Reviewed downloads leave out ${omitted} ${words} you marked.`
    : `Reviewed downloads leave out ${omitted} marked ${words}.`;
}
export function staleMarksNote(stale: number, canEdit = true): string | null {
  if (stale <= 0) return null;
  if (!canEdit) {
    return stale === 1
      ? "1 marked word no longer matches its line, so it is left in."
      : `${stale} marked words no longer match their lines, so they are left in.`;
  }
  return stale === 1
    ? "1 word you marked no longer matches its line, so it is left in. Press Clear on that line, then mark the word again."
    : `${stale} words you marked no longer match their lines, so they are left in. Press Clear on those lines, then mark the words again.`;
}

// Request order, not lexicographic version order, governs adoption. Versions are
// opaque state hashes and focus-independent; the same version at a NEW focus
// must still land because that response includes additional ordinary units.
export class WordMarksRequestGuard {
  private latest = 0;
  private current: { version: string; focus: string | null } | null = null;
  begin(): number { return ++this.latest; }
  invalidate(): void { this.latest += 1; this.current = null; }
  isLatest(request: number): boolean { return request === this.latest; }
  accept(request: number, payload: WordMarksPayload, focus: string | null): boolean {
    if (request !== this.latest) return false;
    if (this.current?.version === payload.version && this.current.focus === focus) return false;
    this.current = { version: payload.version, focus };
    return true;
  }
}
