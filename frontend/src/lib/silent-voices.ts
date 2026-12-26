/**
 * Voices that speak but have no transcript line of their own (audit B3).
 *
 * Diarization can find a short voice inside a line that transcription gave
 * wholly to another speaker. Its card then has nothing to read, so the editor
 * says where the voice talks, plays that turn, and offers to split the line it
 * sits in. Pure functions, tested with vitest.
 */
import type { Turn } from "./peaks";

export interface SilentVoiceSegment {
  start: number;
  end: number;
  speaker: string;
  label: string | null;
  sourceSegmentId: string | null;
  // The split piece's own speaker ruling, when the operator gave it one.
  wordRangeSpeakerId?: string | null;
  // The operator edited the line's words, which blocks a split until undone.
  corrected?: boolean;
}

/**
 * Where the voice's target turn stands:
 * - "splittable": it sits inside a whole line that split mode can cut.
 * - "unassigned": that line is split already, but no speaker was chosen for
 *   the piece where the voice talks.
 * - "assigned": the piece has its own speaker (`assignedTo`); nothing to do.
 * - "unrecorded": the line has no stored segment to cut.
 * - "gap": the turn falls between lines.
 */
export type SilentVoiceStatus = "splittable" | "unassigned" | "assigned" | "unrecorded" | "gap";

export interface SilentVoice {
  label: string;
  // The turn the card is about (what "Hear this voice" plays and the copy
  // names): the first one still waiting on the operator, else the first.
  start: number;
  end: number;
  turnCount: number;
  // 1-based position of that turn among the voice's turns, in time order.
  turnNumber: number;
  // The line the turn sits in (index into the editor's segments), or null
  // when the turn falls between lines.
  hostIndex: number | null;
  hostSpeaker: string | null;
  status: SilentVoiceStatus;
  // Convenience: status === "splittable".
  hostSplittable: boolean;
  // Who the split piece went to, when status is "assigned".
  assignedTo: string | null;
  // True when the turn starts and ends inside the line, so one cut leaves the
  // host's words on the other side of it in the voice's piece.
  midLine: boolean;
  // When the turn starts inside the host line the cut goes at its start;
  // when it starts with the line, at its end.
  boundary: number;
  // A splittable host whose words the operator edited: the split waits until
  // that edit is undone (#872).
  hostEdited: boolean;
}

const EDGE = 0.05;

function overlap(a0: number, a1: number, b0: number, b1: number): number {
  return Math.max(0, Math.min(a1, b1) - Math.max(a0, b0));
}

function widest<T extends { start: number; end: number }>(
  items: readonly T[],
  turn: Turn,
  keep: (item: T) => boolean = () => true,
): number | null {
  let found: number | null = null;
  let best = 0;
  items.forEach((item, index) => {
    if (!keep(item)) return;
    const shared = overlap(turn.start, turn.end, item.start, item.end);
    if (shared > best) {
      best = shared;
      found = index;
    }
  });
  return found;
}

// Lower ranks need the operator sooner; the card targets the lowest. A split
// whose piece still has no speaker comes first: finish the step already begun.
const RANK: Record<SilentVoiceStatus, number> = {
  unassigned: 0,
  splittable: 1,
  unrecorded: 2,
  gap: 3,
  assigned: 4,
};

/** Every label with diarization turns but no segment carrying that label. */
export function findSilentVoices(
  turns: readonly Turn[],
  segments: readonly SilentVoiceSegment[],
): Map<string, SilentVoice> {
  const withText = new Set(segments.flatMap((segment) => (segment.label ? [segment.label] : [])));
  const byLabel = new Map<string, Turn[]>();
  for (const turn of turns) {
    if (!turn.label || withText.has(turn.label) || !(turn.end > turn.start)) continue;
    const list = byLabel.get(turn.label);
    if (list) list.push(turn);
    else byLabel.set(turn.label, [turn]);
  }
  const siblings = new Map<string, number>();
  for (const segment of segments) {
    if (segment.sourceSegmentId == null) continue;
    siblings.set(segment.sourceSegmentId, (siblings.get(segment.sourceSegmentId) ?? 0) + 1);
  }
  const result = new Map<string, SilentVoice>();
  for (const [label, list] of byLabel) {
    const ordered = [...list].sort((a, b) => a.start - b.start);
    let chosen: SilentVoice | null = null;
    ordered.forEach((turn, position) => {
      const hostIndex = widest(segments, turn);
      const host = hostIndex != null ? segments[hostIndex] : null;
      let status: SilentVoiceStatus;
      let assignedTo: string | null = null;
      if (host == null) {
        status = "gap";
      } else if (host.sourceSegmentId == null) {
        status = "unrecorded";
      } else if ((siblings.get(host.sourceSegmentId) ?? 0) === 1) {
        status = "splittable";
      } else {
        // The host is one piece of a split line: the piece under the turn is
        // the widest-overlapping sibling, which is the host itself.
        if (host.wordRangeSpeakerId != null) {
          status = "assigned";
          assignedTo = host.speaker;
        } else {
          status = "unassigned";
        }
      }
      const startsInside = host != null && turn.start > host.start + EDGE;
      const endsInside = host != null && turn.end < host.end - EDGE;
      const candidate: SilentVoice = {
        label,
        start: turn.start,
        end: turn.end,
        turnCount: ordered.length,
        turnNumber: position + 1,
        hostIndex,
        hostSpeaker: host?.speaker ?? null,
        status,
        hostSplittable: status === "splittable",
        assignedTo,
        midLine: startsInside && endsInside,
        boundary: startsInside ? turn.start : turn.end,
        hostEdited: status === "splittable" && host?.corrected === true,
      };
      if (chosen == null || RANK[status] < RANK[chosen.status]) chosen = candidate;
    });
    if (chosen != null) result.set(label, chosen);
  }
  return result;
}

// How far (seconds) a turn's edge can sit from the pause it belongs to.
// Diarization places a speaker change to within a few hundred milliseconds,
// so a real pause this close to the edge beats a touching word pair nearer it.
const PAUSE_SLACK = 0.25;
// The shortest gap between words that counts as a pause (seconds). Words that
// touch, or nearly, are one stretch of speech.
const MIN_PAUSE = 0.05;

/**
 * The word to cut before so a split lands nearest `boundary`. A cut before word
 * i sits in the gap from the end of word i-1 to the start of word i. A gap's
 * distance is how far the boundary is from that span (0 inside it). Voices
 * change at pauses: a pause the boundary falls inside wins, else the nearest
 * pause (at least MIN_PAUSE wide) within PAUSE_SLACK of the nearest gap, else
 * the nearest gap. So a zero-length gap between two words that touch never
 * beats the pause right before the voice starts (#872), and a wider pause
 * further on never takes a short first word such as "Yeah" from the voice.
 * Null when the line has fewer than two words.
 */
export function suggestedCutIndex(
  words: readonly { start: number; end: number }[],
  boundary: number,
): number | null {
  const gaps: { index: number; distance: number; width: number }[] = [];
  for (let i = 1; i < words.length; i++) {
    const from = words[i - 1].end;
    const to = words[i].start;
    gaps.push({
      index: i,
      distance: Math.max(0, from - boundary, boundary - to),
      width: Math.max(0, to - from),
    });
  }
  if (gaps.length === 0) return null;
  // A pause the boundary falls inside is where the voice changes.
  const inside = gaps.find((gap) => gap.distance === 0 && gap.width > 0);
  if (inside) return inside.index;
  const nearest = Math.min(...gaps.map((gap) => gap.distance));
  // Nearest first; among equals, the earlier gap.
  const closest = (list: typeof gaps) =>
    list.reduce((best, gap) => (gap.distance < best.distance ? gap : best));
  const pauses = gaps.filter(
    (gap) => gap.width >= MIN_PAUSE - 1e-9 && gap.distance <= nearest + PAUSE_SLACK,
  );
  return closest(pauses.length > 0 ? pauses : gaps).index;
}
