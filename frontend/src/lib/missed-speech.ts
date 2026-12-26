// "Possible missed speech" (issue #837). On a vocabulary run the whisper
// service flags the parts of the recording where it decoded much less text than
// the detected speech; the server sends those windows (original timeline) as
// `missedSpeechWindows`. Lines are matched to them by time overlap when the
// transcript renders, so a split or merged line keeps exactly the marks its
// time span earns. Pure helpers, unit-testable without a DOM.

export interface MissedSpeechWindow {
  start: number;
  end: number;
}

// A line counts as overlapping a window only past this much shared time, so a
// neighbouring line whose rounded word times touch the window's edge is not
// marked.
export const MISSED_SPEECH_MIN_OVERLAP_SECONDS = 0.05;

const NONE: readonly MissedSpeechWindow[] = Object.freeze([]);

// The flagged windows a line overlaps, in the server's (time) order. Returns a
// shared frozen empty array for the common no-flag case so memoized rows keep
// a stable prop.
export function overlappingWindows(
  start: number,
  end: number,
  windows: readonly MissedSpeechWindow[] | undefined,
): readonly MissedSpeechWindow[] {
  if (!windows || windows.length === 0) return NONE;
  const hits = windows.filter(
    (w) => Math.min(end, w.end) - Math.max(start, w.start) > MISSED_SPEECH_MIN_OVERLAP_SECONDS,
  );
  return hits.length === 0 ? NONE : hits;
}

// One flagged window as one line shows it. `first` is true on the first line
// (in transcript order) that overlaps the window: that line carries the full
// explanation, later lines in the same window a short marker (a window can hold
// up to 30 s of speech, so repeating the sentence on every line is noise).
export interface MissedSpeechMark {
  window: MissedSpeechWindow;
  first: boolean;
}

const NO_MARKS: readonly MissedSpeechMark[] = Object.freeze([]);

export interface MissedSpeechProjection {
  // One entry per line; the shared frozen empty array for unmarked lines, so
  // memoized rows keep a stable prop.
  byLine: readonly (readonly MissedSpeechMark[])[];
  // Flagged windows no line overlaps (an empty decode, or a line deleted or
  // merged away). The island lists these on their own so a flag never vanishes.
  unmatched: readonly MissedSpeechWindow[];
}

export function missedSpeechMarks(
  segments: readonly { start: number; end: number }[],
  windows: readonly MissedSpeechWindow[] | undefined,
): MissedSpeechProjection {
  if (!windows || windows.length === 0) {
    return { byLine: segments.map(() => NO_MARKS), unmatched: NONE };
  }
  const seen = new Set<MissedSpeechWindow>();
  const byLine = segments.map((seg) => {
    const hits = overlappingWindows(seg.start, seg.end, windows);
    if (hits.length === 0) return NO_MARKS;
    return hits.map((window) => {
      const first = !seen.has(window);
      seen.add(window);
      return { window, first };
    });
  });
  const unmatched = windows.filter((w) => !seen.has(w));
  return { byLine, unmatched: unmatched.length === 0 ? NONE : unmatched };
}
