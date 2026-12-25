// @vitest-environment jsdom
import { renderHook } from "@testing-library/react";
import { expect, it, vi } from "vitest";

import type { Segment } from "../components/TranscriptPlayer";
import { useSegmentPatch } from "./editor-mutations";

const turns = [
  { speaker: "Alex", text: "Good morning,", start: 0 },
  { speaker: "Sam", text: "thanks", start: 1.2 },
];
const line: Segment = {
  start: 0, end: 2, speaker: "Alex", label: "S0", paletteIndex: 0, confidence: null,
  segmentId: "seg-0", sourceSegmentId: "seg-0", text: "Good morning, thanks",
  reviewTarget: true, verified: false, corrected: false, wordStart: null, wordEnd: null,
  wordRangeSpeakerId: null, corrections: null, exportTurns: turns,
};

function patch(text: string): Segment {
  const setSegments = vi.fn();
  const { result } = renderHook(() => useSegmentPatch([line], setSegments, vi.fn()));
  const [patched] = result.current(0, {
    verified: true, corrected: text !== line.text, text, progress: { verified: 1, total: 1 },
  });
  return patched;
}

// #742 review: the note quotes the text it was computed from, so a save that
// changes the text drops it instead of quoting words that are gone.
it("drops the export-turns note when a save changes the text", () => {
  expect(patch("Good morning, and thanks").exportTurns).toBeNull();
});

it("keeps the note when a verify leaves the text alone", () => {
  expect(patch(line.text).exportTurns).toEqual(turns);
});
