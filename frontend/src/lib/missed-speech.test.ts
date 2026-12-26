import { describe, expect, it } from "vitest";

import {
  MISSED_SPEECH_MIN_OVERLAP_SECONDS,
  missedSpeechMarks,
  overlappingWindows,
} from "./missed-speech";

const WINDOW = [{ start: 30, end: 59.5 }];

describe("overlappingWindows", () => {
  it("marks a line inside the window, even one starting well into it", () => {
    // The restored segment often starts after the skipped speech.
    expect(overlappingWindows(42.66, 59.4, WINDOW)).toEqual(WINDOW);
  });

  it("marks each child of a split line", () => {
    expect(overlappingWindows(42.66, 50, WINDOW)).toEqual(WINDOW);
    expect(overlappingWindows(50, 59.4, WINDOW)).toEqual(WINDOW);
  });

  it("gives a merged line every window it covers, in order", () => {
    const two = [{ start: 0, end: 29 }, { start: 30, end: 59.5 }];
    expect(overlappingWindows(10, 45, two)).toEqual(two);
  });

  it("leaves a neighbour that only touches the edge unmarked", () => {
    expect(overlappingWindows(59.5, 70, WINDOW)).toEqual([]);
    expect(overlappingWindows(59.5 - MISSED_SPEECH_MIN_OVERLAP_SECONDS, 70, WINDOW)).toEqual([]);
    expect(
      overlappingWindows(59.5 - MISSED_SPEECH_MIN_OVERLAP_SECONDS - 0.01, 70, WINDOW),
    ).toEqual(WINDOW);
  });

  it("returns one shared empty array when nothing is flagged", () => {
    const a = overlappingWindows(0, 10, []);
    expect(a).toEqual([]);
    expect(overlappingWindows(0, 10, undefined)).toBe(a);
    expect(overlappingWindows(100, 110, WINDOW)).toBe(a);
  });
});

describe("missedSpeechMarks", () => {
  const lines = [
    { start: 0, end: 8 },
    { start: 42.66, end: 50 },
    { start: 50, end: 59.4 },
    { start: 60, end: 70 },
  ];

  it("projects windows onto the current lines by time", () => {
    const { byLine, unmatched } = missedSpeechMarks(lines, WINDOW);
    expect(byLine.map((m) => m.length)).toEqual([0, 1, 1, 0]);
    expect(unmatched).toEqual([]);
  });

  it("marks only a window's first line as first", () => {
    const { byLine } = missedSpeechMarks(lines, WINDOW);
    expect(byLine[1]).toEqual([{ window: WINDOW[0], first: true }]);
    expect(byLine[2]).toEqual([{ window: WINDOW[0], first: false }]);
  });

  it("a merged line covering two windows is first for both", () => {
    const two = [{ start: 0, end: 29 }, { start: 30, end: 59.5 }];
    const { byLine } = missedSpeechMarks([{ start: 10, end: 45 }, { start: 45, end: 59 }], two);
    expect(byLine[0].map((m) => m.first)).toEqual([true, true]);
    expect(byLine[1]).toEqual([{ window: two[1], first: false }]);
  });

  it("lists a window no line overlaps as unmatched (the empty-window case)", () => {
    const empty = { start: 20, end: 28 };
    const { byLine, unmatched } = missedSpeechMarks(lines, [empty, ...WINDOW]);
    expect(unmatched).toEqual([empty]);
    expect(byLine.map((m) => m.length)).toEqual([0, 1, 1, 0]);
  });

  it("with no lines at all, every window is unmatched", () => {
    expect(missedSpeechMarks([], WINDOW).unmatched).toEqual(WINDOW);
  });

  it("shares one frozen empty array for unmarked lines and no windows", () => {
    const none = missedSpeechMarks(lines, []);
    expect(none.byLine[0]).toBe(none.byLine[3]);
    expect(missedSpeechMarks(lines, WINDOW).byLine[0]).toBe(none.byLine[0]);
    expect(none.unmatched).toEqual([]);
  });
});
