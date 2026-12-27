import { describe, expect, it } from "vitest";

import type { Segment } from "../components/TranscriptPlayer";
import {
  isLastPiece,
  isSplitPiece,
  isTarget,
  isWalkStop,
  lineIndex,
  linesAt,
  nextTarget,
  siblingCount,
} from "./editor-mutations";

function seg(overrides: Partial<Segment> = {}): Segment {
  return {
    start: 0,
    end: 1,
    speaker: "SPEAKER_00",
    text: "hello",
    label: null,
    paletteIndex: null,
    confidence: null,
    segmentId: "s1",
    verified: false,
    corrected: false,
    sourceSegmentId: "s1",
    reviewTarget: true,
    wordStart: null,
    wordEnd: null,
    wordRangeSpeakerId: null,
    corrections: null,
    ...overrides,
  };
}

describe("isTarget", () => {
  it("returns true for an unverified review target", () => {
    expect(isTarget(seg())).toBe(true);
  });

  it("returns false when verified", () => {
    expect(isTarget(seg({ verified: true }))).toBe(false);
  });

  it("returns false when not a review target", () => {
    expect(isTarget(seg({ reviewTarget: false }))).toBe(false);
  });
});

describe("siblingCount", () => {
  it("returns 0 for null sourceSegmentId", () => {
    expect(siblingCount([seg()], null)).toBe(0);
  });

  it("counts segments sharing the same sourceSegmentId", () => {
    const segs = [
      seg({ sourceSegmentId: "p1", segmentId: "c1" }),
      seg({ sourceSegmentId: "p1", segmentId: "c2" }),
      seg({ sourceSegmentId: "p2", segmentId: "c3" }),
    ];
    expect(siblingCount(segs, "p1")).toBe(2);
    expect(siblingCount(segs, "p2")).toBe(1);
    expect(siblingCount(segs, "p3")).toBe(0);
  });
});

describe("nextTarget", () => {
  it("finds the next target at or after `from`", () => {
    const segs = [
      seg({ verified: true }),
      seg({ segmentId: "s2", sourceSegmentId: "s2" }),
      seg({ segmentId: "s3", sourceSegmentId: "s3" }),
    ];
    expect(nextTarget(segs, 0)).toBe(1);
    expect(nextTarget(segs, 1)).toBe(1);
    expect(nextTarget(segs, 2)).toBe(2);
  });

  it("wraps around when no target after `from`", () => {
    const segs = [
      seg({ segmentId: "s1", sourceSegmentId: "s1" }),
      seg({ verified: true }),
    ];
    expect(nextTarget(segs, 1)).toBe(0);
  });

  it("returns -1 when no targets exist", () => {
    const segs = [
      seg({ verified: true }),
      seg({ verified: true }),
    ];
    expect(nextTarget(segs, 0)).toBe(-1);
  });

  it("returns -1 for empty segments", () => {
    expect(nextTarget([], 0)).toBe(-1);
  });
});

// #833: a split line's pieces, then a whole line.
function splitLine(verified = false): Segment[] {
  return [
    seg({ segmentId: "p1", sourceSegmentId: "p1", wordStart: 0, wordEnd: 2, verified }),
    seg({
      segmentId: "p1", sourceSegmentId: "p1", wordStart: 2, wordEnd: 4,
      reviewTarget: false, verified,
    }),
    seg({ segmentId: "s2", sourceSegmentId: "s2" }),
  ];
}

describe("split pieces (#833)", () => {
  it("knows a piece and its line's last piece", () => {
    const segs = splitLine();
    expect(segs.map(isSplitPiece)).toEqual([true, true, false]);
    expect([0, 1, 2, 3].map((i) => isLastPiece(segs, i))).toEqual([false, true, false, false]);
    expect(isLastPiece([segs[0]], 0)).toBe(true);
  });

  it("stops the walk on every piece of an unverified line", () => {
    const segs = splitLine();
    expect(segs.map(isWalkStop)).toEqual([true, true, true]);
    expect(nextTarget(segs, 1)).toBe(1);
  });

  it("skips every piece once the line is verified", () => {
    const segs = splitLine(true);
    expect(segs.map(isWalkStop)).toEqual([false, false, true]);
    expect(nextTarget(segs, 0)).toBe(2);
  });

  it("counts a split line once as a review target", () => {
    expect(splitLine().filter(isTarget)).toHaveLength(2);
    expect(splitLine(true).filter(isTarget)).toHaveLength(1);
  });

  it("finds a line's first index", () => {
    expect(lineIndex(splitLine(), "p1")).toBe(0);
    expect(lineIndex(splitLine(), "s2")).toBe(2);
    expect(lineIndex(splitLine(), "nope")).toBe(-1);
  });
});

describe("linesAt", () => {
  const pieces = [
    seg({ sourceSegmentId: "p1", segmentId: "p1", wordStart: 0, wordEnd: 2 }),
    seg({ sourceSegmentId: "p1", segmentId: "p1", wordStart: 2, wordEnd: 5, reviewTarget: false }),
    seg({ sourceSegmentId: "p2", segmentId: "p2" }),
  ];

  it("counts the pieces of a split line once (#880)", () => {
    expect(linesAt(pieces, [0, 1, 2])).toBe(2);
    expect(linesAt(pieces, [1])).toBe(1);
  });

  it("counts each line with no parent id on its own", () => {
    const synthetic = [seg({ sourceSegmentId: null }), seg({ sourceSegmentId: null })];
    expect(linesAt(synthetic, [0, 1])).toBe(2);
  });

  it("ignores indexes past the end and an empty list", () => {
    expect(linesAt(pieces, [])).toBe(0);
    expect(linesAt(pieces, [7])).toBe(0);
  });
});
