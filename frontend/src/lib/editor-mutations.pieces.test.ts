// @vitest-environment jsdom
import { renderHook } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import type { Segment } from "../components/TranscriptPlayer";
import { linePiecesToken, useSegmentPatch, verifyFields } from "./editor-mutations";

// Slice 3: a split line's pieces each have their own edited flag and mark.
const base: Segment = {
  start: 0, end: 2, speaker: "Alex", label: "S0", paletteIndex: 0, confidence: null,
  segmentId: "seg-0", sourceSegmentId: "seg-0", text: "Good morning,",
  reviewTarget: true, verified: false, corrected: false, wordStart: 0, wordEnd: 2,
  wordRangeSpeakerId: null, corrections: null, splitRevision: "rev-1",
  piecesToken: "ptok-1", pieceVerified: false,
};
const pieces: Segment[] = [
  base,
  { ...base, start: 1, text: "thanks, all", reviewTarget: false, wordStart: 2, wordEnd: 4,
    corrected: true },
  { ...base, start: 1.5, text: "of you", reviewTarget: false, wordStart: 4, wordEnd: 6 },
];
const whole: Segment = {
  ...base, segmentId: "seg-1", sourceSegmentId: "seg-1", text: "Bye.", wordStart: null,
  wordEnd: null, splitRevision: null, piecesToken: null, pieceVerified: null,
};

describe("a line verify on a split line", () => {
  function verify(): Segment[] {
    const { result } = renderHook(() => useSegmentPatch([...pieces, whole], vi.fn(), vi.fn()));
    return result.current(2, {
      verified: true, corrected: false, text: "Good morning, thanks all of you",
      piecesToken: "ptok-2", progress: { verified: 1, total: 2 },
    });
  }

  it("keeps each piece's own edited flag", () => {
    expect(verify().map((s) => s.corrected)).toEqual([false, true, false, false]);
  });

  it("marks every piece and adopts the fresh pieces token", () => {
    const patched = verify();
    expect(patched.slice(0, 3).map((s) => [s.verified, s.pieceVerified, s.piecesToken])).toEqual(
      [[true, true, "ptok-2"], [true, true, "ptok-2"], [true, true, "ptok-2"]],
    );
    expect(patched[3]).toBe(whole);
  });

  it("keeps each piece's own text", () => {
    expect(verify().slice(0, 3).map((s) => s.text)).toEqual(pieces.map((s) => s.text));
  });
});

describe("verifyFields", () => {
  it("sends the line's pieces token from the segments on screen", () => {
    expect(verifyFields(pieces, pieces[2], true)).toEqual({
      verified: "true", pieces_token: "ptok-1",
    });
  });

  it("sends none for a line without cuts", () => {
    expect(verifyFields([whole], whole, false)).toEqual({ verified: "false" });
    expect(linePiecesToken([whole], "seg-1")).toBeNull();
    expect(linePiecesToken(pieces, null)).toBeNull();
  });
});
