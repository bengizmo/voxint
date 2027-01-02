// @vitest-environment jsdom
import { renderHook } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

import type { Segment } from "../components/TranscriptPlayer";
import {
  adoptPieceWrite,
  linePiecesToken,
  pieceWriteFields,
  useSegmentPatch,
  verifyFields,
} from "./editor-mutations";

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

describe("a line verify's per-piece answer", () => {
  it("adopts each piece's own revision and mark", () => {
    const { result } = renderHook(() => useSegmentPatch([...pieces, whole], vi.fn(), vi.fn()));
    const patched = result.current(2, {
      verified: true, corrected: false, text: "", piecesToken: "ptok-3",
      pieces: [
        { wordStart: 0, pieceRevision: 1, pieceVerified: true },
        { wordStart: 2, pieceRevision: 3, pieceVerified: true },
        { wordStart: 4, pieceRevision: 2, pieceVerified: true },
      ],
      progress: { verified: 1, total: 2 },
    });
    expect(patched.slice(0, 3).map((s) => [s.pieceRevision, s.pieceVerified, s.piecesToken]))
      .toEqual([[1, true, "ptok-3"], [3, true, "ptok-3"], [2, true, "ptok-3"]]);
  });
});

describe("adoptPieceWrite", () => {
  const answer = {
    piece: {
      wordStart: 2, wordEnd: 4, text: "Thanks, all!", corrected: true, verified: true,
      pieceRevision: 4, splitRevision: "rev-1",
    },
    piecesToken: "ptok-9",
    progress: { verified: 0, total: 2 },
  };

  it("takes the piece's own state and the fresh token on every sibling", () => {
    const adopted = adoptPieceWrite([...pieces, whole], "seg-0", answer);
    expect(adopted.slice(0, 3).map((s) => s.piecesToken)).toEqual(["ptok-9", "ptok-9", "ptok-9"]);
    expect(adopted[1]).toMatchObject({
      text: "Thanks, all!", corrected: true, pieceVerified: true, pieceRevision: 4,
    });
    expect(adopted[0].text).toBe(pieces[0].text);
    expect(adopted[3]).toBe(whole);
  });

  it("marks the line's first piece verified only once every piece is", () => {
    const partly = adoptPieceWrite([...pieces, whole], "seg-0", answer);
    expect(partly[0].verified).toBe(false);
    const rest = partly.map((s, i) => (i === 0 || i === 2 ? { ...s, pieceVerified: true } : s));
    const all = adoptPieceWrite(rest, "seg-0", answer);
    expect(all[0].verified).toBe(true);
    expect(all[0].pieceVerified).toBe(true);
  });
});

describe("pieceWriteFields", () => {
  it("sends the line's token with every piece write", () => {
    const fields = pieceWriteFields([...pieces, whole], { ...pieces[1], pieceRevision: 3 });
    expect(fields).toEqual({
      word_end: "4", split_revision: "rev-1", piece_revision: "3", pieces_token: "ptok-1",
    });
  });

  it("sends the token this tab holds, so a stale tab's write is the server's to refuse", () => {
    // Tab B wrote piece 1; tab A never saw it and still holds ptok-1.
    const tabA = [...pieces, whole];
    expect(pieceWriteFields(tabA, tabA[2])?.pieces_token).toBe("ptok-1");
  });

  it("is null for a line that isn't split", () => {
    expect(pieceWriteFields([...pieces, whole], whole)).toBeNull();
  });
});
