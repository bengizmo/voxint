import { describe, expect, it } from "vitest";
import { downloadMarksNote, emissionKey, indexEmissions, markedExportTurns, markedWordCounts, marksClearedNotice, staleMarksNote, toggleWordMark, uncertainWords, WordMarksRequestGuard,
  type WordMarksPayload, type WordMarkUnit } from "./word-marks";

const unit: WordMarkUnit = { start: 1, end: 2, from: 2, to: 4, removed: null, protected: false, mark: null, listRemoves: false };
const payload: WordMarksPayload = { runId: "run", version: "1.hash", fillerListDefault: true, detectionError: null, emissions: [], stale: [], exportTurns: {} };

describe("word mark toggles", () => {
  it.each([
    [{ ...unit, mark: "keep" as const }, "f", "clear"],
    [{ ...unit, removed: "filler" as const }, "f", "keep"],
    [{ ...unit, removed: "phrase" as const }, "f", "keep"],
    [{ ...unit, protected: true }, "f", "keep"],
    [{ ...unit, mark: "omit" as const }, "o", "clear"],
    [unit, "o", "omit"],
    // #872: Keep on an omitted filler word switches it to kept (newest mark
    // wins); on an omitted ordinary word it clears the omit, leaving no keep.
    [{ ...unit, mark: "omit" as const, removed: "omit" as const, listRemoves: true }, "f", "keep"],
    [{ ...unit, mark: "omit" as const, removed: "omit" as const, listRemoves: false }, "f", "clear"],
  ] as const)("toggles %o via %s", (target, key, action) => {
    expect(toggleWordMark(target, key, null)).toEqual({ action });
  });
  it("refuses ordinary keep and broken detection while allowing clear/omit", () => {
    expect(toggleWordMark(unit, "f", null).error).toBe("Only a word the filler list removes can be kept.");
    expect(toggleWordMark({ ...unit, removed: "filler" }, "f", "broken").error).toBe("Filler detection is unavailable, so no word can be kept right now.");
    expect(toggleWordMark(unit, "f", "broken").error).toBe("Filler detection is unavailable, so no word can be kept right now.");
    expect(toggleWordMark({ ...unit, mark: "keep" }, "f", "broken").action).toBe("clear");
    expect(toggleWordMark(unit, "o", "broken").action).toBe("omit");
    // Bringing an omitted word back needs no filler detection.
    expect(toggleWordMark({ ...unit, mark: "omit", removed: "omit" }, "f", "broken").action).toBe("clear");
  });
});
it("keys unsplit null separately from child token zero", () => {
  const base = { segmentId: "seg", wordEnd: null, markable: true, reason: null, units: [] };
  const index = indexEmissions({ ...payload, emissions: [{ ...base, wordStart: null }, { ...base, wordStart: 0 }] });
  expect(index.get(emissionKey("seg", null))?.wordStart).toBeNull();
  expect(index.get(emissionKey("seg", 0))?.wordStart).toBe(0);
});
it("drops superseded responses and skips identical versions only at the same focus", () => {
  const guard = new WordMarksRequestGuard();
  const old = guard.begin();
  const newest = guard.begin();
  expect(guard.accept(old, payload, null)).toBe(false);
  expect(guard.accept(newest, payload, null)).toBe(true);
  expect(guard.accept(guard.begin(), payload, null)).toBe(false);
  expect(guard.accept(guard.begin(), payload, "seg")).toBe(true);
  const pending = guard.begin();
  guard.invalidate();
  expect(guard.accept(pending, { ...payload, version: "2.hash" }, "seg")).toBe(false);
  expect(guard.accept(guard.begin(), payload, "seg")).toBe(true);
});
it("announces cleared marks with singular/plural and no zero notice", () => {
  expect(marksClearedNotice(0)).toBeNull();
  expect(marksClearedNotice(1)).toBe("1 clean-up mark was cleared because the text changed.");
  expect(marksClearedNotice(2)).toBe("2 clean-up marks were cleared because the text changed.");
});

describe("the download menu's clean-up notes (#872)", () => {
  const emission = { segmentId: "seg", wordStart: null, wordEnd: null, markable: true, reason: null };
  const stale = { segmentId: "seg", start: 4, end: 5, segmentStart: 0 };
  it("counts the placed Omit marks and the stale ones, never keeps or detections", () => {
    const counts = markedWordCounts({
      ...payload,
      emissions: [
        { ...emission, units: [{ ...unit, mark: "omit" }, { ...unit, mark: "keep" }, { ...unit, removed: "filler" }] },
        { ...emission, wordStart: 3, units: [{ ...unit, mark: "omit" }] },
      ],
      stale: [{ ...stale, action: "omit" }, { ...stale, action: "keep" }],
    });
    expect(counts).toEqual({ omitted: 2, stale: 1 });
  });
  it("words the notes as the server menu does", () => {
    expect(downloadMarksNote(0)).toBeNull();
    expect(downloadMarksNote(1)).toBe("Reviewed downloads leave out 1 word you marked.");
    expect(downloadMarksNote(3)).toBe("Reviewed downloads leave out 3 words you marked.");
    expect(staleMarksNote(0)).toBeNull();
    expect(staleMarksNote(1)).toBe(
      "1 word you marked no longer matches its line, so it is left in. Press Clear on that line, then mark the word again.",
    );
    expect(staleMarksNote(2)).toBe(
      "2 words you marked no longer match their lines, so they are left in. Press Clear on those lines, then mark the words again.",
    );
  });
});

describe("the notes for someone who cannot edit marks (#872)", () => {
  it("says what the files hold, with no Clear advice and no 'you marked'", () => {
    expect(downloadMarksNote(1, false)).toBe("Reviewed downloads leave out 1 marked word.");
    expect(downloadMarksNote(2, false)).toBe("Reviewed downloads leave out 2 marked words.");
    expect(staleMarksNote(1, false)).toBe("1 marked word no longer matches its line, so it is left in.");
    expect(staleMarksNote(3, false)).toBe("3 marked words no longer match their lines, so they are left in.");
    expect(staleMarksNote(0, false)).toBeNull();
  });
});

describe("the editor's split note under marks (#872)", () => {
  const turns = [{ speaker: "Alex", text: "One", start: 0 }, { speaker: "Sam", text: "two", start: 1 }];
  const seg = { sourceSegmentId: "seg", wordStart: null, exportTurns: turns };
  it("keeps the line's own note until the marks load", () => {
    expect(markedExportTurns(seg, undefined)).toBe(turns);
  });
  it("takes the downloads' split from the marks payload", () => {
    const shorter = [turns[0], { ...turns[1], text: "too", start: 1.5 }];
    expect(markedExportTurns(seg, { ...payload, exportTurns: { seg: shorter } })).toBe(shorter);
  });
  it("shows no note once the marks leave one voice", () => {
    expect(markedExportTurns(seg, { ...payload, exportTurns: {} })).toBeNull();
  });
  it("never adds a note the line itself does not carry", () => {
    // A stale payload must not revive a note a text save or ruling dropped.
    const plain = { ...seg, exportTurns: null };
    expect(markedExportTurns(plain, { ...payload, exportTurns: { seg: turns } })).toBeNull();
  });
  it("keeps the line's own note when the payload has no exportTurns map", () => {
    const { exportTurns: _dropped, ...older } = payload;
    void _dropped;
    expect(markedExportTurns(seg, older)).toBe(turns);
  });
  it("keys a split piece's note by its first word (#901)", () => {
    const pieceSeg = { ...seg, wordStart: 2 };
    const mine = [turns[1]];
    const other = [turns[0]];
    const exportTurns = { "seg:2": mine, "seg:0": other, seg: turns };
    expect(markedExportTurns(pieceSeg, { ...payload, exportTurns })).toBe(mine);
    expect(markedExportTurns({ ...seg, wordStart: 5 }, { ...payload, exportTurns })).toBeNull();
  });
});

describe("uncertainWords", () => {
  it("names each doubted word without its punctuation, in order", () => {
    const unit = (from: number, to: number, speakerDoubt: "inferred" | "handoff" | null) =>
      ({ start: from, end: to, from, to, removed: null, protected: false, mark: null, listRemoves: false, speakerDoubt });
    const text = "Well, “maybe” so... ?";
    expect(uncertainWords(text, [unit(0, 5, "inferred"), unit(6, 13, null), unit(14, 19, "handoff"), unit(20, 21, "inferred")]))
      .toEqual([{ word: "Well", doubt: "inferred" }, { word: "so", doubt: "handoff" }, { word: "?", doubt: "inferred" }]);
  });
  it("keeps signs and symbols that belong to the word", () => {
    const unit = (from: number, to: number) =>
      ({ start: from, end: to, from, to, removed: null, protected: false, mark: null, listRemoves: false,
        speakerDoubt: "unsupported" as const });
    expect(uncertainWords("-5% C# (#3).", [unit(0, 3), unit(4, 6), unit(7, 12)]).map((w) => w.word))
      .toEqual(["-5%", "C#", "#3"]);
  });
});
