import { describe, expect, it } from "vitest";

import { findSilentVoices, suggestedCutIndex, type SilentVoiceSegment } from "./silent-voices";

const line = (over: Partial<SilentVoiceSegment> = {}): SilentVoiceSegment => ({
  start: 0, end: 10.78, speaker: "Voice 1", label: "SPEAKER_00", sourceSegmentId: "seg-a", ...over,
});
const turn = (label: string, start: number, end: number) => ({
  start, end, label, paletteIndex: null, overlap: false,
});

describe("findSilentVoices", () => {
  it("finds a voice whose turns sit inside another voice's line", () => {
    const voices = findSilentVoices(
      [turn("SPEAKER_01", 0, 3), turn("SPEAKER_00", 3.5, 10.78)],
      [line()],
    );
    expect([...voices.keys()]).toEqual(["SPEAKER_01"]);
    expect(voices.get("SPEAKER_01")).toEqual({
      label: "SPEAKER_01", start: 0, end: 3, turnCount: 1, turnNumber: 1,
      hostIndex: 0, hostSpeaker: "Voice 1", status: "splittable", hostSplittable: true,
      assignedTo: null, midLine: false, hostEdited: false,
      // The turn starts with the line, so the cut goes where it ends.
      boundary: 3,
    });
  });

  it("flags a host line whose words the operator edited (#872)", () => {
    const voice = findSilentVoices(
      [turn("SPEAKER_01", 0, 3)],
      [line({ corrected: true })],
    ).get("SPEAKER_01");
    expect(voice).toMatchObject({ status: "splittable", hostSplittable: true, hostEdited: true });
  });

  it("leaves out every voice that has a line of its own", () => {
    expect(findSilentVoices([turn("SPEAKER_00", 0, 5)], [line()]).size).toBe(0);
  });

  it("cuts at the turn's start when it begins inside the line, and counts its turns", () => {
    const voice = findSilentVoices(
      [turn("SPEAKER_02", 9, 10), turn("SPEAKER_02", 6, 8)],
      [line({ end: 5 }), line({ start: 5, end: 12, sourceSegmentId: "seg-b", speaker: "Priya" })],
    ).get("SPEAKER_02");
    expect(voice).toMatchObject({
      start: 6, end: 8, turnCount: 2, turnNumber: 1, hostIndex: 1, hostSpeaker: "Priya",
      boundary: 6, midLine: true,
    });
  });

  it("marks a host line that is already split as not splittable", () => {
    const voice = findSilentVoices(
      [turn("SPEAKER_01", 0, 3)],
      [line({ end: 4 }), line({ start: 4, end: 10.78 })],
    ).get("SPEAKER_01");
    expect(voice).toMatchObject({ hostIndex: 0, status: "unassigned", hostSplittable: false });
  });

  it("names who the split piece went to once it has its own speaker", () => {
    const voice = findSilentVoices(
      [turn("SPEAKER_01", 0, 3)],
      [
        line({ end: 3.1, speaker: "Dana", wordRangeSpeakerId: "sp-dana" }),
        line({ start: 3.1, end: 10.78 }),
      ],
    ).get("SPEAKER_01");
    expect(voice).toMatchObject({ hostIndex: 0, status: "assigned", assignedTo: "Dana" });
  });

  it("moves on to the next turn once the first one's line is split and assigned", () => {
    const voice = findSilentVoices(
      [turn("SPEAKER_01", 0, 3), turn("SPEAKER_01", 13, 14)],
      [
        line({ end: 3.1, speaker: "Dana", wordRangeSpeakerId: "sp-dana" }),
        line({ start: 3.1, end: 10.78 }),
        line({ start: 11, end: 15, sourceSegmentId: "seg-b", speaker: "Priya" }),
      ],
    ).get("SPEAKER_01");
    expect(voice).toMatchObject({
      start: 13, end: 14, turnNumber: 2, turnCount: 2, hostIndex: 2, status: "splittable",
    });
  });

  it("stays on a split piece still waiting for a speaker before a later whole line", () => {
    const voice = findSilentVoices(
      [turn("SPEAKER_01", 0, 3), turn("SPEAKER_01", 13, 14)],
      [
        line({ end: 3.1 }),
        line({ start: 3.1, end: 10.78 }),
        line({ start: 11, end: 15, sourceSegmentId: "seg-b", speaker: "Priya" }),
      ],
    ).get("SPEAKER_01");
    expect(voice).toMatchObject({ turnNumber: 1, hostIndex: 0, status: "unassigned" });
  });

  it("prefers a split piece still waiting for a speaker over a settled one", () => {
    const voice = findSilentVoices(
      [turn("SPEAKER_01", 0, 3), turn("SPEAKER_01", 11, 12)],
      [
        line({ end: 3.1, speaker: "Dana", wordRangeSpeakerId: "sp-dana" }),
        line({ start: 3.1, end: 10.78 }),
        line({ start: 10.78, end: 12.1, sourceSegmentId: "seg-b" }),
        line({ start: 12.1, end: 15, sourceSegmentId: "seg-b" }),
      ],
    ).get("SPEAKER_01");
    expect(voice).toMatchObject({ turnNumber: 2, hostIndex: 2, status: "unassigned" });
  });

  it("tells a line with no stored segment apart from a split one", () => {
    const voice = findSilentVoices(
      [turn("SPEAKER_01", 0, 3)],
      [line({ sourceSegmentId: null })],
    ).get("SPEAKER_01");
    expect(voice).toMatchObject({ status: "unrecorded", hostSplittable: false });
  });

  it("reports no host when the turn falls between lines", () => {
    const voice = findSilentVoices([turn("SPEAKER_01", 11, 12)], [line()]).get("SPEAKER_01");
    expect(voice).toMatchObject({ hostIndex: null, hostSpeaker: null, status: "gap", hostSplittable: false });
  });
});

describe("suggestedCutIndex", () => {
  const words = [
    { start: 0, end: 0.9 }, { start: 1, end: 2.9 }, { start: 3.0, end: 3.36 },
    { start: 4.06, end: 4.5 }, { start: 4.6, end: 5 },
  ];

  it("picks the word gap nearest the boundary", () => {
    expect(suggestedCutIndex(words, 3.7)).toBe(3);
    expect(suggestedCutIndex(words, 0.95)).toBe(1);
  });

  // The audit's line (#872): the voice starts at "Pearl" (18.60 s) after a
  // pause from 17.63 s, and "Pearl" runs straight into "saw" at 18.88 s.
  const pearl = [
    { start: 16.9, end: 17.63 }, { start: 18.6, end: 18.88 },
    { start: 18.88, end: 19.2 }, { start: 19.3, end: 19.8 },
  ];

  it("cuts at the pause before the voice, not at a touching word", () => {
    // Diarization put the turn's start at 18.582, inside the pause.
    expect(suggestedCutIndex(pearl, 18.582)).toBe(1);
  });

  it("prefers the pause when the turn starts a little into the first word", () => {
    expect(suggestedCutIndex(pearl, 18.7)).toBe(1);
    expect(suggestedCutIndex(pearl, 18.8)).toBe(1);
  });

  it("keeps the pause the boundary sits in over a wider one nearby", () => {
    const words = [
      { start: 0, end: 1 }, { start: 1.15, end: 1.3 }, { start: 2.0, end: 2.4 },
    ];
    expect(suggestedCutIndex(words, 1.1)).toBe(1);
  });

  it("keeps a short first word with the voice that says it (review M1)", () => {
    // "Yeah" (1.08 to 1.3 s) opens the voice; a wider pause follows it.
    const words = [{ start: 0, end: 1 }, { start: 1.08, end: 1.3 }, { start: 1.6, end: 2 }];
    expect(suggestedCutIndex(words, 1.1)).toBe(1);
    // The same when the voice ends just inside a short last word.
    const tail = [{ start: 0, end: 0.4 }, { start: 0.7, end: 0.9 }, { start: 0.95, end: 2 }];
    expect(suggestedCutIndex(tail, 0.88)).toBe(2);
  });

  it("handles a boundary outside the line and overlapping word timings", () => {
    expect(suggestedCutIndex(pearl, 10)).toBe(1);
    expect(suggestedCutIndex(pearl, 30)).toBe(3);
    const overlapping = [{ start: 0, end: 1.2 }, { start: 1, end: 2 }, { start: 2.5, end: 3 }];
    expect(suggestedCutIndex(overlapping, 1.1)).toBe(1);
  });

  it("still follows a boundary well past the pause", () => {
    expect(suggestedCutIndex(pearl, 19.25)).toBe(3);
  });

  it("cuts after the voice when the boundary is the end of its turn", () => {
    // A voice that opens the line and stops in the pause after "Pearl saw".
    const words = [
      { start: 0, end: 0.4 }, { start: 0.4, end: 0.8 },
      { start: 1.6, end: 2.0 }, { start: 2.0, end: 2.4 },
    ];
    expect(suggestedCutIndex(words, 0.9)).toBe(2);
    expect(suggestedCutIndex(words, 1.5)).toBe(2);
  });

  it("has no suggestion for a one-word line", () => {
    expect(suggestedCutIndex([{ start: 0, end: 1 }], 0.5)).toBeNull();
  });
});
