import { describe, expect, it } from "vitest";

import {
  heardNameBlockedText,
  foldName,
  heardNameKey,
  heardNameViews,
  type HeardNameSegment,
} from "./heard-name";
import foldCases from "./name-fold-cases.json";
import type { HeardNameShape, LabelStateShape } from "./speaker-bands";

const heard = (over: Partial<HeardNameShape> = {}): HeardNameShape => ({
  name: "Priya",
  quote: { before: "Hi, I'm ", name: "Priya", after: ", I run the lab." },
  start: 4,
  segmentId: "seg-a",
  wordStart: null,
  lineText: "Hi, I'm Priya, I run the lab.",
  blocked: null,
  ...over,
});

const state = (over: Partial<LabelStateShape> = {}): LabelStateShape => ({
  label: "SPEAKER_00",
  displayName: "Voice 1",
  paletteIndex: 0,
  turnCount: 2,
  totalSeconds: 9,
  resolution: "unresolved",
  speakerId: null,
  speakerName: null,
  cosineConfidence: null,
  cosineSpeakerId: null,
  cosineSpeakerName: null,
  cosineGrounded: false,
  llmHintName: null,
  band: null,
  bandReason: null,
  candidatePromptAllowed: true,
  candidateSpeakerId: null,
  candidateSpeakerName: null,
  matchDecision: null,
  matchReason: null,
  matchSimilarity: null,
  matchMargin: null,
  matchVoteAgreement: null,
  matchEligibleSeconds: 0,
  heardName: heard(),
  ...over,
});

const line = (over: Partial<HeardNameSegment> = {}): HeardNameSegment => ({
  segmentId: "seg-a",
  wordStart: null,
  label: "SPEAKER_00",
  speaker: "Voice 1",
  text: "Hi, I'm Priya, I run the lab.",
  ...over,
});

const other = line({
  segmentId: "seg-b",
  label: "SPEAKER_01",
  speaker: "Voice 2",
  text: "Hello.",
});

describe("heardNameViews", () => {
  it("offers the name on an unresolved voice whose line is unchanged", () => {
    const views = heardNameViews([state()], [other, line()], []);
    expect(views.get("SPEAKER_00")).toEqual({
      label: "SPEAKER_00",
      name: "Priya",
      quote: { before: "Hi, I'm ", name: "Priya", after: ", I run the lab." },
      start: 4,
      segmentIndex: 1,
      blocked: null,
      placeholder: false,
    });
  });

  it("offers it on an auto-saved voice the server marked as a placeholder", () => {
    const placeholder = heard({ placeholder: true });
    const views = heardNameViews(
      [state({ resolution: "auto_enroll", heardName: placeholder })],
      [line()],
      [],
    );
    expect(views.get("SPEAKER_00")?.placeholder).toBe(true);
  });

  it("drops the suggestion once the voice is ruled on", () => {
    for (const resolution of [
      "human_assign",
      "human_exclude",
      "human_unknown",
      "auto_enroll",
    ]) {
      expect(heardNameViews([state({ resolution })], [line()], []).size).toBe(
        0,
      );
    }
  });

  it("drops the suggestion when its line was edited, split away or reassigned", () => {
    const cases: HeardNameSegment[][] = [
      [line({ text: "Hi, I'm Pria." })],
      [line({ wordStart: 0 }), line({ wordStart: 4, text: "I run the lab." })],
      [line({ speaker: "Sam" })],
      [line({ label: "SPEAKER_01" })],
      [other],
    ];
    for (const segments of cases) {
      expect(heardNameViews([state()], segments, []).size).toBe(0);
    }
  });

  it("finds a split piece by its word offset", () => {
    const piece = heard({ wordStart: 3, lineText: "I'm Priya." });
    const views = heardNameViews(
      [state({ heardName: piece })],
      [
        line({ wordStart: 0, text: "Okay, right." }),
        line({ wordStart: 3, text: "I'm Priya." }),
      ],
      [],
    );
    expect(views.get("SPEAKER_00")?.segmentIndex).toBe(1);
  });

  it("holds the button back when the roster already has the name, in any case", () => {
    const views = heardNameViews(
      [state()],
      [line()],
      [{ displayName: "priya" }],
    );
    expect(views.get("SPEAKER_00")?.blocked).toBe("name_taken");
  });

  it("folds apostrophes, spacing and case like the server", () => {
    const views = heardNameViews(
      [state({ heardName: heard({ name: "Liam O'Neil" }) })],
      [line()],
      [{ displayName: "liam  O\u2019neil" }],
    );
    expect(views.get("SPEAKER_00")?.blocked).toBe("name_taken");
    expect(foldName("O\u2019Neil")).toBe(foldName("o'neil"));
  });

  it("keeps the server's reason when it gave one", () => {
    const views = heardNameViews(
      [state({ heardName: heard({ blocked: "name_unavailable" }) })],
      [line()],
      [{ displayName: "Priya" }],
    );
    expect(views.get("SPEAKER_00")?.blocked).toBe("name_unavailable");
  });

  it("gives nothing for a voice with no heard name", () => {
    expect(
      heardNameViews([state({ heardName: null })], [line()], []).size,
    ).toBe(0);
    expect(
      heardNameViews([state({ heardName: undefined })], [line()], []).size,
    ).toBe(0);
  });
});

describe("foldName", () => {
  it.each(foldCases.cases)(
    "folds $input like the server",
    ({ input, folded }) => {
      expect(foldName(input)).toBe(folded);
    },
  );
});

describe("heardNameBlockedText", () => {
  const view = {
    label: "SPEAKER_00",
    name: "Priya",
    quote: { before: "", name: "Priya", after: "" },
    start: 0,
    segmentIndex: 0,
    placeholder: false,
  };

  it("says why there is no button, in plain words", () => {
    expect(
      heardNameBlockedText({ ...view, blocked: "name_taken" }, null),
    ).toMatch(/already on your list of people/);
    expect(
      heardNameBlockedText({ ...view, blocked: "name_unavailable" }, null),
    ).toMatch(/merged or archived/);
    expect(
      heardNameBlockedText({ ...view, blocked: "voice_match" }, "Sam"),
    ).toBe(
      "This voice sounds like Sam, but in this recording it says its name is Priya. Play the line before you choose.",
    );
    expect(
      heardNameBlockedText({ ...view, blocked: "voice_agrees" }, "Priya"),
    ).toMatch(/^Heard \u201cPriya\u201d in this recording/);
    expect(heardNameBlockedText({ ...view, blocked: null }, null)).toBeNull();
  });

  it("keys a suggestion by voice and name", () => {
    expect(heardNameKey({ label: "SPEAKER_00", name: "Priya" })).not.toBe(
      heardNameKey({ label: "SPEAKER_00", name: "Sam" }),
    );
  });
});
