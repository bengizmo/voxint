import { describe, expect, it } from "vitest";

import { canSaveAsNewPerson, noSampleNote, sampleProblemOf, SAMPLE_PROBLEM_TEXT } from "./sample-problems";

describe("sampleProblemOf (#880)", () => {
  it("reads the server's code, null included", () => {
    expect(sampleProblemOf({ sampleProblem: "too_short", matchReason: null })).toBe("too_short");
    // The field wins over a match reason that once meant the same.
    expect(sampleProblemOf({ sampleProblem: null, matchReason: "no_eligible_turns" })).toBeNull();
  });

  it("falls back to #872's match reasons for an older payload", () => {
    expect(sampleProblemOf({ matchReason: "no_eligible_turns" })).toBe("no_sample");
    expect(sampleProblemOf({ matchReason: "degenerate_centroid" })).toBe("unusable");
    expect(sampleProblemOf({ matchReason: "too_little_speech" })).toBeNull();
    expect(sampleProblemOf({ matchReason: null })).toBeNull();
  });
});

describe("canSaveAsNewPerson (#880)", () => {
  const speakers = [{ id: "v7", placeholder: true }, { id: "ada" }];
  it("is true for a voice with a sample", () => {
    expect(canSaveAsNewPerson({ sampleProblem: null, matchReason: null, speakerId: null }, speakers)).toBe(true);
  });
  it("is false for a voice with none", () => {
    expect(canSaveAsNewPerson({ sampleProblem: "too_short", matchReason: null, speakerId: null }, speakers)).toBe(false);
    // Given to a named person, a new name would still make a new person.
    expect(canSaveAsNewPerson({ sampleProblem: "too_short", matchReason: null, speakerId: "ada" }, speakers)).toBe(false);
  });
  it("is true for an auto-saved voice, which a new name renames in place", () => {
    expect(canSaveAsNewPerson({ sampleProblem: "too_short", matchReason: null, speakerId: "v7" }, speakers)).toBe(true);
  });
});

describe("noSampleNote (#880)", () => {
  it("gives the reason, then what to do", () => {
    expect(noSampleNote("noisy", true, true)).toBe(
      "Every turn of this voice has too much background noise to take a voice sample from. This voice can't be saved as a new person, so choose someone already named, or choose Can't tell.",
    );
    expect(noSampleNote("noisy", false, true)).toMatch(
      /can't be saved as a new person\. Choose Can't tell, or name another voice first and then choose that person here\.$/,
    );
  });
  it("offers naming another voice only when one can be named (delta D3)", () => {
    expect(noSampleNote("too_short", false, false)).toBe(
      `${SAMPLE_PROBLEM_TEXT.too_short} This voice can't be saved as a new person, so choose Can't tell.`,
    );
  });
  it("words an unknown code as having no sample", () => {
    expect(noSampleNote("future_code", true, true)).toMatch(/^Voxint has no voice sample of this voice\. /);
  });
  it("keeps every reason plain", () => {
    for (const text of Object.values(SAMPLE_PROBLEM_TEXT)) {
      expect(text).not.toMatch(/\u2014|label|identity|embedding|centroid/);
    }
  });
});
