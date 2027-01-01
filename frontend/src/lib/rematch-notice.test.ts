import { describe, expect, it } from "vitest";

import { REFUSED_SUFFIX, rematchChanges, rematchNotice } from "./rematch-notice";
import type { LabelStateShape } from "./speaker-bands";

function state(label: string, over: Partial<LabelStateShape> = {}): LabelStateShape {
  return {
    label, displayName: label.replace("SPEAKER_0", "Voice "), paletteIndex: 0, turnCount: 3,
    totalSeconds: 9, resolution: "unresolved", speakerId: null, speakerName: null,
    cosineConfidence: null, cosineSpeakerId: null, cosineSpeakerName: null,
    cosineGrounded: false, llmHintName: null, band: null, bandReason: null,
    candidatePromptAllowed: false, candidateSpeakerId: null, candidateSpeakerName: null,
    matchDecision: null, matchReason: null, matchSimilarity: null,
    matchMargin: null, matchVoteAgreement: null, matchEligibleSeconds: 0,
    ...over,
  };
}

const grounded = (label: string, id: string, name: string) =>
  state(label, {
    resolution: "grounded_cosine", speakerId: id, speakerName: name, displayName: name,
  });
const suggested = (label: string, id: string, name: string) =>
  state(label, { candidateSpeakerId: id, candidateSpeakerName: name });

describe("rematchNotice", () => {
  it("announces nothing when only the diagnostics changed", () => {
    const before = [state("SPEAKER_03", { matchSimilarity: 0.41 })];
    const after = [state("SPEAKER_03", { matchSimilarity: 0.52, matchReason: "margin" })];
    expect(rematchNotice(before, after)).toBeNull();
    expect(rematchChanges(before, after)).toEqual([]);
  });

  it("names the person a voice now resolves to", () => {
    expect(rematchNotice([state("SPEAKER_03")], [grounded("SPEAKER_03", "c", "Carla Audit6")]))
      .toBe("Voxint checked this recording again after you named a voice: Voice 3 is now Carla Audit6.");
  });

  it("points a new suggestion at the rail", () => {
    expect(rematchNotice([state("SPEAKER_03")], [suggested("SPEAKER_03", "b", "Bruno Audit6")]))
      .toBe("Voice 3 may be Bruno Audit6. Check it in the rail.");
  });

  it("names an unnamed suggestion the way its card does, never its stored name (#935)", () => {
    const unnamed = state("SPEAKER_03", {
      candidateSpeakerId: "v9", candidateSpeakerName: "Voice 9",
      candidateUnnamed: true, candidateFromRecording: "e-5min.wav",
    });
    expect(rematchNotice([state("SPEAKER_03")], [unnamed]))
      .toBe("Voice 3 may be an unnamed voice from e-5min.wav. Check it in the rail.");
  });

  it("does not repeat a suggestion the voice already had", () => {
    const same = suggested("SPEAKER_03", "b", "Bruno Audit6");
    expect(rematchNotice([same], [{ ...same, matchSimilarity: 0.7 }])).toBeNull();
  });

  it("combines several voices into one line", () => {
    const before = [state("SPEAKER_03"), state("SPEAKER_05"), state("SPEAKER_04"), state("SPEAKER_06")];
    const after = [
      grounded("SPEAKER_03", "c", "Carla Audit6"),
      grounded("SPEAKER_05", "d", "Dev Audit6"),
      suggested("SPEAKER_04", "b", "Bruno Audit6"),
      suggested("SPEAKER_06", "e", "Eve Audit6"),
    ];
    expect(rematchNotice(before, after)).toBe(
      "Voxint checked this recording again after you named a voice: " +
        "Voice 3 is now Carla Audit6 and Voice 5 is now Dev Audit6. " +
        "Voice 4 may be Bruno Audit6 and Voice 6 may be Eve Audit6. Check them in the rail.",
    );
  });

  it("says when a voice lost its match", () => {
    expect(rematchNotice([grounded("SPEAKER_03", "a", "Ada Audit6")], [state("SPEAKER_03")]))
      .toBe("Voice 3 is no longer matched to Ada Audit6.");
  });

  it("adds that nothing was saved to a refused write", () => {
    const line = rematchNotice([state("SPEAKER_03")], [grounded("SPEAKER_03", "c", "Carla Audit6")], {
      refused: true,
    });
    expect(line).toBe(
      "Voxint checked this recording again after you named a voice: Voice 3 is now Carla Audit6. " +
        REFUSED_SUFFIX,
    );
    expect(REFUSED_SUFFIX).toBe("Nothing was saved. Check the voice and try again.");
  });

  it("still says nothing was saved when the refusal changed nothing visible", () => {
    expect(rematchNotice([state("SPEAKER_03")], [state("SPEAKER_03")], { refused: true })).toBe(
      `Voxint checked this recording again while you worked. ${REFUSED_SUFFIX}`,
    );
  });
});
