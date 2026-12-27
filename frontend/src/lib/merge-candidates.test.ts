import { describe, expect, it } from "vitest";

import type { LabelStateShape } from "./speaker-bands";
import { findMergeCandidates, mergeTargetName } from "./merge-candidates";

function make(overrides: Partial<LabelStateShape> = {}): LabelStateShape {
  return {
    label: "SPEAKER_00",
    displayName: "Voice 1",
    paletteIndex: null,
    turnCount: 3,
    totalSeconds: 20,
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
    candidatePromptAllowed: false,
    candidateSpeakerId: null,
    candidateSpeakerName: null,
    matchDecision: "ineligible",
    matchReason: null,
    matchSimilarity: null,
    matchMargin: null,
    matchVoteAgreement: null,
    matchEligibleSeconds: 0,
    ...overrides,
  };
}

const SPEAKER_ID = "aaa-111";

describe("findMergeCandidates", () => {
  it("returns null when no labels match the assigned speaker", () => {
    const labels = [
      make({ label: "SPEAKER_00", displayName: "Alice", resolution: "human_assign", speakerId: SPEAKER_ID, speakerName: "Alice" }),
      make({ label: "SPEAKER_01", cosineSpeakerId: "other-id" }),
      make({ label: "SPEAKER_02", cosineSpeakerId: null }),
    ];
    expect(findMergeCandidates(labels, "SPEAKER_00", SPEAKER_ID)).toBeNull();
  });

  it("returns candidates for unresolved labels with matching cosineSpeakerId", () => {
    const labels = [
      make({ label: "SPEAKER_00", displayName: "Alice", resolution: "human_assign", speakerId: SPEAKER_ID, speakerName: "Alice" }),
      make({ label: "SPEAKER_01", displayName: "Voice 2", cosineSpeakerId: SPEAKER_ID }),
      make({ label: "SPEAKER_02", displayName: "Voice 3", cosineSpeakerId: SPEAKER_ID }),
    ];
    const result = findMergeCandidates(labels, "SPEAKER_00", SPEAKER_ID);
    expect(result).toEqual({
      candidateLabels: ["SPEAKER_01", "SPEAKER_02"],
      candidateNames: ["Voice 2", "Voice 3"],
      targetSpeakerId: SPEAKER_ID,
      targetSpeakerName: "Alice",
      assignedLabel: "SPEAKER_00",
    });
  });

  it("excludes labels with human rulings", () => {
    const labels = [
      make({ label: "SPEAKER_00", displayName: "Alice", resolution: "human_assign", speakerId: SPEAKER_ID, speakerName: "Alice" }),
      make({ label: "SPEAKER_01", resolution: "human_assign", cosineSpeakerId: SPEAKER_ID }),
      make({ label: "SPEAKER_02", resolution: "human_exclude", cosineSpeakerId: SPEAKER_ID }),
      make({ label: "SPEAKER_03", resolution: "human_unknown", cosineSpeakerId: SPEAKER_ID }),
      make({ label: "SPEAKER_04", cosineSpeakerId: SPEAKER_ID }),
    ];
    const result = findMergeCandidates(labels, "SPEAKER_00", SPEAKER_ID);
    expect(result?.candidateLabels).toEqual(["SPEAKER_04"]);
  });

  it("excludes grounded_cosine labels", () => {
    const labels = [
      make({ label: "SPEAKER_00", displayName: "Alice", resolution: "human_assign", speakerId: SPEAKER_ID, speakerName: "Alice" }),
      make({ label: "SPEAKER_01", resolution: "grounded_cosine", cosineSpeakerId: SPEAKER_ID }),
      make({ label: "SPEAKER_02", cosineSpeakerId: SPEAKER_ID }),
    ];
    const result = findMergeCandidates(labels, "SPEAKER_00", SPEAKER_ID);
    expect(result?.candidateLabels).toEqual(["SPEAKER_02"]);
  });

  it("excludes the assigned label itself", () => {
    const labels = [
      make({ label: "SPEAKER_00", resolution: "human_assign", speakerId: SPEAKER_ID, speakerName: "Alice", cosineSpeakerId: SPEAKER_ID }),
    ];
    expect(findMergeCandidates(labels, "SPEAKER_00", SPEAKER_ID)).toBeNull();
  });

  it("includes auto_enroll labels", () => {
    const labels = [
      make({ label: "SPEAKER_00", displayName: "Alice", resolution: "human_assign", speakerId: SPEAKER_ID, speakerName: "Alice" }),
      make({ label: "SPEAKER_01", resolution: "auto_enroll", cosineSpeakerId: SPEAKER_ID }),
    ];
    const result = findMergeCandidates(labels, "SPEAKER_00", SPEAKER_ID);
    expect(result?.candidateLabels).toEqual(["SPEAKER_01"]);
  });

  it("falls back to 'speaker' when speakerName is null", () => {
    const labels = [
      make({ label: "SPEAKER_00", resolution: "human_assign", speakerId: SPEAKER_ID, speakerName: null }),
      make({ label: "SPEAKER_01", cosineSpeakerId: SPEAKER_ID }),
    ];
    const result = findMergeCandidates(labels, "SPEAKER_00", SPEAKER_ID);
    expect(result?.targetSpeakerName).toBe("speaker");
  });

  it("names an auto-saved target by this recording's own number (#880)", () => {
    const labels = [
      make({
        label: "SPEAKER_05",
        displayName: "Voice 6",
        resolution: "human_assign",
        speakerId: SPEAKER_ID,
        speakerName: "Voice 1",
        savedAsName: "Voice 1",
      }),
      make({ label: "SPEAKER_02", displayName: "Voice 3", cosineSpeakerId: SPEAKER_ID }),
    ];
    expect(findMergeCandidates(labels, "SPEAKER_05", SPEAKER_ID)?.targetSpeakerName).toBe("Voice 6");
  });
});

describe("merge names beside a person really called Voice 2 (review High 2)", () => {
  const PERSON = "person-voice-2";
  const PLACEHOLDER = "placeholder";
  const labels = [
    make({
      label: "SPEAKER_00", displayName: "Voice 2 (saved voice)", resolution: "human_assign",
      speakerId: PERSON, speakerName: "Voice 2", displayQualifier: "saved voice",
    }),
    make({
      label: "SPEAKER_01", displayName: "Voice 2", resolution: "auto_enroll",
      speakerId: PLACEHOLDER, speakerName: "Voice 9", savedAsName: "Voice 9",
      cosineSpeakerId: PERSON,
    }),
  ];

  it("the toast names the target with its mark, never \"Voice 2 sounds like Voice 2\"", () => {
    const toast = findMergeCandidates(
      [labels[0], { ...labels[1], resolution: "unresolved", speakerId: null, speakerName: null }],
      "SPEAKER_00",
      PERSON,
    );
    expect(toast?.candidateNames).toEqual(["Voice 2"]);
    expect(toast?.targetSpeakerName).toBe("Voice 2 (saved voice)");
  });

  it("the preview names each target as this recording shows it", () => {
    expect(mergeTargetName(labels, PERSON, "Voice 2")).toBe("Voice 2 (saved voice)");
    expect(mergeTargetName(labels, PLACEHOLDER, "Voice 9")).toBe("Voice 2");
    expect(mergeTargetName(labels, "someone-else", "Ada")).toBe("Ada");
    expect(mergeTargetName(labels, null, "New Name")).toBe("New Name");
  });

  it("marks a speakers-list target that reads like a voice here (delta review L1)", () => {
    expect(mergeTargetName(labels, "another-recordings-voice-2", "Voice 2")).toBe(
      "Voice 2 · in your speakers list",
    );
  });
});
