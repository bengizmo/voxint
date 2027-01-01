import { describe, expect, it } from "vitest";

import type { LabelStateShape } from "./speaker-bands";
import {
  cannotKeepUnnamed,
  findMergeCandidates,
  KEEP_UNNAMED_HINT,
  keepsUnnamed,
  mergeMovesCopy,
  mergeTargetName,
  suggestionHolds,
  withKeepUnnamed,
} from "./merge-candidates";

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
      "Voice 2, in your speakers list",
    );
  });
});

describe("mergeMovesCopy (#901)", () => {
  it.each([
    [0, 0, "no line changes speaker"],
    [1, 0, "1 line changes speaker"],
    [2, 0, "2 lines change speaker"],
    [0, 1, "1 passage inside a line changes speaker"],
    [0, 3, "3 passages inside lines change speaker"],
    [2, 1, "2 lines and 1 passage inside a line change speaker"],
    [1, 2, "1 line and 2 passages inside lines change speaker"],
  ])("%i lines, %i passages", (lines, passages, text) => {
    expect(mergeMovesCopy(lines, passages)).toBe(text);
  });
});

describe("keeping an unnamed voice in a merge (#901)", () => {
  const groups = [
    {
      heading: "In this recording",
      speakers: [
        { id: "v4", displayName: "Voice 4", placeholder: true },
        { id: "v9", displayName: "Voice 2", placeholder: true, hint: "saved as \u201cVoice 9\u201d" },
        { id: "ada", displayName: "Ada" },
      ],
    },
    { heading: "Named people", speakers: [{ id: "bo", displayName: "Bo" }] },
  ];

  it("marks only this recording's unnamed saved voices", () => {
    const [here, named] = withKeepUnnamed(groups);
    expect(here.speakers.map((s) => s.hint)).toEqual([
      KEEP_UNNAMED_HINT, `saved as \u201cVoice 9\u201d; ${KEEP_UNNAMED_HINT}`, undefined,
    ]);
    expect(named).toBe(groups[1]);
  });

  it("knows a target that keeps the voice unnamed", () => {
    expect(keepsUnnamed(groups, "v4")).toBe(true);
    expect(keepsUnnamed(groups, "ada")).toBe(false);
    expect(keepsUnnamed(groups, null)).toBe(false);
    expect(keepsUnnamed(undefined, "v4")).toBe(false);
  });

  it("says an unnamed voice can't be kept only when no keep-as target is offered", () => {
    const unnamed = [make({ label: "A" }), make({ label: "B", displayName: "Voice 2" })];
    const both = new Set(["A", "B"]);
    const named = [{ heading: "Named people", speakers: [{ id: "bo", displayName: "Bo" }] }];
    expect(cannotKeepUnnamed(unnamed, both, named, "")).toBe(true);
    expect(cannotKeepUnnamed(unnamed, both, undefined, "")).toBe(true);
    expect(cannotKeepUnnamed(unnamed, new Set(["A"]), named, "")).toBe(false);
    // Review M2: a saved unnamed voice the picker offers, ticked or not.
    expect(cannotKeepUnnamed(unnamed, both, groups, "")).toBe(false);
    // Hidden once a target is picked: a person, or a new name.
    expect(cannotKeepUnnamed(unnamed, both, named, "bo")).toBe(false);
    expect(cannotKeepUnnamed(unnamed, both, named, "new")).toBe(false);
    const people = [
      make({ label: "A", resolution: "human_assign", speakerId: "ada", speakerName: "Ada" }),
      make({ label: "B", resolution: "human_assign", speakerId: "bo", speakerName: "Bo" }),
    ];
    expect(cannotKeepUnnamed(people, both, named, "")).toBe(false);
  });
});

describe("suggestionHolds (#935)", () => {
  const assigned = make({
    label: "SPEAKER_00", displayName: "Alice", resolution: "human_assign", speakerId: SPEAKER_ID,
    speakerName: "Alice", clearRuling: { decisionId: "dec-1", blocked: null },
  });
  const labels = [assigned, make({ label: "SPEAKER_01", cosineSpeakerId: SPEAKER_ID })];
  const suggestion = findMergeCandidates(labels, "SPEAKER_00", SPEAKER_ID)!;

  it("binds the suggestion to the ruling that made it", () => {
    expect(suggestion.assignedDecisionId).toBe("dec-1");
  });

  it("holds while every voice still qualifies", () => {
    expect(suggestionHolds(suggestion, labels)).toBe(true);
  });

  it("no longer holds when a re-match moved a voice's cosine match", () => {
    const moved = [assigned, make({ label: "SPEAKER_01", cosineSpeakerId: "someone-else" })];
    expect(suggestionHolds(suggestion, moved)).toBe(false);
  });

  it("no longer holds when the voice was grounded elsewhere", () => {
    const grounded = [assigned, make({
      label: "SPEAKER_01", cosineSpeakerId: SPEAKER_ID, resolution: "grounded_cosine",
    })];
    expect(suggestionHolds(suggestion, grounded)).toBe(false);
  });

  it("no longer holds when its own voice was ruled again, even to the same person", () => {
    const replaced = [{ ...assigned, clearRuling: { decisionId: "dec-2", blocked: null } }, labels[1]];
    expect(suggestionHolds(suggestion, replaced)).toBe(false);
  });

  it("no longer holds when its own voice went to someone else", () => {
    const reassigned = [{ ...assigned, speakerId: "bob" }, labels[1]];
    expect(suggestionHolds(suggestion, reassigned)).toBe(false);
  });
});
