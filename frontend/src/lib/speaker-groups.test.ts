import { describe, expect, it } from "vitest";

import type { LabelStateShape } from "./speaker-bands";
import { groupSpeakers, speakerGroupsKey } from "./speaker-groups";

function state(over: Partial<LabelStateShape>): LabelStateShape {
  return {
    label: "SPEAKER_00", displayName: "Voice 1", paletteIndex: 0, turnCount: 1, totalSeconds: 3,
    resolution: "unresolved", speakerId: null, speakerName: null, cosineConfidence: null,
    cosineSpeakerId: null, cosineSpeakerName: null, cosineGrounded: false, llmHintName: null,
    band: null, bandReason: null, candidatePromptAllowed: false, candidateSpeakerId: null,
    candidateSpeakerName: null, matchDecision: null, matchReason: null, matchSimilarity: null,
    matchMargin: null, matchVoteAgreement: null, matchEligibleSeconds: 0, ...over,
  };
}
const roster = [
  { id: "jordan", displayName: "Jordan Rivera" },
  { id: "priya", displayName: "Priya" },
  { id: "v2", displayName: "Voice 2", placeholder: true },
  { id: "v7", displayName: "Voice 7", placeholder: true },
  { id: "sam", displayName: "Sam" },
];
const line = (speaker: string, label: string | null, wordRangeSpeakerId: string | null = null) => ({
  speaker, label, wordRangeSpeakerId,
});

describe("groupSpeakers", () => {
  it("puts this recording's people first and drops other recordings' placeholders", () => {
    const groups = groupSpeakers(
      roster,
      [
        state({ label: "SPEAKER_00", displayName: "Jordan Rivera", resolution: "grounded_cosine", speakerId: "jordan" }),
        state({ label: "SPEAKER_01", displayName: "Voice 2" }),
        state({ label: "SPEAKER_02", displayName: "Voice 7", resolution: "auto_enroll", speakerId: "v7" }),
      ],
      [line("Jordan Rivera", "SPEAKER_00"), line("Voice 2", "SPEAKER_01"), line("Voice 7", "SPEAKER_02")],
    );
    expect(groups.map((g) => [g.heading, g.speakers.map((s) => s.id)])).toEqual([
      // This recording's own auto-enrolled voice stays: the transcript shows it.
      ["In this recording", ["jordan", "v7"]],
      // The roster's "Voice 2" belongs to another recording; it is not this Voice 2.
      ["Named people", ["priya", "sam"]],
    ]);
  });

  it("counts a line's own speaker override as in this recording", () => {
    const groups = groupSpeakers(
      roster,
      [state({ label: "SPEAKER_00", displayName: "Voice 1" })],
      [line("Priya", "SPEAKER_00"), line("Voice 1", "SPEAKER_00", "sam")],
    );
    expect(groups[0]).toEqual({
      heading: "In this recording",
      speakers: [roster[1], roster[4]],
    });
  });

  it("omits an empty group", () => {
    const groups = groupSpeakers(roster, [state({})], [line("Voice 1", "SPEAKER_00")]);
    expect(groups.map((g) => g.heading)).toEqual(["Named people"]);
  });

  it("maps an override by name only when the name is one roster speaker's", () => {
    const twins = [...roster, { id: "sam-2", displayName: "Sam" }];
    const groups = groupSpeakers(
      twins,
      [state({ label: "SPEAKER_00", displayName: "Priya", resolution: "human_assign", speakerId: "priya" })],
      // One line shows "Sam" (two roster people share it) and one shows
      // another recording's placeholder name: neither maps to anyone.
      [line("Priya", "SPEAKER_00"), line("Sam", "SPEAKER_00"), line("Voice 2", "SPEAKER_00")],
    );
    expect(groups[0]).toEqual({ heading: "In this recording", speakers: [roster[1]] });
  });
});

describe("speakerGroupsKey", () => {
  it("changes with the groups' content and nothing else", () => {
    const a = groupSpeakers(roster, [state({})], [line("Voice 1", "SPEAKER_00")]);
    const b = groupSpeakers([...roster], [state({})], [line("Voice 1", "SPEAKER_00")]);
    expect(b).not.toBe(a);
    expect(speakerGroupsKey(b)).toBe(speakerGroupsKey(a));
    const renamed = groupSpeakers(
      roster.map((s) => (s.id === "sam" ? { ...s, displayName: "Samira" } : s)),
      [state({})],
      [line("Voice 1", "SPEAKER_00")],
    );
    expect(speakerGroupsKey(renamed)).not.toBe(speakerGroupsKey(a));
  });
});
