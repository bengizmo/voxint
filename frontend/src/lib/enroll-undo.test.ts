import { describe, expect, it } from "vitest";

import type { LabelsResult } from "../components/SpeakerRail";
import { withDecisionSummary, withEnrolledName } from "./enroll-undo";

function result(undo: LabelsResult["undo"], speakerName: string | null = null): LabelsResult {
  return {
    labels: [{ label: "SPEAKER_01", speakerName } as LabelsResult["labels"][number]],
    progress: { verified: 0, total: 1 },
    undo,
  } as LabelsResult;
}

const decide = { kind: "decide" as const, decisionId: "d1", expiresAt: "2030-01-01T00:00:00Z" };

describe("withDecisionSummary (#880)", () => {
  it("names the person a voice was assigned to", () => {
    const out = withDecisionSummary(result(decide, "Priya"), "SPEAKER_01", "assign", "Voice 2");
    expect(out.undo).toMatchObject({ summary: "Voice 2 is now Priya." });
  });

  it("says what Not a person and Can't tell did", () => {
    expect(withDecisionSummary(result(decide), "SPEAKER_01", "exclude", "Voice 2").undo)
      .toMatchObject({ summary: "Marked Voice 2 as not a person." });
    expect(withDecisionSummary(result(decide), "SPEAKER_01", "unknown", "Voice 2").undo)
      .toMatchObject({ summary: "Noted that you can't tell who Voice 2 is." });
  });

  it("adds no summary when it can't say what happened, only the voice (#893)", () => {
    const noName = result(decide, null);
    const out = withDecisionSummary(noName, "SPEAKER_01", "assign", "Voice 2").undo;
    expect(out).toEqual({ ...decide, label: "SPEAKER_01" });
    const other = result({ kind: "relabel", decisionId: "d1", expiresAt: decide.expiresAt });
    expect(withDecisionSummary(other, "SPEAKER_01", "exclude", "Voice 2")).toBe(other);
  });
});

describe("the voice an undo brings back (#893)", () => {
  it("records the ruled voice on a decision and an enroll", () => {
    expect(withDecisionSummary(result(decide), "SPEAKER_01", "exclude", "Voice 2").undo)
      .toMatchObject({ label: "SPEAKER_01" });
    const enroll = { kind: "enroll" as const, decisionId: "d2", expiresAt: decide.expiresAt };
    expect(withEnrolledName(result(enroll, "Priya"), "SPEAKER_01", "Priya").undo)
      .toEqual({ ...enroll, label: "SPEAKER_01", speakerName: "Priya" });
  });
});
