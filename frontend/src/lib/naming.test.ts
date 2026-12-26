import { describe, expect, it } from "vitest";

import { ApiError } from "./api-client";
import {
  confirmCopy,
  nameTakenFrom,
  nameUndoText,
  planFromConflict,
  type NamingPlan,
} from "./naming";

const plan = (over: Partial<NamingPlan> = {}): NamingPlan => ({
  runId: "run",
  label: "SPEAKER_00",
  name: "Priya",
  action: "rename",
  speakerId: "v7",
  oldName: "Voice 7",
  placeholder: true,
  needsConfirmation: true,
  otherRecordings: [],
  assetRecordings: 0,
  fingerprint: "fp",
  ...over,
});

const recording = (n: number) => ({ runId: `r${n}`, title: `talk-${n}.wav`, href: `/media/m${n}` });

describe("confirmCopy", () => {
  it("names the other recordings, five at most, then how many more", () => {
    const copy = confirmCopy(
      plan({ otherRecordings: [1, 2, 3, 4, 5, 6, 7].map(recording), assetRecordings: 2 }),
      60,
    );
    expect(copy.title).toBe("Voice 7 is also in 7 other recordings:");
    expect(copy.recordings.map((r) => r.title)).toEqual(
      ["talk-1.wav", "talk-2.wav", "talk-3.wav", "talk-4.wav", "talk-5.wav"],
    );
    expect(copy.more).toBe(2);
    expect(copy.lines).toContain(
      "Naming it Priya changes the name in their transcripts and future exports too.",
    );
    expect(copy.lines).toContain(
      "Summaries and topic lists already made for 2 of these recordings will be marked out of date.",
    );
    expect(copy.lines).toContain(
      "You can undo this for 1 hour, unless the name is changed or used before then.",
    );
    expect(copy.confirmLabel).toBe("Name it Priya everywhere");
  });

  it("still asks when no other recording uses the voice", () => {
    const copy = confirmCopy(plan(), 5);
    expect(copy.title).toBe("Name Voice 7 Priya?");
    expect(copy.lines[0]).toMatch(/No other recording uses it now/);
    expect(copy.lines).toContain(
      "You can undo this for 5 minutes, unless the name is changed or used before then.",
    );
    expect(copy.confirmLabel).toBe("Name it Priya");
  });
});

describe("nameUndoText", () => {
  it("counts other recordings in plain words", () => {
    const base = { kind: "name" as const, eventId: "e", expiresAt: "2099-01-01T00:00:00Z" };
    expect(nameUndoText({ ...base, speakerName: "Priya", oldName: "Voice 7", otherRecordings: 1 }))
      .toBe("Renamed Voice 7 to Priya here and in 1 other recording.");
    expect(nameUndoText({ ...base, speakerName: "Sam Lee", oldName: "Sam", otherRecordings: 0 }))
      .toBe("Renamed Sam to Sam Lee.");
  });
});

describe("reading the server's refusals", () => {
  it("takes the fresh plan only from a naming-plan 409", () => {
    const fresh = plan({ fingerprint: "fp-2" });
    expect(planFromConflict(new ApiError(409, "x", "naming-plan", { plan: fresh }))).toEqual(fresh);
    expect(planFromConflict(new ApiError(409, "x", "claim", { plan: fresh }))).toBeNull();
    expect(planFromConflict(new Error("x"))).toBeNull();
  });

  it("reads the owner of a taken name from a 400", () => {
    const taken = { speakerId: "p1", name: "Priya" };
    expect(nameTakenFrom(new ApiError(400, "x", null, { nameTaken: taken }))).toEqual(taken);
    expect(nameTakenFrom(new ApiError(400, "x"))).toBeNull();
  });
});
