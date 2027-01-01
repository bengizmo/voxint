import { describe, expect, it } from "vitest";

import { ApiError } from "./api-client";
import {
  asksFirst,
  cardUndoLabel,
  confirmCopy,
  mergeRenameCopy,
  mergeUndoText,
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

describe("naming is naming (#935)", () => {
  const base = { kind: "name" as const, eventId: "e", expiresAt: "2099-01-01T00:00:00Z" };

  it("says Named for a first naming of a saved voice", () => {
    expect(nameUndoText({
      ...base, placeholder: true, speakerName: "Anna Audit6", oldName: "Voice 2", otherRecordings: 0,
    })).toBe("Named Voice 2: Anna Audit6.");
    expect(nameUndoText({
      ...base, placeholder: true, speakerName: "Anna", oldName: "Voice 1", shownName: "Voice 2",
      otherRecordings: 2,
    })).toBe("Named Voice 2: Anna here and in 2 other recordings.");
  });

  it("still says Renamed for a person", () => {
    expect(nameUndoText({
      ...base, placeholder: false, speakerName: "Sam Lee", oldName: "Sam", otherRecordings: 0,
    })).toBe("Renamed Sam to Sam Lee.");
  });

  it("asks first only when the name reaches other recordings", () => {
    expect(asksFirst(plan())).toBe(false);
    expect(asksFirst(plan({ otherRecordings: [recording(1)] }))).toBe(true);
    expect(asksFirst(plan({ needsConfirmation: false, otherRecordings: [recording(1)] }))).toBe(false);
  });

  it("labels the card's undo by what it takes back", () => {
    const undo = {
      eventId: "e", expiresAt: "2099-01-01T14:05:00Z", oldName: "Voice 2", shownName: null,
      placeholder: true,
    };
    const at = (iso: string) => iso.slice(11, 16);
    expect(cardUndoLabel(undo, at)).toBe("Undo naming, until 14:05");
    expect(cardUndoLabel({ ...undo, placeholder: false, oldName: "Sam" }, at)).toBe("Undo rename");
  });
});

describe("mergeRenameCopy (#856)", () => {
  it("lists the other recordings and asks to rename everywhere", () => {
    const copy = mergeRenameCopy(
      plan({ name: "Alice", otherRecordings: [1].map(recording), undoSeconds: 3600 }),
    );
    expect(copy.title).toBe("Voice 7 is also in 1 other recording:");
    expect(copy.recordings.map((r) => r.title)).toEqual(["talk-1.wav"]);
    expect(copy.lines).toEqual([
      "Merging names Voice 7 Alice there too, in their transcripts and future exports.",
      "You can undo the merge for 1 hour, unless the name is changed or used before then.",
    ]);
    expect(copy.confirmLabel).toBe("Name Voice 7 everywhere and merge");
  });

  it("says why a voice alone is renamed, with the short window", () => {
    const copy = mergeRenameCopy(plan({ name: "Alice", undoSeconds: 300 }));
    expect(copy.title).toBeNull();
    expect(copy.lines).toEqual([
      "Voice 7 is a voice Voxint saved automatically. Merging names it Alice, so there is one Alice, not two.",
      "You can undo the merge for 5 minutes, unless the name is changed or used before then.",
    ]);
    expect(copy.confirmLabel).toBe("Confirm merge");
  });
});

describe("mergeUndoText", () => {
  const base = { kind: "merge" as const, mergeNonce: "m", expiresAt: "2099-01-01T00:00:00Z" };
  it("says what one undo puts back", () => {
    expect(mergeUndoText({ ...base, speakerName: "Alice", oldName: "Voice 7", otherRecordings: 2 }))
      .toBe("Merged into Alice. Named Voice 7: Alice here and in 2 other recordings.");
    expect(mergeUndoText({ ...base, speakerName: "Alice", oldName: "Voice 7", otherRecordings: 0 }))
      .toBe("Merged into Alice. Named Voice 7: Alice.");
    // No voice names to hand: still says whom, when the server named them.
    expect(mergeUndoText({ ...base, speakerName: "Alice", oldName: null })).toBe("Merged into Alice.");
    expect(mergeUndoText(base)).toBe("Voices merged.");
  });

  it("names the merged voices (#893)", () => {
    expect(mergeUndoText({ ...base, speakerName: "Ada Roster", oldName: null, voices: ["S0", "S1"] }))
      .toBe("S0 and S1 are now Ada Roster.");
    expect(mergeUndoText({ ...base, speakerName: "Ada", oldName: null, voices: ["S0", "S1", "S4"] }))
      .toBe("S0, S1 and S4 are now Ada.");
    expect(mergeUndoText({
      ...base, speakerName: "Alice", oldName: "Voice 7", otherRecordings: 2, voices: ["S0", "S1"],
    })).toBe("S0 and S1 are now Alice. Named Voice 7: Alice here and in 2 other recordings.");
    // Without the target's name there is nothing to say they became.
    expect(mergeUndoText({ ...base, voices: ["S0", "S1"] })).toBe("Voices merged.");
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

describe("an auto-saved voice this recording shows by its own number (#880, #935)", () => {
  // Saved as "Voice 1" from SPEAKER_00 of e-5min.wav; this recording shows it
  // as Voice 6. The stored "Voice 1" is never shown.
  const shown = plan({
    label: "SPEAKER_05", oldName: "Voice 1", shownName: "Voice 6",
    savedFrom: "Voice 1 in e-5min.wav",
  });

  it("asks to name Voice 6 and says where it was saved", () => {
    const copy = confirmCopy(shown, 5);
    expect(copy.title).toBe("Name Voice 6 Priya?");
    expect(copy.lines[0]).toBe(
      "Voice 6 is the same voice as Voice 1 in e-5min.wav, saved automatically. No other recording uses it now; recordings that match this voice later will use the new name.",
    );
  });

  it("says the same in the merge preview", () => {
    expect(mergeRenameCopy(shown).lines[0]).toBe(
      "Voice 6 is the same voice as Voice 1 in e-5min.wav, saved automatically. Merging names it Priya, so there is one Priya, not two.",
    );
  });

  it("keeps the saved-from line when the voice is in other recordings too (review Low)", () => {
    const reaching = { ...shown, otherRecordings: [recording(1)] };
    const line = "Voice 6 is the same voice as Voice 1 in e-5min.wav, saved automatically.";
    expect(confirmCopy(reaching, 60).lines[0]).toBe(line);
    expect(confirmCopy(reaching, 60).title).toBe("Voice 6 is also in 1 other recording:");
    expect(mergeRenameCopy(reaching).lines[0]).toBe(line);
  });

  it("never shows the stored name when the recording it came from is unknown", () => {
    const unknown = { ...shown, savedFrom: null };
    expect(confirmCopy(unknown, 5).lines[0]).toBe(
      "Voice 6 is a voice Voxint saved automatically. No other recording uses it now; recordings that match this voice later will use the new name.",
    );
    const reaching = { ...unknown, otherRecordings: [recording(1)] };
    const lines = [...confirmCopy(reaching, 60).lines, ...mergeRenameCopy(reaching).lines];
    expect(lines.join(" ")).not.toContain("Voice 1");
  });

  it("names the voice as this recording showed it in the undo toasts (review M3)", () => {
    const base = { eventId: "e", expiresAt: "2099-01-01T00:00:00Z" };
    expect(nameUndoText({
      ...base, kind: "name", placeholder: true, speakerName: "Maria", oldName: "Voice 1",
      shownName: "Voice 6", otherRecordings: 0,
    })).toBe("Named Voice 6: Maria.");
    expect(mergeUndoText({
      kind: "merge", mergeNonce: "n", expiresAt: base.expiresAt, speakerName: "Maria",
      oldName: "Voice 1", shownName: "Voice 6", otherRecordings: 0,
    })).toBe("Merged into Maria. Named Voice 6: Maria.");
  });
});


describe("a reached recording in the trash (#935 review High 1)", () => {
  it("counts it and asks first, but never names it", () => {
    const onlyHidden = plan({ otherRecordings: [], hiddenRecordings: 1 });
    expect(asksFirst(onlyHidden)).toBe(true);
    const copy = confirmCopy(onlyHidden, 60);
    expect(copy.title).toBe("Voice 7 is also in 1 other recording:");
    expect(copy.recordings).toEqual([]);
    expect(copy.lines).toContain("1 of them is in the trash or deleted.");
  });

  it("adds it to the count beside the recordings it names", () => {
    const mixed = plan({ otherRecordings: [recording(1)], hiddenRecordings: 2 });
    const copy = confirmCopy(mixed, 60);
    expect(copy.title).toBe("Voice 7 is also in 3 other recordings:");
    expect(copy.recordings).toEqual([recording(1)]);
    expect(copy.lines).toContain("2 of them are in the trash or deleted.");
    expect(mergeRenameCopy(mixed).lines).toContain("2 of them are in the trash or deleted.");
  });
});
