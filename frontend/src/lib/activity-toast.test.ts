// The activity toasts are plain script in the base template (no island), so
// this test lifts the two message builders out of the template text and runs
// them. A renamed function fails the extraction, not silently the test.
import { describe, expect, it } from "vitest";
import baseHtml from "../../../src/voxint/api/templates/base.html?raw";

function lift(name: string): string {
  const start = baseHtml.indexOf(`function ${name}(`);
  if (start < 0) throw new Error(`${name} not found in base.html`);
  let depth = 0;
  for (let i = baseHtml.indexOf("{", start); i < baseHtml.length; i++) {
    if (baseHtml[i] === "{") depth++;
    if (baseHtml[i] === "}" && --depth === 0) return baseHtml.slice(start, i + 1);
  }
  throw new Error(`${name} is not closed`);
}

type Event = { kind: string; title: string };
const builders = new Function(
  `${lift("toastMessage")}\n${lift("coalescedMessage")}\nreturn { toastMessage, coalescedMessage };`,
)() as {
  toastMessage: (kind: string, title: string) => string;
  coalescedMessage: (events: Event[]) => string;
};

describe("activity toasts", () => {
  it("shows a recognition's frozen title as it is", () => {
    expect(builders.toastMessage("speaker_recognised", "Alice recognised in interview.wav")).toBe(
      "Alice recognised in interview.wav.",
    );
  });

  it("keeps the wording of the older kinds", () => {
    expect(builders.toastMessage("speaker_identified", "Alice")).toBe("Speaker identified: Alice.");
    expect(builders.toastMessage("run_completed", "standup.wav")).toBe(
      "Transcription finished: standup.wav. Review speakers.",
    );
  });

  it("counts several recognitions as voices recognised", () => {
    const rec = { kind: "speaker_recognised", title: "x" };
    expect(builders.coalescedMessage([rec, rec, rec])).toBe("3 voices recognised.");
  });

  it("counts recognitions with identifications as speakers identified", () => {
    expect(
      builders.coalescedMessage([
        { kind: "speaker_recognised", title: "x" },
        { kind: "speaker_identified", title: "y" },
      ]),
    ).toBe("2 speakers identified.");
  });

  it("calls a mix with finished transcriptions updates", () => {
    expect(
      builders.coalescedMessage([
        { kind: "speaker_recognised", title: "x" },
        { kind: "run_completed", title: "y" },
      ]),
    ).toBe("2 updates. Open Runs.");
  });
});
