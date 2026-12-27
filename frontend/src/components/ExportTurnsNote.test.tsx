// @vitest-environment jsdom
import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, expect, it } from "vitest";
import { ExportTurnsNote } from "./ExportTurnsNote";

afterEach(cleanup);

const TURNS = [
  { speaker: "Alex", text: "Good morning,", start: 0 },
  { speaker: "Sam", text: "thanks for joining.", start: 1.84 },
];

// #742, #872: every download splits a line the word-level speaker turns
// divide, so one short line names each voice in order and where the next one
// takes over, without quoting the line again.
it("names each voice of a split line in one line", () => {
  render(<ExportTurnsNote turns={TURNS} />);
  const note = screen.getByRole("note");
  expect(note.textContent).toBe(
    "Transcript downloads split this line: Alex, then Sam from “thanks” (0:01.8).",
  );
  expect([...note.querySelectorAll("strong")].map((el) => el.textContent)).toEqual(["Alex", "Sam"]);
});

it("adds how to change the split where the reviewer edits the line", () => {
  render(<ExportTurnsNote turns={TURNS} advice />);
  expect(screen.getByRole("note").textContent).toBe(
    "Transcript downloads split this line: Alex, then Sam from “thanks” (0:01.8). " +
      "Translations and highlights keep it whole. To keep it whole everywhere, assign a " +
      "speaker to just this segment; to move the change, split the line.",
  );
});

it.each([null, undefined, [], [{ speaker: "Alex", text: "Hello", start: 0 }]])(
  "renders nothing without a split (%j)",
  (turns) => {
    const { container } = render(<ExportTurnsNote turns={turns} />);
    expect(container.innerHTML).toBe("");
  },
);
