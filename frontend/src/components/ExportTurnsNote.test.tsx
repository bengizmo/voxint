// @vitest-environment jsdom
import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, expect, it } from "vitest";
import { ExportTurnsNote } from "./ExportTurnsNote";

afterEach(cleanup);

// #742: the editor says what an export prints for a line the word-level
// speaker turns split, in order, with each share's speaker and start.
it("names each speaker's share of a split line in order", () => {
  render(
    <ExportTurnsNote
      turns={[
        { speaker: "Alex", text: "Good morning,", start: 0 },
        { speaker: "Sam", text: "thanks for joining.", start: 1.84 },
      ]}
    />,
  );
  const note = screen.getByRole("note");
  expect(note.textContent).toBe(
    "The Markdown export and the reading view split this line by speaker: Alex (0:00.0) " +
      "“Good morning,”, then Sam (0:01.8) “thanks for joining.” To keep it whole, assign a " +
      "speaker to just this segment; to move the change, split the line.",
  );
  expect([...note.querySelectorAll("strong")].map((el) => el.textContent)).toEqual(["Alex", "Sam"]);
});

it.each([null, undefined, [], [{ speaker: "Alex", text: "Hello", start: 0 }]])(
  "renders nothing without a split (%j)",
  (turns) => {
    const { container } = render(<ExportTurnsNote turns={turns} />);
    expect(container.innerHTML).toBe("");
  },
);
