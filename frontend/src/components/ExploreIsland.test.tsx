// @vitest-environment jsdom
import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import { ExploreIsland, type ExploreIslandProps } from "./ExploreIsland";

vi.mock("./MeaningMap", () => ({ MeaningMap: () => null }));
vi.mock("./TermBarChart", () => ({ TermBarChart: () => null }));
vi.mock("./WordCloud", () => ({ WordCloud: () => null }));

afterEach(cleanup);

const props: ExploreIslandProps = {
  rows: [{
    left_context: "and then", hit: "um", right_context: "we went", speaker_name: "Ada",
    speaker_id: "s1", run_id: "run", media_title: "interview-with-a-long-name.wav",
    segment_id: "seg", start_seconds: 12, confidence: null, suspect: false,
    can_save_quote: true,
  }],
  total: 1, query: "um", page: 1, pageSize: 50,
  stats: { total_segments: 30, total_runs: 2, total_speakers: 3, total_hours: 1 },
  filters: {
    project_id: null, speaker_id: null, date_from: null, date_to: null,
    low_confidence_only: false, suspect_only: false,
  },
  csrfQuoteSave: "csrf",
};

it("keeps the results table inside its own scroll box on a phone (#872)", () => {
  render(<ExploreIsland {...props} />);
  const box = screen.getByRole("grid", { name: "Concordance matches" }).parentElement!;
  // The header cells' sr-only labels are absolutely positioned. Without a
  // positioned scroll box they escape its clipping and widen the whole page.
  expect(box.className.split(" ")).toEqual(expect.arrayContaining(["relative", "overflow-x-auto"]));
});

it("counts lines, not segments, in the stat tiles (#872)", () => {
  render(<ExploreIsland {...props} query="" rows={[]} total={0} />);
  expect(screen.getByText("lines")).toBeTruthy();
  expect(screen.queryByText("segments")).toBeNull();
});

it("names the source by recording and mm:ss, never seconds (#880)", () => {
  render(<ExploreIsland {...props} />);
  const link = screen.getByRole("link", { name: /interview-with-a-long-name\.wav/ });
  expect(link.textContent).toBe("interview-with-a-long-name.wav · 0:12");
  expect(link.textContent).not.toMatch(/12\.0s/);
});

it("stacks each result as a card below 600 px, quote first (#880)", () => {
  render(<ExploreIsland {...props} />);
  const row = screen.getByTestId("kwic-row");
  expect(row.className).toContain("max-[600px]:grid");
  const cells = Array.from(row.children);
  const quote = screen.getByTestId("kwic-card-quote");
  // Hidden on desktop, shown as a full-width card line on a phone, and the
  // first visible cell there: the three KWIC cells hide below 600 px.
  expect(quote.className.split(" ")).toEqual(
    expect.arrayContaining(["hidden", "max-[600px]:block", "max-[600px]:col-span-3"]),
  );
  for (const cell of cells.slice(0, cells.indexOf(quote))) {
    expect(cell.className).toContain("max-[600px]:hidden");
  }
  expect(quote.textContent).toBe("and then um we went");
  // Source, More like this and Save follow the quote in the same card.
  const after = cells.slice(cells.indexOf(quote) + 1);
  expect(after).toHaveLength(3);
  expect(after[0].textContent).toContain("interview-with-a-long-name.wav · 0:12");
  expect(after[1].querySelector("button[aria-label='More like this passage']")).toBeTruthy();
  expect(after[2].querySelector("button[aria-label='Save to quote board']")).toBeTruthy();
});

it("offers no save column when no hit can go on a quote board (#893)", () => {
  // Projects off: the server sends no token and no hit is savable.
  const off = { ...props.rows[0], can_save_quote: false };
  render(<ExploreIsland {...props} rows={[off]} csrfQuoteSave={null} />);
  expect(screen.queryByRole("button", { name: "Save to quote board" })).toBeNull();
  expect(screen.queryByRole("columnheader", { name: "Save" })).toBeNull();
  // Source and More like this are all that follow the phone card's quote.
  const row = screen.getByTestId("kwic-row");
  const cells = Array.from(row.children);
  expect(cells.slice(cells.indexOf(screen.getByTestId("kwic-card-quote")) + 1)).toHaveLength(2);
});

it("shows the save column, and a save only on hits from a project's recording (#893)", () => {
  const inProject = { ...props.rows[0], segment_id: "in", can_save_quote: true };
  const outside = { ...props.rows[0], segment_id: "out", can_save_quote: false };
  render(<ExploreIsland {...props} rows={[inProject, outside]} total={2} />);
  expect(screen.getByRole("columnheader", { name: "Save" })).toBeTruthy();
  const [first, second] = screen.getAllByTestId("kwic-row");
  expect(first.querySelector("button[aria-label='Save to quote board']")).toBeTruthy();
  // No dead glyph: the cell keeps the columns aligned and holds nothing.
  const last = second.lastElementChild!;
  expect(last.querySelector("button")).toBeNull();
  expect(last.textContent).toBe("");
});

it("keeps the words nearest the hit visible in the left context (#880)", () => {
  render(<ExploreIsland {...props} />);
  const left = screen.getByTestId("kwic-row").children[0];
  expect(left.className).toContain("[direction:rtl]");
  expect(left.querySelector("span[dir='ltr']")?.textContent).toBe("and then");
});

it("joins the hit to following punctuation without a space on the phone card (#880)", () => {
  const row = { ...props.rows[0], hit: "everybody", right_context: ", thanks for joining." };
  render(<ExploreIsland {...props} rows={[row]} />);
  expect(screen.getByTestId("kwic-card-quote").textContent).toBe(
    "and then everybody, thanks for joining.",
  );
});

it("keeps a space before ordinary words after the hit on the phone card (#880)", () => {
  render(<ExploreIsland {...props} />);
  expect(screen.getByTestId("kwic-card-quote").textContent).toBe("and then um we went");
});

it("uses the singular for one in a stat tile (#880)", () => {
  render(
    <ExploreIsland
      {...props}
      query=""
      rows={[]}
      total={0}
      stats={{ total_segments: 1, total_runs: 1, total_speakers: 1, total_hours: 1 }}
    />,
  );
  expect(screen.getByText("recording")).toBeTruthy();
  expect(screen.getByText("line")).toBeTruthy();
  expect(screen.getByText("speaker")).toBeTruthy();
  expect(screen.queryByText("recordings")).toBeNull();
});

it("names an auto-saved voice as its recording does, with where it was saved as secondary text (#880, #935)", () => {
  const row = {
    ...props.rows[0], speaker_name: "Voice 6", speaker_saved_from: "Voice 1 in e-5min.wav",
  };
  render(<ExploreIsland {...props} rows={[row]} />);
  const chip = screen.getByTestId("kwic-speaker");
  expect(chip.textContent).toBe("Voice 6");
  expect(chip.getAttribute("title")).toBe("Same voice as Voice 1 in e-5min.wav");
  const note = screen.getByTestId("kwic-speaker-saved-from");
  expect(note.textContent).toBe("same voice as Voice 1 in e-5min.wav");
  // A tooltip on a wide screen, visible text on a phone card.
  expect(note.className).toContain("sr-only");
  expect(note.className).toContain("max-[600px]:not-sr-only");
});

it("shows a named voice with no saved-from note (#880)", () => {
  render(<ExploreIsland {...props} rows={[{ ...props.rows[0], speaker_saved_from: null }]} />);
  const chip = screen.getByTestId("kwic-speaker");
  expect(chip.textContent).toBe("Ada");
  expect(chip.hasAttribute("title")).toBe(false);
  expect(screen.queryByTestId("kwic-speaker-saved-from")).toBeNull();
});
