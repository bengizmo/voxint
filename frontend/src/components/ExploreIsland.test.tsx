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
