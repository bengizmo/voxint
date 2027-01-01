// @vitest-environment jsdom
import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, expect, it } from "vitest";
import { QuoteBoardIsland, type QuoteBoardProps, type SavedQuoteRow } from "./QuoteBoardIsland";

afterEach(cleanup);

const quote: SavedQuoteRow = {
  id: "q1", search_query: "waterfront", left_context: "the", hit: "waterfront",
  right_context: "plan", speaker_name: "Voice 6", speaker_saved_from: "Voice 1 in e-5min.wav",
  media_title: "Council meeting", run_id: "run", start_seconds: 1, note: null,
  created_at: null,
};

const props: QuoteBoardProps = {
  quotes: [quote], total: 1, projectId: "p1", projectName: "Waterfront", csrfToken: "csrf",
};

it("names a quote's auto-saved voice as its recording does, where it was saved beside it (#880, #935)", () => {
  render(<QuoteBoardIsland {...props} />);
  expect(screen.getByTestId("quote-speaker").textContent).toBe("Voice 6");
  expect(screen.getByTestId("quote-speaker-saved-from").textContent).toBe(
    "same voice as Voice 1 in e-5min.wav",
  );
});

it("shows a named voice alone (#880)", () => {
  render(
    <QuoteBoardIsland
      {...props}
      quotes={[{ ...quote, speaker_name: "Priya Shah", speaker_saved_from: null }]}
    />,
  );
  expect(screen.getByTestId("quote-speaker").textContent).toBe("Priya Shah");
  expect(screen.queryByTestId("quote-speaker-saved-from")).toBeNull();
});
