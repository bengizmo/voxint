// @vitest-environment jsdom
import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, expect, it } from "vitest";
import { QuoteBoardIsland, type QuoteBoardProps, type SavedQuoteRow } from "./QuoteBoardIsland";

afterEach(cleanup);

const quote: SavedQuoteRow = {
  id: "q1", search_query: "waterfront", left_context: "the", hit: "waterfront",
  right_context: "plan", speaker_name: "Voice 6", speaker_saved_as: "Voice 1",
  media_title: "Council meeting", run_id: "run", start_seconds: 1, note: null,
  created_at: null,
};

const props: QuoteBoardProps = {
  quotes: [quote], total: 1, projectId: "p1", projectName: "Waterfront", csrfToken: "csrf",
};

it("names a quote's auto-saved voice as its recording does, saved name beside it (#880)", () => {
  render(<QuoteBoardIsland {...props} />);
  expect(screen.getByTestId("quote-speaker").textContent).toBe("Voice 6");
  expect(screen.getByTestId("quote-speaker-saved-as").textContent).toBe(
    "saved as \u201cVoice 1\u201d",
  );
});

it("shows a named voice alone (#880)", () => {
  render(
    <QuoteBoardIsland
      {...props}
      quotes={[{ ...quote, speaker_name: "Priya Shah", speaker_saved_as: null }]}
    />,
  );
  expect(screen.getByTestId("quote-speaker").textContent).toBe("Priya Shah");
  expect(screen.queryByTestId("quote-speaker-saved-as")).toBeNull();
});
