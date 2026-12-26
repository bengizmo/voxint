// @vitest-environment jsdom
import { cleanup, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";

import { SpeakerTimelineIsland, type TimelineLane } from "./SpeakerTimelineIsland";

beforeEach(() => {
  vi.stubGlobal("ResizeObserver", class { observe() {} disconnect() {} });
});
afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

function lane(over: Partial<TimelineLane>): TimelineLane {
  return {
    label: "SPEAKER_00", display_name: "Voice 1", speaker_name: null, speaker_id: null,
    resolution: "unresolved", palette_index: 0, total_seconds: 3, turn_count: 1,
    intervals: [{
      start_seconds: 0, end_seconds: 3, label: over.label ?? "SPEAKER_00", speaker_name: null,
      speaker_id: null, resolution: "unresolved", overlap: false,
    }],
    ...over,
  };
}

it("labels lanes, blocks and the legend by this recording's names (audit P3)", () => {
  render(
    <SpeakerTimelineIsland
      runId="run"
      timeline={{
        duration_seconds: 10,
        speaker_count: 2,
        lanes: [
          lane({ label: "SPEAKER_00", display_name: "Priya", speaker_name: "Priya", resolution: "human_assign" }),
          lane({ label: "SPEAKER_01", display_name: "Voice 2", palette_index: 1 }),
        ],
      }}
    />,
  );
  expect(screen.getByLabelText("Speaker timeline legend").textContent).toContain("Priya");
  expect(screen.getByLabelText("Speaker timeline legend").textContent).toContain("Voice 2");
  expect(screen.getByRole("link", { name: /^Voice 2, 0:00 to 0:03/ })).toBeTruthy();
  expect(document.body.textContent).not.toMatch(/SPEAKER_/);
});
