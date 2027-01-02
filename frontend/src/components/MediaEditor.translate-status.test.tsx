// @vitest-environment jsdom
/**
 * The translation poll reports the server's lowercase job statuses
 * (`TranslationJobStatus` values). A failed or cancelled job must end in the
 * error state, not read as a finished translation or stay on "Translating".
 */
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { MediaEditor } from "./MediaEditor";
import type { Segment } from "./TranscriptPlayer";
import type { JobStatus, PollableTranslateState } from "../lib/enrichment-polling";

const poll = vi.hoisted(() => ({
  state: null as PollableTranslateState | null,
  generate: null as unknown,
}));
vi.mock("../lib/api-client", async (original) => ({
  ...await original<typeof import("../lib/api-client")>(),
  apiFetch: (url: string) => Promise.resolve({
    json: async () => {
      if (url.endsWith("/translation")) return poll.state;
      if (url.endsWith("/translation/generate")) return poll.generate;
      if (url.includes("/word-marks")) {
        return { runId: "run", version: "0.empty", emissions: [], stale: [], fillerListDefault: true, detectionError: null };
      }
      return { speakerIds: [] };
    },
  } as Response),
}));
vi.mock("./AnnotationLayer", () => ({
  useAnnotations: () => ({ reload: vi.fn(), toolbar: null, panel: null }),
}));
vi.mock("./OutlinePanel", () => ({ OutlinePanel: () => null }));
vi.mock("./KeymapHelp", () => ({ KeymapHelp: () => null }));
vi.mock("./TranscriptPlayer", async () => {
  const { useImperativeHandle } = await import("react");
  return {
    TranscriptPlayer: (props: { ref?: React.Ref<unknown> }) => {
      useImperativeHandle(props.ref, () => ({
        pausePlayback: vi.fn(), playRange: vi.fn(), playSegment: vi.fn(), previewSegment: vi.fn(),
        revealSegment: vi.fn(), focusCursorRow: vi.fn(() => null),
      }));
      return null;
    },
  };
});

const line: Segment = {
  start: 0, end: 9, speaker: "Alice", label: "SPEAKER_00", text: "Text",
  segmentId: "seg-0", sourceSegmentId: "seg-0", reviewTarget: true, verified: false,
  corrected: false, wordStart: null, wordEnd: null, wordRangeSpeakerId: null,
  segmentSpeakerId: null, paletteIndex: null, confidence: null, corrections: null,
};

function open(active = true) {
  render(<MediaEditor
    mediaId="media" runId="run" mediaUrl="/audio" segments={[line]}
    capability={{ seekEnabled: true, reasons: [], mediaDuration: 10 }}
    lowConfidenceThreshold={0.5} reviewToken="claim" initialProgress={{ verified: 0, total: 1 }}
    speakers={[]} claimCsrf="csrf"
    translate={{
      csrf: "t-csrf", defaultTarget: "fr", defaultTargetLabel: "French", active,
      hasTranslation: false, activeJobId: active ? "job-1" : null, csrfCancel: "c-csrf",
      transcriptUrl: "/runs/run/transcript?read=1", languageOptions: [{ code: "fr", name: "French" }],
      detectedLanguage: "en",
    }}
  />);
}

function finished(jobStatus: JobStatus, jobError: string | null = null) {
  poll.state = {
    active: false, hasTranslation: jobStatus === "succeeded", activeJobId: null, jobStatus, jobError,
  };
}

function expectNoRunPagePointer(alert: HTMLElement) {
  expect(alert.querySelector("a")).toBeNull();
  expect(alert.textContent).not.toContain("run page");
  expect(alert.textContent).not.toContain("Reload");
}

beforeEach(() => {
  vi.stubGlobal("ResizeObserver", class { observe() {} disconnect() {} });
  vi.stubGlobal("CSS", { escape: (s: string) => s });
  poll.state = null;
  poll.generate = null;
});
afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

it("shows a running job's status while it runs", async () => {
  poll.state = {
    active: true, hasTranslation: false, activeJobId: "job-1", jobStatus: "running", jobError: null,
  };
  open();
  expect(await screen.findByText(/Translating \(running\)/)).toBeTruthy();
});

it.each<[JobStatus, string | null, string]>([
  ["failed", "The LLM timed out.", "Translation failed. The LLM timed out. Dismiss"],
  ["failed", null, "Translation failed. Dismiss"],
  ["cancelled", null, "Translation stopped before finishing because it was cancelled. Dismiss"],
  [
    "cancelled", "Cancelled by an operator.",
    "Translation stopped before finishing because it was cancelled. Cancelled by an operator. Dismiss",
  ],
])("shows the error state when the job ends %s (error %s)", async (status, jobError, text) => {
  finished(status, jobError);
  open();
  const alert = await screen.findByRole("alert");
  expect(alert.textContent).toBe(text);
  expectNoRunPagePointer(alert);
  expect(screen.getByRole("button", { name: "Dismiss" })).toBeTruthy();
  expect(screen.queryByText(/Translating/)).toBeNull();
});

it("shows a start error without pointing at the run page", async () => {
  poll.generate = { started: false, error: "No LLM is configured." };
  open(false);
  fireEvent.click(screen.getByRole("button", { name: "Translate" }));
  const alert = await screen.findByRole("alert");
  expect(alert.textContent).toBe("No LLM is configured. Dismiss");
  expectNoRunPagePointer(alert);
});

it("returns to the translate control when the job succeeds, with the way to the downloads", async () => {
  finished("succeeded");
  open();
  expect(await screen.findByRole("button", { name: "Re-translate" })).toBeTruthy();
  expect(screen.queryByRole("alert")).toBeNull();
  const done = screen.getByText(/^Translated\. Download it from/);
  expect(done.querySelector("a")?.getAttribute("href")).toBe("/runs/run/transcript?read=1");
});
