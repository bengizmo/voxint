// @vitest-environment jsdom
/**
 * Explore's link opens the editor at the match (#901): `?t=SECONDS` selects the
 * line that time lands on and brings it on screen. The transcript player is a
 * stand-in that records the cursor and the reveal.
 */
import { cleanup, render } from "@testing-library/react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { MediaEditor } from "./MediaEditor";
import type { Segment, TranscriptPlayerProps } from "./TranscriptPlayer";

const player = vi.hoisted(() => ({ revealSegment: vi.fn(), cursor: null as number | null | undefined }));
vi.mock("../lib/api-client", async (original) => ({
  ...await original<typeof import("../lib/api-client")>(),
  apiFetch: (url: string) => Promise.resolve({
    json: async () => (url.includes("/word-marks")
      ? { runId: "run", version: "0.empty", emissions: [], stale: [], fillerListDefault: true, detectionError: null }
      : { speakerIds: [] }),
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
    TranscriptPlayer: (props: TranscriptPlayerProps & { ref?: React.Ref<unknown> }) => {
      useImperativeHandle(props.ref, () => ({
        pausePlayback: vi.fn(), playRange: vi.fn(), playSegment: vi.fn(), previewSegment: vi.fn(),
        revealSegment: player.revealSegment, focusCursorRow: vi.fn(() => null),
      }));
      player.cursor = props.cursorIndex;
      return null;
    },
  };
});

function lineAt(index: number): Segment {
  return {
    start: index * 10, end: index * 10 + 9, speaker: "Alice", label: "SPEAKER_00",
    text: `Text ${index}`, segmentId: `seg-${index}`, sourceSegmentId: `seg-${index}`,
    reviewTarget: true, verified: false, corrected: false, wordStart: null, wordEnd: null,
    wordRangeSpeakerId: null, segmentSpeakerId: null, paletteIndex: null,
    confidence: null, corrections: null,
  };
}
const alice = {
  label: "SPEAKER_00", displayName: "Alice", paletteIndex: 0, turnCount: 3, totalSeconds: 27,
  resolution: "human_assign", speakerId: "alice", speakerName: "Alice",
  cosineConfidence: null, cosineSpeakerId: null, cosineSpeakerName: null,
  cosineGrounded: false, llmHintName: null, band: null, bandReason: null,
  candidatePromptAllowed: false, candidateSpeakerId: null, candidateSpeakerName: null,
  matchDecision: null, matchReason: null, matchSimilarity: null,
  matchMargin: null, matchVoteAgreement: null, matchEligibleSeconds: 0,
};

function open(search: string) {
  window.history.replaceState(null, "", `/media/media/editor${search}`);
  render(<MediaEditor
    mediaId="media" runId="run" mediaUrl="/audio" segments={[lineAt(0), lineAt(1), lineAt(2)]}
    capability={{ seekEnabled: true, reasons: [], mediaDuration: 30 }}
    lowConfidenceThreshold={0.5} reviewToken="claim" initialProgress={{ verified: 0, total: 3 }}
    speakers={[{ id: "alice", displayName: "Alice" }]}
    labelStates={[alice]} claimCsrf="csrf"
  />);
}

beforeEach(() => {
  vi.stubGlobal("ResizeObserver", class { observe() {} disconnect() {} });
  vi.stubGlobal("CSS", { escape: (s: string) => s });
  player.revealSegment.mockReset();
  player.cursor = null;
});
afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
  window.history.replaceState(null, "", "/");
});

it("opens at the line the link's time lands on, selected and revealed", () => {
  open("?token=claim&t=12.5");
  expect(player.cursor).toBe(1);
  expect(player.revealSegment).toHaveBeenCalledWith(1);
});

it("snaps a time in a gap forward to the next line", () => {
  open("?t=19.5");
  expect(player.cursor).toBe(2);
  expect(player.revealSegment).toHaveBeenCalledWith(2);
});

it("opens at the first line to check without a time, or past the end", () => {
  open("?token=claim");
  expect(player.cursor).toBe(0);
  cleanup();
  open("?t=99");
  expect(player.cursor).toBe(0);
  expect(player.revealSegment).not.toHaveBeenCalled();
});
