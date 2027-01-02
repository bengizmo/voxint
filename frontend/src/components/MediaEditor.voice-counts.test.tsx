// @vitest-environment jsdom
/**
 * The banner above the transcript and the real speaker rail count the same
 * voices through a reassign, its undo and a merge (#872, review L1). The rail
 * here is the real component; only the transcript player is a stand-in that
 * shows each line's speaker button.
 */
import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import type { ComponentProps } from "react";
import { flushSync } from "react-dom";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { MediaEditor } from "./MediaEditor";
import type { LabelsResult, SpeakerRail as RealSpeakerRail } from "./SpeakerRail";
import type { Segment, TranscriptPlayerProps } from "./TranscriptPlayer";

const apiFetch = vi.hoisted(() => vi.fn());
const playerSpies = vi.hoisted(() => ({ playSegment: vi.fn(), previewSegment: vi.fn() }));
vi.mock("../lib/api-client", async (original) => ({
  ...await original<typeof import("../lib/api-client")>(),
  apiFetch: (url: string, init?: RequestInit) => {
    if (url.endsWith("/voice-samples")) {
      return Promise.resolve({ json: async () => ({ speakerIds: [] }) } as Response);
    }
    if (url.includes("/word-marks")) {
      return Promise.resolve({ json: async () => ({
        runId: "run", version: "0.empty", emissions: [], stale: [],
        fillerListDefault: true, detectionError: null,
      }) } as Response);
    }
    return apiFetch(url, init);
  },
}));
vi.mock("./AnnotationLayer", () => ({
  useAnnotations: () => ({ reload: vi.fn(), toolbar: null, panel: null }),
}));
vi.mock("./OutlinePanel", () => ({ OutlinePanel: () => null }));
vi.mock("./KeymapHelp", () => ({ KeymapHelp: () => null }));
// The real rail, with its props kept so a merge's result can be adopted the
// way its merge panel hands it over.
const rail = vi.hoisted(() => ({
  props: null as ComponentProps<typeof RealSpeakerRail> | null,
}));
vi.mock("./SpeakerRail", async (original) => {
  const actual = await original<typeof import("./SpeakerRail")>();
  return {
    ...actual,
    SpeakerRail: (props: ComponentProps<typeof RealSpeakerRail>) => {
      rail.props = props;
      return <actual.SpeakerRail {...props} />;
    },
  };
});
vi.mock("./TranscriptPlayer", async () => {
  const { useImperativeHandle } = await import("react");
  return {
    TranscriptPlayer: (props: TranscriptPlayerProps & { ref?: React.Ref<unknown> }) => {
      useImperativeHandle(props.ref, () => ({
        pausePlayback: vi.fn(), playRange: vi.fn(), revealSegment: vi.fn(),
        playSegment: playerSpies.playSegment, previewSegment: playerSpies.previewSegment,
        focusCursorRow: vi.fn(() =>
          document.querySelector<HTMLElement>(`[data-line="${props.cursorIndex}"]`)),
      }));
      return (
        <div>{props.segments.map((seg, index) => (
          <p key={index} data-line={index}>
            <button className="tp-speaker-btn" onClick={() => props.onSpeakerClick?.(index, new DOMRect(0, 0, 100, 20))}>
              Line {index}: {seg.speaker}
            </button>
          </p>
        ))}</div>
      );
    },
  };
});

function lineAt(index: number, label: string, speaker: string, extra: Partial<Segment> = {}): Segment {
  return {
    start: index * 10, end: index * 10 + 9, speaker, label, text: `Text ${index}`,
    segmentId: `seg-${index}`, sourceSegmentId: `seg-${index}`, reviewTarget: true,
    verified: false, corrected: false, wordStart: null, wordEnd: null,
    wordRangeSpeakerId: null, segmentSpeakerId: null, paletteIndex: null,
    confidence: null, corrections: null, ...extra,
  };
}
function state(label: string, over: Record<string, unknown> = {}) {
  return {
    label, displayName: label, paletteIndex: 0, turnCount: 1, totalSeconds: 9,
    resolution: "unresolved", speakerId: null, speakerName: null,
    cosineConfidence: null, cosineSpeakerId: null, cosineSpeakerName: null,
    cosineGrounded: false, llmHintName: null, band: null, bandReason: null,
    candidatePromptAllowed: false, candidateSpeakerId: null, candidateSpeakerName: null,
    matchDecision: "ineligible", matchReason: null, matchSimilarity: null,
    matchMargin: null, matchVoteAgreement: null, matchEligibleSeconds: 0, ...over,
  };
}
const alice = state("SPEAKER_00", {
  displayName: "Alice", resolution: "human_assign", speakerId: "alice", speakerName: "Alice",
});
// Voice 2 speaks a whole line, too little for the matcher to compare.
const voice2 = state("SPEAKER_01", { displayName: "Voice 2", matchReason: "too_little_speech" });
const lines = [lineAt(0, "SPEAKER_00", "Alice"), lineAt(1, "SPEAKER_01", "Voice 2")];
const progress = { verified: 0, total: 2 };
const respond = (value: unknown) => ({ json: async () => value } as Response);

function banner(): string | null {
  return screen.queryByRole("region", { name: "Voices that need you" })?.textContent ?? null;
}
function railSummary(): string {
  return document.querySelector(".rail-summary")?.textContent ?? "";
}
function railHeading(): string | null {
  return document.getElementById("rail-needs-you")?.textContent ?? null;
}

beforeEach(() => {
  vi.stubGlobal("ResizeObserver", class { observe() {} disconnect() {} });
  vi.stubGlobal("CSS", { escape: (s: string) => s.replaceAll(":", "\\:") });
  Element.prototype.scrollIntoView ??= () => {};
  vi.spyOn(Element.prototype, "scrollIntoView").mockImplementation(() => {});
  apiFetch.mockReset();
});
afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

function setup() {
  render(<MediaEditor
    mediaId="media" runId="run" mediaUrl="/audio" segments={lines}
    capability={{ seekEnabled: true, reasons: [], mediaDuration: 20 }}
    lowConfidenceThreshold={0.5} reviewToken="claim" initialProgress={progress}
    speakers={[{ id: "alice", displayName: "Alice" }]}
    labelStates={[alice, voice2]} claimCsrf="csrf"
  />);
}

it("keeps the banner and the real rail in step through a reassign, its undo and a merge", async () => {
  setup();
  expect(banner()).toContain("1 voice needs you, in 1 line");
  expect(railSummary()).toBe("1 voice needs you.");
  expect(railHeading()).toMatch(/Needs you \(1\)/);

  // Reassign Voice 2's only line to Alice: Voice 2 then owns no line, so it
  // moves to Too little speech, and neither count asks for it.
  const expiresAt = new Date(Date.now() + 300_000).toISOString();
  const reassigned = [lines[0], lineAt(1, "SPEAKER_01", "Alice", { segmentSpeakerId: "alice" })];
  apiFetch
    .mockResolvedValueOnce(respond({
      segments: reassigned, progress, undo: { kind: "relabel", decisionId: "dec-1", expiresAt },
    }))
    .mockResolvedValueOnce(respond({ segments: lines, progress, labels: [alice, voice2] }));
  fireEvent.click(screen.getByRole("button", { name: "Line 1: Voice 2" }));
  fireEvent.click(screen.getByRole("radio", { name: "Just this line" }));
  fireEvent.click(screen.getByRole("option", { name: "Alice" }));
  await screen.findByRole("button", { name: "Line 1: Alice" });
  expect(banner()).toBeNull();
  expect(railHeading()).toBeNull();
  expect(railSummary()).toBe(
    "No voice needs you. 1 voice speaks too little to identify.",
  );

  // Undo puts the line back with Voice 2, and both counts come back together.
  fireEvent.click(screen.getByRole("button", { name: "Undo" }));
  await screen.findByRole("button", { name: "Line 1: Voice 2" });
  expect(banner()).toContain("1 voice needs you, in 1 line");
  expect(railSummary()).toBe("1 voice needs you.");
  expect(railHeading()).toMatch(/Needs you \(1\)/);

  // A merge of Voice 2 into Alice, adopted the way the merge panel hands it on.
  const merged: LabelsResult = {
    labels: [alice, { ...voice2, resolution: "human_assign", speakerId: "alice", speakerName: "Alice", displayName: "Alice" }],
    segments: [lines[0], lineAt(1, "SPEAKER_01", "Alice")],
    progress,
  };
  act(() => rail.props?.onLabelsChanged(merged));
  await waitFor(() => expect(banner()).toBeNull());
  expect(railHeading()).toBeNull();
  expect(railSummary()).toBe("No voice needs you.");
  // A long flow through the real rail: room for a busy machine.
}, 20_000);

it("Start reviewing reaches a voice with no line through its card", () => {
  // Voice 2 can be compared but has no line of its own (a silent voice).
  const silent = state("SPEAKER_01", { displayName: "Voice 2", matchDecision: "rejected", matchReason: "below_cosine" });
  render(<MediaEditor
    mediaId="media" runId="run" mediaUrl="/audio" segments={[lines[0]]}
    capability={{ seekEnabled: true, reasons: [], mediaDuration: 20 }}
    lowConfidenceThreshold={0.5} reviewToken="claim" initialProgress={{ verified: 0, total: 1 }}
    speakers={[{ id: "alice", displayName: "Alice" }]}
    labelStates={[alice, silent]} claimCsrf="csrf"
  />);
  expect(banner()).toContain("1 voice needs you");
  expect(banner()).not.toContain("in ");
  fireEvent.click(screen.getByRole("button", { name: "Start reviewing" }));
  const card = screen.getByRole("group", { name: "Voice 2" });
  expect(document.activeElement).toBe(card);
  expect(card.id).toBe("rail-voice-SPEAKER_01");
});

function stubStacked(stacked: boolean): void {
  vi.stubGlobal("matchMedia", (query: string) => ({
    matches: query === "(max-width: 48rem)" ? stacked : false,
    media: query, addEventListener: () => {}, removeEventListener: () => {},
  }));
}

it("Start reviewing on a phone goes to the first voice card, not a line (#880)", () => {
  stubStacked(true);
  setup();
  fireEvent.click(screen.getByRole("button", { name: "Start reviewing" }));
  const card = screen.getByRole("group", { name: "Voice 2" });
  expect(document.activeElement).toBe(card);
  expect(card.id).toBe("rail-voice-SPEAKER_01");
  expect(vi.mocked(Element.prototype.scrollIntoView).mock.contexts).toContain(card);
  // The line cursor stays where it was.
  expect(screen.getByText("Line at 0.00s")).toBeTruthy();
});

it("Hear this voice on a phone plays in place, without leaving the card (#880 review H1)", () => {
  stubStacked(true);
  setup();
  playerSpies.playSegment.mockClear();
  playerSpies.previewSegment.mockClear();
  const card = screen.getByRole("group", { name: "Voice 2" });
  fireEvent.click(within(card).getByRole("button", { name: "Hear this voice" }));
  expect(playerSpies.previewSegment).toHaveBeenCalledWith(1);
  expect(playerSpies.playSegment).not.toHaveBeenCalled();
  // The line cursor stays where it was, so nothing scrolls to the line.
  expect(screen.getByText("Line at 0.00s")).toBeTruthy();
});

it("Hear this voice at desktop width still moves to the voice's line", () => {
  stubStacked(false);
  setup();
  playerSpies.previewSegment.mockClear();
  const card = screen.getByRole("group", { name: "Voice 2" });
  fireEvent.click(within(card).getByRole("button", { name: "Hear this voice" }));
  expect(playerSpies.previewSegment).not.toHaveBeenCalled();
  expect(screen.getByText("Line at 10.00s")).toBeTruthy();
});

it("Start reviewing at desktop width still opens the first line that shows the voice", () => {
  stubStacked(false);
  setup();
  fireEvent.click(screen.getByRole("button", { name: "Start reviewing" }));
  expect(document.activeElement).not.toBe(screen.getByRole("group", { name: "Voice 2" }));
  // The cursor moved to Voice 2's line.
  expect(screen.getByText("Line at 10.00s")).toBeTruthy();
});

it("Start reviewing opens the speaker menu on the first line that needs you", async () => {
  render(<MediaEditor
    mediaId="media" runId="run" mediaUrl="/audio" segments={lines}
    capability={{ seekEnabled: true, reasons: [], mediaDuration: 20 }}
    lowConfidenceThreshold={0.5} reviewToken="claim" initialProgress={progress}
    speakers={[{ id: "alice", displayName: "Alice" }]}
    labelStates={[alice, voice2]} claimCsrf="csrf"
  />);
  // In a browser, a real click runs React's queued work (the menu opening and
  // its outside-click listener) between listeners, before the click bubbles
  // on to the document. jsdom only does that once dispatch is over, and
  // fireEvent's act() holds it even longer, so a body listener runs it here.
  const flag = globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean };
  const runQueued = () => flushSync(() => {});
  flag.IS_REACT_ACT_ENVIRONMENT = false;
  document.body.addEventListener("click", runQueued);
  try {
    screen.getByRole("button", { name: "Start reviewing" })
      .dispatchEvent(new MouseEvent("click", { bubbles: true, cancelable: true }));
  } finally {
    document.body.removeEventListener("click", runQueued);
    flag.IS_REACT_ACT_ENVIRONMENT = true;
  }
  await act(async () => {});
  expect(screen.getByRole("dialog")).toBeTruthy();
  // An outside click after that still closes it.
  fireEvent.click(document.body);
  expect(screen.queryByRole("dialog")).toBeNull();
});

// Line 1 is split into two pieces, both still Voice 2's; line 2 is whole.
const piece = (wordStart: number, wordEnd: number, reviewTarget: boolean): Segment =>
  lineAt(1, "SPEAKER_01", "Voice 2", {
    segmentId: "seg-1", sourceSegmentId: "seg-1", wordStart, wordEnd, reviewTarget,
  });
const split = [lineAt(0, "SPEAKER_00", "Alice"), piece(0, 3, true), piece(3, 6, false),
  lineAt(2, "SPEAKER_01", "Voice 2")];

it("counts a split line once in the banner, as the lines-verified counter does (#880)", () => {
  render(<MediaEditor
    mediaId="media" runId="run" mediaUrl="/audio" segments={split}
    capability={{ seekEnabled: true, reasons: [], mediaDuration: 30 }}
    lowConfidenceThreshold={0.5} reviewToken="claim"
    initialProgress={{ verified: 0, total: 3 }}
    speakers={[{ id: "alice", displayName: "Alice" }]}
    labelStates={[alice, voice2]} claimCsrf="csrf"
  />);
  expect(screen.getByText(/lines verified/).textContent).toContain("0 of 3 lines verified");
  expect(banner()).toContain("1 voice needs you, in 2 lines");
});

it("counts a split line once when assigning every line of a voice (#880)", async () => {
  render(<MediaEditor
    mediaId="media" runId="run" mediaUrl="/audio" segments={split}
    capability={{ seekEnabled: true, reasons: [], mediaDuration: 30 }}
    lowConfidenceThreshold={0.5} reviewToken="claim"
    initialProgress={{ verified: 0, total: 3 }}
    speakers={[{ id: "alice", displayName: "Alice" }]}
    labelStates={[alice, voice2]} claimCsrf="csrf"
  />);
  const assigned = state("SPEAKER_01", {
    displayName: "Alice", resolution: "human_assign", speakerId: "alice", speakerName: "Alice",
  });
  apiFetch.mockResolvedValueOnce(respond({
    labels: [alice, assigned], segments: split, progress: { verified: 0, total: 3 },
  }));
  fireEvent.click(screen.getByRole("button", { name: "Line 3: Voice 2" }));
  fireEvent.click(screen.getByRole("radio", { name: "All lines with this voice (2)" }));
  fireEvent.click(screen.getByRole("option", { name: "Alice" }));
  expect(await screen.findByText("Assigned 2 lines to Alice.")).toBeTruthy();
});

it("counts a quiet voice's split piece as its line in the banner and the rail (#935)", () => {
  // Alice's line is split; its second piece is spoken by Voice 2, whose only
  // speech it is. The server labels each piece with its own voice, so Voice 2
  // owns that piece: it needs you, in 1 line, rather than "too little speech".
  const ownPiece = lineAt(0, "SPEAKER_01", "Voice 2", {
    segmentId: "seg-0", sourceSegmentId: "seg-0", wordStart: 3, wordEnd: 6, reviewTarget: false,
  });
  const segments = [
    lineAt(0, "SPEAKER_00", "Alice", { wordStart: 0, wordEnd: 3 }), ownPiece,
    lineAt(1, "SPEAKER_00", "Alice"),
  ];
  render(<MediaEditor
    mediaId="media" runId="run" mediaUrl="/audio" segments={segments}
    capability={{ seekEnabled: true, reasons: [], mediaDuration: 20 }}
    lowConfidenceThreshold={0.5} reviewToken="claim" initialProgress={progress}
    speakers={[{ id: "alice", displayName: "Alice" }]}
    labelStates={[alice, voice2]} claimCsrf="csrf"
  />);
  expect(banner()).toContain("1 voice needs you, in 1 line");
  expect(railSummary()).toBe("1 voice needs you.");
  expect(railHeading()).toMatch(/Needs you \(1\)/);
  expect(screen.getByRole("group", { name: "Voice 2" }).textContent).toContain("1 line,");
});
