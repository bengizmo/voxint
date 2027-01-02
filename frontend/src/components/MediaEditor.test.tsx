// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { MediaEditor, type MediaEditorProps } from "./MediaEditor";
import { ApiError } from "../lib/api-client";
import type { WriteGuard } from "../lib/editor-mutations";
import type { ComponentProps } from "react";
import type { LabelStateShape } from "../lib/speaker-bands";
import { REMATCHED_DETAIL, sendWrite, type RematchChannel } from "../lib/rematch";
import type { LabelsResult, SpeakerRail as RealSpeakerRail } from "./SpeakerRail";
import type {
  Segment,
  TranscriptPlayerHandle,
  TranscriptPlayerProps,
} from "./TranscriptPlayer";

const availability = vi.hoisted(() => vi.fn());
const wordMarks = vi.hoisted(() => vi.fn());
// Keep existing write assertions independent of the new read-only availability call.
const apiFetch = vi.hoisted(() => vi.fn());
vi.mock("../lib/api-client", async (original) => ({
  ...await original<typeof import("../lib/api-client")>(),
  apiFetch: (url: string, init?: RequestInit) => url.endsWith("/voice-samples")
    ? availability(url, init) : url.includes("/word-marks")
      ? wordMarks(url, init) : apiFetch(url, init),
}));
// Tests reach the annotation panel's jump through `annotations`.
const annotations = vi.hoisted(() => ({
  onJump: null as ((line: number) => boolean | void) | null,
}));
vi.mock("./AnnotationLayer", () => ({
  useAnnotations: (options: { onJump: (line: number) => boolean | void }) => {
    annotations.onJump = options.onJump;
    return { reload: vi.fn(), toolbar: null, panel: null };
  },
}));
// The rail renders nothing; tests reach its onLabelsChanged through `rail`.
const rail = vi.hoisted(() => ({
  writeGuard: undefined as WriteGuard | undefined,
  onLabelsChanged: null as ((result: LabelsResult) => void) | null,
  props: null as ComponentProps<typeof RealSpeakerRail> | null,
  // The editor's re-match channel, as the rail reads it from context.
  channel: null as RematchChannel | null,
}));
vi.mock("./SpeakerRail", async () => {
  const { useContext } = await import("react");
  const { RematchContext } = await import("../lib/rematch");
  return {
    SpeakerRail: (props: ComponentProps<typeof RealSpeakerRail>) => {
      rail.onLabelsChanged = props.onLabelsChanged;
      rail.writeGuard = props.writeGuard;
      rail.props = props;
      rail.channel = useContext(RematchContext);
      return null;
    },
  };
});
vi.mock("./OutlinePanel", () => ({ OutlinePanel: () => null }));
vi.mock("./KeymapHelp", () => ({ KeymapHelp: () => null }));
const player = vi.hoisted(() => ({
  pausePlayback: vi.fn(),
  playRange: vi.fn(),
  revealSegment: vi.fn(),
  onMainPlay: undefined as (() => void) | undefined,
  cursorIndex: undefined as number | undefined,
  previewSegment: vi.fn(),
  playSegment: vi.fn(),
  focusCursorRow: vi.fn(() => null),
  highlightLabels: null as ReadonlySet<string> | null,
  // A transcript line or waveform-region click selects through this.
  onSegmentSelect: undefined as ((index: number) => boolean | void) | undefined,
  splitFocus: null as TranscriptPlayerProps["splitFocus"],
  onSplitAt: undefined as TranscriptPlayerProps["onSplitAt"],
  reassignGroups: undefined as TranscriptPlayerProps["reassignGroups"],
  onNameVoiceForPiece: undefined as TranscriptPlayerProps["onNameVoiceForPiece"],
  segments: [] as readonly Segment[],
}));
vi.mock("./TranscriptPlayer", async () => {
  const { useImperativeHandle } = await import("react");
  return {
    TranscriptPlayer: (
      props: TranscriptPlayerProps & { ref?: React.Ref<TranscriptPlayerHandle> },
    ) => {
      player.onMainPlay = props.onMainPlay;
      player.cursorIndex = props.cursorIndex;
      player.highlightLabels = props.highlightLabels ?? null;
      player.onSegmentSelect = props.onSegmentSelect;
      player.splitFocus = props.splitFocus ?? null;
      player.onSplitAt = props.onSplitAt;
      player.reassignGroups = props.reassignGroups;
      player.onNameVoiceForPiece = props.onNameVoiceForPiece;
      player.segments = props.segments;
      useImperativeHandle(props.ref, () => ({
        pausePlayback: player.pausePlayback,
        playRange: player.playRange,
        revealSegment: player.revealSegment,
        playSegment: player.playSegment,
        previewSegment: player.previewSegment,
        focusCursorRow: player.focusCursorRow,
      }));
      return (
        <div>{props.segments.map((seg, index) => (
          <button key={index} onClick={(event) => {
            event.currentTarget.focus();
            props.onSpeakerClick?.(index, new DOMRect(0, 0, 100, 20));
          }}>Speaker {index}: {seg.speaker}</button>
        ))}</div>
      );
    },
  };
});

const segments = [0, 1].map((index) => ({
  start: index, end: index + 1, speaker: "Alice",
  label: "VOICE/A", segmentId: `seg-${index}`, sourceSegmentId: `seg-${index}`,
  text: `Text ${index}`, reviewTarget: true, verified: false, corrected: false,
  wordStart: null, wordEnd: null, wordRangeSpeakerId: null,
  paletteIndex: null, confidence: null, corrections: null,
})) satisfies Segment[];

const defaultLabelStates = [{
  label: "VOICE/A", displayName: "Alice", paletteIndex: 0, turnCount: 2, totalSeconds: 2,
  resolution: "human_assign", speakerId: "alice", speakerName: "Alice",
  cosineConfidence: null, cosineSpeakerId: null, cosineSpeakerName: null,
  cosineGrounded: false, llmHintName: null, band: null, bandReason: null,
  candidatePromptAllowed: false, candidateSpeakerId: null, candidateSpeakerName: null,
  matchDecision: null, matchReason: null, matchSimilarity: null,
  matchMargin: null, matchVoteAgreement: null, matchEligibleSeconds: 0,
}];

function setup(overrides: Partial<MediaEditorProps> = {}) {
  render(<MediaEditor
    mediaId="media" runId="run" mediaUrl="/audio"
    segments={segments}
    capability={{ seekEnabled: true, reasons: [], mediaDuration: 2 }}
    lowConfidenceThreshold={0.5}
    reviewToken="claim"
    initialProgress={{ verified: 0, total: 2 }}
    speakers={[{ id: "alice", displayName: "Alice" }, { id: "bob", displayName: "Bob" }]}
    labelStates={defaultLabelStates}
    claimCsrf="claim-csrf"
    {...overrides}
  />);
  fireEvent.click(screen.getByRole("button", { name: "Speaker 1: Alice" }));
}
// jsdom has no scrollIntoView, so give vi.spyOn a function to wrap.
Element.prototype.scrollIntoView ??= () => {};

function body(call = 0) {
  return new URLSearchParams(String(vi.mocked(apiFetch).mock.calls[call][1]?.body));
}
// The plan the server answers for an ordinary name or rename: no confirm step.
function planResponse(over: Record<string, unknown> = {}) {
  return {
    json: async () => ({
      runId: "run", label: null, name: "x", action: "enroll", speakerId: null, oldName: null,
      placeholder: false, needsConfirmation: false, otherRecordings: [], assetRecordings: 0,
      fingerprint: "fp-0", ...over,
    }),
  } as Response;
}

beforeEach(() => {
  vi.stubGlobal("ResizeObserver", class { observe() {} disconnect() {} });
  vi.stubGlobal("CSS", { escape: (s: string) => s.replaceAll(":", "\\:") });
  vi.spyOn(Element.prototype, "scrollIntoView").mockImplementation(() => {});
  wordMarks.mockReset().mockResolvedValue({ json: async () => ({
    runId: "run", version: "0.empty", emissions: [], stale: [], exportTurns: {}, fillerListDefault: true, detectionError: null,
  }) });
  availability.mockReset().mockResolvedValue({ json: async () => ({ speakerIds: [] }) });
  // clearAllMocks keeps queued Once implementations; reset so none can leak.
  vi.mocked(apiFetch).mockReset();
  vi.mocked(apiFetch).mockResolvedValue({
    json: async () => ({ segments, progress: { verified: 0, total: 2 }, labels: [] }),
  } as unknown as Response);
});
afterEach(() => {
  cleanup();
  vi.clearAllMocks();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
  window.history.replaceState(null, "", "/");
});

it("assigns the clicked segment rather than the previous cursor", async () => {
  setup();
  fireEvent.click(screen.getByRole("radio", { name: "Just this line" }));
  fireEvent.click(screen.getByRole("option", { name: "Bob" }));
  await waitFor(() => expect(apiFetch).toHaveBeenCalledOnce());
  expect(vi.mocked(apiFetch).mock.calls[0][0]).toBe("/review/run/segments/seg-1/relabel");
  expect(body().get("speaker_id")).toBe("bob");
  expect(body().get("token")).toBe("claim");
  expect(screen.queryByRole("dialog")).toBeNull();
});

it("names the assigned speaker as the line reads it (#893)", async () => {
  // An auto-saved voice is "Voice 1" in the speakers list but reads as its
  // recording's label on the line; the status must agree with the line.
  const relabeled = segments.map((seg, index) =>
    index === 1 ? { ...seg, speaker: "S5" } : seg);
  vi.mocked(apiFetch).mockResolvedValueOnce({
    json: async () => ({ segments: relabeled, progress: { verified: 0, total: 2 } }),
  } as unknown as Response);
  setup({ claimCsrf: "claim-csrf" });
  fireEvent.click(screen.getByRole("radio", { name: "Just this line" }));
  fireEvent.click(screen.getByRole("option", { name: "Bob" }));
  expect(await screen.findByText("Assigned to S5.")).toBeTruthy();
  expect(screen.queryByText("Assigned to Bob.")).toBeNull();
});

it("falls back to the speakers-list name when the line has none (#893)", async () => {
  const relabeled = segments.map((seg, index) =>
    index === 1 ? { ...seg, speaker: " " } : seg);
  vi.mocked(apiFetch).mockResolvedValueOnce({
    json: async () => ({ segments: relabeled, progress: { verified: 0, total: 2 } }),
  } as unknown as Response);
  setup({ claimCsrf: "claim-csrf" });
  fireEvent.click(screen.getByRole("radio", { name: "Just this line" }));
  fireEvent.click(screen.getByRole("option", { name: "Bob" }));
  expect(await screen.findByText("Assigned to Bob.")).toBeTruthy();
});

it("offers undo for a segment relabel and adopts the undo result", async () => {
  const expiresAt = new Date(Date.now() + 300_000).toISOString();
  const relabeled = segments.map((seg, index) =>
    index === 1 ? { ...seg, speaker: "Bob" } : seg);
  vi.mocked(apiFetch)
    .mockResolvedValueOnce({
      json: async () => ({
        segments: relabeled,
        progress: { verified: 0, total: 2 },
        undo: { kind: "relabel", decisionId: "dec-9", expiresAt },
      }),
    } as unknown as Response)
    .mockResolvedValueOnce({
      json: async () => ({
        segments, progress: { verified: 0, total: 2 }, labels: defaultLabelStates,
      }),
    } as unknown as Response);
  setup({ claimCsrf: "claim-csrf" });
  fireEvent.click(screen.getByRole("radio", { name: "Just this line" }));
  fireEvent.click(screen.getByRole("option", { name: "Bob" }));
  await screen.findByText("Line speaker changed.");
  expect(screen.getByRole("button", { name: "Speaker 1: Bob" })).toBeTruthy();
  expect(screen.getByText("Assigned to Bob.")).toBeTruthy();

  fireEvent.click(screen.getByRole("button", { name: "Undo" }));

  await screen.findByRole("button", { name: "Speaker 1: Alice" });
  expect(vi.mocked(apiFetch).mock.calls[1][0]).toBe("/review/run/undo/relabel");
  const undoBody = new URLSearchParams(String(vi.mocked(apiFetch).mock.calls[1][1]?.body));
  expect(undoBody.get("decision_id")).toBe("dec-9");
  expect(undoBody.get("nonce")).toBe("undo:dec-9");
  expect(undoBody.get("csrf_token")).toBe("claim-csrf");
  expect(screen.queryByText("Line speaker changed.")).toBeNull();
  // The live region no longer claims the undone assignment.
  expect(screen.queryByText("Assigned to Bob.")).toBeNull();
});

async function relabelThenRefusedUndo() {
  const expiresAt = new Date(Date.now() + 300_000).toISOString();
  const relabeled = segments.map((seg, index) =>
    index === 1 ? { ...seg, speaker: "Bob" } : seg);
  vi.mocked(apiFetch)
    .mockResolvedValueOnce({
      json: async () => ({
        segments: relabeled,
        progress: { verified: 0, total: 2 },
        undo: { kind: "relabel", decisionId: "dec-9", expiresAt },
      }),
    } as unknown as Response)
    .mockRejectedValueOnce(new ApiError(409, "changed again"));
  setup({ claimCsrf: "claim-csrf" });
  fireEvent.click(screen.getByRole("radio", { name: "Just this line" }));
  fireEvent.click(screen.getByRole("option", { name: "Bob" }));
  await screen.findByText("Line speaker changed.");
}

it("refetches the run after a refused undo and keeps the toast", async () => {
  await relabelThenRefusedUndo();
  // Another tab moved line 1 on to Carol after the relabel.
  const serverTruth = segments.map((seg, index) =>
    index === 1 ? { ...seg, speaker: "Carol" } : seg);
  vi.mocked(apiFetch).mockResolvedValueOnce({
    json: async () => ({
      segments: serverTruth,
      progress: { verified: 1, total: 2 },
      labels: defaultLabelStates,
      speakers: [{ id: "alice", displayName: "Alice" }, { id: "carol", displayName: "Carol" }],
    }),
  } as unknown as Response);

  fireEvent.click(screen.getByRole("button", { name: "Undo" }));

  await screen.findByRole("button", { name: "Speaker 1: Carol" });
  expect(screen.queryByText("Assigned to Bob.")).toBeNull();
  expect(vi.mocked(apiFetch).mock.calls[1][0]).toBe("/review/run/undo/relabel");
  expect(vi.mocked(apiFetch).mock.calls[2][0]).toBe("/review/run/labels");
  expect(vi.mocked(apiFetch).mock.calls[2][1]?.method).toBeUndefined();
  expect(screen.getByText("Too late to undo. This was changed again since.")).toBeTruthy();
});

it("shares the editor guard with the rail through an undo conflict refetch", async () => {
  await relabelThenRefusedUndo();
  const busyRef = rail.writeGuard?.busyRef;
  expect(busyRef?.current).toBe(false);
  let respond!: (value: Response) => void;
  vi.mocked(apiFetch).mockReturnValueOnce(new Promise<Response>((resolve) => { respond = resolve; }));
  fireEvent.click(screen.getByRole("button", { name: "Undo" }));
  await waitFor(() => expect(apiFetch).toHaveBeenCalledTimes(3));
  expect(vi.mocked(apiFetch).mock.calls[2][0]).toBe("/review/run/labels");
  expect(rail.writeGuard?.busyRef).toBe(busyRef);
  expect(busyRef?.current).toBe(true);
  expect(rail.writeGuard?.busy).toBe(true);
  expect(screen.getByRole("button", { name: "Verify & next v" })).toHaveProperty("disabled", true);
  await act(async () => respond({
    json: async () => ({ segments, labels: defaultLabelStates, progress: { verified: 0, total: 2 } }),
  } as Response));
  expect(busyRef?.current).toBe(false);
  expect(rail.writeGuard?.busy).toBe(false);
  expect(screen.getByRole("button", { name: "Verify & next v" })).toHaveProperty("disabled", false);
});

it("drops editor writes while a rail write holds the shared guard", () => {
  setup();
  fireEvent.keyDown(screen.getByRole("combobox"), { key: "Escape" });
  const guard = rail.writeGuard;
  expect(guard).toBeDefined();
  guard!.busyRef.current = true;

  for (const key of ["v", "1"]) fireEvent.keyDown(document.body, { key });
  fireEvent.click(screen.getByRole("button", { name: "Verify & next v" }));

  expect(apiFetch).not.toHaveBeenCalled();
  guard!.busyRef.current = false;
});

it("drops a refetch that a newer rail ruling overtook", async () => {
  await relabelThenRefusedUndo();
  let respond: (value: Response) => void = () => {};
  vi.mocked(apiFetch).mockReturnValueOnce(
    new Promise<Response>((r) => {
      respond = r;
    }),
  );

  fireEvent.click(screen.getByRole("button", { name: "Undo" }));
  await waitFor(() => expect(apiFetch).toHaveBeenCalledTimes(3));
  // Inject an adoption directly to exercise the #725 counter drop; the real
  // rail now shares the editor guard and cannot write while this GET is in flight.
  const ruled = segments.map((seg, index) =>
    index === 1 ? { ...seg, speaker: "Dana" } : seg);
  act(() => {
    rail.onLabelsChanged?.({
      segments: ruled, progress: { verified: 0, total: 2 }, labels: defaultLabelStates,
    });
  });
  await screen.findByRole("button", { name: "Speaker 1: Dana" });
  // The GET was read before that ruling committed.
  const stale = segments.map((seg, index) =>
    index === 1 ? { ...seg, speaker: "Carol" } : seg);
  await act(async () => {
    respond({
      json: async () => ({
        segments: stale, progress: { verified: 0, total: 2 }, labels: defaultLabelStates,
      }),
    } as unknown as Response);
  });

  expect(screen.getByRole("button", { name: "Speaker 1: Dana" })).toBeTruthy();
  expect(screen.queryByRole("button", { name: "Speaker 1: Carol" })).toBeNull();
});

it("gives up on a refetch that hangs, releasing the editor", async () => {
  await relabelThenRefusedUndo();
  const warn = vi.spyOn(console, "warn").mockImplementation(() => {});
  let signal: AbortSignal | undefined;
  vi.mocked(apiFetch).mockImplementationOnce((_url, init) => {
    signal = init?.signal ?? undefined;
    return new Promise<Response>((_resolve, reject) => {
      signal?.addEventListener("abort", () => reject(new DOMException("aborted", "AbortError")));
    });
  });
  vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout"] });

  fireEvent.click(screen.getByRole("button", { name: "Undo" }));
  await act(async () => {
    await vi.advanceTimersByTimeAsync(9_999);
  });
  expect(signal?.aborted).toBe(false);
  expect(screen.getByRole("button", { name: "Verify & next v" })).toHaveProperty("disabled", true);
  await act(async () => {
    await vi.advanceTimersByTimeAsync(1);
  });
  vi.useRealTimers();

  expect(signal?.aborted).toBe(true);
  expect(warn).toHaveBeenCalledOnce();
  expect(screen.getByRole("button", { name: "Verify & next v" })).toHaveProperty("disabled", false);
});

it("keeps the stale view and the toast when the refetch fails", async () => {
  await relabelThenRefusedUndo();
  const warn = vi.spyOn(console, "warn").mockImplementation(() => {});
  vi.mocked(apiFetch).mockRejectedValueOnce(new TypeError("Failed to fetch"));

  fireEvent.click(screen.getByRole("button", { name: "Undo" }));

  await waitFor(() => expect(warn).toHaveBeenCalledOnce());
  expect(vi.mocked(apiFetch).mock.calls[2][0]).toBe("/review/run/labels");
  expect(screen.getByRole("button", { name: "Speaker 1: Bob" })).toBeTruthy();
  expect(screen.getByText("Too late to undo. This was changed again since.")).toBeTruthy();
});

function line(index: number, label: string, speaker: string, seconds = 1, extra = {}) {
  return {
    ...segments[0], start: index * 10, end: index * 10 + seconds, label, speaker,
    segmentId: `seg-${index}`, sourceSegmentId: `seg-${index}`, ...extra,
  };
}

function labelState(label: string, resolution: string, speakerId: string | null, speakerName: string | null) {
  // displayName follows the server's rule: a named voice shows its speaker.
  return {
    ...defaultLabelStates[0], label, resolution, speakerId, speakerName,
    displayName: speakerName ?? label,
  };
}

const roster = [
  { id: "alice", displayName: "Alice" },
  { id: "bob", displayName: "Bob" },
  { id: "voice2", displayName: "Voice 2" },
  { id: "cass", displayName: "Cass" },
];

function openComparison(lines: Segment[], labelStates: ReturnType<typeof labelState>[], at: number) {
  player.previewSegment.mockClear();
  render(<MediaEditor
    mediaId="media" runId="run" mediaUrl="/audio" segments={lines}
    capability={{ seekEnabled: true, reasons: [], mediaDuration: 60 }}
    lowConfidenceThreshold={0.5} reviewToken="claim"
    initialProgress={{ verified: 0, total: lines.length }}
    speakers={roster} labelStates={labelStates}
  />);
  fireEvent.click(screen.getByRole("button", { name: `Speaker ${at}: ${lines[at].speaker}` }));
}

function compareNames(): string[] {
  return screen.queryAllByRole("button", { name: /^Hear (?!this voice)(?!.* from another recording$)/ })
    .map((button) => button.getAttribute("aria-label") ?? "");
}

it("compares against roster voices speaking under other labels", () => {
  const lines = [
    line(0, "S0", "Alice"),           // machine-matched to Alice, short
    line(1, "S1", "Bob"),             // operator-assigned to Bob
    line(2, "S0", "Alice", 3),        // machine, long
    line(3, "S2", "Voice 2"),         // unresolved placeholder, not roster Voice 2
    line(4, "S3", "Alice", 1),        // operator-assigned Alice, short
    line(5, "S3", "Alice", 4),        // operator-assigned Alice, long: preferred
  ];
  const states = [
    labelState("S0", "grounded_cosine", "alice", "Alice"),
    labelState("S1", "human_assign", "bob", "Bob"),
    labelState("S2", "unresolved", null, null),
    labelState("S3", "human_assign", "alice", "Alice"),
  ];
  openComparison(lines, states, 0);

  // Alice is the speaker on the opened line, yet she is offered: her S3 lines
  // are a different voice cluster. The placeholder "Voice 2" maps to nobody.
  expect(compareNames()).toEqual(["Hear Alice", "Hear Bob"]);

  fireEvent.click(screen.getByRole("button", { name: "Hear Alice" }));
  expect(player.previewSegment).toHaveBeenLastCalledWith(5);
  fireEvent.click(screen.getByRole("button", { name: "Hear Bob" }));
  expect(player.previewSegment).toHaveBeenLastCalledWith(1);
  expect(screen.getByRole("dialog")).toBeTruthy();
});

it("leaves out voices heard only under the opened line's label", () => {
  const lines = [line(0, "S0", "Alice"), line(1, "S0", "Bob"), line(2, "S1", "Cass")];
  const states = [
    labelState("S0", "human_assign", "alice", "Alice"),
    labelState("S1", "human_assign", "cass", "Cass"),
  ];
  openComparison(lines, states, 0);

  expect(compareNames()).toEqual(["Hear Cass"]);
});

it("maps a whole-segment override by the name it shows", () => {
  const lines = [line(0, "S0", "Alice"), line(1, "S1", "Bob"), line(2, "S1", "Alice")];
  const states = [
    labelState("S0", "human_assign", "alice", "Alice"),
    // S1 resolves to Cass, but its lines were overridden to Bob and Alice.
    labelState("S1", "human_assign", "cass", "Cass"),
  ];
  openComparison(lines, states, 0);

  expect(compareNames()).toEqual(["Hear Alice", "Hear Bob"]);
  fireEvent.click(screen.getByRole("button", { name: "Hear Alice" }));
  expect(player.previewSegment).toHaveBeenLastCalledWith(2);
});

it("uses a split child's own override", () => {
  const lines = [
    line(0, "S0", "Alice"),
    line(1, "S1", "Bob", 1, { wordStart: 0, wordEnd: 2, wordRangeSpeakerId: "bob" }),
    line(2, "S1", "Voice 2", 1, { wordStart: 2, wordEnd: 4 }),
  ];
  const states = [
    labelState("S0", "human_assign", "alice", "Alice"),
    labelState("S1", "unresolved", null, null),
  ];
  openComparison(lines, states, 0);

  expect(compareNames()).toEqual(["Hear Bob"]);
});

it("offers no comparison when playback cannot seek", () => {
  setup({
    segments: [{ ...segments[0], speaker: "Bob" }, segments[1]],
    capability: { seekEnabled: false, reasons: [], mediaDuration: 2 },
    speakers: [{ id: "alice", displayName: "Alice" }, { id: "bob", displayName: "Bob" }],
  });
  expect(screen.queryByRole("button", { name: "Hear Bob" })).toBeNull();
});

function renderUnclaimed(overrides: Partial<MediaEditorProps> = {}) {
  render(<MediaEditor
    mediaId="media" runId="run" mediaUrl="/audio"
    segments={segments}
    capability={{ seekEnabled: true, reasons: [], mediaDuration: 2 }}
    lowConfidenceThreshold={0.5}
    reviewToken={null}
    initialProgress={{ verified: 0, total: 2 }}
    speakers={[]}
    claimCsrf="claim-csrf"
    {...overrides}
  />);
}

it("auto-claims the editor for a single operator and adopts the token", async () => {
  vi.mocked(apiFetch).mockResolvedValue({
    json: async () => ({ token: "fresh-token", tagCsrf: "tag", clipCsrf: "clip" }),
  } as unknown as Response);
  renderUnclaimed();
  await waitFor(() => expect(apiFetch).toHaveBeenCalledOnce());
  const [url, init] = vi.mocked(apiFetch).mock.calls[0];
  expect(url).toBe("/media/media/editor/claim");
  expect(init?.method).toBe("POST");
  expect(init?.headers).toMatchObject({
    "content-type": "application/x-www-form-urlencoded",
  });
  expect(body().get("run_id")).toBe("run");
  expect(body().get("csrf_token")).toBe("claim-csrf");
  await waitFor(() =>
    expect(new URLSearchParams(window.location.search).get("token")).toBe("fresh-token"));
  expect(screen.queryByText("Read-only view.", { exact: false })).toBeNull();
});

it.each([
  ["several operators share the console", { multiUser: true }],
  ["a review token is already held", { reviewToken: "held" }],
])("does not auto-claim when %s", async (_case, overrides) => {
  renderUnclaimed(overrides);
  await new Promise((resolve) => setTimeout(resolve, 0));
  expect(apiFetch).not.toHaveBeenCalled();
});

it("keeps a single operator's claim across a reload", async () => {
  // #722: the reloaded page adopts the token from its URL, so releasing on
  // unload would leave it holding a dead claim.
  const beacon = vi.fn(() => true);
  vi.stubGlobal("navigator", { ...navigator, sendBeacon: beacon });
  renderUnclaimed({ reviewToken: "held" });
  window.dispatchEvent(new Event("beforeunload"));
  window.dispatchEvent(new Event("pagehide"));
  expect(beacon).not.toHaveBeenCalled();

  // The reloaded page mounts with the same token and edits with it.
  cleanup();
  renderUnclaimed({ reviewToken: "held" });
  fireEvent.keyDown(document.body, { key: "v" });
  await waitFor(() => expect(apiFetch).toHaveBeenCalledOnce());
  expect(vi.mocked(apiFetch).mock.calls[0][0]).toBe("/review/run/segments/seg-0/verify");
  expect(body().get("token")).toBe("held");
  expect(screen.queryByText(/expired or was taken over/)).toBeNull();
});

it.each(["beforeunload", "pagehide"])(
  "releases a multi-user claim on %s",
  (event) => {
    const beacon = vi.fn<typeof navigator.sendBeacon>(() => true);
    vi.stubGlobal("navigator", { ...navigator, sendBeacon: beacon });
    renderUnclaimed({ reviewToken: "held", multiUser: true });
    window.dispatchEvent(new Event(event));
    expect(beacon).toHaveBeenCalledOnce();
    const [url, data] = beacon.mock.calls[0];
    expect(url).toBe("/media/media/editor/release");
    const sent = new URLSearchParams(data as URLSearchParams);
    expect(sent.get("run_id")).toBe("run");
    expect(sent.get("token")).toBe("held");
  },
);

it("encodes label-scope assignment paths", async () => {
  setup();
  fireEvent.click(screen.getByRole("radio", { name: /All lines/ }));
  fireEvent.click(screen.getByRole("option", { name: "Bob" }));
  await waitFor(() => expect(apiFetch).toHaveBeenCalledOnce());
  expect(vi.mocked(apiFetch).mock.calls[0][0]).toBe("/review/run/labels/VOICE%2FA/decision");
  expect(body().get("action")).toBe("assign");
  expect(await screen.findByText("Assigned 2 lines to Bob.")).toBeTruthy();
});

it("names at label scope through the shared naming path", async () => {
  vi.mocked(apiFetch).mockResolvedValueOnce(planResponse());
  setup({ labelStates: [{
    ...defaultLabelStates[0], resolution: "unresolved", speakerId: null, speakerName: null,
  }] });
  fireEvent.change(screen.getByRole("combobox"), { target: { value: "Mara" } });
  fireEvent.click(screen.getByRole("option", { name: 'Create "Mara"' }));
  await waitFor(() => expect(apiFetch).toHaveBeenCalledTimes(2));
  expect(vi.mocked(apiFetch).mock.calls[0][0]).toBe(
    "/review/run/labels/VOICE%2FA/name-plan?token=claim&display_name=Mara&rematch_seen=0",
  );
  expect(vi.mocked(apiFetch).mock.calls[1][0]).toBe("/review/run/labels/VOICE%2FA/name");
  expect(body(1).get("display_name")).toBe("Mara");
  expect(body(1).get("csrf_token")).toBe("claim-csrf");
  expect(body(1).get("expected")).toBe("fp-0");
});

it("at Just this line, a new name says it names the whole voice and does", async () => {
  vi.mocked(apiFetch).mockResolvedValueOnce(planResponse());
  setup({
    segments: segments.map((seg) => ({ ...seg, segmentSpeakerId: null })),
    labelStates: [{
      ...defaultLabelStates[0], resolution: "unresolved", speakerId: null, speakerName: null,
    }],
  });
  fireEvent.click(screen.getByRole("radio", { name: "Just this line" }));
  fireEvent.change(screen.getByRole("combobox"), { target: { value: "Mara" } });
  expect(screen.queryByRole("option", { name: 'Create "Mara"' })).toBeNull();
  fireEvent.click(screen.getByRole("option", { name: "Name this voice \u201cMara\u201d on all 2 lines" }));
  await waitFor(() => expect(apiFetch).toHaveBeenCalledTimes(2));
  expect(vi.mocked(apiFetch).mock.calls[0][0]).toBe(
    "/review/run/labels/VOICE%2FA/name-plan?token=claim&display_name=Mara&rematch_seen=0",
  );
  expect(vi.mocked(apiFetch).mock.calls[1][0]).toBe("/review/run/labels/VOICE%2FA/name");
});

it("at Just this line, a saved voice named meanwhile is refused, not enrolled", async () => {
  // Another tab renamed Voice 1 to Alice: the fresh plan enrolls a new person
  // from Alice's voice. The editor refuses before any write.
  vi.mocked(apiFetch).mockResolvedValueOnce(planResponse({ action: "enroll" }));
  setup({
    segments: segments.map((seg) => ({ ...seg, segmentSpeakerId: null })),
    speakers: [{ id: "voice-1", displayName: "Voice 1", placeholder: true }],
    labelStates: [{
      ...defaultLabelStates[0], resolution: "auto_enroll", speakerId: "voice-1",
      speakerName: "Voice 1", displayName: "Voice 1",
    }],
  });
  fireEvent.click(screen.getByRole("radio", { name: "Just this line" }));
  fireEvent.change(screen.getByRole("combobox"), { target: { value: "Mara" } });
  fireEvent.click(screen.getByRole("option", { name: "Name this voice \u201cMara\u201d on all 2 lines" }));
  expect(await screen.findByText(/This voice was named meanwhile/)).toBeTruthy();
  expect(apiFetch).toHaveBeenCalledOnce(); // the plan only, no write
});

it("at Just this line, naming a saved voice goes through as a naming (#935)", async () => {
  // The server says "name" for a first naming of a saved voice, not "rename".
  vi.mocked(apiFetch).mockResolvedValueOnce(planResponse({
    action: "name", speakerId: "voice-1", currentSpeakerId: "voice-1", oldName: "Voice 1",
    placeholder: true,
  }));
  setup({
    segments: segments.map((seg) => ({ ...seg, segmentSpeakerId: null })),
    speakers: [{ id: "voice-1", displayName: "Voice 1", placeholder: true }],
    labelStates: [{
      ...defaultLabelStates[0], resolution: "auto_enroll", speakerId: "voice-1",
      speakerName: "Voice 1", displayName: "Voice 1",
    }],
  });
  fireEvent.click(screen.getByRole("radio", { name: "Just this line" }));
  fireEvent.change(screen.getByRole("combobox"), { target: { value: "Mara" } });
  fireEvent.click(screen.getByRole("option", { name: "Name this voice \u201cMara\u201d on all 2 lines" }));
  await waitFor(() => expect(apiFetch).toHaveBeenCalledTimes(2));
  expect(vi.mocked(apiFetch).mock.calls[1][0]).toBe("/review/run/labels/VOICE%2FA/name");
  expect(screen.queryByText(/This voice was named meanwhile/)).toBeNull();
});

it("at Just this line, a voice another tab named is refused, not enrolled", async () => {
  // Same claim in a second tab: it named the voice Alice. The fresh plan is
  // still "enroll", but the voice now resolves to Alice.
  vi.mocked(apiFetch).mockResolvedValueOnce(
    planResponse({ action: "enroll", currentSpeakerId: "alice" }),
  );
  setup({
    segments: segments.map((seg) => ({ ...seg, segmentSpeakerId: null })),
    labelStates: [{
      ...defaultLabelStates[0], resolution: "unresolved", speakerId: null, speakerName: null,
    }],
  });
  fireEvent.click(screen.getByRole("radio", { name: "Just this line" }));
  fireEvent.change(screen.getByRole("combobox"), { target: { value: "Mara" } });
  fireEvent.click(screen.getByRole("option", { name: "Name this voice \u201cMara\u201d on all 2 lines" }));
  expect(await screen.findByText(/This voice was named meanwhile/)).toBeTruthy();
  expect(apiFetch).toHaveBeenCalledOnce();
});

it("at Just this line, the row counts only the lines that follow the voice", () => {
  setup({
    segments: segments.map((seg, index) => ({
      // The line the menu opens on follows the voice; the other has Bob.
      ...seg, segmentSpeakerId: index === 1 ? null : "bob",
    })),
    speakers: [{ id: "bob", displayName: "Bob" }],
    labelStates: [{
      ...defaultLabelStates[0], resolution: "unresolved", speakerId: null, speakerName: null,
    }],
  });
  fireEvent.click(screen.getByRole("radio", { name: "Just this line" }));
  fireEvent.change(screen.getByRole("combobox"), { target: { value: "Mara" } });
  expect(
    screen.getByRole("option", {
      name: "Name this voice \u201cMara\u201d on the 1 of its 2 lines that follow it",
    }),
  ).toBeTruthy();
});

it("at Just this line, a line given its own speaker offers no new name", () => {
  // Naming the voice would leave this line with Bob, so the row would lie.
  setup({
    segments: segments.map((seg) => ({ ...seg, segmentSpeakerId: "bob" })),
    speakers: [{ id: "bob", displayName: "Bob" }],
    labelStates: [{
      ...defaultLabelStates[0], resolution: "unresolved", speakerId: null, speakerName: null,
    }],
  });
  fireEvent.click(screen.getByRole("radio", { name: "Just this line" }));
  fireEvent.change(screen.getByRole("combobox"), { target: { value: "Mara" } });
  expect(screen.queryByRole("option", { name: /Mara/ })).toBeNull();
});

it("at Just this line, a voice already named offers no new name", () => {
  // Typing "Mara" on one of Alice's lines would move all of Alice's lines to
  // a new person made from Alice's voice samples.
  setup();
  fireEvent.click(screen.getByRole("radio", { name: "Just this line" }));
  fireEvent.change(screen.getByRole("combobox"), { target: { value: "Mara" } });
  expect(screen.queryByRole("option", { name: /Mara/ })).toBeNull();
  fireEvent.click(screen.getByRole("radio", { name: /All lines/ }));
  expect(screen.getByRole("option", { name: 'Create "Mara"' })).toBeTruthy();
});

it("at Just this line, an unnamed saved voice can be named", () => {
  setup({
    // As the API sends them: a line that follows its voice says so with null.
    segments: segments.map((seg) => ({ ...seg, segmentSpeakerId: null })),
    speakers: [{ id: "voice-1", displayName: "Voice 1", placeholder: true }],
    labelStates: [{
      ...defaultLabelStates[0], resolution: "auto_enroll", speakerId: "voice-1",
      speakerName: "Voice 1", displayName: "Voice 1",
    }],
  });
  fireEvent.click(screen.getByRole("radio", { name: "Just this line" }));
  fireEvent.change(screen.getByRole("combobox"), { target: { value: "Mara" } });
  expect(
    screen.getByRole("option", { name: "Name this voice \u201cMara\u201d on all 2 lines" }),
  ).toBeTruthy();
});

it("offers Rename on a line that shows its voice's qualified name (#846)", () => {
  const qualified = "Alice (saved voice)";
  render(<MediaEditor
    mediaId="media" runId="run" mediaUrl="/audio"
    segments={segments.map((seg) => ({ ...seg, speaker: qualified }))}
    capability={{ seekEnabled: true, reasons: [], mediaDuration: 2 }}
    lowConfidenceThreshold={0.5}
    reviewToken="claim"
    initialProgress={{ verified: 0, total: 2 }}
    speakers={[{ id: "alice", displayName: "Alice" }, { id: "bob", displayName: "Bob" }]}
    labelStates={[{
      ...defaultLabelStates[0], displayName: qualified, displayQualifier: "saved voice",
    }]}
    claimCsrf="claim-csrf"
  />);
  fireEvent.click(screen.getByRole("button", { name: `Speaker 1: ${qualified}` }));
  // Rename starts from the stored name, never the qualified text (#846).
  fireEvent.click(screen.getByRole("button", { name: "✎ Rename “Alice”…" }));
  expect((screen.getByLabelText("Rename “Alice”") as HTMLInputElement).value).toBe("Alice");
});

it("offers to rename an auto-saved voice by the name its line shows (#880 review M2)", () => {
  render(<MediaEditor
    mediaId="media" runId="run" mediaUrl="/audio"
    segments={segments.map((seg) => ({ ...seg, speaker: "Voice 6" }))}
    capability={{ seekEnabled: true, reasons: [], mediaDuration: 2 }}
    lowConfidenceThreshold={0.5}
    reviewToken="claim"
    initialProgress={{ verified: 0, total: 2 }}
    speakers={[{ id: "alice", displayName: "Voice 1", placeholder: true }, { id: "bob", displayName: "Bob" }]}
    labelStates={[{
      ...defaultLabelStates[0], displayName: "Voice 6", speakerName: "Voice 1",
      resolution: "auto_enroll", unnamedSaved: true,
    }]}
    claimCsrf="claim-csrf"
  />);
  fireEvent.click(screen.getByRole("button", { name: "Speaker 1: Voice 6" }));
  fireEvent.click(screen.getByRole("button", { name: "✎ Rename “Voice 6”…" }));
  expect((screen.getByLabelText("Rename “Voice 6”") as HTMLInputElement).value).toBe("Voice 6");
});

describe("a person stored as \"Voice 2 (saved voice)\" (#846)", () => {
  const literal = "Voice 2 (saved voice)";
  const roster = [
    { id: "lit", displayName: literal },
    { id: "v2", displayName: "Voice 2", placeholder: true },
  ];
  function renderLiteral(displayName: string, segmentSpeakerId?: string | null) {
    render(<MediaEditor
      mediaId="media" runId="run" mediaUrl="/audio"
      segments={segments.map((seg) => ({ ...seg, speaker: displayName, segmentSpeakerId }))}
      capability={{ seekEnabled: true, reasons: [], mediaDuration: 2 }}
      lowConfidenceThreshold={0.5}
      reviewToken="claim"
      initialProgress={{ verified: 0, total: 2 }}
      speakers={roster}
      labelStates={[{
        ...defaultLabelStates[0], speakerId: "lit", speakerName: literal, displayName,
        displayQualifier: displayName === literal ? null : "saved voice",
      }]}
      claimCsrf="claim-csrf"
    />);
    fireEvent.click(screen.getAllByRole("button", { name: `Speaker 1: ${displayName}` })[0]);
  }
  async function renameTarget(): Promise<string> {
    vi.mocked(apiFetch).mockResolvedValueOnce(planResponse({ action: "rename" }));
    vi.mocked(apiFetch).mockResolvedValue({
      json: async () => ({ labels: defaultLabelStates, segments, progress: { verified: 0, total: 2 } }),
    } as Response);
    fireEvent.click(screen.getByRole("button", { name: `✎ Rename “${literal}”…` }));
    expect((screen.getByLabelText(`Rename “${literal}”`) as HTMLInputElement).value).toBe(literal);
    fireEvent.change(screen.getByLabelText(`Rename “${literal}”`), { target: { value: "Robin" } });
    fireEvent.click(screen.getByRole("button", { name: "Save" }));
    await waitFor(() => expect(vi.mocked(apiFetch).mock.calls.length).toBeGreaterThan(1));
    return String(vi.mocked(apiFetch).mock.calls[1][0]);
  }

  it("renames that person, not the saved Voice 2, without a clash", async () => {
    renderLiteral(literal, null);
    expect(await renameTarget()).toBe("/review/run/speakers/lit/rename");
  });

  it("renames that person while a clash marks them", async () => {
    renderLiteral(`${literal} (saved voice)`, null);
    expect(await renameTarget()).toBe("/review/run/speakers/lit/rename");
  });

  it("renames that person from an older payload without line ids", async () => {
    renderLiteral(literal);
    expect(await renameTarget()).toBe("/review/run/speakers/lit/rename");
  });
});

it("never offers a voice sample it had to guess from a shown name (#846)", () => {
  // An older payload: line 2 shows "Voice 2 (saved voice)" with no ids, which
  // could be the saved Voice 2 or a person stored with that tail.
  render(<MediaEditor
    mediaId="media" runId="run" mediaUrl="/audio"
    segments={segments.map((seg, index) => index === 1
      ? { ...seg, label: "VOICE/B", speaker: "Voice 2 (saved voice)", end: 5 }
      : seg)}
    capability={{ seekEnabled: true, reasons: [], mediaDuration: 5 }}
    lowConfidenceThreshold={0.5}
    reviewToken="claim"
    initialProgress={{ verified: 0, total: 2 }}
    speakers={[
      { id: "alice", displayName: "Alice" },
      { id: "lit", displayName: "Voice 2 (saved voice)" },
      { id: "v2", displayName: "Voice 2", placeholder: true },
    ]}
    labelStates={[
      defaultLabelStates[0],
      { ...defaultLabelStates[0], label: "VOICE/B", displayName: "Voice 7", speakerId: "v7",
        speakerName: "Voice 7", resolution: "auto_enroll" },
    ]}
    claimCsrf="claim-csrf"
  />);
  fireEvent.click(screen.getAllByRole("button", { name: /^Speaker \d+: Alice$/ })[0]);
  const menu = screen.getByRole("dialog", { name: "Assign speaker for Alice" });
  expect(within(menu).queryByRole("button", { name: /^Hear Voice 2/ })).toBeNull();
});

it("hides Rename on a line overridden to someone else, whatever it shows (#846)", () => {
  render(<MediaEditor
    mediaId="media" runId="run" mediaUrl="/audio"
    segments={segments.map((seg) => ({ ...seg, segmentSpeakerId: "bob" }))}
    capability={{ seekEnabled: true, reasons: [], mediaDuration: 2 }}
    lowConfidenceThreshold={0.5}
    reviewToken="claim"
    initialProgress={{ verified: 0, total: 2 }}
    speakers={[{ id: "alice", displayName: "Alice" }, { id: "bob", displayName: "Bob" }]}
    labelStates={defaultLabelStates}
    claimCsrf="claim-csrf"
  />);
  // The lines still read "Alice" but their override names Bob: renaming
  // would rename the label's Alice, not the speaker the line holds.
  fireEvent.click(screen.getAllByRole("button", { name: /^Speaker 1: Alice/ })[0]);
  const menu = screen.getByRole("dialog", { name: "Assign speaker for Alice" });
  expect(within(menu).queryByRole("button", { name: /Rename/ })).toBeNull();
});

it("renames a person with the claim CSRF and adopts the server's labels and undo", async () => {
  const undo = {
    kind: "name", eventId: "ev-1", expiresAt: "2099-01-01T00:00:00Z",
    speakerName: "Alicia", oldName: "Alice", otherRecordings: 0,
  };
  vi.mocked(apiFetch).mockResolvedValueOnce(planResponse({ action: "rename" }));
  vi.mocked(apiFetch).mockResolvedValue({
    json: async () => ({
      labels: [{ ...defaultLabelStates[0], displayName: "Alicia", speakerName: "Alicia" }],
      segments: segments.map((seg) => ({ ...seg, speaker: "Alicia" })),
      progress: { verified: 0, total: 2 },
      undo,
      speakers: [{ id: "alice", displayName: "Alicia" }, { id: "bob", displayName: "Bob" }],
    }),
  } as Response);
  setup({ segments: segments.map((seg, index) =>
    index === 0 ? { ...seg, label: "VOICE/B" } : seg) });
  fireEvent.click(screen.getByRole("button", { name: /Rename/ }));
  fireEvent.change(screen.getByLabelText("Rename “Alice”"), { target: { value: " Alicia " } });
  fireEvent.click(screen.getByRole("button", { name: "Save" }));
  await screen.findByText("Renamed speaker to Alicia.");
  expect(vi.mocked(apiFetch).mock.calls[0][0]).toBe(
    "/review/run/speakers/alice/rename-plan?token=claim&display_name=Alicia&label=VOICE%2FA&rematch_seen=0",
  );
  expect(vi.mocked(apiFetch).mock.calls[1][0]).toBe("/review/run/speakers/alice/rename");
  // The voice the popover was opened on goes with the write too.
  expect(body(1).get("label")).toBe("VOICE/A");
  expect(body(1).get("csrf_token")).toBe("claim-csrf");
  expect(body(1).get("token")).toBe("claim");
  expect(rail.props?.labelStates?.[0]).toMatchObject({ displayName: "Alicia", speakerName: "Alicia" });
  expect(screen.getByText("Renamed Alice to Alicia.")).toBeTruthy();
  // The undo's answer says what happened to summaries and topic lists.
  vi.mocked(apiFetch).mockResolvedValueOnce({
    json: async () => ({
      labels: defaultLabelStates, segments, progress: { verified: 0, total: 2 },
      undone: { assetsRestored: 1, assetsRegenerated: 0, note: "1 summary or topic list is up to date again." },
    }),
  } as Response);
  fireEvent.click(screen.getByRole("button", { name: "Undo" }));
  expect(await screen.findByText("1 summary or topic list is up to date again.")).toBeTruthy();
});

it("explains unsupported label reset without sending a mutation", () => {
  setup();
  fireEvent.click(screen.getByRole("radio", { name: /All lines/ }));
  fireEvent.click(screen.getByRole("button", { name: /Reset to detected speaker/ }));
  expect(apiFetch).not.toHaveBeenCalled();
  expect(screen.getByRole("alert").textContent).toContain('Reset works only for "Just this line"');
});


it("blocks global assignment and review shortcuts while the popover is open", () => {
  setup();
  const panel = screen.getByRole("dialog");
  for (const key of ["1", "=", "v"]) fireEvent.keyDown(panel, { key });
  expect(apiFetch).not.toHaveBeenCalled();
  expect(screen.getByRole("dialog")).toBe(panel);
});

it("explains copying the previous speaker at the first segment", () => {
  setup();
  fireEvent.keyDown(screen.getByRole("combobox"), { key: "Escape" });
  fireEvent.keyDown(document.body, { key: "=" });
  expect(screen.getByText("No previous line to copy from.")).toBeTruthy();
  expect(apiFetch).not.toHaveBeenCalled();
});

function adopt(result: Partial<LabelsResult>) {
  act(() => {
    rail.onLabelsChanged?.({
      segments, progress: { verified: 0, total: 2 }, labels: defaultLabelStates, ...result,
    });
  });
}

function editBox(): HTMLTextAreaElement {
  return screen.getByRole<HTMLTextAreaElement>("textbox", {
    name: "Corrected transcript text for this line",
  });
}

const serverEdited = segments.map((seg, index) =>
  index === 0 ? { ...seg, text: "Text 0 from elsewhere" } : seg);

it("keeps an unsaved edit when an adopted result changes the line's text", () => {
  setup();
  fireEvent.keyDown(screen.getByRole("combobox"), { key: "Escape" });
  expect(editBox().value).toBe("Text 0");
  fireEvent.change(editBox(), { target: { value: "My correction" } });

  adopt({ segments: serverEdited });

  expect(editBox().value).toBe("My correction");
  const notice = screen.getByText(
    "This line changed while you were editing. Your edit is kept; saving it replaces the new text.",
  );
  // Shown on screen, not only to screen readers.
  expect(notice.closest(".visually-hidden")).toBeNull();
});

it("loads the new text into an untouched edit box", () => {
  setup();
  fireEvent.keyDown(screen.getByRole("combobox"), { key: "Escape" });

  adopt({ segments: serverEdited });

  expect(editBox().value).toBe("Text 0 from elsewhere");
  expect(screen.queryByText(/This line changed while you were editing/)).toBeNull();
});

it.each([
  ["the typed text", "Saved wording", "Saved wording"],
  // An empty box reverts the line to its pipeline text.
  ["other text than was typed", "", "Pipeline wording"],
])("treats a save that returns %s as clean", async (_name, typed, saved) => {
  setup();
  fireEvent.keyDown(screen.getByRole("combobox"), { key: "Escape" });
  fireEvent.change(editBox(), { target: { value: typed } });
  vi.mocked(apiFetch).mockResolvedValueOnce({
    json: async () => ({
      verified: false, corrected: typed !== "", text: saved,
      progress: { verified: 0, total: 2 },
    }),
  } as unknown as Response);

  fireEvent.keyDown(editBox(), { key: "Enter", ctrlKey: true });

  await waitFor(() => expect(apiFetch).toHaveBeenCalledOnce());
  expect(String(vi.mocked(apiFetch).mock.calls[0][0])).toBe("/review/run/segments/seg-0/text");
  await waitFor(() => expect(editBox().value).toBe(saved));
  expect(screen.queryByText(/This line changed while you were editing/)).toBeNull();
});

function savedStatus(): HTMLElement {
  // The always-mounted status line Save edit writes to (#901).
  const status = screen.getAllByRole("status").find((el) => el.tagName === "P" && el.textContent === "");
  expect(status).toBeTruthy();
  return status!;
}

function saveTyped(text: string) {
  fireEvent.change(editBox(), { target: { value: text } });
  fireEvent.click(screen.getByRole("button", { name: /^Save edit/ }));
}

function savedResponse(text: string) {
  vi.mocked(apiFetch).mockResolvedValueOnce({
    json: async () => ({
      verified: false, corrected: true, text,
      progress: { verified: 0, total: 2 },
    }),
  } as unknown as Response);
}

it("keeps Save edit disabled until the box differs from the line (#935)", () => {
  setup();
  const save = () => screen.getByRole("button", { name: /^Save edit/ }) as HTMLButtonElement;
  // A tap on it as the layout moves must write nothing.
  expect(save().disabled).toBe(true);
  fireEvent.click(save());
  expect(apiFetch).not.toHaveBeenCalled();
  // Only spaces at the ends added: still the line's own text.
  fireEvent.change(editBox(), { target: { value: ` ${editBox().value} ` } });
  expect(save().disabled).toBe(true);
  fireEvent.change(editBox(), { target: { value: "A real correction" } });
  expect(save().disabled).toBe(false);
});

it("says Saved. in a polite status after Save edit, until the box changes (#901)", async () => {
  setup();
  fireEvent.keyDown(screen.getByRole("combobox"), { key: "Escape" });
  // The region is there before the save, so a screen reader hears the first one.
  const status = savedStatus();
  savedResponse("Saved wording");
  saveTyped("Saved wording");

  const notice = await screen.findByText("Saved.");
  expect(notice).toBe(status);
  expect(notice.closest(".visually-hidden")).toBeNull();
  fireEvent.change(editBox(), { target: { value: "Saved wording, and more" } });
  expect(screen.queryByText("Saved.")).toBeNull();
});

it("drops Saved. when the line's text changes by other means (#901 M1)", async () => {
  setup();
  fireEvent.keyDown(screen.getByRole("combobox"), { key: "Escape" });
  savedResponse("Saved wording");
  saveTyped("Saved wording");
  await screen.findByText("Saved.");

  // An undo or a refetch adopts other text for the same line.
  adopt({ segments: serverEdited });

  expect(editBox().value).toBe("Text 0 from elsewhere");
  expect(screen.queryByText("Saved.")).toBeNull();
});

it("says nothing is saved when the save fails (#901)", async () => {
  setup();
  fireEvent.keyDown(screen.getByRole("combobox"), { key: "Escape" });
  vi.mocked(apiFetch).mockRejectedValueOnce(new ApiError(500, "the server could not save"));
  saveTyped("Saved wording");

  expect((await screen.findByRole("alert")).textContent).toMatch(/could not save/);
  expect(screen.queryByText("Saved.")).toBeNull();
});

it("highlights only the labels each adopted result changed", () => {
  const twoLabels = [
    { ...defaultLabelStates[0], label: "VOICE/A" },
    { ...defaultLabelStates[0], label: "VOICE/B" },
  ];
  setup({ labelStates: twoLabels });
  const toBob = (ls: (typeof twoLabels)[number]) =>
    ({ ...ls, speakerId: "bob", speakerName: "Bob" });

  // Two results adopted before a re-render: the second moved only VOICE/B.
  act(() => {
    rail.onLabelsChanged?.({
      segments, progress: { verified: 0, total: 2 },
      labels: [toBob(twoLabels[0]), twoLabels[1]],
    });
    rail.onLabelsChanged?.({
      segments, progress: { verified: 0, total: 2 },
      labels: [toBob(twoLabels[0]), toBob(twoLabels[1])],
    });
  });

  expect([...(player.highlightLabels ?? [])]).toEqual(["VOICE/B"]);
});

function deferredSave(): (text: string) => Promise<void> {
  let respond: (value: Response) => void = () => {};
  vi.mocked(apiFetch).mockReturnValueOnce(new Promise<Response>((r) => { respond = r; }));
  return async (text: string) => {
    await act(async () => {
      respond({
        json: async () => ({
          verified: false, corrected: true, text, progress: { verified: 0, total: 2 },
        }),
      } as unknown as Response);
    });
  };
}

it("leaves a line without asking when only spaces at its ends changed (#935)", async () => {
  setup();
  fireEvent.keyDown(screen.getByRole("combobox"), { key: "Escape" });
  // Save edit is off for this, so leaving must not warn about it either.
  fireEvent.change(editBox(), { target: { value: `${editBox().value}  ` } });
  fireEvent.keyDown(editBox(), { key: "Escape" });
  fireEvent.keyDown(document.body, { key: "n" });
  expect(screen.queryByText(/You have an unsaved edit/)).toBeNull();
  await waitFor(() => expect(editBox().value).toBe("Text 1"));
  expect(apiFetch).not.toHaveBeenCalled();
});

it("does not write a late save reply into another line's edit box", async () => {
  setup();
  fireEvent.keyDown(screen.getByRole("combobox"), { key: "Escape" });
  fireEvent.change(editBox(), { target: { value: "Line 0 fixed" } });
  const finish = deferredSave();
  fireEvent.keyDown(editBox(), { key: "Enter", ctrlKey: true });
  await waitFor(() => expect(apiFetch).toHaveBeenCalledOnce());

  // Skip to line 1 (navigation stays live) and start a draft there before
  // the save replies. The pending save could still fail, so the first skip
  // warns and the second leaves.
  fireEvent.keyDown(document.body, { key: "n" });
  expect(screen.getByText(/You have an unsaved edit/)).toBeTruthy();
  fireEvent.keyDown(document.body, { key: "n" });
  await waitFor(() => expect(editBox().value).toBe("Text 1"));
  fireEvent.change(editBox(), { target: { value: "Line 1 draft" } });

  await finish("Line 0 fixed");

  expect(editBox().value).toBe("Line 1 draft");
  expect(screen.queryByText(/This line changed while you were editing/)).toBeNull();

  // The late reply left line 1's baseline alone, so new text for line 1 still
  // reads as overtaking the draft rather than replacing it.
  adopt({ segments: segments.map((seg, index) =>
    index === 1 ? { ...seg, text: "Text 1 from elsewhere" } : seg) });
  expect(editBox().value).toBe("Line 1 draft");
  expect(screen.getByText(/This line changed while you were editing/)).toBeTruthy();
});

it("keeps typing done while a save was pending, without the overtaken notice", async () => {
  setup();
  fireEvent.keyDown(screen.getByRole("combobox"), { key: "Escape" });
  fireEvent.change(editBox(), { target: { value: "First" } });
  const finish = deferredSave();
  fireEvent.keyDown(editBox(), { key: "Enter", ctrlKey: true });
  await waitFor(() => expect(apiFetch).toHaveBeenCalledOnce());
  fireEvent.change(editBox(), { target: { value: "First, then more" } });

  await finish("First");

  expect(editBox().value).toBe("First, then more");
  expect(screen.queryByText(/This line changed while you were editing/)).toBeNull();
});

it("clears the overtaken notice when the kept edit is saved as the line's text", async () => {
  setup();
  fireEvent.keyDown(screen.getByRole("combobox"), { key: "Escape" });
  fireEvent.change(editBox(), { target: { value: "My correction" } });
  adopt({ segments: serverEdited });
  expect(screen.getByText(/This line changed while you were editing/)).toBeTruthy();

  // Settle on the new text and save it: the line's text does not change.
  fireEvent.change(editBox(), { target: { value: "Text 0 from elsewhere" } });
  const finish = deferredSave();
  fireEvent.keyDown(editBox(), { key: "Enter", ctrlKey: true });
  await waitFor(() => expect(apiFetch).toHaveBeenCalledOnce());
  await finish("Text 0 from elsewhere");

  expect(screen.queryByText(/This line changed while you were editing/)).toBeNull();
});

it.each([
  ["a 409 (claim ended, e.g. the recording went to the trash)", 409, "lost"],
  ["a 404 (the recording was deleted)", 404, "deleted"],
  ["a 503 (transient)", 503, "kept"],
  ["a busy 409 (Voxint was updating the recording, #935)", 409, "busy"],
] as const)("reads %s on the claim heartbeat", async (_name, status, outcome) => {
  setup();
  let rejected = false;
  vi.mocked(apiFetch).mockImplementationOnce(async () => {
    rejected = true;
    // The server marks a lost claim's 409 "claim" (#935: only that one ends it).
    throw new ApiError(status, "gone", outcome === "lost" ? "claim" : outcome === "busy" ? "busy" : null);
  });
  Object.defineProperty(document, "visibilityState", { configurable: true, value: "visible" });
  document.dispatchEvent(new Event("visibilitychange"));

  await waitFor(() => expect(rejected).toBe(true));
  const [url] = vi.mocked(apiFetch).mock.calls[0];
  expect(String(url)).toMatch(/\/editor\/refresh$/);
  // Let the rejection reach the heartbeat's catch before asserting.
  await act(async () => {
    await new Promise((resolve) => setTimeout(resolve, 0));
  });
  const lost = screen.queryByText(/Your claim expired or was taken over/);
  const deleted = screen.queryByText(/This recording was permanently deleted/);
  if (outcome === "lost") {
    expect(lost).toBeTruthy();
    expect(screen.getByRole("button", { name: /Re-claim/ })).toBeTruthy();
  } else if (outcome === "deleted") {
    expect(deleted).toBeTruthy();
    expect(lost).toBeNull();
    expect(screen.queryByRole("button", { name: /Re-claim/ })).toBeNull();
  } else {
    expect(lost).toBeNull();
    expect(deleted).toBeNull();
    expect(editBox().readOnly).toBe(false);
  }
});

it.each([
  ["an unmarked 409 as a state conflict", new ApiError(409, "cannot correct a split segment; remove the split first"), false],
  ["a marked 409 as a lost claim", new ApiError(409, "Claim taken.", "claim"), true],
])("reads %s on a text save (#728)", async (_name, error, lost) => {
  setup();
  fireEvent.keyDown(screen.getByRole("combobox"), { key: "Escape" });
  fireEvent.change(editBox(), { target: { value: "My correction" } });
  vi.mocked(apiFetch).mockRejectedValueOnce(error);

  fireEvent.keyDown(editBox(), { key: "Enter", ctrlKey: true });

  await waitFor(() => expect(apiFetch).toHaveBeenCalledOnce());
  if (lost) {
    expect(await screen.findByText(/Your claim expired or was taken over/)).toBeTruthy();
  } else {
    expect(await screen.findByText(error.detail)).toBeTruthy();
    expect(screen.queryByText(/Your claim expired or was taken over/)).toBeNull();
    expect(editBox().value).toBe("My correction");
  }
});

function startEdit(overrides: Partial<MediaEditorProps> = {}) {
  setup(overrides);
  fireEvent.keyDown(screen.getByRole("combobox"), { key: "Escape" });
  fireEvent.change(editBox(), { target: { value: "My correction" } });
}

// Each way the operator moves the cursor to line 1. Returns what the move
// reported, where it reports anything.
function moveCalled(name: string): () => boolean | void {
  const moves: Record<string, () => boolean | void> = {
    "a transcript line or waveform-region click": () => player.onSegmentSelect?.(1),
    "the skip key": () => { fireEvent.keyDown(document.body, { key: "n" }); },
    "the next-line key": () => { fireEvent.keyDown(document.body, { key: "j" }); },
    "an annotation jump": () => annotations.onJump?.(1),
  };
  return () => {
    let went: boolean | void = undefined;
    act(() => { went = moves[name](); });
    return went;
  };
}

const UNSAVED_WARNING = /You have an unsaved edit/;

// A transcript click is played by the player itself; an annotation jump asks
// the editor to play the line even when the cursor stays. Key moves wait whole.
it.each([
  ["a transcript line or waveform-region click", false],
  ["the skip key", false],
  ["the next-line key", false],
  ["an annotation jump", true],
])("warns before %s drops an unsaved edit, then discards it on a repeat (#732)", async (name, plays) => {
  const move = moveCalled(name);
  startEdit();

  expect(move()).not.toBe(true);
  expect(editBox().value).toBe("My correction");
  expect(screen.getByText(UNSAVED_WARNING)).toBeTruthy();
  expect(player.playSegment.mock.calls).toEqual(plays ? [[1]] : []);

  expect(move()).not.toBe(false);
  await waitFor(() => expect(editBox().value).toBe("Text 1"));
  expect(screen.queryByText(UNSAVED_WARNING)).toBeNull();
});

it("moves at once when the edit box holds no unsaved edit", () => {
  setup();
  fireEvent.keyDown(screen.getByRole("combobox"), { key: "Escape" });

  expect(moveCalled("a transcript line or waveform-region click")()).toBe(true);

  expect(editBox().value).toBe("Text 1");
  expect(screen.queryByText(UNSAVED_WARNING)).toBeNull();
});

it.each([
  ["", false],
  [" even after a move warned meanwhile", true],
])("does not advance past an edit typed while a verify was pending%s", async (_name, clicked) => {
  setup();
  fireEvent.keyDown(screen.getByRole("combobox"), { key: "Escape" });
  let respond: (value: Response) => void = () => {};
  vi.mocked(apiFetch).mockReturnValueOnce(new Promise<Response>((r) => { respond = r; }));
  fireEvent.keyDown(document.body, { key: "v" });
  await waitFor(() => expect(apiFetch).toHaveBeenCalledOnce());
  fireEvent.change(editBox(), { target: { value: "Typed during verify" } });
  // That warning asked for a repeat of the click, not consent for the advance.
  if (clicked) moveCalled("a transcript line or waveform-region click")();

  await act(async () => {
    respond({
      json: async () => ({
        verified: true, corrected: false, text: "Text 0", progress: { verified: 1, total: 2 },
      }),
    } as unknown as Response);
  });

  expect(editBox().value).toBe("Typed during verify");
  expect(screen.getByText(/Line at 0\.00s/)).toBeTruthy();
});

it("focuses the new line after a confirmed key move", async () => {
  startEdit();
  fireEvent.keyDown(document.body, { key: "j" });
  expect(player.focusCursorRow).not.toHaveBeenCalled();

  fireEvent.keyDown(document.body, { key: "j" });

  await waitFor(() => expect(editBox().value).toBe("Text 1"));
  await waitFor(() => expect(player.focusCursorRow).toHaveBeenCalled());
});

it("relabels another line from its popover without leaving an unsaved edit", async () => {
  setup();
  fireEvent.change(editBox(), { target: { value: "My correction" } });
  fireEvent.click(screen.getByRole("radio", { name: "Just this line" }));
  fireEvent.click(screen.getByRole("option", { name: "Bob" }));

  await waitFor(() => expect(apiFetch).toHaveBeenCalledOnce());
  expect(vi.mocked(apiFetch).mock.calls[0][0]).toBe("/review/run/segments/seg-1/relabel");
  expect(editBox().value).toBe("My correction");
  expect(screen.getByText(/Line at 0\.00s/)).toBeTruthy();
});

async function loseClaimOn(key: { key: string; ctrlKey?: boolean }, target: Element) {
  vi.mocked(apiFetch).mockRejectedValueOnce(new ApiError(409, "Claim taken.", "claim"));
  fireEvent.keyDown(target, key);
  await screen.findByText(/Your claim expired or was taken over/);
}

it("shows an unsaved edit while the claim is lost and restores it on re-claim (#734)", async () => {
  startEdit({ claimCsrf: "claim-csrf" });
  await loseClaimOn({ key: "Enter", ctrlKey: true }, editBox());

  expect(screen.queryByRole("textbox", {
    name: "Corrected transcript text for this line",
  })).toBeNull();
  const kept = screen.getByRole<HTMLTextAreaElement>("textbox", { name: "Your unsaved edit" });
  expect(kept.value).toBe("My correction");
  expect(kept.readOnly).toBe(true);
  expect(screen.getByText(/Your unsaved edit is below/)).toBeTruthy();

  // Nothing can save the edit until a re-claim, so the cursor stays on its
  // line even when the jump is repeated; the jump still plays its line.
  moveCalled("an annotation jump")();
  moveCalled("an annotation jump")();
  expect(kept.value).toBe("My correction");
  expect(player.playSegment.mock.calls).toEqual([[1], [1]]);

  vi.mocked(apiFetch).mockResolvedValueOnce({
    json: async () => ({ token: "fresh-token", tagCsrf: "tag", clipCsrf: "clip" }),
  } as unknown as Response);
  fireEvent.click(screen.getByRole("button", { name: "re-claim to keep editing it" }));

  await waitFor(() => expect(editBox().value).toBe("My correction"));
  expect(screen.queryByRole("textbox", { name: "Your unsaved edit" })).toBeNull();
  expect(screen.getByText(/Line at 0\.00s/)).toBeTruthy();
});

it("offers a plain re-claim when the claim is lost with no unsaved edit (#734)", async () => {
  setup({ claimCsrf: "claim-csrf" });
  fireEvent.keyDown(screen.getByRole("combobox"), { key: "Escape" });
  await loseClaimOn({ key: "v" }, document.body);

  expect(screen.getByRole("button", { name: "Re-claim to continue editing" })).toBeTruthy();
  expect(screen.queryByRole("textbox", { name: "Your unsaved edit" })).toBeNull();
  expect(screen.queryByText(/Your unsaved edit is below/)).toBeNull();
});

it("does not let a held key answer its own warning", () => {
  startEdit();
  fireEvent.keyDown(document.body, { key: "j" });
  fireEvent.keyDown(document.body, { key: "j", repeat: true });
  fireEvent.keyDown(document.body, { key: "j", repeat: true });
  expect(editBox().value).toBe("My correction");

  fireEvent.keyDown(document.body, { key: "j" });
  expect(editBox().value).toBe("Text 1");
});

it("discards on a second press that lands before React re-renders", () => {
  startEdit();
  act(() => {
    window.dispatchEvent(new KeyboardEvent("keydown", { key: "j" }));
    window.dispatchEvent(new KeyboardEvent("keydown", { key: "j" }));
  });
  expect(editBox().value).toBe("Text 1");
});

it("does not advance from a line the operator moved to during a verify", async () => {
  const three = [0, 1, 2].map((index) => ({ ...segments[0], start: index,
    end: index + 1, segmentId: `seg-${index}`, sourceSegmentId: `seg-${index}`,
    text: `Text ${index}` }));
  setup({ segments: three, initialProgress: { verified: 0, total: 3 } });
  fireEvent.keyDown(screen.getByRole("combobox"), { key: "Escape" });
  let respond: (value: Response) => void = () => {};
  vi.mocked(apiFetch).mockReturnValueOnce(new Promise<Response>((r) => { respond = r; }));
  fireEvent.keyDown(document.body, { key: "v" });
  await waitFor(() => expect(apiFetch).toHaveBeenCalledOnce());
  // Move to line 2 and leave the very text line 0 had, then warn once.
  act(() => { player.onSegmentSelect?.(2); });
  fireEvent.change(editBox(), { target: { value: "Text 0" } });
  act(() => { player.onSegmentSelect?.(1); });

  await act(async () => {
    respond({
      json: async () => ({
        verified: true, corrected: false, text: "Text 0", progress: { verified: 1, total: 3 },
      }),
    } as unknown as Response);
  });

  expect(editBox().value).toBe("Text 0");
  expect(screen.getByText(/Line at 2\.00s/)).toBeTruthy();
});

function renderSamples(seekEnabled = true, lines = segments, labelStates = defaultLabelStates) {
  return render(<MediaEditor
    mediaId="media" runId="run" mediaUrl="/audio" segments={lines}
    capability={{ seekEnabled, reasons: [], mediaDuration: 60 }}
    lowConfidenceThreshold={0.5} reviewToken="claim"
    initialProgress={{ verified: 0, total: lines.length }}
    speakers={[{ id: "cass", displayName: "Cass" }, { id: "bob", displayName: "Bob" }, { id: "alice", displayName: "Alice" }]}
    labelStates={labelStates}
  />);
}
function offerSamples() {
  availability.mockResolvedValue({ json: async () => ({ speakerIds: ["cass", "alice", "bob"] }) });
}
async function openSamples(index = 0, name = "Alice") {
  fireEvent.click(screen.getByRole("button", { name: `Speaker ${index}: ${name}` }));
  const summary = await screen.findByText("Compare with a voice from another recording");
  const details = summary.closest("details")!;
  if (!details.open) {
    await act(async () => {
      details.open = true;
      fireEvent(details, new Event("toggle"));
    });
  }
}
function sampleAudio() {
  const audio = document.createElement("audio");
  audio.play = vi.fn().mockResolvedValue(undefined);
  audio.pause = vi.fn();
  vi.stubGlobal("Audio", class { constructor() { return audio; } });
  const revoke = vi.fn();
  vi.stubGlobal("URL", { createObjectURL: vi.fn(() => "blob:sample"), revokeObjectURL: revoke });
  const fetch = vi.fn().mockImplementation(async () => new Response("wav"));
  vi.stubGlobal("fetch", fetch);
  return { audio, fetch, revoke };
}
it("fetches availability only on first open across closing, reopening and different lines", async () => {
  offerSamples();
  renderSamples();
  expect(availability).not.toHaveBeenCalled();
  await openSamples();
  expect(availability).toHaveBeenCalledWith("/media/media/editor/voice-samples", {
    headers: { accept: "application/json" }, cache: "no-store", signal: expect.any(AbortSignal),
  });
  fireEvent.keyDown(document.body, { key: "Escape" });
  await openSamples();
  fireEvent.keyDown(document.body, { key: "Escape" });
  await openSamples(1);
  expect(availability).toHaveBeenCalledOnce();
});
it.each([true, false])("filters and sorts other-recording speakers with seekEnabled=%s while keeping the current speaker", async (seek) => {
  offerSamples();
  const lines = [segments[0], { ...segments[1], speaker: "Bob", label: "VOICE/B" }];
  const states = [...defaultLabelStates, { ...defaultLabelStates[0], label: "VOICE/B", speakerId: "bob", speakerName: "Bob" }];
  renderSamples(seek, lines, states);
  await openSamples();
  expect(screen.getAllByRole("button", { name: /from another recording$/ }).map((button) => button.textContent))
    .toEqual(seek ? ["▸ Alice", "▸ Cass"] : ["▸ Alice", "▸ Bob", "▸ Cass"]);
});
it("sample playback pauses the main player and main play stops the sample without changing a dirty edit", async () => {
  offerSamples();
  const { audio, fetch } = sampleAudio();
  renderSamples();
  fireEvent.change(editBox(), { target: { value: "My unsaved correction" } });
  const cursor = player.cursorIndex;
  await openSamples(1);
  fireEvent.click(screen.getByRole("button", { name: "Hear Alice from another recording" }));
  await waitFor(() => expect(audio.play).toHaveBeenCalledOnce());
  expect(fetch).toHaveBeenCalledWith("/media/media/editor/voice-sample/alice", expect.objectContaining({ cache: "no-store" }));
  expect(player.pausePlayback).toHaveBeenCalledOnce();
  expect(player.cursorIndex).toBe(cursor);
  expect(editBox().value).toBe("My unsaved correction");
  expect(screen.queryByText(UNSAVED_WARNING)).toBeNull();
  expect(apiFetch).not.toHaveBeenCalled();
  act(() => { player.onMainPlay?.(); });
  expect(audio.pause).toHaveBeenCalledOnce();
});
it.each([
  [404, "no_voice_sample", "No confirmed line of Alice from another recording is available."],
  [410, "voice_sample_gone", "The recordings with Alice's confirmed lines can't be played anymore."],
  [404, "not found", "Couldn't play Alice's voice. Try again."],
  [500, "error", "Couldn't play Alice's voice. Try again."],
  [200, "play rejection", "Couldn't play Alice's voice. Try again."],
])("shows a visible voice notice for %s %s", async (status, detail, notice) => {
  offerSamples();
  const { audio, fetch } = sampleAudio();
  fetch.mockResolvedValue(new Response(JSON.stringify({ detail }), { status }));
  if (status === 200) vi.mocked(audio.play).mockRejectedValue(new DOMException("blocked", "NotAllowedError"));
  renderSamples();
  await openSamples();
  fireEvent.click(screen.getByRole("button", { name: "Hear Alice from another recording" }));
  fireEvent.keyDown(document.body, { key: "Escape" });
  const message = await screen.findByText(notice);
  expect(message.getAttribute("role")).toBe("status");
  expect(message.className).toBe("text-sm");
  expect(message.closest(".me-segment-actions")).not.toBeNull();
  expect(screen.getAllByText(notice)).toHaveLength(1);
  act(() => { player.onSegmentSelect?.(1); });
  expect(screen.queryByText(notice)).toBeNull();
});
it("unmount revokes the sample URL and aborts a pending sample fetch", async () => {
  offerSamples();
  const { audio, fetch, revoke } = sampleAudio();
  const { unmount } = renderSamples();
  await openSamples();
  const button = screen.getByRole("button", { name: "Hear Alice from another recording" });
  fireEvent.click(button);
  await waitFor(() => expect(audio.play).toHaveBeenCalledOnce());
  let resolve!: (value: Response) => void;
  fetch.mockImplementation(() => new Promise<Response>((done) => { resolve = done; }));
  fireEvent.click(button);
  const signal = fetch.mock.calls[1][1].signal as AbortSignal;
  unmount();
  expect(signal.aborted).toBe(true);
  expect(revoke).toHaveBeenCalledWith("blob:sample");
  expect(audio.hasAttribute("src")).toBe(false);
  await act(async () => { resolve(new Response("late")); });
  expect(audio.play).toHaveBeenCalledOnce();
});
it("keeps one availability request in flight and aborts it on unmount", async () => {
  let resolve!: (value: Response) => void;
  availability.mockImplementation(() => new Promise<Response>((done) => { resolve = done; }));
  const { unmount } = renderSamples();
  fireEvent.click(screen.getByRole("button", { name: "Speaker 0: Alice" }));
  fireEvent.keyDown(document.body, { key: "Escape" });
  fireEvent.click(screen.getByRole("button", { name: "Speaker 1: Alice" }));
  expect(availability).toHaveBeenCalledOnce();
  const signal = availability.mock.calls[0][1].signal as AbortSignal;
  unmount();
  expect(signal.aborted).toBe(true);
  await act(async () => { resolve(new Response(JSON.stringify({ speakerIds: ["alice"] }))); });
});
it("retries failed availability on a later popover open", async () => {
  availability.mockRejectedValueOnce(new Error("offline"));
  renderSamples();
  fireEvent.click(screen.getByRole("button", { name: "Speaker 0: Alice" }));
  await act(async () => {});
  expect(screen.queryByText("Compare with a voice from another recording")).toBeNull();
  offerSamples();
  fireEvent.keyDown(document.body, { key: "Escape" });
  await openSamples();
  expect(availability).toHaveBeenCalledTimes(2);
});
it("keeps the voice notice when an unsaved edit is overtaken and clears it for a new sample", async () => {
  offerSamples();
  const { fetch } = sampleAudio();
  fetch.mockResolvedValueOnce(new Response('{"detail":"no_voice_sample"}', { status: 404 }));
  renderSamples();
  fireEvent.change(editBox(), { target: { value: "My correction" } });
  await openSamples();
  const button = screen.getByRole("button", { name: "Hear Alice from another recording" });
  fireEvent.click(button);
  const notice = "No confirmed line of Alice from another recording is available.";
  await screen.findByText(notice);
  adopt({ segments: serverEdited });
  expect(screen.getByText(notice)).toBeTruthy();
  expect(screen.getByText(/This line changed while you were editing/)).toBeTruthy();
  expect(editBox().value).toBe("My correction");
  await act(async () => { fireEvent.click(button); });
  expect(screen.queryByText(notice)).toBeNull();
});
it("shows exactly one voice notice above the player when the sticky actions disappear", async () => {
  offerSamples();
  const { fetch } = sampleAudio();
  renderSamples();
  await openSamples();
  fetch.mockResolvedValueOnce(new Response("", { status: 410 }));
  fireEvent.click(screen.getByRole("button", { name: "Hear Alice from another recording" }));
  const notice = "The recordings with Alice's confirmed lines can't be played anymore.";
  await screen.findByText(notice);
  fireEvent.keyDown(document.body, { key: "Escape" });
  await loseClaimOn({ key: "v" }, document.body);
  const message = screen.getByText(notice);
  expect(screen.getAllByText(notice)).toHaveLength(1);
  expect(message.closest(".me-segment-actions")).toBeNull();
  expect(message.nextElementSibling?.textContent).toContain("Speaker 0: Alice");
});
it("closing the popover leaves the playing sample alone", async () => {
  offerSamples();
  const { audio } = sampleAudio();
  renderSamples();
  await openSamples();
  fireEvent.click(screen.getByRole("button", { name: "Hear Alice from another recording" }));
  await waitFor(() => expect(audio.play).toHaveBeenCalledOnce());
  fireEvent.keyDown(document.body, { key: "Escape" });
  expect(audio.pause).not.toHaveBeenCalled();
});

function stubPointer(coarse: boolean) {
  vi.stubGlobal("matchMedia", (query: string) => ({
    matches: coarse && query === "(pointer: coarse)",
    media: query,
    addEventListener: () => {},
    removeEventListener: () => {},
  }));
}

it("hides keyboard-shortcut chips on a touch device (audit P5)", () => {
  stubPointer(true);
  setup();
  const actions = document.querySelector(".me-segment-actions");
  expect(actions).not.toBeNull();
  expect(screen.getByRole("button", { name: /^Verify & next$/ })).toBeTruthy();
  expect(document.querySelectorAll(".me-toolbar kbd, .me-segment-actions kbd")).toHaveLength(0);
  expect(actions!.textContent).not.toContain("(1–9)");
});

it("keeps the chips with a mouse or trackpad", () => {
  stubPointer(false);
  setup();
  expect(screen.getByRole("button", { name: /^Verify & next v$/ })).toBeTruthy();
  expect(document.querySelectorAll(".me-toolbar kbd").length).toBeGreaterThan(0);
});

it("names the walk toggle in plain words and says what it does", () => {
  setup();
  // One fixed accessible name; aria-pressed carries the state, the visible
  // text says it for sighted users.
  const toggle = screen.getByRole("button", { name: "Auto-advance" });
  expect(toggle.getAttribute("aria-pressed")).toBe("true");
  expect(toggle.textContent).toMatch(/^Auto-advance: on/);
  expect(toggle.getAttribute("title")).toMatch(/verifying a line moves you to the next unchecked line/);
  fireEvent.click(toggle);
  expect(toggle.getAttribute("aria-pressed")).toBe("false");
  expect(toggle.textContent).toMatch(/^Auto-advance: off/);
  expect(screen.queryByText(/walk mode/i)).toBeNull();
});

it("shows this recording's speaker name without the raw diarization label", () => {
  setup();
  const heading = document.querySelector(".me-segment-heading");
  expect(heading?.textContent).toContain("Alice");
  expect(heading?.textContent).not.toContain("VOICE/A");
});

it("groups picker choices and leaves out other recordings' placeholders (audit P3)", () => {
  setup({
    speakers: [
      { id: "alice", displayName: "Alice" },
      { id: "bob", displayName: "Bob" },
      { id: "v9", displayName: "Voice 9", placeholder: true },
    ],
  });
  const expected = [
    { heading: "In this recording", speakers: [{ id: "alice", displayName: "Alice" }] },
    { heading: "Named people", speakers: [{ id: "bob", displayName: "Bob" }] },
  ];
  expect(player.reassignGroups).toEqual(expected);
  expect(rail.props?.speakerGroups).toEqual(expected);
});

it("keeps the picker groups' identity across a verify, so rows do not all re-render", async () => {
  setup();
  fireEvent.keyDown(screen.getByRole("combobox"), { key: "Escape" });
  const before = player.reassignGroups;
  vi.mocked(apiFetch).mockResolvedValueOnce({
    json: async () => ({
      verified: true, corrected: false, text: "Text 1", progress: { verified: 1, total: 2 },
    }),
  } as unknown as Response);
  fireEvent.keyDown(document.body, { key: "v" });
  await waitFor(() => expect(apiFetch).toHaveBeenCalledOnce());
  await act(async () => {});
  // The verify did land: the segments changed identity underneath.
  expect(screen.getAllByText((_, el) => el?.textContent === "1 of 2 lines verified · 1 left").length).toBeGreaterThan(0);
  expect(player.reassignGroups).toBe(before);
});

it("keeps the piece-naming handler's identity across renders (review L5)", async () => {
  setup();
  fireEvent.keyDown(screen.getByRole("combobox"), { key: "Escape" });
  const before = player.onNameVoiceForPiece;
  expect(before).toBeTypeOf("function");
  vi.mocked(apiFetch).mockResolvedValueOnce({
    json: async () => ({
      verified: true, corrected: false, text: "Text 1", progress: { verified: 1, total: 2 },
    }),
  } as unknown as Response);
  fireEvent.keyDown(document.body, { key: "v" });
  await waitFor(() => expect(apiFetch).toHaveBeenCalledOnce());
  await act(async () => {});
  expect(player.onNameVoiceForPiece).toBe(before);
});

it("asks before naming a saved voice, then sends the confirmed plan", async () => {
  const plan = {
    runId: "run", label: null, name: "Dana", action: "name", speakerId: "alice",
    oldName: "Voice 3", placeholder: true, needsConfirmation: true,
    otherRecordings: [{ runId: "r2", title: "standup.wav", href: "/media/m2" }],
    assetRecordings: 1, fingerprint: "fp-9", undoSeconds: 3600,
  };
  vi.mocked(apiFetch)
    .mockResolvedValueOnce({ json: async () => plan } as Response)
    .mockResolvedValueOnce({
      json: async () => ({
        labels: [{ ...defaultLabelStates[0], displayName: "Dana", speakerName: "Dana" }],
        segments, progress: { verified: 0, total: 2 },
        speakers: [{ id: "alice", displayName: "Dana", placeholder: false }],
        undo: {
          kind: "name", action: "name", placeholder: true, eventId: "ev-9",
          expiresAt: "2099-01-01T00:00:00Z", speakerId: "alice", speakerName: "Dana",
          oldName: "Voice 3", shownName: null, otherRecordings: 1,
        },
      }),
    } as Response);
  setup({
    speakers: [{ id: "alice", displayName: "Alice", placeholder: true }],
    labelStates: [{ ...defaultLabelStates[0], resolution: "auto_enroll" }],
  });
  fireEvent.click(screen.getByRole("button", { name: /Rename/ }));
  fireEvent.change(screen.getByLabelText("Rename “Alice”"), { target: { value: "Dana" } });
  fireEvent.click(screen.getByRole("button", { name: "Save" }));
  const confirm = await screen.findByRole("button", { name: "Name it Dana everywhere" });
  expect(screen.getByText("standup.wav")).toBeTruthy();
  expect(screen.getByText(/marked out of date/)).toBeTruthy();
  fireEvent.click(confirm);
  // The announcement reads as naming (#935), as the toast does.
  expect((await screen.findAllByText("Named Voice 3: Dana here and in 1 other recording.")).length)
    .toBeGreaterThan(0);
  expect(screen.queryByText("Renamed speaker to Dana.")).toBeNull();
  const second = new URLSearchParams(String(vi.mocked(apiFetch).mock.calls[1][1]?.body));
  expect(second.get("expected")).toBe("fp-9");
  expect(rail.props?.labelStates?.[0]).toMatchObject({ displayName: "Dana", speakerName: "Dana" });
  expect(rail.props?.speakers).toEqual([{ id: "alice", displayName: "Dana", placeholder: false }]);
});

describe("a voice with no line of its own (audit B3)", () => {
  const turns = [
    { start: 0, end: 0.6, label: "VOICE/B", paletteIndex: 1, overlap: false },
    { start: 0, end: 2, label: "VOICE/A", paletteIndex: 0, overlap: false },
  ];

  it("tells the rail where the voice talks and plays its turn", () => {
    setup({ turns });
    const silent = rail.props?.silentVoices?.get("VOICE/B");
    expect(silent).toMatchObject({ start: 0, end: 0.6, hostIndex: 0, hostSpeaker: "Alice", hostSplittable: true });
    expect(rail.props?.silentVoices?.has("VOICE/A")).toBe(false);
    expect(rail.props?.hearableLabels?.has("VOICE/B")).toBe(true);
    act(() => rail.props?.onHearVoice?.("VOICE/B"));
    expect(player.playRange).toHaveBeenCalledWith(0, 0.6);
  });

  it("opens split mode on the host line with the boundary word marked", async () => {
    setup({ turns });
    apiFetch.mockResolvedValueOnce({
      json: async () => ({
        splittable: true, reason: null,
        words: [{ start: 0, end: 0.3, word: "Text" }, { start: 0.7, end: 1, word: " 0" }],
      }),
    } as unknown as Response);
    act(() => rail.props?.onSplitVoiceLine?.("VOICE/B"));
    expect(screen.getByRole("button", { name: "Exit split mode" }).getAttribute("aria-pressed")).toBe("true");
    // The line is brought on screen, not just given the cursor.
    expect(player.revealSegment).toHaveBeenCalledWith(0);
    await waitFor(() => expect(player.splitFocus).toMatchObject({
      segmentIndex: 0, sourceSegmentId: "seg-0", suggestedIndex: 1,
    }));
    expect(apiFetch.mock.calls.some(([url]) => url === "/review/run/segments/seg-0/words")).toBe(true);
  });
});

describe("a line whose words were edited (#872)", () => {
  const turns = [
    { start: 0, end: 0.6, label: "VOICE/B", paletteIndex: 1, overlap: false },
    { start: 0, end: 2, label: "VOICE/A", paletteIndex: 0, overlap: false },
  ];
  const edited = [{ ...segments[0], text: "Text zero", corrected: true, verified: true }, segments[1]];
  const blocked = {
    splittable: false, blockedBy: "edited", words: [],
    reason: "You changed the words in this line. Split cuts the line at the words as they were first heard, so undo your edit before you split it.",
  };

  it("offers to undo the edit, then opens the words to split", async () => {
    setup({ turns, segments: edited });
    apiFetch
      .mockResolvedValueOnce({ json: async () => blocked } as unknown as Response)
      .mockResolvedValueOnce({
        json: async () => ({
          segmentId: "seg-0", verified: false, corrected: false, text: "Text 0",
          progress: { verified: 0, total: 2 },
        }),
      } as unknown as Response)
      .mockResolvedValueOnce({
        json: async () => ({
          splittable: true, reason: null, blockedBy: null,
          words: [{ start: 0, end: 0.3, word: "Text" }, { start: 0.7, end: 1, word: " 0" }],
        }),
      } as unknown as Response);
    act(() => rail.props?.onSplitVoiceLine?.("VOICE/B"));
    expect(await screen.findByText(blocked.reason)).toBeTruthy();
    expect(screen.getByText(
      "Undoing it puts back the words as first heard. Your changes to this line are lost, and its check mark goes, so check it again after you split.",
    )).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Undo my edit so I can split" }));
    await waitFor(() => expect(player.splitFocus).toMatchObject({
      segmentIndex: 0, sourceSegmentId: "seg-0", suggestedIndex: 1,
    }));
    // The button is gone; focus lands on the split status, not the page (review M3).
    expect(document.activeElement?.textContent).toBe("Split mode is on. Click a word to cut the line before it.");
    const calls = vi.mocked(apiFetch).mock.calls;
    const write = calls.findIndex(([url]) => url === "/review/run/segments/seg-0/text");
    expect(write).toBeGreaterThanOrEqual(0);
    expect(body(write).get("text")).toBe("");
    expect((screen.getByLabelText("Corrected transcript text for this line") as HTMLTextAreaElement).value).toBe("Text 0");
  });

  it("says a clean-up mark can go when the edited line has one (review L3)", async () => {
    wordMarks.mockResolvedValue({ json: async () => ({
      runId: "run", version: "1.m", stale: [], exportTurns: {}, fillerListDefault: true, detectionError: null,
      emissions: [{
        segmentId: "seg-0", wordStart: null, wordEnd: null, markable: true, reason: null,
        units: [{ start: 0, end: 4, from: 0, to: 4, removed: "omit", protected: false, mark: "omit" }],
      }],
    }) });
    setup({ turns, segments: edited });
    apiFetch.mockResolvedValueOnce({ json: async () => blocked } as unknown as Response);
    act(() => rail.props?.onSplitVoiceLine?.("VOICE/B"));
    expect(await screen.findByText(/A clean-up mark on a word that changes back is cleared too\./)).toBeTruthy();
  });

  it("leaves focus on the button when the undo wrote nothing (delta L2)", async () => {
    setup({ turns, segments: edited });
    apiFetch
      .mockResolvedValueOnce({ json: async () => blocked } as unknown as Response)
      .mockRejectedValueOnce(new ApiError(500, "the server could not save"));
    act(() => rail.props?.onSplitVoiceLine?.("VOICE/B"));
    const undo = await screen.findByRole("button", { name: "Undo my edit so I can split" });
    undo.focus();
    fireEvent.click(undo);
    expect(await screen.findByText(/could not save/)).toBeTruthy();
    expect(document.activeElement).toBe(screen.getByRole("button", { name: "Undo my edit so I can split" }));
  });

  it("does not offer the undo when something else blocks the split", async () => {
    setup({ turns, segments: edited });
    apiFetch.mockResolvedValueOnce({
      json: async () => ({ splittable: false, blockedBy: null, words: [], reason: "no aligned word timings" }),
    } as unknown as Response);
    act(() => rail.props?.onSplitVoiceLine?.("VOICE/B"));
    expect(await screen.findByText("no aligned word timings")).toBeTruthy();
    expect(screen.queryByRole("button", { name: "Undo my edit so I can split" })).toBeNull();
  });
});

describe("split lines (#833)", () => {
  const pieces = [
    {
      ...segments[0], text: "Hello there", wordStart: 0, wordEnd: 2,
      lineSpeaker: "Alice", splitRevision: "rev-1", piecesToken: "ptok-1",
    },
    {
      ...segments[0], start: 0.5, text: "big world", reviewTarget: false,
      wordStart: 2, wordEnd: 4, lineSpeaker: "Alice", splitRevision: "rev-1", piecesToken: "ptok-1",
    },
    segments[1],
  ] satisfies Segment[];
  const joined = [{ ...segments[0], text: "Hello there big world" }, segments[1]];

  function renderSplit(lines: Segment[] = pieces) {
    render(<MediaEditor
      mediaId="media" runId="run" mediaUrl="/audio"
      segments={lines}
      capability={{ seekEnabled: true, reasons: [], mediaDuration: 2 }}
      lowConfidenceThreshold={0.5}
      reviewToken="claim"
      claimCsrf="claim-csrf"
      initialProgress={{ verified: 0, total: 2 }}
      speakers={[{ id: "alice", displayName: "Alice" }, { id: "bob", displayName: "Bob" }]}
      labelStates={defaultLabelStates}
    />);
  }

  function respond(json: unknown) {
    vi.mocked(apiFetch).mockResolvedValueOnce({ json: async () => json } as unknown as Response);
  }

  describe("giving a piece to an unnamed voice (#872)", () => {
    // The server's refusal for a voice with no usable speech (review M2).
    const TOO_LITTLE =
      "This voice has too little clear speech to save as a new person. Choose someone already named instead.";
    const voiceB = {
      ...defaultLabelStates[0], label: "VOICE/B", displayName: "Voice 2",
      resolution: "unresolved", speakerId: null, speakerName: null,
    };
    function renderWithVoice() {
      render(<MediaEditor
        mediaId="media" runId="run" mediaUrl="/audio" segments={pieces}
        capability={{ seekEnabled: true, reasons: [], mediaDuration: 2 }}
        lowConfidenceThreshold={0.5} reviewToken="claim" claimCsrf="claim-csrf"
        initialProgress={{ verified: 0, total: 2 }}
        speakers={[{ id: "alice", displayName: "Alice" }]}
        labelStates={[...defaultLabelStates, voiceB]}
      />);
    }

    it("lists the unnamed voice under In this recording in the piece's menu", () => {
      renderWithVoice();
      expect(player.reassignGroups?.[0]).toEqual({ heading: "In this recording", speakers: [
        { id: "alice", displayName: "Alice" },
        { id: "voice:VOICE/B", displayName: "Voice 2 (no name yet)" },
      ] });
    });

    it("names the voice through the shared path, then gives it the piece", async () => {
      renderWithVoice();
      const named = { ...voiceB, displayName: "Bob", resolution: "human_assign", speakerId: "bob", speakerName: "Bob" };
      vi.mocked(apiFetch)
        .mockResolvedValueOnce(planResponse({ label: "VOICE/B", name: "Bob" }))
        .mockResolvedValueOnce({
          json: async () => ({
            labels: [defaultLabelStates[0], named], segments: pieces,
            progress: { verified: 0, total: 2 },
            speakers: [{ id: "alice", displayName: "Alice" }, { id: "bob", displayName: "Bob" }],
            undo: { kind: "enroll", decisionId: "d-1", expiresAt: new Date(Date.now() + 60_000).toISOString(), speakerName: "Bob" },
          }),
        } as unknown as Response);
      respond({
        segments: [pieces[0], { ...pieces[1], speaker: "Bob", wordRangeSpeakerId: "bob" }, pieces[2]],
        progress: { verified: 0, total: 2 },
        undo: { kind: "relabel", decisionId: "d-2", expiresAt: new Date(Date.now() + 60_000).toISOString() },
      });
      let ok: boolean | undefined;
      await act(async () => {
        ok = await player.onNameVoiceForPiece?.(pieces[1], "VOICE/B", "Bob");
      });
      expect(ok).toBe(true);
      const urls = vi.mocked(apiFetch).mock.calls.map(([url]) => String(url));
      expect(urls).toEqual([
        "/review/run/labels/VOICE%2FB/name-plan?token=claim&display_name=Bob&rematch_seen=0",
        "/review/run/labels/VOICE%2FB/name",
        "/review/run/segments/seg-0/relabel",
      ]);
      const relabel = body(2);
      expect(relabel.get("action")).toBe("assign");
      expect(relabel.get("speaker_id")).toBe("bob");
      expect([relabel.get("start_word_index"), relabel.get("end_word_index")]).toEqual(["2", "4"]);
      expect(await screen.findByText(
        "Undo puts back the piece's earlier speaker; Voice 2 keeps the name Bob.",
      )).toBeTruthy();
      // The undo left showing is the piece's, not the naming's (review L4),
      // and it says only the piece changed (#893), once.
      expect(screen.getByText("This piece now reads Bob.")).toBeTruthy();
      expect(screen.queryByText("Line speaker changed.")).toBeNull();
      expect(document.body.textContent?.match(/now reads Bob|now has this piece/g)).toHaveLength(1);
      expect(screen.queryByText("Named this voice.")).toBeNull();
    });

    function namedResult(speakerId: string | null) {
      return {
        json: async () => ({
          labels: [defaultLabelStates[0], {
            ...voiceB, displayName: "Bob", resolution: "human_assign", speakerId, speakerName: "Bob",
          }],
          segments: pieces, progress: { verified: 0, total: 2 },
          speakers: [{ id: "alice", displayName: "Alice" }, { id: "bob", displayName: "Bob" }],
        }),
      } as unknown as Response;
    }

    it("closes the name box once named, even when the piece write then fails (review L4)", async () => {
      renderWithVoice();
      vi.mocked(apiFetch)
        .mockResolvedValueOnce(planResponse({ label: "VOICE/B", name: "Bob" }))
        .mockResolvedValueOnce(namedResult("bob"))
        .mockRejectedValueOnce(new ApiError(409, "that word range does not match a current split"));
      let ok: boolean | undefined;
      await act(async () => {
        ok = await player.onNameVoiceForPiece?.(pieces[1], "VOICE/B", "Bob");
      });
      expect(ok).toBe(true);
      expect(await screen.findByText(/that word range does not match/)).toBeTruthy();
      expect(screen.queryByText(/now has this piece/)).toBeNull();
    });

    it("says how to finish when the named voice has no speaker id (review L4)", async () => {
      renderWithVoice();
      vi.mocked(apiFetch)
        .mockResolvedValueOnce(planResponse({ label: "VOICE/B", name: "Bob" }))
        .mockResolvedValueOnce(namedResult(null));
      let ok: boolean | undefined;
      await act(async () => {
        ok = await player.onNameVoiceForPiece?.(pieces[1], "VOICE/B", "Bob");
      });
      expect(ok).toBe(true);
      expect(await screen.findByText(
        "Voice 2 was named, but this piece could not be given to it. Choose Bob in the piece's menu.",
      )).toBeTruthy();
      expect(vi.mocked(apiFetch).mock.calls.some(([url]) => String(url).endsWith("/relabel"))).toBe(false);
    });

    it("closes the name box when the name is taken, so the list can offer that person (review L2)", async () => {
      renderWithVoice();
      vi.mocked(apiFetch)
        .mockResolvedValueOnce(planResponse({ label: "VOICE/B", name: "Alice" }))
        .mockRejectedValueOnce(new ApiError(400, "Alice is already in your roster; choose Alice in the list instead.", null, {
          nameTaken: { speakerId: "alice", name: "Alice" },
        }));
      let ok: boolean | undefined;
      await act(async () => {
        ok = await player.onNameVoiceForPiece?.(pieces[1], "VOICE/B", "Alice");
      });
      expect(ok).toBe(true);
      expect(await screen.findByText(/choose Alice in the list instead/)).toBeTruthy();
    });

    it("gives no piece when naming fails, and says why", async () => {
      renderWithVoice();
      vi.mocked(apiFetch)
        .mockResolvedValueOnce(planResponse({ label: "VOICE/B", name: "Bob" }))
        .mockRejectedValueOnce(new ApiError(400, TOO_LITTLE));
      let ok: boolean | undefined;
      await act(async () => {
        ok = await player.onNameVoiceForPiece?.(pieces[1], "VOICE/B", "Bob");
      });
      expect(ok).toBe(false);
      expect(vi.mocked(apiFetch).mock.calls.some(([url]) => String(url).endsWith("/relabel"))).toBe(false);
      expect(await screen.findByText(TOO_LITTLE)).toBeTruthy();
    });
  });

  it("keeps a piece's words read-only and says how to change them", () => {
    renderSplit();
    expect(editBox().disabled).toBe(true);
    expect(screen.getByRole("note").textContent).toContain(
      "To change its words, join it back into one line, edit it, then split it again.",
    );
    expect(screen.getByRole("button", { name: "Join back into one line" })).toBeTruthy();
  });

  it("moves to the next piece instead of verifying an earlier one", async () => {
    renderSplit();
    expect(player.cursorIndex).toBe(0);
    expect(screen.getByRole("note").textContent).toContain("verify the line from its last piece");
    fireEvent.click(screen.getByRole("button", { name: /^Next piece/ }));
    await waitFor(() => expect(player.cursorIndex).toBe(1));
    fireEvent.keyDown(document.body, { key: "v" });
    await waitFor(() => expect(apiFetch).toHaveBeenCalledOnce());
    expect(vi.mocked(apiFetch).mock.calls[0][0]).toBe("/review/run/segments/seg-0/verify");
  });

  it("never posts a verify from the verify key on an earlier piece", async () => {
    renderSplit();
    fireEvent.keyDown(document.body, { key: "v" });
    await waitFor(() => expect(player.cursorIndex).toBe(1));
    expect(apiFetch).not.toHaveBeenCalled();
  });

  it("offers Verify for the whole line on its last piece", async () => {
    renderSplit();
    act(() => { player.onSegmentSelect?.(1); });
    const verify = await screen.findByRole("button", { name: /^Verify this line \(all pieces\)/ });
    expect(screen.getByRole("note").textContent).not.toContain("last piece");
    respond({
      segmentId: "seg-0", verified: true, corrected: false, text: "",
      progress: { verified: 1, total: 2 },
    });
    fireEvent.click(verify);
    await waitFor(() => expect(apiFetch).toHaveBeenCalledOnce());
    expect(vi.mocked(apiFetch).mock.calls[0][0]).toBe("/review/run/segments/seg-0/verify");
    // One line verified, counted once although it has two pieces.
    await waitFor(() =>
      expect(document.querySelector(".progress-wrap")?.textContent).toContain("1 of 2"),
    );
  });

  it("verifies with the line's pieces token and joins with the fresh one (slice 3)", async () => {
    renderSplit([pieces[0], { ...pieces[1], corrected: true }, pieces[2]]);
    act(() => { player.onSegmentSelect?.(1); });
    const verify = await screen.findByRole("button", { name: /^Verify this line \(all pieces\)/ });
    respond({
      segmentId: "seg-0", verified: true, corrected: false, text: "", piecesToken: "ptok-2",
      progress: { verified: 1, total: 2 },
    });
    fireEvent.click(verify);
    await waitFor(() => expect(apiFetch).toHaveBeenCalledOnce());
    expect(body(0).get("pieces_token")).toBe("ptok-1");
    // The line's answer doesn't clear the piece's own edited flag.
    await waitFor(() => expect(player.segments?.[1]?.corrected).toBe(true));
    expect(player.segments?.[0]?.corrected).toBe(false);
    // The walk moves on to the next line; go back to the split one.
    await waitFor(() => expect(player.cursorIndex).toBe(2));
    act(() => { player.onSegmentSelect?.(1); });
    respond({
      segments: joined, progress: { verified: 0, total: 2 }, labels: defaultLabelStates,
      joined: true,
    });
    fireEvent.click(await screen.findByRole("button", { name: "Join back into one line" }));
    await waitFor(() => expect(apiFetch).toHaveBeenCalledTimes(2));
    expect(vi.mocked(apiFetch).mock.calls[1][0]).toBe("/review/run/undo/split");
    expect(body(1).get("pieces_token")).toBe("ptok-2");
  });

  it("joins the line back with its revision and keeps the cursor on it", async () => {
    renderSplit();
    act(() => { player.onSegmentSelect?.(1); });
    respond({
      segments: joined, progress: { verified: 0, total: 2 }, labels: defaultLabelStates,
      joined: true,
    });
    fireEvent.click(screen.getByRole("button", { name: "Join back into one line" }));
    await waitFor(() => expect(apiFetch).toHaveBeenCalledOnce());
    expect(vi.mocked(apiFetch).mock.calls[0][0]).toBe("/review/run/undo/split");
    const sent = body();
    expect(sent.get("segment_id")).toBe("seg-0");
    expect(sent.get("revision")).toBe("rev-1");
    // A two-part line joins its only cut: the same key as the split's toast.
    expect(sent.get("word_index")).toBe("2");
    expect(sent.get("nonce")).toBe("join:rev-1:2");
    expect(sent.get("csrf_token")).toBe("claim-csrf");
    expect(await screen.findByText("Joined back into one line.")).toBeTruthy();
    expect(player.cursorIndex).toBe(0);
    expect(editBox().disabled).toBe(false);
  });

  it("says a recovering Join all can't be undone (slice 3)", async () => {
    renderSplit();
    act(() => { player.onSegmentSelect?.(1); });
    respond({
      segments: joined, progress: { verified: 0, total: 2 }, labels: defaultLabelStates,
      joined: true, recovered: true,
    });
    fireEvent.click(screen.getByRole("button", { name: "Join back into one line" }));
    expect(await screen.findByText(
      "Joined back into one line with your edits. This join can't be undone.",
    )).toBeTruthy();
    expect(screen.queryByRole("button", { name: "Undo" })).toBeNull();
  });

  it("shows a piece's own verified badge, not the line's (slice 3)", () => {
    renderSplit([{ ...pieces[0], verified: false, pieceVerified: true }, pieces[1], pieces[2]]);
    expect(screen.getByText("verified", { selector: ".spk-badge" })).toBeTruthy();
  });

  it("shows why a stale join was refused and reloads the line", async () => {
    renderSplit();
    vi.mocked(apiFetch).mockRejectedValueOnce(
      new ApiError(409, "This line changed since you opened it. Reload, then join it again."),
    );
    respond({ segments: pieces, progress: { verified: 0, total: 2 }, labels: defaultLabelStates });
    fireEvent.click(screen.getByRole("button", { name: "Join back into one line" }));
    expect(await screen.findByText(/This line changed since you opened it/)).toBeTruthy();
    await waitFor(() => expect(apiFetch).toHaveBeenCalledTimes(2));
    expect(vi.mocked(apiFetch).mock.calls[1][0]).toBe("/review/run/labels");
  });

  describe("a line of three parts (voice cuts, slice 2)", () => {
    const three = [
      {
        ...segments[0], text: "Hello", wordStart: 0, wordEnd: 1,
        lineSpeaker: "Alice", splitRevision: "rev-3", piecesToken: "ptok-3",
      },
      {
        ...segments[0], segmentId: "seg-0:1", start: 0.3, text: "there", reviewTarget: false,
        wordStart: 1, wordEnd: 2, lineSpeaker: "Alice", splitRevision: "rev-3", piecesToken: "ptok-3",
      },
      {
        ...segments[0], segmentId: "seg-0:2", start: 0.5, text: "big world", reviewTarget: false,
        wordStart: 2, wordEnd: 4, lineSpeaker: "Alice", splitRevision: "rev-3", piecesToken: "ptok-3",
      },
      segments[1],
    ] satisfies Segment[];
    const merged = [
      three[0],
      { ...three[1], text: "there big world", wordEnd: 4, splitRevision: "rev-4", piecesToken: "ptok-4" },
      segments[1],
    ];

    it("offers Join with the line above on a later part, and Join all pieces", async () => {
      renderSplit(three);
      expect(screen.queryByRole("button", { name: "Join with the line above" })).toBeNull();
      expect(screen.queryByRole("button", { name: "Join back into one line" })).toBeNull();
      expect(screen.getByRole("button", { name: "Join all pieces" })).toBeTruthy();
      act(() => { player.onSegmentSelect?.(1); });
      expect(await screen.findByRole("button", { name: "Join with the line above" })).toBeTruthy();
    });

    it("joins one boundary and keeps the cursor on the joined part", async () => {
      renderSplit(three);
      act(() => { player.onSegmentSelect?.(2); });
      respond({
        segments: merged, progress: { verified: 0, total: 2 }, labels: defaultLabelStates,
        joined: true,
      });
      fireEvent.click(await screen.findByRole("button", { name: "Join with the line above" }));
      await waitFor(() => expect(apiFetch).toHaveBeenCalledOnce());
      expect(vi.mocked(apiFetch).mock.calls[0][0]).toBe("/review/run/undo/split");
      const sent = body();
      expect(sent.get("segment_id")).toBe("seg-0");
      expect(sent.get("word_index")).toBe("2");
      expect(sent.get("revision")).toBe("rev-3");
      expect(sent.get("nonce")).toBe("join:rev-3:2");
      expect(await screen.findByText("Joined with the line above.")).toBeTruthy();
      await waitFor(() => expect(player.cursorIndex).toBe(1));
    });

    it("reports a partial join's speaker change with the parts' own voices", async () => {
      const bobPart = { ...three[1], speaker: "Bob" };
      renderSplit([three[0], bobPart, three[2], segments[1]]);
      act(() => { player.onSegmentSelect?.(2); });
      const expiresAt = new Date(Date.now() + 300_000).toISOString();
      respond({
        segments: merged, progress: { verified: 0, total: 2 }, labels: defaultLabelStates,
        joined: true,
        undo: {
          kind: "join", segmentId: "seg-0", joinKey: "join:rev-3:2", revision: "jrev-3",
          restoreVerified: false, expiresAt,
          speakerChange: { kept: "Alice", moved: ["Bob"], pieces: 1 },
        },
      });
      fireEvent.click(await screen.findByRole("button", { name: "Join with the line above" }));
      expect(
        await screen.findByText("Joined the two pieces. It keeps Alice; Bob's piece now reads as Alice."),
      ).toBeTruthy();
    });

    it("takes a join's speaker change from the server, not the names on screen", async () => {
      // The screen still shows Bob (another tab renamed the voice since), but
      // the server says the join moved no word to another speaker.
      const bobPart = { ...three[1], speaker: "Bob" };
      renderSplit([three[0], bobPart, three[2], segments[1]]);
      act(() => { player.onSegmentSelect?.(2); });
      const expiresAt = new Date(Date.now() + 300_000).toISOString();
      respond({
        segments: merged, progress: { verified: 0, total: 2 }, labels: defaultLabelStates,
        joined: true,
        undo: {
          kind: "join", segmentId: "seg-0", joinKey: "join:rev-3:2", revision: "jrev-3",
          restoreVerified: false, expiresAt, speakerChange: null,
        },
      });
      fireEvent.click(await screen.findByRole("button", { name: "Join with the line above" }));
      expect(await screen.findByText("Joined the two pieces.")).toBeTruthy();
    });

    it("asks before joining all parts, then joins the whole line", async () => {
      renderSplit(three);
      fireEvent.click(screen.getByRole("button", { name: "Join all pieces" }));
      expect(apiFetch).not.toHaveBeenCalled();
      expect(screen.getByText("Join all 3 pieces back into one line?")).toBeTruthy();
      fireEvent.click(screen.getByRole("button", { name: "Cancel" }));
      expect(screen.queryByText("Join all 3 pieces back into one line?")).toBeNull();
      fireEvent.click(screen.getByRole("button", { name: "Join all pieces" }));
      respond({
        segments: joined, progress: { verified: 0, total: 2 }, labels: defaultLabelStates,
        joined: true,
      });
      fireEvent.click(screen.getByRole("button", { name: "Join all 3 pieces" }));
      await waitFor(() => expect(apiFetch).toHaveBeenCalledOnce());
      const sent = body();
      expect(sent.get("word_index")).toBeNull();
      expect(sent.get("revision")).toBe("rev-3");
      // Its own key: never adopted as, or adopting, a one-boundary join.
      expect(sent.get("nonce")).toBe("join:rev-3:all");
      expect(await screen.findByText("Joined back into one line.")).toBeTruthy();
    });
  });

  it("offers undo after a split and joins through it", async () => {
    renderSplit(segments);
    const expiresAt = new Date(Date.now() + 300_000).toISOString();
    respond({
      segments: [pieces[0], pieces[1], segments[1]],
      progress: { verified: 0, total: 2 },
      undo: { kind: "split", segmentId: "seg-0", wordIndex: 2, revision: "rev-1", piecesToken: "ptok-1", expiresAt },
    });
    act(() => { player.onSplitAt?.("seg-0", 2); });
    await waitFor(() => expect(apiFetch).toHaveBeenCalledOnce());
    const splitBody = body();
    expect(splitBody.get("word_index")).toBe("2");
    expect(splitBody.get("nonce")?.length).toBeGreaterThanOrEqual(8);
    expect(await screen.findByText("Line split.")).toBeTruthy();
    respond({ segments: joined, progress: { verified: 0, total: 2 }, labels: defaultLabelStates });
    fireEvent.click(screen.getByRole("button", { name: "Undo" }));
    await waitFor(() => expect(apiFetch).toHaveBeenCalledTimes(2));
    expect(vi.mocked(apiFetch).mock.calls[1][0]).toBe("/review/run/undo/split");
    const undoBody = new URLSearchParams(String(vi.mocked(apiFetch).mock.calls[1][1]?.body));
    expect(undoBody.get("nonce")).toBe("join:rev-1:2");
    expect(undoBody.get("revision")).toBe("rev-1");
    // The undo joins only the cut the split made.
    expect(undoBody.get("word_index")).toBe("2");
    await waitFor(() => expect(screen.queryByText("Line split.")).toBeNull());
    expect(player.cursorIndex).toBe(0);
  });

  it("says which speaker a join keeps and offers to undo it (#880)", async () => {
    const bobPiece = { ...pieces[1], speaker: "Bob", wordRangeSpeakerId: "bob" };
    renderSplit([pieces[0], bobPiece, segments[1]]);
    const expiresAt = new Date(Date.now() + 300_000).toISOString();
    const undo = {
      kind: "join", segmentId: "seg-0", joinKey: "join:rev-1", revision: "jrev-1",
      restoreVerified: true, expiresAt,
      speakerChange: { kept: "Alice", moved: ["Bob"], pieces: 1 },
    };
    respond({
      segments: joined, progress: { verified: 0, total: 2 }, labels: defaultLabelStates,
      joined: true, undo,
    });
    player.focusCursorRow.mockClear();
    fireEvent.click(screen.getByRole("button", { name: "Join back into one line" }));
    expect(
      await screen.findByText("Joined the line. It keeps Alice; Bob's piece now reads as Alice."),
    ).toBeTruthy();
    // The toast says it, so no status repeats the join.
    expect(screen.queryByText("Joined back into one line.")).toBeNull();
    // The Join button went with the pieces: focus goes back to the line, not
    // the top of the page (#880 browser lane).
    await waitFor(() => expect(player.focusCursorRow).toHaveBeenCalled());
    player.focusCursorRow.mockClear();
    respond({
      segments: [pieces[0], bobPiece, segments[1]], progress: { verified: 1, total: 2 },
      labels: defaultLabelStates,
    });
    fireEvent.click(screen.getByRole("button", { name: "Undo" }));
    await waitFor(() => expect(apiFetch).toHaveBeenCalledTimes(2));
    expect(vi.mocked(apiFetch).mock.calls[1][0]).toBe("/review/run/undo/join");
    const sent = new URLSearchParams(String(vi.mocked(apiFetch).mock.calls[1][1]?.body));
    expect(sent.get("segment_id")).toBe("seg-0");
    expect(sent.get("join_key")).toBe("join:rev-1");
    expect(sent.get("revision")).toBe("jrev-1");
    expect(sent.get("restore_verified")).toBe("true");
    await waitFor(() => expect(screen.queryByText(/Joined the line/)).toBeNull());
    expect(screen.getByRole("button", { name: "Join back into one line" })).toBeTruthy();
    await waitFor(() => expect(player.focusCursorRow).toHaveBeenCalled());
  });

  it("keeps the cursor on its line and says the line was split again (#880 L5)", async () => {
    const bobPiece = { ...pieces[1], speaker: "Bob", wordRangeSpeakerId: "bob" };
    renderSplit([pieces[0], bobPiece, segments[1]]);
    const expiresAt = new Date(Date.now() + 300_000).toISOString();
    respond({
      segments: joined, progress: { verified: 0, total: 2 }, labels: defaultLabelStates,
      joined: true,
      undo: {
        kind: "join", segmentId: "seg-0", joinKey: "join:rev-1", revision: "jrev-1",
        restoreVerified: false, expiresAt,
        speakerChange: { kept: "Alice", moved: ["Bob"], pieces: 1 },
      },
    });
    fireEvent.click(screen.getByRole("button", { name: "Join back into one line" }));
    await screen.findByText(/Joined the line/);
    // The cursor sits on the line after the joined one.
    await waitFor(() => expect(editBox().value).toBe("Hello there big world"));
    act(() => { player.onSegmentSelect?.(1); });
    await waitFor(() => expect(player.cursorIndex).toBe(1));
    respond({
      segments: [pieces[0], bobPiece, segments[1]], progress: { verified: 0, total: 2 },
      labels: defaultLabelStates,
    });
    fireEvent.click(screen.getByRole("button", { name: "Undo" }));
    await waitFor(() => expect(apiFetch).toHaveBeenCalledTimes(2));
    // Still on that line, now one further down past the restored pieces.
    await waitFor(() => expect(player.cursorIndex).toBe(2));
    const status = () => Array.from(document.querySelectorAll(".visually-hidden[role=status]"))
      .map((el) => el.textContent).join("");
    await waitFor(() => expect(status()).toBe("Split again."));
  });

  it("offers no undo of the join that undid a split", async () => {
    renderSplit(segments);
    const expiresAt = new Date(Date.now() + 300_000).toISOString();
    respond({
      segments: [pieces[0], pieces[1], segments[1]],
      progress: { verified: 0, total: 2 },
      undo: { kind: "split", segmentId: "seg-0", wordIndex: 2, revision: "rev-1", piecesToken: "ptok-1", expiresAt },
    });
    act(() => { player.onSplitAt?.("seg-0", 2); });
    expect(await screen.findByText("Line split.")).toBeTruthy();
    respond({
      segments: joined, progress: { verified: 0, total: 2 }, labels: defaultLabelStates,
      joined: true,
      undo: {
        kind: "join", segmentId: "seg-0", joinKey: "join:rev-1", revision: "jrev-1",
        restoreVerified: false, expiresAt,
      },
    });
    fireEvent.click(screen.getByRole("button", { name: "Undo" }));
    await waitFor(() => expect(screen.queryByText("Line split.")).toBeNull());
    expect(screen.queryByText("Joined the line.")).toBeNull();
    expect(screen.queryByRole("button", { name: "Undo" })).toBeNull();
  });
});

describe("split lines after review (#833)", () => {
  const pieces = [
    { ...segments[0], text: "Hello there", wordStart: 0, wordEnd: 2, lineSpeaker: "Alice", splitRevision: "rev-1", piecesToken: "ptok-1" },
    { ...segments[0], start: 0.5, text: "big world", reviewTarget: false, wordStart: 2, wordEnd: 4, lineSpeaker: "Alice", splitRevision: "rev-1", piecesToken: "ptok-1" },
    segments[1],
  ] satisfies Segment[];

  function renderLines(lines: Segment[]) {
    render(<MediaEditor
      mediaId="media" runId="run" mediaUrl="/audio" segments={lines}
      capability={{ seekEnabled: true, reasons: [], mediaDuration: 2 }}
      lowConfidenceThreshold={0.5} reviewToken="claim" claimCsrf="claim-csrf"
      initialProgress={{ verified: 0, total: 2 }}
      speakers={[{ id: "alice", displayName: "Alice" }]}
      labelStates={defaultLabelStates}
    />);
  }
  function respond(json: unknown) {
    vi.mocked(apiFetch).mockResolvedValueOnce({ json: async () => json } as unknown as Response);
  }
  function status(): string {
    return Array.from(document.querySelectorAll(".visually-hidden[role=status]"))
      .map((el) => el.textContent).join("");
  }

  it("says so when a stale split toast finds the line split again", async () => {
    renderLines(segments);
    const expiresAt = new Date(Date.now() + 300_000).toISOString();
    respond({
      segments: pieces, progress: { verified: 0, total: 2 },
      undo: { kind: "split", segmentId: "seg-0", wordIndex: 2, revision: "rev-1", piecesToken: "ptok-1", expiresAt },
    });
    act(() => { player.onSplitAt?.("seg-0", 2); });
    expect(await screen.findByText("Line split.")).toBeTruthy();
    respond({
      segments: pieces, progress: { verified: 0, total: 2 }, labels: defaultLabelStates,
      joined: false,
    });
    fireEvent.click(screen.getByRole("button", { name: "Undo" }));
    await waitFor(() =>
      expect(status()).toBe("This line was split again in the meantime, so it was not joined."),
    );
    act(() => { player.onSegmentSelect?.(2); });
    await waitFor(() => expect(status()).toBe(""));
  });

  it("keeps Split off on a split line whose pieces can't be shown", () => {
    renderLines([{ ...segments[0], text: "Hello there, big world!", splitRevision: "rev-9", piecesToken: "ptok-9" }, segments[1]]);
    const split = screen.getByRole("button", { name: "Split" }) as HTMLButtonElement;
    expect(split.disabled).toBe(true);
  });

  it("does not announce a join the server reports did not happen", async () => {
    renderLines(pieces);
    respond({
      segments: pieces, progress: { verified: 0, total: 2 }, labels: defaultLabelStates,
      joined: false,
    });
    fireEvent.click(screen.getByRole("button", { name: "Join back into one line" }));
    await waitFor(() =>
      expect(status()).toBe("This line was split again in the meantime, so it was not joined."),
    );
    expect(status()).not.toContain("Joined back");
    // Moving on to another line shows nothing left over from the join.
    act(() => { player.onSegmentSelect?.(2); });
    await waitFor(() => expect(status()).toBe(""));
  });

  it("leaves no join status behind after a refused join", async () => {
    renderLines(pieces);
    vi.mocked(apiFetch).mockRejectedValueOnce(new ApiError(409, "This line changed since you opened it."));
    respond({ segments: pieces, progress: { verified: 0, total: 2 }, labels: defaultLabelStates });
    fireEvent.click(screen.getByRole("button", { name: "Join back into one line" }));
    await screen.findByText(/This line changed since you opened it/);
    act(() => { player.onSegmentSelect?.(2); });
    await waitFor(() => expect(status()).toBe(""));
  });

  it("offers Join on a split line that renders whole after its text changed", async () => {
    const stuck = [{ ...segments[0], text: "Hello there, big world!", splitRevision: "rev-9", piecesToken: "ptok-9" }, segments[1]];
    renderLines(stuck);
    expect(editBox().disabled).toBe(true);
    expect(screen.getByRole("note").textContent).toContain("its pieces can't be shown");
    expect(screen.queryByRole("button", { name: "Assign a speaker to this whole segment" })).toBeNull();
    expect(screen.getByRole("button", { name: /^Verify/ }).textContent).toMatch(/^Verify/);
    respond({
      segments: [{ ...stuck[0], splitRevision: null }, segments[1]],
      progress: { verified: 0, total: 2 }, labels: defaultLabelStates, joined: true,
    });
    fireEvent.click(screen.getByRole("button", { name: "Join back into one line" }));
    await waitFor(() => expect(apiFetch).toHaveBeenCalledOnce());
    expect(body().get("revision")).toBe("rev-9");
    // No cut can be derived, so it joins every cut under the whole-line key.
    expect(body().get("word_index")).toBeNull();
    expect(body().get("nonce")).toBe("join:rev-9:all");
    // The text did not change, so the status is set directly and stays.
    await waitFor(() => expect(status()).toBe("Joined back into one line."));
    expect(editBox().disabled).toBe(false);
  });
});

describe("one count of the voices that need you (#872)", () => {
  // Voice 2 speaks a whole line but too little for the matcher to compare.
  const shortVoice = {
    ...labelState("VOICE/B", "unresolved", null, null),
    displayName: "Voice 2", matchDecision: "ineligible", matchReason: "too_little_speech",
  };
  const states = [labelState("VOICE/A", "human_assign", "alice", "Alice"), shortVoice];
  function render2(verified: boolean) {
    const lines = [
      line(0, "VOICE/A", "Alice", 1, { verified }),
      line(1, "VOICE/B", "Voice 2", 9, { verified }),
    ];
    render(<MediaEditor
      mediaId="media" runId="run" mediaUrl="/audio" segments={lines}
      capability={{ seekEnabled: true, reasons: [], mediaDuration: 20 }}
      lowConfidenceThreshold={0.5} reviewToken="claim"
      initialProgress={{ verified: verified ? 2 : 0, total: 2 }}
      speakers={roster} labelStates={states} claimCsrf="claim-csrf"
    />);
  }

  it("counts a voice that owns a line in the banner and hands the rail its lines", () => {
    render2(false);
    const banner = screen.getByRole("region", { name: "Voices that need you" });
    expect(banner.textContent).toContain("1 voice needs you, in 1 line");
    expect(banner.textContent).not.toMatch(/unidentified|segments? affected/);
    expect([...(rail.props?.lineOwners ?? [])].sort()).toEqual(["VOICE/A", "VOICE/B"]);
  });

  it("ends with the voice still unnamed and a jump to its card", () => {
    render2(true);
    expect(screen.getByText(/All lines checked\. 1 voice still has no name\./)).toBeTruthy();
    expect(screen.queryByText(/You have checked every line/)).toBeNull();
    // The banner would repeat the message; the completion line replaces it.
    expect(screen.queryByRole("region", { name: "Voices that need you" })).toBeNull();
    const card = document.createElement("div");
    card.id = "rail-voice-VOICE/B";
    card.tabIndex = -1;
    document.body.append(card);
    try {
      fireEvent.click(screen.getByRole("button", { name: "Go to Voice 2" }));
      expect(document.activeElement).toBe(card);
    } finally {
      card.remove();
    }
  });

  it("does not wait on a voice whose every line went to someone else (review M1)", () => {
    // Voice 2 can be compared, so it stays under Needs you, but its only line
    // now shows Alice: nothing the operator downloads says "Voice 2".
    const comparable = { ...shortVoice, matchDecision: "rejected", matchReason: "below_cosine" };
    render(<MediaEditor
      mediaId="media" runId="run" mediaUrl="/audio"
      segments={[
        line(0, "VOICE/A", "Alice", 1, { verified: true }),
        line(1, "VOICE/B", "Alice", 9, { verified: true, segmentSpeakerId: "alice" }),
      ]}
      capability={{ seekEnabled: true, reasons: [], mediaDuration: 20 }}
      lowConfidenceThreshold={0.5} reviewToken="claim"
      initialProgress={{ verified: 2, total: 2 }}
      speakers={roster} labelStates={[states[0], comparable]} claimCsrf="claim-csrf"
    />);
    expect(screen.getByText(/You have checked every line\./)).toBeTruthy();
    expect(screen.queryByRole("button", { name: /^Go to / })).toBeNull();
    expect([...(rail.props?.lineOwners ?? [])]).toEqual(["VOICE/A"]);
  });

  it("names the voice as its card does, saved-voice mark included (review L3)", () => {
    // The server sends displayName with its qualifier already on it.
    const marked = { ...shortVoice, displayName: "Voice 2 (saved voice)", displayQualifier: "saved voice" };
    render(<MediaEditor
      mediaId="media" runId="run" mediaUrl="/audio"
      segments={[
        line(0, "VOICE/A", "Alice", 1, { verified: true }),
        line(1, "VOICE/B", "Voice 2", 9, { verified: true }),
      ]}
      capability={{ seekEnabled: true, reasons: [], mediaDuration: 20 }}
      lowConfidenceThreshold={0.5} reviewToken="claim"
      initialProgress={{ verified: 2, total: 2 }}
      speakers={roster} labelStates={[states[0], marked]} claimCsrf="claim-csrf"
    />);
    expect(screen.getByRole("button", { name: "Go to Voice 2 (saved voice)" })).toBeTruthy();
  });

  it("offers no jump in a read-only view, where the card can't be acted on (review L5)", () => {
    render(<MediaEditor
      mediaId="media" runId="run" mediaUrl="/audio"
      segments={[
        line(0, "VOICE/A", "Alice", 1, { verified: true }),
        line(1, "VOICE/B", "Voice 2", 9, { verified: true }),
      ]}
      capability={{ seekEnabled: true, reasons: [], mediaDuration: 20 }}
      lowConfidenceThreshold={0.5} reviewToken={null}
      initialProgress={{ verified: 2, total: 2 }}
      speakers={roster} labelStates={states} claimCsrf="claim-csrf"
    />);
    expect(screen.getByText(/All lines checked\. 1 voice still has no name\./)).toBeTruthy();
    expect(screen.queryByRole("button", { name: /^Go to / })).toBeNull();
    expect(screen.getByRole("link", { name: "Download transcript" }).className).toBe("btn-primary");
  });

  it("says an auto-saved Voice 4 still has no name (delta D1)", () => {
    const voice4 = {
      ...labelState("VOICE/B", "auto_enroll", "v4", "Voice 4"),
      displayName: "Voice 4", candidatePromptAllowed: true, candidateSpeakerId: "bob",
    };
    render(<MediaEditor
      mediaId="media" runId="run" mediaUrl="/audio"
      segments={[
        line(0, "VOICE/A", "Alice", 1, { verified: true }),
        line(1, "VOICE/B", "Voice 4", 9, { verified: true }),
      ]}
      capability={{ seekEnabled: true, reasons: [], mediaDuration: 20 }}
      lowConfidenceThreshold={0.5} reviewToken="claim"
      initialProgress={{ verified: 2, total: 2 }}
      speakers={[...roster, { id: "v4", displayName: "Voice 4", placeholder: true }]}
      labelStates={[states[0], voice4]} claimCsrf="claim-csrf"
    />);
    expect(screen.getByText(/All lines checked\. 1 voice still has no name\./)).toBeTruthy();
    expect(screen.getByRole("button", { name: "Go to Voice 4" })).toBeTruthy();
  });

  it("rings the card it jumped to only until focus leaves it (delta D2)", () => {
    render2(true);
    const card = document.createElement("div");
    card.id = "rail-voice-VOICE/B";
    card.tabIndex = -1;
    document.body.append(card);
    try {
      fireEvent.click(screen.getByRole("button", { name: "Go to Voice 2" }));
      expect(card.classList.contains("rail-voice-jumped")).toBe(true);
      fireEvent.blur(card);
      expect(card.classList.contains("rail-voice-jumped")).toBe(false);
    } finally {
      card.remove();
    }
  });

  it("keeps the plain finish when every voice has a name", () => {
    render(<MediaEditor
      mediaId="media" runId="run" mediaUrl="/audio"
      segments={segments.map((segment) => ({ ...segment, verified: true }))}
      capability={{ seekEnabled: true, reasons: [], mediaDuration: 2 }}
      lowConfidenceThreshold={0.5} reviewToken="claim"
      initialProgress={{ verified: 2, total: 2 }}
      speakers={roster} labelStates={defaultLabelStates} claimCsrf="claim-csrf"
    />);
    expect(screen.getByText(/You have checked every line\./)).toBeTruthy();
    expect(screen.queryByRole("button", { name: /^Go to / })).toBeNull();
  });
});

describe("focus after a save or verify (#872)", () => {
  // The positive cases (focus lands on the line) run against the real
  // TranscriptPlayer in MediaEditor.word-marks.test.tsx; this file's player
  // is a mock, so it only pins that a focus the operator chose is kept.
  it("leaves focus alone when the operator moved it during the verify", async () => {
    setup();
    fireEvent.keyDown(screen.getByRole("combobox"), { key: "Escape" });
    let respond: (value: Response) => void = () => {};
    vi.mocked(apiFetch).mockReturnValueOnce(new Promise<Response>((r) => { respond = r; }));
    act(() => (document.activeElement as HTMLElement | null)?.blur());
    fireEvent.keyDown(document.body, { key: "v" });
    await waitFor(() => expect(apiFetch).toHaveBeenCalledOnce());
    act(() => editBox().focus());
    player.focusCursorRow.mockClear();

    await act(async () => {
      respond({
        json: async () => ({
          verified: true, corrected: false, text: "Text 1", progress: { verified: 1, total: 2 },
        }),
      } as unknown as Response);
    });
    await new Promise((r) => requestAnimationFrame(() => r(null)));

    expect(player.focusCursorRow).not.toHaveBeenCalled();
    expect(document.activeElement).toBe(editBox());
  });
});

it("offers no Save edit on a split line's pieces (#872)", () => {
  const pieces = [
    { ...segments[0], text: "Hello there", wordStart: 0, wordEnd: 2, lineSpeaker: "Alice", splitRevision: "rev-1", piecesToken: "ptok-1" },
    { ...segments[0], start: 0.5, text: "big world", reviewTarget: false, wordStart: 2, wordEnd: 4, lineSpeaker: "Alice", splitRevision: "rev-1", piecesToken: "ptok-1" },
    segments[1],
  ] satisfies Segment[];
  render(<MediaEditor
    mediaId="media" runId="run" mediaUrl="/audio" segments={pieces}
    capability={{ seekEnabled: true, reasons: [], mediaDuration: 2 }}
    lowConfidenceThreshold={0.5} reviewToken="claim" claimCsrf="claim-csrf"
    initialProgress={{ verified: 0, total: 2 }}
    speakers={[{ id: "alice", displayName: "Alice" }]} labelStates={defaultLabelStates}
  />);
  expect(screen.getByRole("button", { name: "Join back into one line" })).toBeTruthy();
  expect(screen.queryByRole("button", { name: /^Save edit/ })).toBeNull();
});

it("offers Save edit on an ordinary line", () => {
  setup();
  expect(screen.getByRole("button", { name: /^Save edit/ })).toBeTruthy();
});

describe("auto-corrected lines (#880)", () => {
  const corrected = segments.map((seg, index) => index === 0 ? {
    ...seg,
    corrections: {
      status: "shown" as const, version: 1, inputBase: "raw",
      entries: [{
        id: "acme", from: "acme", to: "ACME", span: [0, 4] as [number, number],
        pack: "generic", match: "acme", replace: "ACME", resolved: true,
      }],
    },
  } : seg);

  it("says auto-corrected, not domain pack, and shows what changed", () => {
    setup({ segments: corrected });
    const chip = screen.getByRole("button", { name: /^auto-corrected \(1\)/ });
    expect(document.body.textContent).not.toMatch(/domain pack/);
    fireEvent.click(chip);
    expect(document.body.textContent).toContain("Changed \u201cacme\u201d to \u201cACME\u201d");
  });

  it("words a deletion rule as a removal (#880)", () => {
    setup({
      segments: segments.map((seg, index) => index === 0 ? {
        ...seg,
        corrections: {
          status: "shown" as const, version: 1, inputBase: "raw",
          entries: [{
            id: "drop-um", from: "um", to: "", span: [0, 2] as [number, number],
            pack: "generic", match: "um", replace: "", resolved: true,
          }],
        },
      } : seg),
    });
    fireEvent.click(screen.getByRole("button", { name: /^auto-corrected \(1\)/ }));
    expect(document.body.textContent).toContain("Removed \u201cum\u201d");
    expect(document.body.textContent).not.toContain("to \u201c\u201d");
  });

  it("words an unavailable record without corrector versions", () => {
    setup({
      segments: segments.map((seg, index) => index === 0 ? {
        ...seg,
        corrections: { status: "unavailable" as const, reason: "version", recordedVersion: 7 },
      } : seg),
    });
    expect(screen.getByText(/^auto-corrected \(a different version of Voxint/)).toBeTruthy();
    expect(document.body.textContent).not.toMatch(/corrector v7|provenance/);
  });
});

describe("the whole-line menu lists this recording's unnamed voices (#880)", () => {
  const voiceB = {
    ...defaultLabelStates[0], label: "VOICE/B", displayName: "Voice 2", paletteIndex: 1,
    resolution: "unresolved", speakerId: null, speakerName: null, sampleProblem: null,
  };
  // No voice sample: naming it would be refused, so no menu lists it.
  const voiceC = {
    ...voiceB, label: "VOICE/C", displayName: "Voice 3", paletteIndex: 2,
    sampleProblem: "no_samples_in_recording",
  };
  function renderLines() {
    render(<MediaEditor
      mediaId="media" runId="run" mediaUrl="/audio" segments={segments}
      capability={{ seekEnabled: true, reasons: [], mediaDuration: 2 }}
      lowConfidenceThreshold={0.5} reviewToken="claim" claimCsrf="claim-csrf"
      initialProgress={{ verified: 0, total: 2 }}
      speakers={[{ id: "alice", displayName: "Alice" }, { id: "bob", displayName: "Bob" }]}
      labelStates={[...defaultLabelStates, voiceB, voiceC]}
    />);
  }
  function openLineMenu() {
    fireEvent.click(screen.getByRole("button", { name: "Assign a speaker to this whole line" }));
    return screen.getByRole("listbox", { name: "Assign a speaker to this whole line" });
  }
  const named = { ...voiceB, displayName: "Bob B", resolution: "human_assign", speakerId: "bobb", speakerName: "Bob B" };
  function namingResponses() {
    vi.mocked(apiFetch)
      .mockResolvedValueOnce(planResponse({ label: "VOICE/B", name: "Bob B" }))
      .mockResolvedValueOnce({
        json: async () => ({
          labels: [defaultLabelStates[0], named, voiceC], segments,
          progress: { verified: 0, total: 2 },
          speakers: [
            { id: "alice", displayName: "Alice" }, { id: "bob", displayName: "Bob" },
            { id: "bobb", displayName: "Bob B" },
          ],
          undo: { kind: "enroll", decisionId: "d-1", expiresAt: new Date(Date.now() + 60_000).toISOString() },
        }),
      } as unknown as Response)
      .mockResolvedValueOnce({
        json: async () => ({
          segments: [segments[0], { ...segments[1], speaker: "Bob B", segmentSpeakerId: "bobb" }],
          progress: { verified: 0, total: 2 },
          undo: { kind: "relabel", decisionId: "d-2", expiresAt: new Date(Date.now() + 60_000).toISOString() },
        }),
      } as unknown as Response);
  }

  it("groups the menu like the piece menu and numbers rows in the order shown", () => {
    renderLines();
    const list = openLineMenu();
    const groups = within(list).getAllByRole("group");
    expect(groups.map((g) => within(g).getAllByRole("option").map((o) => o.textContent))).toEqual([
      ["1. Alice", "2. Voice 2 (no name yet)"],
      ["3. Bob"],
    ]);
    // Voice 3 has no voice sample, so it is left out, as in the piece menu.
    expect(within(list).queryByText(/Voice 3/)).toBeNull();
    expect(player.reassignGroups).toEqual([
      { heading: "In this recording", speakers: [
        { id: "alice", displayName: "Alice" },
        { id: "voice:VOICE/B", displayName: "Voice 2 (no name yet)" },
      ] },
      { heading: "Named people", speakers: [{ id: "bob", displayName: "Bob" }] },
    ]);
  });

  it("names an unnamed voice picked from the menu, then gives it the line", async () => {
    renderLines();
    fireEvent.click(within(openLineMenu()).getByRole("option", { name: "2. Voice 2 (no name yet)" }));
    const box = screen.getByLabelText("Name Voice 2 to give it this line");
    expect(document.activeElement).toBe(box);
    namingResponses();
    fireEvent.change(box, { target: { value: "Bob B" } });
    fireEvent.click(screen.getByRole("button", { name: "Name and give this line" }));
    expect(await screen.findByText(
      "Bob B now has this line. Undo puts back the line's earlier speaker; Voice 2 keeps the name Bob B.",
    )).toBeTruthy();
    const urls = vi.mocked(apiFetch).mock.calls.map(([url]) => String(url));
    expect(urls).toHaveLength(3);
    expect(urls[0]).toMatch(/^\/review\/run\/labels\/VOICE%2FB\/name-plan\?/);
    expect(urls[1]).toBe("/review/run/labels/VOICE%2FB/name");
    expect(urls[2]).toMatch(/^\/review\/run\/segments\/seg-\d\/relabel$/);
    const relabel = body(2);
    expect(relabel.get("action")).toBe("assign");
    expect(relabel.get("speaker_id")).toBe("bobb");
    expect(relabel.get("start_word_index")).toBeNull();
    // The box closed and focus is back on the menu, not the page (#880 item 14).
    await waitFor(() => expect(screen.queryByLabelText("Name Voice 2 to give it this line")).toBeNull());
    expect(document.activeElement).toBe(
      screen.getByRole("button", { name: "Assign a speaker to this whole line" }),
    );
  });

  it("keeps a superseded naming's undo but gives the line to no one (#935)", async () => {
    renderLines();
    fireEvent.click(within(openLineMenu()).getByRole("option", { name: "2. Voice 2 (no name yet)" }));
    const box = screen.getByLabelText("Name Voice 2 to give it this line");
    vi.mocked(apiFetch)
      .mockResolvedValueOnce(planResponse({ label: "VOICE/B", name: "Bob B" }))
      .mockImplementationOnce(async () => {
        // Newer labels are adopted before the naming's answer is read.
        act(() => rail.onLabelsChanged!({
          labels: [...defaultLabelStates, voiceB, voiceC], segments, progress: { verified: 0, total: 2 },
        }));
        return {
          json: async () => ({
            labels: [defaultLabelStates[0], named, voiceC], segments, progress: { verified: 0, total: 2 },
            undo: { kind: "enroll", decisionId: "d-1", expiresAt: new Date(Date.now() + 60_000).toISOString() },
          }),
        } as unknown as Response;
      });
    fireEvent.change(box, { target: { value: "Bob B" } });
    fireEvent.click(screen.getByRole("button", { name: "Name and give this line" }));

    expect(await screen.findByText(
      "Voice 2 was named, but Voxint checked this recording again, so this line was not given to it. Choose Bob B in the Assign speaker menu.",
    )).toBeTruthy();
    expect(screen.getByRole("button", { name: "Undo" })).toBeTruthy();
    const urls = vi.mocked(apiFetch).mock.calls.map(([url]) => String(url));
    expect(urls.filter((url) => url.includes("/relabel"))).toHaveLength(0);
  });

  it("uses the menu's numbers for the 1-9 keys", async () => {
    renderLines();
    // 3 is Bob, a named person: assigned at once.
    vi.mocked(apiFetch).mockResolvedValueOnce({
      json: async () => ({ segments, progress: { verified: 0, total: 2 } }),
    } as unknown as Response);
    fireEvent.keyDown(window, { key: "3" });
    await waitFor(() => expect(apiFetch).toHaveBeenCalledOnce());
    expect(body().get("speaker_id")).toBe("bob");
    // 2 is Voice 2, unnamed: the name box opens, nothing is written yet.
    fireEvent.keyDown(window, { key: "2" });
    expect(await screen.findByLabelText("Name Voice 2 to give it this line")).toBeTruthy();
    expect(apiFetch).toHaveBeenCalledOnce();
    // Escape closes it without a write.
    fireEvent.keyDown(screen.getByLabelText("Name Voice 2 to give it this line"), { key: "Escape" });
    expect(screen.queryByLabelText("Name Voice 2 to give it this line")).toBeNull();
    // 4 has no row: nothing happens.
    fireEvent.keyDown(window, { key: "4" });
    expect(apiFetch).toHaveBeenCalledOnce();
  });

  it("gives every line of the popover's voice to an unnamed voice it names", async () => {
    renderLines();
    fireEvent.click(screen.getByRole("button", { name: "Speaker 1: Alice" }));
    fireEvent.click(screen.getByRole("radio", { name: /All lines/ }));
    fireEvent.click(screen.getByRole("option", { name: "Voice 2 (no name yet)" }));
    const box = screen.getByLabelText("Name Voice 2 to give it all lines with this voice");
    vi.mocked(apiFetch)
      .mockResolvedValueOnce(planResponse({ label: "VOICE/B", name: "Bob B" }))
      .mockResolvedValueOnce({
        json: async () => ({
          labels: [defaultLabelStates[0], named, voiceC], segments, progress: { verified: 0, total: 2 },
        }),
      } as unknown as Response)
      .mockResolvedValueOnce({
        json: async () => ({
          labels: [{ ...defaultLabelStates[0], speakerId: "bobb", speakerName: "Bob B" }, named, voiceC],
          segments, progress: { verified: 0, total: 2 },
        }),
      } as unknown as Response);
    fireEvent.change(box, { target: { value: "Bob B" } });
    fireEvent.click(screen.getByRole("button", { name: "Name and give these lines" }));
    expect(await screen.findByText("Assigned 2 lines to Bob B.")).toBeTruthy();
    expect(vi.mocked(apiFetch).mock.calls[2][0]).toBe("/review/run/labels/VOICE%2FA/decision");
    expect(body(2).get("speaker_id")).toBe("bobb");
  });

  it("offers no Create in the popover for a voice with no voice sample", () => {
    render(<MediaEditor
      mediaId="media" runId="run" mediaUrl="/audio"
      segments={segments.map((seg) => ({ ...seg, label: "VOICE/C", speaker: "Voice 3" }))}
      capability={{ seekEnabled: true, reasons: [], mediaDuration: 2 }}
      lowConfidenceThreshold={0.5} reviewToken="claim" claimCsrf="claim-csrf"
      initialProgress={{ verified: 0, total: 2 }}
      speakers={[{ id: "alice", displayName: "Alice" }]}
      labelStates={[voiceC]}
    />);
    fireEvent.click(screen.getByRole("button", { name: "Speaker 1: Voice 3" }));
    fireEvent.change(screen.getByRole("combobox"), { target: { value: "Mara" } });
    expect(screen.queryByRole("option", { name: 'Create "Mara"' })).toBeNull();
  });
});

describe("the 1-9 keys keep their person across lines (#880 review H1)", () => {
  // The e2e seed's shape: three unnamed voices, Ada and Blair on the roster.
  const voice = (label: string, n: number) => ({
    ...defaultLabelStates[0], label, displayName: label, paletteIndex: n,
    resolution: "unresolved", speakerId: null, speakerName: null, sampleProblem: null,
  });
  const states = [voice("S0", 0), voice("S1", 1), voice("S2", 2)];
  const lines = ["S0", "S1", "S2", "S0"].map((label, index) => ({
    ...segments[0], start: index, end: index + 1, label, speaker: label,
    segmentId: `seg-${index}`, sourceSegmentId: `seg-${index}`, text: `Text ${index}`,
  }));
  function relabelled(index: number) {
    return lines.map((line, i) =>
      i <= index ? { ...line, speaker: "Blair", segmentSpeakerId: "blair" } : line,
    );
  }

  it("gives the next line to the same person when the same key is pressed", async () => {
    render(<MediaEditor
      mediaId="media" runId="run" mediaUrl="/audio" segments={lines}
      capability={{ seekEnabled: true, reasons: [], mediaDuration: 4 }}
      lowConfidenceThreshold={0.5} reviewToken="claim" claimCsrf="claim-csrf"
      initialProgress={{ verified: 0, total: 4 }}
      speakers={[{ id: "ada", displayName: "Ada" }, { id: "blair", displayName: "Blair" }]}
      labelStates={states}
    />);
    vi.mocked(apiFetch)
      .mockResolvedValueOnce({ json: async () => ({ segments: relabelled(0), progress: { verified: 0, total: 4 } }) } as unknown as Response)
      .mockResolvedValueOnce({ json: async () => ({ segments: relabelled(1), progress: { verified: 0, total: 4 } }) } as unknown as Response);
    fireEvent.keyDown(window, { key: "5" });
    await waitFor(() => expect(apiFetch).toHaveBeenCalledTimes(1));
    expect(body(0).get("speaker_id")).toBe("blair");
    fireEvent.keyDown(window, { key: "j" });
    fireEvent.keyDown(window, { key: "5" });
    await waitFor(() => expect(apiFetch).toHaveBeenCalledTimes(2));
    expect(body(1).get("speaker_id")).toBe("blair");
    // The menu still shows Blair as 5.
    fireEvent.click(screen.getByRole("button", { name: "Assign a speaker to this whole line" }));
    expect(screen.getByRole("option", { name: "5. Blair" })).toBeTruthy();
  });

  it("closes the name box when the voice is named elsewhere (review M1)", async () => {
    render(<MediaEditor
      mediaId="media" runId="run" mediaUrl="/audio" segments={lines}
      capability={{ seekEnabled: true, reasons: [], mediaDuration: 4 }}
      lowConfidenceThreshold={0.5} reviewToken="claim" claimCsrf="claim-csrf"
      initialProgress={{ verified: 0, total: 4 }}
      speakers={[{ id: "ada", displayName: "Ada" }]}
      labelStates={states}
    />);
    fireEvent.keyDown(window, { key: "2" });
    expect(await screen.findByLabelText("Name S1 to give it this line")).toBeTruthy();
    act(() => rail.onLabelsChanged?.({
      labels: [states[0], { ...states[1], resolution: "human_unknown" }, states[2]],
      segments: lines, progress: { verified: 0, total: 4 },
    }));
    await waitFor(() => expect(screen.queryByLabelText("Name S1 to give it this line")).toBeNull());
  });

  it("puts focus back on the line menu when its voice is named and the line given (delta D1)", async () => {
    // The line has a speaker of its own, so naming its voice is followed by
    // the line's own write.
    const overridden = lines.map((line, i) => (i === 0 ? { ...line, speaker: "Ada", segmentSpeakerId: "ada" } : line));
    render(<MediaEditor
      mediaId="media" runId="run" mediaUrl="/audio" segments={overridden}
      capability={{ seekEnabled: true, reasons: [], mediaDuration: 4 }}
      lowConfidenceThreshold={0.5} reviewToken="claim" claimCsrf="claim-csrf"
      initialProgress={{ verified: 0, total: 4 }}
      speakers={[{ id: "ada", displayName: "Ada" }]}
      labelStates={states}
    />);
    fireEvent.keyDown(window, { key: "1" });
    const box = await screen.findByLabelText("Name S0 to give it this line");
    let finishRelabel: (value: Response) => void = () => {};
    vi.mocked(apiFetch)
      .mockResolvedValueOnce(planResponse({ label: "S0", name: "Cy" }))
      .mockResolvedValueOnce({
        json: async () => ({
          labels: [{ ...states[0], resolution: "human_assign", speakerId: "cy", speakerName: "Cy", displayName: "Cy" }, states[1], states[2]],
          segments: overridden, progress: { verified: 0, total: 4 },
          speakers: [{ id: "ada", displayName: "Ada" }, { id: "cy", displayName: "Cy" }],
        }),
      } as unknown as Response)
      .mockReturnValueOnce(new Promise<Response>((resolve) => { finishRelabel = resolve; }));
    fireEvent.change(box, { target: { value: "Cy" } });
    fireEvent.click(screen.getByRole("button", { name: "Name and give this line" }));
    // The voice is named and leaves the menu while the line's write is still
    // out: the box stays until that write ends.
    await waitFor(() => expect(apiFetch).toHaveBeenCalledTimes(3));
    expect(screen.getByLabelText("Name S0 to give it this line")).toBeTruthy();
    await act(async () => {
      finishRelabel({ json: async () => ({ segments: lines, progress: { verified: 0, total: 4 } }) } as unknown as Response);
    });
    await waitFor(() => expect(screen.queryByLabelText("Name S0 to give it this line")).toBeNull());
    expect(document.activeElement).toBe(
      screen.getByRole("button", { name: "Assign a speaker to this whole line" }),
    );
  });

  it("closes the open line menu on Escape during a rail write, and refreshes its rows (browser lane bug 4)", async () => {
    render(<MediaEditor
      mediaId="media" runId="run" mediaUrl="/audio" segments={lines}
      capability={{ seekEnabled: true, reasons: [], mediaDuration: 4 }}
      lowConfidenceThreshold={0.5} reviewToken="claim" claimCsrf="claim-csrf"
      initialProgress={{ verified: 0, total: 4 }}
      speakers={[{ id: "ada", displayName: "Ada" }]}
      labelStates={states}
    />);
    const trigger = screen.getByRole("button", { name: "Assign a speaker to this whole line" });
    trigger.focus();
    fireEvent.keyDown(trigger, { key: "Enter" });
    const box = screen.getByRole("combobox");
    box.focus();
    // A rail decision starts: the editor is busy while it is out.
    act(() => rail.writeGuard?.setBusy(true));
    // A browser drops focus from an input that becomes disabled (jsdom does
    // not), so the menu's keys, Escape included, would go to the page. The
    // input stays enabled (read-only) and keeps focus.
    const input = screen.getByRole("combobox") as HTMLInputElement;
    expect(input.disabled).toBe(false);
    expect(input.readOnly).toBe(true);
    expect(document.activeElement).toBe(input);
    // ...and while it is open, the voices it lists change under it.
    act(() => rail.onLabelsChanged?.({
      labels: [states[0], states[1], { ...states[2], resolution: "human_exclude" }],
      segments: lines, progress: { verified: 0, total: 4 },
    }));
    expect(screen.getByRole("option", { name: "3. S2, not a person" })).toBeTruthy();
    expect(screen.queryByRole("option", { name: "3. S2 (no name yet)" })).toBeNull();
    // Escape during the write closes it.
    fireEvent.keyDown(input, { key: "Escape" });
    expect(screen.queryByRole("listbox")).toBeNull();
    act(() => rail.writeGuard?.setBusy(false));
    expect(document.activeElement).toBe(
      screen.getByRole("button", { name: "Assign a speaker to this whole line" }),
    );
  });

  it("keeps focus on the line menu after a keyboard pick (browser lane bug 3)", async () => {
    render(<MediaEditor
      mediaId="media" runId="run" mediaUrl="/audio" segments={lines}
      capability={{ seekEnabled: true, reasons: [], mediaDuration: 4 }}
      lowConfidenceThreshold={0.5} reviewToken="claim" claimCsrf="claim-csrf"
      initialProgress={{ verified: 0, total: 4 }}
      speakers={[{ id: "ada", displayName: "Ada" }]}
      labelStates={states}
    />);
    let finish: (value: Response) => void = () => {};
    vi.mocked(apiFetch).mockReturnValueOnce(new Promise<Response>((resolve) => { finish = resolve; }));
    const trigger = screen.getByRole("button", { name: "Assign a speaker to this whole line" });
    trigger.focus();
    fireEvent.keyDown(trigger, { key: "Enter" });
    fireEvent.change(screen.getByRole("combobox"), { target: { value: "Ada" } });
    fireEvent.keyDown(screen.getByRole("combobox"), { key: "Enter" });
    await waitFor(() => expect(apiFetch).toHaveBeenCalledTimes(1));
    await act(async () => {
      finish({ json: async () => ({ segments: relabelled(0), progress: { verified: 0, total: 4 } }) } as unknown as Response);
    });
    await waitFor(() => expect(document.activeElement).toBe(
      screen.getByRole("button", { name: "Assign a speaker to this whole line" }),
    ));
  });

  it("keeps every number when a voice is ruled out or given to someone (delta D2)", async () => {
    render(<MediaEditor
      mediaId="media" runId="run" mediaUrl="/audio" segments={lines}
      capability={{ seekEnabled: true, reasons: [], mediaDuration: 4 }}
      lowConfidenceThreshold={0.5} reviewToken="claim" claimCsrf="claim-csrf"
      initialProgress={{ verified: 0, total: 4 }}
      speakers={[{ id: "ada", displayName: "Ada" }, { id: "blair", displayName: "Blair" }]}
      labelStates={states}
    />);
    // 1 S0, 2 S1, 3 S2, 4 Ada, 5 Blair. S1 is ruled Can't tell, S2 goes to Blair.
    act(() => rail.onLabelsChanged?.({
      labels: [
        states[0],
        { ...states[1], resolution: "human_unknown" },
        { ...states[2], resolution: "human_assign", speakerId: "blair", speakerName: "Blair", displayName: "Blair" },
      ],
      segments: lines, progress: { verified: 0, total: 4 },
    }));
    fireEvent.click(screen.getByRole("button", { name: "Assign a speaker to this whole line" }));
    expect(screen.getByRole("option", { name: "2. S1, can't tell" }).getAttribute("aria-disabled")).toBe("true");
    expect(screen.getByRole("option", { name: "3. S2, given to Blair" }).getAttribute("aria-disabled")).toBe("true");
    expect(screen.getByRole("option", { name: "4. Ada" })).toBeTruthy();
    expect(screen.getByRole("option", { name: "5. Blair" })).toBeTruthy();
    fireEvent.keyDown(screen.getByRole("combobox"), { key: "Escape" });
    // A ruled-out voice's key only says why it does nothing.
    fireEvent.keyDown(window, { key: "2" });
    expect(await screen.findByText(/S1 is marked Can't tell/)).toBeTruthy();
    expect(apiFetch).not.toHaveBeenCalled();
    vi.mocked(apiFetch).mockResolvedValueOnce(
      { json: async () => ({ segments: lines, progress: { verified: 0, total: 4 } }) } as unknown as Response,
    );
    fireEvent.keyDown(window, { key: "4" });
    await waitFor(() => expect(apiFetch).toHaveBeenCalledTimes(1));
    expect(body(0).get("speaker_id")).toBe("ada");
  });

  it("drops the held key's note once the voice's ruling changes (browser lane bug 4)", async () => {
    render(<MediaEditor
      mediaId="media" runId="run" mediaUrl="/audio" segments={lines}
      capability={{ seekEnabled: true, reasons: [], mediaDuration: 4 }}
      lowConfidenceThreshold={0.5} reviewToken="claim" claimCsrf="claim-csrf"
      initialProgress={{ verified: 0, total: 4 }}
      speakers={[{ id: "ada", displayName: "Ada" }]}
      labelStates={states}
    />);
    const rule = (resolution: string) => act(() => rail.onLabelsChanged?.({
      labels: [states[0], { ...states[1], resolution }, states[2]],
      segments: lines, progress: { verified: 0, total: 4 },
    }));
    rule("human_unknown");
    fireEvent.keyDown(window, { key: "2" });
    expect(await screen.findByText(/S1 is marked Can't tell/)).toBeTruthy();
    // Undo, then Not a person.
    rule("unresolved");
    await waitFor(() => expect(screen.queryByText(/S1 is marked Can't tell/)).toBeNull());
    rule("human_exclude");
    fireEvent.keyDown(window, { key: "2" });
    expect(await screen.findByText(/S1 is marked Not a person/)).toBeTruthy();
    expect(screen.queryByText(/S1 is marked Can't tell/)).toBeNull();
  });

  it("gives the line to its own voice's new name when the line has a speaker of its own (review L2)", async () => {
    const overridden = lines.map((line, i) => (i === 0 ? { ...line, speaker: "Ada", segmentSpeakerId: "ada" } : line));
    render(<MediaEditor
      mediaId="media" runId="run" mediaUrl="/audio" segments={overridden}
      capability={{ seekEnabled: true, reasons: [], mediaDuration: 4 }}
      lowConfidenceThreshold={0.5} reviewToken="claim" claimCsrf="claim-csrf"
      initialProgress={{ verified: 0, total: 4 }}
      speakers={[{ id: "ada", displayName: "Ada" }]}
      labelStates={states}
    />);
    fireEvent.keyDown(window, { key: "1" });
    const box = await screen.findByLabelText("Name S0 to give it this line");
    vi.mocked(apiFetch)
      .mockResolvedValueOnce(planResponse({ label: "S0", name: "Cy" }))
      .mockResolvedValueOnce({
        json: async () => ({
          labels: [{ ...states[0], resolution: "human_assign", speakerId: "cy", speakerName: "Cy", displayName: "Cy" }, states[1], states[2]],
          segments: overridden, progress: { verified: 0, total: 4 },
          speakers: [{ id: "ada", displayName: "Ada" }, { id: "cy", displayName: "Cy" }],
        }),
      } as unknown as Response)
      .mockResolvedValueOnce({ json: async () => ({ segments: overridden, progress: { verified: 0, total: 4 } }) } as unknown as Response);
    fireEvent.change(box, { target: { value: "Cy" } });
    fireEvent.click(screen.getByRole("button", { name: "Name and give this line" }));
    await waitFor(() => expect(apiFetch).toHaveBeenCalledTimes(3));
    expect(String(vi.mocked(apiFetch).mock.calls[2][0])).toBe("/review/run/segments/seg-0/relabel");
    expect(body(2).get("speaker_id")).toBe("cy");
  });

  it("says so when the popover's second write fails after naming (review L2)", async () => {
    render(<MediaEditor
      mediaId="media" runId="run" mediaUrl="/audio" segments={lines}
      capability={{ seekEnabled: true, reasons: [], mediaDuration: 4 }}
      lowConfidenceThreshold={0.5} reviewToken="claim" claimCsrf="claim-csrf"
      initialProgress={{ verified: 0, total: 4 }}
      speakers={[{ id: "ada", displayName: "Ada" }]}
      labelStates={states}
    />);
    fireEvent.click(screen.getByRole("button", { name: "Speaker 0: S0" }));
    fireEvent.click(screen.getByRole("radio", { name: /All lines/ }));
    fireEvent.click(screen.getByRole("option", { name: "S1 (no name yet)" }));
    vi.mocked(apiFetch)
      .mockResolvedValueOnce(planResponse({ label: "S1", name: "Cy" }))
      .mockResolvedValueOnce({
        json: async () => ({
          labels: [states[0], { ...states[1], resolution: "human_assign", speakerId: "cy", speakerName: "Cy", displayName: "Cy" }, states[2]],
          segments: lines, progress: { verified: 0, total: 4 },
        }),
      } as unknown as Response)
      .mockRejectedValueOnce(new ApiError(409, "this voice changed since"));
    fireEvent.change(screen.getByLabelText("Name S1 to give it all lines with this voice"), { target: { value: "Cy" } });
    fireEvent.click(screen.getByRole("button", { name: "Name and give these lines" }));
    expect(await screen.findByText(/this voice changed since/)).toBeTruthy();
    expect(screen.queryByText(/Assigned \d+ lines? to Cy/)).toBeNull();
  });
});

describe("#893: focus, toasts and the folded rail", () => {
  const voiceB = {
    ...labelState("VOICE/B", "unresolved", null, null), displayName: "Voice 2",
  };
  const lines = [line(0, "VOICE/A", "Alice"), line(1, "VOICE/B", "Voice 2")];
  function renderTwo() {
    render(<MediaEditor
      mediaId="media" runId="run" mediaUrl="/audio" segments={lines}
      capability={{ seekEnabled: true, reasons: [], mediaDuration: 20 }}
      lowConfidenceThreshold={0.5} reviewToken="claim"
      initialProgress={{ verified: 0, total: 2 }}
      speakers={roster} labelStates={[defaultLabelStates[0], voiceB]} claimCsrf="claim-csrf"
    />);
  }
  function stack() {
    vi.stubGlobal("matchMedia", (query: string) => ({
      matches: query === "(max-width: 48rem)", media: query,
      addEventListener: () => {}, removeEventListener: () => {},
    }));
  }
  const frame = () => act(() => new Promise((r) => requestAnimationFrame(() => r(null))));

  it("says what came back after undoing a ruling, and puts focus back on the line", async () => {
    renderTwo();
    const expiresAt = new Date(Date.now() + 300_000).toISOString();
    const excluded = { ...voiceB, resolution: "human_exclude", displayName: "Voice 2" };
    act(() => rail.onLabelsChanged?.({
      labels: [defaultLabelStates[0], excluded], segments: lines, progress: { verified: 0, total: 2 },
      undo: {
        kind: "decide", decisionId: "d-1", expiresAt, label: "VOICE/B",
        summary: "Marked Voice 2 as not a person.",
      },
    }));
    expect(screen.getByText("Marked Voice 2 as not a person.")).toBeTruthy();
    vi.mocked(apiFetch).mockResolvedValueOnce({
      json: async () => ({ labels: [defaultLabelStates[0], voiceB], segments: lines, progress: { verified: 0, total: 2 } }),
    } as unknown as Response);
    const undo = screen.getByRole("button", { name: "Undo" });
    undo.focus();
    player.focusCursorRow.mockClear();
    fireEvent.click(undo);
    expect(await screen.findByText("Undone: VOICE/B needs you again.")).toBeTruthy();
    // The Undo button left with the toast; focus goes back to the line.
    await frame();
    expect(document.activeElement).toBe(document.body);
    expect(player.focusCursorRow).toHaveBeenCalled();
  });

  it("puts focus back on the line after the cut", async () => {
    setup();
    vi.mocked(apiFetch).mockResolvedValueOnce({
      json: async () => ({
        segments, progress: { verified: 0, total: 2 },
        undo: { kind: "split", segmentId: "seg-0", wordIndex: 2, revision: "rev-1", piecesToken: "ptok-1", expiresAt: new Date(Date.now() + 60_000).toISOString() },
      }),
    } as unknown as Response);
    act(() => (document.activeElement as HTMLElement | null)?.blur());
    player.focusCursorRow.mockClear();
    await act(async () => { await player.onSplitAt?.("seg-0", 1); });
    await frame();
    expect(player.focusCursorRow).toHaveBeenCalled();
  });

  it("gives the rail each voice's line count", () => {
    renderTwo();
    expect([...(rail.props?.lineCounts ?? [])]).toEqual([["VOICE/A", 1], ["VOICE/B", 1]]);
  });

  it("goes to the cursor's line from the folded rail", async () => {
    stack();
    renderTwo();
    player.focusCursorRow.mockClear();
    act(() => rail.props?.onGoToLines?.());
    expect(player.revealSegment).toHaveBeenCalledWith(player.cursorIndex);
    await frame();
    expect(player.focusCursorRow).toHaveBeenCalled();
  });

  it("opens the folded rail when a jump goes to a card it hides", () => {
    stack();
    renderTwo();
    expect(rail.props?.showAllVoices).toBe(false);
    // No card in the DOM (this file's rail is a mock): the jump opens the rail.
    fireEvent.click(screen.getByRole("button", { name: "Start reviewing" }));
    expect(rail.props?.showAllVoices).toBe(true);
    act(() => rail.props?.onShowAllVoices?.(false));
    expect(rail.props?.showAllVoices).toBe(false);
  });
});

describe("voices with no name, on a phone (slice 10)", () => {
  const saved = {
    ...defaultLabelStates[0], displayName: "Voice 3", resolution: "auto_enroll",
    speakerId: "v3", speakerName: "Voice 3",
  };
  const roster = [
    { id: "alice", displayName: "Alice" },
    { id: "v3", displayName: "Voice 3", placeholder: true },
  ];
  function stack(on: boolean) {
    vi.stubGlobal("matchMedia", (query: string) => ({
      matches: on && query === "(max-width: 48rem)", media: query,
      addEventListener: () => {}, removeEventListener: () => {},
    }));
  }
  const banner = () => screen.queryByRole("region", { name: "Voices with no name" });

  it("says a saved voice has no name and goes to its card", () => {
    stack(true);
    const card = document.createElement("div");
    card.id = "rail-voice-VOICE/A";
    card.tabIndex = -1;
    document.body.appendChild(card);
    try {
      setup({ labelStates: [saved], speakers: roster });
      expect(banner()?.textContent).toContain(
        "1 saved voice can be named. A name shows on its lines and downloads, here and in later recordings.",
      );
      fireEvent.click(within(banner()!).getByRole("button", { name: "Name the voices" }));
      expect(document.activeElement).toBe(card);
    } finally {
      card.remove();
    }
  });

  it("stays out of the way beside the rail, and once the voice is named", () => {
    stack(false);
    setup({ labelStates: [saved], speakers: roster });
    expect(banner()).toBeNull();
    cleanup();
    stack(true);
    setup({
      labelStates: [{ ...saved, displayName: "Priya", speakerName: "Priya" }],
      speakers: [roster[0], { id: "v3", displayName: "Priya" }],
    });
    expect(banner()).toBeNull();
  });
});

describe("re-matched while open (#935)", () => {
  const voiceB = {
    ...defaultLabelStates[0], label: "VOICE/B", displayName: "Voice 2", resolution: "unresolved",
    speakerId: null, speakerName: null,
  };
  const carlaB = {
    ...voiceB, displayName: "Carla Audit6", resolution: "grounded_cosine",
    speakerId: "carla", speakerName: "Carla Audit6",
  };
  const NOTICE = "Voxint checked this recording again after you named a voice: Voice 2 is now Carla Audit6.";

  type Reply = Response | Promise<Response> | (() => Promise<Response>);
  // Answer each route from its own queue; anything else gets the default.
  function route(routes: Record<string, Reply[]>) {
    vi.mocked(apiFetch).mockImplementation(async (url: string) => {
      const key = Object.keys(routes).find((path) => String(url).includes(path));
      const next = key ? routes[key].shift() : undefined;
      if (next === undefined) {
        return json({ segments, progress: { verified: 0, total: 2 }, labels: [] });
      }
      return typeof next === "function" ? next() : next;
    });
  }
  const json = (data: unknown) => ({ json: async () => data }) as unknown as Response;
  function deferred(): { promise: Promise<Response>; resolve: (r: Response) => void; reject: (e: unknown) => void } {
    let resolve: (r: Response) => void = () => {};
    let reject: (e: unknown) => void = () => {};
    const promise = new Promise<Response>((res, rej) => { resolve = res; reject = rej; });
    return { promise, resolve, reject };
  }
  function beat() {
    Object.defineProperty(document, "visibilityState", { configurable: true, value: "visible" });
    document.dispatchEvent(new Event("visibilitychange"));
  }
  const calls = (path: string) =>
    vi.mocked(apiFetch).mock.calls.filter(([url]) => String(url).includes(path));

  it("sends the adopted sequence with a speaker write", async () => {
    setup({ rematchSeq: 3 });
    fireEvent.click(screen.getByRole("radio", { name: "Just this line" }));
    fireEvent.click(screen.getByRole("option", { name: "Bob" }));
    await waitFor(() => expect(apiFetch).toHaveBeenCalledOnce());
    expect(body().get("rematch_seen")).toBe("3");
  });

  it("reads the run again on a newer heartbeat sequence, says what changed and keeps the undo", async () => {
    const expiresAt = new Date(Date.now() + 300_000).toISOString();
    route({
      "/editor/refresh": [json({ ok: true, rematchSeq: 4, matchedRosterAt: "2027-01-01T10:07:00Z" })],
      "/review/run/labels": [json({
        labels: [defaultLabelStates[0], carlaB], segments, progress: { verified: 0, total: 2 },
        rematchSeq: 4, matchedRosterAt: "2027-01-01T10:07:00Z",
      })],
    });
    setup({ rematchSeq: 3, labelStates: [defaultLabelStates[0], voiceB] });
    act(() => rail.onLabelsChanged!({
      labels: [defaultLabelStates[0], voiceB], segments, progress: { verified: 0, total: 2 },
      undo: { kind: "decide", decisionId: "dec-1", expiresAt }, rematchSeq: 3,
    }));
    expect(screen.getByRole("button", { name: "Undo" })).toBeTruthy();

    beat();

    expect(await screen.findByText(NOTICE)).toBeTruthy();
    expect(screen.getByText(NOTICE).closest("[role=status]")?.getAttribute("aria-live")).toBe("polite");
    expect(screen.getByRole("button", { name: "Undo" })).toBeTruthy();
    expect(rail.props?.labelStates.find((s) => s.label === "VOICE/B")?.displayName).toBe("Carla Audit6");

    // The next write is made against the adopted sequence.
    fireEvent.click(screen.getByRole("radio", { name: "Just this line" }));
    fireEvent.click(screen.getByRole("option", { name: "Bob" }));
    await waitFor(() => expect(calls("/relabel")).toHaveLength(1));
    expect(new URLSearchParams(String(calls("/relabel")[0][1]?.body)).get("rematch_seen")).toBe("4");
  });

  it("gives the rail the time of the latest check, from the page and from later answers", async () => {
    // "Why no match?" dates its reason from it; a failed check arrives as null.
    route({
      "/editor/refresh": [json({ ok: true, rematchSeq: 3, matchedRosterAt: null })],
    });
    setup({ rematchSeq: 3, matchedRosterAt: "2027-01-01T09:00:00Z" });
    expect(rail.props?.matchedRosterAt).toBe("2027-01-01T09:00:00Z");

    act(() => rail.onLabelsChanged!({
      labels: defaultLabelStates, segments, progress: { verified: 0, total: 1 },
      rematchSeq: 3, matchedRosterAt: "2027-01-01T10:07:00Z",
    }));
    expect(rail.props?.matchedRosterAt).toBe("2027-01-01T10:07:00Z");

    beat();
    await waitFor(() => expect(rail.props?.matchedRosterAt).toBeNull());
  });

  it("waits for a write in flight before reading the run again", async () => {
    const save = deferred();
    route({
      "/segments/seg-1/relabel": [save.promise],
      "/editor/refresh": [json({ ok: true, rematchSeq: 4 })],
      "/review/run/labels": [json({
        labels: [defaultLabelStates[0], carlaB], segments, progress: { verified: 0, total: 2 }, rematchSeq: 4,
      })],
    });
    setup({ rematchSeq: 3, labelStates: [defaultLabelStates[0], voiceB] });
    fireEvent.click(screen.getByRole("radio", { name: "Just this line" }));
    fireEvent.click(screen.getByRole("option", { name: "Bob" }));
    await waitFor(() => expect(calls("/relabel")).toHaveLength(1));

    beat();
    await waitFor(() => expect(calls("/editor/refresh")).toHaveLength(1));
    await act(async () => { await new Promise((r) => setTimeout(r, 0)); });
    expect(calls("/review/run/labels")).toHaveLength(0);

    await act(async () => {
      save.resolve(json({ segments, progress: { verified: 0, total: 2 }, rematchSeq: 3 }));
    });
    expect(await screen.findByText(NOTICE)).toBeTruthy();
    expect(calls("/review/run/labels")).toHaveLength(1);
  });

  it("still ends a lost claim when the editor adopted a write during the heartbeat", async () => {
    const refresh = deferred();
    route({ "/editor/refresh": [refresh.promise] });
    setup({ rematchSeq: 3 });
    beat();
    await waitFor(() => expect(calls("/editor/refresh")).toHaveLength(1));
    // The editor's own write lands while the heartbeat is out.
    act(() => rail.onLabelsChanged!({
      labels: defaultLabelStates, segments, progress: { verified: 0, total: 2 }, rematchSeq: 3,
    }));

    await act(async () => {
      refresh.reject(new ApiError(409, "Claim taken.", "claim"));
    });
    expect(await screen.findByText(/Your claim expired or was taken over/)).toBeTruthy();
  });

  it("retries a busy heartbeat instead of ending the claim", async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    try {
      route({
        "/editor/refresh": [
          () => Promise.reject(new ApiError(409, "Voxint was updating this recording. Nothing was saved.", "busy")),
          json({ ok: true, rematchSeq: 3 }),
        ],
      });
      setup({ rematchSeq: 3 });
      beat();
      await waitFor(() => expect(calls("/editor/refresh")).toHaveLength(1));
      await act(async () => {
        await vi.advanceTimersByTimeAsync(2_100);
      });
      expect(calls("/editor/refresh")).toHaveLength(2);
      expect(screen.queryByText(/Your claim expired or was taken over/)).toBeNull();
    } finally {
      vi.useRealTimers();
    }
  });

  it("keeps a new claim writable when the old token's heartbeat answers 409 late", async () => {
    const refresh = deferred();
    route({
      "/editor/refresh": [refresh.promise],
      "/segments/seg-0/verify": [() => Promise.reject(new ApiError(409, "Claim taken.", "claim"))],
      "/editor/claim": [json({ token: "fresh-token", tagCsrf: "tag", clipCsrf: "clip" })],
      "/review/run/labels": [json({
        labels: defaultLabelStates, segments, progress: { verified: 0, total: 2 }, rematchSeq: 3,
      })],
    });
    setup({ rematchSeq: 3 });
    fireEvent.keyDown(screen.getByRole("combobox"), { key: "Escape" });
    beat();
    await waitFor(() => expect(calls("/editor/refresh")).toHaveLength(1));
    fireEvent.keyDown(document.body, { key: "v" });
    await screen.findByText(/Your claim expired or was taken over/);
    fireEvent.click(screen.getByRole("button", { name: "Re-claim to continue editing" }));
    await waitFor(() => expect(editBox()).toBeTruthy());

    await act(async () => {
      refresh.reject(new ApiError(409, "Claim taken.", "claim"));
    });
    await act(async () => { await new Promise((r) => setTimeout(r, 0)); });
    expect(screen.queryByText(/Your claim expired or was taken over/)).toBeNull();
    expect(editBox().readOnly).toBe(false);
  });

  it("reads the labels again after a re-claim before writes come back", async () => {
    const fresh = deferred();
    route({
      "/segments/seg-0/verify": [() => Promise.reject(new ApiError(409, "Claim taken.", "claim"))],
      "/editor/claim": [json({ token: "fresh-token", tagCsrf: "tag", clipCsrf: "clip" })],
      "/review/run/labels": [fresh.promise],
    });
    setup({ rematchSeq: 3, labelStates: [defaultLabelStates[0], voiceB] });
    fireEvent.keyDown(screen.getByRole("combobox"), { key: "Escape" });
    fireEvent.keyDown(document.body, { key: "v" });
    await screen.findByText(/Your claim expired or was taken over/);
    fireEvent.click(screen.getByRole("button", { name: "Re-claim to continue editing" }));
    await waitFor(() => expect(calls("/review/run/labels")).toHaveLength(1));
    expect(screen.queryByRole("textbox", { name: "Corrected transcript text for this line" })).toBeNull();

    await act(async () => {
      fresh.resolve(json({
        labels: [defaultLabelStates[0], carlaB], segments, progress: { verified: 0, total: 2 }, rematchSeq: 4,
      }));
    });
    await waitFor(() => expect(editBox()).toBeTruthy());
    expect(screen.getByText(NOTICE)).toBeTruthy();
  });

  it("adopts a rematched refusal, says nothing was saved and shows no error", async () => {
    route({
      "/segments/seg-1/relabel": [() => Promise.reject(new ApiError(409, "moved", "rematched", {
        labels: [defaultLabelStates[0], carlaB], segments, progress: { verified: 0, total: 2 },
        rematchSeq: 4, detail: "moved",
      }))],
    });
    setup({ rematchSeq: 3, labelStates: [defaultLabelStates[0], voiceB] });
    fireEvent.click(screen.getByRole("radio", { name: "Just this line" }));
    fireEvent.click(screen.getByRole("option", { name: "Bob" }));

    expect(await screen.findByText(`${NOTICE} Nothing was saved. Check the voice and try again.`)).toBeTruthy();
    expect(screen.queryByText("moved")).toBeNull();
    expect(calls("/relabel")).toHaveLength(1);
  });

  const voiceBNearAlice = { ...voiceB, cosineSpeakerId: "alice", cosineSpeakerName: "Alice" };
  const labelsAt = (
    seq: number,
    labelStates: LabelStateShape[] = [defaultLabelStates[0], voiceBNearAlice],
  ) =>
    json({ labels: labelStates, segments, progress: { verified: 0, total: 2 }, rematchSeq: seq });
  // The toast a voice assigned to Alice offers when another voice sounds like her.
  const SUGGESTION = /Voice 2 also sounds like Alice\. Merge\?/;
  function suggestMerge() {
    act(() => rail.props!.onAssignment!("VOICE/A", "alice", [defaultLabelStates[0], voiceBNearAlice]));
  }

  it("keeps the draft text and a merge suggestion that still holds through a background read", async () => {
    route({
      "/editor/refresh": [json({ ok: true, rematchSeq: 4 })],
      "/review/run/labels": [labelsAt(4)],
    });
    setup({ rematchSeq: 3, labelStates: [defaultLabelStates[0], voiceBNearAlice] });
    fireEvent.keyDown(screen.getByRole("combobox"), { key: "Escape" });
    fireEvent.change(editBox(), { target: { value: "My draft" } });
    suggestMerge();
    expect(screen.getByText(SUGGESTION)).toBeTruthy();

    beat();
    await waitFor(() => expect(calls("/review/run/labels")).toHaveLength(1));
    await act(async () => { await new Promise((r) => setTimeout(r, 0)); });

    expect(editBox().value).toBe("My draft");
    expect(screen.getByText(SUGGESTION)).toBeTruthy();
  });

  it("dismisses a merge suggestion when a re-match moved a voice's cosine match", async () => {
    route({
      "/editor/refresh": [json({ ok: true, rematchSeq: 4 })],
      "/review/run/labels": [labelsAt(4, [defaultLabelStates[0], { ...voiceB, cosineSpeakerId: "bob" }])],
    });
    setup({ rematchSeq: 3, labelStates: [defaultLabelStates[0], voiceBNearAlice] });
    suggestMerge();
    expect(screen.getByText(SUGGESTION)).toBeTruthy();

    beat();
    await waitFor(() => expect(screen.queryByText(SUGGESTION)).toBeNull());
  });

  it("keeps writes and the merge toast off until the voices are read again, with a retry", async () => {
    route({
      "/segments/seg-0/verify": [() => Promise.reject(new ApiError(409, "Claim taken.", "claim"))],
      "/editor/claim": [json({ token: "fresh-token", tagCsrf: "tag", clipCsrf: "clip" })],
      "/review/run/labels": [
        () => Promise.reject(new ApiError(503, "down")),
        labelsAt(3),
      ],
    });
    setup({ rematchSeq: 3, labelStates: [defaultLabelStates[0], voiceBNearAlice] });
    suggestMerge();
    fireEvent.keyDown(screen.getByRole("combobox"), { key: "Escape" });
    fireEvent.keyDown(document.body, { key: "v" });
    await screen.findByText(/Your claim expired or was taken over/);
    fireEvent.click(screen.getByRole("button", { name: "Re-claim to continue editing" }));

    expect(await screen.findByText(/Could not load this recording's voices again\./)).toBeTruthy();
    expect(screen.queryByRole("textbox", { name: "Corrected transcript text for this line" })).toBeNull();
    expect(screen.queryByText(SUGGESTION)).toBeNull();

    fireEvent.click(screen.getByRole("button", { name: "Try again" }));
    await waitFor(() => expect(editBox()).toBeTruthy());
    expect(screen.queryByText(/Could not load this recording's voices again/)).toBeNull();
    expect(calls("/review/run/labels")).toHaveLength(2);
  });

  it("drops a labels answer older than the labels on screen and reads the run again", async () => {
    route({ "/review/run/labels": [labelsAt(5)] });
    setup({ rematchSeq: 5, labelStates: [defaultLabelStates[0], voiceB] });
    act(() => rail.onLabelsChanged!({
      labels: [defaultLabelStates[0], carlaB], segments, progress: { verified: 0, total: 2 }, rematchSeq: 4,
    }));
    await waitFor(() => expect(calls("/review/run/labels")).toHaveLength(1));
    await act(async () => { await new Promise((r) => setTimeout(r, 0)); });
    expect(rail.props?.labelStates.find((s) => s.label === "VOICE/B")?.displayName).not.toBe("Carla Audit6");
  });

  it("takes a lower sequence only from a whole-run read, exactly (a restore)", async () => {
    route({
      "/editor/refresh": [json({ ok: true, rematchSeq: 2 })],
      "/review/run/labels": [labelsAt(2, [defaultLabelStates[0], voiceB])],
    });
    setup({ rematchSeq: 7, labelStates: [defaultLabelStates[0], voiceB] });
    beat();
    await waitFor(() => expect(calls("/review/run/labels")).toHaveLength(1));
    await act(async () => { await new Promise((r) => setTimeout(r, 0)); });

    fireEvent.click(screen.getByRole("radio", { name: "Just this line" }));
    fireEvent.click(screen.getByRole("option", { name: "Bob" }));
    await waitFor(() => expect(calls("/relabel")).toHaveLength(1));
    expect(new URLSearchParams(String(calls("/relabel")[0][1]?.body)).get("rematch_seen")).toBe("2");
  });

  it("reads the run again after a relabel answers with a newer sequence", async () => {
    route({
      "/segments/seg-1/relabel": [json({ segments, progress: { verified: 0, total: 2 }, rematchSeq: 4 })],
      "/review/run/labels": [labelsAt(4, [defaultLabelStates[0], carlaB])],
    });
    setup({ rematchSeq: 3, labelStates: [defaultLabelStates[0], voiceB] });
    fireEvent.click(screen.getByRole("radio", { name: "Just this line" }));
    fireEvent.click(screen.getByRole("option", { name: "Bob" }));
    expect(await screen.findByText(NOTICE)).toBeTruthy();
    expect(calls("/review/run/labels")).toHaveLength(1);
  });

  it("patches a retried text save onto the labels the busy read adopted, not the old ones", async () => {
    const BUSY = "Voxint was updating this recording. Nothing was saved.";
    // The re-match gave line 1 to Carla while the save waited.
    const rematched = segments.map((seg, index) => index === 1 ? { ...seg, speaker: "Carla Audit6" } : seg);
    route({
      "/segments/seg-0/text": [
        () => Promise.reject(new ApiError(409, BUSY, "busy")),
        json({ verified: false, corrected: true, text: "My wording", progress: { verified: 0, total: 2 }, rematchSeq: 4 }),
      ],
      "/review/run/labels": [json({
        labels: [defaultLabelStates[0], carlaB], segments: rematched, progress: { verified: 0, total: 2 }, rematchSeq: 4,
      })],
    });
    setup({ rematchSeq: 3, labelStates: [defaultLabelStates[0], voiceB] });
    fireEvent.keyDown(screen.getByRole("combobox"), { key: "Escape" });
    saveTyped("My wording");

    expect(await screen.findByText("Saved.")).toBeTruthy();
    expect(screen.getByRole("button", { name: "Speaker 1: Carla Audit6" })).toBeTruthy();
  });

  it("reads again when a newer sequence is reported while a whole-run read is out", async () => {
    const first = deferred();
    route({
      "/editor/refresh": [json({ ok: true, rematchSeq: 5 }), json({ ok: true, rematchSeq: 6 })],
      "/review/run/labels": [first.promise, labelsAt(6, [defaultLabelStates[0], carlaB])],
    });
    setup({ rematchSeq: 4, labelStates: [defaultLabelStates[0], voiceB] });
    beat();
    await waitFor(() => expect(calls("/review/run/labels")).toHaveLength(1));
    // Sequence 6 is reported while the read at 5 is still out.
    beat();
    await waitFor(() => expect(calls("/editor/refresh")).toHaveLength(2));
    await act(async () => { await new Promise((r) => setTimeout(r, 0)); });

    await act(async () => {
      first.resolve(labelsAt(5, [defaultLabelStates[0], voiceB]));
    });
    await waitFor(() => expect(calls("/review/run/labels")).toHaveLength(2));
    expect(await screen.findByText(NOTICE)).toBeTruthy();
  });

  it("retries a busy text save after a re-match, and saves it", async () => {
    const BUSY = "Voxint was updating this recording. Nothing was saved.";
    route({
      "/segments/seg-0/text": [
        () => Promise.reject(new ApiError(409, BUSY, "busy")),
        json({ verified: false, corrected: true, text: "My wording", progress: { verified: 0, total: 2 }, rematchSeq: 4 }),
      ],
      "/review/run/labels": [labelsAt(4, [defaultLabelStates[0], carlaB])],
    });
    setup({ rematchSeq: 3, labelStates: [defaultLabelStates[0], voiceB] });
    fireEvent.keyDown(screen.getByRole("combobox"), { key: "Escape" });
    saveTyped("My wording");

    expect(await screen.findByText("Saved.")).toBeTruthy();
    const [first, second] = calls("/segments/seg-0/text").map(([, init]) => new URLSearchParams(String(init?.body)));
    expect(second.toString()).toBe(first.toString());
    expect(screen.getByText(NOTICE)).toBeTruthy();
    expect(screen.queryByText(BUSY)).toBeNull();
  });

  it("retries a busy undo after a re-match, and undoes it", async () => {
    const expiresAt = new Date(Date.now() + 300_000).toISOString();
    const BUSY = "Voxint was updating this recording. Nothing was saved.";
    route({
      "/undo/decide": [
        () => Promise.reject(new ApiError(409, BUSY, "busy")),
        labelsAt(4, [defaultLabelStates[0], carlaB]),
      ],
      "/review/run/labels": [labelsAt(4, [defaultLabelStates[0], carlaB])],
    });
    setup({ rematchSeq: 3, labelStates: [defaultLabelStates[0], voiceB] });
    act(() => rail.onLabelsChanged!({
      labels: [defaultLabelStates[0], voiceB], segments, progress: { verified: 0, total: 2 },
      undo: { kind: "decide", decisionId: "dec-1", expiresAt }, rematchSeq: 3,
    }));
    fireEvent.click(screen.getByRole("button", { name: "Undo" }));

    await waitFor(() => expect(calls("/undo/decide")).toHaveLength(2));
    await waitFor(() => expect(screen.queryByRole("button", { name: "Undo" })).toBeNull());
    expect(screen.queryByText(/Too late to undo/)).toBeNull();
    expect(screen.queryByText(BUSY)).toBeNull();
  });

  it("retries a busy write once with the same nonce", async () => {
    route({
      "/segments/seg-1/relabel": [
        () => Promise.reject(new ApiError(409, "Voxint was updating this recording. Nothing was saved.", "busy")),
        json({ segments, progress: { verified: 0, total: 2 }, rematchSeq: 3 }),
      ],
      "/review/run/labels": [json({
        labels: defaultLabelStates, segments, progress: { verified: 0, total: 2 }, rematchSeq: 3,
      })],
    });
    setup({ rematchSeq: 3 });
    fireEvent.click(screen.getByRole("radio", { name: "Just this line" }));
    fireEvent.click(screen.getByRole("option", { name: "Bob" }));

    await waitFor(() => expect(calls("/relabel")).toHaveLength(2));
    const [first, second] = calls("/relabel").map(([, init]) => new URLSearchParams(String(init?.body)));
    expect(second.get("nonce")).toBe(first.get("nonce"));
    expect(second.get("rematch_seen")).toBe("3");
    expect(calls("/review/run/labels")).toHaveLength(1);
    expect(await screen.findByText(/Assigned to|Speaker assigned/)).toBeTruthy();
  });

  it("keeps a saved line's text when a merge preview refused before the save answers after it", async () => {
    const preview = deferred();
    const saved = segments.map((seg, i) => i === 0 ? { ...seg, text: "My wording", corrected: true } : seg);
    route({
      "/merge/preview": [preview.promise],
      "/segments/seg-0/text": [
        json({ verified: false, corrected: true, text: "My wording", progress: { verified: 0, total: 2 }, rematchSeq: 3 }),
      ],
      "/review/run/labels": [json({
        labels: [defaultLabelStates[0], carlaB], segments: saved, progress: { verified: 0, total: 2 }, rematchSeq: 4,
      })],
    });
    setup({ rematchSeq: 3, labelStates: [defaultLabelStates[0], voiceB] });
    const channel = rail.channel!;
    // The rail's merge preview is out; its refusal was built before the save.
    const previewing = sendWrite(channel, "claim", () => apiFetch("/review/run/merge/preview"), { speakerWrite: true })
      .catch((err: unknown) => err);
    fireEvent.keyDown(screen.getByRole("combobox"), { key: "Escape" });
    saveTyped("My wording");
    expect(await screen.findByText("Saved.")).toBeTruthy();

    await act(async () => {
      preview.reject(new ApiError(409, REMATCHED_DETAIL, "rematched", {
        labels: [defaultLabelStates[0], carlaB], segments, progress: { verified: 0, total: 2 }, rematchSeq: 4,
      }));
      await previewing;
    });
    await waitFor(() => expect(calls("/review/run/labels")).toHaveLength(1));
    await waitFor(() => expect(rail.props?.labelStates.find((s) => s.label === "VOICE/B")?.displayName).toBe("Carla Audit6"));
    expect(player.segments[0].text).toBe("My wording");
  });

  it("keeps voice changes off after a failed read of the run, and reads again at the next heartbeat", async () => {
    route({
      "/editor/refresh": [json({ ok: true, rematchSeq: 5 })],
      "/review/run/labels": [
        () => Promise.reject(new ApiError(503, "down")),
        labelsAt(5, [defaultLabelStates[0], carlaB]),
      ],
    });
    setup({ rematchSeq: 5, labelStates: [defaultLabelStates[0], voiceB] });
    // An answer older than the labels on screen asks for a whole-run read,
    // which fails.
    act(() => rail.onLabelsChanged!({
      labels: [defaultLabelStates[0], carlaB], segments, progress: { verified: 0, total: 2 }, rematchSeq: 4,
    }));
    expect(await screen.findByText(/Could not load this recording's voices again/)).toBeTruthy();
    expect(calls("/review/run/labels")).toHaveLength(1);
    expect(rail.props?.writable).toBe(false);
    fireEvent.click(screen.getByRole("radio", { name: "Just this line" }));
    fireEvent.click(screen.getByRole("option", { name: "Bob" }));
    await act(async () => { await new Promise((r) => setTimeout(r, 0)); });
    expect(calls("/relabel")).toHaveLength(0);

    // The next heartbeat reports the same sequence; the read is still owed.
    beat();
    await waitFor(() => expect(calls("/review/run/labels")).toHaveLength(2));
    await waitFor(() => expect(rail.props?.writable).toBe(true));
    expect(screen.queryByText(/Could not load this recording's voices again/)).toBeNull();
    expect(rail.props?.labelStates.find((s) => s.label === "VOICE/B")?.displayName).toBe("Carla Audit6");
  });

  it("reads the run again when a saved line was joined away before its answer was patched in", async () => {
    const BUSY = "Voxint was updating this recording. Nothing was saved.";
    // The busy read finds the first line joined into the second.
    const joined = [{ ...segments[1], segmentId: "seg-9", sourceSegmentId: "seg-9", text: "Text 0 Text 1" }];
    route({
      "/segments/seg-0/text": [
        () => Promise.reject(new ApiError(409, BUSY, "busy")),
        json({ verified: false, corrected: true, text: "My wording", progress: { verified: 0, total: 1 }, rematchSeq: 3 }),
      ],
      "/review/run/labels": [
        json({ labels: [defaultLabelStates[0], voiceB], segments: joined, progress: { verified: 0, total: 1 }, rematchSeq: 3 }),
        json({ labels: [defaultLabelStates[0], voiceB], segments: joined, progress: { verified: 0, total: 1 }, rematchSeq: 3 }),
      ],
    });
    setup({ rematchSeq: 3, labelStates: [defaultLabelStates[0], voiceB] });
    fireEvent.keyDown(screen.getByRole("combobox"), { key: "Escape" });
    saveTyped("My wording");
    await waitFor(() => expect(calls("/segments/seg-0/text")).toHaveLength(2));
    await waitFor(() => expect(calls("/review/run/labels")).toHaveLength(2));
  });

  it("keeps the undo of a relabel whose answer newer labels overtook, without its segments", async () => {
    const expiresAt = new Date(Date.now() + 300_000).toISOString();
    route({
      "/segments/seg-1/relabel": [async () => {
        act(() => rail.onLabelsChanged!({
          labels: [defaultLabelStates[0], voiceB], segments, progress: { verified: 0, total: 2 }, rematchSeq: 3,
        }));
        return json({
          segments: segments.map((seg) => ({ ...seg, speaker: "Bob" })), progress: { verified: 0, total: 2 },
          rematchSeq: 3, undo: { kind: "relabel", decisionId: "r-1", expiresAt },
        });
      }],
      "/review/run/labels": [labelsAt(3, [defaultLabelStates[0], voiceB])],
    });
    setup({ rematchSeq: 3, labelStates: [defaultLabelStates[0], voiceB] });
    fireEvent.click(screen.getByRole("radio", { name: "Just this line" }));
    fireEvent.click(screen.getByRole("option", { name: "Bob" }));
    expect(await screen.findByRole("button", { name: "Undo" })).toBeTruthy();
    expect(player.segments[0].speaker).toBe("Alice");
  });

  it("keeps the refusal notice when the read after a stale refusal fails, and reads again", async () => {
    const preview = deferred();
    route({
      "/merge/preview": [preview.promise],
      "/segments/seg-0/text": [
        json({ verified: false, corrected: true, text: "My wording", progress: { verified: 0, total: 2 }, rematchSeq: 3 }),
      ],
      "/review/run/labels": [
        () => Promise.reject(new ApiError(503, "down")),
        labelsAt(4, [defaultLabelStates[0], carlaB]),
      ],
    });
    setup({ rematchSeq: 3, labelStates: [defaultLabelStates[0], voiceB] });
    const channel = rail.channel!;
    const previewing = sendWrite(channel, "claim", () => apiFetch("/review/run/merge/preview"), { speakerWrite: true })
      .catch((err: unknown) => err);
    fireEvent.keyDown(screen.getByRole("combobox"), { key: "Escape" });
    saveTyped("My wording");
    expect(await screen.findByText("Saved.")).toBeTruthy();
    await act(async () => {
      preview.reject(new ApiError(409, REMATCHED_DETAIL, "rematched", {
        labels: [defaultLabelStates[0], carlaB], segments, progress: { verified: 0, total: 2 }, rematchSeq: 4,
      }));
      await previewing;
    });
    await waitFor(() => expect(calls("/review/run/labels")).toHaveLength(2));
    expect(await screen.findByText(`${NOTICE} Nothing was saved. Check the voice and try again.`)).toBeTruthy();
  });

  it("pauses Verify and its key while the run is owed a read, and says so", async () => {
    route({ "/review/run/labels": [() => Promise.reject(new ApiError(503, "down"))] });
    setup({ rematchSeq: 5, labelStates: [defaultLabelStates[0], voiceB] });
    act(() => rail.onLabelsChanged!({
      labels: [defaultLabelStates[0], carlaB], segments, progress: { verified: 0, total: 2 }, rematchSeq: 4,
    }));
    const alert = await screen.findByText(/Could not load this recording's voices again/);
    expect(alert.textContent).toMatch(/verifying lines/);
    fireEvent.keyDown(screen.getByRole("combobox"), { key: "Escape" });
    expect(screen.getByRole<HTMLButtonElement>("button", { name: /^Verify/ }).disabled).toBe(true);
    fireEvent.keyDown(document.body, { key: "v" });
    await act(async () => { await new Promise((r) => setTimeout(r, 0)); });
    expect(calls("/verify")).toHaveLength(0);
  });

  it("reads again, with no alert, when a newer adoption overtakes a whole-run read", async () => {
    const first = deferred();
    route({
      "/editor/refresh": [json({ ok: true, rematchSeq: 4 })],
      "/review/run/labels": [first.promise, labelsAt(4, [defaultLabelStates[0], carlaB])],
    });
    setup({ rematchSeq: 3, labelStates: [defaultLabelStates[0], voiceB] });
    beat();
    await waitFor(() => expect(calls("/review/run/labels")).toHaveLength(1));
    // A write's labels are adopted while the read is out.
    act(() => rail.onLabelsChanged!({
      labels: [defaultLabelStates[0], voiceB], segments, progress: { verified: 0, total: 2 }, rematchSeq: 3,
    }));
    await act(async () => {
      first.resolve(labelsAt(4, [defaultLabelStates[0], voiceB]));
    });
    await waitFor(() => expect(calls("/review/run/labels")).toHaveLength(2));
    expect(await screen.findByText(NOTICE)).toBeTruthy();
    expect(screen.queryByText(/Could not load this recording's voices again/)).toBeNull();
    expect(rail.props?.writable).toBe(true);
  });

  it("offers the undo of a write whose answer was superseded, without showing its labels", async () => {
    const expiresAt = new Date(Date.now() + 300_000).toISOString();
    setup({ rematchSeq: 3, labelStates: [defaultLabelStates[0], voiceB] });
    act(() => rail.props!.onLabelsChanged({
      labels: [defaultLabelStates[0], carlaB], segments, progress: { verified: 0, total: 2 },
      undo: { kind: "decide", decisionId: "dec-1", expiresAt }, rematchSeq: 3,
    }, { superseded: true }));
    expect(screen.getByRole("button", { name: "Undo" })).toBeTruthy();
    expect(rail.props?.labelStates.find((s) => s.label === "VOICE/B")?.displayName).toBe("Voice 2");
  });
});
