// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import type { ComponentProps } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { ApiError, apiFetch } from "../lib/api-client";
import { SpeakerRail, type LabelsResult } from "./SpeakerRail";
import type { SilentVoice } from "../lib/silent-voices";

vi.mock("../lib/api-client", async (original) => ({
  ...await original<typeof import("../lib/api-client")>(),
  apiFetch: vi.fn(),
}));

Element.prototype.scrollIntoView ??= () => {};
beforeEach(() => {
  vi.mocked(apiFetch).mockReset();
  vi.stubGlobal("CSS", { escape: (s: string) => s.replaceAll(":", "\\:") });
  vi.spyOn(Element.prototype, "scrollIntoView").mockImplementation(() => {});
});
afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

const labels = ["SPEAKER_00", "SPEAKER_01"].map((label) => ({
  label, displayName: `Voice ${Number(label.slice(-2)) + 1}`, paletteIndex: 0, turnCount: 2, totalSeconds: 10,
  resolution: "unresolved", speakerId: null, speakerName: null,
  cosineConfidence: null, cosineSpeakerId: null, cosineSpeakerName: null,
  cosineGrounded: false, llmHintName: null, band: null, bandReason: null,
  candidatePromptAllowed: false, candidateSpeakerId: null, candidateSpeakerName: null,
  matchDecision: null, matchReason: null, matchSimilarity: null,
  matchMargin: null, matchVoteAgreement: null, matchEligibleSeconds: 0,
}));
const data: LabelsResult = {
  labels, segments: [], progress: { verified: 0, total: 2 },
};
// The shared ref's value each time a response was adopted.
let guardAtAdopt: boolean[] = [];
beforeEach(() => {
  guardAtAdopt = [];
});
function heldDuringAdopt(props: ComponentProps<typeof SpeakerRail>): boolean {
  return vi.mocked(props.onLabelsChanged).mock.calls.length > 0 && guardAtAdopt.every(Boolean);
}
function jsonResponse(value: unknown): Response {
  return { json: async () => value } as Response;
}
function setup() {
  const writeGuard = { busy: false, busyRef: { current: false }, setBusy: vi.fn() };
  const props: ComponentProps<typeof SpeakerRail> = {
    runId: "run", reviewToken: "token", writable: true, labelStates: labels,
    speakers: [{ id: "alice", displayName: "Alice" }],
    onClaimLost: vi.fn(), writeGuard,
    onLabelsChanged: vi.fn(() => { guardAtAdopt.push(writeGuard.busyRef.current); }),
  };
  return { ...render(<SpeakerRail {...props} />), props, writeGuard };
}
function createSpeaker() {
  fireEvent.click(screen.getByRole("button", { name: "Name this voice (Voice 1)" }));
  fireEvent.change(screen.getByRole("combobox"), { target: { value: "Bob" } });
  fireEvent.click(screen.getByRole("option", { name: 'Create "Bob"' }));
}
async function previewMerge() {
  fireEvent.click(screen.getByText("Same speaker across labels?"));
  fireEvent.click(screen.getByRole("checkbox", { name: /Voice 1/ }));
  fireEvent.click(screen.getByRole("checkbox", { name: /Voice 2/ }));
  fireEvent.click(screen.getByRole("button", { name: "Merge target speaker" }));
  fireEvent.click(screen.getByRole("option", { name: "Alice" }));
  vi.mocked(apiFetch).mockResolvedValueOnce(jsonResponse({
    labels: labels.map((s) => s.label), speakerId: "alice", speakerName: "Alice",
    turnsMoved: 2, expected: { SPEAKER_00: null, SPEAKER_01: null },
  }));
  fireEvent.click(screen.getByRole("button", { name: "Preview merge…" }));
  return screen.findByRole("button", { name: "Confirm merge" });
}

it.each(["decide", "enroll"])("%s no-ops while the shared ref is held", async (action) => {
  const { writeGuard } = setup();
  writeGuard.busyRef.current = true;
  if (action === "decide") fireEvent.click(screen.getAllByRole("button", { name: "Can't tell" })[0]);
  else {
    createSpeaker();
    await act(async () => {});
  }
  expect(apiFetch).not.toHaveBeenCalled();
  expect(writeGuard.busyRef.current).toBe(true);
  expect(writeGuard.setBusy).not.toHaveBeenCalled();
});

it.each(["decide", "enroll"])("%s holds the shared guard until its response is adopted", async (action) => {
  let respond!: (response: Response) => void;
  vi.mocked(apiFetch).mockReturnValueOnce(new Promise<Response>((resolve) => { respond = resolve; }));
  const { props, writeGuard } = setup();
  if (action === "decide") fireEvent.click(screen.getAllByRole("button", { name: "Can't tell" })[0]);
  else createSpeaker();
  expect(apiFetch).toHaveBeenCalledExactlyOnceWith(
    `/review/run/labels/SPEAKER_00/${action === "decide" ? "decision" : "enroll"}`,
    expect.objectContaining({ method: "POST" }),
  );
  expect(writeGuard.busyRef.current).toBe(true);
  expect(writeGuard.setBusy).toHaveBeenCalledExactlyOnceWith(true);
  expect(props.onLabelsChanged).not.toHaveBeenCalled();
  await act(async () => respond(jsonResponse(data)));
  expect(props.onLabelsChanged).toHaveBeenCalledExactlyOnceWith(data);
  // The response is adopted before the guard is released.
  expect(heldDuringAdopt(props)).toBe(true);
  expect(writeGuard.busyRef.current).toBe(false);
  expect(writeGuard.setBusy).toHaveBeenLastCalledWith(false);
});

it("leaves preview unguarded and blocks confirm merge while the shared ref is held", async () => {
  const { writeGuard } = setup();
  writeGuard.busyRef.current = true;
  const confirm = await previewMerge();
  expect(apiFetch).toHaveBeenCalledTimes(1);
  fireEvent.click(confirm);
  expect(apiFetch).toHaveBeenCalledTimes(1);
  expect(writeGuard.busyRef.current).toBe(true);
  expect(writeGuard.setBusy).not.toHaveBeenCalled();
});

it("holds the shared guard while confirm merge is in flight", async () => {
  const { props, writeGuard } = setup();
  const confirm = await previewMerge();
  let respond!: (response: Response) => void;
  vi.mocked(apiFetch).mockReturnValueOnce(new Promise<Response>((resolve) => { respond = resolve; }));
  act(() => { confirm.click(); confirm.click(); });
  expect(apiFetch).toHaveBeenCalledTimes(2);
  expect(vi.mocked(apiFetch).mock.calls[1][0]).toBe("/review/run/merge");
  expect(writeGuard.busyRef.current).toBe(true);
  expect(writeGuard.setBusy).toHaveBeenCalledExactlyOnceWith(true);
  expect(props.onLabelsChanged).not.toHaveBeenCalled();
  await act(async () => respond(jsonResponse(data)));
  expect(props.onLabelsChanged).toHaveBeenCalledExactlyOnceWith(data);
  // The response is adopted before the guard is released.
  expect(heldDuringAdopt(props)).toBe(true);
  expect(writeGuard.busyRef.current).toBe(false);
  expect(writeGuard.setBusy).toHaveBeenLastCalledWith(false);
});

it("disables ruling and merge controls while the editor is busy", async () => {
  const { props, rerender, writeGuard } = setup();
  await previewMerge();
  rerender(<SpeakerRail {...props} writeGuard={{ ...writeGuard, busy: true }} />);
  await waitFor(() => {
    for (const button of screen.getAllByRole("button", { name: "Can't tell" })) {
      expect(button).toHaveProperty("disabled", true);
    }
    expect(screen.getByRole("button", { name: "Name this voice (Voice 1)" })).toHaveProperty("disabled", true);
    expect(screen.getByRole("button", { name: "Confirm merge" })).toHaveProperty("disabled", true);
  });
});

it.each(["decide", "enroll"])("%s shows an unmarked 409 and keeps the claim", async (action) => {
  vi.mocked(apiFetch).mockRejectedValueOnce(
    new ApiError(409, "That nonce was used for another ruling."),
  );
  const { props } = setup();
  if (action === "decide") fireEvent.click(screen.getAllByRole("button", { name: "Can't tell" })[0]);
  else createSpeaker();
  expect(await screen.findByText("That nonce was used for another ruling.")).toBeTruthy();
  expect(props.onClaimLost).not.toHaveBeenCalled();
});

it.each(["decide", "enroll"])("%s treats a marked 409 as a lost claim", async (action) => {
  vi.mocked(apiFetch).mockRejectedValueOnce(new ApiError(409, "Claim taken.", "claim"));
  const { props } = setup();
  if (action === "decide") fireEvent.click(screen.getAllByRole("button", { name: "Can't tell" })[0]);
  else createSpeaker();
  await waitFor(() => expect(props.onClaimLost).toHaveBeenCalledOnce());
});

it("keeps the claim and clears the preview when the merge drifted (unmarked 409)", async () => {
  const { props, writeGuard } = setup();
  const confirm = await previewMerge();
  vi.mocked(apiFetch).mockRejectedValueOnce(
    new ApiError(409, "label 'SPEAKER_01' changed since you previewed"),
  );
  fireEvent.click(confirm);
  expect(
    await screen.findByText("These labels changed since the preview. Preview again before merging."),
  ).toBeTruthy();
  expect(props.onClaimLost).not.toHaveBeenCalled();
  expect(props.onLabelsChanged).not.toHaveBeenCalled();
  expect(screen.queryByRole("button", { name: "Confirm merge" })).toBeNull();
  expect(screen.getByRole("button", { name: "Preview merge…" })).toBeTruthy();
  // The shared guard is released, so the operator can preview again.
  expect(writeGuard.busyRef.current).toBe(false);
  expect(writeGuard.setBusy).toHaveBeenLastCalledWith(false);
});

it.each(["preview", "merge"])("treats a marked 409 on %s as a lost claim", async (stage) => {
  const { props } = setup();
  if (stage === "merge") {
    const confirm = await previewMerge();
    vi.mocked(apiFetch).mockRejectedValueOnce(new ApiError(409, "Claim taken.", "claim"));
    fireEvent.click(confirm);
  } else {
    fireEvent.click(screen.getByText("Same speaker across labels?"));
    fireEvent.click(screen.getByRole("checkbox", { name: /Voice 1/ }));
    fireEvent.click(screen.getByRole("checkbox", { name: /Voice 2/ }));
    fireEvent.click(screen.getByRole("button", { name: "Merge target speaker" }));
    fireEvent.click(screen.getByRole("option", { name: "Alice" }));
    vi.mocked(apiFetch).mockRejectedValueOnce(new ApiError(409, "Claim taken.", "claim"));
    fireEvent.click(screen.getByRole("button", { name: "Preview merge…" }));
  }
  await waitFor(() => expect(props.onClaimLost).toHaveBeenCalledOnce());
});

it("clears an earlier preview when a new preview fails", async () => {
  setup();
  await previewMerge();
  vi.mocked(apiFetch).mockRejectedValueOnce(new ApiError(400, "that speaker no longer exists"));
  fireEvent.click(screen.getByRole("button", { name: "Preview merge…" }));
  expect(await screen.findByText("that speaker no longer exists")).toBeTruthy();
  expect(screen.queryByRole("button", { name: "Confirm merge" })).toBeNull();
});

it("offers to name an unmatched voice, with a hint once the picker opens", () => {
  setup();
  const trigger = screen.getByRole("button", { name: "Name this voice (Voice 1)" });
  expect(trigger.textContent).toBe("Name this voice…");
  expect(screen.queryByText("Known person…")).toBeNull();
  fireEvent.click(trigger);
  expect(screen.getByRole("combobox").getAttribute("placeholder")).toBe(
    "Pick someone or type a new name",
  );
});

it("says 1 turn, not 1 turns", () => {
  const writeGuard = { busy: false, busyRef: { current: false }, setBusy: vi.fn() };
  render(
    <SpeakerRail
      runId="run" reviewToken="token" writable labelStates={[{ ...labels[0], turnCount: 1, totalSeconds: 3 }]}
      speakers={[]} onClaimLost={vi.fn()} onLabelsChanged={vi.fn()} writeGuard={writeGuard}
    />,
  );
  expect(screen.getByText(/1 turn, 3s\./)).toBeTruthy();
  expect(screen.queryByText(/1 turns/)).toBeNull();
});

it("names the created person on the enroll undo so the toast can say who", async () => {
  const undo = { kind: "enroll" as const, decisionId: "dec-1", expiresAt: "2099-01-01T00:00:00Z" };
  const stored = labels.map((s) =>
    s.label === "SPEAKER_00" ? { ...s, speakerName: "Bob", resolution: "human_assign" } : s);
  vi.mocked(apiFetch).mockResolvedValueOnce(jsonResponse({ ...data, labels: stored, undo }));
  const { props } = setup();
  createSpeaker();
  await act(async () => {});
  expect(props.onLabelsChanged).toHaveBeenCalledOnce();
  const adopted = vi.mocked(props.onLabelsChanged).mock.calls[0][0];
  expect(adopted.undo).toEqual({ ...undo, speakerName: "Bob" });
});

describe("a voice with no line of its own (audit B3)", () => {
  const silent: SilentVoice = {
    label: "SPEAKER_01", start: 0, end: 3.2, turnCount: 1, turnNumber: 1, hostIndex: 0,
    hostSpeaker: "Voice 1", status: "splittable", hostSplittable: true, assignedTo: null,
    midLine: false, boundary: 3.2,
  };
  function renderSilent(over: Partial<SilentVoice> = {}) {
    const onHearVoice = vi.fn();
    const onSplitVoiceLine = vi.fn();
    const writeGuard = { busy: false, busyRef: { current: false }, setBusy: vi.fn() };
    render(
      <SpeakerRail
        runId="run" reviewToken="token" writable labelStates={labels}
        speakers={[]} onClaimLost={vi.fn()} onLabelsChanged={vi.fn()} writeGuard={writeGuard}
        onHearVoice={onHearVoice} hearableLabels={new Set(["SPEAKER_00", "SPEAKER_01"])}
        silentVoices={new Map([["SPEAKER_01", { ...silent, ...over }]])}
        onSplitVoiceLine={onSplitVoiceLine}
      />,
    );
    return { onHearVoice, onSplitVoiceLine };
  }

  it("says where the voice talks and offers to split that line", () => {
    const { onSplitVoiceLine } = renderSilent();
    expect(screen.getByText(
      "This voice talks from 0:00 to 0:03, inside Voice 1's line. Split the line to give it its own text.",
    )).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Split that line" }));
    expect(onSplitVoiceLine).toHaveBeenCalledWith("SPEAKER_01");
  });

  it("always offers to hear the voice", () => {
    const { onHearVoice } = renderSilent();
    const hear = screen.getAllByRole("button", { name: "Hear this voice" });
    expect(hear).toHaveLength(2);
    fireEvent.click(hear[1]);
    expect(onHearVoice).toHaveBeenCalledWith("SPEAKER_01");
  });

  it("drops the split offer when the line is already split", () => {
    renderSilent({ status: "unassigned", hostSplittable: false, turnCount: 2 });
    expect(screen.getByText(
      "This voice talks from 0:00 to 0:03, inside Voice 1's line. That line is already split: choose a speaker for the piece where this voice talks. That is the first of its 2 turns.",
    )).toBeTruthy();
    expect(screen.queryByRole("button", { name: "Split that line" })).toBeNull();
  });

  it("stops asking once the split piece has a speaker (no loop after a split)", () => {
    renderSilent({ status: "assigned", hostSplittable: false, assignedTo: "Dana" });
    expect(screen.getByText(
      "This voice talks from 0:00 to 0:03. That piece of the line went to Dana.",
    )).toBeTruthy();
    expect(screen.queryByText(/choose a speaker/)).toBeNull();
    expect(screen.queryByRole("button", { name: "Split that line" })).toBeNull();
  });

  it("names a later turn once the earlier ones are done", () => {
    renderSilent({ turnCount: 3, turnNumber: 2, start: 62, end: 64 });
    expect(screen.getByText(
      "This voice talks from 1:02 to 1:04, inside Voice 1's line. Split the line to give it its own text. That is turn 2 of 3.",
    )).toBeTruthy();
  });

  it("warns that a mid-line turn's piece keeps the words after it", () => {
    renderSilent({ midLine: true });
    expect(screen.getByText(/the piece after the cut also keeps the words after this voice stops/)).toBeTruthy();
  });

  it("says a line with no stored segment cannot be split, not that it is split", () => {
    renderSilent({ status: "unrecorded", hostSplittable: false });
    expect(screen.getByText(/That line cannot be split here\./)).toBeTruthy();
    expect(screen.queryByText(/already split/)).toBeNull();
  });
});

it("names voices in the merge tool by this recording's names, never raw labels", async () => {
  const named = labels.map((s) =>
    s.label === "SPEAKER_00" ? { ...s, displayName: "Priya", speakerName: "Priya", resolution: "human_assign", speakerId: "priya" } : s);
  const writeGuard = { busy: false, busyRef: { current: false }, setBusy: vi.fn() };
  render(
    <SpeakerRail
      runId="run" reviewToken="token" writable labelStates={named}
      speakers={[{ id: "alice", displayName: "Alice" }]} onClaimLost={vi.fn()}
      onLabelsChanged={vi.fn()} writeGuard={writeGuard}
    />,
  );
  fireEvent.click(screen.getByText("Same speaker across labels?"));
  expect(screen.getByRole("checkbox", { name: /Priya\s*\(Voice 1, 2 turns\)/ })).toBeTruthy();
  expect(screen.getByRole("checkbox", { name: /Voice 2\s*\(2 turns\)/ })).toBeTruthy();
  fireEvent.click(screen.getByRole("checkbox", { name: /Priya/ }));
  fireEvent.click(screen.getByRole("checkbox", { name: /Voice 2/ }));
  fireEvent.click(screen.getByRole("button", { name: "Merge target speaker" }));
  fireEvent.click(screen.getByRole("option", { name: "Alice" }));
  vi.mocked(apiFetch).mockResolvedValueOnce(jsonResponse({
    labels: ["SPEAKER_00", "SPEAKER_01"], speakerId: "alice", speakerName: "Alice",
    turnsMoved: 4, expected: { SPEAKER_00: "priya", SPEAKER_01: null },
  }));
  fireEvent.click(screen.getByRole("button", { name: "Preview merge…" }));
  expect(await screen.findByText(/Merge Priya, Voice 2 → Alice \(4 turns moved\)/)).toBeTruthy();
  expect(document.body.textContent).not.toMatch(/SPEAKER_/);
});

describe("heard-name suggestion (#833)", () => {
  const heard = {
    label: "SPEAKER_00", name: "Priya", quote: { before: "Hi, I'm ", name: "Priya", after: ", I run the lab." },
    start: 42, segmentIndex: 3, blocked: null,
  } as const;
  function setupHeard(
    view: Partial<typeof heard> | { blocked: "name_taken" } = {},
    over: Partial<ComponentProps<typeof SpeakerRail>> = {},
  ) {
    const onPlayLine = vi.fn();
    const props: ComponentProps<typeof SpeakerRail> = {
      runId: "run", reviewToken: "token", writable: true, labelStates: labels,
      speakers: [{ id: "alice", displayName: "Alice" }],
      onClaimLost: vi.fn(), onLabelsChanged: vi.fn(),
      heardNames: new Map([["SPEAKER_00", { ...heard, ...view }]]),
      onPlayLine,
      ...over,
    };
    return { ...render(<SpeakerRail {...props} />), props, onPlayLine };
  }

  it("quotes the line and names the voice through the ordinary enroll", async () => {
    vi.mocked(apiFetch).mockResolvedValueOnce(jsonResponse(data));
    const { props } = setupHeard();
    expect(screen.getByRole("note").textContent).toContain(
      "At 0:42 this voice says: \u201cHi, I'm Priya, I run the lab.\u201d",
    );
    fireEvent.click(screen.getByRole("button", { name: "It\u2019s Priya" }));
    await waitFor(() => expect(props.onLabelsChanged).toHaveBeenCalled());
    expect(apiFetch).toHaveBeenCalledExactlyOnceWith(
      "/review/run/labels/SPEAKER_00/enroll",
      expect.objectContaining({ method: "POST" }),
    );
    const body = new URLSearchParams(String(vi.mocked(apiFetch).mock.calls[0][1]?.body));
    expect(body.get("display_name")).toBe("Priya");
    expect(body.get("token")).toBe("token");
    // The same body typing the name and choosing Create sends.
    expect([...body.keys()].sort()).toEqual(["display_name", "nonce", "token"]);
  });

  it("plays the evidence line", () => {
    const { onPlayLine } = setupHeard();
    fireEvent.click(
      screen.getByRole("button", { name: "Play the line where Voice 1 says its name" }),
    );
    expect(onPlayLine).toHaveBeenCalledExactlyOnceWith(3);
  });

  it("hides on request without writing anything", async () => {
    setupHeard();
    const card = screen.getByRole("note").closest(".label-card");
    fireEvent.click(screen.getByRole("button", { name: "Hide the name heard for Voice 1" }));
    expect(screen.queryByText(/this voice says/)).toBeNull();
    expect(apiFetch).not.toHaveBeenCalled();
    // Focus stays on the voice's card, not lost to the page.
    await waitFor(() => expect(document.activeElement).toBe(card));
  });

  it("marks the heard name in the quote", () => {
    setupHeard();
    expect(screen.getByRole("note").querySelector("strong")?.textContent).toBe("Priya");
  });

  it("says plainly when the name was taken meanwhile", async () => {
    vi.mocked(apiFetch).mockRejectedValueOnce(
      new ApiError(400, "a speaker named 'Priya' already exists \u2014 use assign-to-existing instead"),
    );
    setupHeard();
    fireEvent.click(screen.getByRole("button", { name: "It\u2019s Priya" }));
    expect(
      await screen.findByText(
        "Someone named Priya is already in your people. If this is them, choose them in the list instead.",
      ),
    ).toBeTruthy();
    expect(document.body.textContent).not.toMatch(/assign-to-existing/);
  });

  it("shows the line with no button when the name is taken", () => {
    setupHeard({ blocked: "name_taken" });
    expect(screen.getByRole("note").textContent).toContain("already in your people");
    expect(screen.queryByRole("button", { name: /It\u2019s Priya/ })).toBeNull();
  });

  it("offers no button to a read-only viewer", () => {
    setupHeard({}, { reviewToken: null, writable: false });
    expect(screen.getByText(/this voice says/)).toBeTruthy();
    expect(screen.queryByRole("button", { name: /It\u2019s Priya/ })).toBeNull();
  });
});
