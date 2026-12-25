// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import type { ComponentProps } from "react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { ApiError, apiFetch } from "../lib/api-client";
import { SpeakerRail, type LabelsResult } from "./SpeakerRail";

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
  label, paletteIndex: 0, turnCount: 2, totalSeconds: 10,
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
  fireEvent.click(screen.getByRole("button", { name: "Name this voice (SPEAKER_00)" }));
  fireEvent.change(screen.getByRole("combobox"), { target: { value: "Bob" } });
  fireEvent.click(screen.getByRole("option", { name: 'Create "Bob"' }));
}
async function previewMerge() {
  fireEvent.click(screen.getByText("Same speaker across labels?"));
  fireEvent.click(screen.getByRole("checkbox", { name: /SPEAKER_00/ }));
  fireEvent.click(screen.getByRole("checkbox", { name: /SPEAKER_01/ }));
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
    expect(screen.getByRole("button", { name: "Name this voice (SPEAKER_00)" })).toHaveProperty("disabled", true);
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
    fireEvent.click(screen.getByRole("checkbox", { name: /SPEAKER_00/ }));
    fireEvent.click(screen.getByRole("checkbox", { name: /SPEAKER_01/ }));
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
  const trigger = screen.getByRole("button", { name: "Name this voice (SPEAKER_00)" });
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
