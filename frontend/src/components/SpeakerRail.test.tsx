// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import type { ComponentProps } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { ApiError, apiFetch } from "../lib/api-client";
import { namesOtherVoice, ordinal, sameVoiceText, SpeakerRail, type LabelsResult } from "./SpeakerRail";
import { CHANGED_AFTER_CONFIRM } from "./NamingConfirm";
import type { SilentVoice } from "../lib/silent-voices";
import type { HeardNameView } from "../lib/heard-name";
import type { LabelStateShape } from "../lib/speaker-bands";
import { groupSpeakers } from "../lib/speaker-groups";
import { RematchContext, type RematchChannel } from "../lib/rematch";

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
// The plan the server answers for an ordinary name: no confirm step.
const enrollPlan = {
  runId: "run", label: "SPEAKER_00", name: "Bob", action: "enroll", speakerId: null,
  oldName: null, placeholder: false, needsConfirmation: false, otherRecordings: [],
  assetRecordings: 0, fingerprint: "fp-enroll",
};
function setup() {
  const writeGuard = { busy: false, busyRef: { current: false }, setBusy: vi.fn() };
  const props: ComponentProps<typeof SpeakerRail> = {
    runId: "run", reviewToken: "token", writable: true, labelStates: labels, lineOwners: new Set<string>(),
    speakers: [{ id: "alice", displayName: "Alice" }],
    onClaimLost: vi.fn(), writeGuard, claimCsrf: "csrf",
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
  fireEvent.click(screen.getByText("Are two of these voices the same person?"));
  fireEvent.click(screen.getByRole("checkbox", { name: /Voice 1/ }));
  fireEvent.click(screen.getByRole("checkbox", { name: /Voice 2/ }));
  fireEvent.click(screen.getByRole("button", { name: "Who they are" }));
  fireEvent.click(screen.getByRole("option", { name: "Alice" }));
  vi.mocked(apiFetch).mockResolvedValueOnce(jsonResponse({
    labels: labels.map((s) => s.label), speakerId: "alice", speakerName: "Alice",
    turnsMoved: 2, linesMoved: 2, expected: { SPEAKER_00: null, SPEAKER_01: null },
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
  if (action === "enroll") vi.mocked(apiFetch).mockResolvedValueOnce(jsonResponse(enrollPlan));
  vi.mocked(apiFetch).mockReturnValueOnce(new Promise<Response>((resolve) => { respond = resolve; }));
  const { props, writeGuard } = setup();
  if (action === "decide") fireEvent.click(screen.getAllByRole("button", { name: "Can't tell" })[0]);
  else createSpeaker();
  const posted = action === "decide" ? 1 : 2;
  await waitFor(() => expect(apiFetch).toHaveBeenCalledTimes(posted));
  expect(apiFetch).toHaveBeenLastCalledWith(
    `/review/run/labels/SPEAKER_00/${action === "decide" ? "decision" : "name"}`,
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
    await screen.findByText("These voices changed since the preview. Preview again before merging."),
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
    fireEvent.click(screen.getByText("Are two of these voices the same person?"));
    fireEvent.click(screen.getByRole("checkbox", { name: /Voice 1/ }));
    fireEvent.click(screen.getByRole("checkbox", { name: /Voice 2/ }));
    fireEvent.click(screen.getByRole("button", { name: "Who they are" }));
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

it.each(["unticks a voice", "changes who they are"])(
  "drops a preview that answers after the operator %s",
  async (change) => {
    const threeLabels = [...labels, { ...labels[1], label: "SPEAKER_02", displayName: "Voice 3" }];
    const writeGuard = { busy: false, busyRef: { current: false }, setBusy: vi.fn() };
    render(
      <SpeakerRail
        runId="run" reviewToken="token" writable lineOwners={new Set<string>()}
        labelStates={threeLabels}
        speakers={[{ id: "alice", displayName: "Alice" }, { id: "bob", displayName: "Bob" }]}
        onClaimLost={vi.fn()} onLabelsChanged={vi.fn()} writeGuard={writeGuard} claimCsrf="csrf"
      />,
    );
    fireEvent.click(screen.getByText("Are two of these voices the same person?"));
    for (const name of [/Voice 1/, /Voice 2/, /Voice 3/]) {
      fireEvent.click(screen.getByRole("checkbox", { name }));
    }
    fireEvent.click(screen.getByRole("button", { name: "Who they are" }));
    fireEvent.click(screen.getByRole("option", { name: "Alice" }));
    let respond!: (response: Response) => void;
    vi.mocked(apiFetch).mockReturnValueOnce(new Promise<Response>((resolve) => { respond = resolve; }));
    fireEvent.click(screen.getByRole("button", { name: "Preview merge…" }));
    await waitFor(() => expect(apiFetch).toHaveBeenCalledOnce());
    if (change === "unticks a voice") {
      fireEvent.click(screen.getByRole("checkbox", { name: /Voice 3/ }));
    } else {
      fireEvent.click(screen.getByRole("button", { name: "Who they are" }));
      fireEvent.click(screen.getByRole("option", { name: "Bob" }));
    }
    // The answer for the earlier choice arrives late.
    await act(async () => respond(jsonResponse({
      labels: threeLabels.map((s) => s.label), speakerId: "alice", speakerName: "Alice",
      turnsMoved: 3, linesMoved: 3,
      expected: { SPEAKER_00: null, SPEAKER_01: null, SPEAKER_02: null },
    })));
    // Nothing for the earlier choice is confirmable, and Preview works again.
    expect(screen.queryByRole("button", { name: "Confirm merge" })).toBeNull();
    const again = screen.getByRole("button", { name: "Preview merge…" }) as HTMLButtonElement;
    expect(again.disabled).toBe(false);
  },
);

it("takes the old preview's Confirm away while a new preview loads", async () => {
  setup();
  await previewMerge();
  let respond!: (response: Response) => void;
  vi.mocked(apiFetch).mockReturnValueOnce(new Promise<Response>((resolve) => { respond = resolve; }));
  fireEvent.click(screen.getByRole("button", { name: "Preview merge…" }));
  // Nothing confirmable until the new answer is in.
  expect(screen.queryByRole("button", { name: "Confirm merge" })).toBeNull();
  await act(async () => respond(jsonResponse({
    labels: labels.map((s) => s.label), speakerId: "alice", speakerName: "Alice",
    turnsMoved: 2, linesMoved: 2, expected: { SPEAKER_00: null, SPEAKER_01: null },
  })));
  expect(screen.getByRole("button", { name: "Confirm merge" })).toBeTruthy();
});

it("offers to name an unmatched voice, with a hint once the picker opens", () => {
  setup();
  const trigger = screen.getByRole("button", { name: "Name this voice (Voice 1)" });
  expect(trigger.textContent).toBe("Name this voice…");
  expect(screen.queryByText("Known person…")).toBeNull();
  fireEvent.click(trigger);
  expect(screen.getByRole("combobox").getAttribute("placeholder")).toBe(
    "Type a name, or pick someone already named",
  );
});

it("counts a voice's lines, as the rest of the editor does (#893)", () => {
  const writeGuard = { busy: false, busyRef: { current: false }, setBusy: vi.fn() };
  render(
    <SpeakerRail
      runId="run" reviewToken="token" writable lineOwners={new Set<string>()}
      labelStates={[{ ...labels[0], turnCount: 4, totalSeconds: 3 }, { ...labels[1], totalSeconds: 9 }]}
      speakers={[]} onClaimLost={vi.fn()} onLabelsChanged={vi.fn()} writeGuard={writeGuard}
      lineCounts={new Map([["SPEAKER_00", 1], ["SPEAKER_01", 7]])}
    />,
  );
  // Lines, never the diarization's turns.
  expect(screen.getByText(/^1 line, 3s\./)).toBeTruthy();
  expect(screen.getByText(/^7 lines, 9s\./)).toBeTruthy();
  expect(document.body.textContent).not.toMatch(/\bturns?\b/);
  fireEvent.click(screen.getByText("Are two of these voices the same person?"));
  expect(screen.getByRole("checkbox", { name: /Voice 1\s*\(1 line\)/ })).toBeTruthy();
  expect(screen.getByRole("checkbox", { name: /Voice 2\s*\(7 lines\)/ })).toBeTruthy();
  // The picker's placeholder is a sentence, not a lowercase "choose".
  expect(screen.getByRole("button", { name: "Who they are" }).textContent).toBe("Choose who they are…");
});

it("gives only the seconds of speech when no line count is passed (#893)", () => {
  const writeGuard = { busy: false, busyRef: { current: false }, setBusy: vi.fn() };
  render(
    <SpeakerRail
      runId="run" reviewToken="token" writable lineOwners={new Set<string>()} labelStates={[{ ...labels[0], turnCount: 1, totalSeconds: 3 }]}
      speakers={[]} onClaimLost={vi.fn()} onLabelsChanged={vi.fn()} writeGuard={writeGuard}
    />,
  );
  expect(screen.getByText(/^3s of speech\./)).toBeTruthy();
  expect(screen.queryByText(/turn/)).toBeNull();
});

it("keeps a short voice that owns a line under Needs you, with one count (#872)", () => {
  const writeGuard = { busy: false, busyRef: { current: false }, setBusy: vi.fn() };
  const short = labels.map((state) => ({
    ...state, matchDecision: "ineligible", matchReason: "too_little_speech",
  }));
  render(
    <SpeakerRail
      runId="run" reviewToken="token" writable lineOwners={new Set(["SPEAKER_00"])} labelStates={short}
      speakers={[]} onClaimLost={vi.fn()} onLabelsChanged={vi.fn()} writeGuard={writeGuard}
    />,
  );
  // SPEAKER_00 shows on a line: it needs the operator, and the headline and
  // the heading count the same one voice.
  expect(screen.getByText(
    "1 voice needs you. 1 more voice speaks too little to identify.",
  )).toBeTruthy();
  const heading = document.getElementById("rail-needs-you");
  expect(heading?.textContent).toMatch(/Needs you \(1\)/);
  // The editor's jump target: named for the voice, ringed on any focus (#872).
  const card = screen.getByRole("group", { name: "Voice 1" });
  expect(card.id).toBe("rail-voice-SPEAKER_00");
  expect(card.tabIndex).toBe(-1);
  // Named by the card's own heading, so the name is not announced twice
  // (delta D3), and no ring on an ordinary click inside it (delta D2).
  expect(card.hasAttribute("aria-label")).toBe(false);
  const nameId = card.getAttribute("aria-labelledby");
  expect(nameId && document.getElementById(nameId)?.textContent).toBe("Voice 1");
  expect(card.className).not.toContain("rail-voice-jumped");
  // Only the voice with no line of its own sits under the collapsed section.
  const tooShort = screen.getByText(/Too little speech to identify/).closest("details");
  expect(tooShort?.textContent).toContain("Voice 2");
  expect(tooShort?.textContent).not.toContain("Voice 1");
  // Its card does not ask for it either (#901): such a voice keeps no
  // recording in review.
  expect(tooShort?.textContent).not.toContain("needs you");
  expect(tooShort?.querySelector(".pill")?.textContent).toBe("optional");
});

it("names the created person on the enroll undo so the toast can say who", async () => {
  const undo = { kind: "enroll" as const, decisionId: "dec-1", expiresAt: "2099-01-01T00:00:00Z" };
  const stored = labels.map((s) =>
    s.label === "SPEAKER_00" ? { ...s, speakerName: "Bob", resolution: "human_assign" } : s);
  vi.mocked(apiFetch)
    .mockResolvedValueOnce(jsonResponse(enrollPlan))
    .mockResolvedValueOnce(jsonResponse({ ...data, labels: stored, undo }));
  const { props } = setup();
  createSpeaker();
  await act(async () => {});
  expect(props.onLabelsChanged).toHaveBeenCalledOnce();
  const adopted = vi.mocked(props.onLabelsChanged).mock.calls[0][0];
  expect(adopted.undo).toEqual({ ...undo, speakerName: "Bob", label: "SPEAKER_00" });
});

describe("a voice with no line of its own (audit B3)", () => {
  const silent: SilentVoice = {
    label: "SPEAKER_01", start: 0, end: 3.2, turnCount: 1, turnNumber: 1, hostIndex: 0,
    hostSpeaker: "Voice 1", status: "splittable", hostSplittable: true, assignedTo: null,
    midLine: false, boundary: 3.2, hostEdited: false,
  };
  function renderSilent(over: Partial<SilentVoice> = {}) {
    const onHearVoice = vi.fn();
    const onSplitVoiceLine = vi.fn();
    const writeGuard = { busy: false, busyRef: { current: false }, setBusy: vi.fn() };
    render(
      <SpeakerRail
        runId="run" reviewToken="token" writable lineOwners={new Set<string>()} labelStates={labels}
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

  it("explains that an edited line must be undone first, and goes to it (#872)", () => {
    const { onSplitVoiceLine } = renderSilent({ hostEdited: true });
    expect(screen.getByText(
      "This voice talks from 0:00 to 0:03, inside Voice 1's line. You changed the words in that line, so it can't be split until you undo your edit.",
    )).toBeTruthy();
    expect(screen.queryByRole("button", { name: "Split that line" })).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "Go to that line" }));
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
      "This voice talks from 0:00 to 0:03, inside Voice 1's line. That line is already split: choose a speaker for the piece where this voice talks. That is the first of the 2 times it talks.",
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
      "This voice talks from 1:02 to 1:04, inside Voice 1's line. Split the line to give it its own text. That is the second of the 3 times it talks.",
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

it("does not repeat a voice's own name in the merge list (#901)", () => {
  const ruled = labels.map((s) =>
    s.label === "SPEAKER_01" ? { ...s, displayName: "Voice 2 (not a person)", resolution: "human_exclude" } : s);
  const writeGuard = { busy: false, busyRef: { current: false }, setBusy: vi.fn() };
  render(
    <SpeakerRail
      runId="run" reviewToken="token" writable lineOwners={new Set<string>()} labelStates={ruled}
      speakers={[]} onClaimLost={vi.fn()} onLabelsChanged={vi.fn()} writeGuard={writeGuard}
      lineCounts={new Map([["SPEAKER_00", 2]])}
    />,
  );
  fireEvent.click(screen.getByText("Are two of these voices the same person?"));
  const box = screen.getByRole("checkbox", { name: /Voice 2 \(not a person\)/ });
  const row = box.closest("label")!.textContent!.replace(/\s+/g, " ").trim();
  expect(row).toBe("Voice 2 (not a person) (0 lines)");
});

it.each([
  [1, "first"], [2, "second"], [10, "tenth"], [11, "11th"], [12, "12th"], [13, "13th"],
  [21, "21st"], [22, "22nd"], [23, "23rd"], [24, "24th"], [111, "111th"],
])("ordinal(%i) is %s", (n, word) => {
  expect(ordinal(n)).toBe(word);
});

it.each([
  ["Voice 2", "Voice 2", false],
  ["Voice 2 (not a person)", "Voice 2", false],
  ["Voice 2 (can't tell)", "Voice 2", false],
  ["Priya", "Voice 1", true],
  // A placeholder shown by another label's number still says which voice it is.
  ["Voice 3", "Voice 2", true],
  ["Voice 21 (not a person)", "Voice 2", true],
])("namesOtherVoice(%j, %j) is %s", (name, voice, expected) => {
  expect(namesOtherVoice(name, voice)).toBe(expected);
});

it("names voices in the merge tool by this recording's names, never raw labels", async () => {
  const named = labels.map((s) =>
    s.label === "SPEAKER_00" ? { ...s, displayName: "Priya", speakerName: "Priya", resolution: "human_assign", speakerId: "priya" } : s);
  const writeGuard = { busy: false, busyRef: { current: false }, setBusy: vi.fn() };
  render(
    <SpeakerRail
      runId="run" reviewToken="token" writable lineOwners={new Set<string>()} labelStates={named}
      speakers={[{ id: "alice", displayName: "Alice" }]} onClaimLost={vi.fn()}
      onLabelsChanged={vi.fn()} writeGuard={writeGuard}
      lineCounts={new Map([["SPEAKER_00", 2], ["SPEAKER_01", 2]])}
    />,
  );
  fireEvent.click(screen.getByText("Are two of these voices the same person?"));
  expect(screen.getByRole("checkbox", { name: /Priya\s*\(Voice 1, 2 lines\)/ })).toBeTruthy();
  expect(screen.getByRole("checkbox", { name: /Voice 2\s*\(2 lines\)/ })).toBeTruthy();
  fireEvent.click(screen.getByRole("checkbox", { name: /Priya/ }));
  fireEvent.click(screen.getByRole("checkbox", { name: /Voice 2/ }));
  fireEvent.click(screen.getByRole("button", { name: "Who they are" }));
  fireEvent.click(screen.getByRole("option", { name: "Alice" }));
  vi.mocked(apiFetch).mockResolvedValueOnce(jsonResponse({
    labels: ["SPEAKER_00", "SPEAKER_01"], speakerId: "alice", speakerName: "Alice",
    turnsMoved: 4, linesMoved: 2, expected: { SPEAKER_00: "priya", SPEAKER_01: null },
  }));
  fireEvent.click(screen.getByRole("button", { name: "Preview merge…" }));
  // #872: the count is the lines whose speaker changes, not every turn.
  expect(await screen.findByText(/Merge Priya, Voice 2 → Alice \(\s*2 lines change speaker\s*\)/)).toBeTruthy();
  expect(document.body.textContent).not.toMatch(/SPEAKER_/);
});

describe("merging into a new name renames an auto-saved voice (#856)", () => {
  const renamePlan = {
    runId: "run", label: "SPEAKER_00", name: "Priya", action: "name", speakerId: "v7",
    oldName: "Voice 7", placeholder: true, needsConfirmation: true,
    otherRecordings: [{ runId: "r2", title: "talk-2.wav", href: "/media/m2" }],
    assetRecordings: 0, fingerprint: "fp-merge", undoSeconds: 3600,
  };
  async function previewNewName(naming: unknown) {
    fireEvent.click(screen.getByText("Are two of these voices the same person?"));
    fireEvent.click(screen.getByRole("checkbox", { name: /Voice 1/ }));
    fireEvent.click(screen.getByRole("checkbox", { name: /Voice 2/ }));
    fireEvent.click(screen.getByRole("button", { name: "Who they are" }));
    fireEvent.change(screen.getByRole("combobox"), { target: { value: "Priya" } });
    fireEvent.click(screen.getByRole("option", { name: 'Create "Priya"' }));
    vi.mocked(apiFetch).mockResolvedValueOnce(jsonResponse({
      labels: labels.map((s) => s.label), speakerId: null, speakerName: "Priya",
      turnsMoved: 4, linesMoved: 4, expected: { SPEAKER_00: "auto", SPEAKER_01: null }, naming,
    }));
    await waitFor(() =>
      expect(screen.getByRole("button", { name: "Preview merge…" })).toHaveProperty("disabled", false));
    fireEvent.click(screen.getByRole("button", { name: "Preview merge…" }));
  }

  it("shows the rename and the other recordings, and sends the confirmed plan", async () => {
    const { props } = setup();
    await previewNewName(renamePlan);
    const confirm = await screen.findByRole("button", { name: "Name Voice 7 everywhere and merge" });
    expect(screen.getByText("Voice 7 is also in 1 other recording:")).toBeTruthy();
    expect(screen.getByRole("link", { name: "talk-2.wav" }).getAttribute("href")).toBe("/media/m2");
    expect(screen.getByText(/You can undo the merge for 1 hour/)).toBeTruthy();
    vi.mocked(apiFetch).mockResolvedValueOnce(jsonResponse(data));
    fireEvent.click(confirm);
    await waitFor(() => expect(props.onLabelsChanged).toHaveBeenCalledOnce());
    const sent = new URLSearchParams(vi.mocked(apiFetch).mock.calls[1][1]?.body as string);
    expect(sent.get("display_name")).toBe("Priya");
    expect(sent.get("naming_expected")).toBe("fp-merge");
  });

  it("keeps the plain confirm, and no plan, when no voice is renamed", async () => {
    const { props } = setup();
    await previewNewName(null);
    const confirm = await screen.findByRole("button", { name: "Confirm merge" });
    expect(screen.queryByText(/saved automatically/)).toBeNull();
    vi.mocked(apiFetch).mockResolvedValueOnce(jsonResponse(data));
    fireEvent.click(confirm);
    await waitFor(() => expect(props.onLabelsChanged).toHaveBeenCalledOnce());
    const sent = new URLSearchParams(vi.mocked(apiFetch).mock.calls[1][1]?.body as string);
    expect(sent.has("naming_expected")).toBe(false);
  });

  it("asks for a fresh preview when no voice is renamed now (null plan)", async () => {
    const { props } = setup();
    await previewNewName(renamePlan);
    const confirm = await screen.findByRole("button", { name: "Name Voice 7 everywhere and merge" });
    vi.mocked(apiFetch).mockRejectedValueOnce(
      new ApiError(409, "This voice changed since you previewed.", "naming-plan", { plan: null }),
    );
    fireEvent.click(confirm);
    expect(
      await screen.findByText("This voice or name changed since the preview. Preview again before merging."),
    ).toBeTruthy();
    expect(props.onClaimLost).not.toHaveBeenCalled();
    expect(props.onLabelsChanged).not.toHaveBeenCalled();
    expect(screen.getByRole("button", { name: "Preview merge…" })).toBeTruthy();
  });

  it("asks for a fresh preview when the voice changed since", async () => {
    const { props } = setup();
    await previewNewName({ ...renamePlan, otherRecordings: [], undoSeconds: 300 });
    const confirm = await screen.findByRole("button", { name: "Confirm merge" });
    expect(screen.getByText(/Merging names it Priya, so there is one Priya, not two\./)).toBeTruthy();
    vi.mocked(apiFetch).mockRejectedValueOnce(
      new ApiError(409, "changed", "naming-plan", { plan: renamePlan }),
    );
    fireEvent.click(confirm);
    expect(
      await screen.findByText("This voice or name changed since the preview. Preview again before merging."),
    ).toBeTruthy();
    expect(props.onClaimLost).not.toHaveBeenCalled();
    expect(screen.queryByRole("button", { name: "Confirm merge" })).toBeNull();
  });
});

describe("heard-name suggestion (#833)", () => {
  const heard = {
    label: "SPEAKER_00", name: "Priya", quote: { before: "Hi, I'm ", name: "Priya", after: ", I run the lab." },
    start: 42, segmentIndex: 3, blocked: null as HeardNameView["blocked"], placeholder: false,
  };
  function setupHeard(
    view: Partial<typeof heard> = {},
    over: Partial<ComponentProps<typeof SpeakerRail>> = {},
  ) {
    const onPlayLine = vi.fn();
    const props: ComponentProps<typeof SpeakerRail> = {
      runId: "run", reviewToken: "token", writable: true, labelStates: labels, lineOwners: new Set<string>(),
      speakers: [{ id: "alice", displayName: "Alice" }],
      onClaimLost: vi.fn(), onLabelsChanged: vi.fn(), claimCsrf: "csrf",
      heardNames: new Map([["SPEAKER_00", { ...heard, ...view }]]),
      onPlayLine,
      ...over,
    };
    return { ...render(<SpeakerRail {...props} />), props, onPlayLine };
  }

  it("quotes the line and names the voice through the shared naming path", async () => {
    vi.mocked(apiFetch)
      .mockResolvedValueOnce(jsonResponse({ ...enrollPlan, name: "Priya" }))
      .mockResolvedValueOnce(jsonResponse(data));
    const { props } = setupHeard();
    expect(screen.getByRole("note").textContent).toContain(
      "At 0:42 this voice says: \u201cHi, I'm Priya, I run the lab.\u201d",
    );
    fireEvent.click(screen.getByRole("button", { name: "It\u2019s Priya" }));
    await waitFor(() => expect(props.onLabelsChanged).toHaveBeenCalled());
    expect(apiFetch).toHaveBeenCalledTimes(2);
    expect(vi.mocked(apiFetch).mock.calls[0][0]).toBe(
      "/review/run/labels/SPEAKER_00/name-plan?token=token&display_name=Priya",
    );
    expect(vi.mocked(apiFetch).mock.calls[1][0]).toBe("/review/run/labels/SPEAKER_00/name");
    const body = new URLSearchParams(String(vi.mocked(apiFetch).mock.calls[1][1]?.body));
    expect(body.get("display_name")).toBe("Priya");
    expect(body.get("token")).toBe("token");
    // The same body typing the name and choosing Create sends, bound to the plan.
    expect([...body.keys()].sort()).toEqual(
      ["csrf_token", "display_name", "expected", "nonce", "token"],
    );
    expect(body.get("expected")).toBe("fp-enroll");
  });

  const plan = {
    runId: "run", label: "SPEAKER_00", name: "Priya", action: "name", speakerId: "v7",
    oldName: "Voice 7", placeholder: true, needsConfirmation: true,
    otherRecordings: [{ runId: "r2", title: "standup.wav", href: "/media/m2" }],
    assetRecordings: 0, fingerprint: "fp-1", undoSeconds: 3600,
  };

  it("renames a saved voice only after a confirm that names its other recordings", async () => {
    vi.mocked(apiFetch)
      .mockResolvedValueOnce(jsonResponse(plan))
      .mockResolvedValueOnce(jsonResponse(data));
    const { props } = setupHeard({ placeholder: true });
    fireEvent.click(screen.getByRole("button", { name: "It\u2019s Priya" }));
    const dialog = await screen.findByRole("dialog");
    expect(dialog.textContent).toContain("Voice 7 is also in 1 other recording:");
    expect(dialog.textContent).toContain("standup.wav");
    expect(dialog.textContent).toContain("You can undo this for 1 hour");
    expect(props.onLabelsChanged).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole("button", { name: "Name it Priya everywhere" }));
    await waitFor(() => expect(props.onLabelsChanged).toHaveBeenCalledOnce());
    const second = new URLSearchParams(String(vi.mocked(apiFetch).mock.calls[1][1]?.body));
    expect(second.get("expected")).toBe("fp-1");
    expect(screen.queryByRole("dialog")).toBeNull();
  });

  it("says it names the voice as shown here, never its stored name (#935)", () => {
    const shown = {
      ...labels[0], resolution: "auto_enroll", displayName: "Voice 6",
      speakerId: "p", speakerName: "Voice 1", unnamedSaved: true, savedFrom: null,
    };
    setupHeard({ placeholder: true }, { labelStates: [shown, ...labels.slice(1)] });
    const button = screen.getByRole("button", { name: "It\u2019s Priya" });
    expect(button.getAttribute("title")).toBe(
      "Names Voice 6 as Priya in every recording it is saved in. You can undo it.",
    );
  });

  it("writes nothing when the confirm is cancelled", async () => {
    vi.mocked(apiFetch).mockResolvedValueOnce(jsonResponse(plan));
    const { props } = setupHeard({ placeholder: true });
    fireEvent.click(screen.getByRole("button", { name: "It\u2019s Priya" }));
    await screen.findByRole("dialog");
    fireEvent.click(screen.getByRole("button", { name: "Cancel" }));
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
    expect(apiFetch).toHaveBeenCalledOnce();
    expect(props.onLabelsChanged).not.toHaveBeenCalled();
  });

  it("refuses a fresh plan that became a new person after the confirm", async () => {
    // Another tab named Voice 7 while the confirm was open: the rename the
    // operator said yes to became "make a new person", which they never saw.
    const fresh = { ...plan, action: "enroll", speakerId: null, placeholder: false,
      needsConfirmation: false, otherRecordings: [], fingerprint: "fp-3" };
    vi.mocked(apiFetch)
      .mockResolvedValueOnce(jsonResponse(plan))
      .mockRejectedValueOnce(new ApiError(409, "Changed.", "naming-plan", { plan: fresh }));
    const { props } = setupHeard({ placeholder: true });
    fireEvent.click(screen.getByRole("button", { name: "It\u2019s Priya" }));
    fireEvent.click(await screen.findByRole("button", { name: "Name it Priya everywhere" }));
    expect(await screen.findByText(CHANGED_AFTER_CONFIRM)).toBeTruthy();
    expect(apiFetch).toHaveBeenCalledTimes(2); // the plan and the refused write only
    expect(props.onLabelsChanged).not.toHaveBeenCalled();
    expect(screen.queryByRole("dialog")).toBeNull();
  });

  it("refuses a fresh rename of a voice another tab named meanwhile", async () => {
    // The other tab named Voice 7 "Carol": the same voice, but no longer a
    // placeholder, so sending it would overwrite Carol everywhere.
    const fresh = { ...plan, oldName: "Carol", placeholder: false, needsConfirmation: false,
      otherRecordings: [], fingerprint: "fp-4" };
    vi.mocked(apiFetch)
      .mockResolvedValueOnce(jsonResponse(plan))
      .mockRejectedValueOnce(new ApiError(409, "Changed.", "naming-plan", { plan: fresh }));
    const { props } = setupHeard({ placeholder: true });
    fireEvent.click(screen.getByRole("button", { name: "It\u2019s Priya" }));
    fireEvent.click(await screen.findByRole("button", { name: "Name it Priya everywhere" }));
    expect(await screen.findByText(CHANGED_AFTER_CONFIRM)).toBeTruthy();
    expect(apiFetch).toHaveBeenCalledTimes(2);
    expect(props.onLabelsChanged).not.toHaveBeenCalled();
  });

  it("sends a fresh no-op when the voice already has the confirmed name", async () => {
    // The other tab named it Priya too: nothing left to change, and no
    // "nothing was saved" for a name that is in place.
    const fresh = { ...plan, action: "noop", oldName: "Priya", placeholder: false,
      needsConfirmation: false, otherRecordings: [], fingerprint: "fp-5" };
    vi.mocked(apiFetch)
      .mockResolvedValueOnce(jsonResponse(plan))
      .mockRejectedValueOnce(new ApiError(409, "Changed.", "naming-plan", { plan: fresh }))
      .mockResolvedValueOnce(jsonResponse(data));
    const { props } = setupHeard({ placeholder: true });
    fireEvent.click(screen.getByRole("button", { name: "It\u2019s Priya" }));
    fireEvent.click(await screen.findByRole("button", { name: "Name it Priya everywhere" }));
    await waitFor(() => expect(props.onLabelsChanged).toHaveBeenCalledOnce());
    const third = new URLSearchParams(String(vi.mocked(apiFetch).mock.calls[2][1]?.body));
    expect(third.get("expected")).toBe("fp-5");
  });

  it("shows the fresh plan when it changed after the confirm", async () => {
    const fresh = { ...plan, fingerprint: "fp-2", otherRecordings: [
      ...plan.otherRecordings, { runId: "r3", title: "call.wav", href: "/media/m3" },
    ] };
    vi.mocked(apiFetch)
      .mockResolvedValueOnce(jsonResponse(plan))
      .mockRejectedValueOnce(new ApiError(409, "Changed.", "naming-plan", { plan: fresh }))
      .mockResolvedValueOnce(jsonResponse(data));
    const { props } = setupHeard({ placeholder: true });
    fireEvent.click(screen.getByRole("button", { name: "It\u2019s Priya" }));
    fireEvent.click(await screen.findByRole("button", { name: "Name it Priya everywhere" }));
    expect(await screen.findByText("Something changed since you looked. Check the list again.")).toBeTruthy();
    expect(screen.getByRole("dialog").textContent).toContain("call.wav");
    fireEvent.click(screen.getByRole("button", { name: "Name it Priya everywhere" }));
    await waitFor(() => expect(props.onLabelsChanged).toHaveBeenCalledOnce());
    const third = new URLSearchParams(String(vi.mocked(apiFetch).mock.calls[2][1]?.body));
    expect(third.get("expected")).toBe("fp-2");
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
    vi.mocked(apiFetch)
      .mockRejectedValueOnce(
        new ApiError(
          400,
          "Priya is already on your list of people. If this is them, choose Priya in the list instead.",
          null,
          { nameTaken: { speakerId: "p1", name: "Priya" } },
        ),
      )
      .mockResolvedValueOnce(jsonResponse(data));
    const { props } = setupHeard();
    fireEvent.click(screen.getByRole("button", { name: "It\u2019s Priya" }));
    expect(
      await screen.findByText(
        "Priya is already on your list of people. If this is them, choose Priya in the list instead.",
      ),
    ).toBeTruthy();
    // The refusal offers the person instead.
    fireEvent.click(screen.getByRole("button", { name: "Choose Priya" }));
    await waitFor(() => expect(props.onLabelsChanged).toHaveBeenCalledOnce());
    expect(vi.mocked(apiFetch).mock.calls[1][0]).toBe("/review/run/labels/SPEAKER_00/decision");
    const body = new URLSearchParams(String(vi.mocked(apiFetch).mock.calls[1][1]?.body));
    expect(body.get("speaker_id")).toBe("p1");
  });

  it("shows the line with no button when the name is taken", () => {
    setupHeard({ blocked: "name_taken" });
    expect(screen.getByRole("note").textContent).toContain("already on your list of people");
    expect(screen.queryByRole("button", { name: /It\u2019s Priya/ })).toBeNull();
  });

  it("offers no button to a read-only viewer", () => {
    setupHeard({}, { reviewToken: null, writable: false });
    expect(screen.getByText(/this voice says/)).toBeTruthy();
    expect(screen.queryByRole("button", { name: /It\u2019s Priya/ })).toBeNull();
  });
});

it("marks the saved voice when two voices read the same (#846)", () => {
  const saved = {
    ...labels[0], resolution: "auto_enroll", speakerId: "v2", speakerName: "Voice 2",
    displayName: "Voice 2 (saved voice)", displayQualifier: "saved voice",
  };
  render(
    <SpeakerRail
      runId="run" reviewToken="token" writable lineOwners={new Set<string>()} labelStates={[saved, labels[1]]}
      speakers={[]} onClaimLost={vi.fn()} onLabelsChanged={vi.fn()} claimCsrf="csrf"
    />,
  );
  expect(screen.getByText("Saved as Voice 2").parentElement?.textContent).toContain(
    "Saved as Voice 2 (saved voice)",
  );
});

it("keeps the qualifier off a suggested match's name (#846)", () => {
  const saved = {
    ...labels[0], resolution: "auto_enroll", speakerId: "v3", speakerName: "S3",
    candidateSpeakerId: "b", candidateSpeakerName: "Blair Roster", candidatePromptAllowed: true,
    displayName: "S3 (saved voice)", displayQualifier: "saved voice",
  };
  render(
    <SpeakerRail
      runId="run" reviewToken="token" writable lineOwners={new Set<string>()} labelStates={[saved, labels[1]]}
      speakers={[]} onClaimLost={vi.fn()} onLabelsChanged={vi.fn()} claimCsrf="csrf"
    />,
  );
  expect(screen.getByText("Possibly Blair Roster")).toBeTruthy();
  expect(document.body.textContent).not.toContain("Blair Roster (saved voice)");
});

it("names the someone-else box for what it does beside a suggestion (#872)", () => {
  const suggested = {
    ...labels[0], candidateSpeakerId: "b", candidateSpeakerName: "Blair",
    candidatePromptAllowed: true,
  };
  render(
    <SpeakerRail
      runId="run" reviewToken="token" writable lineOwners={new Set<string>()} labelStates={[suggested, labels[1]]}
      speakers={[]} onClaimLost={vi.fn()} onLabelsChanged={vi.fn()} claimCsrf="csrf"
    />,
  );
  expect(screen.getByRole("button", { name: "Confirm Blair" })).toBeTruthy();
  expect(screen.getByRole("button", { name: "Someone else for Voice 1, not Blair" })).toBeTruthy();
  expect(screen.queryByRole("button", { name: "Name this voice (Voice 1)" })).toBeNull();
});

it("counts the lines a merge moves, singular included (#872)", async () => {
  setup();
  fireEvent.click(screen.getByText("Are two of these voices the same person?"));
  fireEvent.click(screen.getByRole("checkbox", { name: /Voice 1/ }));
  fireEvent.click(screen.getByRole("checkbox", { name: /Voice 2/ }));
  fireEvent.click(screen.getByRole("button", { name: "Who they are" }));
  fireEvent.click(screen.getByRole("option", { name: "Alice" }));
  vi.mocked(apiFetch).mockResolvedValueOnce(jsonResponse({
    labels: labels.map((s) => s.label), speakerId: "alice", speakerName: "Alice",
    turnsMoved: 4, linesMoved: 1, expected: { SPEAKER_00: null, SPEAKER_01: null },
  }));
  fireEvent.click(screen.getByRole("button", { name: "Preview merge…" }));
  expect(await screen.findByText(/\(\s*1 line changes speaker\s*\)/)).toBeTruthy();
  expect(document.body.textContent).not.toMatch(/turns? moved/);
});

describe("a suggestion that is another recording's unnamed saved voice (#872)", () => {
  it("names the recording, not a bare Voice N that reads as this recording's", () => {
    const { props } = setup();
    cleanup();
    const suggested = {
      ...labels[0], candidatePromptAllowed: true, candidateSpeakerId: "placeholder-3",
      candidateSpeakerName: "Voice 3", candidateFromRecording: "e-5min.wav",
      band: "review", matchDecision: "accepted", matchSimilarity: 0.7,
    };
    render(<SpeakerRail {...props} labelStates={[suggested, labels[1]]} />);
    expect(screen.getByText("Possibly an unnamed voice from e-5min.wav")).toBeTruthy();
    const confirm = screen.getByRole("button", {
      name: "Confirm this match: an unnamed voice from e-5min.wav",
    });
    expect(confirm.textContent).toBe("Confirm this match");
    expect(screen.queryByRole("button", { name: "Confirm Voice 3" })).toBeNull();
    expect(screen.queryByText("Possibly Voice 3")).toBeNull();
  });
});

describe("a suggestion that is an unnamed voice with no recording to name (#935)", () => {
  function suggest(over: Partial<LabelStateShape>) {
    const { props } = setup();
    cleanup();
    const suggested = {
      ...labels[0], candidatePromptAllowed: true, candidateSpeakerId: "placeholder-9",
      candidateSpeakerName: "Voice 9", candidateFromRecording: null, candidateUnnamed: true,
      band: "review", matchDecision: "accepted", matchSimilarity: 0.7, ...over,
    };
    render(<SpeakerRail {...props} labelStates={[suggested, labels[1]]} />);
  }

  it("names a voice saved here by its local number, never the stored one", () => {
    suggest({ candidateLocalName: "Voice 2" });
    expect(screen.getByText("Possibly Voice 2")).toBeTruthy();
    expect(screen.getByRole("button", { name: "Confirm Voice 2" })).toBeTruthy();
    expect(screen.getAllByLabelText("Someone else for Voice 1, not Voice 2").length).toBeGreaterThan(0);
    expect(document.body.textContent).not.toContain("Voice 9");
  });

  it("reads a voice from a hidden recording as an unnamed voice", () => {
    suggest({ candidateLocalName: null });
    expect(screen.getByText("Possibly an unnamed voice")).toBeTruthy();
    const confirm = screen.getByRole("button", { name: "Confirm this match: an unnamed voice" });
    expect(confirm.textContent).toBe("Confirm this match");
    expect(
      screen.getAllByLabelText("Someone else for Voice 1, not an unnamed voice").length,
    ).toBeGreaterThan(0);
    expect(document.body.textContent).not.toContain("Voice 9");
  });
});

describe("refusals show in the card that caused them (#880)", () => {
  const refusal =
    "Voxint took no voice samples from this recording. This voice can't be saved as a new person, so choose someone already named instead.";
  function card(label: string): HTMLElement {
    return document.getElementById(`rail-voice-${label}`)!;
  }

  it("puts a naming refusal inside the card and resets its picker", async () => {
    vi.mocked(apiFetch)
      .mockResolvedValueOnce(jsonResponse(enrollPlan))
      .mockRejectedValueOnce(new ApiError(400, refusal, null, { reason: "no_samples_in_recording" }));
    setup();
    createSpeaker();
    const alert = await screen.findByRole("alert");
    expect(alert.textContent).toBe(refusal);
    expect(card("SPEAKER_00").contains(alert)).toBe(true);
    // The card starts over: no box stuck on Create "Bob", focus on its picker.
    expect(screen.queryByRole("option", { name: 'Create "Bob"' })).toBeNull();
    const picker = screen.getByRole("button", { name: "Name this voice (Voice 1)" });
    // The alert can render a frame before the picker takes focus.
    await waitFor(() => expect(document.activeElement).toBe(picker));
  });

  it("offers the person a taken name belongs to inside the card", async () => {
    vi.mocked(apiFetch)
      .mockResolvedValueOnce(jsonResponse(enrollPlan))
      .mockRejectedValueOnce(new ApiError(
        400, "Bob is already on your list of people. If this is them, choose Bob in the list instead.",
        null, { nameTaken: { speakerId: "b1", name: "Bob" } },
      ));
    setup();
    createSpeaker();
    const choose = await screen.findByRole("button", { name: "Choose Bob" });
    expect(card("SPEAKER_00").contains(choose)).toBe(true);
  });

  it("moves focus to the next voice after naming one from its card", async () => {
    const named = {
      ...labels[0], resolution: "human_assign", speakerId: "bob", speakerName: "Bob", displayName: "Bob",
    };
    vi.mocked(apiFetch)
      .mockResolvedValueOnce(jsonResponse(enrollPlan))
      .mockResolvedValueOnce(jsonResponse({ ...data, labels: [named, labels[1]] }));
    setup();
    createSpeaker();
    await waitFor(() => expect(document.activeElement).toBe(card("SPEAKER_01")));
  });

  it("moves focus to the next voice when naming by keyboard follows a mouse click (browser lane bug 2)", async () => {
    const named = {
      ...labels[0], resolution: "human_assign", speakerId: "bob", speakerName: "Bob", displayName: "Bob",
    };
    vi.mocked(apiFetch)
      .mockResolvedValueOnce(jsonResponse(enrollPlan))
      .mockResolvedValueOnce(jsonResponse({ ...data, labels: [named, labels[1]] }));
    setup();
    // Any earlier mouse press in the rail.
    const opener = screen.getByText("Are two of these voices the same person?");
    fireEvent.pointerDown(opener);
    fireEvent.click(opener);
    // Then the naming itself, by keyboard only.
    const trigger = screen.getByRole("button", { name: "Name this voice (Voice 1)" });
    trigger.focus();
    fireEvent.keyDown(trigger, { key: "Enter" });
    const box = await screen.findByRole("combobox");
    fireEvent.change(box, { target: { value: "Bob" } });
    fireEvent.keyDown(box, { key: "Enter" });
    await waitFor(() => expect(document.activeElement).toBe(card("SPEAKER_01")));
  });

  it("moves focus to the summary when no voice is left", async () => {
    const ruled = labels.map((s) => ({ ...s, resolution: "human_unknown" }));
    vi.mocked(apiFetch).mockResolvedValueOnce(jsonResponse({ ...data, labels: ruled }));
    setup();
    const cantTell = screen.getAllByRole("button", { name: "Can't tell" })[0];
    cantTell.focus();
    fireEvent.click(cantTell);
    await waitFor(() =>
      expect(document.activeElement?.classList.contains("rail-summary")).toBe(true),
    );
  });

  it("on a phone, focuses the summary without scrolling down to it (#880 delta D1)", async () => {
    // Stacked, the rail drops below the transcript once no voice needs you.
    vi.stubGlobal("matchMedia", (query: string) => ({
      matches: query === "(max-width: 48rem)", media: query,
      addEventListener: () => {}, removeEventListener: () => {},
    }));
    const focus = vi.spyOn(HTMLElement.prototype, "focus");
    try {
      const ruled = labels.map((s) => ({ ...s, resolution: "human_unknown" }));
      vi.mocked(apiFetch).mockResolvedValueOnce(jsonResponse({ ...data, labels: ruled }));
      setup();
      const cantTell = screen.getAllByRole("button", { name: "Can't tell" })[0];
      cantTell.focus();
      fireEvent.click(cantTell);
      await waitFor(() =>
        expect(document.activeElement?.classList.contains("rail-summary")).toBe(true),
      );
      const call = focus.mock.calls[focus.mock.contexts.findIndex(
        (el) => (el as HTMLElement).classList?.contains("rail-summary"),
      )];
      expect(call?.[0]).toEqual({ preventScroll: true });
    } finally {
      focus.mockRestore();
      vi.unstubAllGlobals();
    }
  });
});

describe("a voice with no voice sample (#880)", () => {
  function setupNoSample(sampleProblem: string, speakers = [{ id: "alice", displayName: "Alice" }]) {
    const states = [{ ...labels[0], sampleProblem }, labels[1]];
    render(<SpeakerRail
      runId="run" reviewToken="token" writable labelStates={states} lineOwners={new Set<string>()}
      speakers={speakers} onClaimLost={vi.fn()} onLabelsChanged={vi.fn()} claimCsrf="csrf"
    />);
  }

  it("says why up front and offers no Create", () => {
    setupNoSample("too_short");
    expect(screen.getByText(
      "Every turn of this voice is too short to take a voice sample from. This voice can't be saved as a new person, so choose someone already named, or choose Can't tell.",
    )).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Choose who this voice is (Voice 1)" }));
    fireEvent.change(screen.getByRole("combobox"), { target: { value: "Maria Chen" } });
    expect(screen.queryByRole("option", { name: 'Create "Maria Chen"' })).toBeNull();
    // The other voice can still be named.
    expect(screen.getByRole("button", { name: "Name this voice (Voice 2)" })).toBeTruthy();
  });

  it("drops the picker when nobody is named yet", () => {
    setupNoSample("no_samples_in_recording", []);
    expect(screen.getByText(
      "Voxint took no voice samples from this recording. This voice can't be saved as a new person. Choose Can't tell, or name another voice first and then choose that person here.",
    )).toBeTruthy();
    expect(screen.queryByRole("button", { name: "Choose who this voice is (Voice 1)" })).toBeNull();
  });

  it("offers naming another voice only when one can be named (delta D3)", () => {
    const states = [{ ...labels[0], sampleProblem: "too_short" }, { ...labels[1], sampleProblem: "too_short" }];
    render(<SpeakerRail
      runId="run" reviewToken="token" writable labelStates={states} lineOwners={new Set<string>()}
      speakers={[]} onClaimLost={vi.fn()} onLabelsChanged={vi.fn()} claimCsrf="csrf"
    />);
    const notes = screen.getAllByText(
      "Every turn of this voice is too short to take a voice sample from. This voice can't be saved as a new person, so choose Can't tell.",
    );
    expect(notes).toHaveLength(2);
    expect(screen.queryByText(/name another voice first/)).toBeNull();
  });
});

it("lays the merge voices out one per row, checkbox first (#880)", () => {
  setup();
  fireEvent.click(screen.getByText("Are two of these voices the same person?"));
  for (const name of [/Voice 1/, /Voice 2/]) {
    const box = screen.getByRole("checkbox", { name });
    const row = box.closest("label")!;
    expect(row.firstElementChild).toBe(box);
    expect(row.style.display).toBe("flex");
  }
});

it("moves focus to the next voice after a mouse decision, without scrolling (#893, #880 review L5)", async () => {
  const ruled = labels.map((s, i) => (i === 0 ? { ...s, resolution: "human_exclude" } : s));
  vi.mocked(apiFetch).mockResolvedValueOnce(jsonResponse({ ...data, labels: ruled }));
  const focus = vi.spyOn(HTMLElement.prototype, "focus");
  setup();
  const notPerson = screen.getAllByRole("button", { name: "Not a person" })[0];
  fireEvent.pointerDown(notPerson);
  fireEvent.click(notPerson);
  const next = () => document.getElementById("rail-voice-SPEAKER_01");
  await waitFor(() => expect(document.activeElement).toBe(next()));
  const call = focus.mock.calls[focus.mock.contexts.indexOf(next())];
  expect(call?.[0]).toEqual({ preventScroll: true });
  // Nothing scrolls under the pointer.
  expect(Element.prototype.scrollIntoView).not.toHaveBeenCalled();
});

describe("an auto-saved voice with no voice sample (browser lane bug 1)", () => {
  // Naming a placeholder renames it in place, so no sample is needed.
  const saved = {
    ...labels[0], resolution: "auto_enroll", speakerId: "v1", speakerName: "Voice 1",
    displayName: "Voice 1", sampleProblem: "no_sample",
    candidateSpeakerId: "b", candidateSpeakerName: "Blair", candidatePromptAllowed: true,
  };
  function renderSaved(placeholder: boolean) {
    render(
      <SpeakerRail
        runId="run" reviewToken="token" writable lineOwners={new Set<string>()} labelStates={[saved, labels[1]]}
        speakers={[{ id: "v1", displayName: "Voice 1", placeholder }, { id: "b", displayName: "Blair" }]}
        onClaimLost={vi.fn()} onLabelsChanged={vi.fn()} claimCsrf="csrf"
      />,
    );
  }

  it("offers a new name, with no no-sample note", () => {
    renderSaved(true);
    expect(document.querySelector(".rail-no-sample")).toBeNull();
    const card = document.getElementById("rail-voice-SPEAKER_00") ?? document.body;
    const trigger = Array.from(card.querySelectorAll<HTMLButtonElement>(".speaker-combobox-trigger"))[0];
    fireEvent.click(trigger);
    fireEvent.change(screen.getByRole("combobox"), { target: { value: "Priya" } });
    expect(screen.getByRole("option", { name: 'Create "Priya"' })).toBeTruthy();
  });

  it("still blocks Create when the saved voice is a real person's", () => {
    renderSaved(false);
    expect(document.querySelector(".rail-no-sample")).not.toBeNull();
  });
});

describe("a speakers-list voice that reads like a voice here (#880 browser lane)", () => {
  // SPEAKER_05 is this recording's Voice 6, saved as "Voice 1"; "q" is
  // another recording's unnamed voice stored as "Voice 6".
  const voice6 = {
    ...labels[0], label: "SPEAKER_05", displayName: "Voice 6", resolution: "auto_enroll",
    speakerId: "p", speakerName: "Voice 1", unnamedSaved: true,
  };
  const states: LabelStateShape[] = [...labels, voice6];
  const roster = [
    { id: "p", displayName: "Voice 1", placeholder: true },
    { id: "q", displayName: "Voice 6", placeholder: true },
    { id: "alice", displayName: "Alice" },
  ];
  const groups = [
    {
      heading: "In this recording",
      speakers: [{
        id: "p", displayName: "Voice 6", placeholder: true,
        hint: "saved as \u201cVoice 1\u201d", alias: "Voice 1",
      }],
    },
    { heading: "Named people", speakers: [{ id: "alice", displayName: "Alice" }] },
  ];
  function mount(labelStates: LabelStateShape[] = states) {
    const writeGuard = { busy: false, busyRef: { current: false }, setBusy: vi.fn() };
    const props: ComponentProps<typeof SpeakerRail> = {
      runId: "run", reviewToken: "token", writable: true, labelStates, lineOwners: new Set<string>(),
      speakers: roster, speakerGroups: groups,
      onClaimLost: vi.fn(), writeGuard, claimCsrf: "csrf", onLabelsChanged: vi.fn(),
    };
    render(<SpeakerRail {...props} />);
    return props;
  }
  const otherRow = () =>
    screen.getAllByRole("option").find((o) => o.textContent === "Voice 6 · in your speakers list")!;

  it("the assign toast names the target as its row read (B)", async () => {
    const undo = { kind: "decide" as const, decisionId: "dec-1", expiresAt: "2099-01-01T00:00:00Z" };
    const after = states.map((s) =>
      s.label === "SPEAKER_00"
        ? { ...s, resolution: "human_assign", speakerId: "q", speakerName: "Voice 6", unnamedSaved: true }
        : s);
    vi.mocked(apiFetch).mockResolvedValueOnce(jsonResponse({ ...data, labels: after, undo }));
    const props = mount();
    fireEvent.click(screen.getByRole("button", { name: "Name this voice (Voice 1)" }));
    fireEvent.change(screen.getByRole("combobox"), { target: { value: "Voice 6" } });
    fireEvent.click(otherRow());
    await act(async () => {});
    const adopted = vi.mocked(props.onLabelsChanged).mock.calls[0][0];
    expect(adopted.undo).toMatchObject({ summary: "Voice 1 is now Voice 6, in your speakers list." });
  });

  it("the merge toast names the target as the preview did (B)", async () => {
    const props = mount();
    fireEvent.click(screen.getByText("Are two of these voices the same person?"));
    fireEvent.click(screen.getByRole("checkbox", { name: /Voice 1/ }));
    fireEvent.click(screen.getByRole("checkbox", { name: /Voice 2/ }));
    fireEvent.click(screen.getByRole("button", { name: "Who they are" }));
    fireEvent.change(screen.getByRole("combobox"), { target: { value: "Voice 6" } });
    fireEvent.click(otherRow());
    expect(screen.getByRole("button", { name: "Who they are" }).textContent).toBe(
      "Voice 6 · in your speakers list",
    );
    vi.mocked(apiFetch).mockResolvedValueOnce(jsonResponse({
      labels: ["SPEAKER_00", "SPEAKER_01"], speakerId: "q", speakerName: "Voice 6",
      turnsMoved: 2, linesMoved: 2, expected: { SPEAKER_00: null, SPEAKER_01: null },
    }));
    fireEvent.click(screen.getByRole("button", { name: "Preview merge…" }));
    const confirm = await screen.findByRole("button", { name: "Confirm merge" });
    expect(screen.getByText(/Voice 6, in your speakers list/)).toBeTruthy();
    const undo = { kind: "merge" as const, mergeNonce: "n", expiresAt: "2099-01-01T00:00:00Z", speakerName: "Voice 6" };
    vi.mocked(apiFetch).mockResolvedValueOnce(jsonResponse({ ...data, labels: states, undo }));
    fireEvent.click(confirm);
    await act(async () => {});
    const adopted = vi.mocked(props.onLabelsChanged).mock.calls[0][0];
    expect(adopted.undo).toMatchObject({ speakerName: "Voice 6, in your speakers list" });
  });

  it("the settled row marks it too (B)", () => {
    const settled = {
      ...labels[0], resolution: "human_assign", speakerId: "q", speakerName: "Voice 6", displayName: "Voice 6",
    };
    mount([settled, labels[1], voice6]);
    const marks = screen.getAllByText(", in your speakers list");
    expect(marks).toHaveLength(1);
    expect(marks[0].parentElement?.textContent).toBe("Voice 6, in your speakers list");
  });

  it("a voice's own card does not offer the voice itself (C)", () => {
    const alice = { ...labels[0], resolution: "human_assign", speakerId: "alice", speakerName: "Alice", displayName: "Alice" };
    mount([alice, labels[1], voice6]);
    const card = screen.getByRole("heading", { name: /^Voice 1/ }).closest(".label-card") as HTMLElement;
    fireEvent.click(within(card).getByRole("button", { name: "Change" }));
    fireEvent.click(screen.getByRole("button", { name: "Reassign Voice 1" }));
    const options = screen.getAllByRole("option").map((o) => o.textContent);
    expect(options).not.toContain("Alice");
    expect(options).toContain("Voice 6 · saved as \u201cVoice 1\u201d");
  });
});

describe("focus after rail actions (#893)", () => {
  const voiceCard = (label: string) => document.getElementById(`rail-voice-${label}`);
  const heard = {
    label: "SPEAKER_00", name: "Priya", quote: { before: "Hi, I'm ", name: "Priya", after: "." },
    start: 4, segmentIndex: 0, blocked: null as HeardNameView["blocked"], placeholder: false,
  };
  const priya = labels.map((s) => (s.label === "SPEAKER_00"
    ? { ...s, resolution: "human_assign", speakerId: "priya", speakerName: "Priya", displayName: "Priya" }
    : s));

  it("moves to the next voice after It's Priya", async () => {
    vi.mocked(apiFetch)
      .mockResolvedValueOnce(jsonResponse({ ...enrollPlan, name: "Priya" }))
      .mockResolvedValueOnce(jsonResponse({ ...data, labels: priya }));
    render(<SpeakerRail
      runId="run" reviewToken="token" writable labelStates={labels} lineOwners={new Set<string>()}
      speakers={[]} onClaimLost={vi.fn()} onLabelsChanged={vi.fn()} claimCsrf="csrf"
      heardNames={new Map([["SPEAKER_00", heard]])}
    />);
    const its = screen.getByRole("button", { name: "It\u2019s Priya" });
    fireEvent.pointerDown(its);
    its.focus();
    fireEvent.click(its);
    await waitFor(() => expect(document.activeElement).toBe(voiceCard("SPEAKER_01")));
  });

  it("moves to the next voice after It's Priya renames a saved voice through the confirm", async () => {
    // Another recording uses Voice 7, so the confirm is shown (#935).
    const plan = {
      ...enrollPlan, name: "Priya", action: "name", speakerId: "v7", oldName: "Voice 7",
      placeholder: true, needsConfirmation: true, fingerprint: "fp-1", undoSeconds: 300,
      otherRecordings: [{ runId: "r2", title: "standup.wav", href: "/media/m2" }],
    };
    vi.mocked(apiFetch)
      .mockResolvedValueOnce(jsonResponse(plan))
      .mockResolvedValueOnce(jsonResponse({ ...data, labels: priya }));
    render(<SpeakerRail
      runId="run" reviewToken="token" writable labelStates={labels} lineOwners={new Set<string>()}
      speakers={[]} onClaimLost={vi.fn()} onLabelsChanged={vi.fn()} claimCsrf="csrf"
      heardNames={new Map([["SPEAKER_00", { ...heard, placeholder: true }]])}
    />);
    fireEvent.click(screen.getByRole("button", { name: "It\u2019s Priya" }));
    const confirm = await screen.findByRole("button", { name: "Name it Priya everywhere" });
    fireEvent.pointerDown(confirm);
    confirm.focus();
    fireEvent.click(confirm);
    await waitFor(() => expect(document.activeElement).toBe(voiceCard("SPEAKER_01")));
  });

  it("moves focus to the preview, then to the panel's heading after Confirm merge", async () => {
    const { props } = setup();
    const preview = screen.getByRole("button", { name: "Preview merge…" });
    // previewMerge() clicks Preview; keep focus where a click puts it.
    preview.focus();
    const confirm = await previewMerge();
    const shown = confirm.closest("[aria-live]");
    await waitFor(() => expect(document.activeElement).toBe(shown));
    expect(shown?.textContent).toContain("Merge Voice 1, Voice 2 → Alice");

    const merged = labels.map((s) => ({
      ...s, resolution: "human_assign", speakerId: "alice", speakerName: "Alice", displayName: "Alice",
    }));
    vi.mocked(apiFetch).mockResolvedValueOnce(jsonResponse({
      ...data, labels: merged,
      undo: { kind: "merge", mergeNonce: "m1", expiresAt: "2099-01-01T00:00:00Z", speakerName: "Alice", oldName: null },
    }));
    confirm.focus();
    fireEvent.click(confirm);
    const heading = screen.getByText("Are two of these voices the same person?").closest("summary");
    await waitFor(() => expect(document.activeElement).toBe(heading));
    // The toast names the voices it merged (#893 item 5).
    const adopted = vi.mocked(props.onLabelsChanged).mock.calls[0][0];
    expect(adopted.undo).toMatchObject({ kind: "merge", voices: ["Voice 1", "Voice 2"], speakerName: "Alice" });
  });
});

it("leaves focus where the operator moved it while a merge preview loads (#893)", async () => {
  setup();
  fireEvent.click(screen.getByText("Are two of these voices the same person?"));
  fireEvent.click(screen.getByRole("checkbox", { name: /Voice 1/ }));
  fireEvent.click(screen.getByRole("checkbox", { name: /Voice 2/ }));
  fireEvent.click(screen.getByRole("button", { name: "Who they are" }));
  fireEvent.click(screen.getByRole("option", { name: "Alice" }));
  let respond: (value: Response) => void = () => {};
  vi.mocked(apiFetch).mockReturnValueOnce(new Promise<Response>((r) => { respond = r; }));
  const previewButton = screen.getByRole("button", { name: "Preview merge…" });
  previewButton.focus();
  fireEvent.click(previewButton);
  // Meanwhile the operator tabs back to a checkbox.
  const box = screen.getByRole("checkbox", { name: /Voice 1/ });
  act(() => box.focus());
  await act(async () => {
    respond(jsonResponse({
      labels: labels.map((s) => s.label), speakerId: "alice", speakerName: "Alice",
      turnsMoved: 2, linesMoved: 2, expected: { SPEAKER_00: null, SPEAKER_01: null },
    }));
  });
  await screen.findByRole("button", { name: "Confirm merge" });
  expect(document.activeElement).toBe(box);
});

describe("on a phone, the rail shows one voice card (#893)", () => {
  const three = ["SPEAKER_00", "SPEAKER_01", "SPEAKER_02"].map((label, i) => ({
    ...labels[0], label, displayName: `Voice ${i + 1}`,
  }));
  const matched = {
    ...labels[0], label: "SPEAKER_03", displayName: "Alice", resolution: "grounded_cosine",
    speakerId: "alice", speakerName: "Alice",
  };
  function stack(matches: boolean) {
    vi.stubGlobal("matchMedia", (query: string) => ({
      matches: matches && query === "(max-width: 48rem)", media: query,
      addEventListener: () => {}, removeEventListener: () => {},
    }));
  }
  function renderRail(over: Partial<ComponentProps<typeof SpeakerRail>> = {}) {
    const props: ComponentProps<typeof SpeakerRail> = {
      runId: "run", reviewToken: "token", writable: true, labelStates: [...three, matched],
      lineOwners: new Set(three.map((s) => s.label)), speakers: [{ id: "alice", displayName: "Alice" }],
      onClaimLost: vi.fn(), onLabelsChanged: vi.fn(), claimCsrf: "csrf", onGoToLines: vi.fn(),
      ...over,
    };
    return { ...render(<SpeakerRail {...props} />), props };
  }
  const shownCards = () => [...document.querySelectorAll("[id^='rail-voice-SPEAKER']")].map((el) => el.id);

  it("folds the other cards and groups away behind one line and a button", () => {
    stack(true);
    renderRail();
    expect(shownCards()).toEqual(["rail-voice-SPEAKER_00"]);
    expect(screen.getByText("2 more voices need you.")).toBeTruthy();
    expect(screen.queryByText(/Matched automatically/)).toBeNull();
    expect(screen.queryByText("Are two of these voices the same person?")).toBeNull();
    const toggle = screen.getByRole("button", { name: "Show all voices" });
    fireEvent.click(toggle);
    expect(shownCards()).toEqual(["rail-voice-SPEAKER_00", "rail-voice-SPEAKER_01", "rail-voice-SPEAKER_02"]);
    expect(screen.getByText(/Matched automatically/)).toBeTruthy();
    expect(screen.getByText("Are two of these voices the same person?")).toBeTruthy();
    // The same button folds them again, and keeps focus.
    expect(screen.getByRole("button", { name: "Show fewer voices" })).toBe(toggle);
  });

  it("jumps to the lines from the folded rail", () => {
    stack(true);
    const { props } = renderRail();
    fireEvent.click(screen.getByRole("button", { name: "Go to the lines" }));
    expect(props.onGoToLines).toHaveBeenCalledOnce();
  });

  it("lets the editor own whether every card shows", () => {
    stack(true);
    const onShowAllVoices = vi.fn();
    renderRail({ showAllVoices: true, onShowAllVoices });
    expect(shownCards()).toHaveLength(3);
    fireEvent.click(screen.getByRole("button", { name: "Show fewer voices" }));
    expect(onShowAllVoices).toHaveBeenCalledWith(false);
  });

  it("says no other voice needs you when one card is left", () => {
    stack(true);
    renderRail({ labelStates: [three[0], matched] });
    expect(screen.getByText("No other voice needs you.")).toBeTruthy();
    expect(screen.getByRole("button", { name: "Show all voices" })).toBeTruthy();
  });

  it.each([
    ["several voices", 3],
    ["one voice", 1],
  ])("keeps a settled rail whole, with %s (it sits below the lines then)", (_name, count) => {
    stack(true);
    const settled = three.slice(0, count).map((s) => ({ ...s, resolution: "human_unknown" }));
    renderRail({ labelStates: settled });
    expect(screen.getByText("No voice needs you.")).toBeTruthy();
    // Every settled voice stays reachable, to change or undo its ruling.
    expect(screen.getByText(/Voices you settled/)).toBeTruthy();
    expect(screen.getAllByRole("button", { name: "Change" })).toHaveLength(count);
    expect(screen.queryByText(/more voices? needs? you/)).toBeNull();
    expect(screen.queryByRole("button", { name: /Show (all|fewer) voices/ })).toBeNull();
    expect(screen.queryByRole("button", { name: "Go to the lines" })).toBeNull();
  });

  it("shows the voice under review, and focuses the next one after a ruling", async () => {
    stack(true);
    const ruled = [{ ...three[0], resolution: "human_exclude" }, three[1], three[2], matched];
    vi.mocked(apiFetch).mockResolvedValueOnce(jsonResponse({ ...data, labels: ruled }));
    renderRail();
    fireEvent.click(screen.getByRole("button", { name: "Review voices" }));
    await waitFor(() => expect(document.activeElement?.id).toBe("rail-voice-SPEAKER_00"));
    expect(shownCards()).toEqual(["rail-voice-SPEAKER_00"]);
    const notPerson = screen.getByRole("button", { name: "Not a person" });
    notPerson.focus();
    fireEvent.keyDown(notPerson, { key: "Enter" });
    fireEvent.click(notPerson);
    await waitFor(() => expect(document.activeElement?.id).toBe("rail-voice-SPEAKER_01"));
    expect(shownCards()).toEqual(["rail-voice-SPEAKER_01"]);
    expect(screen.getByText(/Reviewing · 2 remaining/)).toBeTruthy();
  });

  it("moves focus to the card shown next after Not a person", async () => {
    stack(true);
    const ruled = [{ ...three[0], resolution: "human_exclude" }, three[1], three[2], matched];
    vi.mocked(apiFetch).mockResolvedValueOnce(jsonResponse({ ...data, labels: ruled }));
    renderRail();
    const notPerson = screen.getByRole("button", { name: "Not a person" });
    notPerson.focus();
    fireEvent.click(notPerson);
    await waitFor(() => expect(document.activeElement?.id).toBe("rail-voice-SPEAKER_01"));
    expect(shownCards()).toEqual(["rail-voice-SPEAKER_01"]);
    expect(screen.getByText("1 more voice needs you.")).toBeTruthy();
  });

  it("changes nothing on a wide screen", () => {
    stack(false);
    renderRail();
    expect(shownCards()).toHaveLength(3);
    expect(screen.queryByRole("button", { name: "Show all voices" })).toBeNull();
    expect(screen.queryByRole("button", { name: "Go to the lines" })).toBeNull();
    expect(screen.queryByText(/more voices need you/)).toBeNull();
  });
});

describe("the merge preview and an unnamed voice (#901)", () => {
  it("counts passages inside a line beside the lines", async () => {
    setup();
    fireEvent.click(screen.getByText("Are two of these voices the same person?"));
    fireEvent.click(screen.getByRole("checkbox", { name: /Voice 1/ }));
    fireEvent.click(screen.getByRole("checkbox", { name: /Voice 2/ }));
    fireEvent.click(screen.getByRole("button", { name: "Who they are" }));
    fireEvent.click(screen.getByRole("option", { name: "Alice" }));
    vi.mocked(apiFetch).mockResolvedValueOnce(jsonResponse({
      labels: labels.map((s) => s.label), speakerId: "alice", speakerName: "Alice",
      turnsMoved: 4, linesMoved: 0, passagesMoved: 1,
      expected: { SPEAKER_00: null, SPEAKER_01: null },
    }));
    fireEvent.click(screen.getByRole("button", { name: "Preview merge…" }));
    expect(
      await screen.findByText(/\(\s*1 passage inside a line changes speaker\s*\)/),
    ).toBeTruthy();
    expect(document.body.textContent).not.toMatch(/no line changes speaker/);
  });

  it("says an unnamed voice can't be kept when none of the ticked voices was saved", () => {
    setup();
    fireEvent.click(screen.getByText("Are two of these voices the same person?"));
    fireEvent.click(screen.getByRole("checkbox", { name: /Voice 1/ }));
    expect(screen.queryByText(/can't be kept as it is yet/)).toBeNull();
    fireEvent.click(screen.getByRole("checkbox", { name: /Voice 2/ }));
    expect(screen.getByText(/An unnamed voice can't be kept as it is yet/)).toBeTruthy();
    // Picking someone answers it, so the note goes (review M2).
    fireEvent.click(screen.getByRole("button", { name: "Who they are" }));
    fireEvent.click(screen.getByRole("option", { name: "Alice" }));
    expect(screen.queryByText(/can't be kept as it is yet/)).toBeNull();
  });

  it("offers an unnamed saved voice as Keep as Voice N", async () => {
    const saved = labels.map((s) =>
      s.label === "SPEAKER_00"
        ? { ...s, resolution: "auto_enroll", speakerId: "v1", speakerName: "Voice 1" }
        : s);
    const speakers = [
      { id: "v1", displayName: "Voice 1", placeholder: true },
      { id: "alice", displayName: "Alice" },
    ];
    render(
      <SpeakerRail
        runId="run" reviewToken="token" writable lineOwners={new Set<string>()} labelStates={saved}
        speakers={speakers} speakerGroups={groupSpeakers(speakers, saved, [])}
        onClaimLost={vi.fn()} onLabelsChanged={vi.fn()}
        writeGuard={{ busy: false, busyRef: { current: false }, setBusy: vi.fn() }}
      />,
    );
    fireEvent.click(screen.getByText("Are two of these voices the same person?"));
    fireEvent.click(screen.getByRole("checkbox", { name: /Voice 1/ }));
    fireEvent.click(screen.getByRole("checkbox", { name: /Voice 2/ }));
    expect(screen.queryByText(/can't be kept as it is yet/)).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "Who they are" }));
    fireEvent.click(screen.getByRole("option", { name: /^Voice 1\s*· keeps this voice unnamed$/ }));
    vi.mocked(apiFetch).mockResolvedValueOnce(jsonResponse({
      labels: saved.map((s) => s.label), speakerId: "v1", speakerName: "Voice 1",
      turnsMoved: 4, linesMoved: 2, passagesMoved: 0,
      expected: { SPEAKER_00: "auto", SPEAKER_01: null },
    }));
    fireEvent.click(screen.getByRole("button", { name: "Preview merge…" }));
    const keep = await screen.findByRole("button", { name: "Keep as Voice 1" });
    expect(screen.getByText(/→ Voice 1 \(\s*2 lines change speaker\s*\)/)).toBeTruthy();
    vi.mocked(apiFetch).mockResolvedValueOnce(jsonResponse({ ...data, labels: saved }));
    fireEvent.click(keep);
    await waitFor(() => expect(apiFetch).toHaveBeenCalledTimes(2));
    const body = new URLSearchParams(vi.mocked(apiFetch).mock.calls[1][1]?.body as string);
    expect(body.get("speaker_id")).toBe("v1");
    expect(body.get("display_name")).toBeNull();
  });
});

describe("the card's undo of a naming (#935)", () => {
  const named = (placeholder: boolean): LabelStateShape[] => [
    {
      ...labels[0],
      resolution: "human_assign",
      speakerId: "v7",
      speakerName: "Priya",
      displayName: "Priya",
      clearRuling: {
        decisionId: "d-1",
        blocked: "Your ruling named this voice. Use Undo naming to take it back.",
      },
      nameUndo: {
        eventId: "ev-7", expiresAt: "2099-01-01T14:05:00Z", oldName: placeholder ? "Voice 7" : "Pri",
        shownName: null, placeholder,
      },
    },
    labels[1],
  ];
  // The editor's channel: its fetchLabels is the guarded re-read.
  const fetchLabels = vi.fn<() => Promise<LabelsResult | null>>(async () => null);
  const channel: RematchChannel = {
    seen: () => 0, latest: () => 0, token: () => "token", generation: () => 0,
    subscribe: () => () => {}, adopt: vi.fn(), fetchLabels, note: vi.fn(), resync: vi.fn(),
  };
  function renderNamed(states: LabelStateShape[]) {
    fetchLabels.mockReset();
    fetchLabels.mockResolvedValue(null);
    const props: ComponentProps<typeof SpeakerRail> = {
      runId: "run", reviewToken: "token", writable: true, labelStates: states,
      lineOwners: new Set<string>(), speakers: [{ id: "alice", displayName: "Alice" }],
      onClaimLost: vi.fn(), claimCsrf: "csrf", onLabelsChanged: vi.fn(),
    };
    render(
      <RematchContext.Provider value={channel}>
        <SpeakerRail {...props} />
      </RematchContext.Provider>,
    );
    fireEvent.click(screen.getByText(/Voices you settled/));
    return props;
  }

  it("offers Undo naming until its time, from the labels, and posts the event", async () => {
    const props = renderNamed(named(true));
    const button = screen.getByRole("button", { name: /^Undo naming, until / });
    vi.mocked(apiFetch).mockResolvedValueOnce(jsonResponse(data));
    fireEvent.click(button);
    await waitFor(() => expect(props.onLabelsChanged).toHaveBeenCalled());
    const [url, init] = vi.mocked(apiFetch).mock.calls[0];
    expect(url).toBe("/review/run/undo/name");
    const body = new URLSearchParams(String(init?.body));
    expect(body.get("event_id")).toBe("ev-7");
    expect(body.get("csrf_token")).toBe("csrf");
    expect(body.get("token")).toBe("token");
  });

  it("says Undo rename for a person's rename", () => {
    renderNamed(named(false));
    expect(screen.getByRole("button", { name: "Undo rename" })).toBeTruthy();
    expect(screen.queryByRole("button", { name: /Undo naming/ })).toBeNull();
  });

  it("shows the server's reason on a refusal and reads the voices again", async () => {
    const props = renderNamed(named(true));
    const reason = "Can't undo: Priya was renamed again since.";
    vi.mocked(apiFetch).mockRejectedValueOnce(new ApiError(409, reason));
    fetchLabels.mockResolvedValueOnce({
      ...data, labels: named(true).map((s) => ({ ...s, nameUndo: null })),
    });
    fireEvent.click(screen.getByRole("button", { name: /^Undo naming, until / }));
    await waitFor(() => expect(props.onLabelsChanged).toHaveBeenCalled());
    expect(fetchLabels).toHaveBeenCalledOnce();
    expect(apiFetch).toHaveBeenCalledOnce(); // the undo; the re-read is the editor's
    expect(screen.getByText(reason)).toBeTruthy();
    expect(screen.queryByRole("button", { name: /^Undo naming/ })).toBeNull();
  });

  it("shows the deadline in UTC, as the Speakers page does", () => {
    renderNamed(named(true));
    expect(screen.getByRole("button", { name: "Undo naming, until 14:05 UTC" })).toBeTruthy();
  });

  it("offers the undo on a matched card too, after a reload (#935)", async () => {
    // Renamed from the popover: the label stays a voice match, so the card
    // sits under Matched automatically, not under Voices you settled.
    const matched: LabelStateShape[] = [
      {
        ...labels[0], resolution: "grounded_cosine", speakerId: "sam", speakerName: "Sam Lee",
        displayName: "Sam Lee", cosineGrounded: true, cosineSpeakerId: "sam",
        cosineSpeakerName: "Sam Lee",
        nameUndo: {
          eventId: "ev-8", expiresAt: "2099-01-01T14:05:00Z", oldName: "Sam", shownName: null,
          placeholder: false,
        },
      },
      labels[1],
    ];
    const props: ComponentProps<typeof SpeakerRail> = {
      runId: "run", reviewToken: "token", writable: true, labelStates: matched,
      lineOwners: new Set<string>(), speakers: [{ id: "sam", displayName: "Sam Lee" }],
      onClaimLost: vi.fn(), claimCsrf: "csrf", onLabelsChanged: vi.fn(),
    };
    render(<SpeakerRail {...props} />);
    fireEvent.click(screen.getByText(/Matched automatically/));
    vi.mocked(apiFetch).mockResolvedValueOnce(jsonResponse(data));
    fireEvent.click(screen.getByRole("button", { name: "Undo rename" }));
    await waitFor(() => expect(props.onLabelsChanged).toHaveBeenCalled());
    const [url, init] = vi.mocked(apiFetch).mock.calls[0];
    expect(url).toBe("/review/run/undo/name");
    expect(new URLSearchParams(String(init?.body)).get("event_id")).toBe("ev-8");
  });

  it("reads the voices again on a 400 refusal too, keeping other undo toasts", async () => {
    const props = renderNamed(named(true));
    const reason = "Can't undo: this name came from a merge. Undo the merge instead.";
    vi.mocked(apiFetch).mockRejectedValueOnce(new ApiError(400, reason));
    fetchLabels.mockResolvedValueOnce({
      ...data, labels: named(true).map((s) => ({ ...s, nameUndo: null })),
    });
    fireEvent.click(screen.getByRole("button", { name: /^Undo naming, until / }));
    await waitFor(() => expect(props.onLabelsChanged).toHaveBeenCalled());
    expect(fetchLabels).toHaveBeenCalledOnce();
    expect(vi.mocked(props.onLabelsChanged).mock.calls[0][1]).toMatchObject({ keepUndo: true });
    expect(screen.getByText(reason)).toBeTruthy();
    expect(screen.queryByRole("button", { name: /^Undo naming/ })).toBeNull();
  });

  it("drops an overtaken re-read after a refusal (null from the editor)", async () => {
    const props = renderNamed(named(true));
    const reason = "Can't undo: Priya was renamed again since.";
    vi.mocked(apiFetch).mockRejectedValueOnce(new ApiError(409, reason));
    fireEvent.click(screen.getByRole("button", { name: /^Undo naming, until / }));
    expect(await screen.findByText(reason)).toBeTruthy();
    await waitFor(() => expect(fetchLabels).toHaveBeenCalledOnce());
    await act(async () => {});
    expect(props.onLabelsChanged).not.toHaveBeenCalled();
    expect(apiFetch).toHaveBeenCalledOnce();
  });

  it("points the Change menu's clear at the undo while it lasts", () => {
    renderNamed(named(true));
    fireEvent.click(screen.getByRole("button", { name: "Change" }));
    expect((screen.getByRole("button", { name: "Clear my ruling" }) as HTMLButtonElement).disabled).toBe(true);
    expect(screen.getByText(/Use Undo naming to take it back/)).toBeTruthy();
  });
});

describe("clearing a settled voice's ruling (#901)", () => {
  const settled = (overrides: Partial<LabelStateShape> = {}): LabelStateShape[] => [
    {
      ...labels[0],
      resolution: "human_exclude",
      clearRuling: { decisionId: "d-1", blocked: null },
      ...overrides,
    },
    labels[1],
  ];
  function renderSettled(
    states: LabelStateShape[],
    extra: Partial<ComponentProps<typeof SpeakerRail>> = {},
  ) {
    const props: ComponentProps<typeof SpeakerRail> = {
      runId: "run", reviewToken: "token", writable: true, labelStates: states,
      lineOwners: new Set<string>(), speakers: [{ id: "alice", displayName: "Alice" }],
      onClaimLost: vi.fn(), claimCsrf: "csrf", onLabelsChanged: vi.fn(), ...extra,
    };
    render(<SpeakerRail {...props} />);
    fireEvent.click(screen.getByText(/Voices you settled/));
    fireEvent.click(screen.getByRole("button", { name: "Change" }));
    return props;
  }
  function confirmClear() {
    fireEvent.click(screen.getByRole("button", { name: "Clear my ruling" }));
    fireEvent.click(screen.getByRole("button", { name: "Clear ruling" }));
  }
  const sentNonces = () =>
    vi.mocked(apiFetch).mock.calls.map(([, init]) => new URLSearchParams(String(init?.body)).get("nonce"));

  it("asks first, then clears with the ruling it showed and no undo", async () => {
    const props = renderSettled(settled());
    vi.mocked(apiFetch).mockResolvedValueOnce(jsonResponse(data));
    fireEvent.click(screen.getByRole("button", { name: "Clear my ruling" }));
    expect(apiFetch).not.toHaveBeenCalled();
    expect(screen.getByText(
      "Clear your ruling on Voice 1? It goes back to needing review, and you can choose again any time.",
    )).toBeTruthy();
    expect(document.activeElement).toBe(screen.getByRole("button", { name: "Keep it" }));
    fireEvent.click(screen.getByRole("button", { name: "Clear ruling" }));
    await waitFor(() => expect(props.onLabelsChanged).toHaveBeenCalled());
    const [url, init] = vi.mocked(apiFetch).mock.calls[0];
    expect(url).toBe("/review/run/labels/SPEAKER_00/clear");
    const body = new URLSearchParams(String(init?.body));
    expect(body.get("decision_id")).toBe("d-1");
    expect(body.get("csrf_token")).toBe("csrf");
    expect(body.get("token")).toBe("token");
    expect(vi.mocked(props.onLabelsChanged).mock.calls[0][0].undo).toBeUndefined();
  });

  it("says the voice goes back to its machine match when it has one", () => {
    renderSettled(settled({ cosineGrounded: true, cosineSpeakerId: "alice", cosineSpeakerName: "Alice" }));
    fireEvent.click(screen.getByRole("button", { name: "Clear my ruling" }));
    expect(screen.getByText(/It goes back to how Voxint matched it, and you can choose again/)).toBeTruthy();
  });

  it("names the auto-saved voice it goes back to", () => {
    renderSettled(settled({
      clearRuling: { decisionId: "d-1", blocked: null, autoSaved: true, returnsTo: "Ada Roster" },
    }));
    fireEvent.click(screen.getByRole("button", { name: "Clear my ruling" }));
    expect(screen.getByText(
      "Clear your ruling on Voice 1? It goes back to Voxint's match, Ada Roster, and you can choose again any time.",
    )).toBeTruthy();
  });

  it("says it goes back to the saved voice when that voice has no name yet", () => {
    renderSettled(settled({
      clearRuling: { decisionId: "d-1", blocked: null, autoSaved: true, returnsTo: null },
    }));
    fireEvent.click(screen.getByRole("button", { name: "Clear my ruling" }));
    expect(screen.getByText(/It goes back to the voice Voxint saved automatically, and/)).toBeTruthy();
  });

  it("writes nothing when the operator keeps the ruling", () => {
    renderSettled(settled());
    fireEvent.click(screen.getByRole("button", { name: "Clear my ruling" }));
    fireEvent.click(screen.getByRole("button", { name: "Keep it" }));
    expect(screen.queryByRole("button", { name: "Clear ruling" })).toBeNull();
    expect(apiFetch).not.toHaveBeenCalled();
  });

  it("shows the item off, with the reason, when the server would refuse", () => {
    const reason = "Can't clear this ruling. Your ruling came from merging voices.";
    renderSettled(settled({
      resolution: "human_assign", speakerId: "alice", speakerName: "Alice",
      clearRuling: { decisionId: "d-1", blocked: reason },
    }));
    const button = screen.getByRole("button", { name: "Clear my ruling" }) as HTMLButtonElement;
    expect(button.disabled).toBe(true);
    expect(screen.getByText(reason)).toBeTruthy();
    expect(button.getAttribute("aria-describedby")).toBe("clear-reason-SPEAKER_00");
  });

  it("offers no clear on a voice without a ruling of yours", () => {
    renderSettled(settled({ clearRuling: null }));
    expect(screen.queryByRole("button", { name: "Clear my ruling" })).toBeNull();
  });

  it("shows the server's refusal in the card", async () => {
    renderSettled(settled());
    vi.mocked(apiFetch).mockRejectedValueOnce(
      new ApiError(409, "This voice was changed since the page showed it. Reload the page and try again."),
    );
    confirmClear();
    expect(await screen.findByText(/This voice was changed since the page showed it/)).toBeTruthy();
  });

  it("keeps focus on the cleared voice, wherever its card lands", async () => {
    renderSettled(settled());
    vi.mocked(apiFetch).mockResolvedValueOnce(jsonResponse(data));
    confirmClear();
    await waitFor(() =>
      expect(document.activeElement?.getAttribute("data-voice-heading")).toBe("SPEAKER_00"),
    );
  });

  it("does not play another voice when a review is running", async () => {
    const onHearVoice = vi.fn();
    vi.stubGlobal("matchMedia", () => ({ matches: false, addEventListener: () => {}, removeEventListener: () => {} }));
    renderSettled(settled(), {
      onHearVoice, hearableLabels: new Set(["SPEAKER_00", "SPEAKER_01"]),
    });
    fireEvent.click(screen.getByRole("button", { name: "Review voices" }));
    expect(onHearVoice.mock.calls).toEqual([["SPEAKER_01"]]);
    vi.mocked(apiFetch).mockResolvedValueOnce(jsonResponse(data));
    confirmClear();
    await waitFor(() =>
      expect(document.activeElement?.getAttribute("data-voice-heading")).toBe("SPEAKER_00"),
    );
    expect(onHearVoice.mock.calls).toEqual([["SPEAKER_01"]]);
    // The review stays on Voice 2, now second in the list.
    expect(screen.getByText(/Reviewing · 2 remaining/)).toBeTruthy();
    const reviewed = document.querySelector(".rail-review-focus");
    expect(reviewed?.getAttribute("id")).toContain("SPEAKER_01");
  });

  it("sends a fresh nonce after the server refused the clear", async () => {
    renderSettled(settled());
    vi.mocked(apiFetch).mockRejectedValueOnce(new ApiError(409, "This voice was changed since."));
    confirmClear();
    expect(await screen.findByText("This voice was changed since.")).toBeTruthy();
    vi.mocked(apiFetch).mockResolvedValueOnce(jsonResponse(data));
    confirmClear();
    await waitFor(() => expect(apiFetch).toHaveBeenCalledTimes(2));
    const [first, second] = sentNonces();
    expect(second).not.toBe(first);
  });

  it("retries a clear whose response was lost with the same nonce", async () => {
    const props = renderSettled(settled());
    vi.mocked(apiFetch).mockRejectedValueOnce(new TypeError("Failed to fetch"));
    confirmClear();
    expect(await screen.findByText("Could not clear this ruling.")).toBeTruthy();
    vi.mocked(apiFetch).mockResolvedValueOnce(jsonResponse(data));
    confirmClear();
    await waitFor(() => expect(props.onLabelsChanged).toHaveBeenCalled());
    const [first, second] = sentNonces();
    expect(first).toBeTruthy();
    expect(second).toBe(first);
  });
});

describe("same voice? (slice 9)", () => {
  const settled = {
    ...labels[0], resolution: "auto_enroll", speakerId: "v1", speakerName: "Voice 1",
  };
  function renderWith(open: LabelStateShape) {
    render(
      <SpeakerRail
        runId="run" reviewToken="token" writable lineOwners={new Set<string>()}
        labelStates={[settled, open]} speakers={[]} onClaimLost={vi.fn()}
        onLabelsChanged={vi.fn()} claimCsrf="csrf" onHearVoice={vi.fn()}
        hearableLabels={new Set(["SPEAKER_00", "SPEAKER_01"])}
      />,
    );
  }

  it("gives the voice to the voice it sounds like in one click", async () => {
    renderWith({
      ...labels[1],
      sameVoiceAs: { label: "SPEAKER_00", displayName: "Voice 1", speakerId: "v1", similarity: 0.67 },
    });
    expect(screen.getByText(/This sounds like Voice 1, another voice in this recording/)).toBeTruthy();
    vi.mocked(apiFetch).mockResolvedValueOnce(jsonResponse(data));
    fireEvent.click(screen.getByRole("button", { name: /^Same voice as Voice 1/ }));
    await waitFor(() => expect(apiFetch).toHaveBeenCalled());
    const [url, init] = vi.mocked(apiFetch).mock.calls[0];
    expect(url).toBe("/review/run/labels/SPEAKER_01/decision");
    const sent = new URLSearchParams(String(init?.body));
    expect(sent.get("action")).toBe("assign");
    expect(sent.get("speaker_id")).toBe("v1");
  });

  it("points at the merge panel when neither voice is settled", () => {
    renderWith({
      ...labels[1],
      sameVoiceAs: { label: "SPEAKER_00", displayName: "Voice 1", speakerId: null, similarity: 0.67 },
    });
    expect(screen.getByText(/name them together/)).toBeTruthy();
    expect(screen.queryByRole("button", { name: /^Same voice as/ })).toBeNull();
    expect(screen.getByRole("button", { name: "Hear Voice 1" })).toBeTruthy();
  });

  it("offers no hear button when the partner can't be heard", () => {
    render(
      <SpeakerRail
        runId="run" reviewToken="token" writable lineOwners={new Set<string>()}
        labelStates={[settled, {
          ...labels[1],
          sameVoiceAs: { label: "SPEAKER_00", displayName: "Voice 1", speakerId: "v1", similarity: 0.67 },
        }]} speakers={[]} onClaimLost={vi.fn()}
        onLabelsChanged={vi.fn()} claimCsrf="csrf" onHearVoice={vi.fn()}
        hearableLabels={new Set(["SPEAKER_01"])}
      />,
    );
    expect(screen.queryByRole("button", { name: "Hear Voice 1" })).toBeNull();
    expect(screen.getByRole("button", { name: /^Same voice as Voice 1/ })).toBeTruthy();
  });

  it("keeps one button when Confirm already offers the same person", () => {
    renderWith({
      ...labels[1], candidatePromptAllowed: true, band: "possible",
      candidateSpeakerId: "v1", candidateSpeakerName: "Voice 1",
      sameVoiceAs: { label: "SPEAKER_00", displayName: "Voice 1", speakerId: "v1", similarity: 0.67 },
    });
    expect(screen.getByText(/This sounds like Voice 1/)).toBeTruthy();
    expect(screen.queryByRole("button", { name: /^Same voice as/ })).toBeNull();
  });

  it("says where the panel is when the rail is folded", () => {
    expect(sameVoiceText(
      { label: "SPEAKER_00", displayName: "Voice 1", speakerId: null, similarity: 0.7 }, false,
    )).toContain('choose "Show all voices", then choose both');
  });

  it("shows nothing without a suggestion", () => {
    renderWith(labels[1]);
    expect(screen.queryByText(/This sounds like/)).toBeNull();
  });
});

describe("Name the voices (slice 10)", () => {
  // Two voices Voxint saved by itself as "Voice 3"/"Voice 4", plus one matched
  // to Alice: nothing needs a ruling, but two still read "Voice N".
  const saved = (label: string, id: string, name: string): LabelStateShape => ({
    ...labels[0], label, displayName: name, resolution: "auto_enroll",
    speakerId: id, speakerName: name, unnamedSaved: true, savedFrom: null,
  });
  const states: LabelStateShape[] = [
    saved("SPEAKER_00", "v3", "Voice 3"),
    saved("SPEAKER_01", "v4", "Voice 4"),
    { ...labels[0], label: "SPEAKER_02", displayName: "Alice", resolution: "grounded_cosine",
      speakerId: "alice", speakerName: "Alice" },
  ];
  const speakers = [
    { id: "alice", displayName: "Alice" },
    { id: "v3", displayName: "Voice 3", placeholder: true },
    { id: "v4", displayName: "Voice 4", placeholder: true },
  ];
  function setupToName(over: Partial<ComponentProps<typeof SpeakerRail>> = {}) {
    const onHearVoice = vi.fn();
    const props: ComponentProps<typeof SpeakerRail> = {
      runId: "run", reviewToken: "token", writable: true, labelStates: states,
      lineOwners: new Set(["SPEAKER_00", "SPEAKER_01", "SPEAKER_02"]),
      hearableLabels: new Set(["SPEAKER_00", "SPEAKER_01"]),
      speakers, onClaimLost: vi.fn(), onLabelsChanged: vi.fn(), claimCsrf: "csrf",
      onHearVoice,
      ...over,
    };
    return { ...render(<SpeakerRail {...props} />), props, onHearVoice };
  }
  const group = () => screen.getByRole("region", { name: /Name the voices/ });

  it("lists unnamed saved voices apart from the matched ones, open, and says so", () => {
    setupToName();
    expect(document.querySelector(".rail-summary")?.textContent).toBe(
      "No voice needs you. 2 saved voices can be named.",
    );
    expect(group().textContent).toContain("Name the voices (2)");
    expect(group().textContent).toContain("This is optional.");
    const inGroup = within(group());
    expect(inGroup.getByRole("button", { name: "Name this voice (Voice 1)" })).toBeTruthy();
    expect(inGroup.getByRole("button", { name: "Name this voice (Voice 2)" })).toBeTruthy();
    // Alice stays under Matched automatically, alone.
    expect(screen.getByText(/Matched automatically/).textContent).toContain("(1)");
    expect(inGroup.queryByText("Alice")).toBeNull();
    // Never the stored "Voice 3" (#935): both voices were saved here.
    expect(inGroup.getAllByText("No name yet")).toHaveLength(2);
    expect(inGroup.queryByText(/Saved as Voice/)).toBeNull();
  });

  it("says where a voice was saved when that is another recording (#935)", () => {
    setupToName({
      labelStates: [
        { ...states[0], savedFrom: "Voice 2 in e-5min.wav" },
        { ...states[1], resolution: "grounded_cosine", savedFrom: "Voice 1 in talk.wav" },
        states[2],
      ],
    });
    const inGroup = within(group());
    expect(inGroup.getByText("Same voice as Voice 2 in e-5min.wav")).toBeTruthy();
    expect(inGroup.getByText("Same voice as Voice 1 in talk.wav")).toBeTruthy();
  });

  it("says a voice matched to an unnamed saved voice was matched, not saved", () => {
    setupToName({
      labelStates: [
        { ...states[0], resolution: "grounded_cosine" },
        states[2],
      ],
    });
    expect(within(group()).getByText("Matched to a voice with no name yet")).toBeTruthy();
    expect(within(group()).getByText("voice match")).toBeTruthy();
  });

  it("shows one card for two voices on the same saved voice, and neither under Matched", () => {
    setupToName({
      labelStates: [states[0], { ...states[1], speakerId: "v3", speakerName: "Voice 3" }, states[2]],
    });
    expect(group().textContent).toContain("Name the voices (1)");
    expect(screen.getByText(/Matched automatically/).textContent).toContain("(1)");
  });

  it("plays the voice from its card", () => {
    const { onHearVoice } = setupToName();
    fireEvent.click(within(group()).getAllByRole("button", { name: "Hear this voice" })[0]);
    expect(onHearVoice).toHaveBeenCalledWith("SPEAKER_00");
  });

  it("names a voice no other recording uses straight away, with the plan's fingerprint", async () => {
    // Nothing outside this recording changes, and the card's undo takes it
    // back, so no confirm is shown (#935). The server still checks the plan.
    const rename = {
      runId: "run", label: "SPEAKER_00", name: "Priya", action: "name", speakerId: "v3",
      oldName: "Voice 3", placeholder: true, needsConfirmation: true, otherRecordings: [],
      assetRecordings: 0, fingerprint: "fp-r", undoSeconds: 300,
    };
    vi.mocked(apiFetch)
      .mockResolvedValueOnce(jsonResponse(rename))
      .mockResolvedValueOnce(jsonResponse(data));
    const { props } = setupToName();
    fireEvent.click(within(group()).getByRole("button", { name: "Name this voice (Voice 1)" }));
    fireEvent.change(screen.getByRole("combobox"), { target: { value: "Priya" } });
    fireEvent.click(screen.getByRole("option", { name: 'Create "Priya"' }));
    await waitFor(() => expect(props.onLabelsChanged).toHaveBeenCalledOnce());
    expect(screen.queryByRole("dialog")).toBeNull();
    const body = new URLSearchParams(String(vi.mocked(apiFetch).mock.calls[1][1]?.body));
    expect(body.get("expected")).toBe("fp-r");
  });

  it("names a voice other recordings use through the shared rename, with its confirm", async () => {
    const rename = {
      runId: "run", label: "SPEAKER_00", name: "Priya", action: "name", speakerId: "v3",
      oldName: "Voice 3", placeholder: true, needsConfirmation: true,
      otherRecordings: [{ runId: "r2", title: "standup.wav", href: "/media/m2" }],
      assetRecordings: 0, fingerprint: "fp-r", undoSeconds: 300,
    };
    vi.mocked(apiFetch)
      .mockResolvedValueOnce(jsonResponse(rename))
      .mockResolvedValueOnce(jsonResponse(data));
    const { props } = setupToName();
    fireEvent.click(within(group()).getByRole("button", { name: "Name this voice (Voice 1)" }));
    fireEvent.change(screen.getByRole("combobox"), { target: { value: "Priya" } });
    fireEvent.click(screen.getByRole("option", { name: 'Create "Priya"' }));
    await screen.findByRole("dialog");
    expect(vi.mocked(apiFetch).mock.calls[0][0]).toBe(
      "/review/run/labels/SPEAKER_00/name-plan?token=token&display_name=Priya",
    );
    expect(props.onLabelsChanged).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole("button", { name: /Name it Priya/ }));
    await waitFor(() => expect(props.onLabelsChanged).toHaveBeenCalledOnce());
    const body = new URLSearchParams(String(vi.mocked(apiFetch).mock.calls[1][1]?.body));
    expect(body.get("expected")).toBe("fp-r");
  });

  it("moves focus to the next voice to name once one is named", async () => {
    const named: LabelStateShape[] = [
      { ...states[0], displayName: "Priya", speakerName: "Priya" },
      states[1],
      states[2],
    ];
    vi.mocked(apiFetch)
      .mockResolvedValueOnce(jsonResponse({ ...enrollPlan, label: "SPEAKER_00", name: "Priya" }))
      .mockResolvedValueOnce(jsonResponse({
        ...data, labels: named,
        speakers: [speakers[0], { id: "v3", displayName: "Priya", placeholder: false }, speakers[2]],
      }));
    const { rerender, props } = setupToName();
    fireEvent.click(within(group()).getByRole("button", { name: "Name this voice (Voice 1)" }));
    fireEvent.change(screen.getByRole("combobox"), { target: { value: "Priya" } });
    fireEvent.click(screen.getByRole("option", { name: 'Create "Priya"' }));
    await waitFor(() => expect(props.onLabelsChanged).toHaveBeenCalledOnce());
    // The editor passes the fresh speakers back down, as MediaEditor does.
    rerender(
      <SpeakerRail
        {...props}
        speakers={[speakers[0], { id: "v3", displayName: "Priya" }, speakers[2]]}
      />,
    );
    await waitFor(() =>
      expect(document.activeElement).toBe(
        within(group()).getByRole("button", { name: "Name this voice (Voice 2)" }),
      ),
    );
    expect(group().textContent).toContain("Name the voices (1)");
  });

  it("shows no group to a reader who can't write", () => {
    setupToName({ writable: false, reviewToken: null });
    expect(screen.queryByRole("region", { name: /Name the voices/ })).toBeNull();
    expect(screen.getByText(/Matched automatically/).textContent).toContain("(3)");
  });

  it("leaves a voice no line shows under Matched automatically", () => {
    setupToName({ lineOwners: new Set(["SPEAKER_01", "SPEAKER_02"]) });
    expect(group().textContent).toContain("Name the voices (1)");
    expect(within(group()).queryByRole("button", { name: "Name this voice (Voice 1)" })).toBeNull();
  });
});

describe("re-match sequence (#935)", () => {
  // A channel like the editor's: stable, its newest sequence a getter with
  // subscribers.
  function fakeChannel(seen: number) {
    let latest = seen;
    const listeners = new Set<() => void>();
    let generation = 0;
    const channel: RematchChannel = {
      seen: () => seen, latest: () => latest, token: () => "token", generation: () => generation,
      subscribe: (listener) => {
        listeners.add(listener);
        return () => {
          listeners.delete(listener);
        };
      },
      // An adoption moves the generation, as the editor's does.
      adopt: vi.fn(() => {
        generation += 1;
      }),
      fetchLabels: vi.fn(async () => null), note: vi.fn(), resync: vi.fn(),
    };
    const setLatest = (seq: number) => {
      latest = seq;
      for (const listener of listeners) listener();
    };
    return { channel, setLatest };
  }
  function setupSeq(seen = 4) {
    const writeGuard = { busy: false, busyRef: { current: false }, setBusy: vi.fn() };
    const props: ComponentProps<typeof SpeakerRail> = {
      runId: "run", reviewToken: "token", writable: true, labelStates: labels, lineOwners: new Set<string>(),
      speakers: [{ id: "alice", displayName: "Alice" }],
      onClaimLost: vi.fn(), writeGuard, claimCsrf: "csrf", onLabelsChanged: vi.fn(),
    };
    const { channel, setLatest } = fakeChannel(seen);
    const view = render(
      <RematchContext.Provider value={channel}>
        <SpeakerRail {...props} />
      </RematchContext.Provider>,
    );
    return { ...view, props, channel, renderAt: (latest: number) => act(() => setLatest(latest)) };
  }
  const bodyOf = (call: number) =>
    new URLSearchParams(String(vi.mocked(apiFetch).mock.calls[call][1]?.body));

  it("sends the labels' sequence with a decision", async () => {
    vi.mocked(apiFetch).mockResolvedValueOnce(jsonResponse(data));
    const { props } = setupSeq();
    fireEvent.click(screen.getAllByRole("button", { name: "Can't tell" })[0]);
    await waitFor(() => expect(props.onLabelsChanged).toHaveBeenCalled());
    expect(bodyOf(0).get("rematch_seen")).toBe("4");
  });

  it("confirms a merge with its preview's sequence", async () => {
    // The preview was asked and answered at 4; a later page sequence does
    // not move what Confirm posts.
    setupSeq(4);
    fireEvent.click(screen.getByText("Are two of these voices the same person?"));
    fireEvent.click(screen.getByRole("checkbox", { name: /Voice 1/ }));
    fireEvent.click(screen.getByRole("checkbox", { name: /Voice 2/ }));
    fireEvent.click(screen.getByRole("button", { name: "Who they are" }));
    fireEvent.click(screen.getByRole("option", { name: "Alice" }));
    vi.mocked(apiFetch).mockResolvedValueOnce(jsonResponse({
      labels: labels.map((s) => s.label), speakerId: "alice", speakerName: "Alice",
      turnsMoved: 2, linesMoved: 2, expected: { SPEAKER_00: null, SPEAKER_01: null }, rematchSeq: 4,
    })).mockResolvedValueOnce(jsonResponse(data));
    fireEvent.click(screen.getByRole("button", { name: "Preview merge…" }));
    fireEvent.click(await screen.findByRole("button", { name: "Confirm merge" }));
    await waitFor(() => expect(apiFetch).toHaveBeenCalledTimes(2));
    expect(bodyOf(0).get("rematch_seen")).toBe("4");
    expect(bodyOf(1).get("rematch_seen")).toBe("4");
  });

  it("refuses a merge preview answered at another sequence than it was asked at", async () => {
    const { channel } = setupSeq(4);
    const fresh = { ...data, rematchSeq: 5 };
    vi.mocked(channel.fetchLabels).mockResolvedValueOnce(fresh);
    fireEvent.click(screen.getByText("Are two of these voices the same person?"));
    fireEvent.click(screen.getByRole("checkbox", { name: /Voice 1/ }));
    fireEvent.click(screen.getByRole("checkbox", { name: /Voice 2/ }));
    fireEvent.click(screen.getByRole("button", { name: "Who they are" }));
    fireEvent.click(screen.getByRole("option", { name: "Alice" }));
    vi.mocked(apiFetch).mockResolvedValueOnce(jsonResponse({
      labels: labels.map((s) => s.label), speakerId: "alice", speakerName: "Alice",
      turnsMoved: 2, linesMoved: 2, expected: { SPEAKER_00: null, SPEAKER_01: null }, rematchSeq: 5,
    }));
    fireEvent.click(screen.getByRole("button", { name: "Preview merge…" }));

    await waitFor(() => expect(channel.adopt).toHaveBeenCalledWith(fresh, { refused: true, whole: true }));
    expect(screen.queryByRole("button", { name: "Confirm merge" })).toBeNull();
    expect(apiFetch).toHaveBeenCalledOnce();
  });

  it("reads the run again when a preview's adoption drops a write's answer", async () => {
    const { channel } = setupSeq(4);
    let failPreview: (e: unknown) => void = () => {};
    let answerDecide: (r: Response) => void = () => {};
    fireEvent.click(screen.getByText("Are two of these voices the same person?"));
    fireEvent.click(screen.getByRole("checkbox", { name: /Voice 1/ }));
    fireEvent.click(screen.getByRole("checkbox", { name: /Voice 2/ }));
    fireEvent.click(screen.getByRole("button", { name: "Who they are" }));
    fireEvent.click(screen.getByRole("option", { name: "Alice" }));
    vi.mocked(apiFetch)
      .mockReturnValueOnce(new Promise<Response>((_resolve, reject) => { failPreview = reject; }))
      .mockReturnValueOnce(new Promise<Response>((resolve) => { answerDecide = resolve; }));
    fireEvent.click(screen.getByRole("button", { name: "Preview merge…" }));
    await waitFor(() => expect(apiFetch).toHaveBeenCalledOnce());
    // The preview is not a write: a decision goes out while it is.
    fireEvent.click(screen.getAllByRole("button", { name: "Can't tell" })[0]);
    await waitFor(() => expect(apiFetch).toHaveBeenCalledTimes(2));

    // The preview's refusal adopts fresh labels, so the decision's answer
    // describes older ones and is dropped. It was saved, though: the editor
    // must read the run again rather than lose it.
    await act(async () => {
      failPreview(new ApiError(409, "moved", "rematched", { ...data, rematchSeq: 5 }));
    });
    await act(async () => {
      answerDecide(jsonResponse({ ...data, rematchSeq: 4 }));
    });
    expect(channel.resync).toHaveBeenCalledOnce();
  });

  const landedUndo = { kind: "decide" as const, decisionId: "d-9", expiresAt: "2027-01-01T10:05:00Z" };
  it("keeps the undo of a decision that landed after newer labels were adopted", async () => {
    const { props, channel } = setupSeq(4);
    vi.mocked(apiFetch).mockImplementationOnce(async () => {
      channel.adopt({ ...data, rematchSeq: 5 }, { refused: false, whole: true });
      return jsonResponse({ ...data, rematchSeq: 4, undo: landedUndo });
    });
    fireEvent.click(screen.getAllByRole("button", { name: "Can't tell" })[0]);
    await waitFor(() => expect(props.onLabelsChanged).toHaveBeenCalledWith(
      expect.objectContaining({ undo: expect.objectContaining({ decisionId: "d-9" }) }), { superseded: true },
    ));
    expect(channel.resync).toHaveBeenCalledOnce();
  });

  it("keeps the undo of a confirmed merge that landed after newer labels were adopted", async () => {
    const { props, channel } = setupSeq(4);
    fireEvent.click(screen.getByText("Are two of these voices the same person?"));
    fireEvent.click(screen.getByRole("checkbox", { name: /Voice 1/ }));
    fireEvent.click(screen.getByRole("checkbox", { name: /Voice 2/ }));
    fireEvent.click(screen.getByRole("button", { name: "Who they are" }));
    fireEvent.click(screen.getByRole("option", { name: "Alice" }));
    const mergeUndo = { kind: "merge" as const, mergeNonce: "m-1", expiresAt: "2027-01-01T10:05:00Z" };
    vi.mocked(apiFetch).mockResolvedValueOnce(jsonResponse({
      labels: labels.map((s) => s.label), speakerId: "alice", speakerName: "Alice",
      turnsMoved: 2, linesMoved: 2, expected: { SPEAKER_00: null, SPEAKER_01: null }, rematchSeq: 4,
    })).mockImplementationOnce(async () => {
      channel.adopt({ ...data, rematchSeq: 5 }, { refused: false, whole: true });
      return jsonResponse({ ...data, rematchSeq: 4, undo: mergeUndo });
    });
    fireEvent.click(screen.getByRole("button", { name: "Preview merge…" }));
    fireEvent.click(await screen.findByRole("button", { name: "Confirm merge" }));
    await waitFor(() => expect(props.onLabelsChanged).toHaveBeenCalledWith(
      expect.objectContaining({ undo: expect.objectContaining({ mergeNonce: "m-1" }) }), { superseded: true },
    ));
    expect(screen.queryByRole("button", { name: "Confirm merge" })).toBeNull();
  });

  it("keeps a name typed in a card when its voice moves to another group", async () => {
    const { props, rerender, channel } = setupSeq();
    fireEvent.click(screen.getByRole("button", { name: "Name this voice (Voice 1)" }));
    fireEvent.change(screen.getByRole("combobox"), { target: { value: "Carla" } });

    // A re-match saved the voice automatically: its card moves to "Name the
    // voices", a different part of the rail.
    const saved = labels.map((s) => s.label === "SPEAKER_00"
      ? { ...s, resolution: "auto_enroll", speakerId: "v9", speakerName: "Voice 9" }
      : s);
    rerender(
      <RematchContext.Provider value={channel}>
        <SpeakerRail
          {...props}
          labelStates={saved}
          lineOwners={new Set(["SPEAKER_00"])}
          speakers={[...props.speakers, { id: "v9", displayName: "Voice 9", placeholder: true }]}
        />
      </RematchContext.Provider>,
    );

    const box = await screen.findByRole<HTMLInputElement>("combobox", { name: /Voice 1/ });
    expect(box.value).toBe("Carla");
  });

  it("closes a merge preview when the known sequence moves down (a restore)", async () => {
    const { renderAt } = setupSeq();
    fireEvent.click(screen.getByText("Are two of these voices the same person?"));
    fireEvent.click(screen.getByRole("checkbox", { name: /Voice 1/ }));
    fireEvent.click(screen.getByRole("checkbox", { name: /Voice 2/ }));
    fireEvent.click(screen.getByRole("button", { name: "Who they are" }));
    fireEvent.click(screen.getByRole("option", { name: "Alice" }));
    vi.mocked(apiFetch).mockResolvedValueOnce(jsonResponse({
      labels: labels.map((s) => s.label), speakerId: "alice", speakerName: "Alice",
      turnsMoved: 2, linesMoved: 2, expected: { SPEAKER_00: null, SPEAKER_01: null }, rematchSeq: 4,
    }));
    fireEvent.click(screen.getByRole("button", { name: "Preview merge…" }));
    await screen.findByRole("button", { name: "Confirm merge" });

    renderAt(3);

    await waitFor(() => expect(screen.queryByRole("button", { name: "Confirm merge" })).toBeNull());
    expect(apiFetch).toHaveBeenCalledOnce();
  });

  it("closes a merge preview when a newer sequence arrives, and sends nothing", async () => {
    const { renderAt } = setupSeq();
    fireEvent.click(screen.getByText("Are two of these voices the same person?"));
    fireEvent.click(screen.getByRole("checkbox", { name: /Voice 1/ }));
    fireEvent.click(screen.getByRole("checkbox", { name: /Voice 2/ }));
    fireEvent.click(screen.getByRole("button", { name: "Who they are" }));
    fireEvent.click(screen.getByRole("option", { name: "Alice" }));
    vi.mocked(apiFetch).mockResolvedValueOnce(jsonResponse({
      labels: labels.map((s) => s.label), speakerId: "alice", speakerName: "Alice",
      turnsMoved: 2, linesMoved: 2, expected: { SPEAKER_00: null, SPEAKER_01: null }, rematchSeq: 4,
    }));
    fireEvent.click(screen.getByRole("button", { name: "Preview merge…" }));
    await screen.findByRole("button", { name: "Confirm merge" });

    renderAt(5);

    await waitFor(() => expect(screen.queryByRole("button", { name: "Confirm merge" })).toBeNull());
    expect(apiFetch).toHaveBeenCalledOnce();
  });
});

describe("Why no match? after Voxint checked the recording again (#935)", () => {
  const noRoster = labels.map((state) => ({
    ...state, matchDecision: "ineligible", matchReason: "no_roster",
  }));
  function setupWhy(matchedRosterAt: string | null) {
    const props: ComponentProps<typeof SpeakerRail> = {
      runId: "run", reviewToken: "token", writable: true, labelStates: noRoster,
      lineOwners: new Set<string>(), speakers: [], onClaimLost: vi.fn(), onLabelsChanged: vi.fn(),
      matchedRosterAt,
    };
    return render(<SpeakerRail {...props} />);
  }

  it("opens with the time of the latest check", () => {
    const at = new Date();
    at.setHours(10, 7, 0, 0);
    setupWhy(at.toISOString());
    expect(screen.getAllByText(
      "When Voxint last checked (10:07), it didn't know anyone yet, so there was no one to compare this voice with.",
    ).length).toBeGreaterThan(0);
  });

  it("speaks of processing when no check has run, or the last one failed", () => {
    setupWhy(null);
    expect(screen.getAllByText(/^When this recording was processed, Voxint didn't know anyone yet/).length)
      .toBeGreaterThan(0);
  });
});
