// @vitest-environment jsdom
import {
  act,
  cleanup,
  fireEvent,
  render,
  renderHook,
  screen,
  waitFor,
} from "@testing-library/react";
import type { ComponentProps } from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { ApiError, apiFetch } from "../lib/api-client";
import { RematchContext, type RematchChannel } from "../lib/rematch";
import type { LabelsResult } from "./SpeakerRail";
import type { LabelStateShape } from "../lib/speaker-bands";
import {
  UndoToast, UndoneNotice, joinUndoText, pieceUndoText, undoneText, useUndoneNotice, wordMarkUndoText,
} from "./UndoToast";

vi.mock("../lib/api-client", async (original) => ({
  ...(await original<typeof import("../lib/api-client")>()),
  apiFetch: vi.fn(),
}));

beforeEach(() => {
  vi.mocked(apiFetch).mockReset();
});

afterEach(() => {
  cleanup();
  vi.useRealTimers();
  vi.restoreAllMocks();
});

type UndoPayload = ComponentProps<typeof UndoToast>["undo"];

const labels: LabelsResult = {
  labels: [],
  segments: [],
  progress: { verified: 1, total: 3 },
};

function inMinutes(minutes: number): string {
  return new Date(Date.now() + minutes * 60_000).toISOString();
}

function jsonResponse(data: unknown): Response {
  return { json: () => Promise.resolve(data) } as Response;
}

function setup(overrides: Partial<ComponentProps<typeof UndoToast>> = {}) {
  const props: ComponentProps<typeof UndoToast> = {
    undo: { kind: "decide", decisionId: "dec-1", expiresAt: inMinutes(5) },
    runId: "run-1",
    reviewToken: "review-token",
    claimCsrf: "claim-csrf",
    onClaimLost: vi.fn(),
    onUndone: vi.fn(),
    onDismiss: vi.fn(),
    ...overrides,
  };
  const result = render(<UndoToast {...props} />);
  return { ...result, props };
}

function postedBody(call = 0): URLSearchParams {
  return new URLSearchParams(
    vi.mocked(apiFetch).mock.calls[call][1]?.body as string,
  );
}

describe("UndoToast", () => {
  it.each<[UndoPayload, string]>([
    [
      { kind: "decide", decisionId: "dec-1", expiresAt: inMinutes(5) },
      "Decision saved.",
    ],
    [
      {
        kind: "decide", decisionId: "dec-1", expiresAt: inMinutes(5),
        summary: "Marked Voice 2 as not a person.",
      },
      "Marked Voice 2 as not a person.",
    ],
    [
      { kind: "enroll", decisionId: "dec-1", expiresAt: inMinutes(5) },
      "Named this voice.",
    ],
    [
      { kind: "enroll", decisionId: "dec-1", expiresAt: inMinutes(5), speakerName: "Priya" },
      "Named Priya.",
    ],
    [
      { kind: "merge", mergeNonce: "merge-1", expiresAt: inMinutes(5) },
      "Voices merged.",
    ],
    [
      {
        kind: "merge", mergeNonce: "merge-1", expiresAt: inMinutes(60),
        speakerName: "Priya", oldName: "Voice 7", otherRecordings: 1,
      },
      "Merged into Priya. Named Voice 7: Priya here and in 1 other recording.",
    ],
    [
      {
        kind: "merge", mergeNonce: "merge-1", expiresAt: inMinutes(5),
        speakerName: "Ada Roster", oldName: null, voices: ["S0", "S1"],
      },
      "S0 and S1 are now Ada Roster.",
    ],
    [
      { kind: "relabel", decisionId: "dec-1", expiresAt: inMinutes(5) },
      "Line speaker changed.",
    ],
    [
      { kind: "relabel", decisionId: "dec-1", expiresAt: inMinutes(5), summary: "This piece now reads Ada Roster." },
      "This piece now reads Ada Roster.",
    ],
    [
      { kind: "word-mark", markId: "m-1", expiresAt: inMinutes(5), summary: "Kept 'uh'." },
      "Kept 'uh'.",
    ],
    [
      {
        kind: "split", segmentId: "seg-1", wordIndex: 3, revision: "rev-1", piecesToken: "ptok-1",
        expiresAt: inMinutes(5),
      },
      "Line split.",
    ],
    [
      {
        kind: "join", segmentId: "seg-1", joinKey: "join:rev-1", revision: "jrev-1",
        restoreVerified: false, speakerChange: null, expiresAt: inMinutes(5),
      },
      "Joined the line.",
    ],
    [
      {
        kind: "join", segmentId: "seg-1", joinKey: "join:rev-1", revision: "jrev-1",
        restoreVerified: true, speakerChange: null, expiresAt: inMinutes(5),
        summary: "Joined the line. It keeps Alice; Bob's piece now reads as Alice.",
      },
      "Joined the line. It keeps Alice; Bob's piece now reads as Alice.",
    ],
  ])("labels a %o undo", (undo, text) => {
    setup({ undo });
    expect(screen.getByRole("status").textContent).toContain(text);
  });

  it.each<[UndoPayload, string, Record<string, string>]>([
    [
      { kind: "decide", decisionId: "dec-1", expiresAt: inMinutes(5) },
      "/review/run-1/undo/decide",
      { decision_id: "dec-1", nonce: "undo:dec-1" },
    ],
    [
      { kind: "enroll", decisionId: "dec-2", expiresAt: inMinutes(5) },
      "/review/run-1/undo/enroll",
      { decision_id: "dec-2", nonce: "undo:dec-2" },
    ],
    [
      { kind: "merge", mergeNonce: "merge-1", expiresAt: inMinutes(5) },
      "/review/run-1/undo/merge",
      { merge_nonce: "merge-1", nonce: "undo:merge-1" },
    ],
    [
      { kind: "relabel", decisionId: "dec-3", expiresAt: inMinutes(5) },
      "/review/run-1/undo/relabel",
      { decision_id: "dec-3", nonce: "undo:dec-3" },
    ],
    [
      {
        kind: "split", segmentId: "seg-1", wordIndex: 3, revision: "rev-1",
        piecesToken: "ptok-1", expiresAt: inMinutes(5),
      },
      "/review/run-1/undo/split",
      {
        segment_id: "seg-1", word_index: "3", revision: "rev-1", pieces_token: "ptok-1",
        nonce: "join:rev-1:3",
      },
    ],
    [
      {
        kind: "join", segmentId: "seg-1", joinKey: "join:rev-1", revision: "jrev-1",
        restoreVerified: true, speakerChange: null, expiresAt: inMinutes(5),
      },
      "/review/run-1/undo/join",
      { segment_id: "seg-1", join_key: "join:rev-1", revision: "jrev-1", restore_verified: "true" },
    ],
  ])(
    "posts a %o undo to its endpoint and hands back the labels",
    async (undo, url, fields) => {
      vi.mocked(apiFetch).mockResolvedValueOnce(jsonResponse(labels));
      const { props } = setup({ undo });

      fireEvent.click(screen.getByRole("button", { name: "Undo" }));

      await waitFor(() => {
        expect(props.onUndone).toHaveBeenCalledExactlyOnceWith(labels);
      });
      expect(apiFetch).toHaveBeenCalledExactlyOnceWith(
        url,
        expect.objectContaining({
          method: "POST",
          headers: {
            "content-type": "application/x-www-form-urlencoded",
            accept: "application/json",
          },
        }),
      );
      const body = postedBody();
      expect(body.get("token")).toBe("review-token");
      expect(body.get("csrf_token")).toBe("claim-csrf");
      for (const [key, value] of Object.entries(fields)) {
        expect(body.get(key)).toBe(value);
      }
      expect(props.onClaimLost).not.toHaveBeenCalled();
    },
  );

  it("holds the editor write guard while the undo is in flight", async () => {
    let resolve: (value: Response) => void = () => {};
    vi.mocked(apiFetch).mockReturnValueOnce(
      new Promise<Response>((r) => {
        resolve = r;
      }),
    );
    const busyRef = { current: false };
    const setBusy = vi.fn();
    const { props } = setup({ writeGuard: { busy: false, busyRef, setBusy } });

    fireEvent.click(screen.getByRole("button", { name: "Undo" }));

    expect(busyRef.current).toBe(true);
    expect(setBusy).toHaveBeenLastCalledWith(true);
    resolve(jsonResponse(labels));
    await waitFor(() => {
      expect(props.onUndone).toHaveBeenCalledOnce();
    });
    expect(busyRef.current).toBe(false);
    expect(setBusy).toHaveBeenLastCalledWith(false);
  });

  it("does not start while another editor write holds the guard", () => {
    const busyRef = { current: true };
    setup({ writeGuard: { busy: false, busyRef, setBusy: vi.fn() } });

    fireEvent.click(screen.getByRole("button", { name: "Undo" }));

    expect(apiFetch).not.toHaveBeenCalled();
    expect(busyRef.current).toBe(true);
  });

  it("disables Undo while another editor write is in flight", () => {
    const busyRef = { current: true };
    const { rerender, props } = setup({
      writeGuard: { busy: true, busyRef, setBusy: vi.fn() },
    });

    const undoButton = () =>
      screen.getByRole("button", { name: "Undo" }) as HTMLButtonElement;
    expect(undoButton().disabled).toBe(true);

    busyRef.current = false;
    rerender(
      <UndoToast
        {...props}
        writeGuard={{ busy: false, busyRef, setBusy: vi.fn() }}
      />,
    );
    expect(undoButton().disabled).toBe(false);
  });

  it("does nothing without a claim CSRF token", () => {
    setup({ claimCsrf: null });

    fireEvent.click(screen.getByRole("button", { name: "Undo" }));

    expect(apiFetch).not.toHaveBeenCalled();
  });

  it("ignores a second click while the first undo is in flight", async () => {
    let resolve: (value: Response) => void = () => {};
    vi.mocked(apiFetch).mockReturnValueOnce(
      new Promise<Response>((r) => {
        resolve = r;
      }),
    );
    const { props } = setup();
    const button = screen.getByRole("button", { name: "Undo" });

    fireEvent.click(button);
    fireEvent.click(button);
    const busy = screen.getByRole<HTMLButtonElement>("button", {
      name: "Undoing…",
    });
    expect(busy.disabled).toBe(true);
    resolve(jsonResponse(labels));

    await waitFor(() => {
      expect(props.onUndone).toHaveBeenCalledOnce();
    });
    expect(apiFetch).toHaveBeenCalledOnce();
    const idle = screen.getByRole<HTMLButtonElement>("button", { name: "Undo" });
    expect(idle.disabled).toBe(false);
  });

  const nameUndo = {
    kind: "name" as const,
    eventId: "ev-1",
    expiresAt: inMinutes(60),
    placeholder: true,
    speakerName: "Priya",
    oldName: "Voice 7",
    otherRecordings: 2,
  };

  it("says what a rename changed and undoes it by its event", async () => {
    vi.mocked(apiFetch).mockResolvedValueOnce(jsonResponse(labels));
    const { props } = setup({ undo: nameUndo });
    expect(screen.getByRole("status").textContent).toContain(
      "Named Voice 7: Priya here and in 2 other recordings.",
    );
    fireEvent.click(screen.getByRole("button", { name: "Undo" }));
    await waitFor(() => expect(props.onUndone).toHaveBeenCalledWith(labels));
    expect(vi.mocked(apiFetch).mock.calls[0][0]).toBe("/review/run-1/undo/name");
    const body = postedBody();
    expect(body.get("event_id")).toBe("ev-1");
    expect(body.get("nonce")).toBe("undo:ev-1");
    expect(body.get("csrf_token")).toBe("claim-csrf");
  });

  it("shows the server's reason when a rename's undo is refused", async () => {
    const reason =
      "Can't undo: this name has been used since. To change the name back, rename Priya on the Speakers page.";
    vi.mocked(apiFetch).mockRejectedValueOnce(new ApiError(409, reason));
    const onConflict = vi.fn(async () => {});
    setup({ undo: nameUndo, onConflict });
    fireEvent.click(screen.getByRole("button", { name: "Undo" }));
    await waitFor(() => expect(screen.getByRole("status").textContent).toContain(reason));
    expect(onConflict).toHaveBeenCalledOnce();
    expect(screen.queryByRole("button", { name: "Undo" })).toBeNull();
  });

  it.each([
    "Can't undo: Priya was renamed again since.",
    "Can't undo: one of the merged voices was changed again in this recording since. To change the name back, rename Priya on the Speakers page.",
    "Can't undo: the time to undo has passed. To change the name back, rename Priya on the Speakers page.",
  ])("shows the server's reason when a merge that renamed a voice is refused: %s", async (reason) => {
    vi.mocked(apiFetch).mockRejectedValueOnce(new ApiError(409, reason));
    setup({
      undo: {
        kind: "merge", mergeNonce: "merge-1", expiresAt: inMinutes(60),
        speakerName: "Priya", oldName: "Voice 7", otherRecordings: 0,
      },
    });
    fireEvent.click(screen.getByRole("button", { name: "Undo" }));
    await waitFor(() => expect(screen.getByRole("status").textContent).toContain(reason));
    expect(screen.queryByRole("button", { name: "Undo" })).toBeNull();
  });

  it("reports a drift 409 inside the window as too late to undo", async () => {
    // Pin the clock so a slow run cannot cross the deadline mid-test.
    vi.useFakeTimers({ toFake: ["Date"] });
    vi.mocked(apiFetch).mockRejectedValueOnce(new ApiError(409, "drift"));
    const { props } = setup();

    fireEvent.click(screen.getByRole("button", { name: "Undo" }));

    await waitFor(() => {
      expect(screen.getByRole("status").textContent).toContain(
        "Too late to undo. This was changed again since.",
      );
    });
    expect(screen.queryByRole("button", { name: "Undo" })).toBeNull();
    expect(props.onClaimLost).not.toHaveBeenCalled();
    expect(props.onDismiss).not.toHaveBeenCalled();
    expect(props.onUndone).not.toHaveBeenCalled();
  });

  it("explains an archived-speaker refusal, refetches, and lets the operator retry", async () => {
    const relabel: UndoPayload = {
      kind: "relabel",
      decisionId: "dec-9",
      expiresAt: inMinutes(5),
    };
    vi.mocked(apiFetch)
      .mockRejectedValueOnce(
        new ApiError(
          409,
          "Dana is archived. Restore them on the Speakers page, then undo again.",
          "archived-speaker",
        ),
      )
      .mockResolvedValueOnce(jsonResponse(labels));
    const onConflict = vi.fn(() => Promise.resolve());
    const { props } = setup({ undo: relabel, onConflict });

    fireEvent.click(screen.getByRole("button", { name: "Undo" }));

    await waitFor(() => {
      expect(screen.getByRole("status").textContent).toContain(
        "Can't undo: Dana is archived. Restore them on the Speakers page, then undo again.",
      );
    });
    expect(screen.getByRole("status").textContent).not.toContain("Too late");
    expect(onConflict).toHaveBeenCalledOnce();
    expect(props.onDismiss).not.toHaveBeenCalled();

    // After restoring the speaker elsewhere, the same undo goes through.
    const retry = await screen.findByRole<HTMLButtonElement>("button", { name: "Undo" });
    expect(retry.disabled).toBe(false);
    fireEvent.click(retry);

    await waitFor(() => {
      expect(props.onUndone).toHaveBeenCalledWith(labels);
    });
    expect(apiFetch).toHaveBeenCalledTimes(2);
    for (const call of vi.mocked(apiFetch).mock.calls) {
      expect(call[0]).toBe("/review/run-1/undo/relabel");
      expect(String(call[1]?.body)).toContain("nonce=undo%3Adec-9");
    }
  });

  it("hides the retry button again when a retry fails for another reason", async () => {
    vi.mocked(apiFetch)
      .mockRejectedValueOnce(new ApiError(409, "archived", "archived-speaker"))
      .mockRejectedValueOnce(new ApiError(409, "drift"));
    setup({
      undo: { kind: "relabel", decisionId: "dec-9", expiresAt: inMinutes(5) },
    });

    fireEvent.click(screen.getByRole("button", { name: "Undo" }));
    fireEvent.click(await screen.findByRole("button", { name: "Undo" }));

    await waitFor(() => {
      expect(screen.getByRole("status").textContent).toContain("Too late to undo.");
    });
    expect(screen.queryByRole("button", { name: "Undo" })).toBeNull();
  });

  it("drops the retry once the window closes after an archived-speaker refusal", async () => {
    vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout"] });
    vi.mocked(apiFetch).mockRejectedValueOnce(
      new ApiError(409, "Dana is archived.", "archived-speaker"),
    );
    const { props } = setup({
      undo: {
        kind: "relabel",
        decisionId: "dec-9",
        expiresAt: new Date(Date.now() + 30_000).toISOString(),
      },
    });

    fireEvent.click(screen.getByRole("button", { name: "Undo" }));
    await act(async () => {
      await vi.advanceTimersByTimeAsync(0);
    });
    expect(screen.getByRole("status").textContent).toContain("Dana is archived.");
    expect(screen.getByRole("button", { name: "Undo" })).toBeTruthy();

    await act(async () => {
      await vi.advanceTimersByTimeAsync(30_000);
    });

    expect(screen.getByRole("status").textContent).toContain("The time to undo this has run out.");
    expect(screen.queryByRole("button", { name: "Undo" })).toBeNull();
    expect(props.onDismiss).not.toHaveBeenCalled();
    expect(apiFetch).toHaveBeenCalledOnce();
  });

  it("refetches through onConflict on a drift 409, still holding the write guard", async () => {
    vi.mocked(apiFetch).mockRejectedValueOnce(new ApiError(409, "drift"));
    const busyRef = { current: false };
    const setBusy = vi.fn();
    let finish: () => void = () => {};
    const onConflict = vi.fn(
      () =>
        new Promise<void>((r) => {
          finish = r;
        }),
    );
    const { props } = setup({
      onConflict,
      writeGuard: { busy: false, busyRef, setBusy },
    });

    fireEvent.click(screen.getByRole("button", { name: "Undo" }));

    await waitFor(() => {
      expect(onConflict).toHaveBeenCalledOnce();
    });
    // No other edit may start until the refetch has landed.
    expect(busyRef.current).toBe(true);
    expect(screen.getByRole("status").textContent).toContain("Too late to undo.");
    await act(async () => {
      finish();
    });
    expect(busyRef.current).toBe(false);
    expect(setBusy).toHaveBeenLastCalledWith(false);
    expect(props.onUndone).not.toHaveBeenCalled();
    expect(props.onDismiss).not.toHaveBeenCalled();
  });

  it.each<[string, ApiError | Error]>([
    ["a claim-conflict 409", new ApiError(409, "Claim taken.", "claim")],
    ["a 400", new ApiError(400, "use the merge undo endpoint")],
    ["a network failure", new TypeError("Failed to fetch")],
  ])("does not refetch after %s", async (_name, error) => {
    vi.mocked(apiFetch).mockRejectedValueOnce(error);
    const onConflict = vi.fn(() => Promise.resolve());
    const { props } = setup({ onConflict });

    fireEvent.click(screen.getByRole("button", { name: "Undo" }));
    expect(screen.getByRole("button", { name: "Undoing…" })).toBeTruthy();

    await waitFor(() => {
      expect(screen.queryByRole("button", { name: "Undoing…" })).toBeNull();
    });
    expect(onConflict).not.toHaveBeenCalled();
    expect(props.onUndone).not.toHaveBeenCalled();
  });

  it("reports a 409 after the deadline as an expired window", async () => {
    vi.useFakeTimers({ toFake: ["Date"] });
    vi.mocked(apiFetch).mockImplementationOnce(() => {
      vi.setSystemTime(Date.now() + 6 * 60_000);
      return Promise.reject(new ApiError(409, "expired"));
    });
    setup();

    fireEvent.click(screen.getByRole("button", { name: "Undo" }));

    await waitFor(() => {
      expect(screen.getByRole("status").textContent).toContain(
        "The time to undo this has run out.",
      );
    });
  });

  it("stops the loop on a claim-conflict 409", async () => {
    vi.mocked(apiFetch).mockRejectedValueOnce(
      new ApiError(409, "Claim taken.", "claim"),
    );
    const { props } = setup();

    fireEvent.click(screen.getByRole("button", { name: "Undo" }));

    await waitFor(() => {
      expect(props.onClaimLost).toHaveBeenCalledOnce();
      expect(props.onDismiss).toHaveBeenCalledOnce();
    });
    expect(props.onUndone).not.toHaveBeenCalled();
  });

  it("goes away once an undo landed, even when newer labels overtook its answer (#935)", async () => {
    let generation = 0;
    const resync = vi.fn();
    const channel: RematchChannel = {
      seen: () => 3, latest: () => 3, subscribe: () => () => {}, token: () => "review-token",
      generation: () => generation, adopt: vi.fn(), fetchLabels: vi.fn(async () => null),
      note: vi.fn(), resync,
    };
    vi.mocked(apiFetch).mockImplementationOnce(async () => {
      generation += 1;
      return jsonResponse(labels);
    });
    const onDismiss = vi.fn();
    const onUndone = vi.fn();
    render(
      <RematchContext.Provider value={channel}>
        <UndoToast
          undo={{ kind: "decide", decisionId: "dec-1", expiresAt: inMinutes(5) }}
          runId="run-1" reviewToken="review-token" claimCsrf="claim-csrf"
          onClaimLost={vi.fn()} onUndone={onUndone} onDismiss={onDismiss}
        />
      </RematchContext.Provider>,
    );

    fireEvent.click(screen.getByRole("button", { name: "Undo" }));

    await waitFor(() => expect(onDismiss).toHaveBeenCalledOnce());
    expect(onUndone).not.toHaveBeenCalled();
    expect(resync).toHaveBeenCalledOnce();
  });

  it("shows the server detail for any other API error", async () => {
    vi.mocked(apiFetch).mockRejectedValueOnce(
      new ApiError(400, "use the merge undo endpoint"),
    );
    setup();

    fireEvent.click(screen.getByRole("button", { name: "Undo" }));

    await waitFor(() => {
      expect(screen.getByRole("status").textContent).toContain(
        "use the merge undo endpoint",
      );
    });
  });

  it("falls back to a generic message on a network failure", async () => {
    vi.mocked(apiFetch).mockRejectedValueOnce(new TypeError("offline"));
    setup();

    fireEvent.click(screen.getByRole("button", { name: "Undo" }));

    await waitFor(() => {
      expect(screen.getByRole("status").textContent).toContain("Could not undo.");
    });
  });

  it("keeps an undo failure on screen past the deadline", async () => {
    vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout"] });
    vi.mocked(apiFetch).mockRejectedValueOnce(new ApiError(409, "drift"));
    const { props } = setup({
      undo: {
        kind: "decide",
        decisionId: "dec-1",
        expiresAt: new Date(Date.now() + 30_000).toISOString(),
      },
    });

    fireEvent.click(screen.getByRole("button", { name: "Undo" }));
    await act(async () => {
      await vi.advanceTimersByTimeAsync(0);
    });
    expect(screen.getByRole("status").textContent).toContain("Too late to undo.");
    await act(async () => {
      await vi.advanceTimersByTimeAsync(60_000);
    });

    expect(props.onDismiss).not.toHaveBeenCalled();
    expect(screen.getByRole("status").textContent).toContain("Too late to undo.");
  });

  it("dismisses itself when the window closes", () => {
    vi.useFakeTimers();
    const { props } = setup({
      undo: {
        kind: "decide",
        decisionId: "dec-1",
        expiresAt: new Date(Date.now() + 30_000).toISOString(),
      },
    });

    act(() => vi.advanceTimersByTime(29_000));
    expect(props.onDismiss).not.toHaveBeenCalled();
    act(() => vi.advanceTimersByTime(1_000));

    expect(props.onDismiss).toHaveBeenCalledOnce();
  });

  it("dismisses at once when the window already closed", () => {
    const { props } = setup({
      undo: {
        kind: "decide",
        decisionId: "dec-1",
        expiresAt: new Date(Date.now() - 1_000).toISOString(),
      },
    });

    expect(props.onDismiss).toHaveBeenCalledOnce();
  });

  it("dismisses from the close button", () => {
    const { props } = setup();

    fireEvent.click(screen.getByRole("button", { name: "Dismiss" }));

    expect(props.onDismiss).toHaveBeenCalledOnce();
    expect(apiFetch).not.toHaveBeenCalled();
  });
});

it("posts a word-mark undo and dispatches its marks payload separately", async () => {
  const payload = { runId: "run-1", version: "2.hash", emissions: [], stale: [], exportTurns: {}, detectionError: null, fillerListDefault: true };
  vi.mocked(apiFetch).mockResolvedValue(jsonResponse(payload));
  const order: string[] = [];
  const onMarksUndone = vi.fn(() => { order.push("adopt"); });
  const { props } = setup({ undo: { kind: "word-mark", markId: "mark-1", expiresAt: inMinutes(5) },
    onMarksUndone, onUndoStart: () => { order.push("start"); }, onUndoSettled: (success) => { expect(success).toBe(true); order.push("settled"); } });
  expect(screen.getByRole("status").textContent).toContain("Clean-up mark saved.");
  fireEvent.click(screen.getByRole("button", { name: "Undo" }));
  await waitFor(() => expect(onMarksUndone).toHaveBeenCalledWith(payload));
  expect(order).toEqual(["start", "adopt", "settled"]);
  expect(props.onUndone).not.toHaveBeenCalled();
  expect(vi.mocked(apiFetch).mock.calls[0][0]).toBe("/review/run-1/undo/word-mark");
  expect(Object.fromEntries(postedBody())).toEqual({ token: "review-token", csrf_token: "claim-csrf", mark_id: "mark-1", nonce: "undo:mark-1" });
});

it("settles a failed word-mark undo after releasing the shared write guard", async () => {
  vi.mocked(apiFetch).mockRejectedValue(new ApiError(500, "write failed"));
  const busyRef = { current: false };
  const onUndoSettled = vi.fn(() => { expect(busyRef.current).toBe(false); });
  const { props } = setup({ undo: { kind: "word-mark", markId: "mark-1", expiresAt: inMinutes(5) },
    onUndoSettled, onMarksUndone: vi.fn(), writeGuard: { busyRef, busy: false, setBusy: vi.fn() } });
  fireEvent.click(screen.getByRole("button", { name: "Undo" }));
  await screen.findByText("write failed");
  expect(onUndoSettled).toHaveBeenCalledExactlyOnceWith(false);
  expect(props.onMarksUndone).not.toHaveBeenCalled();
});


describe("after an undo (#880)", () => {
  it("confirms a merge's undo and leaves the others to their own views", () => {
    const merge = { kind: "merge" as const, mergeNonce: "m1", expiresAt: inMinutes(5) };
    expect(undoneText(merge, null)).toBe("Merge undone. The voices are separate again.");
    expect(undoneText(merge, "Summaries were restored.")).toBe(
      "Merge undone. The voices are separate again. Summaries were restored.",
    );
    expect(undoneText({ kind: "decide", decisionId: "d", expiresAt: inMinutes(5) }, null)).toBeNull();
  });

  it("says what a ruling's undo brought back (#893)", () => {
    const state = (over: Record<string, unknown>) => ({
      label: "S3", displayName: "S3", resolution: "unresolved", speakerId: null, speakerName: null,
      candidateSpeakerId: null, candidatePromptAllowed: false, matchDecision: null, matchReason: null,
      ...over,
    }) as unknown as LabelStateShape;
    const decide = { kind: "decide" as const, decisionId: "d", expiresAt: inMinutes(5), label: "S3" };
    expect(undoneText(decide, null, [state({})])).toBe("Undone: S3 needs you again.");
    expect(undoneText({ ...decide, kind: "enroll" as const }, null, [state({})])).toBe("Undone: S3 needs you again.");
    // Back to an earlier ruling or an automatic match: say whom.
    expect(undoneText(decide, null, [state({
      resolution: "grounded_cosine", speakerId: "ada", speakerName: "Ada", displayName: "Ada",
    })])).toBe("Undone: S3 is Ada again.");
    expect(undoneText(decide, null, [state({ resolution: "human_unknown" })])).toBe("Undone.");
    expect(undoneText(decide, null, [])).toBe("Undone.");
    // A voice with no line of its own and too little speech goes back to
    // "Too little speech", not Needs you.
    const short = state({ matchDecision: "ineligible", matchReason: "too_little_speech" });
    expect(undoneText(decide, null, [short], new Set())).toBe("Undone.");
    expect(undoneText(decide, null, [short], new Set(["S3"]))).toBe("Undone: S3 needs you again.");
  });

  it("words a piece's relabel and a clean-up mark by what changed (#893)", () => {
    expect(pieceUndoText("Ada Roster")).toBe("This piece now reads Ada Roster.");
    expect(wordMarkUndoText("keep", "uh")).toBe("Kept 'uh'.");
    expect(wordMarkUndoText("omit", "stay.")).toBe("Left out 'stay.'");
    expect(wordMarkUndoText("clear", "um,")).toBe("Cleared the mark on 'um,'.");
    expect(wordMarkUndoText("omit", "")).toBeNull();
  });

  it("shows the confirmation, then dismisses itself", () => {
    vi.useFakeTimers();
    try {
      const onDismiss = vi.fn();
      render(<UndoneNotice text="Merge undone. The voices are separate again." onDismiss={onDismiss} />);
      expect(screen.getByRole("status").textContent).toContain("Merge undone.");
      vi.advanceTimersByTime(5000);
      expect(onDismiss).toHaveBeenCalledTimes(1);
    } finally {
      vi.useRealTimers();
    }
  });
});


describe("useUndoneNotice (#880)", () => {
  it("drops a merge's notice for good once a newer undo appears", () => {
    const decide = { kind: "decide" as const, decisionId: "d", expiresAt: inMinutes(5) };
    const { result, rerender } = renderHook(
      ({ undo }: { undo: UndoPayload | null }) => useUndoneNotice(undo),
      { initialProps: { undo: null as UndoPayload | null } },
    );
    act(() => result.current[1]("Merge undone. The voices are separate again."));
    expect(result.current[0]).toBe("Merge undone. The voices are separate again.");
    rerender({ undo: decide });
    expect(result.current[0]).toBeNull();
    // The newer toast goes: the old notice must not come back.
    rerender({ undo: null });
    expect(result.current[0]).toBeNull();
  });
});


describe("joinUndoText (#880)", () => {
  const change = (kept: string | null, moved: string[], pieces: number) => ({
    kept, moved, pieces,
  });

  it("says only that it joined when the server reports no speaker change", () => {
    expect(joinUndoText(null)).toBe("Joined the line.");
    expect(joinUndoText(null, "parts")).toBe("Joined the two pieces.");
  });

  it("names the speaker the line keeps and the piece that changes", () => {
    expect(joinUndoText(change("Alice", ["Bob"], 1))).toBe(
      "Joined the line. It keeps Alice; Bob's piece now reads as Alice.",
    );
  });

  it("names every moved speaker once and counts their pieces", () => {
    expect(joinUndoText(change("Alice", ["Bob", "Carol", "Dan"], 4))).toBe(
      "Joined the line. It keeps Alice; Bob's, Carol's and Dan's pieces now read as Alice.",
    );
  });

  it("says it joined two pieces when a one-boundary join leaves others", () => {
    expect(joinUndoText(change("Alice", ["Bob"], 1), "parts")).toBe(
      "Joined the two pieces. It keeps Alice; Bob's piece now reads as Alice.",
    );
  });

  it("falls back to the plain text when the kept speaker is unknown", () => {
    expect(joinUndoText(change(null, ["Bob"], 1))).toBe("Joined the line.");
  });
});
