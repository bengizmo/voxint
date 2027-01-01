// @vitest-environment jsdom
import { act, cleanup, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { useState } from "react";

import { RematchContext, type RematchChannel } from "../lib/rematch";
import { type NamingResult, useNamingFlow } from "./NamingConfirm";

const apiFetch = vi.hoisted(() => vi.fn());
vi.mock("../lib/api-client", async (original) => ({
  ...await original<typeof import("../lib/api-client")>(),
  apiFetch: (url: string, init?: RequestInit) => apiFetch(url, init),
}));

function plan(seq: number, over: Record<string, unknown> = {}) {
  return {
    runId: "run", label: "SPEAKER_02", name: "Carla", action: "rename", speakerId: "v3",
    oldName: "Voice 3", placeholder: true, needsConfirmation: true,
    otherRecordings: [{ runId: "r2", title: "standup.wav", href: "/media/m2" }],
    assetRecordings: 0, fingerprint: "fp-1", undoSeconds: 300, rematchSeq: seq, ...over,
  };
}

const json = (data: unknown) => ({ json: async () => data }) as unknown as Response;

// The editor's channel, with the newest known sequence under the test's control.
const harness = vi.hoisted(() => ({
  setLatest: null as ((seq: number) => void) | null,
  submit: null as (() => Promise<NamingResult>) | null,
}));

function Namer() {
  const { submit, dialog } = useNamingFlow("run", "T1");
  harness.submit = () =>
    submit("/labels/SPEAKER_02/name-plan", "/labels/SPEAKER_02/name", { display_name: "Carla" });
  return <>{dialog}</>;
}

// A channel like the editor's: a stable object whose newest sequence is a
// getter with subscribers.
function fakeChannel(seen: number, over: Partial<RematchChannel> = {}) {
  let latest = seen;
  const listeners = new Set<() => void>();
  const channel: RematchChannel = {
    seen: () => seen,
    latest: () => latest,
    subscribe: (listener) => {
      listeners.add(listener);
      return () => {
        listeners.delete(listener);
      };
    },
    token: () => "T1",
    generation: () => 0,
    adopt: vi.fn(),
    fetchLabels: vi.fn(async () => null),
    note: vi.fn(),
    resync: vi.fn(),
    ...over,
  };
  const setLatest = (seq: number) => {
    latest = seq;
    for (const listener of listeners) listener();
  };
  return { channel, setLatest };
}

function Editor({ seen }: { seen: number }) {
  const [{ channel, setLatest }] = useState(() => fakeChannel(seen));
  harness.setLatest = setLatest;
  return (
    <RematchContext.Provider value={channel}>
      <Namer />
    </RematchContext.Provider>
  );
}

beforeEach(() => {
  apiFetch.mockReset();
});
afterEach(() => {
  cleanup();
});

it("asks for the plan at the labels' sequence and posts the plan's", async () => {
  apiFetch.mockResolvedValueOnce(json(plan(4))).mockResolvedValueOnce(json({ labels: [] }));
  render(<Editor seen={4} />);
  let outcome: Promise<NamingResult> | undefined;
  act(() => {
    outcome = harness.submit!();
  });
  await screen.findByRole("dialog");
  expect(apiFetch.mock.calls[0][0]).toBe(
    "/review/run/labels/SPEAKER_02/name-plan?token=T1&display_name=Carla&rematch_seen=4",
  );
  act(() => screen.getByRole("button", { name: /Name it Carla everywhere/ }).click());
  expect((await outcome!).kind).toBe("done");
  const body = new URLSearchParams(String(apiFetch.mock.calls[1][1]?.body));
  expect(body.get("rematch_seen")).toBe("4");
  expect(body.get("expected")).toBe("fp-1");
});

it("closes a confirm opened at sequence 4 once 5 is known, and sends nothing", async () => {
  apiFetch.mockResolvedValueOnce(json(plan(4)));
  render(<Editor seen={4} />);
  let outcome: Promise<NamingResult> | undefined;
  act(() => {
    outcome = harness.submit!();
  });
  await screen.findByRole("dialog");

  act(() => harness.setLatest!(5));

  expect((await outcome!).kind).toBe("rematched");
  await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
  expect(apiFetch).toHaveBeenCalledOnce();
});

it("drops a plan that arrives after a newer sequence, then a confirm, unsent", async () => {
  // The plan is slow; meanwhile another write adopts sequence 5.
  let answer: (value: Response) => void = () => {};
  apiFetch.mockReturnValueOnce(new Promise<Response>((resolve) => { answer = resolve; }));
  render(<Editor seen={4} />);
  let outcome: Promise<NamingResult> | undefined;
  act(() => {
    outcome = harness.submit!();
  });
  await waitFor(() => expect(apiFetch).toHaveBeenCalledOnce());
  act(() => harness.setLatest!(5));
  await act(async () => {
    answer(json(plan(4)));
  });

  expect((await outcome!).kind).toBe("rematched");
  expect(screen.queryByRole("dialog")).toBeNull();
  expect(apiFetch).toHaveBeenCalledOnce();
});

it("does not send a fresh plan made after a re-match this page has not adopted", async () => {
  const fresh = { labels: [], segments: [], progress: { verified: 0, total: 0 }, rematchSeq: 5 };
  const fetchLabels = vi.fn(async () => fresh);
  const adopt = vi.fn();
  apiFetch
    .mockResolvedValueOnce(json(plan(4, { needsConfirmation: false })))
    .mockRejectedValueOnce(
      new (await import("../lib/api-client")).ApiError(409, "changed", "naming-plan", {
        plan: plan(5, { needsConfirmation: false }),
      }),
    );
  function NoteEditor() {
    const [{ channel }] = useState(() => fakeChannel(4, { fetchLabels, adopt }));
    return (
      <RematchContext.Provider value={channel}>
        <Namer />
      </RematchContext.Provider>
    );
  }
  render(<NoteEditor />);
  let outcome: Promise<NamingResult> | undefined;
  act(() => {
    outcome = harness.submit!();
  });
  expect((await outcome!).kind).toBe("rematched");
  expect(apiFetch).toHaveBeenCalledTimes(2);
  // The voices moved: read again and announced as a refusal.
  expect(adopt).toHaveBeenCalledWith(fresh, { refused: true, whole: true });
});

it("refuses a plan answered at another sequence than it was asked at (#935)", async () => {
  const fresh = { labels: [], segments: [], progress: { verified: 0, total: 0 }, rematchSeq: 5 };
  const fetchLabels = vi.fn(async () => fresh);
  const adopt = vi.fn();
  apiFetch.mockResolvedValueOnce(json(plan(5)));
  function MovedEditor() {
    const [{ channel }] = useState(() => fakeChannel(4, { fetchLabels, adopt }));
    return (
      <RematchContext.Provider value={channel}>
        <Namer />
      </RematchContext.Provider>
    );
  }
  render(<MovedEditor />);
  let outcome: Promise<NamingResult> | undefined;
  act(() => {
    outcome = harness.submit!();
  });
  expect((await outcome!).kind).toBe("rematched");
  expect(screen.queryByRole("dialog")).toBeNull();
  expect(apiFetch).toHaveBeenCalledOnce();
  expect(adopt).toHaveBeenCalledWith(fresh, { refused: true, whole: true });
});

it("closes a confirm when the known sequence moves down (a restore), and sends nothing", async () => {
  apiFetch.mockResolvedValueOnce(json(plan(4)));
  render(<Editor seen={4} />);
  let outcome: Promise<NamingResult> | undefined;
  act(() => {
    outcome = harness.submit!();
  });
  await screen.findByRole("dialog");

  act(() => harness.setLatest!(3));

  expect((await outcome!).kind).toBe("rematched");
  expect(apiFetch).toHaveBeenCalledOnce();
});

it("keeps a naming that landed as done, with its undo, when newer labels overtook its answer (#935)", async () => {
  let generation = 0;
  const landed = {
    labels: [], segments: [], progress: { verified: 0, total: 0 }, rematchSeq: 4,
    undo: { kind: "name", decisionId: "n-1", expiresAt: "2027-01-01T10:05:00Z" },
  };
  apiFetch
    .mockResolvedValueOnce(json(plan(4, { needsConfirmation: false })))
    .mockImplementationOnce(async () => {
      generation += 1;
      return json(landed);
    });
  const resync = vi.fn();
  function OvertakenEditor() {
    const [{ channel }] = useState(() => fakeChannel(4, { generation: () => generation, resync }));
    return (
      <RematchContext.Provider value={channel}>
        <Namer />
      </RematchContext.Provider>
    );
  }
  render(<OvertakenEditor />);
  let outcome: Promise<NamingResult> | undefined;
  act(() => {
    outcome = harness.submit!();
  });
  expect(await outcome!).toEqual({ kind: "done", data: landed, superseded: true });
  expect(resync).toHaveBeenCalledOnce();
});

it("cancels a naming whose plan newer labels overtook, and sends nothing (#935)", async () => {
  let generation = 0;
  apiFetch.mockImplementationOnce(async () => {
    generation += 1;
    return json(plan(4, { needsConfirmation: false }));
  });
  function OvertakenPlanEditor() {
    const [{ channel }] = useState(() => fakeChannel(4, { generation: () => generation }));
    return (
      <RematchContext.Provider value={channel}>
        <Namer />
      </RematchContext.Provider>
    );
  }
  render(<OvertakenPlanEditor />);
  let outcome: Promise<NamingResult> | undefined;
  act(() => {
    outcome = harness.submit!();
  });
  expect(await outcome!).toEqual({ kind: "cancelled" });
  expect(apiFetch).toHaveBeenCalledOnce();
});
