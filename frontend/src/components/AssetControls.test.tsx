// @vitest-environment jsdom
import {
  cleanup,
  fireEvent,
  render,
  screen,
  waitFor,
} from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { AssetControls, type AssetControlsProps } from "./AssetControls";
import { OutlinePanel } from "./OutlinePanel";
import type { OutlineProps } from "../lib/outline";
import type { JobStatus, PollableAssetState } from "../lib/enrichment-polling";

const props: AssetControlsProps = {
  runId: "run-1",
  gatesOpen: true,
  sourceProblem: null,
  anyActive: false,
  csrfGenerate: "generate-token",
  csrfCancel: "cancel-token",
  kinds: ["summary", "topics", "entity_mentions"].map((kind) => ({
    kind,
    title: kind,
    hasAsset: false,
    stale: false,
    jobActive: false,
    jobId: null,
    jobStatus: null,
    jobError: null,
  })),
};
const outline: OutlineProps = {
  available: false,
  gated: false,
  assetStale: false,
  mentions: [],
  context: { summary: null, topics: [] },
  diagnostics: {
    droppedUnlocatable: 0,
    droppedOutOfRun: 0,
    droppedUnresolved: 0,
  },
};
function mockFetch(...results: unknown[]) {
  const fetch = vi.fn();
  for (const result of results)
    fetch.mockResolvedValueOnce(new Response(JSON.stringify(result)));
  vi.stubGlobal("fetch", fetch);
  return fetch;
}
afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

describe("asset controls", () => {
  it("gates generation and shows source problems", () => {
    const { rerender } = render(<AssetControls {...props} gatesOpen={false} />);
    expect(
      screen.getByText("Summaries and topics are off. They need two settings on: “Turn on AI clean-up” (Settings → AI) and “Summaries and topics” (Settings → General, under Advanced)."),
    ).toBeTruthy();
    expect(screen.queryByRole("button")).toBeNull();
    rerender(<AssetControls {...props} sourceProblem="Transcript missing" />);
    expect(screen.getByText("Transcript missing")).toBeTruthy();
    expect(screen.queryByRole("button")).toBeNull();
  });
  it("posts all assets once while pending, then asks for reload", async () => {
    let resolve!: (response: Response) => void;
    const fetch = vi.fn(
      () =>
        new Promise<Response>((done) => {
          resolve = done;
        }),
    );
    vi.stubGlobal("fetch", fetch);
    render(<AssetControls {...props} />);
    fireEvent.click(screen.getByRole("button", { name: "Generate all" }));
    expect(screen.getByRole("status").textContent).toBe("Generating…");
    expect(screen.queryByRole("button")).toBeNull();
    const [url, init] = fetch.mock.calls[0] as unknown as [string, RequestInit];
    expect(url).toBe("/runs/run-1/assets/generate");
    expect(init.method).toBe("POST");
    expect(init.headers).toEqual({
      Accept: "application/json",
      "Content-Type": "application/x-www-form-urlencoded",
    });
    expect(String(init.body)).toBe("csrf_token=generate-token");
    resolve(
      new Response(JSON.stringify({ started: true, error: null, created: 3 })),
    );
    expect(
      await screen.findByText("Done. Reload the page to see the new content."),
    ).toBeTruthy();
    expect(fetch).toHaveBeenCalledTimes(1);
  });
  it("signals generation and restores controls when polling reports completion", async () => {
    mockFetch({ started: true, error: null, created: 1 });
    const onActive = vi.fn();
    const { rerender } = render(<AssetControls {...props} onActive={onActive} />);
    fireEvent.click(screen.getByRole("button", { name: "Generate all" }));
    await waitFor(() => expect(onActive).toHaveBeenCalledTimes(1));
    const polledState: PollableAssetState = {
      ...props,
      anyActive: true,
      kinds: [{
        ...props.kinds[0],
        jobActive: true,
        jobId: "job-1",
        jobStatus: "running",
      }],
    };
    rerender(<AssetControls {...props} polledState={polledState} onActive={onActive} />);
    expect(screen.getByRole("status").textContent).toBe("Generating…");
    expect(screen.getByText(/summary: running/)).toBeTruthy();
    expect(screen.getByRole("button", { name: "Cancel summary" })).toBeTruthy();
    rerender(<AssetControls {...props} anyActive polledState={{
      ...polledState,
      anyActive: false,
      kinds: [{ ...props.kinds[0], hasAsset: true }],
    }} onActive={onActive} />);
    expect(screen.getByRole("status").textContent).toContain("Done. Reload the page to see the new content.");
    expect(screen.getByRole("button", { name: "Regenerate all" })).toBeTruthy();
    expect(screen.queryByRole("button", { name: "Cancel summary" })).toBeNull();
  });
  type Kind = PollableAssetState["kinds"][number];
  const ended = (kind: string, jobStatus: JobStatus, jobId = `job-${kind}`): Kind => ({
    ...props.kinds.find((entry) => entry.kind === kind)!,
    hasAsset: jobStatus === "succeeded",
    jobId,
    jobStatus,
  });
  const polled = (...entries: Kind[]): PollableAssetState => ({
    gatesOpen: true, sourceProblem: null, anyActive: false, kinds: entries,
  });
  async function generateAll() {
    mockFetch({ started: true, error: null, created: 3 });
    const view = render(<AssetControls {...props} />);
    fireEvent.click(screen.getByRole("button", { name: "Generate all" }));
    await screen.findByText("Done. Reload the page to see the new content.");
    return view;
  }
  function expectNoRunPagePointer(alert: HTMLElement) {
    expect(alert.querySelector("a")).toBeNull();
    expect(alert.textContent).not.toContain("run page");
    expect(alert.textContent).not.toContain("Reload");
  }
  it("shows a failed job's own error inline", async () => {
    const { rerender } = await generateAll();
    rerender(<AssetControls {...props} polledState={polled(
      { ...ended("summary", "failed"), jobError: "LLM timed out" },
      ended("topics", "succeeded"), ended("entity_mentions", "succeeded"),
    )} />);
    const alert = await screen.findByRole("alert");
    expect(alert.textContent).toBe(
      "One or more assets failed to generate. summary: LLM timed out Try again",
    );
    expectNoRunPagePointer(alert);
    expect(screen.queryByText(/Generated\. Reload/)).toBeNull();
  });
  it("just says it failed when the job left no error text", async () => {
    const { rerender } = await generateAll();
    rerender(<AssetControls {...props} polledState={polled(
      ended("summary", "failed"), ended("topics", "failed"),
      ended("entity_mentions", "succeeded"),
    )} />);
    const alert = await screen.findByRole("alert");
    expect(alert.textContent).toBe("One or more assets failed to generate. Try again");
    expectNoRunPagePointer(alert);
  });
  it("says plainly when one job was cancelled elsewhere", async () => {
    const { rerender } = await generateAll();
    rerender(<AssetControls {...props} polledState={polled(
      ended("summary", "cancelled"), ended("topics", "succeeded"),
      ended("entity_mentions", "succeeded"),
    )} />);
    const alert = await screen.findByRole("alert");
    expect(alert.textContent).toBe(
      "Stopped before finishing because it was cancelled: summary. Try again",
    );
    expectNoRunPagePointer(alert);
  });
  it("agrees in number when several jobs were cancelled elsewhere", async () => {
    const { rerender } = await generateAll();
    rerender(<AssetControls {...props} polledState={polled(
      ended("summary", "cancelled"),
      { ...ended("topics", "cancelled"), jobError: "Cancelled by an operator." },
      ended("entity_mentions", "succeeded"),
    )} />);
    const alert = await screen.findByRole("alert");
    expect(alert.textContent).toBe(
      "Stopped before finishing because they were cancelled: summary, topics. topics: Cancelled by an operator. Try again",
    );
    expectNoRunPagePointer(alert);
  });
  it("does not report the user's own cancel as a failure", async () => {
    const fetch = mockFetch(
      { started: true, error: null, created: 3 },
      { cancelled: true },
    );
    const { rerender } = render(<AssetControls {...props} />);
    fireEvent.click(screen.getByRole("button", { name: "Generate all" }));
    await screen.findByText("Done. Reload the page to see the new content.");
    const running: PollableAssetState = {
      ...polled(...props.kinds.map((entry) => ({
        ...entry, jobActive: true, jobId: `job-${entry.kind}`, jobStatus: "running" as const,
      }))),
      anyActive: true,
    };
    rerender(<AssetControls {...props} polledState={running} />);
    fireEvent.click(screen.getByRole("button", { name: "Cancel summary" }));
    await screen.findByText("Cancel requested. Reload the page to see whether it stopped.");
    expect(fetch.mock.calls[1][0]).toBe("/runs/run-1/assets/job-summary/cancel");
    rerender(<AssetControls {...props} polledState={polled(
      ended("summary", "cancelled"), ended("topics", "succeeded"),
      ended("entity_mentions", "succeeded"),
    )} />);
    expect(await screen.findByText(/Done\. Reload the page to see the new content\./)).toBeTruthy();
    expect(screen.queryByRole("alert")).toBeNull();
  });
  it("returns to idle when the user cancelled every job it started", async () => {
    mockFetch({ started: true, error: null, created: 1 }, { cancelled: true });
    const stale = props.kinds.map((entry) => ({ ...entry, hasAsset: true, stale: true }));
    const { rerender } = render(<AssetControls {...props} kinds={stale} />);
    fireEvent.click(screen.getByRole("button", { name: "Regenerate summary" }));
    await screen.findByText("Done. Reload the page to see the new content.");
    rerender(<AssetControls {...props} kinds={stale} polledState={{
      ...polled({ ...stale[0], jobActive: true, jobId: "job-summary", jobStatus: "running" }),
      anyActive: true,
    }} />);
    fireEvent.click(screen.getByRole("button", { name: "Cancel summary" }));
    await screen.findByText("Cancel requested. Reload the page to see whether it stopped.");
    rerender(<AssetControls {...props} kinds={stale} polledState={polled(
      { ...ended("summary", "cancelled"), hasAsset: true },
    )} />);
    expect(await screen.findByRole("button", { name: "Regenerate all" })).toBeTruthy();
    expect(screen.queryByRole("alert")).toBeNull();
    expect(screen.queryByText(/Generated\. Reload/)).toBeNull();
  });
  it("judges a single-kind regenerate by that kind only", async () => {
    mockFetch({ started: true, error: null, created: 1 });
    const stale = props.kinds.map((entry) => ({ ...entry, hasAsset: true, stale: true }));
    const { rerender } = render(<AssetControls {...props} kinds={stale} />);
    fireEvent.click(screen.getByRole("button", { name: "Regenerate summary" }));
    await screen.findByText("Done. Reload the page to see the new content.");
    // Topics still reports the failure of an older job.
    rerender(<AssetControls {...props} kinds={stale} polledState={polled(
      ended("summary", "succeeded"), ended("topics", "failed"),
      { ...ended("entity_mentions", "cancelled"), hasAsset: true },
    )} />);
    expect(await screen.findByText(/Done\. Reload the page to see the new content\./)).toBeTruthy();
    expect(screen.queryByRole("alert")).toBeNull();
  });
  it("retries the same stale kind after a JSON-level error", async () => {
    const fetch = mockFetch(
      { started: false, error: "Worker unavailable", created: 0 },
      { started: true, error: null, created: 1 },
    );
    render(
      <AssetControls
        {...props}
        kinds={props.kinds.map((entry) => ({
          ...entry,
          hasAsset: true,
          stale: true,
        }))}
      />,
    );
    expect(screen.getByRole("button", { name: "Regenerate all" })).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Regenerate topics" }));
    expect(await screen.findByRole("alert")).toHaveProperty(
      "textContent",
      "Worker unavailable Try again",
    );
    fireEvent.click(screen.getByRole("button", { name: "Try again" }));
    await screen.findByText("Done. Reload the page to see the new content.");
    for (const [, init] of fetch.mock.calls)
      expect(String(init.body)).toBe("csrf_token=generate-token&kind=topics");
  });
  it("surfaces HTTP errors from apiFetch", async () => {
    vi.stubGlobal(
      "fetch",
      vi
        .fn()
        .mockResolvedValue(
          new Response(JSON.stringify({ detail: "CSRF expired" }), {
            status: 403,
          }),
        ),
    );
    render(<AssetControls {...props} />);
    fireEvent.click(screen.getByRole("button", { name: "Generate all" }));
    expect((await screen.findByRole("alert")).textContent).toContain(
      "CSRF expired",
    );
  });
  it("retries failed cancellation and keeps cancellation pending until reload", async () => {
    const fetch = mockFetch({ cancelled: false }, { cancelled: true });
    render(
      <AssetControls
        {...props}
        anyActive
        kinds={[
          {
            ...props.kinds[0],
            jobActive: true,
            jobId: "job-1",
            jobStatus: "running",
          },
        ]}
      />,
    );
    expect(
      (
        screen.getByRole("button", {
          name: "Generate all",
        }) as HTMLButtonElement
      ).disabled,
    ).toBe(true);
    expect(screen.getByText(/summary: running/)).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Cancel summary" }));
    await screen.findByRole("alert");
    fireEvent.click(screen.getByRole("button", { name: "Cancel summary" }));
    await screen.findByText("Cancel requested. Reload the page to see whether it stopped.");
    expect(fetch.mock.calls[1][0]).toBe("/runs/run-1/assets/job-1/cancel");
    expect(String(fetch.mock.calls[1][1].body)).toBe("csrf_token=cancel-token");
    expect(
      (
        screen.getByRole("button", {
          name: "Cancel summary",
        }) as HTMLButtonElement
      ).disabled,
    ).toBe(true);
  });
  it("integrates empty and available outlines, preserves gating, and uses the panel runId", async () => {
    const fetch = mockFetch({ started: true, error: null, created: 3 });
    const panelProps = {
      runId: "editor-run",
      segments: [],
      capability: { seekEnabled: false, mediaDuration: null, reasons: [] },
      onJump: vi.fn(),
      assetControls: props,
    };
    const { rerender, container } = render(
      <OutlinePanel {...panelProps} outline={outline} />,
    );
    expect(
      screen.getByText("No outline was generated for this transcript."),
    ).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Generate all" }));
    await waitFor(() => expect(fetch).toHaveBeenCalledTimes(1));
    expect(fetch.mock.calls[0][0]).toBe("/runs/editor-run/assets/generate");
    rerender(
      <OutlinePanel
        {...panelProps}
        outline={{ ...outline, available: true, assetStale: true }}
      />,
    );
    expect(
      container
        .querySelector("summary")
        ?.nextElementSibling?.getAttribute("aria-label"),
    ).toBe("Asset controls");
    expect(screen.getByText(/This outline was built/)).toBeTruthy();
    rerender(
      <OutlinePanel {...panelProps} outline={{ ...outline, gated: true }} />,
    );
    expect(container.innerHTML).toBe("");
  });
});
