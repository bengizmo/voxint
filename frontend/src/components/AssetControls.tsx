import { useCallback, useEffect, useState } from "react";

import { apiFetch, ApiError } from "../lib/api-client";
import type { PollableAssetState } from "../lib/enrichment-polling";

export interface AssetControlsProps {
  runId: string;
  gatesOpen: boolean;
  sourceProblem: string | null;
  anyActive: boolean;
  kinds: PollableAssetState["kinds"];
  csrfGenerate: string;
  csrfCancel: string;
  polledState?: PollableAssetState | null;
  onActive?: () => void;
}

type AssetPhase = "idle" | "generating" | "generated" | "completed" | "error";

type GenerationOutcome =
  | { kind: "completed" }
  | { kind: "idle" }
  | { kind: "error"; message: string };

type AssetKindState = PollableAssetState["kinds"][number];

/** The sentence, then each job's own error text where it recorded one. */
function withJobErrors(sentence: string, entries: AssetKindState[]): string {
  const details = entries
    .filter((entry) => entry.jobError)
    .map((entry) => `${entry.title}: ${entry.jobError}`);
  return details.length > 0 ? `${sentence} ${details.join("; ")}` : sentence;
}

/**
 * How the jobs this panel started ended, once polling reports none active.
 * A single-kind regenerate is judged by that kind alone, since the poll still
 * reports older jobs of the other kinds. A job the user cancelled here is
 * not a failure; one cancelled elsewhere is reported as stopped.
 */
function generationOutcome(
  kinds: PollableAssetState["kinds"],
  retryKind: string | undefined,
  userCancelled: Record<string, unknown>,
): GenerationOutcome {
  const started = kinds.filter(
    (entry) => retryKind === undefined || entry.kind === retryKind,
  );
  const judged = started.filter(
    (entry) => !(entry.jobId !== null && entry.jobId in userCancelled),
  );
  const failed = judged.filter((entry) => entry.jobStatus === "failed");
  if (failed.length > 0)
    return {
      kind: "error",
      message: withJobErrors("One or more assets failed to generate.", failed),
    };
  const stopped = judged.filter((entry) => entry.jobStatus === "cancelled");
  if (stopped.length > 0) {
    const subject = stopped.length === 1 ? "it was" : "they were";
    const titles = stopped.map((entry) => entry.title).join(", ");
    return {
      kind: "error",
      message: withJobErrors(
        `Stopped before finishing because ${subject} cancelled: ${titles}.`,
        stopped,
      ),
    };
  }
  if (started.length > 0 && judged.length === 0) return { kind: "idle" };
  return { kind: "completed" };
}

export function AssetControls({
  runId,
  gatesOpen,
  sourceProblem,
  anyActive,
  kinds,
  csrfGenerate,
  csrfCancel,
  polledState,
  onActive,
}: AssetControlsProps): React.JSX.Element {
  const [phase, setPhase] = useState<AssetPhase>("idle");
  const [error, setError] = useState<string | null>(null);
  const [retryKind, setRetryKind] = useState<string | undefined>();
  const [cancelStates, setCancelStates] = useState<
    Record<string, "pending" | "requested">
  >({});
  const [cancelErrors, setCancelErrors] = useState<Record<string, string>>({});

  const displayKinds = polledState?.kinds ?? kinds;
  const displayActive = polledState
    ? polledState.anyActive
    : anyActive || kinds.some((entry) => entry.jobActive);

  useEffect(() => {
    if (phase === "generated" && polledState && !polledState.anyActive) {
      const outcome = generationOutcome(polledState.kinds, retryKind, cancelStates);
      if (outcome.kind === "error") {
        setError(outcome.message);
        setPhase("error");
      } else {
        setPhase(outcome.kind);
      }
    }
  }, [phase, polledState, retryKind, cancelStates]);

  const generate = useCallback(
    async (kind?: string) => {
      if (!gatesOpen || sourceProblem !== null || phase === "generating")
        return;
      setPhase("generating");
      setError(null);
      setRetryKind(kind);
      try {
        const body = new URLSearchParams({ csrf_token: csrfGenerate });
        if (kind) body.set("kind", kind);
        const response = await apiFetch(`/runs/${runId}/assets/generate`, {
          method: "POST",
          headers: {
            Accept: "application/json",
            "Content-Type": "application/x-www-form-urlencoded",
          },
          body,
        });
        const result = (await response.json()) as {
          started: boolean;
          error: string | null;
          created: number;
        };
        if (result.error || !result.started || result.created === 0) {
          setError(
            result.error ||
              "Nothing started. Reload the page to see what is already running, then try again.",
          );
          setPhase("error");
        } else {
          setPhase("generated");
          onActive?.();
        }
      } catch (err) {
        setError(
          err instanceof ApiError ? err.detail : "Generation could not start.",
        );
        setPhase("error");
      }
    },
    [runId, csrfGenerate, gatesOpen, sourceProblem, phase, onActive],
  );

  const cancel = useCallback(
    async (jobId: string) => {
      if (cancelStates[jobId]) return;
      setCancelStates((states) => ({ ...states, [jobId]: "pending" }));
      setCancelErrors((errors) => ({ ...errors, [jobId]: "" }));
      try {
        const response = await apiFetch(
          `/runs/${runId}/assets/${jobId}/cancel`,
          {
            method: "POST",
            headers: {
              Accept: "application/json",
              "Content-Type": "application/x-www-form-urlencoded",
            },
            body: new URLSearchParams({ csrf_token: csrfCancel }),
          },
        );
        const result = (await response.json()) as { cancelled: boolean };
        if (!result.cancelled)
          throw new Error("Cancellation was not accepted.");
        setCancelStates((states) => ({ ...states, [jobId]: "requested" }));
      } catch (err) {
        setCancelErrors((errors) => ({
          ...errors,
          [jobId]:
            err instanceof ApiError
              ? err.detail
              : "Could not cancel. Try again.",
        }));
        setCancelStates((states) => {
          const next = { ...states };
          delete next[jobId];
          return next;
        });
      }
    },
    [runId, csrfCancel, cancelStates],
  );

  if (!gatesOpen)
    return (
      <p className="muted text-sm">
        Summaries and topics are off. They need two settings on: “Turn on AI clean-up”
        (Settings → AI) and “Summaries and topics” (Settings → General, under
        Advanced).
      </p>
    );
  if (sourceProblem !== null)
    return <p className="notice text-sm">{sourceProblem}</p>;

  const allHaveAssets =
    displayKinds.length > 0 && displayKinds.every((entry) => entry.hasAsset);

  return (
    <section className="text-sm" aria-label="Asset controls">
      {phase === "idle" && (
        <button
          type="button"
          disabled={displayActive || displayKinds.length === 0}
          onClick={() => void generate()}
        >
          {allHaveAssets ? "Regenerate all" : "Generate all"}
        </button>
      )}
      {(phase === "generating" || (phase === "idle" && displayActive)) && (
        <p className="muted" role="status">
          Generating…
        </p>
      )}
      {phase === "generated" && (
        <p className="notice" role="status">
          {displayActive
            ? "Generating…"
            : "Done. Reload the page to see the new content."}
        </p>
      )}
      {phase === "completed" && (
        <p className="notice" role="status">
          Done. Reload the page to see the new content.{" "}
          <button
            type="button"
            className="inline"
            onClick={() => void generate()}
          >
            Regenerate all
          </button>
        </p>
      )}
      {phase === "error" && (
        <p className="notice" role="alert">
          {error}{" "}
          <button type="button" onClick={() => void generate(retryKind)}>
            Try again
          </button>
        </p>
      )}
      {displayKinds.map((entry) =>
        entry.jobActive ? (
          <p key={entry.kind}>
            {entry.title}: {entry.jobStatus || "Generating…"}{" "}
            {entry.jobId && (
              <>
                <button
                  type="button"
                  className="inline"
                  disabled={!!cancelStates[entry.jobId]}
                  onClick={() => void cancel(entry.jobId!)}
                  aria-label={`Cancel ${entry.title}`}
                >
                  {cancelStates[entry.jobId] === "pending"
                    ? "Cancelling…"
                    : "Cancel"}
                </button>
                {cancelStates[entry.jobId] === "requested" && (
                  <span className="muted" role="status">
                    {" "}
                    Cancel requested. Reload the page to see whether it stopped.
                  </span>
                )}
                {cancelErrors[entry.jobId] && (
                  <span className="notice" role="alert">
                    {" "}
                    {cancelErrors[entry.jobId]}
                  </span>
                )}
              </>
            )}
          </p>
        ) : entry.hasAsset && entry.stale && phase === "idle" ? (
          <p key={entry.kind}>
            {entry.title}:{" "}
            <button
              type="button"
              className="inline"
              onClick={() => void generate(entry.kind)}
              aria-label={`Regenerate ${entry.title}`}
            >
              Regenerate
            </button>
          </p>
        ) : null,
      )}
    </section>
  );
}
