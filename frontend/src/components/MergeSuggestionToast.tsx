import { useCallback, useEffect, useRef, useState } from "react";

import { ApiError, apiFetch } from "../lib/api-client";
import type { WriteGuard } from "../lib/editor-mutations";
import type { MergeSuggestion } from "../lib/merge-candidates";
import { makeNonce } from "../lib/nonce";
import {
  answeredAtOther,
  FORM_HEADERS,
  isBusy,
  isHandled,
  refuseMoved,
  sendLanded,
  sendWrite,
  useRematch,
  withSeen,
} from "../lib/rematch";
import type { LabelsResult } from "./SpeakerRail";

interface MergePreview {
  labels: string[];
  // Each voice's resolution as the server sees it now.
  resolutions?: Record<string, string>;
  speakerId: string | null;
  speakerName: string;
  turnsMoved: number;
  expected: Record<string, string | null>;
  // The run's re-match sequence the preview was made at (#935).
  rematchSeq?: number;
}

interface MergeSuggestionToastProps {
  suggestion: MergeSuggestion;
  runId: string;
  reviewToken: string;
  onClaimLost: () => void;
  // `superseded`: it landed, but newer labels came first; keep only its undo.
  onMerged: (data: LabelsResult, options?: { superseded?: boolean }) => void;
  onDismiss: () => void;
  stacked?: boolean;
  writeGuard?: WriteGuard;
}

const AUTO_DISMISS_MS = 15_000;

export const ASSIGNED_CHANGED =
  "This voice was given to someone else since this was suggested, so nothing was merged.";

export const CHANGED_SINCE_SUGGESTED =
  "These voices changed since this was suggested, so nothing was merged. " +
  "Use the speaker list to put them together.";

const HUMAN_RULINGS: ReadonlySet<string> = new Set(["human_assign", "human_exclude", "human_unknown"]);

function rulingsChanged(suggestion: MergeSuggestion, preview: MergePreview): boolean {
  const now = preview.resolutions;
  if (!now) return false;
  return suggestion.candidateLabels.some((label) => HUMAN_RULINGS.has(now[label] ?? ""));
}

export function MergeSuggestionToast({
  suggestion,
  runId,
  reviewToken,
  onClaimLost,
  onMerged,
  onDismiss,
  stacked = false,
  writeGuard,
}: MergeSuggestionToastProps) {
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const localBusyRef = useRef(false);
  const busyRef = writeGuard?.busyRef ?? localBusyRef;
  const rematch = useRematch();
  const timerRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  const onDismissRef = useRef(onDismiss);
  onDismissRef.current = onDismiss;

  // The toast waits while the pointer or keyboard focus is in it, and starts
  // a fresh 15 s when both leave: a reader is never timed out mid-decision
  // (#935).
  const hoverRef = useRef(false);
  const focusRef = useRef(false);
  const stopTimer = useCallback(() => {
    if (timerRef.current) clearTimeout(timerRef.current);
    timerRef.current = null;
  }, []);
  const startTimer = useCallback(() => {
    stopTimer();
    if (hoverRef.current || focusRef.current) return;
    timerRef.current = setTimeout(() => onDismissRef.current(), AUTO_DISMISS_MS);
  }, [stopTimer]);
  useEffect(() => {
    startTimer();
    return stopTimer;
  }, [startTimer, stopTimer]);

  const doMerge = useCallback(async () => {
    if (busyRef.current) return;
    // The guard covers the preview too: the merge sends the preview's expected
    // rulings, so no other write may change them in between.
    busyRef.current = true;
    setBusy(true);
    writeGuard?.setBusy(true);
    setError(null);
    stopTimer();
    try {
      const allLabels = [suggestion.assignedLabel, ...suggestion.candidateLabels];
      const previewBody = new URLSearchParams();
      previewBody.append("token", reviewToken);
      previewBody.append("target", suggestion.targetSpeakerId);
      for (const l of allLabels) previewBody.append("labels", l);
      let sentSeq: number | null = null;
      const preview = await sendWrite<MergePreview>(
        rematch,
        reviewToken,
        (seen) => {
          sentSeq = seen;
          return apiFetch(`/review/${runId}/merge/preview`, {
            method: "POST",
            headers: FORM_HEADERS,
            body: withSeen(previewBody, seen).toString(),
          });
        },
        { speakerWrite: true },
      );
      // Answered at another sequence than it was asked at: the voices moved
      // while it was built, so nothing is merged. The editor reads them again
      // and says what changed (#935).
      if (answeredAtOther(sentSeq, preview)) {
        await refuseMoved(rematch);
        return;
      }
      // Its own voice was ruled again since the suggestion (another tab gave
      // it to someone else, say): merging would follow that ruling unseen.
      if (
        suggestion.assignedDecisionId &&
        (preview.expected[suggestion.assignedLabel] ?? null) !== suggestion.assignedDecisionId
      ) {
        setError(ASSIGNED_CHANGED);
        return;
      }
      // The suggestion was made for voices nobody had ruled. If another tab
      // ruled one since (assigned it to someone else, say), merging would
      // overwrite that ruling unseen (#935).
      if (rulingsChanged(suggestion, preview)) {
        setError(CHANGED_SINCE_SUGGESTED);
        return;
      }

      const mergeBody = new URLSearchParams();
      mergeBody.append("token", reviewToken);
      mergeBody.append("nonce", makeNonce());
      mergeBody.append("expected", JSON.stringify(preview.expected));
      if (preview.speakerId) mergeBody.append("speaker_id", preview.speakerId);
      for (const l of preview.labels) mergeBody.append("labels", l);
      // The merge posts the preview's sequence (#935).
      const { data, superseded } = await sendLanded<LabelsResult>(
        rematch,
        reviewToken,
        (seen) =>
          apiFetch(`/review/${runId}/merge`, {
            method: "POST",
            headers: FORM_HEADERS,
            body: withSeen(mergeBody, seen).toString(),
          }),
        { speakerWrite: true, seen: preview.rematchSeq },
      );
      if (superseded) onMerged(data, { superseded: true });
      else onMerged(data);
    } catch (err) {
      if (isHandled(err)) {
        // Voxint re-matched this recording: the editor says what changed,
        // and drops this toast if its voices moved (#935).
      } else if (err instanceof ApiError && err.conflictKind === "claim") {
        onClaimLost();
        onDismiss();
      } else if (isBusy(err)) {
        setError(err instanceof ApiError ? err.detail : "Could not merge these voices.");
      } else if (err instanceof ApiError && err.status === 409) {
        setError(CHANGED_SINCE_SUGGESTED);
      } else {
        setError(err instanceof ApiError ? err.detail : "Could not merge these voices.");
      }
    } finally {
      busyRef.current = false;
      setBusy(false);
      writeGuard?.setBusy(false);
    }
  }, [suggestion, reviewToken, runId, onMerged, onClaimLost, onDismiss, busyRef, writeGuard, stopTimer, rematch]);

  const candidateNames = suggestion.candidateNames.join(", ");

  return (
    <div
      style={{
        position: "fixed",
        bottom: stacked ? "calc(var(--space-4, 1rem) + 4rem)" : "var(--space-4, 1rem)",
        right: "var(--space-4, 1rem)",
        background: "var(--paper, #fff)",
        color: "var(--ink, #222)",
        border: "1px solid var(--line, #ccc)",
        borderRadius: "var(--r-md, 0.5rem)",
        boxShadow: "var(--shadow-1, 0 1px 3px rgba(0,0,0,0.12))",
        padding: "0.75rem 1rem",
        display: "flex",
        alignItems: "center",
        gap: "0.75rem",
        zIndex: 1200,
        maxWidth: "min(28rem, calc(100vw - 2rem))",
        animation: "toast-in 0.18s ease-out",
      }}
      role="status"
      aria-live="polite"
      onMouseEnter={() => {
        hoverRef.current = true;
        stopTimer();
      }}
      onMouseLeave={() => {
        hoverRef.current = false;
        if (!error && !busy) startTimer();
      }}
      onFocus={() => {
        focusRef.current = true;
        stopTimer();
      }}
      onBlur={(event) => {
        if (event.currentTarget.contains(event.relatedTarget as Node | null)) return;
        focusRef.current = false;
        if (!error && !busy) startTimer();
      }}
    >
      <span style={{ flex: 1, fontSize: "0.875rem" }}>
        {error ?? `${candidateNames} also ${suggestion.candidateLabels.length === 1 ? "sounds" : "sound"} like ${suggestion.targetSpeakerName}. Merge?`}
      </span>
      {!error && (
        <button
          type="button"
          onClick={() => void doMerge()}
          disabled={busy || (writeGuard?.busy ?? false)}
          style={{
            background: "none",
            border: "none",
            color: "var(--accent, teal)",
            fontWeight: 600,
            cursor: busy ? "wait" : "pointer",
            fontSize: "0.875rem",
            padding: "0.25rem 0.5rem",
            whiteSpace: "nowrap",
          }}
        >
          {busy ? "Merging…" : `Merge${suggestion.candidateLabels.length > 1 ? " all" : ""}`}
        </button>
      )}
      <button
        type="button"
        onClick={onDismiss}
        aria-label="Dismiss"
        style={{
          background: "none",
          border: "none",
          color: "var(--ink-muted, #888)",
          cursor: "pointer",
          fontSize: "1rem",
          lineHeight: 1,
          padding: "0.125rem",
        }}
      >
        ×
      </button>
    </div>
  );
}
