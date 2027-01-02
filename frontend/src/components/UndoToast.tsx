import { useCallback, useEffect, useRef, useState } from "react";

import { ApiError, apiFetch } from "../lib/api-client";
import type { WriteGuard } from "../lib/editor-mutations";
import { mergeUndoText, nameUndoText } from "../lib/naming";
import { groupOf, type LabelStateShape } from "../lib/speaker-bands";
import { humanizeLabel } from "../lib/speaker-groups";
import type { WordMarksPayload } from "../lib/word-marks";
import { DroppedResponse, FORM_HEADERS, isBusy, sendWrite, useRematch, withSeen } from "../lib/rematch";
import type { JoinSpeakerChange, LabelsResult } from "./SpeakerRail";

type UndoPayload = NonNullable<LabelsResult["undo"]>;

interface UndoToastProps {
  undo: UndoPayload;
  runId: string;
  reviewToken: string;
  claimCsrf: string | null;
  onClaimLost: () => void;
  onUndone: (data: LabelsResult) => void;
  onMarksUndone?: (data: WordMarksPayload) => void;
  onUndoStart?: () => void;
  // Always runs after adoption/conflict handling and release of the write
  // guard, including errors, so callers can flush deferred reads.
  onUndoSettled?: (success: boolean) => void;
  onDismiss: () => void;
  // Called after a non-claim 409 (the action was re-ruled, the window ran
  // out, the speaker it would restore is archived, a rename's undo was
  // refused, or a split's join was refused: an undo is never guaranteed),
  // while the write guard is still held, so the caller can refetch
  // server truth before any other edit runs (issue #718). It must settle
  // promptly and never reject: the guard stays held until it does.
  onConflict?: () => Promise<void>;
  // Shared by the editor, rail, and merge suggestion. Undo holds it through
  // conflict refetches so whole-run responses cannot land out of order.
  // `busy` disables the button while another edit holds it.
  writeGuard?: WriteGuard;
}

const UNDO_COPY: Record<UndoPayload["kind"], string> = {
  "word-mark": "Clean-up mark saved.",
  enroll: "Named this voice.",
  name: "Renamed this voice.",
  decide: "Decision saved.",
  merge: "Voices merged.",
  relabel: "Line speaker changed.",
  split: "Line split.",
  join: "Joined the line.",
};

const TOAST_STYLE: React.CSSProperties = {
  position: "fixed",
  bottom: "var(--space-4, 1rem)",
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
  maxWidth: "min(22rem, calc(100vw - 2rem))",
  animation: "toast-in 0.18s ease-out",
};

// What a successful undo says, for the undos whose result is not visible
// where the operator is looking (#880): a merge's voices come back as
// separate cards in the rail, which may be off screen, and a ruling's voice
// goes back to how it was (#893). Null for the rest.
export function undoneText(
  undo: UndoPayload,
  note: string | null | undefined,
  labels: readonly LabelStateShape[] = [],
  // The voices a line or piece shows; absent, every voice counts as one.
  owners?: ReadonlySet<string>,
): string | null {
  if (undo.kind === "merge") {
    return note ? `Merge undone. The voices are separate again. ${note}` : "Merge undone. The voices are separate again.";
  }
  if ((undo.kind === "decide" || undo.kind === "enroll") && undo.label) {
    const voice = humanizeLabel(undo.label);
    const state = labels.find((s) => s.label === undo.label);
    if (!state) return "Undone.";
    // As the rail files it: a voice a line shows is never "too short".
    if (groupOf(state, owners?.has(undo.label) ?? true) === "needsYou") {
      return `Undone: ${voice} needs you again.`;
    }
    return state.displayName && state.displayName !== voice
      ? `Undone: ${voice} is ${state.displayName} again.`
      : "Undone.";
  }
  return null;
}

/** The undone notice's text, cleared for good as soon as a newer undo toast
 * appears: otherwise the newer toast would only hide it, and it would come
 * back about something long past once that toast went (#880). */
export function useUndoneNotice(
  undo: UndoPayload | null | undefined,
): [string | null, (text: string | null) => void, () => void] {
  const [note, setNote] = useState<string | null>(null);
  const dismiss = useCallback(() => setNote(null), []);
  useEffect(() => {
    if (undo) setNote(null);
  }, [undo]);
  return [note, setNote, dismiss];
}

const UNDONE_NOTICE_MS = 5000;

/** A short confirmation after an undo, in the undo toast's place. */
export function UndoneNotice({ text, onDismiss }: { text: string; onDismiss: () => void }) {
  useEffect(() => {
    const timer = setTimeout(onDismiss, UNDONE_NOTICE_MS);
    return () => clearTimeout(timer);
  }, [text, onDismiss]);
  return (
    <div style={TOAST_STYLE} role="status" aria-live="polite">
      <span style={{ flex: 1, fontSize: "0.875rem" }}>{text}</span>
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

/** A split piece's relabel toast (#893): only the piece changed, not the line. */
export function pieceUndoText(speaker: string): string {
  return `This piece now reads ${speaker}.`;
}

/** A clean-up mark's toast (#893): what happened to which word. */
export function wordMarkUndoText(action: "keep" | "omit" | "clear", word: string): string | null {
  if (!word) return null;
  // "Left out 'stay.'", not "'stay.'.": the word's own stop ends the sentence.
  const end = /[.!?]$/.test(word) ? "" : ".";
  if (action === "keep") return `Kept '${word}'${end}`;
  if (action === "omit") return `Left out '${word}'${end}`;
  return `Cleared the mark on '${word}'${end}`;
}

// A join's idempotency key, derived from the line revision it joins and its
// scope: the one cut it joins (before word `scope`), or "all" for every part.
// Two tabs joining one cut and the whole line never share a key, while the
// split's toast and a two-part line's Join control (both its only cut) do.
export function joinNonce(revision: string, scope: number | "all"): string {
  return `join:${revision}:${scope}`;
}

// "Bob's", "Bob's and Carol's", "Bob's, Carol's and Dan's".
function possessives(names: readonly string[]): string {
  const owned = names.map((name) => `${name}'s`);
  if (owned.length <= 1) return owned.join("");
  return `${owned.slice(0, -1).join(", ")} and ${owned[owned.length - 1]}`;
}

/** What a join's toast says (#880). The server reports whose words the join
 * moved to another speaker (from attribution before and after, so a rename
 * in another tab never reads as the join's doing): say whose. `scope`
 * "parts" is a one-boundary join that left the line's other parts in place. */
export function joinUndoText(
  change: JoinSpeakerChange | null | undefined,
  scope: "line" | "parts" = "line",
): string {
  const joined = scope === "parts" ? "Joined the two pieces." : UNDO_COPY.join;
  if (!change || !change.kept || change.moved.length === 0 || change.pieces === 0) return joined;
    const reads = change.pieces === 1 ? "piece now reads" : "pieces now read";
  return `${joined} It keeps ${change.kept}; ${possessives(change.moved)} ${reads} as ${change.kept}.`;
}

// The undo route and its form fields for each kind. The nonce is derived from
// the undone action, so a retried click replays instead of undoing twice.
function undoRequest(undo: UndoPayload): [string, Record<string, string>] {
  if (undo.kind === "word-mark") {
    return ["word-mark", { mark_id: undo.markId, nonce: `undo:${undo.markId}` }];
  }
  if (undo.kind === "name") {
    return ["name", { event_id: undo.eventId, nonce: `undo:${undo.eventId}` }];
  }
  if (undo.kind === "split") {
    // The same nonce as the line's own Join controls: one join per revision,
    // whichever control sends it. It joins only the cut the split made.
    return [
      "split",
      {
        segment_id: undo.segmentId,
        word_index: String(undo.wordIndex),
        revision: undo.revision,
        pieces_token: undo.piecesToken,
        nonce: joinNonce(undo.revision, undo.wordIndex),
      },
    ];
  }
  if (undo.kind === "join") {
    return [
      "join",
      {
        segment_id: undo.segmentId,
        join_key: undo.joinKey,
        revision: undo.revision,
        restore_verified: undo.restoreVerified ? "true" : "false",
      },
    ];
  }
  if (undo.kind === "merge") {
    return [
      "merge",
      { merge_nonce: undo.mergeNonce, nonce: `undo:${undo.mergeNonce}` },
    ];
  }
  return [
    undo.kind,
    { decision_id: undo.decisionId, nonce: `undo:${undo.decisionId}` },
  ];
}

export function UndoToast({
  undo,
  runId,
  reviewToken,
  claimCsrf,
  onClaimLost,
  onUndone,
  onMarksUndone,
  onUndoStart,
  onUndoSettled,
  onDismiss,
  onConflict,
  writeGuard,
}: UndoToastProps) {
  const localBusyRef = useRef(false);
  const busyRef = writeGuard?.busyRef ?? localBusyRef;
  const rematch = useRematch();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  // The undo was refused only because the speaker it would restore is archived.
  // Restoring that speaker lets the same undo succeed, so the button stays.
  const [retryable, setRetryable] = useState(false);
  const timerRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  // Auto-dismiss at the deadline, but not once the toast shows why an undo
  // failed: that stays until the operator closes it (issue #718). A retryable
  // failure still watches the deadline, and past it says the window closed and
  // drops the Undo button rather than offer an undo that can only fail.
  useEffect(() => {
    if (error !== null && !retryable) return;
    const expire = retryable
      ? () => {
          setError("The time to undo this has run out.");
          setRetryable(false);
        }
      : onDismiss;
    const ms = new Date(undo.expiresAt).getTime() - Date.now();
    if (ms <= 0) {
      expire();
      return;
    }
    timerRef.current = setTimeout(expire, ms);
    return () => {
      if (timerRef.current) clearTimeout(timerRef.current);
    };
  }, [undo.expiresAt, onDismiss, error, retryable]);

  const doUndo = useCallback(async () => {
    if (busyRef.current || !claimCsrf) return;
    busyRef.current = true;
    setBusy(true);
    writeGuard?.setBusy(true);
    setError(null);
    setRetryable(false);
    let success = false;
    try {
      onUndoStart?.();
      const body = new URLSearchParams();
      body.append("token", reviewToken);
      body.append("csrf_token", claimCsrf);
      const [action, fields] = undoRequest(undo);
      for (const [key, value] of Object.entries(fields)) body.append(key, value);
      // A busy 409 is retried once with the same body, whatever the
      // sequence: an undo is not a speaker write (#935).
      const data = await sendWrite<WordMarksPayload | LabelsResult>(
        rematch,
        reviewToken,
        (seen) =>
          apiFetch(`/review/${runId}/undo/${action}`, {
            method: "POST",
            headers: FORM_HEADERS,
            body: withSeen(body, seen).toString(),
          }),
        { speakerWrite: false },
      );
      if (undo.kind === "word-mark") {
        onMarksUndone?.(data as WordMarksPayload);
      } else {
        onUndone(data as LabelsResult);
      }
      success = true;
    } catch (err) {
      if (err instanceof DroppedResponse) {
        // Answered for an earlier claim: nothing to show. One that landed
        // under this claim but was overtaken by newer labels is done: the
        // editor reads the run again to show it, and the toast goes (#935).
        if (err.landed !== undefined) {
          success = true;
          if (undo.kind === "word-mark") onMarksUndone?.(err.landed as WordMarksPayload);
          else onDismiss();
        }
      } else if (err instanceof ApiError && err.conflictKind === "claim") {
        onClaimLost();
        onDismiss();
      } else if (isBusy(err)) {
        // Voxint held the recording twice in a row; nothing was undone, and
        // the undo can be tried again.
        setError(err instanceof ApiError ? err.detail : "Could not undo.");
        setRetryable(true);
      } else if (err instanceof ApiError && err.conflictKind === "archived-speaker") {
        // The server names the speaker to restore, which for a merged speaker
        // is the one it was merged into.
        setError(`Can't undo: ${err.detail}`);
        setRetryable(true);
        await onConflict?.();
      } else if (
        err instanceof ApiError &&
        err.status === 409 &&
        (undo.kind === "name" || (undo.kind === "merge" && undo.oldName))
      ) {
        // A rename's undo can be refused (renamed again, the name used since,
        // the window closed): the server's reason says which, and how to
        // change the name back instead. A merge that renamed a voice is
        // undone with its rename, so it can be refused the same ways.
        setError(err.detail);
        await onConflict?.();
      } else if (err instanceof ApiError && err.status === 409) {
        const expired = Date.now() >= new Date(undo.expiresAt).getTime();
        setError(
          expired
            ? "The time to undo this has run out."
            : "Too late to undo. This was changed again since.",
        );
        await onConflict?.();
      } else {
        setError(err instanceof ApiError ? err.detail : "Could not undo.");
      }
    } finally {
      busyRef.current = false;
      setBusy(false);
      writeGuard?.setBusy(false);
      onUndoSettled?.(success);
    }
  }, [
    claimCsrf,
    reviewToken,
    undo,
    runId,
    onUndone,
    onMarksUndone,
    onUndoStart,
    onUndoSettled,
    onClaimLost,
    onDismiss,
    onConflict,
    busyRef,
    writeGuard,
    rematch,
  ]);

  const label =
    undo.kind === "name"
      ? nameUndoText(undo)
      : undo.kind === "merge"
        ? mergeUndoText(undo)
        : undo.kind === "enroll" && undo.speakerName
        ? `Named ${undo.speakerName}.`
        : (undo.kind === "decide" || undo.kind === "join" || undo.kind === "relabel" || undo.kind === "word-mark") && undo.summary
        ? undo.summary
        : UNDO_COPY[undo.kind];

  return (
    <div style={TOAST_STYLE} role="status" aria-live="polite">
      <span style={{ flex: 1, fontSize: "0.875rem" }}>
        {error ?? label}
      </span>
      {(!error || retryable) && (
        <button
          type="button"
          onClick={doUndo}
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
          {busy ? "Undoing…" : "Undo"}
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
