import { useCallback, useEffect, useRef, useState, type ReactNode } from "react";

import { ApiError, apiFetch } from "../lib/api-client";
import { useModalDialog } from "../lib/dialog";
import {
  asksFirst,
  confirmCopy,
  nameTakenFrom,
  planFromConflict,
  type NameTaken,
  type NamingPlan,
} from "../lib/naming";
import { makeNonce } from "../lib/nonce";
import {
  answeredAtOther,
  DroppedResponse,
  isRematched,
  type RematchChannel,
  refuseMoved,
  sendWrite,
  useLatestSeq,
  useRematch,
  withSeen,
} from "../lib/rematch";
import type { LabelsResult } from "./SpeakerRail";

// Said when a voice changed under a confirmed rename into something the
// operator was never shown.
/** Whether a fresh plan still does what the confirmed one said it would. */
function sameIntent(fresh: NamingPlan, confirmed: NamingPlan): boolean {
  if (fresh.speakerId !== confirmed.speakerId) return false;
  // The voice the write rules on: a fresh plan on another label of the same
  // saved voice would rule on a voice the operator never chose (#935).
  if ((fresh.label ?? null) !== (confirmed.label ?? null)) return false;
  if (fresh.action === "noop") return true;
  return (
    fresh.action === confirmed.action &&
    fresh.placeholder === confirmed.placeholder &&
    fresh.oldName === confirmed.oldName
  );
}

export const CHANGED_MEANWHILE =
  "This voice was named in another tab meanwhile, so nothing was saved. " +
  "Check who it is now, then name it again if you still want to.";

export const CHANGED_AFTER_CONFIRM =
  "This voice was named in another tab while you were confirming, so nothing was saved. " +
  "Check who it is now, then name it again if you still want to.";

/** The confirm step before an auto-saved "Voice N" is renamed: names the other
 * recordings the new name reaches. Esc, Cancel and a backdrop click all
 * decline. */
export function NamingConfirm({
  plan,
  changed,
  onAnswer,
}: {
  plan: NamingPlan;
  changed: boolean;
  onAnswer: (confirmed: boolean) => void;
}) {
  const panelRef = useRef<HTMLDivElement>(null);
  const confirmRef = useRef<HTMLButtonElement>(null);
  const decline = useCallback(() => onAnswer(false), [onAnswer]);
  useModalDialog({ open: true, onClose: decline, panelRef, initialFocusRef: confirmRef });
  const copy = confirmCopy(plan, Math.round((plan.undoSeconds ?? 300) / 60));
  return (
    <div
      className="naming-confirm-backdrop"
      onClick={(e) => {
        if (e.target === e.currentTarget) decline();
      }}
      style={{
        position: "fixed",
        inset: 0,
        background: "rgba(0,0,0,.5)",
        display: "flex",
        alignItems: "center",
        justifyContent: "center",
        zIndex: 1300,
        padding: "1rem",
      }}
    >
      <div
        ref={panelRef}
        role="dialog"
        aria-modal="true"
        aria-labelledby="naming-confirm-title"
        className="naming-confirm"
        style={{
          background: "var(--paper, Canvas)",
          color: "var(--ink, CanvasText)",
          border: "1px solid var(--line, GrayText)",
          borderRadius: ".6rem",
          padding: "1.25rem 1.5rem",
          maxWidth: "30rem",
          width: "100%",
          maxHeight: "85vh",
          overflowY: "auto",
        }}
      >
        {changed && (
          <p role="alert" className="text-sm">
            Something changed since you looked. Check the list again.
          </p>
        )}
        <h2 id="naming-confirm-title" className="text-base" style={{ marginTop: 0 }}>
          {copy.title}
        </h2>
        {copy.recordings.length > 0 && (
          <ul className="text-sm">
            {copy.recordings.map((recording) => (
              <li key={recording.runId}>
                <a href={recording.href} target="_blank" rel="noopener">
                  {recording.title}
                </a>
              </li>
            ))}
            {copy.more > 0 && <li>and {copy.more} more</li>}
          </ul>
        )}
        {copy.lines.map((line) => (
          <p key={line} className="text-sm">
            {line}
          </p>
        ))}
        <p className="text-sm muted">
          Activity notes keep the old name: they record what was shown at the time. Saved quotes show the new name.
        </p>
        <div className="card-actions">
          <button ref={confirmRef} type="button" onClick={() => onAnswer(true)}>
            {copy.confirmLabel}
          </button>
          <button type="button" className="secondary" onClick={decline}>
            Cancel
          </button>
        </div>
      </div>
    </div>
  );
}

export type NamingResult =
  // `superseded`: it landed, but newer labels were adopted before its answer
  // (#935); the editor reads the run again, and only its undo is taken.
  | { kind: "done"; data: LabelsResult; superseded?: true }
  | { kind: "cancelled" }
  | { kind: "taken"; taken: NameTaken; message: string }
  | { kind: "claim-lost" }
  // Voxint re-matched this recording since the plan (#935): nothing was
  // written, the fresh labels and their notice are on screen (or on their
  // way), and the caller keeps the typed name.
  | { kind: "rematched" }
  | { kind: "error"; message: string };

type Answer = boolean | "rematched";

interface Pending {
  plan: NamingPlan;
  changed: boolean;
  resolve: (answer: Answer) => void;
}

/** One way to name a voice from the console: ask the server for the plan,
 * show the confirm step when the name reaches other recordings, then
 * post with the plan's fingerprint, so what is applied is exactly what was
 * shown. When the plan changed meanwhile the server answers with the fresh
 * one, which is shown again. Returns the outcome; the caller adopts the labels
 * and the undo payload. */
export function useNamingFlow(
  runId: string,
  reviewToken: string | null,
  // The editor's re-match channel, for the editor itself, which provides the
  // context rather than sits under it. Others read the context.
  channel?: RematchChannel | null,
): {
  submit: (
    planPath: string,
    postPath: string,
    fields: Record<string, string>,
    refuse?: (plan: NamingPlan) => string | null,
  ) => Promise<NamingResult>;
  dialog: ReactNode;
} {
  const [pending, setPending] = useState<Pending | null>(null);
  const pendingRef = useRef<Pending | null>(null);
  useEffect(() => {
    pendingRef.current = pending;
  }, [pending]);
  // A dialog left open when the editor unmounts declines.
  useEffect(() => () => pendingRef.current?.resolve(false), []);
  const fromContext = useRematch();
  const rematch = channel === undefined ? fromContext : channel;
  const rematchRef = useRef(rematch);
  rematchRef.current = rematch;
  const latest = useLatestSeq(rematch);
  // A plan made at another sequence than the newest the editor knows of
  // describes voices that moved (#935), a restore that lowered it included.
  const outdated = (plan: NamingPlan): boolean => {
    const known = rematchRef.current?.latest() ?? null;
    return known !== null && plan.rematchSeq != null && known !== plan.rematchSeq;
  };
  // Any other sequence while the confirm is open closes it; nothing is sent.
  useEffect(() => {
    if (pending && latest !== null && pending.plan.rematchSeq != null && latest !== pending.plan.rematchSeq) {
      pending.resolve("rematched");
    }
  }, [pending, latest]);

  const ask = useCallback(
    (plan: NamingPlan, changed: boolean) =>
      new Promise<Answer>((resolve) => setPending({ plan, changed, resolve })),
    [],
  );

  const submit = useCallback(
    async (
      planPath: string,
      postPath: string,
      fields: Record<string, string>,
      // A caller's last word on a plan, fresh ones included: a message
      // refuses it before anything is shown or written, null lets it go.
      refuse?: (plan: NamingPlan) => string | null,
    ): Promise<NamingResult> => {
      if (!reviewToken) return { kind: "cancelled" };
      const channel = rematchRef.current;
      // The sequence this naming started from: a plan made after a later
      // re-match names voices the operator has not seen yet.
      const startSeq = channel?.seen() ?? null;
      const failed = (err: unknown): NamingResult => {
        // Overtaken (a plan included, which wrote nothing): cancelled. The
        // naming POST's own landed answer is taken below, not here.
        if (err instanceof DroppedResponse) return { kind: "cancelled" };
        if (isRematched(err)) return { kind: "rematched" };
        if (err instanceof ApiError && err.conflictKind === "claim") {
          return { kind: "claim-lost" };
        }
        const taken = nameTakenFrom(err);
        if (taken) return { kind: "taken", taken, message: (err as ApiError).detail };
        return {
          kind: "error",
          message: err instanceof ApiError ? err.detail : "Naming failed.",
        };
      };
      let plan: NamingPlan;
      try {
        const query = new URLSearchParams({
          token: reviewToken,
          display_name: fields.display_name ?? "",
        });
        // The plan and the write must read the same voice.
        if (fields.label) query.set("label", fields.label);
        plan = await sendWrite<NamingPlan>(
          channel,
          reviewToken,
          (seen) =>
            apiFetch(`/review/${runId}${planPath}?${withSeen(query, seen).toString()}`, {
              headers: { accept: "application/json" },
            }),
          { speakerWrite: true },
        );
      } catch (err) {
        return failed(err);
      }
      // A plan that arrives after a newer sequence was seen is not shown. One
      // answered at another sequence than this naming started from was made
      // on voices that moved: the editor reads them again and says what
      // changed, and nothing is sent.
      const movedSince = async (candidate: NamingPlan): Promise<boolean> => {
        // Moved while it was built: read again and say so. Checked first, as
        // a plan newer than the page is also "another sequence" below.
        if (answeredAtOther(startSeq, candidate)) {
          await refuseMoved(channel);
          return true;
        }
        return outdated(candidate);
      };
      if (await movedSince(plan)) return { kind: "rematched" };
      let changed = false;
      // The plan the operator last said yes to, if a confirm was shown.
      let confirmedPlan: NamingPlan | null = null;
      // A plan that needs a confirm but skipped it (a saved voice no other
      // recording uses, #935) still fixes what the operator asked for: a
      // fresh plan that does something else is never sent unseen.
      const intended: NamingPlan | null = plan.needsConfirmation ? plan : null;
      // Two rounds of "it changed" in a row is rare; three means something
      // keeps writing, so stop and say so.
      for (let round = 0; round < 3; round += 1) {
        const refusal = refuse?.(plan) ?? null;
        if (refusal) return { kind: "error", message: refusal };
        // Once the operator confirmed one thing, a fresh plan that does
        // something else is never sent unseen: another tab named this voice,
        // so the rename became a new person, or became a rename of a person
        // that tab named (no longer a placeholder: it would overwrite that
        // name everywhere). A no-op for the same voice means the name is
        // already what they asked for, so it goes through.
        if (confirmedPlan && !asksFirst(plan) && !sameIntent(plan, confirmedPlan)) {
          return { kind: "error", message: CHANGED_AFTER_CONFIRM };
        }
        if (!confirmedPlan && intended && !asksFirst(plan) && !sameIntent(plan, intended)) {
          return { kind: "error", message: CHANGED_MEANWHILE };
        }
        // A fresh plan that needs no confirm (another tab already named the
        // voice, say) is not shown: the dialog's copy is only true of a
        // "Voice N" rename. It is sent as is, like any plan without a confirm.
        // Naming a voice no other recording uses isn't asked either (#935):
        // the card's undo takes it back.
        if (asksFirst(plan)) {
          const answer = await ask(plan, changed);
          setPending(null);
          if (answer === "rematched") return { kind: "rematched" };
          if (!answer) return { kind: "cancelled" };
          // Confirmed just as a newer sequence came in: not sent.
          if (outdated(plan)) return { kind: "rematched" };
          confirmedPlan = plan;
        }
        const body = new URLSearchParams({
          token: reviewToken,
          nonce: makeNonce(),
          ...fields,
          expected: plan.fingerprint,
        });
        const sent = plan;
        try {
          // The write posts the plan's own sequence, not the page's (#935).
          const data = await sendWrite<LabelsResult>(
            channel,
            reviewToken,
            (seen) =>
              apiFetch(`/review/${runId}${postPath}`, {
                method: "POST",
                headers: {
                  "content-type": "application/x-www-form-urlencoded",
                  accept: "application/json",
                },
                body: withSeen(body, seen).toString(),
              }),
            { speakerWrite: true, seen: sent.rematchSeq },
          );
          return { kind: "done", data };
        } catch (err) {
          // It landed, but newer labels came first (#935): its undo holds,
          // though its labels are not shown.
          if (err instanceof DroppedResponse && err.landed !== undefined) {
            return { kind: "done", data: err.landed as LabelsResult, superseded: true };
          }
          const fresh = planFromConflict(err);
          if (!fresh) return failed(err);
          if (await movedSince(fresh)) return { kind: "rematched" };
          plan = fresh;
          changed = true;
        }
      }
      return {
        kind: "error",
        message: "This voice keeps changing while you name it. Reload the page and try again.",
      };
    },
    [runId, reviewToken, ask],
  );

  const dialog = pending ? (
    <NamingConfirm
      plan={pending.plan}
      changed={pending.changed}
      onAnswer={(confirmed) => pending.resolve(confirmed)}
    />
  ) : null;
  return { submit, dialog };
}
