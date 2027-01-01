/**
 * The editor's re-match channel (#935 finding 2). Voxint can re-match an open
 * recording's voices in the background; the run's `rematchSeq` moves when it
 * changes one. Every speaker write sends the sequence it was made against
 * (`rematch_seen`), and the server refuses a stale one with 409 `rematched`
 * and the fresh labels. A write that loses a lock to a re-match gets 409
 * `busy` and is retried once, with the same body.
 *
 * The editor owns the channel and hands it down by context, so the rail, the
 * toasts and the naming flow read one sequence. Its identity is stable: the
 * newest known sequence is a getter, and only the confirm steps subscribe to
 * it (`useLatestSeq`), so a bump does not re-render every row.
 */
import { createContext, useCallback, useContext, useSyncExternalStore } from "react";

import { ApiError } from "./api-client";
import type { LabelsResult } from "../components/SpeakerRail";

export interface RematchChannel {
  /** The sequence of the labels on screen. */
  seen: () => number;
  /** The newest sequence the editor knows of, adopted or only reported. */
  latest: () => number;
  /** Called whenever `latest` moves; returns the unsubscribe. */
  subscribe: (listener: () => void) => () => void;
  /** The claim token held now; a response started under another is dropped. */
  token: () => string | null;
  /** Moves on every claim and whole-run adoption: an answer started under an
   *  older one describes labels that are no longer on screen. */
  generation: () => number;
  /** Adopt fresh labels: from a `rematched` 409 (`refused`) or a whole-run
   *  read (`whole`, whose sequence is taken exactly, even a lower one). */
  adopt: (result: LabelsResult, opts: { refused: boolean; whole: boolean }) => void;
  /** Fetch the whole run's labels, bound to the claim and generation; null
   *  when overtaken or failed. */
  fetchLabels: () => Promise<LabelsResult | null>;
  /** A response reported this sequence without adoptable labels: read the
   *  run again when it is newer. */
  note: (seq: unknown) => void;
}

export const RematchContext = createContext<RematchChannel | null>(null);

export function useRematch(): RematchChannel | null {
  return useContext(RematchContext);
}

const noSubscription = () => () => {};

/** The newest known sequence, re-rendering only its subscriber. */
export function useLatestSeq(channel: RematchChannel | null): number | null {
  const subscribe = useCallback(
    (listener: () => void) => (channel ? channel.subscribe(listener) : noSubscription()),
    [channel],
  );
  return useSyncExternalStore(subscribe, () => (channel ? channel.latest() : null));
}

/** Thrown for a response that answers a claim, or labels, this editor no
 *  longer holds. */
export class DroppedResponse extends Error {
  constructor() {
    super("response for an earlier claim or older labels");
    this.name = "DroppedResponse";
  }
}

export const REMATCHED_DETAIL =
  "Voxint checked this recording again, so nothing was saved.";

export function isBusy(err: unknown): boolean {
  return err instanceof ApiError && err.conflictKind === "busy";
}

export function isRematched(err: unknown): boolean {
  return err instanceof ApiError && err.conflictKind === "rematched";
}

/** A failure the channel already answered: the fresh labels and their
 *  notice are on screen, or the response belonged to an earlier claim. The
 *  caller shows nothing of its own. */
export function isHandled(err: unknown): boolean {
  return err instanceof DroppedResponse || isRematched(err);
}

export function seqOf(value: unknown): number | null {
  if (value && typeof value === "object" && "rematchSeq" in value) {
    const seq = (value as { rematchSeq: unknown }).rematchSeq;
    if (typeof seq === "number") return seq;
  }
  return null;
}

function labelsBody(err: ApiError): LabelsResult | null {
  const body = err.body;
  if (body && typeof body === "object" && Array.isArray((body as { labels?: unknown }).labels)) {
    return body as LabelsResult;
  }
  return null;
}

// The speaker-write routes, as the server's route markers classify them:
// their answer depends on which voice is which, so they carry the sequence
// and are never retried against voices that moved.
const SPEAKER_WRITE = [
  /\/labels\/[^/]+\/(decision|name|name-plan|enroll|clear)(\?|$)/,
  /\/speakers\/[^/]+\/(rename|rename-plan)(\?|$)/,
  /\/review\/[^/]+\/merge(\/preview)?(\?|$)/,
  /\/segments\/[^/]+\/(relabel|verify)(\?|$)/,
];

export function isSpeakerWritePath(path: string): boolean {
  return SPEAKER_WRITE.some((pattern) => pattern.test(path));
}

export interface SendOptions {
  /** A speaker write (see isSpeakerWritePath). Others (text, split, join,
   *  word marks, undo) are retried once on busy whatever the sequence. */
  speakerWrite: boolean;
  /** Bind a confirm to its preview's sequence; default: the labels on screen. */
  seen?: number;
}

/**
 * Send one claim-gated write and read its JSON answer. `send` builds the
 * request from the sequence to post (null without a channel) and must reuse
 * its nonce, so the one busy retry replays the same write. The answer is
 * bound to the claim token and the labels generation it was sent under, up
 * to the moment it is parsed: one that arrives under another is dropped.
 *
 * Busy: read the labels again. For a speaker write, labels that moved mean it
 * was made against the old voices, so it is not retried: the fresh labels are
 * adopted with the refusal notice, as a `rematched` 409 would be. Any other
 * write, and a speaker write whose voices did not move, is retried once with
 * its original body. A second failure is the caller's to show.
 */
export async function sendWrite<T>(
  channel: RematchChannel | null,
  token: string,
  send: (seen: number | null) => Promise<Response>,
  { speakerWrite, seen }: SendOptions,
): Promise<T> {
  const bound = seen ?? channel?.seen() ?? null;
  let generation = channel?.generation() ?? 0;
  const stale = () =>
    channel !== null && (channel.token() !== token || channel.generation() !== generation);
  const attempt = async (): Promise<T> => {
    try {
      const res = await send(bound);
      const data = (await res.json()) as T;
      if (stale()) throw new DroppedResponse();
      return data;
    } catch (err) {
      if (err instanceof DroppedResponse || stale()) throw new DroppedResponse();
      if (channel && err instanceof ApiError && isRematched(err)) {
        const fresh = labelsBody(err);
        if (fresh) channel.adopt(fresh, { refused: true, whole: false });
      }
      throw err;
    }
  };
  try {
    return await attempt();
  } catch (err) {
    if (!channel || !isBusy(err)) throw err;
    const fresh = await channel.fetchLabels();
    if (stale()) throw new DroppedResponse();
    const freshSeq = seqOf(fresh);
    if (speakerWrite && fresh && bound !== null && freshSeq !== null && freshSeq !== bound) {
      channel.adopt(fresh, { refused: true, whole: true });
      throw new ApiError(409, REMATCHED_DETAIL, "rematched");
    }
    if (fresh) channel.adopt(fresh, { refused: false, whole: true });
    // The adoption above was this write's own; its retry is not stale for it.
    generation = channel.generation();
    return await attempt();
  }
}

/** A preview or plan answered at another sequence than the one it was asked
 *  at: the voices moved while it was built, so it is not confirmable. */
export function answeredAtOther(sent: number | null, answer: unknown): boolean {
  const seq = seqOf(answer);
  return sent !== null && seq !== null && seq !== sent;
}

/** Treat a moved preview as a refusal: read the run again and adopt it with
 *  the notice that nothing was saved. */
export async function refuseMoved(channel: RematchChannel | null): Promise<void> {
  if (!channel) return;
  const fresh = await channel.fetchLabels();
  if (fresh) channel.adopt(fresh, { refused: true, whole: true });
}

/** Form headers every console write sends. */
export const FORM_HEADERS = {
  "content-type": "application/x-www-form-urlencoded",
  accept: "application/json",
} as const;

/** Add `rematch_seen` when there is a sequence to send. */
export function withSeen(body: URLSearchParams, seen: number | null): URLSearchParams {
  const out = new URLSearchParams(body);
  if (seen !== null) out.set("rematch_seen", String(seen));
  return out;
}
