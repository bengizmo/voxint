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
  /** Read the whole run again, whatever the sequence: a write's successful
   *  answer was dropped because other labels were adopted while it was out,
   *  so what it saved is not on screen yet. `refused`: a write was refused
   *  and its own read failed, so the read that lands says nothing was saved. */
  resync: (options?: { refused?: boolean }) => void;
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
  /** `landed`: the write's parsed answer, when it landed under this claim
   *  but describes labels older than those adopted since (#935). Its labels
   *  are not shown; its undo still holds. */
  constructor(public readonly landed?: unknown) {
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
 * its nonce, so the one busy retry replays the same write. Any answer under
 * another claim is dropped. A successful answer parsed after a newer labels
 * adoption is dropped too, keeping its data as `landed`, and the run is read
 * again; a failure under this claim is shown (or retried, if busy) as usual.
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
  const otherClaim = () => channel !== null && channel.token() !== token;
  const stale = () => otherClaim() || (channel !== null && channel.generation() !== generation);
  const attempt = async (): Promise<T> => {
    let data: T;
    try {
      const res = await send(bound);
      data = (await res.json()) as T;
    } catch (err) {
      // Another claim's answer is not this tab's to show. A failure under
      // this claim is shown, and a busy one retried, whatever was adopted
      // meanwhile (#935).
      if (err instanceof DroppedResponse || otherClaim()) throw new DroppedResponse();
      if (channel && err instanceof ApiError && isRematched(err)) {
        const fresh = labelsBody(err);
        // Labels older than those adopted since are never shown: the run
        // is read again, with the same notice.
        if (stale()) await refuseMoved(channel);
        else if (fresh) channel.adopt(fresh, { refused: true, whole: false });
      }
      throw err;
    }
    if (stale()) {
      if (otherClaim()) throw new DroppedResponse();
      // It landed, under this claim, but describes labels older than those
      // adopted meanwhile (a merge preview's refusal, a saved line). Its
      // labels are not shown: the whole run is read again to show the write.
      // Its answer is kept for the undo it carries.
      channel?.resync();
      throw new DroppedResponse(data);
    }
    return data;
  };
  try {
    return await attempt();
  } catch (err) {
    if (!channel || !isBusy(err)) throw err;
    const fresh = await channel.fetchLabels();
    if (otherClaim()) throw new DroppedResponse();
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

/**
 * sendWrite for a write whose undo must survive its answer being overtaken
 * (#935): one that landed but arrived after newer labels were adopted comes
 * back `superseded`, for the caller to take only its undo (the run is read
 * again to show the write). Everything else is as sendWrite.
 */
export async function sendLanded<T>(
  channel: RematchChannel | null,
  token: string,
  send: (seen: number | null) => Promise<Response>,
  options: SendOptions,
): Promise<{ data: T; superseded: boolean }> {
  try {
    return { data: await sendWrite<T>(channel, token, send, options), superseded: false };
  } catch (err) {
    if (err instanceof DroppedResponse && err.landed !== undefined) {
      return { data: err.landed as T, superseded: true };
    }
    throw err;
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
  // The read failed, or newer labels overtook it: the editor owes itself one,
  // and keeps the refusal notice for it (#935).
  else channel.resync({ refused: true });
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
