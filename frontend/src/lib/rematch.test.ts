import { describe, expect, it, vi } from "vitest";

import { ApiError } from "./api-client";
import {
  answeredAtOther,
  DroppedResponse,
  isHandled,
  isSpeakerWritePath,
  type RematchChannel,
  refuseMoved,
  REMATCHED_DETAIL,
  sendWrite,
  withSeen,
} from "./rematch";
import type { LabelsResult } from "../components/SpeakerRail";

const BUSY = "Voxint was updating this recording. Nothing was saved.";

function labels(seq: number): LabelsResult {
  return { labels: [], segments: [], progress: { verified: 0, total: 0 }, rematchSeq: seq };
}

type Fake = RematchChannel & {
  adopt: ReturnType<typeof vi.fn>;
  fetchLabels: ReturnType<typeof vi.fn>;
};

function channel(over: Partial<RematchChannel> = {}): Fake {
  let generation = 0;
  return {
    seen: () => 4,
    latest: () => 4,
    subscribe: () => () => {},
    token: () => "T1",
    generation: () => generation,
    // An adoption moves the generation, as the editor's does.
    adopt: vi.fn(() => {
      generation += 1;
    }),
    fetchLabels: vi.fn(async () => labels(4)),
    note: vi.fn(),
    resync: vi.fn(),
    ...over,
  } as Fake;
}

const reply = (data: unknown = { ok: true }) => ({ json: async () => data }) as unknown as Response;
const SPEAKER = { speakerWrite: true };
const EXEMPT = { speakerWrite: false };

describe("sendWrite", () => {
  it("sends the labels' sequence, or a confirm's own", async () => {
    const send = vi.fn(async () => reply());
    await sendWrite(channel(), "T1", send, SPEAKER);
    await sendWrite(channel(), "T1", send, { speakerWrite: true, seen: 3 });
    expect(send.mock.calls).toEqual([[4], [3]]);
  });

  it("sends no sequence without a channel", async () => {
    const send = vi.fn(async () => reply());
    await sendWrite(null, "T1", send, SPEAKER);
    expect(send).toHaveBeenCalledWith(null);
  });

  it("retries a busy write once, with the same body, after a refetch", async () => {
    const ch = channel();
    const bodies: string[] = [];
    const nonce = "n-1234567890";
    const send = vi.fn(async (seen: number | null) => {
      bodies.push(withSeen(new URLSearchParams({ nonce }), seen).toString());
      if (bodies.length === 1) throw new ApiError(409, BUSY, "busy");
      return reply({ saved: true });
    });
    await expect(sendWrite(ch, "T1", send, SPEAKER)).resolves.toEqual({ saved: true });
    expect(ch.fetchLabels).toHaveBeenCalledOnce();
    expect(bodies).toEqual(["nonce=n-1234567890&rematch_seen=4", "nonce=n-1234567890&rematch_seen=4"]);
  });

  it("shows a second busy failure instead of retrying again", async () => {
    const send = vi.fn(async () => {
      throw new ApiError(409, BUSY, "busy");
    });
    await expect(sendWrite(channel(), "T1", send, SPEAKER)).rejects.toMatchObject({ detail: BUSY });
    expect(send).toHaveBeenCalledTimes(2);
  });

  it("does not retry a busy speaker write when the voices moved meanwhile", async () => {
    const fresh = labels(5);
    const ch = channel({ fetchLabels: vi.fn(async () => fresh) });
    const send = vi.fn(async () => {
      throw new ApiError(409, BUSY, "busy");
    });
    const err = await sendWrite(ch, "T1", send, SPEAKER).catch((e: unknown) => e);
    expect(err).toBeInstanceOf(ApiError);
    expect((err as ApiError).detail).toBe(REMATCHED_DETAIL);
    expect(isHandled(err)).toBe(true);
    expect(send).toHaveBeenCalledOnce();
    expect(ch.adopt).toHaveBeenCalledWith(fresh, { refused: true, whole: true });
  });

  it("retries a busy text save or undo with its original body even when the voices moved", async () => {
    const fresh = labels(5);
    const ch = channel({ fetchLabels: vi.fn(async () => fresh) });
    const bodies: (number | null)[] = [];
    const send = vi.fn(async (seen: number | null) => {
      bodies.push(seen);
      if (bodies.length === 1) throw new ApiError(409, BUSY, "busy");
      return reply({ saved: true });
    });
    await expect(sendWrite(ch, "T1", send, EXEMPT)).resolves.toEqual({ saved: true });
    expect(bodies).toEqual([4, 4]);
    // The moved voices are adopted (and announced), as a background read.
    expect(ch.adopt).toHaveBeenCalledWith(fresh, { refused: false, whole: true });
  });

  it("adopts a rematched 409's fresh labels as a refusal", async () => {
    const ch = channel();
    const body = { ...labels(5), detail: "moved" };
    const send = vi.fn(async () => {
      throw new ApiError(409, "moved", "rematched", body);
    });
    const err = await sendWrite(ch, "T1", send, SPEAKER).catch((e: unknown) => e);
    expect(isHandled(err)).toBe(true);
    expect(ch.adopt).toHaveBeenCalledWith(body, { refused: true, whole: false });
  });

  it("drops an answer that arrives under another claim", async () => {
    let token = "T1";
    const ch = channel({ token: () => token });
    const late = sendWrite(ch, "T1", async () => {
      token = "T2";
      throw new ApiError(409, "Claim taken.", "claim");
    }, SPEAKER);
    await expect(late).rejects.toBeInstanceOf(DroppedResponse);
    token = "T1";
    const lateOk = sendWrite(ch, "T1", async () => {
      token = "T2";
      return reply();
    }, SPEAKER);
    await expect(lateOk).rejects.toBeInstanceOf(DroppedResponse);
  });

  it("drops an answer parsed after a newer adoption, rematched bodies included", async () => {
    let generation = 0;
    const ch = channel({ generation: () => generation });
    let release: () => void = () => {};
    const parsed = new Promise<void>((resolve) => { release = resolve; });
    const late = sendWrite(ch, "T1", async () => ({
      json: async () => {
        await parsed;
        return { ok: true };
      },
    }) as unknown as Response, SPEAKER);
    generation += 1;
    release();
    await expect(late).rejects.toBeInstanceOf(DroppedResponse);

    const stale = sendWrite(ch, "T1", async () => {
      generation += 1;
      throw new ApiError(409, "moved", "rematched", labels(3));
    }, SPEAKER);
    // Refused, not dropped (#935 review item 6); its older labels are still
    // never adopted.
    await expect(stale).rejects.toSatisfy(isHandled);
    expect(ch.adopt).not.toHaveBeenCalledWith(labels(3), expect.anything());
  });

  it("keeps a superseded answer that landed, and reads the run again", async () => {
    let generation = 0;
    const ch = channel({ generation: () => generation });
    const err = await sendWrite(ch, "T1", async () => {
      generation += 1;
      return reply({ undo: "u-1" });
    }, SPEAKER).catch((e: unknown) => e);
    expect(err).toBeInstanceOf(DroppedResponse);
    expect((err as DroppedResponse).landed).toEqual({ undo: "u-1" });
    expect(ch.resync).toHaveBeenCalledOnce();
  });

  it("retries a busy failure that arrives after a newer adoption under the same claim", async () => {
    let generation = 0;
    const ch = channel({ generation: () => generation });
    const send = vi.fn(async () => {
      if (send.mock.calls.length === 1) {
        generation += 1;
        throw new ApiError(409, BUSY, "busy");
      }
      return reply({ saved: true });
    });
    await expect(sendWrite(ch, "T1", send, EXEMPT)).resolves.toEqual({ saved: true });
    expect(send).toHaveBeenCalledTimes(2);
  });

  it("shows a failure that arrives after a newer adoption instead of dropping it", async () => {
    let generation = 0;
    const ch = channel({ generation: () => generation });
    const boom = new ApiError(500, "Saving failed.");
    const err = await sendWrite(ch, "T1", async () => {
      generation += 1;
      throw boom;
    }, EXEMPT).catch((e: unknown) => e);
    expect(err).toBe(boom);
  });

  it("reads the run again for a refusal older than the labels adopted since", async () => {
    let generation = 0;
    const ch = channel({ generation: () => generation });
    await sendWrite(ch, "T1", async () => {
      generation += 1;
      throw new ApiError(409, "moved", "rematched", labels(3));
    }, SPEAKER).catch(() => undefined);
    expect(ch.fetchLabels).toHaveBeenCalledOnce();
    expect(ch.adopt).toHaveBeenCalledWith(labels(4), { refused: true, whole: true });
  });
});

describe("refuseMoved", () => {
  it("asks for a read that keeps the refusal notice when its own read fails", async () => {
    const ch = channel({ fetchLabels: vi.fn(async () => null) });
    await refuseMoved(ch);
    expect(ch.adopt).not.toHaveBeenCalled();
    expect(ch.resync).toHaveBeenCalledWith({ refused: true });
  });
});

describe("answeredAtOther", () => {
  it("flags a preview answered at another sequence than it was asked at", () => {
    expect(answeredAtOther(4, { rematchSeq: 5 })).toBe(true);
    expect(answeredAtOther(4, { rematchSeq: 3 })).toBe(true);
    expect(answeredAtOther(4, { rematchSeq: 4 })).toBe(false);
    expect(answeredAtOther(null, { rematchSeq: 5 })).toBe(false);
    expect(answeredAtOther(4, {})).toBe(false);
  });
});

describe("isSpeakerWritePath", () => {
  it.each([
    "/review/r/labels/SPEAKER_00/decision",
    "/review/r/labels/VOICE%2FA/name",
    "/review/r/labels/SPEAKER_00/name-plan?token=t",
    "/review/r/labels/SPEAKER_00/enroll",
    "/review/r/labels/SPEAKER_00/clear",
    "/review/r/speakers/s1/rename",
    "/review/r/speakers/s1/rename-plan?token=t",
    "/review/r/merge/preview",
    "/review/r/merge",
    "/review/r/segments/s/relabel",
    "/review/r/segments/s/verify",
  ])("classes %s as a speaker write", (path) => {
    expect(isSpeakerWritePath(path)).toBe(true);
  });

  it.each([
    "/review/r/segments/s/text",
    "/review/r/segments/s/split",
    "/review/r/segments/s/word-marks",
    "/review/r/undo/split",
    "/review/r/undo/relabel",
    "/review/r/undo/name",
    "/review/r/undo/merge",
  ])("leaves %s exempt", (path) => {
    expect(isSpeakerWritePath(path)).toBe(false);
  });
});
