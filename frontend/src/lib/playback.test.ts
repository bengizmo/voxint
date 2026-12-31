// @vitest-environment jsdom
import { afterEach, expect, it, vi } from "vitest";
import { cancelActiveTurn, playTurn } from "./playback";

afterEach(() => {
  cancelActiveTurn();
  vi.restoreAllMocks();
});

function fakeAudio(): HTMLAudioElement {
  const audio = document.createElement("audio");
  vi.spyOn(audio, "play").mockResolvedValue(undefined);
  vi.spyOn(audio, "pause").mockImplementation(() => {});
  return audio;
}

it("stops its guard when the recording ends before the line does (#935)", () => {
  // A last line decoded to 180.34 s on 180.0 s audio: currentTime never reaches
  // the end, so without `ended` the rAF loop would run forever.
  const frames: FrameRequestCallback[] = [];
  vi.spyOn(window, "requestAnimationFrame").mockImplementation((cb) => {
    frames.push(cb);
    return frames.length;
  });
  const cancel = vi.spyOn(window, "cancelAnimationFrame").mockImplementation(() => {});
  const audio = fakeAudio();
  const removed = vi.spyOn(audio, "removeEventListener");
  playTurn(audio, 170, 180.34);
  Object.defineProperty(audio, "currentTime", { configurable: true, value: 180 });
  audio.dispatchEvent(new Event("ended"));
  expect(cancel).toHaveBeenCalled();
  expect(removed.mock.calls.map(([name]) => name).sort()).toEqual(["ended", "timeupdate"]);
  // A frame already queued finds no active turn and schedules nothing more.
  const queued = frames.length;
  frames[frames.length - 1](0);
  expect(frames.length).toBe(queued);
});
