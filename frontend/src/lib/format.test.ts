import { describe, expect, it } from "vitest";
import { audioTileParts, countNoun, formatTime, totalDurationParts } from "./format";

describe("formatTime", () => {
  it("formats zero seconds", () => {
    expect(formatTime(0)).toBe("0:00");
  });

  it("formats seconds under a minute", () => {
    expect(formatTime(5)).toBe("0:05");
    expect(formatTime(45)).toBe("0:45");
  });

  it("formats whole minutes", () => {
    expect(formatTime(60)).toBe("1:00");
    expect(formatTime(120)).toBe("2:00");
  });

  it("formats minutes and seconds", () => {
    expect(formatTime(65)).toBe("1:05");
    expect(formatTime(754)).toBe("12:34");
  });

  it("truncates fractional seconds", () => {
    expect(formatTime(5.9)).toBe("0:05");
    expect(formatTime(59.999)).toBe("0:59");
  });

  it("switches to H:MM:SS at one hour", () => {
    expect(formatTime(3600)).toBe("1:00:00");
    expect(formatTime(3661)).toBe("1:01:01");
  });

  it("uses H:MM:SS when long is true", () => {
    expect(formatTime(65, { long: true })).toBe("0:01:05");
    expect(formatTime(3661, { long: true })).toBe("1:01:01");
  });

  it("preserves sub-second precision with decimals option", () => {
    expect(formatTime(5.1, { decimals: 2 })).toBe("0:05.10");
    expect(formatTime(65.85, { decimals: 2 })).toBe("1:05.85");
    expect(formatTime(0, { decimals: 2 })).toBe("0:00.00");
    expect(formatTime(3661.5, { decimals: 2 })).toBe("1:01:01.50");
  });

  it("returns em dash for invalid input", () => {
    expect(formatTime(NaN)).toBe("—");
    expect(formatTime(Infinity)).toBe("—");
    expect(formatTime(-1)).toBe("—");
    expect(formatTime(-Infinity)).toBe("—");
  });
});

describe("totalDurationParts", () => {
  it.each<[number, [string, string]]>([
    [0, ["0", "min"]],
    [-1, ["0", "min"]],
    [Number.NaN, ["0", "min"]],
    [0.4, ["1", "s"]],
    [11.2, ["11", "s"]],
    [60, ["1", "min"]],
    [8 * 60 + 30, ["8", "min"]],
    [3599, ["59", "min"]],
    [3600, ["1", "hour"]],
    [5400, ["1.5", "hours"]],
    [12.4 * 3600, ["12", "hours"]],
    [1234 * 3600, ["1,234", "hours"]],
  ])("%s seconds reads %j", (seconds, expected) => {
    expect(totalDurationParts(seconds)).toEqual(expected);
  });
});

describe("audioTileParts", () => {
  it("spells the unit out for the tile label", () => {
    expect(audioTileParts(11)).toEqual(["11", "seconds"]);
    expect(audioTileParts(1)).toEqual(["1", "second"]);
    expect(audioTileParts(60)).toEqual(["1", "minute"]);
    expect(audioTileParts(8 * 60)).toEqual(["8", "minutes"]);
    expect(audioTileParts(7200)).toEqual(["2", "hours"]);
  });
});

describe("countNoun", () => {
  it("uses the singular only for exactly one", () => {
    expect(countNoun(0, "turn")).toBe("0 turns");
    expect(countNoun(1, "turn")).toBe("1 turn");
    expect(countNoun(2, "turn")).toBe("2 turns");
  });
});
