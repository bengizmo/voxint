// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { PiecePicker, pieceDefault } from "./PiecePicker";
import type { Segment } from "./TranscriptPlayer";

afterEach(cleanup);
// jsdom has no scrollIntoView; the open list scrolls its active option.
Element.prototype.scrollIntoView ??= () => {};

const piece = {
  start: 5, end: 13, speaker: "Alice", text: "Pearl saw", label: "SPEAKER_00",
  segmentId: "seg-0", sourceSegmentId: "seg-0", reviewTarget: false, verified: false,
  corrected: false, wordStart: 2, wordEnd: 4, wordRangeSpeakerId: null,
  lineSpeaker: "Alice", paletteIndex: null, confidence: null, corrections: null,
} satisfies Segment;
const speakers = [{ id: "alice", displayName: "Alice" }];
const groups = [{ heading: "In this recording", speakers: [
  { id: "alice", displayName: "Alice" },
  { id: "voice:SPEAKER_01", displayName: "Voice 2 (no name yet)" },
] }];

function renderPicker(onNameVoice = vi.fn(async () => true)) {
  const onReassign = vi.fn();
  render(
    <PiecePicker
      seg={piece} speakers={speakers} groups={groups} busy={false}
      onReassign={onReassign} onNameVoice={onNameVoice}
    />,
  );
  fireEvent.click(screen.getByRole("button", { name: 'Speaker for "Pearl saw"' }));
  return { onReassign, onNameVoice };
}

describe("PiecePicker (#872)", () => {
  it("gives the piece to a roster speaker directly", () => {
    const { onReassign, onNameVoice } = renderPicker();
    fireEvent.click(screen.getByRole("option", { name: "Alice" }));
    expect(onReassign).toHaveBeenCalledWith(piece, "alice");
    expect(onNameVoice).not.toHaveBeenCalled();
  });

  it("asks for a name for an unnamed voice, then names it and gives it the piece", async () => {
    const { onReassign, onNameVoice } = renderPicker();
    fireEvent.click(screen.getByRole("option", { name: "Voice 2 (no name yet)" }));
    expect(onReassign).not.toHaveBeenCalled();
    const input = screen.getByLabelText("Name Voice 2 to give it this piece");
    fireEvent.change(input, { target: { value: " Bob " } });
    fireEvent.click(screen.getByRole("button", { name: "Name and give this piece" }));
    expect(onNameVoice).toHaveBeenCalledWith(piece, "SPEAKER_01", "Bob");
    await waitFor(() => expect(screen.queryByLabelText("Name Voice 2 to give it this piece")).toBeNull());
  });

  it("keeps the name box open when naming fails", async () => {
    renderPicker(vi.fn(async () => false));
    fireEvent.click(screen.getByRole("option", { name: "Voice 2 (no name yet)" }));
    fireEvent.change(screen.getByLabelText("Name Voice 2 to give it this piece"), { target: { value: "Bob" } });
    fireEvent.click(screen.getByRole("button", { name: "Name and give this piece" }));
    await waitFor(() => expect(
      (screen.getByRole("button", { name: "Name and give this piece" }) as HTMLButtonElement).disabled,
    ).toBe(false));
    expect(screen.getByLabelText("Name Voice 2 to give it this piece")).toBeTruthy();
  });

  it("goes back to the picker on Cancel, and needs a name", () => {
    renderPicker();
    fireEvent.click(screen.getByRole("option", { name: "Voice 2 (no name yet)" }));
    expect((screen.getByRole("button", { name: "Name and give this piece" }) as HTMLButtonElement).disabled).toBe(true);
    fireEvent.click(screen.getByRole("button", { name: "Cancel" }));
    expect(screen.getByRole("button", { name: 'Speaker for "Pearl saw"' })).toBeTruthy();
  });
});

describe("PiecePicker keyboard focus (review M3)", () => {
  const trigger = () => screen.getByRole("button", { name: 'Speaker for "Pearl saw"' });
  const box = () => screen.getByLabelText("Name Voice 2 to give it this piece");

  it("keeps focus in the name box while naming, and after a failure", async () => {
    let finish: (ok: boolean) => void = () => {};
    renderPicker(vi.fn(() => new Promise<boolean>((resolve) => { finish = resolve; })));
    fireEvent.click(screen.getByRole("option", { name: "Voice 2 (no name yet)" }));
    expect(document.activeElement).toBe(box());
    fireEvent.change(box(), { target: { value: "Bob" } });
    fireEvent.click(screen.getByRole("button", { name: "Name and give this piece" }));
    box().focus();
    expect(document.activeElement).toBe(box());
    expect((box() as HTMLInputElement).disabled).toBe(false);
    finish(false);
    await waitFor(() => expect(
      (screen.getByRole("button", { name: "Name and give this piece" }) as HTMLButtonElement).disabled,
    ).toBe(false));
    expect(document.activeElement).toBe(box());
  });

  it("returns focus to the picker on Cancel, Escape and success", async () => {
    renderPicker();
    fireEvent.click(screen.getByRole("option", { name: "Voice 2 (no name yet)" }));
    fireEvent.click(screen.getByRole("button", { name: "Cancel" }));
    await waitFor(() => expect(document.activeElement).toBe(trigger()));
    fireEvent.click(trigger());
    fireEvent.click(screen.getByRole("option", { name: "Voice 2 (no name yet)" }));
    fireEvent.keyDown(box(), { key: "Escape" });
    await waitFor(() => expect(document.activeElement).toBe(trigger()));
    fireEvent.click(trigger());
    fireEvent.click(screen.getByRole("option", { name: "Voice 2 (no name yet)" }));
    fireEvent.change(box(), { target: { value: "Bob" } });
    fireEvent.click(screen.getByRole("button", { name: "Name and give this piece" }));
    await waitFor(() => expect(document.activeElement).toBe(trigger()));
  });
});

describe("PiecePicker while a name is being saved (delta L1)", () => {
  it("keeps the form open: Escape is ignored and Cancel is off until the write ends", async () => {
    let finish: (ok: boolean) => void = () => {};
    renderPicker(vi.fn(() => new Promise<boolean>((resolve) => { finish = resolve; })));
    fireEvent.click(screen.getByRole("option", { name: "Voice 2 (no name yet)" }));
    const box = () => screen.getByLabelText("Name Voice 2 to give it this piece");
    fireEvent.change(box(), { target: { value: "Bob" } });
    fireEvent.click(screen.getByRole("button", { name: "Name and give this piece" }));
    fireEvent.keyDown(box(), { key: "Escape" });
    expect(box()).toBeTruthy();
    expect((screen.getByRole("button", { name: "Cancel" }) as HTMLButtonElement).disabled).toBe(true);
    finish(false);
    await waitFor(() => expect(
      (screen.getByRole("button", { name: "Cancel" }) as HTMLButtonElement).disabled,
    ).toBe(false));
    fireEvent.keyDown(box(), { key: "Escape" });
    expect(screen.queryByLabelText("Name Voice 2 to give it this piece")).toBeNull();
  });
});

describe("pieceDefault (#901)", () => {
  it("names the voices the marks-aware note names, not the unmarked ones", () => {
    const unmarked = { ...piece, exportTurns: [
      { speaker: "Audit Person", text: "Hey,", start: 0 },
      { speaker: "Voice 2", text: "Pearl saw", start: 1 },
    ] };
    expect(pieceDefault(unmarked, [{ speaker: "Voice 2", text: "Pearl saw", start: 1 }]))
      .toBe("Automatic, from who spoke each word: Voice 2");
    // The marks left only the line's own voice: no note, so the line's voice.
    expect(pieceDefault(unmarked, null)).toBe("Automatic, from who spoke each word: Alice");
  });
  it("names the whole-line ruling a piece follows", () => {
    expect(pieceDefault({ ...piece, segmentSpeakerId: "alice" })).toBe("Same as the line: Alice");
  });
  it("says an unruled piece follows who spoke its words, naming its voices", () => {
    expect(pieceDefault({ ...piece, lineSpeaker: "Voice 3", speaker: "Voice 3" }))
      .toBe("Automatic, from who spoke each word: Voice 3");
    expect(pieceDefault({ ...piece, exportTurns: [
      { speaker: "Audit Person", text: "Hey,", start: 0 },
      { speaker: "Voice 2", text: "Pearl saw", start: 1 },
      { speaker: "Audit Person", text: "yes", start: 2 },
    ] })).toBe("Automatic, from who spoke each word: Audit Person and Voice 2");
    expect(pieceDefault({ ...piece, exportTurns: [
      { speaker: "A", text: "a", start: 0 }, { speaker: "B", text: "b", start: 1 },
      { speaker: "C", text: "c", start: 2 },
    ] })).toBe("Automatic, from who spoke each word: A, B and C");
  });
});
