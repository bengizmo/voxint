// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { useLayoutEffect, useRef } from "react";
import { TranscriptPlayer, type Segment } from "./TranscriptPlayer";

vi.mock("../lib/peaks", async (original) => ({
  ...await original<typeof import("../lib/peaks")>(),
  fetchPeaks: vi.fn(async () => ({
    version: 1, duration: 2, sampleRate: 16000, frameCount: 32000,
    samplesPerBucket: 160, peaks: [0.1, 0.2],
  })),
}));
// The strip's canvas needs layout jsdom lacks; a button stands in for a click
// on line 1's region.
vi.mock("./WaveformStrip", () => ({
  WaveformStrip: (props: { onRegionActivate: (index: number) => void }) => (
    <button onClick={() => props.onRegionActivate(1)}>Region 1</button>
  ),
}));

const splitPart = {
  start: 0, end: 1, speaker: "Alice", label: "S0", paletteIndex: 0,
  confidence: null, segmentId: "seg-0", sourceSegmentId: "seg-0",
  text: "First part", reviewTarget: true, verified: false, corrected: false,
  wordStart: 0, wordEnd: 2, wordRangeSpeakerId: null, corrections: null,
} satisfies Segment;

beforeEach(() => {
  vi.stubGlobal("ResizeObserver", class { observe() {} disconnect() {} });
});
afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

// #717: an opacity below 1 on any element between the line and the open list
// makes a stacking context, which traps the list's z-index under the next
// transcript line and the sticky segment-actions bar. jsdom cannot paint, so
// pin the cause: no opacity utility on the list's ancestors inside the line.
it("keeps the split-part speaker picker out of an opacity stacking context", () => {
  render(<TranscriptPlayer
    runId="run" mediaUrl="/audio" segments={[splitPart]}
    capability={{ seekEnabled: true, reasons: [], mediaDuration: 1 }}
    lowConfidenceThreshold={0.5}
    reassignSpeakers={[{ id: "alice", displayName: "Alice" }]}
    onReassign={() => {}}
  />);

  const picker = screen.getByRole("button", { name: 'Speaker for "First part"' });
  const line = picker.closest("p.tp-line");
  expect(line).not.toBeNull();
  for (let el: Element | null = picker; el && el !== line; el = el.parentElement) {
    expect(el.className).not.toMatch(/(^|\s)opacity-/);
  }
});

const twoLines = [0, 1].map((index) => ({
  ...splitPart, start: index, end: index + 1, segmentId: `seg-${index}`,
  sourceSegmentId: `seg-${index}`, text: `Line ${index}`, wordStart: null, wordEnd: null,
})) satisfies Segment[];

// #732: a region click the editor refuses (an unsaved edit) still plays the
// line but leaves the list where it is, so a repeat click lands on the strip.
it.each([
  ["moves the cursor", true, 1],
  ["keeps the cursor", false, 0],
])("plays a region click that %s, scrolling to it only then", async (_name, selects, scrolls) => {
  const play = vi.spyOn(HTMLMediaElement.prototype, "play").mockResolvedValue();
  Element.prototype.scrollIntoView ??= () => {};
  const scroll = vi.spyOn(Element.prototype, "scrollIntoView").mockImplementation(() => {});
  const select = vi.fn(() => selects);
  render(<TranscriptPlayer
    runId="run" mediaUrl="/audio" segments={twoLines}
    capability={{ seekEnabled: true, reasons: [], mediaDuration: 2 }}
    lowConfidenceThreshold={0.5}
    peaksUrl="/peaks"
    onSegmentSelect={select}
  />);
  const region = await screen.findByRole("button", { name: "Region 1" });
  scroll.mockClear();

  await act(async () => { fireEvent.click(region); });

  expect(select).toHaveBeenCalledWith(1);
  expect(play).toHaveBeenCalledOnce();
  expect(scroll).toHaveBeenCalledTimes(scrolls);
  play.mockRestore();
  scroll.mockRestore();
});

it("pausePlayback pauses the main audio and cancels its turn guard", async () => {
  const { createRef } = await import("react");
  const ref = createRef<import("./TranscriptPlayer").TranscriptPlayerHandle>();
  const play = vi.spyOn(HTMLMediaElement.prototype, "play").mockResolvedValue();
  const pause = vi.spyOn(HTMLMediaElement.prototype, "pause").mockImplementation(() => {});
  const { container } = render(<TranscriptPlayer ref={ref}
    runId="run" mediaUrl="/audio" segments={twoLines}
    capability={{ seekEnabled: true, reasons: [], mediaDuration: 2 }} lowConfidenceThreshold={0.5}
  />);
  act(() => { ref.current!.previewSegment(0); });
  act(() => { ref.current!.pausePlayback(); });
  expect(pause).toHaveBeenCalledOnce();
  const audio = container.querySelector("audio")!;
  audio.currentTime = 2;
  fireEvent.timeUpdate(audio);
  expect(pause).toHaveBeenCalledOnce();
  play.mockRestore();
  pause.mockRestore();
});
it("revealSegment centres the line without playing it (audit B3)", async () => {
  const { createRef } = await import("react");
  const ref = createRef<import("./TranscriptPlayer").TranscriptPlayerHandle>();
  const play = vi.spyOn(HTMLMediaElement.prototype, "play").mockResolvedValue();
  Element.prototype.scrollIntoView ??= () => {};
  const scroll = vi.spyOn(Element.prototype, "scrollIntoView").mockImplementation(() => {});
  render(<TranscriptPlayer ref={ref}
    runId="run" mediaUrl="/audio" segments={twoLines}
    capability={{ seekEnabled: true, reasons: [], mediaDuration: 2 }} lowConfidenceThreshold={0.5}
  />);
  scroll.mockClear();
  act(() => { ref.current!.revealSegment(1); });
  expect(scroll).toHaveBeenCalledWith({ block: "center" });
  expect(play).not.toHaveBeenCalled();
  // A later jump goes back to the usual "nearest".
  act(() => { ref.current!.playSegment(0); });
  expect(scroll).toHaveBeenLastCalledWith({ block: "nearest" });
  play.mockRestore();
  scroll.mockRestore();
});

it("onMainPlay listens for main audio play and removes its listener on unmount", () => {
  const onMainPlay = vi.fn();
  const { container, unmount } = render(<TranscriptPlayer onMainPlay={onMainPlay}
    runId="run" mediaUrl="/audio" segments={twoLines}
    capability={{ seekEnabled: true, reasons: [], mediaDuration: 2 }} lowConfidenceThreshold={0.5}
  />);
  const audio = container.querySelector("audio")!;
  fireEvent.play(audio);
  expect(onMainPlay).toHaveBeenCalledOnce();
  unmount();
  fireEvent.play(audio);
  expect(onMainPlay).toHaveBeenCalledOnce();
});

it("preserves astral text, overlapping highlights and nested selection offsets", async () => {
  const { selectionToCapture } = await import("../lib/selection");
  const text = "😀 um hello.";
  const units = [{ start: 1, end: 2, from: 2, to: 4, removed: "filler" as const, protected: false, mark: null, listRemoves: true }];
  const { container } = render(<TranscriptPlayer
    runId="run" mediaUrl="/audio" segments={[{ ...twoLines[0], text }]}
    capability={{ seekEnabled: true, reasons: [], mediaDuration: 1 }} lowConfidenceThreshold={0.5}
    annotationSpans={new Map([[0, [{ start: 3, end: 8, colorIndex: 1 }]]])}
    wordMarks={new Map([[0, { segmentId: "seg-0", wordStart: null, wordEnd: null, markable: true, reason: null, units }]])}
  />);
  const wrapper = container.querySelector<HTMLElement>("[data-seg-text]")!;
  expect(wrapper.textContent).toBe(text);
  const nested = wrapper.querySelector(".wm-removed mark.hl-1")!;
  expect(nested.textContent).toBe("m");
  expect(nested.parentElement?.title).toBe("filler word, kept in downloads unless you turn on Remove filler words");
  const range = document.createRange();
  range.setStart(nested.firstChild!, 0);
  range.setEnd(nested.firstChild!, 1);
  window.getSelection()!.removeAllRanges();
  window.getSelection()!.addRange(range);
  expect(selectionToCapture(container)).toMatchObject({ start: { offset: 3 }, end: { offset: 4 }, clientQuote: "m" });
  // Element-boundary selection also accounts for all preceding nested nodes.
  range.selectNodeContents(nested.parentElement!);
  window.getSelection()!.removeAllRanges();
  window.getSelection()!.addRange(range);
  expect(selectionToCapture(container)).toMatchObject({ start: { offset: 3 }, end: { offset: 4 } });
  window.getSelection()!.removeAllRanges();
});

it("marks uncertain words with their own channel and explains them on the cursor line", () => {
  const text = "so we agreed";
  const unit = (start: number, from: number, to: number, speakerDoubt: "overlap" | "inferred" | null) =>
    ({ start, end: start + 1, from, to, removed: null, protected: false, mark: null, listRemoves: false, speakerDoubt });
  const units = [unit(0, 0, 2, "overlap"), unit(2, 6, 12, "inferred")];
  const props = {
    runId: "run", mediaUrl: "/audio", segments: [{ ...twoLines[0], text }, twoLines[1]],
    capability: { seekEnabled: true, reasons: [], mediaDuration: 2 }, lowConfidenceThreshold: 0.5,
    wordMarks: new Map([[0, { segmentId: "seg-0", wordStart: null, wordEnd: null, markable: true, reason: null, units }]]),
  };
  const { container, rerender } = render(<TranscriptPlayer {...props} cursorIndex={1} />);
  const wrapper = container.querySelector<HTMLElement>("[data-seg-text]")!;
  // The shown text is unchanged, so selection offsets stay put.
  expect(wrapper.textContent).toBe(text);
  const marked = [...wrapper.querySelectorAll<HTMLElement>(".sd-doubt")];
  expect(marked.map((m) => [m.textContent, m.dataset.speakerDoubt])).toEqual([["so", "overlap"], ["agreed", "inferred"]]);
  expect(marked[0].title).toBe("Speaker unclear: two voices talk at once here");
  // Off the cursor line there is no note, only the dotted words.
  expect(container.querySelector(".tp-speaker-doubt")).toBeNull();
  rerender(<TranscriptPlayer {...props} cursorIndex={0} />);
  expect(container.querySelector(".tp-speaker-doubt")?.textContent).toBe(
    "Speaker unclear for 2 words: “so”, two voices talk at once here; “agreed”, no voice was detected here, "
    + "so the speaker comes from the words around it.",
  );
});

it("puts a speaker doubt around a clean-up mark without replacing it", () => {
  const units = [{ start: 0, end: 1, from: 0, to: 2, removed: "filler" as const, protected: false, mark: null,
    listRemoves: true, speakerDoubt: "handoff" as const }];
  const { container } = render(<TranscriptPlayer
    runId="run" mediaUrl="/audio" segments={[{ ...twoLines[0], text: "um yes" }]}
    capability={{ seekEnabled: true, reasons: [], mediaDuration: 1 }} lowConfidenceThreshold={0.5}
    wordMarks={new Map([[0, { segmentId: "seg-0", wordStart: null, wordEnd: null, markable: true, reason: null, units }]])}
  />);
  const doubt = container.querySelector<HTMLElement>("[data-seg-text] .sd-doubt")!;
  expect(doubt.querySelector(".wm-removed")?.textContent).toBe("um");
  expect(doubt.title).toBe("Speaker unclear: one voice hands over to another in this word");
});

it("keeps a word's speaker doubt on its clean-up button, title and label", () => {
  const units = [
    { start: 0, end: 1, from: 0, to: 2, removed: "filler" as const, protected: false, mark: null, listRemoves: true,
      speakerDoubt: "inferred" as const },
    { start: 1, end: 2, from: 3, to: 6, removed: null, protected: false, mark: null, listRemoves: false, speakerDoubt: null },
  ];
  const { container } = render(<TranscriptPlayer
    runId="run" mediaUrl="/audio" segments={[{ ...twoLines[0], text: "um yes" }]}
    capability={{ seekEnabled: true, reasons: [], mediaDuration: 1 }} lowConfidenceThreshold={0.5}
    cleanupIndex={0} cleanupFocusKey="seg-0" cursorIndex={0}
    wordMarks={new Map([[0, { segmentId: "seg-0", wordStart: null, wordEnd: null, markable: true, reason: null, units }]])}
  />);
  const [um, yes] = container.querySelectorAll<HTMLButtonElement>("[data-seg-text] button");
  expect(um.className).toContain("wm-removed");
  expect(um.className).toContain("sd-doubt");
  expect(um.dataset.speakerDoubt).toBe("inferred");
  const reason = "Speaker unclear: no voice was detected here, so the speaker comes from the words around it";
  expect(um.title).toBe(`filler word, kept in downloads unless you turn on Remove filler words; ${reason}`);
  expect(um.getAttribute("aria-label")).toBe(`um: ${um.title}`);
  expect(yes.className).not.toContain("sd-doubt");
  expect(yes.dataset.speakerDoubt).toBeUndefined();
  expect(yes.getAttribute("aria-label")).toBe("yes");
});

it("renders focusable cleanup units and plain gaps without changing text", () => {
  const units = [
    { start: 0, end: 1, from: 0, to: 1, removed: null, protected: false, mark: null, listRemoves: false },
    { start: 1, end: 2, from: 2, to: 4, removed: null, protected: true, mark: "keep" as const, listRemoves: true },
    { start: 2, end: 3, from: 5, to: 11, removed: "omit" as const, protected: false, mark: "omit" as const, listRemoves: false },
  ];
  const selected = vi.fn();
  const { container } = render(<TranscriptPlayer
    runId="run" mediaUrl="/audio" segments={[{ ...twoLines[0], text: "😀 um hello." }]}
    capability={{ seekEnabled: true, reasons: [], mediaDuration: 1 }} lowConfidenceThreshold={0.5}
    cleanupIndex={0} cleanupFocusKey="seg-0" cursorIndex={0} onFocusUnit={selected}
    wordMarks={new Map([[0, { segmentId: "seg-0", wordStart: null, wordEnd: null, markable: true, reason: null, units }]])}
  />);
  const wrapper = container.querySelector("[data-seg-text]")!;
  expect(wrapper.textContent).toBe("😀 um hello.");
  const buttons = wrapper.querySelectorAll<HTMLButtonElement>("button");
  expect(buttons).toHaveLength(3);
  expect([...buttons].every((b) => b.tabIndex === 0)).toBe(true);
  expect(document.activeElement).toBe(buttons[0]);
  fireEvent.keyDown(buttons[0], { key: "ArrowRight" });
  expect(document.activeElement).toBe(buttons[1]);
  expect(selected).toHaveBeenLastCalledWith(units[1]);
  expect(buttons[1].className).toContain("wm-keep");
  expect(buttons[2].className).toContain("wm-omit");
  fireEvent.keyDown(buttons[1], { key: "ArrowLeft" });
  expect(document.activeElement).toBe(buttons[0]);
});

it("does not overwrite a unit selected between cleanup mounting and passive effects", () => {
  const units = [
    { start: 0, end: 1, from: 0, to: 1, removed: null, protected: false, mark: null, listRemoves: false },
    { start: 1, end: 2, from: 2, to: 4, removed: "filler" as const, protected: false, mark: null, listRemoves: true },
    { start: 2, end: 3, from: 5, to: 11, removed: null, protected: false, mark: null, listRemoves: false },
  ];
  const selected = vi.fn();
  function EarlySelection() {
    const root = useRef<HTMLDivElement>(null);
    // Deterministically deliver a selection after the child commits but before
    // passive effects, the ordering that previously reset an operator's choice.
    useLayoutEffect(() => {
      root.current?.querySelector<HTMLButtonElement>('[data-word-unit="2"]')?.focus();
    }, []);
    return <div ref={root}><TranscriptPlayer
      runId="run" mediaUrl="/audio" segments={[{ ...twoLines[0], text: "😀 um hello." }]}
      capability={{ seekEnabled: true, reasons: [], mediaDuration: 1 }} lowConfidenceThreshold={0.5}
      cleanupIndex={0} cleanupFocusKey="seg-0" cursorIndex={0} onFocusUnit={selected}
      wordMarks={new Map([[0, { segmentId: "seg-0", wordStart: null, wordEnd: null, markable: true, reason: null, units }]])}
    /></div>;
  }
  render(<EarlySelection />);
  expect(document.activeElement).toBe(screen.getByRole("button", { name: "hello." }));
  expect(selected).toHaveBeenLastCalledWith(units[2]);
});

it("leaves ordinary units in one text node outside clean-up mode", () => {
  const { container } = render(<TranscriptPlayer
    runId="run" mediaUrl="/audio" segments={[{ ...twoLines[0], text: "hello there" }]}
    capability={{ seekEnabled: true, reasons: [], mediaDuration: 1 }} lowConfidenceThreshold={0.5}
    wordMarks={new Map([[0, { segmentId: "seg-0", wordStart: null, wordEnd: null, markable: true, reason: null, units: [
      { start: 0, end: 1, from: 0, to: 5, removed: null, protected: false, mark: null, listRemoves: false },
      { start: 1, end: 2, from: 6, to: 11, removed: null, protected: false, mark: null, listRemoves: false },
    ] }]])}
  />);
  const text = container.querySelector("[data-seg-text]")!;
  expect(text.textContent).toBe("hello there");
  expect(text.childNodes).toHaveLength(1);
  expect(text.firstChild?.nodeType).toBe(Node.TEXT_NODE);
});

it("consumes word focus once per entry/cursor request even when units remount", () => {
  const props = {
    runId: "run", mediaUrl: "/audio", segments: [{ ...twoLines[0], text: "um hello" }],
    capability: { seekEnabled: true, reasons: [], mediaDuration: 1 }, lowConfidenceThreshold: 0.5,
    cursorIndex: 0, cleanupFocusKey: "seg-0",
    wordMarks: new Map([[0, { segmentId: "seg-0", wordStart: null, wordEnd: null, markable: true, reason: null, units: [
      { start: 0, end: 1, from: 0, to: 2, removed: "filler" as const, protected: false, mark: null, listRemoves: true },
      { start: 1, end: 2, from: 3, to: 8, removed: null, protected: false, mark: null, listRemoves: false },
    ] }]]),
  };
  const view = render(<TranscriptPlayer {...props} cleanupIndex={0} />);
  expect(document.activeElement).toBe(screen.getByRole("button", { name: "um: filler word, kept in downloads unless you turn on Remove filler words" }));
  const hello = screen.getByRole("button", { name: "hello" });
  act(() => hello.focus());
  view.rerender(<TranscriptPlayer {...props} wordMarks={new Map(props.wordMarks)} cleanupIndex={0} />);
  expect(document.activeElement).toBe(hello);
  view.rerender(<TranscriptPlayer {...props} cleanupIndex={null} />);
  const control = screen.getByRole("button", { name: "Play line at 0:00.00" });
  act(() => control.focus());
  view.rerender(<TranscriptPlayer {...props} cleanupIndex={0} />);
  expect(document.activeElement).toBe(control);
  // Leaving and entering is a new deliberate request.
  view.rerender(<TranscriptPlayer {...props} cleanupFocusKey={null} cleanupIndex={null} />);
  view.rerender(<TranscriptPlayer {...props} cleanupIndex={0} />);
  expect(document.activeElement).toBe(screen.getByRole("button", { name: "um: filler word, kept in downloads unless you turn on Remove filler words" }));
});

// UX audit P11: a verified line carries a labelled check; an unverified one
// carries none.
it("marks verified lines, and only those, as verified", () => {
  const lines = [
    { ...twoLines[0], verified: true },
    { ...twoLines[1], verified: false },
  ] satisfies Segment[];
  const { container } = render(<TranscriptPlayer
    runId="run" mediaUrl="/audio" segments={lines}
    capability={{ seekEnabled: true, reasons: [], mediaDuration: 2 }}
    lowConfidenceThreshold={0.5}
  />);
  const marks = screen.getAllByRole("img", { name: "Verified" });
  expect(marks).toHaveLength(1);
  expect(marks[0].getAttribute("title")).toBe("Verified");
  const rows = container.querySelectorAll("p.tp-line");
  expect(rows[0].contains(marks[0])).toBe(true);
  expect(rows[1].querySelector(".tp-verified-mark")).toBeNull();
});

// Slice 3: after a partial join piece 1 keeps its own mark while the line as
// a whole is not verified. Each piece shows its own check.
it("shows each piece's own mark, not the line's, after a partial join", () => {
  const piece = {
    ...twoLines[0], sourceSegmentId: "line", wordStart: 0, wordEnd: 2,
    splitRevision: "rev", piecesToken: "tok",
  };
  const lines = [
    { ...piece, reviewTarget: true, verified: false, pieceVerified: true },
    { ...piece, ...twoLines[1], sourceSegmentId: "line", reviewTarget: false, wordStart: 2,
      wordEnd: 4, verified: false, pieceVerified: false },
  ] satisfies Segment[];
  const { container } = render(<TranscriptPlayer
    runId="run" mediaUrl="/audio" segments={lines}
    capability={{ seekEnabled: true, reasons: [], mediaDuration: 2 }}
    lowConfidenceThreshold={0.5}
  />);
  const marks = screen.getAllByRole("img", { name: "Verified" });
  expect(marks).toHaveLength(1);
  const rows = container.querySelectorAll("p.tp-line");
  expect(rows[0].contains(marks[0])).toBe(true);
  expect(rows[1].querySelector(".tp-verified-mark")).toBeNull();
});

// #833: a piece names the voice it follows in plain words, never "inherit".
// Under a whole-line ruling it follows that ruling (#901).
it("names a piece's speaker in plain words", () => {
  render(<TranscriptPlayer
    runId="run" mediaUrl="/audio"
    segments={[{ ...splitPart, lineSpeaker: "Priya", segmentSpeakerId: "priya" }]}
    capability={{ seekEnabled: true, reasons: [], mediaDuration: 1 }}
    lowConfidenceThreshold={0.5}
    reassignSpeakers={[{ id: "alice", displayName: "Alice" }]}
    onReassign={() => {}}
  />);
  const picker = screen.getByRole("button", { name: 'Speaker for "First part"' });
  expect(picker.textContent).toContain("Same as the line: Priya");
  const line = picker.closest("p.tp-line");
  expect(line?.textContent).not.toMatch(/inherit|speaker:/i);
  fireEvent.click(picker);
  expect(screen.getByRole("option", { name: "Follow the line's speaker" })).toBeTruthy();
  expect(screen.queryByText(/inherit/i)).toBeNull();
});

// #901: with no ruling on the piece or its line, the piece follows who spoke
// each of its words, and the picker says so rather than naming the line's voice.
it("says an unruled piece follows who spoke its words", () => {
  render(<TranscriptPlayer
    runId="run" mediaUrl="/audio"
    segments={[{
      ...splitPart, lineSpeaker: "Voice 3",
      exportTurns: [{ speaker: "Audit Person", text: "First", start: 0 }],
    }]}
    capability={{ seekEnabled: true, reasons: [], mediaDuration: 1 }}
    lowConfidenceThreshold={0.5}
    reassignSpeakers={[{ id: "alice", displayName: "Alice" }]}
    onReassign={() => {}}
  />);
  const picker = screen.getByRole("button", { name: 'Speaker for "First part"' });
  expect(picker.textContent).toContain("Automatic, from who spoke each word: Audit Person");
  expect(picker.textContent).not.toContain("Voice 3");
  fireEvent.click(picker);
  expect(screen.getByRole("option", { name: "Automatic, from who spoke each word" })).toBeTruthy();
  expect(screen.getByRole("note").textContent).toBe(
    "Transcript downloads give this piece to Audit Person, who spoke its words.",
  );
});

// #901 review: the picker names the voices the marks-aware note names.
it("names the voices the editor's downloads give the piece", () => {
  render(<TranscriptPlayer
    runId="run" mediaUrl="/audio"
    segments={[{
      ...splitPart, lineSpeaker: "Voice 3",
      exportTurns: [
        { speaker: "Audit Person", text: "First", start: 0 },
        { speaker: "Voice 2", text: "part", start: 0.5 },
      ],
    }]}
    exportTurnsByLine={new Map([[0, [{ speaker: "Voice 2", text: "part", start: 0.5 }]]])}
    capability={{ seekEnabled: true, reasons: [], mediaDuration: 1 }}
    lowConfidenceThreshold={0.5}
    reassignSpeakers={[{ id: "alice", displayName: "Alice" }]}
    onReassign={() => {}}
  />);
  const picker = screen.getByRole("button", { name: 'Speaker for "First part"' });
  expect(picker.textContent).toContain("Automatic, from who spoke each word: Voice 2");
  expect(picker.textContent).not.toContain("Audit Person");
});

it("falls back to the piece's speaker when the line's name is missing", () => {
  render(<TranscriptPlayer
    runId="run" mediaUrl="/audio" segments={[{ ...splitPart, segmentSpeakerId: "alice" }]}
    capability={{ seekEnabled: true, reasons: [], mediaDuration: 1 }}
    lowConfidenceThreshold={0.5}
    reassignSpeakers={[{ id: "alice", displayName: "Alice" }]}
    onReassign={() => {}}
  />);
  expect(
    screen.getByRole("button", { name: 'Speaker for "First part"' }).textContent,
  ).toContain("Same as the line: Alice");
});

// #837: "possible missed speech". A line overlapping a flagged window gets the
// plain note, and its button plays the window from the WINDOW start, which is
// before the line's own (restored) start. Lines elsewhere stay unmarked.
const flaggedLines = [
  { start: 0, end: 8, text: "Before" },
  { start: 12.66, end: 18.5, text: "Inside" },
  { start: 20, end: 28, text: "After" },
].map((line, index) => ({
  ...splitPart, ...line, segmentId: `seg-${index}`, sourceSegmentId: `seg-${index}`,
  wordStart: null, wordEnd: null,
})) satisfies Segment[];

const NOTE_TEXT = /An automatic check found less transcript than the detected speech/;

it("marks only the lines that overlap a flagged window", () => {
  render(<TranscriptPlayer
    runId="run" mediaUrl="/audio" segments={flaggedLines}
    capability={{ seekEnabled: true, reasons: [], mediaDuration: 30 }}
    lowConfidenceThreshold={0.5}
    missedSpeechWindows={[{ start: 10, end: 19 }]}
  />);
  const notes = screen.getAllByRole("note").filter((n) => NOTE_TEXT.test(n.textContent ?? ""));
  expect(notes).toHaveLength(1);
  expect(notes[0].closest("p.tp-line")?.textContent).toContain("Inside");
  expect(notes[0].textContent).toContain("Possible missed speech.");
  expect(notes[0].textContent).toContain("this may be a false alarm");
});

it("plays the flagged part from the window start, not the line start", () => {
  const play = vi.spyOn(HTMLMediaElement.prototype, "play").mockResolvedValue();
  const select = vi.fn();
  const { container } = render(<TranscriptPlayer
    runId="run" mediaUrl="/audio" segments={flaggedLines}
    capability={{ seekEnabled: true, reasons: [], mediaDuration: 30 }}
    lowConfidenceThreshold={0.5}
    onSegmentSelect={select}
    missedSpeechWindows={[{ start: 10, end: 19 }]}
  />);
  const audio = container.querySelector("audio") as HTMLAudioElement;
  const jump = screen.getByRole("button", { name: "Listen to the flagged part from 0:10 to 0:19" });
  expect(jump.textContent).toBe("Listen from 0:10");
  fireEvent.click(jump);
  expect(play).toHaveBeenCalledTimes(1);
  expect(audio.currentTime).toBe(10);
  // The click stays off the line's own play-and-select handler.
  expect(select).not.toHaveBeenCalled();
  play.mockRestore();
});

it("disables the jump when playback is not trusted", () => {
  render(<TranscriptPlayer
    runId="run" mediaUrl="/audio" segments={flaggedLines}
    capability={{
      seekEnabled: false,
      reasons: [{ code: "media_missing", message: "The audio file is missing." }],
      mediaDuration: null,
    }}
    lowConfidenceThreshold={0.5}
    missedSpeechWindows={[{ start: 10, end: 19 }]}
  />);
  const jump = screen.getByRole("button", { name: /Listen to the flagged part/ });
  expect((jump as HTMLButtonElement).disabled).toBe(true);
  expect(jump.getAttribute("title")).toBe("The audio file is missing.");
});

it("renders no note when nothing is flagged", () => {
  render(<TranscriptPlayer
    runId="run" mediaUrl="/audio" segments={flaggedLines}
    capability={{ seekEnabled: true, reasons: [], mediaDuration: 30 }}
    lowConfidenceThreshold={0.5}
  />);
  expect(screen.queryByText(NOTE_TEXT)).toBeNull();
});

it("gives a window's later lines the short marker, not the sentence again", () => {
  render(<TranscriptPlayer
    runId="run" mediaUrl="/audio" segments={flaggedLines}
    capability={{ seekEnabled: true, reasons: [], mediaDuration: 30 }}
    lowConfidenceThreshold={0.5}
    missedSpeechWindows={[{ start: 10, end: 27 }]}
  />);
  const notes = [...document.querySelectorAll("p.tp-line .tp-missed-speech")];
  expect(notes).toHaveLength(2);
  expect(notes[0].closest("p.tp-line")?.textContent).toContain("Inside");
  expect(notes[0].textContent).toMatch(NOTE_TEXT);
  expect(notes[1].closest("p.tp-line")?.textContent).toContain("After");
  expect(notes[1].textContent).not.toMatch(NOTE_TEXT);
  expect(notes[1].textContent).toContain("Possible missed speech.");
  // Both still carry the jump to the window start.
  expect(screen.getAllByRole("button", { name: "Listen to the flagged part from 0:10 to 0:27" }))
    .toHaveLength(2);
});

it("lists a flagged part no line overlaps on its own, with a working jump", () => {
  const play = vi.spyOn(HTMLMediaElement.prototype, "play").mockResolvedValue();
  const { container } = render(<TranscriptPlayer
    runId="run" mediaUrl="/audio" segments={flaggedLines}
    capability={{ seekEnabled: true, reasons: [], mediaDuration: 30 }}
    lowConfidenceThreshold={0.5}
    missedSpeechWindows={[{ start: 8.5, end: 11.5 }]}
  />);
  expect(document.querySelectorAll("p.tp-line .tp-missed-speech")).toHaveLength(0);
  const note = container.querySelector(".tp-missed-speech-unmatched");
  expect(note?.getAttribute("role")).toBe("note");
  expect(note?.textContent).toContain("Possible missed speech.");
  expect(note?.textContent).toContain("that no transcript line covers");
  fireEvent.click(screen.getByRole("button", { name: "Listen to the flagged part from 0:08 to 0:11" }));
  expect(play).toHaveBeenCalledTimes(1);
  expect((container.querySelector("audio") as HTMLAudioElement).currentTime).toBe(8.5);
  play.mockRestore();
});

// #893: the voice card's "Split that line" is far from the line, so focus
// moves to the suggested cut word once split mode shows it, and only once.
it("focuses the suggested cut word when split mode opens with one", () => {
  const words = [{ start: 0, end: 0.4, word: "Line" }, { start: 0.5, end: 1, word: " 0" }];
  const props = {
    runId: "run", mediaUrl: "/audio", segments: twoLines,
    capability: { seekEnabled: true, reasons: [], mediaDuration: 2 },
    lowConfidenceThreshold: 0.5, cursorIndex: 0, onSplitAt: vi.fn(),
  };
  const outside = document.createElement("button");
  document.body.append(outside);
  try {
    outside.focus();
    const { rerender } = render(<TranscriptPlayer {...props}
      splitFocus={{ segmentIndex: 0, sourceSegmentId: "seg-0", words, suggestedIndex: null }} />);
    // Split mode opened by the toolbar: no suggestion, focus stays put.
    expect(document.activeElement).toBe(outside);
    rerender(<TranscriptPlayer {...props}
      splitFocus={{ segmentIndex: 0, sourceSegmentId: "seg-0", words, suggestedIndex: 1 }} />);
    const suggested = document.querySelector("[data-suggested-cut]");
    expect(suggested?.textContent).toBe(" 0");
    expect(document.activeElement).toBe(suggested);
    // A later render with the same suggestion leaves focus where it is.
    outside.focus();
    rerender(<TranscriptPlayer {...props}
      splitFocus={{ segmentIndex: 0, sourceSegmentId: "seg-0", words, suggestedIndex: 1 }} />);
    expect(document.activeElement).toBe(outside);
  } finally {
    outside.remove();
  }
});
