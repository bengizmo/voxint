// @vitest-environment jsdom
import {
  act,
  cleanup,
  fireEvent,
  render,
  screen,
} from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  SpeakerAssignPopover,
  type SpeakerAssignPopoverProps,
} from "./SpeakerAssignPopover";

// jsdom has no scrollIntoView, so give vi.spyOn a function to wrap.
Element.prototype.scrollIntoView ??= () => {};

beforeEach(() => {
  vi.stubGlobal(
    "ResizeObserver",
    class {
      observe() {}
      disconnect() {}
    },
  );
  vi.stubGlobal("CSS", {
    escape: (value: string) => value.replaceAll(":", "\\:"),
  });
  vi.spyOn(Element.prototype, "scrollIntoView").mockImplementation(() => {});
});
afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

function setup(overrides: Partial<SpeakerAssignPopoverProps> = {}) {
  const props: SpeakerAssignPopoverProps = {
    anchorRect: new DOMRect(40, 50, 100, 20),
    currentSpeaker: "Voice 3",
    currentSpeakerId: null,
    currentLabel: "SPEAKER_00",
    resolved: false,
    labelSegmentCount: 12,
    speakers: [{ id: "alice", displayName: "Alice Chen" }],
    onAssign: vi.fn(),
    onCreate: vi.fn(async () => true),
    onReset: vi.fn(),
    onRename: vi.fn(),
    onClose: vi.fn(),
    ...overrides,
  };
  const result = render(<SpeakerAssignPopover {...props} />);
  return { ...result, props };
}

describe("SpeakerAssignPopover", () => {
  it("focuses search and assigns unresolved voices across their label", () => {
    const { props } = setup();
    expect(document.activeElement).toBe(screen.getByRole("combobox"));
    expect(
      (screen.getByRole("radio", { name: /All lines/ }) as HTMLInputElement)
        .checked,
    ).toBe(true);
    expect(screen.queryByRole("button", { name: /Rename/ })).toBeNull();
    fireEvent.click(screen.getByRole("option", { name: "Alice Chen" }));
    expect(props.onAssign).toHaveBeenCalledWith("alice", "label");
    expect(props.onClose).toHaveBeenCalledOnce();
  });

  it("defaults resolved speakers to segment scope and permits switching before reset", () => {
    const { props } = setup({ resolved: true, currentSpeakerId: "alice" });
    expect(
      (
        screen.getByRole("radio", {
          name: "Just this line",
        }) as HTMLInputElement
      ).checked,
    ).toBe(true);
    fireEvent.click(screen.getByRole("radio", { name: /All lines/ }));
    fireEvent.click(screen.getByRole("button", { name: /Reset/ }));
    expect(props.onReset).toHaveBeenCalledWith("label");
  });

  it("renames through the parent callback", () => {
    const { props } = setup({ resolved: true, currentSpeakerId: "alice" });
    fireEvent.click(screen.getByRole("button", { name: /Rename/ }));
    const input = screen.getByRole("textbox", { name: /Rename/ });
    expect(document.activeElement).toBe(input);
    fireEvent.change(input, { target: { value: " Mara " } });
    fireEvent.click(screen.getByRole("button", { name: "Save" }));
    expect(props.onRename).toHaveBeenCalledWith("Mara");
  });

  it("stays open when a click inside swaps its own target out", () => {
    // In a browser, React re-renders during the click, so the Rename button is
    // already detached when the click reaches the document listener. Model
    // that with a node that removes itself while handling the click.
    const { props } = setup({ resolved: true, currentSpeakerId: "alice" });
    const panel = document.querySelector(".sp-popover")!;
    const swapped = document.createElement("span");
    panel.appendChild(swapped);
    swapped.addEventListener("click", () => swapped.remove());
    swapped.dispatchEvent(new MouseEvent("click", { bubbles: true, cancelable: true }));
    expect(swapped.isConnected).toBe(false);
    expect(props.onClose).not.toHaveBeenCalled();
  });

  it("still closes on a click outside the panel", () => {
    const { props } = setup();
    document.body.dispatchEvent(new MouseEvent("click", { bubbles: true }));
    expect(props.onClose).toHaveBeenCalled();
  });

  it("keeps failed creations open and closes after successful creation", async () => {
    const onCreate = vi
      .fn()
      .mockResolvedValueOnce(false)
      .mockResolvedValueOnce(true);
    const { props } = setup({ onCreate });
    fireEvent.change(screen.getByRole("combobox"), {
      target: { value: "Mara" },
    });
    await act(async () =>
      fireEvent.click(screen.getByRole("option", { name: 'Create "Mara"' })),
    );
    expect(props.onClose).not.toHaveBeenCalled();
    await act(async () =>
      fireEvent.click(screen.getByRole("option", { name: 'Create "Mara"' })),
    );
    expect(onCreate).toHaveBeenLastCalledWith("Mara", "label");
    expect(props.onClose).toHaveBeenCalledOnce();
  });

  it("at Just this line, the create row names the whole voice", async () => {
    const { props } = setup({ resolved: true, labelSegmentCount: 6, createAtLine: true });
    expect(screen.getByRole("radio", { name: "Just this line" })).toHaveProperty("checked", true);
    fireEvent.change(screen.getByRole("combobox"), { target: { value: "Mara" } });
    expect(screen.queryByRole("option", { name: 'Create "Mara"' })).toBeNull();
    await act(async () =>
      fireEvent.click(
        screen.getByRole("option", { name: "Name this voice \u201cMara\u201d on all 6 lines" }),
      ),
    );
    expect(props.onCreate).toHaveBeenLastCalledWith("Mara", "segment");
    expect(props.onClose).toHaveBeenCalledOnce();
  });

  it("counts only the lines that follow the voice", () => {
    setup({ resolved: true, labelSegmentCount: 6, followingLineCount: 4, createAtLine: true });
    fireEvent.change(screen.getByRole("combobox"), { target: { value: "Mara" } });
    expect(
      screen.getByRole("option", {
        name: "Name this voice \u201cMara\u201d on the 4 of its 6 lines that follow it",
      }),
    ).toBeTruthy();
  });

  it("says one line when the voice has only one", () => {
    setup({ resolved: true, labelSegmentCount: 1, createAtLine: true });
    fireEvent.change(screen.getByRole("combobox"), { target: { value: "Mara" } });
    expect(
      screen.getByRole("option", { name: "Name this voice \u201cMara\u201d on its one line" }),
    ).toBeTruthy();
  });

  it("offers no create row at Just this line unless the editor allows it", () => {
    setup({ resolved: true });
    fireEvent.change(screen.getByRole("combobox"), { target: { value: "Mara" } });
    expect(screen.queryByRole("option", { name: /Mara/ })).toBeNull();
    fireEvent.click(screen.getByRole("radio", { name: /All lines/ }));
    expect(screen.getByRole("option", { name: 'Create "Mara"' })).toBeTruthy();
  });

  it("offers no create row when the editor cannot create", () => {
    setup({ resolved: true, onCreate: undefined, createAtLine: true });
    fireEvent.change(screen.getByRole("combobox"), { target: { value: "Mara" } });
    expect(screen.queryByRole("option", { name: /Mara/ })).toBeNull();
  });

  it("handles Escape from the nested combobox and restores the opener on unmount", () => {
    const trigger = document.createElement("button");
    document.body.append(trigger);
    trigger.focus();
    const { props, unmount } = setup();
    fireEvent.keyDown(screen.getByRole("combobox"), { key: "Escape" });
    expect(props.onClose).toHaveBeenCalledOnce();
    unmount();
    expect(document.activeElement).toBe(trigger);
    trigger.remove();
  });

  it("closes only for outside clicks, not internal interactions", () => {
    const { props } = setup();
    fireEvent.click(screen.getByRole("radio", { name: "Just this line" }));
    expect(props.onClose).not.toHaveBeenCalled();
    fireEvent.click(document.body);
    expect(props.onClose).toHaveBeenCalledOnce();
  });

  it("keeps the speaker list in place when a control below it is pressed", () => {
    // The list is laid out in flow here. If a mousedown on a control below it
    // collapsed the list, that control would move before mouseup and a real
    // click would land outside the popover and close it.
    setup();
    for (const control of [
      screen.getByRole("radio", { name: "Just this line" }),
      screen.getByRole("button", { name: /Reset/ }),
    ]) {
      fireEvent.mouseDown(control);
      expect(screen.getByRole("listbox")).toBeTruthy();
    }
  });

  it("flips above near the bottom and clamps horizontally", () => {
    vi.spyOn(HTMLElement.prototype, "getBoundingClientRect").mockReturnValue(
      new DOMRect(0, 0, 320, 300),
    );
    setup({
      anchorRect: new DOMRect(
        window.innerWidth - 20,
        window.innerHeight - 40,
        10,
        20,
      ),
    });
    const panel = screen.getByRole("dialog");
    expect(panel.style.top).toBe(`${window.innerHeight - 344}px`);
    expect(panel.style.left).toBe(`${window.innerWidth - 328}px`);
  });

  it("fires onHearVoice and keeps the popover open", () => {
    const onHearVoice = vi.fn();
    const { props } = setup({ onHearVoice });
    fireEvent.click(screen.getByRole("button", { name: /Hear this voice/ }));
    expect(onHearVoice).toHaveBeenCalledOnce();
    expect(props.onClose).not.toHaveBeenCalled();
  });

  it("lists comparison voices and plays the chosen one without closing", () => {
    const onHearSpeaker = vi.fn();
    const { props } = setup({
      comparableSpeakers: [
        { id: "alice", displayName: "Alice Chen" },
        { id: "bo", displayName: "Bo Diaz" },
      ],
      onHearSpeaker,
    });
    const list = screen.getByRole("list", {
      name: "Compare with a voice named in this recording:",
    });
    expect(list.querySelectorAll("button")).toHaveLength(2);

    fireEvent.click(screen.getByRole("button", { name: "Hear Bo Diaz" }));

    expect(onHearSpeaker).toHaveBeenCalledExactlyOnceWith("bo");
    expect(props.onClose).not.toHaveBeenCalled();
  });

  it.each([
    ["no handler", { comparableSpeakers: [{ id: "alice", displayName: "Alice Chen" }] }],
    ["no voices", { comparableSpeakers: [], onHearSpeaker: vi.fn() }],
  ])("renders no comparison list with %s", (_case, overrides) => {
    setup(overrides);
    expect(screen.queryByText(/Compare with a voice/)).toBeNull();
  });

  it("does not render the hear button when onHearVoice is omitted", () => {
    setup();
    expect(screen.queryByRole("button", { name: /Hear this voice/ })).toBeNull();
  });

  it("preserves focus moved to an outside control on unmount", () => {
    const outside = document.createElement("button");
    document.body.append(outside);
    const { unmount } = setup();
    outside.focus();
    unmount();
    expect(document.activeElement).toBe(outside);
    outside.remove();
  });

  // The opener the editor focuses before opening the menu, reporting `rect`.
  function focusedAnchor(rect: { top: number; left: number }) {
    const anchor = document.createElement("button");
    document.body.append(anchor);
    anchor.focus();
    const at = { ...rect };
    vi.spyOn(anchor, "getBoundingClientRect").mockImplementation(
      () => new DOMRect(at.left, at.top, 100, 20),
    );
    return { anchor, at };
  }

  it("closes when a scroll moves the anchor and removes the listener on unmount", () => {
    const { anchor, at } = focusedAnchor({ top: 50, left: 40 });
    const { props, unmount } = setup();
    at.top = 10;
    fireEvent.scroll(document);
    expect(props.onClose).toHaveBeenCalledOnce();
    unmount();
    fireEvent.scroll(document);
    expect(props.onClose).toHaveBeenCalledOnce();
    anchor.remove();
  });

  it("stays open when a scroll leaves the anchor in place (#716)", () => {
    // The browser scrolling the focused opener into view: the anchor was
    // measured after that scroll, and its event arrives a frame later.
    const { anchor } = focusedAnchor({ top: 50, left: 40 });
    const { props } = setup();
    fireEvent.scroll(document);
    expect(props.onClose).not.toHaveBeenCalled();
    anchor.remove();
  });

  it("stays open when something inside the panel scrolls (#716)", () => {
    const { anchor, at } = focusedAnchor({ top: 50, left: 40 });
    const { props } = setup();
    at.top = 10; // even if the anchor reads as moved, an inner scroll is ignored
    fireEvent.scroll(screen.getByRole("listbox"));
    expect(props.onClose).not.toHaveBeenCalled();
    anchor.remove();
  });

  it("closes on scroll once its anchor has left the page", () => {
    const { anchor } = focusedAnchor({ top: 50, left: 40 });
    const { props } = setup();
    anchor.remove();
    fireEvent.scroll(document);
    expect(props.onClose).toHaveBeenCalledOnce();
  });

  it("closes after focus leaves but permits focus moves within the panel", () => {
    const frames: FrameRequestCallback[] = [];
    vi.stubGlobal("requestAnimationFrame", (callback: FrameRequestCallback) => {
      frames.push(callback);
      return frames.length;
    });
    const flushFrames = () => act(() => {
      for (const callback of frames.splice(0)) callback(0);
    });
    const outside = document.createElement("button");
    document.body.append(outside);
    const { props, unmount } = setup();
    screen.getByRole("radio", { name: "Just this line" }).focus();
    flushFrames();
    expect(props.onClose).not.toHaveBeenCalled();
    outside.focus();
    flushFrames();
    expect(props.onClose).toHaveBeenCalledOnce();
    screen.getByRole("combobox").focus();
    outside.focus();
    unmount();
    flushFrames();
    expect(props.onClose).toHaveBeenCalledOnce();
    outside.remove();
  });
});

const otherSpeakers = [{ id: "dana", displayName: "Dana" }];
it("renders other-recording comparisons only with both props", () => {
  const { props, rerender } = setup({ otherRecordingSpeakers: otherSpeakers });
  expect(screen.queryByText("Compare with a voice from another recording")).toBeNull();
  rerender(<SpeakerAssignPopover {...props} otherRecordingSpeakers={[]} onHearOtherRecording={vi.fn()} />);
  expect(screen.queryByText("Compare with a voice from another recording")).toBeNull();
});
it("labels other-recording buttons and previews without closing the popover", () => {
  const hear = vi.fn();
  const { props } = setup({ otherRecordingSpeakers: otherSpeakers, onHearOtherRecording: hear });
  const button = screen.getByRole("button", { name: "Hear Dana from another recording" });
  expect(button.textContent).toBe("▸ Dana");
  expect(screen.getByRole("list", { name: "Compare with a voice from another recording" })).toBeTruthy();
  fireEvent.click(button);
  expect(hear).toHaveBeenCalledWith("dana");
  expect(props.onClose).not.toHaveBeenCalled();
  expect(screen.getByRole("dialog")).toBeTruthy();
});
it("derives the other-recording default for late lists and preserves the operator toggle", async () => {
  const { props, rerender } = setup({ onHearOtherRecording: vi.fn() });
  rerender(<SpeakerAssignPopover {...props} otherRecordingSpeakers={otherSpeakers} />);
  const details = screen.getByText("Compare with a voice from another recording").closest("details")!;
  expect(details.open).toBe(true);
  // Flush the programmatic open toggle; it must not count as operator intent.
  await act(async () => { fireEvent(details, new Event("toggle")); });
  rerender(<SpeakerAssignPopover {...props} otherRecordingSpeakers={otherSpeakers} comparableSpeakers={otherSpeakers} onHearSpeaker={vi.fn()} />);
  expect(details.open).toBe(false);
  await act(async () => {
    details.open = true;
    fireEvent(details, new Event("toggle"));
  });
  rerender(<SpeakerAssignPopover {...props} otherRecordingSpeakers={otherSpeakers} comparableSpeakers={otherSpeakers} onHearSpeaker={vi.fn()} disabled />);
  expect(details.open).toBe(true);
  expect((screen.getByRole("button", { name: "Hear Dana from another recording" }) as HTMLButtonElement).disabled).toBe(true);
});
it("starts other-recording comparisons collapsed alongside in-recording comparisons", () => {
  setup({ otherRecordingSpeakers: otherSpeakers, onHearOtherRecording: vi.fn(), comparableSpeakers: otherSpeakers, onHearSpeaker: vi.fn() });
  expect(screen.getByText("Compare with a voice from another recording").closest("details")!.open).toBe(false);
});
