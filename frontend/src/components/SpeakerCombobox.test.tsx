// @vitest-environment jsdom
import {
  act,
  cleanup,
  fireEvent,
  render,
  screen,
} from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { SpeakerCombobox } from "./SpeakerCombobox";

Element.prototype.scrollIntoView ??= () => {};

beforeEach(() => {
  vi.stubGlobal("CSS", { escape: (value: string) => value });
  vi.spyOn(Element.prototype, "scrollIntoView").mockImplementation(() => {});
});
afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

const speakers = [{ id: "alice", displayName: "Alice Chen" }];

describe("SpeakerCombobox outside press", () => {
  it("closes the list on a press outside it by default", () => {
    render(
      <SpeakerCombobox
        speakers={speakers}
        mode="controlled"
        label="Choose speaker"
        onSelect={vi.fn()}
        autoFocus
      />,
    );
    expect(screen.getByRole("listbox")).toBeTruthy();

    fireEvent.mouseDown(document.body);

    expect(screen.queryByRole("listbox")).toBeNull();
  });

  it("keeps the list open when the host opts out", () => {
    render(
      <SpeakerCombobox
        speakers={speakers}
        mode="controlled"
        label="Choose speaker"
        onSelect={vi.fn()}
        autoFocus
        dismissOnOutsidePress={false}
      />,
    );

    fireEvent.mouseDown(document.body);

    expect(screen.getByRole("listbox")).toBeTruthy();
  });
});

// [#772] A failed create must hand focus back to the input. Browsers drop
// focus from an element when it becomes disabled; jsdom neither does that nor
// lets a disabled element blur, so the tests blur the input just before the
// create starts to reproduce where the browser leaves focus.
describe("SpeakerCombobox focus after a failed create", () => {
  function deferred() {
    let resolve!: (ok: boolean) => void;
    const promise = new Promise<boolean>((r) => {
      resolve = r;
    });
    return { promise, resolve };
  }

  it("returns focus to the input so Escape closes the list", async () => {
    const pending = deferred();
    const onCreate = vi.fn(() => pending.promise);
    render(
      <SpeakerCombobox
        speakers={speakers}
        mode="command"
        label="S2: choose who this is"
        onSelect={vi.fn()}
        onCreate={onCreate}
        autoFocus
      />,
    );
    const input = screen.getByRole("combobox") as HTMLInputElement;
    fireEvent.change(input, { target: { value: "Mara" } });
    input.blur();
    fireEvent.click(screen.getByRole("option", { name: 'Create "Mara"' }));

    expect(onCreate).toHaveBeenCalledWith("Mara");
    expect(input.disabled).toBe(true);
    expect(document.activeElement).toBe(document.body);

    await act(async () => {
      pending.resolve(false);
      await pending.promise;
    });

    expect(input.disabled).toBe(false);
    expect(input.value).toBe("Mara");
    expect(document.activeElement).toBe(input);

    fireEvent.keyDown(input, { key: "Escape" });
    expect(screen.queryByRole("listbox")).toBeNull();
  });

  it("waits for the host to re-enable the picker before refocusing", async () => {
    const pending = deferred();
    const props = {
      speakers,
      mode: "command" as const,
      label: "S2: choose who this is",
      onSelect: vi.fn(),
      onCreate: vi.fn(() => pending.promise),
      autoFocus: true,
    };
    const { rerender } = render(<SpeakerCombobox {...props} />);
    const input = screen.getByRole("combobox") as HTMLInputElement;
    fireEvent.change(input, { target: { value: "Mara" } });
    input.blur();
    fireEvent.keyDown(input, { key: "Enter" });

    // The rail marks itself busy for the length of the enroll request.
    rerender(<SpeakerCombobox {...props} disabled />);
    await act(async () => {
      pending.resolve(false);
      await pending.promise;
    });
    expect(input.disabled).toBe(true);
    expect(document.activeElement).toBe(document.body);

    rerender(<SpeakerCombobox {...props} disabled={false} />);
    expect(document.activeElement).toBe(input);
  });

  it("leaves focus alone when the host toggles disabled with no failed create", () => {
    const props = {
      speakers,
      mode: "command" as const,
      label: "S2: choose who this is",
      onSelect: vi.fn(),
      onCreate: vi.fn(async () => false),
      autoFocus: true,
    };
    const { rerender } = render(<SpeakerCombobox {...props} />);
    const input = screen.getByRole("combobox") as HTMLInputElement;
    input.blur();

    rerender(<SpeakerCombobox {...props} disabled />);
    rerender(<SpeakerCombobox {...props} disabled={false} />);

    expect(props.onCreate).not.toHaveBeenCalled();
    expect(document.activeElement).toBe(document.body);
  });

  it("does not refocus the input after a successful create", async () => {
    const onCreate = vi.fn(async () => true);
    render(
      <SpeakerCombobox
        speakers={speakers}
        mode="command"
        label="S2: choose who this is"
        onSelect={vi.fn()}
        onCreate={onCreate}
        autoFocus
      />,
    );
    const input = screen.getByRole("combobox");
    fireEvent.change(input, { target: { value: "Mara" } });
    await act(async () => {
      fireEvent.keyDown(input, { key: "Enter" });
    });

    expect(screen.queryByRole("listbox")).toBeNull();
    expect(screen.queryByRole("combobox")).toBeNull();
    expect(document.activeElement).toBe(
      screen.getByRole("button", { name: "S2: choose who this is" }),
    );
  });
});

describe("SpeakerCombobox groups (audit P3)", () => {
  const roster = [
    { id: "priya", displayName: "Priya" },
    { id: "sam", displayName: "Sam" },
    { id: "v4", displayName: "Voice 4", placeholder: true },
  ];
  const groups = [
    { heading: "In this recording", speakers: [roster[0]] },
    { heading: "Named people", speakers: [roster[1]] },
  ];

  it("lists the choices under their headings and nothing else", () => {
    render(
      <SpeakerCombobox
        speakers={roster} groups={groups} mode="command" label="Name this voice"
        onSelect={vi.fn()} autoFocus
      />,
    );
    const here = screen.getByRole("group", { name: "In this recording" });
    const named = screen.getByRole("group", { name: "Named people" });
    expect(here.textContent).toContain("Priya");
    expect(named.textContent).toContain("Sam");
    expect(screen.getAllByRole("option").map((o) => o.textContent)).toEqual(["Priya", "Sam"]);
    expect(screen.queryByText("Voice 4")).toBeNull();
  });

  it("filters inside each group and keeps keyboard order across them", () => {
    const onSelect = vi.fn();
    render(
      <SpeakerCombobox
        speakers={roster} groups={groups} mode="command" label="Name this voice"
        onSelect={onSelect} autoFocus
      />,
    );
    const input = screen.getByRole("combobox");
    fireEvent.change(input, { target: { value: "sa" } });
    expect(screen.queryByRole("group", { name: "In this recording" })).toBeNull();
    fireEvent.keyDown(input, { key: "Enter" });
    expect(onSelect).toHaveBeenCalledWith("sam");
  });

  it("finds a hidden placeholder by its exact name instead of offering to create it", () => {
    const onSelect = vi.fn();
    render(
      <SpeakerCombobox
        speakers={roster} groups={groups} mode="command" label="Name this voice"
        onSelect={onSelect} onCreate={vi.fn(async () => true)} autoFocus
      />,
    );
    const input = screen.getByRole("combobox");
    fireEvent.change(input, { target: { value: "voice 4" } });
    expect(screen.queryByRole("option", { name: 'Create "voice 4"' })).toBeNull();
    expect(screen.getByRole("group", { name: "Other recordings" }).textContent).toContain("Voice 4");
    fireEvent.keyDown(input, { key: "Enter" });
    expect(onSelect).toHaveBeenCalledWith("v4");
  });

  it("keeps a placeholder hidden while the query only partly matches it", () => {
    render(
      <SpeakerCombobox
        speakers={roster} groups={groups} mode="command" label="Name this voice"
        onSelect={vi.fn()} autoFocus
      />,
    );
    fireEvent.change(screen.getByRole("combobox"), { target: { value: "Voice" } });
    expect(screen.queryByText("Voice 4")).toBeNull();
  });

  it("asks for a name when a roster of only placeholders lists nothing", () => {
    render(
      <SpeakerCombobox
        speakers={[roster[2]]} groups={[]} mode="command" label="Name this voice"
        onSelect={vi.fn()} onCreate={vi.fn(async () => true)} autoFocus
      />,
    );
    expect(screen.getByText("Type a name to add someone")).toBeTruthy();
  });

  it("does not invite typing into a disabled picker", () => {
    render(
      <SpeakerCombobox
        speakers={[roster[2]]} groups={[]} mode="command" label="Name this voice"
        onSelect={vi.fn()} onCreate={vi.fn(async () => true)} autoFocus disabled
      />,
    );
    expect(screen.queryByText("Type a name to add someone")).toBeNull();
  });
});

describe("SpeakerCombobox digit prefixes (#880)", () => {
  it("numbers grouped rows in the order the menu shows them", () => {
    render(
      <SpeakerCombobox
        speakers={[{ id: "b", displayName: "Bo" }, { id: "a", displayName: "Ada" }]}
        groups={[
          { heading: "In this recording", speakers: [{ id: "a", displayName: "Ada" }, { id: "voice:S1", displayName: "Voice 2 (no name yet)" }] },
          { heading: "Named people", speakers: [{ id: "b", displayName: "Bo" }] },
        ]}
        mode="command"
        label="Assign"
        digitPrefixes
        onSelect={vi.fn()}
        autoFocus
      />,
    );
    expect(screen.getAllByRole("option").map((o) => o.textContent)).toEqual([
      "1. Ada", "2. Voice 2 (no name yet)", "3. Bo",
    ]);
  });
});

describe("SpeakerCombobox focus after a keyboard pick (browser lane bug 3)", () => {
  it("puts focus back on the trigger once the host's write ends", () => {
    function Host({ busy, onSelect }: { busy: boolean; onSelect: (id: string) => void }) {
      return (
        <SpeakerCombobox
          speakers={speakers} mode="command" label="Assign a speaker to this whole line"
          disabled={busy} onSelect={onSelect}
        />
      );
    }
    const { rerender } = render(<Host busy={false} onSelect={vi.fn()} />);
    const trigger = screen.getByRole("button", { name: "Assign a speaker to this whole line" });
    trigger.focus();
    fireEvent.keyDown(trigger, { key: "Enter" });
    const box = screen.getByRole("combobox");
    fireEvent.change(box, { target: { value: "Alice" } });
    // The host disables the picker while its write is out, as the editor does.
    const onSelect = vi.fn(() => rerender(<Host busy onSelect={onSelect} />));
    rerender(<Host busy={false} onSelect={onSelect} />);
    act(() => {
      fireEvent.keyDown(screen.getByRole("combobox"), { key: "Enter" });
    });
    expect(onSelect).toHaveBeenCalledWith("alice");
    rerender(<Host busy={false} onSelect={onSelect} />);
    expect(document.activeElement).toBe(
      screen.getByRole("button", { name: "Assign a speaker to this whole line" }),
    );
  });
});
