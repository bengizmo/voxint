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
import type { LabelStateShape } from "../lib/speaker-bands";
import { lineMenuGroups } from "../lib/speaker-groups";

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

// [#772] A failed create must hand focus back to the input. The input is
// read-only (no longer disabled) while a create is out, so focus normally
// stays; the tests blur the input just before the create starts to cover
// focus that left it meanwhile.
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
    expect(input.readOnly).toBe(true);
    expect(document.activeElement).toBe(document.body);

    await act(async () => {
      pending.resolve(false);
      await pending.promise;
    });

    expect(input.readOnly).toBe(false);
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
    expect(input.readOnly).toBe(true);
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

describe("an auto-saved voice listed by this recording's number (#880 review M1)", () => {
  // "v1" is saved as "Voice 1" and shows "Voice 6" here; "v6" is another
  // recording's placeholder stored as "Voice 6".
  const roster = [
    { id: "v1", displayName: "Voice 1", placeholder: true },
    { id: "v6", displayName: "Voice 6", placeholder: true },
    { id: "ada", displayName: "Ada" },
  ];
  const groups = [
    {
      heading: "In this recording",
      speakers: [{
        id: "v1", displayName: "Voice 6", placeholder: true,
        hint: "saved as \u201cVoice 1\u201d", alias: "Voice 1",
      }],
    },
    { heading: "Named people", speakers: [{ id: "ada", displayName: "Ada" }] },
  ];

  it("names the picked voice as it is listed, not by its speakers-list name", () => {
    render(
      <SpeakerCombobox
        speakers={roster} groups={groups} mode="controlled" value="v1"
        label="Who they are" onSelect={vi.fn()}
      />,
    );
    expect(screen.getByRole("button", { name: "Who they are" }).textContent).toBe("Voice 6");
  });

  it("keeps both Voice 6 rows, told apart, and no Create row (round-2 review M1)", () => {
    const onSelect = vi.fn();
    render(
      <SpeakerCombobox
        speakers={roster} groups={groups} mode="command" label="Name this voice"
        onSelect={onSelect} onCreate={vi.fn(async () => true)} autoFocus
      />,
    );
    const input = screen.getByRole("combobox");
    fireEvent.change(input, { target: { value: "Voice 6" } });
    expect(screen.queryByRole("option", { name: 'Create "Voice 6"' })).toBeNull();
    expect(screen.getAllByRole("option").map((o) => o.textContent)).toEqual([
      "Voice 6 · saved as \u201cVoice 1\u201d",
      "Voice 6 · in your speakers list",
    ]);
    expect(screen.getByRole("group", { name: "Other recordings" })).toBeTruthy();
    // Enter picks the active row, which is the first one listed: this
    // recording's voice. The other one is a key press away.
    fireEvent.keyDown(input, { key: "ArrowDown" });
    fireEvent.keyDown(input, { key: "Enter" });
    expect(onSelect).toHaveBeenCalledWith("v6");
  });

  it("Enter picks neither of two rows called alike, and says so (delta review)", () => {
    const onSelect = vi.fn();
    render(
      <SpeakerCombobox
        speakers={roster} groups={groups} mode="command" label="Name this voice"
        onSelect={onSelect} autoFocus
      />,
    );
    const input = screen.getByRole("combobox");
    fireEvent.change(input, { target: { value: "voice 6" } });
    expect(screen.queryByRole("status")).toBeNull();
    fireEvent.keyDown(input, { key: "Enter" });
    expect(onSelect).not.toHaveBeenCalled();
    expect(screen.getByRole("status").textContent).toBe("Two voices are called Voice 6. Choose one.");
    // The arrow keys choose one; Enter then picks it as usual.
    fireEvent.keyDown(input, { key: "ArrowDown" });
    expect(screen.queryByRole("status")).toBeNull();
    fireEvent.keyDown(input, { key: "ArrowUp" });
    fireEvent.keyDown(input, { key: "Enter" });
    expect(onSelect).toHaveBeenCalledWith("v1");
  });

  it("a click still picks one of the rows called alike", () => {
    const onSelect = vi.fn();
    render(
      <SpeakerCombobox
        speakers={roster} groups={groups} mode="command" label="Name this voice"
        onSelect={onSelect} autoFocus
      />,
    );
    fireEvent.change(screen.getByRole("combobox"), { target: { value: "Voice 6" } });
    const other = screen.getAllByRole("option").find((o) => o.textContent === "Voice 6 · in your speakers list");
    fireEvent.click(other!);
    expect(onSelect).toHaveBeenCalledWith("v6");
  });

  it("Enter on a name only one row has picks it at once", () => {
    const onSelect = vi.fn();
    render(
      <SpeakerCombobox
        speakers={roster} groups={groups} mode="command" label="Name this voice"
        onSelect={onSelect} autoFocus
      />,
    );
    const input = screen.getByRole("combobox");
    fireEvent.change(input, { target: { value: "Ada" } });
    fireEvent.keyDown(input, { key: "Enter" });
    expect(onSelect).toHaveBeenCalledWith("ada");
  });

  it("the closed box keeps the hint for a speakers-list pick that reads like a voice here", () => {
    const { rerender } = render(
      <SpeakerCombobox
        speakers={roster} groups={groups} mode="controlled" value="v6"
        label="Who they are" onSelect={vi.fn()}
      />,
    );
    const box = () => screen.getByRole("button", { name: "Who they are" }).textContent;
    expect(box()).toBe("Voice 6 · in your speakers list");
    const marked = [
      ...groups,
      { heading: "Named people", speakers: [{ id: "x", displayName: "Voice 6", hint: "in your speakers list" }] },
    ];
    rerender(
      <SpeakerCombobox
        speakers={[...roster, { id: "x", displayName: "Voice 6" }]} groups={marked}
        mode="controlled" value="x" label="Who they are" onSelect={vi.fn()}
      />,
    );
    expect(box()).toBe("Voice 6 · in your speakers list");
    rerender(
      <SpeakerCombobox
        speakers={roster} groups={groups} mode="controlled" value="ada"
        label="Who they are" onSelect={vi.fn()}
      />,
    );
    expect(box()).toBe("Ada");
  });

  it("still reaches another recording's voice when an unnamed voice here reads alike", () => {
    const unnamed = [
      { heading: "In this recording", speakers: [{ id: "voice:SPEAKER_05", displayName: "Voice 6 (no name yet)" }] },
    ];
    render(
      <SpeakerCombobox
        speakers={roster} groups={unnamed} mode="command" label="Give this line to"
        onSelect={vi.fn()} onCreate={vi.fn(async () => true)} autoFocus
      />,
    );
    fireEvent.change(screen.getByRole("combobox"), { target: { value: "Voice 6" } });
    expect(screen.getAllByRole("option").map((o) => o.textContent)).toEqual([
      "Voice 6 (no name yet)",
      "Voice 6 · in your speakers list",
    ]);
  });

  it("finds this recording's voice by its speakers-list name (browser lane A)", () => {
    const onSelect = vi.fn();
    render(
      <SpeakerCombobox
        speakers={roster} groups={groups} mode="command" label="Name this voice"
        onSelect={onSelect} onCreate={vi.fn(async () => true)} autoFocus
      />,
    );
    const input = screen.getByRole("combobox");
    fireEvent.change(input, { target: { value: "Voice 1" } });
    expect(screen.getAllByRole("option").map((o) => o.textContent)).toEqual([
      "Voice 6 · saved as \u201cVoice 1\u201d",
    ]);
    fireEvent.keyDown(input, { key: "Enter" });
    expect(onSelect).toHaveBeenCalledWith("v1");
  });

  it("waits on Enter when the speakers-list name also matches another row", () => {
    const onSelect = vi.fn();
    const withUnnamed = [
      {
        heading: "In this recording",
        speakers: [...groups[0].speakers, { id: "voice:SPEAKER_00", displayName: "Voice 1 (no name yet)" }],
      },
    ];
    render(
      <SpeakerCombobox
        speakers={roster} groups={withUnnamed} mode="command" label="Give this line to"
        onSelect={onSelect} autoFocus
      />,
    );
    const input = screen.getByRole("combobox");
    fireEvent.change(input, { target: { value: "voice 1" } });
    expect(screen.getAllByRole("option")).toHaveLength(2);
    fireEvent.keyDown(input, { key: "Enter" });
    expect(onSelect).not.toHaveBeenCalled();
    expect(screen.getByRole("status").textContent).toBe("Two voices are called Voice 1. Choose one.");
  });

  it("leaves out the excluded speaker but still counts its name as taken (C)", () => {
    render(
      <SpeakerCombobox
        speakers={roster} groups={groups} mode="command" label="Someone else"
        onSelect={vi.fn()} onCreate={vi.fn(async () => true)} excludeId="v1" autoFocus
      />,
    );
    fireEvent.change(screen.getByRole("combobox"), { target: { value: "Voice 6" } });
    expect(screen.getAllByRole("option").map((o) => o.textContent)).toEqual([
      "Voice 6 · in your speakers list",
    ]);
  });
});

function bandState(over: Partial<LabelStateShape>): LabelStateShape {
  return {
    label: "SPEAKER_00", displayName: "Voice 1", paletteIndex: 0, turnCount: 1, totalSeconds: 3,
    resolution: "unresolved", speakerId: null, speakerName: null, cosineConfidence: null,
    cosineSpeakerId: null, cosineSpeakerName: null, cosineGrounded: false, llmHintName: null,
    band: null, bandReason: null, candidatePromptAllowed: false, candidateSpeakerId: null,
    candidateSpeakerName: null, matchDecision: null, matchReason: null, matchSimilarity: null,
    matchMargin: null, matchVoteAgreement: null, matchEligibleSeconds: 0, ...over,
  };
}

describe("a saved voice typed by its stored name (#935 review High 2)", () => {
  // SPEAKER_00 is this recording's unnamed Voice 1. SPEAKER_05 shows the
  // saved voice "v1" as Voice 6; its stored name is "Voice 1", which the
  // Speakers page still shows. Typing "Voice 1" must find both and Enter
  // must pick neither, without ever showing the stored name.
  const roster = [
    { id: "v1", displayName: "Voice 1", placeholder: true },
    { id: "ada", displayName: "Ada" },
  ];
  const voices: LabelStateShape[] = [
    bandState({ label: "SPEAKER_00", displayName: "Voice 1" }),
    bandState({
      label: "SPEAKER_05", displayName: "Voice 6", resolution: "auto_enroll",
      speakerId: "v1", speakerName: "Voice 6", speakerSearchName: "Voice 1",
      unnamedSaved: true, savedFrom: null,
    }),
  ];
  const lines = [{ label: "SPEAKER_00" }, { label: "SPEAKER_05" }];

  it("finds the saved voice by its stored name, and Enter picks neither", () => {
    const groups = lineMenuGroups(roster, voices, lines);
    const onSelect = vi.fn();
    render(
      <SpeakerCombobox
        speakers={roster} groups={groups} mode="command" label="Who is this"
        onSelect={onSelect} autoFocus
      />,
    );
    const input = screen.getByRole("combobox");
    fireEvent.change(input, { target: { value: "Voice 1" } });
    const options = screen.getAllByRole("option").map((o) => o.textContent ?? "");
    expect(options.some((o) => o.startsWith("Voice 6"))).toBe(true);
    expect(options.some((o) => o.startsWith("Voice 1"))).toBe(true);
    fireEvent.keyDown(input, { key: "Enter" });
    expect(onSelect).not.toHaveBeenCalled();
    expect(screen.getByRole("status").textContent).toBe("Two voices are called Voice 1. Choose one.");
    expect(options.join(" ")).not.toMatch(/saved as|speakers list/);
  });
});

describe("a unique exact match wins over a prefix match (#935 delta review High 1)", () => {
  // "v1" is saved as "Voice 1" and shown here as Voice 6; Voice 10 is a
  // named speaker listed first by prefix. Nobody here reads "Voice 1".
  const roster = [
    { id: "v1", displayName: "Voice 1", placeholder: true },
    { id: "v10", displayName: "Voice 10" },
  ];
  const groups = [
    { heading: "Named people", speakers: [{ id: "v10", displayName: "Voice 10" }] },
    {
      heading: "In this recording",
      speakers: [{ id: "v1", displayName: "Voice 6", placeholder: true, alias: "Voice 1" }],
    },
  ];

  it("Enter picks the voice the typed name is exactly, not a longer name", () => {
    const onSelect = vi.fn();
    render(
      <SpeakerCombobox
        speakers={roster} groups={groups} mode="command" label="Who is this"
        onSelect={onSelect} autoFocus
      />,
    );
    const input = screen.getByRole("combobox");
    fireEvent.change(input, { target: { value: "Voice 1" } });
    const active = screen.getAllByRole("option").find((o) => o.getAttribute("aria-selected") === "true");
    expect(active?.textContent).toBe("Voice 6");
    fireEvent.keyDown(input, { key: "Enter" });
    expect(onSelect).toHaveBeenCalledWith("v1");
  });

  it("the same holds for an exact display name behind a prefix match", () => {
    const onSelect = vi.fn();
    const named = [{ id: "ab", displayName: "Abe Lincoln" }, { id: "a", displayName: "Abe" }];
    render(
      <SpeakerCombobox
        speakers={named}
        groups={[
          { heading: "First", speakers: [named[0]] },
          { heading: "Second", speakers: [named[1]] },
        ]}
        mode="command" label="Who is this" onSelect={onSelect} autoFocus
      />,
    );
    const input = screen.getByRole("combobox");
    fireEvent.change(input, { target: { value: "abe" } });
    fireEvent.keyDown(input, { key: "Enter" });
    expect(onSelect).toHaveBeenCalledWith("a");
  });
});
