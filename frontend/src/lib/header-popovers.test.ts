// @vitest-environment jsdom
import { describe, expect, it, beforeEach } from "vitest";
import { armHeaderPopovers } from "./header-popovers";

function build(): { notes: HTMLDetailsElement; source: HTMLDetailsElement; outside: HTMLElement } {
  document.body.innerHTML = `
    <details class="editor-pop" id="notes" open>
      <summary>Notes</summary>
      <div><textarea id="ta"></textarea></div>
    </details>
    <details class="editor-pop" id="source"><summary>Source</summary><p id="in-source">x</p></details>
    <button id="outside">elsewhere</button>`;
  return {
    notes: document.getElementById("notes") as HTMLDetailsElement,
    source: document.getElementById("source") as HTMLDetailsElement,
    outside: document.getElementById("outside") as HTMLElement,
  };
}

let armed = false;
beforeEach(() => {
  if (!armed) {
    armHeaderPopovers(document);
    armed = true;
  }
});

describe("armHeaderPopovers", () => {
  it("closes the open panel on Escape from inside it and focuses its summary", () => {
    const { notes } = build();
    const ta = document.getElementById("ta") as HTMLTextAreaElement;
    ta.focus();
    ta.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape", bubbles: true, cancelable: true }));
    expect(notes.open).toBe(false);
    expect(document.activeElement).toBe(notes.querySelector("summary"));
  });

  it("leaves panels alone on Escape from outside them", () => {
    const { notes, outside } = build();
    outside.focus();
    outside.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape", bubbles: true, cancelable: true }));
    expect(notes.open).toBe(true);
  });

  it("ignores an Escape another handler already took", () => {
    const { notes } = build();
    const ta = document.getElementById("ta") as HTMLTextAreaElement;
    const ev = new KeyboardEvent("keydown", { key: "Escape", bubbles: true, cancelable: true });
    ev.preventDefault();
    ta.dispatchEvent(ev);
    expect(notes.open).toBe(true);
  });

  it("closes the open panel on a click outside it, not inside it", () => {
    const { notes, outside } = build();
    document.getElementById("ta")!.dispatchEvent(new MouseEvent("click", { bubbles: true }));
    expect(notes.open).toBe(true);
    outside.dispatchEvent(new MouseEvent("click", { bubbles: true }));
    expect(notes.open).toBe(false);
  });

  it("closes on an outside click that a control stops from bubbling", () => {
    const { notes, outside } = build();
    outside.addEventListener("click", (event) => event.stopPropagation());
    outside.dispatchEvent(new MouseEvent("click", { bubbles: true }));
    expect(notes.open).toBe(false);
  });

  it("stays open when a touch scroll starts outside it (pointerdown, no click)", () => {
    const { notes, outside } = build();
    outside.dispatchEvent(new Event("pointerdown", { bubbles: true }));
    expect(notes.open).toBe(true);
  });
});
