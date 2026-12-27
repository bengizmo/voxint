// @vitest-environment jsdom
import { afterEach, describe, expect, it } from "vitest";
import { FILLERS_KEPT_NOTE, FILLERS_REMOVED_NOTE, applyFillerSwitch, wireFillerSwitch, withFillers } from "./filler-switch";

// The editor menu as fragments/export_menu.html renders it (#880): the switch
// hidden and disabled, the filler-capable links marked `data-filler-link`.
// tests/integration/test_editor_download_marks.py pins the same set server-side.
const MENU = `
<div id="export-fillers" hidden>
  <label><input type="checkbox" id="export-fillers-switch" disabled> Remove filler words</label>
  <p id="export-fillers-note">${FILLERS_KEPT_NOTE}</p>
</div>
<a id="read" href="/runs/R/transcript?read=1&amp;timestamps=false" data-filler-link>Read on screen</a>
<a id="reading" href="/review/R/export.txt?text=corrected&amp;style=reading&amp;marks=apply" download data-filler-link>txt</a>
<a id="clock" href="/review/R/export.txt?text=corrected&amp;style=clock&amp;marks=apply" download>timed</a>
<a id="md" href="/review/R/export.md?text=corrected&amp;timestamps=false&amp;marks=apply" download data-filler-link>md</a>
<a id="mdtimed" href="/review/R/export.md?text=corrected&amp;marks=apply" download data-filler-link>md</a>
<a id="srt" href="/review/R/export.srt?text=corrected&amp;marks=apply" download>srt</a>
<a id="vtt" href="/review/R/export.vtt?text=corrected&amp;marks=apply" download>vtt</a>
<a id="json" href="/review/R/export.json?text=corrected&amp;marks=apply" download>json</a>
<a id="rttm" href="/review/R/export.rttm" download>rttm</a>
<a id="rawreading" href="/review/R/export.txt?text=raw&amp;style=reading" download>raw</a>
<a id="tr" href="/review/R/export.txt?lang=fr&amp;style=reading" download>fr</a>
`;

const hrefs = () =>
  Object.fromEntries([...document.querySelectorAll("a")].map((a) => [a.id, a.getAttribute("href")]));

afterEach(() => { document.body.innerHTML = ""; });

describe("withFillers", () => {
  it("adds and removes only the fillers parameter", () => {
    expect(withFillers("/x?a=1&b=2", true)).toBe("/x?a=1&b=2&fillers=drop");
    expect(withFillers("/x?a=1&fillers=drop&b=2", false)).toBe("/x?a=1&b=2");
    expect(withFillers("/x?fillers=drop", true)).toBe("/x?fillers=drop");
    expect(withFillers("/x", true)).toBe("/x?fillers=drop");
    expect(withFillers("/x?fillers=drop#top", false)).toBe("/x#top");
  });
});

describe("the editor menu's filler switch (#880)", () => {
  it("stays hidden and disabled until wired, then starts off", () => {
    document.body.innerHTML = MENU;
    const box = document.getElementById("export-fillers")!;
    const input = document.getElementById("export-fillers-switch") as HTMLInputElement;
    expect(box.hidden).toBe(true);
    expect(input.disabled).toBe(true);
    const before = hrefs();
    wireFillerSwitch();
    expect(box.hidden).toBe(false);
    expect(input.disabled).toBe(false);
    expect(input.checked).toBe(false);
    expect(hrefs()).toEqual(before);
    expect(document.getElementById("export-fillers-note")!.textContent).toBe(FILLERS_KEPT_NOTE);
  });

  it("rewrites exactly the filler-capable links and the note, and back", () => {
    document.body.innerHTML = MENU;
    const before = hrefs();
    wireFillerSwitch();
    const input = document.getElementById("export-fillers-switch") as HTMLInputElement;
    input.checked = true;
    input.dispatchEvent(new Event("change"));
    const after = hrefs();
    const changed = Object.keys(after).filter((id) => after[id] !== before[id]).sort();
    expect(changed).toEqual(["md", "mdtimed", "read", "reading"]);
    for (const id of changed) expect(after[id]).toBe(`${before[id]}&fillers=drop`);
    expect(document.getElementById("export-fillers-note")!.textContent).toBe(FILLERS_REMOVED_NOTE);
    input.checked = false;
    input.dispatchEvent(new Event("change"));
    expect(hrefs()).toEqual(before);
    expect(document.getElementById("export-fillers-note")!.textContent).toBe(FILLERS_KEPT_NOTE);
  });

  it("follows a checked box the browser restored", () => {
    document.body.innerHTML = MENU;
    (document.getElementById("export-fillers-switch") as HTMLInputElement).checked = true;
    wireFillerSwitch();
    expect(hrefs().reading).toContain("&fillers=drop");
    expect(hrefs().srt).not.toContain("fillers");
  });

  it("is a no-op off the editor page", () => {
    document.body.innerHTML = '<a data-filler-link href="/x?a=1">x</a>';
    expect(wireFillerSwitch()).toBeNull();
    applyFillerSwitch(document, false);
    expect(document.querySelector("a")!.getAttribute("href")).toBe("/x?a=1");
  });
});
