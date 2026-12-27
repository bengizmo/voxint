// The editor download menu's "Remove filler words" switch (#880).
//
// fragments/export_menu.html renders the switch hidden and disabled, so with
// JavaScript off nothing in the menu looks operable without doing anything.
// The editor island reveals it and, on each change, adds or removes
// `fillers=drop` on exactly the links the server marked `data-filler-link`:
// the reviewed reading .txt, the two reviewed Markdown copies and "Read on
// screen". The timed .txt, subtitles, data files and the raw and enhanced
// variants (the words as transcribed) never take it. The state lives in those
// links alone (no storage), so a fresh page starts with fillers kept.

export const FILLERS_KEPT_NOTE = "Filler words stay in every file.";
export const FILLERS_REMOVED_NOTE =
  "The reviewed reading .txt, the Markdown copies and Read on screen leave out filler words. Every other file keeps them, translations included.";

/** One href with `fillers=drop` added or removed, every other parameter kept in order. */
export function withFillers(href: string, drop: boolean): string {
  const hash = href.indexOf("#");
  const base = hash >= 0 ? href.slice(0, hash) : href;
  const fragment = hash >= 0 ? href.slice(hash) : "";
  const query = base.indexOf("?");
  const path = query >= 0 ? base.slice(0, query) : base;
  const params = (query >= 0 ? base.slice(query + 1) : "")
    .split("&")
    .filter((p) => p !== "" && !p.startsWith("fillers="));
  if (drop) params.push("fillers=drop");
  return `${path}${params.length ? `?${params.join("&")}` : ""}${fragment}`;
}

/** Apply one switch state to the menu's filler-capable links and its note. */
export function applyFillerSwitch(root: ParentNode, drop: boolean): void {
  for (const link of root.querySelectorAll<HTMLAnchorElement>("a[data-filler-link]")) {
    const href = link.getAttribute("href");
    if (href !== null) link.setAttribute("href", withFillers(href, drop));
  }
  const note = root.querySelector<HTMLElement>("#export-fillers-note");
  if (note) note.textContent = drop ? FILLERS_REMOVED_NOTE : FILLERS_KEPT_NOTE;
}

/** Reveal and wire the switch; returns the cleanup, or null off the editor page. */
export function wireFillerSwitch(root: Document = document): (() => void) | null {
  const box = root.getElementById("export-fillers");
  const input = root.getElementById("export-fillers-switch");
  if (!box || !(input instanceof HTMLInputElement)) return null;
  const onChange = () => applyFillerSwitch(root, input.checked);
  input.disabled = false;
  box.hidden = false;
  // A browser restoring a checked box on Back keeps the links in step with it.
  applyFillerSwitch(root, input.checked);
  input.addEventListener("change", onChange);
  return () => input.removeEventListener("change", onChange);
}
