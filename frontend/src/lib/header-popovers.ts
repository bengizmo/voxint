// The editor header's disclosures (details.editor-pop) drop their panels over
// the page. A native <details> stays open until its summary is clicked again,
// so an open panel would keep covering the player. This closes an open panel
// on Escape (while focus is inside it, returning focus to its summary) and on
// a click outside it. A click, not a pointerdown: a touch scroll starts with a
// pointerdown but never clicks, and must leave the panel open. The shared `name` attribute already keeps only one open.
// Without JS the panels still open and close from their summaries.

const SELECTOR = "details.editor-pop[open]";

export function armHeaderPopovers(doc: Document): void {
  doc.addEventListener("keydown", (event) => {
    if (event.key !== "Escape" || event.defaultPrevented) return;
    const target = event.target instanceof Element ? event.target : null;
    const open = target?.closest<HTMLDetailsElement>(SELECTOR);
    if (!open) return;
    event.preventDefault();
    open.open = false;
    open.querySelector<HTMLElement>(":scope > summary")?.focus();
  });
  // Capture phase: controls that stop their click from bubbling (the
  // transcript's speaker buttons) still count as a click outside.
  doc.addEventListener(
    "click",
    (event) => {
      const target = event.target instanceof Node ? event.target : null;
      for (const open of doc.querySelectorAll<HTMLDetailsElement>(SELECTOR)) {
        if (target && open.contains(target)) continue;
        open.open = false;
      }
    },
    true,
  );
}
