import { useEffect, useState } from "react";

// Where the editor's .me-layout stacks into one column and the speaker rail
// comes before the transcript while a voice needs naming (base.html;
// tests/unit/test_phone_layouts.py pins the pair, #880).
export const STACKED_EDITOR_QUERY = "(max-width: 48rem)";

export function isStackedEditor(): boolean {
  return window.matchMedia?.(STACKED_EDITOR_QUERY).matches ?? false;
}

/** isStackedEditor, kept current as the window is resized or turned (#893). */
export function useStackedEditor(): boolean {
  const [stacked, setStacked] = useState(isStackedEditor);
  useEffect(() => {
    const query = window.matchMedia?.(STACKED_EDITOR_QUERY);
    if (!query) return;
    const update = () => setStacked(query.matches);
    update();
    query.addEventListener?.("change", update);
    return () => query.removeEventListener?.("change", update);
  }, []);
  return stacked;
}
