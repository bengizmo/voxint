// Where the editor's .me-layout stacks into one column and the speaker rail
// comes before the transcript while a voice needs naming (base.html;
// tests/unit/test_phone_layouts.py pins the pair, #880).
export const STACKED_EDITOR_QUERY = "(max-width: 48rem)";

export function isStackedEditor(): boolean {
  return window.matchMedia?.(STACKED_EDITOR_QUERY).matches ?? false;
}
