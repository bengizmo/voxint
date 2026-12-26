import { useEffect, useState } from "react";

const COARSE = "(pointer: coarse)";

function matchesCoarse(): boolean {
  return typeof window !== "undefined" && typeof window.matchMedia === "function"
    ? window.matchMedia(COARSE).matches
    : false;
}

/**
 * True on a touch-first device (`(pointer: coarse)`), where keyboard-shortcut
 * chips only add clutter (audit P5). Follows the media query as it changes.
 */
export function usePointerCoarse(): boolean {
  const [coarse, setCoarse] = useState(matchesCoarse);
  useEffect(() => {
    if (typeof window.matchMedia !== "function") return;
    const query = window.matchMedia(COARSE);
    const update = () => setCoarse(query.matches);
    update();
    query.addEventListener?.("change", update);
    return () => query.removeEventListener?.("change", update);
  }, []);
  return coarse;
}
