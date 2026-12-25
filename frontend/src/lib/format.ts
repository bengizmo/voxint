export function formatTime(
  seconds: number,
  opts?: { long?: boolean; decimals?: number },
): string {
  if (!Number.isFinite(seconds) || seconds < 0) return "—";

  const d = opts?.decimals;
  const total = Math.floor(seconds);
  const hours = Math.floor(total / 3600);
  const minutes = Math.floor((total % 3600) / 60);
  const secs = total % 60;

  const secStr =
    d != null && d > 0
      ? (seconds % 60).toFixed(d).padStart(d + 3, "0")
      : String(secs).padStart(2, "0");

  if (opts?.long || hours > 0) {
    return `${hours}:${String(minutes).padStart(2, "0")}:${secStr}`;
  }
  return `${minutes}:${secStr}`;
}

// A total amount of audio as [value, unit] for stat tiles. Mirrors the
// server's total_duration_parts: seconds below a minute, whole minutes below
// an hour, then hours (one decimal under ten), so a short corpus never reads
// "0 hours". Nothing at all reads "0 min".
export function totalDurationParts(seconds: number): [string, string] {
  if (!Number.isFinite(seconds) || seconds <= 0) return ["0", "min"];
  if (seconds < 60) return [String(Math.max(1, Math.floor(seconds))), "s"];
  if (seconds < 3600) return [String(Math.floor(seconds / 60)), "min"];
  const hours = seconds / 3600;
  const value =
    hours < 10
      ? hours.toFixed(1).replace(/\.0$/, "")
      : Math.round(hours).toLocaleString("en-US");
  return [value, value === "1" ? "hour" : "hours"];
}

// "1 turn" / "2 turns": a count with its noun, plural unless exactly one.
export function countNoun(count: number, singular: string, plural = `${singular}s`): string {
  return `${count} ${count === 1 ? singular : plural}`;
}

// The audio-length tile: the value with its unit spelled out as the label
// ("11" / "seconds"), since a bare "s" or "min" under a number is cryptic.
const TILE_UNIT_WORDS: Record<string, [string, string]> = {
  s: ["second", "seconds"],
  min: ["minute", "minutes"],
};

export function audioTileParts(seconds: number): [string, string] {
  const [value, unit] = totalDurationParts(seconds);
  const words = TILE_UNIT_WORDS[unit];
  if (!words) return [value, unit];
  return [value, value === "1" ? words[0] : words[1]];
}
