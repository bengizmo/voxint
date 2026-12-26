import { formatTime } from "../lib/format";
import type { ExportTurn } from "./TranscriptPlayer";

// Says what an export prints for a line the word-level speaker turns split
// (issue #742), so a reviewer is not surprised by a mid-line speaker change.
export function ExportTurnsNote({ turns }: { turns: ExportTurn[] | null | undefined }) {
  if (!turns || turns.length < 2) return null;
  return (
    <span className="tp-export-turns" role="note">
      {"The Markdown export and the reading view split this line by speaker: "}
      {turns.map((turn, i) => (
        <span key={`${turn.start}:${i}`}>
          {i > 0 ? ", then " : ""}
          <strong>{turn.speaker}</strong>
          {` (${formatTime(turn.start, { decimals: 1 })}) “${turn.text}”`}
        </span>
      ))}
      {/* The quoted words carry their own end punctuation. */}
      {" To keep it whole, assign a speaker to just this segment; to move the change, split the line."}
    </span>
  );
}
