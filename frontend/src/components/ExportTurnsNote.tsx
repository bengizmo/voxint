import { formatTime } from "../lib/format";
import type { ExportTurn } from "./TranscriptPlayer";

// Says, in one line, that the downloads give a line the word-level speaker
// turns divide to more than one voice (#742, #872): every format splits it the
// same way, so the note names each voice and where the next one takes over.
// `advice` adds how to change that, for the edit panel where the reviewer acts.
export function ExportTurnsNote({
  turns,
  advice = false,
}: {
  turns: ExportTurn[] | null | undefined;
  advice?: boolean;
}) {
  if (!turns || turns.length < 2) return null;
  return (
    <span className="tp-export-turns" role="note">
      {"Transcript downloads split this line: "}
      {turns.map((turn, i) => (
        <span key={`${turn.start}:${i}`}>
          {i > 0 ? ", then " : ""}
          <strong>{turn.speaker}</strong>
          {i > 0 ? ` from “${turn.text.split(/\s+/)[0]}” (${formatTime(turn.start, { decimals: 1 })})` : ""}
        </span>
      ))}
      {"."}
      {advice ? " Translations and highlights keep it whole. To keep it whole everywhere, assign a speaker to just this segment; to move the change, split the line." : ""}
    </span>
  );
}
