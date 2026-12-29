import { formatTime } from "../lib/format";
import type { ExportTurn } from "./TranscriptPlayer";

// Says, in one line, which voices the downloads give a line to when the
// word-level speaker turns divide it (#742, #872): every format splits it the
// same way, so the note names each voice and where the next one takes over. A
// split piece with no speaker chosen follows who spoke its own words (#901), so
// it can carry a note with a single voice: the one its words belong to.
// `advice` adds how to change that, for the edit panel where the reviewer acts;
// `piece` marks a split piece: it may carry one voice, and its advice says to
// choose the piece's own speaker.
export function ExportTurnsNote({
  turns,
  advice = false,
  piece = false,
}: {
  turns: ExportTurn[] | null | undefined;
  advice?: boolean;
  piece?: boolean;
}) {
  // Only a split piece can go to a single voice other than its line's.
  if (!turns || turns.length === 0 || (turns.length === 1 && !piece)) return null;
  if (turns.length === 1) {
    return (
      <span className="tp-export-turns" role="note">
        {"Transcript downloads give this piece to "}
        <strong>{turns[0].speaker}</strong>
        {", who spoke its words."}
        {advice ? " To give it to someone else, choose a speaker for this piece." : ""}
      </span>
    );
  }
  return (
    <span className="tp-export-turns" role="note">
      {piece ? "Transcript downloads split this piece: " : "Transcript downloads split this line: "}
      {turns.map((turn, i) => (
        <span key={`${turn.start}:${i}`}>
          {i > 0 ? ", then " : ""}
          <strong>{turn.speaker}</strong>
          {i > 0 ? ` from “${turn.text.split(/\s+/)[0]}” (${formatTime(turn.start, { decimals: 1 })})` : ""}
        </span>
      ))}
      {"."}
      {advice
        ? piece
          ? " Translations and highlights keep it whole. To keep it whole everywhere, choose a speaker for this piece."
          : " Translations and highlights keep it whole. To keep it whole everywhere, assign a speaker to just this line; to move the change, split the line."
        : ""}
    </span>
  );
}
