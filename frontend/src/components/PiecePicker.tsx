import { useState, type FormEvent } from "react";

import { unnamedVoiceLabel, type SpeakerGroup } from "../lib/speaker-groups";
import { SpeakerCombobox, type Speaker } from "./SpeakerCombobox";
import type { Segment } from "./TranscriptPlayer";

interface PiecePickerProps {
  seg: Segment;
  // The active roster, for the picker's lookups.
  speakers: readonly Speaker[];
  // The choices under headings; may hold this recording's unnamed voices.
  groups?: readonly SpeakerGroup<Speaker>[];
  busy: boolean;
  onReassign: (seg: Segment, speakerId: string | null) => void;
  // Name an unnamed voice, then give it this piece (#872). True when both
  // steps were made; false leaves the name box open with the editor's error.
  onNameVoice?: (seg: Segment, label: string, name: string) => Promise<boolean>;
}

/**
 * The speaker picker on one piece of a split line (issue #59 slice 3). A
 * piece can only go to a roster speaker, so choosing one of this recording's
 * unnamed voices asks for its name first, inline (#872).
 */
export function PiecePicker({ seg, speakers, groups, busy, onReassign, onNameVoice }: PiecePickerProps) {
  const [naming, setNaming] = useState<{ label: string; voice: string } | null>(null);
  const [name, setName] = useState("");
  const [sending, setSending] = useState(false);

  const choose = (id: string) => {
    const label = unnamedVoiceLabel(id);
    if (label == null) {
      onReassign(seg, id);
      return;
    }
    const shown = groups?.flatMap((group) => group.speakers).find((s) => s.id === id)?.displayName;
    setNaming({ label, voice: (shown ?? label).replace(/ \(no name yet\)$/, "") });
    setName("");
  };

  const submit = async (event: FormEvent) => {
    event.preventDefault();
    const trimmed = name.trim();
    if (!naming || !onNameVoice || !trimmed || sending) return;
    setSending(true);
    try {
      if (await onNameVoice(seg, naming.label, trimmed)) setNaming(null);
    } finally {
      setSending(false);
    }
  };

  if (naming && onNameVoice) {
    const inputId = `piece-name-${seg.sourceSegmentId ?? "line"}-${seg.wordStart ?? 0}`;
    return (
      <form className="tp-piece-name" onSubmit={(event) => void submit(event)}>
        <label htmlFor={inputId}>Name {naming.voice} to give it this piece</label>{" "}
        <input
          id={inputId}
          type="text"
          className="text-sm"
          value={name}
          autoFocus
          autoComplete="off"
          disabled={sending || busy}
          onChange={(event) => setName(event.target.value)}
          onKeyDown={(event) => {
            event.stopPropagation();
            if (event.key === "Escape") setNaming(null);
          }}
        />{" "}
        <button type="submit" className="text-sm" disabled={sending || busy || !name.trim()}>
          Name and give this piece
        </button>{" "}
        <button type="button" className="text-sm secondary" onClick={() => setNaming(null)}>
          Cancel
        </button>
      </form>
    );
  }
  return (
    <SpeakerCombobox
      speakers={speakers}
      groups={groups}
      mode="controlled"
      value={seg.wordRangeSpeakerId ?? ""}
      label={`Speaker for "${seg.text}"`}
      placeholder={`Same as the line: ${seg.lineSpeaker?.trim() || seg.speaker}`}
      inheritLabel="Follow the line's speaker"
      disabled={busy}
      onSelect={choose}
      onInherit={() => onReassign(seg, null)}
    />
  );
}
