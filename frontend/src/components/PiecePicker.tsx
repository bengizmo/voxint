import { useEffect, useRef, useState, type FormEvent } from "react";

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
  const wrapRef = useRef<HTMLSpanElement>(null);
  const inputRef = useRef<HTMLInputElement>(null);
  // Set when the name box closes, so focus goes back to the picker instead of
  // dropping to the page (review M3).
  const refocusPickerRef = useRef(false);
  const close = () => {
    refocusPickerRef.current = true;
    setNaming(null);
  };
  useEffect(() => {
    if (naming == null && refocusPickerRef.current) {
      refocusPickerRef.current = false;
      wrapRef.current?.querySelector<HTMLButtonElement>("button")?.focus();
    }
  }, [naming]);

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
    let named = false;
    try {
      named = await onNameVoice(seg, naming.label, trimmed);
      if (named) close();
    } finally {
      setSending(false);
      if (!named) inputRef.current?.focus();
    }
  };

  if (naming && onNameVoice) {
    const inputId = `piece-name-${seg.sourceSegmentId ?? "line"}-${seg.wordStart ?? 0}`;
    return (
      <form className="tp-piece-name" onSubmit={(event) => void submit(event)} aria-busy={sending}>
        <label htmlFor={inputId}>Name {naming.voice} to give it this piece</label>{" "}
        <input
          id={inputId}
          type="text"
          className="text-sm"
          ref={inputRef}
          value={name}
          autoFocus
          autoComplete="off"
          // Read-only, never disabled, while a write runs: a disabled box
          // loses focus, and Escape would then reach the editor's keys.
          readOnly={sending || busy}
          onChange={(event) => setName(event.target.value)}
          onKeyDown={(event) => {
            event.stopPropagation();
            if (event.key === "Escape") {
              event.preventDefault();
              // A name being saved still lands; closing now would hide it.
              if (!sending) close();
            }
          }}
        />{" "}
        <button type="submit" className="text-sm" disabled={sending || busy || !name.trim()}>
          Name and give this piece
        </button>{" "}
        <button type="button" className="text-sm secondary" onClick={close} disabled={sending}>
          Cancel
        </button>
      </form>
    );
  }
  return (
    <span ref={wrapRef}>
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
    </span>
  );
}
