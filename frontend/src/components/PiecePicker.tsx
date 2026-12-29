import { useEffect, useRef, useState } from "react";

import { unnamedVoiceLabel, unnamedVoiceName, type SpeakerGroup } from "../lib/speaker-groups";
import { NameVoiceForm } from "./NameVoiceForm";
import { SpeakerCombobox, type Speaker } from "./SpeakerCombobox";
import type { ExportTurn, Segment } from "./TranscriptPlayer";

interface PiecePickerProps {
  seg: Segment;
  // The piece's note turns as the editor's downloads give them (Omit marks
  // applied), so the picker names the same voices as the note. Absent: the
  // piece's own `exportTurns`.
  exportTurns?: ExportTurn[] | null;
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

const AUTOMATIC = "Automatic, from who spoke each word";

/**
 * What a piece with no speaker of its own goes to, in plain words. Under a
 * whole-line ruling it follows that ruling. Without one it follows who spoke
 * each of its words (#901), so the picker says so and names the voices the
 * downloads currently give it, which a later change to those voices moves.
 */
export function pieceDefault(
  seg: Pick<Segment, "segmentSpeakerId" | "lineSpeaker" | "speaker" | "exportTurns">,
  turns: ExportTurn[] | null | undefined = seg.exportTurns,
): string {
  if (seg.segmentSpeakerId) return `Same as the line: ${seg.lineSpeaker?.trim() || seg.speaker}`;
  const names: string[] = [];
  for (const turn of turns ?? []) {
    if (!names.includes(turn.speaker)) names.push(turn.speaker);
  }
  if (names.length === 0) names.push(seg.speaker);
  const listed =
    names.length === 1 ? names[0] : `${names.slice(0, -1).join(", ")} and ${names[names.length - 1]}`;
  return `${AUTOMATIC}: ${listed}`;
}

/**
 * The speaker picker on one piece of a split line (issue #59 slice 3). A
 * piece can only go to a roster speaker, so choosing one of this recording's
 * unnamed voices asks for its name first, inline (#872).
 */
export function PiecePicker({ seg, exportTurns, speakers, groups, busy, onReassign, onNameVoice }: PiecePickerProps) {
  const [naming, setNaming] = useState<{ label: string; voice: string } | null>(null);
  const wrapRef = useRef<HTMLSpanElement>(null);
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

  // Named or ruled meanwhile: the voice is no longer a choice (review M1).
  // Not while this box's own submit is out, which names the voice before it
  // gives the piece and then closes the box itself (delta D1).
  const [submitting, setSubmitting] = useState(false);
  useEffect(() => {
    if (submitting) return;
    if (
      naming &&
      !groups?.some((g) => g.speakers.some((s) => s.id === `voice:${naming.label}` && !s.unavailable))
    ) {
      refocusPickerRef.current = true;
      setNaming(null);
    }
  }, [naming, groups, submitting]);

  const choose = (id: string) => {
    const label = unnamedVoiceLabel(id);
    if (label == null) {
      onReassign(seg, id);
      return;
    }
    setNaming({ label, voice: unnamedVoiceName(groups, id) });
  };

  if (naming && onNameVoice) {
    return (
      <NameVoiceForm
        inputId={`piece-name-${seg.sourceSegmentId ?? "line"}-${seg.wordStart ?? 0}`}
        className="tp-piece-name"
        label={`Name ${naming.voice} to give it this piece`}
        submitLabel="Name and give this piece"
        busy={busy}
        onSubmit={async (name) => {
          setSubmitting(true);
          try {
            const named = await onNameVoice(seg, naming.label, name);
            if (named) close();
            return named;
          } finally {
            setSubmitting(false);
          }
        }}
        onCancel={close}
      />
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
        placeholder={pieceDefault(seg, exportTurns === undefined ? seg.exportTurns : exportTurns)}
        inheritLabel={seg.segmentSpeakerId ? "Follow the line's speaker" : AUTOMATIC}
        disabled={busy}
        onSelect={choose}
        onInherit={() => onReassign(seg, null)}
      />
    </span>
  );
}
