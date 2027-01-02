import {
  speakerDoubtTitle, uncertainWords, wordMarkStyle,
  type SpeakerDoubt, type WordMarkUnit, type WordMarkEmission, type StaleWordMark,
} from "../lib/word-marks";
import { formatTime } from "../lib/format";
import {
  forwardRef,
  memo,
  useCallback,
  useEffect,
  useImperativeHandle,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  type ReactNode,
} from "react";

import {
  cancelActiveTurn,
  getStoredRate,
  playTurn,
  setStoredRate,
  type PlaybackCapability,
} from "../lib/playback";
import { fetchPeaks, type PeaksPayload, type TimeRange, type Turn } from "../lib/peaks";
import { type AnnotationLineSpan } from "../lib/annotations";
import { PiecePicker } from "./PiecePicker";
import type { Speaker } from "./SpeakerCombobox";
import type { SpeakerGroup } from "../lib/speaker-groups";
import { ExportTurnsNote } from "./ExportTurnsNote";
import { resolveJumpIndex } from "../lib/jump";
import {
  missedSpeechMarks,
  type MissedSpeechMark,
  type MissedSpeechWindow,
} from "../lib/missed-speech";
import { AudioTransport, CapabilityBanner, SpeedControl } from "./PlaybackControls";
import { WaveformStrip } from "./WaveformStrip";
import { useProgressiveRender } from "../lib/progressive-render";

// Deterministic domain-pack correction provenance (issue #83). Mirrors the
// server's `resolve_segment_provenance` shapes EXACTLY — the keys are pinned by
// tests/contracts/test_correction_provenance_contract.py, so a drift here rots the
// console silently. One shown entry = one rule that materially fired on this
// segment: `pack`/`match`/`replace` are the resolved rule identity (null when the
// fired id is absent from the run's frozen snapshot — the entry stays VISIBLE as
// "unresolved rule <id>", never dropped); `span` addresses the persisted enhanced
// text in its `inputBase` coordinate space, NOT the operator-effective text.
export interface CorrectionEntry {
  id: string;
  from: string;
  to: string;
  span: [number, number] | null;
  pack: string | null;
  match: string | null;
  replace: string | null;
  resolved: boolean;
}

// The per-segment `corrections` field: null when no rule materially fired (or on a
// split child), an honest "unavailable" state when the row was recorded by a
// different corrector version than this console reads, else the shown provenance.
export type SegmentCorrections =
  | { status: "shown"; version: number; inputBase: string; entries: CorrectionEntry[] }
  | { status: "unavailable"; reason: string; recordedVersion: number | null };

export interface Segment {
  start: number;
  end: number;
  speaker: string;
  text: string;
  // Raw diarization label (issue #50): the primary, non-color identity cue,
  // shared with the JS-off fallback and the workbench card. May be null.
  label: string | null;
  // Curated palette index [0, PALETTE_SIZE) or null (label outside the run's
  // canonical universe). Drives the `spk-N` class → the same CSS accent the
  // server-rendered fallback uses, so island and fallback color identically.
  paletteIndex: number | null;
  // ASR confidence (exp(avg_logprob), a transformed likelihood — NOT a
  // calibrated probability). null when unknown; never flagged when null.
  confidence: number | null;
  // Per-segment review state (issues #53/#58). segmentId is the write target for
  // verify/correct; null for a synthetic/blank line that is never a review
  // target. verified drives the verify-and-advance loop; corrected keys the
  // "edited" badge. Both default false on an un-reviewed segment.
  segmentId: string | null;
  verified: boolean;
  corrected: boolean;
  // Split provenance (issue #59). sourceSegmentId is the IMMUTABLE PARENT id —
  // the verify/correct/split write target — identical to segmentId for an
  // unsplit line and SHARED across a split parent's derived child lines.
  // reviewTarget is true on exactly one line per parent (the N-of-M queue
  // entry), so the loop counts one target per parent, never per child.
  sourceSegmentId: string | null;
  reviewTarget: boolean;
  // Word-range coordinates of a split child (issue #59 slice 3): the exact
  // half-open [wordStart, wordEnd) this line covers within its parent. Set only
  // on a split parent's derived children — the coordinates the per-child reassign
  // picker posts to /relabel to scope a ruling to this child alone. Both null on
  // unsplit lines and synthetic/blank lines (no partitionable range).
  wordStart: number | null;
  wordEnd: number | null;
  // The child's OWN active word-range override speaker id (issue #59 slice 3), or
  // null when the child merely inherits the segment's whole-segment/label speaker.
  // The reassign picker binds to this, so the control shows a
  // child-scoped assignment only when one truly exists (never an inherited speaker
  // mislabeled as a child ruling), and "inherit" is selected exactly when null.
  wordRangeSpeakerId: string | null;
  // The line's whole-segment override speaker id, or null when the line
  // follows its label (#846). The editor maps a line to a speaker by this id,
  // never by the shown name, which can carry "(saved voice)". Absent only in
  // payloads older than the field; those fall back to the shown name.
  segmentSpeakerId?: string | null;
  // Deterministic domain-pack correction provenance (issue #83): which pack + rule
  // produced each edit on this segment, or an honest "unavailable" state; null when
  // no rule materially fired (keyed off the persisted trace, never a text diff) or
  // on a split child (spans are parent-scoped, never a child slice).
  corrections: SegmentCorrections | null;
  // Projected speaker turns (issue #742): each speaker's share of this line
  // when the export's word-level turns give it to other voices; null or absent
  // otherwise. A whole line carries it for two or more voices. A split piece
  // with no speaker ruling (its own or the line's) follows who spoke its words
  // (#901), so it carries it for any voice other than the line's, even one.
  // Read-only.
  exportTurns?: ExportTurn[] | null;
  // On a split piece (issue #833): the name of the line's speaker (the
  // whole-line ruling's, else the line's own voice), and the line's revision a
  // join sends back. Null or absent on a whole line.
  lineSpeaker?: string | null;
  splitRevision?: string | null;
  // The line's pieces token (slice 3): set wherever splitRevision is. The
  // line's verify and its joins send it back, so a part another tab changed
  // since is refused. Each write's answer carries a fresh one.
  piecesToken?: string | null;
  // A split piece's own verified mark (slice 3). On the line's first piece
  // (its review target) `verified` says whether every piece is verified.
  pieceVerified?: boolean | null;
  // A split piece's row revision (slice 3; 0 with no row), which its own
  // text and verify routes send back. Null or absent on a whole line.
  pieceRevision?: number | null;
}

export interface ExportTurn {
  speaker: string;
  text: string;
  start: number;
}


// Paint a line's text with its annotation highlights (issue #86). A sweep over the
// spans' boundaries emits a <mark class="hl-N"> for every covered elementary
// interval and a bare string for every gap, so the concatenation is byte-identical
// to `text` (selection offsets never drift) and overlapping highlights paint the
// LATER color deterministically without ever duplicating a character.
function renderAnnotatedText(
  text: string,
  spans: AnnotationLineSpan[],
  units: WordMarkUnit[] = [],
): ReactNode {
  // Build the code-point array ONCE (astral-safe), then slice pieces from it — the
  // cut offsets are already code-point indices clamped into [0, len] and sorted.
  const codePoints = Array.from(text);
  const len = codePoints.length;
  const cuts = new Set<number>([0, len]);
  for (const s of [...spans, ...units.map((u) => ({ start: u.from, end: u.to }))]) {
    cuts.add(Math.max(0, Math.min(s.start, len)));
    cuts.add(Math.max(0, Math.min(s.end, len)));
  }
  const points = [...cuts].sort((a, b) => a - b);
  const pieces: ReactNode[] = [];
  for (let k = 0; k + 1 < points.length; k += 1) {
    const a = points[k];
    const b = points[k + 1];
    if (a === b) continue;
    const piece = codePoints.slice(a, b).join("");
    // The last span covering this interval wins, so a highlight added later paints
    // over an earlier one rather than the two fighting for the same characters.
    let color: number | null = null;
    for (const s of spans) {
      if (s.start <= a && s.end >= b) color = s.colorIndex;
    }
    const unit = units.find((u) => u.from <= a && u.to >= b);
    const style = unit && wordMarkStyle(unit);
    const doubt = unit?.speakerDoubt;
    const content = color === null ? piece : <mark key={k} className={`hl-${color}`}>{piece}</mark>;
    const marked = style
      ? <span key={k} className={style.className} title={style.title}>{content}</span>
      : content;
    // Speaker doubt is its own channel (a dotted border), so it never fights a
    // clean-up mark's underline or strike-through on the same word.
    pieces.push(doubt
      ? <span key={`d${k}`} className="sd-doubt" data-speaker-doubt={doubt} title={speakerDoubtTitle(doubt)}>{marked}</span>
      : marked);
  }
  return pieces;
}

// The cursor line's uncertain words in plain text (slice 8), so the reason is
// reachable without hovering: by keyboard, touch and screen reader alike.
function SpeakerDoubtNote({ words }: { words: { word: string; doubt: SpeakerDoubt }[] }) {
  if (words.length === 0) return null;
  // Every word is listed: the note is the only place keyboard, touch and
  // screen-reader users can read each reason.
  return (
    <span className="tp-speaker-doubt" role="note">
      {words.length === 1 ? "Speaker unclear for one word: " : `Speaker unclear for ${words.length} words: `}
      {words.map(({ word, doubt }, i) => (
        <span key={i}>{i > 0 ? "; " : ""}“{word}”, {speakerDoubtTitle(doubt).replace("Speaker unclear: ", "")}</span>
      ))}.
    </span>
  );
}

// Units use code-point offsets into the shown text, including punctuation and
// gaps. Native Tab order remains intact; arrows move only between unit buttons.
function CleanupText({ text, spans, units, onFocusUnit }: {
  text: string;
  spans: AnnotationLineSpan[];
  units: WordMarkUnit[];
  onFocusUnit?: (unit: WordMarkUnit) => void;
}) {
  const root = useRef<HTMLSpanElement>(null);
  const points = Array.from(text);
  const pieces: ReactNode[] = [];
  let offset = 0;
  for (const unit of units) {
    pieces.push(renderAnnotatedText(points.slice(offset, unit.from).join(""),
      spans.map((s) => ({ ...s, start: s.start - offset, end: s.end - offset }))));
    const style = wordMarkStyle(unit);
    const doubt = unit.speakerDoubt ? speakerDoubtTitle(unit.speakerDoubt) : null;
    const title = [style?.title, doubt].filter(Boolean).join("; ") || undefined;
    pieces.push(<button key={unit.start} type="button" data-word-unit={unit.start}
      data-speaker-doubt={unit.speakerDoubt ?? undefined}
      className={`tp-cleanup-word ${style?.className ?? ""}${doubt ? " sd-doubt" : ""}`} title={title}
      aria-label={`${points.slice(unit.from, unit.to).join("")}${title ? `: ${title}` : ""}`}
      onFocus={() => onFocusUnit?.(unit)}
      onClick={(event) => { event.stopPropagation(); event.currentTarget.focus(); }}
      onKeyDown={(event) => {
        if (event.key !== "ArrowLeft" && event.key !== "ArrowRight") return;
        event.preventDefault();
        const buttons = Array.from(root.current?.querySelectorAll<HTMLButtonElement>("button") ?? []);
        const index = buttons.indexOf(event.currentTarget);
        buttons[Math.max(0, Math.min(buttons.length - 1, index + (event.key === "ArrowRight" ? 1 : -1)))]?.focus();
      }}>
      {renderAnnotatedText(points.slice(unit.from, unit.to).join(""),
        spans.map((s) => ({ ...s, start: s.start - unit.from, end: s.end - unit.from })))}
    </button>);
    offset = unit.to;
  }
  pieces.push(renderAnnotatedText(points.slice(offset).join(""),
    spans.map((s) => ({ ...s, start: s.start - offset, end: s.end - offset }))));
  return <span ref={root}>{pieces}</span>;
}

// One word token of a segment (issue #59), from the lazy `/words` endpoint. The
// server names the string field `word`; timings are seconds into the media.
export interface SplitWord {
  start: number;
  end: number;
  word: string;
}

// The focused segment's split affordance (issue #59): the line index whose words
// render as clickable split points, the parent id every cut writes to, and the
// word tokens. Present only while split mode is engaged on an unsplit, splittable
// segment; null otherwise (ordinary text rendering).
export interface SplitFocus {
  segmentIndex: number;
  sourceSegmentId: string;
  words: SplitWord[];
  // The word to cut before so another voice gets its own line (audit B3): the
  // rail's "Split this line" marks it. Absent or null: no suggestion.
  suggestedIndex?: number | null;
}

export interface TranscriptPlayerProps {
  // Fired when the shared media element starts playing, by any path (transport,
  // a line, a preview). The editor uses it to stop a voice sample playing on
  // its own element (issue #714). Absent on the read-only page: no listener.
  onMainPlay?: () => void;
  runId: string;
  mediaUrl: string;
  segments: Segment[];
  capability: PlaybackCapability;
  // Triage cutoff (issue #53): a segment with confidence < this is flagged
  // "uncertain". Same server setting the JS-off fallback compares against, so
  // the island and fallback flag identically.
  lowConfidenceThreshold: number;
  // Optional selection callback (issue #53): fired with the segment index when a
  // line (or its ▶) is activated, so a driver like ReviewStepper can move its
  // edit cursor to the line the operator clicked — a correction then lands on the
  // segment being played, never the one under a stale cursor. Absent on the
  // read-only transcript page, which stays byte-identical (play only).
  // Returning false means the cursor stayed (an unsaved edit, issue #732): the
  // line still plays, but a region click neither scrolls the list to it nor
  // follows its playback, so the strip stays under the pointer for a repeat.
  onSegmentSelect?: (index: number) => boolean | void;
  onSpeakerClick?: (segmentIndex: number, anchorRect: DOMRect) => void;
  popoverSegmentIndex?: number | null;
  highlightLabels?: ReadonlySet<string>;
  labelResolutions?: ReadonlyMap<
    string,
    { speakerId: string | null; resolved: boolean; segmentCount: number }
  >;
  // Waveform strip (issue #57). peaksUrl is server-owned truth: null/absent ⇒
  // no fetch, no strip, rendered output unchanged. turns are the diarization
  // regions the strip paints (an honest who-spoke-when map — see peaks.ts).
  peaksUrl?: string | null;
  turns?: Turn[];
  // Review-cursor position for the strip's underline marker (ReviewStepper's
  // `cursor`). Absent on the read-only surface.
  cursorIndex?: number;
  // Split mode (issue #59). When set, the focused segment's words render as
  // clickable split points instead of its text; a click cuts "before" that word.
  // Null/absent ⇒ ordinary text rendering (the read-only surface and every
  // non-split-mode render pass nothing). onSplitAt raises the chosen cut to the
  // driver (ReviewStepper), which POSTs it — the player never touches the DB.
  splitFocus?: SplitFocus | null;
  onSplitAt?: (sourceSegmentId: string, wordIndex: number) => void;
  // Per-child reassign (issue #59 slice 3). Present only on the claim-gated review
  // surface. When onReassign is set, a split parent's derived child lines (those
  // carrying wordStart/wordEnd — the ONLY lines the backend ranges) render a
  // speaker picker: choosing a roster speaker assigns just that child's word
  // range, choosing "inherit" resets it to follow the label. The player raises the
  // choice; ReviewStepper POSTs /relabel — the player never touches the DB.
  // reassignSpeakers is the ACTIVE roster; reassignBusy disables the picker while a
  // write is in flight. Absent on the read-only surface (no picker rendered).
  reassignSpeakers?: { id: string; displayName: string; placeholder?: boolean }[];
  // The picker's choices under headings (audit P3); absent lists the roster.
  reassignGroups?: readonly SpeakerGroup<Speaker>[];
  onReassign?: (seg: Segment, speakerId: string | null) => void;
  // Name one of this recording's unnamed voices, then give it the piece
  // (#872). The picker lists those voices when reassignGroups carries them.
  onNameVoiceForPiece?: (seg: Segment, label: string, name: string) => Promise<boolean>;
  reassignBusy?: boolean;
  // Operator annotation layer (issue #86). annotationSpans maps a line index to the
  // resolved highlight ranges painted on it; staleLocators is the set of line
  // indices carrying a stale annotation's approximate locator chip (which gets no
  // marks, since its text has moved). onTextSelect fires on mouseup so a driver
  // (ReviewStepper) can read the current selection and offer the annotate toolbar.
  // All absent on the read-only transcript surface, which stays byte-identical.
  wordMarks?: Map<number, WordMarkEmission>;
  cleanupIndex?: number | null;
  // A deliberate entry/cursor focus request, independent of payload mounts.
  cleanupFocusKey?: string | null;
  onFocusUnit?: (unit: WordMarkUnit) => void;
  staleWordMarks?: Map<number, StaleWordMark[]>;
  // Per-line split notes that replace each segment's own (the editor's,
  // which follow its marks-applied downloads, #872).
  exportTurnsByLine?: Map<number, ExportTurn[] | null | undefined>;
  onClearStaleMark?: (mark: StaleWordMark) => void;
  wordMarksBusy?: boolean;
  annotationSpans?: Map<number, AnnotationLineSpan[]>;
  staleLocators?: Set<number>;
  onTextSelect?: () => void;
  // Interleaved translation (issue #133): present ONLY when the server resolved
  // a FRESH generation for the selected language — staleness is decided
  // server-side (the run-level source hash is the one freshness authority), so
  // the island never renders translated lines against a changed transcript.
  // `lines` is by line order, same length as `segments`; an empty string adds
  // no row. Absent on the review surface (editing stays source-language only)
  // and whenever no translation is selected.
  translation?: {
    language: string;
    label: string;
    lines: string[];
  } | null;
  // Deep-link jump target (issue #121): a media-time in seconds a Meaning search
  // result carries in ?t=. On mount the matching line is scrolled into view and
  // briefly flashed, so the eye lands on the passage. No audio seek (a jump is a
  // reading act). null/undefined ⇒ no jump — the review surface and a plain
  // transcript open pass nothing, so both stay byte-identical. The read-only
  // island entry resolves it from location.search; the resolution + parse are
  // pure (lib/jump.ts) and unit-tested there.
  jumpToSeconds?: number | null;
  // "Possible missed speech" (issue #837): the parts of the recording the
  // whisper service flagged on a vocabulary run (original timeline). A line
  // that overlaps one gets a note with a "Listen from" button that plays the
  // flagged part from ITS start, which can be well before the line's own start
  // (the skipped speech is usually what precedes it). Absent or empty: nothing
  // is marked, so runs without the check render unchanged.
  missedSpeechWindows?: MissedSpeechWindow[];
}

// Imperative handle (issue #53): the ONLY navigation affordance the pure player
// exposes. Its two drivers command playback of one segment through this — the
// same code path as clicking a line — so highlight and follow-scroll come free:
// the review verify-and-advance loop (ReviewStepper), and, since issue #87's
// read-only-transcript outline, ReadOnlyTranscript's OutlinePanel jump. Both
// wrappers attach the ref unconditionally; a transcript with no outline simply
// never invokes it.
export interface TranscriptPlayerHandle {
  // Pause the media element and drop any turn guard (issue #714): a voice
  // sample on another element is about to play.
  pausePlayback: () => void;
  // Play one stretch of the recording, such as a diarization turn that no
  // line covers (audit B3). A no-op while seeking is not trusted.
  playRange: (start: number, end: number) => void;
  playSegment: (index: number) => void;
  previewSegment: (index: number) => void;
  // Render and scroll one line into view without playing it or moving the
  // cursor (the silent-voice "Split that line" flow, audit B3).
  revealSegment: (index: number) => void;
  focusCursorRow: () => HTMLElement | null;
}

// #837 note copy (maintainer-approved wording).
const MISSED_SPEECH_SENTENCE =
  "An automatic check found less transcript than the detected speech in this " +
  "part of the recording. Listen to check; this may be a false alarm.";

function MissedSpeechJump({
  window: w,
  seek,
  seekDisabledReason,
  onPlayRange,
}: {
  window: MissedSpeechWindow;
  seek: boolean;
  seekDisabledReason: string | undefined;
  onPlayRange: (start: number, end: number) => void;
}) {
  // stopPropagation keeps the click off the line's play-this-line handler.
  return (
    <button
      type="button"
      className="tp-missed-speech-jump"
      disabled={!seek}
      title={seek ? undefined : seekDisabledReason}
      aria-label={`Listen to the flagged part from ${formatTime(w.start)} to ${formatTime(w.end)}`}
      onClick={(e) => {
        e.stopPropagation();
        onPlayRange(w.start, w.end);
      }}
    >
      Listen from {formatTime(w.start)}
    </button>
  );
}

interface TranscriptRowProps {
  highlightLabels?: ReadonlySet<string>;
  onSpeakerClick?: TranscriptPlayerProps["onSpeakerClick"];
  popoverSegmentIndex?: number | null;
  labelResolutions?: TranscriptPlayerProps["labelResolutions"];
  seg: Segment;
  index: number;
  active: boolean;
  isCursor: boolean;
  jumpFlash: boolean;
  seek: boolean;
  seekDisabledReason: string | undefined;
  lowConfidenceThreshold: number;
  missedSpeech: readonly MissedSpeechMark[];
  onPlayRange: (start: number, end: number) => void;
  splitting: SplitFocus | null;
  marks?: WordMarkEmission;
  cleaning: boolean;
  onFocusUnit?: TranscriptPlayerProps["onFocusUnit"];
  staleMarks?: StaleWordMark[];
  exportTurns: ExportTurn[] | null | undefined;
  onClearStaleMark?: TranscriptPlayerProps["onClearStaleMark"];
  wordMarksBusy?: boolean;
  lineSpans: AnnotationLineSpan[] | undefined;
  isStaleLocator: boolean;
  translationLine: string | undefined;
  translationLang: string | undefined;
  reassignSpeakers?: { id: string; displayName: string; placeholder?: boolean }[];
  reassignGroups?: readonly SpeakerGroup<Speaker>[];
  reassignBusy?: boolean;
  activeLineRef: React.RefObject<HTMLParagraphElement | null>;
  cursorLineRef: React.RefObject<HTMLParagraphElement | null>;
  onActivate: (index: number) => void;
  onSplitAt?: (sourceSegmentId: string, wordIndex: number) => void;
  onReassign?: (seg: Segment, speakerId: string | null) => void;
  onNameVoiceForPiece?: TranscriptPlayerProps["onNameVoiceForPiece"];
}

const TranscriptRow = memo(function TranscriptRow({
  highlightLabels,
  onSpeakerClick,
  popoverSegmentIndex,
  labelResolutions,
  seg,
  index,
  active,
  isCursor,
  jumpFlash,
  seek,
  seekDisabledReason,
  lowConfidenceThreshold,
  missedSpeech,
  onPlayRange,
  splitting,
  marks,
  cleaning,
  onFocusUnit,
  staleMarks,
  exportTurns,
  onClearStaleMark,
  wordMarksBusy,
  lineSpans,
  isStaleLocator,
  translationLine,
  translationLang,
  reassignSpeakers,
  reassignGroups,
  reassignBusy,
  activeLineRef,
  cursorLineRef,
  onActivate,
  onSplitAt,
  onReassign,
  onNameVoiceForPiece,
}: TranscriptRowProps) {
  const resolved =
    (seg.label != null && labelResolutions?.get(seg.label)?.resolved) || false;
  // Uncertain is a NON-background cue (a dashed underline + chip): the
  // active line owns the background tint, so the two never collide.
  const uncertain =
    seg.confidence != null && seg.confidence < lowConfidenceThreshold;
  const classes = ["tp-line", "my-1", "text-sm"];
  if (seg.paletteIndex != null) classes.push(`spk-${seg.paletteIndex}`);
  if (uncertain) classes.push("tp-uncertain");
  // Base .tp-line owns padding + radius (issue #92) so the active tint
  // and the hover surface align without per-state padding utilities.
  // No opacity dimming on inactive lines: element opacity compounds
  // into child chips/timecodes and pushed small text below AA (review
  // finding) — the active line's tint + aria-current carry emphasis.
  if (active) classes.push("bg-seg/20");
  // Deep-link jump flash (issue #121): a brief fading highlight on the
  // line a ?t= jump landed on. Cleared by the mount effect's timeout.
  if (jumpFlash) classes.push("tp-jump-flash");
  if (seg.label != null && highlightLabels?.has(seg.label)) classes.push("tp-label-flash");

  return (
    <p
      ref={(el) => {
        if (isCursor) cursorLineRef.current = el;
        if (active) activeLineRef.current = el;
      }}
      data-seg-index={index}
      // Selection anchors for the annotation layer (issue #86): the
      // IMMUTABLE parent id every capture endpoint addresses, plus the
      // split child's word range when this line is one. selection.ts reads
      // these off the line the Range boundary lands in.
      data-seg-id={seg.sourceSegmentId ?? undefined}
      data-word-start={seg.wordStart ?? undefined}
      data-word-end={seg.wordEnd ?? undefined}
      className={classes.join(" ")}
      tabIndex={isCursor ? 0 : -1}
      aria-current={isCursor ? "step" : undefined}
      // Click-the-line-to-seek (issue #49). Only a hint when seeking is
      // disabled — the button carries the accessible affordance.
      onClick={seek ? () => onActivate(index) : undefined}
      style={seek ? { cursor: "pointer" } : undefined}
    >
      <button
        type="button"
        onClick={(e) => {
          e.stopPropagation();
          onActivate(index);
        }}
        disabled={!seek}
        title={seek ? "Play this line" : seekDisabledReason}
        aria-label={`Play line at ${formatTime(seg.start, { decimals: 2 })}`}
        className="mr-2"
      >
        ▶
      </button>
      <span className="opacity-60 tabular-nums mr-2">
        [{formatTime(seg.start, { decimals: 2 })}–{formatTime(seg.end, { decimals: 2 })}]
      </span>
      {(seg.pieceVerified ?? seg.verified) && (
        // A small check, not a chip: verified is the expected end state, so
        // it stays quieter than the amber "uncertain" flag beside it. A
        // piece shows its own mark; `verified` on a line's first piece
        // speaks for the whole line (slice 3).
        <span className="tp-verified-mark" role="img" aria-label="Verified" title="Verified">
          ✓
        </span>
      )}
      {uncertain && (
        <span
          className="tp-uncertain-chip"
          title="The transcriber was not sure of these words. They may still be right."
        >
          uncertain
        </span>
      )}
      {onSpeakerClick ? (
        <>
          <button
            type="button"
            className="tp-speaker-btn"
            data-resolved={resolved}
            aria-haspopup="dialog"
            aria-expanded={popoverSegmentIndex === index}
            onClick={(e) => {
              e.stopPropagation();
              e.currentTarget.focus();
              onSpeakerClick(index, e.currentTarget.getBoundingClientRect());
            }}
          >
            {seg.speaker}:
          </button>{" "}
        </>
      ) : (
        <><strong>{seg.speaker}:</strong>{" "}</>
      )}
      {splitting ? (
        // A cut lands BEFORE the clicked word, so word 0 has no legal cut
        // (its index would be 0, and the backend requires 0 < index < n);
        // it renders inert. stopPropagation keeps the click off the line's
        // seek handler — splitting must not also scrub the audio.
        <span>
          {splitting.words.map((w, wi) => (
            <button
              key={wi}
              type="button"
              disabled={wi === 0}
              onClick={(e) => {
                e.stopPropagation();
                onSplitAt?.(splitting.sourceSegmentId, wi);
              }}
              title={
                wi === 0
                  ? "Cannot split before the first word"
                  : wi === splitting.suggestedIndex
                    ? `Suggested cut: split before "${w.word.trim()}", where the other voice starts or stops`
                    : `Split before "${w.word.trim()}"`
              }
              data-suggested-cut={wi === splitting.suggestedIndex ? "" : undefined}
              className={`tp-split-word px-0.5 rounded hover:bg-splitword/30 disabled:opacity-60 disabled:cursor-default${wi === splitting.suggestedIndex ? " tp-split-suggested" : ""}`}
            >
              {w.word}
            </button>
          ))}
        </span>
      ) : (
        // [data-seg-text] is the stable anchor selection.ts walks to for a
        // code-point offset; the wrapper's text stays byte-identical to
        // seg.text whether or not it carries highlight marks.
        <span data-seg-text>
          {cleaning && marks?.markable
            ? <CleanupText key={`${seg.sourceSegmentId}:${seg.wordStart}`} text={seg.text}
                spans={lineSpans ?? []} units={marks.units} onFocusUnit={onFocusUnit} />
            : renderAnnotatedText(seg.text, lineSpans ?? [],
                marks?.units.filter((unit) => wordMarkStyle(unit) !== null || unit.speakerDoubt))}
        </span>
      )}
      {missedSpeech.length > 0 && (
        // Possible missed speech (issue #837): plain copy, no alarm styling. The
        // full sentence shows on a window's first line only; later lines in the
        // same window get the short marker. Each button plays its flagged part
        // from the part's own start.
        <span className="tp-missed-speech" role="note">
          <span className="tp-missed-speech-chip">Possible missed speech.</span>
          {missedSpeech.some((mark) => mark.first) && <> {MISSED_SPEECH_SENTENCE}</>}
          {missedSpeech.map(({ window: w }) => (
            <MissedSpeechJump
              key={`${w.start}-${w.end}`}
              window={w}
              seek={seek}
              seekDisabledReason={seekDisabledReason}
              onPlayRange={onPlayRange}
            />
          ))}
        </span>
      )}
      {staleMarks?.map((mark) => <span key={`${mark.start}:${mark.end}`} className="wm-stale text-xs" role="note">
        {" A clean-up mark no longer matches this text. "}
        {onClearStaleMark && <button type="button" disabled={wordMarksBusy}
          onClick={(event) => { event.stopPropagation(); onClearStaleMark(mark); }}>Clear</button>}
      </span>)}
      <ExportTurnsNote turns={exportTurns} piece={seg.wordStart != null} />
      {isCursor && marks && <SpeakerDoubtNote words={uncertainWords(seg.text, marks.units)} />}
      {translationLine ? (
        // Interleaved translated line (issue #133): same texts the
        // JS-off fallback renders, so hydration changes nothing.
        <span className="tp-translation" lang={translationLang}>
          {translationLine}
        </span>
      ) : null}
      {isStaleLocator && (
        <span
          className="hl-stale-locator"
          title="A highlight anchored near here is stale; the text it covered has changed. Re-anchor or refresh it from the Highlights panel."
        >
          stale highlight ≈ here
        </span>
      )}
      {onReassign != null &&
        reassignSpeakers != null &&
        seg.wordStart != null &&
        seg.wordEnd != null && (
          // Dim with color, never opacity (#717): opacity makes this span a
          // stacking context, which traps the open list's z-index under the
          // following lines and the sticky segment-actions bar.
          <span
            className="tp-reassign muted ml-2 text-xs"
            onClick={(e) => e.stopPropagation()}
          >
            {" · "}
            <PiecePicker
              seg={seg}
              exportTurns={exportTurns}
              speakers={reassignSpeakers}
              groups={reassignGroups}
              busy={reassignBusy ?? false}
              onReassign={onReassign}
              onNameVoice={onNameVoiceForPiece}
            />
          </span>
        )}
    </p>
  );
});

// A programmatic scrollIntoView emits `scroll` events that must NOT be read as
// the operator taking over. `wheel`/`touchmove`/keyboard scrolling are detected
// by their OWN events (which a programmatic scroll never emits), so they stop
// following immediately and unambiguously. The `scroll` listener is only the
// catch-all for scrollbar drag and momentum, and it alone needs this short guard
// window (ms) — armed ONLY when an auto-scroll actually moves the page — so a
// self-emitted scroll event isn't misread. Time is never the sole discriminator.
const SCROLL_GUARD_MS = 200;

// Keyboard keys that scroll the document. Space is deliberately excluded: it is
// also play/pause on a focused media element, and a genuine Space-scroll still
// produces a `scroll` event the catch-all listener picks up.
const SCROLL_KEYS = new Set([
  "PageUp",
  "PageDown",
  "Home",
  "End",
  "ArrowUp",
  "ArrowDown",
]);

// Audio-synced transcript with per-line playback (issue #49) and follow-along
// highlight + per-speaker colors (issue #50). Custom audio transport plus the segment
// list, highlighting the currently-playing segment via the element's
// `timeupdate` event. Per-line ▶ / click-to-seek play just that ASR line's
// span; both are gated on the fail-closed capability contract (issue #55) and,
// when disabled, an honest banner explains why. Color is SUPPLEMENTAL — the raw
// label badge is the primary, non-color identity cue (accessibility).
export const TranscriptPlayer = forwardRef<
  TranscriptPlayerHandle,
  TranscriptPlayerProps
>(function TranscriptPlayer(
  {
    runId,
    mediaUrl,
    segments,
    capability,
    lowConfidenceThreshold,
    onSegmentSelect,
    onSpeakerClick,
    popoverSegmentIndex,
    labelResolutions,
    highlightLabels,
    peaksUrl,
    turns,
    cursorIndex,
    splitFocus,
    onSplitAt,
    reassignSpeakers,
    reassignGroups,
    onReassign,
    onNameVoiceForPiece,
    reassignBusy,
    wordMarks,
    cleanupIndex,
    cleanupFocusKey,
    onFocusUnit,
    staleWordMarks,
    exportTurnsByLine,
    onClearStaleMark,
    wordMarksBusy,
    annotationSpans,
    staleLocators,
    onTextSelect,
    translation,
    jumpToSeconds,
    onMainPlay,
    missedSpeechWindows,
  },
  ref,
) {
  const audioRef = useRef<HTMLAudioElement>(null);
  useEffect(() => {
    const audio = audioRef.current;
    if (!audio || !onMainPlay) return;
    audio.addEventListener("play", onMainPlay);
    return () => audio.removeEventListener("play", onMainPlay);
  }, [onMainPlay]);
  const listRef = useRef<HTMLDivElement>(null);
  // A voice card's "Split that line" opens split mode with a suggested cut
  // (audit B3). The card's button is far from the line, so focus moves to
  // the suggested word once it shows, once per suggestion (#893). The line
  // is already scrolled into view by revealSegment.
  const suggestedCutKey =
    splitFocus?.suggestedIndex != null ? `${splitFocus.sourceSegmentId}:${splitFocus.suggestedIndex}` : null;
  const focusedCutKeyRef = useRef<string | null>(null);
  useEffect(() => {
    if (suggestedCutKey === null) {
      focusedCutKeyRef.current = null;
      return;
    }
    if (focusedCutKeyRef.current === suggestedCutKey) return;
    focusedCutKeyRef.current = suggestedCutKey;
    const focusWord = () => {
      const word = listRef.current?.querySelector<HTMLElement>("[data-suggested-cut]");
      word?.focus({ preventScroll: true });
      return word != null;
    };
    // A long list may still be drawing the line: try again next frame.
    if (focusWord()) return;
    const frame = requestAnimationFrame(() => {
      focusWord();
    });
    return () => cancelAnimationFrame(frame);
  }, [suggestedCutKey]);
  const [activeIndex, setActiveIndex] = useState<number>(-1);
  const suppressFollowOnceRef = useRef(false);
  const [rate, setRate] = useState<number>(() => getStoredRate());
  // Waveform envelope (issue #57): null until (and unless) the fetch succeeds
  // and validates — the strip is pure enhancement, absent on any failure.
  const [peaks, setPeaks] = useState<PeaksPayload | null>(null);
  // Playhead position, quantized to 0.5s so timeupdate never re-renders more
  // than ~2Hz (at overview scale one strip pixel spans far more than that).
  // Starts at -1 ("never played") so the strip hides the playhead until the
  // first timeupdate — and DOES show it while segment 0 (start = 0s) plays.
  const [playheadTime, setPlayheadTime] = useState<number>(-1);
  // Follow-along: keep the active line in view as playback advances. Starts on;
  // any manual scroll turns it off; the single "Resume following" control turns
  // it back on. No always-on checkbox, no status dot.
  const [waveSelection, setWaveSelection] = useState<TimeRange | null>(null);
  useEffect(() => { setWaveSelection(null); }, [peaksUrl, mediaUrl]);
  const [following, setFollowing] = useState<boolean>(true);
  const activeLineRef = useRef<HTMLParagraphElement | null>(null);
  const cursorLineRef = useRef<HTMLParagraphElement | null>(null);
  const cleanupFocus = useRef<{ key: string | null; pending: boolean }>({ key: null, pending: false });
  useLayoutEffect(() => {
    const key = cleanupFocusKey ?? null;
    if (cleanupFocus.current.key !== key) cleanupFocus.current = { key, pending: key !== null };
    if (!cleanupFocus.current.pending || cleanupIndex == null) return;
    const button = cursorLineRef.current?.querySelector<HTMLButtonElement>(".tp-cleanup-word");
    if (!button) return;
    // Consume once, before paint/input. A late payload may not take focus from
    // an editor or modal, and later remounts must not overwrite a picked word.
    cleanupFocus.current.pending = false;
    const active = document.activeElement;
    if (active instanceof HTMLElement && active.closest(
      'input, textarea, select, [contenteditable]:not([contenteditable="false"]), [role="dialog"], [aria-modal="true"]',
    )) return;
    button.focus();
  }, [cleanupFocusKey, cleanupIndex, wordMarks]);

  // Timestamp until which self-emitted scroll events are ignored (see guard).
  const scrollGuardUntil = useRef<number>(0);
  // Deep-link jump flash (issue #121): the line a ?t= jump landed on, briefly, so
  // it fades a highlight after the scroll. -1 = no flash (the default, and after
  // the flash clears).
  const [jumpIndex, setJumpIndex] = useState<number>(-1);

  // Progressive rendering (issue #495): gate which segments are mounted in the
  // DOM. The full array stays in memory; only the rendered prefix grows as the
  // user scrolls or jumps.
  const { renderedEnd, sentinelRef, ensureRendered, showAll } =
    useProgressiveRender({ totalCount: segments.length, minIndex: cursorIndex ?? undefined });

  // Deferred scroll target: set when ensureRendered expands the window for a
  // jump. The useLayoutEffect fires after React commits the new rows, so the
  // target element exists in the DOM when we query it.
  const [pendingScrollTarget, setPendingScrollTarget] = useState<number | null>(null);
  // revealSegment centres its line: "nearest" can leave it under the sticky
  // segment-actions bar, which grows while split mode is on.
  const pendingScrollCenterRef = useRef(false);
  useLayoutEffect(() => {
    if (pendingScrollTarget == null) return;
    const el = listRef.current?.querySelector<HTMLElement>(
      `[data-seg-index="${pendingScrollTarget}"]`,
    );
    if (el) {
      scrollGuardUntil.current = performance.now() + SCROLL_GUARD_MS;
      el.scrollIntoView({ block: pendingScrollCenterRef.current ? "center" : "nearest" });
    }
    pendingScrollCenterRef.current = false;
    setPendingScrollTarget(null);
  }, [pendingScrollTarget]);

  // Scroll the active line into view WITHOUT moving DOM focus (accessibility)
  // and WITHOUT smooth scrolling. If the line is already fully visible we do
  // nothing AND do not arm the guard — otherwise the guard would needlessly
  // ignore a real operator scroll during a window in which we never moved.
  const scrollActiveIntoView = useCallback(() => {
    const el = activeLineRef.current;
    if (!el) return;
    const r = el.getBoundingClientRect();
    const fullyVisible = r.top >= 0 && r.bottom <= window.innerHeight;
    if (fullyVisible) return;
    scrollGuardUntil.current = performance.now() + SCROLL_GUARD_MS;
    el.scrollIntoView({ block: "nearest" });
  }, []);

  // Follow-along highlight + playhead. Re-subscribes when `segments` identity
  // changes (a verify/correct patches the array), but MUST NOT tear down the
  // media element here: ReviewStepper re-renders with a new `segments` array on
  // every successful write, and stripping `src`/`load()` on that path would
  // kill playback for the rest of the session (React never re-sets an unchanged
  // `src` prop). Teardown lives in its own unmount-only effect below.
  useEffect(() => {
    const audio = audioRef.current;
    if (!audio) return;
    const onTimeUpdate = () => {
      const t = audio.currentTime;
      const idx = segments.findIndex((seg) => t >= seg.start && t < seg.end);
      setActiveIndex(idx);
      // Quantized: setState with an unchanged value skips the re-render, so
      // this costs nothing between half-second boundaries. Any timeupdate (even
      // at t=0, playing segment 0) lifts the playhead off its -1 "never played"
      // sentinel so it becomes visible.
      setPlayheadTime(Math.round(t * 2) / 2);
    };
    audio.addEventListener("timeupdate", onTimeUpdate);
    return () => {
      audio.removeEventListener("timeupdate", onTimeUpdate);
    };
  }, [segments]);

  // Unmount-only teardown: cancel any in-flight turn guard and stop the stream
  // so switching runs (a real unmount) can't leave it open. Empty deps — this
  // must never fire on a `segments` change (see the effect above).
  useEffect(() => {
    const audio = audioRef.current;
    return () => {
      if (!audio) return;
      cancelActiveTurn();
      audio.pause();
      audio.removeAttribute("src");
      audio.load();
    };
  }, []);

  // The operator taking over stops following. `wheel`/`touchmove`/scroll-key
  // presses are unambiguous manual intent — a programmatic scrollIntoView never
  // emits them — so they stop immediately, no guard needed. The `scroll`
  // listener is the catch-all (scrollbar drag, momentum) and is the only one
  // that must ignore the events our own auto-scroll emits, via the short guard.
  // All passive; symmetric teardown keeps it StrictMode-safe.
  useEffect(() => {
    const stop = () => {
      setFollowing(false);
    };
    const onKeyDown = (event: KeyboardEvent) => {
      if (SCROLL_KEYS.has(event.key)) setFollowing(false);
    };
    const onScroll = () => {
      if (performance.now() < scrollGuardUntil.current) return;
      setFollowing(false);
    };
    window.addEventListener("wheel", stop, { passive: true });
    window.addEventListener("touchmove", stop, { passive: true });
    window.addEventListener("keydown", onKeyDown);
    window.addEventListener("scroll", onScroll, { passive: true });
    return () => {
      window.removeEventListener("wheel", stop);
      window.removeEventListener("touchmove", stop);
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("scroll", onScroll);
    };
  }, []);

  // Keep the active line visible as playback advances. activeIndex changes only
  // at segment boundaries, so this is cheap. When following, ensure the active
  // segment is rendered (progressive rendering may not have reached it yet).
  useEffect(() => {
    if (!following || activeIndex < 0) return;
    if (suppressFollowOnceRef.current) {
      suppressFollowOnceRef.current = false;
      return;
    }
    if (activeIndex >= renderedEnd) {
      ensureRendered(activeIndex);
      setPendingScrollTarget(activeIndex);
    } else {
      scrollActiveIntoView();
    }
  }, [following, activeIndex, renderedEnd, ensureRendered, scrollActiveIntoView]);

  // Keep the element's rate in sync with the (persisted) control.
  useEffect(() => {
    const audio = audioRef.current;
    if (audio) audio.playbackRate = rate;
  }, [rate]);

  // One aborted-on-unmount peaks fetch (issue #57). No peaksUrl ⇒ nothing —
  // the server sends null when the route would only 404/410. The Abort +
  // stale-check pair keeps StrictMode's double-mount and a mid-flight prop
  // change from applying a superseded response.
  useEffect(() => {
    setPeaks(null);
    if (!peaksUrl) return;
    const controller = new AbortController();
    void fetchPeaks(peaksUrl, controller.signal).then((payload) => {
      if (!controller.signal.aborted) setPeaks(payload);
    });
    return () => {
      controller.abort();
    };
  }, [peaksUrl]);

  // Deep-link jump (issue #121). Mount-only: read the resolved ?t= target once,
  // scroll the matching line into view, and flash it for ~2s. The scroll guard is
  // armed so this self-emitted scroll does not read as the operator taking over
  // (following stays on). No audio seek. A null target, no matching line (t past
  // the end), or a missing node is a silent no-op. segments is stable on the
  // read-only surface (no verify/correct patching there), so reading it once on
  // mount is correct; the review surface passes no jumpToSeconds.
  useEffect(() => {
    if (jumpToSeconds == null || !Number.isFinite(jumpToSeconds)) return;
    const idx = resolveJumpIndex(segments, jumpToSeconds);
    if (idx < 0) return;
    ensureRendered(idx);
    setPendingScrollTarget(idx);
    setJumpIndex(idx);
    const timer = window.setTimeout(() => setJumpIndex(-1), 2000);
    return () => {
      window.clearTimeout(timer);
    };
    // Mount-only: the deep link is consumed once on load.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Operator annotation selection (issue #86): a driver that passes onTextSelect is
  // notified on every mouseup so it can read the current window selection and open
  // the annotate toolbar. Gated on the prop so the read-only surface adds no
  // listener. The Selection/Range resolution and the code-unit ↔ code-point math
  // live in lib/selection.ts — this effect only forwards the "selection may have
  // changed" signal.
  useEffect(() => {
    if (!onTextSelect) return;
    const onMouseUp = () => {
      onTextSelect();
    };
    window.addEventListener("mouseup", onMouseUp);
    return () => {
      window.removeEventListener("mouseup", onMouseUp);
    };
  }, [onTextSelect]);

  const seek = capability.seekEnabled;
  const play = (seg: Segment) => {
    const audio = audioRef.current;
    if (audio && seek) playTurn(audio, seg.start, seg.end);
  };
  const playRef = useRef(play);
  playRef.current = play;
  const segmentsRef = useRef(segments);
  segmentsRef.current = segments;
  // Activating a line plays it AND (when a driver is attached) selects it, so the
  // edit cursor tracks what the operator clicked. Without the callback this is
  // exactly `play` — the read-only page is unchanged.
  const activateLine = useCallback((index: number) => {
    const seg = segmentsRef.current[index];
    if (!seg) return;
    playRef.current(seg);
    onSegmentSelect?.(index);
  }, [onSegmentSelect]);
  // A waveform-region click (issue #57): ALWAYS select + reveal the segment in
  // the list (selection is a reading act), and additionally play it only when
  // seeking is trusted — the strip itself never touches the audio element, so
  // the fail-closed gate stays structural.
  const handlePlaySelection = useCallback(
    (start: number, end: number) => {
      const audio = audioRef.current;
      if (audio && seek) playTurn(audio, start, end);
    },
    [seek],
  );
  // Time-overlap projection of the flagged windows onto the current lines
  // (issue #837), recomputed only when either changes (a split/merge
  // reconcile hands a new segments array).
  const missedSpeech = useMemo(
    () => missedSpeechMarks(segments, missedSpeechWindows),
    [segments, missedSpeechWindows],
  );
  const onRegionActivate = (index: number) => {
    const seg = segments[index];
    if (!seg) return;
    if (onSegmentSelect?.(index) === false) {
      // The cursor stayed: play it as a preview does, without following. The
      // line already playing changes nothing to follow, and an unspent flag
      // would skip a later follow.
      if (index !== activeIndex) suppressFollowOnceRef.current = true;
    } else {
      ensureRendered(index);
      setPendingScrollTarget(index);
    }
    play(seg);
  };
  const onRateChange = (next: number) => {
    setRate(next);
    setStoredRate(next);
  };
  const resumeFollowing = () => {
    setFollowing(true);
    scrollActiveIntoView();
  };

  // playSegment: play + reveal + scroll (for the review loop / outline jump).
  // previewSegment: play only, no scroll or cursor change (popover preview).
  // Both are bounds-guarded and capability-gated (via `play`).
  useImperativeHandle(
    ref,
    () => ({
      pausePlayback: () => {
        cancelActiveTurn();
        audioRef.current?.pause();
      },
      playRange: (start: number, end: number) => {
        const audio = audioRef.current;
        if (audio && seek) {
          // Follow-along would jump to whichever line the range starts in. Skip
          // that one follow, but only when it would happen: a range in a gap or
          // in the line already active changes nothing, and an unspent flag
          // would skip a later, real follow.
          const under = segments.findIndex((seg) => start >= seg.start && start < seg.end);
          if (under >= 0 && under !== activeIndex) suppressFollowOnceRef.current = true;
          playTurn(audio, start, end);
        }
      },
      playSegment: (index: number) => {
        const seg = segments[index];
        if (!seg) return;
        ensureRendered(index);
        setPendingScrollTarget(index);
        play(seg);
      },
      previewSegment: (index: number) => {
        const seg = segments[index];
        if (!seg) return;
        // Only a move to another line follows; a flag nothing clears would
        // skip the next real follow (#880 delta D2).
        if (index !== activeIndex) suppressFollowOnceRef.current = true;
        play(seg);
      },
      revealSegment: (index: number) => {
        if (!segments[index]) return;
        ensureRendered(index);
        pendingScrollCenterRef.current = true;
        setPendingScrollTarget(index);
      },
      focusCursorRow: () => {
        cursorLineRef.current?.focus({ preventScroll: true });
        return cursorLineRef.current;
      },
    }),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [segments, seek, ensureRendered, activeIndex],
  );

  return (
    <div>
      {/* The hidden media element remains shared by transport and segment playback. */}
      <div className="player-surface">
        <div className="flex items-center my-2">
          <SpeedControl rate={rate} onChange={onRateChange} />
          {!following && (
            <button
              type="button"
              onClick={resumeFollowing}
              className="text-sm mr-2"
            >
              Resume following
            </button>
          )}
        </div>
        <audio
          ref={audioRef}
          hidden
          preload="metadata"
          src={mediaUrl}
          data-run-id={runId}
        >
          Your browser can’t play this audio.
        </audio>
        <AudioTransport audioRef={audioRef} mediaUrl={mediaUrl} />
        {peaks && (
          <WaveformStrip
            peaks={peaks}
            turns={turns ?? []}
            segments={segments}
            activeIndex={activeIndex}
            selection={waveSelection}
            onSelectionChange={setWaveSelection}
            onPlaySelection={handlePlaySelection}
            cursorIndex={cursorIndex}
            seekEnabled={seek}
            currentTime={playheadTime}
            onRegionActivate={onRegionActivate}
          />
        )}
        <CapabilityBanner capability={capability} />
      </div>
      {missedSpeech.unmatched.length > 0 && (
        // #837: a flagged part that no transcript line overlaps (an empty
        // decode, or a line deleted or merged away) still gets its note, so the
        // worst misses are never silently unmarked.
        <p className="tp-missed-speech tp-missed-speech-unmatched" role="note">
          <span className="tp-missed-speech-chip">Possible missed speech.</span>{" "}
          An automatic check found less transcript than the detected speech in{" "}
          {missedSpeech.unmatched.length === 1 ? "a part" : "parts"} of the recording
          that no transcript line covers. Listen to check; this may be a false alarm.
          {missedSpeech.unmatched.map((w) => (
            <MissedSpeechJump
              key={`${w.start}-${w.end}`}
              window={w}
              seek={seek}
              seekDisabledReason={capability.reasons[0]?.message}
              onPlayRange={handlePlaySelection}
            />
          ))}
        </p>
      )}
      <div ref={listRef}>
        {segments.slice(0, renderedEnd).map((seg, i) => {
          // Split mode (issue #59): this focused, unsplit, splittable line shows
          // its words as clickable cut points instead of its plain text. Guarded
          // on a matching parent id so a stale fetch never paints the wrong line.
          const splitting =
            splitFocus != null &&
            onSplitAt != null &&
            i === splitFocus.segmentIndex &&
            seg.sourceSegmentId === splitFocus.sourceSegmentId
              ? splitFocus
              : null;
          return (
            // Keyed by parent + word-range (falling back to start time) so a
            // whole-run reconcile after a split/reassign re-associates each line
            // with its own DOM node — a split parent's children share a start
            // time, so a start-only key could otherwise remount the wrong picker
            // and drop its focus. Index keeps unsplit lines with equal starts
            // distinct.
            <TranscriptRow
              onSpeakerClick={onSpeakerClick}
              popoverSegmentIndex={popoverSegmentIndex}
              labelResolutions={labelResolutions}
              highlightLabels={highlightLabels}
              key={`${seg.sourceSegmentId ?? "x"}-${seg.wordStart ?? "u"}-${seg.wordEnd ?? "u"}-${seg.start}-${i}`}
              seg={seg}
              index={i}
              active={i === activeIndex}
              isCursor={cursorIndex != null && i === cursorIndex}
              jumpFlash={i === jumpIndex}
              seek={seek}
              seekDisabledReason={capability.reasons[0]?.message}
              lowConfidenceThreshold={lowConfidenceThreshold}
              missedSpeech={missedSpeech.byLine[i]}
              onPlayRange={handlePlaySelection}
              splitting={splitting}
              marks={wordMarks?.get(i)}
              cleaning={cleanupIndex === i}
              onFocusUnit={onFocusUnit}
              staleMarks={staleWordMarks?.get(i)}
              exportTurns={exportTurnsByLine ? exportTurnsByLine.get(i) : seg.exportTurns}
              onClearStaleMark={onClearStaleMark}
              wordMarksBusy={wordMarksBusy}
              lineSpans={annotationSpans?.get(i)}
              isStaleLocator={staleLocators?.has(i) ?? false}
              translationLine={translation?.lines[i] || undefined}
              translationLang={translation?.language}
              reassignSpeakers={reassignSpeakers}
              reassignGroups={reassignGroups}
              reassignBusy={reassignBusy}
              activeLineRef={activeLineRef}
              cursorLineRef={cursorLineRef}
              onActivate={activateLine}
              onSplitAt={onSplitAt}
              onReassign={onReassign}
              onNameVoiceForPiece={onNameVoiceForPiece}
            />
          );
        })}
        {renderedEnd < segments.length && (
          <>
            <div ref={sentinelRef} aria-hidden="true" style={{ height: 1 }} />
            <p className="text-center text-sm muted py-4">
              Showing {renderedEnd} of {segments.length} segments.{" "}
              <button type="button" className="underline" onClick={showAll}>
                Show all
              </button>
            </p>
          </>
        )}
      </div>
    </div>
  );
});
