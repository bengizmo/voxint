import { type RefObject, useCallback, useRef, useState } from "react";

import { ApiError, apiFetch } from "./api-client";
import {
  DroppedResponse,
  FORM_HEADERS,
  isHandled,
  isSpeakerWritePath,
  type RematchChannel,
  sendWrite,
  seqOf,
  withSeen,
} from "./rematch";
import type { Segment } from "../components/TranscriptPlayer";

// -- Pure helpers (no hooks) -------------------------------------------------

// One unverified line still to review. A split line counts once (its first
// piece is the review target), so "N left" and the counter never count a
// piece on its own (issue #833).
export function isTarget(seg: Segment): boolean {
  return seg.reviewTarget && !seg.verified;
}

// A piece of a split line: it covers a word range of its line.
export function isSplitPiece(seg: Segment): boolean {
  return seg.wordStart != null && seg.wordEnd != null;
}

// The last piece of its split line, where Verify for the whole line lives.
// The pieces of a line are adjacent, so the next line tells.
export function isLastPiece(segments: Segment[], index: number): boolean {
  const seg = segments[index];
  if (!seg || !isSplitPiece(seg)) return false;
  const next = segments[index + 1];
  return !next || next.sourceSegmentId !== seg.sourceSegmentId;
}

// Where the walk stops: each unverified line, and every piece of an
// unverified split line, so each piece gets a listen before the line is
// verified from its last piece.
export function isWalkStop(seg: Segment): boolean {
  return !seg.verified && (seg.reviewTarget || isSplitPiece(seg));
}

// The first line or piece of the line `sourceSegmentId`, or -1.
export function lineIndex(segments: Segment[], sourceSegmentId: string): number {
  return segments.findIndex((s) => s.sourceSegmentId === sourceSegmentId);
}

// The piece of a line that holds word `wordIndex`, so a join of one boundary
// keeps the cursor on the part it made. A line shown whole has no pieces:
// its one row.
export function pieceIndexAt(
  segments: Segment[],
  sourceSegmentId: string,
  wordIndex: number,
): number {
  const piece = segments.findIndex(
    (s) => s.sourceSegmentId === sourceSegmentId
      && s.wordStart != null && s.wordEnd != null
      && s.wordStart <= wordIndex && wordIndex < s.wordEnd,
  );
  return piece >= 0 ? piece : lineIndex(segments, sourceSegmentId);
}

// How many lines the segments at `indexes` belong to. The pieces of a split
// line count once, as the "N of M lines verified" counter counts them, so a
// count of lines never runs past that total (issue #880). A segment with no
// parent id (a synthetic line) counts on its own.
export function linesAt(segments: readonly Segment[], indexes: readonly number[]): number {
  const lines = new Set<string | number>();
  for (const index of indexes) {
    const seg = segments[index];
    if (!seg) continue;
    lines.add(seg.sourceSegmentId ?? index);
  }
  return lines.size;
}

// The pieces token the editor shows for the line `sourceSegmentId`, or null:
// what its verify and joins send back (slice 3).
export function linePiecesToken(
  segments: readonly Segment[],
  sourceSegmentId: string | null,
): string | null {
  if (sourceSegmentId === null) return null;
  return segments.find((s) => s.sourceSegmentId === sourceSegmentId)?.piecesToken ?? null;
}

// The form fields a line's verify sends: the line's pieces token when it has
// one, so a part another tab changed since is refused (slice 3).
export function verifyFields(
  segments: readonly Segment[],
  seg: Segment,
  verified: boolean,
): Record<string, string> {
  const token = linePiecesToken(segments, seg.sourceSegmentId);
  return {
    verified: verified ? "true" : "false",
    ...(token === null ? {} : { pieces_token: token }),
  };
}

export function siblingCount(
  segments: Segment[],
  sourceSegmentId: string | null,
): number {
  if (sourceSegmentId === null) return 0;
  return segments.filter((s) => s.sourceSegmentId === sourceSegmentId).length;
}

export function nextTarget(segments: Segment[], from: number): number {
  for (let i = Math.max(from, 0); i < segments.length; i += 1) {
    if (isWalkStop(segments[i])) return i;
  }
  for (let i = 0; i < Math.min(from, segments.length); i += 1) {
    if (isWalkStop(segments[i])) return i;
  }
  return -1;
}

// The form fields every piece write (text or verify) sends: the range and
// revisions the editor showed, and the line's pieces token. The server
// refuses a stale token, so a tab that missed another tab's edit to a
// sibling piece writes nothing and never adopts a token covering that edit
// (slice 3). Null for a line that isn't split.
export function pieceWriteFields(
  segments: readonly Segment[],
  seg: Segment,
): Record<string, string> | null {
  if (seg.wordStart == null || seg.wordEnd == null || seg.splitRevision == null) return null;
  const token = linePiecesToken(segments, seg.sourceSegmentId);
  if (token === null) return null;
  return {
    word_end: String(seg.wordEnd),
    split_revision: seg.splitRevision,
    piece_revision: String(seg.pieceRevision ?? 0),
    pieces_token: token,
  };
}

// -- Shared mutation hooks ---------------------------------------------------

export interface PieceState {
  wordStart: number;
  pieceRevision: number;
  pieceVerified: boolean;
}

// One piece as a piece route answers with it (slice 3).
export interface PieceView {
  wordStart: number;
  wordEnd: number;
  text: string;
  corrected: boolean;
  verified: boolean;
  pieceRevision: number;
  splitRevision: string | null;
}

export interface PieceWriteResult {
  piece: PieceView;
  piecesToken: string | null;
  progress: { verified: number; total: number };
}

// The line's first piece (its review target) is verified when every piece
// is (slice 3); the others show their own mark.
function withLineVerified(line: Segment[]): Segment[] {
  const done = line.every((s) => s.pieceVerified ?? s.verified);
  return line.map((s) => (s.reviewTarget ? { ...s, verified: done } : s));
}

// Adopt a piece route's answer: the piece's own text, flags and revision,
// and the line's fresh pieces token on every sibling, so the next line
// verify or join isn't refused as stale (slice 3). Safe because the write
// was sent with pieceWriteFields: it succeeded only if this tab's token was
// current, so its siblings were current too.
export function adoptPieceWrite(
  segments: readonly Segment[],
  sourceSegmentId: string,
  result: PieceWriteResult,
): Segment[] {
  const { piece } = result;
  const adopted = segments.map((seg) => {
    if (seg.sourceSegmentId !== sourceSegmentId) return seg;
    const next = { ...seg, piecesToken: result.piecesToken };
    if (seg.wordStart !== piece.wordStart) return next;
    return {
      ...next,
      text: piece.text,
      corrected: piece.corrected,
      verified: piece.verified,
      pieceVerified: piece.verified,
      pieceRevision: piece.pieceRevision,
      splitRevision: piece.splitRevision,
    };
  });
  const line = adopted.filter((s) => s.sourceSegmentId === sourceSegmentId);
  const fixed = withLineVerified(line);
  let i = 0;
  return adopted.map((s) => (s.sourceSegmentId === sourceSegmentId ? fixed[i++] : s));
}

export interface SegmentPatchResult {
  verified: boolean;
  corrected: boolean;
  marksCleared?: number;
  text: string;
  // A split line's fresh pieces token (slice 3), adopted by every piece.
  piecesToken?: string | null;
  // Each piece's state after a line write (slice 3), or null on a line
  // shown whole: adopted piece by piece, by word start.
  pieces?: PieceState[] | null;
  progress: { verified: number; total: number };
}

export function useFormPost(
  reviewToken: string | null,
  writable: boolean,
  onClaimLost: () => void,
  onError: (msg: string) => void,
  // The editor's re-match channel (#935): every write sends `rematch_seen`,
  // a busy 409 is retried once, and a refused or stale answer is dropped
  // here because the channel already put the fresh labels on screen.
  rematch: RematchChannel | null = null,
  // The editor could not read the voices again after a re-match (#935):
  // speaker writes would land on voices it has not shown, so none is sent.
  speakerWritesOff = false,
  // A write that landed but whose answer newer labels overtook (#935): its
  // body is stale and not applied (the run is read again), but its undo holds.
  onSuperseded?: (landed: unknown) => void,
) {
  return useCallback(
    async <T,>(
      path: string,
      body: Record<string, string>,
    ): Promise<T | null> => {
      if (!writable || reviewToken === null) return null;
      if (speakerWritesOff && isSpeakerWritePath(path)) return null;
      try {
        const form = new URLSearchParams({ token: reviewToken, ...body });
        const data = await sendWrite<T>(
          rematch,
          reviewToken,
          (seen) =>
            apiFetch(path, {
              method: "POST",
              headers: FORM_HEADERS,
              body: withSeen(form, seen).toString(),
            }),
          { speakerWrite: isSpeakerWritePath(path) },
        );
        // A text save, verify, split or relabel answers with the run's
        // sequence; a newer one schedules a whole-run read once the caller is
        // done (a labels answer adopted meanwhile makes it a no-op).
        rematch?.note(seqOf(data));
        return data;
      } catch (err) {
        if (err instanceof DroppedResponse && err.landed !== undefined) {
          onSuperseded?.(err.landed);
          return null;
        }
        if (isHandled(err)) return null;
        // Every review write marks a lost claim (#728); any other 409 is a
        // state conflict the operator can read and act on.
        if (err instanceof ApiError && err.conflictKind === "claim") {
          onClaimLost();
        } else {
          onError(err instanceof ApiError ? err.detail : "Something went wrong. Try again.");
        }
        return null;
      }
    },
    [writable, reviewToken, onClaimLost, onError, rematch, speakerWritesOff, onSuperseded],
  );
}

export function useSegmentPatch(
  segments: Segment[],
  setSegments: (s: Segment[]) => void,
  setProgress: (p: { verified: number; total: number }) => void,
  // The editor's newest segments, set the moment it adopts new ones (#935):
  // a write that waited (a busy retry adopted a fresh run meanwhile) patches
  // its line onto those, found by id, never onto the segments it started
  // from. Absent: `segments`.
  latest?: { readonly current: Segment[] },
  // The line is gone from those segments (split or joined away meanwhile):
  // nothing is patched, and the editor reads the run again to show the save.
  onMissed?: () => void,
) {
  return useCallback(
    (
      index: number,
      result: SegmentPatchResult,
      opts?: { supersedeProvenance?: boolean },
    ): Segment[] => {
      // The line the caller meant, by identity; the rows it lands on, now.
      const target = segments[index];
      const base = latest?.current ?? segments;
      const parentId = target?.sourceSegmentId ?? null;
      const targetId = target?.segmentId ?? null;
      const split = siblingCount(base, parentId) > 1;
      let matched = false;
      const patched = base.map((seg, i) => {
        const isSibling =
          parentId !== null
            ? seg.sourceSegmentId === parentId
            : targetId !== null
              ? seg.segmentId === targetId
              : base === segments && i === index;
        if (!isSibling) return seg;
        matched = true;
        // A split line's answer speaks for the whole line (slice 3): each
        // piece keeps its own edited flag and takes its own new revision and
        // mark from `pieces` when the answer carries them.
        const own = split
          ? result.pieces?.find((p) => p.wordStart === seg.wordStart)
          : undefined;
        return {
          ...seg,
          verified: result.verified,
          corrected: split ? seg.corrected : result.corrected,
          ...(split && seg.pieceVerified != null ? { pieceVerified: result.verified } : {}),
          ...(own
            ? { pieceVerified: own.pieceVerified, pieceRevision: own.pieceRevision }
            : {}),
          ...(result.piecesToken !== undefined ? { piecesToken: result.piecesToken } : {}),
          text: split ? seg.text : result.text,
          corrections:
            opts?.supersedeProvenance && result.corrected && !split
              ? null
              : seg.corrections,
          // The projected-turns note (#742) quotes the text it was computed
          // from; a save that changes the text drops it rather than quote
          // words that are gone. The next load or reconcile recomputes it.
          exportTurns:
            !split && result.text !== seg.text ? null : seg.exportTurns,
        };
      });
      setProgress(result.progress);
      if (!matched) {
        onMissed?.();
        return base;
      }
      setSegments(patched);
      return patched;
    },
    [segments, setSegments, setProgress, latest, onMissed],
  );
}

export interface WalkCursorState {
  cursor: number;
  setCursor: (i: number) => void;
  goTo: (i: number) => boolean;
  select: (i: number) => boolean;
  jumpNext: () => boolean;
  remaining: number;
}

// `canLeave` is asked before the cursor leaves its line; returning false keeps
// it there (the editor warns about an unsaved edit first, issue #732). goTo,
// select and jumpNext report whether the cursor went. setCursor is unguarded,
// for moves that already confirmed.
export function useWalkCursor(
  segments: Segment[],
  initialSegments: Segment[],
  play: (index: number) => void,
  canLeave: () => boolean = () => true,
): WalkCursorState {
  const [cursor, setCursor] = useState<number>(() =>
    Math.max(nextTarget(initialSegments, 0), 0),
  );

  const select = useCallback(
    (index: number): boolean => {
      if (index < 0) return false;
      if (index !== cursor && !canLeave()) return false;
      setCursor(index);
      return true;
    },
    [cursor, canLeave],
  );

  const goTo = useCallback(
    (index: number): boolean => {
      if (!select(index)) return false;
      play(index);
      return true;
    },
    [select, play],
  );

  const jumpNext = useCallback((): boolean => {
    const next = nextTarget(segments, cursor + 1);
    return next >= 0 && goTo(next);
  }, [segments, cursor, goTo]);

  const remaining = segments.filter(isTarget).length;

  return { cursor, setCursor, goTo, select, jumpNext, remaining };
}

export interface WriteGuard {
  busy: boolean;
  busyRef: RefObject<boolean>;
  setBusy: (busy: boolean) => void;
}

// Synchronous re-entry guard: state flips a render too late to stop a second
// key that fires before React re-renders, so two writes could overlap.
export function useBusyGuard(): WriteGuard {
  const [busy, setBusy] = useState(false);
  const busyRef = useRef(false);
  return { busy, busyRef, setBusy };
}
