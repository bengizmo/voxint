import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";

import {
  FALLBACK_ANNOTATION_LIMITS,
  type AnnotationLimits,
  type AnnotationShape,
  type AnnotationTagShape,
} from "../lib/annotations";
import { isStackedEditor, useStackedEditor } from "../lib/stacked-layout";
import { parseJumpParam, resolveJumpIndex } from "../lib/jump";
import { createVoiceSamplePlayer, type VoiceSamplePlayer } from "../lib/voice-sample";
import { ApiError, apiFetch } from "../lib/api-client";
import {
  type SegmentPatchResult,
  isLastPiece,
  isSplitPiece,
  lineIndex,
  linePiecesToken,
  linesAt,
  nextTarget,
  pieceIndexAt,
  siblingCount,
  useBusyGuard,
  useFormPost,
  useSegmentPatch,
  useWalkCursor,
  verifyFields,
} from "../lib/editor-mutations";
import {
  jobEndedUnsuccessfully,
  useEnrichmentPolling,
} from "../lib/enrichment-polling";
import { isBusy, RematchContext, type RematchChannel, seqOf } from "../lib/rematch";
import { rematchChanges, rematchNotice } from "../lib/rematch-notice";
import { useWordMarks } from "../lib/use-word-marks";
import { wireFillerSwitch } from "../lib/filler-switch";
import { downloadMarksNote, emissionKey, markedExportTurns, markedExportTurnsByLine, markedWordCounts, marksClearedNotice, staleMarksByLine,
  staleMarksNote, toggleWordMark, wordMarksByLine, type WordMarkAction, type WordMarkUnit, type WordMarksResult } from "../lib/word-marks";
import { makeNonce } from "../lib/nonce";
import type { PlaybackCapability } from "../lib/playback";
import type { Turn } from "../lib/peaks";
import type { OutlineProps } from "../lib/outline";
import type { MissedSpeechWindow } from "../lib/missed-speech";
import {
  allLinesChecked,
  lineOwners,
  needsYouText,
  noNameYetText,
  voicesToName,
  partition,
  shownName,
  unfinishedVoices,
  voiceCardId,
  type LabelStateShape,
} from "../lib/speaker-bands";
import { usePointerCoarse } from "../lib/pointer";
import { findSilentVoices, suggestedCutIndex } from "../lib/silent-voices";
import { heardNameViews } from "../lib/heard-name";
import {
  groupSpeakers,
  labelLineName,
  NAMED_RESOLUTIONS,
  overrideSpeakerId,
  rosterIdForShownName,
  numberedChoices,
  speakerGroupsKey,
  unnamedVoiceLabel,
  unnamedVoiceName,
  lineMenu,
  type LineMenuSlot,
  type PickerSpeaker,
} from "../lib/speaker-groups";
import { canSaveAsNewPerson } from "../lib/sample-problems";
import { useAnnotations } from "./AnnotationLayer";
import { KeymapHelp } from "./KeymapHelp";
import { OutlinePanel } from "./OutlinePanel";
import type { AssetControlsProps } from "./AssetControls";
import {
  ASSIGN_DIGIT_MAX,
  ASSIGN_DIGIT_MIN,
  isSaveEditChord,
  REVIEW_KEY,
  SAVE_EDIT_LABEL,
  SPEAKER_ALIAS,
} from "./keymap";
import { NameVoiceForm } from "./NameVoiceForm";
import { SpeakerAssignPopover } from "./SpeakerAssignPopover";
import { SpeakerCombobox } from "./SpeakerCombobox";
import { type LabelsResult, SpeakerRail } from "./SpeakerRail";
import {
  UndoToast, UndoneNotice, joinNonce, joinUndoText, pieceUndoText, undoneText, useUndoneNotice, wordMarkUndoText,
} from "./UndoToast";
import { useNamingFlow } from "./NamingConfirm";
import { nameUndoText, type NamingPlan } from "../lib/naming";
import { findMergeCandidates, suggestionHolds, type MergeSuggestion } from "../lib/merge-candidates";
import { MergeSuggestionToast } from "./MergeSuggestionToast";
import { ExportTurnsNote } from "./ExportTurnsNote";
import {
  type Segment,
  type SplitWord,
  TranscriptPlayer,
  type TranscriptPlayerHandle,
} from "./TranscriptPlayer";

// How long the refetch after a refused undo may hold the editor write guard.
const UNDO_REFETCH_TIMEOUT_MS = 10_000;
// How long the cards a re-match changed stay ringed (#935).
const REMATCH_RING_MS = 6_000;
// How soon a heartbeat Voxint answered "busy" is sent again (#935).
const HEARTBEAT_BUSY_RETRY_MS = 2_000;
// Whether the edit box holds a real change to the line. The server trims both
// ends before comparing, so spaces there are no edit: Save edit stays off and
// leaving the line asks nothing (#935).
function editDiffers(box: string, line: string | null | undefined): boolean {
  return box.trim() !== (line ?? "").trim();
}

// The brief, polite confirmation Save edit leaves (#901).
const SAVED_NOTICE = "Saved.";

// The whole-run reconcile a segment relabel returns; a fresh ruling carries
// its undo (issue #573).
type RelabelResult = Pick<LabelsResult, "segments" | "progress" | "undo">;

/** Rewrite one of the download menu's server-rendered notes; absent off the editor page.
 *  The note's ``data-can-edit`` (the server's role check) picks the wording. */
function syncMenuNote(id: string, text: (canEdit: boolean) => string | null): void {
  const note = document.getElementById(id);
  if (!note) return;
  const body = text(note.dataset.canEdit !== "false");
  note.textContent = body ?? "";
  note.hidden = body === null;
}

export interface MediaEditorProps {
  mediaId: string;
  runId: string;
  mediaUrl: string;
  segments: Segment[];
  capability: PlaybackCapability;
  lowConfidenceThreshold: number;
  // "Possible missed speech" windows (issue #837), passed to the player.
  missedSpeechWindows?: MissedSpeechWindow[];
  reviewToken: string | null;
  initialProgress: { verified: number; total: number };
  peaksUrl?: string | null;
  turns?: Turn[];
  speakers: { id: string; displayName: string; placeholder?: boolean }[];
  outline?: OutlineProps;
  assetControls?: AssetControlsProps;
  annotations?: AnnotationShape[];
  annotationTags?: AnnotationTagShape[];
  annotationLimits?: AnnotationLimits;
  tagCsrf?: string | null;
  clipCsrf?: string | null;
  claimCsrf?: string | null;
  multiUser?: boolean;
  labelStates?: LabelStateShape[];
  // The run's re-match sequence and last roster check (#935): every speaker
  // write sends the sequence back as `rematch_seen`.
  rematchSeq?: number;
  matchedRosterAt?: string | null;
  translate?: {
    csrf: string;
    defaultTarget: string | null;
    defaultTargetLabel: string | null;
    active: boolean;
    hasTranslation: boolean;
    activeJobId: string | null;
    csrfCancel: string | null;
    transcriptUrl: string;
    languageOptions: { code: string; name: string }[];
    detectedLanguage: string | null;
  } | null;
}


// The ring on a voice card the editor just jumped to (#872).
const JUMPED_CLASS = "rail-voice-jumped";

// Why a split line takes no whole-line speaker.
const SPLIT_LINE_ASSIGN_TEXT =
  "This line is split. Choose a speaker for each piece with its own picker, or join it back into one line first.";

export function MediaEditor({
  mediaId,
  runId,
  mediaUrl,
  segments: initialSegments,
  capability,
  lowConfidenceThreshold,
  missedSpeechWindows,
  reviewToken: initialReviewToken,
  initialProgress,
  peaksUrl,
  turns,
  speakers: initialSpeakers,
  outline,
  annotations: initialAnnotations = [],
  annotationTags: initialAnnotationTags = [],
  annotationLimits = FALLBACK_ANNOTATION_LIMITS,
  tagCsrf: initialTagCsrf = null,
  clipCsrf: initialClipCsrf = null,
  claimCsrf = null,
  multiUser = false,
  labelStates: initialLabelStates = [],
  rematchSeq: initialRematchSeq = 0,
  matchedRosterAt: initialMatchedRosterAt = null,
  translate = null,
  assetControls,
}: MediaEditorProps): React.JSX.Element {
  const [segments, setSegmentsState] = useState<Segment[]>(initialSegments);
  // The newest segments, set the moment new ones are adopted, before React
  // renders them (#935): a write answering later patches onto these.
  const segmentsRef = useRef(segments);
  segmentsRef.current = segments;
  // The labels generation (see claimGenRef below). Every change to the
  // segments moves it, so an answer built before a saved line (a merge
  // preview's refusal, say) can no longer put the old text back (#935).
  const generationRef = useRef(0);
  const setSegments = useCallback((next: Segment[]) => {
    segmentsRef.current = next;
    generationRef.current += 1;
    setSegmentsState(next);
  }, []);
  const [progress, setProgress] = useState(initialProgress);
  const [editText, setEditText] = useState("");
  // The current line got new text while the edit box held an unsaved edit.
  const [editOvertaken, setEditOvertaken] = useState(false);
  const [voiceNotice, setVoiceNotice] = useState<string | null>(null);
  // Why a held line-menu row's key did nothing (delta D2). It describes the
  // voice's ruling, so any change to the voices clears it (browser lane bug 4).
  const [heldKeyNote, setHeldKeyNote] = useState<string | null>(null);
  const { busy, busyRef, setBusy } = useBusyGuard();
  const [reviewToken, setReviewToken] = useState<string | null>(
    initialReviewToken,
  );
  const [tagCsrf, setTagCsrf] = useState(initialTagCsrf);
  const [clipCsrf, setClipCsrf] = useState(initialClipCsrf);
  const [claimLost, setClaimLost] = useState(false);
  // The heartbeat got 404: the recording (or this run) no longer exists, so
  // nothing more can be saved and re-claiming cannot work.
  const [recordingGone, setRecordingGone] = useState(false);
  const [speakers, setSpeakers] = useState(initialSpeakers);
  const [error, setError] = useState<string | null>(null);
  const { snapshot: marksSnapshot, refresh: refreshMarks, requestFocus: requestMarksFocus,
    adopt: adoptMarks, beginWrite: beginMarksWrite, finishWrite: finishMarksWrite,
    loadError: marksLoadError } = useWordMarks(runId, setError);
  const refreshMarksRef = useRef(refreshMarks);
  refreshMarksRef.current = refreshMarks;
  const [cleanupMode, setCleanupMode] = useState(false);
  // What the last write to this line's text did: "Saved." after Save edit,
  // plus how many clean-up marks the new text cleared. Cleared on a new line.
  const [saveNotice, setSaveNotice] = useState<string | null>(null);
  const [selectedUnit, setSelectedUnit] = useState<{ line: string; start: number; end: number } | null>(null);
  const markUndoFocus = useRef<string | null>(null);
  const markUndoRequest = useRef<number | undefined>(undefined);
  const [confirmDiscard, setConfirmDiscard] = useState(false);
  // "Join all parts" on a line of three or more parts asks first.
  const [confirmJoinAll, setConfirmJoinAll] = useState(false);
  const [walkMode, setWalkMode] = useState(
    () => initialProgress.verified < initialProgress.total,
  );
  // Touch-first devices get no keyboard-shortcut chips (audit P5).
  const coarsePointer = usePointerCoarse();
  const chip = (key: string) => (coarsePointer ? null : <kbd>{key}</kbd>);
  const [splitMode, setSplitMode] = useState(false);
  // Where a silent voice's "Split this line" asked the cut to go (seconds into
  // the recording), for the line it named. Cleared when split mode ends.
  const [splitTarget, setSplitTarget] = useState<{ sourceSegmentId: string; boundary: number } | null>(null);
  const [splitData, setSplitData] = useState<{
    segmentId: string;
    splittable: boolean;
    reason: string | null;
    // "edited" when only the operator's own edit blocks the split (#872).
    blockedBy: string | null;
    words: SplitWord[];
  } | null>(null);
  const [helpOpen, setHelpOpen] = useState(false);
  const pendingOpenRef = useRef(false);
  const helpOpenRef = useRef(false);
  helpOpenRef.current = helpOpen;
  const [assignStatus, setAssignStatus] = useState<string | null>(null);
  // An announcement for the line a write is about to change (a join), which
  // the line-change reset below would otherwise wipe as soon as it lands.
  const lineStatusRef = useRef<string | null>(null);
  const [provOpen, setProvOpen] = useState(false);
  const [translatePhase, setTranslatePhase] = useState<
    "idle" | "starting" | "started" | "error"
  >(translate?.active ? "started" : "idle");
  const [translateTarget, setTranslateTarget] = useState<string>(
    translate?.defaultTarget ?? "",
  );
  const [translateError, setTranslateError] = useState<string | null>(null);
  // A translation finished while the editor was open: keep the way to its
  // downloads on screen, since the job's own message goes with the job.
  const [translateDone, setTranslateDone] = useState(false);
  const translateBusyRef = useRef(false);
  const [assetPollTrigger, setAssetPollTrigger] = useState(false);
  const [claiming, setClaiming] = useState(false);
  const claimingRef = useRef(false);
  const reviewTokenRef = useRef(reviewToken);
  reviewTokenRef.current = reviewToken;
  // Set below, once the editor can read the run again: what the heartbeat's
  // answer reports (#935).
  const heartbeatNoteRef = useRef<(data: unknown) => void>(() => {});

  const [assetPollActive, setAssetPollActive] = useState(
    () => !!assetControls?.anyActive,
  );
  const pollAssets = !!assetControls && (assetPollTrigger || assetPollActive);
  const { assetState, translateState } = useEnrichmentPolling({
    runId,
    pollAssets,
    pollTranslate: translatePhase === "started",
  });

  // Two generations (#935). The claim generation moves on every claim: a
  // heartbeat answer started under an earlier one is dropped, so a late 409
  // for an old token cannot end a new claim. The labels generation
  // (generationRef, above) moves on every claim, labels adoption and change
  // to the segments: a labels answer started under an earlier one describes
  // labels no longer on screen, and is dropped. The heartbeat checks only the claim generation, so the editor's own writes
  // never hide a real claim loss.
  const claimGenRef = useRef(0);
  // The labels are read again after a claim, and writes (and the merge toast)
  // wait for a fresh adoption: "failed" offers a retry.
  const [claimSync, setClaimSync] = useState<"idle" | "loading" | "failed">("idle");
  // Set once the editor's labels reader exists (below): true once adopted.
  const claimSyncRef = useRef<(() => Promise<boolean>) | null>(null);
  const syncAfterClaim = useCallback(async () => {
    setClaimSync("loading");
    const adopted = (await claimSyncRef.current?.()) ?? false;
    setClaimSync(adopted ? "idle" : "failed");
  }, []);

  const claimForEditing = useCallback(async ({ refresh = true }: { refresh?: boolean } = {}) => {
    if (!claimCsrf || claimingRef.current) return;
    claimingRef.current = true;
    setClaiming(true);
    try {
      const body = new URLSearchParams({
        run_id: runId,
        csrf_token: claimCsrf,
      });
      const res = await apiFetch(`/media/${mediaId}/editor/claim`, {
        method: "POST",
        headers: {
          "content-type": "application/x-www-form-urlencoded",
          accept: "application/json",
        },
        body: body.toString(),
      });
      const data = (await res.json()) as {
        token: string;
        tagCsrf: string;
        clipCsrf: string;
      };
      reviewTokenRef.current = data.token;
      claimGenRef.current += 1;
      generationRef.current += 1;
      // A claim taken after the page sat unclaimed (a re-claim, or a manual
      // claim) re-reads the voices before writes come back (#935).
      if (refresh) setClaimSync("loading");
      setReviewToken(data.token);
      setTagCsrf(data.tagCsrf);
      setClipCsrf(data.clipCsrf);
      setClaimLost(false);
      const p = new URLSearchParams(window.location.search);
      p.set("token", data.token);
      window.history.replaceState(null, "", `?${p}`);
      if (refresh) await syncAfterClaim();
    } catch (err) {
      setError(err instanceof ApiError ? err.detail : "Could not claim this recording for editing.");
    } finally {
      claimingRef.current = false;
      setClaiming(false);
    }
  }, [claimCsrf, runId, mediaId, syncAfterClaim]);

  const claimed = reviewToken !== null && !claimLost;

  // Heartbeat: refresh the claim TTL without rotating the token.  A stale
  // tab whose token no longer matches gets 409 and drops to claimLost.
  // The interval keeps running in background tabs (browsers throttle to
  // ~1/min, well within the default 1800s TTL).  An immediate catch-up
  // refresh fires when the tab becomes visible again.
  useEffect(() => {
    if (!claimCsrf || !claimed) return;
    // A busy answer is retried once, a moment later (#935).
    let busyRetry: ReturnType<typeof setTimeout> | null = null;

    const doRefresh = async (retry = false) => {
      const tok = reviewTokenRef.current;
      if (!tok) return;
      const claimGen = claimGenRef.current;
      // An answer for another claim is dropped: a late 409 for an old token
      // must not end a new claim (#935).
      const current = () =>
        reviewTokenRef.current === tok && claimGenRef.current === claimGen;
      try {
        const body = new URLSearchParams({
          run_id: runId,
          token: tok,
          csrf_token: claimCsrf,
        });
        const res = await apiFetch(`/media/${mediaId}/editor/refresh`, {
          method: "POST",
          headers: {
            "content-type": "application/x-www-form-urlencoded",
            accept: "application/json",
          },
          body: body.toString(),
        });
        const data = (await res.json()) as unknown;
        if (!current()) return;
        // A newer sequence: Voxint re-matched this recording. The whole run
        // is read again once no write is in flight.
        heartbeatNoteRef.current(data);
      } catch (err) {
        if (!current()) return;
        // A 409 marked "claim": the claim is gone (taken over, expired, or
        // ended when the recording went to the trash). 404: the run or its
        // recording no longer exists, so re-claiming cannot work either.
        // Either way this tab can no longer write. "busy" (Voxint was
        // updating the recording) and other errors are transient.
        if (err instanceof ApiError && err.conflictKind === "claim") {
          setClaimLost(true);
        } else if (isBusy(err)) {
          if (!retry) busyRetry = setTimeout(() => void doRefresh(true), HEARTBEAT_BUSY_RETRY_MS);
        } else if (err instanceof ApiError && err.status === 404) {
          setRecordingGone(true);
          setClaimLost(true);
        }
      }
    };

    const intervalId = setInterval(() => void doRefresh(), 60_000);

    const onVisibility = () => {
      if (document.visibilityState === "visible") void doRefresh();
    };
    document.addEventListener("visibilitychange", onVisibility);

    return () => {
      clearInterval(intervalId);
      if (busyRetry) clearTimeout(busyRetry);
      document.removeEventListener("visibilitychange", onVisibility);
    };
  }, [claimed, claimCsrf, runId, mediaId]);

  // Single-operator auto-claim on mount: skip the manual "Claim for editing"
  // click when there is only one operator and no handoff token is present.
  // The page's labels are fresh, and a stale one is refused at write time.
  useEffect(() => {
    if (multiUser || initialReviewToken || !claimCsrf) return;
    void claimForEditing({ refresh: false });
    // eslint-disable-next-line react-hooks/exhaustive-deps -- mount-only
  }, []);

  // Release on unload (best-effort — sendBeacon for reliability) so another
  // operator can claim sooner.  A single operator has nobody to hand off to
  // and can always re-claim their own run, so the claim lapses by TTL
  // instead: releasing would race a reload or tutorial step that carries the
  // same token in its URL and leave the new page on a dead claim (#722).
  useEffect(() => {
    if (!claimed || !multiUser) return;
    const onUnload = () => {
      const tok = reviewTokenRef.current;
      if (!tok) return;
      const body = new URLSearchParams({
        run_id: runId,
        token: tok,
      });
      navigator.sendBeacon(
        `/media/${mediaId}/editor/release`,
        body,
      );
    };
    window.addEventListener("beforeunload", onUnload);
    window.addEventListener("pagehide", onUnload);
    return () => {
      window.removeEventListener("beforeunload", onUnload);
      window.removeEventListener("pagehide", onUnload);
    };
  }, [claimed, multiUser, runId, mediaId]);

  const editTextRef = useRef(editText);
  editTextRef.current = editText;
  const confirmDiscardRef = useRef(confirmDiscard);
  confirmDiscardRef.current = confirmDiscard;
  const claimLostRef = useRef(claimLost);
  claimLostRef.current = claimLost;
  const currentRef = useRef<Segment | null>(null);

  // The box holds text the line does not have yet. A save still in flight
  // counts: it can fail, and the box is the only copy until it lands.
  const hasUnsavedEdit = useCallback((): boolean => {
    const cur = currentRef.current;
    return cur !== null && editDiffers(editTextRef.current, cur.text);
  }, []);

  // Asked before the cursor leaves its line (issue #732). An unsaved edit gets
  // the same warn-then-continue as verify and split: the first move warns and a
  // repeated one discards. With the claim lost the edit cannot be saved and the
  // warning's panel is hidden, so the cursor stays put until a re-claim.
  const canLeave = useCallback((): boolean => {
    if (!hasUnsavedEdit()) return true;
    if (claimLostRef.current) return false;
    // Both the ref and the state, so two quick keys cannot both warn, and
    // the render that moves the cursor does not copy a stale `true` back into
    // the ref the keyboard focus effect reads.
    if (!confirmDiscardRef.current) {
      confirmDiscardRef.current = true;
      setConfirmDiscard(true);
      return false;
    }
    confirmDiscardRef.current = false;
    setConfirmDiscard(false);
    return true;
  }, [hasUnsavedEdit]);

  const playerRef = useRef<TranscriptPlayerHandle>(null);
  // A roster speaker's voice from another recording (issue #714). The sample
  // has its own audio element, so playback is made exclusive by hand: a sample
  // pauses the main player, and the main player starting stops the sample. It
  // lives for the editor's life, so closing the menu leaves a clip playing.
  const samplerRef = useRef<VoiceSamplePlayer | null>(null);
  const availabilityRef = useRef<AbortController | null>(null);
  useEffect(() => {
    samplerRef.current = createVoiceSamplePlayer(() =>
      playerRef.current?.pausePlayback(),
    );
    return () => {
      samplerRef.current?.dispose();
      availabilityRef.current?.abort();
      availabilityRef.current = null;
    };
  }, []);
  const onMainPlay = useCallback(() => samplerRef.current?.stop(), []);
  // Hearing is read-only: it never moves the cursor or touches the edit box,
  // so an unsaved edit is safe (issue #732). A failure is reported in the
  // editor, not the menu, which may have closed by the time it is known.
  const hearOtherRecording = useCallback(
    async (speakerId: string) => {
      const name =
        speakers.find((speaker) => speaker.id === speakerId)?.displayName ??
        "this speaker";
      setVoiceNotice(null);
      const outcome = await samplerRef.current?.play(
        `/media/${mediaId}/editor/voice-sample/${speakerId}`,
      );
      if (outcome === "none") {
        setVoiceNotice(
          `No confirmed line of ${name} from another recording is available.`,
        );
      } else if (outcome === "gone") {
        setVoiceNotice(
          `The recordings with ${name}'s confirmed lines can't be played anymore.`,
        );
      } else if (outcome === "failed") {
        setVoiceNotice(`Couldn't play ${name}'s voice. Try again.`);
      }
    },
    [mediaId, speakers],
  );
  const editRef = useRef<HTMLTextAreaElement>(null);
  const annotationRootRef = useRef<HTMLDivElement>(null);
  const reloadAnnotationsRef = useRef<(() => Promise<void>) | null>(null);

  const play = useCallback(
    (index: number) => playerRef.current?.playSegment(index),
    [],
  );

  const writable = reviewToken !== null && !claimLost && claimSync === "idle";
  const [undoInfo, setUndoInfo] = useState<LabelsResult["undo"] | null>(null);
  // A brief "Merge undone." after a merge's undo (#880).
  const [undoneNote, setUndoneNote, dismissUndoneNote] = useUndoneNotice(undoInfo);
  const [mergeSuggestion, setMergeSuggestion] = useState<MergeSuggestion | null>(null);
  const [labelStates, setLabelStates] = useState(initialLabelStates);
  // A held row's key note goes stale with any change to the voices.
  useEffect(() => {
    setHeldKeyNote(null);
  }, [labelStates]);
  const [highlightLabels, setHighlightLabels] = useState<ReadonlySet<string>>(new Set());
  useEffect(() => {
    if (highlightLabels.size === 0) return;
    const timeout = setTimeout(() => setHighlightLabels(new Set()), 300);
    return () => clearTimeout(timeout);
  }, [highlightLabels]);
  const labelResolutions = useMemo(() => {
    // Lines per label, not rows: a split line counts once, as "N of M lines
    // verified" does (#880), in "Assigned N lines" and "All lines with this voice".
    const rowsByLabel = new Map<string, number[]>();
    segments.forEach((seg, index) => {
      if (seg.label == null) return;
      const rows = rowsByLabel.get(seg.label) ?? [];
      rows.push(index);
      rowsByLabel.set(seg.label, rows);
    });
    const counts = new Map(
      [...rowsByLabel].map(([label, rows]) => [label, linesAt(segments, rows)]),
    );
    // The lines a whole-voice write reaches: not one given its own speaker.
    // null follows the voice; an older payload (undefined) compares the
    // shown name, as Rename does.
    const lineNames = new Map(labelStates.map((ls) => [ls.label, labelLineName(ls)]));
    const following = new Map(
      [...rowsByLabel].map(([label, rows]) => [
        label,
        linesAt(segments, rows.filter((row) => {
          const override = overrideSpeakerId(segments[row]);
          return override === null
            || (override === undefined && segments[row].speaker === lineNames.get(label));
        })),
      ]),
    );
    return new Map(labelStates.map((ls) => [ls.label, {
      speakerId: ls.speakerId,
      speakerName: ls.speakerName,
      // Whether an unnamed auto-saved voice shows its own "Voice N" here
      // (#880); its stored name is never sent (#935).
      unnamedSaved: ls.unnamedSaved ?? false,
      // What this label's own lines show, "(saved voice)" included (#846).
      lineName: labelLineName(ls),
      named: NAMED_RESOLUTIONS.has(ls.resolution),
      resolved: ["human_assign", "human_exclude", "human_unknown", "grounded_cosine", "auto_enroll"].includes(ls.resolution),
      segmentCount: counts.get(ls.label) ?? 0,
      followingCount: following.get(ls.label) ?? 0,
    }]));
  }, [labelStates, segments]);
  // The editor's one count of voices that need the operator (#872): the
  // banner, the rail and the all-lines-checked message read this partition.
  // A voice a line shows is never filed under "Too little speech".
  const owners = useMemo(() => lineOwners(segments, labelStates), [segments, labelStates]);
  const { needsYou, unfinished, ownedLineIndexes, matched } = useMemo(() => {
    const rail = partition(labelStates, owners);
    const { needsYou } = rail;
    const needsYouLabels = new Set(needsYou.map((state) => state.label));
    // The lines and pieces that show a voice that needs you, in order.
    const ownedLineIndexes: number[] = [];
    segments.forEach((segment, index) => {
      for (const label of lineOwners([segment], labelStates)) {
        if (needsYouLabels.has(label)) {
          ownedLineIndexes.push(index);
          return;
        }
      }
    });
    return {
      needsYou,
      unfinished: unfinishedVoices(rail, owners),
      ownedLineIndexes,
      matched: rail,
    };
  }, [labelStates, owners, segments]);
  const unresolvedCount = needsYou.length;
  // Lines, not pieces: a split line counts once, as "N of M lines verified" does.
  const affectedLineCount = useMemo(
    () => linesAt(segments, ownedLineIndexes),
    [segments, ownedLineIndexes],
  );
  const [popoverTarget, setPopoverTarget] = useState<{
    segmentIndex: number;
    anchorRect: DOMRect;
  } | null>(null);
  // Who has a voice sample in another recording (issue #714). Asked on the
  // first menu open and kept for the editor's life: eligibility depends only
  // on other recordings, so nothing done here can change it.
  const [sampleSpeakerIds, setSampleSpeakerIds] = useState<string[] | null>(null);
  useEffect(() => {
    if (!popoverTarget || sampleSpeakerIds !== null || availabilityRef.current) return;
    const controller = new AbortController();
    availabilityRef.current = controller;
    void (async () => {
      try {
        const response = await apiFetch(`/media/${mediaId}/editor/voice-samples`, {
          headers: { accept: "application/json" },
          cache: "no-store",
          signal: controller.signal,
        });
        const body = (await response.json()) as { speakerIds?: unknown };
        if (controller.signal.aborted || !Array.isArray(body.speakerIds)) return;
        setSampleSpeakerIds(body.speakerIds as string[]);
      } catch {
        // A later menu open may retry; hearing never blocks editing.
      } finally {
        if (availabilityRef.current === controller) availabilityRef.current = null;
      }
    })();
  }, [popoverTarget, sampleSpeakerIds, mediaId]);
  const popoverOpenRef = useRef(false);
  useEffect(() => {
    popoverOpenRef.current = popoverTarget != null;
  }, [popoverTarget]);
  const closePopover = useCallback(() => setPopoverTarget(null), []);
  const handleSpeakerClick = useCallback((segmentIndex: number, anchorRect: DOMRect) => {
    if (busyRef.current) return;
    setPopoverTarget((prev) =>
      prev?.segmentIndex === segmentIndex ? null : { segmentIndex, anchorRect },
    );
  }, [busyRef]);
  const popoverSegment = popoverTarget ? segments[popoverTarget.segmentIndex] : undefined;
  const popoverResolution = labelResolutions.get(popoverSegment?.label ?? "");
  // The speaker the line holds, by id: its own override's, else its label's.
  const popoverSpeakerId = popoverSegment
    ? overrideSpeakerId(popoverSegment) ?? popoverResolution?.speakerId ?? null
    : null;
  // Hide rename when the segment's effective speaker differs from the label's
  // resolution (a per-segment override exists). Renaming via the label's ID
  // would silently rename a different roster speaker than the one displayed.
  // Compared by id; only an older payload without segmentSpeakerId compares
  // the shown name.
  const popoverOverrideId = popoverSegment ? overrideSpeakerId(popoverSegment) : undefined;
  const popoverCanRename =
    popoverSpeakerId != null &&
    popoverResolution?.speakerId != null &&
    (popoverOverrideId === undefined
      ? popoverSegment?.speaker === popoverResolution.lineName
      : popoverResolution.named &&
        (popoverOverrideId ?? popoverResolution.speakerId) === popoverResolution.speakerId);

  const { cursor, setCursor, goTo, select, jumpNext, remaining } = useWalkCursor(
    segments,
    initialSegments,
    play,
    canLeave,
  );
  useEffect(() => {
    if (pendingOpenRef.current) {
      pendingOpenRef.current = false;
      return;
    }
    setPopoverTarget(null);
  }, [cursor, writable]);
  const [pendingPopoverIndex, setPendingPopoverIndex] = useState<number | null>(null);
  useLayoutEffect(() => {
    if (pendingPopoverIndex == null) return;
    if (pendingPopoverIndex !== cursor) {
      setPendingPopoverIndex(null);
      return;
    }
    setPendingPopoverIndex(null);
    const row = playerRef.current?.focusCursorRow();
    const btn = row?.querySelector<HTMLElement>(".tp-speaker-btn");
    if (btn) {
      btn.focus();
      pendingOpenRef.current = true;
      handleSpeakerClick(pendingPopoverIndex, btn.getBoundingClientRect());
    }
  }, [cursor, pendingPopoverIndex, handleSpeakerClick]);

  // Explore's deep link (?t=SECONDS, #901): open at the line that time lands
  // on, selected and on screen, as the read-only transcript does (#121). Read
  // once on mount; no audio seek, a jump is a reading act.
  useEffect(() => {
    const seconds = parseJumpParam(window.location.search);
    if (seconds == null) return;
    const index = resolveJumpIndex(initialSegments, seconds);
    if (index < 0) return;
    setCursor(index);
    playerRef.current?.revealSegment(index);
    // Mount-only: the deep link is consumed once on load.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // A jump to a place in the recording (outline, annotation, the rail's hear
  // voice) plays it even when the cursor has to stay with an unsaved edit, as a
  // transcript click does; only the move waits.
  const jumpTo = useCallback(
    (index: number) => {
      if (!goTo(index) && index >= 0) play(index);
    },
    [goTo, play],
  );

  // Voices with diarization turns but no line of their own (audit B3): their
  // card plays the turn and points at the line they sit inside.
  const silentVoices = useMemo(
    () => findSilentVoices(turns ?? [], segments),
    [turns, segments],
  );
  // Self-introductions the server heard, while their lines still stand (#833).
  const heardNames = useMemo(
    () => heardNameViews(labelStates, segments, speakers),
    [labelStates, segments, speakers],
  );
  const hearableLabels = useMemo(
    () =>
      new Set([
        ...segments.flatMap((segment) => (segment.label ? [segment.label] : [])),
        ...silentVoices.keys(),
      ]),
    [segments, silentVoices],
  );
  const hearVoice = useCallback(
    (label: string) => {
      const index = segments.findIndex((segment) => segment.label === label);
      if (index >= 0) {
        // Stacked, the line sits below the cards: play it in place, or the
        // page scrolls away from the card being named (#880 review H1).
        if (isStackedEditor()) playerRef.current?.previewSegment(index);
        else jumpTo(index);
        return;
      }
      const silent = silentVoices.get(label);
      if (silent) playerRef.current?.playRange(silent.start, silent.end);
    },
    [segments, jumpTo, silentVoices],
  );
  // The pickers' choices: this recording's people first, then everyone named;
  // other recordings' unnamed placeholder voices are left out (audit P3).
  const freshGroups = useMemo(
    () => groupSpeakers(speakers, labelStates, segments),
    [speakers, labelStates, segments],
  );
  // Every verify or edit gives `segments` a new identity; keep the groups'
  // identity until their content changes, so the memoized transcript rows that
  // receive them do not all re-render.
  const groupsKey = speakerGroupsKey(freshGroups);
  // eslint-disable-next-line react-hooks/exhaustive-deps
  const speakerGroups = useMemo(() => freshGroups, [groupsKey]);
  // The line, piece and popover menus also list this recording's unnamed
  // voices, which they name before giving them the line or piece (#872,
  // #880). Same identity rule as above.
  // Grouped by voice, never by a line's own speaker, so the 1-9 numbers
  // hold across line writes (review H1).
  // The menu's numbered slots last the whole session, so a ruling never
  // moves a number to someone else (delta D2). Rendering again with the same
  // inputs gives the same slots, so updating the ref here is safe.
  const lineSlotsRef = useRef<readonly LineMenuSlot[] | null>(null);
  const freshLineMenu = lineMenu(lineSlotsRef.current, speakers, labelStates, segments);
  lineSlotsRef.current = freshLineMenu.slots;
  const freshPieceGroups = freshLineMenu.groups;
  const pieceGroupsKey = speakerGroupsKey(freshPieceGroups);
  // eslint-disable-next-line react-hooks/exhaustive-deps
  const pieceGroups = useMemo(() => freshPieceGroups, [pieceGroupsKey]);
  // What the 1-9 keys pick: the line menu's rows in the order it shows them.
  const lineChoices: readonly PickerSpeaker[] = useMemo(() => numberedChoices(pieceGroups), [pieceGroups]);
  const hearPopoverVoice = useCallback(() => {
    if (popoverTarget) {
      playerRef.current?.previewSegment(popoverTarget.segmentIndex);
    }
  }, [popoverTarget]);

  const writeGuard = useMemo(
    () => ({ busy, busyRef, setBusy }),
    [busy, busyRef, setBusy],
  );

  // Roster voices to compare against in the popover (issue #571), each with one
  // line to preview. Only lines under a different diarization label than the
  // popover's count: those are a different voice cluster, so the speaker the
  // line is currently attributed to can be checked against their other speech.
  // Identity comes from the label's resolution or the child's own word-range
  // override; a line showing another roster name than its resolved label is a
  // whole-segment override and maps by that (unique) name. Lines of unresolved
  // labels never map by name, so a "Voice N" placeholder cannot pose as a
  // roster speaker. Per speaker, an operator-attributed line of at least two
  // seconds wins, then any operator line, then any line; ties keep the earliest.
  const comparisons = useMemo(() => {
    if (!popoverSegment) return [];
    const idByName = new Map(speakers.map((speaker) => [speaker.displayName, speaker.id]));
    const humanLabels = new Set(
      labelStates.filter((ls) => ls.resolution === "human_assign").map((ls) => ls.label),
    );
    const best = new Map<string, { index: number; score: number }>();
    segments.forEach((segment, index) => {
      if (segment.label === popoverSegment.label) return;
      const resolution =
        segment.label != null ? labelResolutions.get(segment.label) : undefined;
      let speakerId: string | null | undefined = null;
      let byOperator = true;
      const overrideId = overrideSpeakerId(segment);
      if (overrideId) {
        speakerId = overrideId;
      } else if (resolution?.speakerId != null) {
        if (overrideId === null) {
          if (!resolution.named) return;
          speakerId = resolution.speakerId;
          byOperator = segment.label != null && humanLabels.has(segment.label);
        } else if (segment.speaker === resolution.lineName) {
          speakerId = resolution.speakerId;
          byOperator = segment.label != null && humanLabels.has(segment.label);
        } else {
          speakerId = rosterIdForShownName(idByName, segment.speaker);
        }
      }
      if (speakerId == null) return;
      const score = (byOperator ? 2 : 0) + (segment.end - segment.start >= 2 ? 1 : 0);
      const previous = best.get(speakerId);
      if (previous === undefined || score > previous.score) {
        best.set(speakerId, { index, score });
      }
    });
    return speakers.flatMap((speaker) => {
      const found = best.get(speaker.id);
      return found ? [{ speaker, index: found.index }] : [];
    });
  }, [popoverSegment, speakers, labelStates, labelResolutions, segments]);
  const comparableSpeakers = useMemo(
    () => comparisons.map((comparison) => comparison.speaker),
    [comparisons],
  );
  // Everyone with a sample elsewhere, minus those the in-recording list above
  // already offers. The line's own speaker stays, so a doubtful match can be
  // checked. With seek disabled that list is not shown, so nobody is dropped.
  const otherRecordingSpeakers = useMemo(() => {
    const available = new Set(sampleSpeakerIds);
    const offered = new Set(
      capability.seekEnabled ? comparableSpeakers.map((speaker) => speaker.id) : [],
    );
    return speakers
      .filter((speaker) => available.has(speaker.id) && !offered.has(speaker.id))
      .sort((a, b) => a.displayName.localeCompare(b.displayName));
  }, [sampleSpeakerIds, speakers, comparableSpeakers, capability.seekEnabled]);
  const hearSpeaker = useCallback(
    (speakerId: string) => {
      const found = comparisons.find((comparison) => comparison.speaker.id === speakerId);
      if (found) playerRef.current?.previewSegment(found.index);
    },
    [comparisons],
  );

  // Stable, so postForm and the row handlers built on it keep their identity
  // and memoized transcript rows skip re-rendering (review L5).
  const markClaimLost = useCallback(() => setClaimLost(true), []);
  // A save whose line was split or joined away meanwhile reads the run again.
  const resyncMissed = useCallback(() => resyncRef.current(), []);
  const applyResult = useSegmentPatch(segments, setSegments, setProgress, segmentsRef, resyncMissed);

  // Counts whole-run adoptions, so a refetch can tell that a newer result landed
  // while it was in flight. Every writer now shares the editor's write guard,
  // which the refetch runs under, so this is a backstop (issue #726).
  const labelsAdoptedRef = useRef(0);
  // The label states the next adoption diffs against. Updated on adoption, not
  // only on render, so two results adopted before a re-render still compare
  // each against the one before it (issue #726).
  const labelStatesRef = useRef(labelStates);
  useEffect(() => {
    labelStatesRef.current = labelStates;
  }, [labelStates]);

  // The re-match sequence of the labels on screen, and the newest one any
  // answer reported (#935). A confirm opened at an older one closes.
  // The newest one is a getter with subscribers (the confirm steps), not
  // state, so a bump does not re-render the editor's rows.
  const rematchSeenRef = useRef(initialRematchSeq);
  const latestSeqRef = useRef(initialRematchSeq);
  const latestListenersRef = useRef(new Set<() => void>());
  // `exact`: a whole-run read, whose sequence holds even when it went down
  // (a backup restored under an open tab).
  const setLatest = useCallback((seq: number, exact = false) => {
    if (exact ? seq === latestSeqRef.current : seq <= latestSeqRef.current) return;
    latestSeqRef.current = seq;
    for (const listener of latestListenersRef.current) listener();
  }, []);
  const subscribeLatest = useCallback((listener: () => void) => {
    latestListenersRef.current.add(listener);
    return () => {
      latestListenersRef.current.delete(listener);
    };
  }, []);
  // Set below, once the editor can read the run again: a labels answer
  // older than the labels on screen asks for a whole-run read instead.
  const resyncRef = useRef<(options?: { refused?: boolean }) => void>(() => {});
  // A refused write's own read failed: the whole-run read that lands next
  // carries its "nothing was saved" notice (#935).
  const refusalOwedRef = useRef(false);
  // A whole-run read the editor owes itself failed (#935): it is retried at
  // the next heartbeat or write answer, and speaker writes stay off until one
  // is adopted, as they would land on voices it has not shown.
  const reconcileFailedRef = useRef(false);
  const [reconcileFailed, setReconcileFailed] = useState(false);
  // Whole-run reads still out, each with the newest sequence reported while
  // it was (#935): its snapshot sets the sequence exactly, so a report that
  // came in after it began and is newer than it must not be lost.
  const readsOutRef = useRef(new Set<{ reported: number | null }>());
  const reportedDuringRef = useRef(new WeakMap<LabelsResult, number>());
  // When Voxint last checked this recording's voices, kept current with
  // every answer that carries it: "Why no match?" dates its reason from it.
  const [matchedRosterAt, setMatchedRosterAt] = useState<string | null>(initialMatchedRosterAt);
  // What a re-match changed, said once in a polite live region, and the
  // cards it changed, ringed for a moment.
  const [rematchText, setRematchText] = useState<string | null>(null);
  const [rematchCards, setRematchCards] = useState<readonly string[]>([]);

  // `keepUndo` leaves the undo toast up: a refetch after a refused undo must
  // not clear the toast that explains the refusal. `background`: nothing the
  // operator did asked for these labels (a re-match, a refused write), so a
  // merge suggestion that still holds for them stays. `refused`: a write was
  // refused for them, and the notice says nothing was saved. `whole`: a
  // fresh whole-run read, whose sequence is taken exactly. `superseded`: a
  // write that landed but whose answer was overtaken by newer labels (the run
  // is being read again): only its undo is taken.
  const onLabelsChanged = useCallback(
    (
      result: LabelsResult,
      {
        keepUndo = false,
        background = false,
        refused = false,
        whole = false,
        superseded = false,
      }: {
        keepUndo?: boolean; background?: boolean; refused?: boolean; whole?: boolean; superseded?: boolean;
      } = {},
    ) => {
      if (superseded) {
        if (!keepUndo && result.undo) setUndoInfo(result.undo);
        return;
      }
      const seq = seqOf(result);
      // Older than the labels on screen: never adopted over them. Only a
      // whole-run read may move the sequence down, so ask for one.
      if (seq !== null && seq < rematchSeenRef.current && !whole) {
        resyncRef.current();
        return;
      }
      labelsAdoptedRef.current += 1;
      generationRef.current += 1;
      if (whole) {
        reconcileFailedRef.current = false;
        setReconcileFailed(false);
      }
      const before = labelStatesRef.current;
      const changedLabels = new Set<string>();
      for (const newLs of result.labels) {
        const oldLs = before.find((ls) => ls.label === newLs.label);
        if (!oldLs || oldLs.speakerId !== newLs.speakerId || oldLs.resolution !== newLs.resolution) {
          changedLabels.add(newLs.label);
        }
      }
      // A suggestion stays through a background adoption only while every
      // voice in it still qualifies (#935): a re-match can move a voice's
      // cosine match without touching its speaker.
      setMergeSuggestion((prev) =>
        background && prev && suggestionHolds(prev, result.labels) ? prev : null,
      );
      if (changedLabels.size > 0) setHighlightLabels(changedLabels);
      const newer = seq !== null && seq > rematchSeenRef.current;
      if (seq !== null) {
        rematchSeenRef.current = whole ? seq : Math.max(rematchSeenRef.current, seq);
        setLatest(seq, whole);
        // A newer sequence reported while this whole read was out: keep it,
        // and read again.
        const reported = whole ? reportedDuringRef.current.get(result) : undefined;
        if (reported !== undefined && reported > seq) {
          setLatest(reported);
          resyncRef.current();
        }
      }
      if (result.matchedRosterAt !== undefined) setMatchedRosterAt(result.matchedRosterAt);
      if (newer || refused) {
        const notice = rematchNotice(before, result.labels, { refused });
        if (notice !== null) {
          setRematchText(notice);
          setRematchCards(rematchChanges(before, result.labels).map((change) => change.label));
        }
      }

      setSegments(result.segments);
      setProgress(result.progress);
      labelStatesRef.current = result.labels;
      setLabelStates(result.labels);
      if (!keepUndo) setUndoInfo(result.undo ?? null);
      if (result.speakers) {
        setSpeakers((prev) => {
          const incoming = result.speakers!;
          const incomingIds = new Set(incoming.map((s) => s.id));
          const kept = prev
            .filter((s) => incomingIds.has(s.id))
            .map((s) => {
              const fresh = incoming.find((i) => i.id === s.id);
              return fresh
                ? { ...s, displayName: fresh.displayName, placeholder: fresh.placeholder }
                : s;
            });
          const keptIds = new Set(kept.map((s) => s.id));
          const added = incoming.filter((s) => !keptIds.has(s.id));
          return [...kept, ...added];
        });
      }
      void reloadAnnotationsRef.current?.();
      void refreshMarksRef.current();
    },
    [setSegments, setProgress, setLatest],
  );

  // The whole run's labels, bound to the claim and generation they were asked
  // under: "overtaken" when a claim or an adoption overtook them, "failed" on
  // failure.
  const readRunLabels = useCallback(async (): Promise<LabelsResult | "overtaken" | "failed"> => {
    const tok = reviewTokenRef.current;
    const generation = generationRef.current;
    const out = { reported: null as number | null };
    readsOutRef.current.add(out);
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), UNDO_REFETCH_TIMEOUT_MS);
    try {
      const res = await apiFetch(`/review/${runId}/labels`, {
        headers: { accept: "application/json" },
        cache: "no-store",
        signal: controller.signal,
      });
      const result = (await res.json()) as LabelsResult;
      if (reviewTokenRef.current !== tok || generationRef.current !== generation) return "overtaken";
      if (out.reported !== null) reportedDuringRef.current.set(result, out.reported);
      return result;
    } catch (err) {
      if (reviewTokenRef.current !== tok || generationRef.current !== generation) return "overtaken";
      console.warn("Could not read this recording's voices again", err);
      return "failed";
    } finally {
      readsOutRef.current.delete(out);
      clearTimeout(timer);
    }
  }, [runId]);
  // The same, null unless it can be adopted.
  const fetchRunLabels = useCallback(async (): Promise<LabelsResult | null> => {
    const read = await readRunLabels();
    return typeof read === "string" ? null : read;
  }, [readRunLabels]);

  // After a refused undo (issue #718) the scope was re-ruled elsewhere, so this
  // editor is stale. Adopt the whole run from the server. The undo toast holds
  // the editor write guard until this settles, so the request is time-boxed. On
  // failure the editor stays as it was until the next write or reload; the
  // toast already says the undo did not apply. Never rejects. Bound to the
  // claim and generation it was asked under (#935).
  const refetchAfterUndoConflict = useCallback(async () => {
    const result = await fetchRunLabels();
    if (!result) return;
    // The refused action's "Assigned to …" announcement no longer holds.
    setAssignStatus(null);
    onLabelsChanged(result, { keepUndo: true, whole: true });
  }, [fetchRunLabels, onLabelsChanged]);

  // After a claim, the labels are read again, and writes stay off until a
  // fresh adoption lands: another tab's rulings need not move the sequence,
  // so the server cannot refuse every write against the old labels.
  claimSyncRef.current = async () => {
    const fresh = await fetchRunLabels();
    if (!fresh) return false;
    onLabelsChanged(fresh, { keepUndo: true, background: true, whole: true });
    return true;
  };

  // A re-match moved the run: read it again under the write guard, as the
  // undo refetch does. A write in flight defers it until the guard frees.
  // `force`: read even without a newer sequence (an answer older than the
  // labels on screen, or one dropped for an earlier generation).
  const syncWantedRef = useRef<"no" | "newer" | "force">("no");
  const syncRun = useCallback(async ({ force = false }: { force?: boolean } = {}) => {
    if (busyRef.current) {
      if (force || syncWantedRef.current === "no") syncWantedRef.current = force ? "force" : "newer";
      return;
    }
    // A read that failed is owed until one is adopted (#935).
    const wanted = force || syncWantedRef.current === "force" || reconcileFailedRef.current;
    syncWantedRef.current = "no";
    if (!wanted && latestSeqRef.current <= rematchSeenRef.current) return;
    busyRef.current = true;
    setBusy(true);
    const tok = reviewTokenRef.current;
    try {
      const read = await readRunLabels();
      if (read === "overtaken") {
        // Newer labels were adopted while it was out: not a failure, but
        // still owed, so it is read again once the guard frees. (A new claim
        // reads the run itself.)
        if (reviewTokenRef.current === tok) syncWantedRef.current = "force";
      } else if (read === "failed") {
        // Owed until one is adopted; retried at the next heartbeat.
        reconcileFailedRef.current = true;
        setReconcileFailed(true);
      } else {
        const refused = refusalOwedRef.current;
        refusalOwedRef.current = false;
        onLabelsChanged(read, { keepUndo: true, background: true, whole: true, refused });
      }
    } finally {
      busyRef.current = false;
      setBusy(false);
    }
  }, [busyRef, setBusy, readRunLabels, onLabelsChanged]);
  useEffect(() => {
    if (!busy && syncWantedRef.current !== "no") void syncRun();
  }, [busy, syncRun]);
  resyncRef.current = (options) => {
    if (options?.refused) refusalOwedRef.current = true;
    void syncRun({ force: true });
  };
  // An answer that carries the run's sequence but no labels to adopt (the
  // heartbeat, a text save, a verify, a split, a relabel).
  const noteSeq = useCallback(
    (seq: unknown) => {
      if (typeof seq !== "number") return;
      for (const out of readsOutRef.current) {
        out.reported = out.reported === null ? seq : Math.max(out.reported, seq);
      }
      // A read still owed is tried again, whatever the sequence.
      if (reconcileFailedRef.current) {
        if (seq > rematchSeenRef.current) setLatest(seq);
        void syncRun({ force: true });
        return;
      }
      if (seq === rematchSeenRef.current) return;
      // A lower one: the server's went down (a restore); only a whole read
      // may take it.
      if (seq < rematchSeenRef.current) {
        void syncRun({ force: true });
        return;
      }
      setLatest(seq);
      void syncRun();
    },
    [setLatest, syncRun],
  );
  heartbeatNoteRef.current = (data: unknown) => {
    if (data && typeof data === "object" && "matchedRosterAt" in data) {
      const at = (data as { matchedRosterAt: unknown }).matchedRosterAt;
      if (typeof at === "string" || at === null) setMatchedRosterAt(at);
    }
    noteSeq(seqOf(data));
  };
  // Stable for the editor's life: every member reads refs or stable callbacks.
  const rematchChannel = useMemo<RematchChannel>(
    () => ({
      seen: () => rematchSeenRef.current,
      latest: () => latestSeqRef.current,
      subscribe: subscribeLatest,
      token: () => reviewTokenRef.current,
      generation: () => generationRef.current,
      adopt: (result, { refused, whole }) =>
        onLabelsChanged(result, { keepUndo: true, background: true, refused, whole }),
      fetchLabels: fetchRunLabels,
      note: noteSeq,
      resync: (options) => resyncRef.current(options),
    }),
    [subscribeLatest, onLabelsChanged, fetchRunLabels, noteSeq],
  );
  // A write that landed but was overtaken keeps its undo (#935); its stale
  // body is not applied, and the run is read again to show it.
  const keepLandedUndo = useCallback((landed: unknown) => {
    const undo = (landed as { undo?: LabelsResult["undo"] } | null)?.undo;
    if (undo) setUndoInfo(undo);
  }, []);
  const postForm = useFormPost(
    reviewToken, writable, markClaimLost, setError, rematchChannel, reconcileFailed, keepLandedUndo,
  );
  // Speaker writes also wait for a whole-run read the editor owes (#935).
  const speakerWritable = writable && !reconcileFailed;
  // Ring the cards a re-match changed, without moving focus.
  useEffect(() => {
    if (rematchCards.length === 0) return;
    const cards = rematchCards
      .map((label) => document.getElementById(voiceCardId(label)))
      .filter((card): card is HTMLElement => card !== null);
    for (const card of cards) card.classList.add(JUMPED_CLASS);
    const timeout = setTimeout(() => {
      for (const card of cards) card.classList.remove(JUMPED_CLASS);
      setRematchCards([]);
    }, REMATCH_RING_MS);
    return () => {
      clearTimeout(timeout);
      for (const card of cards) card.classList.remove(JUMPED_CLASS);
    };
  }, [rematchCards]);

  const current =
    cursor >= 0 && cursor < segments.length ? segments[cursor] : null;
  currentRef.current = current;
  const focusParentId = current?.sourceSegmentId ?? null;
  const desiredMarksFocus = cleanupMode && writable ? focusParentId : null;
  useLayoutEffect(() => {
    // Record the latest committed focus before a POST can settle. The hook
    // owns deferral and settlement; busy state is only for rendering controls.
    requestMarksFocus(desiredMarksFocus);
  }, [desiredMarksFocus, requestMarksFocus]);
  useEffect(() => {
    setSaveNotice(null);
  }, [current?.segmentId]);
  const marksByLine = useMemo(() => marksSnapshot
    ? wordMarksByLine(segments, marksSnapshot.payload) : undefined, [segments, marksSnapshot]);
  const staleByLine = useMemo(() => marksSnapshot
    ? staleMarksByLine(segments, marksSnapshot.payload) : undefined, [segments, marksSnapshot]);
  // The split notes follow the editor's downloads, which apply the marks.
  const exportTurnsByLine = useMemo(() => marksSnapshot
    ? markedExportTurnsByLine(segments, marksSnapshot.payload) : undefined, [segments, marksSnapshot]);
  // The download menu's "Remove filler words" switch (#880) is inert server
  // markup until the island reveals and wires it.
  useEffect(() => wireFillerSwitch() ?? undefined, []);
  useEffect(() => {
    // The server-rendered download menu (#872) says how many marked words its
    // downloads leave out; keep that note current as marks change here.
    if (!marksSnapshot) return;
    const { omitted, stale } = markedWordCounts(marksSnapshot.payload);
    syncMenuNote("export-marks-note", (canEdit) => downloadMarksNote(omitted, canEdit));
    syncMenuNote("export-marks-stale", (canEdit) => staleMarksNote(stale, canEdit));
  }, [marksSnapshot]);
  const cleanupEmission = marksSnapshot?.focus === focusParentId ? marksByLine?.get(cursor) : undefined;
  // The current line carries clean-up marks (current or stale), which undoing
  // an edit can clear (review L3).
  const lineHasMarks =
    (marksByLine?.get(cursor)?.units.some((unit) => unit.mark != null) ?? false) ||
    (staleByLine?.get(cursor)?.length ?? 0) > 0;
  const cleanupLine = emissionKey(focusParentId, current?.wordStart ?? null);
  const focusedUnit = selectedUnit?.line === cleanupLine
    ? cleanupEmission?.units.find((u) => u.start === selectedUnit.start && u.end === selectedUnit.end) : undefined;
  const focusedUnitRef = useRef(focusedUnit);
  focusedUnitRef.current = focusedUnit;
  const onFocusUnit = useCallback((unit: WordMarkUnit) => {
    // A focus event and a shortcut can arrive before the next render.
    focusedUnitRef.current = unit;
    setSelectedUnit({ line: cleanupLine, start: unit.start, end: unit.end });
  }, [cleanupLine]);
  const exitCleanup = useCallback(() => {
    const active = document.activeElement;
    if (active instanceof HTMLElement && active.closest('.tp-cleanup-word, [aria-label="Clean-up mode"], [data-cleanup-toggle]')) {
      playerRef.current?.focusCursorRow();
    }
    setCleanupMode(false);
  }, []);
  const toggleCleanup = useCallback(() => {
    if (!writable) return;
    if (cleanupMode) exitCleanup();
    else setCleanupMode(true);
    setSplitMode(false);
  }, [writable, cleanupMode, exitCleanup]);
  // A silent voice's "Split this line" (audit B3): move to the line it sits in
  // and open split mode there, with the word nearest its boundary marked. The
  // operator still picks the cut; nothing is written until they do.
  const splitVoiceLine = useCallback(
    (label: string) => {
      const silent = silentVoices.get(label);
      if (!writable || !silent || silent.hostIndex == null || !silent.hostSplittable) return;
      const host = segments[silent.hostIndex];
      if (!host?.sourceSegmentId) return;
      if (!select(silent.hostIndex)) return;
      exitCleanup();
      setSplitTarget({ sourceSegmentId: host.sourceSegmentId, boundary: silent.boundary });
      setSplitMode(true);
      // select() moves the cursor without scrolling; bring the line on screen
      // so the operator sees where split mode opened.
      playerRef.current?.revealSegment(silent.hostIndex);
    },
    [writable, silentVoices, segments, select, exitCleanup],
  );
  useEffect(() => {
    if (!splitMode) setSplitTarget(null);
  }, [splitMode]);
  const writeWordMark = useCallback(async (segmentId: string, start: number, end: number, action: WordMarkAction, word?: string) => {
    if (!writable || busyRef.current) return;
    busyRef.current = true;
    setBusy(true);
    setError(null);
    const request = beginMarksWrite();
    let success = false;
    try {
      const result = await postForm<WordMarksResult>(`/review/${runId}/segments/${segmentId}/word-marks`, {
        nonce: makeNonce(), action, start: String(start), end: String(end),
      });
      if (!result) return;
      adoptMarks(result, segmentId, request);
      success = true;
      if (result.undo) {
        markUndoFocus.current = segmentId;
        const summary = word ? wordMarkUndoText(action, word) : null;
        setUndoInfo(summary ? { ...result.undo, summary } : result.undo);
      }
    } finally {
      busyRef.current = false;
      setBusy(false);
      finishMarksWrite(success);
    }
  }, [writable, busyRef, setBusy, beginMarksWrite, finishMarksWrite, adoptMarks, postForm, runId]);
  const actOnUnit = useCallback((key: "f" | "o" | "clear") => {
    const unit = focusedUnitRef.current;
    if (!unit || focusParentId === null) return;
    // The word as the line shows it, for the toast (#893).
    const word = Array.from(currentRef.current?.text ?? "").slice(unit.from, unit.to).join("").trim();
    if (key === "clear") {
      if (unit.mark) void writeWordMark(focusParentId, unit.start, unit.end, "clear", word);
      return;
    }
    const choice = toggleWordMark(unit, key, marksSnapshot?.payload.detectionError ?? null);
    if (choice.error) setError(choice.error);
    else if (choice.action) void writeWordMark(focusParentId, unit.start, unit.end, choice.action, word);
  }, [focusParentId, writeWordMark, marksSnapshot]);
  const pieceCount = siblingCount(segments, focusParentId);
  const isSplitParent = pieceCount > 1;
  // A line of three or more parts joins one boundary at a time ("Join with
  // the line above"), or every part at once after a confirm.
  const manyParts = pieceCount > 2;
  // A two-part line's only cut: its Join control joins just that cut, the same
  // request (and key) as the split's undo toast. A line shown whole (its text
  // changed after the split) has no derivable cut and joins every cut.
  const onlyCut = pieceCount === 2
    ? segments.find((s) => s.sourceSegmentId === focusParentId && (s.wordStart ?? 0) > 0)
      ?.wordStart ?? undefined
    : undefined;
  // A line that still has an active cut but renders whole: its text was
  // re-enhanced after the split, so its words no longer derive pieces
  // (issue #833). It is still split for editing, and can be joined.
  const stuckSplit = !isSplitParent && current?.splitRevision != null;
  const splitLine = isSplitParent || stuckSplit;
  const lastPiece = isLastPiece(segments, cursor);
  // Never the raw diarization label (audit P3): fall back to the voice's
  // display name from the label states.
  const speakerDisplayName =
    current?.speaker?.trim() ||
    (current?.label != null
      ? labelStates.find((ls) => ls.label === current.label)?.displayName?.trim()
      : undefined) ||
    "Unknown speaker";

  // What the edit box last loaded, so a change to the current line's text
  // (a whole-run result adopted from the rail, an undo or a refetch) can tell
  // an unsaved edit from an untouched box (issue #726).
  const loadedRef = useRef<{ segmentId: string | null; text: string }>({
    segmentId: null,
    text: "",
  });
  useEffect(() => {
    const segmentId = current?.segmentId ?? null;
    const text = current?.text ?? "";
    const loaded = loadedRef.current;
    loadedRef.current = { segmentId, text };
    const edit = editTextRef.current;
    const sameLine = segmentId !== null && segmentId === loaded.segmentId;
    // saveEdit records the saved text first, so the box's own save lands here
    // as no change and never reads as an edit overtaken by new text.
    const ownSave = sameLine && text === loaded.text;
    if (sameLine && !ownSave && edit !== loaded.text && edit !== text) {
      // Same line, new text, unsaved edit: keep the edit. Verify still warns
      // before discarding it, and saving replaces the new text with it.
      setEditOvertaken(true);
      return;
    }
    if (!ownSave) {
      setEditText(text);
      // An undo, a refetch or another tab changed the text: "Saved." no longer
      // describes what the line shows.
      setSaveNotice(null);
    }
    setEditOvertaken(false);
    setConfirmDiscard(false);
    setConfirmJoinAll(false);
    setAssignStatus(lineStatusRef.current);
    lineStatusRef.current = null;
    setVoiceNotice(null);
    setHeldKeyNote(null);
    setMergeSuggestion(null);
    setProvOpen(false);
  }, [current?.segmentId, current?.text]);

  // Focus the cursor row only after KEYBOARD-driven navigation (not pointer
  // clicks, which should leave focus on the control the user operated).
  const keyboardNavRef = useRef(false);
  const prevCursorRef = useRef(cursor);
  useEffect(() => {
    if (cursor === prevCursorRef.current) return;
    prevCursorRef.current = cursor;
    if (!keyboardNavRef.current) return;
    keyboardNavRef.current = false;
    if (claimLost || confirmDiscardRef.current) return;
    if (document.activeElement === editRef.current) return;
    const frameId = requestAnimationFrame(() => {
      if (claimLost) return;
      // Cached split-child units focus before this frame. Keep that word focus
      // (and any form/dialog focus the operator chose while navigation settled).
      const active = document.activeElement;
      if (active instanceof HTMLElement && active.closest(
        'input, textarea, select, [contenteditable]:not([contenteditable="false"]), [role="dialog"], [aria-modal="true"], .tp-cleanup-word',
      )) return;
      playerRef.current?.focusCursorRow();
    });
    return () => cancelAnimationFrame(frameId);
  }, [cursor, claimLost]);

  // Verify and Save edit disable their buttons while they run, and Save edit
  // blurs the box, so focus can fall to <body> and strand a keyboard or
  // screen-reader user (#872). Once the write settles, put focus back on the
  // cursor's line (the next one after an advance), unless the operator has
  // focused something else meanwhile.
  //
  // The check runs after React commits the write's result, not in a frame
  // queued from the reply: that frame can run before the commit, while the
  // control that was used (a clicked cut word, #893 browser lane) is still on
  // the page, and focus then falls to <body> when the commit removes it. A
  // detached element counts as lost too. The frame after the commit checks
  // again, for a browser that moves focus off a removed control late.
  const [refocusRequest, setRefocusRequest] = useState(0);
  const refocusIfLost = useCallback(() => setRefocusRequest((n) => n + 1), []);
  useEffect(() => {
    if (refocusRequest === 0) return;
    const refocus = () => {
      const active = document.activeElement;
      if (active && active !== document.body && active.isConnected) return;
      playerRef.current?.focusCursorRow();
    };
    refocus();
    const frameId = requestAnimationFrame(refocus);
    return () => cancelAnimationFrame(frameId);
  }, [refocusRequest]);

  const postJson = useCallback(
    (
      path: string,
      body: Record<string, string>,
    ): Promise<SegmentPatchResult | null> =>
      postForm<SegmentPatchResult>(path, body),
    [postForm],
  );

  // A split's undo toast joins with the pieces token the editor shows now,
  // as the line's own Join controls do (slice 3): a verify since the split
  // doesn't make it stale, a part another tab changed does.
  const toastUndo = useMemo(() => {
    if (undoInfo?.kind !== "split") return null;
    const token = linePiecesToken(segments, undoInfo.segmentId);
    return token === null ? undoInfo : { ...undoInfo, piecesToken: token };
  }, [undoInfo, segments]);

  const verifyAndAdvance = useCallback(async () => {
    if (current?.segmentId == null || busyRef.current) return;
    // A split line is verified once, from its last piece (issue #833): on an
    // earlier piece this moves on to the next one, so every piece gets a listen
    // and nothing is marked verified that was not offered as the whole line.
    if (isSplitPiece(current) && !isLastPiece(segments, cursor)) {
      if (goTo(cursor + 1)) keyboardNavRef.current = true;
      return;
    }
    // A verify is a speaker write: it waits for a read the editor owes (#935).
    if (reconcileFailed) return;
    if (editDiffers(editText, current.text) && !confirmDiscard) {
      setConfirmDiscard(true);
      return;
    }
    busyRef.current = true;
    setBusy(true);
    setError(null);
    try {
      const index = cursor;
      const segmentId = current.segmentId;
      const edit = editText;
      const result = await postJson(
        `/review/${runId}/segments/${segmentId}/verify`,
        verifyFields(segments, current, true),
      );
      if (!result) return;
      const patched = applyResult(index, result);
      setConfirmDiscard(false);
      if (walkMode) {
        // Advance only from the verified line with the box as it was: a move
        // or typing during the verify belongs to the operator, and a warning
        // another move raised meanwhile is not consent for this advance.
        const next = nextTarget(patched, index + 1);
        const unchanged =
          currentRef.current?.segmentId === segmentId &&
          editTextRef.current === edit;
        if (next >= 0 && unchanged && goTo(next)) {
          keyboardNavRef.current = true;
        }
      }
    } finally {
      busyRef.current = false;
      setBusy(false);
      refocusIfLost();
    }
  }, [
    current,
    cursor,
    segments,
    editText,
    confirmDiscard,
    reconcileFailed,
    postJson,
    runId,
    applyResult,
    goTo,
    walkMode,
    busyRef,
    setBusy,
    refocusIfLost,
  ]);

  // Write the line's text: `submitted` is the new correction ("" reverts to
  // the words as first heard). The box takes the saved text only while it
  // still shows `shown`, so typing that went on during the write is kept.
  // True when the text was written. `confirm` says "Saved." once it is.
  const writeText = useCallback(async (submitted: string, shown: string, confirm = false): Promise<boolean> => {
    if (current?.segmentId == null || busyRef.current) return false;
    if (siblingCount(segments, current.sourceSegmentId) > 1) return false;
    busyRef.current = true;
    setBusy(true);
    setError(null);
    try {
      const index = cursor;
      const segmentId = current.segmentId;
      const result = await postJson(
        `/review/${runId}/segments/${segmentId}/text`,
        { text: submitted },
      );
      if (!result) return false;
      // Navigation stays live during a save, so touch the box only if it still
      // shows this line. Show what was saved unless the operator typed on: the
      // server can return other text than was typed (an empty box reverts to
      // the pipeline text).
      if (currentRef.current?.segmentId === segmentId) {
        loadedRef.current = { segmentId, text: result.text };
        if (editTextRef.current === shown) setEditText(result.text);
        // A save that leaves the line's text as it was never reruns the sync
        // effect, so clear the overtaken note here.
        setEditOvertaken(false);
        setConfirmDiscard(false);
        editRef.current?.blur();
        const cleared = marksClearedNotice(result.marksCleared ?? 0);
        setSaveNotice(confirm ? [SAVED_NOTICE, cleared].filter(Boolean).join(" ") : cleared);
      }
      applyResult(index, result, { supersedeProvenance: true });
      void reloadAnnotationsRef.current?.();
      void refreshMarksRef.current();
      return true;
    } finally {
      busyRef.current = false;
      setBusy(false);
      refocusIfLost();
    }
  }, [
    current,
    cursor,
    postJson,
    runId,
    applyResult,
    segments,
    busyRef,
    setBusy,
    refocusIfLost,
  ]);
  // The Save edit button is disabled while the box still holds the line's
  // text (ends trimmed, as the server compares it), so a stray tap as the
  // layout moves (a rail card closing on a phone, #935) writes nothing. The
  // keyboard save still sends it: saving the line's own text is how an
  // overtaken edit is settled.
  const editUnchanged = !editDiffers(editText, current?.text);
  const saveEdit = useCallback(async () => {
    await writeText(editText, editText, true);
  }, [writeText, editText]);
  // "Undo my edit so I can split" (#872): clear only the line's correction,
  // the same revert as saving an empty box. Split mode then reloads the words.
  // The button goes once the edit is undone, so focus moves to the split
  // status line instead of dropping to the page (review M3).
  const splitStatusRef = useRef<HTMLParagraphElement>(null);
  const undoEditForSplit = useCallback(async () => {
    // Only after a write: a refusal keeps the button, and focus on it.
    if (await writeText("", current?.text ?? "")) splitStatusRef.current?.focus();
  }, [writeText, current?.text]);

  const splitAt = useCallback(
    async (sourceSegmentId: string, wordIndex: number) => {
      if (busyRef.current) return;
      const cur = currentRef.current;
      if (cur && editDiffers(editTextRef.current, cur.text) && !confirmDiscardRef.current) {
        setConfirmDiscard(true);
        return;
      }
      busyRef.current = true;
      setBusy(true);
      setError(null);
      try {
        const result = await postForm<RelabelResult>(
          `/review/${runId}/segments/${sourceSegmentId}/split`,
          { word_index: String(wordIndex), nonce: makeNonce() },
        );
        if (!result) return;
        setConfirmDiscard(false);
        setSegments(result.segments);
        setProgress(result.progress);
        // A replayed split carries no undo; keep any toast that is still valid.
        if (result.undo) setUndoInfo(result.undo);
        void reloadAnnotationsRef.current?.();
        void refreshMarksRef.current();
        const targetIdx = result.segments.findIndex(
          (s) => s.sourceSegmentId === sourceSegmentId && s.reviewTarget,
        );
        setCursor(
          targetIdx >= 0
            ? targetIdx
            : Math.max(nextTarget(result.segments, 0), 0),
        );
        // The word that was clicked is gone with split mode: keep a keyboard
        // user on the line rather than at the top of the page (#893).
        refocusIfLost();
      } finally {
        busyRef.current = false;
        setBusy(false);
      }
    },
    [postForm, runId, busyRef, setBusy, setCursor, refocusIfLost, setSegments],
  );

  // True when the piece's speaker was written.
  const reassignChild = useCallback(
    async (seg: Segment, speakerId: string | null): Promise<boolean> => {
      if (busyRef.current) return false;
      if (
        seg.sourceSegmentId === null ||
        seg.wordStart === null ||
        seg.wordEnd === null
      )
        return false;
      busyRef.current = true;
      setBusy(true);
      setError(null);
      try {
        const body: Record<string, string> = {
          nonce: makeNonce(),
          action: speakerId === null ? "inherit" : "assign",
          start_word_index: String(seg.wordStart),
          end_word_index: String(seg.wordEnd),
        };
        if (speakerId !== null) body.speaker_id = speakerId;
        const result = await postForm<RelabelResult>(
          `/review/${runId}/segments/${seg.sourceSegmentId}/relabel`,
          body,
        );
        if (!result) return false;
        setSegments(result.segments);
        setProgress(result.progress);
        // A replay carries no undo; keep any toast that is still valid. Only
        // this piece changed, not the line (#893): say whose it is now, as the
        // transcript shows it.
        if (result.undo) {
          const piece = result.segments.find(
            (s) => s.sourceSegmentId === seg.sourceSegmentId && s.wordStart === seg.wordStart,
          );
          setUndoInfo(
            result.undo.kind === "relabel" && piece?.speaker
              ? { ...result.undo, summary: pieceUndoText(piece.speaker) }
              : result.undo,
          );
        }
        void reloadAnnotationsRef.current?.();
        void refreshMarksRef.current();
        return true;
      } finally {
        busyRef.current = false;
        setBusy(false);
      }
    },
    [postForm, runId, busyRef, setBusy, setSegments],
  );

  // Join the current piece's line back into one line (issue #833), or, with
  // `wordIndex`, only the cut before that word: the part joins the one above
  // it and the line's other parts stay. The same route and nonce as the
  // split's undo toast, so either control joins once. A refusal (the line
  // changed since) shows the reason and reloads the line.
  const joinLine = useCallback(async (wordIndex?: number) => {
    const cur = currentRef.current;
    if (busyRef.current || !claimCsrf || !cur) return;
    const lineId = cur.sourceSegmentId;
    const revision = cur.splitRevision;
    const piecesToken = cur.piecesToken;
    if (lineId == null || revision == null || piecesToken == null) return;
    setConfirmJoinAll(false);
    busyRef.current = true;
    setBusy(true);
    setError(null);
    try {
      const result = await postForm<LabelsResult & { joined?: boolean; recovered?: boolean }>(`/review/${runId}/undo/split`, {
        csrf_token: claimCsrf,
        segment_id: lineId,
        revision,
        pieces_token: piecesToken,
        nonce: joinNonce(revision, wordIndex ?? "all"),
        ...(wordIndex === undefined ? {} : { word_index: String(wordIndex) }),
      });
      if (!result) {
        lineStatusRef.current = null;
        await refetchAfterUndoConflict();
        return;
      }
      setUndoInfo((prev) =>
        prev?.kind === "split" && prev.segmentId === lineId ? null : prev,
      );
      const index = wordIndex === undefined
        ? lineIndex(result.segments, lineId)
        : pieceIndexAt(result.segments, lineId, wordIndex);
      // A replayed join after a re-split leaves the line split: say so rather
      // than announce a join that did not happen.
      const after = index >= 0 ? result.segments[index] : undefined;
      // A join that wrote something offers its undo (#880); the toast says it
      // joined and which speaker the line kept, so no status repeats it.
      // A one-boundary join that left other parts says it joined two parts.
      const partial = after != null && after.wordStart != null;
      const undo = result.joined && result.undo?.kind === "join"
        ? {
          ...result.undo,
          summary: joinUndoText(result.undo.speakerChange, partial ? "parts" : "line"),
        }
        : null;
      if (undo) setUndoInfo(undo);
      const status = undo
        ? null
        : result.joined
          ? partial
            ? "Joined with the line above."
            : result.recovered
              // Join all put back the edited parts of a line whose words
              // changed since the split (slice 3): there is no undo.
              ? "Joined back into one line with your edits. This join can't be undone."
              : "Joined back into one line."
          : "This line was split again in the meantime, so it was not joined.";
      // The line-change reset clears the status, so hand it over only when the
      // line's text changes; otherwise that reset never runs and it would leak.
      if (after && after.text !== cur.text) lineStatusRef.current = status;
      onLabelsChanged(result, { keepUndo: true });
      if (index >= 0) setCursor(index);
      if (!(after && after.text !== cur.text) && status) setAssignStatus(status);
      // The Join button is gone with the pieces: keep a keyboard user on the
      // line rather than at the top of the page (#880 browser lane).
      refocusIfLost();
    } finally {
      busyRef.current = false;
      setBusy(false);
    }
  }, [busyRef, setBusy, claimCsrf, postForm, runId, onLabelsChanged, refetchAfterUndoConflict, setCursor, refocusIfLost]);

  // True when the line's speaker was written.
  const reassignSegment = useCallback(
    async (speakerId: string | null, target: Segment | null = current): Promise<boolean> => {
      if (busyRef.current) return false;
      const targetParentId = target?.sourceSegmentId ?? null;
      if (targetParentId === null) return false;
      if (siblingCount(segments, targetParentId) > 1 || target?.splitRevision != null) {
        setError(SPLIT_LINE_ASSIGN_TEXT);
        return false;
      }
      busyRef.current = true;
      setBusy(true);
      setError(null);
      try {
        const body: Record<string, string> = {
          nonce: makeNonce(),
          action: speakerId === null ? "inherit" : "assign",
        };
        if (speakerId !== null) body.speaker_id = speakerId;
        const result = await postForm<RelabelResult>(
          `/review/${runId}/segments/${targetParentId}/relabel`,
          body,
        );
        if (!result) return false;
        setSegments(result.segments);
        setProgress(result.progress);
        // A replay carries no undo; keep any toast that is still valid.
        if (result.undo) setUndoInfo(result.undo);
        void reloadAnnotationsRef.current?.();
        void refreshMarksRef.current();
        // Name the speaker as the line now reads: an auto-saved voice reads
        // as its recording's label ("S5"), not its speakers-list name (#893).
        const shown = result.segments[lineIndex(result.segments, targetParentId)]?.speaker?.trim();
        const name = shown || speakers.find((s) => s.id === speakerId)?.displayName;
        setAssignStatus(
          speakerId === null
            ? "Reset to the detected speaker."
            : name != null
              ? `Assigned to ${name}.`
              : "Speaker assigned.",
        );
        return true;
      } finally {
        busyRef.current = false;
        setBusy(false);
      }
    },
    [postForm, runId, current, segments, speakers, busyRef, setBusy, setSegments],
  );

  // Give every line of a voice to a speaker (the popover's "All lines with
  // this voice"). True when it was written.
  const assignVoice = useCallback(
    async (label: string, speakerId: string, count: number, name?: string): Promise<boolean> => {
      if (busyRef.current) return false;
      busyRef.current = true;
      setBusy(true);
      setError(null);
      try {
        const result = await postForm<LabelsResult>(
          `/review/${runId}/labels/${encodeURIComponent(label)}/decision`,
          { nonce: makeNonce(), action: "assign", speaker_id: speakerId },
        );
        if (!result) return false;
        onLabelsChanged(result);
        const shown = name ?? speakers.find((speaker) => speaker.id === speakerId)?.displayName;
        const lines = `${count} ${count === 1 ? "line" : "lines"}`;
        setAssignStatus(shown ? `Assigned ${lines} to ${shown}.` : `Assigned ${lines}.`);
        setMergeSuggestion(findMergeCandidates(result.labels, label, speakerId));
        return true;
      } finally {
        busyRef.current = false;
        setBusy(false);
      }
    },
    [busyRef, setBusy, postForm, runId, onLabelsChanged, speakers],
  );

  const handlePopoverAssign = useCallback(async (speakerId: string, scope: "segment" | "label") => {
    if (!popoverTarget || !popoverSegment || !writable || busyRef.current) return;
    closePopover();
    if (scope === "segment") {
      // The relabel names its segment, so an unsaved edit can stay on its line.
      if (!hasUnsavedEdit()) setCursor(popoverTarget.segmentIndex);
      const isChild = popoverSegment.wordStart != null && popoverSegment.wordEnd != null;
      if (isChild) {
        await reassignChild(popoverSegment, speakerId);
      } else {
        await reassignSegment(speakerId, popoverSegment);
      }
      return;
    }
    if (!popoverSegment.label) return;
    await assignVoice(popoverSegment.label, speakerId, popoverResolution?.segmentCount ?? 0);
  }, [popoverTarget, popoverSegment, writable, busyRef, closePopover, hasUnsavedEdit, setCursor, reassignSegment, reassignChild, assignVoice, popoverResolution]);

  const handleRailAssignment = useCallback(
    (label: string, speakerId: string, freshLabels: LabelStateShape[]) => {
      const suggestion = findMergeCandidates(freshLabels, label, speakerId);
      setMergeSuggestion(suggestion);
    },
    [],
  );

  const dismissMergeSuggestion = useCallback(() => setMergeSuggestion(null), []);
  const handleMergeSuggestionMerged = useCallback(
    (data: LabelsResult, options?: { superseded?: boolean }) => {
      setMergeSuggestion(null);
      onLabelsChanged(data, { superseded: options?.superseded === true });
    },
    [onLabelsChanged],
  );

  const handlePopoverReset = useCallback(async (scope: "segment" | "label") => {
    if (!popoverTarget || !popoverSegment || !writable || busyRef.current) return;
    closePopover();
    if (scope === "label") {
      setError('Reset works only for "Just this line". Choose that, then reset.');
      return;
    }
    if (!hasUnsavedEdit()) setCursor(popoverTarget.segmentIndex);
    const isChild = popoverSegment.wordStart != null && popoverSegment.wordEnd != null;
    if (isChild) {
      await reassignChild(popoverSegment, null);
    } else {
      await reassignSegment(null, popoverSegment);
    }
  }, [popoverTarget, popoverSegment, writable, busyRef, closePopover, hasUnsavedEdit, setCursor, reassignSegment, reassignChild]);

  // The shared naming path (card, chip, popover): a "Voice N" rename shows a
  // confirm that names the other recordings first.
  const naming = useNamingFlow(runId, speakerWritable ? reviewToken : null, rematchChannel);
  const namingSubmit = naming.submit;

  // The shared naming path: the plan, any confirm step, then the write. The
  // adopted result on success, else null (the error is already shown).
  const runNamingResult = useCallback(
    async (
      planPath: string,
      path: string,
      fields: Record<string, string>,
      refuse?: (plan: NamingPlan) => string | null,
    ): Promise<LabelsResult | "taken" | "superseded" | null> => {
      if (!claimCsrf) {
        setError("Could not name this voice. Reload the page, then try again.");
        return null;
      }
      busyRef.current = true;
      setBusy(true);
      setError(null);
      try {
        const outcome = await namingSubmit(
          planPath, path, { ...fields, csrf_token: claimCsrf }, refuse,
        );
        if (outcome.kind === "done") {
          // Landed, but newer labels came first (#935): only its undo is
          // taken, and nothing may be chained onto its stale answer.
          if (outcome.superseded) {
            onLabelsChanged(outcome.data, { superseded: true });
            return "superseded";
          }
          onLabelsChanged(outcome.data);
          return outcome.data;
        }
        if (outcome.kind === "claim-lost") setClaimLost(true);
        if (outcome.kind === "taken" || outcome.kind === "error") setError(outcome.message);
        return outcome.kind === "taken" ? "taken" : null;
      } finally {
        busyRef.current = false;
        setBusy(false);
      }
    },
    // naming.submit, not naming: the hook returns a new object every render,
    // which would re-render every memoized transcript row (review L5).
    [claimCsrf, busyRef, setBusy, namingSubmit, onLabelsChanged],
  );
  const runNaming = useCallback(
    async (
      planPath: string,
      path: string,
      fields: Record<string, string>,
      refuse?: (plan: NamingPlan) => string | null,
    ): Promise<boolean> => {
      const result = await runNamingResult(planPath, path, fields, refuse);
      return result !== null && result !== "taken";
    },
    [runNamingResult],
  );

  // A line or split piece can only go to a roster speaker, so an unnamed
  // voice picked in its menu is named first, through the same path as the
  // card's Create (#872, #880), and `give` then hands the line or piece to the
  // new speaker. Two writes, each with its own undo; the toast left showing
  // is the second one's, so the status says the name stays. True once the
  // voice is named, so the name box closes even if the second write then
  // fails (its error shows, and the new speaker is in the menu to pick again).
  const nameVoiceThen = useCallback(
    async (
      label: string,
      name: string,
      what: string,
      menu: string,
      give: (speakerId: string, shown: string, voice: string, data: LabelsResult) => Promise<void>,
    ): Promise<boolean> => {
      if (!writable || busyRef.current) return false;
      const voice = labelStatesRef.current.find((state) => state.label === label)?.displayName ?? label;
      const path = `/labels/${encodeURIComponent(label)}`;
      const data = await runNamingResult(`${path}/name-plan`, `${path}/name`, { display_name: name });
      // A taken name closes the box: its message points at that person, whom
      // the menu lists (review L2).
      if (data === "taken") return true;
      if (!data) return false;
      // Named, but its answer was overtaken: the speaker it names may not be
      // on screen yet, so the line is given to no one until picked again.
      if (data === "superseded") {
        setError(
          `${voice} was named, but Voxint checked this recording again, so ${what} was not given to it. Choose ${name} in ${menu}.`,
        );
        return true;
      }
      const named = data.labels.find((state) => state.label === label);
      if (!named?.speakerId) {
        setError(`${voice} was named, but ${what} could not be given to it. Choose ${name} in ${menu}.`);
        return true;
      }
      await give(named.speakerId, named.speakerName ?? name, voice, data);
      return true;
    },
    [writable, busyRef, runNamingResult],
  );

  const nameVoiceForPiece = useCallback(
    (seg: Segment, label: string, name: string): Promise<boolean> =>
      nameVoiceThen(label, name, "this piece", "the piece's menu", async (speakerId, shown, voice, data) => {
        // The piece as the naming result renders it, else as it was.
        const piece =
          data.segments.find(
            (s) =>
              s.sourceSegmentId === seg.sourceSegmentId &&
              s.wordStart === seg.wordStart &&
              s.wordEnd === seg.wordEnd,
          ) ?? seg;
        // The toast says "This piece now reads <name>." (#893): the status
        // only adds what the undo does.
        if (await reassignChild(piece, speakerId)) {
          setAssignStatus(
            `Undo puts back the piece's earlier speaker; ${voice} keeps the name ${shown}.`,
          );
        }
      }),
    [nameVoiceThen, reassignChild],
  );

  // The whole line to an unnamed voice (#880): name it, then give it the
  // line. Picking the line's own voice only names it; the line already
  // follows that voice unless it has a speaker of its own.
  const nameVoiceForLine = useCallback(
    (line: Segment, label: string, name: string): Promise<boolean> =>
      nameVoiceThen(label, name, "this line", "the Assign speaker menu", async (speakerId, shown, voice, data) => {
        const after =
          data.segments.find((s) => s.sourceSegmentId === line.sourceSegmentId && s.wordStart == null) ??
          line;
        if (line.label === label && !overrideSpeakerId(after)) {
          setAssignStatus(`Named ${voice} ${shown}.`);
          return;
        }
        if (await reassignSegment(speakerId, after)) {
          setAssignStatus(
            `${shown} now has this line. Undo puts back the line's earlier speaker; ${voice} keeps the name ${shown}.`,
          );
        }
      }),
    [nameVoiceThen, reassignSegment],
  );

  // The popover's unnamed-voice choice, for its chosen scope (#880). "All
  // lines with this voice" gives the popover's voice to the new speaker;
  // picking the popover's own voice only names it.
  const handlePopoverNameVoice = useCallback(
    async (label: string, name: string, scope: "segment" | "label"): Promise<boolean> => {
      const seg = popoverSegment;
      if (!seg || !writable) return false;
      const isChild = seg.wordStart != null && seg.wordEnd != null;
      if (scope === "segment" && isChild) return nameVoiceForPiece(seg, label, name);
      if (scope === "segment") return nameVoiceForLine(seg, label, name);
      const own = seg.label;
      if (!own) return false;
      const count = popoverResolution?.segmentCount ?? 0;
      return nameVoiceThen(label, name, "these lines", "the speaker menu", async (speakerId, shown, voice) => {
        if (own === label) {
          setAssignStatus(`Named ${voice} ${shown}.`);
          return;
        }
        await assignVoice(own, speakerId, count, shown);
      });
    },
    [popoverSegment, writable, nameVoiceForPiece, nameVoiceForLine, nameVoiceThen, assignVoice, popoverResolution],
  );

  // The line menu's unnamed voice being named, or null (#880).
  const [lineNaming, setLineNaming] = useState<{ label: string; voice: string; line: Segment } | null>(null);
  // A choice in the line's "Assign speaker" menu or by its 1-9 key: a named
  // person is assigned at once; one of this recording's unnamed voices opens
  // the name box first.
  const chooseForLine = useCallback(
    (id: string) => {
      const label = unnamedVoiceLabel(id);
      if (label == null) {
        void reassignSegment(id);
        return;
      }
      const line = currentRef.current;
      if (!line || line.sourceSegmentId == null) return;
      if (siblingCount(segments, line.sourceSegmentId) > 1 || line.splitRevision != null) {
        setError(SPLIT_LINE_ASSIGN_TEXT);
        return;
      }
      setError(null);
      setLineNaming({ label, voice: unnamedVoiceName(pieceGroups, id), line });
    },
    [reassignSegment, segments, pieceGroups],
  );
  // The name box belongs to the line it was opened on.
  const currentLineId = current?.sourceSegmentId ?? null;
  useEffect(() => {
    setLineNaming((open) => (open && open.line.sourceSegmentId !== currentLineId ? null : open));
  }, [currentLineId]);
  const lineMenuRef = useRef<HTMLDivElement>(null);
  const refocusLineMenuRef = useRef(false);
  // True while the name box's own submit is out. Its naming step takes the
  // voice off the menu before the line's write ends, so the check below
  // waits for the submit, which closes the box itself (delta D1).
  const [lineSubmitting, setLineSubmitting] = useState(false);
  // A voice named or ruled elsewhere (its rail card, another tab) is no
  // longer a choice: its name box closes rather than re-rule it (review M1).
  useEffect(() => {
    if (lineSubmitting) return;
    setLineNaming((open) => {
      if (!open || lineChoices.some((choice) => choice.id === `voice:${open.label}` && !choice.unavailable)) {
        return open;
      }
      refocusLineMenuRef.current = true;
      return null;
    });
  }, [lineChoices, lineSubmitting]);
  const closeLineNaming = useCallback(() => {
    refocusLineMenuRef.current = true;
    setLineNaming(null);
  }, []);
  useEffect(() => {
    if (lineNaming == null && refocusLineMenuRef.current) {
      refocusLineMenuRef.current = false;
      lineMenuRef.current?.querySelector<HTMLButtonElement>(".speaker-combobox-trigger")?.focus();
    }
  }, [lineNaming]);

  // Whether a new name typed in the popover can save its voice as a new
  // person (#880): not when the voice has no voice sample.
  const popoverCanCreate = useMemo(() => {
    const state = popoverSegment?.label
      ? labelStates.find((ls) => ls.label === popoverSegment.label)
      : undefined;
    return state ? canSaveAsNewPerson(state, speakers) : true;
  }, [popoverSegment, labelStates, speakers]);

  const handlePopoverCreate = useCallback(async (
    name: string,
    scope: "segment" | "label",
  ): Promise<boolean> => {
    if (!popoverSegment?.label || !writable || busyRef.current) return false;
    // At "Just this line" the row was offered for a voice with no name yet
    // (createAtLine). If the server now plans otherwise (another tab named
    // the saved voice, say), naming would move a named person's lines to a
    // new one, so refuse rather than enroll.
    const label = popoverSegment.label;
    const state = labelStates.find((ls) => ls.label === label);
    const expected = speakers.some((sp) => sp.id === state?.speakerId && sp.placeholder)
      ? "name"
      : "enroll";
    // The plan must also still see the voice as the editor did: a second tab
    // on the same claim may have named it since.
    const shownSpeakerId = state?.speakerId ?? null;
    const refuse = scope === "segment"
      ? (plan: NamingPlan) => (plan.action === expected
          && (plan.currentSpeakerId ?? null) === shownSpeakerId
          ? null
          : "This voice was named meanwhile. Reload the editor to see its name. To give it a different name, choose All lines with this voice.")
      : undefined;
    // V1 naming always covers the entire label, regardless of selected scope.
    return runNaming(
      `/labels/${encodeURIComponent(label)}/name-plan`,
      `/labels/${encodeURIComponent(label)}/name`,
      { display_name: name },
      refuse,
    );
  }, [popoverSegment, writable, busyRef, runNaming, labelStates, speakers]);

  const handlePopoverRename = useCallback(async (newName: string) => {
    if (!popoverSpeakerId || !popoverSegment || !writable || busyRef.current) return;
    closePopover();
    // Renames the person everywhere, with history and an undo. An auto-saved
    // "Voice N" gets the confirm step first.
    // The label says which voice the popover was opened on: renaming a saved
    // "Voice N" from here names that voice, even when two voices share it.
    const fields: Record<string, string> = { display_name: newName };
    if (popoverSegment.label) fields.label = popoverSegment.label;
    const result = await runNamingResult(
      `/speakers/${encodeURIComponent(popoverSpeakerId)}/rename-plan`,
      `/speakers/${encodeURIComponent(popoverSpeakerId)}/rename`,
      fields,
    );
    if (result === null || result === "taken") return;
    // A first naming of a saved voice reads as naming (#935). A naming that
    // landed behind newer labels ("superseded") still landed.
    const undo = result === "superseded" ? undefined : result.undo;
    setAssignStatus(
      undo?.kind === "name" && undo.placeholder
        ? nameUndoText(undo)
        : `Renamed speaker to ${newName.trim()}.`,
    );
  }, [popoverSpeakerId, popoverSegment, writable, busyRef, closePopover, runNamingResult]);

  // Lazily fetch split words when split mode is engaged.
  useEffect(() => {
    if (!splitMode || !writable || focusParentId === null || splitLine) {
      setSplitData(null);
      return;
    }
    const parentId = focusParentId;
    setSplitData(null);
    const controller = new AbortController();
    void (async () => {
      try {
        const res = await apiFetch(
          `/review/${runId}/segments/${parentId}/words`,
          {
            headers: { accept: "application/json" },
            signal: controller.signal,
          },
        );
        const data = (await res.json()) as {
          splittable: boolean;
          reason: string | null;
          blockedBy?: string | null;
          words: SplitWord[];
        };
        if (!controller.signal.aborted) {
          setSplitData({
            segmentId: parentId,
            splittable: data.splittable,
            reason: data.reason,
            blockedBy: data.blockedBy ?? null,
            words: data.words,
          });
        }
      } catch (err) {
        if (controller.signal.aborted || (err as Error).name === "AbortError") {
          return;
        }
        setSplitData({
          segmentId: parentId,
          splittable: false,
          reason: "Could not load words for splitting.",
          blockedBy: null,
          words: [],
        });
      }
    })();
    return () => {
      controller.abort();
    };
  }, [splitMode, writable, focusParentId, splitLine, runId, current?.corrected]);

  const startTranslate = useCallback(async () => {
    if (translateBusyRef.current) return;
    if (!translate || !translateTarget) return;
    translateBusyRef.current = true;
    setTranslateError(null);
    setTranslateDone(false);
    setTranslatePhase("starting");
    try {
      const body = new URLSearchParams({
        csrf_token: translate.csrf,
        target_language: translateTarget,
      });
      const res = await apiFetch(`/runs/${runId}/translation/generate`, {
        method: "POST",
        headers: {
          Accept: "application/json",
          "Content-Type": "application/x-www-form-urlencoded",
        },
        body,
      });
      const data = (await res.json()) as {
        started: boolean;
        error: string | null;
      };
      if (data.started) {
        setTranslatePhase("started");
      } else {
        setTranslateError(data.error ?? "Translation could not start.");
        setTranslatePhase("error");
      }
    } catch (err) {
      setTranslateError(
        err instanceof ApiError ? err.detail : "Translation could not start.",
      );
      setTranslatePhase("error");
    } finally {
      translateBusyRef.current = false;
    }
  }, [translate, translateTarget, runId]);

  const translateJobId = translateState
    ? translateState.activeJobId
    : (translate?.activeJobId ?? null);

  const cancelTranslation = useCallback(async () => {
    if (translateBusyRef.current) return;
    if (!translateJobId || !translate?.csrfCancel) return;
    translateBusyRef.current = true;
    setTranslateError(null);
    try {
      const body = new URLSearchParams({ csrf_token: translate.csrfCancel });
      const res = await apiFetch(
        `/runs/${runId}/translation/${translateJobId}/cancel`,
        {
          method: "POST",
          headers: {
            Accept: "application/json",
            "Content-Type": "application/x-www-form-urlencoded",
          },
          body,
        },
      );
      const data = (await res.json()) as {
        cancelled: boolean;
        error?: string | null;
      };
      if (data.cancelled) {
        setTranslatePhase("idle");
      } else {
        setTranslateError(data.error ?? "Translation could not be cancelled.");
        setTranslatePhase("error");
      }
    } catch (err) {
      setTranslateError(
        err instanceof ApiError ? err.detail : "Translation could not be cancelled.",
      );
      setTranslatePhase("error");
    } finally {
      translateBusyRef.current = false;
    }
  }, [translate, translateJobId, runId]);

  useEffect(() => {
    if (translatePhase === "started" && translateState && !translateState.active) {
      if (jobEndedUnsuccessfully(translateState.jobStatus)) {
        const sentence =
          translateState.jobStatus === "cancelled"
            ? "Translation stopped before finishing because it was cancelled."
            : "Translation failed.";
        setTranslateError(
          translateState.jobError
            ? `${sentence} ${translateState.jobError}`
            : sentence,
        );
        setTranslatePhase("error");
      } else {
        setTranslateDone(true);
        setTranslatePhase("idle");
      }
    }
  }, [translatePhase, translateState]);

  useEffect(() => {
    if (assetState && !assetState.anyActive) {
      if (assetPollTrigger) setAssetPollTrigger(false);
      if (assetPollActive) setAssetPollActive(false);
    }
  }, [assetState, assetPollTrigger, assetPollActive]);

  const onAnnotationClaimLost = useCallback(() => setClaimLost(true), []);

  const {
    spansByLine: annotationSpans,
    staleLines: annotationStaleLines,
    captureSelection: annotationCapture,
    annotateFromKeyboard: annotateHotkey,
    reload: reloadAnnotations,
    toolbar: annotationToolbar,
    panel: annotationPanel,
  } = useAnnotations({
    runId,
    reviewToken,
    writable,
    rootRef: annotationRootRef,
    initialAnnotations,
    initialTags: initialAnnotationTags,
    limits: annotationLimits,
    tagCsrf,
    clipCsrf,
    onJump: jumpTo,
    onClaimLost: onAnnotationClaimLost,
  });
  useEffect(() => {
    reloadAnnotationsRef.current = reloadAnnotations;
  }, [reloadAnnotations]);

  // Global keymap — same pattern as ReviewStepper, plus `w` for walk-mode toggle.
  useEffect(() => {
    if (!writable) return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.defaultPrevented || event.isComposing || event.ctrlKey || event.metaKey || event.altKey) return;
      // A held key must not answer its own unsaved-edit warning: discarding
      // takes a second, deliberate press.
      if (event.repeat && hasUnsavedEdit()) return;
      if (helpOpenRef.current) return;
      if (popoverOpenRef.current) return;
      const el = event.target as HTMLElement | null;
      const tag = el?.tagName;
      if (
        tag === "INPUT" ||
        tag === "TEXTAREA" ||
        tag === "SELECT" ||
        el?.isContentEditable
      )
        return;
      // Word buttons are intentionally not form controls here: navigation and
      // verify stay available, and a cursor move fetches its new parent's units.
      switch (event.key.toLowerCase()) {
        case REVIEW_KEY.cleanup:
          event.preventDefault();
          toggleCleanup();
          break;
        case REVIEW_KEY.keepFiller:
        case REVIEW_KEY.omitWord:
          if (cleanupMode) {
            event.preventDefault();
            actOnUnit(event.key.toLowerCase() as "f" | "o");
          }
          break;
        case "escape":
          if (cleanupMode) {
            event.preventDefault();
            exitCleanup();
          }
          break;
        case REVIEW_KEY.verify:
          event.preventDefault();
          void verifyAndAdvance();
          break;
        case REVIEW_KEY.skip:
          event.preventDefault();
          // Arm the focus only for a move that went; jumpNext can land on
          // the current line, which never runs the focus effect to disarm it.
          if (jumpNext()) keyboardNavRef.current = true;
          setTimeout(() => { keyboardNavRef.current = false; }, 0);
          break;
        case REVIEW_KEY.replay:
          event.preventDefault();
          if (cursor >= 0) play(cursor);
          break;
        case REVIEW_KEY.edit:
          event.preventDefault();
          editRef.current?.focus();
          break;
        case REVIEW_KEY.next: {
          event.preventDefault();
          const next = Math.min(cursor + 1, segments.length - 1);
          if (next !== cursor && goTo(next)) keyboardNavRef.current = true;
          break;
        }
        case REVIEW_KEY.previous: {
          event.preventDefault();
          const prev = Math.max(cursor - 1, 0);
          if (prev !== cursor && goTo(prev)) keyboardNavRef.current = true;
          break;
        }
        case REVIEW_KEY.speaker:
        case SPEAKER_ALIAS: {
          event.preventDefault();
          const row = playerRef.current?.focusCursorRow();
          const btn = row?.querySelector<HTMLElement>(".tp-speaker-btn");
          if (btn) {
            btn.focus();
            handleSpeakerClick(cursor, btn.getBoundingClientRect());
          }
          break;
        }
        case REVIEW_KEY.resetSpeaker:
          event.preventDefault();
          void reassignSegment(null);
          break;
        case REVIEW_KEY.sameAsPrevious: {
          event.preventDefault();
          if (cursor <= 0) {
            setAssignStatus("No previous line to copy from.");
            break;
          }
          const prevSeg = segments[cursor - 1];
          if (!prevSeg?.label) {
            setAssignStatus("The previous line has no speaker to copy.");
            break;
          }
          const prevResolution = labelResolutions.get(prevSeg.label);
          const prevSpeakerId = overrideSpeakerId(prevSeg) ?? prevResolution?.speakerId ?? null;
          if (!prevSpeakerId) {
            setAssignStatus("The previous line has no assigned speaker.");
            break;
          }
          const target = segments[cursor];
          if (target && target.wordStart != null && target.wordEnd != null) {
            void reassignChild(target, prevSpeakerId);
          } else {
            void reassignSegment(prevSpeakerId);
          }
          break;
        }
        case REVIEW_KEY.help:
          event.preventDefault();
          setHelpOpen(true);
          break;
        case REVIEW_KEY.annotate:
          event.preventDefault();
          annotateHotkey();
          break;
        case REVIEW_KEY.walkMode:
          event.preventDefault();
          setWalkMode((on) => !on);
          break;
        default:
          if (
            event.key >= String(ASSIGN_DIGIT_MIN) &&
            event.key <= String(ASSIGN_DIGIT_MAX)
          ) {
            // The line menu's Nth row, as numbered there (#880).
            const choice = lineChoices[Number(event.key) - ASSIGN_DIGIT_MIN];
            if (choice) {
              event.preventDefault();
              // A row that only holds its number says why (delta D2).
              if (choice.unavailable) setHeldKeyNote(choice.unavailable);
              else chooseForLine(choice.id);
            }
          }
          break;
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => {
      window.removeEventListener("keydown", onKeyDown);
    };
  }, [
    writable,
    cleanupMode,
    toggleCleanup,
    exitCleanup,
    actOnUnit,
    hasUnsavedEdit,
    verifyAndAdvance,
    jumpNext,
    play,
    goTo,
    cursor,
    segments,
    reassignSegment,
    reassignChild,
    labelResolutions,
    lineChoices,
    chooseForLine,
    annotateHotkey,
    handleSpeakerClick,
  ]);

  // Download shortcut: separate from the writable-gated handler so it works
  // for read-only visitors too.
  useEffect(() => {
    const onExportKey = (event: KeyboardEvent) => {
      if (event.repeat || event.ctrlKey || event.metaKey || event.altKey) return;
      if (helpOpenRef.current) return;
      const el = event.target as HTMLElement | null;
      const tag = el?.tagName;
      if (
        tag === "INPUT" ||
        tag === "TEXTAREA" ||
        tag === "SELECT" ||
        el?.isContentEditable
      )
        return;
      if (event.key.toLowerCase() !== REVIEW_KEY.download) return;
      event.preventDefault();
      const menu = document.getElementById("export-menu");
      if (!menu) return;
      const details = menu.querySelector("details");
      if (details) {
        details.open = !details.open;
        const summary = details.querySelector("summary");
        if (summary) summary.focus({ preventScroll: true });
      }
      menu.scrollIntoView({ behavior: "smooth", block: "nearest" });
    };
    window.addEventListener("keydown", onExportKey);
    return () => window.removeEventListener("keydown", onExportKey);
  }, []);

  const done = progress.total > 0 && remaining === 0;
  // Stacked (a phone), the rail folds away all but one card that needs you
  // (#893); a jump to a folded card opens the rail first.
  const [showAllVoices, setShowAllVoices] = useState(false);
  const pendingVoiceCardRef = useRef<string | null>(null);
  // Bring a voice that needs you into view: its card in the rail, where it
  // can be heard and named (#872).
  const showVoiceCard = useCallback((label: string) => {
    const card = document.getElementById(voiceCardId(label));
    if (!card) {
      if (!showAllVoices && isStackedEditor() && needsYou.some((state) => state.label === label)) {
        pendingVoiceCardRef.current = label;
        setShowAllVoices(true);
      }
      return;
    }
    // Ring the card until focus leaves it: a plain :focus style would also
    // ring it on any click inside the card (programmatic focus after a click
    // does not match :focus-visible).
    card.classList.add(JUMPED_CLASS);
    card.addEventListener("blur", () => card.classList.remove(JUMPED_CLASS), { once: true });
    card.scrollIntoView({
      behavior: window.matchMedia?.("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth",
      block: "nearest",
    });
    card.focus({ preventScroll: true });
  }, [showAllVoices, needsYou]);
  useEffect(() => {
    const label = pendingVoiceCardRef.current;
    if (!showAllVoices || label === null) return;
    pendingVoiceCardRef.current = null;
    showVoiceCard(label);
  }, [showAllVoices, showVoiceCard]);
  // The folded rail's "Go to the lines" (#893): the cursor's line, focused.
  const goToLines = useCallback(() => {
    // revealSegment renders and centres the line; focus it once it is there.
    if (cursor >= 0) playerRef.current?.revealSegment(cursor);
    requestAnimationFrame(() => playerRef.current?.focusCursorRow());
  }, [cursor]);
  const lineCounts = useMemo(
    () => new Map([...labelResolutions].map(([label, entry]) => [label, entry.segmentCount])),
    [labelResolutions],
  );
  // What Start reviewing falls back to when no line shows a voice that needs you.
  const firstVoiceNeedingYou = needsYou[0] ?? null;
  // Auto-saved "Voice N" speakers: a voice resolved to one still has no name.
  const placeholderIds = useMemo(
    () => new Set(speakers.filter((speaker) => speaker.placeholder).map((speaker) => speaker.id)),
    [speakers],
  );
  // Voices matched or saved by themselves that still read "Voice N" (slice 10).
  // On a phone the rail sits below the transcript once nothing needs you, so a
  // line under the controls says they can be named and goes to the first one.
  const stackedLayout = useStackedEditor();
  const toName = useMemo(
    () => voicesToName(matched, owners, placeholderIds),
    [matched, owners, placeholderIds],
  );
  // The finish line's jump: a voice a line still shows, and only where the
  // operator can act on its card.
  const jumpVoice = writable ? (unfinished[0] ?? null) : null;
  // Shown with the lost-claim notice, since the edit box needs the claim.
  const lostClaimEdit =
    claimLost && current !== null && editDiffers(editText, current.text);

  return (
    <RematchContext.Provider value={rematchChannel}>
      <div
        ref={annotationRootRef}
        className={writable && walkMode ? "walk-active" : undefined}
      >
        {/* What a re-match changed (#935). Always rendered, so the line is
            announced when it appears. */}
        <div role="status" aria-live="polite" aria-atomic="true">
          {rematchText && (
            <p className="notice text-sm">
              {rematchText}{" "}
              <button type="button" className="underline" onClick={() => setRematchText(null)}>
                Dismiss
              </button>
            </p>
          )}
        </div>
        {claimSync === "failed" && !claimLost && (
          // Writes stay off until the voices are read again after a claim
          // (#935): they could otherwise land on voices another tab changed.
          <div role="alert" className="notice text-sm">
            <p>
              Could not load this recording&apos;s voices again.{" "}
              <button type="button" className="underline" onClick={() => void syncAfterClaim()}>
                Try again
              </button>
            </p>
          </div>
        )}
        {reconcileFailed && claimSync === "idle" && !claimLost && (
          // Speaker writes stay off until the voices are read again (#935).
          <div role="alert" className="notice text-sm">
            <p>
              Could not load this recording&apos;s voices again, so naming
              voices, giving lines to voices and verifying lines are paused.{" "}
              <button type="button" className="underline" onClick={() => void syncRun({ force: true })}>
                Try again
              </button>
            </p>
          </div>
        )}
        {claimLost && (
          <div role="alert" className="notice text-sm">
            {recordingGone ? (
              <p>
                This recording was permanently deleted, so nothing more can be
                saved here.
                {lostClaimEdit ? " Your unsaved edit is below if you want to copy it." : ""}
              </p>
            ) : (
            <p>
              Your claim expired or was taken over. Everything you already saved
              is safe.{" "}
              {lostClaimEdit
                ? "Your unsaved edit is below, and the editor stays on its line until you re-claim. Copy it, or "
                : ""}
              <button
                type="button"
                onClick={() => void claimForEditing()}
                disabled={claiming}
                className="underline"
              >
                {claiming
                  ? "Re-claiming…"
                  : lostClaimEdit
                    ? "re-claim to keep editing it"
                    : "Re-claim to continue editing"}
              </button>
              .
            </p>
            )}
            {lostClaimEdit && (
              // Read-only, not disabled, so the text can still be selected
              // and copied (issue #734).
              <textarea
                readOnly
                value={editText}
                rows={2}
                className="w-full text-sm"
                aria-label="Your unsaved edit"
              />
            )}
          </div>
        )}
        {!reviewToken && !claimLost && claimCsrf && (
          <div className="notice text-sm">
            Read-only view.{" "}
            <button
              type="button"
              onClick={() => void claimForEditing()}
              disabled={claiming}
              className="btn-primary"
            >
              {claiming ? "Claiming…" : "Claim for editing"}
            </button>
          </div>
        )}
        {error && !writable && (
          <p role="alert" className="notice text-sm">
            {error}
          </p>
        )}

        <p
          className="visually-hidden"
          aria-live="polite"
          aria-atomic="true"
        >
          {writable && current
            ? `Cursor on line at ${current.start.toFixed(1)} seconds, speaker ${speakerDisplayName}${(current.pieceVerified ?? current.verified) ? ", verified" : ""}${current.corrected ? ", edited" : ""}`
            : ""}
        </p>

        <section className="me-toolbar" aria-label="Editor controls">
          <div className="progress-wrap">
            <p aria-live="polite" aria-atomic="true">
              <strong>{progress.verified}</strong> of{" "}
              <strong>{progress.total}</strong> lines verified
              {done ? `. ${allLinesChecked(unfinished, placeholderIds)}` : ` · ${remaining} left`}
            </p>
            <span className="progress-track" aria-hidden="true">
              <span
                style={{
                  width: `${progress.total > 0 ? (progress.verified / progress.total) * 100 : 0}%`,
                }}
              />
            </span>
          </div>
          {writable && (
            <div className="me-actions">
              <button
                type="button"
                onClick={() => setWalkMode((on) => !on)}
                aria-pressed={walkMode}
                // A fixed name: aria-pressed already announces on or off.
                aria-label="Auto-advance"
                title="When on, verifying a line moves you to the next unchecked line and plays it. Turn it off to stay on the line you verified."
                className={
                  walkMode ? "me-walk-btn-active text-sm" : "text-sm"
                }
              >
                Auto-advance: {walkMode ? "on" : "off"} {chip(REVIEW_KEY.walkMode)}
              </button>
              <button
                type="button"
                onClick={() => { setSplitMode((on) => !on); exitCleanup(); }}
                aria-pressed={splitMode}
                // A line still split whose pieces can't be shown has no words to
                // cut; leaving split mode stays possible.
                disabled={!splitMode && stuckSplit}
                className="text-sm"
              >
                {splitMode ? "Exit split mode" : "Split"}
              </button>
              <button type="button" onClick={toggleCleanup} data-cleanup-toggle aria-pressed={cleanupMode} className="text-sm">
                {cleanupMode ? "Exit clean-up" : "Clean up"} {chip(REVIEW_KEY.cleanup)}
              </button>
              <button
                type="button"
                onClick={() => setHelpOpen(true)}
                aria-haspopup="dialog"
                className="text-sm"
              >
                Shortcuts {chip(REVIEW_KEY.help)}
              </button>
              {annotationToolbar}
            </div>
          )}
          {/* Always mounted, so a screen reader hears "Saved." on the first save too. */}
          <p role="status" className={saveNotice ? "text-sm" : "visually-hidden"}>{saveNotice}</p>
          {writable && marksSnapshot?.payload.detectionError && <p role="note" className="text-sm">
            Filler detection is unavailable: {marksSnapshot.payload.detectionError} You can still omit words, clear marks and undo.
          </p>}
          {cleanupMode && writable && <div className="me-actions text-sm" role="region" aria-label="Clean-up mode">
            {/* #872: say what Keep and Omit do, and how to use them by touch. */}
            {/* Its own block (#880), so a line's refusal below never runs on
                into the last sentence. */}
            <span data-cleanup-help style={{ display: "block" }}>
              Clean-up mode. {coarsePointer ? "Tap" : "Choose"} a word. <strong>Omit</strong> leaves a word out
              of your reviewed downloads. <strong>Keep</strong> keeps an underlined filler word in, which
              only matters when you remove filler words. The saved transcript does not change.
              {coarsePointer ? (
                <> Tap <strong>Done</strong> when you are finished.</>
              ) : (
                <>
                  {" "}Keys: <kbd>{REVIEW_KEY.keepFiller}</kbd> keep, <kbd>{REVIEW_KEY.omitWord}</kbd> omit,
                  {" "}<kbd>←</kbd> / <kbd>→</kbd> or <kbd>Tab</kbd> move between words, <kbd>Escape</kbd> done.
                </>
              )}
            </span>
            {!cleanupEmission && <span role="status" style={{ display: "block" }}>{focusParentId === null
              ? "This line has no recorded words to mark."
              : marksLoadError ? "Could not load words. Exit and re-enter clean-up mode to try again." : "Loading words…"}</span>}
            {cleanupEmission && !cleanupEmission.markable && <span role="status" style={{ display: "block" }}>{cleanupEmission.reason}</span>}
            <button type="button" disabled={busy || !focusedUnit} onClick={() => actOnUnit("f")}>Keep {chip(REVIEW_KEY.keepFiller)}</button>
            <button type="button" disabled={busy || !focusedUnit} onClick={() => actOnUnit("o")}>Omit {chip(REVIEW_KEY.omitWord)}</button>
            <button type="button" disabled={busy || !focusedUnit?.mark} onClick={() => actOnUnit("clear")}>Clear</button>
            <button type="button" onClick={exitCleanup}>Done {chip("Escape")}</button>
          </div>}
          {translate &&
            (translatePhase === "idle" ? (
              <div className="me-actions">
                <select
                  aria-label="Translation language"
                  value={translateTarget}
                  onChange={(event) => setTranslateTarget(event.target.value)}
                  className="text-sm"
                >
                  <option value="" disabled>
                    Select a language
                  </option>
                  {translate.languageOptions.map(({ code, name }) => (
                    <option key={code} value={code}>
                      {name}
                    </option>
                  ))}
                </select>
                <button
                  type="button"
                  onClick={() => void startTranslate()}
                  disabled={!translateTarget}
                  className="text-sm"
                >
                  {translate.hasTranslation || translateDone ? "Re-translate" : "Translate"}
                </button>
                {translateDone && (
                  <span role="status" className="muted text-sm">
                    Translated. Download it from the Download transcript menu in the{" "}
                    <a href={translate.transcriptUrl}>reading view</a>.
                  </span>
                )}
              </div>
            ) : translatePhase === "starting" ? (
              <span className="muted text-sm">Starting translation…</span>
            ) : translatePhase === "started" ? (
              <span className="muted text-sm">
                {translateState?.jobStatus
                  ? `Translating (${translateState.jobStatus})…`
                  : "Translation started."}{" "}
                When it finishes, download it from the Download transcript menu in the{" "}
                <a href={translate.transcriptUrl}>reading view</a>.
                {translateJobId && translate.csrfCancel && (
                  <>
                    {" "}
                    <button
                      type="button"
                      onClick={() => void cancelTranslation()}
                      className="text-sm"
                    >
                      Cancel
                    </button>
                  </>
                )}
              </span>
            ) : (
              <span role="alert" className="text-sm">
                {translateError}{" "}
                <button
                  type="button"
                  onClick={() => setTranslatePhase("idle")}
                  className="text-sm"
                >
                  Dismiss
                </button>
              </span>
            ))}
        </section>

        {writable && unresolvedCount > 0 && !done && (
          <div
            className="me-unresolved-banner"
            role="region"
            aria-label="Voices that need you"
            style={{
              padding: "0.5rem 0.75rem",
              background: "var(--surface-2)",
              color: "var(--ink-muted)",
              fontSize: "0.875rem",
            }}
          >
            <span aria-live="polite">
              {needsYouText(unresolvedCount)}
              {affectedLineCount > 0 &&
                `, in ${affectedLineCount} ${affectedLineCount === 1 ? "line" : "lines"}`}
            </span>{" · "}
            <button
              type="button"
              disabled={busy}
              onClick={(event) => {
                // Opens a speaker menu, as a line's speaker button does: keep
                // the click off the menu's outside-click listener, which the
                // browser attaches before the click reaches the document.
                event.stopPropagation();
                if (busyRef.current) return;
                // Stacked (a phone): the cards sit above the transcript, so go
                // to the first one rather than a line below them (#880).
                if (firstVoiceNeedingYou && isStackedEditor()) {
                  showVoiceCard(firstVoiceNeedingYou.label);
                  return;
                }
                // The first line that shows such a voice; a voice with no line
                // of its own is reached through its card.
                const index = ownedLineIndexes[0];
                if (index === undefined) {
                  if (firstVoiceNeedingYou) showVoiceCard(firstVoiceNeedingYou.label);
                  return;
                }
                if (goTo(index)) setPendingPopoverIndex(index);
              }}
              style={{
                padding: 0,
                border: 0,
                background: "none",
                color: "var(--accent)",
                font: "inherit",
                textDecoration: "underline",
                cursor: "pointer",
              }}
            >
              Start reviewing
            </button>
          </div>
        )}

        {writable && stackedLayout && unresolvedCount === 0 && toName.length > 0 && (
          <div
            className="me-unresolved-banner"
            role="region"
            aria-label="Voices with no name"
            style={{
              padding: "0.5rem 0.75rem",
              background: "var(--surface-2)",
              color: "var(--ink-muted)",
              fontSize: "0.875rem",
            }}
          >
            <span>
              {noNameYetText(toName.length)}. A name shows on {toName.length === 1 ? "its" : "their"}{" "}
              lines and downloads, here and in later recordings.
            </span>{" · "}
            <button
              type="button"
              disabled={busy}
              onClick={() => showVoiceCard(toName[0].label)}
              style={{
                padding: 0,
                border: 0,
                background: "none",
                color: "var(--accent)",
                font: "inherit",
                textDecoration: "underline",
                cursor: "pointer",
              }}
            >
              Name the voices
            </button>
          </div>
        )}

        {done && (
          <div className="review-done card-actions">
            {jumpVoice && (
              <button
                type="button"
                className="primary"
                onClick={() => showVoiceCard(jumpVoice.label)}
              >
                Go to {shownName(jumpVoice)}
              </button>
            )}
            <a
              className={jumpVoice ? undefined : "btn-primary"}
              href="#export-menu"
            >
              Download transcript
            </a>
            <a href="/media">Back to the library</a>
          </div>
        )}

        <div className="me-layout">
          <div className="lib-main">
            {writable && current && current.segmentId !== null && (
              <div className="me-segment-actions">
                <p className="me-segment-heading muted text-sm">
                  <span
                    className={`me-speaker-identity${current.paletteIndex != null ? ` spk-${current.paletteIndex}` : ""}`}
                  >
                    <strong>{speakerDisplayName}</strong>
                  </span>
                  <span>
                    Line at {current.start.toFixed(2)}s
                  </span>
                  {current.confidence != null &&
                    current.confidence < lowConfidenceThreshold && (
                      <span className="tp-uncertain-chip">uncertain</span>
                    )}
                  {(current.pieceVerified ?? current.verified) && (
                    <span className="spk-badge">verified</span>
                  )}
                  {current.corrected && (
                    <span className="spk-badge">edited</span>
                  )}
                  {current.corrections?.status === "shown" && (
                    <button
                      type="button"
                      onClick={() => setProvOpen((on) => !on)}
                      aria-expanded={provOpen}
                      aria-controls="editor-provenance-body"
                      className="tp-corrected-chip"
                      title="A correction rule changed words in this line automatically. Show what changed."
                    >
                      auto-corrected ({current.corrections.entries.length}){" "}
                      {provOpen ? "▾" : "▸"}
                    </button>
                  )}
                  {current.corrections?.status === "unavailable" && (
                    <span className="muted text-sm" role="note">
                      auto-corrected (a different version of Voxint made
                      this correction, so its details can't be shown)
                    </span>
                  )}
                </p>
                {current.corrections?.status === "shown" && (
                  <ul
                    id="editor-provenance-body"
                    hidden={!provOpen}
                    className="review-provenance-list text-sm my-1"
                  >
                    {current.corrections.entries.map((entry, i) => (
                      <li key={`${entry.id}-${i}`}>
                        {/* #880: what changed, in plain words; the rule that
                            did it stays as secondary detail. */}
                        {entry.to === ""
                          ? <>Removed &ldquo;{entry.from}&rdquo;</>
                          : <>Changed &ldquo;{entry.from}&rdquo; to &ldquo;{entry.to}&rdquo;</>}{" "}
                        <span
                          className="muted"
                          title={entry.resolved && entry.pack ? `From the ${entry.pack} corrections` : undefined}
                        >
                          (correction rule <code>{entry.id}</code>)
                        </span>
                      </li>
                    ))}
                  </ul>
                )}
                <ExportTurnsNote turns={markedExportTurns(current, marksSnapshot?.payload)} advice piece={isSplitPiece(current)} />
                <textarea
                  ref={editRef}
                  value={editText}
                  disabled={splitLine}
                  onChange={(e) => {
                    setEditText(e.target.value);
                    setConfirmDiscard(false);
                    // "Saved." no longer describes the box once it changes.
                    setSaveNotice(null);
                  }}
                  onKeyDown={(e) => {
                    if (isSaveEditChord(e) && !e.nativeEvent.isComposing) {
                      e.preventDefault();
                      void saveEdit();
                    } else if (e.key === "Escape") {
                      e.preventDefault();
                      editRef.current?.blur();
                    }
                  }}
                  rows={2}
                  className="w-full text-sm disabled:opacity-60"
                  aria-label="Corrected transcript text for this line"
                />
                {splitLine && (
                  <div className="text-sm my-1">
                    <p className="muted" role="note">
                      {stuckSplit
                        ? "This line was split, then its text changed, so its pieces can't be shown. To change its words or speaker, join it back into one line."
                        : "This line is split into pieces. To change its words, join it back into one line, edit it, then split it again."}
                      {isSplitParent && !lastPiece && " Listen to each piece, then verify the line from its last piece."}
                    </p>
                    {!manyParts ? (
                      <button
                        type="button"
                        onClick={() => void joinLine(onlyCut)}
                        disabled={busy || !claimCsrf}
                      >
                        Join back into one line
                      </button>
                    ) : (
                      <>
                        {current.wordStart != null && current.wordStart > 0 && (
                          <button
                            type="button"
                            onClick={() => void joinLine(current.wordStart ?? undefined)}
                            disabled={busy || !claimCsrf}
                          >
                            Join with the line above
                          </button>
                        )}{" "}
                        {confirmJoinAll ? (
                          <span>
                            <span>{`Join all ${pieceCount} pieces back into one line?`}</span>{" "}
                            <button
                              type="button"
                              onClick={() => void joinLine()}
                              disabled={busy || !claimCsrf}
                            >
                              {`Join all ${pieceCount} pieces`}
                            </button>{" "}
                            <button type="button" onClick={() => setConfirmJoinAll(false)}>
                              Cancel
                            </button>
                          </span>
                        ) : (
                          <button
                            type="button"
                            onClick={() => setConfirmJoinAll(true)}
                            disabled={busy || !claimCsrf}
                          >
                            Join all pieces
                          </button>
                        )}
                      </>
                    )}
                  </div>
                )}
                {splitMode && !splitLine && (
                  <p className="text-sm" role="status" ref={splitStatusRef} tabIndex={-1}>
                    {splitData == null
                      ? "Loading words…"
                      : splitData.splittable
                        ? "Split mode is on. Click a word to cut the line before it."
                        : (splitData.reason ??
                          "This line can't be split at a word boundary.")}
                  </p>
                )}
                {splitMode &&
                  !splitLine &&
                  splitData?.blockedBy === "edited" &&
                  splitData.segmentId === focusParentId &&
                  current.corrected && (
                    <div className="text-sm my-1">
                      <p className="muted" role="note">
                        Undoing it puts back the words as first heard. Your
                        changes to this line are lost
                        {current.verified
                          ? ", and its check mark goes, so check it again after you split."
                          : "."}
                        {lineHasMarks &&
                          " A clean-up mark on a word that changes back is cleared too."}
                      </p>
                      <button
                        type="button"
                        onClick={() => void undoEditForSplit()}
                        disabled={busy}
                      >
                        Undo my edit so I can split
                      </button>
                    </div>
                  )}
                <div className="flex items-center my-1">
                  <button
                    type="button"
                    onClick={() => void verifyAndAdvance()}
                    disabled={busy || (reconcileFailed && !(isSplitParent && !lastPiece))}
                    className="primary mr-2"
                  >
                    {isSplitParent
                      ? lastPiece
                        ? "Verify this line (all pieces)"
                        : "Next piece"
                      : walkMode
                        ? "Verify & next"
                        : "Verify"}{" "}
                    {chip(REVIEW_KEY.verify)}
                  </button>
                  {/* A split line's words can't be edited (the note above says
                      how), so it offers no Save edit at all (#872). */}
                  {!splitLine && (
                    <button
                      type="button"
                      onClick={() => void saveEdit()}
                      disabled={busy || editUnchanged}
                      className="mr-2"
                    >
                      Save edit {chip(SAVE_EDIT_LABEL)}
                    </button>
                  )}
                  {walkMode && (
                    <button
                      type="button"
                      onClick={jumpNext}
                      disabled={busy}
                      className="mr-2"
                    >
                      Skip {chip(REVIEW_KEY.skip)}
                    </button>
                  )}
                  <button
                    type="button"
                    onClick={() => cursor >= 0 && play(cursor)}
                    disabled={busy}
                  >
                    Replay {chip(REVIEW_KEY.replay)}
                  </button>
                </div>
                {!splitLine && lineNaming && (
                  <div className="tp-reassign text-sm my-1">
                    <NameVoiceForm
                      inputId="line-name-voice"
                      className="tp-piece-name"
                      label={`Name ${lineNaming.voice} to give it this line`}
                      submitLabel="Name and give this line"
                      busy={busy}
                      onSubmit={async (name) => {
                        setLineSubmitting(true);
                        try {
                          const named = await nameVoiceForLine(lineNaming.line, lineNaming.label, name);
                          if (named) closeLineNaming();
                          return named;
                        } finally {
                          setLineSubmitting(false);
                        }
                      }}
                      onCancel={closeLineNaming}
                    />
                  </div>
                )}
                {!splitLine && !lineNaming && (
                  <div className="tp-reassign text-sm my-1" ref={lineMenuRef}>
                    Assign speaker
                    {lineChoices.some((choice) => !choice.unavailable) && !coarsePointer && (
                      <>
                        {" "}
                        (<kbd>{ASSIGN_DIGIT_MIN}</kbd>–
                        <kbd>{ASSIGN_DIGIT_MAX}</kbd>)
                      </>
                    )}
                    :{" "}
                    <SpeakerCombobox
                      speakers={speakers}
                      groups={pieceGroups}
                      mode="command"
                      label="Assign a speaker to this whole line"
                      placeholder="Assign speaker…"
                      disabled={busy}
                      digitPrefixes
                      onSelect={chooseForLine}
                      onInherit={() => void reassignSegment(null)}
                    />
                  </div>
                )}
                {confirmDiscard && (
                  <p role="alert" className="text-sm">
                    You have an unsaved edit. Press{" "}
                    <kbd>{SAVE_EDIT_LABEL}</kbd> to save it. To discard it,
                    verify, split or move to another line again.
                  </p>
                )}
                {voiceNotice && (
                  <p role="status" className="text-sm">
                    {voiceNotice}
                  </p>
                )}
                {heldKeyNote && (
                  <p role="status" className="text-sm">
                    {heldKeyNote}
                  </p>
                )}
                {editOvertaken && (
                  <p role="status" className="text-sm">
                    This line changed while you were editing. Your edit is
                    kept; saving it replaces the new text.
                  </p>
                )}
                {error && (
                  <p role="alert" className="text-sm">
                    {error}
                  </p>
                )}
                <p
                  role="status"
                  aria-live="polite"
                  className="visually-hidden"
                >
                  {assignStatus ?? ""}
                </p>
              </div>
            )}
            {/* The same notice when the panel above is not rendered. */}
            {!(writable && current && current.segmentId !== null) && voiceNotice && (
              <p role="status" className="text-sm">
                {voiceNotice}
              </p>
            )}
            <TranscriptPlayer
              ref={playerRef}
              onMainPlay={onMainPlay}
              runId={runId}
              mediaUrl={mediaUrl}
              segments={segments}
              capability={capability}
              lowConfidenceThreshold={lowConfidenceThreshold}
              missedSpeechWindows={missedSpeechWindows}
              onSegmentSelect={writable ? select : undefined}
              onSpeakerClick={writable ? handleSpeakerClick : undefined}
              popoverSegmentIndex={popoverTarget?.segmentIndex ?? null}
              labelResolutions={labelResolutions}
              highlightLabels={highlightLabels}
              peaksUrl={peaksUrl}
              turns={turns}
              cursorIndex={writable ? cursor : undefined}
              splitFocus={
                splitMode &&
                !isSplitParent &&
                cursor >= 0 &&
                splitData !== null &&
                splitData.splittable &&
                splitData.segmentId === focusParentId
                  ? {
                      segmentIndex: cursor,
                      sourceSegmentId: splitData.segmentId,
                      words: splitData.words,
                      suggestedIndex:
                        splitTarget?.sourceSegmentId === splitData.segmentId
                          ? suggestedCutIndex(splitData.words, splitTarget.boundary)
                          : null,
                    }
                  : null
              }
              onSplitAt={writable ? splitAt : undefined}
              reassignSpeakers={writable ? speakers : undefined}
              reassignGroups={pieceGroups}
              onReassign={writable ? reassignChild : undefined}
              onNameVoiceForPiece={writable ? nameVoiceForPiece : undefined}
              reassignBusy={busy}
              wordMarks={marksByLine}
              cleanupFocusKey={cleanupMode && writable ? cleanupLine : null}
              cleanupIndex={cleanupMode && writable && cleanupEmission ? cursor : null}
              onFocusUnit={onFocusUnit}
              staleWordMarks={staleByLine}
              exportTurnsByLine={exportTurnsByLine}
              wordMarksBusy={busy}
              onClearStaleMark={writable ? (mark) => void writeWordMark(mark.segmentId, mark.start, mark.end, "clear") : undefined}
              annotationSpans={annotationSpans}
              staleLocators={annotationStaleLines}
              onTextSelect={writable ? annotationCapture : undefined}
            />
            {writable && popoverTarget && popoverSegment && (
              <SpeakerAssignPopover
                key={popoverTarget.segmentIndex}
                anchorRect={popoverTarget.anchorRect}
                currentSpeaker={popoverSegment.speaker}
                currentSpeakerId={popoverCanRename ? popoverSpeakerId : null}
                renameFrom={
                  // Rename starts from the stored name without the "(saved
                  // voice)" mark (#846), but an auto-saved voice is named as
                  // this recording shows it, not by its speakers-list name (#880).
                  popoverResolution?.unnamedSaved
                    ? (popoverResolution.lineName ?? popoverSegment.speaker)
                    : (popoverResolution?.speakerName ?? popoverSegment.speaker)
                }
                currentLabel={popoverSegment.label}
                resolved={popoverResolution?.resolved ?? false}
                labelSegmentCount={popoverResolution?.segmentCount ?? 1}
                speakers={speakers}
                speakerGroups={pieceGroups}
                onAssign={handlePopoverAssign}
                onCreate={popoverCanCreate ? handlePopoverCreate : undefined}
                // A new name always names the whole voice. At "Just this line"
                // offer it only for a voice with no name yet, on a line that
                // follows it: typing a name on Alice's line would otherwise
                // move all of Alice's lines to a new person.
                followingLineCount={popoverResolution?.followingCount}
                createAtLine={
                  popoverSegment.label != null &&
                  popoverResolution !== undefined &&
                  // null: the line follows its voice. A string is its own
                  // speaker; undefined is an older payload, which compares
                  // the shown name as Rename does.
                  (popoverOverrideId === null ||
                    (popoverOverrideId === undefined &&
                      popoverSegment.speaker === popoverResolution?.lineName)) &&
                  (!popoverResolution?.resolved ||
                    (popoverResolution.speakerId != null &&
                      placeholderIds.has(popoverResolution.speakerId)))
                }
                onNameVoice={handlePopoverNameVoice}
                onReset={handlePopoverReset}
                onRename={handlePopoverRename}
                onClose={closePopover}
                onHearVoice={capability.seekEnabled ? hearPopoverVoice : undefined}
                otherRecordingSpeakers={otherRecordingSpeakers}
                onHearOtherRecording={hearOtherRecording}
                comparableSpeakers={comparableSpeakers}
                onHearSpeaker={capability.seekEnabled ? hearSpeaker : undefined}
                disabled={busy || !speakerWritable}
              />
            )}
            {annotationPanel}
          </div>

          <SpeakerRail
            runId={runId}
            reviewToken={reviewToken}
            writable={speakerWritable}
            labelStates={labelStates}
            lineOwners={owners}
            speakers={speakers}
            onClaimLost={onAnnotationClaimLost}
            onLabelsChanged={onLabelsChanged}
            onAssignment={handleRailAssignment}
            onHearVoice={capability.seekEnabled ? hearVoice : undefined}
            hearableLabels={hearableLabels}
            speakerGroups={speakerGroups}
            silentVoices={silentVoices}
            onSplitVoiceLine={writable ? splitVoiceLine : undefined}
            heardNames={heardNames}
            onPlayLine={capability.seekEnabled ? jumpTo : undefined}
            writeGuard={writeGuard}
            claimCsrf={claimCsrf}
            lineCounts={lineCounts}
            showAllVoices={showAllVoices}
            onShowAllVoices={setShowAllVoices}
            onGoToLines={goToLines}
            matchedRosterAt={matchedRosterAt}
          />
        </div>

        <OutlinePanel
          runId={runId}
          outline={outline}
          segments={segments}
          capability={capability}
          onJump={jumpTo}
          assetControls={
            assetControls
              ? {
                  ...assetControls,
                  polledState: assetState,
                  onActive: () => setAssetPollTrigger(true),
                }
              : undefined
          }
        />

        <KeymapHelp
          open={helpOpen}
          onClose={() => setHelpOpen(false)}
          hasRoster={lineChoices.some((choice) => !choice.unavailable)}
          extraShortcuts={[
            { keys: REVIEW_KEY.cleanup, desc: "Turn clean-up mode on or off (this also leaves split mode)" },
            { keys: REVIEW_KEY.keepFiller, desc: "In clean-up mode, keep (or stop keeping) the filler word you have moved to" },
            { keys: REVIEW_KEY.omitWord, desc: "In clean-up mode, leave out (or bring back) the word you have moved to" },
            { keys: "Escape", desc: "Leave clean-up mode" },
            {
              keys: REVIEW_KEY.walkMode,
              desc: "Turn auto-advance on or off (when on, verifying a line moves to the next unchecked one)",
            },
          ]}
        />
      </div>
      {naming.dialog}
      {undoInfo && writable && reviewToken && (
        <UndoToast
          key={undoInfo.kind === "merge" ? undoInfo.mergeNonce : undoInfo.kind === "word-mark" ? undoInfo.markId : undoInfo.kind === "name" ? undoInfo.eventId : undoInfo.kind === "split" ? undoInfo.revision : undoInfo.kind === "join" ? undoInfo.joinKey : undoInfo.decisionId}
          undo={toastUndo ?? undoInfo}
          runId={runId}
          reviewToken={reviewToken}
          claimCsrf={claimCsrf}
          onClaimLost={onAnnotationClaimLost}
          onUndone={(data) => {
            setUndoInfo(null);
            if (undoInfo.kind === "join") {
              // The line is split again (#880): keep the cursor on the line it
              // was on. The joined line (or joined part) maps to the piece
              // holding its first word, and a line after it moves down past
              // the restored pieces.
              const cur = current;
              const index = cur == null
                ? -1
                : cur.sourceSegmentId === undoInfo.segmentId
                  ? pieceIndexAt(data.segments, undoInfo.segmentId, cur.wordStart ?? 0)
                  : data.segments.findIndex(
                    (seg) => seg.sourceSegmentId === cur.sourceSegmentId
                      && seg.wordStart === cur.wordStart,
                  );
              const status = "Split again.";
              setAssignStatus(null);
              const after = index >= 0 ? data.segments[index] : undefined;
              const lineChanges = after !== undefined && after.text !== cur?.text;
              // Same hand-over as joinLine: the line-change reset consumes it.
              if (lineChanges) lineStatusRef.current = status;
              onLabelsChanged(data);
              if (index >= 0) setCursor(index);
              if (!lineChanges) setAssignStatus(status);
              // The toast's Undo is gone: back to the line (#880 browser lane).
              refocusIfLost();
              return;
            }
            if (undoInfo.kind !== "split") {
              // A rename's undo says what it did to summaries and topic lists.
              // A merge's notice already carries that note: say it once.
              const notice = undoneText(
                undoInfo, data.undone?.note, data.labels, lineOwners(data.segments, data.labels),
              );
              setAssignStatus(notice ? null : data.undone?.note ?? null);
              setUndoneNote(notice);
              onLabelsChanged(data);
              // The toast's Undo is gone with the toast: back to the line,
              // as after a join's undo (#893).
              refocusIfLost();
              return;
            }
            // The two pieces are one again: keep the cursor on the part they
            // made. A stale toast replayed after a re-split leaves the line
            // split; say so rather than let the toast vanish as if it had
            // joined.
            const index = pieceIndexAt(data.segments, undoInfo.segmentId, undoInfo.wordIndex);
            const joined = (data as LabelsResult & { joined?: boolean }).joined;
            const status = joined === false
              ? "This line was split again in the meantime, so it was not joined."
              : null;
            setAssignStatus(null);
            const after = index >= 0 ? data.segments[index] : undefined;
            const lineChanges = after !== undefined && after.text !== current?.text;
            // Same hand-over as joinLine: the line-change reset consumes it.
            if (lineChanges) lineStatusRef.current = status;
            // Undoing a split offers no undo of that join in turn.
            onLabelsChanged({ ...data, undo: undefined });
            if (index >= 0) setCursor(index);
            if (!lineChanges && status) setAssignStatus(status);
            refocusIfLost();
          }}
          onUndoStart={() => {
            if (undoInfo.kind === "word-mark") markUndoRequest.current = beginMarksWrite();
          }}
          onUndoSettled={(success) => {
            if (undoInfo.kind === "word-mark") finishMarksWrite(success);
          }}
          onMarksUndone={(data) => {
            adoptMarks(data, markUndoFocus.current, markUndoRequest.current);
            setUndoInfo(null);
          }}
          onDismiss={() => setUndoInfo(null)}
          onConflict={undoInfo.kind === "word-mark" ? () => refreshMarks() : refetchAfterUndoConflict}
          writeGuard={writeGuard}
        />
      )}
      {undoneNote && !undoInfo && (
        <UndoneNotice text={undoneNote} onDismiss={dismissUndoneNote} />
      )}
      {mergeSuggestion && reviewToken && speakerWritable && (
        <MergeSuggestionToast
          key={`${mergeSuggestion.assignedLabel}:${mergeSuggestion.targetSpeakerId}`}
          suggestion={mergeSuggestion}
          runId={runId}
          reviewToken={reviewToken}
          onClaimLost={onAnnotationClaimLost}
          onMerged={handleMergeSuggestionMerged}
          onDismiss={dismissMergeSuggestion}
          stacked={!!undoInfo}
          writeGuard={writeGuard}
        />
      )}
    </RematchContext.Provider>
  );
}
