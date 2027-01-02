import {
  createContext,
  Fragment,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";

import { isStackedEditor, useStackedEditor } from "../lib/stacked-layout";
import { ApiError, apiFetch } from "../lib/api-client";
import type { WordMarkUndo } from "../lib/word-marks";
import type { WriteGuard } from "../lib/editor-mutations";
import { withDecisionSummary, withEnrolledName } from "../lib/enroll-undo";
import {
  cardUndoLabel,
  mergeRenameCopy,
  type LabelNameUndo,
  type MergeUndo,
  type NameTaken,
  type NameUndo,
  type NamingPlan,
} from "../lib/naming";
import { useNamingFlow } from "./NamingConfirm";
import { countNoun, formatTime } from "../lib/format";
import type { SilentVoice } from "../lib/silent-voices";
import { heardNameBlockedText, heardNameKey, type HeardNameView } from "../lib/heard-name";
import {
  humanizeLabel,
  nameableVoice,
  pickedName,
  rowNameKey,
  SPEAKERS_LIST_HINT,
  type SpeakerGroup,
} from "../lib/speaker-groups";
import { canSaveAsNewPerson, noSampleNote, sampleProblemOf } from "../lib/sample-problems";
import { makeNonce } from "../lib/nonce";
import {
  answeredAtOther,
  FORM_HEADERS,
  isBusy,
  isHandled,
  refuseMoved,
  sendLanded,
  sendWrite,
  seqOf,
  useLatestSeq,
  useRematch,
  withSeen,
} from "../lib/rematch";
import {
  CANNOT_KEEP_UNNAMED,
  cannotKeepUnnamed,
  keepsUnnamed,
  mergeMovesCopy,
  mergeTargetName,
  withKeepUnnamed,
} from "../lib/merge-candidates";
import { SpeakerCombobox } from "./SpeakerCombobox";
import {
  coverage,
  headline,
  isAmbiguous,
  isConfirmable,
  isHumanRuling,
  partition,
  shownName,
  suggestionIsNameless,
  suggestionName,
  summary,
  voiceCardId,
  voiceCardNameId,
  whyExplanation,
  type LabelStateShape,
  type SameVoiceShape,
  voicesToName,
} from "../lib/speaker-bands";
import type { Segment } from "./TranscriptPlayer";

export interface LabelsResult {
  labels: LabelStateShape[];
  segments: Segment[];
  progress: { verified: number; total: number };
  undo?: UndoPayload;
  speakers?: { id: string; displayName: string; placeholder?: boolean }[];
  // After a rename's undo: what happened to summaries and topic lists.
  undone?: { assetsRestored: number; assetsRegenerated: number; note: string | null };
  // The run's re-match sequence and last roster check (#935); absent only
  // from an older server.
  rematchSeq?: number;
  matchedRosterAt?: string | null;
}

export type UndoPayload =
  | WordMarkUndo
  // speakerName is filled in client-side from the enroll response, so the
  // toast can name the person the operator just created. label too (#893),
  // so its undo can say what came back.
  | { kind: "enroll"; decisionId: string; expiresAt: string; speakerName?: string; label?: string }
  | NameUndo
  | MergeUndo
  // summary is filled in client-side (#880): what the decision did; label
  // (#893): the voice it ruled on, for the undo's notice.
  | { kind: "decide"; decisionId: string; expiresAt: string; summary?: string; label?: string }
  // summary is filled in client-side for a split piece (#893).
  | { kind: "relabel"; decisionId: string; expiresAt: string; summary?: string }
  // A fresh split (issue #833): undo joins the cut it made (before word
  // wordIndex) while the line's revision still matches.
  // piecesToken is the line's pieces token (slice 3); the editor hands the
  // toast the one it shows now, as its own Join controls send.
  | {
    kind: "split";
    segmentId: string;
    wordIndex: number;
    revision: string;
    piecesToken: string;
    expiresAt: string;
  }
  // A join (issue #880): undo splits the line again with each piece's own
  // speaker. speakerChange is the server's account of whose words the join
  // moved (null when none); summary is filled in client-side from it.
  | {
      kind: "join";
      segmentId: string;
      joinKey: string;
      revision: string;
      restoreVerified: boolean;
      expiresAt: string;
      speakerChange: JoinSpeakerChange | null;
      summary?: string;
    };

/** Whose words a join moved to another speaker (server-computed from
 * attribution before and after the join): the speaker they read as now, the
 * speakers they had, each once, and how many pieces moved. */
export interface JoinSpeakerChange {
  kept: string | null;
  moved: string[];
  pieces: number;
}

interface SpeakerRailProps {
  runId: string;
  reviewToken: string | null;
  writable: boolean;
  labelStates: LabelStateShape[];
  // The voices a line or split piece shows (lineOwners): such a voice is never
  // filed under "Too little speech to identify" (#872).
  lineOwners: ReadonlySet<string>;
  speakers: Speaker[];
  onClaimLost: () => void;
  // `keepUndo`: the result carries no undo of its own, so the editor keeps the
  // toast it shows (a refetch after a refused card undo, #935). `superseded`:
  // the write landed, but newer labels were adopted before its answer (#935);
  // the editor takes only its undo.
  onLabelsChanged: (
    result: LabelsResult,
    options?: { keepUndo?: boolean; whole?: boolean; superseded?: boolean },
  ) => void;
  onAssignment?: (label: string, speakerId: string, freshLabels: LabelStateShape[]) => void;
  onHearVoice?: (label: string) => void;
  hearableLabels?: ReadonlySet<string>;
  // The pickers' choices under headings (audit P3); absent lists `speakers`.
  speakerGroups?: readonly SpeakerGroup<Speaker>[];
  // Voices that speak but have no line of their own (audit B3), by label.
  silentVoices?: ReadonlyMap<string, SilentVoice>;
  // Open split mode on the line a silent voice sits in.
  onSplitVoiceLine?: (label: string) => void;
  // Self-introductions heard in a voice's own lines (#833), by label.
  heardNames?: ReadonlyMap<string, HeardNameView>;
  // Play the transcript line at this index.
  onPlayLine?: (index: number) => void;
  writeGuard?: WriteGuard;
  // The claim's CSRF token: naming a voice can rename a saved one everywhere.
  claimCsrf?: string | null;
  // Transcript lines per voice, as the editor counts them (a split line once).
  // Absent: the cards give only the seconds of speech.
  lineCounts?: ReadonlyMap<string, number>;
  // Stacked (a phone), the rail shows one voice card that needs you and folds
  // the rest away (#893). The editor may own whether they are shown, so its
  // jumps can open the rail to a folded card.
  showAllVoices?: boolean;
  onShowAllVoices?: (show: boolean) => void;
  // Stacked, the rail's "Go to the lines": the cursor's line, focused.
  onGoToLines?: () => void;
  // When Voxint last checked this recording's voices against the people it
  // knows (#935); null when it never has or the last check failed. "Why no
  // match?" then dates its reason from that check.
  matchedRosterAt?: string | null;
}

/** "9 lines, 45s." on a card: lines as the editor counts them (#893). */
function speechText(state: LabelStateShape, lineCounts: ReadonlyMap<string, number> | undefined): string {
  const seconds = `${Math.round(state.totalSeconds)}s`;
  return lineCounts
    ? `${countNoun(lineCounts.get(state.label) ?? 0, "line")}, ${seconds}.`
    : `${seconds} of speech.`;
}

/** The folded rail's line (#893): how many more voices need you. */
export function moreVoicesText(more: number): string {
  if (more === 0) return "No other voice needs you.";
  return more === 1 ? "1 more voice needs you." : `${more} more voices need you.`;
}

/** A voice card's status pill. A voice with too little speech to identify
 *  keeps no recording in review, so its card never says "needs you" (#901). */
export function cardPill(
  state: LabelStateShape,
  tooShort: boolean,
): { text: string; className: string } {
  if (state.resolution === "auto_enroll") return { text: "saved automatically", className: "grounded" };
  if (tooShort) return { text: "optional", className: "muted" };
  return { text: "needs you", className: "unresolved" };
}

type Speaker = { id: string; displayName: string; placeholder?: boolean };
type Groups = readonly SpeakerGroup<Speaker>[] | undefined;
type Decide = (label: string, action: string, speakerId?: string) => void;
type Enroll = (label: string, name: string) => Promise<boolean>;

function clock(seconds: number): string {
  return formatTime(Math.round(seconds));
}

/** Whether a merge row should repeat the voice's own "Voice N" after its name:
 * only when the name does not already start with it, so "Voice 2 (not a
 * person)" is not followed by "(Voice 2, ...)" (#901). */
export function namesOtherVoice(displayName: string, voice: string): boolean {
  return displayName !== voice && !displayName.startsWith(`${voice} (`);
}

const ORDINAL_WORDS = ["first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth"];

/** "second" for 2, in words up to ten, then digits: "11th", "22nd" (#901). */
export function ordinal(n: number): string {
  if (n >= 1 && n <= ORDINAL_WORDS.length) return ORDINAL_WORDS[n - 1];
  const teen = n % 100 >= 11 && n % 100 <= 13;
  const suffix = teen ? "th" : ({ 1: "st", 2: "nd", 3: "rd" } as Record<number, string>)[n % 10] ?? "th";
  return `${n}${suffix}`;
}

/** The plain-words card note for a voice with no line of its own (audit B3). */
export function silentVoiceText(silent: SilentVoice): string {
  const when = `from ${clock(silent.start)} to ${clock(silent.end)}`;
  const which =
    silent.turnCount > 1
      ? ` That is the ${ordinal(silent.turnNumber)} of the ${silent.turnCount} times it talks.`
      : "";
  if (silent.status === "gap" || silent.hostSpeaker == null) {
    return `This voice talks ${when}, where the transcript has no line.${which}`;
  }
  const inside = `This voice talks ${when}, inside ${silent.hostSpeaker}'s line.`;
  switch (silent.status) {
    case "assigned":
      // Ranked last, so every turn's piece has its own speaker by now.
      return silent.turnCount > 1
        ? `Each line this voice talks in is split, and its piece has a speaker. The first piece went to ${silent.assignedTo ?? silent.hostSpeaker}.`
        : `This voice talks ${when}. That piece of the line went to ${silent.assignedTo ?? silent.hostSpeaker}.`;
    case "unassigned":
      return `${inside} That line is already split: choose a speaker for the piece where this voice talks.${which}`;
    case "unrecorded":
      return `${inside} That line cannot be split here.${which}`;
    default: {
      const rest = silent.midLine
        ? " A line splits once, so the piece after the cut also keeps the words after this voice stops."
        : "";
      if (silent.hostEdited) {
        return `${inside} You changed the words in that line, so it can't be split until you undo your edit.${which}`;
      }
      return `${inside} Split the line to give it its own text.${rest}${which}`;
    }
  }
}

// Names typed in a card's box and not yet used, by voice (#935). They live
// above the rail's groups, so a card that moves to another group (a re-match
// refused the name and matched the voice) opens with the name still typed.
interface NameDrafts {
  get: (label: string) => string | undefined;
  set: (label: string, text: string) => void;
}
const NameDraftsContext = createContext<NameDrafts | null>(null);

function useNameDraft(label: string): { draft?: string; onDraftChange?: (text: string) => void } {
  const drafts = useContext(NameDraftsContext);
  const onDraftChange = useCallback((text: string) => drafts?.set(label, text), [drafts, label]);
  return drafts ? { draft: drafts.get(label), onDraftChange } : {};
}

function RulingRow({
  state,
  speakers,
  groups,
  busy,
  onDecide,
  onEnroll,
  mode,
  canCreate,
  resetKey,
}: {
  state: LabelStateShape;
  speakers: Speaker[];
  groups: Groups;
  busy: boolean;
  onDecide: Decide;
  onEnroll: Enroll;
  mode: "needs-you" | "change";
  // False when a typed new name can't save this voice as a new person (no
  // voice sample, #880): the picker then lists only people already named.
  canCreate: boolean;
  // Changes after a refusal, so the picker starts over closed and empty
  // instead of staying on Create "Name" (#880).
  resetKey: number;
}) {
  const confirmable = isConfirmable(state);
  const placeholder =
    mode === "change"
      ? "Reassign to…"
      : confirmable
        ? "Someone else…"
        : canCreate
          ? "Name this voice…"
          : "Choose who this is…";
  // The accessible name says what the box does here, like its placeholder
  // (#872): beside "Confirm Priya" it picks someone other than Priya.
  const voice = humanizeLabel(state.label);
  const comboboxLabel =
    mode === "change"
      ? `Reassign ${voice}`
      : confirmable
        ? `Someone else for ${voice}, not ${state.candidateSpeakerName === null ? "the suggestion" : suggestionName(state)}`
        : canCreate
          ? `Name this voice (${voice})`
          : `Choose who this voice is (${voice})`;
  const listed = groups ? groups.some((group) => group.speakers.length > 0) : speakers.length > 0;
  const nameDraft = useNameDraft(state.label);

  return (
    <>
      {mode === "needs-you" && confirmable && (
        <button
          type="button"
          className="secondary"
          disabled={busy}
          // Several cards can offer "Confirm this match": the accessible name
          // says which voice, and starts with the visible words.
          aria-label={
            suggestionIsNameless(state)
              ? `Confirm this match: ${suggestionName(state)}`
              : undefined
          }
          onClick={() =>
            onDecide(state.label, "assign", state.candidateSpeakerId!)
          }
        >
          {suggestionIsNameless(state)
            ? "Confirm this match"
            : `Confirm ${state.candidateSpeakerName === null ? "this voice" : suggestionName(state)}`}
        </button>
      )}
      <div className="card-actions my-1">
        {(canCreate || listed) && (
          <SpeakerCombobox
            key={resetKey}
            speakers={speakers}
            groups={groups}
            mode="command"
            label={comboboxLabel}
            placeholder={placeholder}
            hint={canCreate ? "Type a name, or pick someone already named" : "Pick someone already named"}
            disabled={busy}
            excludeId={state.speakerId}
            onSelect={(id) => onDecide(state.label, "assign", id)}
            onCreate={canCreate ? (name) => onEnroll(state.label, name) : undefined}
            {...nameDraft}
          />
        )}
        <button
          type="button"
          className="text-sm secondary"
          title="Background noise, music, a TV: not a person to keep in the results."
          disabled={busy}
          onClick={() => onDecide(state.label, "exclude")}
        >
          Not a person
        </button>
        <button
          type="button"
          className="text-sm secondary"
          title="Marks that you can't tell who this is. That settles this voice, and you can change it later."
          disabled={busy}
          onClick={() => onDecide(state.label, "unknown")}
        >
          Can't tell
        </button>
      </div>
    </>
  );
}

/** A refusal for one voice, shown inside its card (#880). */
export interface CardNotice {
  label: string;
  message: string;
  // The typed name belongs to someone already: offer them.
  taken?: NameTaken;
}

function CardNoticeView({
  notice,
  busy,
  onChooseTaken,
}: {
  notice: CardNotice;
  busy: boolean;
  onChooseTaken: (notice: CardNotice) => void;
}) {
  return (
    <div className="rail-card-notice text-sm">
      <p role="alert" style={{ color: "var(--error)" }}>
        {notice.message}
      </p>
      {notice.taken && (
        <button
          type="button"
          className="text-sm secondary"
          disabled={busy}
          onClick={() => onChooseTaken(notice)}
        >
          Choose {notice.taken.name}
        </button>
      )}
    </div>
  );
}

/** A failed enroll in plain words: a name taken meanwhile (another tab, say)
 * points at the picker instead of the API's wording. */
export function enrollErrorText(err: unknown, displayName: string): string {
  if (!(err instanceof ApiError)) return "Could not name this voice.";
  if (/already exists/.test(err.detail)) {
    return `Someone named ${displayName.trim()} is already on your list of people. If this is them, choose them in the list instead.`;
  }
  return err.detail;
}

/** The heard self-introduction on a voice card (#833): never applied unasked. */
function HeardNameNote({
  heard,
  state,
  canName,
  busy,
  onEnroll,
  onPlayLine,
  onDismiss,
}: {
  heard: HeardNameView;
  state: LabelStateShape;
  canName: boolean;
  busy: boolean;
  onEnroll: Enroll;
  onPlayLine?: (index: number) => void;
  onDismiss: (heard: HeardNameView) => void;
}) {
  const blockedText = heardNameBlockedText(
    heard,
    state.candidateSpeakerName === null ? null : suggestionName(state),
  );
  const noteRef = useRef<HTMLDivElement>(null);
  const voice = state.displayName;
  const hide = () => {
    // The Hide button leaves with the note: keep focus on the voice's card.
    const card = noteRef.current?.closest<HTMLElement>(".label-card");
    onDismiss(heard);
    if (card) {
      card.tabIndex = -1;
      requestAnimationFrame(() => card.focus());
    }
  };
  return (
    <div
      ref={noteRef}
      className="rail-heard text-sm"
      role="note"
      aria-label={`Name heard for ${voice}`}
      data-heard-name={heard.name}
    >
      <p>
        At {clock(heard.start)} this voice says: &ldquo;{heard.quote.before}
        <strong>{heard.quote.name}</strong>
        {heard.quote.after}&rdquo;
      </p>
      {blockedText && <p className="muted">{blockedText}</p>}
      <div className="card-actions">
        {heard.blocked === null && canName && (
          <button
            type="button"
            disabled={busy}
            title={
              heard.placeholder
                ? `Names ${state.unnamedSaved ? state.displayName : (state.speakerName ?? voice)} as ${heard.name} in every recording it is saved in. You can undo it.`
                : `Names this voice ${heard.name}, the same as typing the name and choosing Create. You can undo it.`
            }
            onClick={() => void onEnroll(state.label, heard.name)}
          >
            It&rsquo;s {heard.name}
          </button>
        )}
        {onPlayLine && (
          <button
            type="button"
            className="text-sm secondary"
            aria-label={`Play the line where ${voice} says its name`}
            onClick={() => onPlayLine(heard.segmentIndex)}
          >
            Play that line
          </button>
        )}
        <button
          type="button"
          className="text-sm secondary"
          aria-label={`Hide the name heard for ${voice}`}
          title="Hides this suggestion until you reload the page. The voice is not changed."
          onClick={hide}
        >
          Hide
        </button>
      </div>
    </div>
  );
}

/** "Same voice?": diarization split one person in two, and this voice sounds
 *  like another one here (slice 9). Settled partner: one click gives this
 *  voice to the same person. Unsettled: point at the merge panel. */
function SameVoiceNote({
  state,
  same,
  busy,
  onDecide,
  onHearVoice,
  mergeShown,
}: {
  state: LabelStateShape;
  same: SameVoiceShape;
  busy: boolean;
  onDecide: Decide;
  onHearVoice?: (label: string) => void;
  mergeShown: boolean;
}) {
  // "Confirm X" already offers the same person: one button is enough.
  const offer =
    same.speakerId && !(isConfirmable(state) && state.candidateSpeakerId === same.speakerId);
  return (
    <div className="rail-same-voice text-sm" role="note">
      <p>{sameVoiceText(same, mergeShown)}</p>
      <div className="card-actions my-1">
        {offer && same.speakerId && (
          <button
            type="button"
            className="secondary"
            disabled={busy}
            aria-label={`Same voice as ${same.displayName}: give ${humanizeLabel(state.label)} to ${same.displayName}`}
            onClick={() => onDecide(state.label, "assign", same.speakerId!)}
          >
            Same voice as {same.displayName}
          </button>
        )}
        {onHearVoice && (
          <button
            type="button"
            className="text-sm secondary"
            onClick={() => onHearVoice(same.label)}
          >
            Hear {same.displayName}
          </button>
        )}
      </div>
    </div>
  );
}

/** What the "same voice?" note says. */
export function sameVoiceText(same: SameVoiceShape, mergeShown = true): string {
  const lead = `This sounds like ${same.displayName}, another voice in this recording. One person is sometimes split in two.`;
  if (same.speakerId) return lead;
  const panel = `choose both under "Are two of these voices the same person?" and name them together.`;
  return mergeShown
    ? `${lead} If they are the same person, ${panel}`
    : `${lead} If they are the same person, choose "Show all voices", then ${panel}`;
}

function SpeakerCard({
  state,
  reviewToken,
  writable,
  speakers,
  groups,
  busy,
  onDecide,
  onEnroll,
  onHearVoice,
  onHearSameVoice,
  mergeShown = true,
  silent,
  onSplitLine,
  heard,
  onPlayLine,
  onDismissHeard,
  notice,
  resetKey = 0,
  onChooseTaken,
  anotherNameable = false,
  lineCounts,
  tooShort = false,
  checkedAt = null,
  onUndoName,
}: {
  state: LabelStateShape;
  reviewToken: string | null;
  writable: boolean;
  speakers: Speaker[];
  groups: Groups;
  busy: boolean;
  onDecide: Decide;
  onEnroll: Enroll;
  onHearVoice?: (label: string) => void;
  // Plays the voice this one sounds like, when it can be heard (slice 9).
  onHearSameVoice?: (label: string) => void;
  // Whether the merge panel is on screen (the folded rail hides it).
  mergeShown?: boolean;
  silent?: SilentVoice;
  onSplitLine?: (label: string) => void;
  heard?: HeardNameView;
  onPlayLine?: (index: number) => void;
  onDismissHeard?: (heard: HeardNameView) => void;
  notice?: CardNotice;
  resetKey?: number;
  onChooseTaken?: (notice: CardNotice) => void;
  // Another voice here can still be named (delta D3).
  anotherNameable?: boolean;
  lineCounts?: ReadonlyMap<string, number>;
  // Filed under "Too little speech to identify": not asked for (#901).
  tooShort?: boolean;
  // When Voxint last checked the recording's voices (#935), or null.
  checkedAt?: string | null;
  // Undoes the naming or rename made here (#935); absent, no undo is shown.
  onUndoName?: (label: string, undo: LabelNameUndo) => void;
}) {
  const copy = headline(state);
  const pill = cardPill(state, tooShort);
  const explanation = whyExplanation(state, checkedAt);
  const canCreate = canSaveAsNewPerson(state, speakers);
  const problem = canCreate ? null : sampleProblemOf(state);
  const someoneNamed = groups
    ? groups.some((group) => group.speakers.length > 0)
    : speakers.some((s) => !s.placeholder);
  const cardRef = useResetFocus(resetKey);

  return (
    <div
      ref={cardRef}
      className={`label-card${state.paletteIndex != null ? ` spk-${state.paletteIndex}` : ""}`}
    >
      <h3 data-voice-heading={state.label} tabIndex={-1}>
        <span id={voiceCardNameId(state.label)}>{humanizeLabel(state.label)}</span>{" "}
        <span className={`pill ${pill.className}`}>{pill.text}</span>
      </h3>
      <p className="rail-title">
        {copy.linkSpeakerId ? (
          <a href={`/speakers/${copy.linkSpeakerId}`}>{copy.title}</a>
        ) : (
          copy.title
        )}
        <Qualifier state={state} namesVoice={copy.namesVoice === true} />
      </p>
      <p className="muted text-sm">{copy.detail}</p>
      <div className="flex items-center">
        <p className="muted text-sm">
          {speechText(state, lineCounts)}
          {state.llmHintName && (
            <> Heard name (unverified): &ldquo;{state.llmHintName}&rdquo;.</>
          )}
        </p>
        {onHearVoice && (
          <button
            type="button"
            className="text-sm secondary"
            onClick={() => onHearVoice(state.label)}
          >
            Hear this voice
          </button>
        )}
      </div>
      {silent && (
        <div className="rail-silent text-sm" role="note">
          <p>{silentVoiceText(silent)}</p>
          {onSplitLine && silent.hostSplittable && writable && reviewToken && (
            <button
              type="button"
              className="text-sm secondary"
              disabled={busy}
              onClick={() => onSplitLine(state.label)}
            >
              {/* An edited line opens with the undo offer, not a split. */}
              {silent.hostEdited ? "Go to that line" : "Split that line"}
            </button>
          )}
        </div>
      )}
      {heard && onDismissHeard && (
        <HeardNameNote
          heard={heard}
          state={state}
          canName={writable && reviewToken != null && (canCreate || isNamed(speakers, heard.name))}
          busy={busy}
          onEnroll={onEnroll}
          onPlayLine={onPlayLine}
          onDismiss={onDismissHeard}
        />
      )}
      {problem && writable && reviewToken && (
        <p className="muted text-sm rail-no-sample">{noSampleNote(problem, someoneNamed, anotherNameable)}</p>
      )}
      {explanation && (
        <details className="match-why">
          <summary className="text-sm">
            {isAmbiguous(state)
              ? "Why no name?"
              : isConfirmable(state)
                ? "Why this match?"
                : "Why no match?"}
          </summary>
          <p className="muted text-sm">{explanation.summary}</p>
          {explanation.details.length > 0 && (
            <details className="match-why-details">
              <summary className="text-sm">Details</summary>
              <ul className="muted text-sm">
                {explanation.details.map((line) => (
                  <li key={line}>{line}</li>
                ))}
              </ul>
            </details>
          )}
        </details>
      )}
      {writable && reviewToken && state.sameVoiceAs && (
        <SameVoiceNote
          state={state}
          same={state.sameVoiceAs}
          busy={busy}
          onDecide={onDecide}
          onHearVoice={onHearSameVoice}
          mergeShown={mergeShown}
        />
      )}
      {writable && reviewToken && (
        <RulingRow
          state={state}
          speakers={speakers}
          groups={groups}
          busy={busy}
          onDecide={onDecide}
          onEnroll={onEnroll}
          mode="needs-you"
          canCreate={canCreate}
          resetKey={resetKey}
        />
      )}
      {writable && reviewToken && onUndoName && state.nameUndo && (
        <CardNameUndo
          undo={state.nameUndo}
          busy={busy}
          onUndo={(undo) => onUndoName(state.label, undo)}
        />
      )}
      {notice && onChooseTaken && (
        <CardNoticeView notice={notice} busy={busy} onChooseTaken={onChooseTaken} />
      )}
    </div>
  );
}

/** Whether focus fell to the page, or is still on `from`, the control the
 *  action started from, which may now be gone or disabled (#893). Focus the
 *  operator moved anywhere else is theirs. */
function focusLost(from: Element | null): boolean {
  const active = document.activeElement;
  if (!active || active === document.body || !active.isConnected) return true;
  return active === from;
}

/** Whether a name is an active, named person's (case aside). */
function isNamed(speakers: readonly Speaker[], name: string): boolean {
  const wanted = name.trim().toLowerCase();
  return speakers.some((s) => !s.placeholder && s.displayName.toLowerCase() === wanted);
}

/** After a refusal resets a card (resetKey changes), put focus on its picker
 *  so a retry needs no click; the refusal is announced as an alert (#880). */
function useResetFocus(resetKey: number) {
  const cardRef = useRef<HTMLDivElement>(null);
  const firstKey = useRef(resetKey);
  useEffect(() => {
    if (resetKey === firstKey.current) return;
    const card = cardRef.current;
    const target =
      card?.querySelector<HTMLElement>(".speaker-combobox-trigger") ??
      card?.querySelector<HTMLElement>("button:not([disabled])");
    target?.focus();
  }, [resetKey]);
  return cardRef;
}

/** "(saved voice)" when another voice in this recording reads the same (#846). */
// The qualifier belongs to the voice's own name: a card titled with a
// suggested match ("Possibly Blair Roster") must not read as if the match were
// the saved voice (#846).
function Qualifier({ state, namesVoice }: { state: LabelStateShape; namesVoice: boolean }) {
  return state.displayQualifier && namesVoice ? (
    <span className="muted"> ({state.displayQualifier})</span>
  ) : null;
}

/** Whether a voice's speaker is a speakers-list name that another voice
 *  here also reads as, with no "(saved voice)" mark to tell them apart, so
 *  its row adds "in your speakers list" (#880). */
export function readsLikeAnotherVoice(
  labelStates: readonly LabelStateShape[],
  state: LabelStateShape,
): boolean {
  const name = state.speakerName;
  if (name == null || state.displayQualifier || state.unnamedSaved) return false;
  const key = rowNameKey(name);
  return labelStates.some(
    (other) =>
      other.label !== state.label
      && other.speakerId !== state.speakerId
      && rowNameKey(other.displayName) === key,
  );
}

/** The confirm for "Clear my ruling" (#901): where the voice goes back to. */
export function clearConfirmText(state: LabelStateShape): string {
  const clear = state.clearRuling;
  const back = clear?.autoSaved
    ? clear.returnsTo
      ? `It goes back to Voxint's match, ${clear.returnsTo}`
      : "It goes back to the voice Voxint saved automatically"
    : state.cosineGrounded && state.cosineSpeakerId
      ? "It goes back to how Voxint matched it"
      : "It goes back to needing review";
  return `Clear your ruling on ${humanizeLabel(state.label)}? ${back}, and you can choose again any time.`;
}

/** "Clear my ruling" in a settled card's Change menu (#901). A clear has no
 * undo, so it asks first. When the server would refuse, the button is off and
 * the reason sits beside it. */
function ClearRuling({
  state,
  busy,
  onClear,
}: {
  state: LabelStateShape;
  busy: boolean;
  onClear: (label: string, decisionId: string) => void;
}) {
  const [confirming, setConfirming] = useState(false);
  const cancelRef = useRef<HTMLButtonElement>(null);
  useEffect(() => {
    if (confirming) cancelRef.current?.focus();
  }, [confirming]);
  const clear = state.clearRuling;
  if (!clear) return null;
  const reasonId = `clear-reason-${state.label}`;
  if (clear.blocked) {
    return (
      <div className="card-actions my-1">
        <button type="button" className="text-sm secondary" disabled aria-describedby={reasonId}>
          Clear my ruling
        </button>
        <span id={reasonId} className="muted text-sm">
          {clear.blocked}
        </span>
      </div>
    );
  }
  if (!confirming) {
    return (
      <div className="card-actions my-1">
        <button
          type="button"
          className="text-sm secondary"
          disabled={busy}
          onClick={() => setConfirming(true)}
        >
          Clear my ruling
        </button>
      </div>
    );
  }
  return (
    <div
      className="card-actions my-1"
      role="group"
      aria-labelledby={reasonId}
      onKeyDown={(event) => {
        if (event.key === "Escape") setConfirming(false);
      }}
    >
      <span id={reasonId} className="text-sm">
        {clearConfirmText(state)}
      </span>
      <button
        type="button"
        className="text-sm"
        disabled={busy}
        onClick={() => {
          setConfirming(false);
          onClear(state.label, clear.decisionId);
        }}
      >
        Clear ruling
      </button>
      <button
        ref={cancelRef}
        type="button"
        className="text-sm secondary"
        onClick={() => setConfirming(false)}
      >
        Keep it
      </button>
    </div>
  );
}

/** The card's own undo of a naming or rename made here (#935): it comes with
 * the labels, so it is still offered after a reload, until its time is up. */
function CardNameUndo({
  undo,
  busy,
  onUndo,
}: {
  undo: LabelNameUndo;
  busy: boolean;
  onUndo: (undo: LabelNameUndo) => void;
}) {
  // UTC, as the Speakers page shows the same deadline.
  const timeOf = (iso: string) =>
    `${new Date(iso).toLocaleTimeString("en-GB", {
      hour: "2-digit",
      minute: "2-digit",
      hour12: false,
      timeZone: "UTC",
    })} UTC`;
  return (
    <div className="card-actions my-1" style={{ gridColumn: "1 / -1" }}>
      <button
        type="button"
        className="text-sm secondary"
        disabled={busy}
        onClick={() => onUndo(undo)}
      >
        {cardUndoLabel(undo, timeOf)}
      </button>
    </div>
  );
}

function ResolvedRow({
  state,
  listedHint = false,
  reviewToken,
  writable,
  speakers,
  groups,
  busy,
  onDecide,
  onEnroll,
  heard,
  onPlayLine,
  onDismissHeard,
  notice,
  resetKey = 0,
  onChooseTaken,
  onClear,
  onUndoName,
}: {
  state: LabelStateShape;
  listedHint?: boolean;
  reviewToken: string | null;
  writable: boolean;
  speakers: Speaker[];
  groups: Groups;
  busy: boolean;
  onDecide: Decide;
  onEnroll: Enroll;
  heard?: HeardNameView;
  onPlayLine?: (index: number) => void;
  onDismissHeard?: (heard: HeardNameView) => void;
  notice?: CardNotice;
  resetKey?: number;
  onChooseTaken?: (notice: CardNotice) => void;
  // Clears the voice's ruling (#901); absent, the menu doesn't offer it.
  onClear?: (label: string, decisionId: string) => void;
  // Undoes the naming or rename made here (#935); absent, no undo is shown.
  onUndoName?: (label: string, undo: LabelNameUndo) => void;
}) {
  const [expanded, setExpanded] = useState(false);
  const copy = headline(state);
  const canCreate = canSaveAsNewPerson(state, speakers);
  const cardRef = useResetFocus(resetKey);
  const pill = isHumanRuling(state)
    ? "your ruling"
    : state.resolution === "auto_enroll"
      ? "saved automatically"
      : "voice match";

  return (
    <div
      ref={cardRef}
      className={`label-card rail-row${state.paletteIndex != null ? ` spk-${state.paletteIndex}` : ""}`}
    >
      <h3 data-voice-heading={state.label} tabIndex={-1}>
        {humanizeLabel(state.label)}{" "}
        <span className={`pill ${isHumanRuling(state) ? "human" : "grounded"}`}>
          {pill}
        </span>
      </h3>
      <span className="rail-title">
        {copy.linkSpeakerId ? (
          <a href={`/speakers/${copy.linkSpeakerId}`}>{copy.title}</a>
        ) : (
          copy.title
        )}
        <Qualifier state={state} namesVoice={copy.namesVoice === true} />
        {listedHint && copy.namesVoice === true && (
          <span className="muted">, {SPEAKERS_LIST_HINT}</span>
        )}
      </span>
      <span className="muted text-sm">
        {copy.detail}{" "}
        {state.resolution === "auto_enroll" && !isConfirmable(state) && (
          <a href="/speakers" className="text-sm">
            Speakers page
          </a>
        )}
      </span>
      {writable && reviewToken && (
        <button
          type="button"
          className="rail-change text-sm secondary"
          aria-expanded={expanded}
          disabled={busy}
          onClick={() => setExpanded((open) => !open)}
        >
          {expanded ? "Hide" : "Change"}
        </button>
      )}
      {heard && onDismissHeard && (
        <HeardNameNote
          heard={heard}
          state={state}
          canName={writable && reviewToken != null && (canCreate || isNamed(speakers, heard.name))}
          busy={busy}
          onEnroll={onEnroll}
          onPlayLine={onPlayLine}
          onDismiss={onDismissHeard}
        />
      )}
      {expanded && writable && reviewToken && (
        <RulingRow
          state={state}
          speakers={speakers}
          groups={groups}
          busy={busy}
          onDecide={onDecide}
          onEnroll={onEnroll}
          mode="change"
          canCreate={canCreate}
          resetKey={resetKey}
        />
      )}
      {writable && reviewToken && onUndoName && state.nameUndo && (
        <CardNameUndo
          undo={state.nameUndo}
          busy={busy}
          onUndo={(undo) => onUndoName(state.label, undo)}
        />
      )}
      {expanded && writable && reviewToken && onClear && (
        <ClearRuling state={state} busy={busy} onClear={onClear} />
      )}
      {notice && onChooseTaken && (
        <div className="rail-row-notice" style={{ gridColumn: "1 / -1" }}>
          <CardNoticeView notice={notice} busy={busy} onChooseTaken={onChooseTaken} />
        </div>
      )}
    </div>
  );
}

/** A card under "Name the voices": a voice Voxint matched or saved by itself
 *  to an unnamed "Voice N" (voicesToName). Hear it, then type its name or
 *  pick someone already named. The name goes through the same naming flow as
 *  any card, so renaming "Voice 3" still asks first when it reaches other
 *  recordings. */
function placeholderIdsOf(speakers: readonly Speaker[]): Set<string> {
  return new Set(speakers.filter((s) => s.placeholder).map((s) => s.id));
}

/** What a card to name says about the saved voice: where it was saved when
 *  that is another recording, never its stored "Voice N" (#935). */
function railTitle(state: LabelStateShape): string {
  if (state.unnamedSaved) {
    if (state.savedFrom) return `Same voice as ${state.savedFrom}`;
    return state.resolution === "auto_enroll" ? "No name yet" : "Matched to a voice with no name yet";
  }
  return state.speakerName
    ? `${state.resolution === "auto_enroll" ? "Saved as" : "Matched to"} ${state.speakerName}`
    : shownName(state);
}

function NameVoiceRow({
  state,
  speakers,
  groups,
  busy,
  onDecide,
  onEnroll,
  onHearVoice,
  lineCounts,
  notice,
  resetKey = 0,
  onChooseTaken,
  onUndoName,
}: {
  state: LabelStateShape;
  speakers: Speaker[];
  groups: Groups;
  busy: boolean;
  onDecide: Decide;
  onEnroll: Enroll;
  onHearVoice?: (label: string) => void;
  lineCounts?: ReadonlyMap<string, number>;
  notice?: CardNotice;
  resetKey?: number;
  onChooseTaken?: (notice: CardNotice) => void;
  // Undoes the naming or rename made here (#935); absent, no undo is shown.
  onUndoName?: (label: string, undo: LabelNameUndo) => void;
}) {
  const cardRef = useResetFocus(resetKey);
  const nameDraft = useNameDraft(state.label);
  const voice = humanizeLabel(state.label);
  return (
    <div
      ref={cardRef}
      className={`label-card rail-row${state.paletteIndex != null ? ` spk-${state.paletteIndex}` : ""}`}
    >
      <h3 data-voice-heading={state.label} tabIndex={-1}>
        <span id={voiceCardNameId(state.label)}>{voice}</span>{" "}
        <span className="pill grounded">
          {state.resolution === "auto_enroll" ? "saved automatically" : "voice match"}
        </span>
      </h3>
      <span className="rail-title">
        {railTitle(state)}
      </span>
      <div className="flex items-center">
        <span className="muted text-sm">{speechText(state, lineCounts)}</span>
        {onHearVoice && (
          <button
            type="button"
            className="text-sm secondary"
            onClick={() => onHearVoice(state.label)}
          >
            Hear this voice
          </button>
        )}
      </div>
      <div className="card-actions my-1">
        <SpeakerCombobox
          key={resetKey}
          speakers={speakers}
          groups={groups}
          mode="command"
          label={`Name this voice (${voice})`}
          placeholder="Name this voice…"
          hint="Type a name, or pick someone already named"
          disabled={busy}
          excludeId={state.speakerId}
          onSelect={(id) => onDecide(state.label, "assign", id)}
          onCreate={(name) => onEnroll(state.label, name)}
          {...nameDraft}
        />
      </div>
      {onUndoName && state.nameUndo && (
        <CardNameUndo
          undo={state.nameUndo}
          busy={busy}
          onUndo={(undo) => onUndoName(state.label, undo)}
        />
      )}
      {notice && onChooseTaken && (
        <CardNoticeView notice={notice} busy={busy} onChooseTaken={onChooseTaken} />
      )}
    </div>
  );
}

interface MergePreview {
  labels: string[];
  speakerId: string | null;
  speakerName: string;
  turnsMoved: number;
  // Lines whose speaker the merge changes (#872); turnsMoved counts every
  // speaking turn of the merged voices, including ones already the target's.
  linesMoved: number;
  // Runs of the merged voices' words inside other lines that change speaker
  // (#901); absent from an older server.
  passagesMoved?: number;
  expected: Record<string, string | null>;
  // Set when the new name renames an auto-saved voice among these (#856):
  // the rename, the other recordings it reaches, and the fingerprint the
  // apply sends back so the server applies exactly what was shown.
  naming?: NamingPlan | null;
  // The run's re-match sequence the preview was made at (#935): Confirm
  // posts it back.
  rematchSeq?: number;
}

function MergePanel({
  runId,
  reviewToken,
  labelStates,
  speakers,
  groups,
  busy,
  onMerge,
  onClaimLost,
  writeGuard,
  lineCounts,
}: {
  runId: string;
  reviewToken: string | null;
  labelStates: LabelStateShape[];
  speakers: Speaker[];
  groups: Groups;
  busy: boolean;
  writeGuard: WriteGuard;
  // `superseded`: it landed, but newer labels came first; keep only its undo.
  onMerge: (data: LabelsResult, options?: { superseded?: boolean }) => void;
  onClaimLost: () => void;
  lineCounts?: ReadonlyMap<string, number>;
}) {
  // Where focus was when Preview or Confirm was pressed.
  const actionFromRef = useRef<Element | null>(null);
  const openerRef = useRef<HTMLElement>(null);
  const previewRef = useRef<HTMLDivElement>(null);
  // Set when a preview arrives, so focus moves to it (#893).
  const focusPreviewRef = useRef(false);
  const [selected, setSelected] = useState<Set<string>>(new Set());
  const [target, setTarget] = useState("");
  const [newName, setNewName] = useState("");
  // Bumped whenever the choice changes, so a preview that answers for an
  // earlier choice is dropped rather than made confirmable: Confirm merges
  // the labels the preview names, not the ticked boxes.
  const choiceSeqRef = useRef(0);
  const previewReqRef = useRef(0);
  const [preview, setPreview] = useState<MergePreview | null>(null);
  const [previewBusy, setPreviewBusy] = useState(false);
  const [mergeBusy, setMergeBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const rematch = useRematch();
  const latestSeq = useLatestSeq(rematch);
  // A preview made at another sequence than the newest known (a later
  // re-match, or a restore that lowered it) describes voices that moved: it
  // closes, and the editor's notice says what changed. The typed name stays
  // (#935).
  const previewOutdated = (candidate: MergePreview | null): boolean => {
    const known = rematch?.latest() ?? null;
    return candidate !== null && known !== null && candidate.rematchSeq != null
      && known !== candidate.rematchSeq;
  };
  useEffect(() => {
    if (preview && latestSeq !== null && preview.rematchSeq != null && latestSeq !== preview.rematchSeq) {
      choiceSeqRef.current += 1;
      setPreview(null);
    }
  }, [preview, latestSeq]);
  // The Preview button is busy while it loads, which drops its focus: move
  // focus to what the preview says, unless the operator went elsewhere.
  useEffect(() => {
    if (!preview || !focusPreviewRef.current) return;
    focusPreviewRef.current = false;
    if (focusLost(actionFromRef.current)) previewRef.current?.focus();
  }, [preview]);

  const toggleLabel = (label: string) => {
    setSelected((prev) => {
      const next = new Set(prev);
      if (next.has(label)) next.delete(label);
      else next.add(label);
      return next;
    });
    choiceSeqRef.current += 1;
    setPreview(null);
    setError(null);
  };

  const doPreview = async () => {
    if (!reviewToken || selected.size < 2 || !target) return;
    actionFromRef.current = document.activeElement;
    const seq = ++choiceSeqRef.current;
    const req = ++previewReqRef.current;
    // The preview on screen is for the choice before this one asks again, and
    // Confirm must not send it while the new one loads.
    setPreview(null);
    setPreviewBusy(true);
    setError(null);
    try {
      const body = new URLSearchParams();
      body.append("token", reviewToken);
      body.append("target", target);
      if (target === "new" && newName.trim()) {
        body.append("new_name", newName.trim());
      }
      for (const l of selected) body.append("labels", l);
      let sentSeq: number | null = null;
      const data = await sendWrite<MergePreview>(
        rematch,
        reviewToken,
        (seen) => {
          sentSeq = seen;
          return apiFetch(`/review/${runId}/merge/preview`, {
            method: "POST",
            headers: FORM_HEADERS,
            body: withSeen(body, seen).toString(),
          });
        },
        { speakerWrite: true },
      );
      if (seq !== choiceSeqRef.current) return;
      // Answered at another sequence than it was asked at (the voices moved
      // while it was built), or after a newer re-match: not made
      // confirmable. The editor reads the voices again and says what changed.
      if (answeredAtOther(sentSeq, data)) {
        await refuseMoved(rematch);
        return;
      }
      if (previewOutdated(data)) return;
      focusPreviewRef.current = true;
      setPreview(data);
    } catch (err) {
      if (seq !== choiceSeqRef.current) return;
      if (isHandled(err)) {
        setPreview(null);
      } else if (err instanceof ApiError && err.conflictKind === "claim") {
        onClaimLost();
      } else {
        // Never leave an earlier preview confirmable after a failed refresh.
        setPreview(null);
        setError(err instanceof ApiError ? err.detail : "Could not show the preview.");
      }
    } finally {
      if (req === previewReqRef.current) setPreviewBusy(false);
    }
  };

  const doMerge = async () => {
    if (!reviewToken || !preview || writeGuard.busyRef.current) return;
    if (previewOutdated(preview)) {
      setPreview(null);
      return;
    }
    actionFromRef.current = document.activeElement;
    writeGuard.busyRef.current = true;
    setMergeBusy(true);
    writeGuard.setBusy(true);
    setError(null);
    try {
      const body = new URLSearchParams();
      body.append("token", reviewToken);
      body.append("nonce", makeNonce());
      body.append("expected", JSON.stringify(preview.expected));
      if (preview.speakerId) body.append("speaker_id", preview.speakerId);
      else if (newName.trim()) body.append("display_name", newName.trim());
      if (preview.naming) body.append("naming_expected", preview.naming.fingerprint);
      for (const l of preview.labels) body.append("labels", l);
      // Confirm posts the preview's sequence, not the page's (#935).
      const { data: merged, superseded } = await sendLanded<LabelsResult>(
        rematch,
        reviewToken,
        (seen) =>
          apiFetch(`/review/${runId}/merge`, {
            method: "POST",
            headers: FORM_HEADERS,
            body: withSeen(body, seen).toString(),
          }),
        { speakerWrite: true, seen: preview.rematchSeq },
      );
      // The toast names the target as the preview did (#880), and the voices
      // it merged (#893).
      const data =
        merged.undo?.kind === "merge"
          ? {
              ...merged,
              undo: {
                ...merged.undo,
                voices: preview.labels.map(humanizeLabel),
                ...(preview.speakerId
                  ? {
                      speakerName: mergeTargetName(
                        labelStates, preview.speakerId, merged.undo.speakerName ?? preview.speakerName,
                      ),
                    }
                  : {}),
              },
            }
          : merged;
      // A preview still loading answers for a choice that is gone now.
      choiceSeqRef.current += 1;
      setPreview(null);
      setSelected(new Set());
      setTarget("");
      setNewName("");
      if (superseded) onMerge(data, { superseded: true });
      else onMerge(data);
      // The Confirm button is gone with the preview: keep focus in the panel,
      // on its heading, rather than drop it to the page (#893). The toast
      // says what the merge did.
      requestAnimationFrame(() => {
        if (focusLost(actionFromRef.current)) openerRef.current?.focus({ preventScroll: true });
      });
    } catch (err) {
      if (isHandled(err)) {
        // Voxint re-matched these voices: the editor shows what changed, and
        // the operator previews again. The typed name stays (#935).
        setPreview(null);
      } else if (err instanceof ApiError && err.conflictKind === "claim") {
        onClaimLost();
      } else if (err instanceof ApiError && err.conflictKind === "naming-plan") {
        // A re-match can also be what changed the plan.
        rematch?.note(seqOf(err.body));
        // The voice it renames changed after the preview (renamed, or now in
        // other recordings). The fresh plan may be null, meaning no voice is
        // renamed now; either way the operator previews again to see what it
        // does.
        setPreview(null);
        setError("This voice or name changed since the preview. Preview again before merging.");
      } else if (err instanceof ApiError && isBusy(err)) {
        // Voxint held the recording twice in a row; nothing was saved.
        setError(err.detail);
      } else if (err instanceof ApiError && err.status === 409) {
        // A ruling changed one of these labels after the preview. The claim is
        // fine; the operator previews again to see the current impact (#728).
        setPreview(null);
        setError("These voices changed since the preview. Preview again before merging.");
      } else {
        setError(err instanceof ApiError ? err.detail : "Could not merge these voices.");
      }
    } finally {
      writeGuard.busyRef.current = false;
      setMergeBusy(false);
      writeGuard.setBusy(false);
    }
  };

  if (labelStates.length < 2) return null;
  const nameOf = (label: string) =>
    labelStates.find((state) => state.label === label)?.displayName ?? humanizeLabel(label);
  const rename = preview?.naming ? mergeRenameCopy(preview.naming) : null;
  const targetName = preview
    ? mergeTargetName(labelStates, preview.speakerId, preview.speakerName)
    : "";
  // Merging into an unnamed voice Voxint saved keeps it unnamed (#901).
  const keepLabel =
    preview && keepsUnnamed(groups, preview.speakerId) ? `Keep as ${targetName}` : null;

  return (
    <div className="card my-2">
      <details>
        <summary ref={openerRef}>
          <h3 style={{ display: "inline" }}>Are two of these voices the same person?</h3>
        </summary>
        <p className="muted text-sm my-1">
          Tick the voices that are the same person and choose who they are.
          You see what changes before anything is saved.
        </p>
        <fieldset className="merge-labels">
          <legend className="text-sm">Same person:</legend>
          {/* One voice per row, its checkbox before its own name (#880). */}
          {labelStates.map((s) => (
            <label
              key={s.label}
              className={`text-sm${s.paletteIndex != null ? ` spk-${s.paletteIndex}` : ""}`}
              style={{ display: "flex", alignItems: "baseline", gap: ".375rem", margin: ".25rem 0" }}
            >
              <input
                type="checkbox"
                checked={selected.has(s.label)}
                disabled={busy || mergeBusy}
                onChange={() => toggleLabel(s.label)}
                style={{ flex: "none" }}
              />
              <span>
                {s.displayName}
                <span className="muted">
                  {" "}
                  ({namesOtherVoice(s.displayName, humanizeLabel(s.label))
                    ? `${humanizeLabel(s.label)}, `
                    : ""}
                  {lineCounts
                    ? countNoun(lineCounts.get(s.label) ?? 0, "line")
                    : `${Math.round(s.totalSeconds)}s`})
                </span>
              </span>
            </label>
          ))}
        </fieldset>
        <div className="flex items-center my-1">
          <span className="text-sm mr-2">Who are they?</span>
          <SpeakerCombobox
            speakers={speakers}
            groups={groups ? withKeepUnnamed(groups) : groups}
            mode="controlled"
            value={target === "new" ? "" : target}
            label="Who they are"
            placeholder={target === "new" ? newName : "Choose who they are…"}
            disabled={busy || mergeBusy}
            onSelect={(id) => {
              choiceSeqRef.current += 1;
              setTarget(id);
              setNewName("");
              setPreview(null);
            }}
            onCreate={async (name) => {
              choiceSeqRef.current += 1;
              setTarget("new");
              setNewName(name);
              setPreview(null);
              return true;
            }}
          />
        </div>
        {cannotKeepUnnamed(labelStates, selected, groups, target) && (
          <p className="muted text-sm my-1">{CANNOT_KEEP_UNNAMED}</p>
        )}
        <div className="my-1">
          <button
            type="button"
            onClick={() => void doPreview()}
            disabled={
              selected.size < 2 ||
              !target ||
              (target === "new" && !newName.trim()) ||
              previewBusy ||
              mergeBusy
            }
            className="text-sm mr-2"
          >
            {previewBusy ? "Loading…" : "Preview merge…"}
          </button>
        </div>
        {preview && (
          <div className="my-1" aria-live="polite" ref={previewRef} tabIndex={-1}>
            <p className="text-sm">
              Merge {preview.labels.map((label) => nameOf(label)).join(", ")} →{" "}
              {targetName} ({mergeMovesCopy(preview.linesMoved, preview.passagesMoved ?? 0)}).
            </p>
            {rename && (
              <div className="text-sm my-1">
                {rename.title && <p>{rename.title}</p>}
                {rename.recordings.length > 0 && (
                  <ul>
                    {rename.recordings.map((r) => (
                      <li key={r.runId}>
                        <a href={r.href}>{r.title}</a>
                      </li>
                    ))}
                    {rename.more > 0 && <li>and {rename.more} more</li>}
                  </ul>
                )}
                {rename.lines.map((line) => (
                  <p key={line} className="muted">
                    {line}
                  </p>
                ))}
              </div>
            )}
            <button
              type="button"
              onClick={() => void doMerge()}
              disabled={busy || mergeBusy}
              className="secondary text-sm mr-2"
            >
              {mergeBusy ? "Merging…" : (rename?.confirmLabel ?? keepLabel ?? "Confirm merge")}
            </button>
            <button
              type="button"
              onClick={() => setPreview(null)}
              disabled={mergeBusy}
              className="text-sm secondary"
            >
              Cancel
            </button>
          </div>
        )}
        {error && (
          <p role="alert" className="text-sm" style={{ color: "var(--error)" }}>
            {error}
          </p>
        )}
      </details>
    </div>
  );
}

export function SpeakerRail({
  runId,
  reviewToken,
  writable,
  labelStates: initialStates,
  lineOwners,
  speakers,
  onClaimLost,
  onLabelsChanged,
  onAssignment,
  onHearVoice,
  hearableLabels,
  speakerGroups,
  silentVoices,
  onSplitVoiceLine,
  heardNames,
  onPlayLine,
  writeGuard,
  claimCsrf = null,
  lineCounts,
  showAllVoices,
  onShowAllVoices,
  onGoToLines,
  matchedRosterAt = null,
}: SpeakerRailProps) {
  const stacked = useStackedEditor();
  const [ownShowAll, setOwnShowAll] = useState(false);
  const showAll = showAllVoices ?? ownShowAll;
  const setShowAll = onShowAllVoices ?? setOwnShowAll;
  const [labelStates, setLabelStates] =
    useState<LabelStateShape[]>(initialStates);
  const [localBusy, setBusy] = useState(false);
  const localBusyRef = useRef(false);
  const rematch = useRematch();
  const busyRef = writeGuard?.busyRef ?? localBusyRef;
  const busy = localBusy || (writeGuard?.busy ?? false);
  // A refusal for one voice, shown inside that voice's card (#880).
  const [notice, setNotice] = useState<CardNotice | null>(null);
  // Bumped per voice on a refusal, so its card's picker starts over.
  const [resetKeys, setResetKeys] = useState<Readonly<Record<string, number>>>({});
  const draftsRef = useRef(new Map<string, string>());
  const nameDrafts = useMemo<NameDrafts>(() => ({
    get: (label) => draftsRef.current.get(label),
    set: (label, text) => {
      if (text) draftsRef.current.set(label, text);
      else draftsRef.current.delete(label);
    },
  }), []);
  const refuse = useCallback((label: string, message: string, taken?: NameTaken) => {
    // A refusal starts the card's picker over, typed name included.
    draftsRef.current.delete(label);
    setNotice({ label, message, taken });
    setResetKeys((prev) => ({ ...prev, [label]: (prev[label] ?? 0) + 1 }));
  }, []);
  // Set when a card's action succeeds: its card may leave "Needs you", and
  // focus then goes to the next voice instead of the page (#880 item 14).
  // `pointer`: the action came from a mouse or touch, so focus moves without
  // scrolling (#893; #880 review L5 kept the rail still under the pointer).
  const refocusAfterRef = useRef<{
    index: number;
    pointer: boolean;
    toName?: boolean;
    label?: string;
    speakerId?: string | null;
  } | null>(null);
  // Set by a clear (#901): the voice whose heading takes focus once the
  // result lands, wherever its card moved to.
  const clearFocusRef = useRef<{ label: string; pointer: boolean } | null>(null);
  // The pending clear's nonce per (voice, ruling), kept for a retry.
  const clearNonces = useRef(new Map<string, string>());
  // The voice the review last played, so a list that grows under it (a
  // clear) does not play it again or jump to another voice.
  const lastHeardRef = useRef<string | null>(null);
  const railRef = useRef<HTMLDivElement>(null);
  const summaryRef = useRef<HTMLParagraphElement>(null);
  // Whether the last action in the rail came from a pointer, not a key.
  const pointerActionRef = useRef(false);
  const [reviewMode, setReviewMode] = useState<boolean>(false);
  const [reviewIndex, setReviewIndex] = useState<number>(0);
  const [reviewComplete, setReviewComplete] = useState<boolean>(false);
  const focusCardRef = useRef<HTMLDivElement | null>(null);
  // Hidden heard-name suggestions, for this page only: nothing is written.
  const [hiddenHeard, setHiddenHeard] = useState<ReadonlySet<string>>(new Set());
  const hideHeard = useCallback((heard: HeardNameView) => {
    setHiddenHeard((prev) => new Set(prev).add(heardNameKey(heard)));
  }, []);
  const heardFor = (label: string): HeardNameView | undefined => {
    const heard = heardNames?.get(label);
    return heard && !hiddenHeard.has(heardNameKey(heard)) ? heard : undefined;
  };

  const paletteMap = useRef(
    new Map(initialStates.map((s) => [s.label, s.paletteIndex])),
  );

  const applyPalette = useCallback(
    (states: LabelStateShape[]): LabelStateShape[] =>
      states.map((s) => ({
        ...s,
        paletteIndex: s.paletteIndex ?? paletteMap.current.get(s.label) ?? null,
      })),
    [],
  );

  useEffect(() => {
    setLabelStates(applyPalette(initialStates));
  }, [applyPalette, initialStates]);

  const adoptResult = useCallback(
    (data: LabelsResult) => {
      const enriched = applyPalette(data.labels);
      setLabelStates(enriched);
      onLabelsChanged({ ...data, labels: enriched });
    },
    [applyPalette, onLabelsChanged],
  );

  const adoptMerge = useCallback(
    (data: LabelsResult, options?: { superseded?: boolean }) => {
      if (options?.superseded) onLabelsChanged(data, { superseded: true });
      else adoptResult(data);
    },
    [adoptResult, onLabelsChanged],
  );

  // Remember where the acting card sat under "Needs you" (0 for any other
  // card), for the focus move after the write.
  const markRefocus = useCallback(
    (label: string) => {
      // A mouse or touch decision used to leave focus where the browser put
      // it, which is the page once the card goes (#893). It now moves too,
      // without scrolling: Safari focuses no button on click, and a scroll
      // would move the rail under the pointer (review L5).
      const rail = partition(labelStates, lineOwners);
      const index = rail.needsYou.findIndex((s) => s.label === label);
      // A voice named under "Name the voices" hands focus to the next one
      // there, so several can be named in a row (slice 10).
      const unnamed = voicesToName(rail, lineOwners, placeholderIdsOf(speakers));
      const toNameIndex = index < 0 ? unnamed.findIndex((s) => s.label === label) : -1;
      const namedSpeaker = toNameIndex >= 0 ? unnamed[toNameIndex].speakerId : null;
      refocusAfterRef.current = {
        index: Math.max(0, toNameIndex >= 0 ? toNameIndex : index),
        pointer: pointerActionRef.current,
        toName: toNameIndex >= 0,
        label,
        speakerId: namedSpeaker,
      };
    },
    [labelStates, lineOwners, speakers],
  );

  const decide = useCallback(
    async (label: string, action: string, speakerId?: string) => {
      if (!reviewToken || busyRef.current) return;
      busyRef.current = true;
      setBusy(true);
      writeGuard?.setBusy(true);
      setNotice(null);
      try {
        const body: Record<string, string> = {
          token: reviewToken,
          nonce: makeNonce(),
          action,
        };
        if (speakerId) body.speaker_id = speakerId;
        const { data: answer, superseded } = await sendLanded<LabelsResult>(
          rematch,
          reviewToken,
          (seen) =>
            apiFetch(
              `/review/${runId}/labels/${encodeURIComponent(label)}/decision`,
              {
                method: "POST",
                headers: FORM_HEADERS,
                body: withSeen(new URLSearchParams(body), seen).toString(),
              },
            ),
          { speakerWrite: true },
        );
        const data = withDecisionSummary(
          answer, label, action, humanizeLabel(label),
          speakerId ? pickedName(speakerGroups, speakers, speakerId) : null,
        );
        draftsRef.current.delete(label);
        if (superseded) {
          // Landed, but newer labels came first: keep only its undo.
          onLabelsChanged(data, { superseded: true });
          return;
        }
        markRefocus(label);
        adoptResult(data);
        if (action === "assign" && speakerId) {
          onAssignment?.(label, speakerId, data.labels);
        }
      } catch (err) {
        if (isHandled(err)) {
          // The fresh labels and what changed are on screen already (#935).
        } else if (err instanceof ApiError && err.conflictKind === "claim") {
          onClaimLost();
        } else {
          refuse(label, err instanceof ApiError ? err.detail : "Could not save this decision.");
        }
      } finally {
        busyRef.current = false;
        setBusy(false);
        writeGuard?.setBusy(false);
      }
    },
    [
      reviewToken, runId, onClaimLost, adoptResult, onLabelsChanged, onAssignment, busyRef, writeGuard, refuse,
      markRefocus, speakerGroups, speakers, rematch,
    ],
  );

  // Naming goes through the shared path: an auto-saved "Voice N" is renamed
  // in place after a confirm that names the other recordings it is in.
  const naming = useNamingFlow(runId, reviewToken);

  const enroll = useCallback(
    async (label: string, displayName: string): Promise<boolean> => {
      if (!reviewToken || busyRef.current) return false;
      if (!claimCsrf) {
        refuse(label, "Could not name this voice. Reload the page, then try again.");
        return false;
      }
      busyRef.current = true;
      setBusy(true);
      writeGuard?.setBusy(true);
      setNotice(null);
      try {
        const outcome = await naming.submit(
          `/labels/${encodeURIComponent(label)}/name-plan`,
          `/labels/${encodeURIComponent(label)}/name`,
          { display_name: displayName, csrf_token: claimCsrf },
        );
        switch (outcome.kind) {
          case "done":
            draftsRef.current.delete(label);
            if (outcome.superseded) {
              onLabelsChanged(outcome.data, { superseded: true });
              return true;
            }
            markRefocus(label);
            adoptResult(withEnrolledName(outcome.data, label, displayName));
            return true;
          case "claim-lost":
            onClaimLost();
            return false;
          case "taken":
            refuse(label, outcome.message, outcome.taken);
            return false;
          case "error":
            refuse(label, enrollErrorText(new ApiError(400, outcome.message), displayName));
            return false;
          default:
            return false;
        }
      } finally {
        busyRef.current = false;
        setBusy(false);
        writeGuard?.setBusy(false);
      }
    },
    [reviewToken, claimCsrf, naming, onClaimLost, adoptResult, onLabelsChanged, busyRef, writeGuard, refuse, markRefocus],
  );

  // Clear a voice's ruling (#901). No undo comes back: a clear can't be
  // undone, so the card asked first.
  const clearRuling = useCallback(
    async (label: string, decisionId: string) => {
      if (!reviewToken || busyRef.current) return;
      if (!claimCsrf) {
        refuse(label, "Could not clear this ruling. Reload the page, then try again.");
        return;
      }
      busyRef.current = true;
      setBusy(true);
      writeGuard?.setBusy(true);
      setNotice(null);
      // One nonce per (voice, ruling) until it succeeds: a retry after a lost
      // response then replays the clear that landed instead of being refused.
      const nonceKey = `${label}\u0000${decisionId}`;
      const nonce = clearNonces.current.get(nonceKey) ?? makeNonce();
      clearNonces.current.set(nonceKey, nonce);
      try {
        const form = new URLSearchParams({
          token: reviewToken,
          csrf_token: claimCsrf,
          decision_id: decisionId,
          nonce,
        });
        const result = await sendWrite<LabelsResult>(
          rematch,
          reviewToken,
          (seen) =>
            apiFetch(
              `/review/${runId}/labels/${encodeURIComponent(label)}/clear`,
              {
                method: "POST",
                headers: FORM_HEADERS,
                body: withSeen(form, seen).toString(),
              },
            ),
          { speakerWrite: true },
        );
        clearNonces.current.delete(nonceKey);
        // Focus stays on the cleared voice, wherever its card lands, and a
        // review keeps the voice it was on (#901 review M1).
        clearFocusRef.current = { label, pointer: pointerActionRef.current };
        if (reviewMode) {
          const current = partition(labelStates, lineOwners).needsYou[reviewIndex]?.label;
          const nextGroups = partition(applyPalette(result.labels), lineOwners);
          const kept = nextGroups.needsYou.findIndex((s) => s.label === current);
          if (kept >= 0) setReviewIndex(kept);
        }
        adoptResult(result);
      } catch (err) {
        // The server answered (a refusal, a stale voice, a lost claim): a
        // retry is a new request. Only a lost response keeps the nonce.
        if (err instanceof ApiError || isHandled(err)) clearNonces.current.delete(nonceKey);
        if (isHandled(err)) {
          // The fresh labels and what changed are on screen already (#935).
        } else if (err instanceof ApiError && err.conflictKind === "claim") {
          onClaimLost();
        } else {
          refuse(label, err instanceof ApiError ? err.detail : "Could not clear this ruling.");
        }
      } finally {
        busyRef.current = false;
        setBusy(false);
        writeGuard?.setBusy(false);
      }
    },
    [
      reviewToken, claimCsrf, runId, onClaimLost, adoptResult, busyRef, writeGuard, refuse,
      reviewMode, reviewIndex, labelStates, lineOwners, applyPalette, rematch,
    ],
  );

  // Undo a naming or rename from its card (#935). A refusal (its time ran
  // out, the name changed or was used since) shows the server's reason on the
  // card, and the voices are read again so the card drops an undo that no
  // longer applies.
  const undoName = useCallback(
    async (label: string, undo: LabelNameUndo) => {
      if (!reviewToken || busyRef.current) return;
      if (!claimCsrf) {
        refuse(label, "Could not undo. Reload the page, then try again.");
        return;
      }
      busyRef.current = true;
      setBusy(true);
      writeGuard?.setBusy(true);
      setNotice(null);
      try {
        const form = new URLSearchParams({
          token: reviewToken,
          csrf_token: claimCsrf,
          event_id: undo.eventId,
          nonce: `undo:${undo.eventId}`,
        });
        const result = await sendWrite<LabelsResult>(
          rematch,
          reviewToken,
          (seen) =>
            apiFetch(`/review/${runId}/undo/name`, {
              method: "POST",
              headers: FORM_HEADERS,
              body: withSeen(form, seen).toString(),
            }),
          { speakerWrite: false },
        );
        adoptResult(result);
      } catch (err) {
        if (isHandled(err)) {
          // The fresh labels and what changed are on screen already (#935).
        } else if (err instanceof ApiError && err.conflictKind === "claim") {
          onClaimLost();
        } else {
          refuse(label, err instanceof ApiError ? err.detail : "Could not undo.");
          // Any refusal (409 drift or expiry, 400 from a merge since): read the
          // voices again so a card drops an undo that no longer applies. The
          // editor keeps any other pending undo toast.
          // The editor's read is bound to the claim and generation and
          // time-boxed: null means it was overtaken or failed, and is dropped.
          if (err instanceof ApiError && rematch) {
            const data = await rematch.fetchLabels();
            if (data) {
              const fresh = applyPalette(data.labels);
              setLabelStates(fresh);
              onLabelsChanged({ ...data, labels: fresh }, { keepUndo: true, whole: true });
            }
          }
        }
      } finally {
        busyRef.current = false;
        setBusy(false);
        writeGuard?.setBusy(false);
      }
    },
    [
      reviewToken, claimCsrf, runId, onClaimLost, adoptResult, busyRef, writeGuard, refuse,
      rematch, applyPalette, onLabelsChanged,
    ],
  );

  const groups = partition(labelStates, lineOwners);
  const placeholderIds = placeholderIdsOf(speakers);
  // Optional naming (slice 10): matched voices that still read "Voice N".
  const toName = writable && reviewToken ? voicesToName(groups, lineOwners, placeholderIds) : [];
  // Every voice here on a listed saved voice moves with its card.
  const toNameSpeakers = new Set(toName.map((state) => state.speakerId));
  const matchedShown = groups.matchedAutomatically.filter(
    (state) => !(lineOwners.has(state.label) && toNameSpeakers.has(state.speakerId)),
  );
  const anyNameable = labelStates.some(nameableVoice);
  // Stacked, the cards come before the lines: show one card that needs you
  // and fold the rest away, so the review starts on the first screen (#893).
  // A settled rail drops below the transcript instead, and stays whole.
  const folded = stacked && !showAll && groups.needsYou.length > 0;
  const shownIndex = Math.max(0, Math.min(reviewMode ? reviewIndex : 0, groups.needsYou.length - 1));

  // After a card's action lands, focus left on the page (its card gone)
  // moves to the voice now in its place under "Needs you", else to the
  // summary line: the keyboard user keeps their place (#880 item 14).
  useEffect(() => {
    const cleared = clearFocusRef.current;
    if (cleared) {
      clearFocusRef.current = null;
      const heading = railRef.current?.querySelector<HTMLElement>(
        `[data-voice-heading="${CSS.escape(cleared.label)}"]`,
      );
      if (heading) {
        const group = heading.closest("details");
        if (group && !group.open) group.open = true;
        heading.focus({ preventScroll: cleared.pointer });
      } else {
        // Folded away on a phone: the summary keeps the place.
        summaryRef.current?.focus({ preventScroll: true });
      }
      return;
    }
    const pending = refocusAfterRef.current;
    if (!pending) return;
    refocusAfterRef.current = null;
    const active = document.activeElement;
    // Focus still inside the card just named (its "Voice N" is renamed in
    // place, so the card can outlive the write by a render) is not the
    // operator's choice: it moves on too.
    const namedCard =
      pending.toName && pending.label ? document.getElementById(voiceCardId(pending.label)) : null;
    const leftInNamedCard = active != null && namedCard != null && namedCard.contains(active);
    if (active && active !== document.body && active.isConnected && !leftInNamedCard) return;
    // The named voice may still be listed until the editor's fresh speakers
    // arrive (its "Voice N" was renamed in place), so skip it.
    const stillToName = toName.filter(
      (state) => state.label !== pending.label && state.speakerId !== pending.speakerId,
    );
    if (pending.toName && stillToName.length > 0) {
      // The next voice still to name, its name box ready (not its input: a
      // phone keyboard should open only when the operator taps).
      const nextToName = stillToName[Math.min(pending.index, stillToName.length - 1)];
      const card = document.getElementById(voiceCardId(nextToName.label));
      const trigger = card?.querySelector<HTMLElement>(".speaker-combobox-trigger") ?? card;
      trigger?.focus({ preventScroll: pending.pointer });
      return;
    }
    // Folded, the next voice is the one card still shown.
    const next = groups.needsYou[folded ? shownIndex : Math.min(pending.index, groups.needsYou.length - 1)];
    const target = next ? document.getElementById(voiceCardId(next.label)) : summaryRef.current;
    if (pending.pointer) {
      target?.focus({ preventScroll: true });
      return;
    }
    if (!next && isStackedEditor()) {
      // Stacked, the rail drops below the transcript once no voice needs
      // naming: focus its summary without the long scroll down, and show the
      // top of the editor instead (#880 delta D1).
      target?.focus({ preventScroll: true });
      target?.closest(".me-layout")?.scrollIntoView({ block: "start" });
      return;
    }
    target?.focus({ preventScroll: false });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [labelStates]);

  const chooseTaken = useCallback(
    (offer: CardNotice) => {
      if (!offer.taken) return;
      setNotice(null);
      void decide(offer.label, "assign", offer.taken.speakerId);
    },
    [decide],
  );
  const reviewContext = useRef({
    needsYou: groups.needsYou,
    reviewIndex,
    onHearVoice,
  });

  // Keep fresh data without restarting review when partition or callback identities change.
  useEffect(() => {
    reviewContext.current = {
      needsYou: groups.needsYou,
      reviewIndex,
      onHearVoice,
    };
  });

  useEffect(() => {
    if (!reviewMode) return;
    const {
      needsYou,
      reviewIndex: index,
      onHearVoice: hearVoice,
    } = reviewContext.current;
    if (needsYou.length === 0) {
      lastHeardRef.current = null;
      setReviewMode(false);
      setReviewIndex(0);
      setReviewComplete(true);
      return;
    }
    const nextIndex: number = Math.max(0, Math.min(index, needsYou.length - 1));
    setReviewIndex(nextIndex);
    const next = needsYou[nextIndex].label;
    // Still on the voice it played (a cleared voice joined the list): play
    // nothing, or the operator hears a voice they did not move to.
    if (next === lastHeardRef.current) return;
    lastHeardRef.current = next;
    hearVoice?.(next);
  }, [groups.needsYou.length, reviewMode]);

  useEffect(() => {
    if (!reviewMode) lastHeardRef.current = null;
  }, [reviewMode]);

  const focusedLabel: string | undefined = groups.needsYou[reviewIndex]?.label;
  useEffect(() => {
    if (!reviewMode) return;
    focusCardRef.current?.focus({ preventScroll: true });
    focusCardRef.current?.scrollIntoView({
      behavior: window.matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth",
      block: "nearest",
    });
    // Keyed on the voice, not its index: a clear that files a voice ahead of
    // it moves the index, and must not pull focus off the cleared voice.
  }, [reviewMode, focusedLabel]);

  useEffect(() => {
    if (!reviewComplete) return;
    const timeout: number = window.setTimeout(
      () => setReviewComplete(false),
      3000,
    );
    return () => window.clearTimeout(timeout);
  }, [reviewComplete]);

  const settled = groups.needsYou.length === 0;
  const decideFromRow: Decide = (label, action, speakerId) => {
    void decide(label, action, speakerId);
  };
  const enrollFromRow: Enroll = (label, name) => enroll(label, name);
  // Stacked, while a voice needs you: what is folded away, the toggle, and
  // the jump to the lines. One voice alone leaves nothing to fold.
  const foldControls = stacked && groups.needsYou.length > 0 ? (
    <div className="rail-fold card-actions text-sm">
      <span>{moreVoicesText(groups.needsYou.length - 1)}</span>
      {labelStates.length > 1 && (
        <button
          type="button"
          className="text-sm secondary"
          onClick={() => setShowAll(!showAll)}
        >
          {showAll ? "Show fewer voices" : "Show all voices"}
        </button>
      )}
      {onGoToLines && (
        <button type="button" className="text-sm secondary" onClick={onGoToLines}>
          Go to the lines
        </button>
      )}
    </div>
  ) : null;

  return (
    <NameDraftsContext.Provider value={nameDrafts}>
    <div
      ref={railRef}
      className="lib-sidebar"
      role="complementary"
      aria-label="Speaker rail"
      // Capture phase: the pickers stop their keys from bubbling, so a
      // bubbling handler never saw the keys of a keyboard naming that
      // followed a click, and the click's flag stuck (browser lane bug 2).
      onPointerDownCapture={() => {
        pointerActionRef.current = true;
      }}
      onKeyDownCapture={() => {
        pointerActionRef.current = false;
      }}
    >
      <p className="rail-summary" aria-live="polite" ref={summaryRef} tabIndex={-1}>
        {summary(groups, coverage(labelStates), toName.length)}
      </p>
      {reviewComplete && groups.needsYou.length === 0 && (
        <p role="status" className="text-sm">
          All voices identified
        </p>
      )}
      {groups.needsYou.length > 0 && (
        <section className="rail-group" aria-labelledby="rail-needs-you">
          <h3 id="rail-needs-you" className="rail-group-title">
            {reviewMode ? (
              <>Reviewing · {groups.needsYou.length} remaining</>
            ) : (
              <>
                Needs you{" "}
                <span className="muted">({groups.needsYou.length})</span>
              </>
            )}{" "}
            <button
              type="button"
              className="text-sm secondary"
              onClick={() => {
                setReviewComplete(false);
                setReviewIndex(0);
                setReviewMode(!reviewMode);
              }}
            >
              {reviewMode ? "Exit review" : "Review voices"}
            </button>
          </h3>
          {groups.needsYou.map((state, index) => (folded && index !== shownIndex) ? null : (
            <Fragment key={state.label}>
            <div
              id={voiceCardId(state.label)}
              // The editor's "Go to" and "Start reviewing" focus this wrapper
              // (#872). It takes its name from the card's own heading, so a
              // screen reader does not say the name twice.
              role="group"
              aria-labelledby={voiceCardNameId(state.label)}
              ref={
                reviewMode && index === reviewIndex ? focusCardRef : undefined
              }
              className={
                reviewMode && index === reviewIndex
                  ? "rail-review-focus"
                  : undefined
              }
              tabIndex={-1}
            >
              <SpeakerCard
                state={state}
                checkedAt={matchedRosterAt}
                reviewToken={reviewToken}
                writable={writable}
                speakers={speakers}
                groups={speakerGroups}
                busy={busy}
                onDecide={decideFromRow}
                onEnroll={enrollFromRow}
                onHearVoice={
                  onHearVoice && hearableLabels?.has(state.label)
                    ? onHearVoice
                    : undefined
                }
                onHearSameVoice={
                  onHearVoice && state.sameVoiceAs && hearableLabels?.has(state.sameVoiceAs.label)
                    ? onHearVoice
                    : undefined
                }
                mergeShown={!folded}
                silent={silentVoices?.get(state.label)}
                onSplitLine={onSplitVoiceLine}
                heard={heardFor(state.label)}
                onPlayLine={onPlayLine}
                onDismissHeard={hideHeard}
                notice={notice?.label === state.label ? notice : undefined}
                resetKey={resetKeys[state.label] ?? 0}
                onChooseTaken={chooseTaken}
                anotherNameable={anyNameable}
                lineCounts={lineCounts}
                onUndoName={(label, undo) => void undoName(label, undo)}
              />
            </div>
            {index === shownIndex && foldControls}
            </Fragment>
          ))}
        </section>
      )}
      {!folded && toName.length > 0 && (
        <section className="rail-group" aria-labelledby="rail-to-name">
          <h3 id="rail-to-name" className="rail-group-title">
            Name the voices <span className="muted">({toName.length})</span>
          </h3>
          <p className="muted text-sm">
            Voxint saved {toName.length === 1 ? "this voice" : "these voices"} without a name.
            A name shows on every line and download here, and wherever Voxint
            recognises the voice in later recordings. This is optional.
          </p>
          {toName.map((state) => (
            <div
              key={state.label}
              id={voiceCardId(state.label)}
              role="group"
              aria-labelledby={voiceCardNameId(state.label)}
              tabIndex={-1}
            >
              <NameVoiceRow
                state={state}
                speakers={speakers}
                groups={speakerGroups}
                busy={busy}
                onDecide={decideFromRow}
                onEnroll={enrollFromRow}
                onHearVoice={
                  onHearVoice && hearableLabels?.has(state.label) ? onHearVoice : undefined
                }
                lineCounts={lineCounts}
                notice={notice?.label === state.label ? notice : undefined}
                resetKey={resetKeys[state.label] ?? 0}
                onChooseTaken={chooseTaken}
                onUndoName={(label, undo) => void undoName(label, undo)}
              />
            </div>
          ))}
        </section>
      )}
      {!folded && groups.tooShort.length > 0 && (
        <details className="rail-group">
          <summary className="rail-group-title">
            Too little speech to identify{" "}
            <span className="muted">({groups.tooShort.length})</span>
          </summary>
          {groups.tooShort.map((state) => (
            <SpeakerCard
              key={state.label}
              state={state}
              checkedAt={matchedRosterAt}
              reviewToken={reviewToken}
              writable={writable}
              speakers={speakers}
              groups={speakerGroups}
              busy={busy}
              onDecide={decideFromRow}
              onEnroll={enrollFromRow}
              onHearVoice={
                onHearVoice && hearableLabels?.has(state.label)
                  ? onHearVoice
                  : undefined
              }
              onHearSameVoice={
                onHearVoice && state.sameVoiceAs && hearableLabels?.has(state.sameVoiceAs.label)
                  ? onHearVoice
                  : undefined
              }
              mergeShown={!folded}
              silent={silentVoices?.get(state.label)}
              onSplitLine={onSplitVoiceLine}
              heard={heardFor(state.label)}
              onPlayLine={onPlayLine}
              onDismissHeard={hideHeard}
              notice={notice?.label === state.label ? notice : undefined}
              resetKey={resetKeys[state.label] ?? 0}
              onChooseTaken={chooseTaken}
              anotherNameable={anyNameable}
              lineCounts={lineCounts}
              tooShort
              onUndoName={(label, undo) => void undoName(label, undo)}
            />
          ))}
        </details>
      )}
      {!folded && matchedShown.length > 0 && (
        <details className="rail-group" open={settled || undefined}>
          <summary className="rail-group-title">
            Matched automatically{" "}
            <span className="muted">
              ({matchedShown.length})
            </span>
          </summary>
          {matchedShown.map((state) => (
            <ResolvedRow
              key={state.label}
              state={state}
              listedHint={readsLikeAnotherVoice(labelStates, state)}
              reviewToken={reviewToken}
              writable={writable}
              speakers={speakers}
              groups={speakerGroups}
              busy={busy}
              onDecide={decideFromRow}
              onEnroll={enrollFromRow}
              heard={heardFor(state.label)}
              onPlayLine={onPlayLine}
              onDismissHeard={hideHeard}
              notice={notice?.label === state.label ? notice : undefined}
              resetKey={resetKeys[state.label] ?? 0}
              onChooseTaken={chooseTaken}
              onUndoName={(label, undo) => void undoName(label, undo)}
            />
          ))}
        </details>
      )}
      {!folded && groups.yourRulings.length > 0 && (
        <details className="rail-group" open={settled || undefined}>
          <summary className="rail-group-title">
            Voices you settled{" "}
            <span className="muted">({groups.yourRulings.length})</span>
          </summary>
          {groups.yourRulings.map((state) => (
            <ResolvedRow
              key={state.label}
              state={state}
              listedHint={readsLikeAnotherVoice(labelStates, state)}
              reviewToken={reviewToken}
              writable={writable}
              speakers={speakers}
              groups={speakerGroups}
              busy={busy}
              onDecide={decideFromRow}
              onEnroll={enrollFromRow}
              notice={notice?.label === state.label ? notice : undefined}
              resetKey={resetKeys[state.label] ?? 0}
              onChooseTaken={chooseTaken}
              onClear={(label, decisionId) => void clearRuling(label, decisionId)}
              onUndoName={(label, undo) => void undoName(label, undo)}
            />
          ))}
        </details>
      )}
      {!folded && writable && reviewToken && (
        <MergePanel
          runId={runId}
          reviewToken={reviewToken}
          labelStates={labelStates}
          speakers={speakers}
          groups={speakerGroups}
          busy={busy}
          writeGuard={writeGuard ?? { busy, busyRef, setBusy }}
          onMerge={adoptMerge}
          onClaimLost={onClaimLost}
          lineCounts={lineCounts}
        />
      )}
      {naming.dialog}
    </div>
    </NameDraftsContext.Provider>
  );
}
