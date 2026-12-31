import { useEffect, useId, useLayoutEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";

import { SpeakerCombobox, type Speaker } from "./SpeakerCombobox";
import { unnamedVoiceLabel, unnamedVoiceName, type SpeakerGroup } from "../lib/speaker-groups";
import { NameVoiceForm } from "./NameVoiceForm";

export interface SpeakerAssignPopoverProps {
  anchorRect: DOMRect;
  currentSpeaker: string;
  currentSpeakerId: string | null;
  // The speaker's stored name, which Rename starts from and names. The line
  // may show it with a "(saved voice)" qualifier (#846), which is never part
  // of a name. Defaults to currentSpeaker.
  renameFrom?: string;
  currentLabel: string | null;
  resolved: boolean;
  labelSegmentCount: number;
  speakers: readonly Speaker[];
  // The picker's choices under headings (audit P3); absent lists `speakers`.
  speakerGroups?: readonly SpeakerGroup<Speaker>[];
  onAssign: (speakerId: string, scope: "segment" | "label") => void;
  // Absent when a new name can't save this voice as a new person (it has no
  // voice sample, #880): the menu then offers no Create row.
  onCreate?: (name: string, scope: "segment" | "label") => Promise<boolean>;
  // Whether a typed new name may name the whole voice from "Just this line":
  // only for a voice with no name yet, on a line that follows it. The
  // editor decides; absent, the create row is offered at "All lines" only.
  createAtLine?: boolean;
  // How many of the voice's lines follow it (no speaker of their own): the
  // lines naming it reaches. Defaults to labelSegmentCount.
  followingLineCount?: number;
  // One of this recording's unnamed voices, picked from the menu (#880): name
  // it, then give it the scope's lines. True when the name was saved.
  onNameVoice?: (label: string, name: string, scope: "segment" | "label") => Promise<boolean>;
  onReset: (scope: "segment" | "label") => void;
  onRename: (newName: string) => void;
  onClose: () => void;
  onHearVoice?: () => void;
  // Roster voices already heard in this recording (issue #571). Each gets a
  // button that plays one of that speaker's lines, so the operator can compare
  // before choosing. Omitted when playback cannot seek.
  comparableSpeakers?: readonly Speaker[];
  onHearSpeaker?: (speakerId: string) => void;
  // Roster voices with a confirmed line in ANOTHER recording (issue #714),
  // already narrowed and sorted by the editor. Each button plays a short clip
  // of that line; it does not need this recording's playback to seek.
  otherRecordingSpeakers?: readonly Speaker[];
  onHearOtherRecording?: (speakerId: string) => void;
  disabled?: boolean;
}

const styles = `
.sp-popover {
  position: fixed; z-index: 1000; box-sizing: border-box;
  width: 20rem; max-width: calc(100vw - 16px); max-height: calc(100dvh - 16px);
  overflow: auto; padding: .5rem; border: 1px solid var(--line);
  border-radius: var(--r-sm, 6px); background: var(--surface);
  color: var(--ink); box-shadow: var(--shadow-1, 0 4px 16px #0003);
  font: inherit; font-size: var(--t-sm, .875rem);
}
.sp-popover .speaker-combobox { display: block; }
.sp-popover .speaker-combobox-input,
.sp-popover .speaker-combobox-trigger { box-sizing: border-box; width: 100%; }
.sp-popover .speaker-combobox-list {
  position: static; max-height: 10rem; box-shadow: none; border: 0;
}
.sp-actions, .sp-scope {
  margin: .5rem 0 0; padding: .5rem 0 0; border: 0;
  border-top: 1px solid var(--line); min-width: 0;
}
.sp-action, .sp-save, .sp-cancel {
  border: 0; border-radius: var(--r-sm, 4px); background: transparent;
  color: inherit; font: inherit; padding: .375rem .5rem; cursor: pointer;
}
.sp-action { display: block; width: 100%; text-align: left; overflow-wrap: anywhere; }
.sp-action:hover, .sp-save:hover, .sp-cancel:hover { background: var(--surface-2); }
.sp-popover :focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
.sp-popover :disabled { opacity: .5; cursor: not-allowed; }
.sp-scope label { display: flex; align-items: baseline; gap: .375rem; padding: .25rem; }
.sp-scope input { accent-color: var(--accent); }
.sp-rename { display: grid; gap: .375rem; }
.sp-name {
  box-sizing: border-box; width: 100%; min-width: 0; padding: .375rem .5rem;
  background: var(--surface); color: var(--ink); font: inherit;
  border: 1px solid var(--line); border-radius: var(--r-sm, 4px);
}
.sp-rename-buttons { display: flex; justify-content: flex-end; gap: .25rem; }
.sp-compare { margin: .25rem 0 0; padding: 0 .5rem; }
.sp-compare p { margin: 0 0 .25rem; color: var(--ink-2, inherit); }
.sp-compare-other summary { margin: 0 0 .25rem; cursor: pointer; color: var(--ink-2, inherit); }
.sp-compare ul { display: flex; flex-wrap: wrap; gap: .25rem; margin: 0; padding: 0; list-style: none; }
.sp-compare button {
  border: 1px solid var(--line); border-radius: var(--r-sm, 4px);
  background: transparent; color: inherit; font: inherit;
  padding: .25rem .5rem; cursor: pointer; overflow-wrap: anywhere;
}
.sp-compare button:hover { background: var(--surface-2); }
`;

export function SpeakerAssignPopover({
  anchorRect,
  currentSpeaker,
  currentSpeakerId,
  renameFrom = currentSpeaker,
  currentLabel,
  resolved,
  labelSegmentCount,
  speakers,
  speakerGroups,
  onAssign,
  onCreate,
  createAtLine = false,
  followingLineCount,
  onNameVoice,
  onReset,
  onRename,
  onClose,
  onHearVoice,
  comparableSpeakers = [],
  onHearSpeaker,
  otherRecordingSpeakers = [],
  onHearOtherRecording,
  disabled = false,
}: SpeakerAssignPopoverProps) {
  const uid = useId();
  const panelRef = useRef<HTMLDivElement>(null);
  const triggerRef = useRef<HTMLElement | null>(null);
  const renameRef = useRef<HTMLInputElement>(null);
  const renameButtonRef = useRef<HTMLButtonElement>(null);
  const [scope, setScope] = useState<"segment" | "label">(
    resolved ? "segment" : "label",
  );
  const [renaming, setRenaming] = useState(false);
  const [name, setName] = useState(renameFrom);
  const [creating, setCreating] = useState(false);
  // The unnamed voice being named from the menu, or null (#880).
  const [namingVoice, setNamingVoice] = useState<{ label: string; voice: string } | null>(null);
  // The other-recordings group starts expanded when it is the only comparison
  // on offer, collapsed under the in-recording list otherwise. null = the
  // operator has not toggled it, so the default still applies (the list can
  // arrive after the menu opened).
  const [otherOpen, setOtherOpen] = useState<boolean | null>(null);
  const defaultOtherOpen = !(onHearSpeaker && comparableSpeakers.length > 0);
  const busy = disabled || creating;
  const mountedRef = useRef(false);

  useLayoutEffect(() => {
    mountedRef.current = true;
    if (!triggerRef.current && document.activeElement instanceof HTMLElement) {
      triggerRef.current = document.activeElement;
    }
    const panel = panelRef.current;
    panel?.focus({ preventScroll: true });
    return () => {
      mountedRef.current = false;
      const active = document.activeElement;
      if (panel?.contains(active) || active === document.body) {
        triggerRef.current?.focus({ preventScroll: true });
      }
    };
    // Capture the opener once, before the combobox focuses its input.
  }, []);

  useLayoutEffect(() => {
    const panel = panelRef.current;
    if (!panel) return;
    const position = () => {
      const { width, height } = panel.getBoundingClientRect();
      const margin = 8;
      const below = anchorRect.bottom + 4;
      const above = anchorRect.top - height - 4;
      const top = below + height > window.innerHeight - margin ? above : below;
      panel.style.left = `${Math.max(margin, Math.min(anchorRect.left, window.innerWidth - width - margin))}px`;
      panel.style.top = `${Math.max(margin, Math.min(top, window.innerHeight - height - margin))}px`;
    };
    position();
    const observer = new ResizeObserver(position);
    observer.observe(panel);
    window.addEventListener("resize", position);
    return () => {
      observer.disconnect();
      window.removeEventListener("resize", position);
    };
  }, [anchorRect]);

  useEffect(() => {
    const panel = panelRef.current;
    if (!panel) return;
    const onFocusOut = () => {
      requestAnimationFrame(() => {
        if (!mountedRef.current) return;
        if (!panelRef.current?.contains(document.activeElement)) onClose();
      });
    };
    panel.addEventListener("focusout", onFocusOut);
    return () => panel.removeEventListener("focusout", onFocusOut);
  }, [onClose]);

  useEffect(() => {
    // Outside means outside along the event's own path, fixed at dispatch. A
    // click inside can swap its target out before this listener runs (the
    // Rename button becomes the rename form), and a detached target is not
    // `contains`-ed by the panel any more.
    const onClick = (event: MouseEvent) => {
      const panel = panelRef.current;
      if (panel && !event.composedPath().includes(panel)) onClose();
    };
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape" && !event.isComposing) {
        event.preventDefault();
        onClose();
      }
    };
    // The menu is placed against its anchor, so a scroll that moves the anchor
    // closes it. Scrolls that leave the anchor where it was don't (#716): one
    // inside the panel (its list, a focused input), or the browser bringing the
    // focused opener into view. That scroll lands before the anchor is measured,
    // but its event only fires on the next frame, after this listener exists.
    const onScroll = (event: Event) => {
      const panel = panelRef.current;
      if (event.target instanceof Node && panel?.contains(event.target)) return;
      const anchor = triggerRef.current;
      if (anchor?.isConnected) {
        const now = anchor.getBoundingClientRect();
        if (
          Math.abs(now.top - anchorRect.top) < 1 &&
          Math.abs(now.left - anchorRect.left) < 1
        ) {
          return;
        }
      }
      onClose();
    };
    window.addEventListener("scroll", onScroll, { capture: true, passive: true });
    document.addEventListener("click", onClick);
    document.addEventListener("keydown", onKeyDown, true);
    return () => {
      window.removeEventListener("scroll", onScroll, { capture: true });
      document.removeEventListener("click", onClick);
      document.removeEventListener("keydown", onKeyDown, true);
    };
  }, [onClose, anchorRect]);

  // The voice being named was named or ruled meanwhile: drop its box
  // (review M1). Not while the box's own submit is out (`creating`): its
  // naming step takes the voice off the list first (delta D1).
  useEffect(() => {
    if (!namingVoice || creating) return;
    const listed = speakerGroups?.some((group) =>
      group.speakers.some((s) => s.id === `voice:${namingVoice.label}` && !s.unavailable),
    );
    if (!listed) setNamingVoice(null);
  }, [namingVoice, speakerGroups, creating]);

  useEffect(() => {
    if (renaming) {
      renameRef.current?.focus();
      renameRef.current?.select();
    }
  }, [renaming]);

  return createPortal(
    <div
      ref={panelRef}
      className="sp-popover"
      role="dialog"
      aria-label={`Assign speaker for ${currentSpeaker}`}
      aria-busy={creating}
      tabIndex={-1}
      data-speaker-label={currentLabel ?? undefined}
    >
      <style>{styles}</style>
      {namingVoice && onNameVoice ? (
        <NameVoiceForm
          inputId={`${uid}-voice-name`}
          className="sp-rename"
          label={
            scope === "label"
              ? `Name ${namingVoice.voice} to give it all lines with this voice`
              : `Name ${namingVoice.voice} to give it this line`
          }
          submitLabel={scope === "label" ? "Name and give these lines" : "Name and give this line"}
          busy={disabled}
          onSubmit={async (voiceName) => {
            setCreating(true);
            try {
              const ok = await onNameVoice(namingVoice.label, voiceName, scope);
              if (ok && mountedRef.current) onClose();
              return ok;
            } finally {
              if (mountedRef.current) setCreating(false);
            }
          }}
          onCancel={() => setNamingVoice(null)}
        />
      ) : (
      <SpeakerCombobox
        speakers={speakers}
        groups={speakerGroups}
        mode="controlled"
        value={currentSpeakerId ?? undefined}
        label="Choose speaker"
        placeholder={onCreate ? "Search or create speaker…" : "Search speakers…"}
        autoFocus
        dismissOnOutsidePress={false}
        disabled={busy}
        onSelect={(speakerId) => {
          if (busy) return;
          const label = unnamedVoiceLabel(speakerId);
          if (label != null) {
            if (onNameVoice) setNamingVoice({ label, voice: unnamedVoiceName(speakerGroups, speakerId) });
            return;
          }
          onAssign(speakerId, scope);
          onClose();
        }}
        // A new name always names the whole voice (the naming flow covers
        // every line of it), so at "Just this line" the row says so.
        createLabel={
          scope === "segment"
            ? (typed) => `Name this voice \u201c${typed}\u201d ${createLineWords(followingLineCount ?? labelSegmentCount, labelSegmentCount)}`
            : undefined
        }
        onCreate={onCreate && (scope === "label" || createAtLine) ? async (speakerName) => {
          if (busy) return false;
          setCreating(true);
          try {
            const ok = await onCreate(speakerName, scope);
            if (ok && mountedRef.current) onClose();
            return ok;
          } finally {
            if (mountedRef.current) setCreating(false);
          }
        } : undefined}
      />
      )}
      <div className="sp-actions">
        {onHearVoice && (
          <button
            type="button"
            className="sp-action"
            disabled={busy}
            onClick={onHearVoice}
          >
            ▸ Hear this voice
          </button>
        )}
        {onHearSpeaker && comparableSpeakers.length > 0 && (
          <div className="sp-compare">
            <p id={`${uid}-compare`}>Compare with a voice named in this recording:</p>
            {/* role="list": list-style:none drops the implicit role in WebKit. */}
            <ul role="list" aria-labelledby={`${uid}-compare`}>
              {comparableSpeakers.map((speaker) => (
                <li key={speaker.id}>
                  <button
                    type="button"
                    disabled={busy}
                    aria-label={`Hear ${speaker.displayName}`}
                    onClick={() => onHearSpeaker(speaker.id)}
                  >
                    ▸ {speaker.displayName}
                  </button>
                </li>
              ))}
            </ul>
          </div>
        )}
        {onHearOtherRecording && otherRecordingSpeakers.length > 0 && (
          <details
            className="sp-compare sp-compare-other"
            open={otherOpen ?? defaultOtherOpen}
            onToggle={(event) => {
              // Prop-driven open changes also emit toggle; only remember a
              // departure from the rendered state (the operator's choice).
              const open = event.currentTarget.open;
              if (open !== (otherOpen ?? defaultOtherOpen)) setOtherOpen(open);
            }}
          >
            <summary id={`${uid}-compare-other`}>Compare with a voice from another recording</summary>
            <ul role="list" aria-labelledby={`${uid}-compare-other`}>
              {otherRecordingSpeakers.map((speaker) => (
                <li key={speaker.id}>
                  <button
                    type="button"
                    disabled={busy}
                    aria-label={`Hear ${speaker.displayName} from another recording`}
                    onClick={() => onHearOtherRecording(speaker.id)}
                  >
                    ▸ {speaker.displayName}
                  </button>
                </li>
              ))}
            </ul>
          </details>
        )}
        {currentSpeakerId !== null &&
          (renaming ? (
            <form
              className="sp-rename"
              onSubmit={(event) => {
                event.preventDefault();
                if (busy || !name.trim()) return;
                onRename(name.trim());
                onClose();
              }}
            >
              <label htmlFor={`${uid}-name`}>Rename “{renameFrom}”</label>
              <input
                ref={renameRef}
                id={`${uid}-name`}
                className="sp-name"
                value={name}
                onChange={(event) => setName(event.target.value)}
                disabled={busy}
                autoComplete="off"
                maxLength={120}
              />
              <div className="sp-rename-buttons">
                <button
                  type="button"
                  className="sp-cancel"
                  disabled={busy}
                  onClick={() => {
                    setRenaming(false);
                    requestAnimationFrame(() =>
                      renameButtonRef.current?.focus(),
                    );
                  }}
                >
                  Cancel
                </button>
                <button
                  type="submit"
                  className="sp-save"
                  disabled={busy || !name.trim()}
                >
                  Save
                </button>
              </div>
            </form>
          ) : (
            <button
              ref={renameButtonRef}
              type="button"
              className="sp-action"
              disabled={busy}
              onClick={() => {
                setName(renameFrom);
                setRenaming(true);
              }}
            >
              ✎ Rename “{renameFrom}”…
            </button>
          ))}
        <button
          type="button"
          className="sp-action"
          disabled={busy}
          onClick={() => {
            if (busy) return;
            onReset(scope);
            onClose();
          }}
        >
          ↺ Reset to detected speaker
        </button>
      </div>
      <fieldset
        className="sp-scope"
        aria-label="Assignment scope"
        disabled={busy}
      >
        <label>
          <input
            type="radio"
            name={`${uid}-scope`}
            value="label"
            checked={scope === "label"}
            onChange={() => setScope("label")}
          />
          <span>All lines with this voice ({labelSegmentCount})</span>
        </label>
        <label>
          <input
            type="radio"
            name={`${uid}-scope`}
            value="segment"
            checked={scope === "segment"}
            onChange={() => setScope("segment")}
          />
          <span>Just this line</span>
        </label>
      </fieldset>
    </div>,
    document.body,
  );
}

/** Where a new name lands, for the create row at "Just this line": every line
 *  of the voice, or only those that follow it when some have their own
 *  speaker (naming the voice leaves those as they are). */
function createLineWords(following: number, total: number): string {
  if (following === total) return total === 1 ? "on its one line" : `on all ${total} lines`;
  return `on the ${following} of its ${total} lines that follow it`;
}
