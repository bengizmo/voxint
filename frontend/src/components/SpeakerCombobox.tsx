import {
  useCallback,
  useEffect,
  useId,
  useMemo,
  useRef,
  useState,
  type KeyboardEvent,
} from "react";

import { moveActive, rankItems } from "../lib/combobox";
import { pickedName, rowNameKey, SPEAKERS_LIST_HINT, type SpeakerGroup } from "../lib/speaker-groups";

// `unavailable`: a row listed only to hold its number (delta D2); it can't be
// chosen, and the text says why. `hint`: secondary text after the name.
export type Speaker = {
  id: string;
  displayName: string;
  placeholder?: boolean;
  unavailable?: string;
  hint?: string;
  alias?: string;
};

type CreateAction = "create";
type InheritAction = "inherit";
type SpecialRow = CreateAction | InheritAction;

interface SpeakerComboboxProps {
  // The whole roster: an exact-name match and the controlled value's label
  // are looked up here, so a speaker the groups leave out still names itself.
  speakers: readonly Speaker[];
  // The choices to list, under headings (audit P3). Absent: list `speakers`.
  groups?: readonly SpeakerGroup<Speaker>[];
  mode: "command" | "controlled";
  value?: string;
  onSelect: (speakerId: string) => void;
  onCreate?: (name: string) => Promise<boolean>;
  // The create row's wording for a typed name. Absent: `Create "<name>"`.
  createLabel?: (name: string) => string;
  onInherit?: () => void;
  // The reset row's wording. Absent: "↺ Reset to detected speaker".
  inheritLabel?: string;
  placeholder?: string;
  // Placeholder for the open text box, when it should say more than the
  // closed trigger (e.g. that typing a new name creates a person). Defaults
  // to `placeholder`.
  hint?: string;
  label: string;
  disabled?: boolean;
  digitPrefixes?: boolean;
  autoFocus?: boolean;
  // Close the list on a press outside it. A host that lays the list out in
  // flow (the assign popover) turns this off: collapsing the list on mousedown
  // moves everything below it, so the mouseup lands elsewhere and the click
  // the operator aimed at a control under the list is lost.
  dismissOnOutsidePress?: boolean;
  // A speaker the list leaves out: a voice's own speaker on its card, since
  // giving a voice to itself changes nothing. Its name still counts as taken.
  excludeId?: string | null;
  // A name typed here and not yet used, kept by the host across a remount
  // (#935: a re-match can move a voice's card to another group). The box
  // opens with it, and reports every change of its text.
  draft?: string;
  onDraftChange?: (text: string) => void;
}

const COUNT_WORDS = ["", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine"];

/** The name a row the typed text matches exactly reads as, by its shown
 *  name or else its speakers-list one. */
function typedName(rows: readonly Speaker[], typed: string): string | undefined {
  for (const row of rows) {
    if (rowNameKey(row.displayName) === typed) return row.displayName.replace(/ \(no name yet\)$/, "");
  }
  return rows.find((row) => row.alias?.toLowerCase() === typed)?.alias;
}

/** The note Enter shows when the typed name fits more than one speaker. */
export function ambiguityText(count: number, name: string): string {
  return `${COUNT_WORDS[count] ?? String(count)} voices are called ${name}. Choose one.`;
}

export function SpeakerCombobox({
  speakers,
  groups,
  mode,
  value,
  onSelect,
  onCreate,
  createLabel,
  onInherit,
  inheritLabel,
  placeholder = "Choose speaker…",
  hint,
  label,
  disabled = false,
  digitPrefixes = false,
  autoFocus = false,
  dismissOnOutsidePress = true,
  excludeId = null,
  draft,
  onDraftChange,
}: SpeakerComboboxProps) {
  const uid = useId();
  const listboxId = `${uid}-listbox`;
  const optionId = (idx: number) => `${uid}-opt-${idx}`;

  const [open, setOpen] = useState(autoFocus || !!draft);
  const [query, setQuery] = useState(draft ?? "");
  const onDraftChangeRef = useRef(onDraftChange);
  onDraftChangeRef.current = onDraftChange;
  useEffect(() => {
    onDraftChangeRef.current?.(query);
  }, [query]);
  const [activeIndex, setActiveIndex] = useState(0);
  const [creating, setCreating] = useState(false);
  // Whether the arrow keys moved the highlight since the query last changed,
  // and the note an ambiguous Enter shows (#880, maintainer decision).
  const [navigated, setNavigated] = useState(false);
  const [ambiguityNote, setAmbiguityNote] = useState<string | null>(null);

  const wrapRef = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLInputElement>(null);
  const listRef = useRef<HTMLDivElement>(null);
  const triggerRef = useRef<HTMLButtonElement>(null);
  const returnFocusRef = useRef(false);
  const refocusInputRef = useRef(false);

  useEffect(() => {
    if (autoFocus) inputRef.current?.focus();
  }, [autoFocus]);

  const trimmed = query.trim();
  const typed = trimmed.toLowerCase();
  // What each listed row reads as in this recording (#880): an auto-saved voice
  // is listed by its own "Voice N", not its speakers-list name, and a clashing
  // name carries its "(saved voice)" mark.
  const listedName = groups
    ? new Map(groups.flatMap((group) => group.speakers.map((s) => [s.id, s.displayName] as const)))
    : null;
  const shownHere = new Set([...(listedName?.values() ?? [])].map(rowNameKey));

  // Grouped pickers leave out other recordings' placeholder voices. Typing one's
  // exact name still finds it, under "Other recordings". When a row listed here
  // reads the same (#880), both stay, and the hint marks this one as the
  // speakers-list name.
  const hiddenExact = listedName && trimmed
    ? speakers
        .filter(
          (s) =>
            !listedName.has(s.id) && s.displayName.toLowerCase() === typed,
        )
        .map((s) => (shownHere.has(typed) ? { ...s, hint: SPEAKERS_LIST_HINT } : s))
    : [];
  const sections = [
    ...(groups ?? [{ heading: "", speakers: [...speakers] }]),
    ...(hiddenExact.length > 0 ? [{ heading: "Other recordings", speakers: hiddenExact }] : []),
  ]
    .map((group) => {
      const choices = group.speakers.filter((s) => s.id !== excludeId);
      const byName = rankItems(choices, query, (s) => s.displayName);
      // A row also answers to its search-only alias, its stored name (#880,
      // #935): typing "Voice 1" finds the voice shown here as Voice 6.
      const byAlias = rankItems(
        choices.filter((s) => s.alias && !byName.includes(s)),
        query,
        (s) => s.alias ?? "",
      );
      return { heading: group.heading, speakers: [...byName, ...byAlias] };
    })
    .filter((group) => group.speakers.length > 0);
  const filtered = sections.flatMap((group) => group.speakers);

  // No Create row when the name is taken: by a speaker on the list, or by a
  // row that reads that way here (the server refuses a new person named like a
  // voice this recording shows).
  const exactMatch = trimmed
    ? shownHere.has(typed) || speakers.some((s) => s.displayName.toLowerCase() === typed)
    : true;
  const showCreate = onCreate != null && trimmed.length > 0 && !exactMatch;

  const rows: Array<Speaker | SpecialRow> = [
    ...filtered,
    ...(onInherit ? (["inherit"] as const) : []),
    ...(showCreate ? (["create"] as const) : []),
  ];
  const count = rows.length;

  // Rows that read exactly as typed but stand for different speakers: Enter
  // then picks none of them until the arrow keys choose one, since the first
  // row is only a guess at which one was meant.
  const sameNameIds = new Set(
    trimmed
      ? filtered
          .filter((s) => rowNameKey(s.displayName) === typed || s.alias?.toLowerCase() === typed)
          .map((s) => s.id)
      : [],
  );
  const ambiguous = sameNameIds.size > 1;
  // One row is exactly what was typed (by its shown name or its search
  // alias): it is the active row, whatever group it sits in, so a longer
  // name that only starts the same ("Voice 10" for "Voice 1") never takes
  // Enter (#935 delta review).
  const exactIndex =
    sameNameIds.size === 1
      ? rows.findIndex((row) => typeof row === "object" && sameNameIds.has(row.id))
      : -1;

  // The closed box names the pick as it is listed. A speakers-list pick that
  // reads like a voice here keeps its hint, so the two never look the same.
  const selectedLabel =
    mode === "controlled" && value ? pickedName(groups, speakers, value, " · ") ?? undefined : undefined;

  // [H1] Restore focus to trigger on keyboard-initiated close.
  const close = useCallback(
    (restoreFocus = false) => {
      setOpen(false);
      setQuery("");
      setActiveIndex(0);
      setNavigated(false);
      setAmbiguityNote(null);
      if (restoreFocus) returnFocusRef.current = true;
    },
    [],
  );

  // [H1] Effect: when open becomes false and returnFocus is flagged, focus trigger.
  // A pick usually starts the host's write, which disables the trigger, and a
  // disabled button can't hold focus: keep the flag until it is enabled again,
  // so a keyboard pick doesn't leave focus on the page (browser lane bug 3).
  useEffect(() => {
    if (open || !returnFocusRef.current) return;
    if (disabled) return;
    returnFocusRef.current = false;
    triggerRef.current?.focus();
  }, [open, disabled]);

  // [#772] After a failed create, hand focus back to the input once it is
  // writable again (the host may still hold `disabled`), so Escape closes the
  // list and a retry needs no extra click. The input is now only read-only
  // during a write, so focus normally stays; this still covers focus that
  // left the input while the create was out.
  useEffect(() => {
    if (!open) {
      refocusInputRef.current = false;
      return;
    }
    if (refocusInputRef.current && !creating && !disabled) {
      refocusInputRef.current = false;
      inputRef.current?.focus();
    }
  }, [open, creating, disabled]);

  // [M1] Map speaker id -> its number for the digit prefixes: its place in
  // the unfiltered list as shown (the groups' order when grouped, #880), so a
  // row's number is the digit key that picks it.
  const speakerRosterIndex = useMemo(() => {
    const m = new Map<string, number>();
    const listed = groups ? groups.flatMap((group) => group.speakers) : speakers;
    listed.forEach((s, i) => m.set(s.id, i));
    return m;
  }, [speakers, groups]);

  // [H2] Close after commit in both modes. [H4/L5] Guard on disabled/creating.
  const commitRow = useCallback(
    async (row: Speaker | SpecialRow) => {
      if (disabled || creating) return;
      if (typeof row === "object") {
        if (row.unavailable) return;
        onSelect(row.id);
        close(true);
        return;
      }
      if (row === "inherit" && onInherit) {
        onInherit();
        close(true);
        return;
      }
      if (row === "create" && onCreate) {
        setCreating(true);
        let ok = false;
        try {
          ok = await onCreate(trimmed);
          if (ok) close(true);
        } finally {
          if (!ok) refocusInputRef.current = true;
          setCreating(false);
        }
      }
    },
    [onSelect, onInherit, onCreate, close, trimmed, disabled, creating],
  );

  useEffect(() => {
    setActiveIndex(Math.max(exactIndex, 0));
    setNavigated(false);
    setAmbiguityNote(null);
  }, [query, count, exactIndex]);

  useEffect(() => {
    if (!open) return;
    const id = `${uid}-opt-${activeIndex}`;
    const el = listRef.current?.querySelector(`#${CSS.escape(id)}`);
    el?.scrollIntoView({ block: "nearest" });
  }, [activeIndex, open, uid]);

  useEffect(() => {
    if (!open || !dismissOnOutsidePress) return;
    const handler = (e: MouseEvent) => {
      if (wrapRef.current && !wrapRef.current.contains(e.target as Node)) {
        close();
      }
    };
    document.addEventListener("mousedown", handler);
    return () => document.removeEventListener("mousedown", handler);
  }, [open, close, dismissOnOutsidePress]);

  const onKeyDown = (e: KeyboardEvent) => {
    if (e.nativeEvent.isComposing) return;
    e.stopPropagation();

    switch (e.key) {
      case "ArrowDown":
      case "ArrowUp":
        e.preventDefault();
        setNavigated(true);
        setAmbiguityNote(null);
        setActiveIndex((prev) => moveActive(prev, e.key, count));
        return;
      case "Home":
      case "End":
        e.preventDefault();
        setNavigated(true);
        setAmbiguityNote(null);
        setActiveIndex((prev) => moveActive(prev, e.key, count));
        return;
      case "Enter":
        e.preventDefault();
        if (ambiguous && !navigated) {
          setAmbiguityNote(
            ambiguityText(
              sameNameIds.size,
              typedName(filtered, typed) ?? trimmed,
            ),
          );
          return;
        }
        {
          const pick = !navigated && exactIndex >= 0 ? exactIndex : activeIndex;
          if (pick >= 0 && pick < count) void commitRow(rows[pick]);
        }
        return;
      case "Escape":
        e.preventDefault();
        close(true);
        return;
      case "Tab":
        close();
        return;
    }
  };

  const handleTriggerClick = () => {
    if (disabled) return;
    setOpen(true);
    requestAnimationFrame(() => inputRef.current?.focus());
  };

  // [H3] Only stopPropagation for keys the trigger handles.
  const handleTriggerKeyDown = (e: KeyboardEvent) => {
    if (disabled) return;
    if (e.key === "ArrowDown" || e.key === "Enter" || e.key === " ") {
      e.stopPropagation();
      e.preventDefault();
      setOpen(true);
      requestAnimationFrame(() => inputRef.current?.focus());
    }
  };

  // [M1] Digit prefixes use the unfiltered list's order; hidden when filtering.
  const rowLabel = (row: Speaker | SpecialRow): string => {
    if (row === "inherit") return inheritLabel ?? "↺ Reset to detected speaker";
    if (row === "create") return createLabel ? createLabel(trimmed) : `Create "${trimmed}"`;
    if (digitPrefixes && !trimmed) {
      const rosterIdx = speakerRosterIndex.get(row.id);
      if (rosterIdx != null && rosterIdx < 9) {
        return `${rosterIdx + 1}. ${row.displayName}`;
      }
    }
    return row.displayName;
  };

  return (
    <div
      ref={wrapRef}
      className="speaker-combobox"
    >
      {!open && (
        <button
          ref={triggerRef}
          type="button"
          className="speaker-combobox-trigger text-sm"
          disabled={disabled}
          aria-haspopup="listbox"
          aria-expanded={false}
          aria-label={label}
          onClick={handleTriggerClick}
          onKeyDown={handleTriggerKeyDown}
        >
          {selectedLabel ?? placeholder}
        </button>
      )}
      {open && (
        <>
          <input
            ref={inputRef}
            className="speaker-combobox-input text-sm"
            type="text"
            role="combobox"
            aria-autocomplete="list"
            aria-haspopup="listbox"
            aria-expanded={true}
            aria-controls={listboxId}
            aria-activedescendant={
              activeIndex >= 0 && activeIndex < count
                ? optionId(activeIndex)
                : undefined
            }
            aria-label={label}
            autoComplete="off"
            spellCheck={false}
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            onKeyDown={onKeyDown}
            placeholder={hint ?? placeholder}
            // Read-only, never disabled, while a write is out: a browser
            // drops focus from an input that becomes disabled, and the open
            // list then lost its keys, Escape included, and stayed open
            // (browser lane bug 4). Picks are refused in commitRow.
            readOnly={creating || disabled}
            aria-disabled={creating || disabled ? true : undefined}
          />
          <div
            ref={listRef}
            id={listboxId}
            role="listbox"
            aria-label={label}
            className="speaker-combobox-list"
          >
            {(() => {
              const option = (row: Speaker | SpecialRow, i: number) => {
                const isSpeaker = typeof row === "object";
                const isActive = i === activeIndex;
                const isSelected =
                  isSpeaker && mode === "controlled" && row.id === value;
                return (
                  <div
                    key={isSpeaker ? row.id : row}
                    id={optionId(i)}
                    role="option"
                    aria-selected={isActive}
                    aria-disabled={isSpeaker && row.unavailable ? true : undefined}
                    title={isSpeaker ? row.unavailable : undefined}
                    className={`speaker-combobox-option${isSelected ? " selected" : ""}${row === "create" ? " create-option" : ""}${isSpeaker && row.unavailable ? " muted" : ""}`}
                    tabIndex={-1}
                    onMouseEnter={() => setActiveIndex(i)}
                    onMouseDown={(e) => e.preventDefault()}
                    onClick={() => void commitRow(row)}
                  >
                    {rowLabel(row)}
                    {isSpeaker && row.hint && (
                      <span className="muted"> · {row.hint}</span>
                    )}
                  </div>
                );
              };
              let offset = 0;
              const listed = sections.map((group, g) => {
                const first = offset;
                offset += group.speakers.length;
                const options = group.speakers.map((row, k) => option(row, first + k));
                if (!groups) return options;
                const headingId = `${uid}-group-${g}`;
                return (
                  <div key={headingId} role="group" aria-labelledby={headingId}>
                    <div
                      id={headingId}
                      role="presentation"
                      className="speaker-combobox-group muted text-xs"
                    >
                      {group.heading}
                    </div>
                    {options}
                  </div>
                );
              });
              return (
                <>
                  {listed}
                  {rows.slice(offset).map((row, k) => option(row, offset + k))}
                </>
              );
            })()}
            {ambiguityNote && (
              <div className="speaker-combobox-empty" role="status" aria-live="polite">
                {ambiguityNote}
              </div>
            )}
            {count === 0 && (
              <div className="speaker-combobox-empty" role="status">
                {trimmed || onCreate == null || disabled || creating
                  ? "No matches"
                  : "Type a name to add someone"}
              </div>
            )}
          </div>
        </>
      )}
    </div>
  );
}
