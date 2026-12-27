import { useRef, useState, type FormEvent } from "react";

interface NameVoiceFormProps {
  // A DOM id for the name box, unique on the page.
  inputId: string;
  // The box's label: "Name Voice 2 to give it this piece".
  label: string;
  // The submit button's words: "Name and give this piece".
  submitLabel: string;
  className?: string;
  // An editor write is running elsewhere.
  busy: boolean;
  // True when the name was saved (the host closes the form); false leaves the
  // box open with the host's error, focused for a retry.
  onSubmit: (name: string) => Promise<boolean>;
  onCancel: () => void;
}

/**
 * The inline name box for one of this recording's unnamed voices, picked in a
 * speaker menu that can only give lines to named people (#872, #880). Shared
 * by the piece picker, the line's "Assign speaker" menu and the speaker
 * popover, so all three name the voice the same way.
 */
export function NameVoiceForm({
  inputId,
  label,
  submitLabel,
  className,
  busy,
  onSubmit,
  onCancel,
}: NameVoiceFormProps) {
  const [name, setName] = useState("");
  const [sending, setSending] = useState(false);
  const inputRef = useRef<HTMLInputElement>(null);

  const submit = async (event: FormEvent) => {
    event.preventDefault();
    const trimmed = name.trim();
    if (!trimmed || sending) return;
    setSending(true);
    let named = false;
    try {
      named = await onSubmit(trimmed);
    } finally {
      setSending(false);
      if (!named) inputRef.current?.focus();
    }
  };

  return (
    <form className={className} onSubmit={(event) => void submit(event)} aria-busy={sending}>
      <label htmlFor={inputId}>{label}</label>{" "}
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
            if (!sending) onCancel();
          }
        }}
      />{" "}
      <button type="submit" className="text-sm" disabled={sending || busy || !name.trim()}>
        {submitLabel}
      </button>{" "}
      <button type="button" className="text-sm secondary" onClick={onCancel} disabled={sending}>
        Cancel
      </button>
    </form>
  );
}
