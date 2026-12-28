import type { LabelsResult } from "../components/SpeakerRail";

// Name the enrolled person on an enroll response's undo payload, so the undo
// toast can say "Named Priya." The name comes from the server's label state
// (what was stored) and falls back to what the operator typed.
export function withEnrolledName(
  data: LabelsResult,
  label: string,
  typed: string,
): LabelsResult {
  if (data.undo?.kind !== "enroll") return data;
  const stored = data.labels.find((l) => l.label === label)?.speakerName;
  const speakerName = stored ?? typed.trim();
  return { ...data, undo: { ...data.undo, label, ...(speakerName ? { speakerName } : {}) } };
}

// Say what a voice decision did on its undo payload (#880), so the toast reads
// "Voice 2 is now Priya." rather than a bare "Decision applied." The person's
// name is the one the picked row showed (`picked`, #880: "Voice 6 (saved
// voice)", "Voice 6, in your speakers list"), else the server's label state
// after the decision.
export function withDecisionSummary(
  data: LabelsResult,
  label: string,
  action: string,
  voice: string,
  picked?: string | null,
): LabelsResult {
  if (data.undo?.kind !== "decide") return data;
  let summary: string | null = null;
  if (action === "assign") {
    const name = picked ?? data.labels.find((l) => l.label === label)?.speakerName;
    summary = name ? `${voice} is now ${name}.` : null;
  } else if (action === "exclude") {
    summary = `Marked ${voice} as not a person.`;
  } else if (action === "unknown") {
    summary = `Noted that you can't tell who ${voice} is.`;
  }
  return { ...data, undo: { ...data.undo, label, ...(summary ? { summary } : {}) } };
}
