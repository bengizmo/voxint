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
  return speakerName ? { ...data, undo: { ...data.undo, speakerName } } : data;
}
