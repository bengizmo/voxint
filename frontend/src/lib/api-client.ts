export class ApiError extends Error {
  constructor(
    public readonly status: number,
    public readonly detail: string,
    // Conflict discriminator from the X-Voxint-Conflict header (issue #59): "claim"
    // marks a 409 as a lost/taken claim, distinct from a segment-STATE 409 the same
    // route can raise. null when the header is absent. Lets a caller stop the review
    // loop on a genuine claim loss without misreading a state conflict as one.
    public readonly conflictKind: string | null = null,
    // The parsed JSON error body, for routes that send more than a detail (the
    // naming routes' fresh plan and name-taken owner). undefined when not JSON.
    public readonly body: unknown = undefined,
  ) {
    super(`${status}: ${detail}`);
    this.name = "ApiError";
  }
}

// Same-origin only. No base URL — FastAPI serves pages AND island bundles from
// the same process, so islands call voxint's own routes directly. Non-2xx
// carries meaning (later issues branch 400 vs 409 vs 410); we surface it, never
// swallow it into one generic error.
export async function apiFetch(input: string, init?: RequestInit): Promise<Response> {
  const res = await fetch(input, init);
  if (!res.ok) {
    let detail = res.statusText;
    let parsed: unknown = undefined;
    try {
      const body = (await res.clone().json()) as unknown;
      parsed = body;
      if (
        body &&
        typeof body === "object" &&
        "detail" in body &&
        typeof (body as { detail: unknown }).detail === "string"
      ) {
        detail = (body as { detail: string }).detail;
      }
    } catch {
      /* non-JSON error body; keep statusText */
    }
    throw new ApiError(res.status, detail, res.headers.get("X-Voxint-Conflict"), parsed);
  }
  return res;
}
