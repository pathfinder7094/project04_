/** Same-origin JSON calls. The page CSP allows connect-src 'self' only, so every path is relative. */

export type Reply<T> = { ok: true; status: number; data: T } | { ok: false; status: number; data: ErrorBody };
export type ErrorBody = { detail?: unknown; error?: string; trace_id?: string } & Record<string, unknown>;

export class ApiError extends Error {
  constructor(readonly status: number, readonly body: ErrorBody) {
    super(typeof body.detail === "string" ? body.detail : Array.isArray(body.detail) && body.detail.length ? body.detail.map(validationMessage).join(" · ") : `HTTP ${status}`);
  }
}

// one FastAPI 422 entry ({loc, msg, type}); pydantic puts "Value error, " before a validator's own message
const validationMessage = (entry: unknown) =>
  entry && typeof entry === "object" && "msg" in entry ? String(entry.msg).replace(/^Value error, /, "") : JSON.stringify(entry);

export async function send<T>(path: string, init?: RequestInit): Promise<Reply<T>> {
  const resp = await fetch(path, init);
  const text = await resp.text();
  let data: unknown = null;
  try {
    data = text ? JSON.parse(text) : null;
  } catch {
    data = { detail: text };
  }
  return resp.ok ? { ok: true, status: resp.status, data: data as T } : { ok: false, status: resp.status, data: (data ?? {}) as ErrorBody };
}

export function postJson<T>(path: string, body: unknown, headers: Record<string, string> = {}): Promise<Reply<T>> {
  return send<T>(path, { method: "POST", headers: { "content-type": "application/json", ...headers }, body: JSON.stringify(body) });
}

export async function getJson<T>(path: string): Promise<T> {
  const reply = await send<T>(path, { cache: "no-store" });  // pages poll live state
  if (!reply.ok) throw new ApiError(reply.status, reply.data);
  return reply.data;
}
