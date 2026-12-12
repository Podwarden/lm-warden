// Wire types and fetching for the key holder's area (/api/me/*, app/tokens/routes_me.py). Every request carries the
// key holder's sign-in token (sessionsFetcher("key")); a 401/403 clears it and throws KeyAuthError.

import useSWR from "swr";

import type { CacheResponse } from "@/lib/cache-obs";
import { KeyAuthError, sessionsFetcher, sessionsKey } from "@/lib/sessions/client";
import { clearKeyToken, readKeyToken, SESSIONS_LOGIN } from "@/lib/sessions/key-token";

export const REASONING_LEVELS = ["minimal", "low", "medium", "high"] as const;
export type ReasoningLevel = (typeof REASONING_LEVELS)[number];

export interface MeKey {
  id: string;
  name: string;
  prefix: string;
  created_at: string;
  expires_at: string | null;
  is_revoked: boolean;
  is_expired: boolean;
  is_paused: boolean;
  allowed_models: string[] | null;
  priority: number | null;
  thinking_policy: string | null;
  anthropic_relay: boolean;
  guard_effective?: { mode?: string; packs?: string[]; rules?: number; source?: { mode?: string } } | null;
  /** True when Prompt Lens is on for the platform AND the admin allowed it for this key
   *  (``prompt_lens``): the key holder can then open captures of their own requests. */
  prompt_lens_view_available?: boolean;
  /** The privacy line for this key's captures, set by the server only when its Lens policy
   *  keeps text in memory only; absent otherwise, and the dock uses its own lines. */
  capture_note?: string;
  /** The admin's per-key permissions (read-only here): Prompt Lens on this key's own
   *  traffic, and reading the engine facts of the models it may use. */
  prompt_lens?: boolean;
  engine_facts?: boolean;
  /** The key's prompt cache: shared with other keys, or kept separate (plan 2). */
  kv_isolation?: "sharing" | "isolated";
  /** The holder's own prompt-shaping opt-out, and the admin's (read-only here). Absent reads as shaping on. */
  prompt_shaping_off?: boolean;
  prompt_shaping_admin_off?: boolean;
  /** Reasoning (0073): the admin's cap on thinking tokens (null = none, read-only here), and the
   *  holder's own budget under it and the level a request that names none gets. */
  reasoning_budget?: number | null;
  holder_reasoning_budget?: number | null;
  holder_reasoning_effort?: ReasoningLevel | null;
  /** The loaded models this key may use, with whether each can keep its cache apart. */
  models?: { id: string; cache_isolation: "isolated" | "unsupported" }[];
  /** An admin set this key to keep captures: the last 50 are kept on disk
   *  (G-R14). */
  keep_captures?: boolean;
}

export interface MeUsage {
  buckets: { minute: number; requests: number; prompt_tokens: number; completion_tokens: number }[];
  totals: { requests: number; prompt_tokens: number; completion_tokens: number; total_tokens: number };
}

export interface GuardEventRow {
  ts: number;
  request_id: string | null;
  sess_ref: string | null;
  action: string;
  rule_id: string | null;
  role: string | null;
  msg_index: number | null;
  kind: string | null;
  length: number | null;
  ph: string | null;
  relayed: boolean;
}

export interface MeGuardEvents {
  events: GuardEventRow[];
  totals: Record<string, number>;
}

const fetchKey = sessionsFetcher<unknown>("key");

export function useMe<T>(url: string | null, refreshInterval?: number) {
  return useSWR<T>(
    sessionsKey("key", url),
    ([, , u]: readonly [string, string, string]) => fetchKey(u) as Promise<T>,
    refreshInterval ? { refreshInterval, keepPreviousData: true } : undefined,
  );
}

/** A write as the key holder. Throws KeyAuthError on 401 (the sign-in is gone); returns the response otherwise. */
export async function meWrite(url: string, method: "PATCH" | "POST" | "PUT" | "DELETE", body?: unknown): Promise<Response> {
  const token = readKeyToken();
  if (!token) throw new KeyAuthError();
  const r = await fetch(url, {
    method,
    credentials: "omit",
    headers: { Authorization: `Bearer ${token}`, "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  if (r.status === 401) {
    clearKeyToken();
    throw new KeyAuthError();
  }
  return r;
}

/** A `fetch` that runs as the key holder (the chat adapter's transport): their sign-in token as the bearer and no
 *  cookies, so the admin session of this browser, if any, is never used. A 401 forgets the sign-in and sends the
 *  holder back to the API key sign-in. */
export async function keyFetch(input: RequestInfo | URL, init: RequestInit = {}): Promise<Response> {
  const token = readKeyToken();
  if (!token) {
    window.location.assign(`/ui${SESSIONS_LOGIN}`);
    throw new KeyAuthError();
  }
  const headers = new Headers(init.headers);
  headers.set("Authorization", `Bearer ${token}`);
  const r = await fetch(input, { ...init, headers, credentials: "omit" });
  if (r.status === 401) {
    clearKeyToken();
    window.location.assign(`/ui${SESSIONS_LOGIN}`);
    throw new KeyAuthError();
  }
  return r;
}

/** End the sign-in on the server, then forget it here. A failed call still clears the local token. */
export async function signOutKey(): Promise<void> {
  const token = readKeyToken();
  if (token) {
    try {
      await fetch("/api/forest/logout", {
        method: "POST",
        credentials: "omit",
        headers: { Authorization: `Bearer ${token}` },
      });
    } catch {
      /* offline: the token still expires on its own */
    }
  }
  clearKeyToken();
}

export type { CacheResponse };
