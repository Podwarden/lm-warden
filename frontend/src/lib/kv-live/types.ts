// GET /api/kv/live (admin only), the contract shared with the backend.
// Unknown values are null, never invented. Prompt text is never sent.

export type KvStoreName = "off" | "ram" | "ram+nvme" | "nvme";

export interface KvLiveCapacity {
  gpu_kv_tokens: number | null;
  gpu_kv_bytes: number | null;
  gpus: number | null;
  max_running: number | null;
  ram_bytes: number;
  disk_bytes: number;
  bytes_per_token: number | null;
  /** Bytes the store keeps per token (RAM and disk), measured from the daemon; null/absent: unknown, the page falls back to bytes_per_token. */
  store_bytes_per_token?: number | null;
  model: string | null;
  store: KvStoreName | (string & {}) | null;
}

export interface KvLiveKeyUse {
  token_id: string;
  name: string;
  ram: number;
  disk: number;
}

export interface KvLiveTiers {
  gpu_used_tokens: number | null;
  /** used null: the store is on but its daemon did not answer; never read it as 0. */
  ram: { used: number | null; dead: number | null };
  disk: { used: number | null; dead: number | null };
  by_key: KvLiveKeyUse[];
}

/** Monotonic totals since store start. The daemon has none for saves and reloads: those are null. */
export interface KvLiveCounters {
  saved_positions: number | null;
  ram_evictions: number | null;
  disk_bytes_written: number | null;
  disk_bytes_read: number | null;
  reloads: number | null;
  ram_reloads: number | null;
  disk_reloads: number | null;
}

export interface KvLiveRunning {
  request_id: string;
  session: string;
  /** null: the request has no key we know; shown as "unknown". */
  key: string | null;
  token_id: string | null;
  /** Free text; the page maps prefill to prefill and anything else to decode. */
  phase: string;
  prompt_tokens: number;
  started: number;
}

export interface KvLiveServed {
  gpu: number;
  ram: number;
  disk: number;
  computed: number;
}

export interface KvLiveEvent {
  request_id: string;
  session: string;
  key: string | null;
  token_id: string | null;
  model: string | null;
  started: number;
  first_token: number | null;
  ended: number;
  prompt_tokens: number;
  served: KvLiveServed;
  /** false: the tiers were not recorded, so everything counts as computed. */
  served_known?: boolean;
  completion_tokens: number | null;
}

/** One session's last finished request, sent on a first call: what the engine probably still holds idle for it. */
export interface KvLiveRecent {
  session: string;
  key: string | null;
  token_id: string | null;
  ended: number;
  /** Prompt plus completion of that request. */
  context: number;
  prompt_tokens: number;
  completion_tokens: number | null;
  served: KvLiveServed;
  served_known: boolean;
}

export interface KvLive {
  now: number;
  cursor: string;
  capacity: KvLiveCapacity;
  tiers: KvLiveTiers;
  counters: KvLiveCounters;
  running: KvLiveRunning[];
  events: KvLiveEvent[];
  /** First call only: sessions active in the last hour, newest first. Absent from an older backend. */
  recent?: KvLiveRecent[];
  /** When the engine process started; sessions that ended before it are not in VRAM. */
  engine_started?: number | null;
  /** First call only: the newest finished requests of the last 24 h not in `events`; shown in the feed and the totals, never replayed. Absent from an older backend. */
  backfill?: (KvLiveEvent & { backfill?: boolean })[];
}
