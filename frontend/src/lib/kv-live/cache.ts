// The last /api/kv/live snapshot per viewer, kept in localStorage so the page paints at once on the next visit.
// Everything is wrapped: a private window, blocked storage, an old or foreign shape all just mean "no snapshot".

import type { KvLive } from "./types";

export const SNAP_KEY = "lmw.kvstore.snapshot";
/** A snapshot older than this is not worth painting. */
export const SNAP_MAX_AGE_MS = 10 * 60 * 1000;
/** At most this many of the newest events are kept (the picture only needs the sessions). */
const KEEP_EVENTS = 120;

interface Stored {
  v: 1;
  savedAt: number;
  resp: KvLive;
}

/** The part of a live answer worth keeping: no running list (a cached picture is static), the newest events only. */
export function trimSnapshot(resp: KvLive): KvLive {
  const events = resp.events.slice().sort((a, b) => a.ended - b.ended).slice(-KEEP_EVENTS);
  return { ...resp, running: [], events, ...(resp.recent ? { recent: resp.recent.slice(0, 50) } : {}), ...(resp.backfill ? { backfill: resp.backfill.slice(0, 20) } : {}) };
}

/** The most characters a remembered snapshot may take; larger ones are cut back to the sessions and totals, then not stored. */
export const SNAP_MAX_CHARS = 150_000;

export function saveSnapshot(resp: KvLive, wallMs: number): void {
  try {
    const s: Stored = { v: 1, savedAt: wallMs, resp: trimSnapshot(resp) };
    let text = JSON.stringify(s);
    if (text.length > SNAP_MAX_CHARS) { s.resp = { ...s.resp, events: [], backfill: [] }; text = JSON.stringify(s); }
    if (text.length > SNAP_MAX_CHARS) return;
    window.localStorage.setItem(SNAP_KEY, text);
  } catch {
    /* quota, private window or blocked storage: nothing is remembered */
  }
}

/** Is this a live answer the page can use? Checked on what the page reads, so an older shape is ignored, not trusted. */
export function looksLikeLive(x: unknown): x is KvLive {
  const r = x as Partial<KvLive> | null;
  return (
    !!r && typeof r === "object" && typeof r.now === "number" && typeof r.cursor === "string" &&
    Array.isArray(r.events) && Array.isArray(r.running) &&
    !!r.capacity && typeof r.capacity === "object" && typeof r.capacity.ram_bytes === "number" && typeof r.capacity.disk_bytes === "number" &&
    !!r.tiers && typeof r.tiers === "object" && Array.isArray(r.tiers.by_key) && !!r.tiers.ram && !!r.tiers.disk &&
    !!r.counters && typeof r.counters === "object"
  );
}

export function readSnapshot(wallMs: number): KvLive | null {
  try {
    const raw = window.localStorage.getItem(SNAP_KEY);
    if (!raw) return null;
    const s = JSON.parse(raw) as Partial<Stored>;
    if (s.v !== 1 || typeof s.savedAt !== "number" || wallMs - s.savedAt > SNAP_MAX_AGE_MS || wallMs < s.savedAt - 60_000) return null;
    return looksLikeLive(s.resp) ? s.resp : null;
  } catch {
    return null;
  }
}
