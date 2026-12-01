// Where one request's prompt came from: the KV store's tiers, per finished request (admin only), for Prompt Lens's badge.
// Source: GET /api/admin/prompt-lens/served?ids= (request_history served_gpu / served_ram / served_nvme tokens and load_s).

import { useEffect, useMemo, useState } from "react";

import { authFetchJSON } from "@/lib/auth-fetch";
import { fmtK } from "@/lib/kv-live/scale";

export interface ServedRow {
  prompt_tokens: number;
  cached_tokens?: number | null;
  served_gpu_tokens?: number | null;
  served_ram_tokens?: number | null;
  served_nvme_tokens?: number | null;
  load_s?: number | null;
}

/** The same colours as /kv-store (VRAM green, RAM violet, SSD teal, computed amber), from the app's tokens. */
export const SERVED_COLORS = {
  vram: "rgb(var(--chat-positive))",
  ram: "rgb(var(--vw-prompt))",
  ssd: "rgb(var(--vw-model-6))",
  computed: "rgb(var(--vw-requests))",
} as const;

export interface Breakdown {
  /** false: all three tiers are NULL, the sources were not recorded. */
  known: boolean;
  prompt: number;
  vram: number;
  ram: number;
  ssd: number;
  computed: number;
  /** Share of the prompt that did not have to be computed, 0..1. */
  hit: number;
  loadS: number | null;
}

/** The split of one prompt. A part recorded as NULL counts as 0 while another is recorded; computed is what is left. */
export function breakdown(row: ServedRow, promptHint?: number): Breakdown {
  const prompt = Math.max(0, row.prompt_tokens || promptHint || 0);
  const g = row.served_gpu_tokens, r = row.served_ram_tokens, n = row.served_nvme_tokens;
  const known = g != null || r != null || n != null;
  let vram = Math.max(0, g ?? 0), ram = Math.max(0, r ?? 0), ssd = Math.max(0, n ?? 0);
  if (known && vram + ram + ssd > prompt && prompt > 0) { // a recorded count never passes the prompt: cut the tail
    ssd = Math.min(ssd, Math.max(0, prompt - vram - ram));
    ram = Math.min(ram, Math.max(0, prompt - vram));
    vram = Math.min(vram, prompt);
  }
  const computed = known ? Math.max(0, prompt - vram - ram - ssd) : prompt;
  return { known, prompt, vram, ram, ssd, computed, hit: prompt > 0 ? (vram + ram + ssd) / prompt : 0, loadS: row.load_s ?? null };
}

/** "VRAM 52k · RAM 12k · SSD 0 · computed 1.3k", or "sources unknown". */
export function longText(b: Breakdown): string {
  if (!b.known) return "sources unknown";
  return `VRAM ${fmtK(b.vram)} · RAM ${fmtK(b.ram)} · SSD ${fmtK(b.ssd)} · computed ${fmtK(b.computed)}`;
}

/** The short form for a tight row: "cache 94% · RAM", "loaded from SSD 2.2k", "sources unknown". */
export function shortText(b: Breakdown): string {
  if (!b.known) return "sources unknown";
  if (b.ssd > 0 && b.vram + b.ram === 0) return `loaded from SSD ${fmtK(b.ssd)}`;
  if (b.ram > 0 && b.vram + b.ssd === 0) return `loaded from RAM ${fmtK(b.ram)}`;
  const from = b.ssd > 0 ? " · SSD" : b.ram > 0 ? " · RAM" : "";
  return `cache ${Math.round(b.hit * 100)}%${from}`;
}

/** The tooltip: tokens per source, and the store's load time when it loaded anything. */
export function tooltipText(b: Breakdown): string {
  if (!b.known) return "Where this prompt came from was not recorded (the store did not answer for this request).";
  const lines = [
    `VRAM (already on the GPU): ${b.vram.toLocaleString("en-US")} tokens`,
    `RAM (store): ${b.ram.toLocaleString("en-US")} tokens`,
    `SSD (store): ${b.ssd.toLocaleString("en-US")} tokens`,
    `Computed (prefill): ${b.computed.toLocaleString("en-US")} tokens`,
  ];
  if (b.loadS != null) lines.push(`loaded from store in ${Number(b.loadS.toFixed(1))} s`);
  return lines.join("\n");
}

const MAX_IDS = 100;
const RETRY_MS = 4000;
const MAX_TRIES = 6;

/**
 * The served rows of the given finished request ids (admin only; null `enabled` = no fetch). The history row is written a moment
 * after a request ends, so ids it does not know yet are asked for again every few seconds, a few times, then left alone.
 */
export function useServed(enabled: boolean, ids: string[]): Record<string, ServedRow> {
  const [map, setMap] = useState<Record<string, ServedRow>>({});
  const [given, setGiven] = useState<Record<string, number>>({});
  const missing = useMemo(
    () => ids.filter((id) => !(id in map) && (given[id] ?? 0) < MAX_TRIES).slice(0, MAX_IDS),
    [ids, map, given],
  );
  const key = missing.join(",");
  useEffect(() => {
    if (!enabled || !key) return;
    let stopped = false;
    const asked = key.split(",");
    const run = async () => {
      try {
        const r = await authFetchJSON<{ served: Record<string, ServedRow> }>(`/api/admin/prompt-lens/served?ids=${encodeURIComponent(key)}`);
        if (stopped) return;
        setMap((m) => ({ ...m, ...r.served }));
      } catch {
        /* the badge just stays out; the next round asks again */
      }
      if (!stopped) setGiven((g) => { const n = { ...g }; for (const id of asked) n[id] = (n[id] ?? 0) + 1; return n; });
    };
    const first = setTimeout(run, 0);
    const again = setInterval(run, RETRY_MS);
    return () => { stopped = true; clearTimeout(first); clearInterval(again); };
  }, [enabled, key]);
  return map;
}
