// A local GET /api/kv/live fixture that matches the contract exactly
// (frontend/src/lib/kv-live/types.ts). Kept for the tests and for rendering the
// page before the endpoint exists: `liveAt(now, after)` plays a deterministic
// agent workload (inkling-2-mini on 4 GPUs, 24 GiB RAM tier, 250 GB disk tier,
// as on d5) and answers like the endpoint, events newer than `after` only.

import type { KvLive, KvLiveCapacity, KvLiveEvent, KvLiveRunning } from '@/lib/kv-live/types';

const GiB = 1024 ** 3;

export const CAPACITY: KvLiveCapacity = {
  gpu_kv_tokens: 315_645,
  gpu_kv_bytes: 25 * GiB,
  gpus: 4,
  max_running: 8,
  ram_bytes: 24 * GiB,
  disk_bytes: 250_000_000_000,
  bytes_per_token: (25 * GiB) / 315_645,
  model: 'inkling-2-mini',
  store: 'ram+nvme',
};

export const CAPACITY_STORE_OFF: KvLiveCapacity = { ...CAPACITY, ram_bytes: 0, disk_bytes: 0, store: 'off' };

/** A 2 TB disk tier: more than 400 squares at 1 GiB, so the unit doubles to 8 GiB (2e12 / 8 GiB = 233). */
export const CAPACITY_BIG_DISK: KvLiveCapacity = { ...CAPACITY, disk_bytes: 2_000_000_000_000 };

const KEYS = [
  { token_id: 'tok-team', name: 'team-agents' },
  { token_id: 'tok-ci', name: 'ci-runner' },
  { token_id: 'tok-alice', name: 'alice-laptop' },
  { token_id: 'tok-code', name: 'coding-agent' },
];

export function event(over: Partial<KvLiveEvent> & { request_id: string }): KvLiveEvent {
  const started = over.started ?? 1_000;
  return {
    session: '7dc3a44e91f2',
    key: 'team-agents',
    token_id: 'tok-team',
    model: 'inkling-2-mini',
    started,
    first_token: started + 4,
    ended: started + 9,
    prompt_tokens: 44_628,
    served: { gpu: 0, ram: 44_544, disk: 0, computed: 84 },
    completion_tokens: 312,
    ...over,
  };
}

export function live(over: Partial<KvLive> = {}): KvLive {
  return {
    now: 1_010,
    cursor: '1010:1',
    capacity: CAPACITY,
    tiers: {
      gpu_used_tokens: 100_000,
      ram: { used: 12 * GiB, dead: 0 },
      disk: { used: 60 * GiB, dead: 0 },
      by_key: [
        { token_id: 'tok-team', name: 'team-agents', ram: 8 * GiB, disk: 40 * GiB },
        { token_id: 'tok-ci', name: 'ci-runner', ram: 4 * GiB, disk: 20 * GiB },
      ],
    },
    counters: {
      saved_positions: 100, ram_evictions: 10, disk_bytes_written: 5 * GiB, disk_bytes_read: GiB,
      reloads: 4, ram_reloads: 1, disk_reloads: 3,
    },
    running: [],
    events: [],
    ...over,
  };
}

// ---- a deterministic workload, for rendering the page against a fake server ----

function rng(seed: number) {
  let s = seed >>> 0;
  return () => { s = (s * 1664525 + 1013904223) >>> 0; return s / 4294967296; };
}

const hex = (r: () => number, n: number) => Array.from({ length: n }, () => '0123456789abcdef'[Math.floor(r() * 16)]).join('');

/** Every request of the workload that started before `t0 + horizon`, oldest first. */
export function workload(t0: number, horizon = 3600): KvLiveEvent[] {
  const r = rng(20261129);
  const sessions = Array.from({ length: 14 }, (_, k) => ({
    id: hex(r, 16), key: KEYS[k % KEYS.length], ctx: (8 + r() * 26) * 1000, next: t0 + r() * 20,
  }));
  const out: KvLiveEvent[] = [];
  let n = 0;
  for (let t = t0; t < t0 + horizon; t += 1) {
    for (const s of sessions) {
      if (s.next > t) continue;
      const grow = 1500 + r() * 6500;
      const prompt = Math.round(s.ctx + grow);
      const oldCtx = Math.round(s.ctx);
      const cold = r() < 0.25;
      const fromGpu = cold ? 0 : Math.round(oldCtx * (r() < 0.5 ? 1 : 0));
      const rest = oldCtx - fromGpu;
      const fromDisk = cold ? 0 : r() < 0.3 ? Math.round(rest * 0.5) : 0;
      const fromRam = cold ? 0 : rest - fromDisk;
      const computed = prompt - fromGpu - fromRam - fromDisk;
      const ttft = 0.4 + computed / 3700 + fromDisk / 1.5e5 + fromRam / 6e5;
      const dur = ttft + (250 + r() * 700) / 50;
      out.push({
        request_id: `r${String(++n).padStart(5, '0')}${hex(r, 8)}`, session: s.id, key: s.key.name, token_id: s.key.token_id,
        model: 'inkling-2-mini', started: t, first_token: t + ttft, ended: t + dur, prompt_tokens: prompt,
        served: { gpu: fromGpu, ram: fromRam, disk: fromDisk, computed },
        completion_tokens: Math.round((dur - ttft) * 50),
      });
      s.ctx = prompt;
      s.next = t + dur + 4 + r() * 22;
      if (s.ctx > 120_000) s.ctx = 8000;
    }
  }
  return out.sort((a, b) => a.ended - b.ended);
}

/** The endpoint's answer at server time `now`, for events newer than the cursor `after`. */
export function liveAt(all: KvLiveEvent[], now: number, after: string | null): KvLive {
  const since = after ? Number(after.split(':')[0]) : now - 120;
  const done = all.filter((e) => e.ended <= now);
  const events = done.filter((e) => e.ended > since).slice(0, 200);
  const running: KvLiveRunning[] = all
    .filter((e) => e.started <= now && e.ended > now)
    .map((e) => ({
      request_id: e.request_id, session: e.session, key: e.key, token_id: e.token_id,
      phase: now >= (e.first_token ?? e.ended) ? 'decode' : 'prefill', prompt_tokens: e.prompt_tokens, started: e.started,
    }));
  // Totals grow toward the tier sizes as the workload goes on.
  const fill = Math.min(1, (now - (all[0]?.started ?? now)) / 600);
  const ram = Math.round(24 * GiB * Math.min(1, fill * 1.3));
  const disk = Math.round(190 * GiB * fill);
  return {
    now,
    cursor: `${events.length ? events[events.length - 1].ended : since}:${events.length}`,
    capacity: CAPACITY,
    tiers: {
      gpu_used_tokens: Math.round(CAPACITY.gpu_kv_tokens! * (0.55 + 0.4 * fill)),
      ram: { used: ram, dead: 0 },
      disk: { used: disk, dead: 0 },
      by_key: KEYS.map((k, i) => ({ ...k, ram: Math.round(ram * [0.4, 0.3, 0.2, 0.1][i]), disk: Math.round(disk * [0.35, 0.3, 0.2, 0.15][i]) })),
    },
    counters: {
      saved_positions: Math.round(now), ram_evictions: Math.round(now * 4), disk_bytes_written: Math.round(now * 0.2 * GiB),
      disk_bytes_read: Math.round(now * 0.03 * GiB), reloads: Math.round(now / 3), ram_reloads: Math.round(now / 12), disk_reloads: Math.round(now / 4),
    },
    running,
    events,
  };
}
