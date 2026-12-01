// High-churn replay: hundreds of sessions, constant RAM/disk reconcile, many tier moves. The page must stay bounded.
import { describe, it, expect } from 'vitest';

import { trimSnapshot, SNAP_MAX_CHARS } from '@/lib/kv-live/cache';
import { KvLiveController } from '@/lib/kv-live/controller';
import { LAG_MS, MAX_WAIT } from '@/lib/kv-live/moves';
import { TIMELINE_MAX } from '@/lib/kv-live/playback';
import { PALETTE_MAX } from '@/lib/kv-live/scale';
import { FEED_MAX, PARTICLES_MAX, SESSIONS_MAX, TTFT_MAX } from '@/lib/kv-live/wheel-model';
import type { Hooks } from '@/lib/kv-live/wheel-model';
import { CAPACITY, event, live } from '../component/kv-live-fixtures';

const animate: Hooks = { changed: () => {}, animate: () => true };
const GIB = 1024 ** 3;

function rng(seed: number) { let s = seed >>> 0; return () => { s = (s * 1664525 + 1013904223) >>> 0; return s / 4294967296; }; }

export interface Probe { sessions: number; waiting: number; pend: number; hold: number; timeline: number; particles: number; feed: number; ttft: number; pulses: number; palette: number; seen: number; lagMax: number; ms: number }

export function churn(polls: number, opts: { convs?: number; sessions?: number; perPoll?: number } = {}): { probes: Probe[]; c: KvLiveController; moved: number; arcPolls: number } {
  let moved = 0, arcPolls = 0, prev = new Map<string, number>();
  const r = rng(7), c = new KvLiveController(animate, 3, 0.44);
  const cap = { ...CAPACITY, gpu_kv_tokens: 315_645, gpu_kv_bytes: 25 * GIB, bytes_per_token: (25 * GIB) / 315_645 };
  const keys = ['buzz', 'agentb', 'bench', 'vw', 'team', 'ci', 'alice', 'bob'].map((n) => ({ token_id: 'tk-' + n, name: n }));
  const nSess = opts.sessions ?? 300;
  let rid = 0, ctx = Array.from({ length: nSess }, () => 6_000 + r() * 20_000);
  const probes: Probe[] = [];
  for (let i = 0; i < polls; i++) {
    const now = 1000 + i * 2;
    const events = [] as ReturnType<typeof event>[];
    for (let k = 0; k < (opts.perPoll ?? 2); k++) { // ~1 request per second, ~100 per 100 s
      const sIdx = Math.floor(r() * nSess), cold = r() < 0.5, grow = 1_000 + r() * 6_000;
      ctx[sIdx] = ctx[sIdx] > 61_000 ? 6_000 : ctx[sIdx] + grow;
      const p = Math.round(ctx[sIdx]), g = cold ? 0 : Math.round(p * (r() < 0.5 ? 0.9 : 0)), ram = cold ? 0 : Math.round(p * 0.05), disk = cold ? 0 : Math.round(p * 0.03);
      events.push(event({ request_id: `r${rid++}`.padEnd(12, '0'), session: `s${String(sIdx).padStart(15, '0')}`, key: keys[sIdx % 8].name, token_id: keys[sIdx % 8].token_id,
        started: now - 14 + k, first_token: now - 9 + k, ended: now - 3 + k, prompt_tokens: p, completion_tokens: 200,
        served: { gpu: g, ram, disk, computed: Math.max(0, p - g - ram - disk) } }));
    }
    const running = events.slice(0, 1).map((e) => ({ request_id: e.request_id + 'x', session: e.session, key: e.key, token_id: e.token_id, started: now - 1, prompt_tokens: e.prompt_tokens, phase: 'decode' }));
    // the store hovers at its cap and moves every poll
    const ramBytes = Math.round((22 + r() * 2) * GIB), diskBytes = Math.round((30 + r() * 120) * GIB);
    const perKey = keys.map((k) => ({ ...k, ram: Math.round(ramBytes / 8 * (0.5 + r())), disk: Math.round(diskBytes / 8 * (0.5 + r())) }));
    const t0 = performance.now();
    c.ingest(live({ now, cursor: `${now}:1`, capacity: cap, running, events,
      tiers: { gpu_used_tokens: 19_000, ram: { used: ramBytes, dead: 0 }, disk: { used: diskBytes, dead: 0 }, by_key: perKey } }), now * 1000);
    for (let ms = 0; ms < 2000; ms += 500) { c.tick(now * 1000 + ms); c.model?.frame(performance.now() + i * 2000 + ms, 0.5, false); }
    const m = c.model!, q = m.queue;
    { // how often an existing arc's start angle changes by more than 1.7 degrees between two polls
      const now2 = new Map(m.layout('gpu').map((a) => [a.sid, a.a0]));
      for (const [sid, a0] of now2) { const was = prev.get(sid), busy = (m.sessions.get(sid)?.reqs.size ?? 0) > 0; if (was !== undefined && !busy) { arcPolls++; if (Math.abs(was - a0) > 0.03) moved++; } } // idle arcs only: the one that is running may slide into room
      prev = now2;
    }
    const led = q.ledger as unknown as { p: Record<string, Map<string, number>>; h: Record<string, Map<string, number>> };
    const size = (o: Record<string, Map<string, number>>) => Object.values(o).reduce((a, x) => a + x.size, 0);
    if (i % Math.max(1, Math.floor(polls / 20)) === 0 || i === polls - 1) {
      probes.push({ sessions: m.sessions.size, waiting: q.waiting.length, pend: size(led.p), hold: size(led.h), timeline: (c.timeline as unknown as { items: unknown[] }).items.length, particles: m.particles.length,
        feed: m.feed.length, ttft: m.stats.ttft.length, pulses: m.pulses.size, palette: (c.palette as unknown as { map: Map<string, string> }).map.size,
        seen: (c as unknown as { poll: { seen: Set<string> } }).poll.seen.size, lagMax: q.lagMax, ms: performance.now() - t0 });
    }
  }
  return { probes, c, moved, arcPolls };
}

describe('high churn stays bounded', () => {
  it('10,000 polls, 300 sessions, RAM at its cap and a move storm: every collection stays under its cap and the move queue keeps up', () => {
    const { probes, c, moved, arcPolls } = churn(10_000);
    const last = probes[probes.length - 1];
    const worst = (k: keyof Probe) => Math.max(...probes.map((p) => p[k]));
    expect(worst('sessions')).toBeLessThanOrEqual(SESSIONS_MAX);
    expect(worst('waiting')).toBeLessThanOrEqual(MAX_WAIT + 1); // was 7,860 after 1,500 polls: the backlog grew for ever
    expect(worst('pend')).toBeLessThanOrEqual(SESSIONS_MAX * 3);
    expect(worst('hold')).toBeLessThanOrEqual(SESSIONS_MAX * 3);
    expect(worst('timeline')).toBeLessThanOrEqual(TIMELINE_MAX);
    expect(worst('particles')).toBeLessThanOrEqual(PARTICLES_MAX);
    expect(worst('feed')).toBeLessThanOrEqual(FEED_MAX);
    expect(worst('ttft')).toBeLessThanOrEqual(TTFT_MAX + 100); // was 2,700 after 1,500 polls
    expect(worst('pulses')).toBeLessThanOrEqual(SESSIONS_MAX);
    expect(worst('palette')).toBeLessThanOrEqual(PALETTE_MAX);
    expect(worst('seen')).toBeLessThanOrEqual(2000);
    // the queue lag (frame clock, ms) stays within a few seconds, and the excess was settled instead of played
    expect(last.lagMax).toBeLessThan(LAG_MS + 1500);
    expect((c.model!.queue as unknown as { settled: number }).settled).toBeGreaterThan(0);
    void moved; void arcPolls; // the placement bound is checked on a realistic workload below (this one overfills the pool on purpose)
  });

  it('arcs keep their place: with room in the pool, idle arcs essentially never move; with the pool saturated only a few move per request', () => {
    const calm = churn(1500, { sessions: 6, perPoll: 1 }), minutes = (1500 * 2) / 60;
    // eslint-disable-next-line no-console
    console.log('calm: start moves', calm.moved, 'of', calm.arcPolls, 'idle arc-polls;', (calm.moved / minutes).toFixed(2), 'per minute');
    expect(calm.moved / Math.max(1, calm.arcPolls)).toBeLessThan(0.02);
    expect(calm.moved / minutes).toBeLessThan(3);
    const busy = churn(1500, { sessions: 24, perPoll: 1 });
    // eslint-disable-next-line no-console
    console.log('saturated: start moves', busy.moved, 'of', busy.arcPolls, 'idle arc-polls;', (busy.moved / minutes).toFixed(2), 'per minute (30 requests a minute)');
    expect(busy.moved / busy.arcPolls).toBeLessThan(0.2);
    expect(busy.moved / minutes).toBeLessThan(90);
  });

  it('the remembered snapshot stays small whatever the answer holds', () => {
    const resp = live({ events: Array.from({ length: 400 }, (_, i) => event({ request_id: `e${i}`.padEnd(12, '0') })) });
    const t = trimSnapshot(resp);
    expect(t.events.length).toBeLessThanOrEqual(120);
    expect(JSON.stringify(t).length).toBeLessThan(SNAP_MAX_CHARS);
  });

});
