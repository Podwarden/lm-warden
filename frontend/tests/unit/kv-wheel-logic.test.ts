// The pure rules of the KV wheel: the move queue (one at a time, 1x/1.5x/2x/3x), landing angles,
// what is drawn while a piece is in flight, the eviction-risk map, arc order and the label layout.
import { describe, it, expect } from 'vitest';

import { Ledger, landingAngle, MoveQueue, nearAngle, speedFor, TAU, type Move, type MoveHost, type Tier } from '@/lib/kv-live/moves';
import { Palette } from '@/lib/kv-live/scale';
import { alignTargets, arcsOf, Display, funnelLines, Placer, UNOWNED_SID, fitHead, fitLabel, layoutLabels, ordered, progressText, riskMap, type Entry } from '@/lib/kv-live/wheel-math';
import { newStats, WheelModel, type Hooks, type WheelCfg } from '@/lib/kv-live/wheel-model';

const TOP = -Math.PI / 2;

class FakeHost implements MoveHost {
  log: string[] = [];
  inFlight = 0;
  maxInFlight = 0;
  centre: Record<string, number> = {};
  centreOf(tier: Tier, sid: string) { return this.centre[`${tier}:${sid}`] ?? null; }
  landing(_m: Move, c0: number) { return c0 + 1; }
  takeoff(m: Move) { this.inFlight++; this.maxInFlight = Math.max(this.maxInFlight, this.inFlight); this.log.push(`up ${m.id}`); }
  land(m: Move) { this.inFlight--; this.log.push(`down ${m.id}`); }
}
const mv = (sid: string, from: Tier, to: Tier, tokens: number, move = false) => ({ sid, from, to, color: '#fff', tokens, move });

describe('move queue speed: 1x up to 2 waiting, 1.5x for 3-5, 2x for 6-10, 3x above', () => {
  it('the rule at its edges', () => {
    const at = (n: number) => speedFor(n);
    expect([0, 1, 2].map(at)).toEqual([1, 1, 1]);
    expect([3, 4, 5].map(at)).toEqual([1.5, 1.5, 1.5]);
    expect([6, 7, 10].map(at)).toEqual([2, 2, 2]);
    expect([11, 20, 500].map(at)).toEqual([3, 3, 3]);
    expect(Math.max(...Array.from({ length: 200 }, (_, i) => speedFor(i)))).toBe(3);
  });

  it('a move starts at the speed of the backlog behind it, and dial and flight shorten together', () => {
    const q = new MoveQueue(), h = new FakeHost();
    for (let i = 0; i < 12; i++) q.enqueue(mv('s', 'ram', 'gpu', 100));
    q.step(0, h, false);
    expect(q.active!.speed).toBe(3); // 11 still wait
    expect(q.active!.dial).toBeCloseTo(520 / 3);
    expect(q.active!.fly).toBeCloseTo(760 / 3);
    expect(q.rate).toBe(3);
  });
});

describe('moves run strictly one at a time, in order, never interrupted', () => {
  it('the next piece starts only after the last one landed, and the order is first in, first out', () => {
    const q = new MoveQueue(), h = new FakeHost();
    const ids = [1, 2, 3, 4].map(() => q.enqueue(mv('s', 'gpu', 'ram', 50))!.id);
    const speeds: number[] = [];
    for (let now = 0; now < 8000; now += 10) {
      const before = q.active?.id;
      q.step(now, h, false);
      if (q.active && q.active.id !== before) speeds.push(q.active.speed);
      // never two in flight
      expect(h.inFlight).toBeLessThanOrEqual(1);
      expect(q.active ? 1 : 0).toBe(h.inFlight);
    }
    expect(h.log).toEqual(ids.flatMap((i) => [`up ${i}`, `down ${i}`]));
    expect(h.maxInFlight).toBe(1);
    expect(speeds).toEqual([1.5, 1, 1, 1]); // 3 wait behind the first
    expect(q.length).toBe(0);
  });

  it('a piece takes dial + flight to land; nothing starts during it, even when more are enqueued', () => {
    const q = new MoveQueue(), h = new FakeHost();
    q.enqueue(mv('s', 'gpu', 'ram', 50));
    q.step(0, h, false);
    q.enqueue(mv('t', 'gpu', 'ram', 50));
    q.step(1200, h, false);
    expect(q.active!.sid).toBe('s');
    q.step(1281, h, false); // 520 + 760 = 1280
    expect(h.log).toEqual(['up 1', 'down 1']);
    expect(q.active).toBeNull();
    q.step(1400, h, false);
    expect(q.active!.sid).toBe('t');
  });

  it('reduced motion: zero dial and flight, still one at a time', () => {
    const q = new MoveQueue(), h = new FakeHost();
    q.enqueue(mv('s', 'gpu', 'ram', 50)); q.enqueue(mv('t', 'gpu', 'ram', 50));
    q.step(0, h, true);
    expect(q.active!.dial + q.active!.fly).toBe(0);
    for (let now = 0; now < 500; now += 5) q.step(now, h, true);
    expect(h.maxInFlight).toBe(1);
    expect(h.log.length).toBe(4);
  });

  it('the flight angle is locked when the flight starts', () => {
    const q = new MoveQueue(), h = new FakeHost();
    h.centre['ram:s'] = 0.5;
    q.enqueue(mv('s', 'ram', 'gpu', 100)); // a load: the source ring dials
    q.step(0, h, false);
    const target = q.rotT.ram;
    expect(target).toBeCloseTo(1, 5); // landing = c0 + 1 in the fake host
    expect(q.progress(100, false)!.m.lock).toBeUndefined(); // still dialling
    const a1 = q.progress(600, false)!;
    expect(a1.f).toBeGreaterThan(0);
    expect(a1.m.lock).toBeCloseTo(target, 8);
    q.rot.ram = 0.123; q.rotT.ram = 9; // the ring moves on, the piece's angle does not
    expect(q.progress(900, false)!.angle).toBeCloseTo(0.5 + target, 8);
  });
});

describe('landing angle is the missing part of the arc, never its centre', () => {
  it('right after what the ring already shows', () => {
    const cap = 1000, full = { a0: 0, a1: (600 / cap) * TAU };
    // the ring shows 400 of the session's 600 tokens; 200 are on their way: they land at tokens 400..600
    const a = landingAngle(full, 400, 200, cap, 99);
    expect(a).toBeCloseTo(((400 + 100) / cap) * TAU, 8);
    expect(a).not.toBeCloseTo((full.a0 + full.a1) / 2, 3);
  });
  it('a whole new arc lands at its centre, which is its missing part; no arc falls back', () => {
    const full = { a0: 1, a1: 2 };
    expect(landingAngle(full, 0, 100, 1000, 0)).toBeCloseTo(1.5 * 0 + Math.min(2 - (100 / 1000) * TAU / 2, 1 + (100 / 1000) * TAU / 2), 8);
    expect(landingAngle(null, 0, 100, 1000, 0.7)).toBe(0.7);
  });
  it('rings turn the short way', () => {
    expect(nearAngle(0, TAU + 0.2)).toBeCloseTo(0.2, 8);
    expect(nearAngle(3, -3)).toBeCloseTo(-3 + TAU, 8);
  });
});

describe('pending and hold: the destination is not drawn before landing; a real move keeps its source until takeoff', () => {
  it('ledger over the life of a real move (a spill)', () => {
    const q = new MoveQueue(), h = new FakeHost(), L: Ledger = q.ledger;
    q.enqueue(mv('s', 'ram', 'disk', 300, true));
    expect([L.pend('disk', 's'), L.hold('ram', 's'), L.pend('ram', 's')]).toEqual([300, 300, 0]);
    q.step(0, h, false); // takes off: the source loses it at once
    expect([L.pend('disk', 's'), L.hold('ram', 's')]).toEqual([300, 0]);
    q.step(5000, h, false); // landed
    expect([L.pend('disk', 's'), L.busy('s')]).toEqual([0, false]);
  });
  it('a copy holds nothing at the source', () => {
    const q = new MoveQueue();
    q.enqueue(mv('s', 'gpu', 'ram', 300, false));
    expect([q.ledger.pend('ram', 's'), q.ledger.hold('gpu', 's')]).toEqual([300, 0]);
  });
});

// ---------------- model: what is drawn ----------------
const cfg: WheelCfg = { gpuCap: 10_000, ramCap: 10_000, diskCap: 30_000, bpt: 85_000, bptEstimated: false, gpus: 1, slots: 8, slotsKnown: true, gpuEstimated: false, storeOn: true };
const hooks = (animate: boolean): Hooks => ({ changed: () => {}, animate: () => animate });
const mk = (c: WheelCfg = cfg, animate = true) => new WheelModel(c, hooks(animate), { feed: [], stats: newStats(), palette: new Palette() });
const sess = (m: WheelModel, id: string, v: Partial<{ gpu: number; ram: number; disk: number; ctx: number; last: number }>) => {
  const s = m.session(id, 'key', 'tk');
  Object.assign(s, { gpu: 0, ram: 0, disk: 0, ctx: 0, lastUsed: 0, ...v });
  return s;
};

describe('model: drawn size, eviction and moves', () => {
  it('evicting a session the store does not hold yet is a move GPU -> RAM; its GPU part stays drawn until takeoff', () => {
    const m = mk();
    const old = sess(m, 'old', { gpu: 6000, ctx: 6000, last: 1 });
    const run = sess(m, 'run', { last: 5 });
    m.run({ request_id: 'r', session: 'run', key: 'key', token_id: 'tk', phase: 'prefill', prompt_tokens: 7000, started: 10 }, 10);
    // 7,000 needed, 4,000 free: part of `old` leaves; it was not stored, so the leaving part is saved to RAM as a move
    expect(old.gpu).toBeLessThan(6000);
    expect(run.reqs.size).toBe(1);
    const mvq = m.queue.waiting[0];
    expect([mvq.sid, mvq.from, mvq.to, mvq.move]).toEqual(['old', 'gpu', 'ram', true]);
    expect(old.ram).toBe(mvq.tokens);
    expect(m.size('ram', old)).toBe(0); // not at the destination before it lands
    expect(m.size('gpu', old)).toBe(old.gpu + mvq.tokens); // still at the source until takeoff
    expect(m.size('ram', old, true)).toBe(old.ram);
  });

  it('evicting a session the store already holds: no move, its GPU arc dissolves and its stored arc pulses', () => {
    const m = mk();
    const old = sess(m, 'old', { gpu: 6000, ram: 6000, ctx: 6000, last: 1 });
    sess(m, 'run', { last: 5 });
    m.run({ request_id: 'r', session: 'run', key: 'key', token_id: 'tk', phase: 'prefill', prompt_tokens: 7000, started: 10 }, 10);
    expect(old.gpu).toBeLessThan(6000);
    expect(m.queue.length).toBe(0);
    expect(m.pulses.has('old')).toBe(true);
  });

  it('never evicts a running session', () => {
    const m = mk();
    const a = sess(m, 'a', { gpu: 9000, ctx: 9000, last: 1 });
    m.run({ request_id: 'ra', session: 'a', key: 'key', token_id: 'tk', phase: 'decode', prompt_tokens: 9000, started: 2 }, 2);
    sess(m, 'b', { last: 5 });
    m.run({ request_id: 'rb', session: 'b', key: 'key', token_id: 'tk', phase: 'prefill', prompt_tokens: 5000, started: 6 }, 6);
    expect(a.gpu).toBe(9000);
    expect(m.sessions.get('b')!.reqs.get('rb')!.total).toBeLessThanOrEqual(1000); // cut to what fits
  });

  it('reserved room of a running request is not handed to the next one', () => {
    const m = mk();
    sess(m, 'a', { last: 1 }); sess(m, 'b', { last: 2 });
    m.run({ request_id: 'ra', session: 'a', key: 'key', token_id: 'tk', phase: 'prefill', prompt_tokens: 6000, started: 3 }, 3);
    m.run({ request_id: 'rb', session: 'b', key: 'key', token_id: 'tk', phase: 'prefill', prompt_tokens: 6000, started: 4 }, 4);
    expect(m.sessions.get('a')!.reqs.get('ra')!.total + m.sessions.get('b')!.reqs.get('rb')!.total).toBeLessThanOrEqual(10_000);
  });

  it('with motion off nothing is queued and sizes are final at once', () => {
    const m = mk(cfg, false);
    sess(m, 'old', { gpu: 6000, ctx: 6000, last: 1 });
    sess(m, 'run', { last: 5 });
    m.run({ request_id: 'r', session: 'run', key: 'key', token_id: 'tk', phase: 'prefill', prompt_tokens: 7000, started: 10 }, 10);
    expect(m.queue.length).toBe(0);
    expect(m.size('ram', m.sessions.get('old')!)).toBe(m.sessions.get('old')!.ram);
  });

  it('a landed piece snaps the destination arc to its final size; it does not grow from zero again', () => {
    const m = mk();
    const s = sess(m, 's', { gpu: 2000, ctx: 2000, last: 1 });
    m.frame(0, 0.016, false);
    s.ram = 2000;
    m.queue.enqueue({ sid: 's', from: 'gpu', to: 'ram', color: '#fff', tokens: 2000, move: false });
    for (let t = 0; t < 400; t += 16) m.frame(t, 0.016, false);
    expect(m.disp.get('ram', 's')).toBeUndefined(); // nothing is drawn in RAM while it flies
    for (let t = 400; t < 3000; t += 16) m.frame(t, 0.016, false);
    const v = m.disp.get('ram', 's')!;
    expect(v.al).toBe(1);
    expect(v.a1 - v.a0).toBeCloseTo((2000 / 10_000) * TAU, 6);
  });
});

describe('arc order and display', () => {
  const e = (id: string, size: number, last: number, running = false, runStart = 0): Entry => ({ id, size, last, running, runStart });
  it('GPU: idle oldest first, then running; from 12 o clock clockwise; empty sessions have no arc', () => {
    const list = [e('run', 100, 9, true, 5), e('new', 100, 8), e('old', 100, 1), e('none', 0, 0), e('run2', 100, 2, true, 3)];
    expect(ordered('gpu', list).map((x) => x.id)).toEqual(['old', 'new', 'run2', 'run']);
    const a = arcsOf('gpu', 1000, list);
    expect(a[0].a0).toBeCloseTo(TOP);
    expect(a[1].a0).toBeCloseTo(a[0].a1);
    expect(a[0].a1 - a[0].a0).toBeCloseTo((100 / 1000) * TAU);
  });
  it('RAM and disk: oldest first', () => {
    expect(ordered('ram', [e('b', 1, 5, true), e('a', 1, 2)]).map((x) => x.id)).toEqual(['a', 'b']);
  });
  it('a new arc grows from zero, moves ease, a leaving arc shrinks in place and fades away', () => {
    const d = new Display();
    d.step('gpu', [{ sid: 's', a0: 0, a1: 1, e1: 1 }], 0.016, false);
    const grown = d.get('gpu', 's')!;
    expect(grown.a1 - grown.a0).toBeLessThan(0.2);
    for (let i = 0; i < 100; i++) d.step('gpu', [{ sid: 's', a0: 0, a1: 1, e1: 1 }], 0.016, false);
    expect(d.get('gpu', 's')!.a1).toBeCloseTo(1, 1);
    d.step('gpu', [{ sid: 's', a0: 0.5, a1: 1.5, e1: 1.5 }], 0.016, false);
    expect(d.get('gpu', 's')!.a0).toBeGreaterThan(0);
    expect(d.get('gpu', 's')!.a0).toBeLessThan(0.5);
    d.step('gpu', [], 0.016, false);
    expect(d.get('gpu', 's')!.gone).toBe(true);
    for (let i = 0; i < 300; i++) d.step('gpu', [], 0.016, false);
    expect(d.get('gpu', 's')).toBeUndefined();
  });
  it('a snapped arc is at full size and opacity at once', () => {
    const d = new Display();
    d.snap('ram', 's', { sid: 's', a0: 1, a1: 2, e1: 2 });
    expect(d.get('ram', 's')).toMatchObject({ a0: 1, a1: 2, al: 1, gone: false });
  });
  it('instant when motion is reduced', () => {
    const d = new Display();
    d.step('gpu', [{ sid: 's', a0: 0, a1: 1, e1: 1 }], 0.016, true);
    expect(d.get('gpu', 's')).toMatchObject({ a1: 1, al: 1 });
  });
});

describe('eviction risk: only in a tier under 30% free, oldest idle first, never running', () => {
  const e = (id: string, size: number, last: number, running = false): Entry => ({ id, size, last, running, runStart: 0 });
  it('none while 30% or more is free', () => {
    expect(riskMap('gpu', 1000, [e('a', 300, 1), e('b', 400, 2)]).size).toBe(0); // 30% free exactly
    expect(riskMap('ram', 1000, [e('a', 100, 1)]).size).toBe(0);
  });
  it('under 30% free the front of the line is at full risk and it fades along the line', () => {
    // 900 used, 10% free: the window is 200 tokens
    const r = riskMap('ram', 1000, [e('a', 100, 1), e('b', 100, 2), e('c', 100, 3), e('d', 600, 4)]);
    expect(r.get('a')).toBe(1);
    expect(r.get('b')).toBeCloseTo(0.5);
    expect(r.get('c')).toBe(0);
    expect(r.get('d')).toBe(0);
  });
  it('a running session never gets a risk, and does not count toward the line', () => {
    const r = riskMap('gpu', 1000, [e('run', 500, 0, true), e('a', 100, 1), e('b', 300, 2)]);
    expect(r.has('run')).toBe(false);
    expect(r.get('a')).toBe(1);
  });
  it('each tier is judged on its own free space', () => {
    const m = mk({ ...cfg, ramCap: 1000 });
    sess(m, 'a', { gpu: 100, ram: 950, ctx: 950, last: 1 });
    expect(m.risk('ram').get('a')).toBe(1);
    expect(m.risk('gpu').size).toBe(0);
  });
});

describe('labels: stacked on the left and right without overlapping', () => {
  const box = { cx: 500, cy: 400, r1: 330, r2: 360, gap: 16, minY: 10, maxY: 790 };
  const same = (n: number, angle: number) => Array.from({ length: n }, (_, i) => ({ id: `s${i}`, angle: angle + i * 0.01, alpha: 1 }));
  const clear = (ys: number[]) => ys.sort((a, b) => a - b).every((y, i, a) => i === 0 || y - a[i - 1] >= box.gap - 1e-9);

  it('requests all on the same spot of the ring still get their own line', () => {
    const out = layoutLabels(same(6, 0), box);
    expect(out).toHaveLength(6);
    expect(clear(out.filter((o) => o.side === 1).map((o) => o.ty))).toBe(true);
  });
  it('spread around the wheel: no overlap on either side, all inside the area', () => {
    const items = Array.from({ length: 14 }, (_, i) => ({ id: `s${i}`, angle: -Math.PI / 2 + (i * 0.45), alpha: 1 }));
    const out = layoutLabels(items, box);
    for (const side of [1, -1]) expect(clear(out.filter((o) => o.side === side).map((o) => o.ty))).toBe(true);
    for (const o of out) { expect(o.ty).toBeGreaterThanOrEqual(box.minY); expect(o.ty).toBeLessThanOrEqual(box.maxY); }
  });
  it('a pile at the bottom is pushed back up, not off the area', () => {
    const out = layoutLabels(same(10, Math.PI / 2 - 0.3), box).filter((o) => o.side === 1);
    expect(Math.max(...out.map((o) => o.ty))).toBeLessThanOrEqual(box.maxY);
    expect(clear(out.map((o) => o.ty))).toBe(true);
  });
  it('left labels sit left of the wheel, right labels right; fades follow the arc', () => {
    const out = layoutLabels([{ id: 'l', angle: Math.PI, alpha: 0.4 }, { id: 'r', angle: 0, alpha: 1 }], box);
    const l = out.find((o) => o.id === 'l')!, r = out.find((o) => o.id === 'r')!;
    expect(l.side).toBe(-1); expect(r.side).toBe(1);
    expect(l.tx).toBeLessThan(box.cx); expect(r.tx).toBeGreaterThan(box.cx);
    expect(l.alpha).toBe(0.4);
  });
});

describe('label text', () => {
  const w = (t: string) => t.length * 7;
  it('fits whole when there is room; the key gives way first, the progress always stays', () => {
    expect(fitLabel('ab12·cd34', 'coding-agent', 'prefill 1.8k/5.3k', 400, w)).toBe('ab12·cd34 · coding-agent · prefill 1.8k/5.3k');
    const t = fitLabel('ab12·cd34', 'coding-agent', 'prefill 1.8k/5.3k', 280, w);
    expect(t).toMatch(/^ab12·cd34 · coding.*… · prefill 1\.8k\/5\.3k$/);
    expect(w(t)).toBeLessThanOrEqual(280);
    expect(fitLabel('ab12·cd34', 'coding-agent', 'decode 184 tok', 190, w)).toBe('ab12·cd34 · decode 184 tok');
    expect(fitLabel('ab12·cd34', 'coding-agent', 'decode 184 tok', 20, w)).toBe('decode 184 tok');
  });
  it('two-line head: id and key, the key cut first', () => {
    expect(fitHead('ab12·cd34', 'coding-agent', 300, w)).toBe('ab12·cd34 · coding-agent');
    expect(fitHead('ab12·cd34', 'coding-agent', 130, w)).toMatch(/^ab12·cd34 · .+…$/);
    expect(fitHead('ab12·cd34', 'coding-agent', 40, w)).toBe('ab12·cd34');
  });
});

describe('progress text', () => {
  const k = (n: number) => `${Math.round(n / 1000)}k`;
  it('a fully cached prompt says so instead of prefill 0/0', () => {
    expect(progressText('prefill', 0, 0, 0, k)).toBe('prefill · all cached');
  });
  it('a prompt with work left shows done/total; decode shows tokens', () => {
    expect(progressText('prefill', 3000, 14000, 0, k)).toBe('prefill 3k/14k');
    expect(progressText('decode', 14000, 14000, 120.7, k)).toBe('decode 120 tok');
  });
});

describe('gpu_used_tokens belongs to the running requests, in pool units', () => {
  const apply = (m: WheelModel, n: number | null) => (m as unknown as { applyUsed(n: number | null): void }).applyUsed(n);
  const run = (m: WheelModel, id: string, total: number, phase: 'prefill' | 'decode', gpu = 0) => {
    const s = sess(m, id, { gpu, ctx: total, last: 5 });
    s.reqs.set(id, { id, t0: 5, ttft: 1, phase, total, base: 0, comp: total, gen: 0, prefilled: 0, out: null, end: null, est: true } as never);
    return s;
  };

  it('running requests own all of it, split by prompt size; no unowned arc while anything runs', () => {
    const m = mk({ ...cfg, gpuCap: 315_645 }, false);
    const a = run(m, 'a', 30_000, 'prefill'), b = run(m, 'b', 10_000, 'prefill');
    apply(m, 40_000);
    expect(a.gpu).toBeCloseTo(30_000, 3);
    expect(b.gpu).toBeCloseTo(10_000, 3);
    apply(m, 160_000);
    expect(a.gpu).toBeCloseTo(120_000, 3); // the figure is pool units: three quarters of it is the bigger prompt's
    expect(m.unowned).toBe(0);
    expect(m.layout('gpu').some((x) => x.sid === UNOWNED_SID)).toBe(false);
  });

  it('prod sequence: one 44.6k request, nothing running 0, prefill 164k..176k, decode 19.6k, then 0: its arc swells, shrinks and stays idle at its decode size', () => {
    const m = mk({ ...cfg, gpuCap: 315_645, poolRatio: 0.44 }, false);
    apply(m, 0);
    expect(m.unowned).toBe(0);
    const s = run(m, 'bench', 44_600, 'prefill');
    for (const used of [164_000, 170_000, 176_000]) { apply(m, used); expect(s.gpu).toBeCloseTo(used, 0); expect(m.unowned).toBe(0); }
    s.reqs.get('bench')!.phase = 'decode';
    apply(m, 19_600);
    expect(s.gpu).toBeCloseTo(19_600, 0); // it shrank to its decode size
    expect(s.lastDecode).toBeCloseTo(19_600, 0);
    // the share per prompt token (0.44) is what idle sessions are sized with
    expect(m.ratio).toBeCloseTo(0.44, 1);
    m.end({ request_id: 'bench', session: 'bench', key: 'k', token_id: 't', started: 5, first_token: 9, ended: 20, prompt_tokens: 44_600, completion_tokens: 200,
      served: { gpu: 0, ram: 0, disk: 0, computed: 44_600 }, model: 'm' } as never, 20, false);
    apply(m, 0);
    expect(s.reqs.size).toBe(0);
    expect(s.gpu).toBeCloseTo(19_600, 0); // idle, still on the ring at its decode size
    expect(m.unowned).toBe(0);
  });

  it('the unowned arc exists only with nothing running, and the ratio learned from requests entering decode alone sizes sessions that never decoded here', () => {
    const m = mk({ ...cfg, gpuCap: 315_645 }, false);
    apply(m, 5_000);
    expect(m.unowned).toBe(5_000); // held by the engine, no request running
    for (let i = 0; i < 12; i++) { // each request enters decode alone and measures 0.5 pool tokens per prompt token
      const s = run(m, `x${i}`, 10_000, 'decode');
      apply(m, 5_000);
      s.reqs.clear();
    }
    expect(m.unowned).toBe(0);
    expect(m.ratio).toBeLessThan(0.55);
    expect(m.pool(20_000)).toBeLessThan(11_000);
  });

  it('an unknown figure leaves the estimate: no unowned arc, no live share', () => {
    const m = mk(undefined, false);
    const s = run(m, 'a', 8_000, 'prefill');
    apply(m, 6_000);
    expect(s.reqs.get('a')!.pool).toBeCloseTo(6_000, 3);
    apply(m, null);
    expect(s.reqs.get('a')!.pool).toBeUndefined();
    expect(m.unowned).toBe(0);
  });

  it('the running count never passes the slots', () => {
    const m = mk({ ...cfg, slots: 2 });
    for (const id of ['a', 'b', 'c']) sess(m, id, {}).reqs.set(id, { id, t0: 1, ttft: 0, phase: 'decode', total: 0, gen: 0 } as never);
    expect(m.running()).toBe(2);
  });
});

describe('funnel: a session lined up across the rings', () => {
  const rot = { gpu: 0, ram: 0, disk: 0 };
  const mid = (v: { a0: number; a1: number }) => (v.a0 + v.a1) / 2;
  it('RAM and disk centres end up at the GPU arc centre; the lines run arc end to arc end', () => {
    const spans = { gpu: { a0: 0.2, a1: 0.5 }, ram: { a0: 2.0, a1: 2.6 }, disk: { a0: 4.0, a1: 5.5 } };
    const t = alignTargets(spans, rot);
    const turned = { gpu: spans.gpu, ram: { a0: spans.ram.a0 + t.ram!, a1: spans.ram.a1 + t.ram! }, disk: { a0: spans.disk.a0 + t.disk!, a1: spans.disk.a1 + t.disk! } };
    const near = (a: number, b: number) => Math.cos(a - b);
    expect(near(mid(turned.ram), mid(turned.gpu))).toBeCloseTo(1, 9);
    expect(near(mid(turned.disk), mid(turned.gpu))).toBeCloseTo(1, 9);
    const bands = { gpu: [0.86, 1] as [number, number], ram: [0.66, 0.82] as [number, number], disk: [0, 0.6] as [number, number] };
    const lines = funnelLines(turned, bands);
    expect(lines).toHaveLength(4);
    const ramStart = lines.find((l) => l.tier === 'ram' && l.end === 'start')!, ramEnd = lines.find((l) => l.tier === 'ram' && l.end === 'end')!;
    expect(ramStart.fromAngle).toBe(turned.ram.a0);
    expect(ramStart.toAngle).toBe(turned.gpu.a0);
    expect(ramEnd.fromAngle).toBe(turned.ram.a1);
    expect(ramEnd.toAngle).toBe(turned.gpu.a1);
    expect([ramStart.fromR, ramStart.toR]).toEqual([0.82, 0.86]);
    const dk = lines.find((l) => l.tier === 'disk' && l.end === 'start')!;
    expect([dk.fromR, dk.toR]).toEqual([0.6, 0.86]);
  });
  it('with no GPU copy the disk lines up with RAM and connects to it; a tier with no arc has no line', () => {
    const spans = { ram: { a0: 1, a1: 1.4 }, disk: { a0: 3, a1: 3.8 } };
    const t = alignTargets(spans, rot);
    expect(t.ram).toBeUndefined();
    expect(Math.cos(mid(spans.disk) + t.disk! - mid(spans.ram))).toBeCloseTo(1, 9);
    const bands = { gpu: [0.86, 1] as [number, number], ram: [0.66, 0.82] as [number, number], disk: [0, 0.6] as [number, number] };
    const lines = funnelLines(spans, bands);
    expect(lines.every((l) => l.tier === 'disk')).toBe(true);
    expect(lines[0].toR).toBe(0.66);
    expect(funnelLines({ gpu: { a0: 0, a1: 1 } }, bands)).toEqual([]);
  });
  it('rotates the short way, and the queue wins: no focus turning while a move is queued', () => {
    const q = new MoveQueue();
    q.focus = { ram: 1 };
    q.turn(1, true);
    expect(q.rot.ram).toBeCloseTo(1, 9);
    q.focus = { ram: 2 };
    q.enqueue(mv('s', 'gpu', 'ram', 10));
    q.turn(1, true);
    expect(q.rot.ram).toBeCloseTo(0, 9); // heads for the move's line-up (rotT), not the focus
  });
  it('rubber settle: the ring overshoots its target a little, rebounds and settles; no overshoot when motion is reduced; back on release', () => {
    const q = new MoveQueue();
    q.focus = { ram: 1 };
    let peak = 0;
    for (let t = 0; t < 1.5; t += 1 / 60) { q.turn(1 / 60, false); peak = Math.max(peak, q.rot.ram); }
    expect(peak).toBeGreaterThan(1.02);
    expect(peak).toBeLessThan(1.15);
    expect(q.rot.ram).toBeCloseTo(1, 2);
    q.focus = null; // released: springs back to the normal line-up
    for (let t = 0; t < 1.5; t += 1 / 60) q.turn(1 / 60, false);
    expect(q.rot.ram).toBeCloseTo(0, 2);
    expect(q.springing).toBe(false);
    const r = new MoveQueue();
    r.focus = { ram: 1 };
    r.turn(1 / 60, true);
    expect(r.rot.ram).toBe(1);
  });
});

describe('reserved growth space on the GPU ring', () => {
  const per = (tokens: number, cap: number) => (tokens / cap) * TAU;
  const ent = (id: string, size: number, last: number, run?: { start: number; reserve: number }): Entry =>
    ({ id, size, last, running: !!run, runStart: run?.start ?? 0, reserve: run?.reserve ?? 0 });
  const CAP = 100_000;

  it('every running request gets its own reserve right after its arc; neighbours start after it and nothing overlaps', () => {
    const a = arcsOf('gpu', CAP, [ent('idle1', 10_000, 1), ent('runA', 5_000, 9, { start: 10, reserve: 8_000 }), ent('runB', 3_000, 9, { start: 12, reserve: 6_000 }), ent('idle0', 4_000, 0)]);
    expect(a.map((x) => x.sid)).toEqual(['idle0', 'idle1', 'runA', 'runB']);
    for (let i = 0; i < a.length; i++) {
      expect(a[i].e1).toBeGreaterThanOrEqual(a[i].a1 - 1e-12);
      if (i) expect(a[i].a0).toBeGreaterThanOrEqual(a[i - 1].e1 - 1e-12); // the next arc starts after the previous slot, reserve included
    }
    const runA = a[2], runB = a[3];
    expect(runA.e1 - runA.a1).toBeCloseTo(per(8_000, CAP), 9);
    expect(runB.a0).toBeCloseTo(runA.e1, 9); // runB sits after runA's reserve, not under it
    expect(a[1].e1).toBe(a[1].a1); // an idle session has no reserve
  });

  it('as the request grows it fills its own reserve and the neighbours stay; past the reserve it pushes the next one', () => {
    const at = (size: number) => arcsOf('gpu', CAP, [ent('runA', size, 9, { start: 10, reserve: Math.max(0, 13_000 - size) }), ent('next', 2_000, 20, { start: 30, reserve: 0 })]);
    const before = at(5_000), mid = at(9_000);
    expect(mid[0].a1 - mid[0].a0).toBeGreaterThan(before[0].a1 - before[0].a0); // the solid arc grew
    expect(mid[1].a0).toBeCloseTo(before[1].a0, 9); // into its own reserve: the neighbour did not move
    // outgrows the planned reserve (reserve 0 now): the slot is the arc, the neighbour is pushed along
    const over = arcsOf('gpu', CAP, [ent('runA', 15_000, 9, { start: 10, reserve: 0 }), ent('next', 2_000, 20, { start: 30, reserve: 0 })]);
    expect(over[1].a0).toBeGreaterThan(before[1].a0);
    expect(over[1].a0).toBeCloseTo(over[0].a1, 9);
  });

  it('the reserve is limited to the free pool, oldest request first; the layout never passes the circle', () => {
    const a = arcsOf('gpu', CAP, [ent('idle', 80_000, 1), ent('r1', 5_000, 9, { start: 10, reserve: 10_000 }), ent('r2', 3_000, 9, { start: 12, reserve: 10_000 })]);
    const last = a[a.length - 1];
    expect(last.e1 - -Math.PI / 2).toBeLessThanOrEqual(TAU + 1e-9);
    expect((a[1].e1 - a[1].a1) / TAU * CAP).toBeCloseTo(10_000, 3); // the older request got its reserve
    expect((a[2].e1 - a[2].a1) / TAU * CAP).toBeCloseTo(2_000, 3); // the newer one got what was left (100k - 88k - 10k)
  });

  it('the displayed gap closes smoothly when the request ends, and the neighbour slides back instead of jumping', () => {
    const d = new Display();
    const withRes = arcsOf('gpu', CAP, [ent('runA', 5_000, 9, { start: 10, reserve: 8_000 }), ent('next', 2_000, 20, { start: 30, reserve: 0 })]);
    for (let i = 0; i < 200; i++) d.step('gpu', withRes, 0.016, false);
    const open = d.get('gpu', 'next')!.a0;
    const closed = arcsOf('gpu', CAP, [ent('runA', 5_000, 20, { start: 10, reserve: 0 }), ent('next', 2_000, 20, { start: 30, reserve: 0 })]); // runA's request ended: no reserve
    d.step('gpu', closed, 0.016, false);
    const one = d.get('gpu', 'next')!.a0;
    expect(one).toBeLessThan(open);
    expect(one).toBeGreaterThan(closed[1].a0); // a step, not a jump
    for (let i = 0; i < 200; i++) d.step('gpu', closed, 0.016, false);
    expect(d.get('gpu', 'next')!.a0).toBeCloseTo(closed[1].a0, 2);
    expect(d.get('gpu', 'runA')!.e1).toBeCloseTo(d.get('gpu', 'runA')!.a1, 2);
  });

  it('the model reserves the remaining prefill plus a decode allowance from the session\'s recent completions, and counts it in "reserved"', () => {
    const m = mk({ ...cfg, gpuCap: 100_000 }, false);
    const s = sess(m, 'agentb', { gpu: 4_000, ctx: 4_000, last: 5 });
    s.outEst = 600;
    s.reqs.set('r', { id: 'r', t0: 5, ttft: 2, phase: 'prefill', total: 10_000, base: 4_000, comp: 6_000, gen: 0, credit: 0, out: null } as never);
    expect(m.reserveOf(s)).toBe(10_000 + 600 - 4_000);
    expect(m.reservedTokens()).toBeCloseTo(6_600, 0);
    s.reqs.get('r')!.out = 250; // the real completion size, once the event is known
    expect(m.reserveOf(s)).toBe(10_000 + 250 - 4_000);
    s.reqs.clear();
    expect(m.reserveOf(s)).toBe(0);
    expect(m.reservedTokens()).toBe(0);
  });
});

describe('the allocator: arcs keep their place', () => {
  const CAP = 100_000, TOPA = -Math.PI / 2;
  const ent = (id: string, size: number, last: number, run?: { start: number; reserve: number }): Entry =>
    ({ id, size, last, running: !!run, runStart: run?.start ?? 0, reserve: run?.reserve ?? 0 });
  const starts = (a: { sid: string; a0: number }[]) => Object.fromEntries(a.map((x) => [x.sid, x.a0 - TOPA]));
  const per = (n: number) => (n / CAP) * TAU;

  it('a new session takes free space and leaves every existing start angle alone', () => {
    const pl = new Placer();
    const a0 = starts(pl.place('gpu', CAP, [ent('a', 10_000, 1), ent('b', 5_000, 2)]));
    const a1 = starts(pl.place('gpu', CAP, [ent('a', 10_000, 1), ent('b', 5_000, 2), ent('c', 8_000, 3)]));
    expect(a1.a).toBeCloseTo(a0.a, 12);
    expect(a1.b).toBeCloseTo(a0.b, 12);
    expect(a1.c).toBeCloseTo(per(15_000), 9); // right after the last one placed
    // the order does not decide the place: an older session added later does not push the others
    const a2 = starts(pl.place('gpu', CAP, [ent('a', 10_000, 1), ent('b', 5_000, 2), ent('c', 8_000, 3), ent('old', 2_000, 0)]));
    expect(a2.a).toBeCloseTo(a0.a, 12);
    expect(a2.c).toBeCloseTo(a1.c, 12);
    expect(a2.old).toBeGreaterThanOrEqual(per(23_000) - 1e-9);
  });

  it('placing the same entries again changes nothing (idempotent)', () => {
    const pl = new Placer();
    const e = [ent('a', 10_000, 1), ent('b', 5_000, 2), ent('c', 8_000, 3)];
    const first = starts(pl.place('gpu', CAP, e));
    expect(starts(pl.place('gpu', CAP, e))).toEqual(first);
    expect(starts(pl.peek('gpu', CAP, e))).toEqual(first);
  });

  it('an arc grows into the free space right after it, without moving anyone', () => {
    const pl = new Placer();
    pl.place('gpu', CAP, [ent('a', 10_000, 1), ent('b', 5_000, 2)]);
    pl.place('gpu', CAP, [ent('a', 10_000, 1)]); // b leaves: a hole after a
    const grown = pl.place('gpu', CAP, [ent('a', 18_000, 1)])[0];
    expect(grown.a0 - TOPA).toBeCloseTo(0, 12);
    expect((grown.a1 - grown.a0)).toBeCloseTo(per(18_000), 9);
  });

  it('a blocked grower relocates into a gap that fits; its neighbours stay', () => {
    const pl = new Placer();
    const before = starts(pl.place('gpu', CAP, [ent('a', 10_000, 1), ent('b', 10_000, 2), ent('c', 10_000, 3)]));
    const after = starts(pl.place('gpu', CAP, [ent('a', 30_000, 1), ent('b', 10_000, 2), ent('c', 10_000, 3)]));
    expect(after.b).toBeCloseTo(before.b, 12);
    expect(after.c).toBeCloseTo(before.c, 12);
    expect(after.a).toBeGreaterThanOrEqual(per(20_000) - 1e-9); // a slid past the others, into the free space after c
  });

  it('only when no gap fits anywhere are neighbours pushed, and only as far as needed', () => {
    const pl = new Placer();
    pl.place('gpu', CAP, [ent('a', 30_000, 1), ent('b', 30_000, 2), ent('c', 30_000, 3)]); // 90k of 100k, a 10k hole at the end
    const before = starts(pl.place('gpu', CAP, [ent('a', 30_000, 1), ent('b', 30_000, 2), ent('c', 30_000, 3)]));
    const after = starts(pl.place('gpu', CAP, [ent('a', 40_000, 1), ent('b', 30_000, 2), ent('c', 30_000, 3)]));
    expect(after.a).toBeCloseTo(before.a, 12);
    expect(after.b).toBeCloseTo(before.b + per(10_000), 9); // b and c shifted by exactly the 10k that was missing
    expect(after.c).toBeCloseTo(before.c + per(10_000), 9);
  });

  it('an evicted session leaves a hole: its neighbours do not close up, and a newcomer can take the hole', () => {
    const pl = new Placer();
    const before = starts(pl.place('gpu', CAP, [ent('a', 10_000, 1), ent('b', 10_000, 2), ent('c', 10_000, 3)]));
    const after = starts(pl.place('gpu', CAP, [ent('a', 10_000, 1), ent('c', 10_000, 3)]));
    expect(after.a).toBeCloseTo(before.a, 12);
    expect(after.c).toBeCloseTo(before.c, 12);
    const again = starts(pl.place('gpu', CAP, [ent('a', 10_000, 1), ent('c', 10_000, 3), ent('d', 5_000, 4)]));
    expect(again.c).toBeCloseTo(before.c, 12);
    expect(again.d).toBeGreaterThanOrEqual(per(30_000) - 1e-9); // first fit after the last placed, not into the older hole
  });

  it('a request keeps its slot while it fills its own reserve, and the older arcs before it never move', () => {
    const pl = new Placer();
    const e = (size: number, reserve: number) => [ent('idle', 20_000, 1), ent('run', size, 5, { start: 10, reserve })];
    const s0 = starts(pl.place('gpu', CAP, e(5_000, 15_000)));
    const s1 = starts(pl.place('gpu', CAP, e(12_000, 8_000)));
    expect(s1.idle).toBeCloseTo(s0.idle, 12);
    expect(s1.run).toBeCloseTo(s0.run, 12);
  });
});
