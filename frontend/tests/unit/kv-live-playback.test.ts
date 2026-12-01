// The KV Cache Store page's playback: every event is shown `delay` seconds after
// it happened, in order; the rings follow the exact tier totals; a request reserves,
// prefills and decodes on the GPU pool at its real pace; stored tokens move as pieces.
import { describe, it, expect } from 'vitest';

import { buildCfg, KvLiveController } from '@/lib/kv-live/controller';
import { actionsForPoll, newPollState, PlayClock, Timeline } from '@/lib/kv-live/playback';
import { bytesToTokens, firstTokenOf, GIB, Palette, phaseOf, shortSession } from '@/lib/kv-live/scale';
import { newest, type Hooks } from '@/lib/kv-live/wheel-model';
import { CAPACITY, CAPACITY_BIG_DISK, CAPACITY_STORE_OFF, event, live } from '../component/kv-live-fixtures';

const quiet: Hooks = { changed: () => {}, animate: () => false };
const moving: Hooks = { changed: () => {}, animate: () => true };
const wall = (serverSeconds: number) => serverSeconds * 1000;
const BPT = (25 * GIB) / 315_645;

describe('scheduler: events land at event time + delay, in order', () => {
  it('the playhead is server time minus the delay and freezes while paused', () => {
    const c = new PlayClock(10);
    c.sync(1000, wall(1000));
    expect(c.playhead(wall(1000))).toBe(990);
    expect(c.playhead(wall(1004))).toBe(994);
    c.pause(wall(1004));
    expect(c.playhead(wall(1009))).toBe(994);
    c.resume(wall(1009));
    expect(c.playhead(wall(1010))).toBe(995);
    c.delay = 5;
    expect(c.playhead(wall(1010))).toBe(1000);
  });

  it('a poll becomes start, decode and end actions at started, first token and ended, plus its totals', () => {
    const ev = event({ request_id: 'a', started: 100, first_token: 104, ended: 109 });
    const acts = actionsForPoll(live({ now: 110, events: [ev] }), newPollState());
    expect(acts.map((a) => [a.kind, a.at])).toEqual([['start', 100], ['decode', 104], ['end', 109], ['totals', 110]]);
  });

  it('an event seen in an earlier poll is not played twice', () => {
    const st = newPollState();
    const ev = event({ request_id: 'a' });
    actionsForPoll(live({ events: [ev] }), st);
    expect(actionsForPoll(live({ events: [ev] }), st).map((a) => a.kind)).toEqual(['totals']);
  });

  it('the timeline gives actions in time order whatever order the polls added them', () => {
    const t = new Timeline();
    const e1 = event({ request_id: 'a', started: 100, first_token: 104, ended: 109 });
    const e2 = event({ request_id: 'b', started: 102, first_token: 103, ended: 105 });
    t.add(actionsForPoll(live({ now: 110, events: [e1, e2] }), newPollState()).filter((a) => a.kind !== 'totals'));
    const due = t.takeDue(1e9).map((a) => ('ev' in a ? `${a.kind}:${a.ev.request_id}` : a.kind));
    expect(due).toEqual(['start:a', 'start:b', 'decode:b', 'decode:a', 'end:b', 'end:a']);
    expect(t.size).toBe(0);
  });

  it('on the page: the request runs from started + delay, decodes at first token + delay and ends at ended + delay', () => {
    const c = new KvLiveController(quiet, 10);
    c.ingest(live({ now: 1000, events: [] }), wall(1000));
    const ev = event({ request_id: 'a', started: 1011, first_token: 1015, ended: 1020 });
    c.ingest(live({ now: 1022, events: [ev] }), wall(1022));
    const phase = () => {
      const s = c.model!.sessions.get(ev.session);
      return s?.reqs.get('a')?.phase ?? null;
    };
    c.tick(wall(1020.9));
    expect(phase()).toBeNull();
    c.tick(wall(1021));
    expect(phase()).toBe('prefill');
    expect(c.model!.feed).toHaveLength(1);
    c.tick(wall(1024.9));
    expect(phase()).toBe('prefill');
    c.tick(wall(1025));
    expect(phase()).toBe('decode');
    c.tick(wall(1029.9));
    expect(phase()).toBe('decode');
    c.tick(wall(1030));
    expect(phase()).toBeNull();
    expect(c.model!.running()).toBe(0);
  });

  it('a shorter delay plays the same request sooner', () => {
    const c = new KvLiveController(quiet, 5);
    const ev = event({ request_id: 'a', started: 1011, first_token: 1015, ended: 1020 });
    c.ingest(live({ now: 1000, events: [] }), wall(1000));
    c.ingest(live({ now: 1013, events: [ev] }), wall(1013));
    c.tick(wall(1015.9));
    expect(c.model!.running()).toBe(0);
    c.tick(wall(1016));
    expect(c.model!.running()).toBe(1);
  });

  it('pause holds the playback and play continues from where it stopped', () => {
    const c = new KvLiveController(quiet, 10);
    c.ingest(live({ now: 1000, events: [] }), wall(1000));
    c.ingest(live({ now: 1013, events: [event({ request_id: 'a', started: 1011, first_token: 1015, ended: 1020 })] }), wall(1013));
    c.clock.pause(wall(1015));
    c.tick(wall(1100));
    expect(c.model!.running()).toBe(0);
    c.clock.resume(wall(1100));
    c.tick(wall(1106));
    expect(c.model!.running()).toBe(1);
  });

  it('what finished before the page opened shows in the feed and totals and sits idle on the wheel', () => {
    const c = new KvLiveController(quiet, 10);
    const old = event({ request_id: 'old', started: 900, first_token: 904, ended: 909 });
    c.ingest(live({ now: 1000, events: [old] }), wall(1000));
    expect(c.model!.feed.map((f) => f.id)).toEqual(['old']);
    expect(c.model!.stats.reqs).toBe(1);
    expect(c.timeline.size).toBe(0);
    const s = c.model!.sessions.get(old.session)!;
    expect(s.gpu).toBeCloseTo(44_628 + 312, 0);
    expect(s.reqs.size).toBe(0);
  });
});

describe('scale: tiers in tokens', () => {
  it('the d5 numbers: a 315,645-token pool, 24 GiB of RAM and 250 GB of disk at the engine bytes per token', () => {
    const cfg = buildCfg(CAPACITY);
    expect(cfg.gpuCap).toBe(315_645);
    expect(cfg.ramCap).toBe(Math.round((24 * GIB) / BPT));
    expect(cfg.diskCap).toBe(Math.round(250_000_000_000 / BPT));
    expect(cfg.bptEstimated).toBe(false);
    expect(cfg.storeOn).toBe(true);
    expect(cfg.slots).toBe(8);
  });

  it('bytes per token unknown: 85,000 is assumed and it says estimated', () => {
    const cfg = buildCfg({ ...CAPACITY, bytes_per_token: null, gpu_kv_bytes: null });
    expect(cfg.bpt).toBe(85_000);
    expect(cfg.bptEstimated).toBe(true);
    expect(cfg.ramCap).toBe(Math.round((24 * GIB) / 85_000));
    expect(bytesToTokens(85_000 * 10, 85_000)).toBe(10);
    expect(bytesToTokens(null, 85_000)).toBe(0);
  });

  it('a pool size missing from the log is estimated from its bytes', () => {
    const cfg = buildCfg({ ...CAPACITY, gpu_kv_tokens: null, bytes_per_token: null, gpu_kv_bytes: 85_000 * 1000 });
    expect(cfg.gpuCap).toBe(1000);
    expect(cfg.gpuEstimated).toBe(true);
  });

  it('store off: no RAM or disk tier; a big disk is just more tokens', () => {
    const off = buildCfg(CAPACITY_STORE_OFF);
    expect([off.storeOn, off.ramCap, off.diskCap]).toEqual([false, 0, 0]);
    expect(buildCfg(CAPACITY_BIG_DISK).diskCap).toBeGreaterThan(buildCfg(CAPACITY).diskCap * 7);
  });

  it('session ids are shortened kvsig-style', () => {
    expect(shortSession('7dc3a44e91f2')).toBe('7dc3·a44e');
    expect(shortSession('req:abcdef123456789')).toBe('req:abcdef12');
  });

  it('the palette: golden-angle hues, 40 sessions all distinct', () => {
    const p = new Palette();
    const all = new Set(Array.from({ length: 40 }, (_, i) => p.colorOf(`s${i}`)));
    expect(all.size).toBe(40);
    expect(p.colorOf('s3')).toBe(p.colorOf('s3'));
  });
});

describe('reconcile: RAM and disk follow the exact per-key totals', () => {
  it('the first poll fills every tier to its totals, per key', () => {
    const c = new KvLiveController(quiet, 10);
    c.ingest(live(), wall(1010));
    const m = c.model!;
    expect(m.sum('ram') * BPT / GIB).toBeCloseTo(12, 0);
    expect(m.sum('disk') * BPT / GIB).toBeCloseTo(60, 0);
    // by key: the keys' own totals, placed on "earlier" sessions of those keys
    const ramOf = (name: string) => [...m.sessions.values()].filter((s) => s.key === name).reduce((a, s) => a + s.ram, 0) * BPT / GIB;
    expect(ramOf('team-agents')).toBeCloseTo(8, 0);
    expect(ramOf('ci-runner')).toBeCloseTo(4, 0);
  });

  it('a later poll that shows less in RAM drops the least recently used first, at its playback time, and never a running session', () => {
    const c = new KvLiveController(moving, 10);
    const a = event({ request_id: 'a', session: 'aaaa1111bbbb', started: 900, first_token: 902, ended: 905, prompt_tokens: 20_000, completion_tokens: 0 });
    const b = event({ request_id: 'b', session: 'cccc2222dddd', started: 950, first_token: 952, ended: 955, prompt_tokens: 20_000, completion_tokens: 0 });
    c.ingest(live({ events: [a, b], tiers: { ...live().tiers, ram: { used: 40_000 * BPT, dead: 0 }, disk: { used: 0, dead: 0 }, by_key: [{ token_id: 'tok-team', name: 'team-agents', ram: 40_000 * BPT, disk: 0 }] } }), wall(1010));
    const m = c.model!;
    expect(m.sessions.get('aaaa1111bbbb')!.ram).toBeGreaterThan(19_000);
    // a shrinks to 20k tokens in RAM: the older session (a) goes first
    c.ingest(live({ now: 1020, tiers: { ...live().tiers, ram: { used: 20_000 * BPT, dead: 0 }, disk: { used: 0, dead: 0 }, by_key: [{ token_id: 'tok-team', name: 'team-agents', ram: 20_000 * BPT, disk: 0 }] } }), wall(1020));
    expect(m.sessions.get('aaaa1111bbbb')!.ram).toBeGreaterThan(19_000);
    c.tick(wall(1030));
    expect(m.sessions.get('aaaa1111bbbb')!.ram).toBeLessThan(1_000);
    expect(m.sessions.get('cccc2222dddd')!.ram).toBeGreaterThan(19_000);
    // not spilled (the disk did not grow): dropped, shown as a dissolving arc and a red mark
    expect(m.queue.length).toBe(0);
    expect(m.particles.length).toBeGreaterThan(0);
  });

  it('RAM that shrank by what the disk grew by is a spill: a move RAM to disk', () => {
    const c = new KvLiveController(moving, 10);
    const a = event({ request_id: 'a', session: 'aaaa1111bbbb', started: 900, first_token: 902, ended: 905, prompt_tokens: 20_000, completion_tokens: 0 });
    const by = (ram: number, disk: number) => ({ ...live().tiers, ram: { used: ram * BPT, dead: 0 }, disk: { used: disk * BPT, dead: 0 }, by_key: [{ token_id: 'tok-team', name: 'team-agents', ram: ram * BPT, disk: disk * BPT }] });
    c.ingest(live({ events: [a], tiers: by(20_000, 0) }), wall(1010));
    c.ingest(live({ now: 1020, tiers: by(0, 20_000) }), wall(1020));
    c.tick(wall(1030));
    const s = c.model!.sessions.get('aaaa1111bbbb')!;
    expect(s.ram).toBeLessThan(1_000);
    expect(s.disk).toBeGreaterThan(19_000);
    const q = c.model!.queue;
    expect(q.waiting.concat(q.active ? [q.active] : [])).toHaveLength(1);
    expect(q.waiting[0]?.from ?? q.active!.from).toBe('ram');
    // the spilled part is not drawn on disk until the piece lands, and still drawn in RAM until it takes off
    expect(c.model!.size('disk', s)).toBeLessThan(1_000);
    expect(c.model!.size('ram', s)).toBeGreaterThan(19_000);
  });

  it('a key whose usage grew gets more tokens', () => {
    const c = new KvLiveController(quiet, 10);
    c.ingest(live(), wall(1010));
    const before = c.model!.sum('ram');
    const t = live().tiers;
    c.ingest(live({ now: 1020, tiers: { ...t, ram: { used: 16 * GIB, dead: 0 }, by_key: [{ token_id: 'tok-team', name: 'team-agents', ram: 12 * GIB, disk: 40 * GIB }, t.by_key[1]] } }), wall(1020));
    c.tick(wall(1030));
    expect(c.model!.sum('ram') - before).toBeCloseTo(4 * GIB / BPT, -3);
  });

  it('a tier whose daemon is silent (used null) is not reconciled on that poll, and is never read as 0', () => {
    const c = new KvLiveController(quiet, 10);
    c.ingest(live(), wall(1010));
    const ram = c.model!.sum('ram'), disk = c.model!.sum('disk');
    c.ingest(live({ now: 1020, tiers: { ...live().tiers, ram: { used: null, dead: null }, disk: { used: null, dead: null } } }), wall(1020));
    c.tick(wall(1030));
    expect(c.model!.sum('ram')).toBe(ram);
    expect(c.model!.sum('disk')).toBe(disk);
    c.ingest(live({ now: 1030, tiers: { ...live().tiers, ram: { used: 3 * GIB, dead: 0 }, by_key: [] } }), wall(1030));
    c.tick(wall(1040));
    expect(c.model!.sum('ram') * BPT / GIB).toBeCloseTo(3, 0);
  });
});

describe('the real schema: nulls', () => {
  it('a request with no key shows as "unknown"', () => {
    const c = new KvLiveController(quiet, 10);
    c.ingest(live({ now: 1000 }), wall(1000));
    const ev = event({ request_id: 'k', session: 'abcd1234ef56', key: null, token_id: null, started: 1005, first_token: null, ended: 1012, completion_tokens: null });
    c.ingest(live({ now: 1013, events: [ev], running: [{ request_id: 'z', session: 'ffff0000aaaa', key: null, token_id: null, phase: 'whatever', prompt_tokens: 5, started: 1012 }] }), wall(1013));
    c.tick(wall(1040));
    expect(c.model!.sessions.get('abcd1234ef56')!.key).toBe('unknown');
    expect(c.model!.feed[0].key).toBe('unknown');
  });

  it('phase: prefill stays prefill, anything else is decode; no first token means it ended with the request', () => {
    expect(phaseOf('prefill')).toBe('prefill');
    expect(phaseOf('decode')).toBe('decode');
    expect(phaseOf('queued')).toBe('decode');
    expect(firstTokenOf({ first_token: null, ended: 9 })).toBe(9);
    const c = new KvLiveController(quiet, 10);
    c.ingest(live({ now: 1000 }), wall(1000));
    c.ingest(live({ now: 1005, running: [{ request_id: 'z', session: 'ffff0000aaaa', key: null, token_id: null, phase: 'sampling', prompt_tokens: 5, started: 1004 }] }), wall(1005));
    c.tick(wall(1014));
    expect(newest(c.model!.sessions.get('ffff0000aaaa')!)!.phase).toBe('decode');
  });
});

// ---------------------------------------------------------------------------------------------
// The GPU pool: ONE shared pool in tokens; tokens outlive their request and leave only when needed.

const SMALL = { ...CAPACITY, gpu_kv_tokens: 20_000, gpu_kv_bytes: null, bytes_per_token: 85_000 };
const smallLive = (over: Parameters<typeof live>[0] = {}) =>
  live({ capacity: SMALL, tiers: { gpu_used_tokens: 0, ram: { used: 0, dead: 0 }, disk: { used: 0, dead: 0 }, by_key: [] }, ...over });
const computedOnly = (id: string, session: string, started: number, prompt: number, extra: Partial<ReturnType<typeof event>> = {}) =>
  event({ request_id: id, session, started, first_token: started + 4, ended: started + 8, prompt_tokens: prompt, served: { gpu: 0, ram: 0, disk: 0, computed: prompt }, completion_tokens: 0, ...extra });

describe('GPU pool', () => {
  it('a finished request keeps its tokens, idle, when gpu_used_tokens drops to zero', () => {
    const c = new KvLiveController(quiet, 10);
    c.ingest(smallLive({ now: 1000 }), wall(1000));
    c.ingest(smallLive({ now: 1020, events: [computedOnly('a', 'aaaa1111bbbb', 1011, 5000)] }), wall(1020));
    c.tick(wall(1022));
    expect(c.model!.sessions.get('aaaa1111bbbb')!.gpu).toBeGreaterThan(0);
    c.tick(wall(1030));
    expect(c.model!.running()).toBe(0);
    expect(c.model!.sessions.get('aaaa1111bbbb')!.gpu).toBe(5000);
    c.ingest(smallLive({ now: 1032 }), wall(1032));
    c.tick(wall(1042));
    expect(c.model!.sessions.get('aaaa1111bbbb')!.gpu).toBe(5000);
  });

  it('idle tokens are evicted least recently used first, and only when room is needed', () => {
    const c = new KvLiveController(quiet, 10);
    c.ingest(smallLive({ now: 1000 }), wall(1000));
    c.ingest(smallLive({
      now: 1100,
      events: [computedOnly('a', 'aaaa1111bbbb', 1011, 6000), computedOnly('b', 'bbbb1111cccc', 1030, 6000), computedOnly('c', 'cccc1111dddd', 1050, 6000)],
    }), wall(1100));
    c.tick(wall(1100));
    const g = (id: string) => c.model!.sessions.get(id)!.gpu;
    expect([g('aaaa1111bbbb'), g('bbbb1111cccc'), g('cccc1111dddd')]).toEqual([6000, 6000, 6000]);
    // a fourth session of 8,000 needs room: 18,000 held of 20,000, so the oldest goes (partly)
    c.ingest(smallLive({ now: 1112, events: [computedOnly('d', 'dddd1111eeee', 1105, 8000)] }), wall(1112));
    c.tick(wall(1120));
    expect(g('aaaa1111bbbb')).toBeLessThan(6000);
    expect(g('bbbb1111cccc')).toBe(6000);
    expect(g('cccc1111dddd')).toBe(6000);
    expect(g('dddd1111eeee')).toBeGreaterThan(0);
    expect(c.model!.sum('gpu')).toBeLessThanOrEqual(20_000);
    expect(c.model!.stats.gpuEvicted).toBeGreaterThan(0);
  });

  it('a running request reserves its whole prompt at once and paints it at the real prefill pace', () => {
    const c = new KvLiveController(quiet, 10);
    c.ingest(smallLive({ now: 1000 }), wall(1000));
    const ev = computedOnly('a', 'aaaa1111bbbb', 1011, 8000, { first_token: 1019, ended: 1030 });
    c.ingest(smallLive({ now: 1021, events: [ev] }), wall(1021));
    const s = () => c.model!.sessions.get('aaaa1111bbbb')!;
    c.tick(wall(1021)); // playhead 1011: just started
    expect(newest(s())!.total).toBe(8000);
    expect(s().gpu).toBe(0);
    c.tick(wall(1025)); // half of the 8 s prefill
    expect(s().gpu).toBeGreaterThan(3500);
    expect(s().gpu).toBeLessThan(4500);
    expect(newest(s())!.phase).toBe('prefill');
    c.tick(wall(1029)); // first token
    expect(s().gpu).toBe(8000);
    expect(newest(s())!.phase).toBe('decode');
  });

  it('what the pool already holds for the session is cached; the rest is computed', () => {
    const c = new KvLiveController(quiet, 10);
    c.ingest(smallLive({ now: 1000 }), wall(1000));
    c.ingest(smallLive({ now: 1020, events: [computedOnly('a', 'aaaa1111bbbb', 1011, 5000, { served: { gpu: 0, ram: 0, disk: 0, computed: 5000 } })] }), wall(1020));
    c.tick(wall(1040));
    c.ingest(smallLive({ now: 1060, events: [computedOnly('b', 'aaaa1111bbbb', 1050, 7000, { served: { gpu: 5000, ram: 0, disk: 0, computed: 2000 } })] }), wall(1060));
    c.tick(wall(1060)); // playhead 1050
    const q = newest(c.model!.sessions.get('aaaa1111bbbb')!)!;
    expect(q.base).toBe(5000);
    expect(q.comp).toBe(2000);
    expect(c.model!.sessions.get('aaaa1111bbbb')!.gpu).toBe(5000);
  });

  it('decode grows the arc with the generated tokens; the request ends with its tokens idle', () => {
    const c = new KvLiveController(quiet, 10);
    c.ingest(smallLive({ now: 1000 }), wall(1000));
    const ev = computedOnly('a', 'aaaa1111bbbb', 1011, 2000, { first_token: 1013, ended: 1023, completion_tokens: 500 });
    c.ingest(smallLive({ now: 1030, events: [ev] }), wall(1030));
    c.tick(wall(1028)); // playhead 1018: 5 s into a 10 s decode of 500 tokens
    const s = c.model!.sessions.get('aaaa1111bbbb')!;
    expect(s.gpu).toBeCloseTo(2250, -1);
    expect(newest(s)!.gen).toBeCloseTo(250, -1);
    c.tick(wall(1040));
    expect(s.reqs.size).toBe(0);
    expect(s.gpu).toBe(2500);
    expect(s.ctx).toBe(2500);
  });

  it('gpu_used_tokens belongs to the running requests: an idle session is not shrunk by it, a running request takes all of it, nothing running leaves an unowned arc', () => {
    const c = new KvLiveController(quiet, 10);
    c.ingest(smallLive({ now: 1000 }), wall(1000));
    c.ingest(smallLive({ now: 1020, events: [computedOnly('a', 'aaaa1111bbbb', 1011, 5000)] }), wall(1020));
    c.tick(wall(1040));
    expect(c.model!.sessions.get('aaaa1111bbbb')!.gpu).toBe(5000);
    c.ingest(smallLive({ now: 1050, tiers: { ...smallLive().tiers, gpu_used_tokens: 0 } }), wall(1050));
    c.tick(wall(1070));
    expect(c.model!.sessions.get('aaaa1111bbbb')!.gpu).toBe(5000); // idle, and the engine counts none of it
    expect(c.model!.unowned).toBe(0);
    c.ingest(smallLive({ now: 1080, tiers: { ...smallLive().tiers, gpu_used_tokens: 8000 }, running: [{ request_id: 'z', session: 'zzzz1111yyyy', key: 'x', token_id: 't', phase: 'decode', prompt_tokens: 100, started: 1075 }] }), wall(1080));
    c.tick(wall(1090));
    expect(c.model!.sessions.get('zzzz1111yyyy')!.gpu).toBeGreaterThan(7900); // the running request owns all of it (plus a little for tokens generated since)
    expect(c.model!.sessions.get('zzzz1111yyyy')!.gpu).toBeLessThan(8700);
    expect(c.model!.unowned).toBe(0);
    expect(c.model!.sessions.get('aaaa1111bbbb')!.gpu).toBe(5000);
  });

  it('sessions of the same key get different colours, stable for the page life', () => {
    const c = new KvLiveController(quiet, 10);
    c.ingest(smallLive({ now: 1000 }), wall(1000));
    c.ingest(smallLive({ now: 1020, events: [computedOnly('a', 'aaaa1111bbbb', 1011, 500), computedOnly('b', 'bbbb1111cccc', 1012, 500)] }), wall(1020));
    c.tick(wall(1040));
    const [a, b] = [c.model!.sessions.get('aaaa1111bbbb')!, c.model!.sessions.get('bbbb1111cccc')!];
    expect(a.key).toBe(b.key);
    expect(a.color).not.toBe(b.color);
    expect(c.palette.colorOf('aaaa1111bbbb')).toBe(a.color);
  });
});

describe('moves from real requests', () => {
  const setup = (hooks: Hooks) => {
    const c = new KvLiveController(hooks, 10);
    c.ingest(smallLive({ now: 1000, capacity: { ...SMALL, ram_bytes: 10_000 * 85_000, disk_bytes: 50_000 * 85_000 } }), wall(1000));
    return c;
  };
  const cap = { ...SMALL, ram_bytes: 10_000 * 85_000, disk_bytes: 50_000 * 85_000 };
  const tiers = (ram: number, disk: number) => ({ gpu_used_tokens: 0, ram: { used: ram * 85_000, dead: 0 }, disk: { used: disk * 85_000, dead: 0 }, by_key: [] });

  it('request end: the part of the session the store lacks is saved GPU -> RAM (a copy: the GPU keeps it)', () => {
    const c = setup(moving);
    c.ingest(smallLive({ now: 1020, capacity: cap, tiers: tiers(3200, 0), events: [computedOnly('a', 'aaaa1111bbbb', 1011, 3000, { completion_tokens: 200 })] }), wall(1020));
    c.tick(wall(1030));
    const m = c.model!, s = m.sessions.get('aaaa1111bbbb')!;
    expect(s.ram).toBe(3200);
    expect(s.gpu).toBe(3200);
    const mv = m.queue.waiting[0] ?? m.queue.active!;
    expect([mv.from, mv.to, mv.move, mv.tokens]).toEqual(['gpu', 'ram', false, 3200]);
    // the destination is not drawn until the piece lands
    expect(m.size('ram', s)).toBe(0);
    expect(m.size('gpu', s)).toBe(3200);
  });

  it('store off: nothing is saved', () => {
    const c = new KvLiveController(moving, 10);
    c.ingest(smallLive({ now: 1000, capacity: { ...SMALL, ram_bytes: 0, disk_bytes: 0, store: 'off' } }), wall(1000));
    c.ingest(smallLive({ now: 1020, capacity: { ...SMALL, ram_bytes: 0, disk_bytes: 0, store: 'off' }, events: [computedOnly('a', 'aaaa1111bbbb', 1011, 3000)] }), wall(1020));
    c.tick(wall(1040));
    expect(c.model!.queue.length).toBe(0);
    expect(c.model!.tiersOn()).toEqual(['gpu']);
  });

  it('a request served from RAM and disk loads them as copies; the sources keep their part', () => {
    const c = setup(moving);
    // the session is stored: 2,000 in RAM and 1,500 on disk (and 3,500 on the GPU, idle, then evicted by the test below)
    c.ingest(smallLive({ now: 1020, capacity: cap, tiers: tiers(2000, 1500), events: [computedOnly('a', 'aaaa1111bbbb', 1011, 3500)] }), wall(1020));
    c.tick(wall(1040));
    const m = c.model!, s = m.sessions.get('aaaa1111bbbb')!;
    s.gpu = 0; s.ram = 2000; s.disk = 1500; // the GPU copy is gone: it is evicted
    m.queue.waiting = []; m.queue.active = null; m.queue.ledger.clear();
    const ev = event({ request_id: 'b', session: 'aaaa1111bbbb', started: 1050, first_token: 1054, ended: 1060, prompt_tokens: 4000, served: { gpu: 0, ram: 2000, disk: 1500, computed: 500 }, completion_tokens: 0 });
    c.ingest(smallLive({ now: 1065, capacity: cap, tiers: tiers(2000, 1500), events: [ev] }), wall(1065));
    c.tick(wall(1060)); // playhead 1050
    const moves = [...m.queue.waiting, ...(m.queue.active ? [m.queue.active] : [])];
    expect(moves.map((x) => [x.from, x.to, x.move, x.tokens])).toEqual([['ram', 'gpu', false, 2000], ['disk', 'gpu', false, 1500]]);
    expect(s.ram).toBe(2000);
    expect(s.disk).toBe(1500);
    // in the model the GPU holds the loads at once, but the ring draws none of it until the pieces land
    expect(s.gpu).toBe(3500);
    expect(m.size('gpu', s)).toBe(0);
    expect(newest(s)!.comp).toBe(500);
  });

  it('reduced motion or a hidden tab: no pieces are queued, changes are instant', () => {
    const c = setup(quiet);
    c.ingest(smallLive({ now: 1020, capacity: cap, tiers: tiers(3000, 0), events: [computedOnly('a', 'aaaa1111bbbb', 1011, 3000)] }), wall(1020));
    c.tick(wall(1040));
    const m = c.model!, s = m.sessions.get('aaaa1111bbbb')!;
    expect(m.queue.length).toBe(0);
    expect(s.ram).toBe(3000);
    expect(m.size('ram', s)).toBe(3000);
  });
});

describe('store bytes per token', () => {
  it('uses the measured store figure for RAM and disk token sizes; an older backend falls back to the engine figure, marked estimated', () => {
    const base = { ...CAPACITY, ram_bytes: 4e9, disk_bytes: 40e9, bytes_per_token: 100_000 };
    const old = buildCfg(base);
    expect(old.storeEstimated).toBe(true);
    expect(old.ramCap).toBe(40_000);
    const measured = buildCfg({ ...base, store_bytes_per_token: 40_000 });
    expect(measured.storeEstimated).toBe(false);
    expect(measured.ramCap).toBe(100_000);
    expect(measured.diskCap).toBe(1_000_000);
    expect(measured.gpuCap).toBe(old.gpuCap); // the GPU pool keeps its own figure
  });
});

describe('fmtK', () => {
  it('thousands as k, millions as M with three significant digits', async () => {
    const { fmtK, gibNum } = await import('@/lib/kv-live/scale');
    expect(fmtK(999)).toBe('999');
    expect(fmtK(1500)).toBe('1.5k');
    expect(fmtK(15_400)).toBe('15k');
    expect(fmtK(315_645)).toBe('316k');
    expect(fmtK(999_999)).toBe('1.00M');
    expect(fmtK(1_882_000)).toBe('1.88M');
    expect(fmtK(12_400_000)).toBe('12.4M');
    expect(fmtK(124_000_000)).toBe('124M');
    expect(gibNum(15.4 * 1024 ** 3)).toBe('15.4');
    expect(gibNum(24 * 1024 ** 3)).toBe('24');
    expect(gibNum(233 * 1024 ** 3)).toBe('233');
  });
});

describe('a remembered snapshot, then the first live poll', () => {
  it('the snapshot is a static picture; the live poll replaces it without replaying events or doubling the feed', () => {
    const c = new KvLiveController(quiet, 3);
    const old = smallLive({ now: 1000, events: [computedOnly('a', 'aaaa1111bbbb', 900, 5000)] });
    c.paintCached(old, wall(5000));
    expect(c.stale).toBe(true);
    expect(c.cursor).toBeNull(); // the live call is a first call
    expect(c.model!.sessions.get('aaaa1111bbbb')).toBeDefined();
    expect(c.timeline.takeDue(1e9)).toEqual([]); // nothing queued to replay
    const live1 = smallLive({ now: 1200, events: [computedOnly('a', 'aaaa1111bbbb', 900, 5000), computedOnly('b', 'bbbb1111cccc', 1100, 800)] });
    c.ingest(live1, wall(1200));
    expect(c.stale).toBe(false);
    expect(c.model!.feed.map((f) => f.id).sort()).toEqual(['a', 'b']); // each request once
    expect(c.model!.stats.reqs).toBe(2);
    expect(c.timeline.takeDue(1e9).filter((x) => x.kind === 'start' || x.kind === 'end')).toEqual([]); // finished events are history, not replays
  });
});

describe('the first picture: idle sessions probably still in VRAM', () => {
  const rec = (session: string, key: string, ended: number, context: number) => ({
    session, key, token_id: 'tk-' + key, ended, context, prompt_tokens: context - 100, completion_tokens: 100,
    served: { gpu: context - 100, ram: 0, disk: 0, computed: 0 }, served_known: true,
  });
  const first = (over: Parameters<typeof smallLive>[0] = {}) => {
    const c = new KvLiveController(quiet, 3);
    c.ingest(smallLive({ now: 1000, capacity: { ...SMALL, gpu_kv_tokens: 315_645 }, ...over }), wall(1000));
    return c;
  };
  const sess = (c: KvLiveController, id: string) => c.model!.sessions.get(id)!;

  it('seeds idle arcs, newest kept, oldest evicted when they do not fit beside the running tokens', () => {
    const c = first({
      tiers: { gpu_used_tokens: 8_400, ram: { used: 0, dead: 0 }, disk: { used: 0, dead: 0 }, by_key: [] },
      recent: [rec('newest0000aa', 'buzz', 990, 120_000), rec('middle0000bb', 'agentb', 900, 150_000), rec('oldest0000cc', 'vw', 800, 100_000)],
    });
    expect(sess(c, 'newest0000aa').gpu).toBe(120_000);
    expect(sess(c, 'middle0000bb').gpu).toBe(150_000);
    expect(sess(c, 'oldest0000cc')?.gpu ?? 0).toBe(0); // 8.4k + 270k + 100k > 316k: the oldest is evicted
    expect(sess(c, 'newest0000aa').seeded).toBe(true);
    const arcs = c.model!.layout('gpu').map((a) => a.sid).filter((id) => !id.startsWith('unowned'));
    expect(arcs).toEqual(['middle0000bb', 'newest0000aa']); // LRU order, newest last
    expect(c.model!.describe(sess(c, 'newest0000aa'), 'gpu').state).toBe('idle in VRAM (estimated from its last request)');
  });

  it('sessions that ended before the engine started are not on the ring', () => {
    const c = first({ recent: [rec('before00aaaa', 'buzz', 500, 30_000), rec('after000bbbb', 'buzz', 950, 30_000)], engine_started: 900 });
    expect(sess(c, 'before00aaaa')?.gpu ?? 0).toBe(0);
    expect(sess(c, 'after000bbbb').gpu).toBe(30_000);
  });

  it('a later request corrects it: a cold outcome removes the arc, a VRAM hit confirms it', () => {
    const c = first({ recent: [rec('hit000000aaa', 'buzz', 990, 30_000), rec('cold00000bbb', 'agentb', 990, 30_000)] });
    expect(sess(c, 'hit000000aaa').seeded).toBe(true);
    const hit = computedOnly('h', 'hit000000aaa', 1001, 31_000, { served: { gpu: 30_000, ram: 0, disk: 0, computed: 1_000 }, ended: 1004 });
    const cold = computedOnly('k', 'cold00000bbb', 1001, 31_000, { ended: 1004 });
    c.ingest(smallLive({ now: 1010, capacity: { ...SMALL, gpu_kv_tokens: 315_645 }, events: [hit, cold] }), wall(1010));
    c.tick(wall(1006));
    expect(sess(c, 'hit000000aaa').seeded).toBe(false);
    expect(sess(c, 'hit000000aaa').gpu).toBeGreaterThanOrEqual(30_000);
    expect(sess(c, 'cold00000bbb').gpu).toBeLessThan(30_000); // it had nothing on the GPU: truth wins
  });

  it('"earlier <key>" chips go once sessions of that key are known', () => {
    const c = first({
      recent: [rec('known0000aaa', 'buzz', 990, 10_000)],
      tiers: { gpu_used_tokens: 0, ram: { used: 8 * 1024 ** 3, dead: 0 }, disk: { used: 0, dead: 0 }, by_key: [{ token_id: 'tk-buzz', name: 'buzz', ram: 8 * 1024 ** 3, disk: 0 }] },
    });
    expect(c.model!.chips().some((s) => s.pseudo)).toBe(false);
    expect(c.model!.chips().some((s) => s.id === 'known0000aaa')).toBe(true);
  });
});

// ---------------------------------------------------------------------------------------------
// Replay of a real pattern: one key's session sends 16 requests in a row, each a VRAM hit of the previous one, while another
// session decodes long requests; the poll answers carry gpu_used_tokens (running tokens only) and growing per-key store totals.

describe('replay: a session that keeps hitting VRAM keeps its idle arc when it stops', () => {
  const BUZZ = 'fe394d025e98aaaa', AGENTB = 'a0a0a0a0b1b1b1b1';
  const GIB_ = 1024 ** 3;
  const CAP = { ...CAPACITY, gpu_kv_tokens: 315_645, gpu_kv_bytes: 25 * GIB_, bytes_per_token: (25 * GIB_) / 315_645 };
  const bpt = (25 * GIB_) / 315_645;

  // buzz: request i starts at 1000 + 15 i, prompt 29k..54k, a VRAM hit of the whole previous context; agentb: two long decodes
  const buzz = Array.from({ length: 16 }, (_, i) => {
    const started = 1000 + 15 * i, prompt = 29_000 + i * 1_700, prev = i ? 29_000 + (i - 1) * 1_700 + 300 : 0;
    return event({
      request_id: `b${String(i).padStart(2, '0')}0000000`, session: BUZZ, key: 'buzz-devops-local', token_id: 'tk-buzz', started,
      first_token: started + 1.2, ended: started + 9, prompt_tokens: prompt, completion_tokens: 300,
      served: { gpu: Math.min(prev, prompt), ram: 0, disk: 0, computed: prompt - Math.min(prev, prompt) },
    });
  });
  const agentb = [
    event({ request_id: 'o0' + '0'.repeat(9), session: AGENTB, key: 'agentb', token_id: 'tk-agentb', started: 990, first_token: 996, ended: 1130, prompt_tokens: 20_000,
      completion_tokens: 6_000, served: { gpu: 0, ram: 0, disk: 0, computed: 20_000 } }),
    event({ request_id: 'o1' + '0'.repeat(9), session: AGENTB, key: 'agentb', token_id: 'tk-agentb', started: 1140, first_token: 1146, ended: 1300, prompt_tokens: 27_000,
      completion_tokens: 7_000, served: { gpu: 26_000, ram: 0, disk: 0, computed: 1_000 } }),
  ];
  // five other sessions that finished before: their 45k each is still cached idle, so the pool is nearly full
  const others = Array.from({ length: 5 }, (_, i) => event({
    request_id: `x${i}` + '0'.repeat(9), session: `cccc000${i}dddd0000`, key: 'team-agents', token_id: 'tk-team', started: 900 + i * 10, first_token: 905 + i * 10,
    ended: 920 + i * 10, prompt_tokens: 44_700, completion_tokens: 300, served: { gpu: 0, ram: 0, disk: 0, computed: 44_700 },
  }));
  const all = [...others, ...buzz, ...agentb];

  const answer = (now: number, since: number) => {
    const running = all.filter((e) => e.started <= now && e.ended > now).map((e) => ({
      request_id: e.request_id, session: e.session, key: e.key, token_id: e.token_id, started: e.started, prompt_tokens: e.prompt_tokens,
      phase: now < (e.first_token ?? e.ended) ? 'prefill' : 'decode',
    }));
    // what the engine counts: the running requests' blocks in pool units (hybrid model: ~3.8x the prompt in prefill, ~0.44x decoding)
    const used = Math.round(running.reduce((a, r) => a + r.prompt_tokens * (r.phase === 'prefill' ? 3.8 : 0.44), 0));
    const ctxOf = (sess: string) => Math.max(0, ...all.filter((e) => e.session === sess && e.ended <= now).map((e) => e.prompt_tokens + (e.completion_tokens ?? 0)));
    const ram = (sess: string) => Math.round(ctxOf(sess) * bpt * 0.6), disk = (sess: string) => Math.round(ctxOf(sess) * bpt * 0.4);
    return live({
      now, cursor: `${now}:1`, capacity: CAP, running,
      events: all.filter((e) => e.ended <= now && e.ended > since),
      tiers: {
        gpu_used_tokens: used,
        ram: { used: ram(BUZZ) + ram(AGENTB), dead: 0 }, disk: { used: disk(BUZZ) + disk(AGENTB), dead: 0 },
        by_key: [
          { token_id: 'tk-buzz', name: 'buzz-devops-local', ram: ram(BUZZ), disk: disk(BUZZ) },
          { token_id: 'tk-agentb', name: 'agentb', ram: ram(AGENTB), disk: disk(AGENTB) },
        ],
      },
    });
  };

  it('the buzz session is still an idle GPU arc of about its last context after its last request ends', () => {
    const c = new KvLiveController(quiet, 3);
    let since = 0;
    for (let now = 990; now <= 1330; now += 2) {
      c.ingest(answer(now, since), wall(now));
      since = now;
      for (let ms = 0; ms < 2000; ms += 250) c.tick(wall(now) + ms);
      const b = c.model!.sessions.get(BUZZ);
      const ended = buzz.filter((e) => e.ended <= now - 4).length; // played back (delay 3 s)
      if (now >= 1160 && b && !b.reqs.size) expect(b.gpu, `gpu of buzz at ${now}`).toBeGreaterThan(18_000); // about its decode size (0.44 x ~45k)
    }
    const last = buzz[15];
    expect(c.model!.sessions.get(BUZZ)!.gpu).toBeGreaterThan(18_000);
    expect(c.model!.layout('gpu').some((a) => a.sid === BUZZ)).toBe(true);
    expect(c.model!.unowned).toBe(0);
  });
});

describe('replay: two requests of one session, the second a VRAM hit; the arc stays after they end', () => {
  const S = 'bf0123456789abcd', O = 'a0a0a0a0b1b1b1b1', G = 1024 ** 3;
  const CAP = { ...CAPACITY, gpu_kv_tokens: 315_645, gpu_kv_bytes: 25 * G, bytes_per_token: (25 * G) / 315_645 };
  const mk = (known: boolean) => {
    const r1 = event({ request_id: 'q1' + '0'.repeat(9), session: S, key: 'bench-flash-next', token_id: 'tk-bench', started: 1000, first_token: 1013.1, ended: 1014.5,
      prompt_tokens: 44_020, completion_tokens: 200, served: { gpu: 0, ram: 0, disk: 0, computed: 44_020 }, served_known: known });
    const r2 = event({ request_id: 'q2' + '0'.repeat(9), session: S, key: 'bench-flash-next', token_id: 'tk-bench', started: 1040, first_token: 1041.6, ended: 1043,
      prompt_tokens: 44_045, completion_tokens: 200, served: { gpu: 43_968, ram: 0, disk: 0, computed: 77 }, served_known: known });
    // AgentB decoding small prompts alongside
    const o = [0, 1, 2, 3].map((i) => event({ request_id: `o${i}` + '0'.repeat(9), session: O, key: 'agentb', token_id: 'tk-agentb', started: 1005 + i * 20, first_token: 1006 + i * 20,
      ended: 1020 + i * 20, prompt_tokens: 2_000 + i * 100, completion_tokens: 600, served: { gpu: i ? 2_000 : 0, ram: 0, disk: 0, computed: 100 }, served_known: known }));
    // five other sessions whose 45k each is cached idle: the pool is nearly full when the first request arrives
    const x = Array.from({ length: 5 }, (_, i) => event({ request_id: `x${i}` + '0'.repeat(9), session: `cccc000${i}dddd0000`, key: 'team-agents', token_id: 'tk-team', started: 900 + i * 10,
      first_token: 905 + i * 10, ended: 920 + i * 10, prompt_tokens: 44_700, completion_tokens: 300, served: { gpu: 0, ram: 0, disk: 0, computed: 44_700 }, served_known: known }));
    return [...x, r1, r2, ...o];
  };
  for (const [known, lag, wobble] of [[true, 0, false], [false, 0, false], [true, 3, false], [false, 3, false], [true, 0, true]] as const) {
    it(`served split ${known ? 'recorded' : 'NULL (unknown)'}${lag ? `, history row written ${lag} s after the request leaves the engine` : ''}${wobble ? ', store bytes per token moving every poll' : ''}: the session keeps an idle GPU arc (its ~19.6k decode size) after its last request`, () => {
      const all = mk(known), c = new KvLiveController(quiet, 3);
      let since = 0;
      for (let now = 990; now <= 1130; now += 2) {
        const running = all.filter((e) => e.started <= now && e.ended > now).map((e) => ({
          request_id: e.request_id, session: e.session, key: e.key, token_id: e.token_id, started: e.started, prompt_tokens: e.prompt_tokens,
          phase: now < (e.first_token ?? e.ended) ? 'prefill' : 'decode',
        }));
        const used = Math.round(running.reduce((a, r) => a + r.prompt_tokens * (r.phase === 'prefill' ? 3.8 : 0.44), 0)); // pool units, running requests only
        c.ingest(live({ now, cursor: `${now}:1`, capacity: wobble ? { ...CAP, store_bytes_per_token: 40_000 + (now % 7) * 100 } : CAP, running, events: all.filter((e) => e.ended + lag <= now && e.ended + lag > since),
          tiers: { gpu_used_tokens: used, ram: { used: 0, dead: 0 }, disk: { used: 0, dead: 0 }, by_key: [] } }), wall(now));
        since = now;
        for (let ms = 0; ms < 2000; ms += 250) c.tick(wall(now) + ms);
        const s = c.model!.sessions.get(S);
        if (now >= 1050 && s && !s.reqs.size) expect(s.gpu, `gpu at ${now}`).toBeGreaterThan(15_000); // about its decode size, 0.44 x 44k
      }
      expect(c.model!.layout('gpu').some((a) => a.sid === S)).toBe(true);
    });
  }
});

describe('replay: the prod sequence of one 44.6k request (hybrid model, pool units)', () => {
  const G = 1024 ** 3, CAP = { ...CAPACITY, gpu_kv_tokens: 315_645, gpu_kv_bytes: 25 * G, bytes_per_token: (25 * G) / 315_645 };
  const REQ = event({ request_id: 'bn' + '0'.repeat(10), session: 'bf0123456789abcd', key: 'bench-flash-next', token_id: 'tk-bench', started: 1000, first_token: 1013,
    ended: 1020, prompt_tokens: 44_600, completion_tokens: 200, served: { gpu: 0, ram: 0, disk: 0, computed: 44_600 } });

  it('nothing running 0, prefill climbing 164k to 176k, decode 19.6k, then 0: the arc swells, shrinks to its decode size and stays idle; never an unowned arc while it runs', () => {
    const c = new KvLiveController(quiet, 3, 0.44);
    const trace: string[] = [];
    for (let now = 990; now <= 1050; now += 2) {
      const running = now >= 1000 && now < 1020
        ? [{ request_id: REQ.request_id, session: REQ.session, key: REQ.key, token_id: REQ.token_id, started: 1000, prompt_tokens: 44_600, phase: now < 1013 ? 'prefill' : 'decode' }]
        : [];
      const used = now < 1000 || now >= 1020 ? 0 : now < 1013 ? 164_000 + Math.round(((now - 1000) / 13) * 12_000) : 19_600;
      c.ingest(live({ now, cursor: `${now}:1`, capacity: CAP, running, events: now >= 1020 && now < 1022 ? [REQ] : [],
        tiers: { gpu_used_tokens: used, ram: { used: 0, dead: 0 }, disk: { used: 0, dead: 0 }, by_key: [] } }), wall(now));
      for (let ms = 0; ms < 2000; ms += 250) c.tick(wall(now) + ms);
      const s = c.model!.sessions.get(REQ.session);
      const gpu = s ? Math.round(s.gpu) : 0;
      trace.push(`${now}:${gpu}`);
      if (running.length) expect(c.model!.unowned, `unowned at ${now}`).toBe(0);
    }
    const at = (t: number) => Number(trace.find((x) => x.startsWith(`${t}:`))!.split(':')[1]);
    expect(at(1008)).toBeGreaterThan(150_000); // swelled during prefill
    expect(at(1018)).toBeGreaterThan(15_000);
    expect(at(1018)).toBeLessThan(25_000); // shrank to its decode size
    expect(at(1050)).toBeGreaterThan(15_000); // idle on the ring afterwards
    expect(at(1050)).toBeLessThan(25_000);
    expect(c.model!.unowned).toBe(0);
    expect(c.model!.layout('gpu').some((a) => a.sid === REQ.session)).toBe(true);
  });
});

describe('first call on a quiet server: the backfill', () => {
  const bf = (id: string, ended: number, extra: Partial<ReturnType<typeof event>> = {}) => ({
    ...event({ request_id: id, session: 'aaaa1111bbbb', started: ended - 9, first_token: ended - 5, ended, prompt_tokens: 10_000, completion_tokens: 100,
      served: { gpu: 6_000, ram: 2_000, disk: 0, computed: 2_000 }, ...extra }),
    backfill: true,
  });

  it('shows the requests in the feed (newest first, flagged) and in the source mix, without playing them on the wheel', () => {
    const c = new KvLiveController(quiet, 3);
    c.ingest(smallLive({ now: 5000, events: [], backfill: [bf('b1', 3000), bf('b2', 3900)] }), wall(5000));
    const m = c.model!;
    expect(m.feed.map((f) => f.id)).toEqual(['b2', 'b1']);
    expect(m.feed.every((f) => f.backfill === true)).toBe(true);
    expect(m.stats.reqs).toBe(2);
    expect([m.stats.gpu, m.stats.ram, m.stats.comp]).toEqual([12_000, 4_000, 4_000]); // 60 % VRAM, 20 % RAM, 20 % computed
    expect(c.backfilled).toBe(true);
    // nothing to play: no actions queued, no pieces in flight, no running request
    expect(c.timeline.takeDue(1e9)).toEqual([]);
    expect(m.queue.length).toBe(0);
    expect(m.running()).toBe(0);
  });

  it('an empty backfill is known (no requests in the last 24 h); an older backend sends none and the card keeps its old wording', () => {
    const a = new KvLiveController(quiet, 3);
    a.ingest(smallLive({ now: 5000, events: [], backfill: [] }), wall(5000));
    expect(a.backfilled).toBe(true);
    expect(a.model!.feed).toEqual([]);
    const b = new KvLiveController(quiet, 3);
    b.ingest(smallLive({ now: 5000, events: [] }), wall(5000));
    expect(b.backfilled).toBe(false);
  });

  it('replacing a remembered snapshot does not double the backfill', () => {
    const c = new KvLiveController(quiet, 3);
    const resp = smallLive({ now: 5000, events: [], backfill: [bf('b1', 3000)] });
    c.paintCached(resp, wall(5000));
    c.ingest({ ...resp, now: 5010 }, wall(5010));
    expect(c.model!.feed.map((f) => f.id)).toEqual(['b1']);
    expect(c.model!.stats.reqs).toBe(1);
  });
});

describe('replay: a decoding request keeps its arc while another one prefills', () => {
  const G = 1024 ** 3, CAP = { ...CAPACITY, gpu_kv_tokens: 315_645, gpu_kv_bytes: 25 * G, bytes_per_token: (25 * G) / 315_645 };
  const A = 'aaaa00000000aaaa', B = 'bbbb00000000bbbb';
  const evA = event({ request_id: 'ra' + '0'.repeat(10), session: A, key: 'agentb', token_id: 'tk-agentb', started: 1000, first_token: 1005, ended: 1200, prompt_tokens: 44_600, completion_tokens: 6_000, served: { gpu: 0, ram: 0, disk: 0, computed: 44_600 } });
  const evB = event({ request_id: 'rb' + '0'.repeat(10), session: B, key: 'bench', token_id: 'tk-bench', started: 1060, first_token: 1073, ended: 1090, prompt_tokens: 44_000, completion_tokens: 300, served: { gpu: 0, ram: 0, disk: 0, computed: 44_000 } });

  it('A decoding at 19.6k, B starts a 44k prefill (gpu_used 19.6k, 195k, 39k): A keeps its size and its start angle, B swells then shrinks', () => {
    const c = new KvLiveController(quiet, 3, 0.44);
    const sizeA: number[] = [], startA: number[] = [], sizeB: number[] = [];
    for (let now = 1010; now <= 1130; now += 2) {
      const running = [evA, evB].filter((e) => e.started <= now && e.ended > now).map((e) => ({
        request_id: e.request_id, session: e.session, key: e.key, token_id: e.token_id, started: e.started, prompt_tokens: e.prompt_tokens,
        phase: now < (e.first_token ?? e.ended) ? 'prefill' : 'decode',
      }));
      const bPre = now >= 1060 && now < 1073, bDec = now >= 1073 && now < 1090;
      const used = bPre ? 19_600 + Math.round(((now - 1060) / 13) * 175_000) : bDec ? 39_000 : 19_600;
      c.ingest(live({ now, cursor: `${now}:1`, capacity: CAP, running, events: [],
        tiers: { gpu_used_tokens: used, ram: { used: 0, dead: 0 }, disk: { used: 0, dead: 0 }, by_key: [] } }), wall(now));
      for (let ms = 0; ms < 2000; ms += 250) c.tick(wall(now) + ms);
      const m = c.model!, a = m.sessions.get(A), b = m.sessions.get(B);
      if (now >= 1020 && a) { sizeA.push(a.gpu); const arc = m.layout('gpu').find((x) => x.sid === A); if (arc) startA.push(arc.a0); if (process.env.DBG) console.log(now, JSON.stringify(m.layout('gpu').map((x) => [x.sid.slice(0, 4), +x.a0.toFixed(3), +x.a1.toFixed(3), +x.e1.toFixed(3)]))); }
      if (b && now >= 1060 && now <= 1090) sizeB.push(b.gpu);
    }
    const base = sizeA[0];
    for (const v of sizeA) expect(Math.abs(v - base), 'A size').toBeLessThanOrEqual(Math.max(256, 0.01 * base) + 2600); // + the tokens it generated meanwhile (about 22 pool tokens a second, 120 s)
    for (const v of startA) expect(Math.abs(v - startA[0]), 'A start angle').toBeLessThan(1e-9);
    expect(Math.max(...sizeB)).toBeGreaterThan(150_000); // B's prefill swell is B's alone
    expect(sizeB[sizeB.length - 1]).toBeLessThan(45_000); // and it shrank to its decode size
  });
});
