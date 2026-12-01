// The placement model behind the KV Cache Store wheel, driven by real request events.
//
// Three tiers, each a full circle: the GPU KV pool (outer ring), the store's RAM (middle ring)
// and the store's disk (centre pie). Every session holds some tokens in each. How vLLM keeps its
// KV cache, which this models:
//  - The GPU KV cache is ONE pool shared by every running request. When a request ends its blocks
//    stay in the pool, idle but cached, and are evicted only when new requests need room, least
//    recently used first.
//  - tiers.gpu_used_tokens counts only the blocks of RUNNING requests, in POOL units (not prompt tokens: a hybrid
//    model's window groups hold ~3.8x a prompt during its prefill and ~0.44x while it decodes). Running requests own
//    all of it; idle sessions are sized in the same units from what they held while decoding (or a learned ratio).
//
// What is exact: the RAM and disk totals per key (corrected on every snapshot) and, per request,
// how many prompt tokens came from the GPU, the RAM tier, the disk tier or were computed.
// What is estimated: which session owns which tokens.
//
// Tokens moving between tiers are physical pieces (see moves.ts). The model changes at once;
// the ledger keeps the drawn size honest until the piece has taken off and landed.

import { MoveQueue, TAU, TIERS, landingAngle, type Move, type MoveHost, type Tier } from "./moves";
import { Display, Placer, UNOWNED_SID, alignTargets, arcsOf, riskMap, type Arc, type Entry } from "./wheel-math";
import { bytesToTokens, firstTokenOf, keyLabel, phaseOf, shortSession, type Palette } from "./scale";
import type { KvLive, KvLiveCounters, KvLiveEvent, KvLiveRecent, KvLiveRunning } from "./types";

export type { Tier } from "./moves";

export interface WheelCfg {
  gpuCap: number;
  ramCap: number;
  diskCap: number;
  /** Bytes per KV token, as read from the engine or the fallback. */
  bpt: number;
  /** true: bytes per token was not reported; RAM and disk token sizes are estimated. */
  bptEstimated: boolean;
  /** Bytes per token in the store (RAM and disk): measured by the daemon, else the engine's figure. */
  storeBpt?: number;
  /** true: the store figure was not measured (the engine's is used), so RAM and disk token sizes are estimated. */
  storeEstimated?: boolean;
  gpus: number;
  slots: number;
  /** false: the engine did not report max_running. */
  slotsKnown: boolean;
  /** true: the GPU pool size was not reported in tokens and is estimated. */
  gpuEstimated: boolean;
  storeOn: boolean;
  /** Pool tokens one prompt token takes while decoding (a hybrid model keeps only its windows: about 0.44); the start of the learned ratio. Default 1. */
  poolRatio?: number;
}

/** A request being shown running. */
export interface Req {
  id: string;
  t0: number;
  /** Seconds from start to first token (the prefill). */
  ttft: number;
  /** Tokens on the GPU when prefill starts: the cached part plus the loads (copies) on their way. */
  base: number;
  /** Tokens still to compute. */
  comp: number;
  total: number;
  /** Tokens generated so far. */
  gen: number;
  prefilled: number;
  phase: "prefill" | "decode";
  /** Final completion size and decode end (server seconds), known once the request's event is. */
  out: number | null;
  end: number | null;
  /** Pace is a guess until the request's event is known. */
  est: boolean;
  /** The request's share of the engine's gpu_used figure (pool tokens), from the latest poll; undefined until one has arrived. */
  pool?: number;
  /** Decode: the pool size it held when it entered decode (measured once, then stable) and its generated count at that moment. */
  hold?: number;
  genAt?: number;
}

export interface Sess {
  id: string;
  label: string;
  key: string;
  keyId: string;
  color: string;
  /** Known context size in tokens. */
  ctx: number;
  turn: number;
  gpu: number;
  ram: number;
  disk: number;
  lastUsed: number;
  reqs: Map<string, Req>;
  pseudo: boolean;
  /** true: its GPU part is a guess from its last request (idle in VRAM, estimated), not yet confirmed by a request here. */
  seeded?: boolean;
  /** Recent completion size (tokens), the decode allowance of its next request while max_tokens is unknown. */
  outEst?: number;
  /** Its size in the pool while it last decoded (pool tokens): what it keeps when it goes idle. */
  lastDecode?: number;
}

export interface FeedItem {
  id: string;
  t: number;
  label: string;
  color: string;
  key: string;
  turn: number;
  prompt: number;
  gpu: number;
  ram: number;
  disk: number;
  computed: number;
  ttft: number;
  known: boolean;
  /** From before the page opened: shown with its age, never replayed. */
  backfill?: boolean;
}

export interface Stats {
  gpu: number;
  ram: number;
  ssd: number;
  comp: number;
  ttft: number[];
  reqs: number;
  gpuEvicted: number;
  dropped: number;
  base: KvLiveCounters | null;
  cur: KvLiveCounters | null;
}

export function newStats(): Stats {
  return { gpu: 0, ram: 0, ssd: 0, comp: 0, ttft: [], reqs: 0, gpuEvicted: 0, dropped: 0, base: null, cur: null };
}

export interface Hooks {
  changed(): void;
  /** false under prefers-reduced-motion or in a hidden tab: no moves, no sparks, instant changes. */
  animate(): boolean;
}

/** A small mark that flies out of a ring and fades (a dropped part). */
export interface Particle {
  sid: string;
  from: Tier;
  color: string;
  tokens: number;
}

export const MOVE_COLORS = { comp: "#f2a516", save: "#a78bfa", spill: "#2dd4bf", load: "#3bb273", drop: "#e06c5a" } as const;

export const FEED_MAX = 40;
/** Hard bounds of what a long run keeps: first-token times for the median, pending drop marks, sessions on the wheel. */
export const TTFT_MAX = 500;
export const PARTICLES_MAX = 64;
export const SESSIONS_MAX = 400;

/** Record a first-token time, keeping only the newest TTFT_MAX. */
export function pushTtft(st: Stats, v: number): void {
  st.ttft.push(v);
  if (st.ttft.length > TTFT_MAX + 100) st.ttft.splice(0, st.ttft.length - TTFT_MAX);
}
/** Prefill and decode speeds measured on d5; used only while a request's real timing is not known yet. */
export const PREFILL_TPS = 3700;
export const DECODE_TPS = 50;
/** The decode allowance of a request whose completion size is unknown: the session's recent completions, kept within these. */
export const OUT_DEFAULT = 400;
export const OUT_MIN = 100;
export const OUT_MAX = 4000;
/** Eviction frees this much more than asked, so one request does not nibble at the pool. */
const SLACK = 1024;

/** A size only follows its target past a deadband (256 tokens or 1%): small drifts must not make an arc wobble. */
export function settleSize(cur: number, target: number): number {
  return Math.abs(target - cur) < Math.max(256, 0.01 * cur) ? cur : target;
}

const clamp = (x: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, x));

export function newest(s: Sess): Req | null {
  let q: Req | null = null;
  for (const r of s.reqs.values()) if (!q || r.t0 > q.t0) q = r;
  return q;
}

export class WheelModel implements MoveHost {
  /** Sizes of the tiers; may be replaced in place when only RAM/disk figures move (see KvLiveController.ensureModel). */
  cfg: WheelCfg;
  sessions = new Map<string, Sess>();
  feed: FeedItem[];
  stats: Stats;
  /** The latest exact snapshot that has been played back. */
  totals: KvLive | null = null;
  readonly queue = new MoveQueue();
  readonly disp = new Display();
  /** GPU and RAM rings: each session keeps its place (see Placer); the disk pie keeps its order. */
  readonly placers: Record<"gpu" | "ram", Placer> = { gpu: new Placer(), ram: new Placer() };
  private diskSizes = new Map<string, number>();
  /** Session id -> wall time (ms) its stored copy last absorbed a GPU eviction. */
  pulses = new Map<string, number>();
  particles: Particle[] = [];
  /** Tokens the engine says are in use on the GPU that no request here explains (never given to a session). */
  unowned = 0;
  /** The latest gpu_used_tokens (pool units; running requests only), null when unknown. */
  liveUsed: number | null = null;
  /** Pool tokens per prompt token while decoding, learned from the live figure (EWMA). */
  ratio = 1;
  /** The newest playhead time the model has seen. */
  head = 0;
  private palette: Palette;
  private anim = false;
  private dead = false;
  private started = new Set<string>();
  private lastBump = -1;

  constructor(cfg: WheelCfg, private hooks: Hooks, carry: { feed: FeedItem[]; stats: Stats; palette: Palette }) {
    this.cfg = cfg;
    this.ratio = cfg.poolRatio ?? 1;
    this.feed = carry.feed;
    this.stats = carry.stats;
    this.palette = carry.palette;
  }

  dispose(): void {
    this.dead = true;
    this.queue.ledger.clear();
    this.queue.waiting = [];
    this.queue.active = null;
  }

  // ---------- sessions and sizes ----------
  session(id: string, keyIn: string | null, keyIdIn: string | null, pseudo = false): Sess {
    let s = this.sessions.get(id);
    if (!s) {
      const key = keyLabel(keyIn), keyId = keyIdIn ?? "";
      s = {
        id, label: pseudo ? "earlier" : shortSession(id), key, keyId, color: this.palette.colorOf(id),
        ctx: 0, turn: 0, gpu: 0, ram: 0, disk: 0, lastUsed: 0, reqs: new Map(), pseudo,
      };
      this.sessions.set(id, s);
    }
    return s;
  }

  private pseudoFor(key: string, keyId: string): Sess {
    return this.session(`older:${keyId || key}`, key, keyId, true);
  }

  cap(tier: Tier): number {
    return tier === "gpu" ? this.cfg.gpuCap : tier === "ram" ? this.cfg.ramCap : this.cfg.diskCap;
  }

  tiersOn(): Tier[] {
    return this.cfg.storeOn ? ["disk", "ram", "gpu"] : ["gpu"];
  }

  /** What the model says the session holds in the tier, in-flight pieces included. */
  held(tier: Tier, s: Sess): number {
    return s[tier];
  }

  /**
   * What the ring draws: not what is still flying in (until it lands), and still what has left in the model
   * but whose piece has not taken off. `full`: the final size, for the layout the landing is computed in.
   */
  size(tier: Tier, s: Sess, full = false): number {
    const l = this.queue.ledger;
    return Math.max(0, s[tier] + (full ? 0 : l.hold(tier, s.id) - l.pend(tier, s.id)));
  }

  sum(tier: Tier): number {
    let n = tier === "gpu" ? this.unowned : 0;
    for (const s of this.sessions.values()) n += s[tier];
    return n;
  }

  /** Requests running now, never more than the engine's slots. */
  running(): number {
    let n = 0;
    for (const s of this.sessions.values()) if (s.reqs.size) n++;
    return Math.min(n, this.cfg.slots);
  }

  private entries(tier: Tier, full: boolean): Entry[] {
    const out: Entry[] = [];
    for (const s of this.sessions.values()) {
      const q = newest(s);
      let size = this.size(tier, s, full);
      if (tier === "disk" && !full) { // the pie keeps its order; a small change does not reflow it
        size = settleSize(this.diskSizes.get(s.id) ?? 0, size);
        if (size > 0) this.diskSizes.set(s.id, size); else this.diskSizes.delete(s.id);
      }
      out.push({ id: s.id, size, running: !!q, last: s.lastUsed, runStart: q?.t0 ?? 0, reserve: tier === "gpu" ? this.reserveOf(s) : 0 });
    }
    if (tier === "gpu" && this.unowned >= 1) out.push({ id: UNOWNED_SID, size: this.unowned, running: false, last: Infinity, runStart: 0 });
    return out;
  }

  /** Arc targets of a tier (full: with the pieces still flying in). */
  layout(tier: Tier, full = false): Arc[] {
    const e = this.entries(tier, full), cap = this.cap(tier);
    if (tier === "disk") return arcsOf(tier, cap, e);
    return full ? this.placers[tier].peek(tier, cap, e) : this.placers[tier].place(tier, cap, e);
  }

  risk(tier: Tier): Map<string, number> {
    return riskMap(tier, this.cap(tier), this.entries(tier, true));
  }

  /** Prompt tokens in pool tokens (the GPU pool of a hybrid model holds fewer per prompt token while decoding). */
  pool(n: number): number {
    return n * this.ratio;
  }

  /** true: pool tokens differ from prompt tokens enough that figures should say which they are. */
  poolUnits(): boolean {
    return Math.abs(this.ratio - 1) > 0.05;
  }

  /** Tokens a running request will still add on the GPU: its unpainted prompt plus a decode allowance (its real completion size once known). */
  reserveOf(s: Sess): number {
    const q = newest(s);
    if (!q) return 0;
    const allow = q.out != null ? q.out : clamp(s.outEst ?? OUT_DEFAULT, OUT_MIN, OUT_MAX);
    if (q.phase === "decode" && q.hold !== undefined) return Math.max(0, (allow - Math.max(0, q.gen - (q.genAt ?? q.gen))) * this.ratio);
    return Math.max(0, this.pool(q.total + allow) - s.gpu);
  }

  /** What the GPU pool has promised: held tokens plus the reserves of running requests. */
  private gpuCommitted(except: Sess | null = null): number {
    let n = this.unowned;
    for (const s of this.sessions.values()) {
      n += s.gpu;
      if (s !== except) n += this.reserveOf(s);
    }
    return n;
  }

  /** Reserved tokens the ring actually draws (the free pool shared out to the running requests): for the caption "x + y reserved". */
  reservedTokens(): number {
    const cap = this.cfg.gpuCap;
    return cap > 0 ? this.layout("gpu", true).reduce((m, a) => m + ((a.e1 - a.a1) / TAU) * cap, 0) : 0;
  }

  // ---------- MoveHost ----------
  centreOf(tier: Tier, sid: string): number | null {
    const v = this.disp.get(tier, sid);
    if (v && !v.gone) return (v.a0 + v.a1) / 2;
    const z = this.layout(tier).find((q) => q.sid === sid);
    return z ? (z.a0 + z.a1) / 2 : null;
  }

  landing(m: Move, c0: number): number {
    const s = this.sessions.get(m.sid);
    const full = this.layout(m.to, true).find((q) => q.sid === m.sid) ?? null;
    return landingAngle(full, s ? this.size(m.to, s, false) : 0, m.tokens, this.cap(m.to), c0);
  }

  takeoff(m: Move): void {
    this.snap(m.from, m.sid);
  }

  land(m: Move): void {
    this.snap(m.to, m.sid);
    this.hooks.changed();
  }

  private snap(tier: Tier, sid: string): void {
    this.disp.snap(tier, sid, this.layout(tier).find((q) => q.sid === sid) ?? null);
  }

  /** Line the session's copies up across the rings (null: back to the normal line-up). Moves in flight are never interrupted: the queue wins. */
  setFocus(sid: string | null): void {
    if (!sid || !this.cfg.storeOn) { this.queue.focus = null; return; }
    const spans: Partial<Record<Tier, { a0: number; a1: number }>> = {};
    for (const t of this.tiersOn()) { const z = this.layout(t).find((q) => q.sid === sid); if (z) spans[t] = z; }
    this.queue.focus = alignTargets(spans, this.queue.rot);
  }

  /** One animation frame: ease the arcs, turn the rings, run the move queue. `now` is wall milliseconds. */
  frame(now: number, dt: number, reduced: boolean): void {
    this.queue.turn(dt, reduced);
    for (const t of this.tiersOn()) this.disp.step(t, this.layout(t), dt, reduced);
    if (!this.dead) this.queue.step(now, this, reduced);
  }

  // ---------- moves ----------
  private move(s: Sess, from: Tier, to: Tier, color: string, tokens: number, isMove: boolean): void {
    if (!this.anim || tokens < 1) return;
    this.queue.enqueue({ sid: s.id, from, to, color, tokens, move: isMove });
  }

  private pulse(s: Sess): void {
    if (this.anim) this.pulses.set(s.id, performance.now());
  }

  private dropMark(s: Sess, from: Tier, tokens: number): void {
    this.stats.dropped++;
    if (this.anim && this.particles.length < PARTICLES_MAX) this.particles.push({ sid: s.id, from, color: MOVE_COLORS.drop, tokens });
  }

  private idleLru(tier: Tier, protect: Sess | null, only?: (s: Sess) => boolean): Sess | null {
    let best: Sess | null = null;
    for (const s of this.sessions.values()) {
      if (s === protect || s.reqs.size || s[tier] <= 0 || (only && !only(s))) continue;
      if (!best || s.lastUsed < best.lastUsed) best = s;
    }
    return best;
  }

  /** Make room on disk by dropping the least recently used. */
  private diskMake(need: number, protect: Sess | null): void {
    while (this.cfg.diskCap - this.sum("disk") < need) {
      const v = this.idleLru("disk", protect);
      if (!v) return;
      const n = Math.min(v.disk, need - (this.cfg.diskCap - this.sum("disk")));
      v.disk -= n;
      this.dropMark(v, "disk", n);
    }
  }

  /** Make room in RAM: spill the least recently used to disk (a move). */
  private ramMake(need: number, protect: Sess | null): void {
    if (!this.cfg.ramCap) return;
    while (this.cfg.ramCap - this.sum("ram") < need) {
      const v = this.idleLru("ram", protect);
      if (!v) return;
      const n = Math.min(v.ram, need - (this.cfg.ramCap - this.sum("ram")) + SLACK);
      if (this.cfg.diskCap > 0) {
        this.diskMake(n, protect);
        v.ram -= n;
        v.disk += n;
        this.move(v, "ram", "disk", MOVE_COLORS.spill, n, true);
      } else {
        v.ram -= n;
        this.dropMark(v, "ram", n);
      }
    }
  }

  /**
   * Evict idle sessions from the GPU pool, oldest first. A session the store does not hold yet goes to RAM
   * (a move); one already stored just dissolves on the GPU and its stored arc pulses. Never a running one.
   */
  private gpuMake(need: number, protect: Sess | null): boolean {
    const free = () => this.cfg.gpuCap - this.gpuCommitted(protect);
    while (free() < need) {
      const v = this.idleLru("gpu", protect);
      if (!v) return false;
      const n = Math.min(v.gpu, need - free() + SLACK);
      if (this.cfg.storeOn && v.ram + v.disk < v.ctx && this.cfg.ramCap > 0) {
        const add = Math.min(n, v.ctx - v.ram - v.disk);
        this.ramMake(add, v);
        v.ram += add;
        this.move(v, "gpu", "ram", MOVE_COLORS.save, add, true);
      } else if (this.cfg.storeOn && v.ram + v.disk > 0) {
        this.pulse(v);
      }
      v.gpu -= n;
      this.stats.gpuEvicted++;
    }
    return true;
  }

  // ---------- playback actions ----------
  private begin(animate: boolean): void {
    this.anim = animate && this.hooks.animate();
  }

  private makeReq(s: Sess, id: string, t0: number, prompt: number, phase: "prefill" | "decode"): Req {
    const base = Math.min(s.gpu / this.ratio, prompt);
    const comp = prompt - base;
    const q: Req = {
      id, t0, ttft: phase === "decode" ? 0 : Math.max(0.5, comp / PREFILL_TPS), base, comp, total: prompt, gen: 0, prefilled: 0,
      phase, out: null, end: null, est: true,
    };
    s.reqs.set(id, q);
    return q;
  }

  /** A request is running (seen in `running`): its tokens are reserved on the GPU before its event arrives. */
  run(req: KvLiveRunning, t: number): void {
    this.begin(true);
    const s = this.session(req.session, req.key, req.token_id);
    s.lastUsed = Math.max(s.lastUsed, t);
    if (s.reqs.has(req.request_id)) return;
    // Before the event is known, assume what the pool already holds for this session is cached.
    const prompt = Math.max(req.prompt_tokens, 1);
    const q = this.makeReq(s, req.request_id, req.started, prompt, phaseOf(req.phase));
    s.ctx = Math.max(s.ctx, prompt);
    this.reserve(s, q);
    this.hooks.changed();
  }

  /** Make room for the whole prompt; a request that cannot fit is cut to what does. */
  private reserve(s: Sess, q: Req): void {
    // The decode allowance is part of the room asked for; when only the prompt fits, the reserve is what the ring can spare.
    const allow = q.out != null ? q.out : clamp(s.outEst ?? OUT_DEFAULT, OUT_MIN, OUT_MAX);
    if (this.gpuMake(this.pool(q.total + allow) - s.gpu, s)) return;
    if (!this.gpuMake(this.pool(q.total) - s.gpu, s)) {
      const free = Math.max(0, this.cfg.gpuCap - this.gpuCommitted());
      q.total = (s.gpu + Math.max(0, free)) / this.ratio;
      q.comp = Math.max(0, q.total - q.base);
    }
  }

  gone(requestId: string, t: number): void {
    for (const s of this.sessions.values()) if (s.reqs.delete(requestId)) s.lastUsed = Math.max(s.lastUsed, t);
    this.hooks.changed();
  }

  /** A history event (finished before the page opened): its tokens are probably still in the pool, idle. */
  seed(ev: KvLiveEvent): void {
    this.begin(false);
    const s = this.session(ev.session, ev.key, ev.token_id);
    s.lastUsed = Math.max(s.lastUsed, ev.ended);
    const ctx = ev.prompt_tokens + (ev.completion_tokens || 0);
    s.ctx = Math.max(s.ctx, ctx);
    s.gpu = Math.max(s.gpu, Math.min(this.pool(ctx), s.gpu + Math.max(0, this.cfg.gpuCap - this.gpuCommitted())));
  }

  start(ev: KvLiveEvent, t: number, playhead: number, animate: boolean): void {
    this.begin(animate);
    const s = this.session(ev.session, ev.key, ev.token_id);
    const first = !this.started.has(ev.request_id);
    this.started.add(ev.request_id);
    s.lastUsed = Math.max(s.lastUsed, t);
    s.turn++;
    const prompt = Math.max(ev.prompt_tokens, 1);
    const known = ev.served_known !== false;
    const sv = known ? ev.served : { gpu: 0, ram: 0, disk: 0, computed: prompt };
    s.ctx = Math.max(s.ctx, prompt);
    const loads = { ram: Math.max(0, sv.ram), disk: Math.max(0, sv.disk) };
    // The exact per-request sources win over the placement estimate: the store does hold what it served.
    for (const k of ["ram", "disk"] as const) if (loads[k] > s[k] && (k === "ram" || this.cfg.diskCap > 0)) s[k] = loads[k];
    const base = Math.min(prompt, Math.max(0, sv.gpu) + loads.ram + loads.disk);
    const prior = s.reqs.get(ev.request_id);
    const q = prior ?? this.makeReq(s, ev.request_id, ev.started, prompt, "prefill");
    s.gpu = this.pool(base); // truth wins: what was not on the GPU is not there
    s.seeded = false;
    Object.assign(q, {
      t0: ev.started, ttft: Math.max(0, firstTokenOf(ev) - ev.started), base, comp: Math.max(0, prompt - base), total: prompt,
      out: ev.completion_tokens, end: ev.ended, est: false, phase: "prefill" as const,
    });
    this.reserve(s, q);
    s.gpu = this.pool(base);
    // What came from RAM or disk is copied up to the GPU by a piece each (the source keeps its part).
    this.move(s, "ram", "gpu", MOVE_COLORS.load, loads.ram, false);
    this.move(s, "disk", "gpu", MOVE_COLORS.load, loads.disk, false);
    if (first) {
      const st = this.stats;
      st.gpu += sv.gpu; st.ram += sv.ram; st.ssd += sv.disk; st.comp += sv.computed;
      st.reqs++;
      pushTtft(st, Math.max(0, firstTokenOf(ev) - ev.started));
      this.feed.unshift({
        id: ev.request_id, t: ev.started, label: s.label, color: s.color, key: keyLabel(ev.key), turn: s.turn, prompt,
        gpu: sv.gpu, ram: sv.ram, disk: sv.disk, computed: sv.computed, ttft: Math.max(0, firstTokenOf(ev) - ev.started), known,
      });
      if (this.feed.length > FEED_MAX) this.feed.length = FEED_MAX;
    }
    this.advance(playhead);
    this.hooks.changed();
  }

  /** Prefill is over. Nothing moves: the arcs follow the real pace in `advance`, the store saves at the request's end. */
  decode(ev: KvLiveEvent, t: number, animate: boolean): void {
    void t; void animate;
    const q = this.sessions.get(ev.session)?.reqs.get(ev.request_id);
    if (q) q.phase = "decode";
    this.hooks.changed();
  }

  /**
   * Called every tick with the playhead: the prefill paints between the request's start and its first token,
   * then a decoding request grows with its generated tokens (final size known once its event has arrived).
   */
  advance(head: number): void {
    this.head = Math.max(this.head, head);
    let any = false;
    for (const s of this.sessions.values()) {
      for (const q of s.reqs.values()) {
        any = true;
        const el = head - q.t0;
        if (q.ttft > 0 && el < q.ttft) {
          const f = clamp(el / q.ttft, 0, 1);
          q.phase = "prefill";
          q.prefilled = q.comp * f;
          s.gpu = settleSize(s.gpu, q.pool ?? this.pool(q.base + q.comp * f));
        } else {
          q.phase = "decode";
          q.prefilled = q.comp;
          const after = Math.max(0, el - q.ttft);
          const dur = q.end != null ? Math.max(0.001, q.end - (q.t0 + q.ttft)) : 0;
          const gen = q.out != null && q.end != null ? q.out * clamp(after / dur, 0, 1) : after * DECODE_TPS;
          const add = gen - q.gen;
          if (add > 0) { this.begin(true); this.gpuMake(add, s); q.gen = gen; }
          s.gpu = settleSize(s.gpu, q.hold !== undefined ? q.hold + Math.max(0, q.gen - (q.genAt ?? q.gen)) * this.ratio : q.pool ?? this.pool(q.total + q.gen));
        }
      }
    }
    // The pool is a hard limit: whatever the estimates add up to, idle tokens give way until it fits.
    if (this.sum("gpu") > this.cfg.gpuCap) { this.begin(true); this.gpuMake(0, null); }
    const bucket = Math.floor(head * 4);
    if (any && bucket !== this.lastBump) { this.lastBump = bucket; this.hooks.changed(); }
  }

  /** The request is over: it stays on the GPU, idle; the store saves (copies GPU -> RAM) what it does not hold yet. */
  end(ev: KvLiveEvent, t: number, animate: boolean): void {
    this.begin(animate);
    const s = this.session(ev.session, ev.key, ev.token_id);
    s.reqs.delete(ev.request_id);
    s.lastUsed = Math.max(s.lastUsed, t);
    const ctx = ev.prompt_tokens + (ev.completion_tokens || 0);
    s.ctx = Math.max(s.ctx, ctx);
    if (ev.completion_tokens) s.outEst = Math.round(0.5 * (s.outEst ?? OUT_DEFAULT) + 0.5 * ev.completion_tokens);
    // Idle, it keeps what it held while it decoded (pool tokens); with no such observation, its context at the learned ratio.
    const want = s.lastDecode != null && s.lastDecode > 0 ? s.lastDecode : this.pool(ctx);
    if (s.gpu < want) { this.gpuMake(want - s.gpu, s); s.gpu = Math.min(want, s.gpu + Math.max(0, this.cfg.gpuCap - this.gpuCommitted())); } else s.gpu = want;
    if (this.cfg.storeOn && this.cfg.ramCap > 0) {
      const miss = Math.min(s.gpu / this.ratio, ctx) - s.ram - s.disk;
      if (miss > 0) {
        this.ramMake(miss, s);
        s.ram += miss;
        this.move(s, "gpu", "ram", MOVE_COLORS.save, miss, false);
      }
    }
    this.hooks.changed();
  }

  // ---------- exact totals ----------
  /**
   * RAM and disk follow the exact per-key totals: growth adds arcs, shrink spills, drops or dissolves the least
   * recently used. The GPU pool is NOT reconciled to gpu_used_tokens (it counts only running requests' tokens,
   * idle cached ones count as free): it is only a lower bound for what the running requests hold.
   */
  applyTotals(snap: KvLive, t: number, animate = true): void {
    this.begin(animate);
    this.totals = snap;
    const st = this.stats;
    st.cur = snap.counters;
    if (!st.base) st.base = snap.counters;
    this.applyUsed(snap.tiers.gpu_used_tokens);
    if (this.cfg.storeOn) {
      // A tier whose daemon did not answer (used null) is left as it is on this poll.
      const ru = snap.tiers.ram.used, du = snap.tiers.disk.used;
      if (ru != null && this.cfg.ramCap > 0) this.reconcile("ram", ru, snap, du != null);
      if (du != null && this.cfg.diskCap > 0) this.reconcile("disk", du, snap, true);
    }
    this.prune(t);
    this.hooks.changed();
  }

  /**
   * The engine's gpu_used_tokens counts only the blocks of RUNNING requests, in POOL units: for a hybrid model (window groups) that is
   * about 3.8x a prompt during its prefill and about 0.44x once it decodes. Attribution is per request, not proportional:
   *  - a request in DECODE holds a stable size: what it measured when it entered decode, plus a little for each token generated since.
   *    It never takes part of what is left over, so another request's prefill spike cannot swell or shrink it;
   *  - what is left (gpu_used minus the decoders) goes to the requests in PREFILL, split by remaining prefill tokens: the swell is theirs.
   *    With nobody prefilling the small residual is absorbed (decoders do not move);
   *  - a request that just entered decode measures its size from the poll (alone: all that is left; beside a prefill: its expected size).
   * While it decodes alone, that measurement also teaches the ratio idle sessions are sized with. The unowned arc exists only when the
   * engine holds tokens with no request running here.
   */
  private applyUsed(used: number | null): void {
    this.liveUsed = used;
    const run: { s: Sess; q: Req }[] = [];
    for (const s of this.sessions.values()) { const q = newest(s); if (q) run.push({ s, q }); }
    this.unowned = 0;
    if (used == null) { for (const { q } of run) q.pool = undefined; return; }
    if (!run.length) {
      if (used > 0) this.unowned = Math.min(used, Math.max(0, this.cfg.gpuCap - this.gpuCommitted()));
      return;
    }
    const total = Math.min(used, this.cfg.gpuCap);
    const dec = run.filter((r) => r.q.phase === "decode"), pre = run.filter((r) => r.q.phase !== "decode");
    const settled = dec.filter((r) => r.q.hold !== undefined), entering = dec.filter((r) => r.q.hold === undefined);
    const sizeOf = (r: { q: Req }) => (r.q.hold ?? 0) + Math.max(0, r.q.gen - (r.q.genAt ?? r.q.gen)) * this.ratio;
    const avail = Math.max(0, total - settled.reduce((a, r) => a + sizeOf(r), 0));
    if (entering.length) {
      const want = entering.map((r) => this.pool(r.q.total));
      const wsum = want.reduce((a, x) => a + x, 0) || 1;
      const alone = pre.length === 0;
      entering.forEach((r, i) => {
        const hold = alone ? (avail * Math.max(1, r.q.total)) / entering.reduce((a, e) => a + Math.max(1, e.q.total), 0) : wsum > avail ? (want[i] * avail) / wsum : want[i];
        r.q.hold = hold;
        r.q.genAt = r.q.gen;
        r.s.lastDecode = hold;
        if (alone && r.q.total > 0) this.ratio = 0.7 * this.ratio + 0.3 * clamp(hold / r.q.total, 0.05, 3);
      });
    }
    for (const r of dec) r.q.pool = sizeOf(r);
    const rest = Math.max(0, total - dec.reduce((a, r) => a + sizeOf(r), 0));
    const w = pre.map((r) => Math.max(1, r.q.comp - r.q.prefilled)), wt = w.reduce((a, x) => a + x, 0) || 1;
    pre.forEach((r, i) => { r.q.pool = (rest * w[i]) / wt; });
    for (const r of run) if (r.q.pool !== undefined) r.s.gpu = settleSize(r.s.gpu, r.q.pool);
  }

  private keyOf(s: Sess, k: { token_id: string; name: string }): boolean {
    return s.keyId === k.token_id || (!s.keyId && s.key === k.name);
  }

  private reconcile(tier: "ram" | "disk", usedBytes: number, snap: KvLive, diskKnown: boolean): void {
    const cap = this.cap(tier), bpt = this.cfg.storeBpt ?? this.cfg.bpt;
    const tol = Math.max(2048, cap * 0.004); // block-size rounding is not a change
    const target = Math.min(cap, bytesToTokens(usedBytes, bpt));
    const wantDisk = new Map(snap.tiers.by_key.map((k) => [k, bytesToTokens(k.disk, bpt)] as const));
    for (const k of snap.tiers.by_key) {
      const want = Math.min(cap, bytesToTokens(tier === "ram" ? k.ram : k.disk, bpt));
      const mine = [...this.sessions.values()].filter((s) => this.keyOf(s, k));
      const have = mine.reduce((a, s) => a + s[tier], 0);
      if (have > want + tol) {
        // A shrink of RAM that the key's disk grew by is a spill; the rest is dropped.
        let budget = 0;
        if (tier === "ram") {
          const dHave = mine.reduce((a, s) => a + s.disk, 0);
          budget = diskKnown ? Math.max(0, (wantDisk.get(k) ?? 0) - dHave) : Math.max(0, this.cfg.diskCap - this.sum("disk"));
        }
        this.shrink(tier, have - want, mine, budget);
      } else if (want > have + tol) this.grow(tier, want - have, k);
    }
    // What the keys do not explain (and any rounding): to the exact tier total.
    const total = this.sum(tier);
    if (total > target + tol) this.shrink(tier, total - target, [...this.sessions.values()], 0);
    else if (target > total + tol) this.addTo(tier, this.pseudoFor("other", ""), target - total);
    // A tier never holds more than its capacity: the per-key figures can add up past it, so the oldest idle give way.
    const over = this.sum(tier) - cap;
    if (over > 0) this.shrink(tier, over, [...this.sessions.values()], 0);
  }

  private addTo(tier: "ram" | "disk", s: Sess, n: number): void {
    s[tier] += n;
    s.ctx = Math.max(s.ctx, s.ram + s.disk);
  }

  /** Growth shows as new arcs: on the key's most recent sessions that hold less than their context, else on its older sessions. */
  private grow(tier: "ram" | "disk", n: number, k: { token_id: string; name: string }): void {
    const mine = [...this.sessions.values()]
      .filter((s) => !s.pseudo && this.keyOf(s, k))
      .sort((a, b) => b.lastUsed - a.lastUsed);
    for (const s of mine) {
      if (n <= 0) return;
      const room = Math.max(0, s.ctx - s.ram - s.disk);
      const add = Math.min(room, n);
      if (add > 0) { s[tier] += add; n -= add; }
    }
    if (n > 0) this.addTo(tier, this.pseudoFor(k.name, k.token_id), n);
  }

  /** Least recently used first, never a running session; RAM may spill (a move to disk) up to `budget`, the rest drops. */
  private shrink(tier: "ram" | "disk", n: number, among: Sess[], budget: number): void {
    const pool = new Set(among);
    while (n > 0) {
      const v = this.idleLru(tier, null, (s) => pool.has(s));
      if (!v) return;
      const take = Math.min(v[tier], n);
      const sp = tier === "ram" ? Math.min(take, budget, Math.max(0, this.cfg.diskCap - this.sum("disk"))) : 0;
      if (sp > 0) {
        v.ram -= sp;
        v.disk += sp;
        this.move(v, "ram", "disk", MOVE_COLORS.spill, sp, true);
        budget -= sp;
      }
      const lost = take - sp;
      if (lost > 0) { v[tier] -= lost; this.dropMark(v, tier, lost); }
      n -= take;
    }
  }

  /** Forget idle sessions that hold nothing and were last seen long ago. */
  private prune(t: number): void {
    for (const [id, s] of this.sessions) {
      if (!s.reqs.size && s.gpu < 1 && s.ram < 1 && s.disk < 1 && !this.queue.ledger.busy(id) && t - s.lastUsed > 600) this.sessions.delete(id);
    }
    // A hard cap: past SESSIONS_MAX the least recently used idle sessions leave the wheel (the exact store totals bring their tokens back
    // under "earlier" on the next poll).
    if (this.sessions.size > SESSIONS_MAX) {
      const idle = [...this.sessions.values()].filter((s) => !s.reqs.size && !this.queue.ledger.busy(s.id)).sort((a, b) => a.lastUsed - b.lastUsed);
      for (const s of idle.slice(0, this.sessions.size - SESSIONS_MAX)) this.sessions.delete(s.id);
    }
    for (const id of this.pulses.keys()) if (!this.sessions.has(id)) this.pulses.delete(id);
  }

  /**
   * The first picture of the GPU ring: sessions that finished before the page opened and are probably still idle in the engine's
   * prefix cache, from their last request. Oldest first so the newest end up last in the ring; whatever does not fit in the pool
   * (minus what running requests hold) is dropped oldest first, the ring's own eviction rule. Sessions that ended before the engine
   * started are not on the ring. Marked `seeded` (estimated) until a request of the session says what it really had.
   */
  seedRecent(recent: KvLiveRecent[], engineStarted: number | null, runningTokens: number): void {
    for (const s of this.sessions.values()) if (s.seeded) { s.gpu = 0; s.seeded = false; }
    let room = this.cfg.gpuCap - Math.max(0, runningTokens);
    for (const s of this.sessions.values()) if (!s.seeded) room -= s.gpu;
    const live = recent.filter((r) => engineStarted == null || r.ended >= engineStarted).sort((a, b) => b.ended - a.ended);
    for (const r of live) {
      const s = this.session(r.session, r.key, r.token_id);
      s.lastUsed = Math.max(s.lastUsed, r.ended);
      s.ctx = Math.max(s.ctx, r.context);
      if (r.completion_tokens) s.outEst = r.completion_tokens;
      if (s.gpu > 0 || s.reqs.size) continue; // already known from this page's own events
      const need = this.pool(r.context), n = Math.min(need, Math.max(0, room));
      if (n < need) break; // does not fit whole: it and every older session were evicted (oldest first)
      s.gpu = n;
      s.seeded = true;
      room -= n;
    }
  }

  /** Sessions for the chips, most recent first. */
  chips(max = 24): Sess[] {
    // "earlier <key>" stands for tokens of sessions we have not seen; once sessions of that key are known it only adds noise.
    const known = new Set<string>();
    for (const s of this.sessions.values()) if (!s.pseudo) known.add(s.keyId || s.key);
    return [...this.sessions.values()]
      .filter((s) => !(s.pseudo && known.has(s.keyId || s.key)))
      .filter((s) => s.gpu >= 1 || s.ram >= 1 || s.disk >= 1 || s.reqs.size || s.turn)
      .sort((a, b) => b.lastUsed - a.lastUsed)
      .slice(0, max);
  }

  /** What the tooltip says about a session; the state line speaks about the tier that was hovered. */
  describe(s: Sess, tier: Tier = "gpu", nowMs = performance.now()): { gpu: number; ram: number; disk: number; state: string; risk: { tier: Tier; share: number } | null } {
    const q = newest(s);
    let state: string;
    if (tier === "gpu") {
      state = q ? (q.phase === "prefill" ? "prefilling now" : "decoding now") : s.seeded ? "idle in VRAM (estimated from its last request)" : "idle in VRAM, reused if the session returns";
    } else {
      const where = tier === "ram" ? "RAM" : "SSD";
      state = `saved copy ${tier === "ram" ? "in" : "on"} ${where} · loads back to the GPU if the session returns${q ? " · session is decoding on the GPU" : ""}`;
    }
    let risk: { tier: Tier; share: number } | null = null;
    for (const tier of this.tiersOn()) {
      const r = this.risk(tier).get(s.id) ?? 0;
      if (r > 0.05 && (!risk || r > risk.share)) risk = { tier, share: r };
    }
    void nowMs;
    return { gpu: s.gpu, ram: s.ram, disk: s.disk, state, risk };
  }
}

/** The tooltip's words for a tier's eviction line. */
export const RISK_LINE: Record<Tier, string> = { gpu: "GPU eviction", ram: "spill-to-disk", disk: "drop" };

export { TIERS };
