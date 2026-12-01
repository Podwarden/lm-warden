// The geometry and the small rules of the KV wheel, kept free of the canvas so they can be tested:
// arc order and layout, the eviction-risk map, the displayed (eased) arcs, and the label layout.

import { nearAngle, TAU, type Tier } from "./moves";

export interface Entry {
  id: string;
  /** Tokens this session draws in the tier. */
  size: number;
  running: boolean;
  /** Last use (server seconds). */
  last: number;
  /** When its running request started (orders running sessions in the GPU ring). */
  runStart: number;
  /** GPU ring, running requests: tokens the request will still grow (remaining prefill plus its decode allowance). */
  reserve?: number;
}

export interface Arc {
  sid: string;
  a0: number;
  a1: number;
  /** Where the arc's reserved space ends (= a1 with none): the slot is a0..e1, neighbours start after it. */
  e1: number;
}

/** The GPU ring's arc for tokens the engine says are in use that no request explains. */
export const UNOWNED_SID = "unowned:gpu";

const TOP = -Math.PI / 2;

const orderKey = (tier: Tier, e: Entry): number => (e.id === UNOWNED_SID ? 3e9 : tier === "gpu" ? (e.running ? 1e9 + e.runStart : e.last) : e.last);

/**
 * Sessions with something in the tier, in ring order from 12 o'clock clockwise.
 * GPU: idle oldest first (evicted first), then running, then free. RAM and disk: oldest first.
 */
export function ordered(tier: Tier, entries: Entry[]): Entry[] {
  return entries
    .filter((e) => e.size > 0 || (e.reserve ?? 0) > 0)
    .sort((a, b) => orderKey(tier, a) - orderKey(tier, b) || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0));
}

/**
 * The arcs of a tier: each session's width is its tokens over the tier's capacity (every ring is its own scale).
 * A running request on the GPU ring has RESERVED SPACE right after its arc (what it will still grow): real ring space,
 * so the neighbours start after the reserve and a dashed outline never lies under another arc. The free pool is shared
 * out to the reserves oldest request first, so the layout never passes the circle.
 */
export function arcsOf(tier: Tier, cap: number, entries: Entry[]): Arc[] {
  let a = TOP;
  const out: Arc[] = [];
  if (!(cap > 0)) return out;
  const list = ordered(tier, entries), res = new Map<string, number>();
  if (tier === "gpu") {
    let room = cap - list.reduce((m, e) => m + e.size, 0);
    for (const e of list.filter((x) => x.running && (x.reserve ?? 0) > 0).sort((p, q) => p.runStart - q.runStart || (p.id < q.id ? -1 : 1))) {
      const r = Math.min(e.reserve ?? 0, Math.max(0, room));
      res.set(e.id, r);
      room -= r;
    }
  }
  for (const e of list) {
    const w = Math.min(TAU, (e.size / cap) * TAU), rw = ((res.get(e.id) ?? 0) / cap) * TAU;
    out.push({ sid: e.id, a0: a, a1: a + w, e1: a + w + rw });
    a += w + rw;
  }
  return out;
}

// ---------- placement: arcs keep their place ----------

interface Slot {
  /** Start, in radians from 12 o'clock (linear: a slot never crosses the seam). */
  s: number;
  /** Width of the slot: the arc plus its reserved space. */
  w: number;
}

const EPS = 1e-9;
/** A slot is not re-fitted for growth under this (radians, about 500 tokens of a 316k pool): a decoding arc that fills its own reserve stays put. */
export const SLOT_SLACK = 0.01;
/** A blocked arc that needs no more than this (radians, about 1.5k tokens) pushes its neighbour a hair instead of relocating. */
const NUDGE = 0.03;

/**
 * An allocator for a ring: every session's slot has a fixed start once placed.
 *  - a new session (or a new reserve) takes free space: the first gap that fits after the last one placed, leaving every other arc alone;
 *  - an arc that grows extends into the free space right after it; if that is taken, the GROWING arc relocates (its start slides, Display
 *    eases it) into a gap that fits; only when no gap fits anywhere are neighbours pushed, as few as needed;
 *  - an arc that shrinks or goes leaves a hole: neighbours do not close up (no background compaction is done).
 * Orders and ages never move an arc; they only decide who is placed first and who gets reserve first.
 */
export class Placer {
  private slots = new Map<string, Slot>();
  private cursor = 0;

  clone(): Placer {
    const c = new Placer();
    for (const [k, v] of this.slots) c.slots.set(k, { ...v });
    c.cursor = this.cursor;
    return c;
  }

  /** Where every session would be for these entries, without changing the placement. */
  peek(tier: Tier, cap: number, entries: Entry[]): Arc[] {
    return this.clone().place(tier, cap, entries);
  }

  /** Update the placement for these entries (idempotent for the same entries) and return the arcs. */
  place(tier: Tier, cap: number, entries: Entry[]): Arc[] {
    if (!(cap > 0)) return [];
    const list = ordered(tier, entries);
    const size = new Map<string, number>(), res = new Map<string, number>();
    let room = cap - list.reduce((m, e) => m + e.size, 0);
    for (const e of list) size.set(e.id, Math.min(TAU, (e.size / cap) * TAU));
    for (const e of list.filter((x) => x.running && (x.reserve ?? 0) > 0).sort((p, q) => p.runStart - q.runStart || (p.id < q.id ? -1 : 1))) {
      const r = Math.min(e.reserve ?? 0, Math.max(0, room));
      res.set(e.id, (r / cap) * TAU);
      room -= r;
    }
    const want = new Map(list.map((e) => [e.id, (size.get(e.id) ?? 0) + (res.get(e.id) ?? 0)] as const));
    for (const id of [...this.slots.keys()]) if (!want.has(id)) this.slots.delete(id); // gone: its space is a hole
    for (const [id, sl] of this.slots) { const w = want.get(id)!; if (w < sl.w) sl.w = w; } // shrunk: a hole after it
    const growers = list.filter((e) => this.slots.has(e.id) && want.get(e.id)! > this.slots.get(e.id)!.w + SLOT_SLACK);
    const fresh = list.filter((e) => !this.slots.has(e.id));
    for (const e of [...growers, ...fresh]) this.fit(e.id, want.get(e.id)!);
    return list.map((e) => {
      const sl = this.slots.get(e.id)!, a0 = TOP + sl.s, a1 = a0 + Math.min(size.get(e.id) ?? 0, sl.w + SLOT_SLACK);
      return { sid: e.id, a0, a1, e1: Math.max(a1, a0 + sl.w) };
    });
  }

  /** Free gaps of the ring, in order, leaving out `skip`. */
  private gaps(skip?: string): { a: number; b: number }[] {
    const items = [...this.slots].filter(([id]) => id !== skip).map(([, v]) => v).sort((x, y) => x.s - y.s);
    const out: { a: number; b: number }[] = [];
    let at = 0;
    for (const it of items) { if (it.s - at > EPS) out.push({ a: at, b: it.s }); at = Math.max(at, it.s + it.w); }
    if (TAU - at > EPS) out.push({ a: at, b: TAU });
    return out;
  }

  private fit(id: string, want: number): void {
    const cur = this.slots.get(id);
    if (cur) {
      const end = cur.s + cur.w;
      let nextStart = TAU;
      for (const [k, v] of this.slots) if (k !== id && v.s >= end - EPS) nextStart = Math.min(nextStart, v.s);
      if (want - cur.w <= nextStart - end + EPS) { cur.w = want; return; } // free space right after it
      // A small shortfall is a nudge of the neighbours (nothing visibly moves); a big one relocates the grower into a gap that fits.
      if (want - cur.w - (nextStart - end) <= NUDGE) { this.push(id, want); return; }
      const near = this.gaps(id).filter((g) => g.b - g.a >= want - EPS).sort((x, y) => Math.abs(x.a - cur.s) - Math.abs(y.a - cur.s))[0];
      if (near) { cur.s = near.a; cur.w = want; return; } // relocate the grower, not its neighbours
      this.push(id, want); // no gap fits anywhere: push, as few as needed
      return;
    }
    const gaps = this.gaps();
    const tryAt = (from: number): number | null => {
      for (const g of gaps) { const st = Math.max(g.a, from); if (g.b - st >= want - EPS) return st; }
      return null;
    };
    const st = tryAt(this.cursor) ?? tryAt(0);
    if (st !== null) { this.slots.set(id, { s: st, w: want }); this.cursor = st + want; return; }
    // no gap fits: start at the largest gap and push for the rest
    const big = [...gaps].sort((x, y) => y.b - y.a - (x.b - x.a))[0];
    this.slots.set(id, { s: big ? big.a : Math.max(0, TAU - want), w: 0 });
    this.push(id, want);
    const me = this.slots.get(id)!;
    this.cursor = me.s + me.w;
  }

  /** Grow `id` in place to `want`, shifting the arcs after it by the least that makes room. */
  private push(id: string, want: number): void {
    const me = this.slots.get(id)!;
    const after = [...this.slots].filter(([k, v]) => k !== id && v.s >= me.s - EPS).map(([, v]) => v).sort((x, y) => x.s - y.s);
    let need = me.s + want - (after[0] ? after[0].s : TAU);
    me.w = want;
    for (let i = 0; i < after.length && need > EPS; i++) {
      const it = after[i], next = after[i + 1] ? after[i + 1].s : TAU, free = next - (it.s + it.w);
      it.s += need;
      need = Math.max(0, need - Math.max(0, free));
    }
    if (need > EPS) { me.w = Math.max(0, want - need); const last = after[after.length - 1]; if (last) last.s = Math.max(0, TAU - last.w); } // past the seam: clamp
  }
}

/** A tier under this share of free space puts its oldest idle sessions at risk. */
export const RISK_FREE_SHARE = 0.3;

/**
 * Eviction risk, 0..1, per session. Only in a tier under 30% free: the oldest idle sessions sink into
 * shadow the nearer they are to the front of the tier's eviction line. Running sessions never.
 */
export function riskMap(tier: Tier, cap: number, entries: Entry[]): Map<string, number> {
  const out = new Map<string, number>();
  if (!(cap > 0)) return out;
  const used = entries.reduce((a, e) => a + Math.max(0, e.size), 0);
  const win = RISK_FREE_SHARE * cap - (cap - used);
  if (win <= 0) return out;
  let cum = 0;
  for (const e of ordered(tier, entries)) {
    if (e.running || e.id === UNOWNED_SID) continue;
    out.set(e.id, Math.max(0, Math.min(1, 1 - cum / win)));
    cum += e.size;
  }
  return out;
}

/** How long the hovered session is held while the rings turn under the pointer. */
export const HOVER_LATCH_MS = 700;

/**
 * The session to light after a pointer move. Empty space ALWAYS clears (whatever the rings are doing); while the rings are turning
 * to line a session up, the hovered one is held for a short moment so the turning arcs do not steal the hover.
 */
export function nextHover(prev: string | null, hit: string | null, turning: boolean, heldMs: number): string | null {
  if (!hit) return null;
  return turning && prev && heldMs < HOVER_LATCH_MS ? prev : hit;
}

// ---------- funnel: a session lined up across the rings ----------

export interface Span {
  a0: number;
  a1: number;
}
export type Spans = Partial<Record<Tier, Span>>;

const mid = (v: Span) => (v.a0 + v.a1) / 2;

/**
 * The rotations that line a session's copies up: its RAM arc's centre and its disk piece's centre share the centre of its
 * GPU arc (spans are in each ring's own frame, `rot` the rings' present rotation; the GPU ring does not turn here). With no GPU copy
 * the disk piece lines up with the RAM arc instead. A tier with no arc has no target.
 */
export function alignTargets(spans: Spans, rot: Record<Tier, number>): Partial<Record<Tier, number>> {
  const out: Partial<Record<Tier, number>> = {};
  const g = spans.gpu ? mid(spans.gpu) + rot.gpu : null;
  if (g !== null && spans.ram) out.ram = nearAngle(rot.ram, g - mid(spans.ram));
  const ref = g ?? (spans.ram ? mid(spans.ram) + (out.ram ?? rot.ram) : null);
  if (ref !== null && spans.disk) out.disk = nearAngle(rot.disk, ref - mid(spans.disk));
  return out;
}

export interface FunnelLine {
  tier: Tier;
  end: "start" | "end";
  fromAngle: number;
  fromR: number;
  toAngle: number;
  toR: number;
}

/**
 * The two thin lines per lower tier: from the start (and end) of its arc, at the ring's outer edge, to the start (and end) of the
 * GPU arc at the GPU band's inner edge (the disk's go to the RAM arc when the session has no GPU copy). `spans` are already rotated.
 * `bands` are the rings' [inner, outer] radii.
 */
export function funnelLines(spans: Spans, bands: Record<Tier, [number, number]>): FunnelLine[] {
  const out: FunnelLine[] = [];
  for (const tier of ["ram", "disk"] as const) {
    const own = spans[tier];
    const dest: Tier | null = spans.gpu ? "gpu" : tier === "disk" && spans.ram ? "ram" : null;
    if (!own || !dest || !spans[dest]) continue;
    const to = spans[dest]!;
    out.push({ tier, end: "start", fromAngle: own.a0, fromR: bands[tier][1], toAngle: to.a0, toR: bands[dest][0] });
    out.push({ tier, end: "end", fromAngle: own.a1, fromR: bands[tier][1], toAngle: to.a1, toR: bands[dest][0] });
  }
  return out;
}

// ---------- displayed arcs ----------

export interface DispArc {
  sid: string;
  a0: number;
  a1: number;
  /** End of the reserved space after the arc (= a1 with none). */
  e1: number;
  /** Opacity factor: 0 new or leaving, 1 settled. */
  al: number;
  /** Leaving: shrinking in place and fading. */
  gone: boolean;
}

/** What each tier shows: every arc's drawn position eases toward its target, so arcs slide, grow and shrink. */
export class Display {
  private maps: Record<Tier, Map<string, DispArc>> = { gpu: new Map(), ram: new Map(), disk: new Map() };

  get(tier: Tier, sid: string): DispArc | undefined {
    return this.maps[tier].get(sid);
  }

  values(tier: Tier): DispArc[] {
    return [...this.maps[tier].values()].sort((a, b) => a.a0 - b.a0);
  }

  step(tier: Tier, targets: Arc[], dt: number, reduced: boolean): DispArc[] {
    const d = this.maps[tier], seen = new Set<string>(), ease = reduced ? 1 : Math.min(1, dt * 7);
    for (const z of targets) {
      seen.add(z.sid);
      let v = d.get(z.sid);
      if (!v) { v = { sid: z.sid, a0: z.a0, a1: z.a0, e1: z.a0, al: 0, gone: false }; d.set(z.sid, v); }
      v.a0 += (z.a0 - v.a0) * ease;
      v.a1 += (z.a1 - v.a1) * ease;
      v.e1 += (z.e1 - v.e1) * ease;
      v.al += (1 - v.al) * ease;
      v.gone = false;
    }
    for (const [sid, v] of d) {
      if (seen.has(sid)) continue;
      // leaving: shrink in place and fade
      v.gone = true;
      v.a1 += (v.a0 - v.a1) * ease;
      v.e1 += (v.a0 - v.e1) * ease;
      v.al += (0 - v.al) * Math.min(1, ease * 1.6);
      if (reduced || (v.a1 - v.a0 < 0.002 && v.al < 0.05)) d.delete(sid);
    }
    return [...d.values()].sort((a, b) => a.a0 - b.a0);
  }

  /** Set a session's drawn arc straight to its layout (the moving piece carried the change). */
  snap(tier: Tier, sid: string, target: Arc | null): void {
    const d = this.maps[tier];
    if (!target) { d.delete(sid); return; }
    const v = d.get(sid);
    if (!v) d.set(sid, { sid, a0: target.a0, a1: target.a1, e1: target.e1, al: 1, gone: false });
    else Object.assign(v, { a0: target.a0, a1: target.a1, e1: target.e1, al: 1, gone: false });
  }

  clear(): void {
    for (const t of Object.keys(this.maps) as Tier[]) this.maps[t].clear();
  }
}

// ---------- labels ----------

export interface LabelIn {
  id: string;
  /** Angle of the arc's middle on the outer ring. */
  angle: number;
  /** Fades with its arc. */
  alpha: number;
}

export interface LabelOut {
  id: string;
  alpha: number;
  side: 1 | -1;
  /** On the ring. */
  ax: number;
  ay: number;
  /** The leader's bend, where it leaves the ring's direction. */
  ex: number;
  ey: number;
  /** Where the text starts (anchored away from the wheel). */
  tx: number;
  ty: number;
}

export interface LabelBox {
  cx: number;
  cy: number;
  /** Outer edge of the ring, where the leader starts. */
  r1: number;
  /** Radius the labels stack along. */
  r2: number;
  /** Minimum distance between two label baselines on a side. */
  gap: number;
  minY: number;
  maxY: number;
}

/** Stack the labels on the left and right of the wheel, each as near its arc's height as the others allow, without overlapping. */
export function layoutLabels(items: LabelIn[], box: LabelBox): LabelOut[] {
  const out: LabelOut[] = [];
  for (const side of [1, -1] as const) {
    const group = items
      .filter((l) => (Math.cos(l.angle) >= 0 ? 1 : -1) === side)
      .map((l) => ({ l, y: box.cy + Math.sin(l.angle) * box.r2 }))
      .sort((a, b) => a.y - b.y || (a.l.id < b.l.id ? -1 : 1));
    const n = group.length;
    if (!n) continue;
    const ys = group.map((g) => Math.min(box.maxY, Math.max(box.minY, g.y)));
    for (let i = 1; i < n; i++) ys[i] = Math.max(ys[i], ys[i - 1] + box.gap);
    // pushed past the bottom edge: shift back up
    if (ys[n - 1] > box.maxY) {
      ys[n - 1] = box.maxY;
      for (let i = n - 2; i >= 0; i--) ys[i] = Math.min(ys[i], ys[i + 1] - box.gap);
    }
    group.forEach((g, i) => {
      const a = g.l.angle, y = ys[i];
      const dy = Math.max(-box.r2 * 0.98, Math.min(box.r2 * 0.98, y - box.cy));
      const x = box.cx + side * Math.sqrt(Math.max(0, box.r2 * box.r2 - dy * dy));
      out.push({
        id: g.l.id, alpha: g.l.alpha, side,
        ax: box.cx + Math.cos(a) * box.r1, ay: box.cy + Math.sin(a) * box.r1,
        ex: box.cx + Math.cos(a) * box.r2, ey: box.cy + Math.sin(a) * box.r2,
        tx: x + side * 6, ty: y,
      });
    });
  }
  return out;
}

/**
 * The label text that fits `room` pixels: "id · key · progress". The key gives way first (cut with an ellipsis),
 * then it is dropped, then the id; the progress, which is what changes, always stays.
 */
export function fitLabel(id: string, key: string, progress: string, room: number, width: (t: string) => number): string {
  const full = `${id} · ${key} · ${progress}`;
  if (width(full) <= room) return full;
  for (let n = key.length - 1; n >= 3; n--) {
    const t = `${id} · ${key.slice(0, n)}… · ${progress}`;
    if (width(t) <= room) return t;
  }
  const short = `${id} · ${progress}`;
  return width(short) <= room ? short : progress;
}

/** The first line of a two-line label, "id · key", the key cut with an ellipsis if it must be. */
export function fitHead(id: string, key: string, room: number, width: (t: string) => number): string {
  const full = `${id} · ${key}`;
  if (width(full) <= room) return full;
  for (let n = key.length - 1; n >= 3; n--) {
    const t = `${id} · ${key.slice(0, n)}…`;
    if (width(t) <= room) return t;
  }
  return id;
}

/**
 * A running request's progress: "prefill 3k/14k", "prefill · all cached" when nothing is left to compute
 * (the whole prompt came from VRAM, RAM or SSD), or "decode 120 tok".
 */
export function progressText(phase: "prefill" | "decode", prefilled: number, comp: number, gen: number, fmt: (n: number) => string): string {
  if (phase === "decode") return `decode ${Math.floor(gen)} tok`;
  if (comp < 1) return "prefill · all cached";
  return `prefill ${fmt(prefilled)}/${fmt(comp)}`;
}
