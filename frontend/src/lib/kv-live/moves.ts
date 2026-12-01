// The physical moves of the KV wheel: pieces that travel between the three rings.
//
// Pure logic, no canvas and no DOM. A move waits in a FIFO queue and runs strictly one
// at a time, never interrupted: the ring that has to line up dials first, then the
// piece flies. A backlog plays faster (1x, 1.5x, 2x, 3x, never more). The ledger says
// how many tokens of a session are "in flight into" a tier (not drawn there until the
// piece lands) and "held" in a tier they have left in the model (still drawn there until
// the piece takes off).

export type Tier = "gpu" | "ram" | "disk";
export const TIERS: readonly Tier[] = ["disk", "ram", "gpu"];
export const TAU = Math.PI * 2;

/** Playback speed of a move that starts while `waiting` more moves queue behind it. */
export function speedFor(waiting: number): 1 | 1.5 | 2 | 3 {
  return waiting > 10 ? 3 : waiting > 5 ? 2 : waiting > 2 ? 1.5 : 1;
}

/** The rubber settle of a lined-up session: natural frequency (rad/s) and damping ratio (about 9% overshoot, settled in ~0.5 s). */
export const SPRING_W = 14;
export const SPRING_Z = 0.6;
/**
 * Bounds of the move queue. Under heavy churn (RAM full, hundreds of spills and loads) moves arrive faster than one-at-a-time flights
 * can play even at 3x, and the backlog (and the arcs held back by it) would grow for ever. Past these bounds the oldest queued moves are
 * not animated any more: they are settled at once (the arcs snap to their reconciled state). A flight in progress is never interrupted.
 */
export const MAX_WAIT = 12;
/** A queued move waits at most this long (ms, of the frame clock) before it is settled instead of played. */
export const LAG_MS = 4500;
export const DIAL_MS = 520;
export const FLY_MS = 760;
export const GAP_MS = 60;

/** The angle equal to `want` modulo a full turn that is nearest to `cur` (the ring turns the short way). */
export function nearAngle(cur: number, want: number): number {
  let d = want - cur;
  d = ((((d + Math.PI) % TAU) + TAU) % TAU) - Math.PI;
  return cur + d;
}

export interface ArcSpan {
  a0: number;
  a1: number;
}

/**
 * Where a piece lands: the missing part of the session's arc in the destination ring, right after
 * what the ring already shows, never the arc's centre. `full` is the arc with the piece's tokens
 * included, `have` the tokens the ring already draws for the session.
 */
export function landingAngle(full: ArcSpan | null, have: number, tokens: number, cap: number, fallback: number): number {
  if (!full || !(cap > 0)) return fallback;
  const w = (tokens / cap) * TAU, h = (have / cap) * TAU;
  return Math.min(full.a1 - w / 2, full.a0 + h + w / 2);
}

export interface Move {
  id: number;
  sid: string;
  from: Tier;
  to: Tier;
  color: string;
  tokens: number;
  /** true: the tokens leave the source (spill, eviction of an unsaved session); false: a copy. */
  move: boolean;
  /** Frame time (ms) at which the queue first saw it waiting; for the lag bound. */
  seen?: number;
}

export interface ActiveMove extends Move {
  t0: number;
  dial: number;
  fly: number;
  /** Where the piece sits in its source ring's frame. */
  c0: number;
  /** Ascends (a load into the GPU pool) or descends (a save or a spill). */
  up: boolean;
  /** The ring that dials. */
  inner: Tier;
  outer: Tier;
  speed: number;
  /** The flight angle, fixed when the flight starts. */
  lock?: number;
}

export interface MoveHost {
  /** The centre of the session's arc in the tier now (the tier's own frame), or null if it has none. */
  centreOf(tier: Tier, sid: string): number | null;
  /** The landing angle in the destination ring's frame; `c0` is the fallback. */
  landing(m: Move, c0: number): number;
  /** The piece took off: the source loses its part at once. */
  takeoff(m: Move): void;
  /** The piece landed: the destination snaps to its final size. */
  land(m: Move): void;
}

type PerTier = Record<Tier, Map<string, number>>;
const perTier = (): PerTier => ({ gpu: new Map(), ram: new Map(), disk: new Map() });

export class Ledger {
  private p = perTier();
  private h = perTier();
  pend(t: Tier, sid: string): number {
    return this.p[t].get(sid) ?? 0;
  }
  hold(t: Tier, sid: string): number {
    return this.h[t].get(sid) ?? 0;
  }
  addPend(t: Tier, sid: string, n: number): void {
    const v = Math.max(0, this.pend(t, sid) + n);
    if (v > 1e-9) this.p[t].set(sid, v); else this.p[t].delete(sid);
  }
  addHold(t: Tier, sid: string, n: number): void {
    const v = Math.max(0, this.hold(t, sid) + n);
    if (v > 1e-9) this.h[t].set(sid, v); else this.h[t].delete(sid);
  }
  /** Does any piece of the session wait to take off or to land? */
  busy(sid: string): boolean {
    return TIERS.some((t) => this.p[t].has(sid) || this.h[t].has(sid));
  }
  clear(): void {
    this.p = perTier();
    this.h = perTier();
  }
}

export class MoveQueue {
  readonly ledger = new Ledger();
  waiting: Move[] = [];
  active: ActiveMove | null = null;
  /** Rings turn faster while the queue is catching up. */
  rate = 1;
  /** Ring rotation now and where it is heading (radians). */
  rot: Record<Tier, number> = { gpu: 0, ram: 0, disk: 0 };
  rotT: Record<Tier, number> = { gpu: 0, ram: 0, disk: 0 };
  /** Rotations that line a hovered or followed session up across the rings; used only while no move is queued or in flight. */
  focus: Partial<Record<Tier, number>> | null = null;
  /** Spring velocities (rad/s) and whether a rubber settle is running. */
  vel: Record<Tier, number> = { gpu: 0, ram: 0, disk: 0 };
  springing = false;
  /** The most pieces ever in flight at once (stays 1; a test pins it). */
  maxInFlight = 0;
  /** Moves settled without a flight because the backlog or the wait passed its bound. */
  settled = 0;
  /** The longest a move waited before it started (ms, frame clock). */
  lagMax = 0;
  private busyUntil = 0;
  private n = 0;

  enqueue(m: Omit<Move, "id">): Move | null {
    if (!(m.tokens > 0)) return null;
    const mv: Move = { ...m, id: ++this.n };
    this.ledger.addPend(mv.to, mv.sid, mv.tokens);
    if (mv.move) this.ledger.addHold(mv.from, mv.sid, mv.tokens);
    this.waiting.push(mv);
    return mv;
  }

  get length(): number {
    return this.waiting.length + (this.active ? 1 : 0);
  }

  /** Turn the rings toward their targets; call once per frame. */
  turn(dt: number, reduced: boolean): void {
    const idle = this.length === 0;
    if (!idle) { this.springing = false; this.vel = { gpu: 0, ram: 0, disk: 0 }; }
    if (reduced) {
      this.vel = { gpu: 0, ram: 0, disk: 0 };
      this.springing = false;
      for (const t of TIERS) this.rot[t] = (idle ? this.focus?.[t] : undefined) ?? this.rotT[t];
      return;
    }
    if (idle && (this.focus || this.springing)) {
      // Lining a session up (and returning after): a damped spring, so the ring overshoots a little and rebounds before it settles.
      this.springing = true;
      let n = Math.max(1, Math.ceil(dt / 0.008)), h = Math.min(dt, 0.05) / n, still = true;
      while (n-- > 0) {
        for (const t of TIERS) {
          const err = (this.focus?.[t] ?? this.rotT[t]) - this.rot[t];
          this.vel[t] += (SPRING_W * SPRING_W * err - 2 * SPRING_Z * SPRING_W * this.vel[t]) * h;
          this.rot[t] += this.vel[t] * h;
        }
      }
      for (const t of TIERS) if (Math.abs((this.focus?.[t] ?? this.rotT[t]) - this.rot[t]) > 1e-3 || Math.abs(this.vel[t]) > 1e-3) still = false;
      if (still && !this.focus) this.springing = false;
      return;
    }
    const k = Math.min(1, dt * 7 * this.rate);
    for (const t of TIERS) this.rot[t] += (this.rotT[t] - this.rot[t]) * k;
  }

  /** Land the piece in flight when it is due, then start the next one when the queue is free. */
  step(now: number, host: MoveHost, reduced: boolean): void {
    const a = this.active;
    if (a && now - a.t0 >= a.dial + a.fly) {
      this.ledger.addPend(a.to, a.sid, -a.tokens);
      host.land(a);
      this.active = null;
    }
    for (const w of this.waiting) w.seen ??= now;
    // Bounded backlog: the oldest waiting moves that are too many or have waited too long are settled instead of played.
    while (this.waiting.length > MAX_WAIT || (this.waiting.length > 0 && now - (this.waiting[0].seen ?? now) > LAG_MS)) {
      const w = this.waiting.shift()!;
      if (w.move) this.ledger.addHold(w.from, w.sid, -w.tokens);
      host.takeoff(w);
      this.ledger.addPend(w.to, w.sid, -w.tokens);
      host.land(w);
      this.settled++;
    }
    if (!this.active && this.waiting.length && now >= this.busyUntil) this.start(now, host, reduced);
  }

  private start(now: number, host: MoveHost, reduced: boolean): void {
    // One move at a time, never interrupted; the backlog behind it sets the speed.
    const m = this.waiting.shift()!;
    this.lagMax = Math.max(this.lagMax, now - (m.seen ?? now));
    const speed = speedFor(this.waiting.length), fast = 1 / speed;
    this.rate = speed;
    const dial = reduced ? 0 : DIAL_MS * fast, fly = reduced ? 0 : FLY_MS * fast;
    const up = m.to === "gpu";
    const inner = up ? m.from : m.to, outer = up ? m.to : m.from;
    const c0 = host.centreOf(m.from, m.sid) ?? -Math.PI / 2;
    const landing = host.landing(m, c0);
    if (up) this.rotT[inner] = nearAngle(this.rot[inner], landing + this.rot[outer] - c0);
    else this.rotT[inner] = nearAngle(this.rot[inner], c0 + this.rot[outer] - landing);
    if (m.move) this.ledger.addHold(m.from, m.sid, -m.tokens);
    host.takeoff(m);
    this.active = { ...m, t0: now, dial, fly, c0, up, inner, outer, speed };
    this.maxInFlight = Math.max(this.maxInFlight, 1);
    this.busyUntil = now + dial + fly + GAP_MS * fast;
  }

  /** Progress of the piece in flight at `now`; fixes the flight angle once the flight starts. */
  progress(now: number, reduced: boolean): { m: ActiveMove; el: number; f: number; angle: number; whole: number } | null {
    const m = this.active;
    if (!m) return null;
    const el = now - m.t0;
    const f = Math.min(1, Math.max(0, (el - m.dial) / Math.max(1, m.fly)));
    if (f > 0 && m.lock === undefined) m.lock = m.up ? this.rotT[m.inner] : this.rot[m.from];
    const frame = m.lock !== undefined ? m.lock : m.up ? this.rot[m.inner] : this.rot[m.from];
    void reduced;
    return { m, el, f, angle: m.c0 + frame, whole: Math.min(1, el / Math.max(1, m.dial + m.fly)) };
  }
}

/** "Back" ease: overshoots past the destination, then settles into its slot. */
export function backEase(f: number, reduced: boolean): number {
  if (reduced) return f;
  const c1 = 2.1, c3 = c1 + 1;
  return 1 + c3 * Math.pow(f - 1, 3) + c1 * Math.pow(f - 1, 2);
}
