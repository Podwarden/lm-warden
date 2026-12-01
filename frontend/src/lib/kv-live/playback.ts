// Playback of the live feed: every request is shown `delay` seconds after it
// happened, so the animation is smooth and the timings are real.
//
//   start      at started      (slot taken, chunks loaded or computed)
//   decode     at first_token  (prefill is over; the store saves new blocks)
//   end        at ended        (slot freed)
//   totals     at the poll's now (the exact tier totals; the rings follow them)
//
// All times are server unix seconds; the page's clock is aligned to the
// server's `now` of each poll.

import { firstTokenOf } from "./scale";
import type { KvLive, KvLiveEvent, KvLiveRunning } from "./types";

export const DEFAULT_DELAY = 3;

export type KvAction =
  | { at: number; kind: "run"; req: KvLiveRunning }
  | { at: number; kind: "start" | "decode" | "end"; ev: KvLiveEvent }
  | { at: number; kind: "totals"; snap: KvLive }
  | { at: number; kind: "gone"; requestId: string };

/** What the poller remembers between polls. */
export interface PollState {
  seen: Set<string>;
  running: Map<string, KvLiveRunning>;
}

export function newPollState(): PollState {
  return { seen: new Set(), running: new Map() };
}

const SEEN_MAX = 2000;

/** The actions one poll adds to the timeline (events already seen are skipped). */
export function actionsForPoll(resp: KvLive, state: PollState): KvAction[] {
  const out: KvAction[] = [];
  const evIds = new Set(resp.events.map((e) => e.request_id));
  for (const ev of resp.events) {
    if (state.seen.has(ev.request_id)) continue;
    state.seen.add(ev.request_id);
    out.push({ at: ev.started, kind: "start", ev });
    out.push({ at: firstTokenOf(ev), kind: "decode", ev });
    out.push({ at: ev.ended, kind: "end", ev });
  }
  if (state.seen.size > SEEN_MAX) {
    const keep = [...state.seen].slice(-SEEN_MAX / 2);
    state.seen = new Set(keep);
  }
  const now = new Map<string, KvLiveRunning>();
  for (const r of resp.running) {
    now.set(r.request_id, r);
    if (!state.running.has(r.request_id) && !state.seen.has(r.request_id)) out.push({ at: r.started, kind: "run", req: r });
  }
  // A request that was running and neither runs nor finished any more was cancelled.
  for (const id of state.running.keys()) if (!now.has(id) && !evIds.has(id)) out.push({ at: resp.now, kind: "gone", requestId: id });
  state.running = now;
  out.push({ at: resp.now, kind: "totals", snap: resp });
  return out;
}

/** The playhead: server time minus the delay, frozen while paused. */
export class PlayClock {
  delay: number;
  private offset: number | null = null;
  private pausedAt: number | null = null;
  private pausedTotal = 0;

  constructor(delay = DEFAULT_DELAY) {
    this.delay = delay;
  }

  /** Align to the server's clock (called with each poll). */
  sync(serverNow: number, wallMs: number): void {
    const o = serverNow - wallMs / 1000;
    this.offset = this.offset === null ? o : this.offset + (o - this.offset) * 0.3;
  }

  /** Forget the alignment: the next sync starts afresh (the first poll after a cached picture). */
  reset(): void {
    this.offset = null;
  }

  get ready(): boolean {
    return this.offset !== null;
  }

  get paused(): boolean {
    return this.pausedAt !== null;
  }

  pause(wallMs: number): void {
    if (this.pausedAt === null) this.pausedAt = wallMs;
  }

  resume(wallMs: number): void {
    if (this.pausedAt !== null) this.pausedTotal += (wallMs - this.pausedAt) / 1000;
    this.pausedAt = null;
  }

  /** Server time up to which the feed has been played back. */
  playhead(wallMs: number): number {
    const at = this.pausedAt ?? wallMs;
    return at / 1000 + (this.offset ?? 0) - this.delay - this.pausedTotal;
  }
}

export const TIMELINE_MAX = 5000;

/** Actions waiting for their time; takes them out in time order (ties: as added). */
export class Timeline {
  private items: { a: KvAction; n: number }[] = [];
  private n = 0;

  add(actions: KvAction[]): void {
    for (const a of actions) this.items.push({ a, n: this.n++ });
    this.items.sort((x, y) => x.a.at - y.a.at || x.n - y.n);
    // A hard cap: a page left far behind its feed plays the newest actions only.
    if (this.items.length > TIMELINE_MAX) this.items.splice(0, this.items.length - TIMELINE_MAX);
  }

  get size(): number {
    return this.items.length;
  }

  takeDue(playhead: number): KvAction[] {
    let k = 0;
    while (k < this.items.length && this.items[k].a.at <= playhead) k++;
    return this.items.splice(0, k).map((x) => x.a);
  }
}
