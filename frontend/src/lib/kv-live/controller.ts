// Ties the poll (GET /api/kv/live), the playback timeline and the model together.
// No DOM and no timers of its own: the page calls `ingest` after each poll and
// `tick` often, with the wall clock, so the whole thing is testable with a
// fake clock.

import { FEED_MAX, WheelModel, newStats, pushTtft, type FeedItem, type Hooks, type Stats, type WheelCfg } from "./wheel-model";
import { actionsForPoll, DEFAULT_DELAY, newPollState, PlayClock, Timeline, type KvAction, type PollState } from "./playback";
import { bytesToTokens, FALLBACK_BYTES_PER_TOKEN, firstTokenOf, keyLabel, Palette, shortSession } from "./scale";
import type { KvLive, KvLiveCapacity, KvLiveEvent } from "./types";

/** An action older than this (seconds behind the playhead) is applied without animation. */
export const LATE_SECONDS = 3;

export function storeIsOn(cap: KvLiveCapacity): boolean {
  return !!cap.store && cap.store !== "off" && (cap.ram_bytes > 0 || cap.disk_bytes > 0);
}

/** The size of every tier in tokens: the GPU pool as the engine reports it, RAM and disk from their bytes at the engine's bytes per token. */
/** Pool tokens per prompt token while decoding, for the model this page was built for (Inkling's window groups: about 0.44); learned from the live figure from here on. */
export const POOL_RATIO_START = 0.44;

export function buildCfg(cap: KvLiveCapacity, poolRatio?: number): WheelCfg {
  const known = cap.bytes_per_token ?? (cap.gpu_kv_bytes && cap.gpu_kv_tokens ? cap.gpu_kv_bytes / cap.gpu_kv_tokens : null);
  const bpt = known ?? FALLBACK_BYTES_PER_TOKEN;
  // The GPU pool's size comes from the engine log; failing that, from bytes / bytes per token (estimated).
  const poolTokens = cap.gpu_kv_tokens ?? (cap.gpu_kv_bytes && bpt ? Math.round(cap.gpu_kv_bytes / bpt) : 0);
  const storeOn = storeIsOn(cap);
  // What the store keeps per token is less than the GPU holds; an older backend does not say, then the engine's figure stands in (estimated).
  const measured = cap.store_bytes_per_token != null && cap.store_bytes_per_token > 0 ? cap.store_bytes_per_token : null;
  const storeBpt = measured ?? bpt;
  return {
    gpuCap: poolTokens,
    ramCap: storeOn ? Math.round(bytesToTokens(cap.ram_bytes, storeBpt)) : 0,
    diskCap: storeOn ? Math.round(bytesToTokens(cap.disk_bytes, storeBpt)) : 0,
    bpt,
    bptEstimated: known == null,
    storeBpt,
    storeEstimated: measured == null,
    ...(poolRatio != null ? { poolRatio } : {}),
    gpus: Math.max(1, cap.gpus ?? 1),
    slots: Math.max(1, cap.max_running ?? 8),
    slotsKnown: cap.max_running != null,
    gpuEstimated: cap.gpu_kv_tokens == null,
    storeOn,
  };
}

export class KvLiveController {
  model: WheelModel | null = null;
  readonly clock: PlayClock;
  readonly timeline = new Timeline();
  cursor: string | null = null;
  private poll: PollState = newPollState();
  private feed: FeedItem[] = [];
  private stats: Stats = newStats();
  readonly palette = new Palette();
  private sig = "";
  /** true: what is shown is a remembered snapshot, not yet confirmed by a live poll. */
  stale = false;
  /** true: the backend sent a backfill (even an empty one), so an empty feed means no requests in the last 24 h. */
  backfilled = false;

  constructor(private hooks: Hooks, delay = DEFAULT_DELAY, private poolRatio?: number) {
    this.clock = new PlayClock(delay);
  }

  dispose(): void {
    this.model?.dispose();
  }

  private ensureModel(cap: KvLiveCapacity): WheelModel {
    const cfg = buildCfg(cap, this.poolRatio);
    // Only a different GPU pool or a store switched on/off is a different engine: rebuild. Any other change (the store's bytes per
    // token is measured and moves from poll to poll, so RAM and disk sizes move with it) updates the sizes in place: rebuilding wiped
    // every session, so arcs vanished from the ring right after a request.
    const shape = `${cfg.gpuCap}|${cfg.storeOn}|${cfg.slots}`;
    if (!this.model || shape !== this.sig) {
      this.model?.dispose();
      this.sig = shape;
      this.model = new WheelModel(cfg, this.hooks, { feed: this.feed, stats: this.stats, palette: this.palette });
    } else if (JSON.stringify(cfg) !== JSON.stringify(this.model.cfg)) {
      this.model.cfg = cfg;
    }
    return this.model;
  }

  /**
   * Paint a remembered snapshot as a static picture: every event in it is history (nothing replays), there is no running
   * request and no cursor, so the first live poll is a first call. The next `ingest` replaces it without replaying anything.
   */
  paintCached(resp: KvLive, wallMs: number): void {
    this.ingest({ ...resp, running: [], now: resp.now + 3600 }, wallMs);
    this.cursor = null;
    this.stale = true;
  }

  /** A poll came back. The first one is shown at once; later ones play back `delay` seconds late. */
  ingest(resp: KvLive, wallMs: number): void {
    if (this.stale) {
      // The first live poll after a cached picture: start the bookkeeping over (feed and totals are rebuilt from this answer),
      // keep the model so the arcs ease to the live figures instead of vanishing and regrowing.
      this.stale = false;
      this.poll = newPollState();
      this.feed.length = 0;
      Object.assign(this.stats, newStats());
      this.clock.reset();
    }
    const first = !this.clock.ready;
    this.clock.sync(resp.now, wallMs);
    this.cursor = resp.cursor;
    let actions = actionsForPoll(resp, this.poll);
    if (first) {
      const head = this.clock.playhead(wallMs);
      const model = this.ensureModel(resp.capacity);
      this.backfilled = resp.backfill !== undefined;
      // The last finished requests from before the page opened: the Requests card and the source mix only, oldest first so the newest ends on top.
      for (const ev of [...(resp.backfill ?? [])].sort((x, y) => x.ended - y.ended)) this.addHistory(ev, true);
      const history = new Set<string>();
      for (const a of actions) if (a.kind === "end" && a.ev.ended <= head) history.add(a.ev.request_id);
      // Sessions seen in the history come first, so the exact totals land on them rather than on "earlier" sessions.
      for (const ev of [...resp.events].sort((x, y) => x.ended - y.ended)) if (history.has(ev.request_id)) { this.addHistory(ev); model.seed(ev); }
      model.seedRecent(resp.recent ?? [], resp.engine_started ?? null, resp.tiers.gpu_used_tokens ?? 0);
      model.applyTotals(resp, resp.now, false);
      actions = actions.filter(
        (a) => a.kind !== "totals" && !((a.kind === "start" || a.kind === "decode" || a.kind === "end") && history.has(a.ev.request_id)),
      );
      this.hooks.changed();
    }
    this.timeline.add(actions);
  }

  /** An event that finished before the page opened: it shows in the feed and totals and sits idle on the wheel. `backfill`: older, shown with its age only. */
  private addHistory(ev: KvLiveEvent, backfill = false): void {
    const known = ev.served_known !== false;
    const sv = known ? ev.served : { gpu: 0, ram: 0, disk: 0, computed: ev.prompt_tokens };
    const st = this.stats;
    st.gpu += sv.gpu; st.ram += sv.ram; st.ssd += sv.disk; st.comp += sv.computed;
    st.reqs++;
    pushTtft(st, Math.max(0, firstTokenOf(ev) - ev.started));
    this.feed.unshift({
      id: ev.request_id, t: ev.started, label: shortSession(ev.session), color: this.palette.colorOf(ev.session), key: keyLabel(ev.key),
      turn: 0, prompt: ev.prompt_tokens, gpu: sv.gpu, ram: sv.ram, disk: sv.disk, computed: sv.computed,
      ttft: Math.max(0, firstTokenOf(ev) - ev.started), known, ...(backfill ? { backfill: true } : {}),
    });
    if (this.feed.length > FEED_MAX) this.feed.length = FEED_MAX;
  }

  /** Play whatever is due at this wall-clock time. */
  tick(wallMs: number): void {
    if (!this.clock.ready) return;
    const head = this.clock.playhead(wallMs);
    const due = this.timeline.takeDue(head);
    for (const a of due) this.play(a, head);
    this.model?.advance(head);
  }

  private play(a: KvAction, head: number): void {
    const late = head - a.at > LATE_SECONDS;
    if (a.kind === "totals") {
      this.ensureModel(a.snap.capacity).applyTotals(a.snap, a.at);
      return;
    }
    const m = this.model;
    if (!m) return;
    switch (a.kind) {
      case "run": m.run(a.req, a.at); break;
      case "gone": m.gone(a.requestId, a.at); break;
      case "start": m.start(a.ev, a.at, head, !late); break;
      case "decode": m.decode(a.ev, a.at, !late); break;
      case "end": m.end(a.ev, a.at, !late); break;
    }
  }
}
