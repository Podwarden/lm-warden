"use client";

// The KV Cache Store page body (GET /api/kv/live, admin only).
//
// One canvas, the "wheel": the GPU KV pool as the outer ring, the store's RAM as the middle
// ring and the store's disk as the centre disc, every session an arc sized by its tokens.
// Requests play back `delay` seconds after they happened (5, 10 or 15; the choice is
// remembered per viewer). Tokens that change tier travel as physical pieces, one at a time.
//
// Exact: the tier totals, and per request where its prompt tokens came from.
// Estimated: which session owns which part of a tier.

import { useEffect, useMemo, useReducer, useRef, useState, type CSSProperties } from "react";

import { authFetchJSON } from "@/lib/auth-fetch";
import { KvLiveController, POOL_RATIO_START } from "@/lib/kv-live/controller";
import { fmtGiB, fmtK } from "@/lib/kv-live/scale";
import type { KvLive } from "@/lib/kv-live/types";
import { hitTest, readTheme, WheelPainter, type HitResult } from "@/lib/kv-live/wheel-draw";
import { nextHover, progressText, UNOWNED_SID } from "@/lib/kv-live/wheel-math";
import { newest, RISK_LINE, type Hooks, type Sess, type WheelModel } from "@/lib/kv-live/wheel-model";
import { readSnapshot, saveSnapshot } from "@/lib/kv-live/cache";
import "./kv-live.css";

export const KV_LIVE_POLL_MS = 2000;

export type FetchLive = (after: string | null) => Promise<KvLive>;

const defaultFetch: FetchLive = (after) =>
  authFetchJSON<KvLive>(`/api/kv/live${after ? `?after=${encodeURIComponent(after)}` : ""}`);

/** Playback runs this many seconds behind live: one poll interval, plus the request time and a margin, so the next poll has landed
 *  before its events are due (3 s at the 2 s poll). */
export const playDelay = (pollMs: number) => Math.ceil(pollMs / 1000) + 1;

const COLLAPSE_KEY = "lmw.kvstore.collapsed";

/** The viewer's choice of the compact corner cards (default: expanded); unreadable storage means the default. */
export function readCollapsed(): boolean {
  try {
    return window.localStorage.getItem(COLLAPSE_KEY) === "1";
  } catch {
    return false;
  }
}

function saveCollapsed(v: boolean) {
  try {
    window.localStorage.setItem(COLLAPSE_KEY, v ? "1" : "0");
  } catch {
    /* private window or blocked storage: the choice just is not remembered */
  }
}

const reducedMotion = () => typeof window !== "undefined" && !!window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;

export interface KvLiveViewProps {
  fetchLive?: FetchLive;
  pollMs?: number;
  /** Wall clock in ms (tests inject a fake one). */
  clock?: () => number;
}

interface Tip {
  x: number;
  y: number;
  hit: HitResult;
}

export function KvLiveView({ fetchLive = defaultFetch, pollMs = KV_LIVE_POLL_MS, clock = Date.now }: KvLiveViewProps) {
  const [, bump] = useReducer((n: number) => n + 1, 0);
  const [follow, setFollow] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [tip, setTip] = useState<Tip | null>(null);
  const rootRef = useRef<HTMLDivElement>(null);
  const boxRef = useRef<HTMLDivElement>(null);
  const cvRef = useRef<HTMLCanvasElement>(null);
  const ctrlRef = useRef<KvLiveController | null>(null);
  const painterRef = useRef<WheelPainter | null>(null);
  const hoverRef = useRef<string | null>(null);
  const hoverAt = useRef(0);
  const [collapsed, setCollapsed] = useState(false);
  useEffect(() => { setCollapsed(readCollapsed()); }, []);
  const setFold = (v: boolean) => { setCollapsed(v); saveCollapsed(v); };
  const lastSave = useRef(0);
  const followRef = useRef<string | null>(null);
  const clockRef = useRef(clock);
  clockRef.current = clock;
  followRef.current = follow;

  const hooks = useMemo<Hooks>(
    () => ({ changed: () => bump(), animate: () => !reducedMotion() && !document.hidden }),
    [],
  );

  // The controller lives as long as the page; the poll and the playback tick drive it.
  useEffect(() => {
    const ctrl = new KvLiveController(hooks, playDelay(pollMs), POOL_RATIO_START);
    ctrlRef.current = ctrl;
    // Paint the last snapshot at once (static, marked "updating…"); the first live poll replaces it without replaying anything.
    const remembered = readSnapshot(Date.now());
    if (remembered) { try { ctrl.paintCached(remembered, clockRef.current()); bump(); } catch { /* an unusable snapshot is ignored */ } }
    let stopped = false;
    let poll: ReturnType<typeof setTimeout> | undefined;
    // One poll loop at a time: coming back to the tab starts a new generation and the older loop ends when its request returns
    // (otherwise every tab switch left one more loop polling and ingesting for good).
    let gen = 0;
    const run = async (g: number) => {
      if (stopped || g !== gen) return;
      if (!document.hidden) {
        try {
          const resp = await fetchLive(ctrl.cursor);
          if (stopped || g !== gen) return;
          ctrl.ingest(resp, clockRef.current());
          setError(null);
          if (Date.now() - lastSave.current > 5000) { lastSave.current = Date.now(); saveSnapshot(resp, Date.now()); }
        } catch (e) {
          if (!stopped && g === gen) setError(e instanceof Error ? e.message : "request failed");
        }
      }
      if (!stopped && g === gen) poll = setTimeout(() => void run(g), pollMs);
    };
    void run(gen);
    const tick = setInterval(() => ctrl.tick(clockRef.current()), 250);
    const onVisible = () => {
      if (!document.hidden) { if (poll) clearTimeout(poll); gen++; void run(gen); }
    };
    document.addEventListener("visibilitychange", onVisible);
    return () => {
      stopped = true;
      if (poll) clearTimeout(poll);
      clearInterval(tick);
      document.removeEventListener("visibilitychange", onVisible);
      ctrl.dispose();
      ctrlRef.current = null;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [hooks, fetchLive, pollMs]);

  const ctrl = ctrlRef.current;
  const m = ctrl?.model ?? null;
  const snap = m?.totals ?? null;
  const loaded = !!m && !!snap;
  const showWheel = !!m && !!snap && m.cfg.gpuCap > 0;
  // The canvas is there from the first frame (empty rings before any data); only a loaded model without a GPU pool has none.
  const canvasOn = !loaded || showWheel;

  // The canvas: sized to its box (devicePixelRatio aware), repainted every frame.
  useEffect(() => {
    const box = boxRef.current, cv = cvRef.current;
    if (!canvasOn || !box || !cv) return;
    let ctx: CanvasRenderingContext2D | null = null;
    try { ctx = cv.getContext("2d"); } catch { ctx = null; }
    if (!ctx) return;
    const painter = new WheelPainter(cv, ctx, () => ctrlRef.current?.model ?? null, box);
    painterRef.current = painter;
    const size = () => {
      const r = box.getBoundingClientRect();
      painter.resize(Math.max(1, r.width), Math.max(1, r.height), window.devicePixelRatio || 1);
    };
    size();
    const ro = typeof ResizeObserver !== "undefined" ? new ResizeObserver(size) : null;
    ro?.observe(box);
    window.addEventListener("resize", size);
    let raf = 0, last = performance.now(), n = 0;
    const frame = (now: number) => {
      const dt = Math.min(0.2, (now - last) / 1000);
      last = now;
      const c = ctrlRef.current;
      if (c) c.tick(clockRef.current());
      painter.reduced = reducedMotion();
      painter.hot = hoverRef.current ?? followRef.current;
      if (n++ % 30 === 0) painter.theme = readTheme(box);
      c?.model?.frame(now, dt, painter.reduced);
      painter.draw(now);
      raf = requestAnimationFrame(frame);
    };
    raf = requestAnimationFrame(frame);
    return () => {
      cancelAnimationFrame(raf);
      ro?.disconnect();
      window.removeEventListener("resize", size);
      painterRef.current = null;
    };
  }, [canvasOn, loaded]);

  // The page is a full-bleed overlay under the app's top nav: measure where the nav ends, and keep the page itself from scrolling.
  useEffect(() => {
    const place = () => {
      const nav = document.querySelector("body header"), el = rootRef.current;
      if (el) el.style.setProperty("--kvl-top", `${Math.max(0, Math.round(nav?.getBoundingClientRect().bottom ?? 0))}px`);
    };
    place();
    window.addEventListener("resize", place);
    const prev = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    return () => { window.removeEventListener("resize", place); document.body.style.overflow = prev; };
  }, [loaded]);

  const onLeave = () => { hoverRef.current = null; setTip(null); };
  // Safety net: the pointer going anywhere that is not the canvas (a card, the nav, outside the window) clears hover, tooltip and dimming at once.
  useEffect(() => {
    const away = (e: Event) => { if (e.target !== cvRef.current && (hoverRef.current !== null)) { hoverRef.current = null; setTip(null); } };
    const out = () => { hoverRef.current = null; setTip(null); };
    window.addEventListener("mousemove", away);
    window.addEventListener("blur", out);
    document.documentElement.addEventListener("mouseleave", out);
    return () => { window.removeEventListener("mousemove", away); window.removeEventListener("blur", out); document.documentElement.removeEventListener("mouseleave", out); };
  }, []);
  const onMove = (e: React.MouseEvent) => {
    const p = painterRef.current, box = boxRef.current, m = ctrlRef.current?.model;
    if (!p || !box || !m) return;
    const r = box.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top;
    const hit = hitTest(m, p.g, x, y);
    // Lining a session up turns the rings under the pointer: the hovered session is held briefly; empty space always clears.
    const now = performance.now(), prev = hoverRef.current, next = nextHover(prev, hit?.sid ?? null, p.turning, now - hoverAt.current);
    if (next !== prev) hoverAt.current = now;
    hoverRef.current = next;
    setTip(hit ? { x: Math.max(0, Math.min(r.width - 250, x + 14)), y: Math.max(0, Math.min(r.height - 120, y + 14)), hit } : null);
  };
  


  if (!m || !snap) {
    return (
      <div className="kvl" data-testid="kv-live" ref={rootRef}>
        <div className="kvl-stage" ref={boxRef} data-testid="kv-wheel">
          <canvas ref={cvRef} role="img" aria-label="KV cache wheel, loading" onMouseLeave={onLeave} />
        </div>
        <div className="kvl-card kvl-tl">
          <h1>KV Cache Store<span className="kvl-tag">live</span></h1>
          <p className="kvl-warn kvl-gap" role={error ? "alert" : "status"}>
            {error ? `Cannot read the live KV cache data: ${error}` : "Loading the live KV cache…"}
          </p>
        </div>
      </div>
    );
  }

  const cfg = m.cfg, cap = snap.capacity, tiers = snap.tiers;
  // used null: the store is on but its daemon is silent, so the figure is unknown, not 0.
  const exactUse = (t: { used: number | null; dead: number | null }, capBytes: number) =>
    t.used == null
      ? `— of ${fmtGiB(capBytes)}`
      : `${fmtGiB(t.used)} of ${fmtGiB(capBytes)}${t.dead ? ` · ${fmtGiB(t.dead)} waiting to be cleared` : ""}`;
  const chips = m.chips();
  const runs = chips.filter((s) => newest(s));

  return (
    <div className="kvl" data-testid="kv-live" data-collapsed={collapsed ? "true" : "false"} ref={rootRef}>
      {/* The wheel is the page; the cards below float over its corners (stacked under it on a phone). */}
      <div className="kvl-stage" ref={boxRef} data-testid="kv-wheel">
        {showWheel ? (
          <>
            <canvas
              ref={cvRef}
              role="img"
              aria-label={`KV cache wheel: GPU pool ${fmtK(m.sum("gpu"))} of ${fmtK(cfg.gpuCap)} tokens, ${m.running()} of ${cfg.slots} requests running`}
              onMouseMove={onMove}
              onMouseLeave={onLeave}
            />
            {tip && <Tip m={m} tip={tip} />}
          </>
        ) : (
          <p className="kvl-warn kvl-nomodel" data-testid="kv-no-model">No model is loaded, so there is no GPU KV cache to show.</p>
        )}
      </div>

      <div className="kvl-card kvl-tl">
        <h1>KV Cache Store<span className="kvl-tag">live</span></h1>
        <div className="kvl-dim2">{cap.model || "no model"}</div>
        <div className="kvl-dim2" data-testid="kv-running-count">{m.running()} of {cfg.slots} running</div>
        <div className="kvl-clock" data-testid="kv-clock">
          {error ? "connection lost, retrying" : ctrl?.stale ? "updating…" : `${playDelay(pollMs)} s behind live`}
        </div>
      </div>

      {runs.length > 0 && (
        <section className="kvl-card kvl-runs-card" aria-label="Running now">
          <b>Running now</b>
          <ul className="kvl-runs" data-testid="kv-running">
            {runs.map((s) => <li key={s.id} style={{ "--c": s.color } as CSSProperties}>{runText(s)}</li>)}
          </ul>
        </section>
      )}

      {/* Collapsed: the legend and the Requests card are hidden, the totals card is only its bar; this button (and the bar) bring them back. */}
      <button type="button" className="kvl-expand" aria-expanded={!collapsed} aria-label="Show details" title="Show details" onClick={() => setFold(false)}>
        i
      </button>
      <section className="kvl-card kvl-tr" aria-label="Tiers" onClick={() => setFold(true)} title="Click to hide the details">
        <button
          type="button"
          className="kvl-fold"
          aria-expanded={!collapsed}
          aria-label="Hide details"
          title="Hide details"
          onClick={(e) => { e.stopPropagation(); setFold(true); }}
        >
          ×
        </button>
        {showWheel && (
          <span className="kvl-use" data-testid="kv-use-gpu">
            <b>Outer ring</b> GPU KV pool · {cap.gpu_kv_tokens != null ? `${cap.gpu_kv_tokens.toLocaleString("en-US")} tokens` : `about ${cfg.gpuCap.toLocaleString("en-US")} tokens (estimated)`}
            {cfg.gpus > 1 ? ` · split across ${cfg.gpus} GPUs` : ""}
          </span>
        )}
        {showWheel && <span className="kvl-dim2">Each session keeps its place; new ones take free space</span>}
        {cfg.storeOn ? (
          <>
            <span className="kvl-use kvl-gap"><b>Middle ring</b> store RAM · <span data-testid="kv-use-ram">{exactUse(tiers.ram, cap.ram_bytes)}</span></span>
            {cap.disk_bytes > 0 && (
              <span className="kvl-use"><b>Centre</b> store SSD · <span data-testid="kv-use-disk">{exactUse(tiers.disk, cap.disk_bytes)}</span></span>
            )}
            <span className="kvl-dim2 kvl-gap">
              Each ring has its own scale: a full circle is that tier&apos;s capacity. Inner rings turn to line a session up with its place on the outer ring; evicted
              cache descends, reloaded cache ascends. Shadow: in a tier under 30% free, its oldest idle sessions sink into shadow the nearer
              they are to being pushed out.
            </span>
            <span className="kvl-dim2 kvl-lowprio" data-testid="kv-scale">
              {cfg.bptEstimated ? "Tokens estimated at 85,000 bytes each" : `${Math.round(cfg.bpt).toLocaleString("en-US")} bytes per token`}
              {cfg.storeEstimated === false && cfg.storeBpt ? ` (${Math.round(cfg.storeBpt).toLocaleString("en-US")} in the store)` : ""}
              {" · "}{cfg.slotsKnown ? `up to ${cfg.slots} running at a time` : "running limit unknown (8 shown)"}
            </span>
          </>
        ) : (
          <p className="kvl-warn kvl-gap" data-testid="kv-store-off">
            The KV cache store is off for the loaded model, so only its GPU cache is shown. Turn it on in the model&apos;s settings to
            keep sessions in RAM and on disk.
          </p>
        )}
        <div className="kvl-legend">
          <span style={{ "--c": "var(--kvl-gpu)" } as CSSProperties}>computed (prefill)</span>
          <span style={{ "--c": "var(--kvl-ram)" } as CSSProperties}>saved GPU → RAM</span>
          <span style={{ "--c": "var(--kvl-ssd)" } as CSSProperties}>spilled RAM → SSD</span>
          <span style={{ "--c": "var(--kvl-ok)" } as CSSProperties}>loaded back to the GPU</span>
          <span style={{ "--c": "var(--kvl-bad)" } as CSSProperties}>dropped</span>
        </div>
      </section>

      <section className="kvl-card kvl-bl" aria-label="Requests">
        <b>Requests</b>
        <div className="kvl-feed" data-testid="kv-feed">
          {m.feed.length === 0 && <span className="kvl-dim2">{ctrl?.backfilled ? "No requests in the last 24 h" : "No requests yet."}</span>}
          {m.feed.map((f) => (
            <div key={f.id} className="kvl-ev" style={{ "--c": f.color } as CSSProperties}>
              {f.backfill && <><span className="t" data-testid="kv-ago">{ago(snap.now - f.t)}</span>{" "}</>}
              <b>{f.label}</b>{" "}
              <span className="src">{f.key}</span>
              {f.turn > 0 && <> turn {f.turn}</>} · {fmtK(f.prompt)} tokens
              <br />
              <span className="src">
                {[
                  f.gpu > 0 && <span key="g" style={{ color: "var(--kvl-ok)" }}>{fmtK(f.gpu)} from VRAM</span>,
                  f.ram > 0 && <span key="r" style={{ color: "var(--kvl-ram)" }}>{fmtK(f.ram)} from RAM</span>,
                  f.disk > 0 && <span key="d" style={{ color: "var(--kvl-ssd)" }}>{fmtK(f.disk)} from SSD</span>,
                  f.computed > 0 && <span key="c" style={{ color: "var(--kvl-gpu)" }}>{fmtK(f.computed)} {f.known ? "computed" : "computed (sources unknown)"}</span>,
                ].filter(Boolean).flatMap((x, k) => (k ? [" · ", x] : [x]))}
                {" · "}first token {f.ttft.toFixed(1)} s
              </span>
              <SourceBar gpu={f.gpu} ram={f.ram} disk={f.disk} computed={f.computed} />
            </div>
          ))}
        </div>
      </section>

      <Totals m={m} chips={chips} follow={follow} onFollow={(id) => setFollow((cur) => (cur === id ? null : id))} collapsed={collapsed} onExpand={() => setFold(false)} />
    </div>
  );
}

/** Where one prompt came from, as a thin split bar: VRAM, RAM, SSD, computed. */
function SourceBar({ gpu, ram, disk, computed }: { gpu: number; ram: number; disk: number; computed: number }) {
  const tot = gpu + ram + disk + computed;
  if (tot <= 0) return null;
  const w = (n: number) => `${(100 * n) / tot}%`;
  return (
    <span className="kvl-srcbar" aria-hidden="true">
      <i style={{ width: w(gpu), background: "var(--kvl-ok)" }} />
      <i style={{ width: w(ram), background: "var(--kvl-ram)" }} />
      <i style={{ width: w(disk), background: "var(--kvl-ssd)" }} />
      <i style={{ width: w(computed), background: "var(--kvl-gpu)" }} />
    </span>
  );
}

/** "18 min ago": how long before the page's server time a request started. */
export function ago(sec: number): string {
  const s = Math.max(0, Math.round(sec));
  if (s < 60) return `${s} s ago`;
  if (s < 3600) return `${Math.round(s / 60)} min ago`;
  if (s < 86400) return `${Math.round(s / 3600)} h ago`;
  return `${Math.round(s / 86400)} d ago`;
}

function runText(s: Sess): string {
  const q = newest(s);
  if (!q) return "";
  return `${s.label} · ${s.key} · ${progressText(q.phase, q.prefilled, q.comp, q.gen, fmtK)}`;
}

function Totals({ m, chips, follow, onFollow, collapsed, onExpand }: { m: WheelModel; chips: Sess[]; follow: string | null; onFollow: (id: string) => void; collapsed: boolean; onExpand: () => void }) {
  const st = m.stats;
  const tot = st.gpu + st.ram + st.ssd + st.comp || 1;
  const pct = (x: number) => (100 * x) / tot;
  const t = st.ttft.slice().sort((a, b) => a - b);
  const med = t.length ? t[Math.floor(t.length / 2)] : 0;
  const diff = (k: keyof NonNullable<typeof st.cur>): number | null => {
    const a = st.cur?.[k], b = st.base?.[k];
    return a == null || b == null ? null : Math.max(0, a - b);
  };
  const w = diff("disk_bytes_written"), r = diff("disk_bytes_read"), ev = diff("ram_evictions");
  const extra = [
    m.cfg.storeOn && w != null && `spilled to SSD ${fmtGiB(w)}`,
    m.cfg.storeOn && r != null && `read back ${fmtGiB(r)}`,
    m.cfg.storeOn && ev != null && `${ev} RAM evictions`,
    `${st.gpuEvicted} GPU evictions`,
  ].filter(Boolean).join(" · ");
  return (
    <section className="kvl-card kvl-br" aria-label="Totals">
      <div className="kvl-fade" data-testid="kv-totals-head"><b>Where prompt tokens came from</b></div>
      {(() => {
        const bar = (
          <div className="kvl-mix" aria-hidden="true">
            <i style={{ width: `${pct(st.gpu)}%`, background: "var(--kvl-ok)" }} />
            <i style={{ width: `${pct(st.ram)}%`, background: "var(--kvl-ram)" }} />
            <i style={{ width: `${pct(st.ssd)}%`, background: "var(--kvl-ssd)" }} />
            <i style={{ width: `${pct(st.comp)}%`, background: "var(--kvl-gpu)" }} />
          </div>
        );
        return collapsed ? (
          <button type="button" className="kvl-barbtn" aria-expanded={false} aria-label="Show details" title="Show details" onClick={onExpand}>
            {bar}
          </button>
        ) : bar;
      })()}
      <div className="kvl-fade" data-testid="kv-totals">
        VRAM <b style={{ color: "var(--kvl-ok)" }}>{pct(st.gpu).toFixed(0)} %</b> · RAM <b style={{ color: "var(--kvl-ram)" }}>{pct(st.ram).toFixed(0)} %</b> · SSD{" "}
        <b style={{ color: "var(--kvl-ssd)" }}>{pct(st.ssd).toFixed(0)} %</b> · computed <b style={{ color: "var(--kvl-gpu)" }}>{pct(st.comp).toFixed(0)} %</b>
        <span className="kvl-dim2 kvl-gap">median first token {med.toFixed(1)} s · {st.reqs} requests</span>
        <span className="kvl-dim2 kvl-lowprio">{extra}</span>
        <span className="kvl-dim2" data-testid="kv-exact-note">
          Tier totals and per-request sources are exact; which session owns which part of a tier is estimated.
        </span>
      </div>
      {chips.length > 0 && (
        <div className="kvl-sessions" aria-label="Sessions (click one to follow it)">
          {chips.map((s) => (
            <button key={s.id} type="button" className="kvl-chip" aria-pressed={follow === s.id} onClick={() => onFollow(s.id)}>
              <i style={{ background: s.color }} />
              {s.label}
              <span style={{ color: "var(--kvl-dim)" }}>{s.key.split("-")[0]}</span>
            </button>
          ))}
        </div>
      )}
    </section>
  );
}

/** The tooltip of the arc under the pointer: the session, its tokens in every tier and its state. */
export function Tip({ m, tip }: { m: WheelModel; tip: Tip }) {
  if (tip.hit.sid === UNOWNED_SID) {
    return (
      <div className="kvl-tip" role="tooltip" style={{ left: tip.x, top: tip.y }}>
        <b>GPU pool</b><br />held by the engine, no request running ({fmtK(m.unowned)} pool tokens)
      </div>
    );
  }
  const s = m.sessions.get(tip.hit.sid);
  if (!s) return null;
  const d = m.describe(s, tip.hit.tier);
  const where = tip.hit.tier === "gpu" ? "GPU pool" : tip.hit.tier === "ram" ? "store RAM" : "store SSD";
  return (
    <div className="kvl-tip" role="tooltip" style={{ left: tip.x, top: tip.y }}>
      <b>{where}</b><br />
      <b style={{ color: s.color }}>{s.label}</b> · {s.key}<br />
      {m.poolUnits() ? (
        <>{fmtK(s.ctx || d.gpu + d.ram + d.disk)} prompt · holds {fmtK(d.gpu)} pool tokens · RAM {fmtK(d.ram)} · SSD {fmtK(d.disk)}</>
      ) : (
        <>{fmtK(s.ctx || d.gpu + d.ram + d.disk)} tokens · GPU {fmtK(d.gpu)} · RAM {fmtK(d.ram)} · SSD {fmtK(d.disk)}</>
      )}<br />
      {s.pseudo ? "older session, placement estimated · " : ""}{d.state}
      {d.risk && (
        <><br /><span className="kvl-risk">near the front of the {RISK_LINE[d.risk.tier]} line ({Math.round(d.risk.share * 100)} %)</span></>
      )}
    </div>
  );
}
