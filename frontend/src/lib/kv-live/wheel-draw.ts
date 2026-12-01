// The canvas painter of the KV wheel: the mockup's look and motion, fed by a WheelModel.
// Everything it needs to decide (order, risk, landing, queue) lives in the pure modules; this file only draws.

import { backEase, TAU, type Tier } from "./moves";
import { MOVE_COLORS, newest, type Sess, type WheelModel } from "./wheel-model";
import { UNOWNED_SID, funnelLines, fitHead, fitLabel, layoutLabels, progressText } from "./wheel-math";
import { fmtK, gibNum } from "./scale";

/** Ring bands as fractions of the wheel radius R. The centre disc is a pie. */
export const RING: Record<Tier, [number, number]> = { gpu: [0.87, 1.0], ram: [0.66, 0.82], disk: [0, 0.6] };
const FLY_BAND: Record<Tier, [number, number]> = { gpu: [0.87, 1.0], ram: [0.66, 0.82], disk: [0.42, 0.58] };
/** Room needed beside the wheel for a label to be drawn on the canvas. */
const LABEL_ROOM = 150;
const DEPTH: Record<Tier, number> = { gpu: 1, ram: 0.85, disk: 0.7 };

export interface Theme {
  bg: string;
  trackIn: string;
  trackOut: string;
  trackShadow: string;
  sep: string;
  textStrong: string;
  dark: boolean;
}

type RGB = [number, number, number];
const rgb = (c: RGB, a = 1) => `rgba(${Math.round(c[0])},${Math.round(c[1])},${Math.round(c[2])},${a})`;
const mix = (a: RGB, b: RGB, t: number): RGB => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];

function token(el: Element, name: string, fallback: RGB): RGB {
  try {
    const v = getComputedStyle(el).getPropertyValue(name).trim().split(/[\s,]+/).map(Number);
    if (v.length >= 3 && v.every((n) => Number.isFinite(n))) return [v[0], v[1], v[2]];
  } catch { /* no styles (tests) */ }
  return fallback;
}

/** The canvas colours, derived from the app's design tokens so both themes read well. */
export function readTheme(el: Element): Theme {
  const page = token(el, "--chat-page", [18, 14, 8]), fg = token(el, "--chat-fg", [236, 229, 216]);
  const dark = (0.2126 * page[0] + 0.7152 * page[1] + 0.0722 * page[2]) / 255 < 0.5;
  return {
    bg: rgb(page),
    trackIn: rgb(dark ? mix(page, [0, 0, 0], 0.4) : mix(page, fg, 0.16)),
    trackOut: rgb(dark ? mix(page, [255, 255, 255], 0.07) : mix(page, fg, 0.06)),
    trackShadow: dark ? "rgba(0,0,0,.6)" : "rgba(60,40,10,.28)",
    sep: rgb(page),
    textStrong: rgb(fg),
    dark,
  };
}

export function parseHsl(c: string): { h: number; s: number; l: number } {
  const m = /hsl\(\s*([\d.]+)[\s,]+([\d.]+)%[\s,]+([\d.]+)%/.exec(c);
  return m ? { h: +m[1], s: +m[2], l: +m[3] } : { h: 30, s: 78, l: 55 };
}

const col = (s: Sess, a = 1, dl = 0) => {
  const { h, s: sat, l } = parseHsl(s.color);
  return `hsla(${h.toFixed(0)},${sat}%,${Math.max(8, Math.min(92, l + dl))}%,${a})`;
};

export interface Geometry {
  W: number;
  H: number;
  cx: number;
  cy: number;
  R: number;
}

/** The wheel as large as the area allows, leaving room at the sides for the labels. */
export function geometryFor(W: number, H: number): Geometry {
  const margin = Math.max(0, Math.min(W < 760 ? 0.05 * W : 210, W * 0.28));
  const R = Math.max(40, Math.min(H * 0.46, (W - 2 * margin) / 2 / 1.04));
  return { W, H, cx: W / 2, cy: H / 2 + 4, R };
}

export interface HitResult {
  tier: Tier;
  sid: string;
}

/** Which tier and session is under a point, for the tooltip and the highlight. */
export function hitTest(model: WheelModel, g: Geometry, x: number, y: number): HitResult | null {
  const dx = x - g.cx, dy = y - g.cy, r = Math.hypot(dx, dy) / g.R;
  const on = model.tiersOn();
  const tier: Tier | null =
    r >= RING.gpu[0] && r <= RING.gpu[1] ? "gpu"
      : on.includes("ram") && r >= RING.ram[0] && r <= RING.ram[1] ? "ram"
        : on.includes("disk") && r <= RING.disk[1] ? "disk" : null;
  if (!tier) return null;
  let ar = Math.atan2(dy, dx) - model.queue.rot[tier];
  while (ar < -Math.PI / 2) ar += TAU;
  while (ar >= Math.PI * 1.5) ar -= TAU;
  const z = model.disp.values(tier).find((q) => !q.gone && ar >= q.a0 && ar < q.a1);
  return z ? { tier, sid: z.sid } : null;
}

export class WheelPainter {
  g: Geometry = geometryFor(600, 600);
  theme: Theme;
  /** The session lit on all three rings (hover or follow). */
  hot: string | null = null;
  reduced = false;
  /** Rings are still turning to line a session up (the pointer must not re-pick meanwhile). */
  turning = false;
  private lineAl = 0;
  private held: string | null = null;
  private lineT = 0;
  private drops: { sid: string; from: Tier; t0: number }[] = [];

  constructor(private cv: HTMLCanvasElement, private x: CanvasRenderingContext2D, private model: () => WheelModel | null, themeEl: Element) {
    this.theme = readTheme(themeEl);
  }

  resize(w: number, h: number, dpr: number): void {
    this.cv.width = Math.round(w * dpr);
    this.cv.height = Math.round(h * dpr);
    this.x.setTransform(dpr, 0, 0, dpr, 0, 0);
    this.g = geometryFor(w, h);
  }

  draw(now: number): void {
    const m = this.model(), x = this.x, { W, H } = this.g;
    x.clearRect(0, 0, W, H);
    x.fillStyle = this.theme.bg;
    x.fillRect(0, 0, W, H);
    if (!m) { this.skeleton(); return; }
    for (const t of m.tiersOn()) this.ring(m, t, now);
    this.funnel(m, now);
    this.mover(m, now);
    this.drainDrops(m, now);
    this.labels(m);
  }

  /** Thin lines in the session's colour tying its arcs on the lower rings to its GPU arc; they fade in once the rings have lined up. */
  private funnel(m: WheelModel, now: number): void {
    const x = this.x, { cx, cy, R } = this.g, hot = this.hot;
    const dt = Math.min(0.2, Math.max(0, (now - this.lineT) / 1000));
    this.lineT = now;
    const idle = m.queue.length === 0 && m.cfg.storeOn;
    if (hot && idle) this.held = hot;
    // 1. the lines fade in between the arcs where they are; 2. only then the rings turn (the lines follow the arc ends live) and settle
    // with a rubber rebound; on release the lines fade out first, then the rings return.
    const want = hot && idle ? 1 : 0;
    this.lineAl = this.reduced ? want : Math.min(1, Math.max(0, this.lineAl + Math.sign(want - this.lineAl) * (dt / 0.15)));
    if (this.lineAl > 0.02 && this.held && (want === 1 ? this.lineAl >= 0.98 : true)) m.setFocus(this.held);
    else { m.setFocus(null); if (this.lineAl <= 0.02) this.held = null; }
    const f = m.queue.focus;
    this.turning = m.queue.springing || (!!f && (Object.keys(f) as Tier[]).some((t) => Math.abs(f[t]! - m.queue.rot[t]) > 0.02));
    const s = this.held ? m.sessions.get(this.held) : undefined;
    const spans: Partial<Record<Tier, { a0: number; a1: number }>> = {};
    if (s) for (const t of m.tiersOn()) { const v = m.disp.get(t, s.id); if (v && !v.gone) spans[t] = { a0: v.a0 + m.queue.rot[t], a1: v.a1 + m.queue.rot[t] }; }
    if (!s || this.lineAl < 0.02) return;
    const bands = { gpu: RING.gpu, ram: RING.ram, disk: RING.disk };
    x.save();
    x.globalAlpha = this.lineAl; x.strokeStyle = col(s, 1, this.theme.dark ? 10 : -20); x.lineWidth = 1.25;
    for (const l of funnelLines(spans, bands)) {
      x.beginPath();
      x.moveTo(cx + Math.cos(l.fromAngle) * l.fromR * R, cy + Math.sin(l.fromAngle) * l.fromR * R);
      x.lineTo(cx + Math.cos(l.toAngle) * l.toR * R, cy + Math.sin(l.toAngle) * l.toR * R);
      x.stroke();
    }
    x.restore();
  }

  /** Before any data: the empty tracks of the three rings and their captions with dashes, so the page has its shape at once. */
  private skeleton(): void {
    const x = this.x, { cx, cy, R, W } = this.g, th = this.theme;
    for (const t of ["disk", "ram", "gpu"] as const) {
      const [r0, r1] = this.band(t);
      x.save();
      x.shadowColor = th.trackShadow; x.shadowBlur = 22; x.shadowOffsetY = 8;
      x.beginPath(); x.arc(cx, cy, r1, 0, TAU); if (r0 > 0) x.arc(cx, cy, r0, TAU, 0, true);
      x.fillStyle = th.trackOut; x.fill();
      x.restore();
      const track = x.createRadialGradient(cx, cy, Math.max(r0, 1), cx, cy, r1);
      track.addColorStop(0, th.trackIn); track.addColorStop(1, th.trackOut);
      x.beginPath(); x.arc(cx, cy, r1, 0, TAU); if (r0 > 0) x.arc(cx, cy, r0, TAU, 0, true);
      x.fillStyle = track; x.fill();
    }
    const small = W < 520;
    x.font = `600 ${small ? 9.5 : 11}px "IBM Plex Mono", ui-monospace, Menlo, monospace`;
    this.curved("GPU POOL — / —", R * 1.05, 1.5);
    this.curved("RAM — / —", R * 0.845, 1.5);
    this.curved("SSD — / —", R * 0.63, 1.7);
  }

  private band(t: Tier): [number, number] {
    return [RING[t][0] * this.g.R, RING[t][1] * this.g.R];
  }

  private ring(m: WheelModel, tier: Tier, now: number): void {
    const x = this.x, { cx, cy } = this.g, th = this.theme;
    const [r0, r1] = this.band(tier);
    // recessed track with a soft drop shadow under the whole ring
    x.save();
    x.shadowColor = th.trackShadow; x.shadowBlur = 22; x.shadowOffsetY = 8;
    x.beginPath(); x.arc(cx, cy, r1, 0, TAU); if (r0 > 0) x.arc(cx, cy, r0, TAU, 0, true);
    x.fillStyle = th.trackOut; x.fill();
    x.restore();
    const track = x.createRadialGradient(cx, cy, Math.max(r0, 1), cx, cy, r1);
    track.addColorStop(0, th.trackIn); track.addColorStop(1, th.trackOut);
    x.beginPath(); x.arc(cx, cy, r1, 0, TAU); if (r0 > 0) x.arc(cx, cy, r0, TAU, 0, true);
    x.fillStyle = track; x.fill();
    const rot = m.queue.rot[tier], risk = m.risk(tier), hot = this.hot;
    for (const v0 of m.disp.values(tier)) {
      if (v0.sid === UNOWNED_SID) { this.unownedArc(v0, rot, r0, r1, `in use · ${fmtK(m.unowned)}`); continue; }
      const s = m.sessions.get(v0.sid);
      if (!s) continue;
      const v = { a0: v0.a0 + rot, a1: v0.a1 + rot, e1: v0.e1 + rot, al: v0.al, gone: v0.gone };
      if (tier === "gpu" && !v.gone && v.e1 - v.a1 > 0.003) this.reserved(s, v, r0, r1); // the arc's own empty space, dashed, before anything else of it
      if (v.a1 - v.a0 < 0.0005) continue;
      const active = !!newest(s) && !v.gone;
      const dimmed = hot && hot !== s.id;
      const path = () => {
        x.beginPath(); x.arc(cx, cy, r1 - 1.5, v.a0, v.a1);
        if (r0 > 0) x.arc(cx, cy, r0 + 1.5, v.a1, v.a0, true); else x.lineTo(cx, cy);
        x.closePath();
      };
      const base = tier === "gpu" ? (active ? 0.98 : 0.5) : DEPTH[tier];
      const al = (dimmed ? 0.14 : base) * v.al, dl = tier === "gpu" && active ? 6 : -2;
      const g = x.createRadialGradient(cx, cy, Math.max(r0, 1), cx, cy, r1); // darker inside, lighter outside
      g.addColorStop(0, col(s, al, dl - 16)); g.addColorStop(0.55, col(s, al, dl)); g.addColorStop(1, col(s, al, dl + 10));
      path(); x.fillStyle = g; x.fill();
      const rk = risk.get(s.id) ?? 0;
      if (rk > 0 && !v.gone) { x.save(); path(); x.clip(); this.shade(v, r0 + 1.5, r1 - 1.5, rk * v.al); x.restore(); }
      x.save(); path(); x.clip(); // rim highlight and inner shade
      x.beginPath(); x.arc(cx, cy, r1 - 2.5, v.a0, v.a1); x.lineWidth = 2; x.strokeStyle = `rgba(255,255,255,${0.22 * al})`; x.stroke();
      if (r0 > 0) { x.beginPath(); x.arc(cx, cy, r0 + 2.5, v.a0, v.a1); x.lineWidth = 3; x.strokeStyle = `rgba(0,0,0,${0.35 * al})`; x.stroke(); }
      x.restore();
      x.lineWidth = 1.5; x.strokeStyle = th.sep; path(); x.stroke(); // dark separators between sessions
      const fl = m.pulses.get(s.id);
      if (fl && tier !== "gpu" && now - fl < 900 && !this.reduced) {
        const p = 1 - (now - fl) / 900;
        x.save(); x.shadowColor = col(s, 1, 17); x.shadowBlur = 18 * p; x.lineWidth = 2.5;
        x.strokeStyle = th.dark ? `rgba(236,229,216,${0.85 * p})` : `rgba(40,30,10,${0.7 * p})`; path(); x.stroke(); x.restore();
      }
      if (hot === s.id) { x.save(); x.shadowColor = col(s, 1, 12); x.shadowBlur = 14; x.lineWidth = 2; x.strokeStyle = th.textStrong; path(); x.stroke(); x.restore(); }
      if (tier === "gpu" && active) this.running(m, s, v, r0, r1, now);
    }
  }

  /** A hatched, dimmed segment: the GPU tokens in use that no request explains. */
  private unownedArc(v: { a0: number; a1: number; al: number }, rot: number, r0: number, r1: number, label: string): void {
    const x = this.x, { cx, cy } = this.g, th = this.theme;
    const a0 = v.a0 + rot, a1 = v.a1 + rot;
    if (a1 - a0 < 0.01 || !label) return;
    const path = () => {
      x.beginPath(); x.arc(cx, cy, r1 - 1.5, a0, a1);
      if (r0 > 0) x.arc(cx, cy, r0 + 1.5, a1, a0, true); else x.lineTo(cx, cy);
      x.closePath();
    };
    x.save();
    x.globalAlpha = v.al;
    path(); x.fillStyle = th.dark ? "rgba(236,229,216,.10)" : "rgba(60,40,10,.12)"; x.fill();
    x.save(); path(); x.clip();
    x.strokeStyle = th.dark ? "rgba(236,229,216,.28)" : "rgba(60,40,10,.3)"; x.lineWidth = 1;
    const span = r1 + 4;
    for (let d = -span * 2; d < span * 2; d += 7) { x.beginPath(); x.moveTo(cx + d - span, cy + span); x.lineTo(cx + d + span, cy - span); x.stroke(); }
    x.restore();
    x.lineWidth = 1.5; x.strokeStyle = th.sep; path(); x.stroke();
    const am = (a0 + a1) / 2, rm = r0 > 0 ? (r0 + r1) / 2 : r1 * 0.72;
    x.font = `600 ${this.g.W < 520 ? 9 : 10.5}px "IBM Plex Mono", ui-monospace, Menlo, monospace`;
    x.textAlign = "center"; x.textBaseline = "middle"; x.fillStyle = th.textStrong;
    if (a1 - a0 > 0.12) x.fillText(label, cx + Math.cos(am) * rm, cy + Math.sin(am) * rm);
    x.restore();
  }

  /** The space reserved after a running request's arc: an empty dashed gap inside its own slot, so it never lies under a neighbour. */
  private reserved(s: Sess, v: { a1: number; e1: number; al: number }, r0: number, r1: number): void {
    const x = this.x, { cx, cy } = this.g;
    x.save();
    x.globalAlpha = v.al;
    x.beginPath(); x.arc(cx, cy, r1 - 3, v.a1, v.e1); x.arc(cx, cy, r0 + 3, v.e1, v.a1, true); x.closePath();
    x.fillStyle = col(s, 0.07); x.fill();
    x.lineWidth = 1.5; x.strokeStyle = col(s, 0.9); x.setLineDash([4, 3]); x.stroke();
    x.restore();
  }

  /** Sparks along the whole arc while decoding. */
  private running(_m: WheelModel, s: Sess, v: { a0: number; a1: number }, r0: number, r1: number, now: number): void {
    const x = this.x, { cx, cy } = this.g, q = newest(s)!;
    if (q.phase === "decode" && !this.reduced) {
      const hue = parseHsl(s.color).h;
      for (let i = 0; i < 6; i++) {
        const f = (now / 900 + i / 6 + hue) % 1, a = v.a0 + (v.a1 - v.a0) * f, rr = r0 + (r1 - r0) * (0.25 + (0.5 * ((i * 37) % 10)) / 10);
        x.beginPath(); x.arc(cx + Math.cos(a) * rr, cy + Math.sin(a) * rr, 2.2, 0, 7);
        x.fillStyle = "rgba(255,246,210,.95)"; x.shadowColor = "#fff2b0"; x.shadowBlur = 10; x.fill(); x.shadowBlur = 0;
      }
    }
  }

  /** At-risk arcs sink into shadow: an overall darkening plus an inner shadow along the edges. No cracks. */
  private shade(v: { a0: number; a1: number }, r0: number, r1: number, risk: number): void {
    if (risk <= 0.02) return;
    const x = this.x, { cx, cy } = this.g;
    x.fillStyle = `rgba(8,5,2,${0.5 * risk})`; x.fill();
    x.save();
    x.shadowColor = `rgba(0,0,0,${0.9 * risk})`; x.shadowBlur = 16 * risk + 4; x.lineWidth = 10; x.strokeStyle = "rgba(0,0,0,1)";
    x.beginPath(); x.arc(cx, cy, r1 + 6, v.a0 - 0.02, v.a1 + 0.02);
    if (r0 > 0) x.arc(cx, cy, Math.max(1, r0 - 6), v.a1 + 0.02, v.a0 - 0.02, true);
    x.closePath(); x.stroke();
    x.restore();
  }

  /** The piece in flight: it rides the dialling ring, then ascends or descends with overshoot, squashes and flashes on landing. */
  private mover(m: WheelModel, now: number): void {
    const p = m.queue.progress(now, this.reduced);
    if (!p || this.reduced) return;
    const a = p.m, s = m.sessions.get(a.sid);
    if (!s) return;
    const x = this.x, { cx, cy, R } = this.g;
    const e = backEase(p.f, false), ew = Math.min(1, Math.max(0, e));
    const settle = p.f > 0.7 ? Math.sin(((p.f - 0.7) / 0.3) * Math.PI) * 0.12 : 0;
    const wFrom = (a.tokens / m.cap(a.from)) * TAU, wTo = (a.tokens / m.cap(a.to)) * TAU; // each ring has its own scale: the angle morphs along the flight
    const w = (wFrom + (wTo - wFrom) * ew) * (1 + settle);
    const [f0, f1] = FLY_BAND[a.from].map((v) => v * R), [t0, t1] = FLY_BAND[a.to].map((v) => v * R);
    const r0 = Math.max(2, f0 + (t0 - f0) * e), r1 = Math.max(r0 + 4, f1 + (t1 - f1) * e), lift = Math.sin(Math.PI * p.whole) * 6;
    x.save();
    x.shadowColor = "rgba(0,0,0,.7)"; x.shadowBlur = 18; x.shadowOffsetY = 6 + lift;
    x.beginPath(); x.arc(cx, cy, r1 + lift, p.angle - w / 2, p.angle + w / 2); x.arc(cx, cy, Math.max(2, r0 + lift), p.angle + w / 2, p.angle - w / 2, true); x.closePath();
    const g = x.createRadialGradient(cx, cy, Math.max(1, r0), cx, cy, r1 + lift);
    g.addColorStop(0, col(s, 0.95, -18)); g.addColorStop(1, col(s, 0.95, 6));
    x.fillStyle = g; x.fill(); x.restore();
    x.lineWidth = 2; x.strokeStyle = a.color; x.globalAlpha = 0.9; x.stroke(); x.globalAlpha = 1;
    if (p.f > 0.85) {
      const k = (p.f - 0.85) / 0.15;
      x.save(); x.globalAlpha = 1 - k; x.shadowColor = a.color; x.shadowBlur = 24; x.lineWidth = 3; x.strokeStyle = "#fff6dc"; x.stroke(); x.restore();
    }
  }

  /** Dropped parts: a red mark that flies from its ring into the centre and fades. */
  private drainDrops(m: WheelModel, now: number): void {
    for (const p of m.particles.splice(0)) if (!this.reduced && this.drops.length < 64) this.drops.push({ sid: p.sid, from: p.from, t0: now });
    const x = this.x, { cx, cy, R } = this.g;
    this.drops = this.drops.filter((d) => now - d.t0 < 1100);
    for (const d of this.drops) {
      const f = (now - d.t0) / 1100, e = f < 0.5 ? 2 * f * f : 1 - Math.pow(-2 * f + 2, 2) / 2;
      const arc = m.disp.get(d.from, d.sid);
      const a = (arc ? (arc.a0 + arc.a1) / 2 : 0) + m.queue.rot[d.from];
      const fb = FLY_BAND[d.from], rr = R * ((fb[0] + fb[1]) / 2) * (1 - e) + R * 0.02 * e;
      x.beginPath(); x.arc(cx + Math.cos(a) * rr, cy + Math.sin(a) * rr, 3.2, 0, 7);
      x.fillStyle = MOVE_COLORS.drop; x.globalAlpha = 1 - f; x.shadowColor = MOVE_COLORS.drop; x.shadowBlur = 8; x.fill(); x.shadowBlur = 0; x.globalAlpha = 1;
    }
  }

  private labels(m: WheelModel): void {
    const x = this.x, { cx, cy, R, W, H } = this.g, th = this.theme;
    const small = W < 520;
    x.font = `500 ${small ? 10 : 12}px "IBM Plex Mono", ui-monospace, Menlo, monospace`;
    x.textBaseline = "middle";
    const items: { id: string; angle: number; alpha: number; key: string; prog: string }[] = [];
    for (const z of m.disp.values("gpu")) {
      const s = m.sessions.get(z.sid), q = s && newest(s);
      if (!s || !q || z.gone) continue;
      const prog = progressText(q.phase, q.prefilled, q.comp, q.gen, fmtK);
      items.push({ id: s.id, angle: (z.a0 + z.a1) / 2 + m.queue.rot.gpu, alpha: z.al, key: s.key, prog });
    }
    // Labels need room beside the wheel; on a phone the list under the wheel says the same.
    if (W - (cx + R * 1.1) < LABEL_ROOM) return this.captions(m, []);
    // One line "id · key · progress"; when that does not fit beside the wheel, two lines: "id · key" over the progress.
    const width = (t: string) => x.measureText(t).width;
    const roomEq = W - (cx + R * 1.1 + 6) - 6;
    const one = items.every((i) => width(`${m.sessions.get(i.id)!.label} · ${i.key} · ${i.prog}`) <= roomEq);
    const line = small ? 13 : 16;
    const laid = layoutLabels(items, { cx, cy, r1: R * 1.02, r2: R * 1.1, gap: one ? line : 2 * line - 2, minY: 10 + (one ? 0 : line / 2), maxY: H - 10 - (one ? 0 : line / 2) });
    const byId = new Map(items.map((i) => [i.id, i]));
    for (const l of laid) {
      const it = byId.get(l.id)!, s = m.sessions.get(l.id)!;
      const room = l.side === 1 ? W - l.tx - 4 : l.tx - 4;
      x.globalAlpha = l.alpha;
      x.strokeStyle = col(s, 0.8); x.lineWidth = 1;
      x.beginPath(); x.moveTo(l.ax, l.ay); x.lineTo(l.ex, l.ey); x.lineTo(l.tx - l.side * 6, l.ty); x.stroke();
      x.fillStyle = col(s, 1, th.dark ? 8 : -22); x.textAlign = l.side === 1 ? "left" : "right";
      if (one) x.fillText(fitLabel(s.label, it.key, it.prog, room, width), l.tx, l.ty);
      else {
        x.fillText(fitHead(s.label, it.key, room, width), l.tx, l.ty - line / 2 + 1);
        x.fillText(it.prog, l.tx, l.ty + line / 2 + 1);
      }
    }
    x.globalAlpha = 1;
    // Where the session labels stand (their arc angles and the angles of their text anchors): the GPU caption keeps clear of them.
    const avoid = [...items.map((i) => i.angle), ...laid.map((l) => Math.atan2(l.ty - cy, l.tx - cx))];
    this.captions(m, avoid);
  }

  /**
   * Text drawn glyph by glyph along an arc of radius `r`, centred on angle `theta` (12 o'clock by default), upright and reading
   * clockwise. A dark halo keeps it readable; `plate` first paints a dark band behind it (for text that must sit on coloured arcs).
   * Returns false when it would need more than `maxAngle` radians (the caller then tries a shorter text).
   */
  private curved(text: string, r: number, maxAngle: number, plate = false, theta = -Math.PI / 2, measureOnly = false): boolean {
    const x = this.x, { cx, cy } = this.g, th = this.theme;
    const widths = [...text].map((ch) => x.measureText(ch).width);
    const total = widths.reduce((a, w) => a + w, 0), span = total / r;
    if (span > maxAngle) return false;
    if (measureOnly) return true;
    const a0 = theta - span / 2;
    if (plate) {
      const bandW = Math.max(14, this.g.R * 0.075);
      x.save();
      x.lineCap = "round"; x.lineWidth = bandW;
      x.strokeStyle = th.dark ? "rgba(8,5,2,.66)" : "rgba(253,246,236,.78)";
      x.beginPath(); x.arc(cx, cy, r, a0 - 0.5 * bandW / r, a0 + span + 0.5 * bandW / r); x.stroke();
      x.restore();
    }
    x.save();
    x.textAlign = "center"; x.textBaseline = "middle"; x.lineJoin = "round"; x.lineWidth = 2.5; x.strokeStyle = th.bg; x.fillStyle = th.textStrong;
    let acc = 0;
    [...text].forEach((ch, i) => {
      const a = a0 + (acc + widths[i] / 2) / r;
      acc += widths[i];
      if (ch === " ") return;
      x.save();
      x.translate(cx + Math.cos(a) * r, cy + Math.sin(a) * r);
      x.rotate(a + Math.PI / 2);
      x.strokeText(ch, 0, 0); x.fillText(ch, 0, 0);
      x.restore();
    });
    x.restore();
    return true;
  }

  /** The longest of the candidate texts that fits `maxAngle` along radius r, drawn curved; the last one is drawn regardless. */
  private fitCurved(texts: string[], r: number, maxAngle: number, plate = false): void {
    const pick = texts.find((t) => this.curved(t, r, maxAngle, plate, undefined, true)) ?? texts[texts.length - 1];
    this.curved(pick, r, Infinity, plate);
  }

  /**
   * Like fitCurved, centred at 12 o'clock, but moved sideways to the nearest spot where no session label stands (`avoid`: angles of the
   * labels' arcs and text anchors); a shorter text is tried before giving up on being centred.
   */
  private fitCurvedClear(texts: string[], r: number, maxAngle: number, avoid: number[]): void {
    const TOP_A = -Math.PI / 2, offsets = [0, 0.12, -0.12, 0.24, -0.24, 0.4, -0.4, 0.6, -0.6, 0.85, -0.85];
    const wrap = (a: number) => Math.atan2(Math.sin(a), Math.cos(a));
    const x = this.x;
    for (const t of texts) {
      const span = [...t].reduce((a, ch) => a + x.measureText(ch).width, 0) / r;
      if (span > maxAngle) continue;
      for (const off of offsets) {
        const c = TOP_A + off;
        if (avoid.every((a) => Math.abs(wrap(a - c)) > span / 2 + 0.05)) return void this.curved(t, r, Infinity, false, c);
      }
    }
    this.fitCurved(texts, r, maxAngle);
  }

  /**
   * What each tier holds and its capacity, printed along the rings and centred at 12 o'clock: the GPU's in the dark gap between the GPU
   * and RAM rings (or just outside the GPU ring when no session labels stand there: a phone), the RAM's in the gap between the RAM
   * ring and the disc, the disk's on a dark plate just inside the disc's rim. The centre of the disc stays clean.
   */
  private captions(m: WheelModel, avoid: number[]): void {
    const x = this.x, { R, W } = this.g;
    const small = W < 520;
    x.font = `600 ${small ? 9.5 : 11}px "IBM Plex Mono", ui-monospace, Menlo, monospace`;
    const est = m.cfg.storeEstimated ?? m.cfg.bptEstimated ? " est." : "";
    const gpuUsed = Math.min(m.sum("gpu"), m.cfg.gpuCap), gEst = m.cfg.gpuEstimated ? " est." : "";
    const rsv = m.reservedTokens(), rs = rsv >= 500 ? ` + ${fmtK(rsv)} reserved` : "";
    const g = `GPU POOL ${fmtK(gpuUsed)}`, gc = `${fmtK(m.cfg.gpuCap)}`;
    // Each caption sits just outside its own ring: the GPU's above the GPU ring (clear of the session labels), the RAM's in the gap between
    // the GPU and RAM rings, the SSD's in the gap between the RAM ring and the disc. The centre of the disc stays clean.
    this.fitCurvedClear(
      [`${g}${rs} / ${gc} tokens${gEst}`, `${g}${rs} / ${gc}${gEst}`, `${g} / ${gc}${gEst}`],
      R * 1.05, 1.5, avoid,
    );
    if (m.cfg.storeOn) {
      const bpt = m.cfg.storeBpt ?? m.cfg.bpt;
      const texts = (name: string, tier: "ram" | "disk") => {
        const used = Math.min(m.sum(tier), m.cap(tier)), cap = m.cap(tier);
        const base = `${name} ${fmtK(used)} / ${fmtK(cap)}`;
        const gib = `${gibNum(used * bpt)} / ${gibNum(cap * bpt)} GiB`;
        // A small wheel has no room between the two inner captions for more than the bare figures.
        return small ? [`${base}${est}`] : [`${base} tokens · ${gib}${est}`, `${base} tokens${est}`, `${base}${est}`];
      };
      this.fitCurved(texts("RAM", "ram"), R * 0.845, 1.5);
      this.fitCurved(texts("SSD", "disk"), R * 0.63, 1.7);
    }
  }}
