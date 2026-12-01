// Scale, units and the small formatters of the KV Cache Store page.

export const GIB = 1024 ** 3;
/** KV bytes per token assumed when the engine's size could not be read (d5's figure); the page says "estimated". */
export const FALLBACK_BYTES_PER_TOKEN = 85_000;

/** Bytes of a store tier as tokens, at the engine's bytes per token. */
export function bytesToTokens(bytes: number | null | undefined, bytesPerToken: number): number {
  return bytes && bytes > 0 && bytesPerToken > 0 ? bytes / bytesPerToken : 0;
}

/** Token counts: "999", "15k", "316k", "1.88M" (3 significant digits from a million up, so "1882k" never reads as kilobytes). */
export function fmtK(t: number): string {
  if (t >= 999_500) {
    const m = t / 1e6;
    return `${m >= 100 ? m.toFixed(0) : m >= 10 ? m.toFixed(1) : m.toFixed(2)}M`;
  }
  return t >= 1000 ? (t / 1000).toFixed(t >= 10000 ? 0 : 1) + "k" : String(Math.round(t));
}

/** A GiB figure without its unit, for "15.4 / 24 GiB": one decimal, none when whole or from 100 up. */
export function gibNum(bytes: number): string {
  const g = bytes / GIB;
  return g >= 100 ? g.toFixed(0) : String(Number(g.toFixed(1)));
}

export function fmtGiB(bytes: number): string {
  const g = bytes / GIB;
  return `${g >= 100 ? g.toFixed(0) : g.toFixed(1)} GiB`;
}

/** A short, kvsig-style label for a conversation id: abcd·ef01. */
export function shortSession(id: string): string {
  if (id.startsWith("req:")) return id.slice(0, 12);
  return id.length > 8 ? `${id.slice(0, 4)}·${id.slice(4, 8)}` : id;
}

const GOLDEN_ANGLE = 137.508;
const LIGHTNESS = [58, 45, 68, 52];
const SATURATION = [74, 66, 80, 70];

/** One colour per session, stable for the page's life: golden-angle hue steps, lightness and saturation alternating. */
/** Sessions whose colour is remembered; past this the oldest quarter is forgotten (a long run with thousands of sessions stays bounded). */
export const PALETTE_MAX = 2000;

export class Palette {
  private map = new Map<string, string>();
  colorOf(id: string): string {
    let c = this.map.get(id);
    if (!c) {
      if (this.map.size >= PALETTE_MAX) {
        let drop = PALETTE_MAX / 4;
        for (const k of this.map.keys()) { if (drop-- <= 0) break; this.map.delete(k); }
      }
      const n = this.map.size;
      c = `hsl(${Math.round((n * GOLDEN_ANGLE + 28) % 360)} ${SATURATION[n % SATURATION.length]}% ${LIGHTNESS[n % LIGHTNESS.length]}%)`;
      this.map.set(id, c);
    }
    return c;
  }
}

/** The name shown for a request whose key is not known. */
export const UNKNOWN_KEY = "unknown";

export const keyLabel = (key: string | null | undefined): string => key || UNKNOWN_KEY;

/** The slot phase: prefill stays prefill, anything else is decode. */
export const phaseOf = (p: string | null | undefined): "prefill" | "decode" => (p === "prefill" ? "prefill" : "decode");

/** When prefill ended; a request with no first token has none, so it ends with the request. */
export const firstTokenOf = (ev: { first_token: number | null; ended: number }): number => ev.first_token ?? ev.ended;
