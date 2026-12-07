// Plain-words formatting for environment-backed fields: thousands separators and ranges that
// read the way a person says them ("1 second to 24 hours", "up to 277 hours").

import type { EnvFieldSpec } from "@/lib/env-fields";

const MB = 1024 * 1024;
const GB = 1024 * MB;

/** "1000000" -> "1,000,000" (integer part only; anything that is not a number is left alone). */
export function groupDigits(raw: string): string {
  const m = /^(-?)(\d+)(\.\d*)?$/.exec(raw);
  if (!m) return raw;
  return m[1] + m[2].replace(/\B(?=(\d{3})+(?!\d))/g, ",") + (m[3] ?? "");
}

type Round = "round" | "floor" | "ceil";

/** At most 2 decimals (none from 100 up), trailing zeros dropped, thousands separators. */
function num(n: number, how: Round = "round"): string {
  const places = Math.abs(n) >= 100 ? 0 : 2;
  const k = 10 ** places;
  const x = n * k;
  const r = (how === "round" ? Math.round(x) : how === "floor" ? Math.floor(x + 1e-9) : Math.ceil(x - 1e-9)) / k;
  return groupDigits(String(Number(r.toFixed(places))));
}

function withUnit(n: number, unit: string, how: Round): string {
  const text = num(n, how);
  return `${text} ${text === "1" && unit.endsWith("s") ? unit.slice(0, -1) : unit}`;
}

/** A stored bound, in the unit a person would pick for it. */
export function humanBound(stored: number, spec: EnvFieldSpec, how: Round): string {
  const unit = spec.unit;
  if (unit === "seconds" || unit === "minutes" || unit === "hours") {
    if (stored < 60) return withUnit(stored, "seconds", how);
    if (stored < 3600) return withUnit(stored / 60, "minutes", how);
    return withUnit(stored / 3600, "hours", how);
  }
  if (spec.factor === MB || spec.factor === GB) {
    return stored >= GB ? withUnit(stored / GB, "GB", how) : withUnit(stored / MB, "MB", how);
  }
  const shown = stored / (spec.factor ?? 1);
  return unit ? withUnit(shown, unit, how) : num(shown, how);
}

/** What to tell a person whose number is out of range. Bounds are in the stored unit. */
export function rangeMessage(min: number | null, max: number | null, spec: EnvFieldSpec): string {
  const lo = min == null || min <= 0 ? null : humanBound(min, spec, "ceil");
  const hi = max == null ? null : humanBound(max, spec, "floor");
  if (lo && hi) return `Enter a value from ${lo} to ${hi}.`;
  if (lo) return `Enter a value of at least ${lo}.`;
  return `Enter a value up to ${hi}.`;
}
