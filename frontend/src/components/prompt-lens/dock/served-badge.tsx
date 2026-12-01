"use client";

// Where a request's prompt came from, as a compact badge (admin): "VRAM 52k · RAM 12k · SSD 0 · computed 1.3k" with a thin
// split bar in the /kv-store colours; the short form ("cache 94% · RAM", "loaded from SSD 2.2k") for a tight row.

import { fmtK as fmt } from "@/lib/kv-live/scale";
import { breakdown, longText, shortText, SERVED_COLORS, tooltipText, type ServedRow } from "@/lib/prompt-lens/served";
import { cn } from "@/lib/utils";

function SplitBar({ b, width }: { b: ReturnType<typeof breakdown>; width: number }) {
  const t = Math.max(1, b.vram + b.ram + b.ssd + b.computed);
  const seg = (n: number, color: string, k: string) => (n > 0 ? <i key={k} data-seg={k} style={{ width: `${(100 * n) / t}%`, background: color }} className="block h-full" /> : null);
  return (
    <span aria-hidden="true" data-testid="served-bar" style={{ width }} className="inline-flex h-1.5 flex-none overflow-hidden rounded-sm bg-chat-rule/60">
      {seg(b.vram, SERVED_COLORS.vram, "vram")}
      {seg(b.ram, SERVED_COLORS.ram, "ram")}
      {seg(b.ssd, SERVED_COLORS.ssd, "ssd")}
      {seg(b.computed, SERVED_COLORS.computed, "computed")}
    </span>
  );
}

export function ServedBadge({ row, short = false, className }: { row: ServedRow | undefined; short?: boolean; className?: string }) {
  if (!row) return null; // not known yet (the history row is written a moment after the request ends)
  const b = breakdown(row);
  const title = tooltipText(b);
  if (!b.known) {
    return (
      <span data-testid="served-badge" data-known="false" title={title} className={cn("whitespace-nowrap text-chat-dim", className)}>
        sources unknown
      </span>
    );
  }
  return (
    <span data-testid="served-badge" data-known="true" data-short={short ? "true" : "false"} title={title} className={cn("inline-flex min-w-0 items-center gap-1.5 whitespace-nowrap", className)}>
      <SplitBar b={b} width={short ? 28 : 72} />
      {short ? (
        <span className="truncate text-chat-muted" aria-label={longText(b)}>{shortText(b)}</span>
      ) : (
        <span className="truncate">
          <span style={{ color: SERVED_COLORS.vram }}>VRAM {fmt(b.vram)}</span>
          {" · "}
          <span style={{ color: SERVED_COLORS.ram }}>RAM {fmt(b.ram)}</span>
          {" · "}
          <span style={{ color: SERVED_COLORS.ssd }}>SSD {fmt(b.ssd)}</span>
          {" · "}
          <span style={{ color: SERVED_COLORS.computed }}>computed {fmt(b.computed)}</span>
        </span>
      )}
    </span>
  );
}
