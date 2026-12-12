import { Badge } from "@/components/ui/badge";

/** #369: how the proxy counts this model's tokens (admin API only). */
export interface TokenCountingInfo {
  mode: "tokenizer" | "engine" | "estimate";
  reason: string;
  /** `repo:<id>@<rev>`, `path:<dir>` or `engine:<dialect>`; null for estimate. */
  source: string | null;
}

const MODES = {
  tokenizer: {
    pill: "Tokenizer",
    variant: "success",
    text: "Counted with the model's tokenizer",
  },
  engine: { pill: "Engine", variant: "info", text: "Counted by the engine" },
  estimate: {
    pill: "Estimate",
    variant: "warning",
    text: "Estimated (about 4 characters per token)",
  },
} as const;

/**
 * One row for the model page. Nothing while the model is not loaded and has no
 * status; "not measured yet" while loaded but not yet counted. A `path:` source
 * can be a long snapshot path, so it wraps instead of being truncated.
 */
export function TokenCounting({
  value,
  loaded = false,
}: {
  value: TokenCountingInfo | null | undefined;
  loaded?: boolean;
}) {
  if (!value) {
    return loaded ? (
      <p data-testid="token-counting-unmeasured">
        Token counting: <span className="text-slate-500">not measured yet</span>
      </p>
    ) : null;
  }
  const m = MODES[value.mode];
  return (
    <div data-testid="token-counting" data-mode={value.mode}>
      <p>
        Token counting:{" "}
        <Badge variant={m.variant} data-testid="token-counting-mode">
          {m.pill}
        </Badge>{" "}
        <span>{m.text}</span>
      </p>
      <p
        className={
          value.mode === "estimate"
            ? "text-sm text-amber-700 dark:text-amber-300"
            : "text-sm text-slate-500"
        }
        data-testid="token-counting-reason"
      >
        {value.reason}
      </p>
      {value.source && (
        <p className="text-sm">
          Source:{" "}
          <span
            className="break-all font-mono"
            data-testid="token-counting-source"
          >
            {value.source}
          </span>
        </p>
      )}
    </div>
  );
}
