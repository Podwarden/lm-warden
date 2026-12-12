// Where every environment setting (app/settings/env_catalog.py) lives in the Settings menu.
//
// One row per catalogue name: the tab and section that draw it, a plain label, the unit the
// operator sees and how that converts to the stored one. The tabs render from this table, and
// tests/component/settings-catalogue.test.tsx checks it against the backend catalogue, so a new
// variable cannot ship without a home.

export type TabId =
  | "general"
  | "access"
  | "models"
  | "requests"
  | "prompt-cache"
  | "privacy"
  | "website"
  | "prices"
  | "advanced";

export interface EnvFieldSpec {
  name: string;
  tab: TabId;
  section: string;
  label: string;
  help?: string;
  /** Shown beside a number. */
  unit?: string;
  /** Stored value = shown value x factor (minutes 60, hours 3600, MB 1048576, GB 1073741824). */
  factor?: number;
  /** What a blank field means, shown as the placeholder. */
  blank?: string;
  /** A choice drawn with plain labels; `alias` maps a stored value onto one of them. */
  options?: { value: string; label: string }[];
  alias?: Record<string, string>;
  /** Drawn by a special control that edits more than one variable or has presets. */
  composite?: "window-chunk" | "copy-method";
  /** The row is shown read-only: its value, the reason and the variable name in small print. */
  readOnly?: boolean;
  /** Read-only rows: the reason shown instead of the catalogue's. */
  reason?: string;
  /** Read-only value drawn as On / Off. */
  flag?: boolean;
}

const MB = 1024 * 1024;
const GB = 1024 * MB;

function f(
  name: string,
  tab: TabId,
  section: string,
  label: string,
  more: Partial<EnvFieldSpec> = {},
): EnvFieldSpec {
  return { name, tab, section, label, ...more };
}
const ro = (name: string, tab: TabId, section: string, label: string, help?: string) =>
  f(name, tab, section, label, { readOnly: true, help });
const MINUTES = { unit: "minutes", factor: 60 };

export const ENV_FIELDS: EnvFieldSpec[] = [
  // ---- General
  ro("VW_HF_CACHE_DIR", "general", "huggingface", "Model cache folder", "Where downloaded model files are kept."),

  // ---- Access & security
  ro("VW_FRONTEND_ORIGIN", "access", "who", "Allowed browser origins", "Addresses the console may be opened from."),
  ro("VW_TRUSTED_PROXIES", "access", "who", "Trusted proxies", "Proxies whose forwarded client address is believed."),
  { ...ro("VW_TRUST_PROXY_ORIGIN", "access", "who", "Trust the proxy's forwarded host", "Whether the host the proxy forwards counts as the page's address."), flag: true },

  // ---- Models & engines
  f("VW_LOAD_STALL_TIMEOUT_S", "models", "loading", "Give up after no progress", {
    ...MINUTES,
    help: "Stops the engine and frees its GPUs when a load makes no progress for this long.",
  }),
  f("VW_LOAD_STALL_WARN_S", "models", "loading", "Warn as stalled after", {
    ...MINUTES,
    help: "Shows the load as stalled when it makes no progress for this long.",
  }),
  f("VW_WARMUP_PROBE_TIMEOUT_S", "models", "loading", "First answer must arrive within", {
    ...MINUTES,
    help: "After loading, the model must answer a test request in this time or the load is marked failed.",
  }),
  f("VW_LOAD_MAX_S", "models", "loading", "Overall load cap", {
    unit: "hours",
    factor: 3600,
    blank: "worked out from the base below",
    help: "The longest a load may take in total. Leave blank to work it out from the base below.",
  }),
  f("VW_LOAD_TIMEOUT_S", "models", "loading", "Load time base", {
    ...MINUTES,
    help: "With the cap left blank, the cap is the larger of 2 hours and three times this. It does not shorten a load.",
  }),
  f("VW_WATCHDOG_RESTART_WINDOW_S", "models", "watchdog", "Count restarts over", {
    ...MINUTES,
    help: "The window that \"most automatic restarts\" is counted in.",
  }),
  f("VW_WATCHDOG_CRASH_KEEP", "models", "watchdog", "Crash reports kept", {
    help: "Older crash reports are deleted.",
  }),
  f("VW_WATCHDOG_CRASH_LOG_BYTES", "models", "watchdog", "Log saved with each crash report", {
    unit: "MB",
    factor: MB,
  }),
  f("VW_GPU_PROBE", "models", "gpu", "Read GPUs with", {
    options: [
      { value: "", label: "NVML, falling back to nvidia-smi" },
      { value: "nvidia-smi", label: "nvidia-smi only" },
    ],
    alias: { auto: "" },
  }),
  f("VW_ENGINE_LOG_MAX_BYTES", "models", "logs", "Engine log size before it rotates", {
    unit: "MB",
    factor: MB,
    help: "0 means no limit.",
  }),

  // ---- Requests & limits
  f("VW_REQUEST_MAX_WALL_S", "requests", "time", "Longest request", {
    ...MINUTES,
    help: "A request still running after this is cut off. 0 means no limit.",
  }),
  f("VW_UPSTREAM_IDLE_S", "requests", "time", "Streaming stall", {
    ...MINUTES,
    help: "A streaming answer is cut off when the engine sends nothing for this long.",
  }),
  f("VW_NONSTREAM_MAX_S", "requests", "time", "Non-streaming answer", {
    ...MINUTES,
    help: "The longest a request that is not streamed may take.",
  }),
  f("VW_MAX_REQUEST_BODY_MB", "requests", "size", "Largest request", { unit: "MB" }),
  f("VW_PROXY_MAX_INFLIGHT", "requests", "size", "Requests in flight per model", {
    blank: "from the engine",
    help: "Blank, or 0, uses the limit the engine reports for each model.",
  }),
  f("VW_REMOTE_MEDIA_ALLOWED_DOMAINS", "requests", "media", "Hosts the model may fetch images from", {
    blank: "none",
    help: "Separate hosts with commas. Blank means the model fetches nothing from the web.",
  }),
  f("VW_RUNAWAY_MODE", "requests", "runaway", "When an answer runs away", {
    options: [
      { value: "off", label: "Off" },
      { value: "log", label: "Record only" },
      { value: "enforce", label: "Stop them" },
    ],
    help: "\"Record only\" writes through content logging, which is set on the host.",
  }),
  f("VW_RUNAWAY_THINK_BUDGET", "requests", "runaway", "Reasoning budget", {
    unit: "tokens",
    help: "Reasoning longer than this counts as a runaway.",
  }),
  f("VW_RUNAWAY_REPEAT_MAX", "requests", "runaway", "Same line repeated", {
    unit: "times",
    help: "An answer that repeats one line this many times counts as a runaway.",
  }),
  f("VW_RUNAWAY_HARD_MAX", "requests", "runaway", "Hard stop", {
    unit: "tokens",
    help: "An answer this long counts as a runaway whatever it says.",
  }),

  // ---- Prompt cache: advanced tuning
  f("LMW_KV_WINDOW_CHUNK_TOKENS", "prompt-cache", "resume", "Resume part-way through prompts", {
    composite: "window-chunk",
    help: "For models with sliding-window layers: a later prompt that shares only the start can resume at the last mark. Costs more storage. Off stores only at the end.",
  }),
  f("LMW_KV_LOAD_POLICY", "prompt-cache", "load", "Load from the store", {
    options: [
      { value: "calibrated", label: "Only when faster than recomputing" },
      { value: "always", label: "Always" },
    ],
  }),
  f("LMW_KV_MIN_LOAD_TOKENS", "prompt-cache", "load", "Smallest load", {
    unit: "tokens",
    help: "Never load fewer tokens than this from the store. 0 lets the cost estimate decide.",
  }),
  f("LMW_KV_PREFETCH", "prompt-cache", "lookup", "Move NVMe blocks to RAM ahead of use", {
    help: "When blocks are found only on disk, copy them to RAM in the background.",
  }),
  f("LMW_KV_LOOKUP_TIMEOUT_S", "prompt-cache", "lookup", "Lookup deadline", {
    unit: "seconds",
    help: "A slower lookup counts as a miss.",
  }),
  f("LMW_KV_COPY_BATCH", "prompt-cache", "copy", "Copy method", {
    composite: "copy-method",
    help: "Standard copies one block at a time. Batched copies a few at a time per layer. GPU kernel does it in one launch and falls back to batched copies if it cannot run.",
  }),
  f("LMW_KV_COPY_KERNEL", "prompt-cache", "copy", "Copy method", { composite: "copy-method" }),
  f("LMW_KV_COPY_BATCH_MB", "prompt-cache", "copy", "Batch size", {
    unit: "MB",
    help: "The largest batch for batched copies.",
  }),
  f("LMW_KV_SAVE_DIRECT", "prompt-cache", "saves", "Direct saves", {
    help: "Write saved blocks from the GPU straight into the store, skipping the staging buffer.",
  }),
  f("LMW_KV_SAVE_SYNC", "prompt-cache", "saves", "Synchronous saves", {
    help: "Save on the engine's own step. Slower; for diagnosis.",
  }),
  f("LMW_KV_STAGING_BUFS", "prompt-cache", "saves", "Staging buffers", {
    unit: "buffers",
    help: "Per engine worker.",
  }),
  f("LMW_KV_STAGING_MB", "prompt-cache", "saves", "Size of each staging buffer", { unit: "MB" }),
  f("LMW_KV_STAGING_WAIT_S", "prompt-cache", "saves", "Wait for a free buffer", {
    unit: "seconds",
    help: "After this the step drops its saves and goes on.",
  }),
  f("LMW_KV_SHADOW_CHUNK_TOKENS", "prompt-cache", "more", "Shadow chunk size", {
    unit: "tokens",
    help: "The chunk size the always-on \"what would per-chunk storage save\" counters assume.",
  }),
  f("LMW_KV_LOOKUP_ASYNC", "prompt-cache", "more", "Look up on a separate thread", {
    help: "Experimental.",
  }),
  f("LMW_KV_LOOKUP_ASYNC_S", "prompt-cache", "more", "Longest asynchronous lookup", { unit: "seconds" }),
  f("LMW_KV_WATCH_S", "prompt-cache", "more", "Check the store is still current every", {
    unit: "seconds",
    help: "How often an idle engine worker checks the store it mapped is the live one.",
  }),
  f("LMW_KV_GPU_CODEC_MB", "prompt-cache", "more", "GPU compression batch", {
    unit: "MB",
    help: "Needs disk compression on.",
  }),
  f("LMW_KV_GPU_CODEC_BUFS", "prompt-cache", "more", "GPU compression buffers", {
    unit: "buffers",
    help: "At least 2.",
  }),
  f("LMW_KV_RAM_PACK", "prompt-cache", "more", "Pack compressed blocks in RAM", {
    blank: "off",
    help: "A ratio such as 0.73. Blank, 0 or 1 is off. Needs GPU compression.",
  }),

  // ---- Privacy & data
  f("VW_LENS_RATE_KEY_PER_MIN", "privacy", "lens", "Prompt Lens calls per minute, per key", {
    unit: "per minute",
  }),
  f("VW_LENS_RATE_ADMIN_PER_MIN", "privacy", "lens", "Prompt Lens calls per minute, admin", {
    unit: "per minute",
  }),
  f("VW_REQUEST_HISTORY_RETENTION_DAYS", "privacy", "history", "Keep request history for", { unit: "days" }),
  f("VW_REQUEST_HISTORY_MAX_ROWS", "privacy", "history", "Keep at most", {
    unit: "requests",
    help: "The oldest are deleted first.",
  }),
  f("VW_CHAT_QUOTA_USER_BYTES", "privacy", "attachments", "Attachments per user", { unit: "GB", factor: GB }),
  f("VW_CHAT_QUOTA_FREE_FLOOR_BYTES", "privacy", "attachments", "Stop uploads when free space is below", {
    unit: "GB",
    factor: GB,
    help: "Free space on the data disk.",
  }),
  f("VW_CHAT_ATTACHMENT_TTL_DAYS", "privacy", "attachments", "Delete attachments after", { unit: "days" }),
  f("VW_CAPTURE_MAX_GB", "privacy", "captures", "Capture folder size limit", { unit: "GB" }),
  { ...ro("VW_CONTENT_LOG_ENABLED", "privacy", "content-log", "Content logging", "Writes full prompts and answers to disk."), flag: true },
  ro("VW_CONTENT_LOG_TOKENS", "privacy", "content-log", "Keys that are logged"),
  ro("VW_CONTENT_LOG_PATH", "privacy", "content-log", "Where the log is written"),
  ro("VW_CONTENT_LOG_MAX_CHARS", "privacy", "content-log", "Characters kept per record"),
  ro("VW_CONTENT_LOG_MAX_BYTES", "privacy", "content-log", "Largest log size"),

  // ---- Website & updates
  f("VW_LANDING_CANONICAL_URL", "website", "public", "Search-indexable address", {
    blank: "not indexable",
    help: "The public address of this install, such as https://example.com. Search engines may list the home page. Blank keeps it out of search results.",
  }),

  // ---- Prices
  f("VW_PRICE_REFRESH", "prices", "refresh", "Refresh list prices daily", {
    help: "Fetches the public price list once a day.",
  }),

  // ---- Advanced
  f("VW_STATS_SAMPLER_INTERVAL_S", "advanced", "live", "Sample statistics every", { unit: "seconds" }),
  f("VW_HEADER_METRICS_INTERVAL_S", "advanced", "live", "Refresh the header numbers every", { unit: "seconds" }),
  f("VW_STATS_LIVE_INTERVAL_S", "advanced", "live", "Engine statistics every", {
    unit: "seconds",
    blank: "built-in",
    help: "Blank uses the built-in rate.",
  }),
  f("VW_PREFILL_TOK_S_HINT", "advanced", "estimates", "Assumed prefill speed", {
    unit: "tokens per second",
    help: "Used for time estimates until a real speed is measured.",
  }),
  f("VW_BLOCK_SIZE_LEARNER", "advanced", "measure", "Learn the cache block size", {
    help: "Reads the engine's prefix-cache block size from its answers.",
  }),
  f("VW_DP_RANK_SCRAPER", "advanced", "measure", "Read each data-parallel replica", {
    help: "Collects per-replica numbers from engines running replicas.",
  }),
  ro("VW_DATA_DIR", "advanced", "host", "Data folder"),
  ro("VW_KV_DIR", "advanced", "host", "Prompt cache disk folder"),
  ro("VW_CAPTURE_DIR", "advanced", "host", "Capture folder"),
  ro("VW_CONTAINER_GPU_COUNT", "advanced", "host", "GPUs given to the container"),
  ro("VW_ENGINE_DRIVER", "advanced", "host", "How engines are started"),
  ro("LM_ENGINE_IMAGE", "advanced", "host", "Engine image"),
  ro("WARDEN_PORT", "advanced", "host", "Port"),
  ro("VERSION", "advanced", "host", "Version"),
  { ...ro("HF_HUB_OFFLINE", "advanced", "host", "Offline mode", "When on, nothing is fetched from Hugging Face."), flag: true },
  ro("VW_COOKIE_SECRET", "advanced", "host", "Session cookie secret"),
  ro("VW_JWT_SECRET", "advanced", "host", "API token secret"),
  ro("LM_SETUP_CODE", "advanced", "host", "Setup code"),
  ro("LM_SETUP_CODE_WHERE", "advanced", "host", "Where the setup code is shown", "env, or os-console: LM Warden OS shows it on the box's console."),
  { ...ro("LM_BOOTSTRAP_ADMIN_USERNAME", "advanced", "host", "First admin, set at install"), reason: "set at install; change it in the host environment" },
  ro("LM_BOOTSTRAP_ADMIN_PASSWORD", "advanced", "host", "First admin's password, set at install"),
];

/** Catalogue entries that are a runtime setting's own field, not drawn from this table. */
export const MANAGED_BY_RUNTIME: Record<string, { key: string; tab: TabId }> = {
  VW_PROMPT_LENS_ENABLED: { key: "prompt_lens_enabled", tab: "privacy" },
  VW_UPDATE_CHECK: { key: "update_check_enabled", tab: "website" },
  VW_WATCHDOG_ENABLED: { key: "watchdog_enabled", tab: "models" },
  VW_WATCHDOG_INTERVAL_S: { key: "watchdog_interval_s", tab: "models" },
  VW_WATCHDOG_FAILURE_THRESHOLD: { key: "watchdog_failure_threshold", tab: "models" },
  VW_WATCHDOG_MAX_RESTARTS: { key: "watchdog_max_restarts", tab: "models" },
};

export const ENV_BY_NAME: Record<string, EnvFieldSpec> = Object.fromEntries(ENV_FIELDS.map((s) => [s.name, s]));

export function fieldsOf(tab: TabId, section: string): EnvFieldSpec[] {
  return ENV_FIELDS.filter((s) => s.tab === tab && s.section === section);
}
