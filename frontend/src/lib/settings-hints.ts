export type RestartKind = 'none' | 'model-reload' | 'warden-restart';

export interface FieldHint {
  label: string;
  /** The full explanation. Always kept verbatim: with `chrome="token"` it sits
   *  behind the field's "More" toggle rather than being deleted. */
  hint: string;
  /** Optional operator-facing one-liner (about 90 characters or fewer). Only
   *  rendered when a SettingField opts in with `chrome="token"`; the global
   *  settings tabs never set it and keep showing `hint`. */
  short?: string;
  restart: RestartKind;
  /** Shown after a number in the settings tabs. */
  unit?: string;
}

export const RUNTIME_HINTS: Record<string, FieldHint> = {
  admin_username: {
    label: 'Admin username',
    hint: 'The account you sign in with.',
    restart: 'none',
  },
  admin_password: {
    label: 'Admin password',
    hint: 'Changing it signs everyone out. At least 12 characters (at most 72 bytes).',
    restart: 'none',
  },
  hf_token: {
    label: 'Hugging Face token',
    hint: 'Needed for gated or private models such as Llama. Used at the next model load.',
    restart: 'model-reload',
  },
  default_gpu_indices: {
    label: 'Default GPU indices',
    hint: 'The GPUs ticked by default when you add a model.',
    restart: 'none',
  },
  default_token_expiration_days: {
    label: 'New keys expire after',
    hint: 'Pre-fills the new-key dialog. Existing keys are unaffected.',
    restart: 'none',
    unit: 'days',
  },
  rotation_grace_hours: {
    // #185 — stored and validated but nothing reads it: the rotate dialog is where the grace
    // window is chosen. Not wired up deliberately: a 0 saved here would PRE-SELECT immediate
    // revoke in that dialog, the footgun #185 exists to close.
    label: 'Old key keeps working after rotation',
    hint: 'Not used yet. You choose the grace period in the rotate dialog.',
    restart: 'none',
    unit: 'hours',
  },
  session_access_ttl_minutes: {
    label: 'Stay signed in for',
    hint: 'How long a sign-in lasts before the browser renews it. Shorter is safer.',
    restart: 'warden-restart',
    unit: 'minutes',
  },
  session_refresh_ttl_days: {
    label: 'Ask to sign in again after',
    hint: 'The longest a browser stays signed in without you signing in again.',
    restart: 'warden-restart',
    unit: 'days',
  },
  sse_ticket_ttl_seconds: {
    label: 'Live-update tickets last',
    hint: 'How long a live-update connection may wait before it starts. Open streams are not cut off.',
    restart: 'warden-restart',
    unit: 'seconds',
  },
  vllm_version: {
    label: 'vLLM version',
    hint: 'The vLLM version engines start with. Changing it needs a new image.',
    restart: 'warden-restart',
  },
  log_retention_lines: {
    label: 'Log lines shown in the console',
    hint: 'How many recent lines of each log the console keeps.',
    restart: 'none',
    unit: 'lines',
  },
  home_page_mode: {
    label: 'Home page',
    hint: 'What the address of this warden shows. Built-in is a short welcome page that links to the console.',
    restart: 'none',
  },
  home_page_off_action: {
    label: 'When the home page is off',
    hint: 'What the address answers while the home page is off.',
    restart: 'none',
  },
  prompt_lens_enabled: {
    label: 'Prompt Lens',
    hint: 'Lets you watch requests live: key holders see their own, admins see all. Prompts and replies are kept in memory only, and turning it off clears them. Captures a key keeps on disk stay, and only admins can still open them.',
    restart: 'none',
  },
  update_check_enabled: {
    label: 'Check for updates daily',
    hint: 'Asks lmwarden.com once a day for new releases and security advisories. It sends only the version, edition, platform and a random install ID.',
    restart: 'none',
  },
  watchdog_enabled: {
    label: 'Watch engines and restart them',
    hint: 'Restarts an engine that stops answering. Turn off only to keep a crashed engine as it is for debugging.',
    restart: 'none',
  },
  watchdog_restore_on_boot: {
    label: 'Restore models on boot',
    hint: 'After the warden restarts, loads again the models that were serving.',
    restart: 'none',
  },
  watchdog_interval_s: {
    label: 'Check every',
    hint: 'How often each loaded engine is checked.',
    restart: 'none',
    unit: 'seconds',
  },
  watchdog_failure_threshold: {
    label: 'Restart after',
    hint: 'How many checks in a row must fail before the engine is restarted.',
    restart: 'none',
    unit: 'failed checks',
  },
  watchdog_max_restarts: {
    label: 'Most automatic restarts',
    hint: 'After this many in the window below, the model is left failed so you can look. 0 never restarts automatically.',
    restart: 'none',
    unit: 'per window',
  },
  public_url: {
    label: 'Public URL',
    hint: 'Used in example commands and client settings. Leave blank to use the address in your browser, unless this warden sits behind a proxy with a different public address.',
    restart: 'none',
  },
  analytics_ga4_id: {
    label: 'Google Analytics 4 measurement ID',
    hint: 'Starts with G-. When set, the public website loads Google’s tag and shows a cookie banner. Leave blank to load nothing from Google.',
    restart: 'none',
  },
  analytics_google_ads_id: {
    label: 'Google Ads tag ID',
    hint: 'Starts with AW-. Optional, for Google Ads conversion tracking.',
    restart: 'none',
  },
  search_console_verification: {
    label: 'Search Console verification',
    hint: 'The content value of Google Search Console’s HTML-tag method. Adds one meta tag to the home page.',
    restart: 'none',
  },
};

// ---------------------------------------------------------------------------
// Per-tab key sets for the #154 settings redesign.
//
// The /settings page has nine tabs (spec 2026-12-06-settings-tabs-design.md). The runtime
// settings below are placed in them by these arrays; the environment-backed fields come from
// @/lib/env-fields.
//
// Each tab imports its own slice in declared render order. The
// `settings-tab-membership.test.ts` contract test pins that:
//   * every key in RUNTIME_HINTS appears in exactly one of these arrays
//     (no orphans, no duplicates);
//   * the four arrays together equal Object.keys(RUNTIME_HINTS).
// Adding a new RUNTIME_HINTS entry without placing it in one of these
// arrays fails CI — that's the point.
// ---------------------------------------------------------------------------

export const RUNTIME_GENERAL_KEYS = [
  // Admin account
  'admin_username',
  'admin_password',
  // Hugging Face
  'hf_token',
  // Defaults for models
  'default_gpu_indices',
] as const;

// Website & updates: public address and home page (spec 2026-11-04: the home page keys are drawn
// by HomePageField, not RuntimeField).
export const RUNTIME_NETWORKING_KEYS = [
  'public_url',
  'home_page_mode',
  'home_page_off_action',
] as const;

// Update check (spec 2026-11-20): its own section of Website & updates.
export const RUNTIME_UPDATE_KEYS = ['update_check_enabled'] as const;

// Website analytics (spec 2026-10-07 §8): a section of Website & updates, saved by the same Save.
export const RUNTIME_ANALYTICS_KEYS = [
  'analytics_ga4_id',
  'analytics_google_ads_id',
  'search_console_verification',
] as const;

// Access & security.
export const RUNTIME_ACCESS_KEYS = [
  // Browser sign-in
  'session_access_ttl_minutes',
  'session_refresh_ttl_days',
  'sse_ticket_ttl_seconds',
  // API keys
  'default_token_expiration_days',
  'rotation_grace_hours',
] as const;

// Models & engines.
export const RUNTIME_MODELS_KEYS = [
  // Engine
  'vllm_version',
  // Logs
  'log_retention_lines',
  // Watchdog
  'watchdog_enabled',
  'watchdog_restore_on_boot',
  'watchdog_interval_s',
  'watchdog_failure_threshold',
  'watchdog_max_restarts',
] as const;

// Privacy & data.
export const RUNTIME_PRIVACY_KEYS = ['prompt_lens_enabled'] as const;

export const MODEL_HINTS: Record<string, FieldHint> = {
  served_model_name: {
    label: 'Served model name',
    hint: 'The name clients pass in `model:` for `/v1/completions`. Slug only — current backend regex allows alphanumeric + `.`, `_`, `-`. Dots permitted because vLLM model names like `Mixtral-8x7B-v0.1` are common. Frontend mirrors that regex client-side for instant validation.',
    short: 'What clients send as `model`. Letters, digits, `. _ -`.',
    restart: 'model-reload',
  },
  hf_repo: {
    label: 'Hugging Face repo',
    hint: 'Hugging Face repo path, e.g. `facebook/opt-125m` or `openai/gpt-oss-20b`.',
    short: 'e.g. `openai/gpt-oss-20b`',
    restart: 'model-reload',
  },
  hf_revision: {
    label: 'HF revision',
    hint: 'Branch, tag, or commit SHA. Default `main` — pin to a SHA for reproducibility.',
    short: 'Branch, tag or commit. Pin a SHA to reproduce.',
    restart: 'model-reload',
  },
  gpu_indices: {
    label: 'GPU indices',
    hint: 'Which GPUs this model loads on. At least one required. Determines `CUDA_VISIBLE_DEVICES` for the engine subprocess, whichever backend serves the model.',
    short: 'At least one. Sets `CUDA_VISIBLE_DEVICES` for the engine.',
    restart: 'model-reload',
  },
  tensor_parallel_size: {
    label: 'Tensor-parallel size',
    hint: 'GPUs per replica: how many GPUs shard each layer\'s weights inside one replica. Derived so that `tensor_parallel_size × data_parallel_size = len(gpu_indices)`; it follows the GPU selection and the replica count below.',
    short: 'GPUs per replica. Follows GPUs ÷ replicas.',
    restart: 'model-reload',
  },
  data_parallel_size: {
    label: 'Data-parallel replicas',
    hint: 'vLLM only. Number of identical replicas of the model, each on `len(gpu_indices) ÷ replicas` GPUs. Must divide the number of selected GPUs. Weights are replicated on every replica; the proxy pins each conversation to one replica so its prefix cache stays warm.',
    short: 'Identical copies of the model. Must divide the GPU count.',
    restart: 'model-reload',
  },
  dp_affinity_enabled: {
    label: 'Replica affinity',
    hint: 'Pin each conversation to one replica (keyed on the client\'s user id, session header or first prompt) so its prefix cache is reused. Off hands every request to vLLM\'s own balancer. Takes effect immediately, no reload.',
    short: 'Keep each conversation on one replica so its prefix cache is reused. Off lets vLLM balance every request.',
    restart: 'none',
  },
  dp_spill_threshold: {
    label: 'Spill threshold',
    hint: 'Requests in flight on a replica before new conversations spill to the least-loaded one instead of their pinned replica. Leave blank for auto: `max_num_seqs / 4` (64 with vLLM\'s default of 256). Lower favours balance, higher favours cache hits. Takes effect immediately, no reload.',
    short: 'In-flight requests before new conversations move to the least-loaded replica. Blank = auto (max_num_seqs ÷ 4).',
    restart: 'none',
  },
  prompt_shaping: {
    label: 'Prompt shaping for cache reuse',
    hint: 'Changes LM Warden would make to prompts for this model only so more of them hit the prompt cache (such as reordering). None ship yet. Off: no such changes for this model; the key\'s and the model\'s own settings (thinking, alias parameters, prompt diet) still apply. A key or the install can also switch shaping off; it runs only when all are on. Takes effect on the next request, no reload.',
    short: 'Off: no cache-only changes to this model\'s prompts; its other settings still apply. Takes effect on the next request.',
    restart: 'none',
  },
  thinking_policy: {
    label: 'Thinking policy',
    hint: 'Off: no request to this model thinks, whatever the client or key asks. A key set to "always off" stays off even when this says "client decides". Takes effect on the next request, no reload.',
    short: 'Off stops every request to this model from thinking. Takes effect on the next request.',
    restart: 'none',
  },
  reasoning_budget: {
    label: 'Reasoning budget',
    hint: 'The most tokens a request to this model may spend thinking, whatever the client asks. The effective budget is the smallest of this, the key\'s cap and the request\'s own (Anthropic thinking.budget_tokens, reasoning_effort, or lmw_reasoning_budget). Blank = no limit at this level. Takes effect on the next request, no reload.',
    short: 'Cap on thinking tokens per request. Blank = no limit. Takes effect on the next request.',
    restart: 'none',
  },
  reasoning_budget_mode: {
    label: 'When the budget is spent',
    hint: 'force_answer: close the thinking block and let the model write its reply. stop: end the request at once. Either way the client sees lmw_stop_reason: "reasoning_budget" and the request history records the outcome. A key can set its own mode. Takes effect on the next request, no reload.',
    short: 'force_answer closes the thinking and lets the model answer; stop ends the request.',
    restart: 'none',
  },
  gpu_memory_utilization: {
    label: 'GPU memory utilization',
    hint: 'vLLM only. Fraction of VRAM vLLM may consume per GPU (0.0–1.0, default 0.9). Lower if you hit OOM during paged-attention warmup. llama.cpp has no equivalent — it sizes its own allocation — so this field is hidden for that backend.',
    short: 'Share of each GPU vLLM may use. Lower it after an out-of-memory at startup.',
    restart: 'model-reload',
  },
  engine_vllm_version: {
    label: 'Engine version',
    hint: 'vLLM only. Which vLLM install runs this model: the default one, or another build bundled in the image (for a model the default cannot run). Applies on the next load; the engine log shows the version it started with.',
    short: 'Default engine, or another vLLM build bundled in the image. Applies on next load.',
    restart: 'model-reload',
  },
  dtype: {
    label: 'dtype',
    hint: 'One of `auto`, `float16`, `bfloat16`, `float32`. `auto` follows the model\'s config.',
    short: "Default follows the model's config.",
    restart: 'model-reload',
  },
  quantization: {
    label: 'Quantization',
    hint: 'One of `none`, `awq`, `gptq`, `fp8`, `bitsandbytes`. Most models ship with weights pre-quantized — leave `none` unless you know otherwise.',
    restart: 'model-reload',
  },
  kv_cache_dtype: {
    label: 'KV cache dtype',
    hint: 'One of `auto`, `fp8`, `fp8_e5m2`. `fp8` halves KV cache memory; tiny accuracy impact.',
    restart: 'model-reload',
  },
  n_gpu_layers: {
    label: 'GPU layers',
    hint: 'llama.cpp only. Blank lets llama.cpp size the offload itself, which is the right answer almost always. An explicit number is a deliberate PARTIAL offload -- keeping some layers in CPU RAM so a model that does not fit the card still runs. It works, and it is a performance cliff.',
    short: 'Blank lets llama.cpp size the offload. A number keeps some layers in CPU RAM (slow).',
    restart: 'model-reload',
  },
  mmproj_filename: {
    label: 'Vision projector',
    hint: 'llama.cpp only. The multimodal projector GGUF beside the weights in the same repo, passed as --mmproj. A vision model started without it loads, serves, and silently ignores every image.',
    short: 'Projector GGUF from the same repo. Without it a vision model ignores images.',
    restart: 'model-reload',
  },
  // ---- llama.cpp dials stored inside extra_args -------------------------
  //
  // No column of their own, deliberately -- see @/lib/llamacpp-args. They are
  // controls all the same: "no column" was never a reason for "no control",
  // and hand-typing a flag into Extra args was the only way to reach the three
  // knobs an operator on a 16 GB card reaches for most.
  //
  // Each hint names the trade-off rather than restating the flag, because the
  // control IS the flag; what is not obvious from `--cache-type-k` is what it
  // buys and what it costs.
  flash_attn: {
    label: 'Flash attention',
    hint: "llama.cpp only. Unset leaves the engine on its own default ('auto', resolved at load time against the card); 'on' forces it, 'off' is the escape hatch when a model or quantisation trips over it. Written as --flash-attn in Extra args, so a value typed there by hand appears in this control instead of twice.",
    short: 'Unset follows the engine default (auto). Off is the escape hatch if a model trips on it.',
    restart: 'model-reload',
  },
  cache_type_k: {
    label: 'KV cache type (K)',
    hint: 'llama.cpp only. The main lever for fitting a longer context on a small card: q8_0 roughly halves the K cache against the f16 default, at some quality cost. Unset keeps f16. Written as --cache-type-k in Extra args.',
    short: 'q8_0 roughly halves the K cache against f16, at some quality cost. Unset keeps f16.',
    restart: 'model-reload',
  },
  cache_type_v: {
    label: 'KV cache type (V)',
    hint: 'llama.cpp only. The V half of the same lever; the two are independent flags and quantising only one is a legitimate, if unusual, choice. Unset keeps f16. Written as --cache-type-v in Extra args.',
    short: 'The V half of the same lever, set independently. Unset keeps f16.',
    restart: 'model-reload',
  },
  max_model_len: {
    label: 'Max model length',
    hint: 'Max sequence length (prompt + generation). Lower = less KV cache memory; higher = fits longer contexts. Capped by model\'s training context.',
    short: 'Prompt + output tokens. Lower frees KV-cache memory.',
    restart: 'model-reload',
  },
  block_size: {
    label: 'Block size',
    hint: 'Affects GPU memory granularity; 16 is correct for nearly all deployments. Changing it requires a model reload and invalidates the KV cache.',
    restart: 'model-reload',
  },
  swap_space: {
    label: 'Swap space (GiB)',
    hint: 'GiB of CPU RAM to spill KV cache to under pressure. Default 4. 0 = disable.',
    restart: 'model-reload',
  },
  max_num_seqs: {
    label: 'Max concurrent seqs',
    hint: 'Max concurrent sequences. Higher = more throughput, more memory.',
    restart: 'model-reload',
  },
  max_num_batched_tokens: {
    label: 'Max batched tokens',
    hint: 'Per-step token budget across all sequences. Default = `max_model_len`. Lower to bound step latency.',
    restart: 'model-reload',
  },
  enforce_eager: {
    label: 'Enforce eager',
    hint: 'If true, disable CUDA graphs. Useful for debugging and tiny models; ~5% slower.',
    restart: 'model-reload',
  },
  // Tri-state capability flags (app/settings/routes_api.py
  // _MODEL_TRISTATE_FIELDS). "Auto" is a real answer, not a blank: the chat
  // catalog sniffs the model's own HF config while nobody has stated one.
  // Read fresh out of the DB on every chat turn, so no reload is needed.
  supports_vision: {
    label: 'Vision',
    hint: 'Whether this model can read images. Auto detects it from the model’s HF config; answer explicitly to override what the config says.',
    short: 'Can read images.',
    restart: 'none',
  },
  supports_tools: {
    label: 'Tools',
    hint: 'Whether the chat may offer this model tool calls. Auto uses the built-in default for the architecture.',
    short: 'Chat may offer tool calls.',
    restart: 'none',
  },
  supports_reasoning: {
    label: 'Reasoning',
    hint: 'Whether this model emits a thinking preamble. Drives the "Enable thinking" toggle in chat. Auto uses the built-in default.',
    short: 'Shows “Enable thinking”.',
    restart: 'none',
  },
  trust_remote_code: {
    label: 'Trust remote code',
    hint: 'A stored grant only: it is not passed to the engine, and no longer to the tokenizer either. To let an engine run a repo\u2019s own Python, add --trust-remote-code to Extra args.',
    short: 'Stored grant only, not passed to the engine. Use `--trust-remote-code` in Extra args.',
    restart: 'none',
  },
  disable_log_requests: {
    label: 'Disable log requests',
    hint: 'Suppress per-request vLLM logs. Default off.',
    restart: 'model-reload',
  },
  extra_args: {
    label: 'Extra args (yours only)',
    // The operator's question, verbatim: "why is Extra args empty but
    // Effective argv has so many arguments?" The distinction was correct and
    // invisible. This box holds ONLY what they added; everything else in the
    // command is derived from the fields above and appears in Effective argv.
    hint: 'Only the args YOU add. The rest of the command is derived from the fields above — see Effective argv at the bottom of this page for the whole thing. Yours are appended last, so they win. One per row: `--worker-use-ray` for vLLM, `--threads 8` for llama.cpp. Flags that have their own control above (flash attention, KV cache types) are edited there and do not appear here.',
    short: 'One per line, appended last so they win. The full command is in Effective command.',
    restart: 'model-reload',
  },
  extra_env: {
    label: 'Extra env',
    hint: 'Free-form env vars passed to the engine subprocess. The allowlist is PER-BACKEND and narrowing: vLLM accepts `VLLM_`, `TRITON_`, `NCCL_`, `PYTORCH_`, `TORCH_`, `OMP_`; llama.cpp accepts `GGML_` only, because every llama.cpp flag has an `LLAMA_ARG_*` env twin and allowing that prefix would let a model row re-bind the unauthenticated engine API. Names that point the engine at a plugin, path, directory or config file (ending `_PLUGIN`, `_PATH`, `_DIR`, `_FILE`, `_HOME`, `_ROOT`, or containing `CONFIG`) and `VLLM_SERVER_DEV_MODE`, `VLLM_ALLOW_RUNTIME_LORA_UPDATING`, `VLLM_PLUGINS`, `VLLM_ALLOW_INSECURE_SERIALIZATION` are refused on every backend. `GET /api/system/backends` reports the exact list per backend.',
    short: 'KEY=value per line. Prefixes: vLLM `VLLM_ NCCL_ TORCH_ …`; llama.cpp `GGML_` only.',
    restart: 'model-reload',
  },
};
