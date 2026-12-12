import logging
import os
from dataclasses import dataclass
from pathlib import Path

from app.utils.client_ip import DEFAULT_TRUSTED_PROXIES, parse_trusted_proxies

log = logging.getLogger("vllm_warden.config")

_TRUTHY = {"1", "true", "yes", "on"}

# Recognised VW_RUNAWAY_MODE values; anything else falls back to the off-safe
# default so a typo can never silently arm enforcement on shared prod.
_RUNAWAY_MODES = {"off", "log", "enforce"}


def _env_float(name: str, default: "str | float") -> float:
    """Read a float env var; unset or blank means ``default``.

    A compose file forwards a knob as ``"${NAME:-}"``, which hands the container
    an empty string when the deployment never set it. ``float("")`` would crash
    startup, so blank is "not set". Anything else that is not a number still
    raises: a typo should fail loudly, not fall back quietly.
    """
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return float(default)
    return float(raw)


def _env_int(name: str, default: "str | int") -> int:
    """Read an int env var; unset or blank means ``default`` (see _env_float)."""
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return int(default)
    return int(raw)


def _truthy(raw: str) -> bool:
    return raw.strip().lower() in _TRUTHY


#: The env prefix Prompt Lens had under its former name. No longer read: a variable
#: still set under it is named in one startup warning (``warn_removed_prompt_lens_env``).
REMOVED_ENV_PREFIX = "VW_GODMODE_"


def _prompt_lens_env(suffix: str) -> tuple[str | None, str | None]:
    """``VW_PROMPT_LENS_<suffix>``. Returns (value, the name it came from),
    (None, None) when it is not set; an empty value counts as not set
    (install.sh forwards the variable blank)."""
    name = f"VW_PROMPT_LENS_{suffix}"
    if os.environ.get(name, "").strip():
        return os.environ[name], name
    return None, None


def warn_removed_prompt_lens_env() -> list[str]:
    """Log ONE warning when a variable under the removed prefix is still set
    (non-empty): it is no longer read, so the feature would silently stay off.
    Returns the variable names (sorted), empty when there are none."""
    stale = sorted(
        k for k, v in os.environ.items() if k.startswith(REMOVED_ENV_PREFIX) and v.strip()
    )
    if stale:
        log.warning(
            "%s is no longer read; set %s instead (same meaning)",
            ", ".join(stale),
            ", ".join("VW_PROMPT_LENS_" + k[len(REMOVED_ENV_PREFIX) :] for k in stale),
        )
    return stale


def _parse_trusted_proxies(raw: str) -> tuple[str, ...]:
    """VW_TRUSTED_PROXIES: comma-separated CIDRs. Blank = the built-in
    default (loopback + private ranges); "none" = trust no peer. A malformed
    entry raises, so a typo fails start-up instead of changing who is
    trusted."""
    if not raw.strip():
        return DEFAULT_TRUSTED_PROXIES
    if raw.strip().lower() == "none":
        return ()
    specs = tuple(p.strip() for p in raw.split(",") if p.strip())
    try:
        parse_trusted_proxies(specs)
    except ValueError as exc:
        raise ValueError(f"VW_TRUSTED_PROXIES: {exc}") from exc
    return specs


def _parse_origins(raw: str) -> tuple[str, ...]:
    out = []
    for part in raw.split(","):
        cleaned = part.strip().rstrip("/")
        if cleaned:
            out.append(cleaned)
    return tuple(out)


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    hf_cache_dir: Path
    cookie_secret: str
    container_gpu_count: int
    bind_host: str = "0.0.0.0"
    bind_port: int = 8080
    # Max time wait_for_health waits for the engine's /health to answer 200
    # before the load is marked failed. #275 — NVFP4/Blackwell first loads
    # (FlashInfer GEMM autotuning, data-parallel process counts) routinely
    # exceed 600s without the engine ever crashing. Configurable via env
    # override, same pattern as warmup_probe_timeout_s below.
    load_timeout_s: float = 600.0
    # Max time the warmup verification probe waits for a successful
    # POST /v1/completions before marking the load failed. Closes the
    # window between /health 200 and actual serving readiness (e.g.
    # Qwen3-VL's _warmup_mm_processor). Configurable via env override.
    warmup_probe_timeout_s: float = 600.0
    # --- Model load stall policy (2026-10-18) -------------------------------
    # Replaces the plain wall-clock deadline with a progress-aware policy.
    # ``load_stall_warn_s`` is the amber-warning threshold: no progress
    # (excluding CPU) for this many seconds -> ``stalled`` verdict.
    # ``load_stall_timeout_s`` is the give-up threshold: no progress INCLUDING
    # CPU for this many seconds -> ``give_up`` verdict.
    # ``load_max_s`` is the absolute cap: ``now - started_at >= max_s`` -> give
    # up regardless of progress. Defaults to ``max(7200.0, 3 * load_timeout_s)``
    # when ``VW_LOAD_MAX_S`` is unset; the operator's value wins when set.
    load_stall_warn_s: float = 300.0
    load_stall_timeout_s: float = 1200.0
    load_max_s: float = 7200.0
    # Server-side wall-clock backstop for a single proxied request (streaming
    # or not). 0.0 = disabled (default; behaviour-identical to pre-reaper).
    # When > 0, a streamed generation that has run longer than this many
    # seconds is torn down: the upstream vLLM socket is closed so the engine
    # aborts the generation and frees its KV blocks, and the scheduler slot is
    # released. This is the guaranteed reaper for the "client abandoned the
    # request but the TCP connection stayed transport-alive" case, where no
    # http.disconnect ever reaches uvicorn and Starlette never cancels the
    # body iterator — so nothing else can reclaim the slot. Set to a real
    # value (e.g. 600) in the deployment env to bound worst-case slot pinning.
    request_max_wall_s: float = 0.0
    # Verified finding #4: a stream that sends nothing for this long (headers or the next chunk)
    # is a stalled engine and is ended; a non-stream request with no request_max_wall_s gets
    # nonstream_max_s as its deadline (engines answer non-stream requests only when done).
    upstream_idle_s: float = 300.0
    nonstream_max_s: float = 1800.0
    # Heuristic prefill speed (tokens/s) behind the in-flight table's "slow"
    # flag: a prefilling request is slow past max(3 s, 4 x fresh tokens / this).
    # Deliberately conservative; it is a hint, not a measurement.
    prefill_tok_s_hint: float = 2000.0
    session_access_ttl_minutes: int = 15
    session_refresh_ttl_days: int = 7
    allowed_origins: tuple[str, ...] = ("http://localhost:3000",)
    trust_proxy_origin: bool = False
    # Peers (CIDRs) whose X-Forwarded-For is believed when a security decision
    # is keyed on the client's address -- today the login and bearer throttles
    # (app/auth/throttle.py, app/utils/client_ip.py::trusted_client_ip).
    # VW_TRUSTED_PROXIES; blank = loopback + private ranges, "none" = trust no
    # peer (key on the socket address only).
    trusted_proxies: tuple[str, ...] = DEFAULT_TRUSTED_PROXIES
    # When no origin is configured, accept the origin this request was actually
    # addressed to (see app/auth/origin.py). Defaults False so the documented
    # Settings-level guarantee below still holds: constructing
    # Settings(allowed_origins=()) blocks every origin. Only load_settings
    # turns this on, and only when the operator configured nothing.
    derive_origin_from_request: bool = False
    sse_ticket_ttl_seconds: int = 60
    # #160 — which engine driver Supervisor uses to run the vLLM engine.
    # "local" = in-container subprocess (default, behaviour-identical to
    # pre-#160); "docker" = sibling container via the host docker socket
    # (requires VLLM_ENGINE_IMAGE; image-channel resolution lands in P2/#161).
    engine_driver: str = "local"
    # Prompt Lens (live prompt/output viewer) — ON by default (#346). When off the
    # proxy hot path is byte-identical to pre-Prompt Lens: no hub call happens at
    # any tap. All bounds are read once at startup into PromptLensHub.
    prompt_lens_enabled: bool = True
    # Which env variable set prompt_lens_enabled: "VW_PROMPT_LENS_ENABLED", or
    # None (not set: the default). The
    # runtime setting ``prompt_lens_enabled`` (Settings page) overrides it while
    # the app runs: app/proxy/prompt_lens_switch.py.
    prompt_lens_env_var: str | None = None
    prompt_lens_ring_events: int = 2000
    prompt_lens_ring_chars: int = 4_000_000
    prompt_lens_max_prompt_chars: int = 16000
    # Display-only capture window: when a prompt exceeds prompt_lens_max_prompt_chars
    # the tap keeps the head PLUS this many chars from the tail (joined by an
    # elision marker), so the newest turn — which lives at the tail — survives
    # even under a giant repeated system prompt. Never affects the forwarded
    # request. 0 = pure head-slice (pre-#tail behaviour).
    prompt_lens_prompt_tail_chars: int = 4000
    # Prompt Lens media store (spec 2026-08-03 — inline images). Bounds for the
    # out-of-band image blob store; only consulted when prompt_lens_enabled.
    prompt_lens_media_store_chars: int = 64_000_000
    prompt_lens_max_image_chars: int = 14_000_000
    prompt_lens_max_images_per_req: int = 16
    # Wider window of the structured prompt capture kept for the dock's
    # whole-section fetch (G9). Display only; bounded by the section store.
    prompt_lens_section_prompt_chars: int = 256_000
    # The whole-section store (G9, app/proxy/prompt_lens_sections.py): every stored
    # section text and wide prompt together, one channel's cap, and how long a
    # finished request's sections stay. In memory only.
    prompt_lens_section_chars: int = 16_000_000
    prompt_lens_section_max_chars: int = 2_000_000
    prompt_lens_section_ttl_s: float = 600.0
    # Prompt Lens scores (analysis spec 10; app/lens/scorer_job.py): how often the
    # scorer looks for sessions that went quiet, and how long a session must have
    # been quiet to be scored.
    lens_scorer_interval_s: float = 60.0
    lens_quiet_s: float = 600.0
    # The Prompt Lens API and MCP (app/lens/limits.py): calls a minute per credential.
    lens_rate_key_per_min: int = 60
    lens_rate_admin_per_min: int = 300
    # Content logging (diagnostic) — see app/proxy/content_log.py. Disabled by
    # default; when off the proxy forward path is byte-identical to a build
    # without it. Hard-scoped to an explicit token allowlist so this can run on
    # a shared server without ever logging all traffic: a request is logged
    # only when content_log_enabled is True AND its token id is in
    # content_log_tokens.
    #
    # Two independent caps, and NEITHER has a value meaning "unlimited":
    #   content_log_max_chars bounds one RECORD (prompt and completion
    #     separately). A negative value is clamped to 0 by load_settings and
    #     again in content_log._cap -- it is not an escape hatch.
    #   content_log_max_bytes bounds the FILE. On reaching it the sink STOPS
    #     writing and warns once; it does not rotate and does not delete. The
    #     Hub template pins vllm-warden-data at 10 GiB shared with the SQLite
    #     database, so 512 MiB leaves the database an order of magnitude of
    #     headroom while still holding roughly 6,000 records at the 80 KB an
    #     80,000-char record costs. <= 0 switches the cap off, matching
    #     engine_log_max_bytes above.
    #
    # content_log_path defaults to <data_dir>/logs/content.jsonl -- see
    # load_settings. It MUST follow data_dir: pinned to a literal /data it
    # escaped a moved VW_DATA_DIR onto the container's writable layer, filling
    # the node's disk instead of the PVC and vanishing on restart.
    content_log_enabled: bool = False
    content_log_tokens: frozenset[str] = frozenset()
    content_log_path: Path = Path("/data/logs/content.jsonl")
    content_log_max_chars: int = 40000
    content_log_max_bytes: int = 512 * 1024 * 1024
    # The public compliance page (issue #376, app/compliance): the LM Warden OS summary
    # (LM_COMPLIANCE_SUMMARY_PATH) and, on a paid build, LM Warden's own public statements,
    # which the Enterprise image ships at a fixed path.
    compliance_summary_path: Path = Path(
        "/usr/share/doc/lm-warden-os/compliance/public/summary.json"
    )
    compliance_lmw_summary_path: Path = Path(
        "/usr/share/doc/lm-warden/compliance/public/summary.json"
    )
    # Debug capture (app/proxy/capture.py): a key's opt-in, time-limited record of
    # exact request bodies and raw responses, for replay. One directory on the
    # data volume; oldest deleted past capture_max_bytes. Off unless a key's
    # capture_until is in the future.
    capture_dir: Path = Path("/data/capture")
    capture_max_bytes: int = 120 * 1024**3
    # Largest /v1 request body (verified finding #5); app/utils/body_cap.py.
    max_request_body_mb: int = 64
    capture_resp_max_bytes: int = 8 * 1024**2
    # Runaway-generation detector (app/proxy/runaway.py) — see
    # docs/superpowers/specs/2026-07-21-runaway-detector-design.md. Off by
    # default: when runaway_mode == "off" the proxy forward path is
    # byte-identical to a build without the detector — no detector is
    # constructed and NO upstream stream-forcing happens. "log" runs the
    # detector and records a would-trip incident via the content-logger sink
    # without interrupting; "enforce" tears the generation down on a trip. The
    # three thresholds carry conservative defaults so a confident pathology
    # signal is required before any teardown.
    runaway_mode: str = "off"
    runaway_think_budget: int = 24000
    runaway_repeat_max: int = 6
    runaway_hard_max: int = 96000

    # --- Engine watchdog (2026-08-17) --------------------------------------
    # The exit watcher waits on the `vllm serve` WRAPPER, but vLLM v1 runs EngineCore
    # and the TP workers underneath it. Four times on 2026-08-17 EngineCore died
    # while the wrapper stayed alive, so the wait never returned, the row kept
    # status='loaded', and the proxy forwarded to a dead engine indefinitely.
    # The watchdog probes the engine's OWN /health instead.
    watchdog_enabled: bool = True
    watchdog_interval_s: float = 30.0
    watchdog_failure_threshold: int = 3  # ~90s before declaring death
    watchdog_max_restarts: int = 3  # per window, then leave it failed
    watchdog_restart_window_s: float = 3600.0
    watchdog_crash_keep: int = 20  # crash dirs retained per model
    # Bytes of engine log copied into each crash dir. Was the WHOLE log, which
    # made /data occupancy `watchdog_crash_keep x current log size` -- a moving
    # target that grows with uptime, not a ceiling. Measured 2026-08-18: 20
    # crash dirs x a 6.8 MB log = 131 MB, all of the volume's usage. The log is
    # append-only across loads and never rotated, so a longer-lived engine
    # simply makes every copy bigger. A tail is what anyone reads anyway -- the
    # crash is at the END of the file.
    watchdog_crash_log_bytes: int = 4 * 1024 * 1024
    # Rotate the live engine log once it passes this, keeping one .1 alongside.
    # /data also holds the SQLite DB, and filling it takes the database down
    # with it -- the 2026-06-15 ENOSPC incident.
    engine_log_max_bytes: int = 32 * 1024 * 1024

    # --- Chat2 attachments (2026-08-23) ------------------------------------
    chat_quota_user_bytes: int = 2 * 1024**3
    chat_quota_free_floor_bytes: int = 5 * 1024**3
    chat_attachment_ttl_days: int = 90

    # --- Per-request history (app/stats/request_history.py) ----------------
    # One row per completed /v1 request, in SQLite. Pruned by age AND by row
    # count, because either alone fails: a quiet deployment would keep a
    # trickle forever under a count cap, and a load test at 10 req/s writes
    # ~860k rows a day under an age cap. 30 days is four times the widest
    # window the stats page offers (7d), so the 7d view is always served in
    # full and a last-N latency basis still has depth when traffic is thin.
    # The session forest needs 30 complete days of rolling history to compute
    # its statistics (spec §3). Each row is approximately 300 bytes (request
    # metadata, timings, and forest fields), so the 1M row cap keeps roughly
    # 300 MB on the 10 GiB data volume at the pathological case.
    request_history_retention_days: int = 30
    request_history_max_rows: int = 1_000_000

    @property
    def db_path(self) -> Path:
        return self.data_dir / "vllm-warden.db"

    @property
    def logs_dir(self) -> Path:
        return self.data_dir / "logs"

    @property
    def crashes_dir(self) -> Path:
        return self.data_dir / "crashes"

    @property
    def hf_token_path(self) -> Path:
        return self.data_dir / "hf-token"


def load_settings() -> Settings:
    data_dir = Path(os.environ.get("VW_DATA_DIR", "/data"))
    # Environment settings saved through the API (Settings) replace the
    # environment's before anything below reads it. VW_DATA_DIR itself never comes from the
    # database: it is where the database lives.
    from app.settings.env_overrides import apply_container_overrides

    apply_container_overrides(data_dir / "vllm-warden.db", os.environ)
    # HF model cache lives on its own PVC in production so the data PVC can
    # stay small. Compose mounts the cache at /root/.cache/huggingface to
    # match the HF library default; VW_HF_CACHE_DIR overrides that path.
    hf_cache_dir = Path(os.environ.get("VW_HF_CACHE_DIR", "/root/.cache/huggingface"))
    secret = os.environ.get("VW_COOKIE_SECRET")
    # A compose ${VAR:?message} interpolation rendered by an orchestrator
    # that substitutes the message when the variable is unset is ~75
    # printable characters and would pass the length check below -- the app
    # would then sign every session cookie with a constant published in the
    # public catalogue (#233). A real secret never contains whitespace, so
    # whitespace is the discriminator for a rendered placeholder.
    if secret and any(ch.isspace() for ch in secret):
        raise RuntimeError(
            "VW_COOKIE_SECRET contains whitespace, so it is not a secret but "
            "a rendered compose ${VAR:?...} placeholder message. Generate a "
            "secret and set VW_COOKIE_SECRET to it: openssl rand -hex 24"
        )
    if not secret or len(secret) < 32:
        raise RuntimeError("VW_COOKIE_SECRET must be set and >=32 chars")
    gpu_count = _env_int("VW_CONTAINER_GPU_COUNT", "0")
    # `None` when unset, distinct from a set-but-blank value. Both mean "not
    # configured" here, but reading it with a default would make an unset var
    # look configured and silently disable derivation.
    raw_origins = os.environ.get("VW_FRONTEND_ORIGIN") or ""
    # An unset or explicitly-empty VW_FRONTEND_ORIGIN means "nobody told us our
    # public URL" — the normal state behind a reverse proxy, since nothing in
    # the deploy flow knows it at container-build time.
    #
    # The localhost fallback STAYS, because local development is genuinely
    # cross-origin: the frontend dev server runs on :3000 while this API is on
    # :8080, so the browser's Origin never equals the host it addressed and
    # derivation alone would reject every dev request.
    #
    # What the fallback could not do is serve a proxied install, where
    # localhost is never the browser's origin — so every request carrying a
    # real Origin was 403'd and every page reload logged the operator out. The
    # old comment claimed this fallback existed so a blank value would not
    # "silently lock admins out of refresh"; it did precisely that.
    #
    # So derivation is added ALONGSIDE it rather than replacing it: an
    # unconfigured deployment accepts both the dev origin and whatever host it
    # is actually served on. Configuring VW_FRONTEND_ORIGIN is a deliberate act
    # — that allowlist is then honoured exactly, with derivation off.
    #
    # The Settings-level fail-closed guarantee is unchanged: constructing
    # Settings(allowed_origins=()) directly — with derive_origin_from_request
    # and trust_proxy_origin both False — still blocks every origin.
    configured = _parse_origins(raw_origins)
    derive_origin_from_request = not configured
    allowed_origins = configured or ("http://localhost:3000",)
    trust_proxy_origin = _truthy(os.environ.get("VW_TRUST_PROXY_ORIGIN", ""))
    trusted_proxies = _parse_trusted_proxies(os.environ.get("VW_TRUSTED_PROXIES", ""))
    load_timeout_s = _env_float("VW_LOAD_TIMEOUT_S", "600.0")
    warmup_probe_timeout_s = _env_float("VW_WARMUP_PROBE_TIMEOUT_S", "600.0")
    load_stall_warn_s = _env_float("VW_LOAD_STALL_WARN_S", "300.0")
    load_stall_timeout_s = _env_float("VW_LOAD_STALL_TIMEOUT_S", "1200.0")
    _raw_load_max_s = os.environ.get("VW_LOAD_MAX_S")
    if _raw_load_max_s is not None:
        load_max_s = float(_raw_load_max_s)
    else:
        load_max_s = max(7200.0, 3 * load_timeout_s)
    engine_driver = os.environ.get("VW_ENGINE_DRIVER", "local")
    watchdog_enabled = _truthy(os.environ.get("VW_WATCHDOG_ENABLED", "1"))
    watchdog_interval_s = _env_float("VW_WATCHDOG_INTERVAL_S", "30.0")
    watchdog_failure_threshold = _env_int("VW_WATCHDOG_FAILURE_THRESHOLD", "3")
    watchdog_max_restarts = _env_int("VW_WATCHDOG_MAX_RESTARTS", "3")
    watchdog_restart_window_s = _env_float("VW_WATCHDOG_RESTART_WINDOW_S", "3600.0")
    watchdog_crash_keep = _env_int("VW_WATCHDOG_CRASH_KEEP", "20")
    watchdog_crash_log_bytes = int(
        os.environ.get("VW_WATCHDOG_CRASH_LOG_BYTES", str(4 * 1024 * 1024))
    )
    engine_log_max_bytes = _env_int("VW_ENGINE_LOG_MAX_BYTES", str(32 * 1024 * 1024))
    prompt_lens_raw, prompt_lens_env_var = _prompt_lens_env("ENABLED")
    # On unless the env says otherwise (owner decision 2026-11-26, #346).
    prompt_lens_enabled = True if prompt_lens_raw is None else _truthy(prompt_lens_raw)
    prompt_lens_ring_events = int(_prompt_lens_env("RING_EVENTS")[0] or "2000")
    prompt_lens_ring_chars = int(_prompt_lens_env("RING_CHARS")[0] or "4000000")
    prompt_lens_max_prompt_chars = int(_prompt_lens_env("MAX_PROMPT_CHARS")[0] or "16000")
    prompt_lens_prompt_tail_chars = int(_prompt_lens_env("PROMPT_TAIL_CHARS")[0] or "4000")
    prompt_lens_media_store_chars = int(_prompt_lens_env("MEDIA_STORE_CHARS")[0] or "64000000")
    prompt_lens_max_image_chars = int(_prompt_lens_env("MAX_IMAGE_CHARS")[0] or "14000000")
    prompt_lens_max_images_per_req = int(_prompt_lens_env("MAX_IMAGES_PER_REQ")[0] or "16")
    prompt_lens_section_prompt_chars = int(_prompt_lens_env("SECTION_PROMPT_CHARS")[0] or "256000")
    prompt_lens_section_chars = int(_prompt_lens_env("SECTION_CHARS")[0] or "16000000")
    prompt_lens_section_max_chars = int(_prompt_lens_env("SECTION_MAX_CHARS")[0] or "2000000")
    prompt_lens_section_ttl_s = float(_prompt_lens_env("SECTION_TTL_S")[0] or "600")
    lens_rate_key_per_min = max(1, _env_int("VW_LENS_RATE_KEY_PER_MIN", "60"))
    lens_rate_admin_per_min = max(1, _env_int("VW_LENS_RATE_ADMIN_PER_MIN", "300"))
    request_max_wall_s = _env_float("VW_REQUEST_MAX_WALL_S", "0.0")
    upstream_idle_s = max(1.0, _env_float("VW_UPSTREAM_IDLE_S", "300"))
    nonstream_max_s = max(1.0, _env_float("VW_NONSTREAM_MAX_S", "1800"))
    try:
        prefill_tok_s_hint = _env_float("VW_PREFILL_TOK_S_HINT", "2000")
    except ValueError:
        prefill_tok_s_hint = 2000.0
    if prefill_tok_s_hint <= 0:
        prefill_tok_s_hint = 2000.0
    content_log_enabled = _truthy(os.environ.get("VW_CONTENT_LOG_ENABLED", ""))
    # Comma-separated token ids; blanks dropped. Empty/unset => log nothing
    # (the gate in content_log.should_log also requires the flag above).
    content_log_tokens = frozenset(
        t.strip() for t in os.environ.get("VW_CONTENT_LOG_TOKENS", "").split(",") if t.strip()
    )
    # Defaults UNDER data_dir rather than to a literal /data/logs. VW_DATA_DIR
    # is a knob the PodWarden Hub template exposes and interpolates; with the
    # literal, moving it left the content log writing to /data/logs -- no
    # longer the mounted volume, so records landed on the container's writable
    # layer, filled the NODE's disk instead of the PVC, and vanished on
    # restart. Silent on all three counts. An explicit VW_CONTENT_LOG_PATH
    # still wins: pointing it at another volume is a legitimate choice.
    # Blank counts as unset -- the Hub compose renders "${VW_CONTENT_LOG_PATH:-}"
    # and an empty value would otherwise become Path("") == Path("."), the
    # process CWD.
    _content_log_path_raw = os.environ.get("VW_CONTENT_LOG_PATH", "").strip()
    content_log_path = (
        Path(_content_log_path_raw)
        if _content_log_path_raw
        else data_dir / "logs" / "content.jsonl"
    )
    # A character count has no negative reading. `-1` used to disable the cap
    # entirely -- an undocumented escape hatch, and the value an operator
    # naturally reaches for because VW_REQUEST_MAX_WALL_S=0 does mean "no cap".
    # Clamped to 0 (capture nothing) and said out loud: fail-safe beats
    # unbounded records on the volume that also holds the database.
    content_log_max_chars = _env_int("VW_CONTENT_LOG_MAX_CHARS", "40000")
    if content_log_max_chars < 0:
        log.warning(
            "VW_CONTENT_LOG_MAX_CHARS=%d is negative; there is no value that "
            "means unlimited. Clamped to 0 (records keep their metadata and "
            "capture no prompt or completion text). Raise the number to "
            "capture more.",
            content_log_max_chars,
        )
        content_log_max_chars = 0
    # Bounds the FILE, not a record. Fail-safe: the sink stops writing and
    # warns once on reaching this -- no rotation, no deletion. Same shape and
    # same <= 0 = off convention as VW_ENGINE_LOG_MAX_BYTES.
    content_log_max_bytes = _env_int("VW_CONTENT_LOG_MAX_BYTES", str(512 * 1024 * 1024))
    _compliance_raw = os.environ.get("LM_COMPLIANCE_SUMMARY_PATH", "").strip()
    compliance_summary_path = (
        Path(_compliance_raw) if _compliance_raw else Settings.compliance_summary_path
    )
    _capture_dir_raw = os.environ.get("VW_CAPTURE_DIR", "").strip()
    capture_dir = Path(_capture_dir_raw) if _capture_dir_raw else data_dir / "capture"
    capture_max_bytes = int(_env_float("VW_CAPTURE_MAX_GB", "120") * 1024**3)
    max_request_body_mb = max(1, _env_int("VW_MAX_REQUEST_BODY_MB", "64"))
    # Unknown / typo'd modes fall back to "off" so the forward path stays
    # byte-identical rather than silently arming enforcement on shared prod.
    runaway_mode = os.environ.get("VW_RUNAWAY_MODE", "off").strip().lower()
    if runaway_mode not in _RUNAWAY_MODES:
        runaway_mode = "off"
    runaway_think_budget = _env_int("VW_RUNAWAY_THINK_BUDGET", "24000")
    runaway_repeat_max = _env_int("VW_RUNAWAY_REPEAT_MAX", "6")
    runaway_hard_max = _env_int("VW_RUNAWAY_HARD_MAX", "96000")
    chat_quota_user_bytes = _env_int("VW_CHAT_QUOTA_USER_BYTES", 2 * 1024**3)
    chat_quota_free_floor_bytes = _env_int("VW_CHAT_QUOTA_FREE_FLOOR_BYTES", 5 * 1024**3)
    chat_attachment_ttl_days = _env_int("VW_CHAT_ATTACHMENT_TTL_DAYS", 90)
    request_history_retention_days = _env_int("VW_REQUEST_HISTORY_RETENTION_DAYS", "30")
    request_history_max_rows = _env_int("VW_REQUEST_HISTORY_MAX_ROWS", "1000000")
    return Settings(
        data_dir=data_dir,
        hf_cache_dir=hf_cache_dir,
        cookie_secret=secret,
        container_gpu_count=gpu_count,
        allowed_origins=allowed_origins,
        trust_proxy_origin=trust_proxy_origin,
        trusted_proxies=trusted_proxies,
        derive_origin_from_request=derive_origin_from_request,
        load_timeout_s=load_timeout_s,
        warmup_probe_timeout_s=warmup_probe_timeout_s,
        load_stall_warn_s=load_stall_warn_s,
        load_stall_timeout_s=load_stall_timeout_s,
        load_max_s=load_max_s,
        engine_driver=engine_driver,
        watchdog_enabled=watchdog_enabled,
        watchdog_interval_s=watchdog_interval_s,
        watchdog_failure_threshold=watchdog_failure_threshold,
        watchdog_max_restarts=watchdog_max_restarts,
        watchdog_restart_window_s=watchdog_restart_window_s,
        watchdog_crash_keep=watchdog_crash_keep,
        watchdog_crash_log_bytes=watchdog_crash_log_bytes,
        engine_log_max_bytes=engine_log_max_bytes,
        prompt_lens_enabled=prompt_lens_enabled,
        prompt_lens_env_var=prompt_lens_env_var,
        prompt_lens_ring_events=prompt_lens_ring_events,
        prompt_lens_ring_chars=prompt_lens_ring_chars,
        prompt_lens_max_prompt_chars=prompt_lens_max_prompt_chars,
        prompt_lens_prompt_tail_chars=prompt_lens_prompt_tail_chars,
        prompt_lens_media_store_chars=prompt_lens_media_store_chars,
        prompt_lens_max_image_chars=prompt_lens_max_image_chars,
        prompt_lens_max_images_per_req=prompt_lens_max_images_per_req,
        prompt_lens_section_prompt_chars=prompt_lens_section_prompt_chars,
        prompt_lens_section_chars=prompt_lens_section_chars,
        prompt_lens_section_max_chars=prompt_lens_section_max_chars,
        prompt_lens_section_ttl_s=prompt_lens_section_ttl_s,
        lens_rate_key_per_min=lens_rate_key_per_min,
        lens_rate_admin_per_min=lens_rate_admin_per_min,
        request_max_wall_s=request_max_wall_s,
        upstream_idle_s=upstream_idle_s,
        nonstream_max_s=nonstream_max_s,
        prefill_tok_s_hint=prefill_tok_s_hint,
        content_log_enabled=content_log_enabled,
        content_log_tokens=content_log_tokens,
        content_log_path=content_log_path,
        content_log_max_chars=content_log_max_chars,
        content_log_max_bytes=content_log_max_bytes,
        capture_dir=capture_dir,
        compliance_summary_path=compliance_summary_path,
        capture_max_bytes=capture_max_bytes,
        max_request_body_mb=max_request_body_mb,
        runaway_mode=runaway_mode,
        runaway_think_budget=runaway_think_budget,
        runaway_repeat_max=runaway_repeat_max,
        runaway_hard_max=runaway_hard_max,
        chat_quota_user_bytes=chat_quota_user_bytes,
        chat_quota_free_floor_bytes=chat_quota_free_floor_bytes,
        chat_attachment_ttl_days=chat_attachment_ttl_days,
        request_history_retention_days=request_history_retention_days,
        request_history_max_rows=request_history_max_rows,
    )
