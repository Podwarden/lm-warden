"""Every environment setting LM Warden reads, described once.

Two groups:

* ``kv-connector``: the ``LMW_KV_*`` variables the lmw_kv connector reads inside the engine
  (``app/runtime/backends/vllm/env.py::LMW_KV_TUNING_ENV``). A value saved here is the global
  default for every model with the KV store on and reaches the engine at its next load; a
  model's own ``extra_env`` still wins.
* the container groups: the ``VW_*`` / ``LM_*`` / ``HF_*`` variables the api reads from its
  environment (``app/config.py`` and a few modules). A value saved here replaces the
  environment's at the next api start (``app/settings/env_overrides.py``).

Some variables can never come from the database, and are listed read-only with the reason:
secrets, the data directory (the database lives there), mounts and compose-level values,
values with their own runtime setting, and the security and privacy boundaries an operator
must set on the host on purpose (allowed origins, trusted proxies, content logging).

Values are stored in the ``settings`` table under ``env:<NAME>`` as the exact string the
process reads (``coerce``).
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

GROUP_KV = "kv-connector"
GROUP_LOADING = "model-loading"
GROUP_PROXY = "proxy"
GROUP_SAFETY = "runaway-generation"
GROUP_STORAGE = "storage-and-retention"
GROUP_MONITORING = "monitoring"
GROUP_NETWORK = "network-and-security"
GROUP_PRIVACY = "content-logging"
GROUP_INSTALL = "install"

APPLIES_MODEL_LOAD = "model-load"
APPLIES_API_RESTART = "warden-restart"

PREFIX = "env:"

_LOCK_SECRET = "a secret; set it in the host environment"
_LOCK_INSTALL = "set by the installation (compose file or host); change it there"
_LOCK_SECURITY = "a security boundary; set it in the host environment on purpose"
_LOCK_PRIVACY = "writes prompts to disk; arm it in the host environment on purpose"


@dataclass(frozen=True)
class EnvSetting:
    name: str
    group: str
    description: str
    kind: str = "str"  # int | float | bool | choice | str | csv
    default: str = ""
    minimum: float | None = None
    maximum: float | None = None
    choices: tuple[str, ...] = ()
    applies: str = APPLIES_API_RESTART
    locked_reason: str = ""
    secret: bool = False
    #: the runtime setting that already controls this variable (edit that one instead)
    managed_by: str = ""
    #: bool kind: the strings the process reads as on / off
    on_off: tuple[str, str] = ("1", "0")
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def editable(self) -> bool:
        return not self.locked_reason and not self.managed_by


def _kv(name: str, description: str, **kw: Any) -> EnvSetting:
    return EnvSetting(name, GROUP_KV, description, applies=APPLIES_MODEL_LOAD, **kw)


def _int(name: str, group: str, default: str, lo: float, hi: float, text: str) -> EnvSetting:
    return EnvSetting(name, group, text, kind="int", default=default, minimum=lo, maximum=hi)


def _float(name: str, group: str, default: str, lo: float, hi: float, text: str) -> EnvSetting:
    return EnvSetting(name, group, text, kind="float", default=default, minimum=lo, maximum=hi)


def _locked(name: str, group: str, reason: str, text: str, **kw: Any) -> EnvSetting:
    return EnvSetting(name, group, text, locked_reason=reason, **kw)


def _managed(name: str, group: str, setting: str, text: str, **kw: Any) -> EnvSetting:
    return EnvSetting(name, group, text, managed_by=setting, **kw)


_KV = [
    _kv(
        "LMW_KV_WINDOW_CHUNK_TOKENS",
        "Store each sliding-window layer's window at every N-token boundary of a prompt, not only "
        "at its end, so a later prompt that shares only the first part can resume there. Stores "
        "more bytes per token. 0 = off. Only models with sliding-window layers use it.",
        kind="int",
        default="0",
        minimum=0,
        maximum=1_000_000,
    ),
    _kv(
        "LMW_KV_SHADOW_CHUNK_TOKENS",
        "The chunk the always-on 'what would per-chunk storage save' counters assume.",
        kind="int",
        default="256",
        minimum=1,
        maximum=1_000_000,
    ),
    _kv(
        "LMW_KV_LOAD_POLICY",
        "calibrated: load only what the cost model says beats recomputing it. always: load the "
        "whole stored prefix.",
        kind="choice",
        default="calibrated",
        choices=("calibrated", "always"),
    ),
    _kv(
        "LMW_KV_MIN_LOAD_TOKENS",
        "Never load fewer tokens than this from the store; 0 = the cost model decides.",
        kind="int",
        default="0",
        minimum=0,
        maximum=1_000_000,
    ),
    _kv(
        "LMW_KV_PREFETCH",
        "On a lookup that finds blocks only on NVMe, promote them into RAM in the background.",
        kind="bool",
        default="1",
    ),
    _kv(
        "LMW_KV_COPY_BATCH",
        "Move a step's blocks with a few batched copies per layer instead of one per block.",
        kind="bool",
        default="0",
    ),
    _kv(
        "LMW_KV_COPY_BATCH_MB",
        "Largest batch for the batched copy, in MB.",
        kind="int",
        default="32",
        minimum=1,
        maximum=4096,
    ),
    _kv(
        "LMW_KV_COPY_KERNEL",
        "Move blocks with one Triton kernel launch for every layer (needs Triton and a GPU; "
        "checks itself on first use and falls back).",
        kind="bool",
        default="0",
    ),
    _kv(
        "LMW_KV_SAVE_DIRECT",
        "Write saved blocks from the GPU straight into the store's shared memory, skipping the "
        "staging buffer.",
        kind="bool",
        default="0",
    ),
    _kv(
        "LMW_KV_SAVE_SYNC",
        "Save synchronously on the engine's step (the old path; slower, for diagnosis).",
        kind="bool",
        default="0",
    ),
    _kv(
        "LMW_KV_STAGING_MB",
        "Size of each pinned staging buffer for saves, in MB.",
        kind="int",
        default="256",
        minimum=1,
        maximum=65536,
    ),
    _kv(
        "LMW_KV_STAGING_BUFS",
        "Number of staging buffers per engine worker.",
        kind="int",
        default="4",
        minimum=1,
        maximum=64,
    ),
    _kv(
        "LMW_KV_STAGING_WAIT_S",
        "Seconds a step waits for a free staging buffer before dropping its saves.",
        kind="float",
        default="5",
        minimum=0,
        maximum=600,
    ),
    _kv(
        "LMW_KV_LOOKUP_TIMEOUT_S",
        "Deadline for a store lookup on the scheduler thread, in seconds; slower is a miss.",
        kind="float",
        default="0.3",
        minimum=0.001,
        maximum=60,
    ),
    _kv(
        "LMW_KV_LOOKUP_ASYNC",
        "Run lookups on a thread instead of inline (experimental).",
        kind="bool",
        default="0",
    ),
    _kv(
        "LMW_KV_LOOKUP_ASYNC_S",
        "Longest an asynchronous lookup may take, in seconds.",
        kind="float",
        default="1.0",
        minimum=0.001,
        maximum=60,
    ),
    _kv(
        "LMW_KV_WATCH_S",
        "How often an idle engine worker checks that the store it mapped is still the live one, "
        "in seconds.",
        kind="float",
        default="5",
        minimum=0.1,
        maximum=3600,
    ),
    _kv(
        "LMW_KV_GPU_CODEC_MB",
        "Largest GPU compression batch, in MB (needs compression on).",
        kind="int",
        default="32",
        minimum=1,
        maximum=4096,
    ),
    _kv(
        "LMW_KV_GPU_CODEC_BUFS",
        "Number of GPU compression scratch buffers (at least 2).",
        kind="int",
        default="4",
        minimum=2,
        maximum=64,
    ),
    _kv(
        "LMW_KV_RAM_PACK",
        "RAM packing ratio for compressed blocks (for example 0.73); blank, 0 or 1 = off. Needs "
        "GPU compression.",
        kind="float",
        default="",
        minimum=0,
        maximum=1,
    ),
]

_CONTAINER = [
    # ---- model loading
    _float(
        "VW_LOAD_TIMEOUT_S",
        GROUP_LOADING,
        "600",
        1,
        1e6,
        "Sets the absolute load cap: max(7200 s, 3 x this). Does not shorten a load.",
    ),
    _float(
        "VW_LOAD_MAX_S",
        GROUP_LOADING,
        "",
        60,
        1e7,
        "Absolute load cap in seconds; blank = derived from VW_LOAD_TIMEOUT_S.",
    ),
    _float(
        "VW_WARMUP_PROBE_TIMEOUT_S",
        GROUP_LOADING,
        "600",
        1,
        86400,
        "Seconds the warmup probe waits for the first completion before marking a load failed.",
    ),
    _float(
        "VW_LOAD_STALL_WARN_S",
        GROUP_LOADING,
        "300",
        1,
        86400,
        "Seconds without load progress before the load is shown as stalled.",
    ),
    _float(
        "VW_LOAD_STALL_TIMEOUT_S",
        GROUP_LOADING,
        "1200",
        1,
        86400,
        "Seconds without any progress after which the engine is stopped and its GPUs freed.",
    ),
    _int(
        "VW_ENGINE_LOG_MAX_BYTES",
        GROUP_LOADING,
        str(32 * 1024 * 1024),
        0,
        2**40,
        "Engine log size before it rotates, in bytes; 0 = no limit.",
    ),
    EnvSetting(
        "VW_GPU_PROBE",
        GROUP_LOADING,
        "How the api reads its GPUs: blank or auto = NVML with nvidia-smi fallback; "
        "nvidia-smi = always nvidia-smi.",
        kind="choice",
        default="",
        choices=("", "auto", "nvidia-smi"),
    ),
    # ---- proxy
    _float(
        "VW_REQUEST_MAX_WALL_S",
        GROUP_PROXY,
        "0",
        0,
        1e6,
        "Hard wall-clock cap on one proxied /v1 request, in seconds; 0 = no cap.",
    ),
    _float(
        "VW_UPSTREAM_IDLE_S",
        GROUP_PROXY,
        "300",
        1,
        1e6,
        "Seconds a streaming request may go without a byte from the engine.",
    ),
    _float(
        "VW_NONSTREAM_MAX_S",
        GROUP_PROXY,
        "1800",
        1,
        1e6,
        "Longest a non-streaming request may take, in seconds.",
    ),
    _float(
        "VW_PREFILL_TOK_S_HINT",
        GROUP_PROXY,
        "2000",
        1,
        1e7,
        "Prefill speed assumed before one is measured, in tokens per second.",
    ),
    _int(
        "VW_MAX_REQUEST_BODY_MB",
        GROUP_PROXY,
        "64",
        1,
        65536,
        "Largest request body the api accepts, in MB.",
    ),
    _int(
        "VW_PROXY_MAX_INFLIGHT",
        GROUP_PROXY,
        "",
        0,
        100000,
        "Global admission ceiling for every model; blank or 0 = per-model cap from the engine.",
    ),
    EnvSetting(
        "VW_REMOTE_MEDIA_ALLOWED_DOMAINS",
        GROUP_PROXY,
        "Hosts the engine may fetch remote images and media from (exact match); " "blank = none.",
        kind="csv",
    ),
    _int(
        "VW_LENS_RATE_KEY_PER_MIN",
        GROUP_PROXY,
        "60",
        1,
        100000,
        "Prompt Lens API calls per minute for one inference key.",
    ),
    _int(
        "VW_LENS_RATE_ADMIN_PER_MIN",
        GROUP_PROXY,
        "300",
        1,
        100000,
        "Prompt Lens API calls per minute for the admin.",
    ),
    # ---- runaway generation
    EnvSetting(
        "VW_RUNAWAY_MODE",
        GROUP_SAFETY,
        "off = not armed; log = record would-trip incidents (through the content log); "
        "enforce = stop the generation when it trips.",
        kind="choice",
        default="off",
        choices=("off", "log", "enforce"),
    ),
    _int(
        "VW_RUNAWAY_THINK_BUDGET",
        GROUP_SAFETY,
        "24000",
        1,
        10_000_000,
        "Reasoning tokens before a generation counts as runaway.",
    ),
    _int(
        "VW_RUNAWAY_REPEAT_MAX",
        GROUP_SAFETY,
        "6",
        1,
        10000,
        "Repeats of the same line before a generation counts as runaway.",
    ),
    _int(
        "VW_RUNAWAY_HARD_MAX",
        GROUP_SAFETY,
        "96000",
        1,
        10_000_000,
        "Output tokens after which a generation is runaway whatever it says.",
    ),
    # ---- storage and retention
    _int(
        "VW_REQUEST_HISTORY_RETENTION_DAYS",
        GROUP_STORAGE,
        "30",
        1,
        36500,
        "Days of request history kept.",
    ),
    _int(
        "VW_REQUEST_HISTORY_MAX_ROWS",
        GROUP_STORAGE,
        "1000000",
        1000,
        1_000_000_000,
        "Most request-history rows kept.",
    ),
    _int(
        "VW_CHAT_QUOTA_USER_BYTES",
        GROUP_STORAGE,
        str(2 * 1024**3),
        0,
        2**50,
        "Chat attachment storage per user, in bytes.",
    ),
    _int(
        "VW_CHAT_QUOTA_FREE_FLOOR_BYTES",
        GROUP_STORAGE,
        str(5 * 1024**3),
        0,
        2**50,
        "Chat uploads stop when the data disk has less free than this, in bytes.",
    ),
    _int(
        "VW_CHAT_ATTACHMENT_TTL_DAYS",
        GROUP_STORAGE,
        "90",
        1,
        36500,
        "Days chat attachments are kept.",
    ),
    _float(
        "VW_CAPTURE_MAX_GB",
        GROUP_STORAGE,
        "120",
        0,
        1e6,
        "Largest size of the capture folder, in GB.",
    ),
    _int("VW_WATCHDOG_CRASH_KEEP", GROUP_STORAGE, "20", 1, 10000, "Engine crash reports kept."),
    _int(
        "VW_WATCHDOG_CRASH_LOG_BYTES",
        GROUP_STORAGE,
        str(4 * 1024 * 1024),
        1024,
        2**34,
        "Engine log bytes saved with each crash report.",
    ),
    # ---- monitoring
    _float(
        "VW_STATS_SAMPLER_INTERVAL_S",
        GROUP_MONITORING,
        "5",
        0.5,
        3600,
        "Stats sampler cadence, in seconds.",
    ),
    _float(
        "VW_HEADER_METRICS_INTERVAL_S",
        GROUP_MONITORING,
        "2",
        0.5,
        3600,
        "Header live-metrics push cadence, in seconds.",
    ),
    _float(
        "VW_STATS_LIVE_INTERVAL_S",
        GROUP_MONITORING,
        "",
        0.5,
        3600,
        "Live engine stats cadence, in seconds; blank = built-in.",
    ),
    _float(
        "VW_WATCHDOG_RESTART_WINDOW_S",
        GROUP_MONITORING,
        "3600",
        60,
        1e7,
        "Window over which the watchdog counts restarts, in seconds.",
    ),
    EnvSetting(
        "VW_PRICE_REFRESH",
        GROUP_MONITORING,
        "Daily refresh of model prices from the public price list.",
        kind="bool",
        default="1",
    ),
    EnvSetting(
        "VW_BLOCK_SIZE_LEARNER",
        GROUP_MONITORING,
        "Learn the engine's prefix-cache block size from its answers.",
        kind="bool",
        default="1",
    ),
    EnvSetting(
        "VW_DP_RANK_SCRAPER",
        GROUP_MONITORING,
        "Read per-replica metrics of data-parallel engines.",
        kind="bool",
        default="1",
    ),
    EnvSetting(
        "VW_LANDING_CANONICAL_URL",
        GROUP_NETWORK,
        "Public origin of this instance (https://example.com); makes the landing page "
        "indexable. Blank = noindex.",
    ),
    # ---- managed by a runtime setting
    _managed(
        "VW_PROMPT_LENS_ENABLED", GROUP_MONITORING, "prompt_lens_enabled", "Prompt Lens on or off."
    ),
    _managed(
        "VW_UPDATE_CHECK",
        GROUP_MONITORING,
        "update_check_enabled",
        "Daily check for new releases and advisories.",
    ),
    _managed("VW_WATCHDOG_ENABLED", GROUP_MONITORING, "watchdog_enabled", "Engine watchdog."),
    _managed(
        "VW_WATCHDOG_INTERVAL_S",
        GROUP_MONITORING,
        "watchdog_interval_s",
        "Watchdog check interval.",
    ),
    _managed(
        "VW_WATCHDOG_FAILURE_THRESHOLD",
        GROUP_MONITORING,
        "watchdog_failure_threshold",
        "Failed checks before a restart.",
    ),
    _managed(
        "VW_WATCHDOG_MAX_RESTARTS",
        GROUP_MONITORING,
        "watchdog_max_restarts",
        "Restarts allowed per window.",
    ),
    # ---- security boundaries
    _locked(
        "VW_FRONTEND_ORIGIN",
        GROUP_NETWORK,
        _LOCK_SECURITY,
        "Origins allowed to make state-changing requests with the console's cookies.",
    ),
    _locked(
        "VW_TRUST_PROXY_ORIGIN",
        GROUP_NETWORK,
        _LOCK_SECURITY,
        "Trust the front proxy's forwarded host for the origin check.",
    ),
    _locked(
        "VW_TRUSTED_PROXIES",
        GROUP_NETWORK,
        _LOCK_SECURITY,
        "Proxies whose X-Forwarded-For is believed.",
    ),
    # ---- content logging (privacy)
    _locked(
        "VW_CONTENT_LOG_ENABLED",
        GROUP_PRIVACY,
        _LOCK_PRIVACY,
        "Arm the content logger (full prompts and completions to disk).",
    ),
    _locked(
        "VW_CONTENT_LOG_TOKENS", GROUP_PRIVACY, _LOCK_PRIVACY, "Key ids whose requests are logged."
    ),
    _locked(
        "VW_CONTENT_LOG_PATH", GROUP_PRIVACY, _LOCK_PRIVACY, "Where the content log is written."
    ),
    _locked("VW_CONTENT_LOG_MAX_CHARS", GROUP_PRIVACY, _LOCK_PRIVACY, "Per-record character cap."),
    _locked("VW_CONTENT_LOG_MAX_BYTES", GROUP_PRIVACY, _LOCK_PRIVACY, "Content log size ceiling."),
    # ---- secrets
    _locked(
        "VW_COOKIE_SECRET", GROUP_INSTALL, _LOCK_SECRET, "Session-cookie signing key.", secret=True
    ),
    _locked("VW_JWT_SECRET", GROUP_INSTALL, _LOCK_SECRET, "API-token signing secret.", secret=True),
    _locked("LM_SETUP_CODE", GROUP_INSTALL, _LOCK_SECRET, "One-time setup code.", secret=True),
    _locked(
        "LM_SETUP_CODE_WHERE",
        GROUP_INSTALL,
        _LOCK_INSTALL,
        "Where the setup page says the setup code is: env, or os-console (the box's console).",
    ),
    _locked("LM_BOOTSTRAP_ADMIN_USERNAME", GROUP_INSTALL, _LOCK_SECRET, "Unattended first admin."),
    _locked(
        "LM_BOOTSTRAP_ADMIN_PASSWORD",
        GROUP_INSTALL,
        _LOCK_SECRET,
        "Unattended first admin's password.",
        secret=True,
    ),
    # ---- installation
    _locked(
        "VW_DATA_DIR",
        GROUP_INSTALL,
        _LOCK_INSTALL,
        "Persistent state directory (the database).",
        default="/data",
    ),
    _locked(
        "VW_HF_CACHE_DIR",
        GROUP_INSTALL,
        _LOCK_INSTALL,
        "Model weights cache directory.",
        default="/root/.cache/huggingface",
    ),
    _locked("VW_KV_DIR", GROUP_INSTALL, _LOCK_INSTALL, "Host directory of the KV-cache NVMe tier."),
    _locked("VW_CAPTURE_DIR", GROUP_INSTALL, _LOCK_INSTALL, "Capture folder."),
    _locked(
        "VW_CONTAINER_GPU_COUNT",
        GROUP_INSTALL,
        _LOCK_INSTALL,
        "GPUs given to the api container; must match the compose device reservation.",
    ),
    _locked(
        "VW_ENGINE_DRIVER",
        GROUP_INSTALL,
        _LOCK_INSTALL,
        "How engines are started.",
        default="local",
    ),
    _locked("LM_ENGINE_IMAGE", GROUP_INSTALL, _LOCK_INSTALL, "Engine image for the docker driver."),
    _locked(
        "HF_HUB_OFFLINE",
        GROUP_INSTALL,
        _LOCK_INSTALL,
        "Never contact huggingface.co (read by libraries when they load).",
        default="0",
    ),
    _locked(
        "LM_COMPLIANCE_SUMMARY_PATH",
        GROUP_INSTALL,
        _LOCK_INSTALL,
        "The LM Warden OS public compliance summary (summary.json) shown at /compliance.",
        default="/usr/share/doc/lm-warden-os/compliance/public/summary.json",
    ),
    _locked("VERSION", GROUP_INSTALL, _LOCK_INSTALL, "Image tag of the api and ui."),
    _locked("WARDEN_PORT", GROUP_INSTALL, _LOCK_INSTALL, "Published port.", default="8080"),
]

CATALOGUE: tuple[EnvSetting, ...] = tuple(_KV + _CONTAINER)
BY_NAME: dict[str, EnvSetting] = {s.name: s for s in CATALOGUE}
assert len(BY_NAME) == len(CATALOGUE), "duplicate catalogue entry"

_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"0", "false", "no", "off"}


def kv_settings() -> list[EnvSetting]:
    return [s for s in CATALOGUE if s.group == GROUP_KV]


def storage_key(name: str) -> str:
    return PREFIX + name


def name_of(key: str) -> str | None:
    return key[len(PREFIX) :] if key.startswith(PREFIX) and key[len(PREFIX) :] in BY_NAME else None


def _number(s: EnvSetting, raw: Any, as_int: bool) -> str:
    try:
        v = float(raw)
        if as_int and v != int(v):
            raise ValueError
    except (TypeError, ValueError):
        raise ValueError(f"{s.name}: not a {'whole number' if as_int else 'number'}") from None
    if (s.minimum is not None and v < s.minimum) or (s.maximum is not None and v > s.maximum):
        raise ValueError(f"{s.name}: must be between {s.minimum:g} and {s.maximum:g}")
    return str(int(v)) if as_int or v == int(v) else repr(v)


def coerce(s: EnvSetting, raw: Any) -> str:
    """The string the process reads for ``raw``, or ``ValueError``. Blank means the default."""
    if not s.editable:
        why = f"use the setting {s.managed_by}" if s.managed_by else s.locked_reason
        raise ValueError(f"{s.name} cannot be changed here: {why}")
    if isinstance(raw, bool):
        if s.kind != "bool":
            raise ValueError(f"{s.name}: not a true/false setting")
        return s.on_off[0] if raw else s.on_off[1]
    text = "" if raw is None else str(raw).strip()
    if text == "" and s.kind != "bool":
        return ""
    if s.kind == "int":
        return _number(s, text, True)
    if s.kind == "float":
        return _number(s, text, False)
    if s.kind == "bool":
        low = text.lower()
        if low in _TRUE:
            return s.on_off[0]
        if low in _FALSE:
            return s.on_off[1]
        raise ValueError(f"{s.name}: expected true or false")
    if s.kind == "choice":
        low = text.lower()
        if low not in s.choices:
            raise ValueError(f"{s.name}: one of {', '.join(c or '(blank)' for c in s.choices)}")
        return low
    if s.kind == "csv":
        return ",".join(p.strip() for p in text.split(",") if p.strip())
    if any(c in text for c in "\n\r\0"):
        raise ValueError(f"{s.name}: one line, no control characters")
    if len(text) > 2048:
        raise ValueError(f"{s.name}: at most 2048 characters")
    return text


def editable_names(group: str | None = None) -> Iterable[str]:
    return (s.name for s in CATALOGUE if s.editable and (group is None or s.group == group))
