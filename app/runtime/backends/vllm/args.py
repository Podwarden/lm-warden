"""Build the `vllm serve` argv from a ModelRow.

The `overrides` parameter lets callers apply a load-config (quantization,
tensor-parallel size, gpu_memory_utilization, max_model_len, max_num_seqs)
in memory without mutating the models row — useful for ad-hoc reload
flows. When `overrides=None`, behaviour matches the row defaults.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

from app.models.model_id_flags import model_id_flag_in, model_id_refusal
from app.proxy.remote_media import allowed_domains
from app.runtime.backends.prompt_logging import (
    VLLM_LOGGING_UNPROBED,
    VLLM_VERSION_REQUIRED,
    VLLM_VERSION_REQUIRED_DOCKER,
    VLLM_VERSION_UNKNOWN,
    PromptLoggingRefused,
    builder_check,
    memory_only,
    vllm_quiet_args,
)
from app.runtime.backends.vllm import engine_probe
from app.runtime.backends.vllm.engines import bundled_engine_bin, bundled_pin
from app.runtime.kv_store import check_kv_driver, kv_enabled

# vLLM 0.20.0 requires GGUF models to be addressed as ``repo_id:quant_type``
# (e.g. ``unsloth/Qwen3.6-27B-GGUF:Q5_K_M``). #85 (v17.13) started shipping
# per-file GGUF downloads via the ``filename`` column, but the launcher kept
# emitting ``--model <hf_repo>`` only — every GGUF deployment died at vllm
# subprocess startup with rc=1. We recover the quant tag from the filename
# (``...-Q5_K_M.gguf``). The pattern allows extended variants like
# ``UD-Q4_K_XL`` by anchoring on ``-Q`` + a digit + arbitrary
# letters/digits/underscores up to ``.gguf``. When the filename is missing or
# the regex doesn't match we fall back to the bare hf_repo — same behaviour as
# pre-#85, so safetensors / non-quantized rows are unaffected. See issue #100.
_GGUF_QUANT_RE = re.compile(r"-(Q\d[_A-Za-z0-9]*)\.gguf$", re.IGNORECASE)


_PROMPT_DETAILS_FLAG = "--enable-prompt-tokens-details"
#: First vLLM release with ``--enable-prompt-tokens-details``; an older engine
#: would refuse to start on the unknown flag.
_PROMPT_DETAILS_MIN_VERSION = (0, 7, 0)


def _known_vllm_version(model: Any) -> tuple[int, ...] | None:
    """The vLLM version this row will run, when it is KNOWN: the row's pin, or
    the version baked into this image for the in-container engine. A custom
    image without a pin is unknown (None)."""
    raw = getattr(model, "engine_vllm_version", None)
    if not raw and not getattr(model, "engine_image", None):
        from app.runtime.variants import baked_engine_version

        raw = baked_engine_version("vllm")
    return _parse_vllm_version(raw)


_VLLM_VERSION_RE = re.compile(r"v?(\d+)\.(\d+)(?:\.(\d+))?")


def _parse_vllm_version(raw: Any) -> tuple[int, ...] | None:
    m = _VLLM_VERSION_RE.match(str(raw or ""))
    return tuple(int(g or 0) for g in m.groups()) if m else None


def image_tag_vllm_version(image: str | None) -> tuple[int, ...] | None:
    """The vLLM version an image reference's tag names (``vllm/vllm-openai:v0.32.0``), else
    None: no tag, a digest only, or a tag that does not start with a version (``latest``).
    A ``@sha256:...`` digest is dropped; the tag is what follows the last ``:`` after the
    last ``/`` (so a registry port is not read as a tag)."""
    ref = str(image or "").split("@", 1)[0]
    name = ref.rsplit("/", 1)[-1]
    if ":" not in name:
        return None
    return _parse_vllm_version(name.rsplit(":", 1)[1])


def vllm_version_for_logging(model: Any, driver: str) -> tuple[int, ...] | None:
    """The vLLM version that will really run this row under the engine ``driver``
    (``settings.engine_driver``), when it is known; it picks the flag that keeps request
    logging off under memory-only.

    - A pin with an engine channel or image (not a bare bundled pin): that version.
    - A custom ``engine_image`` with no pin: None (unknown).
    - The docker driver otherwise runs ``VLLM_ENGINE_IMAGE`` (a bare bundled pin does not
      change the image there, see ``vllm.plan``): the version its tag names, else None.
    - Otherwise the local driver's engine: the bundled pin, or the vLLM baked into this image.

    ``--enable-prompt-tokens-details`` keeps reading ``_known_vllm_version``, so the argv
    under ``stored`` is unchanged under every driver.
    """
    raw = getattr(model, "engine_vllm_version", None)
    if raw and bundled_pin(model) is None:
        return _parse_vllm_version(raw)
    if getattr(model, "engine_image", None):
        return None
    if driver == "docker":
        return image_tag_vllm_version(os.environ.get("VLLM_ENGINE_IMAGE"))
    return _known_vllm_version(model)


def vllm_version_refusal(model: Any, driver: str) -> str:
    """Why ``vllm_version_for_logging`` knows no version, naming what is missing."""
    raw = getattr(model, "engine_vllm_version", None)
    pinned = bool(raw) and bundled_pin(model) is None
    if getattr(model, "engine_image", None) and not pinned:
        return VLLM_VERSION_REQUIRED
    if driver == "docker" and not pinned:
        return VLLM_VERSION_REQUIRED_DOCKER
    return VLLM_VERSION_UNKNOWN


def _probed_bundled_bin(model: Any, driver: str) -> Path | None:
    """The bundled install's binary this row runs under ``driver``, else None: exactly when
    ``VllmBackend.plan`` launches it (a bundled pin, the local driver, the binary present)."""
    pin = bundled_pin(model)
    if pin is None or driver != "local":
        return None
    return bundled_engine_bin(pin)


def vllm_logging_quiet_args(model: Any, driver: str) -> list[str]:
    """Under memory-only: the flags that keep this row's engine from logging requests.

    The version that will run decides (``vllm_version_for_logging``). When it is not known
    and the row runs a bundled install under the local driver (a pin like ``qwen4`` names no
    version), the install is asked instead (``engine_probe``: its own ``serve --help``).
    Raises ``PromptLoggingRefused`` when neither answers. Not called under ``stored``, so no
    probe runs there.
    """
    running = vllm_version_for_logging(model, driver)
    if running is None:
        bin_path = _probed_bundled_bin(model, driver)
        if bin_path is not None:
            flag = engine_probe.logging_flag(bin_path)
            if flag.quiet_args is None:
                raise PromptLoggingRefused(VLLM_LOGGING_UNPROBED.format(cause=flag.cause))
            return list(flag.quiet_args)
    why = vllm_version_refusal(model, driver) if running is None else ""
    return vllm_quiet_args(running, why)


def engine_bind_host(driver: str) -> str:
    """Interface vLLM binds its HTTP server to, chosen by engine driver.

    The engine's own OpenAI server is COMPLETELY UNAUTHENTICATED: whatever
    can open a TCP connection to it gets ``/v1/chat/completions`` directly,
    behind the back of ``require_bearer`` (app/proxy/auth.py), the priority
    scheduler and every byte of token accounting.
    So the bind host is a security boundary, not a connectivity knob, and it
    has to be as narrow as the driver allows.

    ``local`` — the in-container subprocess driver, and the default engine
    driver (app/config.py) i.e. what production actually runs (a Kubernetes
    pod). The engine is a child process sharing the warden's own network
    namespace, so the control plane reaches it over loopback
    (``LmwSubprocessDriver.engine_host`` returns ``127.0.0.1``) and
    ``0.0.0.0`` buys nothing except exposure: on the pod IP, ports
    10000-10999 become a free, unmetered LLM API for every other pod in the
    cluster. Loopback it is. This is issue #211; the pre-#211 default was
    ``0.0.0.0`` for every driver, and the docstring here used to call the
    local driver "legacy" and frame loopback as an opt-in, which is exactly
    backwards and is what made the hole look deliberate.

    ``docker`` — the docker-socket driver runs each engine as a SEPARATE
    container with its own netns, so loopback inside that container is not
    addressable from anywhere else. It genuinely needs ``0.0.0.0`` on the
    engine's eth0: neither the api container (which dials the engine by its
    docker DNS name) nor docker-proxy's published port can reach an
    unbound-on-eth0 engine — docker-proxy forwards to the container's eth0,
    gets RST, the supervisor health probe times out and the row flips to
    ``failed`` despite ``Application startup complete.`` in the engine log
    (that was #180). Containment for this driver belongs at the docker
    network / firewall layer, not here.

    Any other driver name resolves to loopback, same as ``local``. That is
    deliberate: a future driver that needs a wider bind fails LOUDLY (health
    probe times out at first load) instead of silently republishing the
    unauthenticated API, so the failure mode of forgetting to update this
    function is an outage, never a breach.

    ``VW_ENGINE_BIND_HOST`` still wins when set, so an operator keeps the
    escape hatch (e.g. binding one specific pod IP) — but it is no longer
    what decides the safe default. An empty value counts as unset: an
    exported-but-blank env var would otherwise produce ``--host ''`` and a
    dead engine. Read per-call so the env is honoured without re-importing
    the module."""
    explicit = os.environ.get("VW_ENGINE_BIND_HOST", "").strip()
    if explicit:
        return explicit
    return "0.0.0.0" if driver == "docker" else "127.0.0.1"


# Override keys recognised by build_vllm_args. Any other key is a bug
# upstream (the supervisor builds the dict) and is ignored silently to
# stay forward-compatible with future load-config dimensions.
_OVERRIDE_KEYS = frozenset(
    {
        "quantization",
        "tensor_parallel_size",
        "gpu_memory_utilization",
        "max_model_len",
        "max_num_seqs",
    }
)


def build_vllm_args(
    model,
    *,
    port: int,
    overrides: dict | None = None,
    driver: str = "local",
    bind_host: str | None = None,
    kv_socket: str | None = None,
    kv_revisions: dict[str, str] | None = None,
) -> list[str]:
    """Construct the argv vector for `vllm serve <args>`.

    `driver` is the active engine driver name (``settings.engine_driver``)
    and only affects ``--host`` — see :func:`engine_bind_host`. It defaults
    to ``"local"``, i.e. the LOOPBACK bind, on purpose: a caller that forgets
    to pass it gets an engine that is merely unreachable from off-host, not
    one that silently republishes the unauthenticated vLLM API on every
    interface (#211). Fail towards the narrow bind, always.

    `overrides` may contain any subset of:
      - quantization           → emit --quantization <value>
      - tensor_parallel_size   → replace --tensor-parallel-size
      - gpu_memory_utilization → replace --gpu-memory-utilization
      - max_model_len          → replace --max-model-len (omit if None)
      - max_num_seqs           → emit --max-num-seqs <value>

    Overrides are read-only against the model row; the caller decides what
    to pass and is responsible for never persisting this to the DB.
    """
    ov = overrides or {}

    # The engine's model id comes from the served_model_name column; an
    # extra_args flag that overrides it would serve an id the proxy never
    # asks for (it routes and forwards by that column). Fail loud at load,
    # before any argv is returned — same layering as #286's parallel flags.
    _flag = model_id_flag_in("vllm", list(getattr(model, "extra_args", []) or []))
    if _flag is not None:
        raise ValueError(model_id_refusal("vllm", _flag))
    # Under memory-only no prompt text reaches the engine log: a setting that turns request
    # logging on is refused, and the flag that keeps it off depends on the version, so an
    # unknown version is refused too. Nothing changes under stored.
    builder_check(model, "vllm")
    known = _known_vllm_version(model)
    quiet: list[str] = []
    if memory_only():
        quiet = vllm_logging_quiet_args(model, driver)

    tp = ov.get("tensor_parallel_size", model.tensor_parallel_size)
    gpu_mem = ov.get("gpu_memory_utilization", model.gpu_memory_utilization)
    # `max_model_len` may be explicitly None either on the row or as an
    # override — treat both as "let vLLM pick the default" by omitting the flag.
    max_len = ov["max_model_len"] if "max_model_len" in ov else model.max_model_len
    # `quantization` lives only as an override + DB column; fall back to the
    # row's `quantization` attr if present (added by migration 0011) so the
    # legacy code path stays None-clean when the column hasn't been set.
    quantization = ov.get("quantization", getattr(model, "quantization", None))
    # `max_num_seqs` likewise — DB column from 0011, override slot in v2.
    max_num_seqs = ov.get("max_num_seqs", getattr(model, "max_num_seqs", None))

    # `parallelism_strategy` (#88) — wizard's tp/pp/auto choice from migration
    # 0014. ``auto`` and ``tp`` both emit ``--tensor-parallel-size`` (legacy
    # behaviour); ``pp`` swaps to ``--pipeline-parallel-size``. N is identical
    # in either case because ``ModelSpec._layout_consistent`` validates
    # ``tensor_parallel_size * data_parallel_size == len(gpu_indices)`` — there is one parallelism
    # dimension wide, only the flag name differs. Single-host PP is fine on
    # vLLM (CTO-decided in #82 plan); we do NOT block at builder level.
    # Legacy ``ModelRow`` instances (no column from migration 0014) decode with
    # ``parallelism_strategy='auto'`` default so this branch is safe pre-#85.
    strategy = getattr(model, "parallelism_strategy", "auto")
    parallelism_flag = "--pipeline-parallel-size" if strategy == "pp" else "--tensor-parallel-size"

    # GGUF: append ``:quant_type`` extracted from ``filename`` (#100). The
    # ``.lower().endswith(".gguf")`` guard skips safetensors rows even if some
    # future caller populates ``filename`` on them (e.g. partial downloads).
    model_arg = model.hf_repo
    filename = getattr(model, "filename", None)
    if filename and filename.lower().endswith(".gguf"):
        m = _GGUF_QUANT_RE.search(filename)
        if m:
            model_arg = f"{model.hf_repo}:{m.group(1)}"

    args: list[str] = [
        "--model",
        model_arg,
        "--host",
        bind_host if bind_host is not None else engine_bind_host(driver),
        "--port",
        str(port),
        "--served-model-name",
        model.served_model_name,
        parallelism_flag,
        str(tp),
    ]
    # #286: data-parallel replicas. tp x dp == len(gpu_indices) (ModelSpec); a
    # single-replica row emits nothing here, so its argv is unchanged.
    dp = getattr(model, "data_parallel_size", 1) or 1
    if dp > 1:
        args += ["--data-parallel-size", str(dp)]
    args += ["--gpu-memory-utilization", str(gpu_mem)]
    # dtype / max_model_len are optional on the model row — vLLM picks safe
    # defaults (auto / model-config max) when omitted. Emitting "--dtype None"
    # passes None into asyncio.create_subprocess_exec, which raises
    # "expected str, bytes or os.PathLike object, not NoneType" — the subprocess
    # never actually starts and the failure surfaces as last_error on the model
    # row rather than as a vLLM log line. Only forward these flags when set.
    if model.dtype:
        args += ["--dtype", model.dtype]
    if max_len is not None:
        args += ["--max-model-len", str(max_len)]
    if quantization:
        args += ["--quantization", str(quantization)]
    if max_num_seqs is not None:
        args += ["--max-num-seqs", str(max_num_seqs)]
    if kv_enabled(model) and kv_revisions:
        # The KV tier is keyed by these commits (kv_store.resolve_kv_revisions): start the
        # engine at exactly them, so a re-pull that moves the branch cannot race the load.
        args += [
            "--revision",
            kv_revisions["revision"],
            "--tokenizer-revision",
            kv_revisions["tokenizer_revision"],
        ]
    elif model.hf_revision:
        args += ["--revision", model.hf_revision]
    # #106: GGUF repos that omit ``config.json`` (common for unsloth republishes)
    # require ``--hf-config-path <original_repo>`` so vLLM can find a config to
    # load. ``--tokenizer`` covers the same upstream-vs-quant split for the
    # tokenizer. Both columns are NULL on legacy / non-GGUF rows; the
    # ``getattr`` keeps stand-in test rows (no migration 0015 column) working.
    hf_config_repo = getattr(model, "hf_config_repo", None)
    if hf_config_repo:
        args += ["--hf-config-path", hf_config_repo]
    tokenizer_repo = getattr(model, "tokenizer_repo", None)
    if tokenizer_repo:
        args += ["--tokenizer", tokenizer_repo]
    # #173 part B — run vLLM's V1 scheduler in priority mode so the engine's
    # own waiting queue is ordered by the per-request ``priority`` field the
    # proxy injects (see app/proxy/routes.py). With all-equal priorities this
    # policy is identical to FCFS, so it's a safe unconditional default; a user
    # who wants plain FCFS can override by putting ``--scheduling-policy fcfs``
    # in ``extra_args`` (appended last → wins in argparse).
    args += ["--scheduling-policy", "priority"]
    # lmw_kv KV-cache tiers. The JSON is argv, never secret: the connector reads the
    # network key from the file named by LMW_KV_KEY_FILE (see env.py). ``recompute``
    # because vLLM's default ("fail") would fail a request whose KV load failed.
    if kv_enabled(model):
        kv_store = model.kv_store
        # Only the in-container subprocess engine shares the daemon's socket and pool.
        check_kv_driver(model, driver)
        if not kv_socket:
            raise ValueError("kv_store is enabled but no kv_socket was given")
        # The commits the namespace is keyed by (kv_store.resolve_kv_revisions); the
        # connector stays off without them, so a missing one is a caller bug.
        if not kv_revisions or set(kv_revisions) != {"revision", "tokenizer_revision"}:
            raise ValueError("kv_store is enabled but no kv_revisions were given")
        args += [
            "--kv-transfer-config",
            json.dumps(
                {
                    "kv_connector": "LmwKVConnector",
                    "kv_role": "kv_both",
                    "kv_connector_module_path": "lmw_kv.connector",
                    "kv_load_failure_policy": "recompute",
                    "kv_connector_extra_config": {
                        "socket": kv_socket,
                        "tiers": kv_store,
                        "min_tokens": 2048,
                        "revision": kv_revisions["revision"],
                        "tokenizer_revision": kv_revisions["tokenizer_revision"],
                        # The daemon's owner of this engine's namespaces: the api releases
                        # it when the engine goes away (app/kv/policy_sync.py).
                        "owner": model.id,
                    },
                },
                separators=(",", ":"),
            ),
        ]
    # #324: remote media is refused unless the operator allow-listed hosts; give
    # the engine the same list so it refuses the rest even if a request got by.
    media_hosts = allowed_domains()
    if media_hosts:
        args += ["--allowed-media-domains", *media_hosts]
    extra_args = list(getattr(model, "extra_args", []) or [])
    # Makes vLLM report usage.prompt_tokens_details.cached_tokens on the final
    # usage chunk, so finished requests record a MEASURED prefix-cache hit. A
    # user who passes the flag (or its --no- form) in extra_args keeps control.
    # Skipped on a version known to predate the flag; unknown versions get it.
    if (known is None or known >= _PROMPT_DETAILS_MIN_VERSION) and not any(
        str(a).split("=", 1)[0] in (_PROMPT_DETAILS_FLAG, "--no-enable-prompt-tokens-details")
        for a in extra_args
    ):
        args.append(_PROMPT_DETAILS_FLAG)
    args += quiet
    args += extra_args
    return args
