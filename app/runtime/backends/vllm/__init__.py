"""The vLLM backend.

Deliberately thin. Everything substantial lives in the three modules beside it
-- ``args`` (argv construction and the #211 bind-host policy), ``env`` (the
subprocess env and its allowlist), ``diagnostics`` (the log grammar) -- which
arrived here by ``git mv`` from ``app/runtime/`` and carry the comments
recording nine production incidents. This module is the adapter that presents
them as a ``Backend``; it holds no logic of its own, so reading a vLLM
behaviour question still lands you in the file that explains it.
"""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _dist_version
from typing import TYPE_CHECKING, Any

from app.runtime.backends import BackendCapabilities, LaunchPlan
from app.runtime.backends.vllm.args import build_vllm_args, engine_bind_host
from app.runtime.backends.vllm.diagnostics import diagnose_engine_log
from app.runtime.backends.vllm.engines import bundled_engine_bin, bundled_pin
from app.runtime.backends.vllm.env import (
    ALLOWED_ENV_EXACT,
    ALLOWED_ENV_PREFIXES,
    build_subprocess_env,
)
from app.runtime.backends.vllm.metrics import read as read_vllm_metrics
from app.runtime.backends.vllm.spec_decode import (
    drops_last_cached_block,
    prefix_match_unit,
    speculative_method,
)

if TYPE_CHECKING:  # pragma: no cover - type-only, never imported at runtime
    from app.runtime.backends.paths import ResolvedModelPaths
    from app.runtime.engine import EngineDriver

# argv[0] and its subcommand. This pair used to be hard-coded inside
# the engine driver's spawn, which is what made the driver vLLM-specific.
LAUNCH_HEAD: tuple[str, ...] = ("vllm", "serve")

CAPABILITIES = BackendCapabilities(
    name="vllm",
    display_name="vLLM",
    supports_tensor_parallel=True,
    supports_data_parallel=True,
    cached_tokens_reporting="usage",
    kv_block_size_in_metrics=True,
    # cache_salt goes into the first block's extra keys
    # (v1/core/kv_cache_utils.py L647-649 @v0.32.0, generate_block_hash_extra_keys)
    honours_cache_salt=True,
    supports_pipeline_parallel=True,
    max_gpus=None,
    openai_paths=frozenset({"/v1/chat/completions", "/v1/completions", "/v1/models"}),
    health_path="/health",
    tokenize_dialect="vllm",
    metrics_path="/metrics",
    # vLLM's V1 scheduler runs in priority mode (#173 part B); the proxy maps
    # vllm_priority = -warden_priority. A backend without a priority scheduler
    # advertises False and the proxy stops injecting the field.
    supports_request_priority=True,
    supports_lora=True,
    supports_vision=True,
    # vLLM takes ``--model <repo-id>`` and resolves the files itself, including
    # a GGUF row's ``repo:QUANT`` form. It never wants a path from us, so the
    # supervisor must not do the cache scan on its behalf.
    needs_local_model_path=False,
    # The ENGINE fact: vLLM publishes many versioned upstream images, so its
    # version CAN be chosen -- independent of how we launch it. Whether a given
    # deployment can honour that is VllmBackend.version_pin_available(driver).
    supports_version_pin=True,
    env_prefixes=ALLOWED_ENV_PREFIXES,
    env_exact=ALLOWED_ENV_EXACT,
    # None = the operator's --gpu-memory-utilization is the cap, because for
    # vLLM it genuinely is one: the engine reserves that fraction up front and
    # refuses to start if the weights plus its KV pool do not fit inside it.
    vram_cap_fraction=None,
)


class VllmBackend:
    capabilities = CAPABILITIES

    def version_string(self) -> str | None:
        """The vLLM version in THIS install, from its package metadata.

        ``importlib.metadata`` reads the installed ``vllm`` dist's version
        without importing the engine (which would drag in torch) -- the same
        cheap, failure-free metadata read routes_engine.py made at import time.
        ``None`` where vLLM is not installed (dev shell, the test suite).
        """
        try:
            return _dist_version("vllm")
        except PackageNotFoundError:
            return None

    def version_pin_available(self, driver: EngineDriver | None) -> bool:
        """Can ``driver`` actually honour a per-model vLLM version pin?

        Takes the driver OBJECT, not its name -- see "Two members, two kinds of
        driver" in app/runtime/backends/__init__.py.

        True exactly when the driver can swap the engine container image. The
        in-container subprocess driver cannot -- its vLLM version is whatever
        the warden image baked in -- which is why `bonus` correctly reports
        False today via /api/system/engine, and must keep doing so.

        ``getattr(driver, "supports_engine_image", False)`` -- note the
        ``False``. ADVERTISING fails closed: an unknown driver, or ``None``,
        must not be told a pin is available, because a pin that is accepted and
        then silently discarded is the #177 bug. ENFORCEMENT in
        ``LmwSupervisor.load`` keeps the opposite default (``True``) so a test
        stand-in driver is never wrongly blocked. The asymmetry is deliberate.
        """
        if isinstance(driver, str):
            # A driver NAME reaching here is the bug E shipped: getattr on a
            # str returns the default, so "docker" would quietly answer False
            # and disable the version selector on every docker deployment.
            # A wrong ANSWER is worse than a crash, because the subprocess case
            # returns the right value for the wrong reason and hides it. An
            # unknown driver OBJECT is a legitimate unknown and still answers
            # False; a string is a programming error and says so.
            raise TypeError(
                f"version_pin_available() takes an EngineDriver, not the name "
                f"{driver!r}. bind_host() is the one that takes a name."
            )
        return bool(getattr(driver, "supports_engine_image", False))

    def bind_host(self, driver_name: str) -> str:
        """Bind interface for ``driver_name`` (``settings.engine_driver``).

        Takes the driver NAME, not the object -- the mirror image of
        version_pin_available above, for the reasons in
        app/runtime/backends/__init__.py.
        """
        if driver_name is not None and not isinstance(driver_name, str):
            # Symmetric guard. A driver object here would compare unequal to
            # "docker" and silently return loopback -- safe under #211's
            # fail-narrow rule, but wrong: a docker engine would be unreachable
            # and the failure would surface 40 seconds later as a health
            # timeout instead of here.
            raise TypeError(
                f"bind_host() takes the driver NAME (settings.engine_driver), "
                f"not {type(driver_name).__name__}. version_pin_available() is "
                f"the one that takes the object."
            )
        return engine_bind_host(driver_name)

    def plan(
        self,
        model,
        *,
        port: int,
        bind_host: str,
        overrides: dict | None = None,
        # Accepted and IGNORED. vLLM takes a repo id and does its own cache
        # lookup, so it needs no resolved path -- but taking the argument is
        # what lets LmwSupervisor.load have one call site rather than a branch on
        # the backend's name. See the Protocol's plan() docstring.
        resolved=None,
        hf_token: str = "",
        hf_cache_dir: str = "",
        engine_driver: str = "local",
        image: str | None = None,
        load_max_s: float | None = None,
        kv_socket: str | None = None,
        kv_key_file: str | None = None,
        kv_revisions: dict[str, str] | None = None,
        kv_tuning_env: dict[str, str] | None = None,
    ) -> LaunchPlan:
        argv_head = list(LAUNCH_HEAD)
        pin = bundled_pin(model)
        if pin and engine_driver == "local":
            bin_path = bundled_engine_bin(pin)
            if bin_path is not None:
                argv_head = [str(bin_path), "serve"]
        argv = argv_head + build_vllm_args(
            model,
            port=port,
            overrides=overrides,
            driver=engine_driver,
            bind_host=bind_host,
            kv_socket=kv_socket,
            kv_revisions=kv_revisions,
        )
        env = build_subprocess_env(
            model,
            hf_token=hf_token,
            hf_cache_dir=hf_cache_dir,
            engine_driver=engine_driver,
            allowed_prefixes=self.capabilities.env_prefixes,
            allowed_exact=self.capabilities.env_exact,
            load_max_s=load_max_s,
            kv_key_file=kv_key_file,
            kv_tuning_env=kv_tuning_env,
        )
        return LaunchPlan(
            argv=argv,
            env=env,
            image=image,
            port=port,
            gpu_indices=list(model.gpu_indices),
        )

    def engine_model_id(self, model: Any, resolved: ResolvedModelPaths | None = None) -> str:
        """The id this engine serves: what the proxy must put in ``body['model']``.

        vLLM serves the row's ``served_model_name`` -- the exact string
        ``plan()`` passes to ``--served-model-name`` (see
        ``app/runtime/backends/vllm/args.py``) -- so a request body carrying any
        other model id would reach the engine as an unknown name. Pure: no I/O,
        and ``resolved`` is accepted and ignored (vLLM takes a repo id and does
        its own cache lookup, exactly as ``plan()`` does).

        Not yet a ``Backend`` Protocol member: the answer is per row, and the
        member is added only once MLX has it too -- adding it first would make
        ``isinstance(x, Backend)`` false for every backend that lacks it.
        """
        served: str = model.served_model_name
        return served

    def health_url(self, host: str, port: int) -> str:
        return f"http://{host}:{port}{self.capabilities.health_path}"

    def diagnose(self, log_tail: str):
        return diagnose_engine_log(log_tail)

    def parse_metrics(self, body: str):
        """vLLM exposition text -> a neutral EngineReading, or None.

        The 31 ``vllm:`` names live in ``.metrics``; nothing under
        ``app/stats/`` knows any of them any more.
        """
        try:
            return read_vllm_metrics(body)
        except Exception:  # noqa: BLE001 - a failed parse is "no metrics"
            return None

    def drops_last_cached_block(self, extra_args: list[str] | None) -> bool:
        """Does an engine launched with ``extra_args`` drop the last matched
        prefix-cache block on every hit? (EAGLE/MTP speculative decoding; see
        ``.spec_decode``.) Read by app/cache_obs/block_size.py; a backend
        without this method keeps every whole block."""
        return drops_last_cached_block(extra_args)

    def speculative_method(self, extra_args: list[str] | None) -> str | None:
        """The speculative-decoding method of an engine launched with ``extra_args``
        (``mtp``, ``eagle`` ...), or None when it is off. See ``.spec_decode``."""
        return speculative_method(extra_args)

    def prefix_match_unit(self, extra_args: list[str] | None, block_size: int) -> int:
        """The prefix-match unit an engine launched with ``extra_args`` uses
        (``--prefix-match-unit``; default the block). See ``.spec_decode``."""
        return prefix_match_unit(extra_args, block_size)
