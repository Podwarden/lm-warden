"""The llama.cpp backend.

Deliberately thin, mirroring VllmBackend: the substance lives in ``args`` (argv
and the #211 bind policy), ``env`` (the subprocess env and its narrow
allowlist), ``diagnostics`` (the log grammar) and ``metrics`` (the ``llamacpp:``
dialect). This module is the adapter that presents them as a Backend.

llama-server is baked into the warden image and launched by the existing
in-container subprocess driver -- decision D2. Its version is therefore pinned by
the warden image, exactly as vLLM's is; bumping it is a warden release, not a
per-model choice, until sub-projects D and F land.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from app.runtime.backends import BackendCapabilities, LaunchPlan
from app.runtime.backends.llamacpp.args import build_llamacpp_args, engine_bind_host
from app.runtime.backends.llamacpp.env import (
    ALLOWED_ENV_EXACT,
    ALLOWED_ENV_PREFIXES,
    build_llamacpp_env,
)
from app.runtime.backends.llamacpp.version import version_string as _llamacpp_version_string

if TYPE_CHECKING:  # pragma: no cover - type-only, never imported at runtime
    from app.runtime.backends.paths import ResolvedModelPaths
    from app.runtime.engine import EngineDriver

# argv[0]. Task 13 puts the binary on PATH at /usr/local/bin/llama-server (linux
# image); the Mac bundle puts it next to the embedded interpreter, on the apple
# PATH env.py emits (scripts/macos/bundle-llamacpp.sh).
BINARY = "llama-server"

CAPABILITIES = BackendCapabilities(
    name="llamacpp",
    display_name="llama.cpp",
    # False, and this is the honest answer rather than the flattering one.
    # llama.cpp's default multi-GPU mode is a LAYER split -- pipeline
    # parallelism. Its `row` mode is deprecated upstream and its `tensor` mode is
    # experimental with hard constraints. Advertising tensor parallelism here
    # would put llama.cpp forward as a drop-in peer of vLLM for "a model too big
    # for one card", which design spec §9.3 explicitly forbids.
    supports_tensor_parallel=False,
    supports_data_parallel=False,
    cached_tokens_reporting="usage",
    # llama.cpp never reads cache_salt (checked at b12644: no "salt" anywhere
    # under tools/server or common): slots match on the
    # longest common prefix whatever the salt.
    honours_cache_salt=False,
    supports_pipeline_parallel=True,
    max_gpus=None,
    openai_paths=frozenset({"/v1/chat/completions", "/v1/completions", "/v1/models"}),
    health_path="/health",
    tokenize_dialect="llamacpp",
    # Only answers once --metrics is on the argv; without it, 501. args.py emits
    # it unconditionally.
    metrics_path="/metrics",
    # llama-server has no priority scheduler. Its request parser ignores unknown
    # fields rather than rejecting them, so the proxy's injected `priority`
    # would be harmlessly discarded -- but advertising True would be a lie, and
    # the proxy uses this flag to stop re-serialising a body for no reason.
    supports_request_priority=False,
    # llama.cpp has LoRA support; this backend does not wire it (no column, no
    # UI), so the honest advertisement is False until it does.
    supports_lora=False,
    # Via --mmproj and the mtmd stack. The projector is a separate GGUF, which
    # is why models.mmproj_filename exists.
    supports_vision=True,
    # llama-server takes ``-m <abs path>``. app/runtime/backends/paths.py is the
    # bridge from a repo id to that path, and this is the flag that asks for it.
    needs_local_model_path=True,
    # The ENGINE fact, driver-invariant: llama.cpp publishes per-build tagged
    # server images upstream (ghcr.io/ggml-org/llama.cpp:server-cuda13-bNNNNN),
    # exactly as vLLM publishes vllm/vllm-openai:vX.Y.Z, so the engine's version
    # CAN be chosen in principle. True, matching VllmBackend.
    #
    # Whether any deployment can HONOUR that is version_pin_available(driver)
    # below, and for llama.cpp the answer is False everywhere today -- for a
    # reason that is neither the engine's nor the driver's. See its docstring.
    supports_version_pin=True,
    env_prefixes=ALLOWED_ENV_PREFIXES,
    env_exact=ALLOWED_ENV_EXACT,
    # llama-server has no gpu_memory_utilization analogue -- verified against
    # `llama-server --help` in the shipped image (checked at b12644), which offers only
    # `-ngl/--n-gpu-layers` (a layer count). Applying vLLM's 0.9 to a llama.cpp
    # row hid 10% of the card from the verdict and reported "won't fit" for
    # models that fit.
    vram_cap_fraction=1.0,
)


class LlamaCppBackend:
    capabilities = CAPABILITIES

    def __init__(self, *, profile: str = "linux") -> None:
        # The deployment profile, set by registry.backends_for and never read
        # from the environment inside this backend: the seam is the
        # constructor, so the unit suite can build an apple backend on a
        # linux CI host. It reaches exactly two members -- plan() (the env
        # has no CUDA keys on apple) and diagnose() (the OOM message is the
        # unified-memory answer). capabilities is the shared class attribute
        # in both profiles.
        self._profile = profile

    def version_string(self) -> str | None:
        """The llama.cpp build tag baked into THIS image, or None.

        From ``VW_LLAMACPP_BUILD`` -- the tag the Dockerfile stamps (decision
        D2: the binary is compiled into the image, so its version is a property
        of the image). A declared value read from the environment, never a
        ``llama-server --version`` subprocess. The version module has no heavy
        imports, so it is safe to import at module top here. On the apple
        profile an unset env var falls back to the stamp file the Mac bundle
        writes beside llama-server (see the version module).
        """
        return _llamacpp_version_string(profile=self._profile)

    # ------------------------------------------------------------------
    # TWO MEMBERS, TWO KINDS OF DRIVER -- and the base implementation ENFORCES
    # the difference. Mirror it here; do not merely match the signatures.
    #
    #   bind_host(driver_name: str)                      <- the driver NAME
    #   version_pin_available(driver: EngineDriver|None) <- the driver OBJECT
    #
    # version_pin_available is bool(getattr(driver, "supports_engine_image",
    # False)). Hand it a NAME and getattr("docker", ...) returns the default, so
    # a docker deployment quietly answers "you cannot pin a version" and the
    # selector is disabled everywhere. That mistake FAILS CLOSED -- nothing
    # raises, nothing logs -- and it is CAMOUFLAGED, because the subprocess case
    # then returns the right answer for the wrong reason. Every subprocess
    # fixture still passes. Sub-project E shipped exactly this into review.
    #
    # VllmBackend therefore raises TypeError on the wrong KIND in both
    # directions, each message naming the other member. Fail-closed is preserved
    # by kind rather than by value: an unknown driver OBJECT is a legitimate
    # unknown and still answers False; a STRING is a programming error.
    #
    # This backend needs the guards MORE than vLLM does, not less:
    # version_pin_available returns False unconditionally here, so no return
    # value could ever reveal a mistyped argument. Without the raise, a caller
    # passing a name would be wrong and would never find out.
    # ------------------------------------------------------------------

    def bind_host(self, driver_name: str) -> str:
        """Bind interface for ``driver_name`` (``settings.engine_driver``).

        Takes the driver NAME, not the object -- the mirror image of
        version_pin_available below.
        """
        if driver_name is not None and not isinstance(driver_name, str):
            raise TypeError(
                f"bind_host() takes the driver NAME (settings.engine_driver), "
                f"not {type(driver_name).__name__}. version_pin_available() is "
                f"the one that takes the object."
            )
        return engine_bind_host(driver_name)

    def version_pin_available(self, driver: EngineDriver | None) -> bool:
        """Can THIS deployment honour a per-model llama.cpp version pin?

        Takes the driver OBJECT, not its name -- see the block comment above.

        The answer is False for EVERY driver, and not for the reason a reader
        expects. It is not that the subprocess driver cannot swap an image
        (true, but only half of it), and not that llama.cpp is unpinnable (it is
        not -- capabilities.supports_version_pin is True, because upstream
        publishes per-build tagged server images). It is that **nothing in this
        build can resolve a llama.cpp version to an image**:
        app/runtime/backends/vllm/images.py maps (channel, version) ->
        vllm/vllm-openai:vX.Y.Z and has no llama.cpp counterpart. C adds none.

        So returning getattr(driver, "supports_engine_image", False) here would
        be actively harmful rather than merely optimistic. Under a docker or k8s
        driver it would enable a version selector whose selection flows into
        _resolve_engine_image() and comes back a **vLLM** image -- launching
        vLLM under the operator's llama.cpp model name. Refusing is a
        CORRECTNESS argument, not a cautious one.

        Sub-project F must add a llama.cpp image resolver before this method may
        read its ``driver`` argument at all; at that point it should read it
        exactly as VllmBackend's does.
        """
        if isinstance(driver, str):
            raise TypeError(
                f"version_pin_available() takes an EngineDriver, not the name "
                f"{driver!r}. bind_host() is the one that takes a name."
            )
        return False

    def plan(
        self,
        model,
        *,
        port: int,
        bind_host: str,
        overrides: dict | None = None,
        resolved=None,
        hf_token: str = "",
        hf_cache_dir: str = "",
        engine_driver: str = "local",
        image: str | None = None,
        # Accepted and IGNORED: VLLM_ENGINE_READY_TIMEOUT_S is a vLLM-only env
        # var. Kept in the signature so the supervisor can pass it uniformly
        # without branching on the backend's name (same reason every backend
        # takes hf_token/hf_cache_dir even if it ignores them).
        load_max_s: float | None = None,
        # Accepted and IGNORED: the KV-cache tier connector is a vLLM feature.
        kv_socket: str | None = None,
        kv_key_file: str | None = None,
        kv_revisions: dict[str, str] | None = None,
        kv_tuning_env: dict[str, str] | None = None,  # vLLM's connector only; unused here
    ) -> LaunchPlan:
        argv = [BINARY] + build_llamacpp_args(
            model,
            port=port,
            bind_host=bind_host,
            resolved=resolved,
            overrides=overrides,
        )
        env = build_llamacpp_env(
            model,
            allowed_prefixes=self.capabilities.env_prefixes,
            allowed_exact=self.capabilities.env_exact,
            profile=self._profile,
        )
        return LaunchPlan(
            argv=argv,
            env=env,
            image=image,
            port=port,
            gpu_indices=list(model.gpu_indices),
        )

    def prepare_launch(self, model: Any, plan: LaunchPlan) -> None:
        """Right before the supervisor spawns the engine (never for a preview): prepare the slot
        tier's state directory. May remove the ``--slot-save-path`` the warden added from
        ``plan.argv`` when the directory is unusable. Never raises."""
        from app.runtime.backends.llamacpp.slot_dir import prepare_launch

        prepare_launch(model, plan.argv)

    def engine_model_id(self, model: Any, resolved: ResolvedModelPaths | None = None) -> str:
        """The id this engine serves: what the proxy must put in ``body['model']``.

        llama.cpp serves the row's ``served_model_name`` as the ``--alias`` it
        registers (see ``app/runtime/backends/llamacpp/args.py``) -- so a request
        body carrying any other model id would reach the engine as an unknown
        name. Pure: no I/O, and ``resolved`` is accepted and ignored -- the
        answer is the same whether or not a resolved path is available.

        Not yet a ``Backend`` Protocol member: the answer is per row, and the
        member is added only once MLX has it too -- adding it first would make
        ``isinstance(x, Backend)`` false for every backend that lacks it.
        """
        served: str = model.served_model_name
        return served

    def health_url(self, host: str, port: int) -> str:
        return f"http://{host}:{port}{self.capabilities.health_path}"

    def diagnose(self, log_tail: str):
        from app.runtime.backends.llamacpp.diagnostics import diagnose_llamacpp_log

        return diagnose_llamacpp_log(log_tail, profile=self._profile)

    def parse_metrics(self, body: str):
        from app.runtime.backends.llamacpp.metrics import read

        return read(body)
