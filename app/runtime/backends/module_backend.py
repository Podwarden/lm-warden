"""A backend built from an installed engine module (``engine.toml``) that launches by template.

``lmw`` scans the modules and answers ``GET /internal/v1/modules``; an entry whose ``launch`` is
``template`` becomes one ``ModuleBackend``. Its ``plan`` asks ``lmw`` to render the template
(``POST /internal/v1/modules/{id}/plan``), so argv and env come from the manifest and never
from Python code. Behaviour-launched modules (vllm, llamacpp, mlx) do not come here: the
built-in Python backend with the same id stays their backend.

A module is identified by (id, SemVer version). Each ``ModuleBackend`` is ONE version: the
registry keeps one per installed version and picks the model's pin (``engine_module_version``)
or, unpinned, the newest release. Every call names its version explicitly so a newer install
appearing mid-load cannot change what is rendered.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Any

from app.runtime.backends import BackendCapabilities, LaunchPlan
from app.system import lmw_internal

#: A module id: lower-case words joined by single hyphens, 2..32 characters. Always
#: ``re.fullmatch`` (a trailing newline must not pass).
MODULE_ID_RE = re.compile(r"[a-z][a-z0-9]*(-[a-z0-9]+)*")
MODULE_ID_MIN, MODULE_ID_MAX = 2, 32

#: The settings that come from the model's own columns, never from ``engine_settings``.
RESERVED_SETTINGS = (
    "tensor_parallel_size",
    "data_parallel_size",
    "max_model_len",
    "gpu_memory_utilization",
)

PLAN_TIMEOUT_S = 10.0
VALIDATE_TIMEOUT_S = 10.0


def valid_module_id(value: object) -> bool:
    return (
        isinstance(value, str)
        and MODULE_ID_MIN <= len(value) <= MODULE_ID_MAX
        and MODULE_ID_RE.fullmatch(value) is not None
    )


#: A module version, as lmw accepts it: SemVer 2.0 without build metadata, in lower case
#: only (it becomes part of a mount path, ``<id>-<version>``, at most 64 characters).
MODULE_VERSION_RE = re.compile(
    r"(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)(-[0-9a-z-]+(\.[0-9a-z-]+)*)?"
)
MODULE_REF_MAX = 64


def valid_module_version(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) <= MODULE_REF_MAX - 1 - MODULE_ID_MIN
        and MODULE_VERSION_RE.fullmatch(value) is not None
    )


class ModuleVersionRefused(ValueError):
    """A model's module version pin that cannot be honoured: that version is not installed,
    or there is no pin and the module has no release (only prereleases)."""


class EngineSettingsError(ValueError):
    """``engine_settings`` that the module refuses. ``errors`` is lmw's list of
    ``{"name", "reason"}``."""

    def __init__(self, errors: list[dict[str, Any]]) -> None:
        super().__init__("invalid engine_settings")
        self.errors = errors


class ModulesUnavailable(RuntimeError):
    """lmw gave no usable answer (unreachable, or an error that is not a refusal)."""


class ModulePlanRefused(RuntimeError):
    """lmw refused to plan this launch (``422``): the model's settings, the GPU rule or the
    template. The message names each refused setting as ``name: reason``."""


def base_env(*, hf_token: str, hf_cache_dir: str) -> dict[str, str]:
    """The environment every template launch gets (lmw locks these keys): the HF cache and
    token from the same helper the vLLM builder uses, the engine PATH the built-in engines
    get on this profile, and the warden's own ``HOME`` when it has one."""
    from app.platform_profile import PROFILE
    from app.runtime.backends.llamacpp.env import engine_path
    from app.runtime.backends.vllm.env import hf_env

    env = {**hf_env(hf_token=hf_token, hf_cache_dir=hf_cache_dir), "PATH": engine_path(PROFILE)}
    home = os.environ.get("HOME")
    if home:
        env["HOME"] = home
    return env


def _refusal(module_id: str, body: Any) -> str:
    """lmw's 422, as one sentence: the detail, then each ``name: reason``."""
    text = f"engine module '{module_id}' refused this launch: {_detail(body)}"
    errors = body.get("errors") if isinstance(body, dict) else None
    if isinstance(errors, list):
        named = [
            f"{e.get('name')}: {e.get('reason')}"
            for e in errors
            if isinstance(e, dict) and e.get("name") is not None
        ]
        if named:
            text += " (" + "; ".join(named) + ")"
    return text


@dataclass(frozen=True)
class ModuleEntry:
    id: str
    version: str
    prerelease: bool
    launch: str
    raw: dict[str, Any]


def _capabilities(entry: dict[str, Any]) -> BackendCapabilities:
    c = entry["capabilities"]
    return BackendCapabilities(
        name=entry["id"],
        display_name=str(c.get("display_name") or entry.get("display_name") or entry["id"]),
        supports_tensor_parallel=bool(c["supports_tensor_parallel"]),
        supports_pipeline_parallel=bool(c["supports_pipeline_parallel"]),
        max_gpus=c.get("max_gpus"),
        openai_paths=frozenset(c["openai_paths"]),
        health_path=str(c["health_path"]),
        metrics_path=c.get("metrics_path"),
        supports_request_priority=bool(c["supports_request_priority"]),
        supports_lora=bool(c["supports_lora"]),
        supports_vision=bool(c["supports_vision"]),
        needs_local_model_path=bool(c["needs_local_model_path"]),
        supports_version_pin=bool(c["supports_version_pin"]),
        env_prefixes=tuple(c["env_prefixes"]),
        env_exact=frozenset(c["env_exact"]),
        vram_cap_fraction=c.get("vram_cap_fraction"),
        supports_data_parallel=bool(c.get("supports_data_parallel", False)),
        cached_tokens_reporting=c.get("cached_tokens_reporting", "usage"),
        kv_block_size_in_metrics=bool(c.get("kv_block_size_in_metrics", False)),
        honours_cache_salt=bool(c.get("honours_cache_salt", False)),
        health_means_ready=bool(c.get("health_means_ready", True)),
        telemetry=c.get("telemetry", "engine_prometheus"),
        tokenize_dialect=c.get("tokenize_dialect"),
    )


def _route(module_id: str, action: str) -> str:
    # The id is checked against MODULE_ID_RE before it gets here; it is a path segment.
    if not valid_module_id(module_id):
        raise ValueError(f"invalid engine id {module_id!r}")
    return f"modules/{module_id}/{action}"


def _detail(body: Any) -> str:
    if isinstance(body, dict):
        d = body.get("detail")
        if isinstance(d, str):
            return d
    return "no detail"


def validate_settings(module_id: str, version: str, values: dict[str, Any]) -> dict[str, Any]:
    """Ask lmw to validate ``values`` against the module's settings. Returns the values with
    defaults filled. Raises ``EngineSettingsError`` when the module refuses them and
    ``ModulesUnavailable`` when lmw gives no usable answer."""
    try:
        answer = lmw_internal.post_blocking(
            _route(module_id, "validate-settings") + f"?version={version}",
            {"engine_settings": values},
            timeout=VALIDATE_TIMEOUT_S,
        )
    except lmw_internal.Unavailable as e:
        raise ModulesUnavailable(f"engine modules are unavailable: {e.reason}") from None
    body = answer.body
    if (
        answer.status == 200
        and isinstance(body, dict)
        and isinstance(body.get("engine_settings"), dict)
    ):
        filled: dict[str, Any] = body["engine_settings"]
        return filled
    if answer.status == 422 and isinstance(body, dict) and isinstance(body.get("errors"), list):
        raise EngineSettingsError([e for e in body["errors"] if isinstance(e, dict)])
    raise ModulesUnavailable(f"engine modules answered HTTP {answer.status}: {_detail(body)}")


class ModuleBackend:
    """One template-launched engine module, pinned to one version."""

    def __init__(self, entry: dict[str, Any]) -> None:
        self.module_id: str = entry["id"]
        self.version: str = entry["version"]
        self.source: str = entry.get("source", "")
        self.content_hash: str = entry.get("content_hash", "")
        #: lmw's verdict on the manifest: ``{state: bundled|signed|unsigned, key_id, key_name}``;
        #: ``None`` when lmw did not say (an older lmw).
        trust = entry.get("trust")
        self.trust: dict[str, Any] | None = dict(trust) if isinstance(trust, dict) else None
        self.settings: list[dict[str, Any]] = list(entry.get("settings") or [])
        #: ``folder`` (a program: the subprocess driver) or ``image`` (the Docker driver);
        #: ``None`` when lmw did not say, which no driver accepts.
        form = entry.get("form")
        self.form: str | None = form if form in ("folder", "image") else None
        self.capabilities = _capabilities(entry)

    def driver_refusal(self, driver_name: str) -> str | None:
        """Why ``driver_name`` (``settings.engine_driver``) cannot run this module, or
        ``None``. Asked before any GPU is claimed."""
        if self.form is None:
            return f"engine module '{self.module_id}' does not say which driver can run it"
        if driver_name == "docker" and self.form != "image":
            return f"engine module '{self.module_id}' has no image; the docker driver cannot run it"
        if driver_name != "docker" and self.form == "image":
            return (
                f"engine module '{self.module_id}' is image-only; "
                f"the subprocess driver cannot run it"
            )
        return None

    # -- Backend -----------------------------------------------------------------------

    def version_string(self) -> str | None:
        return self.version

    def version_pin_available(self, driver: Any) -> bool:
        if isinstance(driver, str):
            raise TypeError(
                f"version_pin_available() takes an EngineDriver, not the name {driver!r}. "
                f"bind_host() is the one that takes a name."
            )
        # The vLLM image pin does not apply to a module: its image is in the manifest.
        return False

    def bind_host(self, driver_name: str) -> str:
        if driver_name is not None and not isinstance(driver_name, str):
            raise TypeError(
                f"bind_host() takes the driver NAME (settings.engine_driver), "
                f"not {type(driver_name).__name__}."
            )
        # Same security rule as every engine: loopback unless the driver puts the engine
        # in its own network namespace.
        from app.runtime.backends.llamacpp.args import engine_bind_host

        return engine_bind_host(driver_name)

    def _model_settings(self, model: Any, overrides: dict[str, Any] | None) -> dict[str, Any]:
        """The model's non-null values for the reserved settings (the real columns), with
        the load's in-memory overrides on top."""
        ov = overrides or {}
        out: dict[str, Any] = {}
        for key in RESERVED_SETTINGS:
            value = ov[key] if key in ov else getattr(model, key, None)
            if value is not None:
                out[key] = value
        return out

    def plan(
        self,
        model: Any,
        *,
        port: int,
        bind_host: str,
        overrides: dict[str, Any] | None = None,
        resolved: Any = None,
        hf_token: str = "",
        hf_cache_dir: str = "",
        **_launch_context: Any,
    ) -> LaunchPlan:
        body = {
            "context": {
                "port": port,
                "host": bind_host,
                "model_path": getattr(resolved, "model_path", None) if resolved else None,
                "model_id": model.hf_repo,
                "served_name": model.served_model_name,
                "gpu_indices": list(model.gpu_indices),
                # lmw sets these (and CUDA_VISIBLE_DEVICES from gpu_indices) after the
                # manifest's own env; a manifest cannot name them.
                "base_env": base_env(hf_token=hf_token, hf_cache_dir=hf_cache_dir),
            },
            "engine_settings": dict(getattr(model, "engine_settings", None) or {}),
            "model_settings": self._model_settings(model, overrides),
        }
        try:
            answer = lmw_internal.post_blocking(
                _route(self.module_id, "plan") + f"?version={self.version}",
                body,
                timeout=PLAN_TIMEOUT_S,
            )
        except lmw_internal.Unavailable as e:
            raise RuntimeError(f"engine module '{self.module_id}': {e.reason}") from None
        rendered = answer.body
        if answer.status == 422:
            raise ModulePlanRefused(_refusal(self.module_id, rendered))
        if answer.status != 200 or not isinstance(rendered, dict):
            raise RuntimeError(
                f"engine module '{self.module_id}' could not plan this launch: "
                f"{_detail(rendered)}"
            )
        return LaunchPlan(
            argv=[str(a) for a in rendered["argv"]],
            env={str(k): str(v) for k, v in (rendered.get("env") or {}).items()},
            image=rendered.get("image"),
            port=port,
            gpu_indices=list(model.gpu_indices),
        )

    def health_url(self, host: str, port: int) -> str:
        return f"http://{host}:{port}{self.capabilities.health_path}"

    def diagnose(self, log_tail: str) -> None:
        return None

    def parse_metrics(self, body: str) -> None:
        return None

    def engine_model_id(self, model: Any, resolved: Any = None) -> str:
        served: str = model.served_model_name
        return served
