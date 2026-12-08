"""name -> Backend.

The ONE place a backend is registered. Adding a backend is adding a line to
``_BACKENDS``; adding a driver is adding a class under ``app/runtime/engine/``.
Neither multiplies the other, which is the whole point of decision D1.

Name resolution ONLY. Capability questions go to the backend --
``registry.get(name).capabilities`` and ``.version_pin_available(driver)``.
"""

from __future__ import annotations

import logging
import re
import time
from typing import Any

from app.platform_profile import PROFILE, PROFILES
from app.runtime.backends import Backend
from app.runtime.backends.llamacpp import LlamaCppBackend
from app.runtime.backends.mlx import MlxBackend
from app.runtime.backends.module_backend import (
    EngineSettingsError,
    ModuleBackend,
    ModulePlanRefused,
    ModulesUnavailable,
    valid_module_id,
    validate_settings,
)
from app.runtime.backends.vllm import VllmBackend


def _check_profile(profile: str) -> None:
    """Both per-profile answers reject a profile the deployment cannot be,
    the way get() rejects a backend name: loud, at the seam, naming the
    accepted values. A typo in LMW_PLATFORM_PROFILE must fail here and at
    import -- never silently serve the wrong backend set."""
    if profile not in PROFILES:
        raise ValueError(f"unknown profile {profile!r}; accepted values: {', '.join(PROFILES)}")


def backends_for(profile: str) -> dict[str, Backend]:
    """The backend set a profile runs. PURE in its argument, and it answers
    FRESH: every call builds its own dict, so mutating the result can never
    leak into the live registry. The profile, not the process's OS identity,
    is the seam -- resolving by the running platform would make the unit
    suite see one registry on CI and another on a developer's Mac (OVERSEER,
    planner iter 22)."""
    _check_profile(profile)
    # Registered in the order they arrived; PRESENTED sorted -- available()
    # sorts, deliberately, so registration order and presentation order stay
    # independent.
    if profile == "apple":
        return {
            # profile="apple" reaches the backend's env builder (no CUDA keys)
            # and its OOM diagnosis (unified-memory message); the linux branch
            # below keeps the unprofiled backend, byte-identical to today.
            "llamacpp": LlamaCppBackend(profile="apple"),
            "mlx": MlxBackend(),
        }
    return {
        "vllm": VllmBackend(),
        "llamacpp": LlamaCppBackend(),
    }


def default_for(profile: str) -> str:
    """The backend a NULL/'' models.backend row decodes to, per profile.
    ``linux`` is vLLM exactly as D6 has always said; ``apple`` is MLX, which
    registers in this profile and is its default. A default that is not in
    backends_for(profile) would make get(None) raise on every legacy row of
    that profile, which the 0050 migration and this seam exist to prevent."""
    _check_profile(profile)
    return "mlx" if profile == "apple" else "vllm"


_BACKENDS: dict[str, Backend] = backends_for(PROFILE)
DEFAULT_BACKEND = default_for(PROFILE)


class UnknownBackendError(ValueError):
    """Raised when a model row names a backend this build does not have.

    Deliberately NOT a silent fallback to the default. A row asking for a
    backend we cannot serve is either a bug or a downgrade past the release
    that added it; launching vLLM instead would serve the wrong program under
    the operator's chosen name.
    """


class EngineDriverMismatch(ValueError):
    """The configured engine driver cannot run the model's engine module (a folder module
    under the Docker driver, an image-only one under the subprocess driver)."""


_log = logging.getLogger(__name__)

# Engine modules read from lmw (template launch only), by id. Replaced whole by
# ``refresh_modules`` -- never mutated -- so a reader on another thread sees one listing.
_MODULES: dict[str, ModuleBackend] = {}
_INVALID_MODULES: list[dict[str, Any]] = []
#: True when lmw did not answer at startup (after one retry): module rows then say so
#: instead of "not installed", and writes naming a module are a 503.
_MODULES_UNAVAILABLE = False
#: lmw's ``allow_unsigned`` (``VW_MODULES_ALLOW_UNSIGNED``); False when not read.
_MODULES_ALLOW_UNSIGNED = False
#: The pause before the one retry of the startup read.
REFRESH_RETRY_S = 1.0

MODULES_UNAVAILABLE_REASON = "engine modules unavailable (lmw not reachable)"

#: Every built-in engine name, on every profile. A module never takes one: data must not
#: displace a built-in, even one this profile does not run.
BUILTIN_BACKEND_NAMES: tuple[str, ...] = ("vllm", "llamacpp", "mlx")

__all__ = [
    "EngineDriverMismatch",
    "EngineSettingsError",
    "ModulePlanRefused",
    "ModulesUnavailable",
]


def is_builtin(name: str | None) -> bool:
    """A name the Python built-ins serve (``None``/``""``: the default backend)."""
    return not name or name in _BACKENDS


def module_for(name: str | None) -> ModuleBackend | None:
    return _MODULES.get(name) if name else None


def invalid_modules() -> list[dict[str, Any]]:
    """The manifests lmw refused, each ``{dir, id, code, reason}``."""
    return list(_INVALID_MODULES)


def modules_unavailable() -> bool:
    """lmw did not answer the startup read of the engine modules."""
    return _MODULES_UNAVAILABLE


def modules_allow_unsigned() -> bool:
    """Whether lmw loads unsigned modules (``VW_MODULES_ALLOW_UNSIGNED=1``)."""
    return _MODULES_ALLOW_UNSIGNED


def missing_engine_reason(name: str | None) -> str | None:
    """``None`` when ``name`` is an engine this install has; else why not, for users:
    the modules could not be read, or the module is not installed."""
    if is_known(name):
        return None
    if _MODULES_UNAVAILABLE and name not in BUILTIN_BACKEND_NAMES:
        return MODULES_UNAVAILABLE_REASON
    return f"engine module '{name}' not installed"


def load_refusal(name: str | None, driver_name: str) -> str | None:
    """Why a model on ``name`` cannot be loaded under ``driver_name``, or ``None``: the
    engine is missing, or the driver cannot run the module."""
    missing = missing_engine_reason(name)
    if missing is not None:
        return missing
    module = module_for(name)
    return module.driver_refusal(driver_name) if module is not None else None


def _semver_core(version: Any) -> tuple[int, int, int] | None:
    """``(major, minor, patch)`` of a SemVer string without a prerelease; ``None`` for anything
    else (a prerelease, or not SemVer). Build metadata after ``+`` is ignored."""
    if not isinstance(version, str):
        return None
    m = re.fullmatch(
        r"(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)(\+[0-9A-Za-z.-]+)?", version
    )
    if m is None:
        return None
    return int(m.group(1)), int(m.group(2)), int(m.group(3))


def _pick_modules(listing: dict[str, Any]) -> tuple[dict[str, ModuleBackend], list[dict[str, Any]]]:
    """One backend per id: the newest release (not a prerelease) that launches by template,
    chosen here by comparing SemVer cores (the listing order is not relied on). An id with only
    prereleases is not offered: there is no per-model version pin yet. A built-in's id (any of
    ``BUILTIN_BACKEND_NAMES``, whatever the profile) is never taken by a module, and an id with
    a bundled release takes only bundled releases. A malformed entry is skipped with a warning and returned as an invalid
    entry (code ``parse_error``): one bad entry never stops the rest."""
    best: dict[str, tuple[tuple[int, int, int], ModuleBackend]] = {}
    malformed: list[dict[str, Any]] = []
    # An id with ANY valid bundled module (whatever its launch kind, prerelease or not) uses
    # only its bundled releases: a data module never displaces a bundled one (lmw's own
    # unpinned choice, kept here).
    bundled_ids = {
        e.get("id")
        for e in listing.get("valid") or []
        if isinstance(e, dict) and e.get("source") == "bundled"
    }
    for entry in listing.get("valid") or []:
        if not isinstance(entry, dict):
            continue
        mid = entry.get("id")
        if (
            not isinstance(mid, str)
            or not valid_module_id(mid)
            or mid in BUILTIN_BACKEND_NAMES
            or entry.get("launch") != "template"
            or entry.get("prerelease")
            or (mid in bundled_ids and entry.get("source") != "bundled")
        ):
            continue
        core = _semver_core(entry.get("version"))
        if core is None:
            continue
        if mid in best and best[mid][0] >= core:
            continue
        try:
            backend = ModuleBackend(entry)
        except Exception as e:  # noqa: BLE001 -- a malformed entry must not stop startup
            _log.warning("engine module %r has an unusable listing entry: %r", mid, e)
            malformed.append(
                {
                    "dir": "",
                    "id": mid,
                    "code": "parse_error",
                    "reason": f"the module listing entry could not be read: {e!r}",
                }
            )
            continue
        best[mid] = (core, backend)
    return {mid: b for mid, (_, b) in best.items()}, malformed


def _read_listing() -> dict[str, Any] | None:
    """lmw's module listing, or ``None`` (logged) when lmw gives no usable answer."""
    from app.system import lmw_internal

    try:
        answer = lmw_internal.call_raw_blocking("GET", "modules", timeout=10.0)
    except lmw_internal.Unavailable as e:
        _log.warning("engine modules not read: lmw gave no answer (%s)", e.reason)
        return None
    if answer.status != 200 or not isinstance(answer.body, dict):
        _log.warning("engine modules not read: lmw answered HTTP %s", answer.status)
        return None
    body: dict[str, Any] = answer.body
    return body


def refresh_modules() -> None:
    """Read the installed engine modules from lmw and register the template ones.

    A no-op unless this process runs behind lmw (``VW_BEHIND_LMW=1``): without lmw there
    are no template modules, as before. Never raises. lmw starts the app, so it should
    answer at once; a failed read is retried once after ``REFRESH_RETRY_S``. If it still
    fails the template modules are left absent (fail closed), the built-ins carry on, and
    ``modules_unavailable()`` says so (module rows read "engine modules unavailable")."""
    global _MODULES, _INVALID_MODULES, _MODULES_UNAVAILABLE, _MODULES_ALLOW_UNSIGNED
    from app.system import lmw_internal

    if not lmw_internal.enabled():
        return
    body = _read_listing()
    if body is None:
        time.sleep(REFRESH_RETRY_S)
        body = _read_listing()
    picked: tuple[dict[str, ModuleBackend], list[dict[str, Any]]] | None = None
    if body is not None:
        try:
            picked = _pick_modules(body)
        except Exception as e:  # noqa: BLE001 -- never fatal at startup
            _log.warning("engine modules not read: unusable listing (%r)", e)
    if body is None or picked is None:
        _MODULES, _INVALID_MODULES = {}, []
        _MODULES_UNAVAILABLE, _MODULES_ALLOW_UNSIGNED = True, False
        return
    modules, malformed = picked
    _MODULES = modules
    _INVALID_MODULES = [i for i in body.get("invalid") or [] if isinstance(i, dict)] + malformed
    _MODULES_UNAVAILABLE = False
    _MODULES_ALLOW_UNSIGNED = body.get("allow_unsigned") is True


def validate_engine_settings(backend: str, values: dict[str, Any]) -> dict[str, Any]:
    """``values`` checked against the module's settings by lmw; returns them with defaults
    filled. Raises ``EngineSettingsError(errors)`` when refused, ``UnknownBackendError`` when
    ``backend`` is not an installed template module and ``ModulesUnavailable`` when lmw gives
    no usable answer."""
    module = _MODULES.get(backend) if valid_module_id(backend) else None
    if module is None:
        raise UnknownBackendError(f"unknown engine {backend!r}")
    return validate_settings(module.module_id, module.version, values)


def available() -> tuple[str, ...]:
    # SORTED, not insertion-ordered, and that is a contract rather than a
    # detail: sub-project C registers "llamacpp" after "vllm" but asserts
    # available() == ("llamacpp", "vllm") and that /api/system/backends lists
    # them in that order. Sorting here is what makes a registration order and
    # a presentation order independent of each other.
    return tuple(sorted({*_BACKENDS, *_MODULES}))


def is_known(name: str | None) -> bool:
    return not name or name in _BACKENDS or name in _MODULES


def get(name: str | None) -> Backend:
    """Resolve a backend name to its implementation.

    ``None`` and ``""`` resolve to :data:`DEFAULT_BACKEND` -- decision D6:
    ``models.backend`` is nullable, existing rows are not backfilled, and NULL
    means vLLM. Putting that default here rather than at each read site is what
    keeps it to one line when a second backend lands.
    """
    key = name or DEFAULT_BACKEND
    if key in _BACKENDS:
        return _BACKENDS[key]
    if key in _MODULES:
        return _MODULES[key]
    raise UnknownBackendError(f"unknown backend {key!r}; this build has {', '.join(available())}")


# NOTE: there is deliberately no supports_version_pin() here. Capability
# questions -- that one included -- are answered by the backend itself:
# Backend.capabilities.supports_version_pin (the engine fact) and
# Backend.version_pin_available(driver) (the deployment fact). Operator ruling,
# 2026-09-01: "can you pick a version" is a fact about the engine. Adding a
# helper here would be a second way to ask one question.
