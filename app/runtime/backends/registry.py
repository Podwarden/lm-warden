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
from typing import Any, NamedTuple

from app.platform_profile import PROFILE, PROFILES
from app.runtime.backends import Backend
from app.runtime.backends.llamacpp import LlamaCppBackend
from app.runtime.backends.mlx import MlxBackend
from app.runtime.backends.module_backend import (
    EngineSettingsError,
    ModuleBackend,
    ModulePlanRefused,
    ModulesUnavailable,
    ModuleVersionRefused,
    valid_module_id,
    valid_module_version,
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

# Engine modules read from lmw (template launch only), by id: the version an unpinned model
# uses (the newest release; for an id with only prereleases, the newest prerelease, which
# answers capability questions but is never loaded unpinned). Replaced whole by
# ``refresh_modules`` -- never mutated -- so a reader on another thread sees one listing.
_MODULES: dict[str, ModuleBackend] = {}
#: Every installed template version of each module, by id then version: what a model's
#: ``engine_module_version`` pin may name. Replaced together with ``_MODULES``.
_MODULE_VERSIONS: dict[str, dict[str, ModuleBackend]] = {}
#: Ids that have a release (a version that is not a prerelease) an unpinned model can use.
_RELEASED: frozenset[str] = frozenset()
# The three are assigned one after another, not as one object: ``refresh_modules`` runs once,
# in the app's startup (app/main.py), before any request is served. A runtime rescan must
# swap them as one object first.
_INVALID_MODULES: list[dict[str, Any]] = []
#: True when lmw did not answer at startup (after one retry): module rows then say so
#: instead of "not installed", and writes naming a module are a 503.
_MODULES_UNAVAILABLE = False
#: lmw's ``allow_unsigned`` (``VW_MODULES_ALLOW_UNSIGNED``); False when not read.
_MODULES_ALLOW_UNSIGNED = False
#: The serial of the revocation list lmw applies; ``None`` when not read.
_REVOCATION_SERIAL: int | None = None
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
    "ModuleVersionRefused",
    "ModulesUnavailable",
]


def is_builtin(name: str | None) -> bool:
    """A name the Python built-ins serve (``None``/``""``: the default backend)."""
    return not name or name in _BACKENDS


def module_for(name: str | None, version: str | None = None) -> ModuleBackend | None:
    """The module ``name`` at ``version`` (``None``: the version an unpinned model uses), or
    ``None`` when that is not installed."""
    if not name:
        return None
    if version:
        return _MODULE_VERSIONS.get(name, {}).get(version)
    return _MODULES.get(name) if name in _RELEASED else None


def module_versions(name: str | None) -> list[str]:
    """The installed versions of module ``name``, newest first (prereleases included)."""
    by_version = _MODULE_VERSIONS.get(name or "", {})
    return sorted(by_version, key=_semver_key, reverse=True)


def version_refusal(name: str | None, version: str | None) -> str | None:
    """Why a model on module ``name`` pinned to ``version`` cannot use it, or ``None``.

    A built-in engine takes no module pin (``ModelSpec`` refuses one). A pin must name an
    installed version; no pin needs a release, because a prerelease (a nightly) is only
    used when a model names it."""
    if is_builtin(name) or name not in _MODULE_VERSIONS:
        return None
    if version:
        if version in _MODULE_VERSIONS[name]:
            return None
        refused = _refused_code(name, version)
        if refused is not None:
            return f"engine module '{name}' version '{version}' is refused by lmw ({refused})"
        return f"engine module '{name}' version '{version}' is not installed"
    if name in _RELEASED:
        return None
    return f"engine module '{name}' has no released version; " f"pin one with engine_module_version"


def _refused_code(name: str, version: str) -> str | None:
    """The code lmw refused module ``name`` at ``version`` with, or ``None`` when lmw did not
    list that exact version as invalid."""
    for i in _INVALID_MODULES:
        if i.get("id") == name and i.get("version") == version:
            code = i.get("code")
            return code if isinstance(code, str) and code else "refused"
    return None


def module_trust(name: str | None, version: str | None = None) -> dict[str, Any] | None:
    """lmw's trust verdict for the module ``name`` at ``version`` (``None``: the version an
    unpinned model uses): ``{state: bundled|signed|unsigned, key_id, key_name}``. ``None``
    for a built-in, a module that is not installed, or an lmw that does not report trust."""
    module = module_for(name, version)
    if module is None or module.trust is None:
        return None
    return dict(module.trust)


def modules_revocation_serial() -> int | None:
    """The serial of the revocation list lmw applies; ``None`` when lmw was not read."""
    return _REVOCATION_SERIAL


def invalid_modules() -> list[dict[str, Any]]:
    """The manifests lmw refused, each ``{dir, id, version, code, reason}``, passed through as lmw
    sent them (codes include ``bad_signature``, ``unknown_key``, ``payload_mismatch``,
    ``revoked``; a revocation-list problem has ``id: null``)."""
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


def load_refusal(name: str | None, driver_name: str, version: str | None = None) -> str | None:
    """Why a model on ``name`` (pinned to ``version``) cannot be loaded under
    ``driver_name``, or ``None``: the engine is missing, the pinned version is not installed
    (or there is no pin and no release), or the driver cannot run that module version."""
    missing = missing_engine_reason(name)
    if missing is not None:
        return missing
    refused = version_refusal(name, version)
    if refused is not None:
        return refused
    module = module_for(name, version)
    return module.driver_refusal(driver_name) if module is not None else None


def engine_error(name: str | None, version: str | None = None) -> str | None:
    """What a model row shows when it cannot be loaded for want of its engine: the module is
    missing, or its pin cannot be honoured. ``None`` when the engine is there."""
    return missing_engine_reason(name) or version_refusal(name, version)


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


def _semver_key(version: str) -> tuple[Any, ...]:
    """A sort key that orders SemVer strings by precedence (a prerelease sorts before its
    release; numeric prerelease fields compare as numbers). Unparsable strings sort first."""
    m = re.fullmatch(
        r"(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)(?:-([0-9A-Za-z.-]+))?(?:\+.*)?",
        version,
    )
    if m is None:
        return (-1,)
    core = (int(m.group(1)), int(m.group(2)), int(m.group(3)))
    if m.group(4) is None:
        return (*core, 1, ())
    fields = tuple((0, int(f), "") if f.isdigit() else (1, 0, f) for f in m.group(4).split("."))
    return (*core, 0, fields)


class _Picked(NamedTuple):
    #: id -> the version an unpinned model uses (see ``_MODULES``).
    default: dict[str, ModuleBackend]
    #: id -> version -> backend: every pinnable template version.
    versions: dict[str, dict[str, ModuleBackend]]
    #: ids with a release an unpinned model can use.
    released: frozenset[str]
    malformed: list[dict[str, Any]]


def _pick_modules(listing: dict[str, Any]) -> _Picked:
    """Every template-launched module version, and per id the one an unpinned model uses: the
    newest release (not a prerelease), chosen by SemVer precedence (the listing order is not
    relied on). An id with a bundled module takes only bundled versions when unpinned; a
    model may still pin any installed version, as lmw allows, unless the bundled module
    launches by behaviour (then the id is not offered at all). An id with only prereleases is
    offered, but only to a model that pins a version. A built-in's id (any of
    ``BUILTIN_BACKEND_NAMES``, whatever the profile) is never taken by a module. A malformed
    entry is skipped with a warning and returned as an invalid entry (code
    ``parse_error``): one bad entry never stops the rest."""
    versions: dict[str, dict[str, ModuleBackend]] = {}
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
        version = entry.get("version")
        if (
            not isinstance(mid, str)
            or not valid_module_id(mid)
            or mid in BUILTIN_BACKEND_NAMES
            or entry.get("launch") != "template"
            or not isinstance(version, str)
            or not valid_module_version(version)
        ):
            continue
        try:
            backend = ModuleBackend(entry)
        except Exception as e:  # noqa: BLE001 -- a malformed entry must not stop startup
            _log.warning("engine module %r has an unusable listing entry: %r", mid, e)
            malformed.append(
                {
                    "dir": "",
                    "id": mid,
                    "version": version,
                    "code": "parse_error",
                    "reason": f"the module listing entry could not be read: {e!r}",
                }
            )
            continue
        versions.setdefault(mid, {})[version] = backend
    default: dict[str, ModuleBackend] = {}
    released: set[str] = set()
    for mid, by_version in list(versions.items()):
        # Unpinned: bundled versions only when the id has a bundled module.
        usable = {
            v: b for v, b in by_version.items() if mid not in bundled_ids or b.source == "bundled"
        }
        if not usable:
            # The bundled module of this id launches by behaviour (not a template): a data
            # module never takes its id, pinned or not.
            del versions[mid]
            continue
        releases = [v for v in usable if _semver_core(v) is not None]
        if releases:
            released.add(mid)
            default[mid] = usable[max(releases, key=_semver_key)]
        else:
            # Only prereleases: this one answers capability questions; a load needs a pin.
            default[mid] = usable[max(usable, key=_semver_key)]
    return _Picked(default, versions, frozenset(released), malformed)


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
    global _MODULES, _MODULE_VERSIONS, _RELEASED
    global _INVALID_MODULES, _MODULES_UNAVAILABLE, _MODULES_ALLOW_UNSIGNED, _REVOCATION_SERIAL
    from app.system import lmw_internal

    if not lmw_internal.enabled():
        return
    body = _read_listing()
    if body is None:
        time.sleep(REFRESH_RETRY_S)
        body = _read_listing()
    picked: _Picked | None = None
    if body is not None:
        try:
            picked = _pick_modules(body)
        except Exception as e:  # noqa: BLE001 -- never fatal at startup
            _log.warning("engine modules not read: unusable listing (%r)", e)
    if body is None or picked is None:
        _MODULES, _MODULE_VERSIONS, _RELEASED, _INVALID_MODULES = {}, {}, frozenset(), []
        _MODULES_UNAVAILABLE, _MODULES_ALLOW_UNSIGNED = True, False
        _REVOCATION_SERIAL = None
        return
    _MODULES, _MODULE_VERSIONS, _RELEASED = picked.default, picked.versions, picked.released
    _INVALID_MODULES = [
        i for i in body.get("invalid") or [] if isinstance(i, dict)
    ] + picked.malformed
    _MODULES_UNAVAILABLE = False
    _MODULES_ALLOW_UNSIGNED = body.get("allow_unsigned") is True
    revocation = body.get("revocation")
    serial = revocation.get("serial") if isinstance(revocation, dict) else None
    _REVOCATION_SERIAL = (
        serial if isinstance(serial, int) and not isinstance(serial, bool) else None
    )


def validate_engine_settings(
    backend: str, values: dict[str, Any], version: str | None = None
) -> dict[str, Any]:
    """``values`` checked by lmw against the settings of module ``backend`` at ``version``
    (``None``: the version an unpinned model uses); returns them with defaults filled.
    Raises ``EngineSettingsError(errors)`` when refused, ``ModuleVersionRefused`` when the pin
    cannot be honoured (see ``version_refusal``), ``UnknownBackendError`` when ``backend`` is
    not an installed template module and ``ModulesUnavailable`` when lmw gives no usable
    answer."""
    if not valid_module_id(backend) or backend not in _MODULE_VERSIONS:
        raise UnknownBackendError(f"unknown engine {backend!r}")
    refused = version_refusal(backend, version)
    if refused is not None:
        raise ModuleVersionRefused(refused)
    module = module_for(backend, version)
    assert module is not None  # version_refusal said it is installed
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


def pin_of(model: Any) -> str | None:
    """A model row's engine module version pin; ``None`` when unpinned (anything but a
    non-empty string reads as unpinned)."""
    pin = getattr(model, "engine_module_version", None)
    return pin if isinstance(pin, str) and pin else None


def for_model(model: Any) -> Backend:
    """``get`` for a model row: its backend at its pinned module version."""
    pin = pin_of(model)
    name = getattr(model, "backend", None)
    return get(name, pin) if pin else get(name)


def get(name: str | None, version: str | None = None) -> Backend:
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
        # A pinned version when it is installed. Otherwise the default version answers:
        # callers here ask capability questions (paths, cache facts) and must not fail on
        # the request path; a load is refused first by ``load_refusal``, which checks the pin.
        if version and version in _MODULE_VERSIONS.get(key, {}):
            return _MODULE_VERSIONS[key][version]
        return _MODULES[key]
    raise UnknownBackendError(f"unknown backend {key!r}; this build has {', '.join(available())}")


# NOTE: there is deliberately no supports_version_pin() here. Capability
# questions -- that one included -- are answered by the backend itself:
# Backend.capabilities.supports_version_pin (the engine fact) and
# Backend.version_pin_available(driver) (the deployment fact). Operator ruling,
# 2026-09-01: "can you pick a version" is a fact about the engine. Adding a
# helper here would be a second way to ask one question.
