"""Engine logs and prompt text, under the memory-only Lens policy.

Under memory-only (``LMW_LENS_POLICY=holder-memory:<s>``, :mod:`app.lens.text_policy`) no
prompt text may reach disk, and an engine's log is on disk. So the built-in engines start
with request logging off, and a model setting that turns it back on is refused: at save
(``ModelSpec``), at load (the load route and ``LmwSupervisor.load``) and in the argv
builders. ``lmw`` refuses the same flags at spawn (lmw/src/engine/prompt_logging.rs), for
every driver and launch path. Under ``stored`` nothing here applies.

The flag matcher follows each engine's parser. vLLM's keeps argparse's ``allow_abbrev``, so a
prefix of a refused flag counts from ``--`` and three characters (``MIN_PREFIX``, lmw's
``default_min_prefix``): ``--enable-log-req`` is ``--enable-log-requests``. It also rewrites
``_`` to ``-`` and reads a dotted key (``--flag.x=y``) as the flag. llama.cpp's parser does not
abbreviate, so its flags match whole (``_`` is rewritten there too). A prefix that the engine
would find ambiguous is refused as well: that only over-refuses a token the engine rejects.

The llama.cpp lists were verified at b12644 (the pinned build, ``common/arg.cpp``):
``--verbose-prompt`` is not a llama-server option there (completion, CLI, embedding and
retrieval only), so the server refuses it itself; ``--log-file`` copies the log at the chosen
verbosity, which the verbosity rules already bound; and its log settings read from the
environment are all ``LLAMA_ARG_LOG_*`` (there is no ``LLAMA_LOG_VERBOSITY`` or
``LLAMA_LOG_FILE``).
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

#: vLLM turned request logging from opt-out (--disable-log-requests) to opt-in (--enable-log-requests) here.
VLLM_OPT_IN_FROM = (0, 10, 1)
ENGINE_LOGGING_REFUSED = (
    "{what} is not allowed in this edition: it makes the engine write prompt text to its log; "
    "remove it from the model's {field}"
)
#: Why a vLLM row may not load under memory-only when its vLLM version is not known; the
#: caller picks the text from what is missing (``vllm.args.vllm_version_refusal``). A custom
#: image (``engine_image``) with no ``engine_vllm_version``:
VLLM_VERSION_REQUIRED = (
    "this edition keeps prompt text out of engine logs, which needs the model's vLLM version; "
    "set engine_vllm_version for this custom image"
)
#: The docker engine driver's default image (``VLLM_ENGINE_IMAGE``), whose tag names no version.
#: A bare ``engine_vllm_version`` (a bundled install) does not change the image docker runs, so
#: the version comes with an engine channel, or from the image's tag.
VLLM_VERSION_REQUIRED_DOCKER = (
    "this edition keeps prompt text out of engine logs, which needs the engine's vLLM version: "
    "the docker engine driver runs VLLM_ENGINE_IMAGE, whose tag names none; set engine_channel "
    "and engine_vllm_version on the model, or use an image tag that names the version (such as "
    "v0.32.0)"
)
#: Any other unknown version: a pin that names no version, or an unreadable baked vLLM.
VLLM_VERSION_UNKNOWN = (
    "this edition keeps prompt text out of engine logs, which needs the model's vLLM version, "
    "and it is not known; set engine_vllm_version to the vLLM version the engine runs (such as "
    "0.32.0)"
)
#: A bundled vLLM install (a bare ``engine_vllm_version`` under the local driver) whose own
#: ``serve --help`` did not say which flag keeps request logging off (``vllm.engine_probe``):
#: ``{cause}`` names what the probe saw.
VLLM_LOGGING_UNPROBED = (
    "this edition keeps prompt text out of engine logs, which needs to know how the engine "
    "turns request logging off, and it is not known: could not determine whether this engine "
    "logs requests ({cause}); check that the bundled engine runs on this box"
)
#: For a vLLM flag that loads settings from a file or a JSON object, which cannot be checked.
SETTINGS_FILE_REFUSED = (
    "{what} is not allowed in this edition: settings given this way cannot be checked for "
    "prompt logging; pass each one as its own flag in the model's {field} instead"
)

#: The shortest abbreviation of a vLLM flag that counts as it: "--" and three characters.
MIN_PREFIX = 5

#: vLLM flags refused with any value, each with its refusal text. ``--enable-log-requests`` and
#: ``--enable-log-outputs`` log prompts and outputs; ``--log-config-file`` is the command-line
#: twin of ``VLLM_LOGGING_CONFIG_PATH`` (v0.10.x ``FrontendArgs``, v0.32.0's deprecated
#: ``LoggingConfig`` override); ``--config`` (a YAML of any flags) and ``--logging-config``
#: (v0.32.0: a JSON ``LoggingConfig``, or dotted ``--logging-config.log_level``) carry
#: settings that cannot be checked here.
VLLM_FLAGS: dict[str, str] = {
    "--enable-log-requests": ENGINE_LOGGING_REFUSED,
    "--enable-log-outputs": ENGINE_LOGGING_REFUSED,
    "--log-config-file": ENGINE_LOGGING_REFUSED,
    "--config": SETTINGS_FILE_REFUSED,
    "--logging-config": SETTINGS_FILE_REFUSED,
}
#: vLLM flags refused unless their value is a quiet level (v0.32.0 ``--log-level``, the
#: command-line twin of ``VLLM_LOGGING_LEVEL``).
VLLM_LEVEL_FLAGS: tuple[str, ...] = ("--log-level",)
#: llama.cpp flags that log every message (prompts included) or write prompts to files.
LLAMACPP_FLAGS: frozenset[str] = frozenset(
    {"-v", "--verbose", "--log-verbose", "--log-prompts-dir"}
)
#: llama.cpp's verbosity threshold flags; a value above ``LLAMACPP_MAX_VERBOSITY`` (INFO), or
#: one that is not an integer, is refused.
LLAMACPP_VERBOSITY_FLAGS: frozenset[str] = frozenset({"-lv", "--verbosity", "--log-verbosity"})
LLAMACPP_MAX_VERBOSITY = 3
#: llama.cpp's environment twins of its log flags (``LLAMA_ARG_LOG_VERBOSITY``,
#: ``LLAMA_ARG_LOG_FILE``, ...): refused with any value. The llama.cpp env allowlist
#: (``GGML_`` only) already drops them from the engine's environment.
LLAMACPP_ENV_PREFIX = "LLAMA_ARG_LOG_"

#: ``VLLM_LOGGING_LEVEL`` values that log no prompt text; any other value (DEBUG, TRACE,
#: NOTSET, a number below 20, or a name vLLM would not know) is refused.
_VLLM_QUIET_LEVELS: frozenset[str] = frozenset(
    {"INFO", "WARNING", "WARN", "ERROR", "CRITICAL", "FATAL"}
)
_VLLM_MIN_LEVEL = 20
#: ``VLLM_DEBUG_LOG_API_SERVER_RESPONSE`` values that leave it off.
_FALSY: frozenset[str] = frozenset({"", "0", "false", "no", "off"})
#: vLLM keys refused with any value.
_VLLM_ENV_ANY: frozenset[str] = frozenset({"VLLM_LOGGING_CONFIG_PATH", "VLLM_DEBUG_DUMP_PATH"})

_INT = re.compile(r"-?[0-9]+", re.ASCII)


class PromptLoggingRefused(ValueError):
    """A launch refused because the engine would log prompt text (memory-only only)."""


def memory_only() -> bool:
    """Whether the app runs under the memory-only Lens policy (``LMW_LENS_POLICY``)."""
    from app.lens import text_policy

    return text_policy.from_env().memory_only


def vllm_quiet_args(version: tuple[int, ...] | None, why: str = VLLM_VERSION_REQUIRED) -> list[str]:
    """The flags that keep a vLLM of ``version`` from logging requests.

    Raises ``PromptLoggingRefused(why)`` for an unknown version: the right flag depends on it
    (``--disable-log-requests`` is unknown to some releases after the switch). ``why`` names
    what is missing (``vllm.args.vllm_version_refusal``).
    """
    if version is None:
        raise PromptLoggingRefused(why)
    return ["--disable-log-requests"] if tuple(version) < VLLM_OPT_IN_FROM else []


def _vllm_name(tok: str) -> str | None:
    name = tok.partition("=")[0]
    if not name.startswith("--"):
        return None
    return name.partition(".")[0].replace("_", "-")


def _reaches(name: str | None, full: str) -> bool:
    """Whether the normalised long ``name`` is ``full`` or an abbreviation of it."""
    return name is not None and len(name) >= MIN_PREFIX and full.startswith(name)


def _level_refused(value: str | None) -> bool:
    """Whether a logging level (``VLLM_LOGGING_LEVEL``, ``--log-level``) logs below INFO, or
    is not one vLLM would know. A missing value counts as refused."""
    if value is None:
        return True
    v = value.strip()
    if _INT.fullmatch(v):
        return int(v) < _VLLM_MIN_LEVEL
    return v.upper() not in _VLLM_QUIET_LEVELS


def _value_of(args: list[str], i: int) -> str | None:
    """The value of the option at ``args[i]``: after its ``=``, else the next token."""
    tok = args[i]
    if "=" in tok:
        return tok.partition("=")[2]
    return args[i + 1] if i + 1 < len(args) else None


def _vllm_arg_refusal(args: list[str]) -> str | None:
    """The refusal for the first refused vLLM token, else None."""
    for i, tok in enumerate(args):
        name = _vllm_name(tok)
        for full, text in VLLM_FLAGS.items():
            if _reaches(name, full):
                return text.format(what=tok, field="extra_args")
        if any(_reaches(name, full) for full in VLLM_LEVEL_FLAGS) and _level_refused(
            _value_of(args, i)
        ):
            return ENGINE_LOGGING_REFUSED.format(what=tok, field="extra_args")
    return None


def _llamacpp_name(tok: str) -> str:
    name = tok.partition("=")[0]
    return name.replace("_", "-") if name.startswith("--") else name


def _verbosity_refused(value: str | None) -> bool:
    return value is None or _INT.fullmatch(value) is None or int(value) > LLAMACPP_MAX_VERBOSITY


def _llamacpp_arg_refused(args: list[str]) -> str | None:
    for i, tok in enumerate(args):
        name = _llamacpp_name(tok)
        if name in LLAMACPP_FLAGS:
            return tok
        if name in LLAMACPP_VERBOSITY_FLAGS and _verbosity_refused(_value_of(args, i)):
            return tok
    return None


def vllm_env_refused(key: str, value: str) -> bool:
    """Whether the vLLM environment entry ``key=value`` makes the engine log prompt text.
    Keys match case-insensitively, values as vLLM reads them (case-insensitive)."""
    k = key.upper()
    v = str(value).strip()
    if k == "VLLM_LOGGING_LEVEL":
        return _level_refused(v)
    if k == "VLLM_DEBUG_LOG_API_SERVER_RESPONSE":
        return v.lower() not in _FALSY
    return k in _VLLM_ENV_ANY


def prompt_logging_refusal(
    backend: str, extra_args: Sequence[str], extra_env: Mapping[str, str]
) -> str | None:
    """Why these settings may not run under memory-only: ``ENGINE_LOGGING_REFUSED`` (or, for
    a vLLM settings file, ``SETTINGS_FILE_REFUSED``) naming the first refused ``extra_args``
    token (as written), else the first refused ``extra_env`` key. None when nothing is
    refused, and for a backend other than ``vllm`` and ``llamacpp``. The cases are shared
    with lmw's check: tests/fixtures/prompt_logging/cases.json."""
    args = [str(a) for a in extra_args]
    if backend == "vllm":
        why = _vllm_arg_refusal(args)
        if why is not None:
            return why
        for key, value in extra_env.items():
            if vllm_env_refused(str(key), str(value)):
                return ENGINE_LOGGING_REFUSED.format(what=key, field="extra_env")
        return None
    if backend == "llamacpp":
        tok = _llamacpp_arg_refused(args)
        if tok is not None:
            return ENGINE_LOGGING_REFUSED.format(what=tok, field="extra_args")
        for key in extra_env:
            if str(key).upper().startswith(LLAMACPP_ENV_PREFIX):
                return ENGINE_LOGGING_REFUSED.format(what=key, field="extra_env")
    return None


def _backend(model: Any) -> str:
    from app.runtime.backends import registry

    return getattr(model, "backend", None) or registry.DEFAULT_BACKEND


def builder_check(model: Any, backend: str) -> None:
    """For an argv builder: under memory-only, raise ``PromptLoggingRefused`` with the
    refusal for this row's ``extra_args``/``extra_env``. Nothing under ``stored``."""
    if not memory_only():
        return
    why = prompt_logging_refusal(
        backend,
        list(getattr(model, "extra_args", None) or []),
        dict(getattr(model, "extra_env", None) or {}),
    )
    if why is not None:
        raise PromptLoggingRefused(why)


async def load_refusal_async(model: Any, driver: str) -> str | None:
    """``load_refusal`` off the event loop: for a bundled vLLM install it may run the install's
    ``serve --help`` once (``vllm.engine_probe``), which takes up to ``PROBE_TIMEOUT_S``."""
    import asyncio

    return await asyncio.to_thread(load_refusal, model, driver)


def load_refusal(model: Any, driver: str) -> str | None:
    """Under memory-only: why this row may not load, else None (always None under
    ``stored``). A refused ``extra_args``/``extra_env`` entry, or a vLLM row whose version
    is not known under the engine ``driver`` (``settings.engine_driver``): a custom image
    with no ``engine_vllm_version``, the docker driver's default image with a tag that names
    no version, or a pin that names none; for a bundled install under the local driver, one
    whose own ``serve --help`` does not say how to keep logging off (``vllm.engine_probe``:
    this may run it, so async callers use ``load_refusal_async``)."""
    if not memory_only():
        return None
    backend = _backend(model)
    why = prompt_logging_refusal(
        backend,
        list(getattr(model, "extra_args", None) or []),
        dict(getattr(model, "extra_env", None) or {}),
    )
    if why is None and backend == "vllm":
        from app.runtime.backends.vllm.args import vllm_logging_quiet_args

        try:
            vllm_logging_quiet_args(model, driver)
        except PromptLoggingRefused as exc:
            why = str(exc)
    return why
