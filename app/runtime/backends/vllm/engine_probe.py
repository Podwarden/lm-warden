"""Whether a bundled vLLM install logs requests by default, read from its own CLI.

Under memory-only the vLLM argv must keep request logging off, and the flag for that depends on
the release: before 0.10.1 logging is on unless ``--disable-log-requests`` is given; from 0.10.1
it is off unless ``--enable-log-requests`` is given, and later releases may reject the old flag.
A bundled pin (``engines.bundled_pin``) names an install, not a release: lmwarden.com's
``qwen4`` is a vLLM main build whose own version (``0.1.dev26393+g...``) says nothing about its
flags. So for a bundled install the decision is the install's real CLI surface:
``<bin> serve --help`` (then ``serve --help=all``, since recent vLLM lists only its argument
groups under plain ``--help``):

- ``--enable-log-requests`` listed: logging is off by default, add nothing;
- only ``--disable-log-requests`` listed: add it;
- neither, a non-zero exit, or no answer within ``PROBE_TIMEOUT_S``: unknown (the caller refuses).

The probe imports vLLM, which is slow, so it is bounded and must run off the event loop (the
async load paths call ``prompt_logging.load_refusal_async``). Its answer is cached in this
process, keyed by the binary's path and mtime: a bundled install is part of the image or the
box's rootfs and changes only with a redeploy, which restarts the process or touches the
binary, so a per-process cache costs one probe per install per start and cannot go stale on
disk, unlike a JSON file under the data dir (no engines cache lives there to share). Only a
definite answer is cached; a failure or timeout is tried again at the next load.
"""

from __future__ import annotations

import os
import re
import signal
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path

#: Upper bound on one probe (both ``--help`` runs): importing vLLM can take a minute.
PROBE_TIMEOUT_S = 120.0

ENABLE_FLAG = "--enable-log-requests"
DISABLE_FLAG = "--disable-log-requests"
#: A flag as a whole token (``--no-enable-log-requests`` is not ``--enable-log-requests``).
_FLAG_RE = {
    flag: re.compile(r"(?<![\w-])" + re.escape(flag) + r"(?![\w-])")
    for flag in (ENABLE_FLAG, DISABLE_FLAG)
}
#: The environment the probe runs with: enough to start the install, none of the app's secrets.
_ENV_KEYS = ("PATH", "HOME", "LANG", "LC_ALL", "TMPDIR")


@dataclass(frozen=True)
class LoggingFlag:
    """The probe's answer: ``quiet_args`` keep request logging off, or None when unknown, with
    ``cause`` saying why."""

    quiet_args: tuple[str, ...] | None
    cause: str = ""


_cache: dict[tuple[str, int], LoggingFlag] = {}
_locks: dict[tuple[str, int], threading.Lock] = {}
_guard = threading.Lock()


def clear_cache() -> None:
    with _guard:
        _cache.clear()
        _locks.clear()


def logging_flag(bin_path: Path) -> LoggingFlag:
    """The flags that keep the install at ``bin_path`` from logging requests (cached)."""
    try:
        key = (str(bin_path), bin_path.stat().st_mtime_ns)
    except OSError as exc:
        return LoggingFlag(None, f"cannot read {bin_path}: {exc.strerror or exc}")
    with _guard:
        hit = _cache.get(key)
        if hit is not None:
            return hit
        lock = _locks.setdefault(key, threading.Lock())
    # One probe per binary at a time: a second load of the same pin waits for the first.
    with lock:
        with _guard:
            hit = _cache.get(key)
        if hit is not None:
            return hit
        result = _probe(bin_path)
        if result.quiet_args is not None:
            with _guard:
                _cache[key] = result
        return result


def _decide(text: str) -> tuple[str, ...] | None:
    if _FLAG_RE[ENABLE_FLAG].search(text):
        return ()
    if _FLAG_RE[DISABLE_FLAG].search(text):
        return (DISABLE_FLAG,)
    return None


def _probe(bin_path: Path) -> LoggingFlag:
    deadline = time.monotonic() + PROBE_TIMEOUT_S
    env = {k: os.environ[k] for k in _ENV_KEYS if k in os.environ}
    cause = ""
    for help_arg in ("--help", "--help=all"):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return LoggingFlag(None, f"`{bin_path} serve --help` timed out")
        argv = [str(bin_path), "serve", help_arg]
        rc, out, why = _run(argv, env, remaining)
        if why:
            return LoggingFlag(None, f"`{' '.join(argv)}` {why}")
        if rc != 0:
            cause = cause or f"`{' '.join(argv)}` exited {rc}"
            continue
        found = _decide(out)
        if found is not None:
            return LoggingFlag(found)
        cause = cause or (f"`{' '.join(argv)}` lists neither {ENABLE_FLAG} nor {DISABLE_FLAG}")
    return LoggingFlag(None, cause)


def _run(argv: list[str], env: dict[str, str], timeout: float) -> tuple[int, str, str]:
    """(exit status, output, failure). The child gets its own process group, so a timeout
    kills a wrapper's children too (a shim that runs the engine in a chroot)."""
    try:
        proc = subprocess.Popen(  # noqa: S603 - argv is the bundled install's own binary
            argv,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=True,
        )
    except OSError as exc:
        return -1, "", f"could not start: {exc.strerror or exc}"
    try:
        out, _ = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except OSError:
            proc.kill()
        proc.communicate()
        return -1, "", f"timed out after {PROBE_TIMEOUT_S:g} s"
    return proc.returncode, out.decode("utf-8", "replace"), ""
