"""Which kvsig backend is this test run using?

kvsig has a pure-Python reference implementation and (later) a Rust one that
installs as ``pip install kvsig[native]``. kvsig itself picks the backend: the
native one when present, forced with ``KVSIG_IMPL=python|native``. LM Warden's
tests never choose; they run the same assertions against whatever kvsig
selected and RECORD it, so a ``KVSIG_IMPL=native`` run that silently fell back to
Python fails instead of passing for the wrong reason.

Only kvsig's public surface is read. kvsig 0.1.0 predates the native backend and
exposes no indicator, so it is Python by definition; when kvsig publishes one
(one of the names below), it wins.
"""

from __future__ import annotations

import os

import kvsig

VALID = ("auto", "python", "native")
#: Public attributes a kvsig release may expose its active backend under.
_INDICATORS = ("IMPL", "IMPLEMENTATION", "BACKEND", "__impl__", "impl")


def requested() -> str:
    """``KVSIG_IMPL`` as set for this run: ``auto`` (kvsig decides), ``python`` or ``native``."""
    return (os.environ.get("KVSIG_IMPL") or "auto").strip().lower()


def active() -> str:
    """The backend kvsig is running: ``python`` or ``native``."""
    for name in _INDICATORS:
        v = getattr(kvsig, name, None)
        if callable(v):
            v = v()
        if isinstance(v, str) and v.strip().lower() in ("python", "native"):
            return v.strip().lower()
    return "python"


def describe() -> str:
    return f"kvsig {kvsig.__version__} backend={active()} (KVSIG_IMPL={requested()})"
