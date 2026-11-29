"""Where a llama.cpp model's saved slot states live (the slot disk tier).

The tier is on by default for llama.cpp models (``cache_tier``; no effect on other
backends). A saved state is only valid for the exact weights and arguments that wrote it, so
the state files are deleted every time the engine's argv is built (every load) and when the
model is unloaded. The default directory sits on the model cache volume (local disk), one per
model id: ``<hf cache>/lmw-slot-states/<model id>``. An operator who already passes
``--slot-save-path`` in ``extra_args`` keeps that path (and it is not added twice).

Ownership. Only the default directory belongs to the warden: it is cleared of every ``*.bin``.
An operator's directory (their own ``--slot-save-path``) may hold their own files, so only the
files the ledger wrote (``lmw-<session>-<n>.bin``, see ``app.tiering.ledger``) are ever deleted
there. A relative operator path is resolved by the engine against its own working directory,
which the warden does not know (it differs per engine driver), so such a directory is not
managed at all: the flag is passed through and the tier stays off for that model.

Nothing here runs while argv is built (the effective-argv preview builds it too): the directory
is made, cleared and probed by ``prepare_slot_dir``, called from the backend's launch hook right
before the engine is spawned.

The tier must never fail a load: when the directory cannot be created or written, the engine
starts without ``--slot-save-path`` and the proxy leaves the model alone.
"""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path
from typing import Any

from app.tiering.ledger import is_ours

logger = logging.getLogger(__name__)

FLAG = "--slot-save-path"
#: Subfolder of the KV disk folder (``kv_store_nvme_dir``) that holds session states. The
#: block daemon ignores it (it only reads 64-hex namespace folders), and the two share one
#: disk, so one cap and one free-space floor cover both (see ``app.tiering``).
SUBDIR = "slot-states"
_SAFE = re.compile(r"[^A-Za-z0-9._-]+")


def flag_value(extra_args: list[str]) -> str | None:
    for i, a in enumerate(extra_args):
        if a == FLAG and i + 1 < len(extra_args):
            return extra_args[i + 1]
        if a.startswith(FLAG + "="):
            return a.split("=", 1)[1]
    return None


#: The KV disk folder while one is configured and usable (set by the supervisor at each load).
_disk_root: Path | None = None
#: model id -> the folder its engine was STARTED with (the truth for the proxy: a setting
#: changed after the load does not move a running engine's folder).
_loaded: dict[str, Path | None] = {}  # None: started without the flag


_disk_cap_bytes: int | None = None


def set_disk_root(path: Path | None, cap_bytes: int | None = None) -> None:
    global _disk_root, _disk_cap_bytes
    _disk_root = path
    _disk_cap_bytes = cap_bytes if path is not None else None


def disk_cap_bytes() -> int | None:
    """The operator's cap for the shared KV disk (``kv_store_nvme_cap_gb``), while one is in use."""
    return _disk_cap_bytes


def disk_root() -> Path | None:
    return _disk_root


def usable_disk_root(directory: str, marker_required: bool) -> Path | None:
    """``kv_store_nvme_dir`` when it can hold session states, else None (HF cache fallback)."""
    if not directory:
        return None
    p = Path(directory)
    try:
        if not p.is_dir() or (marker_required and not (p / ".lmw-kv-disk").exists()):
            return None
    except OSError:
        return None
    return p


def under_disk_root(path: Path) -> bool:
    root = _disk_root
    if root is None:
        return False
    try:
        return path.resolve().is_relative_to(root.resolve())
    except OSError:
        return False


def note_loaded(model_id: str, path: Path | None) -> None:
    _loaded[model_id] = path


def tier_on(model: Any) -> bool:
    """On for a llama.cpp row that did not opt out; a model without the field is off."""
    return getattr(model, "cache_tier", "off") in ("on", "auto") and (
        getattr(model, "backend", None) == "llamacpp"
    )


def default_slot_dir(model_id: str) -> Path:
    name = _SAFE.sub("_", str(model_id)) or "model"
    if _disk_root is not None:
        return _disk_root / SUBDIR / name
    root = Path(os.environ.get("VW_HF_CACHE_DIR", "/root/.cache/huggingface"))
    return root / "lmw-slot-states" / name


def operator_path(model: Any) -> str | None:
    """The ``--slot-save-path`` an operator put in ``extra_args``, as written."""
    return flag_value(list(getattr(model, "extra_args", []) or []))


def slot_state_dir(model: Any, *, must_exist: bool = False) -> Path | None:
    """The state directory when the tier is on for ``model`` and the warden may manage it,
    else None.

    ``must_exist``: None as well while the directory is not there (it could not be created at
    load, so the engine runs without ``--slot-save-path``).
    """
    if not tier_on(model):
        return None
    explicit = operator_path(model)
    if explicit:
        path = Path(explicit)
        if not path.is_absolute():
            return None  # the engine's working directory is not ours to guess
    elif must_exist and str(model.id) in _loaded:
        loaded = _loaded[str(model.id)]
        if loaded is None:
            return None  # the engine started without --slot-save-path
        path = loaded
    else:
        path = default_slot_dir(str(model.id))
    if must_exist and not path.is_dir():
        return None
    return path


def is_default_dir(model: Any) -> bool:
    return not operator_path(model)


def clear_states(path: Path, *, everything: bool) -> None:
    """Delete state files in ``path``: every ``*.bin`` in the warden's own directory
    (``everything``), only the files the ledger wrote in an operator's."""
    try:
        for f in path.glob("*.bin"):
            if (everything or is_ours(f.name)) and (f.is_file() or f.is_symlink()):
                f.unlink(missing_ok=True)
    except OSError:
        logger.warning("slot tier: could not clear %s", path)


def clear_default_slot_dir(model_id: str) -> None:
    """Unload: drop the model's states from the default directory. Never raises."""
    try:
        d = _loaded.pop(model_id, None) or default_slot_dir(model_id)
        if d.is_dir():
            clear_states(d, everything=True)
    except Exception:  # noqa: BLE001
        logger.debug("slot tier: unload cleanup failed", exc_info=True)


def prepare_slot_dir(path: Path, *, owned: bool) -> bool:
    """Create ``path``, drop stale state files (all of them when ``owned``, else only the
    warden's) and prove it is writable. False (with a warning) when it is not. Engine start
    path only."""
    try:
        path.mkdir(parents=True, exist_ok=True)
        clear_states(path, everything=owned)
        probe = path / ".lmw-write-probe"
        probe.write_bytes(b"x")
        probe.unlink()
        return True
    except OSError as exc:
        logger.warning(
            "slot tier: %s is not usable (%s); the engine starts without --slot-save-path",
            path,
            exc,
        )
        return False


def prepare_launch(model: Any, argv: list[str]) -> None:
    """Right before the engine is spawned: make, clean and probe the state directory, and take
    the flag the warden added out of ``argv`` when the directory is unusable. Never raises."""
    try:
        if not tier_on(model):
            return
        explicit = operator_path(model)
        if explicit and not Path(explicit).is_absolute():
            logger.warning(
                "slot tier: --slot-save-path %r is relative; the engine resolves it against its own "
                "working directory, so the warden does not manage it (tier off for this model)",
                explicit,
            )
            note_loaded(str(model.id), None)
            return
        d = slot_state_dir(model)
        if d is None:
            note_loaded(str(model.id), None)
            return
        if prepare_slot_dir(d, owned=is_default_dir(model)):
            note_loaded(str(model.id), d)
            return
        # The directory is unusable: the engine runs without the warden's flag. An operator's
        # own flag stays in argv, so the engine still writes there; the tier only uses it if
        # it becomes usable, which the per-request must_exist check sees.
        note_loaded(str(model.id), Path(explicit) if explicit else None)
        if not explicit:
            for i in range(len(argv) - 1):
                if argv[i] == FLAG and argv[i + 1] == str(d):
                    del argv[i : i + 2]
                    break
    except Exception:  # noqa: BLE001 -- the tier never fails a load
        logger.warning("slot tier: launch preparation failed", exc_info=True)
