"""The data-plane golden cases: discovery, loading, comparing and writing.

A case is a directory under ``tests/fixtures/dataplane/<name>/`` (``_``-prefixed directories, such
as ``_tokenizer/``, are not cases). Its inputs are ``request.json`` (what the client sends, see
``load_case``) and ``engine.jsonl`` (what the fake engine answers, tests/fakes/fake_vllm.py's
script grammar). Every other file in it is recorded by ``generate.py`` from today's Python and
compared byte for byte by the contract tests: the normaliser (``normalise.py``) decides the bytes.

``request.json``::

    {"server": "main" | "tuned",          # which data-plane fixture serves it (default main)
     "key": {...},                        # TokenCreate / TokenUpdate fields for the case's fresh key
     "lens": false,                       # whether lens.jsonl is recorded (the key gets
                                          # prompt_lens=true; a keep_captures key also
                                          # records kept.json and kept_admin.json)
     "lens_sections": false,              # a lens case: also sections.json
     "models": [],                        # extra models the case needs loaded
                                          # (harness.EXTRA_MODELS names)
     "steps": [{"method": "POST", "path": "/v1/chat/completions",
                "auth": "bearer" | "x-api-key",  # where the key goes (default bearer)
                "headers": {...},         # on top of the key's credential
                "body": {...} | "body_raw": "...",
                "stream_read": "all" | "disconnect_after_bytes:<n>"}]}
"""

from __future__ import annotations

import difflib
import json
from collections.abc import Collection
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[3]
DATAPLANE = REPO / "tests" / "fixtures" / "dataplane"
#: A case's inputs: never written by ``write``, never compared.
INPUTS = ("request.json", "engine.jsonl")
SERVERS = ("main", "tuned")
REGENERATE_HINT = "make dataplane-goldens GEN_ARGS='--case {name}'"


@dataclass(frozen=True)
class CaseSpec:
    name: str
    server: str
    key: dict[str, Any]
    lens: bool
    steps: list[dict[str, Any]]
    #: engine.jsonl's text ("" when the case has none: nothing reaches an engine).
    script: str
    #: Extra models (served names) the case needs loaded beside ``contract-v1``.
    models: tuple[str, ...] = ()
    #: A ``lens`` case that also records the key holder's sections (``sections.json``).
    lens_sections: bool = False


def _first_text(v: Any) -> str | None:
    """The first text of a prompt value: a string, or the first block or item that has one."""
    if isinstance(v, str):
        return v
    if isinstance(v, list):
        for item in v:
            t = _first_text(item)
            if t is not None:
                return t
        return None
    if isinstance(v, dict):
        for k in ("text", "content"):
            if k in v:
                return _first_text(v[k])
    return None


def first_prompt_text(body: Any) -> str | None:
    """A step body's first prompt string: its ``system``, else its first message, else its
    ``input``, else its ``prompt``. None when the body carries none (no body, a raw body)."""
    if not isinstance(body, dict):
        return None
    for k in ("system", "messages", "input", "prompt"):
        if k in body:
            return _first_text(body[k])
    return None


def load_case(name: str) -> CaseSpec:
    d = DATAPLANE / name
    req = json.loads((d / "request.json").read_text(encoding="utf-8"))
    server = req.get("server", "main")
    if server not in SERVERS:
        raise ValueError(f"{name}: server must be one of {SERVERS}, not {server!r}")
    steps = req.get("steps")
    if not isinstance(steps, list) or not steps:
        raise ValueError(f"{name}: request.json needs a non-empty steps list")
    if req.get("lens_sections") and not req.get("lens"):
        raise ValueError(f"{name}: lens_sections needs lens")
    for n, step in enumerate(steps, 1):
        # Every prompt starts with the case's own text, so no two cases share a prefix: one
        # case's KV-reuse counts (reusable_tokens) never depend on which case ran before it.
        first = first_prompt_text(step.get("body"))
        if first is not None and f"case {name}:" not in first:
            raise ValueError(
                f"{name}: step {n}'s first prompt text must contain 'case {name}:', not {first!r}"
            )
    script_path = d / "engine.jsonl"
    script = script_path.read_text(encoding="utf-8") if script_path.exists() else ""
    models = req.get("models", [])
    if not isinstance(models, list) or not all(isinstance(m, str) for m in models):
        raise ValueError(f"{name}: models must be a list of served names")
    return CaseSpec(
        name=name,
        server=server,
        key=dict(req.get("key", {})),
        lens=bool(req.get("lens", False)),
        steps=steps,
        script=script,
        models=tuple(models),
        lens_sections=bool(req.get("lens_sections", False)),
    )


def case_names(prefix: str = "") -> list[str]:
    """Every case directory whose name starts with ``prefix``, sorted."""
    if not DATAPLANE.is_dir():
        return []
    return sorted(
        d.name
        for d in DATAPLANE.iterdir()
        if d.is_dir()
        and not d.name.startswith("_")
        and d.name.startswith(prefix)
        and (d / "request.json").exists()
    )


def recorded_names(name: str) -> list[str]:
    """The recorded files on disk for case ``name`` (not its inputs), sorted."""
    d = DATAPLANE / name
    return sorted(p.name for p in d.iterdir() if p.is_file() and p.name not in INPUTS)


def _lines(data: bytes) -> list[str]:
    # backslashreplace keeps a non-UTF-8 byte visible (and distinct) in the diff.
    return data.decode("utf-8", errors="backslashreplace").splitlines(keepends=True)


def compare(name: str, files: dict[str, bytes], only: Collection[str] | None = None) -> list[str]:
    """Unified diffs between ``files`` and the case's goldens; ``[]`` when equal.

    A file the recording produced with no golden is "golden missing", and a golden the
    recording no longer produces is "golden extra". ``only``: compare just these file names
    (a test that owns some of a case's files)."""
    d = DATAPLANE / name
    out: list[str] = []
    names = set(files) | set(recorded_names(name))
    if only is not None:
        names &= set(only)
    for fname in sorted(names):
        path = d / fname
        if fname not in files:
            out.append(f"{name}: golden extra: {fname} (the recording no longer produces it)")
            continue
        if not path.exists():
            out.append(f"{name}: golden missing: {fname}")
            continue
        want = path.read_bytes()
        got = files[fname]
        if want == got:
            continue
        diff = "".join(
            difflib.unified_diff(
                _lines(want), _lines(got), f"{name}/{fname} (golden)", f"{name}/{fname} (now)"
            )
        )
        out.append(diff or f"{name}/{fname}: bytes differ ({len(want)} vs {len(got)})")
    if out:
        out.append("regenerate (only for an intended change): " + REGENERATE_HINT.format(name=name))
    return out


def write(name: str, files: dict[str, bytes]) -> None:
    """Writes the recorded files and removes recorded files the recording no longer produces."""
    d = DATAPLANE / name
    for fname in recorded_names(name):
        if fname not in files:
            (d / fname).unlink()
    for fname, data in files.items():
        if fname in INPUTS or "/" in fname:
            raise ValueError(f"{name}: refusing to write {fname!r}")
        (d / fname).write_bytes(data)
