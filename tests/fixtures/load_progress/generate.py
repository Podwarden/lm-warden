#!/usr/bin/env python3
"""Golden vectors for the lmw port of load progress and engine-log diagnosis.

Slice 1, MR4b-1 ported the pure load-progress core (parser, tracker, stall
policy, snapshot, log follower) and the engine-log diagnosis (run tail,
suffixes, the vLLM / llama.cpp / MLX grammars) to Rust. The Rust tests prove
parity by reading the JSON under ``expected/``.

Since the Python load runner was deleted (slice 1, final MR), only the
diagnosis section is still generated here, from the REAL Python modules
(imported, never copied), which stay Python until slice 3:
``expected/diagnose/`` (the grammars, ``fatal_mlx_load_line``, the bounded
tail and the failure suffixes) and ``expected/tail/`` (``tail_since_last_run``,
``is_run_sentinel``). The parse, tracker, policy, snapshot and follow files
(``expected/{parse,tracker,policy,snapshot,follow}/``) were recorded from the
deleted Python and are now fixed inputs: this script neither writes nor checks
them, and a behaviour change there edits the fixture and the Rust code together.

The expected files are SELF-CONTAINED: each carries its fully expanded inputs
next to the outputs, so a Rust test reads ``expected/`` only. ``cases/`` is the
compact authoring form of the generated dirs (``diagnose.json``, ``tail.json``,
``sentinel_lines.json``; they may use the small text and byte macros documented
in ``_expand_text`` and ``_bytes_of``). The frozen dirs have no authoring form
left.

Deterministic: sorted keys, ``ensure_ascii=False``, UTF-8 mode forced
(``-X utf8``) so a file read by ``_read_engine_log_tail`` decodes the same on
every host.

Usage (from the repo root, in the repo's test environment):

    python tests/fixtures/load_progress/generate.py          # (re)write the generated dirs
    python tests/fixtures/load_progress/generate.py --check  # exit 1 on any diff
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
CASES = HERE / "cases"
EXPECTED = HERE / "expected"
LLAMACPP_FIXTURES = REPO / "tests" / "fixtures" / "llamacpp"

REGENERATE_HINT = "python tests/fixtures/load_progress/generate.py"

# The subdirectories of expected/ this script generates and checks. The others
# are fixed inputs (see the module docstring).
GENERATED_DIRS = ("diagnose", "tail")


# ---------------------------------------------------------------------------
# environment
# ---------------------------------------------------------------------------


def _ensure_utf8_mode() -> None:
    if not sys.flags.utf8_mode:
        os.execv(sys.executable, [sys.executable, "-X", "utf8", *sys.argv])


def _import_app() -> SimpleNamespace:
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    import app.models.routes_api as routes_api
    import app.runtime.backends.llamacpp.diagnostics as llamacpp_diag
    import app.runtime.backends.mlx.diagnostics as mlx_diag
    import app.runtime.backends.registry as registry
    import app.runtime.backends.vllm.diagnostics as vllm_diag
    import app.runtime.engine.run_marker as run_marker

    return SimpleNamespace(
        routes_api=routes_api,
        registry=registry,
        diagnose_engine_log=vllm_diag.diagnose_engine_log,
        diagnose_llamacpp_log=llamacpp_diag.diagnose_llamacpp_log,
        diagnose_mlx_log=mlx_diag.diagnose_mlx_log,
        fatal_mlx_load_line=mlx_diag.fatal_mlx_load_line,
        is_run_sentinel=run_marker.is_run_sentinel,
        tail_since_last_run=run_marker.tail_since_last_run,
    )


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------


# Characters a reviewer cannot see (other spaces, line and paragraph separators, C1 controls,
# format and bidi controls) are written as `\uXXXX` escapes; the rest stays readable UTF-8.
_INVISIBLE = re.compile(
    r"[^\S ]|[\x7f-\x9f]" r"|[\u00a0\u1680\u2000-\u200f\u2028-\u202f\u205f-\u206f\u3000\ufeff]"
)


def _escape_invisible(m: re.Match[str]) -> str:
    c = m.group(0)
    if c in "\n\t":
        return c
    return f"\\u{ord(c):04x}"


def _dump(obj: Any) -> str:
    text = json.dumps(obj, sort_keys=True, ensure_ascii=False, indent=1) + "\n"
    # Only inside strings: json.dumps puts nothing but space and newline between tokens.
    return _INVISIBLE.sub(_escape_invisible, text)


def _load_case(name: str) -> Any:
    return json.loads((CASES / name).read_text(encoding="utf-8"))


def _expand_text(spec: Any) -> str:
    """Text macro: a string; a list of parts (concatenated); or a dict
    ``{"repeat": s, "times": n}`` / ``{"lines": fmt, "from": a, "to": b}``
    (``fmt.format(i=i)`` for ``a <= i < b``) / ``{"file": repo_relative}``
    (bytes decoded UTF-8 with replacement)."""
    if isinstance(spec, str):
        return spec
    if isinstance(spec, list):
        return "".join(_expand_text(p) for p in spec)
    if "repeat" in spec:
        return _expand_text(spec["repeat"]) * spec["times"]
    if "lines" in spec:
        return "".join(spec["lines"].format(i=i) for i in range(spec["from"], spec["to"]))
    if "file" in spec:
        return (REPO / spec["file"]).read_bytes().decode("utf-8", "replace")
    raise ValueError(f"unknown text spec {spec!r}")


def _bytes_of(spec: Any) -> bytes:
    """Byte macro (the ``log_bytes`` of a suffix case): a list of
    ints; a string (its UTF-8); ``{"repeat": spec, "times": n}``; or
    ``{"concat": [spec, ...]}``."""
    if isinstance(spec, str):
        return spec.encode("utf-8")
    if isinstance(spec, list):
        return bytes(spec)
    if "repeat" in spec:
        return _bytes_of(spec["repeat"]) * spec["times"]
    if "concat" in spec:
        return b"".join(_bytes_of(p) for p in spec["concat"])
    raise ValueError(f"unknown bytes spec {spec!r}")


def _diag(d: Any) -> dict[str, Any] | None:
    if d is None:
        return None
    return {"message": d.message, "recommended_max_model_len": d.recommended_max_model_len}


_DIAG_COMBOS = [
    ("vllm", "linux"),
    ("llamacpp", "linux"),
    ("llamacpp", "apple"),
    ("mlx", "apple"),
]


def _diagnose(app: SimpleNamespace, backend: str, profile: str, text: str) -> Any:
    if backend == "vllm":
        return app.diagnose_engine_log(text)
    if backend == "llamacpp":
        return app.diagnose_llamacpp_log(text, profile=profile)
    if backend == "mlx":
        return app.diagnose_mlx_log(text)
    raise ValueError(backend)


def _diagnose_texts() -> list[tuple[str, str, str]]:
    """(name, source, text) for every diagnosis input."""
    from tests.unit.runtime.backends import mlx_load_failure_logs, test_mlx_diagnostics
    from tests.unit.runtime.backends.corpus import LOG_CASES

    texts: list[tuple[str, str, str]] = []
    for name, text in LOG_CASES:
        texts.append(
            (f"vllm_corpus/{name}", "tests/unit/runtime/backends/corpus.py LOG_CASES", text)
        )
    for f in sorted(LLAMACPP_FIXTURES.glob("log_*.txt")):
        texts.append(
            (
                f"llamacpp_fixture/{f.stem}",
                f"tests/fixtures/llamacpp/{f.name}",
                f.read_bytes().decode("utf-8", "replace"),
            )
        )
    for name in sorted(vars(test_mlx_diagnostics)):
        val = getattr(test_mlx_diagnostics, name)
        if name.endswith("_LOG") and isinstance(val, str):
            texts.append(
                (f"mlx_test/{name}", "tests/unit/runtime/backends/test_mlx_diagnostics.py", val)
            )
    for name in sorted(mlx_load_failure_logs.CAPTURED):
        log, _fatal = mlx_load_failure_logs.CAPTURED[name]
        texts.append(
            (f"mlx_captured/{name}", "tests/unit/runtime/backends/mlx_load_failure_logs.py", log)
        )
    for c in _load_case("diagnose.json")["texts"]:
        texts.append((f"extra/{c['name']}", "cases/diagnose.json", _expand_text(c["text"])))
    return texts


def gen_diagnose(app: SimpleNamespace) -> dict[str, Any]:
    from tests.unit.runtime.backends import mlx_load_failure_logs

    extra = _load_case("diagnose.json")
    diag_rows = []
    for name, source, text in _diagnose_texts():
        diag_rows.append(
            {
                "name": name,
                "source": source,
                "text": text,
                "results": [
                    {
                        "backend": b,
                        "profile": prof,
                        "diagnosis": _diag(_diagnose(app, b, prof, text)),
                    }
                    for b, prof in _DIAG_COMBOS
                ],
            }
        )

    fatal_rows = []
    fatal_inputs: list[tuple[str, str]] = []
    for name in sorted(mlx_load_failure_logs.CAPTURED):
        log, fatal = mlx_load_failure_logs.CAPTURED[name]
        fatal_inputs.append((f"captured_fatal/{name}", fatal))
        for i, line in enumerate(log.split("\n")):
            fatal_inputs.append((f"captured_log/{name}/{i}", line))
    for c in extra["fatal_lines"]:
        fatal_inputs.append((f"extra/{c['name']}", _expand_text(c["line"])))
    for name, line in fatal_inputs:
        fatal_rows.append({"name": name, "line": line, "fatal": app.fatal_mlx_load_line(line)})

    bounded_rows = []
    for c in extra["bounded_tail"]:
        tail = _expand_text(c["tail"])
        limit = c.get("limit")
        got = (
            app.routes_api._bounded_log_tail(tail)
            if limit is None
            else app.routes_api._bounded_log_tail(tail, limit)
        )
        bounded_rows.append(
            {
                "name": c["name"],
                "tail": tail,
                "limit": limit if limit is not None else app.routes_api._HEALTH_TIMEOUT_TAIL_CHARS,
                "bounded": got,
            }
        )

    suffix_rows = [_suffix_case(app, c) for c in extra["suffix"]]

    return {
        "diagnose/cases.json": {
            "_about": (
                "diagnose: every text through the four grammar/profile combos the "
                "product runs (vllm: diagnose_engine_log; llamacpp: "
                "diagnose_llamacpp_log(text, profile=...); mlx: diagnose_mlx_log). The "
                "texts are the existing corpus (diagnosis_golden.json's inputs), the "
                "llama.cpp fixture logs, the MLX test logs and captured MLX failures, "
                "plus cases/diagnose.json. fatal_lines: fatal_mlx_load_line(line). "
                "bounded_tail: routes_api._bounded_log_tail(tail, limit). suffix: see "
                "suffix_about."
            ),
            "suffix_about": (
                "Generated by calling the REAL routes_api._read_engine_log_tail, "
                "_diagnose_or, _engine_failure_suffix and _fatal_load_suffix with a "
                "settings stand-in whose logs_dir is a temp dir holding "
                "<model_id>.log = log_bytes (absent when log_bytes is null), and "
                "registry.get patched to backends_for(profile) so the apple-profile "
                "backends are reachable (backend null resolves to the profile's "
                "default). run_tail = _read_engine_log_tail (tail_since_last_run, 200 "
                "lines, file read with read_text(errors='replace')), diagnosis = the "
                "message _diagnose_or found (null when none), bounded_tail = "
                "_bounded_log_tail(run_tail). engine_failure_suffix / fatal_load_suffix "
                "are pure functions of (diagnosis, run_tail)."
            ),
            "diagnose": diag_rows,
            "fatal_lines": fatal_rows,
            "bounded_tail": bounded_rows,
            "suffix": suffix_rows,
        }
    }


def _suffix_case(app: SimpleNamespace, c: dict[str, Any]) -> dict[str, Any]:
    profile = c.get("profile", "linux")
    backend = c.get("backend")
    log_bytes = None if c.get("log") is None else _expand_text(c["log"]).encode("utf-8")
    if c.get("log_bytes") is not None:
        log_bytes = _bytes_of(c["log_bytes"])
    backends = app.registry.backends_for(profile)
    default = app.registry.default_for(profile)

    def fake_get(name: str | None):
        return backends[name or default]

    model_id = "golden-model"
    with tempfile.TemporaryDirectory() as d:
        settings = SimpleNamespace(logs_dir=Path(d))
        if log_bytes is not None:
            (Path(d) / f"{model_id}.log").write_bytes(log_bytes)
        with mock.patch.object(app.registry, "get", fake_get):
            unset = app.routes_api._ENGINE_DIAGNOSIS_UNSET
            run_tail = app.routes_api._read_engine_log_tail(settings, model_id)
            diagnosed = app.routes_api._diagnose_or(settings, model_id, unset, backend_name=backend)
            efs = app.routes_api._engine_failure_suffix(settings, model_id, backend)
            fls = app.routes_api._fatal_load_suffix(settings, model_id, backend)
    return {
        "name": c["name"],
        "backend": backend,
        "resolved_backend": backend or default,
        "profile": profile,
        "log_bytes": None if log_bytes is None else list(log_bytes),
        "run_tail": run_tail,
        "diagnosis": None if diagnosed is unset else diagnosed,
        "bounded_tail": app.routes_api._bounded_log_tail(run_tail),
        "engine_failure_suffix": efs,
        "fatal_load_suffix": fls,
    }


def gen_tail(app: SimpleNamespace) -> dict[str, Any]:
    rows = []
    for c in _load_case("tail.json"):
        text = _expand_text(c["text"])
        rows.append(
            {
                "name": c["name"],
                "text": text,
                "max_lines": c["max_lines"],
                "tail": app.tail_since_last_run(text, max_lines=c["max_lines"]),
            }
        )
    sentinel_rows = [
        {"line": line, "is_sentinel": app.is_run_sentinel(line)}
        for line in (_expand_text(x) for x in _load_case("sentinel_lines.json"))
    ]
    return {
        "tail/cases.json": {
            "_about": (
                "tail_since_last_run(text, max_lines=max_lines). Note Python's "
                "str.splitlines (splits on \\n, \\r, \\r\\n, \\v, \\f, \\x1c, \\x1d, "
                "\\x1e, \\x85, \\u2028, \\u2029) and that lines[-0:] is the whole list. "
                "sentinel_lines: is_run_sentinel(line)."
            ),
            "cases": rows,
            "sentinel_lines": sentinel_rows,
        }
    }


GENERATORS = [
    gen_diagnose,
    gen_tail,
]


def build_all() -> dict[str, str]:
    app = _import_app()
    files: dict[str, str] = {}
    for gen in GENERATORS:
        for rel, obj in gen(app).items():
            if rel in files:
                raise RuntimeError(f"duplicate output {rel}")
            files[rel] = _dump(obj)
    return files


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--check", action="store_true", help="compare, do not write; exit 1 on a diff")
    args = ap.parse_args(argv)
    _ensure_utf8_mode()
    os.chdir(REPO)
    files = build_all()
    on_disk = {
        str(p.relative_to(EXPECTED)): p
        for d in GENERATED_DIRS
        if (EXPECTED / d).exists()
        for p in (EXPECTED / d).rglob("*.json")
    }

    if args.check:
        problems = []
        for rel, content in sorted(files.items()):
            p = on_disk.get(rel)
            if p is None:
                problems.append(f"missing: expected/{rel}")
            elif p.read_text(encoding="utf-8") != content:
                problems.append(f"differs: expected/{rel}")
        for rel in sorted(set(on_disk) - set(files)):
            problems.append(f"stale (no longer generated): expected/{rel}")
        if problems:
            print("load-progress golden vectors are out of date:", file=sys.stderr)
            for line in problems:
                print(f"  {line}", file=sys.stderr)
            print(
                f"Regenerate from the repo root with `{REGENERATE_HINT}` (in the repo's "
                "test image) and review the diff: a change there is a behaviour change "
                "the Rust port must follow.",
                file=sys.stderr,
            )
            return 1
        print(f"ok: {len(files)} golden files match")
        return 0

    for rel in sorted(set(on_disk) - set(files)):
        on_disk[rel].unlink()
    for rel, content in sorted(files.items()):
        p = EXPECTED / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    sizes = {rel: len(c.encode("utf-8")) for rel, c in files.items()}
    for rel in sorted(sizes):
        print(f"wrote expected/{rel} ({sizes[rel]} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
