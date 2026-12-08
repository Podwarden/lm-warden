#!/usr/bin/env python3
"""Golden vectors for the lmw port of load progress and engine-log diagnosis.

Slice 1, MR4b-1 ports the pure load-progress core (parser, tracker, stall
policy, snapshot, log follower) and the engine-log diagnosis (run tail,
suffixes, the vLLM / llama.cpp / MLX grammars) to Rust. The Rust tests prove
parity by reading the JSON this script writes under ``expected/``. Every
output here comes from the REAL Python modules (imported, never copied); the
inputs are the five engine logs in ``tests/fixtures/engine_logs/``, the
existing diagnosis corpus, and the hand-written cases in ``cases/``.

The expected files are SELF-CONTAINED: each carries its fully expanded inputs
next to the outputs, so a Rust test reads ``expected/`` only. ``cases/`` is the
compact authoring form (it may use the small text/ops macros documented in
``_expand_text`` and ``_expand_ops``). The follower cases are the one
exception: their byte specs stay in macro form (see ``_bytes_of``) because the
4 MiB cap case would not fit otherwise.

Deterministic: fixed monotonic and wall clocks (no wall-clock reads), sorted
keys, ``ensure_ascii=False``, UTF-8 mode forced (``-X utf8``) so a file read by
``_read_engine_log_tail`` decodes the same on every host.

Usage (from the repo root, in the repo's test environment):

    python tests/fixtures/load_progress/generate.py          # (re)write expected/
    python tests/fixtures/load_progress/generate.py --check  # exit 1 on any diff
"""

from __future__ import annotations

import argparse
import asyncio
import codecs
import hashlib
import json
import os
import re
import sys
import tempfile
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
CASES = HERE / "cases"
EXPECTED = HERE / "expected"
ENGINE_LOGS = REPO / "tests" / "fixtures" / "engine_logs"
LLAMACPP_FIXTURES = REPO / "tests" / "fixtures" / "llamacpp"

REGENERATE_HINT = "python tests/fixtures/load_progress/generate.py"

# parse/<log>.json keeps every line that yields an event plus one in this many
# of the others (the first non-event line, then every Nth), so a file stays far
# under 2 MB. Every line NOT stored yields no event.
PARSE_SAMPLE_EVERY = 50

# A decoded follower read longer than this is stored as a digest, not text.
FOLLOW_TEXT_INLINE_MAX = 2000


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
    import app.models.schemas as schemas
    import app.runtime.backends.llamacpp.diagnostics as llamacpp_diag
    import app.runtime.backends.mlx.diagnostics as mlx_diag
    import app.runtime.backends.registry as registry
    import app.runtime.backends.vllm.diagnostics as vllm_diag
    import app.runtime.engine.run_marker as run_marker
    import app.runtime.load_progress.follow as follow_mod
    import app.runtime.load_progress.parse as parse
    import app.runtime.load_progress.policy as policy
    import app.runtime.load_progress.registry as lp_registry
    import app.runtime.load_progress.snapshot as snapshot
    import app.runtime.load_progress.tracker as tracker
    import app.runtime.load_progress.watcher as watcher

    return SimpleNamespace(
        routes_api=routes_api,
        registry=registry,
        follow_mod=follow_mod,
        LoadProgressOut=schemas.LoadProgressOut,
        diagnose_engine_log=vllm_diag.diagnose_engine_log,
        diagnose_llamacpp_log=llamacpp_diag.diagnose_llamacpp_log,
        diagnose_mlx_log=mlx_diag.diagnose_mlx_log,
        fatal_mlx_load_line=mlx_diag.fatal_mlx_load_line,
        is_run_sentinel=run_marker.is_run_sentinel,
        tail_since_last_run=run_marker.tail_since_last_run,
        VLLM_STEPS=parse.VLLM_STEPS,
        Step=parse.Step,
        parse_llamacpp_line=parse.parse_llamacpp_line,
        parse_vllm_line=parse.parse_vllm_line,
        split_log_chunk=parse.split_log_chunk,
        StallPolicy=policy.StallPolicy,
        Verdict=policy.Verdict,
        evaluate=policy.evaluate,
        build_snapshot=snapshot.build_snapshot,
        LoadTracker=tracker.LoadTracker,
        VitalsSample=tracker.VitalsSample,
        watch_load=watcher.watch_load,
        LoadProgressRegistry=lp_registry.LoadProgressRegistry,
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


def _wall(iso: str) -> datetime:
    dt = datetime.fromisoformat(iso)
    if dt.tzinfo is None:
        raise ValueError(f"wall time {iso!r} must carry a zone")
    return dt


def _wall_out(dt: datetime | None) -> dict[str, Any] | None:
    if dt is None:
        return None
    return {"iso": dt.isoformat(), "unix": dt.timestamp()}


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
    """Byte macro (kept unexpanded in expected/ for the follower): a list of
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


def _event(e: Any) -> dict[str, Any]:
    return {
        "replica": e.replica,
        "kind": e.kind,
        "step": e.step.value if e.step is not None else None,
        "count": e.count,
        "total": e.total,
        "text": e.text,
        "dp_size": e.dp_size,
    }


def _parser(app: SimpleNamespace, backend: str):
    # Same rule as the watcher: everything but llama.cpp uses the vLLM grammar.
    return app.parse_llamacpp_line if backend == "llamacpp" else app.parse_vllm_line


# ---------------------------------------------------------------------------
# tracker state, policy and snapshot serialisers
# ---------------------------------------------------------------------------


def _tracker_state(app: SimpleNamespace, t: Any) -> dict[str, Any]:
    tune = t.tune_detail()
    cp = {}
    for s in app.VLLM_STEPS:
        v = t.counter_progress(s)
        cp[s.value] = None if v is None else [v[0], v[1]]
    return {
        "step_durations": {s.value: d for s, d in t.step_durations().items()},
        "counter_progress": cp,
        "tune_detail": None if tune is None else [tune[0], tune[1]],
        "is_done": t.is_done(),
        "dp_size": t.dp_size,
        "last_progress_at": {
            "with_cpu": t.last_progress_at(include_cpu=True),
            "without_cpu": t.last_progress_at(include_cpu=False),
        },
        "steps": {
            s.value: {
                "started_at": t.step_start_at(s),
                "ended_at": t.step_end_at(s),
                "started": t.is_step_started(s),
                "done": t.is_step_done(s),
            }
            for s in app.VLLM_STEPS
        },
        "last_log_at": t.last_log_at,
        "last_log_line": t.last_log_line,
    }


def _verdict(v: Any) -> dict[str, Any] | None:
    if v is None:
        return None
    return {
        "state": v.state,
        "stalled_for_s": v.stalled_for_s,
        "give_up_at_s": v.give_up_at_s,
        "reason": v.reason,
        "hint": v.hint,
        "fatal": v.fatal,
    }


def _raw_snapshot(snap: dict[str, Any]) -> dict[str, Any]:
    """The build_snapshot dict as JSON: datetimes become ``isoformat()``."""

    def conv(x: Any) -> Any:
        if isinstance(x, datetime):
            return x.isoformat()
        if isinstance(x, dict):
            return {k: conv(v) for k, v in x.items()}
        if isinstance(x, list):
            return [conv(v) for v in x]
        return x

    return conv(snap)


def _snapshot_out(app: SimpleNamespace, snap: dict[str, Any]) -> dict[str, Any]:
    model = app.LoadProgressOut.model_validate(snap)
    # What FastAPI sends for a ``response_model=LoadProgressOut`` route:
    # TypeAdapter.dump_python(mode="json") then starlette's JSONResponse.render.
    http = json.dumps(
        model.model_dump(mode="json"),
        ensure_ascii=False,
        allow_nan=False,
        indent=None,
        separators=(",", ":"),
    )
    return {
        "raw": _raw_snapshot(snap),
        "wire_pydantic_json": model.model_dump_json(),
        "wire_http": http,
    }


def _new_tracker(app: SimpleNamespace, init: dict[str, Any]) -> Any:
    t = app.LoadTracker(
        model_id=init.get("model_id", "m1"),
        generation=init.get("generation", 1),
        backend=init["backend"],
        started_at=init["started_at"],
        started_wall=_wall(init["started_wall"]),
        dp_size=init.get("dp_size"),
    )
    if "gpu_mem_total_mib" in init:
        t.gpu_mem_total_mib = init["gpu_mem_total_mib"]
    if "gpu_mem_supported" in init:
        t.gpu_mem_supported = init["gpu_mem_supported"]
    return t


def _expand_init(init: dict[str, Any]) -> dict[str, Any]:
    out = {
        "model_id": init.get("model_id", "m1"),
        "generation": init.get("generation", 1),
        "backend": init["backend"],
        "started_at": init["started_at"],
        "started_wall": _wall_out(_wall(init["started_wall"])),
        "dp_size": init.get("dp_size"),
        "gpu_mem_total_mib": init.get("gpu_mem_total_mib"),
        "gpu_mem_supported": init.get("gpu_mem_supported", True),
    }
    return out


def _expand_ops(ops: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Ops macro: ``vitals_series`` expands to N ``vitals`` ops; ``feed`` with
    a text-spec ``line`` is expanded to its string. Everything else is kept."""
    out: list[dict[str, Any]] = []
    for op in ops:
        kind = op["op"]
        if kind == "vitals_series":
            for k in range(op["n"]):
                at = op["start_at"] + k * op["period_s"]
                cpu = None if op.get("cpu_per_s") is None else k * op["period_s"] * op["cpu_per_s"]
                gpu = (
                    None
                    if op.get("gpu_mem_start") is None
                    else op["gpu_mem_start"] + k * op.get("gpu_mem_step", 0)
                )
                rb = None if op.get("read_bytes_step") is None else k * op["read_bytes_step"]
                out.append(
                    {
                        "op": "vitals",
                        "at": at,
                        "cpu_seconds": cpu,
                        "gpu_mem_mib": gpu,
                        "read_bytes": rb,
                    }
                )
        elif kind in ("feed", "feed_chunk"):
            key = "line" if kind == "feed" else "chunk"
            out.append({"op": kind, "now": op["now"], key: _expand_text(op[key])})
        else:
            out.append(dict(op))
    return out


def _apply_ops(app: SimpleNamespace, t: Any, ops: list[dict[str, Any]]) -> None:
    """Replay expanded ops on a tracker.

    - ``feed {now, line}``: ``t.feed(parse(line), now, line)`` (one line).
    - ``feed_chunk {now, chunk}``: the watcher's tick — split the chunk, parse
      every line, then ONE ``t.feed(all_events, now, last_line)``.
    - ``vitals {at, cpu_seconds, gpu_mem_mib, read_bytes}``: ``add_vitals``.
    - ``warmup {now}`` / ``done {now}``: ``mark_warmup_started`` / ``mark_done``.
    The parser is picked from the tracker's backend like the watcher does.
    """
    parse = _parser(app, t.backend)
    for op in ops:
        kind = op["op"]
        if kind == "feed":
            t.feed(parse(op["line"]), op["now"], op["line"])
        elif kind == "feed_chunk":
            events: list[Any] = []
            last = ""
            for line in app.split_log_chunk(op["chunk"]):
                events.extend(parse(line))
                last = line
            t.feed(events, op["now"], last)
        elif kind == "vitals":
            t.add_vitals(
                app.VitalsSample(
                    at=op["at"],
                    cpu_seconds=op["cpu_seconds"],
                    gpu_mem_mib=op["gpu_mem_mib"],
                    read_bytes=op["read_bytes"],
                )
            )
        elif kind == "warmup":
            t.mark_warmup_started(op["now"])
        elif kind == "done":
            t.mark_done(op["now"])
        else:
            raise ValueError(f"unknown op {kind!r}")


def _usual_steps(app: SimpleNamespace, raw: dict[str, float] | None):
    if raw is None:
        return None
    return {app.Step(k): v for k, v in raw.items()}


# ---------------------------------------------------------------------------
# generators — each returns {relative_path: object}
# ---------------------------------------------------------------------------


def _log_files() -> list[Path]:
    return sorted(ENGINE_LOGS.glob("*.log"))


def _backend_of_log(p: Path) -> str:
    return "llamacpp" if p.name.startswith("llamacpp") else "vllm"


def gen_parse(app: SimpleNamespace) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for p in _log_files():
        backend = _backend_of_log(p)
        parse = _parser(app, backend)
        text = p.read_bytes().decode("utf-8", "replace")
        segs = app.split_log_chunk(text)
        lines = []
        others = 0
        for i, seg in enumerate(segs):
            evs = parse(seg)
            if not evs:
                keep = others % PARSE_SAMPLE_EVERY == 0
                others += 1
                if not keep:
                    continue
            lines.append({"index": i, "line": seg, "events": [_event(e) for e in evs]})
        out[f"parse/{p.stem}.json"] = {
            "_about": (
                f"split_log_chunk over the whole of tests/fixtures/engine_logs/{p.name} "
                "(bytes decoded UTF-8 with replacement), each line parsed with the "
                f"{backend} grammar. Stored: every line that yields events, plus one in "
                f"{PARSE_SAMPLE_EVERY} of the others (the 0th, 50th, ... non-event line). "
                "Every line index NOT stored yields no events. line_count is the "
                "length of split_log_chunk's output."
            ),
            "log": p.name,
            "backend": backend,
            "line_count": len(segs),
            "event_line_count": sum(1 for x in lines if x["events"]),
            "lines": lines,
        }

    # Hand-written lines: split + both grammars.
    cases = _load_case("parse_lines.json")
    rows = []
    for c in cases:
        chunk = _expand_text(c["chunk"])
        segs = app.split_log_chunk(chunk)
        rows.append(
            {
                "name": c["name"],
                "chunk": chunk,
                "split": segs,
                "lines": [
                    {
                        "line": s,
                        "vllm": [_event(e) for e in app.parse_vllm_line(s)],
                        "llamacpp": [_event(e) for e in app.parse_llamacpp_line(s)],
                    }
                    for s in segs
                ],
            }
        )
    out["parse/cases.json"] = {
        "_about": (
            "Hand-written chunks: split_log_chunk(chunk) and, for every split "
            "line, parse_vllm_line and parse_llamacpp_line."
        ),
        "cases": rows,
    }
    return out


def gen_tracker(app: SimpleNamespace) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for c in _load_case("tracker.json"):
        out[f"tracker/{Path(c['log']).stem}.json"] = _tracker_case(app, c)
    return out


def _tracker_case(app: SimpleNamespace, c: dict[str, Any]) -> dict[str, Any]:
    p = ENGINE_LOGS / c["log"]
    text = p.read_bytes().decode("utf-8", "replace")
    segs = app.split_log_chunk(text)
    parse = _parser(app, c["backend"])
    init = {
        "model_id": c["model_id"],
        "generation": c["generation"],
        "backend": c["backend"],
        "started_at": c["started_at"],
        "started_wall": c["started_wall"],
        "gpu_mem_total_mib": c.get("gpu_mem_total_mib"),
        "gpu_mem_supported": c.get("gpu_mem_supported", True),
    }
    t = _new_tracker(app, init)
    started_wall = _wall(c["started_wall"])
    policy = app.StallPolicy(**c["policy"])
    usual_steps = _usual_steps(app, c.get("usual_steps"))
    usual_total_s = c.get("usual_total_s")
    line_dt = c["line_dt_s"]
    tick_s = c["tick_s"]

    # The non-line schedule: ticks at k*tick_s (k >= 1, <= end_at), then
    # warmup and done. Ties: tick < warmup < done < line, i.e. an item at
    # time T runs before any line whose time i*line_dt_s >= T.
    items: list[tuple[float, int, int, str]] = []
    k = 1
    while k * tick_s <= c["end_at"]:
        items.append((k * tick_s, 0, k, "tick"))
        k += 1
    if c.get("warmup_at") is not None:
        items.append((c["warmup_at"], 1, 0, "warmup"))
    if c.get("done_at") is not None:
        items.append((c["done_at"], 2, 0, "done"))
    items.sort()

    fed = 0
    checkpoints = []
    schedule = []

    def feed_until(limit_t: float | None) -> None:
        nonlocal fed
        while fed < len(segs) and (limit_t is None or fed * line_dt < limit_t):
            now = fed * line_dt
            seg = segs[fed]
            evs = parse(seg)
            t.feed(evs, now, seg)
            if evs:
                st = _tracker_state(app, t)
                checkpoints.append(
                    {
                        "line_index": fed,
                        "now": now,
                        "step_durations": st["step_durations"],
                        "counter_progress": st["counter_progress"],
                        "tune_detail": st["tune_detail"],
                        "dp_size": st["dp_size"],
                        "last_progress_at": st["last_progress_at"],
                    }
                )
            fed += 1

    vitals = c["vitals"]
    for at, _rank, k, kind in items:
        feed_until(at)
        rec: dict[str, Any] = {"kind": kind, "at": at, "lines_fed_before": fed}
        if kind == "tick":
            sample = None
            if k - 1 < len(vitals):
                v = vitals[k - 1]
                sample = {
                    "at": at,
                    "cpu_seconds": v["cpu_seconds"],
                    "gpu_mem_mib": v["gpu_mem_mib"],
                    "read_bytes": v["read_bytes"],
                }
                t.add_vitals(app.VitalsSample(**sample))
            verdict = app.evaluate(t, at, policy)
            now_wall = started_wall + timedelta(seconds=at)
            snap = app.build_snapshot(t, verdict, at, usual_total_s, usual_steps, now_wall)
            rec.update(
                {
                    "vitals_added": sample,
                    "now_wall": _wall_out(now_wall),
                    "state": _tracker_state(app, t),
                    "verdict": _verdict(verdict),
                    "snapshot": _snapshot_out(app, snap),
                }
            )
        elif kind == "warmup":
            t.mark_warmup_started(at)
            rec["is_done"] = t.is_done()
        else:
            t.mark_done(at)
            rec["is_done"] = t.is_done()
        schedule.append(rec)
    feed_until(None)

    fin = c["final"]
    now_wall = _wall(fin["now_wall"])
    verdict = app.evaluate(t, fin["now"], policy)
    snap = app.build_snapshot(t, verdict, fin["now"], usual_total_s, usual_steps, now_wall)
    return {
        "_about": (
            "Replay of the log with a synthetic clock. lines = split_log_chunk(log "
            "bytes decoded UTF-8 with replacement); line i is fed alone at now = "
            "i * line_dt_s (a float multiply) through the backend's grammar: "
            "tracker.feed(parse(line), now, line). schedule items run in order; each "
            "runs after exactly lines_fed_before lines have been fed. A tick at `at`: "
            "add vitals_added (when not null), verdict = evaluate(tracker, at, policy), "
            "snapshot = build_snapshot(tracker, verdict, at, usual_total_s, "
            "usual_steps, now_wall), then record state. warmup/done call "
            "mark_warmup_started(at) / mark_done(at). After the schedule the remaining "
            "lines are fed, then final: verdict = evaluate(tracker, final.now, policy) "
            "and the snapshot with final.now / final.now_wall. checkpoints hold the "
            "state after every line that yielded events."
        ),
        "log": c["log"],
        "init": _expand_init(init),
        "line_dt_s": line_dt,
        "tick_s": tick_s,
        "line_count": len(segs),
        "policy": c["policy"],
        "usual_total_s": usual_total_s,
        "usual_steps": c.get("usual_steps"),
        "schedule": schedule,
        "checkpoints": checkpoints,
        "final": {
            "now": fin["now"],
            "now_wall": _wall_out(now_wall),
            "state": _tracker_state(app, t),
            "verdict": _verdict(verdict),
            "snapshot": _snapshot_out(app, snap),
        },
    }


def gen_policy(app: SimpleNamespace) -> dict[str, Any]:
    rows = []
    for c in _load_case("policy.json"):
        ops = _expand_ops(c.get("ops", []))
        t = _new_tracker(app, c["init"])
        _apply_ops(app, t, ops)
        v = app.evaluate(t, c["now"], app.StallPolicy(**c["policy"]))
        rows.append(
            {
                "name": c["name"],
                "note": c.get("note"),
                "init": _expand_init(c["init"]),
                "ops": ops,
                "now": c["now"],
                "policy": c["policy"],
                "tracker_state": _tracker_state(app, t),
                "verdict": _verdict(v),
            }
        )
    return {
        "policy/cases.json": {
            "_about": (
                "Hand-written stall-policy cases. Build the tracker from init, replay ops "
                "(feed: one line through the backend grammar; feed_chunk: the watcher's "
                "split + parse + one feed with the last line; vitals; warmup; done), then "
                "verdict = evaluate(tracker, now, StallPolicy(**policy)). tracker_state is "
                "the tracker after the ops (before evaluate, which does not mutate)."
            ),
            "cases": rows,
        }
    }


def gen_snapshot(app: SimpleNamespace) -> dict[str, Any]:
    rows = []
    for c in _load_case("snapshot.json"):
        ops = _expand_ops(c.get("ops", []))
        t = _new_tracker(app, c["init"])
        _apply_ops(app, t, ops)
        vin = c.get("verdict")
        if vin is None:
            verdict = None
        elif "policy" in vin:
            verdict = app.evaluate(t, c["now"], app.StallPolicy(**vin["policy"]))
        else:
            verdict = app.Verdict(**vin["explicit"])
        now_wall = _wall(c["now_wall"])
        snap = app.build_snapshot(
            t,
            verdict,
            c["now"],
            c.get("usual_total_s"),
            _usual_steps(app, c.get("usual_steps")),
            now_wall,
        )
        rows.append(
            {
                "name": c["name"],
                "note": c.get("note"),
                "init": _expand_init(c["init"]),
                "ops": ops,
                "now": c["now"],
                "now_wall": _wall_out(now_wall),
                "usual_total_s": c.get("usual_total_s"),
                "usual_steps": c.get("usual_steps"),
                "verdict_input": vin,
                "verdict": _verdict(verdict),
                "tracker_state": _tracker_state(app, t),
                "snapshot": _snapshot_out(app, snap),
            }
        )
    return {
        "snapshot/cases.json": {
            "_about": (
                "Hand-written snapshot cases. Build the tracker as in policy/cases.json; "
                "verdict_input null -> verdict None; {policy} -> evaluate(tracker, now, "
                "policy); {explicit} -> that Verdict. snapshot.raw is build_snapshot's dict "
                "with datetimes as Python isoformat(); wire_pydantic_json is "
                "LoadProgressOut.model_validate(raw).model_dump_json(); wire_http is the "
                "exact body FastAPI sends (model_dump(mode='json') then json.dumps with "
                "ensure_ascii=False, separators=(',', ':')). layout is null here: the "
                "route overwrites it from the model row."
            ),
            "cases": rows,
        }
    }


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


def _read_expect(text: str) -> dict[str, Any]:
    if len(text) <= FOLLOW_TEXT_INLINE_MAX:
        return {"text": text}
    return {
        "len_chars": len(text),
        "sha256_utf8": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "head": text[:64],
        "tail": text[-64:],
    }


def gen_follow(app: SimpleNamespace) -> dict[str, Any]:
    cases = _load_case("follow.json")

    utf8_rows = []
    for c in cases["utf8"]:
        dec = codecs.getincrementaldecoder("utf-8")(errors="replace")
        chunks = [list(_bytes_of(x)) for x in c["chunks"]]
        decoded = [dec.decode(bytes(ch), final=False) for ch in chunks]
        utf8_rows.append(
            {
                "name": c["name"],
                "chunks": chunks,
                "decoded": decoded,
                "pending_flush": dec.decode(b"", final=True),
            }
        )

    follower_rows = []
    for c in cases["follower"]:
        follower_rows.append(
            {"name": c["name"], "note": c.get("note"), "ops": _run_follower(app, c["ops"])}
        )

    return {
        "follow/cases.json": {
            "_about": (
                "utf8: codecs.getincrementaldecoder('utf-8')(errors='replace'); chunks "
                "(int lists) are decoded in order with final=False, decoded[i] is the "
                "output for chunks[i]; pending_flush is decode(b'', final=True) after "
                "the last chunk (the follower never flushes; informational). follower: "
                "LogFollower scripts on one file path. Ops: write {bytes} (create or "
                "truncate in place, same inode, then write), append {bytes}, rotate "
                "{bytes} (write a new file and rename it over the path: new inode), "
                "delete, new_follower (construct; starts at the current size), read "
                "(read_new; expect is {text} or, past "
                f"{FOLLOW_TEXT_INLINE_MAX} chars, {{len_chars, sha256_utf8, head, "
                "tail}), close. bytes specs are macros: int list | string (UTF-8) | "
                "{repeat: spec, times: n} | {concat: [spec, ...]}. read cap = 4 MiB."
            ),
            "read_cap_bytes": app.follow_mod._READ_CAP,
            "utf8": utf8_rows,
            "follower": follower_rows,
        }
    }


def _run_follower(app: SimpleNamespace, ops: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "engine.log"
        f = None
        for op in ops:
            kind = op["op"]
            rec = dict(op)
            if kind == "write":
                with open(path, "r+b" if path.exists() else "wb") as fp:
                    fp.truncate(0)
                    fp.write(_bytes_of(op["bytes"]))
            elif kind == "append":
                with open(path, "ab") as fp:
                    fp.write(_bytes_of(op["bytes"]))
            elif kind == "rotate":
                tmp = Path(d) / "engine.log.new"
                tmp.write_bytes(_bytes_of(op["bytes"]))
                os.replace(tmp, path)
            elif kind == "delete":
                path.unlink()
            elif kind == "new_follower":
                if f is not None:
                    f.close()
                f = app.follow_mod.LogFollower(path)
            elif kind == "read":
                assert f is not None
                rec["expect"] = _read_expect(f.read_new())
            elif kind == "close":
                assert f is not None
                f.close()
            else:
                raise ValueError(kind)
            out.append(rec)
        if f is not None:
            f.close()
    return out


def _watcher_fatal_verdict(app: SimpleNamespace, t: Any, now: float, chunk: str) -> Any:
    """Run the REAL ``watch_load`` for one tick: a follower stand-in that returns
    ``chunk`` once, a fixed clock, and an ``on_give_up`` that records the verdict.
    The verdict is the one ``watcher.py`` builds for a fatal engine-log line."""

    class _Follower:
        def __init__(self) -> None:
            self.chunks = [chunk]

        def read_new(self) -> str:
            return self.chunks.pop(0) if self.chunks else ""

    got: list[Any] = []

    async def on_give_up(verdict: Any) -> None:
        got.append(verdict)

    async def sample() -> Any:
        raise AssertionError("a fatal line gives up before the vitals are sampled")

    asyncio.run(
        app.watch_load(
            tracker=t,
            follower=_Follower(),
            sample=sample,
            policy=app.StallPolicy(warn_s=300.0, give_up_s=1200.0, max_s=7200.0),
            still_current=lambda: True,
            on_give_up=on_give_up,
            registry=app.LoadProgressRegistry(),
            interval_s=0.0,
            clock=lambda: now,
        )
    )
    if len(got) != 1:
        raise AssertionError(f"expected one fatal give-up, got {got!r}")
    return got[0]


def gen_fatal_verdict(app: SimpleNamespace) -> dict[str, Any]:
    rows = []
    for c in _load_case("fatal_verdict.json"):
        chunk = _expand_text(c["chunk"])
        t = _new_tracker(app, c["init"])
        v = _watcher_fatal_verdict(app, t, c["now"], chunk)
        rows.append(
            {
                "name": c["name"],
                "note": c.get("note"),
                "init": _expand_init(c["init"]),
                "now": c["now"],
                "chunk": chunk,
                "verdict": _verdict(v),
            }
        )
    return {
        "policy/fatal_verdict.json": {
            "_about": (
                "The watcher's fatal give-up (MLX fail-fast), from the REAL watch_load run "
                "for one tick: a follower stand-in returns chunk once, the clock returns now, "
                "and on_give_up records the verdict. The watcher splits chunk "
                "(split_log_chunk) and quotes the first line fatal_mlx_load_line accepts; "
                "verdict is Verdict(state='give_up', stalled_for_s=0.0, give_up_at_s="
                "max(0.0, now - started_at), reason='engine load failed and the engine will "
                "not recover (<fatal>)', hint=None, fatal=True)."
            ),
            "cases": rows,
        }
    }


GENERATORS = [
    gen_parse,
    gen_tracker,
    gen_policy,
    gen_fatal_verdict,
    gen_snapshot,
    gen_diagnose,
    gen_tail,
    gen_follow,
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
    on_disk = (
        {str(p.relative_to(EXPECTED)): p for p in EXPECTED.rglob("*.json")}
        if EXPECTED.exists()
        else {}
    )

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
