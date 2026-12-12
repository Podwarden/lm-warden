"""The one normalisation rule set for the data-plane goldens.

A recording (``harness.Recorded``) of one case becomes the case's golden files. Everything that
changes from run to run is replaced by a placeholder; everything else is kept byte for byte.
Adding a rule here (with a unit test in tests/unit/contract_support/test_dataplane_normalise.py)
is the only fix for a golden that differs between two recordings: never edit a golden by hand.

1. Ids. 32-hex ids (request, row and token ids), uuids, the ``resp_``/``msg_``/``toolu_``/
   ``call_``/``rs_``/``fc_`` ids that Python mints (``<prefix>_`` and 24 hex), and the case's key
   id and model row id become ``<kind:n>``, numbered per kind in order of first appearance across
   all of a case's files (in the order ``FILE_ORDER``), so equality between files is kept. The
   kinds: ``req`` (a request id: the ``X-LMW-Request-Id`` value, a history row's ``id``), ``key``
   (the case's key id), ``model`` (the model row id), ``id`` (a prefixed id; the prefix stays:
   ``msg_<id:1>``), ``uuid`` and ``hex`` (any other 32-hex value). A value that appears in the
   case's ``engine.jsonl`` is scripted, not minted, and is never touched. ``kvsig_*`` values are
   ids under the fixed network key, so only the known ids above are replaced in them. Known ids
   also include values minted per server or per key, found by ``generate.py --twice``: the
   model's ``variant_id`` (``variant``), ``kvsig_sess_ref`` (``sessref``: keyed by the server's
   cookie secret and the key id), ``kvsig_toolset`` (``toolset``: keyed by the cookie secret),
   ``session_key``/``parent_session_key`` (``sesskey``: a named session keyed by the cookie
   secret; ``kvsig_session`` repeats it),
   the 8-hex tool name and argument hashes in ``tools_out``/``tools_in`` (``toolhash``: keyed
   by the cookie secret) and the fallback ``kvsig_session`` ``f:<32 hex>`` (a digest
   over the key's scope; it becomes ``f:<session:n>``). A session the client names stays.
2. Wall-clock values become ``<time>`` when non-null: ``created``/``created_at`` that Python
   minted (a value that does not appear in ``engine.jsonl``), ``ts``, ``started_iso``,
   ``finished_at`` and ISO-8601 timestamps inside strings.
3. Timing values become ``<dur>`` when non-null: REAL (float) values whose name ends in ``_s`` or
   ``_ms`` or contains ``tps``, and every column in ``TIMING_COLUMNS`` whatever its type. A null
   stays null.
4. Lens events of type ``progress``, ``ring`` or ``lagged`` are dropped (they depend on time). A
   non-null ``seq`` anywhere in a Lens file (the events, ``sections.json``, ``kept*.json``)
   becomes ``<seq>``: the hub's seq counts every key's events, and the holder's per-connection
   seq counts the dropped ``progress`` events. A Lens request id (``req_id``, 16 hex, minted
   per request) is a known id of kind ``lensreq``. Numeric values under a key ending in ``_ts``
   (``started_ts``, ``ended_ts``) are wall-clock times (rule 2).
5. ``client.bin`` gets rules 1 and 2 as byte regex substitutions and nothing else.
6. Response headers ``date``, ``server``, ``content-length``, ``transfer-encoding``,
   ``connection`` and ``keep-alive`` are dropped, and names are lower-cased. The headers the
   engine received drop ``host``, ``content-length``, ``user-agent``, ``accept-encoding``,
   ``accept`` and ``connection`` (the test client's own), and their names are lower-cased too.
   Both lists are sorted by name with a stable sort: the order of different names means nothing
   in HTTP, and repeated names keep their relative order.
7. JSON files are written with ``sort_keys=True, indent=1, ensure_ascii=False`` and a trailing
   newline; ``lens.jsonl`` has one sorted-keys object per line. ``client.bin`` and
   ``engine_request.json``'s ``body`` stay raw: the body is stored as text when it is UTF-8,
   else as ``body_hex``. ``kvsig.json``'s ``engine_body`` is the parsed body, unchanged.

The files: ``response.json`` (status and headers per step, and ``body_end: "incomplete"`` for a
body the server cut off), ``client.bin`` (the first step's body;
step ``n`` > 1 is ``client.<n>.bin``), ``engine_request.json`` (every request the engine
received, oldest first, each with the 1-based ``step`` that caused it), ``history.json``
(every step's history rows, in step order: by its request id, or, for a step whose answer
carried no id, the rows found by the case's key),
``kvsig.json`` (only when an engine was reached: ``{"network_key_hex", "steps": [{"step",
"engine_bodies": [...], "columns": {kvsig_*} | null}]}``, one entry per step, paired by step:
a step that never reached the engine has no bodies, one that reached it twice has two),
``lens.jsonl`` (only for a case with ``"lens": true``: one ``{"view", "event"}`` per line, the
holder's events in arrival order, then the admin's), ``sections.json`` (a ``lens_sections``
case: kind -> ``{"status", "body"}`` of the key holder's section read) and ``kept.json`` /
``kept_admin.json`` (a ``keep_captures`` lens case: the holder's kept list and capture, and
the admin's capture, each ``{"status", "body"}``).
"""

from __future__ import annotations

import json
import re
from typing import Any

from tests.contract.v1.goldens import CaseSpec
from tests.contract.v1.harness import NETWORK_KEY_HEX, EngineRequest, Recorded, Step

#: The order the files are walked in, which decides the ``<kind:n>`` numbering.
FILE_ORDER = (
    "response.json",
    "client",
    "engine_request.json",
    "history.json",
    "kvsig.json",
    "lens",
    "sections.json",
    "kept.json",
    "kept_admin.json",
)
#: Timing columns replaced whatever their type (rule 3), beyond the name patterns.
TIMING_COLUMNS = frozenset({"duration_s", "ttft_s", "queued_s", "gap_s", "load_s"})
#: Keys whose non-null value is always wall-clock time (rule 2).
TIME_KEYS = frozenset({"ts", "started_iso", "finished_at"})
#: Keys whose value is wall-clock time when Python minted it (rule 2).
MINTED_TIME_KEYS = frozenset({"created", "created_at"})
RESPONSE_HEADER_DROP = frozenset(
    {"date", "server", "content-length", "transfer-encoding", "connection", "keep-alive"}
)
ENGINE_HEADER_DROP = frozenset(
    {"host", "content-length", "user-agent", "accept-encoding", "accept", "connection"}
)
LENS_DROP = frozenset({"progress", "ring", "lagged"})
#: History columns minted per server or per key (rule 1): column -> kind.
PER_RUN_COLUMNS = {
    "variant_id": "variant",
    "kvsig_sess_ref": "sessref",
    "kvsig_toolset": "toolset",
    # forest_fields.hkey(cookie secret, session id): a session the client names (Anthropic
    # metadata.user_id, a session header) is stored keyed; kvsig_session then carries it too.
    "session_key": "sesskey",
    "parent_session_key": "sesskey",
}
#: History columns holding JSON lists whose 8-hex strings are hashes keyed by the server's
#: cookie secret (app/proxy/forest_fields.py ``hkey``): tool names and arguments (rule 1).
KEYED_HASH_LIST_COLUMNS = ("tools_out", "tools_in")
_HEX8 = re.compile(r"[0-9a-f]{8}")
#: kvsig_session when the client names none: ``f:`` + a digest over the key's scope.
_FALLBACK_SESSION = re.compile(r"f:([0-9a-f]{32})")

_PREFIXED = r"\b(?:resp|msg|toolu|call|rs|fc)_[0-9a-f]{24}\b"
_UUID = r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b"
_HEX32 = r"(?<![0-9A-Za-z])[0-9a-f]{32}(?![0-9A-Za-z])"
_ISO = r"\b\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d+)?(?:Z|[+-]\d\d:?\d\d)?"
_CREATED = r'("(?:created|created_at)"\s*:\s*)(-?\d+(?:\.\d+)?)'


class Ids:
    """``<kind:n>`` placeholders, stable for a repeated value within one case."""

    def __init__(self) -> None:
        self._seen: dict[tuple[str, str], str] = {}
        self._n: dict[str, int] = {}

    def sub(self, kind: str, value: str) -> str:
        key = (kind, value)
        if key not in self._seen:
            self._n[kind] = self._n.get(kind, 0) + 1
            self._seen[key] = f"<{kind}:{self._n[kind]}>"
        return self._seen[key]


def _keyed_hashes(raw: Any) -> list[str]:
    """The 8-hex strings inside a ``tools_out``/``tools_in`` JSON text."""
    try:
        parsed = json.loads(raw) if isinstance(raw, str) else None
    except ValueError:
        return []
    out: list[str] = []
    stack = [parsed]
    while stack:
        v = stack.pop()
        if isinstance(v, list):
            stack.extend(v)
        elif isinstance(v, str) and _HEX8.fullmatch(v):
            out.append(v)
    return sorted(out)


class _Rules:
    def __init__(self, rec: Recorded, case: CaseSpec) -> None:
        self.ids = Ids()
        self.script = case.script
        known: dict[str, str] = {}
        if rec.key_id:
            known[rec.key_id] = "key"
        if rec.model_id:
            known[rec.model_id] = "model"
        for step in rec.steps:
            if step.request_id:
                known[step.request_id] = "req"
        for row in rec.history:
            if isinstance(row.get("id"), str) and row["id"]:
                known[row["id"]] = "req"
            for col, kind in PER_RUN_COLUMNS.items():
                if isinstance(row.get(col), str) and row[col]:
                    known[row[col]] = kind
            for col in KEYED_HASH_LIST_COLUMNS:
                for h in _keyed_hashes(row.get(col)):
                    known[h] = "toolhash"
            m = _FALLBACK_SESSION.fullmatch(str(row.get("kvsig_session") or ""))
            if m:
                known[m.group(1)] = "session"
        for line in rec.lens:
            lens_id = line.get("event", {}).get("req_id")
            if isinstance(lens_id, str) and lens_id:
                known[lens_id] = "lensreq"
        self.known = known
        alts = [re.escape(v) for v in sorted(known, key=len, reverse=True)]
        # Whole tokens only: a short known id never matches inside a longer hex value.
        known_re = (
            f"(?P<known>(?<![0-9A-Za-z])(?:{'|'.join(alts)})(?![0-9A-Za-z]))|" if alts else ""
        )
        generic = f"(?P<pref>{_PREFIXED})|(?P<uuid>{_UUID})|(?P<hex>{_HEX32})|(?P<iso>{_ISO})"
        self.text_all = re.compile(known_re + generic)
        self.text_known = re.compile(known_re[:-1]) if alts else None
        self.bytes_all = re.compile((known_re + generic).encode())
        self.bytes_created = re.compile(_CREATED.encode())

    def _scripted(self, value: str) -> bool:
        return bool(value) and value in self.script

    def _repl(self, m: re.Match[str]) -> str:
        v = m.group(0)
        if m.lastgroup == "known":
            return self.ids.sub(self.known[v], v)
        if self._scripted(v):
            return v
        if m.lastgroup == "pref":
            prefix, _, _ = v.partition("_")
            return f"{prefix}_{self.ids.sub('id', v)}"
        if m.lastgroup == "iso":
            return "<time>"
        return self.ids.sub(m.lastgroup or "hex", v)

    def text(self, s: str, *, generic: bool = True) -> str:
        if generic:
            return self.text_all.sub(self._repl, s)
        if self.text_known is None:
            return s
        return self.text_known.sub(self._repl, s)

    def raw(self, data: bytes) -> bytes:
        """Rule 5: rules 1 and 2 on bytes, nothing else."""

        def repl(m: re.Match[bytes]) -> bytes:
            text = self._repl_bytes_as_text(m)
            return text.encode()

        out = self.bytes_all.sub(repl, data)

        def created(m: re.Match[bytes]) -> bytes:
            if self._scripted(m.group(2).decode()):
                return m.group(0)
            return m.group(1) + b'"<time>"'

        return self.bytes_created.sub(created, out)

    def _repl_bytes_as_text(self, m: re.Match[bytes]) -> str:
        # The byte pattern only matches ASCII, so the match decodes losslessly.
        text_m = self.text_all.fullmatch(m.group(0).decode("ascii"))
        assert text_m is not None
        return self._repl(text_m)

    def value(self, key: str | None, v: Any, *, generic: bool = True) -> Any:
        if v is None:
            return None
        if key is not None:
            if key in TIME_KEYS:
                return "<time>"
            if key in MINTED_TIME_KEYS and not self._scripted(str(v)):
                return "<time>"
            if key.endswith("_ts") and isinstance(v, int | float) and not isinstance(v, bool):
                return "<time>"
            if key in TIMING_COLUMNS or (isinstance(v, float) and _timing_name(key)):
                return "<dur>"
            generic = generic and not key.startswith("kvsig_")
        if isinstance(v, dict):
            return {k: self.value(k, v[k], generic=generic) for k in sorted(v)}
        if isinstance(v, list):
            return [self.value(None, x, generic=generic) for x in v]
        if isinstance(v, str):
            return self.text(v, generic=generic)
        return v


def _timing_name(name: str) -> bool:
    return name.endswith("_s") or name.endswith("_ms") or "tps" in name


def _seq(v: Any) -> Any:
    """Rule 4: every non-null ``seq`` in a Lens value becomes ``<seq>``."""
    if isinstance(v, dict):
        return {k: ("<seq>" if k == "seq" and x is not None else _seq(x)) for k, x in v.items()}
    if isinstance(v, list):
        return [_seq(x) for x in v]
    return v


def _dump(obj: Any) -> bytes:
    return (json.dumps(obj, sort_keys=True, indent=1, ensure_ascii=False) + "\n").encode("utf-8")


def _headers(
    rules: _Rules, headers: list[tuple[str, str]], drop: frozenset[str]
) -> list[list[str]]:
    kept = [[k.lower(), v] for k, v in headers if k.lower() not in drop]
    # Stable: repeated names keep their relative order, the only order HTTP gives meaning to.
    kept.sort(key=lambda kv: kv[0])
    return [[k, rules.text(v)] for k, v in kept]


def _body_field(body: bytes) -> dict[str, str]:
    try:
        return {"body": body.decode("utf-8")}
    except UnicodeDecodeError:
        return {"body_hex": body.hex()}


def _client_name(i: int) -> str:
    return "client.bin" if i == 0 else f"client.{i + 1}.bin"


def _engine_body(req: EngineRequest) -> Any:
    try:
        return json.loads(req.body)
    except (UnicodeDecodeError, ValueError):
        return {"body_hex": req.body.hex()}


def _response(rules: _Rules, step: Step) -> dict[str, Any]:
    out: dict[str, Any] = {
        "status": step.status,
        "headers": _headers(rules, step.headers, RESPONSE_HEADER_DROP),
    }
    if step.body_end is not None:
        out["body_end"] = step.body_end
    return out


def normalise(rec: Recorded, case: CaseSpec) -> dict[str, bytes]:
    """File name -> bytes, deterministic for a deterministic recording (see the module docstring)."""
    rules = _Rules(rec, case)
    files: dict[str, bytes] = {}
    files["response.json"] = _dump([_response(rules, s) for s in rec.steps])
    for i, step in enumerate(rec.steps):
        files[_client_name(i)] = rules.raw(step.body)
    files["engine_request.json"] = _dump(
        [
            {
                "step": r.step,
                "method": r.method,
                "path": rules.text(r.path),
                "headers": _headers(rules, r.headers, ENGINE_HEADER_DROP),
                **_body_field(r.body),
            }
            for r in rec.engine
        ]
    )
    files["history.json"] = _dump([rules.value(None, row) for row in rec.history])
    if rec.engine:
        rows = {row.get("id"): row for row in rec.history}
        steps = []
        for n, step in enumerate(rec.steps, 1):
            # A step's row: by its request id, or the one row found by the key for a step
            # whose answer carried no id (harness.rows_without_request_id).
            ids = step.row_ids or ([step.request_id] if step.request_id else [])
            if len(ids) > 1:
                raise ValueError(f"step {n}: {len(ids)} rows; kvsig.json pairs one row per step")
            row = rows.get(ids[0]) if ids else None
            columns = (
                None
                if row is None
                else rules.value(None, {k: row[k] for k in sorted(row) if k.startswith("kvsig_")})
            )
            bodies = [_engine_body(r) for r in rec.engine if r.step == n]
            steps.append({"step": n, "engine_bodies": bodies, "columns": columns})
        files["kvsig.json"] = _dump({"network_key_hex": NETWORK_KEY_HEX, "steps": steps})
    if case.lens:
        lines = []
        for line in rec.lens:
            if line["event"].get("type") in LENS_DROP:
                continue
            out = {"view": line["view"], "event": rules.value(None, _seq(line["event"]))}
            lines.append(json.dumps(out, sort_keys=True, ensure_ascii=False))
        files["lens.jsonl"] = "".join(line + "\n" for line in lines).encode("utf-8")
    for fname, value in (
        ("sections.json", rec.sections),
        ("kept.json", rec.kept),
        ("kept_admin.json", rec.kept_admin),
    ):
        if value is not None:
            files[fname] = _dump(rules.value(None, _seq(value)))
    return files
