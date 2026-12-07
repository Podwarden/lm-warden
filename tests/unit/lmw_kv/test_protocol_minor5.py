"""Protocol 1, minor 5: binary frames, one save call per engine step, lookups that take
no store lock.

Deadlines are generous on purpose (a loaded build host); the lock-free tests assert on
"answers while the lock is held", never on speed.
"""

from __future__ import annotations

import json
import os
import random
import socket
import struct
import threading
from pathlib import Path
from typing import Any

import pytest

from lmw_kv import connector_logic as cl
from lmw_kv import protocol as p
from lmw_kv.client import Client
from lmw_kv.store import Store, StoreConfig
from tests.unit.lmw_kv import test_daemon
from tests.unit.lmw_kv.test_daemon import GROUPS, NS, PAGE, ROOT, Running, _k

running = test_daemon.running  # the daemon fixture, shared

SLOW = 30.0
T1 = bytes([1]) * 16
TAG = bytes([7]) * 16


def _client(r: Running) -> Client:
    return Client(r.sock, timeout_s=SLOW, slow_timeout_s=SLOW)


class _Raw:
    """One raw connection: send bytes, read one reply line."""

    def __init__(self, path: str) -> None:
        self.s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.s.settimeout(SLOW)
        self.s.connect(path)
        self.f = self.s.makefile("rwb")

    def ask(self, data: bytes) -> dict[str, Any]:
        self.f.write(data)
        self.f.flush()
        reply: dict[str, Any] = json.loads(self.f.readline())
        return reply

    def close(self) -> None:
        self.f.close()
        self.s.close()


def _chain(name: str, n: int) -> list[bytes]:
    return [_k(f"{name}{i}") for i in range(n)]


def _blocks(ns: bytes, keys: list[bytes], **extra: Any) -> list[dict[str, Any]]:
    return [
        {
            "ns": ns,
            "key": k,
            "parent": keys[i - 1] if i else ROOT,
            "scope": b"",
            "depth": i,
            **extra,
        }
        for i, k in enumerate(keys)
    ]


# ---- the encoding ---------------------------------------------------------------


def test_a_binary_frame_never_starts_like_a_json_line() -> None:
    f = p.frame(p.BIN_LOOKUP_MANY, 7, b"xy")
    assert f[0] == p.BIN_MAGIC != ord("{")
    assert p.BIN_HEADER.unpack(f[: p.BIN_HEADER.size]) == (p.BIN_MAGIC, p.BIN_LOOKUP_MANY, 7, 2)
    assert f[p.BIN_HEADER.size :] == b"xy"
    with pytest.raises(ValueError):
        p.frame(p.BIN_LOOKUP_MANY, 1, b"x" * (p.MAX_LINE + 1))


def test_lookup_many_round_trips_and_sends_a_shared_key_list_once() -> None:
    keys = _chain("k", 5)
    queries = [(_k("ns1"), keys), (_k("ns2"), keys), (_k("ns3"), [keys[4]]), (_k("ns4"), [])]
    payload = p.pack_lookup_many(queries)
    assert p.unpack_lookup_many(payload) == [(ns, list(ks)) for ns, ks in queries]
    # two queries, one key list on the wire: 2 + 2 * (32 + 4) + 5 * 32 for the first two
    assert len(payload) == 2 + 4 * (32 + 4) + 5 * 32 + 32
    assert p.unpack_lookup_many(p.pack_lookup_many([])) == []


def test_begin_saves_round_trips_every_field() -> None:
    ns, keys = _k("ns"), _chain("k", 3)
    blocks = [
        {"ns": ns, "key": keys[0], "parent": ROOT, "scope": b"", "depth": 0},
        {"ns": ns, "key": keys[1], "parent": keys[0], "scope": b"\x05" * 32, "depth": 1,
         "tenant": T1, "scope_tag": TAG, "pos": _k("p")},
        {"ns": ns, "key": keys[2], "parent": keys[1], "scope": b"s", "depth": None},
    ]  # fmt: skip
    assert p.unpack_begin_saves(p.pack_begin_saves(blocks)) == blocks
    # empty optional fields are "not given", as in the JSON op
    sent = [{**blocks[0], "tenant": b"", "scope_tag": b"", "pos": b""}]
    assert p.unpack_begin_saves(p.pack_begin_saves(sent)) == [blocks[0]]
    pairs = [(ns, k) for k in keys]
    assert p.unpack_pairs(p.pack_pairs(pairs)) == pairs


@pytest.mark.parametrize(
    "bad",
    [
        {"ns": b"short"},
        {"key": b"k" * 31},
        {"parent": b""},
        {"tenant": b"t" * 15},
        {"scope_tag": b"t" * 17},
        {"pos": b"p" * 5},
        {"scope": b"s" * 256},
        {"depth": -1},
    ],
)
def test_packing_refuses_a_field_of_the_wrong_length(bad: dict[str, Any]) -> None:
    block = {"ns": _k("ns"), "key": _k("k"), "parent": ROOT, "scope": b"", "depth": 0, **bad}
    with pytest.raises(ValueError):
        p.pack_begin_saves([block])


@pytest.mark.parametrize("unpack", [p.unpack_lookup_many, p.unpack_begin_saves, p.unpack_pairs])
def test_a_truncated_or_padded_payload_is_a_bad_request(unpack: Any) -> None:
    ns, keys = _k("ns"), _chain("k", 2)
    good = {
        p.unpack_lookup_many: p.pack_lookup_many([(ns, keys)]),
        p.unpack_begin_saves: p.pack_begin_saves(_blocks(ns, keys)),
        p.unpack_pairs: p.pack_pairs([(ns, k) for k in keys]),
    }[unpack]
    for payload in (b"", good[:1], good[:-1], good + b"\x00"):
        with pytest.raises(p.ProtocolError) as exc:
            unpack(payload)
        assert exc.value.code == p.BAD_REQUEST


def test_lookup_many_cannot_repeat_keys_it_never_sent() -> None:
    payload = struct.pack("<H", 1) + _k("ns") + struct.pack("<I", p.SAME_KEYS)
    with pytest.raises(p.ProtocolError):
        p.unpack_lookup_many(payload)


# ---- the daemon speaks both on one connection ------------------------------------


def test_hello_reports_minor_5(running: Running) -> None:
    r = _client(running).hello()
    assert r is not None and r["protocol"] == 1 and r["minor"] >= 5


def test_one_step_is_saved_with_one_begin_and_one_commit(running: Running) -> None:
    c = _client(running)
    ns = c.register_ns(NS, GROUPS)
    assert ns is not None
    keys = _chain("a", 4)
    offs = c.begin_saves(_blocks(ns, keys, tenant=T1))
    assert offs is not None and len(offs) == 4
    assert all(o is not None and set(o) == set(GROUPS) for o in offs)
    assert len({o["full"] for o in offs if o}) == 4  # four slots
    assert c.lookup(ns, keys) == 0  # being saved: not stored yet
    assert c.commit_saves([(ns, k) for k in keys]) is True
    assert c.lookup(ns, keys) == 4
    queries = [(ns, keys), (ns, keys[2:]), (ns, [_k("zz")]), (_k("no-ns"), keys)]
    assert c.lookup_many(queries) == [4, 2, 0, 0]


def test_lookup_many_counts_each_query_as_lookup_does(running: Running) -> None:
    c = _client(running)
    ns = c.register_ns(NS, GROUPS)
    assert ns is not None
    keys = _chain("a", 3)
    assert c.begin_saves(_blocks(ns, keys)) is not None
    assert c.commit_saves([(ns, k) for k in keys]) is True
    queries = [(ns, keys), (ns, [keys[1]]), (ns, [keys[0], _k("x"), keys[2]]), (ns, [])]
    assert c.lookup_many(queries) == [c.lookup(n, list(k)) for n, k in queries] == [3, 1, 1, 0]


def test_a_batch_checks_each_parent_against_the_blocks_before_it(running: Running) -> None:
    c = _client(running)
    ns = c.register_ns(NS, GROUPS)
    assert ns is not None
    keys = _chain("a", 3)
    blocks = _blocks(ns, keys)
    orphan = {"ns": ns, "key": _k("orphan"), "parent": _k("nobody"), "scope": b"", "depth": 5}
    offs = c.begin_saves([blocks[0], orphan, blocks[1], blocks[0], blocks[2]])
    assert offs is not None
    # the chain is granted in order; the orphan (no parent) and the repeat are refused
    assert [o is not None for o in offs] == [True, False, True, False, True]
    assert running.store.stats()["parent_refused"] == 1


def test_abort_saves_gives_every_slot_back(running: Running) -> None:
    c = _client(running)
    ns = c.register_ns(NS, GROUPS)
    assert ns is not None
    keys = _chain("a", 8)  # the pool has 8 slots
    assert c.begin_saves(_blocks(ns, keys)) is not None
    assert c.begin_saves(_blocks(ns, _chain("b", 1))) == [None]  # no slot left
    assert c.abort_saves([(ns, k) for k in keys]) is True
    assert c.lookup(ns, keys) == 0
    again = c.begin_saves(_blocks(ns, _chain("b", 8)))
    assert again is not None and all(o is not None for o in again)


def test_a_dropped_connection_aborts_the_saves_of_its_batches(running: Running) -> None:
    c = _client(running)
    ns = c.register_ns(NS, GROUPS)
    assert ns is not None
    keys = _chain("a", 8)
    raw = _Raw(running.sock)
    r = raw.ask(p.frame(p.BIN_BEGIN_SAVES, 1, p.pack_begin_saves(_blocks(ns, keys))))
    assert r["ok"] is True and all(r["offsets"])
    r = raw.ask(p.frame(p.BIN_COMMIT_SAVES, 2, p.pack_pairs([(ns, keys[0])])))
    assert r == {"id": 2, "ok": True}
    raw.close()  # seven saves begun and never committed
    assert running.daemon.released.acquire(timeout=SLOW)
    assert c.lookup(ns, keys) == 1  # the committed one stays
    free = c.begin_saves(_blocks(ns, _chain("b", 7)))
    assert free is not None and all(o is not None for o in free)  # their slots came back


def test_json_lines_and_binary_frames_share_a_connection(running: Running) -> None:
    c = _client(running)
    ns = c.register_ns(NS, GROUPS)
    assert ns is not None
    raw = _Raw(running.sock)
    assert raw.ask(b'{"op":"hello","id":1}\n')["minor"] >= 5
    keys = _chain("a", 2)
    r = raw.ask(p.frame(p.BIN_BEGIN_SAVES, 2, p.pack_begin_saves(_blocks(ns, keys))))
    assert r["id"] == 2 and r["ok"] is True and len(r["offsets"]) == 2
    # a JSON commit of a block begun by a binary frame, and the other way round
    line = json.dumps({"op": "commit_save", "id": 3, "ns": ns.hex(), "key": keys[0].hex()})
    assert raw.ask(line.encode() + b"\n") == {"id": 3, "ok": True}
    assert raw.ask(p.frame(p.BIN_COMMIT_SAVES, 4, p.pack_pairs([(ns, keys[1])])))["ok"] is True
    r = raw.ask(p.frame(p.BIN_LOOKUP_MANY, 5, p.pack_lookup_many([(ns, keys)])))
    assert r["counts"] == [2] and (r["id"], r["ok"]) == (5, True)  # minor 6 adds tiers + cost
    line = json.dumps({"op": "lookup", "id": 6, "ns": ns.hex(), "keys": [k.hex() for k in keys]})
    assert raw.ask(line.encode() + b"\n") == {"id": 6, "ok": True, "n": 2}
    raw.close()


def test_a_bad_frame_is_answered_and_the_connection_stays(running: Running) -> None:
    raw = _Raw(running.sock)
    r = raw.ask(p.frame(99, 1, b""))
    assert r["id"] == 1 and r["ok"] is False and r["error"].startswith("unknown_op")
    r = raw.ask(p.frame(p.BIN_BEGIN_SAVES, 2, b"\x01"))
    assert r["id"] == 2 and r["ok"] is False and r["error"].startswith("bad_request")
    r = raw.ask(p.frame(p.BIN_COMMIT_SAVES, 3, struct.pack("<H", 2) + b"x" * 64))
    assert r["id"] == 3 and r["ok"] is False and r["error"].startswith("bad_request")
    assert raw.ask(b'{"op":"hello","id":4}\n')["ok"] is True
    raw.close()


def test_a_frame_longer_than_the_limit_closes_the_connection(running: Running) -> None:
    raw = _Raw(running.sock)
    raw.f.write(p.BIN_HEADER.pack(p.BIN_MAGIC, p.BIN_LOOKUP_MANY, 1, p.MAX_LINE + 1))
    raw.f.flush()
    assert raw.f.readline() == b""  # closed, nothing read as a request
    raw.close()
    assert _client(running).hello() is not None


def test_a_large_step_is_sent_in_several_frames(
    running: Running, monkeypatch: pytest.MonkeyPatch
) -> None:
    from lmw_kv import client as client_mod

    monkeypatch.setattr(client_mod, "SAVE_BATCH", 3)
    c = _client(running)
    ns = c.register_ns(NS, GROUPS)
    assert ns is not None
    keys = _chain("a", 8)
    offs = c.begin_saves(_blocks(ns, keys))
    assert offs is not None and all(o is not None for o in offs)
    assert c.commit_saves([(ns, k) for k in keys]) is True
    assert c.lookup(ns, keys) == 8


# ---- a mismatched pair fails open --------------------------------------------------


class _OldDaemon:
    """A daemon of minor 4: JSON lines only. Records every byte it is sent."""

    def __init__(self, path: str, minor: int | None = 4) -> None:
        self.received = b""
        self._conns: list[socket.socket] = []
        self._srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        if os.path.exists(path):
            os.unlink(path)
        self._srv.bind(path)
        self._srv.listen(4)
        self._minor = minor
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()

    def _run(self) -> None:
        while True:
            try:
                conn, _ = self._srv.accept()
            except OSError:
                return
            self._conns.append(conn)
            threading.Thread(target=self._serve, args=(conn,), daemon=True).start()

    def _serve(self, conn: socket.socket) -> None:
        f = conn.makefile("rwb")
        try:
            self._lines(f)
        except (OSError, ValueError):
            pass

    def _lines(self, f: Any) -> None:
        for line in f:
            self.received += line
            try:
                req = json.loads(line)
            except ValueError:
                f.write(b'{"id":null,"ok":false,"error":"bad_request: not JSON"}\n')
                f.flush()
                continue
            reply: dict[str, Any] = {"id": req.get("id"), "ok": True}
            if req.get("op") == "hello":
                reply.update(protocol=1, ram_path="/nowhere", ram_bytes=0)
                if self._minor is not None:
                    reply["minor"] = self._minor
            elif req.get("op") == "lookup":
                reply["n"] = 1
            f.write(json.dumps(reply).encode() + b"\n")
            f.flush()

    def close(self) -> None:
        self._srv.close()
        for conn in self._conns:  # as a daemon that exits: every connection drops
            try:
                conn.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            conn.close()


@pytest.fixture
def old_daemon(tmp_path: Path) -> Any:
    import shutil
    import tempfile

    d = tempfile.mkdtemp(dir="/tmp")  # AF_UNIX paths are short on macOS
    made: list[_OldDaemon] = []

    def make(minor: int | None = 4, path: str = "") -> tuple[_OldDaemon, str]:
        path = path or f"{d}/old{len(made)}.sock"
        made.append(_OldDaemon(path, minor))
        return made[-1], path

    yield make
    for m in made:
        m.close()
    shutil.rmtree(d, ignore_errors=True)


@pytest.mark.parametrize("minor", [None, 0, 4])
def test_no_binary_frame_is_ever_sent_to_an_older_daemon(old_daemon: Any, minor: Any) -> None:
    daemon, path = old_daemon(minor)
    c = Client(path, timeout_s=SLOW, slow_timeout_s=SLOW)
    ns, keys = _k("ns"), _chain("a", 2)
    assert c.begin_saves(_blocks(ns, keys)) is None
    assert c.commit_saves([(ns, keys[0])]) is None
    assert c.abort_saves([(ns, keys[0])]) is None
    assert c.lookup_many([(ns, keys)]) is None
    assert bytes([p.BIN_MAGIC]) not in daemon.received  # it only ever saw JSON lines
    assert c.lookup(ns, keys) == 1  # and the JSON ops still work against it


def test_the_connector_stays_off_with_an_older_daemon() -> None:
    assert cl.BATCH_MIN_MINOR == p.BIN_MINOR == 5
    assert cl.store_speaks({"protocol": 1, "minor": 5}) is True
    assert cl.store_speaks({"protocol": 1, "minor": 6}) is True
    for hello in ({"protocol": 1, "minor": 4}, {"protocol": 1}, {"protocol": 1, "minor": True},
                  {"protocol": 1, "minor": "5"}):  # fmt: skip
        assert cl.store_speaks(hello) is False


def test_an_older_daemon_makes_every_lookup_a_miss_and_every_save_a_no_op(old_daemon: Any) -> None:
    """The engine side of a mismatched pair: nothing is saved, nothing is found."""
    daemon, path = old_daemon(4)
    c = Client(path, timeout_s=SLOW, slow_timeout_s=SLOW)
    ns, keys = _k("ns"), _chain("a", 3)
    assert cl.matched_blocks(c.lookup, [ns], [], keys, lookup_many=c.lookup_many) == 0
    saves = [
        cl.SaveEntry(k, keys[i - 1] if i else ROOT, cl.BlockScope(b""), 0, i, T1, i)
        for i, k in enumerate(keys)
    ]
    copied: list[Any] = []
    n = cl.run_saves(
        c, saves, {0: ns}, {0: "full"}, {0: 8}, 1 << 20,
        lambda *a: copied.append(a), lambda: None, lambda: True,
    )  # fmt: skip
    assert n == 0 and copied == []
    assert bytes([p.BIN_MAGIC]) not in daemon.received


def test_an_older_client_still_works_against_this_daemon(running: Running) -> None:
    """The other mismatch: a minor 4 adapter speaks JSON lines only, block by block."""
    raw = _Raw(running.sock)

    def ask(**req: Any) -> dict[str, Any]:
        return raw.ask(json.dumps(req).encode() + b"\n")

    ns = ask(
        op="register_ns", id=1, groups=GROUPS,
        namespace={**NS.__dict__, "kv_groups": list(NS.kv_groups)},
    )["ns"]  # fmt: skip
    key = _k("a").hex()
    r = ask(op="begin_save", id=2, ns=ns, key=key, parent=ROOT.hex(), scope="")
    assert r["ok"] is True and set(r["offsets"]) == set(GROUPS)
    assert ask(op="commit_save", id=3, ns=ns, key=key) == {"id": 3, "ok": True}
    assert ask(op="lookup", id=4, ns=ns, keys=[key])["n"] == 1
    raw.close()


def test_the_minor_is_asked_again_after_a_reconnect(running: Running, old_daemon: Any) -> None:
    """A daemon replaced by an older one: the client asks before it sends a frame."""
    c = _client(running)
    ns = c.register_ns(NS, GROUPS)
    assert ns is not None
    assert c.lookup_many([(ns, [_k("a")])]) == [0]
    daemon, path = old_daemon(4)
    c.socket_path = path
    c.close()  # as a daemon restart: the thread's connection is gone
    assert c.lookup_many([(ns, [_k("a")])]) is None
    assert bytes([p.BIN_MAGIC]) not in daemon.received


# ---- run_saves: one call per step ---------------------------------------------------


class _Batching:
    """A client double with the batch calls: records every call made."""

    def __init__(self, refuse: frozenset[bytes] = frozenset(), fail: str = "") -> None:
        self.calls: list[tuple[str, int]] = []
        self.begun: list[dict[str, Any]] = []
        self.committed: list[tuple[bytes, bytes]] = []
        self.aborted: list[tuple[bytes, bytes]] = []
        self._refuse, self._fail = refuse, fail

    def begin_saves(self, blocks: list[dict[str, Any]]) -> list[dict[str, int] | None] | None:
        self.calls.append(("begin_saves", len(blocks)))
        if self._fail == "begin":
            return None
        self.begun += blocks
        return [
            None if b["key"] in self._refuse else {"g": 4096 * (i + 1)}
            for i, b in enumerate(blocks)
        ]

    def commit_saves(self, pairs: list[tuple[bytes, bytes]]) -> bool | None:
        self.calls.append(("commit_saves", len(pairs)))
        if self._fail == "commit":
            return None
        self.committed += pairs
        return True

    def abort_saves(self, pairs: list[tuple[bytes, bytes]]) -> bool | None:
        self.calls.append(("abort_saves", len(pairs)))
        self.aborted += pairs
        return True


def _step(n_blocks: int, gids: tuple[int, ...] = (0, 1)) -> list[cl.SaveEntry]:
    keys = _chain("s", n_blocks)
    return [
        cl.SaveEntry(k, keys[i - 1] if i else ROOT, cl.BlockScope(b""), gid, 100 + i, T1, i)
        for gid in gids
        for i, k in enumerate(keys)
    ]


def _save(c: Any, saves: list[cl.SaveEntry], limit: int = 1 << 30, **kw: Any) -> tuple[int, list]:
    copied: list[tuple[int, Any, int]] = []
    ns_ids = {0: _k("ns0"), 1: _k("ns1")}
    n = cl.run_saves(
        c, saves, ns_ids, {0: "g", 1: "g"}, {0: 64, 1: 64}, limit,
        kw.get("copy", lambda gid, bid, off: copied.append((gid, bid, off))),
        lambda: None, kw.get("same", lambda: True),
    )  # fmt: skip
    return n, copied


def test_run_saves_makes_one_begin_and_one_commit_for_the_whole_step() -> None:
    c = _Batching()
    saves = _step(5)
    n, copied = _save(c, saves)
    assert n == 10 and len(copied) == 10
    assert c.calls == [("begin_saves", 10), ("commit_saves", 10)]
    first = c.begun[0]
    assert first == {
        "ns": _k("ns0"), "key": saves[0].key, "parent": ROOT, "scope": b"", "tenant": T1,
        "scope_tag": b"", "depth": 0,
    }  # fmt: skip
    assert [b["depth"] for b in c.begun[:5]] == [0, 1, 2, 3, 4]  # parents before children
    assert c.committed == [({0: _k("ns0"), 1: _k("ns1")}[s.gid], s.key) for s in saves]


def test_run_saves_skips_refused_blocks_and_commits_the_rest() -> None:
    saves = _step(4, gids=(0,))
    c = _Batching(refuse=frozenset({saves[1].key}))
    n, copied = _save(c, saves)
    assert n == 3 and [bid for _, bid, _ in copied] == [100, 102, 103]
    assert c.calls == [("begin_saves", 4), ("commit_saves", 3)]


def test_run_saves_with_nothing_granted_never_commits() -> None:
    saves = _step(2, gids=(0,))
    c = _Batching(refuse=frozenset(s.key for s in saves))
    assert _save(c, saves)[0] == 0
    assert c.calls == [("begin_saves", 2)]
    assert _save(_Batching(), [])[0] == 0  # an empty step makes no call at all


def test_run_saves_aborts_an_out_of_range_offset_and_keeps_the_others() -> None:
    c = _Batching()
    saves = _step(3, gids=(0,))
    n, copied = _save(c, saves, limit=4096 * 2 + 64)  # the third offset is past the file
    assert n == 2 and len(copied) == 2
    assert c.calls == [("begin_saves", 3), ("abort_saves", 1), ("commit_saves", 2)]
    assert c.aborted == [(_k("ns0"), saves[2].key)]


def test_run_saves_aborts_everything_when_a_copy_fails_or_the_file_changed() -> None:
    def boom(gid: int, bid: Any, off: int) -> None:
        if bid == 101:
            raise RuntimeError("copy failed")

    c = _Batching()
    saves = _step(3, gids=(0,))
    assert _save(c, saves, copy=boom)[0] == 0
    assert c.calls == [("begin_saves", 3), ("abort_saves", 2)] and c.committed == []
    c = _Batching()
    assert _save(c, saves, same=lambda: False)[0] == 0
    assert c.calls == [("begin_saves", 3), ("abort_saves", 3)] and c.committed == []


def test_run_saves_counts_nothing_when_a_call_fails() -> None:
    saves = _step(3, gids=(0,))
    c = _Batching(fail="begin")
    n, copied = _save(c, saves)
    assert n == 0 and copied == [] and c.calls == [("begin_saves", 3)]
    c = _Batching(fail="commit")
    assert _save(c, saves)[0] == 0


def test_run_saves_through_the_daemon_stores_the_step(running: Running) -> None:
    c = _client(running)
    ns = c.register_ns(NS, GROUPS)
    assert ns is not None
    keys = _chain("r", 6)
    saves = [
        cl.SaveEntry(k, keys[i - 1] if i else ROOT, cl.BlockScope(b""), 0, i, T1, i)
        for i, k in enumerate(keys)
    ]
    limit = running.store.ram_bytes()
    offsets: list[int] = []
    n = cl.run_saves(
        c, saves, {0: ns}, {0: "full"}, {0: GROUPS["full"]}, limit,
        lambda gid, bid, off: offsets.append(off), lambda: None, lambda: True,
    )  # fmt: skip
    assert n == 6 and len(set(offsets)) == 6 and all(o % PAGE == 0 for o in offsets)
    assert c.lookup(ns, keys) == 6
    running.store.flush()
    assert running.store.stats()["nvme_used"] > 0  # and written through, as any save


# ---- matched_blocks in two calls ----------------------------------------------------


class _Stored:
    """A lookup over sets of stored keys per namespace; counts the daemon calls."""

    def __init__(self, stored: dict[bytes, set[bytes]]) -> None:
        self.stored = stored
        self.calls = 0

    def _n(self, ns: bytes, keys: Any) -> int:
        n = 0
        for k in keys:
            if k not in self.stored.get(ns, ()):
                break
            n += 1
        return n

    def lookup(self, ns: bytes, keys: list[bytes]) -> int:
        self.calls += 1
        return self._n(ns, keys)

    def lookup_many(self, queries: Any) -> list[int] | None:
        self.calls += 1
        return [self._n(ns, keys) for ns, keys in queries]


def test_matched_blocks_batched_agrees_with_the_call_per_group_walk() -> None:
    rng = random.Random(5)
    keys = _chain("m", 40)
    for _ in range(300):
        attn = [_k(f"a{i}") for i in range(rng.randint(0, 3))]
        state = [_k(f"s{i}") for i in range(rng.randint(0, 2))]
        wins = [
            (
                _k(f"w{i}"),
                cl.GroupDesc(
                    10 + i, "FullAttentionSpec", 1, 8, False,
                    window_tokens=rng.choice([16, 40, 100]),
                ),
            )
            for i in range(rng.randint(0, 2))
        ]  # fmt: skip
        stored: dict[bytes, set[bytes]] = {}
        for ns in attn:
            stored[ns] = set(keys[: rng.randint(0, 40)])
        for ns in state + [w[0] for w in wins]:
            stored[ns] = {k for k in keys if rng.random() < 0.8}
        probes = rng.randint(1, 6)
        one, many = _Stored(stored), _Stored(stored)
        # the batched answer searches the last ``probes`` blocks, then ``DEEP_PROBES`` more
        want = cl.matched_blocks(one.lookup, attn, state, keys, probes + cl.DEEP_PROBES, wins, 16)
        got = cl.matched_blocks(
            many.lookup, attn, state, keys, probes, wins, 16, lookup_many=many.lookup_many
        )
        assert got == want
        assert many.calls <= 3  # attention groups, the last probes, the deeper search


def test_matched_blocks_batched_is_a_miss_when_a_call_fails() -> None:
    keys = _chain("m", 4)
    ns = _k("a0")
    assert cl.matched_blocks(lambda *a: 4, [ns], [], keys, lookup_many=lambda q: None) == 0

    def boom(queries: Any) -> list[int]:
        raise OSError("gone")

    assert cl.matched_blocks(lambda *a: 4, [ns], [], keys, lookup_many=boom) == 0


def test_the_scheduler_looks_up_through_lookup_many_when_the_client_has_it() -> None:
    from tests.unit.lmw_kv.test_connector_logic import BS, CFG, MODEL_ID, SECRET, STORE_IDS
    from tests.unit.lmw_kv.test_connector_logic import GROUPS as CG

    c = _Stored({})
    sched = cl.SchedulerLogic(c, SECRET, CFG, MODEL_ID, CG, STORE_IDS, BS)
    assert sched.match("r1", list(range(BS * 40)), {}, 0) == (0, False)
    assert c.calls == 1  # one lookup_many for the attention groups: nothing stored


# ---- lookups take no store lock ------------------------------------------------------


def _held(store: Store) -> tuple[threading.Event, threading.Thread]:
    """Hold the store lock on another thread until the returned event is set."""
    held, release = threading.Event(), threading.Event()

    def hold() -> None:
        with store._cond:
            held.set()
            release.wait(SLOW)

    t = threading.Thread(target=hold, daemon=True)
    t.start()
    assert held.wait(SLOW)
    return release, t


def _in_time(fn: Any, *args: Any) -> Any:
    """Run ``fn`` on a thread; fail if it does not answer (it waits for the lock)."""
    out: list[Any] = []
    t = threading.Thread(target=lambda: out.append(fn(*args)), daemon=True)
    t.start()
    t.join(10)
    assert out, "the call waited for the store lock"
    return out[0]


def test_store_lookup_answers_while_the_store_lock_is_held(tmp_path: Path) -> None:
    from tests.unit.lmw_kv.test_store import GROUPS as SG
    from tests.unit.lmw_kv.test_store import _ns

    s = Store(StoreConfig(tmp_path / "pool", 8 * 2 * PAGE, tmp_path / "nvme", 1 << 30))
    try:
        ns = s.register_namespace(_ns(), SG)
        keys = _chain("a", 3)
        for b in _blocks(ns, keys):
            assert s.begin_save(b["ns"], b["key"], b["parent"], b"") is not None
            s.commit_save(ns, b["key"])
        s.flush()
        release, t = _held(s)
        try:
            assert _in_time(s.lookup, ns, keys) == 3
            assert _in_time(s.lookup_many, [(ns, keys), (ns, [_k("zz")])]) == [3, 0]
        finally:
            release.set()
            t.join(SLOW)
    finally:
        s.close()


def test_daemon_lookups_answer_while_a_save_holds_the_lock(running: Running) -> None:
    """The engine's scheduler asks while its workers save: it must not wait for them."""
    c = _client(running)
    ns = c.register_ns(NS, GROUPS)
    assert ns is not None
    keys = _chain("a", 2)
    assert c.begin_saves(_blocks(ns, keys)) is not None
    assert c.commit_saves([(ns, k) for k in keys]) is True
    release, t = _held(running.store)
    try:
        saver = threading.Thread(  # a save now waits for the lock, on a worker thread
            target=lambda: _client(running).begin_saves(_blocks(ns, _chain("b", 1))), daemon=True
        )
        saver.start()
        fast = Client(running.sock, timeout_s=5.0)
        assert _in_time(fast.lookup, ns, keys) == 2
        assert _in_time(fast.lookup_many, [(ns, keys)]) == [2]
        assert _in_time(fast.hello) is not None
    finally:
        release.set()
        t.join(SLOW)
        saver.join(SLOW)
    assert c.lookup(ns, _chain("b", 1)) == 0  # begun after the lock was free, never committed


def test_lookup_counts_what_the_locked_walk_counted(tmp_path: Path) -> None:
    """RAM (valid), being saved, NVMe only, a namespace without NVMe, a retired scope."""
    from tests.unit.lmw_kv.test_store import GROUPS as SG
    from tests.unit.lmw_kv.test_store import _ns

    cfg = StoreConfig(tmp_path / "pool", 4 * 2 * PAGE, tmp_path / "nvme", 1 << 30)
    s = Store(cfg)
    try:
        ns = s.register_namespace(_ns(), SG, owner="a")
        keys = _chain("a", 6)
        blocks = _blocks(ns, keys)
        for b in blocks[:4]:
            tag = TAG if b["key"] == keys[3] else b""
            assert s.begin_save(ns, b["key"], b["parent"], b"", scope_tag=tag) is not None
            s.commit_save(ns, b["key"])
        s.flush()
        assert s.lookup(ns, keys) == 4
        # two more push the two oldest out of the 4-slot pool: those are on NVMe only
        for b in blocks[4:]:
            assert s.begin_save(ns, b["key"], b["parent"], b"") is not None
        assert s.lookup(ns, keys) == 4  # the last two are being saved: not counted
        assert (ns, keys[0]) not in s._ram and (ns, keys[0]) in s._nv
        s.commit_save(ns, keys[4])
        assert s.lookup(ns, keys) == 5
        s.retire_scopes([TAG])
        assert s.lookup(ns, keys) == 3  # the retired block hides itself and what follows
        s.register_namespace(_ns(), SG, owner="b", nvme=False)  # one owner without NVMe
        assert s.lookup(ns, keys) == 0  # the NVMe copy of the first block is ignored
        assert s.lookup(_k("unknown"), keys) == 0
    finally:
        s.close()


def test_a_block_with_a_group_missing_on_nvme_is_not_found(tmp_path: Path) -> None:
    """A manifest holding only some of a block's groups (a crash between two rows)."""
    from lmw_kv.format import Location
    from lmw_kv.manifest import Manifest
    from lmw_kv.store import MANIFEST_NAME
    from tests.unit.lmw_kv.test_store import GROUPS as SG
    from tests.unit.lmw_kv.test_store import _ns

    cfg = StoreConfig(tmp_path / "pool", 4 * 2 * PAGE, tmp_path / "nvme", 1 << 30)
    s = Store(cfg)
    ns = s.register_namespace(_ns(), SG)
    keys = _chain("a", 2)
    for b in _blocks(ns, keys):
        assert s.begin_save(ns, b["key"], b["parent"], b"") is not None
        s.commit_save(ns, b["key"])
    s.close()
    group = sorted(SG)[0]
    m = Manifest(cfg.nvme_dir / ns.hex() / MANIFEST_NAME)  # type: ignore[operator]
    m._db.execute("DELETE FROM blocks WHERE key=? AND grp=?", (keys[1], group))
    assert len(m.get(ns, keys[1])) == len(SG) - 1
    m.put(ns, _k("half"), keys[1], group, Location(1, 0, 10), SG[group], "")
    m.close()
    s = Store(cfg)
    try:
        ns = s.register_namespace(_ns(), SG)
        assert s.lookup(ns, keys) == 1  # the second block lost a group: a miss
        assert s.lookup(ns, [_k("half")]) == 0
        assert s.begin_load(ns, keys).slots.__len__() == 1
        # and it may be saved again, as before
        assert s.begin_save(ns, keys[1], keys[0], b"", depth=1) is not None
    finally:
        s.close()


# ---- deadlines of the calls a load makes ----------------------------------------------


def test_a_slow_end_load_does_not_cost_the_loading_thread_its_connection(
    running: Running,
) -> None:
    """``end_load`` and ``record_hits`` wait for the store lock on the loading thread. Under
    the short deadline a slow reply dropped that thread's connection, and its next
    ``begin_load`` (the next window of the same prompt) failed inside the back-off."""
    c = Client(running.sock, timeout_s=0.05, slow_timeout_s=SLOW)
    ns = c.register_ns(NS, GROUPS)
    assert ns is not None
    keys = _chain("a", 2)
    assert c.begin_saves(_blocks(ns, keys)) is not None
    assert c.commit_saves([(ns, k) for k in keys]) is True
    first = c.begin_load(ns, keys[:1])
    assert first is not None and len(first[1]) == 1
    release, t = _held(running.store)  # a save holds the lock for longer than 50 ms
    timer = threading.Timer(0.3, release.set)
    timer.start()
    try:
        assert c.end_load(first[0], used=True) is True
        assert c.record_hits("tag", 16, 0, 0.1) is True
    finally:
        release.set()
        t.join(SLOW)
        timer.cancel()
    second = c.begin_load(ns, keys[1:])  # no back-off: the connection never dropped
    assert second is not None and len(second[1]) == 1
    assert c.end_load(second[0]) is True


# ---- a daemon that restarted -----------------------------------------------------------


def test_a_call_on_a_connection_the_daemon_closed_is_made_again_on_a_new_one(
    old_daemon: Any,
) -> None:
    """The api's liveness check calls ``hello`` from a pool of threads, each with its own
    connection. After a daemon restart each thread's first call found a dead connection
    and failed; three in a row and the api killed the daemon it had just started."""
    first, path = old_daemon(5)
    c = Client(path, timeout_s=SLOW, slow_timeout_s=SLOW)
    ready, go, done = threading.Barrier(4), threading.Event(), []

    def worker() -> None:
        assert c.hello() is not None  # this thread's connection to the first daemon
        ready.wait(SLOW)
        go.wait(SLOW)
        done.append(c.hello())  # its first call after the restart

    threads = [threading.Thread(target=worker, daemon=True) for _ in range(3)]
    for t in threads:
        t.start()
    assert c.hello() is not None
    ready.wait(SLOW)
    first.close()  # the daemon exits ...
    second, _ = old_daemon(5, path)  # ... and a new one serves the same socket
    go.set()
    for t in threads:
        t.join(SLOW)
    assert len(done) == 3 and all(h is not None for h in done)
    assert c.hello() is not None  # this thread too, at once, no back-off
    assert second.received.count(b'"hello"') == 4


def test_a_dead_daemon_still_fails_the_call_and_backs_off(old_daemon: Any) -> None:
    first, path = old_daemon(5)
    c = Client(path, timeout_s=SLOW, slow_timeout_s=SLOW)
    assert c.hello() is not None
    first.close()
    os.unlink(path)  # nobody serves the socket any more
    assert c.hello() is None
    assert c._conn().retry_at > 0  # and the thread backs off, as before


def test_a_binary_frame_is_never_resent_to_whoever_took_the_socket(old_daemon: Any) -> None:
    """The connection said minor 5; the daemon behind the socket is now older. The frame
    is not sent again blindly: the next call asks ``hello`` first and sends nothing."""
    first, path = old_daemon(5)
    c = Client(path, timeout_s=SLOW, slow_timeout_s=SLOW)
    assert c.hello() is not None
    c._conn().minor = 5  # as after a first frame
    first.close()
    second, _ = old_daemon(4, path)
    ns, keys = _k("ns"), _chain("a", 2)
    assert c.lookup_many([(ns, keys)]) is None  # the dead connection: failed, not resent
    c._conn().retry_at = 0.0
    assert c.lookup_many([(ns, keys)]) is None  # asked hello: an older daemon, no frame
    assert bytes([p.BIN_MAGIC]) not in second.received
