"""Network key file and LM Warden's calls into kvsig ids.

The id rules (canonical form, labels, loose profile) are kvsig's and are pinned
by its vectors (``test_vectors_pinned.py``); these tests cover what LM Warden adds
around them: the key file, the scope from ``cache_salt``, the id cache and the
reply ids.
"""

import errno
import os
import stat
from pathlib import Path

import kvsig
import pytest

from app.kvsig_layer.canonical import canonicalize
from app.kvsig_layer.ids import (
    ID_CACHE,
    ID_CACHE_MAX,
    Ids,
    head_part_ids,
    ids_for,
    reply_ids,
    scope_salt,
)
from app.kvsig_layer.keys import (
    KEY_EPOCH,
    FileKeyProvider,
    NetworkKey,
    load_or_create_network_key,
)

KEY = NetworkKey(1, b"k" * 32)


def _body(*texts: str, system: str = "be brief") -> dict:
    msgs = [{"role": "system", "content": system}]
    for i, t in enumerate(texts):
        msgs.append({"role": "user" if i % 2 == 0 else "assistant", "content": t})
    return {"messages": msgs}


def _canon(*texts: str, system: str = "be brief"):
    c = canonicalize(_body(*texts, system=system))
    assert c is not None
    return c


def test_key_file_created_0600_and_reused(tmp_path: Path) -> None:
    db = tmp_path / "vllm-warden.db"
    k1 = load_or_create_network_key(db)
    f = tmp_path / "kvsig_network_key"  # lmw_kv reads the same file
    assert f.read_text().splitlines()[0] == "v1:" + k1.secret.hex()
    assert stat.S_IMODE(f.stat().st_mode) == 0o600
    assert k1.epoch == KEY_EPOCH == 2 and len(k1.secret) == 32
    assert load_or_create_network_key(db) == k1


def test_an_existing_epoch_1_key_file_keeps_its_secret_under_the_new_epoch(tmp_path: Path) -> None:
    """The deploy case: the file written by the kvsig era is the same secret, so the
    KV tier (which reads it too) keeps its block keys; only the epoch byte moves."""
    db = tmp_path / "vllm-warden.db"
    (tmp_path / "kvsig_network_key").write_text("v1:" + "ab" * 32 + "\n")
    k = load_or_create_network_key(db)
    assert k.secret == bytes.fromhex("ab" * 32) and k.epoch == 2
    ring = FileKeyProvider(db).ring()
    assert ring.current == k and ring.accepted == ()


def test_key_file_corrupt_or_empty_raises(tmp_path: Path) -> None:
    db = tmp_path / "vllm-warden.db"
    f = tmp_path / "kvsig_network_key"
    f.write_text("")
    with pytest.raises(RuntimeError, match="kvsig_network_key"):
        load_or_create_network_key(db)
    f.write_text("v1:nothex\n")
    with pytest.raises(RuntimeError, match="kvsig_network_key"):
        load_or_create_network_key(db)


def test_ids_stable_hex_34_and_carry_the_key_epoch() -> None:
    a = ids_for(_canon("hi", "yo"), KEY, b"")
    b = ids_for(_canon("hi", "yo"), KEY, b"")
    assert a == b and a.epoch == 1
    allids = [a.head, a.loose_head, *a.msgs, *a.nodes, *a.loose_msgs, *a.loose_nodes]
    assert all(len(i) == 34 and bytes.fromhex(i)[0] == 1 for i in allids)
    assert len(a.msgs) == len(a.nodes) == 2
    prod = ids_for(_canon("hi"), NetworkKey(KEY_EPOCH, b"p" * 32), b"")
    assert prod.head.startswith("02") and prod.epoch == KEY_EPOCH


def test_different_key_changes_every_id() -> None:
    a = ids_for(_canon("hi", "yo"), KEY, b"")
    b = ids_for(_canon("hi", "yo"), NetworkKey(1, b"z" * 32), b"")
    assert not set(a.msgs + a.nodes + (a.head,)) & set(b.msgs + b.nodes + (b.head,))


def test_scope_salt_isolates_scopes() -> None:
    c = _canon("hi", "yo")
    a, b = ids_for(c, KEY, b""), ids_for(c, KEY, scope_salt({"cache_salt": "tenant"}))
    assert a.head != b.head and not set(a.msgs) & set(b.msgs) and not set(a.nodes) & set(b.nodes)
    assert scope_salt({}) == b"" and scope_salt({"cache_salt": ""}) == b""
    assert scope_salt({"cache_salt": 5}) == b""
    # the scope is kvsig's, not LM Warden's own digest
    assert scope_salt({"cache_salt": "x"}) == kvsig.scope_from(cache_salt="x")


def test_node_chain_extends_by_one_per_message() -> None:
    short = ids_for(_canon("a", "b"), KEY, b"")
    long = ids_for(_canon("a", "b", "c"), KEY, b"")
    assert long.nodes[:2] == short.nodes
    assert long.loose_nodes[:2] == short.loose_nodes
    assert len(long.nodes) == 3 and long.msgs[:2] == short.msgs
    assert len(set(long.nodes)) == 3


def test_rotation_window_accepts_both_epochs() -> None:
    c = _canon("hi", "yo")
    old, new = NetworkKey(1, b"a" * 32), NetworkKey(2, b"b" * 32)
    r = kvsig.ids_all_epochs(c, kvsig.KeyRing(new, (old,)), b"")
    assert r == {2: ids_for(c, new, b""), 1: ids_for(c, old, b"")}
    assert r[2].head.startswith("02") and r[1].head.startswith("01")


def test_conv_id_is_stable_across_turns_and_reminders() -> None:
    a = ids_for(_canon("hi", system="S <system-reminder>Mon</system-reminder>"), KEY, b"")
    b = ids_for(_canon("hi", "x", "y", system="S <system-reminder>Tue</system-reminder>"), KEY, b"")
    assert a.conv is not None and a.conv == b.conv and len(a.conv) == 34


def test_conv_id_differs_per_first_message_and_scope() -> None:
    a = ids_for(_canon("hi"), KEY, b"")
    b = ids_for(_canon("ho"), KEY, b"")
    assert a.conv != b.conv
    assert a.conv != ids_for(_canon("hi"), KEY, scope_salt({"cache_salt": "t"})).conv


def test_conv_id_none_without_body() -> None:
    assert ids_for(_canon(), KEY, b"").conv is None


def test_conv_id_survives_a_tool_added_mid_session() -> None:
    """kvsig builds the conversation id on the loose system messages, not the tools."""
    body = _body("hi")
    a = ids_for(canonicalize(body), KEY, b"")
    body["tools"] = [{"type": "function", "function": {"name": "ls", "parameters": {}}}]
    b = ids_for(canonicalize(body), KEY, b"")
    assert a.conv == b.conv and a.head != b.head and a.tools != b.tools


def test_head_part_ids_are_kvsigs_own() -> None:
    i = ids_for(_canon("hi"), KEY, b"")
    hp = head_part_ids(i)
    assert (hp.sys, hp.tools, hp.loose_sys, hp.loose_tools) == (
        i.sys,
        i.tools,
        i.loose_sys,
        i.loose_tools,
    )
    assert all(len(x) == 34 for x in (hp.sys, hp.tools, hp.loose_sys, hp.loose_tools))


def test_id_cache_is_exact_and_bounded() -> None:
    c = _canon("hi", "  yo\n", "more <system-reminder>r</system-reminder>")
    fresh = NetworkKey(1, os.urandom(32))  # a key no entry exists for: a cold cache
    n0 = len(ID_CACHE)
    cold = ids_for(c, fresh, b"")
    n1 = len(ID_CACHE)
    assert n1 > n0
    assert ids_for(c, fresh, b"") == cold and len(ID_CACHE) == n1  # warm == cold, no growth
    # a different key or scope never hits another's entries
    other = ids_for(c, NetworkKey(1, b"z" * 32), b"")
    assert set(other.loose_msgs).isdisjoint(cold.loose_msgs)
    salted = ids_for(c, fresh, b"s" * 32)
    assert set(salted.loose_nodes).isdisjoint(cold.loose_nodes)
    assert ID_CACHE_MAX == 65_536 and len(ID_CACHE) <= ID_CACHE_MAX


def test_reply_ids_equal_the_same_message_in_the_next_request() -> None:
    reply = {"role": "assistant", "content": "Paris."}
    r = reply_ids(reply, KEY, b"")
    assert r is not None
    nxt = ids_for(
        canonicalize(
            {
                "messages": [
                    {"role": "user", "content": "capital of France?"},
                    reply,
                    {"role": "user", "content": "and Spain?"},
                ]
            }
        ),
        KEY,
        b"",
    )
    assert r.msg == nxt.msgs[1] and r.loose_msg == nxt.loose_msgs[1]


def test_reply_ids_none_for_garbage() -> None:
    assert reply_ids("not a message", KEY, b"") is None  # type: ignore[arg-type]


def test_ids_is_the_kvsig_ids_type() -> None:
    assert Ids is kvsig.Ids


def test_key_wrong_length_binary_and_missing_dir_errors(tmp_path: Path) -> None:
    db = tmp_path / "vllm-warden.db"
    f = tmp_path / "kvsig_network_key"
    f.write_text("v1:" + "ab" * 16 + "\n")
    with pytest.raises(RuntimeError, match="kvsig_network_key"):
        load_or_create_network_key(db)
    f.write_bytes(b"\xff\xfe\x00\x80binary")
    with pytest.raises(RuntimeError, match="kvsig_network_key"):
        load_or_create_network_key(db)
    with pytest.raises(RuntimeError, match="data dir"):
        load_or_create_network_key(tmp_path / "nope" / "x.db")


def test_concurrent_first_start_agrees_and_leaves_no_tmp(tmp_path: Path) -> None:
    from concurrent.futures import ThreadPoolExecutor

    db = tmp_path / "vllm-warden.db"
    with ThreadPoolExecutor(16) as ex:
        keys = list(ex.map(lambda _: load_or_create_network_key(db), range(32)))
    assert len({k.secret for k in keys}) == 1
    assert load_or_create_network_key(db) == keys[0]
    assert [p.name for p in tmp_path.iterdir()] == ["kvsig_network_key"]


@pytest.mark.parametrize("exc", [PermissionError(1, "no"), OSError(errno.ENOTSUP, "no")])
def test_key_created_without_hard_links(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, exc: OSError
) -> None:
    def boom(*a, **k):
        raise exc

    monkeypatch.setattr(os, "link", boom)
    k = load_or_create_network_key(tmp_path / "vllm-warden.db")
    f = tmp_path / "kvsig_network_key"
    assert stat.S_IMODE(f.stat().st_mode) == 0o600
    assert [p.name for p in tmp_path.iterdir()] == ["kvsig_network_key"]
    assert load_or_create_network_key(tmp_path / "vllm-warden.db") == k


def test_concurrent_first_start_without_hard_links(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from concurrent.futures import ThreadPoolExecutor

    def boom(*a, **k):
        raise OSError(errno.EPERM, "no")

    monkeypatch.setattr(os, "link", boom)
    db = tmp_path / "vllm-warden.db"
    with ThreadPoolExecutor(16) as ex:
        keys = list(ex.map(lambda _: load_or_create_network_key(db), range(32)))
    assert len({k.secret for k in keys}) == 1
    assert [p.name for p in tmp_path.iterdir()] == ["kvsig_network_key"]
