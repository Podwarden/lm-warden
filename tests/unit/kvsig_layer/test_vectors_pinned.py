"""kvsig's published openai.chat vectors, run through LM Warden's own call path.

The vectors are kvsig's (``tools/sync_kvsig_vectors.py`` copies them byte for byte
from a kvsig checkout; the manifest's SHA-256 per file is re-checked here, so a
hand edit fails). Each is canonicalised with ``app.kvsig_layer.canonicalize`` and
hashed with ``app.kvsig_layer.ids.ids_for`` (the shared id cache included), and the
ids must equal the vector's, under the published test keys. A kvsig bump that
changes an id breaks this test, which is the point: ids are persisted.

Backend-agnostic: it runs against whichever kvsig backend is active.
"""

from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path
from typing import Any

import kvsig
import pytest

from app.cache_obs import canonical as chain_caps
from app.kvsig_layer.canonical import canonicalize
from app.kvsig_layer.ids import ids_for, reply_ids

ROOT = Path(__file__).parent / "vectors" / "v1"
MANIFEST = json.loads((ROOT / "manifest.json").read_text())
KEYS = {k["epoch"]: kvsig.Key(k["epoch"], bytes.fromhex(k["key_hex"])) for k in MANIFEST["keys"]}


def _vectors() -> list[dict[str, Any]]:
    return [json.loads((ROOT / e["path"]).read_text()) for e in MANIFEST["files"]]


VECTORS = _vectors()
#: A vector that carries wire bytes (duplicate keys, lone surrogates) tests the
#: HOST's JSON parser, which here is the proxy's, not kvsig: out of this path.
BODY_VECTORS = [v for v in VECTORS if v["input"] is not None and v["level"] <= 3]


def test_the_vendored_vectors_are_the_manifests() -> None:
    assert MANIFEST["spec"] == kvsig.SPEC_LABEL == "kvsig/1"
    assert MANIFEST["loose"] == "loose/1" and MANIFEST["revision"] == "0.1"
    assert (
        MANIFEST["count"] == len(MANIFEST["files"]) == len(list((ROOT / "openai.chat").iterdir()))
    )
    for e in MANIFEST["files"]:
        assert hashlib.sha256((ROOT / e["path"]).read_bytes()).hexdigest() == e["sha256"], e["path"]


def _scope(v: dict[str, Any]) -> bytes:
    s = v.get("scope")
    return base64.b64decode(s["scope_b64"]) if s else b""


def _check_ids(got: kvsig.Ids, want: dict[str, Any], what: str) -> None:
    assert got.head == want["head"], what
    assert got.sys == want["sys"] and got.tools == want["tools"], what
    assert list(got.msgs) == want["msgs"] and list(got.nodes) == want["nodes"], what
    assert got.loose_head == want["loose_head"], what
    assert got.loose_sys == want["loose_sys"] and got.loose_tools == want["loose_tools"], what
    assert list(got.loose_msgs) == want["loose_msgs"], what
    assert list(got.loose_nodes) == want["loose_nodes"], what
    assert got.conv == want["conv"], what


@pytest.mark.parametrize("v", BODY_VECTORS, ids=lambda v: v["id"])
def test_ids_equal_the_vectors(v: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    max_bytes = (v.get("options") or {}).get("max_bytes")
    if max_bytes is not None:
        monkeypatch.setattr(chain_caps, "MAX_CHAIN_BYTES", max_bytes)
    canon = canonicalize(v["input"])
    exp = v["expect"]
    if exp["none"]:
        assert canon is None
        return
    assert canon is not None
    assert canon.stateful == exp["stateful"]
    scope = _scope(v)
    for epoch, key in KEYS.items():
        want = exp["keys"][str(epoch)]
        got = ids_for(canon, key, scope)
        assert got.epoch == epoch
        if exp["stateful"]:
            assert got.nodes == () and got.conv is None
        else:
            _check_ids(got, want, f"{v['id']} key {epoch}")
        # warm (the layer's shared cache, hit a second time), a fresh cache and
        # no cache at all give the same ids
        assert ids_for(canon, key, scope) == got
        assert kvsig.ids(canon, key, scope, cache=kvsig.IdCache()) == got
        assert kvsig.ids(canon, key, scope) == got


REPLY_VECTORS = [v for v in BODY_VECTORS if v.get("reply")]


@pytest.mark.parametrize("v", REPLY_VECTORS, ids=lambda v: v["id"])
def test_reply_ids_equal_the_vectors_and_link_to_the_request(v: dict[str, Any]) -> None:
    r = v["reply"]
    msg = r["response"]["choices"][0]["message"]
    canon = canonicalize(v["input"])
    assert canon is not None
    for epoch, key in KEYS.items():
        got = reply_ids(msg, key, _scope(v))
        assert got is not None
        assert got.loose_msg == r["keys"][str(epoch)]["loose_msg"]
        ids = ids_for(canon, key, _scope(v))
        assert got.loose_msg == ids.loose_msgs[r["matches_msg_index"]]
        if r["exact"]:
            assert got.msg == r["keys"][str(epoch)]["msg"] == ids.msgs[r["matches_msg_index"]]
