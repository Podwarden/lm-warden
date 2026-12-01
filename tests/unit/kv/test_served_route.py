"""GET /api/admin/prompt-lens/served: the tier split of finished requests, for Prompt Lens's badge."""

from __future__ import annotations

import time

from tests.unit.kv.test_live import _ready
from tests.unit.kv.test_usage import _history, _tiers

URL = "/api/admin/prompt-lens/served"


def _row(i: str, **kw):
    return {"id": i * 32, "finished_at": time.time() - 5, "prompt_tokens": 2231, **kw}


def test_rows_with_a_store_load_a_gpu_only_hit_and_unknown_sources(tmp_data_dir, client):
    db_path, _p, admin = _ready(client, tmp_data_dir, kv_store="ram+nvme")
    _history(
        db_path,
        [
            _row(
                "a", **_tiers(None, 0, 2240), load_s=1.73
            ),  # loaded 2,240 tokens from SSD, no cached figure
            _row("b", **_tiers(2231, 0, 0), cached_tokens=2231),  # a VRAM hit
            _row("c", **_tiers(None, None, None)),  # sources unknown
        ],
    )
    ids = ",".join(x * 32 for x in "abc") + "," + "z" * 32
    r = client.get(URL, params={"ids": ids}, headers=admin)
    assert r.status_code == 200, r.text
    got = r.json()["served"]
    assert set(got) == {x * 32 for x in "abc"}  # an id with no row yet is simply absent
    assert got["a" * 32] == {
        "prompt_tokens": 2231, "cached_tokens": None, "served_gpu_tokens": None,
        "served_ram_tokens": 0, "served_nvme_tokens": 2240, "load_s": 1.73,
    }  # fmt: skip
    assert got["b" * 32]["served_gpu_tokens"] == 2231 and got["b" * 32]["load_s"] is None
    c = got["c" * 32]
    assert (
        c["served_gpu_tokens"] is None
        and c["served_ram_tokens"] is None
        and c["served_nvme_tokens"] is None
    )


def test_admin_only_and_bounded(tmp_data_dir, client):
    db_path, _p, admin = _ready(client, tmp_data_dir, kv_store="ram")
    assert client.get(URL, params={"ids": "x"}).status_code in (401, 403)
    many = ",".join(f"{i:032d}" for i in range(150))
    _history(db_path, [_row(f"{i % 10}") for i in range(1)])
    assert (
        client.get(URL, params={"ids": many}, headers=admin).status_code == 200
    )  # extra ids are ignored, not an error
    assert client.get(URL, params={"ids": ""}, headers=admin).status_code == 422
