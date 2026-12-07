"""``GET /api/kv/metrics``: the Prometheus text exposition of the store's stats."""

from __future__ import annotations

import re
from typing import Any

import pytest

from app.kv import metrics
from app.kv import warm as warm_mod
from tests.conftest import seed_admin_token
from tests.unit.kv.test_live import _ready
from tests.unit.kv.test_usage import NK, _stats

SAMPLE = re.compile(
    r"^(?P<name>[a-zA-Z_:][a-zA-Z0-9_:]*)(?P<labels>\{[^}]*\})? (?P<value>-?[0-9.e+\-]+|NaN)$"
)
LABEL = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)="((?:[^"\\]|\\.)*)"')


def parse(text: str) -> dict[str, list[tuple[dict[str, str], float]]]:
    """A strict reader of the text format: every line is HELP, TYPE or a sample; a family's
    HELP and TYPE come once, before its samples; names follow the conventions."""
    fams: dict[str, list[tuple[dict[str, str], float]]] = {}
    types: dict[str, str] = {}
    helped: set[str] = set()
    assert text.endswith("\n")
    for line in text.splitlines():
        if line.startswith("# HELP "):
            name = line.split()[2]
            assert name not in helped, f"HELP twice for {name}"
            helped.add(name)
        elif line.startswith("# TYPE "):
            _, _, name, kind = line.split()
            assert name in helped and name not in types
            assert kind in ("counter", "gauge")
            types[name] = kind
        else:
            m = SAMPLE.match(line)
            assert m, f"not a sample: {line!r}"
            name = m["name"]
            assert name in types, f"{name} has no TYPE before its samples"
            labels = dict(LABEL.findall(m["labels"] or ""))
            if m["labels"]:
                assert LABEL.sub("", m["labels"][1:-1]).replace(",", "") == ""
            fams.setdefault(name, []).append((labels, float(m["value"])))
    for name, kind in types.items():
        assert name.startswith("lmw_kv_")
        if kind == "counter":
            assert name.endswith("_total"), name
    return fams


def _stats_full() -> dict[str, Any]:
    st = _stats(NK)
    st.update(
        {
            "lookups": {
                "queries": 10,
                "queries_hit": 7,
                "blocks_asked": 100,
                "blocks_ram": 40,
                "blocks_nvme": 20,
                "blocks_untiered": 0,
            },  # fmt: skip
            "calibration": {
                "loaded": {"decisions": 5, "ram_tokens": 1000, "nvme_tokens": 500},
                "skipped": {
                    "ram": {"decisions": 1, "tokens": 64},
                    "nvme": {"decisions": 2, "tokens": 640},
                },
            },
            "timings": {
                "ops": {
                    "begin_load": {"count": 9},
                    "begin_saves": {"count": 30},
                    "a_future_op": {"count": 4},
                }
            },  # fmt: skip
            "watermark": {
                "ram_passes": 3,
                "nvme_passes": 1,
                "ram_evicted": 12,
                "nvme_freed_bytes": 999,
            },
            "prefetch": {
                "queued": 4,
                "promoted": 3,
                "already_ram": 1,
                "refused_no_room": 0,
                "failed": 0,
            },
            "pins": {
                "ram_bytes": 300,
                "nvme_bytes": 0,
                "ram_blocks": 3,
                "nvme_blocks": 0,
                "ram_limit_bytes": 1000,
                "nvme_limit_bytes": 5000,
                "requests": 6,
                "expired": 2,
            },  # fmt: skip
            "compress": {
                "codec": "zstd",
                "blocks": 3,
                "raw_record_bytes": 3000,
                "stored_record_bytes": 1500,
            },
            "shadow": {
                "lookups": 8,
                "lookups_missed": 3,
                "matched_tokens": 100,
                "hypothetical_tokens": 400,
                "resumable_tokens_missed": 300,
            },  # fmt: skip
            "losses": {"evicted_not_durable": 2.0, "save_refused_noslot": 1.0},
            "reuse": {"nvme_bytes_written": 5, "nvme_bytes_read": 7},
            "dead_bytes": {"ram": 1, "nvme": 2},
            "nvme_cap_effective_bytes": 9000,
        }
    )
    return st


def test_every_line_parses_and_the_figures_are_the_stats() -> None:
    fam = parse(
        metrics.render(
            _stats_full(), engines={"m1": {"state": "on"}, "m2": {"state": "reattaching"}}
        )
    )
    one = lambda n, **lab: [v for lb, v in fam[n] if lb == lab]  # noqa: E731
    assert one("lmw_kv_up") == [1.0]
    assert one("lmw_kv_tier_used_bytes", tier="ram") == [600.0]
    assert one("lmw_kv_tier_used_bytes", tier="nvme") == [5000.0]
    assert one("lmw_kv_tier_capacity_bytes", tier="nvme") == [9000.0]
    assert one("lmw_kv_evictions_total", tier="ram") == [4.0]
    assert one("lmw_kv_lookup_blocks_total", result="ram_hit") == [40.0]
    assert one("lmw_kv_lookup_blocks_total", result="miss") == [40.0]  # 100 asked, 60 found
    assert one("lmw_kv_lookup_queries_total", result="miss") == [3.0]
    assert one("lmw_kv_loaded_tokens_total", tier="nvme") == [500.0]
    assert one("lmw_kv_skipped_load_tokens_total", tier="nvme") == [640.0]
    assert one("lmw_kv_ops_total", op="begin_load") == [9.0]
    assert one("lmw_kv_ops_total", op="other") == [4.0]  # an op this file does not know
    assert one("lmw_kv_watermark_passes_total", tier="ram") == [3.0]
    assert one("lmw_kv_prefetch_total", result="promoted") == [3.0]
    assert one("lmw_kv_pinned_bytes", tier="ram") == [300.0]
    assert one("lmw_kv_pin_events_total", event="expired") == [2.0]
    assert one("lmw_kv_compress_ratio", codec="zstd") == [2.0]
    assert one("lmw_kv_shadow_tokens_total", kind="missed") == [300.0]
    assert one("lmw_kv_engines", state="reattaching") == [1.0]
    assert one("lmw_kv_engines", state="on") == [1.0]
    assert one("lmw_kv_losses_total", kind="evicted_not_durable") == [2.0]


def test_without_a_daemon_only_up_and_the_engines_are_reported() -> None:
    fam = parse(metrics.render(None, engines={"m1": {"state": "off_until_reload"}}))
    assert set(fam) == {"lmw_kv_up", "lmw_kv_engines"}
    assert fam["lmw_kv_up"] == [({}, 0.0)]


def test_an_older_daemon_with_fewer_figures_still_renders() -> None:
    fam = parse(
        metrics.render(
            {"ram_bytes": 10, "ram_used": 5, "nvme_used": 0, "blocks": 1, "policy": "lru"}
        )
    )
    assert "lmw_kv_tier_used_bytes" in fam and "lmw_kv_pinned_bytes" not in fam
    assert "lmw_kv_compress_ratio" not in fam  # a ratio is never invented


def test_labels_are_bounded_whatever_the_store_holds() -> None:
    """The output has the same series for 3 tenants as for 3,000 and never names one."""
    small = _stats_full()
    big = _stats_full()
    big["by_tenant"] = {f"{i:032x}": {"ram_bytes": i, "reuse": {"x": 1}} for i in range(3000)}
    big["by_model"] = {f"{i:032x}": {"owners": [f"row-{i}"], "tenants": {}} for i in range(500)}
    big["by_namespace"] = {f"{i:064x}": {"model": "m", "role": "attention"} for i in range(500)}
    big["timings"]["ops"].update({f"op_{i}": {"count": 1} for i in range(500)})
    a, b = metrics.render(small), metrics.render(big)
    series = lambda t: [ln.rsplit(" ", 1)[0] for ln in t.splitlines()]  # noqa: E731
    assert series(a) == series(b)  # the same series; only the unknown ops' sum moved
    assert not re.search(r"[0-9a-f]{32}", b)  # no tenant tag, model tag or key anywhere
    labels = {k for fam in parse(b).values() for lab, _ in fam for k in lab}
    assert labels == {
        "tier",
        "result",
        "op",
        "kind",
        "event",
        "state",
        "codec",
        "policy",
        "direction",
    }


def test_label_values_are_escaped_and_odd_numbers_are_dropped() -> None:
    assert metrics._esc('a"b\\c\nd') == 'a\\"b\\\\c\\nd'
    bad = _stats_full()
    bad["ram_used"] = float("nan")
    bad["nvme_used"] = float("inf")
    bad["blocks"] = "many"
    fam = parse(metrics.render(bad))
    assert "lmw_kv_tier_used_bytes" not in fam and "lmw_kv_blocks" not in fam


def test_the_warm_counts_of_the_api_are_in_it() -> None:
    fam = parse(metrics.render(_stats_full(), warm_counts={"requests": 4, "errors": 1}))
    got = {lab["result"]: v for lab, v in fam["lmw_kv_warm_requests_total"]}
    assert got == {"requests": 4.0, "errors": 1.0}
    assert set(warm_mod.COUNTS) >= {"requests", "errors", "unknown_session", "refused"}


# ---- the route ---------------------------------------------------------------------------


def test_the_route_serves_text_to_an_admin_and_nobody_else(tmp_data_dir: Any, client: Any) -> None:
    db_path, plain, admin = _ready(client, tmp_data_dir, reply=_stats_full(), kv_store="ram")
    assert client.get("/api/kv/metrics").status_code in (401, 403)
    assert client.get(
        "/api/kv/metrics", headers={"Authorization": f"Bearer {plain}"}
    ).status_code in (401, 403)
    r = client.get("/api/kv/metrics", headers=admin)
    assert r.status_code == 200 and r.headers["content-type"].startswith(
        "text/plain; version=0.0.4"
    )
    assert parse(r.text)["lmw_kv_up"] == [({}, 1.0)]
    _id, vwa = seed_admin_token(db_path)  # a scrape's credential
    r = client.get("/api/kv/metrics", headers={"Authorization": f"Bearer {vwa}"})
    assert r.status_code == 200 and "lmw_kv_tier_used_bytes" in r.text


def test_the_route_with_no_daemon_says_so(tmp_data_dir: Any, client: Any) -> None:
    _db, _plain, admin = _ready(client, tmp_data_dir, reply=None, kv_store="ram")
    r = client.get("/api/kv/metrics", headers=admin)
    assert (
        r.status_code == 200 and "lmw_kv_up 0" in r.text and "lmw_kv_tier_used_bytes" not in r.text
    )


@pytest.mark.parametrize("fn", [metrics.render])
def test_render_never_raises_on_junk(fn: Any) -> None:
    for junk in (
        {},
        {"timings": 5, "pins": [], "lookups": "x", "calibration": {"loaded": 1}},
        {"policy": 3},
    ):
        parse(fn(junk))
