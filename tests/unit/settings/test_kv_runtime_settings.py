"""Runtime settings of the KV store daemon: ``kv_store_nvme_marker`` and
``kv_store_nvme_allow_root_disk``."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.settings.routes_api import RUNTIME_KEYS
from tests.conftest import csrf_header, jwt_login, seed_admin_user

URL = "/api/settings/runtime"


@pytest.fixture
def auth(client: TestClient, tmp_data_dir: Path) -> dict[str, str]:
    seed_admin_user(tmp_data_dir / "vllm-warden.db", allowed_gpu_indices=[0])
    return {**jwt_login(client), **csrf_header(client)}


def test_the_marker_setting_is_a_warden_restart_key() -> None:
    assert RUNTIME_KEYS["kv_store_nvme_marker"] == "warden-restart"


@pytest.mark.parametrize("value", [True, False])
def test_the_marker_setting_accepts_a_boolean(client, auth, value):
    r = client.patch(URL, json={"kv_store_nvme_marker": value}, headers=auth)
    assert r.status_code == 200, r.text
    assert r.json()["requires_restart_kinds"] == ["warden-restart"]
    got = client.get(URL, headers=auth).json()
    assert str(got["kv_store_nvme_marker"]).lower() == str(value).lower()


@pytest.mark.parametrize("value", ["maybe", 2, [], None])
def test_the_marker_setting_refuses_anything_else(client, auth, value):
    r = client.patch(URL, json={"kv_store_nvme_marker": value}, headers=auth)
    assert r.status_code == 422, r.text
    assert "kv_store_nvme_marker" in r.text


# ---- kv_store_nvme_allow_root_disk (Ruling R17) ---------------------------------------


def test_the_root_disk_override_is_a_warden_restart_key() -> None:
    assert RUNTIME_KEYS["kv_store_nvme_allow_root_disk"] == "warden-restart"


@pytest.mark.parametrize("value", [True, False])
def test_the_root_disk_override_accepts_a_boolean(client, auth, value):
    r = client.patch(URL, json={"kv_store_nvme_allow_root_disk": value}, headers=auth)
    assert r.status_code == 200, r.text
    assert r.json()["requires_restart_kinds"] == ["warden-restart"]
    got = client.get(URL, headers=auth).json()
    assert str(got["kv_store_nvme_allow_root_disk"]).lower() == str(value).lower()


@pytest.mark.parametrize("value", ["maybe", 2, [], None])
def test_the_root_disk_override_refuses_anything_else(client, auth, value):
    r = client.patch(URL, json={"kv_store_nvme_allow_root_disk": value}, headers=auth)
    assert r.status_code == 422, r.text
    assert "kv_store_nvme_allow_root_disk" in r.text


# ---- watermarks ---------------------------------------------------------------------------

WM = ("kv_ram_high_pct", "kv_ram_low_pct", "kv_nvme_high_pct", "kv_nvme_low_pct")


@pytest.mark.parametrize("key", WM)
def test_the_watermark_settings_take_effect_without_a_restart(key: str) -> None:
    assert RUNTIME_KEYS[key] == "none"


def test_a_pair_of_watermarks_is_stored(client, auth):
    r = client.patch(URL, json={"kv_ram_high_pct": 95, "kv_ram_low_pct": 60}, headers=auth)
    assert r.status_code == 200, r.text
    assert r.json()["requires_restart_kinds"] == []
    got = client.get(URL, headers=auth).json()
    assert (str(got["kv_ram_high_pct"]), str(got["kv_ram_low_pct"])) == ("95", "60")


@pytest.mark.parametrize(
    "body",
    [
        {"kv_ram_high_pct": 49},
        {"kv_ram_high_pct": 101},
        {"kv_ram_low_pct": 0},
        {"kv_ram_low_pct": 100},
        {"kv_nvme_high_pct": "ninety"},
        {"kv_nvme_high_pct": True},
        {"kv_nvme_low_pct": None},
    ],
)
def test_out_of_range_watermarks_are_refused(client, auth, body):
    r = client.patch(URL, json=body, headers=auth)
    assert r.status_code == 422, r.text


def test_a_low_mark_at_or_above_the_high_one_is_refused_and_nothing_is_written(client, auth):
    # both in one request
    r = client.patch(URL, json={"kv_ram_high_pct": 70, "kv_ram_low_pct": 70}, headers=auth)
    assert r.status_code == 422 and "kv_ram_low_pct" in r.text
    # one against the default of the other (90 / 80): a high mark of 75 leaves 80 above it
    r = client.patch(URL, json={"kv_nvme_high_pct": 75}, headers=auth)
    assert r.status_code == 422, r.text
    # against the stored one
    assert client.patch(URL, json={"kv_nvme_low_pct": 40}, headers=auth).status_code == 200
    assert client.patch(URL, json={"kv_nvme_high_pct": 75}, headers=auth).status_code == 200
    r = client.patch(URL, json={"kv_nvme_low_pct": 75}, headers=auth)
    assert r.status_code == 422, r.text
    got = client.get(URL, headers=auth).json()
    assert str(got["kv_nvme_high_pct"]) == "75" and str(got["kv_nvme_low_pct"]) == "40"


def test_a_high_mark_of_100_switches_the_tier_off_whatever_the_low_one_is(client, auth):
    r = client.patch(URL, json={"kv_ram_high_pct": 100, "kv_ram_low_pct": 99}, headers=auth)
    assert r.status_code == 200, r.text


# ---- kv_store_compress: Enterprise only -------------------------------------------------


def test_the_community_build_has_no_compress_setting() -> None:
    assert "kv_store_compress" not in RUNTIME_KEYS


@pytest.mark.parametrize("value", ["off", "zstd"])
def test_a_patch_naming_it_is_a_clear_400(client, auth, value):
    r = client.patch(URL, json={"kv_store_compress": value}, headers=auth)
    assert r.status_code == 400, r.text
    assert "unknown keys" in r.text and "kv_store_compress" in r.text
