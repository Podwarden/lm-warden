"""Engine modules on lmw's internal API (lmw target only; Python has no such API).

lmw is started with a bundled module root of its own holding the ``strata-like`` fixture,
and the test asks ``GET /internal/v1/modules`` with the per-boot secret the app child was
given (read from the child's /proc environ, as the same user).
"""

from __future__ import annotations

import hashlib
import platform
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest

from tests.contract.conftest import REPO, Server, contract_target, start_server
from tests.contract.test_engine_spawn import _app_pid

FIXTURES = REPO / "lmw" / "tests" / "fixtures" / "modules"


@pytest.fixture
def modules_lmw(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Server]:
    if contract_target() != "lmw":
        pytest.skip("lmw target only")
    bundled = tmp_path_factory.mktemp("modules").resolve()
    # The fixture asks for an NVIDIA card (compute capability 8.0) on x86_64; the test host
    # has neither, so it asks for what any host offers.
    arch = "aarch64" if platform.machine() in ("aarch64", "arm64") else "x86_64"
    text = (FIXTURES / "strata-like" / "engine.toml").read_text()
    text = text.replace('accelerator = "nvidia"', 'accelerator = "cpu"')
    # A compute capability applies to NVIDIA targets only.
    text = text.replace('min_compute_capability = "8.0"\n', "")
    text = text.replace('arch = "x86_64"', f'arch = "{arch}"')
    (bundled / "strata-like").mkdir()
    (bundled / "strata-like" / "engine.toml").write_text(text)
    # The program must be a file inside the module dir.
    (bundled / "strata-like" / "bin").mkdir()
    program = bundled / "strata-like" / "bin" / "strata-server"
    program.write_bytes((FIXTURES / "strata-like" / "bin" / "strata-server").read_bytes())
    program.chmod(0o755)
    with start_server("lmw", tmp_path_factory, {"VW_MODULES_BUNDLED_DIR": str(bundled)}) as s:
        yield s


def _internal(lmw: Server) -> tuple[str, dict[str, str]]:
    raw = Path(f"/proc/{_app_pid(lmw.proc.pid)}/environ").read_bytes()
    env = dict(e.split("=", 1) for e in raw.decode().split("\0") if "=" in e)
    return env["LMW_INTERNAL_URL"], {"Authorization": f"Bearer {env['LMW_INTERNAL_SECRET']}"}


def test_modules_lists_the_bundled_fixture(modules_lmw: Server) -> None:
    url, auth = _internal(modules_lmw)
    r = httpx.get(f"{url}/internal/v1/modules", headers=auth, timeout=10.0)
    assert r.status_code == 200, r.text
    body: dict[str, Any] = r.json()
    assert body["invalid"] == []
    assert body["generation"] == 1
    assert len(body["instance"]) == 32
    assert body["allow_unsigned"] is False
    (entry,) = body["valid"]
    assert entry["id"] == "strata-like"
    assert entry["version"] == "0.1.0"
    assert entry["prerelease"] is False
    assert entry["source"] == "bundled"
    assert entry["launch"] == "template"
    assert entry["form"] == "folder"
    assert entry["content_hash"].startswith("sha256:")
    # The peer-comparison hash, recomputed from the documented recipe.
    line = f"{entry['id']}\t{entry['version']}\t{entry['content_hash']}\n"
    assert body["content_hash"] == "sha256:" + hashlib.sha256(line.encode()).hexdigest()

    # No secret, no answer.
    assert httpx.get(f"{url}/internal/v1/modules", timeout=10.0).status_code == 401
