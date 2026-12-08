"""The built image: lmw is the front door, the web UI is inside it, Python runs behind it.

Runs against an image named by LMW_IMAGE (skipped without it), through the docker CLI
only: the container is started without published ports or GPUs, and every HTTP request
is made from inside it (``docker exec ... python3``), so the checks need nothing on the
host but docker and pytest. Stdlib only, and no conftest: run it with

    LMW_IMAGE=<image> python3 -m pytest --noconftest -p no:cacheprovider -m image \\
        tests/contract/test_image.py
"""

from __future__ import annotations

import json
import os
import re
import secrets
import subprocess
import time
from collections.abc import Iterator
from typing import Any

import pytest

pytestmark = pytest.mark.image

IMAGE = os.environ.get("LMW_IMAGE", "")
READY_TIMEOUT_S = 300.0

# The UI's own headers (lmw/src/webui.rs UI_HEADERS, frontend/src/lib/security-headers.ts).
UI_HEADERS = {
    "x-content-type-options": "nosniff",
    "referrer-policy": "strict-origin-when-cross-origin",
    "x-frame-options": "DENY",
    "content-security-policy": "frame-ancestors 'none'; base-uri 'self'; object-src 'none'",
    "permissions-policy": (
        "accelerometer=(), camera=(), geolocation=(), gyroscope=(), magnetometer=(), "
        "microphone=(), payment=(), usb=(), browsing-topics=()"
    ),
}
IMMUTABLE = "public, max-age=31536000, immutable"
# The compile options that change what a migration does: the same set as
# tests/contract/test_migrations_parity.py (not imported: that module needs the app).
BEHAVIOUR_OPTIONS = {
    "DEFAULT_RECURSIVE_TRIGGERS",
    "ENABLE_MATH_FUNCTIONS",
    "ENABLE_UPDATE_DELETE_LIMIT",
    "ALLOW_ROWID_IN_VIEW",
    "DQS",
}

# One request from inside the container: no redirects followed, the status, the
# headers (lower-cased) and the body as text, as JSON on stdout.
_FETCH = r"""
import json, sys, urllib.error, urllib.request
class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a, **k):
        return None
req = urllib.request.Request("http://127.0.0.1:8080" + sys.argv[1], method=sys.argv[2])
try:
    r = urllib.request.build_opener(NoRedirect).open(req, timeout=10)
    status, headers, body = r.status, r.headers, r.read()
except urllib.error.HTTPError as e:
    status, headers, body = e.code, e.headers, e.read()
print(json.dumps({"status": status, "headers": {k.lower(): v for k, v in headers.items()},
                  "body": body.decode("utf-8", "replace")}))
"""

_PY_SQLITE = (
    "import json, sqlite3; c = sqlite3.connect(':memory:'); "
    "print(json.dumps([sqlite3.sqlite_version, [r[0] for r in c.execute('PRAGMA compile_options')]]))"
)


def _docker(
    *args: str, check: bool = True, timeout: float = 60
) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(["docker", *args], capture_output=True, text=True, timeout=timeout)
    if check and proc.returncode != 0:
        raise AssertionError(f"docker {' '.join(args)} exited {proc.returncode}: {proc.stderr}")
    return proc


def _logs(cid: str) -> str:
    p = _docker("logs", "--tail", "200", cid, check=False)
    return (p.stdout + p.stderr)[-8000:]


@pytest.fixture(scope="module")
def container() -> Iterator[str]:
    if not IMAGE:
        pytest.skip("LMW_IMAGE is unset")
    cid = _docker(
        "run", "-d", "-e", f"VW_COOKIE_SECRET={secrets.token_hex(24)}", IMAGE, timeout=300
    ).stdout.strip()
    try:
        deadline = time.monotonic() + READY_TIMEOUT_S
        while True:
            running = _docker("inspect", "-f", "{{.State.Running}}", cid).stdout.strip()
            if running != "true":
                raise AssertionError(f"container exited before it was healthy:\n{_logs(cid)}")
            p = _docker("exec", cid, "python3", "-c", _FETCH, "/healthz", "GET", check=False)
            if p.returncode == 0 and json.loads(p.stdout)["status"] == 200:
                break
            if time.monotonic() > deadline:
                raise AssertionError(f"not healthy in {READY_TIMEOUT_S}s:\n{_logs(cid)}")
            time.sleep(1)
        yield cid
    finally:
        _docker("rm", "-f", "-v", cid, check=False)


def fetch(cid: str, path: str, method: str = "GET") -> dict[str, Any]:
    p = _docker("exec", cid, "python3", "-c", _FETCH, path, method)
    result: dict[str, Any] = json.loads(p.stdout)
    return result


def test_healthz(container: str) -> None:
    assert fetch(container, "/healthz")["status"] == 200


def test_ui_is_served_with_the_ui_headers(container: str) -> None:
    r = fetch(container, "/ui/")
    assert r["status"] == 200, r
    assert r["headers"]["content-type"].startswith("text/html")
    for name, value in UI_HEADERS.items():
        assert r["headers"][name] == value, name
    assert 'http-equiv="Content-Security-Policy"' in r["body"]
    # The bookmark redirects and the /ui/healthz alias are the front door's too.
    assert fetch(container, "/ui")["status"] == 307
    assert fetch(container, "/ui/healthz")["status"] == 200


def test_ui_build_assets_are_immutable(container: str) -> None:
    page = fetch(container, "/ui/")["body"]
    assets = re.findall(r'"(/ui/_next/static/[^"?#]+\.js)"', page)
    assert assets, "no /ui/_next/static/*.js reference in /ui/"
    r = fetch(container, assets[0])
    assert r["status"] == 200
    assert r["headers"]["cache-control"] == IMMUTABLE
    assert "cache-control" not in fetch(container, "/ui/")["headers"]


def test_lmw_version_is_the_release(container: str) -> None:
    env = json.loads(_docker("image", "inspect", "-f", "{{json .Config.Env}}", IMAGE).stdout)
    release = dict(e.split("=", 1) for e in env)["VW_BUILD_VERSION"]
    out = _docker("exec", container, "lmw", "--version").stdout.strip()
    assert re.fullmatch(rf"lmw \d+\.\d+\.\d+ \({re.escape(release)}\)", out), out


def test_process_tree_is_tini_lmw_uvicorn(container: str) -> None:
    rows = _docker("top", container, "-eo", "pid,ppid,args").stdout.splitlines()[1:]
    procs = []
    for row in rows:
        pid, ppid, args = row.split(None, 2)
        procs.append((pid, ppid, args))
    lmw = [p for p in procs if p[2].split()[0].endswith("lmw")]
    assert len(lmw) == 1, procs
    uvicorn = [p for p in procs if "uvicorn app.main:app" in p[2]]
    assert uvicorn, procs
    assert all(u[1] == lmw[0][0] for u in uvicorn), procs
    parent = [p for p in procs if p[0] == lmw[0][1]]
    assert parent and "tini" in parent[0][2], procs


def test_lmw_links_resolve_on_the_base(container: str) -> None:
    for binary in ("/usr/local/bin/lmw", "/usr/local/bin/lmw-migrate"):
        out = _docker("exec", container, "ldd", binary).stdout
        assert "not found" not in out, out
        assert "libsqlite3.so.0" in out, out


def test_lmw_does_not_link_nvml(container: str) -> None:
    """lmw owns the GPU probe but must start on a host with no NVIDIA driver: NVML
    (libnvidia-ml.so.1) is dlopened at the first probe, never a link-time dependency."""
    out = _docker("exec", container, "ldd", "/usr/local/bin/lmw").stdout
    assert "libnvidia-ml" not in out, out


def test_same_sqlite_as_python(container: str) -> None:
    """tests/contract/test_migrations_parity.py::test_same_sqlite_as_python, in the image."""
    version, *options = _docker(
        "exec", container, "lmw-migrate", "--sqlite-info"
    ).stdout.splitlines()
    py_version, py_options = json.loads(
        _docker("exec", container, "python3", "-c", _PY_SQLITE).stdout
    )

    def behaviour(opts: list[str]) -> set[str]:
        return {o for o in opts if o.split("=", 1)[0] in BEHAVIOUR_OPTIONS}

    assert version == py_version
    assert behaviour(options) == behaviour(py_options)


def test_bundled_modules_in_image(container: str) -> None:
    """The vLLM and llama.cpp manifests lmw reads (VW_MODULES_BUNDLED_DIR's default root).

    MLX runs on Apple silicon only, so the image does not carry it."""
    out = _docker(
        "exec", container, "sh", "-c", "ls /usr/share/lm-warden/modules/*/engine.toml"
    ).stdout.split()
    assert out == [f"/usr/share/lm-warden/modules/{m}/engine.toml" for m in ("llamacpp", "vllm")]
    assert (
        _docker(
            "exec", container, "test", "-e", "/usr/share/lm-warden/modules/mlx", check=False
        ).returncode
        != 0
    )
