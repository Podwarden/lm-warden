"""Front-door contract: one server per session, either today's Python app or the lmw binary.

Only externally visible HTTP behaviour is tested, so the same suite runs against both targets
(LMW_CONTRACT_TARGET=python|lmw). Every directory env var is an absolute path.
"""

from __future__ import annotations

import json
import os
import random
import secrets
import socket
import subprocess
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx
import pytest

from tests.fakes.fake_docker import FakeDocker

REPO = Path(__file__).resolve().parents[2]
FIXTURE_DIR = Path(__file__).resolve().parent / "webui_fixture"
READY_TIMEOUT_S = 120.0
#: The fake nvidia-smi (tests/contract/bin/nvidia-smi), answering from a golden case.
FAKE_BIN_DIR = Path(__file__).resolve().parent / "bin"
GPU_CASES_DIR = REPO / "tests" / "fixtures" / "gpu_probe" / "cases"
GPU_EXPECTED_DIR = REPO / "tests" / "fixtures" / "gpu_probe" / "expected"
#: The case with no nvidia-smi at all: FAKE_BIN_DIR stays off PATH.
NO_SMI_CASE = "smi_absent"
#: Slice 1 is done: lmw owns the engines and the GPU and system facts, the Python app has no
#: runtime of its own. A module that loads engines or reads GPU facts carries this as its
#: ``pytestmark`` and skips on the python target.
NEEDS_LMW_REASON = "slice 1 is done: engines and GPU facts need lmw"
ADMIN_USERNAME = "contract-admin"
ADMIN_PASSWORD = "contract-password-0123"


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    for item in items:
        # test_image.py checks a built image (marker `image`), not a contract target.
        if item.get_closest_marker("image") is not None:
            continue
        if Path(str(item.fspath)).parent == Path(__file__).resolve().parent:
            item.add_marker(pytest.mark.contract)


#: The server's ports come from here: below the kernel's ephemeral range (32768-60999) and
#: clear of lmw's engine pool (10000-10999), so no port-0 bind (lmw's internal API and child,
#: a client socket) can take one between the probe and the server's own bind.
PORT_BAND = (20000, 30999)
#: A boot that still loses its port ("Address already in use") is relaunched, this many in all.
BOOT_ATTEMPTS = 3


def _band_port() -> int:
    rng = random.SystemRandom()
    while True:
        port = rng.randint(*PORT_BAND)
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", port))
            except OSError:
                continue
        return port


def _stop(proc: subprocess.Popen[bytes]) -> None:
    proc.terminate()
    try:
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


def _wait_healthy(base_url: str, proc: subprocess.Popen[bytes], log: Path) -> None:
    deadline = time.monotonic() + READY_TIMEOUT_S
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited with {proc.returncode}:\n{log.read_text()[-4000:]}")
        try:
            if httpx.get(f"{base_url}/healthz", timeout=2.0).status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(0.25)
    raise RuntimeError(f"server not healthy in {READY_TIMEOUT_S}s:\n{log.read_text()[-4000:]}")


@dataclass(frozen=True)
class Server:
    """A running contract target: its base URL, its process and its combined output."""

    which: str
    base_url: str
    proc: subprocess.Popen[bytes]
    log: Path
    #: LM_SETUP_CODE, when the harness set one (gpu_server does).
    setup_code: str | None = None
    #: LMW_FAKE_GPU_LOG: where the fake nvidia-smi records its callers (gpu_server sets it).
    fake_gpu_log: Path | None = None
    #: VW_DATA_DIR.
    data_dir: Path | None = None
    #: VW_COOKIE_SECRET: the key of the values the app hashes with HMAC (kvsig_sess_ref, say).
    cookie_secret: str | None = None


def contract_target() -> str:
    which = os.environ.get("LMW_CONTRACT_TARGET", "python")
    if which not in ("python", "lmw"):
        raise pytest.UsageError(f"LMW_CONTRACT_TARGET must be python or lmw, not {which!r}")
    return which


#: The slice-1 modules (engines and GPU facts) run on the lmw target only.
needs_lmw = pytest.mark.skipif(contract_target() != "lmw", reason=NEEDS_LMW_REASON)


@contextmanager
def start_server(
    which: str,
    tmp_path_factory: pytest.TempPathFactory,
    extra_env: dict[str, str] | None = None,
    seed: Callable[[Path], None] | None = None,
) -> Iterator[Server]:
    """Starts the target on a port of ``PORT_BAND`` with a fresh data dir and ``extra_env`` on top of
    the harness's own environment; stops it on exit. ``seed`` is called with the data dir
    before the server starts (to place files the server reads at boot)."""
    lmw_bin = os.environ.get("LMW_BIN")
    if which == "lmw" and not lmw_bin:
        pytest.skip("LMW_CONTRACT_TARGET=lmw but LMW_BIN is unset")

    data_dir = tmp_path_factory.mktemp("data").resolve()
    log = tmp_path_factory.mktemp("log") / "server.log"
    env = {
        # The app reads its whole configuration from VW_*: a stray one in the caller's
        # environment (VW_MAX_REQUEST_BODY_MB, say) would change what the suite pins.
        **{k: v for k, v in os.environ.items() if not k.startswith("VW_")},
        "VW_DATA_DIR": str(data_dir),
        "VW_COOKIE_SECRET": secrets.token_hex(24),
        "VW_WEBUI_DIR": str(FIXTURE_DIR),
        # The app's default (/root/.cache/huggingface) is not writable by the non-root test user.
        "VW_HF_CACHE_DIR": str(tmp_path_factory.mktemp("hf").resolve()),
    }
    if which == "lmw":
        env.update(
            {
                "LMW_SQL_DIR": str(REPO / "app" / "db" / "sql"),
                "LMW_PYTHON_CMD": "python -m uvicorn app.main:app",
            }
        )
    env.update(extra_env or {})
    if seed is not None:
        seed(data_dir)
    for attempt in range(1, BOOT_ATTEMPTS + 1):
        port = _band_port()
        if which == "python":
            # --no-proxy-headers: in Docker the app's peer is Caddy's container address, which
            # uvicorn does not trust for X-Forwarded-*; from the test client's loopback it would.
            # lmw passes the same flag to its child (lmw/src/child.rs).
            cmd = ["python", "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1"]
            cmd += ["--port", str(port), "--no-proxy-headers"]
        else:
            assert lmw_bin is not None
            cmd = [lmw_bin]
            env["VW_LISTEN"] = f"127.0.0.1:{port}"
            env["LMW_CHILD_PORT"] = str(_band_port())
        with log.open("ab") as out:
            start = out.tell()
            if attempt > 1:
                out.write(f"===== contract: boot attempt {attempt}, port {port} =====\n".encode())
                out.flush()
            proc = subprocess.Popen(cmd, cwd=REPO, env=env, stdout=out, stderr=subprocess.STDOUT)
        try:
            _wait_healthy(f"http://127.0.0.1:{port}", proc, log)
        except BaseException as e:
            # Any exit from the wait (a KeyboardInterrupt too) stops the server: a leaked lmw
            # keeps its child and engines, and an engine left on port 10000 fails the next run.
            _stop(proc)
            if isinstance(e, RuntimeError):
                tail = log.read_bytes()[start:].decode(errors="replace").lower()
                if attempt < BOOT_ATTEMPTS and "address already in use" in tail:
                    continue
            raise
        break
    base_url = f"http://127.0.0.1:{port}"
    try:
        yield Server(
            which=which,
            base_url=base_url,
            proc=proc,
            log=log,
            setup_code=env.get("LM_SETUP_CODE"),
            fake_gpu_log=Path(env["LMW_FAKE_GPU_LOG"]) if "LMW_FAKE_GPU_LOG" in env else None,
            data_dir=Path(env["VW_DATA_DIR"]),
            cookie_secret=env["VW_COOKIE_SECRET"],
        )
    finally:
        _stop(proc)


@pytest.fixture(scope="session")
def server(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Server]:
    with start_server(contract_target(), tmp_path_factory) as s:
        yield s


@pytest.fixture
def own_lmw(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Server]:
    """A fresh lmw of the test's own, for a test that kills or stops it (lmw target only)."""
    if contract_target() != "lmw":
        pytest.skip("lmw target only")
    with start_server("lmw", tmp_path_factory) as s:
        yield s


@pytest.fixture(scope="session")
def target(server: Server) -> str:
    return server.base_url


@pytest.fixture(scope="session")
def client(target: str) -> Iterator[httpx.Client]:
    with httpx.Client(base_url=target, follow_redirects=False, timeout=60.0) as c:
        yield c


def gpu_case(name: str) -> dict[str, Any]:
    """tests/fixtures/gpu_probe/cases/<name>.json."""
    case: dict[str, Any] = json.loads((GPU_CASES_DIR / f"{name}.json").read_text())
    return case


def gpu_expected(name: str) -> dict[str, Any]:
    """tests/fixtures/gpu_probe/expected/<name>.json: what Python answers for the case."""
    expected: dict[str, Any] = json.loads((GPU_EXPECTED_DIR / f"{name}.json").read_text())
    return expected


def gpu_case_env(name: str) -> dict[str, str]:
    """The environment that makes a server (and its nvidia-smi) answer as the golden case:
    the fake nvidia-smi first on PATH (left off for ``smi_absent``), the case it reads, and
    the case's probe mode. lmw inherits PATH, so its child Python does too; behind lmw the
    child never runs nvidia-smi for the probe, so that is harmless."""
    path = os.environ.get("PATH", "")
    if name != NO_SMI_CASE:
        path = f"{FAKE_BIN_DIR}{os.pathsep}{path}"
    return {
        "PATH": path,
        "LMW_FAKE_GPU_CASE": name,
        "VW_GPU_PROBE": gpu_case(name)["probe_mode"],
    }


GpuServerFactory = Callable[..., Server]


@pytest.fixture(scope="module")
def gpu_server(tmp_path_factory: pytest.TempPathFactory) -> Iterator[GpuServerFactory]:
    """``gpu_server(case, bootstrap_admin=False)``: a server of the contract target whose
    GPU probe answers as the golden ``case``, on a fresh data dir with ``LM_SETUP_CODE``
    set. One per (case, bootstrap_admin) for the module; all stopped at its end.

    ``bootstrap_admin=True`` creates the admin from LM_BOOTSTRAP_ADMIN_* at boot (the
    wizard is then closed): the only way to an admin on a host with no GPU, where the
    wizard's GPU step cannot be completed."""
    which = contract_target()
    servers: dict[tuple[str, bool], Server] = {}
    with ExitStack() as stack:

        def start(case: str, bootstrap_admin: bool = False) -> Server:
            key = (case, bootstrap_admin)
            if key not in servers:
                env = {
                    **gpu_case_env(case),
                    "LM_SETUP_CODE": secrets.token_hex(16),
                    "LMW_FAKE_GPU_LOG": str(tmp_path_factory.mktemp("smi") / "callers"),
                }
                if bootstrap_admin:
                    env["LM_BOOTSTRAP_ADMIN_USERNAME"] = ADMIN_USERNAME
                    env["LM_BOOTSTRAP_ADMIN_PASSWORD"] = ADMIN_PASSWORD
                servers[key] = stack.enter_context(start_server(which, tmp_path_factory, env))
            return servers[key]

        yield start


def fake_gpu_callers(server: Server) -> list[int]:
    """The parent pid of every fake nvidia-smi run so far for ``server``."""
    assert server.fake_gpu_log is not None, "not a gpu_server"
    if not server.fake_gpu_log.exists():
        return []
    return [int(line) for line in server.fake_gpu_log.read_text().split()]


def admin_headers(server: Server) -> dict[str, str]:
    """``Authorization`` for the admin, through the HTTP API only: completes the setup
    wizard when it is open (every detected GPU allowed, no HF token), then signs in.

    No cookie jar (plain ``httpx`` calls), so the CSRF layer stands aside as it does for
    any API client."""
    base = server.base_url
    state = httpx.get(f"{base}/api/setup/state", timeout=30.0).json()
    if not state["done"]:
        code = {"X-Setup-Code": server.setup_code or ""}

        def post(step: str, body: dict[str, Any]) -> None:
            r = httpx.post(f"{base}/api/setup/{step}", json=body, headers=code, timeout=60.0)
            assert r.status_code == 200, (step, r.status_code, r.text)

        post("welcome", {})
        gpus = httpx.get(f"{base}/api/setup/gpus", headers=code, timeout=60.0).json()
        if not gpus:
            raise AssertionError(
                "the setup wizard needs a GPU; start the server with bootstrap_admin=True"
            )
        post("gpus", {"allowed_gpu_indices": [g["index"] for g in gpus]})
        post("hf_token", {"hf_token": None})
        post("admin", {"username": ADMIN_USERNAME, "password": ADMIN_PASSWORD})
    r = httpx.post(
        f"{base}/api/auth/login",
        json={"username": ADMIN_USERNAME, "password": ADMIN_PASSWORD},
        timeout=30.0,
    )
    assert r.status_code == 200, (r.status_code, r.text)
    return {"Authorization": f"Bearer {r.json()['access_token']}"}


#: The golden GPU case an engine server runs on: two cards, through the fake nvidia-smi.
ENGINE_GPU_CASE = "two_cards_smi"


@dataclass(frozen=True)
class EngineServer:
    """A contract target that can load the fake engine (tests/contract/fake_engine_shim.py):
    bundled engine installs under ``engines_root``, a model cache at ``hf_cache`` that the
    tests fake snapshots into, and the admin's ``headers``."""

    server: Server
    engines_root: Path
    hf_cache: Path
    headers: dict[str, str]
    #: VW_ADMIN_PASSWORD's value: in the server's environment, never in an engine's.
    canary: str


@contextmanager
def start_engine_server(
    which: str,
    tmp_path_factory: pytest.TempPathFactory,
    extra_env: dict[str, str] | None = None,
    seed: Callable[[Path], None] | None = None,
) -> Iterator[EngineServer]:
    """``start_server`` on the two-card case, set up for engine loads, admin signed in."""
    engines_root = tmp_path_factory.mktemp("engines").resolve()
    hf_cache = tmp_path_factory.mktemp("hf").resolve()
    canary = "contract-canary-" + secrets.token_hex(8)
    env = {
        **gpu_case_env(ENGINE_GPU_CASE),
        "LM_SETUP_CODE": secrets.token_hex(16),
        "VW_ENGINES_ROOT": str(engines_root),
        "VW_HF_CACHE_DIR": str(hf_cache),
        # A pull of a snapshot faked into the cache: offline, huggingface_hub answers
        # from disk (the pull worker inherits the app's environment).
        "HF_HUB_OFFLINE": "1",
        # No automatic restart of an engine a test killed on purpose, and no in-run log
        # rotation tick (one at boot, then hourly) racing the rotation test.
        "VW_WATCHDOG_ENABLED": "0",
        "VW_WATCHDOG_INTERVAL_S": "3600",
        # Unused by the app: a secret-shaped canary the engine env must not carry.
        "VW_ADMIN_PASSWORD": canary,
        **(extra_env or {}),
    }
    with start_server(which, tmp_path_factory, env, seed) as server:
        yield EngineServer(server, engines_root, hf_cache, admin_headers(server), canary)


@pytest.fixture(scope="module")
def engine_server(tmp_path_factory: pytest.TempPathFactory) -> Iterator[EngineServer]:
    """One engine server of the contract target for the module."""
    with start_engine_server(contract_target(), tmp_path_factory) as s:
        yield s


# --- the docker engine driver, against the fake daemon ------------------------------------

#: The engine image the docker engine servers run (VLLM_ENGINE_IMAGE).
DOCKER_ENGINE_IMAGE = "fake/engine:1"
#: The docker engine's container name prefix (app/runtime/engine/lmw_driver.py, lmw/src/engine/docker/run.rs).
ENGINE_NAME_PREFIX = "vllm-warden-engine-"


class EngineNameProxy:
    """How the warden reaches a docker engine in the contract environment, with no
    product change and no root.

    The warden dials a docker engine by its container name
    (``http://vllm-warden-engine-<id>:<port>/...``: the health probe and the warmup
    probe), a name only Docker's DNS resolves. The fake daemon runs the engine on this
    host, bound to 127.0.0.1 on the engine's port, so the engine server runs with
    ``HTTP_PROXY`` pointing here (``NO_PROXY`` keeps loopback direct): those probes use
    httpx's default ``trust_env``, so they come here as absolute-form requests, and this
    forwards a request for a container name to 127.0.0.1 on the same port. Any other host
    gets a 502. ``hosts`` records every host asked for, so a test can show the warden
    dialled the container name."""

    def __init__(self) -> None:
        self._sock = socket.socket()
        self._sock.bind(("127.0.0.1", 0))
        self._sock.listen(64)
        self.port = int(self._sock.getsockname()[1])
        self.hosts: list[str] = []
        self._lock = threading.Lock()
        threading.Thread(target=self._serve, name="engine-name-proxy", daemon=True).start()

    @property
    def env(self) -> dict[str, str]:
        url = f"http://127.0.0.1:{self.port}"
        no_proxy = "127.0.0.1,localhost"
        return {"HTTP_PROXY": url, "http_proxy": url, "NO_PROXY": no_proxy, "no_proxy": no_proxy}

    def close(self) -> None:
        self._sock.close()

    def _serve(self) -> None:
        while True:
            try:
                conn, _ = self._sock.accept()
            except OSError:
                return
            threading.Thread(target=self._handle, args=(conn,), daemon=True).start()

    def _handle(self, conn: socket.socket) -> None:
        with conn:
            conn.settimeout(30.0)
            rfile = conn.makefile("rb")
            try:
                method, url, version = rfile.readline().decode("latin-1").split()
                headers: list[tuple[str, str]] = []
                while (line := rfile.readline().decode("latin-1").rstrip("\r\n")) != "":
                    name, _, value = line.partition(":")
                    headers.append((name.strip(), value.strip()))
                length = int(next((v for k, v in headers if k.lower() == "content-length"), 0))
                body = rfile.read(length) if length else b""
            except (OSError, ValueError):
                return
            target = urlsplit(url)
            host = target.hostname or ""
            with self._lock:
                self.hosts.append(host)
            if not host.startswith(ENGINE_NAME_PREFIX) or target.port is None:
                conn.sendall(b"HTTP/1.1 502 Bad Gateway\r\nContent-Length: 0\r\n\r\n")
                return
            path = target.path or "/"
            if target.query:
                path += "?" + target.query
            drop = {"connection", "proxy-connection", "keep-alive"}
            head = f"{method} {path} {version}\r\n" + "".join(
                f"{k}: {v}\r\n" for k, v in headers if k.lower() not in drop
            )
            head += "Connection: close\r\n\r\n"
            try:
                upstream = socket.create_connection(("127.0.0.1", target.port), timeout=30.0)
            except OSError:
                conn.sendall(b"HTTP/1.1 502 Bad Gateway\r\nContent-Length: 0\r\n\r\n")
                return
            with upstream:
                try:
                    upstream.sendall(head.encode("latin-1") + body)
                    while data := upstream.recv(65536):
                        conn.sendall(data)
                except OSError:
                    return


@pytest.fixture(scope="module")
def engine_name_proxy() -> Iterator[EngineNameProxy]:
    proxy = EngineNameProxy()
    try:
        yield proxy
    finally:
        proxy.close()


@pytest.fixture(scope="module")
def fake_docker() -> Iterator[FakeDocker]:
    """The fake Docker daemon (tests/fakes/fake_docker.py) in real-process mode: a
    container's process runs on this host. A test maps the image's ``vllm`` to its
    engine shim through ``fake_docker.commands``."""
    with FakeDocker(real_process=True) as fake:
        yield fake


def docker_engine_env(fake: FakeDocker, proxy: EngineNameProxy) -> dict[str, str]:
    """The environment of an engine server on the docker driver, against ``fake``."""
    return {
        "VW_ENGINE_DRIVER": "docker",
        "DOCKER_HOST": fake.base_url,
        "VLLM_ENGINE_IMAGE": DOCKER_ENGINE_IMAGE,
        # No docker network: the fake has none, and the create body then carries
        # NetworkMode "default" and no NetworkingConfig.
        "VW_ENGINE_NETWORK": "",
        **proxy.env,
    }


@pytest.fixture(scope="module")
def docker_engine_server(
    tmp_path_factory: pytest.TempPathFactory,
    fake_docker: FakeDocker,
    engine_name_proxy: EngineNameProxy,
) -> Iterator[EngineServer]:
    """One engine server of the contract target on the docker driver for the module."""
    env = docker_engine_env(fake_docker, engine_name_proxy)
    with start_engine_server(contract_target(), tmp_path_factory, env) as s:
        yield s
