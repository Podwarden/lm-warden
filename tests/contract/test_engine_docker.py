"""Docker engines (LMW_CONTRACT_TARGET=lmw; the module skips on python), against a fake daemon.

A real model load and unload through the HTTP API with ``VW_ENGINE_DRIVER=docker``, against
the fake Docker daemon (tests/fakes/fake_docker.py) in real-process mode: the container's
``vllm`` runs on this host as the fake engine (tests/contract/fake_engine_shim.py), bound to
127.0.0.1 on the engine's port. lmw drives the daemon. What the daemon is asked and what the
API shows are what the Python driver gave, except the one accepted text change (a daemon
error's ``last_error``).

The warden dials the engine by its container name; the server runs behind
``EngineNameProxy`` (tests/contract/conftest.py), which forwards that name to 127.0.0.1, so
loads go all the way to ``loaded`` with no product change.
"""

from __future__ import annotations

import os
import signal
import time
from collections.abc import Callable, Iterator
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import httpx
import pytest

from tests.contract.conftest import (
    DOCKER_ENGINE_IMAGE,
    ENGINE_NAME_PREFIX,
    EngineNameProxy,
    EngineServer,
    contract_target,
    docker_engine_env,
    needs_lmw,
    start_engine_server,
)
from tests.contract.fake_engine_shim import set_knobs, write_shim
from tests.contract.test_engine_spawn import (
    SENTINEL,
    UNLOAD_GRACE_S,
    Engines,
    FakeModel,
    _alive,
    _pids_running,
    _wait,
)
from tests.fakes.fake_docker import FakeDocker

pytestmark = needs_lmw

#: docker-py's ``parse_bytes("16g")``: the default VLLM_ENGINE_SHM_SIZE.
SHM_16G = 17179869184
HF_CACHE_BIND = "vllm-warden-hfcache:/root/.cache/huggingface:rw"
#: lmw's exit-time stop line, for one engine.
STOPPING_ONE = b"lmw: stopping 1 engine(s) still running"


class DockerEngines(Engines):
    """``Engines`` on a docker engine server: unpinned rows (the image's ``vllm`` runs),
    each test's engine a fresh shim the fake daemon runs for ``vllm``."""

    def __init__(self, es: EngineServer, fake: FakeDocker, proxy: EngineNameProxy) -> None:
        super().__init__(es)
        self.fake = fake
        self.proxy = proxy
        self.shims: list[Path] = []

    def docker_model(self, **knobs: Any) -> tuple[FakeModel, Path]:
        """A ``pulled`` row whose next container runs a fresh shim with ``knobs``."""
        m = self.model(shim=False)
        shim, knob_file = write_shim(self.es.engines_root / "docker", m.name)
        set_knobs(knob_file, **knobs)
        self.shims.append(shim)
        self.fake.commands["vllm"] = [str(shim)]
        return m, shim

    def name(self, m: FakeModel) -> str:
        return f"{ENGINE_NAME_PREFIX}{m.id}"

    def container_pid(self, m: FakeModel, shim: Path) -> int:
        """The pid of the process the fake daemon runs for ``m``'s container."""
        pids: list[int] = _wait(lambda: _pids_running(str(shim)), f"the engine of {m.name}", 10.0)
        assert len(pids) == 1, pids
        return pids[0]

    def cleanup(self) -> None:
        super().cleanup()
        for shim in self.shims:
            for pid in _pids_running(str(shim)):
                try:
                    os.killpg(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass


@pytest.fixture
def engines(
    docker_engine_server: EngineServer,
    fake_docker: FakeDocker,
    engine_name_proxy: EngineNameProxy,
) -> Iterator[DockerEngines]:
    e = DockerEngines(docker_engine_server, fake_docker, engine_name_proxy)
    try:
        yield e
    finally:
        e.cleanup()
        fake_docker.fail = {}
        fake_docker.images = None
        fake_docker.pull_delay = 0.0


def _since(fake: FakeDocker, mark: int) -> list[dict[str, Any]]:
    return fake.requests[mark:]


def _calls(reqs: list[dict[str, Any]], method: str, suffix: str) -> list[dict[str, Any]]:
    """Requests to ``<method> /v1.xx<suffix>`` (no query)."""
    return [r for r in reqs if r["method"] == method and r["path"].endswith(suffix)]


def _index(reqs: list[dict[str, Any]], method: str, suffix: str) -> int:
    for i, r in enumerate(reqs):
        if r["method"] == method and r["path"].endswith(suffix):
            return i
    raise AssertionError(f"no {method} ...{suffix} in {[(r['method'], r['path']) for r in reqs]}")


# --- tests -------------------------------------------------------------------------------


def test_docker_load_and_unload(engines: DockerEngines) -> None:
    fake = engines.fake
    m, shim = engines.docker_model()
    name = engines.name(m)
    # A leftover container of that name (a teardown that failed) is removed first.
    leftover = fake.add_leftover(name)
    mark = len(fake.requests)

    port = engines.load(m)
    reqs = _since(fake, mark)
    cid = fake.container_id(name)
    assert cid is not None and cid != leftover

    probe = _index(reqs, "GET", f"/containers/{name}/json")
    remove = _index(reqs, "DELETE", f"/containers/{leftover}")
    create = _index(reqs, "POST", "/containers/create")
    start = _index(reqs, "POST", f"/containers/{cid}/start")
    inspect_after_start = [
        i for i, r in enumerate(reqs) if i > start and r["path"].endswith(f"/containers/{cid}/json")
    ]
    assert probe < remove < create < start, [(r["method"], r["path"]) for r in reqs]
    assert inspect_after_start, "no inspect after start (the pid poll)"
    assert reqs[remove]["query"] == [["v", "False"], ["link", "False"], ["force", "True"]]
    assert reqs[create]["query"] == [["name", name]]

    body = reqs[create]["body"]
    assert body["Image"] == DOCKER_ENGINE_IMAGE
    assert body["Entrypoint"] == ["vllm"]
    assert body["Cmd"][0] == "serve"
    assert body["Labels"] == {"vllm-warden.model_id": m.id}
    assert body["ExposedPorts"] == {f"{port}/tcp": {}}
    assert body["Volumes"] == {"/root/.cache/huggingface": {}}
    assert "CUDA_VISIBLE_DEVICES=0" in body["Env"]
    assert "NetworkingConfig" not in body
    host = body["HostConfig"]
    assert host["Binds"] == [HF_CACHE_BIND]
    # Published on loopback only; the warden reaches the engine by its container name.
    assert host["PortBindings"] == {f"{port}/tcp": [{"HostIp": "127.0.0.1", "HostPort": str(port)}]}
    assert host["ShmSize"] == SHM_16G
    assert host["IpcMode"] == "private"
    assert host["CapDrop"] == ["ALL"]
    assert host["SecurityOpt"] == ["no-new-privileges"]
    assert "CapAdd" not in host and "Privileged" not in host
    assert host["NetworkMode"] == "default"
    assert host["DeviceRequests"] == [
        {"Driver": "", "Count": 0, "DeviceIDs": ["0"], "Capabilities": [["gpu"]], "Options": {}}
    ]
    # The warden reached the engine by its container name (health and warmup probes).
    assert name in engines.proxy.hosts

    pid = engines.container_pid(m, shim)
    start_line = f"fake engine {m.name}: listening on"
    lines = engines.backlog(m, lambda ls: any(start_line in line for line in ls))
    assert SENTINEL.match(lines[0]), lines[:3]
    assert any(start_line in line for line in lines[1:]), lines

    mark = len(fake.requests)
    engines.unload(m)
    engines.wait_status(m, "pulled")
    reqs = _since(fake, mark)
    stop = _index(reqs, "POST", f"/containers/{cid}/stop")
    assert reqs[stop]["query"] == [["t", "30"]]
    removed = [i for i, r in enumerate(reqs) if r["method"] == "DELETE" and r["path"].endswith(cid)]
    assert removed and removed[0] > stop, [(r["method"], r["path"]) for r in reqs]
    assert reqs[removed[0]]["query"] == [["v", "False"], ["link", "False"], ["force", "True"]]
    assert fake.container_id(name) is None
    _wait(lambda: not _alive(pid), f"engine {pid} to be gone", 5.0)


def test_docker_spawn_pulls_missing_image(engines: DockerEngines) -> None:
    # Review Focus 1: the image is not present, so it is pulled, then created.
    fake = engines.fake
    m, _ = engines.docker_model()
    fake.images = set()
    mark = len(fake.requests)

    engines.load(m)
    reqs = _since(fake, mark)
    creates = _calls(reqs, "POST", "/containers/create")
    assert len(creates) == 2, [(r["method"], r["path"]) for r in reqs]
    assert [r["response"]["status"] for r in creates] == [404, 201]
    pull = _index(reqs, "POST", "/images/create")
    assert reqs[pull]["query"] == [["tag", "1"], ["fromImage", "fake/engine"]]
    assert reqs.index(creates[0]) < pull < reqs.index(creates[1])
    assert fake.images == {DOCKER_ENGINE_IMAGE}

    engines.unload(m)
    engines.wait_status(m, "pulled")


#: Longer than the 30 s the app's lmw client once allowed a docker spawn (a pull included).
SLOW_PULL_S = 35.0


def test_docker_spawn_waits_out_a_slow_pull(engines: DockerEngines) -> None:
    # A large image pulls for minutes. docker-py's pull has no timeout, and behind lmw the
    # app's spawn call has none either: the load waits for the pull, then loads.
    fake = engines.fake
    m, _ = engines.docker_model()
    fake.images = set()
    fake.pull_delay = SLOW_PULL_S
    mark = len(fake.requests)

    engines.start_load(m)
    row = engines.wait_status(m, "loaded", "failed", timeout_s=SLOW_PULL_S + 30.0)
    assert row["status"] == "loaded", row.get("last_error")
    reqs = _since(fake, mark)
    pulls = _calls(reqs, "POST", "/images/create")
    assert len(pulls) == 1, [(r["method"], r["path"]) for r in reqs]
    assert pulls[0]["response"]["delay_s"] == SLOW_PULL_S
    assert len(_calls(reqs, "POST", "/containers/create")) == 2
    assert fake.images == {DOCKER_ENGINE_IMAGE}

    engines.unload(m)
    engines.wait_status(m, "pulled")


def test_docker_create_error_reaches_last_error(engines: DockerEngines) -> None:
    fake = engines.fake
    m, _ = engines.docker_model()
    message = "contract: no space left on device"
    fake.fail = {"container_create": {"status": 500, "message": message}}
    engines.start_load(m)
    first = engines.wait_status(m, "failed")["last_error"]
    assert message in first, first
    # The accepted text change: the status and the daemon's message, no request URL.
    assert f"docker: 500 {message}" in first, first

    # The failed spawn released its GPU claim and port: with the daemon fixed, it loads.
    fake.fail = {}
    engines.load(m)
    engines.unload(m)
    engines.wait_status(m, "pulled")


def test_docker_engine_exit_code(engines: DockerEngines) -> None:
    # The container exits 3: its wait's StatusCode is the run's code.
    m, _ = engines.docker_model(exit_code=3)
    port = engines.load(m)
    try:
        httpx.post(
            f"http://127.0.0.1:{port}/v1/completions",
            params={"mode": "exit"},
            json={"model": m.name, "prompt": "bye"},
            timeout=5.0,
        )
    except httpx.HTTPError:
        pass  # it exits mid-request
    row = engines.wait_status(m, "failed", timeout_s=15.0)
    assert row["last_error"].endswith("(rc=3)"), row["last_error"]


#: The pull a force unload catches the load in.
CANCELLED_PULL_S = 5.0


def test_docker_force_unload_mid_spawn_leaves_no_engine(engines: DockerEngines) -> None:
    # A load force-unloaded while its engine is still being spawned (mid-pull). The unload
    # waits for the spawn in flight (the supervisor holds one lock across a load, on both
    # targets), then stops what it started: no container and no engine process is left,
    # and the port and the GPU are free for the next load.
    fake = engines.fake
    m, shim = engines.docker_model()
    fake.images = set()
    fake.pull_delay = CANCELLED_PULL_S
    mark = len(fake.requests)
    port = engines.start_load(m)
    assert fake.wait_until(lambda f: _calls(_since(f, mark), "POST", "/images/create"), 10.0)
    engines.unload(m, force=True)
    engines.wait_status(m, "pulled", timeout_s=CANCELLED_PULL_S + 60)

    reqs = _since(fake, mark)
    created = [
        r["response"]["body"]["Id"]
        for r in _calls(reqs, "POST", "/containers/create")
        if r["response"]["status"] == 201
    ]
    removed = {r["path"].rsplit("/", 1)[-1] for r in reqs if r["method"] == "DELETE"}
    assert set(created) <= removed, [(r["method"], r["path"]) for r in reqs]
    assert fake.container_id(engines.name(m)) is None
    _wait(lambda: _pids_running(str(shim)) == [], "the cancelled engine to be gone", 10.0)

    fake.pull_delay = 0.0
    n, _ = engines.docker_model()
    assert engines.load(n) == port
    engines.unload(n)
    engines.wait_status(n, "pulled")
    assert engines.row(m)["status"] == "pulled"
    assert _pids_running(str(shim)) == []


@pytest.fixture
def own_docker_engine_server(
    tmp_path_factory: pytest.TempPathFactory,
    fake_docker: FakeDocker,
    engine_name_proxy: EngineNameProxy,
) -> Iterator[Callable[..., DockerEngines]]:
    """``own_docker_engine_server(**extra_env)``: a fresh docker engine server of the
    test's own, against the module's fake daemon."""
    with ExitStack() as stack:
        made: list[DockerEngines] = []

        def start(**extra_env: str) -> DockerEngines:
            env = {**docker_engine_env(fake_docker, engine_name_proxy), **extra_env}
            es = stack.enter_context(start_engine_server(contract_target(), tmp_path_factory, env))
            made.append(DockerEngines(es, fake_docker, engine_name_proxy))
            return made[-1]

        try:
            yield start
        finally:
            for e in made:
                e.cleanup()


def test_docker_engines_stopped_when_lmw_stops(
    own_docker_engine_server: Callable[..., DockerEngines],
) -> None:
    # lmw's exit stops the engine containers it started (they used to outlive the warden).
    engines = own_docker_engine_server()
    fake = engines.fake
    lmw = engines.es.server
    m, shim = engines.docker_model()
    engines.load(m)
    pid = engines.container_pid(m, shim)
    cid = fake.container_id(engines.name(m))
    assert cid is not None
    mark = len(fake.requests)

    started = time.monotonic()
    lmw.proc.send_signal(signal.SIGTERM)
    code = lmw.proc.wait(timeout=UNLOAD_GRACE_S + 15)
    log = lmw.log.read_bytes()
    assert code == 0, log[-2000:].decode(errors="replace")
    assert time.monotonic() - started < UNLOAD_GRACE_S, "the engine took the whole grace"
    assert STOPPING_ONE in log, log[-2000:].decode(errors="replace")

    reqs = _since(fake, mark)
    stop = _index(reqs, "POST", f"/containers/{cid}/stop")
    assert reqs[stop]["query"] == [["t", "30"]]
    remove = _index(reqs, "DELETE", f"/containers/{cid}")
    assert remove > stop
    assert reqs[remove]["query"] == [["v", "False"], ["link", "False"], ["force", "True"]]
    assert fake.container_id(engines.name(m)) is None
    assert not _alive(pid)


def test_docker_load_over_tcp(
    tmp_path_factory: pytest.TempPathFactory, engine_name_proxy: EngineNameProxy
) -> None:
    # The same load against a daemon reached as DOCKER_HOST=tcp://127.0.0.1:<port> (the
    # contract environment's NO_PROXY keeps it direct); docker-py speaks TCP too, so both
    # targets must pass.
    with FakeDocker(real_process=True, tcp=True) as fake:
        assert fake.base_url.startswith("tcp://127.0.0.1:")
        env = docker_engine_env(fake, engine_name_proxy)
        assert env["DOCKER_HOST"] == fake.base_url
        with start_engine_server(contract_target(), tmp_path_factory, env) as es:
            engines = DockerEngines(es, fake, engine_name_proxy)
            try:
                m, _ = engines.docker_model()
                name = engines.name(m)
                engines.load(m)
                reqs = fake.requests
                probe = _index(reqs, "GET", f"/containers/{name}/json")
                create = _index(reqs, "POST", "/containers/create")
                cid = fake.container_id(name)
                assert cid is not None
                start = _index(reqs, "POST", f"/containers/{cid}/start")
                assert probe < create < start, [(r["method"], r["path"]) for r in reqs]
                assert engines.row(m)["status"] == "loaded"

                engines.unload(m)
                engines.wait_status(m, "pulled")
                assert fake.container_id(name) is None
            finally:
                engines.cleanup()
