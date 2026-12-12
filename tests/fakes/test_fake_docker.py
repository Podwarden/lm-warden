"""The fake Docker daemon speaks enough of the Engine API for docker-py 7.1.0.

These pin the fake itself (tests/fakes/fake_docker.py); the golden traces in
tests/fixtures/docker_driver/ are recorded through it, and lmw's contract tests
use its real-process mode.
"""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path

import docker
import pytest
from docker.errors import APIError, ImageNotFound, NotFound

from tests.fakes.fake_docker import FakeDocker


@pytest.fixture
def fake():
    with FakeDocker(images=["img:1"]) as f:
        yield f


def _client(fake: FakeDocker) -> docker.DockerClient:
    return docker.DockerClient(base_url=fake.base_url)


def test_version_negotiates_the_reported_api_version(fake):
    client = _client(fake)
    assert client.version()["ApiVersion"] == "1.44"
    # docker-py asked for the version unversioned at construction, then versioned.
    assert [(r["method"], r["path"]) for r in fake.requests] == [
        ("GET", "/version"),
        ("GET", "/v1.44/version"),
    ]


def test_api_version_is_configurable():
    with FakeDocker(api_version="1.41") as f:
        _client(f).ping()
        assert f.requests[-1]["path"] == "/v1.41/_ping"


def test_requests_record_query_pairs_in_order_and_json_body(fake):
    client = _client(fake)
    c = client.containers.run("img:1", ["a", "b"], name="n1", detach=True, environment={"K": "V"})
    create = next(r for r in fake.requests if r["path"].endswith("/containers/create"))
    assert create["method"] == "POST"
    assert create["query"] == [["name", "n1"]]
    assert create["body"]["Image"] == "img:1"
    assert create["body"]["Cmd"] == ["a", "b"]
    assert create["body"]["Env"] == ["K=V"]
    c.remove(force=True)
    delete = fake.requests[-1]
    assert delete["method"] == "DELETE"
    assert delete["query"] == [["v", "False"], ["link", "False"], ["force", "True"]]
    assert delete["body"] is None


def test_headers_and_answers_are_recorded(fake):
    client = _client(fake)
    c = client.containers.run("img:1", "x", name="n1", detach=True)
    fake.wait_until(lambda f: f.all_answered)
    reqs = fake.requests
    create = next(r for r in reqs if r["path"].endswith("/containers/create"))
    # Content-Type only for a request with a body; no registry auth without a config.
    assert create["headers"] == {"Content-Type": "application/json"}
    assert create["response"] == {"status": 201, "body": {"Id": c.id, "Warnings": []}}
    start = next(r for r in reqs if r["path"].endswith("/start"))
    assert start["headers"] == {}
    assert start["response"] == {"status": 204, "body": None}


def test_a_pull_records_its_auth_header_and_progress_chunks():
    with FakeDocker(images=[]) as f:
        client = _client(f)
        client.api.pull("repo/x", tag="2", auth_config={"username": "u", "password": "p"})
        # The answer is recorded once the handler returns, which may be after the client
        # read it.
        assert f.wait_until(lambda fk: fk.all_answered)
        pull = next(r for r in f.requests if r["path"].endswith("/images/create"))
        assert pull["headers"]["X-Registry-Auth"]
        assert pull["response"]["status"] == 200
        assert pull["response"]["chunks"][0].startswith('{"status": "Pulling from repo/x"')


def test_pull_delay_holds_the_pull_and_the_image_arrives_at_its_end():
    with FakeDocker(images=[], pull_delay=0.5) as f:
        client = _client(f)
        seen: list[bool] = []
        t = threading.Thread(target=lambda: client.api.pull("repo/x", tag="2"))
        started = time.monotonic()
        t.start()
        assert f.wait_until(
            lambda fk: any(r["path"].endswith("/images/create") for r in fk.requests)
        )
        seen.append("repo/x:2" in (f.images or set()))
        t.join(timeout=10)
        assert time.monotonic() - started >= 0.5
        assert f.wait_until(lambda fk: fk.all_answered)
        pull = next(r for r in f.requests if r["path"].endswith("/images/create"))
        assert pull["response"]["delay_s"] == 0.5
        assert len(pull["response"]["chunks"]) == 3
        assert seen == [False]
        assert f.images == {"repo/x:2"}


def test_log_frames_are_recorded_as_frames():
    frames = [[1, "out\n"], [2, "err\n"]]
    with FakeDocker(log_frames=frames) as f:
        c = _client(f).containers.run("img:1", "x", name="n1", detach=True)
        list(c.logs(stream=True, follow=True, stdout=True, stderr=True))
        f.wait_until(lambda fk: fk.all_answered)
        logs = next(r for r in f.requests if r["path"].endswith("/logs"))
        assert logs["response"] == {"status": 200, "frames": frames}


def test_a_json_body_that_does_not_parse_is_recorded_as_text(fake):
    client = _client(fake)
    resp = client.api._post(
        client.api._url("/containers/create"),
        data="{not json",
        headers={"Content-Type": "application/json"},
    )
    assert resp.status_code == 400
    rec = next(r for r in fake.requests if r["path"].endswith("/containers/create"))
    assert rec["body"] == "{not json"
    assert rec["headers"] == {"Content-Type": "application/json"}


def test_stop_delay_holds_the_answer():
    with FakeDocker(stop_delay=0.3) as f:
        c = _client(f).containers.run("img:1", "x", name="n1", detach=True)
        t0 = time.monotonic()
        c.stop(timeout=1)
        assert time.monotonic() - t0 >= 0.3
        # The fake records the answer after writing it, so the client can see
        # the 204 before the handler thread has stored it.
        assert f.wait_until(lambda fk: fk.all_answered)
        stop = f.requests[-1]
        assert stop["response"] == {"status": 204, "body": None, "delay_s": 0.3}


def test_run_detach_wait_stop_remove(fake):
    client = _client(fake)
    c = client.containers.run("img:1", "x", name="n1", detach=True)
    c.reload()
    assert c.attrs["State"]["Pid"] == 4242
    assert c.attrs["Name"] == "/n1"
    fake.exit("n1", 7)
    assert c.wait()["StatusCode"] == 7
    c.stop(timeout=3)
    stop = fake.requests[-1]
    assert stop["query"] == [["t", "3"]]
    c.remove(force=True)
    with pytest.raises(NotFound):
        client.containers.get("n1")


def test_stop_ends_wait_with_the_stop_exit_code():
    with FakeDocker(stop_exit_code=143) as f:
        c = _client(f).containers.run("img:1", "x", name="n1", detach=True)
        c.stop(timeout=1)
        assert c.wait()["StatusCode"] == 143


def test_missing_image_is_pulled_on_run():
    with FakeDocker(images=[]) as f:
        client = _client(f)
        with pytest.raises(ImageNotFound):
            client.api.create_container("repo/x:2", name="n0")
        client.containers.run("repo/x:2", "x", name="n1", detach=True)
        paths = [(r["method"], r["path"].split("/v1.44")[-1]) for r in f.requests]
        assert ("POST", "/images/create") in paths
        pull = next(r for r in f.requests if r["path"].endswith("/images/create"))
        assert pull["query"] == [["tag", "2"], ["fromImage", "repo/x"]]
        assert ("GET", "/images/repo/x:2/json") in paths


def test_leftover_container_is_found_by_name():
    with FakeDocker(leftover="old") as f:
        client = _client(f)
        c = client.containers.get("old")
        c.remove(force=True)
        with pytest.raises(NotFound):
            client.containers.get("old")


def test_pid_zero_for_the_first_polls():
    with FakeDocker(pid_zero_polls=2, pid=99) as f:
        c = _client(f).containers.run("img:1", "x", name="n1", detach=True)
        # Only inspects of a started container count as polls.
        pids = []
        for _ in range(3):
            c.reload()
            pids.append(c.attrs["State"]["Pid"])
        assert pids == [0, 0, 99]


def test_fail_an_endpoint_with_status_and_message():
    fail = {"container_create": {"status": 409, "message": "Conflict. name in use"}}
    with FakeDocker(fail=fail) as f:
        with pytest.raises(APIError) as ei:
            _client(f).containers.run("img:1", "x", name="n1", detach=True)
        assert ei.value.status_code == 409
        assert ei.value.explanation == "Conflict. name in use"


def test_stats_one_shot():
    stats = {"cpu_stats": {"cpu_usage": {"total_usage": 5}}}
    with FakeDocker(stats=stats) as f:
        c = _client(f).containers.run("img:1", "x", name="n1", detach=True)
        assert c.stats(stream=False) == stats
        assert f.requests[-1]["query"] == [["stream", "False"]]


def test_logs_follow_demultiplexes_frames():
    frames = [[1, "out line\n"], [2, "err line\n"]]
    with FakeDocker(log_frames=frames) as f:
        c = _client(f).containers.run("img:1", "x", name="n1", detach=True)
        chunks = list(c.logs(stream=True, follow=True, stdout=True, stderr=True))
        assert b"".join(chunks) == b"out line\nerr line\n"
        logs = next(r for r in f.requests if r["path"].endswith("/logs"))
        assert logs["method"] == "GET"
        assert dict(logs["query"])["follow"] == "1"
        assert f.log_streams_finished == 1


def test_real_process_mode_runs_waits_and_streams():
    with FakeDocker(real_process=True) as f:
        client = _client(f)
        c = client.containers.run(
            "img:1",
            # The sleep keeps it running past the reload: an exited
            # container reports Pid 0, as docker does.
            ["-c", 'echo "out $GREETING"; echo err >&2; sleep 1; exit 3'],
            entrypoint="sh",
            environment={"GREETING": "hello"},
            name="n1",
            detach=True,
        )
        c.reload()
        assert c.attrs["State"]["Pid"] > 0
        assert c.wait()["StatusCode"] == 3
        out = b"".join(c.logs(stream=True, follow=True, stdout=True, stderr=True))
        assert sorted(out.decode().splitlines()) == ["err", "out hello"]
        c.remove(force=True)


def _wait_for(cond, what: str, timeout_s: float = 5.0) -> None:
    deadline = time.monotonic() + timeout_s
    while not cond():
        if time.monotonic() > deadline:
            raise AssertionError(f"timed out waiting for {what}")
        time.sleep(0.02)


def test_real_process_mode_stop_sends_sigterm_then_sigkill(tmp_path: Path):
    trapped = tmp_path / "trapped"
    with FakeDocker(real_process=True) as f:
        client = _client(f)
        polite = client.containers.run(
            "img:1", ["-c", "sleep 30"], entrypoint="sh", name="polite", detach=True
        )
        polite.stop(timeout=5)
        # sh dies of SIGTERM: docker reports 128 + 15.
        assert polite.wait()["StatusCode"] == 143
        stubborn = client.containers.run(
            "img:1",
            ["-c", "trap '' TERM; touch \"$TRAPPED\"; while :; do sleep 0.05; done"],
            entrypoint="sh",
            environment={"TRAPPED": str(trapped)},
            name="stubborn",
            detach=True,
        )
        _wait_for(trapped.exists, "the shell to install its trap")
        t0 = time.monotonic()
        stubborn.stop(timeout=1)
        assert stubborn.wait()["StatusCode"] == 137
        assert time.monotonic() - t0 >= 0.9


def test_real_process_mode_missing_binary_is_a_docker_error():
    with FakeDocker(real_process=True) as f:
        client = _client(f)
        with pytest.raises(APIError) as ei:
            client.containers.run(
                "img:1", ["x"], entrypoint="/nonexistent/engine", name="n1", detach=True
            )
        assert ei.value.status_code == 400
        assert '"/nonexistent/engine"' in ei.value.explanation
        assert "No such file or directory" in ei.value.explanation
        c = client.containers.get("n1")
        assert c.attrs["State"]["Status"] == "created"
        assert c.wait()["StatusCode"] == 127


def test_real_process_mode_commands_replace_the_entrypoint(tmp_path: Path):
    tool = tmp_path / "tool"
    tool.write_text('#!/bin/sh\necho "tool $*"\nsleep 1\n')
    tool.chmod(0o755)
    with FakeDocker(real_process=True, commands={"vllm": [str(tool), "--x"]}) as f:
        c = _client(f).containers.run(
            "img:1", ["serve", "m"], entrypoint="vllm", name="n1", detach=True
        )
        assert c.wait()["StatusCode"] == 0
        out = b"".join(c.logs(stream=True, follow=True, stdout=True, stderr=True))
        assert out == b"tool --x serve m\n"


def test_close_kills_the_group_after_its_leader_exited(tmp_path: Path):
    pidfile = tmp_path / "child"
    with FakeDocker(real_process=True) as f:
        c = _client(f).containers.run(
            "img:1",
            # The leader starts a child in its group and exits at once.
            ["-c", 'sleep 60 & echo $! > "$PIDFILE"'],
            entrypoint="sh",
            environment={"PIDFILE": str(pidfile)},
            name="n1",
            detach=True,
        )
        assert c.wait()["StatusCode"] == 0
        _wait_for(lambda: pidfile.exists() and pidfile.read_text().strip(), "the child's pid")
        child = int(pidfile.read_text())
        os.kill(child, 0)  # still running after its leader exited

    # close() killed the group: the child is gone (reaped by init, or a zombie of it).
    def gone() -> bool:
        try:
            os.kill(child, 0)
        except ProcessLookupError:
            return True
        try:
            return Path(f"/proc/{child}/stat").read_text().split(") ")[1][0] == "Z"
        except OSError:
            return True

    _wait_for(gone, f"child {child} to be killed")


def test_tcp_mode_serves_docker_py():
    import re
    import socket

    with FakeDocker(tcp=True, images=["img:1"]) as f:
        assert re.fullmatch(r"tcp://127\.0\.0\.1:\d+", f.base_url)
        port = int(f.base_url.rsplit(":", 1)[1])
        client = docker.DockerClient(base_url=f.base_url)
        assert client.version()["ApiVersion"] == "1.44"
        client.containers.run("img:1", ["a"], name="n1", detach=True)
        create = next(r for r in f.requests if r["path"].endswith("/containers/create"))
        assert create["method"] == "POST"
        assert create["path"] == "/v1.44/containers/create"
        assert create["query"] == [["name", "n1"]]
    with pytest.raises(OSError), socket.create_connection(("127.0.0.1", port), timeout=2):
        pass
