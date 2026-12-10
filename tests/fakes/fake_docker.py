"""A fake Docker Engine API daemon on a unix socket.

Enough of the Engine API for docker-py 7.1.0 (what ``DockerSocketDriver``
uses) and for ``lmw``'s Rust Docker client:

    GET    /version, /_ping
    POST   /images/create                 (a pull: streams JSON progress lines)
    GET    /images/{name}/json
    POST   /containers/create?name=
    POST   /containers/{id}/start
    GET    /containers/{id}/json          ({id} may be the id or the name)
    POST   /containers/{id}/wait          (blocks until the container exits)
    POST   /containers/{id}/stop?t=
    DELETE /containers/{id}
    GET    /containers/{id}/logs          (multiplexed 8-byte-header frames)
    GET    /containers/{id}/stats

Every path may carry the ``/v1.xx`` prefix docker-py adds after negotiating
with ``GET /version``; routing ignores it, the record keeps it.

Every request is recorded, in arrival order, as
``{"method", "path", "query", "headers", "body", "response"}``: ``path``
exactly as received (prefix included, no query string), ``query`` as the
ordered list of ``[key, value]`` pairs, ``headers`` the two headers the traces
pin (``Content-Type`` when the request has a body, ``X-Registry-Auth`` when
sent), ``body`` parsed JSON when the request's content type is JSON and the
bytes parse, else the raw text, else ``None`` when there was no body.
``response`` is what the fake answered, added once the answer is complete:
``{"status", "body"}`` (parsed JSON, text, or ``None``), or for a chunked
answer ``{"status", "chunks": [text, ...]}`` (a pull's progress lines) or
``{"status", "frames": [[stream, text], ...]}`` (``/logs``), plus
``"delay_s"`` when the answer was held back (``stop_delay``, ``pull_delay``). The recorded
answers let ``lmw``'s golden test replay the daemon without Python
(lmw/tests/docker_golden.rs).

Per instance (constructor keywords):

* ``api_version``      what ``GET /version`` reports as ``ApiVersion`` ("1.44",
                       docker-py 7.1.0's default).
* ``images``           image refs present; ``None`` means every image is.
                       ``POST /containers/create`` for a missing image answers
                       404 "No such image: <ref>" (docker-py then pulls); a
                       pull makes the image present.
* ``leftover``         the name of a container that already exists (exited);
                       ``add_leftover(name)`` adds one later.
* ``pid``              the ``State.Pid`` a started container reports.
* ``pid_zero_polls``   how many inspects of a started container report
                       ``Pid`` 0 before ``pid`` is published.
* ``stop_exit_code``   the exit code a stop gives a running container.
* ``stop_delay``       seconds a stop waits before it acts and answers (a
                       stop that outlasts the client's timeout).
* ``pull_delay``       seconds a pull holds its progress stream open after the
                       first line before it finishes (a large image pulling).
* ``log_frames``       ``[[stream, text], ...]`` (1 stdout, 2 stderr) that
                       ``/logs`` sends as frames; the stream then ends.
* ``stats``            the object ``/stats`` answers (a small default if None).
* ``fail``             ``{endpoint: {"status", "message"}}`` answers that
                       endpoint with the status and ``{"message"}``. Endpoint
                       names: version, ping, image_create, image_inspect,
                       container_create, container_start, container_inspect,
                       container_wait, container_stop, container_delete,
                       container_logs, container_stats.
* ``real_process``     REAL-PROCESS MODE (lmw's contract tests): ``start``
                       execs the container's Entrypoint + Cmd on this host
                       (no shell; the container's Env laid over this process's
                       environment) in a new session, and reports that pid as
                       ``State.Pid``; ``wait`` waits for it (a signal death is
                       ``128 + signal``, as docker reports it); ``stop`` sends
                       SIGTERM to its process group, then SIGKILL after ``t``
                       seconds; ``logs`` streams its stdout/stderr as frames as
                       they are produced, following until it exits. An
                       executable that cannot be started fails ``start`` with
                       docker's 400 and its message, and the container stays
                       ``created`` with exit code 127.
* ``commands``         real-process mode: ``{name: [argv...]}``; an Entrypoint
                       whose first word is ``name`` runs as ``argv`` instead
                       (what the image would hold, e.g. ``vllm`` -> a fake
                       engine on this host). Read at each ``start``.

The test driving it can also call ``exit(ref, code)`` (the container exited),
read ``requests``, and ``wait_until(predicate)``.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import signal
import socketserver
import struct
import subprocess
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, unquote, urlsplit

_VERSION_PREFIX = re.compile(r"^/v\d+\.\d+(?=/)")
_DEFAULT_STATS: dict[str, Any] = {
    "read": "2026-12-07T00:00:00Z",
    "cpu_stats": {"cpu_usage": {"total_usage": 0}},
    "blkio_stats": {"io_service_bytes_recursive": []},
}


class _Container:
    def __init__(self, cid: str, name: str, config: dict[str, Any]) -> None:
        self.id = cid
        self.name = name
        self.config = config
        self.started = False
        self.running = False
        self.exit_code: int | None = None
        self.pid = 0
        self.inspects_since_start = 0
        self.exited = threading.Event()
        self.proc: subprocess.Popen[bytes] | None = None
        # Real-process mode: the output as frames, appended by reader threads.
        self.frames: list[tuple[int, bytes]] = []
        self.readers_done = 0
        self.output = threading.Condition()

    def mark_exited(self, code: int) -> None:
        if self.exit_code is None:
            self.exit_code = code
        self.running = False
        self.exited.set()


class FakeDocker:
    def __init__(
        self,
        socket_path: str | os.PathLike[str] | None = None,
        *,
        api_version: str = "1.44",
        images: list[str] | None = None,
        leftover: str | None = None,
        pid: int = 4242,
        pid_zero_polls: int = 0,
        stop_exit_code: int = 0,
        stop_delay: float = 0.0,
        pull_delay: float = 0.0,
        log_frames: list[list[Any]] | None = None,
        stats: dict[str, Any] | None = None,
        fail: dict[str, dict[str, Any]] | None = None,
        real_process: bool = False,
        commands: dict[str, list[str]] | None = None,
        tcp: bool = False,
    ) -> None:
        # A unix socket path is capped at ~104 bytes (macOS) / 108 (Linux),
        # which pytest's tmp_path can exceed: default to a short private dir.
        # tcp=True listens on 127.0.0.1 (a free port) instead: no socket path.
        self.tcp = tcp
        self.port: int | None = None
        self._own_dir: str | None = None
        if tcp:
            socket_path = ""
        elif socket_path is None:
            self._own_dir = _short_tempdir()
            socket_path = os.path.join(self._own_dir, "docker.sock")
        self.socket_path = str(socket_path)
        self.api_version = api_version
        self.images: set[str] | None = set(images) if images is not None else None
        self.pid = pid
        self.pid_zero_polls = pid_zero_polls
        self.stop_exit_code = stop_exit_code
        self.stop_delay = stop_delay
        self.pull_delay = pull_delay
        self.log_frames = [(int(s), str(t).encode()) for s, t in (log_frames or [])]
        self.stats = stats if stats is not None else _DEFAULT_STATS
        self.fail = fail or {}
        self.real_process = real_process
        self.commands: dict[str, list[str]] = dict(commands or {})
        self.log_streams_finished = 0
        self._requests: list[dict[str, Any]] = []
        self._containers: dict[str, _Container] = {}
        self._counter = 0
        self._lock = threading.RLock()
        self._changed = threading.Condition(self._lock)
        self._server: _Server | _TcpServer | None = None
        self._thread: threading.Thread | None = None
        if leftover is not None:
            self.add_leftover(leftover)

    # -- lifecycle ---------------------------------------------------------

    @property
    def base_url(self) -> str:
        if self.tcp:
            if self.port is None:
                raise RuntimeError("start the fake first")
            return f"tcp://127.0.0.1:{self.port}"
        return f"unix://{self.socket_path}"

    def start(self) -> FakeDocker:
        if self.tcp:
            self._server = _TcpServer(("127.0.0.1", 0), _Handler)
            self.port = self._server.server_address[1]
        else:
            Path(self.socket_path).unlink(missing_ok=True)
            self._server = _Server(self.socket_path, _Handler)
        self._server.fake = self
        self._thread = threading.Thread(
            target=self._server.serve_forever,
            kwargs={"poll_interval": 0.05},
            name="fake-docker",
            daemon=True,
        )
        self._thread.start()
        return self

    def close(self) -> None:
        with self._lock:
            containers = list(self._containers.values())
        for c in containers:
            if c.proc is not None:
                # The whole group, even when its leader already exited: what it
                # started (an engine's workers) must not outlive the fake.
                _killpg(c.proc, signal.SIGKILL)
                c.proc.wait()
            c.mark_exited(c.exit_code if c.exit_code is not None else 0)
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        if not self.tcp:
            Path(self.socket_path).unlink(missing_ok=True)
        if self._own_dir is not None:
            shutil.rmtree(self._own_dir, ignore_errors=True)

    def __enter__(self) -> FakeDocker:
        return self.start()

    def __exit__(self, *exc: object) -> None:
        self.close()

    # -- what the test reads and drives -----------------------------------

    @property
    def requests(self) -> list[dict[str, Any]]:
        with self._lock:
            return json.loads(json.dumps(self._requests))

    def wait_until(self, predicate: Any, timeout: float = 5.0) -> bool:
        """Block until ``predicate(fake)`` holds (re-checked on every request
        and every finished log stream); False if ``timeout`` passed first."""
        deadline = time.monotonic() + timeout
        with self._changed:
            while not predicate(self):
                left = deadline - time.monotonic()
                if left <= 0:
                    return False
                self._changed.wait(min(left, 0.05))
            return True

    def add_leftover(self, name: str) -> str:
        """An exited container named ``name`` (a teardown that failed); its id."""
        c = self._new_container(name, {"Image": "leftover:latest"})
        c.started = True
        c.mark_exited(0)
        return c.id

    def container_id(self, name: str) -> str | None:
        """The id of the container named ``name`` now, if any."""
        c = self._find(name)
        return c.id if c is not None else None

    def exit(self, ref: str, code: int) -> None:
        """The container exited with ``code`` (fake mode)."""
        c = self._find(ref)
        if c is None:
            raise KeyError(ref)
        c.mark_exited(code)

    # -- internals ---------------------------------------------------------

    def _record(self, entry: dict[str, Any]) -> None:
        with self._changed:
            self._requests.append(entry)
            self._changed.notify_all()

    def _answered(self, entry: dict[str, Any], response: dict[str, Any]) -> None:
        with self._changed:
            entry["response"] = response
            self._changed.notify_all()

    @property
    def all_answered(self) -> bool:
        """Every recorded request has its complete answer recorded."""
        with self._lock:
            return all("response" in r for r in self._requests)

    def _log_stream_finished(self) -> None:
        with self._changed:
            self.log_streams_finished += 1
            self._changed.notify_all()

    def _new_container(self, name: str, config: dict[str, Any]) -> _Container:
        with self._lock:
            self._counter += 1
            cid = hashlib.sha256(f"fake-docker-container-{self._counter}".encode()).hexdigest()
            c = _Container(cid, name, config)
            self._containers[cid] = c
            return c

    def _find(self, ref: str) -> _Container | None:
        with self._lock:
            if ref in self._containers:
                return self._containers[ref]
            for c in self._containers.values():
                if c.name == ref:
                    return c
            return None

    def _has_image(self, ref: str) -> bool:
        return self.images is None or ref in self.images or f"{ref}:latest" in self.images


class _Server(socketserver.ThreadingUnixStreamServer):
    daemon_threads = True
    fake: FakeDocker


class _TcpServer(socketserver.ThreadingTCPServer):
    daemon_threads = True
    allow_reuse_address = True
    fake: FakeDocker


def _short_tempdir() -> str:
    path = tempfile.mkdtemp(prefix="fdk-")
    if len(path) > 80:
        shutil.rmtree(path, ignore_errors=True)
        path = tempfile.mkdtemp(prefix="fdk-", dir="/tmp")
    return path


def _killpg(proc: subprocess.Popen[bytes], sig: int) -> None:
    try:
        os.killpg(proc.pid, sig)
    except (ProcessLookupError, PermissionError):
        pass


def _docker_code(rc: int) -> int:
    return 128 - rc if rc < 0 else rc


def _frame(stream: int, payload: bytes) -> bytes:
    return struct.pack(">BxxxL", stream, len(payload)) + payload


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: _Server | _TcpServer

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        pass

    def address_string(self) -> str:
        return "unix"

    # -- plumbing ----------------------------------------------------------

    def do_GET(self) -> None:  # noqa: N802
        self._dispatch()

    def do_POST(self) -> None:  # noqa: N802
        self._dispatch()

    def do_DELETE(self) -> None:  # noqa: N802
        self._dispatch()

    def do_HEAD(self) -> None:  # noqa: N802
        self._dispatch()

    def _read_body(self) -> bytes:
        if self.headers.get("Transfer-Encoding", "").lower() == "chunked":
            out = b""
            while True:
                size = int(self.rfile.readline().strip().split(b";")[0], 16)
                if size == 0:
                    self.rfile.readline()
                    return out
                out += self.rfile.read(size)
                self.rfile.readline()
        length = int(self.headers.get("Content-Length") or 0)
        return self.rfile.read(length) if length else b""

    def _send_json(self, status: int, obj: Any) -> None:
        self._response.update(status=status, body=obj)
        data = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Api-Version", self.server.fake.api_version)
        self.end_headers()
        self.wfile.write(data)

    def _send_empty(self, status: int) -> None:
        self._response.update(status=status, body=None)
        self.send_response(status)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def _error(self, status: int, message: str) -> None:
        self._send_json(status, {"message": message})

    def _start_chunked(self, content_type: str, record: str = "chunks") -> None:
        self._response.pop("body", None)
        self._response.update({"status": 200, record: []})
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Transfer-Encoding", "chunked")
        self.send_header("Api-Version", self.server.fake.api_version)
        self.end_headers()

    def _chunk(self, data: bytes) -> None:
        if data:
            self._response["chunks"].append(data.decode("utf-8", errors="replace"))
            self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
            self.wfile.flush()

    def _frame_chunk(self, stream: int, payload: bytes) -> None:
        """One multiplexed frame as one chunk (``/logs``)."""
        if payload:
            self._response["frames"].append([stream, payload.decode("utf-8", errors="replace")])
            data = _frame(stream, payload)
            self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
            self.wfile.flush()

    def _end_chunked(self) -> None:
        self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()

    def _dispatch(self) -> None:
        fake = self.server.fake
        split = urlsplit(self.path)
        query = [[k, v] for k, v in parse_qsl(split.query, keep_blank_values=True)]
        raw = self._read_body()
        headers: dict[str, str] = {}
        if raw and self.headers.get("Content-Type") is not None:
            headers["Content-Type"] = self.headers["Content-Type"]
        if self.headers.get("X-Registry-Auth") is not None:
            headers["X-Registry-Auth"] = self.headers["X-Registry-Auth"]
        body: Any = None
        if raw:
            body = raw.decode("utf-8", errors="replace")
            if "json" in self.headers.get("Content-Type", ""):
                try:
                    body = json.loads(raw)
                except ValueError:
                    pass  # recorded as the raw text
        entry = {
            "method": self.command,
            "path": split.path,
            "query": query,
            "headers": headers,
            "body": body,
        }
        fake._record(entry)
        route = unquote(_VERSION_PREFIX.sub("", split.path))
        self._response: dict[str, Any] = {"status": None, "body": None}
        try:
            self._route(self.command, route, dict(query), body)
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            fake._answered(entry, self._response)

    def _failing(self, endpoint: str) -> bool:
        spec = self.server.fake.fail.get(endpoint)
        if spec is None:
            return False
        self._error(int(spec["status"]), str(spec.get("message", "")))
        return True

    # -- routes ------------------------------------------------------------

    def _route(self, method: str, route: str, q: dict[str, str], body: Any) -> None:
        fake = self.server.fake
        if method == "GET" and route == "/version":
            if not self._failing("version"):
                self._send_json(
                    200,
                    {
                        "ApiVersion": fake.api_version,
                        "MinAPIVersion": "1.24",
                        "Version": "25.0.0-fake",
                        "Os": "linux",
                        "Arch": "amd64",
                    },
                )
            return
        if method in ("GET", "HEAD") and route == "/_ping":
            if not self._failing("ping"):
                data = b"" if method == "HEAD" else b"OK"
                self._response.update(status=200, body=data.decode() or None)
                self.send_response(200)
                self.send_header("Content-Type", "text/plain; charset=utf-8")
                self.send_header("Api-Version", fake.api_version)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            return
        if method == "POST" and route == "/images/create":
            self._image_create(q)
            return
        m = re.fullmatch(r"/images/(.+)/json", route)
        if method == "GET" and m:
            if self._failing("image_inspect"):
                return
            ref = m.group(1)
            if not fake._has_image(ref):
                self._error(404, f"No such image: {ref}")
                return
            digest = hashlib.sha256(ref.encode()).hexdigest()
            self._send_json(200, {"Id": f"sha256:{digest}", "RepoTags": [ref]})
            return
        if method == "POST" and route == "/containers/create":
            if body is not None and not isinstance(body, dict):
                self._error(400, "invalid JSON body")
                return
            self._container_create(q, body or {})
            return
        m = re.fullmatch(r"/containers/([^/]+)(/[a-z]+)?", route)
        if not m:
            self._error(404, f"page not found: {method} {route}")
            return
        ref, action = m.group(1), m.group(2) or ""
        handler = {
            ("POST", "/start"): ("container_start", self._start),
            ("GET", "/json"): ("container_inspect", self._inspect),
            ("POST", "/wait"): ("container_wait", self._wait),
            ("POST", "/stop"): ("container_stop", self._stop),
            ("DELETE", ""): ("container_delete", self._delete),
            ("GET", "/logs"): ("container_logs", self._logs),
            ("GET", "/stats"): ("container_stats", self._stats),
        }.get((method, action))
        if handler is None:
            self._error(404, f"page not found: {method} {route}")
            return
        endpoint, fn = handler
        if self._failing(endpoint):
            return
        c = fake._find(ref)
        if c is None:
            self._error(404, f"No such container: {ref}")
            return
        fn(c, q)

    def _image_create(self, q: dict[str, str]) -> None:
        fake = self.server.fake
        if self._failing("image_create"):
            return
        repo, tag = q.get("fromImage", ""), q.get("tag", "")
        ref = f"{repo}:{tag}" if tag else repo
        self._start_chunked("application/json")
        for i, line in enumerate(
            (
                {"status": f"Pulling from {repo}", "id": tag or "latest"},
                {"status": "Digest: sha256:" + hashlib.sha256(ref.encode()).hexdigest()},
                {"status": f"Status: Downloaded newer image for {ref}"},
            )
        ):
            self._chunk(json.dumps(line).encode() + b"\r\n")
            if i == 0 and fake.pull_delay:
                self._response["delay_s"] = fake.pull_delay
                time.sleep(fake.pull_delay)
        # Present once the pull finished (a pull cut off mid-stream leaves no image).
        if fake.images is not None:
            fake.images.add(ref)
        self._end_chunked()

    def _container_create(self, q: dict[str, str], body: dict[str, Any]) -> None:
        fake = self.server.fake
        if self._failing("container_create"):
            return
        name = q.get("name") or ""
        image = body.get("Image", "")
        if not fake._has_image(image):
            self._error(404, f"No such image: {image}")
            return
        if name and fake._find(name) is not None:
            existing = fake._find(name)
            assert existing is not None
            self._error(
                409,
                f'Conflict. The container name "/{name}" is already in use by container '
                f'"{existing.id}". You have to remove (or rename) that container to be '
                "able to reuse that name.",
            )
            return
        c = fake._new_container(name or "", body)
        if not name:
            c.name = c.id[:12]
        self._send_json(201, {"Id": c.id, "Warnings": []})

    def _start(self, c: _Container, q: dict[str, str]) -> None:
        fake = self.server.fake
        if c.started:
            self._send_empty(304)
            return
        if fake.real_process:
            error = self._exec(c)
            if error is not None:
                # As docker: the container stays created, with exit code 127.
                c.exit_code = 127
                self._error(400, error)
                return
        else:
            c.started = True
            c.running = True
            c.pid = fake.pid
        self._send_empty(204)

    def _exec(self, c: _Container) -> str | None:
        """Starts the container's process; docker's error message when it cannot."""
        entry = c.config.get("Entrypoint") or []
        cmd = c.config.get("Cmd") or []
        argv = ([entry] if isinstance(entry, str) else list(entry)) + (
            [cmd] if isinstance(cmd, str) else list(cmd)
        )
        if argv and argv[0] in self.server.fake.commands:
            argv = list(self.server.fake.commands[argv[0]]) + argv[1:]
        env = dict(os.environ)
        for item in c.config.get("Env") or []:
            key, _, value = item.partition("=")
            env[key] = value
        try:
            proc = subprocess.Popen(
                argv,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                start_new_session=True,
            )
        except (OSError, ValueError) as e:
            first = argv[0] if argv else ""
            return (
                "failed to create task for container: failed to create shim task: "
                "OCI runtime create failed: runc create failed: unable to start container "
                f'process: exec: "{first}": {getattr(e, "strerror", None) or e}: unknown'
            )
        # Before the reaper starts: a process that exits at once is not
        # marked running after it was marked exited.
        c.started = True
        c.running = True
        c.proc = proc
        c.pid = proc.pid

        def read(stream: int, pipe: Any) -> None:
            for data in iter(lambda: pipe.read1(65536), b""):
                with c.output:
                    c.frames.append((stream, data))
                    c.output.notify_all()
            with c.output:
                c.readers_done += 1
                c.output.notify_all()

        def reap() -> None:
            rc = proc.wait()
            c.mark_exited(_docker_code(rc))
            with c.output:
                c.output.notify_all()

        for stream, pipe in ((1, proc.stdout), (2, proc.stderr)):
            threading.Thread(target=read, args=(stream, pipe), daemon=True).start()
        threading.Thread(target=reap, daemon=True).start()

    def _inspect(self, c: _Container, q: dict[str, str]) -> None:
        fake = self.server.fake
        pid = 0
        if c.running:
            if fake.real_process:
                pid = c.pid
            else:
                c.inspects_since_start += 1
                pid = c.pid if c.inspects_since_start > fake.pid_zero_polls else 0
        status = "running" if c.running else ("exited" if c.started else "created")
        cfg = c.config
        self._send_json(
            200,
            {
                "Id": c.id,
                "Name": f"/{c.name}",
                "Image": cfg.get("Image", ""),
                "State": {
                    "Status": status,
                    "Running": c.running,
                    "Pid": pid,
                    "ExitCode": c.exit_code or 0,
                },
                "Config": {
                    "Tty": bool(cfg.get("Tty", False)),
                    "Image": cfg.get("Image", ""),
                    "Env": cfg.get("Env") or [],
                    "Entrypoint": cfg.get("Entrypoint"),
                    "Cmd": cfg.get("Cmd"),
                    "Labels": cfg.get("Labels") or {},
                },
                "HostConfig": cfg.get("HostConfig") or {},
            },
        )

    def _wait(self, c: _Container, q: dict[str, str]) -> None:
        # docker's default condition is "not-running": a never-started
        # container answers at once.
        if c.started:
            c.exited.wait()
        self._send_json(200, {"StatusCode": c.exit_code or 0, "Error": None})

    def _stop(self, c: _Container, q: dict[str, str]) -> None:
        fake = self.server.fake
        if fake.stop_delay:
            self._response["delay_s"] = fake.stop_delay
            time.sleep(fake.stop_delay)
        if not c.running:
            self._send_empty(304)
            return
        if fake.real_process and c.proc is not None:
            grace = int(q.get("t", "10"))
            _killpg(c.proc, signal.SIGTERM)
            try:
                c.proc.wait(timeout=grace)
            except subprocess.TimeoutExpired:
                _killpg(c.proc, signal.SIGKILL)
                c.proc.wait()
            c.exited.wait()
        else:
            c.mark_exited(fake.stop_exit_code)
        self._send_empty(204)

    def _delete(self, c: _Container, q: dict[str, str]) -> None:
        fake = self.server.fake
        if c.running:
            if q.get("force") not in ("1", "True", "true"):
                self._error(
                    409, f"cannot remove container {c.name}: container is running: stop it first"
                )
                return
            if c.proc is not None and c.proc.poll() is None:
                _killpg(c.proc, signal.SIGKILL)
                c.proc.wait()
            c.mark_exited(137)
        with fake._lock:
            fake._containers.pop(c.id, None)
        self._send_empty(204)

    def _logs(self, c: _Container, q: dict[str, str]) -> None:
        fake = self.server.fake
        self._start_chunked("application/vnd.docker.multiplexed-stream", record="frames")
        try:
            if fake.real_process:
                follow = q.get("follow") in ("1", "True", "true")
                sent = 0
                while True:
                    with c.output:
                        pending = c.frames[sent:]
                        sent += len(pending)
                        finished = c.readers_done == 2 and c.exited.is_set()
                        if not pending and (finished or not follow or c.proc is None):
                            break
                        if not pending:
                            c.output.wait(0.1)
                    for stream, data in pending:
                        self._frame_chunk(stream, data)
            else:
                for stream, data in fake.log_frames:
                    self._frame_chunk(stream, data)
            self._end_chunked()
        finally:
            fake._log_stream_finished()

    def _stats(self, c: _Container, q: dict[str, str]) -> None:
        self._send_json(200, self.server.fake.stats)
