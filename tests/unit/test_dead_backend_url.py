"""No frontend source reads the dead BACKEND_URL.

#155 unified-port deleted the ``rewrites()`` branches that read BACKEND_URL
(Caddy proxies /api+ and /v1 directly to FastAPI), so nothing in
next.config.ts or frontend/src consumes it. frontend/src and next.config.ts
are scanned for any remaining reader of ``process.env.BACKEND_URL``
(frontend/tests is excluded on purpose: next-config-rewrites.test.ts sets the
env var deliberately to prove the absence of those rewrites). When docker is
available, ``docker compose config -q`` still parses the compose file.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
COMPOSE = ROOT / "docker-compose.yml"
NEXT_CONFIG = ROOT / "frontend" / "next.config.ts"
FRONTEND_SRC = ROOT / "frontend" / "src"


def test_no_frontend_source_reads_backend_url() -> None:
    files = [NEXT_CONFIG, *sorted(FRONTEND_SRC.rglob("*"))]
    readers = [
        p.relative_to(ROOT).as_posix()
        for p in files
        if p.is_file() and "process.env.BACKEND_URL" in p.read_text(errors="ignore")
    ]
    assert readers == [], f"still reads process.env.BACKEND_URL: {readers}"


def test_compose_still_parses_if_docker_available() -> None:
    if shutil.which("docker") is None:
        pytest.skip("docker not available")
    out = subprocess.run(
        ["docker", "compose", "-f", str(COMPOSE), "config", "-q"],
        cwd=ROOT,
        capture_output=True,
    )
    assert out.returncode == 0, out.stderr.decode(errors="replace")
