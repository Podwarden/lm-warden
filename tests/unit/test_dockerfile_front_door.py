"""The image runs lmw as its front door, with the web UI export inside it.

Static checks of the Dockerfile, the compose file and the Caddyfile; the built
image itself is checked by tests/contract/test_image.py (marker ``image``).
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
DOCKERFILE = (ROOT / "Dockerfile").read_text()
FINAL_FROM = "\nFROM vllm/vllm-openai@${VW_BASE_DIGEST}\n"


def _stage(name: str) -> str:
    """The text of stage `name`, up to the next FROM."""
    head, sep, rest = DOCKERFILE.partition(f" AS {name}\n")
    assert sep, f"no stage {name}"
    return rest.split("\nFROM ")[0]


def _final() -> str:
    return DOCKERFILE.split("AS bundled-vllm")[1].split(FINAL_FROM)[1]


def _arg(text: str, name: str) -> str:
    m = re.search(rf"^ARG {name}=(\S+)", text, re.M)
    assert m, f"no ARG {name}"
    return m.group(1)


def test_final_stage_runs_lmw_under_tini() -> None:
    final = _final()
    assert final.rstrip().endswith('ENTRYPOINT ["/usr/bin/tini", "-s", "--"]\nCMD ["lmw"]')
    assert "EXPOSE 8080" in final
    assert "uvicorn" not in final.split("ENTRYPOINT")[1]
    assert "install -y --no-install-recommends tini" in final


def test_final_stage_ships_lmw_and_the_export() -> None:
    final = _final()
    assert (
        "COPY --from=lmw-build /usr/local/bin/lmw /usr/local/bin/lmw-migrate /usr/local/bin/"
        in final
    )
    assert "COPY --from=webui-export / /app/webui/" in final
    assert "ENV VW_WEBUI_DIR=/app/webui" in final
    # lmw starts the app from /app (LMW_PYTHON_CMD's default, `uvicorn app.main:app`).
    assert final.lstrip().startswith("ARG LLAMACPP_BUILD\n\nWORKDIR /app\n")


def test_lmw_is_built_in_the_pinned_toolchain_without_embed_ui() -> None:
    assert "FROM rust:1.100.1-slim-bookworm AS lmw-build\n" in DOCKERFILE
    stage = _stage("lmw-build")
    assert "cargo build --release --locked --bins" in stage
    assert "embed-ui" not in stage
    assert "libsqlite3-dev pkg-config" in stage
    assert "bundled-sqlite" not in stage


def test_webui_export_is_the_static_export() -> None:
    stage = _stage("webui-build")
    assert "LMW_UI_EXPORT=1 npm run build" in stage
    assert "ARG LM_EDITION=community" in stage
    assert "check-ee-canary.mjs $mode out" in stage
    assert "verify-export-layout.sh out" in stage
    assert "FROM scratch AS webui-export\nCOPY --from=webui-build /webui/ /" in DOCKERFILE


def test_new_stages_come_before_the_final_stage() -> None:
    final_at = DOCKERFILE.index(FINAL_FROM)
    for name in ("webui-export", "lmw-build"):
        assert DOCKERFILE.index(f" AS {name}\n") < final_at


def _ignored(path: str, patterns: set[str]) -> bool:
    """True when a root .dockerignore pattern is `path` or one of its parent directories."""
    path = path.strip("/")
    return any(path == p.strip("/") or path.startswith(p.strip("/") + "/") for p in patterns)


def _root_ignore() -> set[str]:
    lines = (ROOT / ".dockerignore").read_text().splitlines()
    return {ln.strip() for ln in lines if ln.strip() and not ln.startswith("#")}


def test_context_keeps_local_build_output_out() -> None:
    ignore = _root_ignore()
    for path in (
        "lmw/target/",
        "lmw/.cargo-home/",
        ".webui-ee/",
        "frontend/node_modules",
        "frontend/.next/",
    ):
        assert _ignored(path, ignore), path
    assert not any(p.rstrip("/") in ("frontend", "lmw", "scripts", "scripts/macos") for p in ignore)


def test_context_drops_everything_the_public_tree_drops_from_frontend() -> None:
    """The image's context, its layers and its registry build cache (pushed where anyone
    can pull it) must not carry what the public tree leaves out of frontend/: the
    Enterprise UI above all. The Enterprise export takes src/ee from its own named
    context (webui-ee-src) instead."""
    exclude = ROOT / "publish" / "exclude.txt"
    if not exclude.is_file():
        pytest.skip("publish/ is not in this tree")
    stripped = [
        ln.strip().lstrip("/")
        for ln in exclude.read_text().splitlines()
        if ln.strip().startswith("/frontend/")
    ]
    assert stripped, "publish/exclude.txt strips nothing from frontend/?"
    ignore = _root_ignore()
    missing = [p for p in stripped if not _ignored(p, ignore)]
    assert not missing, f"in the root build context but stripped from the public tree: {missing}"


def test_enterprise_ui_source_comes_from_its_own_context() -> None:
    assert "FROM scratch AS webui-ee-src\n" in DOCKERFILE
    stage = _stage("webui-build")
    assert "--mount=type=bind,from=webui-ee-src,target=/ee-src" in stage
    assert "cp -a /ee-src/. src/ee/" in stage
    # No credentials and no internal registry wiring in the image build.
    assert ".npmrc" not in _stage("webui-deps")
    assert "secret" not in _stage("webui-deps")


def test_compose_and_caddy_route_the_ui_to_the_api() -> None:
    """The ui container is gone: lmw (in the api container) serves /ui, so Caddy sends it
    to the api like everything else."""
    doc = yaml.safe_load((ROOT / "docker-compose.yml").read_text())
    assert set(doc["services"]) == {"api", "caddy"}
    assert doc["services"]["caddy"]["depends_on"] == ["api"]
    caddy = (ROOT / "deploy" / "caddy" / "Caddyfile").read_text()
    assert "ui:3000" not in caddy
    block = caddy.split("handle /ui* {")[1].split("}")[0]
    assert block.strip() == "reverse_proxy api:8080"
    assert "handle /_next/*" not in caddy


def test_enterprise_image_swaps_in_its_own_export() -> None:
    ee = ROOT / "ee" / "Dockerfile"
    if not ee.is_file():
        return
    text = ee.read_text()
    assert 'FROM ${BASE} AS webui-ee\nRUN echo "FATAL' in text
    assert "--mount=type=bind,from=webui-ee,target=/mnt/webui-ee" in text
    assert "grep -rqF LMW-EE-CANARY /app/webui" in text
