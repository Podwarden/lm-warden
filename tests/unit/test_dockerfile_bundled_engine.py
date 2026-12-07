"""The bundled vLLM engine is built into the Community image, on by default."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

ENGINE = ROOT / "deploy/engines/vllm-0.34.1rc1.dev248-g8c102bebd"
WHEEL = (
    "https://wheels.vllm.ai/8c102bebd5bc6c19640be3931721be7c49a8d4b5/"
    "vllm-0.34.1rc1.dev248%2Bg8c102bebd-cp38-abi3-manylinux_2_28_x86_64.whl"
)


def test_install_script_pins_the_unpatched_wheel():
    s = (ENGINE / "install.sh").read_text()
    assert "set -euo pipefail" in s
    assert WHEEL in s
    assert "unsafe-best-match" in s
    assert "download.pytorch.org/whl/cu132" in s
    assert "--python /usr/bin/python3.12" in s
    assert "LMW_KV_SRC" in s
    assert "e4m3" not in s  # the wheel has no such marker file; the registry check is the smoke
    assert "Inkling2LoopForConditionalGeneration" in s
    # skips (no download) unless asked
    assert re.search(r'LMW_BUNDLED_VLLM:-0}" != "1"', s)


def test_engine_carries_no_vllm_patch():
    """LM Warden uses upstream engines only: no patch step, no .diff files."""
    s = (ENGINE / "install.sh").read_text()
    assert "patch -p1" not in s
    assert "apt-get" not in s
    assert not list(ENGINE.glob("*.diff"))


def test_community_dockerfile_bundles_by_default():
    s = (ROOT / "Dockerfile").read_text()
    assert "FROM vllm/vllm-openai@${VW_BASE_DIGEST} AS bundled-vllm" in s
    assert s.count("ARG LMW_BUNDLED_VLLM=1") == 1
    assert "source=deploy/engines" in s and "source=lmw_kv" in s
    assert "vllm-0.34.1rc1.dev248-g8c102bebd/install.sh" in s
    # the final stage copies the engines dir, before the app source (an app-only
    # commit must not invalidate it)
    final = s.split("AS bundled-vllm")[1].split("\nFROM vllm/vllm-openai@${VW_BASE_DIGEST}\n")[1]
    copy = "COPY --from=bundled-vllm /opt/lmw-engines /opt/lmw-engines"
    assert copy in final
    assert final.index(copy) < final.index("COPY app /app/app")
    # the engine stage builds from the bare base, not from a stage holding app code
    stage = s.split("AS bundled-vllm")[1].split("\nFROM ")[0]
    assert "COPY app" not in stage


def test_deploy_engines_reaches_the_build_context():
    ignore = (ROOT / ".dockerignore").read_text().split()
    assert not any(p.rstrip("/") in ("deploy", "deploy/engines", "lmw_kv") for p in ignore)


def test_no_build_passes_the_arg():
    """Every image gets the engine from the Community build; nothing re-builds it."""
    ci = (ROOT / ".gitlab-ci.yml").read_text() if (ROOT / ".gitlab-ci.yml").is_file() else ""
    assert "LMW_BUNDLED_VLLM" not in ci
    ee = ROOT / "ee/Dockerfile"
    if ee.is_file():
        assert "LMW_BUNDLED_VLLM" not in ee.read_text()
        assert "bundled-vllm" not in ee.read_text()
