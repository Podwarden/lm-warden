#!/usr/bin/env bash
# Install the bundled vLLM engine 0.34.1rc1.dev248-g8c102bebd into
# /opt/lmw-engines/<version id>. Run by the bundled-vllm stage of the Dockerfile.
#
# It is the unpatched upstream wheel built from vLLM commit 8c102bebd (the one
# that merged "Inkling 2: run on Ampere and Ada"). LM Warden carries no vLLM
# patches: anything model-specific lives in the proxy.
#
# LMW_BUNDLED_VLLM=0 (the default): do nothing, leave an empty engines dir, so
# the image that does not bundle the engine does not download the wheel set.
#
# Inputs (environment):
#   LMW_BUNDLED_VLLM   1 to install, anything else to skip
#   LMW_KV_SRC         path to the repo's lmw_kv/ directory (has its own pyproject)
#   LMW_ENGINES_ROOT   install root, default /opt/lmw-engines
set -euo pipefail

ROOT="${LMW_ENGINES_ROOT:-/opt/lmw-engines}"
VERSION_ID="0.34.1rc1.dev248-g8c102bebd"
mkdir -p "$ROOT"

if [ "${LMW_BUNDLED_VLLM:-0}" != "1" ]; then
    echo "bundled vLLM engine: LMW_BUNDLED_VLLM is not 1, skipping (empty $ROOT)"
    exit 0
fi

WHEEL_URL="https://wheels.vllm.ai/8c102bebd5bc6c19640be3931721be7c49a8d4b5/vllm-0.34.1rc1.dev248%2Bg8c102bebd-cp38-abi3-manylinux_2_28_x86_64.whl"
VLLM_VERSION="0.34.1rc1.dev248+g8c102bebd"
VENV="$ROOT/$VERSION_ID"

command -v uv >/dev/null 2>&1 || pip install --no-cache-dir uv

# 1. The venv, on the image's own Python 3.12.
uv venv --python /usr/bin/python3.12 "$VENV"

# 2. The exact wheel. Never `-U vllm --pre`: that resolves to stable 0.34.0,
# which lacks the Inkling model.
uv pip install --python "$VENV/bin/python" \
    --extra-index-url https://download.pytorch.org/whl/cu132 \
    --index-strategy unsafe-best-match \
    "$WHEEL_URL"

# 3. The KV cache store, so a pinned model can use it.
: "${LMW_KV_SRC:?LMW_KV_SRC must point at the lmw_kv directory}"
uv pip install --python "$VENV/bin/python" --no-deps "$LMW_KV_SRC"

# 4. Smoke.
"$VENV/bin/python" - <<PY
import vllm
assert vllm.__version__ == "$VLLM_VERSION", vllm.__version__
from vllm.model_executor.models.registry import ModelRegistry
assert "Inkling2LoopForConditionalGeneration" in ModelRegistry.get_supported_archs()
print("bundled vLLM", vllm.__version__, "ok")
PY
echo "bundled vLLM engine $VERSION_ID installed in $VENV"
