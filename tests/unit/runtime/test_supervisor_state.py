"""The supervisor's state as the mirror reads it. The state machine itself
(marks, the unload gate, exits) lives in lmw: lmw/tests/supervisor_models.rs and
tests/unit/runtime/test_lmw_supervisor.py pin it."""

from unittest.mock import MagicMock, patch

import pytest

from app.runtime.backends import LaunchPlan
from app.runtime.supervisor import ModelState
from tests.unit.runtime.lmw_sup import make_supervisor, stop_watchers


class _Settings:
    load_max_s = 7200.0


@pytest.fixture
def sup(tmp_path, monkeypatch):
    s = _Settings()
    s.data_dir = str(tmp_path)
    s.hf_token_path = str(tmp_path / "tok")
    s.hf_cache_dir = str(tmp_path / "hf-cache")
    (tmp_path / "tok").write_text("hf_x")
    sup, _fake = make_supervisor(s, monkeypatch)
    return sup


@pytest.fixture(autouse=True)
async def _stop_watchers():
    yield
    await stop_watchers()


@pytest.mark.asyncio
async def test_load_sets_state_loading(sup):
    model = MagicMock()
    model.id = "m1"
    model.gpu_indices = [0]
    model.tensor_parallel_size = 1
    # No engine-axis pin — a bare MagicMock would otherwise auto-return a
    # truthy Mock for engine_image, tripping the #177 EnginePinUnsupported
    # guard under the default subprocess driver. Real model rows carry NULL.
    model.engine_image = None
    model.engine_channel = None
    model.engine_vllm_version = None
    # NULL backend, i.e. every pre-0027 row: registry.get(None) decodes it
    # to vLLM (D6). A bare MagicMock would auto-return a truthy Mock here
    # and UnknownBackendError would abort the load.
    model.backend = None
    # Sub-project C: the supervisor resolves the row's pinned files before
    # calling plan(). A bare MagicMock auto-returns a truthy Mock for
    # mmproj_filename, and a set-but-unresolvable projector is a hard error
    # (a vision model launched without one loads, serves, and silently
    # ignores every image). Real vLLM rows carry NULL for both.
    model.mmproj_filename = None
    model.filename = None
    # A served name the lmw load sends as the claim's label (a bare
    # MagicMock attribute is not JSON).
    model.served_model_name = "m1-served"
    model.hf_repo = "Qwen/Q"
    model.hf_revision = None
    # Sub-project B: the supervisor no longer calls build_vllm_args /
    # build_subprocess_env itself -- it asks the backend for a LaunchPlan.
    # This test is about the state machine, not about launch construction,
    # so stub the plan out at the same seam the two builders used to sit.
    stub_plan = LaunchPlan(argv=["vllm", "serve"], env={}, image=None, port=10001, gpu_indices=[0])
    with patch("app.runtime.backends.vllm.VllmBackend.plan", return_value=stub_plan):
        await sup.load(model, port=10001)
    assert sup.get_state("m1") == ModelState.LOADING


@pytest.mark.asyncio
async def test_get_state_returns_none_for_unknown(sup):
    assert sup.get_state("does-not-exist") is None
