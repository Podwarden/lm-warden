"""The load tracker's backend resolves NULL to the profile default.

D6: ``models.backend`` is nullable and NULL means the profile's default —
vLLM on linux, MLX on apple. A hardcoded ``or "vllm"`` at the tracker
builder (now the backend sent to lmw's load runner) is wrong on the apple
profile, where a NULL row's MLX load progress never gets the MLX parser.
"""

from __future__ import annotations

import inspect
from types import SimpleNamespace


def test_null_backend_is_profile_default_apple(monkeypatch):
    from app.models.routes_api import _tracker_backend
    from app.runtime.backends import registry

    monkeypatch.setattr(registry, "DEFAULT_BACKEND", "mlx")
    assert _tracker_backend(SimpleNamespace(backend=None)) == "mlx"


def test_empty_backend_is_profile_default(monkeypatch):
    from app.models.routes_api import _tracker_backend
    from app.runtime.backends import registry

    monkeypatch.setattr(registry, "DEFAULT_BACKEND", "mlx")
    assert _tracker_backend(SimpleNamespace(backend="")) == "mlx"


def test_missing_attribute_is_profile_default(monkeypatch):
    from app.models.routes_api import _tracker_backend
    from app.runtime.backends import registry

    monkeypatch.setattr(registry, "DEFAULT_BACKEND", "mlx")
    assert _tracker_backend(SimpleNamespace()) == "mlx"


def test_null_backend_on_linux_default_is_vllm(monkeypatch):
    from app.models.routes_api import _tracker_backend
    from app.runtime.backends import registry

    monkeypatch.setattr(registry, "DEFAULT_BACKEND", "vllm")
    assert _tracker_backend(SimpleNamespace(backend=None)) == "vllm"


def test_explicit_backend_wins(monkeypatch):
    from app.models.routes_api import _tracker_backend
    from app.runtime.backends import registry

    monkeypatch.setattr(registry, "DEFAULT_BACKEND", "mlx")
    assert _tracker_backend(SimpleNamespace(backend="llamacpp")) == "llamacpp"


def test_module_has_no_hardcoded_vllm_fallback():
    import app.models.routes_api

    assert 'or "vllm"' not in inspect.getsource(app.models.routes_api)


def _tracker_backend_at_call_site(monkeypatch, tmp_path, backend):
    """The backend the real load path sends lmw's load runner (``meta.runner``,
    built by ``_lmw_runner_meta``), so the call site itself is pinned, not just
    the helper."""
    import asyncio

    import app.models.routes_api as routes_api

    settings = SimpleNamespace(
        logs_dir=tmp_path,
        db_path=tmp_path / "db.sqlite",
        load_stall_warn_s=30,
        load_stall_timeout_s=60,
        load_max_s=600,
    )
    model = SimpleNamespace(id="m1", backend=backend, gpu_indices=[0])
    runner = asyncio.run(routes_api._lmw_runner_meta(settings, model, "fp"))
    return runner["backend"]


def test_start_engine_tracker_null_backend_is_profile_default(monkeypatch, tmp_path):
    from app.runtime.backends import registry

    monkeypatch.setattr(registry, "DEFAULT_BACKEND", "mlx")
    assert _tracker_backend_at_call_site(monkeypatch, tmp_path, None) == "mlx"


def test_start_engine_tracker_explicit_backend_wins(monkeypatch, tmp_path):
    from app.runtime.backends import registry

    monkeypatch.setattr(registry, "DEFAULT_BACKEND", "vllm")
    assert _tracker_backend_at_call_site(monkeypatch, tmp_path, "llamacpp") == "llamacpp"
