from pathlib import Path


def test_app_state_has_supervisor_and_port_allocator(client, monkeypatch):
    from app.runtime.lmw_supervisor import LmwPortAllocator, LmwSupervisor
    from tests.unit.runtime.lmw_sup import fake_lmw

    app = client.app
    assert type(app.state.supervisor) is LmwSupervisor
    assert type(app.state.port_allocator) is LmwPortAllocator
    fake_lmw(monkeypatch)  # the pool is lmw's
    assert app.state.port_allocator.allocate() >= 10000


def test_engine_driver_setting_defaults_local():
    # Settings lives in app.config (frozen dataclass with required fields),
    # not app.settings; construct it directly with the required args.
    from app.config import Settings

    s = Settings(
        data_dir=Path("/data"),
        hf_cache_dir=Path("/root/.cache/huggingface"),
        cookie_secret="x" * 32,
        container_gpu_count=0,
    )
    assert s.engine_driver == "local"
