import sqlite3

from tests.conftest import seed_admin_user, setup_headers


def _setup_state(db_path):
    with sqlite3.connect(db_path) as db:
        return db.execute("SELECT step, draft FROM setup_state").fetchone()


def test_get_state_fresh_db_reports_welcome(tmp_data_dir, client):
    # Fresh install: no auth, no CSRF — the entry-gate fetch must work for an
    # anonymous first-run visitor.
    client.get("/healthz")
    r = client.get("/api/setup/state")
    assert r.status_code == 200, r.text
    assert r.json() == {
        "step": "welcome",
        "done": False,
        "code_required": True,
        "code_source": "file",
    }


def test_get_state_after_setup_complete_reports_done(tmp_data_dir, client):
    client.get("/healthz")
    seed_admin_user(tmp_data_dir / "vllm-warden.db")
    r = client.get("/api/setup/state")
    assert r.status_code == 200, r.text
    assert r.json() == {"step": "done", "done": True, "code_required": False, "code_source": None}


def test_post_welcome_advances_to_gpus(tmp_data_dir, client):
    client.get("/healthz")
    r = client.post("/api/setup/welcome", follow_redirects=False, headers=setup_headers(client))
    assert r.status_code == 200
    assert r.json() == {"step": "gpus"}
    step, _ = _setup_state(tmp_data_dir / "vllm-warden.db")
    assert step == "gpus"


def test_post_welcome_is_idempotent_mid_wizard(tmp_data_dir, client):
    # Regression: browser Back / reload lands a mid-wizard visitor on the
    # welcome page again; re-posting welcome must NOT 400 (that stranded
    # first-run setup) — it reports the real current step so the client
    # can resume there, and leaves state untouched.
    client.get("/healthz")
    h = setup_headers(client)
    client.post("/api/setup/welcome", headers=h)  # welcome -> gpus

    r = client.post("/api/setup/welcome", headers=h)
    assert r.status_code == 200, r.text
    assert r.json() == {"step": "gpus"}
    step, _ = _setup_state(tmp_data_dir / "vllm-warden.db")
    assert step == "gpus"  # unchanged — no double-advance


def test_post_gpus_validates_subset_and_persists(tmp_data_dir, client, monkeypatch):
    from app.system import gpu as gpu_mod
    from app.system.gpu import GpuInfo

    async def fake_query():
        return [
            GpuInfo(0, "A100", 40960, 0, 0),
            GpuInfo(1, "A100", 40960, 0, 0),
            GpuInfo(2, "A100", 40960, 0, 0),
            GpuInfo(3, "A100", 40960, 0, 0),
        ]

    monkeypatch.setattr(gpu_mod, "detect_gpus", fake_query)

    client.get("/healthz")
    h = setup_headers(client)
    client.post("/api/setup/welcome", headers=h)
    r = client.post("/api/setup/gpus", json={"allowed_gpu_indices": [1, 2]}, headers=h)
    assert r.status_code == 200, r.text

    import json

    step, draft = _setup_state(tmp_data_dir / "vllm-warden.db")
    assert step == "hf_token"
    assert json.loads(draft)["allowed_gpu_indices"] == [1, 2]


def test_post_gpus_rejects_indices_out_of_range(tmp_data_dir, client, monkeypatch):
    from app.system import gpu as gpu_mod
    from app.system.gpu import GpuInfo

    async def fake_query():
        return [GpuInfo(i, "A100", 40960, 0, 0) for i in range(2)]

    monkeypatch.setattr(gpu_mod, "detect_gpus", fake_query)

    client.get("/healthz")
    h = setup_headers(client)
    client.post("/api/setup/welcome", headers=h)
    r = client.post("/api/setup/gpus", json={"allowed_gpu_indices": [0, 5]}, headers=h)
    assert r.status_code == 400


def test_post_gpus_accepts_empty_list_when_no_gpu_is_detected(tmp_data_dir, client, monkeypatch):
    # #371: a CPU-only box (cloud routers and connectors only) must get past
    # the gpus step. Nothing detected -> the empty list is the only answer.
    import json

    from app.system import gpu as gpu_mod

    async def fake_query():
        return []

    monkeypatch.setattr(gpu_mod, "detect_gpus", fake_query)

    client.get("/healthz")
    h = setup_headers(client)
    client.post("/api/setup/welcome", headers=h)
    r = client.post("/api/setup/gpus", json={"allowed_gpu_indices": []}, headers=h)
    assert r.status_code == 200, r.text
    assert r.json() == {"step": "hf_token"}

    step, draft = _setup_state(tmp_data_dir / "vllm-warden.db")
    assert step == "hf_token"
    assert json.loads(draft)["allowed_gpu_indices"] == []


def test_post_gpus_still_refuses_empty_list_when_gpus_exist(tmp_data_dir, client, monkeypatch):
    from app.system import gpu as gpu_mod
    from app.system.gpu import GpuInfo

    async def fake_query():
        return [GpuInfo(0, "A100", 40960, 0, 0)]

    monkeypatch.setattr(gpu_mod, "detect_gpus", fake_query)

    client.get("/healthz")
    h = setup_headers(client)
    client.post("/api/setup/welcome", headers=h)
    r = client.post("/api/setup/gpus", json={"allowed_gpu_indices": []}, headers=h)
    assert r.status_code == 400, r.text
    assert r.json() == {"detail": "must select at least one GPU"}
    step, _ = _setup_state(tmp_data_dir / "vllm-warden.db")
    assert step == "gpus"


def test_post_gpus_with_no_gpu_refuses_any_index(tmp_data_dir, client, monkeypatch):
    # The "not present" check still holds on a no-GPU host.
    from app.system import gpu as gpu_mod

    async def fake_query():
        return []

    monkeypatch.setattr(gpu_mod, "detect_gpus", fake_query)

    client.get("/healthz")
    h = setup_headers(client)
    client.post("/api/setup/welcome", headers=h)
    r = client.post("/api/setup/gpus", json={"allowed_gpu_indices": [0]}, headers=h)
    assert r.status_code == 400, r.text
    assert "not present" in r.json()["detail"]


def test_no_gpu_host_walks_the_whole_wizard_to_done(tmp_data_dir, client, monkeypatch):
    # #371: a CPU-only appliance (cloud routers and connectors only) goes from
    # welcome to done through the wizard, and the console it lands in works.
    from app.system import gpu as gpu_mod
    from tests.conftest import setup_code_header

    async def no_gpus():
        return []

    monkeypatch.setattr(gpu_mod, "detect_gpus", no_gpus)

    client.get("/healthz")
    S = setup_code_header(client)
    assert client.post("/api/setup/welcome", headers=S).json() == {"step": "gpus"}

    r = client.get("/api/setup/gpus", headers=S)
    assert r.status_code == 200, r.text
    assert r.json() == []

    r = client.post("/api/setup/gpus", json={"allowed_gpu_indices": []}, headers=S)
    assert r.status_code == 200, r.text
    assert r.json() == {"step": "hf_token"}

    r = client.post("/api/setup/hf_token", json={"hf_token": None}, headers=S)
    assert r.status_code == 200, r.text
    assert r.json() == {"step": "admin", "whoami": None}

    r = client.post(
        "/api/setup/admin", json={"username": "admin", "password": "s3cret-passphrase"}, headers=S
    )
    assert r.status_code == 200, r.text
    assert r.json() == {"step": "done"}
    assert client.get("/api/setup/state").json()["done"] is True

    # The recorded allow-list is the empty list ("nothing allowed"), not
    # "no list recorded" -- and the pages that read it do not fall over.
    jwt = client.post(
        "/api/auth/login", json={"username": "admin", "password": "s3cret-passphrase"}
    ).json()["access_token"]
    auth = {"Authorization": f"Bearer {jwt}"}
    r = client.get("/api/system/gpus", headers=auth)
    assert r.status_code == 200, r.text
    assert r.json()["gpus"] == []
    assert r.json()["allowed_indices"] == []
    # The Claude Code router (a virtual engine) needs no GPU.
    r = client.get("/api/router/settings", headers=auth)
    assert r.status_code == 200, r.text


# A probe that did not answer is not "no GPUs" (#371 review I1). Recording an
# empty allow-list then would lock a GPU host out of local engines for good:
# nothing edits the list after setup. The unit suite runs without lmw
# (no LMW_INTERNAL_URL), so the real probe raises Unavailable here.

UNAVAILABLE = {"detail": "GPU detection is not available yet; try again in a moment."}


def test_get_gpus_answers_503_when_the_probe_does_not_answer(tmp_data_dir, client):
    client.get("/healthz")
    h = setup_headers(client)
    client.post("/api/setup/welcome", headers=h)
    r = client.get("/api/setup/gpus", headers=h)
    assert r.status_code == 503, r.text
    assert r.json() == UNAVAILABLE


def test_post_gpus_answers_503_and_stays_when_the_probe_does_not_answer(tmp_data_dir, client):
    client.get("/healthz")
    h = setup_headers(client)
    client.post("/api/setup/welcome", headers=h)
    for body in ([], [0]):
        r = client.post("/api/setup/gpus", json={"allowed_gpu_indices": body}, headers=h)
        assert r.status_code == 503, r.text
        assert r.json() == UNAVAILABLE
    step, draft = _setup_state(tmp_data_dir / "vllm-warden.db")
    assert step == "gpus"
    assert "allowed_gpu_indices" not in draft


def test_a_failing_probe_that_answers_with_no_gpu_still_lets_setup_continue(
    tmp_data_dir, client, monkeypatch
):
    # The trial VM: nvidia-smi exits 6 ("No devices were found"), lmw records
    # the probe as failing and answers gpu/gpus with []. That is an answer.
    from app.system import gpu as gpu_mod
    from app.system import lmw_internal

    # Restored after the test: the fake sets it, as lmw's envelope would.
    monkeypatch.setattr(gpu_mod, "_gpu_probe_health", gpu_mod._gpu_probe_health)

    async def lmw_answers(path, *, parse, **_):
        assert path == "gpu/gpus"
        gpu_mod._gpu_probe_health = gpu_mod.GpuProbeHealth(
            state="failing", error="nvidia-smi exited 6", since=1.0, checked_at=1.0
        )
        return parse([])

    monkeypatch.setattr(lmw_internal, "call", lmw_answers)
    client.get("/healthz")
    h = setup_headers(client)
    client.post("/api/setup/welcome", headers=h)
    assert client.get("/api/setup/gpus", headers=h).json() == []
    r = client.post("/api/setup/gpus", json={"allowed_gpu_indices": []}, headers=h)
    assert r.status_code == 200, r.text
    assert r.json() == {"step": "hf_token"}
