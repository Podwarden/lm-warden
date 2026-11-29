"""#349: deleting a model tells the operator which aliases lost a target
(``X-LMW-Aliases-Affected``), so an emptied alias is not discovered from a
client's failing requests."""

from tests.conftest import csrf_header, jwt_login, seed_admin_user


def _setup(tmp_data_dir, client):
    client.get("/healthz")
    seed_admin_user(tmp_data_dir / "vllm-warden.db", allowed_gpu_indices=None)
    auth = jwt_login(client, username="admin", password="hunter2")
    return auth, csrf_header(client)


def _model(client, auth, h, served, gpu):
    r = client.post(
        "/api/models",
        json={"served_model_name": served, "hf_repo": f"o/{served}", "gpu_indices": [gpu]},
        headers={**auth, **h},
    )
    assert r.status_code == 201, r.text
    return r.json()["id"]


def _alias(client, auth, h, name, targets):
    r = client.post("/api/aliases", json={"name": name, "targets": targets}, headers={**auth, **h})
    assert r.status_code == 201, r.text


def test_delete_names_the_aliases_that_lost_a_target(tmp_data_dir, client):
    auth, h = _setup(tmp_data_dir, client)
    a = _model(client, auth, h, "model-a", 0)
    b = _model(client, auth, h, "model-b", 0)
    _alias(client, auth, h, "only-a", [a])
    _alias(client, auth, h, "a-then-b", [a, b])
    _alias(client, auth, h, "only-b", [b])

    r = client.delete(f"/api/models/{a}", headers={**auth, **h})

    assert r.status_code == 204
    assert sorted(r.headers["x-lmw-aliases-affected"].split(",")) == ["a-then-b", "only-a"]
    assert r.headers["x-lmw-aliases-emptied"] == "only-a"


def test_delete_without_aliases_has_no_header(tmp_data_dir, client):
    auth, h = _setup(tmp_data_dir, client)
    a = _model(client, auth, h, "model-a", 0)

    r = client.delete(f"/api/models/{a}", headers={**auth, **h})

    assert r.status_code == 204
    assert "x-lmw-aliases-affected" not in r.headers
    assert "x-lmw-aliases-emptied" not in r.headers
