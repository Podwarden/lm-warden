//! The model table end to end through its internal routes (`engine::supervisor::api`), with
//! `sh -c` stand-ins for the engines spawned through the real engine table: load, the
//! state machine and its texts, generations, claims, unload, an engine's own exit, the
//! port and admission routes, and the snapshot.

use std::path::Path;
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::http::{Method, Request, StatusCode};
use axum::Router;
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

use lmw::engine::supervisor::api::router;
use lmw::engine::supervisor::models::ModelTable;
use lmw::engine::table::EngineTable;

const P: &str = "/internal/v1";

/// A table, its engine table (to stop what a test left running) and the routes.
struct Fixture {
    engines: EngineTable,
    models: ModelTable,
    app: Router,
    dir: tempfile::TempDir,
}

impl Fixture {
    fn new() -> Self {
        let engines = EngineTable::new();
        let models = ModelTable::new(engines.clone());
        Fixture {
            app: router(models.clone()),
            engines,
            models,
            dir: tempfile::tempdir().unwrap(),
        }
    }

    async fn call(&self, method: Method, path: &str, body: Option<Value>) -> (StatusCode, Value) {
        let req = Request::builder().method(method).uri(path);
        let req = match body {
            Some(v) => req
                .header("content-type", "application/json")
                .body(Body::from(v.to_string())),
            None => req.body(Body::empty()),
        }
        .unwrap();
        let resp = self.app.clone().oneshot(req).await.unwrap();
        let status = resp.status();
        let bytes = resp.into_body().collect().await.unwrap().to_bytes();
        let v = serde_json::from_slice(&bytes)
            .unwrap_or_else(|e| panic!("{e}: {}", String::from_utf8_lossy(&bytes)));
        (status, v)
    }

    async fn post(&self, path: &str, body: Value) -> (StatusCode, Value) {
        self.call(Method::POST, &format!("{P}{path}"), Some(body))
            .await
    }

    async fn get(&self, path: &str) -> (StatusCode, Value) {
        self.call(Method::GET, &format!("{P}{path}"), None).await
    }

    async fn allocate(&self) -> u16 {
        let (status, v) = self
            .call(Method::POST, &format!("{P}/ports/allocate"), None)
            .await;
        assert_eq!(status, StatusCode::OK, "{v}");
        v["port"].as_u64().unwrap() as u16
    }

    /// `POST models/{id}/load` of `sh -c <script>` on `port`, claiming no GPU.
    async fn load_sh(&self, id: &str, port: u16, script: &str) -> (StatusCode, Value) {
        self.load(id, port, gpus(id, &[]), &["sh", "-c", script])
            .await
    }

    /// `POST models/{id}/load` of `sh -c <script>` on `port`, claiming `idx`.
    async fn load_on(&self, id: &str, port: u16, idx: &[u32], script: &str) -> (StatusCode, Value) {
        self.load(id, port, gpus(id, idx), &["sh", "-c", script])
            .await
    }

    async fn load(&self, id: &str, port: u16, claim: Value, argv: &[&str]) -> (StatusCode, Value) {
        self.post(
            &format!("/models/{id}/load"),
            json!({
                "port": port,
                "claim": claim,
                "spawn": spawn_body(self.dir.path(), id, argv),
                "meta": {"overrides": {"a": 1}, "variant": "v", "engine_model_id": "e", "kv_load": null},
            }),
        )
        .await
    }

    async fn snapshot(&self) -> Value {
        let (status, v) = self.get("/models").await;
        assert_eq!(status, StatusCode::OK, "{v}");
        v
    }

    async fn mark(&self, id: &str, to: &str) -> (StatusCode, Value) {
        self.post(&format!("/models/{id}/state"), json!({"to": to}))
            .await
    }

    async fn unload(&self, id: &str, force: bool) -> (StatusCode, Value) {
        self.post(&format!("/models/{id}/unload"), json!({"force": force}))
            .await
    }

    async fn stop(&self) {
        self.engines.terminate_all(Duration::from_secs(1)).await;
    }
}

/// A load's GPU claim of `idx`, labelled `label-<id>`, sizes unknown.
fn gpus(id: &str, idx: &[u32]) -> Value {
    json!({"gpu_indices": idx, "label": format!("label-{id}"), "weights_bytes": null, "kv": null})
}

fn spawn_body(dir: &Path, id: &str, argv: &[&str]) -> Value {
    json!({
        "model_id": id,
        "argv": argv,
        "env": {"PATH": "/bin:/usr/bin"},
        "log_dir": dir,
        "log_max_bytes": 0,
    })
}

const SLEEP: &str = "exec sleep 600";

#[tokio::test]
async fn load_registers_and_bumps_generation() {
    let f = Fixture::new();
    let port = f.allocate().await;
    let (status, v) = f.load_on("m1", port, &[0], SLEEP).await;
    assert_eq!(status, StatusCode::OK, "{v}");
    let keys: Vec<&String> = v.as_object().unwrap().keys().collect();
    assert_eq!(keys, ["run_id", "pid", "host", "generation"]);
    assert_eq!(v["host"], "127.0.0.1");
    assert_eq!(v["generation"], 1);
    assert!(v["pid"].as_i64().unwrap() > 0);
    assert!(f.engines.is_running(v["run_id"].as_str().unwrap()));
    let snap = f.snapshot().await;
    assert_eq!(snap["models"]["m1"]["state"], "loading");
    assert_eq!(snap["models"]["m1"]["port"], port);
    assert_eq!(snap["generations"]["m1"], 1);
    assert_eq!(snap["gpus"], json!({"0": "m1"}));

    let (status, _) = f.unload("m1", true).await;
    assert_eq!(status, StatusCode::OK);
    let port = f.allocate().await;
    let (status, v) = f.load_on("m1", port, &[0], SLEEP).await;
    assert_eq!(status, StatusCode::OK, "{v}");
    assert_eq!(v["generation"], 2);
    f.stop().await;
}

#[tokio::test]
async fn load_twice_is_already_running() {
    let f = Fixture::new();
    let port = f.allocate().await;
    let (status, first) = f.load_on("m1", port, &[0], SLEEP).await;
    assert_eq!(status, StatusCode::OK, "{first}");
    for idx in [[0], [5]] {
        let (status, v) = f.load_on("m1", port, &idx, SLEEP).await;
        assert_eq!(status, StatusCode::CONFLICT);
        assert_eq!(
            v,
            json!({"detail": "model m1 already running", "kind": "already_running"})
        );
    }
    // No claim was touched: the running model keeps its GPU, gains none, and keeps its
    // entry and generation.
    let snap = f.snapshot().await;
    assert_eq!(snap["gpus"], json!({"0": "m1"}));
    assert_eq!(snap["models"]["m1"]["run_id"], first["run_id"]);
    assert_eq!(snap["generations"]["m1"], 1);
    assert_eq!(f.engines.running(), 1);
    f.stop().await;
}

#[tokio::test]
async fn load_gpu_conflict_spawns_nothing() {
    let f = Fixture::new();
    let port = f.allocate().await;
    f.load_on("m1", port, &[0], SLEEP).await;
    let port2 = f.allocate().await;
    let (status, v) = f.load_on("m2", port2, &[1, 0], SLEEP).await;
    assert_eq!(status, StatusCode::CONFLICT);
    assert_eq!(
        v,
        json!({
            "detail": "GPU 0 is already serving 'label-m1' — unload it first, or load this model on a free GPU. LM Warden runs one loaded model per GPU.",
            "kind": "gpu_conflict",
        })
    );
    let snap = f.snapshot().await;
    assert_eq!(snap["gpus"], json!({"0": "m1"}));
    assert_eq!(snap["models"].as_object().unwrap().len(), 1);
    assert!(snap["generations"].get("m2").is_none());
    assert_eq!(f.engines.running(), 1);
    // The GPU claim routes are gone: a load is the only claimer.
    let req = Request::builder()
        .method(Method::POST)
        .uri(format!("{P}/models/m2/gpus"))
        .body(Body::from(gpus("m2", &[1]).to_string()))
        .unwrap();
    let resp = f.app.clone().oneshot(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::NOT_FOUND);
    f.stop().await;
}

#[tokio::test]
async fn load_spawn_failure_releases_claim() {
    let f = Fixture::new();
    let port = f.allocate().await;
    let (status, v) = f
        .load(
            "m1",
            port,
            gpus("m1", &[0, 1]),
            &["no-such-engine-xyz", "--port=1"],
        )
        .await;
    // The spawn error exactly as the engines route answers it (MR2).
    assert_eq!(status, StatusCode::CONFLICT);
    assert_eq!(
        v,
        json!({
            "detail": "spawn failed",
            "errno": 2,
            "strerror": "No such file or directory",
            "filename": "no-such-engine-xyz",
        })
    );
    let snap = f.snapshot().await;
    assert_eq!(snap["models"], json!({}));
    assert_eq!(snap["gpus"], json!({}));
    assert_eq!(snap["generations"], json!({}));
    // The port is the caller's to release: still in use.
    let port2 = f.allocate().await;
    assert_ne!(port2, port);
    // Another model may take the GPUs now.
    let (status, v) = f.load_on("m2", port2, &[1], SLEEP).await;
    assert_eq!(status, StatusCode::OK, "{v}");

    // A load body that does not parse claims nothing, and leaves a running model's claim.
    for id in ["m3", "m2"] {
        let (status, _) = f
            .post(
                &format!("/models/{id}/load"),
                json!({"port": port, "claim": gpus(id, &[3]), "spawn": {"argv": []}}),
            )
            .await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    }
    assert_eq!(f.snapshot().await["gpus"], json!({"1": "m2"}));
    f.stop().await;
}

/// Controller ruling on MR4 Task 2: the claim, the spawn and the registration are one step
/// under the load lock, so an unload of the same model sent while a slow spawn is in
/// flight waits for the load and then unloads what it registered; it can never free the
/// claim between the claim and the spawn.
#[tokio::test]
async fn unload_between_claim_and_spawn_cannot_free_the_claim() {
    let f = Fixture::new();
    f.models.delay_spawn(Duration::from_millis(500));
    let port = f.allocate().await;
    let load = f.load_on("m1", port, &[0], SLEEP);
    let unload = async {
        // The load has claimed GPU 0 and is in its (slow) spawn.
        tokio::time::sleep(Duration::from_millis(150)).await;
        assert_eq!(f.snapshot().await["gpus"], json!({"0": "m1"}));
        let started = Instant::now();
        let got = f.unload("m1", true).await;
        (got, started.elapsed())
    };
    let ((status, loaded), (unloaded, waited)) = tokio::join!(load, unload);
    assert_eq!(status, StatusCode::OK, "{loaded}");
    assert_eq!(loaded["generation"], 1);
    // The unload waited for the load, then stopped the engine the load registered.
    assert!(waited >= Duration::from_millis(250), "{waited:?}");
    assert_eq!(unloaded, (StatusCode::OK, json!({"returncode": -15})));
    assert!(!f.engines.is_running(loaded["run_id"].as_str().unwrap()));
    let snap = f.snapshot().await;
    assert_eq!(snap["models"], json!({}));
    assert_eq!(snap["gpus"], json!({}));
    assert_eq!(f.engines.running(), 0);
}

#[tokio::test]
async fn mark_transitions_and_texts() {
    let f = Fixture::new();
    let port = f.allocate().await;
    let (status, v) = f.mark("m1", "warming").await;
    assert_eq!(status, StatusCode::CONFLICT);
    assert_eq!(
        v,
        json!({"detail": "cannot mark warming from state None: expected LOADING", "kind": "bad_state"})
    );
    f.load_sh("m1", port, SLEEP).await;
    let (status, v) = f.mark("m1", "ready").await;
    assert_eq!(status, StatusCode::CONFLICT);
    assert_eq!(
        v["detail"],
        "cannot mark ready from state ModelState.LOADING: expected WARMING"
    );
    let (status, v) = f.mark("m1", "warming").await;
    assert_eq!((status, v), (StatusCode::OK, json!({})));
    assert_eq!(f.snapshot().await["models"]["m1"]["state"], "warming");
    let (_, v) = f.mark("m1", "warming").await;
    assert_eq!(
        v["detail"],
        "cannot mark warming from state ModelState.WARMING: expected LOADING"
    );
    let (status, _) = f.mark("m1", "ready").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(f.snapshot().await["models"]["m1"]["state"], "ready");
    let (_, v) = f.mark("m1", "ready").await;
    assert_eq!(
        v["detail"],
        "cannot mark ready from state ModelState.READY: expected WARMING"
    );
    let (status, _) = f.mark("m1", "loading").await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    f.stop().await;
}

#[tokio::test]
async fn unload_refused_unless_ready() {
    let f = Fixture::new();
    let port = f.allocate().await;
    f.load_sh("m1", port, SLEEP).await;
    let refused = |state: &str| {
        json!({
            "detail": format!("refusing to unload model 'm1': state is {state}, not READY (pass force=True to override)"),
            "kind": "unload_refused",
            "state": state,
        })
    };
    let (status, v) = f.unload("m1", false).await;
    assert_eq!((status, v), (StatusCode::CONFLICT, refused("LOADING")));
    f.mark("m1", "warming").await;
    let (status, v) = f.unload("m1", false).await;
    assert_eq!((status, v), (StatusCode::CONFLICT, refused("WARMING")));
    assert_eq!(f.engines.running(), 1);
    f.mark("m1", "ready").await;
    let (status, v) = f.unload("m1", false).await;
    assert_eq!((status, v), (StatusCode::OK, json!({"returncode": -15})));
    assert_eq!(f.engines.running(), 0);
    assert_eq!(f.snapshot().await["models"], json!({}));
    // An unknown model: nothing to refuse, nothing to stop.
    let (status, v) = f.unload("nope", false).await;
    assert_eq!((status, v), (StatusCode::OK, json!({"returncode": null})));
}

#[tokio::test]
async fn unload_force_while_loading() {
    let f = Fixture::new();
    let port = f.allocate().await;
    f.load_on("m1", port, &[0], SLEEP).await;
    let (status, v) = f.unload("m1", true).await;
    assert_eq!((status, v), (StatusCode::OK, json!({"returncode": -15})));
    let snap = f.snapshot().await;
    assert_eq!(snap["models"], json!({}));
    assert_eq!(snap["gpus"], json!({}));
    assert_eq!(snap["generations"], json!({"m1": 1}));
    assert_eq!(f.engines.running(), 0);
    // The port went back to the front of the pool.
    assert_eq!(f.allocate().await, port);
}

#[tokio::test]
async fn unload_releases_on_terminate_failure() {
    let f = Fixture::new();
    let port = f.allocate().await;
    let (_, loaded) = f.load_on("m1", port, &[0], SLEEP).await;
    f.models.fail_terminate(true);
    let (status, v) = f.unload("m1", true).await;
    assert_eq!((status, v), (StatusCode::OK, json!({"returncode": null})));
    let snap = f.snapshot().await;
    assert_eq!(snap["models"], json!({}));
    assert_eq!(snap["gpus"], json!({}));
    assert_eq!(f.allocate().await, port);
    // The engine outlived the failed terminate; its later exit changes nothing.
    assert!(f.engines.is_running(loaded["run_id"].as_str().unwrap()));
    let port2 = f.allocate().await;
    let (status, v) = f.load_on("m2", port2, &[0], SLEEP).await;
    assert_eq!(status, StatusCode::OK, "{v}");
    f.engines
        .terminate(loaded["run_id"].as_str().unwrap(), Duration::from_secs(1))
        .await;
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert_eq!(f.snapshot().await["gpus"], json!({"0": "m2"}));
    f.stop().await;
}

/// Polls the snapshot until `pred` holds (10 s at most).
async fn until(f: &Fixture, pred: impl Fn(&Value) -> bool) -> Value {
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        let snap = f.snapshot().await;
        if pred(&snap) {
            return snap;
        }
        assert!(Instant::now() < deadline, "never: {snap}");
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

#[tokio::test]
async fn exit_releases_port_and_gpus() {
    let f = Fixture::new();
    let port = f.allocate().await;
    f.load_on("m1", port, &[0], "sleep 0.3; exit 3").await;
    // The long poll answers as soon as the engine exits.
    let started = Instant::now();
    let (status, v) = f.get("/models/m1/exit?generation=1&timeout_s=10").await;
    assert_eq!(
        (status, v),
        (StatusCode::OK, json!({"exited": true, "returncode": 3}))
    );
    assert!(started.elapsed() < Duration::from_secs(5));
    // By then lmw had released everything, with no call from the app.
    let snap = f.snapshot().await;
    assert_eq!(snap["models"], json!({}));
    assert_eq!(snap["gpus"], json!({}));
    assert_eq!(snap["generations"], json!({"m1": 1}));
    assert_eq!(f.allocate().await, port);
    // Another model may take the GPU.
    let port2 = f.allocate().await;
    assert_eq!(f.load_on("m2", port2, &[0], SLEEP).await.0, StatusCode::OK);
    f.stop().await;
}

#[tokio::test]
async fn generation_survives_unload_and_exit() {
    let f = Fixture::new();
    let port = f.allocate().await;
    f.load_sh("m1", port, SLEEP).await;
    // Running: the long poll times out.
    let (_, v) = f.get("/models/m1/exit?generation=1&timeout_s=0.1").await;
    assert_eq!(v, json!({"exited": false}));
    f.unload("m1", true).await;
    // The unload is recorded as generation 1's exit.
    let (_, v) = f.get("/models/m1/exit?generation=1&timeout_s=0").await;
    assert_eq!(v, json!({"exited": true, "returncode": -15}));

    let port = f.allocate().await;
    let (_, v) = f.load_sh("m1", port, "exit 3").await;
    assert_eq!(v["generation"], 2);
    let (_, v) = f.get("/models/m1/exit?generation=2&timeout_s=10").await;
    assert_eq!(v, json!({"exited": true, "returncode": 3}));
    until(&f, |s| s["models"] == json!({})).await;
    // An older generation than the newest record: exited, its code no longer known.
    let (_, v) = f.get("/models/m1/exit?generation=1&timeout_s=0").await;
    assert_eq!(v, json!({"exited": true, "returncode": -1}));

    let port = f.allocate().await;
    let (_, v) = f.load_sh("m1", port, SLEEP).await;
    assert_eq!(v["generation"], 3);
    assert_eq!(f.snapshot().await["generations"], json!({"m1": 3}));
    let (_, v) = f.get("/models/m1/exit?generation=2&timeout_s=0").await;
    assert_eq!(v, json!({"exited": true, "returncode": 3}));
    let (_, v) = f.get("/models/m1/exit?generation=3&timeout_s=0").await;
    assert_eq!(v, json!({"exited": false}));
    let (status, _) = f.get("/models/m1/exit?timeout_s=0").await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    f.stop().await;
    // lmw's own exit stop: the model's run is stopped and its exit recorded.
    let (_, v) = f.get("/models/m1/exit?generation=3&timeout_s=10").await;
    assert_eq!(v, json!({"exited": true, "returncode": -15}));
}

#[tokio::test]
async fn claims_holder_semantics() {
    let f = Fixture::new();
    let claim = |holder: &'static str| {
        let f = &f;
        async move { f.post("/models/m1/claim", json!({"holder": holder})).await }
    };
    assert_eq!(
        claim("load").await,
        (StatusCode::OK, json!({"holder": null}))
    );
    assert_eq!(claim("load").await.1, json!({"holder": null}), "idempotent");
    assert_eq!(claim("watchdog").await.1, json!({"holder": "load"}));
    let (status, v) = f
        .post("/models/m1/release-claim", json!({"holder": "watchdog"}))
        .await;
    assert_eq!((status, v), (StatusCode::OK, json!({})));
    assert_eq!(f.snapshot().await["claims"], json!({"m1": "load"}));
    f.post("/models/m1/release-claim", json!({"holder": "load"}))
        .await;
    assert_eq!(f.snapshot().await["claims"], json!({}));
    assert_eq!(claim("watchdog").await.1, json!({"holder": null}));
    assert_eq!(f.snapshot().await["claims"], json!({"m1": "watchdog"}));
    // Claims are not model registration: no entry, no generation.
    let snap = f.snapshot().await;
    assert_eq!(snap["models"], json!({}));
    assert_eq!(snap["generations"], json!({}));
}

#[tokio::test]
async fn snapshot_shape() {
    let f = Fixture::new();
    let empty = f.snapshot().await;
    assert_eq!(
        empty,
        json!({"models": {}, "generations": {}, "claims": {}, "gpus": {}})
    );
    let port = f.allocate().await;
    f.post("/models/m1/claim", json!({"holder": "load"})).await;
    let (_, loaded) = f.load_on("m1", port, &[0, 2], SLEEP).await;
    let snap = f.snapshot().await;
    assert_eq!(
        snap,
        json!({
            "models": {"m1": {
                "run_id": loaded["run_id"],
                "port": port,
                "host": "127.0.0.1",
                "state": "loading",
                "generation": 1,
                "meta": {"overrides": {"a": 1}, "variant": "v", "engine_model_id": "e", "kv_load": null},
                "pid": loaded["pid"],
            }},
            "generations": {"m1": 1},
            "claims": {"m1": "load"},
            "gpus": {"0": "m1", "2": "m1"},
        })
    );
    let keys: Vec<&String> = snap["models"]["m1"].as_object().unwrap().keys().collect();
    assert_eq!(
        keys,
        [
            "run_id",
            "port",
            "host",
            "state",
            "generation",
            "meta",
            "pid"
        ]
    );
    f.stop().await;
}

#[tokio::test]
async fn unified_admission_route() {
    let f = Fixture::new();
    let gib: i64 = 1 << 30;
    let (status, v) = f
        .post(
            "/admission",
            json!({"kind": "unified", "budget_bytes": 10 * gib}),
        )
        .await;
    assert_eq!((status, v), (StatusCode::OK, json!({})));
    let load = |id: &'static str, weights: Value| {
        let f = &f;
        async move {
            let port = f.allocate().await;
            f.load(
                id,
                port,
                json!({"gpu_indices": [0], "label": id, "weights_bytes": weights,
                       "kv": {"nbytes": 0, "context": 0, "firm": false}}),
                &["sh", "-c", SLEEP],
            )
            .await
        }
    };
    // Both on GPU 0: unified memory admits by bytes, not by GPU.
    assert_eq!(load("a", json!(4 * gib)).await.0, StatusCode::OK);
    assert_eq!(load("b", json!(4 * gib)).await.0, StatusCode::OK);
    assert_eq!(f.snapshot().await["gpus"], json!({}));
    // Over budget: refused with the admission's text, nothing spawned.
    let (status, v) = load("c", json!(4 * gib)).await;
    assert_eq!(status, StatusCode::CONFLICT);
    assert_eq!(v["kind"], "gpu_conflict");
    assert!(
        v["detail"]
            .as_str()
            .unwrap()
            .starts_with("Not enough unified memory to load 'c'"),
        "{v}"
    );
    // A negative estimate is an unknown size: refused as one.
    let (status, v) = load("c", json!(-5)).await;
    assert_eq!(status, StatusCode::CONFLICT);
    assert_eq!(v["kind"], "gpu_conflict");
    let (_, zero) = load("c", json!(0)).await;
    assert_eq!(v, zero);
    assert_eq!(f.engines.running(), 2);
    // Not while anything is held.
    let (status, v) = f.post("/admission", json!({"kind": "gpus"})).await;
    assert_eq!(
        (status, v),
        (
            StatusCode::CONFLICT,
            json!({"detail": "admission already has claims", "kind": "admission_busy"})
        )
    );
    f.unload("a", true).await;
    f.unload("b", true).await;
    let (status, _) = f.post("/admission", json!({"kind": "gpus"})).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(load("a", json!(null)).await.0, StatusCode::OK);
    assert_eq!(load("b", json!(null)).await.0, StatusCode::CONFLICT);
    let (status, _) = f.post("/admission", json!({"kind": "apple"})).await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    f.stop().await;
}

#[tokio::test]
async fn port_routes() {
    let f = Fixture::new();
    assert_eq!(f.allocate().await, 10000);
    assert_eq!(f.allocate().await, 10001);
    let (status, v) = f.post("/ports/release", json!({"port": 10000})).await;
    assert_eq!((status, v), (StatusCode::OK, json!({})));
    assert_eq!(f.allocate().await, 10000);
    for _ in 10002..=10999 {
        f.allocate().await;
    }
    let (status, v) = f
        .call(Method::POST, &format!("{P}/ports/allocate"), None)
        .await;
    assert_eq!(
        (status, v),
        (
            StatusCode::CONFLICT,
            json!({"detail": "no free ports in subprocess range", "kind": "port_exhausted"})
        )
    );
}
