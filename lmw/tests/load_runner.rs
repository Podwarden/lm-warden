//! The load runner end to end (`engine::load::runner`, wired by `engine::supervisor`): a
//! model loaded through `POST models/{id}/load` with `meta.runner` gets a runner that waits
//! for its health endpoint (a fake engine: an HTTP server whose `/health` turns 200 on
//! demand), follows its log (a file the test appends to), evaluates the stall policy and
//! records the load outcome; the state transitions drive its tracker. Short intervals and
//! policies keep every case well under a few seconds.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU16, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::http::{Method, Request, StatusCode};
use axum::Router;
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

use lmw::engine::load::parse::Step;
use lmw::engine::load::policy::{Verdict, VerdictState};
use lmw::engine::load::runner::{
    BoxFuture, Clock, LoadDeps, LoadHost, LoadOutcome, OutcomeKind, Timings, VitalsSource,
    VitalsTarget,
};
use lmw::engine::load::tracker::VitalsSample;
use lmw::engine::supervisor::api::router;
use lmw::engine::supervisor::models::{ModelTable, UNLOAD_GRACE};
use lmw::engine::table::EngineTable;

const P: &str = "/internal/v1";
const SLEEP: &str = "exec sleep 600";

/// A fake engine's health endpoint: `GET /health` answers the status in `status`.
struct Health {
    port: u16,
    status: Arc<AtomicU16>,
}

impl Health {
    async fn start(status: u16) -> Health {
        let status = Arc::new(AtomicU16::new(status));
        let s = Arc::clone(&status);
        let app = Router::new().route(
            "/health",
            axum::routing::get(move || {
                let s = Arc::clone(&s);
                async move { StatusCode::from_u16(s.load(Ordering::SeqCst)).unwrap() }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        Health { port, status }
    }

    fn set(&self, status: u16) {
        self.status.store(status, Ordering::SeqCst);
    }
}

struct Fixture {
    engines: EngineTable,
    models: ModelTable,
    app: Router,
    dir: tempfile::TempDir,
}

fn fast() -> Timings {
    Timings {
        tick: Duration::from_millis(50),
        health_poll: Duration::from_millis(25),
        health_get_timeout: Duration::from_millis(500),
    }
}

impl Fixture {
    fn new(timings: Timings) -> Self {
        Self::with_deps(|_| LoadDeps {
            timings,
            ..LoadDeps::default()
        })
    }

    fn with_deps(deps: impl FnOnce(&EngineTable) -> LoadDeps) -> Self {
        let engines = EngineTable::new();
        let deps = deps(&engines);
        let models = ModelTable::with_load(engines.clone(), UNLOAD_GRACE, deps);
        Fixture {
            app: router(models.clone()),
            engines,
            models,
            dir: tempfile::tempdir().unwrap(),
        }
    }

    async fn post(&self, path: &str, body: Value) -> (StatusCode, Value) {
        let req = Request::builder()
            .method(Method::POST)
            .uri(format!("{P}{path}"))
            .header("content-type", "application/json")
            .body(Body::from(body.to_string()))
            .unwrap();
        let resp = self.app.clone().oneshot(req).await.unwrap();
        let status = resp.status();
        let bytes = resp.into_body().collect().await.unwrap().to_bytes();
        let v = serde_json::from_slice(&bytes)
            .unwrap_or_else(|e| panic!("{e}: {}", String::from_utf8_lossy(&bytes)));
        (status, v)
    }

    async fn get(&self, path: &str) -> (StatusCode, Value) {
        let req = Request::builder()
            .method(Method::GET)
            .uri(format!("{P}{path}"))
            .body(Body::empty())
            .unwrap();
        let resp = self.app.clone().oneshot(req).await.unwrap();
        let status = resp.status();
        let bytes = resp.into_body().collect().await.unwrap().to_bytes();
        let v = serde_json::from_slice(&bytes)
            .unwrap_or_else(|e| panic!("{e}: {}", String::from_utf8_lossy(&bytes)));
        (status, v)
    }

    fn log(&self, id: &str) -> PathBuf {
        self.dir.path().join(format!("{id}-runner.log"))
    }

    /// Loads `id` (`sh -c <script>`) on `port` with a runner of `backend` and `policy`;
    /// returns its generation.
    async fn load(&self, id: &str, port: u16, script: &str, backend: &str, policy: Value) -> u64 {
        let runner = json!({
            "health_path": "/health",
            "backend": backend,
            "policy": policy,
            "usual_total_s": null,
            "usual_steps": {},
            "log_path": self.log(id),
            "gpu_indices": [],
        });
        let (status, v) = self.load_raw(id, port, script, Some(runner)).await;
        assert_eq!(status, StatusCode::OK, "{v}");
        v["generation"].as_u64().unwrap()
    }

    async fn load_raw(
        &self,
        id: &str,
        port: u16,
        script: &str,
        runner: Option<Value>,
    ) -> (StatusCode, Value) {
        let mut meta = json!({"variant": "v"});
        if let Some(r) = runner {
            meta["runner"] = r;
        }
        self.post(
            &format!("/models/{id}/load"),
            json!({
                "port": port,
                "claim": {"gpu_indices": [], "label": null, "weights_bytes": null, "kv": null},
                "spawn": spawn_body(self.dir.path(), id, script),
                "meta": meta,
            }),
        )
        .await
    }

    fn append(&self, id: &str, text: &str) {
        let mut f = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(self.log(id))
            .unwrap();
        f.write_all(text.as_bytes()).unwrap();
    }

    async fn stop(&self) {
        self.engines.terminate_all(Duration::from_secs(1)).await;
    }
}

fn spawn_body(dir: &Path, id: &str, script: &str) -> Value {
    json!({
        "model_id": id,
        "argv": ["sh", "-c", script],
        "env": {"PATH": "/bin:/usr/bin"},
        "log_dir": dir,
        "log_max_bytes": 0,
    })
}

fn policy(warn_s: f64, give_up_s: f64, max_s: f64) -> Value {
    json!({"warn_s": warn_s, "give_up_s": give_up_s, "max_s": max_s})
}

/// A long policy: nothing gives up within a test.
fn calm() -> Value {
    policy(300.0, 1200.0, 7200.0)
}

/// Polls `f` until it holds, for at most 5 s.
async fn until(what: &str, f: impl Fn() -> bool) {
    let start = Instant::now();
    while !f() {
        assert!(
            start.elapsed() < Duration::from_secs(5),
            "timed out: {what}"
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

const WAIT: Duration = Duration::from_secs(5);

/// Waits for `id`'s first watcher tick (a verdict stored); the follower opened before it.
async fn first_tick(f: &Fixture, id: &str) {
    until("first tick", || f.models.registry().verdict(id).is_some()).await;
}

#[tokio::test]
async fn runner_reports_healthy() {
    let f = Fixture::new(fast());
    let health = Health::start(503).await;
    let g = f.load("m", health.port, SLEEP, "vllm", calm()).await;

    // Not healthy yet: the long poll answers not done after its timeout.
    assert!(f
        .models
        .load_outcome("m", g, Duration::from_millis(150))
        .await
        .is_none());
    assert_eq!(f.models.registry().active(), vec!["m".to_string()]);

    health.set(200);
    let out = f.models.load_outcome("m", g, WAIT).await.expect("done");
    assert_eq!(out.kind, OutcomeKind::Healthy);
    assert_eq!(out.reason, None);
    assert!(!out.fatal);
    assert!(
        out.elapsed_s > 0.0 && out.elapsed_s < 5.0,
        "{}",
        out.elapsed_s
    );
    assert_eq!(
        out.to_json(),
        json!({"done": true, "kind": "healthy", "reason": null, "fatal": false, "elapsed_s": out.elapsed_s})
    );
    // Healthy is not done: the progress entry stays until `ready` (warm-up is a step).
    assert_eq!(f.models.registry().active(), vec!["m".to_string()]);
    let snap = f.models.load_progress("m").expect("active");
    assert_eq!(snap["model_id"], "m");
    assert_eq!(snap["backend"], "vllm");
    assert_eq!(f.models.load_progress_all().len(), 1);
    f.stop().await;
}

#[tokio::test]
async fn runner_stops_on_exit() {
    let f = Fixture::new(fast());
    let health = Health::start(503).await;
    let g = f
        .load("m", health.port, "sleep 0.3; exit 3", "vllm", calm())
        .await;
    let out = f.models.load_outcome("m", g, WAIT).await.expect("done");
    assert_eq!(out.kind, OutcomeKind::Stopped);
    assert_eq!(out.reason, None);
    assert!(!out.fatal);
    // The entry of this generation is finished with the exit.
    assert!(f.models.registry().active().is_empty());
    assert!(f.models.load_progress("m").is_none());
    f.stop().await;
}

#[tokio::test]
async fn give_up_records_outcome_without_unloading() {
    let f = Fixture::new(fast());
    let health = Health::start(503).await;
    let g = f
        .load("m", health.port, SLEEP, "vllm", policy(0.5, 1.0, 60.0))
        .await;
    let out = f.models.load_outcome("m", g, WAIT).await.expect("done");
    assert_eq!(out.kind, OutcomeKind::GaveUp);
    assert!(!out.fatal);
    assert_eq!(out.reason.as_deref(), Some("no progress for 0 min"));
    assert!(out.elapsed_s >= 1.0, "{}", out.elapsed_s);
    // lmw does not unload: Python writes `failed` first, then force-unloads.
    let snap = f.models.snapshot();
    assert!(snap.models.contains_key("m"), "still registered");
    let run_id = snap.models["m"].run_id.clone();
    assert!(f.engines.is_running(&run_id));
    // The runner ended: its progress entry is finished.
    until("entry finished", || f.models.registry().active().is_empty()).await;
    // A later poll answers the same outcome.
    let again = f.models.load_outcome("m", g, Duration::ZERO).await.unwrap();
    assert_eq!(again, out);
    f.stop().await;
}

#[tokio::test]
async fn give_up_during_warmup_replaces_healthy() {
    // Python's `stop_event` set by a give-up during the warm-up: the poll after the probe
    // sees `gave_up` where the first one saw `healthy`.
    let f = Fixture::new(fast());
    let health = Health::start(200).await;
    let g = f
        .load("m", health.port, SLEEP, "vllm", policy(0.5, 1.0, 60.0))
        .await;
    let out = f.models.load_outcome("m", g, WAIT).await.expect("done");
    assert_eq!(out.kind, OutcomeKind::Healthy);
    let tracker = f.models.registry().get("m").expect("active");
    let (status, v) = f.post("/models/m/state", json!({"to": "warming"})).await;
    assert_eq!(status, StatusCode::OK, "{v}");
    until("gave up", || f.models.registry().active().is_empty()).await;
    let out = f.models.load_outcome("m", g, Duration::ZERO).await.unwrap();
    assert_eq!(out.kind, OutcomeKind::GaveUp);
    assert_eq!(out.reason.as_deref(), Some("no progress for 0 min"));
    // The give-up came during the warm-up: the step had started before it was recorded.
    let warmup_at = {
        let t = tracker.lock().unwrap();
        t.step_start_at(Step::Warmup).expect("warm-up started") - t.started_at
    };
    assert!(
        warmup_at <= out.elapsed_s,
        "{warmup_at} > {}",
        out.elapsed_s
    );
    f.stop().await;
}

#[tokio::test]
async fn health_timeout_after_max_s() {
    // The watcher ticks once at the start and then not again within the test, so the
    // health wait's hard deadline (max_s) decides, not the policy's own max_s give-up. The
    // 1.5 s cap leaves that first tick a wide margin to evaluate before the cap.
    let timings = Timings {
        tick: Duration::from_secs(30),
        ..fast()
    };
    let f = Fixture::new(timings);
    let health = Health::start(503).await;
    let g = f
        .load("m", health.port, SLEEP, "vllm", policy(300.0, 1200.0, 1.5))
        .await;
    let out = f.models.load_outcome("m", g, WAIT).await.expect("done");
    assert_eq!(out.kind, OutcomeKind::HealthTimeout);
    assert_eq!(out.reason, None);
    assert!(out.elapsed_s >= 1.5, "{}", out.elapsed_s);
    // The engine is left running (as today); the progress entry is finished.
    let snap = f.models.snapshot();
    assert!(f.engines.is_running(&snap.models["m"].run_id));
    until("entry finished", || f.models.registry().active().is_empty()).await;
    f.stop().await;
}

#[tokio::test]
async fn mlx_fatal_line_gives_up_fatal() {
    let f = Fixture::new(fast());
    let health = Health::start(503).await;
    let g = f.load("m", health.port, SLEEP, "mlx", calm()).await;
    // The first tick is done (its verdict stored): the follower is open at the end.
    first_tick(&f, "m").await;
    f.append(
        "m",
        "2026-12-08 INFO loading\nmlx_lm.server generation thread died: boom  \n",
    );
    let out = f.models.load_outcome("m", g, WAIT).await.expect("done");
    assert_eq!(out.kind, OutcomeKind::GaveUp);
    assert!(out.fatal);
    assert_eq!(
        out.reason.as_deref(),
        Some(
            "engine load failed and the engine will not recover \
             (mlx_lm.server generation thread died: boom)"
        )
    );
    assert!(f.models.snapshot().models.contains_key("m"));
    f.stop().await;
}

#[tokio::test]
async fn fatal_line_is_mlx_only() {
    let f = Fixture::new(fast());
    let health = Health::start(503).await;
    let g = f.load("m", health.port, SLEEP, "vllm", calm()).await;
    first_tick(&f, "m").await;
    f.append("m", "mlx_lm.server generation thread died: boom\n");
    assert!(f
        .models
        .load_outcome("m", g, Duration::from_millis(300))
        .await
        .is_none());
    f.stop().await;
}

#[tokio::test]
async fn old_generation_cannot_finish_new_entry() {
    let f = Fixture::new(fast());
    let health = Health::start(503).await;
    let g1 = f.load("m", health.port, SLEEP, "vllm", calm()).await;
    let (status, v) = f.post("/models/m/unload", json!({"force": true})).await;
    assert_eq!(status, StatusCode::OK, "{v}");
    let out1 = f.models.load_outcome("m", g1, WAIT).await.expect("done");
    assert_eq!(out1.kind, OutcomeKind::Stopped);

    let g2 = f.load("m", health.port, SLEEP, "vllm", calm()).await;
    assert_eq!(g2, g1 + 1);
    let reg = f.models.registry();
    assert_eq!(reg.active(), vec!["m".to_string()]);
    assert_eq!(reg.generation("m"), Some(g2));

    // The old generation finishing, or being ended, does not touch the new entry.
    reg.finish("m", g1);
    f.models.end_load("m", g1);
    assert_eq!(reg.active(), vec!["m".to_string()]);
    // An older generation asked: stopped. The new one is still loading.
    let old = f
        .models
        .load_outcome("m", g1, Duration::ZERO)
        .await
        .unwrap();
    assert_eq!(old.kind, OutcomeKind::Stopped);
    assert!(f
        .models
        .load_outcome("m", g2, Duration::from_millis(100))
        .await
        .is_none());
    // The new runner keeps running: it still reports healthy.
    health.set(200);
    let out2 = f.models.load_outcome("m", g2, WAIT).await.expect("done");
    assert_eq!(out2.kind, OutcomeKind::Healthy);

    // Its own generation ends it.
    f.models.end_load("m", g2);
    assert!(reg.active().is_empty());
    f.stop().await;
}

#[tokio::test]
async fn warming_and_ready_drive_tracker() {
    let f = Fixture::new(fast());
    let health = Health::start(200).await;
    let g = f.load("m", health.port, SLEEP, "vllm", calm()).await;
    let out = f.models.load_outcome("m", g, WAIT).await.expect("done");
    assert_eq!(out.kind, OutcomeKind::Healthy);

    let tracker = f.models.registry().get("m").expect("active");
    let (status, v) = f.post("/models/m/state", json!({"to": "warming"})).await;
    assert_eq!(status, StatusCode::OK, "{v}");
    assert_eq!(v, json!({}));
    {
        let t = tracker.lock().unwrap();
        assert!(t.step_start_at(Step::Warmup).is_some());
        assert!(!t.is_done());
    }
    tokio::time::sleep(Duration::from_millis(20)).await;

    let (status, v) = f.post("/models/m/state", json!({"to": "ready"})).await;
    assert_eq!(status, StatusCode::OK, "{v}");
    let total_s = v["total_s"].as_f64().expect("total_s");
    assert!(total_s > 0.0 && total_s < 5.0, "{v}");
    let steps = v["step_durations"].as_object().expect("step_durations");
    let warmup = steps["WARMUP"].as_f64().expect("warmup duration");
    assert!(warmup >= 0.015 && warmup <= total_s, "{v}");
    {
        let t = tracker.lock().unwrap();
        assert!(t.is_done());
        assert!((total_s - (t.step_end_at(Step::Warmup).unwrap() - t.started_at)).abs() < 1e-9);
    }
    // `ready` finishes the progress entry; the outcome stays healthy.
    assert!(f.models.registry().active().is_empty());
    let again = f.models.load_outcome("m", g, Duration::ZERO).await.unwrap();
    assert_eq!(again.kind, OutcomeKind::Healthy);
    f.stop().await;
}

#[tokio::test]
async fn no_runner_without_meta_runner() {
    let f = Fixture::new(fast());
    let health = Health::start(200).await;
    let (status, v) = f.load_raw("m", health.port, SLEEP, None).await;
    assert_eq!(status, StatusCode::OK, "{v}");
    let g = v["generation"].as_u64().unwrap();
    assert!(f.models.registry().active().is_empty());
    // No runner, no outcome of this generation: the poll answers stopped at once.
    let out = f.models.load_outcome("m", g, WAIT).await.unwrap();
    assert_eq!(out.kind, OutcomeKind::Stopped);
    // MR4's state answers.
    let (_, v) = f.post("/models/m/state", json!({"to": "warming"})).await;
    assert_eq!(v, json!({}));
    let (_, v) = f.post("/models/m/state", json!({"to": "ready"})).await;
    assert_eq!(v, json!({}));
    f.stop().await;
}

#[tokio::test]
async fn bad_runner_body_is_422_and_spawns_nothing() {
    let f = Fixture::new(fast());
    let (status, v) = f
        .load_raw("m", 10001, SLEEP, Some(json!({"backend": "vllm"})))
        .await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{v}");
    assert_eq!(f.engines.running(), 0);
    assert!(f.models.snapshot().models.is_empty());
}

#[tokio::test(flavor = "current_thread")]
async fn follower_starts_at_end_off_runtime() {
    let f = Fixture::new(fast());
    // Tens of MB written before the load, every line one that would end WEIGHTS.
    {
        let mut file = std::fs::File::create(f.log("m")).unwrap();
        let line = "INFO Loading weights took 1.00 s\n".repeat(1024);
        for _ in 0..1000 {
            file.write_all(line.as_bytes()).unwrap();
        }
    }
    let health = Health::start(503).await;
    let start = Instant::now();
    f.load("m", health.port, SLEEP, "vllm", calm()).await;
    assert!(
        start.elapsed() < Duration::from_secs(2),
        "{:?}",
        start.elapsed()
    );

    // A few ticks: nothing from before the start was replayed.
    tokio::time::sleep(Duration::from_millis(200)).await;
    let tracker = f.models.registry().get("m").expect("active");
    {
        let t = tracker.lock().unwrap();
        assert!(!t.is_step_done(Step::Weights));
        assert_eq!(t.last_log_line, None);
    }
    // A line written after the start is read.
    f.append("m", "INFO Loading weights took 2.00 s\n");
    let t2 = Arc::clone(&tracker);
    until("weights done", move || {
        t2.lock().unwrap().is_step_done(Step::Weights)
    })
    .await;
    f.stop().await;
}

#[cfg(target_os = "linux")]
#[tokio::test]
async fn real_vitals_feed_the_tracker() {
    use lmw::engine::load::vitals::HostVitals;
    let f = Fixture::with_deps(|engines| LoadDeps {
        timings: fast(),
        vitals: Arc::new(HostVitals::for_engines(engines.clone())),
        ..LoadDeps::default()
    });
    let health = Health::start(503).await;
    f.load("m", health.port, SLEEP, "vllm", calm()).await;
    let tracker = f.models.registry().get("m").expect("active");
    let t2 = Arc::clone(&tracker);
    until("a vitals sample", move || {
        t2.lock()
            .unwrap()
            .vitals
            .iter()
            .any(|v| v.cpu_seconds.is_some() && v.read_bytes.is_some())
    })
    .await;
    // No GPU in the test container: nothing attributable.
    assert!(tracker
        .lock()
        .unwrap()
        .vitals
        .iter()
        .all(|v| v.gpu_mem_mib.is_none()));
    f.stop().await;
}

fn give_up_verdict() -> Verdict {
    Verdict {
        state: VerdictState::GiveUp,
        stalled_for_s: 9.0,
        give_up_at_s: 9.0,
        reason: Some("no progress for 0 min".into()),
        hint: None,
        fatal: false,
    }
}

#[tokio::test]
async fn give_up_cannot_land_after_a_close() {
    // The interleaving of review minor 1, run by hand: the runner decided to give up (its
    // `current()` check passed), then `ready`, `end_load` or a removal closed the load,
    // then the give-up's `record` arrives. It must not replace the closed outcome.
    let f = Fixture::new(fast());
    let health = Health::start(200).await;
    let late = || LoadOutcome::gave_up(&give_up_verdict(), 9.0);

    // After `ready`.
    let g = f.load("m", health.port, SLEEP, "vllm", calm()).await;
    let out = f.models.load_outcome("m", g, WAIT).await.unwrap();
    assert_eq!(out.kind, OutcomeKind::Healthy);
    f.post("/models/m/state", json!({"to": "warming"})).await;
    f.post("/models/m/state", json!({"to": "ready"})).await;
    LoadHost::record(&f.models, "m", g, late());
    let now = f.models.load_outcome("m", g, Duration::ZERO).await.unwrap();
    assert_eq!(now.kind, OutcomeKind::Healthy);

    // After `end_load` (healthy, warming).
    let g = f.load("n", health.port, SLEEP, "vllm", calm()).await;
    f.models.load_outcome("n", g, WAIT).await.unwrap();
    f.post("/models/n/state", json!({"to": "warming"})).await;
    f.models.end_load("n", g);
    LoadHost::record(&f.models, "n", g, late());
    let now = f.models.load_outcome("n", g, Duration::ZERO).await.unwrap();
    assert_eq!(now.kind, OutcomeKind::Healthy);

    // After an unload while still loading: `stopped` stays.
    let health503 = Health::start(503).await;
    let g = f.load("o", health503.port, SLEEP, "vllm", calm()).await;
    f.post("/models/o/unload", json!({"force": true})).await;
    LoadHost::record(&f.models, "o", g, late());
    let now = f.models.load_outcome("o", g, Duration::ZERO).await.unwrap();
    assert_eq!(now.kind, OutcomeKind::Stopped);

    // A load closed before any outcome (`end_load` while loading) answers `stopped`.
    let g = f.load("p", health503.port, SLEEP, "vllm", calm()).await;
    f.models.end_load("p", g);
    LoadHost::record(&f.models, "p", g, late());
    let now = f.models.load_outcome("p", g, Duration::ZERO).await.unwrap();
    assert_eq!(now.kind, OutcomeKind::Stopped);
    f.stop().await;
}

/// Panics on every odd call, answers no sample on the even ones.
#[derive(Default)]
struct FlakyVitals {
    calls: std::sync::atomic::AtomicUsize,
}

impl VitalsSource for FlakyVitals {
    fn sample<'a>(
        &'a self,
        _target: &'a VitalsTarget,
        _clock: &'a dyn Clock,
    ) -> BoxFuture<'a, Option<VitalsSample>> {
        let n = self.calls.fetch_add(1, Ordering::SeqCst);
        Box::pin(async move {
            if n.is_multiple_of(2) {
                panic!("vitals probe exploded (test)");
            }
            None
        })
    }
}

#[tokio::test]
async fn a_panicking_tick_does_not_end_the_runner() {
    let vitals = Arc::new(FlakyVitals::default());
    let v = Arc::clone(&vitals);
    let f = Fixture::with_deps(move |_| LoadDeps {
        timings: fast(),
        vitals: v,
        ..LoadDeps::default()
    });
    let health = Health::start(503).await;
    let g = f.load("m", health.port, SLEEP, "vllm", calm()).await;
    // A tick that did not panic stored its verdict: the follower is open.
    first_tick(&f, "m").await;
    f.append("m", "INFO Loading weights took 2.00 s\n");
    let tracker = f.models.registry().get("m").expect("active");
    let t2 = Arc::clone(&tracker);
    until("weights done", move || {
        t2.lock().unwrap().is_step_done(Step::Weights)
    })
    .await;
    let v = Arc::clone(&vitals);
    until("several panics", move || {
        v.calls.load(Ordering::SeqCst) >= 4
    })
    .await;
    health.set(200);
    let out = f.models.load_outcome("m", g, WAIT).await.expect("done");
    assert_eq!(out.kind, OutcomeKind::Healthy);
    assert_eq!(f.models.registry().active(), vec!["m".to_string()]);
    f.stop().await;
}

#[tokio::test]
async fn ready_before_healthy_records_healthy() {
    // The `ready` mark of a load whose runner has not recorded an outcome yet (the health
    // wait's next GET had not come round): the load is healthy, not stopped.
    let f = Fixture::new(fast());
    let health = Health::start(503).await;
    let g = f.load("m", health.port, SLEEP, "vllm", calm()).await;
    let (status, v) = f.post("/models/m/state", json!({"to": "warming"})).await;
    assert_eq!(status, StatusCode::OK, "{v}");
    let (status, v) = f.post("/models/m/state", json!({"to": "ready"})).await;
    assert_eq!(status, StatusCode::OK, "{v}");
    let out = f
        .models
        .load_outcome("m", g, Duration::ZERO)
        .await
        .expect("done");
    assert_eq!(out.kind, OutcomeKind::Healthy);
    assert!(
        out.elapsed_s >= 0.0 && out.elapsed_s < 5.0,
        "{}",
        out.elapsed_s
    );
    assert!(f.models.registry().active().is_empty());
    f.stop().await;
}

#[tokio::test]
async fn load_routes_answer_outcome_progress_and_end() {
    let f = Fixture::new(fast());
    let health = Health::start(503).await;
    let g = f.load("m", health.port, SLEEP, "vllm", calm()).await;
    let outcome = |q: &str| format!("/models/m/load-outcome?generation={g}{q}");

    // Not done yet.
    let (status, v) = f.get(&outcome("&timeout_s=0")).await;
    assert_eq!((status, v), (StatusCode::OK, json!({"done": false})));

    // The progress routes: the raw snapshot plus the generation and the DP size.
    first_tick(&f, "m").await;
    let (status, list) = f.get("/load-progress").await;
    assert_eq!(status, StatusCode::OK, "{list}");
    let list = list.as_array().expect("a list").clone();
    assert_eq!(list.len(), 1);
    assert_eq!(list[0]["model_id"], "m");
    assert_eq!(list[0]["generation"], json!(g));
    assert_eq!(list[0]["dp_size"], json!(1));
    assert_eq!(list[0]["layout"], Value::Null);
    let (status, one) = f.get("/load-progress/m").await;
    assert_eq!(status, StatusCode::OK, "{one}");
    assert_eq!(one["model_id"], "m");
    assert_eq!(one["generation"], json!(g));
    assert!(one["vitals"]["gpu_mem_total_mib"].is_null());
    let (status, v) = f.get("/load-progress/nope").await;
    assert_eq!(
        (status, v),
        (StatusCode::NOT_FOUND, json!({"detail": "no active load"}))
    );

    // Healthy, answered by the long poll.
    health.set(200);
    let (status, v) = f.get(&outcome("&timeout_s=5")).await;
    assert_eq!(status, StatusCode::OK, "{v}");
    assert_eq!(v["done"], json!(true));
    assert_eq!(v["kind"], "healthy");
    assert_eq!(v["reason"], Value::Null);
    assert_eq!(v["fatal"], json!(false));
    assert!(v["elapsed_s"].as_f64().is_some(), "{v}");
    // `skip=healthy`: a healthy outcome is not an answer (the warm-up watch).
    let (status, v) = f.get(&outcome("&timeout_s=0&skip=healthy")).await;
    assert_eq!((status, v), (StatusCode::OK, json!({"done": false})));

    // `load-end` of another generation changes nothing; of this one ends the load.
    let (status, v) = f
        .post("/models/m/load-end", json!({"generation": g + 7}))
        .await;
    assert_eq!((status, v), (StatusCode::OK, json!({})));
    assert_eq!(f.models.registry().active(), vec!["m".to_string()]);
    let (status, v) = f.post("/models/m/load-end", json!({"generation": g})).await;
    assert_eq!((status, v), (StatusCode::OK, json!({})));
    let (status, list) = f.get("/load-progress").await;
    assert_eq!((status, list), (StatusCode::OK, json!([])));
    let (status, v) = f.get(&outcome("&timeout_s=0")).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(v["kind"], "healthy");

    // Bad queries and bodies.
    let (status, _) = f.get("/models/m/load-outcome?timeout_s=0").await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    let (status, _) = f.get(&outcome("&timeout_s=-1")).await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    let (status, _) = f.get(&outcome("&timeout_s=0&skip=maybe")).await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    let (status, _) = f.post("/models/m/load-end", json!({})).await;
    assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    f.stop().await;
}

#[tokio::test]
async fn a_closed_healthy_load_answers_a_skip_poll_as_stopped() {
    // The warm-up watch (`skip=healthy`) of a load that is then ended or made ready
    // must not poll `{"done": false}` forever: a closed record answers, as `stopped`.
    let f = Fixture::new(fast());
    let health = Health::start(200).await;
    let g = f.load("m", health.port, SLEEP, "vllm", calm()).await;
    let healthy = f.models.load_outcome("m", g, WAIT).await.expect("done");
    assert_eq!(healthy.kind, OutcomeKind::Healthy);
    f.post("/models/m/state", json!({"to": "warming"})).await;
    // Open: a skip poll waits.
    let (status, v) = f
        .get(&format!(
            "/models/m/load-outcome?generation={g}&timeout_s=0&skip=healthy"
        ))
        .await;
    assert_eq!((status, v), (StatusCode::OK, json!({"done": false})));
    // A watch already waiting is answered by the close.
    let m = f.models.clone();
    let waiting = tokio::spawn(async move {
        m.load_outcome_past("m", g, WAIT, Some(OutcomeKind::Healthy))
            .await
    });
    tokio::time::sleep(Duration::from_millis(50)).await;
    f.models.end_load("m", g);
    let out = tokio::time::timeout(Duration::from_secs(2), waiting)
        .await
        .expect("answered")
        .unwrap()
        .expect("done");
    assert_eq!(out.kind, OutcomeKind::Stopped);
    assert_eq!(out.elapsed_s, healthy.elapsed_s);
    // Without skip the closed outcome is still `healthy`.
    let plain = f.models.load_outcome("m", g, Duration::ZERO).await.unwrap();
    assert_eq!(plain.kind, OutcomeKind::Healthy);
    let (status, v) = f
        .get(&format!(
            "/models/m/load-outcome?generation={g}&timeout_s=5&skip=healthy"
        ))
        .await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(v["kind"], "stopped");
    f.stop().await;
}
