//! The watchdog's streaks and restart budget (`lmw::engine::watch`), ports of
//! `tests/unit/test_engine_watchdog.py`, against a fake engine and a model table entry.

use std::collections::BTreeSet;
use std::sync::atomic::{AtomicU16, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use axum::body::Body;
use axum::http::{Method, Request, StatusCode};
use http_body_util::BodyExt;
use serde_json::{json, Value};
use tower::ServiceExt;

use lmw::engine::load::proxy::EnvSource;
use lmw::engine::supervisor::models::ModelTable;
use lmw::engine::table::EngineTable;
use lmw::engine::watch::{RestartBudget, Watch, WatchAnswer};

const P: &str = "/internal/v1";

// ---- the budget -----------------------------------------------------------------

#[test]
fn budget_allows_up_to_max_then_refuses() {
    let mut b = RestartBudget::default();
    for t in [100.0, 101.0, 102.0] {
        assert!(b.charge("m", t, 3, 3600.0), "at {t}");
    }
    assert!(!b.charge("m", 103.0, 3, 3600.0));
}

#[test]
fn budget_forgets_events_outside_the_window() {
    let mut b = RestartBudget::default();
    b.record("m", 0.0);
    assert!(!b.allow("m", 30.0, 1, 60.0));
    assert!(b.allow("m", 100.0, 1, 60.0));
}

#[test]
fn budget_reset_on_recovery() {
    let mut b = RestartBudget::default();
    b.record("m", 0.0);
    assert!(!b.allow("m", 1.0, 1, 3600.0));
    b.reset("m");
    assert!(b.allow("m", 2.0, 1, 3600.0));
}

#[test]
fn lower_max_applies_to_history() {
    let mut b = RestartBudget::default();
    b.record("m", 0.0);
    assert!(b.allow("m", 1.0, 3, 3600.0));
    assert!(!b.allow("m", 1.0, 1, 3600.0));
}

#[test]
fn max_zero_never_allows() {
    let mut b = RestartBudget::default();
    assert!(!b.allow("m", 0.0, 0, 3600.0));
    assert!(!b.allow("m", 0.0, -1, 3600.0));
    assert!(!b.charge("m", 0.0, 0, 3600.0));
}

#[test]
fn charge_records_only_when_allowed() {
    let mut b = RestartBudget::default();
    assert!(b.charge("m", 0.0, 1, 3600.0));
    assert!(!b.charge("m", 1.0, 1, 3600.0));
    // One event held: a window that ends between the two keeps only the first's age.
    assert!(!b.allow("m", 2.0, 1, 3600.0));
    assert!(
        b.allow("m", 3601.0, 1, 3600.0),
        "the refused charge left no event"
    );
}

#[test]
fn charge_is_one_ceiling_for_both_paths() {
    let mut b = RestartBudget::default();
    assert!(b.charge("m", 0.0, 3, 3600.0));
    assert!(b.charge("m", 1.0, 3, 3600.0));
    assert!(b.charge("m", 2.0, 3, 3600.0));
    assert!(!b.charge("m", 3.0, 3, 3600.0));
}

// ---- the streak -----------------------------------------------------------------

/// A fake engine answering the status in `status`, counting its GETs of `/health`.
struct Engine {
    port: u16,
    status: Arc<AtomicU16>,
    gets: Arc<AtomicUsize>,
}

async fn engine() -> Engine {
    let status = Arc::new(AtomicU16::new(200));
    let gets = Arc::new(AtomicUsize::new(0));
    let (s, g) = (Arc::clone(&status), Arc::clone(&gets));
    let app = axum::Router::new().route(
        "/health",
        axum::routing::get(move || {
            let (s, g) = (Arc::clone(&s), Arc::clone(&g));
            async move {
                g.fetch_add(1, Ordering::SeqCst);
                (
                    StatusCode::from_u16(s.load(Ordering::SeqCst)).unwrap(),
                    "body",
                )
            }
        }),
    );
    let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = l.local_addr().unwrap().port();
    tokio::spawn(async move { axum::serve(l, app).await.unwrap() });
    Engine { port, status, gets }
}

struct Fixture {
    engines: EngineTable,
    models: ModelTable,
    watch: Watch,
    eng: Engine,
    _dir: tempfile::TempDir,
}

/// A model `m` registered on the fake engine's port.
async fn fixture() -> Fixture {
    let eng = engine().await;
    let engines = EngineTable::new();
    let models = ModelTable::new(engines.clone());
    let dir = tempfile::tempdir().unwrap();
    let body = json!({
        "port": eng.port,
        "claim": {"gpu_indices": [], "label": null, "weights_bytes": null, "kv": null},
        "spawn": {
            "model_id": "m",
            "argv": ["sh", "-c", "exec sleep 600"],
            "env": {"PATH": "/bin:/usr/bin"},
            "log_dir": dir.path(),
            "log_max_bytes": 0,
        },
        "meta": {},
    });
    let app = lmw::engine::supervisor::api::router(models.clone());
    let resp = app
        .oneshot(
            Request::builder()
                .method(Method::POST)
                .uri(format!("{P}/models/m/load"))
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    // A fixed, empty environment: the probes must not read the process's HTTP_PROXY.
    let watch = Watch::with_env(Arc::clone(models.clock()), EnvSource::fixed(&[]));
    Fixture {
        engines,
        models,
        watch,
        eng,
        _dir: dir,
    }
}

impl Fixture {
    fn set(&self, status: u16) {
        self.eng.status.store(status, Ordering::SeqCst);
    }

    async fn probe(&self, threshold: i64) -> WatchAnswer {
        self.watch
            .health_watch(&self.models, "m", "/health", threshold)
            .await
    }

    async fn stop(&self) {
        self.engines.terminate_all(Duration::from_secs(1)).await;
    }
}

fn probed(a: WatchAnswer) -> (bool, u32, bool, bool) {
    match a {
        WatchAnswer::Probed {
            healthy,
            fails,
            due,
            recovered,
            ..
        } => (healthy, fails, due, recovered),
        WatchAnswer::NotProbed => panic!("not probed"),
    }
}

#[tokio::test]
async fn streak_counts_failures_below_threshold() {
    let f = fixture().await;
    f.set(500);
    assert_eq!(probed(f.probe(3).await), (false, 1, false, false));
    assert_eq!(probed(f.probe(3).await), (false, 2, false, false));
    f.stop().await;
}

#[tokio::test]
async fn streak_due_at_threshold_then_resets() {
    let f = fixture().await;
    f.set(500);
    f.probe(3).await;
    f.probe(3).await;
    assert_eq!(probed(f.probe(3).await), (false, 3, true, false));
    assert_eq!(probed(f.probe(3).await), (false, 1, false, false));
    f.stop().await;
}

#[tokio::test]
async fn detail_is_the_probe_text() {
    let f = fixture().await;
    f.set(503);
    match f.probe(3).await {
        WatchAnswer::Probed { detail, .. } => assert_eq!(detail, "HTTP 503: body"),
        a => panic!("{a:?}"),
    }
    f.stop().await;
}

#[tokio::test]
async fn recovery_resets_streak_and_budget() {
    let f = fixture().await;
    f.set(500);
    f.probe(3).await;
    assert!(f.watch.restart_budget("m", 3, 3600.0));
    f.set(200);
    assert_eq!(probed(f.probe(3).await), (true, 0, false, true));
    assert_eq!(f.watch.view(), json!({"streaks": {}, "restarts": {}}));
    assert_eq!(probed(f.probe(3).await), (true, 0, false, false));
    f.stop().await;
}

#[tokio::test]
async fn threshold_from_each_call() {
    let f = fixture().await;
    f.set(500);
    f.probe(3).await;
    f.probe(3).await;
    assert_eq!(probed(f.probe(2).await), (false, 3, true, false));
    f.stop().await;
}

#[tokio::test]
async fn unknown_model_is_not_probed() {
    let f = fixture().await;
    let a = f.watch.health_watch(&f.models, "other", "/health", 3).await;
    assert_eq!(a, WatchAnswer::NotProbed);
    assert_eq!(a.to_json(), json!({"probed": false}));
    assert_eq!(f.eng.gets.load(Ordering::SeqCst), 0);
    f.stop().await;
}

#[tokio::test]
async fn retain_drops_other_streaks() {
    let f = fixture().await;
    f.set(500);
    f.probe(3).await;
    f.watch.retain(&BTreeSet::from(["x".to_string()]));
    assert_eq!(f.watch.view()["streaks"], json!({}));
    f.probe(3).await;
    f.watch.retain(&BTreeSet::from(["m".to_string()]));
    assert_eq!(f.watch.view()["streaks"], json!({"m": 1}));
    f.stop().await;
}

// ---- the routes -----------------------------------------------------------------

async fn call(f: &Fixture, method: Method, path: &str, body: &str) -> (StatusCode, Value) {
    let app = lmw::engine::watch_api::router(f.models.clone(), f.watch.clone());
    let resp = app
        .oneshot(
            Request::builder()
                .method(method)
                .uri(format!("{P}{path}"))
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    let status = resp.status();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (status, serde_json::from_slice(&bytes).unwrap())
}

#[tokio::test]
async fn routes_answer_the_documented_shapes() {
    let f = fixture().await;
    f.set(500);
    let hw = r#"{"health_path":"/health","failure_threshold":3}"#;
    let (s, v) = call(&f, Method::POST, "/models/m/health-watch", hw).await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(
        v,
        json!({"probed": true, "healthy": false, "detail": "HTTP 500: body",
               "fails": 1, "due": false, "recovered": false})
    );
    let (s, v) = call(&f, Method::POST, "/models/zz/health-watch", hw).await;
    assert_eq!((s, v), (StatusCode::OK, json!({"probed": false})));
    f.probe(3).await;
    let (s, v) = call(
        &f,
        Method::POST,
        "/models/m/restart-budget",
        r#"{"max_restarts":3,"window_s":3600.0}"#,
    )
    .await;
    assert_eq!((s, v), (StatusCode::OK, json!({"allowed": true})));
    let (s, v) = call(&f, Method::GET, "/watchdog", "").await;
    assert_eq!(
        (s, v),
        (
            StatusCode::OK,
            json!({"streaks": {"m": 2}, "restarts": {"m": 1}})
        )
    );
    let (s, v) = call(&f, Method::POST, "/watchdog/retain", r#"{"model_ids":[]}"#).await;
    assert_eq!((s, v), (StatusCode::OK, json!({})));
    let (_, v) = call(&f, Method::GET, "/watchdog", "").await;
    assert_eq!(v["streaks"], json!({}));
    f.stop().await;
}

#[tokio::test]
async fn routes_refuse_a_missing_field_with_422() {
    let f = fixture().await;
    for (path, body) in [
        ("/models/m/health-watch", r#"{"health_path":"/health"}"#),
        ("/models/m/restart-budget", r#"{"max_restarts":3}"#),
        ("/watchdog/retain", "{}"),
    ] {
        let (s, v) = call(&f, Method::POST, path, body).await;
        assert_eq!(s, StatusCode::UNPROCESSABLE_ENTITY, "{path}");
        assert!(v["detail"].is_string());
    }
    f.stop().await;
}
