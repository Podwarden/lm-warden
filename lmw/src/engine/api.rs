//! The engine table on the internal API: the calls that replace
//! the Python engine drivers' `spawn`/`terminate`/`stats` and handle `wait`, in the
//! app. Unlike the GPU and system calls they carry no `gpu_probe_health`: the body
//! is the result itself.
//!
//! | Call | 200 body |
//! |---|---|
//! | `POST {PREFIX}/engines` ([`SpawnRequest`], or [`DockerSpawn`] with `"driver": "docker"`) | `{"run_id", "pid"}`; docker: `{"run_id", "pid": int or null, "host"}` |
//! | `GET {PREFIX}/engines/{run_id}/wait?timeout_s=<f>` | `{"exited": false}` or `{"exited": true, "returncode"}` |
//! | `POST {PREFIX}/engines/{run_id}/terminate` (`{"grace_s"}`) | `{"returncode"}` |
//! | `GET {PREFIX}/engines/{run_id}/stats` (docker runs) | `{"stats": <the daemon's one-shot stats> or null}` |
//!
//! A spawn body without `driver`, or with `"driver": "local"`, is a local process.
//!
//! A docker spawn runs in a task of its own that the route awaits ([`spawn_docker_detached`]):
//! it can take minutes (a pull), and a caller that goes away meanwhile must not cancel it
//! half-way (a pull lost, or a container created or started that no table knows of). With no
//! client read timeout on the app's side, the caller only goes away when the app cancelled
//! the load (a forced unload of a loading model, a shutdown) and released its GPUs: so a
//! container that started with no one left to take it is force-removed, never added. A local
//! spawn needs no task: a fork with no await between it and the run's insert, so a dropped
//! route cannot strand a child.
//!
//! Errors: an unknown run is `404 {"detail":"unknown engine run"}`; a body or query that
//! does not parse, an unknown `driver` or an empty `argv`, `422 {"detail": "<what>"}`; under a
//! memory-only Lens policy, an argv or env that would make the engine log prompt text, the same
//! `422` with the refusal (`engine::prompt_logging`); a
//! spawn whose exec (or log) fails `409 {"detail":"spawn failed","errno","strerror","filename"}`,
//! the fields of the `OSError` Python raises from it (`filename`: `argv[0]` for the exec,
//! else the log path that failed: the directory when it could not be made, else the log
//! file); a docker spawn the daemon refuses, or a `DOCKER_HOST` or TLS setting that is
//! refused, the same `409` with `errno` and `filename` null and `strerror`
//! `docker: <status> <message>` (or docker-py's text for the refusal, the `DOCKER_HOST`
//! password masked), and one whose daemon cannot be reached the same `409` with the connect's
//! `errno` and the socket path or `host:port` (the proxy's, when proxied) as `filename`; a
//! spawn once `lmw` is exiting
//! `503 {"detail":"lmw is stopping"}`; an engine that outlives its SIGKILL
//! `500 {"detail":"engine did not exit"}`; `stats` of a local run
//! `409 {"detail":"not a docker engine"}`. Another method on a route is `405`. The auth
//! layer and the `404` for other paths are the internal router's
//! ([`crate::internal::internal_router`]).

use std::ffi::CStr;
use std::time::Duration;

use axum::body::Bytes;
use axum::extract::Path;
use axum::http::{header, HeaderValue, StatusCode, Uri};
use axum::response::Response;
use axum::routing::{on, MethodFilter, MethodRouter};
use axum::Router;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::json;

use super::docker::run::DockerSpawn;
use super::table::{Caller, EngineTable, SpawnError, SpawnRequest, StatsOutcome, WaitOutcome};
use crate::internal::{detail, json_response, PREFIX};

/// `wait`'s long poll when the query has no `timeout_s`.
pub const WAIT_DEFAULT: Duration = Duration::from_secs(30);
/// The longest `wait` long poll; a longer `timeout_s` is cut to this.
pub const WAIT_MAX: Duration = Duration::from_secs(300);

#[derive(Deserialize)]
struct TerminateRequest {
    grace_s: f64,
}

#[derive(Serialize)]
struct SpawnFailed<'a> {
    detail: &'a str,
    errno: Option<i32>,
    strerror: String,
    filename: Option<String>,
}

/// Which driver a spawn body asks for.
#[derive(Deserialize)]
struct Driver {
    #[serde(default)]
    driver: Option<String>,
}

/// The four engine routes, for [`crate::internal::internal_router`] to merge behind its
/// auth layer.
pub fn router(engines: EngineTable) -> Router {
    let t = engines.clone();
    let spawn = only(MethodFilter::POST, "POST", move |body: Bytes| {
        let t = t.clone();
        async move { spawn_route(&t, &body).await }
    });
    let t = engines.clone();
    let wait = only(
        MethodFilter::GET,
        "GET",
        move |Path(run_id): Path<String>, uri: Uri| {
            let t = t.clone();
            async move { wait_route(&t, &run_id, uri.query()).await }
        },
    );
    let t = engines.clone();
    let stats = only(
        MethodFilter::GET,
        "GET",
        move |Path(run_id): Path<String>| {
            let t = t.clone();
            async move { stats_route(&t, &run_id).await }
        },
    );
    let t = engines;
    let terminate = only(
        MethodFilter::POST,
        "POST",
        move |Path(run_id): Path<String>, body: Bytes| {
            let t = t.clone();
            async move { terminate_route(&t, &run_id, &body).await }
        },
    );
    Router::new()
        .route(&format!("{PREFIX}/engines"), spawn)
        .route(&format!("{PREFIX}/engines/{{run_id}}/wait"), wait)
        .route(&format!("{PREFIX}/engines/{{run_id}}/terminate"), terminate)
        .route(&format!("{PREFIX}/engines/{{run_id}}/stats"), stats)
}

/// `handler` for `method` only; every other method is `405` with `Allow: <allow>`. `HEAD`
/// too: axum would otherwise serve it with a `GET` handler (a whole long poll, thrown away).
pub(crate) fn only<H, T>(method: MethodFilter, allow: &'static str, handler: H) -> MethodRouter
where
    H: axum::handler::Handler<T, ()>,
    T: 'static,
{
    let refuse = move || async move {
        let mut resp = detail(StatusCode::METHOD_NOT_ALLOWED, "method not allowed");
        resp.headers_mut()
            .insert(header::ALLOW, HeaderValue::from_static(allow));
        resp
    };
    on(method, handler)
        .on(MethodFilter::HEAD, refuse)
        .fallback(refuse)
}

fn unknown_run() -> Response {
    detail(StatusCode::NOT_FOUND, "unknown engine run")
}

pub(crate) fn unprocessable(what: impl std::fmt::Display) -> Response {
    detail(StatusCode::UNPROCESSABLE_ENTITY, &what.to_string())
}

/// The body as `T`, or the `422` saying why not.
pub(crate) fn parse_body<T: DeserializeOwned>(body: &[u8]) -> Result<T, Response> {
    serde_json::from_slice(body).map_err(|e| unprocessable(format_args!("invalid body: {e}")))
}

/// The C library's text for `errno` (what Python's `os.strerror` gives), without the
/// ` (os error N)` that `io::Error`'s `Display` adds.
pub(crate) fn strerror(errno: i32) -> String {
    let mut buf = [0 as libc::c_char; 256];
    // SAFETY: the XSI strerror_r (what the libc crate binds on every target) writes a
    // NUL-terminated string of at most `buf.len()` bytes into `buf`.
    let rc = unsafe { libc::strerror_r(errno, buf.as_mut_ptr(), buf.len()) };
    if rc != 0 {
        return format!("Unknown error {errno}");
    }
    // SAFETY: NUL-terminated by strerror_r on success.
    unsafe { CStr::from_ptr(buf.as_ptr()) }
        .to_string_lossy()
        .into_owned()
}

fn spawn_failed(e: &std::io::Error, filename: Option<String>) -> Response {
    let errno = e.raw_os_error();
    let body = SpawnFailed {
        detail: "spawn failed",
        errno,
        strerror: errno.map_or_else(|| e.to_string(), strerror),
        filename,
    };
    json_response(StatusCode::CONFLICT, &body)
}

/// A spawn that failed without an errno (the Docker daemon's refusal, a bad `DOCKER_HOST`).
fn spawn_failed_text(text: String) -> Response {
    let body = SpawnFailed {
        detail: "spawn failed",
        errno: None,
        strerror: text,
        filename: None,
    };
    json_response(StatusCode::CONFLICT, &body)
}

pub(crate) fn spawn_error(e: SpawnError) -> Response {
    match e {
        SpawnError::EmptyArgv => unprocessable("argv is empty"),
        SpawnError::Exec(e, argv0) => spawn_failed(&e, Some(argv0)),
        SpawnError::Log(e, path) => spawn_failed(&e, Some(path.display().to_string())),
        SpawnError::Closing => detail(StatusCode::SERVICE_UNAVAILABLE, "lmw is stopping"),
        SpawnError::DockerHost(text) => spawn_failed_text(text),
        SpawnError::DockerConnect(e, address) => spawn_failed(&e, Some(address)),
        SpawnError::Docker(e) => spawn_failed_text(e.to_string()),
        // No one reads it: the caller is gone.
        SpawnError::Abandoned => detail(StatusCode::SERVICE_UNAVAILABLE, "the caller went away"),
        SpawnError::PromptLogging(text) => unprocessable(text),
    }
}

/// A spawn body: a local process, or a container with `"driver": "docker"`.
pub enum SpawnBody {
    Local(SpawnRequest),
    Docker(DockerSpawn),
}

/// The spawn body, or the `422` saying why not (an unknown `driver` included).
pub(crate) fn parse_spawn(body: &[u8]) -> Result<SpawnBody, Response> {
    let driver: Driver = parse_body(body)?;
    match driver.driver.as_deref() {
        None | Some("local") => parse_body(body).map(SpawnBody::Local),
        Some("docker") => parse_body(body).map(SpawnBody::Docker),
        Some(other) => Err(unprocessable(format_args!("unknown driver: {other:?}"))),
    }
}

async fn spawn_route(engines: &EngineTable, body: &[u8]) -> Response {
    match parse_spawn(body) {
        Err(resp) => resp,
        Ok(SpawnBody::Local(req)) => match engines.spawn(req).await {
            Ok(spawned) => json_response(StatusCode::OK, &spawned),
            Err(e) => spawn_error(e),
        },
        Ok(SpawnBody::Docker(req)) => spawn_docker_detached(engines, req).await,
    }
}

/// [`EngineTable::spawn_docker_for`] in a task of its own, awaited here: dropping this
/// future (the app cancelled the load) leaves the spawn running to its end, so a pull is
/// never cut off half-way; the drop tells the spawn its caller is gone ([`Caller::leave`]),
/// and it then starts nothing after the pull, or force-removes the container it started
/// instead of adding the run. In the short window after the table added the run and before
/// the answer is taken, the run is taken back the same way ([`EngineTable::abandon_docker`]).
async fn spawn_docker_detached(engines: &EngineTable, req: DockerSpawn) -> Response {
    /// Tells the spawn its caller went away when the route's future is dropped.
    struct LeaveOnDrop(Caller);
    impl Drop for LeaveOnDrop {
        fn drop(&mut self) {
            self.0.leave();
        }
    }

    let (tx, rx) = tokio::sync::oneshot::channel();
    let caller = Caller::default();
    let _leave = LeaveOnDrop(caller.clone());
    let table = engines.clone();
    tokio::spawn(async move {
        let model_id = req.model_id.clone();
        let got = table.spawn_docker_for(req, &caller).await;
        if let Err(Ok(spawned)) = tx.send(got) {
            table.abandon_docker(&spawned.run_id, &model_id).await;
        }
    });
    match rx.await {
        Ok(Ok(spawned)) => json_response(StatusCode::OK, &spawned),
        Ok(Err(e)) => spawn_error(e),
        // The task panicked.
        Err(_) => {
            eprintln!("lmw: a docker spawn's task ended without an answer");
            detail(StatusCode::INTERNAL_SERVER_ERROR, "spawn failed")
        }
    }
}

async fn stats_route(engines: &EngineTable, run_id: &str) -> Response {
    match engines.stats(run_id).await {
        StatsOutcome::UnknownRun => unknown_run(),
        StatsOutcome::NotDocker => detail(StatusCode::CONFLICT, "not a docker engine"),
        StatsOutcome::Stats(v) => json_response(StatusCode::OK, &json!({"stats": v})),
    }
}

/// `wait`'s long poll from the query: `timeout_s` (seconds, a float) when given, else
/// [`WAIT_DEFAULT`]; at most [`WAIT_MAX`]. Not a number, NaN or negative is an error.
pub(crate) fn parse_timeout(query: Option<&str>) -> Result<Duration, String> {
    let given = query
        .unwrap_or("")
        .split('&')
        .map(|pair| pair.split_once('=').unwrap_or((pair, "")))
        .find(|(k, _)| *k == "timeout_s")
        .map(|(_, v)| v);
    let Some(raw) = given else {
        return Ok(WAIT_DEFAULT);
    };
    let secs: f64 = raw
        .parse()
        .map_err(|_| format!("timeout_s is not a number: {raw:?}"))?;
    if secs.is_nan() || secs < 0.0 {
        return Err(format!("timeout_s must be >= 0: {raw:?}"));
    }
    if secs >= WAIT_MAX.as_secs_f64() {
        return Ok(WAIT_MAX);
    }
    Ok(Duration::from_secs_f64(secs))
}

async fn wait_route(engines: &EngineTable, run_id: &str, query: Option<&str>) -> Response {
    let timeout = match parse_timeout(query) {
        Ok(t) => t,
        Err(e) => return unprocessable(e),
    };
    match engines.wait(run_id, timeout).await {
        None => unknown_run(),
        Some(WaitOutcome::Running) => json_response(StatusCode::OK, &json!({"exited": false})),
        Some(WaitOutcome::Exited(rc)) => {
            json_response(StatusCode::OK, &json!({"exited": true, "returncode": rc}))
        }
    }
}

async fn terminate_route(engines: &EngineTable, run_id: &str, body: &[u8]) -> Response {
    let req: TerminateRequest = match parse_body(body) {
        Ok(r) => r,
        Err(resp) => return resp,
    };
    let Ok(grace) = Duration::try_from_secs_f64(req.grace_s) else {
        return unprocessable(format_args!(
            "grace_s must be a number of seconds >= 0: {}",
            req.grace_s
        ));
    };
    match engines.terminate(run_id, grace).await {
        None => unknown_run(),
        Some(Ok(rc)) => json_response(StatusCode::OK, &json!({"returncode": rc})),
        Some(Err(_)) => detail(StatusCode::INTERNAL_SERVER_ERROR, "engine did not exit"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn spawn_route_answers_422() {
        let dir = tempfile::tempdir().unwrap();
        let marker = dir.path().join("ran");
        let body = serde_json::json!({
            "model_id": "m",
            "argv": ["sh", "-c", format!("touch '{}'", marker.display()), "--enable-log-req"],
            "env": {},
            "log_dir": dir.path(),
            "log_max_bytes": 0,
        })
        .to_string();
        let table = EngineTable::with_prompt_logging_refused();
        let resp = spawn_route(&table, body.as_bytes()).await;
        assert_eq!(resp.status(), StatusCode::UNPROCESSABLE_ENTITY);
        let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        let v: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(
            v,
            serde_json::json!({"detail": crate::engine::prompt_logging::refusal(
                &["--enable-log-req".to_string()],
                &[],
            )
            .unwrap()})
        );
        assert!(!marker.exists());
        assert_eq!(table.running(), 0);
    }
}
