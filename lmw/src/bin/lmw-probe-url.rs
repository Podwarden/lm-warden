//! `lmw-probe-url <out file> [ignored args]`: a stand-in for the Python app in lmw's
//! start-up order test (tests/internal_api.rs). As its first action it asks
//! `GET $LMW_INTERNAL_URL/internal/v1/gpu/gpus` with `Authorization: Bearer
//! $LMW_INTERNAL_SECRET` and writes the status code (or `error: <why>`) to the out file,
//! then exits 0. The arguments lmw appends (`--host ... --port ...`) are ignored.
//!
//! With `LMW_PROBE_ENGINE_OUT=<file>` in its environment it then also spawns an engine,
//! `sleep 600`, through `POST $LMW_INTERNAL_URL/internal/v1/engines` (its log in the
//! file's directory), writes `<status> <body>` (or `error: <why>`) to that file, and exits
//! leaving the engine running: the app crashing with an engine up.
//!
//! Built only with the `test-helpers` feature; never in a release artifact.

use std::path::Path;
use std::process::ExitCode;
use std::time::Duration;

use axum::body::Body;
use axum::http::{header, Method, Request};
use hyper_util::client::legacy::connect::HttpConnector;
use hyper_util::client::legacy::Client;
use hyper_util::rt::TokioExecutor;
use lmw::internal::{ENV_SECRET, ENV_URL, PREFIX};

/// Sends one call to the internal API; returns the status and the body.
async fn send(method: Method, path: &str, body: String) -> Result<(u16, String), String> {
    let url = std::env::var(ENV_URL).map_err(|e| format!("{ENV_URL}: {e}"))?;
    let secret = std::env::var(ENV_SECRET).map_err(|e| format!("{ENV_SECRET}: {e}"))?;
    let req = Request::builder()
        .method(method)
        .uri(format!("{url}{PREFIX}/{path}"))
        .header(header::AUTHORIZATION, format!("Bearer {secret}"))
        .body(Body::from(body))
        .map_err(|e| e.to_string())?;
    let client: Client<HttpConnector, Body> =
        Client::builder(TokioExecutor::new()).build(HttpConnector::new());
    let resp = tokio::time::timeout(Duration::from_secs(10), client.request(req))
        .await
        .map_err(|_| "timed out".to_string())?
        .map_err(|e| e.to_string())?;
    let status = resp.status().as_u16();
    let bytes = axum::body::to_bytes(Body::new(resp.into_body()), 1 << 20)
        .await
        .map_err(|e| e.to_string())?;
    Ok((status, String::from_utf8_lossy(&bytes).into_owned()))
}

async fn probe() -> Result<u16, String> {
    Ok(send(Method::GET, "gpu/gpus", String::new()).await?.0)
}

/// Spawns `sleep 600` as an engine with its log in `log_dir`.
async fn spawn_engine(log_dir: &Path) -> String {
    let body = serde_json::json!({
        "model_id": "probe",
        "argv": ["sleep", "600"],
        "env": {"PATH": "/bin:/usr/bin"},
        "log_dir": log_dir,
        "log_max_bytes": 0,
    });
    match send(Method::POST, "engines", body.to_string()).await {
        Ok((status, body)) => format!("{status} {body}"),
        Err(e) => format!("error: {e}"),
    }
}

#[tokio::main]
async fn main() -> ExitCode {
    let Some(out) = std::env::args().nth(1) else {
        eprintln!("usage: lmw-probe-url <out file>");
        return ExitCode::from(2);
    };
    let line = match probe().await {
        Ok(status) => status.to_string(),
        Err(e) => format!("error: {e}"),
    };
    if let Err(e) = std::fs::write(&out, format!("{line}\n")) {
        eprintln!("lmw-probe-url: writing {out}: {e}");
        return ExitCode::FAILURE;
    }
    if let Some(engine_out) = std::env::var_os("LMW_PROBE_ENGINE_OUT") {
        let engine_out = Path::new(&engine_out);
        let log_dir = engine_out.parent().unwrap_or(Path::new("."));
        let line = spawn_engine(log_dir).await;
        if let Err(e) = std::fs::write(engine_out, format!("{line}\n")) {
            eprintln!("lmw-probe-url: writing {}: {e}", engine_out.display());
            return ExitCode::FAILURE;
        }
    }
    ExitCode::SUCCESS
}
