//! The model table on the internal API ([`super::models::ModelTable`]): the calls the
//! Python `LmwSupervisor` and `LmwPortAllocator` make instead of keeping the supervisor's
//! state themselves. Like the engine calls they answer with the result itself.
//!
//! | Call | Request | 200 body | Errors |
//! |---|---|---|---|
//! | `POST {PREFIX}/admission` | `{"kind": "gpus"}` or `{"kind": "unified", "budget_bytes": int}` | `{}` | `409 {"detail": "admission already has claims", "kind": "admission_busy"}` |
//! | `POST {PREFIX}/ports/allocate` | — | `{"port"}` | `409 {"detail": "no free ports in subprocess range", "kind": "port_exhausted"}` |
//! | `POST {PREFIX}/ports/release` | `{"port"}` | `{}` | |
//! | `POST {PREFIX}/models/{id}/claim` | `{"holder"}` | `{"holder": null or str}` | |
//! | `POST {PREFIX}/models/{id}/release-claim` | `{"holder"}` | `{}` | |
//! | `POST {PREFIX}/models/{id}/load` | `{"port", "claim": {"gpu_indices", "label", "weights_bytes", "kv"}, "spawn": <engine spawn body>, "meta"}` | `{"run_id", "pid", "host", "generation"}` | `409 {"detail": "model <id> already running", "kind": "already_running"}`; `409 {"detail": <refusal>, "kind": "gpu_conflict"}`; the spawn's errors as `POST {PREFIX}/engines` answers them |
//! | `POST {PREFIX}/models/{id}/state` | `{"to": "warming" or "ready"}` | `{}`; `ready` of a load with a runner: `{"total_s": float, "step_durations": {step_key: float}}` | `409 {"detail": <mark text>, "kind": "bad_state"}` |
//! | `POST {PREFIX}/models/{id}/unload` | `{"force"}` | `{"returncode": int or null}` | `409 {"detail": <UnloadRefused text>, "kind": "unload_refused", "state": "LOADING"}` |
//! | `GET {PREFIX}/models/{id}/exit?generation=<n>&timeout_s=<f>` | — | `{"exited": false}` or `{"exited": true, "returncode"}` | |
//! | `GET {PREFIX}/models/{id}/load-outcome?generation=<n>&timeout_s=<f>[&skip=healthy]` | — | `{"done": false}` or `{"done": true, "kind", "reason", "fatal", "elapsed_s"}` | |
//! | `POST {PREFIX}/models/{id}/load-end` | `{"generation"}` | `{}` | |
//! | `GET {PREFIX}/load-progress` | — | `[raw snapshot, ...]` | |
//! | `GET {PREFIX}/load-progress/{id}` | — | raw snapshot | `404 {"detail": "no active load"}` |
//! | `POST {PREFIX}/models/{id}/reap-orphans` | `{"doomed_pids": [int or null]}` | `{"killed": [int], "declined": [str], "released": bool}` | |
//! | `GET {PREFIX}/models` | — | `{"models": {id: {run_id, port, host, state, generation, meta, pid}}, "generations", "claims", "gpus": {idx: id}}` | |
//!
//! The load's claim: `weights_bytes` null, zero or negative is a size that could not be
//! measured; `kv` null is a KV shape that could not be estimated (the soft
//! quarter-of-the-weights fallback), `{"nbytes": 0, "context": 0, "firm": false}` no KV;
//! `label` null or empty shows the model id.
//!
//! A load body's `spawn` is what `POST {PREFIX}/engines` takes (local, or `"driver":
//! "docker"`). The load takes its GPU claim itself, under the load lock, between its
//! already-running check and its spawn (as `Supervisor.load` did under its lock), so an
//! unload of the same model waits for the load rather than freeing the claim under it.
//! Nothing else claims GPUs; an unload or the engine's exit releases them. A load refused
//! as `already_running` touches no claim; a failure after the claim (the spawn) releases
//! it, not the port (the caller's). A body that does not parse claims nothing. The load and the unload
//! run in a task of their own: a caller that goes away does not cut them off half-way (a
//! run spawned but never registered, or an entry torn down but not released); a docker
//! spawn whose caller left before the container was added is removed, as on the engines
//! route.
//!
//! The exit long poll's `timeout_s` is the engines `wait`'s (default 30 s, at most 300 s).
//! A `generation` that is not the registered one is exited: with the recorded code if the
//! model's newest removal is of that generation, else -1 (an older one, or one that never
//! ran). An unload is recorded as an exit too, with the terminate's code (-1 if it failed).
//!
//! The load body's `meta.runner` (optional; absent, no runner as before): `{"health_path",
//! "backend", "policy": {"warn_s", "give_up_s", "max_s"}, "usual_total_s", "usual_steps",
//! "log_path", "gpu_indices"}`; a `meta.runner` that does not parse is a `422` before
//! anything is claimed or spawned. It is kept in `meta` as sent. With it the load gets a
//! runner ([`crate::engine::load::runner`]) and a load outcome.
//!
//! The load outcome long poll ([`ModelTable::load_outcome`]) has the exit poll's
//! `generation` and `timeout_s`; `skip=<kind>` makes an outcome of that kind not an answer
//! yet (`skip=healthy`: Python's warm-up waits for a give-up replacing `healthy`).
//! `load-end` ends the load of `generation` for its runner ([`ModelTable::end_load`]; a
//! newer generation is not touched). A raw snapshot is the MR4b-1 `build_snapshot` dict
//! (`layout` and `vitals.gpu_mem_total_mib` null) plus the load's `generation` and the
//! tracker's `dp_size`, for the Python routes that fill the two.
//!
//! `reap-orphans` is the watchdog restart's orphan reap ([`crate::engine::reaper`]): the
//! model's sessions are its runs in the engine table running or exited in the last 900 s
//! (the newest 8), every running run, and `doomed_pids` (the pids the caller sampled
//! before its force-unload; `null`, values at or below 1 and numbers that are no pid are
//! dropped; absent is `[]`). A process that is pid 0 or 1, `lmw` itself or in `lmw`'s own
//! session is always declined.
//! `declined` is `"pid <pid>: <reason>"` per GPU process left alone, `released` false only
//! when something was killed and a holder of ours was still there after 30 s. It runs in
//! a task of its own (a caller that goes away does not stop a kill half-way), its /proc
//! reads and kills on the blocking pool. Its apps reads, its classification and its wait
//! for release are bounded at 45 s (a single /proc read or kill in flight is not cut
//! off); the Python client gives up at 60 s. A live run of the model other than the one the
//! model table holds (an unload that gave up on it: it did not exit after SIGKILL) is
//! logged and declined as `"pid <pid>: model's run <pid> did not exit; its workers are
//! left alone"`, never killed.
//!
//! Errors as on the engine routes: a body or query that does not parse `422
//! {"detail": "<what>"}`, another method `405`.

use std::sync::Arc;
use std::time::Duration;

use axum::body::Bytes;
use axum::extract::Path;
use axum::http::{StatusCode, Uri};
use axum::response::Response;
use axum::routing::MethodFilter;
use axum::Router;
use serde::Deserialize;
use serde_json::{json, Value};

use super::admission::{Admission, ClaimRequest, GpuOwnership, KvReserve, UnifiedAdmission};
use super::models::{
    AdmissionBusy, ExitPoll, LoadError, LoadRequest, Mark, ModelTable, UnloadRefused,
};
use crate::engine::api::{
    only, parse_body, parse_spawn, parse_timeout, spawn_error, unprocessable,
};
use crate::engine::load::runner::{OutcomeKind, RunnerSpec};
use crate::engine::reaper::{reap_orphans, AppsSource, Host, Timing};
use crate::engine::table::{Caller, EngineTable};
use crate::internal::{detail, json_response, PREFIX};

#[derive(Deserialize)]
#[serde(tag = "kind", rename_all = "lowercase")]
enum AdmissionBody {
    Gpus,
    Unified { budget_bytes: i64 },
}

#[derive(Deserialize)]
struct PortBody {
    port: u16,
}

#[derive(Deserialize)]
struct HolderBody {
    holder: String,
}

#[derive(Deserialize)]
struct KvBody {
    nbytes: u64,
    context: u64,
    firm: bool,
}

#[derive(Deserialize)]
struct ClaimBody {
    gpu_indices: Vec<u32>,
    #[serde(default)]
    label: Option<String>,
    #[serde(default)]
    weights_bytes: Option<i64>,
    #[serde(default)]
    kv: Option<KvBody>,
}

impl ClaimBody {
    fn into_request(self) -> ClaimRequest {
        ClaimRequest {
            gpu_indices: self.gpu_indices,
            label: self.label.unwrap_or_default(),
            // A negative estimate is one that could not be made, as zero.
            weights_bytes: self.weights_bytes.map(|n| n.max(0) as u64),
            kv: self.kv.map(|k| KvReserve {
                nbytes: k.nbytes,
                context: k.context,
                firm: k.firm,
            }),
        }
    }
}

#[derive(Deserialize)]
struct LoadBody {
    port: u16,
    claim: ClaimBody,
    spawn: Value,
    #[serde(default)]
    meta: Value,
}

#[derive(Deserialize)]
#[serde(rename_all = "lowercase")]
enum MarkTo {
    Warming,
    Ready,
}

#[derive(Deserialize)]
struct StateBody {
    to: MarkTo,
}

#[derive(Deserialize)]
struct LoadEndBody {
    generation: u64,
}

#[derive(Deserialize)]
struct ReapBody {
    #[serde(default)]
    doomed_pids: Vec<Option<i64>>,
}

#[derive(Deserialize)]
struct UnloadBody {
    #[serde(default)]
    force: bool,
}

/// The model table's routes, for [`crate::internal::internal_router`] to merge behind its
/// auth layer.
pub fn router(models: ModelTable) -> Router {
    let m = models.clone();
    let admission = only(MethodFilter::POST, "POST", move |body: Bytes| {
        let m = m.clone();
        async move { admission_route(&m, &body) }
    });
    let m = models.clone();
    let allocate = only(MethodFilter::POST, "POST", move || {
        let m = m.clone();
        async move {
            match m.allocate_port() {
                Ok(port) => ok(json!({ "port": port })),
                Err(e) => conflict(&e.to_string(), "port_exhausted"),
            }
        }
    });
    let m = models.clone();
    let release = only(MethodFilter::POST, "POST", move |body: Bytes| {
        let m = m.clone();
        async move {
            match parse_body::<PortBody>(&body) {
                Ok(b) => {
                    m.release_port(b.port);
                    ok(json!({}))
                }
                Err(resp) => resp,
            }
        }
    });
    let m = models.clone();
    let snapshot = only(MethodFilter::GET, "GET", move || {
        let m = m.clone();
        async move { json_response(StatusCode::OK, &m.snapshot()) }
    });
    let m = models.clone();
    let claim = only(
        MethodFilter::POST,
        "POST",
        move |Path(id): Path<String>, body: Bytes| {
            let m = m.clone();
            async move {
                match parse_body::<HolderBody>(&body) {
                    Ok(b) => ok(json!({ "holder": m.claim(&id, &b.holder) })),
                    Err(resp) => resp,
                }
            }
        },
    );
    let m = models.clone();
    let release_claim = only(
        MethodFilter::POST,
        "POST",
        move |Path(id): Path<String>, body: Bytes| {
            let m = m.clone();
            async move {
                match parse_body::<HolderBody>(&body) {
                    Ok(b) => {
                        m.release_claim(&id, &b.holder);
                        ok(json!({}))
                    }
                    Err(resp) => resp,
                }
            }
        },
    );
    let m = models.clone();
    let load = only(
        MethodFilter::POST,
        "POST",
        move |Path(id): Path<String>, body: Bytes| {
            let m = m.clone();
            async move { load_route(&m, id, &body).await }
        },
    );
    let m = models.clone();
    let state = only(
        MethodFilter::POST,
        "POST",
        move |Path(id): Path<String>, body: Bytes| {
            let m = m.clone();
            async move { state_route(&m, &id, &body).await }
        },
    );
    let m = models.clone();
    let unload = only(
        MethodFilter::POST,
        "POST",
        move |Path(id): Path<String>, body: Bytes| {
            let m = m.clone();
            async move { unload_route(&m, id, &body).await }
        },
    );
    let m = models.clone();
    let exit = only(
        MethodFilter::GET,
        "GET",
        move |Path(id): Path<String>, uri: Uri| {
            let m = m.clone();
            async move { exit_route(&m, &id, uri.query()).await }
        },
    );
    let m = models.clone();
    let load_outcome = only(
        MethodFilter::GET,
        "GET",
        move |Path(id): Path<String>, uri: Uri| {
            let m = m.clone();
            async move { load_outcome_route(&m, &id, uri.query()).await }
        },
    );
    let m = models.clone();
    let load_end = only(
        MethodFilter::POST,
        "POST",
        move |Path(id): Path<String>, body: Bytes| {
            let m = m.clone();
            async move {
                match parse_body::<LoadEndBody>(&body) {
                    Ok(b) => {
                        m.end_load(&id, b.generation);
                        ok(json!({}))
                    }
                    Err(resp) => resp,
                }
            }
        },
    );
    let m = models.clone();
    let progress_all = only(MethodFilter::GET, "GET", move || {
        let m = m.clone();
        async move { ok(Value::Array(m.load_progress_all())) }
    });
    let m = models;
    let progress = only(MethodFilter::GET, "GET", move |Path(id): Path<String>| {
        let m = m.clone();
        async move {
            match m.load_progress(&id) {
                Some(snap) => ok(snap),
                None => detail(StatusCode::NOT_FOUND, "no active load"),
            }
        }
    });
    Router::new()
        .route(&format!("{PREFIX}/admission"), admission)
        .route(&format!("{PREFIX}/ports/allocate"), allocate)
        .route(&format!("{PREFIX}/ports/release"), release)
        .route(&format!("{PREFIX}/models"), snapshot)
        .route(&format!("{PREFIX}/models/{{id}}/claim"), claim)
        .route(
            &format!("{PREFIX}/models/{{id}}/release-claim"),
            release_claim,
        )
        .route(&format!("{PREFIX}/models/{{id}}/load"), load)
        .route(&format!("{PREFIX}/models/{{id}}/state"), state)
        .route(&format!("{PREFIX}/models/{{id}}/unload"), unload)
        .route(&format!("{PREFIX}/models/{{id}}/exit"), exit)
        .route(
            &format!("{PREFIX}/models/{{id}}/load-outcome"),
            load_outcome,
        )
        .route(&format!("{PREFIX}/models/{{id}}/load-end"), load_end)
        .route(&format!("{PREFIX}/load-progress"), progress_all)
        .route(&format!("{PREFIX}/load-progress/{{id}}"), progress)
}

/// `POST {PREFIX}/models/{id}/reap-orphans` over `table`'s runs, the GPU compute apps
/// from `apps` and the processes of `host`, for [`crate::internal::internal_router`] to
/// merge behind its auth layer.
pub fn reap_router(
    models: ModelTable,
    table: EngineTable,
    apps: Arc<dyn AppsSource>,
    host: Arc<Host>,
) -> Router {
    let reap = only(
        MethodFilter::POST,
        "POST",
        move |Path(id): Path<String>, body: Bytes| {
            let (models, table) = (models.clone(), table.clone());
            let (apps, host) = (Arc::clone(&apps), Arc::clone(&host));
            async move { reap_route(models, table, apps, host, id, &body).await }
        },
    );
    Router::new().route(&format!("{PREFIX}/models/{{id}}/reap-orphans"), reap)
}

async fn reap_route(
    models: ModelTable,
    table: EngineTable,
    apps: Arc<dyn AppsSource>,
    host: Arc<Host>,
    id: String,
    body: &[u8],
) -> Response {
    let doomed: Vec<i32> = match parse_body::<ReapBody>(body) {
        Ok(b) => b
            .doomed_pids
            .into_iter()
            .flatten()
            .filter_map(|p| i32::try_from(p).ok())
            .filter(|p| *p > 1)
            .collect(),
        Err(resp) => return resp,
    };
    let task = tokio::spawn(async move {
        let held = models.run_id_of(&id);
        reap_orphans(
            &table,
            &id,
            held.as_deref(),
            &doomed,
            &*apps,
            host,
            Timing::ROUTE,
        )
        .await
    });
    match task.await {
        Ok(answer) => json_response(StatusCode::OK, &answer),
        Err(_) => {
            eprintln!("lmw: a reap's task ended without an answer");
            detail(StatusCode::INTERNAL_SERVER_ERROR, "reap failed")
        }
    }
}

fn ok(v: Value) -> Response {
    json_response(StatusCode::OK, &v)
}

/// `409 {"detail": <text>, "kind": <kind>}`.
fn conflict(text: &str, kind: &str) -> Response {
    json_response(
        StatusCode::CONFLICT,
        &json!({ "detail": text, "kind": kind }),
    )
}

fn admission_route(models: &ModelTable, body: &[u8]) -> Response {
    let admission = match parse_body::<AdmissionBody>(body) {
        Ok(AdmissionBody::Gpus) => Admission::Gpus(GpuOwnership::new()),
        Ok(AdmissionBody::Unified { budget_bytes }) => {
            Admission::Unified(UnifiedAdmission::new(budget_bytes))
        }
        Err(resp) => return resp,
    };
    match models.set_admission(admission) {
        Ok(()) => ok(json!({})),
        Err(AdmissionBusy) => conflict("admission already has claims", "admission_busy"),
    }
}

/// Tells a docker spawn its caller went away when the route's future is dropped.
struct LeaveOnDrop(Caller);

impl Drop for LeaveOnDrop {
    fn drop(&mut self) {
        self.0.leave();
    }
}

async fn load_route(models: &ModelTable, id: String, body: &[u8]) -> Response {
    let parsed = parse_body::<LoadBody>(body).and_then(|b| {
        let spawn = serde_json::to_vec(&b.spawn).map_err(|e| unprocessable(e.to_string()))?;
        let runner = match b.meta.get("runner") {
            None | Some(Value::Null) => None,
            Some(v) => Some(
                serde_json::from_value::<RunnerSpec>(v.clone())
                    .map_err(|e| unprocessable(format!("meta.runner: {e}")))?,
            ),
        };
        Ok(LoadRequest {
            port: b.port,
            claim: b.claim.into_request(),
            spawn: parse_spawn(&spawn)?,
            meta: b.meta,
            runner,
        })
    });
    let req = match parsed {
        Ok(req) => req,
        Err(resp) => return resp,
    };
    let caller = Caller::default();
    let _leave = LeaveOnDrop(caller.clone());
    let m = models.clone();
    let task = tokio::spawn(async move { m.load(&id, req, &caller).await });
    match task.await {
        Ok(Ok(loaded)) => json_response(StatusCode::OK, &loaded),
        Ok(Err(LoadError::AlreadyRunning(text))) => conflict(&text, "already_running"),
        Ok(Err(LoadError::GpuConflict(text))) => conflict(&text, "gpu_conflict"),
        Ok(Err(LoadError::Spawn(e))) => spawn_error(e),
        Err(_) => {
            eprintln!("lmw: a model load's task ended without an answer");
            detail(StatusCode::INTERNAL_SERVER_ERROR, "load failed")
        }
    }
}

async fn state_route(models: &ModelTable, id: &str, body: &[u8]) -> Response {
    let to = match parse_body::<StateBody>(body) {
        Ok(StateBody {
            to: MarkTo::Warming,
        }) => Mark::Warming,
        Ok(StateBody { to: MarkTo::Ready }) => Mark::Ready,
        Err(resp) => return resp,
    };
    match models.mark(id, to).await {
        Ok(None) => ok(json!({})),
        Ok(Some(times)) => ok(times.to_json()),
        Err(bad) => conflict(&bad.0, "bad_state"),
    }
}

async fn unload_route(models: &ModelTable, id: String, body: &[u8]) -> Response {
    let force = match parse_body::<UnloadBody>(body) {
        Ok(b) => b.force,
        Err(resp) => return resp,
    };
    let m = models.clone();
    let task = tokio::spawn(async move { m.unload(&id, force).await });
    match task.await {
        Ok(Ok(rc)) => ok(json!({ "returncode": rc })),
        Ok(Err(UnloadRefused { state, text })) => json_response(
            StatusCode::CONFLICT,
            &json!({ "detail": text, "kind": "unload_refused", "state": state.name() }),
        ),
        Err(_) => {
            eprintln!("lmw: a model unload's task ended without an answer");
            detail(StatusCode::INTERNAL_SERVER_ERROR, "unload failed")
        }
    }
}

/// `generation` from the query (required, a non-negative integer).
fn parse_generation(query: Option<&str>) -> Result<u64, String> {
    let raw = query
        .unwrap_or("")
        .split('&')
        .map(|pair| pair.split_once('=').unwrap_or((pair, "")))
        .find(|(k, _)| *k == "generation")
        .map(|(_, v)| v)
        .ok_or_else(|| "generation is required".to_string())?;
    raw.parse()
        .map_err(|_| format!("generation is not a non-negative integer: {raw:?}"))
}

async fn exit_route(models: &ModelTable, id: &str, query: Option<&str>) -> Response {
    let (generation, timeout): (u64, Duration) =
        match parse_generation(query).and_then(|g| Ok((g, parse_timeout(query)?))) {
            Ok(v) => v,
            Err(e) => return unprocessable(e),
        };
    match models.wait_exit(id, generation, timeout).await {
        ExitPoll::Running => ok(json!({ "exited": false })),
        ExitPoll::Exited(rc) => ok(json!({ "exited": true, "returncode": rc })),
    }
}

/// `skip` from the query: absent, or an outcome kind.
fn parse_skip(query: Option<&str>) -> Result<Option<OutcomeKind>, String> {
    let Some(raw) = query
        .unwrap_or("")
        .split('&')
        .map(|pair| pair.split_once('=').unwrap_or((pair, "")))
        .find(|(k, _)| *k == "skip")
        .map(|(_, v)| v)
    else {
        return Ok(None);
    };
    [
        OutcomeKind::Healthy,
        OutcomeKind::HealthTimeout,
        OutcomeKind::GaveUp,
        OutcomeKind::Stopped,
    ]
    .into_iter()
    .find(|k| k.as_str() == raw)
    .map(Some)
    .ok_or_else(|| format!("skip is not an outcome kind: {raw:?}"))
}

async fn load_outcome_route(models: &ModelTable, id: &str, query: Option<&str>) -> Response {
    let parsed =
        parse_generation(query).and_then(|g| Ok((g, parse_timeout(query)?, parse_skip(query)?)));
    let (generation, timeout, skip) = match parsed {
        Ok(v) => v,
        Err(e) => return unprocessable(e),
    };
    match models
        .load_outcome_past(id, generation, timeout, skip)
        .await
    {
        None => ok(json!({ "done": false })),
        Some(o) => ok(o.to_json()),
    }
}
