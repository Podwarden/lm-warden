//! The watchdog's calls on the internal API ([`super::watch::Watch`]):
//!
//! | Call | Request | 200 body |
//! |---|---|---|
//! | `POST {PREFIX}/models/{id}/health-watch` | `{"health_path": str, "failure_threshold": int}` | `{"probed": false}`, or `{"probed": true, "healthy", "detail", "fails", "due", "recovered"}` |
//! | `POST {PREFIX}/models/{id}/restart-budget` | `{"max_restarts": int, "window_s": float}` | `{"allowed": bool}` |
//! | `POST {PREFIX}/watchdog/retain` | `{"model_ids": [str]}` | `{}` |
//! | `GET {PREFIX}/watchdog` | none | `{"streaks": {id: int}, "restarts": {id: int}}` |
//!
//! A body that does not parse is `422 {"detail": "<what>"}`, another method `405`.

use std::collections::BTreeSet;

use axum::body::Bytes;
use axum::extract::Path;
use axum::http::StatusCode;
use axum::response::Response;
use axum::routing::MethodFilter;
use axum::Router;
use serde::Deserialize;
use serde_json::json;

use super::api::{only, parse_body};
use super::supervisor::models::ModelTable;
use super::watch::Watch;
use crate::internal::{json_response, PREFIX};

#[derive(Deserialize)]
struct HealthBody {
    health_path: String,
    failure_threshold: i64,
}

#[derive(Deserialize)]
struct BudgetBody {
    max_restarts: i64,
    window_s: f64,
}

#[derive(Deserialize)]
struct RetainBody {
    model_ids: Vec<String>,
}

/// The four routes, for [`crate::internal::internal_router`] to merge behind its auth layer.
pub fn router(models: ModelTable, watch: Watch) -> Router {
    let health = {
        let w = watch.clone();
        only(
            MethodFilter::POST,
            "POST",
            move |Path(id): Path<String>, body: Bytes| {
                let (w, models) = (w.clone(), models.clone());
                async move {
                    let b = match parse_body::<HealthBody>(&body) {
                        Ok(b) => b,
                        Err(resp) => return resp,
                    };
                    let a = w
                        .health_watch(&models, &id, &b.health_path, b.failure_threshold)
                        .await;
                    ok(a.to_json())
                }
            },
        )
    };
    let budget = {
        let w = watch.clone();
        only(
            MethodFilter::POST,
            "POST",
            move |Path(id): Path<String>, body: Bytes| {
                let w = w.clone();
                async move {
                    match parse_body::<BudgetBody>(&body) {
                        Ok(b) => ok(json!({
                            "allowed": w.restart_budget(&id, b.max_restarts, b.window_s)
                        })),
                        Err(resp) => resp,
                    }
                }
            },
        )
    };
    let retain = {
        let w = watch.clone();
        only(MethodFilter::POST, "POST", move |body: Bytes| {
            let w = w.clone();
            async move {
                match parse_body::<RetainBody>(&body) {
                    Ok(b) => {
                        w.retain(&b.model_ids.into_iter().collect::<BTreeSet<_>>());
                        ok(json!({}))
                    }
                    Err(resp) => resp,
                }
            }
        })
    };
    let view = only(MethodFilter::GET, "GET", move || {
        let w = watch.clone();
        async move { ok(w.view()) }
    });
    Router::new()
        .route(&format!("{PREFIX}/models/{{id}}/health-watch"), health)
        .route(&format!("{PREFIX}/models/{{id}}/restart-budget"), budget)
        .route(&format!("{PREFIX}/watchdog/retain"), retain)
        .route(&format!("{PREFIX}/watchdog"), view)
}

fn ok(v: serde_json::Value) -> Response {
    json_response(StatusCode::OK, &v)
}
