//! `GET|POST|PATCH /__test/auth`: the verifier as a route, for the parity suite
//! (`tests/contract/auth_parity/`). Built only with the `test-helpers` feature, never in a
//! release binary.
//!
//! `?need=session` checks as `require_session`, anything else as `require_jwt`. An accepted
//! request is answered 200 `{"user": ..., "principal": ...}`; a refused one with the
//! refusal's status, body and `Retry-After`. An identified admin token is audited either
//! way, under the path `/__test/auth`. With `&change=<target>&action=<action>` an accepted
//! request is also filed as a change ([`Verifier::record_change`]): `token_id` the target,
//! `path` `/__test/auth <action>` (values taken as sent, no percent-decoding).
//!
//! The verifier is opened at the first request, not when the router is built: on a fresh
//! data dir the JWT secret file does not exist until the Python app has started.

use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use axum::body::Body;
use axum::extract::{ConnectInfo, Request};
use axum::http::{header, HeaderValue, StatusCode};
use axum::response::Response;
use axum::routing::{on, MethodFilter};
use axum::Router;
use serde_json::json;

use super::{Change, Need, Verifier};

pub const PATH: &str = "/__test/auth";

struct Lazy {
    data_dir: PathBuf,
    verifier: Mutex<Option<Arc<Verifier>>>,
}

impl Lazy {
    fn get(&self) -> std::io::Result<Arc<Verifier>> {
        let mut slot = self.verifier.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(v) = slot.as_ref() {
            return Ok(Arc::clone(v));
        }
        let v = Arc::new(Verifier::open(&self.data_dir)?);
        *slot = Some(Arc::clone(&v));
        Ok(v)
    }
}

fn json_response(status: StatusCode, body: Vec<u8>) -> Response {
    typed_response(status, body, "application/json")
}

fn typed_response(status: StatusCode, body: Vec<u8>, content_type: &'static str) -> Response {
    let mut resp = Response::new(Body::from(body));
    *resp.status_mut() = status;
    resp.headers_mut()
        .insert(header::CONTENT_TYPE, HeaderValue::from_static(content_type));
    resp
}

/// The value of `name` in the query string, as sent.
fn query_value<'a>(query: Option<&'a str>, name: &str) -> Option<&'a str> {
    query?
        .split('&')
        .find_map(|kv| kv.strip_prefix(name)?.strip_prefix('='))
}

async fn handle(lazy: Arc<Lazy>, peer: SocketAddr, req: Request) -> Response {
    let started = Instant::now();
    let (parts, _body) = req.into_parts();
    let query = parts.uri.query();
    let need = match query_value(query, "need") {
        Some("session") => Need::SessionOnly,
        _ => Need::Any,
    };
    let change = query_value(query, "change")
        .zip(query_value(query, "action"))
        .map(|(target, action)| (target.to_string(), format!("{PATH} {action}")));
    let answer = tokio::task::spawn_blocking(move || {
        let verifier = match lazy.get() {
            Ok(v) => v,
            Err(e) => {
                let body = json!({ "detail": format!("verifier unavailable: {e}") });
                return json_response(StatusCode::INTERNAL_SERVER_ERROR, body.to_string().into());
            }
        };
        let (admin, status, resp) = match verifier.check(&parts, peer.ip(), need) {
            Ok(admin) => {
                let body = json!({"user": admin.user, "principal": admin.principal});
                let resp = json_response(StatusCode::OK, body.to_string().into());
                (Some(admin), StatusCode::OK, resp)
            }
            Err(refusal) => {
                let mut resp =
                    typed_response(refusal.status, refusal.body_bytes(), refusal.content_type());
                if let Some(secs) = refusal.retry_after {
                    resp.headers_mut()
                        .insert(header::RETRY_AFTER, HeaderValue::from(secs));
                }
                (refusal.identified.map(|a| *a), refusal.status, resp)
            }
        };
        if let Some(admin) = admin {
            if let Err(e) = verifier.audit(&admin, &parts.method, PATH, status) {
                crate::eprint_line(&format!("auth: writing the audit row: {e}"));
            }
            if let Some((target, path)) = change.filter(|_| status == StatusCode::OK) {
                let change = Change {
                    target: &target,
                    path: &path,
                    status,
                    started,
                };
                if let Err(e) = verifier.record_change(&admin, &parts, peer.ip(), &change) {
                    crate::eprint_line(&format!("auth: writing the change's audit row: {e}"));
                }
            }
        }
        resp
    })
    .await;
    answer.unwrap_or_else(|_| json_response(StatusCode::INTERNAL_SERVER_ERROR, Vec::new()))
}

/// The route, for a data dir whose database the Python app has migrated.
pub fn router(data_dir: PathBuf) -> Router {
    let lazy = Arc::new(Lazy {
        data_dir,
        verifier: Mutex::new(None),
    });
    Router::new().route(
        PATH,
        on(
            MethodFilter::GET
                .or(MethodFilter::POST)
                .or(MethodFilter::PATCH),
            move |ConnectInfo(peer): ConnectInfo<SocketAddr>, req: Request| {
                handle(Arc::clone(&lazy), peer, req)
            },
        ),
    )
}
