//! The internal API: the GPU probe, the system facts and the engine processes, served to
//! the Python child on a loopback listener of its own (never the public one), behind a
//! per-boot secret.
//!
//! Every GPU and system call is a `GET` under [`PREFIX`] that mirrors one Python function
//! and answers `{"result": <its value>, "gpu_probe_health": {state, error, since,
//! checked_at}}`; any other method is `405`. The engine calls ([`crate::engine::api`])
//! spawn, wait for and stop the engine processes and answer with the result itself. A
//! missing or wrong `Authorization: Bearer <secret>` is `401 {"detail":"unauthorized"}` on
//! every path, an unknown path `404 {"detail":"not found"}`.
//!
//! The listener is bound to `127.0.0.1:0`, so other hosts never reach it whatever the
//! firewall says; the secret keeps other local processes out. `lmw` hands the URL and the
//! secret to the child in [`ENV_URL`] and [`ENV_SECRET`]. The server is not part of the
//! public listener's graceful shutdown: it serves until `lmw` exits, so the child's own
//! shutdown can still call it. If it stops on its own, `lmw` stops the child and exits 1.

use std::fmt;
use std::future::Future;
use std::io::{self, Read};
use std::net::{Ipv4Addr, SocketAddr};
use std::sync::{Arc, RwLock};

use axum::body::Body;
use axum::extract::Request;
use axum::http::{header, HeaderValue, StatusCode};
use axum::middleware::{from_fn, Next};
use axum::response::Response;
use axum::routing::{on, MethodFilter, MethodRouter};
use axum::Router;
use serde::Serialize;
use tokio::net::TcpListener;
use tokio::task::JoinHandle;

use crate::child::CHILD_ENV;
use crate::engine::supervisor::models::ModelTable;
use crate::engine::table::EngineTable;
use crate::gpu::nvml::{NvmlSource, SystemNvml};
use crate::gpu::run::{Runner, TokioRunner};
use crate::gpu::GpuProbe;
use crate::modules::registry::Registry;
use crate::sysinfo::{collect_gpus, collect_system_info, SysSources};

/// The internal API's base URL, `http://127.0.0.1:<port>`, in the child's environment.
pub const ENV_URL: &str = "LMW_INTERNAL_URL";
/// The per-boot secret, in the child's environment.
pub const ENV_SECRET: &str = "LMW_INTERNAL_SECRET";
/// Every internal call is under this path.
pub const PREFIX: &str = "/internal/v1";

/// How many random bytes make a secret (64 hex chars).
const SECRET_BYTES: usize = 32;
/// The `Authorization` scheme, with its separating space.
const BEARER: &[u8] = b"Bearer ";

/// Lowercase hex of `bytes`.
fn hex(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(2 * bytes.len());
    for b in bytes {
        out.push(char::from(DIGITS[usize::from(b >> 4)]));
        out.push(char::from(DIGITS[usize::from(b & 0x0f)]));
    }
    out
}

/// The per-boot secret: 32 bytes from `/dev/urandom` as 64 lowercase hex chars. Held in
/// memory and in the child's environment only; its `Debug` is `Secret(..)` and it has no
/// `Display`, so it cannot reach a log line by accident.
pub struct Secret(String);

impl Secret {
    /// A new secret. Errs when `/dev/urandom` cannot be read (`lmw` then exits 1).
    pub fn generate() -> io::Result<Secret> {
        let mut bytes = [0u8; SECRET_BYTES];
        std::fs::File::open("/dev/urandom")?.read_exact(&mut bytes)?;
        Ok(Secret(hex(&bytes)))
    }

    /// A fixed secret, for tests: `s` must be 64 lowercase hex chars.
    pub fn from_hex_for_tests(s: &str) -> Secret {
        assert!(
            s.len() == 2 * SECRET_BYTES
                && s.bytes()
                    .all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c)),
            "a test secret must be 64 lowercase hex chars"
        );
        Secret(s.to_string())
    }

    /// The secret itself, for the child's environment.
    pub fn expose(&self) -> &str {
        &self.0
    }

    /// Whether `authorization` is `Bearer <this secret>`. Compared in constant time over
    /// the whole value; only the length (which is public) can end it early.
    pub fn matches(&self, authorization: Option<&HeaderValue>) -> bool {
        let Some(given) = authorization.map(HeaderValue::as_bytes) else {
            return false;
        };
        let secret = self.0.as_bytes();
        if given.len() != BEARER.len() + secret.len() {
            return false;
        }
        let expected = BEARER.iter().chain(secret);
        let diff = given
            .iter()
            .zip(expected)
            .fold(0u8, |acc, (a, b)| acc | (a ^ b));
        std::hint::black_box(diff) == 0
    }
}

impl fmt::Debug for Secret {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Secret(..)")
    }
}

/// What the internal API serves from. Exactly one per process, shared by every request:
/// the probe owns the NVML session, the Metal device and the 60 s caches, which must stay
/// process-wide, and `engines` the engine processes `lmw` runs for the app (`main` stops
/// what is left in it before `lmw` exits). `InternalState` with no type arguments is the production one.
pub struct InternalState<R: Runner = TokioRunner, N: NvmlSource = SystemNvml> {
    pub probe: Arc<GpuProbe<R, N>>,
    pub sys: SysSources,
    pub secret: Secret,
    pub engines: EngineTable,
    /// The model table over `engines` ([`crate::engine::supervisor::models`]).
    pub models: ModelTable,
    /// The watchdog's failure streaks and restart budget ([`crate::engine::watch`]).
    pub watch: crate::engine::watch::Watch,
    /// The engine modules found at start; `rescan` replaces the inner value.
    pub modules: Arc<RwLock<Registry>>,
}

/// The child's extra environment: [`CHILD_ENV`], the internal API's URL and the secret.
pub fn child_env(addr: SocketAddr, secret: &Secret) -> Vec<(&'static str, String)> {
    let mut env: Vec<(&'static str, String)> =
        CHILD_ENV.iter().map(|(k, v)| (*k, v.to_string())).collect();
    env.push((ENV_URL, format!("http://127.0.0.1:{}", addr.port())));
    env.push((ENV_SECRET, secret.expose().to_string()));
    env
}

/// The seven `GET` calls, the engine calls ([`crate::engine::api`]) and the module calls
/// ([`crate::modules::api`]), behind the secret.
pub fn internal_router<R: Runner, N: NvmlSource>(state: Arc<InternalState<R, N>>) -> Router {
    let auth = Arc::clone(&state);
    Router::new()
        .route(
            &format!("{PREFIX}/gpu/snapshot"),
            call(
                &state,
                |s| async move { s.probe.query_gpu_snapshot().await },
            ),
        )
        .route(
            &format!("{PREFIX}/gpu/gpus"),
            call(&state, |s| async move { s.probe.query_gpus().await }),
        )
        .route(
            &format!("{PREFIX}/gpu/nvml"),
            call(&state, |s| async move { s.probe.nvml_raw().await }),
        )
        .route(
            &format!("{PREFIX}/system/info"),
            call(&state, |s| async move {
                collect_system_info(&s.probe, &s.sys).await
            }),
        )
        .route(
            &format!("{PREFIX}/system/gpus"),
            call(&state, |s| async move { collect_gpus(&s.probe).await }),
        )
        .route(
            &format!("{PREFIX}/apple/capacity"),
            call(&state, |s| async move { s.probe.apple_capacity().await }),
        )
        .route(
            &format!("{PREFIX}/apple/memory"),
            call(&state, |s| async move { s.probe.apple_memory().await }),
        )
        .merge(crate::engine::api::router(state.engines.clone()))
        .merge(crate::engine::supervisor::api::router(state.models.clone()))
        .merge(crate::modules::api::router(state.modules.clone()))
        .merge(crate::engine::supervisor::api::reap_router(
            state.models.clone(),
            state.engines.clone(),
            Arc::clone(&state.probe) as Arc<dyn crate::engine::reaper::AppsSource>,
            Arc::new(crate::engine::reaper::Host::system()),
        ))
        .merge(crate::engine::watch_api::router(
            state.models.clone(),
            state.watch.clone(),
        ))
        .fallback(|| async { detail(StatusCode::NOT_FOUND, "not found") })
        // Behind the secret: an engine environment that is not plain `NAME=value` entries
        // is refused before the spawn or load route reads it.
        .layer(from_fn(env_guard))
        // In front of everything, the fallback and the 405s included: without the secret
        // nothing about the API is told.
        .layer(from_fn(move |req: Request, next: Next| {
            let auth = Arc::clone(&auth);
            async move {
                if auth
                    .secret
                    .matches(req.headers().get(header::AUTHORIZATION))
                {
                    next.run(req).await
                } else {
                    detail(StatusCode::UNAUTHORIZED, "unauthorized")
                }
            }
        }))
}

/// What [`env_guard`] reads of a body at most: axum's default body limit, which the
/// spawn and load routes' `Bytes` extractor applies to the same body anyway.
const ENV_GUARD_BODY_LIMIT: usize = 2 * 1024 * 1024;

/// Refuses (`422 {"detail"}`) a spawn or load whose engine environment has a key that is
/// not a plain environment variable name or a value holding a NUL
/// ([`crate::env_guard::check_body`]); every other request passes untouched.
async fn env_guard(req: Request, next: Next) -> Response {
    if req.method() != axum::http::Method::POST
        || crate::env_guard::env_pointer(req.uri().path()).is_none()
    {
        return next.run(req).await;
    }
    let (parts, body) = req.into_parts();
    let bytes = match axum::body::to_bytes(body, ENV_GUARD_BODY_LIMIT).await {
        Ok(b) => b,
        Err(_) => {
            return detail(
                StatusCode::PAYLOAD_TOO_LARGE,
                "request body too large or unreadable",
            )
        }
    };
    if let Err(why) = crate::env_guard::check_body(parts.uri.path(), &bytes) {
        return detail(StatusCode::UNPROCESSABLE_ENTITY, &why);
    }
    next.run(Request::from_parts(parts, Body::from(bytes)))
        .await
}

/// A `GET` route answering `{"result": f(state), "gpu_probe_health": ...}`; the health is
/// read after the call, so it includes what the call recorded. `GET` only: axum answers
/// `HEAD` with the `GET` handler (even one registered by `on(MethodFilter::GET, ..)`),
/// which would run the whole probe to throw the answer away, so `HEAD` and every other
/// method get an explicit `405` with `Allow: GET`.
fn call<R, N, F, Fut, T>(state: &Arc<InternalState<R, N>>, f: F) -> MethodRouter
where
    R: Runner,
    N: NvmlSource,
    F: Fn(Arc<InternalState<R, N>>) -> Fut + Clone + Send + Sync + 'static,
    Fut: Future<Output = T> + Send + 'static,
    T: Serialize,
{
    let state = Arc::clone(state);
    on(MethodFilter::GET, move || {
        let state = Arc::clone(&state);
        let f = f.clone();
        async move {
            let result = f(Arc::clone(&state)).await;
            let envelope = Envelope {
                result,
                gpu_probe_health: state.probe.health(),
            };
            json_response(StatusCode::OK, &envelope)
        }
    })
    .on(MethodFilter::HEAD, method_not_allowed)
    .fallback(method_not_allowed)
}

async fn method_not_allowed() -> Response {
    let mut resp = detail(StatusCode::METHOD_NOT_ALLOWED, "method not allowed");
    resp.headers_mut()
        .insert(header::ALLOW, HeaderValue::from_static("GET"));
    resp
}

#[derive(Serialize)]
struct Envelope<T> {
    result: T,
    gpu_probe_health: crate::gpu::types::GpuProbeHealth,
}

#[derive(Serialize)]
struct Detail<'a> {
    detail: &'a str,
}

pub(crate) fn detail(status: StatusCode, text: &str) -> Response {
    json_response(status, &Detail { detail: text })
}

pub(crate) fn json_response(status: StatusCode, value: &impl Serialize) -> Response {
    let (status, body) = match serde_json::to_vec(value) {
        Ok(body) => (status, body),
        Err(e) => {
            crate::eprint_line(&format!("internal API: encoding the answer: {e}"));
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                br#"{"detail":"encoding failed"}"#.to_vec(),
            )
        }
    };
    let mut resp = Response::new(Body::from(body));
    *resp.status_mut() = status;
    resp.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/json"),
    );
    resp
}

/// Serves `router` on `127.0.0.1:0` until the process exits; returns the bound address and
/// the server task. Not tied to any shutdown signal: `lmw`'s `exit` ends it, never a wait on
/// it. The task ends only if the server stops, with the reason as its output; `lmw` then
/// stops the app and exits 1 ([`crate::supervise::serve`]), so whatever supervises `lmw`
/// restarts both rather than leave the app degraded for good.
pub async fn serve_internal(router: Router) -> io::Result<(SocketAddr, JoinHandle<String>)> {
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await?;
    let addr = listener.local_addr()?;
    let handle = tokio::spawn(async move {
        match axum::serve(listener, router).await {
            Ok(()) => "the listener stopped".to_string(),
            Err(e) => e.to_string(),
        }
    });
    Ok((addr, handle))
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::time::Duration;

    use axum::http::{Method, Request as HttpRequest};
    use http_body_util::BodyExt;
    use hyper_util::client::legacy::connect::HttpConnector;
    use hyper_util::client::legacy::Client;
    use hyper_util::rt::TokioExecutor;
    use serde_json::{json, Value};

    use std::time::Instant;

    use crate::app::build_router;
    use crate::child::Child;
    use crate::config::{Config, ProbeMode, Profile};
    use crate::edition::Community;
    use crate::engine::api::parse_timeout;
    use crate::engine::docker::fake::{frame, FakeDaemon, Listen, Reply};
    use crate::forward::Upstream;
    use crate::gpu::nvml::FakeNvml;
    use crate::gpu::run::FakeRunner;

    const HEX: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

    /// A probe on a host with neither NVML nor nvidia-smi.
    fn fake_state() -> Arc<InternalState<FakeRunner, FakeNvml>> {
        let probe = GpuProbe::new(
            Profile::Linux,
            ProbeMode::Auto,
            FakeRunner::new([]),
            FakeNvml::from_case(&json!({"nvml": null})),
        );
        let engines = EngineTable::new();
        let models = ModelTable::new(engines.clone());
        Arc::new(InternalState {
            probe: Arc::new(probe),
            sys: SysSources::default(),
            secret: Secret::from_hex_for_tests(HEX),
            engines: engines.clone(),
            watch: crate::engine::watch::Watch::new(Arc::clone(models.clock())),
            models,
            modules: Arc::default(),
        })
    }

    async fn serve_fake() -> SocketAddr {
        serve_internal(internal_router(fake_state()))
            .await
            .unwrap()
            .0
    }

    async fn call(
        addr: SocketAddr,
        method: Method,
        path: &str,
        authorization: Option<&str>,
    ) -> (StatusCode, String) {
        call_with(addr, method, path, authorization, "").await
    }

    async fn call_with(
        addr: SocketAddr,
        method: Method,
        path: &str,
        authorization: Option<&str>,
        body: &str,
    ) -> (StatusCode, String) {
        let client: Client<HttpConnector, Body> =
            Client::builder(TokioExecutor::new()).build(HttpConnector::new());
        let mut req = HttpRequest::builder()
            .method(method)
            .uri(format!("http://{addr}{path}"));
        if let Some(a) = authorization {
            req = req.header(header::AUTHORIZATION, a);
        }
        let resp = tokio::time::timeout(
            Duration::from_secs(10),
            client.request(req.body(Body::from(body.to_string())).unwrap()),
        )
        .await
        .unwrap()
        .unwrap();
        let status = resp.status();
        let body = resp.into_body().collect().await.unwrap().to_bytes();
        (status, String::from_utf8_lossy(&body).into_owned())
    }

    fn bearer() -> String {
        format!("Bearer {HEX}")
    }

    const ROUTES: [&str; 7] = [
        "gpu/snapshot",
        "gpu/gpus",
        "gpu/nvml",
        "system/info",
        "system/gpus",
        "apple/capacity",
        "apple/memory",
    ];

    #[test]
    fn secret_is_64_hex_and_new_each_time() {
        let a = Secret::generate().unwrap();
        let b = Secret::generate().unwrap();
        for s in [&a, &b] {
            assert_eq!(s.expose().len(), 64);
            assert!(s
                .expose()
                .bytes()
                .all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c)));
        }
        assert_ne!(a.expose(), b.expose());
    }

    #[test]
    fn secret_debug_hides_value() {
        let s = Secret::from_hex_for_tests(HEX);
        let shown = format!("{s:?} {s:#?}");
        assert!(!shown.contains(HEX), "{shown}");
        assert_eq!(format!("{s:?}"), "Secret(..)");
        let state = fake_state();
        assert_eq!(format!("{:?}", state.secret), "Secret(..)");
    }

    #[test]
    fn secret_matches_only_the_exact_bearer() {
        let s = Secret::from_hex_for_tests(HEX);
        let hv = |v: &str| HeaderValue::from_str(v).unwrap();
        assert!(s.matches(Some(&hv(&bearer()))));
        assert!(!s.matches(None));
        assert!(!s.matches(Some(&hv(&format!("Bearer {HEX}0")))));
        assert!(!s.matches(Some(&hv(&format!("Bearer {}", &HEX[..63])))));
        assert!(!s.matches(Some(&hv(&format!("bearer {HEX}")))));
        assert!(!s.matches(Some(&hv(HEX))));
    }

    #[tokio::test]
    async fn module_routes_are_behind_the_secret() {
        let addr = serve_fake().await;
        let bearer = format!("Bearer {HEX}");
        for (method, path) in [
            (Method::GET, "/modules"),
            (Method::POST, "/modules/rescan"),
            (Method::POST, "/modules/x/plan"),
            (Method::POST, "/modules/x/validate-settings"),
        ] {
            let uri = format!("{PREFIX}{path}");
            let (status, _) = call(addr, method.clone(), &uri, None).await;
            assert_eq!(status, StatusCode::UNAUTHORIZED, "{path}");
            let (status, _) = call(addr, method, &uri, Some(&bearer)).await;
            assert_ne!(status, StatusCode::UNAUTHORIZED, "{path}");
        }
        let (status, body) = call(
            addr,
            Method::GET,
            &format!("{PREFIX}/modules"),
            Some(&bearer),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert!(body.contains("\"valid\":[]"), "{body}");
    }

    #[tokio::test]
    async fn missing_or_wrong_secret_is_401() {
        let addr = serve_fake().await;
        let mut one_off = HEX.to_string();
        one_off.replace_range(63.., "0");
        let mut first_off = HEX.to_string();
        first_off.replace_range(..1, "1");
        let wrong = [
            None,
            Some("Bearer x".to_string()),
            Some(format!("Bearer {one_off}")),
            Some(format!("Bearer {first_off}")),
            Some(format!("Basic {HEX}")),
        ];
        for auth in &wrong {
            for route in ROUTES {
                let path = format!("{PREFIX}/{route}");
                let (status, body) = call(addr, Method::GET, &path, auth.as_deref()).await;
                assert_eq!(status, StatusCode::UNAUTHORIZED, "{route} {auth:?}");
                assert_eq!(body, r#"{"detail":"unauthorized"}"#);
            }
        }
        // Unknown paths and other methods are behind the secret too.
        let (status, _) = call(addr, Method::GET, "/internal/v1/nope", None).await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);
        let (status, _) = call(addr, Method::POST, "/internal/v1/gpu/gpus", None).await;
        assert_eq!(status, StatusCode::UNAUTHORIZED);
    }

    #[tokio::test]
    async fn right_secret_returns_envelope() {
        let addr = serve_fake().await;
        let path = format!("{PREFIX}/gpu/snapshot");
        let (status, body) = call(addr, Method::GET, &path, Some(&bearer())).await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let v: Value = serde_json::from_str(&body).unwrap();
        let keys: Vec<&String> = v.as_object().unwrap().keys().collect();
        assert_eq!(keys, ["result", "gpu_probe_health"]);
        assert_eq!(
            v["result"],
            json!({"gpus": [], "apps": [], "probe_error": "nvidia-smi not found", "topology": null})
        );
        let health = &v["gpu_probe_health"];
        assert_eq!(health["state"], "absent");
        assert_eq!(health["error"], "nvidia-smi not found");
        assert!(health["since"].is_f64() && health["checked_at"].is_f64());
    }

    #[tokio::test]
    async fn every_route_answers_with_the_right_secret() {
        let addr = serve_fake().await;
        let auth = bearer();
        for route in ROUTES {
            let path = format!("{PREFIX}/{route}");
            let (status, body) = call(addr, Method::GET, &path, Some(&auth)).await;
            assert_eq!(status, StatusCode::OK, "{route}: {body}");
            let v: Value = serde_json::from_str(&body).unwrap();
            assert!(v.get("result").is_some(), "{route}: {body}");
            assert!(v["gpu_probe_health"]["state"].is_string(), "{route}");
        }
        // NVML absent: `gpu/nvml` is `null`, as `gpu_nvml.snapshot()` is `None`.
        let (_, body) = call(addr, Method::GET, "/internal/v1/gpu/nvml", Some(&auth)).await;
        assert_eq!(
            serde_json::from_str::<Value>(&body).unwrap()["result"],
            Value::Null
        );
        let (_, body) = call(addr, Method::GET, "/internal/v1/gpu/gpus", Some(&auth)).await;
        assert_eq!(
            serde_json::from_str::<Value>(&body).unwrap()["result"],
            json!([])
        );
    }

    #[tokio::test]
    async fn gpu_and_system_routes_are_get_only() {
        let state = fake_state();
        let (addr, _) = serve_internal(internal_router(Arc::clone(&state)))
            .await
            .unwrap();
        let auth = bearer();
        for route in ROUTES {
            let path = format!("{PREFIX}/{route}");
            for method in [
                Method::HEAD,
                Method::POST,
                Method::PUT,
                Method::DELETE,
                Method::PATCH,
            ] {
                let (status, body) = call(addr, method.clone(), &path, Some(&auth)).await;
                assert_eq!(status, StatusCode::METHOD_NOT_ALLOWED, "{method} {route}");
                if method != Method::HEAD {
                    assert_eq!(body, r#"{"detail":"method not allowed"}"#);
                }
            }
        }
        // The 405 says what is allowed.
        let client: Client<HttpConnector, Body> =
            Client::builder(TokioExecutor::new()).build(HttpConnector::new());
        let req = HttpRequest::head(format!("http://{addr}{PREFIX}/gpu/gpus"))
            .header(header::AUTHORIZATION, &auth)
            .body(Body::empty())
            .unwrap();
        let resp = client.request(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::METHOD_NOT_ALLOWED);
        assert_eq!(resp.headers()[header::ALLOW], "GET");
        // None of them ran a probe (a HEAD served by GET would have).
        assert_eq!(state.probe.runner().calls(), Vec::<String>::new());
    }

    #[tokio::test]
    async fn unknown_internal_path_is_404() {
        let addr = serve_fake().await;
        let auth = bearer();
        for path in [
            "/internal/v1/gpu",
            "/internal/v1/gpu/other",
            "/internal/v2/gpu/gpus",
            "/",
            "/healthz",
        ] {
            let (status, body) = call(addr, Method::GET, path, Some(&auth)).await;
            assert_eq!(status, StatusCode::NOT_FOUND, "{path}");
            assert_eq!(body, r#"{"detail":"not found"}"#);
        }
    }

    #[tokio::test]
    async fn binds_loopback_only() {
        let (addr, handle) = serve_internal(internal_router(fake_state())).await.unwrap();
        assert_eq!(addr.ip(), std::net::IpAddr::V4(Ipv4Addr::LOCALHOST));
        assert_ne!(addr.port(), 0);
        assert!(!handle.is_finished());
    }

    /// `GET /internal/...` on the public port is the app's business, as before: forwarded
    /// unchanged (the app 404s it), secret or not.
    #[tokio::test]
    async fn public_router_does_not_serve_internal() {
        let up_app = Router::new().fallback(|req: Request| async move {
            let auth = req
                .headers()
                .get(header::AUTHORIZATION)
                .map(|v| v.to_str().unwrap().to_string())
                .unwrap_or_default();
            format!("up {} {} {auth}", req.method(), req.uri().path())
        });
        let up_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let up_port = up_listener.local_addr().unwrap().port();
        tokio::spawn(async move { axum::serve(up_listener, up_app).await.unwrap() });

        let cfg = Config::from_env(|_| None).unwrap();
        let router = build_router(&cfg, Upstream::new(up_port), &Community, None).unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(
                listener,
                router.into_make_service_with_connect_info::<SocketAddr>(),
            )
            .await
            .unwrap()
        });

        let path = format!("{PREFIX}/gpu/snapshot");
        let (status, body) = call(addr, Method::GET, &path, Some(&bearer())).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body, format!("up GET {path} {}", bearer()));
    }

    #[test]
    fn child_env_has_the_child_env_url_and_secret() {
        let secret = Secret::from_hex_for_tests(HEX);
        let env = child_env("127.0.0.1:4242".parse().unwrap(), &secret);
        for (k, v) in CHILD_ENV {
            assert!(env.contains(&(k, v.to_string())), "{k}");
        }
        assert!(env.contains(&(ENV_URL, "http://127.0.0.1:4242".to_string())));
        assert!(env.contains(&(ENV_SECRET, HEX.to_string())));
        assert_eq!(env.len(), CHILD_ENV.len() + 2);
    }

    #[tokio::test]
    async fn child_env_carries_url_and_secret() {
        let dir = tempfile::tempdir().unwrap();
        let out = dir.path().join("env");
        let script = format!(
            r#"printf '%s\n%s\n' "${ENV_URL}" "${{#{ENV_SECRET}}}" > {}"#,
            out.display()
        );
        let cmd: Vec<String> = vec!["sh".into(), "-c".into(), script, "sh".into()];
        let secret = Secret::generate().unwrap();
        let env = child_env("127.0.0.1:5151".parse().unwrap(), &secret);
        let mut child = Child::spawn(&cmd, 1, &env).await.unwrap();
        assert!(child.wait().await.success());
        assert_eq!(
            std::fs::read_to_string(&out).unwrap(),
            "http://127.0.0.1:5151\n64\n"
        );
    }

    // --- The engine routes ---

    /// The fake state served; returns its address and the state (for its engine table).
    async fn serve_state() -> (SocketAddr, Arc<InternalState<FakeRunner, FakeNvml>>) {
        let state = fake_state();
        let (addr, _) = serve_internal(internal_router(Arc::clone(&state)))
            .await
            .unwrap();
        (addr, state)
    }

    fn spawn_body(log_dir: &std::path::Path, model_id: &str, argv: &[&str]) -> String {
        json!({
            "model_id": model_id,
            "argv": argv,
            "env": {"PATH": "/bin:/usr/bin"},
            "log_dir": log_dir,
            "log_max_bytes": 0,
        })
        .to_string()
    }

    async fn post(addr: SocketAddr, path: &str, body: &str) -> (StatusCode, Value) {
        let (status, text) = call_with(addr, Method::POST, path, Some(&bearer()), body).await;
        let v = serde_json::from_str(&text).unwrap_or_else(|e| panic!("{e}: {text}"));
        (status, v)
    }

    async fn get(addr: SocketAddr, path: &str) -> (StatusCode, Value) {
        let (status, text) = call(addr, Method::GET, path, Some(&bearer())).await;
        let v = serde_json::from_str(&text).unwrap_or_else(|e| panic!("{e}: {text}"));
        (status, v)
    }

    /// Spawns `sh -c <script>` through the route; returns the run id and pid.
    async fn spawn_sh(addr: SocketAddr, dir: &std::path::Path, script: &str) -> (String, i64) {
        let (status, v) = post(
            addr,
            &format!("{PREFIX}/engines"),
            &spawn_body(dir, "m", &["sh", "-c", script]),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{v}");
        (
            v["run_id"].as_str().unwrap().to_string(),
            v["pid"].as_i64().unwrap(),
        )
    }

    /// Stops whatever a test left running in the state's table.
    async fn stop_all(state: &InternalState<FakeRunner, FakeNvml>) {
        state.engines.terminate_all(Duration::from_secs(1)).await;
    }

    #[tokio::test]
    async fn spawn_route_returns_run_and_pid() {
        let dir = tempfile::tempdir().unwrap();
        let (addr, state) = serve_state().await;
        let (status, v) = post(
            addr,
            &format!("{PREFIX}/engines"),
            &spawn_body(dir.path(), "m", &["sh", "-c", "exec sleep 600"]),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{v}");
        let keys: Vec<&String> = v.as_object().unwrap().keys().collect();
        assert_eq!(keys, ["run_id", "pid"]);
        let run_id = v["run_id"].as_str().unwrap();
        assert_eq!(run_id.len(), 32);
        assert!(v["pid"].as_i64().unwrap() > 0);
        assert_eq!(state.engines.running(), 1);
        let log = std::fs::read_to_string(dir.path().join("m.log")).unwrap();
        assert!(log.contains(&format!("===== vllm-warden run {run_id} started ")));
        stop_all(&state).await;
    }

    #[tokio::test]
    async fn spawn_missing_binary_is_409_with_errno() {
        let dir = tempfile::tempdir().unwrap();
        let (addr, _state) = serve_state().await;
        let (status, v) = post(
            addr,
            &format!("{PREFIX}/engines"),
            &spawn_body(dir.path(), "m", &["no-such-engine-xyz", "--port=1"]),
        )
        .await;
        assert_eq!(status, StatusCode::CONFLICT, "{v}");
        assert_eq!(
            v,
            json!({
                "detail": "spawn failed",
                "errno": libc::ENOENT,
                "strerror": "No such file or directory",
                "filename": "no-such-engine-xyz",
            })
        );
    }

    #[tokio::test]
    async fn spawn_unmakeable_log_dir_is_409_naming_the_dir() {
        // As Python's os.makedirs: the filename is the directory it could not make.
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("a-file");
        std::fs::write(&file, "").unwrap();
        let log_dir = file.join("sub");
        let (addr, _state) = serve_state().await;
        let (status, v) = post(
            addr,
            &format!("{PREFIX}/engines"),
            &spawn_body(&log_dir, "m", &["sh", "-c", "true"]),
        )
        .await;
        assert_eq!(status, StatusCode::CONFLICT, "{v}");
        assert_eq!(v["detail"], "spawn failed");
        assert_eq!(v["errno"], libc::ENOTDIR);
        assert_eq!(v["strerror"], "Not a directory");
        assert_eq!(v["filename"], log_dir.to_str().unwrap());
    }

    #[tokio::test]
    async fn spawn_unopenable_log_is_409_naming_the_log() {
        // As Python's open(): the filename is the log file.
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir(dir.path().join("m.log")).unwrap();
        let (addr, _state) = serve_state().await;
        let (status, v) = post(
            addr,
            &format!("{PREFIX}/engines"),
            &spawn_body(dir.path(), "m", &["sh", "-c", "true"]),
        )
        .await;
        assert_eq!(status, StatusCode::CONFLICT, "{v}");
        assert_eq!(v["errno"], libc::EISDIR);
        assert_eq!(v["filename"], dir.path().join("m.log").to_str().unwrap());
    }

    #[tokio::test]
    async fn spawn_while_lmw_is_stopping_is_503() {
        let dir = tempfile::tempdir().unwrap();
        let (addr, state) = serve_state().await;
        state.engines.close();
        let (status, v) = post(
            addr,
            &format!("{PREFIX}/engines"),
            &spawn_body(dir.path(), "m", &["sh", "-c", "exec sleep 600"]),
        )
        .await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{v}");
        assert_eq!(v, json!({"detail": "lmw is stopping"}));
        assert_eq!(state.engines.running(), 0);
    }

    #[tokio::test]
    async fn spawn_bad_body_is_422() {
        let dir = tempfile::tempdir().unwrap();
        let (addr, state) = serve_state().await;
        let path = format!("{PREFIX}/engines");
        let good: Value = serde_json::from_str(&spawn_body(dir.path(), "m", &["true"])).unwrap();
        let mut bodies = vec!["not json".to_string(), "{}".to_string(), "[]".to_string()];
        for (field, bad) in [
            ("argv", json!("true")),
            ("argv", json!([1])),
            ("env", json!({"A": 1})),
            ("model_id", json!(null)),
            ("log_max_bytes", json!("5")),
            ("argv", json!([])),
        ] {
            let mut b = good.clone();
            b[field] = bad;
            bodies.push(b.to_string());
        }
        for body in &bodies {
            let (status, v) = post(addr, &path, body).await;
            assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{body}: {v}");
            assert!(v["detail"].as_str().is_some_and(|d| !d.is_empty()), "{v}");
        }
        assert_eq!(state.engines.running(), 0);
    }

    #[tokio::test]
    async fn wait_route_long_polls() {
        let dir = tempfile::tempdir().unwrap();
        let (addr, state) = serve_state().await;
        let (run_id, _) = spawn_sh(addr, dir.path(), "exec sleep 600").await;
        let t0 = Instant::now();
        let (status, v) = get(
            addr,
            &format!("{PREFIX}/engines/{run_id}/wait?timeout_s=0.2"),
        )
        .await;
        let took = t0.elapsed();
        assert_eq!(status, StatusCode::OK);
        assert_eq!(v, json!({"exited": false}));
        assert!(took >= Duration::from_millis(190), "{took:?}");
        assert!(took < Duration::from_millis(900), "{took:?}");
        stop_all(&state).await;
    }

    #[tokio::test]
    async fn wait_route_reports_exit() {
        let dir = tempfile::tempdir().unwrap();
        let (addr, _state) = serve_state().await;
        let (run_id, _) = spawn_sh(addr, dir.path(), "sleep 0.2; exit 3").await;
        // No timeout_s: the default (30 s) long poll ends at the exit.
        let (status, v) = get(addr, &format!("{PREFIX}/engines/{run_id}/wait")).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(v, json!({"exited": true, "returncode": 3}));
        let keys: Vec<&String> = v.as_object().unwrap().keys().collect();
        assert_eq!(keys, ["exited", "returncode"]);
        // Read again: the same answer.
        let (_, v) = get(addr, &format!("{PREFIX}/engines/{run_id}/wait?timeout_s=0")).await;
        assert_eq!(v, json!({"exited": true, "returncode": 3}));
    }

    #[tokio::test]
    async fn wait_bad_timeout_is_422() {
        let (addr, _state) = serve_state().await;
        for q in ["abc", "-1", "NaN", ""] {
            let (status, v) = get(addr, &format!("{PREFIX}/engines/x/wait?timeout_s={q}")).await;
            assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{q}: {v}");
        }
    }

    #[test]
    fn wait_timeout_capped_at_300() {
        assert_eq!(parse_timeout(None), Ok(Duration::from_secs(30)));
        assert_eq!(parse_timeout(Some("")), Ok(Duration::from_secs(30)));
        assert_eq!(parse_timeout(Some("other=1")), Ok(Duration::from_secs(30)));
        assert_eq!(
            parse_timeout(Some("timeout_s=0.2")),
            Ok(Duration::from_millis(200))
        );
        assert_eq!(parse_timeout(Some("timeout_s=0")), Ok(Duration::ZERO));
        assert_eq!(
            parse_timeout(Some("timeout_s=300")),
            Ok(Duration::from_secs(300))
        );
        for big in ["300.5", "1000", "1e30", "inf"] {
            assert_eq!(
                parse_timeout(Some(&format!("timeout_s={big}"))),
                Ok(Duration::from_secs(300)),
                "{big}"
            );
        }
        for bad in ["abc", "-1", "-0.1", "NaN", "", "-inf"] {
            assert!(
                parse_timeout(Some(&format!("timeout_s={bad}"))).is_err(),
                "{bad}"
            );
        }
    }

    #[tokio::test]
    async fn terminate_route_returns_code() {
        let dir = tempfile::tempdir().unwrap();
        let (addr, state) = serve_state().await;
        let (run_id, _) = spawn_sh(addr, dir.path(), "exec sleep 600").await;
        let path = format!("{PREFIX}/engines/{run_id}/terminate");
        let (status, v) = post(addr, &path, r#"{"grace_s": 5}"#).await;
        assert_eq!(status, StatusCode::OK, "{v}");
        assert_eq!(v, json!({"returncode": -libc::SIGTERM}));
        assert_eq!(state.engines.running(), 0);
        // Again: already exited, the same code at once.
        let (status, v) = post(addr, &path, r#"{"grace_s": 0.5}"#).await;
        assert_eq!(status, StatusCode::OK, "{v}");
        assert_eq!(v, json!({"returncode": -libc::SIGTERM}));
        for bad in ["", "{}", r#"{"grace_s": "5"}"#, r#"{"grace_s": -1}"#] {
            let (status, v) = post(addr, &path, bad).await;
            assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{bad}: {v}");
        }
    }

    #[tokio::test]
    async fn unknown_run_is_404() {
        let (addr, _state) = serve_state().await;
        let (status, v) = get(addr, &format!("{PREFIX}/engines/nope/wait?timeout_s=0.1")).await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        assert_eq!(v, json!({"detail": "unknown engine run"}));
        let (status, v) = post(
            addr,
            &format!("{PREFIX}/engines/nope/terminate"),
            r#"{"grace_s": 1}"#,
        )
        .await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        assert_eq!(v, json!({"detail": "unknown engine run"}));
    }

    #[tokio::test]
    async fn engine_routes_need_the_secret() {
        let (addr, state) = serve_state().await;
        let dir = tempfile::tempdir().unwrap();
        let body = spawn_body(dir.path(), "m", &["sh", "-c", "exec sleep 600"]);
        for (method, path, body) in [
            (Method::POST, format!("{PREFIX}/engines"), body.as_str()),
            (Method::GET, format!("{PREFIX}/engines/x/wait"), ""),
            (
                Method::POST,
                format!("{PREFIX}/engines/x/terminate"),
                r#"{"grace_s": 1}"#,
            ),
        ] {
            for auth in [None, Some("Bearer x")] {
                let (status, text) = call_with(addr, method.clone(), &path, auth, body).await;
                assert_eq!(status, StatusCode::UNAUTHORIZED, "{method} {path}");
                assert_eq!(text, r#"{"detail":"unauthorized"}"#);
            }
        }
        assert_eq!(state.engines.running(), 0, "an unauthorized spawn ran");
    }

    /// The keys the env guard refuses, and how each is named back (escaped).
    const BAD_ENV_KEYS: [(&str, &str); 6] = [
        ("VLLM_PLUGINS=a,", r#""VLLM_PLUGINS=a,""#),
        ("A\nB", r#""A\nB""#),
        ("A\0B", r#""A\0B""#),
        ("9LIVES", r#""9LIVES""#),
        ("", r#""""#),
        ("NCCL_DÉBUG", r#""NCCL_DÉBUG""#),
    ];

    #[tokio::test]
    async fn a_spawn_with_a_bad_env_key_or_a_nul_value_is_refused_before_it_runs() {
        let (addr, state) = serve_state().await;
        let dir = tempfile::tempdir().unwrap();
        let mut body: Value = serde_json::from_str(&spawn_body(
            dir.path(),
            "m",
            &["sh", "-c", "exec sleep 600"],
        ))
        .unwrap();
        for (key, named) in BAD_ENV_KEYS {
            body["env"] = json!({"PATH": "/bin", key: "x"});
            let (status, v) = post(addr, &format!("{PREFIX}/engines"), &body.to_string()).await;
            assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{key:?}: {v}");
            let text = v["detail"].as_str().unwrap();
            assert!(text.contains(named), "{key:?}: {text}");
        }
        body["env"] = json!({"PATH": "/bin", "OK": "a\0b"});
        let (status, v) = post(addr, &format!("{PREFIX}/engines"), &body.to_string()).await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{v}");
        assert_eq!(v["detail"], r#"env value of "OK" contains a NUL character"#);
        assert_eq!(state.engines.running(), 0, "a refused spawn ran");
    }

    #[tokio::test]
    async fn a_load_with_a_bad_env_key_is_refused_before_the_claim() {
        let (addr, state) = serve_state().await;
        let dir = tempfile::tempdir().unwrap();
        for (key, named) in BAD_ENV_KEYS {
            let mut spawn: Value = serde_json::from_str(&spawn_body(
                dir.path(),
                "m",
                &["sh", "-c", "exec sleep 600"],
            ))
            .unwrap();
            spawn["env"] = json!({"PATH": "/bin", key: "x"});
            let load = json!({
                "port": 10000,
                "claim": {"gpu_indices": [0], "label": "m", "weights_bytes": null, "kv": null},
                "spawn": spawn,
                "meta": null,
            });
            let (status, v) =
                post(addr, &format!("{PREFIX}/models/m/load"), &load.to_string()).await;
            assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{key:?}: {v}");
            assert!(v["detail"].as_str().unwrap().contains(named), "{v}");
        }
        let (_, snap) = get(addr, &format!("{PREFIX}/models")).await;
        assert_eq!(snap["models"], json!({}), "{snap}");
        assert_eq!(snap["gpus"], json!({}), "{snap}");
        assert_eq!(state.engines.running(), 0);
    }

    #[tokio::test]
    async fn model_routes_need_the_secret_and_are_served() {
        let (addr, state) = serve_state().await;
        let dir = tempfile::tempdir().unwrap();
        let load = json!({
            "port": 10000,
            "claim": {"gpu_indices": [0], "label": "m", "weights_bytes": null, "kv": null},
            "spawn": serde_json::from_str::<Value>(&spawn_body(dir.path(), "m", &["sh", "-c", "exec sleep 600"])).unwrap(),
            "meta": null,
        })
        .to_string();
        for (method, path, body) in [
            (
                Method::POST,
                format!("{PREFIX}/admission"),
                r#"{"kind":"gpus"}"#,
            ),
            (Method::POST, format!("{PREFIX}/ports/allocate"), ""),
            (
                Method::POST,
                format!("{PREFIX}/ports/release"),
                r#"{"port":10000}"#,
            ),
            (Method::GET, format!("{PREFIX}/models"), ""),
            (
                Method::POST,
                format!("{PREFIX}/models/m/claim"),
                r#"{"holder":"load"}"#,
            ),
            (
                Method::POST,
                format!("{PREFIX}/models/m/release-claim"),
                r#"{"holder":"load"}"#,
            ),
            (
                Method::POST,
                format!("{PREFIX}/models/m/load"),
                load.as_str(),
            ),
            (
                Method::POST,
                format!("{PREFIX}/models/m/state"),
                r#"{"to":"warming"}"#,
            ),
            (
                Method::POST,
                format!("{PREFIX}/models/m/unload"),
                r#"{"force":true}"#,
            ),
            (
                Method::GET,
                format!("{PREFIX}/models/m/exit?generation=1&timeout_s=0"),
                "",
            ),
            (
                Method::GET,
                format!("{PREFIX}/models/m/load-outcome?generation=1&timeout_s=0"),
                "",
            ),
            (
                Method::POST,
                format!("{PREFIX}/models/m/load-end"),
                r#"{"generation":1}"#,
            ),
            (
                Method::POST,
                format!("{PREFIX}/models/m/reap-orphans"),
                r#"{"doomed_pids":[1]}"#,
            ),
            (Method::GET, format!("{PREFIX}/load-progress"), ""),
            (Method::GET, format!("{PREFIX}/load-progress/m"), ""),
            (
                Method::POST,
                format!("{PREFIX}/models/m/health-watch"),
                r#"{"health_path":"/health","failure_threshold":3}"#,
            ),
            (
                Method::POST,
                format!("{PREFIX}/models/m/restart-budget"),
                r#"{"max_restarts":3,"window_s":3600.0}"#,
            ),
            (
                Method::POST,
                format!("{PREFIX}/watchdog/retain"),
                r#"{"model_ids":[]}"#,
            ),
            (Method::GET, format!("{PREFIX}/watchdog"), ""),
        ] {
            for auth in [None, Some("Bearer x")] {
                let (status, text) = call_with(addr, method.clone(), &path, auth, body).await;
                assert_eq!(status, StatusCode::UNAUTHORIZED, "{method} {path}");
                assert_eq!(text, r#"{"detail":"unauthorized"}"#);
            }
        }
        assert_eq!(state.engines.running(), 0, "an unauthorized load ran");
        // With the secret, the routes are the model table's.
        let (status, v) = post(addr, &format!("{PREFIX}/ports/allocate"), "").await;
        assert_eq!((status, v), (StatusCode::OK, json!({"port": 10000})));
        let (status, v) = post(addr, &format!("{PREFIX}/models/m/load"), &load).await;
        assert_eq!(status, StatusCode::OK, "{v}");
        assert_eq!(state.models.snapshot().models["m"].port, 10000);
        let (status, v) = get(addr, &format!("{PREFIX}/load-progress")).await;
        assert_eq!((status, v), (StatusCode::OK, json!([])));
        stop_all(&state).await;
    }

    // ---- the orphan reap ---------------------------------------------------------

    /// A served internal API whose NVML reading lists `apps` (`(pid, MiB)`).
    async fn serve_with_apps(
        apps: &[(u32, u64)],
    ) -> (SocketAddr, Arc<InternalState<FakeRunner, FakeNvml>>) {
        let apps: Vec<Value> = apps
            .iter()
            .map(|(pid, mib)| {
                json!({"pid": pid, "gpu_uuid": "GPU-1", "process_name": "x", "memory_mib": mib})
            })
            .collect();
        let nvml = json!({"nvml": {
            "driver_version": "550", "cuda_version": "12.4", "gpus": [], "topology": null,
            "apps": apps,
        }});
        let probe = GpuProbe::new(
            Profile::Linux,
            ProbeMode::Auto,
            FakeRunner::new([]),
            FakeNvml::from_case(&nvml),
        );
        let engines = EngineTable::new();
        let models = ModelTable::new(engines.clone());
        let state = Arc::new(InternalState {
            probe: Arc::new(probe),
            sys: SysSources::default(),
            secret: Secret::from_hex_for_tests(HEX),
            engines: engines.clone(),
            watch: crate::engine::watch::Watch::new(Arc::clone(models.clock())),
            models,
            modules: Arc::default(),
        });
        let (addr, _) = serve_internal(internal_router(Arc::clone(&state)))
            .await
            .unwrap();
        (addr, state)
    }

    #[tokio::test]
    async fn reap_route_with_no_gpu_apps_kills_nothing_and_is_released() {
        let (addr, _state) = serve_state().await;
        let path = format!("{PREFIX}/models/m/reap-orphans");
        for body in [r#"{"doomed_pids":[800137, null, 0, 1, -5]}"#, "{}"] {
            let (status, v) = post(addr, &path, body).await;
            assert_eq!(
                (status, v),
                (
                    StatusCode::OK,
                    json!({"killed": [], "declined": [], "released": true})
                )
            );
        }
        let (status, _) = post(addr, &path, r#"{"doomed_pids":"x"}"#).await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
        let (status, _) = call(addr, Method::GET, &path, Some(&bearer())).await;
        assert_eq!(status, StatusCode::METHOD_NOT_ALLOWED);
    }

    #[tokio::test]
    async fn reap_route_declines_a_process_in_a_foreign_session() {
        // A plain child of the test is in the test's session (lmw's own), which no run
        // started and which is never reaped.
        let mut child = std::process::Command::new("sleep")
            .arg("600")
            .spawn()
            .unwrap();
        let pid = child.id();
        let (addr, _state) = serve_with_apps(&[(pid, 4000)]).await;
        let (status, v) = post(
            addr,
            &format!("{PREFIX}/models/m/reap-orphans"),
            &format!(r#"{{"doomed_pids":[{pid}]}}"#),
        )
        .await;
        let alive = child.try_wait().unwrap().is_none();
        let _ = child.kill();
        let _ = child.wait();
        assert_eq!(status, StatusCode::OK, "{v}");
        assert!(alive, "a process outside our sessions was killed");
        assert_eq!(v["killed"], json!([]));
        assert_eq!(v["released"], json!(true));
        let declined = v["declined"][0].as_str().unwrap();
        assert!(
            declined.starts_with(&format!("pid {pid}: session ")),
            "{declined}"
        );
        assert!(declined.contains(" is lmw's own; 4000 MiB; "), "{declined}");
        // The command line comes from /proc, which only Linux has.
        #[cfg(target_os = "linux")]
        assert!(declined.contains("; sleep 600 "), "{declined}");
    }

    // ---- docker runs -------------------------------------------------------------

    fn golden_requests(name: &str) -> Vec<Value> {
        let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(format!(
            "../tests/fixtures/docker_driver/expected/{name}.json"
        ));
        let v: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
        v["requests"].as_array().unwrap().clone()
    }

    fn docker_settings(host: String) -> crate::engine::table::DockerSettings {
        crate::engine::table::DockerSettings {
            host: Some(host),
            timeout: Duration::from_secs(5),
            config_paths: vec![],
            env: crate::engine::load::proxy::EnvSource::fixed(&[]),
            helper_path: None,
        }
    }

    /// A served internal API whose docker runs go to `host`.
    async fn serve_docker(host: String) -> (SocketAddr, Arc<InternalState<FakeRunner, FakeNvml>>) {
        let probe = GpuProbe::new(
            Profile::Linux,
            ProbeMode::Auto,
            FakeRunner::new([]),
            FakeNvml::from_case(&json!({"nvml": null})),
        );
        let engines = EngineTable::with_docker(docker_settings(host));
        let models = ModelTable::new(engines.clone());
        let state = Arc::new(InternalState {
            probe: Arc::new(probe),
            sys: SysSources::default(),
            secret: Secret::from_hex_for_tests(HEX),
            engines: engines.clone(),
            watch: crate::engine::watch::Watch::new(Arc::clone(models.clock())),
            models,
            modules: Arc::default(),
        });
        let (addr, _) = serve_internal(internal_router(Arc::clone(&state)))
            .await
            .unwrap();
        (addr, state)
    }

    /// The spawn body of the golden case `spawn_basic_vllm`, as Python sends it (its
    /// default IPC mode is `private`).
    fn docker_body(log_dir: &std::path::Path) -> String {
        json!({
            "driver": "docker",
            "model_id": "m1",
            "argv": ["vllm", "serve", "Qwen/Qwen3-0.6B", "--host", "0.0.0.0", "--port", "8001",
                     "--served-model-name", "m1"],
            "env": {"HF_HUB_CACHE": "/root/.cache/huggingface/hub", "CUDA_VISIBLE_DEVICES": "0",
                    "VLLM_USE_V1": "1"},
            "port": 8001,
            "image": "vllm/vllm-openai:v0.20.0",
            "gpu_indices": [0],
            "backend": "vllm",
            "log_dir": log_dir,
            "shm_size": "16g",
            "ipc_mode": "private",
            "network": "vllm-warden_default",
        })
        .to_string()
    }

    fn pump_done(reqs: &[Value]) -> bool {
        reqs.iter().enumerate().any(|(i, r)| {
            r["path"].as_str().is_some_and(|p| p.ends_with("/logs"))
                && reqs[i + 1..]
                    .iter()
                    .any(|q| q["path"].as_str().is_some_and(|p| p.ends_with("/json")))
        })
    }

    fn lines(reqs: &[Value]) -> Vec<String> {
        reqs.iter()
            .map(|r| {
                format!(
                    "{} {}",
                    r["method"].as_str().unwrap(),
                    r["path"].as_str().unwrap()
                )
            })
            .collect()
    }

    /// Spawns the golden `spawn_basic_vllm` engine through the route against `fake`; waits
    /// for the log pump's requests. The answer.
    async fn spawn_docker(addr: SocketAddr, fake: &FakeDaemon, dir: &std::path::Path) -> Value {
        let (status, v) = post(addr, &format!("{PREFIX}/engines"), &docker_body(dir)).await;
        assert_eq!(status, StatusCode::OK, "{v}");
        assert!(fake.wait_until(Duration::from_secs(5), pump_done).await);
        v
    }

    #[tokio::test]
    async fn docker_spawn_returns_host_and_pid() {
        let dir = tempfile::tempdir().unwrap();
        let golden = golden_requests("spawn_basic_vllm");
        let fake = FakeDaemon::replay(golden.clone()).await;
        let (addr, state) = serve_docker(format!("unix://{}", fake.socket().display())).await;
        let v = spawn_docker(addr, &fake, dir.path()).await;
        let keys: Vec<&String> = v.as_object().unwrap().keys().collect();
        assert_eq!(keys, ["run_id", "pid", "host"]);
        assert_eq!(v["run_id"].as_str().unwrap().len(), 32);
        assert_eq!(v["pid"], 4242);
        assert_eq!(v["host"], "vllm-warden-engine-m1");
        assert_eq!(state.engines.running(), 1);
        assert_eq!(lines(&fake.requests()), lines(&golden));
        let log = std::fs::read_to_string(dir.path().join("m1.log")).unwrap();
        let run_id = v["run_id"].as_str().unwrap();
        assert!(
            log.starts_with(&format!("===== vllm-warden run {run_id} started ")),
            "{log}"
        );
    }

    #[tokio::test]
    async fn docker_spawn_with_a_late_pid_may_answer_null() {
        // The pid never published: Pid 0 on every poll.
        let golden = golden_requests("spawn_basic_vllm");
        let fake = FakeDaemon::start(move |n, req| {
            let path = req["path"].as_str().unwrap_or("");
            if path.ends_with("/logs") {
                return Reply::from_recorded(&golden[6]["response"]);
            }
            if n >= 5 && req["method"] == "GET" && path.ends_with("/json") {
                let mut poll = golden[5]["response"].clone();
                poll["body"]["State"]["Pid"] = json!(0);
                return Reply::from_recorded(&poll);
            }
            Reply::from_recorded(&golden[n]["response"])
        })
        .await;
        let dir = tempfile::tempdir().unwrap();
        let (addr, state) = serve_docker(format!("unix://{}", fake.socket().display())).await;
        let (status, v) = post(addr, &format!("{PREFIX}/engines"), &docker_body(dir.path())).await;
        assert_eq!(status, StatusCode::OK, "{v}");
        assert_eq!(v["pid"], Value::Null);
        // 20 polls after the start.
        let polls = fake
            .requests()
            .iter()
            .skip(5)
            .filter(|r| r["method"] == "GET" && r["path"].as_str().unwrap().ends_with("/json"))
            .count();
        assert!(polls >= 20, "{polls}");
        state.engines.close();
    }

    #[tokio::test]
    async fn stats_route_for_docker_run() {
        for (case, want) in [("stats_ok", None), ("stats_fails", Some(Value::Null))] {
            let dir = tempfile::tempdir().unwrap();
            let golden = golden_requests(case);
            let fake = FakeDaemon::replay(golden.clone()).await;
            let (addr, _state) = serve_docker(format!("unix://{}", fake.socket().display())).await;
            let v = spawn_docker(addr, &fake, dir.path()).await;
            let run_id = v["run_id"].as_str().unwrap();
            let (status, v) = get(addr, &format!("{PREFIX}/engines/{run_id}/stats")).await;
            assert_eq!(status, StatusCode::OK, "{v}");
            let want = want.unwrap_or_else(|| golden.last().unwrap()["response"]["body"].clone());
            assert_eq!(v, json!({"stats": want}), "{case}");
            assert_eq!(lines(&fake.requests()), lines(&golden), "{case}");
        }
    }

    #[tokio::test]
    async fn stats_route_409_for_local_run() {
        let dir = tempfile::tempdir().unwrap();
        let (addr, state) = serve_state().await;
        let (run_id, _) = spawn_sh(addr, dir.path(), "exec sleep 600").await;
        let (status, v) = get(addr, &format!("{PREFIX}/engines/{run_id}/stats")).await;
        assert_eq!(status, StatusCode::CONFLICT);
        assert_eq!(v, json!({"detail": "not a docker engine"}));
        let (status, v) = get(addr, &format!("{PREFIX}/engines/nope/stats")).await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        assert_eq!(v, json!({"detail": "unknown engine run"}));
        let (status, _) = call(
            addr,
            Method::POST,
            &format!("{PREFIX}/engines/{run_id}/stats"),
            Some(&bearer()),
        )
        .await;
        assert_eq!(status, StatusCode::METHOD_NOT_ALLOWED);
        stop_all(&state).await;
    }

    #[tokio::test]
    async fn ssh_docker_host_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        let (addr, state) = serve_docker("ssh://user@h".to_string()).await;
        for _ in 0..2 {
            let (status, v) =
                post(addr, &format!("{PREFIX}/engines"), &docker_body(dir.path())).await;
            assert_eq!(status, StatusCode::CONFLICT, "{v}");
            assert_eq!(
                v,
                json!({
                    "detail": "spawn failed",
                    "errno": null,
                    "strerror": "Install paramiko package to enable ssh:// support",
                    "filename": null,
                })
            );
        }
        assert_eq!(state.engines.running(), 0);
    }

    #[tokio::test]
    async fn tcp_docker_host_spawns() {
        let dir = tempfile::tempdir().unwrap();
        let golden = golden_requests("spawn_basic_vllm");
        let fake = FakeDaemon::replay_on(Listen::Tcp, golden.clone()).await;
        let (addr, state) = serve_docker(fake.docker_host()).await;
        let v = spawn_docker(addr, &fake, dir.path()).await;
        assert_eq!(v["run_id"].as_str().unwrap().len(), 32);
        assert_eq!(v["pid"], 4242);
        assert_eq!(state.engines.running(), 1);
        assert_eq!(lines(&fake.requests()), lines(&golden));
        stop_all(&state).await;
    }

    #[tokio::test]
    async fn tcp_connect_refused_is_docker_connect_with_address() {
        let dir = tempfile::tempdir().unwrap();
        // A port nothing listens on: bind, note, drop.
        let port = {
            let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            l.local_addr().unwrap().port()
        };
        let (addr, state) = serve_docker(format!("tcp://127.0.0.1:{port}")).await;
        for _ in 0..2 {
            let (status, v) =
                post(addr, &format!("{PREFIX}/engines"), &docker_body(dir.path())).await;
            assert_eq!(status, StatusCode::CONFLICT, "{v}");
            assert_eq!(
                v,
                json!({
                    "detail": "spawn failed",
                    "errno": libc::ECONNREFUSED,
                    "strerror": "Connection refused",
                    "filename": format!("127.0.0.1:{port}"),
                })
            );
        }
        assert_eq!(state.engines.running(), 0);
    }

    #[tokio::test]
    async fn missing_socket_is_enoent() {
        let dir = tempfile::tempdir().unwrap();
        let sock = dir.path().join("missing.sock");
        let (addr, state) = serve_docker(format!("unix://{}", sock.display())).await;
        let (status, v) = post(addr, &format!("{PREFIX}/engines"), &docker_body(dir.path())).await;
        assert_eq!(status, StatusCode::CONFLICT, "{v}");
        assert_eq!(
            v,
            json!({
                "detail": "spawn failed",
                "errno": libc::ENOENT,
                "strerror": "No such file or directory",
                "filename": sock.to_str().unwrap(),
            })
        );
        assert_eq!(state.engines.running(), 0);
    }

    #[tokio::test]
    async fn docker_api_error_is_409_with_the_daemons_text() {
        let dir = tempfile::tempdir().unwrap();
        let fake = FakeDaemon::replay(golden_requests("spawn_create_fails")).await;
        let (addr, state) = serve_docker(format!("unix://{}", fake.socket().display())).await;
        let (status, v) = post(addr, &format!("{PREFIX}/engines"), &docker_body(dir.path())).await;
        assert_eq!(status, StatusCode::CONFLICT, "{v}");
        assert_eq!(v["errno"], Value::Null);
        assert_eq!(v["filename"], Value::Null);
        assert_eq!(
            v["strerror"],
            "docker: 409 Conflict. The container name \"/vllm-warden-engine-m1\" is already in use by container \"0123abcd\". You have to remove (or rename) that container to be able to reuse that name."
        );
        assert_eq!(state.engines.running(), 0);
    }

    #[tokio::test]
    async fn daemon_gone_mid_run() {
        let dir = tempfile::tempdir().unwrap();
        let golden = golden_requests("spawn_basic_vllm");
        // The log stream stays open (a following log), so the pump is mid-stream when the
        // daemon goes away.
        let mut fake = FakeDaemon::start(move |n, req| {
            if req["path"].as_str().is_some_and(|p| p.ends_with("/logs")) {
                return Reply::ChunksThenHold(200, vec![frame(1, b"loading\n")]);
            }
            match golden.get(n) {
                Some(w) => Reply::from_recorded(&w["response"]),
                None => Reply::Json(599, json!({"message": "unexpected"})),
            }
        })
        .await;
        let (addr, state) = serve_docker(format!("unix://{}", fake.socket().display())).await;
        let v = spawn_docker(addr, &fake, dir.path()).await;
        let run_id = v["run_id"].as_str().unwrap().to_string();
        let log = dir.path().join("m1.log");
        let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        while !std::fs::read_to_string(&log)
            .unwrap_or_default()
            .ends_with("loading\n")
        {
            assert!(
                tokio::time::Instant::now() < deadline,
                "the pump wrote nothing"
            );
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        fake.shutdown();
        crate::engine::capture::take();
        let bounded = Duration::from_secs(10);
        // The daemon cannot say whether the engine still runs (a restart with live-restore
        // keeps it): no code is made up; the wait task retries, saying so once.
        let (status, v) = tokio::time::timeout(
            bounded,
            get(
                addr,
                &format!("{PREFIX}/engines/{run_id}/wait?timeout_s=2.5"),
            ),
        )
        .await
        .expect("wait is bounded");
        assert_eq!(status, StatusCode::OK, "{v}");
        assert_eq!(v, json!({"exited": false}));
        assert_eq!(state.engines.running(), 1);
        let said = crate::engine::capture::take();
        assert_eq!(said.len(), 1, "{said:?}");
        assert!(
            said[0].starts_with(
                "docker wait for vllm-warden-engine-m1 failed: docker: cannot connect: "
            ) && said[0].ends_with("; retrying"),
            "{said:?}"
        );
        let (status, v) = tokio::time::timeout(
            bounded,
            post(
                addr,
                &format!("{PREFIX}/engines/{run_id}/terminate"),
                r#"{"grace_s": 30}"#,
            ),
        )
        .await
        .expect("terminate is bounded");
        assert_eq!(status, StatusCode::OK, "{v}");
        assert_eq!(v, json!({"returncode": 0}));
        let n = tokio::time::timeout(
            bounded,
            crate::supervise::stop_engines(&state.engines, Duration::from_secs(30)),
        )
        .await
        .expect("lmw's exit does not hang");
        assert_eq!(n, 0);
        // The pump ended quietly: nothing after what it had.
        assert!(std::fs::read_to_string(&log)
            .unwrap()
            .ends_with("loading\n"));
    }

    /// How the stateful daemon of [`model_daemon`] behaves.
    #[derive(Clone, Copy, Default)]
    struct Daemon {
        /// The image is missing at first; a pull answers after this long and makes it present
        /// only then.
        pull: Option<Duration>,
        /// `POST /start` answers after this long.
        start_delay: Duration,
        /// `DELETE /containers/<id>` answers this status (`204` when `None`).
        delete_status: Option<u16>,
        /// `DELETE /containers/<id>` answers after this long.
        delete_delay: Duration,
    }

    /// A daemon that keeps state, enough for spawns of model `m1` that overlap: containers by
    /// name (create `409` on a taken name, `404` "No such image" until a pull has finished),
    /// ids `c1`, `c2`, ... in create order, a started container's pid 4242, the log stream
    /// empty, every stop `204`, every wait code 0.
    async fn model_daemon(d: Daemon) -> FakeDaemon {
        use std::sync::Mutex;
        struct State {
            names: std::collections::HashMap<String, String>,
            image_at: Option<tokio::time::Instant>,
            created: usize,
        }
        let state = Mutex::new(State {
            names: Default::default(),
            image_at: d
                .pull
                .map(|_| tokio::time::Instant::now() + Duration::from_secs(3600)),
            created: 0,
        });
        let golden = golden_requests("spawn_pulls_missing_image");
        FakeDaemon::start(move |_, req| {
            let mut st = state.lock().unwrap();
            let method = req["method"].as_str().unwrap_or("");
            let path = req["path"].as_str().unwrap_or("");
            let rest = path.strip_prefix("/v1.44").unwrap_or(path);
            if rest == "/version" {
                return Reply::from_recorded(&golden[0]["response"]);
            }
            if method == "POST" && rest == "/images/create" {
                let delay = d.pull.unwrap_or_default();
                st.image_at = Some(tokio::time::Instant::now() + delay);
                return Reply::After(delay, Box::new(Reply::from_recorded(&golden[3]["response"])));
            }
            if rest.starts_with("/images/") {
                return Reply::from_recorded(&golden[4]["response"]);
            }
            if method == "POST" && rest == "/containers/create" {
                if st.image_at.is_some_and(|t| tokio::time::Instant::now() < t) {
                    return Reply::from_recorded(&golden[2]["response"]);
                }
                let name = req["query"][0][1].as_str().unwrap_or("").to_string();
                if st.names.contains_key(&name) {
                    return Reply::Json(409, json!({"message": format!("Conflict. The container name \"/{name}\" is already in use")}));
                }
                st.created += 1;
                let id = format!("c{}", st.created);
                st.names.insert(name, id.clone());
                return Reply::Json(201, json!({"Id": id, "Warnings": []}));
            }
            let Some(tail) = rest.strip_prefix("/containers/") else {
                return Reply::Json(599, json!({"message": "unexpected"}));
            };
            let (key, op) = tail.split_once('/').unwrap_or((tail, ""));
            let id = st.names.get(key).cloned().or_else(|| {
                st.names.values().find(|v| *v == key).cloned()
            });
            let Some(id) = id else {
                return Reply::Json(404, json!({"message": format!("No such container: {key}")}));
            };
            match (method, op) {
                ("GET", "json") => {
                    let mut body = golden[6]["response"]["body"].clone();
                    body["Id"] = json!(id);
                    body["State"] = json!({"Status": "running", "Running": true, "Pid": 4242, "ExitCode": 0});
                    Reply::Json(200, body)
                }
                ("POST", "start") => Reply::After(d.start_delay, Box::new(Reply::Empty(204))),
                ("GET", "logs") => Reply::from_recorded(&golden[9]["response"]),
                ("DELETE", "") => Reply::After(
                    d.delete_delay,
                    Box::new(match d.delete_status {
                        Some(status) => {
                            Reply::Json(status, json!({"message": "contract: remove failed"}))
                        }
                        None => {
                            st.names.retain(|_, v| *v != id);
                            Reply::Empty(204)
                        }
                    }),
                ),
                ("POST", "wait") => Reply::Json(200, json!({"StatusCode": 0, "Error": null})),
                _ => Reply::Empty(204),
            }
        })
        .await
    }

    /// Starts a docker spawn of `m1` through the route in a task (the app's call).
    fn spawn_call(
        addr: SocketAddr,
        dir: &std::path::Path,
    ) -> tokio::task::JoinHandle<(StatusCode, Value)> {
        let body = docker_body(dir);
        tokio::spawn(async move { post(addr, &format!("{PREFIX}/engines"), &body).await })
    }

    fn saw(suffix: &'static str, method: &'static str) -> impl Fn(&[Value]) -> bool {
        move |r: &[Value]| {
            r.iter().any(|q| {
                q["method"] == method && q["path"].as_str().is_some_and(|p| p.ends_with(suffix))
            })
        }
    }

    /// Waits up to 5 s for lmw to say `want`; what it said meanwhile.
    async fn said_eventually(want: &str) -> Vec<String> {
        let mut said = Vec::new();
        let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        while !said.iter().any(|l: &String| l == want) {
            assert!(tokio::time::Instant::now() < deadline, "{said:?}");
            tokio::time::sleep(Duration::from_millis(20)).await;
            said.extend(crate::engine::capture::take());
        }
        said
    }

    /// The requests as `METHOD /path` without the API version prefix.
    fn short(reqs: &[Value]) -> Vec<String> {
        lines(reqs)
            .into_iter()
            .map(|l| l.replacen("/v1.44", "", 1))
            .collect()
    }

    #[tokio::test]
    async fn a_docker_spawn_whose_caller_went_away_during_the_pull_starts_nothing() {
        // The caller goes away mid-pull (the app cancelled the load). The pull is not cut off,
        // but nothing is created once it ends: no container, no run.
        let dir = tempfile::tempdir().unwrap();
        let fake = model_daemon(Daemon {
            pull: Some(Duration::from_millis(1500)),
            ..Daemon::default()
        })
        .await;
        let (addr, state) = serve_docker(format!("unix://{}", fake.socket().display())).await;
        crate::engine::capture::take();
        let caller = spawn_call(addr, dir.path());
        assert!(
            fake.wait_until(Duration::from_secs(5), saw("/images/create", "POST"))
                .await
        );
        caller.abort();
        assert!(caller.await.unwrap_err().is_cancelled());
        said_eventually("engine for m1 was not started: its caller went away during the pull")
            .await;
        assert_eq!(
            short(&fake.requests()),
            [
                "GET /version",
                "GET /containers/vllm-warden-engine-m1/json",
                "POST /containers/create",
                "POST /images/create",
                "GET /images/vllm/vllm-openai:v0.20.0/json",
            ]
        );
        assert_eq!(state.engines.running(), 0);
        assert_eq!(state.engines.docker_spawns_in_flight(), 0);
    }

    #[tokio::test]
    async fn a_docker_spawn_whose_caller_went_away_is_removed() {
        // The caller goes away while the container starts: lmw finishes the start, then
        // force-removes the container, adds no run, and says so.
        let dir = tempfile::tempdir().unwrap();
        let fake = model_daemon(Daemon {
            start_delay: Duration::from_millis(1500),
            ..Daemon::default()
        })
        .await;
        let (addr, state) = serve_docker(format!("unix://{}", fake.socket().display())).await;
        crate::engine::capture::take();
        let caller = spawn_call(addr, dir.path());
        assert!(
            fake.wait_until(Duration::from_secs(5), saw("/c1/start", "POST"))
                .await
        );
        caller.abort();
        assert!(caller.await.unwrap_err().is_cancelled());
        said_eventually("engine for m1 started after its caller went away; removed").await;
        let reqs = fake.requests();
        assert_eq!(
            short(&reqs),
            [
                "GET /version",
                "GET /containers/vllm-warden-engine-m1/json",
                "POST /containers/create",
                "GET /containers/c1/json",
                "POST /containers/c1/start",
                "GET /containers/c1/json",
                "DELETE /containers/c1",
            ]
        );
        assert_eq!(
            reqs.last().unwrap()["query"],
            json!([["v", "False"], ["link", "False"], ["force", "True"]])
        );
        assert_eq!(state.engines.running(), 0);
        // Nothing is left for lmw's exit.
        let n = tokio::time::timeout(
            Duration::from_secs(10),
            crate::supervise::stop_engines(&state.engines, Duration::from_secs(1)),
        )
        .await
        .expect("lmw's exit does not hang");
        assert_eq!(n, 0);
        assert_eq!(fake.requests().len(), 7);
    }

    #[tokio::test]
    async fn a_failed_remove_of_an_abandoned_engine_is_said() {
        let dir = tempfile::tempdir().unwrap();
        let fake = model_daemon(Daemon {
            start_delay: Duration::from_millis(1000),
            delete_status: Some(500),
            ..Daemon::default()
        })
        .await;
        let (addr, state) = serve_docker(format!("unix://{}", fake.socket().display())).await;
        crate::engine::capture::take();
        let caller = spawn_call(addr, dir.path());
        assert!(
            fake.wait_until(Duration::from_secs(5), saw("/c1/start", "POST"))
                .await
        );
        caller.abort();
        said_eventually(
            "engine for m1 started after its caller went away; removing it failed: docker: 500 contract: remove failed",
        )
        .await;
        assert_eq!(state.engines.running(), 0);
    }

    #[tokio::test]
    async fn an_abandoned_engine_already_gone_is_not_a_failure() {
        // The forced remove of an abandoned container answers 404 (someone removed it
        // first): the container is gone, which is all the remove was for.
        let dir = tempfile::tempdir().unwrap();
        let fake = model_daemon(Daemon {
            start_delay: Duration::from_millis(1000),
            delete_status: Some(404),
            ..Daemon::default()
        })
        .await;
        let (addr, state) = serve_docker(format!("unix://{}", fake.socket().display())).await;
        crate::engine::capture::take();
        let caller = spawn_call(addr, dir.path());
        assert!(
            fake.wait_until(Duration::from_secs(5), saw("/c1/start", "POST"))
                .await
        );
        caller.abort();
        let said = said_eventually(
            "engine for m1 started after its caller went away; it was already gone",
        )
        .await;
        assert!(!said.iter().any(|l| l.contains("failed")), "{said:?}");
        assert_eq!(state.engines.running(), 0);
    }

    /// Spawns `m1` through the route and waits for its answer: the run id.
    async fn spawned_run(addr: SocketAddr, dir: &std::path::Path) -> String {
        let (status, v) = spawn_call(addr, dir).await.unwrap();
        assert_eq!(status, StatusCode::OK, "{v}");
        v["run_id"].as_str().unwrap().to_string()
    }

    #[tokio::test]
    async fn an_abandoned_run_counts_in_flight_for_the_exit_stop() {
        // A run taken back after it was added (its caller went away before the answer):
        // until its forced remove has answered it counts as a docker spawn in flight, so
        // lmw's exit stop waits for the remove instead of exiting under it.
        let dir = tempfile::tempdir().unwrap();
        let fake = model_daemon(Daemon {
            delete_delay: Duration::from_millis(1000),
            ..Daemon::default()
        })
        .await;
        let (addr, state) = serve_docker(format!("unix://{}", fake.socket().display())).await;
        let run_id = spawned_run(addr, dir.path()).await;
        crate::engine::capture::take();
        let table = state.engines.clone();
        let abandon = tokio::spawn(async move { table.abandon_docker(&run_id, "m1").await });
        assert!(
            fake.wait_until(Duration::from_secs(5), saw("/containers/c1", "DELETE"))
                .await
        );
        assert_eq!(state.engines.running(), 0);
        assert_eq!(state.engines.docker_spawns_in_flight(), 1);
        let n = crate::supervise::stop_engines(&state.engines, Duration::from_secs(5)).await;
        assert_eq!(n, 0);
        // The exit stop returned only once the remove had answered and been said.
        assert_eq!(state.engines.docker_spawns_in_flight(), 0);
        assert_eq!(
            crate::engine::capture::take(),
            ["engine for m1 started after its caller went away; removed"]
        );
        abandon.await.unwrap();
    }

    #[tokio::test]
    async fn an_abandoned_run_is_removed_under_the_spawn_lock_of_its_name() {
        // R1 is added, then a reload (A2) of the same model starts and holds the name's
        // spawn lock while its container starts; R1's caller goes away now. R1's forced
        // remove waits for A2 to end, so it never races A2 at the name; A2's leftover removal
        // got there first, and the remove's 404 is not said as a failure.
        let dir = tempfile::tempdir().unwrap();
        let fake = model_daemon(Daemon {
            start_delay: Duration::from_millis(1000),
            ..Daemon::default()
        })
        .await;
        let (addr, state) = serve_docker(format!("unix://{}", fake.socket().display())).await;
        let r1 = spawned_run(addr, dir.path()).await;
        let a2 = spawn_call(addr, dir.path());
        assert!(
            fake.wait_until(Duration::from_secs(5), saw("/c2/start", "POST"))
                .await
        );
        crate::engine::capture::take();
        let table = state.engines.clone();
        let abandon = tokio::spawn(async move { table.abandon_docker(&r1, "m1").await });
        let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        while state.engines.docker_spawns_in_flight() < 2 {
            assert!(tokio::time::Instant::now() < deadline);
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        let (status, v) = tokio::time::timeout(Duration::from_secs(10), a2)
            .await
            .expect("A2 answers")
            .unwrap();
        assert_eq!(status, StatusCode::OK, "{v}");
        tokio::time::timeout(Duration::from_secs(10), abandon)
            .await
            .expect("the abandon ends")
            .unwrap();
        let reqs = short(&fake.requests());
        let a2_done = reqs
            .iter()
            .rposition(|l| l == "GET /containers/c2/json")
            .unwrap();
        let removes: Vec<usize> = reqs
            .iter()
            .enumerate()
            .filter(|(_, l)| *l == "DELETE /containers/c1")
            .map(|(i, _)| i)
            .collect();
        // A2's leftover removal, then (after A2 ended) R1's own.
        assert_eq!(removes.len(), 2, "{reqs:?}");
        assert!(removes[0] < a2_done && a2_done < removes[1], "{reqs:?}");
        assert_eq!(
            crate::engine::capture::take(),
            ["engine for m1 started after its caller went away; it was already gone"]
        );
        assert_eq!(state.engines.running(), 1);
        assert_eq!(state.engines.docker_spawns_in_flight(), 0);
        stop_all(&state).await;
    }

    #[tokio::test]
    async fn a_reload_waits_for_the_abandoned_spawn_of_the_same_model() {
        // A1 is cancelled while its container starts; A2 (a reload of the same model) comes
        // in meanwhile. A2 waits for A1 to end (its container removed), then runs the whole
        // sequence: no 409 for the name, and only A2 in the table.
        let dir = tempfile::tempdir().unwrap();
        let fake = model_daemon(Daemon {
            start_delay: Duration::from_millis(1000),
            ..Daemon::default()
        })
        .await;
        let (addr, state) = serve_docker(format!("unix://{}", fake.socket().display())).await;
        crate::engine::capture::take();
        let a1 = spawn_call(addr, dir.path());
        assert!(
            fake.wait_until(Duration::from_secs(5), saw("/c1/start", "POST"))
                .await
        );
        a1.abort();
        let a2 = spawn_call(addr, dir.path());
        let (status, v) = tokio::time::timeout(Duration::from_secs(10), a2)
            .await
            .expect("A2 answers")
            .unwrap();
        assert_eq!(status, StatusCode::OK, "{v}");
        assert_eq!(v["host"], "vllm-warden-engine-m1");
        let reqs = short(&fake.requests());
        let removed = reqs
            .iter()
            .position(|l| l == "DELETE /containers/c1")
            .unwrap();
        let a2_probe = reqs
            .iter()
            .enumerate()
            .filter(|(_, l)| *l == "GET /containers/vllm-warden-engine-m1/json")
            .nth(1)
            .map(|(i, _)| i)
            .unwrap();
        assert!(removed < a2_probe, "{reqs:?}");
        assert_eq!(
            reqs[a2_probe..a2_probe + 5],
            [
                "GET /containers/vllm-warden-engine-m1/json",
                "POST /containers/create",
                "GET /containers/c2/json",
                "POST /containers/c2/start",
                "GET /containers/c2/json",
            ],
            "{reqs:?}"
        );
        assert_eq!(state.engines.running(), 1);
        stop_all(&state).await;
    }

    #[tokio::test]
    async fn a_reload_waits_for_the_spawn_cancelled_mid_pull() {
        // A1 is cancelled mid-pull; A2 (a reload of the same model) comes in while A1 still
        // pulls. A2 does not join the pull or race A1 to the create: it waits until A1 ended
        // (after its pull, creating nothing), then finds the image present and runs.
        let dir = tempfile::tempdir().unwrap();
        let fake = model_daemon(Daemon {
            pull: Some(Duration::from_millis(1000)),
            ..Daemon::default()
        })
        .await;
        let (addr, state) = serve_docker(format!("unix://{}", fake.socket().display())).await;
        let a1 = spawn_call(addr, dir.path());
        assert!(
            fake.wait_until(Duration::from_secs(5), saw("/images/create", "POST"))
                .await
        );
        a1.abort();
        let a2 = spawn_call(addr, dir.path());
        let (status, v) = tokio::time::timeout(Duration::from_secs(10), a2)
            .await
            .expect("A2 answers")
            .unwrap();
        assert_eq!(status, StatusCode::OK, "{v}");
        assert_eq!(
            short(&fake.requests())[..10],
            [
                "GET /version",
                "GET /containers/vllm-warden-engine-m1/json",
                "POST /containers/create",
                "POST /images/create",
                "GET /images/vllm/vllm-openai:v0.20.0/json",
                // A2, after A1 ended.
                "GET /containers/vllm-warden-engine-m1/json",
                "POST /containers/create",
                "GET /containers/c1/json",
                "POST /containers/c1/start",
                "GET /containers/c1/json",
            ]
        );
        assert_eq!(state.engines.running(), 1);
        stop_all(&state).await;
    }

    #[tokio::test]
    async fn a_spawn_waiting_for_the_same_model_ends_when_its_caller_goes() {
        // A2 waits behind A1 (still starting); A2's caller goes away while it waits: A2 ends
        // without asking the daemon anything, and lmw's exit does not wait for it.
        let dir = tempfile::tempdir().unwrap();
        let fake = model_daemon(Daemon {
            start_delay: Duration::from_millis(1500),
            ..Daemon::default()
        })
        .await;
        let (addr, state) = serve_docker(format!("unix://{}", fake.socket().display())).await;
        let a1 = spawn_call(addr, dir.path());
        assert!(
            fake.wait_until(Duration::from_secs(5), saw("/c1/start", "POST"))
                .await
        );
        let a2 = spawn_call(addr, dir.path());
        let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        while state.engines.docker_spawns_in_flight() < 2 {
            assert!(tokio::time::Instant::now() < deadline);
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        a2.abort();
        let deadline = tokio::time::Instant::now() + Duration::from_secs(1);
        while state.engines.docker_spawns_in_flight() > 1 {
            assert!(tokio::time::Instant::now() < deadline, "A2 still waits");
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        let (status, v) = a1.await.unwrap();
        assert_eq!(status, StatusCode::OK, "{v}");
        let reqs = short(&fake.requests());
        assert_eq!(
            reqs.iter()
                .filter(|l| *l == "POST /containers/create")
                .count(),
            1,
            "{reqs:?}"
        );
        assert_eq!(state.engines.running(), 1);
        stop_all(&state).await;
    }

    /// A daemon replaying `spawn_basic_vllm` for the spawn, and answering every later
    /// `POST .../wait` with `wait(k)` (k counts the wait calls from 0); anything else gets
    /// `204`. Also returns the wait call count.
    async fn wait_daemon(
        wait: impl Fn(usize) -> Reply + Send + Sync + 'static,
    ) -> (FakeDaemon, Arc<std::sync::atomic::AtomicUsize>) {
        let golden = golden_requests("spawn_basic_vllm");
        let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let c = Arc::clone(&calls);
        let fake = FakeDaemon::start(move |n, req| {
            if req["path"].as_str().is_some_and(|p| p.ends_with("/wait")) {
                return wait(c.fetch_add(1, std::sync::atomic::Ordering::SeqCst));
            }
            match golden.get(n) {
                Some(w) => Reply::from_recorded(&w["response"]),
                None => Reply::Empty(204),
            }
        })
        .await;
        (fake, calls)
    }

    #[tokio::test]
    async fn docker_wait_retries_until_the_daemon_answers() {
        let dir = tempfile::tempdir().unwrap();
        let (fake, calls) = wait_daemon(|k| {
            if k < 2 {
                Reply::Drop
            } else {
                Reply::Json(200, json!({"StatusCode": 3, "Error": null}))
            }
        })
        .await;
        let (addr, _state) = serve_docker(format!("unix://{}", fake.socket().display())).await;
        let v = spawn_docker(addr, &fake, dir.path()).await;
        let run_id = v["run_id"].as_str().unwrap();
        crate::engine::capture::take();
        let (status, v) = get(
            addr,
            &format!("{PREFIX}/engines/{run_id}/wait?timeout_s=10"),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{v}");
        assert_eq!(v, json!({"exited": true, "returncode": 3}));
        assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 3);
        let said = crate::engine::capture::take();
        assert_eq!(said.len(), 2, "{said:?}");
        assert!(
            said[0].starts_with("docker wait for vllm-warden-engine-m1 failed: docker: ")
                && said[0].ends_with("; retrying"),
            "{said:?}"
        );
        assert_eq!(
            said[1],
            "docker wait for vllm-warden-engine-m1 answering again"
        );
    }

    #[tokio::test]
    async fn docker_wait_403_retries() {
        // An authz plugin or socket proxy refusing /wait says nothing about the container.
        let dir = tempfile::tempdir().unwrap();
        let (fake, calls) = wait_daemon(|k| {
            if k < 2 {
                Reply::Json(403, json!({"message": "authorization denied by plugin"}))
            } else {
                Reply::Json(200, json!({"StatusCode": 3, "Error": null}))
            }
        })
        .await;
        let (addr, _state) = serve_docker(format!("unix://{}", fake.socket().display())).await;
        let v = spawn_docker(addr, &fake, dir.path()).await;
        let run_id = v["run_id"].as_str().unwrap();
        crate::engine::capture::take();
        let (status, v) = get(
            addr,
            &format!("{PREFIX}/engines/{run_id}/wait?timeout_s=10"),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{v}");
        assert_eq!(v, json!({"exited": true, "returncode": 3}));
        assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 3);
        assert_eq!(
            crate::engine::capture::take(),
            [
                "docker wait for vllm-warden-engine-m1 failed: docker: 403 authorization denied by plugin; retrying",
                "docker wait for vllm-warden-engine-m1 answering again",
            ]
        );
    }

    #[tokio::test]
    async fn docker_wait_404_is_code_0() {
        let dir = tempfile::tempdir().unwrap();
        let (fake, calls) =
            wait_daemon(|_| Reply::Json(404, json!({"message": "No such container: x"}))).await;
        let (addr, state) = serve_docker(format!("unix://{}", fake.socket().display())).await;
        let v = spawn_docker(addr, &fake, dir.path()).await;
        let run_id = v["run_id"].as_str().unwrap();
        crate::engine::capture::take();
        let (_, v) = get(addr, &format!("{PREFIX}/engines/{run_id}/wait?timeout_s=5")).await;
        assert_eq!(v, json!({"exited": true, "returncode": 0}));
        assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 1);
        assert_eq!(
            crate::engine::capture::take(),
            ["docker wait for vllm-warden-engine-m1 failed: docker: 404 No such container: x"]
        );
        assert_eq!(state.engines.running(), 0);
    }

    #[tokio::test]
    async fn terminate_during_a_retrying_wait_ends_within_its_bound() {
        let dir = tempfile::tempdir().unwrap();
        let (fake, _calls) =
            wait_daemon(|_| Reply::Json(500, json!({"message": "daemon restarting"}))).await;
        let (addr, state) = serve_docker(format!("unix://{}", fake.socket().display())).await;
        let v = spawn_docker(addr, &fake, dir.path()).await;
        let run_id = v["run_id"].as_str().unwrap();
        let (_, v) = get(
            addr,
            &format!("{PREFIX}/engines/{run_id}/wait?timeout_s=1.5"),
        )
        .await;
        assert_eq!(v, json!({"exited": false}));
        let t0 = tokio::time::Instant::now();
        let (status, v) = post(
            addr,
            &format!("{PREFIX}/engines/{run_id}/terminate"),
            r#"{"grace_s": 0}"#,
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{v}");
        assert_eq!(v, json!({"returncode": 0}));
        // The next failed wait call (within WAIT_RETRY) ends it, well inside grace + KILL_WAIT.
        assert!(t0.elapsed() < Duration::from_secs(5), "{:?}", t0.elapsed());
        assert_eq!(state.engines.running(), 0);
        let tail = lines(&fake.requests());
        assert!(tail
            .iter()
            .any(|l| l.starts_with("POST ") && l.ends_with("/stop")));
        assert!(tail.last().unwrap().starts_with("DELETE "), "{tail:?}");
        // The wait task stops asking once the run has its code.
        let n = fake.requests().len();
        tokio::time::sleep(Duration::from_millis(1500)).await;
        assert_eq!(fake.requests().len(), n);
    }

    #[tokio::test]
    async fn a_docker_spawn_in_flight_at_exit_removes_its_container() {
        let dir = tempfile::tempdir().unwrap();
        let golden = golden_requests("spawn_basic_vllm");
        let fake = FakeDaemon::start(move |n, req| {
            let r = match golden.get(n) {
                Some(w) => Reply::from_recorded(&w["response"]),
                None => Reply::Empty(204),
            };
            if req["path"].as_str().is_some_and(|p| p.ends_with("/start")) {
                return Reply::After(Duration::from_millis(500), Box::new(r));
            }
            if req["method"] == "DELETE" {
                return Reply::Empty(204);
            }
            r
        })
        .await;
        let (addr, state) = serve_docker(format!("unix://{}", fake.socket().display())).await;
        let body = docker_body(dir.path());
        let spawn =
            tokio::spawn(async move { post(addr, &format!("{PREFIX}/engines"), &body).await });
        assert!(
            fake.wait_until(Duration::from_secs(5), |r| r
                .iter()
                .any(|q| q["path"].as_str().unwrap().ends_with("/start")))
                .await
        );
        assert_eq!(state.engines.docker_spawns_in_flight(), 1);
        let n = crate::supervise::stop_engines(&state.engines, Duration::from_secs(1)).await;
        assert_eq!(n, 0);
        // stop_engines returned only after the spawn removed what it started.
        let reqs = fake.requests();
        let last = reqs.last().unwrap();
        assert_eq!(last["method"], "DELETE", "{:?}", lines(&reqs));
        assert_eq!(
            last["query"],
            json!([["v", "False"], ["link", "False"], ["force", "True"]])
        );
        assert_eq!(state.engines.docker_spawns_in_flight(), 0);
        let (status, v) = spawn.await.unwrap();
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{v}");
        assert_eq!(state.engines.running(), 0);
    }

    #[tokio::test]
    async fn exit_stops_docker_runs() {
        let dir = tempfile::tempdir().unwrap();
        let golden = golden_requests("terminate_running");
        let fake = FakeDaemon::replay(golden.clone()).await;
        let (addr, state) = serve_docker(format!("unix://{}", fake.socket().display())).await;
        let local_dir = tempfile::tempdir().unwrap();
        let (local, _) = spawn_sh(addr, local_dir.path(), "exec sleep 600").await;
        spawn_docker(addr, &fake, dir.path()).await;
        assert_eq!(state.engines.running(), 2);
        let n =
            crate::supervise::stop_engines(&state.engines, crate::supervise::ENGINE_GRACE).await;
        assert_eq!(n, 2);
        assert_eq!(state.engines.running(), 0);
        // stop t=30, the wait, then the forced remove: the golden's tail.
        let got = fake.requests();
        assert_eq!(lines(&got), lines(&golden));
        let tail: Vec<&Value> = got.iter().rev().take(3).collect();
        assert_eq!(tail[2]["query"], json!([["t", "30"]]));
        assert_eq!(
            tail[0]["query"],
            json!([["v", "False"], ["link", "False"], ["force", "True"]])
        );
        let (_, v) = get(addr, &format!("{PREFIX}/engines/{local}/wait?timeout_s=0")).await;
        assert_eq!(v, json!({"exited": true, "returncode": -libc::SIGTERM}));
    }

    #[tokio::test]
    async fn local_spawn_body_without_driver_still_works() {
        let dir = tempfile::tempdir().unwrap();
        let (addr, state) = serve_state().await;
        let mut body: Value = serde_json::from_str(&spawn_body(
            dir.path(),
            "m",
            &["sh", "-c", "exec sleep 600"],
        ))
        .unwrap();
        for driver in [None, Some("local")] {
            if let Some(d) = driver {
                body["driver"] = json!(d);
            }
            let (status, v) = post(addr, &format!("{PREFIX}/engines"), &body.to_string()).await;
            assert_eq!(status, StatusCode::OK, "{driver:?}: {v}");
            let keys: Vec<&String> = v.as_object().unwrap().keys().collect();
            assert_eq!(keys, ["run_id", "pid"]);
        }
        for bad in [json!("podman"), json!(1)] {
            body["driver"] = bad.clone();
            let (status, v) = post(addr, &format!("{PREFIX}/engines"), &body.to_string()).await;
            assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY, "{bad}: {v}");
        }
        // A docker body missing its docker fields is a 422 too.
        body["driver"] = json!("docker");
        let (status, _) = post(addr, &format!("{PREFIX}/engines"), &body.to_string()).await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
        assert_eq!(state.engines.running(), 2);
        stop_all(&state).await;
    }

    #[tokio::test]
    async fn engine_routes_take_only_their_method() {
        let (addr, state) = serve_state().await;
        for (method, path) in [
            (Method::GET, format!("{PREFIX}/engines")),
            (Method::POST, format!("{PREFIX}/engines/x/wait")),
            (Method::HEAD, format!("{PREFIX}/engines/x/wait")),
            (Method::GET, format!("{PREFIX}/engines/x/terminate")),
        ] {
            let (status, _) = call(addr, method.clone(), &path, Some(&bearer())).await;
            assert_eq!(status, StatusCode::METHOD_NOT_ALLOWED, "{method} {path}");
        }
        assert_eq!(state.engines.running(), 0);
    }
}
