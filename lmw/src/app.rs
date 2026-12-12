//! The front door's router: bookmark redirects, the web UI, the edition's routes, and
//! everything else forwarded to the Python app.
//!
//! Order: with a web UI, a `GET`/`HEAD` that the redirect table claims is answered first
//! (as Caddy's `redir` block did, ahead of every route), then `/ui` (the export); then the
//! edition's routes; then the fallback, which forwards to the Python app. Without a web UI
//! there are no redirects either (the app registered them only next to its `/ui` mount):
//! those paths go to the app.

use std::io;
use std::net::SocketAddr;

use axum::body::Body;
use axum::extract::{ConnectInfo, OriginalUri, Request};
use axum::http::{header, HeaderName, HeaderValue, Method, StatusCode, Uri};
use axum::middleware::{from_fn, Next};
use axum::response::Response;
use axum::routing::any;
use axum::Router;

use crate::config::Config;
use crate::edition::Edition;
use crate::edition_context::EditionContext;
use crate::forward::{forward, Upstream};
use crate::redirects::redirect_for;
use crate::webui::{add_hsts, forwarded_https, webui_router, WebUi};

/// The headers the Python app's SecurityHeadersMiddleware (app/utils/security_headers.py,
/// BASE_HEADERS) puts on every response, its redirects included.
const API_HEADERS: [(&str, &str); 5] = [
    ("x-content-type-options", "nosniff"),
    ("referrer-policy", "strict-origin-when-cross-origin"),
    ("x-frame-options", "DENY"),
    (
        "permissions-policy",
        "accelerometer=(), camera=(), geolocation=(), gyroscope=(), magnetometer=(), \
         microphone=(), payment=(), usb=(), browsing-topics=()",
    ),
    (
        "content-security-policy",
        "default-src 'none'; frame-ancestors 'none'; sandbox",
    ),
];

/// The web UI export the config names: the directory, else the embedded one, if any.
fn web_ui(cfg: &Config) -> Option<WebUi> {
    match &cfg.webui_dir {
        Some(dir) => Some(WebUi::Dir(dir.clone())),
        #[cfg(feature = "embed-ui")]
        None => Some(WebUi::Embedded),
        #[cfg(not(feature = "embed-ui"))]
        None => None,
    }
}

/// Errs as [`build_router`] would on the web UI export, without building the rest: for a
/// check before anything is started.
pub fn check_webui(cfg: &Config) -> io::Result<()> {
    match web_ui(cfg) {
        Some(ui) => webui_router(ui).map(drop),
        None => Ok(()),
    }
}

/// Builds the public router, with the edition's routes when there is a context for them
/// (none: their paths go to the app). Errs when the web UI export is configured but
/// unusable (the caller exits 1, as `mount_webui` refuses to start).
pub fn build_router(
    cfg: &Config,
    up: Upstream,
    edition: &dyn Edition,
    ctx: Option<&EditionContext>,
) -> io::Result<Router> {
    let ui = web_ui(cfg);

    let with_ui = ui.is_some();
    let mut router = Router::new();
    if let Some(ui) = ui {
        // The app aliases /ui/healthz to /healthz next to its UI mount (app/main.py), as the
        // standalone UI's rewrite did: the front door keeps that alias.
        let healthz_up = up.clone();
        router = router.merge(webui_router(ui)?).route(
            "/ui/healthz",
            any(
                move |ConnectInfo(peer): ConnectInfo<SocketAddr>, req: Request| async move {
                    forward(&healthz_up, peer, to_healthz(req)).await
                },
            ),
        );
    }
    let router = match ctx {
        Some(ctx) => router.merge(edition.routes(ctx)),
        None => router,
    };
    #[cfg(feature = "test-helpers")]
    let router = router.merge(crate::auth::test_route::router(cfg.data_dir.clone()));
    let router = router.fallback(
        move |ConnectInfo(peer): ConnectInfo<SocketAddr>, req: Request| async move {
            forward(&up, peer, req).await
        },
    );
    if with_ui {
        Ok(router.layer(from_fn(bookmark_redirects)))
    } else {
        Ok(router)
    }
}

/// `/ui/healthz?<query>` becomes `/healthz?<query>`.
fn to_healthz(mut req: Request) -> Request {
    let target = match req.uri().query() {
        Some(q) => format!("/healthz?{q}"),
        None => "/healthz".to_string(),
    };
    if let Ok(uri) = target.parse::<Uri>() {
        req.extensions_mut().insert(OriginalUri(uri.clone()));
        *req.uri_mut() = uri;
    }
    req
}

/// The v1-bookmark redirects, for `GET` and `HEAD` only (the app registers them as GET
/// routes, which Starlette also answers for HEAD); any other method goes on to the app.
async fn bookmark_redirects(req: Request, next: Next) -> Response {
    if req.method() == Method::GET || req.method() == Method::HEAD {
        let uri = req.uri();
        if let Some((status, location)) = redirect_for(uri.path(), uri.query().unwrap_or("")) {
            let mut resp = redirect(status, &location);
            add_hsts(&mut resp, forwarded_https(req.headers()));
            return resp;
        }
    }
    next.run(req).await
}

/// Starlette's `RedirectResponse`: an empty body, the quoted Location, and the app's
/// security headers. The caller adds HSTS for a browser that came over HTTPS.
fn redirect(status: StatusCode, location: &str) -> Response {
    let mut resp = Response::new(Body::empty());
    *resp.status_mut() = status;
    let headers = resp.headers_mut();
    headers.insert(header::CONTENT_LENGTH, HeaderValue::from_static("0"));
    // Every byte of a quoted location is visible ASCII, so this cannot fail.
    if let Ok(value) = HeaderValue::from_str(&quote_location(location)) {
        headers.insert(header::LOCATION, value);
    }
    for (name, value) in API_HEADERS {
        headers.insert(
            HeaderName::from_static(name),
            HeaderValue::from_static(value),
        );
    }
    resp
}

/// Starlette's `RedirectResponse` quoting of a Location:
/// `quote(url, safe=":/%#?=@[]!$&'()*+,;")`. The app builds the URL from the raw path and
/// query decoded as latin-1, so each byte outside the safe set is one character to it, which
/// `quote` writes as that character's UTF-8 bytes, percent-encoded.
pub fn quote_location(location: &str) -> String {
    const SAFE: &[u8] = b"_.-~:/%#?=@[]!$&'()*+,;";
    let mut out = String::with_capacity(location.len());
    for &b in location.as_bytes() {
        if b.is_ascii_alphanumeric() || SAFE.contains(&b) {
            out.push(b as char);
        } else {
            let mut utf8 = [0u8; 2];
            for byte in char::from(b).encode_utf8(&mut utf8).bytes() {
                out.push_str(&format!("%{byte:02X}"));
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::path::PathBuf;
    use std::time::Duration;

    use axum::extract::Request;
    use axum::http::{HeaderMap, StatusCode};
    use axum::routing::get;
    use http_body_util::BodyExt;
    use hyper_util::client::legacy::connect::HttpConnector;
    use hyper_util::client::legacy::Client;
    use hyper_util::rt::TokioExecutor;
    use tokio::net::TcpListener;

    use std::sync::Arc;

    use crate::auth::{Need, Verifier};
    use crate::edition::Community;
    use crate::edition_context::EditionContext;

    fn fixture_dir() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../tests/contract/webui_fixture")
    }

    fn config(webui_dir: Option<PathBuf>) -> Config {
        let mut cfg = Config::from_env(|_| None).unwrap();
        cfg.webui_dir = webui_dir;
        cfg
    }

    /// The Python app's stand-in: answers `up <METHOD> <path?query>` with `x-up: 1`.
    async fn upstream() -> u16 {
        let app = Router::new().fallback(|req: Request| async move {
            let pq = req.uri().path_and_query().unwrap().as_str().to_string();
            ([("x-up", "1")], format!("up {} {pq}", req.method()))
        });
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        port
    }

    async fn serve(router: Router) -> SocketAddr {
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
        addr
    }

    /// The front door over a stand-in app, and the data dir of its edition context: keep the
    /// dir while the front door is called.
    async fn front(
        webui: Option<PathBuf>,
        edition: &dyn Edition,
    ) -> (SocketAddr, tempfile::TempDir) {
        let up = Upstream::new(upstream().await);
        let (dir, ctx) = edition_context(up.clone());
        let addr = serve(build_router(&config(webui), up, edition, Some(&ctx)).unwrap()).await;
        (addr, dir)
    }

    const JWT_SECRET: &str = "jwt-secret-jwt-secret-jwt-secret-jwt-secret";
    const COOKIE_SECRET: &str = "cookie-secret-cookie-secret-cookie-secret";

    /// A data dir with the sign-in tables and one admin token, `vwa_t1` (user `admin`), and
    /// the edition context over it. Keep the dir while the verifier is used.
    fn edition_context(up: Upstream) -> (tempfile::TempDir, EditionContext) {
        let dir = tempfile::tempdir().unwrap();
        let conn = crate::db::open_db(&dir.path().join("vllm-warden.db")).unwrap();
        conn.execute_batch(
            "CREATE TABLE api_tokens (id TEXT, hash TEXT, scope TEXT, created_by TEXT, \
             expires_at TEXT, revoked_at TEXT, paused_at TEXT);
             CREATE TABLE auth_sessions (sid TEXT PRIMARY KEY, kind TEXT NOT NULL, \
             subject TEXT NOT NULL, created_at REAL NOT NULL, revoked_at REAL);",
        )
        .unwrap();
        conn.execute(
            "INSERT INTO api_tokens VALUES ('t1', ?1, 'admin', 'admin', NULL, NULL, NULL)",
            [crate::auth::tokens::hash_token("vwa_t1")],
        )
        .unwrap();
        let verifier = Verifier::open_with(dir.path(), &|k| match k {
            "VW_JWT_SECRET" => Some(JWT_SECRET.into()),
            "VW_COOKIE_SECRET" => Some(COOKIE_SECRET.into()),
            _ => None,
        })
        .unwrap();
        let ctx = EditionContext {
            verifier: Arc::new(verifier),
            upstream: up,
            data_dir: dir.path().to_path_buf(),
            tokens: Arc::new(crate::edition_context::MemoryTokens::default()),
        };
        (dir, ctx)
    }

    async fn call(addr: SocketAddr, method: &str, path: &str) -> (StatusCode, HeaderMap, String) {
        call_with(addr, method, path, &[]).await
    }

    async fn call_with(
        addr: SocketAddr,
        method: &str,
        path: &str,
        headers: &[(&str, &str)],
    ) -> (StatusCode, HeaderMap, String) {
        let client: Client<HttpConnector, axum::body::Body> =
            Client::builder(TokioExecutor::new()).build(HttpConnector::new());
        let mut req = axum::http::Request::builder()
            .method(method)
            .uri(format!("http://{addr}{path}"));
        for (k, v) in headers {
            req = req.header(*k, *v);
        }
        let req = req.body(axum::body::Body::empty()).unwrap();
        let resp = tokio::time::timeout(Duration::from_secs(5), client.request(req))
            .await
            .unwrap()
            .unwrap();
        let (parts, body) = resp.into_parts();
        let body = body.collect().await.unwrap().to_bytes();
        (
            parts.status,
            parts.headers,
            String::from_utf8_lossy(&body).into_owned(),
        )
    }

    #[tokio::test]
    async fn get_and_head_redirect_with_the_api_headers() {
        let (addr, _dir) = front(Some(fixture_dir()), &Community).await;
        for method in ["GET", "HEAD"] {
            let (status, headers, body) = call(addr, method, "/login/a%20b?x=1").await;
            assert_eq!(status, StatusCode::PERMANENT_REDIRECT, "{method}");
            assert_eq!(headers["location"], "/ui/login/a%20b?x=1");
            assert_eq!(headers["content-length"], "0");
            assert_eq!(
                headers["content-security-policy"],
                "default-src 'none'; frame-ancestors 'none'; sandbox"
            );
            assert_eq!(headers["x-content-type-options"], "nosniff");
            assert_eq!(headers["x-frame-options"], "DENY");
            assert!(body.is_empty());
        }
        let (status, headers, _) = call(addr, "GET", "/ui/models/abc").await;
        assert_eq!(status, StatusCode::PERMANENT_REDIRECT);
        assert_eq!(headers["location"], "/ui/models/detail/?id=abc");
    }

    #[tokio::test]
    async fn compliance_redirects_to_the_ui_page_which_carries_the_ui_headers() {
        let (addr, _dir) = front(Some(fixture_dir()), &Community).await;
        let (status, headers, _) = call(addr, "GET", "/compliance").await;
        assert_eq!(status, StatusCode::TEMPORARY_REDIRECT);
        assert_eq!(headers["location"], "/ui/compliance/");
        assert_eq!(headers["x-frame-options"], "DENY");
        let (status, headers, body) = call(addr, "GET", "/ui/compliance/").await;
        assert_eq!(status, StatusCode::OK);
        assert!(!headers.contains_key("x-up"));
        assert!(body.contains("compliance"), "{body}");
        for (name, value) in crate::webui::UI_HEADERS {
            assert_eq!(headers[name], value, "{name}");
        }
        // The data the page reads is the app's.
        let (_, headers, body) = call(addr, "GET", "/api/compliance/public").await;
        assert_eq!(headers["x-up"], "1");
        assert_eq!(body, "up GET /api/compliance/public");
    }

    #[tokio::test]
    async fn redirect_hsts_only_when_forwarded_proto_is_https() {
        let (addr, _dir) = front(Some(fixture_dir()), &Community).await;
        let (_, headers, _) = call(addr, "GET", "/models").await;
        assert!(!headers.contains_key("strict-transport-security"));
        let (status, headers, _) =
            call_with(addr, "GET", "/models", &[("x-forwarded-proto", "https")]).await;
        assert_eq!(status, StatusCode::PERMANENT_REDIRECT);
        assert_eq!(headers["strict-transport-security"], "max-age=31536000");
        let (_, headers, _) =
            call_with(addr, "GET", "/models", &[("x-forwarded-proto", "http")]).await;
        assert!(!headers.contains_key("strict-transport-security"));
        // The UI's own responses through the whole router get it too.
        let (_, headers, _) =
            call_with(addr, "GET", "/ui/", &[("x-forwarded-proto", "https, http")]).await;
        assert_eq!(headers["strict-transport-security"], "max-age=31536000");
    }

    #[tokio::test]
    async fn other_methods_are_forwarded() {
        let (addr, _dir) = front(Some(fixture_dir()), &Community).await;
        let (status, headers, body) = call(addr, "POST", "/login").await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(headers["x-up"], "1");
        assert_eq!(body, "up POST /login");
    }

    #[tokio::test]
    async fn ui_is_served_and_the_rest_forwarded() {
        let (addr, _dir) = front(Some(fixture_dir()), &Community).await;
        let (status, headers, body) = call(addr, "GET", "/ui/").await;
        assert_eq!(status, StatusCode::OK);
        assert!(!headers.contains_key("x-up"));
        assert!(body.contains("<body>root</body>"), "{body}");

        let (status, _, body) = call(addr, "GET", "/api/models?x=%2F").await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body, "up GET /api/models?x=%2F");
        let (_, _, body) = call(addr, "HEAD", "/healthz").await;
        assert_eq!(body, "", "HEAD has no body");
    }

    #[tokio::test]
    async fn ui_healthz_is_the_apps_healthz() {
        let (addr, _dir) = front(Some(fixture_dir()), &Community).await;
        let (status, headers, body) = call(addr, "GET", "/ui/healthz?a=1").await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(headers["x-up"], "1");
        assert_eq!(body, "up GET /healthz?a=1");
    }

    #[tokio::test]
    async fn without_a_ui_the_ui_paths_are_forwarded() {
        let (addr, _dir) = front(None, &Community).await;
        let (_, headers, body) = call(addr, "GET", "/ui/").await;
        if cfg!(feature = "embed-ui") {
            assert!(!headers.contains_key("x-up"));
        } else {
            assert_eq!(body, "up GET /ui/");
        }
        // The redirects come with a web UI only (the embedded one counts).
        let (status, headers, body) = call(addr, "GET", "/models").await;
        if cfg!(feature = "embed-ui") {
            assert_eq!(status, StatusCode::PERMANENT_REDIRECT);
        } else {
            assert_eq!(status, StatusCode::OK);
            assert_eq!(headers["x-up"], "1");
            assert_eq!(body, "up GET /models");
            let (_, _, body) = call(addr, "GET", "/ui/models/abc").await;
            assert_eq!(body, "up GET /ui/models/abc");
            let (_, _, body) = call(addr, "GET", "/favicon.ico").await;
            assert_eq!(body, "up GET /favicon.ico");
        }
    }

    #[tokio::test]
    async fn missing_ui_dir_is_an_error() {
        let up = Upstream::new(1);
        let cfg = config(Some(PathBuf::from("/nonexistent/webui")));
        assert!(build_router(&cfg, up, &Community, None).is_err());
        assert!(check_webui(&cfg).is_err());
        assert!(check_webui(&config(Some(fixture_dir()))).is_ok());
    }

    struct WithRoute;
    impl Edition for WithRoute {
        fn name(&self) -> &'static str {
            "test"
        }
        fn routes(&self, _ctx: &EditionContext) -> Router {
            Router::new().route("/api/edition", get(|| async { "edition" }))
        }
    }

    /// An edition whose routes use each part of the context: the verifier (off the async
    /// workers, as `check` blocks on SQLite), the upstream and the data dir.
    struct UsesContext;
    impl Edition for UsesContext {
        fn name(&self) -> &'static str {
            "test"
        }
        fn routes(&self, ctx: &EditionContext) -> Router {
            let verifier = Arc::clone(&ctx.verifier);
            let up = ctx.upstream.clone();
            let data_dir = ctx.data_dir.display().to_string();
            Router::new()
                .route(
                    "/api/edition/whoami",
                    get(
                        move |ConnectInfo(peer): ConnectInfo<SocketAddr>, req: Request| async move {
                            let (parts, _) = req.into_parts();
                            let checked = tokio::task::spawn_blocking(move || {
                                verifier.check(&parts, peer.ip(), Need::Any)
                            })
                            .await
                            .unwrap();
                            match checked {
                                Ok(admin) => format!("{} {}", admin.user, admin.principal),
                                Err(refusal) => format!("refused {}", refusal.status.as_u16()),
                            }
                        },
                    ),
                )
                .route(
                    "/api/edition/app",
                    get(
                        move |ConnectInfo(peer): ConnectInfo<SocketAddr>, req: Request| async move {
                            forward(&up, peer, req).await
                        },
                    ),
                )
                .route(
                    "/api/edition/data-dir",
                    get(move || async move { data_dir }),
                )
        }
    }

    #[tokio::test]
    async fn edition_routes_get_the_context() {
        let up = Upstream::new(upstream().await);
        let (dir, ctx) = edition_context(up.clone());
        let router = build_router(&config(None), up, &UsesContext, Some(&ctx)).unwrap();
        let addr = serve(router).await;

        let (_, _, body) = call_with(
            addr,
            "GET",
            "/api/edition/whoami",
            &[("authorization", "Bearer vwa_t1")],
        )
        .await;
        assert_eq!(body, "admin admin_token:t1");
        let (_, _, body) = call(addr, "GET", "/api/edition/whoami").await;
        assert_eq!(body, "refused 401");

        let (_, headers, body) = call(addr, "GET", "/api/edition/app").await;
        assert_eq!(headers["x-up"], "1");
        assert_eq!(body, "up GET /api/edition/app");

        let (_, _, body) = call(addr, "GET", "/api/edition/data-dir").await;
        assert_eq!(body, dir.path().display().to_string());
    }

    #[tokio::test]
    async fn without_a_context_there_are_no_edition_routes() {
        // run() builds without a context when the verifier would not open: the app still
        // answers everything, the edition's paths included.
        let up = Upstream::new(upstream().await);
        let addr = serve(build_router(&config(None), up, &WithRoute, None).unwrap()).await;
        let (_, _, body) = call(addr, "GET", "/api/edition").await;
        assert_eq!(body, "up GET /api/edition");
    }

    #[tokio::test]
    async fn edition_routes_come_before_the_fallback() {
        let (addr, _dir) = front(Some(fixture_dir()), &WithRoute).await;
        let (_, _, body) = call(addr, "GET", "/api/edition").await;
        assert_eq!(body, "edition");
        let (_, _, body) = call(addr, "GET", "/api/other").await;
        assert_eq!(body, "up GET /api/other");
    }

    #[test]
    fn location_quoting_matches_starlette() {
        // quote(url, safe=":/%#?=@[]!$&'()*+,;") over the latin-1 decoded raw bytes.
        assert_eq!(quote_location("/ui/login/a%20b?x=1"), "/ui/login/a%20b?x=1");
        assert_eq!(
            quote_location("/ui/a b\"<>\\^`{|}~"),
            "/ui/a%20b%22%3C%3E%5C%5E%60%7B%7C%7D~"
        );
        assert_eq!(
            quote_location("/ui/x?a=:/@[]!$&'()*+,;#"),
            "/ui/x?a=:/@[]!$&'()*+,;#"
        );
        // A raw byte 0xC3 0xA9 (UTF-8 é) is two latin-1 chars to Starlette, each re-encoded.
        assert_eq!(quote_location("/ui/é"), "/ui/%C3%83%C2%A9");
    }
}
