//! Serve the web UI static export at `/ui`, ported from `app/webui/mount.py`.
//!
//! The export (Next.js `output: 'export'`, `trailingSlash: true`) is served from a directory
//! on disk (`WebUi::Dir`) or, with the `embed-ui` cargo feature, from a copy compiled into
//! the binary (`WebUi::Embedded`, taken from the directory named by the build-time env
//! `LMW_WEBUI_DIR`). Either way a directory request serves its `index.html` (Starlette's
//! `html=True`), and every response carries the UI's own security headers, set only when
//! absent. No compression layer: it would buffer `text/event-stream` (issue #52).

use std::io;
use std::path::PathBuf;

use axum::body::Body;
use axum::extract::{OriginalUri, Request};
use axum::http::{header, HeaderMap, HeaderName, HeaderValue, StatusCode};
use axum::middleware::{from_fn, Next};
use axum::response::Response;
use axum::Router;
use tower_http::services::ServeDir;

/// The UI's fixed security headers (frontend/src/lib/security-headers.ts, via mount.py):
/// the CSP here beats the api's `default-src 'none'; sandbox` default.
pub const UI_HEADERS: [(&str, &str); 5] = [
    ("X-Content-Type-Options", "nosniff"),
    ("Referrer-Policy", "strict-origin-when-cross-origin"),
    ("X-Frame-Options", "DENY"),
    (
        "Permissions-Policy",
        "accelerometer=(), camera=(), geolocation=(), gyroscope=(), magnetometer=(), \
         microphone=(), payment=(), usb=(), browsing-topics=()",
    ),
    (
        "Content-Security-Policy",
        "frame-ancestors 'none'; base-uri 'self'; object-src 'none'",
    ),
];

/// `Cache-Control` on the export's content-hashed build assets (`/ui/_next/static/*`), the
/// value the UI's Next.js server sent for them. Pages carry none and revalidate.
pub const IMMUTABLE: &str = "public, max-age=31536000, immutable";

/// `Strict-Transport-Security`, sent only to a browser that came over HTTPS.
pub const HSTS: &str = "max-age=31536000";

/// True when the request's `X-Forwarded-Proto` says the browser came over HTTPS: the
/// client-most entry of a possibly comma-joined chain is exactly `https`, the rule the UI's
/// Next.js server applied (frontend/src/lib/security-headers.ts, `https(?:\s*,.*)?`, anchored
/// and case-sensitive). Several header lines count as one comma-joined value.
pub(crate) fn forwarded_https(headers: &HeaderMap) -> bool {
    let mut lines = headers.get_all("x-forwarded-proto").iter();
    let Some(first) = lines.next() else {
        return false;
    };
    let Some(rest) = first.as_bytes().strip_prefix(b"https") else {
        return false;
    };
    // Only the first line decides; once joined, a later line follows a comma.
    let more_lines = lines.next().is_some();
    let after_space = rest.trim_ascii_start();
    rest.is_empty() || after_space.first() == Some(&b',') || (after_space.is_empty() && more_lines)
}

/// Sets `Strict-Transport-Security` on `resp` when `https` and the response has none.
pub(crate) fn add_hsts(resp: &mut Response, https: bool) {
    if https
        && !resp
            .headers()
            .contains_key(header::STRICT_TRANSPORT_SECURITY)
    {
        resp.headers_mut().insert(
            header::STRICT_TRANSPORT_SECURITY,
            HeaderValue::from_static(HSTS),
        );
    }
}

/// Export files with no extension, which a MIME lookup cannot type: Next writes the
/// apple-icon metadata image under its route name, and with nosniff text/plain is unusable.
const EXTENSIONLESS_TYPES: [(&str, &str); 1] = [("apple-icon", "image/png")];

/// Types the MIME lookup gets wrong: mime_guess says `application/font-woff` for `.woff`,
/// the pre-RFC 8081 name. Web fonts are `font/woff` and `font/woff2`.
const EXTENSION_TYPES: [(&str, &str); 2] = [(".woff", "font/woff"), (".woff2", "font/woff2")];

/// The type a served file must carry whatever the lookup said, by its name.
fn fixed_type(name: &str) -> Option<&'static str> {
    EXTENSIONLESS_TYPES
        .iter()
        .find(|(n, _)| *n == name)
        .or_else(|| EXTENSION_TYPES.iter().find(|(ext, _)| name.ends_with(ext)))
        .map(|(_, media)| *media)
}

pub enum WebUi {
    /// A directory holding the export (`index.html` at its root).
    Dir(PathBuf),
    /// The export compiled into the binary (feature `embed-ui`).
    #[cfg(feature = "embed-ui")]
    Embedded,
}

#[cfg(feature = "embed-ui")]
static EMBEDDED: include_dir::Dir<'static> = include_dir::include_dir!("$LMW_WEBUI_DIR");

/// The router for everything under `/ui`. Refuses a missing export directory or one without
/// an `index.html`, like `mount_webui`, rather than answering a bare 404 later.
pub fn webui_router(ui: WebUi) -> Result<Router, io::Error> {
    let inner = match ui {
        WebUi::Dir(dir) => {
            if !dir.is_dir() {
                return Err(io::Error::new(
                    io::ErrorKind::NotFound,
                    format!("webui export directory does not exist: {}", dir.display()),
                ));
            }
            if !dir.join("index.html").is_file() {
                return Err(io::Error::new(
                    io::ErrorKind::NotFound,
                    format!("webui export has no index.html: {}", dir.display()),
                ));
            }
            let missing = {
                let dir = dir.clone();
                Router::new().fallback(move || not_found(dir.clone()))
            };
            Router::new().fallback_service(ServeDir::new(dir).not_found_service(missing))
        }
        #[cfg(feature = "embed-ui")]
        WebUi::Embedded => {
            if EMBEDDED.get_file("index.html").is_none() {
                return Err(io::Error::new(
                    io::ErrorKind::NotFound,
                    "embedded webui export has no index.html",
                ));
            }
            Router::new().fallback(embedded)
        }
    };
    Ok(Router::new().nest_service("/ui", inner.layer(from_fn(ui_layer))))
}

/// Starlette's 404 for the export: its `404.html` when it has one, else plain `Not Found`.
async fn not_found(dir: PathBuf) -> Response {
    match std::fs::read(dir.join("404.html")).ok() {
        Some(page) => response(
            StatusCode::NOT_FOUND,
            "text/html; charset=utf-8",
            Body::from(page),
        ),
        None => response(
            StatusCode::NOT_FOUND,
            "text/plain; charset=utf-8",
            Body::from("Not Found"),
        ),
    }
}

fn response(status: StatusCode, content_type: &'static str, body: Body) -> Response {
    let mut r = Response::new(body);
    *r.status_mut() = status;
    r.headers_mut()
        .insert(header::CONTENT_TYPE, HeaderValue::from_static(content_type));
    r
}

/// Runs inside the `/ui` nest: `/ui` itself, the directory redirect's real `Location`, the
/// extensionless and web-font types, the build assets' `Cache-Control`, the text charset and the UI
/// headers.
async fn ui_layer(req: Request, next: Next) -> Response {
    let https = forwarded_https(req.headers());
    let orig = req
        .extensions()
        .get::<OriginalUri>()
        .map(|o| o.0.clone())
        .unwrap_or_else(|| req.uri().clone());
    let slash_url = match orig.query() {
        Some(q) => format!("{}/?{q}", orig.path()),
        None => format!("{}/", orig.path()),
    };
    let last = orig.path().rsplit('/').next().unwrap_or("").to_string();
    let immutable = orig.path().starts_with("/ui/_next/static/");

    // Starlette redirects a mount's bare prefix to the slash form.
    let mut resp = if orig.path() == "/ui" {
        redirect(&slash_url)
    } else {
        next.run(req).await
    };

    // The inner service sees the path with `/ui` stripped, so its directory redirect points
    // at `/models/`; the client needs `/ui/models/`.
    if resp.status().is_redirection() && resp.headers().contains_key(header::LOCATION) {
        resp = redirect(&slash_url);
    }
    if resp.status().is_success() {
        if let Some(media) = fixed_type(&last) {
            resp.headers_mut()
                .insert(header::CONTENT_TYPE, HeaderValue::from_static(media));
        }
    }
    // Next.js names these files by content hash, so a browser may keep them for good.
    if immutable
        && (resp.status().is_success() || resp.status() == StatusCode::NOT_MODIFIED)
        && !resp.headers().contains_key(header::CACHE_CONTROL)
    {
        resp.headers_mut()
            .insert(header::CACHE_CONTROL, HeaderValue::from_static(IMMUTABLE));
    }
    add_text_charset(&mut resp);
    add_hsts(&mut resp, https);
    set_ui_headers(resp)
}

fn redirect(location: &str) -> Response {
    let mut r = Response::new(Body::empty());
    *r.status_mut() = StatusCode::TEMPORARY_REDIRECT;
    if let Ok(v) = HeaderValue::from_str(location) {
        r.headers_mut().insert(header::LOCATION, v);
    }
    r
}

/// Starlette types text files `text/...; charset=utf-8`.
fn add_text_charset(resp: &mut Response) {
    let Some(ct) = resp
        .headers()
        .get(header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
    else {
        return;
    };
    if ct.starts_with("text/") && !ct.contains("charset") {
        if let Ok(v) = HeaderValue::from_str(&format!("{ct}; charset=utf-8")) {
            resp.headers_mut().insert(header::CONTENT_TYPE, v);
        }
    }
}

/// Set the UI headers on a response, each only when the response has not set it already.
fn set_ui_headers(mut resp: Response) -> Response {
    for (name, value) in UI_HEADERS {
        let name = HeaderName::from_bytes(name.to_ascii_lowercase().as_bytes())
            .expect("static header name");
        if !resp.headers().contains_key(&name) {
            resp.headers_mut()
                .insert(name, HeaderValue::from_static(value));
        }
    }
    resp
}

#[cfg(feature = "embed-ui")]
async fn embedded(method: axum::http::Method, uri: axum::http::Uri) -> Response {
    use axum::http::Method;

    if method != Method::GET && method != Method::HEAD {
        let mut r = response(
            StatusCode::METHOD_NOT_ALLOWED,
            "text/plain; charset=utf-8",
            Body::from("Method Not Allowed"),
        );
        r.headers_mut()
            .insert(header::ALLOW, HeaderValue::from_static("GET, HEAD"));
        return r;
    }
    let raw = uri.path();
    let decoded = crate::redirects::percent_decode(raw);
    let segments: Vec<&str> = decoded.split('/').filter(|s| !s.is_empty()).collect();
    if segments
        .iter()
        .any(|s| *s == ".." || *s == "." || s.contains(['\\', '\0']))
    {
        return embedded_404();
    }
    let rel = segments.join("/");
    let trailing = decoded.ends_with('/') || rel.is_empty();

    let file = if trailing {
        let index = if rel.is_empty() {
            "index.html".to_string()
        } else {
            format!("{rel}/index.html")
        };
        EMBEDDED.get_file(index)
    } else if let Some(f) = EMBEDDED.get_file(&rel) {
        Some(f)
    } else if EMBEDDED.get_dir(&rel).is_some() {
        // A directory without its trailing slash: the layer fixes the Location.
        return redirect("/");
    } else {
        None
    };
    let Some(file) = file else {
        return embedded_404();
    };
    let media = mime_guess::from_path(file.path())
        .first_raw()
        .unwrap_or("application/octet-stream");
    let contents = file.contents();
    let mut r = Response::new(if method == Method::HEAD {
        Body::empty()
    } else {
        Body::from(contents)
    });
    r.headers_mut()
        .insert(header::CONTENT_TYPE, HeaderValue::from_str(media).unwrap());
    r.headers_mut()
        .insert(header::CONTENT_LENGTH, HeaderValue::from(contents.len()));
    r
}

#[cfg(feature = "embed-ui")]
fn embedded_404() -> Response {
    match EMBEDDED.get_file("404.html") {
        Some(page) => response(
            StatusCode::NOT_FOUND,
            "text/html; charset=utf-8",
            Body::from(page.contents()),
        ),
        None => response(
            StatusCode::NOT_FOUND,
            "text/plain; charset=utf-8",
            Body::from("Not Found"),
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::body::{to_bytes, Body};
    use axum::http::{Method, Request};
    use std::fs;
    use tower::ServiceExt;

    fn export() -> tempfile::TempDir {
        let d = tempfile::tempdir().unwrap();
        let p = d.path();
        fs::write(p.join("index.html"), "<html>root</html>").unwrap();
        fs::create_dir_all(p.join("models/detail")).unwrap();
        fs::write(p.join("models/index.html"), "models page").unwrap();
        fs::write(p.join("models/index.txt"), "models-rsc-payload\n").unwrap();
        fs::write(p.join("apple-icon"), b"\x89PNG").unwrap();
        fs::write(p.join("icon.svg"), "<svg/>").unwrap();
        d
    }

    async fn get(app: &axum::Router, method: Method, uri: &str) -> axum::response::Response {
        app.clone()
            .oneshot(
                Request::builder()
                    .method(method)
                    .uri(uri)
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap()
    }

    async fn text(r: axum::response::Response) -> String {
        String::from_utf8(to_bytes(r.into_body(), usize::MAX).await.unwrap().to_vec()).unwrap()
    }

    fn dir_router(d: &tempfile::TempDir) -> axum::Router {
        webui_router(WebUi::Dir(d.path().to_path_buf())).unwrap()
    }

    #[tokio::test]
    async fn serves_index_for_directory() {
        let d = export();
        let app = dir_router(&d);
        let r = get(&app, Method::GET, "/ui/").await;
        assert_eq!(r.status(), 200);
        assert!(r.headers()["content-type"]
            .to_str()
            .unwrap()
            .starts_with("text/html"));
        assert_eq!(text(r).await, "<html>root</html>");
        let r = get(&app, Method::GET, "/ui/models/").await;
        assert_eq!(text(r).await, "models page");
        let r = get(&app, Method::GET, "/ui/models/index.txt").await;
        assert_eq!(text(r).await.trim(), "models-rsc-payload");
    }

    #[tokio::test]
    async fn directory_without_slash_redirects_under_ui() {
        let d = export();
        let app = dir_router(&d);
        let r = get(&app, Method::GET, "/ui/models?x=1").await;
        assert_eq!(r.status(), 307);
        assert_eq!(r.headers()["location"], "/ui/models/?x=1");
        let r = get(&app, Method::GET, "/ui").await;
        assert_eq!(r.status(), 307);
        assert_eq!(r.headers()["location"], "/ui/");
    }

    #[tokio::test]
    async fn sets_ui_headers_on_every_response() {
        let d = export();
        let app = dir_router(&d);
        for uri in ["/ui/", "/ui/icon.svg", "/ui/nope", "/ui/models"] {
            let r = get(&app, Method::GET, uri).await;
            for (name, value) in UI_HEADERS {
                assert_eq!(r.headers()[name], value, "{name} on {uri}");
            }
        }
        let r = get(&app, Method::HEAD, "/ui/").await;
        assert_eq!(r.status(), 200);
        assert_eq!(r.headers()["x-frame-options"], "DENY");
        assert_eq!(text(r).await, "");
    }

    #[tokio::test]
    async fn header_already_set_is_kept() {
        let mut resp = axum::response::Response::new(Body::empty());
        resp.headers_mut()
            .insert("x-frame-options", "SAMEORIGIN".parse().unwrap());
        let resp = set_ui_headers(resp);
        assert_eq!(resp.headers()["x-frame-options"], "SAMEORIGIN");
        assert_eq!(resp.headers()["x-content-type-options"], "nosniff");
    }

    async fn get_with_proto(
        app: &axum::Router,
        uri: &str,
        proto: &str,
    ) -> axum::response::Response {
        app.clone()
            .oneshot(
                Request::builder()
                    .uri(uri)
                    .header("x-forwarded-proto", proto)
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap()
    }

    #[tokio::test]
    async fn hsts_only_when_forwarded_proto_is_https() {
        let d = export();
        let app = dir_router(&d);
        for uri in ["/ui/", "/ui/missing", "/ui/models"] {
            let r = get(&app, Method::GET, uri).await;
            assert!(
                !r.headers().contains_key("strict-transport-security"),
                "{uri}"
            );
            for proto in ["https", "https, http", "https ,http"] {
                let r = get_with_proto(&app, uri, proto).await;
                assert_eq!(
                    r.headers()["strict-transport-security"],
                    HSTS,
                    "{uri} {proto}"
                );
            }
            for proto in ["http", "http, https", "HTTPS", "httpsx", " https"] {
                let r = get_with_proto(&app, uri, proto).await;
                assert!(
                    !r.headers().contains_key("strict-transport-security"),
                    "{uri} {proto}"
                );
            }
        }
    }

    #[tokio::test]
    async fn next_static_assets_are_cached_for_a_year() {
        let d = export();
        fs::create_dir_all(d.path().join("_next/static/chunks")).unwrap();
        fs::write(d.path().join("_next/static/chunks/app.js"), "app").unwrap();
        let app = dir_router(&d);
        for method in [Method::GET, Method::HEAD] {
            let r = get(&app, method, "/ui/_next/static/chunks/app.js").await;
            assert_eq!(r.status(), 200);
            assert_eq!(r.headers()["cache-control"], IMMUTABLE);
        }
        // Pages and other files revalidate (ServeDir's Last-Modified), and a missing asset
        // is not cached.
        for uri in [
            "/ui/",
            "/ui/models/index.txt",
            "/ui/icon.svg",
            "/ui/_next/static/chunks/nope.js",
        ] {
            let r = get(&app, Method::GET, uri).await;
            assert!(!r.headers().contains_key("cache-control"), "{uri}");
        }
        let r = get(&app, Method::GET, "/ui/").await;
        assert!(r.headers().contains_key("last-modified"));
    }

    #[tokio::test]
    async fn apple_icon_is_png() {
        let d = export();
        let r = get(&dir_router(&d), Method::GET, "/ui/apple-icon").await;
        assert_eq!(r.status(), 200);
        assert_eq!(r.headers()["content-type"], "image/png");
    }

    #[tokio::test]
    async fn web_fonts_carry_their_registered_types() {
        let d = export();
        fs::create_dir_all(d.path().join("_next/static/media")).unwrap();
        fs::write(d.path().join("_next/static/media/a.woff"), b"wOFF").unwrap();
        fs::write(d.path().join("_next/static/media/b.woff2"), b"wOF2").unwrap();
        let app = dir_router(&d);
        for (uri, media) in [
            ("/ui/_next/static/media/a.woff", "font/woff"),
            ("/ui/_next/static/media/b.woff2", "font/woff2"),
        ] {
            for method in [Method::GET, Method::HEAD] {
                let r = get(&app, method, uri).await;
                assert_eq!(r.status(), 200, "{uri}");
                assert_eq!(r.headers()["content-type"], media, "{uri}");
            }
        }
    }

    #[tokio::test]
    async fn missing_file_is_404() {
        let d = export();
        let r = get(&dir_router(&d), Method::GET, "/ui/nope").await;
        assert_eq!(r.status(), 404);
        assert_eq!(text(r).await, "Not Found");
    }

    #[test]
    fn missing_index_html_is_refused() {
        let d = tempfile::tempdir().unwrap();
        assert!(webui_router(WebUi::Dir(d.path().to_path_buf())).is_err());
        assert!(webui_router(WebUi::Dir(d.path().join("absent"))).is_err());
    }

    #[cfg(feature = "embed-ui")]
    #[tokio::test]
    async fn embedded_serves_the_contract_fixture() {
        let app = webui_router(WebUi::Embedded).unwrap();
        let r = get(&app, Method::GET, "/ui/").await;
        assert_eq!(r.status(), 200);
        assert!(r.headers()["content-type"]
            .to_str()
            .unwrap()
            .starts_with("text/html"));
        assert_eq!(r.headers()["content-security-policy"], UI_HEADERS[4].1);
        let r = get(&app, Method::GET, "/ui/models/index.txt").await;
        assert_eq!(text(r).await.trim(), "models-rsc-payload");
        let r = get(&app, Method::GET, "/ui/models/detail/").await;
        assert!(text(r).await.contains("model detail"));
        let r = get(&app, Method::GET, "/ui/apple-icon").await;
        assert_eq!(r.headers()["content-type"], "image/png");
        let r = get(&app, Method::GET, "/ui/_next/static/chunks/app.js").await;
        assert_eq!(r.status(), 200);
        assert_eq!(r.headers()["cache-control"], IMMUTABLE);
        let r = get(&app, Method::GET, "/ui/models/index.txt").await;
        assert!(!r.headers().contains_key("cache-control"));
        let r = get(&app, Method::GET, "/ui/models").await;
        assert_eq!(
            (
                r.status().as_u16(),
                r.headers()["location"].to_str().unwrap()
            ),
            (307, "/ui/models/")
        );
        let r = get(&app, Method::GET, "/ui/nope").await;
        assert_eq!(r.status(), 404);
        let r = get(&app, Method::HEAD, "/ui/").await;
        assert_eq!(r.status(), 200);
        assert_eq!(text(r).await, "");
        let r = get(&app, Method::GET, "/ui/../Cargo.toml").await;
        assert_eq!(r.status(), 404);
    }
}
