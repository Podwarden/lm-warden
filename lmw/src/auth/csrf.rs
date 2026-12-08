//! The CSRF layer, as `app/auth/csrf.py::csrf_check` answers a request (with the binding
//! id `ensure_csrf_id` picks).
//!
//! * A safe method (`GET`, `HEAD`, `OPTIONS`) passes.
//! * A request carrying none of the app's cookies (`vw_session`, `vw_refresh`,
//!   `vw_csrf_id`), or whose bearer is a key (`vw_...`) or an admin token (`vwa_...`),
//!   passes: nothing ambient to abuse.
//! * Otherwise the browser's origin (`Origin`, else `Referer`), when it names one, must be
//!   allowed (`origin.rs`): else 403 "origin mismatch".
//! * Then, except on the token-exempt paths, `X-CSRF-Token` must be the hex
//!   HMAC-SHA256 (keyed with `VW_COOKIE_SECRET`) of the binding id -- the `vw_session`
//!   cookie, else the `vw_csrf_id` cookie: else 403 "csrf token invalid".
//!
//! Not mirrored: Python also takes the token from a `_csrf` field of a small url-encoded
//! form body. The verifier sees only the request head, so such a form post is refused
//! here (stricter; no JSON route posts a form).

use axum::http::request::Parts;
use hmac::{Hmac, Mac};
use sha2::Sha256;
use subtle::ConstantTimeEq;

use super::origin::{browser_origin, OriginPolicy};
use super::{bearer_token, header_str, ADMIN_TOKEN_PREFIX, INFERENCE_TOKEN_PREFIX};

pub const SESSION_COOKIE: &str = "vw_session";
pub const CSRF_COOKIE: &str = "vw_csrf_id";
/// Every cookie the app sets that a request can ride on.
pub const APP_COOKIES: [&str; 3] = [SESSION_COOKIE, "vw_refresh", CSRF_COOKIE];
const SAFE_METHODS: [&str; 3] = ["GET", "HEAD", "OPTIONS"];
/// Paths that keep the origin check but skip the token check.
const TOKEN_EXEMPT_PREFIXES: [&str; 3] = ["/api/auth/", "/api/setup/", "/api/me/"];
const TOKEN_EXEMPT_PATHS: [&str; 2] = ["/api/forest/login", "/api/forest/logout"];

pub const ORIGIN_REFUSED: &str = "origin mismatch";
pub const TOKEN_REFUSED: &str = "csrf token invalid";

/// `generate_csrf_token`: hex HMAC-SHA256 of the binding id.
pub fn csrf_token(binding_id: &str, secret: &str) -> String {
    let mut mac = Hmac::<Sha256>::new_from_slice(secret.as_bytes()).expect("any key length");
    mac.update(binding_id.as_bytes());
    super::hex(&mac.finalize().into_bytes())
}

/// Starlette's `request.cookies`: the first `Cookie` header, split on `;`, each part on its
/// first `=` (none: a nameless value), both stripped, the value unquoted; a later
/// duplicate wins.
pub fn cookies(parts: &Parts) -> Vec<(String, String)> {
    let Some(raw) = header_str(parts, "cookie") else {
        return Vec::new();
    };
    let mut out: Vec<(String, String)> = Vec::new();
    for chunk in raw.split(';') {
        let (k, v) = chunk.split_once('=').unwrap_or(("", chunk));
        let (k, v) = (k.trim(), v.trim());
        if k.is_empty() && v.is_empty() {
            continue;
        }
        let v = unquote(v);
        if let Some(slot) = out.iter_mut().find(|(name, _)| name == k) {
            slot.1 = v;
        } else {
            out.push((k.to_string(), v));
        }
    }
    out
}

fn cookie<'a>(jar: &'a [(String, String)], name: &str) -> Option<&'a str> {
    jar.iter().find(|(k, _)| k == name).map(|(_, v)| v.as_str())
}

/// `http.cookies._unquote`: a double-quoted value loses its quotes, `\ooo` octal escapes
/// and `\c` escapes are resolved.
fn unquote(v: &str) -> String {
    let b: Vec<char> = v.chars().collect();
    if b.len() < 2 || b[0] != '"' || b[b.len() - 1] != '"' {
        return v.to_string();
    }
    let inner = &b[1..b.len() - 1];
    let mut out = String::new();
    let mut i = 0;
    while i < inner.len() {
        if inner[i] == '\\' && i + 1 < inner.len() {
            let oct = |c: char| c.is_digit(8);
            if i + 3 < inner.len()
                && ('0'..='3').contains(&inner[i + 1])
                && oct(inner[i + 2])
                && oct(inner[i + 3])
            {
                let n = inner[i + 1..i + 4]
                    .iter()
                    .fold(0u32, |a, c| a * 8 + c.to_digit(8).unwrap_or(0));
                out.push(char::from_u32(n).unwrap_or('\u{fffd}'));
                i += 4;
            } else {
                out.push(inner[i + 1]);
                i += 2;
            }
        } else {
            out.push(inner[i]);
            i += 1;
        }
    }
    out
}

/// Percent-decoded path, as the ASGI scope's `path` (what `request.url.path` reads).
fn decoded_path(raw: &str) -> String {
    let b = raw.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%' && i + 2 < b.len() {
            if let (Some(h), Some(l)) = (
                (b[i + 1] as char).to_digit(16),
                (b[i + 2] as char).to_digit(16),
            ) {
                out.push((h * 16 + l) as u8);
                i += 3;
                continue;
            }
        }
        out.push(b[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn key_bearer(parts: &Parts) -> bool {
    bearer_token(parts)
        .is_some_and(|t| t.starts_with(ADMIN_TOKEN_PREFIX) || t.starts_with(INFERENCE_TOKEN_PREFIX))
}

/// `csrf_check`'s answer: None lets the request on, else the 403 detail.
pub fn refusal(parts: &Parts, cookie_secret: &str, origins: &OriginPolicy) -> Option<&'static str> {
    if SAFE_METHODS.contains(&parts.method.as_str()) {
        return None;
    }
    let jar = cookies(parts);
    if !APP_COOKIES.iter().any(|n| cookie(&jar, n).is_some()) || key_bearer(parts) {
        return None;
    }
    if let Some(origin) = browser_origin(parts) {
        if !origins.allows(parts, &origin) {
            return Some(ORIGIN_REFUSED);
        }
    }
    let path = decoded_path(parts.uri.path());
    if TOKEN_EXEMPT_PATHS.contains(&path.as_str())
        || TOKEN_EXEMPT_PREFIXES.iter().any(|p| path.starts_with(p))
    {
        return None;
    }
    let token = header_str(parts, "x-csrf-token").filter(|t| !t.is_empty());
    let binding = cookie(&jar, SESSION_COOKIE)
        .filter(|v| !v.is_empty())
        .or_else(|| cookie(&jar, CSRF_COOKIE).filter(|v| !v.is_empty()));
    let (Some(token), Some(binding)) = (token, binding) else {
        return Some(TOKEN_REFUSED);
    };
    let expected = csrf_token(binding, cookie_secret);
    if bool::from(token.as_bytes().ct_eq(expected.as_bytes())) {
        None
    } else {
        Some(TOKEN_REFUSED)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::http::Request;

    const SECRET: &str = "cookie-secret-cookie-secret-cookie-secret";

    fn parts(method: &str, path: &str, headers: &[(&str, &str)]) -> Parts {
        let mut b = Request::builder().method(method).uri(path);
        for (k, v) in headers {
            b = b.header(*k, *v);
        }
        b.body(()).unwrap().into_parts().0
    }

    fn policy() -> OriginPolicy {
        OriginPolicy::from_env(&|_| None)
    }

    #[test]
    fn token_matches_python() {
        // hmac.new(b"cookie-secret-cookie-secret-cookie-secret", b"abc", sha256).hexdigest()
        assert_eq!(
            csrf_token("abc", SECRET),
            "d441946d52636cfe5b73fd8faa84acd4c71272f9ece538f077fb4887a7d9820f"
        );
    }

    #[test]
    fn cookie_parsing_follows_starlette() {
        let p = parts(
            "POST",
            "/x",
            &[("cookie", "a=1; b = \"x\\073y\" ;noname; a=2; c=\"q\\\"\"")],
        );
        let jar = cookies(&p);
        assert_eq!(cookie(&jar, "a"), Some("2"));
        assert_eq!(cookie(&jar, "b"), Some("x;y"));
        assert_eq!(cookie(&jar, ""), Some("noname"));
        assert_eq!(cookie(&jar, "c"), Some("q\""));
    }

    #[test]
    fn the_layer_in_order() {
        let tok = csrf_token("abc", SECRET);
        let pol = policy();
        let r = |m: &str, path: &str, h: &[(&str, &str)]| refusal(&parts(m, path, h), SECRET, &pol);
        assert_eq!(r("GET", "/x", &[("cookie", "vw_csrf_id=abc")]), None);
        assert_eq!(r("POST", "/x", &[]), None);
        assert_eq!(r("POST", "/x", &[("cookie", "other=1")]), None);
        assert_eq!(
            r("POST", "/x", &[("cookie", "vw_csrf_id=abc")]),
            Some(TOKEN_REFUSED)
        );
        assert_eq!(
            r(
                "POST",
                "/x",
                &[("cookie", "vw_csrf_id=abc"), ("x-csrf-token", &tok)]
            ),
            None
        );
        assert_eq!(
            r(
                "POST",
                "/x",
                &[
                    ("cookie", "vw_csrf_id=abc"),
                    ("authorization", "Bearer vwa_x")
                ]
            ),
            None
        );
        assert_eq!(
            r(
                "POST",
                "/x",
                &[
                    ("cookie", "vw_csrf_id=abc"),
                    ("authorization", "bearer  vw_x ")
                ]
            ),
            None
        );
        assert_eq!(
            r(
                "POST",
                "/x",
                &[
                    ("cookie", "vw_csrf_id=abc"),
                    ("origin", "https://attacker.example")
                ]
            ),
            Some(ORIGIN_REFUSED)
        );
        // Exempt paths keep the origin check only.
        assert_eq!(
            r("POST", "/api/auth/x", &[("cookie", "vw_csrf_id=abc")]),
            None
        );
        assert_eq!(
            r("POST", "/api/%61uth/x", &[("cookie", "vw_csrf_id=abc")]),
            None
        );
        assert_eq!(
            r("POST", "/api/forest/login", &[("cookie", "vw_refresh=1")]),
            None
        );
        assert_eq!(
            r(
                "POST",
                "/api/auth/x",
                &[
                    ("cookie", "vw_csrf_id=abc"),
                    ("referer", "https://attacker.example/")
                ]
            ),
            Some(ORIGIN_REFUSED)
        );
        // An empty cookie is present, but binds nothing.
        assert_eq!(
            r(
                "POST",
                "/x",
                &[
                    ("cookie", "vw_session="),
                    ("x-csrf-token", &csrf_token("", SECRET))
                ]
            ),
            Some(TOKEN_REFUSED)
        );
    }
}
