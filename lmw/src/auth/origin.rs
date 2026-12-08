//! The origin allow-list, as `app/auth/origin.py` reads it for the CSRF layer
//! (`browser_origin` and `settings_origin_allowed`), with the settings `app/config.py`
//! derives from the environment:
//!
//! * `VW_FRONTEND_ORIGIN`: comma-separated origins, trailing `/` dropped. Unset or blank
//!   means "not configured": the dev origin `http://localhost:3000` is allowed, and so is
//!   the origin the request was addressed to (derived from it).
//! * `VW_TRUST_PROXY_ORIGIN` (1/true/yes/on): derive the request's origin even when origins
//!   are configured, preferring `X-Forwarded-Proto` / `X-Forwarded-Host`.

use axum::http::request::Parts;

use super::header_str;

/// The dev server's origin, allowed when `VW_FRONTEND_ORIGIN` configures none.
const DEV_ORIGIN: &str = "http://localhost:3000";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OriginPolicy {
    pub allowed: Vec<String>,
    pub trust_proxy_origin: bool,
    pub derive_from_request: bool,
}

/// `app/config.py::_TRUTHY`.
pub(crate) fn truthy_env(raw: &str) -> bool {
    matches!(
        raw.trim().to_lowercase().as_str(),
        "1" | "true" | "yes" | "on"
    )
}

impl OriginPolicy {
    /// The policy `load_settings` builds from `env`.
    pub fn from_env(env: &dyn Fn(&str) -> Option<String>) -> OriginPolicy {
        let raw = env("VW_FRONTEND_ORIGIN").unwrap_or_default();
        let configured: Vec<String> = raw
            .split(',')
            .map(|p| p.trim().trim_end_matches('/').to_string())
            .filter(|p| !p.is_empty())
            .collect();
        let derive_from_request = configured.is_empty();
        let allowed = if configured.is_empty() {
            vec![DEV_ORIGIN.to_string()]
        } else {
            configured
        };
        OriginPolicy {
            allowed,
            trust_proxy_origin: truthy_env(&env("VW_TRUST_PROXY_ORIGIN").unwrap_or_default()),
            derive_from_request,
        }
    }

    /// `origin_allowed`: one of the configured origins, or -- when derivation is on -- the
    /// origin this request was addressed to.
    pub fn allows(&self, parts: &Parts, origin: &str) -> bool {
        let got = origin.trim_end_matches('/');
        if self.allowed.iter().any(|a| a.trim_end_matches('/') == got) {
            return true;
        }
        if self.trust_proxy_origin || self.derive_from_request {
            if let Some(derived) = derived_origin(parts) {
                return got == derived;
            }
        }
        false
    }
}

/// The first entry of a forwarded list, stripped.
fn first(value: Option<String>) -> Option<String> {
    value.map(|v| v.split(',').next().unwrap_or("").trim().to_string())
}

/// `_derived_origin`: the forwarded proto (else this listener's scheme, plain HTTP) and the
/// forwarded host (else `Host`).
fn derived_origin(parts: &Parts) -> Option<String> {
    let proto = first(header_str(parts, "x-forwarded-proto"))
        .filter(|p| !p.is_empty())
        .or_else(|| parts.uri.scheme_str().map(str::to_string))
        .unwrap_or_else(|| "http".to_string());
    let host = first(header_str(parts, "x-forwarded-host"))
        .filter(|h| !h.is_empty())
        .or_else(|| header_str(parts, "host"))
        .filter(|h| !h.is_empty())?;
    Some(
        format!("{proto}://{host}")
            .trim_end_matches('/')
            .to_string(),
    )
}

/// `browser_origin`: `Origin` (stripped; blank is `"null"`), else the `scheme://netloc` of
/// `Referer` (`"null"` when it has neither), else None.
pub fn browser_origin(parts: &Parts) -> Option<String> {
    if let Some(origin) = header_str(parts, "origin") {
        let o = origin.trim();
        return Some(if o.is_empty() {
            "null".into()
        } else {
            o.to_string()
        });
    }
    let referer = header_str(parts, "referer").filter(|r| !r.is_empty())?;
    Some(match split_scheme_netloc(&referer) {
        Some((scheme, netloc)) if !scheme.is_empty() && !netloc.is_empty() => {
            format!("{scheme}://{netloc}")
        }
        _ => "null".into(),
    })
}

/// The scheme (lower-cased) and netloc of `url`, as `urllib.parse.urlsplit` finds them.
fn split_scheme_netloc(url: &str) -> Option<(String, String)> {
    // urlsplit strips leading C0 controls and spaces and drops tab/CR/LF anywhere.
    let url: String = url
        .trim_start_matches(|c: char| c <= ' ')
        .chars()
        .filter(|c| !matches!(c, '\t' | '\r' | '\n'))
        .collect();
    let mut scheme = String::new();
    let mut rest = url.as_str();
    if let Some(i) = url.find(':') {
        let cand = &url[..i];
        let mut chars = cand.chars();
        if chars.next().is_some_and(|c| c.is_ascii_alphabetic())
            && chars.all(|c| c.is_ascii_alphanumeric() || matches!(c, '+' | '-' | '.'))
        {
            scheme = cand.to_ascii_lowercase();
            rest = &url[i + 1..];
        }
    }
    let netloc = match rest.strip_prefix("//") {
        Some(after) => after
            .split(['/', '?', '#'])
            .next()
            .unwrap_or("")
            .to_string(),
        None => String::new(),
    };
    Some((scheme, netloc))
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::http::Request;

    fn parts(headers: &[(&str, &str)]) -> Parts {
        let mut b = Request::builder().method("POST").uri("/x");
        for (k, v) in headers {
            b = b.header(*k, *v);
        }
        b.body(()).unwrap().into_parts().0
    }

    fn policy(origins: &str, trust: &str) -> OriginPolicy {
        let (o, t) = (origins.to_string(), trust.to_string());
        OriginPolicy::from_env(&move |k| match k {
            "VW_FRONTEND_ORIGIN" => Some(o.clone()),
            "VW_TRUST_PROXY_ORIGIN" => Some(t.clone()),
            _ => None,
        })
    }

    #[test]
    fn unconfigured_allows_dev_and_the_addressed_origin() {
        let p = policy("", "");
        assert!(p.derive_from_request);
        let req = parts(&[("host", "192.0.2.5:8080")]);
        assert!(p.allows(&req, "http://localhost:3000/"));
        assert!(p.allows(&req, "http://192.0.2.5:8080"));
        assert!(!p.allows(&req, "https://192.0.2.5:8080"));
        assert!(!p.allows(&req, "null"));
        let fwd = parts(&[
            ("host", "10.0.0.2:8080"),
            ("x-forwarded-proto", "https, http"),
            ("x-forwarded-host", "warden.example, other"),
        ]);
        assert!(p.allows(&fwd, "https://warden.example"));
    }

    #[test]
    fn configured_is_exact_unless_the_proxy_is_trusted() {
        let p = policy(" https://warden.example/ ,", "");
        assert_eq!(p.allowed, vec!["https://warden.example".to_string()]);
        let req = parts(&[("host", "192.0.2.5")]);
        assert!(p.allows(&req, "https://warden.example"));
        assert!(!p.allows(&req, "http://localhost:3000"));
        assert!(!p.allows(&req, "http://192.0.2.5"));
        let p = policy("https://warden.example", "yes");
        assert!(p.allows(&req, "http://192.0.2.5"));
    }

    #[test]
    fn browser_origin_prefers_origin_then_referer() {
        assert_eq!(browser_origin(&parts(&[])), None);
        assert_eq!(
            browser_origin(&parts(&[("origin", " ")])).as_deref(),
            Some("null")
        );
        assert_eq!(
            browser_origin(&parts(&[("origin", "https://a.example"), ("referer", "x")])).as_deref(),
            Some("https://a.example")
        );
        assert_eq!(
            browser_origin(&parts(&[("referer", "HTTPS://a.example:8443/p?q#f")])).as_deref(),
            Some("https://a.example:8443")
        );
        assert_eq!(
            browser_origin(&parts(&[("referer", "/relative")])).as_deref(),
            Some("null")
        );
        assert_eq!(
            browser_origin(&parts(&[("referer", "localhost:3000/x")])).as_deref(),
            Some("null")
        );
    }
}
