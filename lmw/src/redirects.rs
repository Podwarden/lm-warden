//! The v1-bookmark redirects, ported from `app/webui/redirects.py`.
//!
//! The table is the Caddyfile's redir block (`{uri}` = the raw request path plus `?query`);
//! the detail rules turn the old dynamic routes (`/ui/models/<id>`, `/ui/models/<id>/settings`,
//! `/ui/tokens/<id>`) into the search-param pages. `/`, `/healthz` and `/readyz` are never
//! claimed here: they belong to the Python app.

use axum::http::StatusCode;

/// (source, target, status). A bare source matches exactly; a source ending in `/*` matches
/// the segment and everything under it.
pub const REDIRECTS: [(&str, &str, u16); 19] = [
    ("/login", "/ui/login", 308),
    ("/login/*", "/ui{uri}", 308),
    ("/models", "/ui/models", 308),
    ("/models/*", "/ui{uri}", 308),
    ("/settings", "/ui/settings", 308),
    ("/settings/*", "/ui{uri}", 308),
    ("/setup", "/ui/setup", 308),
    ("/setup/*", "/ui{uri}", 308),
    ("/stats", "/ui/stats", 308),
    ("/stats/*", "/ui{uri}", 308),
    ("/tokens", "/ui/tokens", 308),
    ("/tokens/*", "/ui{uri}", 308),
    ("/cache", "/ui/cache", 308),
    ("/cache/*", "/ui{uri}", 308),
    ("/chat", "/ui/chat", 308),
    ("/chat/*", "/ui{uri}", 308),
    ("/favicon.ico", "/ui/icon.svg", 301),
    // The public compliance page (issue #376): the LM Warden OS console's QR code points at
    // <web base>/compliance. 307: a URL shown on a screen keeps no pinned target.
    ("/compliance", "/ui/compliance/", 307),
    ("/compliance/*", "/ui{uri}", 307),
];

/// The redirect for a GET of `raw_path` (undecoded, no query) with `raw_query` (undecoded,
/// without the `?`), if any. The table is checked first, then the detail rules.
pub fn redirect_for(raw_path: &str, raw_query: &str) -> Option<(StatusCode, String)> {
    // Routes match on the decoded path (as Starlette does); `{uri}` keeps the raw one.
    let decoded = percent_decode(raw_path);
    for (source, target, status) in REDIRECTS {
        let hit = match source.strip_suffix("/*") {
            // `/login/*` is Starlette's `/login/{seg:path}`: the slash is required.
            Some(base) => decoded
                .strip_prefix(base)
                .is_some_and(|rest| rest.starts_with('/')),
            None => decoded == source,
        };
        if hit {
            let uri = if raw_query.is_empty() {
                raw_path.to_string()
            } else {
                format!("{raw_path}?{raw_query}")
            };
            let location = target.replace("{uri}", &uri);
            return Some((StatusCode::from_u16(status).ok()?, location));
        }
    }
    detail_redirect(&decoded, raw_query)
}

fn detail_redirect(path: &str, raw_query: &str) -> Option<(StatusCode, String)> {
    let target = if let Some(rest) = path.strip_prefix("/ui/models/") {
        let (id, tail) = split_id(rest)?;
        match tail {
            "" | "/" => format!("/ui/models/detail/?id={}", quote(id)),
            "/settings" | "/settings/" => {
                format!("/ui/models/detail/settings/?id={}", quote(id))
            }
            _ => return None,
        }
    } else {
        let rest = path.strip_prefix("/ui/tokens/")?;
        let (id, tail) = split_id(rest)?;
        match tail {
            "" | "/" => format!("/ui/tokens/detail/?id={}", quote(id)),
            _ => return None,
        }
    };
    // Keep the bookmark's own query after the path id; an `id` in it is dropped.
    let mut out = target;
    for kv in raw_query.split('&') {
        if !kv.is_empty() && kv.split('=').next() != Some("id") {
            out.push('&');
            out.push_str(kv);
        }
    }
    Some((StatusCode::PERMANENT_REDIRECT, out))
}

/// Split `<id><tail>` where the id is one segment matching `(?!detail(?:/|$))[^/.]+`.
fn split_id(rest: &str) -> Option<(&str, &str)> {
    let end = rest.find('/').unwrap_or(rest.len());
    let (id, tail) = rest.split_at(end);
    if id.is_empty() || id.contains('.') || id == "detail" {
        return None;
    }
    Some((id, tail))
}

pub(crate) fn percent_decode(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%' && i + 2 < b.len() {
            if let (Some(h), Some(l)) = (hex(b[i + 1]), hex(b[i + 2])) {
                out.push(h * 16 + l);
                i += 3;
                continue;
            }
        }
        out.push(b[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn hex(c: u8) -> Option<u8> {
    (c as char).to_digit(16).map(|d| d as u8)
}

/// Python's `urllib.parse.quote(s)` (safe `/`): everything but `A-Za-z0-9_.-~/` is escaped.
fn quote(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for &c in s.as_bytes() {
        if c.is_ascii_alphanumeric() || b"_.-~/".contains(&c) {
            out.push(c as char);
        } else {
            out.push_str(&format!("%{c:02X}"));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn loc(path: &str, query: &str) -> Option<(u16, String)> {
        redirect_for(path, query).map(|(s, l)| (s.as_u16(), l))
    }

    #[test]
    fn every_table_row() {
        for (source, dest, status) in REDIRECTS {
            let (path, query) = match source.strip_suffix('*') {
                Some(base) => (format!("{base}child"), "x=1"),
                None => (source.to_string(), ""),
            };
            let uri = if query.is_empty() {
                path.clone()
            } else {
                format!("{path}?{query}")
            };
            assert_eq!(
                loc(&path, query),
                Some((status, dest.replace("{uri}", &uri))),
                "{source}"
            );
        }
    }

    #[test]
    fn table_rule_wins_over_detail() {
        assert_eq!(loc("/models/abc", ""), Some((308, "/ui/models/abc".into())));
    }

    #[test]
    fn ui_detail_rule() {
        assert_eq!(
            loc("/ui/models/abc", ""),
            Some((308, "/ui/models/detail/?id=abc".into()))
        );
        assert_eq!(
            loc("/ui/models/abc/settings/", ""),
            Some((308, "/ui/models/detail/settings/?id=abc".into()))
        );
        assert_eq!(
            loc("/ui/tokens/t1/", ""),
            Some((308, "/ui/tokens/detail/?id=t1".into()))
        );
    }

    #[test]
    fn detail_id_with_dot_falls_through() {
        assert_eq!(loc("/ui/models/index.txt", ""), None);
    }

    #[test]
    fn detail_literal_not_matched() {
        assert_eq!(loc("/ui/models/detail", ""), None);
        assert_eq!(loc("/ui/models/detail/", ""), None);
        assert_eq!(loc("/ui/models/detail/settings", ""), None);
        assert_eq!(loc("/ui/tokens/detail", ""), None);
        // `detailx` is an id.
        assert!(loc("/ui/models/detailx", "").is_some());
    }

    #[test]
    fn encoded_path_kept_raw() {
        assert_eq!(
            loc("/login/a%20b", "x=1"),
            Some((308, "/ui/login/a%20b?x=1".into()))
        );
    }

    #[test]
    fn query_kept_and_old_id_dropped() {
        assert_eq!(
            loc("/ui/tokens/t1", "x=1&id=zz&&range=7d&idx=2"),
            Some((308, "/ui/tokens/detail/?id=t1&x=1&range=7d&idx=2".into()))
        );
    }

    #[test]
    fn id_is_percent_encoded_like_python_quote() {
        assert_eq!(
            loc("/ui/models/a%20b%C3%A9~_-", ""),
            Some((308, "/ui/models/detail/?id=a%20b%C3%A9~_-".into()))
        );
    }

    #[test]
    fn unclaimed_paths() {
        for p in [
            "/",
            "/healthz",
            "/readyz",
            "/ui/",
            "/ui/models",
            "/loginx",
            "/api/models",
        ] {
            assert_eq!(loc(p, ""), None, "{p}");
        }
    }

    #[test]
    fn compliance_page_is_a_temporary_redirect_into_the_ui() {
        // The LM Warden OS QR code points at <web base>/compliance (issue #376).
        assert_eq!(
            loc("/compliance", ""),
            Some((307, "/ui/compliance/".into()))
        );
        assert_eq!(
            loc("/compliance", "x=1"),
            Some((307, "/ui/compliance/".into()))
        );
        assert_eq!(
            loc("/compliance/", ""),
            Some((307, "/ui/compliance/".into()))
        );
        assert_eq!(loc("/compliance-report", ""), None);
        assert_eq!(loc("/ui/compliance/", ""), None);
    }

    #[test]
    fn literal_target_drops_query() {
        assert_eq!(
            loc("/favicon.ico", "a=1"),
            Some((301, "/ui/icon.svg".into()))
        );
    }
}
