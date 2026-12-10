//! Which proxy, if any, the Docker daemon connection goes through: `requests`' proxy
//! environment (`trust_env`), as docker-py 7.1.0 talks to a TCP daemon through a `requests`
//! session (requests 2.32.3, urllib3 2.x, CPython 3.12 on Linux).
//!
//! - **Variables** (`urllib.request.getproxies_environment`, shared with `load::proxy`).
//!   For `http://host:port` the proxy is `http`, else `all`; for `https://…` it is `https`,
//!   else `all` (`select_proxy`; the keys `<scheme>://<host>` and `all://<host>` are looked
//!   up first, as requests does). Nothing else (`ftp_proxy`) is consulted.
//! - **Bypass** (`should_bypass_proxies`): `no_proxy` else `NO_PROXY` (exact names, an empty
//!   lowercase one falls through), entries split on `,` once all spaces are removed; an
//!   IPv4 daemon (`inet_aton` accepts it) is bypassed by an equal entry or a CIDR holding
//!   it; any other host by a plain suffix of `host` or `host:port`. Then urllib's
//!   `proxy_bypass_environment` over the `no` of `getproxies_environment`: `*`, or an entry
//!   (stripped, leading dots removed, lowercased) equal to the host or a `.`-suffix of it.
//! - **Proxy URL** (`prepend_scheme_if_needed`, urllib3 `parse_url`, `ProxyManager`): a value
//!   with no scheme gets `http://`; `p:3128` reads as scheme `p` with no host and fails
//!   (`InvalidProxyURL`), as does a missing host; `socks…` fails for want of PySocks; any
//!   scheme but `http`/`https` is `ProxySchemeUnknown`. `Proxy-Authorization: Basic` only
//!   with a username *and* a `:` password in the URL (`get_auth_from_url` yields nothing
//!   for a missing password), both percent-decoded and latin-1 encoded.
//!
//! Error texts never carry the proxy URL (it may hold credentials); urllib3 puts the whole
//! URL in one of its own, which is the only deviation.

use std::collections::HashMap;
use std::net::Ipv6Addr;

use crate::engine::load::proxy::{base64, getproxies_environment, py_strip, unquote};

/// The proxy a daemon connection goes through.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DaemonProxy {
    /// `https://` proxy: the connection to it is TLS.
    pub https: bool,
    /// Unbracketed, lowercased.
    pub host: String,
    /// The URL's port, else 80 (`http`) or 443 (`https`).
    pub port: u16,
    /// `Basic …` for `Proxy-Authorization`.
    pub authorization: Option<String>,
}

const MISSING_HOST: &str = "Please check proxy URL. It is malformed and could be missing the host.";

/// `os.environ.get(name)`: the last pair of that name.
fn get<'a>(env: &'a [(String, String)], name: &str) -> Option<&'a str> {
    env.iter()
        .rev()
        .find(|(k, _)| k == name)
        .map(|(_, v)| v.as_str())
}

/// `socket.inet_aton` (glibc): 1 to 4 numbers (decimal, `0x` hex, `0` octal) joined by
/// dots, the last one filling the remaining bytes; whitespace ends the address.
fn inet_aton(s: &str) -> Option<u32> {
    let mut parts: Vec<u32> = Vec::new();
    let mut rest = s;
    loop {
        let end = rest
            .find(|c: char| !c.is_ascii_alphanumeric())
            .unwrap_or(rest.len());
        let (num, tail) = rest.split_at(end);
        let (digits, radix) = match num.strip_prefix("0x").or_else(|| num.strip_prefix("0X")) {
            Some(h) => (h, 16),
            None if num.len() > 1 && num.starts_with('0') => (&num[1..], 8),
            None => (num, 10),
        };
        // "0x" alone is a valid zero in glibc; an empty decimal part is not.
        let value = if digits.is_empty() && radix == 16 {
            0
        } else if digits.is_empty() {
            return None;
        } else {
            u32::from_str_radix(digits, radix).ok()?
        };
        parts.push(value);
        if let Some(t) = tail.strip_prefix('.') {
            if parts.len() == 4 {
                return None;
            }
            rest = t;
            continue;
        }
        match tail.chars().next() {
            None => break,
            Some(c) if c.is_ascii_whitespace() => break,
            Some(_) => return None,
        }
    }
    let (last, init) = parts.split_last()?;
    if init.iter().any(|p| *p > 255) {
        return None;
    }
    let room = 8 * (4 - init.len() as u32);
    if room < 32 && u64::from(*last) >= 1u64 << room {
        return None;
    }
    let mut addr = *last;
    for (i, p) in init.iter().enumerate() {
        addr |= p << (24 - 8 * i as u32);
    }
    Some(addr)
}

/// `is_valid_cidr` and `address_in_network`: `Some(contains)` for a CIDR entry.
fn cidr_contains(entry: &str, ip: u32) -> Option<bool> {
    if entry.matches('/').count() != 1 {
        return None;
    }
    let (net, mask) = entry.split_once('/')?;
    let mask: i32 = mask.strip_prefix('+').unwrap_or(mask).parse().ok()?;
    if !(1..=32).contains(&mask) {
        return None;
    }
    let net = inet_aton(net)?;
    let mask = u32::MAX << (32 - mask);
    Some(ip & mask == net & mask)
}

/// `urllib.parse._splitport` of a host without a port: an IPv6 literal such as `::1`
/// loses its last group.
fn split_port(host: &str) -> &str {
    if let Some((h, port)) = host.rsplit_once(':') {
        if !port.is_empty() && port.bytes().all(|b| b.is_ascii_digit()) {
            return h;
        }
    }
    host
}

/// `proxy_bypass_environment`.
fn urllib_bypass(env: &[(String, String)], host: &str) -> bool {
    let proxies = getproxies_environment(env);
    let Some(no_proxy) = proxies.get("no") else {
        return false;
    };
    if no_proxy == "*" {
        return true;
    }
    let host = host.to_lowercase();
    let hostonly = split_port(&host);
    for name in no_proxy.split(',') {
        let name = py_strip(name);
        if name.is_empty() {
            continue;
        }
        let name = name.trim_start_matches('.').to_lowercase();
        if hostonly == name || host == name {
            return true;
        }
        let dotted = format!(".{name}");
        if hostonly.ends_with(&dotted) || host.ends_with(&dotted) {
            return true;
        }
    }
    false
}

/// `should_bypass_proxies` of `http(s)://host:port/…`: whether the daemon is excluded from
/// proxying by `no_proxy`/`NO_PROXY`. `host` is the daemon's host, unbracketed.
pub fn should_bypass(env: &[(String, String)], host: &str, port: u16) -> bool {
    let host = host.to_lowercase();
    let no_proxy = get(env, "no_proxy")
        .filter(|v| !v.is_empty())
        .or_else(|| get(env, "NO_PROXY"))
        .unwrap_or("");
    if !no_proxy.is_empty() {
        let no_proxy = no_proxy.replace(' ', "");
        let entries = no_proxy.split(',').filter(|e| !e.is_empty());
        if let Some(ip) = inet_aton(&host) {
            for entry in entries {
                match cidr_contains(entry, ip) {
                    Some(true) => return true,
                    Some(false) => {}
                    None if host == entry => return true,
                    None => {}
                }
            }
        } else {
            let with_port = format!("{host}:{port}");
            for entry in entries {
                if host.ends_with(entry) || with_port.ends_with(entry) {
                    return true;
                }
            }
        }
    }
    urllib_bypass(env, &host)
}

/// A proxy URL as urllib3's `parse_url` reads it (the parts requests uses).
struct ProxyParts {
    scheme: Option<String>,
    userinfo: Option<String>,
    host: String,
    port: Option<u16>,
}

/// urllib3's `_SCHEME_RE`: a scheme without `.`, or a leading `/`.
fn has_scheme(url: &str) -> bool {
    let b = url.as_bytes();
    match b.first() {
        Some(b'/') => true,
        Some(c) if c.is_ascii_alphabetic() => b
            .iter()
            .position(|c| !(c.is_ascii_alphanumeric() || *c == b'+' || *c == b'-'))
            .is_some_and(|i| b[i] == b':'),
        _ => false,
    }
}

/// `_URI_RE`'s `(scheme:)?(//authority)?`: the scheme (allowing `.`) and the authority.
fn split_uri(url: &str) -> (Option<&str>, Option<&str>) {
    let b = url.as_bytes();
    let mut scheme = None;
    let mut rest = url;
    if b.first().is_some_and(|c| c.is_ascii_alphabetic()) {
        let end = b
            .iter()
            .position(|c| !(c.is_ascii_alphanumeric() || matches!(c, b'+' | b'-' | b'.')))
            .unwrap_or(b.len());
        if b.get(end) == Some(&b':') {
            scheme = Some(&url[..end]);
            rest = &url[end + 1..];
        }
    }
    // The authority ends at the first `\\`, `/`, `?` or `#`, so `u:1234#x@p:1` is the host
    // `u` and port 1234 and is dialled as such (the 409 `filename` shows `u:1234`): requests
    // does the same, so this is parity.
    let authority = rest.strip_prefix("//").map(|r| {
        let end = r.find(['\\', '/', '?', '#']).unwrap_or(r.len());
        &r[..end]
    });
    (scheme, authority)
}

/// `_HOST_PORT_RE`: a registered name, an IPv4 address or a bracketed IPv6 address, and an
/// optional port.
fn split_host_port(host_port: &str) -> Result<(String, Option<u16>), String> {
    let invalid = || "the proxy URL has no valid host or port".to_string();
    let (host, port) = if let Some(r) = host_port.strip_prefix('[') {
        let end = r.find(']').ok_or_else(invalid)?;
        let inner = &r[..end];
        let addr = inner.split_once('%').map_or(inner, |(a, _)| a);
        if addr.parse::<Ipv6Addr>().is_err() {
            return Err(invalid());
        }
        let after = &r[end + 1..];
        let port = match after.strip_prefix(':') {
            Some(p) => Some(p),
            None if after.is_empty() => None,
            None => return Err(invalid()),
        };
        (format!("[{inner}]"), port)
    } else {
        let (host, port) = match host_port.split_once(':') {
            Some((h, p)) => (h, Some(p)),
            None => (host_port, None),
        };
        if host.contains(['[', ']', '/', '?', '#']) || port.is_some_and(|p| p.contains(':')) {
            return Err(invalid());
        }
        let mut chars = host.char_indices();
        while let Some((i, c)) = chars.next() {
            if c == '%' {
                let hex = host.get(i + 1..i + 3).unwrap_or("");
                if hex.len() != 2 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
                    return Err(invalid());
                }
                chars.next();
                chars.next();
            }
        }
        (host.to_string(), port)
    };
    let port = match port {
        None | Some("") => None,
        Some(p) => {
            let digits = p.trim_start_matches('0');
            if !p.bytes().all(|b| b.is_ascii_digit()) || digits.len() > 5 {
                return Err(invalid());
            }
            Some(
                u16::try_from(digits.parse::<u32>().unwrap_or(0))
                    .map_err(|_| "Failed to parse the proxy URL: port out of range".to_string())?,
            )
        }
    };
    Ok((host, port))
}

fn parse_proxy_parts(value: &str) -> Result<ProxyParts, String> {
    let url = if has_scheme(value) {
        value.to_string()
    } else {
        format!("//{value}")
    };
    let (scheme, authority) = split_uri(&url);
    let scheme = scheme.map(str::to_lowercase);
    let normalizable = scheme
        .as_deref()
        .is_none_or(|s| s == "http" || s == "https");
    let Some(authority) = authority.filter(|a| !a.is_empty()) else {
        return Ok(ProxyParts {
            scheme,
            userinfo: None,
            host: String::new(),
            port: None,
        });
    };
    let (userinfo, host_port) = match authority.rsplit_once('@') {
        Some((u, h)) => (Some(u).filter(|u| !u.is_empty()), h),
        None => (None, authority),
    };
    let (host, port) = split_host_port(host_port)?;
    if host.chars().any(|c| c <= ' ' || c == '\x7f') {
        return Err("the proxy URL host contains an invalid character".to_string());
    }
    let host = if normalizable {
        host.to_lowercase()
    } else {
        host
    };
    Ok(ProxyParts {
        scheme,
        userinfo: userinfo.map(str::to_string),
        host,
        port,
    })
}

/// `_basic_auth_str`: latin-1 `user:password`.
fn basic_auth(user: &str, password: &str) -> Result<String, String> {
    let mut bytes = Vec::new();
    for c in user
        .chars()
        .chain(std::iter::once(':'))
        .chain(password.chars())
    {
        bytes.push(u8::try_from(u32::from(c)).map_err(|_| {
            "'latin-1' codec can't encode a character of the proxy credentials".to_string()
        })?);
    }
    Ok(format!("Basic {}", base64(&bytes)))
}

/// `HTTPAdapter.get_connection_with_tls_context`'s reading of a proxy URL, then
/// `proxy_manager_for` and `ProxyManager`.
fn parse_proxy(value: &str) -> Result<DaemonProxy, String> {
    let parts = parse_proxy_parts(value)?;
    if parts.host.is_empty() {
        return Err(MISSING_HOST.to_string());
    }
    let scheme = parts.scheme.unwrap_or_else(|| "http".to_string());
    if scheme.starts_with("socks") {
        return Err("Missing dependencies for SOCKS support.".to_string());
    }
    if scheme != "http" && scheme != "https" {
        return Err(format!(
            "Proxy URL had unsupported scheme {scheme}, should use http:// or https://"
        ));
    }
    let authorization = match parts.userinfo.as_deref().and_then(|u| u.split_once(':')) {
        Some((user, password)) => {
            let (user, password) = (unquote(user), unquote(password));
            if user.is_empty() {
                None
            } else {
                Some(basic_auth(&user, &password)?)
            }
        }
        None => None,
    };
    let https = scheme == "https";
    let host = parts
        .host
        .strip_prefix('[')
        .and_then(|h| h.strip_suffix(']'))
        .unwrap_or(&parts.host)
        .to_string();
    Ok(DaemonProxy {
        https,
        host,
        port: parts.port.unwrap_or(if https { 443 } else { 80 }),
        authorization,
    })
}

/// The proxy for the daemon at `scheme://host:port` (`http` or `https`; `host` unbracketed):
/// `None` goes direct, `Err` is what `requests` raises for an unusable proxy URL.
pub fn daemon_proxy(
    env: &[(String, String)],
    scheme: &str,
    host: &str,
    port: u16,
) -> Result<Option<DaemonProxy>, String> {
    if should_bypass(env, host, port) {
        return Ok(None);
    }
    let proxies: HashMap<String, String> = getproxies_environment(env);
    let host = host.to_lowercase();
    let keys = [
        format!("{scheme}://{host}"),
        scheme.to_string(),
        format!("all://{host}"),
        "all".to_string(),
    ];
    match keys.iter().find_map(|k| proxies.get(k)) {
        Some(value) => parse_proxy(value).map(Some),
        None => Ok(None),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn env(pairs: &[(&str, &str)]) -> Vec<(String, String)> {
        pairs
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect()
    }

    fn via(pairs: &[(&str, &str)], scheme: &str) -> Option<DaemonProxy> {
        daemon_proxy(&env(pairs), scheme, "10.0.0.5", 2375).expect("a usable proxy")
    }

    fn proxy(host: &str, port: u16) -> DaemonProxy {
        DaemonProxy {
            https: false,
            host: host.into(),
            port,
            authorization: None,
        }
    }

    #[test]
    fn scheme_picks_http_or_https_then_all() {
        let e = [("HTTP_PROXY", "http://p:3128")];
        assert_eq!(via(&e, "http"), Some(proxy("p", 3128)));
        assert_eq!(via(&e, "https"), None);
        let e = [("HTTPS_PROXY", "http://p:3128")];
        assert_eq!(via(&e, "http"), None);
        assert_eq!(via(&e, "https"), Some(proxy("p", 3128)));
        let e = [("ALL_PROXY", "http://a:1")];
        assert_eq!(via(&e, "http"), Some(proxy("a", 1)));
        assert_eq!(via(&e, "https"), Some(proxy("a", 1)));
        // The scheme's own proxy wins over ALL_PROXY.
        let e = [("ALL_PROXY", "http://a:1"), ("HTTP_PROXY", "http://h:2")];
        assert_eq!(via(&e, "http"), Some(proxy("h", 2)));
        assert_eq!(via(&e, "https"), Some(proxy("a", 1)));
        let e = [
            ("http_proxy", "http://low:1"),
            ("HTTP_PROXY", "http://up:1"),
        ];
        assert_eq!(via(&e, "http"), Some(proxy("low", 1)));
        let e = [("ftp_proxy", "http://f:1")];
        assert_eq!(via(&e, "http"), None);
        assert_eq!(via(&e, "https"), None);
        // An empty lowercase variable removes the uppercase one.
        let e = [("http_proxy", ""), ("HTTP_PROXY", "http://up:1")];
        assert_eq!(via(&e, "http"), None);
        // CVE-2016-1000110: with REQUEST_METHOD only the lowercase variable counts.
        let e = [("REQUEST_METHOD", "GET"), ("HTTP_PROXY", "http://up:1")];
        assert_eq!(via(&e, "http"), None);
        let e = [("REQUEST_METHOD", "GET"), ("http_proxy", "http://low:1")];
        assert_eq!(via(&e, "http"), Some(proxy("low", 1)));
    }

    fn bypass(pairs: &[(&str, &str)], host: &str, port: u16) -> bool {
        should_bypass(&env(pairs), host, port)
    }

    #[test]
    fn no_proxy_cidr_and_suffix_bypass() {
        let cidr = [("NO_PROXY", "10.0.0.0/8")];
        assert!(bypass(&cidr, "10.0.0.5", 2375));
        assert!(!bypass(&cidr, "11.0.0.5", 2375));
        // A CIDR never applies to a name.
        assert!(!bypass(&cidr, "foo", 1));
        assert!(bypass(&[("NO_PROXY", "10.0.0.5")], "10.0.0.5", 2375));
        let suffix = [("NO_PROXY", "example.com")];
        assert!(bypass(&suffix, "d.example.com", 2375));
        assert!(bypass(&suffix, "badexample.com", 2375));
        assert!(bypass(&suffix, "example.com", 1));
        // A name entry never applies to an IPv4 daemon.
        assert!(!bypass(&suffix, "10.0.0.1", 2375));
        let port = [("NO_PROXY", "d.example.com:2375")];
        assert!(bypass(&port, "d.example.com", 2375));
        assert!(!bypass(&port, "d.example.com", 2376));
        assert!(bypass(&[("NO_PROXY", ".example.com")], "example.com", 2375));
        assert!(bypass(&[("NO_PROXY", "*")], "h", 1));
        assert!(bypass(
            &[("no_proxy", ""), ("NO_PROXY", "10.0.0.5")],
            "10.0.0.5",
            1
        ));
        let two = [("NO_PROXY", "10.0.0.5, 10.0.0.6")];
        assert!(bypass(&two, "10.0.0.5", 1));
        assert!(bypass(&two, "10.0.0.6", 1));
        assert!(!bypass(&two, "10.0.0.7", 1));
        // urllib's pass: leading dots and case are ignored, whitespace stripped.
        assert!(bypass(
            &[("NO_PROXY", " .Example.Com ")],
            "x.example.com",
            1
        ));
        // IPv6 literal: not an IPv4 address, so the suffix rule applies.
        assert!(bypass(&[("NO_PROXY", "::1")], "::1", 2375));
        // inet_aton accepts short forms.
        assert!(bypass(&[("NO_PROXY", "1")], "0.0.0.1", 2375));
        assert!(!bypass(&[("NO_PROXY", "0/8")], "1.2.3.4", 5));
        assert!(!bypass(&[], "10.0.0.5", 1));
    }

    #[test]
    fn a_bypassed_daemon_has_no_proxy() {
        let e = [("HTTP_PROXY", "http://p:1"), ("NO_PROXY", "10.0.0.0/8")];
        assert_eq!(daemon_proxy(&env(&e), "http", "10.0.0.5", 2375), Ok(None));
        assert_eq!(
            daemon_proxy(&env(&e), "http", "11.0.0.5", 2375),
            Ok(Some(proxy("p", 1)))
        );
    }

    fn url(value: &str) -> Result<Option<DaemonProxy>, String> {
        daemon_proxy(&env(&[("HTTP_PROXY", value)]), "http", "h", 2375)
    }

    #[test]
    fn proxy_urls_as_requests_takes_them() {
        // A value with no scheme gets `http://`, as requests' prepend_scheme_if_needed does.
        assert_eq!(url("127.0.0.1:3128"), Ok(Some(proxy("127.0.0.1", 3128))));
        assert_eq!(url("p"), Ok(Some(proxy("p", 80))));
        assert_eq!(url("a.b:1"), Ok(Some(proxy("a.b", 1))));
        assert_eq!(url("[::1]:3128"), Ok(Some(proxy("::1", 3128))));
        assert_eq!(url("HTTP://P:1"), Ok(Some(proxy("p", 1))));
        // urllib3 reads `p:3128` as scheme `p` and no host (verified by running requests).
        let malformed = "Please check proxy URL. It is malformed and could be missing the host.";
        for v in ["p:3128", "localhost:3128", "http://", "http://:3128", "/x"] {
            assert_eq!(url(v), Err(malformed.to_string()), "{v}");
        }
        let got = url("http://u:p%40w@p:3128").unwrap().unwrap();
        assert_eq!(got.authorization.as_deref(), Some("Basic dTpwQHc="));
        assert_eq!((got.host.as_str(), got.port, got.https), ("p", 3128, false));
        // An empty username: no header.
        assert_eq!(url("http://:pw@p:1").unwrap().unwrap().authorization, None);
        // A user without a password: get_auth_from_url fails on the missing password.
        assert_eq!(url("http://u@p:1").unwrap().unwrap().authorization, None);
        assert_eq!(
            url("http://u:@p:1")
                .unwrap()
                .unwrap()
                .authorization
                .as_deref(),
            Some("Basic dTo=")
        );
        let s = url("https://p").unwrap().unwrap();
        assert_eq!((s.https, s.port, s.host.as_str()), (true, 443, "p"));
        assert_eq!(
            url("socks5://p:1"),
            Err("Missing dependencies for SOCKS support.".to_string())
        );
        assert_eq!(
            url("SOCKS5h://p"),
            Err("Missing dependencies for SOCKS support.".to_string())
        );
        assert_eq!(
            url("ftp://p:1"),
            Err("Proxy URL had unsupported scheme ftp, should use http:// or https://".into())
        );
    }

    #[test]
    fn a_bad_proxy_url_never_names_its_credentials() {
        for v in [
            "http://u:secret@p:abc",
            "http://u:secret@p:99999",
            "ftp://u:secret@p:1",
            "socks5://u:secret@p:1",
            "http://u:secret@",
            "http://u:secret@ho st:1",
            "http://u:secret#x@p:1",
            "http://u:secret/x@p:1",
            "http://u:secret?x@p:1",
        ] {
            match url(v) {
                Err(m) => assert!(!m.contains("secret"), "{v}: {m}"),
                Ok(p) => panic!("{v}: {p:?}"),
            }
        }
    }
}
