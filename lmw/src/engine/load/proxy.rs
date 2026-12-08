//! The proxy environment as httpx 0.28.1 reads it (`trust_env=True`, the app's pin), for
//! the load health check, which `wait_for_health` made through a fresh `httpx.AsyncClient`
//! per GET.
//!
//! - **Variables** (`urllib.request.getproxies_environment`): every `<scheme>_proxy`, any
//!   casing, non-empty; then the lowercase-named ones again, which win, and an *empty*
//!   lowercase one removes its scheme. With `REQUEST_METHOD` set, the first pass's `http`
//!   is dropped (CVE-2016-1000110; a lowercase `http_proxy` still counts).
//! - **Mounts** (`httpx._utils.get_environment_proxies`): `http`, `https` and `all` proxies
//!   (`http://` prefixed when the value has no `://`) mounted on `http://`, `https://` and
//!   `all://`. Each `no` entry (comma separated, stripped): `*` disables every proxy; one
//!   with `://` is its own pattern; an IPv4 or IPv6 address (the part before a `/`) is
//!   `all://<ip>` or `all://[<ip>]` (no CIDR: only that exact host, and only when the entry
//!   has no port); `localhost` (any case) is `all://localhost`; anything else is
//!   `all://*<entry>` (the host itself or any subdomain, `.example.com` subdomains only;
//!   `host:port` limits it to that port). Nothing is direct implicitly: without a
//!   matching `NO_PROXY` entry, `127.0.0.1` and `localhost` go through the proxy too.
//! - **Selection** (`URLPattern` ordering): patterns with a port first, then longer hosts,
//!   then longer schemes (stable); the first match decides, no match is direct.
//! - **Proxies** (`httpx.Proxy`): `http`, `https`, `socks5`, `socks5h` schemes, anything
//!   else fails the client. Credentials in the URL become `Proxy-Authorization: Basic`.
//!   The app's image has no `socksio`, so a SOCKS proxy fails the client too. A failed
//!   client fails every GET (`wait_for_health` swallows the exception and polls on) — also
//!   when the broken proxy is for another scheme, as httpx builds every mount.
//! - **Use** (httpcore `AsyncHTTPProxy`): an `http://` URL is *forwarded*: an absolute-form
//!   request to the proxy, no `CONNECT`. Through an `https://` proxy that request goes over
//!   TLS to the proxy; `lmw` has no TLS client, so such a GET fails (see the runner).

use std::collections::HashMap;
use std::net::{Ipv4Addr, Ipv6Addr};

/// The environment as `(name, value)` pairs, in `environ` order (non-UTF-8 entries are
/// skipped).
pub fn process_env() -> Vec<(String, String)> {
    std::env::vars_os()
        .filter_map(|(k, v)| Some((k.into_string().ok()?, v.into_string().ok()?)))
        .collect()
}

/// Where the proxy variables come from: the process environment (read at every GET, as
/// a fresh `httpx.AsyncClient` does), or fixed pairs (tests).
#[derive(Debug, Clone, Default)]
pub enum EnvSource {
    #[default]
    Process,
    Fixed(std::sync::Arc<Vec<(String, String)>>),
}

impl EnvSource {
    pub fn fixed(pairs: &[(&str, &str)]) -> Self {
        EnvSource::Fixed(std::sync::Arc::new(
            pairs
                .iter()
                .map(|(k, v)| (k.to_string(), v.to_string()))
                .collect(),
        ))
    }

    pub fn vars(&self) -> Vec<(String, String)> {
        match self {
            EnvSource::Process => process_env(),
            EnvSource::Fixed(v) => v.as_ref().clone(),
        }
    }
}

/// `urllib.request.getproxies_environment()`: scheme (`http`, `no`, ...) to value.
pub fn getproxies_environment(env: &[(String, String)]) -> HashMap<String, String> {
    let mut proxies = HashMap::new();
    for (name, value) in env {
        let name = name.to_lowercase();
        if !value.is_empty() && name.ends_with("_proxy") {
            proxies.insert(name[..name.len() - 6].to_string(), value.clone());
        }
    }
    if env.iter().any(|(k, _)| k == "REQUEST_METHOD") {
        proxies.remove("http");
    }
    for (name, value) in env {
        if name.ends_with("_proxy") {
            let name = name.to_lowercase();
            let key = name[..name.len() - 6].to_string();
            if value.is_empty() {
                proxies.remove(&key);
            } else {
                proxies.insert(key, value.clone());
            }
        }
    }
    proxies
}

/// Python's `str.strip()` set.
fn py_strip(s: &str) -> &str {
    s.trim_matches(|c: char| c.is_whitespace() || ('\x1c'..='\x1f').contains(&c))
}

/// `get_environment_proxies()`: the mount keys and their proxy URL (`None`: direct), in
/// dict order (a repeated key keeps its first place and takes the last value).
pub fn environment_mounts(env: &[(String, String)]) -> Vec<(String, Option<String>)> {
    let info = getproxies_environment(env);
    let mut mounts: Vec<(String, Option<String>)> = Vec::new();
    let mut set = |k: String, v: Option<String>| {
        if let Some(slot) = mounts.iter_mut().find(|(key, _)| *key == k) {
            slot.1 = v;
        } else {
            mounts.push((k, v));
        }
    };
    for scheme in ["http", "https", "all"] {
        if let Some(v) = info.get(scheme).filter(|v| !v.is_empty()) {
            let url = if v.contains("://") {
                v.clone()
            } else {
                format!("http://{v}")
            };
            set(format!("{scheme}://"), Some(url));
        }
    }
    let no = info.get("no").map(String::as_str).unwrap_or("");
    for host in no.split(',').map(py_strip) {
        if host == "*" {
            return Vec::new();
        }
        if host.is_empty() {
            continue;
        }
        let before_slash = host.split('/').next().unwrap_or("");
        let key = if host.contains("://") {
            host.to_string()
        } else if before_slash.parse::<Ipv4Addr>().is_ok() {
            format!("all://{host}")
        } else if before_slash.parse::<Ipv6Addr>().is_ok() {
            format!("all://[{host}]")
        } else if host.to_lowercase() == "localhost" {
            format!("all://{host}")
        } else {
            format!("all://*{host}")
        };
        set(key, None);
    }
    drop(set);
    mounts
}

/// The default port of a scheme (httpx drops it from a URL).
fn default_port(scheme: &str) -> Option<u16> {
    match scheme {
        "http" | "ws" => Some(80),
        "https" | "wss" => Some(443),
        "ftp" => Some(21),
        _ => None,
    }
}

/// The parts of an httpx `URL` the proxy logic reads.
#[derive(Debug, Clone, PartialEq, Eq)]
struct UrlParts {
    scheme: String,
    userinfo: Option<String>,
    /// Lowercase, without IPv6 brackets.
    host: String,
    /// `None` when absent or the scheme's default.
    port: Option<u16>,
}

fn parse_url(url: &str) -> Result<UrlParts, String> {
    let (scheme, rest) = url
        .split_once("://")
        .ok_or_else(|| format!("invalid URL {url:?}"))?;
    let scheme = scheme.to_lowercase();
    let end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    let authority = &rest[..end];
    let (userinfo, hostport) = match authority.rfind('@') {
        Some(i) => (Some(authority[..i].to_string()), &authority[i + 1..]),
        None => (None, authority),
    };
    let (host, port) = if let Some(inner) = hostport.strip_prefix('[') {
        let close = inner
            .find(']')
            .ok_or_else(|| format!("invalid IPv6 host in {url:?}"))?;
        let after = &inner[close + 1..];
        let port = match after.strip_prefix(':') {
            Some(p) => Some(p),
            None if after.is_empty() => None,
            None => return Err(format!("invalid URL {url:?}")),
        };
        (inner[..close].to_string(), port)
    } else {
        match hostport.rsplit_once(':') {
            Some((h, p)) => (h.to_string(), Some(p)),
            None => (hostport.to_string(), None),
        }
    };
    let port = match port {
        None | Some("") => None,
        Some(p) => Some(
            p.parse::<u16>()
                .map_err(|_| format!("invalid port {p:?} in {url:?}"))?,
        ),
    };
    let port = port.filter(|p| Some(*p) != default_port(&scheme));
    Ok(UrlParts {
        scheme,
        userinfo,
        host: host.to_lowercase(),
        port,
    })
}

/// How a pattern's host matches.
#[derive(Debug, Clone, PartialEq, Eq)]
enum HostMatch {
    Any,
    /// `*.example.com`: a subdomain only.
    Subdomain(String),
    /// `*example.com`: the host or a subdomain.
    SelfOrSubdomain(String),
    Exact(String),
}

/// `httpx._utils.URLPattern`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Pattern {
    /// Empty for `all`.
    scheme: String,
    /// Empty for none or `*`.
    host: String,
    port: Option<u16>,
    matcher: HostMatch,
}

impl Pattern {
    pub fn parse(pattern: &str) -> Result<Pattern, String> {
        if !pattern.is_empty() && !pattern.contains(':') {
            return Err(format!("proxy key {pattern:?} is not a URL form"));
        }
        let url = parse_url(pattern)?;
        let scheme = if url.scheme == "all" {
            String::new()
        } else {
            url.scheme
        };
        let host = if url.host == "*" {
            String::new()
        } else {
            url.host.clone()
        };
        let matcher = if url.host.is_empty() || url.host == "*" {
            HostMatch::Any
        } else if let Some(d) = url.host.strip_prefix("*.") {
            HostMatch::Subdomain(d.to_string())
        } else if let Some(d) = url.host.strip_prefix('*') {
            HostMatch::SelfOrSubdomain(d.to_string())
        } else {
            HostMatch::Exact(url.host.clone())
        };
        Ok(Pattern {
            scheme,
            host,
            port: url.port,
            matcher,
        })
    }

    /// `URLPattern.matches` for a URL of `scheme`, `host` (lowercase, no brackets) and
    /// `port` (`None` when the scheme's default).
    pub fn matches(&self, scheme: &str, host: &str, port: Option<u16>) -> bool {
        if !self.scheme.is_empty() && self.scheme != scheme {
            return false;
        }
        if !self.host.is_empty() {
            let ok = match &self.matcher {
                HostMatch::Any => true,
                HostMatch::Exact(d) => host == d,
                HostMatch::Subdomain(d) => host
                    .strip_suffix(d.as_str())
                    .and_then(|p| p.strip_suffix('.'))
                    .is_some_and(|p| !p.is_empty()),
                HostMatch::SelfOrSubdomain(d) => {
                    host == d
                        || host
                            .strip_suffix(d.as_str())
                            .and_then(|p| p.strip_suffix('.'))
                            .is_some_and(|p| !p.is_empty())
                }
            };
            if !ok {
                return false;
            }
        }
        self.port.is_none() || self.port == port
    }

    /// `URLPattern.priority`.
    fn priority(&self) -> (u8, isize, isize) {
        (
            u8::from(self.port.is_none()),
            -(self.host.chars().count() as isize),
            -(self.scheme.chars().count() as isize),
        )
    }
}

/// A proxy (`httpx.Proxy` of an `http`/`https` URL).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProxyUrl {
    /// `http` or `https`.
    pub scheme: String,
    pub host: String,
    pub port: u16,
    /// `Proxy-Authorization: Basic …` from the URL's credentials.
    pub authorization: Option<String>,
}

/// `%XX` decoding (`urllib.parse.unquote`, invalid escapes kept, UTF-8 lossy).
fn unquote(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%' && i + 2 < b.len() {
            let hex = std::str::from_utf8(&b[i + 1..i + 3]).ok();
            if let Some(v) = hex.and_then(|h| u8::from_str_radix(h, 16).ok()) {
                out.push(v);
                i += 3;
                continue;
            }
        }
        out.push(b[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// Standard base64 with padding.
pub fn base64(data: &[u8]) -> String {
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
    for chunk in data.chunks(3) {
        let n = match chunk.len() {
            3 => (u32::from(chunk[0]) << 16) | (u32::from(chunk[1]) << 8) | u32::from(chunk[2]),
            2 => (u32::from(chunk[0]) << 16) | (u32::from(chunk[1]) << 8),
            _ => u32::from(chunk[0]) << 16,
        };
        for k in 0..4 {
            if k <= chunk.len() {
                out.push(T[((n >> (18 - 6 * k)) & 63) as usize] as char);
            } else {
                out.push('=');
            }
        }
    }
    out
}

impl ProxyUrl {
    /// `httpx.Proxy(url)` as the transport takes it; an error where httpx raises.
    pub fn parse(url: &str) -> Result<ProxyUrl, String> {
        let u = parse_url(url)?;
        match u.scheme.as_str() {
            "http" | "https" => {}
            "socks5" | "socks5h" => {
                return Err("Using SOCKS proxy, but the 'socksio' package is not installed".into())
            }
            other => return Err(format!("Unknown scheme for proxy URL {other:?}")),
        }
        let authorization = u.userinfo.as_deref().and_then(|ui| {
            let (user, pass) = ui.split_once(':').unwrap_or((ui, ""));
            let (user, pass) = (unquote(user), unquote(pass));
            (!user.is_empty() || !pass.is_empty())
                .then(|| format!("Basic {}", base64(format!("{user}:{pass}").as_bytes())))
        });
        let port = u.port.or(default_port(&u.scheme)).unwrap_or(80);
        Ok(ProxyUrl {
            scheme: u.scheme,
            host: u.host,
            port,
            authorization,
        })
    }
}

/// How a request goes out.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Route {
    Direct,
    Proxy(ProxyUrl),
}

/// The client's mounts, sorted as httpx sorts them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProxyMap {
    mounts: Vec<(Pattern, Option<ProxyUrl>)>,
}

impl ProxyMap {
    /// The mounts of an `httpx.AsyncClient()` built in `env`; an error where building it
    /// raises (a malformed pattern, an unknown or SOCKS proxy scheme).
    pub fn from_env(env: &[(String, String)]) -> Result<ProxyMap, String> {
        let mut mounts = Vec::new();
        for (key, url) in environment_mounts(env) {
            let pattern = Pattern::parse(&key)?;
            let proxy = url.as_deref().map(ProxyUrl::parse).transpose()?;
            mounts.push((pattern, proxy));
        }
        mounts.sort_by_key(|(p, _)| p.priority());
        Ok(ProxyMap { mounts })
    }

    /// `_transport_for_url` of `http(s)://host:port`.
    pub fn route(&self, scheme: &str, host: &str, port: u16) -> Route {
        let host = host
            .trim_start_matches('[')
            .trim_end_matches(']')
            .to_lowercase();
        let port = Some(port).filter(|p| Some(*p) != default_port(scheme));
        for (pattern, proxy) in &self.mounts {
            if pattern.matches(scheme, &host, port) {
                return match proxy {
                    None => Route::Direct,
                    Some(p) => Route::Proxy(p.clone()),
                };
            }
        }
        Route::Direct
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

    fn route(e: &[(&str, &str)], host: &str, port: u16) -> Option<String> {
        match ProxyMap::from_env(&env(e))
            .unwrap()
            .route("http", host, port)
        {
            Route::Direct => None,
            Route::Proxy(p) => Some(format!("{}://{}:{}", p.scheme, p.host, p.port)),
        }
    }

    const P: &str = "http://proxy:3128";

    #[test]
    fn variables_casing_and_precedence() {
        let g = |e: &[(&str, &str)]| getproxies_environment(&env(e));
        // Any casing counts; lowercase wins over the others whatever the order.
        assert_eq!(g(&[("HTTP_PROXY", "a")])["http"], "a");
        assert_eq!(g(&[("Http_Proxy", "a")])["http"], "a");
        assert_eq!(g(&[("http_proxy", "b"), ("HTTP_PROXY", "a")])["http"], "b");
        assert_eq!(g(&[("HTTP_PROXY", "a"), ("http_proxy", "b")])["http"], "b");
        // An empty lowercase one removes the scheme; an empty uppercase one does not.
        assert!(!g(&[("HTTP_PROXY", "a"), ("http_proxy", "")]).contains_key("http"));
        assert_eq!(g(&[("HTTP_PROXY", ""), ("Http_Proxy", "a")])["http"], "a");
        // CGI: an uppercase HTTP_PROXY is ignored, the lowercase one is not.
        assert!(!g(&[("HTTP_PROXY", "a"), ("REQUEST_METHOD", "GET")]).contains_key("http"));
        assert_eq!(
            g(&[("http_proxy", "b"), ("REQUEST_METHOD", "GET")])["http"],
            "b"
        );
        assert_eq!(g(&[("NO_PROXY", "x"), ("ALL_PROXY", "y")])["no"], "x");
    }

    #[test]
    fn mounts_as_httpx_builds_them() {
        let m = environment_mounts(&env(&[
            ("HTTP_PROXY", "proxy:3128"),
            ("ALL_PROXY", "http://all:1"),
            (
                "NO_PROXY",
                " a.com, .b.com,10.0.0.1,::1,LocalHost,192.168.0.0/16,http://c.com,,",
            ),
        ]));
        let keys: Vec<(&str, Option<&str>)> =
            m.iter().map(|(k, v)| (k.as_str(), v.as_deref())).collect();
        assert_eq!(
            keys,
            vec![
                ("http://", Some("http://proxy:3128")),
                ("all://", Some("http://all:1")),
                ("all://*a.com", None),
                ("all://*.b.com", None),
                ("all://10.0.0.1", None),
                ("all://[::1]", None),
                ("all://LocalHost", None),
                ("all://192.168.0.0/16", None),
                ("http://c.com", None),
            ]
        );
        // `*` anywhere disables everything.
        assert!(environment_mounts(&env(&[("HTTP_PROXY", P), ("NO_PROXY", "a, *")])).is_empty());
        // A NO_PROXY of `http://` replaces the http proxy's own mount.
        let m = environment_mounts(&env(&[("HTTP_PROXY", P), ("NO_PROXY", "http://")]));
        assert_eq!(m, vec![("http://".to_string(), None)]);
    }

    #[test]
    fn no_proxy_matching() {
        let e = |no: &'static str| [("HTTP_PROXY", P), ("NO_PROXY", no)];
        // No NO_PROXY: everything goes through the proxy, loopback included.
        assert!(route(&[("HTTP_PROXY", P)], "127.0.0.1", 8000).is_some());
        assert!(route(&[("HTTP_PROXY", P)], "localhost", 8000).is_some());
        // A name: itself and its subdomains, not a lookalike.
        assert!(route(&e("example.com"), "example.com", 1).is_none());
        assert!(route(&e("example.com"), "www.example.com", 1).is_none());
        assert!(route(&e("example.com"), "wwwexample.com", 1).is_some());
        // A leading dot: subdomains only.
        assert!(route(&e(".example.com"), "www.example.com", 1).is_none());
        assert!(route(&e(".example.com"), "example.com", 1).is_some());
        // Case-insensitive on both sides.
        assert!(route(&e("Example.COM"), "EXAMPLE.com", 1).is_none());
        // IPs: exact only; a CIDR covers only its base address.
        assert!(route(&e("127.0.0.1"), "127.0.0.1", 8000).is_none());
        assert!(route(&e("127.0.0.1"), "127.0.0.2", 8000).is_some());
        assert!(route(&e("10.0.0.0/8"), "10.1.2.3", 1).is_some());
        assert!(route(&e("10.0.0.0/8"), "10.0.0.0", 1).is_none());
        assert!(route(&e("::1"), "::1", 1).is_none());
        assert!(route(&e("::1"), "[::1]", 1).is_none());
        // localhost, any case.
        assert!(route(&e("LOCALHOST"), "localhost", 1).is_none());
        // With a port: only that port; the default port is no port.
        assert!(route(&e("engine:8000"), "engine", 8000).is_none());
        assert!(route(&e("engine:8000"), "engine", 8001).is_some());
        assert!(route(&e("engine:80"), "engine", 80).is_some());
        // An IPv4 with a port is a name pattern (`*10.0.0.1:9`), which still matches it.
        assert!(route(&e("10.0.0.1:9"), "10.0.0.1", 9).is_none());
        // A scheme pattern.
        assert!(route(&e("http://engine"), "engine", 1).is_none());
        assert!(route(&e("https://engine"), "engine", 1).is_some());
        // The contract harness's environment.
        let h = [
            ("HTTP_PROXY", "http://127.0.0.1:41000"),
            ("http_proxy", "http://127.0.0.1:41000"),
            ("NO_PROXY", "127.0.0.1,localhost"),
            ("no_proxy", "127.0.0.1,localhost"),
        ];
        assert_eq!(
            route(&h, "vllm-warden-engine-abc", 8000).as_deref(),
            Some("http://127.0.0.1:41000")
        );
        assert!(route(&h, "127.0.0.1", 8000).is_none());
    }

    #[test]
    fn scheme_selection() {
        // An https proxy is not used for http; all is.
        assert!(route(&[("HTTPS_PROXY", P)], "e", 1).is_none());
        assert_eq!(
            route(&[("ALL_PROXY", "http://all:9")], "e", 1).as_deref(),
            Some("http://all:9")
        );
        // http wins over all.
        assert_eq!(
            route(&[("ALL_PROXY", "http://all:9"), ("HTTP_PROXY", P)], "e", 1).as_deref(),
            Some("http://proxy:3128")
        );
        // Default proxy port by its scheme.
        assert_eq!(
            route(&[("HTTP_PROXY", "proxy")], "e", 1).as_deref(),
            Some("http://proxy:80")
        );
        assert_eq!(
            route(&[("HTTP_PROXY", "https://proxy")], "e", 1).as_deref(),
            Some("https://proxy:443")
        );
    }

    #[test]
    fn broken_proxies_fail_the_client() {
        for bad in [
            ("HTTP_PROXY", "socks5://s:1"),
            ("HTTPS_PROXY", "socks5h://s:1"),
            ("ALL_PROXY", "ftp://f:1"),
            ("HTTP_PROXY", "http://p:notaport"),
        ] {
            assert!(ProxyMap::from_env(&env(&[bad])).is_err(), "{bad:?}");
        }
        assert!(ProxyMap::from_env(&env(&[])).unwrap().mounts.is_empty());
    }

    #[test]
    fn credentials_become_basic_auth() {
        let p = ProxyUrl::parse("http://us%40er:p%3Ass@proxy:3128").unwrap();
        assert_eq!(p.host, "proxy");
        assert_eq!(
            p.authorization.as_deref(),
            Some(format!("Basic {}", base64(b"us@er:p:ss")).as_str())
        );
        assert_eq!(ProxyUrl::parse("http://proxy").unwrap().authorization, None);
        assert_eq!(base64(b"user:pass"), "dXNlcjpwYXNz");
        assert_eq!(base64(b"a"), "YQ==");
        assert_eq!(base64(b"ab"), "YWI=");
    }
}
