//! The bearer throttle (`app/auth/throttle.py::BearerThrottle`) and the client address it
//! is keyed on (`app/utils/client_ip.py::resolve_client`).
//!
//! 20 secrets that match no token row, from one ATTRIBUTABLE address (a public address that
//! the trusted-proxy chain vouches for), lock that address for 30 s, doubling with each
//! further failure up to 15 min; a count is forgotten after 15 quiet minutes. A locked
//! request gets 429 with a whole-second `Retry-After`, before the lookup. An address that
//! is not attributable is never locked, and a secret that has matched a row since the
//! process started is never throttled. An IPv6 client is keyed by its /64. Every table is
//! a bounded LRU (10 000 addresses, 4 096 known secrets).
//!
//! Known limit: the counts live in this process. Python keeps its own, with the same
//! limits, so until login moves to Rust a client splitting its attempts between a Rust
//! route and a Python route gets up to twice the budget before both doors lock.

use std::collections::{BTreeMap, HashMap};
use std::io;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};
use std::time::{Duration, Instant};

use axum::http::request::Parts;
use sha2::{Digest, Sha256};

use super::header_str;

/// `BEARER_IP_POLICY`.
const THRESHOLD: u32 = 20;
const BASE_LOCK: Duration = Duration::from_secs(30);
const MAX_LOCK: Duration = Duration::from_secs(900);
const FORGET_AFTER: Duration = Duration::from_secs(900);
/// `MAX_KEYS`, `MAX_KNOWN_SECRETS`.
const MAX_KEYS: usize = 10_000;
const MAX_KNOWN_SECRETS: usize = 4_096;

pub const BEARER_THROTTLED_MESSAGE: &str = "too many requests with unknown tokens; retry later";

/// A keyed LRU: `OrderedDict` with `move_to_end` and `popitem(last=False)`.
#[derive(Debug)]
struct Lru<V> {
    map: HashMap<String, (V, u64)>,
    order: BTreeMap<u64, String>,
    next: u64,
    cap: usize,
}

impl<V> Lru<V> {
    fn new(cap: usize) -> Self {
        Lru {
            map: HashMap::new(),
            order: BTreeMap::new(),
            next: 0,
            cap,
        }
    }

    fn get_mut(&mut self, key: &str) -> Option<&mut V> {
        self.map.get_mut(key).map(|(v, _)| v)
    }

    fn contains(&self, key: &str) -> bool {
        self.map.contains_key(key)
    }

    fn remove(&mut self, key: &str) {
        if let Some((_, seq)) = self.map.remove(key) {
            self.order.remove(&seq);
        }
    }

    /// Insert (or keep) `key` and move it to the most recent end; evict the oldest past the cap.
    fn touch(&mut self, key: &str, fresh: impl FnOnce() -> V) {
        let seq = self.next;
        self.next += 1;
        match self.map.get_mut(key) {
            Some((_, old)) => {
                self.order.remove(old);
                *old = seq;
            }
            None => {
                self.map.insert(key.to_string(), (fresh(), seq));
            }
        }
        self.order.insert(seq, key.to_string());
        while self.map.len() > self.cap {
            let Some((&oldest, _)) = self.order.iter().next() else {
                break;
            };
            if let Some(k) = self.order.remove(&oldest) {
                self.map.remove(&k);
            }
        }
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.map.len()
    }
}

#[derive(Debug, Clone, Copy)]
struct Entry {
    failures: u32,
    last_failure: Instant,
    locked_until: Option<Instant>,
}

/// `FailureTracker` with `BEARER_IP_POLICY`.
#[derive(Debug)]
struct FailureTracker {
    entries: Lru<Entry>,
}

impl FailureTracker {
    /// `_live`: the entry, unless it has been quiet past `FORGET_AFTER` (then dropped).
    fn live(&mut self, key: &str, now: Instant) -> Option<Entry> {
        let entry = *self.entries.get_mut(key)?;
        let quiet_since = entry
            .locked_until
            .map_or(entry.last_failure, |l| l.max(entry.last_failure));
        if now.saturating_duration_since(quiet_since) > FORGET_AFTER {
            self.entries.remove(key);
            return None;
        }
        Some(entry)
    }

    fn retry_after(&mut self, key: &str, now: Instant) -> Duration {
        self.live(key, now)
            .and_then(|e| e.locked_until)
            .map_or(Duration::ZERO, |l| l.saturating_duration_since(now))
    }

    fn record_failure(&mut self, key: &str, now: Instant) {
        let mut entry = self.live(key, now).unwrap_or(Entry {
            failures: 0,
            last_failure: now,
            locked_until: None,
        });
        entry.failures += 1;
        entry.last_failure = now;
        if entry.failures >= THRESHOLD {
            let over = (entry.failures - THRESHOLD).min(32);
            let lock = BASE_LOCK
                .checked_mul(1u32 << over.min(31))
                .unwrap_or(MAX_LOCK)
                .min(MAX_LOCK);
            entry.locked_until = Some(now + lock);
        }
        self.entries.touch(key, || entry);
        if let Some(slot) = self.entries.get_mut(key) {
            *slot = entry;
        }
    }
}

/// `BearerThrottle`.
#[derive(Debug)]
pub struct BearerThrottle {
    by_address: FailureTracker,
    known: Lru<()>,
}

impl Default for BearerThrottle {
    fn default() -> Self {
        BearerThrottle {
            by_address: FailureTracker {
                entries: Lru::new(MAX_KEYS),
            },
            known: Lru::new(MAX_KNOWN_SECRETS),
        }
    }
}

fn digest(secret: &str) -> String {
    super::hex(&Sha256::digest(secret.as_bytes()))
}

impl BearerThrottle {
    /// How long `address` (None: unattributable, never locked) must wait before presenting
    /// `secret`; zero when it may go ahead.
    pub fn retry_after(&mut self, address: Option<&str>, secret: &str, now: Instant) -> Duration {
        match address {
            Some(a) if !self.known.contains(&digest(secret)) => self.by_address.retry_after(a, now),
            _ => Duration::ZERO,
        }
    }

    /// A secret matched no token row.
    pub fn unknown(&mut self, address: Option<&str>, now: Instant) {
        if let Some(a) = address {
            self.by_address.record_failure(a, now);
        }
    }

    /// A secret matched a token row (valid or not: it was not a guess).
    pub fn matched(&mut self, secret: &str) {
        self.known.touch(&digest(secret), || ());
    }

    #[cfg(test)]
    fn tracked(&self) -> usize {
        self.by_address.entries.len()
    }
}

/// `too_many_attempts`: whole seconds, never 0.
pub fn retry_after_header(wait: Duration) -> u64 {
    wait.as_secs_f64().ceil().max(1.0) as u64
}

// --- the client address ------------------------------------------------------------------

/// A CIDR network: base address and prefix length.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Net {
    addr: IpAddr,
    prefix: u8,
}

impl Net {
    /// `ipaddress.ip_network(spec, strict=False)` for `addr` or `addr/prefix`.
    pub fn parse(spec: &str) -> Option<Net> {
        let spec = spec.trim();
        let (a, p) = match spec.split_once('/') {
            Some((a, p)) => (a, Some(p)),
            None => (spec, None),
        };
        let addr: IpAddr = a.parse().ok()?;
        let max = if addr.is_ipv4() { 32 } else { 128 };
        let prefix = match p {
            Some(p) if !p.is_empty() && p.bytes().all(|c| c.is_ascii_digit()) => {
                p.parse::<u8>().ok().filter(|&n| n <= max)?
            }
            Some(_) => return None,
            None => max,
        };
        Some(Net { addr, prefix })
    }

    fn contains(&self, ip: IpAddr) -> bool {
        match (self.addr, ip) {
            (IpAddr::V4(n), IpAddr::V4(a)) => {
                let mask = u32::MAX
                    .checked_shl(32 - u32::from(self.prefix))
                    .unwrap_or(0);
                u32::from(n) & mask == u32::from(a) & mask
            }
            (IpAddr::V6(n), IpAddr::V6(a)) => {
                let mask = u128::MAX
                    .checked_shl(128 - u32::from(self.prefix))
                    .unwrap_or(0);
                u128::from(n) & mask == u128::from(a) & mask
            }
            _ => false,
        }
    }
}

/// `DEFAULT_TRUSTED_PROXIES`.
const DEFAULT_TRUSTED: [&str; 6] = [
    "127.0.0.0/8",
    "::1/128",
    "10.0.0.0/8",
    "172.16.0.0/12",
    "192.168.0.0/16",
    "fc00::/7",
];

/// `NON_PUBLIC_NETWORKS`.
const NON_PUBLIC: [&str; 15] = [
    "0.0.0.0/8",
    "10.0.0.0/8",
    "100.64.0.0/10",
    "127.0.0.0/8",
    "169.254.0.0/16",
    "172.16.0.0/12",
    "192.0.0.0/24",
    "192.168.0.0/16",
    "224.0.0.0/4",
    "240.0.0.0/4",
    "::/128",
    "::1/128",
    "fc00::/7",
    "fe80::/10",
    "ff00::/8",
];

/// `app/config.py::_parse_trusted_proxies` of `VW_TRUSTED_PROXIES`: blank is the default
/// (loopback and the private ranges), `none` trusts no peer, a malformed entry is an error.
pub fn trusted_proxies(raw: Option<&str>) -> io::Result<Vec<Net>> {
    let raw = raw.unwrap_or("").trim();
    if raw.is_empty() {
        return Ok(DEFAULT_TRUSTED
            .iter()
            .filter_map(|s| Net::parse(s))
            .collect());
    }
    if raw.eq_ignore_ascii_case("none") {
        return Ok(Vec::new());
    }
    raw.split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| {
            Net::parse(s).ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("VW_TRUSTED_PROXIES: {s:?} is not a network"),
                )
            })
        })
        .collect()
}

fn in_any(ip: IpAddr, nets: &[Net]) -> bool {
    nets.iter().any(|n| n.contains(ip))
}

fn public(ip: IpAddr) -> bool {
    !NON_PUBLIC
        .iter()
        .filter_map(|s| Net::parse(s))
        .any(|n| n.contains(ip))
}

/// IPv4-mapped IPv6 as IPv4.
fn unmap(ip: IpAddr) -> IpAddr {
    match ip {
        IpAddr::V6(v6) => v6.to_ipv4_mapped().map_or(ip, IpAddr::V4),
        v4 => v4,
    }
}

/// `_parse_ip`: an address from a forwarded hop, tolerating `1.2.3.4:5678`,
/// `[2001:db8::1]:443` and quotes; IPv4-mapped IPv6 unwrapped.
fn parse_ip(raw: &str) -> Option<IpAddr> {
    let v = raw.trim().trim_matches('"');
    let v = if let Some(rest) = v.strip_prefix('[') {
        rest.split(']').next().unwrap_or("")
    } else if v.matches(':').count() == 1 {
        v.split(':').next().unwrap_or("")
    } else {
        v
    };
    v.parse::<IpAddr>().ok().map(unmap)
}

/// `ClientAddress`: who a request came from, as far as a lock may rely on it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClientAddress {
    pub address: String,
    pub attributable: bool,
}

/// `resolve_client`: the socket peer, unless it is a trusted proxy; then X-Forwarded-For
/// read from the right past trusted hops (else X-Real-Ip, else the peer).
pub fn resolve_client(parts: &Parts, peer: IpAddr, trusted: &[Net]) -> ClientAddress {
    let peer = unmap(peer);
    let keyed = |ip: IpAddr, attributable: bool| ClientAddress {
        address: ip.to_string(),
        attributable,
    };
    if !in_any(peer, trusted) {
        return keyed(peer, public(peer));
    }
    let vouched = |ip: IpAddr| keyed(ip, !in_any(ip, trusted) && public(ip));
    let hops: Vec<String> = parts
        .headers
        .get_all("x-forwarded-for")
        .iter()
        .map(|v| super::latin1(v.as_bytes()))
        .flat_map(|v| {
            v.split(',')
                .map(|h| h.trim().to_string())
                .filter(|h| !h.is_empty())
                .collect::<Vec<_>>()
        })
        .collect();
    if !hops.is_empty() {
        for hop in hops.iter().rev() {
            let Some(ip) = parse_ip(hop) else {
                return keyed(peer, false);
            };
            if !in_any(ip, trusted) {
                return vouched(ip);
            }
        }
        return match parse_ip(&hops[0]) {
            Some(first) => vouched(first),
            None => vouched(peer),
        };
    }
    match header_str(parts, "x-real-ip").and_then(|r| parse_ip(&r)) {
        Some(real) => vouched(real),
        None => keyed(peer, false),
    }
}

/// `address_key`: IPv6 by its /64, IPv4 as is.
pub fn address_key(address: &str) -> String {
    match address.parse::<IpAddr>() {
        Ok(IpAddr::V6(v6)) => {
            let net = Ipv6Addr::from(u128::from(v6) & (u128::MAX << 64));
            format!("{net}/64")
        }
        Ok(IpAddr::V4(v4)) => Ipv4Addr::to_string(&v4),
        Err(_) => address.chars().take(64).collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::http::Request;

    fn parts(headers: &[(&str, &str)]) -> Parts {
        let mut b = Request::builder().uri("/x");
        for (k, v) in headers {
            b = b.header(*k, *v);
        }
        b.body(()).unwrap().into_parts().0
    }

    fn ip(s: &str) -> IpAddr {
        s.parse().unwrap()
    }

    #[test]
    fn twenty_unknown_secrets_lock_for_thirty_seconds_doubling() {
        let mut t = BearerThrottle::default();
        let t0 = Instant::now();
        let a = Some("192.0.2.1");
        for _ in 0..19 {
            t.unknown(a, t0);
        }
        assert_eq!(t.retry_after(a, "vwa_x", t0), Duration::ZERO);
        t.unknown(a, t0);
        assert_eq!(t.retry_after(a, "vwa_x", t0), Duration::from_secs(30));
        assert_eq!(retry_after_header(t.retry_after(a, "vwa_x", t0)), 30);
        t.unknown(a, t0);
        assert_eq!(t.retry_after(a, "vwa_x", t0), Duration::from_secs(60));
        for _ in 0..10 {
            t.unknown(a, t0);
        }
        assert_eq!(t.retry_after(a, "vwa_x", t0), MAX_LOCK);
        // Another address, an unattributable one, a known secret: not locked.
        assert_eq!(
            t.retry_after(Some("192.0.2.2"), "vwa_x", t0),
            Duration::ZERO
        );
        assert_eq!(t.retry_after(None, "vwa_x", t0), Duration::ZERO);
        t.matched("vwa_known");
        assert_eq!(t.retry_after(a, "vwa_known", t0), Duration::ZERO);
        t.unknown(None, t0);
        assert_eq!(t.tracked(), 1);
    }

    #[test]
    fn counts_are_forgotten_after_quiet_minutes() {
        let mut t = BearerThrottle::default();
        let t0 = Instant::now();
        let a = Some("192.0.2.1");
        for _ in 0..19 {
            t.unknown(a, t0);
        }
        let later = t0 + FORGET_AFTER + Duration::from_secs(1);
        t.unknown(a, later);
        assert_eq!(
            t.retry_after(a, "s", later),
            Duration::ZERO,
            "count restarted at 1"
        );
        // A lock keeps the entry alive past its last failure until it ends.
        for _ in 0..19 {
            t.unknown(a, later);
        }
        assert_eq!(t.retry_after(a, "s", later), Duration::from_secs(30));
        assert_eq!(
            retry_after_header(t.retry_after(a, "s", later + Duration::from_millis(29_500))),
            1
        );
    }

    #[test]
    fn lru_evicts_the_least_recent() {
        let mut l: Lru<()> = Lru::new(2);
        l.touch("a", || ());
        l.touch("b", || ());
        l.touch("a", || ());
        l.touch("c", || ());
        assert!(l.contains("a") && l.contains("c") && !l.contains("b"));
    }

    #[test]
    fn address_keys() {
        assert_eq!(address_key("192.0.2.7"), "192.0.2.7");
        assert_eq!(address_key("2001:db8:1:2:3:4:5:6"), "2001:db8:1:2::/64");
    }

    #[test]
    fn client_address_follows_the_trusted_chain() {
        let trusted = trusted_proxies(None).unwrap();
        let r = |h: &[(&str, &str)], peer: &str| resolve_client(&parts(h), ip(peer), &trusted);
        let attributable = |a: &str| ClientAddress {
            address: a.into(),
            attributable: true,
        };
        let shared = |a: &str| ClientAddress {
            address: a.into(),
            attributable: false,
        };
        // A public peer that is not a proxy: itself, whatever the headers say.
        assert_eq!(
            r(&[("x-forwarded-for", "192.0.2.9")], "198.51.100.1"),
            attributable("198.51.100.1")
        );
        // A private peer that is not a proxy.
        let none: Vec<Net> = trusted_proxies(Some("none")).unwrap();
        assert_eq!(
            resolve_client(&parts(&[]), ip("10.0.0.3"), &none),
            shared("10.0.0.3")
        );
        // Behind a trusted proxy: from the right, past trusted hops.
        assert_eq!(
            r(
                &[("x-forwarded-for", "203.0.113.5, 192.0.2.9, 10.0.0.4")],
                "127.0.0.1"
            ),
            attributable("192.0.2.9")
        );
        assert_eq!(
            r(
                &[
                    ("x-forwarded-for", "192.0.2.9"),
                    ("x-forwarded-for", "10.0.0.4")
                ],
                "127.0.0.1"
            ),
            attributable("192.0.2.9")
        );
        assert_eq!(
            r(&[("x-forwarded-for", "10.0.0.1, 10.0.0.4")], "127.0.0.1"),
            shared("10.0.0.1")
        );
        assert_eq!(
            r(&[("x-forwarded-for", "100.64.0.1")], "127.0.0.1"),
            shared("100.64.0.1")
        );
        assert_eq!(
            r(&[("x-forwarded-for", "garbage, 10.0.0.4")], "127.0.0.1"),
            shared("127.0.0.1")
        );
        assert_eq!(
            r(&[("x-forwarded-for", "10.0.0.4, garbage")], "127.0.0.1"),
            shared("127.0.0.1")
        );
        assert_eq!(
            r(&[("x-forwarded-for", "\"[2001:db8::1]:443\"")], "::1"),
            attributable("2001:db8::1")
        );
        assert_eq!(
            r(&[("x-forwarded-for", "192.0.2.9:5678")], "127.0.0.1"),
            attributable("192.0.2.9")
        );
        assert_eq!(
            r(&[("x-forwarded-for", "::ffff:192.0.2.9")], "127.0.0.1"),
            attributable("192.0.2.9")
        );
        assert_eq!(
            r(&[("x-real-ip", "192.0.2.10")], "127.0.0.1"),
            attributable("192.0.2.10")
        );
        assert_eq!(r(&[], "127.0.0.1"), shared("127.0.0.1"));
        assert_eq!(r(&[], "::ffff:127.0.0.1"), shared("127.0.0.1"));
    }

    #[test]
    fn trusted_proxy_specs() {
        assert_eq!(trusted_proxies(Some(" NONE ")).unwrap(), vec![]);
        let nets = trusted_proxies(Some("192.0.2.0/24, 2001:db8::1, 10.1.2.3/8")).unwrap();
        assert_eq!(nets.len(), 3);
        assert!(nets[2].contains(ip("10.200.0.1")));
        assert!(nets[1].contains(ip("2001:db8::1")) && !nets[1].contains(ip("2001:db8::2")));
        assert!(trusted_proxies(Some("192.0.2.0/33")).is_err());
        assert!(trusted_proxies(Some("example.com")).is_err());
    }
}
