//! One HTTP GET of an engine's health URL, shared by the load runner's health wait and the
//! watchdog's probe (`probe_health`, `app/runtime/watchdog.py`).
//!
//! The GET honours the proxy environment as httpx's `trust_env` does
//! ([`crate::engine::load::proxy`]): re-read at every call, direct or forwarded through an
//! HTTP proxy (the GET is forwarded through an `http://` proxy, or over TLS to an `https://`
//! one, as httpcore's forward mode does). One `timeout` bounds the whole GET including the
//! body.

use std::time::{Duration, Instant};

use bytes::Bytes;
use http_body_util::{BodyExt, Empty};
use tokio::io::{AsyncRead, AsyncWrite};

use super::load::proxy::{EnvSource, ProxyMap, Route};
use crate::tls;

/// The watchdog's bound on one probe (`PROBE_TIMEOUT_S`).
pub const PROBE_TIMEOUT: Duration = Duration::from_secs(5);

/// Why a GET failed, named as httpx names its exceptions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProbeError {
    /// Refused, reset or unresolvable (`ConnectError`).
    Connect(String),
    /// The connection was not made within the bound (`ConnectTimeout`).
    ConnectTimeout,
    /// The answer was not complete within the bound (`ReadTimeout`).
    ReadTimeout,
    /// A malformed answer (`RemoteProtocolError`).
    Protocol(String),
    /// The proxy could not be used or reached (`ProxyError`).
    Proxy(String),
}

impl ProbeError {
    pub fn httpx_name(&self) -> &'static str {
        match self {
            ProbeError::Connect(_) => "ConnectError",
            ProbeError::ConnectTimeout => "ConnectTimeout",
            ProbeError::ReadTimeout => "ReadTimeout",
            ProbeError::Protocol(_) => "RemoteProtocolError",
            ProbeError::Proxy(_) => "ProxyError",
        }
    }

    fn message(&self) -> &str {
        match self {
            ProbeError::Connect(m) | ProbeError::Protocol(m) | ProbeError::Proxy(m) => m,
            ProbeError::ConnectTimeout | ProbeError::ReadTimeout => "timed out",
        }
    }
}

/// `HTTP {status}: {text[:200]}` for an answer (the body UTF-8 with replacement, 200
/// characters), `{Name}: {message}` for a failure.
pub fn detail(r: &Result<(u16, Vec<u8>), ProbeError>) -> String {
    match r {
        Ok((status, body)) => {
            let text: String = String::from_utf8_lossy(body).chars().take(200).collect();
            format!("HTTP {status}: {text}")
        }
        Err(e) => format!("{}: {}", e.httpx_name(), e.message()),
    }
}

/// Why the proxy environment makes every GET fail, if it does: a malformed proxy setting
/// (httpx fails to build its client). An `https://` proxy is usable; one that fails TLS is
/// an ordinary failed GET.
pub fn proxy_unusable(env: &EnvSource, _host: &str, _port: u16) -> Option<String> {
    ProxyMap::from_env(&env.vars()).err()
}

fn io_kind(e: &(dyn std::error::Error + 'static)) -> Option<std::io::ErrorKind> {
    let mut cur = Some(e);
    while let Some(err) = cur {
        if let Some(io) = err.downcast_ref::<std::io::Error>() {
            return Some(io.kind());
        }
        cur = err.source();
    }
    None
}

fn hyper_error(e: hyper::Error, via_proxy: bool) -> ProbeError {
    // A reset or broken pipe during the read is deliberately mapped to Connect (or Proxy),
    // as httpx surfaces it: the plan lists only five httpx names, this is not a sixth.
    match io_kind(&e) {
        Some(
            std::io::ErrorKind::ConnectionRefused
            | std::io::ErrorKind::ConnectionReset
            | std::io::ErrorKind::ConnectionAborted
            | std::io::ErrorKind::BrokenPipe,
        ) => {
            if via_proxy {
                ProbeError::Proxy(e.to_string())
            } else {
                ProbeError::Connect(e.to_string())
            }
        }
        _ => ProbeError::Protocol(e.to_string()),
    }
}

/// `GET http://{host}:{port}{path}`, answered as (status, body). `host` is unbracketed.
/// `timeout` bounds the whole GET: elapsed before the connection is made is
/// [`ProbeError::ConnectTimeout`], after it [`ProbeError::ReadTimeout`].
pub async fn get(
    host: &str,
    port: u16,
    path: &str,
    env: &EnvSource,
    timeout: Duration,
) -> Result<(u16, Vec<u8>), ProbeError> {
    let host = host.trim_start_matches('[').trim_end_matches(']');
    let route = ProxyMap::from_env(&env.vars())
        .map_err(ProbeError::Proxy)?
        .route("http", host, port);
    let proxy = match &route {
        Route::Proxy(p) => Some(p),
        Route::Direct => None,
    };
    // httpx's form of the URL (IPv6 bracketed, the default port dropped): the proxy's
    // request target and the Host header.
    let bracketed = if host.contains(':') {
        format!("[{host}]")
    } else {
        host.to_string()
    };
    let netloc = if port == 80 {
        bracketed
    } else {
        format!("{bracketed}:{port}")
    };
    let target = match proxy {
        Some(_) => format!("http://{netloc}{path}"),
        None => path.to_string(),
    };
    let mut req = hyper::Request::get(target.as_str())
        .header(hyper::header::HOST, netloc.as_str())
        .header(hyper::header::ACCEPT, "*/*");
    if let Some(auth) = proxy.and_then(|p| p.authorization.as_deref()) {
        req = req.header(hyper::header::PROXY_AUTHORIZATION, auth);
    }
    let req = req
        .body(Empty::<Bytes>::new())
        .map_err(|e| ProbeError::Protocol(e.to_string()))?;

    let started = Instant::now();
    // TCP connect and, for an `https` proxy, the TLS handshake are the connect phase.
    let connect = async {
        match proxy {
            Some(p) => {
                let tcp = tokio::net::TcpStream::connect((p.host.as_str(), p.port))
                    .await
                    .map_err(|e| ProbeError::Proxy(e.to_string()))?;
                if p.scheme == "https" {
                    let tls = tls::connect(tcp, &p.host, tls::default_client_config())
                        .await
                        .map_err(ProbeError::Proxy)?;
                    Ok(Conn::Tls(Box::new(tls)))
                } else {
                    Ok(Conn::Plain(tcp))
                }
            }
            None => tokio::net::TcpStream::connect((host, port))
                .await
                .map(Conn::Plain)
                .map_err(|e| ProbeError::Connect(e.to_string())),
        }
    };
    let conn = tokio::time::timeout(timeout, connect)
        .await
        .map_err(|_| ProbeError::ConnectTimeout)??;
    let via_proxy = proxy.is_some();
    let left = timeout.saturating_sub(started.elapsed());
    let exchanged = async {
        match conn {
            Conn::Plain(s) => exchange(s, req, via_proxy).await,
            Conn::Tls(s) => exchange(*s, req, via_proxy).await,
        }
    };
    tokio::time::timeout(left, exchanged)
        .await
        .map_err(|_| ProbeError::ReadTimeout)?
}

/// The connected stream: the TCP stream (direct, or an `http` proxy) or TLS over it.
enum Conn {
    Plain(tokio::net::TcpStream),
    Tls(Box<tokio_rustls::client::TlsStream<tokio::net::TcpStream>>),
}

/// The HTTP/1 exchange over a connected `stream`: send `req`, read the whole answer.
async fn exchange<S: AsyncRead + AsyncWrite + Unpin + Send + 'static>(
    stream: S,
    req: hyper::Request<Empty<Bytes>>,
    via_proxy: bool,
) -> Result<(u16, Vec<u8>), ProbeError> {
    let (mut sender, conn) =
        hyper::client::conn::http1::handshake(hyper_util::rt::TokioIo::new(stream))
            .await
            .map_err(|e| hyper_error(e, via_proxy))?;
    tokio::spawn(async move {
        let _ = conn.await;
    });
    let resp = sender
        .send_request(req)
        .await
        .map_err(|e| hyper_error(e, via_proxy))?;
    let status = resp.status().as_u16();
    let body = resp
        .into_body()
        .collect()
        .await
        .map_err(|e| hyper_error(e, via_proxy))?
        .to_bytes();
    Ok((status, body.to_vec()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn d(status: u16, body: &[u8]) -> String {
        detail(&Ok((status, body.to_vec())))
    }

    #[test]
    fn detail_matches_probe_health() {
        assert_eq!(d(200, b"OK"), "HTTP 200: OK");
        assert_eq!(d(500, b"dead"), "HTTP 500: dead");
        assert_eq!(
            d(500, "a".repeat(300).as_bytes()),
            format!("HTTP 500: {}", "a".repeat(200))
        );
        assert_eq!(
            d(500, "é".repeat(250).as_bytes()),
            format!("HTTP 500: {}", "é".repeat(200))
        );
        assert_eq!(d(500, b"\xff"), "HTTP 500: \u{fffd}");
    }

    #[test]
    fn failures_carry_httpx_names() {
        assert_eq!(
            detail(&Err(ProbeError::Connect("refused".into()))),
            "ConnectError: refused"
        );
        assert_eq!(ProbeError::ConnectTimeout.httpx_name(), "ConnectTimeout");
        assert_eq!(ProbeError::ReadTimeout.httpx_name(), "ReadTimeout");
        assert_eq!(
            ProbeError::Protocol(String::new()).httpx_name(),
            "RemoteProtocolError"
        );
        assert_eq!(ProbeError::Proxy(String::new()).httpx_name(), "ProxyError");
    }
}
