//! The connection to the Docker daemon: its unix socket, plain TCP, or TCP with TLS.
//!
//! [`open`] is the one place a connection is made: it decides what to dial (the daemon, or
//! the proxy `route` picks from the proxy environment, as `requests` does), wraps the result,
//! and returns a [`Prefix`] when the request goes to a forwarding proxy and its target must
//! be absolute-form. A unix daemon never consults the proxy environment.
//!
//! Unix: `UnixStream::connect`, as always. TCP: `TcpStream::connect((host, port))`; an
//! `https` daemon then runs the TLS handshake against the daemon's host name with the
//! client configuration `host.rs` built (parity: docker-py's `TLSConfig` over requests and
//! urllib3, see `host.rs`). No key material is read or named here.

use std::io;
use std::pin::Pin;
use std::task::{Context, Poll};

use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt, ReadBuf};
use tokio::net::{TcpStream, UnixStream};

use super::client::DockerError;
use super::host::DockerHost;
use super::route::{daemon_proxy, DaemonProxy};
use crate::engine::load::proxy::EnvSource;

/// An open connection to the daemon. TLS wraps a `DaemonStream` (boxed, so it nests: TLS
/// over a TLS proxy connection).
pub(crate) enum DaemonStream {
    Unix(UnixStream),
    Tcp(TcpStream),
    Tls(Box<tokio_rustls::client::TlsStream<DaemonStream>>),
}

impl AsyncRead for DaemonStream {
    fn poll_read(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        match self.get_mut() {
            DaemonStream::Unix(s) => Pin::new(s).poll_read(cx, buf),
            DaemonStream::Tcp(s) => Pin::new(s).poll_read(cx, buf),
            DaemonStream::Tls(s) => Pin::new(&mut **s).poll_read(cx, buf),
        }
    }
}

impl AsyncWrite for DaemonStream {
    fn poll_write(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        match self.get_mut() {
            DaemonStream::Unix(s) => Pin::new(s).poll_write(cx, buf),
            DaemonStream::Tcp(s) => Pin::new(s).poll_write(cx, buf),
            DaemonStream::Tls(s) => Pin::new(&mut **s).poll_write(cx, buf),
        }
    }

    fn poll_flush(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        match self.get_mut() {
            DaemonStream::Unix(s) => Pin::new(s).poll_flush(cx),
            DaemonStream::Tcp(s) => Pin::new(s).poll_flush(cx),
            DaemonStream::Tls(s) => Pin::new(&mut **s).poll_flush(cx),
        }
    }

    fn poll_shutdown(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        match self.get_mut() {
            DaemonStream::Unix(s) => Pin::new(s).poll_shutdown(cx),
            DaemonStream::Tcp(s) => Pin::new(s).poll_shutdown(cx),
            DaemonStream::Tls(s) => Pin::new(&mut **s).poll_shutdown(cx),
        }
    }

    fn poll_write_vectored(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        bufs: &[io::IoSlice<'_>],
    ) -> Poll<io::Result<usize>> {
        match self.get_mut() {
            DaemonStream::Unix(s) => Pin::new(s).poll_write_vectored(cx, bufs),
            DaemonStream::Tcp(s) => Pin::new(s).poll_write_vectored(cx, bufs),
            DaemonStream::Tls(s) => Pin::new(&mut **s).poll_write_vectored(cx, bufs),
        }
    }

    fn is_write_vectored(&self) -> bool {
        match self {
            DaemonStream::Unix(s) => s.is_write_vectored(),
            DaemonStream::Tcp(s) => s.is_write_vectored(),
            DaemonStream::Tls(s) => s.is_write_vectored(),
        }
    }
}

/// How a request through a forwarding proxy differs: the target is absolute-form
/// (`absolute` + the origin-form target) and `Proxy-Authorization` is added. `None` from
/// [`open`] means the request goes to the daemon as is.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Prefix {
    /// `http://h:2375`.
    pub absolute: String,
    pub proxy_authorization: Option<String>,
}

/// Opens a connection to the daemon at `host`. `env` is where the proxy variables are read
/// from, at every call (as `requests` does per request); a unix daemon never consults it.
///
/// A TCP daemon follows `requests`' proxy environment ([`daemon_proxy`]): direct, or through
/// the proxy. An `http` daemon behind a proxy is forwarded (the returned [`Prefix`] makes
/// the target absolute-form and adds `Proxy-Authorization`); an `https` daemon is tunnelled
/// with `CONNECT` and then spoken to in TLS over the tunnel.
pub(crate) async fn open(
    host: &DockerHost,
    env: &EnvSource,
) -> Result<(DaemonStream, Option<Prefix>), DockerError> {
    match host {
        DockerHost::Unix(socket) => {
            let s = UnixStream::connect(socket)
                .await
                .map_err(DockerError::Connect)?;
            Ok((DaemonStream::Unix(s), None))
        }
        DockerHost::Tcp(d) => {
            let proxy = daemon_proxy(&env.vars(), d.scheme(), &d.host, d.port)
                .map_err(DockerError::Protocol)?;
            let (stream, prefix) = match proxy {
                None => {
                    let tcp = TcpStream::connect((d.host.as_str(), d.port))
                        .await
                        .map_err(DockerError::Connect)?;
                    (DaemonStream::Tcp(tcp), None)
                }
                Some(p) => {
                    let mut stream = dial_proxy(&p).await?;
                    if d.tls.is_some() {
                        tunnel(&mut stream, &host.address(), p.authorization.as_deref()).await?;
                        (stream, None)
                    } else {
                        let prefix = Prefix {
                            absolute: format!("http://{}", host.address()),
                            proxy_authorization: p.authorization,
                        };
                        (stream, Some(prefix))
                    }
                }
            };
            let Some(tls) = &d.tls else {
                return Ok((stream, prefix));
            };
            let tls = crate::tls::connect(stream, &d.host, tls.config())
                .await
                .map_err(|e| {
                    DockerError::Protocol(format!("TLS handshake with {}: {e}", host.address()))
                })?;
            Ok((DaemonStream::Tls(Box::new(tls)), prefix))
        }
    }
}

/// `host:port` of the proxy, IPv6 bracketed.
fn proxy_address(p: &DaemonProxy) -> String {
    if p.host.contains(':') {
        format!("[{}]:{}", p.host, p.port)
    } else {
        format!("{}:{}", p.host, p.port)
    }
}

/// TCP to the proxy, and for an `https` proxy the TLS handshake with it (the proxy's host as
/// the server name, the default roots, as `engine/health.rs` does).
async fn dial_proxy(p: &DaemonProxy) -> Result<DaemonStream, DockerError> {
    let address = proxy_address(p);
    let tcp = TcpStream::connect((p.host.as_str(), p.port))
        .await
        .map_err(|e| DockerError::ProxyConnect(e, address.clone()))?;
    let stream = DaemonStream::Tcp(tcp);
    if !p.https {
        return Ok(stream);
    }
    let tls = crate::tls::connect(stream, &p.host, crate::tls::default_client_config())
        .await
        .map_err(|e| DockerError::Protocol(format!("TLS handshake with proxy {address}: {e}")))?;
    Ok(DaemonStream::Tls(Box::new(tls)))
}

/// The head of a proxy's answer to `CONNECT` is cut off here.
const MAX_CONNECT_HEAD: usize = 8 * 1024;

/// `CONNECT target` over `stream`; anything but a 200 is `Tunnel connection failed: <code>
/// <reason>` (http.client's `_tunnel`). The answer is read up to its blank line and no
/// further, so the TLS handshake that follows starts at the right byte.
async fn tunnel(
    stream: &mut DaemonStream,
    target: &str,
    authorization: Option<&str>,
) -> Result<(), DockerError> {
    let mut head = format!("CONNECT {target} HTTP/1.1\r\nHost: {target}\r\n");
    if let Some(a) = authorization {
        head.push_str(&format!("Proxy-Authorization: {a}\r\n"));
    }
    head.push_str("\r\n");
    let protocol = |e: io::Error| DockerError::Protocol(format!("Tunnel connection failed: {e}"));
    stream.write_all(head.as_bytes()).await.map_err(protocol)?;
    stream.flush().await.map_err(protocol)?;
    let mut answer = Vec::new();
    let mut byte = [0u8; 1];
    while !answer.ends_with(b"\r\n\r\n") {
        if answer.len() >= MAX_CONNECT_HEAD {
            return Err(DockerError::Protocol(
                "Tunnel connection failed: the proxy's answer is too long".into(),
            ));
        }
        match stream.read(&mut byte).await.map_err(protocol)? {
            0 => {
                return Err(DockerError::Protocol(
                    "Tunnel connection failed: the proxy closed the connection".into(),
                ))
            }
            _ => answer.push(byte[0]),
        }
    }
    let text = String::from_utf8_lossy(&answer);
    let status = text.lines().next().unwrap_or("");
    let mut parts = status.trim().splitn(3, char::is_whitespace);
    let (_version, code, reason) = (parts.next(), parts.next(), parts.next());
    match code {
        Some("200") => Ok(()),
        Some(code) => Err(DockerError::Protocol(
            format!(
                "Tunnel connection failed: {code} {}",
                reason.unwrap_or("").trim()
            )
            .trim_end()
            .to_string(),
        )),
        None => Err(DockerError::Protocol(
            "Tunnel connection failed: unreadable answer from the proxy".into(),
        )),
    }
}
