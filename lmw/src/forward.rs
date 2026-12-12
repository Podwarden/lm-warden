//! Streaming reverse proxy to the Python app, replacing Caddy's `reverse_proxy` with
//! `flush_interval -1` and `read_body_idle -1s`.
//!
//! Both bodies stream frame by frame with nothing buffered and no limit or timeout of `lmw`'s
//! own: an SSE chat stream can sit silent for minutes, and Python enforces the body cap (413).
//! When the client goes away the response body (or the pending request) is dropped, hyper
//! cannot hand a half-read connection back to the pool, so it closes it: uvicorn sees the TCP
//! close and Python gets `http.disconnect`, as it does behind Caddy.

use std::net::SocketAddr;
use std::time::Duration;

use axum::body::Body;
use axum::extract::{OriginalUri, Request};
use axum::http::uri::{Authority, PathAndQuery, Scheme};
use axum::http::{header, HeaderMap, HeaderName, HeaderValue, StatusCode, Uri, Version};
use axum::response::Response;
use hyper_util::client::legacy::connect::{capture_connection, CaptureConnection, HttpConnector};
use hyper_util::client::legacy::Client;
use hyper_util::rt::TokioExecutor;

/// Hop-by-hop headers (RFC 9110 7.6.1, plus the legacy `keep-alive` and `proxy-connection`),
/// dropped in both directions along with any header the `Connection` header names.
const HOP_BY_HOP: [HeaderName; 7] = [
    header::CONNECTION,
    HeaderName::from_static("keep-alive"),
    HeaderName::from_static("proxy-connection"),
    header::TE,
    header::TRAILER,
    header::TRANSFER_ENCODING,
    header::UPGRADE,
];

/// The private header that tells the app which client `lmw` accepted the request from:
/// `<ip>:<port>`, or `[<ipv6>]:<port>` (the peer's `SocketAddr` as Rust writes it). The app
/// puts it back into the ASGI scope's `client` and strips it (app/utils/lmw_peer.py), so
/// the app sees each client as uvicorn's own socket showed it before `lmw`.
pub const X_LMW_PEER: HeaderName = HeaderName::from_static("x-lmw-peer");

/// Headers a `Connection` header may not name away: the app decides from them where a
/// request came from and what it is for (its trusted-proxy rules, the loopback-only checks,
/// the setup exemption's loopback `Host`, the origin checks), and uvicorn never removed a
/// header for being named in `Connection`. `X-LMW-Peer` is set after the strip anyway.
const PROTECTED: [HeaderName; 9] = [
    header::HOST,
    header::ORIGIN,
    header::REFERER,
    HeaderName::from_static("x-forwarded-for"),
    header::FORWARDED,
    HeaderName::from_static("x-real-ip"),
    HeaderName::from_static("x-forwarded-host"),
    HeaderName::from_static("x-forwarded-proto"),
    X_LMW_PEER,
];

/// The body of the 502 a client gets while the Python app cannot be reached.
const UNREACHABLE_BODY: &str = r#"{"detail":"LM Warden is starting or restarting"}"#;

/// A pooled connection idle this long is not reused (checked at checkout; no timer task).
/// Under uvicorn's default `--timeout-keep-alive` (5 s; `child.rs` passes no override, and
/// tests/contract/test_lmw_process.py pins the default), so `lmw` gives up an idle connection
/// before uvicorn closes it; the client's default retry of a request that never reached a
/// closing socket covers the rest of that race.
const POOL_IDLE: Duration = Duration::from_secs(4);

/// A connection that answered a 5xx is never reused. On an uncaught exception Starlette's
/// ServerErrorMiddleware sends a complete keep-alive 500 (no `Connection: close`) and
/// re-raises, and uvicorn then closes the transport (`run_asgi`, response already
/// started). Nothing in the 500 tells hyper the socket is about to go, so it pools it, and
/// the next request could be written onto it before hyper reads the close: hyper reports
/// that as an error after sending, which it rightly does not retry, and the client got the
/// 502 below. Retrying that error is not safe: hyper cannot tell whether uvicorn read the
/// bytes before it closed, so a POST could run twice. The client's own retry
/// (`retry_canceled_requests`, on by default) still covers only requests that were never
/// written, as with [`POOL_IDLE`]. So the connection is poisoned instead, as soon as the
/// 5xx head arrives, and the next request opens a fresh loopback connection: no request is
/// ever replayed. A 5xx the app returns deliberately costs one loopback connect; uvicorn's
/// own 500 (exception before the head) carries `Connection: close`, which hyper already
/// honours.
fn poison_after_5xx(status: StatusCode, conn: &CaptureConnection) {
    if status.is_server_error() {
        if let Some(c) = conn.connection_metadata().as_ref() {
            c.poison();
        }
    }
}

/// The Python app on `127.0.0.1:<port>`, behind a keep-alive HTTP/1.1 connection pool.
#[derive(Clone)]
pub struct Upstream {
    client: Client<HttpConnector, Body>,
    authority: Authority,
}

impl Upstream {
    /// No connect, read or idle timeout on a request: only the pool's idle expiry.
    pub fn new(port: u16) -> Upstream {
        let mut connector = HttpConnector::new();
        // SSE frames are small: send each one at once rather than waiting on Nagle.
        connector.set_nodelay(true);
        let client = Client::builder(TokioExecutor::new())
            .pool_idle_timeout(POOL_IDLE)
            // Never invent a Host: a Host-less HTTP/1.0 request reaches the app Host-less,
            // as it reached uvicorn before lmw.
            .set_host(false)
            .build(connector);
        let authority = Authority::try_from(format!("127.0.0.1:{port}"))
            .expect("a loopback address and port is a valid authority");
        Upstream { client, authority }
    }
}

/// Forwards `req` from the downstream client at `peer` to the Python app and returns its
/// response, both bodies streamed. Method, path, raw query, headers and body pass
/// unchanged, `Host` included (absent stays absent: none is invented), except two things.
/// The hop-by-hop headers are removed: the fixed list and any other header the `Connection`
/// header names, but never one of [`PROTECTED`] (`Host`, `Origin`, `Referer`, the forwarding
/// headers), which `Connection` cannot name away. And `X-LMW-Peer: <peer>` is set,
/// replacing any value the client sent, so the app can restore the client its socket would
/// have shown (app/utils/lmw_peer.py). `X-Forwarded-For` and the other forwarding headers
/// pass exactly as sent, for every peer: the app applies its trusted-proxy rules to them
/// against that restored client, as it did behind Caddy or with uvicorn listening itself.
/// An upstream that cannot be reached, or fails before its response head, is a 502 with a
/// JSON detail.
pub async fn forward(up: &Upstream, peer: SocketAddr, req: Request) -> Response {
    let (mut parts, body) = req.into_parts();

    // The path as the client sent it, even if the router nested this handler.
    let path_and_query = parts
        .extensions
        .get::<OriginalUri>()
        .map_or(&parts.uri, |o| &o.0)
        .path_and_query()
        .cloned()
        .unwrap_or_else(|| PathAndQuery::from_static("/"));

    // HTTP/2 carries the host in the URI's authority, not a Host header: keep it.
    if !parts.headers.contains_key(header::HOST) {
        if let Some(value) = parts
            .uri
            .authority()
            .and_then(|a| HeaderValue::from_str(a.as_str()).ok())
        {
            parts.headers.insert(header::HOST, value);
        }
    }

    let uri = Uri::builder()
        .scheme(Scheme::HTTP)
        .authority(up.authority.clone())
        .path_and_query(path_and_query)
        .build();
    // A path and query from a parsed request always rebuild with a valid authority.
    let Ok(uri) = uri else {
        return unreachable_response();
    };
    parts.uri = uri;
    parts.version = Version::HTTP_11;
    parts.extensions = Default::default();
    strip_hop_by_hop(&mut parts.headers);
    parts.headers.insert(X_LMW_PEER, peer_value(peer));

    let method = parts.method.clone();
    let path = parts.uri.path().to_string();
    let mut req = Request::from_parts(parts, body);
    let conn = capture_connection(&mut req);
    match up.client.request(req).await {
        Ok(resp) => {
            poison_after_5xx(resp.status(), &conn);
            let (mut parts, body) = resp.into_parts();
            strip_hop_by_hop(&mut parts.headers);
            Response::from_parts(parts, Body::new(body))
        }
        Err(e) => {
            crate::eprint_line(&format!("forwarding {method} {path}: {e}"));
            unreachable_response()
        }
    }
}

/// What the client gets while the Python app is down or restarting.
fn unreachable_response() -> Response {
    let mut resp = Response::new(Body::from(UNREACHABLE_BODY));
    *resp.status_mut() = StatusCode::BAD_GATEWAY;
    resp.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/json"),
    );
    resp
}

/// Removes the hop-by-hop headers and every header the `Connection` header names, except
/// [`PROTECTED`], which a client cannot have stripped this way.
fn strip_hop_by_hop(headers: &mut HeaderMap) {
    let named: Vec<HeaderName> = headers
        .get_all(header::CONNECTION)
        .iter()
        .filter_map(|v| v.to_str().ok())
        .flat_map(|v| v.split(','))
        .filter_map(|name| HeaderName::from_bytes(name.trim().as_bytes()).ok())
        .filter(|name| !PROTECTED.contains(name))
        .collect();
    for name in named.iter().chain(HOP_BY_HOP.iter()) {
        headers.remove(name);
    }
}

/// `peer` as the `X-LMW-Peer` value: `203.0.113.7:51234`, `[2001:db8::1]:51234`.
fn peer_value(peer: SocketAddr) -> HeaderValue {
    HeaderValue::from_str(&peer.to_string()).expect("a socket address is a valid header value")
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::convert::Infallible;
    use std::future::Future;
    use std::pin::Pin;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::Arc;
    use std::task::{Context, Poll};
    use std::time::Duration;

    use axum::body::Body;
    use axum::extract::ConnectInfo;
    use axum::http::{HeaderMap, Method};
    use axum::Router;
    use bytes::Bytes;
    use http_body::Frame;
    use http_body_util::{BodyExt, Full};
    use hyper::body::Incoming;
    use hyper::service::service_fn;
    use hyper_util::rt::TokioIo;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::{TcpListener, TcpStream};
    use tokio::sync::{mpsc, oneshot};
    use tokio::time::{timeout, Instant};

    /// A documentation-range address (TEST-NET-3), standing in for the downstream client.
    fn peer() -> SocketAddr {
        "203.0.113.7:5555".parse().unwrap()
    }

    fn request(method: &str, uri: &str, headers: &[(&str, &str)], body: Body) -> Request {
        let mut b = Request::builder().method(method).uri(uri);
        for (k, v) in headers {
            b = b.header(*k, *v);
        }
        b.body(body).unwrap()
    }

    async fn body_bytes(resp: Response) -> Bytes {
        resp.into_body().collect().await.unwrap().to_bytes()
    }

    /// What the upstream saw of one request.
    struct Seen {
        method: Method,
        uri: String,
        headers: HeaderMap,
        body: Bytes,
    }

    /// A hyper HTTP/1.1 upstream that records every request and answers 201 `echoed`, with a
    /// few hop-by-hop headers of its own that the proxy must not pass back.
    async fn echo_upstream() -> (u16, mpsc::UnboundedReceiver<Seen>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let (tx, rx) = mpsc::unbounded_channel();
        tokio::spawn(async move {
            loop {
                let (stream, _) = listener.accept().await.unwrap();
                let tx = tx.clone();
                tokio::spawn(async move {
                    let svc = service_fn(move |req: hyper::Request<Incoming>| {
                        let tx = tx.clone();
                        async move {
                            let (parts, body) = req.into_parts();
                            let body = body.collect().await.unwrap().to_bytes();
                            tx.send(Seen {
                                method: parts.method,
                                uri: parts.uri.to_string(),
                                headers: parts.headers,
                                body,
                            })
                            .unwrap();
                            let resp = hyper::Response::builder()
                                .status(201)
                                .header("x-upstream", "yes")
                                .header("connection", "keep-alive, x-drop-me")
                                .header("x-drop-me", "1")
                                .header("keep-alive", "timeout=5")
                                .body(Full::new(Bytes::from_static(b"echoed")))
                                .unwrap();
                            Ok::<_, Infallible>(resp)
                        }
                    });
                    let _ = hyper::server::conn::http1::Builder::new()
                        .serve_connection(TokioIo::new(stream), svc)
                        .await;
                });
            }
        });
        (port, rx)
    }

    /// A raw TCP upstream for one connection: reads the request head, then hands the socket
    /// to `handler`, which writes the response by hand (exact timing and close detection).
    async fn raw_upstream<F, Fut>(handler: F) -> u16
    where
        F: FnOnce(TcpStream) -> Fut + Send + 'static,
        Fut: Future<Output = ()> + Send + 'static,
    {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let mut head = Vec::new();
            let mut byte = [0u8; 1];
            while !head.ends_with(b"\r\n\r\n") {
                if stream.read(&mut byte).await.unwrap() == 0 {
                    return;
                }
                head.push(byte[0]);
            }
            handler(stream).await;
        });
        port
    }

    const SSE_HEAD: &[u8] = b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\n\
        cache-control: no-cache\r\ntransfer-encoding: chunked\r\n\r\n";

    async fn write_chunk(stream: &mut TcpStream, data: &[u8]) {
        let mut out = format!("{:x}\r\n", data.len()).into_bytes();
        out.extend_from_slice(data);
        out.extend_from_slice(b"\r\n");
        stream.write_all(&out).await.unwrap();
    }

    /// Resolves when the peer closes the socket (EOF or reset), with the instant it did.
    async fn wait_closed(stream: &mut TcpStream) -> Instant {
        let mut buf = [0u8; 256];
        loop {
            match stream.read(&mut buf).await {
                Ok(0) | Err(_) => return Instant::now(),
                Ok(_) => continue,
            }
        }
    }

    async fn next_data(body: &mut Body) -> Bytes {
        body.frame()
            .await
            .expect("body ended early")
            .expect("body error")
            .into_data()
            .expect("a data frame")
    }

    #[tokio::test]
    async fn passes_method_path_query_body() {
        let (port, mut seen) = echo_upstream().await;
        let up = Upstream::new(port);
        let resp = forward(
            &up,
            peer(),
            request(
                "PATCH",
                "/api/models/m%2F1?x=%2F&y=a+b&z",
                &[
                    ("host", "lmw.example:8443"),
                    ("content-type", "application/json"),
                    ("authorization", "Bearer t"),
                    ("x-custom", "v1"),
                ],
                Body::from(r#"{"a":1}"#),
            ),
        )
        .await;
        assert_eq!(resp.status(), 201);
        assert_eq!(resp.headers()["x-upstream"], "yes");
        assert_eq!(body_bytes(resp).await, "echoed");

        let s = seen.recv().await.unwrap();
        assert_eq!(s.method, Method::PATCH);
        assert_eq!(s.uri, "/api/models/m%2F1?x=%2F&y=a+b&z");
        assert_eq!(s.headers["host"], "lmw.example:8443");
        assert_eq!(s.headers["content-type"], "application/json");
        assert_eq!(s.headers["authorization"], "Bearer t");
        assert_eq!(s.headers["x-custom"], "v1");
        assert_eq!(s.body, r#"{"a":1}"#);
    }

    /// X-Forwarded-For passes exactly as sent for every peer, loopback or not: absent stays
    /// absent, several lines stay several lines, in order.
    #[tokio::test]
    async fn x_forwarded_for_passes_unchanged() {
        let (port, mut seen) = echo_upstream().await;
        let up = Upstream::new(port);
        let peers: [SocketAddr; 6] = [
            peer(),
            "[2001:db8::1]:5000".parse().unwrap(),
            "127.0.0.1:5000".parse().unwrap(),
            "127.8.9.10:5000".parse().unwrap(),
            "[::1]:5000".parse().unwrap(),
            "[::ffff:127.0.0.1]:5000".parse().unwrap(),
        ];
        for from in peers {
            let resp = forward(
                &up,
                from,
                request("GET", "/", &[("host", "h")], Body::empty()),
            )
            .await;
            assert_eq!(resp.status(), 201);
            let s = seen.recv().await.unwrap();
            assert!(s.headers.get("x-forwarded-for").is_none(), "{from}");

            let resp = forward(
                &up,
                from,
                request(
                    "GET",
                    "/",
                    &[
                        ("host", "h"),
                        ("x-forwarded-for", "1.2.3.4"),
                        ("x-forwarded-for", "5.6.7.8"),
                    ],
                    Body::empty(),
                ),
            )
            .await;
            assert_eq!(resp.status(), 201);
            let s = seen.recv().await.unwrap();
            let got: Vec<_> = s.headers.get_all("x-forwarded-for").iter().collect();
            assert_eq!(got, ["1.2.3.4", "5.6.7.8"], "{from}");
        }
    }

    /// X-LMW-Peer is always the peer lmw accepted, written as Rust writes a `SocketAddr`; a
    /// client's own value (one line or several) is replaced, never passed or appended to.
    #[tokio::test]
    async fn x_lmw_peer_is_set_and_overwrites_the_clients() {
        let (port, mut seen) = echo_upstream().await;
        let up = Upstream::new(port);
        let cases: [(&str, &str); 4] = [
            ("203.0.113.7:51234", "203.0.113.7:51234"),
            ("[2001:db8::1]:51234", "[2001:db8::1]:51234"),
            ("127.0.0.1:40000", "127.0.0.1:40000"),
            ("[::ffff:203.0.113.7]:443", "[::ffff:203.0.113.7]:443"),
        ];
        for (from, want) in cases {
            let from: SocketAddr = from.parse().unwrap();
            for sent in [
                &[("host", "h")][..],
                &[("host", "h"), ("x-lmw-peer", "198.51.100.1:1")][..],
                &[
                    ("host", "h"),
                    ("X-LMW-Peer", "198.51.100.1:1"),
                    ("x-lmw-peer", "198.51.100.2:2"),
                ][..],
            ] {
                let resp = forward(&up, from, request("GET", "/", sent, Body::empty())).await;
                assert_eq!(resp.status(), 201);
                let s = seen.recv().await.unwrap();
                let got: Vec<_> = s.headers.get_all("x-lmw-peer").iter().collect();
                assert_eq!(got, [want], "{from} {sent:?}");
            }
        }
    }

    /// `Connection` may not name away `Host`, `Origin`, `Referer`, the forwarding headers or
    /// X-LMW-Peer: the app decides what a request is from them, and uvicorn (before lmw)
    /// never removed a header for being named in `Connection`. Other named headers are
    /// still stripped.
    #[tokio::test]
    async fn connection_cannot_strip_protected_headers() {
        let (port, mut seen) = echo_upstream().await;
        let up = Upstream::new(port);
        let sent = [
            ("host", "127.0.0.1:8080"),
            (
                "connection",
                "Host, Origin, Referer, X-Forwarded-For, x-real-ip, Forwarded, \
                 x-forwarded-host, x-forwarded-proto, X-LMW-Peer, x-other",
            ),
            ("origin", "http://127.0.0.1:8080"),
            ("referer", "http://127.0.0.1:8080/ui/"),
            ("x-forwarded-for", "10.9.8.7"),
            ("x-real-ip", "10.9.8.7"),
            ("forwarded", "for=10.9.8.7"),
            ("x-forwarded-host", "evil.example"),
            ("x-forwarded-proto", "https"),
            ("x-lmw-peer", "10.9.8.7:1"),
            ("x-other", "1"),
        ];
        let loopback: SocketAddr = "127.0.0.1:5000".parse().unwrap();
        for from in [loopback, peer()] {
            let resp = forward(&up, from, request("GET", "/", &sent, Body::empty())).await;
            assert_eq!(resp.status(), 201);
            let s = seen.recv().await.unwrap();
            assert_eq!(s.headers["host"], "127.0.0.1:8080", "{from}");
            assert_eq!(s.headers["origin"], "http://127.0.0.1:8080", "{from}");
            assert_eq!(s.headers["referer"], "http://127.0.0.1:8080/ui/", "{from}");
            assert_eq!(s.headers["x-forwarded-for"], "10.9.8.7", "{from}");
            assert_eq!(s.headers["x-real-ip"], "10.9.8.7", "{from}");
            assert_eq!(s.headers["forwarded"], "for=10.9.8.7", "{from}");
            assert_eq!(s.headers["x-forwarded-host"], "evil.example", "{from}");
            assert_eq!(s.headers["x-forwarded-proto"], "https", "{from}");
            assert_eq!(s.headers["x-lmw-peer"], from.to_string().as_str(), "{from}");
            assert!(!s.headers.contains_key("x-other"), "{from}");
            assert!(!s.headers.contains_key("connection"), "{from}");
        }
    }

    /// No Host is invented: a request without one reaches the app without one.
    #[tokio::test]
    async fn no_host_is_invented() {
        let (port, mut seen) = echo_upstream().await;
        let up = Upstream::new(port);
        let resp = forward(&up, peer(), request("GET", "/x", &[], Body::empty())).await;
        assert_eq!(resp.status(), 201);
        let s = seen.recv().await.unwrap();
        assert!(!s.headers.contains_key("host"), "{:?}", s.headers);
    }

    /// End to end through a real server: a Host-less HTTP/1.0 request reaches the app
    /// Host-less, as it reached uvicorn before lmw.
    #[tokio::test]
    async fn http10_without_host_reaches_the_app_without_host() {
        let (port, mut seen) = echo_upstream().await;
        let up = Upstream::new(port);
        let app = Router::new().fallback(
            move |ConnectInfo(peer): ConnectInfo<SocketAddr>, req: Request| {
                let up = up.clone();
                async move { forward(&up, peer, req).await }
            },
        );
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(
                listener,
                app.into_make_service_with_connect_info::<SocketAddr>(),
            )
            .await
            .unwrap();
        });
        let mut client = TcpStream::connect(addr).await.unwrap();
        let local = client.local_addr().unwrap().to_string();
        client.write_all(b"GET /x HTTP/1.0\r\n\r\n").await.unwrap();
        let mut got = Vec::new();
        timeout(Duration::from_secs(5), client.read_to_end(&mut got))
            .await
            .unwrap()
            .unwrap();
        assert!(
            got.starts_with(b"HTTP/1.0 201"),
            "{}",
            String::from_utf8_lossy(&got)
        );
        let s = seen.recv().await.unwrap();
        assert!(!s.headers.contains_key("host"), "{:?}", s.headers);
        assert_eq!(s.headers["x-lmw-peer"], local.as_str());
    }

    #[tokio::test]
    async fn strips_hop_by_hop() {
        let (port, mut seen) = echo_upstream().await;
        let up = Upstream::new(port);
        let resp = forward(
            &up,
            peer(),
            request(
                "POST",
                "/v1/x",
                &[
                    ("host", "h"),
                    ("connection", "keep-alive, X-Secret"),
                    ("x-secret", "1"),
                    ("keep-alive", "timeout=5"),
                    ("proxy-connection", "keep-alive"),
                    ("te", "trailers"),
                    ("trailer", "x-t"),
                    ("transfer-encoding", "chunked"),
                    ("upgrade", "websocket"),
                    ("x-keep", "1"),
                ],
                Body::from("abc"),
            ),
        )
        .await;
        assert_eq!(resp.status(), 201);
        for name in ["connection", "keep-alive", "x-drop-me"] {
            assert!(!resp.headers().contains_key(name), "response kept {name}");
        }
        assert_eq!(resp.headers()["x-upstream"], "yes");

        let s = seen.recv().await.unwrap();
        for name in [
            "connection",
            "x-secret",
            "keep-alive",
            "proxy-connection",
            "te",
            "trailer",
            "transfer-encoding",
            "upgrade",
        ] {
            assert!(!s.headers.contains_key(name), "upstream saw {name}");
        }
        assert_eq!(s.headers["x-keep"], "1");
        assert_eq!(s.body, "abc");
    }

    #[tokio::test]
    async fn streams_sse_without_buffering() {
        let (sent_tx, sent_rx) = oneshot::channel();
        let port = raw_upstream(|mut s| async move {
            s.write_all(SSE_HEAD).await.unwrap();
            write_chunk(&mut s, b"data: one\n\n").await;
            tokio::time::sleep(Duration::from_millis(500)).await;
            let _ = sent_tx.send(Instant::now());
            write_chunk(&mut s, b"data: two\n\n").await;
            s.write_all(b"0\r\n\r\n").await.unwrap();
        })
        .await;
        let up = Upstream::new(port);
        let resp = forward(
            &up,
            peer(),
            request("GET", "/v1/s", &[("host", "h")], Body::empty()),
        )
        .await;
        assert_eq!(resp.status(), 200);
        assert_eq!(resp.headers()["content-type"], "text/event-stream");
        assert!(!resp.headers().contains_key("transfer-encoding"));

        let mut body = resp.into_body();
        assert_eq!(next_data(&mut body).await, "data: one\n\n");
        let got_first = Instant::now();
        assert_eq!(next_data(&mut body).await, "data: two\n\n");
        let sent_second = sent_rx.await.unwrap();
        assert!(
            got_first < sent_second,
            "the first frame waited for the second"
        );
        assert!(body.frame().await.is_none());
    }

    /// An upstream that sends one frame, stays silent for `gap`, then sends another.
    async fn silent_stream(gap: Duration) {
        let port = raw_upstream(move |mut s| async move {
            s.write_all(SSE_HEAD).await.unwrap();
            write_chunk(&mut s, b": ping\n\n").await;
            tokio::time::sleep(gap).await;
            write_chunk(&mut s, b"data: late\n\n").await;
            s.write_all(b"0\r\n\r\n").await.unwrap();
        })
        .await;
        let up = Upstream::new(port);
        let start = Instant::now();
        let resp = forward(
            &up,
            peer(),
            request("GET", "/v1/s", &[("host", "h")], Body::empty()),
        )
        .await;
        assert_eq!(resp.status(), 200);
        let mut body = resp.into_body();
        assert_eq!(next_data(&mut body).await, ": ping\n\n");
        assert_eq!(next_data(&mut body).await, "data: late\n\n");
        assert!(start.elapsed() >= gap);
        assert!(body.frame().await.is_none());
    }

    /// Review Focus 5. The clock is paused, so it jumps straight to the next timer whenever
    /// everything is waiting: a 60 s idle/read timeout anywhere on the client side would fire
    /// before the upstream's 61 s sleep ends, and the stream would be cut.
    #[tokio::test(start_paused = true)]
    async fn silent_stream_over_60s_survives() {
        silent_stream(Duration::from_secs(61)).await;
    }

    /// The same in real time (61 s), for a run that does not trust the paused clock.
    #[tokio::test]
    #[ignore]
    async fn silent_stream_over_60s_survives_real_time() {
        silent_stream(Duration::from_secs(61)).await;
    }

    /// Review Focus 1: the downstream client drops the streaming response mid-stream; the
    /// connection to the upstream closes (uvicorn turns that into `http.disconnect`).
    #[tokio::test]
    async fn client_disconnect_closes_upstream() {
        let (closed_tx, closed_rx) = oneshot::channel();
        let port = raw_upstream(|mut s| async move {
            s.write_all(SSE_HEAD).await.unwrap();
            write_chunk(&mut s, b"data: one\n\n").await;
            let _ = closed_tx.send(wait_closed(&mut s).await);
        })
        .await;
        let up = Upstream::new(port);
        let resp = forward(
            &up,
            peer(),
            request("GET", "/v1/s", &[("host", "h")], Body::empty()),
        )
        .await;
        assert_eq!(resp.status(), 200);
        let mut body = resp.into_body();
        assert_eq!(next_data(&mut body).await, "data: one\n\n");

        let dropped = Instant::now();
        drop(body);
        let closed = timeout(Duration::from_secs(1), closed_rx)
            .await
            .expect("upstream connection still open 1 s after the client went away")
            .unwrap();
        assert!(closed.duration_since(dropped) < Duration::from_secs(1));
    }

    /// The client goes away before the upstream has answered at all (the handler future is
    /// dropped): the upstream connection closes too.
    #[tokio::test]
    async fn client_gone_before_headers_closes_upstream() {
        let (got_tx, got_rx) = oneshot::channel();
        let (closed_tx, closed_rx) = oneshot::channel();
        let port = raw_upstream(|mut s| async move {
            let _ = got_tx.send(());
            let _ = closed_tx.send(wait_closed(&mut s).await);
        })
        .await;
        let up = Upstream::new(port);
        let mut fut = Box::pin(forward(
            &up,
            peer(),
            request(
                "POST",
                "/v1/chat/completions",
                &[("host", "h")],
                Body::from("{}"),
            ),
        ));
        tokio::select! {
            _ = &mut fut => panic!("the upstream never answered, yet forward returned"),
            _ = got_rx => {}
        }
        let dropped = Instant::now();
        drop(fut);
        let closed = timeout(Duration::from_secs(1), closed_rx)
            .await
            .expect("upstream connection still open 1 s after the client went away")
            .unwrap();
        assert!(closed.duration_since(dropped) < Duration::from_secs(1));
    }

    /// Review Focus 1 end to end: through a real axum server, a TCP client that hangs up
    /// mid-stream closes the upstream connection.
    #[tokio::test]
    async fn client_disconnect_through_server_closes_upstream() {
        let (closed_tx, closed_rx) = oneshot::channel();
        let port = raw_upstream(|mut s| async move {
            s.write_all(SSE_HEAD).await.unwrap();
            write_chunk(&mut s, b"data: one\n\n").await;
            let _ = closed_tx.send(wait_closed(&mut s).await);
        })
        .await;
        let up = Upstream::new(port);
        let app = Router::new().fallback(
            move |ConnectInfo(peer): ConnectInfo<SocketAddr>, req: Request| {
                let up = up.clone();
                async move { forward(&up, peer, req).await }
            },
        );
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(
                listener,
                app.into_make_service_with_connect_info::<SocketAddr>(),
            )
            .await
            .unwrap();
        });

        let mut client = TcpStream::connect(addr).await.unwrap();
        client
            .write_all(b"GET /v1/s HTTP/1.1\r\nhost: lmw.test\r\n\r\n")
            .await
            .unwrap();
        let mut got = Vec::new();
        let mut buf = [0u8; 1024];
        timeout(Duration::from_secs(5), async {
            while !got.windows(9).any(|w| w == b"data: one") {
                let n = client.read(&mut buf).await.unwrap();
                assert!(n > 0, "server closed before the first frame");
                got.extend_from_slice(&buf[..n]);
            }
        })
        .await
        .unwrap_or_else(|_| {
            panic!(
                "no first frame within 5 s; got {:?}",
                String::from_utf8_lossy(&got)
            )
        });
        let dropped = Instant::now();
        drop(client);
        let closed = timeout(Duration::from_secs(1), closed_rx)
            .await
            .expect("upstream connection still open 1 s after the client hung up")
            .unwrap();
        assert!(closed.duration_since(dropped) < Duration::from_secs(1));
    }

    #[tokio::test]
    async fn unreachable_upstream_is_502_json() {
        let port = {
            let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            l.local_addr().unwrap().port()
        };
        let up = Upstream::new(port);
        let resp = forward(
            &up,
            peer(),
            request("GET", "/api/x", &[("host", "h")], Body::empty()),
        )
        .await;
        assert_eq!(resp.status(), 502);
        assert_eq!(resp.headers()["content-type"], "application/json");
        assert_eq!(
            body_bytes(resp).await,
            r#"{"detail":"LM Warden is starting or restarting"}"#
        );
    }

    const LARGE: u64 = 50 * 1024 * 1024;
    const CHUNK: u64 = 64 * 1024;
    const HOLD_LIMIT: u64 = 1024 * 1024;

    fn pattern(i: u64) -> u8 {
        (i % 251) as u8
    }

    /// Bytes the kernel holds on the test's loopback connection to `port`: the client
    /// socket's send queue plus the server socket's receive queue, from `/proc/net/tcp`
    /// (`tx_queue:rx_queue`, hex). Linux only; elsewhere the bound below is not checked.
    #[cfg(target_os = "linux")]
    fn kernel_queued(port: u16) -> u64 {
        let table = std::fs::read_to_string("/proc/net/tcp").unwrap();
        let port_of =
            |addr: &str| u16::from_str_radix(addr.rsplit(':').next().unwrap(), 16).unwrap();
        let mut queued = 0;
        for line in table.lines().skip(1) {
            let f: Vec<&str> = line.split_whitespace().collect();
            let (local, remote, state) = (port_of(f[1]), port_of(f[2]), f[3]);
            let (tx, rx) = f[4].split_once(':').unwrap();
            if remote == port && local != port {
                queued += u64::from_str_radix(tx, 16).unwrap();
            } else if local == port && state != "0A" {
                queued += u64::from_str_radix(rx, 16).unwrap();
            }
        }
        queued
    }

    /// A request body made on demand, 64 KiB at a time. Each time it is asked for more it
    /// records how far it is ahead of the upstream: what it has produced, less what the
    /// upstream has received and what sits in the kernel's socket queues in between. That is
    /// what the proxy holds (an overestimate: the upstream's own read buffer counts too).
    struct Generator {
        produced: u64,
        // Read only by the Linux /proc check.
        #[cfg_attr(not(target_os = "linux"), allow(dead_code))]
        port: u16,
        received: Arc<AtomicU64>,
        max_held: Arc<AtomicU64>,
    }

    impl http_body::Body for Generator {
        type Data = Bytes;
        type Error = Infallible;

        fn poll_frame(
            mut self: Pin<&mut Self>,
            _cx: &mut Context<'_>,
        ) -> Poll<Option<Result<Frame<Bytes>, Infallible>>> {
            if self.produced == LARGE {
                return Poll::Ready(None);
            }
            // Received first: bytes that move on while the kernel is read are counted twice
            // over (never missed), so the estimate errs high.
            let received = self.received.load(Ordering::SeqCst);
            #[cfg(target_os = "linux")]
            let kernel = kernel_queued(self.port);
            #[cfg(not(target_os = "linux"))]
            let kernel = 0;
            let held = self.produced.saturating_sub(received + kernel);
            self.max_held.fetch_max(held, Ordering::SeqCst);
            let start = self.produced;
            let n = CHUNK.min(LARGE - start);
            let data: Vec<u8> = (start..start + n).map(pattern).collect();
            self.produced += n;
            Poll::Ready(Some(Ok(Frame::data(Bytes::from(data)))))
        }
    }

    #[tokio::test]
    async fn large_body_streams() {
        let received = Arc::new(AtomicU64::new(0));
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let counter = received.clone();
        tokio::spawn(async move {
            let (stream, _) = listener.accept().await.unwrap();
            let svc = service_fn(move |req: hyper::Request<Incoming>| {
                let counter = counter.clone();
                async move {
                    let mut body = req.into_body();
                    let mut intact = true;
                    while let Some(frame) = body.frame().await {
                        if let Ok(data) = frame.unwrap().into_data() {
                            let start = counter.load(Ordering::SeqCst);
                            intact &= data
                                .iter()
                                .enumerate()
                                .all(|(k, b)| *b == pattern(start + k as u64));
                            counter.fetch_add(data.len() as u64, Ordering::SeqCst);
                        }
                    }
                    let summary = format!("{} {}", counter.load(Ordering::SeqCst), intact);
                    Ok::<_, Infallible>(hyper::Response::new(Full::new(Bytes::from(summary))))
                }
            });
            let _ = hyper::server::conn::http1::Builder::new()
                .serve_connection(TokioIo::new(stream), svc)
                .await;
        });

        let max_held = Arc::new(AtomicU64::new(0));
        let body = Generator {
            produced: 0,
            port,
            received: received.clone(),
            max_held: max_held.clone(),
        };
        let up = Upstream::new(port);
        let resp = forward(
            &up,
            peer(),
            request(
                "POST",
                "/v1/chat/completions",
                &[("host", "h"), ("content-length", &LARGE.to_string())],
                Body::new(body),
            ),
        )
        .await;
        assert_eq!(resp.status(), 200);
        assert_eq!(body_bytes(resp).await, format!("{LARGE} true"));
        let held = max_held.load(Ordering::SeqCst);
        if cfg!(target_os = "linux") {
            assert!(
                held <= HOLD_LIMIT,
                "the proxy held {held} bytes of the body"
            );
        }
    }

    /// Reads one request head, or `None` at EOF. Bodies here are empty or short and
    /// unread: the stale connection drops them with the socket.
    async fn read_head(stream: &mut TcpStream) -> Option<Vec<u8>> {
        let mut head = Vec::new();
        let mut byte = [0u8; 1];
        while !head.ends_with(b"\r\n\r\n") {
            match stream.read(&mut byte).await {
                Ok(0) | Err(_) => return None,
                Ok(_) => head.push(byte[0]),
            }
        }
        Some(head)
    }

    /// uvicorn's uncaught-exception path: Starlette's ServerErrorMiddleware sends a complete
    /// keep-alive 500 (no `Connection: close`), re-raises, and uvicorn then closes the
    /// transport. The upstream here answers the first connection's first request with that
    /// 500, then drops the socket on whatever arrives next, as uvicorn's close does to a
    /// request written in that window. Every later connection answers 200 and stays open.
    /// The request after the 500 must reach the app on a fresh connection, the stale one
    /// must get no second request, and a connection after a 200 is still reused.
    #[tokio::test]
    async fn no_reuse_after_a_5xx() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        // (connection index, request head) for every request head the upstream reads.
        let (tx, mut rx) = mpsc::unbounded_channel::<(usize, Vec<u8>)>();
        tokio::spawn(async move {
            for conn in 0..3usize {
                let (mut stream, _) = listener.accept().await.unwrap();
                let tx = tx.clone();
                tokio::spawn(async move {
                    while let Some(head) = read_head(&mut stream).await {
                        tx.send((conn, head)).unwrap();
                        if conn == 0 {
                            stream
                                .write_all(
                                    b"HTTP/1.1 500 Internal Server Error\r\n\
                                    content-type: text/plain\r\ncontent-length: 21\r\n\r\n\
                                    Internal Server Error",
                                )
                                .await
                                .unwrap();
                            // Hold the socket open until the next request (or the
                            // client's close), then drop it unanswered.
                            if read_head(&mut stream).await.is_some() {
                                tx.send((conn, b"STALE".to_vec())).unwrap();
                            }
                            return;
                        }
                        stream
                            .write_all(b"HTTP/1.1 200 OK\r\ncontent-length: 2\r\n\r\nok")
                            .await
                            .unwrap();
                    }
                });
            }
        });

        let up = Upstream::new(port);
        let send = |method: &str, body: &'static str| {
            let len = body.len().to_string();
            forward(
                &up,
                peer(),
                request(
                    method,
                    "/v1/chat/completions",
                    &[("host", "h"), ("content-length", &len)],
                    Body::from(body),
                ),
            )
        };

        let resp = send("POST", "{}").await;
        assert_eq!(resp.status(), 500);
        assert_eq!(body_bytes(resp).await, "Internal Server Error");

        let resp = send("POST", "{}").await;
        assert_eq!(resp.status(), 200, "the request after a 500 got {resp:?}");
        assert_eq!(body_bytes(resp).await, "ok");

        let resp = send("GET", "").await;
        assert_eq!(resp.status(), 200);
        assert_eq!(body_bytes(resp).await, "ok");

        let mut seen = Vec::new();
        while let Ok(Some((conn, head))) = timeout(Duration::from_millis(200), rx.recv()).await {
            seen.push((
                conn,
                String::from_utf8_lossy(&head)
                    .lines()
                    .next()
                    .unwrap_or("")
                    .to_string(),
            ));
        }
        let conns: Vec<usize> = seen.iter().map(|(c, _)| *c).collect();
        assert_eq!(conns, [0, 1, 1], "requests per connection: {seen:?}");
    }
}
