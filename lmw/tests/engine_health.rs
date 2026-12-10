//! The one engine health GET (`lmw::engine::health`): status and body, the bound, the path
//! and the proxy environment (ports of `tests/unit/runtime/test_watchdog_health_path.py`).

use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use lmw::engine::health::{self, ProbeError};
use lmw::engine::load::proxy::EnvSource;
use lmw::tls;
use rcgen::{BasicConstraints, CertificateParams, IsCa, Issuer, KeyPair};
use rustls::pki_types::{CertificateDer, PrivateKeyDer, PrivatePkcs8KeyDer};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};
use tokio_rustls::TlsAcceptor;

/// A server answering `status` and `body` to `/health` and 404 elsewhere.
async fn server(status: u16, body: &'static str) -> u16 {
    let app = axum::Router::new().route(
        "/health",
        axum::routing::get(move || async move {
            (axum::http::StatusCode::from_u16(status).unwrap(), body)
        }),
    );
    let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = l.local_addr().unwrap().port();
    tokio::spawn(async move { axum::serve(l, app).await.unwrap() });
    port
}

/// Serves one proxied request on `conn`: keeps the head, answers 200 `proxied`. With
/// `close_notify` false the stream is dropped as it is (a TLS stream then sends no
/// `close_notify`).
async fn serve_recording<S: AsyncRead + AsyncWrite + Unpin>(
    mut conn: S,
    seen: Arc<Mutex<Vec<String>>>,
    close_notify: bool,
) {
    let mut head = Vec::new();
    let mut buf = [0u8; 1024];
    while !head.windows(4).any(|w| w == b"\r\n\r\n") {
        match conn.read(&mut buf).await {
            Ok(0) | Err(_) => return,
            Ok(n) => head.extend_from_slice(&buf[..n]),
        }
    }
    seen.lock()
        .unwrap()
        .push(String::from_utf8_lossy(&head).into_owned());
    let _ = conn
        .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 7\r\nConnection: close\r\n\r\nproxied")
        .await;
    let _ = conn.flush().await;
    if close_notify {
        let _ = conn.shutdown().await;
    }
}

/// A recording proxy: keeps each request head, answers 200 `proxied`.
async fn recording_proxy() -> (u16, Arc<Mutex<Vec<String>>>) {
    let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = l.local_addr().unwrap().port();
    let seen = Arc::new(Mutex::new(Vec::new()));
    let s = Arc::clone(&seen);
    tokio::spawn(async move {
        loop {
            let Ok((conn, _)) = l.accept().await else {
                return;
            };
            tokio::spawn(serve_recording(conn, Arc::clone(&s), true));
        }
    });
    (port, seen)
}

/// A throwaway certificate and its private key (PKCS#8 DER).
struct Leaf {
    cert: CertificateDer<'static>,
    key: Vec<u8>,
}

/// The test CA: its key and certificate parameters, trusted once per test binary.
fn ca() -> &'static Issuer<'static, KeyPair> {
    static CA: OnceLock<Issuer<'static, KeyPair>> = OnceLock::new();
    CA.get_or_init(|| {
        let key = KeyPair::generate().unwrap();
        let mut params = CertificateParams::new(Vec::<String>::new()).unwrap();
        params.is_ca = IsCa::Ca(BasicConstraints::Unconstrained);
        let der = params.self_signed(&key).unwrap().der().clone();
        tls::trust_for_tests(der);
        Issuer::new(params, key)
    })
}

/// A leaf for `sans` signed by the trusted test CA.
fn leaf(sans: &[&str]) -> Leaf {
    let key = KeyPair::generate().unwrap();
    let params =
        CertificateParams::new(sans.iter().map(|s| s.to_string()).collect::<Vec<_>>()).unwrap();
    let cert = params.signed_by(&key, ca()).unwrap();
    Leaf {
        cert: cert.der().clone(),
        key: key.serialize_der(),
    }
}

/// A leaf for 127.0.0.1 signed by no trusted CA.
fn self_signed_leaf() -> Leaf {
    let key = KeyPair::generate().unwrap();
    let params = CertificateParams::new(vec!["127.0.0.1".to_string()]).unwrap();
    let cert = params.self_signed(&key).unwrap();
    Leaf {
        cert: cert.der().clone(),
        key: key.serialize_der(),
    }
}

/// `recording_proxy` behind TLS with `leaf`.
async fn tls_recording_proxy(leaf: Leaf, close_notify: bool) -> (u16, Arc<Mutex<Vec<String>>>) {
    let config = rustls::ServerConfig::builder_with_provider(tls::provider())
        .with_safe_default_protocol_versions()
        .unwrap()
        .with_no_client_auth()
        .with_single_cert(
            vec![leaf.cert],
            PrivateKeyDer::Pkcs8(PrivatePkcs8KeyDer::from(leaf.key)),
        )
        .unwrap();
    let acceptor = TlsAcceptor::from(Arc::new(config));
    let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = l.local_addr().unwrap().port();
    let seen = Arc::new(Mutex::new(Vec::new()));
    let s = Arc::clone(&seen);
    tokio::spawn(async move {
        loop {
            let Ok((tcp, _)) = l.accept().await else {
                return;
            };
            let acceptor = acceptor.clone();
            let s = Arc::clone(&s);
            tokio::spawn(async move {
                // A client that refuses the certificate makes this fail; nothing to serve.
                if let Ok(tls) = acceptor.accept(tcp).await {
                    serve_recording(tls, s, close_notify).await;
                }
            });
        }
    });
    (port, seen)
}

const T: Duration = Duration::from_secs(5);

#[tokio::test]
async fn connect_refused_is_connect_error() {
    let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = l.local_addr().unwrap().port();
    drop(l);
    let r = health::get("127.0.0.1", port, "/health", &EnvSource::fixed(&[]), T).await;
    assert!(matches!(r, Err(ProbeError::Connect(_))), "{r:?}");
    assert!(health::detail(&r).starts_with("ConnectError: "));
}

#[tokio::test]
async fn probe_times_out_at_bound() {
    let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = l.local_addr().unwrap().port();
    tokio::spawn(async move {
        let mut held = Vec::new();
        while let Ok((c, _)) = l.accept().await {
            held.push(c);
        }
    });
    let t = Instant::now();
    let r = health::get(
        "127.0.0.1",
        port,
        "/health",
        &EnvSource::fixed(&[]),
        Duration::from_millis(300),
    )
    .await;
    assert_eq!(r, Err(ProbeError::ReadTimeout));
    assert!(t.elapsed() < Duration::from_secs(1));
    assert!(health::detail(&r).starts_with("ReadTimeout: "));
}

#[tokio::test]
async fn probe_uses_given_path() {
    let port = server(200, "OK").await;
    let env = EnvSource::fixed(&[]);
    let r = health::get("127.0.0.1", port, "/health", &env, T).await;
    assert_eq!(health::detail(&r), "HTTP 200: OK");
}

#[tokio::test]
async fn probe_given_path_404_is_unhealthy() {
    let port = server(200, "OK").await;
    let r = health::get("127.0.0.1", port, "/v1/models", &EnvSource::fixed(&[]), T).await;
    let (status, _) = r.as_ref().unwrap();
    assert_eq!(*status, 404);
    assert!(health::detail(&r).starts_with("HTTP 404: "));
}

#[tokio::test]
async fn a_500_carries_its_body_in_the_detail() {
    let port = server(500, "dead").await;
    let r = health::get("127.0.0.1", port, "/health", &EnvSource::fixed(&[]), T).await;
    assert_eq!(health::detail(&r), "HTTP 500: dead");
}

#[tokio::test]
async fn probe_honours_proxy_env() {
    let (proxy, seen) = recording_proxy().await;
    let url = format!("http://127.0.0.1:{proxy}");
    let port = server(200, "direct").await;

    let env = EnvSource::fixed(&[("HTTP_PROXY", &url)]);
    let r = health::get("127.0.0.1", port, "/health", &env, T).await;
    assert_eq!(health::detail(&r), "HTTP 200: proxied");
    let head = seen.lock().unwrap().first().cloned().expect("proxy asked");
    assert!(
        head.starts_with(&format!("GET http://127.0.0.1:{port}/health HTTP/1.1\r\n")),
        "{head}"
    );

    seen.lock().unwrap().clear();
    let env = EnvSource::fixed(&[("HTTP_PROXY", &url), ("NO_PROXY", "127.0.0.1")]);
    let r = health::get("127.0.0.1", port, "/health", &env, T).await;
    assert_eq!(health::detail(&r), "HTTP 200: direct");
    assert!(seen.lock().unwrap().is_empty());
}

#[tokio::test]
async fn an_https_proxy_is_used_over_tls() {
    ca();
    let (proxy, seen) = tls_recording_proxy(leaf(&["127.0.0.1", "localhost"]), true).await;
    let port = server(200, "direct").await;
    let env = EnvSource::fixed(&[("HTTP_PROXY", &format!("https://127.0.0.1:{proxy}"))]);
    let r = health::get("127.0.0.1", port, "/health", &env, T).await;
    assert_eq!(health::detail(&r), "HTTP 200: proxied");
    let head = seen.lock().unwrap().first().cloned().expect("proxy asked");
    assert!(
        head.starts_with(&format!("GET http://127.0.0.1:{port}/health HTTP/1.1\r\n")),
        "{head}"
    );
    assert!(health::proxy_unusable(&env, "127.0.0.1", port).is_none());
}

#[tokio::test]
async fn an_https_proxy_gets_proxy_authorization() {
    ca();
    let (proxy, seen) = tls_recording_proxy(leaf(&["127.0.0.1", "localhost"]), true).await;
    let env = EnvSource::fixed(&[("HTTP_PROXY", &format!("https://user:pw@127.0.0.1:{proxy}"))]);
    let r = health::get("127.0.0.1", 9, "/health", &env, T).await;
    assert_eq!(health::detail(&r), "HTTP 200: proxied");
    let head = seen.lock().unwrap().first().cloned().expect("proxy asked");
    assert!(
        head.to_ascii_lowercase()
            .contains("proxy-authorization: basic dxnlcjpwdw=="),
        "{head}"
    );
    assert!(head.contains("dXNlcjpwdw=="), "{head}");
}

#[tokio::test]
async fn an_untrusted_https_proxy_is_a_proxy_error() {
    ca();
    let (proxy, seen) = tls_recording_proxy(self_signed_leaf(), true).await;
    let env = EnvSource::fixed(&[("HTTP_PROXY", &format!("https://127.0.0.1:{proxy}"))]);
    let r = health::get("127.0.0.1", 9, "/health", &env, T).await;
    let Err(ProbeError::Proxy(m)) = &r else {
        panic!("{r:?}")
    };
    assert!(m.contains("invalid peer certificate"), "{m}");
    let d = health::detail(&r);
    assert!(d.starts_with("ProxyError: "), "{d}");
    assert!(seen.lock().unwrap().is_empty());
}

#[tokio::test]
async fn a_wrong_name_https_proxy_is_a_proxy_error() {
    ca();
    let (proxy, seen) = tls_recording_proxy(leaf(&["other.test"]), true).await;
    let env = EnvSource::fixed(&[("HTTP_PROXY", &format!("https://127.0.0.1:{proxy}"))]);
    let r = health::get("127.0.0.1", 9, "/health", &env, T).await;
    let Err(ProbeError::Proxy(m)) = &r else {
        panic!("{r:?}")
    };
    assert!(m.contains("invalid peer certificate"), "{m}");
    assert!(seen.lock().unwrap().is_empty());
}

#[tokio::test]
async fn a_stalled_tls_handshake_is_a_connect_timeout() {
    let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = l.local_addr().unwrap().port();
    tokio::spawn(async move {
        let mut held = Vec::new();
        while let Ok((c, _)) = l.accept().await {
            held.push(c);
        }
    });
    let env = EnvSource::fixed(&[("HTTP_PROXY", &format!("https://127.0.0.1:{port}"))]);
    let t = Instant::now();
    let r = health::get("127.0.0.1", 9, "/health", &env, Duration::from_millis(300)).await;
    assert_eq!(r, Err(ProbeError::ConnectTimeout));
    assert!(t.elapsed() < Duration::from_secs(2));
}

#[tokio::test]
async fn an_https_proxy_closing_without_close_notify_still_answers() {
    ca();
    let (proxy, _) = tls_recording_proxy(leaf(&["127.0.0.1", "localhost"]), false).await;
    let env = EnvSource::fixed(&[("HTTP_PROXY", &format!("https://127.0.0.1:{proxy}"))]);
    let r = health::get("127.0.0.1", 9, "/health", &env, T).await;
    assert_eq!(health::detail(&r), "HTTP 200: proxied");
}

#[tokio::test]
async fn https_proxy_is_usable_malformed_is_not() {
    let usable = EnvSource::fixed(&[("HTTP_PROXY", "https://127.0.0.1:1")]);
    assert!(health::proxy_unusable(&usable, "127.0.0.1", 9).is_none());
    for bad in ["socks5://127.0.0.1:1", "ftp://x"] {
        let env = EnvSource::fixed(&[("HTTP_PROXY", bad)]);
        assert!(
            health::proxy_unusable(&env, "127.0.0.1", 9).is_some(),
            "{bad}"
        );
    }
    assert!(health::proxy_unusable(&EnvSource::fixed(&[]), "127.0.0.1", 9).is_none());
}
