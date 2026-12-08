//! The one engine health GET (`lmw::engine::health`): status and body, the bound, the path
//! and the proxy environment (ports of `tests/unit/runtime/test_watchdog_health_path.py`).

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use lmw::engine::health::{self, ProbeError};
use lmw::engine::load::proxy::EnvSource;
use tokio::io::{AsyncReadExt, AsyncWriteExt};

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

/// A recording proxy: keeps each request head, answers 200 `proxied`.
async fn recording_proxy() -> (u16, Arc<Mutex<Vec<String>>>) {
    let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = l.local_addr().unwrap().port();
    let seen = Arc::new(Mutex::new(Vec::new()));
    let s = Arc::clone(&seen);
    tokio::spawn(async move {
        loop {
            let Ok((mut conn, _)) = l.accept().await else {
                return;
            };
            let s = Arc::clone(&s);
            tokio::spawn(async move {
                let mut head = Vec::new();
                let mut buf = [0u8; 1024];
                while !head.windows(4).any(|w| w == b"\r\n\r\n") {
                    match conn.read(&mut buf).await {
                        Ok(0) | Err(_) => return,
                        Ok(n) => head.extend_from_slice(&buf[..n]),
                    }
                }
                s.lock()
                    .unwrap()
                    .push(String::from_utf8_lossy(&head).into_owned());
                let _ = conn
                    .write_all(
                        b"HTTP/1.1 200 OK\r\nContent-Length: 7\r\nConnection: close\r\n\r\nproxied",
                    )
                    .await;
                let _ = conn.shutdown().await;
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
async fn an_https_proxy_is_a_proxy_error_and_unusable() {
    let env = EnvSource::fixed(&[("HTTP_PROXY", "https://127.0.0.1:1")]);
    let r = health::get("127.0.0.1", 9, "/health", &env, T).await;
    assert!(matches!(r, Err(ProbeError::Proxy(_))), "{r:?}");
    assert!(health::proxy_unusable(&env, "127.0.0.1", 9).is_some());
    assert!(health::proxy_unusable(&EnvSource::fixed(&[]), "127.0.0.1", 9).is_none());
}
