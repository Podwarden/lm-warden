//! A fake Docker daemon on a temporary unix socket, a loopback TCP port, or a loopback TLS
//! port, for `lmw`'s own tests (unit tests and,
//! through the `test-support` feature, `tests/docker_golden.rs`); never in a release build.
//!
//! It records every request as `tests/fakes/fake_docker.py` does (`{"method", "path",
//! "query", "headers", "body"}`: the path as sent, the query as decoded `[key, value]` pairs
//! in order, `Content-Type` when there is a body and `X-Registry-Auth` when sent, the body
//! as JSON when it is JSON and parses, else text, else `null`) and answers each one from a
//! handler. [`FakeDaemon::replay`] answers the `n`-th request with the `n`-th recorded
//! answer of a golden trace (`tests/fixtures/docker_driver/expected/*.json`), so the trace
//! docker-py produced against the Python fake is replayed byte for byte, without Python.

use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use rustls::pki_types::{CertificateDer, PrivateKeyDer};
use rustls::server::WebPkiClientVerifier;
use rustls::RootCertStore;
use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt, BufReader};
use tokio::net::{TcpListener, UnixListener};
use tokio::sync::Notify;
use tokio::task::JoinSet;
use tokio_rustls::TlsAcceptor;

/// What the fake answers.
#[derive(Debug, Clone)]
pub enum Reply {
    /// A status and a JSON body.
    Json(u16, Value),
    /// A status and no body.
    Empty(u16),
    /// A chunked body, one chunk per item (a pull's progress, a log stream's frames).
    Chunks(u16, Vec<Vec<u8>>),
    /// A chunked head and these chunks, then the answer stays open (a following log).
    ChunksThenHold(u16, Vec<Vec<u8>>),
    /// The inner reply after a pause.
    After(Duration, Box<Reply>),
    /// The connection is closed without an answer.
    Drop,
}

impl Reply {
    /// The answer a golden trace recorded (`response` of one request).
    pub fn from_recorded(resp: &Value) -> Reply {
        let status = resp["status"].as_u64().unwrap_or(500) as u16;
        let reply = if let Some(frames) = resp.get("frames").and_then(Value::as_array) {
            Reply::Chunks(
                status,
                frames
                    .iter()
                    .map(|f| {
                        frame(
                            f[0].as_u64().unwrap_or(1) as u8,
                            f[1].as_str().unwrap_or("").as_bytes(),
                        )
                    })
                    .collect(),
            )
        } else if let Some(chunks) = resp.get("chunks").and_then(Value::as_array) {
            Reply::Chunks(
                status,
                chunks
                    .iter()
                    .map(|c| c.as_str().unwrap_or("").as_bytes().to_vec())
                    .collect(),
            )
        } else {
            match &resp["body"] {
                Value::Null => Reply::Empty(status),
                body => Reply::Json(status, body.clone()),
            }
        };
        match resp.get("delay_s").and_then(Value::as_f64) {
            Some(d) if d > 0.0 => Reply::After(Duration::from_secs_f64(d), Box::new(reply)),
            _ => reply,
        }
    }
}

/// One multiplexed log frame: stream type, three zero bytes, big-endian length, payload.
pub fn frame(stream: u8, payload: &[u8]) -> Vec<u8> {
    let mut out = vec![stream, 0, 0, 0];
    out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
    out.extend_from_slice(payload);
    out
}

/// Where the fake listens.
pub enum Listen {
    /// A unix socket in a temporary directory.
    Unix,
    /// Plain TCP on `127.0.0.1`, an ephemeral port.
    Tcp,
    /// TLS on `127.0.0.1`, an ephemeral port.
    Tls(TlsListen),
}

/// The server side of a [`Listen::Tls`].
pub struct TlsListen {
    pub chain: Vec<CertificateDer<'static>>,
    pub key: PrivateKeyDer<'static>,
    /// `Some`: a client certificate issued by this CA is required.
    pub client_ca: Option<CertificateDer<'static>>,
}

/// Every request's headers (names lowercased), in arrival order.
type SeenHeaders = Arc<Mutex<Vec<Vec<(String, String)>>>>;

type Handler = Arc<dyn Fn(usize, &Value) -> Reply + Send + Sync>;

/// Whether a chunked answer ends or stays open.
enum Kind {
    End,
    Hold,
}

/// A fake daemon; dropping it (or [`shutdown`](Self::shutdown)) closes the socket and every
/// open connection.
pub struct FakeDaemon {
    dir: PathBuf,
    path: PathBuf,
    addr: Option<SocketAddr>,
    seen: Arc<Mutex<Vec<Value>>>,
    /// Every request's headers (names lowercased), in arrival order.
    seen_headers: SeenHeaders,
    changed: Arc<Notify>,
    tasks: Option<JoinSet<()>>,
}

impl FakeDaemon {
    /// A daemon on a unix socket answering request `n` (counted from 0, in arrival order)
    /// with `handler(n, &request)`.
    pub async fn start(handler: impl Fn(usize, &Value) -> Reply + Send + Sync + 'static) -> Self {
        Self::start_on(Listen::Unix, handler).await
    }

    /// As [`start`](Self::start), listening as `listen` says.
    pub async fn start_on(
        listen: Listen,
        handler: impl Fn(usize, &Value) -> Reply + Send + Sync + 'static,
    ) -> Self {
        let dir = short_dir();
        let path = dir.join("d.sock");
        let seen = Arc::new(Mutex::new(Vec::new()));
        let seen_headers = Arc::new(Mutex::new(Vec::new()));
        let changed = Arc::new(Notify::new());
        let handler: Handler = Arc::new(handler);
        let rec = Rec {
            seen: Arc::clone(&seen),
            headers: Arc::clone(&seen_headers),
            note: Arc::clone(&changed),
            handler,
        };
        let mut tasks = JoinSet::new();
        let mut addr = None;
        match listen {
            Listen::Unix => {
                let listener = UnixListener::bind(&path).expect("binding the fake daemon");
                tasks.spawn(async move {
                    let mut conns = JoinSet::new();
                    loop {
                        let Ok((stream, _)) = listener.accept().await else {
                            return;
                        };
                        let rec = rec.clone();
                        conns.spawn(async move { serve(stream, rec).await });
                    }
                });
            }
            Listen::Tcp | Listen::Tls(_) => {
                let acceptor = match &listen {
                    Listen::Tls(t) => Some(acceptor(t)),
                    _ => None,
                };
                let listener = TcpListener::bind("127.0.0.1:0")
                    .await
                    .expect("binding the fake daemon");
                addr = Some(listener.local_addr().expect("the fake daemon's address"));
                tasks.spawn(async move {
                    let mut conns = JoinSet::new();
                    loop {
                        let Ok((stream, _)) = listener.accept().await else {
                            return;
                        };
                        let rec = rec.clone();
                        let acceptor = acceptor.clone();
                        conns.spawn(async move {
                            match acceptor {
                                // A client that refuses the certificate (or presents none)
                                // fails the handshake: nothing to serve then.
                                Some(a) => {
                                    if let Ok(tls) = a.accept(stream).await {
                                        serve(tls, rec).await;
                                    }
                                }
                                None => serve(stream, rec).await,
                            }
                        });
                    }
                });
            }
        }
        FakeDaemon {
            dir,
            path,
            addr,
            seen,
            seen_headers,
            changed,
            tasks: Some(tasks),
        }
    }

    /// A daemon that replays a golden trace: request `n` gets `requests[n]["response"]`
    /// when its method and path match `requests[n]`'s; anything else (a different request
    /// or one past the end) gets `599 {"message": "unexpected request"}`.
    pub async fn replay(requests: Vec<Value>) -> Self {
        Self::replay_on(Listen::Unix, requests).await
    }

    /// As [`replay`](Self::replay), listening as `listen` says.
    pub async fn replay_on(listen: Listen, requests: Vec<Value>) -> Self {
        Self::start_on(listen, move |n, req| match requests.get(n) {
            Some(want) if want["method"] == req["method"] && want["path"] == req["path"] => {
                Reply::from_recorded(&want["response"])
            }
            _ => Reply::Json(599, json!({"message": "unexpected request"})),
        })
        .await
    }

    /// The socket path.
    pub fn socket(&self) -> &Path {
        &self.path
    }

    /// The `DOCKER_HOST` that reaches this daemon: `unix://<path>` or `tcp://127.0.0.1:<port>`
    /// (also for a TLS listener; the caller picks the scheme and name it needs).
    pub fn docker_host(&self) -> String {
        match self.addr {
            Some(a) => format!("tcp://{a}"),
            None => format!("unix://{}", self.path.display()),
        }
    }

    /// The TCP address, for a TCP or TLS listener.
    pub fn addr(&self) -> Option<SocketAddr> {
        self.addr
    }

    /// The value of header `name` (case-insensitive) of each request that has it, in
    /// arrival order. Kept out of [`requests`](Self::requests) so goldens compare unchanged.
    pub fn header_values(&self, name: &str) -> Vec<String> {
        let name = name.to_ascii_lowercase();
        self.seen_headers
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .filter_map(|hs| hs.iter().find(|(k, _)| *k == name).map(|(_, v)| v.clone()))
            .collect()
    }

    /// The requests so far, in arrival order.
    pub fn requests(&self) -> Vec<Value> {
        self.seen.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// Waits up to `limit` for `pred` over the requests; whether it held.
    pub async fn wait_until(&self, limit: Duration, pred: impl Fn(&[Value]) -> bool) -> bool {
        let deadline = tokio::time::Instant::now() + limit;
        loop {
            let notified = self.changed.notified();
            if pred(&self.requests()) {
                return true;
            }
            if tokio::time::timeout_at(deadline, notified).await.is_err() {
                return pred(&self.requests());
            }
        }
    }

    /// The daemon goes away: the listener is dropped (and the socket file removed) and every
    /// open connection dropped.
    pub fn shutdown(&mut self) {
        if let Some(mut tasks) = self.tasks.take() {
            tasks.abort_all();
        }
        let _ = std::fs::remove_file(&self.path);
    }
}

impl Drop for FakeDaemon {
    fn drop(&mut self) {
        self.shutdown();
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

/// What a connection task needs.
#[derive(Clone)]
struct Rec {
    seen: Arc<Mutex<Vec<Value>>>,
    headers: SeenHeaders,
    note: Arc<Notify>,
    handler: Handler,
}

/// The TLS acceptor for `t`: aws-lc-rs, TLS 1.2 and 1.3, a client certificate required when
/// `client_ca` is set.
fn acceptor(t: &TlsListen) -> TlsAcceptor {
    let provider = crate::tls::provider();
    let builder = rustls::ServerConfig::builder_with_provider(Arc::clone(&provider))
        .with_safe_default_protocol_versions()
        .expect("aws-lc-rs supports the safe default protocol versions");
    let builder = match &t.client_ca {
        Some(ca) => {
            let mut roots = RootCertStore::empty();
            roots.add(ca.clone()).expect("the client CA parses");
            let verifier = WebPkiClientVerifier::builder_with_provider(Arc::new(roots), provider)
                .build()
                .expect("a client verifier");
            builder.with_client_cert_verifier(verifier)
        }
        None => builder.with_no_client_auth(),
    };
    let config = builder
        .with_single_cert(t.chain.clone(), t.key.clone_key())
        .expect("the fake daemon's certificate and key");
    TlsAcceptor::from(Arc::new(config))
}

/// A new, short directory for the socket (macOS caps a unix socket path at 104 bytes, more
/// than its `TMPDIR` leaves room for).
fn short_dir() -> PathBuf {
    use std::sync::atomic::{AtomicUsize, Ordering};
    static N: AtomicUsize = AtomicUsize::new(0);
    let tmp = std::env::temp_dir();
    let base = if tmp.as_os_str().len() > 60 {
        PathBuf::from("/tmp")
    } else {
        tmp
    };
    loop {
        let n = N.fetch_add(1, Ordering::Relaxed);
        let dir = base.join(format!("lmw-fdk-{}-{n}", std::process::id()));
        match std::fs::create_dir(&dir) {
            Ok(()) => return dir,
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => panic!("a directory for the fake daemon: {e}"),
        }
    }
}

/// `urllib.parse.unquote_plus`, as `parse_qsl` decodes a query part.
fn unquote_plus(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        match b[i] {
            b'+' => out.push(b' '),
            b'%' if i + 2 < b.len() => match std::str::from_utf8(&b[i + 1..i + 3])
                .ok()
                .and_then(|h| u8::from_str_radix(h, 16).ok())
            {
                Some(v) => {
                    out.push(v);
                    i += 2;
                }
                None => out.push(b'%'),
            },
            c => out.push(c),
        }
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

async fn serve<S: AsyncRead + AsyncWrite + Unpin>(stream: S, rec: Rec) {
    let Rec {
        seen: rec_seen,
        headers: rec_headers,
        note,
        handler,
    } = rec;
    let mut s = BufReader::new(stream);
    let mut line = String::new();
    if s.read_line(&mut line).await.unwrap_or(0) == 0 {
        return;
    }
    let mut parts = line.trim_end().split(' ');
    let method = parts.next().unwrap_or("").to_string();
    let target = parts.next().unwrap_or("").to_string();
    let mut headers: Vec<(String, String)> = Vec::new();
    loop {
        let mut h = String::new();
        if s.read_line(&mut h).await.unwrap_or(0) == 0 {
            return;
        }
        let h = h.trim_end();
        if h.is_empty() {
            break;
        }
        if let Some((k, v)) = h.split_once(':') {
            headers.push((k.trim().to_ascii_lowercase(), v.trim().to_string()));
        }
    }
    let header = |name: &str| {
        headers
            .iter()
            .find(|(k, _)| k == name)
            .map(|(_, v)| v.clone())
    };
    let len: usize = header("content-length")
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    let mut raw = vec![0u8; len];
    if s.read_exact(&mut raw).await.is_err() {
        return;
    }
    let (path, query) = target.split_once('?').unwrap_or((target.as_str(), ""));
    let query: Vec<Value> = query
        .split('&')
        .filter(|p| !p.is_empty())
        .map(|p| {
            let (k, v) = p.split_once('=').unwrap_or((p, ""));
            json!([unquote_plus(k), unquote_plus(v)])
        })
        .collect();
    let mut recorded_headers = serde_json::Map::new();
    let ctype = header("content-type");
    if !raw.is_empty() {
        if let Some(ct) = &ctype {
            recorded_headers.insert("Content-Type".into(), Value::String(ct.clone()));
        }
    }
    if let Some(a) = header("x-registry-auth") {
        recorded_headers.insert("X-Registry-Auth".into(), Value::String(a));
    }
    let body = if raw.is_empty() {
        Value::Null
    } else {
        let text = String::from_utf8_lossy(&raw).into_owned();
        if ctype.as_deref().is_some_and(|c| c.contains("json")) {
            serde_json::from_slice(&raw).unwrap_or(Value::String(text))
        } else {
            Value::String(text)
        }
    };
    let req = json!({
        "method": method,
        "path": path,
        "query": query,
        "headers": recorded_headers,
        "body": body,
    });
    rec_headers
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push(headers.clone());
    let n = {
        let mut g = rec_seen.lock().unwrap_or_else(|e| e.into_inner());
        g.push(req.clone());
        g.len() - 1
    };
    note.notify_waiters();
    let mut reply = handler(n, &req);
    while let Reply::After(pause, inner) = reply {
        tokio::time::sleep(pause).await;
        reply = *inner;
    }
    let mut s = s.into_inner();
    let reply_kind = if matches!(reply, Reply::ChunksThenHold(..)) {
        Kind::Hold
    } else {
        Kind::End
    };
    let head = |status: u16, extra: &str| {
        format!("HTTP/1.1 {status} X\r\nApi-Version: 1.44\r\n{extra}Connection: close\r\n\r\n")
    };
    match reply {
        Reply::After(..) => unreachable!(),
        Reply::Drop => return,
        Reply::Json(status, v) => {
            let body = v.to_string();
            let h = head(
                status,
                &format!(
                    "Content-Type: application/json\r\nContent-Length: {}\r\n",
                    body.len()
                ),
            );
            let _ = s.write_all(h.as_bytes()).await;
            let _ = s.write_all(body.as_bytes()).await;
        }
        Reply::Empty(status) => {
            let _ = s
                .write_all(head(status, "Content-Length: 0\r\n").as_bytes())
                .await;
        }
        Reply::Chunks(status, chunks) | Reply::ChunksThenHold(status, chunks) => {
            let hold = matches!(reply_kind, Kind::Hold);
            let h = head(status, "Transfer-Encoding: chunked\r\n");
            if s.write_all(h.as_bytes()).await.is_err() {
                return;
            }
            for c in chunks {
                if c.is_empty() {
                    continue;
                }
                let mut out = format!("{:x}\r\n", c.len()).into_bytes();
                out.extend_from_slice(&c);
                out.extend_from_slice(b"\r\n");
                if s.write_all(&out).await.is_err() || s.flush().await.is_err() {
                    return;
                }
            }
            if hold {
                // Open until the daemon shuts down (the task is aborted).
                std::future::pending::<()>().await;
            }
            let _ = s.write_all(b"0\r\n\r\n").await;
        }
    }
    let _ = s.flush().await;
    let _ = s.shutdown().await;
}
