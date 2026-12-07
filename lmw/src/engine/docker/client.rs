//! A Docker Engine API client over the daemon's unix socket: the requests docker-py 7.1.0
//! sends for `DockerSocketDriver` (method, path, query pairs in docker-py's order, JSON
//! body), as recorded in `tests/fixtures/docker_driver/expected/*.json`.
//!
//! - **Version:** one unprefixed `GET /version` per client (clones share it); every other
//!   path is `/v<ApiVersion>/...`, the version the daemon reports, as docker-py's
//!   `version=None` negotiates. A failed negotiation is not cached.
//! - **Transport:** a fresh HTTP/1.1 connection per request (hyper's low-level client),
//!   `Host: localhost` as docker-py's `http+docker://localhost` base; a following logs
//!   request holds its own connection for as long as its stream lives.
//! - **Encoding:** path parts quoted as `urllib.parse.quote(safe="/:")`, query pairs as
//!   requests' `urlencode` (`quote_plus`); booleans as docker-py spells them (`True`/`False`,
//!   `0`/`1` on `/logs`). Bodies are the caller's `serde_json::Value`, sent as
//!   `application/json`; the other requests have no body.
//! - **Errors:** a status of 400 or more is [`DockerError::Api`] with the daemon's JSON
//!   `message` (or the body text, stripped, when it is not JSON), as docker-py's
//!   `APIError.explanation`; 3xx (a stop on a stopped container answers 304) is success.
//! - **Timeouts:** as docker-py's default of 60 s (injectable): every request, its error or
//!   answer body included, and the version negotiation give up after it with a `Protocol`
//!   "timed out" error; `stop` gets `t` more; `wait`, the image pull and a logs body are
//!   unbounded (docker-py's `timeout=None` and its disabled socket timeout on a stream).

use std::fmt;
use std::future::Future;
use std::io;
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::Duration;

use bytes::BytesMut;
use futures_core::Stream;
use http_body_util::{BodyExt, Full};
use hyper::body::{Body, Bytes, Incoming};
use hyper::{Method, Request, Response};
use hyper_util::rt::TokioIo;
use serde_json::Value;
use tokio::net::UnixStream;
use tokio::sync::OnceCell;

/// The socket docker (and docker-py) use when `DOCKER_HOST` is unset.
const DEFAULT_SOCKET: &str = "/var/run/docker.sock";

/// docker-py's default request timeout (`DEFAULT_TIMEOUT_SECONDS`).
const DEFAULT_TIMEOUT: Duration = Duration::from_secs(60);

/// Where the daemon listens. Only a unix socket: any other `DOCKER_HOST` stays on Python's
/// driver (`VW_ENGINE_SPAWN=python`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DockerHost {
    Unix(PathBuf),
}

impl DockerHost {
    /// From the value of `DOCKER_HOST`: unset or empty (and a bare `unix://`, as docker-py's
    /// `parse_host`) is `/var/run/docker.sock`, `unix://<path>` is that path, and anything
    /// else is the spawn error text the Global Constraints fix.
    pub fn from_env(value: Option<&str>) -> Result<DockerHost, String> {
        match value {
            None | Some("") | Some("unix://") => {
                Ok(DockerHost::Unix(PathBuf::from(DEFAULT_SOCKET)))
            }
            Some(v) => match v.strip_prefix("unix://") {
                Some(path) => Ok(DockerHost::Unix(PathBuf::from(path))),
                None => Err(format!(
                    "lmw supports only unix:// DOCKER_HOST; set VW_ENGINE_SPAWN=python to use {v}"
                )),
            },
        }
    }
}

/// Why a Docker request failed.
#[derive(Debug)]
pub enum DockerError {
    /// The socket could not be reached (`ENOENT`, `EACCES`, ...).
    Connect(io::Error),
    /// The daemon answered 4xx or 5xx; `message` is its JSON `message`.
    Api { status: u16, message: String },
    /// The connection broke mid-request, or an answer could not be read or parsed.
    Protocol(String),
}

impl fmt::Display for DockerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DockerError::Connect(e) => write!(f, "docker: cannot connect: {e}"),
            DockerError::Api { status, message } => write!(f, "docker: {status} {message}"),
            DockerError::Protocol(m) => write!(f, "docker: {m}"),
        }
    }
}

impl std::error::Error for DockerError {}

fn protocol(e: impl fmt::Display) -> DockerError {
    DockerError::Protocol(e.to_string())
}

/// `urllib.parse.quote`'s always-safe set (letters, digits, `_.-~`) plus `extra`.
fn quote(s: &str, extra: &[u8], plus_for_space: bool) -> String {
    let mut out = String::with_capacity(s.len());
    for &b in s.as_bytes() {
        if b.is_ascii_alphanumeric() || b"_.-~".contains(&b) || extra.contains(&b) {
            out.push(b as char);
        } else if b == b' ' && plus_for_space {
            out.push('+');
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

/// A path part as docker-py's `_url` quotes it: `quote(arg, safe="/:")`.
fn path_part(s: &str) -> String {
    quote(s, b"/:", false)
}

/// Query pairs in the given order, as requests' `urlencode` (`quote_plus`, `safe=""`).
fn query_string(pairs: &[(&str, String)]) -> String {
    pairs
        .iter()
        .map(|(k, v)| format!("{}={}", quote(k, b"", true), quote(v, b"", true)))
        .collect::<Vec<_>>()
        .join("&")
}

/// Python's `str(bool)`, how requests spells a boolean query value.
fn py_bool(b: bool) -> String {
    if b { "True" } else { "False" }.to_string()
}

/// A Docker Engine API client. Cheap to clone; clones share the negotiated API version.
#[derive(Clone)]
pub struct DockerClient {
    inner: Arc<Inner>,
}

struct Inner {
    host: DockerHost,
    version: OnceCell<String>,
    timeout: Duration,
}

impl DockerClient {
    /// A client with docker-py's default request timeout (60 s).
    pub fn new(host: DockerHost) -> Self {
        Self::with_timeout(host, DEFAULT_TIMEOUT)
    }

    /// A client whose bounded requests give up after `timeout` (tests inject a short one).
    pub fn with_timeout(host: DockerHost, timeout: Duration) -> Self {
        DockerClient {
            inner: Arc::new(Inner {
                host,
                version: OnceCell::new(),
                timeout,
            }),
        }
    }

    /// Where the daemon listens.
    pub fn host(&self) -> &DockerHost {
        &self.inner.host
    }

    /// The daemon's `ApiVersion`, from one `GET /version` shared by every clone (concurrent
    /// first callers wait for the same request), bounded by the timeout; retried on the next
    /// call if it failed or timed out.
    pub async fn api_version(&self) -> Result<String, DockerError> {
        let limit = Some(self.inner.timeout);
        let v = self
            .inner
            .version
            .get_or_try_init(|| {
                bounded(limit, "GET /version", async {
                    let resp = check(
                        self.send(Method::GET, "/version".to_string(), None, &[])
                            .await?,
                    )
                    .await?;
                    let v = json_body(resp).await?;
                    match v.get("ApiVersion").and_then(Value::as_str) {
                        Some(api) => Ok(api.to_string()),
                        None => Err(DockerError::Protocol(
                            "GET /version: no ApiVersion".to_string(),
                        )),
                    }
                })
            })
            .await?;
        Ok(v.clone())
    }

    /// `POST /images/create?tag=<tag>&fromImage=<image>` (docker-py's `pull`, `timeout=None`),
    /// reading the progress stream to its end. Like docker-py, an error inside the stream is
    /// not raised here; the image inspect that follows finds the image missing.
    ///
    /// `auth` is the `X-Registry-Auth` value for the image's registry (docker-py's
    /// `get_config_header`, [`super::auth`]), sent when given.
    pub async fn create_image(
        &self,
        from_image: &str,
        tag: &str,
        auth: Option<&str>,
    ) -> Result<(), DockerError> {
        let q = [
            ("tag", tag.to_string()),
            ("fromImage", from_image.to_string()),
        ];
        let headers: Vec<(&str, &str)> = auth.map(|a| ("x-registry-auth", a)).into_iter().collect();
        self.exchange_with(
            Method::POST,
            "/images/create",
            &q,
            None,
            &headers,
            None,
            drain,
        )
        .await
    }

    /// `GET /images/<name>/json`.
    pub async fn inspect_image(&self, name: &str) -> Result<Value, DockerError> {
        let path = format!("/images/{}/json", path_part(name));
        self.exchange(
            Method::GET,
            &path,
            &[],
            None,
            self.default_limit(),
            json_body,
        )
        .await
    }

    /// `POST /containers/create?name=<name>` with `body` as JSON; the daemon's answer
    /// (`{"Id", "Warnings"}`).
    pub async fn create_container(&self, name: &str, body: &Value) -> Result<Value, DockerError> {
        let q = [("name", name.to_string())];
        let limit = self.default_limit();
        self.exchange(
            Method::POST,
            "/containers/create",
            &q,
            Some(body),
            limit,
            json_body,
        )
        .await
    }

    /// `POST /containers/<id>/start`.
    pub async fn start(&self, id: &str) -> Result<(), DockerError> {
        let path = format!("/containers/{}/start", path_part(id));
        self.exchange(Method::POST, &path, &[], None, self.default_limit(), drain)
            .await
    }

    /// `GET /containers/<id>/json`.
    pub async fn inspect(&self, id: &str) -> Result<Value, DockerError> {
        let path = format!("/containers/{}/json", path_part(id));
        self.exchange(
            Method::GET,
            &path,
            &[],
            None,
            self.default_limit(),
            json_body,
        )
        .await
    }

    /// `POST /containers/<id>/wait`, unbounded (docker-py's `timeout=None`): it answers when
    /// the container exits.
    pub async fn wait(&self, id: &str) -> Result<Value, DockerError> {
        let path = format!("/containers/{}/wait", path_part(id));
        self.exchange(Method::POST, &path, &[], None, None, json_body)
            .await
    }

    /// `POST /containers/<id>/stop?t=<t>`, bounded by `t` plus the timeout, as docker-py's
    /// `stop` (`timeout + self.timeout`).
    pub async fn stop(&self, id: &str, t: i64) -> Result<(), DockerError> {
        let path = format!("/containers/{}/stop", path_part(id));
        let limit = Some(self.inner.timeout + Duration::from_secs(t.max(0) as u64));
        self.exchange(
            Method::POST,
            &path,
            &[("t", t.to_string())],
            None,
            limit,
            drain,
        )
        .await
    }

    /// `DELETE /containers/<id>?v=False&link=False&force=<force>`.
    pub async fn remove(&self, id: &str, force: bool) -> Result<(), DockerError> {
        let path = format!("/containers/{}", path_part(id));
        let q = [
            ("v", py_bool(false)),
            ("link", py_bool(false)),
            ("force", py_bool(force)),
        ];
        self.exchange(Method::DELETE, &path, &q, None, self.default_limit(), drain)
            .await
    }

    /// `GET /containers/<id>/stats?stream=False`: the daemon's one-shot stats object.
    pub async fn stats_once(&self, id: &str) -> Result<Value, DockerError> {
        let path = format!("/containers/{}/stats", path_part(id));
        let q = [("stream", py_bool(false))];
        self.exchange(
            Method::GET,
            &path,
            &q,
            None,
            self.default_limit(),
            json_body,
        )
        .await
    }

    /// `GET /containers/<id>/logs?stderr=1&stdout=1&timestamps=0&follow=1&tail=all`, sent
    /// and answered (status checked, bounded by the timeout) before this returns; the body
    /// is unbounded, as docker-py disables the socket timeout for a stream. The caller then
    /// inspects the container, as docker-py does, and picks the framing with
    /// [`LogResponse::into_stream`] from its `Config.Tty`.
    pub async fn logs_follow(&self, id: &str) -> Result<LogResponse, DockerError> {
        let path = format!("/containers/{}/logs", path_part(id));
        let q = [
            ("stderr", "1".to_string()),
            ("stdout", "1".to_string()),
            ("timestamps", "0".to_string()),
            ("follow", "1".to_string()),
            ("tail", "all".to_string()),
        ];
        let resp = self
            .exchange(
                Method::GET,
                &path,
                &q,
                None,
                self.default_limit(),
                |r| async { Ok(r) },
            )
            .await?;
        Ok(LogResponse {
            body: resp.into_body(),
        })
    }

    fn default_limit(&self) -> Option<Duration> {
        Some(self.inner.timeout)
    }

    /// A versioned request, `/v<ApiVersion><path>?<query>`: sends it, makes a 4xx/5xx an
    /// error and hands the answer to `read`, all within `limit` (the version negotiation
    /// is bounded on its own).
    async fn exchange<T, F, Fut>(
        &self,
        method: Method,
        path: &str,
        query: &[(&str, String)],
        body: Option<&Value>,
        limit: Option<Duration>,
        read: F,
    ) -> Result<T, DockerError>
    where
        F: FnOnce(Response<Incoming>) -> Fut,
        Fut: Future<Output = Result<T, DockerError>>,
    {
        self.exchange_with(method, path, query, body, &[], limit, read)
            .await
    }

    /// [`exchange`](Self::exchange) with extra request headers.
    #[allow(clippy::too_many_arguments)]
    async fn exchange_with<T, F, Fut>(
        &self,
        method: Method,
        path: &str,
        query: &[(&str, String)],
        body: Option<&Value>,
        headers: &[(&str, &str)],
        limit: Option<Duration>,
        read: F,
    ) -> Result<T, DockerError>
    where
        F: FnOnce(Response<Incoming>) -> Fut,
        Fut: Future<Output = Result<T, DockerError>>,
    {
        let version = self.api_version().await?;
        let mut target = format!("/v{version}{path}");
        if !query.is_empty() {
            target.push('?');
            target.push_str(&query_string(query));
        }
        let what = format!("{method} {target}");
        bounded(limit, &what, async {
            let resp = check(self.send(method, target, body, headers).await?).await?;
            read(resp).await
        })
        .await
    }

    /// One request on a fresh connection to the socket.
    async fn send(
        &self,
        method: Method,
        target: String,
        body: Option<&Value>,
        headers: &[(&str, &str)],
    ) -> Result<Response<Incoming>, DockerError> {
        let DockerHost::Unix(socket) = &self.inner.host;
        let stream = UnixStream::connect(socket)
            .await
            .map_err(DockerError::Connect)?;
        let (mut sender, conn) = hyper::client::conn::http1::handshake(TokioIo::new(stream))
            .await
            .map_err(protocol)?;
        tokio::spawn(async move {
            let _ = conn.await;
        });
        let mut req = Request::builder()
            .method(method)
            .uri(target)
            .header("host", "localhost")
            .header("user-agent", concat!("lmw/", env!("CARGO_PKG_VERSION")));
        for (name, value) in headers {
            req = req.header(*name, *value);
        }
        let bytes = match body {
            Some(v) => {
                req = req.header("content-type", "application/json");
                Bytes::from(serde_json::to_vec(v).map_err(protocol)?)
            }
            None => Bytes::new(),
        };
        let req = req.body(Full::new(bytes)).map_err(protocol)?;
        sender.send_request(req).await.map_err(protocol)
    }
}

/// `fut` within `limit` (none: unbounded); past it, `Protocol("<what> timed out after ..")`.
async fn bounded<T>(
    limit: Option<Duration>,
    what: &str,
    fut: impl Future<Output = Result<T, DockerError>>,
) -> Result<T, DockerError> {
    let Some(limit) = limit else {
        return fut.await;
    };
    match tokio::time::timeout(limit, fut).await {
        Ok(r) => r,
        Err(_) => Err(DockerError::Protocol(format!(
            "{what} timed out after {limit:?}"
        ))),
    }
}

/// A 4xx/5xx answer as [`DockerError::Api`]; anything else passes. The message is the
/// JSON body's string `message`, else the body text stripped (docker-py's `explanation`
/// fallback; docker-py itself would raise a `KeyError` for a JSON body without one); an
/// error body that cannot be read keeps the status with an empty message.
async fn check(resp: Response<Incoming>) -> Result<Response<Incoming>, DockerError> {
    let status = resp.status().as_u16();
    if status < 400 {
        return Ok(resp);
    }
    let Ok(body) = resp.into_body().collect().await else {
        return Err(DockerError::Api {
            status,
            message: String::new(),
        });
    };
    let bytes = body.to_bytes();
    let message = serde_json::from_slice::<Value>(&bytes)
        .ok()
        .and_then(|v| v.get("message").and_then(Value::as_str).map(str::to_string))
        .unwrap_or_else(|| String::from_utf8_lossy(&bytes).trim().to_string());
    Err(DockerError::Api { status, message })
}

/// The whole body as JSON.
async fn json_body(resp: Response<Incoming>) -> Result<Value, DockerError> {
    let bytes = resp
        .into_body()
        .collect()
        .await
        .map_err(protocol)?
        .to_bytes();
    serde_json::from_slice(&bytes)
        .map_err(|e| DockerError::Protocol(format!("bad JSON answer: {e}")))
}

/// Reads and drops the body (start, stop, remove answer with none).
async fn drain(resp: Response<Incoming>) -> Result<(), DockerError> {
    resp.into_body().collect().await.map_err(protocol)?;
    Ok(())
}

/// The answer to a following logs request; its connection stays open until the stream (or
/// this) is dropped.
pub struct LogResponse {
    body: Incoming,
}

impl LogResponse {
    /// The log bytes: with `raw` (a TTY container) the body as it comes; otherwise the
    /// payloads of the 8-byte-header frames in arrival order, stdout and stderr alike, as
    /// docker-py's `_multiplexed_response_stream_helper` yields them (empty frames skipped;
    /// a frame may be split across reads).
    pub fn into_stream(self, raw: bool) -> LogStream {
        LogStream {
            body: self.body,
            raw,
            buf: BytesMut::new(),
            done: false,
        }
    }
}

/// See [`LogResponse::into_stream`]. Ends when the daemon ends the response.
pub struct LogStream {
    body: Incoming,
    raw: bool,
    buf: BytesMut,
    done: bool,
}

/// Size of the multiplexed stream's frame header: stream type, 3 zero bytes, a big-endian
/// u32 payload length.
const FRAME_HEADER: usize = 8;

/// The largest frame payload a log stream accepts (64 MiB): a corrupt length would
/// otherwise make the buffer grow without bound.
const MAX_FRAME: usize = 64 << 20;

impl LogStream {
    /// The next whole payload in `buf`, skipping empty frames; an error for a frame longer
    /// than [`MAX_FRAME`].
    fn take_frame(&mut self) -> Option<Result<Bytes, DockerError>> {
        while self.buf.len() >= FRAME_HEADER {
            let len =
                u32::from_be_bytes([self.buf[4], self.buf[5], self.buf[6], self.buf[7]]) as usize;
            if len > MAX_FRAME {
                return Some(Err(DockerError::Protocol(format!(
                    "a log frame of {len} bytes is over the 64 MiB limit"
                ))));
            }
            if self.buf.len() < FRAME_HEADER + len {
                return None;
            }
            let mut frame = self.buf.split_to(FRAME_HEADER + len);
            if len > 0 {
                return Some(Ok(frame.split_off(FRAME_HEADER).freeze()));
            }
        }
        None
    }
}

impl Stream for LogStream {
    type Item = Result<Bytes, DockerError>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = &mut *self;
        loop {
            if !this.raw {
                match this.take_frame() {
                    Some(Ok(payload)) => return Poll::Ready(Some(Ok(payload))),
                    Some(Err(e)) => {
                        this.done = true;
                        this.buf.clear();
                        return Poll::Ready(Some(Err(e)));
                    }
                    None => {}
                }
            }
            if this.done {
                // docker-py yields a payload cut short by the end of the response as it is.
                // A header cut short (8 bytes or fewer left) is dropped deliberately: docker-py
                // stops when it cannot read a whole header, and there is no payload to give.
                if !this.raw && this.buf.len() > FRAME_HEADER {
                    let rest = this.buf.split().split_off(FRAME_HEADER).freeze();
                    return Poll::Ready(Some(Ok(rest)));
                }
                this.buf.clear();
                return Poll::Ready(None);
            }
            match Pin::new(&mut this.body).poll_frame(cx) {
                Poll::Pending => return Poll::Pending,
                Poll::Ready(None) => this.done = true,
                Poll::Ready(Some(Err(e))) => {
                    this.done = true;
                    this.buf.clear();
                    return Poll::Ready(Some(Err(protocol(e))));
                }
                Poll::Ready(Some(Ok(frame))) => {
                    let Ok(data) = frame.into_data() else {
                        continue;
                    };
                    if this.raw {
                        if !data.is_empty() {
                            return Poll::Ready(Some(Ok(data)));
                        }
                    } else {
                        this.buf.extend_from_slice(&data);
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::future::poll_fn;
    use std::sync::{Arc, Mutex};
    use std::time::Duration;

    use serde_json::json;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::{UnixListener, UnixStream};

    /// One request as the fake daemon saw it.
    #[derive(Debug, Clone)]
    struct Seen {
        method: String,
        /// Path and query string exactly as sent.
        target: String,
        /// Header names lowercased.
        headers: Vec<(String, String)>,
        body: Vec<u8>,
    }

    impl Seen {
        fn header(&self, name: &str) -> Option<&str> {
            self.headers
                .iter()
                .find(|(k, _)| k == name)
                .map(|(_, v)| v.as_str())
        }
        fn line(&self) -> String {
            format!("{} {}", self.method, self.target)
        }
    }

    /// What the fake answers: a status with a JSON body, a raw text body, or a chunked body
    /// whose chunks are written apart (flush, then a pause), so each arrives in its own read.
    enum Reply {
        Json(u16, Value),
        Text(u16, &'static str),
        Empty(u16),
        Chunks(u16, Vec<Vec<u8>>),
        /// Accepts the request and never answers.
        Hang,
        /// Sends a JSON head promising a body, then never sends it.
        HeadOnly(u16),
        /// The inner reply, after a pause.
        After(Duration, Box<Reply>),
        /// A JSON head promising 100 bytes, a few of them, then the connection closes.
        Truncated(u16),
        /// A chunked head and these chunks, then the connection closes mid-body (no
        /// terminating chunk).
        ChunksThenDrop(u16, Vec<Vec<u8>>),
    }

    type Handler = Arc<dyn Fn(&Seen) -> Reply + Send + Sync>;

    /// A fake Docker daemon on a temp unix socket: one request per connection, every request
    /// recorded. `GET /version` answers `ApiVersion` `api`; everything else goes to `handler`.
    struct Fake {
        _dir: tempfile::TempDir,
        path: PathBuf,
        seen: Arc<Mutex<Vec<Seen>>>,
    }

    impl Fake {
        fn client(&self) -> DockerClient {
            DockerClient::new(DockerHost::Unix(self.path.clone()))
        }
        fn seen(&self) -> Vec<Seen> {
            self.seen.lock().unwrap().clone()
        }
        fn lines(&self) -> Vec<String> {
            self.seen().iter().map(Seen::line).collect()
        }
    }

    async fn fake(
        api: &'static str,
        handler: impl Fn(&Seen) -> Reply + Send + Sync + 'static,
    ) -> Fake {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("d.sock");
        let listener = UnixListener::bind(&path).unwrap();
        let seen = Arc::new(Mutex::new(Vec::new()));
        let handler: Handler = Arc::new(handler);
        let rec = seen.clone();
        tokio::spawn(async move {
            loop {
                let Ok((stream, _)) = listener.accept().await else {
                    return;
                };
                let (rec, handler) = (rec.clone(), handler.clone());
                tokio::spawn(async move { serve_one(stream, api, rec, handler).await });
            }
        });
        Fake {
            _dir: dir,
            path,
            seen,
        }
    }

    async fn serve_one(mut s: UnixStream, api: &str, rec: Arc<Mutex<Vec<Seen>>>, handler: Handler) {
        let mut head = Vec::new();
        let mut byte = [0u8; 1];
        while !head.ends_with(b"\r\n\r\n") {
            if s.read(&mut byte).await.unwrap_or(0) == 0 {
                return;
            }
            head.push(byte[0]);
        }
        let head = String::from_utf8(head).unwrap();
        let mut lines = head.split("\r\n");
        let mut first = lines.next().unwrap().split(' ');
        let method = first.next().unwrap().to_string();
        let target = first.next().unwrap().to_string();
        let headers: Vec<(String, String)> = lines
            .filter(|l| !l.is_empty())
            .map(|l| {
                let (k, v) = l.split_once(':').unwrap();
                (k.trim().to_ascii_lowercase(), v.trim().to_string())
            })
            .collect();
        let len: usize = headers
            .iter()
            .find(|(k, _)| k == "content-length")
            .map(|(_, v)| v.parse().unwrap())
            .unwrap_or(0);
        let mut body = vec![0u8; len];
        s.read_exact(&mut body).await.unwrap();
        let seen = Seen {
            method,
            target,
            headers,
            body,
        };
        rec.lock().unwrap().push(seen.clone());
        // `api` "" leaves `/version` to the handler too.
        let reply = if seen.target == "/version" && !api.is_empty() {
            Reply::Json(
                200,
                json!({"Version": "26.1.0", "ApiVersion": api, "MinAPIVersion": "1.24"}),
            )
        } else {
            handler(&seen)
        };
        let fixed = |status: u16, ctype: &str, body: &[u8]| {
            let mut out = format!(
                "HTTP/1.1 {status} X\r\nContent-Type: {ctype}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                body.len()
            )
            .into_bytes();
            out.extend_from_slice(body);
            out
        };
        let reply = match reply {
            Reply::After(pause, inner) => {
                tokio::time::sleep(pause).await;
                *inner
            }
            other => other,
        };
        match reply {
            Reply::After(..) => unreachable!(),
            Reply::Hang => {
                tokio::time::sleep(Duration::from_secs(3600)).await;
                return;
            }
            Reply::HeadOnly(st) => {
                let head = format!("HTTP/1.1 {st} X\r\nContent-Type: application/json\r\nContent-Length: 100\r\n\r\n{{");
                let _ = s.write_all(head.as_bytes()).await;
                let _ = s.flush().await;
                tokio::time::sleep(Duration::from_secs(3600)).await;
                return;
            }
            Reply::Truncated(st) => {
                let head = format!("HTTP/1.1 {st} X\r\nContent-Type: application/json\r\nContent-Length: 100\r\n\r\n{{\"mess");
                let _ = s.write_all(head.as_bytes()).await;
            }
            Reply::ChunksThenDrop(st, chunks) => {
                let head = format!(
                    "HTTP/1.1 {st} X\r\nContent-Type: application/vnd.docker.multiplexed-stream\r\nTransfer-Encoding: chunked\r\n\r\n"
                );
                let _ = s.write_all(head.as_bytes()).await;
                for c in chunks {
                    let mut out = format!("{:x}\r\n", c.len()).into_bytes();
                    out.extend_from_slice(&c);
                    out.extend_from_slice(b"\r\n");
                    let _ = s.write_all(&out).await;
                    let _ = s.flush().await;
                    tokio::time::sleep(Duration::from_millis(30)).await;
                }
            }
            Reply::Json(st, v) => {
                let _ = s
                    .write_all(&fixed(st, "application/json", v.to_string().as_bytes()))
                    .await;
            }
            Reply::Text(st, t) => {
                let _ = s.write_all(&fixed(st, "text/plain", t.as_bytes())).await;
            }
            Reply::Empty(st) => {
                let head = format!("HTTP/1.1 {st} X\r\nConnection: close\r\n\r\n");
                let _ = s.write_all(head.as_bytes()).await;
            }
            Reply::Chunks(st, chunks) => {
                let head = format!(
                    "HTTP/1.1 {st} X\r\nContent-Type: application/vnd.docker.multiplexed-stream\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n"
                );
                if s.write_all(head.as_bytes()).await.is_err() {
                    return;
                }
                for c in chunks {
                    let mut out = format!("{:x}\r\n", c.len()).into_bytes();
                    out.extend_from_slice(&c);
                    out.extend_from_slice(b"\r\n");
                    if s.write_all(&out).await.is_err() || s.flush().await.is_err() {
                        return;
                    }
                    tokio::time::sleep(Duration::from_millis(30)).await;
                }
                let _ = s.write_all(b"0\r\n\r\n").await;
            }
        }
        let _ = s.shutdown().await;
    }

    fn not_found(_: &Seen) -> Reply {
        Reply::Json(404, json!({"message": "page not found"}))
    }

    async fn next(s: &mut LogStream) -> Option<Result<Bytes, DockerError>> {
        poll_fn(|cx| Pin::new(&mut *s).poll_next(cx)).await
    }

    async fn collect(mut s: LogStream) -> Vec<Vec<u8>> {
        let mut out = Vec::new();
        while let Some(item) = next(&mut s).await {
            out.push(item.unwrap().to_vec());
        }
        out
    }

    fn frame_header(stream: u8, len: u32) -> Vec<u8> {
        let mut h = vec![stream, 0, 0, 0];
        h.extend_from_slice(&len.to_be_bytes());
        h
    }

    #[test]
    fn docker_host_parsing() {
        let sock = |p: &str| Ok(DockerHost::Unix(PathBuf::from(p)));
        assert_eq!(DockerHost::from_env(None), sock("/var/run/docker.sock"));
        assert_eq!(DockerHost::from_env(Some("")), sock("/var/run/docker.sock"));
        assert_eq!(
            DockerHost::from_env(Some("unix://")),
            sock("/var/run/docker.sock")
        );
        assert_eq!(DockerHost::from_env(Some("unix:///x")), sock("/x"));
        assert_eq!(
            DockerHost::from_env(Some("unix:///run/user/1000/docker.sock")),
            sock("/run/user/1000/docker.sock")
        );
        assert_eq!(
            DockerHost::from_env(Some("tcp://h:2375")),
            Err("lmw supports only unix:// DOCKER_HOST; set VW_ENGINE_SPAWN=python to use tcp://h:2375"
                .to_string())
        );
        assert_eq!(
            DockerHost::from_env(Some("ssh://user@h")),
            Err("lmw supports only unix:// DOCKER_HOST; set VW_ENGINE_SPAWN=python to use ssh://user@h"
                .to_string())
        );
    }

    #[tokio::test]
    async fn version_is_negotiated_once() {
        let f = fake("1.47", |_| Reply::Json(200, json!({"Id": "abc"}))).await;
        let a = f.client();
        let b = a.clone();
        assert_eq!(a.api_version().await.unwrap(), "1.47");
        assert_eq!(b.api_version().await.unwrap(), "1.47");
        a.inspect("abc").await.unwrap();
        b.inspect("abc").await.unwrap();
        assert_eq!(
            f.lines(),
            [
                "GET /version",
                "GET /v1.47/containers/abc/json",
                "GET /v1.47/containers/abc/json"
            ]
        );
        // The version request is unprefixed and every request names the daemon as docker-py's
        // `http+docker://localhost` base does.
        for s in f.seen() {
            assert_eq!(s.header("host"), Some("localhost"), "{}", s.line());
            assert!(s.body.is_empty());
        }
    }

    #[tokio::test]
    async fn concurrent_first_calls_share_one_version_request() {
        let f = fake("1.44", |_| Reply::Json(200, json!({}))).await;
        let c = f.client();
        let d = c.clone();
        let (x, y, z) = tokio::join!(c.inspect("a"), d.inspect("b"), c.api_version());
        x.unwrap();
        y.unwrap();
        assert_eq!(z.unwrap(), "1.44");
        assert_eq!(f.lines().iter().filter(|l| *l == "GET /version").count(), 1);
    }

    #[tokio::test]
    async fn create_image_query_matches_docker_py() {
        let f = fake("1.44", |s| match s.target.as_str() {
            t if t.starts_with("/v1.44/images/create") => Reply::Chunks(
                200,
                vec![
                    b"{\"status\":\"Pulling from vllm/vllm-openai\",\"id\":\"v0.20.0\"}\r\n"
                        .to_vec(),
                    b"{\"status\":\"Status: Downloaded newer image\"}\r\n".to_vec(),
                ],
            ),
            _ => Reply::Json(200, json!({"Id": "sha256:feed"})),
        })
        .await;
        let c = f.client();
        c.create_image("vllm/vllm-openai", "v0.20.0", None)
            .await
            .unwrap();
        let img = c.inspect_image("vllm/vllm-openai:v0.20.0").await.unwrap();
        assert_eq!(img["Id"], "sha256:feed");
        // requests' urlencode (quote_plus): `/` in a query value is %2F; docker-py's `_url`
        // quotes path parts with safe="/:".
        assert_eq!(
            f.lines()[1..],
            [
                "POST /v1.44/images/create?tag=v0.20.0&fromImage=vllm%2Fvllm-openai",
                "GET /v1.44/images/vllm/vllm-openai:v0.20.0/json",
            ]
        );
        assert!(f.seen()[1].body.is_empty());
    }

    #[tokio::test]
    async fn endpoint_requests_match_docker_py() {
        let id = "4e0c".repeat(16);
        let f = fake("1.44", |s| {
            if s.target.ends_with("/stop?t=30") {
                Reply::Empty(304)
            } else if s.target.contains("/stats?") {
                Reply::Json(
                    200,
                    json!({"read": "2026-12-07T10:00:00Z", "memory_stats": {"usage": 1}}),
                )
            } else if s.target.ends_with("/wait") {
                Reply::Json(200, json!({"StatusCode": 143, "Error": null}))
            } else if s.method == "GET" {
                Reply::Json(200, json!({"Id": "x", "State": {"Pid": 4242}}))
            } else {
                Reply::Empty(204)
            }
        })
        .await;
        let c = f.client();
        c.start(&id).await.unwrap();
        assert_eq!(c.inspect(&id).await.unwrap()["State"]["Pid"], 4242);
        assert_eq!(c.stats_once(&id).await.unwrap()["memory_stats"]["usage"], 1);
        // 304 (already stopped) is not an error: docker-py raises only for 4xx and 5xx.
        c.stop(&id, 30).await.unwrap();
        assert_eq!(c.wait(&id).await.unwrap()["StatusCode"], 143);
        c.remove(&id, true).await.unwrap();
        c.remove(&id, false).await.unwrap();
        let p = format!("/v1.44/containers/{id}");
        assert_eq!(
            f.lines()[1..],
            [
                format!("POST {p}/start"),
                format!("GET {p}/json"),
                format!("GET {p}/stats?stream=False"),
                format!("POST {p}/stop?t=30"),
                format!("POST {p}/wait"),
                format!("DELETE {p}?v=False&link=False&force=True"),
                format!("DELETE {p}?v=False&link=False&force=False"),
            ]
        );
        for s in &f.seen()[1..] {
            assert!(s.body.is_empty(), "{}", s.line());
            assert_eq!(s.header("content-type"), None, "{}", s.line());
        }
    }

    #[tokio::test]
    async fn names_are_quoted_like_docker_py() {
        let f = fake("1.44", |_| Reply::Json(200, json!({}))).await;
        let c = f.client();
        c.inspect("vllm-warden-engine-m1").await.unwrap();
        c.inspect("a b/c:d").await.unwrap();
        c.create_container("a b&c", &json!({})).await.unwrap();
        assert_eq!(
            f.lines()[1..],
            [
                "GET /v1.44/containers/vllm-warden-engine-m1/json",
                "GET /v1.44/containers/a%20b/c:d/json",
                "POST /v1.44/containers/create?name=a+b%26c",
            ]
        );
    }

    #[tokio::test]
    async fn create_container_body_roundtrip() {
        // The create body docker-py sent in Task 1's golden trace (read at run time, like
        // tests/gpu_golden.rs, so only the test needs the repo's tests/ tree).
        let golden = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../tests/fixtures/docker_driver/expected/spawn_basic_vllm.json");
        let golden: Value = serde_json::from_slice(&std::fs::read(golden).unwrap()).unwrap();
        let create = golden["requests"]
            .as_array()
            .unwrap()
            .iter()
            .find(|r| r["path"] == "/v1.44/containers/create")
            .unwrap();
        let body = create["body"].clone();
        let f = fake("1.44", |_| {
            Reply::Json(201, json!({"Id": "c0ffee", "Warnings": []}))
        })
        .await;
        let c = f.client();
        let answer = c
            .create_container("vllm-warden-engine-m1", &body)
            .await
            .unwrap();
        assert_eq!(answer["Id"], "c0ffee");
        let seen = &f.seen()[1];
        assert_eq!(
            seen.line(),
            "POST /v1.44/containers/create?name=vllm-warden-engine-m1"
        );
        assert_eq!(create["query"], json!([["name", "vllm-warden-engine-m1"]]));
        assert_eq!(seen.header("content-type"), Some("application/json"));
        let sent: Value = serde_json::from_slice(&seen.body).unwrap();
        assert_eq!(sent, body);
        // Same keys in the same order (serde_json's preserve_order), as docker-py's dict.
        assert_eq!(
            serde_json::to_string(&sent).unwrap(),
            serde_json::to_string(&body).unwrap()
        );
    }

    #[tokio::test]
    async fn api_error_carries_status_and_message() {
        let f = fake("1.44", |s| {
            if s.target.contains("/create") {
                Reply::Json(409, json!({"message": "Conflict. The container name \"/vllm-warden-engine-m1\" is already in use"}))
            } else if s.target.contains("/start") {
                Reply::Text(500, "  boom: not json\n")
            } else {
                not_found(s)
            }
        })
        .await;
        let c = f.client();
        let err = c
            .create_container("vllm-warden-engine-m1", &json!({}))
            .await
            .unwrap_err();
        match &err {
            DockerError::Api { status, message } => {
                assert_eq!(*status, 409);
                assert_eq!(
                    message,
                    "Conflict. The container name \"/vllm-warden-engine-m1\" is already in use"
                );
            }
            other => panic!("not an API error: {other:?}"),
        }
        assert_eq!(
            err.to_string(),
            "docker: 409 Conflict. The container name \"/vllm-warden-engine-m1\" is already in use"
        );
        // A body that is not JSON: its text, stripped (docker-py's explanation fallback).
        let err = c.start("x").await.unwrap_err();
        assert_eq!(err.to_string(), "docker: 500 boom: not json");
        let err = c.inspect("missing").await.unwrap_err();
        assert!(
            matches!(err, DockerError::Api { status: 404, .. }),
            "{err:?}"
        );
        assert_eq!(err.to_string(), "docker: 404 page not found");
    }

    #[tokio::test]
    async fn logs_demultiplexes_frames() {
        let mut c1 = frame_header(1, 6);
        c1.extend_from_slice(b"hel");
        let mut c2 = b"lo\n".to_vec();
        c2.extend_from_slice(&frame_header(2, 4)[..3]); // a header split across reads
        let mut c3 = frame_header(2, 4)[3..].to_vec();
        c3.extend_from_slice(b"err\n");
        c3.extend_from_slice(&frame_header(1, 0)); // an empty frame is skipped
        c3.extend_from_slice(&frame_header(1, 4));
        c3.extend_from_slice(b"end\n");
        let chunks = vec![c1, c2, c3];
        let f = fake("1.44", move |s| {
            if s.target.contains("/logs?") {
                Reply::Chunks(200, chunks.clone())
            } else {
                not_found(s)
            }
        })
        .await;
        let c = f.client();
        let logs = c.logs_follow("abc").await.unwrap();
        // The request is out before the caller looks at the stream (docker-py inspects Tty
        // after sending it).
        assert_eq!(
            f.lines()[1..],
            ["GET /v1.44/containers/abc/logs?stderr=1&stdout=1&timestamps=0&follow=1&tail=all"]
        );
        let got = collect(logs.into_stream(false)).await;
        assert_eq!(
            got,
            [b"hello\n".to_vec(), b"err\n".to_vec(), b"end\n".to_vec()]
        );
    }

    #[tokio::test]
    async fn logs_short_last_frame_is_yielded_as_is() {
        // docker-py's `response.raw.read(length)` hands back what is left at the end.
        let mut c1 = frame_header(1, 3);
        c1.extend_from_slice(b"one");
        let mut c2 = frame_header(2, 10);
        c2.extend_from_slice(b"cut");
        let f = fake("1.44", move |s| {
            if s.target.contains("/logs?") {
                Reply::Chunks(200, vec![c1.clone(), c2.clone()])
            } else {
                not_found(s)
            }
        })
        .await;
        let got = collect(
            f.client()
                .logs_follow("abc")
                .await
                .unwrap()
                .into_stream(false),
        )
        .await;
        assert_eq!(got, [b"one".to_vec(), b"cut".to_vec()]);
    }

    #[tokio::test]
    async fn logs_raw_passes_bytes_through() {
        let f = fake("1.44", |s| {
            if s.target.contains("/logs?") {
                Reply::Chunks(200, vec![b"tty one\r\n".to_vec(), b"tty two\r\n".to_vec()])
            } else {
                not_found(s)
            }
        })
        .await;
        let got = collect(
            f.client()
                .logs_follow("abc")
                .await
                .unwrap()
                .into_stream(true),
        )
        .await;
        assert_eq!(got.concat(), b"tty one\r\ntty two\r\n");
    }

    #[tokio::test]
    async fn logs_error_status_is_an_api_error() {
        let f = fake("1.44", |s| {
            if s.target.contains("/logs?") {
                Reply::Json(404, json!({"message": "No such container: abc"}))
            } else {
                not_found(s)
            }
        })
        .await;
        let err = f.client().logs_follow("abc").await.err().unwrap();
        assert_eq!(err.to_string(), "docker: 404 No such container: abc");
    }

    fn short(f: &Fake, timeout: Duration) -> DockerClient {
        DockerClient::with_timeout(DockerHost::Unix(f.path.clone()), timeout)
    }

    fn is_timeout(r: &Result<impl std::fmt::Debug, DockerError>) -> bool {
        matches!(r, Err(DockerError::Protocol(m)) if m.contains("timed out"))
    }

    #[test]
    fn default_timeout_is_docker_pys() {
        let c = DockerClient::new(DockerHost::Unix(PathBuf::from("/x")));
        assert_eq!(c.inner.timeout, Duration::from_secs(60));
    }

    #[tokio::test]
    async fn a_daemon_that_never_answers_times_out() {
        let f = fake("1.44", |s| {
            if s.target.ends_with("/stats?stream=False") {
                Reply::HeadOnly(200) // the head comes, the body never does
            } else {
                Reply::Hang
            }
        })
        .await;
        let c = short(&f, Duration::from_millis(200));
        let started = tokio::time::Instant::now();
        let r = c.inspect("x").await;
        assert!(is_timeout(&r), "{r:?}");
        assert!(started.elapsed() < Duration::from_secs(2));
        for r in [
            c.start("x").await.map(|_| Value::Null),
            c.create_container("n", &json!({})).await,
            c.inspect_image("i:t").await,
            c.remove("x", true).await.map(|_| Value::Null),
            c.stats_once("x").await,
            c.stop("x", 0).await.map(|_| Value::Null),
            c.logs_follow("x").await.map(|_| Value::Null),
        ] {
            assert!(is_timeout(&r), "{r:?}");
        }
        assert!(r.unwrap_err().to_string().starts_with("docker: "));
    }

    #[tokio::test]
    async fn a_stuck_version_request_times_out_and_is_retried() {
        let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let n = calls.clone();
        let f = fake("", move |s| {
            if s.target == "/version" {
                if n.fetch_add(1, std::sync::atomic::Ordering::SeqCst) == 0 {
                    return Reply::Hang;
                }
                return Reply::Json(200, json!({"ApiVersion": "1.44"}));
            }
            Reply::Json(200, json!({"Id": "x"}))
        })
        .await;
        let c = short(&f, Duration::from_millis(200));
        let r = c.inspect("x").await;
        assert!(is_timeout(&r), "{r:?}");
        assert_eq!(c.api_version().await.unwrap(), "1.44");
        c.inspect("x").await.unwrap();
        assert_eq!(
            f.lines(),
            [
                "GET /version",
                "GET /version",
                "GET /v1.44/containers/x/json"
            ]
        );
    }

    #[tokio::test]
    async fn wait_pull_and_log_bodies_are_unbounded_and_stop_gets_t_more() {
        let late = |r: Reply| Reply::After(Duration::from_millis(500), Box::new(r));
        let f = fake("1.44", move |s| {
            if s.target.ends_with("/wait") {
                late(Reply::Json(200, json!({"StatusCode": 0})))
            } else if s.target.contains("/stop?") {
                late(Reply::Empty(204))
            } else if s.target.contains("/images/create?") {
                late(Reply::Chunks(200, vec![b"{}".to_vec()]))
            } else if s.target.contains("/logs?") {
                let mut frame = frame_header(1, 1);
                frame.push(b'a');
                Reply::Chunks(200, vec![frame; 10]) // 10 chunks, 30 ms apart
            } else {
                not_found(s)
            }
        })
        .await;
        let c = short(&f, Duration::from_millis(150));
        // docker-py: wait and pull use timeout=None; stop's is t + the default.
        assert_eq!(c.wait("x").await.unwrap()["StatusCode"], 0);
        c.create_image("r", "t", None).await.unwrap();
        c.stop("x", 1).await.unwrap();
        let r = c.stop("x", 0).await;
        assert!(is_timeout(&r), "{r:?}");
        // Only the logs head is bounded: a body taking twice the timeout arrives whole.
        let logs = c.logs_follow("x").await.unwrap();
        assert_eq!(
            collect(logs.into_stream(false)).await,
            vec![b"a".to_vec(); 10]
        );
    }

    #[tokio::test]
    async fn create_image_sends_registry_auth_only_when_given() {
        let f = fake("1.44", |_| Reply::Chunks(200, vec![b"{}\r\n".to_vec()])).await;
        let c = f.client();
        c.create_image("reg.example/x", "1", Some("eyJhIjogMX0="))
            .await
            .unwrap();
        c.create_image("reg.example/x", "1", None).await.unwrap();
        let seen = f.seen();
        assert_eq!(seen[1].header("x-registry-auth"), Some("eyJhIjogMX0="));
        assert_eq!(seen[2].header("x-registry-auth"), None);
        // A pull has no body, so no content type either.
        assert!(seen[1].body.is_empty());
        assert_eq!(seen[1].header("content-type"), None);
    }

    #[tokio::test]
    async fn create_image_error_statuses_are_api_errors() {
        let f = fake("1.44", |s| {
            if s.target.contains("fromImage=denied") {
                Reply::Json(404, json!({"message": "pull access denied for denied"}))
            } else {
                Reply::Text(500, "registry unreachable\n")
            }
        })
        .await;
        let c = f.client();
        let err = c.create_image("denied", "latest", None).await.unwrap_err();
        assert_eq!(err.to_string(), "docker: 404 pull access denied for denied");
        let err = c.create_image("other", "latest", None).await.unwrap_err();
        assert!(
            matches!(&err, DockerError::Api { status: 500, message } if message == "registry unreachable"),
            "{err:?}"
        );
    }

    #[tokio::test]
    async fn a_json_error_without_a_string_message_is_the_body_text() {
        let f = fake("1.44", |s| {
            if s.target.contains("/start") {
                Reply::Json(400, json!({"error": "bad"}))
            } else {
                Reply::Json(500, json!({"message": 7}))
            }
        })
        .await;
        let c = f.client();
        let err = c.start("x").await.unwrap_err();
        assert_eq!(err.to_string(), r#"docker: 400 {"error":"bad"}"#);
        let err = c.inspect("x").await.unwrap_err();
        assert_eq!(err.to_string(), r#"docker: 500 {"message":7}"#);
    }

    #[tokio::test]
    async fn an_error_body_that_cannot_be_read_keeps_the_status() {
        let f = fake("1.44", |_| Reply::Truncated(503)).await;
        let err = f.client().inspect("x").await.unwrap_err();
        assert!(
            matches!(&err, DockerError::Api { status: 503, message } if message.is_empty()),
            "{err:?}"
        );
    }

    #[tokio::test]
    async fn a_log_stream_failing_mid_frame_yields_the_whole_frames_then_an_error() {
        let mut c1 = frame_header(1, 4);
        c1.extend_from_slice(b"one\n");
        let mut c2 = frame_header(2, 10);
        c2.extend_from_slice(b"cut"); // the connection drops mid-payload
        let f = fake("1.44", move |s| {
            if s.target.contains("/logs?") {
                Reply::ChunksThenDrop(200, vec![c1.clone(), c2.clone()])
            } else {
                not_found(s)
            }
        })
        .await;
        let mut s = f
            .client()
            .logs_follow("abc")
            .await
            .unwrap()
            .into_stream(false);
        assert_eq!(next(&mut s).await.unwrap().unwrap().to_vec(), b"one\n");
        let err = next(&mut s).await.unwrap().unwrap_err();
        assert!(matches!(err, DockerError::Protocol(_)), "{err:?}");
        assert!(next(&mut s).await.is_none());
    }

    #[tokio::test]
    async fn a_log_frame_over_the_cap_is_a_protocol_error() {
        let mut c1 = frame_header(1, 2);
        c1.extend_from_slice(b"ok");
        c1.extend_from_slice(&frame_header(1, (MAX_FRAME + 1) as u32));
        c1.extend_from_slice(b"xxxx");
        let f = fake("1.44", move |s| {
            if s.target.contains("/logs?") {
                Reply::Chunks(200, vec![c1.clone()])
            } else {
                not_found(s)
            }
        })
        .await;
        let mut s = f
            .client()
            .logs_follow("abc")
            .await
            .unwrap()
            .into_stream(false);
        assert_eq!(next(&mut s).await.unwrap().unwrap().to_vec(), b"ok");
        let err = next(&mut s).await.unwrap().unwrap_err();
        assert!(
            matches!(&err, DockerError::Protocol(m) if m.contains("64 MiB")),
            "{err:?}"
        );
        assert!(next(&mut s).await.is_none());
        assert_eq!(MAX_FRAME, 64 << 20);
    }

    #[tokio::test]
    async fn connect_error_is_enoent() {
        let dir = tempfile::tempdir().unwrap();
        let c = DockerClient::new(DockerHost::Unix(dir.path().join("missing.sock")));
        let err = c.api_version().await.unwrap_err();
        match err {
            DockerError::Connect(e) => assert_eq!(e.raw_os_error(), Some(libc::ENOENT)),
            other => panic!("not a connect error: {other:?}"),
        }
        // A failed negotiation is not cached: the next call tries again.
        assert!(matches!(c.inspect("x").await, Err(DockerError::Connect(_))));
    }
}
