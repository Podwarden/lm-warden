//! The sign-in verifier: answers "who is this request, and may it in?" exactly as the
//! Python app's `require_jwt` / `require_session` (`app/auth/deps.py`) answer it, with the
//! CSRF layer in front (`app/auth/csrf.py`), so a route served by lmw admits and refuses
//! what the same route in Python would -- same status, same body, byte for byte.
//!
//! The Python app still owns sign-in: it issues the session JWTs and the admin tokens and
//! writes the tables this reads. The verifier only reads:
//!
//! * the JWT secret: `VW_JWT_SECRET`, else `<data dir>/jwt_secret` (`app/auth/jwt_secret.py`;
//!   Python creates the file at its first start, the verifier never does);
//! * `VW_COOKIE_SECRET` (the CSRF HMAC key), `VW_FRONTEND_ORIGIN`, `VW_TRUST_PROXY_ORIGIN`
//!   and `VW_TRUSTED_PROXIES`, as `app/config.py::load_settings` reads them (none of them
//!   can be overridden from the database: the settings catalogue locks all five);
//! * `<data dir>/vllm-warden.db`, opened read-only: `api_tokens` (`tokens.rs`) and
//!   `auth_sessions`.
//!
//! [`Verifier::check`] runs, in Python's order: the CSRF layer (`csrf.rs`, with the origin
//! allow-list in `origin.rs`), the bearer header, then either the admin-token path (the
//! unknown-secret throttle in `throttle.rs`, the lookup, then the refusal ladder; or 403
//! `session_only` on a [`Need::SessionOnly`] route) or the session-JWT path (`jwt.rs`, then
//! `typ`, `sub`, and the session row).
//!
//! The writes are [`Verifier::audit`], the `admin_audit` row Python's
//! `AdminAuditMiddleware` writes for a request an identified admin token made, accepted or
//! refused (nothing for a session), and [`Verifier::record_change`], the row the app's
//! routes write for a change a session made (`audit_change`). Python batches those
//! writes; this writes each row at once, in its own short transaction on a connection
//! opened like every lmw connection (`db.rs`: `busy_timeout` before WAL).
//!
//! Known limits, each a difference only a caller could notice:
//!
//! * **Throttle counts are per process.** Python and lmw each count unknown admin-token
//!   secrets with the same limits, so until login moves to Rust a client that splits its
//!   attempts between a Rust route and a Python route gets up to twice the budget before
//!   both lock it out.
//! * **`last_used_at` is not stamped.** Python stamps an admin token's `last_used_at` on a
//!   successful use; the verifier does not write it, so a token used only on Rust routes
//!   shows the last time it was used on a Python route.
//! * **Sign-out reaches lmw when the row is written.** Python forgets an ended session in
//!   memory first and writes `auth_sessions.revoked_at` a moment later; lmw refuses the
//!   session from that write on.
//! * **Stricter on input only a secret-holder can make:** a JWT segment with characters
//!   outside the base64 alphabets, a time claim that is `null`/a list/`NaN`, a `sub` that
//!   is a float, a list or an object (refused here; some are a 500 in Python), and the
//!   CSRF token in a form body (`_csrf`), which the verifier cannot see.
//! * `check` blocks on SQLite reads: an async caller runs it in `spawn_blocking`.

pub mod csrf;
pub mod jwt;
pub mod origin;
#[cfg(feature = "test-helpers")]
pub mod test_route;
pub mod throttle;
pub mod tokens;

use std::io;
use std::net::IpAddr;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use axum::http::request::Parts;
use axum::http::{Method, StatusCode};
use rusqlite::{Connection, OpenFlags};
use serde_json::{json, Value};

use self::origin::OriginPolicy;
use self::throttle::{BearerThrottle, Net};

/// Admin tokens call the control API; inference keys call /v1 (`app/auth/bearer.py`).
pub const ADMIN_TOKEN_PREFIX: &str = "vwa_";
pub const INFERENCE_TOKEN_PREFIX: &str = "vw_";
pub const SESSION_PRINCIPAL: &str = "session";

/// `SESSION_ONLY_DETAIL["message"]`.
pub const SESSION_ONLY_MESSAGE: &str = "This endpoint needs a signed-in session; admin tokens \
     are refused here. An admin token cannot issue, refresh, revoke or inspect admin tokens, \
     sign a session out, or mint SSE tickets, so a leaked one cannot copy, extend or hide \
     itself.";

/// The 500 Python sends when a request raises (a database error in the token lookup):
/// Starlette's `ServerErrorMiddleware.error_response`, `PlainTextResponse("Internal Server
/// Error", status_code=500)` (starlette/middleware/errors.py; no app handler for
/// `Exception` in app/main.py), whose headers are `content-type: text/plain;
/// charset=utf-8`.
pub const INTERNAL_ERROR_BODY: &str = "Internal Server Error";
pub const INTERNAL_ERROR_CONTENT_TYPE: &str = "text/plain; charset=utf-8";

/// What a route accepts: `require_jwt` (a session or an admin token) or `require_session`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Need {
    Any,
    SessionOnly,
}

/// Who a request is: the username it acts as and which credential it used (`"session"` or
/// `"admin_token:<id>"`, Python's `request.state.principal`).
#[derive(Debug, Clone, PartialEq)]
pub struct Admin {
    pub user: String,
    pub principal: String,
    /// The audit context of an identified admin token; None for a session.
    trail: Option<Trail>,
}

#[derive(Debug, Clone, PartialEq)]
struct Trail {
    token_id: String,
    /// `client_ip`: the forgeable, proxy-reported address.
    client_ip: Option<String>,
    /// The socket peer.
    peer_ip: String,
    /// When the request arrived (epoch seconds) and the clock to time it.
    ts: f64,
    started: Instant,
}

/// A refused request: the status and body Python sends, `Retry-After` for a 429, and
/// -- when the credential was an identified admin token -- who to file the attempt under
/// (pass it to [`Verifier::audit`] with `status`, as Python audits refused attempts too).
#[derive(Debug, Clone, PartialEq)]
pub struct Refusal {
    pub status: StatusCode,
    /// The JSON body (`{"detail": ...}`), or -- a string -- a plain-text body: only the
    /// 500 a database error gets, as Python's (see [`INTERNAL_ERROR_BODY`]).
    pub body: Value,
    pub retry_after: Option<u64>,
    pub identified: Option<Box<Admin>>,
}

impl Refusal {
    fn detail(status: u16, detail: &str) -> Refusal {
        Refusal {
            status: StatusCode::from_u16(status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR),
            body: json!({ "detail": detail }),
            retry_after: None,
            identified: None,
        }
    }

    /// A database error: what Python answers when the lookup raises.
    fn internal() -> Refusal {
        Refusal {
            body: Value::String(INTERNAL_ERROR_BODY.into()),
            ..Refusal::detail(500, "")
        }
    }

    /// The body's bytes: a JSON body as Starlette's `JSONResponse` writes it (compact,
    /// UTF-8), a plain-text one as is.
    pub fn body_bytes(&self) -> Vec<u8> {
        match &self.body {
            Value::String(text) => text.as_bytes().to_vec(),
            json => serde_json::to_vec(json).unwrap_or_default(),
        }
    }

    /// The `Content-Type` of [`Refusal::body_bytes`].
    pub fn content_type(&self) -> &'static str {
        match self.body {
            Value::String(_) => INTERNAL_ERROR_CONTENT_TYPE,
            _ => "application/json",
        }
    }
}

/// The sign-in verifier (module doc).
pub struct Verifier {
    jwt_secret: String,
    cookie_secret: String,
    origins: OriginPolicy,
    trusted: Vec<Net>,
    db_path: PathBuf,
    read: Mutex<Connection>,
    throttle: Mutex<BearerThrottle>,
}

/// Python's `str.isspace` over the Latin-1 range (`str.split()` / `str.strip()`).
pub(crate) fn py_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

/// A header value as Starlette reads it: Latin-1.
pub(crate) fn latin1(raw: &[u8]) -> String {
    raw.iter().map(|&b| char::from(b)).collect()
}

/// The first `name` header, Latin-1 decoded (Starlette's `headers.get`).
pub(crate) fn header_str(parts: &Parts, name: &str) -> Option<String> {
    parts.headers.get(name).map(|v| latin1(v.as_bytes()))
}

pub(crate) fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// `parse_bearer_header`: `<scheme> <credential>` with a case-insensitive `bearer` scheme.
pub fn bearer_token(parts: &Parts) -> Option<String> {
    let value = header_str(parts, "authorization")?;
    let v = value.trim_start_matches(py_space);
    let split = v.find(py_space)?;
    let (scheme, rest) = v.split_at(split);
    let cred = rest.trim_matches(py_space);
    if cred.is_empty() || !scheme.eq_ignore_ascii_case("bearer") {
        return None;
    }
    Some(cred.to_string())
}

fn unix_now() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

/// `str(sub)` for the JSON values a username can be compared with; None for the rest.
fn py_str(v: &Value) -> Option<String> {
    match v {
        Value::String(s) => Some(s.clone()),
        Value::Bool(b) => Some(if *b { "True" } else { "False" }.into()),
        Value::Number(n) if n.is_i64() || n.is_u64() => Some(n.to_string()),
        _ => None,
    }
}

/// `app/utils/client_ip.py::client_ip`: first X-Forwarded-For hop, else X-Real-Ip, else
/// the peer. Forgeable: recorded, never decided on.
fn reported_client_ip(parts: &Parts, peer: IpAddr) -> Option<String> {
    let nonempty = |s: &str| {
        let t = s.trim_matches(py_space);
        (!t.is_empty()).then(|| t.to_string())
    };
    if let Some(xff) = header_str(parts, "x-forwarded-for").filter(|v| !v.is_empty()) {
        return nonempty(xff.split(',').next().unwrap_or(""));
    }
    if let Some(xri) = header_str(parts, "x-real-ip").filter(|v| !v.is_empty()) {
        return nonempty(&xri);
    }
    Some(peer.to_string())
}

/// The audit's connection: `db::open_db`'s pragmas in its order (`busy_timeout` before
/// WAL), on a database that must already exist. Read-write without `SQLITE_OPEN_CREATE`, so
/// a vanished database is an error, never a new empty file and WAL sidecars.
fn open_existing(path: &Path) -> rusqlite::Result<Connection> {
    let conn = Connection::open_with_flags(
        path,
        OpenFlags::SQLITE_OPEN_READ_WRITE | OpenFlags::SQLITE_OPEN_NO_MUTEX,
    )?;
    crate::db::execute_once(&conn, "PRAGMA busy_timeout = 30000")?;
    crate::db::execute_once(&conn, "PRAGMA foreign_keys = ON")?;
    crate::db::execute_once(&conn, "PRAGMA journal_mode = WAL")?;
    Ok(conn)
}

fn invalid(msg: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, msg.into())
}

/// `load_jwt_secret`, without the write: the environment, else the file Python created.
fn jwt_secret(data_dir: &Path, env: &dyn Fn(&str) -> Option<String>) -> io::Result<String> {
    let from_env = env("VW_JWT_SECRET").unwrap_or_default();
    let from_env = from_env.trim_matches(py_space);
    if !from_env.is_empty() {
        return Ok(from_env.to_string());
    }
    let path = data_dir.join("jwt_secret");
    let text = std::fs::read_to_string(&path)?;
    let secret = text.trim_matches(py_space);
    if secret.is_empty() {
        return Err(invalid(format!(
            "JWT secret file {} exists but is empty",
            path.display()
        )));
    }
    Ok(secret.to_string())
}

/// `VW_COOKIE_SECRET`, refused as `load_settings` refuses it.
fn cookie_secret(env: &dyn Fn(&str) -> Option<String>) -> io::Result<String> {
    let secret = env("VW_COOKIE_SECRET").unwrap_or_default();
    if secret.chars().any(py_space) {
        return Err(invalid("VW_COOKIE_SECRET contains whitespace"));
    }
    if secret.chars().count() < 32 {
        return Err(invalid("VW_COOKIE_SECRET must be set and >=32 chars"));
    }
    Ok(secret)
}

impl Verifier {
    /// Opens the verifier for the data dir `data_dir`, reading the process environment.
    pub fn open(data_dir: &Path) -> io::Result<Verifier> {
        Verifier::open_with(data_dir, &|k| std::env::var(k).ok())
    }

    /// [`Verifier::open`] with the environment given as a lookup.
    pub fn open_with(
        data_dir: &Path,
        env: &dyn Fn(&str) -> Option<String>,
    ) -> io::Result<Verifier> {
        let jwt_secret = jwt_secret(data_dir, env)?;
        let cookie_secret = cookie_secret(env)?;
        let trusted = throttle::trusted_proxies(env("VW_TRUSTED_PROXIES").as_deref())?;
        let db_path = data_dir.join("vllm-warden.db");
        let read = Connection::open_with_flags(
            &db_path,
            OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX,
        )
        .and_then(|c| {
            crate::db::execute_once(&c, "PRAGMA busy_timeout = 30000")?;
            crate::db::execute_once(&c, "PRAGMA query_only = ON")?;
            Ok(c)
        })
        .map_err(io::Error::other)?;
        Ok(Verifier {
            jwt_secret,
            cookie_secret,
            origins: OriginPolicy::from_env(env),
            trusted,
            db_path,
            read: Mutex::new(read),
            throttle: Mutex::new(BearerThrottle::default()),
        })
    }

    fn conn(&self) -> MutexGuard<'_, Connection> {
        self.read.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn throttle(&self) -> MutexGuard<'_, BearerThrottle> {
        self.throttle.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Who the request is, or the answer Python would refuse it with. `client` is the
    /// socket peer.
    ///
    /// Blocks on SQLite (the token and session reads): an async caller must run it in
    /// `tokio::task::spawn_blocking`, never on the runtime's worker threads.
    pub fn check(&self, parts: &Parts, client: IpAddr, need: Need) -> Result<Admin, Refusal> {
        let (ts, started) = (unix_now(), Instant::now());
        if let Some(detail) = csrf::refusal(parts, &self.cookie_secret, &self.origins) {
            return Err(Refusal::detail(403, detail));
        }
        let Some(token) = bearer_token(parts) else {
            return Err(Refusal::detail(401, "missing bearer token"));
        };
        if !token.starts_with(ADMIN_TOKEN_PREFIX) {
            return self.session_subject(&token);
        }
        let (admin, row, now) = self.identify(parts, client, &token, ts, started)?;
        if need == Need::SessionOnly {
            // The KIND of credential is refused: expired or paused gets the same answer.
            return Err(Refusal {
                status: StatusCode::FORBIDDEN,
                body: json!({"detail": {"error_code": "session_only", "message": SESSION_ONLY_MESSAGE}}),
                retry_after: None,
                identified: Some(Box::new(admin)),
            });
        }
        match tokens::refusal(&row, &now) {
            Some((status, detail)) => Err(Refusal {
                identified: Some(Box::new(admin)),
                ..Refusal::detail(status, detail)
            }),
            None => Ok(admin),
        }
    }

    /// `identify_admin_token`: the throttle, the lookup, and who the token acts as.
    fn identify(
        &self,
        parts: &Parts,
        client: IpAddr,
        secret: &str,
        ts: f64,
        started: Instant,
    ) -> Result<(Admin, tokens::TokenRow, String), Refusal> {
        let resolved = throttle::resolve_client(parts, client, &self.trusted);
        let address = resolved
            .attributable
            .then(|| throttle::address_key(&resolved.address));
        let wait = self
            .throttle()
            .retry_after(address.as_deref(), secret, Instant::now());
        if !wait.is_zero() {
            return Err(Refusal {
                retry_after: Some(throttle::retry_after_header(wait)),
                ..Refusal::detail(429, throttle::BEARER_THROTTLED_MESSAGE)
            });
        }
        let found = tokens::find_by_plaintext(&self.conn(), secret).map_err(|e| {
            crate::eprint_line(&format!("auth: reading api_tokens: {e}"));
            Refusal::internal()
        })?;
        let Some((row, now)) = found else {
            self.throttle().unknown(address.as_deref(), Instant::now());
            return Err(Refusal::detail(401, "unknown token"));
        };
        self.throttle().matched(secret);
        let owner = match &row.created_by {
            Some(o) if row.scope == "admin" && !o.is_empty() => o.clone(),
            _ => return Err(Refusal::detail(401, "unknown token")),
        };
        let admin = Admin {
            user: owner,
            principal: format!("admin_token:{}", row.id),
            trail: Some(Trail {
                token_id: row.id.clone(),
                client_ip: reported_client_ip(parts, client),
                peer_ip: client.to_string(),
                ts,
                started,
            }),
        };
        Ok((admin, row, now))
    }

    /// `_session_subject`: a session access JWT of a sign-in that has not ended.
    fn session_subject(&self, token: &str) -> Result<Admin, Refusal> {
        let claims = jwt::decode(token, &self.jwt_secret, unix_now())
            .map_err(|_| Refusal::detail(401, "invalid token"))?;
        if claims.get("typ") != Some(&Value::String("access".into())) {
            return Err(Refusal::detail(401, "wrong token type"));
        }
        let Some(sub) = claims.get("sub").filter(|s| jwt::truthy(s)) else {
            return Err(Refusal::detail(401, "missing subject"));
        };
        let ended = || Refusal::detail(401, "session ended");
        let subject = py_str(sub).ok_or_else(ended)?;
        let sid = match claims.get("sid") {
            Some(Value::String(s)) if !s.is_empty() => s,
            _ => return Err(ended()),
        };
        let active = tokens::session_active(&self.conn(), sid, &subject).map_err(|e| {
            crate::eprint_line(&format!("auth: reading auth_sessions: {e}"));
            Refusal::internal()
        })?;
        if !active {
            return Err(ended());
        }
        Ok(Admin {
            user: subject,
            principal: SESSION_PRINCIPAL.into(),
            trail: None,
        })
    }

    /// Files the request `admin` made in `admin_audit`, as Python does for an admin token
    /// (`path`: the route template). Nothing for a session.
    pub fn audit(
        &self,
        admin: &Admin,
        method: &Method,
        path: &str,
        status: StatusCode,
    ) -> io::Result<()> {
        let Some(t) = &admin.trail else {
            return Ok(());
        };
        self.insert(&Row {
            ts: t.ts,
            token_id: &t.token_id,
            username: &admin.user,
            method: method.as_str(),
            path,
            status,
            started: t.started,
            client_ip: t.client_ip.as_deref(),
            peer_ip: &t.peer_ip,
        })
    }

    /// Files a change a signed-in session made, as the app's own change rows are filed
    /// (`audit_change` in `app/kv/isolation.py` and `app/tokens/permissions.py`): `ts` now,
    /// `token_id` the thing changed, `path` the route template and what was done (cut to
    /// 300 characters), the status answered and the time since `started`, the reported
    /// client address and the socket peer `peer`. Nothing for an admin token: its request
    /// is filed by [`Verifier::audit`] already.
    ///
    /// Blocks on SQLite: an async caller runs it in `spawn_blocking`.
    pub fn record_change(
        &self,
        admin: &Admin,
        parts: &Parts,
        peer: IpAddr,
        change: &Change<'_>,
    ) -> io::Result<()> {
        if admin.trail.is_some() {
            return Ok(());
        }
        let path: String = change.path.chars().take(MAX_CHANGE_PATH_CHARS).collect();
        self.insert(&Row {
            ts: unix_now(),
            token_id: change.target,
            username: &admin.user,
            method: parts.method.as_str(),
            path: &path,
            status: change.status,
            started: change.started,
            client_ip: reported_client_ip(parts, peer).as_deref(),
            peer_ip: &peer.to_string(),
        })
    }

    /// One `admin_audit` row, in its own short transaction.
    fn insert(&self, row: &Row<'_>) -> io::Result<()> {
        let duration_ms = i64::try_from(row.started.elapsed().as_millis()).unwrap_or(i64::MAX);
        let conn = open_existing(&self.db_path).map_err(io::Error::other)?;
        conn.execute(
            "INSERT INTO admin_audit(ts, token_id, username, method, path, status, duration_ms, \
             client_ip, peer_ip) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
            rusqlite::params![
                row.ts,
                row.token_id,
                row.username,
                row.method,
                row.path,
                row.status.as_u16(),
                duration_ms,
                row.client_ip,
                row.peer_ip,
            ],
        )
        .map_err(io::Error::other)?;
        Ok(())
    }
}

/// The longest `path` a change row keeps, in characters (the app's writers cut at 300).
pub const MAX_CHANGE_PATH_CHARS: usize = 300;

/// What a signed-in session changed, for [`Verifier::record_change`].
#[derive(Debug, Clone, Copy)]
pub struct Change<'a> {
    /// What was acted on: the row's `token_id`.
    pub target: &'a str,
    /// The route template, a space, and what was done.
    pub path: &'a str,
    /// The status the caller was answered with.
    pub status: StatusCode,
    /// When the request arrived: the row's `duration_ms` runs from here.
    pub started: Instant,
}

/// An `admin_audit` row, `duration_ms` still to be measured from `started`.
struct Row<'a> {
    ts: f64,
    token_id: &'a str,
    username: &'a str,
    method: &'a str,
    path: &'a str,
    status: StatusCode,
    started: Instant,
    client_ip: Option<&'a str>,
    peer_ip: &'a str,
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::http::Request;

    const JWT_SECRET: &str = "jwt-secret-jwt-secret-jwt-secret-jwt-secret";
    const COOKIE_SECRET: &str = "cookie-secret-cookie-secret-cookie-secret";

    fn setup() -> (tempfile::TempDir, Verifier) {
        let dir = tempfile::tempdir().unwrap();
        let conn = crate::db::open_db(&dir.path().join("vllm-warden.db")).unwrap();
        conn.execute_batch(
            "CREATE TABLE api_tokens (id TEXT, hash TEXT, scope TEXT, created_by TEXT, \
             expires_at TEXT, revoked_at TEXT, paused_at TEXT);
             CREATE TABLE auth_sessions (sid TEXT PRIMARY KEY, kind TEXT NOT NULL, \
             subject TEXT NOT NULL, created_at REAL NOT NULL, revoked_at REAL);
             CREATE TABLE admin_audit (id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL NOT NULL, \
             token_id TEXT NOT NULL, username TEXT NOT NULL, method TEXT NOT NULL, \
             path TEXT NOT NULL, status INTEGER NOT NULL, duration_ms INTEGER NOT NULL, \
             client_ip TEXT, peer_ip TEXT);
             INSERT INTO auth_sessions VALUES ('s1', 'admin', 'admin', 0, NULL);",
        )
        .unwrap();
        for (id, scope, owner, paused) in [
            ("t1", "admin", Some("admin"), None),
            ("t2", "inference", Some("admin"), None),
            ("t3", "admin", None, None),
            ("t4", "admin", Some("admin"), Some("2026-01-01")),
        ] {
            conn.execute(
                "INSERT INTO api_tokens VALUES (?1, ?2, ?3, ?4, NULL, NULL, ?5)",
                rusqlite::params![
                    id,
                    tokens::hash_token(&format!("vwa_{id}")),
                    scope,
                    owner,
                    paused
                ],
            )
            .unwrap();
        }
        let v = Verifier::open_with(dir.path(), &|k| match k {
            "VW_JWT_SECRET" => Some(format!("  {JWT_SECRET}\n")),
            "VW_COOKIE_SECRET" => Some(COOKIE_SECRET.into()),
            _ => None,
        })
        .unwrap();
        (dir, v)
    }

    fn req(method: &str, headers: &[(&str, &str)]) -> Parts {
        let mut b = Request::builder().method(method).uri("/x");
        for (k, v) in headers {
            b = b.header(*k, *v);
        }
        b.body(()).unwrap().into_parts().0
    }

    fn peer() -> IpAddr {
        "127.0.0.1".parse().unwrap()
    }

    fn access(claims: Value) -> String {
        jwt::encode_for_test(&json!({"alg": "HS256", "typ": "JWT"}), &claims, JWT_SECRET)
    }

    fn detail_of(r: &Refusal) -> (u16, String) {
        (
            r.status.as_u16(),
            String::from_utf8(r.body_bytes()).unwrap(),
        )
    }

    #[test]
    fn bearer_parsing_matches_python() {
        let b = |v: &str| bearer_token(&req("GET", &[("authorization", v)]));
        assert_eq!(b("Bearer abc").as_deref(), Some("abc"));
        assert_eq!(b("  bEaReR \t abc def  ").as_deref(), Some("abc def"));
        assert_eq!(b("Bearer"), None);
        assert_eq!(b("Bearer   "), None);
        assert_eq!(b("Basic abc"), None);
        assert_eq!(bearer_token(&req("GET", &[])), None);
    }

    #[test]
    fn a_session_and_its_refusals() {
        let (_d, v) = setup();
        let good = json!({"sub": "admin", "typ": "access", "sid": "s1", "exp": 4_000_000_000u64});
        let ok = v
            .check(
                &req(
                    "GET",
                    &[("authorization", &format!("Bearer {}", access(good.clone())))],
                ),
                peer(),
                Need::Any,
            )
            .unwrap();
        assert_eq!(
            (ok.user.as_str(), ok.principal.as_str()),
            ("admin", "session")
        );
        let refused = |claims: Value| {
            let h = format!("Bearer {}", access(claims));
            detail_of(
                &v.check(&req("GET", &[("authorization", &h)]), peer(), Need::Any)
                    .unwrap_err(),
            )
        };
        let mut c = good.clone();
        c["typ"] = json!("refresh");
        assert_eq!(refused(c), (401, r#"{"detail":"wrong token type"}"#.into()));
        let mut c = good.clone();
        c["sub"] = json!("");
        assert_eq!(refused(c), (401, r#"{"detail":"missing subject"}"#.into()));
        let mut c = good.clone();
        c["sid"] = json!("s2");
        assert_eq!(refused(c), (401, r#"{"detail":"session ended"}"#.into()));
        let mut c = good.clone();
        c["exp"] = json!(1);
        assert_eq!(refused(c), (401, r#"{"detail":"invalid token"}"#.into()));
        let r = v.check(&req("GET", &[]), peer(), Need::Any).unwrap_err();
        assert_eq!(
            detail_of(&r),
            (401, r#"{"detail":"missing bearer token"}"#.into())
        );
    }

    #[test]
    fn admin_tokens_and_the_audit_row() {
        let (d, v) = setup();
        let h = |t: &str| format!("Bearer {t}");
        let ok = v
            .check(
                &req(
                    "GET",
                    &[
                        ("authorization", &h("vwa_t1")),
                        ("x-forwarded-for", "192.0.2.9, 10.0.0.1"),
                    ],
                ),
                peer(),
                Need::Any,
            )
            .unwrap();
        assert_eq!(ok.principal, "admin_token:t1");
        v.audit(&ok, &Method::GET, "/api/thing", StatusCode::OK)
            .unwrap();
        let r = v
            .check(
                &req("GET", &[("authorization", &h("vwa_t4"))]),
                peer(),
                Need::Any,
            )
            .unwrap_err();
        assert_eq!(detail_of(&r), (403, r#"{"detail":"token paused"}"#.into()));
        assert!(r.identified.is_some());
        let r = v
            .check(
                &req("POST", &[("authorization", &h("vwa_t4"))]),
                peer(),
                Need::SessionOnly,
            )
            .unwrap_err();
        assert_eq!(r.status, StatusCode::FORBIDDEN);
        assert_eq!(r.body["detail"]["error_code"], "session_only");
        for unknown in ["vwa_t2", "vwa_t3", "vwa_nope"] {
            let r = v
                .check(
                    &req("GET", &[("authorization", &h(unknown))]),
                    peer(),
                    Need::Any,
                )
                .unwrap_err();
            assert_eq!(
                detail_of(&r),
                (401, r#"{"detail":"unknown token"}"#.into()),
                "{unknown}"
            );
            assert!(r.identified.is_none());
        }
        // A session is never audited.
        let s = Admin {
            user: "admin".into(),
            principal: "session".into(),
            trail: None,
        };
        v.audit(&s, &Method::GET, "/api/thing", StatusCode::OK)
            .unwrap();
        let conn = Connection::open(d.path().join("vllm-warden.db")).unwrap();
        let rows: Vec<String> = conn
            .prepare(
                "SELECT token_id || ' ' || username || ' ' || method || ' ' || path || ' ' \
                 || status || ' ' || client_ip || ' ' || peer_ip FROM admin_audit",
            )
            .unwrap()
            .query_map([], |r| r.get(0))
            .unwrap()
            .collect::<Result<_, _>>()
            .unwrap();
        assert_eq!(
            rows,
            vec!["t1 admin GET /api/thing 200 192.0.2.9 127.0.0.1"]
        );
    }

    #[test]
    fn a_change_is_recorded_for_a_session_and_not_for_an_admin_token() {
        let (d, v) = setup();
        let good = json!({"sub": "admin", "typ": "access", "sid": "s1", "exp": 4_000_000_000u64});
        let bearer = format!("Bearer {}", access(good));
        let parts = req(
            "PUT",
            &[
                ("authorization", &bearer),
                ("x-forwarded-for", "192.0.2.9, 10.0.0.1"),
            ],
        );
        let session = v.check(&parts, peer(), Need::SessionOnly).unwrap();
        let before = unix_now();
        let started = Instant::now() - std::time::Duration::from_millis(40);
        v.record_change(
            &session,
            &parts,
            peer(),
            &Change {
                target: "m-1",
                path: "/api/thing/{id} thing:go",
                status: StatusCode::CONFLICT,
                started,
            },
        )
        .unwrap();
        // Capped at 300 characters, as the app's writers cap theirs.
        let long = format!("/api/thing {}", "é".repeat(400));
        v.record_change(
            &session,
            &req("POST", &[("x-real-ip", "192.0.2.10")]),
            peer(),
            &Change {
                target: "thing",
                path: &long,
                status: StatusCode::OK,
                started: Instant::now(),
            },
        )
        .unwrap();
        // An admin token's request is filed by `audit` already: nothing more here.
        let token = v
            .check(
                &req("PUT", &[("authorization", "Bearer vwa_t1")]),
                peer(),
                Need::Any,
            )
            .unwrap();
        v.record_change(
            &token,
            &parts,
            peer(),
            &Change {
                target: "m-1",
                path: "/api/thing/{id} thing:go",
                status: StatusCode::OK,
                started,
            },
        )
        .unwrap();
        let after = unix_now();
        let conn = Connection::open(d.path().join("vllm-warden.db")).unwrap();
        type Row = (
            f64,
            String,
            String,
            String,
            String,
            i64,
            i64,
            Option<String>,
            Option<String>,
        );
        let rows: Vec<Row> = conn
            .prepare(
                "SELECT ts, token_id, username, method, path, status, duration_ms, client_ip, \
                 peer_ip FROM admin_audit ORDER BY id",
            )
            .unwrap()
            .query_map([], |r| {
                Ok((
                    r.get(0)?,
                    r.get(1)?,
                    r.get(2)?,
                    r.get(3)?,
                    r.get(4)?,
                    r.get(5)?,
                    r.get(6)?,
                    r.get(7)?,
                    r.get(8)?,
                ))
            })
            .unwrap()
            .collect::<Result<_, _>>()
            .unwrap();
        assert_eq!(rows.len(), 2, "{rows:?}");
        let (ts, token_id, username, method, path, status, ms, client, peer_ip) = &rows[0];
        assert!(before <= *ts && *ts <= after, "{ts}");
        assert_eq!(
            (
                token_id.as_str(),
                username.as_str(),
                method.as_str(),
                path.as_str(),
                *status,
                client.as_deref(),
                peer_ip.as_deref(),
            ),
            (
                "m-1",
                "admin",
                "PUT",
                "/api/thing/{id} thing:go",
                409,
                Some("192.0.2.9"),
                Some("127.0.0.1"),
            )
        );
        assert!((40..10_000).contains(ms), "{ms}");
        let second = &rows[1];
        assert_eq!(
            (second.1.as_str(), second.3.as_str(), second.5),
            ("thing", "POST", 200)
        );
        assert_eq!(second.4.chars().count(), 300);
        assert!(long.starts_with(&second.4));
        assert_eq!(second.7.as_deref(), Some("192.0.2.10"));
    }

    #[test]
    fn unknown_secrets_lock_an_attributable_address() {
        let (_d, v) = setup();
        let get = |secret: &str, xff: &str| {
            v.check(
                &req(
                    "GET",
                    &[
                        ("authorization", &format!("Bearer {secret}")),
                        ("x-forwarded-for", xff),
                    ],
                ),
                peer(),
                Need::Any,
            )
        };
        for i in 0..20 {
            assert_eq!(
                get(&format!("vwa_guess{i}"), "192.0.2.77")
                    .unwrap_err()
                    .status
                    .as_u16(),
                401
            );
        }
        let r = get("vwa_guess", "192.0.2.77").unwrap_err();
        assert_eq!(
            detail_of(&r),
            (
                429,
                r#"{"detail":"too many requests with unknown tokens; retry later"}"#.into()
            )
        );
        assert_eq!(r.retry_after, Some(30));
        assert!(get("vwa_guess", "192.0.2.78").is_err_and(|r| r.status.as_u16() == 401));
        // Unattributable (a private hop): never locked.
        for _ in 0..25 {
            assert_eq!(
                get("vwa_guess", "10.0.0.9").unwrap_err().status.as_u16(),
                401
            );
        }
    }

    #[test]
    fn a_database_error_is_pythons_plain_text_500() {
        let (d, v) = setup();
        let conn = Connection::open(d.path().join("vllm-warden.db")).unwrap();
        conn.execute_batch("ALTER TABLE api_tokens RENAME TO api_tokens_gone")
            .unwrap();
        let r = v
            .check(
                &req("GET", &[("authorization", "Bearer vwa_t1")]),
                peer(),
                Need::Any,
            )
            .unwrap_err();
        assert_eq!(r.status, StatusCode::INTERNAL_SERVER_ERROR);
        // starlette.responses.PlainTextResponse("Internal Server Error", status_code=500)
        assert_eq!(r.body_bytes(), b"Internal Server Error");
        assert_eq!(r.content_type(), "text/plain; charset=utf-8");
        assert!(r.identified.is_none());
        let ok = Refusal::detail(401, "x");
        assert_eq!(ok.content_type(), "application/json");
    }

    #[test]
    fn audit_never_creates_the_database() {
        let (d, v) = setup();
        let admin = v
            .check(
                &req("GET", &[("authorization", "Bearer vwa_t1")]),
                peer(),
                Need::Any,
            )
            .unwrap();
        drop(v);
        for f in ["vllm-warden.db", "vllm-warden.db-wal", "vllm-warden.db-shm"] {
            let _ = std::fs::remove_file(d.path().join(f));
        }
        let (_d2, v2) = setup();
        let gone = Verifier {
            db_path: d.path().join("vllm-warden.db"),
            ..v2
        };
        assert!(gone
            .audit(&admin, &Method::GET, "/api/thing", StatusCode::OK)
            .is_err());
        let left: Vec<_> = std::fs::read_dir(d.path()).unwrap().collect();
        assert!(left.is_empty(), "audit created {left:?}");
    }

    #[test]
    fn opening_needs_the_secrets() {
        let dir = tempfile::tempdir().unwrap();
        let env_ok = |k: &str| (k == "VW_COOKIE_SECRET").then(|| COOKIE_SECRET.to_string());
        // No VW_JWT_SECRET and no file: Python has not started yet.
        assert!(Verifier::open_with(dir.path(), &env_ok).is_err());
        std::fs::write(dir.path().join("jwt_secret"), " \n").unwrap();
        assert!(
            Verifier::open_with(dir.path(), &env_ok).is_err(),
            "empty file"
        );
        std::fs::write(dir.path().join("jwt_secret"), "from-the-file\n").unwrap();
        assert_eq!(jwt_secret(dir.path(), &env_ok).unwrap(), "from-the-file");
        assert!(cookie_secret(&|_| Some("short".into())).is_err());
        assert!(cookie_secret(&|_| Some(format!("{COOKIE_SECRET} x"))).is_err());
    }
}
