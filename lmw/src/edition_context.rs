//! What an edition is given at start ([`StartContext`], for
//! [`Edition::prepare`](crate::edition::Edition::prepare)), and what its routes are given: the sign-in verifier, the Python app behind the
//! front door, and the data dir.
//!
//! [`run`](crate::run::run) opens it once the Python app is ready, never before: on a
//! fresh data dir the JWT secret file the verifier reads does not exist until the app's
//! start-up has created it. When it still does not open, lmw logs why and serves without
//! the edition's routes (their paths then reach the app), so the context can never stop
//! lmw from starting.

use std::collections::HashMap;
use std::io;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use crate::auth::Verifier;
use crate::forward::Upstream;

pub struct EditionContext {
    /// Who a request is. `check` blocks on SQLite: call it in `spawn_blocking`.
    pub verifier: Arc<Verifier>,
    /// The Python app, for [`forward`](crate::forward::forward).
    pub upstream: Upstream,
    pub data_dir: PathBuf,
    /// This box's `api_tokens`, by id. An empty [`MemoryTokens`] until S2-2, so every
    /// lookup is None; nothing reads it before S2-12.
    pub tokens: Arc<dyn TokenLookup>,
}

impl EditionContext {
    /// Opens the verifier over `data_dir` (reading the process environment). Blocks on
    /// SQLite.
    pub fn open(data_dir: PathBuf, upstream: Upstream) -> io::Result<EditionContext> {
        EditionContext::open_with(data_dir, upstream, &|k| std::env::var(k).ok())
    }

    /// [`EditionContext::open`] with the environment given as a lookup.
    pub fn open_with(
        data_dir: PathBuf,
        upstream: Upstream,
        env: &dyn Fn(&str) -> Option<String>,
    ) -> io::Result<EditionContext> {
        let verifier = Verifier::open_with(&data_dir, env)?;
        Ok(EditionContext {
            verifier: Arc::new(verifier),
            upstream,
            data_dir,
            tokens: Arc::new(MemoryTokens::default()),
        })
    }
}

/// Who the entry box authenticated.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Principal {
    /// An API token: its `api_tokens.id` and `api_tokens.hash` (the sha256 hex digest of
    /// the secret), never the secret itself.
    Token { id: String, hash: String },
    /// A signed-in session, by its subject.
    Session(String),
}

/// What a serving box takes from the entry box instead of authenticating again.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ForwardedIdentity {
    pub principal: Principal,
    /// The resolved served model name.
    pub model: String,
    /// The scope the entry box authorized the request under (`api_tokens.scope`).
    pub scope: String,
    /// The same value as [`TokenRecord::kv_tenant_id`]: `api_tokens.kv_tenant_id`, never
    /// empty.
    pub kv_tenant_id: String,
    /// The entry box's request id.
    pub request_id: String,
}

/// Where a token stands, computed by the core with auth's ladder: expired, then revoked,
/// then paused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenLiveness {
    Live,
    Expired,
    Revoked,
    Paused,
}

/// One `api_tokens` row as the core hands it over.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TokenRecord {
    /// `api_tokens.id`.
    pub id: String,
    /// `api_tokens.hash`: the sha256 hex digest of the secret.
    pub hash: String,
    /// `api_tokens.scope`.
    pub scope: String,
    /// `api_tokens.kv_tenant_id`, the key family's id, which is never empty (migration
    /// 0060).
    pub kv_tenant_id: String,
    /// `api_tokens.allowed_models`: None allows every model.
    pub allowed_models: Option<Vec<String>>,
    pub liveness: TokenLiveness,
}

/// The token store could not be read.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LookupError {
    /// Why, for the log; never sent to a client.
    Unavailable(String),
}

/// This box's `api_tokens`, by id.
pub trait TokenLookup: Send + Sync + 'static {
    /// The record with this id, None when there is none.
    fn by_id(&self, id: &str) -> Result<Option<TokenRecord>, LookupError>;
}

/// A [`TokenLookup`] over rows held in memory, which can be set to fail.
#[derive(Debug, Default)]
pub struct MemoryTokens {
    rows: Mutex<HashMap<String, TokenRecord>>,
    error: Mutex<Option<LookupError>>,
}

impl MemoryTokens {
    /// Adds `rec` under its id, over any row with the same id.
    pub fn insert(&self, rec: TokenRecord) {
        let mut rows = self.rows.lock().unwrap_or_else(|e| e.into_inner());
        rows.insert(rec.id.clone(), rec);
    }

    /// Makes every lookup answer `err` while it is Some.
    pub fn fail_with(&self, err: Option<LookupError>) {
        *self.error.lock().unwrap_or_else(|e| e.into_inner()) = err;
    }
}

impl TokenLookup for MemoryTokens {
    fn by_id(&self, id: &str) -> Result<Option<TokenRecord>, LookupError> {
        if let Some(err) = &*self.error.lock().unwrap_or_else(|e| e.into_inner()) {
            return Err(err.clone());
        }
        let rows = self.rows.lock().unwrap_or_else(|e| e.into_inner());
        Ok(rows.get(id).cloned())
    }
}

/// This box's load, when it can serve the model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LocalLoad {
    pub running: u64,
    pub queued: u64,
    pub capacity: u64,
}

/// Whether this box can serve the requested model now.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LocalReadiness {
    Ready(LocalLoad),
    NotReady,
}

/// What the requested model is served by.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum TargetKind {
    /// An engine on a box of this install.
    Engine,
    /// An external provider.
    External,
}

/// What [`RequestHook::route`] is asked about. Built with [`RouteRequest::new`]; the other
/// fields are set by assignment.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct RouteRequest<'a> {
    pub request_id: &'a str,
    pub path: &'a str,
    pub model: &'a str,
    pub principal: &'a Principal,
    pub local: LocalReadiness,
    pub conversation_head: Option<&'a [u8]>,
    pub hop: u8,
    pub stream: bool,
    /// The request was forwarded to this box already.
    pub inbound_forwarded: bool,
    pub target: TargetKind,
}

impl<'a> RouteRequest<'a> {
    /// conversation_head None, hop 0, stream false, inbound_forwarded false.
    pub fn new(
        request_id: &'a str,
        path: &'a str,
        model: &'a str,
        principal: &'a Principal,
        local: LocalReadiness,
        target: TargetKind,
    ) -> Self {
        RouteRequest {
            request_id,
            path,
            model,
            principal,
            local,
            conversation_head: None,
            hop: 0,
            stream: false,
            inbound_forwarded: false,
            target,
        }
    }
}

/// A peer box, by the edition's name for it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PeerRef(pub String);

/// Where a failed forward may be retried.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RetryTo {
    Local,
    Peer(PeerRef),
}

/// What [`RequestHook::route`] decided.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Route {
    /// Serve on this box.
    Local,
    /// Send to `peer`; on a retryable failure, try `retry`.
    Forward {
        peer: PeerRef,
        retry: Option<RetryTo>,
    },
    /// Answer the client with this error.
    Refuse {
        status: u16,
        code: &'static str,
        message: String,
    },
}

/// Why [`RequestHook::forward`] did not get a response from the peer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ForwardFailure {
    /// Nothing reached the peer's engine, so the request may be sent elsewhere.
    pub retry_allowed: bool,
    pub status: u16,
    pub code: String,
    pub message: String,
}

/// A model ready on peers. Built with [`RemoteModel::new`]; the other fields are set by
/// assignment.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct RemoteModel {
    pub id: String,
    pub peers: Vec<PeerRef>,
    pub max_model_len: Option<u32>,
}

impl RemoteModel {
    /// max_model_len None.
    pub fn new(id: String, peers: Vec<PeerRef>) -> Self {
        RemoteModel {
            id,
            peers,
            max_model_len: None,
        }
    }
}

/// A request this box served, for [`RequestHook::served`].
#[derive(Debug, Clone, Copy)]
pub struct Served<'a> {
    pub model: &'a str,
    pub conversation_head: Option<&'a [u8]>,
    pub hop: u8,
}

/// A boxed future that can be sent between threads.
pub type BoxFuture<'a, T> = std::pin::Pin<Box<dyn std::future::Future<Output = T> + Send + 'a>>;

/// An edition's say in where a `/v1` request is served.
pub trait RequestHook: Send + Sync + 'static {
    /// Where to serve `req`. Sync and does no I/O; it runs under the core's
    /// `catch_unwind`, and a panic means [`Route::Local`]. It is still called for
    /// [`TargetKind::External`], so an edition can `Refuse`; a `Forward` on External is
    /// ignored and logged. It must not put request data (model, principal, ids) in a panic
    /// message: the default panic hook prints it.
    fn route(&self, req: &RouteRequest<'_>) -> Route;

    /// Sends `req` to `peer` as `identity`.
    fn forward<'a>(
        &'a self,
        peer: &'a PeerRef,
        identity: &'a ForwardedIdentity,
        req: axum::http::Request<bytes::Bytes>,
    ) -> BoxFuture<'a, Result<axum::http::Response<axum::body::Body>, ForwardFailure>>;

    /// The identity a forwarded request carries. Called only by the core's InboundService
    /// on the tunnel listener; it reads `parts.extensions`, never headers, because the
    /// tunnel listener strips `x-lmw-*`.
    fn inbound_identity(&self, parts: &axum::http::request::Parts) -> Option<ForwardedIdentity>;

    /// The models ready on peers only. External models are never among them, and a local
    /// model wins on an id clash.
    fn remote_models(&self) -> Vec<RemoteModel> {
        Vec::new()
    }

    /// A request this box served. Never called for [`TargetKind::External`].
    fn served(&self, _ev: &Served<'_>) {}
}

/// Where Prompt Lens keeps request text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LensStorage {
    /// On disk, as today.
    Stored,
    /// In memory only, for `window` after the request.
    MemoryOnly { window: std::time::Duration },
}

/// How Prompt Lens treats request text: where it is kept and whether an admin sees it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LensPolicy {
    storage: LensStorage,
    admin_sees_text: bool,
}

impl LensPolicy {
    /// The longest memory-only window, in seconds: a day.
    const MAX_WINDOW_SECS: u32 = 86400;

    /// Text is stored, and an admin sees it.
    pub fn stored() -> Self {
        LensPolicy {
            storage: LensStorage::Stored,
            admin_sees_text: true,
        }
    }

    /// Text is held in memory only, for `window_secs` after the request, and only its key
    /// holder sees it.
    ///
    /// # Panics
    ///
    /// When `window_secs` is outside 1..=86400.
    pub fn holder_memory(window_secs: u32) -> Self {
        assert!(
            (1..=Self::MAX_WINDOW_SECS).contains(&window_secs),
            "the memory-only window must be 1..=86400 seconds, not {window_secs}"
        );
        LensPolicy {
            storage: LensStorage::MemoryOnly {
                window: std::time::Duration::from_secs(u64::from(window_secs)),
            },
            admin_sees_text: false,
        }
    }

    pub fn storage(&self) -> LensStorage {
        self.storage
    }

    pub fn admin_sees_text(&self) -> bool {
        self.admin_sees_text
    }

    pub fn is_memory_only(&self) -> bool {
        matches!(self.storage, LensStorage::MemoryOnly { .. })
    }

    /// The `LMW_LENS_POLICY` value: `stored` or `holder-memory:<secs>`.
    pub fn env_value(&self) -> String {
        match self.storage {
            LensStorage::Stored => "stored".to_string(),
            LensStorage::MemoryOnly { window } => format!("holder-memory:{}", window.as_secs()),
        }
    }
}

/// Who reads a Prompt Lens record.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LensReader {
    /// The key holder, by the key family's id.
    Holder { kv_tenant_id: String },
    /// An admin, by subject.
    Admin { subject: String },
}

/// Why a Prompt Lens read is refused.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LensDenied {
    NotYours,
    Gone,
    Disabled,
}

/// Where Prompt Lens records go. It gains its event and read methods in S2-8; editions do
/// not implement it before then.
pub trait LensSink: Send + Sync + 'static {
    fn policy(&self) -> LensPolicy;
}

/// A lookup of environment variables.
pub type EnvLookup = Box<dyn Fn(&str) -> Option<String> + Send + Sync>;

/// What [`Edition::prepare`](crate::edition::Edition::prepare) is given: the data dir and
/// the environment, to which it may add. Nothing here touches the process environment:
/// the values set are handed to lmw's own readers and to the app's environment by
/// [`run`](crate::run::run). Built with [`StartContext::new`] or
/// [`StartContext::with_env`]; more may be added to it.
#[non_exhaustive]
pub struct StartContext {
    pub data_dir: PathBuf,
    env: EnvLookup,
    set: Mutex<Vec<(String, String)>>,
}

impl StartContext {
    /// Over the process environment.
    pub fn new(data_dir: PathBuf) -> StartContext {
        StartContext::with_env(data_dir, Box::new(|k| std::env::var(k).ok()))
    }

    /// Over the environment given as a lookup.
    pub fn with_env(data_dir: PathBuf, env: EnvLookup) -> StartContext {
        StartContext {
            data_dir,
            env,
            set: Mutex::new(Vec::new()),
        }
    }

    /// The value set with [`StartContext::set_env`], else the environment's.
    pub fn var(&self, name: &str) -> Option<String> {
        self.env_overrides().lookup(name, &*self.env)
    }

    /// Sets `name` for lmw and the app, over the environment's value (and so over the
    /// install's env file, which reaches both through the environment). The last value
    /// set for a name counts. See [`EnvOverrides`]: this deliberately wins over a value
    /// the operator set.
    pub fn set_env(&self, name: &str, value: impl Into<String>) {
        let mut set = self.set.lock().unwrap_or_else(|e| e.into_inner());
        let value = value.into();
        match set.iter_mut().find(|(k, _)| k == name) {
            Some(entry) => entry.1 = value,
            None => set.push((name.to_string(), value)),
        }
    }

    /// Every variable set, in the order first set.
    pub fn env_overrides(&self) -> EnvOverrides {
        EnvOverrides(self.set.lock().unwrap_or_else(|e| e.into_inner()).clone())
    }
}

/// The variables an edition set at start, laid over the environment.
///
/// They deliberately override values the operator set (in the process environment or the
/// install's env file): an edition sets a variable because the value must be its own, for
/// example a key every box of a group must share. An operator who wants their own value
/// configures the edition, not the variable. `Debug` shows the names only: the values may
/// be secrets.
#[derive(Clone, Default, PartialEq, Eq)]
pub struct EnvOverrides(pub Vec<(String, String)>);

impl std::fmt::Debug for EnvOverrides {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_list()
            .entries(self.0.iter().map(|(k, _)| k))
            .finish()
    }
}

impl EnvOverrides {
    /// `name`'s value set here, else `env`'s.
    pub fn lookup(&self, name: &str, env: &dyn Fn(&str) -> Option<String>) -> Option<String> {
        match self.0.iter().find(|(k, _)| k == name) {
            Some((_, v)) => Some(v.clone()),
            None => env(name),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn a_data_dir_the_app_has_not_started_in_does_not_open() {
        // No JWT secret file and none in the environment: an error to report, not a
        // panic or a file created.
        let dir = tempfile::tempdir().unwrap();
        let opened =
            EditionContext::open_with(dir.path().to_path_buf(), Upstream::new(1), &|_| None);
        assert!(opened.is_err());
        assert!(!dir.path().join("jwt_secret").exists());
    }

    fn start(env: &'static [(&'static str, &'static str)]) -> StartContext {
        StartContext::with_env(
            PathBuf::from("/nonexistent"),
            Box::new(move |k| {
                env.iter()
                    .find(|(name, _)| *name == k)
                    .map(|(_, v)| v.to_string())
            }),
        )
    }

    #[test]
    fn a_start_context_reads_the_environment_it_was_given() {
        let ctx = start(&[("VW_X", "from-env")]);
        assert_eq!(ctx.var("VW_X").as_deref(), Some("from-env"));
        assert_eq!(ctx.var("VW_Y"), None);
        assert!(ctx.env_overrides().is_empty());
    }

    #[test]
    fn a_value_set_in_the_start_context_wins_over_the_environment() {
        let ctx = start(&[("VW_X", "from-env")]);
        ctx.set_env("VW_X", "set-by-the-edition");
        ctx.set_env("VW_Z", "new");
        // Set twice: the last value counts, once.
        ctx.set_env("VW_Z", "newer");
        assert_eq!(ctx.var("VW_X").as_deref(), Some("set-by-the-edition"));
        assert_eq!(
            ctx.env_overrides(),
            EnvOverrides(vec![
                ("VW_X".to_string(), "set-by-the-edition".to_string()),
                ("VW_Z".to_string(), "newer".to_string()),
            ])
        );
    }

    #[test]
    fn overrides_show_their_names_not_their_values() {
        let overrides = EnvOverrides(vec![("VW_X".to_string(), "secret-value".to_string())]);
        assert_eq!(format!("{overrides:?}"), r#"["VW_X"]"#);
    }

    #[test]
    fn overrides_lay_over_a_lookup() {
        let overrides = EnvOverrides(vec![("VW_X".to_string(), "over".to_string())]);
        let env = |k: &str| (k == "VW_X" || k == "VW_Y").then(|| "under".to_string());
        assert_eq!(overrides.lookup("VW_X", &env).as_deref(), Some("over"));
        assert_eq!(overrides.lookup("VW_Y", &env).as_deref(), Some("under"));
        assert_eq!(overrides.lookup("VW_Z", &env), None);
    }

    #[test]
    fn the_secrets_an_edition_sets_open_the_verifier() {
        // No secret in the environment or the data dir; the edition set both.
        let dir = tempfile::tempdir().unwrap();
        crate::db::open_db(&dir.path().join("vllm-warden.db")).unwrap();
        let overrides = EnvOverrides(vec![
            (
                "VW_JWT_SECRET".to_string(),
                "jwt-secret-jwt-secret-jwt-secret-jwt-secret".to_string(),
            ),
            (
                "VW_COOKIE_SECRET".to_string(),
                "cookie-secret-cookie-secret-cookie-secret".to_string(),
            ),
        ]);
        let opened = EditionContext::open_with(dir.path().to_path_buf(), Upstream::new(1), &|k| {
            overrides.lookup(k, &|_| None)
        });
        assert!(opened.is_ok());
    }

    /// A context opened over a migrated data dir with both sign-in secrets given.
    fn opened(dir: &std::path::Path) -> EditionContext {
        crate::db::open_db(&dir.join("vllm-warden.db")).unwrap();
        EditionContext::open_with(dir.to_path_buf(), Upstream::new(1), &|k| match k {
            "VW_JWT_SECRET" => Some("jwt-secret-jwt-secret-jwt-secret-jwt-secret".into()),
            "VW_COOKIE_SECRET" => Some("cookie-secret-cookie-secret-cookie-secret".into()),
            _ => None,
        })
        .unwrap()
    }

    fn record(id: &str) -> TokenRecord {
        TokenRecord {
            id: id.to_string(),
            hash: "ab".repeat(32),
            scope: "inference".to_string(),
            kv_tenant_id: "family-1".to_string(),
            allowed_models: None,
            liveness: TokenLiveness::Live,
        }
    }

    #[test]
    fn route_request_new_has_the_defaults() {
        let principal = Principal::Session("admin".to_string());
        let req = RouteRequest::new(
            "req-1",
            "/v1/chat/completions",
            "m",
            &principal,
            LocalReadiness::NotReady,
            TargetKind::Engine,
        );
        assert_eq!(req.conversation_head, None);
        assert_eq!(req.hop, 0);
        assert!(!req.stream);
        assert!(!req.inbound_forwarded);
        assert_eq!(req.target, TargetKind::Engine);
        assert_eq!(req.request_id, "req-1");
        assert_eq!(req.path, "/v1/chat/completions");
        assert_eq!(req.model, "m");
        assert_eq!(req.principal, &principal);
        assert_eq!(req.local, LocalReadiness::NotReady);
    }

    #[test]
    fn remote_model_new_has_no_max_model_len() {
        let m = RemoteModel::new("m".to_string(), vec![PeerRef("box-2".to_string())]);
        assert_eq!(m.id, "m");
        assert_eq!(m.peers, vec![PeerRef("box-2".to_string())]);
        assert_eq!(m.max_model_len, None);
    }

    #[test]
    fn lens_policy_env_values() {
        assert_eq!(LensPolicy::stored().env_value(), "stored");
        assert_eq!(LensPolicy::stored().storage(), LensStorage::Stored);
        assert!(LensPolicy::stored().admin_sees_text());
        assert!(!LensPolicy::stored().is_memory_only());
        let memory = LensPolicy::holder_memory(900);
        assert_eq!(memory.env_value(), "holder-memory:900");
        assert_eq!(
            memory.storage(),
            LensStorage::MemoryOnly {
                window: Duration::from_secs(900)
            }
        );
        assert!(!memory.admin_sees_text());
        assert!(memory.is_memory_only());
        // The bounds themselves are allowed.
        assert_eq!(LensPolicy::holder_memory(1).env_value(), "holder-memory:1");
        assert_eq!(
            LensPolicy::holder_memory(86400).env_value(),
            "holder-memory:86400"
        );
    }

    #[test]
    #[should_panic(expected = "the memory-only window must be 1..=86400 seconds")]
    fn holder_memory_zero_panics() {
        LensPolicy::holder_memory(0);
    }

    #[test]
    #[should_panic(expected = "the memory-only window must be 1..=86400 seconds")]
    fn holder_memory_over_a_day_panics() {
        LensPolicy::holder_memory(86401);
    }

    #[test]
    fn memory_tokens_answers_inserted_rows_and_errors() {
        let tokens = MemoryTokens::default();
        assert_eq!(tokens.by_id("x"), Ok(None));
        tokens.insert(record("x"));
        assert_eq!(tokens.by_id("x"), Ok(Some(record("x"))));
        assert_eq!(tokens.by_id("y"), Ok(None));
        tokens.fail_with(Some(LookupError::Unavailable("db".into())));
        assert_eq!(
            tokens.by_id("x"),
            Err(LookupError::Unavailable("db".into()))
        );
        tokens.fail_with(None);
        assert_eq!(tokens.by_id("x"), Ok(Some(record("x"))));
    }

    #[test]
    fn opened_context_has_an_empty_token_lookup() {
        let dir = tempfile::tempdir().unwrap();
        let ctx = opened(dir.path());
        assert_eq!(ctx.tokens.by_id("any"), Ok(None));
    }
}
