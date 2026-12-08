//! The load runner: one tokio task per load that `lmw` runs after the spawn, a port of the
//! part of `start_engine` (`app/models/routes_api.py`) between the spawn and the warm-up:
//! the health wait (`wait_for_health`, `app/runtime/supervisor.py`) and the progress
//! watcher (`watch_load`, `app/runtime/load_progress/watcher.py`) side by side, sharing one
//! stop signal and the tracker.
//!
//! The runner never writes anything outside `lmw` and never unloads: it records the
//! load's outcome ([`LoadOutcome`]) through its [`LoadHost`] (the model table) and Python
//! acts on it exactly as it acts today on the health wait's result and the give-up
//! handler (MR4b-2 rulings).
//!
//! - `healthy`: the health endpoint answered 200. The watcher keeps ticking through the
//!   warm-up (Python's warm-up is a progress step and the stall policy still applies) until
//!   the `ready` transition marks the tracker done, a give-up, or a stop. A give-up after
//!   `healthy` replaces it with `gave_up` (Python's `stop_event` set during the warm-up).
//! - `health_timeout`: the hard deadline (`policy.max_s` from the runner start) passed while
//!   the engine still runs; the engine is left running.
//! - `gave_up`: the stall policy, or (MLX only) the engine's own fatal load line, gave up.
//!   Recorded once, and only while the load is still current.
//! - `stopped`: the engine exited, was unloaded, or a newer load superseded this one.
//!
//! When the runner ends it finishes its own generation's progress entry (Python's
//! `finally`), except after `healthy`, where the entry lives on until `ready` (or a stop).
//!
//! Blocking work (the log follower's open and reads) runs in `spawn_blocking`, never on an
//! async worker: an engine log of tens of MB at the start costs one `stat`.

use std::any::Any;
use std::collections::{BTreeMap, HashMap};
use std::future::Future;
use std::panic::AssertUnwindSafe;
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::{Arc, Mutex, OnceLock};
use std::task::{Context, Poll};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use bytes::Bytes;
use http_body_util::Empty;
use hyper::Uri;
use hyper_util::client::legacy::connect::HttpConnector;
use hyper_util::client::legacy::Client;
use hyper_util::rt::TokioExecutor;
use serde::Deserialize;
use serde_json::{json, Value};
use tokio::sync::watch;
use tokio::task::JoinHandle;

use super::diagnose::mlx::fatal_load_line;
use super::follow::LogFollower;
use super::parse::{parse_llamacpp_line, parse_vllm_line, split_log_chunk, LogEvent, Step};
use super::policy::{evaluate, StallPolicy, Verdict, VerdictState};
use super::proxy::{EnvSource, ProxyMap, ProxyUrl, Route};
use super::registry::{lock_tracker, Registry, SharedTracker};
use super::tracker::VitalsSample;
use crate::engine::say;

// ---------------------------------------------------------------------------
// Clock
// ---------------------------------------------------------------------------

/// The runner's two clocks: monotonic seconds (`time.monotonic()`, the tracker's clock)
/// and Unix seconds (`datetime.now(UTC)`, the snapshot's wall clock).
pub trait Clock: Send + Sync {
    fn now(&self) -> f64;
    fn wall(&self) -> f64;
}

/// Seconds since a process-wide monotonic base (the first call).
pub fn monotonic_s() -> f64 {
    static BASE: OnceLock<Instant> = OnceLock::new();
    BASE.get_or_init(Instant::now).elapsed().as_secs_f64()
}

/// Unix seconds now.
pub fn wall_s() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0.0, |d| d.as_secs_f64())
}

/// The real clocks.
#[derive(Debug, Clone, Copy, Default)]
pub struct SystemClock;

impl Clock for SystemClock {
    fn now(&self) -> f64 {
        monotonic_s()
    }
    fn wall(&self) -> f64 {
        wall_s()
    }
}

// ---------------------------------------------------------------------------
// Vitals
// ---------------------------------------------------------------------------

/// What a vitals sample is taken of: the load's engine run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VitalsTarget {
    pub model_id: String,
    pub run_id: String,
    /// The engine's pid (a local run's process group leader, a container's host pid).
    pub pid: Option<u32>,
    /// A docker run (its vitals come from Docker stats, never GPU memory).
    pub docker: bool,
    /// `meta.runner.gpu_indices`.
    pub gpu_indices: Vec<u32>,
}

/// A boxed future, for the object-safe [`VitalsSource`].
pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// Where the watcher's vitals come from (`sample_vitals`). `None`: no sample this tick
/// (the tracker is not fed). The sample's `at` is `clock.now()` when it was taken.
pub trait VitalsSource: Send + Sync {
    fn sample<'a>(
        &'a self,
        target: &'a VitalsTarget,
        clock: &'a dyn Clock,
    ) -> BoxFuture<'a, Option<VitalsSample>>;
}

/// No vitals: progress comes from the engine log only.
#[derive(Debug, Clone, Copy, Default)]
pub struct NoVitals;

impl VitalsSource for NoVitals {
    fn sample<'a>(
        &'a self,
        _target: &'a VitalsTarget,
        _clock: &'a dyn Clock,
    ) -> BoxFuture<'a, Option<VitalsSample>> {
        Box::pin(async { None })
    }
}

// ---------------------------------------------------------------------------
// The load body's `meta.runner`
// ---------------------------------------------------------------------------

/// `meta.runner.policy`: the stall settings Python read (`StallPolicy.from_settings`).
#[derive(Debug, Clone, Copy, PartialEq, Deserialize)]
pub struct PolicySpec {
    pub warn_s: f64,
    pub give_up_s: f64,
    pub max_s: f64,
}

impl From<PolicySpec> for StallPolicy {
    fn from(p: PolicySpec) -> Self {
        StallPolicy {
            warn_s: p.warn_s,
            give_up_s: p.give_up_s,
            max_s: p.max_s,
        }
    }
}

/// `meta.runner` of a load body: present, `lmw` runs the load after the spawn.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct RunnerSpec {
    /// The backend's health path (`/health`).
    pub health_path: String,
    /// The tracker's backend: `llamacpp` uses its parser, every other the vLLM parser;
    /// `mlx` also fails fast on its fatal load line.
    pub backend: String,
    pub policy: PolicySpec,
    #[serde(default)]
    pub usual_total_s: Option<f64>,
    /// Step key to usual seconds; unknown keys are ignored.
    #[serde(default)]
    pub usual_steps: BTreeMap<String, f64>,
    pub log_path: PathBuf,
    #[serde(default)]
    pub gpu_indices: Vec<u32>,
}

impl RunnerSpec {
    /// `usual_steps` keyed by step.
    pub fn usual(&self) -> HashMap<Step, f64> {
        self.usual_steps
            .iter()
            .filter_map(|(k, v)| Step::from_key(k).map(|s| (s, *v)))
            .collect()
    }
}

// ---------------------------------------------------------------------------
// Timings and dependencies
// ---------------------------------------------------------------------------

/// The runner's intervals (Python's constants by default).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Timings {
    /// The watcher's tick (`interval_s=5.0`).
    pub tick: Duration,
    /// The health wait's sleep between GETs (`interval_s=2.0`).
    pub health_poll: Duration,
    /// One health GET's timeout (`timeout=2.0`).
    pub health_get_timeout: Duration,
}

impl Default for Timings {
    fn default() -> Self {
        Timings {
            tick: Duration::from_secs(5),
            health_poll: Duration::from_secs(2),
            health_get_timeout: Duration::from_secs(2),
        }
    }
}

/// What every runner of a model table shares. The default samples no vitals
/// ([`NoVitals`]); `ModelTable::new` plugs the real sampler in
/// ([`super::vitals::HostVitals`]).
#[derive(Clone)]
pub struct LoadDeps {
    pub registry: Registry,
    /// The proxy variables the health GET honours (httpx's `trust_env`).
    pub env: EnvSource,
    pub clock: Arc<dyn Clock>,
    pub vitals: Arc<dyn VitalsSource>,
    pub timings: Timings,
}

impl Default for LoadDeps {
    fn default() -> Self {
        LoadDeps {
            registry: Registry::new(),
            env: EnvSource::Process,
            clock: Arc::new(SystemClock),
            vitals: Arc::new(NoVitals),
            timings: Timings::default(),
        }
    }
}

// ---------------------------------------------------------------------------
// The outcome
// ---------------------------------------------------------------------------

/// How a load ended, as far as the runner decides it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutcomeKind {
    Healthy,
    HealthTimeout,
    GaveUp,
    Stopped,
}

impl OutcomeKind {
    pub fn as_str(self) -> &'static str {
        match self {
            OutcomeKind::Healthy => "healthy",
            OutcomeKind::HealthTimeout => "health_timeout",
            OutcomeKind::GaveUp => "gave_up",
            OutcomeKind::Stopped => "stopped",
        }
    }
}

/// A load's outcome. `reason` and `fatal` are the give-up verdict's (none and false for
/// the other kinds); `elapsed_s` the seconds from the runner's start (the tracker's
/// `started_at`) to the outcome.
#[derive(Debug, Clone, PartialEq)]
pub struct LoadOutcome {
    pub kind: OutcomeKind,
    pub reason: Option<String>,
    pub fatal: bool,
    pub elapsed_s: f64,
}

impl LoadOutcome {
    pub fn new(kind: OutcomeKind, elapsed_s: f64) -> Self {
        LoadOutcome {
            kind,
            reason: None,
            fatal: false,
            elapsed_s,
        }
    }

    /// The give-up outcome of `verdict`.
    pub fn gave_up(verdict: &Verdict, elapsed_s: f64) -> Self {
        LoadOutcome {
            kind: OutcomeKind::GaveUp,
            reason: verdict.reason.clone(),
            fatal: verdict.fatal,
            elapsed_s,
        }
    }

    /// The long poll's answer once done: `{"done": true, "kind", "reason", "fatal",
    /// "elapsed_s"}`.
    pub fn to_json(&self) -> Value {
        json!({
            "done": true,
            "kind": self.kind.as_str(),
            "reason": self.reason,
            "fatal": self.fatal,
            "elapsed_s": self.elapsed_s,
        })
    }

    /// Whether `next` may replace `cur` (`None`: nothing recorded yet). The first outcome
    /// stands, except that a give-up during the warm-up replaces `healthy`.
    pub fn may_replace(cur: Option<&LoadOutcome>, next: &LoadOutcome) -> bool {
        match cur {
            None => true,
            Some(c) => c.kind == OutcomeKind::Healthy && next.kind == OutcomeKind::GaveUp,
        }
    }
}

/// What the runner asks of the model table.
pub trait LoadHost: Send + Sync + 'static {
    /// `still_current`: `id` is registered with `generation` and not being unloaded.
    fn is_current(&self, id: &str, generation: u64) -> bool;
    /// `alive`: current, and its engine run has not exited.
    fn is_alive(&self, id: &str, generation: u64) -> bool;
    /// Records `outcome` for `id`'s `generation` (see [`LoadOutcome::may_replace`]).
    fn record(&self, id: &str, generation: u64, outcome: LoadOutcome);
}

// ---------------------------------------------------------------------------
// The runner
// ---------------------------------------------------------------------------

/// Everything one runner needs.
pub struct RunnerCtx {
    pub model_id: String,
    pub generation: u64,
    /// Where the engine listens (the model entry's `host`) and its port.
    pub host: String,
    pub port: u16,
    pub spec: RunnerSpec,
    /// The load's tracker, already registered in `deps.registry`.
    pub tracker: SharedTracker,
    pub target: VitalsTarget,
    pub deps: LoadDeps,
    pub load_host: Arc<dyn LoadHost>,
}

/// A running (or finished) runner.
pub struct RunnerHandle {
    pub generation: u64,
    pub tracker: SharedTracker,
    stop: watch::Sender<bool>,
    task: JoinHandle<()>,
}

impl RunnerHandle {
    /// Stops the runner: its health wait and watcher return at once and it records
    /// `stopped` (unless it already recorded an outcome).
    pub fn stop(&self) {
        self.stop.send_replace(true);
    }

    /// Whether the runner's task has ended.
    pub fn is_finished(&self) -> bool {
        self.task.is_finished()
    }
}

/// Starts the runner of `ctx` in a task of its own. A panic in it is logged with its
/// payload; the runner's own guard has recorded `stopped` and finished the entry by then.
pub fn spawn(ctx: RunnerCtx) -> RunnerHandle {
    let (stop, stop_rx) = watch::channel(false);
    let generation = ctx.generation;
    let model_id = ctx.model_id.clone();
    let tracker = Arc::clone(&ctx.tracker);
    let task = tokio::spawn(async move {
        if let Err(p) = CatchUnwind(Box::pin(run(ctx, stop_rx))).await {
            say(format!(
                "the load runner of {model_id} (generation {generation}) panicked: {}; its load is stopped",
                panic_text(p.as_ref())
            ));
        }
    });
    RunnerHandle {
        generation,
        tracker,
        stop,
        task,
    }
}

/// Returns once `rx` says stop (or its sender is gone, which is a stop too).
async fn stopped(rx: &mut watch::Receiver<bool>) {
    let _ = rx.wait_for(|s| *s).await;
}

enum HealthEnd {
    Healthy,
    /// Stop signal, or the engine is gone (`alive()` false).
    Stopped,
    Deadline,
}

enum WatchEnd {
    GaveUp,
    /// Not current any more (exit, unload, supersession) or the stop signal.
    Stopped,
    /// The tracker is done (`ready`).
    Done,
}

/// Python's `finally`, also on a panic: records `stopped` while the load is current and
/// nothing else was recorded (the host refuses a second outcome), and finishes this
/// generation's progress entry (after a removal or `ready` the model table has finished it
/// already; `finish` is guarded, so a newer load's entry is never touched).
struct EndGuard<'a> {
    c: &'a RunnerCtx,
    started_at: f64,
}

impl Drop for EndGuard<'_> {
    fn drop(&mut self) {
        let c = self.c;
        if c.load_host.is_current(&c.model_id, c.generation) {
            record_stopped(c, c.deps.clock.now() - self.started_at);
        }
        c.deps.registry.finish(&c.model_id, c.generation);
    }
}

/// A panic payload's text: the `&str` or `String` it carries.
pub fn panic_text(payload: &(dyn Any + Send)) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        (*s).to_string()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "a non-text panic payload".to_string()
    }
}

/// A future's panic as an `Err` (`FutureExt::catch_unwind`, for one watcher tick and for
/// the whole runner).
struct CatchUnwind<F>(F);

impl<F: Future + Unpin> Future for CatchUnwind<F> {
    type Output = Result<F::Output, Box<dyn Any + Send>>;

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let inner = &mut self.0;
        match std::panic::catch_unwind(AssertUnwindSafe(|| Pin::new(inner).poll(cx))) {
            Ok(Poll::Pending) => Poll::Pending,
            Ok(Poll::Ready(v)) => Poll::Ready(Ok(v)),
            Err(e) => Poll::Ready(Err(e)),
        }
    }
}

async fn run(ctx: RunnerCtx, stop: watch::Receiver<bool>) {
    let c = &ctx;
    let started_at = lock_tracker(&c.tracker).started_at;
    let elapsed = || c.deps.clock.now() - started_at;
    let _end = EndGuard { c, started_at };

    // The follower starts at the end of the file, as Python's: one `stat`, off the runtime.
    let path = c.spec.log_path.clone();
    let follower = match tokio::task::spawn_blocking(move || LogFollower::new(path)).await {
        Ok(f) => f,
        Err(e) => {
            if e.is_panic() {
                say(format!(
                    "opening the engine log of {} panicked: {}; opening it again",
                    c.model_id,
                    panic_text(e.into_panic().as_ref())
                ));
            }
            LogFollower::new(&c.spec.log_path)
        }
    };
    let follower = Arc::new(Mutex::new(follower));

    let health = wait_for_health(c, started_at, stop.clone());
    let watcher = watch_load(c, Arc::clone(&follower), stop.clone());
    tokio::pin!(health, watcher);

    let mut health_done = false;
    loop {
        tokio::select! {
            h = &mut health, if !health_done => {
                health_done = true;
                match h {
                    HealthEnd::Healthy => {
                        c.load_host.record(
                            &c.model_id,
                            c.generation,
                            LoadOutcome::new(OutcomeKind::Healthy, elapsed()),
                        );
                        // The watcher runs on through the warm-up.
                    }
                    HealthEnd::Stopped => {
                        record_stopped(c, elapsed());
                        break;
                    }
                    HealthEnd::Deadline => {
                        let kind = if c.load_host.is_alive(&c.model_id, c.generation) {
                            OutcomeKind::HealthTimeout
                        } else {
                            OutcomeKind::Stopped
                        };
                        c.load_host
                            .record(&c.model_id, c.generation, LoadOutcome::new(kind, elapsed()));
                        break;
                    }
                }
            }
            w = &mut watcher => {
                // GaveUp: the give-up handler recorded the outcome, and the health wait ends
                // with the runner (Python's `stop_event`). Done: `ready` finished the entry.
                if let WatchEnd::Stopped = w {
                    record_stopped(c, elapsed());
                }
                break;
            }
        }
    }
    // `_end` finishes the entry. The follower's file closes with its last owner: this
    // task, or a read still running in `spawn_blocking` (never waited for here).
}

fn record_stopped(c: &RunnerCtx, elapsed_s: f64) {
    c.load_host.record(
        &c.model_id,
        c.generation,
        LoadOutcome::new(OutcomeKind::Stopped, elapsed_s),
    );
}

/// `wait_for_health(timeout_s=policy.max_s, alive=..., stop=..., path=health_path)`: until
/// the deadline, each round checks the stop signal and `alive()`, GETs the health URL (one
/// GET bounded by `health_get_timeout`; 200 is healthy, anything else or an error is not)
/// and sleeps `health_poll`. The GET honours the proxy environment as httpx's
/// `trust_env` does ([`super::proxy`]): direct, or forwarded through an HTTP proxy.
async fn wait_for_health(
    c: &RunnerCtx,
    started_at: f64,
    mut stop: watch::Receiver<bool>,
) -> HealthEnd {
    let clock = &c.deps.clock;
    let deadline = started_at + c.spec.policy.max_s;
    let client: Client<HttpConnector, Empty<Bytes>> =
        Client::builder(TokioExecutor::new()).build(HttpConnector::new());
    let host = if c.host.contains(':') {
        format!("[{}]", c.host)
    } else {
        c.host.clone()
    };
    let uri: Option<Uri> = format!("http://{host}:{}{}", c.port, c.spec.health_path)
        .parse()
        .ok();
    // httpx's form of the URL (the default port dropped): the proxy's request target
    // and the Host header.
    let netloc = if c.port == 80 {
        host.clone()
    } else {
        format!("{host}:{}", c.port)
    };
    let absolute = format!("http://{netloc}{}", c.spec.health_path);
    let mut said = false;
    let timings = c.deps.timings;
    while clock.now() < deadline {
        if *stop.borrow() {
            return HealthEnd::Stopped;
        }
        if !c.load_host.is_alive(&c.model_id, c.generation) {
            return HealthEnd::Stopped;
        }
        if let Some(uri) = &uri {
            // The proxy environment is re-read before each GET, as `_http_get`'s fresh
            // httpx client reads it; the direct client is built once per runner (above),
            // and a proxied GET opens its own connection to the proxy.
            let route =
                ProxyMap::from_env(&c.deps.env.vars()).map(|m| m.route("http", &c.host, c.port));
            let unusable = match &route {
                Err(_) => true,
                Ok(Route::Proxy(p)) => p.scheme != "http",
                Ok(Route::Direct) => false,
            };
            let get = async {
                match &route {
                    Ok(Route::Direct) => client
                        .get(uri.clone())
                        .await
                        .map(|r| r.status().as_u16())
                        .map_err(|e| e.to_string()),
                    Ok(Route::Proxy(p)) => get_via_proxy(p, &absolute, &netloc).await,
                    Err(e) => Err(e.clone()),
                }
            };
            let get = tokio::time::timeout(timings.health_get_timeout, get);
            tokio::select! {
                r = get => match r {
                    Ok(Ok(200)) => return HealthEnd::Healthy,
                    Ok(Err(e)) if unusable && !said => {
                        // httpx fails to build the client (every GET fails, as there), or
                        // the proxy is https (a deviation: httpx would reach it over TLS).
                        said = true;
                        say(format!(
                            "load health check of {}: the proxy environment is unusable \
                             ({e}); every GET fails",
                            c.model_id
                        ));
                    }
                    _ => {}
                },
                _ = stopped(&mut stop) => return HealthEnd::Stopped,
            }
        }
        tokio::select! {
            _ = tokio::time::sleep(timings.health_poll) => {}
            _ = stopped(&mut stop) => return HealthEnd::Stopped,
        }
    }
    HealthEnd::Deadline
}

/// One GET through an HTTP proxy, as httpcore forwards an `http://` request: a connection
/// to the proxy, an absolute-form request line, `Host` of the target, and the proxy's
/// `Proxy-Authorization` when its URL has credentials. An `https://` proxy needs TLS to the
/// proxy, which `lmw` does not have: that GET fails.
async fn get_via_proxy(p: &ProxyUrl, absolute: &str, netloc: &str) -> Result<u16, String> {
    if p.scheme != "http" {
        return Err(format!(
            "an {}:// proxy needs TLS to the proxy, which lmw has not",
            p.scheme
        ));
    }
    let stream = tokio::net::TcpStream::connect((p.host.as_str(), p.port))
        .await
        .map_err(|e| e.to_string())?;
    let (mut sender, conn) =
        hyper::client::conn::http1::handshake(hyper_util::rt::TokioIo::new(stream))
            .await
            .map_err(|e| e.to_string())?;
    tokio::spawn(async move {
        let _ = conn.await;
    });
    let mut req = hyper::Request::get(absolute)
        .header(hyper::header::HOST, netloc)
        .header(hyper::header::ACCEPT, "*/*");
    if let Some(auth) = &p.authorization {
        req = req.header(hyper::header::PROXY_AUTHORIZATION, auth.as_str());
    }
    let req = req.body(Empty::<Bytes>::new()).map_err(|e| e.to_string())?;
    let resp = sender.send_request(req).await.map_err(|e| e.to_string())?;
    Ok(resp.status().as_u16())
}

/// `watch_load`: every tick reads the log (off the runtime), splits and parses it (the
/// llama.cpp grammar for `llamacpp`, else vLLM's), feeds the tracker, gives up on an MLX
/// fatal load line, samples vitals, evaluates the stall policy, stores the verdict, gives
/// up once on a `give_up` verdict, and stops when superseded or done. A tick that panics
/// is logged and the loop goes on (Python's per-tick `except Exception`).
async fn watch_load(
    c: &RunnerCtx,
    follower: Arc<Mutex<LogFollower>>,
    mut stop: watch::Receiver<bool>,
) -> WatchEnd {
    let w = Watch {
        parse_line: if c.spec.backend != "llamacpp" {
            parse_vllm_line
        } else {
            parse_llamacpp_line
        },
        mlx: c.spec.backend == "mlx",
        policy: c.spec.policy.into(),
    };
    loop {
        if *stop.borrow() {
            return WatchEnd::Stopped;
        }
        let tick = CatchUnwind(Box::pin(tick(c, &w, &follower, stop.clone())));
        match tick.await {
            Ok(Some(end)) => return end,
            Ok(None) => {}
            Err(p) => say(format!(
                "load-progress tick failed for {}: {}; continuing",
                c.model_id,
                panic_text(p.as_ref())
            )),
        }
        tokio::select! {
            _ = tokio::time::sleep(c.deps.timings.tick) => {}
            _ = stopped(&mut stop) => return WatchEnd::Stopped,
        }
    }
}

/// What a watcher picks once.
struct Watch {
    parse_line: fn(&str) -> Vec<LogEvent>,
    mlx: bool,
    policy: StallPolicy,
}

/// One watcher tick: `Some` when the watcher ends.
async fn tick(
    c: &RunnerCtx,
    w: &Watch,
    follower: &Arc<Mutex<LogFollower>>,
    mut stop: watch::Receiver<bool>,
) -> Option<WatchEnd> {
    let clock = &c.deps.clock;
    let registry = &c.deps.registry;
    let (id, generation) = (c.model_id.as_str(), c.generation);
    let current = || c.load_host.is_current(id, generation);
    // Give up once, unless the load was stopped or superseded meanwhile (the model table
    // also refuses an outcome once the load is closed, for a stop that lands after this
    // check).
    let give_up = |verdict: &Verdict, stop: &watch::Receiver<bool>| {
        if *stop.borrow() || !current() {
            return WatchEnd::Stopped;
        }
        let elapsed = clock.now() - lock_tracker(&c.tracker).started_at;
        c.load_host
            .record(id, generation, LoadOutcome::gave_up(verdict, elapsed));
        WatchEnd::GaveUp
    };
    let now = clock.now();

    // --- read log → feed tracker
    let f = Arc::clone(follower);
    let chunk = match tokio::task::spawn_blocking(move || {
        f.lock().unwrap_or_else(|e| e.into_inner()).read_new()
    })
    .await
    {
        Ok(chunk) => chunk,
        Err(e) => {
            // Nothing read this tick (the tick goes on, as Python's per-tick `except`).
            if e.is_panic() {
                say(format!(
                    "reading the engine log of {id} panicked: {}",
                    panic_text(e.into_panic().as_ref())
                ));
            }
            String::new()
        }
    };
    let mut fatal: Option<String> = None;
    if !chunk.is_empty() {
        let mut events = Vec::new();
        let mut last_line = "";
        for line in split_log_chunk(&chunk) {
            events.extend((w.parse_line)(line));
            last_line = line;
            if fatal.is_none() && w.mlx {
                fatal = fatal_load_line(line);
            }
        }
        lock_tracker(&c.tracker).feed(&events, now, last_line);
    }

    // --- fatal load line → give up now
    if let Some(line) = fatal {
        let verdict = Verdict::fatal_give_up(&lock_tracker(&c.tracker), now, &line);
        registry.set_verdict(id, generation, verdict.clone());
        return Some(give_up(&verdict, &stop));
    }

    // --- sample vitals → feed tracker
    let sample = tokio::select! {
        s = c.deps.vitals.sample(&c.target, clock.as_ref()) => s,
        _ = stopped(&mut stop) => return Some(WatchEnd::Stopped),
    };
    if let Some(s) = sample {
        lock_tracker(&c.tracker).add_vitals(s);
    }

    // --- evaluate policy → store verdict
    let verdict = evaluate(&lock_tracker(&c.tracker), clock.now(), &w.policy);
    registry.set_verdict(id, generation, verdict.clone());

    if verdict.state == VerdictState::GiveUp {
        return Some(give_up(&verdict, &stop));
    }
    if !current() {
        return Some(WatchEnd::Stopped);
    }
    if lock_tracker(&c.tracker).is_done() {
        return Some(WatchEnd::Done);
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::load::tracker::LoadTracker;

    /// A host whose `is_alive` panics (a bug outside any watcher tick): the runner task
    /// dies, and its guard must still record `stopped` and finish the entry.
    struct PanickyHost {
        recorded: Mutex<Vec<LoadOutcome>>,
    }

    impl LoadHost for PanickyHost {
        fn is_current(&self, _id: &str, _generation: u64) -> bool {
            true
        }
        fn is_alive(&self, _id: &str, _generation: u64) -> bool {
            panic!("is_alive exploded (test)");
        }
        fn record(&self, _id: &str, _generation: u64, outcome: LoadOutcome) {
            self.recorded.lock().unwrap().push(outcome);
        }
    }

    #[test]
    fn panic_text_reads_str_and_string_payloads() {
        let p = std::panic::catch_unwind(|| panic!("plain")).unwrap_err();
        assert_eq!(panic_text(p.as_ref()), "plain");
        let p = std::panic::catch_unwind(|| panic!("formatted {}", 7)).unwrap_err();
        assert_eq!(panic_text(p.as_ref()), "formatted 7");
        let p = std::panic::catch_unwind(|| std::panic::panic_any(42_u8)).unwrap_err();
        assert_eq!(panic_text(p.as_ref()), "a non-text panic payload");
    }

    /// A host where the load is current and alive; it keeps what is recorded.
    #[derive(Default)]
    struct OkHost {
        recorded: Mutex<Vec<LoadOutcome>>,
    }

    impl LoadHost for OkHost {
        fn is_current(&self, _id: &str, _generation: u64) -> bool {
            true
        }
        fn is_alive(&self, _id: &str, _generation: u64) -> bool {
            true
        }
        fn record(&self, _id: &str, _generation: u64, outcome: LoadOutcome) {
            self.recorded.lock().unwrap().push(outcome);
        }
    }

    /// A `/health` answering 200 on 127.0.0.1; its port.
    async fn health_server() -> u16 {
        let app = axum::Router::new().route("/health", axum::routing::get(|| async { "ok" }));
        let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = l.local_addr().unwrap().port();
        tokio::spawn(async move { axum::serve(l, app).await.unwrap() });
        port
    }

    /// A tiny forward proxy: an absolute-form `GET http://engine.invalid:<port><path>` is
    /// answered from 127.0.0.1:<port>; anything else is a 502. Every request head it got
    /// is kept.
    async fn tiny_proxy() -> (u16, Arc<Mutex<Vec<String>>>) {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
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
                    let head = String::from_utf8_lossy(&head).into_owned();
                    s.lock().unwrap().push(head.clone());
                    let target = head.split(' ').nth(1).unwrap_or("").to_string();
                    let answer = match target.strip_prefix("http://engine.invalid:") {
                        Some(rest) => {
                            let (port, path) = rest.split_at(rest.find('/').unwrap_or(rest.len()));
                            let mut up =
                                tokio::net::TcpStream::connect(("127.0.0.1", port.parse::<u16>().unwrap()))
                                    .await
                                    .unwrap();
                            up.write_all(
                                format!("GET {path} HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n")
                                    .as_bytes(),
                            )
                            .await
                            .unwrap();
                            let mut out = Vec::new();
                            up.read_to_end(&mut out).await.unwrap();
                            out
                        }
                        None => b"HTTP/1.1 502 Bad Gateway\r\nContent-Length: 0\r\nConnection: close\r\n\r\n".to_vec(),
                    };
                    let _ = conn.write_all(&answer).await;
                    let _ = conn.shutdown().await;
                });
            }
        });
        (port, seen)
    }

    fn ctx(
        host: &str,
        port: u16,
        max_s: f64,
        env: EnvSource,
        load_host: Arc<dyn LoadHost>,
        log: PathBuf,
    ) -> RunnerCtx {
        let deps = LoadDeps {
            env,
            timings: Timings {
                tick: Duration::from_secs(30),
                health_poll: Duration::from_millis(20),
                health_get_timeout: Duration::from_millis(500),
            },
            ..LoadDeps::default()
        };
        let now = deps.clock.now();
        let tracker = Arc::new(Mutex::new(LoadTracker::new("m", 1, "vllm", now, 0.0)));
        deps.registry.start(Arc::clone(&tracker));
        RunnerCtx {
            model_id: "m".into(),
            generation: 1,
            host: host.into(),
            port,
            spec: RunnerSpec {
                health_path: "/health".into(),
                backend: "vllm".into(),
                policy: PolicySpec {
                    warn_s: 300.0,
                    give_up_s: 1200.0,
                    max_s,
                },
                usual_total_s: None,
                usual_steps: BTreeMap::new(),
                log_path: log,
                gpu_indices: vec![],
            },
            tracker,
            target: VitalsTarget {
                model_id: "m".into(),
                run_id: "r".into(),
                pid: None,
                docker: false,
                gpu_indices: vec![],
            },
            deps,
            load_host,
        }
    }

    /// Runs a runner until its first outcome (at most 5 s).
    async fn first_outcome(c: RunnerCtx, host: &Arc<OkHost>) -> OutcomeKind {
        let handle = spawn(c);
        let start = Instant::now();
        loop {
            if let Some(o) = host.recorded.lock().unwrap().first() {
                handle.stop();
                return o.kind;
            }
            assert!(start.elapsed() < Duration::from_secs(5), "no outcome");
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    }

    #[tokio::test]
    async fn health_reaches_a_named_engine_only_through_the_proxy() {
        let dir = tempfile::tempdir().unwrap();
        let engine = health_server().await;
        let (proxy, seen) = tiny_proxy().await;
        let url = format!("http://us%40er:pw@127.0.0.1:{proxy}");
        // The contract harness's environment, with credentials on the proxy.
        let env = EnvSource::fixed(&[("HTTP_PROXY", &url), ("NO_PROXY", "127.0.0.1,localhost")]);
        let host = Arc::new(OkHost::default());
        let c = ctx(
            "engine.invalid",
            engine,
            60.0,
            env,
            host.clone(),
            dir.path().join("l"),
        );
        assert_eq!(first_outcome(c, &host).await, OutcomeKind::Healthy);
        let seen = seen.lock().unwrap().clone();
        let head = seen.first().expect("the proxy was asked");
        assert!(
            head.starts_with(&format!(
                "GET http://engine.invalid:{engine}/health HTTP/1.1\r\n"
            )),
            "{head}"
        );
        let lower = head.to_lowercase();
        assert!(
            lower.contains(&format!("\r\nhost: engine.invalid:{engine}\r\n")),
            "{head}"
        );
        assert!(
            lower.contains(&format!(
                "\r\nproxy-authorization: basic {}\r\n",
                crate::engine::load::proxy::base64(b"us@er:pw").to_lowercase()
            )),
            "{head}"
        );

        // Without the proxy the name does not resolve: never healthy.
        let host = Arc::new(OkHost::default());
        let c = ctx(
            "engine.invalid",
            engine,
            0.5,
            EnvSource::fixed(&[]),
            host.clone(),
            dir.path().join("l"),
        );
        assert_eq!(first_outcome(c, &host).await, OutcomeKind::HealthTimeout);
    }

    #[tokio::test]
    async fn no_proxy_keeps_loopback_direct_and_nothing_is_direct_implicitly() {
        let dir = tempfile::tempdir().unwrap();
        let engine = health_server().await;
        let (proxy, seen) = tiny_proxy().await;
        let url = format!("http://127.0.0.1:{proxy}");
        // NO_PROXY names 127.0.0.1: direct, the proxy never asked.
        let host = Arc::new(OkHost::default());
        let env = EnvSource::fixed(&[("http_proxy", &url), ("no_proxy", "127.0.0.1")]);
        let c = ctx(
            "127.0.0.1",
            engine,
            60.0,
            env,
            host.clone(),
            dir.path().join("l"),
        );
        assert_eq!(first_outcome(c, &host).await, OutcomeKind::Healthy);
        assert!(seen.lock().unwrap().is_empty());
        // No NO_PROXY: loopback goes to the proxy too (it answers 502): never healthy.
        let host = Arc::new(OkHost::default());
        let env = EnvSource::fixed(&[("HTTP_PROXY", &url)]);
        let c = ctx(
            "127.0.0.1",
            engine,
            0.5,
            env,
            host.clone(),
            dir.path().join("l"),
        );
        assert_eq!(first_outcome(c, &host).await, OutcomeKind::HealthTimeout);
        assert!(
            seen.lock().unwrap()[0].starts_with(&format!("GET http://127.0.0.1:{engine}/health "))
        );
        // A SOCKS proxy fails the client (no socksio): never healthy, even direct-able.
        let host = Arc::new(OkHost::default());
        let env = EnvSource::fixed(&[("ALL_PROXY", "socks5://127.0.0.1:1")]);
        let c = ctx(
            "127.0.0.1",
            engine,
            0.5,
            env,
            host.clone(),
            dir.path().join("l"),
        );
        assert_eq!(first_outcome(c, &host).await, OutcomeKind::HealthTimeout);
    }

    #[tokio::test]
    async fn a_runner_panic_records_stopped_and_finishes_the_entry() {
        let dir = tempfile::tempdir().unwrap();
        let deps = LoadDeps {
            timings: Timings {
                tick: Duration::from_millis(20),
                health_poll: Duration::from_millis(20),
                health_get_timeout: Duration::from_millis(200),
            },
            ..LoadDeps::default()
        };
        let now = deps.clock.now();
        let tracker = Arc::new(Mutex::new(LoadTracker::new("m", 3, "vllm", now, 0.0)));
        deps.registry.start(Arc::clone(&tracker));
        let host = Arc::new(PanickyHost {
            recorded: Mutex::new(Vec::new()),
        });
        let handle = spawn(RunnerCtx {
            model_id: "m".into(),
            generation: 3,
            host: "127.0.0.1".into(),
            port: 9,
            spec: RunnerSpec {
                health_path: "/health".into(),
                backend: "vllm".into(),
                policy: PolicySpec {
                    warn_s: 300.0,
                    give_up_s: 1200.0,
                    max_s: 60.0,
                },
                usual_total_s: None,
                usual_steps: BTreeMap::new(),
                log_path: dir.path().join("m.log"),
                gpu_indices: vec![],
            },
            tracker,
            target: VitalsTarget {
                model_id: "m".into(),
                run_id: "r".into(),
                pid: None,
                docker: false,
                gpu_indices: vec![],
            },
            deps: deps.clone(),
            load_host: host.clone(),
        });
        let start = Instant::now();
        while !handle.is_finished() {
            assert!(
                start.elapsed() < Duration::from_secs(5),
                "runner never ended"
            );
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        let recorded = host.recorded.lock().unwrap().clone();
        assert_eq!(recorded.len(), 1, "{recorded:?}");
        assert_eq!(recorded[0].kind, OutcomeKind::Stopped);
        assert!(deps.registry.active().is_empty());
    }
}
