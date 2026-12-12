//! The engine table: the engines `lmw` started for the app, either local processes (a port
//! of the removed Python local driver's `spawn`/`terminate` and handle) or sibling containers
//! (the removed Python Docker driver and its handle, see [`super::docker::run`]).
//!
//! Each local run gets one tokio task that owns its `Child`, reaps it, records the return
//! code and wakes every waiter (a `watch` channel). `terminate` signals the process group by
//! pid and waits on that same channel, so a waiter and a terminate always get the same code.
//!
//! A docker run gets its task (one `POST /containers/<id>/wait`, retried while the daemon
//! cannot say, see [`docker_run::wait_code`]) at the first `wait` or `terminate`, as
//! the Python Docker handle's `wait` memoized one reap. So a docker run is reaped only once someone asks:
//! the app's exit watcher (`RuntimeSupervisor._watch_exit`) calls `wait` right after every
//! spawn, and `terminate_all` stops whatever is left at `lmw`'s exit. Starting the wait at
//! the spawn instead would add a `POST /wait` that docker-py does not send at that point
//! (the golden traces, `tests/docker_golden.rs`), for no change the app can see. Its code
//! goes through the same channel. The Docker client
//! is built at the first docker spawn, from `DOCKER_HOST` (and the docker config's paths
//! from `DOCKER_CONFIG` and `HOME`) unless the table was given [`DockerSettings`].

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::ffi::{CString, OsString};
use std::fmt;
use std::io;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::process::{CommandExt, ExitStatusExt};
use std::path::{Path, PathBuf};
use std::process::{ExitStatus, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant, SystemTime};

use serde::{Deserialize, Serialize};
use tokio::sync::{watch, Notify};
use tokio::task::JoinSet;

use serde_json::Value;

use super::docker::auth::{config_paths, AuthSource};
use super::docker::run::{self as docker_run, container_name, DockerSpawn};
use super::docker::{DockerClient, DockerError, DockerHost};
use super::load::proxy::EnvSource;
use super::log::{log_path, new_run_id, open_for_run, OpenError};
use super::prompt_logging;
use super::say;

/// The search path for a slash-less `argv[0]` when the engine env has no `PATH`
/// (Python's `os.defpath`; libc's own default differs by platform).
pub const DEFPATH: &str = "/bin:/usr/bin";

/// How many exited runs keep their code for `wait` and `terminate` (the newest; eviction is
/// the only way a run leaves the table).
pub const EXITED_KEPT: usize = 256;

/// How long `terminate` waits for an engine after SIGKILL before it gives up on it.
pub const KILL_WAIT: Duration = Duration::from_secs(10);

/// The engine did not exit within `KILL_WAIT` of its SIGKILL.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DidNotExit;

/// Whether a failed `killpg` means the group is gone (`ESRCH`): only then is the engine
/// known to have exited without our signal.
fn group_gone(e: &io::Error) -> bool {
    e.raw_os_error() == Some(libc::ESRCH)
}

fn signal_group(pgrp: u32, sig: libc::c_int) -> io::Result<()> {
    // SAFETY: a plain syscall with integer arguments.
    if unsafe { libc::killpg(pgrp as libc::pid_t, sig) } == 0 {
        Ok(())
    } else {
        Err(io::Error::last_os_error())
    }
}

/// The run's code if it comes within `limit`, else `None`. A closed channel (the reaper
/// task gone) still holds the code it last sent; -1 when it sent none, as `exit_code`.
async fn code_within(rx: &mut watch::Receiver<Option<i32>>, limit: Duration) -> Option<i32> {
    let got = tokio::time::timeout(limit, rx.wait_for(Option::is_some))
        .await
        .map(|r| r.map(|v| *v));
    match got {
        Ok(Ok(code)) => code,
        Ok(Err(_)) => Some(rx.borrow().unwrap_or(-1)),
        Err(_) => None,
    }
}

/// After the SIGKILL: the code, or `None` (logged) when the engine has still not exited
/// after `limit`, so neither a route nor `lmw`'s exit hangs on it.
async fn wait_after_kill(
    run_id: &str,
    pid: u32,
    rx: &mut watch::Receiver<Option<i32>>,
    limit: Duration,
) -> Option<i32> {
    let code = code_within(rx, limit).await;
    if code.is_none() {
        say(format!(
            "engine {run_id} (pid {pid}) did not exit after SIGKILL"
        ));
    }
    code
}

/// What the app asks to run (the body of `POST /internal/v1/engines`).
#[derive(Debug, Clone, Deserialize)]
pub struct SpawnRequest {
    pub model_id: String,
    pub argv: Vec<String>,
    pub env: BTreeMap<String, String>,
    pub log_dir: PathBuf,
    pub log_max_bytes: i64,
}

/// One run of the table as the orphan reaper sees it ([`EngineTable::run_pids`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunPid {
    pub run_id: String,
    pub model_id: String,
    /// The process's pid (a local run is its session's leader, so this is the session id
    /// its workers keep), or a docker run's host pid.
    pub pid: Option<u32>,
    pub spawned_at: Instant,
    /// When it exited (`None` while running).
    pub exited_at: Option<Instant>,
    pub running: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Spawned {
    pub run_id: String,
    pub pid: u32,
}

/// A started docker run: `pid` is the container's host pid (`None` if it was never
/// published while polling), `host` the container's name (its DNS name on the network).
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct DockerSpawned {
    pub run_id: String,
    pub pid: Option<u32>,
    pub host: String,
}

/// How the table reaches the Docker daemon: `host` is `DOCKER_HOST`'s value, `timeout`
/// the client's request timeout, `config_paths` where the docker config may be (for a
/// pull's registry credentials, [`super::docker::auth`]).
#[derive(Debug, Clone)]
pub struct DockerSettings {
    pub host: Option<String>,
    pub timeout: Duration,
    pub config_paths: Vec<PathBuf>,
    /// Where `DOCKER_CERT_PATH`, `DOCKER_TLS_VERIFY`, `HOME`, `REQUESTS_CA_BUNDLE` and
    /// `CURL_CA_BUNDLE` come from, read once when the client is built.
    pub env: EnvSource,
    /// The `PATH` credential helpers are searched in; `None` reads `lmw`'s own `PATH` at
    /// each pull.
    pub helper_path: Option<OsString>,
}

impl DockerSettings {
    /// From `lmw`'s environment: `DOCKER_HOST`, docker-py's 60 s, and the config paths from
    /// `DOCKER_CONFIG` and `HOME`.
    pub fn from_env() -> Self {
        let var = |k: &str| std::env::var(k).ok();
        DockerSettings {
            host: var("DOCKER_HOST"),
            timeout: Duration::from_secs(60),
            config_paths: config_paths(var("DOCKER_CONFIG").as_deref(), var("HOME").as_deref()),
            env: EnvSource::Process,
            helper_path: None,
        }
    }
}

/// Whether a docker spawn's caller is still there to take the answer. The route makes one
/// per spawn and calls [`leave`](Self::leave) when its request is dropped; a spawn with no
/// caller ([`EngineTable::spawn_docker`]) uses the default, which never leaves.
#[derive(Clone, Default)]
pub struct Caller {
    gone: Arc<AtomicBool>,
    left: Arc<Notify>,
}

impl Caller {
    /// The caller went away (its request was dropped). Idempotent.
    pub fn leave(&self) {
        self.gone.store(true, Ordering::SeqCst);
        self.left.notify_waiters();
    }

    pub fn is_gone(&self) -> bool {
        self.gone.load(Ordering::SeqCst)
    }

    /// Returns once the caller went away.
    async fn gone(&self) {
        loop {
            // Created before the check: `notify_waiters` reaches it even before it is polled.
            let left = self.left.notified();
            if self.is_gone() {
                return;
            }
            left.await;
        }
    }
}

/// What `stats` found.
#[derive(Debug, Clone, PartialEq)]
pub enum StatsOutcome {
    UnknownRun,
    NotDocker,
    /// The daemon's one-shot stats object; `None` on any failure.
    Stats(Option<Value>),
}

#[derive(Debug)]
pub enum SpawnError {
    EmptyArgv,
    /// The exec failed (the error carries the errno), for this `argv[0]`.
    Exec(io::Error, String),
    /// The log could not be made ready (or the run id could not be drawn): the error and
    /// the path it is about (the log directory when it could not be made, else the log).
    Log(io::Error, PathBuf),
    /// `lmw` is exiting: the table stops its engines and starts no more.
    Closing,
    /// `DOCKER_HOST` or its TLS settings are refused (docker-py's text).
    DockerHost(String),
    /// The daemon could not be reached: the error (its errno) and what was dialled (the
    /// socket path, or `host:port`).
    DockerConnect(io::Error, String),
    /// The daemon refused a request, or the request could not be made.
    Docker(DockerError),
    /// The caller went away before the docker run was added: its container was removed.
    Abandoned,
    /// Under a memory-only Lens policy, the argv or env would make the engine log prompt
    /// text ([`super::prompt_logging::refusal`]'s text). Nothing was started.
    PromptLogging(String),
}

impl fmt::Display for SpawnError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SpawnError::EmptyArgv => write!(f, "argv is empty"),
            SpawnError::Exec(e, argv0) => write!(f, "{e}: '{argv0}'"),
            SpawnError::Log(e, path) => write!(f, "engine log {}: {e}", path.display()),
            SpawnError::Closing => write!(f, "lmw is stopping"),
            SpawnError::DockerHost(m) => write!(f, "{m}"),
            SpawnError::DockerConnect(e, address) => write!(f, "{e}: '{address}'"),
            SpawnError::Docker(e) => write!(f, "{e}"),
            SpawnError::Abandoned => write!(f, "the caller went away"),
            SpawnError::PromptLogging(text) => write!(f, "{text}"),
        }
    }
}

impl std::error::Error for SpawnError {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WaitOutcome {
    Running,
    Exited(i32),
}

/// The return code as asyncio reports it: the exit code, else `-signal`.
pub fn returncode(status: ExitStatus) -> i32 {
    match status.code() {
        Some(code) => code,
        None => -status.signal().unwrap_or(0),
    }
}

fn is_executable_file(path: &Path) -> bool {
    let Ok(meta) = path.metadata() else {
        return false;
    };
    let Ok(c) = CString::new(path.as_os_str().as_bytes()) else {
        return false;
    };
    meta.is_file() && unsafe { libc::access(c.as_ptr(), libc::X_OK) } == 0
}

/// The file to exec for `argv0`, as Python's subprocess finds it: as given when it has a
/// `/`, else the first executable `<dir>/<argv0>` over `path` (`DEFPATH` when `None`; an
/// empty entry is the current directory). When no candidate is executable, the first one
/// that exists (so the exec reports why, e.g. `EACCES`); `None` when none exists (`ENOENT`).
pub fn resolve_program(argv0: &str, path: Option<&str>) -> Option<PathBuf> {
    if argv0.contains('/') {
        return Some(PathBuf::from(argv0));
    }
    let mut first_existing = None;
    for dir in path.unwrap_or(DEFPATH).split(':') {
        let dir = if dir.is_empty() { "." } else { dir };
        let candidate = Path::new(dir).join(argv0);
        if is_executable_file(&candidate) {
            return Some(candidate);
        }
        if first_existing.is_none() && candidate.exists() {
            first_existing = Some(candidate);
        }
    }
    first_existing
}

/// Upper bound for the per-fd fallback in `cloexec_from_3`: an `RLIMIT_NOFILE` of a million
/// or "unlimited" (some containers, launchd) would make one `fcntl` per possible fd slow.
const FD_SCAN_CAP: libc::c_int = 65_536;

/// Marks every fd from `from` up through `limit - 1` close-on-exec, one `fcntl` each
/// (`EBADF` for a closed slot is ignored). Async-signal-safe.
fn cloexec_each(from: libc::c_int, limit: libc::c_int) {
    for fd in from..limit {
        // SAFETY: fcntl on a possibly-closed fd only fails with EBADF.
        unsafe {
            libc::fcntl(fd, libc::F_SETFD, libc::FD_CLOEXEC);
        }
    }
}

/// Makes sure no fd from 3 up survives the exec (Python's `close_fds=True`): stdio is
/// 0/1/2, and std's own exec-error pipe is CLOEXEC already, so marking (not closing) keeps
/// exec-error reporting working. Runs in the child between fork and exec, so it uses only
/// async-signal-safe calls: Linux `close_range(3, ~0, CLOSE_RANGE_CLOEXEC)` (kernel 5.11+),
/// else an `fcntl` per fd up to `RLIMIT_NOFILE`, capped at `FD_SCAN_CAP`.
fn cloexec_from_3() {
    #[cfg(target_os = "linux")]
    {
        const CLOSE_RANGE_CLOEXEC: libc::c_uint = 1 << 2;
        // SAFETY: a plain syscall with integer arguments.
        let rc = unsafe {
            libc::syscall(
                libc::SYS_close_range,
                3 as libc::c_uint,
                libc::c_uint::MAX,
                CLOSE_RANGE_CLOEXEC,
            )
        };
        if rc == 0 {
            return;
        }
    }
    let mut lim = libc::rlimit {
        rlim_cur: 0,
        rlim_max: 0,
    };
    // SAFETY: getrlimit writes into the struct we own.
    let soft = if unsafe { libc::getrlimit(libc::RLIMIT_NOFILE, &mut lim) } == 0 {
        lim.rlim_cur
    } else {
        FD_SCAN_CAP as libc::rlim_t
    };
    let limit = if soft == libc::RLIM_INFINITY || soft > FD_SCAN_CAP as libc::rlim_t {
        FD_SCAN_CAP
    } else {
        soft as libc::c_int
    };
    cloexec_each(3, limit);
}

/// What a spawn needs before the fork.
struct Prepared {
    run_id: String,
    program: PathBuf,
    log: std::fs::File,
    /// A second handle on the log, for stdout (the first goes to stderr).
    stdout: std::fs::File,
}

/// Opens the run's log (rotate, sentinel) and finds the program for a non-empty `argv`.
/// Blocking: file system and `PATH` lookup.
fn prepare(req: &SpawnRequest) -> Result<Prepared, SpawnError> {
    let argv0 = &req.argv[0];
    let log_file = || log_path(&req.log_dir, &req.model_id);
    let run_id = new_run_id().map_err(|e| SpawnError::Log(e, log_file()))?;
    let log = open_for_run(
        &req.log_dir,
        &req.model_id,
        req.log_max_bytes,
        &run_id,
        SystemTime::now(),
    )
    .map_err(|OpenError { source, path }| SpawnError::Log(source, path))?;
    let program =
        resolve_program(argv0, req.env.get("PATH").map(String::as_str)).ok_or_else(|| {
            SpawnError::Exec(io::Error::from_raw_os_error(libc::ENOENT), argv0.clone())
        })?;
    // The log fd is CLOEXEC; the child gets it only as its stdout and stderr.
    let stdout = log
        .try_clone()
        .map_err(|e| SpawnError::Log(e, log_file()))?;
    Ok(Prepared {
        run_id,
        program,
        log,
        stdout,
    })
}

struct Run {
    model_id: String,
    kind: Kind,
    /// The process's pid, or the container's host pid (`None` if docker never said).
    pid: Option<u32>,
    /// When the run was added.
    spawned_at: Instant,
    /// When its code came ([`finish`]); the reaper's ledger TTL counts from it.
    exited_at: Option<Instant>,
    /// `None` while running, then the return code.
    exit: watch::Receiver<Option<i32>>,
}

#[derive(Clone)]
enum Kind {
    /// A process: the pid (its process group's id too).
    Local {
        pid: u32,
    },
    Docker(Arc<DockerRun>),
}

/// A container run: what `wait`, `terminate` and `stats` need.
struct DockerRun {
    name: String,
    container_id: String,
    client: DockerClient,
    /// The run's code goes out here (first sender wins, see [`finish`]).
    tx: watch::Sender<Option<i32>>,
    /// Whether the wait task was started.
    waiting: AtomicBool,
    /// Counts the wait task's failed calls (terminate's fallback to 0 listens).
    wait_failures: watch::Sender<u64>,
}

/// Records `code` as the run's code unless it has one: marks the run exited (evicting the
/// oldest past `EXITED_KEPT`) and wakes its waiters, under the table's lock.
fn finish(inner: &Mutex<Inner>, run_id: &str, tx: &watch::Sender<Option<i32>>, code: i32) {
    let mut g = lock(inner);
    if tx.borrow().is_some() {
        return;
    }
    if let Some(run) = g.runs.get_mut(run_id) {
        run.exited_at = Some(Instant::now());
        g.exited.push_back(run_id.to_string());
        while g.exited.len() > EXITED_KEPT {
            if let Some(old) = g.exited.pop_front() {
                g.runs.remove(&old);
            }
        }
    }
    // Under the lock: whoever sees the code also sees the run marked exited.
    tx.send_replace(Some(code));
}

#[derive(Default)]
struct Inner {
    runs: HashMap<String, Run>,
    /// Exited run ids, oldest first.
    exited: VecDeque<String>,
    /// Set once by [`EngineTable::close`] (at `lmw`'s exit): no run is added after it.
    closing: bool,
    /// Docker spawns between their closing check and their insert (or removal), and
    /// abandoned docker runs until their forced remove has answered: `terminate_all` waits
    /// for them, so a container that finishes starting after the close, or one being taken
    /// back, is removed before `lmw` exits.
    docker_spawning: usize,
}

/// The Docker client, built once at the first docker spawn: the client and the docker
/// config paths, or why there is none (`DOCKER_HOST` not a unix socket).
type DockerSlot = Result<(DockerClient, AuthSource), String>;

#[derive(Default)]
struct Docker {
    /// `None`: [`DockerSettings::from_env`] at the first docker spawn.
    settings: Option<DockerSettings>,
    client: OnceLock<DockerSlot>,
    /// One lock per container name: docker spawns of one name run one at a time (a reload
    /// racing a cancelled spawn of the same model still pulling would otherwise meet it at
    /// the create, `409` for the name, or remove its container as a leftover). An entry is
    /// kept per name ever spawned (one per model and backend).
    names: Mutex<HashMap<String, Arc<tokio::sync::Mutex<()>>>>,
}

/// The engines `lmw` started: `run_id → {model_id, process or container, exit code}`.
/// Exited runs keep their code after it is read, so a retried call (a lost answer) gets
/// the same code; only the newest `EXITED_KEPT` exited runs are kept.
#[derive(Clone, Default)]
pub struct EngineTable {
    inner: Arc<Mutex<Inner>>,
    docker: Arc<Docker>,
    /// Woken when a docker spawn in flight ends.
    spawn_done: Arc<Notify>,
    /// Woken when the table closes ([`closed`](Self::closed)).
    closed: Arc<Notify>,
    /// Under a memory-only Lens policy: refuse a spawn whose argv or env would make the
    /// engine log prompt text ([`super::prompt_logging`]).
    refuse_prompt_logging: bool,
}

/// One docker spawn in flight; dropping it (whatever way the spawn ends) counts it out.
struct InFlight {
    inner: Arc<Mutex<Inner>>,
    done: Arc<Notify>,
}

impl Drop for InFlight {
    fn drop(&mut self) {
        lock(&self.inner).docker_spawning -= 1;
        self.done.notify_waiters();
    }
}

fn lock<T>(inner: &Mutex<T>) -> MutexGuard<'_, T> {
    inner.lock().unwrap_or_else(|e| e.into_inner())
}

/// Says what became of a container started after its caller went away. A `404` is not a
/// failure: the container is gone, which is all the remove was for (a reload's leftover
/// removal got there first).
fn say_abandoned(model_id: &str, removed: &Result<(), DockerError>) {
    match removed {
        Ok(()) => say(format!(
            "engine for {model_id} started after its caller went away; removed"
        )),
        Err(DockerError::Api { status: 404, .. }) => say(format!(
            "engine for {model_id} started after its caller went away; it was already gone"
        )),
        Err(e) => say(format!(
            "engine for {model_id} started after its caller went away; removing it failed: {e}"
        )),
    }
}

/// SIGKILL to the engine's own pid (its group is gone, the leader may not be).
fn kill_leader(pid: u32) {
    // SAFETY: a plain syscall with integer arguments.
    unsafe {
        libc::kill(pid as libc::pid_t, libc::SIGKILL);
    }
}

/// After `ESRCH` from the SIGTERM (the group is gone): the code is on its way from the
/// reaper, so wait for it up to `KILL_WAIT`; if it still has not come, `kill` the leader
/// pid and wait `KILL_WAIT` more, then give up as after the group SIGKILL.
async fn after_group_gone(
    run_id: &str,
    pid: u32,
    rx: &mut watch::Receiver<Option<i32>>,
    kill: impl FnOnce(u32),
) -> Result<i32, DidNotExit> {
    if let Some(rc) = code_within(rx, KILL_WAIT).await {
        return Ok(rc);
    }
    kill(pid);
    wait_after_kill(run_id, pid, rx, KILL_WAIT)
        .await
        .ok_or(DidNotExit)
}

impl EngineTable {
    pub fn new() -> Self {
        Self::default()
    }

    /// A table for a memory-only Lens policy: every spawn, local or docker, whose argv or
    /// env would make the engine log prompt text is refused
    /// ([`SpawnError::PromptLogging`]) before anything is started.
    pub fn with_prompt_logging_refused() -> Self {
        EngineTable {
            refuse_prompt_logging: true,
            ..Self::default()
        }
    }

    /// A table whose docker runs use `settings` instead of `lmw`'s environment.
    pub fn with_docker(settings: DockerSettings) -> Self {
        EngineTable {
            inner: Arc::default(),
            docker: Arc::new(Docker {
                settings: Some(settings),
                client: OnceLock::new(),
                names: Mutex::default(),
            }),
            spawn_done: Arc::default(),
            closed: Arc::default(),
            refuse_prompt_logging: false,
        }
    }

    fn docker_client(&self) -> DockerSlot {
        self.docker
            .client
            .get_or_init(|| {
                let s = self
                    .docker
                    .settings
                    .clone()
                    .unwrap_or_else(DockerSettings::from_env);
                let host = DockerHost::from_env(s.host.as_deref(), &s.env.vars())?;
                let auth = AuthSource {
                    config_paths: s.config_paths,
                    helper_path: s.helper_path,
                };
                Ok((DockerClient::with_env(host, s.timeout, s.env.clone()), auth))
            })
            .clone()
    }

    /// Runs the engine as a sibling container ([`docker_run::run_container`]: leftover
    /// removal, create, pull on a missing image, start, host pid), adds it to the table and
    /// starts its log pump. `Closing` once [`close`](Self::close) has run; a container
    /// started while the table closed is removed at once.
    ///
    /// Dropping this future part-way strands whatever it did so far (a pull cancelled, a
    /// container created or started but never added): the route runs it in a task of its
    /// own (`api::spawn_docker_detached`), so it always ends.
    pub async fn spawn_docker(&self, req: DockerSpawn) -> Result<DockerSpawned, SpawnError> {
        self.spawn_docker_for(req, &Caller::default()).await
    }

    /// [`spawn_docker`](Self::spawn_docker) for a `caller` that may go away meanwhile.
    ///
    /// Docker spawns of one container name run one at a time: this one first waits for any
    /// in flight for its name to end (its forced remove included). While it waits it counts
    /// as in flight for `lmw`'s exit, and if its caller goes away it ends at once
    /// (`Abandoned`, nothing asked of the daemon).
    ///
    /// Once the caller is gone (the app cancelled the load and released its GPUs):
    /// - after a pull, nothing is created (`Abandoned`);
    /// - where the run would be added (asked under the table's lock), the container is
    ///   force-removed instead (`DELETE ?force=True`, no stop: the engine never served, and
    ///   a graceful stop would only hold the GPUs longer), no run is added, and `Abandoned`
    ///   is returned. Each case is said on stderr.
    pub async fn spawn_docker_for(
        &self,
        req: DockerSpawn,
        caller: &Caller,
    ) -> Result<DockerSpawned, SpawnError> {
        if req.argv.is_empty() {
            return Err(SpawnError::EmptyArgv);
        }
        // On the split argv: the driver shell-splits argv[0] into the entrypoint.
        if self.refuse_prompt_logging {
            if let Some(why) = prompt_logging::refusal_for_docker(&req.argv, &req.env.0) {
                return Err(SpawnError::PromptLogging(why));
            }
        }
        let _in_flight = {
            let mut g = lock(&self.inner);
            if g.closing {
                return Err(SpawnError::Closing);
            }
            g.docker_spawning += 1;
            InFlight {
                inner: Arc::clone(&self.inner),
                done: Arc::clone(&self.spawn_done),
            }
        };
        let name = container_name(&req.model_id, req.backend.as_deref());
        let one_at_a_time = self.name_lock(&name);
        let _name_turn = tokio::select! {
            turn = one_at_a_time.lock_owned() => turn,
            () = caller.gone() => return Err(SpawnError::Abandoned),
        };
        if caller.is_gone() {
            return Err(SpawnError::Abandoned);
        }
        if lock(&self.inner).closing {
            return Err(SpawnError::Closing);
        }
        let (client, auth) = self.docker_client().map_err(SpawnError::DockerHost)?;
        let log_file = || log_path(&req.log_dir, &req.model_id);
        let run_id = new_run_id().map_err(|e| SpawnError::Log(e, log_file()))?;
        let started = docker_run::run_container(&client, &req, &auth, &|| caller.is_gone())
            .await
            .map_err(|e| match e {
                DockerError::Connect(e) => SpawnError::DockerConnect(e, client.host().address()),
                DockerError::ProxyConnect(e, address) => SpawnError::DockerConnect(e, address),
                other => SpawnError::Docker(other),
            })?;
        let Some((container_id, pid)) = started else {
            say(format!(
                "engine for {} was not started: its caller went away during the pull",
                req.model_id
            ));
            return Err(SpawnError::Abandoned);
        };
        let (tx, rx) = watch::channel(None);
        let run = Arc::new(DockerRun {
            name: name.clone(),
            container_id: container_id.clone(),
            client: client.clone(),
            tx,
            waiting: AtomicBool::new(false),
            wait_failures: watch::Sender::new(0),
        });
        let (closing, gone) = {
            let mut g = lock(&self.inner);
            let gone = !g.closing && caller.is_gone();
            if !g.closing && !gone {
                g.runs.insert(
                    run_id.clone(),
                    Run {
                        model_id: req.model_id.clone(),
                        kind: Kind::Docker(run),
                        pid,
                        spawned_at: Instant::now(),
                        exited_at: None,
                        exit: rx,
                    },
                );
            }
            (g.closing, gone)
        };
        if closing {
            say(format!(
                "engine {run_id} (container {name}) started as lmw is stopping: removing it"
            ));
            let _ = client.remove(&container_id, true).await;
            return Err(SpawnError::Closing);
        }
        if gone {
            let removed = client.remove(&container_id, true).await;
            say_abandoned(&req.model_id, &removed);
            return Err(SpawnError::Abandoned);
        }
        docker_run::spawn_log_pump(
            client,
            container_id,
            req.log_dir.clone(),
            req.model_id.clone(),
            run_id.clone(),
        );
        Ok(DockerSpawned {
            run_id,
            pid,
            host: name,
        })
    }

    /// Takes back a docker run whose caller went away after it was added but before it got
    /// the answer: the run leaves the table and its container is force-removed (as
    /// [`spawn_docker_for`](Self::spawn_docker_for) does when the caller left before the
    /// add); said on stderr. Nothing for a run that is not a docker run in the table.
    ///
    /// The remove runs as a docker spawn of the run's name would: it counts as in flight for
    /// `lmw`'s exit from the moment the run leaves the table until the remove has answered
    /// (so the exit stop waits for it), and it waits for its turn on the name's spawn lock
    /// (so it never meets a reload of the same model at the name).
    pub async fn abandon_docker(&self, run_id: &str, model_id: &str) {
        let (run, _in_flight) = {
            let mut g = lock(&self.inner);
            match g.runs.get(run_id).map(|r| r.kind.clone()) {
                Some(Kind::Docker(run)) => {
                    g.runs.remove(run_id);
                    g.docker_spawning += 1;
                    let in_flight = InFlight {
                        inner: Arc::clone(&self.inner),
                        done: Arc::clone(&self.spawn_done),
                    };
                    (run, in_flight)
                }
                _ => return,
            }
        };
        // Its waiters (none: no one has its id) and its wait task end with this code.
        run.tx.send_replace(Some(0));
        let _name_turn = self.name_lock(&run.name).lock_owned().await;
        let removed = run.client.remove(&run.container_id, true).await;
        say_abandoned(model_id, &removed);
    }

    /// The spawn lock of container `name` (made at its first use).
    fn name_lock(&self, name: &str) -> Arc<tokio::sync::Mutex<()>> {
        Arc::clone(
            lock(&self.docker.names)
                .entry(name.to_string())
                .or_default(),
        )
    }

    /// Starts the run's wait task unless it runs already (one `POST /containers/<id>/wait`
    /// per run).
    fn start_docker_wait(&self, run_id: &str, run: &Arc<DockerRun>) {
        if run.waiting.swap(true, Ordering::SeqCst) {
            return;
        }
        let inner = Arc::clone(&self.inner);
        let (id, run) = (run_id.to_string(), Arc::clone(run));
        tokio::spawn(async move {
            let code = docker_run::wait_code(
                &run.client,
                &run.container_id,
                &run.name,
                || run.wait_failures.send_modify(|n| *n += 1),
                || run.tx.borrow().is_some(),
            )
            .await;
            if let Some(code) = code {
                finish(&inner, &id, &run.tx, code);
            }
        });
    }

    /// The removed Python Docker driver's `terminate`: `stop` with `t = int(grace)` (errors ignored), the
    /// run's code (its wait, bounded by `grace + KILL_WAIT`; a failed wait call after the
    /// stop, or the bound, makes it 0, as Python's `except Exception: returncode = 0`), then a
    /// forced remove (errors ignored).
    async fn terminate_docker(
        &self,
        run_id: &str,
        run: &Arc<DockerRun>,
        rx: &mut watch::Receiver<Option<i32>>,
        grace: Duration,
    ) -> i32 {
        let _ = run
            .client
            .stop(&run.container_id, grace.as_secs() as i64)
            .await;
        let known = *rx.borrow();
        let code = match known {
            Some(rc) => rc,
            None => {
                let mut failures = run.wait_failures.subscribe();
                failures.mark_unchanged();
                self.start_docker_wait(run_id, run);
                let got = tokio::time::timeout(grace + KILL_WAIT, async {
                    tokio::select! {
                        code = rx.wait_for(Option::is_some) => Some(code.ok().and_then(|c| *c)),
                        _ = failures.changed() => None,
                    }
                })
                .await;
                match got {
                    Ok(Some(Some(rc))) => rc,
                    // The wait call failed: Python's terminate takes 0.
                    Ok(_) => {
                        finish(&self.inner, run_id, &run.tx, 0);
                        rx.borrow().unwrap_or(0)
                    }
                    Err(_) => {
                        say(format!(
                            "docker wait for {} did not answer within {:?}: taking code 0",
                            run.name,
                            grace + KILL_WAIT
                        ));
                        finish(&self.inner, run_id, &run.tx, 0);
                        rx.borrow().unwrap_or(0)
                    }
                }
            }
        };
        let _ = run.client.remove(&run.container_id, true).await;
        code
    }

    /// The daemon's one-shot stats for a docker run (`None` on any failure, or when the
    /// answer is not an object, as the removed Python driver's `stats`).
    pub async fn stats(&self, run_id: &str) -> StatsOutcome {
        let kind = lock(&self.inner).runs.get(run_id).map(|r| r.kind.clone());
        match kind {
            None => StatsOutcome::UnknownRun,
            Some(Kind::Local { .. }) => StatsOutcome::NotDocker,
            Some(Kind::Docker(run)) => StatsOutcome::Stats(
                run.client
                    .stats_once(&run.container_id)
                    .await
                    .ok()
                    .filter(Value::is_object),
            ),
        }
    }

    /// Opens the run's log (rotate, sentinel) and execs `argv` with exactly `env`, stdout
    /// and stderr to the log, stdin `/dev/null`, in a new session.
    ///
    /// The file work (run id, log rotation and open, the `PATH` lookup) runs on the blocking
    /// pool; the fork stays on the caller's task.
    ///
    /// `Closing` once [`close`](Self::close) has run: refused up front, and a spawn whose
    /// fork completed after it has its child's group killed at once (the check and the
    /// insert share the lock that `terminate_all` collects its runs under, so a run is
    /// either stopped by it or never added).
    pub async fn spawn(&self, req: SpawnRequest) -> Result<Spawned, SpawnError> {
        if req.argv.is_empty() {
            return Err(SpawnError::EmptyArgv);
        }
        if self.refuse_prompt_logging {
            if let Some(why) = prompt_logging::refusal_for_map(&req.argv, &req.env) {
                return Err(SpawnError::PromptLogging(why));
            }
        }
        if lock(&self.inner).closing {
            return Err(SpawnError::Closing);
        }
        let log_file = log_path(&req.log_dir, &req.model_id);
        let (req, prepared) = tokio::task::spawn_blocking(move || {
            let prepared = prepare(&req);
            (req, prepared)
        })
        .await
        .map_err(|e| SpawnError::Log(io::Error::other(e.to_string()), log_file))?;
        let Prepared {
            run_id,
            program,
            log,
            stdout,
        } = prepared?;
        let argv0 = &req.argv[0];
        let exec_err = |e: io::Error| SpawnError::Exec(e, argv0.clone());

        let mut cmd = std::process::Command::new(&program);
        cmd.arg0(argv0)
            .args(&req.argv[1..])
            .env_clear()
            .envs(&req.env)
            .stdin(Stdio::null())
            .stdout(Stdio::from(stdout))
            .stderr(Stdio::from(log));
        // SAFETY: setsid, close_range, getrlimit and fcntl are async-signal-safe and touch no
        // memory of the parent.
        unsafe {
            cmd.pre_exec(|| {
                if libc::setsid() == -1 {
                    return Err(io::Error::last_os_error());
                }
                cloexec_from_3();
                Ok(())
            });
        }
        let mut cmd = tokio::process::Command::from(cmd);
        // The engines outlive any handle; `terminate_all` is the explicit exit path.
        cmd.kill_on_drop(false);
        let child = cmd.spawn().map_err(exec_err)?;
        self.register(run_id, req.model_id, child).await
    }

    /// Adds a forked engine to the table and starts its reaper task; or, when the table
    /// closed while it was being forked, kills its group at once, reaps it (up to
    /// `KILL_WAIT`) and returns `Closing`.
    async fn register(
        &self,
        run_id: String,
        model_id: String,
        mut child: tokio::process::Child,
    ) -> Result<Spawned, SpawnError> {
        let pid = child
            .id()
            .expect("a child that was never waited on has a pid");

        let (tx, rx) = watch::channel(None);
        let closing = {
            let mut g = lock(&self.inner);
            if !g.closing {
                g.runs.insert(
                    run_id.clone(),
                    Run {
                        model_id,
                        kind: Kind::Local { pid },
                        pid: Some(pid),
                        spawned_at: Instant::now(),
                        exited_at: None,
                        exit: rx,
                    },
                );
            }
            g.closing
        };
        if closing {
            say(format!(
                "engine {run_id} (pid {pid}) started as lmw is stopping: killing it"
            ));
            if let Err(e) = signal_group(pid, libc::SIGKILL) {
                if !group_gone(&e) {
                    say(format!(
                        "engine {run_id} (pid {pid}): SIGKILL to its process group: {e}"
                    ));
                }
            }
            if tokio::time::timeout(KILL_WAIT, child.wait()).await.is_err() {
                say(format!(
                    "engine {run_id} (pid {pid}) did not exit after SIGKILL"
                ));
            }
            return Err(SpawnError::Closing);
        }
        let inner = Arc::clone(&self.inner);
        let id = run_id.clone();
        tokio::spawn(async move {
            let rc = match child.wait().await {
                Ok(status) => returncode(status),
                Err(e) => {
                    crate::eprint_line(&format!("could not wait for engine pid {pid}: {e}"));
                    -1
                }
            };
            finish(&inner, &id, &tx, rc);
        });
        Ok(Spawned { run_id, pid })
    }

    /// Closes the table (`lmw` is exiting): every later spawn is `Closing`, and a spawn
    /// already forking kills its child instead of adding it. Idempotent.
    pub fn close(&self) {
        lock(&self.inner).closing = true;
        self.closed.notify_waiters();
    }

    /// Returns once the table is closed ([`close`](Self::close) or
    /// [`terminate_all`](Self::terminate_all): `lmw` is exiting).
    pub async fn closed(&self) {
        let notified = self.closed.notified();
        tokio::pin!(notified);
        // Registered before the check, so a close between the two still wakes it.
        notified.as_mut().enable();
        if lock(&self.inner).closing {
            return;
        }
        notified.await;
    }

    /// Whether the table is closed.
    pub fn is_closed(&self) -> bool {
        lock(&self.inner).closing
    }

    /// The model ids of the local runs still running, sorted, each once (Python's
    /// `live_engine_ids`, less the docker runs, whose logs are the pump's, not rotated).
    pub fn live_local_model_ids(&self) -> Vec<String> {
        let ids: std::collections::BTreeSet<String> = lock(&self.inner)
            .runs
            .values()
            .filter(|r| matches!(r.kind, Kind::Local { .. }) && r.exit.borrow().is_none())
            .map(|r| r.model_id.clone())
            .collect();
        ids.into_iter().collect()
    }

    fn receiver(&self, run_id: &str) -> Option<(Kind, watch::Receiver<Option<i32>>)> {
        lock(&self.inner)
            .runs
            .get(run_id)
            .map(|r| (r.kind.clone(), r.exit.clone()))
    }

    /// Long poll: the code as soon as the run exits, else `Running` after `timeout`.
    /// `None` for an unknown (or evicted) run. A docker run's wait task starts here.
    pub async fn wait(&self, run_id: &str, timeout: Duration) -> Option<WaitOutcome> {
        let (kind, mut rx) = self.receiver(run_id)?;
        if let Kind::Docker(run) = &kind {
            if rx.borrow().is_none() {
                self.start_docker_wait(run_id, run);
            }
        }
        let got = tokio::time::timeout(timeout, rx.wait_for(Option::is_some))
            .await
            .ok()
            .and_then(|r| r.ok().and_then(|v| *v));
        // A closed channel (the reaper task gone) still holds the code it last sent.
        let code = got.or(*rx.borrow());
        match code {
            Some(rc) => Some(WaitOutcome::Exited(rc)),
            None => Some(WaitOutcome::Running),
        }
    }

    /// The run's code once it exits, however long that takes (the model table's exit
    /// watcher, `RuntimeSupervisor._watch_exit`'s `handle.wait()`); -1 when its reaper ended
    /// without one, `None` for an unknown (or evicted) run. A docker run's wait task starts
    /// here, as Python's watcher starts it right after the spawn.
    pub async fn exit_code(&self, run_id: &str) -> Option<i32> {
        let (kind, mut rx) = self.receiver(run_id)?;
        if let Kind::Docker(run) = &kind {
            if rx.borrow().is_none() {
                self.start_docker_wait(run_id, run);
            }
        }
        let got = rx.wait_for(Option::is_some).await.ok().and_then(|v| *v);
        // A closed channel (the reaper task gone) still holds the code it last sent.
        let code = got.or(*rx.borrow());
        Some(code.unwrap_or(-1))
    }

    /// Already exited: its code. Else SIGTERM to the group, up to `grace` for it to exit,
    /// then SIGKILL to the group and up to `KILL_WAIT` more; returns once the engine has
    /// exited, with its code, or `DidNotExit` (logged). `None` for an unknown run.
    ///
    /// Only `ESRCH` from the SIGTERM means "already gone" (then the code is on its way from
    /// the reaper, waited for up to `KILL_WAIT`, then the leader pid is SIGKILLed and
    /// waited for once more: [`after_group_gone`]); any other error (e.g. `EPERM`) is logged and the grace and SIGKILL
    /// still follow, so the wait stays bounded.
    ///
    /// A docker run: stop, its code, remove (`terminate_docker`); never `DidNotExit`.
    pub async fn terminate(
        &self,
        run_id: &str,
        grace: Duration,
    ) -> Option<Result<i32, DidNotExit>> {
        let (kind, mut rx) = self.receiver(run_id)?;
        let pid = match kind {
            Kind::Local { pid } => pid,
            Kind::Docker(run) => {
                return Some(Ok(self
                    .terminate_docker(run_id, &run, &mut rx, grace)
                    .await))
            }
        };
        let done = *rx.borrow();
        if let Some(rc) = done {
            return Some(Ok(rc));
        }
        if let Err(e) = signal_group(pid, libc::SIGTERM) {
            if group_gone(&e) {
                return Some(after_group_gone(run_id, pid, &mut rx, kill_leader).await);
            }
            say(format!(
                "engine {run_id} (pid {pid}): SIGTERM to its process group: {e}"
            ));
        }
        if let Some(rc) = code_within(&mut rx, grace).await {
            return Some(Ok(rc));
        }
        // ESRCH ignored: it exited after the grace ran out.
        if let Err(e) = signal_group(pid, libc::SIGKILL) {
            if !group_gone(&e) {
                say(format!(
                    "engine {run_id} (pid {pid}): SIGKILL to its process group: {e}"
                ));
            }
        }
        Some(
            wait_after_kill(run_id, pid, &mut rx, KILL_WAIT)
                .await
                .ok_or(DidNotExit),
        )
    }

    /// Every run in the table, running or exited (the newest `EXITED_KEPT` exited ones),
    /// with its model, pid and spawn time: the orphan reaper's ledger
    /// ([`crate::engine::reaper::Ownership::for_restart`]).
    pub fn run_pids(&self) -> Vec<RunPid> {
        lock(&self.inner)
            .runs
            .iter()
            .map(|(id, r)| RunPid {
                run_id: id.clone(),
                model_id: r.model_id.clone(),
                pid: r.pid,
                spawned_at: r.spawned_at,
                exited_at: r.exited_at,
                running: r.exit.borrow().is_none(),
            })
            .collect()
    }

    /// Whether the run is known and has not exited yet.
    pub fn is_running(&self, run_id: &str) -> bool {
        lock(&self.inner)
            .runs
            .get(run_id)
            .is_some_and(|r| r.exit.borrow().is_none())
    }

    /// How many engines are running now.
    pub fn running(&self) -> usize {
        lock(&self.inner)
            .runs
            .values()
            .filter(|r| r.exit.borrow().is_none())
            .count()
    }

    /// Terminates every running engine, concurrently; returns how many there were. An engine
    /// that does not exit even after SIGKILL is logged (by `terminate`) and left behind.
    ///
    /// Closes the table first ([`close`](Self::close)), under the lock it collects the runs
    /// with, so a spawn in flight is either among them or killed by `spawn` itself.
    pub async fn terminate_all(&self, grace: Duration) -> usize {
        let ids: Vec<String> = {
            let mut g = lock(&self.inner);
            g.closing = true;
            self.closed.notify_waiters();
            g.runs
                .iter()
                .filter(|(_, r)| r.exit.borrow().is_none())
                .map(|(id, _)| id.clone())
                .collect()
        };
        let n = ids.len();
        let mut set = JoinSet::new();
        for id in ids {
            let table = self.clone();
            set.spawn(async move {
                table.terminate(&id, grace).await;
            });
        }
        let table = self.clone();
        set.spawn(async move { table.docker_spawns_done(grace + KILL_WAIT).await });
        while set.join_next().await.is_some() {}
        n
    }

    /// How many docker spawns are between their closing check and their insert, abandoned
    /// docker runs whose forced remove has not answered included.
    pub fn docker_spawns_in_flight(&self) -> usize {
        lock(&self.inner).docker_spawning
    }

    /// Waits up to `limit` for the docker spawns in flight to end (each one that ends
    /// after the close removes its own container); logs and gives up after that (a pull
    /// has no timeout of its own).
    async fn docker_spawns_done(&self, limit: Duration) {
        let deadline = tokio::time::Instant::now() + limit;
        loop {
            let ended = self.spawn_done.notified();
            let n = lock(&self.inner).docker_spawning;
            if n == 0 {
                return;
            }
            if tokio::time::timeout_at(deadline, ended).await.is_err() {
                say(format!(
                    "{n} docker spawn(s) still in flight after {limit:?}: not waiting for them"
                ));
                return;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::os::unix::fs::PermissionsExt;

    fn script(dir: &Path, name: &str, mode: u32) -> PathBuf {
        let p = dir.join(name);
        fs::write(&p, "#!/bin/sh\n").unwrap();
        fs::set_permissions(&p, fs::Permissions::from_mode(mode)).unwrap();
        p
    }

    #[test]
    fn cloexec_fallback_marks_an_inheritable_fd() {
        // The per-fd path (what macOS and pre-5.11 Linux use), on this process: marking
        // fds CLOEXEC here is harmless (none of the test harness's fds is meant to be inherited).
        // From 100: below macOS's default soft RLIMIT_NOFILE (256).
        let fd = unsafe { libc::fcntl(0, libc::F_DUPFD, 100) };
        assert!(fd >= 100);
        assert_eq!(
            unsafe { libc::fcntl(fd, libc::F_GETFD) } & libc::FD_CLOEXEC,
            0
        );
        cloexec_each(fd, fd + 1);
        assert_ne!(
            unsafe { libc::fcntl(fd, libc::F_GETFD) } & libc::FD_CLOEXEC,
            0
        );
        unsafe { libc::close(fd) };
    }

    #[tokio::test(start_paused = true)]
    async fn the_wait_after_sigkill_is_bounded() {
        let (_tx, mut rx) = watch::channel(None);
        let t0 = tokio::time::Instant::now();
        crate::engine::capture::take();
        assert_eq!(wait_after_kill("r1", 42, &mut rx, KILL_WAIT).await, None);
        assert_eq!(t0.elapsed(), KILL_WAIT);
        assert_eq!(KILL_WAIT, Duration::from_secs(10));
        assert_eq!(
            crate::engine::capture::take(),
            vec!["engine r1 (pid 42) did not exit after SIGKILL".to_string()]
        );
    }

    #[tokio::test(start_paused = true)]
    async fn the_wait_after_sigkill_returns_the_code() {
        let (tx, mut rx) = watch::channel(None);
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_secs(2)).await;
            tx.send_replace(Some(-9));
        });
        assert_eq!(
            wait_after_kill("r1", 42, &mut rx, KILL_WAIT).await,
            Some(-9)
        );
        // The reaper task gone without a code: -1, as `exit_code` says.
        let (tx, mut rx) = watch::channel(None);
        drop(tx);
        assert_eq!(
            wait_after_kill("r1", 42, &mut rx, KILL_WAIT).await,
            Some(-1)
        );
    }

    #[tokio::test(start_paused = true)]
    async fn after_esrch_the_wait_is_bounded_and_the_leader_killed() {
        let (_tx, mut rx) = watch::channel(None);
        let killed = std::cell::Cell::new(None);
        let t0 = tokio::time::Instant::now();
        crate::engine::capture::take();
        let got = after_group_gone("r1", 42, &mut rx, |pid| killed.set(Some(pid))).await;
        assert_eq!(got, Err(DidNotExit));
        assert_eq!(killed.get(), Some(42));
        assert_eq!(t0.elapsed(), KILL_WAIT * 2);
        assert_eq!(
            crate::engine::capture::take(),
            vec!["engine r1 (pid 42) did not exit after SIGKILL".to_string()]
        );
    }

    #[tokio::test(start_paused = true)]
    async fn after_esrch_the_code_that_comes_is_returned() {
        // In time: no kill.
        let (tx, mut rx) = watch::channel(None);
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_secs(1)).await;
            tx.send_replace(Some(-15));
        });
        let killed = std::cell::Cell::new(false);
        assert_eq!(
            after_group_gone("r1", 42, &mut rx, |_| killed.set(true)).await,
            Ok(-15)
        );
        assert!(!killed.get());
        // Only after the leader's SIGKILL.
        let (tx, mut rx) = watch::channel(None);
        let tx = std::cell::RefCell::new(Some(tx));
        let t0 = tokio::time::Instant::now();
        let got = after_group_gone("r1", 42, &mut rx, |_| {
            if let Some(tx) = tx.borrow_mut().take() {
                tx.send_replace(Some(-9));
            }
        })
        .await;
        assert_eq!(got, Ok(-9));
        assert_eq!(t0.elapsed(), KILL_WAIT);
    }

    fn own_group_sleeper() -> tokio::process::Child {
        let mut cmd = std::process::Command::new("/bin/sh");
        cmd.args(["-c", "exec sleep 600"]).process_group(0);
        tokio::process::Command::from(cmd).spawn().unwrap()
    }

    #[tokio::test]
    async fn a_child_forked_after_close_is_killed_not_added() {
        let t = EngineTable::new();
        let child = own_group_sleeper();
        let pid = child.id().unwrap() as libc::pid_t;
        // The fork completed, then the table closed before the insert.
        t.close();
        crate::engine::capture::take();
        let got = t.register("r1".into(), "m".into(), child).await;
        // Killed and reaped: the pid is gone, not even a zombie.
        let alive = unsafe { libc::kill(pid, 0) } == 0;
        if alive {
            unsafe { libc::killpg(pid, libc::SIGKILL) };
        }
        assert!(matches!(got, Err(SpawnError::Closing)), "{got:?}");
        assert!(!alive, "the child outlived the closed table");
        assert_eq!(t.running(), 0);
        assert!(!t.is_running("r1"));
        assert_eq!(
            crate::engine::capture::take(),
            vec![format!(
                "engine r1 (pid {pid}) started as lmw is stopping: killing it"
            )]
        );
    }

    #[tokio::test]
    async fn a_child_forked_before_close_is_registered() {
        let t = EngineTable::new();
        let child = own_group_sleeper();
        let s = t.register("r1".into(), "m".into(), child).await.unwrap();
        assert!(t.is_running("r1"));
        // terminate_all closes and stops it.
        assert_eq!(t.terminate_all(Duration::from_secs(1)).await, 1);
        assert_eq!(
            t.wait(&s.run_id, Duration::ZERO).await,
            Some(WaitOutcome::Exited(-libc::SIGTERM))
        );
    }

    #[test]
    fn only_esrch_means_gone() {
        assert!(group_gone(&io::Error::from_raw_os_error(libc::ESRCH)));
        assert!(!group_gone(&io::Error::from_raw_os_error(libc::EPERM)));
    }

    #[test]
    fn defpath_is_pythons() {
        assert_eq!(DEFPATH, "/bin:/usr/bin");
    }

    #[test]
    fn resolve_takes_the_first_executable_on_path() {
        let (a, b) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
        let in_b = script(b.path(), "eng", 0o755);
        let path = format!("{}:{}", a.path().display(), b.path().display());
        assert_eq!(resolve_program("eng", Some(&path)), Some(in_b));
        let in_a = script(a.path(), "eng", 0o755);
        assert_eq!(resolve_program("eng", Some(&path)), Some(in_a));
    }

    #[test]
    fn resolve_skips_a_non_executable_but_falls_back_to_it() {
        let (a, b) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
        let plain = script(a.path(), "eng", 0o644);
        let path = format!("{}:{}", a.path().display(), b.path().display());
        assert_eq!(resolve_program("eng", Some(&path)), Some(plain));
        let exe = script(b.path(), "eng", 0o755);
        assert_eq!(resolve_program("eng", Some(&path)), Some(exe));
    }

    #[test]
    fn resolve_with_a_slash_is_as_given_and_missing_is_none() {
        assert_eq!(
            resolve_program("./x/y", Some("/nowhere")),
            Some(PathBuf::from("./x/y"))
        );
        assert_eq!(resolve_program("no-such-thing-xyz", Some("/nowhere")), None);
        assert_eq!(
            resolve_program("sh", None).map(|p| p.parent().unwrap().to_path_buf()),
            Some(PathBuf::from("/bin"))
        );
    }

    #[test]
    fn returncode_is_code_else_minus_signal() {
        assert_eq!(returncode(ExitStatus::from_raw(3 << 8)), 3);
        assert_eq!(returncode(ExitStatus::from_raw(9)), -9);
    }

    fn touch_request(dir: &Path, marker: &Path) -> SpawnRequest {
        SpawnRequest {
            model_id: "m".into(),
            argv: vec![
                "sh".into(),
                "-c".into(),
                format!("touch '{}'", marker.display()),
                "--log-prompts-dir".into(),
                "/tmp/p".into(),
            ],
            env: BTreeMap::new(),
            log_dir: dir.to_path_buf(),
            log_max_bytes: 0,
        }
    }

    #[tokio::test]
    async fn refused_table_will_not_spawn() {
        let dir = tempfile::tempdir().unwrap();
        let marker = dir.path().join("ran");
        let t = EngineTable::with_prompt_logging_refused();
        let got = t.spawn(touch_request(dir.path(), &marker)).await;
        match got {
            Err(SpawnError::PromptLogging(text)) => assert!(
                text.starts_with("--log-prompts-dir is not allowed in this edition"),
                "{text}"
            ),
            other => panic!("{other:?}"),
        }
        assert_eq!(t.running(), 0);
        assert!(!marker.exists(), "the refused engine ran");
        // The env is checked too (the local spawn's map).
        let mut req = touch_request(dir.path(), &marker);
        req.argv.truncate(3);
        req.env.insert("VLLM_LOGGING_LEVEL".into(), "DEBUG".into());
        assert!(matches!(
            t.spawn(req).await,
            Err(SpawnError::PromptLogging(_))
        ));
        assert!(!marker.exists(), "the refused engine ran");

        // Today's table spawns the same request.
        let t = EngineTable::new();
        let s = t.spawn(touch_request(dir.path(), &marker)).await.unwrap();
        assert_eq!(
            t.wait(&s.run_id, Duration::from_secs(30)).await,
            Some(WaitOutcome::Exited(0))
        );
        assert!(marker.exists());
    }

    #[tokio::test]
    async fn refused_table_will_not_run_a_container() {
        let dir = tempfile::tempdir().unwrap();
        let t = EngineTable::with_prompt_logging_refused();
        let req = |argv: Vec<String>, env: Vec<(String, String)>| DockerSpawn {
            model_id: "m".into(),
            argv,
            env: docker_run::OrderedEnv(env),
            port: 1,
            image: "img".into(),
            gpu_indices: vec![],
            backend: None,
            log_dir: dir.path().to_path_buf(),
            shm_size: "1g".into(),
            ipc_mode: "host".into(),
            network: "bridge".into(),
        };
        let cases = [
            (
                req(
                    vec!["vllm".into(), "serve".into(), "m".into()],
                    vec![("VLLM_DEBUG_LOG_API_SERVER_RESPONSE".into(), "true".into())],
                ),
                "VLLM_DEBUG_LOG_API_SERVER_RESPONSE is not allowed",
            ),
            // argv[0] is shell-split into the entrypoint: the check looks inside it.
            (
                req(
                    vec!["vllm serve --enable-log-requests".into(), "m".into()],
                    vec![],
                ),
                "--enable-log-requests is not allowed",
            ),
        ];
        // Refused before the daemon is asked anything (there is none here).
        for (req, start) in cases {
            match t.spawn_docker(req).await {
                Err(SpawnError::PromptLogging(text)) => {
                    assert!(text.starts_with(start), "{text}")
                }
                Err(other) => panic!("{other:?}"),
                Ok(_) => panic!("spawned"),
            }
        }
    }
}
