//! The model table, a port of the state `RuntimeSupervisor` (`app/runtime/supervisor.py`)
//! keeps in memory: which model runs on which engine run (`run_id` in the
//! [`EngineTable`]), its port, host and state (`loading` → `warming` → `ready` →
//! `unloading`), its generation, the per-model `"load"`/`"watchdog"` claims, the port pool
//! and the GPU admission ledger ([`super::ports`], [`super::admission`]).
//!
//! Two locks, as in Python (where only load, mark and unload took the supervisor's
//! `asyncio.Lock`; the claims, the `PortAllocator` and the GPU ownership had their own):
//! - `ops`, one `tokio::sync::Mutex` for every model: the supervisor's `asyncio.Lock`. Load,
//!   mark and unload take it and hold it across their awaits (a spawn, a terminate), so
//!   they run one at a time across all models, as there. A load holds it across its
//!   already-running check, its GPU claim, its spawn and its registration, so an unload
//!   of the same model can never land between the claim and the spawn: it waits for the
//!   load and then unloads what it registered.
//! - `state`, a plain mutex over the data, never held across an await. The calls Python
//!   made without its asyncio lock take only this one, so they never wait behind a load
//!   or an unload: the claims (synchronous there), the port pool (its own
//!   `threading.Lock` there), the snapshot and the exit long poll (the getters). The
//!   admission ledger is in it too, but only a load claims from it (under `ops`). An engine's own exit takes only this one too, so its port and GPUs are
//!   free at once even while another model's spawn holds `ops` (Python's `_watch_exit`
//!   waited for the asyncio lock).
//!
//! An entry is removed exactly once, by whichever of the exit watcher and `unload` gets
//! there first (each checks that the entry still names its run), and its port and GPUs
//! are released by the one that removed it: never twice, so a port already handed to
//! another model is never freed under it.
//!
//! Exits: every removal (an engine's own exit, or an unload) records `{generation,
//! returncode}` for the model, the newest only; the exit long poll
//! ([`ModelTable::wait_exit`]) answers from it.
//!
//! The load runner (MR4b-2, [`crate::engine::load::runner`]): a load whose body carries
//! `meta.runner` gets a tracker in the progress registry and a runner, both started with
//! the registration (`started_at` = the table clock then), and a pending load outcome for
//! its generation (the newest only; [`ModelTable::load_outcome`] long-polls it). The
//! `warming` and `ready` marks drive the tracker (`ready` also finishes the progress entry
//! and answers the load's total and step durations). A removal (exit or unload), an unload
//! starting, or [`ModelTable::end_load`] stops the runner, finishes its progress entry and
//! records `stopped` if nothing was recorded yet. Lock order: `state` → a tracker →
//! the registry's map; the runner never holds a tracker while it takes `state`.

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

use crate::engine::load::parse::Step;
use crate::engine::load::registry::{lock_tracker, Registry};
use crate::engine::load::runner::{
    self, Clock, LoadDeps, LoadHost, LoadOutcome, OutcomeKind, RunnerCtx, RunnerHandle, RunnerSpec,
    VitalsTarget,
};
use crate::engine::load::tracker::LoadTracker;
use crate::engine::load::vitals::HostVitals;

use serde::Serialize;
use serde_json::Value;
use tokio::sync::watch;

use super::admission::{Admission, ClaimRequest, GpuOwnership};
use super::ports::{PortExhausted, PortPool, PORT_RANGE_END, PORT_RANGE_START};
use crate::engine::api::SpawnBody;
use crate::engine::say;
use crate::engine::table::{Caller, EngineTable, SpawnError, WaitOutcome};

/// `UNLOAD_GRACE_SECONDS`: how long an unload waits after SIGTERM before SIGKILL.
pub const UNLOAD_GRACE: Duration = Duration::from_secs(30);

/// The host a local engine is reached on (`LocalSubprocessDriver.engine_host`).
const LOCAL_HOST: &str = "127.0.0.1";

/// `ModelState`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelState {
    Loading,
    Warming,
    Ready,
    Unloading,
}

impl ModelState {
    /// The enum's value, as the snapshot carries it.
    pub fn value(self) -> &'static str {
        match self {
            ModelState::Loading => "loading",
            ModelState::Warming => "warming",
            ModelState::Ready => "ready",
            ModelState::Unloading => "unloading",
        }
    }

    /// The member's name (`state.name`), as `UnloadRefused` shows it.
    pub fn name(self) -> &'static str {
        match self {
            ModelState::Loading => "LOADING",
            ModelState::Warming => "WARMING",
            ModelState::Ready => "READY",
            ModelState::Unloading => "UNLOADING",
        }
    }
}

/// `f"{cur}"` of an optional `ModelState` (a `str`-mixin `Enum`): `ModelState.LOADING`,
/// or `None` for a model not in the table.
fn py_state(cur: Option<ModelState>) -> String {
    match cur {
        Some(s) => format!("ModelState.{}", s.name()),
        None => "None".to_string(),
    }
}

/// Python's `repr()` of a `str`: single quotes unless the text has a `'` and no `"`;
/// backslashes, the quote and the common control characters escaped. Model ids are hex,
/// so in practice `'<id>'`.
pub fn py_repr(s: &str) -> String {
    let quote = if s.contains('\'') && !s.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut out = String::with_capacity(s.len() + 2);
    out.push(quote);
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c if (c as u32) < 0x20 || c as u32 == 0x7f => {
                out.push_str(&format!("\\x{:02x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push(quote);
    out
}

/// What `POST models/{id}/load` asks: the port the caller allocated, the admission claim
/// for its GPUs (or its unified-memory bytes), the spawn and the caller's own data, kept
/// and returned as is.
pub struct LoadRequest {
    pub port: u16,
    pub claim: ClaimRequest,
    pub spawn: SpawnBody,
    pub meta: Value,
    /// `meta.runner`, parsed: present, the load gets a runner.
    pub runner: Option<RunnerSpec>,
}

/// A registered load.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Loaded {
    pub run_id: String,
    pub pid: Option<u32>,
    pub host: String,
    pub generation: u64,
}

#[derive(Debug)]
pub enum LoadError {
    /// `RuntimeError(f"model {model.id} already running")`'s text.
    AlreadyRunning(String),
    /// The admission refused the claim: its text (`GpuConflict`).
    GpuConflict(String),
    Spawn(SpawnError),
}

/// `mark_warming`/`mark_ready`'s `RuntimeError` text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BadState(pub String);

/// `UnloadRefused`: the state the model was in and the exception's text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnloadRefused {
    pub state: ModelState,
    pub text: String,
}

/// Which mark.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mark {
    Warming,
    Ready,
}

/// What `ready` answers for a load with a runner, for `LoadHistoryRepo.record`:
/// `total_s` = done − `started_at` (`done_at - tracker.started_at`) and the duration of
/// every step that started and ended, in step order.
#[derive(Debug, Clone, PartialEq)]
pub struct ReadyTimes {
    pub total_s: f64,
    pub step_durations: Vec<(Step, f64)>,
}

impl ReadyTimes {
    /// `{"total_s": f64, "step_durations": {step_key: f64}}`.
    pub fn to_json(&self) -> Value {
        let steps: serde_json::Map<String, Value> = self
            .step_durations
            .iter()
            .map(|(s, d)| (s.key().to_string(), Value::from(*d)))
            .collect();
        serde_json::json!({ "total_s": self.total_s, "step_durations": steps })
    }
}

/// One registered model.
#[derive(Debug, Clone, Serialize)]
pub struct Entry {
    pub run_id: String,
    pub port: u16,
    pub host: String,
    #[serde(serialize_with = "ser_state")]
    pub state: ModelState,
    pub generation: u64,
    pub meta: Value,
    pub pid: Option<u32>,
}

fn ser_state<S: serde::Serializer>(s: &ModelState, ser: S) -> Result<S::Ok, S::Error> {
    ser.serialize_str(s.value())
}

/// `GET /models`'s answer.
#[derive(Debug, Clone, Serialize)]
pub struct Snapshot {
    pub models: BTreeMap<String, Entry>,
    pub generations: BTreeMap<String, u64>,
    pub claims: BTreeMap<String, String>,
    /// GPU index (as a string, a JSON key) to the model holding it.
    pub gpus: BTreeMap<String, String>,
}

/// A model's newest removal.
#[derive(Debug, Clone, Copy)]
struct ExitRecord {
    generation: u64,
    returncode: i32,
}

/// A model's newest load outcome: its generation, the runner's start and the outcome
/// once there is one. `closed` once the load is over for its runner (a removal, an unload
/// starting, `ready`, [`ModelTable::end_load`]): from then on no outcome is recorded, so a
/// give-up the runner decided just before cannot land after the close.
struct OutcomeRecord {
    generation: u64,
    started_at: f64,
    outcome: Option<LoadOutcome>,
    closed: bool,
}

impl OutcomeRecord {
    /// Closes the record: `stopped` if nothing was recorded. Whether it recorded.
    fn close(&mut self, now: f64) -> bool {
        self.closed = true;
        if self.outcome.is_none() {
            self.outcome = Some(LoadOutcome::new(
                OutcomeKind::Stopped,
                now - self.started_at,
            ));
            return true;
        }
        false
    }
}

struct State {
    models: BTreeMap<String, Entry>,
    /// Bumped on every registration, never reset.
    generations: BTreeMap<String, u64>,
    claims: BTreeMap<String, String>,
    ports: PortPool,
    admission: Admission,
    exits: HashMap<String, ExitRecord>,
    outcomes: HashMap<String, OutcomeRecord>,
    /// The runner of each registered model's load (when it had one).
    runners: HashMap<String, RunnerHandle>,
}

impl State {
    /// Stops `id`'s runner of `generation`, finishes its progress entry and closes its
    /// outcome (`stopped` unless one is recorded). Whether an outcome was recorded.
    fn stop_load(&mut self, id: &str, generation: u64, load: &LoadDeps) -> bool {
        if let Some(h) = self.runners.get(id) {
            if h.generation == generation {
                h.stop();
            }
        }
        load.registry.finish(id, generation);
        match self.outcomes.get_mut(id) {
            Some(r) if r.generation == generation && !r.closed => r.close(load.clock.now()),
            _ => false,
        }
    }

    /// Removes `id`'s entry if it still names `run_id`; releases its port and GPUs,
    /// records the exit and stops its load runner. Whether it did.
    fn remove_run(&mut self, id: &str, run_id: &str, returncode: i32, load: &LoadDeps) -> bool {
        if self.models.get(id).is_none_or(|e| e.run_id != run_id) {
            return false;
        }
        let Some(entry) = self.models.remove(id) else {
            return false;
        };
        self.ports.release(entry.port);
        self.admission.release(id);
        self.exits.insert(
            id.to_string(),
            ExitRecord {
                generation: entry.generation,
                returncode,
            },
        );
        self.stop_load(id, entry.generation, load);
        self.runners.remove(id);
        true
    }
}

struct Shared {
    engines: EngineTable,
    ops: tokio::sync::Mutex<()>,
    state: Mutex<State>,
    /// Bumped on every removal: wakes the exit long polls.
    removed: watch::Sender<u64>,
    /// Bumped on every load outcome recorded: wakes the outcome long polls.
    outcomes: watch::Sender<u64>,
    load: LoadDeps,
    grace: Duration,
    /// Test seam: unload behaves as if the terminate failed (the engine is left running).
    fail_terminate: AtomicBool,
    /// Test seam: a load waits this long between its claim and its spawn.
    spawn_delay: Mutex<Duration>,
}

/// The model table. Cheap to clone: every clone is the same table. Exactly one per
/// process, next to the engine table it spawns through.
#[derive(Clone)]
pub struct ModelTable {
    shared: Arc<Shared>,
}

/// What the exit long poll found.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExitPoll {
    Running,
    Exited(i32),
}

/// `admission` refused: something is still claimed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AdmissionBusy;

impl ModelTable {
    /// An empty table over `engines`: ports 10000–10999 free, GPU ownership admission.
    pub fn new(engines: EngineTable) -> Self {
        Self::with_grace(engines, UNLOAD_GRACE)
    }

    /// [`new`](Self::new) with another unload grace. The runners sample the real vitals
    /// (`/proc`, `nvidia-smi`, the engine table's docker stats).
    pub fn with_grace(engines: EngineTable, grace: Duration) -> Self {
        let load = LoadDeps {
            vitals: Arc::new(HostVitals::for_engines(engines.clone())),
            ..LoadDeps::default()
        };
        Self::with_load(engines, grace, load)
    }

    /// [`with_grace`](Self::with_grace) with the load runners' registry, clock, vitals
    /// and intervals.
    pub fn with_load(engines: EngineTable, grace: Duration, load: LoadDeps) -> Self {
        ModelTable {
            shared: Arc::new(Shared {
                engines,
                ops: tokio::sync::Mutex::new(()),
                state: Mutex::new(State {
                    models: BTreeMap::new(),
                    generations: BTreeMap::new(),
                    claims: BTreeMap::new(),
                    ports: PortPool::new(PORT_RANGE_START, PORT_RANGE_END),
                    admission: Admission::Gpus(GpuOwnership::new()),
                    exits: HashMap::new(),
                    outcomes: HashMap::new(),
                    runners: HashMap::new(),
                }),
                removed: watch::Sender::new(0),
                outcomes: watch::Sender::new(0),
                load,
                grace,
                fail_terminate: AtomicBool::new(false),
                spawn_delay: Mutex::new(Duration::ZERO),
            }),
        }
    }

    /// Test seam: while on, `unload` does not terminate the run and treats it as a failed
    /// terminate (`returncode` null, the entry still removed and released).
    #[cfg(feature = "test-support")]
    pub fn fail_terminate(&self, on: bool) {
        self.shared.fail_terminate.store(on, Ordering::SeqCst);
    }

    /// Test seam: every later load waits `delay` between its claim and its spawn (a slow
    /// spawn, such as a docker pull).
    #[cfg(feature = "test-support")]
    pub fn delay_spawn(&self, delay: Duration) {
        *self
            .shared
            .spawn_delay
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = delay;
    }

    fn state(&self) -> MutexGuard<'_, State> {
        self.shared.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Replaces the admission ledger, unless it holds anything.
    pub fn set_admission(&self, admission: Admission) -> Result<(), AdmissionBusy> {
        let mut s = self.state();
        if !s.admission.all_claims().is_empty() || !s.admission.resident().is_empty() {
            return Err(AdmissionBusy);
        }
        s.admission = admission;
        Ok(())
    }

    pub fn allocate_port(&self) -> Result<u16, PortExhausted> {
        self.state().ports.allocate()
    }

    pub fn release_port(&self, port: u16) {
        self.state().ports.release(port);
    }

    /// `claim`: `None` when granted (free, or already `holder`'s), else the holder.
    pub fn claim(&self, id: &str, holder: &str) -> Option<String> {
        let mut s = self.state();
        match s.claims.get(id) {
            Some(cur) if cur != holder => Some(cur.clone()),
            _ => {
                s.claims.insert(id.to_string(), holder.to_string());
                None
            }
        }
    }

    /// `release_claim`: only when `holder` holds it.
    pub fn release_claim(&self, id: &str, holder: &str) {
        let mut s = self.state();
        if s.claims.get(id).is_some_and(|h| h == holder) {
            s.claims.remove(id);
        }
    }

    /// `load`, under `ops` from start to end: refused if `id` is registered (no claim
    /// touched: the running load's is its own); else the admission claim (refused with its
    /// text), the spawn through the engine table, and the registration (`loading`,
    /// generation + 1) and its exit watcher. A failure after the claim releases it, not the
    /// port (the caller's, as in Python). `caller` is the route's, for a docker spawn whose
    /// caller may go away.
    pub async fn load(
        &self,
        id: &str,
        req: LoadRequest,
        caller: &Caller,
    ) -> Result<Loaded, LoadError> {
        let _ops = self.shared.ops.lock().await;
        if self.state().models.contains_key(id) {
            return Err(LoadError::AlreadyRunning(format!(
                "model {id} already running"
            )));
        }
        self.state()
            .admission
            .claim(id, &req.claim)
            .map_err(LoadError::GpuConflict)?;
        let delay = *self
            .shared
            .spawn_delay
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if !delay.is_zero() {
            tokio::time::sleep(delay).await;
        }
        let engines = &self.shared.engines;
        let docker = matches!(req.spawn, SpawnBody::Docker(_));
        let spawned = match req.spawn {
            SpawnBody::Local(spawn) => engines
                .spawn(spawn)
                .await
                .map(|s| (s.run_id, Some(s.pid), LOCAL_HOST.to_string())),
            SpawnBody::Docker(spawn) => engines
                .spawn_docker_for(spawn, caller)
                .await
                .map(|s| (s.run_id, s.pid, s.host)),
        };
        let (run_id, pid, host) = match spawned {
            Ok(s) => s,
            Err(e) => {
                self.state().admission.release(id);
                return Err(LoadError::Spawn(e));
            }
        };
        let generation = {
            let mut s = self.state();
            let generation = s.generations.get(id).copied().unwrap_or(0) + 1;
            s.generations.insert(id.to_string(), generation);
            s.models.insert(
                id.to_string(),
                Entry {
                    run_id: run_id.clone(),
                    port: req.port,
                    host: host.clone(),
                    state: ModelState::Loading,
                    generation,
                    meta: req.meta,
                    pid,
                },
            );
            if let Some(spec) = req.runner {
                self.start_runner(
                    &mut s, id, generation, &run_id, pid, &host, req.port, docker, spec,
                );
            } else {
                // A runner of an older generation never outlives its entry; no outcome.
                s.runners.remove(id);
            }
            generation
        };
        self.watch_exit(id.to_string(), run_id.clone());
        Ok(Loaded {
            run_id,
            pid,
            host,
            generation,
        })
    }

    /// Registers the load's tracker, records its pending outcome and starts its runner
    /// (under `state`, with the registration).
    #[allow(clippy::too_many_arguments)]
    fn start_runner(
        &self,
        s: &mut State,
        id: &str,
        generation: u64,
        run_id: &str,
        pid: Option<u32>,
        host: &str,
        port: u16,
        docker: bool,
        spec: RunnerSpec,
    ) {
        let load = &self.shared.load;
        let started_at = load.clock.now();
        let started_wall = load.clock.wall();
        let mut t = LoadTracker::new(
            id,
            generation as i64,
            &spec.backend,
            started_at,
            started_wall,
        );
        t.usual = spec.usual();
        t.usual_total_s = spec.usual_total_s;
        // The docker driver never attributes GPU memory (Python: the driver has `stats`).
        t.gpu_mem_supported = !docker;
        let tracker = Arc::new(Mutex::new(t));
        load.registry.start(Arc::clone(&tracker));
        s.outcomes.insert(
            id.to_string(),
            OutcomeRecord {
                generation,
                started_at,
                outcome: None,
                closed: false,
            },
        );
        let target = VitalsTarget {
            model_id: id.to_string(),
            run_id: run_id.to_string(),
            pid,
            docker,
            gpu_indices: spec.gpu_indices.clone(),
        };
        let handle = runner::spawn(RunnerCtx {
            model_id: id.to_string(),
            generation,
            host: host.to_string(),
            port,
            spec,
            tracker,
            target,
            deps: load.clone(),
            load_host: Arc::new(self.clone()),
        });
        s.runners.insert(id.to_string(), handle);
        self.shared.outcomes.send_modify(|n| *n += 1);
    }

    /// `_watch_exit`: once the run exits, if the model still runs on it, its entry goes and
    /// its port and GPUs are released (no call from the app needed); the exit is recorded.
    fn watch_exit(&self, id: String, run_id: String) {
        let table = self.clone();
        tokio::spawn(async move {
            let rc = table.shared.engines.exit_code(&run_id).await.unwrap_or(-1);
            let removed = table
                .state()
                .remove_run(&id, &run_id, rc, &table.shared.load);
            if removed {
                table.shared.removed.send_modify(|n| *n += 1);
                table.shared.outcomes.send_modify(|n| *n += 1);
            }
        });
    }

    /// `mark_warming` (`LOADING` → `WARMING`) and `mark_ready` (`WARMING` → `READY`). For a
    /// load with a runner `warming` starts the tracker's warm-up step and `ready` ends it,
    /// finishes the progress entry, stops the runner and answers the [`ReadyTimes`].
    pub async fn mark(&self, id: &str, to: Mark) -> Result<Option<ReadyTimes>, BadState> {
        let _ops = self.shared.ops.lock().await;
        let mut s = self.state();
        let cur = s.models.get(id).map(|e| e.state);
        let (from, word, next) = match to {
            Mark::Warming => (ModelState::Loading, "warming", ModelState::Warming),
            Mark::Ready => (ModelState::Warming, "ready", ModelState::Ready),
        };
        if cur != Some(from) {
            return Err(BadState(format!(
                "cannot mark {word} from state {}: expected {}",
                py_state(cur),
                from.name()
            )));
        }
        if let Some(e) = s.models.get_mut(id) {
            e.state = next;
        }
        let Some(h) = s.runners.get(id) else {
            return Ok(None);
        };
        let load = &self.shared.load;
        let now = load.clock.now();
        let mut t = lock_tracker(&h.tracker);
        match to {
            Mark::Warming => {
                t.mark_warmup_started(now);
                Ok(None)
            }
            Mark::Ready => {
                t.mark_done(now);
                let times = ReadyTimes {
                    total_s: now - t.started_at,
                    step_durations: t.step_durations(),
                };
                drop(t);
                let generation = h.generation;
                load.registry.finish(id, generation);
                h.stop();
                // A ready load is healthy, also when the runner had not recorded it yet
                // (its health wait's next GET had not come round): never `stopped`.
                // A close wakes the polls even when it records nothing: a `skip` poll
                // answers a closed outcome.
                let closed = match s.outcomes.get_mut(id) {
                    Some(r) if r.generation == generation && !r.closed => {
                        if r.outcome.is_none() {
                            r.outcome =
                                Some(LoadOutcome::new(OutcomeKind::Healthy, now - r.started_at));
                        }
                        r.close(now);
                        true
                    }
                    _ => false,
                };
                if closed {
                    self.shared.outcomes.send_modify(|n| *n += 1);
                }
                Ok(Some(times))
            }
        }
    }

    /// `unload`: refused unless `ready` or `force`. Sets `unloading`, terminates the run
    /// with the unload grace if it still runs, then removes the entry and releases its port
    /// and GPUs, also when the terminate fails. A model not in the table has its GPU claim
    /// released (Python's `finally`) and answers `None`. Returns the run's code, `None`
    /// when unknown (no run, or the terminate failed).
    pub async fn unload(&self, id: &str, force: bool) -> Result<Option<i32>, UnloadRefused> {
        let _ops = self.shared.ops.lock().await;
        let run_id = {
            let mut s = self.state();
            match s.models.get_mut(id) {
                None => {
                    s.admission.release(id);
                    return Ok(None);
                }
                Some(e) => {
                    if e.state != ModelState::Ready && !force {
                        return Err(UnloadRefused {
                            state: e.state,
                            text: format!(
                                "refusing to unload model {}: state is {}, not READY (pass force=True to override)",
                                py_repr(id),
                                e.state.name()
                            ),
                        });
                    }
                    e.state = ModelState::Unloading;
                    let (run_id, generation) = (e.run_id.clone(), e.generation);
                    // The load is over for its runner: no outcome but `stopped` from now.
                    s.stop_load(id, generation, &self.shared.load);
                    self.shared.outcomes.send_modify(|n| *n += 1);
                    run_id
                }
            }
        };
        let engines = &self.shared.engines;
        let rc = if self.shared.fail_terminate.load(Ordering::SeqCst) {
            say(format!("unload of {id}: terminate failed (test seam)"));
            None
        } else if engines.is_running(&run_id) {
            match engines.terminate(&run_id, self.shared.grace).await {
                Some(Ok(rc)) => Some(rc),
                Some(Err(_)) => {
                    say(format!(
                        "unload of {id}: engine {run_id} did not exit; releasing its port and GPUs anyway"
                    ));
                    None
                }
                None => None,
            }
        } else {
            match engines.wait(&run_id, Duration::ZERO).await {
                Some(WaitOutcome::Exited(rc)) => Some(rc),
                _ => None,
            }
        };
        // When the exit watcher got there first it released everything already; a claim
        // made since (the next load's) is not this unload's to release.
        let removed = self
            .state()
            .remove_run(id, &run_id, rc.unwrap_or(-1), &self.shared.load);
        if removed {
            self.shared.removed.send_modify(|n| *n += 1);
            self.shared.outcomes.send_modify(|n| *n += 1);
        }
        Ok(rc)
    }

    /// What is known now of `id`'s run of `generation`: `None` while it runs; else its code
    /// when the newest record is of that generation, -1 otherwise (an older generation, or
    /// one that never ran).
    fn exit_of(&self, id: &str, generation: u64) -> Option<i32> {
        let s = self.state();
        if s.models.get(id).is_some_and(|e| e.generation == generation) {
            return None;
        }
        Some(match s.exits.get(id) {
            Some(r) if r.generation == generation => r.returncode,
            _ => -1,
        })
    }

    /// Long poll: as soon as `id`'s run of `generation` is no longer registered (its
    /// engine exited, or it was unloaded), `Exited` with its code; `Running` after
    /// `timeout`. See [`exit_of`](Self::exit_of) for an old or unknown generation.
    pub async fn wait_exit(&self, id: &str, generation: u64, timeout: Duration) -> ExitPoll {
        let mut rx = self.shared.removed.subscribe();
        let deadline = tokio::time::Instant::now() + timeout;
        loop {
            rx.borrow_and_update();
            if let Some(rc) = self.exit_of(id, generation) {
                return ExitPoll::Exited(rc);
            }
            match tokio::time::timeout_at(deadline, rx.changed()).await {
                Ok(Ok(())) => continue,
                // The sender lives as long as the table: only the deadline ends it.
                Ok(Err(_)) | Err(_) => return ExitPoll::Running,
            }
        }
    }

    /// What is known now of `id`'s load outcome of `generation` (`None` while pending;
    /// `stopped`, elapsed 0, for a generation that is not the newest recorded one: an older
    /// load, or one without a runner), and whether the load is closed (no outcome can change
    /// any more; a generation that is not the newest recorded one counts as closed).
    fn outcome_and_closed(&self, id: &str, generation: u64) -> (Option<LoadOutcome>, bool) {
        match self.state().outcomes.get(id) {
            Some(r) if r.generation == generation => (r.outcome.clone(), r.closed),
            _ => (Some(LoadOutcome::new(OutcomeKind::Stopped, 0.0)), true),
        }
    }

    /// Long poll of `id`'s load outcome of `generation`: as soon as there is one; `None`
    /// (not done) after `timeout`. See [`outcome_and_closed`](Self::outcome_and_closed).
    pub async fn load_outcome(
        &self,
        id: &str,
        generation: u64,
        timeout: Duration,
    ) -> Option<LoadOutcome> {
        self.load_outcome_past(id, generation, timeout, None).await
    }

    /// [`load_outcome`](Self::load_outcome), where an outcome of kind `skip` is not an
    /// answer yet: with `Healthy`, Python's warm-up waits for a give-up replacing it.
    /// Once the load is closed (`ready`, `end_load`, a removal) nothing can replace it, so
    /// a closed outcome of kind `skip` answers at once as `stopped` (its `elapsed_s`
    /// kept): the watch ends instead of polling forever.
    pub async fn load_outcome_past(
        &self,
        id: &str,
        generation: u64,
        timeout: Duration,
        skip: Option<OutcomeKind>,
    ) -> Option<LoadOutcome> {
        let mut rx = self.shared.outcomes.subscribe();
        let deadline = tokio::time::Instant::now() + timeout;
        loop {
            rx.borrow_and_update();
            if let (Some(o), closed) = self.outcome_and_closed(id, generation) {
                if Some(o.kind) != skip {
                    return Some(o);
                }
                if closed {
                    return Some(LoadOutcome::new(OutcomeKind::Stopped, o.elapsed_s));
                }
            }
            match tokio::time::timeout_at(deadline, rx.changed()).await {
                Ok(Ok(())) => continue,
                Ok(Err(_)) | Err(_) => return None,
            }
        }
    }

    /// Ends `id`'s load of `generation` for its runner (Python's `finally` on a path that
    /// writes its own result, such as a failed warm-up): stops the runner, finishes the
    /// progress entry, records `stopped` if nothing was recorded. Another generation's
    /// load is not touched.
    pub fn end_load(&self, id: &str, generation: u64) {
        // Woken even when nothing was recorded: a `skip` poll answers a closed outcome.
        self.state().stop_load(id, generation, &self.shared.load);
        self.shared.outcomes.send_modify(|n| *n += 1);
    }

    /// The load-progress registry.
    pub fn registry(&self) -> &Registry {
        &self.shared.load.registry
    }

    /// The runners' clock.
    pub fn clock(&self) -> &Arc<dyn Clock> {
        &self.shared.load.clock
    }

    /// The raw progress snapshot of `id`'s active load, now (`GET load-progress/{id}`).
    pub fn load_progress(&self, id: &str) -> Option<Value> {
        let c = &self.shared.load.clock;
        self.registry().snapshot(id, c.now(), c.wall())
    }

    /// The raw progress snapshots of every active load, now (`GET load-progress`).
    pub fn load_progress_all(&self) -> Vec<Value> {
        let c = &self.shared.load.clock;
        self.registry().snapshots(c.now(), c.wall())
    }

    /// The engine run `id` is registered with now, if any.
    pub fn run_id_of(&self, id: &str) -> Option<String> {
        self.state().models.get(id).map(|e| e.run_id.clone())
    }

    pub fn snapshot(&self) -> Snapshot {
        let s = self.state();
        Snapshot {
            models: s.models.clone(),
            generations: s.generations.clone(),
            claims: s.claims.clone(),
            gpus: s
                .admission
                .all_claims()
                .into_iter()
                .map(|(idx, id)| (idx.to_string(), id))
                .collect(),
        }
    }
}

impl LoadHost for ModelTable {
    fn is_current(&self, id: &str, generation: u64) -> bool {
        self.state()
            .models
            .get(id)
            .is_some_and(|e| e.generation == generation && e.state != ModelState::Unloading)
    }

    fn is_alive(&self, id: &str, generation: u64) -> bool {
        let run_id = {
            let s = self.state();
            match s.models.get(id) {
                Some(e) if e.generation == generation && e.state != ModelState::Unloading => {
                    e.run_id.clone()
                }
                _ => return false,
            }
        };
        self.shared.engines.is_running(&run_id)
    }

    fn record(&self, id: &str, generation: u64, outcome: LoadOutcome) {
        let recorded = {
            let mut s = self.state();
            match s.outcomes.get_mut(id) {
                Some(r)
                    if r.generation == generation
                        && !r.closed
                        && LoadOutcome::may_replace(r.outcome.as_ref(), &outcome) =>
                {
                    r.outcome = Some(outcome);
                    true
                }
                _ => false,
            }
        };
        if recorded {
            self.shared.outcomes.send_modify(|n| *n += 1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn py_repr_quotes_as_python() {
        assert_eq!(py_repr("0123abcd"), "'0123abcd'");
        assert_eq!(py_repr("it's"), "\"it's\"");
        assert_eq!(py_repr("a'b\"c"), "'a\\'b\"c'");
        assert_eq!(py_repr("a\\b\n"), "'a\\\\b\\n'");
    }

    #[test]
    fn state_texts() {
        assert_eq!(py_state(None), "None");
        assert_eq!(
            py_state(Some(ModelState::Unloading)),
            "ModelState.UNLOADING"
        );
        assert_eq!(ModelState::Warming.value(), "warming");
    }
}
