//! The orphan reaper, ported from `app/runtime/watchdog.py` (`_classify_gpu_holders`,
//! `reap_orphan_gpu_holders`, `wait_for_gpu_release`, `EngineOwnership` and the
//! wrapper-pid ledger, #218).
//!
//! When the watchdog restarts a model, the force-unload kills only the process the driver
//! spawned (the `vllm serve` wrapper); its TP workers are grandchildren and survive it,
//! still holding the VRAM. This finds them and kills them, and only them.
//!
//! A GPU compute process is killed only when all of these hold:
//!
//! * its session id is one of the model's sessions. A local run is started with `setsid`,
//!   so the wrapper is its session's leader and every worker it forks keeps that session
//!   id after the wrapper is gone: the one fact about an orphan that outlives its tree;
//! * it is not a live engine's: its session is not a running run's, and no running run is
//!   among its first 20 ancestors (`/proc/<pid>/status` `PPid`);
//! * its cmdline says `VLLM::` or `vllm` (defence in depth: a session id is a pid, and pid
//!   numbers wrap);
//! * beyond Python: it is not pid 0 or 1, not `lmw` itself and not in `lmw`'s own session.
//!
//! Anything in neither set and not provably ours is *declined*, with the reason, and
//! logged; a live engine's process is neither. The kill is SIGKILL, no grace.
//!
//! The ledger is the [`EngineTable`] itself ([`Ownership::for_restart`]): every run of the
//! model running or exited within the last [`LEDGER_TTL`] (the newest [`LEDGER_CAP`]), plus the pids
//! the caller sampled before its force-unload (`doomed_pids`), plus every running run of
//! any model (which are also the "live" set). An empty set of sessions kills nothing.
//!
//! The log lines are `watchdog.py`'s, word for word: operators grep them.

use std::collections::BTreeSet;
use std::io;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use serde::Serialize;

use super::load::runner::BoxFuture;
use super::table::{EngineTable, RunPid};
use crate::gpu::nvml::NvmlSource;
use crate::gpu::run::{RunOutcome, Runner};
use crate::gpu::smi::{parse_compute_apps_csv, NVIDIA_SMI_APPS_CMD};
use crate::gpu::GpuProbe;

/// `_WRAPPER_PID_TTL_S`: how long a run's pid may be trusted as one of the model's
/// sessions after the run was last seen running: its exit, or now while it runs.
pub const LEDGER_TTL: Duration = Duration::from_secs(900);
/// `_WRAPPER_PID_CAP`: at most this many of the model's newest runs.
pub const LEDGER_CAP: usize = 8;
/// `wait_for_gpu_release`'s `timeout_s` and `interval_s`.
pub const WAIT_TIMEOUT: Duration = Duration::from_secs(30);
pub const WAIT_INTERVAL: Duration = Duration::from_secs(2);
/// The nvidia-smi fallback's timeout (`_gpu_compute_apps_nvidia_smi`).
pub const SMI_TIMEOUT: Duration = Duration::from_secs(15);
/// How many parents the live-ancestor walk looks at.
const ANCESTOR_DEPTH: usize = 20;

/// What `lmw` can prove about which GPU processes are its own (`EngineOwnership`).
///
/// `sessions`: the session ids of engines it started (their pids, live or exited).
/// `live_pids`: the pids of the runs still running, whose workers are not to be touched.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Ownership {
    pub sessions: BTreeSet<i32>,
    pub live_pids: BTreeSet<i32>,
}

impl Ownership {
    /// `engine_ownership(sup, also_sessions=doomed)` plus the ledger, from the table's
    /// runs at `now`: the model's runs last seen at most [`LEDGER_TTL`] ago (the newest
    /// [`LEDGER_CAP`] by that time), every running run's pid (any model; these are the
    /// live pids too), and `doomed` (pids at or below 1 dropped: Python drops `None`, and
    /// 0 or 1 is never an engine).
    ///
    /// "Last seen" is Python's ledger stamp: its tick re-records a live wrapper every
    /// interval, so a running run is seen `now` and an exited one at its exit (not its
    /// spawn: an engine that served for hours and crashed a minute ago is fresh). A run
    /// whose exit time is unknown counts from its spawn. Running runs are in the sessions
    /// whatever the cap.
    pub fn for_restart(runs: &[RunPid], model_id: &str, doomed: &[i32], now: Instant) -> Ownership {
        let mut sessions: BTreeSet<i32> = doomed.iter().copied().filter(|p| *p > 1).collect();
        let mut live = BTreeSet::new();
        let seen = |r: &RunPid| {
            if r.running {
                now
            } else {
                r.exited_at.unwrap_or(r.spawned_at)
            }
        };
        let mut fresh: Vec<&RunPid> = runs
            .iter()
            .filter(|r| r.model_id == model_id && r.pid.is_some())
            .filter(|r| now.saturating_duration_since(seen(r)) <= LEDGER_TTL)
            .collect();
        fresh.sort_by_key(|r| std::cmp::Reverse(seen(r)));
        for r in fresh.into_iter().take(LEDGER_CAP) {
            sessions.extend(r.pid.map(|p| p as i32));
        }
        for r in runs.iter().filter(|r| r.running) {
            if let Some(pid) = r.pid {
                sessions.insert(pid as i32);
                live.insert(pid as i32);
            }
        }
        Ownership {
            sessions,
            live_pids: live,
        }
    }
}

type Getsid = Box<dyn Fn(i32) -> Result<i32, i32> + Send + Sync>;
type Kill = Box<dyn Fn(i32) -> Result<(), i32> + Send + Sync>;
type Log = Box<dyn Fn(String) + Send + Sync>;

/// The host the reaper reads and kills on: the `/proc` root for cmdlines and parents,
/// `getsid` (`Err(errno)` when it fails), the kill (`Err(errno)`), the log line sink, and
/// `lmw`'s own pid and session (never reaped). [`Host::system`] is the real one; tests
/// build their own.
pub struct Host {
    pub proc_root: PathBuf,
    pub getsid: Getsid,
    pub kill: Kill,
    pub log: Log,
    pub self_pid: u32,
    /// `None` if `getsid(0)` failed.
    pub self_sid: Option<i32>,
}

fn last_errno() -> i32 {
    io::Error::last_os_error().raw_os_error().unwrap_or(0)
}

impl Host {
    /// `/proc`, `getsid(2)`, SIGKILL by `kill(2)`, and `lmw: <line>` on stderr.
    pub fn system() -> Host {
        Host {
            proc_root: PathBuf::from("/proc"),
            getsid: Box::new(|pid| {
                // SAFETY: a plain syscall with an integer argument.
                let sid = unsafe { libc::getsid(pid as libc::pid_t) };
                if sid < 0 {
                    Err(last_errno())
                } else {
                    Ok(sid as i32)
                }
            }),
            kill: Box::new(|pid| {
                // SAFETY: a plain syscall with integer arguments.
                if unsafe { libc::kill(pid as libc::pid_t, libc::SIGKILL) } == 0 {
                    Ok(())
                } else {
                    Err(last_errno())
                }
            }),
            log: Box::new(super::say),
            self_pid: std::process::id(),
            // SAFETY: a plain syscall with an integer argument.
            self_sid: match unsafe { libc::getsid(0) } {
                sid if sid < 0 => None,
                sid => Some(sid),
            },
        }
    }

    /// `_cmdline`: the NULs as spaces (so a trailing one too), invalid UTF-8 replaced;
    /// `""` when unreadable.
    fn cmdline(&self, pid: u32) -> String {
        match std::fs::read(self.proc_root.join(pid.to_string()).join("cmdline")) {
            Ok(raw) => {
                let spaced: Vec<u8> = raw
                    .into_iter()
                    .map(|b| if b == 0 { b' ' } else { b })
                    .collect();
                String::from_utf8_lossy(&spaced).into_owned()
            }
            Err(_) => String::new(),
        }
    }

    /// `_ppid`: `PPid:` of `/proc/<pid>/status`, `None` when unreadable.
    fn ppid(&self, pid: i32) -> Option<i32> {
        let text =
            std::fs::read_to_string(self.proc_root.join(pid.to_string()).join("status")).ok()?;
        let line = text.lines().find(|l| l.starts_with("PPid:"))?;
        line.split_whitespace().nth(1)?.parse().ok()
    }

    /// `_has_live_ancestor`: a running run among the first 20 parents.
    fn has_live_ancestor(&self, pid: u32, live: &BTreeSet<i32>) -> bool {
        let mut seen = 0;
        let mut cur = self.ppid(pid as i32);
        while let Some(p) = cur {
            if p <= 1 || seen >= ANCESTOR_DEPTH {
                break;
            }
            if live.contains(&p) {
                return true;
            }
            cur = self.ppid(p);
            seen += 1;
        }
        false
    }
}

/// `errno.errorcode.get(e, str(e))`.
fn errno_name(e: i32) -> String {
    let names: &[(i32, &str)] = &[
        (libc::EPERM, "EPERM"),
        (libc::ENOENT, "ENOENT"),
        (libc::ESRCH, "ESRCH"),
        (libc::EINTR, "EINTR"),
        (libc::EIO, "EIO"),
        (libc::ENXIO, "ENXIO"),
        (libc::EBADF, "EBADF"),
        (libc::ECHILD, "ECHILD"),
        (libc::EAGAIN, "EAGAIN"),
        (libc::ENOMEM, "ENOMEM"),
        (libc::EACCES, "EACCES"),
        (libc::EFAULT, "EFAULT"),
        (libc::EBUSY, "EBUSY"),
        (libc::EINVAL, "EINVAL"),
        (libc::ENOSYS, "ENOSYS"),
    ];
    names
        .iter()
        .find(|(n, _)| *n == e)
        .map(|(_, name)| name.to_string())
        .unwrap_or_else(|| e.to_string())
}

/// `str(OSError)`: `[Errno 3] No such process`.
fn os_error_text(e: i32) -> String {
    let full = io::Error::from_raw_os_error(e).to_string();
    let text = full
        .strip_suffix(&format!(" (os error {e})"))
        .unwrap_or(&full);
    format!("[Errno {e}] {text}")
}

/// Python's `s[:n]`: the first `n` characters.
fn head(s: &str, n: usize) -> String {
    s.chars().take(n).collect()
}

/// `_classify_gpu_holders` over `apps` (`(pid, used MiB)`): the reapable `(pid, cmdline)`
/// and the declined `"pid <pid>: <reason>"`, in the apps' order. A live engine's process
/// is in neither.
pub fn classify(
    owned: &Ownership,
    apps: &[(u32, u64)],
    host: &Host,
) -> (Vec<(u32, String)>, Vec<String>) {
    classify_until(owned, apps, host, None)
}

/// [`classify`], stopping before the next app once `deadline` has passed (logged: the
/// apps not looked at are neither reaped nor declined).
pub fn classify_until(
    owned: &Ownership,
    apps: &[(u32, u64)],
    host: &Host,
    deadline: Option<Instant>,
) -> (Vec<(u32, String)>, Vec<String>) {
    let (reapable, declined, _) = classify_checked(owned, apps, host, deadline);
    (reapable, declined)
}

/// [`classify_until`], and whether every app was looked at (`false`: cut short).
fn classify_checked(
    owned: &Ownership,
    apps: &[(u32, u64)],
    host: &Host,
    deadline: Option<Instant>,
) -> (Vec<(u32, String)>, Vec<String>, bool) {
    let mut reapable = Vec::new();
    let mut declined = Vec::new();
    for (i, &(pid, used)) in apps.iter().enumerate() {
        if deadline.is_some_and(|d| Instant::now() >= d) {
            (host.log)(format!(
                "watchdog: orphan reap cut short at its deadline; {} GPU process(es) not looked at",
                apps.len() - i
            ));
            return (reapable, declined, false);
        }
        let cmd = host.cmdline(pid);
        // Beyond Python's guards: never init (or a pid that is no pid), never lmw, never
        // a process in lmw's own session (the app it supervises among them).
        if pid <= 1 || pid > i32::MAX as u32 {
            declined.push(format!(
                "pid {pid}: pid {pid} is never ours; {used} MiB; {}",
                head(&cmd, 80)
            ));
            continue;
        }
        if pid == host.self_pid {
            declined.push(format!(
                "pid {pid}: pid {pid} is lmw itself; {used} MiB; {}",
                head(&cmd, 80)
            ));
            continue;
        }
        let sid = match (host.getsid)(pid as i32) {
            Ok(sid) => sid,
            Err(e) => {
                declined.push(format!(
                    "pid {pid}: session=unreadable ({}) not one of ours; {used} MiB; {}",
                    errno_name(e),
                    head(&cmd, 80)
                ));
                continue;
            }
        };
        if host.self_sid == Some(sid) {
            declined.push(format!(
                "pid {pid}: session {sid} is lmw's own; {used} MiB; {}",
                head(&cmd, 80)
            ));
            continue;
        }
        if !owned.sessions.contains(&sid) {
            declined.push(format!(
                "pid {pid}: session={sid} not one of ours; {used} MiB; {}",
                head(&cmd, 80)
            ));
            continue;
        }
        if owned.live_pids.contains(&sid) || host.has_live_ancestor(pid, &owned.live_pids) {
            continue;
        }
        if !cmd.contains("VLLM::") && !cmd.to_lowercase().contains("vllm") {
            declined.push(format!(
                "pid {pid}: in our session {sid} but does not look like vLLM; {used} MiB; {}",
                head(&cmd, 80)
            ));
            continue;
        }
        reapable.push((pid, cmd));
    }
    (reapable, declined, true)
}

/// What one [`reap`] did.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Reaped {
    pub killed: Vec<u32>,
    pub declined: Vec<String>,
}

/// `reap_orphan_gpu_holders`: classify, log what is left alone, SIGKILL the reapable
/// (a kill that fails is logged and the rest still go).
pub fn reap(owned: &Ownership, apps: &[(u32, u64)], host: &Host) -> Reaped {
    reap_until(owned, apps, host, None)
}

/// [`reap`], its classification stopping at `deadline` ([`classify_until`]).
pub fn reap_until(
    owned: &Ownership,
    apps: &[(u32, u64)],
    host: &Host,
    deadline: Option<Instant>,
) -> Reaped {
    let (reapable, declined) = classify_until(owned, apps, host, deadline);
    if !declined.is_empty() {
        (host.log)(format!(
            "watchdog: leaving {} GPU process(es) alone — not provably ours (#218): {}",
            declined.len(),
            declined.join("; ")
        ));
    }
    let mut killed = Vec::new();
    for (pid, cmd) in reapable {
        match (host.kill)(pid as i32) {
            Ok(()) => {
                killed.push(pid);
                (host.log)(format!(
                    "watchdog: killed orphaned GPU holder {pid} ({})",
                    head(&cmd, 60)
                ));
            }
            Err(e) => (host.log)(format!(
                "watchdog: could not kill orphan {pid}: {}",
                os_error_text(e)
            )),
        }
    }
    Reaped { killed, declined }
}

/// The GPU compute apps, `(pid, used MiB)`; `[]` on any failure.
pub trait AppsSource: Send + Sync {
    fn apps(&self) -> BoxFuture<'_, Vec<(u32, u64)>>;
}

/// `_gpu_compute_apps`: NVML first (the probe's gate), else nvidia-smi's compute apps
/// through the probe's runner (15 s), taking the pid and the memory.
impl<R: Runner, N: NvmlSource> AppsSource for GpuProbe<R, N> {
    fn apps(&self) -> BoxFuture<'_, Vec<(u32, u64)>> {
        Box::pin(async move {
            if let Some(snap) = self.nvml_raw().await {
                return snap.apps.iter().map(|a| (a.pid, a.memory_mib)).collect();
            }
            match self.runner().run(NVIDIA_SMI_APPS_CMD, SMI_TIMEOUT).await {
                RunOutcome::Ok(stdout) => parse_compute_apps_csv(&stdout)
                    .into_iter()
                    .filter_map(|a| {
                        Some((
                            u32::try_from(a.pid).ok()?,
                            u64::try_from(a.memory_mib).ok()?,
                        ))
                    })
                    .collect(),
                _ => Vec::new(),
            }
        })
    }
}

/// Classifies off the async workers (/proc reads and `getsid`): `true` only when every
/// app was looked at and none is reapable. A classification cut short at `deadline`
/// (the apps read answered after it) has not seen the holders it skipped: not released.
async fn classify_blocking(
    owned: &Ownership,
    apps: Vec<(u32, u64)>,
    host: &Arc<Host>,
    deadline: Instant,
) -> bool {
    let (owned, host) = (owned.clone(), Arc::clone(host));
    tokio::task::spawn_blocking(move || {
        let (reapable, _, complete) = classify_checked(&owned, &apps, &host, Some(deadline));
        complete && reapable.is_empty()
    })
    .await
    .unwrap_or(false)
}

/// `wait_for_gpu_release`: re-reads the apps and re-classifies every `interval` until no
/// reapable holder is left (`true`) or `timeout` has passed (`false`). A declined holder
/// is not waited on.
pub async fn wait_released(
    owned: &Ownership,
    apps: &dyn AppsSource,
    host: &Arc<Host>,
    timeout: Duration,
    interval: Duration,
) -> bool {
    let deadline = Instant::now() + timeout;
    while Instant::now() < deadline {
        let now_apps = apps.apps().await;
        if classify_blocking(owned, now_apps, host, deadline).await {
            return true;
        }
        tokio::time::sleep(interval).await;
    }
    false
}

/// The answer of `POST /internal/v1/models/{id}/reap-orphans`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ReapAnswer {
    pub killed: Vec<u32>,
    pub declined: Vec<String>,
    pub released: bool,
}

/// The restart's timings: the wait for release and its poll interval
/// (`wait_for_gpu_release`'s 30 s and 2 s), and the bound on the whole reap.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Timing {
    pub wait: Duration,
    pub interval: Duration,
    pub bound: Duration,
}

impl Timing {
    /// The route's: 30 s, every 2 s, the apps reads, the classification and the wait
    /// bounded at 45 s.
    pub const ROUTE: Timing = Timing {
        wait: WAIT_TIMEOUT,
        interval: WAIT_INTERVAL,
        bound: Duration::from_secs(45),
    };
}

/// Live runs of `model_id` other than `held_run` (the run the model table holds for it):
/// a run the unload gave up on (it did not exit even after SIGKILL, e.g. a wrapper in
/// D-state). Its pid stays in the live set, so its workers are never reaped; this says so.
pub fn stuck_runs(runs: &[RunPid], model_id: &str, held_run: Option<&str>) -> Vec<u32> {
    let mut pids: Vec<u32> = runs
        .iter()
        .filter(|r| r.running && r.model_id == model_id && Some(r.run_id.as_str()) != held_run)
        .filter_map(|r| r.pid)
        .collect();
    pids.sort_unstable();
    pids
}

/// The restart's reap for `model_id`: the ownership from the table and `doomed`, one
/// reap over the current apps, then, only if something was killed, the wait for its
/// release. `released` is true when nothing was killed. `held_run` is the run the model
/// table holds for the model now: any other live run of the model did not exit when it
/// was stopped; it is logged and declined, never killed (its workers stay protected).
///
/// Bounded by `timing.bound`: an apps read that has not answered by then is no apps, the
/// classification stops at it (logged), and a wait cut off by it is `released: false`.
/// A single `/proc` read or kill in flight is not interrupted.
pub async fn reap_orphans(
    table: &EngineTable,
    model_id: &str,
    held_run: Option<&str>,
    doomed: &[i32],
    apps: &dyn AppsSource,
    host: Arc<Host>,
    timing: Timing,
) -> ReapAnswer {
    let deadline = Instant::now() + timing.bound;
    let runs = table.run_pids();
    let owned = Ownership::for_restart(&runs, model_id, doomed, Instant::now());
    let mut stuck = Vec::new();
    for pid in stuck_runs(&runs, model_id, held_run) {
        (host.log)(format!(
            "watchdog: {model_id}'s run {pid} did not exit; its workers are left alone"
        ));
        stuck.push(format!(
            "pid {pid}: model's run {pid} did not exit; its workers are left alone"
        ));
    }
    let now_apps = tokio::time::timeout(timing.bound, apps.apps())
        .await
        .unwrap_or_default();
    let reaped = {
        let (owned, host) = (owned.clone(), Arc::clone(&host));
        tokio::task::spawn_blocking(move || reap_until(&owned, &now_apps, &host, Some(deadline)))
            .await
            .unwrap_or_default()
    };
    let released = reaped.killed.is_empty() || {
        let left = deadline.saturating_duration_since(Instant::now());
        let wait = wait_released(&owned, apps, &host, timing.wait, timing.interval);
        tokio::time::timeout(left, wait).await.unwrap_or(false)
    };
    stuck.extend(reaped.declined);
    ReapAnswer {
        killed: reaped.killed,
        declined: stuck,
        released,
    }
}
