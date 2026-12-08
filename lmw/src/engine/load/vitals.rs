//! The load vitals sampler, a port of `app/runtime/load_progress/vitals.py`
//! (`sample_vitals`, `default_compute_apps`): how much CPU, GPU memory and disk reading
//! the engine's processes are doing, so the tracker can tell a slow-but-busy load from a
//! stuck one.
//!
//! - A local run: every engine is spawned in a session of its own, so its process tree is
//!   every `/proc/<n>` whose pgrp is the engine pid (re-parented workers included), plus
//!   the pid itself. CPU = Σ(utime + stime) / `SC_CLK_TCK`; read bytes = Σ `rchar`; GPU
//!   memory = Σ `used_memory` of the `nvidia-smi --query-compute-apps` rows whose pid is
//!   in that set, `None` when no row is (never unattributable memory).
//! - A docker run: CPU = `cpu_stats.cpu_usage.total_usage` / 1e9, read bytes = Σ the
//!   `blkio_stats.io_service_bytes_recursive` `Read` values, from the daemon's one-shot
//!   stats; GPU memory is `None` by design (a sibling container's pids are not ours).
//!
//! Every probe is bounded at 3.0 s and a failure or a timeout is a `None` field; the
//! sampler never fails. The /proc reads run in `spawn_blocking`.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use serde_json::Value;

use super::runner::{BoxFuture, Clock, VitalsSource, VitalsTarget};
use super::tracker::VitalsSample;
use crate::engine::table::{EngineTable, StatsOutcome};
use crate::gpu::run::Runner;
use crate::gpu::smi::{parse_compute_apps_csv, NVIDIA_SMI_APPS_CMD};
use crate::gpu::types::GpuComputeApp;

/// Every probe's bound (`_PROBE_TIMEOUT`).
pub const PROBE_TIMEOUT: Duration = Duration::from_secs(3);

/// `_CLK_TCK`'s fallback when `sysconf` cannot tell.
pub const CLK_TCK_FALLBACK: i64 = 100;

/// `os.sysconf("SC_CLK_TCK")`, else 100.
pub fn clk_tck() -> i64 {
    // SAFETY: sysconf has no preconditions.
    let n = unsafe { libc::sysconf(libc::_SC_CLK_TCK) };
    if n > 0 {
        n as i64
    } else {
        CLK_TCK_FALLBACK
    }
}

// ---------------------------------------------------------------------------
// Probe sources
// ---------------------------------------------------------------------------

/// The `compute_apps` callable: the current compute apps, `[]` on any failure.
pub trait ComputeApps: Send + Sync {
    fn compute_apps(&self) -> BoxFuture<'_, Vec<GpuComputeApp>>;
}

/// `default_compute_apps`: `NVIDIA_SMI_APPS_CMD` through a probe runner (bounded at 3 s)
/// and `parse_compute_apps_csv`; absent, failing or timing out is `[]`.
pub struct SmiComputeApps<R: Runner> {
    runner: R,
}

impl<R: Runner> SmiComputeApps<R> {
    pub fn new(runner: R) -> Self {
        SmiComputeApps { runner }
    }
}

impl<R: Runner> ComputeApps for SmiComputeApps<R> {
    fn compute_apps(&self) -> BoxFuture<'_, Vec<GpuComputeApp>> {
        Box::pin(async move {
            match self.runner.run(NVIDIA_SMI_APPS_CMD, PROBE_TIMEOUT).await {
                crate::gpu::run::RunOutcome::Ok(stdout) => parse_compute_apps_csv(&stdout),
                _ => Vec::new(),
            }
        })
    }
}

/// `driver.stats(handle)`: a docker run's one-shot stats object, `None` on any failure.
pub trait DockerStats: Send + Sync {
    fn stats<'a>(&'a self, run_id: &'a str) -> BoxFuture<'a, Option<Value>>;
}

impl DockerStats for EngineTable {
    fn stats<'a>(&'a self, run_id: &'a str) -> BoxFuture<'a, Option<Value>> {
        Box::pin(async move {
            match EngineTable::stats(self, run_id).await {
                StatsOutcome::Stats(v) => v,
                StatsOutcome::UnknownRun | StatsOutcome::NotDocker => None,
            }
        })
    }
}

// ---------------------------------------------------------------------------
// /proc
// ---------------------------------------------------------------------------

/// The fields of `/proc/<pid>/stat` after the comm's closing `)`, or `None` when the
/// file cannot be read or has no `)`.
fn stat_rest(pid: i64, proc_root: &Path) -> Option<Vec<String>> {
    let raw = std::fs::read_to_string(proc_root.join(pid.to_string()).join("stat")).ok()?;
    let rparen = raw.rfind(')')?;
    Some(
        raw[rparen + 1..]
            .split_whitespace()
            .map(str::to_string)
            .collect(),
    )
}

/// `read_pgid`: field 2 after the `)`.
pub fn read_pgid(pid: i64, proc_root: &Path) -> Option<i64> {
    stat_rest(pid, proc_root)?.get(2)?.parse().ok()
}

/// `_read_stat_ticks`: utime + stime (fields 11 and 12 after the `)`).
fn read_stat_ticks(pid: i64, proc_root: &Path) -> Option<i64> {
    let rest = stat_rest(pid, proc_root)?;
    if rest.len() < 13 {
        return None;
    }
    let utime: i64 = rest[11].parse().ok()?;
    let stime: i64 = rest[12].parse().ok()?;
    Some(utime + stime)
}

/// `_read_io_rchar`: the first `rchar:` line's value.
fn read_io_rchar(pid: i64, proc_root: &Path) -> Option<i64> {
    let raw = std::fs::read_to_string(proc_root.join(pid.to_string()).join("io")).ok()?;
    for line in raw.lines() {
        if line.starts_with("rchar:") {
            let parts: Vec<&str> = line.split_whitespace().collect();
            if parts.len() >= 2 {
                return parts[1].parse().ok();
            }
        }
    }
    None
}

/// `_pgrp_members`: `pid` and every pid under `proc_root` whose pgrp is `pid`.
pub fn pgrp_members(pid: i64, proc_root: &Path) -> BTreeSet<i64> {
    let mut members = BTreeSet::from([pid]);
    let Ok(entries) = std::fs::read_dir(proc_root) else {
        return members;
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(name) = name.to_str() else { continue };
        if name.is_empty() || !name.bytes().all(|b| b.is_ascii_digit()) {
            continue;
        }
        let Ok(other) = name.parse::<i64>() else {
            continue;
        };
        if other == pid {
            continue;
        }
        if read_pgid(other, proc_root) == Some(pid) {
            members.insert(other);
        }
    }
    members
}

/// `_proc_cpu_read`: Σ ticks / `clk_tck` and Σ `rchar` over `pids`; `(None, None)` when no
/// pid had either readable. A vanished pid contributes nothing.
pub fn proc_cpu_read(
    pids: &BTreeSet<i64>,
    proc_root: &Path,
    clk_tck: i64,
) -> (Option<f64>, Option<i64>) {
    let mut ticks = 0i64;
    let mut rchar = 0i64;
    let mut saw_any = false;
    for pid in pids {
        if let Some(t) = read_stat_ticks(*pid, proc_root) {
            ticks += t;
            saw_any = true;
        }
        if let Some(r) = read_io_rchar(*pid, proc_root) {
            rchar += r;
            saw_any = true;
        }
    }
    if !saw_any {
        return (None, None);
    }
    let cpu = (clk_tck > 0).then(|| ticks as f64 / clk_tck as f64);
    (cpu, Some(rchar))
}

// ---------------------------------------------------------------------------
// Docker stats
// ---------------------------------------------------------------------------

/// Python's `float(x)` of a JSON value, for the numbers and strings a stats object holds.
fn py_float(v: &Value) -> Option<f64> {
    match v {
        Value::Number(n) => n.as_f64(),
        Value::Bool(b) => Some(f64::from(u8::from(*b))),
        Value::String(s) => s.trim().parse().ok(),
        _ => None,
    }
}

/// Python's `int(x)` of a JSON value.
fn py_int(v: &Value) -> Option<i64> {
    match v {
        Value::Number(n) => n.as_i64().or_else(|| n.as_f64().map(|f| f.trunc() as i64)),
        Value::Bool(b) => Some(i64::from(*b)),
        Value::String(s) => s.trim().parse().ok(),
        _ => None,
    }
}

/// `_safe_docker_cpu_read` past the stats call: CPU seconds and read bytes of a stats
/// object, each `None` when its part is missing or malformed.
pub fn docker_cpu_read(stats: &Value) -> (Option<f64>, Option<i64>) {
    let cpu = stats
        .get("cpu_stats")
        .and_then(|c| c.get("cpu_usage"))
        .and_then(|c| c.get("total_usage"))
        .and_then(py_float)
        .map(|ns| ns / 1_000_000_000.0);
    let reads = (|| {
        let ops = stats
            .get("blkio_stats")?
            .get("io_service_bytes_recursive")?;
        let mut total = 0i64;
        match ops {
            // `ops or []`.
            Value::Null => {}
            Value::Array(items) => {
                for op in items {
                    if let Value::Object(o) = op {
                        if o.get("op").and_then(Value::as_str) == Some("Read") {
                            total += match o.get("value") {
                                None => 0,
                                Some(v) => py_int(v)?,
                            };
                        }
                    }
                }
            }
            // Iterating a str or a dict yields no dicts; a number cannot be iterated.
            Value::String(_) | Value::Object(_) => {}
            Value::Bool(_) | Value::Number(_) => return None,
        }
        Some(total)
    })();
    (cpu, reads)
}

// ---------------------------------------------------------------------------
// The sampler
// ---------------------------------------------------------------------------

/// `_safe_pgrp_set`: the group off the runtime, bounded; `None` without a pid or on a
/// failure or a timeout.
async fn safe_pgrp_set(pid: Option<u32>, proc_root: &Path) -> Option<BTreeSet<i64>> {
    let pid = i64::from(pid?);
    let root = proc_root.to_path_buf();
    let scan = tokio::task::spawn_blocking(move || pgrp_members(pid, &root));
    tokio::time::timeout(PROBE_TIMEOUT, scan).await.ok()?.ok()
}

/// `_safe_proc_cpu_read`: off the runtime, bounded; `(None, None)` on a failure.
async fn safe_proc_cpu_read(
    pids: &BTreeSet<i64>,
    proc_root: &Path,
    clk_tck: i64,
) -> (Option<f64>, Option<i64>) {
    let (pids, root) = (pids.clone(), proc_root.to_path_buf());
    let read = tokio::task::spawn_blocking(move || proc_cpu_read(&pids, &root, clk_tck));
    match tokio::time::timeout(PROBE_TIMEOUT, read).await {
        Ok(Ok(v)) => v,
        _ => (None, None),
    }
}

/// `_safe_gpu_mem`: Σ memory of the apps in `pids`; `None` on a failure, a timeout, no
/// apps or none attributable.
async fn safe_gpu_mem(apps: &dyn ComputeApps, pids: &BTreeSet<i64>) -> Option<i64> {
    let apps = tokio::time::timeout(PROBE_TIMEOUT, apps.compute_apps())
        .await
        .ok()?;
    let mut total = 0i64;
    let mut saw = false;
    for app in &apps {
        if pids.contains(&app.pid) {
            total += app.memory_mib;
            saw = true;
        }
    }
    saw.then_some(total)
}

/// `sample_vitals`: one sample of `target`'s engine; `at` is `clock.now()` at the start.
pub async fn sample(
    target: &VitalsTarget,
    proc_root: &Path,
    clk_tck: i64,
    compute_apps: &dyn ComputeApps,
    stats: &dyn DockerStats,
    clock: &dyn Clock,
) -> VitalsSample {
    let at = clock.now();
    let mut cpu_seconds = None;
    let mut read_bytes = None;
    let mut gpu_mem_mib = None;
    let mut pgrp: Option<BTreeSet<i64>> = None;

    if target.docker {
        if let Ok(Some(s)) = tokio::time::timeout(PROBE_TIMEOUT, stats.stats(&target.run_id)).await
        {
            (cpu_seconds, read_bytes) = docker_cpu_read(&s);
        }
    } else {
        pgrp = safe_pgrp_set(target.pid, proc_root).await;
        if let Some(pids) = pgrp.as_ref().filter(|p| !p.is_empty()) {
            (cpu_seconds, read_bytes) = safe_proc_cpu_read(pids, proc_root, clk_tck).await;
        }
        // The walk failed: once more for the GPU attribution, as Python.
        if pgrp.is_none() && target.pid.is_some() {
            pgrp = safe_pgrp_set(target.pid, proc_root).await;
        }
    }
    if let Some(pids) = pgrp.as_ref().filter(|p| !p.is_empty()) {
        gpu_mem_mib = safe_gpu_mem(compute_apps, pids).await;
    }
    VitalsSample {
        at,
        cpu_seconds,
        gpu_mem_mib,
        read_bytes,
    }
}

/// The runner's real [`VitalsSource`]: /proc under `proc_root`, compute apps and docker
/// stats from the given sources.
pub struct HostVitals {
    proc_root: PathBuf,
    clk_tck: i64,
    compute_apps: Arc<dyn ComputeApps>,
    stats: Arc<dyn DockerStats>,
}

impl HostVitals {
    pub fn new(
        proc_root: PathBuf,
        clk_tck: i64,
        compute_apps: Arc<dyn ComputeApps>,
        stats: Arc<dyn DockerStats>,
    ) -> Self {
        HostVitals {
            proc_root,
            clk_tck,
            compute_apps,
            stats,
        }
    }

    /// The production sampler: `/proc`, the system's clock tick, `nvidia-smi` through the
    /// GPU probe's runner and `engines`' docker stats.
    pub fn for_engines(engines: EngineTable) -> Self {
        HostVitals::new(
            PathBuf::from("/proc"),
            clk_tck(),
            Arc::new(SmiComputeApps::new(crate::gpu::run::TokioRunner)),
            Arc::new(engines),
        )
    }
}

impl VitalsSource for HostVitals {
    fn sample<'a>(
        &'a self,
        target: &'a VitalsTarget,
        clock: &'a dyn Clock,
    ) -> BoxFuture<'a, Option<VitalsSample>> {
        Box::pin(async move {
            Some(
                sample(
                    target,
                    &self.proc_root,
                    self.clk_tck,
                    self.compute_apps.as_ref(),
                    self.stats.as_ref(),
                    clock,
                )
                .await,
            )
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn clk_tck_is_positive() {
        assert!(clk_tck() > 0);
    }

    #[test]
    fn docker_cpu_read_shapes() {
        assert_eq!(docker_cpu_read(&json!({})), (None, None));
        assert_eq!(
            docker_cpu_read(&json!({"cpu_stats": {"cpu_usage": {"total_usage": "1500000000"}}})),
            (Some(1.5), None)
        );
        assert_eq!(
            docker_cpu_read(
                &json!({"cpu_stats": null, "blkio_stats": {"io_service_bytes_recursive": 3}})
            ),
            (None, None)
        );
        assert_eq!(
            docker_cpu_read(
                &json!({"blkio_stats": {"io_service_bytes_recursive": [{"op": "Read", "value": 2.9}]}})
            ),
            (None, Some(2))
        );
    }

    #[test]
    fn pgid_reads_past_a_comm_with_parens() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(dir.path().join("5")).unwrap();
        std::fs::write(dir.path().join("5/stat"), "5 (a) b) S 1 42 1\n").unwrap();
        assert_eq!(read_pgid(5, dir.path()), Some(42));
        assert_eq!(read_pgid(6, dir.path()), None);
    }
}
