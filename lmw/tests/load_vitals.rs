//! The load vitals sampler (`engine::load::vitals`), the cases of
//! `tests/unit/runtime/load_progress/test_vitals.py`: a fake /proc tree, stubbed
//! compute-apps answers and fake docker stats.

use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use serde_json::{json, Value};

use lmw::engine::load::runner::{BoxFuture, Clock, SystemClock, VitalsSource, VitalsTarget};
use lmw::engine::load::vitals::{
    sample, ComputeApps, DockerStats, HostVitals, SmiComputeApps, CLK_TCK_FALLBACK,
};
use lmw::gpu::run::{FakeAnswer, FakeRunner};
use lmw::gpu::smi::NVIDIA_SMI_APPS_CMD;
use lmw::gpu::types::GpuComputeApp;

// ---------------------------------------------------------------------------
// Fake /proc
// ---------------------------------------------------------------------------

/// `/proc/<pid>/stat` with `pgrp`, `utime` and `stime` (fields 2, 11 and 12 after `)`).
fn write_stat(root: &Path, pid: i64, pgrp: i64, utime: i64, stime: i64) {
    let d = root.join(pid.to_string());
    std::fs::create_dir_all(&d).unwrap();
    let mut fields = vec!["S".to_string(), "1".into(), pgrp.to_string(), "1".into()];
    fields.extend(std::iter::repeat_n("0".to_string(), 7));
    fields.push(utime.to_string());
    fields.push(stime.to_string());
    std::fs::write(
        d.join("stat"),
        format!("{pid} (vllm (x) y) {}\n", fields.join(" ")),
    )
    .unwrap();
}

fn write_io(root: &Path, pid: i64, rchar: i64) {
    let d = root.join(pid.to_string());
    std::fs::create_dir_all(&d).unwrap();
    std::fs::write(
        d.join("io"),
        format!(
            "rchar: {rchar}\nwchar: 0\nsyscr: 0\nsyscw: 0\nread_bytes: 0\nwrite_bytes: 0\n\
             cancelled_write_bytes: 0\n"
        ),
    )
    .unwrap();
}

#[allow(clippy::too_many_arguments)]
fn engine_tree(
    root: &Path,
    engine: i64,
    workers: &[i64],
    utime: i64,
    stime: i64,
    rchar: i64,
    foreign: &[(i64, i64)],
) {
    write_stat(root, engine, engine, utime, stime);
    write_io(root, engine, rchar);
    for w in workers {
        write_stat(root, *w, engine, utime, stime);
        write_io(root, *w, rchar);
    }
    for (pid, pgrp) in foreign {
        write_stat(root, *pid, *pgrp, 9999, 9999);
        write_io(root, *pid, 999_999_999);
    }
}

// ---------------------------------------------------------------------------
// Stubs
// ---------------------------------------------------------------------------

struct Apps(Vec<GpuComputeApp>);

impl ComputeApps for Apps {
    fn compute_apps(&self) -> BoxFuture<'_, Vec<GpuComputeApp>> {
        let apps = self.0.clone();
        Box::pin(async move { apps })
    }
}

struct SlowApps;

impl ComputeApps for SlowApps {
    fn compute_apps(&self) -> BoxFuture<'_, Vec<GpuComputeApp>> {
        Box::pin(async {
            tokio::time::sleep(Duration::from_secs(10)).await;
            Vec::new()
        })
    }
}

struct Stats(Option<Value>);

impl DockerStats for Stats {
    fn stats<'a>(&'a self, _run_id: &'a str) -> BoxFuture<'a, Option<Value>> {
        let v = self.0.clone();
        Box::pin(async move { v })
    }
}

struct SlowStats;

impl DockerStats for SlowStats {
    fn stats<'a>(&'a self, _run_id: &'a str) -> BoxFuture<'a, Option<Value>> {
        Box::pin(async {
            tokio::time::sleep(Duration::from_secs(10)).await;
            None
        })
    }
}

fn app(pid: i64, mib: i64) -> GpuComputeApp {
    GpuComputeApp {
        pid,
        gpu_uuid: "GPU-0".into(),
        process_name: "vllm".into(),
        memory_mib: mib,
    }
}

fn local(pid: Option<u32>) -> VitalsTarget {
    VitalsTarget {
        model_id: "m".into(),
        run_id: "r".into(),
        pid,
        docker: false,
        gpu_indices: vec![],
    }
}

fn docker() -> VitalsTarget {
    VitalsTarget {
        docker: true,
        ..local(None)
    }
}

fn docker_stats(cpu_ns: i64, read_bytes: i64) -> Value {
    json!({
        "cpu_stats": {"cpu_usage": {"total_usage": cpu_ns}, "system_cpu_usage": 0, "online_cpus": 1},
        "blkio_stats": {"io_service_bytes_recursive": [
            {"op": "Read", "value": read_bytes},
            {"op": "Write", "value": 0},
            {"op": "Total", "value": read_bytes},
        ]},
    })
}

const CLK: f64 = CLK_TCK_FALLBACK as f64;

fn approx(a: Option<f64>, b: f64) {
    let a = a.expect("a value");
    assert!((a - b).abs() < 1e-9, "{a} != {b}");
}

// ---------------------------------------------------------------------------
// Local runs
// ---------------------------------------------------------------------------

#[tokio::test]
async fn sums_cpu_and_rchar_over_tree() {
    let dir = tempfile::tempdir().unwrap();
    engine_tree(
        dir.path(),
        1000,
        &[1001, 1002, 1003],
        200,
        100,
        1_000_000,
        &[],
    );
    let s = sample(
        &local(Some(1000)),
        dir.path(),
        CLK_TCK_FALLBACK,
        &Apps(vec![]),
        &Stats(None),
        &SystemClock,
    )
    .await;
    approx(s.cpu_seconds, 4.0 * 300.0 / CLK);
    assert_eq!(s.read_bytes, Some(4_000_000));
    assert_eq!(s.gpu_mem_mib, None);
    assert!(s.at >= 0.0);
}

#[tokio::test]
async fn pgrp_members_only() {
    let dir = tempfile::tempdir().unwrap();
    engine_tree(dir.path(), 2000, &[2001], 100, 0, 500, &[(9999, 8888)]);
    let s = sample(
        &local(Some(2000)),
        dir.path(),
        CLK_TCK_FALLBACK,
        &Apps(vec![]),
        &Stats(None),
        &SystemClock,
    )
    .await;
    approx(s.cpu_seconds, 2.0);
    assert_eq!(s.read_bytes, Some(1_000));
}

#[tokio::test]
async fn gpu_mem_sums_tree_pids_only() {
    let dir = tempfile::tempdir().unwrap();
    engine_tree(dir.path(), 3000, &[3001, 3002], 0, 0, 0, &[]);
    let apps = Apps(vec![app(3000, 1024), app(3001, 2048), app(5555, 8192)]);
    let s = sample(
        &local(Some(3000)),
        dir.path(),
        CLK_TCK_FALLBACK,
        &apps,
        &Stats(None),
        &SystemClock,
    )
    .await;
    assert_eq!(s.gpu_mem_mib, Some(1024 + 2048));
}

#[tokio::test]
async fn unattributable_gpu_pids_give_none() {
    let dir = tempfile::tempdir().unwrap();
    engine_tree(dir.path(), 4000, &[], 0, 0, 0, &[]);
    let apps = Apps(vec![app(99999, 4096), app(99998, 2048)]);
    let s = sample(
        &local(Some(4000)),
        dir.path(),
        CLK_TCK_FALLBACK,
        &apps,
        &Stats(None),
        &SystemClock,
    )
    .await;
    assert_eq!(s.gpu_mem_mib, None);
}

#[tokio::test]
async fn nvidia_smi_failure_gives_none_gpu() {
    let dir = tempfile::tempdir().unwrap();
    engine_tree(dir.path(), 5000, &[5001], 10, 0, 42, &[]);
    let s = sample(
        &local(Some(5000)),
        dir.path(),
        CLK_TCK_FALLBACK,
        &Apps(vec![]),
        &Stats(None),
        &SystemClock,
    )
    .await;
    assert_eq!(s.gpu_mem_mib, None);
}

#[tokio::test]
async fn hanging_compute_apps_times_out_to_none() {
    let dir = tempfile::tempdir().unwrap();
    engine_tree(dir.path(), 6000, &[6001], 10, 5, 100, &[]);
    let t0 = Instant::now();
    let s = sample(
        &local(Some(6000)),
        dir.path(),
        CLK_TCK_FALLBACK,
        &SlowApps,
        &Stats(None),
        &SystemClock,
    )
    .await;
    let elapsed = t0.elapsed();
    assert!(elapsed < Duration::from_secs(4), "{elapsed:?}");
    assert!(elapsed >= Duration::from_millis(2900), "{elapsed:?}");
    assert_eq!(s.gpu_mem_mib, None);
    assert!(s.cpu_seconds.is_some());
    assert!(s.read_bytes.is_some());
}

#[tokio::test]
async fn vanished_pid_gives_none_not_raise() {
    let dir = tempfile::tempdir().unwrap();
    let s = sample(
        &local(Some(7777)),
        dir.path(),
        CLK_TCK_FALLBACK,
        &Apps(vec![app(7777, 10)]),
        &Stats(None),
        &SystemClock,
    )
    .await;
    assert_eq!(s.cpu_seconds, None);
    assert_eq!(s.read_bytes, None);
    // The leader itself is always in its own group (Python's `{pid}`): an app on that
    // pid is attributed even when /proc has no entry.
    assert_eq!(s.gpu_mem_mib, Some(10));
    let s = sample(
        &local(Some(7777)),
        dir.path(),
        CLK_TCK_FALLBACK,
        &Apps(vec![]),
        &Stats(None),
        &SystemClock,
    )
    .await;
    assert_eq!(s.gpu_mem_mib, None);
}

#[tokio::test]
async fn no_pid_gives_none_fields() {
    let dir = tempfile::tempdir().unwrap();
    let s = sample(
        &local(None),
        dir.path(),
        CLK_TCK_FALLBACK,
        &Apps(vec![app(1, 10)]),
        &Stats(Some(docker_stats(1, 1))),
        &SystemClock,
    )
    .await;
    assert_eq!(
        (s.cpu_seconds, s.read_bytes, s.gpu_mem_mib),
        (None, None, None)
    );
}

#[tokio::test]
async fn unreadable_stat_fields_are_skipped() {
    // A short stat or a non-numeric rchar contributes nothing; the rest still sums.
    let dir = tempfile::tempdir().unwrap();
    engine_tree(dir.path(), 8000, &[8001], 50, 50, 10, &[]);
    std::fs::write(dir.path().join("8001/stat"), "8001 (w) S 1 8000\n").unwrap();
    std::fs::write(dir.path().join("8001/io"), "rchar: lots\n").unwrap();
    let s = sample(
        &local(Some(8000)),
        dir.path(),
        CLK_TCK_FALLBACK,
        &Apps(vec![]),
        &Stats(None),
        &SystemClock,
    )
    .await;
    // 8001's short stat has its pgrp, so it is a member; it adds no ticks nor rchar.
    approx(s.cpu_seconds, 1.0);
    assert_eq!(s.read_bytes, Some(10));
}

// ---------------------------------------------------------------------------
// Docker runs
// ---------------------------------------------------------------------------

#[tokio::test]
async fn docker_uses_cpu_and_blkio_from_stats() {
    let dir = tempfile::tempdir().unwrap();
    let s = sample(
        &docker(),
        dir.path(),
        CLK_TCK_FALLBACK,
        &Apps(vec![]),
        &Stats(Some(docker_stats(2_500_000_000, 8_000_000))),
        &SystemClock,
    )
    .await;
    approx(s.cpu_seconds, 2.5);
    assert_eq!(s.read_bytes, Some(8_000_000));
    assert_eq!(s.gpu_mem_mib, None);
}

#[tokio::test]
async fn docker_driver_gpu_mem_is_none_by_design() {
    let dir = tempfile::tempdir().unwrap();
    engine_tree(dir.path(), 1234, &[5678], 0, 0, 0, &[]);
    // Even with a visible pid and attributable apps, a docker run never attributes.
    let target = VitalsTarget {
        pid: Some(1234),
        ..docker()
    };
    let s = sample(
        &target,
        dir.path(),
        CLK_TCK_FALLBACK,
        &Apps(vec![app(1234, 4096), app(5678, 2048)]),
        &Stats(Some(docker_stats(1_000_000_000, 4_000_000))),
        &SystemClock,
    )
    .await;
    assert_eq!(s.gpu_mem_mib, None);
    approx(s.cpu_seconds, 1.0);
    assert_eq!(s.read_bytes, Some(4_000_000));
}

#[tokio::test]
async fn docker_stats_none_gives_none_fields() {
    let dir = tempfile::tempdir().unwrap();
    let s = sample(
        &docker(),
        dir.path(),
        CLK_TCK_FALLBACK,
        &Apps(vec![]),
        &Stats(None),
        &SystemClock,
    )
    .await;
    assert_eq!(
        (s.cpu_seconds, s.read_bytes, s.gpu_mem_mib),
        (None, None, None)
    );
}

#[tokio::test]
async fn docker_stats_timeout_gives_none() {
    let dir = tempfile::tempdir().unwrap();
    let t0 = Instant::now();
    let s = sample(
        &docker(),
        dir.path(),
        CLK_TCK_FALLBACK,
        &Apps(vec![]),
        &SlowStats,
        &SystemClock,
    )
    .await;
    assert!(t0.elapsed() < Duration::from_secs(4));
    assert_eq!((s.cpu_seconds, s.read_bytes), (None, None));
}

#[tokio::test]
async fn docker_stats_partial_shapes() {
    let dir = tempfile::tempdir().unwrap();
    let run = |v: Value| {
        let dir = dir.path().to_path_buf();
        async move {
            let s = sample(
                &docker(),
                &dir,
                CLK_TCK_FALLBACK,
                &Apps(vec![]),
                &Stats(Some(v)),
                &SystemClock,
            )
            .await;
            (s.cpu_seconds, s.read_bytes)
        }
    };
    // No cpu_stats: cpu None, reads still summed; no blkio: reads None.
    assert_eq!(
        run(json!({"blkio_stats": {"io_service_bytes_recursive": [{"op": "Read", "value": 5}, {"op": "Read", "value": 6}]}})).await,
        (None, Some(11))
    );
    assert_eq!(
        run(json!({"cpu_stats": {"cpu_usage": {"total_usage": 3_000_000_000_i64}}})).await,
        (Some(3.0), None)
    );
    // A null list (no block devices) is 0 bytes; a Read without value counts 0; non-dict
    // entries are skipped.
    assert_eq!(
        run(json!({"blkio_stats": {"io_service_bytes_recursive": null}})).await,
        (None, Some(0))
    );
    assert_eq!(
        run(json!({"blkio_stats": {"io_service_bytes_recursive": [{"op": "Read"}, 7, {"op": "Read", "value": 2}]}})).await,
        (None, Some(2))
    );
    // A non-numeric value fails the whole read sum (Python's ValueError).
    assert_eq!(
        run(json!({"blkio_stats": {"io_service_bytes_recursive": [{"op": "Read", "value": "x"}]}}))
            .await,
        (None, None)
    );
}

// ---------------------------------------------------------------------------
// Compute apps through the nvidia-smi runner
// ---------------------------------------------------------------------------

#[tokio::test]
async fn default_compute_apps_absent_nvidia_smi_returns_empty() {
    let apps = SmiComputeApps::new(FakeRunner::new([]));
    assert!(apps.compute_apps().await.is_empty());
}

#[tokio::test]
async fn default_compute_apps_parses_csv() {
    let csv = "1234, GPU-0, python, 1024\n5678, GPU-1, python, 2048\n";
    let runner = FakeRunner::new([(
        NVIDIA_SMI_APPS_CMD.join(" "),
        FakeAnswer::Exit {
            code: 0,
            stdout: csv.into(),
            stderr: String::new(),
        },
    )]);
    let apps = SmiComputeApps::new(runner).compute_apps().await;
    assert_eq!(apps.len(), 2);
    assert_eq!((apps[0].pid, apps[0].memory_mib), (1234, 1024));
    assert_eq!((apps[1].pid, apps[1].memory_mib), (5678, 2048));
}

#[tokio::test]
async fn compute_apps_failure_or_timeout_is_empty() {
    let fail = FakeRunner::new([(
        NVIDIA_SMI_APPS_CMD.join(" "),
        FakeAnswer::Exit {
            code: 9,
            stdout: "1234, GPU-0, python, 1024\n".into(),
            stderr: String::new(),
        },
    )]);
    assert!(SmiComputeApps::new(fail).compute_apps().await.is_empty());
    let timeout = FakeRunner::new([(NVIDIA_SMI_APPS_CMD.join(" "), FakeAnswer::Timeout)]);
    assert!(SmiComputeApps::new(timeout).compute_apps().await.is_empty());
}

// ---------------------------------------------------------------------------
// The VitalsSource the runner uses
// ---------------------------------------------------------------------------

#[tokio::test]
async fn host_vitals_is_a_vitals_source() {
    let dir = tempfile::tempdir().unwrap();
    engine_tree(dir.path(), 1000, &[1001], 100, 100, 7, &[]);
    let source = HostVitals::new(
        dir.path().to_path_buf(),
        CLK_TCK_FALLBACK,
        Arc::new(Apps(vec![app(1001, 64)])),
        Arc::new(Stats(None)),
    );
    let clock = SystemClock;
    let before = clock.now();
    let s = source
        .sample(&local(Some(1000)), &clock)
        .await
        .expect("a sample");
    assert!(s.at >= before);
    approx(s.cpu_seconds, 4.0);
    assert_eq!(s.read_bytes, Some(14));
    assert_eq!(s.gpu_mem_mib, Some(64));
}
