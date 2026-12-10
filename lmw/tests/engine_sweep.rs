//! The engine-log sweep on `lmw`'s own tick (`engine::sweep`): the live local runs' logs
//! only, the settings read as `app/config.py` reads them, and the loop ending with the
//! engine table.

use std::collections::BTreeMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use lmw::engine::docker::fake::FakeDaemon;
use lmw::engine::docker::run::DockerSpawn;
use lmw::engine::log::log_path;
use lmw::engine::sweep::{
    run_sweeps, sweep_tick, SweepConfig, DEFAULT_INTERVAL, DEFAULT_MAX_BYTES,
};
use lmw::engine::table::{DockerSettings, EngineTable, SpawnRequest, WaitOutcome};
use serde_json::{json, Value};

fn sh(dir: &Path, model_id: &str, script: &str) -> SpawnRequest {
    SpawnRequest {
        model_id: model_id.to_string(),
        argv: vec!["sh".into(), "-c".into(), script.into()],
        env: BTreeMap::from([("PATH".to_string(), "/bin:/usr/bin".to_string())]),
        log_dir: dir.to_path_buf(),
        log_max_bytes: 0,
    }
}

fn grow(path: &Path, bytes: usize) {
    let mut f = std::fs::OpenOptions::new().append(true).open(path).unwrap();
    f.write_all(&vec![b'x'; bytes]).unwrap();
}

fn size(path: &Path) -> u64 {
    std::fs::metadata(path).unwrap().len()
}

fn cfg(log_dir: &Path, max_bytes: i64, interval: Duration) -> SweepConfig {
    SweepConfig {
        interval,
        log_dir: log_dir.to_path_buf(),
        max_bytes,
    }
}

#[tokio::test]
async fn sweep_tick_live_models_only() {
    let dir = tempfile::tempdir().unwrap();
    let table = EngineTable::new();
    let live = table
        .spawn(sh(dir.path(), "live", "exec sleep 600"))
        .await
        .unwrap();
    let gone = table.spawn(sh(dir.path(), "gone", "exit 0")).await.unwrap();
    assert_eq!(
        table.wait(&gone.run_id, Duration::from_secs(10)).await,
        Some(WaitOutcome::Exited(0))
    );
    let (live_log, gone_log) = (log_path(dir.path(), "live"), log_path(dir.path(), "gone"));
    grow(&live_log, 4096);
    grow(&gone_log, 4096);
    let gone_before = size(&gone_log);

    let rotated = sweep_tick(&table, &cfg(dir.path(), 1024, DEFAULT_INTERVAL)).await;

    assert_eq!(rotated, 1, "only the live run's log");
    assert!(size(&live_log) < 4096, "the live log was copy-truncated");
    assert_eq!(
        size(&gone_log),
        gone_before,
        "a stopped model's log is never rotated"
    );
    // A cap of 0 is "no limit": nothing rotates.
    grow(&live_log, 4096);
    assert_eq!(
        sweep_tick(&table, &cfg(dir.path(), 0, DEFAULT_INTERVAL)).await,
        0
    );
    table.terminate_all(Duration::from_secs(1)).await;
    assert!(!table.is_running(&live.run_id));
}

/// A docker run's log is its pump's (truncated per spawn, never rotated): the sweep leaves
/// it alone even when it is over the cap, and still sweeps a live local run's.
#[tokio::test]
async fn sweep_tick_skips_docker_runs() {
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("../tests/fixtures/docker_driver");
    let read = |rel: &str| -> Value {
        serde_json::from_slice(&std::fs::read(fixtures.join(rel)).unwrap()).unwrap()
    };
    let case = read("cases/spawn_basic_vllm.json");
    let requests = read("expected/spawn_basic_vllm.json")["requests"]
        .as_array()
        .unwrap()
        .clone();
    let fake = FakeDaemon::replay(requests).await;
    let dir = tempfile::tempdir().unwrap();
    let table = EngineTable::with_docker(DockerSettings {
        host: Some(format!("unix://{}", fake.socket().display())),
        timeout: Duration::from_secs(5),
        config_paths: vec![],
        env: lmw::engine::load::proxy::EnvSource::fixed(&[]),
        helper_path: None,
    });
    let spec = &case["spec"];
    let docker: DockerSpawn = serde_json::from_value(json!({
        "driver": "docker",
        "model_id": spec["model_id"],
        "argv": spec["argv"],
        "env": spec["env"],
        "port": spec["port"],
        "image": "vllm/vllm-openai:v0.20.0",
        "gpu_indices": spec["gpu_indices"],
        "backend": spec["backend"],
        "log_dir": dir.path(),
        "shm_size": "16g",
        "ipc_mode": "host",
        "network": "vllm-warden_default",
    }))
    .unwrap();
    let model = spec["model_id"].as_str().unwrap().to_string();
    table.spawn_docker(docker).await.unwrap();
    table
        .spawn(sh(dir.path(), "local", "exec sleep 600"))
        .await
        .unwrap();
    // The replayed stream has ended; make both logs big.
    tokio::time::sleep(Duration::from_millis(300)).await;
    let (docker_log, local_log) = (log_path(dir.path(), &model), log_path(dir.path(), "local"));
    grow(&docker_log, 4096);
    grow(&local_log, 4096);
    let docker_before = size(&docker_log);

    let rotated = sweep_tick(&table, &cfg(dir.path(), 1024, DEFAULT_INTERVAL)).await;

    assert_eq!(rotated, 1, "only the local run's log");
    assert!(size(&local_log) < 4096, "the local log was copy-truncated");
    assert_eq!(
        size(&docker_log),
        docker_before,
        "a docker log is not swept"
    );
    assert!(!dir.path().join(format!("{model}.log.1")).exists());
    table.terminate_all(Duration::from_secs(1)).await;
}

#[test]
fn sweep_tick_interval_from_env() {
    let data = PathBuf::from("/srv/vw");
    let read = |pairs: &[(&str, &str)]| {
        let env: BTreeMap<String, String> = pairs
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect();
        SweepConfig::from_env(|k| env.get(k).cloned(), &data)
    };
    // Defaults: 30 s, 32 MiB, <data_dir>/logs.
    let c = read(&[]);
    assert_eq!(c.interval, Duration::from_secs(30));
    assert_eq!(DEFAULT_INTERVAL, Duration::from_secs(30));
    assert_eq!(c.max_bytes, 32 * 1024 * 1024);
    assert_eq!(DEFAULT_MAX_BYTES, 32 * 1024 * 1024);
    assert_eq!(c.log_dir, PathBuf::from("/srv/vw/logs"));
    // Blank is unset (compose forwards "${NAME:-}").
    let c = read(&[
        ("VW_WATCHDOG_INTERVAL_S", "  "),
        ("VW_ENGINE_LOG_MAX_BYTES", ""),
    ]);
    assert_eq!(c.interval, Duration::from_secs(30));
    assert_eq!(c.max_bytes, 32 * 1024 * 1024);
    // Python's float() and int(): whitespace, a fraction, an exponent, a sign.
    let c = read(&[
        ("VW_WATCHDOG_INTERVAL_S", " 5 "),
        ("VW_ENGINE_LOG_MAX_BYTES", " +4096 "),
    ]);
    assert_eq!(c.interval, Duration::from_secs(5));
    assert_eq!(c.max_bytes, 4096);
    let c = read(&[
        ("VW_WATCHDOG_INTERVAL_S", "0.5"),
        ("VW_ENGINE_LOG_MAX_BYTES", "0"),
    ]);
    // Below the 1 s floor: 1 s, so a tiny interval cannot busy-spin.
    assert_eq!(c.interval, Duration::from_secs(1));
    assert_eq!(c.max_bytes, 0);
    let c = read(&[("VW_WATCHDOG_INTERVAL_S", "1e1")]);
    assert_eq!(c.interval, Duration::from_secs(10));
    // Where Python would refuse to start, or would spin: the default.
    for tiny in ["0.001", "1e-300"] {
        let c = read(&[("VW_WATCHDOG_INTERVAL_S", tiny)]);
        assert_eq!(c.interval, Duration::from_secs(1), "{tiny}");
    }
    let c = read(&[("VW_WATCHDOG_INTERVAL_S", "1")]);
    assert_eq!(c.interval, Duration::from_secs(1));
    // 1e30 is a float Python accepts but no Duration holds: the default, no panic.
    for bad in ["abc", "0", "-3", "nan", "inf", "1e30"] {
        let c = read(&[("VW_WATCHDOG_INTERVAL_S", bad)]);
        assert_eq!(c.interval, Duration::from_secs(30), "{bad}");
    }
    let c = read(&[("VW_ENGINE_LOG_MAX_BYTES", "1.5")]);
    assert_eq!(c.max_bytes, 32 * 1024 * 1024);
}

#[tokio::test]
async fn sweep_stops_at_shutdown() {
    let dir = tempfile::tempdir().unwrap();
    let table = EngineTable::new();
    let s = table
        .spawn(sh(dir.path(), "m", "exec sleep 600"))
        .await
        .unwrap();
    let log = log_path(dir.path(), "m");
    let task = tokio::spawn(run_sweeps(
        table.clone(),
        cfg(dir.path(), 1024, Duration::from_millis(20)),
    ));
    // It ticks: a log grown past the cap is rotated without anyone asking.
    grow(&log, 4096);
    let deadline = Instant::now() + Duration::from_secs(10);
    while size(&log) >= 4096 {
        assert!(Instant::now() < deadline, "the tick never rotated the log");
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    // lmw's exit closes the table: the loop ends, even in the middle of a long interval.
    assert!(!task.is_finished());
    table.terminate_all(Duration::from_secs(1)).await;
    tokio::time::timeout(Duration::from_secs(2), task)
        .await
        .expect("the sweep loop ended with the table")
        .unwrap();
    assert!(!table.is_running(&s.run_id));

    // Closed in the middle of a long interval: it does not wait the interval out.
    let other = EngineTable::new();
    let mid = tokio::spawn(run_sweeps(
        other.clone(),
        cfg(dir.path(), 1, Duration::from_secs(3600)),
    ));
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert!(!mid.is_finished());
    other.close();
    tokio::time::timeout(Duration::from_secs(2), mid)
        .await
        .expect("the sweep loop ended mid-interval")
        .unwrap();

    // Already closed before it starts: it returns at once, sweeping nothing.
    let long = tokio::spawn(run_sweeps(
        table.clone(),
        cfg(dir.path(), 1, Duration::from_secs(3600)),
    ));
    tokio::time::timeout(Duration::from_secs(2), long)
        .await
        .expect("a closed table's sweep loop returns at once")
        .unwrap();
}
