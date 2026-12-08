//! The engine-log sweep on `lmw`'s own tick (`_sweep_engine_logs` in
//! `app/runtime/watchdog.py`, #216).
//!
//! A long-lived engine appends to its log through the same `O_APPEND` fd for weeks, so the
//! spawn-time rotation never sees it; every interval the logs of the engines running now
//! that have grown past the cap are copy-truncated ([`super::log::sweep`], MR2's
//! `sweep-logs` work). Only live local runs: a stopped model's log has no writer and must
//! keep its tail for the Live Logs backlog, and a docker run's log is its pump's. It runs
//! whether or not the watchdog's probing is enabled, as in Python: housekeeping, not health.
//!
//! The settings are read once at `lmw`'s start, as `app/config.py` reads them:
//! `VW_WATCHDOG_INTERVAL_S` (float, default 30; the KV override of the watchdog interval
//! applies to probing only), `VW_ENGINE_LOG_MAX_BYTES` (int, default 32 MiB, `<= 0` = no
//! limit) and the logs directory `<VW_DATA_DIR>/logs`. Blank is unset. A value Python would
//! refuse to start with (not a number), and an interval that is not a positive number a
//! `Duration` holds (0, negative, NaN, inf, 1e30), is the default, with a warning; an
//! interval under 1 s is 1 s, with a warning (Python would spin).

use std::path::{Path, PathBuf};
use std::time::Duration;

use super::log::sweep;
use super::say;
use super::table::EngineTable;
use crate::gpu::smi::{py_float, py_int};

/// `VW_WATCHDOG_INTERVAL_S`'s default.
pub const DEFAULT_INTERVAL: Duration = Duration::from_secs(30);
/// The shortest interval the tick takes (a tiny one would busy-spin).
pub const MIN_INTERVAL: Duration = Duration::from_secs(1);
/// `VW_ENGINE_LOG_MAX_BYTES`'s default.
pub const DEFAULT_MAX_BYTES: i64 = 32 * 1024 * 1024;

/// What the tick needs.
#[derive(Debug, Clone, PartialEq)]
pub struct SweepConfig {
    pub interval: Duration,
    pub log_dir: PathBuf,
    pub max_bytes: i64,
}

impl SweepConfig {
    /// Reads the two variables through `get` (blank is unset); the logs are under
    /// `data_dir` (`Settings.logs_dir`).
    pub fn from_env(get: impl Fn(&str) -> Option<String>, data_dir: &Path) -> SweepConfig {
        let get = |name: &str| get(name).filter(|v| !v.trim().is_empty());
        let interval = match get("VW_WATCHDOG_INTERVAL_S") {
            None => DEFAULT_INTERVAL,
            Some(raw) => {
                // `try_`: a finite float too big for a Duration (1e30) must not panic.
                let parsed = py_float(&raw)
                    .filter(|s| *s > 0.0)
                    .and_then(|s| Duration::try_from_secs_f64(s).ok());
                match parsed {
                    Some(d) if d < MIN_INTERVAL => {
                        say(format!(
                            "VW_WATCHDOG_INTERVAL_S={raw:?} is below {} s; \
                             sweeping engine logs every {} s",
                            MIN_INTERVAL.as_secs(),
                            MIN_INTERVAL.as_secs()
                        ));
                        MIN_INTERVAL
                    }
                    Some(d) => d,
                    None => {
                        say(format!(
                            "VW_WATCHDOG_INTERVAL_S={raw:?} is not a positive number of seconds; \
                             sweeping engine logs every {} s",
                            DEFAULT_INTERVAL.as_secs()
                        ));
                        DEFAULT_INTERVAL
                    }
                }
            }
        };
        let max_bytes = match get("VW_ENGINE_LOG_MAX_BYTES") {
            None => DEFAULT_MAX_BYTES,
            Some(raw) => py_int(&raw).unwrap_or_else(|| {
                say(format!(
                    "VW_ENGINE_LOG_MAX_BYTES={raw:?} is not a whole number; \
                     the engine-log sweep uses {DEFAULT_MAX_BYTES}"
                ));
                DEFAULT_MAX_BYTES
            }),
        };
        SweepConfig {
            interval,
            log_dir: data_dir.join("logs"),
            max_bytes,
        }
    }
}

/// One sweep: the over-cap logs of the live local runs, copy-truncated off the async
/// workers; the number rotated. A failure is logged and is 0 (the next tick retries).
pub async fn sweep_tick(table: &EngineTable, cfg: &SweepConfig) -> usize {
    let ids = table.live_local_model_ids();
    if ids.is_empty() {
        return 0;
    }
    let (dir, cap) = (cfg.log_dir.clone(), cfg.max_bytes);
    match tokio::task::spawn_blocking(move || sweep(&dir, cap, &ids)).await {
        Ok(n) => n,
        Err(_) => {
            say("watchdog: engine log sweep failed; continuing".to_string());
            0
        }
    }
}

/// Sweeps at once and then every `cfg.interval` (Python's loop: sweep, then sleep), until
/// the table closes (`lmw` is exiting), also in the middle of an interval.
pub async fn run_sweeps(table: EngineTable, cfg: SweepConfig) {
    loop {
        if table.is_closed() {
            return;
        }
        sweep_tick(&table, &cfg).await;
        tokio::select! {
            _ = table.closed() => return,
            _ = tokio::time::sleep(cfg.interval) => {}
        }
    }
}
