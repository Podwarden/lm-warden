//! Whether the warden can currently read its GPUs (`gpu._gpu_probe_health`, #255).
//!
//! Only the primary probes record here (the per-card queries, and an NVML answer); the
//! optional ones legitimately fail on some drivers and must not turn a healthy box into a
//! failing one.

use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

use super::log;
use super::types::{GpuProbeHealth, GpuProbeState};

#[derive(Default)]
pub struct HealthTracker {
    inner: Mutex<GpuProbeHealth>,
}

fn now_epoch() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

impl HealthTracker {
    /// The last-known state; reads memory only, never runs a probe.
    pub fn get(&self) -> GpuProbeHealth {
        self.inner.lock().unwrap_or_else(|p| p.into_inner()).clone()
    }

    /// `_record_primary_probe`: update the tracker, logging only when the state or its
    /// message changes (a line per probe is how 'nvidia-smi exit 255:' reached ~1,300
    /// lines an hour).
    pub fn record_primary(&self, state: GpuProbeState, error: Option<String>) {
        let mut h = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        let now = now_epoch();
        h.checked_at = Some(now);
        if state == h.state && error == h.error {
            return;
        }
        let previous = h.state;
        h.state = state;
        h.error = error.clone();
        h.since = Some(now);
        drop(h);
        let error = error.as_deref().unwrap_or("None");
        match state {
            GpuProbeState::Failing => log::warning(format!("GPU telemetry unavailable: {error}")),
            // Python logged this at info, which its unconfigured logging never printed.
            // It is one of the operator lines lmw keeps (once per change of state, so a
            // CPU-only host says why it shows no GPU), so it is printed, at warning.
            GpuProbeState::Absent => {
                log::warning(format!("GPU telemetry absent: {error} (CPU-only host?)"))
            }
            GpuProbeState::Ok
                if matches!(previous, GpuProbeState::Failing | GpuProbeState::Absent) =>
            {
                log::warning("GPU telemetry restored: the GPU probe is answering again".to_string())
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::log::{capture, Level};

    #[test]
    fn logs_only_on_change_and_keeps_since() {
        let t = HealthTracker::default();
        capture::take();
        assert_eq!(t.get().state, GpuProbeState::Unknown);

        t.record_primary(GpuProbeState::Ok, None);
        let first = t.get();
        assert_eq!(first.state, GpuProbeState::Ok);
        assert!(first.since.is_some() && first.checked_at.is_some());
        // unknown -> ok is not a recovery.
        assert_eq!(capture::take(), vec![]);

        let failing = Some("nvidia-smi exit 255: Failed to initialize NVML".to_string());
        t.record_primary(GpuProbeState::Failing, failing.clone());
        let since = t.get().since;
        t.record_primary(GpuProbeState::Failing, failing.clone());
        assert_eq!(t.get().since, since);
        assert_eq!(
            capture::take(),
            vec![(
                Level::Warning,
                "GPU telemetry unavailable: nvidia-smi exit 255: Failed to initialize NVML"
                    .to_string()
            )]
        );

        t.record_primary(GpuProbeState::Ok, None);
        t.record_primary(GpuProbeState::Absent, Some("nvidia-smi not found".into()));
        assert_eq!(
            capture::take(),
            vec![
                (
                    Level::Warning,
                    "GPU telemetry restored: the GPU probe is answering again".to_string()
                ),
                (
                    Level::Warning,
                    "GPU telemetry absent: nvidia-smi not found (CPU-only host?)".to_string()
                ),
            ]
        );
    }
}
