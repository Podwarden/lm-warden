//! The NVML reading, and the gate in front of it (`app/system/gpu_nvml.py`'s `_NvmlProbe`).
//!
//! NVML runs in-process, so a wedged driver cannot be killed the way a hung nvidia-smi
//! child is. The same two rules as in Python contain that:
//!
//! * each call runs on its own thread, which is never joined (a call stuck in the driver
//!   cannot hold up the exit), and the caller stops waiting after 5 s;
//! * while a call that timed out is still running, no new one starts: every probe returns
//!   `None` at once and the caller uses nvidia-smi, whose timeout and kill then report the
//!   driver as failing.
//!
//! Concurrent callers share the one call in flight instead of each starting a thread.

use std::sync::{Arc, Mutex};
use std::time::Duration;

use tokio::sync::watch;

use super::log;
use crate::config::{py_repr, ProbeMode};

pub use lmw_gpu::model::{App, Gpu, Nvlink, NvlinkState, Snapshot, Throttle, Topology};
pub use lmw_gpu::session::ProbeFailure;

/// `PROBE_TIMEOUT_S`.
pub const PROBE_TIMEOUT: Duration = Duration::from_secs(5);

/// One blocking NVML reading of every GPU.
pub trait NvmlSource: Send + Sync + 'static {
    fn snapshot(&self) -> Result<Snapshot, ProbeFailure>;
}

/// The real NVML session (`lmw_gpu`) on Linux; elsewhere NVML is always unavailable and
/// the probe uses nvidia-smi.
#[derive(Default)]
pub struct SystemNvml {
    #[cfg(target_os = "linux")]
    session: lmw_gpu::session::NvmlSession,
}

impl NvmlSource for SystemNvml {
    #[cfg(target_os = "linux")]
    fn snapshot(&self) -> Result<Snapshot, ProbeFailure> {
        self.session.snapshot()
    }

    #[cfg(not(target_os = "linux"))]
    fn snapshot(&self) -> Result<Snapshot, ProbeFailure> {
        Err(ProbeFailure::Unavailable(
            "NVML is not available on this platform".into(),
        ))
    }
}

/// Test double: the `nvml` entry of a golden-vector case, read the way `generate.py`'s fake
/// extension reads it (`null` = not installed, `{"error": ..., "message": ...}` = a
/// failure, else the snapshot dict). Only with the `test-support` feature.
#[cfg(feature = "test-support")]
pub struct FakeNvml(Result<Snapshot, ProbeFailure>);

#[cfg(feature = "test-support")]
impl FakeNvml {
    pub fn from_case(case: &serde_json::Value) -> FakeNvml {
        let nvml = case.get("nvml").cloned().unwrap_or(serde_json::Value::Null);
        if nvml.is_null() {
            return FakeNvml(Err(ProbeFailure::Unavailable(
                "lmw_gpu is not installed".into(),
            )));
        }
        if let Some(kind) = nvml.get("error").and_then(|e| e.as_str()) {
            let message = nvml
                .get("message")
                .and_then(|m| m.as_str())
                .unwrap_or_default()
                .to_string();
            return FakeNvml(Err(if kind == "unavailable" {
                ProbeFailure::Unavailable(message)
            } else {
                ProbeFailure::Failed(message)
            }));
        }
        FakeNvml(Ok(
            serde_json::from_value(nvml).expect("the case's nvml dict is a Snapshot")
        ))
    }
}

#[cfg(feature = "test-support")]
impl NvmlSource for FakeNvml {
    fn snapshot(&self) -> Result<Snapshot, ProbeFailure> {
        self.0.clone()
    }
}

type Reading = Option<Result<Snapshot, ProbeFailure>>;

#[derive(Default)]
struct GateState {
    /// The call in flight: `None` in the channel until the thread answers.
    inflight: Option<watch::Receiver<Reading>>,
    /// A caller gave up waiting on `inflight` (it timed out).
    stuck: bool,
    /// The last fallback reason logged (`_logged`).
    logged: Option<String>,
}

fn is_done(rx: &watch::Receiver<Reading>) -> bool {
    // An answer, or a thread that ended without one (it panicked).
    rx.borrow().is_some() || rx.has_changed().is_err()
}

/// `_NvmlProbe`: the mode check, the per-call thread, the shared in-flight call, the
/// "stuck" short-circuit and the once-per-reason log lines.
pub struct NvmlGate<N> {
    source: Arc<N>,
    mode: ProbeMode,
    timeout: Duration,
    state: Mutex<GateState>,
}

impl<N: NvmlSource> NvmlGate<N> {
    pub fn new(source: N, mode: ProbeMode) -> NvmlGate<N> {
        NvmlGate::with_timeout(source, mode, PROBE_TIMEOUT)
    }

    /// As `new`, with another wait than 5 s (tests).
    pub fn with_timeout(source: N, mode: ProbeMode, timeout: Duration) -> NvmlGate<N> {
        NvmlGate {
            source: Arc::new(source),
            mode,
            timeout,
            state: Mutex::new(GateState::default()),
        }
    }

    fn state(&self) -> std::sync::MutexGuard<'_, GateState> {
        self.state.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// Log a fallback reason once per distinct reason, not per probe.
    fn note(&self, message: String) {
        let mut st = self.state();
        if st.logged.as_deref() != Some(message.as_str()) {
            log::warning(format!("GPU probe: {message}; using nvidia-smi"));
            st.logged = Some(message);
        }
    }

    /// Whether this gate may call NVML now (`_usable_extension`, minus the import).
    fn usable(&self) -> bool {
        match &self.mode {
            ProbeMode::Auto => true,
            ProbeMode::NvidiaSmi => false,
            ProbeMode::Invalid(mode) => {
                self.note(format!(
                    "VW_GPU_PROBE={} is not one of auto, nvidia-smi",
                    py_repr(mode)
                ));
                false
            }
        }
    }

    fn failed(&self, failure: ProbeFailure) {
        match failure {
            // No driver / no grant: the expected state of a CPU-only host. nvidia-smi then
            // reports it as absent or failing.
            ProbeFailure::Unavailable(e) => log::debug(format!("NVML unavailable: {e}")),
            ProbeFailure::Failed(e) => self.note(format!("NVML probe failed: {e}")),
        }
    }

    fn answered(&self, snapshot: Snapshot) -> Snapshot {
        let mut st = self.state();
        if st.logged.take().is_some() {
            log::warning("GPU probe: NVML answering again".to_string());
        }
        snapshot
    }

    fn start_call(&self) -> watch::Receiver<Reading> {
        let (tx, rx) = watch::channel(None);
        let source = Arc::clone(&self.source);
        let spawned = std::thread::Builder::new()
            .name("lmw-gpu-nvml".into())
            .spawn(move || {
                let reading = source.snapshot();
                let _ = tx.send(Some(reading));
            });
        if let Err(e) = spawned {
            // The closure (and the sender in it) is dropped: the receiver sees a closed
            // channel, reported below as a failed call.
            log::debug(format!("NVML probe thread not started: {e}"));
        }
        rx
    }

    /// One NVML reading, or `None` to use nvidia-smi.
    pub async fn snapshot(&self) -> Option<Snapshot> {
        if !self.usable() {
            return None;
        }
        let mut rx = {
            let mut st = self.state();
            if st.stuck && st.inflight.as_ref().is_some_and(|rx| !is_done(rx)) {
                return None;
            }
            match &st.inflight {
                Some(rx) if !is_done(rx) => rx.clone(),
                _ => {
                    st.stuck = false;
                    let rx = self.start_call();
                    st.inflight = Some(rx.clone());
                    rx
                }
            }
        };
        let waited = tokio::time::timeout(self.timeout, rx.wait_for(Option::is_some)).await;
        let reading = match waited {
            Err(_elapsed) => {
                self.state().stuck = true;
                self.note(format!(
                    "NVML did not answer within {} s",
                    fmt_seconds(self.timeout)
                ));
                return None;
            }
            Ok(Err(_closed)) => Err(ProbeFailure::Failed(
                "the NVML call ended without an answer".into(),
            )),
            Ok(Ok(value)) => value.clone().expect("waited for an answer"),
        };
        match reading {
            Ok(snapshot) => Some(self.answered(snapshot)),
            Err(failure) => {
                self.failed(failure);
                None
            }
        }
    }
}

/// A duration in seconds as Python's `{:g}` prints a float: "5", "0.2".
pub(crate) fn fmt_seconds(d: Duration) -> String {
    let s = d.as_secs_f64();
    if s.fract() == 0.0 {
        format!("{s:.0}")
    } else {
        format!("{s}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::log::{capture, Level};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Instant;

    /// Counts calls; each call waits for a release on the channel, or returns at once once
    /// the sender is gone.
    struct Blocking {
        calls: Arc<AtomicUsize>,
        release: Mutex<std::sync::mpsc::Receiver<()>>,
    }

    impl NvmlSource for Blocking {
        fn snapshot(&self) -> Result<Snapshot, ProbeFailure> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            let _ = self.release.lock().unwrap().recv();
            Ok(Snapshot::default())
        }
    }

    struct Counting {
        calls: Arc<AtomicUsize>,
        delay: Duration,
    }

    impl NvmlSource for Counting {
        fn snapshot(&self) -> Result<Snapshot, ProbeFailure> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            std::thread::sleep(self.delay);
            Ok(Snapshot::default())
        }
    }

    fn counting(delay: Duration) -> (Counting, Arc<AtomicUsize>) {
        let calls = Arc::new(AtomicUsize::new(0));
        (
            Counting {
                calls: Arc::clone(&calls),
                delay,
            },
            calls,
        )
    }

    #[tokio::test]
    async fn stuck_call_short_circuits_until_it_returns() {
        let (tx, rx) = std::sync::mpsc::channel();
        let calls = Arc::new(AtomicUsize::new(0));
        let source = Blocking {
            calls: Arc::clone(&calls),
            release: Mutex::new(rx),
        };
        let gate = NvmlGate::with_timeout(source, ProbeMode::Auto, Duration::from_millis(100));
        capture::take();

        assert_eq!(gate.snapshot().await, None);
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert_eq!(
            capture::take(),
            vec![(
                Level::Warning,
                "GPU probe: NVML did not answer within 0.1 s; using nvidia-smi".to_string()
            )]
        );

        // Still stuck: no wait, no new thread.
        let started = Instant::now();
        assert_eq!(gate.snapshot().await, None);
        assert!(started.elapsed() < Duration::from_millis(50));
        assert_eq!(calls.load(Ordering::SeqCst), 1);

        // The stuck call returns; from then on calls go through again.
        tx.send(()).unwrap();
        drop(tx);
        let deadline = Instant::now() + Duration::from_secs(2);
        let answer = loop {
            if let Some(s) = gate.snapshot().await {
                break Some(s);
            }
            if Instant::now() > deadline {
                break None;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        };
        assert_eq!(answer, Some(Snapshot::default()));
        assert_eq!(calls.load(Ordering::SeqCst), 2);
        assert_eq!(
            capture::take(),
            vec![(
                Level::Warning,
                "GPU probe: NVML answering again".to_string()
            )]
        );
    }

    #[tokio::test]
    async fn concurrent_callers_share_one_call() {
        let (source, calls) = counting(Duration::from_millis(100));
        let gate = NvmlGate::new(source, ProbeMode::Auto);
        let (a, b) = tokio::join!(gate.snapshot(), gate.snapshot());
        assert_eq!(a, Some(Snapshot::default()));
        assert_eq!(b, Some(Snapshot::default()));
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        // The next call is a new one.
        assert!(gate.snapshot().await.is_some());
        assert_eq!(calls.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn mode_nvidia_smi_never_calls_nvml() {
        let (source, calls) = counting(Duration::ZERO);
        let gate = NvmlGate::new(source, ProbeMode::NvidiaSmi);
        capture::take();
        assert_eq!(gate.snapshot().await, None);
        assert_eq!(gate.snapshot().await, None);
        assert_eq!(calls.load(Ordering::SeqCst), 0);
        assert_eq!(capture::take(), vec![]);
    }

    #[tokio::test]
    async fn invalid_mode_warns_once_and_uses_smi() {
        let (source, calls) = counting(Duration::ZERO);
        let gate = NvmlGate::new(source, ProbeMode::Invalid("nvml".into()));
        capture::take();
        for _ in 0..3 {
            assert_eq!(gate.snapshot().await, None);
        }
        assert_eq!(calls.load(Ordering::SeqCst), 0);
        assert_eq!(
            capture::take(),
            vec![(
                Level::Warning,
                "GPU probe: VW_GPU_PROBE='nvml' is not one of auto, nvidia-smi; using nvidia-smi"
                    .to_string()
            )]
        );
    }

    struct Failing(ProbeFailure);

    impl NvmlSource for Failing {
        fn snapshot(&self) -> Result<Snapshot, ProbeFailure> {
            Err(self.0.clone())
        }
    }

    #[tokio::test]
    async fn unavailable_is_debug_and_other_failures_warn_once() {
        let gate = NvmlGate::new(
            Failing(ProbeFailure::Unavailable("NVML init failed: x".into())),
            ProbeMode::Auto,
        );
        capture::take();
        assert_eq!(gate.snapshot().await, None);
        assert_eq!(
            capture::take(),
            vec![(
                Level::Debug,
                "NVML unavailable: NVML init failed: x".to_string()
            )]
        );

        let gate = NvmlGate::new(
            Failing(ProbeFailure::Failed("NVML: boom".into())),
            ProbeMode::Auto,
        );
        assert_eq!(gate.snapshot().await, None);
        assert_eq!(gate.snapshot().await, None);
        assert_eq!(
            capture::take(),
            vec![(
                Level::Warning,
                "GPU probe: NVML probe failed: NVML: boom; using nvidia-smi".to_string()
            )]
        );
    }

    #[test]
    fn seconds_print_like_python_g() {
        assert_eq!(fmt_seconds(Duration::from_secs(5)), "5");
        assert_eq!(fmt_seconds(Duration::from_millis(100)), "0.1");
        assert_eq!(fmt_seconds(Duration::from_millis(2500)), "2.5");
    }
}
