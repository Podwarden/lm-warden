//! The stall policy: a port of `app/runtime/load_progress/policy.py`. From a per-load
//! [`LoadTracker`] it decides whether a model load is *progressing*, *stalled* (amber
//! warning) or should be *given up*.
//!
//! Pure: callers pass the tracker, `now` (monotonic seconds, the tracker's clock) and the
//! thresholds, and read the [`Verdict`].

use std::sync::OnceLock;

use regex::Regex;

use super::pyre::py_re;
use super::tracker::LoadTracker;

/// Python's `re.compile(r"NCCL|init_process_group|distributed", re.IGNORECASE)`, with
/// Python's case-insensitive `i` (`İ`, `ı`) through [`py_re`].
fn nccl_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    py_re(&RE, "NCCL|init_process_group|distributed", true)
}

/// Thresholds of the stall policy (`StallPolicy`), from the settings
/// `load_stall_warn_s`, `load_stall_timeout_s` and `load_max_s`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StallPolicy {
    /// No progress (CPU excluded) for this long: amber warning.
    pub warn_s: f64,
    /// No progress (CPU included) for this long: give up.
    pub give_up_s: f64,
    /// Absolute cap since the load started: give up.
    pub max_s: f64,
}

/// `Verdict.state`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VerdictState {
    Progressing,
    Stalled,
    GiveUp,
}

impl VerdictState {
    /// The wire string: `progressing`, `stalled` or `give_up`.
    pub fn as_str(self) -> &'static str {
        match self {
            VerdictState::Progressing => "progressing",
            VerdictState::Stalled => "stalled",
            VerdictState::GiveUp => "give_up",
        }
    }
}

/// The outcome of [`evaluate`].
#[derive(Debug, Clone, PartialEq)]
pub struct Verdict {
    pub state: VerdictState,
    /// Seconds since the last progress, CPU excluded; never negative.
    pub stalled_for_s: f64,
    /// Seconds since the load start at which the load will be given up if nothing moves:
    /// `min(max(0, last_progress_with_cpu - started_at) + give_up_s, max_s)`.
    pub give_up_at_s: f64,
    /// Set when stalled or given up.
    pub reason: Option<String>,
    /// The operator hint for the likely cause, if any.
    pub hint: Option<String>,
    /// Only for a give-up the watcher raised on a fatal engine-log line (the MLX
    /// fail-fast); [`evaluate`] never sets it.
    pub fatal: bool,
}

/// Python's `max(a, b)`: `b` only when strictly greater (so `max(0.0, -0.0)` is `0.0`).
pub(crate) fn py_max(a: f64, b: f64) -> f64 {
    if b > a {
        b
    } else {
        a
    }
}

/// Python's `min(a, b)`: `b` only when strictly smaller.
pub(crate) fn py_min(a: f64, b: f64) -> f64 {
    if b < a {
        b
    } else {
        a
    }
}

/// Python's float floor division `a // b` (CPython `float_floor_div`, through `fmod` so
/// a quotient that rounds up to an integer is still floored).
fn py_floordiv(a: f64, b: f64) -> f64 {
    let m = a % b; // C fmod
    let mut div = (a - m) / b;
    if m != 0.0 && (b < 0.0) != (m < 0.0) {
        div -= 1.0;
    }
    if div != 0.0 {
        let mut floordiv = div.floor();
        if div - floordiv > 0.5 {
            floordiv += 1.0;
        }
        floordiv
    } else {
        0.0f64.copysign(a / b)
    }
}

/// Python's `int(x)` of a finite float (truncation).
fn py_trunc(x: f64) -> i64 {
    x.trunc() as i64
}

impl Verdict {
    /// The give-up the watcher raises when an engine log line is the engine's own fatal
    /// load line (the MLX fail-fast, `watcher.py`): no stall to report, the give-up point is
    /// now, and the reason quotes the line ([`super::diagnose::mlx::fatal_load_line`]'s
    /// output). [`evaluate`] never builds it.
    pub fn fatal_give_up(t: &LoadTracker, now: f64, fatal_line: &str) -> Verdict {
        Verdict {
            state: VerdictState::GiveUp,
            stalled_for_s: 0.0,
            give_up_at_s: py_max(0.0, now - t.started_at),
            reason: Some(format!(
                "engine load failed and the engine will not recover ({fatal_line})"
            )),
            hint: None,
            fatal: true,
        }
    }
}

/// Decides whether the load is progressing, stalled or should be given up. A fresh tracker
/// (no events, no vitals) is `progressing`.
pub fn evaluate(t: &LoadTracker, now: f64, policy: &StallPolicy) -> Verdict {
    let last_progress_no_cpu = t.last_progress_at(false);
    let last_progress_with_cpu = t.last_progress_at(true);
    let started_at = t.started_at;

    let stalled_for_s = py_max(0.0, now - last_progress_no_cpu);
    let since_start = py_max(0.0, now - started_at);

    let give_up_at_s = py_min(
        py_max(0.0, last_progress_with_cpu - started_at) + policy.give_up_s,
        policy.max_s,
    );

    let cap_exceeded = since_start >= policy.max_s;
    let cpu_stalled = py_max(0.0, now - last_progress_with_cpu) >= policy.give_up_s;

    if cap_exceeded || cpu_stalled {
        let reason = if cap_exceeded {
            let hours = policy.max_s / 3600.0;
            if hours == hours.trunc() {
                format!("still not ready after {} h (limit)", py_trunc(hours))
            } else {
                // Rust's `{:.1}` rounds the exact binary value, ties to even, like
                // Python's `f"{hours:.1f}"` (1.25 -> "1.2").
                format!("still not ready after {hours:.1} h (limit)")
            }
        } else {
            let minutes = py_trunc(py_floordiv(now - last_progress_with_cpu, 60.0));
            format!("no progress for {minutes} min")
        };
        return Verdict {
            state: VerdictState::GiveUp,
            stalled_for_s,
            give_up_at_s,
            reason: Some(reason),
            hint: hint(t),
            fatal: false,
        };
    }

    if stalled_for_s >= policy.warn_s {
        let minutes = py_trunc(py_floordiv(stalled_for_s, 60.0));
        return Verdict {
            state: VerdictState::Stalled,
            stalled_for_s,
            give_up_at_s,
            reason: Some(format!("no progress for {minutes} min")),
            hint: hint(t),
            fatal: false,
        };
    }

    Verdict {
        state: VerdictState::Progressing,
        stalled_for_s,
        give_up_at_s,
        reason: None,
        hint: None,
        fatal: false,
    }
}

/// The operator hint (`_hint`): NCCL / init_process_group / distributed in the last log
/// line, else CPU being the only thing that moved, else none.
fn hint(t: &LoadTracker) -> Option<String> {
    if let Some(line) = t.last_log_line.as_deref() {
        if !line.is_empty() && nccl_re().is_match(line) {
            return Some("Looks stuck while the GPUs connect to each other".to_string());
        }
    }
    if t.last_progress_at(true) > t.last_progress_at(false) {
        return Some("CPU busy but nothing else moving".to_string());
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nccl_re_matches_python_ignorecase() {
        let re = nccl_re();
        for hit in [
            "NCCL",
            "nccl",
            "nCcL",
            "init_process_group",
            "INIT_PROCESS_GROUP",
            "ınit_process_group",
            "İnit_process_group",
            "dıstrıbuted",
            "diſtributed",
            "x Distributed y",
        ] {
            assert!(re.is_match(hit), "{hit}");
        }
        for miss in ["NCC L", "init-process-group", "distribute", "ǸCCL"] {
            assert!(!re.is_match(miss), "{miss}");
        }
    }

    #[test]
    fn floordiv_floors_like_python() {
        assert_eq!(py_floordiv(119.99999999999999, 60.0), 1.0);
        assert_eq!(py_floordiv(120.0, 60.0), 2.0);
        assert_eq!(py_floordiv(-1.0, 60.0), -1.0);
        assert_eq!(py_floordiv(0.0, 60.0), 0.0);
    }
}
