//! Engine log diagnosis: the three grammars that turn this run's engine log tail into an
//! operator-facing message (ports of `app/runtime/backends/{vllm,llamacpp,mlx}/diagnostics.py`),
//! and the two `last_error` suffix builders of `app/models/routes_api.py`
//! (`_engine_failure_suffix`, `_fatal_load_suffix`) as pure functions of the diagnosis
//! and the run tail.
//!
//! Python `re` semantics are kept by hand through `super::pyre` (`{S}`, `{NS}`, `{W}`,
//! the `re.IGNORECASE` rewrite, `int()` of Unicode digits); `\b` in MLX's jetsam rule is
//! checked by hand.

use super::pyre::py_isspace;
use super::tail::{bounded_log_tail, TAIL_CHARS};

pub mod llamacpp;
pub mod mlx;
pub mod vllm;

/// `EngineDiagnosis`: an actionable diagnosis extracted from an engine log.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Diagnosis {
    /// Operator-facing; goes straight into `last_error`.
    pub message: String,
    /// The engine's own fit estimate when the failure was a context overflow, else `None`.
    pub recommended_max_model_len: Option<u64>,
}

impl Diagnosis {
    fn new(message: impl Into<String>) -> Diagnosis {
        Diagnosis {
            message: message.into(),
            recommended_max_model_len: None,
        }
    }
}

/// The row's grammar on `tail` (`registry.get(backend).diagnose(tail)`): `vllm`, `llamacpp`
/// (whose OOM message depends on `profile`, `linux` or `apple`) or `mlx`. `None` when the
/// grammar recognises nothing, or for a backend no grammar exists for (the Python raises
/// there and `_diagnose_or` falls back, which is the same outcome).
pub fn diagnose(backend: &str, tail: &str, profile: &str) -> Option<Diagnosis> {
    match backend {
        "vllm" => vllm::diagnose(tail),
        "llamacpp" => llamacpp::diagnose(tail, profile),
        "mlx" => mlx::diagnose(tail),
        _ => None,
    }
}

/// `_engine_failure_suffix`: what a load failure appends after its base `last_error`:
/// `"\n<diagnosis>"`, else the bounded raw tail under a "no recognised failure pattern"
/// header, else `""`.
pub fn engine_failure_suffix(diagnosis: Option<&str>, tail: &str) -> String {
    if let Some(d) = diagnosis {
        return format!("\n{d}");
    }
    let tail = bounded_log_tail(tail, TAIL_CHARS);
    if tail.is_empty() {
        String::new()
    } else {
        format!("\n--- engine log tail (no recognised failure pattern) ---\n{tail}")
    }
}

/// `_fatal_load_suffix`: what a fatal give-up appends: `"\n<diagnosis>"` when there is one,
/// then the bounded raw tail whenever there is a tail (kept even with a diagnosis: it is
/// the engine's traceback, the proof the early kill was warranted).
pub fn fatal_load_suffix(diagnosis: Option<&str>, tail: &str) -> String {
    let mut out = String::new();
    if let Some(d) = diagnosis {
        out.push('\n');
        out.push_str(d);
    }
    let tail = bounded_log_tail(tail, TAIL_CHARS);
    if !tail.is_empty() {
        out.push_str("\n--- engine log tail ---\n");
        out.push_str(&tail);
    }
    out
}

/// Python's `if not text or not text.strip(): return None`, shared by the three grammars.
fn blank(text: &str) -> bool {
    text.trim_matches(py_isspace).is_empty()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unknown_backend_has_no_grammar() {
        assert_eq!(diagnose("sglang", "CUDA out of memory", "linux"), None);
    }

    #[test]
    fn suffixes() {
        let long = "x".repeat(1501);
        assert_eq!(engine_failure_suffix(Some("OOM"), "tail"), "\nOOM");
        assert_eq!(
            engine_failure_suffix(None, " tail \n"),
            "\n--- engine log tail (no recognised failure pattern) ---\ntail"
        );
        assert_eq!(engine_failure_suffix(None, " \n"), "");
        assert_eq!(fatal_load_suffix(Some("OOM"), ""), "\nOOM");
        assert_eq!(
            fatal_load_suffix(Some("OOM"), &long),
            format!("\nOOM\n--- engine log tail ---\n…{}", &long[1..])
        );
        assert_eq!(fatal_load_suffix(None, ""), "");
    }
}
