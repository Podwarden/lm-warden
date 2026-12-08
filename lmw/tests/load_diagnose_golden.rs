//! The golden vectors of `tests/fixtures/load_progress/expected/{diagnose,tail}` (recorded
//! from the Python `app/runtime/engine/run_marker.py`, the three `diagnostics.py` grammars
//! and `app/models/routes_api.py`'s suffix helpers by `generate.py`), run against
//! `lmw::engine::load::{tail,diagnose}`.
//!
//! - `diagnose/cases.json`:
//!   - `diagnose`: every text through vllm/linux, llamacpp/linux, llamacpp/apple, mlx/apple.
//!   - `fatal_lines`: `fatal_mlx_load_line`.
//!   - `bounded_tail`: `_bounded_log_tail(tail, limit)`.
//!   - `suffix`: a log file's bytes, decoded with replacement, through the run tail, the
//!     row's grammar, the bounded tail and both suffix builders.
//! - `tail/cases.json`: `tail_since_last_run` and `is_run_sentinel`.
//! - `tail_of_large_text_is_linear`: Review Focus 5.

use std::path::PathBuf;
use std::time::{Duration, Instant};

use lmw::engine::load::diagnose::{
    diagnose, engine_failure_suffix, fatal_load_suffix, mlx, Diagnosis,
};
use lmw::engine::load::tail::{bounded_log_tail, is_run_sentinel, tail_since_last_run};
use serde_json::{json, Value};

fn read(rel: &str) -> Value {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../tests/fixtures/load_progress/expected")
        .join(rel);
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path:?}: {e}"));
    serde_json::from_str(&text).unwrap()
}

/// A list of the file, checked against the count the generator wrote (so an emptied or
/// truncated list cannot pass silently).
fn list(file: &Value, key: &str, expected: usize) -> Vec<Value> {
    let items = file[key]
        .as_array()
        .unwrap_or_else(|| panic!("{key}"))
        .clone();
    assert_eq!(items.len(), expected, "{key}: case count");
    items
}

fn s<'a>(v: &'a Value, key: &str) -> &'a str {
    v[key]
        .as_str()
        .unwrap_or_else(|| panic!("{key} is not a string in {v}"))
}

fn diagnosis_json(d: Option<Diagnosis>) -> Value {
    match d {
        None => Value::Null,
        Some(d) => json!({
            "message": d.message,
            "recommended_max_model_len": d.recommended_max_model_len,
        }),
    }
}

#[test]
fn diagnose_golden() {
    let file = read("diagnose/cases.json");
    let mut checked = 0;
    for case in list(&file, "diagnose", 55) {
        let (name, text) = (s(&case, "name"), s(&case, "text"));
        let results = case["results"].as_array().unwrap();
        assert_eq!(results.len(), 4, "{name}");
        for r in results {
            let (backend, profile) = (s(r, "backend"), s(r, "profile"));
            let got = diagnosis_json(diagnose(backend, text, profile));
            assert_eq!(got, r["diagnosis"], "{name} {backend}/{profile}");
            checked += 1;
        }
    }
    assert_eq!(checked, 220);
}

#[test]
fn fatal_lines_golden() {
    let file = read("diagnose/cases.json");
    for case in list(&file, "fatal_lines", 112) {
        let got = mlx::fatal_load_line(s(&case, "line"));
        assert_eq!(
            got.as_deref(),
            case["fatal"].as_str(),
            "{}",
            s(&case, "name")
        );
    }
}

#[test]
fn bounded_tail_golden() {
    let file = read("diagnose/cases.json");
    for case in list(&file, "bounded_tail", 10) {
        let limit = case["limit"].as_u64().unwrap() as usize;
        assert_eq!(
            bounded_log_tail(s(&case, "tail"), limit),
            s(&case, "bounded"),
            "{}",
            s(&case, "name")
        );
    }
}

#[test]
fn suffix_golden() {
    let file = read("diagnose/cases.json");
    for case in list(&file, "suffix", 16) {
        let name = s(&case, "name");
        let run_tail = s(&case, "run_tail");
        // The file read: absent is "", else the bytes decoded with replacement.
        let got_tail = match &case["log_bytes"] {
            Value::Null => String::new(),
            Value::Array(bytes) => {
                let bytes: Vec<u8> = bytes.iter().map(|b| b.as_u64().unwrap() as u8).collect();
                tail_since_last_run(&String::from_utf8_lossy(&bytes), 200)
            }
            other => panic!("{name}: log_bytes {other}"),
        };
        assert_eq!(got_tail, run_tail, "{name}: run_tail");

        let diag = diagnose(s(&case, "resolved_backend"), run_tail, s(&case, "profile"))
            .map(|d| d.message);
        assert_eq!(
            diag.as_deref(),
            case["diagnosis"].as_str(),
            "{name}: diagnosis"
        );

        assert_eq!(
            bounded_log_tail(run_tail, 1500),
            s(&case, "bounded_tail"),
            "{name}: bounded_tail"
        );
        // The suffix builders are pure functions of the recorded diagnosis and tail.
        let recorded = case["diagnosis"].as_str();
        assert_eq!(
            engine_failure_suffix(recorded, run_tail),
            s(&case, "engine_failure_suffix"),
            "{name}: engine_failure_suffix"
        );
        assert_eq!(
            fatal_load_suffix(recorded, run_tail),
            s(&case, "fatal_load_suffix"),
            "{name}: fatal_load_suffix"
        );
    }
}

#[test]
fn tail_golden() {
    let file = read("tail/cases.json");
    for case in list(&file, "cases", 23) {
        let max_lines = case["max_lines"].as_u64().unwrap() as usize;
        assert_eq!(
            tail_since_last_run(s(&case, "text"), max_lines),
            s(&case, "tail"),
            "{}",
            s(&case, "name")
        );
    }
    for case in list(&file, "sentinel_lines", 14) {
        let line = s(&case, "line");
        assert_eq!(
            is_run_sentinel(line),
            case["is_sentinel"].as_bool().unwrap(),
            "{line:?}"
        );
    }
}

fn timed<T>(f: impl FnOnce() -> T) -> (T, Duration) {
    let t0 = Instant::now();
    let out = f();
    (out, t0.elapsed())
}

/// Review Focus 5: a huge log (no sentinel, millions of lines) keeps its last 200 lines
/// without quadratic work. The capped read walks back from the end and stops after 200
/// lines, so 10 M lines cost what 200 do. The uncapped read (`max_lines` 0, every line
/// checked for a sentinel and joined) is the worst case: it must grow linearly, checked by
/// timing 0.5 M against 2 M lines, the fastest of 3 runs each (quadratic work would be 16
/// times slower; linear is 4; the bound is 8).
#[test]
fn tail_of_large_text_is_linear() {
    let big = "INFO graph\n".repeat(10_000_000);
    let (tail, took) = timed(|| tail_since_last_run(&big, 200));
    assert_eq!(tail.lines().count(), 200);
    assert!(!tail.ends_with('\n'));
    eprintln!("10 M lines, max_lines 200: {took:?}");
    assert!(
        took < Duration::from_secs(2),
        "10 M lines, capped: {took:?}"
    );
    drop(big);

    // One 2 M-line text; the 0.5 M-line run reads a prefix of it (no second copy). Each
    // size keeps the fastest of 3 runs, so a noisy CI neighbour cannot fake a ratio, and
    // each tail is dropped before the next run.
    let line = "INFO capturing graph\r\n";
    let head = "old\n===== vllm-warden run r started ts =====\n";
    let mut text = String::with_capacity(head.len() + 2_000_000 * line.len());
    text.push_str(head);
    for _ in 0..2_000_000 {
        text.push_str(line);
    }
    let fastest = |n: usize| {
        let text = &text[..head.len() + n * line.len()];
        (0..3)
            .map(|_| {
                let (tail, took) = timed(|| tail_since_last_run(text, 0));
                assert_eq!(tail.len(), n * (line.len() - 1) - 1);
                took
            })
            .min()
            .unwrap()
    };
    let small = fastest(500_000);
    let large = fastest(2_000_000);
    eprintln!("max_lines 0, fastest of 3: 0.5 M lines {small:?}, 2 M lines {large:?}");
    assert!(
        large < small * 8 + Duration::from_millis(50),
        "0.5 M lines {small:?}, 2 M lines {large:?}: not linear"
    );
}
