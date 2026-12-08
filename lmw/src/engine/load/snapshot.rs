//! The load-progress snapshot: a port of `app/runtime/load_progress/snapshot.py`, plus the
//! HTTP body FastAPI sends for it (`LoadProgressOut` in `app/models/schemas.py`).
//!
//! - [`build_snapshot`] returns the Python `build_snapshot` dict as a JSON value, with the
//!   two datetimes (`give_up_at`, `ready_eta`) as Python `isoformat()` strings
//!   (`2026-12-08T10:00:01.250001+00:00`). `layout` is null: the route fills it from the
//!   model row.
//! - [`snapshot_wire_json`] writes that dict as the route's response body, byte for byte:
//!   `LoadProgressOut` field order, datetimes with `Z`, floats as Python `repr`
//!   (`2.5e-06`), `ensure_ascii=False`, `separators=(",", ":")`.
//!
//! The Python wraps the build in a catch-all so a poll never fails; here nothing can fail
//! (a datetime out of range becomes null, as the Python's per-field `except` does).

use std::collections::HashMap;
use std::fmt::Write as _;

use serde_json::{Map, Value};

use super::parse::{Step, LLAMACPP_STEPS, VLLM_STEPS};
use super::policy::{py_max, Verdict};
use super::tracker::{LoadTracker, VitalsSample};

/// The API series is downsampled to at most this many points.
const _MAX_SERIES_POINTS: usize = 120;
/// Log age threshold for "log quiet".
const _LOG_QUIET_AGE_S: f64 = 60.0;
/// CPU busy threshold for "log quiet but alive".
const _LOG_QUIET_CPU_CORES: f64 = 0.5;
/// GPU-memory change threshold for "log quiet but alive".
const _LOG_QUIET_GPU_MIB: i64 = 64;
/// `last_log_line` is cut to this many characters.
const _LOG_LINE_MAX_CHARS: usize = 200;

/// Builds the snapshot of one active load (`build_snapshot`).
///
/// The arguments in the order of the Python route's call
/// `build_snapshot(tracker, verdict, now, usual_total_s, usual_steps, now_wall)`.
/// `verdict` None (no tick evaluated yet) reads as progressing. `now` is monotonic seconds
/// (the tracker's clock), `now_wall` Unix seconds. `usual_total_s` and `usual_steps` are
/// what the route reads off the tracker (`tracker.usual_total_s`, and `tracker.usual` or
/// None when empty); None and an empty map mean the same.
pub fn build_snapshot(
    t: &LoadTracker,
    verdict: Option<&Verdict>,
    now: f64,
    usual_total_s: Option<f64>,
    usual_steps: Option<&HashMap<Step, f64>>,
    now_wall: f64,
) -> Value {
    let elapsed_s = py_max(0.0, now - t.started_at);

    let (state, stalled_for_s, give_up_at_s, reason, hint) = match verdict {
        None => ("progressing", 0.0, None, None, None),
        Some(v) => (
            v.state.as_str(),
            v.stalled_for_s,
            Some(v.give_up_at_s),
            v.reason.clone(),
            v.hint.clone(),
        ),
    };

    // give_up_at = started_wall + timedelta(seconds=give_up_at_s).
    let give_up_at = give_up_at_s.and_then(|s| add_seconds(unix_to_micros(t.started_wall)?, s));
    // ready_eta only when the usual total is known.
    let ready_eta = usual_total_s.and_then(|u| {
        let remaining = py_max(0.0, u - elapsed_s);
        add_seconds(unix_to_micros(now_wall)?, remaining)
    });

    let mut out = Map::new();
    out.insert("model_id".into(), t.model_id.clone().into());
    out.insert("backend".into(), t.backend.clone().into());
    out.insert("layout".into(), Value::Null);
    out.insert("elapsed_s".into(), float(elapsed_s));
    out.insert("state".into(), state.into());
    out.insert("stalled_for_s".into(), float(stalled_for_s));
    out.insert("give_up_at".into(), opt_iso(give_up_at));
    out.insert("reason".into(), reason.into());
    out.insert("hint".into(), hint.into());
    out.insert("usual_total_s".into(), opt_float(usual_total_s));
    out.insert("ready_eta".into(), opt_iso(ready_eta));
    out.insert("current_step".into(), current_step_label(t).into());
    out.insert(
        "steps".into(),
        Value::Array(build_steps(t, state, now, usual_steps)),
    );
    out.insert("vitals".into(), build_vitals(t, now));
    Value::Object(out)
}

/// A float as a JSON value. NaN and ±inf become `null`: a `serde_json::Number` cannot hold
/// them, so no non-finite float ever reaches [`snapshot_wire_json`] (where the Python's
/// `json.dumps(allow_nan=False)` would raise instead). The inputs are finite clock values
/// and vitals, so this does not occur; it is pinned by `non_finite_floats_are_null`.
fn float(x: f64) -> Value {
    serde_json::Number::from_f64(x).map_or(Value::Null, Value::Number)
}

fn opt_float(x: Option<f64>) -> Value {
    x.map_or(Value::Null, float)
}

fn opt_iso(us: Option<i64>) -> Value {
    us.map_or(Value::Null, |us| Value::String(isoformat_utc(us)))
}

fn steps_for_backend(t: &LoadTracker) -> &'static [Step] {
    if t.backend == "llamacpp" {
        &LLAMACPP_STEPS
    } else {
        &VLLM_STEPS
    }
}

/// The per-step list (`_build_steps`): status, duration or elapsed, counter, usual, detail.
fn build_steps(
    t: &LoadTracker,
    state: &str,
    now: f64,
    usual: Option<&HashMap<Step, f64>>,
) -> Vec<Value> {
    let steps = steps_for_backend(t);
    let started: Vec<bool> = steps.iter().map(|s| t.is_step_started(*s)).collect();
    let mut found_running = false;
    let mut out = Vec::with_capacity(steps.len());

    for (i, &step) in steps.iter().enumerate() {
        let done = t.is_step_done(step);
        let started_at = t.step_start_at(step);
        let ended_at = t.step_end_at(step);
        let later_started = started[i + 1..].iter().any(|s| *s);
        let this_started = started[i];
        let current = if state != "progressing" {
            "stalled"
        } else {
            "running"
        };

        let status = if done && this_started {
            "done"
        } else if done && later_started {
            // Closed by a later step but never started itself: the engine skipped it.
            "skipped"
        } else if done {
            // Degenerate (e.g. engine_ready closed everything at once): still done.
            "done"
        } else if this_started && !found_running {
            found_running = true;
            current
        } else if this_started {
            // A later started step while an earlier one runs: one running step at a time.
            "pending"
        } else if later_started {
            "skipped"
        } else if !found_running {
            // The first step with no start yet is current, before any event.
            found_running = true;
            current
        } else {
            "pending"
        };

        let (duration_s, elapsed_s) = match (started_at, ended_at) {
            (Some(a), Some(b)) => (Some(py_max(0.0, b - a)), None),
            (Some(a), None) => (None, Some(py_max(0.0, now - a))),
            _ => (None, None),
        };
        let counter = t.counter_progress(step);
        let detail = if step == Step::Tune {
            t.tune_detail().map(|(op, n)| format!("{op} · op {n}"))
        } else {
            None
        };

        let mut m = Map::new();
        m.insert("key".into(), step.key().into());
        m.insert("label".into(), step.label().into());
        m.insert("status".into(), status.into());
        m.insert("duration_s".into(), opt_float(duration_s));
        m.insert("elapsed_s".into(), opt_float(elapsed_s));
        m.insert("count".into(), counter.map(|c| c.0).into());
        m.insert("total".into(), counter.map(|c| c.1).into());
        m.insert(
            "usual_s".into(),
            opt_float(usual.and_then(|u| u.get(&step)).copied()),
        );
        m.insert("detail".into(), detail.into());
        out.push(Value::Object(m));
    }
    out
}

/// The latest started, not-done step's label (`_current_step_label`); the first step's
/// when none.
fn current_step_label(t: &LoadTracker) -> &'static str {
    let steps = steps_for_backend(t);
    steps
        .iter()
        .rev()
        .find(|s| t.step_start_at(**s).is_some() && !t.is_step_done(**s))
        .unwrap_or(&steps[0])
        .label()
}

/// The vitals block (`_build_vitals`).
fn build_vitals(t: &LoadTracker, now: f64) -> Value {
    let samples = &t.vitals;
    let mut series: Vec<Value> = Vec::with_capacity(samples.len());
    for (i, s) in samples.iter().enumerate() {
        let t_s = py_max(0.0, s.at - t.started_at);
        let mut cpu_cores = None;
        if i > 0 {
            let prev = &samples[i - 1];
            if let (Some(p), Some(c)) = (prev.cpu_seconds, s.cpu_seconds) {
                let dt = s.at - prev.at;
                if dt > 0.0 {
                    cpu_cores = Some(py_max(0.0, (c - p) / dt));
                }
            }
        }
        let mut m = Map::new();
        m.insert("t_s".into(), float(t_s));
        m.insert("cpu_cores".into(), opt_float(cpu_cores));
        m.insert("gpu_mem_mib".into(), s.gpu_mem_mib.into());
        series.push(Value::Object(m));
    }
    let series = downsample_series(series, _MAX_SERIES_POINTS);

    let last_log_age_s = t.last_log_at.map(|at| py_max(0.0, now - at));
    let last_log_line = t.last_log_line.as_ref().map(|line| {
        if line.chars().count() > _LOG_LINE_MAX_CHARS {
            line.chars().take(_LOG_LINE_MAX_CHARS).collect()
        } else {
            line.clone()
        }
    });

    let mut m = Map::new();
    m.insert("series".into(), Value::Array(series));
    m.insert("last_log_age_s".into(), opt_float(last_log_age_s));
    m.insert("last_log_line".into(), last_log_line.into());
    m.insert(
        "log_quiet_normal".into(),
        log_quiet_normal(samples, t, now).into(),
    );
    m.insert("gpu_mem_total_mib".into(), t.gpu_mem_total_mib.into());
    m.insert("gpu_mem_supported".into(), t.gpu_mem_supported.into());
    Value::Object(m)
}

/// At most `max_points` points (`_downsample_series`): indices `round(i * len / max)`
/// (Python `round`, ties to even), the last forced to the newest point, consecutive
/// duplicates dropped.
fn downsample_series(series: Vec<Value>, max_points: usize) -> Vec<Value> {
    if series.len() <= max_points {
        return series;
    }
    let step = series.len() as f64 / max_points as f64;
    let mut indices: Vec<usize> = (0..max_points)
        .map(|i| (i as f64 * step).round_ties_even() as usize)
        .collect();
    let last = series.len() - 1;
    if let Some(l) = indices.last_mut() {
        *l = last;
    }
    let mut out = Vec::with_capacity(max_points);
    let mut prev = None;
    for idx in indices {
        if prev != Some(idx) {
            out.push(series[idx].clone());
            prev = Some(idx);
        }
    }
    out
}

/// Log quiet for over 60 s while, in the last 60 s, the CPU ran over 0.5 cores or the GPU
/// memory moved by at least 64 MiB (`_log_quiet_normal`; every sample, not the
/// downsampled series).
fn log_quiet_normal(samples: &[VitalsSample], t: &LoadTracker, now: f64) -> bool {
    let Some(last_log_at) = t.last_log_at else {
        return false;
    };
    if now - last_log_at <= _LOG_QUIET_AGE_S {
        return false;
    }
    let cutoff = now - _LOG_QUIET_AGE_S;
    let mut cpu_busy = false;
    let mut gpu_moved = false;
    for pair in samples.windows(2) {
        let (prev, curr) = (&pair[0], &pair[1]);
        if curr.at < cutoff {
            continue;
        }
        if !cpu_busy {
            if let (Some(p), Some(c)) = (prev.cpu_seconds, curr.cpu_seconds) {
                let dt = curr.at - prev.at;
                if dt > 0.0 && (c - p) / dt > _LOG_QUIET_CPU_CORES {
                    cpu_busy = true;
                }
            }
        }
        if !gpu_moved {
            if let (Some(p), Some(c)) = (prev.gpu_mem_mib, curr.gpu_mem_mib) {
                if c.saturating_sub(p).saturating_abs() >= _LOG_QUIET_GPU_MIB {
                    gpu_moved = true;
                }
            }
        }
    }
    cpu_busy || gpu_moved
}

// ---------------------------------------------------------------------------
// Datetimes: UTC instants as microseconds since the Unix epoch.
// ---------------------------------------------------------------------------

const MICROS_PER_SEC: i64 = 1_000_000;
const MICROS_PER_DAY: i128 = 86_400 * 1_000_000;
/// `datetime.min` / `datetime.max` (years 1 and 9999) as microseconds since the epoch.
const MIN_MICROS: i128 = -62_135_596_800 * 1_000_000;
const MAX_MICROS: i128 = 253_402_300_799 * 1_000_000 + 999_999;

/// Unix seconds to whole microseconds as `datetime.fromtimestamp(x, UTC)` does: the
/// fraction rounded to the microsecond, ties to even. None when not representable.
fn unix_to_micros(x: f64) -> Option<i64> {
    if !x.is_finite() {
        return None;
    }
    // CPython `_PyTime_ObjectToTimeval`: modf, the fraction times 1e6 rounded, carried.
    let mut secs = x.trunc();
    let mut us = ((x - secs) * 1e6).round_ties_even();
    if us >= 1e6 {
        secs += 1.0;
        us -= 1e6;
    } else if us < 0.0 {
        secs -= 1.0;
        us += 1e6;
    }
    let total = secs as i128 * MICROS_PER_SEC as i128 + us as i128;
    in_datetime_range(total)
}

fn in_datetime_range(us: i128) -> Option<i64> {
    if (MIN_MICROS..=MAX_MICROS).contains(&us) {
        i64::try_from(us).ok()
    } else {
        None
    }
}

/// `dt + timedelta(seconds=secs)`, both as Python computes them: the timedelta takes the
/// integral seconds exactly and the fraction times 1e6 rounded to the microsecond, ties to
/// even. None where Python raises (NaN, a timedelta past 999999999 days, a result outside
/// years 1..9999); the snapshot then shows null.
fn add_seconds(dt_us: i64, secs: f64) -> Option<i64> {
    if !secs.is_finite() {
        return None;
    }
    let int_part = secs.trunc();
    let frac_us = ((secs - int_part) * 1e6).round_ties_even();
    // |secs| beyond ~1e17 overflows the timedelta range anyway; i128 holds it.
    if int_part.abs() > 1e20 {
        return None;
    }
    let delta = int_part as i128 * MICROS_PER_SEC as i128 + frac_us as i128;
    let days = delta.div_euclid(MICROS_PER_DAY);
    if days.abs() > 999_999_999 {
        return None;
    }
    in_datetime_range(dt_us as i128 + delta)
}

/// Python `datetime.isoformat()` of a UTC datetime: `YYYY-MM-DDTHH:MM:SS`, `.ffffff` when
/// the microseconds are not zero, then `+00:00`.
pub(crate) fn isoformat_utc(us: i64) -> String {
    let days = us.div_euclid(MICROS_PER_DAY as i64);
    let rem = us.rem_euclid(MICROS_PER_DAY as i64);
    let (y, mo, d) = civil_from_days(days);
    let secs = rem / MICROS_PER_SEC;
    let micros = rem % MICROS_PER_SEC;
    let mut s = format!(
        "{y:04}-{mo:02}-{d:02}T{:02}:{:02}:{:02}",
        secs / 3600,
        secs / 60 % 60,
        secs % 60
    );
    if micros != 0 {
        let _ = write!(s, ".{micros:06}");
    }
    s.push_str("+00:00");
    s
}

/// The proleptic Gregorian date of a day count since 1970-01-01 (H. Hinnant's
/// `civil_from_days`).
fn civil_from_days(z: i64) -> (i64, i64, i64) {
    let z = z + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    (y, m, d)
}

// ---------------------------------------------------------------------------
// The HTTP body
// ---------------------------------------------------------------------------

/// How one field of the response model is written.
#[derive(Clone, Copy)]
enum Kind {
    Str,
    Float,
    Int,
    Bool,
    DateTime,
    List(&'static [Field]),
    Object(&'static [Field]),
}

/// A model field: its name, its kind and the literal written when the key is absent (the
/// model's default).
type Field = (&'static str, Kind, &'static str);

const VITALS_POINT: &[Field] = &[
    ("t_s", Kind::Float, "null"),
    ("cpu_cores", Kind::Float, "null"),
    ("gpu_mem_mib", Kind::Int, "null"),
];

const VITALS: &[Field] = &[
    ("series", Kind::List(VITALS_POINT), "[]"),
    ("last_log_age_s", Kind::Float, "null"),
    ("last_log_line", Kind::Str, "null"),
    ("log_quiet_normal", Kind::Bool, "false"),
    ("gpu_mem_total_mib", Kind::Int, "null"),
    ("gpu_mem_supported", Kind::Bool, "true"),
];

const STEP: &[Field] = &[
    ("key", Kind::Str, "null"),
    ("label", Kind::Str, "null"),
    ("status", Kind::Str, "null"),
    ("duration_s", Kind::Float, "null"),
    ("elapsed_s", Kind::Float, "null"),
    ("count", Kind::Int, "null"),
    ("total", Kind::Int, "null"),
    ("usual_s", Kind::Float, "null"),
    ("detail", Kind::Str, "null"),
];

/// `LoadProgressOut`, in field order.
const LOAD_PROGRESS: &[Field] = &[
    ("model_id", Kind::Str, "null"),
    ("backend", Kind::Str, "null"),
    ("layout", Kind::Str, "null"),
    ("elapsed_s", Kind::Float, "null"),
    ("state", Kind::Str, "null"),
    ("stalled_for_s", Kind::Float, "null"),
    ("give_up_at", Kind::DateTime, "null"),
    ("reason", Kind::Str, "null"),
    ("hint", Kind::Str, "null"),
    ("usual_total_s", Kind::Float, "null"),
    ("ready_eta", Kind::DateTime, "null"),
    ("current_step", Kind::Str, "null"),
    ("steps", Kind::List(STEP), "[]"),
    ("vitals", Kind::Object(VITALS), "null"),
];

/// The response body FastAPI sends for a [`build_snapshot`] dict:
/// `LoadProgressOut.model_validate(raw).model_dump(mode="json")` through
/// `json.dumps(ensure_ascii=False, allow_nan=False, separators=(",", ":"))`.
///
/// Keys in model field order whatever the input order; datetimes as `...Z` (Pydantic's
/// UTC form of the `+00:00` isoformat); a float field always written as a Python float
/// (`30.0`, `2.5e-06`); strings escaped as Python's `json` does.
pub fn snapshot_wire_json(raw: &Value) -> String {
    let mut out = String::new();
    write_object(&mut out, raw, LOAD_PROGRESS);
    out
}

fn write_object(out: &mut String, v: &Value, fields: &[Field]) {
    out.push('{');
    for (i, (name, kind, default)) in fields.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        write_str(out, name);
        out.push(':');
        match v.get(name) {
            None => out.push_str(default),
            Some(x) => write_value(out, x, *kind),
        }
    }
    out.push('}');
}

fn write_value(out: &mut String, v: &Value, kind: Kind) {
    match (v, kind) {
        (Value::Null, _) => out.push_str("null"),
        (Value::Number(n), Kind::Float) => match n.as_f64() {
            Some(x) => out.push_str(&py_float_repr(x)),
            None => out.push_str("null"),
        },
        (Value::String(s), Kind::DateTime) => {
            let s = s
                .strip_suffix("+00:00")
                .map_or_else(|| s.clone(), |b| format!("{b}Z"));
            write_str(out, &s);
        }
        (Value::Array(items), Kind::List(fields)) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_object(out, item, fields);
            }
            out.push(']');
        }
        (Value::Object(_), Kind::Object(fields)) => write_object(out, v, fields),
        _ => write_plain(out, v),
    }
}

/// A value outside the schema's special cases, as Python's `json.dumps` writes it.
fn write_plain(out: &mut String, v: &Value) {
    match v {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => match (n.as_i64(), n.as_u64(), n.as_f64()) {
            (Some(i), _, _) => {
                let _ = write!(out, "{i}");
            }
            (_, Some(u), _) => {
                let _ = write!(out, "{u}");
            }
            (_, _, Some(x)) => out.push_str(&py_float_repr(x)),
            _ => out.push_str("null"),
        },
        Value::String(s) => write_str(out, s),
        Value::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_plain(out, item);
            }
            out.push(']');
        }
        Value::Object(m) => {
            out.push('{');
            for (i, (k, x)) in m.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_str(out, k);
                out.push(':');
                write_plain(out, x);
            }
            out.push('}');
        }
    }
}

/// A JSON string as Python's `json.dumps(..., ensure_ascii=False)`: `"` `\` and the
/// control characters below U+0020 escaped (`\n` `\r` `\t` `\b` `\f`, else `\u00XX`),
/// everything else as is.
fn write_str(out: &mut String, s: &str) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// Python's `repr(float)`: the shortest digits that round-trip, positional when the
/// decimal exponent is in -4..16 (always with a fraction, `30.0`), else scientific with a
/// signed exponent of at least two digits (`2.5e-06`, `1e+16`).
///
/// Finite only: its callers read the `f64` of a `serde_json::Number`, which is never NaN
/// or infinite (see [`float`]).
pub(crate) fn py_float_repr(x: f64) -> String {
    assert!(
        x.is_finite(),
        "unreachable: a serde_json Number is finite ({x})"
    );
    // Rust's `{:e}` writes the shortest round-trip digits: "-1.2345e3", "0e0".
    let sci = format!("{x:e}");
    let (mantissa, exp) = sci.split_once('e').expect("{:e} has an exponent");
    let exp: i32 = exp.parse().expect("{:e} exponent");
    let neg = mantissa.starts_with('-');
    let digits: String = mantissa
        .trim_start_matches('-')
        .chars()
        .filter(|c| *c != '.')
        .collect();
    let mut s = String::new();
    if neg {
        s.push('-');
    }
    if !(-4..16).contains(&exp) {
        s.push_str(&digits[..1]);
        if digits.len() > 1 {
            s.push('.');
            s.push_str(&digits[1..]);
        }
        let _ = write!(
            s,
            "e{}{:02}",
            if exp < 0 { '-' } else { '+' },
            exp.unsigned_abs()
        );
    } else if exp >= 0 {
        let point = exp as usize + 1;
        if digits.len() <= point {
            s.push_str(&digits);
            s.push_str(&"0".repeat(point - digits.len()));
            s.push_str(".0");
        } else {
            s.push_str(&digits[..point]);
            s.push('.');
            s.push_str(&digits[point..]);
        }
    } else {
        s.push_str("0.");
        s.push_str(&"0".repeat((-exp - 1) as usize));
        s.push_str(&digits);
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::load::policy::{evaluate, StallPolicy};

    #[test]
    fn float_repr_matches_python() {
        for (x, want) in [
            (0.0, "0.0"),
            (-0.0, "-0.0"),
            (30.0, "30.0"),
            (0.1 + 0.2, "0.30000000000000004"),
            (2.5e-6, "2.5e-06"),
            (1e-7, "1e-07"),
            (1e-4, "0.0001"),
            (1e-5, "1e-05"),
            (0.00012345, "0.00012345"),
            (1e15, "1000000000000000.0"),
            (1e16, "1e+16"),
            (1.2345678901234568e17, "1.2345678901234568e+17"),
            (-1.5e300, "-1.5e+300"),
            (5e-324, "5e-324"),
            (12345.6789015, "12345.6789015"),
        ] {
            assert_eq!(py_float_repr(x), want, "{x:?}");
        }
    }

    #[test]
    fn non_finite_floats_are_null() {
        for x in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(float(x), Value::Null, "{x}");
            assert_eq!(opt_float(Some(x)), Value::Null, "{x}");
            let mut out = String::new();
            write_value(&mut out, &float(x), Kind::Float);
            assert_eq!(out, "null", "{x}");
        }
    }

    #[test]
    fn isoformat_and_timedelta_rounding() {
        let base = unix_to_micros(1_796_724_000.25).unwrap();
        assert_eq!(isoformat_utc(base), "2026-12-08T10:00:00.250000+00:00");
        // Values from CPython 3.12 (timedelta(seconds=x) rounds the fraction, ties even).
        let at = |s: f64| isoformat_utc(add_seconds(base, s).unwrap());
        assert_eq!(at(1.0000005), "2026-12-08T10:00:01.250001+00:00");
        assert_eq!(at(0.4999995), "2026-12-08T10:00:00.750000+00:00");
        assert_eq!(at(2.5e-6), "2026-12-08T10:00:00.250002+00:00");
        assert_eq!(at(1e-7), "2026-12-08T10:00:00.250000+00:00");
        assert_eq!(isoformat_utc(0), "1970-01-01T00:00:00+00:00");
        assert_eq!(isoformat_utc(-1), "1969-12-31T23:59:59.999999+00:00");
        assert_eq!(
            isoformat_utc(951_782_400 * MICROS_PER_SEC),
            "2000-02-29T00:00:00+00:00"
        );
        // Out of datetime's range: null, as the Python's except.
        assert_eq!(add_seconds(base, f64::NAN), None);
        assert_eq!(add_seconds(base, 1e300), None);
        assert_eq!(add_seconds(base, 1e12), None);
    }

    #[test]
    fn wire_escapes_like_python_json() {
        let mut s = String::new();
        write_str(&mut s, "a\"b\\c\nd\u{1}\u{7f}é…\u{2028}");
        assert_eq!(s, "\"a\\\"b\\\\c\\nd\\u0001\u{7f}é…\u{2028}\"");
    }

    /// The `pending` status of a started, not-done step while an earlier one runs
    /// (snapshot.py's `elif this_started and found_running`). No event sequence reaches
    /// it (a later step starting closes every earlier one), so the state is set by hand.
    /// Expected values from CPython 3.12 running the real snapshot.py on the same state
    /// (the `_steps` fields set directly); see the Task 3 report.
    #[test]
    fn pending_step_with_elapsed_while_an_earlier_step_runs() {
        let mut t = LoadTracker::new("m1", 1, "vllm", 100.0, 1_796_724_000.0);
        t.force_step_for_test(Step::Start, Some(100.0), Some(105.0), true);
        t.force_step_for_test(Step::Weights, Some(105.0), Some(110.0), true);
        t.force_step_for_test(Step::Compile, Some(110.0), None, true);
        t.force_step_for_test(Step::Kv, Some(115.5), None, true);
        let now = 130.25;
        let now_wall = 1_796_724_030.25;
        let policy = StallPolicy {
            warn_s: 10.0,
            give_up_s: 1200.0,
            max_s: 7200.0,
        };
        let verdict = evaluate(&t, now, &policy);
        for (v, state, running, give_up_at) in [
            (None, "progressing", "running", Value::Null),
            (
                Some(&verdict),
                "stalled",
                "stalled",
                Value::from("2026-12-08T10:20:15.500000+00:00"),
            ),
        ] {
            let snap = build_snapshot(&t, v, now, None, None, now_wall);
            assert_eq!(snap["state"], state);
            assert_eq!(snap["current_step"], "Size KV cache");
            assert_eq!(snap["give_up_at"], give_up_at);
            let got: Vec<Value> = snap["steps"]
                .as_array()
                .unwrap()
                .iter()
                .map(|s| {
                    serde_json::json!([s["key"], s["status"], s["duration_s"], s["elapsed_s"]])
                })
                .collect();
            let want = serde_json::json!([
                ["START", "done", 5.0, null],
                ["WEIGHTS", "done", 5.0, null],
                ["COMPILE", running, null, 20.25],
                ["KV", "pending", null, 14.75],
                ["TUNE", "pending", null, null],
                ["GRAPHS", "pending", null, null],
                ["WARMUP", "pending", null, null],
            ]);
            assert_eq!(Value::Array(got), want, "{state}");
        }
    }
}
