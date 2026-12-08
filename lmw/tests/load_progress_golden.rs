//! The golden vectors of `tests/fixtures/load_progress/expected/{parse,tracker}` (recorded
//! from the Python `app/runtime/load_progress/{parse,tracker}.py` by `generate.py`), run
//! against `lmw::engine::load`.
//!
//! - `parse/<log>.json`: the log split into lines, every stored line's events, and no
//!   events on any line that is not stored.
//! - `parse/cases.json`: the hand-written chunks, their split and both grammars.
//! - `tracker/<log>.json`: the line-by-line replay with its schedule; the state after every
//!   line with events (`checkpoints`), at every tick and at the end.
//!   Every tick and the end also check the verdict (`policy::evaluate`) and the snapshot
//!   (`snapshot::build_snapshot`, its raw dict and its HTTP wire bytes).
//! - `policy/cases.json`: the tracker state after the ops and the verdict.
//! - `policy/fatal_verdict.json`: the watcher's fatal (MLX fail-fast) give-up verdict.
//! - `snapshot/cases.json`: the tracker state after the ops, the verdict and the snapshot
//!   (raw dict, HTTP wire bytes; the Pydantic JSON differs from the wire only in float
//!   text, so it is compared parsed).
//! - `replay_in_random_chunks_equals_whole`: Review Focus 1.
//!
//! Floats are compared exactly: the tracker only copies the clock values it is given and
//! subtracts them (`ended_at - started_at`), the same IEEE operations as the Python, and the
//! expected files are parsed with serde_json's `float_roundtrip` (enabled for the crate itself),
//! so a value parses to the very `f64` Python wrote.

use std::collections::HashMap;
use std::path::PathBuf;

use lmw::engine::load::diagnose::mlx::fatal_load_line;
use lmw::engine::load::parse::{
    parse_llamacpp_line, parse_vllm_line, split_log_chunk, LogEvent, Step, VLLM_STEPS,
};
use lmw::engine::load::policy::{evaluate, StallPolicy, Verdict, VerdictState};
use lmw::engine::load::snapshot::{build_snapshot, snapshot_wire_json};
use lmw::engine::load::tracker::{LoadTracker, VitalsSample};
use serde_json::{json, Map, Value};

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../tests/fixtures")
}

fn read(rel: &str) -> Value {
    let path = root().join("load_progress/expected").join(rel);
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path:?}: {e}"));
    serde_json::from_str(&text).unwrap()
}

/// The log as the generator read it: bytes decoded UTF-8 with replacement.
fn log_text(name: &str) -> String {
    let bytes = std::fs::read(root().join("engine_logs").join(name)).unwrap();
    String::from_utf8_lossy(&bytes).into_owned()
}

const LOGS: [&str; 5] = [
    "llamacpp-b10731.synthetic",
    "vllm-0.26.0-dp3-tp2-fp8",
    "vllm-0.26.0-tp8-glm52-nvfp4-b300",
    "vllm-0.32.0-dp3-tp2-fp8",
    "vllm-0.32.0-tp8-glm52-nvfp4-b300",
];

/// Same rule as the watcher: everything but llama.cpp uses the vLLM grammar.
fn grammar(backend: &str) -> fn(&str) -> Vec<LogEvent> {
    if backend == "llamacpp" {
        parse_llamacpp_line
    } else {
        parse_vllm_line
    }
}

fn event_json(e: &LogEvent) -> Value {
    json!({
        "replica": e.replica,
        "kind": e.kind.as_str(),
        "step": e.step.map(Step::key),
        "count": e.count,
        "total": e.total,
        "text": e.text,
        "dp_size": e.dp_size,
    })
}

fn events_json(evs: &[LogEvent]) -> Value {
    Value::Array(evs.iter().map(event_json).collect())
}

/// The first place where `got` and `want` differ, as a path, or None. Numbers compare by
/// kind and value (an int never equals a float, as in the JSON Python wrote).
fn diff(path: &str, got: &Value, want: &Value) -> Option<String> {
    match (got, want) {
        (Value::Object(a), Value::Object(b)) => {
            let mut keys: Vec<&String> = a.keys().chain(b.keys()).collect();
            keys.sort();
            keys.dedup();
            keys.into_iter().find_map(|k| match (a.get(k), b.get(k)) {
                (Some(x), Some(y)) => diff(&format!("{path}.{k}"), x, y),
                _ => Some(format!("{path}.{k}: key in only one side")),
            })
        }
        (Value::Array(a), Value::Array(b)) => {
            if a.len() != b.len() {
                return Some(format!("{path}: len {} != {}", a.len(), b.len()));
            }
            a.iter()
                .zip(b)
                .enumerate()
                .find_map(|(i, (x, y))| diff(&format!("{path}[{i}]"), x, y))
        }
        _ if got == want => None,
        _ => Some(format!("{path}: got {got} want {want}")),
    }
}

fn assert_same(ctx: &str, got: &Value, want: &Value) {
    if let Some(d) = diff("", got, want) {
        panic!("{ctx}: {d}");
    }
}

fn opt_f64(v: &Value) -> Option<f64> {
    v.as_f64()
}

fn opt_i64(v: &Value) -> Option<i64> {
    if v.is_null() {
        None
    } else {
        Some(v.as_i64().unwrap_or_else(|| panic!("not an int: {v}")))
    }
}

fn new_tracker(init: &Value) -> LoadTracker {
    let mut t = LoadTracker::new(
        init["model_id"].as_str().unwrap(),
        init["generation"].as_i64().unwrap(),
        init["backend"].as_str().unwrap(),
        init["started_at"].as_f64().unwrap(),
        init["started_wall"]["unix"].as_f64().unwrap(),
    );
    if let Some(dp) = opt_i64(&init["dp_size"]) {
        t = t.with_dp_size(dp);
    }
    t.gpu_mem_total_mib = opt_i64(&init["gpu_mem_total_mib"]);
    t.gpu_mem_supported = init["gpu_mem_supported"].as_bool().unwrap();
    t
}

fn vitals(v: &Value) -> VitalsSample {
    VitalsSample {
        at: v["at"].as_f64().unwrap(),
        cpu_seconds: opt_f64(&v["cpu_seconds"]),
        gpu_mem_mib: opt_i64(&v["gpu_mem_mib"]),
        read_bytes: opt_i64(&v["read_bytes"]),
    }
}

fn step_durations_json(t: &LoadTracker) -> Value {
    let mut m = Map::new();
    for (s, d) in t.step_durations() {
        m.insert(s.key().into(), json!(d));
    }
    Value::Object(m)
}

fn counter_progress_json(t: &LoadTracker) -> Value {
    let mut m = Map::new();
    for s in VLLM_STEPS {
        let v = t.counter_progress(s).map(|(c, n)| json!([c, n]));
        m.insert(s.key().into(), v.unwrap_or(Value::Null));
    }
    Value::Object(m)
}

fn tune_detail_json(t: &LoadTracker) -> Value {
    t.tune_detail()
        .map(|(op, n)| json!([op, n]))
        .unwrap_or(Value::Null)
}

fn last_progress_json(t: &LoadTracker) -> Value {
    json!({
        "with_cpu": t.last_progress_at(true),
        "without_cpu": t.last_progress_at(false),
    })
}

/// The generator's `_tracker_state`.
fn tracker_state(t: &LoadTracker) -> Value {
    let mut steps = Map::new();
    for s in VLLM_STEPS {
        steps.insert(
            s.key().into(),
            json!({
                "started_at": t.step_start_at(s),
                "ended_at": t.step_end_at(s),
                "started": t.is_step_started(s),
                "done": t.is_step_done(s),
            }),
        );
    }
    json!({
        "step_durations": step_durations_json(t),
        "counter_progress": counter_progress_json(t),
        "tune_detail": tune_detail_json(t),
        "is_done": t.is_done(),
        "dp_size": t.dp_size(),
        "last_progress_at": last_progress_json(t),
        "steps": steps,
        "last_log_at": t.last_log_at,
        "last_log_line": t.last_log_line,
    })
}

/// A checkpoint as the generator records it after a line with events.
fn checkpoint(t: &LoadTracker, line_index: usize, now: f64) -> Value {
    json!({
        "line_index": line_index,
        "now": now,
        "step_durations": step_durations_json(t),
        "counter_progress": counter_progress_json(t),
        "tune_detail": tune_detail_json(t),
        "dp_size": t.dp_size(),
        "last_progress_at": last_progress_json(t),
    })
}

// ---------------------------------------------------------------------------
// parse
// ---------------------------------------------------------------------------

#[test]
fn parse_golden_logs() {
    for stem in LOGS {
        let want = read(&format!("parse/{stem}.json"));
        let text = log_text(want["log"].as_str().unwrap());
        let lines = split_log_chunk(&text);
        assert_eq!(
            lines.len() as u64,
            want["line_count"].as_u64().unwrap(),
            "{stem}"
        );
        let parse = grammar(want["backend"].as_str().unwrap());
        let stored = want["lines"].as_array().unwrap();
        let mut next = stored.iter().peekable();
        let mut event_lines = 0u64;
        for (i, line) in lines.iter().enumerate() {
            let evs = parse(line);
            if !evs.is_empty() {
                event_lines += 1;
            }
            match next.peek() {
                Some(s) if s["index"].as_u64() == Some(i as u64) => {
                    assert_eq!(*line, s["line"].as_str().unwrap(), "{stem} line {i}");
                    assert_same(
                        &format!("{stem} line {i}"),
                        &events_json(&evs),
                        &s["events"],
                    );
                    next.next();
                }
                _ => assert!(evs.is_empty(), "{stem} line {i} not stored but has events"),
            }
        }
        assert!(next.next().is_none(), "{stem}: stored lines left over");
        assert_eq!(
            event_lines,
            want["event_line_count"].as_u64().unwrap(),
            "{stem}"
        );
    }
}

#[test]
fn parse_golden_cases() {
    let want = read("parse/cases.json");
    for case in want["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let split = split_log_chunk(case["chunk"].as_str().unwrap());
        let split_json = json!(split);
        assert_same(&format!("{name} split"), &split_json, &case["split"]);
        for (i, l) in case["lines"].as_array().unwrap().iter().enumerate() {
            let line = l["line"].as_str().unwrap();
            let ctx = format!("{name} line {i}");
            assert_same(&ctx, &events_json(&parse_vllm_line(line)), &l["vllm"]);
            assert_same(
                &ctx,
                &events_json(&parse_llamacpp_line(line)),
                &l["llamacpp"],
            );
        }
    }
}

// ---------------------------------------------------------------------------
// tracker
// ---------------------------------------------------------------------------

/// Feeds lines `fed..until` one by one at `i * line_dt`, checking each checkpoint.
struct Replay<'a> {
    lines: Vec<&'a str>,
    parse: fn(&str) -> Vec<LogEvent>,
    line_dt: f64,
    fed: usize,
}

impl Replay<'_> {
    fn feed_to(
        &mut self,
        t: &mut LoadTracker,
        until: usize,
        mut on_events: impl FnMut(&LoadTracker, usize, f64),
    ) {
        while self.fed < until {
            let now = self.fed as f64 * self.line_dt;
            let line = self.lines[self.fed];
            let evs = (self.parse)(line);
            t.feed(&evs, now, line);
            if !evs.is_empty() {
                on_events(t, self.fed, now);
            }
            self.fed += 1;
        }
    }
}

/// What a replay needs to evaluate and snapshot: the file's policy and usual times.
struct Inputs {
    policy: StallPolicy,
    usual_total_s: Option<f64>,
    usual_steps: Option<HashMap<Step, f64>>,
}

impl Inputs {
    fn of(file: &Value) -> Inputs {
        Inputs {
            policy: policy(&file["policy"]),
            usual_total_s: opt_f64(&file["usual_total_s"]),
            usual_steps: usual_steps(&file["usual_steps"]),
        }
    }

    /// Checks `want`'s `verdict` and `snapshot` at `now` / `now_wall`.
    fn check(&self, t: &LoadTracker, now: f64, want: &Value, ctx: &str) {
        let v = evaluate(t, now, &self.policy);
        assert_same(
            &format!("{ctx} verdict"),
            &verdict_json(&v),
            &want["verdict"],
        );
        let now_wall = want["now_wall"]["unix"].as_f64().unwrap();
        let snap = build_snapshot(
            t,
            Some(&v),
            now,
            self.usual_total_s,
            self.usual_steps.as_ref(),
            now_wall,
        );
        check_snapshot(&snap, &want["snapshot"], ctx);
    }
}

/// Runs one schedule item (tick, warmup, done) and checks what the golden recorded.
fn run_item(t: &mut LoadTracker, item: &Value, inputs: &Inputs, ctx: &str) {
    let at = item["at"].as_f64().unwrap();
    match item["kind"].as_str().unwrap() {
        "tick" => {
            if !item["vitals_added"].is_null() {
                t.add_vitals(vitals(&item["vitals_added"]));
            }
            assert_same(
                &format!("{ctx} tick {at}"),
                &tracker_state(t),
                &item["state"],
            );
            inputs.check(t, at, item, &format!("{ctx} tick {at}"));
        }
        "warmup" => {
            t.mark_warmup_started(at);
            assert_eq!(t.is_done(), item["is_done"].as_bool().unwrap(), "{ctx}");
        }
        "done" => {
            t.mark_done(at);
            assert_eq!(t.is_done(), item["is_done"].as_bool().unwrap(), "{ctx}");
        }
        k => panic!("unknown schedule item {k}"),
    }
}

#[test]
fn tracker_golden_replays() {
    for stem in LOGS {
        let want = read(&format!("tracker/{stem}.json"));
        let text = log_text(want["log"].as_str().unwrap());
        let inputs = Inputs::of(&want);
        let mut t = new_tracker(&want["init"]);
        let mut r = Replay {
            lines: split_log_chunk(&text),
            parse: grammar(want["init"]["backend"].as_str().unwrap()),
            line_dt: want["line_dt_s"].as_f64().unwrap(),
            fed: 0,
        };
        assert_eq!(r.lines.len() as u64, want["line_count"].as_u64().unwrap());
        let mut cps = want["checkpoints"].as_array().unwrap().iter();
        let mut check = |t: &LoadTracker, i: usize, now: f64| {
            let cp = cps
                .next()
                .unwrap_or_else(|| panic!("{stem}: extra checkpoint {i}"));
            assert_same(
                &format!("{stem} checkpoint {i}"),
                &checkpoint(t, i, now),
                cp,
            );
        };
        for item in want["schedule"].as_array().unwrap() {
            let before = item["lines_fed_before"].as_u64().unwrap() as usize;
            r.feed_to(&mut t, before, &mut check);
            run_item(&mut t, item, &inputs, stem);
        }
        let n = r.lines.len();
        r.feed_to(&mut t, n, &mut check);
        drop(check);
        assert!(cps.next().is_none(), "{stem}: checkpoints left over");
        assert_same(
            &format!("{stem} final"),
            &tracker_state(&t),
            &want["final"]["state"],
        );
        let fin = &want["final"];
        inputs.check(
            &t,
            fin["now"].as_f64().unwrap(),
            fin,
            &format!("{stem} final"),
        );
    }
}

/// The ops of `policy/cases.json` and `snapshot/cases.json` (the generator's `_apply_ops`).
fn apply_ops(t: &mut LoadTracker, ops: &Value) {
    let parse = grammar(&t.backend.clone());
    for op in ops.as_array().unwrap() {
        match op["op"].as_str().unwrap() {
            "feed" => {
                let line = op["line"].as_str().unwrap();
                t.feed(&parse(line), op["now"].as_f64().unwrap(), line);
            }
            "feed_chunk" => {
                let mut events = Vec::new();
                let mut last = "";
                for line in split_log_chunk(op["chunk"].as_str().unwrap()) {
                    events.extend(parse(line));
                    last = line;
                }
                t.feed(&events, op["now"].as_f64().unwrap(), last);
            }
            "vitals" => t.add_vitals(vitals(op)),
            "warmup" => t.mark_warmup_started(op["now"].as_f64().unwrap()),
            "done" => t.mark_done(op["now"].as_f64().unwrap()),
            k => panic!("unknown op {k}"),
        }
    }
}

/// The hand-written cases of a file, checked against the count the generator wrote (so an
/// empty or truncated list cannot pass silently).
fn cases(file: &str) -> Vec<Value> {
    let want = read(file);
    let cases = want["cases"].as_array().unwrap().clone();
    let expected = match file {
        "policy/cases.json" => 27,
        "snapshot/cases.json" => 35,
        _ => panic!("no expected count for {file}"),
    };
    assert_eq!(cases.len(), expected, "{file}: case count");
    cases
}

#[test]
fn tracker_state_of_policy_and_snapshot_cases() {
    for file in ["policy/cases.json", "snapshot/cases.json"] {
        for case in &cases(file) {
            let name = case["name"].as_str().unwrap();
            let mut t = new_tracker(&case["init"]);
            apply_ops(&mut t, &case["ops"]);
            assert_same(
                &format!("{file} {name}"),
                &tracker_state(&t),
                &case["tracker_state"],
            );
        }
    }
}

// ---------------------------------------------------------------------------
// policy and snapshot
// ---------------------------------------------------------------------------

fn policy(v: &Value) -> StallPolicy {
    StallPolicy {
        warn_s: v["warn_s"].as_f64().unwrap(),
        give_up_s: v["give_up_s"].as_f64().unwrap(),
        max_s: v["max_s"].as_f64().unwrap(),
    }
}

/// The `usual_steps` argument as the route passes it: None, or the tracker's `usual`.
fn usual_steps(v: &Value) -> Option<HashMap<Step, f64>> {
    v.as_object().map(|m| {
        m.iter()
            .map(|(k, x)| {
                let step = Step::from_key(k).unwrap_or_else(|| panic!("step key {k}"));
                (step, x.as_f64().unwrap())
            })
            .collect()
    })
}

fn verdict_json(v: &Verdict) -> Value {
    json!({
        "state": v.state.as_str(),
        "stalled_for_s": v.stalled_for_s,
        "give_up_at_s": v.give_up_at_s,
        "reason": v.reason,
        "hint": v.hint,
        "fatal": v.fatal,
    })
}

fn verdict_of(v: &Value) -> Verdict {
    let state = match v["state"].as_str().unwrap() {
        "progressing" => VerdictState::Progressing,
        "stalled" => VerdictState::Stalled,
        "give_up" => VerdictState::GiveUp,
        s => panic!("unknown state {s}"),
    };
    Verdict {
        state,
        stalled_for_s: v["stalled_for_s"].as_f64().unwrap(),
        give_up_at_s: v["give_up_at_s"].as_f64().unwrap(),
        reason: v["reason"].as_str().map(str::to_string),
        hint: v["hint"].as_str().map(str::to_string),
        fatal: v["fatal"].as_bool().unwrap(),
    }
}

/// The snapshot against `{raw, wire_pydantic_json, wire_http}`: the raw dict exactly, the
/// wire bytes exactly (built from our raw and from the recorded raw), and the Pydantic JSON
/// parsed (it differs from the wire only in how floats are written).
fn check_snapshot(got: &Value, want: &Value, ctx: &str) {
    assert_same(&format!("{ctx} raw"), got, &want["raw"]);
    let wire = want["wire_http"].as_str().unwrap();
    assert_eq!(snapshot_wire_json(got), wire, "{ctx} wire_http");
    assert_eq!(
        snapshot_wire_json(&want["raw"]),
        wire,
        "{ctx} wire_http from the recorded raw"
    );
    let pydantic: Value =
        serde_json::from_str(want["wire_pydantic_json"].as_str().unwrap()).unwrap();
    let ours: Value = serde_json::from_str(&snapshot_wire_json(got)).unwrap();
    assert_same(&format!("{ctx} wire_pydantic_json"), &ours, &pydantic);
}

#[test]
fn policy_golden_cases() {
    for case in &cases("policy/cases.json") {
        let name = case["name"].as_str().unwrap();
        let mut t = new_tracker(&case["init"]);
        apply_ops(&mut t, &case["ops"]);
        let v = evaluate(&t, case["now"].as_f64().unwrap(), &policy(&case["policy"]));
        assert_same(name, &verdict_json(&v), &case["verdict"]);
    }
}

#[test]
fn snapshot_golden_cases() {
    for case in &cases("snapshot/cases.json") {
        let name = case["name"].as_str().unwrap();
        let mut t = new_tracker(&case["init"]);
        apply_ops(&mut t, &case["ops"]);
        let now = case["now"].as_f64().unwrap();
        let input = &case["verdict_input"];
        let verdict = if input.is_null() {
            None
        } else if !input["policy"].is_null() {
            Some(evaluate(&t, now, &policy(&input["policy"])))
        } else {
            Some(verdict_of(&input["explicit"]))
        };
        let want_verdict = verdict.as_ref().map(verdict_json).unwrap_or(Value::Null);
        assert_same(&format!("{name} verdict"), &want_verdict, &case["verdict"]);
        let snap = build_snapshot(
            &t,
            verdict.as_ref(),
            now,
            opt_f64(&case["usual_total_s"]),
            usual_steps(&case["usual_steps"]).as_ref(),
            case["now_wall"]["unix"].as_f64().unwrap(),
        );
        check_snapshot(&snap, &case["snapshot"], name);
    }
}

// ---------------------------------------------------------------------------
// Review Focus 1
// ---------------------------------------------------------------------------

/// xorshift64*: a fixed-seed PRNG, so the chunking is the same on every run.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

/// The state that does not depend on the clock: which steps started and ended, the
/// counters, the TUNE detail, dp_size, done and the last line.
fn clockless(state: &Value) -> Value {
    let mut steps = Map::new();
    for (k, v) in state["steps"].as_object().unwrap() {
        steps.insert(
            k.clone(),
            json!({"started": v["started"], "done": v["done"]}),
        );
    }
    // Sorted: the expected file's keys are sorted, the computed ones are in step order.
    let mut durations: Vec<&String> = state["step_durations"]
        .as_object()
        .unwrap()
        .keys()
        .collect();
    durations.sort();
    json!({
        "steps": steps,
        "has_duration": durations,
        "counter_progress": state["counter_progress"],
        "tune_detail": state["tune_detail"],
        "dp_size": state["dp_size"],
        "is_done": state["is_done"],
        "last_log_line": state["last_log_line"],
    })
}

/// The whole log's lines are grouped into random chunks (cut at the schedule's points too)
/// and each chunk is written as the follower would return it: the lines joined by `\n`,
/// `\r\n` or `\r`, with or without a trailing separator. Splitting a chunk gives back its
/// lines exactly, so:
/// - fed one line at a time at the line's own clock, the end state equals the stored one
///   exactly;
/// - fed the watcher's way (one `feed` per chunk at the chunk's last line's clock), the
///   clock-free part of the end state equals the stored one.
#[test]
fn replay_in_random_chunks_equals_whole() {
    const SEPS: [&str; 3] = ["\n", "\r\n", "\r"];
    for (n, stem) in LOGS.iter().enumerate() {
        let want = read(&format!("tracker/{stem}.json"));
        let text = log_text(want["log"].as_str().unwrap());
        let lines = split_log_chunk(&text);
        let parse = grammar(want["init"]["backend"].as_str().unwrap());
        let line_dt = want["line_dt_s"].as_f64().unwrap();
        let schedule = want["schedule"].as_array().unwrap();
        let final_state = &want["final"]["state"];
        for seed in 1..=4u64 {
            let mut rng = Rng(0x9e37_79b9_7f4a_7c15 ^ (seed * 1000 + n as u64));
            let mut whole = new_tracker(&want["init"]);
            let mut watcher = new_tracker(&want["init"]);
            let mut fed = 0usize;
            let mut items = schedule.iter().peekable();
            while fed < lines.len() || items.peek().is_some() {
                // Schedule items due before line `fed` run first, on both trackers.
                while let Some(item) =
                    items.next_if(|i| i["lines_fed_before"].as_u64() == Some(fed as u64))
                {
                    run_item_quiet(&mut whole, item);
                    run_item_quiet(&mut watcher, item);
                }
                if fed == lines.len() {
                    assert!(items.peek().is_none(), "{stem}: schedule past the end");
                    break;
                }
                let next_item = items
                    .peek()
                    .map(|i| i["lines_fed_before"].as_u64().unwrap() as usize)
                    .unwrap_or(lines.len());
                let room = next_item - fed;
                let size = 1 + rng.below(40.min(room as u64)) as usize;
                let group = &lines[fed..fed + size];
                let sep = SEPS[rng.below(3) as usize];
                let mut chunk = group.join(sep);
                if rng.below(2) == 1 {
                    chunk.push_str(sep);
                }
                let got = split_log_chunk(&chunk);
                assert_eq!(got, group, "{stem} seed {seed}: chunk at line {fed}");

                let mut events = Vec::new();
                let mut last = "";
                for (k, line) in got.iter().enumerate() {
                    let evs = parse(line);
                    whole.feed(&evs, (fed + k) as f64 * line_dt, line);
                    events.extend(evs);
                    last = line;
                }
                watcher.feed(&events, (fed + size - 1) as f64 * line_dt, last);
                fed += size;
            }
            let ctx = format!("{stem} seed {seed}");
            assert_same(&ctx, &tracker_state(&whole), final_state);
            assert_same(
                &format!("{ctx} watcher form"),
                &clockless(&tracker_state(&watcher)),
                &clockless(final_state),
            );
        }
    }
}

fn run_item_quiet(t: &mut LoadTracker, item: &Value) {
    let at = item["at"].as_f64().unwrap();
    match item["kind"].as_str().unwrap() {
        "tick" if !item["vitals_added"].is_null() => t.add_vitals(vitals(&item["vitals_added"])),
        "tick" => {}
        "warmup" => t.mark_warmup_started(at),
        "done" => t.mark_done(at),
        k => panic!("unknown schedule item {k}"),
    }
}

/// `policy/fatal_verdict.json`: the watcher's fatal give-up, recorded from the real
/// `watch_load`. The watcher splits the read (`split_log_chunk`) and quotes the first line
/// the MLX fatal-line grammar accepts; the verdict is [`Verdict::fatal_give_up`].
#[test]
fn fatal_give_up_verdict() {
    let want = read("policy/fatal_verdict.json");
    let cases = want["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 7, "policy/fatal_verdict.json: case count");
    for case in cases {
        let name = case["name"].as_str().unwrap();
        let t = new_tracker(&case["init"]);
        let fatal = split_log_chunk(case["chunk"].as_str().unwrap())
            .into_iter()
            .find_map(fatal_load_line)
            .unwrap_or_else(|| panic!("{name}: no fatal line"));
        let v = Verdict::fatal_give_up(&t, case["now"].as_f64().unwrap(), &fatal);
        assert_same(name, &verdict_json(&v), &case["verdict"]);
    }
}
