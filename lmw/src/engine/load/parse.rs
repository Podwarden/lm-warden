//! Engine (vLLM, llama.cpp) load logs into [`LogEvent`] records: a port of
//! `app/runtime/load_progress/parse.py`, same names, same rules, same order.
//!
//! The parser is total: it never panics for any `&str`. [`split_log_chunk`] breaks a raw
//! chunk into lines first, because vLLM interleaves tqdm bars (`\r`-separated) and
//! `(Worker_TPn pid=…)` / `(EngineCore_DPn pid=…)` prefixes on one physical line.
//!
//! Python `re` semantics kept by hand where Rust's `regex` differs:
//! - `\s` on a `str` pattern is `str.isspace()`, which also takes `\x1c`–`\x1f`; Rust's
//!   `\s` (Unicode `White_Space`) does not, so every `\s` here is `{S}` (see `pyre`).
//! - `$` without `re.M` also matches before one trailing `\n`; here `\n?$`.
//! - `\d` is Unicode `Nd` in both, and Python's `int()` reads any `Nd` digit, so
//!   `pyre::py_int` does too.
//! - the split before a prefix is a lookahead in Python, done by hand in
//!   [`split_log_chunk`] (Rust's `regex` has no lookaround).

use std::sync::OnceLock;

use regex::Regex;

use super::pyre::{py_int, py_isspace, py_re, word_ends};

/// A named phase of model load, shared across engine backends. The key is the one the
/// step checklist and the UI label map use.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Step {
    Start,
    Weights,
    Compile,
    Kv,
    Tune,
    Graphs,
    Warmup,
}

impl Step {
    /// The Python enum value (`"START"`, `"WEIGHTS"`, ...).
    pub fn key(self) -> &'static str {
        match self {
            Step::Start => "START",
            Step::Weights => "WEIGHTS",
            Step::Compile => "COMPILE",
            Step::Kv => "KV",
            Step::Tune => "TUNE",
            Step::Graphs => "GRAPHS",
            Step::Warmup => "WARMUP",
        }
    }

    /// The UI label (`STEP_LABELS`).
    pub fn label(self) -> &'static str {
        match self {
            Step::Start => "Start engine",
            Step::Weights => "Load weights",
            Step::Compile => "Compile kernels",
            Step::Kv => "Size KV cache",
            Step::Tune => "Tune kernels",
            Step::Graphs => "Capture CUDA graphs",
            Step::Warmup => "Warm-up request",
        }
    }

    /// The step whose [`Step::key`] is `key`.
    pub fn from_key(key: &str) -> Option<Step> {
        VLLM_STEPS.into_iter().find(|s| s.key() == key)
    }
}

pub const VLLM_STEPS: [Step; 7] = [
    Step::Start,
    Step::Weights,
    Step::Compile,
    Step::Kv,
    Step::Tune,
    Step::Graphs,
    Step::Warmup,
];

pub const LLAMACPP_STEPS: [Step; 3] = [Step::Start, Step::Weights, Step::Warmup];

/// `EventKind` of the Python (`Literal[...]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EventKind {
    StepStart,
    StepEnd,
    Counter,
    EngineReady,
    Layout,
}

impl EventKind {
    pub fn as_str(self) -> &'static str {
        match self {
            EventKind::StepStart => "step_start",
            EventKind::StepEnd => "step_end",
            EventKind::Counter => "counter",
            EventKind::EngineReady => "engine_ready",
            EventKind::Layout => "layout",
        }
    }
}

/// One event parsed from an engine load log line.
///
/// `replica` is the raw source process id: the vLLM prefix without `pid=…`, plus `:pid`
/// for Worker lines (`"EngineCore_DP0"`, `"EngineCore"`, `"Worker_TP0:931964"`,
/// `"APIServer"`, `"ApiServer_1"`, `"MainProcess"`, `""` when unprefixed). `dp_size` is set
/// only on `layout` events.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LogEvent {
    pub replica: String,
    pub kind: EventKind,
    pub step: Option<Step>,
    pub count: Option<i64>,
    pub total: Option<i64>,
    pub text: String,
    pub dp_size: Option<i64>,
}

impl LogEvent {
    fn new(replica: &str, kind: EventKind, step: Option<Step>, text: &str) -> LogEvent {
        LogEvent {
            replica: replica.to_string(),
            kind,
            step,
            count: None,
            total: None,
            text: text.to_string(),
            dp_size: None,
        }
    }

    fn counter(replica: &str, step: Step, count: i64, total: i64, text: &str) -> LogEvent {
        LogEvent {
            count: Some(count),
            total: Some(total),
            ..LogEvent::new(replica, EventKind::Counter, Some(step), text)
        }
    }
}

/// A case-sensitive pattern of this module, compiled once ([`py_re`]).
fn rx(cell: &'static OnceLock<Regex>, pattern: &str) -> &'static Regex {
    py_re(cell, pattern, false)
}

// ---------------------------------------------------------------------------
// chunk splitting
// ---------------------------------------------------------------------------

/// `_PREFIX_RE`'s lookahead at a `(`: `\((?:Worker_|EngineCore\b|EngineCore_|ApiServer_|
/// APIServer\b|MainProcess\b)`. `after` is the text after the `(`.
fn prefix_starts(after: &str) -> bool {
    let word = |w: &str| after.strip_prefix(w).is_some_and(word_ends);
    after.starts_with("Worker_")
        || word("EngineCore")
        || after.starts_with("EngineCore_")
        || after.starts_with("ApiServer_")
        || word("APIServer")
        || word("MainProcess")
}

/// Splits a raw log chunk into lines: on `\r` and `\n` (tqdm bars are `\r`-separated) and
/// *before* each embedded `(Worker_` / `(EngineCore` / `(EngineCore_` / `(ApiServer_` /
/// `(APIServer` / `(MainProcess` prefix, which vLLM glues to the tail of a progress bar.
/// Empty segments are dropped.
pub fn split_log_chunk(chunk: &str) -> Vec<&str> {
    let mut parts = Vec::new();
    for piece in chunk.split(['\r', '\n']) {
        let mut start = 0;
        for (i, _) in piece.match_indices('(') {
            if prefix_starts(&piece[i + 1..]) {
                parts.push(&piece[start..i]);
                start = i;
            }
        }
        parts.push(&piece[start..]);
    }
    parts.retain(|p| !p.is_empty());
    parts
}

// ---------------------------------------------------------------------------
// vLLM
// ---------------------------------------------------------------------------

/// `(source_id, body)` for a vLLM line: the prefix name without `pid=…` (plus `:pid` for
/// Worker lines), and the line without the `(prefix pid=…)` part; `("", line)` unprefixed.
fn vllm_replica(line: &str) -> (String, &str) {
    static WORKER: OnceLock<Regex> = OnceLock::new();
    static ENGINECORE: OnceLock<Regex> = OnceLock::new();
    static APISERVER: OnceLock<Regex> = OnceLock::new();
    static MAINPROCESS: OnceLock<Regex> = OnceLock::new();
    let worker = rx(
        &WORKER,
        r"^\((Worker(?:_(?:TP|EP)\d+(?:_EP\d+)*)?){S}+pid=(\d+)\){S}*(.*)\n?$",
    );
    if let Some(m) = worker.captures(line) {
        let body = m.get(3).map_or("", |b| b.as_str());
        return (format!("{}:{}", &m[1], &m[2]), body);
    }
    let enginecore = rx(
        &ENGINECORE,
        r"^\((EngineCore(?:_DP\d+)?){S}+pid=\d+\){S}*(.*)\n?$",
    );
    let apiserver = rx(
        &APISERVER,
        r"^\((APIServer|ApiServer_\d+){S}+pid=\d+\){S}*(.*)\n?$",
    );
    let mainprocess = rx(&MAINPROCESS, r"^\((MainProcess){S}+pid=\d+\){S}*(.*)\n?$");
    for r in [enginecore, apiserver, mainprocess] {
        if let Some(m) = r.captures(line) {
            let body = m.get(2).map_or("", |b| b.as_str());
            return (m[1].to_string(), body);
        }
    }
    (String::new(), line)
}

/// Parses one vLLM log line into zero or more events.
pub fn parse_vllm_line(line: &str) -> Vec<LogEvent> {
    if line.is_empty() {
        return Vec::new();
    }
    let (replica, body) = vllm_replica(line);
    let replica = replica.as_str();
    let mut events = Vec::new();
    let has = |s: &str| body.contains(s);

    // layout: non-default args (pre-fork)
    if has("non-default args:") {
        static DP_SIZE: OnceLock<Regex> = OnceLock::new();
        let dp_size = match rx(&DP_SIZE, r"'data_parallel_size':{S}*(\d+)").captures(body) {
            Some(m) => match py_int(&m[1]) {
                Some(n) => n,
                None => return events,
            },
            None => 1,
        };
        events.push(LogEvent {
            dp_size: Some(dp_size),
            ..LogEvent::new(replica, EventKind::Layout, None, body)
        });
        return events;
    }

    // WEIGHTS: shard counter
    if has("Loading safetensors checkpoint shards") {
        static WEIGHTS: OnceLock<Regex> = OnceLock::new();
        if let Some(m) = rx(&WEIGHTS, r"(\d+)/(\d+){S}").captures(body) {
            if let (Some(c), Some(t)) = (py_int(&m[1]), py_int(&m[2])) {
                events.push(LogEvent::counter(replica, Step::Weights, c, t, body));
            }
        }
        return events;
    }

    // WEIGHTS: done
    if has("Loading weights took") || has("Model loading took") {
        events.push(LogEvent::new(
            replica,
            EventKind::StepEnd,
            Some(Step::Weights),
            body,
        ));
        return events;
    }

    // COMPILE: start
    if has("Dynamo bytecode transform time")
        || has("torch.compile takes")
        || has("torch.compile took")
    {
        events.push(LogEvent::new(
            replica,
            EventKind::StepStart,
            Some(Step::Compile),
            body,
        ));
        return events;
    }

    // KV: end (also implies COMPILE ended)
    if has("Available KV cache memory:") || has("GPU KV cache size:") {
        events.push(LogEvent::new(
            replica,
            EventKind::StepEnd,
            Some(Step::Kv),
            body,
        ));
        events.push(LogEvent::new(
            replica,
            EventKind::StepEnd,
            Some(Step::Compile),
            body,
        ));
        return events;
    }

    // TUNE: AutoTuner counter; `text` is the op name with a leading `flashinfer::` cut.
    if has("[AutoTuner]:") && has("Tuning") {
        static AUTOTUNER: OnceLock<Regex> = OnceLock::new();
        let r = rx(
            &AUTOTUNER,
            r"\[AutoTuner\]:{S}*Tuning{S}+(.+?):{S}*\d+%.*?(\d+)/(\d+){S}*\[",
        );
        if let Some(m) = r.captures(body) {
            let op_raw = m[1].trim_matches(py_isspace);
            let op_short = op_raw.strip_prefix("flashinfer::").unwrap_or(op_raw);
            if let (Some(c), Some(t)) = (py_int(&m[2]), py_int(&m[3])) {
                events.push(LogEvent::counter(replica, Step::Tune, c, t, op_short));
            }
        }
        return events;
    }

    // GRAPHS: counter
    if has("Capturing CUDA graphs") {
        static GRAPHS: OnceLock<Regex> = OnceLock::new();
        let r = rx(&GRAPHS, r"Capturing CUDA graphs.*?(\d+)/(\d+){S}*\[");
        if let Some(m) = r.captures(body) {
            if let (Some(c), Some(t)) = (py_int(&m[1]), py_int(&m[2])) {
                events.push(LogEvent::counter(replica, Step::Graphs, c, t, body));
            }
        }
        return events;
    }

    // GRAPHS: done
    if has("Graph capturing finished") {
        events.push(LogEvent::new(
            replica,
            EventKind::StepEnd,
            Some(Step::Graphs),
            body,
        ));
        return events;
    }

    // engine_ready
    if has("init engine (profile, create kv cache, warmup model) took") {
        events.push(LogEvent::new(replica, EventKind::EngineReady, None, body));
    }
    events
}

// ---------------------------------------------------------------------------
// llama.cpp
// ---------------------------------------------------------------------------

/// Parses one llama.cpp `llama-server` log line into zero or more events.
pub fn parse_llamacpp_line(line: &str) -> Vec<LogEvent> {
    if line.is_empty() {
        return Vec::new();
    }
    let body = line;
    let mut events = Vec::new();

    // engine_ready, checked first so `model loaded` is not caught by `loading model`;
    // case-insensitive (some builds log "Model loaded").
    let body_lower = body.to_lowercase();
    if body_lower.contains("model loaded") || body_lower.contains("server is listening") {
        events.push(LogEvent::new("", EventKind::EngineReady, None, body));
        return events;
    }

    // WEIGHTS: end (`loading model took N ms`)
    if body.contains("loading model took") {
        events.push(LogEvent::new(
            "",
            EventKind::StepEnd,
            Some(Step::Weights),
            body,
        ));
        return events;
    }

    // WEIGHTS: tensor-load counter (`loading tensors N%`, as count/100)
    if body.contains("loading tensors") {
        static TENSORS: OnceLock<Regex> = OnceLock::new();
        if let Some(m) = rx(&TENSORS, r"loading tensors{S}+(\d+)%").captures(body) {
            if let Some(pct) = py_int(&m[1]) {
                events.push(LogEvent::counter("", Step::Weights, pct, 100, body));
            }
            return events;
        }
        if body.contains("loading tensors done") {
            events.push(LogEvent::new(
                "",
                EventKind::StepEnd,
                Some(Step::Weights),
                body,
            ));
        }
        return events;
    }

    // WEIGHTS: start (`loading model '<path>'`)
    if body_lower.contains("loading model") {
        events.push(LogEvent::new(
            "",
            EventKind::StepStart,
            Some(Step::Weights),
            body,
        ));
    }
    events
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_before_prefix_by_hand() {
        // At the start: no empty first segment.
        assert_eq!(
            split_log_chunk("(EngineCore pid=1) a"),
            ["(EngineCore pid=1) a"]
        );
        // Glued after a tqdm tail, and every alternative of the lookahead.
        assert_eq!(
            split_log_chunk("x(Worker_TP0 pid=1) a(EngineCore pid=2) b(EngineCore_DP1 pid=3) c"),
            [
                "x",
                "(Worker_TP0 pid=1) a",
                "(EngineCore pid=2) b",
                "(EngineCore_DP1 pid=3) c"
            ]
        );
        assert_eq!(
            split_log_chunk("x(ApiServer_0 pid=1)y(APIServer pid=2)z(MainProcess pid=3)"),
            [
                "x",
                "(ApiServer_0 pid=1)y",
                "(APIServer pid=2)z",
                "(MainProcess pid=3)"
            ]
        );
        // `\b`: a word char after the name blocks the split; a non-word char or the end
        // of the piece allows it.
        assert_eq!(
            split_log_chunk("a(EngineCoreX b(MainProcess1"),
            ["a(EngineCoreX b(MainProcess1"]
        );
        assert_eq!(split_log_chunk("a(APIServeré"), ["a(APIServeré"]);
        assert_eq!(split_log_chunk("a(APIServer"), ["a", "(APIServer"]);
        assert_eq!(split_log_chunk("a(EngineCore-"), ["a", "(EngineCore-"]);
        // Bare `(Worker` and `(ApiServer` without `_` are not prefixes.
        assert_eq!(
            split_log_chunk("a(Worker pid=1)(ApiServer pid=2)"),
            ["a(Worker pid=1)(ApiServer pid=2)"]
        );
        // Back-to-back prefixes, and separators.
        assert_eq!(
            split_log_chunk("(Worker_(Worker_"),
            ["(Worker_", "(Worker_"]
        );
        assert_eq!(split_log_chunk("a\r\n\rb\n"), ["a", "b"]);
        assert!(split_log_chunk("").is_empty());
    }

    #[test]
    fn python_whitespace_includes_information_separators() {
        let evs = parse_vllm_line("(Worker_TP0\x1fpid=4)\x1cLoading weights took 1 s");
        assert_eq!(evs[0].replica, "Worker_TP0:4");
        assert_eq!(evs[0].text, "Loading weights took 1 s");
        // `$` also matches before one trailing newline, and the body leaves it out.
        let evs = parse_vllm_line("(EngineCore pid=1) Graph capturing finished\n");
        assert_eq!(evs[0].replica, "EngineCore");
        assert_eq!(evs[0].text, "Graph capturing finished");
    }

    #[test]
    fn step_keys_and_labels() {
        for s in VLLM_STEPS {
            assert_eq!(Step::from_key(s.key()), Some(s));
        }
        assert_eq!(Step::Graphs.label(), "Capture CUDA graphs");
        assert_eq!(Step::Warmup.label(), "Warm-up request");
    }
}
