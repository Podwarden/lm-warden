//! The per-load step tracker: a port of `app/runtime/load_progress/tracker.py`, same
//! names, same rules, same order of operations (so the same floats).
//!
//! Pure: no I/O, no timers. Callers feed it parsed events and vitals samples and read its
//! state; the stall policy and the snapshot (Task 3) sit on top.
//!
//! - A *source* is `LogEvent::replica`, one process. `dp_size` is the number of
//!   data-parallel engines, learned from a `layout` event (1 until then).
//! - A step is done when its `step_end` came from >= `dp_size` distinct sources (WEIGHTS:
//!   from any one), or a later step started, ended or counted, or `engine_ready` came from
//!   >= `dp_size` sources (that closes every step through GRAPHS).
//! - Counters (WEIGHTS shards, GRAPHS) keep the latest `(count, total)` per source; the
//!   progress is the minimum count among the sources on the current total. A count lower
//!   than the pass's maximum, or a changed total, starts a new pass.

use std::collections::{HashMap, HashSet};

use super::parse::{EventKind, LogEvent, Step, VLLM_STEPS};

/// A GPU-memory change of at least this much counts as progress.
const _GPU_MEM_CHANGE_MIB: i64 = 64;
/// A read-bytes increase of at least this much counts as progress.
const _READ_BYTES_INCR_BYTES: i64 = 16 * 1024 * 1024;
/// A CPU-seconds increase of at least this times the sample interval counts as progress.
const _CPU_THRESHOLD_FACTOR: f64 = 0.5;

/// One vital-sign sample of the engine's processes. A `None` field could not be measured
/// and never counts as progress.
#[derive(Debug, Clone, PartialEq)]
pub struct VitalsSample {
    pub at: f64,
    pub cpu_seconds: Option<f64>,
    pub gpu_mem_mib: Option<i64>,
    pub read_bytes: Option<i64>,
}

/// The mutable state of one step (`_StepState`).
#[derive(Debug, Clone, Default)]
struct StepState {
    started_at: Option<f64>,
    ended_at: Option<f64>,
    /// Started by an explicit event (step_start, counter, step_end), not only closed by a
    /// later step; the snapshot shows the others as `skipped`.
    explicitly_started: bool,
    /// Sources that sent a step_end.
    end_sources: HashSet<String>,
    /// `{source: (count, total)}` in the insertion order of the Python dict (it decides the
    /// tie in `counter_progress`'s most-common total).
    counters: Vec<(String, (i64, i64))>,
    /// The current pass's maximum count per source (reset detection).
    counter_pass_max: HashMap<String, i64>,
    last_counter_at: Option<f64>,
    last_activity_at: Option<f64>,
    /// TUNE only: the current op (short form) and the 1-based count of distinct ops.
    tune_op: Option<String>,
    tune_op_count: i64,
}

impl StepState {
    fn set_counter(&mut self, source: &str, value: (i64, i64)) {
        match self.counters.iter_mut().find(|(s, _)| s == source) {
            Some(slot) => slot.1 = value,
            None => self.counters.push((source.to_string(), value)),
        }
    }

    fn counter(&self, source: &str) -> Option<(i64, i64)> {
        self.counters
            .iter()
            .find(|(s, _)| s == source)
            .map(|(_, v)| *v)
    }
}

/// Tracks the load steps of one model load.
#[derive(Debug, Clone)]
pub struct LoadTracker {
    pub model_id: String,
    pub generation: i64,
    pub backend: String,
    /// Monotonic seconds.
    pub started_at: f64,
    /// Unix seconds (the Python `datetime`).
    pub started_wall: f64,
    /// Usual per-step durations from history (empty when none).
    pub usual: HashMap<Step, f64>,
    /// Usual total load time from history, or None.
    pub usual_total_s: Option<f64>,
    /// Summed GPU memory capacity (MiB) over the model's GPUs, filled by the route.
    pub gpu_mem_total_mib: Option<i64>,
    /// The route tried the GPU capacity probe for this load.
    pub gpu_mem_probed: bool,
    /// False when the engine driver cannot attribute GPU memory at all.
    pub gpu_mem_supported: bool,
    /// Every vitals sample of the load.
    pub vitals: Vec<VitalsSample>,
    pub last_log_at: Option<f64>,
    pub last_log_line: Option<String>,
    dp_size: i64,
    /// Indexed like `VLLM_STEPS`.
    steps: [StepState; 7],
    ready_sources: HashSet<String>,
    max_started_step_index: usize,
    /// The KV step_end arrived; before it, vLLM 0.32's profiling CUDA-graph pass belongs to
    /// KV, not GRAPHS.
    kv_done: bool,
}

fn step_index(step: Step) -> usize {
    VLLM_STEPS
        .iter()
        .position(|s| *s == step)
        .expect("every step is a vLLM step")
}

impl LoadTracker {
    pub fn new(
        model_id: &str,
        generation: i64,
        backend: &str,
        started_at: f64,
        started_wall: f64,
    ) -> LoadTracker {
        let mut steps: [StepState; 7] = Default::default();
        // START starts at once.
        steps[0].started_at = Some(started_at);
        steps[0].explicitly_started = true;
        LoadTracker {
            model_id: model_id.to_string(),
            generation,
            backend: backend.to_string(),
            started_at,
            started_wall,
            usual: HashMap::new(),
            usual_total_s: None,
            gpu_mem_total_mib: None,
            gpu_mem_probed: false,
            gpu_mem_supported: true,
            vitals: Vec::new(),
            last_log_at: None,
            last_log_line: None,
            dp_size: 1,
            steps,
            ready_sources: HashSet::new(),
            max_started_step_index: 0,
            kv_done: false,
        }
    }

    /// The constructor's `dp_size` override (else learned from a layout event).
    pub fn with_dp_size(mut self, dp_size: i64) -> LoadTracker {
        self.dp_size = dp_size;
        self
    }

    pub fn dp_size(&self) -> i64 {
        self.dp_size
    }

    fn st(&mut self, step: Step) -> &mut StepState {
        &mut self.steps[step_index(step)]
    }

    // ------------------------------------------------------------------
    // Event feeding
    // ------------------------------------------------------------------

    /// Processes a batch of parsed events; a non-empty `line` also sets `last_log_at` /
    /// `last_log_line`.
    pub fn feed(&mut self, events: &[LogEvent], now: f64, line: &str) {
        if !line.is_empty() {
            self.last_log_at = Some(now);
            self.last_log_line = Some(line.to_string());
        }
        for ev in events {
            self.handle_event(ev, now);
        }
    }

    fn handle_event(&mut self, ev: &LogEvent, now: f64) {
        match ev.kind {
            EventKind::Layout => {
                if let Some(dp) = ev.dp_size {
                    self.dp_size = dp;
                }
                return;
            }
            EventKind::EngineReady => {
                self.ready_sources.insert(ev.replica.clone());
                if self.ready_sources.len() as i64 >= self.dp_size {
                    self.close_all_vllm_steps(now);
                }
                return;
            }
            _ => {}
        }
        let Some(mut step) = ev.step else { return };

        // vLLM 0.32's profiling CUDA-graph pass runs before the KV-size line: its counter
        // and step_end belong to KV.
        let profiling = step == Step::Graphs && !self.kv_done;
        if profiling {
            step = Step::Kv;
        }
        let step_idx = step_index(step);

        match ev.kind {
            EventKind::StepStart => self.start_step(step, now, step_idx),
            EventKind::StepEnd if profiling => {
                // KV progress, never KV's end.
                let kv = self.st(Step::Kv);
                if kv.started_at.is_none() {
                    kv.started_at = Some(now);
                }
                kv.explicitly_started = true;
                kv.last_activity_at = Some(now);
            }
            EventKind::StepEnd => {
                self.end_step(step, now, step_idx, &ev.replica);
                // Only the original KV event (not a remapped one) marks KV done.
                if ev.step == Some(Step::Kv) {
                    self.kv_done = true;
                }
            }
            EventKind::Counter if step == Step::Tune => self.update_tune_counter(now, step_idx, ev),
            EventKind::Counter => {
                self.update_counter(step, now, step_idx, &ev.replica, ev.count, ev.total)
            }
            _ => {}
        }
    }

    // ------------------------------------------------------------------
    // Step state helpers
    // ------------------------------------------------------------------

    /// The start time of a step that starts implicitly at `idx`: the previous step's end,
    /// else its last activity, else `now`.
    fn implicit_start(&self, idx: usize, now: f64) -> f64 {
        if idx == 0 {
            return now;
        }
        let prev = &self.steps[idx - 1];
        prev.ended_at.or(prev.last_activity_at).unwrap_or(now)
    }

    /// A later step starting, ending or counting closes every earlier one.
    fn advance_to(&mut self, step_idx: usize, now: f64) {
        if step_idx > self.max_started_step_index {
            self.close_steps_before_idx(step_idx, now);
            self.max_started_step_index = step_idx;
        }
    }

    fn start_step(&mut self, step: Step, now: f64, step_idx: usize) {
        let state = self.st(step);
        if state.started_at.is_none() {
            state.started_at = Some(now);
        }
        state.explicitly_started = true;
        state.last_activity_at = Some(now);
        self.advance_to(step_idx, now);
    }

    fn end_step(&mut self, step: Step, now: f64, step_idx: usize, source: &str) {
        self.steps[step_idx].explicitly_started = true;
        if self.steps[step_idx].started_at.is_none() {
            self.steps[step_idx].started_at = Some(self.implicit_start(step_idx, now));
        }
        let state = &mut self.steps[step_idx];
        state.end_sources.insert(source.to_string());
        state.last_activity_at = Some(now);
        self.advance_to(step_idx, now);
        // Done on a dp_size quorum of sources, or (WEIGHTS) on any one.
        let dp_size = self.dp_size;
        let state = &mut self.steps[step_idx];
        if (state.end_sources.len() as i64 >= dp_size || step == Step::Weights)
            && state.ended_at.is_none()
        {
            state.ended_at = Some(now);
        }
        self.close_steps_before_idx(step_idx, now);
    }

    fn update_counter(
        &mut self,
        step: Step,
        now: f64,
        step_idx: usize,
        source: &str,
        count: Option<i64>,
        total: Option<i64>,
    ) {
        let (Some(count), Some(total)) = (count, total) else {
            return;
        };
        let state = self.st(step);
        if state.started_at.is_none() {
            state.started_at = Some(now);
        }
        state.explicitly_started = true;

        // START ends at the first WEIGHTS event of any kind.
        if step == Step::Weights {
            self.close_step(Step::Start, now);
        }
        self.advance_to(step_idx, now);

        // A count below this pass's maximum for the source, or a new total: a new pass
        // for every source of the step.
        let state = self.st(step);
        if let Some((_, prev_total)) = state.counter(source) {
            let pass_max = state.counter_pass_max.get(source).copied().unwrap_or(0);
            if count < pass_max || total != prev_total {
                state.counters.clear();
                state.counter_pass_max.clear();
            }
        }
        state.set_counter(source, (count, total));
        let max = state
            .counter_pass_max
            .get(source)
            .copied()
            .unwrap_or(0)
            .max(count);
        state.counter_pass_max.insert(source.to_string(), max);
        state.last_counter_at = Some(now);
        state.last_activity_at = Some(now);
    }

    /// A TUNE (AutoTuner) counter: one source (`""`), `text` is the op; a new op name
    /// increments the 1-based op count.
    fn update_tune_counter(&mut self, now: f64, step_idx: usize, ev: &LogEvent) {
        let (Some(count), Some(total)) = (ev.count, ev.total) else {
            return;
        };
        let state = self.st(Step::Tune);
        if state.started_at.is_none() {
            state.started_at = Some(now);
        }
        state.explicitly_started = true;
        self.advance_to(step_idx, now);

        let state = self.st(Step::Tune);
        if !ev.text.is_empty() && state.tune_op.as_deref() != Some(ev.text.as_str()) {
            state.tune_op = Some(ev.text.clone());
            state.tune_op_count += 1;
        }
        state.set_counter("", (count, total));
        state.last_counter_at = Some(now);
        state.last_activity_at = Some(now);
    }

    fn close_step(&mut self, step: Step, now: f64) {
        let state = self.st(step);
        if state.started_at.is_none() {
            state.started_at = Some(now);
        }
        if state.ended_at.is_none() {
            state.ended_at = Some(now);
        }
    }

    /// Closes every step with index < `up_to_idx`; one never started gets the previous
    /// step's end (else last activity, else `now`) as its start.
    fn close_steps_before_idx(&mut self, up_to_idx: usize, now: f64) {
        for i in 0..up_to_idx.min(VLLM_STEPS.len()) {
            if self.steps[i].started_at.is_none() {
                self.steps[i].started_at = Some(self.implicit_start(i, now));
            }
            if self.steps[i].ended_at.is_none() {
                self.steps[i].ended_at = Some(now);
            }
        }
    }

    /// `engine_ready` closes every vLLM step through GRAPHS.
    fn close_all_vllm_steps(&mut self, now: f64) {
        for s in VLLM_STEPS {
            if s == Step::Warmup {
                break;
            }
            self.close_step(s, now);
        }
    }

    // ------------------------------------------------------------------
    // Vitals
    // ------------------------------------------------------------------

    /// Adds a vitals sample; every sample is kept for the whole load.
    pub fn add_vitals(&mut self, s: VitalsSample) {
        self.vitals.push(s);
    }

    /// The latest time anything moved: the last log line, a step start or end, a counter
    /// tick, a GPU-memory change >= 64 MiB, a read-bytes increase >= 16 MiB, and (only
    /// with `include_cpu`) a CPU-seconds increase >= 0.5 x the sample interval.
    pub fn last_progress_at(&self, include_cpu: bool) -> f64 {
        let mut candidates: Vec<f64> = Vec::new();
        candidates.extend(self.last_log_at);
        for state in &self.steps {
            candidates.extend(state.started_at);
            candidates.extend(state.ended_at);
        }
        for state in &self.steps {
            candidates.extend(state.last_counter_at);
        }
        for pair in self.vitals.windows(2) {
            let (prev, curr) = (&pair[0], &pair[1]);
            let interval = curr.at - prev.at;
            if interval <= 0.0 {
                continue;
            }
            if let (Some(p), Some(c)) = (prev.gpu_mem_mib, curr.gpu_mem_mib) {
                // Saturating: Python ints do not overflow, and a saturated difference
                // still compares the same against the threshold.
                if c.saturating_sub(p).saturating_abs() >= _GPU_MEM_CHANGE_MIB {
                    candidates.push(curr.at);
                    continue;
                }
            }
            if let (Some(p), Some(c)) = (prev.read_bytes, curr.read_bytes) {
                if c.saturating_sub(p) >= _READ_BYTES_INCR_BYTES {
                    candidates.push(curr.at);
                    continue;
                }
            }
            if include_cpu {
                if let (Some(p), Some(c)) = (prev.cpu_seconds, curr.cpu_seconds) {
                    let threshold = _CPU_THRESHOLD_FACTOR * interval;
                    if c - p >= threshold {
                        candidates.push(curr.at);
                    }
                }
            }
        }
        // Python's `max`: the first of equal maxima; START's start is always a candidate.
        candidates
            .into_iter()
            .reduce(|a, b| if b > a { b } else { a })
            .unwrap_or(0.0)
    }

    // ------------------------------------------------------------------
    // Public state queries
    // ------------------------------------------------------------------

    pub fn is_step_done(&self, step: Step) -> bool {
        self.steps[step_index(step)].ended_at.is_some()
    }

    /// Started by an event (step_start, counter, step_end), not only closed by a later
    /// step.
    pub fn is_step_started(&self, step: Step) -> bool {
        self.steps[step_index(step)].explicitly_started
    }

    pub fn step_end_at(&self, step: Step) -> Option<f64> {
        self.steps[step_index(step)].ended_at
    }

    pub fn step_start_at(&self, step: Step) -> Option<f64> {
        self.steps[step_index(step)].started_at
    }

    /// `(count, total)` of a step's counter: the minimum count among the sources on the
    /// current total; with several totals, the total most sources report (the first seen
    /// on a tie, as `Counter.most_common`). None before any counter.
    pub fn counter_progress(&self, step: Step) -> Option<(i64, i64)> {
        let state = &self.steps[step_index(step)];
        if state.counters.is_empty() {
            return None;
        }
        let mut tally: Vec<(i64, usize)> = Vec::new();
        for (_, (_, t)) in &state.counters {
            match tally.iter_mut().find(|(tt, _)| tt == t) {
                Some(slot) => slot.1 += 1,
                None => tally.push((*t, 1)),
            }
        }
        let total = tally
            .iter()
            .fold(None::<(i64, usize)>, |best, &(t, n)| match best {
                Some((_, bn)) if bn >= n => best,
                _ => Some((t, n)),
            })
            .map(|(t, _)| t)?;
        let min = state
            .counters
            .iter()
            .filter(|(_, (_, t))| *t == total)
            .map(|(_, (c, _))| *c)
            .min()?;
        Some((min, total))
    }

    /// `(op_name, op_count)` of the TUNE step, or None before any AutoTuner line.
    pub fn tune_detail(&self) -> Option<(String, i64)> {
        let state = &self.steps[step_index(Step::Tune)];
        state
            .tune_op
            .as_ref()
            .map(|op| (op.clone(), state.tune_op_count))
    }

    /// The duration of every step that both started and ended, in `VLLM_STEPS` order.
    pub fn step_durations(&self) -> Vec<(Step, f64)> {
        VLLM_STEPS
            .iter()
            .zip(&self.steps)
            .filter_map(|(s, st)| match (st.started_at, st.ended_at) {
                (Some(a), Some(b)) => Some((*s, b - a)),
                _ => None,
            })
            .collect()
    }

    // ------------------------------------------------------------------
    // Warmup / done
    // ------------------------------------------------------------------

    /// Starts WARMUP, closing everything before it.
    pub fn mark_warmup_started(&mut self, now: f64) {
        self.close_all_vllm_steps(now);
        let state = self.st(Step::Warmup);
        if state.started_at.is_none() {
            state.started_at = Some(now);
        }
    }

    /// Ends WARMUP: the load is complete.
    pub fn mark_done(&mut self, now: f64) {
        let state = self.st(Step::Warmup);
        if state.started_at.is_none() {
            state.started_at = Some(now);
        }
        state.ended_at = Some(now);
    }

    /// True after [`LoadTracker::mark_done`].
    pub fn is_done(&self) -> bool {
        self.steps[step_index(Step::Warmup)].ended_at.is_some()
    }

    /// Sets a step's state directly, for a state no event sequence reaches (the snapshot's
    /// `pending` status of a started step, see `snapshot::tests`).
    #[cfg(test)]
    pub(crate) fn force_step_for_test(
        &mut self,
        step: Step,
        started_at: Option<f64>,
        ended_at: Option<f64>,
        explicitly_started: bool,
    ) {
        let state = self.st(step);
        state.started_at = started_at;
        state.ended_at = ended_at;
        state.explicitly_started = explicitly_started;
    }
}
