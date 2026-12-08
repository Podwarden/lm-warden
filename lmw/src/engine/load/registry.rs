//! The in-memory registry of active load-progress trackers, a port of
//! `app/runtime/load_progress/registry.py` (`LoadProgressRegistry`): the tracker and the
//! latest verdict of every load in flight, keyed by model id, so the progress routes and
//! the 503 estimate read live progress without reaching into the runner.
//!
//! At most one entry per model id: `start` replaces any prior entry and drops its verdict.
//! `finish` is generation-guarded, so a superseded load cannot evict a newer load's entry.
//! `set_verdict` is generation-guarded too (Python's is not, as its single event loop
//! orders a superseded tick before the newer `start`; here the runners run in parallel).
//!
//! Locking: the map's mutex is never held while a tracker is locked (a snapshot clones the
//! tracker's handle first), and a tracker's holder never takes the map's lock, so the
//! runner, the state transitions and the readers never deadlock.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, MutexGuard};

use serde_json::Value;

use super::policy::Verdict;
use super::snapshot::build_snapshot;
use super::tracker::LoadTracker;

/// A tracker shared by its runner, the state transitions and the readers.
pub type SharedTracker = Arc<Mutex<LoadTracker>>;

/// Locks a tracker, a poisoned lock included (a panicking holder leaves a usable tracker).
pub fn lock_tracker(t: &SharedTracker) -> MutexGuard<'_, LoadTracker> {
    t.lock().unwrap_or_else(|e| e.into_inner())
}

struct Entry {
    generation: u64,
    tracker: SharedTracker,
    verdict: Option<Verdict>,
}

/// `LoadProgressRegistry`. Cheap to clone: every clone is the same registry.
#[derive(Clone, Default)]
pub struct Registry {
    entries: Arc<Mutex<BTreeMap<String, Entry>>>,
}

impl Registry {
    pub fn new() -> Self {
        Self::default()
    }

    fn map(&self) -> MutexGuard<'_, BTreeMap<String, Entry>> {
        self.entries.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// `start`: registers `tracker` for its model id and generation, replacing any prior
    /// entry (and its verdict).
    pub fn start(&self, tracker: SharedTracker) {
        let (id, generation) = {
            let t = lock_tracker(&tracker);
            (t.model_id.clone(), t.generation.max(0) as u64)
        };
        self.map().insert(
            id,
            Entry {
                generation,
                tracker,
                verdict: None,
            },
        );
    }

    /// `get`: the active tracker of `id`.
    pub fn get(&self, id: &str) -> Option<SharedTracker> {
        self.map().get(id).map(|e| Arc::clone(&e.tracker))
    }

    /// The generation of `id`'s active entry.
    pub fn generation(&self, id: &str) -> Option<u64> {
        self.map().get(id).map(|e| e.generation)
    }

    /// `verdict`: the latest verdict of `id`'s active load (none before its first tick).
    pub fn verdict(&self, id: &str) -> Option<Verdict> {
        self.map().get(id).and_then(|e| e.verdict.clone())
    }

    /// `set_verdict`: only for an active entry of `generation`; a verdict of a finished or
    /// superseded load is dropped.
    pub fn set_verdict(&self, id: &str, generation: u64, verdict: Verdict) {
        if let Some(e) = self.map().get_mut(id) {
            if e.generation == generation {
                e.verdict = Some(verdict);
            }
        }
    }

    /// `finish`: removes `id`'s entry only when it is of `generation`. Whether it did.
    pub fn finish(&self, id: &str, generation: u64) -> bool {
        let mut m = self.map();
        if m.get(id).is_some_and(|e| e.generation == generation) {
            m.remove(id);
            return true;
        }
        false
    }

    /// `active`: the model ids with a load in progress (sorted).
    pub fn active(&self) -> Vec<String> {
        self.map().keys().cloned().collect()
    }

    /// The raw progress snapshot of `id`'s active load (`build_snapshot` as the Python
    /// per-model route calls it: the tracker's usual total, its usual steps or none when
    /// empty; `layout` null), at monotonic `now` and Unix `now_wall`, plus the load's
    /// `generation` and the tracker's `dp_size`.
    pub fn snapshot(&self, id: &str, now: f64, now_wall: f64) -> Option<Value> {
        let (tracker, verdict) = {
            let m = self.map();
            let e = m.get(id)?;
            (Arc::clone(&e.tracker), e.verdict.clone())
        };
        let t = lock_tracker(&tracker);
        let usual_steps = (!t.usual.is_empty()).then_some(&t.usual);
        let mut snap = build_snapshot(
            &t,
            verdict.as_ref(),
            now,
            t.usual_total_s,
            usual_steps,
            now_wall,
        );
        // For the Python route, which reads `layout` from them and keys its once-per-load
        // GPU capacity by them; `LoadProgressOut` has neither.
        if let Value::Object(m) = &mut snap {
            m.insert("generation".into(), t.generation.into());
            m.insert("dp_size".into(), t.dp_size().into());
        }
        Some(snap)
    }

    /// The raw snapshots of every active load, in [`active`](Self::active)'s order.
    pub fn snapshots(&self, now: f64, now_wall: f64) -> Vec<Value> {
        self.active()
            .iter()
            .filter_map(|id| self.snapshot(id, now, now_wall))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::load::policy::VerdictState;

    fn tracker(id: &str, generation: i64) -> SharedTracker {
        Arc::new(Mutex::new(LoadTracker::new(
            id,
            generation,
            "vllm",
            100.0,
            1_765_000_000.0,
        )))
    }

    fn verdict(reason: &str) -> Verdict {
        Verdict {
            state: VerdictState::Stalled,
            stalled_for_s: 1.0,
            give_up_at_s: 2.0,
            reason: Some(reason.to_string()),
            hint: None,
            fatal: false,
        }
    }

    #[test]
    fn start_replaces_and_drops_the_verdict() {
        let r = Registry::new();
        r.start(tracker("m", 1));
        r.set_verdict("m", 1, verdict("a"));
        assert_eq!(r.verdict("m").unwrap().reason.as_deref(), Some("a"));
        r.start(tracker("m", 2));
        assert_eq!(r.generation("m"), Some(2));
        assert!(r.verdict("m").is_none());
    }

    #[test]
    fn verdicts_of_other_generations_or_unknown_models_are_dropped() {
        let r = Registry::new();
        r.set_verdict("m", 1, verdict("early"));
        assert!(r.verdict("m").is_none());
        r.start(tracker("m", 2));
        r.set_verdict("m", 1, verdict("stale"));
        assert!(r.verdict("m").is_none());
        r.set_verdict("m", 2, verdict("own"));
        assert_eq!(r.verdict("m").unwrap().reason.as_deref(), Some("own"));
    }

    #[test]
    fn finish_is_generation_guarded() {
        let r = Registry::new();
        r.start(tracker("m", 2));
        r.start(tracker("n", 1));
        assert!(!r.finish("m", 1));
        assert_eq!(r.active(), vec!["m", "n"]);
        assert!(r.finish("m", 2));
        assert_eq!(r.active(), vec!["n"]);
        assert!(r.get("m").is_none());
        assert!(!r.finish("m", 2));
        // After finish a late verdict is dropped.
        r.set_verdict("m", 2, verdict("late"));
        assert!(r.verdict("m").is_none());
    }

    #[test]
    fn snapshot_reads_the_tracker_and_verdict() {
        let r = Registry::new();
        assert!(r.snapshot("m", 110.0, 1_765_000_010.0).is_none());
        r.start(tracker("m", 1));
        let s = r.snapshot("m", 110.0, 1_765_000_010.0).unwrap();
        assert_eq!(s["model_id"], "m");
        assert_eq!(s["state"], "progressing");
        assert_eq!(s["elapsed_s"], 10.0);
        assert_eq!(s["layout"], Value::Null);
        assert_eq!(s["generation"], 1);
        assert_eq!(s["dp_size"], 1);
        r.set_verdict("m", 1, verdict("slow"));
        let s = r.snapshot("m", 110.0, 1_765_000_010.0).unwrap();
        assert_eq!(s["state"], "stalled");
        assert_eq!(r.snapshots(110.0, 1_765_000_010.0).len(), 1);
    }
}
