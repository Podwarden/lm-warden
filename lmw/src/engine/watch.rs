//! The watchdog's per-model state, moved from Python (`check_once`'s `state` and
//! `RestartBudget`, `app/runtime/watchdog.py`): the consecutive-failure streak of each
//! model's health probe and the crash-loop restart budget. Python calls the routes
//! ([`super::watch_api`]) once per probed model and keeps every decision and log line.
//!
//! The probe GET runs outside the lock; only the streak update holds it.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::{Arc, Mutex, MutexGuard};

use serde_json::{json, Value};

use super::health;
use super::load::proxy::EnvSource;
use super::load::runner::Clock;
use super::supervisor::models::ModelTable;

/// `RestartBudget`: per model id, the monotonic times of the restarts charged to it.
#[derive(Debug, Default)]
pub struct RestartBudget {
    events: HashMap<String, Vec<f64>>,
}

impl RestartBudget {
    /// Drops the events at or older than `window_s`; whether fewer than `max_restarts` stay.
    pub fn allow(&mut self, id: &str, now: f64, max_restarts: i64, window_s: f64) -> bool {
        let Some(events) = self.events.get_mut(id) else {
            return 0 < max_restarts;
        };
        events.retain(|t| now - t < window_s);
        i64::try_from(events.len()).is_ok_and(|n| n < max_restarts)
    }

    pub fn record(&mut self, id: &str, now: f64) {
        self.events.entry(id.to_string()).or_default().push(now);
    }

    /// [`allow`](Self::allow), and when allowed [`record`](Self::record) `now`.
    pub fn charge(&mut self, id: &str, now: f64, max_restarts: i64, window_s: f64) -> bool {
        let ok = self.allow(id, now, max_restarts, window_s);
        if ok {
            self.record(id, now);
        }
        ok
    }

    pub fn reset(&mut self, id: &str) {
        self.events.remove(id);
    }
}

/// What a health-watch call answers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WatchAnswer {
    /// No model entry for the id.
    NotProbed,
    Probed {
        healthy: bool,
        detail: String,
        fails: u32,
        due: bool,
        recovered: bool,
    },
}

impl WatchAnswer {
    pub fn to_json(&self) -> Value {
        match self {
            WatchAnswer::NotProbed => json!({ "probed": false }),
            WatchAnswer::Probed {
                healthy,
                detail,
                fails,
                due,
                recovered,
            } => json!({
                "probed": true,
                "healthy": healthy,
                "detail": detail,
                "fails": fails,
                "due": due,
                "recovered": recovered,
            }),
        }
    }
}

#[derive(Default)]
struct Inner {
    streaks: HashMap<String, u32>,
    budget: RestartBudget,
    /// Models whose proxy-unusable warning was printed.
    warned: HashSet<String>,
}

/// The watch. Cheap to clone: every clone is the same state.
#[derive(Clone)]
pub struct Watch {
    inner: Arc<Mutex<Inner>>,
    clock: Arc<dyn Clock>,
    env: EnvSource,
}

impl Watch {
    /// A watch reading the process's proxy environment, timed by `clock`.
    pub fn new(clock: Arc<dyn Clock>) -> Self {
        Self::with_env(clock, EnvSource::Process)
    }

    pub fn with_env(clock: Arc<dyn Clock>, env: EnvSource) -> Self {
        Watch {
            inner: Arc::default(),
            clock,
            env,
        }
    }

    fn lock(&self) -> MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// One probe of `id`'s engine and the streak it moves.
    pub async fn health_watch(
        &self,
        models: &ModelTable,
        id: &str,
        health_path: &str,
        failure_threshold: i64,
    ) -> WatchAnswer {
        let Some(entry) = models.snapshot().models.remove(id) else {
            return WatchAnswer::NotProbed;
        };
        let r = health::get(
            &entry.host,
            entry.port,
            health_path,
            &self.env,
            health::PROBE_TIMEOUT,
        )
        .await;
        let text = health::detail(&r);
        let healthy = matches!(r, Ok((200, _)));
        let mut warn = None;
        if r.is_err() {
            warn = health::proxy_unusable(&self.env, &entry.host, entry.port);
        }
        let mut g = self.lock();
        let mut said = None;
        if let Some(e) = warn {
            if g.warned.insert(id.to_string()) {
                said = Some(format!(
                    "watchdog health probe of {id}: the proxy environment is unusable \
                     ({e}); every probe fails"
                ));
            }
        }
        let (fails, due, recovered) = if healthy {
            let was = g.streaks.remove(id).is_some_and(|n| n > 0);
            g.budget.reset(id);
            (0, false, was)
        } else {
            let n = g.streaks.get(id).copied().unwrap_or(0).saturating_add(1);
            let due = i64::from(n) >= failure_threshold;
            if due {
                g.streaks.remove(id);
            } else {
                g.streaks.insert(id.to_string(), n);
            }
            (n, due, false)
        };
        drop(g);
        if let Some(m) = said {
            crate::engine::say(m);
        }
        WatchAnswer::Probed {
            healthy,
            detail: text,
            fails,
            due,
            recovered,
        }
    }

    /// Charges one restart of `id` to the budget; whether it was allowed.
    pub fn restart_budget(&self, id: &str, max_restarts: i64, window_s: f64) -> bool {
        let now = self.clock.now();
        self.lock().budget.charge(id, now, max_restarts, window_s)
    }

    /// Drops every streak of a model not in `ids`.
    pub fn retain(&self, ids: &BTreeSet<String>) {
        self.lock().streaks.retain(|k, _| ids.contains(k));
    }

    /// `{"streaks": {id: n}, "restarts": {id: n}}`: the non-zero streaks and the events held.
    pub fn view(&self) -> Value {
        let g = self.lock();
        let streaks: BTreeMap<&String, u32> = g
            .streaks
            .iter()
            .filter(|(_, n)| **n > 0)
            .map(|(k, n)| (k, *n))
            .collect();
        let restarts: BTreeMap<&String, usize> = g
            .budget
            .events
            .iter()
            .filter(|(_, v)| !v.is_empty())
            .map(|(k, v)| (k, v.len()))
            .collect();
        json!({ "streaks": streaks, "restarts": restarts })
    }
}
