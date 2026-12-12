//! The engine processes `lmw` owns: their log file (`log`), the table of running engines
//! that spawns, watches and stops them (`table`), its internal API routes (`api`), the
//! Docker Engine API client for engines run as sibling containers (`docker`), and the
//! supervisor's port pool and GPU admission ledger (`supervisor`), the model-load
//! progress core (`load`), the orphan reaper a restart calls (`reaper`), and the
//! engine-log sweep's tick (`sweep`), and the one health GET the load runner and the
//! watchdog share (`health`).

pub mod api;
pub mod docker;
pub mod health;
pub mod load;
pub mod log;
pub mod prompt_logging;
pub mod reaper;
pub mod supervisor;
pub mod sweep;
pub mod table;
pub mod watch;
pub mod watch_api;

/// Prints `lmw: <msg>` on stderr (and, in unit tests, records it on this thread).
pub(crate) fn say(msg: String) {
    #[cfg(test)]
    capture::push(&msg);
    crate::eprint_line(&msg);
}

#[cfg(test)]
pub(crate) mod capture {
    use std::cell::RefCell;
    thread_local!(static LINES: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) });
    pub fn push(m: &str) {
        LINES.with(|l| l.borrow_mut().push(m.to_string()));
    }
    pub fn take() -> Vec<String> {
        LINES.with(|l| std::mem::take(&mut *l.borrow_mut()))
    }
}
