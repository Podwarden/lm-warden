//! The engine processes `lmw` owns: their log file (`log`), the table of running engines
//! that spawns, watches and stops them (`table`), its internal API routes (`api`), and the
//! Docker Engine API client for engines run as sibling containers (`docker`).

pub mod api;
pub mod docker;
pub mod log;
pub mod table;

/// Prints `lmw: <msg>` on stderr (and, in unit tests, records it on this thread).
pub(crate) fn say(msg: String) {
    #[cfg(test)]
    capture::push(&msg);
    eprintln!("lmw: {msg}");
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
