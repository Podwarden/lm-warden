//! The probe's log lines, at the levels `app/system/gpu.py` and friends used.
//!
//! The Python app configures no logging, so its `logger.info` and `logger.debug` lines
//! never reached stderr (only the last-resort handler printed, at WARNING and above).
//! Warning lines go to stderr with the `lmw: ` prefix, the text unchanged (operators grep
//! them); debug lines are dropped, as Python dropped them. There is no info level: a line
//! Python logged at info is logged here at debug, so it is dropped too. The one exception,
//! `GPU telemetry absent: ... (CPU-only host?)`, is logged at warning on purpose (see
//! `HealthTracker::record_primary`). Unit tests capture every line, debug included, on the
//! test's thread.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Level {
    Debug,
    Warning,
}

pub(crate) fn emit(level: Level, msg: String) {
    #[cfg(test)]
    capture::push(level, &msg);
    if level == Level::Warning {
        crate::eprint_line(&msg);
    }
}

pub(crate) fn debug(msg: String) {
    emit(Level::Debug, msg);
}

pub(crate) fn warning(msg: String) {
    emit(Level::Warning, msg);
}

#[cfg(test)]
pub(crate) mod capture {
    use std::cell::RefCell;

    use super::Level;

    thread_local! {
        static LINES: RefCell<Vec<(Level, String)>> = const { RefCell::new(Vec::new()) };
    }

    pub(super) fn push(level: Level, msg: &str) {
        LINES.with(|l| l.borrow_mut().push((level, msg.to_string())));
    }

    /// The lines logged on this thread since the last call.
    pub(crate) fn take() -> Vec<(Level, String)> {
        LINES.with(|l| std::mem::take(&mut *l.borrow_mut()))
    }
}
