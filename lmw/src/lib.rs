//! lmw, the LM Warden front door.

pub mod app;
pub mod auth;
pub mod child;
pub mod config;
pub mod dataplane;
pub mod db;
pub mod edition;
pub mod edition_context;
pub mod engine;
pub mod env_guard;
pub mod env_overrides;
pub mod forward;
pub mod gpu;
pub mod internal;
pub mod migrate;
pub mod modules;
pub mod redirects;
pub mod run;
pub mod supervise;
pub mod sysinfo;
pub mod tls;
pub mod webui;

pub use run::run;

/// Prints `lmw: <msg>` and its newline on stderr in one write. `lmw`'s stderr is shared
/// with the Python app it runs, and stderr is unbuffered: `eprintln!("lmw: {msg}")` writes
/// the prefix, the message and the newline separately, so an app line could land inside
/// one of ours (`lmw: INFO: ...`, then a bare `<msg>`). The whole line is one argument, one
/// write (and still `eprint!`: the test harness captures it, a failed write panics).
pub(crate) fn eprint_line(msg: &str) {
    let line = format!("lmw: {msg}\n");
    eprint!("{line}");
}
