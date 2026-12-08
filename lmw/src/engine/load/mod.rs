//! Model-load progress, ported from `app/runtime/load_progress/`: the engine log parser
//! (`parse`), the per-load step tracker (`tracker`), the stall policy (`policy`), the
//! progress snapshot with its HTTP body (`snapshot`), the engine log follower (`follow`),
//! this run's log tail (`tail`) and the three engine log diagnosis grammars with the
//! `last_error` suffixes (`diagnose`), proven equal to the Python by the golden vectors of
//! `tests/fixtures/load_progress` (`tests/load_progress_golden.rs`, `tests/load_follow.rs`,
//! `tests/load_diagnose_golden.rs`).
//!
//! MR4b-2 wires it: the progress registry (`registry`, from `registry.py`) and the load
//! runner (`runner`: the health wait and the watcher of `start_engine`) with its vitals
//! sampler (`vitals`, from `vitals.py`), started by the
//! model table ([`crate::engine::supervisor::models`]) for a load with `meta.runner`
//! (`tests/load_runner.rs`). Of the pure ports, `tail`'s `bounded_log_tail`, `diagnose`
//! (except MLX's fatal line) and `snapshot_wire_json` are not called by `lmw` itself: the
//! diagnosis at write time stays in Python (MR4b-2 ruling) and the wire form is the
//! routes' (Task 3); the golden tests use them through the public API.

pub mod diagnose;
pub mod follow;
pub mod parse;
pub mod policy;
pub mod proxy;
mod pyre;
pub mod registry;
pub mod runner;
pub mod snapshot;
pub mod tail;
pub mod tracker;
pub mod vitals;
