//! The supervisor's in-memory owners that `lmw` takes over from the Python
//! `RuntimeSupervisor`: the engine port pool (`ports`, from `app/runtime/port_alloc.py`) and
//! the GPU admission ledger (`admission`, from `app/runtime/gpu_ownership.py` and the ledger
//! half of `app/runtime/unified_admission.py`). The model table and its routes build on them.
//!
//! Neither type locks: the owner that holds them (the model table) keeps them behind its
//! own mutex, as the Python classes each kept a `threading.Lock`.

pub mod admission;
pub mod api;
pub mod models;
pub mod ports;

pub use admission::{Admission, ClaimRequest, GpuOwnership, KvReserve, UnifiedAdmission};
pub use ports::{PortExhausted, PortPool};
