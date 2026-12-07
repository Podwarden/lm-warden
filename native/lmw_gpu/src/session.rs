//! The NVML session: one initialised handle, kept between probes.
//!
//! Shared by the PyO3 module (`lib.rs`, feature `python`) and by `lmw`, which
//! depends on this crate as an rlib without the Python feature.

use std::sync::Mutex;

use nvml_wrapper::error::NvmlError;
use nvml_wrapper::Nvml;

use crate::model::Snapshot;
use crate::probe;

/// Why a probe produced no snapshot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProbeFailure {
    /// NVML could not be loaded or initialised (no driver, no libnvidia-ml,
    /// no permission), or it went away mid-probe.
    Unavailable(String),
    /// NVML is loaded but the device list could not be read.
    Failed(String),
}

fn is_unavailable(e: &NvmlError) -> bool {
    matches!(
        e,
        NvmlError::LibloadingError(_)
            | NvmlError::LibraryNotFound
            | NvmlError::DriverNotLoaded
            | NvmlError::NoPermission
            | NvmlError::FailedToLoadSymbol(_)
            | NvmlError::LibRmVersionMismatch
            | NvmlError::Uninitialized
    )
}

/// NVML is initialised once and kept: nvmlInit costs far more than a whole
/// probe. A failed init is NOT cached, so a driver that comes up after the
/// process starts is picked up on the next call.
pub struct NvmlSession {
    nvml: Mutex<Option<Nvml>>,
}

impl NvmlSession {
    pub const fn new() -> NvmlSession {
        NvmlSession {
            nvml: Mutex::new(None),
        }
    }

    /// Read every GPU through NVML. Blocking.
    pub fn snapshot(&self) -> Result<Snapshot, ProbeFailure> {
        let mut guard = self.nvml.lock().unwrap_or_else(|p| p.into_inner());
        if guard.is_none() {
            match Nvml::init() {
                Ok(n) => *guard = Some(n),
                Err(e) => return Err(ProbeFailure::Unavailable(format!("NVML init failed: {e}"))),
            }
        }
        let nvml = guard.as_ref().expect("initialised above");
        match probe::snapshot(nvml) {
            Ok(s) => Ok(s),
            Err(e) if is_unavailable(&e.source) => {
                // Drop the handle so the next call re-initialises.
                *guard = None;
                Err(ProbeFailure::Unavailable(format!("NVML: {e}")))
            }
            Err(e) => Err(ProbeFailure::Failed(format!("NVML: {e}"))),
        }
    }
}

impl Default for NvmlSession {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn session_without_driver_is_unavailable() {
        if nvml_wrapper::Nvml::init().is_ok() {
            eprintln!("skipped: this host has a working libnvidia-ml");
            return;
        }
        match NvmlSession::new().snapshot() {
            Err(ProbeFailure::Unavailable(m)) => assert!(m.starts_with("NVML init failed:"), "{m}"),
            other => panic!("expected Unavailable, got {other:?}"),
        }
    }
}
