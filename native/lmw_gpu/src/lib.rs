//! lmw_gpu: LM Warden's NVML GPU probe, used by `lmw` (lmw/src/gpu/nvml.rs).
//!
//! Direct NVML calls in place of nvidia-smi shell-outs and text parsing. A
//! snapshot's fields are the `GpuLive` / `GpuComputeApp` / `GpuTopology` field
//! names of `app/system/gpu.py`. NVML is loaded at runtime
//! (`libnvidia-ml.so.1`), so the crate works on a machine with no NVIDIA
//! driver and only a snapshot fails there, with `ProbeFailure::Unavailable`.

pub mod model;
pub mod probe;
pub mod session;
