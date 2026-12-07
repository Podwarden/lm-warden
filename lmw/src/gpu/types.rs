//! The probe's answers, with the field names and order of the dataclasses in
//! `app/system/gpu.py`: the JSON of each is `dataclasses.asdict` of the Python value.

use std::collections::HashMap;

use serde::Serialize;

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct GpuInfo {
    pub index: i64,
    pub name: String,
    pub memory_total_mib: i64,
    pub memory_used_mib: i64,
    pub utilization_pct: i64,
    pub power_w: Option<f64>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct GpuLive {
    pub index: i64,
    pub uuid: String,
    pub name: String,
    pub memory_total_mib: i64,
    pub memory_used_mib: i64,
    pub memory_free_mib: i64,
    pub utilization_pct: i64,
    pub compute_cap: Option<f64>,
    pub bus_id: Option<String>,
    pub temperature_c: Option<i64>,
    pub fan_pct: Option<i64>,
    pub power_w: Option<f64>,
    pub power_limit_w: Option<f64>,
    pub ecc_enabled: Option<bool>,
    pub pstate: Option<String>,
    pub sm_clock_mhz: Option<i64>,
    pub sm_clock_max_mhz: Option<i64>,
    pub mem_clock_mhz: Option<i64>,
    pub mem_clock_max_mhz: Option<i64>,
    pub pcie_gen_current: Option<i64>,
    pub pcie_gen_max: Option<i64>,
    pub pcie_width_current: Option<i64>,
    pub pcie_width_max: Option<i64>,
    pub pcie_gen_gpu_max: Option<i64>,
    pub pcie_gen_host_max: Option<i64>,
    pub nvlink: Option<NvlinkStatus>,
    pub temp_slowdown_c: Option<i64>,
    pub temp_shutdown_c: Option<i64>,
    pub temp_max_operating_c: Option<i64>,
    pub throttle: Option<ThrottleReasons>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct ThrottleReasons {
    pub mask: Option<i64>,
    pub sw_thermal: Option<bool>,
    pub hw_thermal: Option<bool>,
    pub sw_power_cap: Option<bool>,
    pub hw_slowdown: Option<bool>,
    pub hw_power_brake: Option<bool>,
    pub idle: Option<bool>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct GpuTopology {
    pub indices: Vec<i64>,
    pub matrix: Vec<Vec<String>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum NvlinkState {
    Unsupported,
    Inactive,
    Active,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct NvlinkStatus {
    pub state: NvlinkState,
    pub active_links: i64,
    pub total_links: i64,
    pub link_speed_gbs: Option<f64>,
}

impl NvlinkStatus {
    /// `NvlinkStatus(state=...)` with the dataclass defaults.
    pub fn bare(state: NvlinkState) -> NvlinkStatus {
        NvlinkStatus {
            state,
            active_links: 0,
            total_links: 0,
            link_speed_gbs: None,
        }
    }
}

/// Thermal thresholds for one card, keyed by PCI bus id in the `-q` report.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TempLimits {
    pub slowdown_c: Option<i64>,
    pub shutdown_c: Option<i64>,
    pub max_operating_c: Option<i64>,
}

/// What the card and the host are each capable of (PCIe generation).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PcieCaps {
    pub gpu_max_gen: Option<i64>,
    pub host_max_gen: Option<i64>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct GpuComputeApp {
    pub pid: i64,
    pub gpu_uuid: String,
    pub process_name: String,
    pub memory_mib: i64,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct GpuSnapshot {
    pub gpus: Vec<GpuLive>,
    pub apps: Vec<GpuComputeApp>,
    pub probe_error: Option<String>,
    pub topology: Option<GpuTopology>,
}

/// The per-card facts that don't change while the box is up (`StaticGpuFacts`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct StaticGpuFacts {
    pub nvlink: HashMap<i64, NvlinkStatus>,
    pub temps: HashMap<String, TempLimits>,
    pub pcie_caps: HashMap<i64, PcieCaps>,
    pub topology: Option<GpuTopology>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum GpuProbeState {
    Unknown,
    Ok,
    Failing,
    Absent,
}

/// Whether the warden can currently read its GPUs (`GpuProbeHealth`, #255).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct GpuProbeHealth {
    pub state: GpuProbeState,
    pub error: Option<String>,
    /// Wall-clock time (epoch s) the current state began, and of the last probe.
    pub since: Option<f64>,
    pub checked_at: Option<f64>,
}

impl Default for GpuProbeHealth {
    fn default() -> Self {
        GpuProbeHealth {
            state: GpuProbeState::Unknown,
            error: None,
            since: None,
            checked_at: None,
        }
    }
}
