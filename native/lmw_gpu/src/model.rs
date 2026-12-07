//! Plain data the probe returns, and the pure conversions from NVML's raw
//! values to the shapes `app/system/gpu.py` already uses. Nothing here talks
//! to NVML, so every rule is unit-tested without a GPU.

/// NVML clock-event / throttle-reason bits (nvmlClocksEventReasons), the same
/// values `gpu.py` names THROTTLE_BIT_*.
pub const THROTTLE_GPU_IDLE: u64 = 0x1;
pub const THROTTLE_SW_POWER_CAP: u64 = 0x4;
pub const THROTTLE_HW_SLOWDOWN: u64 = 0x8;
pub const THROTTLE_SW_THERMAL: u64 = 0x20;
pub const THROTTLE_HW_THERMAL: u64 = 0x40;
pub const THROTTLE_HW_POWER_BRAKE: u64 = 0x80;

#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Throttle {
    pub mask: u64,
    pub sw_thermal: bool,
    pub hw_thermal: bool,
    pub sw_power_cap: bool,
    pub hw_slowdown: bool,
    pub hw_power_brake: bool,
    pub idle: bool,
}

/// Every flag comes from the one mask. nvidia-smi printed three of them as
/// separate columns that could each be "[N/A]"; NVML has only the mask, so a
/// readable mask means every flag is known.
pub fn throttle_from_mask(mask: u64) -> Throttle {
    Throttle {
        mask,
        sw_thermal: mask & THROTTLE_SW_THERMAL != 0,
        hw_thermal: mask & THROTTLE_HW_THERMAL != 0,
        sw_power_cap: mask & THROTTLE_SW_POWER_CAP != 0,
        hw_slowdown: mask & THROTTLE_HW_SLOWDOWN != 0,
        hw_power_brake: mask & THROTTLE_HW_POWER_BRAKE != 0,
        idle: mask & THROTTLE_GPU_IDLE != 0,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "lowercase"))]
pub enum NvlinkState {
    Unsupported,
    Inactive,
    Active,
}

impl NvlinkState {
    pub fn as_str(self) -> &'static str {
        match self {
            NvlinkState::Unsupported => "unsupported",
            NvlinkState::Inactive => "inactive",
            NvlinkState::Active => "active",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Nvlink {
    pub state: NvlinkState,
    pub active_links: u32,
    pub total_links: u32,
}

/// What NVML said about one link index.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LinkReading {
    /// The call succeeded: the link exists and is up (true) or down (false).
    State(bool),
    /// NVML_ERROR_NOT_SUPPORTED: no link at this index (or no NVLink at all).
    NotSupported,
    /// Any other failure: unknown, not evidence either way.
    Error,
}

/// Classify a card's NVLink from its per-link readings, in link order.
///
/// * every reading NotSupported -> `unsupported` (the silicon has none);
/// * at least one link answered -> `active` if any is up, else `inactive`;
/// * nothing answered and something failed for another reason -> None,
///   "not reported", the same as `gpu.py` when `nvlink -s` printed nothing.
pub fn nvlink_from_links(readings: &[LinkReading]) -> Option<Nvlink> {
    let mut total = 0u32;
    let mut active = 0u32;
    let mut other_error = false;
    for r in readings {
        match r {
            LinkReading::State(up) => {
                total += 1;
                if *up {
                    active += 1;
                }
            }
            LinkReading::NotSupported => {}
            LinkReading::Error => other_error = true,
        }
    }
    if total > 0 {
        let state = if active > 0 {
            NvlinkState::Active
        } else {
            NvlinkState::Inactive
        };
        return Some(Nvlink {
            state,
            active_links: active,
            total_links: total,
        });
    }
    if other_error || readings.is_empty() {
        return None;
    }
    Some(Nvlink {
        state: NvlinkState::Unsupported,
        active_links: 0,
        total_links: 0,
    })
}

/// nvmlGpuTopologyLevel_t -> the `nvidia-smi topo -m` legend code.
/// Values are the C enum's: INTERNAL 0, SINGLE 10, MULTIPLE 20,
/// HOSTBRIDGE 30, NODE 40, SYSTEM 50.
pub fn topo_label(level: u32) -> Option<&'static str> {
    match level {
        0 => Some("X"),
        10 => Some("PIX"),
        20 => Some("PXB"),
        30 => Some("PHB"),
        40 => Some("NODE"),
        50 => Some("SYS"),
        _ => None,
    }
}

/// The legend code for a pair joined by `links` active NVLinks, else the
/// PCIe path. `topo -m` prints NV# whenever a bond exists, whatever the PCIe
/// distance.
pub fn topo_cell(nvlinks_between: u32, pcie_level: Option<u32>) -> String {
    if nvlinks_between > 0 {
        return format!("NV{nvlinks_between}");
    }
    pcie_level.and_then(topo_label).unwrap_or("?").to_string()
}

/// Bytes -> MiB rounded to nearest, which is what nvidia-smi prints
/// (a plain shift floors: 402.6 MiB reserved shows as 403 in nvidia-smi).
pub fn mib_round(bytes: u64) -> u64 {
    (bytes + (1 << 19)) >> 20
}

/// nvmlPstates_t -> "P0".."P15"; NVML_PSTATE_UNKNOWN (32) -> None.
pub fn pstate_label(raw: u32) -> Option<String> {
    if raw <= 15 {
        Some(format!("P{raw}"))
    } else {
        None
    }
}

/// CUDA compute capability as the float `gpu.py` stores (8.6, 12.0).
pub fn compute_cap(major: i32, minor: i32) -> Option<f64> {
    if major <= 0 || !(0..=9).contains(&minor) {
        return None;
    }
    format!("{major}.{minor}").parse().ok()
}

/// The CUDA version the driver supports, as nvidia-smi prints it ("13.3"),
/// from NVML's integer (major * 1000 + minor * 10). None for 0 or less,
/// which a driver without CUDA support reports.
pub fn cuda_version_label(v: i32) -> Option<String> {
    if v <= 0 {
        return None;
    }
    Some(format!("{}.{}", v / 1000, (v % 1000) / 10))
}

#[derive(Debug, Clone, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Gpu {
    pub index: u32,
    pub uuid: String,
    pub name: String,
    pub memory_total_mib: u64,
    pub memory_used_mib: u64,
    pub memory_free_mib: u64,
    pub utilization_pct: Option<u32>,
    pub compute_cap: Option<f64>,
    pub bus_id: Option<String>,
    pub temperature_c: Option<u32>,
    pub fan_pct: Option<u32>,
    pub power_w: Option<f64>,
    pub power_limit_w: Option<f64>,
    pub ecc_enabled: Option<bool>,
    pub pstate: Option<String>,
    pub sm_clock_mhz: Option<u32>,
    pub sm_clock_max_mhz: Option<u32>,
    pub mem_clock_mhz: Option<u32>,
    pub mem_clock_max_mhz: Option<u32>,
    pub pcie_gen_current: Option<u32>,
    pub pcie_gen_max: Option<u32>,
    pub pcie_width_current: Option<u32>,
    pub pcie_width_max: Option<u32>,
    pub pcie_gen_gpu_max: Option<u32>,
    pub temp_slowdown_c: Option<u32>,
    pub temp_shutdown_c: Option<u32>,
    pub temp_max_operating_c: Option<u32>,
    pub nvlink: Option<Nvlink>,
    pub throttle: Option<Throttle>,
}

#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct App {
    pub pid: u32,
    pub gpu_uuid: String,
    pub process_name: String,
    pub memory_mib: u64,
}

#[derive(Debug, Clone, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Topology {
    pub indices: Vec<u32>,
    pub matrix: Vec<Vec<String>>,
}

#[derive(Debug, Clone, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Snapshot {
    pub driver_version: Option<String>,
    pub cuda_version: Option<String>,
    pub gpus: Vec<Gpu>,
    pub apps: Vec<App>,
    pub topology: Option<Topology>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn throttle_idle_only() {
        let t = throttle_from_mask(0x1);
        assert!(t.idle);
        assert!(!t.sw_thermal && !t.hw_thermal && !t.sw_power_cap);
        assert!(!t.hw_slowdown && !t.hw_power_brake);
        assert_eq!(t.mask, 1);
    }

    #[test]
    fn throttle_thermal_and_power() {
        let t = throttle_from_mask(0x20 | 0x40 | 0x4 | 0x8 | 0x80);
        assert!(
            t.sw_thermal && t.hw_thermal && t.sw_power_cap && t.hw_slowdown && t.hw_power_brake
        );
        assert!(!t.idle);
    }

    #[test]
    fn nvlink_unsupported_when_every_link_not_supported() {
        let r = vec![LinkReading::NotSupported; 18];
        let n = nvlink_from_links(&r).unwrap();
        assert_eq!(n.state, NvlinkState::Unsupported);
        assert_eq!((n.active_links, n.total_links), (0, 0));
    }

    #[test]
    fn nvlink_inactive_counts_links_that_answered() {
        // Quadro RTX 5000 without a bridge, as read on real hardware:
        // link 0 answers "down", the rest are NOT_SUPPORTED.
        let mut r = vec![LinkReading::NotSupported; 18];
        r[0] = LinkReading::State(false);
        let n = nvlink_from_links(&r).unwrap();
        assert_eq!(n.state, NvlinkState::Inactive);
        assert_eq!((n.active_links, n.total_links), (0, 1));
    }

    #[test]
    fn nvlink_active() {
        let mut r = vec![LinkReading::NotSupported; 18];
        r[0] = LinkReading::State(true);
        r[1] = LinkReading::State(true);
        r[2] = LinkReading::State(false);
        let n = nvlink_from_links(&r).unwrap();
        assert_eq!(n.state, NvlinkState::Active);
        assert_eq!((n.active_links, n.total_links), (2, 3));
    }

    #[test]
    fn nvlink_unknown_on_other_errors_is_not_reported() {
        let mut r = vec![LinkReading::NotSupported; 18];
        r[0] = LinkReading::Error;
        assert_eq!(nvlink_from_links(&r), None);
        assert_eq!(nvlink_from_links(&[]), None);
    }

    #[test]
    fn topo_labels_match_the_smi_legend() {
        assert_eq!(topo_label(10), Some("PIX"));
        assert_eq!(topo_label(20), Some("PXB"));
        assert_eq!(topo_label(30), Some("PHB"));
        assert_eq!(topo_label(40), Some("NODE"));
        assert_eq!(topo_label(50), Some("SYS"));
        assert_eq!(topo_label(7), None);
    }

    #[test]
    fn topo_cell_prefers_nvlink_bond() {
        assert_eq!(topo_cell(4, Some(50)), "NV4");
        assert_eq!(topo_cell(0, Some(30)), "PHB");
        assert_eq!(topo_cell(0, None), "?");
    }

    #[test]
    fn mib_rounds_to_nearest_like_nvidia_smi() {
        assert_eq!(mib_round(16_376 << 20), 16_376);
        assert_eq!(mib_round((402 << 20) + 700 * 1024), 403);
        assert_eq!(mib_round((169 << 20) + 100 * 1024), 169);
        assert_eq!(mib_round(0), 0);
    }

    #[test]
    fn pstate_labels() {
        assert_eq!(pstate_label(0).as_deref(), Some("P0"));
        assert_eq!(pstate_label(8).as_deref(), Some("P8"));
        assert_eq!(pstate_label(32), None);
    }

    #[test]
    fn compute_cap_floats() {
        assert_eq!(compute_cap(8, 6), Some(8.6));
        assert_eq!(compute_cap(7, 5), Some(7.5));
        assert_eq!(compute_cap(12, 0), Some(12.0));
        assert_eq!(compute_cap(0, 0), None);
    }

    #[test]
    fn cuda_version_labels() {
        assert_eq!(cuda_version_label(13030).as_deref(), Some("13.3"));
        assert_eq!(cuda_version_label(12040).as_deref(), Some("12.4"));
        assert_eq!(cuda_version_label(11080).as_deref(), Some("11.8"));
        assert_eq!(cuda_version_label(13000).as_deref(), Some("13.0"));
        assert_eq!(cuda_version_label(0), None);
    }
}

#[cfg(all(test, feature = "serde"))]
mod serde_tests {
    use super::Snapshot;

    #[test]
    fn serde_round_trips_the_fixture_dict() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tests/fixtures/nvml_vs_nvidia_smi_two_cards.json"
        );
        let doc: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
        let mut nvml = doc["nvml"].clone();
        // The fixture predates `cuda_version`; the dict the module returns
        // always carries the key (null when unknown), so the model does too.
        nvml.as_object_mut()
            .unwrap()
            .entry("cuda_version")
            .or_insert(serde_json::Value::Null);
        let snap: Snapshot = serde_json::from_value(nvml.clone()).unwrap();
        assert_eq!(serde_json::to_value(&snap).unwrap(), nvml);
    }
}
