//! One NVML pass over every GPU. Each field degrades to None on its own,
//! exactly as `gpu.py` treats an "[N/A]" column: a passively cooled card has
//! no fan, a card in a VM often has no power sensor, and neither is a zero.

use nvml_wrapper::enum_wrappers::device::{Clock, TemperatureSensor, TemperatureThreshold};
use nvml_wrapper::enums::device::UsedGpuMemory;
use nvml_wrapper::error::NvmlError;
use nvml_wrapper::{Device, Nvml};

#[cfg(target_os = "linux")]
use crate::model::topo_cell;
use crate::model::{
    compute_cap, cuda_version_label, mib_round, nvlink_from_links, pstate_label,
    throttle_from_mask, App, Gpu, LinkReading, Snapshot, Topology,
};

/// NVML_NVLINK_MAX_LINKS in current nvml.h.
const MAX_NVLINKS: u32 = 18;

/// The GPU's own PCIe generation ceiling. nvml-wrapper does not wrap
/// nvmlDeviceGetGpuMaxPcieLinkGeneration, so call the loaded symbol.
fn gpu_max_pcie_gen(nvml: &Nvml, dev: &Device) -> Option<u32> {
    let sym = nvml
        .lib()
        .nvmlDeviceGetGpuMaxPcieLinkGeneration
        .as_ref()
        .ok()?;
    let mut gen: std::os::raw::c_uint = 0;
    // SAFETY: the handle is live for the borrow of `dev`, and the out
    // pointer is a valid c_uint.
    let rc = unsafe { sym(dev.handle(), &mut gen) };
    if rc == 0 {
        Some(gen)
    } else {
        None
    }
}

fn link_readings(dev: &Device) -> Vec<LinkReading> {
    (0..MAX_NVLINKS)
        .map(|l| match dev.link_wrapper_for(l).is_active() {
            Ok(up) => LinkReading::State(up),
            Err(NvmlError::NotSupported) | Err(NvmlError::InvalidArg) => LinkReading::NotSupported,
            Err(_) => LinkReading::Error,
        })
        .collect()
}

/// Active NVLinks from `dev` whose far end is the card at `peer_bus_id`. Used by the
/// topology reading, which NVML offers on Linux only.
#[cfg(target_os = "linux")]
fn nvlinks_to(dev: &Device, peer_bus_id: &str) -> u32 {
    let mut n = 0;
    for l in 0..MAX_NVLINKS {
        let link = dev.link_wrapper_for(l);
        if !matches!(link.is_active(), Ok(true)) {
            continue;
        }
        if let Ok(remote) = link.remote_pci_info() {
            if remote.bus_id.eq_ignore_ascii_case(peer_bus_id) {
                n += 1;
            }
        }
    }
    n
}

fn read_gpu(nvml: &Nvml, index: u32, dev: &Device) -> Result<Gpu, NvmlError> {
    // Identity and memory are the row's spine: a card whose UUID or memory
    // cannot be read fails the snapshot (see `snapshot`).
    let uuid = dev.uuid()?;
    let name = dev.name()?;
    let mem = dev.memory_info()?;

    let cc = dev.cuda_compute_capability().ok();
    let ecc = dev.is_ecc_enabled().ok().map(|s| s.currently_enabled);
    let throttle = dev
        .current_throttle_reasons()
        .ok()
        .map(|r| throttle_from_mask(r.bits()));

    Ok(Gpu {
        index,
        uuid,
        name,
        memory_total_mib: mib_round(mem.total),
        memory_used_mib: mib_round(mem.used),
        memory_free_mib: mib_round(mem.free),
        utilization_pct: dev.utilization_rates().ok().map(|u| u.gpu),
        compute_cap: cc.and_then(|c| compute_cap(c.major, c.minor)),
        bus_id: dev.pci_info().ok().map(|p| p.bus_id),
        temperature_c: dev.temperature(TemperatureSensor::Gpu).ok(),
        fan_pct: dev.fan_speed(0).ok(),
        power_w: dev.power_usage().ok().map(|mw| f64::from(mw) / 1000.0),
        power_limit_w: dev
            .power_management_limit()
            .ok()
            .map(|mw| f64::from(mw) / 1000.0),
        ecc_enabled: ecc,
        pstate: dev
            .performance_state()
            .ok()
            .and_then(|p| pstate_label(p.as_c())),
        sm_clock_mhz: dev.clock_info(Clock::SM).ok(),
        sm_clock_max_mhz: dev.max_clock_info(Clock::SM).ok(),
        mem_clock_mhz: dev.clock_info(Clock::Memory).ok(),
        mem_clock_max_mhz: dev.max_clock_info(Clock::Memory).ok(),
        pcie_gen_current: dev.current_pcie_link_gen().ok(),
        pcie_gen_max: dev.max_pcie_link_gen().ok(),
        pcie_width_current: dev.current_pcie_link_width().ok(),
        pcie_width_max: dev.max_pcie_link_width().ok(),
        pcie_gen_gpu_max: gpu_max_pcie_gen(nvml, dev),
        temp_slowdown_c: dev
            .temperature_threshold(TemperatureThreshold::Slowdown)
            .ok(),
        temp_shutdown_c: dev
            .temperature_threshold(TemperatureThreshold::Shutdown)
            .ok(),
        temp_max_operating_c: dev.temperature_threshold(TemperatureThreshold::GpuMax).ok(),
        nvlink: nvlink_from_links(&link_readings(dev)),
        throttle,
    })
}

/// Processes holding memory on one card. A process whose memory NVML cannot
/// report (MIG, WSL, some consumer cards: NVML_VALUE_NOT_AVAILABLE) is left
/// out, as gpu.py's CSV parser drops nvidia-smi's "[N/A]" rows: "not
/// reported" is never shown as 0 MiB.
fn read_apps(nvml: &Nvml, dev: &Device, gpu_uuid: &str) -> Vec<App> {
    let procs = match dev.running_compute_processes() {
        Ok(p) => p,
        Err(_) => return Vec::new(),
    };
    procs
        .into_iter()
        .filter_map(|p| match p.used_gpu_memory {
            UsedGpuMemory::Used(b) => Some(App {
                pid: p.pid,
                gpu_uuid: gpu_uuid.to_string(),
                process_name: nvml.sys_process_name(p.pid, 256).unwrap_or_default(),
                memory_mib: mib_round(b),
            }),
            UsedGpuMemory::Unavailable => None,
        })
        .collect()
}

#[cfg(target_os = "linux")]
fn read_topology(nvml: &Nvml, gpus: &[Gpu]) -> Option<Topology> {
    if gpus.is_empty() {
        return None;
    }
    let mut matrix = Vec::with_capacity(gpus.len());
    for a in gpus {
        let dev_a = nvml.device_by_index(a.index).ok()?;
        let mut row = Vec::with_capacity(gpus.len());
        for b in gpus {
            if a.index == b.index {
                row.push("X".to_string());
                continue;
            }
            let dev_b = nvml.device_by_index(b.index).ok()?;
            let bonds = b
                .bus_id
                .as_deref()
                .map(|bus| nvlinks_to(&dev_a, bus))
                .unwrap_or(0);
            let level = dev_a.topology_common_ancestor(dev_b).ok().map(|l| l.as_c());
            row.push(topo_cell(bonds, level));
        }
        matrix.push(row);
    }
    Some(Topology {
        indices: gpus.iter().map(|g| g.index).collect(),
        matrix,
    })
}

#[cfg(not(target_os = "linux"))]
fn read_topology(_nvml: &Nvml, _gpus: &[Gpu]) -> Option<Topology> {
    None
}

/// Why a snapshot failed, and on which card when it was one card.
#[derive(Debug)]
pub struct SnapshotError {
    pub gpu: Option<u32>,
    pub source: NvmlError,
}

impl std::fmt::Display for SnapshotError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.gpu {
            Some(i) => write!(f, "GPU {i}: {}", self.source),
            None => write!(f, "{}", self.source),
        }
    }
}

/// Read every card, or fail.
///
/// A card NVML counts but cannot read (fallen off the bus, GpuLost, a wedged
/// handle) fails the WHOLE snapshot rather than being left out: a shorter list
/// would read as a healthy box with fewer GPUs, keep the probe "ok" and skip
/// the nvidia-smi fallback. Failing hands the probe to nvidia-smi, which
/// reports the box as failing, as it did before NVML.
pub fn snapshot(nvml: &Nvml) -> Result<Snapshot, SnapshotError> {
    let count = nvml
        .device_count()
        .map_err(|source| SnapshotError { gpu: None, source })?;
    let mut gpus = Vec::new();
    let mut apps = Vec::new();
    for i in 0..count {
        let dev = nvml.device_by_index(i).map_err(|source| SnapshotError {
            gpu: Some(i),
            source,
        })?;
        let g = read_gpu(nvml, i, &dev).map_err(|source| SnapshotError {
            gpu: Some(i),
            source,
        })?;
        apps.extend(read_apps(nvml, &dev, &g.uuid));
        gpus.push(g);
    }
    let topology = read_topology(nvml, &gpus);
    Ok(Snapshot {
        driver_version: nvml.sys_driver_version().ok(),
        cuda_version: nvml
            .sys_cuda_driver_version()
            .ok()
            .and_then(cuda_version_label),
        gpus,
        apps,
        topology,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn snapshot_error_names_the_card() {
        let e = SnapshotError {
            gpu: Some(1),
            source: NvmlError::GpuLost,
        };
        assert!(e.to_string().starts_with("GPU 1: "), "{e}");
        let whole = SnapshotError {
            gpu: None,
            source: NvmlError::Unknown,
        };
        assert!(!whole.to_string().starts_with("GPU "), "{whole}");
    }
}
