//! The GPU probe, ported from `app/system/gpu.py`: NVML first (through `nvml::NvmlGate`),
//! nvidia-smi when NVML gives nothing, and the probe health both of them record.
//!
//! `GpuProbe` owns what the Python module kept in globals: the probe health, the 60 s
//! static-facts / PCIe-caps / NVLink-speed caches, the throttle spelling memory and the
//! set of cards already warned about for having no utilization counter.
//!
//! Dispatch is on the deployment profile, never the build target. The apple profile's
//! readings (ioreg, the capacity sysctls, Metal; `apple.rs`) are behind `apple_snapshot`
//! / `apple_gpus`, `apple_capacity` and `apple_memory` below; they never record the
//! (nvidia) probe health.

pub mod apple;
pub mod health;
pub(crate) mod log;
pub mod nvml;
pub mod run;
pub mod smi;
pub mod types;

use std::collections::HashSet;
use std::future::Future;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use tokio::time::Instant;

use crate::config::{py_repr, ProbeMode, Profile};
use apple::{
    parse_ioreg_agx, parse_ioreg_agx_info, parse_sysctl_uint, read_capacity_sysctls,
    read_memory_pressure, MemoryPressure, MetalCeiling, SystemMetal, UnifiedReadings,
    IOREG_AGX_CMD, IOREG_TIMEOUT, MEMORYSTATUS_LEVEL_CMD, MEMORY_PROBE_TIMEOUT, MEMSIZE_CMD,
    MEMSIZE_USABLE_CMD, SWAPUSAGE_CMD, VM_STAT_CMD, WIRED_LIMIT_CMD,
};
use health::HealthTracker;
use nvml::{fmt_seconds, NvmlGate, NvmlSource, Snapshot};
use run::{RunOutcome, Runner};
use smi::{
    first_line, merge_static_facts, parse_compute_apps_csv, parse_nvidia_smi_csv,
    parse_nvidia_smi_live_csv, parse_nvlink_status, parse_pcie_caps_csv, parse_temperature_limits,
    parse_throttle_reasons_csv, parse_topology_matrix, NVIDIA_SMI_APPS_CMD, NVIDIA_SMI_CMD,
    NVIDIA_SMI_LIVE_CMD, NVIDIA_SMI_NVLINK_CMD, NVIDIA_SMI_PCIE_CAPS_CMD, NVIDIA_SMI_TEMP_CMD,
    NVIDIA_SMI_THROTTLE_CMDS, NVIDIA_SMI_TOPO_CMD,
};
use types::{
    GpuComputeApp, GpuInfo, GpuLive, GpuProbeHealth, GpuProbeState, GpuSnapshot, GpuTopology,
    NvlinkState, NvlinkStatus, StaticGpuFacts, ThrottleReasons,
};

/// Every nvidia-smi run's timeout (`_run_nvidia_smi`'s default).
pub const NVIDIA_SMI_TIMEOUT: Duration = Duration::from_secs(5);

/// How long the static facts are kept (`STATIC_FACTS_TTL_SECONDS`): links don't come and
/// go at runtime and thermal thresholds are firmware constants.
pub const STATIC_FACTS_TTL: Duration = Duration::from_secs(60);

/// Whether a nvidia-smi run is one of the per-card queries that record probe health.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Probe {
    Primary,
    Optional,
}

/// `_StaticFactsCache`: no lock across the probe, so two callers that miss together both
/// probe, as in Python.
#[derive(Default)]
struct FactsCache {
    cached: Mutex<Option<(Instant, StaticGpuFacts)>>,
}

impl FactsCache {
    async fn get(&self, probe: impl Future<Output = StaticGpuFacts>) -> StaticGpuFacts {
        let now = Instant::now();
        {
            let cached = self.cached.lock().unwrap_or_else(|p| p.into_inner());
            if let Some((at, facts)) = cached.as_ref() {
                if now.duration_since(*at) < STATIC_FACTS_TTL {
                    return facts.clone();
                }
            }
        }
        let facts = probe.await;
        *self.cached.lock().unwrap_or_else(|p| p.into_inner()) = Some((now, facts.clone()));
        facts
    }
}

pub struct GpuProbe<R: Runner, N: NvmlSource> {
    profile: Profile,
    runner: R,
    nvml: NvmlGate<N>,
    health: HealthTracker,
    static_facts: FactsCache,
    pcie_caps: FactsCache,
    nvlink_speed: FactsCache,
    /// `_ThrottleProbe._preferred`: the spelling that answered last.
    throttle_preferred: Mutex<usize>,
    /// `_nvml_no_util_warned`.
    nvml_no_util_warned: Mutex<HashSet<i64>>,
    /// The Metal device ceiling (`apple/metal.py`); its device cache lives inside.
    metal: Arc<dyn MetalCeiling>,
}

impl<R: Runner, N: NvmlSource> GpuProbe<R, N> {
    pub fn new(profile: Profile, mode: ProbeMode, runner: R, nvml: N) -> GpuProbe<R, N> {
        GpuProbe::with_gate(profile, runner, NvmlGate::new(nvml, mode))
    }

    pub fn with_gate(profile: Profile, runner: R, nvml: NvmlGate<N>) -> GpuProbe<R, N> {
        GpuProbe {
            profile,
            runner,
            nvml,
            health: HealthTracker::default(),
            static_facts: FactsCache::default(),
            pcie_caps: FactsCache::default(),
            nvlink_speed: FactsCache::default(),
            throttle_preferred: Mutex::new(0),
            nvml_no_util_warned: Mutex::new(HashSet::new()),
            metal: Arc::new(SystemMetal::new()),
        }
    }

    /// The same probe reading the Metal ceiling from `metal` (a test double, in tests).
    pub fn with_metal(mut self, metal: impl MetalCeiling) -> GpuProbe<R, N> {
        self.metal = Arc::new(metal);
        self
    }

    pub fn runner(&self) -> &R {
        &self.runner
    }

    pub fn profile(&self) -> Profile {
        self.profile
    }

    /// The last-known probe state; reads memory only, never runs a probe.
    pub fn health(&self) -> GpuProbeHealth {
        self.health.get()
    }

    /// `gpu_nvml.snapshot()`: the raw NVML reading, or `None` to use nvidia-smi. Records
    /// no probe health.
    pub async fn nvml_raw(&self) -> Option<Snapshot> {
        self.nvml.snapshot().await
    }

    /// `query_gpus()`: the per-card readings the stats sampler stores; `[]` when the probe
    /// failed.
    pub async fn query_gpus(&self) -> Vec<GpuInfo> {
        if self.profile == Profile::Apple {
            return self.apple_gpus().await;
        }
        if let Some(raw) = self.nvml.snapshot().await {
            self.health.record_primary(GpuProbeState::Ok, None);
            return self
                .gpus_from_nvml(&raw)
                .into_iter()
                .map(|g| GpuInfo {
                    index: g.index,
                    name: g.name,
                    memory_total_mib: g.memory_total_mib,
                    memory_used_mib: g.memory_used_mib,
                    utilization_pct: g.utilization_pct,
                    power_w: g.power_w,
                })
                .collect();
        }
        match self.run_nvidia_smi(NVIDIA_SMI_CMD, Probe::Primary).await {
            Some(stdout) => parse_nvidia_smi_csv(&stdout),
            None => Vec::new(),
        }
    }

    /// `query_gpu_snapshot()`: per-card stats, telemetry and compute holders. A failed
    /// probe gives empty lists and the reason in `probe_error`, never an error.
    pub async fn query_gpu_snapshot(&self) -> GpuSnapshot {
        if self.profile == Profile::Apple {
            return self.apple_snapshot().await;
        }
        if let Some(snapshot) = self.nvml_snapshot().await {
            return snapshot;
        }
        let Some(live_out) = self
            .run_nvidia_smi(NVIDIA_SMI_LIVE_CMD, Probe::Primary)
            .await
        else {
            // The reason nvidia-smi gave (#255); the generic text only when none was recorded.
            let error = self.health.get().error.filter(|e| !e.is_empty());
            return GpuSnapshot {
                probe_error: Some(error.unwrap_or_else(|| "nvidia-smi unavailable".into())),
                ..GpuSnapshot::default()
            };
        };
        let mut gpus = parse_nvidia_smi_live_csv(&live_out);
        let (apps_out, facts, throttle) = tokio::join!(
            self.run_nvidia_smi(NVIDIA_SMI_APPS_CMD, Probe::Optional),
            self.static_facts.get(self.probe_static_facts()),
            self.throttle_reasons(),
        );
        let apps = apps_out
            .map(|out| parse_compute_apps_csv(&out))
            .unwrap_or_default();
        merge_static_facts(&mut gpus, &facts);
        for g in &mut gpus {
            g.throttle = throttle.get(&g.index).cloned();
        }
        GpuSnapshot {
            gpus,
            apps,
            probe_error: None,
            topology: facts.topology,
        }
    }

    // ---- the apple profile ---------------------------------------------------------------

    /// `_apple_capacity()`: `hw.memsize`, the two capacity sysctls and the Metal ceiling,
    /// each `None` when unread. Python runs them one after the other; here they run
    /// together (the same commands and answer; 5 s at worst instead of 15 s).
    pub async fn apple_capacity(&self) -> UnifiedReadings {
        let metal = Arc::clone(&self.metal);
        let (memsize, usable, wired, device_ceiling) = tokio::join!(
            self.run_apple(&MEMSIZE_CMD, IOREG_TIMEOUT),
            self.run_apple(&MEMSIZE_USABLE_CMD, IOREG_TIMEOUT),
            self.run_apple(&WIRED_LIMIT_CMD, IOREG_TIMEOUT),
            // Off the async threads, as `asyncio.to_thread(metal.device_ceiling)`: the
            // first call creates the Metal device (tens of ms).
            async move {
                tokio::task::spawn_blocking(move || metal.ceiling())
                    .await
                    .unwrap_or(None)
            },
        );
        let sysctls = read_capacity_sysctls(|argv| {
            if argv == MEMSIZE_USABLE_CMD {
                usable.clone()
            } else if argv == WIRED_LIMIT_CMD {
                wired.clone()
            } else {
                None
            }
        });
        UnifiedReadings {
            memsize: parse_sysctl_uint(memsize.as_deref().unwrap_or_default()),
            memsize_usable: sysctls.memsize_usable,
            wired_limit_mb: sysctls.wired_limit_mb,
            device_ceiling,
        }
    }

    /// `apple.memory.read_memory_pressure(routes_shell._run)`: `vm_stat`, the swap usage
    /// and the memory-pressure level, each probe at 2 s and each field `None` when unread.
    pub async fn apple_memory(&self) -> MemoryPressure {
        let (vm_stat, swap, level) = tokio::join!(
            self.run_apple(&VM_STAT_CMD, MEMORY_PROBE_TIMEOUT),
            self.run_apple(&SWAPUSAGE_CMD, MEMORY_PROBE_TIMEOUT),
            self.run_apple(&MEMORYSTATUS_LEVEL_CMD, MEMORY_PROBE_TIMEOUT),
        );
        read_memory_pressure(|argv| {
            if argv == VM_STAT_CMD {
                vm_stat.clone()
            } else if argv == SWAPUSAGE_CMD {
                swap.clone()
            } else if argv == MEMORYSTATUS_LEVEL_CMD {
                level.clone()
            } else {
                None
            }
        })
    }

    /// `_apple_budget_mib()`: the device budget in MiB (0 when `hw.memsize` is unread).
    async fn apple_budget_mib(&self) -> i64 {
        self.apple_capacity().await.device_budget() / (1 << 20)
    }

    /// The apple `query_gpu_snapshot`: the ioreg rows; no per-process attribution on
    /// Apple, so `apps` is always empty.
    async fn apple_snapshot(&self) -> GpuSnapshot {
        let Some(out) = self.run_apple(&IOREG_AGX_CMD, IOREG_TIMEOUT).await else {
            return GpuSnapshot {
                probe_error: Some("ioreg AGXAccelerator unavailable".into()),
                ..GpuSnapshot::default()
            };
        };
        GpuSnapshot {
            gpus: parse_ioreg_agx(&out, self.apple_budget_mib().await),
            apps: Vec::new(),
            probe_error: None,
            topology: None,
        }
    }

    /// The apple `query_gpus`: `[]` when ioreg failed.
    async fn apple_gpus(&self) -> Vec<GpuInfo> {
        match self.run_apple(&IOREG_AGX_CMD, IOREG_TIMEOUT).await {
            Some(out) => parse_ioreg_agx_info(&out, self.apple_budget_mib().await),
            None => Vec::new(),
        }
    }

    /// `_run_ioreg` / `routes_shell._run`: stdout on exit 0, else `None`. A missing
    /// program, a timeout (killed and reaped) or a non-zero exit is just `None`; nothing
    /// is logged and the probe health is not touched.
    async fn run_apple(&self, argv: &[&str], timeout: Duration) -> Option<String> {
        match self.runner.run(argv, timeout).await {
            RunOutcome::Ok(stdout) => Some(stdout),
            _ => None,
        }
    }

    // ---- nvidia-smi ----------------------------------------------------------------------

    /// `_run_nvidia_smi`: stdout, or `None` when it failed. A primary probe's failure is
    /// recorded in the probe health with the reason nvidia-smi gave; an optional probe's
    /// is only a debug line.
    async fn run_nvidia_smi(&self, argv: &[&str], probe: Probe) -> Option<String> {
        let (state, error) = match self.runner.run(argv, NVIDIA_SMI_TIMEOUT).await {
            RunOutcome::Ok(stdout) => {
                if probe == Probe::Primary {
                    self.health.record_primary(GpuProbeState::Ok, None);
                }
                return Some(stdout);
            }
            RunOutcome::NotFound => (GpuProbeState::Absent, "nvidia-smi not found".to_string()),
            RunOutcome::TimedOut => (
                GpuProbeState::Failing,
                format!(
                    "nvidia-smi did not answer within {} s",
                    fmt_seconds(NVIDIA_SMI_TIMEOUT)
                ),
            ),
            RunOutcome::Exit {
                code,
                stdout,
                stderr,
            } => {
                let mut detail = first_line(&[&stdout, &stderr]);
                if detail.is_empty() {
                    detail = "no output".into();
                }
                (
                    GpuProbeState::Failing,
                    format!("nvidia-smi exit {code}: {detail}"),
                )
            }
            // Python lets this OSError escape; here it is a failure like any other.
            RunOutcome::SpawnFailed(e) => (
                GpuProbeState::Failing,
                format!("nvidia-smi could not be started: {e}"),
            ),
        };
        if probe == Probe::Primary {
            self.health.record_primary(state, Some(error));
        } else {
            let args: Vec<String> = argv.iter().skip(1).take(2).map(|a| py_repr(a)).collect();
            log::debug(format!(
                "optional nvidia-smi probe failed ([{}]): {error}",
                args.join(", ")
            ));
        }
        None
    }

    /// `_probe_static_facts`: the four static probes, each degrading on its own.
    async fn probe_static_facts(&self) -> StaticGpuFacts {
        let (nvlink_out, temp_out, caps_out, topo_out) = tokio::join!(
            self.run_nvidia_smi(NVIDIA_SMI_NVLINK_CMD, Probe::Optional),
            self.run_nvidia_smi(NVIDIA_SMI_TEMP_CMD, Probe::Optional),
            self.run_nvidia_smi(NVIDIA_SMI_PCIE_CAPS_CMD, Probe::Optional),
            self.run_nvidia_smi(NVIDIA_SMI_TOPO_CMD, Probe::Optional),
        );
        StaticGpuFacts {
            nvlink: nvlink_out
                .map(|o| parse_nvlink_status(&o))
                .unwrap_or_default(),
            temps: temp_out
                .map(|o| parse_temperature_limits(&o))
                .unwrap_or_default(),
            pcie_caps: caps_out
                .map(|o| parse_pcie_caps_csv(&o))
                .unwrap_or_default(),
            topology: topo_out.and_then(|o| parse_topology_matrix(&o)),
        }
    }

    /// `_probe_pcie_caps`: the host-side PCIe ceiling NVML does not export.
    async fn probe_pcie_caps(&self) -> StaticGpuFacts {
        let out = self
            .run_nvidia_smi(NVIDIA_SMI_PCIE_CAPS_CMD, Probe::Optional)
            .await;
        StaticGpuFacts {
            pcie_caps: out.map(|o| parse_pcie_caps_csv(&o)).unwrap_or_default(),
            ..StaticGpuFacts::default()
        }
    }

    /// `_probe_nvlink_speed`: the per-link speed NVML's state call does not carry.
    async fn probe_nvlink_speed(&self) -> StaticGpuFacts {
        let out = self
            .run_nvidia_smi(NVIDIA_SMI_NVLINK_CMD, Probe::Optional)
            .await;
        StaticGpuFacts {
            nvlink: out.map(|o| parse_nvlink_status(&o)).unwrap_or_default(),
            ..StaticGpuFacts::default()
        }
    }

    /// `_ThrottleProbe.get`: the spelling that answered last first, then the others; the
    /// one that answers is remembered. `{}` when neither does.
    async fn throttle_reasons(&self) -> std::collections::HashMap<i64, ThrottleReasons> {
        let preferred = *self
            .throttle_preferred
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        let order = std::iter::once(preferred)
            .chain((0..NVIDIA_SMI_THROTTLE_CMDS.len()).filter(|&i| i != preferred));
        for i in order {
            let Some(out) = self
                .run_nvidia_smi(NVIDIA_SMI_THROTTLE_CMDS[i], Probe::Optional)
                .await
            else {
                continue;
            };
            *self
                .throttle_preferred
                .lock()
                .unwrap_or_else(|p| p.into_inner()) = i;
            return parse_throttle_reasons_csv(&out);
        }
        std::collections::HashMap::new()
    }

    // ---- NVML ----------------------------------------------------------------------------

    /// `_nvml_snapshot`: the NVML reading as a GpuSnapshot, or `None` to use nvidia-smi.
    async fn nvml_snapshot(&self) -> Option<GpuSnapshot> {
        let raw = self.nvml.snapshot().await?;
        self.health.record_primary(GpuProbeState::Ok, None);
        let mut gpus = self.gpus_from_nvml(&raw);
        let caps = self.pcie_caps.get(self.probe_pcie_caps()).await.pcie_caps;
        for g in &mut gpus {
            if let Some(c) = caps.get(&g.index) {
                g.pcie_gen_host_max = c.host_max_gen;
                if g.pcie_gen_gpu_max.is_none() {
                    g.pcie_gen_gpu_max = c.gpu_max_gen;
                }
            }
        }
        let active = |g: &GpuLive| {
            g.nvlink
                .as_ref()
                .is_some_and(|n| n.state == NvlinkState::Active)
        };
        if gpus.iter().any(active) {
            let speeds = self
                .nvlink_speed
                .get(self.probe_nvlink_speed())
                .await
                .nvlink;
            for g in &mut gpus {
                if !active(g) {
                    continue;
                }
                if let (Some(link), Some(smi)) = (g.nvlink.as_mut(), speeds.get(&g.index)) {
                    link.link_speed_gbs = smi.link_speed_gbs;
                }
            }
        }
        let listed: HashSet<i64> = gpus.iter().map(|g| g.index).collect();
        Some(GpuSnapshot {
            gpus,
            apps: apps_from_nvml(&raw),
            probe_error: None,
            topology: topology_from_nvml(&raw, &listed),
        })
    }

    /// `_gpus_from_nvml`: a card without a utilization reading is left out (as an "[N/A]"
    /// utilization row is on the nvidia-smi path), with one warning per card.
    fn gpus_from_nvml(&self, raw: &Snapshot) -> Vec<GpuLive> {
        let mut out = Vec::new();
        for g in &raw.gpus {
            let index = i64::from(g.index);
            let Some(utilization) = g.utilization_pct else {
                let mut warned = self
                    .nvml_no_util_warned
                    .lock()
                    .unwrap_or_else(|p| p.into_inner());
                if warned.insert(index) {
                    log::warning(format!(
                        "NVML: GPU {index} reports no utilization; it is left out"
                    ));
                }
                continue;
            };
            out.push(GpuLive {
                index,
                uuid: g.uuid.clone(),
                name: g.name.clone(),
                memory_total_mib: g.memory_total_mib as i64,
                memory_used_mib: g.memory_used_mib as i64,
                memory_free_mib: g.memory_free_mib as i64,
                utilization_pct: i64::from(utilization),
                compute_cap: g.compute_cap,
                bus_id: g.bus_id.clone(),
                temperature_c: g.temperature_c.map(i64::from),
                fan_pct: g.fan_pct.map(i64::from),
                power_w: g.power_w,
                power_limit_w: g.power_limit_w,
                ecc_enabled: g.ecc_enabled,
                pstate: g.pstate.clone(),
                sm_clock_mhz: g.sm_clock_mhz.map(i64::from),
                sm_clock_max_mhz: g.sm_clock_max_mhz.map(i64::from),
                mem_clock_mhz: g.mem_clock_mhz.map(i64::from),
                mem_clock_max_mhz: g.mem_clock_max_mhz.map(i64::from),
                pcie_gen_current: g.pcie_gen_current.map(i64::from),
                pcie_gen_max: g.pcie_gen_max.map(i64::from),
                pcie_width_current: g.pcie_width_current.map(i64::from),
                pcie_width_max: g.pcie_width_max.map(i64::from),
                pcie_gen_gpu_max: g.pcie_gen_gpu_max.map(i64::from),
                pcie_gen_host_max: None,
                temp_slowdown_c: g.temp_slowdown_c.map(i64::from),
                temp_shutdown_c: g.temp_shutdown_c.map(i64::from),
                temp_max_operating_c: g.temp_max_operating_c.map(i64::from),
                // NVML has no per-link speed in the state call: None ("not reported"),
                // never 0 GB/s.
                nvlink: g.nvlink.as_ref().map(|n| NvlinkStatus {
                    state: match n.state {
                        nvml::NvlinkState::Unsupported => NvlinkState::Unsupported,
                        nvml::NvlinkState::Inactive => NvlinkState::Inactive,
                        nvml::NvlinkState::Active => NvlinkState::Active,
                    },
                    active_links: i64::from(n.active_links),
                    total_links: i64::from(n.total_links),
                    link_speed_gbs: None,
                }),
                throttle: g.throttle.as_ref().map(|t| ThrottleReasons {
                    mask: i64::try_from(t.mask).ok(),
                    sw_thermal: Some(t.sw_thermal),
                    hw_thermal: Some(t.hw_thermal),
                    sw_power_cap: Some(t.sw_power_cap),
                    hw_slowdown: Some(t.hw_slowdown),
                    hw_power_brake: Some(t.hw_power_brake),
                    idle: Some(t.idle),
                }),
            });
        }
        out
    }
}

/// `_apps_from_nvml`.
fn apps_from_nvml(raw: &Snapshot) -> Vec<GpuComputeApp> {
    raw.apps
        .iter()
        .map(|a| GpuComputeApp {
            pid: i64::from(a.pid),
            gpu_uuid: a.gpu_uuid.clone(),
            process_name: a.process_name.clone(),
            memory_mib: a.memory_mib as i64,
        })
        .collect()
}

/// `_topology_from_nvml`: the matrix over the listed cards only, rows and columns.
fn topology_from_nvml(raw: &Snapshot, listed: &HashSet<i64>) -> Option<GpuTopology> {
    let t = raw.topology.as_ref()?;
    let indices: Vec<i64> = t.indices.iter().map(|&i| i64::from(i)).collect();
    let keep: Vec<usize> = (0..indices.len())
        .filter(|&k| listed.contains(&indices[k]))
        .collect();
    if keep.is_empty() {
        return None;
    }
    // Python indexes the matrix directly; a short row would raise there. Here the cell is
    // left blank rather than failing the whole snapshot.
    let cell = |r: usize, c: usize| {
        t.matrix
            .get(r)
            .and_then(|row| row.get(c))
            .cloned()
            .unwrap_or_default()
    };
    Some(GpuTopology {
        indices: keep.iter().map(|&k| indices[k]).collect(),
        matrix: keep
            .iter()
            .map(|&r| keep.iter().map(|&c| cell(r, c)).collect())
            .collect(),
    })
}

#[cfg(test)]
mod tests;
