//! The Python parser tests (`tests/unit/system/test_gpu_parse.py`,
//! `test_gpu_telemetry_parse.py`, `test_gpu_pcie_parse.py`, `test_gpu_dials_parse.py`),
//! same inputs, same outputs. The probe-level cases of those files are golden vectors or
//! `gpu::tests`.

use super::*;

fn live(index: i64, uuid: &str, name: &str, mem: (i64, i64, i64), util: i64) -> GpuLive {
    GpuLive {
        index,
        uuid: uuid.into(),
        name: name.into(),
        memory_total_mib: mem.0,
        memory_used_mib: mem.1,
        memory_free_mib: mem.2,
        utilization_pct: util,
        ..GpuLive::default()
    }
}

// ---- test_gpu_parse.py -----------------------------------------------------------------

#[test]
fn parse_nvidia_smi_csv_4_gpus() {
    let out = "0, NVIDIA A100-SXM4-40GB, 40960, 1024, 5\n\
               1, NVIDIA A100-SXM4-40GB, 40960, 0, 0\n\
               2, NVIDIA A100-SXM4-40GB, 40960, 0, 0\n\
               3, NVIDIA A100-SXM4-40GB, 40960, 24576, 95\n";
    let gpus = parse_nvidia_smi_csv(out);
    assert_eq!(gpus.len(), 4);
    assert_eq!(
        gpus[0],
        GpuInfo {
            index: 0,
            name: "NVIDIA A100-SXM4-40GB".into(),
            memory_total_mib: 40960,
            memory_used_mib: 1024,
            utilization_pct: 5,
            power_w: None,
        }
    );
    assert_eq!(gpus[3].utilization_pct, 95);
}

#[test]
fn parse_nvidia_smi_csv_handles_empty() {
    assert_eq!(parse_nvidia_smi_csv(""), vec![]);
}

#[test]
fn parse_nvidia_smi_csv_skips_malformed() {
    let out = "0, NVIDIA, 40960, 1024, 5\nbroken\n1, NVIDIA, 40960, 0, 0\n";
    let idx: Vec<i64> = parse_nvidia_smi_csv(out).iter().map(|g| g.index).collect();
    assert_eq!(idx, vec![0, 1]);
}

#[test]
fn parse_nvidia_smi_csv_power_column() {
    let out = "0, A, 100, 1, 2, 12.5\n1, B, 100, 1, 2, [Not Supported]\n2, C, x, 1, 2, 3\n";
    let gpus = parse_nvidia_smi_csv(out);
    assert_eq!(gpus.len(), 2);
    assert_eq!(gpus[0].power_w, Some(12.5));
    assert_eq!(gpus[1].power_w, None);
}

#[test]
fn parse_nvidia_smi_live_csv_two_gpus() {
    let out = "0, GPU-aaaa-1111, NVIDIA RTX A4000, 16376, 12450, 3926, 87, 8.6\n\
               1, GPU-bbbb-2222, NVIDIA RTX A4000, 16376, 100, 16276, 0, 8.6\n";
    let gpus = parse_nvidia_smi_live_csv(out);
    assert_eq!(gpus.len(), 2);
    let mut want = live(
        0,
        "GPU-aaaa-1111",
        "NVIDIA RTX A4000",
        (16376, 12450, 3926),
        87,
    );
    want.compute_cap = Some(8.6);
    assert_eq!(gpus[0], want);
    assert_eq!(gpus[1].memory_free_mib, 16276);
    assert_eq!(gpus[1].compute_cap, Some(8.6));
}

#[test]
fn parse_nvidia_smi_live_csv_compute_cap_not_supported() {
    let out = "0, GPU-a, NVIDIA RTX A4000, 16376, 100, 16276, 0, [Not Supported]\n\
               1, GPU-b, NVIDIA RTX A4000, 16376, 100, 16276, 0, [N/A]\n\
               2, GPU-c, NVIDIA RTX A4000, 16376, 0, 16376, 0, 7.5\n";
    let gpus = parse_nvidia_smi_live_csv(out);
    assert_eq!(
        gpus.iter().map(|g| g.index).collect::<Vec<_>>(),
        vec![0, 1, 2]
    );
    assert_eq!(gpus[0].compute_cap, None);
    assert_eq!(gpus[1].compute_cap, None);
    assert_eq!(gpus[2].compute_cap, Some(7.5));
}

#[test]
fn parse_nvidia_smi_live_csv_skips_malformed() {
    let out = "0, GPU-a, NVIDIA RTX A4000, 16376, 100, 16276, 0, 8.6\n\
               1, GPU-b, NVIDIA RTX A4000, 16376, 100, 16276\n\
               2, GPU-c, NVIDIA RTX A4000, notanumber, 0, 16376, 0, 8.6\n\
               3, GPU-d, NVIDIA RTX A4000, 16376, 0, 16376, 0, 8.6\n";
    let idx: Vec<i64> = parse_nvidia_smi_live_csv(out)
        .iter()
        .map(|g| g.index)
        .collect();
    assert_eq!(idx, vec![0, 3]);
}

#[test]
fn parse_compute_apps_csv_basic() {
    let out = "12345, GPU-aaaa-1111, vllm-worker, 12400\n67890, GPU-bbbb-2222, python, 5500\n";
    assert_eq!(
        parse_compute_apps_csv(out),
        vec![
            GpuComputeApp {
                pid: 12345,
                gpu_uuid: "GPU-aaaa-1111".into(),
                process_name: "vllm-worker".into(),
                memory_mib: 12400
            },
            GpuComputeApp {
                pid: 67890,
                gpu_uuid: "GPU-bbbb-2222".into(),
                process_name: "python".into(),
                memory_mib: 5500
            },
        ]
    );
}

#[test]
fn parse_compute_apps_csv_skips_non_numeric_memory() {
    let out = "12345, GPU-a, vllm-worker, [Not Supported]\n67890, GPU-b, python, 5500\n";
    let pids: Vec<i64> = parse_compute_apps_csv(out).iter().map(|a| a.pid).collect();
    assert_eq!(pids, vec![67890]);
}

#[test]
fn parse_compute_apps_csv_handles_empty() {
    assert_eq!(parse_compute_apps_csv(""), vec![]);
}

#[test]
fn parse_nvidia_smi_csv_4_gpus_unchanged_includes_name() {
    let gpus = parse_nvidia_smi_csv("0, NVIDIA RTX A4000, 16376, 1024, 5\n");
    assert_eq!(
        gpus,
        vec![GpuInfo {
            index: 0,
            name: "NVIDIA RTX A4000".into(),
            memory_total_mib: 16376,
            memory_used_mib: 1024,
            utilization_pct: 5,
            power_w: None,
        }]
    );
}

// ---- test_gpu_pcie_parse.py ------------------------------------------------------------

const LIVE_PCIE: &str = "0, GPU-aaaa, NVIDIA RTX A4000, 16376, 14137, 2239, 0, 8.6, \
    00000000:01:00.0, 35, 41, 12.68, 140.00, Disabled, P8, 210, 1, 3, 4, 16\n\
    1, GPU-bbbb, Quadro RTX 5000, 15360, 13818, 1542, 0, 7.5, \
    00000000:02:00.0, 29, 33, 12.23, 230.00, Enabled, P8, 300, 1, 3, 16, 16\n";

const PCIE_CAPS: &str = "0, 4, 4\n1, 3, 4\n";

#[test]
fn parse_live_csv_pcie_columns() {
    let gpus = parse_nvidia_smi_live_csv(LIVE_PCIE);
    let (a4000, rtx5000) = (&gpus[0], &gpus[1]);
    assert_eq!(
        (a4000.pcie_gen_current, a4000.pcie_gen_max),
        (Some(1), Some(3))
    );
    assert_eq!(
        (a4000.pcie_width_current, a4000.pcie_width_max),
        (Some(4), Some(16))
    );
    assert_eq!(
        (rtx5000.pcie_width_current, rtx5000.pcie_width_max),
        (Some(16), Some(16))
    );
    assert_eq!(a4000.pcie_gen_gpu_max, None);
    assert_eq!(a4000.pcie_gen_host_max, None);
}

#[test]
fn parse_live_csv_16_col_rows_have_no_pcie() {
    let out = "0, GPU-a, NVIDIA RTX A4000, 16376, 100, 16276, 0, 8.6, \
               00000000:01:00.0, 41, 30, 20.0, 140.00, Disabled, P0, 1560\n";
    let gpu = &parse_nvidia_smi_live_csv(out)[0];
    assert_eq!(gpu.temperature_c, Some(41));
    assert_eq!(gpu.pcie_gen_current, None);
    assert_eq!(gpu.pcie_width_max, None);
}

#[test]
fn parse_live_csv_pcie_na_stays_none_not_zero() {
    let out = "0, GPU-a, NVIDIA RTX A4000, 16376, 100, 16276, 0, 8.6, \
               00000000:01:00.0, 41, 30, 20.0, 140.00, Disabled, P0, 1560, [N/A], [N/A], [N/A], [N/A]\n";
    let gpu = &parse_nvidia_smi_live_csv(out)[0];
    assert_eq!(gpu.pcie_gen_current, None);
    assert_eq!(gpu.pcie_gen_max, None);
    assert_eq!(gpu.pcie_width_current, None);
    assert_eq!(gpu.pcie_width_max, None);
}

#[test]
fn parse_pcie_caps() {
    let caps = parse_pcie_caps_csv(PCIE_CAPS);
    assert_eq!(
        caps,
        HashMap::from([
            (
                0,
                PcieCaps {
                    gpu_max_gen: Some(4),
                    host_max_gen: Some(4)
                }
            ),
            (
                1,
                PcieCaps {
                    gpu_max_gen: Some(3),
                    host_max_gen: Some(4)
                }
            ),
        ])
    );
}

#[test]
fn parse_pcie_caps_na_and_malformed() {
    let caps = parse_pcie_caps_csv("0, [N/A], 4\nbroken\n1, 3, [Not Supported]\n");
    assert_eq!(
        caps,
        HashMap::from([
            (
                0,
                PcieCaps {
                    gpu_max_gen: None,
                    host_max_gen: Some(4)
                }
            ),
            (
                1,
                PcieCaps {
                    gpu_max_gen: Some(3),
                    host_max_gen: None
                }
            ),
        ])
    );
}

#[test]
fn merge_attaches_pcie_caps_by_index() {
    let mut gpus = parse_nvidia_smi_live_csv(LIVE_PCIE);
    let facts = StaticGpuFacts {
        pcie_caps: parse_pcie_caps_csv(PCIE_CAPS),
        ..StaticGpuFacts::default()
    };
    merge_static_facts(&mut gpus, &facts);
    assert_eq!(
        (gpus[0].pcie_gen_gpu_max, gpus[0].pcie_gen_host_max),
        (Some(4), Some(4))
    );
    assert_eq!(
        (gpus[1].pcie_gen_gpu_max, gpus[1].pcie_gen_host_max),
        (Some(3), Some(4))
    );
    assert_eq!(gpus[0].pcie_gen_max, Some(3));
}

// ---- test_gpu_telemetry_parse.py -------------------------------------------------------

const LIVE_HETERO: &str = "0, GPU-aaaa, NVIDIA RTX A4000, 16376, 14137, 2239, 0, 8.6, \
    00000000:01:00.0, 35, 41, 12.68, 140.00, Disabled, P8, 210\n\
    1, GPU-bbbb, Quadro RTX 5000, 15360, 13818, 1542, 0, 7.5, \
    00000000:02:00.0, 29, 33, 12.23, 230.00, Enabled, P8, 300\n";

#[test]
fn parse_live_csv_heterogeneous_two_card_host() {
    let gpus = parse_nvidia_smi_live_csv(LIVE_HETERO);
    let names: Vec<&str> = gpus.iter().map(|g| g.name.as_str()).collect();
    assert_eq!(names, vec!["NVIDIA RTX A4000", "Quadro RTX 5000"]);
    let (a, b) = (&gpus[0], &gpus[1]);
    assert_eq!((a.memory_total_mib, b.memory_total_mib), (16376, 15360));
    assert_eq!(
        (a.power_limit_w, b.power_limit_w),
        (Some(140.0), Some(230.0))
    );
    assert_eq!((a.ecc_enabled, b.ecc_enabled), (Some(false), Some(true)));
    assert_eq!((a.temperature_c, b.temperature_c), (Some(35), Some(29)));
    assert_eq!((a.fan_pct, b.fan_pct), (Some(41), Some(33)));
    assert_eq!((a.power_w, b.power_w), (Some(12.68), Some(12.23)));
    assert_eq!(
        (a.pstate.as_deref(), b.pstate.as_deref()),
        (Some("P8"), Some("P8"))
    );
    assert_eq!((a.sm_clock_mhz, b.sm_clock_mhz), (Some(210), Some(300)));
    assert_eq!(
        (a.bus_id.as_deref(), b.bus_id.as_deref()),
        (Some("00000000:01:00.0"), Some("00000000:02:00.0"))
    );
    assert_eq!(a.nvlink, None);
    assert_eq!(a.temp_slowdown_c, None);
}

#[test]
fn parse_live_csv_missing_sensors_stay_none_not_zero() {
    let out = "0, GPU-a, NVIDIA RTX A4000, 16376, 100, 16276, 0, 8.6, \
               00000000:01:00.0, 41, [N/A], [N/A], [N/A], [N/A], P0, 1560\n\
               1, GPU-b, NVIDIA RTX A4000, 16376, 100, 16276, 0, 8.6, \
               00000000:02:00.0, 40, 0, 0.00, 140.00, Disabled, P8, [Not Supported]\n";
    let gpus = parse_nvidia_smi_live_csv(out);
    let (vm, real) = (&gpus[0], &gpus[1]);
    assert_eq!(vm.fan_pct, None);
    assert_eq!(vm.power_w, None);
    assert_eq!(vm.power_limit_w, None);
    assert_eq!(vm.ecc_enabled, None);
    assert_eq!(vm.temperature_c, Some(41));
    assert_eq!(real.fan_pct, Some(0));
    assert_eq!(real.power_w, Some(0.0));
    assert_eq!(real.ecc_enabled, Some(false));
    assert_eq!(real.sm_clock_mhz, None);
}

#[test]
fn parse_live_csv_legacy_8_col_rows_keep_parsing() {
    let gpu =
        &parse_nvidia_smi_live_csv("0, GPU-a, NVIDIA RTX A4000, 16376, 100, 16276, 0, 8.6\n")[0];
    assert_eq!(gpu.compute_cap, Some(8.6));
    assert_eq!((gpu.temperature_c, gpu.power_w), (None, None));
    assert_eq!(gpu.bus_id, None);
}

#[test]
fn parse_live_csv_unrecognised_ecc_value_is_not_reported() {
    let out = "0, GPU-a, NVIDIA RTX A4000, 16376, 100, 16276, 0, 8.6, \
               00000000:01:00.0, 41, 30, 20.0, 140.00, Pending, P0, 1560\n";
    assert_eq!(parse_nvidia_smi_live_csv(out)[0].ecc_enabled, None);
}

const NVLINK_THREE_STATES: &str = "\
GPU 0: NVIDIA RTX A4000 (UUID: GPU-c70cc88f-417f-faf3-9238-292380156520)
Device does not have or support Nvlink
GPU 1: Quadro RTX 5000 (UUID: GPU-c01ce12b-7986-694b-9b2c-0da9306f5ded)
NVML: Unable to retrieve Nvlink information as all links are inActive
GPU 2: NVIDIA A100-SXM4-40GB (UUID: GPU-7fded661-d216-81c9-bd6d-4d3c0941a4a7)
\t Link 0: 25 GB/s
\t Link 1: 25 GB/s
\t Link 2: <inactive>
\t Link 3: 25 GB/s
";

#[test]
fn parse_nvlink_three_states() {
    let status = parse_nvlink_status(NVLINK_THREE_STATES);
    assert_eq!(status[&0], NvlinkStatus::bare(NvlinkState::Unsupported));
    assert_eq!(status[&1], NvlinkStatus::bare(NvlinkState::Inactive));
    assert_eq!(
        status[&2],
        NvlinkStatus {
            state: NvlinkState::Active,
            active_links: 3,
            total_links: 4,
            link_speed_gbs: Some(25.0),
        }
    );
}

#[test]
fn parse_nvlink_verdict_on_header_line() {
    let out = "GPU 0: NVIDIA RTX A4000 (UUID: GPU-aaaa) Device does not have or support Nvlink\n\
               GPU 1: Quadro RTX 5000 (UUID: GPU-bbbb) NVML: Unable to retrieve Nvlink \
               information as all links are inActive\n";
    let status = parse_nvlink_status(out);
    assert_eq!(status[&0].state, NvlinkState::Unsupported);
    assert_eq!(status[&1].state, NvlinkState::Inactive);
}

#[test]
fn parse_nvlink_all_links_listed_inactive_is_inactive() {
    let out = "GPU 0: NVIDIA A100 (UUID: GPU-a)\n\t Link 0: <inactive>\n\t Link 1: <inactive>\n";
    assert_eq!(
        parse_nvlink_status(out)[&0],
        NvlinkStatus {
            state: NvlinkState::Inactive,
            active_links: 0,
            total_links: 2,
            link_speed_gbs: None,
        }
    );
}

#[test]
fn parse_nvlink_header_with_nothing_after_it_is_not_reported() {
    assert!(parse_nvlink_status("GPU 0: NVIDIA RTX A4000 (UUID: GPU-a)\n").is_empty());
}

#[test]
fn parse_nvlink_empty() {
    assert!(parse_nvlink_status("").is_empty());
}

const TEMP_REPORT: &str = "
==============NVSMI LOG==============

Timestamp                                              : Sun Sep  6 08:21:38 2026
Driver Version                                         : 610.57.04 [Deprecated; will be removed in CUDA 14.0. Use KMD Version instead]
CUDA Version                                           : 13.3 [Deprecated; will be removed in CUDA 14.0. Use CUDA UMD Version instead]
KMD Version                                            : 610.57.04
CUDA UMD Version                                       : 13.3

Attached GPUs                                          : 2
GPU 00000000:01:00.0
    Temperature
        GPU Current Temp                               : 79 C
        GPU Current T.Limit Temp                       : N/A
        GPU Shutdown Temp                              : 103 C
        GPU Slowdown Temp                              : 100 C
        GPU Max Operating Temp                         : 98 C
        GPU Target Temperature Specification           : 90 C
        Memory Current Temp                            : N/A
        Memory Max Operating Temp                      : N/A

GPU 00000000:02:00.0
    Temperature
        GPU Current Temp                               : 29 C
        GPU Shutdown Temp                              : N/A
        GPU Slowdown Temp                              : N/A
        GPU Max Operating Temp                         : N/A

";

#[test]
fn parse_temperature_limits_by_bus_id() {
    let limits = parse_temperature_limits(TEMP_REPORT);
    assert_eq!(
        limits["00000000:01:00.0"],
        TempLimits {
            slowdown_c: Some(100),
            shutdown_c: Some(103),
            max_operating_c: Some(98),
        }
    );
    assert_eq!(limits["00000000:02:00.0"], TempLimits::default());
}

#[test]
fn parse_temperature_limits_empty() {
    assert!(parse_temperature_limits("").is_empty());
}

#[test]
fn merge_static_facts_joins_by_index_and_bus_id() {
    let mut gpus = parse_nvidia_smi_live_csv(LIVE_HETERO);
    let facts = StaticGpuFacts {
        nvlink: HashMap::from([
            (0, NvlinkStatus::bare(NvlinkState::Unsupported)),
            (1, NvlinkStatus::bare(NvlinkState::Inactive)),
        ]),
        temps: HashMap::from([(
            "00000000:02:00.0".to_string(),
            TempLimits {
                slowdown_c: Some(89),
                shutdown_c: Some(94),
                max_operating_c: Some(88),
            },
        )]),
        ..StaticGpuFacts::default()
    };
    merge_static_facts(&mut gpus, &facts);
    assert_eq!(
        gpus[0].nvlink,
        Some(NvlinkStatus::bare(NvlinkState::Unsupported))
    );
    assert_eq!(
        gpus[1].nvlink,
        Some(NvlinkStatus::bare(NvlinkState::Inactive))
    );
    assert_eq!(gpus[0].temp_slowdown_c, None);
    assert_eq!(
        (
            gpus[1].temp_slowdown_c,
            gpus[1].temp_shutdown_c,
            gpus[1].temp_max_operating_c
        ),
        (Some(89), Some(94), Some(88))
    );
}

// ---- test_gpu_dials_parse.py -----------------------------------------------------------

const LIVE_THROTTLED: &str = "0, GPU-a, NVIDIA RTX A4000, 16376, 15155, 1221, 100, 8.6, \
    00000000:01:00.0, 93, 89, 112.40, 140.00, Disabled, P2, 1350, 4, 4, 16, 16, 2100, 6501, 7001\n\
    1, GPU-b, NVIDIA RTX A4000, 16376, 15155, 1221, 100, 8.6, \
    00000000:02:00.0, 91, 77, 110.60, 140.00, Disabled, P2, 1560, 4, 4, 16, 16, 2100, 6501, 7001\n";

#[test]
fn parse_live_csv_clock_columns() {
    let gpus = parse_nvidia_smi_live_csv(LIVE_THROTTLED);
    let (g0, g1) = (&gpus[0], &gpus[1]);
    assert_eq!(
        (g0.sm_clock_mhz, g0.sm_clock_max_mhz),
        (Some(1350), Some(2100))
    );
    assert_eq!(
        (g0.mem_clock_mhz, g0.mem_clock_max_mhz),
        (Some(6501), Some(7001))
    );
    assert_eq!(g1.sm_clock_mhz, Some(1560));
    assert_eq!(
        (g0.pcie_width_current, g0.pcie_width_max),
        (Some(16), Some(16))
    );
    assert_eq!(g0.temperature_c, Some(93));
    assert_eq!(g0.utilization_pct, 100);
}

#[test]
fn parse_live_csv_20_col_rows_have_no_clock_ceilings() {
    let out = "0, GPU-a, NVIDIA RTX A4000, 16376, 100, 16276, 0, 8.6, \
               00000000:01:00.0, 41, 30, 20.0, 140.00, Disabled, P0, 1560, 1, 3, 16, 16\n";
    let gpu = &parse_nvidia_smi_live_csv(out)[0];
    assert_eq!(gpu.sm_clock_mhz, Some(1560));
    assert_eq!(gpu.sm_clock_max_mhz, None);
    assert_eq!((gpu.mem_clock_mhz, gpu.mem_clock_max_mhz), (None, None));
}

#[test]
fn parse_live_csv_clock_na_stays_none_not_zero() {
    let out = "0, GPU-a, NVIDIA RTX A4000, 16376, 100, 16276, 0, 8.6, \
               00000000:01:00.0, 41, 30, 20.0, 140.00, Disabled, P0, 210, 1, 3, 16, 16, \
               [N/A], [Not Supported], [N/A]\n";
    let gpu = &parse_nvidia_smi_live_csv(out)[0];
    assert_eq!(gpu.sm_clock_mhz, Some(210));
    assert_eq!(gpu.sm_clock_max_mhz, None);
    assert_eq!(gpu.mem_clock_mhz, None);
    assert_eq!(gpu.mem_clock_max_mhz, None);
}

const THROTTLE_THERMAL: &str = "0, 0x0000000000000020, Active, Not Active, Not Active\n\
    1, 0x0000000000000020, Active, Not Active, Not Active\n\
    2, 0x0000000000000020, Active, Not Active, Not Active\n\
    3, 0x0000000000000020, Active, Not Active, Not Active\n";

fn sorted_keys<V>(m: &HashMap<i64, V>) -> Vec<i64> {
    let mut k: Vec<i64> = m.keys().copied().collect();
    k.sort();
    k
}

#[test]
fn parse_throttle_reasons_thermal_host() {
    let reasons = parse_throttle_reasons_csv(THROTTLE_THERMAL);
    assert_eq!(sorted_keys(&reasons), vec![0, 1, 2, 3]);
    assert_eq!(
        reasons[&0],
        ThrottleReasons {
            mask: Some(0x20),
            sw_thermal: Some(true),
            hw_thermal: Some(false),
            sw_power_cap: Some(false),
            hw_slowdown: Some(false),
            hw_power_brake: Some(false),
            idle: Some(false),
        }
    );
}

#[test]
fn parse_throttle_reasons_idle_card_is_not_throttled() {
    let r =
        &parse_throttle_reasons_csv("0, 0x0000000000000001, Not Active, Not Active, Not Active\n")
            [&0];
    assert_eq!(r.idle, Some(true));
    assert_eq!(
        (r.sw_thermal, r.hw_thermal, r.sw_power_cap, r.hw_slowdown),
        (Some(false), Some(false), Some(false), Some(false))
    );
}

#[test]
fn parse_throttle_reasons_distinguishes_power_cap_from_thermal() {
    let out = "0, 0x0000000000000004, Not Active, Not Active, Active\n\
               1, 0x0000000000000048, Not Active, Active, Not Active\n\
               2, 0x0000000000000080, Not Active, Not Active, Not Active\n";
    let r = parse_throttle_reasons_csv(out);
    assert_eq!(
        (r[&0].sw_power_cap, r[&0].sw_thermal, r[&0].hw_thermal),
        (Some(true), Some(false), Some(false))
    );
    assert_eq!(
        (r[&1].hw_thermal, r[&1].hw_slowdown, r[&1].sw_thermal),
        (Some(true), Some(true), Some(false))
    );
    assert_eq!(r[&2].hw_power_brake, Some(true));
    assert_eq!(
        (r[&2].sw_thermal, r[&2].sw_power_cap),
        (Some(false), Some(false))
    );
}

#[test]
fn parse_throttle_reasons_mask_fills_in_na_named_columns() {
    let r = &parse_throttle_reasons_csv("0, 0x0000000000000020, [N/A], [N/A], [N/A]\n")[&0];
    assert_eq!(r.sw_thermal, Some(true));
    assert_eq!((r.hw_thermal, r.sw_power_cap), (Some(false), Some(false)));
}

#[test]
fn parse_throttle_reasons_everything_na_is_unknown_not_false() {
    let r = &parse_throttle_reasons_csv("0, [N/A], [N/A], [N/A], [N/A]\n")[&0];
    assert_eq!(*r, ThrottleReasons::default());
}

#[test]
fn parse_throttle_reasons_skips_malformed() {
    let r = parse_throttle_reasons_csv(
        "broken\n0, 0x20, Active, Not Active\n1, 0x0, Not Active, Not Active, Not Active\n",
    );
    assert_eq!(sorted_keys(&r), vec![1]);
}

const TOPO_NO_NVLINK: &str = "\tGPU0\tGPU1\tGPU2\tGPU3\tCPU Affinity\tNUMA Affinity\tGPU NUMA ID\n\
GPU0\t X \tPHB\tPHB\tPHB\t0-27\t0\t\tN/A\n\
GPU1\tPHB\t X \tPHB\tPHB\t0-27\t0\t\tN/A\n\
GPU2\tPHB\tPHB\t X \tPHB\t0-27\t0\t\tN/A\n\
GPU3\tPHB\tPHB\tPHB\t X \t0-27\t0\t\tN/A\n\
\n\
Legend:\n\
\n\
  X    = Self\n\
  SYS  = Connection traversing PCIe as well as the SMP interconnect between NUMA nodes (e.g., QPI/UPI)\n\
  PHB  = Connection traversing PCIe as well as a PCIe Host Bridge (typically the CPU)\n\
  NV#  = Connection traversing a bonded set of # NVLinks\n";

const TOPO_BRIDGED_PAIRS: &str = "\tGPU0\tGPU1\tGPU2\tGPU3\tCPU Affinity\tNUMA Affinity\n\
GPU0\t X \tNV2\tPHB\tPHB\t0-63\t0\n\
GPU1\tNV2\t X \tPHB\tPHB\t0-63\t0\n\
GPU2\tPHB\tPHB\t X \tNV2\t0-63\t0\n\
GPU3\tPHB\tPHB\tNV2\t X \t0-63\t0\n\
\nLegend:\n  X    = Self\n";

const TOPO_FABRIC: &str = "\tGPU0\tGPU1\tGPU2\tGPU3\tNIC0\tNIC1\tCPU Affinity\tNUMA Affinity\n\
GPU0\t X \tNV12\tNV12\tNV12\tPXB\tSYS\t0-31\t0\n\
GPU1\tNV12\t X \tNV12\tNV12\tPXB\tSYS\t0-31\t0\n\
GPU2\tNV12\tNV12\t X \tNV12\tSYS\tPXB\t32-63\t1\n\
GPU3\tNV12\tNV12\tNV12\t X \tSYS\tPXB\t32-63\t1\n\
NIC0\tPXB\tPXB\tSYS\tSYS\t X \tSYS\n\
NIC1\tSYS\tSYS\tPXB\tPXB\tSYS\t X \n\
\nLegend:\n  X    = Self\n\
\nNIC Legend:\n\n  NIC0: mlx5_0\n  NIC1: mlx5_1\n";

fn topo(indices: &[i64], matrix: &[&[&str]]) -> GpuTopology {
    GpuTopology {
        indices: indices.to_vec(),
        matrix: matrix
            .iter()
            .map(|r| r.iter().map(|c| c.to_string()).collect())
            .collect(),
    }
}

#[test]
fn parse_topology_no_nvlink_host() {
    assert_eq!(
        parse_topology_matrix(TOPO_NO_NVLINK),
        Some(topo(
            &[0, 1, 2, 3],
            &[
                &["X", "PHB", "PHB", "PHB"],
                &["PHB", "X", "PHB", "PHB"],
                &["PHB", "PHB", "X", "PHB"],
                &["PHB", "PHB", "PHB", "X"],
            ]
        ))
    );
}

#[test]
fn parse_topology_bridged_pairs() {
    let t = parse_topology_matrix(TOPO_BRIDGED_PAIRS).unwrap();
    assert_eq!(
        (t.matrix[0][1].as_str(), t.matrix[1][0].as_str()),
        ("NV2", "NV2")
    );
    assert_eq!(
        (t.matrix[2][3].as_str(), t.matrix[3][2].as_str()),
        ("NV2", "NV2")
    );
    assert_eq!(
        (t.matrix[0][2].as_str(), t.matrix[1][3].as_str()),
        ("PHB", "PHB")
    );
}

#[test]
fn parse_topology_fabric_drops_nic_rows_and_columns() {
    let t = parse_topology_matrix(TOPO_FABRIC).unwrap();
    assert_eq!(t.indices, vec![0, 1, 2, 3]);
    assert_eq!(t.matrix.len(), 4);
    assert!(t.matrix.iter().all(|r| r.len() == 4));
    for (i, row) in t.matrix.iter().enumerate() {
        for (j, c) in row.iter().enumerate() {
            assert_eq!(c, if i == j { "X" } else { "NV12" });
        }
    }
}

#[test]
fn parse_topology_two_card_mixed_host() {
    let out = "\tGPU0\tGPU1\tCPU Affinity\tNUMA Affinity\tGPU NUMA ID\n\
               GPU0\t X \tPHB\t0-27\t0\t\tN/A\n\
               GPU1\tPHB\t X \t0-27\t0\t\tN/A\n\
               \nLegend:\n";
    assert_eq!(
        parse_topology_matrix(out),
        Some(topo(&[0, 1], &[&["X", "PHB"], &["PHB", "X"]]))
    );
}

#[test]
fn parse_topology_space_separated_build() {
    let out = "        GPU0    GPU1    CPU Affinity    NUMA Affinity\n\
               GPU0     X      NV4     0-15            0\n\
               GPU1    NV4      X      0-15            0\n";
    assert_eq!(
        parse_topology_matrix(out),
        Some(topo(&[0, 1], &[&["X", "NV4"], &["NV4", "X"]]))
    );
}

#[test]
fn parse_topology_sixteen_cards_is_not_capped() {
    let n = 16;
    let mut text = String::from("\t");
    text += &(0..n)
        .map(|i| format!("GPU{i}"))
        .collect::<Vec<_>>()
        .join("\t");
    text += "\tCPU Affinity\n";
    for i in 0..n {
        let cells: Vec<&str> = (0..n)
            .map(|j| if i == j { " X " } else { "NV12" })
            .collect();
        text += &format!("GPU{i}\t{}\t0-95\n", cells.join("\t"));
    }
    let t = parse_topology_matrix(&text).unwrap();
    assert_eq!(t.indices, (0..n as i64).collect::<Vec<_>>());
    assert_eq!(t.matrix.len(), n);
    assert!(t.matrix.iter().all(|r| r.len() == n));
}

#[test]
fn parse_topology_nothing_reported() {
    assert_eq!(parse_topology_matrix(""), None);
    assert_eq!(parse_topology_matrix("No devices were found\n"), None);
}

#[test]
fn parse_topology_missing_row_is_not_reported() {
    let out = "\tGPU0\tGPU1\tGPU2\tGPU3\n\
               GPU0\t X \tPHB\tPHB\tPHB\n\
               GPU1\tPHB\t X \tPHB\tPHB\n\
               GPU2\tPHB\tPHB\t X \tPHB\n";
    assert_eq!(parse_topology_matrix(out), None);
}

#[test]
fn underlined_header_does_not_swallow_gpu_zero() {
    let raw = "\t\x1b[4mGPU0\tGPU1\tGPU2\tGPU3\tCPU Affinity\tNUMA Affinity\tGPU NUMA ID\x1b[0m\n\
               GPU0\t X \tPHB\tPHB\tPHB\t0-15\t0\t\tN/A\n\
               GPU1\tPHB\t X \tPHB\tPHB\t0-15\t0\t\tN/A\n\
               GPU2\tPHB\tPHB\t X \tPHB\t0-15\t0\t\tN/A\n\
               GPU3\tPHB\tPHB\tPHB\t X \t0-15\t0\t\tN/A\n";
    let t = parse_topology_matrix(raw).unwrap();
    assert_eq!(t.indices, vec![0, 1, 2, 3]);
    assert_eq!(t.matrix.len(), 4);
    assert_eq!(t.matrix[0][1], "PHB");
}

// ---- the Python built-ins and first_line ------------------------------------------------

#[test]
fn py_builtins_read_like_python() {
    assert_eq!(py_splitlines("a\r\nb\rc\nd"), vec!["a", "b", "c", "d"]);
    assert_eq!(py_splitlines("a\n\nb\n"), vec!["a", "", "b"]);
    assert_eq!(py_splitlines(""), Vec::<&str>::new());
    assert_eq!(py_int(" +12 "), Some(12));
    assert_eq!(py_int("1_000"), Some(1000));
    assert_eq!(py_int("12.0"), None);
    assert_eq!(py_int("_1"), None);
    assert_eq!(py_float("80.00"), Some(80.0));
    assert_eq!(py_float("1e3"), Some(1000.0));
    assert_eq!(py_float("N/A"), None);
    assert_eq!(py_int_hex("0x0000000000000020"), Some(32));
    assert_eq!(py_int_hex("20"), Some(32));
    assert_eq!(py_int_hex("0xzz"), None);
}

#[test]
fn first_line_reads_stdout_before_stderr_and_caps_at_200_chars() {
    assert_eq!(
        first_line(&[
            b"\n  Failed to initialize NVML: Unknown Error  \n",
            b"other"
        ]),
        "Failed to initialize NVML: Unknown Error"
    );
    assert_eq!(first_line(&[b"", b"\nfrom stderr\n"]), "from stderr");
    assert_eq!(first_line(&[b"", b""]), "");
    let long = "é".repeat(300);
    assert_eq!(first_line(&[long.as_bytes()]).chars().count(), 200);
}
