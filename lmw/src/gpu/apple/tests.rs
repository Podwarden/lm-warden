//! The Python Apple probe tests (`tests/unit/system/test_gpu_apple.py`,
//! `test_apple_capacity_sysctl.py`, `test_apple_memory.py`), same inputs, same outputs;
//! the `device_budget` rows of `tests/unit/models/test_capacity.py`; and the live Metal
//! reading on an Apple Silicon Mac. A Python runner that raises is a runner that returns
//! `None` here (the reader turns both into the same `None` field).
//!
//! Not ported: `parse_agx_facts` and its two tests (no reader in the app), the `darwin`
//! live sysctl test (a host check, not a parser case). The two live readings of
//! `tests/integration/test_apple_telemetry_live.py` (memory pressure, ioreg) are the
//! `#[cfg(target_os = "macos")]` tests at the end, run by `test:macos`.

use super::*;

// ---- test_gpu_apple.py -----------------------------------------------------------------

/// `_entry`: one AGXAccelerator object, then its dictionary.
fn entry(perf: &str, name: Option<&str>) -> String {
    let mut lines = vec![
        "+-o AGXAcceleratorG13X  <class AGXAccelerator, id 0x100000000, retain 3>".to_string(),
        "| {".to_string(),
    ];
    if let Some(name) = name {
        lines.push(format!("|   \"model\" = \"{name}\""));
    }
    lines.push("|   \"gpu-core-count\" = 8".into());
    lines.push("|   \"IOSourceVersion\" = \"341.5.2\"".into());
    if !perf.is_empty() {
        lines.push(format!("|   \"PerformanceStatistics\" = {{{perf}}}"));
    }
    lines.push("| }".into());
    lines.join("\n")
}

const PERF_37: &str = r#""Device Utilization %"=37,"In use system memory"=1395589120"#;

#[test]
fn parse_ioreg_agx_utilization() {
    let gpus = parse_ioreg_agx(&entry(PERF_37, Some("Apple M1")), 11264);
    assert_eq!(gpus[0].utilization_pct, 37);
}

#[test]
fn parse_ioreg_agx_full_entry() {
    // 1395589120 bytes // 2**20 = 1330.07... -> 1330 MiB (floor)
    let gpus = parse_ioreg_agx(&entry(PERF_37, Some("Apple M1")), 11264);
    assert_eq!(gpus.len(), 1);
    assert_eq!(
        gpus[0],
        GpuLive {
            index: 0,
            uuid: "apple-gpu-0".into(),
            name: "Apple M1".into(),
            memory_total_mib: 11264,
            memory_used_mib: 1330,
            memory_free_mib: 11264 - 1330,
            utilization_pct: 37,
            // Every other field None, not 0 / "" / false; compute_cap included.
            ..GpuLive::default()
        }
    );
}

#[test]
fn parse_ioreg_agx_utilization_bounds() {
    let util = |value: &str| {
        let text = entry(
            &format!("\"Device Utilization %\"={value}"),
            Some("Apple M1"),
        );
        parse_ioreg_agx(&text, 1)[0].utilization_pct
    };
    assert_eq!(util("0"), 0);
    assert_eq!(util("100"), 100);
    assert_eq!(util("57"), 57);
    // Outside [0, 100] is not a reading: the "not reported" 0, never clamped.
    assert_eq!(util("101"), 0);
    assert_eq!(util("-5"), 0);
}

#[test]
fn parse_ioreg_agx_used_bytes_floor_and_free_clamp() {
    let text = entry(r#""In use system memory"=1048575"#, Some("Apple M1"));
    let g = &parse_ioreg_agx(&text, 1024)[0];
    assert_eq!(g.memory_used_mib, 0);
    assert_eq!(g.memory_free_mib, 1024);

    let text = entry(r#""In use system memory"=2147483648"#, Some("Apple M1"));
    let g = &parse_ioreg_agx(&text, 1024)[0];
    assert_eq!(g.memory_used_mib, 2048);
    assert_eq!(g.memory_total_mib, 1024);
    assert_eq!(g.memory_free_mib, 0);
}

#[test]
fn parse_ioreg_agx_missing_model_default_name() {
    let g = &parse_ioreg_agx(&entry("", None), 1024)[0];
    assert_eq!(g.name, "Apple GPU");
}

#[test]
fn parse_ioreg_agx_missing_performance_statistics() {
    let g = &parse_ioreg_agx(&entry("", Some("Apple M1")), 1024)[0];
    assert_eq!(g.utilization_pct, 0);
    assert_eq!(g.memory_used_mib, 0);
    assert_eq!(g.memory_total_mib, 1024);
    assert_eq!(g.memory_free_mib, 1024);
}

#[test]
fn parse_ioreg_agx_two_entries_indexed() {
    let out = entry(r#""Device Utilization %"=10"#, Some("Apple M1"))
        + "\n"
        + &entry(r#""Device Utilization %"=20"#, Some("Apple M2"));
    let gpus = parse_ioreg_agx(&out, 11264);
    let pick = |f: fn(&GpuLive) -> String| gpus.iter().map(f).collect::<Vec<_>>();
    assert_eq!(pick(|g| g.index.to_string()), ["0", "1"]);
    assert_eq!(pick(|g| g.uuid.clone()), ["apple-gpu-0", "apple-gpu-1"]);
    assert_eq!(pick(|g| g.name.clone()), ["Apple M1", "Apple M2"]);
    assert_eq!(pick(|g| g.utilization_pct.to_string()), ["10", "20"]);
}

#[test]
fn parse_ioreg_agx_empty_and_garbage() {
    assert_eq!(parse_ioreg_agx("", 1), []);
    assert_eq!(parse_ioreg_agx("not an ioreg dump at all", 1), []);
    assert_eq!(parse_ioreg_agx("| { \"foo\" = 1 }\n", 1), []);
}

#[test]
fn parse_ioreg_agx_info_projects_the_same_parse() {
    let infos = parse_ioreg_agx_info(&entry(PERF_37, Some("Apple M1")), 11264);
    assert_eq!(
        infos,
        [GpuInfo {
            index: 0,
            name: "Apple M1".into(),
            memory_total_mib: 11264,
            memory_used_mib: 1330,
            utilization_pct: 37,
            power_w: None,
        }]
    );
}

/// `_REAL_PERF` / `_REAL_PROPS` / `_REAL_HEADER`: a real Apple M4 on macOS 26.1.
const REAL_PERF: &str = concat!(
    r#"{"In use system memory (driver)"=0,"Alloc system memory"=6339903488,"#,
    r#""Tiler Utilization %"=27,"recoveryCount"=0,"lastRecoveryTime"=0,"#,
    r#""Renderer Utilization %"=27,"TiledSceneBytes"=1474560,"#,
    r#""Device Utilization %"=27,"SplitSceneCount"=0,"Allocated PB Size"=139460608,"#,
    r#""In use system memory"=287178752}"#,
);
const REAL_HEADER: &str = "+-o AGXAcceleratorG16G  <class AGXAcceleratorG16G, id 0x1000003c4, registered, matched, active, busy 0 (24091 ms), retain 72>";

fn real_props() -> Vec<String> {
    vec![
        r#""SchedulerState" = {"Stamps"=(),"BusyWorkQueues"=()}"#.into(),
        r#""IOMatchedAtBoot" = Yes"#.into(),
        r#""vendor-id" = <6b100000>"#.into(),
        r#""AGCInfo" = {"fLastSubmissionPID"=1431,"fSubmissionsSinceLastCheck"=0,"fBusyCount"=0}"#.into(),
        format!(r#""PerformanceStatistics" = {REAL_PERF}"#),
        r#""IOSourceVersion" = "341.11""#.into(),
        r#""IOPowerManagement" = {"CurrentPowerState"=1,"CapabilityFlags"=2,"MaxPowerState"=1,"DriverPowerState"=1}"#.into(),
        r#""model" = "Apple M4""#.into(),
        r#""gpu-core-count" = 8"#.into(),
        r#""IONameMatch" = ("gpu,t8015","gpu,t8027","gpu,t8030","gpu,t8103","gpu,t8122","gpu,t8132")"#.into(),
        r#""IOClass" = "AGXAcceleratorG16G""#.into(),
        concat!(
            r#""IOReportLegend" = ({"IOReportChannels"=((1,6442450945,"Alloc system memory"),"#,
            r#"(2,6442450945,"In use system memory"),(3,6442450945,"GPU Restart Count"))})"#
        )
        .into(),
        r#""SurfaceList" = ()"#.into(),
    ]
}

/// `REAL_IOREG_D2`: `-d 2`, children follow.
fn real_ioreg_d2() -> String {
    let mut lines = vec![REAL_HEADER.to_string(), "  | {".into()];
    lines.extend(real_props().into_iter().map(|p| format!("  |   {p}")));
    lines.extend([
        "  | }".to_string(),
        "  | ".into(),
        "  +-o AGXDeviceUserClient  <class AGXDeviceUserClient, id 0x100000ce7, !registered, !matched, active, busy 0, retain 5>".into(),
        String::new(),
    ]);
    lines.join("\n")
}

/// `REAL_IOREG_D1`: `-d 1`, no children, so no tree art at all.
fn real_ioreg_d1() -> String {
    let mut lines = vec![REAL_HEADER.to_string(), "    {".into()];
    lines.extend(real_props().into_iter().map(|p| format!("      {p}")));
    lines.extend(["    }".to_string(), "    ".into(), String::new()]);
    lines.join("\n")
}

#[test]
fn parse_ioreg_agx_real_capture_both_depths() {
    for text in [real_ioreg_d2(), real_ioreg_d1()] {
        let gpus = parse_ioreg_agx(&text, 11264);
        assert_eq!(gpus.len(), 1);
        let g = &gpus[0];
        assert_eq!(g.name, "Apple M4");
        assert_eq!(g.utilization_pct, 27);
        // 287178752 // 2**20 = 273 (the "(driver)"=0 sibling must not win)
        assert_eq!(g.memory_used_mib, 273);
        assert_eq!(g.memory_total_mib, 11264);
        assert_eq!(g.memory_free_mib, 11264 - 273);
    }
}

#[test]
fn parse_ioreg_agx_header_without_dict_does_not_borrow_next() {
    let text = format!("{REAL_HEADER}\n{}", real_ioreg_d2());
    let utils: Vec<i64> = parse_ioreg_agx(&text, 11264)
        .iter()
        .map(|g| g.utilization_pct)
        .collect();
    assert_eq!(utils, [27]);
}

// ---- test_apple_capacity_sysctl.py -----------------------------------------------------

#[test]
fn parse_sysctl_uint_values() {
    assert_eq!(parse_sysctl_uint("16554000384\n"), Some(16554000384));
    assert_eq!(parse_sysctl_uint("0"), Some(0));
    assert_eq!(parse_sysctl_uint("  100  "), Some(100));
}

#[test]
fn parse_sysctl_uint_invalid() {
    for text in ["", "   ", "-1", "1.5", "abc", "١٢", "1\n2"] {
        assert_eq!(parse_sysctl_uint(text), None, "{text:?}");
    }
}

#[test]
fn parse_sysctl_uint_bound() {
    assert_eq!(parse_sysctl_uint("9223372036854775807"), Some(i64::MAX));
    assert_eq!(parse_sysctl_uint("9223372036854775808"), None);
}

/// A runner answering from a table; an argv not in it fails the test.
fn table_runner<'a>(
    table: &'a [(&'a [&'a str], Option<&'a str>)],
    calls: &'a std::cell::RefCell<Vec<String>>,
) -> impl FnMut(&[&str]) -> Option<String> + 'a {
    move |argv: &[&str]| {
        calls.borrow_mut().push(argv.join(" "));
        let (_, out) = table
            .iter()
            .find(|(a, _)| *a == argv)
            .unwrap_or_else(|| panic!("unexpected argv: {argv:?}"));
        out.map(str::to_string)
    }
}

#[test]
fn read_capacity_sysctls_both_set() {
    let calls = Default::default();
    let table: &[(&[&str], Option<&str>)] = &[
        (&MEMSIZE_USABLE_CMD, Some("16554000384\n")),
        (&WIRED_LIMIT_CMD, Some("4096\n")),
    ];
    let result = read_capacity_sysctls(table_runner(table, &calls));
    assert_eq!(result.memsize_usable, Some(16554000384));
    assert_eq!(result.wired_limit_mb, Some(4096));
    assert_eq!(
        calls.into_inner(),
        [
            "sysctl -n hw.memsize_usable",
            "sysctl -n iogpu.wired_limit_mb"
        ]
    );
}

#[test]
fn read_capacity_sysctls_zero_semantics() {
    let calls = Default::default();
    let table: &[(&[&str], Option<&str>)] = &[
        (&MEMSIZE_USABLE_CMD, Some("0\n")),
        (&WIRED_LIMIT_CMD, Some("0\n")),
    ];
    let result = read_capacity_sysctls(table_runner(table, &calls));
    // Zero usable memory is an unreadable probe; a wired limit of 0 is the OS default.
    assert_eq!(result.memsize_usable, None);
    assert_eq!(result.wired_limit_mb, Some(0));
}

#[test]
fn read_capacity_sysctls_runner_none() {
    // Also `runner_raises` and `runner_raises_non_oserror`: a raise is a None here.
    let result = read_capacity_sysctls(|_| None);
    assert_eq!(result, CapacitySysctls::default());
}

#[test]
fn read_capacity_sysctls_partial_failure_memsize_fails() {
    let calls = Default::default();
    let table: &[(&[&str], Option<&str>)] = &[
        (&MEMSIZE_USABLE_CMD, None),
        (&WIRED_LIMIT_CMD, Some("4096\n")),
    ];
    let result = read_capacity_sysctls(table_runner(table, &calls));
    assert_eq!(result.memsize_usable, None);
    assert_eq!(result.wired_limit_mb, Some(4096));
}

#[test]
fn read_capacity_sysctls_partial_failure_wired_fails() {
    let calls = Default::default();
    let table: &[(&[&str], Option<&str>)] = &[
        (&MEMSIZE_USABLE_CMD, Some("16554000384\n")),
        (&WIRED_LIMIT_CMD, None),
    ];
    let result = read_capacity_sysctls(table_runner(table, &calls));
    assert_eq!(result.memsize_usable, Some(16554000384));
    assert_eq!(result.wired_limit_mb, None);
}

// ---- test_capacity.py: device_budget ---------------------------------------------------

const GIB: i64 = 1 << 30;
const MIB: i64 = 1 << 20;
const M1_MEMSIZE: i64 = 16 * GIB;
const M1_MEMSIZE_USABLE: i64 = 16535624089; // int(15.4 * GIB)
const M1_REAL_CEILING: i64 = 12713115648;

fn readings(
    memsize: Option<i64>,
    usable: Option<i64>,
    wired: Option<i64>,
    ceiling: Option<i64>,
) -> UnifiedReadings {
    UnifiedReadings {
        memsize,
        memsize_usable: usable,
        wired_limit_mb: wired,
        device_ceiling: ceiling,
    }
}

#[test]
fn device_budget_matches_python() {
    let m1 = Some(M1_MEMSIZE);
    #[rustfmt::skip]
    let table: Vec<(&str, UnifiedReadings, i64)> = vec![
        ("capacity_m1_real_ceiling",
            readings(m1, Some(M1_MEMSIZE_USABLE), Some(0), Some(M1_REAL_CEILING)), M1_REAL_CEILING),
        ("known_ceiling_live_m1_low_wired",
            readings(Some(17179869184), Some(16595435520), Some(8192), Some(12713115648)), 8 * GIB),
        ("memsize_unreadable_none",
            readings(None, Some(M1_MEMSIZE_USABLE), None, Some(M1_REAL_CEILING)), 0),
        ("memsize_unreadable_zero",
            readings(Some(0), Some(M1_MEMSIZE_USABLE), None, Some(M1_REAL_CEILING)), 0),
        ("memsize_unreadable_negative",
            readings(Some(-1), Some(M1_MEMSIZE_USABLE), None, Some(M1_REAL_CEILING)), 0),
        ("unknown_ceiling_none", readings(m1, None, None, None), M1_MEMSIZE),
        ("unknown_ceiling_zero", readings(m1, None, None, Some(0)), M1_MEMSIZE),
        ("unknown_ceiling_negative", readings(m1, None, None, Some(-5)), M1_MEMSIZE),
        ("ceiling_above_memsize_is_clamped", readings(m1, None, None, Some(M1_MEMSIZE + GIB)), M1_MEMSIZE),
        ("ceiling_equal_to_memsize", readings(m1, None, None, Some(M1_MEMSIZE)), M1_MEMSIZE),
        ("wired_limit_lowers", readings(m1, None, Some(8192), Some(M1_REAL_CEILING)), 8 * GIB),
        ("wired_limit_never_raises", readings(m1, None, Some(15 * 1024), Some(M1_REAL_CEILING)), M1_REAL_CEILING),
        ("wired_limit_never_above_memsize", readings(m1, None, Some(64 * 1024), None), M1_MEMSIZE),
        ("wired_limit_unknown_is_os_default", readings(m1, None, None, Some(M1_REAL_CEILING)), M1_REAL_CEILING),
        // The unified_device_budget legs of the wired tests (min(ceiling, wired)).
        ("wired_zero_falls_back_to_ceiling", readings(m1, None, Some(0), Some(10 * GIB)), 10 * GIB),
        ("wired_below_ceiling_wins", readings(m1, None, Some(4 * 1024), Some(10 * GIB)), 4 * GIB),
        ("wired_above_ceiling_ceiling_wins",
            readings(Some(32 * GIB), None, Some(12 * 1024), Some(10 * GIB)), 10 * GIB),
        ("wired_equal_to_ceiling", readings(Some(8 * GIB), None, Some(8 * 1024), Some(8 * GIB)), 8 * GIB),
        ("wired_one_mib_above_ceiling",
            readings(Some(8 * GIB), None, Some(8 * 1024 + 1), Some(8 * GIB)), 8 * GIB),
        ("wired_one_mib_below_ceiling",
            readings(Some(8 * GIB), None, Some(8 * 1024 - 1), Some(8 * GIB)), 8 * GIB - MIB),
        ("wired_limit_mb_is_mib_not_mb",
            readings(Some(64 * GIB), None, Some(5000), Some(64 * GIB)), 5000 * MIB),
        // A wired limit whose bytes overflow i64 (Python: a big int) is above any ceiling.
        ("wired_limit_overflow", readings(m1, None, Some(i64::MAX), Some(M1_REAL_CEILING)), M1_REAL_CEILING),
    ];
    for (name, r, want) in table {
        assert_eq!(r.device_budget(), want, "{name}");
    }
}

#[test]
fn unified_readings_serialize_as_the_four_readings() {
    let json = serde_json::to_value(readings(Some(1), None, Some(0), None)).unwrap();
    assert_eq!(
        json,
        serde_json::json!({
            "memsize": 1, "memsize_usable": null, "wired_limit_mb": 0, "device_ceiling": null
        })
    );
}

// ---- test_apple_memory.py --------------------------------------------------------------

const VM_STAT_16384: &str = "Mach Virtual Memory Statistics: (page size of 16384 bytes)\n\
    Pages free: 1000.\n\
    Pages active: 2000.\n\
    Pages inactive: 3000.\n\
    Pages wired down: 4000.\n\
    Pages occupied by compressor: 5000.\n\
    Pages speculative: 6000.\n";

fn vm(
    free: Option<i64>,
    active: Option<i64>,
    inactive: Option<i64>,
    wired: Option<i64>,
    compressed: Option<i64>,
    speculative: Option<i64>,
) -> VmStat {
    VmStat {
        free,
        active,
        inactive,
        wired,
        compressed,
        speculative,
    }
}

#[test]
fn parse_vm_stat_page_size_16384() {
    assert_eq!(
        parse_vm_stat(VM_STAT_16384),
        vm(
            Some(16384000),
            Some(32768000),
            Some(49152000),
            Some(65536000),
            Some(81920000),
            Some(98304000)
        )
    );
}

#[test]
fn parse_vm_stat_page_size_4096() {
    let text = "Mach Virtual Memory Statistics: (page size of 4096 bytes)\n\
                Pages free: 1000.\n\
                Pages active: 1.\n";
    assert_eq!(
        parse_vm_stat(text),
        vm(Some(4096000), Some(4096), None, None, None, None)
    );
}

#[test]
fn parse_vm_stat_missing_header_all_none() {
    let text = "Pages free: 1000.\n\
                Pages active: 2000.\n\
                Pages inactive: 3000.\n\
                Pages wired down: 4000.\n\
                Pages occupied by compressor: 5000.\n\
                Pages speculative: 6000.\n";
    assert_eq!(parse_vm_stat(text), VmStat::default());
}

#[test]
fn parse_vm_stat_unparseable_header_all_none() {
    let text = "Mach Virtual Memory Statistics: (page size of ?? bytes)\nPages free: 1000.\n";
    assert_eq!(parse_vm_stat(text).free, None);
}

#[test]
fn parse_vm_stat_missing_key_only_that_field_none() {
    let text = "Mach Virtual Memory Statistics: (page size of 16384 bytes)\n\
                Pages free: 1000.\n\
                Pages active: 2000.\n\
                Pages wired down: 4000.\n";
    assert_eq!(
        parse_vm_stat(text),
        vm(
            Some(16384000),
            Some(32768000),
            None,
            Some(65536000),
            None,
            None
        )
    );
}

#[test]
fn parse_vm_stat_malformed_count_field_none_others_set() {
    let text = "Mach Virtual Memory Statistics: (page size of 16384 bytes)\n\
                Pages free: n/a.\n\
                Pages active: 2000.\n";
    let result = parse_vm_stat(text);
    assert_eq!(result.free, None);
    assert_eq!(result.active, Some(32768000));
}

#[test]
fn parse_vm_stat_empty_text() {
    assert_eq!(parse_vm_stat(""), VmStat::default());
}

#[test]
fn parse_swapusage_mixed_units() {
    let result =
        parse_swapusage("        total = 2048.00M  used = 1024.50M  free = 1023.50M  (encrypted)");
    assert_eq!(
        result,
        SwapUsage {
            total_bytes: Some(2048 << 20),
            used_bytes: Some((1024 * 2 + 1) << 19),
            free_bytes: Some((1023 * 2 + 1) << 19),
        }
    );
}

#[test]
fn parse_swapusage_giga_unit() {
    let result = parse_swapusage("        total = 2.00G  used = 1.50G  free = 0.50G");
    assert_eq!(
        result,
        SwapUsage {
            total_bytes: Some(2 << 30),
            used_bytes: Some(3 << 29),
            free_bytes: Some(1 << 29),
        }
    );
}

#[test]
fn parse_swapusage_unsuffixed_number_is_bytes() {
    let result = parse_swapusage("        total = 0  used = 0  free = 0");
    assert_eq!(
        result,
        SwapUsage {
            total_bytes: Some(0),
            used_bytes: Some(0),
            free_bytes: Some(0),
        }
    );
}

#[test]
fn parse_swapusage_garbage_field_none() {
    let result = parse_swapusage("        total = bogus  used = 1.00G  free = 1.00G");
    assert_eq!(
        result,
        SwapUsage {
            total_bytes: None,
            used_bytes: Some(1 << 30),
            free_bytes: Some(1 << 30),
        }
    );
}

#[test]
fn parse_swapusage_garbage_text_all_none() {
    assert_eq!(parse_swapusage("no swap configured"), SwapUsage::default());
}

#[test]
fn parse_memorystatus_level_values() {
    assert_eq!(parse_memorystatus_level("0"), Some(0));
    assert_eq!(parse_memorystatus_level("0\n"), Some(0));
    assert_eq!(parse_memorystatus_level("  100  "), Some(100));
}

#[test]
fn parse_memorystatus_level_invalid() {
    for text in ["abc", "", "-1", "1.5"] {
        assert_eq!(parse_memorystatus_level(text), None, "{text:?}");
    }
}

const SWAP_LINE: &str = "        total = 2048.00M  used = 1024.50M  free = 1023.50M  (encrypted)";

#[test]
fn read_memory_pressure_all_fields() {
    let calls = Default::default();
    let table: &[(&[&str], Option<&str>)] = &[
        (&VM_STAT_CMD, Some(VM_STAT_16384)),
        (&SWAPUSAGE_CMD, Some(SWAP_LINE)),
        (&MEMORYSTATUS_LEVEL_CMD, Some("100\n")),
    ];
    let result = read_memory_pressure(table_runner(table, &calls));
    assert_eq!(
        result,
        MemoryPressure {
            free: Some(16384000),
            active: Some(32768000),
            inactive: Some(49152000),
            wired: Some(65536000),
            compressed: Some(81920000),
            speculative: Some(98304000),
            swap_total_bytes: Some(2048 << 20),
            swap_used_bytes: Some((1024 * 2 + 1) << 19),
            swap_free_bytes: Some((1023 * 2 + 1) << 19),
            pressure_level: Some(100),
        }
    );
    assert_eq!(
        calls.into_inner(),
        [
            "vm_stat",
            "sysctl -n vm.swapusage",
            "sysctl -n kern.memorystatus_level"
        ]
    );
}

#[test]
fn read_memory_pressure_runner_none() {
    // Also `runner_raises`: a raise is a None here.
    assert_eq!(read_memory_pressure(|_| None), MemoryPressure::default());
}

#[test]
fn read_memory_pressure_runner_raises_non_oserror() {
    // Only the level probe answers; the others fail (a raise is a None here).
    let calls = Default::default();
    let table: &[(&[&str], Option<&str>)] = &[
        (&VM_STAT_CMD, None),
        (&SWAPUSAGE_CMD, None),
        (&MEMORYSTATUS_LEVEL_CMD, Some("43\n")),
    ];
    let result = read_memory_pressure(table_runner(table, &calls));
    assert_eq!(result.free, None);
    assert_eq!(result.swap_total_bytes, None);
    assert_eq!(result.pressure_level, Some(43));
}

#[test]
fn read_memory_pressure_partial_failure() {
    let calls = Default::default();
    let table: &[(&[&str], Option<&str>)] = &[
        (&VM_STAT_CMD, Some(VM_STAT_16384)),
        (&SWAPUSAGE_CMD, None),
        (&MEMORYSTATUS_LEVEL_CMD, Some("abc\n")),
    ];
    let result = read_memory_pressure(table_runner(table, &calls));
    assert_eq!(result.free, Some(16384000));
    assert_eq!(result.swap_total_bytes, None);
    assert_eq!(result.swap_used_bytes, None);
    assert_eq!(result.swap_free_bytes, None);
    assert_eq!(result.pressure_level, None);
}

#[test]
fn parse_vm_stat_real_macos_layout_and_exact_bytes() {
    let text = "Mach Virtual Memory Statistics: (page size of 16384 bytes)\n\
        Pages free:                                4024.\n\
        Pages active:                            216331.\n\
        Pages inactive:                          215180.\n\
        Pages speculative:                          240.\n\
        Pages throttled:                              0.\n\
        Pages wired down:                        162961.\n\
        Pages purgeable:                            100.\n\
        Pages stored in compressor:              900000.\n\
        Pages occupied by compressor:            123456.\n";
    assert_eq!(
        parse_vm_stat(text),
        vm(
            Some(4024 * 16384),
            Some(216331 * 16384),
            Some(215180 * 16384),
            Some(162961 * 16384),
            Some(123456 * 16384),
            Some(240 * 16384)
        )
    );
    // Exact integer math up to i64: a count past f64's 2**53 keeps every digit. (Python
    // also takes 2**60 + 1 pages, which no i64 holds; see the overflow test below.)
    let big: i64 = (1 << 53) + 1;
    let huge = parse_vm_stat(&format!(
        "Mach Virtual Memory Statistics: (page size of 4 bytes)\nPages free: {big}.\n"
    ));
    assert_eq!(huge.free, Some(big * 4));
}

#[test]
fn parse_vm_stat_fractional_or_zero_page_size_is_none() {
    let header = "Mach Virtual Memory Statistics: (page size of 16384 bytes)\n";
    assert_eq!(
        parse_vm_stat(&format!("{header}Pages free: 1000.5\n")).free,
        None
    );
    assert_eq!(
        parse_vm_stat(&format!("{header}Pages free: 1.2.\n")).free,
        None
    );
    let zero =
        parse_vm_stat("Mach Virtual Memory Statistics: (page size of 0 bytes)\nPages free: 7.\n");
    assert_eq!(zero.free, None);
}

#[test]
fn huge_values_degrade_to_none_never_panic() {
    // Python keeps these as big ints; the JSON lmw serves carries i64, so a value past
    // i64 is None ("not reported"), and nothing panics. The other fields are unaffected.
    let huge = "9".repeat(400);
    let swap = parse_swapusage(&format!("total = {huge}.00M  used = 1.00M  free = 1.00M"));
    assert_eq!(swap.used_bytes, Some(1 << 20));
    assert_eq!(swap.total_bytes, None);

    let vm_stat = format!(
        "Mach Virtual Memory Statistics: (page size of 16384 bytes)\nPages free: {huge}.\n"
    );
    let swap_line = format!("total = {huge}.00G  used = {huge}M  free = 0.00M");
    let result = read_memory_pressure(|argv: &[&str]| match argv {
        ["vm_stat"] => Some(vm_stat.clone()),
        ["sysctl", "-n", "vm.swapusage"] => Some(swap_line.clone()),
        _ => Some("43\n".into()),
    });
    assert_eq!(result.free, None);
    assert_eq!(result.swap_total_bytes, None);
    assert_eq!(result.swap_free_bytes, Some(0));
    assert_eq!(result.pressure_level, Some(43));
    // 2**60 + 1 pages of 16 KiB: past i64 as bytes.
    let past = parse_vm_stat(&format!(
        "Mach Virtual Memory Statistics: (page size of 16384 bytes)\nPages free: {}.\n",
        (1_i64 << 60) + 1
    ));
    assert_eq!(past.free, None);
}

#[test]
fn memory_pressure_serializes_as_the_dataclass() {
    let json = serde_json::to_value(MemoryPressure::default()).unwrap();
    let keys: Vec<&str> = json
        .as_object()
        .unwrap()
        .keys()
        .map(|k| k.as_str())
        .collect();
    let mut want = vec![
        "free",
        "active",
        "inactive",
        "wired",
        "compressed",
        "speculative",
        "swap_total_bytes",
        "swap_used_bytes",
        "swap_free_bytes",
        "pressure_level",
    ];
    let mut got = keys.clone();
    got.sort_unstable();
    want.sort_unstable();
    assert_eq!(got, want);
}

// ---- the Metal ceiling ------------------------------------------------------------------

#[test]
fn ceiling_from_device_keeps_only_a_positive_i64() {
    assert_eq!(ceiling_from_u64(0), None);
    assert_eq!(ceiling_from_u64(1), Some(1));
    assert_eq!(ceiling_from_u64(12713115648), Some(12713115648));
    assert_eq!(ceiling_from_u64(i64::MAX as u64), Some(i64::MAX));
    assert_eq!(ceiling_from_u64(i64::MAX as u64 + 1), None);
    assert_eq!(ceiling_from_u64(u64::MAX), None);
}

#[cfg(not(target_os = "macos"))]
#[test]
fn metal_ceiling_is_none_off_macos() {
    assert_eq!(SystemMetal::new().ceiling(), None);
}

/// The live reading on an Apple Silicon Mac (the M1 runner, or this Mac). Re-read each
/// call: the second call answers too, from the device resolved by the first.
#[cfg(target_os = "macos")]
#[test]
fn metal_ceiling_is_positive_on_apple_silicon() {
    let metal = SystemMetal::new();
    let first = metal.ceiling();
    assert!(matches!(first, Some(v) if v > 0), "{first:?}");
    let second = metal.ceiling();
    assert!(matches!(second, Some(v) if v > 0), "{second:?}");
}

// ---- the live host (ported from tests/integration/test_apple_telemetry_live.py) ---------

/// argv to stdout on exit 0, else `None`: the `run` contract `read_memory_pressure` takes.
#[cfg(target_os = "macos")]
fn run_host(argv: &[&str]) -> Option<String> {
    let out = std::process::Command::new(argv[0])
        .args(&argv[1..])
        .output()
        .ok()?;
    out.status
        .success()
        .then(|| String::from_utf8_lossy(&out.stdout).into_owned())
}

/// The real `vm_stat` / `sysctl` reading: every page field is reported, each a whole
/// multiple of the page size the header declares (16384 on Apple Silicon, never an
/// assumed 4096); free, active, inactive and wired are positive on a live kernel (the
/// compressor and the speculative pool may sit at 0); the three swap fields are read and
/// agree to within two 0.01M roundings.
#[cfg(target_os = "macos")]
#[test]
fn memory_pressure_reads_the_real_host() {
    let mp = read_memory_pressure(run_host);

    let header = run_host(&VM_STAT_CMD).expect("vm_stat produced no output on a macOS host");
    let page_size: i64 = header
        .split("page size of ")
        .nth(1)
        .and_then(|rest| rest.split(" bytes").next())
        .and_then(|n| n.parse().ok())
        .expect("vm_stat header carries the page size");
    assert!(page_size > 0);
    let pages = [
        ("free", mp.free),
        ("active", mp.active),
        ("inactive", mp.inactive),
        ("wired", mp.wired),
        ("compressed", mp.compressed),
        ("speculative", mp.speculative),
    ];
    for (name, value) in pages {
        let value = value.unwrap_or_else(|| panic!("vm_stat field {name:?} was not reported"));
        assert_eq!(
            value % page_size,
            0,
            "{name}={value} is not a multiple of {page_size}"
        );
    }
    for (name, value) in &pages[..4] {
        assert!(
            value.unwrap() > 0,
            "vm_stat field {name:?} read 0 on a live host"
        );
    }

    let total = mp.swap_total_bytes.expect("swap total");
    let used = mp.swap_used_bytes.expect("swap used");
    let free = mp.swap_free_bytes.expect("swap free");
    let drift = (free - (total - used)).abs();
    assert!(
        drift <= (1 << 20) / 50,
        "swap free/total/used disagree by {drift} bytes"
    );
    if total == 0 {
        assert_eq!(used, 0);
    }
}

/// The real `ioreg -c AGXAccelerator` output parses to at least one GPU with a non-zero
/// budget, carrying the host's own utilization and in-use memory through (read again
/// from the same text here, so a floor or default could not pass).
#[cfg(target_os = "macos")]
#[test]
fn ioreg_agx_parses_the_real_host() {
    const BUDGET_MIB: i64 = 1024;
    let out = run_host(&IOREG_AGX_CMD).expect("ioreg AGXAccelerator failed on a macOS host");
    let gpus = parse_ioreg_agx(&out, BUDGET_MIB);
    assert!(
        !gpus.is_empty(),
        "an Apple Silicon Mac reports no AGXAccelerator objects"
    );

    let numbers = |pattern: &str| -> Vec<i64> {
        regex::Regex::new(pattern)
            .unwrap()
            .captures_iter(&out)
            .map(|c| c[1].parse().unwrap())
            .collect()
    };
    let raw_util = numbers(r#""Device Utilization %"=(\d+)"#);
    let raw_used = numbers(r#""In use system memory"=(\d+)"#);
    assert_eq!(
        raw_util.len(),
        gpus.len(),
        "every AGXAccelerator reports a utilization"
    );
    assert_eq!(
        raw_used.len(),
        gpus.len(),
        "every AGXAccelerator reports in-use memory"
    );
    for (i, gpu) in gpus.iter().enumerate() {
        assert_eq!(gpu.index, i as i64);
        assert!((0..=100).contains(&gpu.utilization_pct));
        assert_eq!(gpu.utilization_pct, raw_util[i]);
        assert_eq!(gpu.memory_used_mib, raw_used[i] / (1 << 20));
        assert_eq!(gpu.compute_cap, None);
        assert_eq!(
            gpu.memory_total_mib, BUDGET_MIB,
            "the budget passed in, verbatim"
        );
        assert!(gpu.memory_total_mib > 0);
        assert_eq!(
            gpu.memory_free_mib,
            (BUDGET_MIB - gpu.memory_used_mib).max(0)
        );
    }
}
