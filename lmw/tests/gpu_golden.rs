//! The golden vectors of `tests/fixtures/gpu_probe` (recorded from the Python probe by
//! `generate.py`), run against `lmw::gpu::GpuProbe` with the same fakes: each case's calls
//! in order on a fresh probe, each answer compared to `expected/` as JSON, integers and
//! floats kept apart, then the probe health's state and error.
//!
//! The Linux and apple GPU cases are here (the apple ones with the case's Metal ceiling
//! from a fake), and the `system/*` calls (`lmw::sysinfo`), whose files are written to a
//! temp dir from the case's `files` and whose uname is the case's `uname`.

use std::cell::RefCell;
use std::path::PathBuf;

use lmw::config::{ProbeMode, Profile};
use lmw::gpu::apple::FakeMetal;
use lmw::gpu::nvml::FakeNvml;
use lmw::gpu::run::FakeRunner;
use lmw::gpu::GpuProbe;
use lmw::sysinfo::{collect_gpus, collect_system_info, SysSources};
use serde_json::Value;

thread_local! {
    /// The case's `uname`, read by `case_uname` (`SysSources::uname` is a plain fn). The
    /// test runtime is single-threaded, so the future runs on the thread that set it.
    static UNAME: RefCell<(String, String)> = const { RefCell::new((String::new(), String::new())) };
}

fn case_uname() -> (String, String) {
    UNAME.with(|u| u.borrow().clone())
}

/// Sources reading the case's `files` from `dir` (a file the case lacks is absent, as
/// `generate.py`'s patched `open` raises for it) and answering uname from the case.
fn case_sources(case: &Value, dir: &std::path::Path) -> SysSources {
    let mut paths = Vec::new();
    for (i, path) in ["/proc/cpuinfo", "/proc/meminfo", "/etc/os-release"]
        .iter()
        .enumerate()
    {
        let file = dir.join(format!("f{i}"));
        if let Some(text) = case["files"].get(path).and_then(|t| t.as_str()) {
            std::fs::write(&file, text).unwrap();
        }
        paths.push(file);
    }
    let uname = &case["uname"];
    let text = |k: &str| uname[k].as_str().unwrap().to_string();
    UNAME.with(|u| *u.borrow_mut() = (text("system"), text("release")));
    SysSources {
        cpuinfo: paths[0].clone(),
        meminfo: paths[1].clone(),
        os_release: paths[2].clone(),
        uname: case_uname,
    }
}

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../tests/fixtures/gpu_probe")
}

fn read(path: PathBuf) -> Value {
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path:?}: {e}"));
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("{path:?}: {e}"))
}

/// The value with every object's keys sorted, at any depth; numbers untouched, so `1`
/// and `1.0` still print differently.
fn canonical(v: &Value) -> Value {
    match v {
        Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            let mut out = serde_json::Map::new();
            for k in keys {
                out.insert(k.clone(), canonical(&map[k]));
            }
            Value::Object(out)
        }
        Value::Array(items) => Value::Array(items.iter().map(canonical).collect()),
        other => other.clone(),
    }
}

fn assert_same(case: &str, call: &str, got: &Value, want: &Value) {
    let got = serde_json::to_string_pretty(&canonical(got)).unwrap();
    let want = serde_json::to_string_pretty(&canonical(want)).unwrap();
    assert_eq!(got, want, "{case}: {call}");
}

async fn run_case(name: &str) {
    let case = read(fixtures().join(format!("cases/{name}.json")));
    let expected = read(fixtures().join(format!("expected/{name}.json")));
    let profile = match case["profile"].as_str() {
        Some("linux") => Profile::Linux,
        Some("apple") => Profile::Apple,
        other => panic!("{name}: profile {other:?}"),
    };
    let mode = ProbeMode::parse(case["probe_mode"].as_str().unwrap());
    let probe = GpuProbe::new(
        profile,
        mode,
        FakeRunner::from_case(&case),
        FakeNvml::from_case(&case),
    );
    let probe = match profile {
        Profile::Apple => probe.with_metal(FakeMetal::from_case(&case)),
        Profile::Linux => probe,
    };

    let dir = tempfile::tempdir().unwrap();
    let mut checked = 0;
    for call in case["calls"].as_array().unwrap() {
        let call = call.as_str().unwrap();
        let got = match call {
            "gpu/snapshot" => serde_json::to_value(probe.query_gpu_snapshot().await).unwrap(),
            "gpu/gpus" => serde_json::to_value(probe.query_gpus().await).unwrap(),
            "gpu/nvml" => serde_json::to_value(probe.nvml_raw().await).unwrap(),
            "apple/capacity" => serde_json::to_value(probe.apple_capacity().await).unwrap(),
            "apple/memory" => serde_json::to_value(probe.apple_memory().await).unwrap(),
            // The system facts do not touch the probe health.
            "system/info" => collect_system_info(&probe, &case_sources(&case, dir.path())).await,
            "system/gpus" => Value::Array(collect_gpus(&probe).await),
            other => panic!("{name}: unexpected call {other}"),
        };
        let mut want = expected[call].clone();
        if call == "gpu/nvml" {
            // `lmw_gpu.snapshot()` always carries `cuda_version` (null when unknown); the
            // case dicts predate it, and Python echoes the case dict back unchanged.
            if let Some(obj) = want.as_object_mut() {
                obj.entry("cuda_version").or_insert(Value::Null);
            }
        }
        assert_same(name, call, &got, &want);
        checked += 1;
    }
    assert!(checked > 0, "{name}: no call checked");

    let health = serde_json::to_value(probe.health()).unwrap();
    assert_eq!(
        health["state"], expected["health"]["state"],
        "{name}: health.state"
    );
    assert_eq!(
        health["error"], expected["health"]["error"],
        "{name}: health.error"
    );
}

macro_rules! golden {
    ($($case:ident),* $(,)?) => {
        $(
            #[tokio::test]
            async fn $case() {
                run_case(&stringify!($case)["golden_".len()..]).await;
            }
        )*

        /// Every case with a `gpu/*`, `apple/*` or `system/*` call has a test above, so a
        /// new case cannot be skipped silently.
        #[test]
        fn every_case_is_checked() {
            let listed: Vec<&str> = vec![$(&stringify!($case)["golden_".len()..]),*];
            let mut missing = Vec::new();
            for entry in std::fs::read_dir(fixtures().join("cases")).unwrap() {
                let path = entry.unwrap().path();
                let stem = path.file_stem().unwrap().to_str().unwrap().to_string();
                let case = read(path);
                let probe_calls = case["calls"].as_array().unwrap().iter().any(|c| {
                    let c = c.as_str().unwrap();
                    c.starts_with("gpu/") || c.starts_with("apple/") || c.starts_with("system/")
                });
                if probe_calls && !listed.contains(&stem.as_str()) {
                    missing.push(stem);
                }
            }
            assert!(missing.is_empty(), "cases without a test: {missing:?}");
        }
    };
}

golden!(
    golden_apple_ioreg_missing,
    golden_apple_m1,
    golden_apple_memory,
    golden_legacy_8_col,
    golden_mig_util_na,
    golden_na_fields,
    golden_nvml_card_without_util,
    golden_nvml_unavailable_falls_back,
    golden_optional_probes_fail,
    golden_smi_absent,
    golden_smi_exit_255,
    golden_smi_timeout,
    golden_sysinfo_full,
    golden_sysinfo_nothing,
    golden_sysinfo_r610_banner,
    golden_throttle_second_spelling,
    golden_two_cards_nvml,
    golden_two_cards_smi,
);
