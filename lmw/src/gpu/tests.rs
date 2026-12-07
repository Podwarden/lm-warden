//! The probe-level cases of the Python suite that are not golden vectors: what is cached,
//! what is remembered, and what the NVML path asks nvidia-smi for.

use super::nvml::{FakeNvml, Gpu, Nvlink, ProbeFailure, Topology};
use super::run::{FakeAnswer, FakeRunner};
use super::*;

fn ok(stdout: &str) -> FakeAnswer {
    FakeAnswer::Exit {
        code: 0,
        stdout: stdout.into(),
        stderr: String::new(),
    }
}

fn exit1() -> FakeAnswer {
    FakeAnswer::Exit {
        code: 1,
        stdout: "Field is not a valid field to query".into(),
        stderr: String::new(),
    }
}

fn key(argv: &[&str]) -> String {
    argv.join(" ")
}

fn smi_probe(answers: Vec<(&[&str], FakeAnswer)>) -> GpuProbe<FakeRunner, FakeNvml> {
    let runner = FakeRunner::new(answers.into_iter().map(|(a, f)| (key(a), f)));
    let nvml = FakeNvml::from_case(&serde_json::json!({"nvml": null}));
    GpuProbe::new(Profile::Linux, ProbeMode::NvidiaSmi, runner, nvml)
}

const LIVE: &str = "0, GPU-a, NVIDIA RTX A4000, 16376, 15155, 1221, 100, 8.6, \
    00000000:01:00.0, 93, 89, 112.40, 140.00, Disabled, P2, 1350, 4, 4, 16, 16, 2100, 6501, 7001\n";
const THROTTLE: &str = "0, 0x0000000000000020, Active, Not Active, Not Active\n";

fn count(calls: &[String], argv: &[&str]) -> usize {
    calls.iter().filter(|c| **c == key(argv)).count()
}

#[tokio::test(start_paused = true)]
async fn static_probes_are_cached_for_60_s() {
    let probe = smi_probe(vec![
        (NVIDIA_SMI_LIVE_CMD, ok(LIVE)),
        (NVIDIA_SMI_APPS_CMD, ok("")),
        (NVIDIA_SMI_TEMP_CMD, ok("")),
    ]);
    probe.query_gpu_snapshot().await;
    probe.runner().clear_calls();

    // Inside the TTL: live, apps and throttle run again, the static probes don't.
    tokio::time::advance(Duration::from_secs(59)).await;
    probe.query_gpu_snapshot().await;
    let calls = probe.runner().calls();
    assert_eq!(count(&calls, NVIDIA_SMI_LIVE_CMD), 1);
    assert_eq!(count(&calls, NVIDIA_SMI_APPS_CMD), 1);
    for argv in [
        NVIDIA_SMI_NVLINK_CMD,
        NVIDIA_SMI_TEMP_CMD,
        NVIDIA_SMI_PCIE_CAPS_CMD,
        NVIDIA_SMI_TOPO_CMD,
    ] {
        assert_eq!(count(&calls, argv), 0, "{argv:?}");
    }

    // Past it, they run once more.
    probe.runner().clear_calls();
    tokio::time::advance(Duration::from_secs(2)).await;
    probe.query_gpu_snapshot().await;
    assert_eq!(count(&probe.runner().calls(), NVIDIA_SMI_TEMP_CMD), 1);
}

#[tokio::test]
async fn throttle_falls_back_to_the_event_spelling_and_remembers_it() {
    let probe = smi_probe(vec![
        (NVIDIA_SMI_LIVE_CMD, ok(LIVE)),
        (NVIDIA_SMI_APPS_CMD, ok("")),
        (NVIDIA_SMI_THROTTLE_CMDS[0], exit1()),
        (NVIDIA_SMI_THROTTLE_CMDS[1], ok(THROTTLE)),
    ]);
    let snap = probe.query_gpu_snapshot().await;
    let throttle = snap.gpus[0].throttle.as_ref().unwrap();
    assert_eq!(throttle.sw_thermal, Some(true));
    assert_eq!(snap.gpus[0].sm_clock_max_mhz, Some(2100));
    let calls = probe.runner().calls();
    assert_eq!(count(&calls, NVIDIA_SMI_THROTTLE_CMDS[0]), 1);
    assert_eq!(count(&calls, NVIDIA_SMI_THROTTLE_CMDS[1]), 1);

    probe.runner().clear_calls();
    probe.query_gpu_snapshot().await;
    let calls = probe.runner().calls();
    assert_eq!(count(&calls, NVIDIA_SMI_THROTTLE_CMDS[0]), 0);
    assert_eq!(count(&calls, NVIDIA_SMI_THROTTLE_CMDS[1]), 1);
    // An optional probe's failure never touches the health.
    assert_eq!(probe.health().state, GpuProbeState::Ok);
}

#[tokio::test]
async fn no_throttle_field_leaves_the_verdict_not_reported() {
    let probe = smi_probe(vec![
        (NVIDIA_SMI_LIVE_CMD, ok(LIVE)),
        (NVIDIA_SMI_APPS_CMD, ok("")),
    ]);
    let snap = probe.query_gpu_snapshot().await;
    assert_eq!(snap.probe_error, None);
    assert_eq!(snap.gpus[0].throttle, None);
    assert_eq!(snap.gpus[0].sm_clock_mhz, Some(1350));
    assert_eq!(snap.topology, None);
}

#[tokio::test]
async fn live_failure_reports_the_recorded_reason() {
    let probe = smi_probe(vec![(
        NVIDIA_SMI_LIVE_CMD,
        FakeAnswer::Exit {
            code: 255,
            stdout: String::new(),
            stderr: String::new(),
        },
    )]);
    let snap = probe.query_gpu_snapshot().await;
    assert_eq!(
        snap.probe_error.as_deref(),
        Some("nvidia-smi exit 255: no output")
    );
    assert_eq!(probe.health().state, GpuProbeState::Failing);
}

fn nvml_gpu(index: u32, util: Option<u32>, nvlink: Option<Nvlink>) -> Gpu {
    Gpu {
        index,
        uuid: format!("GPU-{index}"),
        name: "card".into(),
        memory_total_mib: 100,
        memory_used_mib: 10,
        memory_free_mib: 90,
        utilization_pct: util,
        nvlink,
        ..Gpu::default()
    }
}

struct Fixed(Snapshot);

impl NvmlSource for Fixed {
    fn snapshot(&self) -> Result<Snapshot, ProbeFailure> {
        Ok(self.0.clone())
    }
}

fn nvml_probe(
    snapshot: Snapshot,
    answers: Vec<(&[&str], FakeAnswer)>,
) -> GpuProbe<FakeRunner, Fixed> {
    let runner = FakeRunner::new(answers.into_iter().map(|(a, f)| (key(a), f)));
    GpuProbe::new(Profile::Linux, ProbeMode::Auto, runner, Fixed(snapshot))
}

#[tokio::test]
async fn nvml_path_asks_nvlink_speed_only_for_an_active_link() {
    let nvlink_s = "GPU 0: A100 (UUID: GPU-0)\n\t Link 0: 25 GB/s\n\t Link 1: <inactive>\n";
    let active = Nvlink {
        state: nvml::NvlinkState::Active,
        active_links: 1,
        total_links: 2,
    };
    let probe = nvml_probe(
        Snapshot {
            gpus: vec![nvml_gpu(0, Some(5), Some(active))],
            ..Snapshot::default()
        },
        vec![(NVIDIA_SMI_NVLINK_CMD, ok(nvlink_s))],
    );
    let snap = probe.query_gpu_snapshot().await;
    let link = snap.gpus[0].nvlink.as_ref().unwrap();
    assert_eq!(link.link_speed_gbs, Some(25.0));
    assert_eq!((link.active_links, link.total_links), (1, 2));
    assert_eq!(probe.health().state, GpuProbeState::Ok);

    let inactive = Nvlink {
        state: nvml::NvlinkState::Inactive,
        active_links: 0,
        total_links: 1,
    };
    let probe = nvml_probe(
        Snapshot {
            gpus: vec![nvml_gpu(0, Some(5), Some(inactive))],
            ..Snapshot::default()
        },
        vec![],
    );
    let snap = probe.query_gpu_snapshot().await;
    assert_eq!(snap.gpus[0].nvlink.as_ref().unwrap().link_speed_gbs, None);
    assert_eq!(count(&probe.runner().calls(), NVIDIA_SMI_NVLINK_CMD), 0);
}

/// Keeps tokio's paused clock from auto-advancing while the NVML gate's own thread
/// answers (a paused clock would otherwise jump straight to the gate's 5 s timeout): a
/// `spawn_blocking` task in flight inhibits auto-advance. Dropped, it lets the task end.
struct HoldClock(#[allow(dead_code)] std::sync::mpsc::Sender<()>);

fn hold_clock() -> HoldClock {
    let (tx, rx) = std::sync::mpsc::channel::<()>();
    tokio::task::spawn_blocking(move || {
        let _ = rx.recv();
    });
    HoldClock(tx)
}

#[tokio::test(start_paused = true)]
async fn nvml_path_caches_pcie_caps_and_nvlink_speed_for_60_s() {
    let _hold = hold_clock();
    let active = Nvlink {
        state: nvml::NvlinkState::Active,
        active_links: 1,
        total_links: 1,
    };
    let probe = nvml_probe(
        Snapshot {
            gpus: vec![nvml_gpu(0, Some(5), Some(active))],
            ..Snapshot::default()
        },
        vec![
            (NVIDIA_SMI_PCIE_CAPS_CMD, ok("0, 4, 4\n")),
            (
                NVIDIA_SMI_NVLINK_CMD,
                ok("GPU 0: A100 (UUID: GPU-0)\n\t Link 0: 25 GB/s\n"),
            ),
        ],
    );
    let snap = probe.query_gpu_snapshot().await;
    assert_eq!(snap.gpus[0].pcie_gen_host_max, Some(4));
    assert_eq!(
        snap.gpus[0].nvlink.as_ref().unwrap().link_speed_gbs,
        Some(25.0)
    );

    // Inside the TTL: neither nvidia-smi query runs again, the cached values stay.
    tokio::time::advance(Duration::from_secs(59)).await;
    let snap = probe.query_gpu_snapshot().await;
    assert_eq!(snap.gpus[0].pcie_gen_host_max, Some(4));
    assert_eq!(
        snap.gpus[0].nvlink.as_ref().unwrap().link_speed_gbs,
        Some(25.0)
    );
    let calls = probe.runner().calls();
    assert_eq!(count(&calls, NVIDIA_SMI_PCIE_CAPS_CMD), 1);
    assert_eq!(count(&calls, NVIDIA_SMI_NVLINK_CMD), 1);

    // Past it, both run once more.
    tokio::time::advance(Duration::from_secs(2)).await;
    probe.query_gpu_snapshot().await;
    let calls = probe.runner().calls();
    assert_eq!(count(&calls, NVIDIA_SMI_PCIE_CAPS_CMD), 2);
    assert_eq!(count(&calls, NVIDIA_SMI_NVLINK_CMD), 2);
    assert_eq!(probe.health().state, GpuProbeState::Ok);
}

#[tokio::test]
async fn nvml_topology_drops_a_card_left_out_of_the_list() {
    let probe = nvml_probe(
        Snapshot {
            gpus: vec![
                nvml_gpu(0, Some(1), None),
                nvml_gpu(1, None, None),
                nvml_gpu(2, Some(1), None),
            ],
            topology: Some(Topology {
                indices: vec![0, 1, 2],
                matrix: vec![
                    vec!["X".into(), "PHB".into(), "SYS".into()],
                    vec!["PHB".into(), "X".into(), "NV2".into()],
                    vec!["SYS".into(), "NV2".into(), "X".into()],
                ],
            }),
            ..Snapshot::default()
        },
        vec![],
    );
    log::capture::take();
    let snap = probe.query_gpu_snapshot().await;
    assert_eq!(
        snap.gpus.iter().map(|g| g.index).collect::<Vec<_>>(),
        vec![0, 2]
    );
    assert_eq!(
        snap.topology,
        Some(GpuTopology {
            indices: vec![0, 2],
            matrix: vec![
                vec!["X".to_string(), "SYS".to_string()],
                vec!["SYS".to_string(), "X".to_string()],
            ],
        })
    );
    // Warned once for the card, however many probes.
    probe.query_gpus().await;
    let warnings: Vec<String> = log::capture::take()
        .into_iter()
        .filter(|(l, _)| *l == log::Level::Warning)
        .map(|(_, m)| m)
        .collect();
    assert_eq!(
        warnings,
        vec!["NVML: GPU 1 reports no utilization; it is left out".to_string()]
    );
}

#[tokio::test]
async fn apple_profile_runs_ioreg_never_nvidia_smi_nor_nvml() {
    let runner = FakeRunner::new([(
        key(&apple::IOREG_AGX_CMD),
        FakeAnswer::Exit {
            code: 1,
            stdout: String::new(),
            stderr: "boom".into(),
        },
    )]);
    let nvml = FakeNvml::from_case(&serde_json::json!({"nvml": {"gpus": [], "apps": []}}));
    let probe = GpuProbe::new(Profile::Apple, ProbeMode::Auto, runner, nvml)
        .with_metal(apple::FakeMetal(None));
    let snap = probe.query_gpu_snapshot().await;
    assert_eq!(
        snap.probe_error.as_deref(),
        Some("ioreg AGXAccelerator unavailable")
    );
    assert_eq!(probe.query_gpus().await, vec![]);
    // ioreg failed, so the capacity probes behind the budget never ran either.
    let ioreg = key(&apple::IOREG_AGX_CMD);
    assert_eq!(probe.runner().calls(), [ioreg.clone(), ioreg]);
    // ioreg never touches the nvidia probe health.
    assert_eq!(probe.health().state, GpuProbeState::Unknown);
}

/// The probe's futures can be awaited from an axum handler (a multi-threaded runtime).
#[test]
fn probe_futures_are_send() {
    fn assert_send<T: Send>(_: &T) {}
    let probe = smi_probe(vec![]);
    assert_send(&probe.query_gpu_snapshot());
    assert_send(&probe.query_gpus());
    assert_send(&probe.nvml_raw());
    assert_send(&probe.apple_capacity());
    assert_send(&probe.apple_memory());
}
