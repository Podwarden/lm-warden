//! Hardware, OS and Docker facts for `GET /api/system/info`, ported from
//! `app/system/system_info.py`.
//!
//! Every source degrades to a stable placeholder instead of failing, so the payload always
//! has the same shape and key order (`preserve_order` on `serde_json`). The parsers are
//! plain functions over text; `collect_*` do the I/O. Nothing here records the GPU probe
//! health (the Python collectors never did).

use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::Duration;

use regex::Regex;
use serde_json::{json, Map, Value};

use crate::gpu::apple::py_strip;
use crate::gpu::log;
use crate::gpu::nvml::{NvmlSource, Snapshot};
use crate::gpu::run::{RunOutcome, Runner};
use crate::gpu::smi::py_splitlines;
use crate::gpu::GpuProbe;

/// Wall-clock timeout of each subprocess (`_SUBPROCESS_TIMEOUT_S`).
pub const SUBPROCESS_TIMEOUT: Duration = Duration::from_secs(5);

const NVIDIA_SMI_QUERY: &[&str] = &[
    "nvidia-smi",
    "--query-gpu=index,name,memory.total,driver_version",
    "--format=csv,noheader,nounits",
];
const NVIDIA_SMI_VERSION: &[&str] = &["nvidia-smi", "--version"];
const NVIDIA_SMI_BANNER: &[&str] = &["nvidia-smi"];
/// The CLI, not the socket: that is what answers today on every host (no socket is
/// mounted in the image, so the slot reads `available: false` there).
const DOCKER_INFO: &[&str] = &["docker", "info", "--format", "{{json .}}"];

/// Where the facts are read from; the defaults are the real files and `uname(2)`.
pub struct SysSources {
    pub cpuinfo: PathBuf,
    pub meminfo: PathBuf,
    pub os_release: PathBuf,
    /// `(sysname, release)`, i.e. `platform.system()` and `platform.release()`.
    pub uname: fn() -> (String, String),
}

impl Default for SysSources {
    fn default() -> SysSources {
        SysSources {
            cpuinfo: PathBuf::from("/proc/cpuinfo"),
            meminfo: PathBuf::from("/proc/meminfo"),
            os_release: PathBuf::from("/etc/os-release"),
            uname: system_uname,
        }
    }
}

/// `uname(2)`'s sysname and release; empty strings when the call fails.
fn system_uname() -> (String, String) {
    // SAFETY: `utsname` is plain bytes; `uname` fills it or fails, and the fields are
    // NUL-terminated within their arrays when it succeeds.
    unsafe {
        let mut u: libc::utsname = std::mem::zeroed();
        if libc::uname(&mut u) != 0 {
            return (String::new(), String::new());
        }
        let field = |f: &[libc::c_char]| {
            std::ffi::CStr::from_ptr(f.as_ptr())
                .to_string_lossy()
                .into_owned()
        };
        (field(&u.sysname), field(&u.release))
    }
}

fn regex(cell: &'static OnceLock<Regex>, pattern: &str) -> &'static Regex {
    cell.get_or_init(|| Regex::new(pattern).expect("a fixed pattern"))
}

/// Python truthiness of a JSON value (`x or "unknown"`).
fn truthy(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().is_some_and(|f| f != 0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

// ---- CPU -------------------------------------------------------------------------------

/// `parse_cpuinfo`: `{model, physical_cores, threads}`, `None` for empty text. Physical
/// cores are the unique `(physical id, core id)` pairs, falling back to the thread count
/// when no block has both.
pub fn parse_cpuinfo(text: &str) -> Option<Value> {
    if py_strip(text).is_empty() {
        return None;
    }
    let blocks: Vec<&str> = text
        .split("\n\n")
        .filter(|b| !py_strip(b).is_empty())
        .collect();
    if blocks.is_empty() {
        return None;
    }
    let threads = blocks.len();
    let mut model: Option<String> = None;
    let mut pairs: std::collections::HashSet<(String, String)> = Default::default();
    for block in &blocks {
        let (mut phys, mut core) = (None, None);
        for line in py_splitlines(block) {
            let Some((key, value)) = line.split_once(':') else {
                continue;
            };
            let (key, value) = (py_strip(key), py_strip(value));
            if model.is_none() && key == "model name" {
                model = Some(value.to_string());
            } else if key == "physical id" {
                phys = Some(value.to_string());
            } else if key == "core id" {
                core = Some(value.to_string());
            }
        }
        if let (Some(p), Some(c)) = (phys, core) {
            pairs.insert((p, c));
        }
    }
    let physical = if pairs.is_empty() {
        threads
    } else {
        pairs.len()
    };
    let model = model.filter(|m| !m.is_empty()).unwrap_or("unknown".into());
    Some(json!({"model": model, "physical_cores": physical, "threads": threads}))
}

// ---- RAM -------------------------------------------------------------------------------

/// `parse_meminfo`: `{total_mb}` from `MemTotal` (kB, floor-divided by 1024); `None` for
/// empty text or no `MemTotal`.
pub fn parse_meminfo(text: &str) -> Option<Value> {
    if text.is_empty() {
        return None;
    }
    static RE: OnceLock<Regex> = OnceLock::new();
    let caps = regex(&RE, r"(?m)^MemTotal:\s+(\d+)\s*kB").captures(text)?;
    let kb: u64 = caps[1].parse().ok()?;
    Some(json!({"total_mb": kb / 1024}))
}

// ---- GPU -------------------------------------------------------------------------------

/// `parse_nvidia_smi_gpus`: the `--query-gpu` CSV into the per-GPU payload; a row that is
/// not four fields or has a non-integer index / memory is skipped.
pub fn parse_nvidia_smi_gpus(stdout: &str, cuda_version: Option<&str>) -> Vec<Value> {
    let mut out = Vec::new();
    for line in py_splitlines(stdout) {
        let line = py_strip(line);
        if line.is_empty() {
            continue;
        }
        let parts: Vec<&str> = line.split(',').map(py_strip).collect();
        if parts.len() != 4 {
            continue;
        }
        let (Ok(index), Ok(vram)) = (parts[0].parse::<i64>(), parts[2].parse::<i64>()) else {
            log::warning(format!("nvidia-smi /info row skipped: {line:?}"));
            continue;
        };
        out.push(json!({
            "index": index,
            "name": parts[1],
            "vram_total_mb": vram,
            "driver_version": parts[3],
            "cuda_version": cuda_version,
        }));
    }
    out
}

/// `parse_cuda_version`: "CUDA Version : 12.4" (R550 and earlier) and "CUDA UMD version :
/// 13.3" (R610+), case-insensitive; the value must be numeric, so R610's "Deprecated, see
/// ..." line is skipped over.
pub fn parse_cuda_version(stdout: &str) -> Option<String> {
    static RE: OnceLock<Regex> = OnceLock::new();
    regex(
        &RE,
        r"(?i)CUDA(?:\s+UMD)?\s+version\s*[:=]\s*([0-9]+\.[0-9]+(?:\.[0-9]+)?)",
    )
    .captures(stdout)
    .map(|c| c[1].to_string())
}

/// `gpus_from_nvml`: the same payload as `parse_nvidia_smi_gpus`, from an NVML reading.
fn gpus_from_nvml(snap: &Snapshot) -> Vec<Value> {
    let driver = snap.driver_version.clone().unwrap_or_default();
    snap.gpus
        .iter()
        .map(|g| {
            json!({
                "index": g.index,
                "name": g.name,
                "vram_total_mb": g.memory_total_mib,
                "driver_version": driver,
                "cuda_version": snap.cuda_version,
            })
        })
        .collect()
}

/// `_run_subprocess`: stdout of a run that exited 0, else `None` (logged as Python did:
/// its `logger.info` lines, a missing binary and a non-zero exit, are debug here, because
/// Python's never printed; see `gpu::log`).
async fn run_subprocess<R: Runner>(runner: &R, argv: &[&str]) -> Option<String> {
    let name = argv[0];
    match runner.run(argv, SUBPROCESS_TIMEOUT).await {
        RunOutcome::Ok(stdout) => Some(stdout),
        RunOutcome::NotFound => {
            log::debug(format!("{name} not on PATH"));
            None
        }
        RunOutcome::TimedOut => {
            log::warning(format!("{name} timed out after 5.0s"));
            None
        }
        RunOutcome::SpawnFailed(e) => {
            log::warning(format!("{name} spawn failed: {e}"));
            None
        }
        RunOutcome::Exit {
            code, stderr: err, ..
        } => {
            let err = String::from_utf8_lossy(&err);
            log::debug(format!("{name} exit {code}: {}", py_strip(&err)));
            None
        }
    }
}

/// `collect_gpus`: NVML when it answers (asked without recording probe health), else
/// nvidia-smi's query plus `--version`, with the plain banner as the CUDA fallback. `[]`
/// when nvidia-smi is missing or the query failed.
pub async fn collect_gpus<R: Runner, N: NvmlSource>(probe: &GpuProbe<R, N>) -> Vec<Value> {
    if let Some(snap) = probe.nvml_raw().await {
        return gpus_from_nvml(&snap);
    }
    let runner = probe.runner();
    let Some(query_out) = run_subprocess(runner, NVIDIA_SMI_QUERY).await else {
        return Vec::new();
    };
    let version_out = run_subprocess(runner, NVIDIA_SMI_VERSION)
        .await
        .unwrap_or_default();
    let mut cuda = parse_cuda_version(&version_out);
    if cuda.is_none() {
        // Drivers that predate `--version` exit non-zero on it; the plain banner has
        // carried the CUDA line for a decade.
        let banner = run_subprocess(runner, NVIDIA_SMI_BANNER)
            .await
            .unwrap_or_default();
        cuda = parse_cuda_version(&banner);
    }
    parse_nvidia_smi_gpus(&query_out, cuda.as_deref())
}

// ---- OS --------------------------------------------------------------------------------

/// `parse_os_release`: `KEY=VALUE` / `KEY="VALUE"` lines, values dequoted, a later key
/// replacing an earlier one.
pub fn parse_os_release(text: &str) -> std::collections::HashMap<String, String> {
    static RE: OnceLock<Regex> = OnceLock::new();
    let re = regex(&RE, r#"(?m)^([A-Z_]+)=("(.*)"|(.*))$"#);
    let mut out = std::collections::HashMap::new();
    for c in re.captures_iter(text) {
        let value = c.get(3).or_else(|| c.get(4)).map_or("", |m| m.as_str());
        out.insert(c[1].to_string(), value.to_string());
    }
    out
}

/// `collect_os`: `{name, version, kernel}`; the name falls back to the uname sysname.
fn collect_os(os_release_text: &str, uname: (String, String)) -> Value {
    let raw = parse_os_release(os_release_text);
    let non_empty = |k: &str| raw.get(k).filter(|v| !v.is_empty()).cloned();
    let name = non_empty("NAME")
        .or_else(|| Some(uname.0.clone()).filter(|s| !s.is_empty()))
        .unwrap_or_else(|| "unknown".into());
    let version = non_empty("VERSION")
        .or_else(|| non_empty("VERSION_ID"))
        .unwrap_or_else(|| "unknown".into());
    let kernel = if uname.1.is_empty() {
        "unknown".to_string()
    } else {
        uname.1
    };
    json!({"name": name, "version": version, "kernel": kernel})
}

// ---- Docker ----------------------------------------------------------------------------

/// `parse_docker_info`: `{version, runtime}` from `docker info --format json`; `None` for
/// malformed JSON, a non-object, or neither field set. A missing field reads "unknown".
pub fn parse_docker_info(stdout: &str) -> Option<Value> {
    let Value::Object(info) = serde_json::from_str::<Value>(stdout).ok()? else {
        return None;
    };
    let pick = |k: &str| info.get(k).filter(|v| truthy(v)).cloned();
    let (version, runtime) = (pick("ServerVersion"), pick("DefaultRuntime"));
    if version.is_none() && runtime.is_none() {
        return None;
    }
    let unknown = || Value::String("unknown".into());
    let mut out = Map::new();
    out.insert("version".into(), version.unwrap_or_else(unknown));
    out.insert("runtime".into(), runtime.unwrap_or_else(unknown));
    Some(Value::Object(out))
}

async fn collect_docker<R: Runner>(runner: &R) -> Value {
    let parsed = match run_subprocess(runner, DOCKER_INFO).await {
        Some(out) => parse_docker_info(&out),
        None => None,
    };
    match parsed {
        Some(d) => json!({"version": d["version"], "runtime": d["runtime"], "available": true}),
        None => json!({"version": null, "runtime": null, "available": false}),
    }
}

// ---- Aggregator ------------------------------------------------------------------------

/// A source file's text, `""` when unreadable (logged); universal newlines as Python's
/// text-mode `open`.
async fn read_text(path: &Path) -> String {
    let owned = path.to_path_buf();
    let read = tokio::task::spawn_blocking(move || std::fs::read(&owned)).await;
    match read {
        Ok(Ok(bytes)) => match String::from_utf8(bytes) {
            Ok(text) => text.replace("\r\n", "\n").replace('\r', "\n"),
            Err(e) => {
                log::warning(format!("{} unreadable: {e}", path.display()));
                String::new()
            }
        },
        Ok(Err(e)) => {
            log::warning(format!("{} unreadable: {e}", path.display()));
            String::new()
        }
        Err(e) => {
            log::warning(format!("{} unreadable: {e}", path.display()));
            String::new()
        }
    }
}

/// `collect_system_info`: `{cpu, ram, gpus, os, docker}`, with placeholders for what is
/// unavailable; never fails.
///
/// The GPU and Docker probes run concurrently (Python ran them one after the other): they
/// share no state, and `Runner`s answer by argv, so the order cannot change an answer; it
/// only keeps the worst case at the slowest chain (three nvidia-smi runs) instead of that
/// plus `docker info`.
pub async fn collect_system_info<R: Runner, N: NvmlSource>(
    probe: &GpuProbe<R, N>,
    src: &SysSources,
) -> Value {
    let cpu = parse_cpuinfo(&read_text(&src.cpuinfo).await)
        .unwrap_or_else(|| json!({"model": "unknown", "physical_cores": 0, "threads": 0}));
    let ram =
        parse_meminfo(&read_text(&src.meminfo).await).unwrap_or_else(|| json!({"total_mb": 0}));
    let (gpus, docker) = tokio::join!(collect_gpus(probe), collect_docker(probe.runner()));
    let os = collect_os(&read_text(&src.os_release).await, (src.uname)());
    json!({"cpu": cpu, "ram": ram, "gpus": gpus, "os": os, "docker": docker})
}

#[cfg(test)]
mod tests {
    use super::*;

    const CPUINFO_HT_DUAL_SOCKET: &str = "processor\t: 0\nmodel name\t: Intel(R) Xeon(R) Gold 6234 CPU @ 3.30GHz\nphysical id\t: 0\ncore id\t\t: 0\n\nprocessor\t: 1\nmodel name\t: Intel(R) Xeon(R) Gold 6234 CPU @ 3.30GHz\nphysical id\t: 0\ncore id\t\t: 0\n\nprocessor\t: 2\nmodel name\t: Intel(R) Xeon(R) Gold 6234 CPU @ 3.30GHz\nphysical id\t: 0\ncore id\t\t: 1\n\nprocessor\t: 3\nmodel name\t: Intel(R) Xeon(R) Gold 6234 CPU @ 3.30GHz\nphysical id\t: 0\ncore id\t\t: 1\n\nprocessor\t: 4\nmodel name\t: Intel(R) Xeon(R) Gold 6234 CPU @ 3.30GHz\nphysical id\t: 1\ncore id\t\t: 0\n\nprocessor\t: 5\nmodel name\t: Intel(R) Xeon(R) Gold 6234 CPU @ 3.30GHz\nphysical id\t: 1\ncore id\t\t: 0\n";
    const SMI_CSV: &str =
        "0, NVIDIA RTX A4000, 16376, 550.54.15\n1, NVIDIA RTX A4000, 16376, 550.54.15\n";
    const VERSION_R610: &str = "NVIDIA-SMI version  : 610.57.04\nNVML version        : 610.57\nDRIVER version      : Deprecated, see \"KMD version\" instead\nCUDA version        : Deprecated, see \"CUDA UMD version\" instead\nKMD version         : 610.57.04\nCUDA UMD version    : 13.3\n";

    #[test]
    fn cpuinfo_dual_socket_hyperthreaded() {
        assert_eq!(
            parse_cpuinfo(CPUINFO_HT_DUAL_SOCKET).unwrap(),
            json!({"model": "Intel(R) Xeon(R) Gold 6234 CPU @ 3.30GHz", "physical_cores": 3, "threads": 6})
        );
    }

    #[test]
    fn cpuinfo_without_physical_id_falls_back_to_threads() {
        let text = "processor\t: 0\nmodel name\t: AMD EPYC 7402P 24-Core Processor\n\nprocessor\t: 1\nmodel name\t: AMD EPYC 7402P 24-Core Processor\n";
        assert_eq!(
            parse_cpuinfo(text).unwrap(),
            json!({"model": "AMD EPYC 7402P 24-Core Processor", "physical_cores": 2, "threads": 2})
        );
    }

    #[test]
    fn cpuinfo_empty_is_none_and_no_model_is_unknown() {
        assert!(parse_cpuinfo("").is_none());
        assert!(parse_cpuinfo("   \n  ").is_none());
        let r = parse_cpuinfo("processor\t: 0\n").unwrap();
        assert_eq!(r["model"], "unknown");
        assert_eq!(r["threads"], 1);
    }

    #[test]
    fn cpuinfo_keys_keep_python_order() {
        let r = parse_cpuinfo("processor\t: 0\n").unwrap();
        let keys: Vec<&String> = r.as_object().unwrap().keys().collect();
        assert_eq!(keys, ["model", "physical_cores", "threads"]);
    }

    #[test]
    fn meminfo_floors_kb_to_mb() {
        let text = "MemTotal:       65820492 kB\nMemFree:        62000000 kB\n";
        assert_eq!(parse_meminfo(text).unwrap(), json!({"total_mb": 64277}));
        assert!(parse_meminfo("MemFree: 1234 kB\n").is_none());
        assert!(parse_meminfo("").is_none());
    }

    #[test]
    fn nvidia_smi_gpus_with_and_without_cuda() {
        let g = parse_nvidia_smi_gpus(SMI_CSV, Some("12.4"));
        assert_eq!(g.len(), 2);
        assert_eq!(
            g[1],
            json!({"index": 1, "name": "NVIDIA RTX A4000", "vram_total_mb": 16376, "driver_version": "550.54.15", "cuda_version": "12.4"})
        );
        let keys: Vec<&String> = g[0].as_object().unwrap().keys().collect();
        assert_eq!(
            keys,
            [
                "index",
                "name",
                "vram_total_mb",
                "driver_version",
                "cuda_version"
            ]
        );
        assert!(parse_nvidia_smi_gpus(SMI_CSV, None)
            .iter()
            .all(|g| g["cuda_version"].is_null()));
    }

    #[test]
    fn nvidia_smi_malformed_row_is_skipped() {
        let g = parse_nvidia_smi_gpus("this is garbage\n0, RTX A4000, 16376, 550.54.15\n", None);
        assert_eq!(g.len(), 1);
        assert_eq!(g[0]["index"], 0);
        assert!(parse_nvidia_smi_gpus("", Some("12.4")).is_empty());
    }

    #[test]
    fn cuda_version_formats() {
        assert_eq!(
            parse_cuda_version("CUDA Version        : 12.4\n").as_deref(),
            Some("12.4")
        );
        assert_eq!(
            parse_cuda_version("CUDA Version: 11.8").as_deref(),
            Some("11.8")
        );
        assert_eq!(parse_cuda_version("just some other output"), None);
        assert_eq!(parse_cuda_version(VERSION_R610).as_deref(), Some("13.3"));
        assert_eq!(
            parse_cuda_version(
                "CUDA version        : Deprecated, see \"CUDA UMD version\" instead\n"
            ),
            None
        );
        let banner = "| NVIDIA-SMI 610.57.04   KMD Version: 610.57.04   CUDA UMD Version: 13.3 |";
        assert_eq!(parse_cuda_version(banner).as_deref(), Some("13.3"));
        let banner = "| NVIDIA-SMI 550.54.15    Driver Version: 550.54.15    CUDA Version: 12.4  |";
        assert_eq!(parse_cuda_version(banner).as_deref(), Some("12.4"));
    }

    #[test]
    fn os_release_ubuntu_and_empty() {
        let kv = parse_os_release("PRETTY_NAME=\"Ubuntu 22.04.4 LTS\"\nNAME=\"Ubuntu\"\nVERSION_ID=\"22.04\"\nVERSION=\"22.04.4 LTS (Jammy Jellyfish)\"\nID=ubuntu\n");
        assert_eq!(kv["NAME"], "Ubuntu");
        assert_eq!(kv["VERSION"], "22.04.4 LTS (Jammy Jellyfish)");
        assert_eq!(kv["VERSION_ID"], "22.04");
        assert_eq!(kv["ID"], "ubuntu");
        assert!(parse_os_release("").is_empty());
    }

    #[test]
    fn os_falls_back_to_uname_and_unknown() {
        let os = collect_os("", ("Linux".into(), "6.1.0".into()));
        assert_eq!(
            os,
            json!({"name": "Linux", "version": "unknown", "kernel": "6.1.0"})
        );
        let os = collect_os("VERSION_ID=\"12\"\n", (String::new(), String::new()));
        assert_eq!(
            os,
            json!({"name": "unknown", "version": "12", "kernel": "unknown"})
        );
    }

    #[test]
    fn docker_info_payloads() {
        assert_eq!(
            parse_docker_info(
                r#"{"ServerVersion": "27.3.1", "DefaultRuntime": "nvidia", "Containers": 12}"#
            ),
            Some(json!({"version": "27.3.1", "runtime": "nvidia"}))
        );
        assert_eq!(parse_docker_info("not json"), None);
        assert_eq!(parse_docker_info("[]"), None);
        assert_eq!(parse_docker_info(r#"{"Containers": 1}"#), None);
        assert_eq!(
            parse_docker_info(r#"{"ServerVersion": "27.3.1"}"#),
            Some(json!({"version": "27.3.1", "runtime": "unknown"}))
        );
    }

    fn keys(v: &Value) -> Vec<&str> {
        v.as_object().unwrap().keys().map(|k| k.as_str()).collect()
    }

    #[tokio::test]
    async fn system_info_payload_keeps_python_key_order() {
        use crate::config::{ProbeMode, Profile};
        use crate::gpu::nvml::FakeNvml;
        use crate::gpu::run::FakeRunner;

        let case = json!({
            "nvml": null,
            "commands": {
                "docker info --format {{json .}}": {
                    "stdout": "{\"ServerVersion\": \"24.0.7\", \"DefaultRuntime\": \"runc\"}",
                    "exit": 0
                }
            }
        });
        let probe = GpuProbe::new(
            Profile::Linux,
            ProbeMode::parse("auto"),
            FakeRunner::from_case(&case),
            FakeNvml::from_case(&case),
        );
        let dir = tempfile::tempdir().unwrap();
        let src = SysSources {
            cpuinfo: dir.path().join("cpuinfo"),
            meminfo: dir.path().join("meminfo"),
            os_release: dir.path().join("os-release"),
            uname: || ("Linux".into(), "6.1.0".into()),
        };
        let info = collect_system_info(&probe, &src).await;
        assert_eq!(keys(&info), ["cpu", "ram", "gpus", "os", "docker"]);
        assert_eq!(keys(&info["os"]), ["name", "version", "kernel"]);
        assert_eq!(keys(&info["docker"]), ["version", "runtime", "available"]);
        assert_eq!(info["docker"]["available"], true);
    }

    #[tokio::test]
    async fn missing_or_failing_command_logs_at_debug_only() {
        use crate::gpu::log::{capture, Level};
        use crate::gpu::run::{FakeAnswer, FakeRunner};

        // Python logged both at info, which its unconfigured logging never printed.
        let runner = FakeRunner::new([(
            "nvidia-smi --version".to_string(),
            FakeAnswer::Exit {
                code: 9,
                stdout: String::new(),
                stderr: " driver gone \n".into(),
            },
        )]);
        capture::take();
        assert_eq!(run_subprocess(&runner, &["docker", "info"]).await, None);
        assert_eq!(
            run_subprocess(&runner, &["nvidia-smi", "--version"]).await,
            None
        );
        assert_eq!(
            capture::take(),
            vec![
                (Level::Debug, "docker not on PATH".to_string()),
                (Level::Debug, "nvidia-smi exit 9: driver gone".to_string()),
            ]
        );
    }
}
