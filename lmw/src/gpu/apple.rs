//! The apple profile's readings, ported from `app/system/gpu_apple.py` (ioreg
//! AGXAccelerator), `app/system/apple/capacity_sysctl.py`, `apple/memory.py` and
//! `apple/metal.py`, and the device budget of `app/models/capacity.py`
//! (`UnifiedCapacity.device_budget`, `unified_device_budget`).
//!
//! Same contract as the Python: parse text, degrade every unreadable field to `None`
//! ("not reported", never 0), never fail. The subprocesses themselves run in
//! `GpuProbe` (`mod.rs`); the parsers here take their stdout.
//!
//! Python's integers are unbounded; these are `i64`. A reading past `i64` (no real
//! memory size is) is `None` here where Python would carry the big number. Digits are
//! ASCII (Python's `\d` and `int()` also take other scripts' digits; these tools print
//! none).

use std::sync::LazyLock;
use std::time::Duration;

use regex::Regex;
use serde::Serialize;

use super::types::{GpuInfo, GpuLive};

/// `IOREG_AGX_CMD`.
pub const IOREG_AGX_CMD: [&str; 6] = ["ioreg", "-r", "-c", "AGXAccelerator", "-d", "2"];
/// `_run_ioreg`'s timeout, for ioreg and the capacity sysctls.
pub const IOREG_TIMEOUT: Duration = Duration::from_secs(5);
/// `routes_shell._run`'s timeout, for the memory probes.
pub const MEMORY_PROBE_TIMEOUT: Duration = Duration::from_secs(2);

pub const MEMSIZE_CMD: [&str; 3] = ["sysctl", "-n", "hw.memsize"];
pub const MEMSIZE_USABLE_CMD: [&str; 3] = ["sysctl", "-n", "hw.memsize_usable"];
pub const WIRED_LIMIT_CMD: [&str; 3] = ["sysctl", "-n", "iogpu.wired_limit_mb"];
pub const VM_STAT_CMD: [&str; 1] = ["vm_stat"];
pub const SWAPUSAGE_CMD: [&str; 3] = ["sysctl", "-n", "vm.swapusage"];
pub const MEMORYSTATUS_LEVEL_CMD: [&str; 3] = ["sysctl", "-n", "kern.memorystatus_level"];

const MIB: i64 = 1 << 20;

fn regex(pattern: &str) -> Regex {
    Regex::new(pattern).expect("a valid pattern")
}

// ---- Python string helpers ---------------------------------------------------------------

/// Python's `str.isspace`: Unicode White_Space plus U+001C..U+001F.
fn py_isspace(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

/// Python's `str.strip()`.
pub(crate) fn py_strip(s: &str) -> &str {
    s.trim_matches(py_isspace)
}

/// Python's `str.splitlines()` (line ends dropped).
fn py_splitlines(s: &str) -> Vec<&str> {
    let mut lines = Vec::new();
    let mut start = 0;
    let mut chars = s.char_indices().peekable();
    while let Some((i, c)) = chars.next() {
        let is_break = matches!(
            c,
            '\n' | '\r'
                | '\u{0b}'
                | '\u{0c}'
                | '\u{1c}'
                | '\u{1d}'
                | '\u{1e}'
                | '\u{85}'
                | '\u{2028}'
                | '\u{2029}'
        );
        if !is_break {
            continue;
        }
        lines.push(&s[start..i]);
        start = i + c.len_utf8();
        if c == '\r' {
            if let Some(&(j, '\n')) = chars.peek() {
                chars.next();
                start = j + 1;
            }
        }
    }
    if start < s.len() {
        lines.push(&s[start..]);
    }
    lines
}

/// `s.strip()`, then a non-empty ASCII all-digit string as an `i64`; else `None`.
fn ascii_uint(text: &str) -> Option<i64> {
    let s = py_strip(text);
    if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    s.parse().ok()
}

// ---- ioreg AGXAccelerator (gpu_apple.py) -----------------------------------------------------

/// An object header; not line-anchored (later objects are nested under the first).
static AGX_HEADER: LazyLock<Regex> =
    LazyLock::new(|| regex(r"[+-]o\s+(\S+)\s+<class\s+AGXAccelerator[^\n]*"));
/// The object's dictionary, opening on the very next line behind any tree art.
static BODY_OPEN: LazyLock<Regex> = LazyLock::new(|| regex(r"^\r?\n[ \t|]*\{"));
/// One `"key" = value` property line.
static PROP_LINE: LazyLock<Regex> = LazyLock::new(|| regex(r#""([^"]+)"\s*=\s*(\S.*)$"#));

/// `_entry_blocks`: one `(object, dictionary body)` per AGXAccelerator object. A header
/// without a dictionary on its next line (it never borrows the next object's), or with
/// an unclosed one, is skipped.
fn entry_blocks(stdout: &str) -> Vec<(&str, &str)> {
    let mut entries = Vec::new();
    for m in AGX_HEADER.captures_iter(stdout) {
        let header = m.get(0).expect("group 0 always matches");
        let obj = m.get(1).expect("group 1 is not optional").as_str();
        let Some(open) = BODY_OPEN.find(&stdout[header.end()..]) else {
            continue;
        };
        let open_pos = header.end() + open.end() - 1;
        // Braces are ASCII, so stepping over bytes never splits a character.
        let mut depth = 0i64;
        let mut close_pos = None;
        for (i, b) in stdout.bytes().enumerate().skip(open_pos) {
            if b == b'{' {
                depth += 1;
            } else if b == b'}' {
                depth -= 1;
                if depth == 0 {
                    close_pos = Some(i);
                    break;
                }
            }
        }
        if let Some(close) = close_pos {
            entries.push((obj, &stdout[open_pos..=close]));
        }
    }
    entries
}

fn braces(s: &str) -> i64 {
    s.matches('{').count() as i64 - s.matches('}').count() as i64
}

/// `_props`: the top-level `"key" = value` pairs of a dictionary body, the first of a
/// repeated key kept. A value opening a `{` is its raw brace-balanced span (the lines
/// joined by `\n`); a scalar is cut at its first `,`, stripped of a closing `}` and
/// unquoted. Every value is a string, as in Python.
fn props(body: &str) -> Vec<(String, String)> {
    let lines = py_splitlines(body);
    let mut out: Vec<(String, String)> = Vec::new();
    let mut i = 0;
    while i < lines.len() {
        let line = lines[i];
        i += 1;
        let Some(m) = PROP_LINE.captures(line) else {
            continue;
        };
        let key = m[1].to_string();
        let val = py_strip(&m[2]);
        let value = if val.starts_with('{') {
            let mut parts = vec![val];
            let mut depth = braces(val);
            while depth > 0 && i < lines.len() {
                parts.push(lines[i]);
                depth += braces(lines[i]);
                i += 1;
            }
            parts.join("\n")
        } else {
            let first = val.split(',').next().unwrap_or_default();
            let v = py_strip(py_strip(first).trim_end_matches('}'));
            if v.chars().count() >= 2 && v.starts_with('"') && v.ends_with('"') {
                v[1..v.len() - 1].to_string()
            } else {
                v.to_string()
            }
        };
        if !out.iter().any(|(k, _)| *k == key) {
            out.push((key, value));
        }
    }
    out
}

fn prop<'a>(props: &'a [(String, String)], key: &str) -> Option<&'a str> {
    props
        .iter()
        .find(|(k, _)| k == key)
        .map(|(_, v)| v.as_str())
}

/// A `PerformanceStatistics` reading: `_ps_field`'s int / float / str.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Reading {
    Int(i64),
    Float(f64),
    Str,
}

/// `_ps_field`'s pattern for one `PerformanceStatistics` field.
fn ps_field_regex(name: &str) -> Regex {
    regex(&format!(
        r#""{}"\s*=\s*("[^"]*"|-?[0-9]+(?:\.[0-9]+)?)"#,
        regex::escape(name)
    ))
}

static PS_DEVICE_UTILIZATION: LazyLock<Regex> =
    LazyLock::new(|| ps_field_regex("Device Utilization %"));
static PS_IN_USE_MEMORY: LazyLock<Regex> = LazyLock::new(|| ps_field_regex("In use system memory"));

/// `_ps_field`: one field (its pattern, `ps_field_regex`) of a `PerformanceStatistics`
/// span, or `None` when absent. An integer past `i64` is read as the float closest to
/// it, which keeps it out of the utilization range and saturates the used memory, never
/// wraps.
fn ps_field(raw: Option<&str>, field: &Regex) -> Option<Reading> {
    let tok = field.captures(raw?)?.get(1)?.as_str();
    if tok.starts_with('"') {
        return Some(Reading::Str);
    }
    if !tok.contains('.') {
        if let Ok(v) = tok.parse::<i64>() {
            return Some(Reading::Int(v));
        }
    }
    tok.parse::<f64>().ok().map(Reading::Float)
}

/// `parse_ioreg_agx`: one row per AGXAccelerator object, indexed 0.. in output order.
/// `memory_total_mib` is the device budget passed in (not `hw.memsize`); `compute_cap`
/// and every telemetry field are `None`. An unreadable utilization (or one outside
/// 0..=100) or used-memory reading is 0: those fields are not optional. Garbage
/// gives `[]`.
pub fn parse_ioreg_agx(stdout: &str, budget_mib: i64) -> Vec<GpuLive> {
    let mut out = Vec::new();
    for (index, (_obj, body)) in entry_blocks(stdout).into_iter().enumerate() {
        let props = props(body);
        let name = match prop(&props, "model") {
            Some(n) if !n.is_empty() => n.to_string(),
            _ => "Apple GPU".to_string(),
        };
        let ps = prop(&props, "PerformanceStatistics");
        let utilization = match ps_field(ps, &PS_DEVICE_UTILIZATION) {
            Some(Reading::Int(v)) if (0..=100).contains(&v) => v,
            Some(Reading::Float(v)) if (0.0..=100.0).contains(&v) => v.trunc() as i64,
            _ => 0,
        };
        let used = match ps_field(ps, &PS_IN_USE_MEMORY) {
            Some(Reading::Int(v)) if v >= 0 => v / MIB,
            Some(Reading::Float(v)) if v >= 0.0 => (v / MIB as f64).floor() as i64,
            _ => 0,
        };
        let index = index as i64;
        out.push(GpuLive {
            index,
            uuid: format!("apple-gpu-{index}"),
            name,
            memory_total_mib: budget_mib,
            memory_used_mib: used,
            memory_free_mib: budget_mib.saturating_sub(used).max(0),
            utilization_pct: utilization,
            ..GpuLive::default()
        });
    }
    out
}

/// `parse_ioreg_agx_info`: the `GpuInfo` projection of the same parse.
pub fn parse_ioreg_agx_info(stdout: &str, budget_mib: i64) -> Vec<GpuInfo> {
    parse_ioreg_agx(stdout, budget_mib)
        .into_iter()
        .map(|g| GpuInfo {
            index: g.index,
            name: g.name,
            memory_total_mib: g.memory_total_mib,
            memory_used_mib: g.memory_used_mib,
            utilization_pct: g.utilization_pct,
            power_w: None,
        })
        .collect()
}

// ---- the capacity sysctls (capacity_sysctl.py) ---------------------------------------------

/// `parse_sysctl_uint`: `sysctl -n <key>` as a non-negative integer, or `None` (empty,
/// signed, fractional, non-ASCII digits, an embedded newline, or above 2**63 - 1).
pub fn parse_sysctl_uint(text: &str) -> Option<i64> {
    ascii_uint(text)
}

/// `CapacitySysctls`: a field is `None` when that probe could not read it.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CapacitySysctls {
    pub memsize_usable: Option<i64>,
    pub wired_limit_mb: Option<i64>,
}

/// `read_capacity_sysctls`: `hw.memsize_usable` then `iogpu.wired_limit_mb` through
/// `run` (argv to stdout, `None` when it failed). A usable size of 0 is an unreadable
/// probe (`None`); a wired limit of 0 is the OS default and stays 0.
pub fn read_capacity_sysctls(mut run: impl FnMut(&[&str]) -> Option<String>) -> CapacitySysctls {
    let memsize_usable = run(&MEMSIZE_USABLE_CMD)
        .and_then(|out| parse_sysctl_uint(&out))
        .filter(|&v| v != 0);
    let wired_limit_mb = run(&WIRED_LIMIT_CMD).and_then(|out| parse_sysctl_uint(&out));
    CapacitySysctls {
        memsize_usable,
        wired_limit_mb,
    }
}

// ---- the device budget (models/capacity.py) ----------------------------------------------

/// The four readings behind `gpu._apple_capacity()` (`UnifiedCapacity`'s fields), each
/// `None` when unread: `hw.memsize`, `hw.memsize_usable`, `iogpu.wired_limit_mb` (0 =
/// the OS default) and `MTLDevice.recommendedMaxWorkingSetSize`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct UnifiedReadings {
    pub memsize: Option<i64>,
    pub memsize_usable: Option<i64>,
    pub wired_limit_mb: Option<i64>,
    pub device_ceiling: Option<i64>,
}

/// `_positive`: the value when it is above 0, else 0.
fn positive(v: Option<i64>) -> i64 {
    v.filter(|&v| v > 0).unwrap_or(0)
}

/// `unified_device_budget`: `min(device_ceiling, wired ceiling)`, a wired limit of 0
/// meaning the ceiling. A wired limit too large for `i64` bytes is above any ceiling.
pub fn unified_device_budget(device_ceiling: i64, wired_limit_mb: i64) -> i64 {
    let wired_ceiling = if wired_limit_mb != 0 {
        wired_limit_mb.saturating_mul(MIB)
    } else {
        device_ceiling
    };
    device_ceiling.min(wired_ceiling)
}

impl UnifiedReadings {
    /// `UnifiedCapacity.device_budget`: the bytes the GPU may claim before the OS
    /// reserve, fail closed: 0 without a positive `hw.memsize`; an unknown or
    /// non-positive ceiling is `hw.memsize`; never above `hw.memsize`; an unknown wired
    /// limit is the OS default.
    pub fn device_budget(&self) -> i64 {
        let memsize = positive(self.memsize);
        if memsize == 0 {
            return 0;
        }
        let ceiling = match positive(self.device_ceiling) {
            0 => memsize,
            c => c.min(memsize),
        };
        unified_device_budget(ceiling, positive(self.wired_limit_mb))
    }
}

// ---- memory pressure (memory.py) ---------------------------------------------------------

/// `parse_vm_stat`'s dict: bytes per page-count field, or `None`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct VmStat {
    pub free: Option<i64>,
    pub active: Option<i64>,
    pub inactive: Option<i64>,
    pub wired: Option<i64>,
    pub compressed: Option<i64>,
    pub speculative: Option<i64>,
}

static VM_STAT_HEADER: LazyLock<Regex> = LazyLock::new(|| regex(r"page size of ([0-9]+) bytes"));

/// One whole count line per field, in `VmStat`'s field order.
static VM_STAT_FIELDS: LazyLock<[Regex; 6]> = LazyLock::new(|| {
    [
        "Pages free",
        "Pages active",
        "Pages inactive",
        "Pages wired down",
        "Pages occupied by compressor",
        "Pages speculative",
    ]
    .map(|label| {
        regex(&format!(
            r"(?m)^{}:[ \t]*([0-9]+)\.?[ \t]*$",
            regex::escape(label)
        ))
    })
});

/// `parse_vm_stat`: page counts times the page size of the header line, which is never
/// assumed: no header, or a page size of 0, makes every field `None`. A count must be
/// the whole line (`Pages free:   4024.`). Exact integer math; past `i64` is `None`.
pub fn parse_vm_stat(text: &str) -> VmStat {
    let page_size = VM_STAT_HEADER
        .captures(text)
        .and_then(|c| c[1].parse::<i64>().ok())
        .unwrap_or(0);
    if page_size <= 0 {
        return VmStat::default();
    }
    let [free, active, inactive, wired, compressed, speculative] =
        VM_STAT_FIELDS.each_ref().map(|re| {
            let count: i64 = re.captures(text)?[1].parse().ok()?;
            count.checked_mul(page_size)
        });
    VmStat {
        free,
        active,
        inactive,
        wired,
        compressed,
        speculative,
    }
}

/// `parse_swapusage`'s dict.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SwapUsage {
    pub total_bytes: Option<i64>,
    pub used_bytes: Option<i64>,
    pub free_bytes: Option<i64>,
}

/// `total = …`, `used = …`, `free = …`, in `SwapUsage`'s field order.
static SWAP_FIELDS: LazyLock<[Regex; 3]> =
    LazyLock::new(|| ["total", "used", "free"].map(|key| regex(&format!(r"{key} = (\S+)"))));

static SWAP_AMOUNT: LazyLock<Regex> = LazyLock::new(|| regex(r"^([0-9]+)(?:\.([0-9]+))?([MG]?)$"));

/// `_parse_swap_amount`: `2048.00M` as bytes (`M` = 2**20, `G` = 2**30, bare = bytes),
/// truncated as `int(Decimal(v) * factor)` truncates; `None` for any other shape.
fn parse_swap_amount(raw: &str) -> Option<i64> {
    let c = SWAP_AMOUNT.captures(raw)?;
    let factor: i128 = match &c[3] {
        "M" => 1 << 20,
        "G" => 1 << 30,
        _ => 1,
    };
    let whole: i128 = c[1].parse().ok()?;
    // The fraction to 19 digits: what it leaves out is below 2**30 * 1e-19 bytes, so
    // the truncated result is Python's for any amount `sysctl` prints.
    let frac_bytes = match c.get(2) {
        Some(f) => {
            let digits = &f.as_str()[..f.as_str().len().min(19)];
            let num: i128 = digits.parse().ok()?;
            num * factor / 10_i128.pow(digits.len() as u32)
        }
        None => 0,
    };
    let bytes = whole.checked_mul(factor)?.checked_add(frac_bytes)?;
    i64::try_from(bytes).ok()
}

/// `parse_swapusage`: `total = 2048.00M  used = 1024.50M  free = 1023.50M (encrypted)`,
/// each field on its own; an unparseable or missing one is `None`.
pub fn parse_swapusage(text: &str) -> SwapUsage {
    let [total_bytes, used_bytes, free_bytes] = SWAP_FIELDS
        .each_ref()
        .map(|re| parse_swap_amount(re.captures(text)?.get(1)?.as_str()));
    SwapUsage {
        total_bytes,
        used_bytes,
        free_bytes,
    }
}

/// `parse_memorystatus_level`: a non-negative integer, else `None`.
pub fn parse_memorystatus_level(text: &str) -> Option<i64> {
    ascii_uint(text)
}

/// `MemoryPressure`: one memory reading, a field `None` when its probe could not read it.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct MemoryPressure {
    pub free: Option<i64>,
    pub active: Option<i64>,
    pub inactive: Option<i64>,
    pub wired: Option<i64>,
    pub compressed: Option<i64>,
    pub speculative: Option<i64>,
    pub swap_total_bytes: Option<i64>,
    pub swap_used_bytes: Option<i64>,
    pub swap_free_bytes: Option<i64>,
    pub pressure_level: Option<i64>,
}

/// `read_memory_pressure`: `vm_stat`, `vm.swapusage` and `kern.memorystatus_level`
/// through `run` (argv to stdout, `None` when it failed), each failure leaving only its
/// own fields `None`.
pub fn read_memory_pressure(mut run: impl FnMut(&[&str]) -> Option<String>) -> MemoryPressure {
    let vm_stat = run(&VM_STAT_CMD);
    let swap = run(&SWAPUSAGE_CMD);
    let level = run(&MEMORYSTATUS_LEVEL_CMD);
    let mut result = MemoryPressure::default();
    if let Some(out) = vm_stat {
        let pages = parse_vm_stat(&out);
        result.free = pages.free;
        result.active = pages.active;
        result.inactive = pages.inactive;
        result.wired = pages.wired;
        result.compressed = pages.compressed;
        result.speculative = pages.speculative;
    }
    if let Some(out) = swap {
        let parsed = parse_swapusage(&out);
        result.swap_total_bytes = parsed.total_bytes;
        result.swap_used_bytes = parsed.used_bytes;
        result.swap_free_bytes = parsed.free_bytes;
    }
    if let Some(out) = level {
        result.pressure_level = parse_memorystatus_level(&out);
    }
    result
}

// ---- the Metal ceiling (metal.py) --------------------------------------------------------

/// The Metal device ceiling, `MTLDevice.recommendedMaxWorkingSetSize` in bytes: `None`
/// when Metal is unavailable or the reading is not in `1..=2**63 - 1`. Synchronous (the
/// first call may create the device); call it off the async threads.
pub trait MetalCeiling: Send + Sync + 'static {
    fn ceiling(&self) -> Option<i64>;
}

/// A device reading, kept only when it is a positive `i64`.
#[cfg(any(target_os = "macos", test))]
fn ceiling_from_u64(value: u64) -> Option<i64> {
    i64::try_from(value).ok().filter(|&v| v > 0)
}

/// The system default Metal device. On macOS it is resolved at the first call and kept
/// (or the fact that there is none), and the ceiling is re-read on every call, so a
/// change the OS makes to it is seen without a restart. Elsewhere always `None`.
#[derive(Default)]
pub struct SystemMetal {
    #[cfg(target_os = "macos")]
    device: std::sync::OnceLock<Option<macos::Device>>,
}

impl SystemMetal {
    /// Cheap: nothing is resolved until the first `ceiling()`.
    pub fn new() -> SystemMetal {
        SystemMetal::default()
    }
}

#[cfg(target_os = "macos")]
impl MetalCeiling for SystemMetal {
    fn ceiling(&self) -> Option<i64> {
        let device = self.device.get_or_init(macos::default_device).as_ref()?;
        ceiling_from_u64(macos::recommended_max_working_set_size(device))
    }
}

#[cfg(not(target_os = "macos"))]
impl MetalCeiling for SystemMetal {
    fn ceiling(&self) -> Option<i64> {
        None
    }
}

#[cfg(target_os = "macos")]
mod macos {
    use objc2::rc::Retained;
    use objc2::runtime::ProtocolObject;
    use objc2_metal::MTLDevice;

    // `MTLCreateSystemDefaultDevice` gives nil in a process that has not linked
    // CoreGraphics (objc2-metal's own note). The empty block only adds the link.
    #[link(name = "CoreGraphics", kind = "framework")]
    extern "C" {}

    /// objc2-metal declares `MTLDevice: Send + Sync` (Metal devices are thread-safe), so
    /// the kept device can be read from any thread.
    pub(super) type Device = Retained<ProtocolObject<dyn MTLDevice>>;

    /// `MTLCreateSystemDefaultDevice()`: `None` when the Mac has no Metal device.
    pub(super) fn default_device() -> Option<Device> {
        objc2_metal::MTLCreateSystemDefaultDevice()
    }

    pub(super) fn recommended_max_working_set_size(device: &Device) -> u64 {
        device.recommendedMaxWorkingSetSize()
    }
}

/// Test double: the `metal_ceiling` of a golden-vector case, returned as is. Only with
/// the `test-support` feature.
#[cfg(feature = "test-support")]
pub struct FakeMetal(pub Option<i64>);

#[cfg(feature = "test-support")]
impl FakeMetal {
    pub fn from_case(case: &serde_json::Value) -> FakeMetal {
        FakeMetal(case.get("metal_ceiling").and_then(|v| v.as_i64()))
    }
}

#[cfg(feature = "test-support")]
impl MetalCeiling for FakeMetal {
    fn ceiling(&self) -> Option<i64> {
        self.0
    }
}

#[cfg(test)]
mod tests;
