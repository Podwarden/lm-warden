//! nvidia-smi: the commands, and pure ports of the parsers in `app/system/gpu.py`.
//!
//! Each parser keeps Python's rules exactly: the same column counts, the same
//! "[N/A]" / "[Not Supported]" sentinels becoming `None` (never 0), the same rows skipped.
//! The small `py_*` helpers reproduce the Python built-ins the parsers lean on
//! (`str.splitlines`, `int()`, `float()`), so an odd line parses the same way here.

use std::collections::HashMap;
use std::sync::LazyLock;

use regex::Regex;

use super::log;
use super::types::{
    GpuComputeApp, GpuInfo, GpuLive, GpuTopology, NvlinkState, NvlinkStatus, PcieCaps,
    StaticGpuFacts, TempLimits, ThrottleReasons,
};
use crate::config::py_repr;

/// The per-card query the stats sampler runs (`query_gpus`): power.draw is the 6th field.
pub const NVIDIA_SMI_CMD: &[&str] = &[
    "nvidia-smi",
    "--query-gpu=index,name,memory.total,memory.used,utilization.gpu,power.draw",
    "--format=csv,noheader,nounits",
];

/// The live snapshot's query; see `gpu.py` for what each column group is for.
pub const NVIDIA_SMI_LIVE_CMD: &[&str] = &[
    "nvidia-smi",
    concat!(
        "--query-gpu=index,uuid,name,memory.total,memory.used,memory.free,utilization.gpu,compute_cap,",
        "pci.bus_id,temperature.gpu,fan.speed,power.draw,power.limit,ecc.mode.current,pstate,clocks.sm,",
        "pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,pcie.link.width.max,",
        "clocks.max.sm,clocks.mem,clocks.max.mem",
    ),
    "--format=csv,noheader,nounits",
];

/// Column counts of NVIDIA_SMI_LIVE_CMD over time; every shape still parses.
const LIVE_COLS_TELEMETRY: usize = 16;
const LIVE_COLS_PCIE: usize = 20;
const LIVE_COLS_FULL: usize = 23;
const LIVE_COL_COUNTS: [usize; 5] = [7, 8, LIVE_COLS_TELEMETRY, LIVE_COLS_PCIE, LIVE_COLS_FULL];

/// The throttle-reason query in its two spellings (R535 renamed the family); queried apart
/// from the live query because an unknown field makes nvidia-smi reject the whole query.
pub const NVIDIA_SMI_THROTTLE_CMDS: [&[&str]; 2] = [
    &[
        "nvidia-smi",
        concat!(
            "--query-gpu=index,clocks_throttle_reasons.active,",
            "clocks_throttle_reasons.sw_thermal_slowdown,",
            "clocks_throttle_reasons.hw_thermal_slowdown,",
            "clocks_throttle_reasons.sw_power_cap",
        ),
        "--format=csv,noheader",
    ],
    &[
        "nvidia-smi",
        concat!(
            "--query-gpu=index,clocks_event_reasons.active,",
            "clocks_event_reasons.sw_thermal_slowdown,",
            "clocks_event_reasons.hw_thermal_slowdown,",
            "clocks_event_reasons.sw_power_cap",
        ),
        "--format=csv,noheader",
    ],
];

/// NVML's nvmlClocksThrottleReasons bits, as the `.active` column prints them.
const THROTTLE_BIT_GPU_IDLE: i64 = 0x1;
const THROTTLE_BIT_SW_POWER_CAP: i64 = 0x4;
const THROTTLE_BIT_HW_SLOWDOWN: i64 = 0x8;
const THROTTLE_BIT_SW_THERMAL: i64 = 0x20;
const THROTTLE_BIT_HW_THERMAL: i64 = 0x40;
const THROTTLE_BIT_HW_POWER_BRAKE: i64 = 0x80;

pub const NVIDIA_SMI_TOPO_CMD: &[&str] = &["nvidia-smi", "topo", "-m"];

pub const NVIDIA_SMI_PCIE_CAPS_CMD: &[&str] = &[
    "nvidia-smi",
    "--query-gpu=index,pcie.link.gen.gpumax,pcie.link.gen.hostmax",
    "--format=csv,noheader,nounits",
];

pub const NVIDIA_SMI_NVLINK_CMD: &[&str] = &["nvidia-smi", "nvlink", "-s"];

pub const NVIDIA_SMI_TEMP_CMD: &[&str] = &["nvidia-smi", "-q", "-d", "TEMPERATURE"];

pub const NVIDIA_SMI_APPS_CMD: &[&str] = &[
    "nvidia-smi",
    "--query-compute-apps=pid,gpu_uuid,process_name,used_memory",
    "--format=csv,noheader,nounits",
];

// ---- Python built-ins ------------------------------------------------------------------

/// `str.splitlines()`: every line boundary Python knows, not only `\n` / `\r\n`.
pub(crate) fn py_splitlines(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start = 0;
    let mut chars = s.char_indices().peekable();
    while let Some((i, c)) = chars.next() {
        let boundary = matches!(
            c,
            '\n' | '\r'
                | '\x0b'
                | '\x0c'
                | '\x1c'
                | '\x1d'
                | '\x1e'
                | '\u{85}'
                | '\u{2028}'
                | '\u{2029}'
        );
        if !boundary {
            continue;
        }
        out.push(&s[start..i]);
        let mut end = i + c.len_utf8();
        if c == '\r' {
            if let Some(&(j, '\n')) = chars.peek() {
                chars.next();
                end = j + 1;
            }
        }
        start = end;
    }
    if start < s.len() {
        out.push(&s[start..]);
    }
    out
}

/// Drops the `_` separators Python's `int()` / `float()` allow between two digits; `None`
/// when one is anywhere else (Python refuses those).
fn without_digit_separators(s: &str) -> Option<String> {
    if !s.contains('_') {
        return Some(s.to_string());
    }
    let b = s.as_bytes();
    for (i, &c) in b.iter().enumerate() {
        if c == b'_' {
            let before = i > 0 && b[i - 1].is_ascii_hexdigit();
            let after = i + 1 < b.len() && b[i + 1].is_ascii_hexdigit();
            if !(before && after) {
                return None;
            }
        }
    }
    Some(s.replace('_', ""))
}

/// `int(s)` for a decimal string; `None` where Python raises `ValueError`.
pub(crate) fn py_int(s: &str) -> Option<i64> {
    let t = without_digit_separators(s.trim())?;
    let digits = t.strip_prefix(['+', '-']).unwrap_or(&t);
    if digits.is_empty() || !digits.bytes().all(|c| c.is_ascii_digit()) {
        return None;
    }
    t.parse().ok()
}

/// `int(s, 16)`: an optional sign and `0x` prefix, then hex digits.
fn py_int_hex(s: &str) -> Option<i64> {
    let t = without_digit_separators(s.trim())?;
    let (neg, rest) = match t.as_bytes().first() {
        Some(b'-') => (true, &t[1..]),
        Some(b'+') => (false, &t[1..]),
        _ => (false, &t[..]),
    };
    let rest = rest
        .strip_prefix("0x")
        .or_else(|| rest.strip_prefix("0X"))
        .unwrap_or(rest);
    if rest.is_empty() || !rest.bytes().all(|c| c.is_ascii_hexdigit()) {
        return None;
    }
    let v = i64::from_str_radix(rest, 16).ok()?;
    Some(if neg { -v } else { v })
}

/// `float(s)`; `None` where Python raises `ValueError`.
pub(crate) fn py_float(s: &str) -> Option<f64> {
    let t = without_digit_separators(s.trim())?;
    let body = t.strip_prefix(['+', '-']).unwrap_or(&t);
    let low = body.to_ascii_lowercase();
    if matches!(low.as_str(), "inf" | "infinity" | "nan") {
        return t.parse().ok();
    }
    // Rust also reads forms Python refuses ("1e", "e5" are refused by both; this keeps to
    // digits, one point and one exponent, which is what both accept).
    if body.is_empty()
        || !body
            .bytes()
            .all(|c| c.is_ascii_digit() || b".eE+-".contains(&c))
    {
        return None;
    }
    t.parse().ok()
}

fn is_sentinel(s: &str) -> bool {
    let up = s.to_uppercase();
    s.is_empty() || s.starts_with('[') || up == "N/A" || up == "NOT SUPPORTED"
}

/// `_parse_optional_float`: `None` on the sentinels and on anything non-numeric.
fn parse_optional_float(raw: &str) -> Option<f64> {
    let s = raw.trim();
    if is_sentinel(s) {
        return None;
    }
    let v = py_float(s);
    if v.is_none() {
        log::debug(format!(
            "nvidia-smi non-numeric optional float skipped: {}",
            py_repr(raw)
        ));
    }
    v
}

/// `_parse_optional_int`: through float, so "80.00" parses; truncated toward zero.
/// Python raises on an infinite or NaN reading here; this reads it as not reported.
fn parse_optional_int(raw: &str) -> Option<i64> {
    parse_optional_float(raw)
        .filter(|f| f.is_finite())
        .map(|f| f.trunc() as i64)
}

/// `_parse_optional_str`: free text ("P2", a bus id) that may still be a sentinel.
fn parse_optional_str(raw: &str) -> Option<String> {
    let s = raw.trim();
    if is_sentinel(s) {
        return None;
    }
    Some(s.to_string())
}

fn parse_ecc_mode(raw: &str) -> Option<bool> {
    let s = parse_optional_str(raw)?;
    match s.to_lowercase().as_str() {
        "enabled" => Some(true),
        "disabled" => Some(false),
        _ => {
            log::debug(format!(
                "nvidia-smi unrecognised ecc.mode.current skipped: {}",
                py_repr(raw)
            ));
            None
        }
    }
}

fn csv_parts(line: &str) -> Vec<&str> {
    line.split(',').map(str::trim).collect()
}

// ---- the per-card queries --------------------------------------------------------------

/// Parser for NVIDIA_SMI_CMD: 5 (pre-power) or 6 columns.
pub fn parse_nvidia_smi_csv(stdout: &str) -> Vec<GpuInfo> {
    let mut out = Vec::new();
    for line in py_splitlines(stdout) {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let parts = csv_parts(line);
        if parts.len() != 5 && parts.len() != 6 {
            continue;
        }
        let power_w = if parts.len() == 6 {
            parse_optional_float(parts[5])
        } else {
            None
        };
        let row = (|| {
            Some(GpuInfo {
                index: py_int(parts[0])?,
                name: parts[1].to_string(),
                memory_total_mib: py_int(parts[2])?,
                memory_used_mib: py_int(parts[3])?,
                utilization_pct: py_int(parts[4])?,
                power_w,
            })
        })();
        match row {
            Some(g) => out.push(g),
            None => log::warning(format!(
                "nvidia-smi malformed row skipped: {}",
                py_repr(line)
            )),
        }
    }
    out
}

/// Parser for NVIDIA_SMI_LIVE_CMD, in each of its column counts (7, 8, 16, 20, 23); the
/// fields a shorter row lacks stay `None`, and each optional field degrades on its own.
pub fn parse_nvidia_smi_live_csv(stdout: &str) -> Vec<GpuLive> {
    let mut out = Vec::new();
    for line in py_splitlines(stdout) {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let parts = csv_parts(line);
        if !LIVE_COL_COUNTS.contains(&parts.len()) {
            continue;
        }
        let compute_cap = if parts.len() >= 8 {
            parse_optional_float(parts[7])
        } else {
            None
        };
        let row = (|| {
            Some(GpuLive {
                index: py_int(parts[0])?,
                uuid: parts[1].to_string(),
                name: parts[2].to_string(),
                memory_total_mib: py_int(parts[3])?,
                memory_used_mib: py_int(parts[4])?,
                memory_free_mib: py_int(parts[5])?,
                utilization_pct: py_int(parts[6])?,
                compute_cap,
                ..GpuLive::default()
            })
        })();
        let Some(mut gpu) = row else {
            log::warning(format!(
                "nvidia-smi (live) malformed row skipped: {}",
                py_repr(line)
            ));
            continue;
        };
        if parts.len() >= LIVE_COLS_TELEMETRY {
            gpu.bus_id = parse_optional_str(parts[8]);
            gpu.temperature_c = parse_optional_int(parts[9]);
            gpu.fan_pct = parse_optional_int(parts[10]);
            gpu.power_w = parse_optional_float(parts[11]);
            gpu.power_limit_w = parse_optional_float(parts[12]);
            gpu.ecc_enabled = parse_ecc_mode(parts[13]);
            gpu.pstate = parse_optional_str(parts[14]);
            gpu.sm_clock_mhz = parse_optional_int(parts[15]);
        }
        if parts.len() >= LIVE_COLS_PCIE {
            gpu.pcie_gen_current = parse_optional_int(parts[16]);
            gpu.pcie_gen_max = parse_optional_int(parts[17]);
            gpu.pcie_width_current = parse_optional_int(parts[18]);
            gpu.pcie_width_max = parse_optional_int(parts[19]);
        }
        if parts.len() >= LIVE_COLS_FULL {
            gpu.sm_clock_max_mhz = parse_optional_int(parts[20]);
            gpu.mem_clock_mhz = parse_optional_int(parts[21]);
            gpu.mem_clock_max_mhz = parse_optional_int(parts[22]);
        }
        out.push(gpu);
    }
    out
}

// ---- throttle reasons ------------------------------------------------------------------

fn parse_active_flag(raw: &str) -> Option<bool> {
    let s = parse_optional_str(raw)?;
    match s.to_lowercase().as_str() {
        "active" => Some(true),
        "not active" => Some(false),
        _ => {
            log::debug(format!(
                "nvidia-smi unrecognised throttle flag skipped: {}",
                py_repr(raw)
            ));
            None
        }
    }
}

fn parse_hex_mask(raw: &str) -> Option<i64> {
    let s = parse_optional_str(raw)?;
    let v = py_int_hex(&s);
    if v.is_none() {
        log::debug(format!(
            "nvidia-smi non-hex throttle mask skipped: {}",
            py_repr(raw)
        ));
    }
    v
}

/// Parser for NVIDIA_SMI_THROTTLE_CMDS: `{index: ThrottleReasons}`. The named columns win;
/// where one is "[N/A]" the bitmask fills it in, and the mask alone gives the rest.
pub fn parse_throttle_reasons_csv(stdout: &str) -> HashMap<i64, ThrottleReasons> {
    let mut out = HashMap::new();
    for line in py_splitlines(stdout) {
        let parts = csv_parts(line.trim());
        if parts.len() != 5 {
            continue;
        }
        let Some(index) = py_int(parts[0]) else {
            log::debug(format!(
                "nvidia-smi throttle malformed row skipped: {}",
                py_repr(line)
            ));
            continue;
        };
        out.insert(
            index,
            throttle_reasons_from_row(parse_hex_mask(parts[1]), parts[2], parts[3], parts[4]),
        );
    }
    out
}

fn throttle_reasons_from_row(
    mask: Option<i64>,
    sw_thermal_raw: &str,
    hw_thermal_raw: &str,
    sw_power_cap_raw: &str,
) -> ThrottleReasons {
    let from_mask = |bit: i64| mask.map(|m| m & bit != 0);
    let named = |raw: &str, bit: i64| parse_active_flag(raw).or_else(|| from_mask(bit));
    ThrottleReasons {
        mask,
        sw_thermal: named(sw_thermal_raw, THROTTLE_BIT_SW_THERMAL),
        hw_thermal: named(hw_thermal_raw, THROTTLE_BIT_HW_THERMAL),
        sw_power_cap: named(sw_power_cap_raw, THROTTLE_BIT_SW_POWER_CAP),
        hw_slowdown: from_mask(THROTTLE_BIT_HW_SLOWDOWN),
        hw_power_brake: from_mask(THROTTLE_BIT_HW_POWER_BRAKE),
        idle: from_mask(THROTTLE_BIT_GPU_IDLE),
    }
}

// ---- topo -m ---------------------------------------------------------------------------

static TOPO_GPU_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^GPU(\d+)$").unwrap());
static ANSI_ESCAPE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\x1b\[[0-9;]*m").unwrap());

fn topo_gpu(cell: &str) -> Option<i64> {
    TOPO_GPU_RE
        .captures(cell)
        .and_then(|m| py_int(m.get(1)?.as_str()))
}

/// Cells of one `topo -m` line: tab-separated when there are tabs, else whitespace.
fn split_topo_line(line: &str) -> Vec<&str> {
    if line.contains('\t') {
        line.split('\t').map(str::trim).collect()
    } else {
        line.split_whitespace().collect()
    }
}

/// `nvidia-smi topo -m` as the GPU-to-GPU legend matrix: only `GPU<n>` columns and rows
/// are kept (NIC and affinity columns fall away); `None` when there is no GPU header or a
/// listed card has no row. The underline escapes nvidia-smi puts on the header are dropped.
pub fn parse_topology_matrix(stdout: &str) -> Option<GpuTopology> {
    let stdout = ANSI_ESCAPE.replace_all(stdout, "");
    let lines: Vec<&str> = py_splitlines(&stdout)
        .into_iter()
        .filter(|l| !l.trim().is_empty())
        .collect();
    let mut header: Option<(usize, Vec<&str>)> = None;
    for (i, line) in lines.iter().enumerate() {
        let mut cells = split_topo_line(line);
        if cells.first() == Some(&"") {
            cells.remove(0);
        }
        if cells.iter().any(|c| TOPO_GPU_RE.is_match(c)) {
            header = Some((i, cells));
            break;
        }
    }
    let (header_at, header_cells) = header?;

    // (column position, gpu index)
    let gpu_cols: Vec<(usize, i64)> = header_cells
        .iter()
        .enumerate()
        .filter_map(|(pos, cell)| topo_gpu(cell).map(|idx| (pos, idx)))
        .collect();
    let indices: Vec<i64> = gpu_cols.iter().map(|&(_, idx)| idx).collect();

    let mut rows: HashMap<i64, Vec<String>> = HashMap::new();
    for line in &lines[header_at + 1..] {
        let cells = split_topo_line(line);
        if cells.is_empty() {
            continue;
        }
        if line.trim().starts_with("Legend") {
            break;
        }
        let Some(row_idx) = topo_gpu(cells[0]) else {
            continue;
        };
        let values = &cells[1..];
        if gpu_cols.iter().any(|&(pos, _)| pos >= values.len()) {
            log::debug(format!(
                "nvidia-smi topo row too short, skipped: {}",
                py_repr(line)
            ));
            continue;
        }
        rows.insert(
            row_idx,
            gpu_cols
                .iter()
                .map(|&(pos, _)| values[pos].to_string())
                .collect(),
        );
    }

    if indices.iter().any(|idx| !rows.contains_key(idx)) {
        let mut covered: Vec<&i64> = rows.keys().collect();
        covered.sort();
        log::debug(format!(
            "nvidia-smi topo: header lists {indices:?}, rows cover {covered:?}"
        ));
        return None;
    }
    let mut matrix: Vec<Vec<String>> = indices.iter().map(|idx| rows[idx].clone()).collect();
    for (i, row) in matrix.iter_mut().enumerate() {
        // The self cell is padded " X " in the tab layout; normalise it.
        if row[i].trim() == "X" {
            row[i] = "X".to_string();
        }
    }
    Some(GpuTopology { indices, matrix })
}

/// Parser for NVIDIA_SMI_PCIE_CAPS_CMD: `{index: PcieCaps}`.
pub fn parse_pcie_caps_csv(stdout: &str) -> HashMap<i64, PcieCaps> {
    let mut out = HashMap::new();
    for line in py_splitlines(stdout) {
        let parts = csv_parts(line.trim());
        if parts.len() != 3 {
            continue;
        }
        let Some(index) = py_int(parts[0]) else {
            log::debug(format!(
                "nvidia-smi pcie caps malformed row skipped: {}",
                py_repr(line)
            ));
            continue;
        };
        out.insert(
            index,
            PcieCaps {
                gpu_max_gen: parse_optional_int(parts[1]),
                host_max_gen: parse_optional_int(parts[2]),
            },
        );
    }
    out
}

// ---- nvlink -s -------------------------------------------------------------------------

static NVLINK_GPU_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^GPU\s+(\d+)\s*:(.*)$").unwrap());
static NVLINK_LINK_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^Link\s+(\d+)\s*:\s*(.+?)\s*$").unwrap());
static NVLINK_SPEED_RE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?i)([0-9]+(?:\.[0-9]+)?)\s*GB/s").unwrap());

#[derive(Default)]
struct NvlinkParse {
    out: HashMap<i64, NvlinkStatus>,
    current: Option<i64>,
    active: i64,
    total: i64,
    speed: Option<f64>,
}

impl NvlinkParse {
    fn flush(&mut self) {
        let Some(current) = self.current else { return };
        if self.total == 0 {
            return;
        }
        let state = if self.active > 0 {
            NvlinkState::Active
        } else {
            NvlinkState::Inactive
        };
        self.out.insert(
            current,
            NvlinkStatus {
                state,
                active_links: self.active,
                total_links: self.total,
                link_speed_gbs: self.speed,
            },
        );
    }

    fn classify(&mut self, text: &str) {
        let Some(current) = self.current else { return };
        let low = text.to_lowercase();
        if low.contains("does not have or support") || low.contains("not supported") {
            self.out
                .insert(current, NvlinkStatus::bare(NvlinkState::Unsupported));
            return;
        }
        if low.contains("all links are inactive") {
            self.out
                .insert(current, NvlinkStatus::bare(NvlinkState::Inactive));
            return;
        }
        let Some(m) = NVLINK_LINK_RE.captures(text) else {
            return;
        };
        self.total += 1;
        let value = m.get(2).map_or("", |v| v.as_str());
        if value.to_lowercase().contains("inactive") {
            return;
        }
        self.active += 1;
        if let Some(sm) = NVLINK_SPEED_RE.captures(value) {
            self.speed = sm.get(1).and_then(|v| py_float(v.as_str()));
        }
    }
}

/// `nvidia-smi nvlink -s` as `{gpu_index: NvlinkStatus}`, the three states kept apart; a
/// header with nothing after it yields no entry ("not reported").
pub fn parse_nvlink_status(stdout: &str) -> HashMap<i64, NvlinkStatus> {
    let mut p = NvlinkParse::default();
    for raw in py_splitlines(stdout) {
        let line = raw.trim();
        if line.is_empty() {
            continue;
        }
        if let Some(gm) = NVLINK_GPU_RE.captures(line) {
            p.flush();
            p.current = gm.get(1).and_then(|v| py_int(v.as_str()));
            p.active = 0;
            p.total = 0;
            p.speed = None;
            // The verdict may trail the "(UUID: ...)" on the header line itself.
            let rest = gm.get(2).map_or("", |v| v.as_str());
            let tail = rest.rsplit_once(')').map_or("", |(_, t)| t);
            if !tail.trim().is_empty() {
                p.classify(tail.trim());
            }
            continue;
        }
        p.classify(line);
    }
    p.flush();
    p.out
}

// ---- -q -d TEMPERATURE -----------------------------------------------------------------

static TEMP_GPU_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^GPU\s+([0-9A-Fa-f]{4,8}:[0-9A-Fa-f]{2}:[0-9A-Fa-f]{2}\.[0-9A-Fa-f])\s*$").unwrap()
});
static TEMP_FIELD_RE: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"^(GPU Shutdown Temp|GPU Slowdown Temp|GPU Max Operating Temp)\s*:\s*(.+?)\s*$")
        .unwrap()
});
static CELSIUS_RE: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"^([0-9]+)\s*C\b").unwrap());

/// "100 C" -> 100; "N/A" -> None.
fn parse_celsius(raw: &str) -> Option<i64> {
    CELSIUS_RE
        .captures(raw.trim())
        .and_then(|m| m.get(1)?.as_str().parse().ok())
}

/// `nvidia-smi -q -d TEMPERATURE` as `{pci_bus_id: TempLimits}`.
pub fn parse_temperature_limits(stdout: &str) -> HashMap<String, TempLimits> {
    let mut out: HashMap<String, TempLimits> = HashMap::new();
    let mut current: Option<String> = None;
    for raw in py_splitlines(stdout) {
        let line = raw.trim();
        if let Some(gm) = TEMP_GPU_RE.captures(line) {
            let bus = gm[1].to_string();
            out.insert(bus.clone(), TempLimits::default());
            current = Some(bus);
            continue;
        }
        let Some(limits) = current.as_ref().and_then(|bus| out.get_mut(bus)) else {
            continue;
        };
        let Some(fm) = TEMP_FIELD_RE.captures(line) else {
            continue;
        };
        let value = parse_celsius(&fm[2]);
        match &fm[1] {
            "GPU Slowdown Temp" => limits.slowdown_c = value,
            "GPU Shutdown Temp" => limits.shutdown_c = value,
            _ => limits.max_operating_c = value,
        }
    }
    out
}

/// Parser for NVIDIA_SMI_APPS_CMD; a row whose memory is "[Not Supported]" is skipped.
pub fn parse_compute_apps_csv(stdout: &str) -> Vec<GpuComputeApp> {
    let mut out = Vec::new();
    for line in py_splitlines(stdout) {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let parts = csv_parts(line);
        if parts.len() != 4 {
            continue;
        }
        let (Some(pid), Some(memory_mib)) = (py_int(parts[0]), py_int(parts[3])) else {
            log::debug(format!(
                "nvidia-smi compute-apps non-numeric row skipped: {}",
                py_repr(line)
            ));
            continue;
        };
        out.push(GpuComputeApp {
            pid,
            gpu_uuid: parts[1].to_string(),
            process_name: parts[2].to_string(),
            memory_mib,
        });
    }
    out
}

/// Attaches nvlink (by index), thermal limits (by bus id) and PCIe caps (by index).
pub fn merge_static_facts(gpus: &mut [GpuLive], facts: &StaticGpuFacts) {
    for g in gpus {
        g.nvlink = facts.nvlink.get(&g.index).cloned();
        if let Some(limits) = g.bus_id.as_ref().and_then(|b| facts.temps.get(b)) {
            g.temp_slowdown_c = limits.slowdown_c;
            g.temp_shutdown_c = limits.shutdown_c;
            g.temp_max_operating_c = limits.max_operating_c;
        }
        if let Some(caps) = facts.pcie_caps.get(&g.index) {
            g.pcie_gen_gpu_max = caps.gpu_max_gen;
            g.pcie_gen_host_max = caps.host_max_gen;
        }
    }
}

/// The first non-empty line across the streams, trimmed, at most 200 characters.
/// nvidia-smi prints NVML errors on stdout, not stderr, so both are read.
pub fn first_line(streams: &[&[u8]]) -> String {
    for raw in streams {
        let text = String::from_utf8_lossy(raw);
        for line in py_splitlines(&text) {
            let line = line.trim();
            if !line.is_empty() {
                return line.chars().take(200).collect();
            }
        }
    }
    String::new()
}

#[cfg(test)]
mod tests;
