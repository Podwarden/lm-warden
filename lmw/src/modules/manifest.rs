//! The engine manifest (`engine.toml`): types, parsing and validation.
//!
//! The template language is deliberately tiny: literals, `{placeholders}` and `when` groups.
//! Escaped braces are `{{` and `}}`. Every error displays as `<field path>: <reason>`.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use regex::Regex;
use serde::{Deserialize, Serialize};

/// The only manifest format this lmw reads.
pub const FORMAT_VERSION: u32 = 1;

/// Settings the control plane fills from the model row. A manifest may reference them as
/// `{setting.<name>}` and in a [`GpuRule`] without declaring them; it may not declare them.
pub const RESERVED_SETTINGS: [&str; 4] = [
    "tensor_parallel_size",
    "data_parallel_size",
    "max_model_len",
    "gpu_memory_utilization",
];

/// Environment keys a caller supplies for every template launch (`context.base_env` on the
/// plan route): the model cache, the HF token, `HOME` and `PATH`. Values come from the
/// control plane, the same ones the built-in engines get.
pub const BASE_ENV_KEYS: [&str; 5] = [
    "HF_HUB_CACHE",
    "HUGGING_FACE_HUB_TOKEN",
    "HF_TOKEN",
    "HOME",
    "PATH",
];

/// Environment keys lmw sets on every template launch, after the manifest's `[launch.env]`:
/// the GPU isolation pair and [`BASE_ENV_KEYS`]. A manifest may not name one.
pub const LOCKED_ENV_KEYS: [&str; 7] = [
    "CUDA_VISIBLE_DEVICES",
    "CUDA_DEVICE_ORDER",
    "HF_HUB_CACHE",
    "HUGGING_FACE_HUB_TOKEN",
    "HF_TOKEN",
    "HOME",
    "PATH",
];

const LAUNCH_BEHAVIOURS: [&str; 3] = ["vllm_launch", "llamacpp_launch", "mlx_launch"];
const PLAIN_BEHAVIOURS: [&str; 6] = [
    "kv_store_connector",
    "slot_cache",
    "image_channels",
    "vllm_diagnose",
    "llamacpp_diagnose",
    "mlx_diagnose",
];
const DIALECT_BEHAVIOURS: [&str; 2] = ["reasoning_budget", "session_replay"];
const METRICS_DIALECTS: [&str; 3] = ["vllm_prometheus", "llamacpp_prometheus", "none"];

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ManifestError {
    pub path: String,
    pub reason: String,
}

impl ManifestError {
    fn new(path: impl Into<String>, reason: impl Into<String>) -> Self {
        Self {
            path: path.into(),
            reason: reason.into(),
        }
    }
}

impl fmt::Display for ManifestError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.path, self.reason)
    }
}

impl std::error::Error for ManifestError {}

#[derive(Debug, Clone, PartialEq)]
pub struct Manifest {
    pub module: ModuleInfo,
    /// `module.version`, parsed as SemVer 2.0.
    pub version: semver::Version,
    pub compat: Compat,
    pub capabilities: Capabilities,
    pub settings: Vec<SettingSpec>,
    pub launch: Launch,
    pub gpu_rule: Option<GpuRule>,
    pub readiness: Readiness,
    pub metrics: Metrics,
    pub behaviours: Vec<String>,
    /// What the module signature covers, when the manifest says so.
    pub payload: Option<Payload>,
}

/// What a module signature covers: a folder's tree digest, or an image's digest.
#[derive(Debug, Clone, PartialEq)]
pub enum Payload {
    Folder { tree_digest: String },
    Image { image_digest: String },
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModuleInfo {
    pub id: String,
    pub display_name: String,
    pub version: String,
    #[serde(default)]
    pub upstream_version: Option<String>,
    #[serde(default)]
    pub upstream_source: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Accelerator {
    Nvidia,
    Cpu,
    Apple,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Deserialize)]
pub enum Arch {
    #[serde(rename = "x86_64")]
    X86_64,
    #[serde(rename = "aarch64")]
    Aarch64,
}

/// One accelerator and CPU architecture the module runs on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Target {
    pub accelerator: Accelerator,
    pub arch: Arch,
}

impl Accelerator {
    pub fn as_str(self) -> &'static str {
        match self {
            Accelerator::Nvidia => "nvidia",
            Accelerator::Cpu => "cpu",
            Accelerator::Apple => "apple",
        }
    }
}

impl Arch {
    pub fn as_str(self) -> &'static str {
        match self {
            Arch::X86_64 => "x86_64",
            Arch::Aarch64 => "aarch64",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Compat {
    /// `[[compat.targets]]`: the module runs where ANY target matches the host.
    #[serde(default)]
    pub targets: Vec<Target>,
    #[serde(default)]
    pub min_compute_capability: Option<String>,
    /// CalVer tags compared with `VW_BUILD_VERSION`; a `dev` build accepts any range.
    #[serde(default)]
    pub lmw_min: Option<String>,
    #[serde(default)]
    pub lmw_max: Option<String>,
}

impl Compat {
    /// `min_compute_capability` as `(major, minor)`; `None` when absent (or, before
    /// validation, malformed).
    pub fn min_cc(&self) -> Option<(u32, u32)> {
        self.min_compute_capability.as_deref().and_then(parse_cc)
    }
}

/// `"8.0"` as `(8, 0)`: digits, one dot, digits.
pub fn parse_cc(s: &str) -> Option<(u32, u32)> {
    let (major, minor) = s.split_once('.')?;
    let num = |p: &str| {
        (!p.is_empty() && p.len() <= 3 && p.bytes().all(|b| b.is_ascii_digit()))
            .then(|| p.parse::<u32>().ok())
            .flatten()
    };
    Some((num(major)?, num(minor)?))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CachedTokensReporting {
    Usage,
    None,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Telemetry {
    EnginePrometheus,
    ProxyObserved,
}

/// The request shape of the engine's `POST /tokenize` (app/proxy/engine_tokenize.py). Absent:
/// the engine has no usable route, and token counts fall back to an estimate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum TokenizeDialect {
    Vllm,
    Llamacpp,
}

/// Mirrors the Python `BackendCapabilities` (app/runtime/backends/__init__.py) field for
/// field. The frozensets are arrays of strings; `env_prefixes` is an array too.
#[derive(Debug, Clone, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Capabilities {
    pub name: String,
    pub display_name: String,
    pub supports_tensor_parallel: bool,
    pub supports_pipeline_parallel: bool,
    #[serde(default)]
    pub max_gpus: Option<u32>,
    pub openai_paths: Vec<String>,
    pub health_path: String,
    #[serde(default)]
    pub metrics_path: Option<String>,
    pub supports_request_priority: bool,
    pub supports_lora: bool,
    pub supports_vision: bool,
    pub needs_local_model_path: bool,
    pub supports_version_pin: bool,
    pub env_prefixes: Vec<String>,
    pub env_exact: Vec<String>,
    #[serde(default)]
    pub vram_cap_fraction: Option<f64>,
    #[serde(default)]
    pub supports_data_parallel: bool,
    #[serde(default = "default_cached_tokens")]
    pub cached_tokens_reporting: CachedTokensReporting,
    #[serde(default)]
    pub kv_block_size_in_metrics: bool,
    #[serde(default)]
    pub honours_cache_salt: bool,
    #[serde(default = "default_true")]
    pub health_means_ready: bool,
    #[serde(default = "default_telemetry")]
    pub telemetry: Telemetry,
    #[serde(default)]
    pub tokenize_dialect: Option<TokenizeDialect>,
}

fn default_true() -> bool {
    true
}
fn default_cached_tokens() -> CachedTokensReporting {
    CachedTokensReporting::Usage
}
fn default_telemetry() -> Telemetry {
    Telemetry::EnginePrometheus
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum SettingKind {
    Int,
    Float,
    Bool,
    String,
    Enum,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SettingSpec {
    pub name: String,
    pub kind: SettingKind,
    #[serde(default)]
    pub default: Option<toml::Value>,
    #[serde(default)]
    pub min: Option<f64>,
    #[serde(default)]
    pub max: Option<f64>,
    #[serde(default)]
    pub choices: Option<Vec<String>>,
    #[serde(default)]
    pub help: String,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Launch {
    Template(Template),
    Behaviour(String),
}

/// A template launch: exactly one of `program` (folder form: a path inside the module dir,
/// run by the subprocess driver) and `image` (image form: run by the Docker driver, whose
/// first argv item is the command inside the image).
#[derive(Debug, Clone, PartialEq)]
pub struct Template {
    pub program: Option<String>,
    pub image: Option<String>,
    pub argv: Vec<ArgItem>,
    pub env: BTreeMap<String, String>,
}

/// One argv item. A `Lit` may contain placeholders.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(from = "ArgItemRaw")]
pub enum ArgItem {
    Lit(String),
    Group { when: When, items: Vec<String> },
}

#[derive(Deserialize)]
#[serde(untagged)]
enum ArgItemRaw {
    Lit(String),
    Group(GroupRaw),
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct GroupRaw {
    when: When,
    items: Vec<String>,
}

impl From<ArgItemRaw> for ArgItem {
    fn from(raw: ArgItemRaw) -> Self {
        match raw {
            ArgItemRaw::Lit(s) => ArgItem::Lit(s),
            ArgItemRaw::Group(g) => ArgItem::Group {
                when: g.when,
                items: g.items,
            },
        }
    }
}

/// When a group applies: its setting is set, or equals a value.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(from = "WhenRaw")]
pub enum When {
    Set(String),
    Equals(String, toml::Value),
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct WhenRaw {
    setting: String,
    #[serde(default)]
    equals: Option<toml::Value>,
}

impl From<WhenRaw> for When {
    fn from(raw: WhenRaw) -> Self {
        match raw.equals {
            Some(v) => When::Equals(raw.setting, v),
            None => When::Set(raw.setting),
        }
    }
}

/// The named settings multiply to the GPU count.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GpuRule {
    pub product: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Readiness {
    /// Load-progress log patterns (named captures: phase, percent, bytes).
    #[serde(default)]
    pub progress: Vec<ProgressPattern>,
    #[serde(default)]
    pub errors: Vec<ErrorPattern>,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProgressPattern {
    pub pattern: String,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ErrorPattern {
    pub pattern: String,
    pub message_key: String,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Metrics {
    pub dialect: String,
}

impl Default for Metrics {
    fn default() -> Self {
        Self {
            dialect: "none".to_string(),
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct LaunchRaw {
    program: Option<String>,
    image: Option<String>,
    argv: Option<Vec<ArgItem>>,
    #[serde(default)]
    env: BTreeMap<String, String>,
    behaviour: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PayloadRaw {
    kind: String,
    tree_digest: Option<String>,
    image_digest: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawManifest {
    format_version: u32,
    module: ModuleInfo,
    compat: Compat,
    capabilities: Capabilities,
    #[serde(default)]
    settings: Vec<SettingSpec>,
    launch: LaunchRaw,
    #[serde(default)]
    gpu_rule: Option<GpuRule>,
    #[serde(default)]
    readiness: Readiness,
    #[serde(default)]
    metrics: Metrics,
    #[serde(default)]
    behaviours: Vec<String>,
    payload: Option<PayloadRaw>,
}

/// `sha256:` followed by exactly 64 lowercase hex characters, checked byte by byte.
fn is_digest(s: &str) -> bool {
    match s.strip_prefix("sha256:") {
        Some(h) => h.len() == 64 && h.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')),
        None => false,
    }
}

fn payload_digest(
    path: &str,
    other: &str,
    own: Option<String>,
    foreign: &Option<String>,
) -> Result<String, ManifestError> {
    if foreign.is_some() {
        return err(
            format!("payload.{other}"),
            "does not belong to this payload kind",
        );
    }
    let Some(d) = own else {
        return err(path, "missing");
    };
    if !is_digest(&d) {
        return err(
            path,
            "must be 'sha256:' followed by 64 lowercase hex characters",
        );
    }
    Ok(d)
}

fn parse_payload(p: PayloadRaw) -> Result<Payload, ManifestError> {
    match p.kind.as_str() {
        "folder" => Ok(Payload::Folder {
            tree_digest: payload_digest(
                "payload.tree_digest",
                "image_digest",
                p.tree_digest,
                &p.image_digest,
            )?,
        }),
        "image" => Ok(Payload::Image {
            image_digest: payload_digest(
                "payload.image_digest",
                "tree_digest",
                p.image_digest,
                &p.tree_digest,
            )?,
        }),
        "pack" => err("payload.kind", "'pack' arrives in step 5"),
        other => err(
            "payload.kind",
            format!("unknown kind '{other}' (folder or image)"),
        ),
    }
}

fn validate_payload(p: &Payload, launch: &Launch) -> Result<(), ManifestError> {
    match (p, launch) {
        (Payload::Folder { .. }, Launch::Behaviour(_)) => Ok(()),
        (Payload::Folder { .. }, Launch::Template(t)) if t.program.is_some() => Ok(()),
        (Payload::Folder { .. }, Launch::Template(_)) => err(
            "payload.kind",
            "'folder' needs launch.program (folder form) or a launch behaviour",
        ),
        (Payload::Image { image_digest }, Launch::Template(t)) => match t.image.as_deref() {
            Some(img) if img.ends_with(&format!("@{image_digest}")) => Ok(()),
            Some(_) => err(
                "launch.image",
                format!("must end in @{image_digest} (payload.image_digest)"),
            ),
            None => err("launch.image", "required when payload.kind is 'image'"),
        },
        (Payload::Image { .. }, Launch::Behaviour(_)) => err(
            "launch.image",
            "required when payload.kind is 'image'; a behaviour launch has none",
        ),
    }
}

/// Parses and validates an `engine.toml`.
pub fn parse(text: &str) -> Result<Manifest, ManifestError> {
    let raw: RawManifest =
        toml::from_str(text).map_err(|e| ManifestError::new("manifest", e.message().trim()))?;
    if raw.format_version != FORMAT_VERSION {
        return Err(ManifestError::new(
            "format_version",
            format!(
                "unsupported version {} (this lmw reads {FORMAT_VERSION})",
                raw.format_version
            ),
        ));
    }
    let l = raw.launch;
    let launch = match l.behaviour {
        Some(b) => {
            if l.program.is_some() || l.image.is_some() || l.argv.is_some() || !l.env.is_empty() {
                return Err(ManifestError::new(
                    "launch",
                    "give either a template or a behaviour, not both",
                ));
            }
            Launch::Behaviour(b)
        }
        None => {
            match (&l.program, &l.image) {
                (Some(_), Some(_)) => {
                    return Err(ManifestError::new(
                        "launch",
                        "give launch.program (folder form) or launch.image (image form), not both",
                    ))
                }
                (None, None) => {
                    return Err(ManifestError::new(
                        "launch",
                        "give a template (program or image, and argv) or a behaviour",
                    ))
                }
                _ => {}
            }
            Launch::Template(Template {
                program: l.program,
                image: l.image,
                argv: l
                    .argv
                    .ok_or_else(|| ManifestError::new("launch.argv", "missing"))?,
                env: l.env,
            })
        }
    };
    let version = parse_version(&raw.module.version)
        .map_err(|why| ManifestError::new("module.version", why))?;
    let payload = raw.payload.map(parse_payload).transpose()?;
    let m = Manifest {
        module: raw.module,
        version,
        compat: raw.compat,
        capabilities: raw.capabilities,
        settings: raw.settings,
        launch,
        gpu_rule: raw.gpu_rule,
        readiness: raw.readiness,
        metrics: raw.metrics,
        behaviours: raw.behaviours,
        payload,
    };
    validate(&m)?;
    if let Some(p) = &m.payload {
        validate_payload(p, &m.launch)?;
    }
    Ok(m)
}

fn err<T>(path: impl Into<String>, reason: impl Into<String>) -> Result<T, ManifestError> {
    Err(ManifestError::new(path, reason))
}

fn validate(m: &Manifest) -> Result<(), ManifestError> {
    validate_identity(m)?;
    validate_capabilities(&m.capabilities)?;
    for (i, b) in m.behaviours.iter().enumerate() {
        check_behaviour(&format!("behaviours[{i}]"), b, false)?;
    }
    let declared = validate_settings(&m.settings)?;
    match &m.launch {
        Launch::Behaviour(b) => check_behaviour("launch.behaviour", b, true)?,
        Launch::Template(t) => validate_template(t, &declared, &m.settings)?,
    }
    if let Some(rule) = &m.gpu_rule {
        if rule.product.is_empty() {
            return err("gpu_rule.product", "must not be empty");
        }
        for (i, name) in rule.product.iter().enumerate() {
            if !declared.contains(name.as_str()) {
                return err(
                    format!("gpu_rule.product[{i}]"),
                    format!("unknown setting '{name}'"),
                );
            }
        }
    }
    for (i, p) in m.readiness.progress.iter().enumerate() {
        check_regex(&format!("readiness.progress[{i}].pattern"), &p.pattern)?;
    }
    for (i, e) in m.readiness.errors.iter().enumerate() {
        check_regex(&format!("readiness.errors[{i}].pattern"), &e.pattern)?;
        if e.message_key.is_empty() {
            return err(
                format!("readiness.errors[{i}].message_key"),
                "must not be empty",
            );
        }
    }
    if !METRICS_DIALECTS.contains(&m.metrics.dialect.as_str()) {
        return err(
            "metrics.dialect",
            format!("unknown dialect '{}': needs a newer lmw", m.metrics.dialect),
        );
    }
    if let Launch::Template(_) = &m.launch {
        validate_template_only(m)?;
    }
    // The capability and the dialect say the same thing: where metrics come from.
    let want = if m.metrics.dialect == "none" {
        Telemetry::ProxyObserved
    } else {
        Telemetry::EnginePrometheus
    };
    if m.capabilities.telemetry != want {
        let want = match want {
            Telemetry::ProxyObserved => "proxy_observed",
            Telemetry::EnginePrometheus => "engine_prometheus",
        };
        return err(
            "capabilities.telemetry",
            format!(
                "must be {want} when metrics.dialect is {}",
                m.metrics.dialect
            ),
        );
    }
    Ok(())
}

/// What a template launch cannot use yet: the code that would act on these fields runs only
/// for behaviour launches, so a template manifest naming them is refused rather than ignored.
fn validate_template_only(m: &Manifest) -> Result<(), ManifestError> {
    const NOT_YET: &str = "not supported on a template launch yet";
    if !m.behaviours.is_empty() {
        return err("behaviours[0]", NOT_YET);
    }
    if m.metrics.dialect != "none" {
        return err(
            "metrics.dialect",
            "a template launch supports only 'none' yet",
        );
    }
    if !m.readiness.progress.is_empty() {
        return err("readiness.progress[0]", NOT_YET);
    }
    if !m.readiness.errors.is_empty() {
        return err("readiness.errors[0]", NOT_YET);
    }
    Ok(())
}

/// Whether `id` is a valid module id: `^[a-z][a-z0-9]*(-[a-z0-9]+)*$`, 2 to 32 characters.
pub fn valid_id(id: &str) -> bool {
    let id_re = Regex::new(r"^[a-z][a-z0-9]*(-[a-z0-9]+)*$").expect("static regex");
    (2..=32).contains(&id.len()) && id_re.is_match(id)
}

/// A module version as manifests spell it: SemVer without build metadata, in lowercase
/// letters, digits, `.` and `-` only. The revocation list names versions by the same rule.
pub fn parse_version(s: &str) -> Result<semver::Version, String> {
    let v = semver::Version::parse(s).map_err(|_| format!("not a SemVer version: '{s}'"))?;
    if s.contains('+') {
        return Err(format!("build metadata ('+') is not allowed: '{s}'"));
    }
    if !s
        .bytes()
        .all(|b| matches!(b, b'a'..=b'z' | b'0'..=b'9' | b'.' | b'-'))
    {
        return Err(format!(
            "only lowercase letters, digits, '.' and '-' are allowed: '{s}'"
        ));
    }
    Ok(v)
}

fn validate_identity(m: &Manifest) -> Result<(), ManifestError> {
    if !valid_id(&m.module.id) {
        return err(
            "module.id",
            format!(
                "'{}' must match ^[a-z][a-z0-9]*(-[a-z0-9]+)*$ and be 2 to 32 characters",
                m.module.id.escape_debug()
            ),
        );
    }
    if m.module.display_name.trim().is_empty() {
        return err("module.display_name", "must not be empty");
    }
    if m.module.version.trim().is_empty() {
        return err("module.version", "must not be empty");
    }
    // Ids and versions become mount paths `<id>-<version>`.
    if m.module.id.len() + 1 + m.module.version.len() > 64 {
        return err(
            "module.version",
            format!(
                "'{}-{}' is longer than 64 characters",
                m.module.id, m.module.version
            ),
        );
    }
    if m.capabilities.name != m.module.id {
        return err("capabilities.name", "must equal module.id");
    }
    if m.compat.targets.is_empty() {
        return err("compat.targets", "at least one target is required");
    }
    for (i, t) in m.compat.targets.iter().enumerate() {
        if m.compat.targets[..i].contains(t) {
            return err(
                format!("compat.targets[{i}]"),
                format!(
                    "duplicate target {}/{}",
                    t.accelerator.as_str(),
                    t.arch.as_str()
                ),
            );
        }
    }
    if let Some(cc) = &m.compat.min_compute_capability {
        if parse_cc(cc).is_none() {
            return err(
                "compat.min_compute_capability",
                format!("'{}' must look like 8.0", cc.escape_debug()),
            );
        }
        if !m
            .compat
            .targets
            .iter()
            .any(|t| t.accelerator == Accelerator::Nvidia)
        {
            return err(
                "compat.min_compute_capability",
                "applies to nvidia targets only",
            );
        }
    }
    for (path, v) in [
        ("lmw_min", &m.compat.lmw_min),
        ("lmw_max", &m.compat.lmw_max),
    ] {
        if v.as_deref().is_some_and(|s| s.trim().is_empty()) {
            return err(format!("compat.{path}"), "must not be empty");
        }
    }
    Ok(())
}

fn validate_capabilities(c: &Capabilities) -> Result<(), ManifestError> {
    if c.display_name.trim().is_empty() {
        return err("capabilities.display_name", "must not be empty");
    }
    for (i, p) in c.openai_paths.iter().enumerate() {
        if !p.starts_with('/') {
            return err(
                format!("capabilities.openai_paths[{i}]"),
                "must start with '/'",
            );
        }
    }
    if !c.health_path.starts_with('/') {
        return err("capabilities.health_path", "must start with '/'");
    }
    if c.metrics_path
        .as_deref()
        .is_some_and(|p| !p.starts_with('/'))
    {
        return err("capabilities.metrics_path", "must start with '/'");
    }
    if c.max_gpus == Some(0) {
        return err("capabilities.max_gpus", "must be at least 1");
    }
    if c.vram_cap_fraction.is_some_and(|f| !(f > 0.0 && f <= 1.0)) {
        return err("capabilities.vram_cap_fraction", "must be in (0, 1]");
    }
    Ok(())
}

fn check_regex(path: &str, pattern: &str) -> Result<(), ManifestError> {
    match Regex::new(pattern) {
        Ok(_) => Ok(()),
        Err(e) => err(path, format!("invalid regular expression: {e}")),
    }
}

fn check_behaviour(path: &str, name: &str, launch_only: bool) -> Result<(), ManifestError> {
    let known = if launch_only {
        LAUNCH_BEHAVIOURS.contains(&name)
    } else {
        LAUNCH_BEHAVIOURS.contains(&name)
            || PLAIN_BEHAVIOURS.contains(&name)
            || match name.split_once(':') {
                Some((head, arg)) if DIALECT_BEHAVIOURS.contains(&head) => {
                    ["vllm", "llamacpp", "mlx"].contains(&arg)
                        && (head == "session_replay" || arg != "mlx")
                }
                Some(("model_id_flag", flag)) => Regex::new(r"^-{1,2}[a-z][a-z0-9-]*$")
                    .expect("static regex")
                    .is_match(flag),
                _ => false,
            }
    };
    if known {
        Ok(())
    } else {
        err(
            path,
            format!("unknown behaviour '{name}': needs a newer lmw"),
        )
    }
}

/// Whether `v` is a legal value for a setting of this kind and limits.
fn check_value(
    kind: SettingKind,
    min: Option<f64>,
    max: Option<f64>,
    choices: Option<&[String]>,
    v: &toml::Value,
) -> Result<(), String> {
    let num = match (kind, v) {
        (SettingKind::Int, toml::Value::Integer(i)) => Some(*i as f64),
        (SettingKind::Float, toml::Value::Float(f)) => Some(*f),
        (SettingKind::Float, toml::Value::Integer(i)) => Some(*i as f64),
        (SettingKind::Bool, toml::Value::Boolean(_)) => None,
        (SettingKind::String, toml::Value::String(s)) => {
            return super::settings::check_string(s);
        }
        (SettingKind::Enum, toml::Value::String(c)) => {
            if choices.is_some_and(|cs| cs.contains(c)) {
                return Ok(());
            }
            return Err(format!("'{c}' is not one of the choices"));
        }
        _ => return Err(format!("{} does not fit kind {kind:?}", v.type_str())),
    };
    if let Some(n) = num {
        if min.is_some_and(|lo| n < lo) || max.is_some_and(|hi| n > hi) {
            return Err(format!("{n} is outside min/max"));
        }
    }
    Ok(())
}

/// Checks the settings and returns the names a template may reference: the declared ones plus
/// the reserved ones.
fn validate_settings(settings: &[SettingSpec]) -> Result<BTreeSet<String>, ManifestError> {
    let name_re = Regex::new(r"^[a-z][a-z0-9_]*$").expect("static regex");
    let mut names: BTreeSet<String> = RESERVED_SETTINGS.iter().map(|s| s.to_string()).collect();
    for (i, s) in settings.iter().enumerate() {
        let at = |f: &str| format!("settings[{i}].{f}");
        if !name_re.is_match(&s.name) {
            return err(
                at("name"),
                format!("'{}' must match ^[a-z][a-z0-9_]*$", s.name),
            );
        }
        if RESERVED_SETTINGS.contains(&s.name.as_str()) {
            return err(at("name"), format!("reserved setting '{}'", s.name));
        }
        if !names.insert(s.name.clone()) {
            return err(at("name"), format!("duplicate setting '{}'", s.name));
        }
        let numeric = matches!(s.kind, SettingKind::Int | SettingKind::Float);
        if !numeric && (s.min.is_some() || s.max.is_some()) {
            return err(
                at("min"),
                "min and max apply to int and float settings only",
            );
        }
        if let (Some(lo), Some(hi)) = (s.min, s.max) {
            if lo > hi {
                return err(at("min"), "must not exceed max");
            }
        }
        match (s.kind, &s.choices) {
            (SettingKind::Enum, Some(c)) if !c.is_empty() => {}
            (SettingKind::Enum, _) => return err(at("choices"), "an enum setting needs choices"),
            (_, Some(_)) => return err(at("choices"), "choices apply to enum settings only"),
            _ => {}
        }
        if let Some(d) = &s.default {
            if let Err(why) = check_value(s.kind, s.min, s.max, s.choices.as_deref(), d) {
                return err(at("default"), why);
            }
        }
    }
    Ok(names)
}

fn validate_template(
    t: &Template,
    declared: &BTreeSet<String>,
    specs: &[SettingSpec],
) -> Result<(), ManifestError> {
    if let Some(program) = &t.program {
        if program.trim().is_empty() {
            return err("launch.program", "must not be empty");
        }
        // Inside the module dir: relative, and no `..` anywhere (the registry also checks,
        // on disk, that the resolved file stays inside).
        let inside = std::path::Path::new(program).components().all(|c| {
            matches!(
                c,
                std::path::Component::Normal(_) | std::path::Component::CurDir
            )
        });
        if !inside {
            return err(
                "launch.program",
                "must be a relative path inside the module dir",
            );
        }
    }
    if t.image.as_deref().is_some_and(|i| i.trim().is_empty()) {
        return err("launch.image", "must not be empty");
    }
    if t.argv.is_empty() {
        return err("launch.argv", "must not be empty");
    }
    let ph = Regex::new(
        r"^(port|host|model_path|model_id|served_name|gpu_count|setting\.[a-z][a-z0-9_]*)$",
    )
    .expect("static regex");
    for (i, item) in t.argv.iter().enumerate() {
        let at = format!("launch.argv[{i}]");
        match item {
            ArgItem::Lit(s) => check_placeholders(&at, s, &ph, declared)?,
            ArgItem::Group { when, items } => {
                let setting = match when {
                    When::Set(s) | When::Equals(s, _) => s,
                };
                if !declared.contains(setting.as_str()) {
                    return err(format!("{at}.when"), format!("unknown setting '{setting}'"));
                }
                if let When::Equals(_, v) = when {
                    let checked = match specs.iter().find(|x| &x.name == setting) {
                        Some(x) => check_value(x.kind, x.min, x.max, x.choices.as_deref(), v),
                        None => {
                            let kind = if setting == "gpu_memory_utilization" {
                                SettingKind::Float
                            } else {
                                SettingKind::Int
                            };
                            check_value(kind, None, None, None, v)
                        }
                    };
                    if let Err(why) = checked {
                        return err(format!("{at}.when.equals"), why);
                    }
                }
                if items.is_empty() {
                    return err(format!("{at}.items"), "must not be empty");
                }
                for (j, s) in items.iter().enumerate() {
                    check_placeholders(&format!("{at}.items[{j}]"), s, &ph, declared)?;
                }
            }
        }
    }
    for (k, v) in &t.env {
        if LOCKED_ENV_KEYS.contains(&k.as_str()) {
            return err(format!("launch.env.{k}"), "reserved, set by lmw");
        }
        check_placeholders(&format!("launch.env.{k}"), v, &ph, declared)?;
    }
    Ok(())
}

/// Walks one string. `{{` and `}}` are literal braces; every other `{...}` must be a known
/// placeholder, and a `{setting.x}` must name a declared or reserved setting.
fn check_placeholders(
    path: &str,
    s: &str,
    ph: &Regex,
    declared: &BTreeSet<String>,
) -> Result<(), ManifestError> {
    let mut rest = s;
    while let Some(pos) = rest.find(['{', '}']) {
        let tail = &rest[pos..];
        if tail.starts_with("{{") || tail.starts_with("}}") {
            rest = &tail[2..];
        } else if tail.starts_with('}') {
            return err(path, "unmatched '}' (write '}}' for a literal brace)");
        } else {
            let Some(end) = tail.find('}') else {
                return err(path, "unterminated '{' (write '{{' for a literal brace)");
            };
            let inner = &tail[1..end];
            if !ph.is_match(inner) {
                return err(path, format!("unknown placeholder '{{{inner}}}'"));
            }
            if let Some(name) = inner.strip_prefix("setting.") {
                if !declared.contains(name) {
                    return err(path, format!("unknown setting '{name}'"));
                }
            }
            rest = &tail[end + 1..];
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const STRATA: &str = include_str!("../../tests/fixtures/modules/strata-like/engine.toml");
    const BEHAVIOUR: &str = include_str!("../../tests/fixtures/modules/behaviour_only/engine.toml");

    fn err(text: &str) -> String {
        parse(text)
            .expect_err("manifest should be refused")
            .to_string()
    }

    #[test]
    fn parses_template_fixture() {
        let m = parse(STRATA).unwrap();
        assert_eq!(m.module.id, "strata-like");
        match &m.launch {
            Launch::Template(t) => {
                assert_eq!(t.argv.len(), 6);
                assert_eq!(t.program.as_deref(), Some("bin/strata-server"));
                assert_eq!(t.image, None);
                assert_eq!(t.env["STRATA_LOG"], "info");
                assert!(matches!(
                    &t.argv[4],
                    ArgItem::Group { when: When::Set(s), items } if s == "batch_groups" && items.len() == 2
                ));
                assert!(matches!(
                    &t.argv[5],
                    ArgItem::Group { when: When::Equals(s, v), .. }
                        if s == "kv_dtype" && v.as_str() == Some("fp8")
                ));
            }
            other => panic!("expected template, got {other:?}"),
        }
        assert_eq!(m.settings[0].kind, SettingKind::Int);
        assert_eq!(m.gpu_rule.unwrap().product.len(), 2);
    }

    #[test]
    fn parses_behaviour_fixture() {
        let m = parse(BEHAVIOUR).unwrap();
        assert_eq!(m.launch, Launch::Behaviour("vllm_launch".to_string()));
    }

    #[test]
    fn manifest_refuses_non_semver_version() {
        let text = BEHAVIOUR.replace("version = \"0.1.0\"", "version = \"0.1\"");
        assert_eq!(err(&text), "module.version: not a SemVer version: '0.1'");
        let text = BEHAVIOUR.replace(
            "version = \"0.1.0\"",
            "version = \"0.6.0-nightly.20261207\"",
        );
        assert_eq!(
            parse(&text).unwrap().version.pre.as_str(),
            "nightly.20261207"
        );
    }

    #[test]
    fn manifest_refuses_build_metadata() {
        let text = BEHAVIOUR.replace("version = \"0.1.0\"", "version = \"1.0.0+abc\"");
        assert_eq!(
            err(&text),
            "module.version: build metadata ('+') is not allowed: '1.0.0+abc'"
        );
    }

    #[test]
    fn manifest_refuses_uppercase_version() {
        let text = BEHAVIOUR.replace("version = \"0.1.0\"", "version = \"1.0.0-RC1\"");
        assert_eq!(
            err(&text),
            "module.version: only lowercase letters, digits, '.' and '-' are allowed: '1.0.0-RC1'"
        );
    }

    #[test]
    fn refuses_underscore_id() {
        let text = BEHAVIOUR
            .replace("id = \"vllm-like\"", "id = \"vllm_like\"")
            .replace("name = \"vllm-like\"", "name = \"vllm_like\"");
        assert!(err(&text).starts_with("module.id:"), "{}", err(&text));
        for bad in ["-ab", "ab-", "a--b"] {
            let t = BEHAVIOUR.replace("id = \"vllm-like\"", &format!("id = \"{bad}\""));
            assert!(err(&t).starts_with("module.id:"), "{bad}");
        }
    }

    #[test]
    fn refuses_empty_targets() {
        let t = BEHAVIOUR.replace(
            "[compat]\n[[compat.targets]]\naccelerator = \"nvidia\"\narch = \"x86_64\"\n",
            "[compat]\n",
        );
        assert_ne!(t, BEHAVIOUR);
        assert_eq!(err(&t), "compat.targets: at least one target is required");
    }

    #[test]
    fn refuses_duplicate_target() {
        let one = "[[compat.targets]]\naccelerator = \"nvidia\"\narch = \"x86_64\"\n";
        let t = BEHAVIOUR.replace(one, &format!("{one}{one}"));
        assert_eq!(err(&t), "compat.targets[1]: duplicate target nvidia/x86_64");
    }

    #[test]
    fn accepts_hyphen_id() {
        let text = BEHAVIOUR
            .replace("id = \"vllm-like\"", "id = \"ik-llamacpp\"")
            .replace("name = \"vllm-like\"", "name = \"ik-llamacpp\"");
        assert_eq!(parse(&text).unwrap().module.id, "ik-llamacpp");
    }

    #[test]
    fn refuses_mount_name_over_64() {
        // id "vllm-like" (9) + "-" + version must be at most 64.
        let ok = format!("1.0.0-{}", "a".repeat(64 - 10 - 6));
        let text = BEHAVIOUR.replace("version = \"0.1.0\"", &format!("version = \"{ok}\""));
        parse(&text).unwrap();
        let text = BEHAVIOUR.replace("version = \"0.1.0\"", &format!("version = \"{ok}a\""));
        assert_eq!(
            err(&text),
            format!("module.version: 'vllm-like-{ok}a' is longer than 64 characters")
        );
    }

    #[test]
    fn refuses_unknown_key() {
        let text = STRATA.replace("[metrics]", "[metrics]\nbogus = 1");
        assert!(err(&text).contains("unknown field"), "{}", err(&text));
    }

    #[test]
    fn refuses_pack_only_fields_until_step_5() {
        for (table, field) in [
            ("[module]", "signature = \"x\""),
            ("[module]", "verity_root_hash = \"x\""),
            ("[compat]", "driver_min = \"550\""),
        ] {
            let text = STRATA.replacen(table, &format!("{table}\n{field}"), 1);
            assert!(
                err(&text).contains("unknown field"),
                "{field}: {}",
                err(&text)
            );
        }
    }

    const DIGEST: &str = "sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

    fn with_payload(base: &str, body: &str) -> String {
        format!("{base}\n[payload]\n{body}\n")
    }

    fn image_manifest(image: &str) -> String {
        STRATA.replace(
            "program = \"bin/strata-server\"",
            &format!("image = \"{image}\""),
        )
    }

    #[test]
    fn parses_folder_payload() {
        let body = format!("kind = \"folder\"\ntree_digest = \"{DIGEST}\"");
        let m = parse(&with_payload(STRATA, &body)).unwrap();
        assert_eq!(
            m.payload,
            Some(Payload::Folder {
                tree_digest: DIGEST.to_string()
            })
        );
        // A bundled behaviour launch is folder-compatible.
        assert!(parse(&with_payload(BEHAVIOUR, &body))
            .unwrap()
            .payload
            .is_some());
        assert_eq!(parse(STRATA).unwrap().payload, None);
    }

    #[test]
    fn parses_image_payload() {
        let body = format!("kind = \"image\"\nimage_digest = \"{DIGEST}\"");
        for img in [
            format!("registry.invalid/x@{DIGEST}"),
            format!("registry.invalid/x:1.0@{DIGEST}"),
        ] {
            let m = parse(&with_payload(&image_manifest(&img), &body)).unwrap();
            assert_eq!(
                m.payload,
                Some(Payload::Image {
                    image_digest: DIGEST.to_string()
                })
            );
        }
    }

    #[test]
    fn refuses_pack_payload_until_step_5() {
        let e = err(&with_payload(STRATA, "kind = \"pack\""));
        assert_eq!(e, "payload.kind: 'pack' arrives in step 5");
    }

    #[test]
    fn refuses_unknown_payload_key() {
        let body = format!("kind = \"folder\"\ntree_digest = \"{DIGEST}\"\nroot_hash = \"x\"");
        assert!(err(&with_payload(STRATA, &body)).contains("unknown field"));
        let body =
            format!("kind = \"folder\"\ntree_digest = \"{DIGEST}\"\nimage_digest = \"{DIGEST}\"");
        assert!(err(&with_payload(STRATA, &body)).contains("payload.image_digest"));
    }

    #[test]
    fn refuses_bad_digest_format() {
        let hex = &DIGEST["sha256:".len()..];
        let bad = [
            format!("sha256:{}", hex.to_uppercase()),
            format!("sha256:{}", &hex[..63]),
            format!("sha256:{hex}0"),
            hex.to_string(),
            format!("{DIGEST}\\n"),
            format!("{DIGEST} "),
            format!("sha512:{hex}"),
        ];
        for d in bad {
            let body = format!("kind = \"folder\"\ntree_digest = \"{d}\"");
            let e = err(&with_payload(STRATA, &body));
            assert!(e.starts_with("payload.tree_digest:"), "{d:?}: {e}");
            let body = format!("kind = \"image\"\nimage_digest = \"{d}\"");
            let e = err(&with_payload(&image_manifest(&format!("x@{d}")), &body));
            assert!(e.starts_with("payload.image_digest:"), "{d:?}: {e}");
        }
        let e = err(&with_payload(STRATA, "kind = \"folder\""));
        assert_eq!(e, "payload.tree_digest: missing");
    }

    #[test]
    fn image_payload_needs_digest_ref() {
        let body = format!("kind = \"image\"\nimage_digest = \"{DIGEST}\"");
        let e = err(&with_payload(&image_manifest("x:1.0"), &body));
        assert!(e.starts_with("launch.image:"), "{e}");
        // No image at all (behaviour launch) is refused the same way.
        let e = err(&with_payload(BEHAVIOUR, &body));
        assert!(e.starts_with("launch.image:"), "{e}");
    }

    #[test]
    fn image_payload_digest_must_match_ref() {
        let other = format!("sha256:{}", "f".repeat(64));
        let body = format!("kind = \"image\"\nimage_digest = \"{DIGEST}\"");
        for img in [
            format!("x@{other}"),
            format!("x@{DIGEST}-extra"),
            format!("x{DIGEST}"),
        ] {
            let e = err(&with_payload(&image_manifest(&img), &body));
            assert!(e.starts_with("launch.image:"), "{img}: {e}");
        }
    }

    #[test]
    fn folder_payload_on_image_launch_refused() {
        let body = format!("kind = \"folder\"\ntree_digest = \"{DIGEST}\"");
        let e = err(&with_payload(&image_manifest("x:1.0"), &body));
        assert!(e.starts_with("payload.kind:"), "{e}");
    }

    #[test]
    fn refuses_bad_id() {
        let long = "a".repeat(33);
        for bad in [
            "Vllm",
            "v",
            "vllm\\n",
            long.as_str(),
            "1vllm",
            "v.llm",
            "v--llm",
            "v_llm",
        ] {
            let text = STRATA.replace("id = \"strata-like\"", &format!("id = \"{bad}\""));
            let e = err(&text);
            assert!(e.starts_with("module.id:"), "{bad:?}: {e}");
        }
        let ok = "a".repeat(32);
        let text = STRATA.replace("id = \"strata-like\"", &format!("id = \"{ok}\""));
        let text = text.replace("name = \"strata-like\"", &format!("name = \"{ok}\""));
        parse(&text).unwrap();
    }

    #[test]
    fn refuses_unknown_behaviour() {
        let text = BEHAVIOUR.replace("\"vllm_launch\", \"model_id", "\"warp_drive\", \"model_id");
        assert_eq!(
            err(&text),
            "behaviours[0]: unknown behaviour 'warp_drive': needs a newer lmw"
        );
    }

    #[test]
    fn refuses_unknown_launch_behaviour() {
        let text = BEHAVIOUR.replace("behaviour = \"vllm_launch\"", "behaviour = \"nope\"");
        assert_eq!(
            err(&text),
            "launch.behaviour: unknown behaviour 'nope': needs a newer lmw"
        );
    }

    #[test]
    fn refuses_undeclared_setting_placeholder() {
        let text = STRATA.replace("\"--port={port}\"", "\"--port={setting.nope}\"");
        assert_eq!(err(&text), "launch.argv[2]: unknown setting 'nope'");
    }

    #[test]
    fn accepts_reserved_setting_placeholder_and_gpu_rule() {
        let text = STRATA.replace(
            "\"--port={port}\"",
            "\"--tp={setting.tensor_parallel_size}\"",
        );
        parse(&text).unwrap();
    }

    #[test]
    fn refuses_declared_reserved_setting() {
        let text = STRATA.replace("name = \"kv_dtype\"", "name = \"max_model_len\"");
        let text = text.replace("setting = \"kv_dtype\"", "setting = \"max_model_len\"");
        assert_eq!(
            err(&text),
            "settings[1].name: reserved setting 'max_model_len'"
        );
    }

    #[test]
    fn refuses_unknown_placeholder_and_stray_brace() {
        let text = STRATA.replace("\"--port={port}\"", "\"--port={prot}\"");
        assert_eq!(err(&text), "launch.argv[2]: unknown placeholder '{prot}'");
        let text = STRATA.replace("\"--port={port}\"", "\"--port={port\"");
        assert!(err(&text).starts_with("launch.argv[2]:"));
        let text = STRATA.replace("\"--port={port}\"", "\"--port=}\"");
        assert!(err(&text).starts_with("launch.argv[2]:"));
    }

    #[test]
    fn accepts_escaped_braces() {
        let text = STRATA.replace("\"--port={port}\"", "\"--json={{\\\"a\\\":{port}}}\"");
        parse(&text).unwrap();
    }

    #[test]
    fn refuses_when_on_undeclared_setting() {
        let text = STRATA.replace(
            "when = { setting = \"batch_groups\" }",
            "when = { setting = \"ghost\" }",
        );
        assert_eq!(err(&text), "launch.argv[4].when: unknown setting 'ghost'");
    }

    #[test]
    fn refuses_empty_argv() {
        let start = STRATA.find("argv = [").unwrap();
        let end = STRATA.find("]\n\n[launch.env]").unwrap();
        let text = format!("{}argv = []{}", &STRATA[..start], &STRATA[end + 1..]);
        assert_eq!(err(&text), "launch.argv: must not be empty");
    }

    #[test]
    fn refuses_both_template_and_behaviour() {
        let text = STRATA.replace("[launch]\n", "[launch]\nbehaviour = \"vllm_launch\"\n");
        assert_eq!(
            err(&text),
            "launch: give either a template or a behaviour, not both"
        );
    }

    #[test]
    fn refuses_format_version_2() {
        let text = STRATA.replace("format_version = 1", "format_version = 2");
        assert_eq!(
            err(&text),
            "format_version: unsupported version 2 (this lmw reads 1)"
        );
    }

    #[test]
    fn refuses_gpu_rule_on_unknown_setting() {
        let text = STRATA.replace("\"data_parallel_size\"", "\"ghost\"");
        assert_eq!(err(&text), "gpu_rule.product[1]: unknown setting 'ghost'");
    }

    #[test]
    fn refuses_unknown_key_in_group() {
        let text = STRATA.replace(
            "items = [\"--kv-fp8\"] }",
            "items = [\"--kv-fp8\"], item = [\"x\"] }",
        );
        assert!(!err(&text).is_empty());
        parse(STRATA).unwrap();
        let text = STRATA.replace(
            "equals = \"fp8\" }, items",
            "equals = \"fp8\" }, equals = 1, items",
        );
        assert!(!err(&text).is_empty());
    }

    #[test]
    fn refuses_bad_equals() {
        // wrong type, not in choices, out of range, reserved wrong type
        let cases = [
            (
                "{ setting = \"kv_dtype\", equals = \"fp8\" }",
                "{ setting = \"kv_dtype\", equals = 3 }",
            ),
            (
                "{ setting = \"kv_dtype\", equals = \"fp8\" }",
                "{ setting = \"kv_dtype\", equals = \"int4\" }",
            ),
            (
                "{ setting = \"batch_groups\" }",
                "{ setting = \"batch_groups\", equals = 99 }",
            ),
            (
                "{ setting = \"batch_groups\" }",
                "{ setting = \"batch_groups\", equals = \"x\" }",
            ),
            (
                "{ setting = \"batch_groups\" }",
                "{ setting = \"tensor_parallel_size\", equals = \"x\" }",
            ),
            (
                "{ setting = \"batch_groups\" }",
                "{ setting = \"gpu_memory_utilization\", equals = true }",
            ),
        ];
        for (from, to) in cases {
            let e = err(&STRATA.replace(from, to));
            assert!(
                e.starts_with("launch.argv[4].when.equals:")
                    || e.starts_with("launch.argv[5].when.equals:"),
                "{to}: {e}"
            );
        }
        let ok = STRATA.replace(
            "{ setting = \"batch_groups\" }",
            "{ setting = \"gpu_memory_utilization\", equals = 1 }",
        );
        parse(&ok).unwrap();
    }

    #[test]
    fn refuses_bad_default() {
        let cases = [
            ("default = 2", "default = \"two\""),
            ("default = 2", "default = 99"),
            ("default = 2", "default = 0"),
            (
                "help = \"KV cache element type.\"",
                "default = \"int4\"\nhelp = \"x\"",
            ),
            (
                "help = \"KV cache element type.\"",
                "default = 1\nhelp = \"x\"",
            ),
        ];
        for (from, to) in cases {
            let e = err(&STRATA.replace(from, to));
            assert!(
                e.starts_with("settings[") && e.contains("].default:"),
                "{to}: {e}"
            );
        }
    }

    // --- final fix wave ---

    #[test]
    fn refuses_locked_env_keys() {
        for k in LOCKED_ENV_KEYS {
            let text = STRATA.replace("STRATA_LOG = \"info\"", &format!("{k} = \"x\""));
            assert_eq!(err(&text), format!("launch.env.{k}: reserved, set by lmw"));
        }
        assert!(LOCKED_ENV_KEYS.contains(&"CUDA_VISIBLE_DEVICES"));
        for k in BASE_ENV_KEYS {
            assert!(LOCKED_ENV_KEYS.contains(&k), "{k}");
        }
    }

    #[test]
    fn template_launch_refuses_behaviours_dialect_and_patterns() {
        let t = STRATA.replace(
            "format_version = 1\n",
            "format_version = 1\nbehaviours = [\"slot_cache\"]\n",
        );
        assert_eq!(
            err(&t),
            "behaviours[0]: not supported on a template launch yet"
        );
        let t = STRATA
            .replace("dialect = \"none\"", "dialect = \"vllm_prometheus\"")
            .replace("telemetry = \"proxy_observed\"\n", "");
        assert_eq!(
            err(&t),
            "metrics.dialect: a template launch supports only 'none' yet"
        );
        let t = STRATA.replace(
            "[metrics]",
            "[[readiness.progress]]\npattern = \"x\"\n\n[metrics]",
        );
        assert_eq!(
            err(&t),
            "readiness.progress[0]: not supported on a template launch yet"
        );
        let t = STRATA.replace(
            "[metrics]",
            "[[readiness.errors]]\npattern = \"oom\"\nmessage_key = \"oom\"\n\n[metrics]",
        );
        assert_eq!(
            err(&t),
            "readiness.errors[0]: not supported on a template launch yet"
        );
        // A behaviour launch keeps all of them.
        let b = BEHAVIOUR.replace(
            "[metrics]",
            "[[readiness.errors]]\npattern = \"oom\"\nmessage_key = \"oom\"\n\n[metrics]",
        );
        parse(&b).unwrap();
    }

    #[test]
    fn tokenize_dialect_is_optional_and_closed() {
        let vllm = include_str!("../../../modules/bundled/vllm/engine.toml");
        let llamacpp = include_str!("../../../modules/bundled/llamacpp/engine.toml");
        let dialect = |t: &str| parse(t).expect("parses").capabilities.tokenize_dialect;
        assert_eq!(dialect(vllm), Some(TokenizeDialect::Vllm));
        assert_eq!(dialect(llamacpp), Some(TokenizeDialect::Llamacpp));
        assert_eq!(dialect(STRATA), None);
        let bad = STRATA.replace(
            "telemetry = \"proxy_observed\"\n",
            "telemetry = \"proxy_observed\"\ntokenize_dialect = \"mlx\"\n",
        );
        assert!(parse(&bad).is_err());
    }

    #[test]
    fn telemetry_must_match_metrics_dialect() {
        let t = STRATA.replace("telemetry = \"proxy_observed\"\n", "");
        assert_eq!(
            err(&t),
            "capabilities.telemetry: must be proxy_observed when metrics.dialect is none"
        );
        let b = BEHAVIOUR.replace(
            "env_exact = [\"HF_TOKEN\"]",
            "env_exact = [\"HF_TOKEN\"]\ntelemetry = \"proxy_observed\"",
        );
        assert_eq!(
            err(&b),
            "capabilities.telemetry: must be engine_prometheus when metrics.dialect is vllm_prometheus"
        );
    }

    #[test]
    fn program_must_be_relative_inside_module_dir() {
        for bad in ["/opt/x/bin", "../x", "bin/../../x", "./../x", "bin/.."] {
            let t = STRATA.replace(
                "program = \"bin/strata-server\"",
                &format!("program = \"{bad}\""),
            );
            assert_eq!(
                err(&t),
                "launch.program: must be a relative path inside the module dir",
                "{bad}"
            );
        }
        let t = STRATA.replace(
            "program = \"bin/strata-server\"",
            "program = \"./bin/strata-server\"",
        );
        parse(&t).unwrap();
    }

    #[test]
    fn template_takes_program_or_image_not_both() {
        let both = STRATA.replace(
            "program = \"bin/strata-server\"",
            "program = \"bin/strata-server\"\nimage = \"example.invalid/strata:1\"",
        );
        assert_eq!(
            err(&both),
            "launch: give launch.program (folder form) or launch.image (image form), not both"
        );
        let image = STRATA.replace(
            "program = \"bin/strata-server\"",
            "image = \"example.invalid/strata:1\"",
        );
        match parse(&image).unwrap().launch {
            Launch::Template(t) => {
                assert_eq!(t.program, None);
                assert_eq!(t.image.as_deref(), Some("example.invalid/strata:1"));
            }
            other => panic!("expected template, got {other:?}"),
        }
        let neither = STRATA.replace("program = \"bin/strata-server\"\n", "");
        assert_eq!(
            err(&neither),
            "launch: give a template (program or image, and argv) or a behaviour"
        );
    }

    #[test]
    fn min_compute_capability_is_checked() {
        assert_eq!(parse(STRATA).unwrap().compat.min_cc(), Some((8, 0)));
        for bad in ["eight", "8", "8.0.1", " 8.0", "8.x"] {
            let t = STRATA.replace(
                "min_compute_capability = \"8.0\"",
                &format!("min_compute_capability = \"{bad}\""),
            );
            assert_eq!(
                err(&t),
                format!("compat.min_compute_capability: '{bad}' must look like 8.0"),
            );
        }
        let cpu = STRATA.replace("accelerator = \"nvidia\"", "accelerator = \"cpu\"");
        assert_eq!(
            err(&cpu),
            "compat.min_compute_capability: applies to nvidia targets only"
        );
    }

    #[test]
    fn string_default_obeys_the_string_limits() {
        let add = |default: &str| {
            STRATA.replace(
                "[launch]",
                &format!("[[settings]]\nname = \"opt\"\nkind = \"string\"\ndefault = {default}\n\n[launch]"),
            )
        };
        parse(&add("\"fine\"")).unwrap();
        assert_eq!(
            err(&add("\"a\\nb\"")),
            "settings[2].default: control characters are not allowed"
        );
        assert_eq!(
            err(&add(&format!("\"{}\"", "x".repeat(257)))),
            "settings[2].default: longer than 256 characters"
        );
    }
}
