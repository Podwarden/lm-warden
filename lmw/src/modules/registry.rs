//! The module registry: scans the bundled and data roots for `engine.toml` manifests and
//! keeps what it found, valid or not, for the internal API to serve.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use semver::Version;
use serde::Serialize;
use sha2::{Digest, Sha256};

use super::manifest::{parse, Accelerator, Launch, Manifest, Target};

/// Where modules live. The bundled root is always trusted; the data root only with
/// `allow_unsigned` (until signatures arrive).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ModuleRoots {
    pub bundled: PathBuf,
    pub data: PathBuf,
    pub allow_unsigned: bool,
}

/// What this host offers, checked against each manifest's `[compat]`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct HostFacts {
    /// `VW_BUILD_VERSION`, or `dev`.
    pub build_version: String,
    /// `nvidia`, `cpu`, `apple`; `cpu` is always present.
    pub accelerators: Vec<String>,
    /// `x86_64` or `aarch64` (anything else is kept as the OS reports it).
    pub arch: String,
    /// The lowest NVIDIA compute capability among the host's GPUs as `(major, minor)`;
    /// `None` when there is no NVIDIA GPU or any GPU's capability is unknown.
    pub compute_capability: Option<(u32, u32)>,
}

impl HostFacts {
    /// The facts of the running process. `nvidia` is whether the startup GPU probe saw a card;
    /// `compute_caps` are the capabilities it reported, one per GPU.
    pub fn detect(nvidia: bool, compute_caps: &[Option<f64>]) -> HostFacts {
        let mut accelerators = vec!["cpu".to_string()];
        if cfg!(target_os = "macos") {
            accelerators.push("apple".into());
        }
        if nvidia {
            accelerators.push("nvidia".into());
        }
        let arch = match std::env::consts::ARCH {
            "x86_64" | "amd64" => "x86_64",
            "aarch64" | "arm64" => "aarch64",
            other => other,
        };
        // The lowest: a module that needs more cannot be trusted on every card. Unknown on
        // any card is unknown (fail closed).
        let compute_capability = if nvidia && !compute_caps.is_empty() {
            compute_caps
                .iter()
                .map(|c| {
                    c.filter(|x| x.is_finite() && *x >= 0.0).map(|x| {
                        let tenths = (x * 10.0).round() as u32;
                        (tenths / 10, tenths % 10)
                    })
                })
                .collect::<Option<Vec<_>>>()
                .and_then(|v| v.into_iter().min())
        } else {
            None
        };
        HostFacts {
            build_version: option_env!("VW_BUILD_VERSION").unwrap_or("dev").to_string(),
            accelerators,
            arch: arch.to_string(),
            compute_capability,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Source {
    Bundled,
    Data,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Module {
    pub manifest: Manifest,
    pub dir: PathBuf,
    pub source: Source,
    /// `sha256:<hex>` of the `engine.toml` bytes as read at scan time. Until signing (step 2)
    /// it covers the manifest only, not the folder's other files or an image's layers.
    pub content_hash: String,
}

/// Why a module was refused, for clients that branch on it. The wire form is snake_case.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum InvalidCode {
    Unsigned,
    DuplicateId,
    IncompatibleLmw,
    MissingAccelerator,
    WrongArch,
    ParseError,
    IoError,
    UnsupportedFormat,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Invalid {
    pub dir: PathBuf,
    pub id: Option<String>,
    pub code: InvalidCode,
    pub reason: String,
}

/// Identity of a module: its id and version, build metadata ignored.
pub type Key = (String, Version);

fn key(id: &str, v: &Version) -> Key {
    let mut v = v.clone();
    v.build = semver::BuildMetadata::EMPTY;
    (id.to_string(), v)
}

/// The scan result, with the roots and host it came from so [`Registry::rescan`] can redo it.
#[derive(Debug, Clone, Default)]
pub struct Registry {
    roots: ModuleRoots,
    host: HostFacts,
    valid: BTreeMap<Key, Module>,
    invalid: Vec<Invalid>,
    generation: u64,
    instance: String,
}

impl Registry {
    pub fn new(roots: ModuleRoots, host: HostFacts) -> Registry {
        let mut r = scan(&roots, &host);
        r.generation = 1;
        r.instance = random_hex();
        r
    }

    /// Starts at 1 and goes up when a rescan finds a different result (another set of valid
    /// `(id, version, content_hash)`, or another invalid list). A hint, not a guarantee.
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// Random hex chosen when this registry was built and kept across rescans: a peer that
    /// sees it change knows lmw restarted.
    pub fn instance(&self) -> &str {
        &self.instance
    }

    /// The roots and host a scan needs, so the caller can scan without holding the lock
    /// and then [`Registry::install`] the result.
    pub fn scan_inputs(&self) -> (ModuleRoots, HostFacts) {
        (self.roots.clone(), self.host.clone())
    }

    /// Swaps in a scan result, bumping the generation when it differs from what is held.
    pub fn install(&mut self, scanned: Registry) {
        let changed =
            self.valid_signature() != scanned.valid_signature() || self.invalid != scanned.invalid;
        self.valid = scanned.valid;
        self.invalid = scanned.invalid;
        if changed {
            self.generation += 1;
        }
    }

    fn valid_signature(&self) -> Vec<(&Key, &str)> {
        self.valid
            .iter()
            .map(|(k, m)| (k, m.content_hash.as_str()))
            .collect()
    }

    /// The hash cluster peers compare: equal on two boxes means the same set of valid
    /// modules. Recipe: one line `<id>\t<version>\t<entry content_hash>\n` per valid entry
    /// (version in canonical SemVer form), lines sorted bytewise, concatenated, then
    /// `sha256:<hex>` of the UTF-8 bytes. No valid modules gives the hash of the empty string.
    /// `source` is left out on purpose: the same manifest bundled on one box and in the data
    /// dir on another is the same module.
    pub fn content_hash(&self) -> String {
        let mut lines: Vec<String> = self
            .valid
            .values()
            .map(|m| {
                format!(
                    "{}\t{}\t{}\n",
                    m.manifest.module.id, m.manifest.version, m.content_hash
                )
            })
            .collect();
        lines.sort();
        format!("sha256:{}", hex(&Sha256::digest(lines.concat().as_bytes())))
    }

    pub fn valid(&self) -> &BTreeMap<Key, Module> {
        &self.valid
    }

    pub fn invalid(&self) -> &[Invalid] {
        &self.invalid
    }

    /// Whether unsigned data-root modules are allowed (`VW_MODULES_ALLOW_UNSIGNED`).
    pub fn allow_unsigned(&self) -> bool {
        self.roots.allow_unsigned
    }

    /// With `Some(version)`, exactly that version (build metadata ignored). With `None`,
    /// the newest version without a prerelease: a nightly is used only when pinned. An id
    /// that has a valid bundled module resolves, unpinned, to the bundled module only: a data
    /// module never displaces a bundled one, it is used only when pinned.
    pub fn get(&self, id: &str, version: Option<&Version>) -> Option<&Module> {
        match version {
            Some(v) => self.valid.get(&key(id, v)),
            None => {
                let versions = self.versions(id);
                let bundled = versions.iter().any(|m| m.source == Source::Bundled);
                versions.into_iter().find(|m| {
                    m.manifest.version.pre.is_empty() && (!bundled || m.source == Source::Bundled)
                })
            }
        }
    }

    /// Every valid version of `id`, newest first.
    pub fn versions(&self, id: &str) -> Vec<&Module> {
        self.valid
            .iter()
            .filter(|((i, _), _)| i == id)
            .map(|(_, m)| m)
            .rev()
            .collect()
    }

    /// Reads both roots again and replaces what is held.
    pub fn rescan(&mut self) {
        let scanned = scan(&self.roots, &self.host);
        self.install(scanned);
    }
}

/// 16 random bytes as 32 hex characters.
fn random_hex() -> String {
    use std::io::Read;
    let mut buf = [0u8; 16];
    let read = std::fs::File::open("/dev/urandom").and_then(|mut f| f.read_exact(&mut buf));
    if read.is_err() {
        // No /dev/urandom: a hash of the clock and pid still tells two starts apart.
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let digest = Sha256::digest(format!("{now}:{}", std::process::id()));
        buf.copy_from_slice(&digest[..16]);
    }
    hex(&buf)
}

fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write;
    bytes.iter().fold(String::new(), |mut s, b| {
        let _ = write!(s, "{b:02x}");
        s
    })
}

/// A candidate read from one directory, before duplicate and host checks.
struct Found {
    dir: PathBuf,
    manifest: Manifest,
    content_hash: String,
}

/// Scans the bundled root, then the data root.
pub fn scan(roots: &ModuleRoots, host: &HostFacts) -> Registry {
    let mut reg = Registry {
        roots: roots.clone(),
        host: host.clone(),
        ..Registry::default()
    };

    let (bundled, held_ids) = read_root(&roots.bundled, true, &mut reg.invalid);
    let held = Held {
        keys: bundled
            .iter()
            .map(|f| key(&f.manifest.module.id, &f.manifest.version))
            .collect(),
        ids: held_ids,
    };
    settle(
        bundled,
        Source::Bundled,
        &Held::default(),
        roots,
        host,
        &mut reg,
    );

    let (data, _) = read_root(&roots.data, false, &mut reg.invalid);
    settle(data, Source::Data, &held, roots, host, &mut reg);
    reg
}

/// What a more trusted root already owns: whole modules, and ids whose manifest did not
/// parse (their version is unknown, so every version is held).
#[derive(Default)]
struct Held {
    keys: BTreeSet<Key>,
    ids: BTreeSet<String>,
}

/// Reads every subdirectory of `root` in sorted order. Returns the manifests that parsed,
/// and the directory names (and ids, when known) of those that did not: such a directory
/// still holds its name as an id, so a lower-trust module cannot take its place. Failures
/// go to `invalid`. A module dir may not be a symlink; in the bundled root its name must be
/// its id; a template's program must be a file inside it.
fn read_root(
    root: &Path,
    bundled: bool,
    invalid: &mut Vec<Invalid>,
) -> (Vec<Found>, BTreeSet<String>) {
    let mut dirs: Vec<PathBuf> = match std::fs::read_dir(root) {
        Ok(rd) => rd
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .filter(|p| p.is_dir())
            .collect(),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Vec::new(),
        Err(e) => {
            invalid.push(Invalid {
                dir: root.to_path_buf(),
                id: None,
                code: InvalidCode::IoError,
                reason: format!("cannot read module root: {e}"),
            });
            Vec::new()
        }
    };
    dirs.sort();

    let mut found = Vec::new();
    let mut failed = BTreeSet::new();
    for dir in dirs {
        let dir_name = dir
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        if std::fs::symlink_metadata(&dir).is_ok_and(|m| m.file_type().is_symlink()) {
            failed.insert(dir_name);
            invalid.push(Invalid {
                dir,
                id: None,
                code: InvalidCode::ParseError,
                reason: "module dir must not be a symlink".into(),
            });
            continue;
        }
        let file = dir.join("engine.toml");
        let bytes = match std::fs::read(&file) {
            Ok(b) => b,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound && !file.exists() => continue,
            Err(e) => {
                if let Some(name) = dir.file_name() {
                    failed.insert(name.to_string_lossy().into_owned());
                }
                invalid.push(Invalid {
                    dir,
                    id: None,
                    code: InvalidCode::IoError,
                    reason: e.to_string(),
                });
                continue;
            }
        };
        let parsed = std::str::from_utf8(&bytes)
            .map_err(|e| (InvalidCode::ParseError, format!("not valid UTF-8: {e}")))
            .and_then(|text| {
                parse(text).map_err(|e| {
                    let code = if e.path == "format_version" {
                        InvalidCode::UnsupportedFormat
                    } else {
                        InvalidCode::ParseError
                    };
                    (code, e.to_string())
                })
            });
        // Refusals after parsing name the id, and the id stays held (as the dir name is).
        let parsed = parsed.map_err(|(c, r)| (c, r, None)).and_then(|m| {
            let id = m.module.id.clone();
            let checked = if bundled && id != dir_name {
                Err((
                    InvalidCode::ParseError,
                    format!(
                        "bundled module dir '{}' must be named after its id '{id}'",
                        dir_name.escape_debug(),
                    ),
                ))
            } else {
                check_program(&dir, &m)
            };
            match checked {
                Ok(()) => Ok(m),
                Err((c, r)) => {
                    failed.insert(id.clone());
                    Err((c, r, Some(id)))
                }
            }
        });
        match parsed {
            Ok(manifest) => found.push(Found {
                dir,
                manifest,
                content_hash: format!("sha256:{}", hex(&Sha256::digest(&bytes))),
            }),
            Err((code, reason, id)) => {
                failed.insert(dir_name);
                invalid.push(Invalid {
                    dir,
                    id,
                    code,
                    reason,
                });
            }
        }
    }
    (found, failed)
}

/// A folder-form template's program: a file, which, resolved (symlinks followed), stays
/// inside the module dir. The manifest already refused an absolute path and `..`.
fn check_program(dir: &Path, m: &Manifest) -> Result<(), (InvalidCode, String)> {
    let Launch::Template(t) = &m.launch else {
        return Ok(());
    };
    let Some(program) = &t.program else {
        return Ok(());
    };
    let not_found = || {
        (
            InvalidCode::IoError,
            format!("launch.program: '{program}' not found in the module dir"),
        )
    };
    let real_dir = std::fs::canonicalize(dir).map_err(|_| not_found())?;
    let real = std::fs::canonicalize(dir.join(program)).map_err(|_| not_found())?;
    if !real.starts_with(&real_dir) {
        return Err((
            InvalidCode::ParseError,
            format!("launch.program: '{program}' resolves outside the module dir"),
        ));
    }
    if !real.is_file() {
        return Err(not_found());
    }
    Ok(())
}

/// Decides each candidate of one root, in this order: duplicate id (counted across all the
/// root's candidates before any other check, or held by a more trusted root), then
/// unsigned, then host compatibility.
fn settle(
    found: Vec<Found>,
    source: Source,
    held: &Held,
    roots: &ModuleRoots,
    host: &HostFacts,
    reg: &mut Registry,
) {
    let mut count: BTreeMap<Key, usize> = BTreeMap::new();
    for f in &found {
        *count
            .entry(key(&f.manifest.module.id, &f.manifest.version))
            .or_default() += 1;
    }
    for f in found {
        let id = f.manifest.module.id.clone();
        let k = key(&id, &f.manifest.version);
        let v = &f.manifest.module.version;
        let refusal = if held.keys.contains(&k) || held.ids.contains(&id) {
            Some((
                InvalidCode::DuplicateId,
                format!("duplicate module '{id}' {v}: the bundled module wins"),
            ))
        } else if count[&k] > 1 {
            Some((
                InvalidCode::DuplicateId,
                format!("duplicate module '{id}' {v}"),
            ))
        } else if source == Source::Data && !roots.allow_unsigned {
            Some((
                InvalidCode::Unsigned,
                "unsigned modules need VW_MODULES_ALLOW_UNSIGNED=1".to_string(),
            ))
        } else {
            incompatible(&f.manifest, host)
        };
        match refusal {
            Some((code, reason)) => {
                eprintln!(
                    "lmw: module {} {v} at {} refused ({}): {reason}",
                    id,
                    f.dir.display(),
                    serde_json::to_value(code)
                        .ok()
                        .and_then(|c| c.as_str().map(str::to_owned))
                        .unwrap_or_default()
                );
                reg.invalid.push(Invalid {
                    dir: f.dir,
                    id: Some(id),
                    code,
                    reason,
                })
            }
            None => {
                reg.valid.insert(
                    k,
                    Module {
                        manifest: f.manifest,
                        dir: f.dir,
                        source,
                        content_hash: f.content_hash,
                    },
                );
            }
        }
    }
}

/// Why this host cannot run `m`, or `None`.
fn incompatible(m: &Manifest, host: &HostFacts) -> Option<(InvalidCode, String)> {
    let c = &m.compat;
    // A `dev` build (or any tag that is not CalVer) accepts any range.
    if let Some(have) = calver(&host.build_version) {
        if let Some(min) = &c.lmw_min {
            match calver(min) {
                Some(min_t) if have < min_t => {
                    return Some((
                        InvalidCode::IncompatibleLmw,
                        format!("needs lmw {min} or later"),
                    ))
                }
                Some(_) => {}
                None => {
                    return Some((
                        InvalidCode::IncompatibleLmw,
                        format!("compat.lmw_min: '{min}' is not a CalVer tag"),
                    ))
                }
            }
        }
        if let Some(max) = &c.lmw_max {
            match calver(max) {
                Some(max_t) if have > max_t => {
                    return Some((
                        InvalidCode::IncompatibleLmw,
                        format!("needs lmw {max} or earlier"),
                    ))
                }
                Some(_) => {}
                None => {
                    return Some((
                        InvalidCode::IncompatibleLmw,
                        format!("compat.lmw_max: '{max}' is not a CalVer tag"),
                    ))
                }
            }
        }
    }
    let matches = |t: &Target| {
        host.arch == t.arch.as_str()
            && host
                .accelerators
                .iter()
                .any(|a| a == t.accelerator.as_str())
    };
    // An NVIDIA target also needs the compute capability, when the manifest names one: an
    // NVIDIA host whose capability is unknown does not qualify (fail closed).
    let cc_ok = |t: &Target| {
        t.accelerator != Accelerator::Nvidia
            || c.min_cc()
                .is_none_or(|min| host.compute_capability.is_some_and(|have| have >= min))
    };
    if c.targets.iter().any(|t| matches(t) && cc_ok(t)) {
        return None;
    }
    if let Some((major, minor)) = c.min_cc() {
        if c.targets.iter().any(matches) {
            let have = host
                .compute_capability
                .map_or("unknown".to_string(), |(a, b)| format!("{a}.{b}"));
            return Some((
                InvalidCode::MissingAccelerator,
                format!(
                    "needs NVIDIA compute capability {major}.{minor} or higher (this host: {have})"
                ),
            ));
        }
    }
    // Some target's accelerator is here but its arch differs: say so.
    let code = if c.targets.iter().any(|t| {
        host.accelerators
            .iter()
            .any(|a| a == t.accelerator.as_str())
    }) {
        InvalidCode::WrongArch
    } else {
        InvalidCode::MissingAccelerator
    };
    let list: Vec<String> = c
        .targets
        .iter()
        .map(|t| format!("{}/{}", t.accelerator.as_str(), t.arch.as_str()))
        .collect();
    Some((code, format!("needs one of: {}", list.join(", "))))
}

/// `v2026.12.08.3` as `(2026, 12, 8, 3)`.
fn calver(tag: &str) -> Option<(u32, u32, u32, u32)> {
    let rest = tag.strip_prefix('v')?;
    let parts: Vec<&str> = rest.split('.').collect();
    if parts.len() != 4 {
        return None;
    }
    let digits = |s: &str, len: Option<usize>| {
        let ok = !s.is_empty()
            && s.bytes().all(|b| b.is_ascii_digit())
            && len.is_none_or(|l| s.len() == l);
        if ok {
            s.parse::<u32>().ok()
        } else {
            None
        }
    };
    Some((
        digits(parts[0], Some(4))?,
        digits(parts[1], Some(2))?,
        digits(parts[2], Some(2))?,
        digits(parts[3], None)?,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    const BASE: &str = include_str!("../../tests/fixtures/modules/behaviour_only/engine.toml");

    /// The behaviour-only fixture with another id, accelerator and extra `[compat]` lines.
    fn manifest(id: &str, accel: &str, extra_compat: &str) -> String {
        manifest_v(id, "0.1.0", accel, extra_compat)
    }

    fn manifest_v(id: &str, version: &str, accel: &str, extra_compat: &str) -> String {
        BASE.replace("version = \"0.1.0\"", &format!("version = \"{version}\""))
            .replace("id = \"vllm-like\"", &format!("id = \"{id}\""))
            .replace("name = \"vllm-like\"", &format!("name = \"{id}\""))
            .replace(
                "[compat]\n[[compat.targets]]\naccelerator = \"nvidia\"",
                &format!("[compat]\n{extra_compat}\n[[compat.targets]]\naccelerator = \"{accel}\""),
            )
    }

    fn host(build: &str) -> HostFacts {
        HostFacts {
            build_version: build.into(),
            accelerators: vec!["cpu".into(), "nvidia".into()],
            arch: "x86_64".into(),
            compute_capability: Some((8, 6)),
        }
    }

    struct Fx {
        _t: tempfile::TempDir,
        roots: ModuleRoots,
    }

    fn fx(allow_unsigned: bool) -> Fx {
        let t = tempfile::tempdir().unwrap();
        let bundled = t.path().join("bundled");
        let data = t.path().join("data");
        fs::create_dir_all(&bundled).unwrap();
        fs::create_dir_all(&data).unwrap();
        Fx {
            roots: ModuleRoots {
                bundled,
                data,
                allow_unsigned,
            },
            _t: t,
        }
    }

    fn put(root: &Path, dir: &str, text: &str) {
        let d = root.join(dir);
        fs::create_dir_all(&d).unwrap();
        fs::write(d.join("engine.toml"), text).unwrap();
    }

    #[test]
    fn fixture_manifest_parses() {
        parse(&manifest("vllm", "nvidia", "")).unwrap();
    }

    #[test]
    fn bundled_and_data_both_load() {
        let f = fx(true);
        put(&f.roots.bundled, "vllm", &manifest("vllm", "nvidia", ""));
        put(&f.roots.data, "other", &manifest("other", "cpu", ""));
        let r = scan(&f.roots, &host("dev"));
        assert!(r.invalid().is_empty(), "{:?}", r.invalid());
        assert_eq!(r.valid().len(), 2);
        assert_eq!(r.get("vllm", None).unwrap().source, Source::Bundled);
        assert_eq!(r.get("other", None).unwrap().source, Source::Data);
    }

    #[test]
    fn data_module_needs_allow_unsigned() {
        let f = fx(false);
        put(&f.roots.data, "other", &manifest("other", "cpu", ""));
        let r = scan(&f.roots, &host("dev"));
        assert!(r.valid().is_empty());
        assert_eq!(r.invalid().len(), 1);
        assert_eq!(
            r.invalid()[0].reason,
            "unsigned modules need VW_MODULES_ALLOW_UNSIGNED=1"
        );
        assert_eq!(r.invalid()[0].id.as_deref(), Some("other"));
    }

    #[test]
    fn bundled_wins_duplicate_id() {
        let f = fx(true);
        put(&f.roots.bundled, "vllm", &manifest("vllm", "nvidia", ""));
        put(&f.roots.data, "vllm", &manifest("vllm", "nvidia", ""));
        let r = scan(&f.roots, &host("dev"));
        assert_eq!(r.get("vllm", None).unwrap().source, Source::Bundled);
        assert_eq!(r.invalid().len(), 1);
        assert_eq!(
            r.invalid()[0].reason,
            "duplicate module 'vllm' 0.1.0: the bundled module wins"
        );
    }

    #[test]
    fn two_data_modules_same_id_both_invalid() {
        let f = fx(true);
        put(&f.roots.data, "a", &manifest("dup", "cpu", ""));
        put(&f.roots.data, "b", &manifest("dup", "cpu", ""));
        let r = scan(&f.roots, &host("dev"));
        assert!(r.valid().is_empty());
        assert_eq!(r.invalid().len(), 2);
        assert!(r
            .invalid()
            .iter()
            .all(|i| i.reason.contains("duplicate module 'dup'")));
    }

    #[test]
    fn incompatible_lmw_range_listed() {
        let f = fx(true);
        put(
            &f.roots.bundled,
            "vllm",
            &manifest("vllm", "nvidia", "lmw_min = \"v2099.01.01.1\""),
        );
        put(
            &f.roots.bundled,
            "old",
            &manifest("old", "nvidia", "lmw_max = \"v2020.01.01.1\""),
        );
        let r = scan(&f.roots, &host("v2026.12.08.1"));
        assert!(r.valid().is_empty());
        let reasons: Vec<_> = r.invalid().iter().map(|i| i.reason.as_str()).collect();
        assert!(reasons.contains(&"needs lmw v2099.01.01.1 or later"));
        assert!(reasons.contains(&"needs lmw v2020.01.01.1 or earlier"));
    }

    #[test]
    fn dev_build_accepts_any_range() {
        let f = fx(true);
        put(
            &f.roots.bundled,
            "vllm",
            &manifest("vllm", "nvidia", "lmw_min = \"v2099.01.01.1\""),
        );
        let r = scan(&f.roots, &host("dev"));
        assert!(r.get("vllm", None).is_some());
    }

    #[test]
    fn broken_bundled_manifest_still_holds_its_id() {
        let f = fx(true);
        put(&f.roots.bundled, "vllm", "not = [valid");
        put(&f.roots.data, "mine", &manifest("vllm", "cpu", ""));
        let r = scan(&f.roots, &host("dev"));
        assert!(r.valid().is_empty(), "{:?}", r.valid().keys());
        assert_eq!(r.invalid().len(), 2);
        assert!(r
            .invalid()
            .iter()
            .any(|i| i.reason == "duplicate module 'vllm' 0.1.0: the bundled module wins"));
        assert!(r.invalid().iter().any(|i| i.id.is_none()));
    }

    #[test]
    fn duplicates_counted_before_host_checks() {
        let f = fx(true);
        put(&f.roots.data, "a", &manifest("dup", "cpu", ""));
        put(&f.roots.data, "b", &manifest("dup", "apple", ""));
        put(&f.roots.bundled, "vllm", &manifest("vllm", "nvidia", ""));
        put(&f.roots.data, "c", &manifest("vllm", "apple", ""));
        let r = scan(&f.roots, &host("dev"));
        assert_eq!(r.valid().len(), 1);
        let dups: Vec<_> = r
            .invalid()
            .iter()
            .map(|i| (i.id.clone().unwrap(), i.reason.clone()))
            .collect();
        assert_eq!(dups.len(), 3);
        assert!(dups
            .iter()
            .filter(|(id, _)| id == "dup")
            .all(|(_, r)| r == "duplicate module 'dup' 0.1.0"));
        assert!(dups
            .iter()
            .any(|(id, r)| id == "vllm"
                && r == "duplicate module 'vllm' 0.1.0: the bundled module wins"));
    }

    #[test]
    fn unreadable_root_listed_missing_root_silent() {
        let f = fx(true);
        let file = f.roots.bundled.join("afile");
        fs::write(&file, "x").unwrap();
        let roots = ModuleRoots {
            bundled: file.clone(),
            ..f.roots.clone()
        };
        let r = scan(&roots, &host("dev"));
        assert_eq!(r.invalid().len(), 1);
        assert_eq!(r.invalid()[0].dir, file);
        assert_eq!(r.invalid()[0].id, None);
        assert!(r.invalid()[0]
            .reason
            .starts_with("cannot read module root: "));
    }

    fn ver(v: &str) -> Version {
        Version::parse(v).unwrap()
    }

    #[test]
    fn two_versions_side_by_side() {
        let f = fx(true);
        put(
            &f.roots.data,
            "a",
            &manifest_v("strata", "0.1.0", "cpu", ""),
        );
        put(
            &f.roots.data,
            "b",
            &manifest_v("strata", "0.5.0", "cpu", ""),
        );
        let r = scan(&f.roots, &host("dev"));
        assert!(r.invalid().is_empty(), "{:?}", r.invalid());
        assert_eq!(r.valid().len(), 2);
        assert_eq!(
            r.get("strata", None).unwrap().manifest.version,
            ver("0.5.0")
        );
        assert_eq!(
            r.get("strata", Some(&ver("0.1.0")))
                .unwrap()
                .manifest
                .version,
            ver("0.1.0")
        );
        assert!(r.get("strata", Some(&ver("0.2.0"))).is_none());
        let order: Vec<_> = r
            .versions("strata")
            .iter()
            .map(|m| m.manifest.version.to_string())
            .collect();
        assert_eq!(order, ["0.5.0", "0.1.0"]);
    }

    #[test]
    fn nightly_only_by_pin() {
        let f = fx(true);
        let n = "0.6.0-nightly.20261207";
        put(
            &f.roots.data,
            "a",
            &manifest_v("strata", "0.5.0", "cpu", ""),
        );
        put(&f.roots.data, "b", &manifest_v("strata", n, "cpu", ""));
        let r = scan(&f.roots, &host("dev"));
        assert_eq!(
            r.get("strata", None).unwrap().manifest.version,
            ver("0.5.0")
        );
        assert_eq!(
            r.get("strata", Some(&ver(n))).unwrap().manifest.version,
            ver(n)
        );
    }

    #[test]
    fn only_prerelease_unpinned_is_none() {
        let f = fx(true);
        put(
            &f.roots.data,
            "a",
            &manifest_v("strata", "0.6.0-nightly.1", "cpu", ""),
        );
        let r = scan(&f.roots, &host("dev"));
        assert_eq!(r.valid().len(), 1);
        assert!(r.get("strata", None).is_none());
    }

    #[test]
    fn data_version_of_a_bundled_id_only_by_pin() {
        // A data module never displaces a bundled one: unpinned, the id resolves to the
        // bundled module even when the data root holds a newer version.
        let f = fx(true);
        put(
            &f.roots.bundled,
            "vllm",
            &manifest_v("vllm", "0.11.0", "nvidia", ""),
        );
        put(
            &f.roots.data,
            "vllm",
            &manifest_v("vllm", "0.12.0", "nvidia", ""),
        );
        let r = scan(&f.roots, &host("dev"));
        assert!(r.invalid().is_empty(), "{:?}", r.invalid());
        assert_eq!(r.valid().len(), 2);
        let unpinned = r.get("vllm", None).unwrap();
        assert_eq!(unpinned.source, Source::Bundled);
        assert_eq!(unpinned.manifest.version, ver("0.11.0"));
        assert_eq!(
            r.get("vllm", Some(&ver("0.12.0"))).unwrap().source,
            Source::Data
        );
        assert_eq!(
            r.get("vllm", Some(&ver("0.11.0"))).unwrap().source,
            Source::Bundled
        );
    }

    #[test]
    fn bundled_dir_must_be_named_after_its_id() {
        let f = fx(true);
        put(&f.roots.bundled, "other", &manifest("vllm", "nvidia", ""));
        // The id stays held: a data module cannot take it.
        put(
            &f.roots.data,
            "vllm",
            &manifest_v("vllm", "0.2.0", "nvidia", ""),
        );
        // The data root has no such rule.
        put(&f.roots.data, "anything", &manifest("mine", "cpu", ""));
        let r = scan(&f.roots, &host("dev"));
        let keys: Vec<_> = r.valid().keys().map(|(id, _)| id.clone()).collect();
        assert_eq!(keys, ["mine"]);
        let bad = r
            .invalid()
            .iter()
            .find(|i| i.dir.ends_with("other"))
            .unwrap();
        assert_eq!(bad.code, InvalidCode::ParseError);
        assert_eq!(bad.id.as_deref(), Some("vllm"));
        assert_eq!(
            bad.reason,
            "bundled module dir 'other' must be named after its id 'vllm'"
        );
        assert!(r
            .invalid()
            .iter()
            .any(|i| i.reason == "duplicate module 'vllm' 0.2.0: the bundled module wins"));
    }

    #[test]
    fn symlinked_module_dir_is_invalid() {
        let f = fx(true);
        let elsewhere = f._t.path().join("elsewhere");
        put(&elsewhere, "real", &manifest("linked", "cpu", ""));
        std::os::unix::fs::symlink(elsewhere.join("real"), f.roots.data.join("linked")).unwrap();
        let r = scan(&f.roots, &host("dev"));
        assert!(r.valid().is_empty(), "{:?}", r.valid().keys());
        assert_eq!(codes(&r), [InvalidCode::ParseError]);
        assert_eq!(r.invalid()[0].reason, "module dir must not be a symlink");
    }

    const STRATA: &str = include_str!("../../tests/fixtures/modules/strata-like/engine.toml");

    /// The template fixture under the data root, with its program file unless `program` is
    /// `None`.
    fn put_template(root: &Path, program: Option<&str>) -> PathBuf {
        put(root, "strata-like", STRATA);
        let dir = root.join("strata-like");
        if let Some(body) = program {
            fs::create_dir_all(dir.join("bin")).unwrap();
            fs::write(dir.join("bin/strata-server"), body).unwrap();
        }
        dir
    }

    #[test]
    fn template_program_must_exist_inside_the_module_dir() {
        let f = fx(true);
        put_template(&f.roots.data, Some("#!/bin/sh\n"));
        let r = scan(&f.roots, &host("dev"));
        assert!(r.invalid().is_empty(), "{:?}", r.invalid());
        assert!(r.get("strata-like", None).is_some());

        let f = fx(true);
        put_template(&f.roots.data, None);
        let r = scan(&f.roots, &host("dev"));
        assert!(r.valid().is_empty());
        assert_eq!(codes(&r), [InvalidCode::IoError]);
        assert_eq!(
            r.invalid()[0].reason,
            "launch.program: 'bin/strata-server' not found in the module dir"
        );

        // A symlink that leaves the module dir.
        let f = fx(true);
        let dir = put_template(&f.roots.data, None);
        let outside = f._t.path().join("outside-engine");
        fs::write(&outside, "#!/bin/sh\n").unwrap();
        fs::create_dir_all(dir.join("bin")).unwrap();
        std::os::unix::fs::symlink(&outside, dir.join("bin/strata-server")).unwrap();
        let r = scan(&f.roots, &host("dev"));
        assert!(r.valid().is_empty());
        assert_eq!(codes(&r), [InvalidCode::ParseError]);
        assert_eq!(
            r.invalid()[0].reason,
            "launch.program: 'bin/strata-server' resolves outside the module dir"
        );
    }

    #[test]
    fn min_compute_capability_is_enforced_on_nvidia() {
        let check = |cc: Option<(u32, u32)>| {
            let f = fx(true);
            put_template(&f.roots.data, Some("#!/bin/sh\n"));
            let h = HostFacts {
                compute_capability: cc,
                ..host("dev")
            };
            let r = scan(&f.roots, &h);
            r.invalid().first().map(|i| (i.code, i.reason.clone()))
        };
        assert_eq!(check(Some((8, 0))), None);
        assert_eq!(check(Some((8, 6))), None);
        assert_eq!(check(Some((10, 0))), None);
        assert_eq!(
            check(Some((7, 5))),
            Some((
                InvalidCode::MissingAccelerator,
                "needs NVIDIA compute capability 8.0 or higher (this host: 7.5)".into()
            ))
        );
        // Fail closed: an NVIDIA host whose capability is unknown.
        assert_eq!(
            check(None),
            Some((
                InvalidCode::MissingAccelerator,
                "needs NVIDIA compute capability 8.0 or higher (this host: unknown)".into()
            ))
        );
    }

    #[test]
    fn host_facts_carry_the_lowest_compute_capability() {
        assert_eq!(
            HostFacts::detect(true, &[Some(8.6), Some(7.5)]).compute_capability,
            Some((7, 5))
        );
        assert_eq!(
            HostFacts::detect(true, &[Some(8.6), None]).compute_capability,
            None
        );
        assert_eq!(HostFacts::detect(false, &[]).compute_capability, None);
        assert_eq!(
            HostFacts::detect(true, &[Some(12.0)]).compute_capability,
            Some((12, 0))
        );
    }

    #[test]
    fn bundled_wins_same_version() {
        let f = fx(true);
        put(
            &f.roots.bundled,
            "vllm",
            &manifest_v("vllm", "0.11.0", "nvidia", ""),
        );
        put(
            &f.roots.data,
            "vllm",
            &manifest_v("vllm", "0.11.0", "nvidia", ""),
        );
        let r = scan(&f.roots, &host("dev"));
        assert_eq!(r.valid().len(), 1);
        assert_eq!(
            r.invalid()[0].reason,
            "duplicate module 'vllm' 0.11.0: the bundled module wins"
        );
    }

    #[test]
    fn broken_bundled_reserves_all_versions() {
        let f = fx(true);
        put(&f.roots.bundled, "vllm", "not = [valid");
        put(&f.roots.data, "a", &manifest_v("vllm", "0.12.0", "cpu", ""));
        put(&f.roots.data, "b", &manifest_v("vllm", "9.0.0", "cpu", ""));
        let r = scan(&f.roots, &host("dev"));
        assert!(r.valid().is_empty());
        assert_eq!(r.invalid().len(), 3);
    }

    #[test]
    fn calver_compares_as_integers() {
        assert!(calver("v2026.12.08.10") > calver("v2026.12.08.9"));
        assert_eq!(calver("v2026.12.08"), None);
        assert_eq!(calver("dev"), None);
    }

    #[test]
    fn missing_accelerator_listed() {
        let f = fx(true);
        put(&f.roots.bundled, "mlx", &manifest("mlx", "apple", ""));
        let r = scan(&f.roots, &host("dev"));
        assert!(r.valid().is_empty());
        assert_eq!(r.invalid()[0].reason, "needs one of: apple/x86_64");
        assert_eq!(r.invalid()[0].id.as_deref(), Some("mlx"));
    }

    /// A manifest with exactly these `[[compat.targets]]`.
    fn with_targets(id: &str, targets: &[(&str, &str)]) -> String {
        let base = manifest(id, "nvidia", "");
        let head = base.split("[[compat.targets]]").next().unwrap().to_string();
        let tail = base.split("arch = \"x86_64\"\n").nth(1).unwrap();
        let list: String = targets
            .iter()
            .map(|(a, r)| format!("[[compat.targets]]\naccelerator = \"{a}\"\narch = \"{r}\"\n"))
            .collect();
        format!("{head}{list}{tail}")
    }

    #[test]
    fn any_target_matches() {
        let f = fx(true);
        put(
            &f.roots.bundled,
            "mm",
            &with_targets("mm", &[("apple", "aarch64"), ("nvidia", "x86_64")]),
        );
        let r = scan(&f.roots, &host("dev"));
        assert!(r.invalid().is_empty(), "{:?}", r.invalid());
        assert_eq!(r.valid().len(), 1);
    }

    #[test]
    fn no_target_wrong_arch_code() {
        let f = fx(true);
        put(
            &f.roots.bundled,
            "mm",
            &with_targets("mm", &[("nvidia", "aarch64"), ("apple", "aarch64")]),
        );
        let r = scan(&f.roots, &host("dev"));
        assert_eq!(codes(&r), [InvalidCode::WrongArch]);
        assert_eq!(
            r.invalid()[0].reason,
            "needs one of: nvidia/aarch64, apple/aarch64"
        );
    }

    #[test]
    fn no_target_missing_accelerator_code() {
        let f = fx(true);
        put(
            &f.roots.bundled,
            "mm",
            &with_targets("mm", &[("apple", "aarch64"), ("apple", "x86_64")]),
        );
        let r = scan(&f.roots, &host("dev"));
        assert_eq!(codes(&r), [InvalidCode::MissingAccelerator]);
        assert_eq!(
            r.invalid()[0].reason,
            "needs one of: apple/aarch64, apple/x86_64"
        );
    }

    #[test]
    fn dir_without_manifest_ignored_silently() {
        let f = fx(true);
        fs::create_dir_all(f.roots.bundled.join("notes")).unwrap();
        fs::write(f.roots.bundled.join("README"), "x").unwrap();
        let r = scan(&f.roots, &host("dev"));
        assert!(r.valid().is_empty());
        assert!(r.invalid().is_empty());
    }

    #[test]
    fn missing_roots_are_empty() {
        let roots = ModuleRoots {
            bundled: "/nonexistent/a".into(),
            data: "/nonexistent/b".into(),
            allow_unsigned: true,
        };
        let r = scan(&roots, &host("dev"));
        assert!(r.valid().is_empty() && r.invalid().is_empty());
    }

    #[test]
    fn unreadable_manifest_listed() {
        let f = fx(true);
        // engine.toml is a directory: it exists but cannot be read as a file.
        fs::create_dir_all(f.roots.bundled.join("bad").join("engine.toml")).unwrap();
        let r = scan(&f.roots, &host("dev"));
        assert_eq!(r.invalid().len(), 1);
        assert_eq!(r.invalid()[0].id, None);
        assert!(!r.invalid()[0].reason.is_empty());
    }

    #[test]
    fn parse_failure_listed_with_error() {
        let f = fx(true);
        put(&f.roots.bundled, "bad", "not = [valid");
        let r = scan(&f.roots, &host("dev"));
        assert_eq!(r.invalid().len(), 1);
        assert_eq!(r.invalid()[0].id, None);
    }

    #[test]
    fn rescan_replaces_contents() {
        let f = fx(true);
        let mut r = Registry::new(f.roots.clone(), host("dev"));
        assert!(r.valid().is_empty());
        put(&f.roots.bundled, "vllm", &manifest("vllm", "nvidia", ""));
        r.rescan();
        assert!(r.get("vllm", None).is_some());
    }

    fn codes(r: &Registry) -> Vec<InvalidCode> {
        r.invalid().iter().map(|i| i.code).collect()
    }

    #[test]
    fn every_refusal_has_its_code() {
        // unsigned
        let f = fx(false);
        put(&f.roots.data, "aa", &manifest("aa", "cpu", ""));
        assert_eq!(
            codes(&scan(&f.roots, &host("dev"))),
            [InvalidCode::Unsigned]
        );
        // duplicate_id, both kinds
        let f = fx(true);
        put(&f.roots.bundled, "vv", &manifest("vv", "cpu", ""));
        put(&f.roots.data, "vv", &manifest("vv", "cpu", ""));
        put(&f.roots.data, "d1", &manifest("dd", "cpu", ""));
        put(&f.roots.data, "d2", &manifest("dd", "cpu", ""));
        let r = scan(&f.roots, &host("dev"));
        assert_eq!(r.invalid().len(), 3);
        assert!(codes(&r).iter().all(|c| *c == InvalidCode::DuplicateId));
        // incompatible_lmw, wrong_arch, missing_accelerator
        let f = fx(true);
        put(
            &f.roots.bundled,
            "ll",
            &manifest("ll", "cpu", "lmw_min = \"v2099.01.01.1\""),
        );
        let r = scan(&f.roots, &host("v2026.12.08.1"));
        assert_eq!(codes(&r), [InvalidCode::IncompatibleLmw]);
        let f = fx(true);
        put(
            &f.roots.bundled,
            "aa",
            &manifest("aa", "cpu", "").replace("x86_64", "aarch64"),
        );
        assert_eq!(
            codes(&scan(&f.roots, &host("dev"))),
            [InvalidCode::WrongArch]
        );
        let f = fx(true);
        put(&f.roots.bundled, "mm", &manifest("mm", "apple", ""));
        assert_eq!(
            codes(&scan(&f.roots, &host("dev"))),
            [InvalidCode::MissingAccelerator]
        );
        // parse_error (syntax, and an unknown behaviour), unsupported_format
        let f = fx(true);
        put(&f.roots.bundled, "p", "not = [valid");
        put(
            &f.roots.bundled,
            "bb",
            &manifest("bb", "cpu", "").replace("vllm_launch", "nope"),
        );
        let r = scan(&f.roots, &host("dev"));
        assert_eq!(codes(&r), [InvalidCode::ParseError; 2]);
        let f = fx(true);
        put(
            &f.roots.bundled,
            "ff",
            &manifest("ff", "cpu", "").replace("format_version = 1", "format_version = 2"),
        );
        assert_eq!(
            codes(&scan(&f.roots, &host("dev"))),
            [InvalidCode::UnsupportedFormat]
        );
        // io_error: unreadable engine.toml, unreadable root
        let f = fx(true);
        fs::create_dir_all(f.roots.bundled.join("bad").join("engine.toml")).unwrap();
        assert_eq!(codes(&scan(&f.roots, &host("dev"))), [InvalidCode::IoError]);
        let file = f.roots.data.join("afile");
        fs::write(&file, "x").unwrap();
        let roots = ModuleRoots {
            data: file,
            ..f.roots.clone()
        };
        assert!(codes(&scan(&roots, &host("dev"))).contains(&InvalidCode::IoError));
    }

    #[test]
    fn registry_content_hash_follows_the_recipe() {
        let f = fx(true);
        let empty = scan(&f.roots, &host("dev"));
        assert_eq!(
            empty.content_hash(),
            format!("sha256:{}", hex(&Sha256::digest(b"")))
        );
        let (a, b) = (manifest("vllm", "cpu", ""), manifest("llamacpp", "cpu", ""));
        put(&f.roots.bundled, "vllm", &a);
        put(&f.roots.bundled, "llamacpp", &b);
        let r = scan(&f.roots, &host("dev"));
        let ha = format!("sha256:{}", hex(&Sha256::digest(a.as_bytes())));
        let hb = format!("sha256:{}", hex(&Sha256::digest(b.as_bytes())));
        let v = |id: &str| r.get(id, None).unwrap().manifest.version.to_string();
        let text = format!(
            "llamacpp\t{}\t{hb}\nvllm\t{}\t{ha}\n",
            v("llamacpp"),
            v("vllm")
        );
        assert_eq!(
            r.content_hash(),
            format!("sha256:{}", hex(&Sha256::digest(text.as_bytes())))
        );
    }

    #[test]
    fn registry_content_hash_changes_with_a_manifest_and_not_with_source() {
        let f = fx(true);
        let a = manifest("vllm", "cpu", "");
        put(&f.roots.bundled, "vllm", &a);
        let bundled = scan(&f.roots, &host("dev")).content_hash();
        put(
            &f.roots.bundled,
            "vllm",
            &manifest("vllm", "cpu", "\n# edited\n"),
        );
        assert_ne!(scan(&f.roots, &host("dev")).content_hash(), bundled);

        let g = fx(true);
        put(&g.roots.data, "vllm", &a);
        assert_eq!(scan(&g.roots, &host("dev")).content_hash(), bundled);
    }

    #[test]
    fn content_hash_is_sha256_of_the_file_bytes() {
        let f = fx(true);
        let text = manifest("vllm", "cpu", "");
        put(&f.roots.bundled, "vllm", &text);
        let r = scan(&f.roots, &host("dev"));
        let want = format!("sha256:{}", hex(&Sha256::digest(text.as_bytes())));
        assert_eq!(r.get("vllm", None).unwrap().content_hash, want);
        assert_eq!(want.len(), "sha256:".len() + 64);
    }

    #[test]
    fn generation_bumps_only_on_a_different_result() {
        let f = fx(true);
        let mut r = Registry::new(f.roots.clone(), host("dev"));
        assert_eq!(r.generation(), 1);
        r.rescan();
        assert_eq!(r.generation(), 1, "identical rescan");
        put(&f.roots.bundled, "vllm", &manifest("vllm", "cpu", ""));
        r.rescan();
        assert_eq!(r.generation(), 2, "a module appeared");
        r.rescan();
        assert_eq!(r.generation(), 2);
        // Same id and version, other bytes.
        put(
            &f.roots.bundled,
            "vllm",
            &format!("{}\n# changed\n", manifest("vllm", "cpu", "")),
        );
        r.rescan();
        assert_eq!(r.generation(), 3, "content hash changed");
        // The invalid list changing counts too.
        put(&f.roots.bundled, "bad", "not = [valid");
        r.rescan();
        assert_eq!(r.generation(), 4);
        fs::remove_dir_all(f.roots.bundled.join("bad")).unwrap();
        r.rescan();
        assert_eq!(r.generation(), 5);
    }

    #[test]
    fn instance_is_32_hex_kept_across_rescans_and_differs_per_registry() {
        let f = fx(true);
        let mut a = Registry::new(f.roots.clone(), host("dev"));
        let b = Registry::new(f.roots.clone(), host("dev"));
        let id = a.instance().to_string();
        assert_eq!(id.len(), 32);
        assert!(id.bytes().all(|c| c.is_ascii_hexdigit()));
        a.rescan();
        assert_eq!(a.instance(), id);
        assert_ne!(a.instance(), b.instance());
    }

    #[test]
    fn host_facts_always_has_cpu() {
        let h = HostFacts::detect(false, &[]);
        assert!(h.accelerators.contains(&"cpu".to_string()));
        assert!(!h.accelerators.contains(&"nvidia".to_string()));
        assert!(HostFacts::detect(true, &[Some(8.6)])
            .accelerators
            .contains(&"nvidia".to_string()));
    }
}
