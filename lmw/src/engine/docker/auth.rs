//! The `X-Registry-Auth` header for a pull, from the docker config as docker-py 7.1.0's
//! `docker/auth.py` finds it (`get_config_header` → `load_config` → `resolve_authconfig` →
//! `encode_header`): the credential helper (`credsStore`, `credHelpers`) is asked first, then the
//! static `auths` entry.
//!
//! - **The file:** the first that exists of `$DOCKER_CONFIG/config.json`,
//!   `~/.docker/config.json` and the legacy `~/.dockercfg` (docker-py's
//!   `find_config_file`), read at each pull (docker-py reads it when the client is built and
//!   again at a pull while it holds no credentials). A file that is not JSON (the old
//!   `auth = ...` format) gives no header: docker-py's legacy parser is not ported.
//! - **The entries:** `auths` when it is a non-empty object, else the whole file read as
//!   `auths` (docker-py's "auth-only file" fallback). An entry with `identitytoken` gives
//!   `{"IdentityToken"}`; one with `auth` (base64 `user:password`) gives
//!   `{"username", "password", "email", "serveraddress"}`; one with neither gives nothing.
//! - **The registry:** the image's index name (`docker.io` for a hub image), matched against
//!   the keys as given, then against each key reduced to its host (`https://index.docker.io/v1/`
//!   is `docker.io`).
//! - **Credential helpers** (`credsStore`, or a `credHelpers` entry for the registry), run
//!   as docker-py does (`docker/auth.py` `resolve_authconfig`, `docker/credentials/store.py`):
//!   the helper `docker-credential-<name>` is found on `PATH` (as `shutil.which`) and run as
//!   `get` with the registry key on stdin (`https://index.docker.io/v1/` for the hub), and
//!   *before* the static `auths`. Its answer becomes `{"ServerAddress", "Username",
//!   "Password"}` (`{"ServerAddress", "IdentityToken"}` for the username `<token>`). When it
//!   has nothing (`credentials not found in native keychain`, or an empty username and secret)
//!   the static entry is used, else the pull is anonymous. A helper that is missing, exits
//!   non-zero otherwise, or answers garbage is an [`AuthError::Store`] with docker-py's text
//!   and fails the pull. There is no timeout, as in docker-py.
//! - **The header:** the urlsafe base64 (padded) of the entry as Python's `json.dumps`
//!   writes it (`", "` and `": "` separators, non-ASCII as `\uXXXX`), byte for byte.

use std::ffi::{OsStr, OsString};
use std::path::{Path, PathBuf};
use std::process::Stdio;

use serde_json::{Map, Value};
use tokio::io::AsyncWriteExt;

/// docker-py's `INDEX_NAME`.
const INDEX_NAME: &str = "docker.io";
/// docker-py's `INDEX_URL`, the key credential helpers know the hub by.
const INDEX_URL: &str = "https://index.docker.io/v1/";

/// Where a pull finds its credentials: the docker config files and the `PATH` credential
/// helpers are searched in (`None`: `lmw`'s own `PATH`, read at each pull).
#[derive(Debug, Clone)]
pub struct AuthSource {
    pub config_paths: Vec<PathBuf>,
    pub helper_path: Option<OsString>,
}

/// What the docker config says about a registry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Lookup {
    /// No credentials for it (or no config): pull without the header.
    NoAuth,
    /// The `X-Registry-Auth` value.
    Header(String),
}

/// Why the credentials could not be looked up.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AuthError {
    /// The docker config (or the repository name) is unusable.
    Config(String),
    /// A credential helper failed: docker-py's `Credentials store error: StoreError(...)`.
    Store(String),
}

impl From<String> for AuthError {
    fn from(m: String) -> Self {
        AuthError::Config(m)
    }
}

/// Where docker-py looks for the config, in order: `$DOCKER_CONFIG/config.json` (when
/// `DOCKER_CONFIG` is set and not empty), `<home>/.docker/config.json`, `<home>/.dockercfg`.
pub fn config_paths(docker_config: Option<&str>, home: Option<&str>) -> Vec<PathBuf> {
    let mut out = Vec::new();
    if let Some(dir) = docker_config.filter(|d| !d.is_empty()) {
        out.push(Path::new(dir).join("config.json"));
    }
    if let Some(home) = home.filter(|h| !h.is_empty()) {
        out.push(Path::new(home).join(".docker").join("config.json"));
        out.push(Path::new(home).join(".dockercfg"));
    }
    out
}

/// docker-py's `convert_to_hostname`.
fn hostname(url: &str) -> &str {
    let url = url
        .strip_prefix("http://")
        .or_else(|| url.strip_prefix("https://"))
        .unwrap_or(url);
    url.split('/').next().unwrap_or(url)
}

/// docker-py's `resolve_index_name`.
fn index_name(name: &str) -> String {
    let host = hostname(name);
    if host == format!("index.{INDEX_NAME}") {
        INDEX_NAME.to_string()
    } else {
        host.to_string()
    }
}

/// The index name of `repository` (no tag), as docker-py's `resolve_repository_name`: the
/// first path part when it looks like a host (has a `.` or `:`, or is `localhost`), else
/// `docker.io`; reduced to its host, `index.docker.io` being `docker.io`. A name with a
/// scheme, or an index name starting or ending with `-`, is an error (docker-py's
/// `InvalidRepository`).
pub fn registry_of(repository: &str) -> Result<String, String> {
    if repository.contains("://") {
        return Err(format!(
            "Repository name cannot contain a scheme ({repository})"
        ));
    }
    let index = match repository.split_once('/') {
        Some((first, _)) if first.contains('.') || first.contains(':') || first == "localhost" => {
            first
        }
        _ => INDEX_NAME,
    };
    if index.starts_with('-') || index.ends_with('-') {
        return Err(format!(
            "Invalid index name ({index}). Cannot begin or end with a hyphen."
        ));
    }
    Ok(index_name(index))
}

/// Python's truthiness of a JSON value (`config_dict.get(key)` in an `if`).
fn truthy(v: Option<&Value>) -> bool {
    match v {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(Value::Number(n)) => n.as_f64() != Some(0.0),
        Some(Value::String(s)) => !s.is_empty(),
        Some(Value::Array(a)) => !a.is_empty(),
        Some(Value::Object(o)) => !o.is_empty(),
    }
}

/// `binascii.a2b_base64` in its default (non-strict) mode: characters outside the
/// alphabet are skipped, a pad that completes a quad ends the data.
fn b64decode(text: &str) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    let (mut quad, mut left, mut pads) = (0u8, 0u32, 0u8);
    for c in text.bytes() {
        if c == b'=' {
            if quad >= 2 {
                pads += 1;
                if quad + pads >= 4 {
                    return Ok(out);
                }
            }
            continue;
        }
        let v = match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => continue,
        } as u32;
        pads = 0;
        left = (left << 6) | v;
        quad += 1;
        match quad {
            2 => out.push((left >> 4) as u8),
            3 => out.push((left >> 2) as u8),
            4 => {
                out.push(left as u8);
                quad = 0;
                left = 0;
            }
            _ => {}
        }
        left &= 0xff;
    }
    match quad {
        0 => Ok(out),
        1 => Err(
            "invalid base64: the number of data characters is 1 more than a multiple of 4".into(),
        ),
        _ => Err("invalid base64: incorrect padding".into()),
    }
}

/// `base64.urlsafe_b64encode` (padded).
fn b64encode_urlsafe(data: &[u8]) -> String {
    const A: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
    let mut out = String::with_capacity(data.len().div_ceil(3) * 4);
    for chunk in data.chunks(3) {
        let n = chunk.len();
        let v = (chunk[0] as u32) << 16
            | (*chunk.get(1).unwrap_or(&0) as u32) << 8
            | *chunk.get(2).unwrap_or(&0) as u32;
        for i in 0..4 {
            if i <= n {
                out.push(A[((v >> (18 - 6 * i)) & 63) as usize] as char);
            } else {
                out.push('=');
            }
        }
    }
    out
}

/// docker-py's `decode_auth`: base64 of `user:password`, split at the first `:`.
fn decode_auth(registry: &str, auth: &Value) -> Result<(String, String), String> {
    let bad = |why: &str| format!("docker config: the auth of {registry}: {why}");
    let Some(text) = auth.as_str() else {
        return Err(bad("not a string"));
    };
    if !text.is_ascii() {
        return Err(bad("not ASCII"));
    }
    let raw = b64decode(text).map_err(|e| bad(&e))?;
    let colon = raw
        .iter()
        .position(|&b| b == b':')
        .ok_or_else(|| bad("not user:password"))?;
    let user = String::from_utf8(raw[..colon].to_vec()).map_err(|_| bad("not UTF-8"))?;
    let pass = String::from_utf8(raw[colon + 1..].to_vec()).map_err(|_| bad("not UTF-8"))?;
    Ok((user, pass))
}

/// docker-py's `AuthConfig.parse_auth`: registry → the entry it sends (possibly empty). A
/// non-object entry is an error with `strict`, else makes the whole result empty.
fn parse_auth(entries: &Map<String, Value>, strict: bool) -> Result<Map<String, Value>, String> {
    let mut conf = Map::new();
    for (registry, entry) in entries {
        let Value::Object(entry) = entry else {
            if strict {
                return Err(format!(
                    "docker config: invalid configuration for registry {registry}"
                ));
            }
            return Ok(Map::new());
        };
        let mut out = Map::new();
        if let Some(token) = entry.get("identitytoken") {
            out.insert("IdentityToken".into(), token.clone());
        } else if let Some(auth) = entry.get("auth") {
            let (user, pass) = decode_auth(registry, auth)?;
            out.insert("username".into(), Value::String(user));
            out.insert("password".into(), Value::String(pass));
            out.insert(
                "email".into(),
                entry.get("email").cloned().unwrap_or(Value::Null),
            );
            out.insert("serveraddress".into(), Value::String(registry.clone()));
        }
        conf.insert(registry.clone(), Value::Object(out));
    }
    Ok(conf)
}

/// A JSON string as Python's `json.dumps` writes it (`ensure_ascii`).
fn py_str(s: &str, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            ' '..='~' => out.push(c),
            _ => {
                let mut units = [0u16; 2];
                for u in c.encode_utf16(&mut units) {
                    out.push_str(&format!("\\u{u:04x}"));
                }
            }
        }
    }
    out.push('"');
}

/// A JSON value as Python's `json.dumps` writes it: `", "` and `": "` separators,
/// `ensure_ascii`.
fn py_json(v: &Value, out: &mut String) {
    match v {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => out.push_str(&n.to_string()),
        Value::String(s) => py_str(s, out),
        Value::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                py_json(item, out);
            }
            out.push(']');
        }
        Value::Object(map) => {
            out.push('{');
            for (i, (k, item)) in map.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                py_str(k, out);
                out.push_str(": ");
                py_json(item, out);
            }
            out.push('}');
        }
    }
}

/// Python's `repr(str)` for the helper error text: quote choice, backslash and control
/// escapes, and the `\x`/`\u` forms for the Latin-1 and line-separator non-printables. Other
/// non-printable Unicode (which Python also escapes) is passed through unescaped; that is the
/// one accepted difference.
fn py_repr(s: &str) -> String {
    let quote = if s.contains('\'') && !s.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut out = String::from(quote);
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            '\u{0}'..='\u{1f}' | '\u{7f}'..='\u{a0}' | '\u{ad}' => {
                out.push_str(&format!("\\x{:02x}", c as u32))
            }
            '\u{2028}' | '\u{2029}' => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push(quote);
    out
}

/// docker-py's `StoreError` as `get_config_header` lets it surface.
fn store_error(msg: &str) -> AuthError {
    AuthError::Store(format!(
        "Credentials store error: StoreError({})",
        py_repr(msg)
    ))
}

/// Python 3.12's `shutil.which(program)` with `search_path` as the `PATH` value (`None`:
/// unset, so `os.confstr("CS_PATH")`; empty: nothing found; an empty entry is the current
/// directory).
fn which(program: &str, search_path: Option<&OsStr>) -> Option<PathBuf> {
    use std::os::unix::ffi::OsStrExt;
    use std::os::unix::fs::PermissionsExt;
    let usable = |p: &Path| {
        std::fs::metadata(p).is_ok_and(|m| !m.is_dir() && m.permissions().mode() & 0o111 != 0)
    };
    if program.contains('/') {
        return usable(Path::new(program)).then(|| PathBuf::from(program));
    }
    let default: &OsStr = if cfg!(target_os = "macos") {
        OsStr::new("/usr/bin:/bin:/usr/sbin:/sbin")
    } else {
        OsStr::new("/bin:/usr/bin")
    };
    let path = search_path.unwrap_or(default);
    if path.is_empty() {
        return None;
    }
    path.as_bytes()
        .split(|&b| b == b':')
        .map(|dir| Path::new(OsStr::from_bytes(dir)).join(program))
        .find(|candidate| usable(candidate))
}

/// Runs `docker-credential-<name> get` for `key` (docker-py's `Store.get`): the
/// `(Username, Secret)` it answers, or `None` when it has nothing for `key`.
async fn helper_get(
    name: &str,
    key: &str,
    search_path: Option<&OsStr>,
) -> Result<Option<(Value, Value)>, AuthError> {
    let program = format!("docker-credential-{name}");
    let not_installed =
        || store_error(&format!("{program} not installed or not available in PATH"));
    let os_error = |e: &std::io::Error| match e.raw_os_error() {
        Some(libc::ENOENT) => not_installed(),
        Some(n) => store_error(&format!(
            "Unexpected OS error \"{}\", errno={n}",
            crate::engine::api::strerror(n)
        )),
        None => store_error(&format!("Unexpected OS error \"{e}\", errno=None")),
    };
    let exe = which(&program, search_path).ok_or_else(not_installed)?;
    let mut tries = 0;
    let mut child = loop {
        match tokio::process::Command::new(&exe)
            // A helper must not outlive a cancelled load (or lmw); docker-py has no timeout.
            .kill_on_drop(true)
            .arg("get")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
        {
            Ok(child) => break child,
            // A helper script written a moment ago can still be open for writing in a
            // thread that forked meanwhile: exec then fails with ETXTBSY. Retry briefly.
            Err(e) if e.raw_os_error() == Some(libc::ETXTBSY) && tries < 5 => {
                tries += 1;
                tokio::time::sleep(std::time::Duration::from_millis(20)).await;
            }
            Err(e) => return Err(os_error(&e)),
        }
    };
    if let Some(mut stdin) = child.stdin.take() {
        // A helper may exit without reading its input: that is its answer, not a failure.
        match stdin.write_all(key.as_bytes()).await {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::BrokenPipe => {}
            Err(e) => return Err(os_error(&e)),
        }
    }
    let out = child.wait_with_output().await.map_err(|e| os_error(&e))?;
    if !out.status.success() {
        let text = String::from_utf8_lossy(&out.stdout);
        if text.contains("credentials not found in native keychain") {
            return Ok(None);
        }
        return Err(store_error(&format!(
            "Credentials store {program} exited with \"{text}\"."
        )));
    }
    let malformed = || store_error(&format!("{program} did not answer with credentials"));
    let answer = std::str::from_utf8(&out.stdout)
        .ok()
        .and_then(|t| serde_json::from_str::<Value>(t).ok())
        .ok_or_else(malformed)?;
    let (Some(user), Some(secret)) = (answer.get("Username"), answer.get("Secret")) else {
        return Err(malformed());
    };
    let empty = Value::String(String::new());
    if *user == empty && *secret == empty {
        return Ok(None);
    }
    Ok(Some((user.clone(), secret.clone())))
}

/// The credentials for `repository`'s registry in the first config file of `paths` that
/// exists. The credential helper the config names for the registry is asked first, the
/// static `auths` entry used when it has nothing. `search_path` is the `PATH` to find the
/// helper on (`None`: `PATH` unset). An error where docker-py raises (an `auths` entry that
/// is not an object, an `auth` that is not base64 of `user:password`, a bad repository
/// name, a config that is JSON but not an object, a helper that fails).
pub async fn lookup(
    paths: &[PathBuf],
    repository: &str,
    search_path: Option<&OsStr>,
) -> Result<Lookup, AuthError> {
    let registry = registry_of(repository)?;
    let Some(path) = paths.iter().find(|p| p.exists()) else {
        return Ok(Lookup::NoAuth);
    };
    // Unreadable or not JSON: docker-py tries its legacy parser, which is not ported.
    let Ok(text) = std::fs::read_to_string(path) else {
        return Ok(Lookup::NoAuth);
    };
    let Ok(cfg) = serde_json::from_str::<Value>(&text) else {
        return Ok(Lookup::NoAuth);
    };
    let Value::Object(cfg) = cfg else {
        return Err(AuthError::Config(format!(
            "docker config {}: not a JSON object",
            path.display()
        )));
    };
    let creds_store = truthy(cfg.get("credsStore"));
    let helpers = cfg.get("credHelpers").filter(|v| truthy(Some(v)));
    let auths = match cfg.get("auths").filter(|v| truthy(Some(v))) {
        Some(Value::Object(entries)) => parse_auth(entries, true)?,
        Some(_) => {
            return Err(AuthError::Config(format!(
                "docker config {}: auths is not an object",
                path.display()
            )))
        }
        None if !creds_store && helpers.is_none() => parse_auth(&cfg, false)?,
        None => Map::new(),
    };
    if creds_store || helpers.is_some() {
        let key = if registry == INDEX_NAME {
            INDEX_URL
        } else {
            registry.as_str()
        };
        let by_registry = match helpers {
            Some(Value::Object(h)) => h.get(key).filter(|v| truthy(Some(v))),
            Some(_) => {
                return Err(AuthError::Config(format!(
                    "docker config {}: credHelpers is not an object",
                    path.display()
                )))
            }
            None => None,
        };
        let name = by_registry.or(cfg.get("credsStore").filter(|v| truthy(Some(v))));
        if let Some(name) = name {
            let Some(name) = name.as_str() else {
                return Err(AuthError::Config(format!(
                    "docker config {}: the credential helper for {key} is not a string",
                    path.display()
                )));
            };
            if let Some((user, secret)) = helper_get(name, key, search_path).await? {
                let mut out = Map::new();
                out.insert("ServerAddress".into(), Value::String(key.to_string()));
                if user == Value::String("<token>".into()) {
                    out.insert("IdentityToken".into(), secret);
                } else {
                    out.insert("Username".into(), user);
                    out.insert("Password".into(), secret);
                }
                let mut json = String::new();
                py_json(&Value::Object(out), &mut json);
                return Ok(Lookup::Header(b64encode_urlsafe(json.as_bytes())));
            }
        }
    }
    let conf = auths.get(&registry).or_else(|| {
        auths
            .iter()
            .find(|(key, _)| index_name(key) == registry)
            .map(|(_, conf)| conf)
    });
    Ok(match conf {
        Some(Value::Object(c)) if !c.is_empty() => {
            let mut json = String::new();
            py_json(&Value::Object(c.clone()), &mut json);
            Lookup::Header(b64encode_urlsafe(json.as_bytes()))
        }
        _ => Lookup::NoAuth,
    })
}

/// [`lookup`] for a pull of `repository` (the image without its tag): the header to send,
/// if any. `helper_path` is the `PATH` to find credential helpers on; `None` reads the
/// process's `PATH` now.
pub async fn header_for(
    paths: &[PathBuf],
    helper_path: Option<&OsStr>,
    repository: &str,
) -> Result<Option<String>, AuthError> {
    let env_path: Option<OsString> = match helper_path {
        Some(_) => None,
        None => std::env::var_os("PATH"),
    };
    let search = helper_path.or(env_path.as_deref());
    Ok(match lookup(paths, repository, search).await? {
        Lookup::NoAuth => None,
        Lookup::Header(h) => Some(h),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::ffi::OsStr;
    use std::fs;

    fn b64(s: &str) -> String {
        // Standard alphabet with padding, for building configs.
        const A: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let b = s.as_bytes();
        let mut out = String::new();
        for chunk in b.chunks(3) {
            let n = chunk.len();
            let v = (chunk[0] as u32) << 16
                | (*chunk.get(1).unwrap_or(&0) as u32) << 8
                | *chunk.get(2).unwrap_or(&0) as u32;
            for i in 0..4 {
                if i <= n {
                    out.push(A[(v >> (18 - 6 * i) & 63) as usize] as char);
                } else {
                    out.push('=');
                }
            }
        }
        out
    }

    /// A config file holding `cfg`; returns the dir (kept alive) and the paths to search.
    fn config(cfg: &Value) -> (tempfile::TempDir, Vec<PathBuf>) {
        let d = tempfile::tempdir().unwrap();
        let p = d.path().join("config.json");
        fs::write(&p, cfg.to_string()).unwrap();
        (d, vec![p])
    }

    async fn look(cfg: &Value, repo: &str) -> Result<Lookup, AuthError> {
        let (_d, paths) = config(cfg);
        lookup(&paths, repo, None).await
    }

    fn header(v: &str) -> Result<Lookup, AuthError> {
        Ok(Lookup::Header(v.to_string()))
    }

    #[test]
    fn config_paths_follow_docker_py() {
        assert_eq!(
            config_paths(Some("/cfg"), Some("/home/u")),
            [
                PathBuf::from("/cfg/config.json"),
                PathBuf::from("/home/u/.docker/config.json"),
                PathBuf::from("/home/u/.dockercfg"),
            ]
        );
        assert_eq!(
            config_paths(Some(""), Some("/h")),
            [
                PathBuf::from("/h/.docker/config.json"),
                PathBuf::from("/h/.dockercfg")
            ]
        );
        assert_eq!(config_paths(None, None), Vec::<PathBuf>::new());
    }

    #[test]
    fn registry_names_resolve_like_docker_py() {
        for (repo, reg) in [
            ("vllm/vllm-openai", "docker.io"),
            ("ubuntu", "docker.io"),
            ("registry.example.com/team/engine", "registry.example.com"),
            ("ghcr.io/ggml-org/llama.cpp", "ghcr.io"),
            ("localhost/x", "localhost"),
            ("localhost:5000/x", "localhost:5000"),
            ("index.docker.io/library/x", "docker.io"),
        ] {
            assert_eq!(registry_of(repo).as_deref(), Ok(reg), "{repo}");
        }
        assert!(registry_of("https://r.io/x").is_err());
        assert!(registry_of("-bad.io/x").is_err());
        assert!(registry_of("bad.io-/x").is_err());
    }

    #[tokio::test]
    async fn the_golden_case_header_is_byte_identical() {
        // tests/fixtures/docker_driver/cases/spawn_pull_with_auth.json, recorded from docker-py.
        let cfg = json!({"auths": {
            "https://index.docker.io/v1/": {"auth": b64("hub-user:hub-pass")},
            "https://registry.example.com": {"auth": b64("golden-user:golden-pass")},
        }});
        assert_eq!(
            look(&cfg, "registry.example.com/team/engine").await,
            header("eyJ1c2VybmFtZSI6ICJnb2xkZW4tdXNlciIsICJwYXNzd29yZCI6ICJnb2xkZW4tcGFzcyIsICJlbWFpbCI6IG51bGwsICJzZXJ2ZXJhZGRyZXNzIjogImh0dHBzOi8vcmVnaXN0cnkuZXhhbXBsZS5jb20ifQ==")
        );
        // The hub alias: a hub image finds the index.docker.io key.
        assert_eq!(
            look(&cfg, "vllm/vllm-openai").await,
            header("eyJ1c2VybmFtZSI6ICJodWItdXNlciIsICJwYXNzd29yZCI6ICJodWItcGFzcyIsICJlbWFpbCI6IG51bGwsICJzZXJ2ZXJhZGRyZXNzIjogImh0dHBzOi8vaW5kZXguZG9ja2VyLmlvL3YxLyJ9")
        );
        assert_eq!(look(&cfg, "ghcr.io/x/y").await, Ok(Lookup::NoAuth));
    }

    #[tokio::test]
    async fn entries_encode_like_docker_py() {
        // Values computed with docker-py 7.1.0's auth.load_config/resolve_authconfig/encode_header.
        let exact =
            json!({"auths": {"docker.io": {"auth": b64("u:p:with:colons"), "email": "a@b.c"}}});
        assert_eq!(
            look(&exact, "ubuntu").await,
            header("eyJ1c2VybmFtZSI6ICJ1IiwgInBhc3N3b3JkIjogInA6d2l0aDpjb2xvbnMiLCAiZW1haWwiOiAiYUBiLmMiLCAic2VydmVyYWRkcmVzcyI6ICJkb2NrZXIuaW8ifQ==")
        );
        let token = json!({"auths": {"registry.example.com": {"identitytoken": "tok-\u{e9}", "auth": "ignored"}}});
        assert_eq!(
            look(&token, "registry.example.com/team/x").await,
            header("eyJJZGVudGl0eVRva2VuIjogInRvay1cdTAwZTkifQ==")
        );
        let auth_only = json!({"registry.example.com": {"auth": b64("a:b")}});
        assert_eq!(
            look(&auth_only, "registry.example.com/x").await,
            header("eyJ1c2VybmFtZSI6ICJhIiwgInBhc3N3b3JkIjogImIiLCAiZW1haWwiOiBudWxsLCAic2VydmVyYWRkcmVzcyI6ICJyZWdpc3RyeS5leGFtcGxlLmNvbSJ9")
        );
        let port = json!({"auths": {"http://localhost:5000/v2/": {"auth": b64("l:p")}}});
        assert_eq!(
            look(&port, "localhost:5000/x").await,
            header("eyJ1c2VybmFtZSI6ICJsIiwgInBhc3N3b3JkIjogInAiLCAiZW1haWwiOiBudWxsLCAic2VydmVyYWRkcmVzcyI6ICJodHRwOi8vbG9jYWxob3N0OjUwMDAvdjIvIn0=")
        );
    }

    #[tokio::test]
    async fn no_credentials_mean_no_header() {
        let empty_entry = json!({"auths": {"registry.example.com": {}}});
        assert_eq!(
            look(&empty_entry, "registry.example.com/x").await,
            Ok(Lookup::NoAuth)
        );
        assert_eq!(look(&json!({}), "x").await, Ok(Lookup::NoAuth));
        assert_eq!(lookup(&[], "x", None).await, Ok(Lookup::NoAuth));
        // Not JSON: docker-py's legacy parser finds nothing in it either.
        let d = tempfile::tempdir().unwrap();
        let p = d.path().join("config.json");
        fs::write(&p, "not json").unwrap();
        assert_eq!(lookup(&[p], "x", None).await, Ok(Lookup::NoAuth));
    }

    #[tokio::test]
    async fn the_first_existing_file_wins() {
        let d = tempfile::tempdir().unwrap();
        let missing = d.path().join("nope/config.json");
        let home = d.path().join("config.json");
        fs::write(
            &home,
            json!({"auths": {"r.io": {"auth": b64("a:b")}}}).to_string(),
        )
        .unwrap();
        assert!(matches!(
            lookup(&[missing, home.clone()], "r.io/x", None).await,
            Ok(Lookup::Header(_))
        ));
        // A legacy .dockercfg found first: no header (its format is not ported).
        let legacy = d.path().join(".dockercfg");
        fs::write(&legacy, "auth = YTpi\nemail = a@b.c\n").unwrap();
        assert_eq!(
            lookup(&[legacy, home], "r.io/x", None).await,
            Ok(Lookup::NoAuth)
        );
    }

    /// A helper program `docker-credential-<name>` in `dir`: `#!/bin/sh` and `body`.
    fn helper(dir: &Path, name: &str, body: &str) {
        use std::os::unix::fs::PermissionsExt;
        let p = dir.join(format!("docker-credential-{name}"));
        fs::write(&p, format!("#!/bin/sh\n{body}\n")).unwrap();
        fs::set_permissions(&p, fs::Permissions::from_mode(0o755)).unwrap();
    }

    /// The header for `repo` under `cfg` with the helpers of `dir` on the search path.
    async fn with_helpers(cfg: &Value, repo: &str, dir: &Path) -> Result<Lookup, AuthError> {
        let (_d, paths) = config(cfg);
        lookup(&paths, repo, Some(dir.as_os_str())).await
    }

    fn store_err(msg: &str) -> Result<Lookup, AuthError> {
        Err(AuthError::Store(format!(
            "Credentials store error: StoreError({msg})"
        )))
    }

    const ASK_AND_ANSWER: &str =
        "cat > \"$(dirname \"$0\")/asked\"; printf '{\"Username\":\"hu\",\"Secret\":\"hs\"}'";
    const HU_HS: &str = "eyJTZXJ2ZXJBZGRyZXNzIjogInJlZ2lzdHJ5LmV4YW1wbGUuY29tIiwgIlVzZXJuYW1lIjogImh1IiwgIlBhc3N3b3JkIjogImhzIn0=";

    #[tokio::test]
    async fn a_helper_answer_becomes_the_header() {
        let d = tempfile::tempdir().unwrap();
        helper(d.path(), "t", ASK_AND_ANSWER);
        let cfg = json!({"credHelpers": {"registry.example.com": "t"}});
        assert_eq!(
            with_helpers(&cfg, "registry.example.com/team/x", d.path()).await,
            header(HU_HS)
        );
        assert_eq!(
            fs::read_to_string(d.path().join("asked")).unwrap(),
            "registry.example.com"
        );
    }

    #[tokio::test]
    async fn the_hub_is_asked_by_index_url_and_tokens_are_identity_tokens() {
        let d = tempfile::tempdir().unwrap();
        helper(
            d.path(),
            "t",
            "cat > \"$(dirname \"$0\")/asked\"; printf '{\"Username\":\"<token>\",\"Secret\":\"tok\"}'",
        );
        let cfg = json!({"credsStore": "t"});
        assert_eq!(
            with_helpers(&cfg, "vllm/x", d.path()).await,
            header("eyJTZXJ2ZXJBZGRyZXNzIjogImh0dHBzOi8vaW5kZXguZG9ja2VyLmlvL3YxLyIsICJJZGVudGl0eVRva2VuIjogInRvayJ9")
        );
        assert_eq!(
            fs::read_to_string(d.path().join("asked")).unwrap(),
            "https://index.docker.io/v1/"
        );
    }

    #[tokio::test]
    async fn the_helper_is_asked_before_the_static_entry() {
        let d = tempfile::tempdir().unwrap();
        helper(d.path(), "t", ASK_AND_ANSWER);
        let cfg = json!({"credsStore": "t", "auths": {"r.io": {"auth": b64("s:p")}}});
        let Ok(Lookup::Header(h)) = with_helpers(&cfg, "r.io/x", d.path()).await else {
            panic!("no header");
        };
        let json: Value =
            serde_json::from_slice(&b64decode(&h.replace('-', "+").replace('_', "/")).unwrap())
                .unwrap();
        assert_eq!(
            json,
            json!({"ServerAddress": "r.io", "Username": "hu", "Password": "hs"})
        );
    }

    #[tokio::test]
    async fn not_found_falls_back_to_the_static_entry() {
        const STATIC: &str = "eyJ1c2VybmFtZSI6ICJzIiwgInBhc3N3b3JkIjogInAiLCAiZW1haWwiOiBudWxsLCAic2VydmVyYWRkcmVzcyI6ICJyLmlvIn0=";
        let with_static = json!({"credsStore": "t", "auths": {"r.io": {"auth": b64("s:p")}}});
        let without = json!({"credsStore": "t"});
        for body in [
            "echo \"credentials not found in native keychain\"; exit 1",
            "printf '{\"Username\":\"\",\"Secret\":\"\"}'",
        ] {
            let d = tempfile::tempdir().unwrap();
            helper(d.path(), "t", body);
            assert_eq!(
                with_helpers(&with_static, "r.io/x", d.path()).await,
                header(STATIC)
            );
            assert_eq!(
                with_helpers(&without, "r.io/x", d.path()).await,
                Ok(Lookup::NoAuth)
            );
        }
        // An empty username with a secret is credentials.
        let d = tempfile::tempdir().unwrap();
        helper(
            d.path(),
            "t",
            "printf '{\"Username\":\"\",\"Secret\":\"x\"}'",
        );
        assert_eq!(
            with_helpers(&with_static, "r.io/x", d.path()).await,
            header(
                "eyJTZXJ2ZXJBZGRyZXNzIjogInIuaW8iLCAiVXNlcm5hbWUiOiAiIiwgIlBhc3N3b3JkIjogIngifQ=="
            )
        );
    }

    #[tokio::test]
    async fn a_helper_for_another_registry_leaves_the_static_entry() {
        let d = tempfile::tempdir().unwrap();
        helper(d.path(), "t", ASK_AND_ANSWER);
        let cfg = json!({
            "credHelpers": {"r.io": "t"},
            "auths": {"docker.io": {"auth": b64("a:b")}},
        });
        assert!(matches!(
            with_helpers(&cfg, "vllm/x", d.path()).await,
            Ok(Lookup::Header(_))
        ));
        assert!(!d.path().join("asked").exists());
        // An empty credHelpers entry falls through to credsStore.
        let cfg = json!({"credHelpers": {"r.io": ""}, "credsStore": "t"});
        assert!(matches!(
            with_helpers(&cfg, "r.io/x", d.path()).await,
            Ok(Lookup::Header(_))
        ));
        assert_eq!(fs::read_to_string(d.path().join("asked")).unwrap(), "r.io");
    }

    #[tokio::test]
    async fn a_missing_helper_fails_like_docker_py() {
        let d = tempfile::tempdir().unwrap();
        let cfg = json!({"credsStore": "nope"});
        let msg = "'docker-credential-nope not installed or not available in PATH'";
        assert_eq!(with_helpers(&cfg, "r.io/x", d.path()).await, store_err(msg));
        assert_eq!(
            with_helpers(&cfg, "r.io/x", Path::new("")).await,
            store_err(msg)
        );
    }

    #[tokio::test]
    async fn a_failing_helper_fails_like_docker_py() {
        let d = tempfile::tempdir().unwrap();
        helper(d.path(), "t", "echo boom; exit 1");
        let cfg = json!({"credsStore": "t"});
        assert_eq!(
            with_helpers(&cfg, "r.io/x", d.path()).await,
            store_err("'Credentials store docker-credential-t exited with \"boom\\n\".'")
        );
    }

    #[tokio::test]
    async fn a_malformed_answer_never_echoes_stdout() {
        let cfg = json!({"credsStore": "t"});
        for body in [
            "printf 's3cret-not-json'",
            "printf '[]'",
            "printf '{\"Username\":\"u\"}'",
        ] {
            let d = tempfile::tempdir().unwrap();
            helper(d.path(), "t", body);
            let got = with_helpers(&cfg, "r.io/x", d.path()).await;
            assert_eq!(
                got,
                store_err("'docker-credential-t did not answer with credentials'")
            );
            assert!(!format!("{got:?}").contains("s3cret"));
        }
    }

    #[tokio::test]
    async fn a_helper_that_ignores_stdin_still_answers() {
        let d = tempfile::tempdir().unwrap();
        helper(
            d.path(),
            "t",
            "exec printf '{\"Username\":\"hu\",\"Secret\":\"hs\"}'",
        );
        let cfg = json!({"credHelpers": {"registry.example.com": "t"}});
        assert_eq!(
            with_helpers(&cfg, "registry.example.com/x", d.path()).await,
            header(HU_HS)
        );
    }

    #[test]
    fn py_repr_matches_python() {
        assert_eq!(
            py_repr("Credentials store docker-credential-t exited with \"boom\n\"."),
            "'Credentials store docker-credential-t exited with \"boom\\n\".'"
        );
        assert_eq!(py_repr("it's \"x\""), "'it\\'s \"x\"'");
        assert_eq!(py_repr("it's"), "\"it's\"");
        assert_eq!(
            py_repr("a\u{0}\u{7f}\u{a0}\u{ad}é\u{2028}b"),
            "'a\\x00\\x7f\\xa0\\xadé\\u2028b'"
        );
    }

    #[test]
    fn which_follows_shutil() {
        use std::os::unix::fs::PermissionsExt;
        let a = tempfile::tempdir().unwrap();
        let b = tempfile::tempdir().unwrap();
        let c = tempfile::tempdir().unwrap();
        // a: not executable; b: a directory; c: the real one.
        fs::write(a.path().join("docker-credential-t"), "x").unwrap();
        fs::set_permissions(
            a.path().join("docker-credential-t"),
            fs::Permissions::from_mode(0o644),
        )
        .unwrap();
        fs::create_dir(b.path().join("docker-credential-t")).unwrap();
        helper(c.path(), "t", "true");
        let path = std::env::join_paths([a.path(), b.path(), c.path()]).unwrap();
        assert_eq!(
            which("docker-credential-t", Some(&path)),
            Some(c.path().join("docker-credential-t"))
        );
        assert_eq!(
            which("docker-credential-t", Some(a.path().as_os_str())),
            None
        );
        assert_eq!(which("sh", None), Some(PathBuf::from("/bin/sh")));
        assert_eq!(which("sh", Some(OsStr::new(""))), None);
    }

    #[tokio::test]
    async fn broken_helper_config_is_an_error() {
        let got = look(&json!({"credHelpers": ["x"]}), "r.io/x").await;
        assert!(
            matches!(&got, Err(AuthError::Config(m)) if m.contains("credHelpers is not an object")),
            "{got:?}"
        );
        let got = look(&json!({"credsStore": 5}), "r.io/x").await;
        assert!(
            matches!(&got, Err(AuthError::Config(m)) if m.contains("the credential helper for r.io is not a string")),
            "{got:?}"
        );
    }

    #[tokio::test]
    async fn broken_entries_are_errors_like_docker_py() {
        for cfg in [
            json!({"auths": {"r.io": "not an object"}}),
            json!({"auths": {"r.io": {"auth": b64("no-colon")}}}),
            json!({"auths": {"r.io": {"auth": "!!!"}}}),
            json!({"auths": {"r.io": {"auth": 5}}}),
        ] {
            assert!(look(&cfg, "r.io/x").await.is_err(), "{cfg}");
        }
        // Outside `auths` (the auth-only fallback) a bad entry means "no config" instead.
        assert_eq!(
            look(&json!({"r.io": "x"}), "r.io/x").await,
            Ok(Lookup::NoAuth)
        );
    }
}
