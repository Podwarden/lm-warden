//! The `X-Registry-Auth` header for a pull, from the docker config as docker-py 7.1.0's
//! `docker/auth.py` finds it (`get_config_header` → `load_config` → `resolve_authconfig` →
//! `encode_header`), for static `auths` entries only.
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
//! - **Credential helpers** (`credsStore`, or a `credHelpers` entry for the registry): not
//!   run. As in docker-py when the helper has nothing for the registry, a static `auths`
//!   entry for it is used; without one, [`Lookup::Helper`], and the caller sends no header
//!   (see [`header_for`]). docker-py does run the helper binary, and when it is missing
//!   (`docker-credential-<name>` not on `PATH`) raises `StoreError` and fails the pull;
//!   `lmw` never runs one, so it pulls with the static entry or anonymously instead.
//! - **The header:** the urlsafe base64 (padded) of the entry as Python's `json.dumps`
//!   writes it (`", "` and `": "` separators, non-ASCII as `\uXXXX`), byte for byte.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

use serde_json::{Map, Value};

use crate::engine::say;

/// docker-py's `INDEX_NAME`.
const INDEX_NAME: &str = "docker.io";
/// docker-py's `INDEX_URL`, the key credential helpers know the hub by.
const INDEX_URL: &str = "https://index.docker.io/v1/";

/// What the docker config says about a registry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Lookup {
    /// No credentials for it (or no config): pull without the header.
    NoAuth,
    /// The `X-Registry-Auth` value.
    Header(String),
    /// A credential helper holds them; `lmw` does not run helpers.
    Helper,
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

/// The credentials for `repository`'s registry in the first config file of `paths` that
/// exists. An error where docker-py raises (an `auths` entry that is not an object, an
/// `auth` that is not base64 of `user:password`, a bad repository name, a config that is
/// JSON but not an object).
pub fn lookup(paths: &[PathBuf], repository: &str) -> Result<Lookup, String> {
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
        return Err(format!(
            "docker config {}: not a JSON object",
            path.display()
        ));
    };
    let creds_store = truthy(cfg.get("credsStore"));
    let helpers = cfg.get("credHelpers").filter(|v| truthy(Some(v)));
    let auths = match cfg.get("auths").filter(|v| truthy(Some(v))) {
        Some(Value::Object(entries)) => parse_auth(entries, true)?,
        Some(_) => {
            return Err(format!(
                "docker config {}: auths is not an object",
                path.display()
            ))
        }
        None if !creds_store && helpers.is_none() => parse_auth(&cfg, false)?,
        None => Map::new(),
    };
    let conf = auths.get(&registry).or_else(|| {
        auths
            .iter()
            .find(|(key, _)| index_name(key) == registry)
            .map(|(_, conf)| conf)
    });
    let found = match conf {
        Some(Value::Object(c)) if !c.is_empty() => {
            let mut json = String::new();
            py_json(&Value::Object(c.clone()), &mut json);
            Lookup::Header(b64encode_urlsafe(json.as_bytes()))
        }
        _ => Lookup::NoAuth,
    };
    if found == Lookup::NoAuth && (creds_store || helpers.is_some()) {
        let key = if registry == INDEX_NAME {
            INDEX_URL
        } else {
            registry.as_str()
        };
        let helper = helpers
            .and_then(|h| h.as_object())
            .is_some_and(|h| truthy(h.get(key)));
        // docker-py asks the helper first and falls back to `auths` when it has nothing
        // (`CredentialsNotFound`). lmw runs no helper, so it takes the static entry when there
        // is one (above) and only otherwise reports the helper. Unlike docker-py, a helper
        // binary missing from `PATH` (`StoreError`, the pull fails) changes nothing here.
        if helper || creds_store {
            return Ok(Lookup::Helper);
        }
    }
    Ok(found)
}

static HELPER_NOTED: AtomicBool = AtomicBool::new(false);

/// [`lookup`] for a pull of `repository` (the image without its tag): the header to send,
/// if any. A credential helper with no static entry prints, once per process, that helpers
/// are not run.
pub fn header_for(paths: &[PathBuf], repository: &str) -> Result<Option<String>, String> {
    match lookup(paths, repository)? {
        Lookup::NoAuth => Ok(None),
        Lookup::Header(h) => Ok(Some(h)),
        Lookup::Helper => {
            if !HELPER_NOTED.swap(true, Ordering::Relaxed) {
                say(HELPER_NOTE.to_string());
            }
            Ok(None)
        }
    }
}

/// What `lmw` prints (once) when the docker config names a credential helper for a pull.
const HELPER_NOTE: &str = "docker credential helpers are not run: pulls are anonymous unless the docker config has a static auths entry; for a private image pre-pull it or set VW_ENGINE_SPAWN=python";

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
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

    fn look(cfg: &Value, repo: &str) -> Result<Lookup, String> {
        let (_d, paths) = config(cfg);
        lookup(&paths, repo)
    }

    fn header(v: &str) -> Result<Lookup, String> {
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

    #[test]
    fn the_golden_case_header_is_byte_identical() {
        // tests/fixtures/docker_driver/cases/spawn_pull_with_auth.json, recorded from docker-py.
        let cfg = json!({"auths": {
            "https://index.docker.io/v1/": {"auth": b64("hub-user:hub-pass")},
            "https://registry.example.com": {"auth": b64("golden-user:golden-pass")},
        }});
        assert_eq!(
            look(&cfg, "registry.example.com/team/engine"),
            header("eyJ1c2VybmFtZSI6ICJnb2xkZW4tdXNlciIsICJwYXNzd29yZCI6ICJnb2xkZW4tcGFzcyIsICJlbWFpbCI6IG51bGwsICJzZXJ2ZXJhZGRyZXNzIjogImh0dHBzOi8vcmVnaXN0cnkuZXhhbXBsZS5jb20ifQ==")
        );
        // The hub alias: a hub image finds the index.docker.io key.
        assert_eq!(
            look(&cfg, "vllm/vllm-openai"),
            header("eyJ1c2VybmFtZSI6ICJodWItdXNlciIsICJwYXNzd29yZCI6ICJodWItcGFzcyIsICJlbWFpbCI6IG51bGwsICJzZXJ2ZXJhZGRyZXNzIjogImh0dHBzOi8vaW5kZXguZG9ja2VyLmlvL3YxLyJ9")
        );
        assert_eq!(look(&cfg, "ghcr.io/x/y"), Ok(Lookup::NoAuth));
    }

    #[test]
    fn entries_encode_like_docker_py() {
        // Values computed with docker-py 7.1.0's auth.load_config/resolve_authconfig/encode_header.
        let exact =
            json!({"auths": {"docker.io": {"auth": b64("u:p:with:colons"), "email": "a@b.c"}}});
        assert_eq!(
            look(&exact, "ubuntu"),
            header("eyJ1c2VybmFtZSI6ICJ1IiwgInBhc3N3b3JkIjogInA6d2l0aDpjb2xvbnMiLCAiZW1haWwiOiAiYUBiLmMiLCAic2VydmVyYWRkcmVzcyI6ICJkb2NrZXIuaW8ifQ==")
        );
        let token = json!({"auths": {"registry.example.com": {"identitytoken": "tok-\u{e9}", "auth": "ignored"}}});
        assert_eq!(
            look(&token, "registry.example.com/team/x"),
            header("eyJJZGVudGl0eVRva2VuIjogInRvay1cdTAwZTkifQ==")
        );
        let auth_only = json!({"registry.example.com": {"auth": b64("a:b")}});
        assert_eq!(
            look(&auth_only, "registry.example.com/x"),
            header("eyJ1c2VybmFtZSI6ICJhIiwgInBhc3N3b3JkIjogImIiLCAiZW1haWwiOiBudWxsLCAic2VydmVyYWRkcmVzcyI6ICJyZWdpc3RyeS5leGFtcGxlLmNvbSJ9")
        );
        let port = json!({"auths": {"http://localhost:5000/v2/": {"auth": b64("l:p")}}});
        assert_eq!(
            look(&port, "localhost:5000/x"),
            header("eyJ1c2VybmFtZSI6ICJsIiwgInBhc3N3b3JkIjogInAiLCAiZW1haWwiOiBudWxsLCAic2VydmVyYWRkcmVzcyI6ICJodHRwOi8vbG9jYWxob3N0OjUwMDAvdjIvIn0=")
        );
    }

    #[test]
    fn no_credentials_mean_no_header() {
        let empty_entry = json!({"auths": {"registry.example.com": {}}});
        assert_eq!(
            look(&empty_entry, "registry.example.com/x"),
            Ok(Lookup::NoAuth)
        );
        assert_eq!(look(&json!({}), "x"), Ok(Lookup::NoAuth));
        assert_eq!(lookup(&[], "x"), Ok(Lookup::NoAuth));
        // Not JSON: docker-py's legacy parser finds nothing in it either.
        let d = tempfile::tempdir().unwrap();
        let p = d.path().join("config.json");
        fs::write(&p, "not json").unwrap();
        assert_eq!(lookup(&[p], "x"), Ok(Lookup::NoAuth));
    }

    #[test]
    fn the_first_existing_file_wins() {
        let d = tempfile::tempdir().unwrap();
        let missing = d.path().join("nope/config.json");
        let home = d.path().join("config.json");
        fs::write(
            &home,
            json!({"auths": {"r.io": {"auth": b64("a:b")}}}).to_string(),
        )
        .unwrap();
        assert!(matches!(
            lookup(&[missing, home.clone()], "r.io/x"),
            Ok(Lookup::Header(_))
        ));
        // A legacy .dockercfg found first: no header (its format is not ported).
        let legacy = d.path().join(".dockercfg");
        fs::write(&legacy, "auth = YTpi\nemail = a@b.c\n").unwrap();
        assert_eq!(lookup(&[legacy, home], "r.io/x"), Ok(Lookup::NoAuth));
    }

    #[test]
    fn credential_helpers_are_not_run() {
        let store = json!({"credsStore": "desktop", "auths": {"q.io": {"auth": b64("a:b")}}});
        assert_eq!(look(&store, "r.io/x"), Ok(Lookup::Helper));
        let helpers = json!({
            "credHelpers": {"r.io": "ecr-login"},
            "auths": {"docker.io": {"auth": b64("a:b")}},
        });
        assert_eq!(look(&helpers, "r.io/x"), Ok(Lookup::Helper));
        // A helper for another registry leaves the static entry in force.
        assert!(matches!(look(&helpers, "vllm/x"), Ok(Lookup::Header(_))));
        // The hub's helper is keyed by INDEX_URL, as docker-py looks it up.
        let hub = json!({"credHelpers": {"https://index.docker.io/v1/": "h"}});
        assert_eq!(look(&hub, "vllm/x"), Ok(Lookup::Helper));
    }

    #[test]
    fn a_helper_falls_back_to_the_static_entry() {
        // docker-py's resolve_authconfig: when the helper yields nothing it reads `auths`;
        // lmw runs no helper, so a static entry for the registry is what it sends. Values
        // from docker-py 7.1.0 with its Store raising CredentialsNotFound.
        let store = json!({"credsStore": "desktop", "auths": {"r.io": {"auth": b64("s:p")}}});
        assert_eq!(
            look(&store, "r.io/x"),
            header("eyJ1c2VybmFtZSI6ICJzIiwgInBhc3N3b3JkIjogInAiLCAiZW1haWwiOiBudWxsLCAic2VydmVyYWRkcmVzcyI6ICJyLmlvIn0=")
        );
        let helpers = json!({
            "credHelpers": {"r.io": "ecr-login"},
            "auths": {"r.io": {"auth": b64("h:p")}},
        });
        assert_eq!(
            look(&helpers, "r.io/x"),
            header("eyJ1c2VybmFtZSI6ICJoIiwgInBhc3N3b3JkIjogInAiLCAiZW1haWwiOiBudWxsLCAic2VydmVyYWRkcmVzcyI6ICJyLmlvIn0=")
        );
        // And no note is printed for it.
        let (_d, paths) = config(&store);
        crate::engine::capture::take();
        assert!(matches!(header_for(&paths, "r.io/x"), Ok(Some(_))));
        assert_eq!(crate::engine::capture::take(), Vec::<String>::new());
        // An empty static entry (helper-managed, `{}`) is no credentials: still Helper.
        let empty = json!({"credsStore": "desktop", "auths": {"r.io": {}}});
        assert_eq!(look(&empty, "r.io/x"), Ok(Lookup::Helper));
    }

    #[test]
    fn a_helper_is_noted_once() {
        let (_d, paths) = config(&json!({"credsStore": "desktop"}));
        crate::engine::capture::take();
        assert_eq!(header_for(&paths, "r.io/x"), Ok(None));
        assert_eq!(header_for(&paths, "r.io/x"), Ok(None));
        let lines = crate::engine::capture::take();
        assert!(lines.len() <= 1, "{lines:?}");
        if let Some(l) = lines.first() {
            assert_eq!(
                l,
                "docker credential helpers are not run: pulls are anonymous unless the docker config has a static auths entry; for a private image pre-pull it or set VW_ENGINE_SPAWN=python"
            );
        }
    }

    #[test]
    fn broken_entries_are_errors_like_docker_py() {
        for cfg in [
            json!({"auths": {"r.io": "not an object"}}),
            json!({"auths": {"r.io": {"auth": b64("no-colon")}}}),
            json!({"auths": {"r.io": {"auth": "!!!"}}}),
            json!({"auths": {"r.io": {"auth": 5}}}),
        ] {
            assert!(look(&cfg, "r.io/x").is_err(), "{cfg}");
        }
        // Outside `auths` (the auth-only fallback) a bad entry means "no config" instead.
        assert_eq!(look(&json!({"r.io": "x"}), "r.io/x"), Ok(Lookup::NoAuth));
    }
}
