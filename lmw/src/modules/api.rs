//! The module registry on the internal API: what Python asks instead of reading manifests
//! itself.
//!
//! | Call | 200 body |
//! |---|---|
//! | `GET {PREFIX}/modules` | `{"content_hash", "generation", "instance", "allow_unsigned", "revocation", "valid": [...], "invalid": [...]}` |
//! | `POST {PREFIX}/modules/rescan` | the same body, after reading both roots again |
//! | `POST {PREFIX}/modules/{id}/validate-settings[?version=<semver>]` (`{"engine_settings"}`) | `{"engine_settings": <defaults filled>}` |
//! | `POST {PREFIX}/modules/{id}/plan[?version=<semver>]` (`{"context", "engine_settings", "model_settings"?}`) | `{"argv", "env", "image"}` |
//!
//! `valid` has one entry per (id, version), ordered by id, then newest version first:
//! `id`, `display_name`, `version`, `prerelease`, `source` (`bundled` or `data`),
//! `content_hash` (`sha256:<hex>` of the `engine.toml` bytes), `launch` (`template` or
//! `behaviour:<name>`), `form` (`folder` or `image` for a template, else null),
//! `capabilities`, `settings`, `behaviours`, `metrics` (the dialect), and `trust`:
//!
//! | `trust` key | value |
//! |---|---|
//! | `state` | `bundled` (bundled root), `signed` (data root, valid `engine.sig`) or `unsigned` (data root, no `engine.sig`, allowed by `VW_MODULES_ALLOW_UNSIGNED=1`) |
//! | `key_id` | the signing key's id as 16 lowercase hex characters, or null unless `signed` |
//! | `key_name` | the signing key's name, or null unless `signed` |
//!
//! `allow_unsigned` is `VW_MODULES_ALLOW_UNSIGNED`.
//!
//! `revocation` is the signed revocation list in force: `serial` (0 when there is none) and
//! `source` (`bundled` or `data`; `bundled` with serial 0 when there is no list). A module
//! version it names is refused with code `revoked` and the reason
//! `module <id> <version> is revoked: <why>`. A data-root list that is unsigned, badly signed,
//! signed by an unknown key or unparsable is ignored and shown in `invalid` with `dir` set to
//! the data root, no `id`, and code `bad_signature`, `unknown_key` or `parse_error`; a bundled
//! list that does not parse is shown the same way, with `dir` the bundled root.
//! `invalid` entries are `dir`, `id` (or null), `version` (the manifest's `module.version`, or
//! null when the manifest did not parse), `code` and `reason`. The signature codes are
//! `bad_signature` (malformed, unreadable, symlinked or not matching `engine.sig`; refused even
//! with `allow_unsigned`), `unknown_key` and `payload_mismatch` (a signed module without
//! `[payload]`, or a folder whose tree digest differs from `[payload]`).
//!
//! For cluster peers: the top-level `content_hash` is the value to compare. Equal on two
//! boxes means the same valid (id, version, manifest) set; the recipe is on
//! [`Registry::content_hash`]. `generation` is only a local hint that a rescan changed
//! something (two boxes' generations mean nothing to each other), and `instance` only tells a
//! peer that lmw restarted. An entry's `content_hash` is the sha256 of its `engine.toml`; for a
//! module with `[payload]` that manifest names the payload digest (checked at scan time), so
//! the hash covers the folder or image too. Without `[payload]` it covers the manifest only.
//!
//! The plan's `context` is `port`, `host`, `model_path`, `model_id`, `served_name`,
//! `gpu_indices` and `base_env` (keys from `BASE_ENV_KEYS` only). The rendered env is the
//! manifest's `[launch.env]`, then `base_env`, `CUDA_VISIBLE_DEVICES` (the GPU indices) and
//! `CUDA_DEVICE_ORDER=PCI_BUS_ID`, which a manifest cannot set.
//!
//! Without `?version`, the newest version without a prerelease is used; for an id with a
//! bundled module, the bundled one (a data version only when pinned). Errors: a version
//! that is not SemVer, a body or query that does not parse (unknown fields included), a
//! `model_settings` key that is not a reserved setting, `engine_settings` the manifest
//! refuses and a GPU or template failure are `422`; an id or version not held is `404`
//! (`unknown module`, `unknown module version`, or `no released version of this module; pin
//! a version` when only prereleases exist); a plan for a behaviour launch is
//! `409 {"detail": "launch is a behaviour", "behaviour"}`. A module with a folder
//! `[payload]` has its folder digest checked again at each plan (start, rescan and each load):
//! a folder that no longer matches, or cannot be digested, is
//! `422 {"detail", "code": "payload_mismatch", "reason"}` with the scan's reason text. Auth, the `404` for other paths
//! and the `405` shape are the internal router's and [`crate::engine::api::only`]'s.

use std::sync::{Arc, RwLock};

use axum::body::Bytes;
use axum::extract::Path;
use axum::http::{StatusCode, Uri};
use axum::response::Response;
use axum::routing::MethodFilter;
use axum::Router;
use semver::Version;
use serde::Deserialize;
use serde_json::{json, Map, Value};

use super::manifest::{Launch, Payload, RESERVED_SETTINGS};
use super::registry::{check_folder_payload, Module, Registry, Source, Trust};
use super::settings::{default_json, validate_settings, SettingError};
use super::template::{render, PlanContext};
use crate::engine::api::{only, parse_body, unprocessable};
use crate::internal::{detail, json_response, PREFIX};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ValidateRequest {
    engine_settings: Map<String, Value>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PlanRequest {
    context: PlanContext,
    engine_settings: Map<String, Value>,
    /// Only the reserved names: they come from model columns, not `engine_settings`.
    #[serde(default)]
    model_settings: Map<String, Value>,
}

type Shared = Arc<RwLock<Registry>>;

pub fn router(modules: Shared) -> Router {
    let r = modules.clone();
    let list = only(MethodFilter::GET, "GET", move || {
        let r = r.clone();
        async move { json_response(StatusCode::OK, &listing(&read(&r))) }
    });
    let r = modules.clone();
    let rescan = only(MethodFilter::POST, "POST", move || {
        let r = r.clone();
        async move { rescan_route(r).await }
    });
    let r = modules.clone();
    let validate = only(
        MethodFilter::POST,
        "POST",
        move |Path(id): Path<String>, uri: Uri, body: Bytes| {
            let r = r.clone();
            async move { validate_route(&r, &id, uri.query(), &body) }
        },
    );
    let r = modules;
    let plan = only(
        MethodFilter::POST,
        "POST",
        move |Path(id): Path<String>, uri: Uri, body: Bytes| {
            let r = r.clone();
            async move { plan_route(&r, &id, uri.query(), &body).await }
        },
    );
    Router::new()
        .route(&format!("{PREFIX}/modules"), list)
        .route(&format!("{PREFIX}/modules/rescan"), rescan)
        .route(
            &format!("{PREFIX}/modules/{{id}}/validate-settings"),
            validate,
        )
        .route(&format!("{PREFIX}/modules/{{id}}/plan"), plan)
}

fn read(r: &Shared) -> std::sync::RwLockReadGuard<'_, Registry> {
    r.read().unwrap_or_else(|e| e.into_inner())
}

/// Scans off the lock (it is filesystem I/O, on a blocking thread) and takes the write lock
/// only to swap the result in.
async fn rescan_route(r: Shared) -> Response {
    let (roots, host, keys, cache) = read(&r).scan_inputs();
    let scanned = tokio::task::spawn_blocking(move || {
        super::registry::scan_with(&roots, &host, &keys, &cache)
    })
    .await;
    let Ok(scanned) = scanned else {
        return detail(StatusCode::INTERNAL_SERVER_ERROR, "rescan failed");
    };
    let mut reg = r.write().unwrap_or_else(|e| e.into_inner());
    reg.install(scanned);
    json_response(StatusCode::OK, &listing(&reg))
}

fn listing(reg: &Registry) -> Value {
    let mut ids: Vec<&str> = reg.valid().keys().map(|(id, _)| id.as_str()).collect();
    ids.dedup();
    let valid: Vec<Value> = ids
        .into_iter()
        .flat_map(|id| reg.versions(id))
        .map(entry)
        .collect();
    let invalid: Vec<Value> = reg
        .invalid()
        .iter()
        .map(|i| {
            json!({
                "dir": i.dir.display().to_string(),
                "id": i.id,
                "version": i.version,
                "code": i.code,
                "reason": i.reason,
            })
        })
        .collect();
    json!({
        "content_hash": reg.content_hash(),
        "generation": reg.generation(),
        "instance": reg.instance(),
        "allow_unsigned": reg.allow_unsigned(),
        "revocation": {
            "serial": reg.revocations().serial,
            "source": match reg.revocations().source {
                Source::Bundled => "bundled",
                Source::Data => "data",
            },
        },
        "valid": valid,
        "invalid": invalid,
    })
}

fn entry(m: &Module) -> Value {
    let man = &m.manifest;
    let launch = match &man.launch {
        Launch::Template(_) => "template".to_string(),
        Launch::Behaviour(b) => format!("behaviour:{b}"),
    };
    // Which driver can run a template: `folder` (a program, subprocess driver) or `image`
    // (Docker driver). Null for a behaviour launch.
    let form = match &man.launch {
        Launch::Template(t) if t.image.is_some() => Some("image"),
        Launch::Template(_) => Some("folder"),
        Launch::Behaviour(_) => None,
    };
    let settings: Vec<Value> = man
        .settings
        .iter()
        .map(|s| {
            json!({
                "name": s.name,
                "kind": s.kind,
                "default": s.default.as_ref().and_then(default_json),
                "min": s.min,
                "max": s.max,
                "choices": s.choices,
                "help": s.help,
            })
        })
        .collect();
    json!({
        "id": man.module.id,
        "display_name": man.module.display_name,
        "version": man.module.version,
        "prerelease": !man.version.pre.is_empty(),
        "source": match m.source { Source::Bundled => "bundled", Source::Data => "data" },
        "content_hash": m.content_hash,
        "launch": launch,
        "form": form,
        "capabilities": man.capabilities,
        "settings": settings,
        "behaviours": man.behaviours,
        "metrics": man.metrics.dialect,
        "trust": trust(&m.trust),
    })
}

fn trust(t: &Trust) -> Value {
    match t {
        Trust::Bundled => json!({"state": "bundled", "key_id": null, "key_name": null}),
        Trust::Unsigned => json!({"state": "unsigned", "key_id": null, "key_name": null}),
        Trust::Signed { key_id, key_name } => {
            let hex: String = key_id.iter().map(|b| format!("{b:02x}")).collect();
            json!({"state": "signed", "key_id": hex, "key_name": key_name})
        }
    }
}

/// `?version=<semver>`, the only query these routes take. `Ok(None)` when absent.
fn parse_version(query: Option<&str>) -> Result<Option<Version>, Response> {
    let mut found = None;
    for pair in query.unwrap_or("").split('&').filter(|p| !p.is_empty()) {
        let (k, v) = pair.split_once('=').unwrap_or((pair, ""));
        if k != "version" {
            return Err(unprocessable(format_args!("unknown query parameter: {k}")));
        }
        found =
            Some(Version::parse(&percent_decode(v)).map_err(|_| unprocessable("invalid version"))?);
    }
    Ok(found)
}

/// `%XX` escapes only: a `+` stays a `+`, which is what a SemVer build tag means.
fn percent_decode(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        let hex = |c: u8| (c as char).to_digit(16);
        if b[i] == b'%' && i + 2 < b.len() {
            if let (Some(h), Some(l)) = (hex(b[i + 1]), hex(b[i + 2])) {
                out.push((h * 16 + l) as u8);
                i += 3;
                continue;
            }
        }
        out.push(b[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// The module for `id` and the query's version, or the `422`/`404` saying why not.
fn lookup(reg: &Shared, id: &str, query: Option<&str>) -> Result<Module, Response> {
    let version = parse_version(query)?;
    let reg = read(reg);
    if let Some(m) = reg.get(id, version.as_ref()) {
        return Ok(m.clone());
    }
    let text = if reg.versions(id).is_empty() {
        "unknown module"
    } else if version.is_some() {
        "unknown module version"
    } else {
        "no released version of this module; pin a version"
    };
    Err(detail(StatusCode::NOT_FOUND, text))
}

fn setting_errors(what: &str, errors: &[SettingError]) -> Response {
    let errors: Vec<Value> = errors
        .iter()
        .map(|e| json!({"name": e.name, "reason": e.reason}))
        .collect();
    json_response(
        StatusCode::UNPROCESSABLE_ENTITY,
        &json!({"detail": what, "errors": errors}),
    )
}

fn validate_route(reg: &Shared, id: &str, query: Option<&str>, body: &[u8]) -> Response {
    let m = match lookup(reg, id, query) {
        Ok(m) => m,
        Err(resp) => return resp,
    };
    let req: ValidateRequest = match parse_body(body) {
        Ok(r) => r,
        Err(resp) => return resp,
    };
    match validate_settings(&m.manifest.settings, &req.engine_settings) {
        Ok(filled) => json_response(StatusCode::OK, &json!({"engine_settings": filled})),
        Err(errors) => setting_errors("invalid engine_settings", &errors),
    }
}

/// Re-checks a folder `[payload]` against its signed digest before a plan uses the folder,
/// so an engine swapped after the scan is refused at load time. Runs on a blocking thread
/// with no registry lock held: a metadata walk, plus a rehash only if the folder changed.
async fn recheck_payload(reg: &Shared, m: &Module) -> Result<(), Response> {
    if !matches!(m.manifest.payload, Some(Payload::Folder { .. })) {
        return Ok(());
    }
    let cache = read(reg).digest_cache();
    let (manifest, dir) = (m.manifest.clone(), m.dir.clone());
    let checked =
        tokio::task::spawn_blocking(move || check_folder_payload(&manifest, &dir, &cache)).await;
    match checked {
        Ok(Ok(())) => Ok(()),
        Ok(Err((code, reason))) => Err(json_response(
            StatusCode::UNPROCESSABLE_ENTITY,
            &json!({"detail": format!("module refused: {reason}"), "code": code, "reason": reason}),
        )),
        Err(_) => Err(detail(
            StatusCode::INTERNAL_SERVER_ERROR,
            "payload check failed",
        )),
    }
}

async fn plan_route(reg: &Shared, id: &str, query: Option<&str>, body: &[u8]) -> Response {
    let m = match lookup(reg, id, query) {
        Ok(m) => m,
        Err(resp) => return resp,
    };
    if let Launch::Behaviour(b) = &m.manifest.launch {
        return json_response(
            StatusCode::CONFLICT,
            &json!({"detail": "launch is a behaviour", "behaviour": b}),
        );
    }
    if let Err(resp) = recheck_payload(reg, &m).await {
        return resp;
    }
    let req: PlanRequest = match parse_body(body) {
        Ok(r) => r,
        Err(resp) => return resp,
    };
    let not_reserved: Vec<SettingError> = req
        .model_settings
        .keys()
        .filter(|k| !RESERVED_SETTINGS.contains(&k.as_str()))
        .map(|k| SettingError {
            name: k.clone(),
            reason: "not a model setting".into(),
        })
        .collect();
    if !not_reserved.is_empty() {
        return setting_errors("invalid model_settings", &not_reserved);
    }
    let mut settings = match validate_settings(&m.manifest.settings, &req.engine_settings) {
        Ok(s) => s,
        Err(errors) => return setting_errors("invalid engine_settings", &errors),
    };
    settings.extend(req.model_settings);
    match render(&m.manifest, &m.dir, &req.context, &settings) {
        Ok(plan) => json_response(StatusCode::OK, &plan),
        Err(e) => unprocessable(e),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::internal::PREFIX;
    use crate::modules::registry::{HostFacts, ModuleRoots};
    use axum::body::Body;
    use axum::http::{Method, Request, StatusCode};
    use serde_json::{json, Value};
    use std::path::{Path, PathBuf};
    use tower::ServiceExt;

    fn fixtures() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/modules")
    }

    fn host() -> HostFacts {
        HostFacts {
            build_version: "dev".into(),
            accelerators: vec!["cpu".into(), "nvidia".into()],
            arch: "x86_64".into(),
            compute_capability: Some((8, 6)),
        }
    }

    struct Fx {
        _t: tempfile::TempDir,
        data: PathBuf,
        registry: Arc<RwLock<Registry>>,
    }

    /// A module dir: the manifest, and the template fixture's program file.
    fn put(dir: &Path, text: &str) {
        std::fs::create_dir_all(dir.join("bin")).unwrap();
        std::fs::write(dir.join("engine.toml"), text).unwrap();
        std::fs::write(dir.join("bin/strata-server"), "#!/bin/sh\n").unwrap();
    }

    /// Both fixtures bundled (each dir named after its id), plus `extra` as (dir, text)
    /// manifests under the data root, with unsigned modules allowed.
    fn fx(extra: &[(&str, String)]) -> Fx {
        let t = tempfile::tempdir().unwrap();
        let bundled = t.path().join("bundled");
        let data = t.path().join("data");
        for (dir, id) in [
            ("strata-like", "strata-like"),
            ("behaviour_only", "vllm-like"),
        ] {
            let text = std::fs::read_to_string(fixtures().join(dir).join("engine.toml")).unwrap();
            put(&bundled.join(id), &text);
        }
        for (dir, text) in extra {
            put(&data.join(dir), text);
        }
        let roots = ModuleRoots {
            bundled,
            data: data.clone(),
            allow_unsigned: true,
        };
        Fx {
            registry: Arc::new(RwLock::new(Registry::new(roots, host()))),
            data,
            _t: t,
        }
    }

    fn strata_version(v: &str) -> String {
        std::fs::read_to_string(fixtures().join("strata-like/engine.toml"))
            .unwrap()
            .replace("version = \"0.1.0\"", &format!("version = \"{v}\""))
    }

    async fn call(fx: &Fx, method: Method, path: &str, body: Option<Value>) -> (StatusCode, Value) {
        let req = Request::builder()
            .method(method)
            .uri(format!("{PREFIX}{path}"))
            .body(match body {
                Some(b) => Body::from(b.to_string()),
                None => Body::empty(),
            })
            .unwrap();
        let resp = router(fx.registry.clone()).oneshot(req).await.unwrap();
        let status = resp.status();
        let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        (
            status,
            serde_json::from_slice(&bytes).unwrap_or(Value::Null),
        )
    }

    fn ctx(gpus: &[u32]) -> Value {
        json!({"port": 8001, "host": "127.0.0.1", "model_path": "/m/x", "model_id": "org/x",
               "served_name": "x", "gpu_indices": gpus,
               "base_env": {"PATH": "/usr/local/bin:/usr/bin:/bin", "HF_TOKEN": "tok"}})
    }

    fn entry<'a>(body: &'a Value, id: &str) -> &'a Value {
        body["valid"]
            .as_array()
            .unwrap()
            .iter()
            .find(|e| e["id"] == id)
            .unwrap()
    }

    #[tokio::test]
    async fn list_shape() {
        let f = fx(&[("old", strata_version("0.0.9"))]);
        let (st, body) = call(&f, Method::GET, "/modules", None).await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(body["generation"], 1);
        assert_eq!(body["instance"].as_str().unwrap().len(), 32);
        let top = body["content_hash"].as_str().unwrap();
        assert!(top.starts_with("sha256:") && top.len() == 71, "{top}");
        assert_eq!(body["allow_unsigned"], true);
        let ids: Vec<_> = body["valid"]
            .as_array()
            .unwrap()
            .iter()
            .map(|e| {
                format!(
                    "{} {}",
                    e["id"].as_str().unwrap(),
                    e["version"].as_str().unwrap()
                )
            })
            .collect();
        assert_eq!(
            ids,
            ["strata-like 0.1.0", "strata-like 0.0.9", "vllm-like 0.1.0"]
        );
        let s = entry(&body, "strata-like");
        assert_eq!(s["display_name"], "Strata-like");
        assert_eq!(s["source"], "bundled");
        assert_eq!(s["launch"], "template");
        assert_eq!(s["form"], "folder");
        assert_eq!(s["prerelease"], false);
        assert_eq!(s["metrics"], "none");
        assert_eq!(s["behaviours"], json!([]));
        assert_eq!(s["capabilities"]["name"], "strata-like");
        assert_eq!(s["capabilities"]["max_gpus"], 8);
        assert_eq!(s["settings"][0]["name"], "batch_groups");
        assert_eq!(s["settings"][0]["kind"], "int");
        assert_eq!(s["settings"][0]["default"], 2);
        assert_eq!(s["settings"][0]["min"], 1.0);
        assert_eq!(s["settings"][1]["choices"], json!(["fp16", "fp8"]));
        let hash = s["content_hash"].as_str().unwrap();
        assert!(hash.starts_with("sha256:") && hash.len() == 71, "{hash}");
        assert_eq!(entry(&body, "vllm-like")["launch"], "behaviour:vllm_launch");
        assert!(entry(&body, "vllm-like")["form"].is_null());
        assert_eq!(body["invalid"], json!([]));
        let old = body["valid"]
            .as_array()
            .unwrap()
            .iter()
            .find(|e| e["version"] == "0.0.9")
            .unwrap();
        assert_eq!(old["source"], "data");
    }

    #[tokio::test]
    async fn list_says_whether_unsigned_modules_are_allowed() {
        let f = fx(&[]);
        let (roots, host, _, _) = read(&f.registry).scan_inputs();
        let strict = Arc::new(RwLock::new(Registry::new(
            ModuleRoots {
                allow_unsigned: false,
                ..roots
            },
            host,
        )));
        let req = Request::builder()
            .uri(format!("{PREFIX}/modules"))
            .body(Body::empty())
            .unwrap();
        let resp = router(strict).oneshot(req).await.unwrap();
        let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        let body: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(body["allow_unsigned"], false);
    }

    #[tokio::test]
    async fn api_entry_reports_trust() {
        use crate::modules::signing::{key_id, sign, TrustedKey, MODULE_DOMAIN};
        use aws_lc_rs::rand::SystemRandom;
        use aws_lc_rs::signature::{Ed25519KeyPair, KeyPair};

        let pkcs8 = Ed25519KeyPair::generate_pkcs8(&SystemRandom::new()).unwrap();
        let pair = Ed25519KeyPair::from_pkcs8(pkcs8.as_ref()).unwrap();
        let public: [u8; 32] = pair.public_key().as_ref().try_into().unwrap();
        let key = TrustedKey {
            id: key_id(&public),
            public,
            name: "test-key",
        };
        let f = fx(&[("old", strata_version("0.0.9"))]);
        // A signed data module next to the unsigned one.
        let dir = f.data.join("signed");
        put(&dir, "");
        let digest = crate::modules::digest::tree_digest(&dir).unwrap();
        let text = format!(
            "{}\n[payload]\nkind = \"folder\"\ntree_digest = \"{digest}\"\n",
            strata_version("0.0.8")
        );
        std::fs::write(dir.join("engine.toml"), &text).unwrap();
        std::fs::write(
            dir.join("engine.sig"),
            sign(MODULE_DOMAIN, text.as_bytes(), pkcs8.as_ref()).unwrap(),
        )
        .unwrap();
        let (roots, host, _, _) = read(&f.registry).scan_inputs();
        let g = Fx {
            registry: Arc::new(RwLock::new(Registry::with_keys(roots, host, vec![key]))),
            data: f.data.clone(),
            _t: tempfile::tempdir().unwrap(),
        };
        let (_, body) = call(&g, Method::GET, "/modules", None).await;
        assert_eq!(body["invalid"], json!([]));
        let ver = |v: &str| {
            body["valid"]
                .as_array()
                .unwrap()
                .iter()
                .find(|e| e["version"] == v)
                .unwrap()["trust"]
                .clone()
        };
        assert_eq!(
            ver("0.1.0"),
            json!({"state": "bundled", "key_id": null, "key_name": null})
        );
        assert_eq!(
            ver("0.0.9"),
            json!({"state": "unsigned", "key_id": null, "key_name": null})
        );
        let hex: String = key.id.iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(hex.len(), 16);
        assert_eq!(
            ver("0.0.8"),
            json!({"state": "signed", "key_id": hex, "key_name": "test-key"})
        );
    }

    #[tokio::test]
    async fn list_marks_the_image_form() {
        let image = strata_version("0.2.0").replace(
            "program = \"bin/strata-server\"",
            "image = \"example.invalid/strata:1\"",
        );
        let f = fx(&[("img", image)]);
        let (_, body) = call(&f, Method::GET, "/modules", None).await;
        let e = body["valid"]
            .as_array()
            .unwrap()
            .iter()
            .find(|e| e["version"] == "0.2.0")
            .unwrap();
        assert_eq!(e["form"], "image");
    }

    #[tokio::test]
    async fn list_marks_prerelease_and_invalid() {
        let f = fx(&[
            ("nightly", strata_version("0.2.0-nightly.1")),
            ("broken", "not = [valid".into()),
        ]);
        let (_, body) = call(&f, Method::GET, "/modules", None).await;
        let ver = |v: &str| {
            body["valid"]
                .as_array()
                .unwrap()
                .iter()
                .find(|e| e["version"] == v)
                .unwrap()
        };
        assert_eq!(ver("0.2.0-nightly.1")["prerelease"], true);
        assert_eq!(ver("0.1.0")["prerelease"], false);
        let inv = &body["invalid"][0];
        assert_eq!(inv["code"], "parse_error");
        assert!(inv["dir"].as_str().unwrap().ends_with("broken"));
        assert!(inv["id"].is_null());
        assert!(
            inv["version"].is_null(),
            "no version when the manifest did not parse"
        );
        assert!(!inv["reason"].as_str().unwrap().is_empty());
    }

    #[tokio::test]
    async fn invalid_entry_names_the_version_when_the_manifest_parsed() {
        // A data copy of the bundled strata-like 0.1.0 is refused as a duplicate.
        let f = fx(&[("dup", strata_version("0.1.0"))]);
        let (_, body) = call(&f, Method::GET, "/modules", None).await;
        let inv = body["invalid"].as_array().unwrap();
        assert_eq!(inv.len(), 1, "{body}");
        assert_eq!(inv[0]["code"], "duplicate_id");
        assert_eq!(inv[0]["id"], "strata-like");
        assert_eq!(inv[0]["version"], "0.1.0");
        let mut keys: Vec<&str> = inv[0]
            .as_object()
            .unwrap()
            .keys()
            .map(String::as_str)
            .collect();
        keys.sort_unstable();
        assert_eq!(keys, ["code", "dir", "id", "reason", "version"]);
    }

    #[tokio::test]
    async fn listing_reports_serial() {
        let f = fx(&[]);
        let (_, body) = call(&f, Method::GET, "/modules", None).await;
        assert_eq!(
            body["revocation"],
            json!({"serial": 0, "source": "bundled"})
        );
        let (roots, _, _, _) = read(&f.registry).scan_inputs();
        std::fs::write(
            roots.bundled.join("revoked.toml"),
            "format_version = 1\nserial = 7\nissued = \"2026-12-09\"\n\
             [[revoked]]\nid = \"strata-like\"\nversion = \"0.1.0\"\nreason = \"bad\"\n",
        )
        .unwrap();
        let (_, body) = call(&f, Method::POST, "/modules/rescan", None).await;
        assert_eq!(
            body["revocation"],
            json!({"serial": 7, "source": "bundled"})
        );
        let inv = body["invalid"].as_array().unwrap();
        assert_eq!(inv.len(), 1);
        assert_eq!(inv[0]["code"], "revoked");
        assert_eq!(inv[0]["reason"], "module strata-like 0.1.0 is revoked: bad");
    }

    #[tokio::test]
    async fn rescan_picks_up_changes_and_bumps_generation() {
        let f = fx(&[]);
        let (st, same) = call(&f, Method::POST, "/modules/rescan", None).await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(same["generation"], 1);
        put(&f.data.join("more"), &strata_version("0.3.0"));
        let (_, body) = call(&f, Method::POST, "/modules/rescan", None).await;
        assert_eq!(body["generation"], 2);
        assert_eq!(body["instance"], same["instance"]);
        assert_eq!(body["valid"].as_array().unwrap().len(), 3);
        let (_, listed) = call(&f, Method::GET, "/modules", None).await;
        assert_eq!(listed, body);
    }

    #[tokio::test]
    async fn validate_settings_fills_defaults() {
        let f = fx(&[]);
        let (st, body) = call(
            &f,
            Method::POST,
            "/modules/strata-like/validate-settings",
            Some(json!({"engine_settings": {"kv_dtype": "fp8"}})),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(
            body,
            json!({"engine_settings": {"batch_groups": 2, "kv_dtype": "fp8"}})
        );
    }

    #[tokio::test]
    async fn validate_settings_errors() {
        let f = fx(&[]);
        let (st, body) = call(
            &f,
            Method::POST,
            "/modules/strata-like/validate-settings",
            Some(json!({"engine_settings": {"batch_groups": 99, "max_model_len": 1, "nope": 1}})),
        )
        .await;
        assert_eq!(st, StatusCode::UNPROCESSABLE_ENTITY);
        assert_eq!(body["detail"], "invalid engine_settings");
        let errs = body["errors"].as_array().unwrap();
        let named = |n: &str| errs.iter().find(|e| e["name"] == n).unwrap()["reason"].clone();
        assert_eq!(named("max_model_len"), "reserved setting");
        assert_eq!(named("nope"), "unknown setting");
        assert!(named("batch_groups").is_string());
    }

    #[tokio::test]
    async fn body_with_unknown_field_or_bad_json_is_422() {
        let f = fx(&[]);
        for body in [
            Some(json!({"engine_settings": {}, "engine_setting": {}})),
            Some(json!({})),
            Some(json!([1])),
            None,
        ] {
            let (st, b) = call(
                &f,
                Method::POST,
                "/modules/strata-like/validate-settings",
                body,
            )
            .await;
            assert_eq!(st, StatusCode::UNPROCESSABLE_ENTITY, "{b}");
            assert!(b["detail"].is_string());
        }
    }

    #[tokio::test]
    async fn unknown_module_is_404() {
        let f = fx(&[]);
        for path in ["/modules/nope/validate-settings", "/modules/nope/plan"] {
            let (st, b) = call(
                &f,
                Method::POST,
                path,
                Some(json!({"engine_settings": {}, "context": ctx(&[0])})),
            )
            .await;
            assert_eq!(st, StatusCode::NOT_FOUND);
            assert_eq!(b, json!({"detail": "unknown module"}));
        }
    }

    #[tokio::test]
    async fn version_query() {
        let f = fx(&[
            ("new", strata_version("0.5.0")),
            ("nightly", strata_version("0.6.0-nightly.1")),
            (
                "pre",
                strata_version("0.7.0-rc.1").replace("strata-like", "pre-only"),
            ),
        ]);
        let vs = |q: &str| {
            let f = &f;
            let q = q.to_string();
            async move {
                call(
                    f,
                    Method::POST,
                    &format!("/modules/strata-like/plan{q}"),
                    Some(json!({"engine_settings": {}, "context": ctx(&[0, 1])})),
                )
                .await
            }
        };
        // Default: the bundled module (0.1.0), never the newer data version; both build the
        // same plan here.
        let (st, _) = vs("").await;
        assert_eq!(st, StatusCode::UNPROCESSABLE_ENTITY); // gpu rule: 1 x 1 != 2 GPUs
        let (st, b) = vs("?version=0.0.1").await;
        assert_eq!(st, StatusCode::NOT_FOUND);
        assert_eq!(b, json!({"detail": "unknown module version"}));
        let (st, b) = vs("?version=banana").await;
        assert_eq!(st, StatusCode::UNPROCESSABLE_ENTITY);
        assert_eq!(b, json!({"detail": "invalid version"}));
        let (st, b) = vs("?version=").await;
        assert_eq!(st, StatusCode::UNPROCESSABLE_ENTITY);
        assert_eq!(b, json!({"detail": "invalid version"}));
        let (st, _) = vs("?version=0.6.0-nightly.1").await;
        assert_eq!(st, StatusCode::UNPROCESSABLE_ENTITY); // found, then the gpu rule
        let (st, _) = vs("?version=0.6.0-nightly.1%2Bbuild7").await;
        assert_eq!(st, StatusCode::UNPROCESSABLE_ENTITY); // build metadata ignored
        let (st, b) = vs("?colour=red").await;
        assert_eq!(st, StatusCode::UNPROCESSABLE_ENTITY);
        assert!(b["detail"].as_str().unwrap().contains("colour"));
        // Only prereleases.
        let (st, b) = call(
            &f,
            Method::POST,
            "/modules/pre-only/validate-settings",
            Some(json!({"engine_settings": {}})),
        )
        .await;
        assert_eq!(st, StatusCode::NOT_FOUND);
        assert_eq!(
            b,
            json!({"detail": "no released version of this module; pin a version"})
        );
        let (st, _) = call(
            &f,
            Method::POST,
            "/modules/pre-only/validate-settings?version=0.7.0-rc.1",
            Some(json!({"engine_settings": {}})),
        )
        .await;
        assert_eq!(st, StatusCode::OK);
    }

    #[tokio::test]
    async fn plan_renders_with_model_settings() {
        let f = fx(&[]);
        let (st, body) = call(
            &f,
            Method::POST,
            "/modules/strata-like/plan",
            Some(json!({
                "context": ctx(&[0, 1]),
                "engine_settings": {"kv_dtype": "fp8"},
                "model_settings": {"tensor_parallel_size": 2},
            })),
        )
        .await;
        assert_eq!(st, StatusCode::OK, "{body}");
        let program = read(&f.registry)
            .get("strata-like", None)
            .unwrap()
            .dir
            .join("bin/strata-server");
        assert_eq!(
            body["argv"],
            json!([
                program.to_string_lossy(),
                "--model",
                "/m/x",
                "--port=8001",
                "--host=127.0.0.1",
                "--batch-groups",
                "2",
                "--kv-fp8"
            ])
        );
        assert_eq!(
            body["env"],
            json!({
                "STRATA_LOG": "info",
                "PATH": "/usr/local/bin:/usr/bin:/bin",
                "HF_TOKEN": "tok",
                "CUDA_VISIBLE_DEVICES": "0,1",
                "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
            })
        );
        assert!(body["image"].is_null());
    }

    /// A registry trusting one fresh key, holding the bundled fixtures and a data module
    /// `signed` at 0.0.8 whose folder `[payload]` is signed. Returns the fixture and its dir.
    fn signed_fx() -> (Fx, PathBuf) {
        use crate::modules::signing::{key_id, sign, TrustedKey, MODULE_DOMAIN};
        use aws_lc_rs::rand::SystemRandom;
        use aws_lc_rs::signature::{Ed25519KeyPair, KeyPair};

        let pkcs8 = Ed25519KeyPair::generate_pkcs8(&SystemRandom::new()).unwrap();
        let pair = Ed25519KeyPair::from_pkcs8(pkcs8.as_ref()).unwrap();
        let public: [u8; 32] = pair.public_key().as_ref().try_into().unwrap();
        let key = TrustedKey {
            id: key_id(&public),
            public,
            name: "test-key",
        };
        let f = fx(&[]);
        let dir = f.data.join("signed");
        put(&dir, "");
        let digest = crate::modules::digest::tree_digest(&dir).unwrap();
        let text = format!(
            "{}\n[payload]\nkind = \"folder\"\ntree_digest = \"{digest}\"\n",
            strata_version("0.0.8")
        );
        std::fs::write(dir.join("engine.toml"), &text).unwrap();
        std::fs::write(
            dir.join("engine.sig"),
            sign(MODULE_DOMAIN, text.as_bytes(), pkcs8.as_ref()).unwrap(),
        )
        .unwrap();
        let (mut roots, host, _, _) = read(&f.registry).scan_inputs();
        roots.allow_unsigned = false;
        let g = Fx {
            registry: Arc::new(RwLock::new(Registry::with_keys(roots, host, vec![key]))),
            data: f.data.clone(),
            _t: f._t,
        };
        (g, dir)
    }

    fn plan_body() -> Value {
        json!({"context": ctx(&[0]), "engine_settings": {}})
    }

    #[tokio::test]
    async fn plan_rechecks_the_signed_folder_and_uses_the_cache() {
        let (f, _dir) = signed_fx();
        assert_eq!(
            read(&f.registry).valid().len(),
            3,
            "{:?}",
            read(&f.registry).invalid()
        );
        let computed = || read(&f.registry).digest_cache().lock().unwrap().computed();
        let after_scan = computed();
        let path = "/modules/strata-like/plan?version=0.0.8";
        let (st, body) = call(&f, Method::POST, path, Some(plan_body())).await;
        assert_eq!(st, StatusCode::OK, "{body}");
        let (st, body) = call(&f, Method::POST, path, Some(plan_body())).await;
        assert_eq!(st, StatusCode::OK, "{body}");
        assert_eq!(
            computed(),
            after_scan,
            "an unchanged folder is not re-hashed at plan time"
        );
    }

    #[tokio::test]
    async fn plan_refuses_a_folder_changed_after_the_scan() {
        let (f, dir) = signed_fx();
        let path = "/modules/strata-like/plan?version=0.0.8";
        // One byte of the engine changes after the scan accepted the module.
        std::fs::write(dir.join("bin/strata-server"), "#!/bin/sH\n").unwrap();
        let (st, body) = call(&f, Method::POST, path, Some(plan_body())).await;
        assert_eq!(st, StatusCode::UNPROCESSABLE_ENTITY, "{body}");
        assert_eq!(body["code"], "payload_mismatch");
        let reason = body["reason"].as_str().unwrap();
        assert!(
            reason.starts_with("folder digest sha256:")
                && reason.contains("does not match the signed"),
            "{reason}"
        );
        assert_eq!(body["detail"], format!("module refused: {reason}"));
        // The untouched bundled module still plans.
        let (st, body) = call(
            &f,
            Method::POST,
            "/modules/strata-like/plan",
            Some(plan_body()),
        )
        .await;
        assert_eq!(st, StatusCode::OK, "{body}");
        // A folder that can no longer be digested is refused the same way.
        std::fs::remove_dir_all(&dir).unwrap();
        let (st, body) = call(&f, Method::POST, path, Some(plan_body())).await;
        assert_eq!(st, StatusCode::UNPROCESSABLE_ENTITY, "{body}");
        assert_eq!(body["code"], "payload_mismatch");
        assert!(
            body["reason"]
                .as_str()
                .unwrap()
                .starts_with("folder digest: "),
            "{body}"
        );
    }

    #[tokio::test]
    async fn plan_errors() {
        let f = fx(&[]);
        let plan = |id: &'static str, body: Value| {
            let f = &f;
            async move { call(f, Method::POST, &format!("/modules/{id}/plan"), Some(body)).await }
        };
        // Behaviour launch.
        let (st, b) = plan(
            "vllm-like",
            json!({"context": ctx(&[0]), "engine_settings": {}}),
        )
        .await;
        assert_eq!(st, StatusCode::CONFLICT);
        assert_eq!(
            b,
            json!({"detail": "launch is a behaviour", "behaviour": "vllm_launch"})
        );
        // GPU rule.
        let (st, b) = plan(
            "strata-like",
            json!({"context": ctx(&[0, 1]), "engine_settings": {}}),
        )
        .await;
        assert_eq!(st, StatusCode::UNPROCESSABLE_ENTITY);
        assert_eq!(
            b["detail"],
            "tensor_parallel_size x data_parallel_size = 1, but 2 GPUs are assigned"
        );
        // Engine settings invalid.
        let (st, b) = plan(
            "strata-like",
            json!({"context": ctx(&[0]), "engine_settings": {"tensor_parallel_size": 2}}),
        )
        .await;
        assert_eq!(st, StatusCode::UNPROCESSABLE_ENTITY);
        assert_eq!(b["detail"], "invalid engine_settings");
        assert_eq!(b["errors"][0]["name"], "tensor_parallel_size");
        // model_settings may hold only reserved names.
        let (st, b) = plan(
            "strata-like",
            json!({"context": ctx(&[0]), "engine_settings": {},
                   "model_settings": {"batch_groups": 3, "max_model_len": 4096}}),
        )
        .await;
        assert_eq!(st, StatusCode::UNPROCESSABLE_ENTITY);
        assert_eq!(b["detail"], "invalid model_settings");
        assert_eq!(b["errors"].as_array().unwrap().len(), 1);
        assert_eq!(b["errors"][0]["name"], "batch_groups");
        // Misspelt field, bad context, missing context.
        for body in [
            json!({"context": ctx(&[0]), "engine_settings": {}, "model_setting": {}}),
            json!({"context": {"port": 1}, "engine_settings": {}}),
            json!({"engine_settings": {}}),
        ] {
            let (st, b) = plan("strata-like", body).await;
            assert_eq!(st, StatusCode::UNPROCESSABLE_ENTITY, "{b}");
        }
        // Template failure: no model_path for a template that needs one.
        let mut c = ctx(&[0]);
        c["model_path"] = Value::Null;
        let (st, b) = plan("strata-like", json!({"context": c, "engine_settings": {}})).await;
        assert_eq!(st, StatusCode::UNPROCESSABLE_ENTITY);
        assert_eq!(b["detail"], "model_path has no value");
    }

    #[tokio::test]
    async fn other_methods_are_405() {
        let f = fx(&[]);
        for (m, p) in [
            (Method::POST, "/modules"),
            (Method::GET, "/modules/rescan"),
            (Method::GET, "/modules/strata-like/plan"),
            (Method::GET, "/modules/strata-like/validate-settings"),
        ] {
            let (st, b) = call(&f, m, p, None).await;
            assert_eq!(st, StatusCode::METHOD_NOT_ALLOWED, "{p}");
            assert_eq!(b, json!({"detail": "method not allowed"}));
        }
    }
}
