//! One engine as a sibling container, a port of the removed Python Docker driver's `spawn`, log pump and
//! `terminate`, sending the requests docker-py 7.1.0
//! sends for them (`tests/fixtures/docker_driver/expected/*.json`).

use std::fmt;
use std::future::poll_fn;
use std::io::Write;
use std::path::PathBuf;
use std::pin::Pin;
use std::time::{Duration, SystemTime};

use futures_core::Stream;
use serde::de::{MapAccess, Visitor};
use serde::{Deserialize, Deserializer};
use serde_json::{json, Map, Value};

use super::auth::{self, AuthSource};
use super::client::{DockerClient, DockerError};
use crate::engine::log::{format_run_sentinel, log_path};
use crate::engine::say;

/// The engine's environment in the order the app sent it (docker-py's `Env` keeps the
/// dict's order).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct OrderedEnv(pub Vec<(String, String)>);

impl<'de> Deserialize<'de> for OrderedEnv {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> Visitor<'de> for V {
            type Value = OrderedEnv;
            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("an object of strings")
            }
            fn visit_map<A: MapAccess<'de>>(self, mut m: A) -> Result<OrderedEnv, A::Error> {
                let mut out = Vec::new();
                while let Some((k, v)) = m.next_entry::<String, String>()? {
                    out.push((k, v));
                }
                Ok(OrderedEnv(out))
            }
        }
        d.deserialize_map(V)
    }
}

/// What the app asks to run as a container (the body of `POST /internal/v1/engines` with
/// `"driver": "docker"`). `shm_size`, `ipc_mode` and `network` are the app's settings as
/// read today; empty means "not set".
#[derive(Debug, Clone, Deserialize)]
pub struct DockerSpawn {
    pub model_id: String,
    pub argv: Vec<String>,
    pub env: OrderedEnv,
    pub port: u16,
    pub image: String,
    pub gpu_indices: Vec<u32>,
    #[serde(default)]
    pub backend: Option<String>,
    pub log_dir: PathBuf,
    pub shm_size: String,
    pub ipc_mode: String,
    pub network: String,
}

/// The container's name: `vllm-warden-engine-<model_id>`, plus `-<backend>` for a backend
/// other than vLLM (`_engine_name`).
pub fn container_name(model_id: &str, backend: Option<&str>) -> String {
    match backend {
        None | Some("") | Some("vllm") => format!("{NAME_PREFIX}{model_id}"),
        Some(b) => format!("{NAME_PREFIX}{model_id}-{b}"),
    }
}

/// `ENGINE_NAME_PREFIX`.
const NAME_PREFIX: &str = "vllm-warden-engine-";
/// The model cache volume and where the engine sees it (`HFCACHE_VOLUME`, `HFCACHE_MOUNT`);
/// the only mount (#265).
const HFCACHE_VOLUME: &str = "vllm-warden-hfcache";
const HFCACHE_MOUNT: &str = "/root/.cache/huggingface";
/// The host address an engine's port is published on.
const ENGINE_PUBLISH_IP: &str = "127.0.0.1";

/// docker-py's `parse_bytes` (`16g` is 17179869184).
pub fn parse_bytes(s: &str) -> Result<i64, String> {
    if s.is_empty() {
        return Ok(0);
    }
    let chars: Vec<char> = s.chars().collect();
    let n = chars.len();
    let mut s: String = s.to_string();
    if n >= 2
        && chars[n - 2].is_alphabetic()
        && chars[n - 1].is_alphabetic()
        && matches!(chars[n - 1], 'b' | 'B')
    {
        s.pop();
    }
    let Some(last) = s.chars().last() else {
        return Err(format!(
            "Failed converting the string value for memory ({s}) to an integer."
        ));
    };
    let suffix = last.to_ascii_lowercase();
    let (digits, unit) = if suffix.is_ascii_digit() {
        (s.as_str(), 1i64)
    } else {
        let unit = match suffix {
            'b' => 1,
            'k' => 1 << 10,
            'm' => 1 << 20,
            'g' => 1 << 30,
            _ => {
                return Err(format!(
                    "The specified value for memory ({s}) should specify the units. The postfix should be one of the `b` `k` `m` `g` characters"
                ))
            }
        };
        (&s[..s.len() - last.len_utf8()], unit)
    };
    let value: f64 = digits.trim().parse().map_err(|_| {
        format!("Failed converting the string value for memory ({digits}) to an integer.")
    })?;
    let bytes = value * unit as f64;
    if !bytes.is_finite() {
        return Err(format!(
            "Failed converting the string value for memory ({digits}) to an integer."
        ));
    }
    Ok(bytes as i64)
}

/// docker-py's `parse_repository_tag`: `(repository, tag or digest)`.
pub fn parse_repository_tag(image: &str) -> (String, Option<String>) {
    if let Some((repo, digest)) = image.rsplit_once('@') {
        return (repo.to_string(), Some(digest.to_string()));
    }
    match image.rsplit_once(':') {
        Some((repo, tag)) if !tag.contains('/') => (repo.to_string(), Some(tag.to_string())),
        _ => (image.to_string(), None),
    }
}

/// The `POST /containers/create` body docker-py builds for the removed Python driver's `spawn`:
/// `containers.run(...)`, keys in docker-py's order, then `CapDrop` and `SecurityOpt` (which
/// the Python driver never sent). An error where docker-py raises
/// before sending it (an entrypoint `shlex` cannot split, a size `parse_bytes` refuses).
pub fn container_body(req: &DockerSpawn) -> Result<Value, String> {
    // `_relative_cuda_visible_devices`: the pinned GPUs are 0..N-1 inside the container.
    let mut env = req.env.0.clone();
    if !req.gpu_indices.is_empty() {
        let visible = (0..req.gpu_indices.len())
            .map(|i| i.to_string())
            .collect::<Vec<_>>()
            .join(",");
        match env.iter_mut().find(|(k, _)| k == "CUDA_VISIBLE_DEVICES") {
            Some((_, v)) => *v = visible,
            None => env.push(("CUDA_VISIBLE_DEVICES".into(), visible)),
        }
    }
    let entrypoint = req.argv.first().map(String::as_str).unwrap_or("");
    let entrypoint = shell_words::split(entrypoint)
        .map_err(|e| format!("the entrypoint {entrypoint:?} cannot be split: {e}"))?;
    let port = format!("{}/tcp", req.port);
    let device = if req.gpu_indices.is_empty() {
        json!({"Driver": "", "Count": -1, "DeviceIDs": [], "Capabilities": [["gpu"]], "Options": {}})
    } else {
        let ids: Vec<String> = req.gpu_indices.iter().map(u32::to_string).collect();
        json!({"Driver": "", "Count": 0, "DeviceIDs": ids, "Capabilities": [["gpu"]], "Options": {}})
    };
    let mut host = Map::new();
    if !req.shm_size.is_empty() {
        host.insert("ShmSize".into(), json!(parse_bytes(&req.shm_size)?));
    }
    if !req.ipc_mode.is_empty() {
        host.insert("IpcMode".into(), json!(req.ipc_mode));
    }
    let network = if req.network.is_empty() {
        "default"
    } else {
        req.network.as_str()
    };
    host.insert("NetworkMode".into(), json!(network));
    host.insert(
        "Binds".into(),
        json!([format!("{HFCACHE_VOLUME}:{HFCACHE_MOUNT}:rw")]),
    );
    // Published on the host's loopback only, for debugging on the host: the warden reaches
    // the engine by its container name on the shared network, never through this port.
    host.insert(
        "PortBindings".into(),
        json!({ port.clone(): [{"HostIp": ENGINE_PUBLISH_IP, "HostPort": req.port.to_string()}] }),
    );
    host.insert("DeviceRequests".into(), json!([device]));
    // The engine needs no Linux capabilities and may not gain privileges (setuid binaries,
    // file capabilities). GPU access comes from the device request, not from a capability.
    host.insert("CapDrop".into(), json!(["ALL"]));
    host.insert("SecurityOpt".into(), json!(["no-new-privileges"]));

    let mut body = Map::new();
    body.insert("ExposedPorts".into(), json!({ port: {} }));
    for key in [
        "Tty",
        "OpenStdin",
        "StdinOnce",
        "AttachStdin",
        "AttachStdout",
        "AttachStderr",
    ] {
        body.insert(key.into(), json!(false));
    }
    let env: Vec<String> = env.iter().map(|(k, v)| format!("{k}={v}")).collect();
    body.insert("Env".into(), json!(env));
    body.insert("Cmd".into(), json!(req.argv.get(1..).unwrap_or(&[])));
    body.insert("Image".into(), json!(req.image));
    body.insert("Volumes".into(), json!({ HFCACHE_MOUNT: {} }));
    body.insert("NetworkDisabled".into(), json!(false));
    body.insert("Entrypoint".into(), json!(entrypoint));
    body.insert("HostConfig".into(), Value::Object(host));
    if !req.network.is_empty() {
        body.insert(
            "NetworkingConfig".into(),
            json!({ req.network.clone(): null }),
        );
    }
    body.insert(
        "Labels".into(),
        json!({"vllm-warden.model_id": req.model_id}),
    );
    Ok(Value::Object(body))
}

/// Whether a create's 404 is docker-py's `ImageNotFound` (its explanation fragments).
fn image_not_found(message: &str) -> bool {
    let m = message.to_lowercase();
    [
        "no such image",
        "not found: does not exist or no pull access",
        "repository does not exist",
        "was found but does not match the specified platform",
    ]
    .iter()
    .any(|f| m.contains(f))
}

/// docker-py's `images.pull(image)`: the pull (with the registry's credentials when the
/// docker config has them), then the image inspect it returns.
async fn pull(client: &DockerClient, image: &str, auth: &AuthSource) -> Result<(), DockerError> {
    let (repo, tag) = parse_repository_tag(image);
    let tag = tag
        .filter(|t| !t.is_empty())
        .unwrap_or_else(|| "latest".into());
    let auth = auth::header_for(&auth.config_paths, auth.helper_path.as_deref(), &repo).await?;
    client.create_image(&repo, &tag, auth.as_deref()).await?;
    let sep = if tag.starts_with("sha256:") { '@' } else { ':' };
    client.inspect_image(&format!("{repo}{sep}{tag}")).await?;
    Ok(())
}

/// How many times, and how often, the host pid is polled after the start.
const PID_POLLS: usize = 20;
const PID_POLL_EVERY: Duration = Duration::from_millis(100);

/// Removes a leftover container by name, creates (pulling a missing image first), starts,
/// and polls for the host pid (20 × 100 ms). The container id and the pid (`None` if never
/// published); `None` instead when the image had to be pulled and `abandoned()` held once
/// the pull ended (the caller went away meanwhile): nothing is created then.
pub async fn run_container(
    client: &DockerClient,
    req: &DockerSpawn,
    auth: &AuthSource,
    abandoned: &(dyn Fn() -> bool + Sync),
) -> Result<Option<(String, Option<u32>)>, DockerError> {
    let name = container_name(&req.model_id, req.backend.as_deref());
    // A leftover under the name (a swallowed teardown failure): removed, any error ignored.
    if let Ok(info) = client.inspect(&name).await {
        if let Some(id) = info["Id"].as_str() {
            let _ = client.remove(id, true).await;
        }
    }
    let body = container_body(req).map_err(DockerError::Protocol)?;
    let created = match client.create_container(&name, &body).await {
        Err(DockerError::Api {
            status: 404,
            message,
        }) if image_not_found(&message) => {
            pull(client, &req.image, auth).await?;
            if abandoned() {
                return Ok(None);
            }
            client.create_container(&name, &body).await?
        }
        other => other?,
    };
    let id = created["Id"]
        .as_str()
        .ok_or_else(|| DockerError::Protocol("the create answer has no Id".into()))?
        .to_string();
    // docker-py's `create` returns `get(id)`.
    client.inspect(&id).await?;
    client.start(&id).await?;
    let mut pid = None;
    for _ in 0..PID_POLLS {
        let info = client.inspect(&id).await?;
        pid = info["State"]["Pid"]
            .as_u64()
            .filter(|&p| p > 0)
            .and_then(|p| u32::try_from(p).ok());
        if pid.is_some() {
            break;
        }
        tokio::time::sleep(PID_POLL_EVERY).await;
    }
    Ok(Some((id, pid)))
}

/// Mirrors the container's stdout and stderr into `<log_dir>/<model_id>.log`: truncated,
/// the run's sentinel line first, then the demultiplexed bytes as they come. Ends with the
/// stream; every error ends it silently.
pub fn spawn_log_pump(
    client: DockerClient,
    container_id: String,
    log_dir: PathBuf,
    model_id: String,
    run_id: String,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        // The file work runs on the blocking pool (Python's pump is a thread of its own);
        // the file goes there and back with each write, so the bytes and their order are
        // the stream's.
        let open = move || -> std::io::Result<std::fs::File> {
            std::fs::create_dir_all(&log_dir)?;
            let mut f = std::fs::File::create(log_path(&log_dir, &model_id))?;
            f.write_all(
                format!("{}\n", format_run_sentinel(&run_id, SystemTime::now())).as_bytes(),
            )?;
            f.flush()?;
            Ok(f)
        };
        let Ok(Ok(mut file)) = tokio::task::spawn_blocking(open).await else {
            return;
        };
        let Ok(logs) = client.logs_follow(&container_id).await else {
            return;
        };
        // docker-py picks the framing from the container's Config.Tty.
        let Ok(info) = client.inspect(&container_id).await else {
            return;
        };
        let tty = info["Config"]["Tty"].as_bool().unwrap_or(false);
        let mut stream = logs.into_stream(tty);
        while let Some(Ok(chunk)) = poll_fn(|cx| Pin::new(&mut stream).poll_next(cx)).await {
            let written = tokio::task::spawn_blocking(move || {
                file.write_all(&chunk)
                    .and_then(|_| file.flush())
                    .map(|_| file)
            })
            .await;
            match written {
                Ok(Ok(f)) => file = f,
                _ => return,
            }
        }
    })
}

/// How long the run's wait task waits before it asks the daemon again.
pub const WAIT_RETRY: Duration = Duration::from_secs(1);

/// The container's exit code from `POST /containers/<id>/wait` (`StatusCode`, 0 when the
/// answer has none).
///
/// A failure that says nothing about the container (it could not connect, the connection
/// broke or timed out, a 5xx: a daemon restarting, perhaps with live-restore; any 4xx but
/// 404: an authz plugin or socket proxy refusing `/wait`, an intermediary's 408/429) is retried
/// after [`WAIT_RETRY`], forever: the engine may still run and hold its GPUs, so no code is
/// made up (plan, Global Constraints "Wait", 2026-12-07 note). It prints
/// `docker wait for <name> failed: <error>; retrying` once per distinct reason, calls
/// `on_failure` each time (terminate's fallback listens), and `... answering again` once
/// the daemon answers. Only a 404 (the container is gone) is code 0, with
/// `docker wait for <name> failed: <error>`. `None` when `done()` (the run got its code
/// elsewhere, e.g. from terminate) before an answer.
///
/// `done()` is checked only between calls: the `client.wait` in flight is unbounded
/// (docker-py's `timeout=None`). So when terminate's fallback ends a run against a daemon
/// that does not answer, this task and its connection linger until the daemon answers or
/// the connection breaks. Harmless: the table's `finish` is first-wins, so its
/// late code changes nothing.
pub async fn wait_code(
    client: &DockerClient,
    container_id: &str,
    name: &str,
    mut on_failure: impl FnMut(),
    done: impl Fn() -> bool,
) -> Option<i32> {
    let mut failing: Option<String> = None;
    loop {
        if done() {
            return None;
        }
        match client.wait(container_id).await {
            Ok(v) => {
                if failing.is_some() {
                    say(format!("docker wait for {name} answering again"));
                }
                return Some(
                    v.get("StatusCode")
                        .map_or(Some(0), Value::as_i64)
                        .and_then(|c| i32::try_from(c).ok())
                        .unwrap_or(0),
                );
            }
            Err(e @ DockerError::Api { status: 404, .. }) => {
                say(format!("docker wait for {name} failed: {e}"));
                return Some(0);
            }
            Err(e) => {
                let reason = e.to_string();
                if failing.as_deref() != Some(reason.as_str()) {
                    say(format!("docker wait for {name} failed: {reason}; retrying"));
                }
                failing = Some(reason);
                on_failure();
                tokio::time::sleep(WAIT_RETRY).await;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn req(gpus: &[u32], shm: &str, ipc: &str, net: &str) -> DockerSpawn {
        serde_json::from_value(json!({
            "driver": "docker",
            "model_id": "m1",
            "argv": ["vllm", "serve", "Qwen/Qwen3-0.6B", "--port", "8001"],
            "env": {"HF_HUB_CACHE": "/c", "CUDA_VISIBLE_DEVICES": "2,3", "Z": "1"},
            "port": 8001,
            "image": "vllm/vllm-openai:v0.20.0",
            "gpu_indices": gpus,
            "backend": "vllm",
            "log_dir": "/tmp/x",
            "shm_size": shm,
            "ipc_mode": ipc,
            "network": net,
        }))
        .unwrap()
    }

    #[test]
    fn names_follow_engine_name() {
        assert_eq!(container_name("m1", None), "vllm-warden-engine-m1");
        assert_eq!(container_name("m1", Some("")), "vllm-warden-engine-m1");
        assert_eq!(container_name("m1", Some("vllm")), "vllm-warden-engine-m1");
        assert_eq!(
            container_name("m1", Some("llamacpp")),
            "vllm-warden-engine-m1-llamacpp"
        );
    }

    #[test]
    fn parse_bytes_is_docker_pys() {
        for (s, n) in [
            ("16g", 17179869184),
            ("2g", 2147483648),
            ("2G", 2147483648),
            ("2gb", 2147483648),
            ("512m", 536870912),
            ("1k", 1024),
            ("100", 100),
            ("100b", 100),
            ("1.5g", 1610612736),
            ("0", 0),
        ] {
            assert_eq!(parse_bytes(s), Ok(n), "{s}");
        }
        for bad in ["g", "16x", "abc", "1.2.3g"] {
            assert!(parse_bytes(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn repository_and_tag_split_like_docker_py() {
        let p = |s: &str| parse_repository_tag(s);
        assert_eq!(
            p("vllm/vllm-openai:v0.20.0"),
            ("vllm/vllm-openai".into(), Some("v0.20.0".into()))
        );
        assert_eq!(p("ubuntu"), ("ubuntu".into(), None));
        assert_eq!(p("localhost:5000/x"), ("localhost:5000/x".into(), None));
        assert_eq!(
            p("localhost:5000/x:1"),
            ("localhost:5000/x".into(), Some("1".into()))
        );
        assert_eq!(
            p("r/x@sha256:abc"),
            ("r/x".into(), Some("sha256:abc".into()))
        );
    }

    #[test]
    fn env_keeps_its_order_and_gpus_renumber_in_place() {
        let b = container_body(&req(&[2, 3], "16g", "host", "net")).unwrap();
        assert_eq!(
            b["Env"],
            json!(["HF_HUB_CACHE=/c", "CUDA_VISIBLE_DEVICES=0,1", "Z=1"])
        );
        assert_eq!(
            b["HostConfig"]["DeviceRequests"][0]["DeviceIDs"],
            json!(["2", "3"])
        );
        // No pinned GPUs: all of them, env untouched.
        let b = container_body(&req(&[], "16g", "host", "net")).unwrap();
        assert_eq!(b["Env"][1], "CUDA_VISIBLE_DEVICES=2,3");
        assert_eq!(
            b["HostConfig"]["DeviceRequests"],
            json!([{"Driver": "", "Count": -1, "DeviceIDs": [], "Capabilities": [["gpu"]], "Options": {}}])
        );
        // A key the env lacks is appended, as dict assignment does.
        let mut r = req(&[5], "", "", "");
        r.env.0.retain(|(k, _)| k != "CUDA_VISIBLE_DEVICES");
        let b = container_body(&r).unwrap();
        assert_eq!(
            b["Env"],
            json!(["HF_HUB_CACHE=/c", "Z=1", "CUDA_VISIBLE_DEVICES=0"])
        );
    }

    #[test]
    fn empty_settings_are_left_out() {
        let b = container_body(&req(&[0], "", "", "")).unwrap();
        let host = b["HostConfig"].as_object().unwrap();
        let keys: Vec<&str> = host.keys().map(String::as_str).collect();
        assert_eq!(
            keys,
            [
                "NetworkMode",
                "Binds",
                "PortBindings",
                "DeviceRequests",
                "CapDrop",
                "SecurityOpt"
            ]
        );
        assert_eq!(host["NetworkMode"], "default");
        assert!(b.get("NetworkingConfig").is_none());
    }

    #[test]
    fn engine_port_is_published_on_loopback_only() {
        for net in ["net", ""] {
            let b = container_body(&req(&[0], "16g", "private", net)).unwrap();
            assert_eq!(
                b["HostConfig"]["PortBindings"],
                json!({"8001/tcp": [{"HostIp": "127.0.0.1", "HostPort": "8001"}]})
            );
        }
    }

    #[test]
    fn engine_container_drops_capabilities_and_privilege_gain() {
        for (ipc, net) in [("private", "net"), ("", ""), ("host", "n")] {
            let b = container_body(&req(&[0], "16g", ipc, net)).unwrap();
            let host = &b["HostConfig"];
            assert_eq!(host["CapDrop"], json!(["ALL"]));
            assert_eq!(host["SecurityOpt"], json!(["no-new-privileges"]));
            assert!(host.get("CapAdd").is_none());
            assert!(host.get("Privileged").is_none());
        }
    }

    #[test]
    fn entrypoint_is_split_like_shlex() {
        let mut r = req(&[0], "16g", "host", "n");
        r.argv[0] = "python -m 'my engine'".into();
        let b = container_body(&r).unwrap();
        assert_eq!(b["Entrypoint"], json!(["python", "-m", "my engine"]));
        r.argv[0] = "bad 'quote".into();
        assert!(container_body(&r).is_err());
        r.argv[0] = "vllm".into();
        r.shm_size = "16x".into();
        assert!(container_body(&r).is_err());
    }

    #[test]
    fn env_must_be_strings() {
        let bad = serde_json::from_value::<OrderedEnv>(json!({"A": 1}));
        assert!(bad.is_err());
    }
}
