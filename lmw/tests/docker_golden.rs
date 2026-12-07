//! `lmw`'s docker runs against the golden traces docker-py 7.1.0 produced for
//! `DockerSocketDriver` (`tests/fixtures/docker_driver/`, see its `generate.py`): every case
//! runs through the engine table against an in-process replay of the fake daemon's recorded
//! answers ([`FakeDaemon::replay`]), so this needs no Python. The requests `lmw` sent
//! (method, path, query pairs in order, the `Content-Type` and `X-Registry-Auth` headers,
//! the JSON body) must equal the trace's, and the results (`pid`, `host`, `returncode`,
//! `stats`, `log`, and of `error` its status and the daemon's message) the trace's results.

use std::path::{Path, PathBuf};
use std::time::Duration;

use lmw::engine::docker::fake::FakeDaemon;
use lmw::engine::docker::run::{container_name, DockerSpawn};
use lmw::engine::docker::DockerError;
use lmw::engine::table::{DockerSettings, EngineTable, SpawnError, StatsOutcome, WaitOutcome};
use serde_json::{json, Value};

/// `generate.py`'s `DRIVER_IMAGE`: the image when the spec pins none.
const DRIVER_IMAGE: &str = "vllm/vllm-openai:v0.20.0";
/// `generate.py`'s `SETTLE_S`.
const SETTLE: Duration = Duration::from_secs(5);

fn fixtures() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../tests/fixtures/docker_driver")
}

fn read_json(path: &Path) -> Value {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    serde_json::from_str(&text).unwrap()
}

/// The log pump sent its `/logs` request and the Tty inspect after it.
fn pump_inspected(reqs: &[Value]) -> bool {
    reqs.iter().enumerate().any(|(i, r)| {
        r["method"] == "GET"
            && r["path"].as_str().is_some_and(|p| p.ends_with("/logs"))
            && reqs[i + 1..].iter().any(|q| {
                q["method"] == "GET" && q["path"].as_str().is_some_and(|p| p.ends_with("/json"))
            })
    })
}

fn error_json(e: &SpawnError) -> Value {
    match e {
        SpawnError::Docker(DockerError::Api { status, message }) => {
            json!({"status": status, "explanation": message})
        }
        other => json!({"status": null, "explanation": other.to_string()}),
    }
}

/// The spawn body Python's `LmwDockerDriver` sends for the case.
fn spawn_request(case: &Value, log_dir: &Path) -> DockerSpawn {
    let spec = &case["spec"];
    let knob = |key: &str, default: &str| {
        case["driver_env"]
            .get(key)
            .and_then(Value::as_str)
            .unwrap_or(default)
            .to_string()
    };
    let image = spec["image"].as_str().unwrap_or(DRIVER_IMAGE);
    serde_json::from_value(json!({
        "driver": "docker",
        "model_id": spec["model_id"],
        "argv": spec["argv"],
        "env": spec["env"],
        "port": spec["port"],
        "image": image,
        "gpu_indices": spec["gpu_indices"],
        "backend": spec["backend"],
        "log_dir": log_dir,
        "shm_size": knob("VLLM_ENGINE_SHM_SIZE", "16g"),
        "ipc_mode": knob("VLLM_ENGINE_IPC_MODE", "host"),
        "network": knob("VW_ENGINE_NETWORK", "vllm-warden_default"),
    }))
    .unwrap()
}

async fn golden(name: &str) {
    let case = read_json(&fixtures().join(format!("cases/{name}.json")));
    let expected = read_json(&fixtures().join(format!("expected/{name}.json")));
    let want_requests = expected["requests"].as_array().unwrap().clone();
    let fake = FakeDaemon::replay(want_requests.clone()).await;
    let tmp = tempfile::tempdir().unwrap();
    let config_paths = match case.get("docker_config") {
        Some(cfg) => {
            let p = tmp.path().join("config.json");
            std::fs::write(&p, cfg.to_string()).unwrap();
            vec![p]
        }
        // No config anywhere: the host's own never applies.
        None => vec![],
    };
    let timeout = case
        .get("client_timeout")
        .and_then(Value::as_f64)
        .map_or(Duration::from_secs(60), Duration::from_secs_f64);
    let table = EngineTable::with_docker(DockerSettings {
        host: Some(format!("unix://{}", fake.socket().display())),
        timeout,
        config_paths,
    });
    let log_dir = tmp.path().join("logs");
    let req = spawn_request(&case, &log_dir);
    let model_id = req.model_id.clone();

    let mut results = json!({
        "pid": null, "host": null, "returncode": null, "stats": null, "error": null, "log": null,
    });
    let mut run = None;
    for step in case["steps"].as_array().unwrap() {
        let step = step.as_str().unwrap();
        let (verb, arg) = step.split_once(':').unwrap_or((step, ""));
        match verb {
            "spawn" => match table.spawn_docker(req.clone()).await {
                Ok(s) => {
                    results["pid"] = json!(s.pid);
                    results["host"] = json!(s.host);
                    run = Some(s.run_id);
                    assert!(
                        fake.wait_until(SETTLE, pump_inspected).await,
                        "{name}: the log pump never sent its requests"
                    );
                }
                Err(e) => {
                    results["error"] = error_json(&e);
                    break;
                }
            },
            "stats" => match table.stats(run.as_deref().unwrap()).await {
                StatsOutcome::Stats(v) => results["stats"] = json!(v),
                other => panic!("{name}: stats: {other:?}"),
            },
            // The replay already answers with the recorded exit.
            "exit" => {}
            "wait" => match table.wait(run.as_deref().unwrap(), SETTLE).await {
                Some(WaitOutcome::Exited(rc)) => results["returncode"] = json!(rc),
                other => panic!("{name}: wait: {other:?}"),
            },
            "terminate" => {
                let grace = Duration::from_secs_f64(arg.parse().unwrap());
                let rc = tokio::time::timeout(
                    grace + Duration::from_secs(30),
                    table.terminate(run.as_deref().unwrap(), grace),
                )
                .await
                .expect("terminate is bounded")
                .expect("a known run")
                .expect("a docker run always gives a code");
                results["returncode"] = json!(rc);
            }
            other => panic!("unknown step {other}"),
        }
    }
    if run.is_some() {
        // The pump writes after its stream ends: wait for the frames' bytes, bounded.
        let want: String = case["daemon"]["log_frames"]
            .as_array()
            .map(|fs| fs.iter().map(|f| f[1].as_str().unwrap()).collect())
            .unwrap_or_default();
        let log_path = log_dir.join(format!("{model_id}.log"));
        let deadline = tokio::time::Instant::now() + SETTLE;
        loop {
            let text = std::fs::read_to_string(&log_path).unwrap_or_default();
            if text.split_once('\n').is_some_and(|(_, rest)| rest == want) {
                break;
            }
            if tokio::time::Instant::now() >= deadline {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        let text = std::fs::read_to_string(&log_path).ok();
        results["log"] = json!(text.map(|t| match t.split_once('\n') {
            Some((first, rest)) if !first.is_empty() => format!("<SENTINEL>\n{rest}"),
            _ => t,
        }));
    }
    if results["host"].is_null() {
        // A failed spawn has no answer; Python's driver still names the container.
        results["host"] = json!(container_name(&model_id, req.backend.as_deref()));
    }

    let got: Vec<Value> = fake.requests();
    let want: Vec<Value> = want_requests
        .iter()
        .map(|r| {
            let mut r = r.clone();
            r.as_object_mut().unwrap().remove("response");
            r
        })
        .collect();
    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
        assert_eq!(g, w, "{name}: request {i} differs");
    }
    assert_eq!(got.len(), want.len(), "{name}: request count; got {got:#?}");

    let mut want_results = expected["results"].clone();
    // Of the error only the status and the daemon's message are the parity contract.
    if let Some(e) = want_results["error"].as_object().cloned() {
        want_results["error"] = json!({"status": e["status"], "explanation": e["explanation"]});
    }
    assert_eq!(results, want_results, "{name}: results");
    if let Some(run_id) = run {
        // Leave nothing running past the test.
        let _ = table.terminate(&run_id, Duration::ZERO).await;
    }
}

macro_rules! goldens {
    ($($name:ident),* $(,)?) => {
        const CASES: &[&str] = &[$(stringify!($name)),*];
        mod golden {
            $(
                #[tokio::test]
                async fn $name() {
                    super::golden(stringify!($name)).await;
                }
            )*
        }
    };
}

goldens!(
    exit_nonzero_wait,
    logs_two_frames,
    spawn_all_gpus,
    spawn_basic_vllm,
    spawn_create_fails,
    spawn_gpus_2_3,
    spawn_llamacpp_name,
    spawn_no_ipc_no_network,
    spawn_pid_late,
    spawn_pull_fails,
    spawn_pull_with_auth,
    spawn_pulls_missing_image,
    spawn_removes_leftover,
    spawn_shm_custom,
    stats_fails,
    stats_ok,
    terminate_after_exit,
    terminate_running,
    terminate_stop_times_out,
);

#[test]
fn every_case_has_a_golden_test() {
    let mut names: Vec<String> = std::fs::read_dir(fixtures().join("cases"))
        .unwrap()
        .map(|e| {
            e.unwrap()
                .path()
                .file_stem()
                .unwrap()
                .to_string_lossy()
                .into_owned()
        })
        .collect();
    names.sort();
    assert_eq!(names, CASES);
}
