//! The engine table end to end, with `sh -c` stand-ins for the engines: spawn in a new
//! session with exactly the given env, long-poll wait, group terminate.

use std::collections::BTreeMap;
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::time::{Duration, Instant};

use lmw::engine::table::{EngineTable, SpawnError, SpawnRequest, Spawned, WaitOutcome};

const SENTINEL: &str = "===== vllm-warden run ";

/// Kills what a test started when it ends, passing or not: the process group of each run
/// still running (a run that exited is reaped, so its pid may already be someone else's),
/// and the single pid of each extra process (not a group leader).
#[derive(Default)]
struct Reap {
    runs: Vec<(EngineTable, String, i32)>,
    pids: Vec<i32>,
}

impl Reap {
    fn add(&mut self, t: &EngineTable, s: &Spawned) {
        self.runs.push((t.clone(), s.run_id.clone(), s.pid as i32));
    }

    fn add_pid(&mut self, pid: i32) {
        self.pids.push(pid);
    }
}

impl Drop for Reap {
    fn drop(&mut self) {
        for (t, run_id, pid) in &self.runs {
            if t.is_running(run_id) {
                unsafe {
                    libc::killpg(*pid, libc::SIGKILL);
                }
            }
        }
        for &pid in &self.pids {
            unsafe {
                libc::kill(pid, libc::SIGKILL);
            }
        }
    }
}

/// `terminate`, with an engine that did not exit after SIGKILL failing the test.
async fn term(t: &EngineTable, run_id: &str, grace: Duration) -> Option<i32> {
    t.terminate(run_id, grace)
        .await
        .map(|r| r.expect("the engine exited"))
}

fn req(dir: &Path, model_id: &str, argv: &[&str], env: &[(&str, &str)]) -> SpawnRequest {
    SpawnRequest {
        model_id: model_id.to_string(),
        argv: argv.iter().map(|s| s.to_string()).collect(),
        env: env
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect::<BTreeMap<_, _>>(),
        log_dir: dir.to_path_buf(),
        log_max_bytes: 0,
    }
}

fn sh(dir: &Path, model_id: &str, script: &str) -> SpawnRequest {
    req(
        dir,
        model_id,
        &["sh", "-c", script],
        &[("PATH", "/bin:/usr/bin")],
    )
}

fn log_text(dir: &Path, model_id: &str) -> String {
    fs::read_to_string(dir.join(format!("{model_id}.log"))).unwrap_or_default()
}

/// The log lines after the run's sentinel.
fn run_lines(dir: &Path, model_id: &str, run_id: &str) -> Vec<String> {
    let text = log_text(dir, model_id);
    let mut lines = text.lines();
    for l in lines.by_ref() {
        if l.starts_with(SENTINEL) && l.contains(run_id) {
            break;
        }
    }
    lines.map(str::to_string).collect()
}

/// Waits until the run's log has a line starting with `prefix`; returns that line.
async fn wait_for_line(dir: &Path, model_id: &str, run_id: &str, prefix: &str) -> String {
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        if let Some(l) = run_lines(dir, model_id, run_id)
            .into_iter()
            .find(|l| l.starts_with(prefix))
        {
            return l;
        }
        assert!(Instant::now() < deadline, "no line {prefix:?} in the log");
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

/// Whether `pid` is a live process (a zombie counts as gone: in a container an orphan's
/// new parent may not reap it at once).
fn alive(pid: i32) -> bool {
    if unsafe { libc::kill(pid, 0) } != 0 {
        return false;
    }
    #[cfg(target_os = "linux")]
    {
        match fs::read_to_string(format!("/proc/{pid}/stat")) {
            Ok(s) => s
                .rsplit(')')
                .next()
                .and_then(|rest| rest.trim_start().chars().next())
                .is_some_and(|state| state != 'Z'),
            Err(_) => false,
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let out = std::process::Command::new("ps")
            .args(["-o", "stat=", "-p", &pid.to_string()])
            .output()
            .unwrap();
        let stat = String::from_utf8_lossy(&out.stdout).trim().to_string();
        !stat.is_empty() && !stat.starts_with('Z')
    }
}

async fn assert_gone(pid: i32) {
    let deadline = Instant::now() + Duration::from_secs(3);
    while alive(pid) {
        assert!(Instant::now() < deadline, "pid {pid} is still alive");
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

async fn spawn(t: &EngineTable, reap: &mut Reap, r: SpawnRequest) -> Spawned {
    let s = t.spawn(r).await.expect("spawn");
    reap.add(t, &s);
    s
}

const LONG: Duration = Duration::from_secs(10);

/// Bounds a terminate, so a regression (e.g. a group signal that reaches nothing) fails the
/// test instead of hanging it.
async fn bounded<F: std::future::Future>(f: F) -> F::Output {
    tokio::time::timeout(Duration::from_secs(20), f)
        .await
        .expect("did not finish in 20 s")
}

#[tokio::test]
async fn spawn_returns_pid_and_logs_output() {
    let d = tempfile::tempdir().unwrap();
    let (t, mut reap) = (EngineTable::new(), Reap::default());
    let s = spawn(
        &t,
        &mut reap,
        sh(
            d.path(),
            "m",
            "echo \"pid $$\"; echo out-line; echo err-line >&2",
        ),
    )
    .await;
    assert_eq!(s.run_id.len(), 32);
    assert!(s.pid > 0);
    assert_eq!(t.wait(&s.run_id, LONG).await, Some(WaitOutcome::Exited(0)));
    let text = log_text(d.path(), "m");
    let first = text.lines().next().unwrap();
    assert!(first.starts_with(&format!("{SENTINEL}{} started ", s.run_id)));
    assert_eq!(
        run_lines(d.path(), "m", &s.run_id),
        vec![
            format!("pid {}", s.pid),
            "out-line".into(),
            "err-line".into()
        ]
    );
}

#[tokio::test]
async fn spawn_env_is_exactly_spec_env() {
    std::env::set_var("LMW_ENGINE_TABLE_LEAK", "must-not-reach-the-engine");
    let d = tempfile::tempdir().unwrap();
    let (t, mut reap) = (EngineTable::new(), Reap::default());
    let s = spawn(
        &t,
        &mut reap,
        req(
            d.path(),
            "m",
            &["env"],
            &[
                ("PATH", "/bin:/usr/bin"),
                ("FOO", "bar baz"),
                ("CUDA_VISIBLE_DEVICES", "0"),
            ],
        ),
    )
    .await;
    assert_eq!(t.wait(&s.run_id, LONG).await, Some(WaitOutcome::Exited(0)));
    let mut lines = run_lines(d.path(), "m", &s.run_id);
    lines.sort();
    assert_eq!(
        lines,
        vec![
            "CUDA_VISIBLE_DEVICES=0",
            "FOO=bar baz",
            "PATH=/bin:/usr/bin"
        ]
    );
    assert!(!log_text(d.path(), "m").contains("LMW_ENGINE_TABLE_LEAK"));
}

#[tokio::test]
async fn spawn_resolves_argv0_on_spec_path() {
    let d = tempfile::tempdir().unwrap();
    let bin = d.path().join("bin");
    fs::create_dir(&bin).unwrap();
    let script = bin.join("fake-engine");
    fs::write(&script, "#!/bin/sh\necho \"fake-engine ran with $1\"\n").unwrap();
    fs::set_permissions(&script, fs::Permissions::from_mode(0o755)).unwrap();
    let (t, mut reap) = (EngineTable::new(), Reap::default());
    let s = spawn(
        &t,
        &mut reap,
        req(
            d.path(),
            "m",
            &["fake-engine", "--port=1"],
            &[("PATH", bin.to_str().unwrap())],
        ),
    )
    .await;
    assert_eq!(t.wait(&s.run_id, LONG).await, Some(WaitOutcome::Exited(0)));
    assert_eq!(
        run_lines(d.path(), "m", &s.run_id),
        vec!["fake-engine ran with --port=1"]
    );
}

#[tokio::test]
async fn spawn_without_path_uses_defpath() {
    let d = tempfile::tempdir().unwrap();
    let (t, mut reap) = (EngineTable::new(), Reap::default());
    // `$0` is sh's own argv[0]: the bare name is kept, as Python passes it.
    let s = spawn(
        &t,
        &mut reap,
        req(d.path(), "m", &["sh", "-c", "echo \"zero=$0\""], &[]),
    )
    .await;
    assert_eq!(t.wait(&s.run_id, LONG).await, Some(WaitOutcome::Exited(0)));
    assert_eq!(run_lines(d.path(), "m", &s.run_id), vec!["zero=sh"]);
}

#[tokio::test]
async fn spawn_is_session_leader() {
    let d = tempfile::tempdir().unwrap();
    let (t, mut reap) = (EngineTable::new(), Reap::default());
    let s = spawn(
        &t,
        &mut reap,
        sh(d.path(), "m", "echo \"pid $$\"; exec sleep 600"),
    )
    .await;
    let line = wait_for_line(d.path(), "m", &s.run_id, "pid ").await;
    assert_eq!(line, format!("pid {}", s.pid));
    let pid = s.pid as libc::pid_t;
    let (pgid, sid) = unsafe { (libc::getpgid(pid), libc::getsid(pid)) };
    assert_eq!(pgid, pid, "pgrp == pid");
    assert_eq!(sid, pid, "sid == pid");
    assert_eq!(
        bounded(term(&t, &s.run_id, Duration::from_secs(5))).await,
        Some(-libc::SIGTERM)
    );
}

#[tokio::test]
async fn spawn_missing_binary_is_exec_error() {
    let d = tempfile::tempdir().unwrap();
    let t = EngineTable::new();
    for argv0 in ["no-such-engine-xyz", "/nonexistent/no-such-engine-xyz"] {
        let r = req(
            d.path(),
            "m",
            &[argv0, "--x"],
            &[("PATH", d.path().to_str().unwrap())],
        );
        match t.spawn(r).await {
            Err(SpawnError::Exec(e, name)) => {
                assert_eq!(e.raw_os_error(), Some(libc::ENOENT), "{e}");
                assert_eq!(name, argv0);
            }
            other => panic!("expected an exec error, got {other:?}"),
        }
    }
    assert_eq!(t.running(), 0);
}

#[tokio::test]
async fn spawn_empty_argv_is_refused() {
    let d = tempfile::tempdir().unwrap();
    let t = EngineTable::new();
    assert!(matches!(
        t.spawn(req(d.path(), "m", &[], &[])).await,
        Err(SpawnError::EmptyArgv)
    ));
}

#[tokio::test]
async fn stdin_is_null() {
    // Give this test process a pipe for stdin (cargo's may already be /dev/null), so an
    // inherited stdin would show.
    let mut fds = [0; 2];
    let saved = unsafe {
        assert_eq!(libc::pipe(fds.as_mut_ptr()), 0);
        let saved = libc::dup(0);
        libc::dup2(fds[0], 0);
        saved
    };
    let d = tempfile::tempdir().unwrap();
    let (t, mut reap) = (EngineTable::new(), Reap::default());
    let s = t
        .spawn(sh(
            d.path(),
            "m",
            "if [ /dev/fd/0 -ef /dev/null ]; then echo stdin-null; else echo stdin-other; fi",
        ))
        .await;
    unsafe {
        libc::dup2(saved, 0);
        libc::close(saved);
        libc::close(fds[0]);
        libc::close(fds[1]);
    }
    let s = s.expect("spawn");
    reap.add(&t, &s);
    assert_eq!(t.wait(&s.run_id, LONG).await, Some(WaitOutcome::Exited(0)));
    assert_eq!(run_lines(d.path(), "m", &s.run_id), vec!["stdin-null"]);
}

#[tokio::test]
async fn spawn_inherits_only_stdio() {
    // A non-CLOEXEC fd in this process (as a C library or lmw's own parent could leave),
    // at a free number >= 100 (below macOS's default soft RLIMIT_NOFILE of 256), so no
    // other test's fd is touched.
    let leaked = unsafe {
        let fd = libc::open(c"/dev/null".as_ptr(), libc::O_RDONLY);
        assert!(fd >= 0);
        let high = libc::fcntl(fd, libc::F_DUPFD, 100);
        libc::close(fd);
        assert!(high >= 100);
        assert_eq!(libc::fcntl(high, libc::F_GETFD) & libc::FD_CLOEXEC, 0);
        high
    };
    let d = tempfile::tempdir().unwrap();
    let (t, mut reap) = (EngineTable::new(), Reap::default());
    // Probe candidate fds with the shell's own builtin `[ -e /dev/fd/N ]` (a stat in the
    // shell, opening nothing) BEFORE anything else runs, so the listing is exactly what
    // the child inherited. `ls /dev/fd` is not portable here: it holds fds of its own while
    // listing (one on Linux, two on macOS). A redirection probe (`: <&N`) would not do
    // either: dash rejects fd numbers >= 10. Range 0..=127 covers the leaked fd (>= 100)
    // and its neighbours.
    let probe = "n=0; while [ $n -le 127 ]; do [ -e /dev/fd/$n ] && echo $n; n=$((n+1)); done";
    let s = t.spawn(sh(d.path(), "m", probe)).await;
    unsafe {
        libc::close(leaked);
    }
    let s = s.expect("spawn");
    reap.add(&t, &s);
    assert_eq!(t.wait(&s.run_id, LONG).await, Some(WaitOutcome::Exited(0)));
    let fds = run_lines(d.path(), "m", &s.run_id).join(" ");
    let mut fds: Vec<&str> = fds.split_whitespace().collect();
    fds.sort();
    // Only stdio: the leaked fd (and anything else) must not have crossed exec.
    assert_eq!(fds, vec!["0", "1", "2"], "leaked fd {leaked}");
}

#[tokio::test]
async fn wait_long_polls_then_exits() {
    let d = tempfile::tempdir().unwrap();
    let (t, mut reap) = (EngineTable::new(), Reap::default());
    let s = spawn(&t, &mut reap, sh(d.path(), "m", "sleep 1; exit 3")).await;
    let t0 = Instant::now();
    assert_eq!(
        t.wait(&s.run_id, Duration::from_millis(200)).await,
        Some(WaitOutcome::Running)
    );
    let took = t0.elapsed();
    assert!(took >= Duration::from_millis(190), "{took:?}");
    assert!(took < Duration::from_millis(900), "{took:?}");
    assert_eq!(t.running(), 1);
    assert_eq!(t.wait(&s.run_id, LONG).await, Some(WaitOutcome::Exited(3)));
    assert_eq!(t.running(), 0);
}

#[tokio::test]
async fn exit_by_signal_is_negative() {
    let d = tempfile::tempdir().unwrap();
    let (t, mut reap) = (EngineTable::new(), Reap::default());
    let s = spawn(&t, &mut reap, sh(d.path(), "m", "kill -9 $$")).await;
    assert_eq!(t.wait(&s.run_id, LONG).await, Some(WaitOutcome::Exited(-9)));
}

#[tokio::test]
async fn terminate_kills_the_group_after_grace() {
    let d = tempfile::tempdir().unwrap();
    let (t, mut reap) = (EngineTable::new(), Reap::default());
    // The leader traps TERM and keeps going; its worker (same group) ignores TERM.
    let s = spawn(
        &t,
        &mut reap,
        sh(
            d.path(),
            "m",
            "trap 'echo got-term' TERM; \
             sh -c 'trap \"\" TERM; exec sleep 600' & \
             echo \"bg $!\"; \
             while :; do sleep 0.1; done",
        ),
    )
    .await;
    let bg: i32 = wait_for_line(d.path(), "m", &s.run_id, "bg ")
        .await
        .trim_start_matches("bg ")
        .parse()
        .unwrap();
    reap.add_pid(bg);
    assert!(alive(bg));
    let t0 = Instant::now();
    let rc = bounded(term(&t, &s.run_id, Duration::from_millis(300))).await;
    assert_eq!(rc, Some(-9));
    let took = t0.elapsed();
    assert!(took >= Duration::from_millis(290), "{took:?}");
    assert!(took < Duration::from_secs(2), "{took:?}");
    assert!(log_text(d.path(), "m").contains("got-term"));
    assert_gone(s.pid as i32).await;
    assert_gone(bg).await;
    assert_eq!(t.running(), 0);
}

#[tokio::test]
async fn terminate_graceful_exit_returns_code() {
    let d = tempfile::tempdir().unwrap();
    let (t, mut reap) = (EngineTable::new(), Reap::default());
    let s = spawn(
        &t,
        &mut reap,
        sh(
            d.path(),
            "m",
            "trap 'exit 0' TERM; echo ready; while :; do sleep 0.1; done",
        ),
    )
    .await;
    wait_for_line(d.path(), "m", &s.run_id, "ready").await;
    let t0 = Instant::now();
    assert_eq!(bounded(term(&t, &s.run_id, LONG)).await, Some(0));
    assert!(t0.elapsed() < Duration::from_secs(3));
}

#[tokio::test]
async fn terminate_after_exit_returns_code_at_once() {
    let d = tempfile::tempdir().unwrap();
    let (t, mut reap) = (EngineTable::new(), Reap::default());
    let s = spawn(&t, &mut reap, sh(d.path(), "m", "exit 5")).await;
    let deadline = Instant::now() + LONG;
    while t.running() > 0 {
        assert!(Instant::now() < deadline);
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    let t0 = Instant::now();
    assert_eq!(
        bounded(term(&t, &s.run_id, Duration::from_secs(30))).await,
        Some(5)
    );
    assert!(t0.elapsed() < Duration::from_secs(1));
    // Read once, still kept: a retry gets the same code.
    assert_eq!(
        bounded(term(&t, &s.run_id, Duration::from_secs(30))).await,
        Some(5)
    );
    assert_eq!(
        t.wait(&s.run_id, Duration::ZERO).await,
        Some(WaitOutcome::Exited(5))
    );
}

#[tokio::test]
async fn wait_after_exit_read_returns_same_code_again() {
    // A wait answer lost in transport is retried: the retry must see the real code.
    let d = tempfile::tempdir().unwrap();
    let (t, mut reap) = (EngineTable::new(), Reap::default());
    let s = spawn(&t, &mut reap, sh(d.path(), "m", "exit 3")).await;
    assert_eq!(t.wait(&s.run_id, LONG).await, Some(WaitOutcome::Exited(3)));
    assert_eq!(t.wait(&s.run_id, LONG).await, Some(WaitOutcome::Exited(3)));
    assert_eq!(
        bounded(term(&t, &s.run_id, Duration::from_secs(30))).await,
        Some(3)
    );
}

#[tokio::test]
async fn two_waiters_get_the_same_code() {
    let d = tempfile::tempdir().unwrap();
    let (t, mut reap) = (EngineTable::new(), Reap::default());
    let s = spawn(&t, &mut reap, sh(d.path(), "m", "sleep 0.5; exit 7")).await;
    let (a, b) = tokio::join!(t.wait(&s.run_id, LONG), t.wait(&s.run_id, LONG));
    assert_eq!(a, Some(WaitOutcome::Exited(7)));
    assert_eq!(b, Some(WaitOutcome::Exited(7)));
}

#[tokio::test]
async fn waiter_and_terminate_get_the_same_code() {
    let d = tempfile::tempdir().unwrap();
    let (t, mut reap) = (EngineTable::new(), Reap::default());
    let s = spawn(&t, &mut reap, sh(d.path(), "m", "exec sleep 600")).await;
    let (a, b) = tokio::join!(
        t.wait(&s.run_id, LONG),
        bounded(term(&t, &s.run_id, Duration::from_secs(5)))
    );
    assert_eq!(a, Some(WaitOutcome::Exited(-libc::SIGTERM)));
    assert_eq!(b, Some(-libc::SIGTERM));
}

#[tokio::test]
async fn exited_runs_capped_at_256() {
    let d = tempfile::tempdir().unwrap();
    let (t, mut reap) = (EngineTable::new(), Reap::default());
    let mut ids = Vec::new();
    for i in 0..260 {
        let s = spawn(
            &t,
            &mut reap,
            sh(d.path(), "m", &format!("exit {}", i % 100)),
        )
        .await;
        ids.push(s.run_id);
        // Exit in spawn order, so "newest" is well defined.
        let deadline = Instant::now() + LONG;
        while t.running() > 0 {
            assert!(Instant::now() < deadline);
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
    }
    for id in &ids[..4] {
        assert_eq!(t.wait(id, Duration::ZERO).await, None, "evicted");
    }
    for (i, id) in ids.iter().enumerate().skip(4) {
        assert_eq!(
            t.wait(id, Duration::ZERO).await,
            Some(WaitOutcome::Exited((i % 100) as i32))
        );
    }
}

#[tokio::test]
async fn terminate_all_stops_every_running_engine() {
    let d = tempfile::tempdir().unwrap();
    let (t, mut reap) = (EngineTable::new(), Reap::default());
    let done = spawn(&t, &mut reap, sh(d.path(), "done", "exit 0")).await;
    let mut pids = Vec::new();
    for i in 0..3 {
        // One of them ignores TERM, so it takes the SIGKILL after the grace.
        let script = if i == 0 {
            "trap '' TERM; echo ready; while :; do sleep 0.1; done"
        } else {
            "echo ready; exec sleep 600"
        };
        let s = spawn(&t, &mut reap, sh(d.path(), &format!("e{i}"), script)).await;
        wait_for_line(d.path(), &format!("e{i}"), &s.run_id, "ready").await;
        pids.push(s.pid as i32);
    }
    let deadline = Instant::now() + LONG;
    while t.running() > 3 {
        assert!(Instant::now() < deadline);
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert_eq!(t.running(), 3);
    let t0 = Instant::now();
    let n = bounded(t.terminate_all(Duration::from_millis(500))).await;
    assert_eq!(n, 3);
    // Concurrently: one grace period, not three.
    assert!(t0.elapsed() < Duration::from_secs(3), "{:?}", t0.elapsed());
    assert_eq!(t.running(), 0);
    for pid in pids {
        assert_gone(pid).await;
    }
    // The exited run was not one of them and still holds its code.
    assert_eq!(
        t.wait(&done.run_id, Duration::ZERO).await,
        Some(WaitOutcome::Exited(0))
    );
}

#[tokio::test]
async fn unknown_run_is_none() {
    let t = EngineTable::new();
    assert_eq!(t.wait("nope", Duration::from_millis(10)).await, None);
    assert_eq!(term(&t, "nope", Duration::from_millis(10)).await, None);
    assert_eq!(t.running(), 0);
    assert_eq!(t.terminate_all(Duration::from_millis(10)).await, 0);
}

#[tokio::test]
async fn spawn_request_deserializes_from_the_wire_shape() {
    let r: SpawnRequest = serde_json::from_str(
        r#"{"model_id":"m","argv":["vllm","serve"],"env":{"PATH":"/x"},"log_dir":"/d","log_max_bytes":5}"#,
    )
    .unwrap();
    assert_eq!(r.argv, vec!["vllm", "serve"]);
    assert_eq!(r.env.get("PATH").map(String::as_str), Some("/x"));
    assert_eq!(r.log_dir, Path::new("/d"));
    assert_eq!(r.log_max_bytes, 5);
}

#[tokio::test]
async fn a_closed_table_refuses_spawns() {
    let d = tempfile::tempdir().unwrap();
    let t = EngineTable::new();
    t.close();
    match t.spawn(sh(d.path(), "m", "exec sleep 600")).await {
        Err(SpawnError::Closing) => {}
        other => panic!("expected Closing, got {other:?}"),
    }
    // Refused before any work: no log opened, nothing in the table.
    assert!(!d.path().join("m.log").exists());
    assert_eq!(t.running(), 0);
}

#[tokio::test]
async fn terminate_all_closes_the_table() {
    let d = tempfile::tempdir().unwrap();
    let t = EngineTable::new();
    assert_eq!(t.terminate_all(Duration::from_millis(10)).await, 0);
    assert!(matches!(
        t.spawn(sh(d.path(), "m", "exec sleep 600")).await,
        Err(SpawnError::Closing)
    ));
}

#[tokio::test]
async fn a_log_dir_that_cannot_be_made_names_the_dir() {
    // As Python's os.makedirs: the error's filename is the directory it could not make.
    let d = tempfile::tempdir().unwrap();
    let file = d.path().join("a-file");
    fs::write(&file, "").unwrap();
    let log_dir = file.join("logs");
    match EngineTable::new().spawn(sh(&log_dir, "m", "true")).await {
        Err(SpawnError::Log(e, path)) => {
            assert_eq!(e.raw_os_error(), Some(libc::ENOTDIR), "{e}");
            assert_eq!(path, log_dir);
        }
        other => panic!("expected Log, got {other:?}"),
    }
}

#[tokio::test]
async fn a_log_file_that_cannot_be_opened_names_the_file() {
    // As Python's open(): the error's filename is the log file.
    let d = tempfile::tempdir().unwrap();
    fs::create_dir(d.path().join("m.log")).unwrap();
    match EngineTable::new().spawn(sh(d.path(), "m", "true")).await {
        Err(SpawnError::Log(e, path)) => {
            assert_eq!(e.raw_os_error(), Some(libc::EISDIR), "{e}");
            assert_eq!(path, d.path().join("m.log"));
        }
        other => panic!("expected Log, got {other:?}"),
    }
}
