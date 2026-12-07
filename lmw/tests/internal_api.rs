//! The start-up order, end to end: the real `lmw` binary starts the internal API before
//! the child, so the child's very first action can call it.

use std::path::{Path, PathBuf};
use std::process::{Command, ExitStatus, Stdio};
use std::time::{Duration, Instant};

/// Whether `text` has a run of 64 or more lowercase hex chars (a secret's shape).
fn has_secret_shaped_run(text: &str) -> bool {
    let mut run = 0;
    for c in text.bytes() {
        if c.is_ascii_digit() || (b'a'..=b'f').contains(&c) {
            run += 1;
            if run >= 64 {
                return true;
            }
        } else {
            run = 0;
        }
    }
    false
}

/// Runs the real `lmw` with `lmw-probe-url <out>` as the app (and `extra` env), until it
/// exits on its own (the stand-in exits before it is ever ready); returns lmw's exit
/// status and its stderr.
fn run_lmw(dir: &Path, out: &Path, extra: &[(&str, &Path)]) -> (ExitStatus, String) {
    let sql_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../app/db/sql");
    let python_cmd =
        shell_words::join([env!("CARGO_BIN_EXE_lmw-probe-url"), out.to_str().unwrap()]);

    let mut cmd = Command::new(env!("CARGO_BIN_EXE_lmw"));
    cmd.env_clear();
    for (k, v) in extra {
        cmd.env(k, v);
    }
    let mut lmw = cmd
        .env("PATH", std::env::var_os("PATH").unwrap_or_default())
        .env("VW_DATA_DIR", dir.join("data"))
        .env("LMW_SQL_DIR", sql_dir.canonicalize().unwrap())
        .env("VW_LISTEN", "127.0.0.1:0")
        .env("LMW_PYTHON_CMD", python_cmd)
        .env("LMW_PLATFORM_PROFILE", "linux")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    // Drained while lmw runs, so a chatty lmw can never fill the pipe and block.
    let mut pipe = lmw.stderr.take().unwrap();
    let drain = std::thread::spawn(move || {
        use std::io::Read;
        let mut s = String::new();
        pipe.read_to_string(&mut s).unwrap();
        s
    });

    // The stand-in exits once it has written the status, before it was ever "ready", so
    // lmw exits 1 on its own; wait for that (bounded).
    let deadline = Instant::now() + Duration::from_secs(60);
    let status = loop {
        if let Some(status) = lmw.try_wait().unwrap() {
            break status;
        }
        if Instant::now() > deadline {
            let _ = lmw.kill();
            panic!("lmw did not exit after its child did");
        }
        std::thread::sleep(Duration::from_millis(50));
    };
    let stderr = drain.join().unwrap();
    (status, stderr)
}

#[test]
fn internal_api_is_up_before_the_child_starts() {
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("status");
    let (status, stderr) = run_lmw(dir.path(), &out, &[]);

    assert_eq!(
        std::fs::read_to_string(&out).unwrap_or_else(|e| panic!("{e}; lmw said:\n{stderr}")),
        "200\n",
        "lmw said:\n{stderr}"
    );
    assert_eq!(status.code(), Some(1), "{stderr}");

    let api = stderr
        .find("lmw: internal API on 127.0.0.1:")
        .unwrap_or_else(|| panic!("no internal API line:\n{stderr}"));
    let app = stderr
        .find("lmw: python app on 127.0.0.1:")
        .unwrap_or_else(|| panic!("no python app line:\n{stderr}"));
    assert!(api < app, "{stderr}");
    assert!(!has_secret_shaped_run(&stderr), "{stderr}");
}

/// The app spawned an engine and died during start-up: `lmw` stops the engine before it
/// exits (the start-up failure path in `main`, after the internal API is up).
#[test]
fn lmw_stops_the_engines_still_running() {
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join("status");
    let engine_out = dir.path().join("engine");
    let (status, stderr) = run_lmw(
        dir.path(),
        &out,
        &[("LMW_PROBE_ENGINE_OUT", engine_out.as_path())],
    );
    let line =
        std::fs::read_to_string(&engine_out).unwrap_or_else(|e| panic!("{e}; lmw said:\n{stderr}"));
    let body = line
        .strip_prefix("200 ")
        .unwrap_or_else(|| panic!("the spawn failed: {line}; lmw said:\n{stderr}"));
    let v: serde_json::Value = serde_json::from_str(body.trim()).unwrap();
    let pid = v["pid"].as_i64().unwrap() as libc::pid_t;
    // lmw reaped it (it is lmw's child), so the pid is gone, not a zombie.
    if unsafe { libc::kill(pid, 0) } == 0 {
        unsafe { libc::killpg(pid, libc::SIGKILL) };
        panic!("engine pid {pid} outlived lmw; lmw said:\n{stderr}");
    }
    assert_eq!(status.code(), Some(1), "{stderr}");
    assert!(
        stderr.contains("lmw: stopping 1 engine(s) still running\n"),
        "{stderr}"
    );
    assert!(!has_secret_shaped_run(&stderr), "{stderr}");
}
