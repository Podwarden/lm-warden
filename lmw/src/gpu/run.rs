//! Running a probe command: the subprocess boundary the probe logic sits on.
//!
//! `TokioRunner` is the real one (`asyncio.create_subprocess_exec` plus `_kill_and_reap`
//! in `gpu.py`); `FakeRunner` answers from a golden-vector case (`tests/fixtures/gpu_probe`)
//! the way `generate.py`'s fake does.

use std::future::Future;
use std::process::Stdio;
use std::time::Duration;

use tokio::io::AsyncReadExt;
use tokio::process::Command;

/// How one run of a command ended.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RunOutcome {
    /// Exit 0, with stdout (invalid UTF-8 replaced).
    Ok(String),
    /// The program is not there (`FileNotFoundError`).
    NotFound,
    /// It did not finish within the timeout; it was killed and (within 1 s) reaped.
    TimedOut,
    /// A non-zero exit; a death by signal `n` is code `-n`, as Python's `returncode`.
    Exit {
        code: i32,
        stdout: Vec<u8>,
        stderr: Vec<u8>,
    },
    /// Any other failure to start it (not executable, out of processes).
    SpawnFailed(String),
}

pub trait Runner: Send + Sync + 'static {
    fn run(&self, argv: &[&str], timeout: Duration) -> impl Future<Output = RunOutcome> + Send;
}

/// How long a killed probe gets to be reaped (`_kill_and_reap`).
const REAP_WAIT: Duration = Duration::from_secs(1);

/// Runs the command for real: stdin closed, stdout and stderr read in full, killed on
/// timeout and then waited for at most 1 s, so a wedged driver cannot pile up children.
pub struct TokioRunner;

impl Runner for TokioRunner {
    async fn run(&self, argv: &[&str], timeout: Duration) -> RunOutcome {
        let Some((program, args)) = argv.split_first() else {
            return RunOutcome::SpawnFailed("empty command".into());
        };
        let mut child = match Command::new(program)
            .args(args)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true)
            .spawn()
        {
            Ok(child) => child,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return RunOutcome::NotFound,
            Err(e) => return RunOutcome::SpawnFailed(e.to_string()),
        };
        let mut out_pipe = child.stdout.take().expect("stdout is piped");
        let mut err_pipe = child.stderr.take().expect("stderr is piped");
        let finished = tokio::time::timeout(timeout, async {
            let mut stdout = Vec::new();
            let mut stderr = Vec::new();
            let (_, _, status) = tokio::join!(
                out_pipe.read_to_end(&mut stdout),
                err_pipe.read_to_end(&mut stderr),
                child.wait(),
            );
            (stdout, stderr, status)
        })
        .await;
        match finished {
            Err(_elapsed) => {
                let _ = child.start_kill();
                let _ = tokio::time::timeout(REAP_WAIT, child.wait()).await;
                RunOutcome::TimedOut
            }
            Ok((_, _, Err(e))) => RunOutcome::SpawnFailed(e.to_string()),
            Ok((stdout, stderr, Ok(status))) => {
                let code = status.code().unwrap_or_else(|| {
                    use std::os::unix::process::ExitStatusExt;
                    -status.signal().unwrap_or(0)
                });
                if code == 0 {
                    RunOutcome::Ok(String::from_utf8_lossy(&stdout).into_owned())
                } else {
                    RunOutcome::Exit {
                        code,
                        stdout,
                        stderr,
                    }
                }
            }
        }
    }
}

/// The test doubles, only with the `test-support` feature (never in a release build).
#[cfg(feature = "test-support")]
mod fake {
    use std::collections::HashMap;
    use std::sync::Mutex;
    use std::time::Duration;

    use super::{RunOutcome, Runner};

    /// One command's scripted answer in a golden-vector case.
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub enum FakeAnswer {
        Absent,
        Timeout,
        Exit {
            code: i32,
            stdout: String,
            stderr: String,
        },
    }

    /// Test double: answers each command from a golden-vector case, keyed by the argv joined
    /// by one space. A command not listed is absent; `{"timeout": true}` times out at once
    /// (the caller still reports its own timeout). Records every command it was asked for.
    #[derive(Debug, Default)]
    pub struct FakeRunner {
        answers: HashMap<String, FakeAnswer>,
        calls: Mutex<Vec<String>>,
    }

    impl FakeRunner {
        pub fn new(answers: impl IntoIterator<Item = (String, FakeAnswer)>) -> FakeRunner {
            FakeRunner {
                answers: answers.into_iter().collect(),
                calls: Mutex::new(Vec::new()),
            }
        }

        /// From a case file's `commands` object.
        pub fn from_case(case: &serde_json::Value) -> FakeRunner {
            let mut answers = HashMap::new();
            if let Some(commands) = case.get("commands").and_then(|c| c.as_object()) {
                for (argv, spec) in commands {
                    let flag = |k: &str| spec.get(k).and_then(|v| v.as_bool()).unwrap_or(false);
                    let text = |k: &str| {
                        spec.get(k)
                            .and_then(|v| v.as_str())
                            .unwrap_or_default()
                            .to_string()
                    };
                    let answer = if flag("absent") {
                        FakeAnswer::Absent
                    } else if flag("timeout") {
                        FakeAnswer::Timeout
                    } else {
                        FakeAnswer::Exit {
                            code: spec.get("exit").and_then(|v| v.as_i64()).unwrap_or(0) as i32,
                            stdout: text("stdout"),
                            stderr: text("stderr"),
                        }
                    };
                    answers.insert(argv.clone(), answer);
                }
            }
            FakeRunner::new(answers)
        }

        /// Every command run so far, argv joined by one space.
        pub fn calls(&self) -> Vec<String> {
            self.calls.lock().unwrap_or_else(|p| p.into_inner()).clone()
        }

        pub fn clear_calls(&self) {
            self.calls.lock().unwrap_or_else(|p| p.into_inner()).clear();
        }
    }

    impl Runner for FakeRunner {
        async fn run(&self, argv: &[&str], _timeout: Duration) -> RunOutcome {
            let key = argv.join(" ");
            self.calls
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .push(key.clone());
            match self.answers.get(&key) {
                None | Some(FakeAnswer::Absent) => RunOutcome::NotFound,
                Some(FakeAnswer::Timeout) => RunOutcome::TimedOut,
                Some(FakeAnswer::Exit {
                    code: 0, stdout, ..
                }) => RunOutcome::Ok(stdout.clone()),
                Some(FakeAnswer::Exit {
                    code,
                    stdout,
                    stderr,
                }) => RunOutcome::Exit {
                    code: *code,
                    stdout: stdout.clone().into_bytes(),
                    stderr: stderr.clone().into_bytes(),
                },
            }
        }
    }
}

#[cfg(feature = "test-support")]
pub use fake::{FakeAnswer, FakeRunner};

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    #[tokio::test]
    async fn tokio_runner_returns_stdout() {
        let out = TokioRunner
            .run(
                &["sh", "-c", "echo hello; echo oops >&2"],
                Duration::from_secs(5),
            )
            .await;
        assert_eq!(out, RunOutcome::Ok("hello\n".into()));
    }

    #[tokio::test]
    async fn tokio_runner_reports_a_non_zero_exit_with_both_streams() {
        let out = TokioRunner
            .run(
                &[
                    "sh",
                    "-c",
                    "echo 'Failed to initialize NVML'; echo e >&2; exit 255",
                ],
                Duration::from_secs(5),
            )
            .await;
        assert_eq!(
            out,
            RunOutcome::Exit {
                code: 255,
                stdout: b"Failed to initialize NVML\n".to_vec(),
                stderr: b"e\n".to_vec(),
            }
        );
    }

    #[tokio::test]
    async fn tokio_runner_not_found() {
        let out = TokioRunner
            .run(&["/nonexistent/nvidia-smi"], Duration::from_secs(5))
            .await;
        assert_eq!(out, RunOutcome::NotFound);
    }

    #[tokio::test]
    async fn tokio_runner_kills_and_reaps_on_timeout() {
        let dir = tempfile::tempdir().unwrap();
        let pid_file = dir.path().join("pid");
        let script = format!("echo $$ > {}; sleep 60", pid_file.display());
        let started = Instant::now();
        let out = TokioRunner
            // 1 s, not 200 ms: under CI load `sh` can be killed before it writes its pid.
            .run(&["sh", "-c", &script], Duration::from_secs(1))
            .await;
        assert_eq!(out, RunOutcome::TimedOut);
        assert!(
            started.elapsed() < Duration::from_secs(3),
            "took {:?}",
            started.elapsed()
        );
        let pid: libc::pid_t = std::fs::read_to_string(&pid_file)
            .unwrap()
            .trim()
            .parse()
            .unwrap();
        // Killed and reaped: the pid is gone, not a zombie waiting for a wait().
        let alive = unsafe { libc::kill(pid, 0) } == 0;
        assert!(!alive, "process {pid} is still there");
    }

    #[tokio::test]
    async fn fake_runner_answers_like_generate_py() {
        let case = serde_json::json!({"commands": {
            "nvidia-smi a": {"stdout": "out", "stderr": "", "exit": 0},
            "nvidia-smi b": {"stdout": "x", "stderr": "y", "exit": 255},
            "nvidia-smi c": {"timeout": true},
            "nvidia-smi d": {"absent": true},
        }});
        let fake = FakeRunner::from_case(&case);
        let t = Duration::from_secs(5);
        assert_eq!(
            fake.run(&["nvidia-smi", "a"], t).await,
            RunOutcome::Ok("out".into())
        );
        assert_eq!(
            fake.run(&["nvidia-smi", "b"], t).await,
            RunOutcome::Exit {
                code: 255,
                stdout: b"x".to_vec(),
                stderr: b"y".to_vec()
            }
        );
        assert_eq!(
            fake.run(&["nvidia-smi", "c"], t).await,
            RunOutcome::TimedOut
        );
        assert_eq!(
            fake.run(&["nvidia-smi", "d"], t).await,
            RunOutcome::NotFound
        );
        assert_eq!(
            fake.run(&["nvidia-smi", "e"], t).await,
            RunOutcome::NotFound
        );
        assert_eq!(fake.calls().len(), 5);
    }
}
