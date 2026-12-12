//! The Python app as `lmw`'s child process.
//!
//! `lmw` starts it on a loopback port, waits until it answers `GET /healthz`, forwards to it,
//! and exits with its status when it dies, so the container restart policy (or the macOS
//! supervisor) restarts both: `lmw` never sits in front of a dead app answering 502s.
//!
//! The child runs in its own process group. A terminal's Ctrl-C reaches `lmw` alone, and
//! `lmw` turns it (or SIGTERM) into a SIGTERM to that group, then a SIGKILL after the grace
//! period or a second signal. The group is the app and anything it starts without a session
//! of its own (a `--workers` uvicorn's workers, say). The inference engines are not in it:
//! the app starts them in their own sessions (`start_new_session=True`) and stops them in
//! its own shutdown, which is why it gets a grace period at all.
//!
//! No `--timeout-keep-alive` is passed: `forward.rs`'s pool expiry (`POOL_IDLE`, 4 s) relies
//! on uvicorn's default of 5 s (pinned by tests/contract/test_lmw_process.py). Never lower
//! it in `LMW_PYTHON_CMD`.

use std::fmt;
use std::io;
use std::os::unix::process::ExitStatusExt;
use std::process::{ExitStatus, Stdio};
use std::time::Duration;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use hyper_util::client::legacy::connect::HttpConnector;
use hyper_util::client::legacy::Client;
use hyper_util::rt::TokioExecutor;
use tokio::time::{sleep, timeout, Instant};

/// Added to the child's environment. `VW_MIGRATIONS_BY_LMW`: `lmw` has migrated the
/// database. `VW_BEHIND_LMW`: every request comes through `lmw`, so the app may take the
/// client from `X-LMW-Peer` on a loopback connection (app/utils/lmw_peer.py).
pub const CHILD_ENV: [(&str, &str); 2] = [("VW_MIGRATIONS_BY_LMW", "1"), ("VW_BEHIND_LMW", "1")];

/// Removed from the child's environment. `VW_WEBUI_DIR`: `lmw` serves `/ui` itself, so the
/// app must not mount the export (and its redirects) a second time.
pub const CHILD_ENV_REMOVED: [&str; 1] = ["VW_WEBUI_DIR"];

/// The Prompt Lens policy `lmw` computed from the edition (`stored` or `holder-memory:<secs>`).
/// Set last in the app's environment, so neither an operator's value nor an edition's
/// `set_env` can replace it.
pub const ENV_LENS_POLICY: &str = "LMW_LENS_POLICY";

/// How often `wait_ready` asks.
const READY_POLL: Duration = Duration::from_millis(200);
/// The longest one readiness probe may take before it counts as "not yet".
const PROBE_TIMEOUT: Duration = Duration::from_secs(2);

/// The Python app, started by [`Child::spawn`].
pub struct Child {
    inner: tokio::process::Child,
    /// The child's pid, which is also its process group id.
    pgid: libc::pid_t,
}

/// Why the child never answered `GET /healthz` with 200.
#[derive(Debug)]
pub enum ReadyError {
    /// It exited first, with this code (128 + the signal number when a signal killed it).
    Exited(i32),
    /// It was still not ready after this long.
    Timeout(Duration),
}

impl fmt::Display for ReadyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Exited(code) => {
                write!(f, "the python app exited with {code} before it was ready")
            }
            Self::Timeout(t) => {
                write!(f, "the python app was not ready after {}s", t.as_secs())
            }
        }
    }
}

impl std::error::Error for ReadyError {}

impl Child {
    /// Starts `cmd` with `--host 127.0.0.1 --port <port> --no-proxy-headers` appended, in
    /// `lmw`'s own environment with `extra_env` added and [`CHILD_ENV_REMOVED`] taken out, in
    /// a new process group, stdin closed, stdout and stderr shared with `lmw`.
    pub async fn spawn(
        cmd: &[String],
        port: u16,
        extra_env: &[(&str, String)],
    ) -> io::Result<Child> {
        let inner = command(cmd, port, extra_env)?.spawn()?;
        let pgid = inner
            .id()
            .and_then(|id| libc::pid_t::try_from(id).ok())
            .ok_or_else(|| io::Error::other("the child has no pid"))?;
        Ok(Child { inner, pgid })
    }

    /// Polls `GET http://127.0.0.1:<port>/healthz` every 200 ms until it answers 200. Fails
    /// as soon as the child exits, or after `limit` when there is one (`None`: no limit).
    pub async fn wait_ready(
        &mut self,
        port: u16,
        limit: Option<Duration>,
    ) -> Result<(), ReadyError> {
        let deadline = limit.map(|l| (Instant::now() + l, l));
        // A client of its own, dropped on return: no readiness connection lingers in the
        // forwarding pool.
        let client: Client<HttpConnector, Body> =
            Client::builder(TokioExecutor::new()).build(HttpConnector::new());
        let url = format!("http://127.0.0.1:{port}/healthz");
        loop {
            if let Ok(Some(status)) = self.inner.try_wait() {
                return Err(ReadyError::Exited(exit_code(status)));
            }
            let now = Instant::now();
            let mut probe_limit = PROBE_TIMEOUT;
            if let Some((at, limit)) = deadline {
                if now >= at {
                    return Err(ReadyError::Timeout(limit));
                }
                probe_limit = probe_limit.min(at - now);
            }
            let req = Request::get(&url)
                .body(Body::empty())
                .expect("a loopback URL is a valid request");
            let probe = timeout(probe_limit, client.request(req)).await;
            if let Ok(Ok(resp)) = probe {
                if resp.status() == StatusCode::OK {
                    return Ok(());
                }
            }
            // Wake early if the child exits while we sleep.
            tokio::select! {
                status = self.inner.wait() => {
                    return Err(ReadyError::Exited(status.map_or(1, exit_code)));
                }
                () = sleep(READY_POLL) => {}
            }
        }
    }

    /// Waits for the child to exit.
    pub async fn wait(&mut self) -> ExitStatus {
        match self.inner.wait().await {
            Ok(status) => status,
            Err(e) => {
                // Only if the child was already reaped elsewhere: report a plain failure.
                crate::eprint_line(&format!("waiting for the python app: {e}"));
                ExitStatus::from_raw(1 << 8)
            }
        }
    }

    /// SIGTERM to the child's process group, then SIGKILL to it if the child has not exited
    /// after `grace`; returns the child's exit status.
    pub async fn stop(self, grace: Duration) -> ExitStatus {
        self.stop_with(grace, std::future::pending()).await
    }

    /// [`Child::stop`], except that SIGKILL also goes out as soon as `force` resolves (a
    /// second Ctrl-C or SIGTERM, as plain uvicorn force-quits on a second Ctrl-C).
    pub async fn stop_with(
        mut self,
        grace: Duration,
        force: impl std::future::Future<Output = ()>,
    ) -> ExitStatus {
        self.signal_group(libc::SIGTERM);
        let why = tokio::select! {
            status = self.wait() => {
                // The leader is gone; take the rest of its group with it.
                self.signal_group(libc::SIGKILL);
                return status;
            }
            () = sleep(grace) => format!("did not stop within {}s of SIGTERM", grace.as_secs()),
            () = force => "was asked to stop again".to_string(),
        };
        crate::eprint_line(&format!("the python app {why}, killing it"));
        self.signal_group(libc::SIGKILL);
        self.wait().await
    }

    fn signal_group(&self, sig: libc::c_int) {
        // SAFETY: kill(2) takes plain integers and touches no memory of ours. A negative pid
        // addresses the group; ESRCH (nothing left in it) is fine.
        unsafe {
            libc::kill(-self.pgid, sig);
        }
    }
}

/// The command [`Child::spawn`] runs.
pub(crate) fn command(
    cmd: &[String],
    port: u16,
    extra_env: &[(&str, String)],
) -> io::Result<tokio::process::Command> {
    let (program, args) = cmd
        .split_first()
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "empty command"))?;
    let mut command = tokio::process::Command::new(program);
    command
        .args(args)
        .args(["--host", "127.0.0.1", "--port", &port.to_string()])
        // Every request reaches the app from loopback now, which uvicorn trusts for
        // X-Forwarded-Proto/For by default: it would believe a client's own headers.
        // Behind Caddy in Docker its peer was untrusted, so the scheme and client were the
        // socket's. The app restores the client lmw accepted from X-LMW-Peer
        // (app/utils/lmw_peer.py) and applies its own trusted-proxy rules to the
        // X-Forwarded-For lmw passes unchanged (forward.rs).
        .arg("--no-proxy-headers")
        .envs(extra_env.iter().map(|(k, v)| (*k, v.as_str())))
        .stdin(Stdio::null())
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit())
        .process_group(0);
    for name in CHILD_ENV_REMOVED {
        command.env_remove(name);
    }
    Ok(command)
}

/// The exit code `lmw` passes on for `status`: the child's own, or 128 + the signal number,
/// as a shell reports it.
pub fn exit_code(status: ExitStatus) -> i32 {
    status
        .code()
        .unwrap_or_else(|| 128 + status.signal().unwrap_or(0))
}

/// The exit code `lmw` passes on after it stopped the child for a SIGTERM or SIGINT of its
/// own: a child that ended of that SIGTERM (signal 15, or 143 from a wrapper) was stopped as
/// asked, so 0, which Docker saw from uvicorn as PID 1. Anything else (a SIGKILL after the
/// grace period or a second signal is 137) is passed on as [`exit_code`] gives it.
pub fn stopped_exit_code(status: ExitStatus) -> i32 {
    match exit_code(status) {
        c if c == 128 + libc::SIGTERM => 0,
        c => c,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::path::Path;
    use std::time::Instant;

    fn sh(script: &str) -> Vec<String> {
        vec!["sh".into(), "-c".into(), script.into(), "sh".into()]
    }

    async fn wait_for_file(path: &Path) {
        let deadline = Instant::now() + Duration::from_secs(5);
        while !path.exists() {
            assert!(
                Instant::now() < deadline,
                "{} never appeared",
                path.display()
            );
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    }

    #[tokio::test]
    async fn spawn_appends_host_and_port() {
        let dir = tempfile::tempdir().unwrap();
        let out = dir.path().join("args");
        let script = format!(
            r#"echo "$@" > {}; echo "$LMW_TEST_X" >> {}"#,
            out.display(),
            out.display()
        );
        let mut child = Child::spawn(&sh(&script), 4321, &[("LMW_TEST_X", "extra".into())])
            .await
            .unwrap();
        assert!(child.wait().await.success());
        let text = std::fs::read_to_string(&out).unwrap();
        assert_eq!(
            text,
            "--host 127.0.0.1 --port 4321 --no-proxy-headers\nextra\n"
        );
    }

    #[test]
    fn webui_dir_is_removed_from_the_childs_environment() {
        let extra = [
            ("VW_WEBUI_DIR", "/app/webui".to_string()),
            ("X", "1".into()),
        ];
        let command = command(&sh("true"), 1, &extra).unwrap();
        let envs: Vec<_> = command.as_std().get_envs().collect();
        assert!(
            envs.contains(&(std::ffi::OsStr::new("VW_WEBUI_DIR"), None)),
            "{envs:?}"
        );
        assert!(envs.contains(&(std::ffi::OsStr::new("X"), Some(std::ffi::OsStr::new("1")))));
    }

    /// End to end: a VW_WEBUI_DIR the child would inherit (here passed in, which is
    /// applied before the removal) is not in the child's environment.
    #[tokio::test]
    async fn spawned_child_has_no_webui_dir() {
        let dir = tempfile::tempdir().unwrap();
        let out = dir.path().join("env");
        let script = format!(r#"echo "[${{VW_WEBUI_DIR-unset}}]" > {}"#, out.display());
        let mut child = Child::spawn(&sh(&script), 1, &[("VW_WEBUI_DIR", "/app/webui".into())])
            .await
            .unwrap();
        assert!(child.wait().await.success());
        assert_eq!(std::fs::read_to_string(&out).unwrap(), "[unset]\n");
    }

    #[test]
    fn child_env_says_behind_lmw() {
        assert!(CHILD_ENV.contains(&("VW_BEHIND_LMW", "1")));
        assert!(CHILD_ENV.contains(&("VW_MIGRATIONS_BY_LMW", "1")));
    }

    #[tokio::test]
    async fn wait_ready_fails_fast_when_child_exits() {
        let mut child = Child::spawn(&sh("exit 3"), 1, &[]).await.unwrap();
        let start = Instant::now();
        let err = child.wait_ready(1, None).await.unwrap_err();
        assert!(matches!(err, ReadyError::Exited(3)), "{err:?}");
        assert!(
            start.elapsed() < Duration::from_secs(2),
            "{:?}",
            start.elapsed()
        );
    }

    #[tokio::test]
    async fn wait_ready_succeeds_on_healthz_200() {
        // A one-request HTTP server in the child: `nc` is not in the slim image, so the
        // test plays the app itself on a port it owns and only checks the polling side.
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = tokio::spawn(async move {
            use tokio::io::{AsyncReadExt, AsyncWriteExt};
            loop {
                let (mut s, _) = listener.accept().await.unwrap();
                let mut buf = [0u8; 1024];
                let n = s.read(&mut buf).await.unwrap();
                let head = String::from_utf8_lossy(&buf[..n]).into_owned();
                assert!(head.starts_with("GET /healthz HTTP/1.1\r\n"), "{head}");
                s.write_all(b"HTTP/1.1 200 OK\r\ncontent-length: 2\r\nconnection: close\r\n\r\nok")
                    .await
                    .unwrap();
            }
        });
        let mut child = Child::spawn(&sh("sleep 30"), port, &[]).await.unwrap();
        child
            .wait_ready(port, Some(Duration::from_secs(5)))
            .await
            .unwrap();
        child.stop(Duration::from_secs(5)).await;
        server.abort();
    }

    #[tokio::test]
    async fn wait_ready_times_out() {
        let mut child = Child::spawn(&sh("sleep 30"), 1, &[]).await.unwrap();
        let err = child
            .wait_ready(1, Some(Duration::from_millis(500)))
            .await
            .unwrap_err();
        assert!(matches!(err, ReadyError::Timeout(_)), "{err:?}");
        child.stop(Duration::from_secs(5)).await;
    }

    #[tokio::test]
    async fn stop_sends_sigterm() {
        let dir = tempfile::tempdir().unwrap();
        let mark = dir.path().join("ready");
        let script = format!("touch {}; sleep 30", mark.display());
        let child = Child::spawn(&sh(&script), 1, &[]).await.unwrap();
        wait_for_file(&mark).await;
        let start = Instant::now();
        let status = child.stop(Duration::from_secs(10)).await;
        assert_eq!(status.signal(), Some(libc::SIGTERM));
        assert!(start.elapsed() < Duration::from_secs(5));
    }

    #[tokio::test]
    async fn stop_sends_sigterm_then_sigkill() {
        let dir = tempfile::tempdir().unwrap();
        let mark = dir.path().join("ready");
        // TERM is ignored by the shell and, inherited, by its `sleep`.
        let script = format!(r#"trap "" TERM; touch {}; sleep 30"#, mark.display());
        let child = Child::spawn(&sh(&script), 1, &[]).await.unwrap();
        wait_for_file(&mark).await;
        let start = Instant::now();
        let status = child.stop(Duration::from_secs(1)).await;
        let took = start.elapsed();
        assert_eq!(status.signal(), Some(libc::SIGKILL));
        assert!(took >= Duration::from_secs(1), "{took:?}");
        assert!(took < Duration::from_secs(4), "{took:?}");
    }

    #[tokio::test]
    async fn stop_with_force_kills_at_once() {
        let dir = tempfile::tempdir().unwrap();
        let mark = dir.path().join("ready");
        let script = format!(r#"trap "" TERM; touch {}; sleep 30"#, mark.display());
        let child = Child::spawn(&sh(&script), 1, &[]).await.unwrap();
        wait_for_file(&mark).await;
        let start = Instant::now();
        let status = child
            .stop_with(Duration::from_secs(30), sleep(Duration::from_millis(300)))
            .await;
        assert_eq!(status.signal(), Some(libc::SIGKILL));
        assert!(
            start.elapsed() < Duration::from_secs(3),
            "{:?}",
            start.elapsed()
        );
    }

    // Reads /proc: without it the check below would pass vacuously.
    #[cfg(target_os = "linux")]
    #[tokio::test]
    async fn stop_reaches_the_whole_group() {
        let dir = tempfile::tempdir().unwrap();
        let pidfile = dir.path().join("pid");
        // The shell waits on a grandchild; the group signal must reach it too.
        let script = format!("sleep 30 & echo $! > {}; wait", pidfile.display());
        let child = Child::spawn(&sh(&script), 1, &[]).await.unwrap();
        wait_for_file(&pidfile).await;
        let mut pid = String::new();
        let deadline = Instant::now() + Duration::from_secs(5);
        while !pid.ends_with('\n') {
            assert!(Instant::now() < deadline);
            pid = std::fs::read_to_string(&pidfile).unwrap();
        }
        let pid: i32 = pid.trim().parse().unwrap();
        child.stop(Duration::from_secs(5)).await;
        // The grandchild is not ours to reap; it is gone (or a zombie of init) shortly.
        let deadline = Instant::now() + Duration::from_secs(3);
        loop {
            let alive = std::fs::read_to_string(format!("/proc/{pid}/stat"))
                .map(|s| !s.contains(") Z "))
                .unwrap_or(false);
            if !alive {
                break;
            }
            assert!(Instant::now() < deadline, "grandchild {pid} survived stop");
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    }

    #[test]
    fn exit_code_of_code_and_signal() {
        assert_eq!(exit_code(ExitStatus::from_raw(3 << 8)), 3);
        assert_eq!(exit_code(ExitStatus::from_raw(libc::SIGKILL)), 137);
    }

    #[test]
    fn stopped_exit_code_is_0_for_the_sigterm_we_sent() {
        assert_eq!(stopped_exit_code(ExitStatus::from_raw(libc::SIGTERM)), 0);
        assert_eq!(stopped_exit_code(ExitStatus::from_raw(143 << 8)), 0);
        assert_eq!(stopped_exit_code(ExitStatus::from_raw(0)), 0);
        assert_eq!(stopped_exit_code(ExitStatus::from_raw(libc::SIGKILL)), 137);
        assert_eq!(stopped_exit_code(ExitStatus::from_raw(3 << 8)), 3);
    }
}
