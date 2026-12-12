//! Serving the public port while the Python app runs, and stopping both.

use std::future::Future;
use std::net::SocketAddr;
use std::process::ExitStatus;
use std::time::Duration;

use axum::Router;
use tokio::net::TcpListener;
use tokio::sync::{mpsc, oneshot};
use tokio::task::JoinHandle;

use crate::child::{exit_code, stopped_exit_code, Child};
use crate::engine::say;
use crate::engine::table::EngineTable;

/// How long the app gets to stop on SIGTERM before it is killed.
pub const STOP_GRACE: Duration = Duration::from_secs(30);
/// How long responses still in flight get to reach their clients once the app has stopped.
pub const DRAIN: Duration = Duration::from_secs(5);
/// The grace each engine still running at `lmw`'s exit gets on SIGTERM before SIGKILL
/// (the app's `UNLOAD_GRACE_SECONDS`).
pub const ENGINE_GRACE: Duration = Duration::from_secs(30);

#[derive(Clone, Copy, Debug)]
pub struct Timing {
    pub grace: Duration,
    pub drain: Duration,
    /// For the engines still running once the app has stopped ([`stop_engines`]).
    pub engine_grace: Duration,
}

impl Default for Timing {
    fn default() -> Self {
        Timing {
            grace: STOP_GRACE,
            drain: DRAIN,
            engine_grace: ENGINE_GRACE,
        }
    }
}

/// Resolves on the next stop request (SIGTERM or SIGINT, forwarded by `main`); never, once
/// the sender is gone.
pub async fn next_signal(signals: &mut mpsc::Receiver<()>) {
    if signals.recv().await.is_none() {
        std::future::pending::<()>().await;
    }
}

/// Stops the app: SIGTERM, then SIGKILL after the grace period or at the next signal.
pub async fn stop_child(
    child: Child,
    grace: Duration,
    signals: &mut mpsc::Receiver<()>,
) -> ExitStatus {
    child.stop_with(grace, next_signal(signals)).await
}

/// Closes the engine table (no spawn after this) and stops the engines still running in
/// it, concurrently, with `grace` each, and waits for docker spawns in flight (which remove
/// their own container once they see the close); returns how many there were. `lmw` calls it after
/// the app has stopped and before it exits, whatever the reason, so no engine outlives the
/// process that owns it. The app's own clean shutdown does not unload its engines, so a
/// normal stop comes through here too.
pub async fn stop_engines(engines: &EngineTable, grace: Duration) -> usize {
    engines.close();
    let n = engines.running();
    if n == 0 && engines.docker_spawns_in_flight() == 0 {
        return 0;
    }
    if n > 0 {
        say(format!("stopping {n} engine(s) still running"));
    }
    engines.terminate_all(grace).await
}

/// Why the internal API's server task ended (`internal::serve_internal`'s handle); it never
/// ends while `lmw` is healthy.
pub async fn internal_stopped(handle: JoinHandle<String>) -> String {
    match handle.await {
        Ok(reason) => reason,
        Err(e) => format!("its task failed: {e}"),
    }
}

/// Serves `router` on `listener` until a signal, the app's exit, a listener failure, or the
/// end of `internal` (the internal API stopped, with the reason), then stops the engines
/// still running in `engines` (`timing.engine_grace`), and returns the exit code for
/// `lmw`.
pub async fn serve(
    listener: TcpListener,
    router: Router,
    child: Child,
    signals: mpsc::Receiver<()>,
    internal: impl Future<Output = String>,
    engines: EngineTable,
    timing: Timing,
) -> i32 {
    let code = serve_app(listener, router, child, signals, internal, timing).await;
    stop_engines(&engines, timing.engine_grace).await;
    code
}

/// `serve` up to the app's stop.
async fn serve_app(
    listener: TcpListener,
    router: Router,
    mut child: Child,
    mut signals: mpsc::Receiver<()>,
    internal: impl Future<Output = String>,
    timing: Timing,
) -> i32 {
    let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
    let mut server = tokio::spawn(async move {
        axum::serve(
            listener,
            router.into_make_service_with_connect_info::<SocketAddr>(),
        )
        .with_graceful_shutdown(async {
            let _ = shutdown_rx.await;
        })
        .await
    });

    enum Ended {
        Signal,
        Child(ExitStatus),
        Server(String),
        Internal(String),
    }
    let ended = tokio::select! {
        () = next_signal(&mut signals) => Ended::Signal,
        status = child.wait() => Ended::Child(status),
        reason = internal => Ended::Internal(reason),
        res = &mut server => Ended::Server(match res {
            Ok(Ok(())) => "the listener stopped".into(),
            Ok(Err(e)) => e.to_string(),
            Err(e) => e.to_string(),
        }),
    };

    match ended {
        Ended::Signal => {
            // Stop accepting first. The app's own graceful shutdown finishes the requests it
            // has; its exit ends the streams that would never finish (SSE). Then the
            // responses it did finish get `drain` to reach their clients, which can be slow
            // readers: exiting at once would cut them off.
            let _ = shutdown_tx.send(());
            let status = stop_child(child, timing.grace, &mut signals).await;
            crate::eprint_line(&format!("python app stopped ({status})"));
            let drained = tokio::select! {
                res = tokio::time::timeout(timing.drain, &mut server) => res.is_ok(),
                () = next_signal(&mut signals) => false,
            };
            if !drained {
                eprintln!("lmw: responses still in flight after the drain, closing them");
            }
            stopped_exit_code(status)
        }
        Ended::Child(status) => {
            // Review Focus 4: never stay up in front of a dead app answering 502s.
            crate::eprint_line(&format!("python app exited ({status}), exiting"));
            exit_code(status)
        }
        Ended::Server(e) => {
            crate::eprint_line(&format!("serving: {e}"));
            stop_child(child, timing.grace, &mut signals).await;
            1
        }
        Ended::Internal(reason) => {
            // The app's GPU and system facts come from the internal API: without it every
            // call degrades for good. Exit instead, so the supervisor restarts both.
            crate::eprint_line(&format!(
                "internal API stopped ({reason}), stopping the python app and exiting"
            ));
            let _ = shutdown_tx.send(());
            let status = stop_child(child, timing.grace, &mut signals).await;
            crate::eprint_line(&format!("python app stopped ({status})"));
            1
        }
    }
}

/// Waits for `fut` unless a signal comes first; `None` then.
pub async fn unless_signalled<T>(
    fut: impl Future<Output = T>,
    signals: &mut mpsc::Receiver<()>,
) -> Option<T> {
    tokio::select! {
        v = fut => Some(v),
        () = next_signal(signals) => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::path::Path;
    use std::time::Instant;

    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpStream;

    use crate::config::Config;
    use crate::edition::Community;
    use crate::engine::capture;
    use crate::engine::table::SpawnRequest;
    use crate::forward::Upstream;

    const BODY_LEN: usize = 32 * 1024 * 1024;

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

    /// An upstream that answers every request with a `BODY_LEN` body, written as fast as the
    /// reader takes it.
    async fn big_upstream() -> u16 {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        tokio::spawn(async move {
            loop {
                let (mut s, _) = listener.accept().await.unwrap();
                tokio::spawn(async move {
                    let mut head = Vec::new();
                    let mut byte = [0u8; 1];
                    while !head.ends_with(b"\r\n\r\n") {
                        if s.read(&mut byte).await.unwrap_or(0) == 0 {
                            return;
                        }
                        head.push(byte[0]);
                    }
                    let resp = format!("HTTP/1.1 200 OK\r\ncontent-length: {BODY_LEN}\r\n\r\n");
                    if s.write_all(resp.as_bytes()).await.is_err() {
                        return;
                    }
                    let chunk = vec![b'x'; 64 * 1024];
                    for _ in 0..BODY_LEN / chunk.len() {
                        if s.write_all(&chunk).await.is_err() {
                            return;
                        }
                    }
                });
            }
        });
        port
    }

    /// `serve` in front of `big_upstream`, with `child` as the app; returns the public
    /// address, the signal sender and the running `serve`.
    async fn front(
        child: Child,
        timing: Timing,
    ) -> (SocketAddr, mpsc::Sender<()>, tokio::task::JoinHandle<i32>) {
        front_with(child, timing, std::future::pending(), EngineTable::new()).await
    }

    /// `front`, with `internal` standing in for the internal API's server task and
    /// `engines` as the engine table.
    async fn front_with(
        child: Child,
        timing: Timing,
        internal: impl Future<Output = String> + Send + 'static,
        engines: EngineTable,
    ) -> (SocketAddr, mpsc::Sender<()>, tokio::task::JoinHandle<i32>) {
        let cfg = Config::from_env(|_| None).unwrap();
        let router =
            crate::app::build_router(&cfg, Upstream::new(big_upstream().await), &Community, None)
                .unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let (tx, rx) = mpsc::channel(4);
        let task = tokio::spawn(serve(
            listener, router, child, rx, internal, engines, timing,
        ));
        (addr, tx, task)
    }

    /// Sends a GET and reads the response head; returns the stream and the body bytes read.
    async fn start_get(addr: SocketAddr) -> (TcpStream, usize) {
        let mut s = TcpStream::connect(addr).await.unwrap();
        s.write_all(b"GET /big HTTP/1.1\r\nhost: x\r\n\r\n")
            .await
            .unwrap();
        let mut buf = vec![0u8; 4096];
        let mut got = Vec::new();
        while !got.windows(4).any(|w| w == b"\r\n\r\n") {
            let n = s.read(&mut buf).await.unwrap();
            assert!(n > 0, "closed before the head");
            got.extend_from_slice(&buf[..n]);
        }
        let head_end = got.windows(4).position(|w| w == b"\r\n\r\n").unwrap() + 4;
        let head = String::from_utf8_lossy(&got[..head_end]).into_owned();
        assert!(head.starts_with("HTTP/1.1 200"), "{head}");
        (s, got.len() - head_end)
    }

    #[tokio::test]
    async fn signal_drains_a_response_in_flight() {
        let child = Child::spawn(&sh("sleep 30"), 1, &[]).await.unwrap();
        let timing = Timing {
            grace: Duration::from_secs(5),
            drain: Duration::from_secs(20),
            ..Timing::default()
        };
        let (addr, tx, task) = front(child, timing).await;
        let (mut s, mut body) = start_get(addr).await;

        tx.send(()).await.unwrap();
        // The app is gone at once (sleep dies of SIGTERM); the response is far from read.
        tokio::time::sleep(Duration::from_millis(500)).await;
        assert!(!task.is_finished(), "lmw exited with a response in flight");

        let mut buf = vec![0u8; 256 * 1024];
        while body < BODY_LEN {
            let n = s.read(&mut buf).await.unwrap();
            assert!(
                n > 0,
                "the response was cut off at {body} of {BODY_LEN} bytes"
            );
            body += n;
        }
        assert_eq!(body, BODY_LEN);
        let code = tokio::time::timeout(Duration::from_secs(5), task)
            .await
            .expect("serve returns once the response is out")
            .unwrap();
        assert_eq!(
            code, 0,
            "the app ended of the SIGTERM lmw sent: a clean stop"
        );
    }

    #[tokio::test]
    async fn the_drain_is_bounded() {
        let child = Child::spawn(&sh("sleep 30"), 1, &[]).await.unwrap();
        let timing = Timing {
            grace: Duration::from_secs(5),
            drain: Duration::from_secs(1),
            ..Timing::default()
        };
        let (addr, tx, task) = front(child, timing).await;
        // A client that never reads past the head.
        let (_s, _) = start_get(addr).await;
        tx.send(()).await.unwrap();
        let start = Instant::now();
        let code = tokio::time::timeout(Duration::from_secs(5), task)
            .await
            .expect("the drain must not wait on a stalled client")
            .unwrap();
        assert_eq!(
            code, 0,
            "the app ended of the SIGTERM lmw sent: a clean stop"
        );
        assert!(
            start.elapsed() >= Duration::from_millis(900),
            "{:?}",
            start.elapsed()
        );
    }

    #[tokio::test]
    async fn a_second_signal_kills_the_app_at_once() {
        let dir = tempfile::tempdir().unwrap();
        let mark = dir.path().join("ready");
        let script = format!(r#"trap "" TERM; touch {}; sleep 30"#, mark.display());
        let child = Child::spawn(&sh(&script), 1, &[]).await.unwrap();
        wait_for_file(&mark).await;
        let (_addr, tx, task) = front(child, Timing::default()).await;

        tx.send(()).await.unwrap();
        tokio::time::sleep(Duration::from_millis(300)).await;
        assert!(
            !task.is_finished(),
            "the app ignores SIGTERM; lmw must still be waiting"
        );
        let start = Instant::now();
        tx.send(()).await.unwrap();
        let code = tokio::time::timeout(Duration::from_secs(3), task)
            .await
            .expect("a second signal must not wait out the 30 s grace")
            .unwrap();
        assert_eq!(code, 128 + libc::SIGKILL);
        assert!(start.elapsed() < Duration::from_secs(2));
    }

    #[tokio::test]
    async fn the_apps_exit_ends_serve() {
        let child = Child::spawn(&sh("sleep 0.3; exit 7"), 1, &[])
            .await
            .unwrap();
        let (_addr, _tx, task) = front(child, Timing::default()).await;
        let code = tokio::time::timeout(Duration::from_secs(3), task)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(code, 7);
    }

    #[tokio::test]
    async fn the_internal_apis_end_stops_the_app_and_exits_1() {
        let dir = tempfile::tempdir().unwrap();
        let ready = dir.path().join("ready");
        let stopped = dir.path().join("stopped");
        let script = format!(
            r#"trap "touch {}; exit 0" TERM; touch {}; i=0; while [ $i -lt 200 ]; do sleep 0.05; i=$((i+1)); done"#,
            stopped.display(),
            ready.display()
        );
        let child = Child::spawn(&sh(&script), 1, &[]).await.unwrap();
        wait_for_file(&ready).await;
        let internal = async {
            tokio::time::sleep(Duration::from_millis(200)).await;
            "connection refused".to_string()
        };
        let (_addr, _tx, task) =
            front_with(child, Timing::default(), internal, EngineTable::new()).await;
        let code = tokio::time::timeout(Duration::from_secs(5), task)
            .await
            .expect("lmw must not stay up without its internal API")
            .unwrap();
        assert_eq!(code, 1);
        assert!(stopped.exists(), "the app was not sent SIGTERM");
    }

    #[tokio::test]
    async fn internal_stopped_reports_the_tasks_reason() {
        let done = tokio::spawn(async { "the listener stopped".to_string() });
        assert_eq!(internal_stopped(done).await, "the listener stopped");
        let cancelled = tokio::spawn(std::future::pending::<String>());
        cancelled.abort();
        assert!(internal_stopped(cancelled)
            .await
            .starts_with("its task failed"));
    }

    fn pid_exists(pid: i32) -> bool {
        // A zombie is gone for this purpose; the table's reaper task reaps the engine.
        unsafe { libc::kill(pid, 0) == 0 }
    }

    /// Review Focus 4: whatever ends `serve`, the engines still running do not
    /// outlive `lmw`.
    #[tokio::test]
    async fn serve_stops_leftover_engines() {
        let dir = tempfile::tempdir().unwrap();
        let engines = EngineTable::new();
        let s = engines
            .spawn(SpawnRequest {
                model_id: "m".into(),
                argv: sh("exec sleep 600"),
                env: [("PATH".to_string(), "/bin:/usr/bin".to_string())].into(),
                log_dir: dir.path().to_path_buf(),
                log_max_bytes: 0,
            })
            .await
            .unwrap();
        let pid = s.pid as i32;
        assert!(pid_exists(pid));
        let child = Child::spawn(&sh("exit 0"), 1, &[]).await.unwrap();
        capture::take();
        let (_addr, _tx, task) = front_with(
            child,
            Timing::default(),
            std::future::pending(),
            engines.clone(),
        )
        .await;
        let code = tokio::time::timeout(Duration::from_secs(10), task)
            .await
            .expect("serve returns once the engines are stopped")
            .unwrap();
        if pid_exists(pid) {
            unsafe { libc::killpg(pid, libc::SIGKILL) };
            panic!("the engine outlived serve");
        }
        assert_eq!(code, 0);
        assert_eq!(engines.running(), 0);
        assert_eq!(
            capture::take(),
            vec!["stopping 1 engine(s) still running".to_string()]
        );
        assert_eq!(
            engines.wait(&s.run_id, Duration::ZERO).await,
            Some(crate::engine::table::WaitOutcome::Exited(-libc::SIGTERM))
        );
    }

    #[tokio::test]
    async fn stop_engines_says_nothing_when_none_run() {
        capture::take();
        let engines = EngineTable::new();
        assert_eq!(stop_engines(&engines, ENGINE_GRACE).await, 0);
        assert_eq!(capture::take(), Vec::<String>::new());
        // Closed even with none running: a spawn in flight is refused.
        let dir = tempfile::tempdir().unwrap();
        let got = engines
            .spawn(SpawnRequest {
                model_id: "m".into(),
                argv: sh("exec sleep 600"),
                env: [("PATH".to_string(), "/bin:/usr/bin".to_string())].into(),
                log_dir: dir.path().to_path_buf(),
                log_max_bytes: 0,
            })
            .await;
        assert!(
            matches!(got, Err(crate::engine::table::SpawnError::Closing)),
            "{got:?}"
        );
        assert_eq!(ENGINE_GRACE, Duration::from_secs(30));
        assert_eq!(Timing::default().engine_grace, ENGINE_GRACE);
    }
}
