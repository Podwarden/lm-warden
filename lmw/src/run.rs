//! `lmw`: migrates the database, starts the internal API (the GPU probe, the system facts
//! and the engine processes) on a loopback port of its own, starts the Python app on a
//! loopback port, and serves the public port in front of it until a signal or the app's
//! own exit; then stops the engines still running and exits.
//!
//! The binary is `lmw::run(Arc::new(Community))` (`src/bin/lmw.rs`); another edition's binary
//! calls it with its own [`Edition`], whose routes get an [`EditionContext`] once the Python
//! app is ready.

use std::fmt::Display;
use std::io;
use std::path::PathBuf;
use std::process::exit;
use std::sync::Arc;

use crate::app::{build_router, check_webui};
use crate::child::{stopped_exit_code, Child};
use crate::config::{Config, ProbeMode};
use crate::db::open_db;
use crate::edition::Edition;
use crate::edition_context::EditionContext;
use crate::engine::supervisor::models::ModelTable;
use crate::engine::table::EngineTable;
use crate::env_overrides::apply_gpu_probe_override;
use crate::forward::Upstream;
use crate::gpu::nvml::SystemNvml;
use crate::gpu::run::TokioRunner;
use crate::gpu::GpuProbe;
use crate::internal::{child_env, internal_router, serve_internal, InternalState, Secret};
use crate::migrate::apply_migrations;
use crate::supervise::{
    internal_stopped, serve, stop_child, stop_engines, unless_signalled, Timing, ENGINE_GRACE,
    STOP_GRACE,
};
use crate::sysinfo::SysSources;
use axum::Router;
use tokio::net::TcpListener;
use tokio::signal::unix::{signal, SignalKind};
use tokio::sync::mpsc;

fn version() -> String {
    format!(
        "lmw {} ({})",
        env!("CARGO_PKG_VERSION"),
        option_env!("VW_BUILD_VERSION").unwrap_or("dev")
    )
}

fn fail(msg: impl Display) -> ! {
    eprintln!("lmw: {msg}");
    exit(1)
}

/// `code`, once the engines still running are stopped: every exit after the app
/// has started (it may have spawned engines through the internal API) is
/// `exit(engines_stopped(..).await)` or the code of [`serve`], which does the same.
async fn engines_stopped(engines: &EngineTable, code: i32) -> i32 {
    stop_engines(engines, ENGINE_GRACE).await;
    code
}

/// Runs the migrations; the connection is closed on return, before the Python app opens
/// the database.
fn migrate(cfg: &Config) {
    if let Err(e) = std::fs::create_dir_all(&cfg.data_dir) {
        fail(format_args!("creating {}: {e}", cfg.data_dir.display()));
    }
    let db_path = cfg.data_dir.join("vllm-warden.db");
    let mut conn = open_db(&db_path)
        .unwrap_or_else(|e| fail(format_args!("opening {}: {e}", db_path.display())));
    match apply_migrations(&mut conn, &cfg.sql_dir) {
        Ok(applied) => {
            for name in applied {
                eprintln!("lmw: applied migration {name}");
            }
        }
        Err(e) => fail(format_args!("migrating {}: {e}", db_path.display())),
    }
}

/// `VW_GPU_PROBE` from the environment with the saved override laid over it, read after the
/// migrations as `apply_container_overrides` reads it; the connection is closed on return.
fn gpu_probe_mode(cfg: &Config) -> ProbeMode {
    let db_path = cfg.data_dir.join("vllm-warden.db");
    let conn = open_db(&db_path)
        .unwrap_or_else(|e| fail(format_args!("opening {}: {e}", db_path.display())));
    apply_gpu_probe_override(cfg.gpu_probe_mode.clone(), &conn)
}

/// The configured child port, or a free loopback port picked by binding to port 0.
fn child_port(cfg: &Config) -> u16 {
    if cfg.child_port != 0 {
        return cfg.child_port;
    }
    std::net::TcpListener::bind("127.0.0.1:0")
        .and_then(|l| l.local_addr())
        .map(|a| a.port())
        .unwrap_or_else(|e| fail(format_args!("picking a port for the python app: {e}")))
}

/// Every SIGTERM and SIGINT, as one stream of stop requests. The handlers are installed
/// before this returns, so a signal during start-up is not lost.
fn stop_requests() -> mpsc::Receiver<()> {
    let mut term = signal(SignalKind::terminate())
        .unwrap_or_else(|e| fail(format_args!("installing the SIGTERM handler: {e}")));
    let mut int = signal(SignalKind::interrupt())
        .unwrap_or_else(|e| fail(format_args!("installing the SIGINT handler: {e}")));
    let (tx, rx) = mpsc::channel(4);
    tokio::spawn(async move {
        loop {
            tokio::select! {
                _ = term.recv() => {}
                _ = int.recv() => {}
            }
            if tx.send(()).await.is_err() {
                return;
            }
        }
    });
    rx
}

/// The edition's context for the router, opened with `open` now that the app is ready (the
/// JWT secret file exists from its start-up on); None, logged, when the verifier still does
/// not open: lmw then serves without the edition's routes rather than not at all.
async fn edition_context<F>(cfg: &Config, upstream: Upstream, open: F) -> Option<EditionContext>
where
    F: FnOnce(PathBuf, Upstream) -> io::Result<EditionContext> + Send + 'static,
{
    let data_dir = cfg.data_dir.clone();
    let opened = tokio::task::spawn_blocking(move || open(data_dir, upstream))
        .await
        .unwrap_or_else(|e| Err(io::Error::other(e)));
    match opened {
        Ok(ctx) => Some(ctx),
        Err(e) => {
            eprintln!("lmw: serving without the edition's routes: opening the verifier: {e}");
            None
        }
    }
}

/// The public router, built once the app is ready: the edition's context opened with
/// `open` ([`EditionContext::open`] in [`run`]), then [`build_router`] with it, or without
/// it (and so without the edition's routes) when it does not open.
async fn public_router<F>(
    cfg: &Config,
    upstream: Upstream,
    edition: &dyn Edition,
    open: F,
) -> io::Result<Router>
where
    F: FnOnce(PathBuf, Upstream) -> io::Result<EditionContext> + Send + 'static,
{
    let ctx = edition_context(cfg, upstream.clone(), open).await;
    build_router(cfg, upstream, edition, ctx.as_ref())
}

/// The whole of `lmw` (module doc), for `edition`. `--version` and `--edition` print and
/// exit 0 before anything is read or started.
pub async fn run(edition: Arc<dyn Edition>) -> ! {
    match std::env::args().nth(1).as_deref() {
        Some("--version") => {
            println!("{}", version());
            exit(0);
        }
        Some("--edition") => {
            println!("{}", edition.name());
            exit(0);
        }
        _ => {}
    }

    let cfg = Config::from_env(|k| std::env::var(k).ok()).unwrap_or_else(|e| fail(e));
    migrate(&cfg);
    let probe_mode = gpu_probe_mode(&cfg);

    let mut signals = stop_requests();

    let port = child_port(&cfg);
    // Checked before the app starts: an unusable web UI export exits 1 with nothing to clean
    // up. The router itself is built once the app is ready, with the edition's context.
    check_webui(&cfg).unwrap_or_else(|e| fail(e));

    // The internal API is up before the app starts, so the app's first call finds it. It
    // serves until lmw exits (not part of the public listener's graceful shutdown), so the
    // app's own shutdown can still call it. One probe for the whole process: it owns the
    // NVML session, the Metal device and the 60 s caches.
    let secret = Secret::generate().unwrap_or_else(|e| {
        fail(format_args!(
            "reading /dev/urandom for the internal API: {e}"
        ))
    });
    let probe = GpuProbe::new(cfg.profile, probe_mode, TokioRunner, SystemNvml::default());
    let engines = EngineTable::new();
    let state = Arc::new(InternalState {
        probe: Arc::new(probe),
        sys: SysSources::default(),
        secret,
        engines: engines.clone(),
        models: ModelTable::new(engines),
    });
    let (internal_addr, internal) = serve_internal(internal_router(Arc::clone(&state)))
        .await
        .unwrap_or_else(|e| fail(format_args!("starting the internal API: {e}")));
    eprintln!("lmw: internal API on {internal_addr}");

    let child_env = child_env(internal_addr, &state.secret);
    let mut child = Child::spawn(&cfg.python_cmd, port, &child_env)
        .await
        .unwrap_or_else(|e| fail(format_args!("starting {:?}: {e}", cfg.python_cmd)));
    eprintln!("lmw: python app on 127.0.0.1:{port}");

    match unless_signalled(
        child.wait_ready(port, cfg.child_ready_timeout),
        &mut signals,
    )
    .await
    {
        Some(Ok(())) => {}
        Some(Err(e)) => {
            eprintln!("lmw: {e}");
            stop_child(child, STOP_GRACE, &mut signals).await;
            exit(engines_stopped(&state.engines, 1).await);
        }
        None => {
            let status = stop_child(child, STOP_GRACE, &mut signals).await;
            exit(engines_stopped(&state.engines, stopped_exit_code(status)).await);
        }
    }

    let upstream = Upstream::new(port);
    let router = match public_router(&cfg, upstream, &*edition, EditionContext::open).await {
        Ok(r) => r,
        Err(e) => {
            eprintln!("lmw: {e}");
            stop_child(child, STOP_GRACE, &mut signals).await;
            exit(engines_stopped(&state.engines, 1).await);
        }
    };

    let listener = match TcpListener::bind(cfg.listen).await {
        Ok(l) => l,
        Err(e) => {
            eprintln!("lmw: listening on {}: {e}", cfg.listen);
            stop_child(child, STOP_GRACE, &mut signals).await;
            exit(engines_stopped(&state.engines, 1).await);
        }
    };
    eprintln!("lmw: serving on {}", cfg.listen);

    exit(
        serve(
            listener,
            router,
            child,
            signals,
            internal_stopped(internal),
            state.engines.clone(),
            Timing::default(),
        )
        .await,
    );
}

#[cfg(test)]
mod tests {
    use std::net::SocketAddr;

    use axum::body::Body;
    use axum::extract::{ConnectInfo, Request};
    use axum::http::StatusCode;
    use axum::routing::get;
    use http_body_util::BodyExt;
    use tower::ServiceExt;

    use super::*;

    /// An edition with one route, which answers `edition`.
    struct WithRoute;

    impl Edition for WithRoute {
        fn name(&self) -> &'static str {
            "with-route"
        }

        fn routes(&self, _ctx: &EditionContext) -> Router {
            Router::new().route("/api/edition", get(|| async { "edition" }))
        }
    }

    /// `GET /api/edition` through `router`, as a client on loopback would send it.
    async fn get_edition(router: Router) -> (StatusCode, String) {
        let mut req = Request::get("/api/edition").body(Body::empty()).unwrap();
        req.extensions_mut()
            .insert(ConnectInfo(SocketAddr::from(([127, 0, 0, 1], 40000))));
        let resp = router.oneshot(req).await.unwrap();
        let status = resp.status();
        let body = resp.into_body().collect().await.unwrap().to_bytes();
        (status, String::from_utf8_lossy(&body).into_owned())
    }

    /// No app listens on this port: a request the fallback forwards is a 502.
    fn no_app() -> Upstream {
        let port = std::net::TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        Upstream::new(port)
    }

    fn config(data_dir: &std::path::Path) -> Config {
        let mut cfg = Config::from_env(|_| None).unwrap();
        cfg.data_dir = data_dir.to_path_buf();
        cfg.webui_dir = None;
        cfg
    }

    #[tokio::test]
    async fn a_verifier_that_does_not_open_leaves_out_the_edition_routes() {
        // A data dir the app has not started in: no JWT secret, no database.
        let dir = tempfile::tempdir().unwrap();
        let router = public_router(&config(dir.path()), no_app(), &WithRoute, |d, u| {
            EditionContext::open_with(d, u, &|_| None)
        })
        .await
        .unwrap();
        // The edition's path went to the fallback (the app), not to the edition.
        let (status, body) = get_edition(router).await;
        assert_eq!(status, StatusCode::BAD_GATEWAY);
        assert_ne!(body, "edition");
    }

    #[tokio::test]
    async fn a_verifier_that_opens_brings_the_edition_routes() {
        let dir = tempfile::tempdir().unwrap();
        crate::db::open_db(&dir.path().join("vllm-warden.db")).unwrap();
        let router = public_router(&config(dir.path()), no_app(), &WithRoute, |d, u| {
            EditionContext::open_with(d, u, &|k| match k {
                "VW_JWT_SECRET" => Some("jwt-secret-jwt-secret-jwt-secret-jwt-secret".into()),
                "VW_COOKIE_SECRET" => Some("cookie-secret-cookie-secret-cookie-secret".into()),
                _ => None,
            })
        })
        .await
        .unwrap();
        assert_eq!(
            get_edition(router).await,
            (StatusCode::OK, "edition".into())
        );
    }
}
