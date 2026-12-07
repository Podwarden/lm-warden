//! `lmw`: migrates the database, starts the internal API (the GPU probe, the system facts
//! and the engine processes) on a loopback port of its own, starts the Python app on a
//! loopback port, and serves the public port in front of it until a signal or the app's
//! own exit; then stops the engines still running and exits.

use std::fmt::Display;
use std::process::exit;
use std::sync::Arc;

use lmw::app::build_router;
use lmw::child::{stopped_exit_code, Child};
use lmw::config::{Config, ProbeMode};
use lmw::db::open_db;
use lmw::edition::Community;
use lmw::engine::table::EngineTable;
use lmw::env_overrides::apply_gpu_probe_override;
use lmw::forward::Upstream;
use lmw::gpu::nvml::SystemNvml;
use lmw::gpu::run::TokioRunner;
use lmw::gpu::GpuProbe;
use lmw::internal::{child_env, internal_router, serve_internal, InternalState, Secret};
use lmw::migrate::apply_migrations;
use lmw::supervise::{
    internal_stopped, serve, stop_child, stop_engines, unless_signalled, Timing, ENGINE_GRACE,
    STOP_GRACE,
};
use lmw::sysinfo::SysSources;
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

#[tokio::main]
async fn main() {
    if std::env::args().nth(1).as_deref() == Some("--version") {
        println!("{}", version());
        return;
    }

    let cfg = Config::from_env(|k| std::env::var(k).ok()).unwrap_or_else(|e| fail(e));
    migrate(&cfg);
    let probe_mode = gpu_probe_mode(&cfg);

    let mut signals = stop_requests();

    let port = child_port(&cfg);
    // Built before the app starts: an unusable web UI export exits 1 with nothing to clean up.
    let router = build_router(&cfg, Upstream::new(port), &Community).unwrap_or_else(|e| fail(e));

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
    let state = Arc::new(InternalState {
        probe: Arc::new(probe),
        sys: SysSources::default(),
        secret,
        engines: EngineTable::new(),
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
