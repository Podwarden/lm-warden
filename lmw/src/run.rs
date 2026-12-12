//! `lmw`: migrates the database, starts the internal API (the GPU probe, the system facts
//! and the engine processes) on a loopback port of its own, starts the Python app on a
//! loopback port, and serves the public port in front of it until a signal or the app's
//! own exit; then stops the engines still running and exits. Meanwhile it sweeps the
//! running engines' logs on its own tick (`engine::sweep`).
//!
//! Between the migrations and the rest, the edition's [`Edition::prepare`] runs; the
//! environment variables it sets reach the app and lmw's own sign-in verifier.
//!
//! The binary is `lmw::run(Arc::new(Community))` (`src/bin/lmw.rs`); another edition's binary
//! calls it with its own [`Edition`], whose routes get an [`EditionContext`] once the Python
//! app is ready.

use std::fmt::Display;
use std::io;
use std::path::PathBuf;
use std::process::exit;
use std::sync::{Arc, RwLock};

use crate::app::{build_router, check_webui};
use crate::child::{stopped_exit_code, Child, ENV_LENS_POLICY};
use crate::config::{Config, ProbeMode, Profile};
use crate::db::open_db;
use crate::edition::{Edition, EnvOverrides, PrepareError, StartContext};
use crate::edition_context::{EditionContext, LensPolicy};
use crate::engine::supervisor::models::ModelTable;
use crate::engine::sweep::{run_sweeps, SweepConfig};
use crate::engine::table::EngineTable;
use crate::engine::watch::Watch;
use crate::env_overrides::{apply_gpu_probe_override, apply_log_max_bytes_override};
use crate::forward::Upstream;
use crate::gpu::nvml::SystemNvml;
use crate::gpu::run::TokioRunner;
use crate::gpu::GpuProbe;
use crate::internal::{child_env, internal_router, serve_internal, InternalState, Secret};
use crate::migrate::apply_migrations;
use crate::modules::registry::{HostFacts, ModuleRoots, Registry};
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
    crate::eprint_line(&msg.to_string());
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
                crate::eprint_line(&format!("applied migration {name}"));
            }
        }
        Err(e) => fail(format_args!("migrating {}: {e}", db_path.display())),
    }
}

/// The saved settings `lmw` itself reads, from one connection opened after the migrations
/// (closed on return), laid over the environment as `apply_container_overrides` lays them:
/// `VW_GPU_PROBE` for the probe, and the engine-log sweep's settings (the environment,
/// with the saved `VW_ENGINE_LOG_MAX_BYTES` over it).
fn saved_settings(cfg: &Config) -> (ProbeMode, SweepConfig) {
    let db_path = cfg.data_dir.join("vllm-warden.db");
    let conn = open_db(&db_path)
        .unwrap_or_else(|e| fail(format_args!("opening {}: {e}", db_path.display())));
    let probe_mode = apply_gpu_probe_override(cfg.gpu_probe_mode.clone(), &conn);
    let max_bytes =
        apply_log_max_bytes_override(std::env::var("VW_ENGINE_LOG_MAX_BYTES").ok(), &conn);
    let sweep = SweepConfig::from_env(
        |k| match k {
            "VW_ENGINE_LOG_MAX_BYTES" => max_bytes.clone(),
            _ => std::env::var(k).ok(),
        },
        &cfg.data_dir,
    );
    (probe_mode, sweep)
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

/// [`Edition::prepare`] over the data dir (on a blocking thread: it may block on files and
/// on calls of its own), and the variables it set; Err with the message to exit with.
async fn prepare_edition(edition: Arc<dyn Edition>, cfg: &Config) -> Result<EnvOverrides, String> {
    let data_dir = cfg.data_dir.clone();
    let name = edition.name();
    let prepared = tokio::task::spawn_blocking(move || {
        let ctx = StartContext::new(data_dir);
        edition.prepare(&ctx).map(|()| ctx.env_overrides())
    })
    .await
    .unwrap_or_else(|e| Err(PrepareError::new(format!("it stopped: {e}"))));
    prepared.map_err(|e| format!("preparing the {name} edition: {e}"))
}

/// The app's environment: `base`, then the variables the edition set, which win (the
/// child's command applies them in order), then the edition's Lens policy, which nothing
/// can override.
fn app_env<'a>(
    base: &[(&'a str, String)],
    overrides: &'a EnvOverrides,
    lens: &LensPolicy,
) -> Vec<(&'a str, String)> {
    let mut env = base.to_vec();
    env.extend(overrides.0.iter().map(|(k, v)| (k.as_str(), v.clone())));
    env.push((ENV_LENS_POLICY, lens.env_value()));
    env
}

/// What a command line argument asks `lmw` to print before it starts anything, if it is
/// one of `--version`, `--edition` and `--lens-policy`.
fn cli_answer(arg: Option<&str>, edition: &dyn Edition) -> Option<String> {
    match arg {
        Some("--version") => Some(version()),
        Some("--edition") => Some(edition.name().to_string()),
        Some("--lens-policy") => Some(edition.lens_policy().env_value()),
        _ => None,
    }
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
            crate::eprint_line(&format!(
                "serving without the edition's routes: opening the verifier: {e}"
            ));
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

/// The engine table for `policy`: one that refuses prompt logging under memory-only.
fn engine_table(policy: &LensPolicy) -> EngineTable {
    if policy.is_memory_only() {
        EngineTable::with_prompt_logging_refused()
    } else {
        EngineTable::new()
    }
}

/// The whole of `lmw` (module doc), for `edition`. `--version`, `--edition` and
/// `--lens-policy` print and exit 0 before anything is read or started.
pub async fn run(edition: Arc<dyn Edition>) -> ! {
    if let Some(answer) = cli_answer(std::env::args().nth(1).as_deref(), edition.as_ref()) {
        println!("{answer}");
        exit(0);
    }

    let cfg = Config::from_env(|k| std::env::var(k).ok()).unwrap_or_else(|e| fail(e));
    migrate(&cfg);
    // Before anything reads the sign-in secrets or the network key: the app is started
    // and the verifier opened below, both with what the edition set.
    let overrides = prepare_edition(Arc::clone(&edition), &cfg)
        .await
        .unwrap_or_else(|e| fail(e));
    let (probe_mode, sweep) = saved_settings(&cfg);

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
    // Under a memory-only Lens policy no engine may log prompt text: the table refuses
    // such an argv or env at spawn, whichever driver or launch path it came from.
    let engines = engine_table(&edition.lens_policy());
    let models = ModelTable::new(engines.clone());
    // `nvidia` for the module registry: the startup probe saw at least one card; with the
    // cards' compute capabilities (a module may need a minimum).
    let gpus = if cfg.profile == Profile::Linux {
        probe.query_gpu_snapshot().await.gpus
    } else {
        Vec::new()
    };
    let nvidia = !gpus.is_empty();
    let compute_caps: Vec<Option<f64>> = gpus.iter().map(|g| g.compute_cap).collect();
    let modules = Registry::new(
        ModuleRoots {
            bundled: cfg.modules_bundled_dir.clone(),
            data: cfg.data_dir.join("modules"),
            allow_unsigned: cfg.modules_allow_unsigned,
        },
        HostFacts::detect(nvidia, &compute_caps),
    );
    let state = Arc::new(InternalState {
        probe: Arc::new(probe),
        sys: SysSources::default(),
        secret,
        engines: engines.clone(),
        watch: Watch::new(Arc::clone(models.clock())),
        models,
        modules: Arc::new(RwLock::new(modules)),
    });
    // Until the engine table closes at lmw's exit.
    tokio::spawn(run_sweeps(state.engines.clone(), sweep));
    let (internal_addr, internal) = serve_internal(internal_router(Arc::clone(&state)))
        .await
        .unwrap_or_else(|e| fail(format_args!("starting the internal API: {e}")));
    crate::eprint_line(&format!("internal API on {internal_addr}"));

    let child_env = child_env(internal_addr, &state.secret);
    let child_env = app_env(&child_env, &overrides, &edition.lens_policy());
    let mut child = Child::spawn(&cfg.python_cmd, port, &child_env)
        .await
        .unwrap_or_else(|e| fail(format_args!("starting {:?}: {e}", cfg.python_cmd)));
    crate::eprint_line(&format!("python app on 127.0.0.1:{port}"));

    match unless_signalled(
        child.wait_ready(port, cfg.child_ready_timeout),
        &mut signals,
    )
    .await
    {
        Some(Ok(())) => {}
        Some(Err(e)) => {
            crate::eprint_line(&format!("{e}"));
            stop_child(child, STOP_GRACE, &mut signals).await;
            exit(engines_stopped(&state.engines, 1).await);
        }
        None => {
            let status = stop_child(child, STOP_GRACE, &mut signals).await;
            exit(engines_stopped(&state.engines, stopped_exit_code(status)).await);
        }
    }

    let upstream = Upstream::new(port);
    let open = move |data_dir, upstream| {
        EditionContext::open_with(data_dir, upstream, &|k| {
            overrides.lookup(k, &|k| std::env::var(k).ok())
        })
    };
    let router = match public_router(&cfg, upstream, &*edition, open).await {
        Ok(r) => r,
        Err(e) => {
            crate::eprint_line(&format!("{e}"));
            stop_child(child, STOP_GRACE, &mut signals).await;
            exit(engines_stopped(&state.engines, 1).await);
        }
    };

    let listener = match TcpListener::bind(cfg.listen).await {
        Ok(l) => l,
        Err(e) => {
            crate::eprint_line(&format!("listening on {}: {e}", cfg.listen));
            stop_child(child, STOP_GRACE, &mut signals).await;
            exit(engines_stopped(&state.engines, 1).await);
        }
    };
    crate::eprint_line(&format!("serving on {}", cfg.listen));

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
    use crate::edition::Community;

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

    /// An edition whose `prepare` refuses to start.
    struct Refuses;

    impl Edition for Refuses {
        fn name(&self) -> &'static str {
            "refuses"
        }

        fn prepare(&self, _ctx: &StartContext) -> Result<(), PrepareError> {
            Err(PrepareError::new("the keys are not available; do this"))
        }
    }

    /// An edition whose `prepare` sets the two sign-in secrets and writes a file.
    struct SetsSecrets;

    impl Edition for SetsSecrets {
        fn name(&self) -> &'static str {
            "sets-secrets"
        }

        fn prepare(&self, ctx: &StartContext) -> Result<(), PrepareError> {
            ctx.set_env(
                "VW_JWT_SECRET",
                "jwt-secret-jwt-secret-jwt-secret-jwt-secret",
            );
            ctx.set_env(
                "VW_COOKIE_SECRET",
                "cookie-secret-cookie-secret-cookie-secret",
            );
            std::fs::write(ctx.data_dir.join("prepared"), "yes").unwrap();
            Ok(())
        }
    }

    #[tokio::test]
    async fn a_prepare_that_fails_stops_start_up_with_its_message() {
        let dir = tempfile::tempdir().unwrap();
        let err = prepare_edition(Arc::new(Refuses), &config(dir.path()))
            .await
            .unwrap_err();
        assert_eq!(
            err,
            "preparing the refuses edition: the keys are not available; do this"
        );
    }

    #[tokio::test]
    async fn prepare_runs_in_the_data_dir_and_returns_what_it_set() {
        let dir = tempfile::tempdir().unwrap();
        let overrides = prepare_edition(Arc::new(SetsSecrets), &config(dir.path()))
            .await
            .unwrap();
        assert_eq!(
            std::fs::read_to_string(dir.path().join("prepared")).unwrap(),
            "yes"
        );
        assert_eq!(
            overrides
                .lookup("VW_JWT_SECRET", &|_| Some("from-env".into()))
                .as_deref(),
            Some("jwt-secret-jwt-secret-jwt-secret-jwt-secret")
        );
    }

    #[tokio::test]
    async fn the_community_prepare_sets_nothing() {
        let dir = tempfile::tempdir().unwrap();
        let overrides = prepare_edition(Arc::new(crate::edition::Community), &config(dir.path()))
            .await
            .unwrap();
        assert!(overrides.is_empty());
    }

    #[tokio::test]
    async fn the_secrets_prepare_set_open_the_verifier_without_the_environment() {
        let dir = tempfile::tempdir().unwrap();
        crate::db::open_db(&dir.path().join("vllm-warden.db")).unwrap();
        let overrides = prepare_edition(Arc::new(SetsSecrets), &config(dir.path()))
            .await
            .unwrap();
        let router = public_router(&config(dir.path()), no_app(), &WithRoute, move |d, u| {
            EditionContext::open_with(d, u, &|k| overrides.lookup(k, &|_| None))
        })
        .await
        .unwrap();
        assert_eq!(
            get_edition(router).await,
            (StatusCode::OK, "edition".into())
        );
    }

    #[test]
    fn the_childs_environment_gets_the_overrides_last() {
        let base = vec![
            ("A", "1".to_string()),
            ("VW_JWT_SECRET", "base".to_string()),
        ];
        let overrides = EnvOverrides(vec![("VW_JWT_SECRET".into(), "prepared".into())]);
        assert_eq!(
            app_env(&base, &overrides, &LensPolicy::stored()),
            vec![
                ("A", "1".to_string()),
                ("VW_JWT_SECRET", "base".to_string()),
                ("VW_JWT_SECRET", "prepared".to_string()),
                (ENV_LENS_POLICY, "stored".to_string()),
            ]
        );
    }

    #[test]
    fn app_env_puts_the_edition_policy_last() {
        let overrides = EnvOverrides(vec![(ENV_LENS_POLICY.into(), "stored".into())]);
        let env = app_env(&[], &overrides, &LensPolicy::holder_memory(900));
        let last = env.iter().rev().find(|(k, _)| *k == ENV_LENS_POLICY);
        assert_eq!(last.unwrap().1, "holder-memory:900");
        assert_eq!(env.last().unwrap().0, ENV_LENS_POLICY);
        let cmd = crate::child::command(&["sh".into()], 1, &env).unwrap();
        let set: Vec<_> = cmd
            .as_std()
            .get_envs()
            .filter(|(k, _)| *k == ENV_LENS_POLICY)
            .collect();
        assert_eq!(
            set,
            vec![(
                std::ffi::OsStr::new(ENV_LENS_POLICY),
                Some(std::ffi::OsStr::new("holder-memory:900"))
            )]
        );
    }

    #[test]
    fn community_app_env_says_stored() {
        assert_eq!(
            app_env(&[], &EnvOverrides::default(), &Community.lens_policy()),
            vec![(ENV_LENS_POLICY, "stored".to_string())]
        );
    }

    #[tokio::test]
    async fn child_sees_the_policy() {
        let dir = tempfile::tempdir().unwrap();
        let out = dir.path().join("policy");
        let script = format!(r#"printf %s "$LMW_LENS_POLICY" > {}"#, out.display());
        let cmd: Vec<String> = vec!["sh".into(), "-c".into(), script, "sh".into()];
        let overrides = EnvOverrides::default();
        let env = app_env(&[], &overrides, &Community.lens_policy());
        let mut child = Child::spawn(&cmd, 1, &env).await.unwrap();
        assert!(child.wait().await.success());
        assert_eq!(std::fs::read_to_string(&out).unwrap(), "stored");
    }

    #[test]
    fn cli_answers_lens_policy() {
        assert_eq!(
            cli_answer(Some("--lens-policy"), &Community),
            Some("stored".into())
        );
        assert_eq!(
            cli_answer(Some("--edition"), &Community),
            Some("community".into())
        );
        assert_eq!(cli_answer(Some("--version"), &Community), Some(version()));
        assert_eq!(cli_answer(None, &Community), None);
        assert_eq!(cli_answer(Some("--other"), &Community), None);
    }

    #[tokio::test]
    async fn an_override_reaches_the_child_over_the_inherited_environment() {
        // The child inherits lmw's environment (with PATH, HOME, ...); an override of a
        // variable lmw has replaces it, as a value from the install's env file would be.
        let dir = tempfile::tempdir().unwrap();
        let out = dir.path().join("env");
        let script = format!(r#"printf '%s' "$HOME" > {}"#, out.display());
        let cmd: Vec<String> = vec!["sh".into(), "-c".into(), script, "sh".into()];
        let overrides = EnvOverrides(vec![("HOME".into(), "/prepared".into())]);
        let env = app_env(&[], &overrides, &LensPolicy::stored());
        let mut child = Child::spawn(&cmd, 1, &env).await.unwrap();
        assert!(child.wait().await.success());
        assert_eq!(std::fs::read_to_string(&out).unwrap(), "/prepared");
    }

    #[tokio::test]
    async fn the_engine_table_refuses_prompt_logging_only_under_memory_only() {
        use crate::engine::table::{SpawnError, SpawnRequest, WaitOutcome};
        let dir = tempfile::tempdir().unwrap();
        let req = || SpawnRequest {
            model_id: "m".into(),
            argv: vec![
                "sh".into(),
                "-c".into(),
                "exit 0".into(),
                "--verbose".into(),
            ],
            env: Default::default(),
            log_dir: dir.path().to_path_buf(),
            log_max_bytes: 0,
        };
        let memory = engine_table(&LensPolicy::holder_memory(900));
        assert!(matches!(
            memory.spawn(req()).await,
            Err(SpawnError::PromptLogging(_))
        ));
        let stored = engine_table(&LensPolicy::stored());
        let s = stored.spawn(req()).await.unwrap();
        assert_eq!(
            stored
                .wait(&s.run_id, std::time::Duration::from_secs(30))
                .await,
            Some(WaitOutcome::Exited(0))
        );
    }
}
