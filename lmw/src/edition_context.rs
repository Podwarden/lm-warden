//! What an edition is given at start ([`StartContext`], for
//! [`Edition::prepare`](crate::edition::Edition::prepare)), and what its routes are given: the sign-in verifier, the Python app behind the
//! front door, and the data dir.
//!
//! [`run`](crate::run::run) opens it once the Python app is ready, never before: on a
//! fresh data dir the JWT secret file the verifier reads does not exist until the app's
//! start-up has created it. When it still does not open, lmw logs why and serves without
//! the edition's routes (their paths then reach the app), so the context can never stop
//! lmw from starting.

use std::io;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use crate::auth::Verifier;
use crate::forward::Upstream;

pub struct EditionContext {
    /// Who a request is. `check` blocks on SQLite: call it in `spawn_blocking`.
    pub verifier: Arc<Verifier>,
    /// The Python app, for [`forward`](crate::forward::forward).
    pub upstream: Upstream,
    pub data_dir: PathBuf,
}

impl EditionContext {
    /// Opens the verifier over `data_dir` (reading the process environment). Blocks on
    /// SQLite.
    pub fn open(data_dir: PathBuf, upstream: Upstream) -> io::Result<EditionContext> {
        EditionContext::open_with(data_dir, upstream, &|k| std::env::var(k).ok())
    }

    /// [`EditionContext::open`] with the environment given as a lookup.
    pub fn open_with(
        data_dir: PathBuf,
        upstream: Upstream,
        env: &dyn Fn(&str) -> Option<String>,
    ) -> io::Result<EditionContext> {
        let verifier = Verifier::open_with(&data_dir, env)?;
        Ok(EditionContext {
            verifier: Arc::new(verifier),
            upstream,
            data_dir,
        })
    }
}

/// A lookup of environment variables.
pub type EnvLookup = Box<dyn Fn(&str) -> Option<String> + Send + Sync>;

/// What [`Edition::prepare`](crate::edition::Edition::prepare) is given: the data dir and
/// the environment, to which it may add. Nothing here touches the process environment:
/// the values set are handed to lmw's own readers and to the app's environment by
/// [`run`](crate::run::run). Built with [`StartContext::new`] or
/// [`StartContext::with_env`]; more may be added to it.
#[non_exhaustive]
pub struct StartContext {
    pub data_dir: PathBuf,
    env: EnvLookup,
    set: Mutex<Vec<(String, String)>>,
}

impl StartContext {
    /// Over the process environment.
    pub fn new(data_dir: PathBuf) -> StartContext {
        StartContext::with_env(data_dir, Box::new(|k| std::env::var(k).ok()))
    }

    /// Over the environment given as a lookup.
    pub fn with_env(data_dir: PathBuf, env: EnvLookup) -> StartContext {
        StartContext {
            data_dir,
            env,
            set: Mutex::new(Vec::new()),
        }
    }

    /// The value set with [`StartContext::set_env`], else the environment's.
    pub fn var(&self, name: &str) -> Option<String> {
        self.env_overrides().lookup(name, &*self.env)
    }

    /// Sets `name` for lmw and the app, over the environment's value (and so over the
    /// install's env file, which reaches both through the environment). The last value
    /// set for a name counts. See [`EnvOverrides`]: this deliberately wins over a value
    /// the operator set.
    pub fn set_env(&self, name: &str, value: impl Into<String>) {
        let mut set = self.set.lock().unwrap_or_else(|e| e.into_inner());
        let value = value.into();
        match set.iter_mut().find(|(k, _)| k == name) {
            Some(entry) => entry.1 = value,
            None => set.push((name.to_string(), value)),
        }
    }

    /// Every variable set, in the order first set.
    pub fn env_overrides(&self) -> EnvOverrides {
        EnvOverrides(self.set.lock().unwrap_or_else(|e| e.into_inner()).clone())
    }
}

/// The variables an edition set at start, laid over the environment.
///
/// They deliberately override values the operator set (in the process environment or the
/// install's env file): an edition sets a variable because the value must be its own, for
/// example a key every box of a group must share. An operator who wants their own value
/// configures the edition, not the variable. `Debug` shows the names only: the values may
/// be secrets.
#[derive(Clone, Default, PartialEq, Eq)]
pub struct EnvOverrides(pub Vec<(String, String)>);

impl std::fmt::Debug for EnvOverrides {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_list()
            .entries(self.0.iter().map(|(k, _)| k))
            .finish()
    }
}

impl EnvOverrides {
    /// `name`'s value set here, else `env`'s.
    pub fn lookup(&self, name: &str, env: &dyn Fn(&str) -> Option<String>) -> Option<String> {
        match self.0.iter().find(|(k, _)| k == name) {
            Some((_, v)) => Some(v.clone()),
            None => env(name),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_data_dir_the_app_has_not_started_in_does_not_open() {
        // No JWT secret file and none in the environment: an error to report, not a
        // panic or a file created.
        let dir = tempfile::tempdir().unwrap();
        let opened =
            EditionContext::open_with(dir.path().to_path_buf(), Upstream::new(1), &|_| None);
        assert!(opened.is_err());
        assert!(!dir.path().join("jwt_secret").exists());
    }

    fn start(env: &'static [(&'static str, &'static str)]) -> StartContext {
        StartContext::with_env(
            PathBuf::from("/nonexistent"),
            Box::new(move |k| {
                env.iter()
                    .find(|(name, _)| *name == k)
                    .map(|(_, v)| v.to_string())
            }),
        )
    }

    #[test]
    fn a_start_context_reads_the_environment_it_was_given() {
        let ctx = start(&[("VW_X", "from-env")]);
        assert_eq!(ctx.var("VW_X").as_deref(), Some("from-env"));
        assert_eq!(ctx.var("VW_Y"), None);
        assert!(ctx.env_overrides().is_empty());
    }

    #[test]
    fn a_value_set_in_the_start_context_wins_over_the_environment() {
        let ctx = start(&[("VW_X", "from-env")]);
        ctx.set_env("VW_X", "set-by-the-edition");
        ctx.set_env("VW_Z", "new");
        // Set twice: the last value counts, once.
        ctx.set_env("VW_Z", "newer");
        assert_eq!(ctx.var("VW_X").as_deref(), Some("set-by-the-edition"));
        assert_eq!(
            ctx.env_overrides(),
            EnvOverrides(vec![
                ("VW_X".to_string(), "set-by-the-edition".to_string()),
                ("VW_Z".to_string(), "newer".to_string()),
            ])
        );
    }

    #[test]
    fn overrides_show_their_names_not_their_values() {
        let overrides = EnvOverrides(vec![("VW_X".to_string(), "secret-value".to_string())]);
        assert_eq!(format!("{overrides:?}"), r#"["VW_X"]"#);
    }

    #[test]
    fn overrides_lay_over_a_lookup() {
        let overrides = EnvOverrides(vec![("VW_X".to_string(), "over".to_string())]);
        let env = |k: &str| (k == "VW_X" || k == "VW_Y").then(|| "under".to_string());
        assert_eq!(overrides.lookup("VW_X", &env).as_deref(), Some("over"));
        assert_eq!(overrides.lookup("VW_Y", &env).as_deref(), Some("under"));
        assert_eq!(overrides.lookup("VW_Z", &env), None);
    }

    #[test]
    fn the_secrets_an_edition_sets_open_the_verifier() {
        // No secret in the environment or the data dir; the edition set both.
        let dir = tempfile::tempdir().unwrap();
        crate::db::open_db(&dir.path().join("vllm-warden.db")).unwrap();
        let overrides = EnvOverrides(vec![
            (
                "VW_JWT_SECRET".to_string(),
                "jwt-secret-jwt-secret-jwt-secret-jwt-secret".to_string(),
            ),
            (
                "VW_COOKIE_SECRET".to_string(),
                "cookie-secret-cookie-secret-cookie-secret".to_string(),
            ),
        ]);
        let opened = EditionContext::open_with(dir.path().to_path_buf(), Upstream::new(1), &|k| {
            overrides.lookup(k, &|_| None)
        });
        assert!(opened.is_ok());
    }
}
