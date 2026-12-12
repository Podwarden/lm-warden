//! The edition hook: the enterprise build adds routes, the community build adds none.

use std::{fmt, sync::Arc};

use axum::Router;

use crate::edition_context::{EditionContext, LensPolicy, LensSink, RequestHook};
pub use crate::edition_context::{EnvOverrides, StartContext};

/// Why an edition cannot start. [`run`](crate::run::run) prints it and exits 1, so the
/// message says what is wrong and what to do; it never carries a secret.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrepareError(String);

impl PrepareError {
    pub fn new(message: impl Into<String>) -> Self {
        PrepareError(message.into())
    }
}

impl fmt::Display for PrepareError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for PrepareError {}

pub trait Edition: Send + Sync + 'static {
    fn name(&self) -> &'static str;

    /// Runs once at start, after the migrations and before anything reads the sign-in
    /// secrets or the network key: before the Python app is started and before the
    /// verifier opens. It may write files in `ctx.data_dir` and set environment variables
    /// with [`StartContext::set_env`]; those reach both lmw and the app, over the values
    /// in the process environment. It runs on a blocking thread inside lmw's runtime
    /// (`tokio::runtime::Handle::current()` is available to block on). An error stops
    /// start-up: lmw prints it and exits 1.
    fn prepare(&self, _ctx: &StartContext) -> Result<(), PrepareError> {
        Ok(())
    }

    /// Merged ahead of the fallback that forwards to the Python app.
    fn routes(&self, _ctx: &EditionContext) -> Router {
        Router::new()
    }

    /// The edition's say in where a `/v1` request is served. None: every request is
    /// served on this box.
    fn request_hook(&self, _ctx: &EditionContext) -> Option<Arc<dyn RequestHook>> {
        None
    }

    /// How Prompt Lens treats request text. Read before the app starts, because
    /// [`EditionContext`] does not exist yet then.
    fn lens_policy(&self) -> LensPolicy {
        LensPolicy::stored()
    }

    /// Where Prompt Lens records go. None means the core's sink over
    /// [`Edition::lens_policy`]. From S2-8 the core refuses to start when `Some(sink)` has
    /// `sink.policy() != lens_policy()`.
    fn lens_sink(&self, _ctx: &EditionContext) -> Option<Arc<dyn LensSink>> {
        None
    }
}

pub struct Community;

impl Edition for Community {
    fn name(&self) -> &'static str {
        "community"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn community_edition_name() {
        assert_eq!(Community.name(), "community");
    }

    /// Every file under `dir`, with its bytes and mode, sorted by path.
    fn snapshot(dir: &std::path::Path) -> Vec<(std::path::PathBuf, Vec<u8>, u32)> {
        use std::os::unix::fs::PermissionsExt;
        let mut out = Vec::new();
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            let meta = std::fs::metadata(&path).unwrap();
            let bytes = if meta.is_file() {
                std::fs::read(&path).unwrap()
            } else {
                Vec::new()
            };
            out.push((path, bytes, meta.permissions().mode()));
        }
        out.sort();
        out
    }

    #[test]
    fn community_prepare_leaves_the_environment_and_the_data_dir_unchanged() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("jwt_secret"), "from-the-file\n").unwrap();
        std::fs::write(
            dir.path().join("kvsig_network_key"),
            format!("v1:{}\n", "ab".repeat(32)),
        )
        .unwrap();
        let files = snapshot(dir.path());
        let env: Vec<(std::ffi::OsString, std::ffi::OsString)> = std::env::vars_os().collect();

        let ctx = StartContext::new(dir.path().to_path_buf());
        Community.prepare(&ctx).unwrap();

        assert!(ctx.env_overrides().is_empty());
        assert_eq!(snapshot(dir.path()), files);
        let after: Vec<(std::ffi::OsString, std::ffi::OsString)> = std::env::vars_os().collect();
        assert_eq!(after, env);
    }

    #[test]
    fn community_has_no_hook_and_stores_lens_text() {
        assert_eq!(Community.lens_policy(), LensPolicy::stored());
        let dir = tempfile::tempdir().unwrap();
        crate::db::open_db(&dir.path().join("vllm-warden.db")).unwrap();
        let ctx = EditionContext::open_with(
            dir.path().to_path_buf(),
            crate::forward::Upstream::new(1),
            &|k| match k {
                "VW_JWT_SECRET" => Some("jwt-secret-jwt-secret-jwt-secret-jwt-secret".into()),
                "VW_COOKIE_SECRET" => Some("cookie-secret-cookie-secret-cookie-secret".into()),
                _ => None,
            },
        )
        .unwrap();
        assert!(Community.request_hook(&ctx).is_none());
        assert!(Community.lens_sink(&ctx).is_none());
    }
}
