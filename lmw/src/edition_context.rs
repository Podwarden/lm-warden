//! What an edition's routes are given: the sign-in verifier, the Python app behind the
//! front door, and the data dir.
//!
//! [`run`](crate::run::run) opens it once the Python app is ready, never before: on a
//! fresh data dir the JWT secret file the verifier reads does not exist until the app's
//! start-up has created it. When it still does not open, lmw logs why and serves without
//! the edition's routes (their paths then reach the app), so the context can never stop
//! lmw from starting.

use std::io;
use std::path::PathBuf;
use std::sync::Arc;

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
}
