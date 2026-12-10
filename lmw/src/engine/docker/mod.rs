//! The Docker engine driver's pieces: the Engine API client over the daemon's unix socket
//! or TCP (`client`, `conn`, `host`, `route`), which sends the requests docker-py 7.1.0 sends
//! for the (removed) Python Docker driver, and the registry credentials for a pull from the docker config
//! (`auth`), and one engine run as a container (`run`). `fake` is a fake daemon for `lmw`'s own tests.

pub mod auth;
pub mod client;
pub(crate) mod conn;
#[cfg(any(test, feature = "test-support"))]
pub mod fake;
pub mod host;
pub(crate) mod route;
pub mod run;

pub use client::{DockerClient, DockerError, LogResponse, LogStream};
pub use host::{DaemonTls, DockerHost, ParsedHost, ServerCheck, TcpDaemon};
