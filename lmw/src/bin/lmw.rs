//! `lmw`, the community edition: [`lmw::run`] with no edition routes.

use std::sync::Arc;

use lmw::edition::Community;

#[tokio::main]
async fn main() {
    lmw::run(Arc::new(Community)).await
}
