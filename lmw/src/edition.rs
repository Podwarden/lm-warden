//! The edition hook: the enterprise build adds routes, the community build adds none.

use axum::Router;

use crate::edition_context::EditionContext;

pub trait Edition: Send + Sync + 'static {
    fn name(&self) -> &'static str;

    /// Merged ahead of the fallback that forwards to the Python app.
    fn routes(&self, _ctx: &EditionContext) -> Router {
        Router::new()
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
}
