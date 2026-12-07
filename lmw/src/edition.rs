//! The edition hook: the enterprise build adds routes, the community build adds none.

pub trait Edition: Send + Sync + 'static {
    fn name(&self) -> &'static str;

    fn routes(&self) -> axum::Router {
        axum::Router::new()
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
