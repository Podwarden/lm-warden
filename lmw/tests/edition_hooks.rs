//! The edition hooks used from outside the crate, through the public API only, the way an
//! edition crate uses them.

use axum::body::Body;
use axum::http::{Request, Response};
use bytes::Bytes;
use lmw::edition::Edition;
use lmw::edition_context::{
    BoxFuture, ForwardFailure, ForwardedIdentity, LensPolicy, LocalLoad, LocalReadiness, PeerRef,
    Principal, RemoteModel, RequestHook, RetryTo, Route, RouteRequest, TargetKind,
};

/// Answers every request with the route it was built with.
struct Scripted(Route);

impl RequestHook for Scripted {
    fn route(&self, _req: &RouteRequest<'_>) -> Route {
        self.0.clone()
    }

    fn forward<'a>(
        &'a self,
        _peer: &'a PeerRef,
        _identity: &'a ForwardedIdentity,
        _req: Request<Bytes>,
    ) -> BoxFuture<'a, Result<Response<Body>, ForwardFailure>> {
        Box::pin(async {
            Err(ForwardFailure {
                retry_allowed: true,
                status: 502,
                code: "x".into(),
                message: "m".into(),
            })
        })
    }

    fn inbound_identity(&self, parts: &axum::http::request::Parts) -> Option<ForwardedIdentity> {
        parts.extensions.get::<ForwardedIdentity>().cloned()
    }
}

fn identity() -> ForwardedIdentity {
    ForwardedIdentity {
        principal: Principal::Token {
            id: "t1".into(),
            hash: "ab".repeat(32),
        },
        model: "m".into(),
        scope: "inference".into(),
        kv_tenant_id: "family-1".into(),
        request_id: "req-1".into(),
    }
}

#[tokio::test]
async fn a_hook_from_outside_the_crate_routes_and_reads_extensions() {
    let scripted = Route::Forward {
        peer: PeerRef("box-2".into()),
        retry: Some(RetryTo::Local),
    };
    let hook = Scripted(scripted.clone());

    let principal = Principal::Session("admin".into());
    let mut req = RouteRequest::new(
        "req-1",
        "/v1/chat/completions",
        "m",
        &principal,
        LocalReadiness::Ready(LocalLoad {
            running: 1,
            queued: 0,
            capacity: 4,
        }),
        TargetKind::Engine,
    );
    req.hop = 1;
    req.inbound_forwarded = true;
    assert_eq!(hook.route(&req), scripted);

    let (mut parts, ()) = Request::builder().body(()).unwrap().into_parts();
    let (empty, ()) = Request::builder().body(()).unwrap().into_parts();
    parts.extensions.insert(identity());
    assert_eq!(hook.inbound_identity(&parts), Some(identity()));
    assert_eq!(hook.inbound_identity(&empty), None);

    let failed = hook
        .forward(
            &PeerRef("box-2".into()),
            &identity(),
            Request::new(Bytes::new()),
        )
        .await
        .unwrap_err();
    assert_eq!(failed.status, 502);
    assert!(failed.retry_allowed);

    assert!(hook.remote_models().is_empty());
}

#[test]
fn remote_model_fields_are_settable_after_new() {
    let mut m = RemoteModel::new("m".into(), vec![PeerRef("box-2".into())]);
    m.max_model_len = Some(32768);
    assert_eq!(m.max_model_len, Some(32768));
}

struct Mem;

impl Edition for Mem {
    fn name(&self) -> &'static str {
        "mem"
    }

    fn lens_policy(&self) -> LensPolicy {
        LensPolicy::holder_memory(900)
    }
}

#[test]
fn an_edition_overrides_the_lens_policy() {
    assert_eq!(Mem.lens_policy(), LensPolicy::holder_memory(900));
    assert_eq!(Mem.lens_policy().env_value(), "holder-memory:900");
    assert!(Mem.lens_policy().is_memory_only());
}
