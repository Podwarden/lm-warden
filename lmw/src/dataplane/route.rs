//! The route decision for a `/v1` request: what the edition's [`RequestHook`] said, with the
//! core's backstops applied. Pure: no I/O, so it is tested without a server.

use std::collections::HashMap;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use crate::edition_context::{RequestHook, Route, RouteRequest, TargetKind};

/// The `code` of the refusal for a request that would be forwarded a second time.
pub const FORWARD_LOOP: &str = "forward_loop";

/// How long an incident stays quiet after it printed a line.
const QUIET: Duration = Duration::from_secs(60);

/// What the core noted about the hook. The model, the request id and the principal are
/// never part of a line.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Incident {
    Panicked,
    ForwardLoop,
    ExternalForward,
}

impl Incident {
    fn text(self) -> &'static str {
        match self {
            Incident::Panicked => {
                "request hook panicked in route(); serving the request on this box"
            }
            Incident::ForwardLoop => {
                "request hook asked to forward a request that arrived from another box; refused as forward_loop"
            }
            Incident::ExternalForward => {
                "request hook asked to forward a request for an external model; serving it on this box"
            }
        }
    }
}

/// Rate limit for the hook's incident lines: one per incident per minute.
#[derive(Default)]
pub struct HookLog {
    /// Per incident: when its last line printed, and how many were held back since.
    seen: Mutex<HashMap<Incident, (Instant, u64)>>,
}

impl HookLog {
    /// The line to print (without the "lmw: " prefix), or None while the incident printed less
    /// than 60 s before `now`. A line after suppressed ones ends with
    /// " (<n> more since the last line)".
    pub fn note(&self, what: Incident, now: Instant) -> Option<String> {
        let mut seen = self.seen.lock().unwrap_or_else(|e| e.into_inner());
        match seen.get_mut(&what) {
            Some((last, suppressed)) if now.saturating_duration_since(*last) < QUIET => {
                *suppressed += 1;
                None
            }
            Some((last, suppressed)) => {
                let n = std::mem::take(suppressed);
                *last = now;
                Some(line(what, n))
            }
            None => {
                seen.insert(what, (now, 0));
                Some(line(what, 0))
            }
        }
    }

    fn print(&self, what: Incident, now: Instant) {
        if let Some(l) = self.note(what, now) {
            crate::eprint_line(&l);
        }
    }
}

fn line(what: Incident, suppressed: u64) -> String {
    match suppressed {
        0 => what.text().to_string(),
        n => format!("{} ({n} more since the last line)", what.text()),
    }
}

/// Where to serve `req`. No hook, a request that arrived forwarded (the hook is not asked) and
/// a hook that panics all mean `Local`. A `Forward` for a request that was forwarded already is
/// refused (508), and a `Forward` for an external model is served here.
///
/// The default panic hook still prints each hook panic (location and message) to stderr,
/// outside the one-line-a-minute limit; lmw sets no hook on purpose.
pub fn decide(
    hook: Option<&dyn RequestHook>,
    req: &RouteRequest<'_>,
    log: &HookLog,
    now: Instant,
) -> Route {
    let Some(hook) = hook else {
        return Route::Local;
    };
    if req.inbound_forwarded {
        return Route::Local;
    }
    let route = match catch_unwind(AssertUnwindSafe(|| hook.route(req))) {
        Ok(route) => route,
        Err(_) => {
            log.print(Incident::Panicked, now);
            return Route::Local;
        }
    };
    if matches!(route, Route::Forward { .. }) {
        if req.hop >= 1 {
            log.print(Incident::ForwardLoop, now);
            return Route::Refuse {
                status: 508,
                code: FORWARD_LOOP,
                message:
                    "this request was forwarded to this box already and is not forwarded again"
                        .into(),
            };
        }
        if req.target == TargetKind::External {
            log.print(Incident::ExternalForward, now);
            return Route::Local;
        }
    }
    route
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::edition_context::{
        BoxFuture, ForwardFailure, ForwardedIdentity, LocalReadiness, PeerRef, Principal,
        RequestHook, Route, RouteRequest, TargetKind,
    };
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::{Duration, Instant};

    struct Counting {
        route: Route,
        calls: AtomicUsize,
        panic: bool,
    }

    impl Counting {
        fn new(route: Route) -> Self {
            Counting {
                route,
                calls: AtomicUsize::new(0),
                panic: false,
            }
        }
    }

    impl RequestHook for Counting {
        fn route(&self, _req: &RouteRequest<'_>) -> Route {
            self.calls.fetch_add(1, Ordering::SeqCst);
            if self.panic {
                panic!("scripted panic");
            }
            self.route.clone()
        }

        fn forward<'a>(
            &'a self,
            _peer: &'a PeerRef,
            _identity: &'a ForwardedIdentity,
            _req: axum::http::Request<bytes::Bytes>,
        ) -> BoxFuture<'a, Result<axum::http::Response<axum::body::Body>, ForwardFailure>> {
            unreachable!("decide never forwards")
        }

        fn inbound_identity(
            &self,
            _parts: &axum::http::request::Parts,
        ) -> Option<ForwardedIdentity> {
            None
        }
    }

    fn forward() -> Route {
        Route::Forward {
            peer: PeerRef("b".into()),
            retry: None,
        }
    }

    fn req<'a>(p: &'a Principal, target: TargetKind) -> RouteRequest<'a> {
        RouteRequest::new(
            "r",
            "/v1/chat/completions",
            "m",
            p,
            LocalReadiness::NotReady,
            target,
        )
    }

    fn principal() -> Principal {
        Principal::Session("admin".into())
    }

    #[test]
    fn no_hook_is_local() {
        let p = principal();
        let log = HookLog::default();
        let r = decide(None, &req(&p, TargetKind::Engine), &log, Instant::now());
        assert_eq!(r, Route::Local);
    }

    #[test]
    fn inbound_forwarded_is_local_without_asking_the_hook() {
        let p = principal();
        let hook = Counting::new(forward());
        let mut rq = req(&p, TargetKind::Engine);
        rq.inbound_forwarded = true;
        let r = decide(Some(&hook), &rq, &HookLog::default(), Instant::now());
        assert_eq!(r, Route::Local);
        assert_eq!(hook.calls.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn a_panicking_hook_is_local() {
        let p = principal();
        let mut hook = Counting::new(Route::Local);
        hook.panic = true;
        let log = HookLog::default();
        let now = Instant::now();
        let r = decide(Some(&hook), &req(&p, TargetKind::Engine), &log, now);
        assert_eq!(r, Route::Local);
        assert!(log.note(Incident::Panicked, now).is_none());
    }

    #[test]
    fn forward_at_hop_one_is_forward_loop() {
        let p = principal();
        let hook = Counting::new(forward());
        let mut rq = req(&p, TargetKind::Engine);
        rq.hop = 1;
        let log = HookLog::default();
        let now = Instant::now();
        let r = decide(Some(&hook), &rq, &log, now);
        assert_eq!(
            r,
            Route::Refuse {
                status: 508,
                code: FORWARD_LOOP,
                message:
                    "this request was forwarded to this box already and is not forwarded again"
                        .into(),
            }
        );
        assert!(log.note(Incident::ForwardLoop, now).is_none());
    }

    #[test]
    fn forward_at_hop_two_is_forward_loop() {
        let p = principal();
        let hook = Counting::new(forward());
        let mut rq = req(&p, TargetKind::Engine);
        rq.hop = 2;
        let r = decide(Some(&hook), &rq, &HookLog::default(), Instant::now());
        assert!(
            matches!(r, Route::Refuse { status: 508, code, .. } if code == FORWARD_LOOP),
            "{r:?}"
        );
    }

    #[test]
    fn refuse_at_hop_one_passes_through() {
        let p = principal();
        let refuse = Route::Refuse {
            status: 403,
            code: "no_egress",
            message: "no".into(),
        };
        let hook = Counting::new(refuse.clone());
        let mut rq = req(&p, TargetKind::Engine);
        rq.hop = 1;
        let r = decide(Some(&hook), &rq, &HookLog::default(), Instant::now());
        assert_eq!(r, refuse);
    }

    #[test]
    fn forward_for_an_external_target_is_local() {
        let p = principal();
        let hook = Counting::new(forward());
        let log = HookLog::default();
        let now = Instant::now();
        let r = decide(Some(&hook), &req(&p, TargetKind::External), &log, now);
        assert_eq!(r, Route::Local);
        assert!(log.note(Incident::ExternalForward, now).is_none());
    }

    #[test]
    fn refuse_and_local_pass_through() {
        let p = principal();
        let refuse = Route::Refuse {
            status: 403,
            code: "no_egress",
            message: "no".into(),
        };
        let hook = Counting::new(refuse.clone());
        let log = HookLog::default();
        let now = Instant::now();
        assert_eq!(
            decide(Some(&hook), &req(&p, TargetKind::External), &log, now),
            refuse
        );
        let hook = Counting::new(Route::Local);
        assert_eq!(
            decide(Some(&hook), &req(&p, TargetKind::Engine), &log, now),
            Route::Local
        );
        let hook = Counting::new(forward());
        assert_eq!(
            decide(Some(&hook), &req(&p, TargetKind::Engine), &log, now),
            forward()
        );
    }

    #[test]
    fn hook_log_prints_once_a_minute_per_incident() {
        let log = HookLog::default();
        let t0 = Instant::now();
        assert!(log.note(Incident::Panicked, t0).is_some());
        assert!(log
            .note(Incident::Panicked, t0 + Duration::from_secs(30))
            .is_none());
        assert!(log
            .note(Incident::ForwardLoop, t0 + Duration::from_secs(30))
            .is_some());
        let s = log
            .note(Incident::Panicked, t0 + Duration::from_secs(61))
            .unwrap();
        assert!(s.ends_with(" (1 more since the last line)"), "{s}");
    }
}
