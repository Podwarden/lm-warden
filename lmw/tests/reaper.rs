//! The orphan reaper (`engine::reaper`), the #218 cases of
//! `tests/unit/runtime/test_engine_watchdog.py`: a fake /proc tree for the cmdlines and
//! parent chains, a fake `getsid`, a recording kill and log, and stubbed compute apps.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde_json::json;

use lmw::engine::load::runner::BoxFuture;
use lmw::engine::reaper::{
    classify, classify_until, reap, reap_orphans, stuck_runs, wait_released, AppsSource, Host,
    Ownership, Timing, LEDGER_CAP, LEDGER_TTL,
};
use lmw::engine::table::{EngineTable, RunPid, SpawnRequest};
use lmw::gpu::run::{FakeAnswer, FakeRunner};
use lmw::gpu::smi::NVIDIA_SMI_APPS_CMD;

/// A real foreign command line, of the shape the old substring test could not tell from
/// our own workers.
const FOREIGN_CMD: &str = "/home/researcher/.venv/bin/python -m vllm.entrypoints.openai.api_server --model mistralai/Mistral-7B-v0.3 --port 8000";

const EPERM: i32 = libc::EPERM;
const ESRCH: i32 = libc::ESRCH;

// ---------------------------------------------------------------------------
// The fake host
// ---------------------------------------------------------------------------

/// What the fake host did: the pids it killed and the lines it logged.
#[derive(Clone, Default)]
struct Seen {
    killed: Arc<Mutex<Vec<u32>>>,
    lines: Arc<Mutex<Vec<String>>>,
}

impl Seen {
    fn killed(&self) -> Vec<u32> {
        let mut k = self.killed.lock().unwrap().clone();
        k.sort();
        k
    }

    fn lines(&self) -> Vec<String> {
        self.lines.lock().unwrap().clone()
    }
}

/// `/proc/<pid>/cmdline` as the kernel writes it: NUL after every argument.
fn write_cmd(root: &Path, pid: i32, cmd: &str) {
    let d = root.join(pid.to_string());
    std::fs::create_dir_all(&d).unwrap();
    let mut raw: Vec<u8> = cmd.split(' ').collect::<Vec<_>>().join("\0").into_bytes();
    raw.push(0);
    std::fs::write(d.join("cmdline"), raw).unwrap();
}

fn write_ppid(root: &Path, pid: i32, ppid: i32) {
    let d = root.join(pid.to_string());
    std::fs::create_dir_all(&d).unwrap();
    std::fs::write(
        d.join("status"),
        format!("Name:\tx\nState:\tS (sleeping)\nTgid:\t{pid}\nPid:\t{pid}\nPPid:\t{ppid}\n"),
    )
    .unwrap();
}

struct Fake {
    _dir: tempfile::TempDir,
    host: Arc<Host>,
    seen: Seen,
}

/// The fake host: `cmds` and `parents` go into a fake /proc tree, `sids` is the
/// `getsid` answer (`Err(errno)` for an unreadable session), `kill_errors` the errno a
/// kill of that pid fails with.
fn fake(
    cmds: &[(i32, &str)],
    sids: &[(i32, Result<i32, i32>)],
    parents: &[(i32, i32)],
    kill_errors: &[(i32, i32)],
) -> Fake {
    let dir = tempfile::tempdir().unwrap();
    for (pid, cmd) in cmds {
        write_cmd(dir.path(), *pid, cmd);
    }
    for (pid, ppid) in parents {
        write_ppid(dir.path(), *pid, *ppid);
    }
    let sids: HashMap<i32, Result<i32, i32>> = sids.iter().cloned().collect();
    let kill_errors: HashMap<i32, i32> = kill_errors.iter().cloned().collect();
    let seen = Seen::default();
    let (killed, lines) = (Arc::clone(&seen.killed), Arc::clone(&seen.lines));
    let host = Host {
        proc_root: dir.path().to_path_buf(),
        getsid: Box::new(move |pid| sids.get(&pid).cloned().unwrap_or(Err(ESRCH))),
        kill: Box::new(move |pid| match kill_errors.get(&pid) {
            Some(e) => Err(*e),
            None => {
                killed.lock().unwrap().push(pid as u32);
                Ok(())
            }
        }),
        log: Box::new(move |line| lines.lock().unwrap().push(line)),
        // Neither the fake pids nor their sessions are the test process's own.
        self_pid: 4_000_000,
        self_sid: Some(4_000_000),
    };
    Fake {
        _dir: dir,
        host: Arc::new(host),
        seen,
    }
}

fn timing(wait: Duration, interval: Duration) -> Timing {
    Timing {
        wait,
        interval,
        bound: Duration::from_secs(45),
    }
}

fn owned(sessions: &[i32], live: &[i32]) -> Ownership {
    Ownership {
        sessions: sessions.iter().copied().collect(),
        live_pids: live.iter().copied().collect(),
    }
}

/// Compute apps that change between reads: each read pops the next answer, the last one
/// repeats.
struct Apps(Mutex<Vec<Vec<(u32, u64)>>>);

impl Apps {
    fn fixed(apps: &[(u32, u64)]) -> Apps {
        Apps(Mutex::new(vec![apps.to_vec()]))
    }

    fn sequence(seq: Vec<Vec<(u32, u64)>>) -> Apps {
        Apps(Mutex::new(seq))
    }
}

impl AppsSource for Apps {
    fn apps(&self) -> BoxFuture<'_, Vec<(u32, u64)>> {
        let mut g = self.0.lock().unwrap();
        let next = if g.len() > 1 {
            g.remove(0)
        } else {
            g[0].clone()
        };
        Box::pin(async move { next })
    }
}

// ---------------------------------------------------------------------------
// The stranger
// ---------------------------------------------------------------------------

#[test]
fn declines_foreign_session() {
    // The exact process #218 is about: another tenant's vLLM, same cmdline.
    let f = fake(&[(31337, FOREIGN_CMD)], &[(31337, Ok(31000))], &[], &[]);
    let got = reap(&owned(&[800137], &[]), &[(31337, 10550)], &f.host);
    assert!(got.killed.is_empty());
    assert!(
        f.seen.killed().is_empty(),
        "a cmdline substring is not an ownership signal"
    );
    let cmd80: String = format!("{FOREIGN_CMD} ").chars().take(80).collect();
    assert_eq!(
        got.declined,
        vec![format!(
            "pid 31337: session=31000 not one of ours; 10550 MiB; {cmd80}"
        )]
    );
}

#[test]
fn never_kills_a_second_wardens_orphaned_workers() {
    let f = fake(
        &[(700001, "VLLM::Worker_TP0"), (700002, "VLLM::Worker_TP1")],
        &[(700001, Ok(690000)), (700002, Ok(690000))],
        &[(700001, 1), (700002, 1)],
        &[],
    );
    let got = reap(
        &owned(&[800137], &[]),
        &[(700001, 10550), (700002, 10550)],
        &f.host,
    );
    assert!(got.killed.is_empty());
    assert!(f.seen.killed().is_empty());
    assert_eq!(got.declined.len(), 2);
}

#[test]
fn kills_nothing_when_it_can_attribute_nothing() {
    let f = fake(
        &[(801467, "VLLM::Worker_TP0"), (31337, FOREIGN_CMD)],
        &[(801467, Ok(800137)), (31337, Ok(31000))],
        &[],
        &[],
    );
    let got = reap(
        &Ownership::default(),
        &[(801467, 10550), (31337, 4000)],
        &f.host,
    );
    assert!(got.killed.is_empty());
    assert!(f.seen.killed().is_empty());
}

#[test]
fn declined_kills_are_logged_with_a_reason() {
    let f = fake(
        &[
            (31337, FOREIGN_CMD),
            (555, "/usr/bin/python3 train_resnet.py"),
        ],
        &[(31337, Ok(31000)), (555, Ok(800137))],
        &[(555, 1)],
        &[],
    );
    let got = reap(
        &owned(&[800137], &[]),
        &[(31337, 10550), (555, 8000)],
        &f.host,
    );
    assert!(got.killed.is_empty());
    let cmd80: String = format!("{FOREIGN_CMD} ").chars().take(80).collect();
    assert_eq!(
        f.seen.lines(),
        vec![format!(
            "watchdog: leaving 2 GPU process(es) alone — not provably ours (#218): \
             pid 31337: session=31000 not one of ours; 10550 MiB; {cmd80}; \
             pid 555: in our session 800137 but does not look like vLLM; 8000 MiB; \
             /usr/bin/python3 train_resnet.py "
        )]
    );
}

#[test]
fn unreadable_session_says_why_it_refused() {
    for (errno, code) in [(EPERM, "EPERM"), (ESRCH, "ESRCH")] {
        let f = fake(
            &[(801467, "VLLM::Worker_TP0")],
            &[(801467, Err(errno))],
            &[],
            &[],
        );
        let got = reap(&owned(&[801467], &[]), &[(801467, 24604)], &f.host);
        assert!(
            f.seen.killed().is_empty(),
            "an unreadable session must never become a kill"
        );
        assert_eq!(
            got.declined,
            vec![format!(
                "pid 801467: session=unreadable ({code}) not one of ours; 24604 MiB; VLLM::Worker_TP0 "
            )]
        );
    }
}

#[test]
fn unreadable_session_with_an_unnamed_errno_says_the_number() {
    // Python: errno.errorcode.get(exc.errno, str(exc.errno)).
    let f = fake(&[(7, "VLLM::Worker_TP0")], &[(7, Err(9999))], &[], &[]);
    let (_, declined) = classify(&owned(&[7], &[]), &[(7, 1)], &f.host);
    assert_eq!(
        declined,
        vec![
            "pid 7: session=unreadable (9999) not one of ours; 1 MiB; VLLM::Worker_TP0 "
                .to_string()
        ]
    );
}

#[test]
fn pid_reuse_is_declined() {
    // Session ids are pids and pid numbers wrap: a session we recorded re-created by an
    // unrelated leader must not turn its processes into kills.
    let f = fake(
        &[(555, "/usr/bin/python3 train_resnet.py")],
        &[(555, Ok(800137))],
        &[(555, 1)],
        &[],
    );
    let got = reap(&owned(&[800137], &[]), &[(555, 8000)], &f.host);
    assert!(got.killed.is_empty());
    assert!(f.seen.killed().is_empty());
    assert_eq!(
        got.declined,
        vec![
            "pid 555: in our session 800137 but does not look like vLLM; 8000 MiB; /usr/bin/python3 train_resnet.py "
                .to_string()
        ]
    );
}

#[test]
fn look_alike_guard_takes_either_spelling() {
    // "VLLM::" (the worker's comm) or "vllm" in any case.
    let f = fake(
        &[
            (11, "VLLM::EngineCore"),
            (12, "/opt/VLlm/bin/python"),
            (13, "python"),
        ],
        &[(11, Ok(100)), (12, Ok(100)), (13, Ok(100))],
        &[],
        &[],
    );
    let (reapable, declined) = classify(&owned(&[100], &[]), &[(11, 1), (12, 1), (13, 1)], &f.host);
    let pids: Vec<u32> = reapable.iter().map(|(p, _)| *p).collect();
    assert_eq!(pids, vec![11, 12]);
    assert_eq!(declined.len(), 1);
}

// ---------------------------------------------------------------------------
// Never lmw, never init: beyond Python's guards
// ---------------------------------------------------------------------------

/// A fake host whose own pid is 50 and whose own session is 40.
fn fake_self(cmds: &[(i32, &str)], sids: &[(i32, Result<i32, i32>)]) -> Fake {
    let mut f = fake(cmds, sids, &[], &[]);
    let host = Arc::get_mut(&mut f.host).unwrap();
    host.self_pid = 50;
    host.self_sid = Some(40);
    f
}

#[test]
fn pid_0_and_1_are_never_reaped() {
    let f = fake_self(&[(1, "vllm init"), (0, "vllm")], &[(1, Ok(1)), (0, Ok(0))]);
    let got = reap(&owned(&[0, 1], &[]), &[(1, 5), (0, 6)], &f.host);
    assert!(f.seen.killed().is_empty());
    assert_eq!(
        got.declined,
        vec![
            "pid 1: pid 1 is never ours; 5 MiB; vllm init ".to_string(),
            "pid 0: pid 0 is never ours; 6 MiB; vllm ".to_string(),
        ]
    );
}

#[test]
fn lmw_itself_is_never_reaped() {
    let f = fake_self(&[(50, "lmw vllm")], &[(50, Ok(77))]);
    let got = reap(&owned(&[77], &[]), &[(50, 5)], &f.host);
    assert!(f.seen.killed().is_empty());
    assert_eq!(
        got.declined,
        vec!["pid 50: pid 50 is lmw itself; 5 MiB; lmw vllm ".to_string()]
    );
}

#[test]
fn lmws_own_session_is_never_reaped() {
    // Even when the caller names that session (a doomed pid gone wrong).
    let f = fake_self(&[(60, "VLLM::Worker_TP0")], &[(60, Ok(40))]);
    let got = reap(&owned(&[40], &[]), &[(60, 5)], &f.host);
    assert!(f.seen.killed().is_empty());
    assert_eq!(
        got.declined,
        vec!["pid 60: session 40 is lmw's own; 5 MiB; VLLM::Worker_TP0 ".to_string()]
    );
}

// ---------------------------------------------------------------------------
// Our own orphans
// ---------------------------------------------------------------------------

#[test]
fn reaps_our_own_orphaned_workers() {
    // 2026-08-17: four VLLM::Worker_TP* held 10550 MiB each after EngineCore and the
    // wrapper were both gone. Reparented to the container shim, not pid 1.
    let f = fake(
        &[(801467, "VLLM::Worker_TP0"), (801590, "VLLM::Worker_TP1")],
        &[(801467, Ok(800137)), (801590, Ok(800137))],
        &[(801467, 794190), (801590, 794190), (794190, 0)],
        &[],
    );
    let got = reap(
        &owned(&[800137], &[]),
        &[(801467, 10550), (801590, 10550)],
        &f.host,
    );
    assert_eq!(got.killed, vec![801467, 801590]);
    assert_eq!(f.seen.killed(), vec![801467, 801590]);
    assert!(got.declined.is_empty());
    assert_eq!(
        f.seen.lines(),
        vec![
            "watchdog: killed orphaned GPU holder 801467 (VLLM::Worker_TP0 )".to_string(),
            "watchdog: killed orphaned GPU holder 801590 (VLLM::Worker_TP1 )".to_string(),
        ]
    );
}

#[test]
fn killed_line_cuts_the_cmdline_at_60_chars() {
    let long = format!("vllm {}", "x".repeat(100));
    let f = fake(&[(5, long.as_str())], &[(5, Ok(100))], &[], &[]);
    reap(&owned(&[100], &[]), &[(5, 1)], &f.host);
    let cmd60: String = format!("{long} ").chars().take(60).collect();
    assert_eq!(
        f.seen.lines(),
        vec![format!("watchdog: killed orphaned GPU holder 5 ({cmd60})")]
    );
}

#[test]
fn could_not_kill_is_logged_and_the_rest_still_die() {
    let f = fake(
        &[
            (10, "VLLM::Worker_TP0"),
            (11, "VLLM::Worker_TP1"),
            (12, "VLLM::Worker_TP2"),
        ],
        &[(10, Ok(100)), (11, Ok(100)), (12, Ok(100))],
        &[],
        &[(10, ESRCH), (11, EPERM)],
    );
    let got = reap(&owned(&[100], &[]), &[(10, 1), (11, 1), (12, 1)], &f.host);
    assert_eq!(got.killed, vec![12]);
    assert_eq!(
        f.seen.lines(),
        vec![
            "watchdog: could not kill orphan 10: [Errno 3] No such process".to_string(),
            "watchdog: could not kill orphan 11: [Errno 1] Operation not permitted".to_string(),
            "watchdog: killed orphaned GPU holder 12 (VLLM::Worker_TP2 )".to_string(),
        ]
    );
}

#[test]
fn never_kills_workers_of_a_live_engine() {
    // A second, healthy model survives the first one's recovery, though its wrapper's
    // session is one of ours. Not declined either: a live engine's worker is fine.
    let f = fake(
        &[(900001, "VLLM::Worker_TP0")],
        &[(900001, Ok(888000))],
        &[(900001, 888000), (888000, 794190)],
        &[],
    );
    let got = reap(
        &owned(&[800137, 888000], &[888000]),
        &[(900001, 10550)],
        &f.host,
    );
    assert!(got.killed.is_empty());
    assert!(got.declined.is_empty());
    assert!(f.seen.lines().is_empty());
}

#[test]
fn declines_live_ancestor() {
    // In a session of ours (an exited wrapper's) but with a live run among its ancestors:
    // it belongs to an engine that is still running, so it is left alone, silently.
    let f = fake(
        &[(900002, "VLLM::Worker_TP0")],
        &[(900002, Ok(800137))],
        &[(900002, 900001), (900001, 888000), (888000, 794190)],
        &[],
    );
    let got = reap(
        &owned(&[800137, 888000], &[888000]),
        &[(900002, 10550)],
        &f.host,
    );
    assert!(got.killed.is_empty());
    assert!(f.seen.killed().is_empty());
    assert!(got.declined.is_empty());
}

#[test]
fn ancestor_walk_stops_after_20_levels() {
    // Python: `while cur and cur > 1 and seen < 20`: the 21st parent is not looked at.
    let mut parents: Vec<(i32, i32)> = (0..25).map(|i| (5000 + i, 5001 + i)).collect();
    parents.push((5025, 0));
    let cmds = [(5000, "VLLM::Worker_TP0")];
    let f = fake(&cmds, &[(5000, Ok(100))], &parents, &[]);
    // live at depth 20 (5020 is the 20th parent): found.
    let (r, _) = classify(&owned(&[100], &[5020]), &[(5000, 1)], &f.host);
    assert!(r.is_empty());
    // live at depth 21: never reached, so the worker is reapable.
    let (r, _) = classify(&owned(&[100], &[5021]), &[(5000, 1)], &f.host);
    assert_eq!(r.len(), 1);
}

#[test]
fn live_engine_survives_a_broken_parent_chain() {
    let f = fake(
        &[(900001, "VLLM::Worker_TP0")],
        &[(900001, Ok(888000))],
        &[],
        &[],
    );
    let got = reap(&owned(&[888000], &[888000]), &[(900001, 10550)], &f.host);
    assert!(got.killed.is_empty());
    assert!(f.seen.killed().is_empty());
}

// ---------------------------------------------------------------------------
// The ownership the table gives
// ---------------------------------------------------------------------------

/// A run spawned `age_s` ago; an exited one exited right then.
fn run(model: &str, pid: u32, age_s: u64, running: bool, now: Instant) -> RunPid {
    let spawned_at = now - Duration::from_secs(age_s);
    RunPid {
        run_id: format!("r{pid}"),
        model_id: model.to_string(),
        pid: Some(pid),
        spawned_at,
        exited_at: (!running).then_some(spawned_at),
        running,
    }
}

/// An exited run spawned `spawned_s` ago that exited `exited_s` ago.
fn exited(model: &str, pid: u32, spawned_s: u64, exited_s: u64, now: Instant) -> RunPid {
    RunPid {
        run_id: format!("r{pid}"),
        model_id: model.to_string(),
        pid: Some(pid),
        spawned_at: now - Duration::from_secs(spawned_s),
        exited_at: Some(now - Duration::from_secs(exited_s)),
        running: false,
    }
}

#[test]
fn ttl_counts_from_the_exit() {
    // An engine that served for 2 h and crashed a minute ago: its workers are ours.
    let now = Instant::now() + Duration::from_secs(100_000);
    let runs = vec![
        exited("m", 100, 7200, 60, now),
        exited("m", 101, 7200, 901, now),
        exited("m", 102, 7200, 900, now),
    ];
    let o = Ownership::for_restart(&runs, "m", &[], now);
    assert_eq!(o.sessions, BTreeSet::from([100, 102]));
}

#[test]
fn cap_keeps_the_8_most_recently_seen() {
    // Live runs count as seen now; exited ones at their exit. Spawn order is not it.
    let now = Instant::now() + Duration::from_secs(100_000);
    let mut runs: Vec<RunPid> = (0..9)
        .map(|i| exited("m", 100 + i, 10 + i as u64, 100 - i as u64, now))
        .collect();
    runs.push(run("m", 200, 5000, true, now));
    let o = Ownership::for_restart(&runs, "m", &[], now);
    // The live run takes a slot (Python's tick re-records it, so it is the newest), then
    // the 7 latest exits: 100 and 101 exited longest ago and drop out.
    let want: BTreeSet<i32> = (102..109).chain([200]).collect();
    assert_eq!(o.sessions, want);
}

#[test]
fn doomed_pids_at_or_below_1_are_dropped() {
    let o = Ownership::for_restart(&[], "m", &[-5, 0, 1, 2], Instant::now());
    assert_eq!(o.sessions, BTreeSet::from([2]));
}

#[test]
fn ownership_takes_the_models_runs_and_every_live_run() {
    let now = Instant::now() + Duration::from_secs(10_000);
    let runs = vec![
        run("m", 100, 10, false, now),
        run("m", 101, 5, true, now),
        run("other", 200, 5, true, now),
        run("other", 201, 5, false, now),
        RunPid {
            run_id: "rnone".into(),
            model_id: "m".into(),
            pid: None,
            spawned_at: now,
            exited_at: Some(now),
            running: false,
        },
    ];
    let o = Ownership::for_restart(&runs, "m", &[300, 0], now);
    assert_eq!(o.sessions, BTreeSet::from([100, 101, 200, 300]));
    assert_eq!(o.live_pids, BTreeSet::from([101, 200]));
}

#[test]
fn ledger_entry_expires() {
    let now = Instant::now() + Duration::from_secs(10_000);
    assert_eq!(LEDGER_TTL, Duration::from_secs(900));
    let runs = vec![
        run("m", 100, 900, false, now),
        run("m", 101, 901, false, now),
    ];
    let o = Ownership::for_restart(&runs, "m", &[], now);
    assert_eq!(
        o.sessions,
        BTreeSet::from([100]),
        "inside the TTL inclusive, past it gone"
    );
}

#[test]
fn ledger_keeps_the_newest_8() {
    let now = Instant::now() + Duration::from_secs(10_000);
    assert_eq!(LEDGER_CAP, 8);
    let runs: Vec<RunPid> = (0..10)
        .map(|i| run("m", 100 + i, 100 - i as u64, false, now))
        .collect();
    let o = Ownership::for_restart(&runs, "m", &[], now);
    assert_eq!(o.sessions, (102..110).collect::<BTreeSet<i32>>());
}

#[test]
fn a_live_run_past_the_ttl_still_protects_and_owns() {
    // Python's tick re-records a live wrapper every interval, so it never expires.
    let now = Instant::now() + Duration::from_secs(10_000);
    let runs = vec![run("m", 100, 5000, true, now)];
    let o = Ownership::for_restart(&runs, "m", &[], now);
    assert_eq!(o.sessions, BTreeSet::from([100]));
    assert_eq!(o.live_pids, BTreeSet::from([100]));
}

// ---------------------------------------------------------------------------
// Waiting for the VRAM to come back
// ---------------------------------------------------------------------------

#[tokio::test]
async fn wait_returns_when_our_orphans_are_gone() {
    let f = fake(&[], &[], &[], &[]);
    let apps = Apps::fixed(&[]);
    let ok = wait_released(
        &owned(&[800137], &[]),
        &apps,
        &f.host,
        Duration::from_secs(1),
        Duration::from_millis(10),
    )
    .await;
    assert!(ok);
}

#[tokio::test]
async fn wait_times_out_while_ours_still_holds() {
    let f = fake(
        &[(801467, "VLLM::Worker_TP0")],
        &[(801467, Ok(800137))],
        &[(801467, 794190), (794190, 0)],
        &[],
    );
    let apps = Apps::fixed(&[(801467, 10550)]);
    let t0 = Instant::now();
    let ok = wait_released(
        &owned(&[800137], &[]),
        &apps,
        &f.host,
        Duration::from_millis(200),
        Duration::from_millis(50),
    )
    .await;
    assert!(!ok);
    assert!(t0.elapsed() >= Duration::from_millis(200));
    assert!(f.seen.killed().is_empty(), "the wait never kills");
}

/// Compute apps whose read answers only after `delay` (a slow nvidia-smi, a loaded host).
struct SlowApps(Duration, Vec<(u32, u64)>);

impl AppsSource for SlowApps {
    fn apps(&self) -> BoxFuture<'_, Vec<(u32, u64)>> {
        Box::pin(async move {
            tokio::time::sleep(self.0).await;
            self.1.clone()
        })
    }
}

#[tokio::test]
async fn a_wait_whose_classification_is_cut_short_is_not_released() {
    // The apps read starts before the deadline and answers after it, so the
    // classification looks at none of them: our holder is still there, not released.
    let f = fake(
        &[(801467, "VLLM::Worker_TP0")],
        &[(801467, Ok(800137))],
        &[(801467, 794190), (794190, 0)],
        &[],
    );
    let apps = SlowApps(Duration::from_millis(150), vec![(801467, 10550)]);
    let ok = wait_released(
        &owned(&[800137], &[]),
        &apps,
        &f.host,
        Duration::from_millis(100),
        Duration::from_millis(10),
    )
    .await;
    assert!(!ok, "a holder never looked at is not released");
}

#[tokio::test]
async fn wait_ends_once_the_holder_lets_go() {
    let f = fake(
        &[(801467, "VLLM::Worker_TP0")],
        &[(801467, Ok(800137))],
        &[],
        &[],
    );
    let apps = Apps::sequence(vec![vec![(801467, 10550)], vec![(801467, 10550)], vec![]]);
    let ok = wait_released(
        &owned(&[800137], &[]),
        &apps,
        &f.host,
        Duration::from_secs(5),
        Duration::from_millis(10),
    )
    .await;
    assert!(ok);
}

#[tokio::test]
async fn wait_does_not_block_on_a_foreign_holder() {
    let f = fake(&[(31337, FOREIGN_CMD)], &[(31337, Ok(31000))], &[], &[]);
    let apps = Apps::fixed(&[(31337, 10550)]);
    let ok = wait_released(
        &owned(&[800137], &[]),
        &apps,
        &f.host,
        Duration::from_secs(1),
        Duration::from_millis(10),
    )
    .await;
    assert!(ok);
}

// ---------------------------------------------------------------------------
// The whole restart reap
// ---------------------------------------------------------------------------

#[tokio::test]
async fn no_apps_means_released() {
    // NVML and nvidia-smi both unavailable: nothing killed, released at once.
    let f = fake(&[], &[], &[], &[]);
    let table = EngineTable::new();
    let t0 = Instant::now();
    let a = reap_orphans(
        &table,
        "m",
        None,
        &[800137],
        &Apps::fixed(&[]),
        Arc::clone(&f.host),
        Timing::ROUTE,
    )
    .await;
    assert_eq!(a.killed, Vec::<u32>::new());
    assert!(a.declined.is_empty());
    assert!(a.released);
    assert!(
        t0.elapsed() < Duration::from_secs(1),
        "no wait when nothing was killed"
    );
}

#[tokio::test]
async fn reap_answer_says_released_false_while_ours_still_holds() {
    let f = fake(
        &[(801467, "VLLM::Worker_TP0")],
        &[(801467, Ok(800137))],
        &[],
        &[],
    );
    let a = reap_orphans(
        &EngineTable::new(),
        "m",
        None,
        &[800137],
        &Apps::fixed(&[(801467, 10550)]),
        Arc::clone(&f.host),
        timing(Duration::from_millis(100), Duration::from_millis(20)),
    )
    .await;
    assert_eq!(a.killed, vec![801467]);
    assert!(!a.released);
}

#[tokio::test]
async fn the_bound_cuts_the_wait_short() {
    let f = fake(
        &[(801467, "VLLM::Worker_TP0")],
        &[(801467, Ok(800137))],
        &[],
        &[],
    );
    let t0 = Instant::now();
    let a = reap_orphans(
        &EngineTable::new(),
        "m",
        None,
        &[800137],
        &Apps::fixed(&[(801467, 10550)]),
        Arc::clone(&f.host),
        Timing {
            wait: Duration::from_secs(30),
            interval: Duration::from_millis(10),
            bound: Duration::from_millis(200),
        },
    )
    .await;
    assert_eq!(a.killed, vec![801467]);
    assert!(!a.released);
    assert!(t0.elapsed() < Duration::from_secs(5));
}

#[tokio::test]
async fn declined_only_needs_no_wait() {
    let f = fake(&[(31337, FOREIGN_CMD)], &[(31337, Ok(31000))], &[], &[]);
    let a = reap_orphans(
        &EngineTable::new(),
        "m",
        None,
        &[],
        &Apps::fixed(&[(31337, 10550)]),
        Arc::clone(&f.host),
        Timing::ROUTE,
    )
    .await;
    assert!(a.killed.is_empty());
    assert_eq!(a.declined.len(), 1);
    assert!(a.released);
}

fn sh(dir: &Path, model_id: &str, script: &str) -> SpawnRequest {
    SpawnRequest {
        model_id: model_id.to_string(),
        argv: vec!["sh".into(), "-c".into(), script.into()],
        env: BTreeMap::from([("PATH".to_string(), "/bin:/usr/bin".to_string())]),
        log_dir: dir.to_path_buf(),
        log_max_bytes: 0,
    }
}

#[tokio::test]
async fn reaps_workers_of_an_exited_run() {
    // Review Focus 1: the wrapper died on its own (nobody terminated it) and left its
    // workers holding VRAM; the table still knows the exited run, so the restart's reap
    // finds its session without any doomed pid from the caller.
    let dir = tempfile::tempdir().unwrap();
    let table = EngineTable::new();
    let s = table.spawn(sh(dir.path(), "m", "exit 3")).await.unwrap();
    assert_eq!(
        table.wait(&s.run_id, Duration::from_secs(10)).await,
        Some(lmw::engine::table::WaitOutcome::Exited(3))
    );
    let wrapper = s.pid as i32;
    let f = fake(
        &[(801467, "VLLM::Worker_TP0"), (31337, FOREIGN_CMD)],
        &[(801467, Ok(wrapper)), (31337, Ok(31000))],
        &[(801467, 794190)],
        &[],
    );
    let apps = Apps::sequence(vec![
        vec![(801467, 10550), (31337, 4000)],
        vec![(31337, 4000)],
    ]);
    let a = reap_orphans(
        &table,
        "m",
        None,
        &[],
        &apps,
        Arc::clone(&f.host),
        timing(Duration::from_secs(5), Duration::from_millis(10)),
    )
    .await;
    assert_eq!(a.killed, vec![801467]);
    assert_eq!(f.seen.killed(), vec![801467]);
    assert_eq!(a.declined.len(), 1);
    assert!(a.declined[0].starts_with("pid 31337: session=31000 not one of ours; 4000 MiB; "));
    assert!(a.released);
    // Another model's restart does not own that session.
    let f2 = fake(
        &[(801467, "VLLM::Worker_TP0")],
        &[(801467, Ok(wrapper))],
        &[],
        &[],
    );
    let b = reap_orphans(
        &table,
        "other",
        None,
        &[],
        &Apps::fixed(&[(801467, 10550)]),
        Arc::clone(&f2.host),
        timing(Duration::from_secs(1), Duration::from_millis(10)),
    )
    .await;
    assert!(b.killed.is_empty());
}

#[tokio::test]
async fn a_running_run_of_any_model_is_live() {
    let dir = tempfile::tempdir().unwrap();
    let table = EngineTable::new();
    let s = table
        .spawn(sh(dir.path(), "other", "exec sleep 600"))
        .await
        .unwrap();
    let runs = table.run_pids();
    let mine: Vec<&RunPid> = runs.iter().filter(|r| r.pid == Some(s.pid)).collect();
    assert_eq!(mine.len(), 1);
    assert!(mine[0].running);
    assert_eq!(mine[0].model_id, "other");
    assert!(mine[0].spawned_at.elapsed() < Duration::from_secs(10));
    let o = Ownership::for_restart(&runs, "m", &[], Instant::now());
    assert!(o.live_pids.contains(&(s.pid as i32)));
    assert!(o.sessions.contains(&(s.pid as i32)));
    table.terminate_all(Duration::from_secs(1)).await;
}

// ---------------------------------------------------------------------------
// The real sources
// ---------------------------------------------------------------------------

#[tokio::test]
async fn probe_apps_falls_back_to_nvidia_smi_and_takes_pid_and_memory() {
    use lmw::config::{ProbeMode, Profile};
    use lmw::gpu::nvml::FakeNvml;
    use lmw::gpu::GpuProbe;
    let runner = FakeRunner::new([(
        NVIDIA_SMI_APPS_CMD.join(" "),
        FakeAnswer::Exit {
            code: 0,
            stdout:
                "801467, GPU-1, VLLM::Worker_TP0, 10550\n31337, GPU-1, python, [Not Supported]\n"
                    .into(),
            stderr: String::new(),
        },
    )]);
    let probe = GpuProbe::new(
        Profile::Linux,
        ProbeMode::Auto,
        runner,
        FakeNvml::from_case(&json!({"nvml": null})),
    );
    assert_eq!(probe.apps().await, vec![(801467, 10550)]);
}

#[tokio::test]
async fn probe_apps_with_neither_source_is_empty() {
    use lmw::config::{ProbeMode, Profile};
    use lmw::gpu::nvml::FakeNvml;
    use lmw::gpu::GpuProbe;
    let probe = GpuProbe::new(
        Profile::Linux,
        ProbeMode::Auto,
        FakeRunner::new([]),
        FakeNvml::from_case(&json!({"nvml": null})),
    );
    assert_eq!(probe.apps().await, Vec::<(u32, u64)>::new());
}

#[tokio::test]
async fn probe_apps_reads_nvml_first() {
    use lmw::config::{ProbeMode, Profile};
    use lmw::gpu::nvml::FakeNvml;
    use lmw::gpu::GpuProbe;
    let nvml = json!({"nvml": {
        "driver_version": "550", "cuda_version": "12.4", "gpus": [], "topology": null,
        "apps": [{"pid": 4242, "gpu_uuid": "GPU-1", "process_name": "VLLM::Worker_TP0", "memory_mib": 777}],
    }});
    let probe = GpuProbe::new(
        Profile::Linux,
        ProbeMode::Auto,
        FakeRunner::new([]),
        FakeNvml::from_case(&nvml),
    );
    assert_eq!(probe.apps().await, vec![(4242, 777)]);
    assert!(
        probe.runner().calls().is_empty(),
        "nvidia-smi only when NVML has no answer"
    );
}

#[cfg(target_os = "linux")]
#[tokio::test]
async fn system_host_reads_the_real_session_and_cmdline() {
    // A local run is a session leader: getsid of its pid is its pid, and of a pid that
    // does not exist is ESRCH.
    let dir = tempfile::tempdir().unwrap();
    let table = EngineTable::new();
    let s = table
        .spawn(sh(dir.path(), "m", "exec sleep 600"))
        .await
        .unwrap();
    let host = Host::system();
    assert_eq!((host.getsid)(s.pid as i32), Ok(s.pid as i32));
    assert_eq!((host.getsid)(i32::MAX), Err(ESRCH));
    // Not ours: our own test process is in a session no run started.
    let me = std::process::id();
    let o = owned(&[s.pid as i32], &[s.pid as i32]);
    let (r, d) = classify(&o, &[(s.pid, 1), (me, 2)], &host);
    assert!(r.is_empty(), "a live run's own process is fine");
    assert_eq!(d.len(), 1);
    assert!(
        d[0].starts_with(&format!("pid {me}: pid {me} is lmw itself; 2 MiB; ")),
        "{d:?}"
    );
    table.terminate_all(Duration::from_secs(1)).await;
}

/// The compute apps of a real host: `pid` while it runs (not gone, not a zombie).
#[cfg(target_os = "linux")]
struct WhileAlive(u32, u64);

#[cfg(target_os = "linux")]
impl AppsSource for WhileAlive {
    fn apps(&self) -> BoxFuture<'_, Vec<(u32, u64)>> {
        let stat = std::fs::read_to_string(format!("/proc/{}/stat", self.0)).unwrap_or_default();
        let alive = !stat.is_empty() && !stat.contains(") Z ");
        let apps = if alive {
            vec![(self.0, self.1)]
        } else {
            vec![]
        };
        Box::pin(async move { apps })
    }
}

#[cfg(target_os = "linux")]
#[tokio::test]
async fn reaps_the_real_worker_an_exited_run_left_behind() {
    // Review Focus 1 on the real host (getsid, /proc, SIGKILL): the run's shell forks a
    // "vllm" worker in its session and exits on its own; the reap finds the worker
    // through the table's exited run (no doomed pid), kills it and sees it gone.
    let dir = tempfile::tempdir().unwrap();
    let worker = dir.path().join("vllm-worker");
    std::os::unix::fs::symlink("/bin/sleep", &worker).unwrap();
    let pidfile = dir.path().join("worker.pid");
    let script = format!(
        "{} 600 & echo $! > {}.tmp && mv {}.tmp {}; exit 0",
        worker.display(),
        pidfile.display(),
        pidfile.display(),
        pidfile.display()
    );
    let table = EngineTable::new();
    let s = table.spawn(sh(dir.path(), "m", &script)).await.unwrap();
    table.wait(&s.run_id, Duration::from_secs(10)).await;
    let deadline = Instant::now() + Duration::from_secs(10);
    while !pidfile.exists() {
        assert!(
            Instant::now() < deadline,
            "the worker pid was never written"
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    let wpid: u32 = std::fs::read_to_string(&pidfile)
        .unwrap()
        .trim()
        .parse()
        .unwrap();
    let apps = WhileAlive(wpid, 10550);
    assert_eq!(apps.apps().await, vec![(wpid, 10550)], "the worker runs");
    let a = reap_orphans(
        &table,
        "m",
        None,
        &[],
        &apps,
        Arc::new(Host::system()),
        timing(Duration::from_secs(10), Duration::from_millis(50)),
    )
    .await;
    if !a.killed.contains(&wpid) {
        unsafe { libc::kill(wpid as i32, libc::SIGKILL) };
    }
    assert_eq!(a.killed, vec![wpid], "{a:?}");
    assert!(a.declined.is_empty(), "{a:?}");
    assert!(a.released, "{a:?}");
}

#[tokio::test]
async fn a_run_that_did_not_exit_is_said_and_left_alone() {
    // The unload gave up on the wrapper (D-state): the model table no longer holds it, but
    // the run is still running, so its workers stay protected; the answer says why.
    let dir = tempfile::tempdir().unwrap();
    let table = EngineTable::new();
    let stuck = table
        .spawn(sh(dir.path(), "m", "exec sleep 600"))
        .await
        .unwrap();
    let held = table
        .spawn(sh(dir.path(), "m", "exec sleep 600"))
        .await
        .unwrap();
    let other = table
        .spawn(sh(dir.path(), "x", "exec sleep 600"))
        .await
        .unwrap();
    let wrapper = stuck.pid as i32;
    let f = fake(
        &[(801467, "VLLM::Worker_TP0")],
        &[(801467, Ok(wrapper))],
        &[],
        &[],
    );
    let a = reap_orphans(
        &table,
        "m",
        Some(&held.run_id),
        &[],
        &Apps::fixed(&[(801467, 10550)]),
        Arc::clone(&f.host),
        Timing::ROUTE,
    )
    .await;
    assert!(a.killed.is_empty());
    assert!(f.seen.killed().is_empty());
    let p = stuck.pid;
    assert_eq!(
        a.declined,
        vec![format!(
            "pid {p}: model's run {p} did not exit; its workers are left alone"
        )]
    );
    assert_eq!(
        f.seen.lines(),
        vec![format!(
            "watchdog: m's run {p} did not exit; its workers are left alone"
        )]
    );
    // Nothing held at all (the unload removed it): every live run of the model is stuck;
    // another model's live run never is.
    let mut want = vec![stuck.pid, held.pid];
    want.sort_unstable();
    assert_eq!(stuck_runs(&table.run_pids(), "m", None), want);
    assert!(!stuck_runs(&table.run_pids(), "m", None).contains(&other.pid));
    // The held run is not stuck.
    assert_eq!(
        stuck_runs(&table.run_pids(), "m", Some(&stuck.run_id)),
        vec![held.pid]
    );
    table.terminate_all(Duration::from_secs(1)).await;
}

#[test]
fn classification_stops_at_its_deadline() {
    let f = fake(
        &[(10, "VLLM::Worker_TP0"), (11, "VLLM::Worker_TP1")],
        &[(10, Ok(100)), (11, Ok(100))],
        &[],
        &[],
    );
    let past = Instant::now();
    let (r, d) = classify_until(
        &owned(&[100], &[]),
        &[(10, 1), (11, 1)],
        &f.host,
        Some(past),
    );
    assert!(r.is_empty() && d.is_empty());
    assert_eq!(
        f.seen.lines(),
        vec![
            "watchdog: orphan reap cut short at its deadline; 2 GPU process(es) not looked at"
                .to_string()
        ]
    );
    let later = Instant::now() + Duration::from_secs(60);
    let (r, _) = classify_until(
        &owned(&[100], &[]),
        &[(10, 1), (11, 1)],
        &f.host,
        Some(later),
    );
    assert_eq!(r.len(), 2);
}
