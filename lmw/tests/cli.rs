//! The command line: `lmw --edition` names the edition and starts nothing.

use std::process::{Command, Stdio};

#[test]
fn edition_flag_prints_the_edition_and_starts_nothing() {
    // No environment at all: had lmw read its config, migrated or started the app, it
    // would have failed or hung instead.
    let out = Command::new(env!("CARGO_BIN_EXE_lmw"))
        .arg("--edition")
        .env_clear()
        .stdin(Stdio::null())
        .output()
        .unwrap();
    assert!(out.status.success(), "{out:?}");
    assert_eq!(String::from_utf8_lossy(&out.stdout), "community\n");
    assert_eq!(String::from_utf8_lossy(&out.stderr), "");
}

#[test]
fn lens_policy_flag_prints_stored_and_starts_nothing() {
    let out = Command::new(env!("CARGO_BIN_EXE_lmw"))
        .arg("--lens-policy")
        .env_clear()
        .stdin(Stdio::null())
        .output()
        .unwrap();
    assert!(out.status.success(), "{out:?}");
    assert_eq!(String::from_utf8_lossy(&out.stdout), "stored\n");
    assert_eq!(String::from_utf8_lossy(&out.stderr), "");
}
