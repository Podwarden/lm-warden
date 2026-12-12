//! The `lmw-module` CLI end to end: digest, sign, verify and the revocation list, on a
//! tempdir module with a key the test generates (trusted through `LMW_MODULE_TEST_KEYS`).

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use aws_lc_rs::rand::SystemRandom;
use aws_lc_rs::signature::{Ed25519KeyPair, KeyPair};

const BIN: &str = env!("CARGO_BIN_EXE_lmw-module");

struct Key {
    file: PathBuf,
    public_hex: String,
    pkcs8: Vec<u8>,
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

fn b64(data: &[u8]) -> String {
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::new();
    for c in data.chunks(3) {
        let n = (c[0] as u32) << 16
            | (*c.get(1).unwrap_or(&0) as u32) << 8
            | *c.get(2).unwrap_or(&0) as u32;
        for i in 0..4 {
            if i <= c.len() {
                out.push(T[(n >> (18 - 6 * i) & 63) as usize] as char);
            } else {
                out.push('=');
            }
        }
    }
    out
}

fn key(dir: &Path, name: &str) -> Key {
    let pkcs8 = Ed25519KeyPair::generate_pkcs8(&SystemRandom::new()).unwrap();
    let pair = Ed25519KeyPair::from_pkcs8(pkcs8.as_ref()).unwrap();
    let file = dir.join(name);
    fs::write(&file, pkcs8.as_ref()).unwrap();
    Key {
        file,
        public_hex: hex(pair.public_key().as_ref()),
        pkcs8: pkcs8.as_ref().to_vec(),
    }
}

fn run(args: &[&str], trusted: Option<&Key>) -> Output {
    let mut c = Command::new(BIN);
    c.args(args).env_remove("LMW_MODULE_TEST_KEYS");
    if let Some(k) = trusted {
        c.env("LMW_MODULE_TEST_KEYS", &k.public_hex);
    }
    c.output().unwrap()
}

fn err(o: &Output) -> String {
    String::from_utf8_lossy(&o.stderr).into_owned()
}

fn out(o: &Output) -> String {
    String::from_utf8_lossy(&o.stdout).trim().to_string()
}

const BASE: &str = include_str!("fixtures/modules/behaviour_only/engine.toml");

/// The behaviour-only fixture plus a folder `[payload]` naming `digest`.
fn manifest(digest: &str) -> String {
    format!("{BASE}\n[payload]\nkind = \"folder\"\ntree_digest = \"{digest}\"\n")
}

/// A module dir whose manifest is a template; the real one is written by `finish`.
fn module(root: &Path) -> PathBuf {
    let dir = root.join("demo");
    fs::create_dir_all(dir.join("lib")).unwrap();
    fs::write(dir.join("run.sh"), "#!/bin/sh\nexit 0\n").unwrap();
    fs::write(dir.join("lib/data.txt"), "hello\n").unwrap();
    dir
}

fn digest_into_manifest(dir: &Path) -> String {
    fs::write(
        dir.join("engine.toml"),
        manifest(&format!("sha256:{}", "0".repeat(64))),
    )
    .unwrap();
    let o = run(&["digest", dir.to_str().unwrap()], None);
    assert!(o.status.success(), "{}", err(&o));
    let d = out(&o);
    assert!(d.starts_with("sha256:"), "{d}");
    fs::write(dir.join("engine.toml"), manifest(&d)).unwrap();
    d
}

#[test]
fn digest_then_sign_then_verify() {
    let t = tempfile::tempdir().unwrap();
    let k = key(t.path(), "k.p8");
    let dir = module(t.path());
    digest_into_manifest(&dir);
    let o = run(
        &[
            "sign",
            "--key",
            k.file.to_str().unwrap(),
            dir.to_str().unwrap(),
        ],
        None,
    );
    assert!(o.status.success(), "{}", err(&o));
    assert_eq!(fs::read(dir.join("engine.sig")).unwrap().len(), 72);
    let o = run(&["verify", dir.to_str().unwrap()], Some(&k));
    assert!(o.status.success(), "{}", err(&o));
    let text = out(&o);
    assert!(text.starts_with("signed by test ("), "{text}");
    assert_eq!(text.len(), "signed by test (".len() + 16 + 1, "{text}");
    // A key the verifier does not trust is refused.
    let other = key(t.path(), "other.p8");
    let o = run(&["verify", dir.to_str().unwrap()], Some(&other));
    assert_eq!(o.status.code(), Some(1));
    assert!(err(&o).contains("unknown key"), "{}", err(&o));
}

#[test]
fn sign_refuses_stale_digest() {
    let t = tempfile::tempdir().unwrap();
    let k = key(t.path(), "k.p8");
    let dir = module(t.path());
    let d = digest_into_manifest(&dir);
    fs::write(dir.join("lib/data.txt"), "changed\n").unwrap();
    let o = run(
        &[
            "sign",
            "--key",
            k.file.to_str().unwrap(),
            dir.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(o.status.code(), Some(1));
    let e = err(&o);
    assert!(e.contains(&d), "declared digest missing: {e}");
    assert_eq!(e.matches("sha256:").count(), 2, "{e}");
    assert!(!dir.join("engine.sig").exists());
    // No payload at all is refused too.
    let no_payload = manifest("x")
        .split("\n[payload]")
        .next()
        .unwrap()
        .to_string();
    fs::write(dir.join("engine.toml"), no_payload).unwrap();
    let o = run(
        &[
            "sign",
            "--key",
            k.file.to_str().unwrap(),
            dir.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(o.status.code(), Some(1));
    assert!(err(&o).contains("[payload]"), "{}", err(&o));
}

#[test]
fn verify_reports_tamper() {
    let t = tempfile::tempdir().unwrap();
    let k = key(t.path(), "k.p8");
    let dir = module(t.path());
    digest_into_manifest(&dir);
    let sign = run(
        &[
            "sign",
            "--key",
            k.file.to_str().unwrap(),
            dir.to_str().unwrap(),
        ],
        None,
    );
    assert!(sign.status.success(), "{}", err(&sign));
    assert!(run(&["verify", dir.to_str().unwrap()], Some(&k))
        .status
        .success());

    // A folder file changes: the digest no longer matches.
    fs::write(dir.join("lib/data.txt"), "tampered\n").unwrap();
    let o = run(&["verify", dir.to_str().unwrap()], Some(&k));
    assert_eq!(o.status.code(), Some(1));
    assert!(err(&o).contains("does not match"), "{}", err(&o));
    fs::write(dir.join("lib/data.txt"), "hello\n").unwrap();
    assert!(run(&["verify", dir.to_str().unwrap()], Some(&k))
        .status
        .success());

    // A manifest byte changes: the signature no longer matches.
    let mut m = fs::read(dir.join("engine.toml")).unwrap();
    let at = m.windows(10).position(|w| w == b"vLLM-like\"").unwrap();
    m[at] = b'd';
    fs::write(dir.join("engine.toml"), m).unwrap();
    let o = run(&["verify", dir.to_str().unwrap()], Some(&k));
    assert_eq!(o.status.code(), Some(1));
    assert!(err(&o).contains("signature does not match"), "{}", err(&o));

    // Unsigned.
    fs::remove_file(dir.join("engine.sig")).unwrap();
    let o = run(&["verify", dir.to_str().unwrap()], Some(&k));
    assert_eq!(o.status.code(), Some(1));
    assert!(err(&o).contains("engine.sig"), "{}", err(&o));
}

#[test]
fn sign_accepts_base64_key_file() {
    let t = tempfile::tempdir().unwrap();
    let k = key(t.path(), "k.p8");
    let b64_file = t.path().join("k.b64");
    fs::write(&b64_file, format!("{}\n", b64(&k.pkcs8))).unwrap();
    let dir = module(t.path());
    digest_into_manifest(&dir);
    let o = run(
        &[
            "sign",
            "--key",
            b64_file.to_str().unwrap(),
            dir.to_str().unwrap(),
        ],
        None,
    );
    assert!(o.status.success(), "{}", err(&o));
    let o = run(&["verify", dir.to_str().unwrap()], Some(&k));
    assert!(o.status.success(), "{}", err(&o));
    // A bad key file is refused without echoing its bytes.
    let bad = t.path().join("bad");
    fs::write(&bad, "SECRETSECRETSECRET").unwrap();
    let o = run(
        &[
            "sign",
            "--key",
            bad.to_str().unwrap(),
            dir.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(o.status.code(), Some(1));
    assert!(!err(&o).contains("SECRETSECRET"), "{}", err(&o));
}

#[cfg(unix)]
#[test]
fn sign_replaces_a_symlinked_engine_sig_without_following_it() {
    let t = tempfile::tempdir().unwrap();
    let k = key(t.path(), "k.p8");
    let dir = module(t.path());
    digest_into_manifest(&dir);
    let victim = t.path().join("victim");
    fs::write(&victim, "keep").unwrap();
    std::os::unix::fs::symlink(&victim, dir.join("engine.sig")).unwrap();
    let o = run(
        &[
            "sign",
            "--key",
            k.file.to_str().unwrap(),
            dir.to_str().unwrap(),
        ],
        None,
    );
    assert!(o.status.success(), "{}", err(&o));
    assert_eq!(fs::read(&victim).unwrap(), b"keep");
    assert_eq!(fs::read(dir.join("engine.sig")).unwrap().len(), 72);
}

#[test]
fn sign_revocations_then_verify() {
    let t = tempfile::tempdir().unwrap();
    let k = key(t.path(), "k.p8");
    let list = t.path().join("revoked.toml");
    fs::write(
        &list,
        r#"format_version = 1
serial = 3
issued = "2026-12-09"

[[revoked]]
id = "demo"
version = "1.0.0"
reason = "bad build"
"#,
    )
    .unwrap();
    let o = run(
        &[
            "sign-revocations",
            "--key",
            k.file.to_str().unwrap(),
            list.to_str().unwrap(),
        ],
        None,
    );
    assert!(o.status.success(), "{}", err(&o));
    assert_eq!(fs::read(t.path().join("revoked.sig")).unwrap().len(), 72);
    let o = run(&["verify-revocations", list.to_str().unwrap()], Some(&k));
    assert!(o.status.success(), "{}", err(&o));
    assert!(out(&o).starts_with("signed by test ("), "{}", out(&o));
    // An edited list fails.
    let text = fs::read_to_string(&list)
        .unwrap()
        .replace("bad build", "ok build");
    fs::write(&list, text).unwrap();
    let o = run(&["verify-revocations", list.to_str().unwrap()], Some(&k));
    assert_eq!(o.status.code(), Some(1));
    // A signed list that does not parse is refused, as the scan would.
    fs::write(
        &list,
        "format_version = 1\nserial = 0\nissued = \"2026-12-09\"\n",
    )
    .unwrap();
    let o = run(
        &[
            "sign-revocations",
            "--key",
            k.file.to_str().unwrap(),
            list.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(o.status.code(), Some(1));
}

#[test]
fn usage_exits_2() {
    for args in [
        &[][..],
        &["--help"][..],
        &["bogus"][..],
        &["digest"][..],
        &["sign", "somedir"][..],
        &["verify", "a", "b"][..],
    ] {
        let o = run(args, None);
        assert_eq!(o.status.code(), Some(2), "{args:?}");
        assert!(err(&o).contains("usage"), "{args:?}: {}", err(&o));
    }
}

fn sign_ok(k: &Key, dir: &Path) {
    let o = run(
        &[
            "sign",
            "--key",
            k.file.to_str().unwrap(),
            dir.to_str().unwrap(),
        ],
        None,
    );
    assert!(o.status.success(), "{}", err(&o));
}

const STRATA: &str = include_str!("fixtures/modules/strata-like/engine.toml");

/// The strata-like folder template with `launch.program` set to `program`; `run.sh` is a
/// regular file in the dir.
fn template_module(root: &Path, program: &str) -> PathBuf {
    let dir = root.join("tpl");
    fs::create_dir_all(&dir).unwrap();
    fs::write(dir.join("run.sh"), "#!/bin/sh\n").unwrap();
    let body = STRATA.replace(
        "program = \"bin/strata-server\"",
        &format!("program = \"{program}\""),
    );
    fs::write(dir.join("engine.toml"), body).unwrap();
    dir
}

#[test]
fn verify_refuses_missing_program() {
    let t = tempfile::tempdir().unwrap();
    let k = key(t.path(), "k.p8");
    let dir = template_module(t.path(), "nope.sh");
    // A well-formed signature block from a trusted key is not enough.
    fs::write(dir.join("engine.sig"), [0u8; 72]).unwrap();
    let o = run(&["verify", dir.to_str().unwrap()], Some(&k));
    assert_eq!(o.status.code(), Some(1));
    assert!(
        err(&o).contains("launch.program: 'nope.sh' not found"),
        "{}",
        err(&o)
    );
}

#[test]
fn sign_refuses_program_outside_dir() {
    let t = tempfile::tempdir().unwrap();
    let k = key(t.path(), "k.p8");
    let dir = template_module(t.path(), "run.sh");
    fs::write(t.path().join("outside.sh"), "x").unwrap();
    fs::remove_file(dir.join("run.sh")).unwrap();
    std::os::unix::fs::symlink(t.path().join("outside.sh"), dir.join("run.sh")).unwrap();
    let o = run(
        &[
            "sign",
            "--key",
            k.file.to_str().unwrap(),
            dir.to_str().unwrap(),
        ],
        None,
    );
    assert_eq!(o.status.code(), Some(1));
    assert!(
        err(&o).contains("resolves outside the module dir"),
        "{}",
        err(&o)
    );
    assert!(!dir.join("engine.sig").exists());
}

#[test]
fn verify_refuses_symlinked_module_dir() {
    let t = tempfile::tempdir().unwrap();
    let k = key(t.path(), "k.p8");
    let dir = module(t.path());
    digest_into_manifest(&dir);
    sign_ok(&k, &dir);
    let link = t.path().join("link");
    std::os::unix::fs::symlink(&dir, &link).unwrap();
    let o = run(&["verify", link.to_str().unwrap()], Some(&k));
    assert_eq!(o.status.code(), Some(1));
    assert!(
        err(&o).contains("module dir must not be a symlink"),
        "{}",
        err(&o)
    );
    // A trailing separator would make the OS resolve the link: still refused.
    for arg in [
        format!("{}/", link.display()),
        format!("{}//", link.display()),
    ] {
        let o = run(&["verify", &arg], Some(&k));
        assert_eq!(o.status.code(), Some(1), "verify {arg}");
        assert!(
            err(&o).contains("module dir must not be a symlink"),
            "{}",
            err(&o)
        );
        let o = run(&["sign", "--key", k.file.to_str().unwrap(), &arg], None);
        assert_eq!(o.status.code(), Some(1), "sign {arg}");
        assert!(
            err(&o).contains("module dir must not be a symlink"),
            "{}",
            err(&o)
        );
    }
}

#[test]
fn sign_accepts_line_wrapped_base64_key() {
    let t = tempfile::tempdir().unwrap();
    let k = key(t.path(), "k.p8");
    let enc = b64(&k.pkcs8);
    let wrapped: Vec<&str> = enc
        .as_bytes()
        .chunks(20)
        .map(|c| std::str::from_utf8(c).unwrap())
        .collect();
    let f = t.path().join("wrapped.b64");
    fs::write(&f, wrapped.join("\n") + "\n").unwrap();
    let dir = module(t.path());
    digest_into_manifest(&dir);
    let o = run(
        &["sign", "--key", f.to_str().unwrap(), dir.to_str().unwrap()],
        None,
    );
    assert!(o.status.success(), "{}", err(&o));
}
