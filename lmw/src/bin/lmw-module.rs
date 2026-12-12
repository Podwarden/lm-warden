//! `lmw-module`: fingerprints, signs and verifies engine modules and revocation lists. The
//! tool CI and developers use. `sign` and `verify` apply the scan's rules for one data-root
//! module dir: not a symlink, the template program check, the signature over the exact
//! `engine.toml` bytes, `[payload]` required, the folder digest. They do not apply the rules
//! that need the whole registry: duplicate ids, the revocation list, host compatibility.
//!
//! ```text
//! lmw-module digest <dir>
//! lmw-module sign --key <pkcs8 file> <dir>
//! lmw-module sign-revocations --key <pkcs8 file> <revoked.toml>
//! lmw-module verify <dir>
//! lmw-module verify-revocations <revoked.toml>
//! ```
//!
//! Exit 0 on success, 1 with one line on stderr for a refusal or failure, 2 for a usage error.
//! Key bytes are never printed.

use std::fs;
use std::io::Write;
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use lmw::modules::cli_support::{check_program, read_plain_file, Sig};
use lmw::modules::digest::tree_digest;
use lmw::modules::manifest::{self, Payload};
use lmw::modules::registry::Source;
use lmw::modules::revocation::{self, MAX_LIST_BYTES};
use lmw::modules::signing::{
    sign, trusted_keys, verify, TrustedKey, BLOCK_LEN, MODULE_DOMAIN, REVOCATION_DOMAIN,
};

const USAGE: &str = "usage:
  lmw-module digest <dir>
  lmw-module sign --key <pkcs8 file> <dir>
  lmw-module sign-revocations --key <pkcs8 file> <revoked.toml>
  lmw-module verify <dir>
  lmw-module verify-revocations <revoked.toml>";

/// Why a command stopped.
enum Stop {
    Usage,
    Fail(String),
}

type Res<T> = Result<T, Stop>;

fn fail<T>(msg: impl Into<String>) -> Res<T> {
    Err(Stop::Fail(msg.into()))
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match run(&args) {
        Ok(line) => {
            println!("{line}");
            ExitCode::SUCCESS
        }
        Err(Stop::Usage) => {
            eprintln!("{USAGE}");
            ExitCode::from(2)
        }
        Err(Stop::Fail(msg)) => {
            eprintln!("lmw-module: {msg}");
            ExitCode::from(1)
        }
    }
}

fn run(args: &[String]) -> Res<String> {
    let a: Vec<&str> = args.iter().map(String::as_str).collect();
    match a.as_slice() {
        ["digest", dir] => digest(Path::new(dir)),
        ["sign", "--key", key, dir] => sign_module(Path::new(key), Path::new(dir)),
        ["sign-revocations", "--key", key, list] => sign_list(Path::new(key), Path::new(list)),
        ["verify", dir] => verify_module(Path::new(dir), &keys()),
        ["verify-revocations", list] => verify_list(Path::new(list), &keys()),
        _ => Err(Stop::Usage),
    }
}

/// The keys `verify` trusts: this build's own, plus (test builds only) `LMW_MODULE_TEST_KEYS`.
fn keys() -> Vec<TrustedKey> {
    #[cfg_attr(not(feature = "test-helpers"), allow(unused_mut))]
    let mut keys = trusted_keys();
    // The variable's name is compiled in only with `test-helpers`.
    #[cfg(feature = "test-helpers")]
    keys.extend(test_keys(
        std::env::var("LMW_MODULE_TEST_KEYS").ok().as_deref(),
    ));
    keys
}

/// Comma-separated 64-hex public keys, named `test`. Built only with `test-helpers`.
#[cfg(feature = "test-helpers")]
fn test_keys(value: Option<&str>) -> Vec<TrustedKey> {
    let mut out = Vec::new();
    for part in value.unwrap_or("").split(',').map(str::trim) {
        let Some(bytes) = unhex(part).filter(|b| b.len() == 32) else {
            continue;
        };
        let mut public = [0u8; 32];
        public.copy_from_slice(&bytes);
        out.push(TrustedKey {
            id: lmw::modules::signing::key_id(&public),
            public,
            name: "test",
        });
    }
    out
}

/// Without `test-helpers` (every release build) there is no hook: `keys` never reads the
/// environment variable, and this stand-in yields nothing.
#[cfg(not(feature = "test-helpers"))]
#[allow(dead_code)]
fn test_keys(_value: Option<&str>) -> Vec<TrustedKey> {
    Vec::new()
}

#[cfg(feature = "test-helpers")]
fn unhex(s: &str) -> Option<Vec<u8>> {
    if !s.len().is_multiple_of(2) || !s.is_ascii() {
        return None;
    }
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).ok())
        .collect()
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn digest(dir: &Path) -> Res<String> {
    tree_digest(dir).or_else(|e| fail(format!("digest of {}: {e}", dir.display())))
}

/// The private key: raw PKCS#8 DER, or the same DER base64-encoded (a CI file variable).
/// The most a key file may hold: a PKCS#8 key is under 100 bytes, base64 a third more.
const MAX_KEY_BYTES: u64 = 4096;

fn read_key(path: &Path) -> Res<Vec<u8>> {
    use std::io::Read;
    let mut bytes = Vec::new();
    let read = fs::File::open(path).and_then(|f| f.take(MAX_KEY_BYTES + 1).read_to_end(&mut bytes));
    if let Err(e) = read {
        return fail(format!("cannot read key file {}: {e}", path.display()));
    }
    if bytes.len() as u64 > MAX_KEY_BYTES {
        return fail(format!(
            "key file {} is larger than {MAX_KEY_BYTES} bytes",
            path.display()
        ));
    }
    // `base64` wraps its output at 76 columns: drop all ASCII whitespace before detecting.
    let text: Vec<u8> = bytes
        .iter()
        .copied()
        .filter(|c| !c.is_ascii_whitespace())
        .collect();
    if !text.is_empty()
        && text
            .iter()
            .all(|c| c.is_ascii_alphanumeric() || b"+/=".contains(c))
    {
        if let Some(der) = base64_decode(&text) {
            return Ok(der);
        }
    }
    Ok(bytes)
}

fn base64_decode(text: &[u8]) -> Option<Vec<u8>> {
    let body = text
        .strip_suffix(b"==")
        .or_else(|| text.strip_suffix(b"="))
        .unwrap_or(text);
    if body.contains(&b'=') || body.len() % 4 == 1 || !text.len().is_multiple_of(4) {
        return None;
    }
    let mut out = Vec::with_capacity(body.len() * 3 / 4);
    let (mut acc, mut bits) = (0u32, 0u32);
    for &c in body {
        let v = match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => return None,
        };
        acc = acc << 6 | v as u32;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
            acc &= (1 << bits) - 1;
        }
    }
    Some(out)
}

/// `path` read like the scan reads a module file: bytes as they are on disk.
fn read_all(path: &Path) -> Res<Vec<u8>> {
    match fs::read(path) {
        Ok(b) => Ok(b),
        Err(e) => fail(format!("cannot read {}: {e}", path.display())),
    }
}

/// Writes `bytes` to `target` through a temp file in the same dir and a rename, so a
/// symlink at `target` is replaced, never followed.
fn write_atomic(target: &Path, bytes: &[u8]) -> Res<()> {
    let dir = match target.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    let name = target
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    let tmp: PathBuf = dir.join(format!(".{name}.tmp.{}", std::process::id()));
    // Only a file this call created is ever removed: a pre-existing one at the temp name
    // makes `create_new` fail and is left alone.
    let mut file = match fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o644)
        .custom_flags(libc::O_NOFOLLOW)
        .open(&tmp)
    {
        Ok(f) => f,
        Err(e) => return fail(format!("cannot write {}: {e}", target.display())),
    };
    let written = file
        .write_all(bytes)
        .and_then(|_| file.sync_all())
        .and_then(|_| fs::rename(&tmp, target));
    if let Err(e) = written {
        let _ = fs::remove_file(&tmp);
        return fail(format!("cannot write {}: {e}", target.display()));
    }
    Ok(())
}

/// `dir` without trailing `/` (the root `/` stays as it is).
fn without_trailing_separators(dir: &Path) -> &Path {
    let Some(s) = dir.to_str() else {
        return dir;
    };
    let trimmed = s.trim_end_matches('/');
    if trimmed.is_empty() {
        dir
    } else {
        Path::new(trimmed)
    }
}

/// A module dir's `engine.toml` bytes and parsed manifest, after the scan's dir and program
/// checks (in the scan's order: before the signature).
fn load_module(dir: &Path) -> Res<(Vec<u8>, manifest::Manifest)> {
    // `link/` would make symlink_metadata resolve through the link: check the bare name.
    let dir = without_trailing_separators(dir);
    if fs::symlink_metadata(dir).is_ok_and(|m| m.file_type().is_symlink()) {
        return fail("module dir must not be a symlink");
    }
    let bytes = read_all(&dir.join("engine.toml"))?;
    let text = std::str::from_utf8(&bytes)
        .or_else(|e| fail(format!("engine.toml is not valid UTF-8: {e}")))?;
    let m = manifest::parse(text).or_else(|e| fail(format!("engine.toml: {e}")))?;
    check_program(dir, &m).or_else(|(_, why)| fail(why))?;
    Ok((bytes, m))
}

fn sign_module(key: &Path, dir: &Path) -> Res<String> {
    let (bytes, m) = load_module(dir)?;
    match &m.payload {
        None => return fail("engine.toml must declare [payload] to be signed"),
        Some(Payload::Folder {
            tree_digest: declared,
        }) => {
            let actual = digest(dir)?;
            if &actual != declared {
                return fail(format!(
                    "folder digest {actual} does not match the declared {declared}; \
                     update [payload] tree_digest before signing"
                ));
            }
        }
        // The image digest is bound to launch.image when the manifest parses.
        Some(Payload::Image { .. }) => {}
    }
    let pkcs8 = read_key(key)?;
    let block =
        sign(MODULE_DOMAIN, &bytes, &pkcs8).or_else(|e| fail(format!("{}: {e}", key.display())))?;
    write_atomic(&dir.join("engine.sig"), &block)?;
    Ok(format!("signed {}", dir.join("engine.sig").display()))
}

fn sign_list(key: &Path, list: &Path) -> Res<String> {
    let bytes = read_list(list)?;
    parse_list(&bytes)?;
    let pkcs8 = read_key(key)?;
    let block = sign(REVOCATION_DOMAIN, &bytes, &pkcs8)
        .or_else(|e| fail(format!("{}: {e}", key.display())))?;
    let sig = list.with_file_name("revoked.sig");
    write_atomic(&sig, &block)?;
    Ok(format!("signed {}", sig.display()))
}

/// The list's bytes, read as the scan reads them (no symlink, bounded).
fn read_list(list: &Path) -> Res<Vec<u8>> {
    match read_plain_file(list, MAX_LIST_BYTES + 1) {
        Sig::Block(b) if b.len() > MAX_LIST_BYTES => fail(format!(
            "{} is larger than {MAX_LIST_BYTES} bytes",
            list.display()
        )),
        Sig::Block(b) => Ok(b),
        Sig::Absent => fail(format!("{} does not exist", list.display())),
        Sig::Unreadable(why) => fail(format!("{}: {why}", list.display())),
    }
}

fn parse_list(bytes: &[u8]) -> Res<()> {
    let text = std::str::from_utf8(bytes)
        .or_else(|e| fail(format!("revoked list is not valid UTF-8: {e}")))?;
    revocation::parse(text, Source::Data)
        .map(|_| ())
        .or_else(|why| fail(format!("revoked list: {why}")))
}

fn name_of(keys: &[TrustedKey], id: [u8; 8]) -> String {
    let name = keys.iter().find(|k| k.id == id).map_or("", |k| k.name);
    format!("signed by {name} ({})", hex(&id))
}

fn verify_module(dir: &Path, keys: &[TrustedKey]) -> Res<String> {
    let (bytes, m) = load_module(dir)?;
    let block = match read_plain_file(&dir.join("engine.sig"), BLOCK_LEN + 1) {
        Sig::Block(b) => b,
        Sig::Absent => return fail("engine.sig is missing: the module is unsigned"),
        Sig::Unreadable(why) => return fail(format!("engine.sig: {why}")),
    };
    let id = verify(MODULE_DOMAIN, &bytes, &block, keys)
        .or_else(|e| fail(format!("engine.sig: {e}")))?;
    match &m.payload {
        None => return fail("a signed module must declare [payload]"),
        Some(Payload::Folder {
            tree_digest: declared,
        }) => {
            let actual = tree_digest(dir).or_else(|e| fail(format!("folder digest: {e}")))?;
            if &actual != declared {
                return fail(format!(
                    "folder digest {actual} does not match the signed {declared}"
                ));
            }
        }
        Some(Payload::Image { .. }) => {}
    }
    Ok(name_of(keys, id))
}

fn verify_list(list: &Path, keys: &[TrustedKey]) -> Res<String> {
    let bytes = read_list(list)?;
    let sig = list.with_file_name("revoked.sig");
    let block = match read_plain_file(&sig, BLOCK_LEN + 1) {
        Sig::Block(b) => b,
        Sig::Absent => return fail("revoked.sig is missing: the list is unsigned"),
        Sig::Unreadable(why) => return fail(format!("revoked.sig: {why}")),
    };
    let id = verify(REVOCATION_DOMAIN, &bytes, &block, keys)
        .or_else(|e| fail(format!("revoked.sig: {e}")))?;
    parse_list(&bytes)?;
    Ok(name_of(keys, id))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64_round_trips_known_values() {
        assert_eq!(base64_decode(b"aGVsbG8=").unwrap(), b"hello");
        assert_eq!(base64_decode(b"aGVsbA==").unwrap(), b"hell");
        assert_eq!(base64_decode(b"aGVsbG8h").unwrap(), b"hello!");
        assert!(base64_decode(b"aGVsbG8").is_none());
        assert!(base64_decode(b"a=Vs").is_none());
    }

    #[cfg(feature = "test-helpers")]
    #[test]
    fn test_keys_hook_reads_hex_keys() {
        let hex64 = "ab".repeat(32);
        let keys = test_keys(Some(&format!("{hex64}, nothex ,{hex64}")));
        assert_eq!(keys.len(), 2);
        assert_eq!(keys[0].name, "test");
        assert!(test_keys(None).is_empty());
    }

    /// Release builds (no `test-helpers`) ignore `LMW_MODULE_TEST_KEYS` altogether.
    #[cfg(not(feature = "test-helpers"))]
    #[test]
    fn test_keys_hook_is_absent_without_the_feature() {
        assert!(test_keys(Some(&"ab".repeat(32))).is_empty());
    }
}
