//! The signed revocation list: names module versions lmw must refuse to list or load.
//!
//! # Format (`revoked.toml`)
//!
//! ```toml
//! format_version = 1
//! serial = 1
//! issued = "2026-12-09"
//! [[revoked]]
//! id = "strata"
//! version = "0.1.0"
//! reason = "crashes under load"
//! ```
//!
//! Unknown keys are refused. `serial` is a positive integer; `issued` is a real calendar date;
//! `id` and `version` are validated by the manifest's own functions (build metadata in
//! `version` is refused, as it is not part of a module's identity, and so is any character a
//! manifest version cannot have); `reason` is non-empty text. A version is named in full: there are no ranges.
//!
//! # Sources
//!
//! - The bundled root's `revoked.toml`, trusted like the bundled modules (no signature).
//! - The data root's `revoked.toml` with `revoked.sig`: a 72-byte signature block over
//!   `REVOCATION_DOMAIN || revoked.toml bytes` from a trusted key. One that is unsigned, badly
//!   signed, signed by an unknown key or unparsable is ignored (it never loosens anything) and
//!   reported as an invalid entry whose `dir` is the data root.
//!
//! The list with the highest `serial` is the one in force (its serial and source are reported);
//! on a tie the bundled one. The bundled list is a content floor: when a data list wins, the
//! bundled entries still apply on top of it, so a data list cannot un-revoke what the image
//! revokes. Data lists replace each other, so each must repeat every earlier entry. A bundled
//! list that does not parse is the image's own fault: it is reported the same way and that
//! source counts as having no list. With no list at all the serial is 0 and nothing is revoked.

use std::collections::BTreeMap;
use std::path::Path;

use semver::Version;
use serde::Deserialize;

use super::manifest::{parse_version, valid_id};
use super::registry::{read_plain_file, Invalid, InvalidCode, Key, ModuleRoots, Sig, Source};
use super::signing::{verify, SigError, TrustedKey, REVOCATION_DOMAIN};

/// The list file's name in either root.
const LIST: &str = "revoked.toml";
/// The signature file's name beside a data-root list.
const SIG: &str = "revoked.sig";
/// A list larger than this is refused unread.
pub const MAX_LIST_BYTES: usize = 1 << 20;

/// The revocation list in force.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Revocations {
    pub serial: u64,
    pub source: Source,
    /// Revoked (id, version) with the reason.
    entries: BTreeMap<Key, String>,
}

impl Default for Revocations {
    /// No list: serial 0, bundled, nothing revoked.
    fn default() -> Self {
        Revocations {
            serial: 0,
            source: Source::Bundled,
            entries: BTreeMap::new(),
        }
    }
}

impl Revocations {
    /// The reason `id` at `version` is revoked (build metadata ignored), or `None`.
    pub fn is_revoked(&self, id: &str, version: &Version) -> Option<&str> {
        let mut v = version.clone();
        v.build = semver::BuildMetadata::EMPTY;
        self.entries.get(&(id.to_string(), v)).map(String::as_str)
    }

    /// How many versions the list revokes.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Raw {
    format_version: i64,
    serial: i64,
    issued: String,
    #[serde(default)]
    revoked: Vec<RawEntry>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawEntry {
    id: String,
    version: String,
    reason: String,
}

/// Parses a list's text. `source` is only recorded.
pub fn parse(text: &str, source: Source) -> Result<Revocations, String> {
    let raw: Raw = toml::from_str(text).map_err(|e| e.to_string())?;
    if raw.format_version != 1 {
        return Err(format!(
            "format_version {} is not supported (expected 1)",
            raw.format_version
        ));
    }
    if raw.serial < 1 {
        return Err("serial must be a positive integer".into());
    }
    if !is_date(&raw.issued) {
        return Err(format!("issued '{}' is not a YYYY-MM-DD date", raw.issued));
    }
    let mut entries = BTreeMap::new();
    for (i, e) in raw.revoked.into_iter().enumerate() {
        if !valid_id(&e.id) {
            return Err(format!(
                "revoked[{i}].id '{}' is not a valid module id",
                e.id.escape_debug()
            ));
        }
        let version =
            parse_version(&e.version).map_err(|why| format!("revoked[{i}].version {why}"))?;
        if e.reason.trim().is_empty() {
            return Err(format!("revoked[{i}].reason must not be empty"));
        }
        if entries.insert((e.id.clone(), version), e.reason).is_some() {
            return Err(format!(
                "revoked[{i}]: '{}' {} is listed twice",
                e.id, e.version
            ));
        }
    }
    Ok(Revocations {
        serial: raw.serial as u64,
        source,
        entries,
    })
}

/// A real calendar date written `YYYY-MM-DD` (month 1 to 12, the day within that month,
/// 29 February only in a leap year).
fn is_date(s: &str) -> bool {
    let b = s.as_bytes();
    let shaped = b.len() == 10
        && b.iter().enumerate().all(|(i, c)| {
            if i == 4 || i == 7 {
                *c == b'-'
            } else {
                c.is_ascii_digit()
            }
        });
    if !shaped {
        return false;
    }
    let num = |r: std::ops::Range<usize>| s[r].parse::<u32>().unwrap_or(0);
    let (year, month, day) = (num(0..4), num(5..7), num(8..10));
    let leap = (year % 4 == 0 && year % 100 != 0) || year % 400 == 0;
    let days = match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 if leap => 29,
        2 => 28,
        _ => return false,
    };
    (1..=days).contains(&day)
}

/// The list in force for these roots and keys.
pub fn load(roots: &ModuleRoots, keys: &[TrustedKey]) -> Revocations {
    load_with_issues(roots, keys).0
}

/// [`load`], plus an [`Invalid`] entry for each list that was refused and why.
pub fn load_with_issues(roots: &ModuleRoots, keys: &[TrustedKey]) -> (Revocations, Vec<Invalid>) {
    let mut issues = Vec::new();
    let bundled = load_bundled(&roots.bundled, &mut issues);
    let data = load_data(&roots.data, keys, &mut issues);
    let chosen = match (bundled, data) {
        // The image's list is a content floor: a newer data list keeps its serial and source,
        // but every bundled entry still applies, so a data list can never un-revoke one.
        (Some(b), Some(mut d)) if d.serial > b.serial => {
            for (k, why) in b.entries {
                d.entries.entry(k).or_insert(why);
            }
            d
        }
        (Some(b), _) => b,
        (None, Some(d)) => d,
        (None, None) => Revocations::default(),
    };
    (chosen, issues)
}

fn refuse(root: &Path, code: InvalidCode, reason: String, issues: &mut Vec<Invalid>) {
    issues.push(Invalid {
        dir: root.to_path_buf(),
        id: None,
        version: None,
        code,
        reason,
    });
}

/// The list's text, or `None` when there is no list. A refusal goes to `issues`.
fn read_list(root: &Path, issues: &mut Vec<Invalid>) -> Option<Vec<u8>> {
    // A root that is missing or not a directory is the module scan's to report.
    if !root.is_dir() {
        return None;
    }
    match read_plain_file(&root.join(LIST), MAX_LIST_BYTES + 1) {
        Sig::Absent => None,
        Sig::Unreadable(why) => {
            refuse(
                root,
                InvalidCode::ParseError,
                format!("{LIST}: {why}"),
                issues,
            );
            None
        }
        Sig::Block(b) if b.len() > MAX_LIST_BYTES => {
            refuse(
                root,
                InvalidCode::ParseError,
                format!("{LIST} is larger than {MAX_LIST_BYTES} bytes"),
                issues,
            );
            None
        }
        Sig::Block(b) => Some(b),
    }
}

fn parse_bytes(bytes: &[u8], source: Source) -> Result<Revocations, String> {
    let text = std::str::from_utf8(bytes).map_err(|e| format!("not valid UTF-8: {e}"))?;
    parse(text, source)
}

fn load_bundled(root: &Path, issues: &mut Vec<Invalid>) -> Option<Revocations> {
    let bytes = read_list(root, issues)?;
    match parse_bytes(&bytes, Source::Bundled) {
        Ok(r) => Some(r),
        Err(why) => {
            refuse(
                root,
                InvalidCode::ParseError,
                format!("{LIST}: {why}"),
                issues,
            );
            None
        }
    }
}

fn load_data(root: &Path, keys: &[TrustedKey], issues: &mut Vec<Invalid>) -> Option<Revocations> {
    let bytes = read_list(root, issues)?;
    // Signature first: an unsigned list is never parsed into effect.
    let block = match read_plain_file(&root.join(SIG), crate::modules::signing::BLOCK_LEN + 1) {
        Sig::Block(b) => b,
        Sig::Absent => {
            refuse(
                root,
                InvalidCode::BadSignature,
                format!("{LIST} is unsigned: {SIG} is missing"),
                issues,
            );
            return None;
        }
        Sig::Unreadable(why) => {
            refuse(
                root,
                InvalidCode::BadSignature,
                format!("{SIG}: {why}"),
                issues,
            );
            return None;
        }
    };
    if let Err(e) = verify(REVOCATION_DOMAIN, &bytes, &block, keys) {
        let (code, reason) = match e {
            SigError::UnknownKey(_) => (InvalidCode::UnknownKey, format!("{SIG}: {e}")),
            SigError::Malformed | SigError::Invalid(_) => {
                (InvalidCode::BadSignature, format!("{SIG}: {e}"))
            }
        };
        refuse(root, code, reason, issues);
        return None;
    }
    match parse_bytes(&bytes, Source::Data) {
        Ok(r) => Some(r),
        Err(why) => {
            refuse(
                root,
                InvalidCode::ParseError,
                format!("{LIST}: {why}"),
                issues,
            );
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::modules::signing::{key_id, sign};
    use aws_lc_rs::rand::SystemRandom;
    use aws_lc_rs::signature::{Ed25519KeyPair, KeyPair};
    use std::fs;

    fn new_key() -> (Vec<u8>, TrustedKey) {
        let pkcs8 = Ed25519KeyPair::generate_pkcs8(&SystemRandom::new()).unwrap();
        let pair = Ed25519KeyPair::from_pkcs8(pkcs8.as_ref()).unwrap();
        let public: [u8; 32] = pair.public_key().as_ref().try_into().unwrap();
        let key = TrustedKey {
            id: key_id(&public),
            public,
            name: "test",
        };
        (pkcs8.as_ref().to_vec(), key)
    }

    fn list(serial: u64, entries: &[(&str, &str, &str)]) -> String {
        let mut s = format!("format_version = 1\nserial = {serial}\nissued = \"2026-12-09\"\n");
        for (id, v, why) in entries {
            s += &format!("[[revoked]]\nid = \"{id}\"\nversion = \"{v}\"\nreason = \"{why}\"\n");
        }
        s
    }

    struct Dirs {
        _t: tempfile::TempDir,
        roots: ModuleRoots,
    }

    fn dirs() -> Dirs {
        let t = tempfile::tempdir().unwrap();
        let roots = ModuleRoots {
            bundled: t.path().join("bundled"),
            data: t.path().join("data"),
            allow_unsigned: false,
        };
        fs::create_dir_all(&roots.bundled).unwrap();
        fs::create_dir_all(&roots.data).unwrap();
        Dirs { _t: t, roots }
    }

    fn put_signed(root: &Path, text: &str, pkcs8: &[u8]) {
        fs::write(root.join(LIST), text).unwrap();
        let block = sign(REVOCATION_DOMAIN, text.as_bytes(), pkcs8).unwrap();
        fs::write(root.join(SIG), block).unwrap();
    }

    fn v(s: &str) -> Version {
        Version::parse(s).unwrap()
    }

    #[test]
    fn no_list_is_serial_zero_bundled() {
        let d = dirs();
        let (r, issues) = load_with_issues(&d.roots, &[]);
        assert_eq!((r.serial, r.source, r.len()), (0, Source::Bundled, 0));
        assert!(issues.is_empty());
    }

    #[test]
    fn bundled_list_applies() {
        let d = dirs();
        fs::write(
            d.roots.bundled.join(LIST),
            list(3, &[("strata", "0.1.0", "crashes under load")]),
        )
        .unwrap();
        let (r, issues) = load_with_issues(&d.roots, &[]);
        assert!(issues.is_empty(), "{issues:?}");
        assert_eq!((r.serial, r.source), (3, Source::Bundled));
        assert_eq!(
            r.is_revoked("strata", &v("0.1.0")),
            Some("crashes under load")
        );
        assert_eq!(
            r.is_revoked("strata", &v("0.1.0+build5")),
            Some("crashes under load")
        );
        assert_eq!(r.is_revoked("strata", &v("0.1.1")), None);
        assert_eq!(r.is_revoked("other", &v("0.1.0")), None);
    }

    #[test]
    fn signed_data_list_with_higher_serial_wins() {
        let d = dirs();
        let (pkcs8, key) = new_key();
        fs::write(d.roots.bundled.join(LIST), list(1, &[])).unwrap();
        put_signed(
            &d.roots.data,
            &list(2, &[("strata", "0.1.0", "bad")]),
            &pkcs8,
        );
        let (r, issues) = load_with_issues(&d.roots, &[key]);
        assert!(issues.is_empty(), "{issues:?}");
        assert_eq!((r.serial, r.source), (2, Source::Data));
        assert_eq!(r.is_revoked("strata", &v("0.1.0")), Some("bad"));
    }

    #[test]
    fn bundled_entries_stay_revoked_under_a_newer_data_list() {
        let d = dirs();
        let (pkcs8, key) = new_key();
        fs::write(
            d.roots.bundled.join(LIST),
            list(1, &[("a-b", "1.0.0", "image says no")]),
        )
        .unwrap();
        // The data list wins on serial but leaves the bundled entry out.
        put_signed(
            &d.roots.data,
            &list(7, &[("c-d", "2.0.0", "data says no")]),
            &pkcs8,
        );
        let (r, issues) = load_with_issues(&d.roots, &[key]);
        assert!(issues.is_empty(), "{issues:?}");
        assert_eq!((r.serial, r.source), (7, Source::Data));
        assert_eq!(r.is_revoked("a-b", &v("1.0.0")), Some("image says no"));
        assert_eq!(r.is_revoked("c-d", &v("2.0.0")), Some("data says no"));
        assert_eq!(r.len(), 2);
    }

    #[test]
    fn older_serial_does_not_win() {
        let d = dirs();
        let (pkcs8, key) = new_key();
        fs::write(
            d.roots.bundled.join(LIST),
            list(5, &[("a-b", "1.0.0", "x")]),
        )
        .unwrap();
        put_signed(&d.roots.data, &list(4, &[("c-d", "1.0.0", "y")]), &pkcs8);
        let r = load(&d.roots, &[key]);
        assert_eq!((r.serial, r.source), (5, Source::Bundled));
        assert!(r.is_revoked("c-d", &v("1.0.0")).is_none());
        // A tie goes to the bundled list.
        put_signed(&d.roots.data, &list(5, &[("c-d", "1.0.0", "y")]), &pkcs8);
        let r = load(&d.roots, &[key]);
        assert_eq!(r.source, Source::Bundled);
        assert!(r.is_revoked("c-d", &v("1.0.0")).is_none());
    }

    #[test]
    fn unsigned_data_list_ignored() {
        let d = dirs();
        let (pkcs8, key) = new_key();
        fs::write(d.roots.data.join(LIST), list(9, &[("a-b", "1.0.0", "x")])).unwrap();
        let (r, issues) = load_with_issues(&d.roots, &[key]);
        assert_eq!((r.serial, r.len()), (0, 0));
        assert_eq!(issues.len(), 1);
        assert_eq!(issues[0].code, InvalidCode::BadSignature);
        assert_eq!(issues[0].dir, d.roots.data);
        assert_eq!(issues[0].id, None);

        // Signed over other bytes: bad signature.
        put_signed(&d.roots.data, &list(9, &[]), &pkcs8);
        fs::write(d.roots.data.join(LIST), list(9, &[("a-b", "1.0.0", "x")])).unwrap();
        let (r, issues) = load_with_issues(&d.roots, &[key]);
        assert_eq!(r.serial, 0);
        assert_eq!(issues[0].code, InvalidCode::BadSignature);

        // A module-domain signature is not a revocation signature.
        let text = list(9, &[]);
        fs::write(d.roots.data.join(LIST), &text).unwrap();
        let block = sign(
            crate::modules::signing::MODULE_DOMAIN,
            text.as_bytes(),
            &pkcs8,
        )
        .unwrap();
        fs::write(d.roots.data.join(SIG), block).unwrap();
        let (r, issues) = load_with_issues(&d.roots, &[key]);
        assert_eq!(r.serial, 0);
        assert_eq!(issues[0].code, InvalidCode::BadSignature);
    }

    #[test]
    fn unknown_key_and_unparsable_data_lists_ignored() {
        let d = dirs();
        let (pkcs8, key) = new_key();
        let (_, other) = new_key();
        put_signed(&d.roots.data, &list(2, &[]), &pkcs8);
        let (r, issues) = load_with_issues(&d.roots, &[other]);
        assert_eq!(r.serial, 0);
        assert_eq!(issues[0].code, InvalidCode::UnknownKey);

        put_signed(&d.roots.data, "serial = 0\n", &pkcs8);
        let (r, issues) = load_with_issues(&d.roots, &[key]);
        assert_eq!(r.serial, 0);
        assert_eq!(issues[0].code, InvalidCode::ParseError);
        assert_eq!(issues[0].dir, d.roots.data);
    }

    #[test]
    fn bad_bundled_list_refused_loudly() {
        let d = dirs();
        let (pkcs8, key) = new_key();
        fs::write(d.roots.bundled.join(LIST), "not toml [").unwrap();
        put_signed(&d.roots.data, &list(1, &[]), &pkcs8);
        let (r, issues) = load_with_issues(&d.roots, &[key]);
        assert_eq!((r.serial, r.source), (1, Source::Data));
        assert_eq!(issues.len(), 1);
        assert_eq!(issues[0].code, InvalidCode::ParseError);
        assert_eq!(issues[0].dir, d.roots.bundled);
    }

    #[test]
    fn oversized_and_symlinked_lists_refused() {
        let d = dirs();
        fs::write(d.roots.bundled.join(LIST), vec![b'#'; MAX_LIST_BYTES + 1]).unwrap();
        let (r, issues) = load_with_issues(&d.roots, &[]);
        assert_eq!(r.serial, 0);
        assert_eq!(issues[0].code, InvalidCode::ParseError);
        assert!(issues[0].reason.contains("larger"), "{}", issues[0].reason);

        fs::remove_file(d.roots.bundled.join(LIST)).unwrap();
        fs::write(d.roots.bundled.join("real.toml"), list(1, &[])).unwrap();
        std::os::unix::fs::symlink(
            d.roots.bundled.join("real.toml"),
            d.roots.bundled.join(LIST),
        )
        .unwrap();
        let (r, issues) = load_with_issues(&d.roots, &[]);
        assert_eq!(r.serial, 0);
        assert_eq!(issues[0].code, InvalidCode::ParseError);
    }

    #[test]
    fn real_dates_and_lowercase_prereleases_parse() {
        for date in [
            "2028-02-29",
            "2000-02-29",
            "2026-01-31",
            "2026-12-31",
            "2026-06-30",
        ] {
            let text = list(1, &[]).replace("2026-12-09", date);
            assert!(parse(&text, Source::Bundled).is_ok(), "{date}");
        }
        let r = parse(&list(1, &[("strata", "0.2.0-rc.1", "r")]), Source::Bundled).unwrap();
        assert_eq!(r.is_revoked("strata", &v("0.2.0-rc.1")), Some("r"));
    }

    #[test]
    fn parse_refusals() {
        let ok = list(1, &[("strata", "0.1.0", "r")]);
        assert!(parse(&ok, Source::Bundled).is_ok());
        for (bad, why) in [
            (
                ok.replace("format_version = 1", "format_version = 2"),
                "format_version",
            ),
            (ok.replace("serial = 1", "serial = 0"), "serial"),
            (ok.replace("serial = 1", "serial = -1"), "serial"),
            (ok.replace("2026-12-09", "yesterday"), "issued"),
            (ok.replace("2026-12-09", "2026-13-01"), "issued"),
            (ok.replace("2026-12-09", "2026-00-10"), "issued"),
            (ok.replace("2026-12-09", "2026-04-31"), "issued"),
            (ok.replace("2026-12-09", "2026-12-00"), "issued"),
            (ok.replace("2026-12-09", "2026-02-29"), "issued"),
            (ok.replace("2026-12-09", "1900-02-29"), "issued"),
            (ok.replace("0.1.0", "0.1.0-RC1"), "lowercase"),
            (ok.replace("\"strata\"", "\"Strata\""), "id"),
            (ok.replace("0.1.0", "0.1"), "version"),
            (ok.replace("0.1.0", "0.1.0+b1"), "build metadata"),
            (ok.replace("\"r\"", "\"\""), "reason"),
            (format!("{ok}extra = 1\n"), "extra"),
            (
                format!("{ok}[[revoked]]\nid = \"strata\"\nversion = \"0.1.0\"\nreason = \"s\"\n"),
                "twice",
            ),
            (
                ok.replace("reason = \"r\"", "reason = \"r\"\nwhy = 1"),
                "why",
            ),
        ] {
            let e = parse(&bad, Source::Bundled).unwrap_err();
            assert!(e.contains(why), "{e} should mention {why}");
        }
    }
}
