//! Folder tree digest: the hash a signed folder-form module names for its whole folder.
//!
//! # Scheme (exact)
//!
//! Walk `dir` recursively without following symlinks. Skip the top-level `engine.toml` and
//! `engine.sig` only (files of those names in subdirectories are hashed). Sort the entries by
//! the bytes of their path relative to `dir`, `/`-separated, with no leading `./`. A directory's
//! own line and its children sort by plain byte order of their full relative paths. One line per
//! entry:
//!
//! - directory: `d <path>\n`
//! - regular file: `f <x|-> <size> <sha256 hex of content> <path>\n`; `x` when any execute bit
//!   is set, `-` otherwise
//! - symlink: `l <target byte length> <target as written> <path>\n`; allowed only when the target is relative and
//!   has no `..` component (absolute targets and any `..` are refused, which also closes
//!   link chains such as `q -> .` with `p -> q/..`)
//!
//! Anything else (FIFO, socket, device), a name that is not UTF-8 and a name containing a
//! newline is an error naming the path. The digest is `sha256:` plus the hex sha256 of the
//! concatenated lines. Files are read streaming through a 64 KiB buffer; a FIFO is detected from
//! its metadata and never opened.
//!
//! # Stat cache
//!
//! [`tree_stamp`] is sha256 over `<path> <size> <mtime ns> <ctime ns> <inode> <mode>` lines of the same
//! walk (with ctime too): metadata only, no file is read. [`DigestCache`] keeps one `(stamp, digest)` per dir
//! path and returns the digest while the stamp is unchanged. Errors are not cached.
//!
//! Known limitation: a change that keeps size, mtime (ns), inode and mode (ctime moves on any
//! write or chmod, so only a clock or ctime reset defeats it) is not seen until the cache is dropped.

use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fs;
use std::io::Read;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};

const BUF: usize = 64 * 1024;

/// A digest failure: the path (relative to the module dir) at fault and why.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DigestError {
    pub path: String,
    pub reason: String,
}

impl std::fmt::Display for DigestError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.path, self.reason)
    }
}

impl std::error::Error for DigestError {}

fn err(path: &str, reason: impl Into<String>) -> DigestError {
    DigestError {
        path: path.to_string(),
        reason: reason.into(),
    }
}

enum Kind {
    Dir,
    File,
    Link(String),
}

struct Entry {
    rel: String,
    kind: Kind,
    meta: fs::Metadata,
}

fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write;
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        let _ = write!(s, "{b:02x}");
    }
    s
}

/// Whether a symlink target is allowed: relative, with no `..` component. Refusing every `..`
/// (not just those that leave the dir lexically) closes chains such as `q -> .` plus
/// `p -> q/..`, where each link looks fine alone but the kernel lands outside the dir.
fn link_target_ok(target: &str) -> Result<(), &'static str> {
    if target.starts_with('/') {
        return Err("symlink target escapes the module dir");
    }
    if target.split('/').any(|c| c == "..") {
        return Err("symlink target must not contain '..'");
    }
    Ok(())
}

fn walk(root: &Path) -> Result<Vec<Entry>, DigestError> {
    let mut out = Vec::new();
    walk_into(root, "", &mut out)?;
    out.sort_by(|a, b| a.rel.as_bytes().cmp(b.rel.as_bytes()));
    Ok(out)
}

fn walk_into(dir: &Path, rel_dir: &str, out: &mut Vec<Entry>) -> Result<(), DigestError> {
    let shown = if rel_dir.is_empty() { "." } else { rel_dir };
    let rd = fs::read_dir(dir).map_err(|e| err(shown, e.to_string()))?;
    for ent in rd {
        let ent = ent.map_err(|e| err(shown, e.to_string()))?;
        let os = ent.file_name();
        let name = match os.to_str() {
            Some(n) => n,
            None => {
                let lossy = String::from_utf8_lossy(os.as_bytes());
                let p = if rel_dir.is_empty() {
                    lossy.into_owned()
                } else {
                    format!("{rel_dir}/{lossy}")
                };
                return Err(err(&p, "name is not UTF-8"));
            }
        };
        let rel = if rel_dir.is_empty() {
            name.to_string()
        } else {
            format!("{rel_dir}/{name}")
        };
        if name.contains('\n') {
            return Err(err(&rel.replace('\n', "\\n"), "name contains a newline"));
        }
        if rel_dir.is_empty() && (name == "engine.toml" || name == "engine.sig") {
            continue;
        }
        let path = ent.path();
        let meta = fs::symlink_metadata(&path).map_err(|e| err(&rel, e.to_string()))?;
        let ft = meta.file_type();
        if ft.is_symlink() {
            let target = fs::read_link(&path).map_err(|e| err(&rel, e.to_string()))?;
            let target = target
                .to_str()
                .ok_or_else(|| err(&rel, "symlink target is not UTF-8"))?
                .to_string();
            if target.contains('\n') {
                return Err(err(&rel, "symlink target contains a newline"));
            }
            if let Err(why) = link_target_ok(&target) {
                return Err(err(&rel, why));
            }
            out.push(Entry {
                rel,
                kind: Kind::Link(target),
                meta,
            });
        } else if ft.is_dir() {
            out.push(Entry {
                rel: rel.clone(),
                kind: Kind::Dir,
                meta,
            });
            walk_into(&path, &rel, out)?;
        } else if ft.is_file() {
            out.push(Entry {
                rel,
                kind: Kind::File,
                meta,
            });
        } else {
            return Err(err(&rel, "not a regular file, directory or symlink"));
        }
    }
    Ok(())
}

/// Opens a regular file without following a symlink and without blocking on a FIFO, then checks
/// the handle (fstat) is a regular file with the dev and inode the walk saw.
fn open_checked(
    path: &Path,
    rel: &str,
    walked: &fs::Metadata,
) -> Result<(fs::File, fs::Metadata), DigestError> {
    let f = fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(path)
        .map_err(|e| err(rel, e.to_string()))?;
    let m = f.metadata().map_err(|e| err(rel, e.to_string()))?;
    if !m.file_type().is_file() || m.dev() != walked.dev() || m.ino() != walked.ino() {
        return Err(err(rel, "file changed while hashing"));
    }
    Ok((f, m))
}

fn hash_file(
    path: &Path,
    rel: &str,
    walked: &fs::Metadata,
    buf: &mut [u8],
) -> Result<(String, u64, bool), DigestError> {
    let (mut f, m) = open_checked(path, rel, walked)?;
    let mut h = Sha256::new();
    let mut n_total = 0u64;
    loop {
        let n = f.read(buf).map_err(|e| err(rel, e.to_string()))?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
        n_total += n as u64;
    }
    Ok((hex(&h.finalize()), n_total, m.mode() & 0o111 != 0))
}

/// The tree digest of `dir`: `sha256:<hex>`. See the module doc for the scheme.
pub fn tree_digest(dir: &Path) -> Result<String, DigestError> {
    let mut h = Sha256::new();
    let mut buf = vec![0u8; BUF];
    for e in walk(dir)? {
        let line = match &e.kind {
            Kind::Dir => format!("d {}\n", e.rel),
            Kind::Link(t) => format!("l {} {t} {}\n", t.len(), e.rel),
            Kind::File => {
                let (sum, size, exec) = hash_file(&dir.join(&e.rel), &e.rel, &e.meta, &mut buf)?;
                let x = if exec { 'x' } else { '-' };
                format!("f {x} {size} {sum} {}\n", e.rel)
            }
        };
        h.update(line.as_bytes());
    }
    Ok(format!("sha256:{}", hex(&h.finalize())))
}

/// A cheap fingerprint of the tree: sha256 over `<path> <size> <mtime ns> <ctime ns> <inode> <mode>`
/// lines of the same walk. Metadata only; no file is opened.
pub fn tree_stamp(dir: &Path) -> Result<String, DigestError> {
    let mut h = Sha256::new();
    for e in walk(dir)? {
        let m = &e.meta;
        let mtime_ns = i128::from(m.mtime()) * 1_000_000_000 + i128::from(m.mtime_nsec());
        let ctime_ns = i128::from(m.ctime()) * 1_000_000_000 + i128::from(m.ctime_nsec());
        let line = format!(
            "{} {} {} {} {} {}\n",
            e.rel,
            m.size(),
            mtime_ns,
            ctime_ns,
            m.ino(),
            m.mode()
        );
        h.update(line.as_bytes());
    }
    Ok(hex(&h.finalize()))
}

/// Remembers the digest of each dir path with the stamp it was computed under.
#[derive(Debug, Default)]
pub struct DigestCache {
    entries: HashMap<PathBuf, (String, String)>,
    /// Full digests computed (not served from the cache); lets tests prove reuse.
    #[cfg(test)]
    computed: usize,
}

impl DigestCache {
    /// Full digests computed so far (not served from the cache).
    #[cfg(test)]
    pub(crate) fn computed(&self) -> usize {
        self.computed
    }

    /// The digest of `dir`, from the cache while [`tree_stamp`] is unchanged. Errors are not
    /// cached.
    pub fn digest(&mut self, dir: &Path) -> Result<String, DigestError> {
        let stamp = tree_stamp(dir)?;
        if let Some((s, d)) = self.entries.get(dir) {
            if *s == stamp {
                return Ok(d.clone());
            }
        }
        let digest = tree_digest(dir)?;
        #[cfg(test)]
        {
            self.computed += 1;
        }
        self.entries
            .insert(dir.to_path_buf(), (stamp, digest.clone()));
        Ok(digest)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::{Digest, Sha256};
    use std::fs;
    use std::os::unix::fs::{symlink, PermissionsExt};

    fn put(dir: &Path, rel: &str, bytes: &[u8], mode: u32) {
        let p = dir.join(rel);
        fs::create_dir_all(p.parent().unwrap()).unwrap();
        fs::write(&p, bytes).unwrap();
        fs::set_permissions(&p, fs::Permissions::from_mode(mode)).unwrap();
    }

    fn sample() -> tempfile::TempDir {
        let d = tempfile::tempdir().unwrap();
        put(d.path(), "bin/run", b"hi\n", 0o755);
        put(d.path(), "README", b"", 0o644);
        d
    }

    fn hex(b: &[u8]) -> String {
        b.iter().map(|x| format!("{x:02x}")).collect()
    }

    #[test]
    fn digest_is_stable_and_order_independent() {
        let a = tempfile::tempdir().unwrap();
        put(a.path(), "a/1", b"1", 0o644);
        put(a.path(), "a-b", b"2", 0o644);
        put(a.path(), "z", b"3", 0o644);
        let b = tempfile::tempdir().unwrap();
        put(b.path(), "z", b"3", 0o644);
        put(b.path(), "a-b", b"2", 0o644);
        put(b.path(), "a/1", b"1", 0o644);
        let d = tree_digest(a.path()).unwrap();
        assert!(d.starts_with("sha256:") && d.len() == 7 + 64);
        assert_eq!(d, tree_digest(a.path()).unwrap());
        assert_eq!(d, tree_digest(b.path()).unwrap());
    }

    #[test]
    fn digest_ignores_engine_toml_and_sig() {
        let d = sample();
        let before = tree_digest(d.path()).unwrap();
        put(d.path(), "engine.toml", b"x", 0o644);
        put(d.path(), "engine.sig", b"y", 0o644);
        assert_eq!(before, tree_digest(d.path()).unwrap());
        // Only the top level is skipped.
        put(d.path(), "bin/engine.toml", b"x", 0o644);
        assert_ne!(before, tree_digest(d.path()).unwrap());
    }

    #[test]
    fn digest_changes_on_content() {
        let d = sample();
        let before = tree_digest(d.path()).unwrap();
        put(d.path(), "bin/run", b"ho\n", 0o755);
        assert_ne!(before, tree_digest(d.path()).unwrap());
    }

    #[test]
    fn digest_changes_on_exec_bit() {
        let d = sample();
        let before = tree_digest(d.path()).unwrap();
        fs::set_permissions(d.path().join("README"), fs::Permissions::from_mode(0o744)).unwrap();
        assert_ne!(before, tree_digest(d.path()).unwrap());
    }

    #[test]
    fn digest_changes_on_rename() {
        let d = sample();
        let before = tree_digest(d.path()).unwrap();
        fs::rename(d.path().join("README"), d.path().join("README2")).unwrap();
        assert_ne!(before, tree_digest(d.path()).unwrap());
    }

    #[test]
    fn digest_covers_empty_dir() {
        let d = sample();
        let before = tree_digest(d.path()).unwrap();
        fs::create_dir(d.path().join("empty")).unwrap();
        assert_ne!(before, tree_digest(d.path()).unwrap());
    }

    #[test]
    fn symlink_inside_allowed() {
        let d = sample();
        let before = tree_digest(d.path()).unwrap();
        symlink("run", d.path().join("bin/alias")).unwrap();
        symlink(".", d.path().join("bin/self")).unwrap();
        let after = tree_digest(d.path()).unwrap();
        assert_ne!(before, after);
        // The target as written is part of the digest.
        fs::remove_file(d.path().join("bin/alias")).unwrap();
        symlink("./run", d.path().join("bin/alias")).unwrap();
        assert_ne!(after, tree_digest(d.path()).unwrap());
    }

    #[test]
    fn symlink_escaping_refused() {
        let d = sample();
        symlink("/etc/passwd", d.path().join("l")).unwrap();
        let e = tree_digest(d.path()).unwrap_err();
        assert_eq!(e.path, "l");
        assert!(e
            .to_string()
            .contains("symlink target escapes the module dir"));
    }

    #[test]
    fn symlink_with_dotdot_refused() {
        for (link, target) in [
            ("l", "../x"),
            ("sub/l", "../x"),
            ("sub/m", "../README"),
            ("n", "a/../b"),
        ] {
            let d = sample();
            fs::create_dir_all(d.path().join("sub")).unwrap();
            symlink(target, d.path().join(link)).unwrap();
            let e = tree_digest(d.path()).unwrap_err();
            assert_eq!(e.path, link);
            assert_eq!(e.reason, "symlink target must not contain '..'");
        }
    }

    #[test]
    fn symlink_chain_escape_refused() {
        let d = sample();
        symlink(".", d.path().join("q")).unwrap();
        symlink("q/..", d.path().join("p")).unwrap();
        let e = tree_digest(d.path()).unwrap_err();
        assert_eq!(e.path, "p");
    }

    #[test]
    fn link_line_is_unambiguous() {
        let a = tempfile::tempdir().unwrap();
        symlink("b c", a.path().join("a")).unwrap();
        let b = tempfile::tempdir().unwrap();
        symlink("b", b.path().join("c a")).unwrap();
        assert_ne!(
            tree_digest(a.path()).unwrap(),
            tree_digest(b.path()).unwrap()
        );
    }

    #[test]
    fn open_checked_refuses_fifo_and_symlink() {
        let d = sample();
        let walked = fs::symlink_metadata(d.path().join("README")).unwrap();
        let fifo = d.path().join("pipe");
        let c = std::ffi::CString::new(fifo.to_str().unwrap()).unwrap();
        assert_eq!(unsafe { libc::mkfifo(c.as_ptr(), 0o644) }, 0);
        let (tx, rx) = std::sync::mpsc::channel();
        let p = fifo.clone();
        std::thread::spawn(move || {
            let _ = tx.send(open_checked(&p, "pipe", &walked).map(|_| ()));
        });
        let e = rx
            .recv_timeout(std::time::Duration::from_secs(10))
            .expect("open_checked blocked on a FIFO")
            .unwrap_err();
        assert_eq!(e.reason, "file changed while hashing");
        symlink("README", d.path().join("ln")).unwrap();
        let walked = fs::symlink_metadata(d.path().join("README")).unwrap();
        assert!(open_checked(&d.path().join("ln"), "ln", &walked).is_err());
    }

    #[test]
    fn fifo_refused() {
        let d = sample();
        let p = std::ffi::CString::new(d.path().join("pipe").to_str().unwrap()).unwrap();
        assert_eq!(unsafe { libc::mkfifo(p.as_ptr(), 0o644) }, 0);
        let path = d.path().to_path_buf();
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let _ = tx.send(tree_digest(&path));
        });
        let r = rx
            .recv_timeout(std::time::Duration::from_secs(10))
            .expect("tree_digest hung on a FIFO");
        let e = r.unwrap_err();
        assert_eq!(e.path, "pipe");
        assert!(e
            .to_string()
            .contains("not a regular file, directory or symlink"));
    }

    #[test]
    fn newline_in_name_refused() {
        let d = sample();
        put(d.path(), "a\nb", b"", 0o644);
        let e = tree_digest(d.path()).unwrap_err();
        assert!(e.reason.contains("name contains a newline"));
    }

    #[test]
    fn cache_reused_when_unchanged() {
        let d = sample();
        let mut c = DigestCache::default();
        let a = c.digest(d.path()).unwrap();
        assert_eq!(c.computed, 1);
        let b = c.digest(d.path()).unwrap();
        assert_eq!(c.computed, 1, "unchanged dir must not be re-hashed");
        assert_eq!(a, b);
    }

    #[test]
    fn cache_invalidated_on_change() {
        let d = sample();
        let mut c = DigestCache::default();
        let a = c.digest(d.path()).unwrap();
        let mut f = fs::OpenOptions::new()
            .append(true)
            .open(d.path().join("bin/run"))
            .unwrap();
        std::io::Write::write_all(&mut f, b"x").unwrap();
        drop(f);
        let b = c.digest(d.path()).unwrap();
        assert_eq!(c.computed, 2);
        assert_ne!(a, b);
    }

    #[test]
    fn cache_does_not_keep_errors() {
        let d = sample();
        symlink("/etc/passwd", d.path().join("l")).unwrap();
        let mut c = DigestCache::default();
        assert!(c.digest(d.path()).is_err());
        assert!(c.digest(d.path()).is_err());
        fs::remove_file(d.path().join("l")).unwrap();
        assert!(c.digest(d.path()).is_ok());
    }

    const FIXED: &str = "sha256:03c6a644fff4b977b1effb3f4a374bc98626edde6f121912f3423ca8942926a6";

    #[test]
    fn fixed_vector() {
        let d = sample();
        assert_eq!(tree_digest(d.path()).unwrap(), FIXED);
    }

    #[test]
    fn fixed_vector_line_format() {
        let d = sample();
        let hi = hex(&Sha256::digest(b"hi\n"));
        let empty = hex(&Sha256::digest(b""));
        let lines = format!("f - 0 {empty} README\nd bin\nf x 3 {hi} bin/run\n");
        let want = format!("sha256:{}", hex(&Sha256::digest(lines.as_bytes())));
        assert_eq!(tree_digest(d.path()).unwrap(), want);
    }
}
