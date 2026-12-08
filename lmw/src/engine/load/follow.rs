//! The engine log follower: a port of `app/runtime/load_progress/follow.py`.
//!
//! The engine log (`{logs_dir}/{model_id}.log`) is opened append-only and reused by every
//! load attempt, so it holds the output of many runs. [`LogFollower`] returns only the text
//! written after it was built:
//!
//! - it starts at the file's size at construction (the first [`LogFollower::read_new`]
//!   returns `""` unless the file grew),
//! - it decodes UTF-8 with replacement, keeping `\r`, through one incremental decoder
//!   ([`Utf8Decoder`]) so a character split across two reads comes out whole,
//! - it returns `""` while the file is missing (the caller keeps polling),
//! - it reopens at offset 0, with a fresh decoder, when the inode changes (rotation) or the
//!   size drops below its offset (truncation),
//! - it reads at most [`READ_CAP`] bytes per call and leaves the rest for the next call.
//!
//! Quirks kept from the Python (pinned by `tests/fixtures/load_progress/expected/follow`):
//! a truncation followed by growth past the old offset before the next read is not seen;
//! after [`LogFollower::close`] or a deleted file, the next open seeks to the
//! construction-time start offset, not to 0; the decoder never flushes, so an incomplete
//! sequence at the end of the file stays held until more bytes come or the file reopens.

use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};

/// One read is capped at 4 MiB so a chatty burst cannot balloon memory; the rest stays in
/// the file for the next call (Python `_READ_CAP`).
pub const READ_CAP: u64 = 4 * 1024 * 1024;

/// CPython's `codecs.getincrementaldecoder("utf-8")(errors="replace")`, decoding with
/// `final=False`: each invalid sequence becomes U+FFFD per maximal subpart (the same rule
/// as `String::from_utf8_lossy`), and an incomplete but so far valid sequence at the end of
/// the input is held and prepended to the next input.
#[derive(Debug, Default)]
pub struct Utf8Decoder {
    /// The held incomplete sequence: at most 3 bytes, a valid prefix of a character.
    pending: Vec<u8>,
}

impl Utf8Decoder {
    pub fn new() -> Self {
        Self::default()
    }

    /// `decode(data, final=False)`.
    pub fn decode(&mut self, data: &[u8]) -> String {
        let mut joined = std::mem::take(&mut self.pending);
        let mut input: &[u8] = if joined.is_empty() {
            data
        } else {
            joined.extend_from_slice(data);
            &joined
        };
        let mut out = String::with_capacity(input.len());
        loop {
            match std::str::from_utf8(input) {
                Ok(text) => {
                    out.push_str(text);
                    break;
                }
                Err(e) => {
                    let (valid, rest) = input.split_at(e.valid_up_to());
                    out.push_str(std::str::from_utf8(valid).expect("validated prefix"));
                    match e.error_len() {
                        // An invalid sequence: one U+FFFD for its maximal subpart.
                        Some(n) => {
                            out.push('\u{FFFD}');
                            input = &rest[n..];
                        }
                        // A valid prefix cut by the end of the input: hold it.
                        None => {
                            self.pending = rest.to_vec();
                            break;
                        }
                    }
                }
            }
        }
        out
    }

    /// `decode(b"", final=True)`: the held bytes as U+FFFD, then a clean state. The
    /// follower never calls it (the Python never flushes); the golden vectors record it.
    pub fn flush(&mut self) -> String {
        let held = std::mem::take(&mut self.pending);
        String::from_utf8_lossy(&held).into_owned()
    }

    /// `reset()`: drops the held bytes.
    pub fn reset(&mut self) {
        self.pending.clear();
    }
}

/// Tail-follows one log file from its size at construction. See the module docs.
#[derive(Debug)]
pub struct LogFollower {
    path: PathBuf,
    /// The file's size when the follower was built (0 if it did not exist). Every open
    /// that is not a rotation or truncation reopen seeks here.
    start_offset: u64,
    /// The inode of the open file, to detect rotation.
    inode: Option<u64>,
    /// The byte offset of the next read.
    offset: u64,
    file: Option<File>,
    decoder: Utf8Decoder,
}

impl LogFollower {
    pub fn new(path: impl AsRef<Path>) -> Self {
        let path = path.as_ref().to_path_buf();
        let start_offset = std::fs::metadata(&path).map_or(0, |m| m.len());
        Self {
            path,
            start_offset,
            inode: None,
            offset: 0,
            file: None,
            decoder: Utf8Decoder::new(),
        }
    }

    /// The text written since the last call. Never fails: a missing file or an I/O error
    /// gives `""` (the caller polls again).
    pub fn read_new(&mut self) -> String {
        // The Python logs the error at debug level; nothing reads that log in `lmw` yet.
        self.read_new_inner().unwrap_or_default()
    }

    /// Closes the file handle; a no-op when already closed or never opened. A later
    /// [`read_new`](Self::read_new) reopens at the construction-time start offset.
    pub fn close(&mut self) {
        self.file = None;
    }

    fn read_new_inner(&mut self) -> io::Result<String> {
        // First call, or after a close or a deleted file: open at the start offset so a
        // prior run's stale tail is not replayed.
        if self.file.is_none() {
            self.open(self.start_offset)?;
            return self.read_chunk_if_open();
        }
        let meta = match std::fs::metadata(&self.path) {
            Ok(meta) => meta,
            Err(_) => {
                // Gone: drop the handle; the next call reopens when it is back.
                self.close();
                return Ok(String::new());
            }
        };
        if Some(meta.ino()) != self.inode || meta.len() < self.offset {
            // Rotated (new inode) or truncated in place (size below the offset).
            self.close();
            self.open(0)?;
            return self.read_chunk_if_open();
        }
        let offset = self.offset;
        self.file
            .as_mut()
            .expect("checked above")
            .seek(SeekFrom::Start(offset))?;
        self.read_chunk()
    }

    /// Python `_open`: on a missing file (any `stat` error), clear the inode and offset
    /// and stay closed; else open, record the inode, seek to `seek_to` and reset the
    /// decoder. An open error (a directory, no permission) propagates.
    fn open(&mut self, seek_to: u64) -> io::Result<()> {
        let meta = match std::fs::metadata(&self.path) {
            Ok(meta) => meta,
            Err(_) => {
                self.inode = None;
                self.offset = 0;
                return Ok(());
            }
        };
        if meta.is_dir() {
            // Python's `open()` raises IsADirectoryError; Rust's `File::open` would not.
            return Err(io::Error::other("is a directory"));
        }
        let file = self.file.insert(File::open(&self.path)?);
        self.inode = Some(meta.ino());
        file.seek(SeekFrom::Start(seek_to))?;
        self.offset = seek_to;
        self.decoder.reset();
        Ok(())
    }

    fn read_chunk_if_open(&mut self) -> io::Result<String> {
        if self.file.is_some() {
            self.read_chunk()
        } else {
            Ok(String::new())
        }
    }

    /// Reads up to [`READ_CAP`] bytes at the cursor, advances the offset by what was read
    /// and decodes it; an incomplete trailing character stays in the decoder.
    fn read_chunk(&mut self) -> io::Result<String> {
        let file = self.file.as_mut().expect("an open file");
        let mut data = Vec::new();
        file.take(READ_CAP).read_to_end(&mut data)?;
        if data.is_empty() {
            return Ok(String::new());
        }
        self.offset += data.len() as u64;
        Ok(self.decoder.decode(&data))
    }
}

#[cfg(test)]
mod tests {
    //! The cases of `tests/unit/runtime/load_progress/test_follow.py`, ported one for one
    //! (some overlap the golden vectors of `tests/load_follow.rs`), plus the handle checks
    //! that need the private state.

    use super::*;
    use std::fs::OpenOptions;
    use std::io::Write;

    const CAP: usize = READ_CAP as usize;

    fn write(path: &Path, bytes: impl AsRef<[u8]>) {
        std::fs::write(path, bytes).unwrap();
    }

    fn append(path: &Path, bytes: impl AsRef<[u8]>) {
        let mut f = OpenOptions::new()
            .append(true)
            .create(true)
            .open(path)
            .unwrap();
        f.write_all(bytes.as_ref()).unwrap();
    }

    fn inode(path: &Path) -> Option<u64> {
        std::fs::metadata(path).ok().map(|m| m.ino())
    }

    fn log_in(dir: &tempfile::TempDir, name: &str) -> PathBuf {
        dir.path().join(name)
    }

    #[test]
    fn starts_at_end_of_reused_log() {
        let dir = tempfile::tempdir().unwrap();
        let log = log_in(&dir, "engine.log");
        write(&log, "old run line 1\nold run line 2\n");
        let mut f = LogFollower::new(&log);
        assert_eq!(f.read_new(), "");
        append(&log, "new line A\nnew line B\n");
        assert_eq!(f.read_new(), "new line A\nnew line B\n");
    }

    #[test]
    fn reopens_after_truncation() {
        let dir = tempfile::tempdir().unwrap();
        let log = log_in(&dir, "engine.log");
        write(&log, "first content\n");
        let mut f = LogFollower::new(&log);
        append(&log, "appended\n");
        assert_eq!(f.read_new(), "appended\n");
        write(&log, "fresh\n");
        assert_eq!(f.read_new(), "fresh\n");
    }

    #[test]
    fn reopens_after_rotation_rename() {
        let dir = tempfile::tempdir().unwrap();
        let log = log_in(&dir, "engine.log");
        write(&log, "old body line\n");
        let mut f = LogFollower::new(&log);
        assert_eq!(f.read_new(), "");
        let rotated = log_in(&dir, "engine.log.1");
        std::fs::rename(&log, &rotated).unwrap();
        write(&log, "brand new body\n");
        assert_ne!(inode(&log), inode(&rotated));
        assert_eq!(f.read_new(), "brand new body\n");
    }

    #[test]
    fn follower_waits_for_missing_file() {
        let dir = tempfile::tempdir().unwrap();
        let log = log_in(&dir, "does_not_exist_yet.log");
        assert!(!log.exists());
        let mut f = LogFollower::new(&log);
        assert_eq!(f.read_new(), "");
        assert_eq!(f.read_new(), "");
        write(&log, "first line after spawn\n");
        assert_eq!(f.read_new(), "first line after spawn\n");
    }

    #[test]
    fn follower_caps_one_read_at_4mib() {
        let dir = tempfile::tempdir().unwrap();
        let log = log_in(&dir, "engine.log");
        let mut f = LogFollower::new(&log);
        write(&log, "A".repeat(10 * 1024 * 1024));
        assert_eq!(f.read_new().chars().count(), CAP);
        assert_eq!(f.read_new().chars().count(), CAP);
        assert_eq!(f.read_new().chars().count(), 10 * 1024 * 1024 - 2 * CAP);
        assert_eq!(f.read_new(), "");
    }

    #[test]
    fn follower_preserves_carriage_returns() {
        let dir = tempfile::tempdir().unwrap();
        let log = log_in(&dir, "engine.log");
        let mut f = LogFollower::new(&log);
        let bar = "loading:  3%|██        | 3/100 [00:01<00:32,  3.0it/s]\r";
        write(&log, bar);
        assert_eq!(f.read_new(), bar);
    }

    #[test]
    fn follower_replaces_invalid_utf8() {
        let dir = tempfile::tempdir().unwrap();
        let log = log_in(&dir, "engine.log");
        let mut f = LogFollower::new(&log);
        write(&log, b"good\xff\xfe bytes\n");
        // The Python test only checks "good" and "bytes" survive; CPython gives exactly
        // this (one U+FFFD per invalid byte).
        assert_eq!(f.read_new(), "good\u{FFFD}\u{FFFD} bytes\n");
    }

    #[test]
    fn multibyte_char_split_across_reads_is_intact() {
        let dir = tempfile::tempdir().unwrap();
        let log = log_in(&dir, "engine.log");
        let mut f = LogFollower::new(&log);
        write(&log, b"ab\xe3\x80");
        let first = f.read_new();
        assert_eq!(first, "ab");
        append(&log, b"\x80cd");
        let second = f.read_new();
        assert_eq!(second, "\u{3000}cd");
        assert_eq!(first + &second, "ab\u{3000}cd");
    }

    #[test]
    fn multibyte_split_at_4mib_cap() {
        let dir = tempfile::tempdir().unwrap();
        let log = log_in(&dir, "engine.log");
        let mut f = LogFollower::new(&log);
        let prefix = "a".repeat(CAP - 1);
        let payload = format!("{prefix}\u{3000}cd");
        write(&log, &payload);
        let first = f.read_new();
        assert_eq!(first.chars().count(), CAP - 1);
        assert_eq!(first, prefix);
        let second = f.read_new();
        assert_eq!(second, "\u{3000}cd");
        assert_eq!(first + &second, payload);
    }

    #[test]
    fn follower_decoder_resets_on_reopen() {
        let dir = tempfile::tempdir().unwrap();
        let log = log_in(&dir, "engine.log");
        let mut f = LogFollower::new(&log);
        write(&log, b"ab\xe3\x80");
        assert_eq!(f.read_new(), "ab");
        write(&log, "hi\n");
        assert_eq!(f.read_new(), "hi\n");
    }

    #[test]
    fn close_closes_the_handle() {
        let dir = tempfile::tempdir().unwrap();
        let log = log_in(&dir, "engine.log");
        write(&log, "existing content\n");
        let mut f = LogFollower::new(&log);
        append(&log, "new content\n");
        assert_eq!(f.read_new(), "new content\n");
        assert!(f.file.is_some());
        f.close();
        assert!(f.file.is_none());
    }

    #[test]
    fn close_is_safe_to_call_twice() {
        let dir = tempfile::tempdir().unwrap();
        let log = log_in(&dir, "engine.log");
        write(&log, "existing\n");
        let mut f = LogFollower::new(&log);
        append(&log, "new\n");
        assert_eq!(f.read_new(), "new\n");
        f.close();
        f.close();
        assert!(f.file.is_none());
    }

    #[test]
    fn close_safe_when_file_never_opened() {
        let dir = tempfile::tempdir().unwrap();
        let log = log_in(&dir, "nonexistent.log");
        let mut f = LogFollower::new(&log);
        assert!(f.file.is_none());
        f.close();
        assert!(f.file.is_none());
    }

    #[test]
    fn read_new_after_close_reopens_gracefully() {
        let dir = tempfile::tempdir().unwrap();
        let log = log_in(&dir, "engine.log");
        write(&log, "existing\n");
        let mut f = LogFollower::new(&log);
        append(&log, "chunk A\n");
        assert_eq!(f.read_new(), "chunk A\n");
        f.close();
        assert!(f.file.is_none());
        // Reopens at the construction-time start offset (9), so it reads "chunk A\n" again.
        assert_eq!(f.read_new(), "chunk A\n");
    }

    /// Beyond the Python tests: Python's `open()` refuses a directory (`IsADirectoryError`,
    /// an `OSError`), so `read_new` returns "" and holds no handle.
    #[test]
    fn a_directory_at_the_path_reads_empty_and_stays_closed() {
        let dir = tempfile::tempdir().unwrap();
        let log = log_in(&dir, "engine.log");
        std::fs::create_dir(&log).unwrap();
        let mut f = LogFollower::new(&log);
        assert_eq!(f.read_new(), "");
        assert!(f.file.is_none());
        assert_eq!(f.read_new(), "");
    }

    /// Beyond the Python tests: an incomplete sequence held at the end survives an empty
    /// read and completes on the next append (the follower never flushes).
    #[test]
    fn held_bytes_survive_empty_reads() {
        let dir = tempfile::tempdir().unwrap();
        let log = log_in(&dir, "engine.log");
        let mut f = LogFollower::new(&log);
        write(&log, b"x\xf0\x9f");
        assert_eq!(f.read_new(), "x");
        assert_eq!(f.read_new(), "");
        assert_eq!(f.read_new(), "");
        append(&log, b"\x98\x80");
        assert_eq!(f.read_new(), "\u{1F600}");
    }

    #[test]
    fn decoder_flush_and_reset() {
        let mut d = Utf8Decoder::new();
        assert_eq!(d.decode(b"A\xf0\x9f\x98"), "A");
        assert_eq!(d.flush(), "\u{FFFD}");
        assert_eq!(d.flush(), "");
        assert_eq!(d.decode(b"\xe2\x82"), "");
        d.reset();
        assert_eq!(d.decode(b"\xac"), "\u{FFFD}");
    }
}
