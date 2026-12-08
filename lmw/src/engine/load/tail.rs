//! This run's engine log tail: a port of `app/runtime/engine/run_marker.py`
//! (`is_run_sentinel`, `tail_since_last_run`) and of `app/models/routes_api.py`'s
//! `_bounded_log_tail`.
//!
//! The per-model engine log is appended by every load attempt; each spawn stamps a run
//! sentinel into it (`crate::engine::log::format_run_sentinel`), and diagnosis reads only
//! the lines after the last one, so a previous run's traceback is never diagnosed as this
//! run's cause (#234).
//!
//! Python semantics kept by hand:
//! - `str.splitlines()` breaks on `\n`, `\r`, `\r\n`, `\v`, `\f`, `\x1c`, `\x1d`, `\x1e`,
//!   `\x85`, `\u{2028}` and `\u{2029}`, and a final line break does not start an empty line.
//! - `lines[-max_lines:]` with `max_lines` 0 is the whole list.
//! - `str.strip()` and the regex `\s` use `str.isspace()`.
//! - every cut counts chars (code points), never bytes.

use std::sync::OnceLock;

use regex::Regex;

use super::pyre::{py_isspace, py_re};

/// How many lines of this run the diagnosis reads (`_read_engine_log_tail`'s `max_lines`).
pub const RUN_TAIL_LINES: usize = 200;

/// `_HEALTH_TIMEOUT_TAIL_CHARS`: the raw tail appended to a `last_error` is cut to this many
/// chars (#274).
pub const TAIL_CHARS: usize = 1500;

/// `run_marker._SENTINEL_RE` with `search` semantics:
/// `=====\s+vllm-warden\s+run\s+\S+\s+started\s+\S+\s+=====\s*$`. Python's `$` (no `re.M`)
/// also matches before a final `\n`, which the `\s*` before it can always take, so it is
/// `\z` here.
fn sentinel_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    py_re(
        &RE,
        r"====={S}+vllm-warden{S}+run{S}+{NS}+{S}+started{S}+{NS}+{S}+====={S}*\z",
        false,
    )
}

/// True if `line` is (or ends with) a run-boundary sentinel. A sentinel can be glued to the
/// tail of a previous run's unterminated last line, hence the search.
pub fn is_run_sentinel(line: &str) -> bool {
    // The literal is in every match; checking it first keeps the scan of a long log cheap.
    line.contains("vllm-warden") && sentinel_re().is_match(line)
}

/// The `str.splitlines()` line break starting at byte `i` of `b`, as its length in bytes:
/// `\n`, `\r`, `\r\n`, `\v`, `\f`, `\x1c`, `\x1d`, `\x1e`, `\x85` (`C2 85`), `\u2028` and
/// `\u2029` (`E2 80 A8`/`A9`). Bytes, not chars, so a long log is scanned cheaply; a lead byte
/// is never a continuation byte, so a match is always a whole char.
fn break_at(b: &[u8], i: usize) -> Option<usize> {
    match b[i] {
        b'\r' if b.get(i + 1) == Some(&b'\n') => Some(2),
        b'\n' | b'\r' | 0x0b | 0x0c | 0x1c..=0x1e => Some(1),
        0xC2 if b.get(i + 1) == Some(&0x85) => Some(2),
        0xE2 if b.get(i + 1) == Some(&0x80) && matches!(b.get(i + 2), Some(0xA8 | 0xA9)) => Some(3),
        _ => None,
    }
}

/// The last line break inside `text[..end]` (`\r\n` as one, unless `end` cuts it), as its
/// byte span.
fn last_break(text: &str, end: usize) -> Option<(usize, usize)> {
    let b = &text.as_bytes()[..end];
    let mut i = end;
    while i > 0 {
        i -= 1;
        let start = match b[i] {
            b'\n' if i > 0 && b[i - 1] == b'\r' => i - 1,
            b'\n' | b'\r' | 0x0b | 0x0c | 0x1c..=0x1e => i,
            0x85 if i >= 1 && b[i - 1] == 0xC2 => i - 1,
            0xA8 | 0xA9 if i >= 2 && b[i - 1] == 0x80 && b[i - 2] == 0xE2 => i - 2,
            _ => continue,
        };
        return Some((start, i + 1));
    }
    None
}

/// At most `max_lines` lines of `text` from the last run sentinel on (the sentinel itself
/// dropped), joined with `\n`; the last `max_lines` lines when there is no sentinel (a log
/// written before sentinels existed). `max_lines` 0 means every line, as in the Python.
///
/// Linear: it walks back from the end one line at a time and stops at the sentinel or at
/// `max_lines` lines, then copies that span once with every line break made `\n`.
pub fn tail_since_last_run(text: &str, max_lines: usize) -> String {
    if text.is_empty() {
        return String::new();
    }
    let limit = if max_lines == 0 {
        usize::MAX
    } else {
        max_lines
    };
    // End of the last line: a final line break ends it and starts no empty line.
    let end = match last_break(text, text.len()) {
        Some((start, stop)) if stop == text.len() => start,
        _ => text.len(),
    };
    let mut line_end = end;
    let mut first: Option<usize> = None;
    let mut count = 0;
    loop {
        let brk = last_break(text, line_end);
        let start = brk.map_or(0, |(_, stop)| stop);
        if is_run_sentinel(&text[start..line_end]) {
            break;
        }
        first = Some(start);
        count += 1;
        match brk {
            Some((brk_start, _)) if count < limit => line_end = brk_start,
            _ => break,
        }
    }
    match first {
        None => String::new(),
        Some(first) => join_lines(&text[first..end]),
    }
}

/// `"\n".join(span.splitlines())` for a span that does not end with a line break.
fn join_lines(span: &str) -> String {
    let b = span.as_bytes();
    let mut out = String::with_capacity(span.len());
    let (mut from, mut i) = (0, 0);
    while i < b.len() {
        match break_at(b, i) {
            Some(len) => {
                out.push_str(&span[from..i]);
                out.push('\n');
                i += len;
                from = i;
            }
            None => i += 1,
        }
    }
    out.push_str(&span[from..]);
    out
}

/// `_bounded_log_tail`: the stripped tail, `""` when blank; past `limit` chars, its last
/// `limit` chars after a leading `…`. `limit` 0 keeps the whole tail (`tail[-0:]`).
pub fn bounded_log_tail(tail: &str, limit: usize) -> String {
    let tail = tail.trim_matches(py_isspace);
    let len = tail.chars().count();
    if len == 0 {
        return String::new();
    }
    if len <= limit {
        return tail.to_string();
    }
    let kept = if limit == 0 {
        tail
    } else {
        let cut = tail.char_indices().nth(len - limit).map_or(0, |(i, _)| i);
        &tail[cut..]
    };
    format!("…{kept}")
}

#[cfg(test)]
mod tests {
    use std::time::{Duration, UNIX_EPOCH};

    use super::*;
    use crate::engine::log::format_run_sentinel;

    fn sentinel(id: &str) -> String {
        format_run_sentinel(id, UNIX_EPOCH + Duration::from_secs(1_765_188_000))
    }

    /// The reader matches what the writer (`engine::log`) stamps, with and without
    /// microseconds, alone or glued to an unterminated line.
    #[test]
    fn sentinel_writer_and_reader_agree() {
        let plain = sentinel("0123abcd");
        let micros = format_run_sentinel(
            "r2",
            UNIX_EPOCH + Duration::from_micros(1_765_188_000_123_456),
        );
        for line in [plain.clone(), micros, format!("partial line{plain}")] {
            assert!(is_run_sentinel(&line), "{line}");
        }
        let text = format!("run 1 OOM\n{plain}\nrun 2 line\n");
        assert_eq!(tail_since_last_run(&text, 200), "run 2 line");
    }

    // test_run_marker.py's cases.

    #[test]
    fn engine_log_lines_are_not_sentinels() {
        for line in [
            "INFO 09-03 10:00:00 [core.py:1] ===== something =====",
            "vllm-warden run abc started",
            "",
            "ERROR torch.OutOfMemoryError: CUDA out of memory.",
        ] {
            assert!(!is_run_sentinel(line), "{line}");
        }
    }

    #[test]
    fn tail_starts_at_last_sentinel_and_is_still_capped() {
        let (a, b) = (sentinel("a"), sentinel("b"));
        let text = format!("x\n{a}\nrun1 KV cache max seq len\n{b}\nrun2 ok\nrun2 done\n");
        assert_eq!(tail_since_last_run(&text, 200), "run2 ok\nrun2 done");

        let chatty: String = (0..500).map(|i| format!("line {i}\n")).collect();
        let tail = tail_since_last_run(&format!("{a}\n{chatty}"), 200);
        assert_eq!(tail.lines().count(), 200);
        assert!(tail.starts_with("line 300\n") && tail.ends_with("line 499"));
    }

    #[test]
    fn sentinel_as_final_line_yields_empty_tail() {
        let text = format!("old run OOM\n{}\n", sentinel("a"));
        assert_eq!(tail_since_last_run(&text, 200), "");
    }

    #[test]
    fn legacy_log_falls_back_to_the_last_lines() {
        assert_eq!(tail_since_last_run("a\nb\nc\n", 200), "a\nb\nc");
        assert_eq!(tail_since_last_run("a\nb\nc", 2), "b\nc");
        assert_eq!(tail_since_last_run("", 200), "");
    }

    #[test]
    fn splitlines_edges() {
        assert_eq!(tail_since_last_run("\n", 200), "");
        assert_eq!(tail_since_last_run("\n\r", 200), "\n");
        assert_eq!(tail_since_last_run("a\r\n\r\nb", 200), "a\n\nb");
        assert_eq!(tail_since_last_run("a\u{2028}b\u{85}c\x0b", 2), "b\nc");
        assert_eq!(tail_since_last_run("a\r\n", 1), "a");
        assert_eq!(tail_since_last_run("a\r\r\n", 200), "a\n");
        // Multi-byte breaks between multi-byte chars (`\u{85}` is `C2 85`, `\u{2028}` is
        // `E2 80 A8`); `\u{1c85}` and `\u{20a8}` share the trailing bytes and are no breaks.
        assert_eq!(
            tail_since_last_run("é\u{2028}日\u{85}x\u{2029}", 200),
            "é\n日\nx"
        );
        assert_eq!(
            tail_since_last_run("a\u{1c85}b\u{20a8}c", 200),
            "a\u{1c85}b\u{20a8}c"
        );
    }

    #[test]
    fn bounded_tail_counts_chars() {
        assert_eq!(bounded_log_tail("  日本語  ", 3), "日本語");
        assert_eq!(bounded_log_tail("日本語x", 3), "…本語x");
        assert_eq!(bounded_log_tail("\x1c\u{3000}", 3), "");
        assert_eq!(bounded_log_tail("abc", 0), "…abc");
    }
}
