//! Python `re` and `str` semantics the load-progress ports need, in one place: the patterns
//! of `parse`, `policy`, `tail` and `diagnose` are compiled through [`py_re`].
//!
//! Where Rust's `regex` differs from Python's `re` on a `str` pattern:
//! - `\s` is `str.isspace()`, which also takes `\x1c`–`\x1f`; Rust's `\s` (Unicode
//!   `White_Space`) does not. Written `{S}` ([`S`]), and `\S` as `{NS}` ([`NS`]).
//! - `\w` is `str.isalnum()` or `_` (checked against CPython over every code point: equal
//!   to `[\p{L}\p{N}_]`); Rust's `\w` also takes marks and connector punctuation. Written
//!   `{W}` ([`W`]), or [`W_CHARS`] inside a class.
//! - `re.IGNORECASE` also matches `İ` (U+0130) and `ı` (U+0131) for `i`, which Rust's
//!   `(?i)` does not; for every other ASCII letter the two agree (checked against CPython
//!   over every code point: `k` also takes U+212A and `s` U+017F in both).
//! - `\d` is Unicode `Nd` in both, and `int()` reads any `Nd` digit ([`py_digit`]).
//! - `$` without `re.M` also matches before one final `\n` (callers write `\n?$` or `\z`);
//!   `\b` and lookarounds are done by hand at the call site ([`word_ends`]).

use std::sync::OnceLock;

use regex::Regex;

/// Python's `\s`: Unicode `White_Space` plus the information separators `\x1c`–`\x1f`.
pub(super) const S: &str = r"[\s\x1C-\x1F]";
/// Python's `\S`.
pub(super) const NS: &str = r"[^\s\x1C-\x1F]";
/// Python's `\w`, as the inside of a class.
pub(super) const W_CHARS: &str = r"\p{L}\p{N}_";
/// Python's `\w`.
pub(super) const W: &str = r"[\p{L}\p{N}_]";

/// Compiles a Python `re` pattern once into `cell`. The placeholders `{S}`, `{NS}` and `{W}`
/// become [`S`], [`NS`] and [`W`] (and `{W_CHARS}` becomes [`W_CHARS`], for use inside a
/// class). With `ignorecase` (`re.IGNORECASE`) the pattern gets `(?i)` and every literal
/// `i`/`I` outside an escape or a class becomes `[Iiİı]`. The patterns are this module
/// tree's own: none puts a literal `i` inside a class.
pub(super) fn py_re(
    cell: &'static OnceLock<Regex>,
    pattern: &str,
    ignorecase: bool,
) -> &'static Regex {
    cell.get_or_init(|| {
        let out = expand(pattern, ignorecase);
        Regex::new(&out).unwrap_or_else(|e| panic!("static regex {out}: {e}"))
    })
}

fn expand(pattern: &str, ignorecase: bool) -> String {
    let mut out = String::new();
    if ignorecase {
        out.push_str("(?i)");
        let (mut escaped, mut in_class) = (false, false);
        for c in pattern.chars() {
            match c {
                _ if escaped => {
                    escaped = false;
                    out.push(c);
                }
                '\\' => {
                    escaped = true;
                    out.push(c);
                }
                '[' => {
                    in_class = true;
                    out.push(c);
                }
                ']' => {
                    in_class = false;
                    out.push(c);
                }
                'i' | 'I' if !in_class => out.push_str("[Iiİı]"),
                _ => out.push(c),
            }
        }
    } else {
        out.push_str(pattern);
    }
    out.replace("{NS}", NS)
        .replace("{S}", S)
        .replace("{W_CHARS}", W_CHARS)
        .replace("{W}", W)
}

/// Python `str.isspace()`.
pub(super) fn py_isspace(c: char) -> bool {
    c.is_whitespace() || ('\x1c'..='\x1f').contains(&c)
}

/// Python `\b` after a word char: true when the next char is not a word char
/// (`str.isalnum()` or `_`) or there is none.
pub(super) fn word_ends(rest: &str) -> bool {
    static WORD: OnceLock<Regex> = OnceLock::new();
    !py_re(&WORD, r"^{W}", false).is_match(rest)
}

/// The value of one Unicode `Nd` digit, as Python's `int()` reads it. `Nd` digits come in
/// contiguous runs of ten, 0 to 9 (a Unicode stability rule), so a digit's value is its
/// distance from the start of its run of `Nd` chars, mod 10.
pub(super) fn py_digit(c: char) -> u32 {
    static ND: OnceLock<Regex> = OnceLock::new();
    if c.is_ascii_digit() {
        return c as u32 - '0' as u32;
    }
    let nd = py_re(&ND, r"^\d$", false);
    let is_nd =
        |cp: u32| char::from_u32(cp).is_some_and(|c| nd.is_match(c.encode_utf8(&mut [0; 4])));
    let cp = c as u32;
    let mut start = cp;
    while start > 0 && is_nd(start - 1) {
        start -= 1;
    }
    (cp - start) % 10
}

/// Python `int()` of a `\d+` match: every char is a Unicode `Nd` digit ([`py_digit`]).
/// `None` past `i64` (Python has no limit; no log carries such a count).
pub(super) fn py_int(digits: &str) -> Option<i64> {
    let mut n: i64 = 0;
    for c in digits.chars() {
        n = n.checked_mul(10)?.checked_add(i64::from(py_digit(c)))?;
    }
    Some(n)
}

/// Python `int()` of a `\d+` match as `str()` prints it (ASCII, no leading zeros), and as
/// a `u64` when it fits. `None` past 4300 digits, where Python's `int()` raises (its
/// default `sys.get_int_max_str_digits()`, leading zeros counted).
pub(super) fn py_int_text(digits: &str) -> Option<(String, Option<u64>)> {
    if digits.chars().count() > 4300 {
        return None;
    }
    let ascii: String = digits
        .chars()
        .map(|c| char::from_digit(py_digit(c), 10).expect("a digit"))
        .collect();
    let trimmed = ascii.trim_start_matches('0');
    let text = if trimmed.is_empty() { "0" } else { trimmed };
    Some((text.to_string(), text.parse().ok()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ignorecase_takes_pythons_dotted_and_dotless_i() {
        static RE: OnceLock<Regex> = OnceLock::new();
        let re = py_re(&RE, r"gib{S}\(x[\p{L}]\)", true);
        for hit in ["GiB (xa)", "gİb\x1c(xA)", "Gıb (xé)", "GIB (xİ)"] {
            assert!(re.is_match(hit), "{hit}");
        }
        for miss in ["g b (xa)", "gib (x1)", "gjb (xa)"] {
            assert!(!re.is_match(miss), "{miss}");
        }
        // Escapes and classes are left alone.
        assert_eq!(expand(r"\i[i]i", true), r"(?i)\i[i][Iiİı]");
        assert_eq!(expand(r"i{S}", false), r"i[\s\x1C-\x1F]");
    }

    #[test]
    fn python_word_and_non_space_classes() {
        static W1: OnceLock<Regex> = OnceLock::new();
        static W2: OnceLock<Regex> = OnceLock::new();
        static NS1: OnceLock<Regex> = OnceLock::new();
        // Python's `\w` takes `²` (No) but not a combining mark or `‿` (Pc).
        for w in [
            py_re(&W1, r"^{W}+$", false),
            py_re(&W2, r"^[{W_CHARS}]+$", false),
        ] {
            assert!(w.is_match("a_²٣"));
            assert!(!w.is_match("a\u{301}") && !w.is_match("a‿b"));
        }
        // Python's `\S` does not take the information separators.
        let ns = py_re(&NS1, r"^{NS}+$", false);
        assert!(ns.is_match("abc") && !ns.is_match("a\x1fb"));
        assert!(py_isspace('\x1c') && py_isspace('\u{3000}') && !py_isspace('a'));
        assert!(word_ends("") && word_ends(" x") && word_ends("\u{301}"));
        assert!(!word_ends("_") && !word_ends("²") && !word_ends("é"));
    }

    #[test]
    fn python_int_of_unicode_digits() {
        assert_eq!(py_int("0123"), Some(123));
        assert_eq!(py_int("٣٦"), Some(36));
        assert_eq!(py_int("１２"), Some(12));
        // Mathematical digits: five runs of ten back to back (U+1D7CE..U+1D7FF).
        assert_eq!(py_int("\u{1D7CE}\u{1D7D9}\u{1D7FF}"), Some(19));
        assert_eq!(py_int("9223372036854775807"), Some(i64::MAX));
        assert_eq!(py_int("9223372036854775808"), None);
    }

    #[test]
    fn int_text_reads_unicode_digits_like_python() {
        assert_eq!(
            py_int_text("0157216"),
            Some(("157216".into(), Some(157_216)))
        );
        assert_eq!(py_int_text("٣٦"), Some(("36".into(), Some(36))));
        assert_eq!(py_int_text("000"), Some(("0".into(), Some(0))));
        let big = "9".repeat(30);
        assert_eq!(py_int_text(&big), Some((big.clone(), None)));
        assert_eq!(py_int_text(&"0".repeat(4300)), Some(("0".into(), Some(0))));
        assert_eq!(py_int_text(&"0".repeat(4301)), None);
    }
}
