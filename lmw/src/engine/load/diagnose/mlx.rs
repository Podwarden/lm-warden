//! The MLX grammar: a port of `app/runtime/backends/mlx/diagnostics.py`
//! (`diagnose_mlx_log`, `fatal_mlx_load_line`), same rules, same order, same messages.
//!
//! Order: out of unified memory first (an OOM log also carries a traceback), then the
//! jetsam kill (`warden: engine exited rc=-9`), the unsupported architecture, not an MLX
//! conversion, the missing chat template, and the engine's own final exception line after
//! a traceback. No message ever advises `n_gpu_layers`: Metal has no partial offload.

use std::sync::OnceLock;

use regex::Regex;

use super::super::pyre::{py_isspace, py_re, word_ends};
use super::{blank, Diagnosis};

macro_rules! rx {
    ($name:ident, $ignorecase:expr, $pattern:expr) => {
        fn $name() -> &'static Regex {
            static RE: OnceLock<Regex> = OnceLock::new();
            py_re(&RE, $pattern, $ignorecase)
        }
    };
}

rx!(
    mlx_oom,
    true,
    concat!(
        r"failed{S}+to{S}+allocate[^\n]*out{S}+of{S}+memory",
        r"|out{S}+of{S}+memory{S}*\(attempted{S}+to{S}+allocate",
        r"|\[metal::malloc\]{S}+attempting{S}+to{S}+allocate",
        r"|kIOGPUCommandBufferCallbackErrorOutOfMemory",
    )
);
// `rc=-9\b`: the `\b` is checked by hand ([`jetkill`]).
rx!(jetkill_head, false, r"warden:{S}+engine{S}+exited{S}+rc=-9");
rx!(
    arch,
    true,
    concat!(
        r#"unsupported{S}+mlx{S}+model{S}+architecture:{S}*'?"?([{W_CHARS}./+-]+)"#,
        r"|model{S}+type{S}+'?([{W_CHARS}./+-]+?)'?{S}+not{S}+supported",
    )
);
rx!(
    not_mlx,
    true,
    concat!(
        r"missing{S}+mlx{S}+weights|no{S}+such{S}+file{S}+or{S}+directory[^\n]*\.npz",
        r"|no{S}+safetensors{S}+found{S}+in|config{S}+file{S}+not{S}+found{S}+in",
    )
);
rx!(
    chat_template,
    true,
    r"missing{S}+chat{S}+template|chat_template{S}+is{S}+not{S}+set"
);
rx!(
    traceback,
    false,
    r"(?m)^Traceback \(most recent call last\):"
);
// `re.MULTILINE`: `^`/`$` at every `\n`, as Rust's `(?m)` (which does not treat `\r` as a
// line end either).
rx!(
    exception,
    false,
    r"(?m)^[ \t]*([{W_CHARS}.]+(?:Error|Exception|Interrupt){W}*:.*)$"
);
rx!(
    fatal_load,
    false,
    r"mlx_lm\.server generation thread died:.*"
);

/// `_FATAL_LINE_CHARS`: the fatal line quoted in `last_error` is cut to this many chars.
const FATAL_LINE_CHARS: usize = 300;

/// `_JETKILL_RE.search`: the head, then Python's `\b` after the `9` (the next char is not a
/// word char, or there is none). Matches of the head cannot overlap.
fn jetkill(text: &str) -> bool {
    jetkill_head()
        .find_iter(text)
        .any(|m| word_ends(&text[m.end()..]))
}

/// `fatal_mlx_load_line`: the engine's own fatal-load line (`mlx_lm.server generation thread
/// died: …`) from the anchor on, stripped, cut to 300 chars plus `…`; `None` for any other
/// line.
pub fn fatal_load_line(line: &str) -> Option<String> {
    let m = fatal_load().find(line)?;
    let found = m.as_str().trim_matches(py_isspace);
    match found.char_indices().nth(FATAL_LINE_CHARS) {
        Some((cut, _)) => Some(format!("{}…", &found[..cut])),
        None => Some(found.to_string()),
    }
}

/// `diagnose_mlx_log`.
pub fn diagnose(text: &str) -> Option<Diagnosis> {
    if blank(text) {
        return None;
    }

    if mlx_oom().is_match(text) {
        return Some(Diagnosis::new(
            "The MLX engine ran out of unified memory placing the model. \
             The weights and KV cache themselves did not fit, and unlike \
             a discrete-GPU engine there is no layer-offload dial on \
             Apple silicon to turn: pick a smaller quantisation, lower \
             the decode concurrency, or give the row more memory. \
             A smaller context will not help.",
        ));
    }

    if jetkill(text) {
        return Some(Diagnosis::new(
            "macOS killed the engine mid-load (exit -9, the system's \
             jetsam, not a crash the engine raised). The load took more \
             of the machine's memory than the system would give it. \
             Pick a smaller quantisation or a smaller model for this \
             machine; a smaller context will not help.",
        ));
    }

    if let Some(m) = arch().captures(text) {
        let name = m.get(1).or_else(|| m.get(2)).map_or("", |g| g.as_str());
        return Some(Diagnosis::new(format!(
            "This build of MLX does not know the model architecture \
             '{name}'. The file itself is readable, \
             so this is a \
             gap in the MLX side, not a bad download: try the llama.cpp \
             backend with a GGUF of the same model, which usually loads \
             what MLX cannot."
        )));
    }

    if not_mlx().is_match(text) {
        return Some(Diagnosis::new(
            "The weights are not an MLX conversion: the files the engine \
             loads (the weights and config of an mlx-converted directory) \
             are missing. Convert the model to MLX and pull the converted \
             directory, or switch this row to the llama.cpp backend with \
             a GGUF of the same model.",
        ));
    }

    if chat_template().is_match(text) {
        return Some(Diagnosis::new(
            "The MLX conversion has no chat template, so the engine \
             cannot frame prompts. Add one to the model's conversion \
             metadata, or switch this row to the llama.cpp backend with \
             a GGUF of the same model, which carries its own.",
        ));
    }

    if traceback().is_match(text) {
        if let Some(last) = exception().captures_iter(text).last() {
            return Some(Diagnosis::new(format!(
                "The MLX engine raised before serving. Its own final error: {}",
                &last[1]
            )));
        }
    }

    None
}

#[cfg(test)]
mod tests {
    //! `tests/unit/runtime/backends/test_mlx_diagnostics.py`'s cases the golden vectors do
    //! not carry, and the hand-made `\b`.

    use super::*;

    #[test]
    fn jetkill_word_boundary_is_pythons() {
        for (text, hit) in [
            ("warden: engine exited rc=-9", true),
            ("warden: engine exited rc=-9\n", true),
            ("warden: engine exited rc=-9.", true),
            ("warden: engine exited rc=-90", false),
            ("warden: engine exited rc=-9_", false),
            ("warden: engine exited rc=-9é", false),
            ("warden: engine exited rc=-9²", false),
            // A combining mark is not a Python word char.
            ("warden: engine exited rc=-9\u{301}", true),
            (
                "warden: engine exited rc=-90 warden:\tengine exited rc=-9 ",
                true,
            ),
            ("WARDEN: engine exited rc=-9", false),
            ("warden: engine exited rc=-1", false),
        ] {
            assert_eq!(jetkill(text), hit, "{text:?}");
        }
    }

    #[test]
    fn non_fatal_lines_are_not_fatal() {
        for line in [
            "",
            "127.0.0.1 - - [21/Oct/2026 01:18:41] \"GET /health HTTP/1.1\" 503 -",
            "2026-10-21 01:18:41,122 - INFO - Starting httpd at 127.0.0.1 on port 18951...",
            "Traceback (most recent call last):",
            "ValueError: Model type frobnicator not supported.",
            "RuntimeError: generation thread died",
            "Fetching 9 files: 100%|##########| 9/9 [00:00<00:00, 9.1it/s]",
            "INFO vllm generation thread died: something",
        ] {
            assert_eq!(fatal_load_line(line), None, "{line}");
        }
    }

    #[test]
    fn fatal_line_is_bounded_in_chars() {
        let got = fatal_load_line(&format!(
            "ERROR - mlx_lm.server generation thread died: {}",
            "é".repeat(5000)
        ))
        .unwrap();
        assert_eq!(got.chars().count(), 301);
        assert!(got.starts_with("mlx_lm.server generation thread died: é") && got.ends_with("é…"));
    }

    #[test]
    fn traceback_takes_the_last_exception_line() {
        let text = "Traceback (most recent call last):\n  File \"x.py\"\n\
                    ValueError: first\nRuntimeError: mlx engine failed to load the model\n";
        assert_eq!(
            diagnose(text).unwrap().message,
            "The MLX engine raised before serving. Its own final error: \
             RuntimeError: mlx engine failed to load the model"
        );
    }

    #[test]
    fn no_message_advises_partial_offload() {
        for text in [
            "[metal::malloc] Attempting to allocate 1 bytes",
            "warden: engine exited rc=-9",
            "Model type x not supported",
            "No safetensors found in /m",
            "chat_template is not set",
            "Traceback (most recent call last):\nRuntimeError: x",
        ] {
            let d = diagnose(text).unwrap();
            assert!(!d.message.contains("n_gpu_layers") && !d.message.contains("ngl"));
            assert_eq!(d.recommended_max_model_len, None);
        }
        assert_eq!(diagnose(""), None);
        assert_eq!(diagnose("INFO plain chatter\n"), None);
    }
}
