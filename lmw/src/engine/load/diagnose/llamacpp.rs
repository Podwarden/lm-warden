//! The llama.cpp grammar: a port of `app/runtime/backends/llamacpp/diagnostics.py`
//! (`diagnose_llamacpp_log`), same rules, same order, same messages.
//!
//! Order: out of memory first (an OOM log also carries context-sized numbers, and the
//! context is not the lever), then the wrong shard, the unknown architecture, the context
//! larger than trained, and the generic load failure. `profile` (`linux` or `apple`)
//! changes only the OOM message: on Apple silicon `n_gpu_layers` saves nothing.

use std::sync::OnceLock;

use regex::Regex;

use super::super::pyre::{py_int_text, py_re};
use super::{blank, Diagnosis};

macro_rules! rx {
    ($name:ident, $pattern:expr) => {
        fn $name() -> &'static Regex {
            static RE: OnceLock<Regex> = OnceLock::new();
            py_re(&RE, $pattern, true)
        }
    };
}

rx!(
    oom,
    concat!(
        r"cudaMalloc{S}+failed:{S}*out{S}+of{S}+memory",
        r"|insufficient{S}+memory{S}*\(attempted{S}+to{S}+allocate",
        r"|failed{S}+to{S}+allocate{S}+{NS}+{S}+buffer",
        r"|failed{S}+to{S}+allocate{S}+buffer{S}+(of{S}+size|for{S}+)",
        r"|unable{S}+to{S}+allocate{S}+{NS}+{S}+buffer",
    )
);
rx!(
    ctx_cap,
    concat!(
        r"slot{S}+context{S}+\((\d+)\){S}+exceeds{S}+the{S}+training{S}+context{S}+of{S}+",
        r"the{S}+model{S}+\((\d+)\)",
    )
);
rx!(
    ctx_train,
    r"n_ctx_seq{S}+\((\d+)\){S}*>{S}*n_ctx_train{S}+\((\d+)\)"
);
rx!(arch, r"unknown{S}+model{S}+architecture:{S}*'([^']*)'");
// `re.DOTALL`: the explanation may follow on the next line.
rx!(
    shard,
    r"(?s)illegal{S}+split{S}+file{S}+idx:{S}*(\d+).*?must{S}+be{S}+loaded{S}+with{S}+the{S}+first{S}+split"
);
rx!(
    load_fail,
    r"failed{S}+to{S}+load{S}+model|error{S}+loading{S}+model"
);

/// `diagnose_llamacpp_log(text, profile=profile)`.
pub fn diagnose(text: &str, profile: &str) -> Option<Diagnosis> {
    if blank(text) {
        return None;
    }

    if oom().is_match(text) {
        if profile == "apple" {
            return Some(Diagnosis::new(
                "llama.cpp ran out of memory placing the model. On Apple \
                 silicon the GPU and the CPU share the Mac's memory, so \
                 lowering n_gpu_layers saves nothing: it only runs layers \
                 on the CPU, slower, in the same memory. Pick a smaller \
                 quantisation, unload other models, or use a Mac with more \
                 memory.",
            ));
        }
        return Some(Diagnosis::new(
            "llama.cpp ran out of memory placing the model. The weights and \
             KV cache themselves did not fit, so reduce n_gpu_layers to keep \
             some layers on the CPU (slower, but it will run), pick a smaller \
             quantisation, or give the model more or larger GPUs.",
        ));
    }

    if let Some(m) = shard().captures(text) {
        return Some(Diagnosis::new(format!(
            "This GGUF is one part of a multi-part set and llama.cpp was \
             pointed at part {}. Set the model's filename to the \
             FIRST shard (the one ending -00001-of-000NN.gguf); llama.cpp \
             finds the rest itself, provided every shard is in the same \
             directory under its original name.",
            &m[1]
        )));
    }

    if let Some(m) = arch().captures(text) {
        return Some(Diagnosis::new(format!(
            "This build of llama.cpp does not know the model architecture \
             '{}'. The file itself is readable, so this is a \
             version gap rather than a corrupt download: the architecture \
             needs a llama.cpp new enough to have it, and llama.cpp's \
             version is fixed by the warden image.",
            &m[1]
        )));
    }

    if let Some(m) = ctx_cap()
        .captures(text)
        .or_else(|| ctx_train().captures(text))
    {
        // `int()` raising past 4300 digits: `_diagnose_or` falls back.
        let (trained, value) = py_int_text(&m[2])?;
        return Some(Diagnosis {
            message: format!(
                "The requested context is larger than this model was trained \
                 for ({trained} tokens). llama.cpp caps it, and output quality \
                 past the training context is unreliable. Set max_model_len to \
                 {trained} or below."
            ),
            recommended_max_model_len: value,
        });
    }

    if load_fail().is_match(text) {
        return Some(Diagnosis::new(
            "llama.cpp could not load the model file. Check that the pulled \
             .gguf is complete (re-pull if a download was interrupted) and \
             that the row's filename points at a weights file rather than a \
             projector or an imatrix file.",
        ));
    }

    None
}

#[cfg(test)]
mod tests {
    //! `tests/unit/runtime/backends/test_llamacpp_diagnostics.py`'s cases the golden
    //! vectors do not carry.

    use super::*;

    #[test]
    fn oom_is_checked_before_context() {
        let text = "llama_context: n_ctx_seq (8192) > n_ctx_train (4096)\n\
                    ggml_backend_cpu_buffer_type_alloc_buffer: failed to allocate buffer of size 1\n";
        let d = diagnose(text, "linux").unwrap();
        assert_eq!(d.recommended_max_model_len, None);
        assert!(d.message.contains("memory") && d.message.contains("n_gpu_layers"));
        let apple = diagnose(text, "apple").unwrap();
        assert!(apple
            .message
            .contains("lowering n_gpu_layers saves nothing"));
    }

    #[test]
    fn context_recommends_the_training_context() {
        let d = diagnose("n_ctx_seq (8192) > n_ctx_train (0２048)\n", "linux").unwrap();
        assert_eq!(d.recommended_max_model_len, Some(2048));
        assert!(d.message.contains("(2048 tokens)") && d.message.ends_with("to 2048 or below."));
    }

    #[test]
    fn a_generic_load_failure_still_says_something_useful() {
        let d = diagnose(
            "llama_model_load: error loading model: tensor 'blk.0.attn_q.weight' \
             data is not within the file bounds, model is corrupted or incomplete\n",
            "linux",
        )
        .unwrap();
        assert!(d.message.contains("re-pull"));
    }

    #[test]
    fn noise_alone_never_matches() {
        for noise in ["", "\n\n", &"some unrelated line\n".repeat(50)] {
            assert_eq!(diagnose(noise, "linux"), None);
        }
    }

    #[test]
    fn the_vllm_grammar_does_not_claim_llamacpp_logs() {
        let log = "llama_model_load: error loading model: unknown model architecture: 'x'\n";
        assert!(diagnose(log, "linux").is_some());
        assert_eq!(super::super::vllm::diagnose(log), None);
    }
}
