//! The vLLM grammar: a port of `app/runtime/backends/vllm/diagnostics.py`
//! (`diagnose_engine_log`), same rules, same order, same messages.
//!
//! Order: the pre-flight free-memory check (the card was already occupied), then "no
//! available memory for the cache blocks" (weights do not fit; lowering `max_model_len`
//! does not help), then the KV cache / context overflow (with vLLM's own estimate when it
//! printed one), then CUDA OOM, then a genuine `trust_remote_code` requirement (prose
//! only, never the config echo).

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

// Variant 0: single line, bounded gap, so an INFO line cannot pair with a far sentence.
rx!(
    free_mem_preflight,
    concat!(
        r"free{S}+memory{S}+on{S}+device{S}+({NS}+?){S}*",
        r"\({S}*([\d.]+){S}*/{S}*([\d.]+){S}*GiB{S}*\)",
        r"[^\n]{0,80}?less{S}+than{S}+desired",
    )
);
rx!(
    free_mem_desired,
    concat!(
        r"less{S}+than{S}+desired{S}+GPU{S}+memory{S}+utilization{S}*",
        r"\({S}*([\d.]+){S}*,{S}*([\d.]+){S}*GiB{S}*\)",
    )
);
rx!(
    no_cache_blocks,
    r"no{S}+available{S}+memory{S}+for{S}+the{S}+cache{S}+blocks"
);
rx!(max_seq_len, r"max{S}+seq{S}+len");
rx!(kv_cache, r"kv{S}+cache");
rx!(
    decrease_maxlen,
    r"(decreas|lower|reduc){W}*{S}+`?max_model_len"
);
rx!(
    estimated_max_len,
    r"estimated{S}+maximum{S}+model{S}+length{S}+is{S}+(\d+)"
);
rx!(model_seq_len, r"max{S}+seq{S}+len{S}*\((\d+)\)");
rx!(
    kv_needed_gib,
    r"([\d.]+){S}*GiB{S}+KV{S}+cache{S}+is{S}+needed"
);
rx!(
    kv_avail_gib,
    r"available{S}+KV{S}+cache{S}+memory{S}*\(([\d.]+){S}*GiB\)"
);
rx!(cuda_oom, r"(cuda out of memory|outofmemoryerror)");
rx!(
    trust_remote_code,
    concat!(
        r"requires you to execute",
        r"|requires you to load",
        r"|set the option{S}+`?trust_remote_code`?{S}*={S}*True",
        r"|--trust-remote-code",
    )
);

/// `diagnose_engine_log`.
pub fn diagnose(text: &str) -> Option<Diagnosis> {
    if blank(text) {
        return None;
    }

    if let Some(m) = free_mem_preflight().captures(text) {
        let mut msg = format!(
            "Not enough free VRAM on {} to start: {} GiB free of {} GiB",
            &m[1], &m[2], &m[3]
        );
        if let Some(d) = free_mem_desired().captures(text) {
            msg.push_str(&format!(
                ", but this model asks for {} GiB (gpu_memory_utilization {})",
                &d[2], &d[1]
            ));
        }
        msg.push_str(
            ". Something else is holding the card — free it, pick another GPU, \
             or lower gpu_memory_utilization.",
        );
        return Some(Diagnosis::new(msg));
    }

    if no_cache_blocks().is_match(text) {
        return Some(Diagnosis::new(
            "GPU has no room for the KV cache after loading the weights — \
             the model is too large for the selected GPU(s) at this \
             gpu_memory_utilization. Use more/larger GPUs or raise \
             gpu_memory_utilization.",
        ));
    }

    let has_max_seq = max_seq_len().is_match(text);
    let has_kv_cache = kv_cache().is_match(text);
    let has_decrease = decrease_maxlen().is_match(text);
    if (has_max_seq && has_kv_cache) || has_decrease {
        let recommended = match estimated_max_len().captures(text) {
            // `int()` raising past 4300 digits: `_diagnose_or` falls back.
            Some(m) => Some(py_int_text(&m[1])?),
            None => None,
        };
        if let Some((rec_text, rec)) = recommended {
            let model_len = model_seq_len().captures(text);
            let kv_needed = kv_needed_gib().captures(text);
            let kv_avail = kv_avail_gib().captures(text);
            let mut msg = String::from("Context too long for GPU memory:");
            match (&model_len, &kv_needed) {
                (Some(l), Some(k)) => msg.push_str(&format!(
                    " model wants {} tokens (needs {} GiB KV cache)",
                    &l[1], &k[1]
                )),
                (Some(l), None) => msg.push_str(&format!(" model wants {} tokens", &l[1])),
                _ => {}
            }
            match &kv_avail {
                Some(a) => msg.push_str(&format!(" but only {} GiB is available.", &a[1])),
                None => msg.push('.'),
            }
            msg.push_str(&format!(
                " vLLM estimates the max workable context here is {rec_text} \
                 — set max_model_len <= {rec_text}, or raise gpu_memory_utilization."
            ));
            return Some(Diagnosis {
                message: msg,
                recommended_max_model_len: rec,
            });
        }
        return Some(Diagnosis::new(
            "KV cache too small for the requested context. Lower \
             max_model_len or raise gpu_memory_utilization for the selected \
             GPU(s).",
        ));
    }

    if cuda_oom().is_match(text) {
        return Some(Diagnosis::new(
            "GPU ran out of memory loading the model. Use fewer/larger GPUs, \
             lower gpu_memory_utilization, or reduce max_model_len.",
        ));
    }

    if trust_remote_code().is_match(text) {
        return Some(Diagnosis::new(
            "This model requires trust_remote_code to load. Add \
             \"--trust-remote-code\" to this model's extra_args, then retry \
             — the model's trust_remote_code setting is not passed to the \
             engine. Only do this for repos you trust: it makes the engine \
             execute code from the model repo.",
        ));
    }

    None
}

#[cfg(test)]
mod tests {
    //! `tests/unit/runtime/test_log_diagnostics.py`'s cases the golden vectors do not carry.

    use super::*;

    const KV_OVERFLOW: &str =
        "ValueError: To serve at least one request with the models's max seq len \
        (262144), (16.0 GiB KV cache is needed, which is larger than the available \
        KV cache memory (9.6 GiB). Based on the available memory, the estimated \
        maximum model length is 157216. Try increasing `gpu_memory_utilization` or \
        decreasing `max_model_len` when initializing the engine. See \
        https://docs.vllm.ai/en/latest/configuration/conserving_memory/ for more details.";

    const TRUST: &str = "ValueError: Loading this model requires you to execute the configuration \
        file in that repo on your local machine. Make sure you have read the code \
        there to avoid malicious use, then set the option `trust_remote_code=True` \
        to remove this error.\n";

    const CONFIG_ECHO: &str =
        "INFO 08-18 11:09:32 [core.py:116] Initializing a V1 LLM engine (v0.26.0) \
        with config: model='Qwen/Qwen3.8-27B-FP8', tokenizer_mode=auto, \
        revision=main, trust_remote_code=False, dtype=torch.bfloat16, \
        max_seq_len=262144, tensor_parallel_size=4, enforce_eager=False\n";

    const PREFLIGHT: &str = "(EngineCore pid=640064) ERROR 09-06 17:03:09 [core.py:1330] \
        ValueError: Free memory on device cuda:0 (1.65/15.6 GiB) on startup is \
        less than desired GPU memory utilization (0.13, 2.03 GiB). Decrease GPU \
        memory utilization or reduce GPU memory used by other processes.\n";

    #[test]
    fn kv_overflow_uses_the_vllm_estimate() {
        let d = diagnose(KV_OVERFLOW).unwrap();
        assert_eq!(d.recommended_max_model_len, Some(157_216));
        assert_eq!(
            d.message,
            "Context too long for GPU memory: model wants 262144 tokens (needs 16.0 GiB KV \
             cache) but only 9.6 GiB is available. vLLM estimates the max workable context \
             here is 157216 — set max_model_len <= 157216, or raise gpu_memory_utilization."
        );
    }

    #[test]
    fn kv_overflow_case_insensitive_and_unicode_digits() {
        let text = "Error: Model's MAX SEQ LEN exceeds the KV CACHE capacity. The \
                    estimated maximum model length is 9000. Decrease max_model_len.";
        assert_eq!(
            diagnose(text).unwrap().recommended_max_model_len,
            Some(9000)
        );
        // `\d` takes any Nd digit and `int()` reads it; the message prints `str(int)`.
        let d = diagnose("max seq len KV cache estimated maximum model length is ٠٩٠٠٠").unwrap();
        assert_eq!(d.recommended_max_model_len, Some(9000));
        assert!(d
            .message
            .contains("context here is 9000 — set max_model_len <= 9000,"));
        // Python's dotless ı under re.IGNORECASE.
        let d = diagnose("max seq len KV cache estımated maxımum model length ıs 12").unwrap();
        assert_eq!(d.recommended_max_model_len, Some(12));
    }

    #[test]
    fn no_cache_blocks_never_suggests_max_model_len() {
        let text = "INFO Available KV cache memory: -1.06 GiB\n\
                    ValueError: No available memory for the cache blocks. Try increasing \
                    `gpu_memory_utilization`.";
        let d = diagnose(text).unwrap();
        assert_eq!(d.recommended_max_model_len, None);
        assert!(!d.message.contains("max_model_len"));
    }

    #[test]
    fn oom_and_trust_remote_code() {
        let oom = diagnose("RuntimeError: OutOfMemoryError raised during weight allocation");
        assert!(oom.unwrap().message.contains("out of memory"));
        let d = diagnose(TRUST).unwrap();
        assert!(d.message.contains("--trust-remote-code") && d.message.contains("extra_args"));
        assert_eq!(diagnose(CONFIG_ECHO), None);
        assert_eq!(
            diagnose(&CONFIG_ECHO.replace("trust_remote_code=False", "trust_remote_code=True")),
            None
        );
        assert!(diagnose(&format!("{CONFIG_ECHO}{TRUST}")).is_some());
        let hang = "ERROR 08-18 13:11:56 [dump_input.py:72] Dumping input data for V1 LLM \
                    engine (v0.26.0) with config: model='Qwen/Qwen3.8-27B-FP8', \
                    trust_remote_code=False, tensor_parallel_size=4\n\
                    ERROR 08-18 13:11:56 [core.py:1332] TimeoutError: RPC call timed out.\n";
        assert_eq!(diagnose(hang), None);
    }

    #[test]
    fn preflight() {
        let d = diagnose(PREFLIGHT).unwrap();
        assert_eq!(
            d.message,
            "Not enough free VRAM on cuda:0 to start: 1.65 GiB free of 15.6 GiB, but this \
             model asks for 2.03 GiB (gpu_memory_utilization 0.13). Something else is \
             holding the card — free it, pick another GPU, or lower gpu_memory_utilization."
        );
        let drift = "ValueError: FREE MEMORY ON DEVICE cuda:1 ( 0.4 / 24.0 GiB ) is less \
                     than desired GPU memory utilization (0.90, 21.6 GiB).\n";
        assert!(diagnose(drift)
            .unwrap()
            .message
            .contains("cuda:1 to start: 0.4 GiB"));
        let half = "ValueError: Free memory on device cuda:0 (1.65/15.6 GiB) on startup \
                    is less than desired.\n";
        assert!(diagnose(half)
            .unwrap()
            .message
            .contains("1.65 GiB free of 15.6 GiB."));
        let apart = format!(
            "INFO Free memory on device cuda:0 (14.9/15.6 GiB)\n{}\
             ValueError: something is less than desired somewhere else\n",
            "INFO warming up\n".repeat(40)
        );
        assert_eq!(diagnose(&apart), None);
        let both = format!("{PREFLIGHT}torch.OutOfMemoryError: CUDA out of memory.\n");
        assert!(diagnose(&both).unwrap().message.contains("cuda:0"));
    }

    #[test]
    fn blank_and_unrelated() {
        assert_eq!(diagnose(""), None);
        assert_eq!(diagnose("   \n  \x1c"), None);
        assert_eq!(
            diagnose("INFO api_server.py:1 Started server process\nINFO Uvicorn running\n"),
            None
        );
    }
}
