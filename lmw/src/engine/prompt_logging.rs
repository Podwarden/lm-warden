//! Engine logs and prompt text under a memory-only Lens policy: the spawn backstop.
//!
//! Under memory-only no prompt text may reach disk, and an engine's log is on disk. The app
//! starts the built-in engines with request logging off and refuses a setting that turns it
//! back on (app/runtime/backends/prompt_logging.py); this check refuses the same set at spawn,
//! for every driver and launch path (the app's argv, a module's rendered argv, the local and
//! the docker driver). [`EngineTable::with_prompt_logging_refused`] applies it. Both sides read
//! the same cases (tests/fixtures/prompt_logging/cases.json).
//!
//! The argv's engine kind is not known here, so every rule applies to every argv (on a
//! memory-only edition this may over-refuse a module engine's own flag, never under-refuse).
//! vLLM's flags count from their dashes and three characters as an argparse abbreviation (vLLM
//! keeps `allow_abbrev`), with `_` read as `-` and a dotted key (`--flag.x`) as the flag;
//! llama.cpp's match whole (its parser does not abbreviate). The texts are the app's
//! `ENGINE_LOGGING_REFUSED` and `SETTINGS_FILE_REFUSED`. The llama.cpp lists were verified at
//! b12644, as the app's module doc says (no server `--verbose-prompt`, env `LLAMA_ARG_LOG_*`
//! only).
//!
//! [`EngineTable::with_prompt_logging_refused`]: super::table::EngineTable::with_prompt_logging_refused

use std::collections::BTreeMap;

/// Which refusal text a rule gives.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Text {
    /// The app's `ENGINE_LOGGING_REFUSED`.
    Logging,
    /// The app's `SETTINGS_FILE_REFUSED`: settings that cannot be checked.
    Settings,
}

/// vLLM flags refused with any value: request/output logging, `--log-config-file` (the
/// command-line twin of `VLLM_LOGGING_CONFIG_PATH`), and `--config` / `--logging-config`, whose
/// settings (a YAML file, a JSON `LoggingConfig`) cannot be checked.
const VLLM_FLAGS: [(&str, Text); 5] = [
    ("--enable-log-requests", Text::Logging),
    ("--enable-log-outputs", Text::Logging),
    ("--log-config-file", Text::Logging),
    ("--config", Text::Settings),
    ("--logging-config", Text::Settings),
];
/// vLLM flags refused unless their value is a quiet level (v0.32.0's `--log-level`).
const VLLM_LEVEL_FLAGS: [&str; 1] = ["--log-level"];
/// The shortest abbreviation of a vLLM flag that counts as it: `--` and three characters.
const MIN_PREFIX: usize = 5;
/// llama.cpp flags that log every message (prompts included) or write prompts to files.
const LLAMACPP_FLAGS: [&str; 4] = ["-v", "--verbose", "--log-verbose", "--log-prompts-dir"];
/// llama.cpp's verbosity threshold flags: a value above [`LLAMACPP_MAX_VERBOSITY`] (INFO), or
/// one that is not an integer, is refused.
const LLAMACPP_VERBOSITY_FLAGS: [&str; 3] = ["-lv", "--verbosity", "--log-verbosity"];
const LLAMACPP_MAX_VERBOSITY: i64 = 3;
/// llama.cpp's environment twins of its log flags, refused with any value.
const LLAMACPP_ENV_PREFIX: &str = "LLAMA_ARG_LOG_";
/// Logging level names that log no prompt text; numbers count from 20 (INFO).
const VLLM_QUIET_LEVELS: [&str; 6] = ["INFO", "WARNING", "WARN", "ERROR", "CRITICAL", "FATAL"];
const VLLM_MIN_LEVEL: i64 = 20;
/// `VLLM_DEBUG_LOG_API_SERVER_RESPONSE` values that leave it off.
const FALSY: [&str; 5] = ["", "0", "false", "no", "off"];
/// vLLM keys refused with any value.
const VLLM_ENV_ANY: [&str; 2] = ["VLLM_LOGGING_CONFIG_PATH", "VLLM_DEBUG_DUMP_PATH"];

/// Where a refused argv token came from, as the texts' `{field}`. The app refuses a model's
/// own `extra_args` first, so a token that reaches this backstop is often rendered from an
/// engine module's command template (or its settings): the text names both.
const ARGV_SOURCE: &str = "extra_args or its engine module's command template";
/// Where a refused env entry came from, as the texts' `{field}`; see [`ARGV_SOURCE`].
const ENV_SOURCE: &str = "extra_env or its engine module's environment";

fn refused(text: Text, what: &str, field: &str) -> String {
    match text {
        Text::Logging => format!(
            "{what} is not allowed in this edition: it makes the engine write prompt text to \
             its log; remove it from the model's {field}"
        ),
        Text::Settings => format!(
            "{what} is not allowed in this edition: settings given this way cannot be checked \
             for prompt logging; pass each one as its own flag in the model's {field} instead"
        ),
    }
}

/// An ASCII integer (`-?[0-9]+`), as the app reads one; None for anything else.
fn integer(v: &str) -> Option<i64> {
    let digits = v.strip_prefix('-').unwrap_or(v);
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    v.parse().ok()
}

/// The option name of a token: no `=value`, and for a `--` option `_` read as `-`.
fn option_name(tok: &str) -> &str {
    tok.split('=').next().unwrap_or(tok)
}

/// The vLLM long name a token reaches: no `=value`, no `.key`, `_` read as `-`. None for a
/// token that is not a `--` option.
fn vllm_name(tok: &str) -> Option<String> {
    let name = option_name(tok);
    name.starts_with("--")
        .then(|| name.split('.').next().unwrap_or(name).replace('_', "-"))
}

/// The llama.cpp name of a token: `_` read as `-` in a `--` option.
fn llamacpp_name(tok: &str) -> String {
    let name = option_name(tok);
    if name.starts_with("--") {
        name.replace('_', "-")
    } else {
        name.to_string()
    }
}

fn reaches(name: Option<&str>, full: &str) -> bool {
    name.is_some_and(|n| n.len() >= MIN_PREFIX && full.starts_with(n))
}

/// Whether a logging level logs below INFO or is not one vLLM knows (a missing one counts).
fn level_refused(value: Option<&str>) -> bool {
    let Some(v) = value.map(str::trim) else {
        return true;
    };
    match integer(v) {
        Some(n) => n < VLLM_MIN_LEVEL,
        None => !VLLM_QUIET_LEVELS.contains(&v.to_ascii_uppercase().as_str()),
    }
}

fn verbosity_refused(value: Option<&str>) -> bool {
    value
        .and_then(integer)
        .is_none_or(|n| n > LLAMACPP_MAX_VERBOSITY)
}

/// The value of the option at `argv[i]`: after its `=`, else the next token.
fn value_of(argv: &[String], i: usize) -> Option<&str> {
    match argv[i].split_once('=') {
        Some((_, v)) => Some(v),
        None => argv.get(i + 1).map(String::as_str),
    }
}

fn argv_refusal(argv: &[String]) -> Option<(Text, &str)> {
    for (i, tok) in argv.iter().enumerate() {
        let vllm = vllm_name(tok);
        let vllm = vllm.as_deref();
        if let Some((_, text)) = VLLM_FLAGS.iter().find(|(f, _)| reaches(vllm, f)) {
            return Some((*text, tok));
        }
        if VLLM_LEVEL_FLAGS.iter().any(|f| reaches(vllm, f)) && level_refused(value_of(argv, i)) {
            return Some((Text::Logging, tok));
        }
        let llama = llamacpp_name(tok);
        if LLAMACPP_FLAGS.contains(&llama.as_str())
            || (LLAMACPP_VERBOSITY_FLAGS.contains(&llama.as_str())
                && verbosity_refused(value_of(argv, i)))
        {
            return Some((Text::Logging, tok));
        }
    }
    None
}

/// Whether the environment entry `key=value` makes the engine log prompt text. Keys match
/// case-insensitively, values as the engine reads them.
fn env_refused(key: &str, value: &str) -> bool {
    let k = key.to_ascii_uppercase();
    let v = value.trim();
    match k.as_str() {
        "VLLM_LOGGING_LEVEL" => level_refused(Some(v)),
        "VLLM_DEBUG_LOG_API_SERVER_RESPONSE" => !FALSY.contains(&v.to_ascii_lowercase().as_str()),
        _ => VLLM_ENV_ANY.contains(&k.as_str()) || k.starts_with(LLAMACPP_ENV_PREFIX),
    }
}

fn refusal_in<'a>(
    argv: &[String],
    env: impl IntoIterator<Item = (&'a str, &'a str)>,
) -> Option<String> {
    if let Some((text, tok)) = argv_refusal(argv) {
        return Some(refused(text, tok, ARGV_SOURCE));
    }
    env.into_iter()
        .find(|(k, v)| env_refused(k, v))
        .map(|(k, _)| refused(Text::Logging, k, ENV_SOURCE))
}

/// Under a memory-only policy: why this engine may not start (the same text as Python's
/// ENGINE_LOGGING_REFUSED, or SETTINGS_FILE_REFUSED for a settings file), else None. The
/// argv's engine kind is not known here, so the vLLM and llama.cpp rules all apply: vLLM
/// --enable-log-requests, --enable-log-outputs, --log-config-file, --config, --logging-config
/// (abbreviations included) and --log-level below INFO; llama.cpp -v, --verbose,
/// --log-verbose, --log-prompts-dir and -lv/--verbosity/--log-verbosity above 3; the vLLM
/// logging env keys and llama.cpp's LLAMA_ARG_LOG_*.
pub fn refusal(argv: &[String], env: &[(String, String)]) -> Option<String> {
    refusal_in(argv, env.iter().map(|(k, v)| (k.as_str(), v.as_str())))
}

/// [`refusal`] for a local spawn, whose env is a map.
pub fn refusal_for_map(argv: &[String], env: &BTreeMap<String, String>) -> Option<String> {
    refusal_in(argv, env.iter().map(|(k, v)| (k.as_str(), v.as_str())))
}

/// [`refusal`] for a docker spawn: the driver shell-splits `argv[0]` into the container's
/// entrypoint, so the check runs on the split argv. An `argv[0]` that cannot be split is
/// checked as one token (the container is never created then).
pub fn refusal_for_docker(argv: &[String], env: &[(String, String)]) -> Option<String> {
    let Some((first, rest)) = argv.split_first() else {
        return refusal(argv, env);
    };
    match shell_words::split(first) {
        Ok(mut split) => {
            split.extend(rest.iter().cloned());
            refusal(&split, env)
        }
        Err(_) => refusal(argv, env),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    /// The cases the app's tests read too (tests/unit/runtime/test_prompt_logging.py).
    const CASES: &str = include_str!("../../../tests/fixtures/prompt_logging/cases.json");

    fn cases() -> Value {
        serde_json::from_str(CASES).unwrap()
    }

    fn strings(v: &Value) -> Vec<String> {
        v.as_array()
            .unwrap()
            .iter()
            .map(|s| s.as_str().unwrap().to_string())
            .collect()
    }

    fn pairs(v: &Value) -> Vec<(String, String)> {
        v.as_object()
            .unwrap()
            .iter()
            .map(|(k, v)| (k.clone(), v.as_str().unwrap().to_string()))
            .collect()
    }

    fn argv(a: &[&str]) -> Vec<String> {
        a.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn the_shared_texts_are_the_apps() {
        let c = cases();
        let fill = |t: &str| {
            c["texts"][t]
                .as_str()
                .unwrap()
                .replace("{what}", "W")
                .replace("{field}", "F")
        };
        assert_eq!(refused(Text::Logging, "W", "F"), fill("logging"));
        assert_eq!(refused(Text::Settings, "W", "F"), fill("settings"));
    }

    /// Every refused case of the shared list, with the app's text, whatever the engine: the
    /// case's args after a real argv head, and its env.
    #[test]
    fn refuses_the_long_flags_and_env() {
        let c = cases();
        let refused_cases = c["refused"].as_array().unwrap();
        assert!(refused_cases.len() > 40);
        for case in refused_cases {
            let mut full = argv(&["vllm", "serve", "m", "--port", "1"]);
            full.extend(strings(&case["args"]));
            let text = match case["text"].as_str().unwrap() {
                "logging" => Text::Logging,
                "settings" => Text::Settings,
                other => panic!("{other}"),
            };
            // The shared cases name the app's fields; lmw names where the token may come from.
            let field = match case["field"].as_str().unwrap() {
                "extra_args" => ARGV_SOURCE,
                "extra_env" => ENV_SOURCE,
                other => panic!("{other}"),
            };
            let expected = refused(text, case["what"].as_str().unwrap(), field);
            assert_eq!(
                refusal(&full, &pairs(&case["env"])),
                Some(expected),
                "{case}"
            );
        }
    }

    #[test]
    fn the_text_names_where_the_setting_comes_from() {
        let why = refusal(&argv(&["engine", "--verbose"]), &[]).unwrap();
        assert!(
            why.ends_with(
                "remove it from the model's extra_args or its engine module's command template"
            ),
            "{why}"
        );
        let env = [("VLLM_LOGGING_LEVEL".to_string(), "DEBUG".to_string())];
        let why = refusal(&argv(&["engine"]), &env).unwrap();
        assert!(
            why.ends_with(
                "remove it from the model's extra_env or its engine module's environment"
            ),
            "{why}"
        );
    }

    #[test]
    fn allows_the_shared_quiet_cases() {
        for case in cases()["allowed"].as_array().unwrap() {
            let mut full = argv(&["vllm", "serve", "m", "--port", "1"]);
            full.extend(strings(&case["args"]));
            assert_eq!(refusal(&full, &pairs(&case["env"])), None, "{case}");
        }
    }

    #[test]
    fn allows_quiet_argv() {
        for a in [
            &[
                "vllm",
                "serve",
                "m",
                "--port",
                "1",
                "--no-enable-log-requests",
            ][..],
            &[
                "llama-server",
                "--log-verbosity",
                "3",
                "--log-colors",
                "off",
            ],
            &[
                "vllm",
                "serve",
                "m",
                "--disable-log-requests",
                "--config-format",
                "auto",
            ],
        ] {
            assert_eq!(refusal(&argv(a), &[]), None, "{a:?}");
        }
    }

    #[test]
    fn the_map_adapter_checks_the_env() {
        let mut m = BTreeMap::new();
        m.insert("VLLM_LOGGING_LEVEL".to_string(), "DEBUG".to_string());
        assert_eq!(
            refusal_for_map(&argv(&["vllm"]), &m),
            Some(refused(Text::Logging, "VLLM_LOGGING_LEVEL", ENV_SOURCE))
        );
        m.insert("VLLM_LOGGING_LEVEL".to_string(), "INFO".to_string());
        assert_eq!(refusal_for_map(&argv(&["vllm"]), &m), None);
    }

    #[test]
    fn the_docker_check_looks_inside_the_split_entrypoint() {
        let a = argv(&["vllm serve --enable-log-requests", "m"]);
        // As one token it is no option at all; the driver splits it into the entrypoint.
        assert_eq!(refusal(&a, &[]), None);
        assert_eq!(
            refusal_for_docker(&a, &[]),
            Some(refused(Text::Logging, "--enable-log-requests", ARGV_SOURCE))
        );
        let quoted = argv(&["sh -c 'exec vllm serve' --config=/c.yaml"]);
        assert_eq!(
            refusal_for_docker(&quoted, &[]),
            Some(refused(Text::Settings, "--config=/c.yaml", ARGV_SOURCE))
        );
        assert_eq!(refusal_for_docker(&argv(&["vllm serve", "m"]), &[]), None);
        // An entrypoint that cannot be split is checked whole.
        assert_eq!(
            refusal_for_docker(&argv(&["'unclosed", "--verbose"]), &[]),
            Some(refused(Text::Logging, "--verbose", ARGV_SOURCE))
        );
        assert_eq!(refusal_for_docker(&[], &[]), None);
    }
}
