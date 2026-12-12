//! The engine environment's shape, checked where a spawn is received: every key a plain
//! environment variable name (`[A-Za-z_][A-Za-z0-9_]*`) and no value holding a NUL.
//!
//! The environment reaches the engine as `KEY=value` entries (a container's `Env`, or a
//! child's environment block), so a key carrying its own `=` or a line break would not be
//! the variable it names. The app checks the same rule before it sends a load; this is
//! the second check, in front of the internal routes that start an engine
//! (`POST {PREFIX}/engines` and `POST {PREFIX}/models/{id}/load`), wired by
//! [`crate::internal::internal_router`].

use serde_json::{Map, Value};

use crate::internal::PREFIX;

/// Whether `key` is a plain environment variable name.
pub fn env_name_ok(key: &str) -> bool {
    let mut chars = key.chars();
    match chars.next() {
        Some(c) if c.is_ascii_alphabetic() || c == '_' => {}
        _ => return false,
    }
    chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

/// The refusal for an environment that is not plain `NAME=value` entries, naming the
/// first key at fault (escaped).
pub fn check_env(env: &Map<String, Value>) -> Result<(), String> {
    for (key, value) in env {
        if !env_name_ok(key) {
            return Err(format!(
                "env key {key:?} is not a valid environment variable name"
            ));
        }
        if value.as_str().is_some_and(|v| v.contains('\0')) {
            return Err(format!("env value of {key:?} contains a NUL character"));
        }
    }
    Ok(())
}

/// Where the engine environment sits in a request to `path`: `["env"]` for a spawn,
/// `["spawn", "env"]` for a model load; `None` for every other path.
pub fn env_pointer(path: &str) -> Option<&'static str> {
    let rest = path.strip_prefix(PREFIX)?;
    if rest == "/engines" {
        return Some("/env");
    }
    let id = rest.strip_prefix("/models/")?.strip_suffix("/load")?;
    (!id.is_empty() && !id.contains('/')).then_some("/spawn/env")
}

/// Checks the environment in a request body to `path`. A body that is not JSON, or has
/// no environment object where `path` puts it, passes: the route refuses its own shape.
pub fn check_body(path: &str, body: &[u8]) -> Result<(), String> {
    let Some(pointer) = env_pointer(path) else {
        return Ok(());
    };
    let Ok(value) = serde_json::from_slice::<Value>(body) else {
        return Ok(());
    };
    match value.pointer(pointer).and_then(Value::as_object) {
        Some(env) => check_env(env),
        None => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn names_are_ascii_identifiers() {
        for ok in ["A", "_", "NCCL_DEBUG", "a1", "_X_9"] {
            assert!(env_name_ok(ok), "{ok}");
        }
        for bad in [
            "",
            "1A",
            "VLLM_PLUGINS=a,",
            "A\nB",
            "A\0",
            "Ä",
            "NCCL_DÉBUG",
            "A B",
            "A-B",
        ] {
            assert!(!env_name_ok(bad), "{bad:?}");
        }
    }

    #[test]
    fn a_bad_key_or_a_nul_value_is_refused_and_named_escaped() {
        let env = |k: &str, v: &str| json!({ "NCCL_DEBUG": "INFO", k: v });
        let refused = |v: Value| check_env(v.as_object().unwrap()).unwrap_err();
        assert_eq!(
            refused(env("VLLM_PLUGINS=a,", "x")),
            r#"env key "VLLM_PLUGINS=a," is not a valid environment variable name"#
        );
        assert!(refused(env("A\nB", "1")).contains(r#""A\nB""#));
        assert!(refused(env("A\0", "1")).contains(r#""A\0""#));
        assert!(refused(env("9X", "1")).contains(r#""9X""#));
        assert!(refused(env("", "1")).contains(r#""""#));
        assert!(refused(env("É", "1")).contains("not a valid"));
        assert_eq!(
            refused(env("OK", "a\0b")),
            r#"env value of "OK" contains a NUL character"#
        );
        assert!(check_env(env("OK", "a=b\nc").as_object().unwrap()).is_ok());
    }

    #[test]
    fn the_spawn_and_load_routes_are_checked_and_no_other() {
        assert_eq!(env_pointer(&format!("{PREFIX}/engines")), Some("/env"));
        assert_eq!(
            env_pointer(&format!("{PREFIX}/models/m1/load")),
            Some("/spawn/env")
        );
        for other in [
            format!("{PREFIX}/engines/r1/terminate"),
            format!("{PREFIX}/models/m1/load-end"),
            format!("{PREFIX}/models//load"),
            format!("{PREFIX}/models/a/b/load"),
            format!("{PREFIX}/modules/x/plan"),
            "/engines".to_string(),
        ] {
            assert_eq!(env_pointer(&other), None, "{other}");
        }
    }

    #[test]
    fn bodies_are_read_where_the_route_puts_the_env() {
        let spawn = json!({"env": {"A=B": "1"}}).to_string();
        let load = json!({"spawn": {"env": {"A=B": "1"}}}).to_string();
        let engines = format!("{PREFIX}/engines");
        let models = format!("{PREFIX}/models/m1/load");
        assert!(check_body(&engines, spawn.as_bytes()).is_err());
        assert!(check_body(&models, load.as_bytes()).is_err());
        // The other route's shape, a non-JSON body, or no env: the route's own business.
        assert!(check_body(&engines, load.as_bytes()).is_ok());
        assert!(check_body(&engines, b"not json").is_ok());
        assert!(check_body(&models, br#"{"spawn": {}}"#).is_ok());
        assert!(check_body(&format!("{PREFIX}/ports/release"), spawn.as_bytes()).is_ok());
    }
}
