//! Validation of per-model engine settings against a manifest's declared specs.

use serde_json::{Map, Value};

use super::manifest::{SettingKind, SettingSpec, RESERVED_SETTINGS};

/// The longest string setting value, in characters.
pub const MAX_STRING_LEN: usize = 256;

/// A string setting value (or default): at most [`MAX_STRING_LEN`] characters, no control
/// characters. It ends up in an engine's argv or environment.
pub fn check_string(s: &str) -> Result<(), String> {
    if s.chars().count() > MAX_STRING_LEN {
        return Err(format!("longer than {MAX_STRING_LEN} characters"));
    }
    if s.chars().any(char::is_control) {
        return Err("control characters are not allowed".into());
    }
    Ok(())
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SettingError {
    pub name: String,
    pub reason: String,
}

/// Validates engine settings and returns them with defaults filled in. Reserved names
/// (filled from the model row) are refused here; unset settings without a default are omitted.
pub fn validate_settings(
    specs: &[SettingSpec],
    values: &Map<String, Value>,
) -> Result<Map<String, Value>, Vec<SettingError>> {
    let mut errors = Vec::new();
    let mut out = Map::new();
    for key in values.keys() {
        let reason = if RESERVED_SETTINGS.contains(&key.as_str()) {
            "reserved setting"
        } else if !specs.iter().any(|s| &s.name == key) {
            "unknown setting"
        } else {
            continue;
        };
        errors.push(SettingError {
            name: key.clone(),
            reason: reason.into(),
        });
    }
    for spec in specs {
        match values.get(&spec.name) {
            Some(v) if !v.is_null() => match check(spec, v) {
                Ok(()) => {
                    out.insert(spec.name.clone(), v.clone());
                }
                Err(reason) => errors.push(SettingError {
                    name: spec.name.clone(),
                    reason,
                }),
            },
            _ => {
                if let Some(d) = spec.default.as_ref().and_then(default_json) {
                    out.insert(spec.name.clone(), d);
                }
            }
        }
    }
    if errors.is_empty() {
        Ok(out)
    } else {
        Err(errors)
    }
}

pub(super) fn default_json(v: &toml::Value) -> Option<Value> {
    match v {
        toml::Value::String(s) => Some(Value::String(s.clone())),
        toml::Value::Integer(i) => Some(Value::from(*i)),
        toml::Value::Float(f) => serde_json::Number::from_f64(*f).map(Value::Number),
        toml::Value::Boolean(b) => Some(Value::Bool(*b)),
        _ => None,
    }
}

fn check(spec: &SettingSpec, v: &Value) -> Result<(), String> {
    match spec.kind {
        SettingKind::Int => {
            if !(v.is_i64() || v.is_u64()) {
                return Err("expected integer".into());
            }
            check_range(spec, v.as_f64().unwrap_or_default())
        }
        SettingKind::Float => match v.as_f64() {
            Some(x) if v.is_number() => check_range(spec, x),
            _ => Err("expected number".into()),
        },
        SettingKind::Bool => v
            .is_boolean()
            .then_some(())
            .ok_or("expected boolean".into()),
        SettingKind::String => match v.as_str() {
            Some(s) => check_string(s),
            None => Err("expected string".into()),
        },
        SettingKind::Enum => {
            let Some(s) = v.as_str() else {
                return Err("expected string".into());
            };
            let choices = spec.choices.as_deref().unwrap_or_default();
            if choices.iter().any(|c| c == s) {
                Ok(())
            } else {
                Err(format!("not one of: {}", choices.join(", ")))
            }
        }
    }
}

fn check_range(spec: &SettingSpec, x: f64) -> Result<(), String> {
    if let Some(min) = spec.min {
        if x < min {
            return Err(format!("below minimum {min}"));
        }
    }
    if let Some(max) = spec.max {
        if x > max {
            return Err(format!("above maximum {max}"));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn specs() -> Vec<SettingSpec> {
        vec![
            SettingSpec {
                name: "slots".into(),
                kind: SettingKind::Int,
                default: Some(toml::Value::Integer(8)),
                min: Some(1.0),
                max: Some(64.0),
                choices: None,
                help: String::new(),
            },
            SettingSpec {
                name: "opt".into(),
                kind: SettingKind::String,
                default: None,
                min: None,
                max: None,
                choices: None,
                help: String::new(),
            },
            SettingSpec {
                name: "dtype".into(),
                kind: SettingKind::Enum,
                default: None,
                min: None,
                max: None,
                choices: Some(vec!["fp16".into(), "fp8".into()]),
                help: String::new(),
            },
        ]
    }

    fn map(v: Value) -> Map<String, Value> {
        v.as_object().unwrap().clone()
    }

    fn one_err(v: Value) -> SettingError {
        let mut e = validate_settings(&specs(), &map(v)).unwrap_err();
        assert_eq!(e.len(), 1);
        e.remove(0)
    }

    #[test]
    fn validate_fills_defaults() {
        let out = validate_settings(&specs(), &map(json!({}))).unwrap();
        assert_eq!(Value::Object(out), json!({"slots": 8}));
    }

    #[test]
    fn validate_keeps_given_values() {
        let out = validate_settings(&specs(), &map(json!({"slots": 3, "dtype": "fp8"}))).unwrap();
        assert_eq!(Value::Object(out), json!({"slots": 3, "dtype": "fp8"}));
    }

    #[test]
    fn validate_refuses_unknown_key() {
        let e = one_err(json!({"nope": 1}));
        assert_eq!(
            (e.name.as_str(), e.reason.as_str()),
            ("nope", "unknown setting")
        );
    }

    #[test]
    fn validate_refuses_reserved_key() {
        let e = one_err(json!({"tensor_parallel_size": 2}));
        assert_eq!(e.reason, "reserved setting");
    }

    #[test]
    fn validate_refuses_wrong_type() {
        assert_eq!(one_err(json!({"slots": "8"})).reason, "expected integer");
        assert_eq!(one_err(json!({"slots": 1.5})).reason, "expected integer");
    }

    #[test]
    fn validate_refuses_out_of_range() {
        assert_eq!(one_err(json!({"slots": 0})).reason, "below minimum 1");
        assert_eq!(one_err(json!({"slots": 65})).reason, "above maximum 64");
    }

    #[test]
    fn validate_refuses_enum_outside_choices() {
        let e = one_err(json!({"dtype": "int4"}));
        assert_eq!(e.name, "dtype");
        assert_eq!(e.reason, "not one of: fp16, fp8");
    }

    #[test]
    fn validate_limits_strings() {
        let ok = "x".repeat(MAX_STRING_LEN);
        let out = validate_settings(&specs(), &map(json!({"opt": ok}))).unwrap();
        assert_eq!(out["opt"], json!(ok));
        // Characters, not bytes.
        validate_settings(&specs(), &map(json!({"opt": "é".repeat(MAX_STRING_LEN)}))).unwrap();
        let e = one_err(json!({"opt": "x".repeat(MAX_STRING_LEN + 1)}));
        assert_eq!(
            (e.name.as_str(), e.reason.as_str()),
            ("opt", "longer than 256 characters")
        );
        for bad in [
            "a\nb",
            "a\rb",
            "\u{0}",
            "tab\there",
            "del\u{7f}",
            "c1\u{85}",
        ] {
            assert_eq!(
                one_err(json!({"opt": bad})).reason,
                "control characters are not allowed",
                "{bad:?}"
            );
        }
        assert_eq!(MAX_STRING_LEN, 256);
    }
}
