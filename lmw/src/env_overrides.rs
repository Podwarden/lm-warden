//! Environment values saved through the API (`app/settings/env_overrides.py`), for the
//! few that `lmw` itself reads.
//!
//! The Python app lays every saved container value over its own environment at start-up
//! (`apply_container_overrides`). `lmw` reads `VW_GPU_PROBE` for the GPU probe it now
//! owns, and `VW_ENGINE_LOG_MAX_BYTES` for its engine-log sweep, so it applies those saved
//! values the same way, after the migrations: a blank
//! saved value removes the variable (the built-in default applies), and a value outside
//! the setting's choices is ignored with a warning.

use rusqlite::types::Value;
use rusqlite::{Connection, OptionalExtension};

use crate::config::ProbeMode;

/// The `settings` key prefix of saved environment values (`env_catalog.PREFIX`).
const PREFIX: &str = "env:";

/// `VW_GPU_PROBE`'s choices in the catalogue (`env_catalog.py`), blank first.
const GPU_PROBE_CHOICES: [&str; 3] = ["", "auto", "nvidia-smi"];

/// The value saved for `name`, as `_saved_rows` reads it (`None` stored reads as `""`).
/// `None` when nothing is saved or the table cannot be read; `Some("")` is a blank saved
/// value, which removes the variable.
pub fn saved_container_value(conn: &Connection, name: &str) -> Option<String> {
    let key = format!("{PREFIX}{name}");
    let row = conn
        .query_row("SELECT value FROM settings WHERE key = ?1", [&key], |r| {
            r.get::<_, Value>(0)
        })
        .optional();
    match row {
        Ok(Some(value)) => Some(match value {
            Value::Null => String::new(),
            Value::Integer(i) => i.to_string(),
            Value::Real(f) => f.to_string(),
            Value::Text(t) => t,
            Value::Blob(b) => String::from_utf8_lossy(&b).into_owned(),
        }),
        Ok(None) => None,
        // No database table yet, or a bad row: nothing is applied (as `_saved_rows`).
        Err(_) => None,
    }
}

/// `mode` (from the environment) with the saved `VW_GPU_PROBE` laid over it, as
/// `apply_container_overrides` and then `gpu_nvml` would read it.
pub fn apply_gpu_probe_override(mode: ProbeMode, conn: &Connection) -> ProbeMode {
    let Some(raw) = saved_container_value(conn, "VW_GPU_PROBE") else {
        return mode;
    };
    // `env_catalog.coerce` for a choice setting: stripped, lower-cased, one of the choices.
    let low = raw.trim().to_lowercase();
    if !GPU_PROBE_CHOICES.contains(&low.as_str()) {
        let choices: Vec<&str> = GPU_PROBE_CHOICES
            .iter()
            .map(|c| if c.is_empty() { "(blank)" } else { c })
            .collect();
        crate::eprint_line(&format!(
            "saved environment setting ignored: VW_GPU_PROBE: one of {}",
            choices.join(", ")
        ));
        return mode;
    }
    // Blank removes the variable, and an unset VW_GPU_PROBE is `auto`.
    ProbeMode::parse(&low)
}

/// `VW_ENGINE_LOG_MAX_BYTES`'s bounds in the catalogue (`env_catalog.py`).
const LOG_MAX_BYTES_MAX: f64 = (1u64 << 40) as f64;

/// The raw `VW_ENGINE_LOG_MAX_BYTES` (`env`, the environment's) with the saved value laid
/// over it, as `apply_container_overrides` does before `app/config.py` reads it: a blank
/// saved value removes it (`None`: the default applies); a saved value is `coerce`d (a
/// whole number in 0..=2**40, written as `int()`), and one that is not valid is ignored
/// with a warning.
pub fn apply_log_max_bytes_override(env: Option<String>, conn: &Connection) -> Option<String> {
    let Some(raw) = saved_container_value(conn, "VW_ENGINE_LOG_MAX_BYTES") else {
        return env;
    };
    let text = raw.trim();
    if text.is_empty() {
        return None;
    }
    let ignored = |why: &str| {
        crate::eprint_line(&format!(
            "saved environment setting ignored: VW_ENGINE_LOG_MAX_BYTES: {why}"
        ));
        env.clone()
    };
    match crate::gpu::smi::py_float(text) {
        Some(v) if v.is_finite() && v.fract() == 0.0 => {
            if !(0.0..=LOG_MAX_BYTES_MAX).contains(&v) {
                return ignored("must be between 0 and 1.09951e+12");
            }
            Some((v as i64).to_string())
        }
        _ => ignored("not a whole number"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn db(saved: Option<&str>) -> Connection {
        let conn = Connection::open_in_memory().unwrap();
        conn.execute_batch("CREATE TABLE settings (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
            .unwrap();
        if let Some(v) = saved {
            conn.execute(
                "INSERT INTO settings (key, value) VALUES ('env:VW_GPU_PROBE', ?1)",
                [v],
            )
            .unwrap();
        }
        conn
    }

    #[test]
    fn saved_gpu_probe_overrides_env() {
        let conn = db(Some("nvidia-smi"));
        assert_eq!(
            apply_gpu_probe_override(ProbeMode::Auto, &conn),
            ProbeMode::NvidiaSmi
        );
        let conn = db(Some(" Auto "));
        assert_eq!(
            apply_gpu_probe_override(ProbeMode::Invalid("nvml".into()), &conn),
            ProbeMode::Auto
        );
    }

    #[test]
    fn blank_saved_value_restores_auto() {
        let conn = db(Some(""));
        assert_eq!(
            saved_container_value(&conn, "VW_GPU_PROBE").as_deref(),
            Some("")
        );
        assert_eq!(
            apply_gpu_probe_override(ProbeMode::NvidiaSmi, &conn),
            ProbeMode::Auto
        );
        let conn = db(Some("   "));
        assert_eq!(
            apply_gpu_probe_override(ProbeMode::NvidiaSmi, &conn),
            ProbeMode::Auto
        );
    }

    #[test]
    fn invalid_saved_value_ignored() {
        let conn = db(Some("nvml"));
        assert_eq!(
            apply_gpu_probe_override(ProbeMode::NvidiaSmi, &conn),
            ProbeMode::NvidiaSmi
        );
    }

    fn db_with(name: &str, saved: &str) -> Connection {
        let conn = Connection::open_in_memory().unwrap();
        conn.execute_batch("CREATE TABLE settings (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
            .unwrap();
        conn.execute(
            "INSERT INTO settings (key, value) VALUES (?1, ?2)",
            [format!("env:{name}"), saved.to_string()],
        )
        .unwrap();
        conn
    }

    #[test]
    fn saved_engine_log_max_bytes_is_laid_over_the_env() {
        let env = Some("1000".to_string());
        let over = |saved: &str| {
            apply_log_max_bytes_override(env.clone(), &db_with("VW_ENGINE_LOG_MAX_BYTES", saved))
        };
        // `env_catalog.coerce`: stripped, a whole number in 0..=2**40, written as int().
        assert_eq!(over(" 2048 ").as_deref(), Some("2048"));
        assert_eq!(over("4096.0").as_deref(), Some("4096"));
        assert_eq!(over("0").as_deref(), Some("0"));
        // Blank removes the variable: the built-in default applies.
        assert_eq!(over(""), None);
        // Not valid: ignored, the environment's value stays.
        for bad in ["1.5", "abc", "-1", "2000000000000"] {
            assert_eq!(over(bad).as_deref(), Some("1000"), "{bad}");
        }
        // Nothing saved, or no table: the environment's value.
        assert_eq!(
            apply_log_max_bytes_override(env.clone(), &db(None)).as_deref(),
            Some("1000")
        );
        let empty = Connection::open_in_memory().unwrap();
        assert_eq!(apply_log_max_bytes_override(None, &empty), None);
    }

    #[test]
    fn nothing_saved_or_no_table_keeps_the_env_value() {
        let conn = db(None);
        assert_eq!(saved_container_value(&conn, "VW_GPU_PROBE"), None);
        assert_eq!(
            apply_gpu_probe_override(ProbeMode::NvidiaSmi, &conn),
            ProbeMode::NvidiaSmi
        );
        let empty = Connection::open_in_memory().unwrap();
        assert_eq!(
            apply_gpu_probe_override(ProbeMode::NvidiaSmi, &empty),
            ProbeMode::NvidiaSmi
        );
    }
}
