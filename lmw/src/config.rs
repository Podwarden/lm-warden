//! Configuration from the environment.

use std::fmt;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::time::Duration;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Config {
    pub listen: SocketAddr,
    pub data_dir: PathBuf,
    pub sql_dir: PathBuf,
    pub webui_dir: Option<PathBuf>,
    pub python_cmd: Vec<String>,
    pub child_port: u16,
    /// How long the app gets to answer `/healthz` at start-up; `None` (the default, and
    /// `LMW_CHILD_READY_TIMEOUT_S=0`) waits as long as it keeps running, as uvicorn had no
    /// start-up limit: a slow lifespan must not become a restart loop.
    pub child_ready_timeout: Option<Duration>,
    /// `LMW_PLATFORM_PROFILE`: what the GPU probe dispatches on, never the build target.
    pub profile: Profile,
    /// `VW_GPU_PROBE` from the environment; `env_overrides::apply_gpu_probe_override` lays
    /// the value saved through the API over it once the database is migrated.
    pub gpu_probe_mode: ProbeMode,
    /// `VW_MODULES_BUNDLED_DIR`: engine modules shipped with lmw; always trusted.
    pub modules_bundled_dir: PathBuf,
    /// `VW_MODULES_ALLOW_UNSIGNED`: true only for exactly `1`; lets modules in
    /// `<data_dir>/modules` load.
    pub modules_allow_unsigned: bool,
}

/// The deployment profile, as `app/platform_profile.resolve_profile` reads it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Profile {
    Linux,
    Apple,
}

/// `VW_GPU_PROBE`, read as the deleted `app/system/gpu_nvml.py` read it: stripped,
/// lower-cased, blank meaning `auto`. `Invalid` keeps the normalised value for the one warning it causes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProbeMode {
    Auto,
    NvidiaSmi,
    Invalid(String),
}

impl ProbeMode {
    pub fn parse(raw: &str) -> ProbeMode {
        let mode = raw.trim().to_lowercase();
        match mode.as_str() {
            "" | "auto" => ProbeMode::Auto,
            "nvidia-smi" => ProbeMode::NvidiaSmi,
            _ => ProbeMode::Invalid(mode),
        }
    }
}

/// Python's `repr()` of a `str`, for messages that quote a value the way Python's did.
pub(crate) fn py_repr(s: &str) -> String {
    let quote = if s.contains('\'') && !s.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut out = String::with_capacity(s.len() + 2);
    out.push(quote);
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c if c.is_control() && (c as u32) < 0x100 => {
                out.push_str(&format!("\\x{:02x}", c as u32));
            }
            c if c.is_control() => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push(quote);
    out
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConfigError {
    Listen(String),
    RelativePath(&'static str),
    PythonCmd(String),
    ChildPort(String),
    ChildReadyTimeout(String),
    Profile(String),
}

impl fmt::Display for ConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Listen(v) => write!(f, "VW_LISTEN is not a socket address: {v:?}"),
            Self::RelativePath(name) => write!(f, "{name} must be an absolute path"),
            Self::PythonCmd(e) => write!(f, "LMW_PYTHON_CMD is not a valid command: {e}"),
            Self::ChildPort(v) => write!(f, "LMW_CHILD_PORT is not a port number: {v:?}"),
            Self::ChildReadyTimeout(v) => {
                write!(
                    f,
                    "LMW_CHILD_READY_TIMEOUT_S is not a number of seconds: {v:?}"
                )
            }
            Self::Profile(v) => write!(
                f,
                "LMW_PLATFORM_PROFILE={} is not an accepted profile; accepted values: linux, apple",
                py_repr(v)
            ),
        }
    }
}

impl std::error::Error for ConfigError {}

fn absolute(name: &'static str, value: String) -> Result<PathBuf, ConfigError> {
    let path = PathBuf::from(value);
    if path.is_absolute() {
        Ok(path)
    } else {
        Err(ConfigError::RelativePath(name))
    }
}

impl Config {
    /// Reads the configuration through `get`; an empty value counts as unset.
    pub fn from_env(get: impl Fn(&str) -> Option<String>) -> Result<Config, ConfigError> {
        let get = |name: &str| get(name).filter(|v| !v.is_empty());

        let listen_raw = get("VW_LISTEN").unwrap_or_else(|| "0.0.0.0:8080".into());
        let listen = listen_raw
            .parse()
            .map_err(|_| ConfigError::Listen(listen_raw.clone()))?;

        let data_dir = absolute(
            "VW_DATA_DIR",
            get("VW_DATA_DIR").unwrap_or_else(|| "/data".into()),
        )?;
        let sql_dir = absolute(
            "LMW_SQL_DIR",
            get("LMW_SQL_DIR").unwrap_or_else(|| "/app/app/db/sql".into()),
        )?;
        let webui_dir = get("VW_WEBUI_DIR")
            .map(|v| absolute("VW_WEBUI_DIR", v))
            .transpose()?;

        let python_raw = get("LMW_PYTHON_CMD").unwrap_or_else(|| "uvicorn app.main:app".into());
        let python_cmd =
            shell_words::split(&python_raw).map_err(|e| ConfigError::PythonCmd(e.to_string()))?;
        if python_cmd.is_empty() {
            return Err(ConfigError::PythonCmd("empty command".into()));
        }

        let child_port = match get("LMW_CHILD_PORT") {
            None => 0,
            Some(v) => v.parse().map_err(|_| ConfigError::ChildPort(v))?,
        };
        let child_ready_timeout = match get("LMW_CHILD_READY_TIMEOUT_S") {
            None => None,
            Some(v) => match v.parse::<u64>() {
                Ok(0) => None,
                Ok(s) => Some(Duration::from_secs(s)),
                Err(_) => return Err(ConfigError::ChildReadyTimeout(v)),
            },
        };

        let profile = match get("LMW_PLATFORM_PROFILE").as_deref() {
            None | Some("linux") => Profile::Linux,
            Some("apple") => Profile::Apple,
            Some(v) => return Err(ConfigError::Profile(v.to_string())),
        };
        let gpu_probe_mode = ProbeMode::parse(&get("VW_GPU_PROBE").unwrap_or_default());

        let modules_bundled_dir = absolute(
            "VW_MODULES_BUNDLED_DIR",
            get("VW_MODULES_BUNDLED_DIR").unwrap_or_else(|| "/usr/share/lm-warden/modules".into()),
        )?;
        let modules_allow_unsigned = get("VW_MODULES_ALLOW_UNSIGNED").as_deref() == Some("1");

        Ok(Config {
            listen,
            data_dir,
            sql_dir,
            webui_dir,
            python_cmd,
            child_port,
            child_ready_timeout,
            profile,
            gpu_probe_mode,
            modules_bundled_dir,
            modules_allow_unsigned,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn env(pairs: &[(&str, &str)]) -> impl Fn(&str) -> Option<String> {
        let map: HashMap<String, String> = pairs
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect();
        move |k| map.get(k).cloned()
    }

    #[test]
    fn defaults_when_env_empty() {
        let c = Config::from_env(env(&[])).unwrap();
        assert_eq!(c.listen, "0.0.0.0:8080".parse().unwrap());
        assert_eq!(c.data_dir, PathBuf::from("/data"));
        assert_eq!(c.sql_dir, PathBuf::from("/app/app/db/sql"));
        assert_eq!(c.webui_dir, None);
        assert_eq!(c.python_cmd, vec!["uvicorn", "app.main:app"]);
        assert_eq!(c.child_port, 0);
        assert_eq!(c.child_ready_timeout, None);
        assert_eq!(c.gpu_probe_mode, ProbeMode::Auto);
        assert_eq!(
            c.modules_bundled_dir,
            PathBuf::from("/usr/share/lm-warden/modules")
        );
        assert!(!c.modules_allow_unsigned);
    }

    #[test]
    fn modules_env() {
        let c = Config::from_env(env(&[("VW_MODULES_BUNDLED_DIR", "/opt/m")])).unwrap();
        assert_eq!(c.modules_bundled_dir, PathBuf::from("/opt/m"));
        for (v, want) in [("1", true), ("true", false), ("0", false), (" 1", false)] {
            let c = Config::from_env(env(&[("VW_MODULES_ALLOW_UNSIGNED", v)])).unwrap();
            assert_eq!(c.modules_allow_unsigned, want, "{v:?}");
        }
        let e = Config::from_env(env(&[("VW_MODULES_BUNDLED_DIR", "m")])).unwrap_err();
        assert_eq!(e, ConfigError::RelativePath("VW_MODULES_BUNDLED_DIR"));
    }

    #[test]
    fn profile_unset_is_linux() {
        assert_eq!(Config::from_env(env(&[])).unwrap().profile, Profile::Linux);
        let c = Config::from_env(env(&[("LMW_PLATFORM_PROFILE", "")])).unwrap();
        assert_eq!(c.profile, Profile::Linux);
        let c = Config::from_env(env(&[("LMW_PLATFORM_PROFILE", "linux")])).unwrap();
        assert_eq!(c.profile, Profile::Linux);
    }

    #[test]
    fn profile_apple() {
        let c = Config::from_env(env(&[("LMW_PLATFORM_PROFILE", "apple")])).unwrap();
        assert_eq!(c.profile, Profile::Apple);
    }

    #[test]
    fn bad_profile_is_an_error() {
        // An exact match only, as resolve_profile: a typo must not serve the linux set.
        for bad in ["Apple", "linux ", "windows"] {
            let e = Config::from_env(env(&[("LMW_PLATFORM_PROFILE", bad)])).unwrap_err();
            assert_eq!(e, ConfigError::Profile(bad.to_string()));
        }
        let e = Config::from_env(env(&[("LMW_PLATFORM_PROFILE", "Apple")])).unwrap_err();
        assert_eq!(
            e.to_string(),
            "LMW_PLATFORM_PROFILE='Apple' is not an accepted profile; accepted values: linux, apple"
        );
    }

    #[test]
    fn gpu_probe_mode_is_normalised() {
        assert_eq!(ProbeMode::parse(""), ProbeMode::Auto);
        assert_eq!(ProbeMode::parse(" AUTO "), ProbeMode::Auto);
        assert_eq!(ProbeMode::parse("Nvidia-SMI"), ProbeMode::NvidiaSmi);
        assert_eq!(
            ProbeMode::parse(" NVML "),
            ProbeMode::Invalid("nvml".into())
        );
        let c = Config::from_env(env(&[("VW_GPU_PROBE", "nvidia-smi")])).unwrap();
        assert_eq!(c.gpu_probe_mode, ProbeMode::NvidiaSmi);
    }

    #[test]
    fn py_repr_quotes_like_python() {
        assert_eq!(py_repr("nvml"), "'nvml'");
        assert_eq!(py_repr("it's"), "\"it's\"");
        assert_eq!(py_repr("a'b\"c"), "'a\\'b\"c'");
        assert_eq!(py_repr("x\ny\\"), "'x\\ny\\\\'");
        assert_eq!(py_repr("\u{1}"), "'\\x01'");
    }

    #[test]
    fn child_ready_timeout_zero_is_no_limit() {
        let c = Config::from_env(env(&[("LMW_CHILD_READY_TIMEOUT_S", "0")])).unwrap();
        assert_eq!(c.child_ready_timeout, None);
        let c = Config::from_env(env(&[("LMW_CHILD_READY_TIMEOUT_S", "90")])).unwrap();
        assert_eq!(c.child_ready_timeout, Some(Duration::from_secs(90)));
        let e = Config::from_env(env(&[("LMW_CHILD_READY_TIMEOUT_S", "-1")])).unwrap_err();
        assert!(matches!(e, ConfigError::ChildReadyTimeout(_)));
    }

    #[test]
    fn python_cmd_is_shell_split() {
        let c = Config::from_env(env(&[(
            "LMW_PYTHON_CMD",
            "python3 -I -m uvicorn app.main:app",
        )]))
        .unwrap();
        assert_eq!(c.python_cmd.len(), 5);
        assert_eq!(c.python_cmd[0], "python3");
    }

    #[test]
    fn bad_listen_is_an_error() {
        let e = Config::from_env(env(&[("VW_LISTEN", "nonsense")])).unwrap_err();
        assert!(matches!(e, ConfigError::Listen(_)));
    }

    #[test]
    fn relative_webui_dir_is_an_error() {
        let e = Config::from_env(env(&[("VW_WEBUI_DIR", "ui")])).unwrap_err();
        assert_eq!(e, ConfigError::RelativePath("VW_WEBUI_DIR"));
    }
}
