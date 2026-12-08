//! Renders a manifest's launch template into an argv, env and optional image.

use std::collections::BTreeMap;
use std::fmt;
use std::path::Path;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use super::manifest::{ArgItem, GpuRule, Launch, Manifest, When, BASE_ENV_KEYS};
use super::settings::default_json;

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlanContext {
    pub port: u16,
    pub host: String,
    pub model_path: Option<String>,
    pub model_id: String,
    pub served_name: String,
    /// The host GPUs the engine may use: `CUDA_VISIBLE_DEVICES`, in this order.
    pub gpu_indices: Vec<u32>,
    /// The control plane's environment for every engine, keys from [`BASE_ENV_KEYS`] only:
    /// the model cache, the HF token, `HOME` and `PATH`.
    pub base_env: BTreeMap<String, String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct RenderedPlan {
    pub argv: Vec<String>,
    pub env: BTreeMap<String, String>,
    pub image: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PlanError {
    /// The GPU rule does not match the assigned GPUs.
    Gpu(String),
    /// A template problem (missing value, unknown placeholder, behaviour-only module).
    Template(String),
}

impl fmt::Display for PlanError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PlanError::Gpu(s) | PlanError::Template(s) => f.write_str(s),
        }
    }
}

impl std::error::Error for PlanError {}

pub fn render(
    m: &Manifest,
    module_dir: &Path,
    ctx: &PlanContext,
    settings: &Map<String, Value>,
) -> Result<RenderedPlan, PlanError> {
    let Launch::Template(t) = &m.launch else {
        return Err(PlanError::Template(
            "module has no launch template (behaviour launch)".into(),
        ));
    };
    if let Some(k) = ctx
        .base_env
        .keys()
        .find(|k| !BASE_ENV_KEYS.contains(&k.as_str()))
    {
        return Err(PlanError::Template(format!(
            "context.base_env.{k}: not a base env key (allowed: {})",
            BASE_ENV_KEYS.join(", ")
        )));
    }
    let lookup = Lookup { m, ctx, settings };
    check_gpu_rule(m.gpu_rule.as_ref(), &lookup)?;

    // Folder form: argv[0] is the program inside the module dir (the manifest refuses an
    // absolute path or `..`). Image form: the argv items alone; the first is the command
    // inside the image.
    let mut argv = Vec::new();
    if let Some(program) = &t.program {
        argv.push(module_dir.join(program).to_string_lossy().into_owned());
    }
    for item in &t.argv {
        match item {
            ArgItem::Lit(s) => argv.push(lookup.expand(s)?),
            ArgItem::Group { when, items } => {
                if lookup.applies(when) {
                    for s in items {
                        argv.push(lookup.expand(s)?);
                    }
                }
            }
        }
    }
    let mut env = BTreeMap::new();
    for (k, v) in &t.env {
        env.insert(k.clone(), lookup.expand(v)?);
    }
    // Locked keys last (the manifest cannot name them either). lmw clears the engine's
    // environment, so without these an engine would see every GPU and have no PATH.
    // No GPUs assigned: an empty CUDA_VISIBLE_DEVICES, which hides every GPU.
    env.extend(ctx.base_env.clone());
    env.insert(
        "CUDA_VISIBLE_DEVICES".into(),
        ctx.gpu_indices
            .iter()
            .map(u32::to_string)
            .collect::<Vec<_>>()
            .join(","),
    );
    // As the built-in engines: CUDA numbers devices by PCI bus, as the GPU probe does.
    env.insert("CUDA_DEVICE_ORDER".into(), "PCI_BUS_ID".into());
    Ok(RenderedPlan {
        argv,
        env,
        image: t.image.clone(),
    })
}

fn check_gpu_rule(rule: Option<&GpuRule>, lookup: &Lookup) -> Result<(), PlanError> {
    let Some(rule) = rule else { return Ok(()) };
    let mut product: u64 = 1;
    for name in &rule.product {
        let n = match lookup.setting(name) {
            None => 1,
            Some(v) => v.as_u64().filter(|n| *n > 0).ok_or_else(|| {
                PlanError::Template(format!(
                    "setting '{name}' must be a positive integer for the GPU rule"
                ))
            })?,
        };
        product = product.saturating_mul(n);
    }
    let have = lookup.ctx.gpu_indices.len();
    if product != have as u64 {
        return Err(PlanError::Gpu(format!(
            "{} = {product}, but {have} GPUs are assigned",
            rule.product.join(" x ")
        )));
    }
    Ok(())
}

struct Lookup<'a> {
    m: &'a Manifest,
    ctx: &'a PlanContext,
    settings: &'a Map<String, Value>,
}

impl Lookup<'_> {
    /// The value of a setting: the given one, else the manifest default, else none.
    fn setting(&self, name: &str) -> Option<Value> {
        match self.settings.get(name) {
            Some(Value::Null) | None => self
                .m
                .settings
                .iter()
                .find(|s| s.name == name)
                .and_then(|s| s.default.as_ref())
                .and_then(default_json),
            Some(v) => Some(v.clone()),
        }
    }

    fn applies(&self, when: &When) -> bool {
        match when {
            When::Set(name) => self.setting(name).is_some(),
            When::Equals(name, want) => match (self.setting(name), default_json(want)) {
                (Some(have), Some(want)) => json_eq(&have, &want),
                _ => false,
            },
        }
    }

    fn expand(&self, s: &str) -> Result<String, PlanError> {
        let mut out = String::new();
        let mut chars = s.chars().peekable();
        while let Some(c) = chars.next() {
            match c {
                '{' if chars.peek() == Some(&'{') => {
                    chars.next();
                    out.push('{');
                }
                '}' if chars.peek() == Some(&'}') => {
                    chars.next();
                    out.push('}');
                }
                '{' => {
                    let mut name = String::new();
                    loop {
                        match chars.next() {
                            Some('}') => break,
                            Some(ch) => name.push(ch),
                            None => {
                                return Err(PlanError::Template(format!(
                                    "unclosed placeholder in '{s}'"
                                )))
                            }
                        }
                    }
                    out.push_str(&self.placeholder(&name)?);
                }
                '}' => {
                    return Err(PlanError::Template(format!("stray '}}' in '{s}'")));
                }
                c => out.push(c),
            }
        }
        Ok(out)
    }

    fn placeholder(&self, name: &str) -> Result<String, PlanError> {
        let missing = |what: &str| PlanError::Template(format!("{what} has no value"));
        match name {
            "port" => Ok(self.ctx.port.to_string()),
            "host" => Ok(self.ctx.host.clone()),
            "model_path" => self
                .ctx
                .model_path
                .clone()
                .ok_or_else(|| missing("model_path")),
            "model_id" => Ok(self.ctx.model_id.clone()),
            "served_name" => Ok(self.ctx.served_name.clone()),
            "gpu_count" => Ok(self.ctx.gpu_indices.len().to_string()),
            _ => {
                let Some(setting) = name.strip_prefix("setting.") else {
                    return Err(PlanError::Template(format!("unknown placeholder '{name}'")));
                };
                match self.setting(setting) {
                    Some(v) => Ok(scalar_text(&v)),
                    None => Err(missing(&format!("setting '{setting}'"))),
                }
            }
        }
    }
}

fn json_eq(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Number(x), Value::Number(y)) => x.as_f64() == y.as_f64(),
        _ => a == b,
    }
}

fn scalar_text(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        other => other.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::modules::manifest::parse;
    use serde_json::json;

    fn manifest(launch_extra: &str, gpu_rule: &str) -> Manifest {
        let text = format!(
            r#"
format_version = 1
[module]
id = "strata"
display_name = "Strata"
version = "0.1.0"
[compat]
[[compat.targets]]
accelerator = "nvidia"
arch = "x86_64"
[capabilities]
name = "strata"
display_name = "Strata"
supports_tensor_parallel = true
supports_pipeline_parallel = false
openai_paths = ["/v1/chat/completions"]
health_path = "/health"
supports_request_priority = false
supports_lora = false
supports_vision = false
needs_local_model_path = false
supports_version_pin = false
env_prefixes = []
env_exact = []
telemetry = "proxy_observed"
[[settings]]
name = "slots"
kind = "int"
default = 8
[[settings]]
name = "mode"
kind = "enum"
choices = ["a", "b"]
[[settings]]
name = "opt"
kind = "string"
[[settings]]
name = "flag"
kind = "bool"
{gpu_rule}
[launch]
program = "bin/strata"
{launch_extra}
"#
        );
        parse(&text).unwrap()
    }

    fn ctx(gpus: usize) -> PlanContext {
        PlanContext {
            port: 8001,
            host: "127.0.0.1".into(),
            model_path: Some("/models/q4".into()),
            model_id: "org/q4".into(),
            served_name: "q4".into(),
            gpu_indices: (0..gpus as u32).collect(),
            base_env: BTreeMap::from([
                ("HF_HUB_CACHE".to_string(), "/hf".to_string()),
                ("HF_TOKEN".to_string(), "tok".to_string()),
                ("HUGGING_FACE_HUB_TOKEN".to_string(), "tok".to_string()),
                ("HOME".to_string(), "/home/app".to_string()),
                (
                    "PATH".to_string(),
                    "/usr/local/bin:/usr/bin:/bin".to_string(),
                ),
            ]),
        }
    }

    fn map(v: Value) -> Map<String, Value> {
        v.as_object().unwrap().clone()
    }

    fn run(m: &Manifest, settings: Value) -> Result<RenderedPlan, PlanError> {
        render(m, Path::new("/m"), &ctx(1), &map(settings))
    }

    #[test]
    fn render_substitutes_placeholders() {
        let m = manifest(
            r#"argv = ["serve", "--port", "{port}", "--name", "{served_name}", "--slots", "{setting.slots}"]"#,
            "",
        );
        let plan = run(&m, json!({})).unwrap();
        assert_eq!(
            plan.argv,
            [
                "/m/bin/strata",
                "serve",
                "--port",
                "8001",
                "--name",
                "q4",
                "--slots",
                "8"
            ]
        );
        assert_eq!(plan.image, None);
    }

    #[test]
    fn render_other_placeholders_and_env() {
        let m = manifest(
            r#"argv = ["{host}", "{model_path}", "{model_id}", "{gpu_count}", "{setting.opt}"]
[launch.env]
NAME = "n-{served_name}-{{x}}""#,
            "",
        );
        let plan = render(&m, Path::new("/m"), &ctx(3), &map(json!({"opt": "o"}))).unwrap();
        assert_eq!(
            &plan.argv[1..],
            ["127.0.0.1", "/models/q4", "org/q4", "3", "o"]
        );
        assert_eq!(plan.env["NAME"], "n-q4-{x}");
    }

    #[test]
    fn render_image_form_has_no_program() {
        let mut m = manifest(r#"argv = ["serve", "{port}"]"#, "");
        if let crate::modules::manifest::Launch::Template(t) = &mut m.launch {
            t.program = None;
            t.image = Some("example.invalid/strata:1".into());
        }
        let plan = run(&m, json!({})).unwrap();
        assert_eq!(plan.argv, ["serve", "8001"]);
        assert_eq!(plan.image.as_deref(), Some("example.invalid/strata:1"));
    }

    #[test]
    fn program_is_resolved_under_module_dir() {
        let m = manifest(r#"argv = ["x"]"#, "");
        let plan = render(&m, Path::new("/mods/strata"), &ctx(1), &map(json!({}))).unwrap();
        assert_eq!(plan.argv[0], "/mods/strata/bin/strata");
    }

    #[test]
    fn render_when_set_includes_group_only_if_set() {
        let m = manifest(
            r#"argv = ["a", { when = { setting = "opt" }, items = ["--opt", "{setting.opt}"] }]"#,
            "",
        );
        assert_eq!(run(&m, json!({})).unwrap().argv, ["/m/bin/strata", "a"]);
        assert_eq!(
            run(&m, json!({"opt": "v"})).unwrap().argv,
            ["/m/bin/strata", "a", "--opt", "v"]
        );
    }

    #[test]
    fn render_when_equals() {
        let m = manifest(
            r#"argv = [{ when = { setting = "mode", equals = "b" }, items = ["--b"] }, { when = { setting = "slots", equals = 8 }, items = ["--eight"] }]"#,
            "",
        );
        assert_eq!(
            run(&m, json!({"mode": "b"})).unwrap().argv,
            ["/m/bin/strata", "--b", "--eight"]
        );
        assert_eq!(
            run(&m, json!({"mode": "a", "slots": 4})).unwrap().argv,
            ["/m/bin/strata"]
        );
    }

    #[test]
    fn render_escaped_braces() {
        let m = manifest(r#"argv = ["{{x}}"]"#, "");
        assert_eq!(run(&m, json!({})).unwrap().argv[1], "{x}");
    }

    #[test]
    fn render_unset_without_default_is_error() {
        let m = manifest(r#"argv = ["{setting.opt}"]"#, "");
        assert_eq!(
            run(&m, json!({})).unwrap_err(),
            PlanError::Template("setting 'opt' has no value".into())
        );
    }

    #[test]
    fn render_scalars() {
        let m = manifest(
            r#"argv = ["{setting.gpu_memory_utilization}", "{setting.max_model_len}", "{setting.flag}"]"#,
            "",
        );
        let plan = run(
            &m,
            json!({"gpu_memory_utilization": 0.9, "max_model_len": 4096, "flag": true}),
        )
        .unwrap();
        assert_eq!(&plan.argv[1..], ["0.9", "4096", "true"]);
    }

    #[test]
    fn gpu_rule_refuses_mismatch() {
        let m = manifest(
            r#"argv = ["x"]"#,
            "[gpu_rule]\nproduct = [\"tensor_parallel_size\", \"data_parallel_size\"]",
        );
        let err = render(
            &m,
            Path::new("/m"),
            &ctx(4),
            &map(json!({"tensor_parallel_size": 2, "data_parallel_size": 1})),
        )
        .unwrap_err();
        assert_eq!(
            err,
            PlanError::Gpu(
                "tensor_parallel_size x data_parallel_size = 2, but 4 GPUs are assigned".into()
            )
        );
        let ok = render(
            &m,
            Path::new("/m"),
            &ctx(4),
            &map(json!({"tensor_parallel_size": 2, "data_parallel_size": 2})),
        );
        assert!(ok.is_ok());
    }

    #[test]
    fn gpu_rule_uses_declared_default() {
        // `slots` has default 8
        let m = manifest(r#"argv = ["x"]"#, "[gpu_rule]\nproduct = [\"slots\"]");
        assert!(render(&m, Path::new("/m"), &ctx(8), &map(json!({}))).is_ok());
        assert!(matches!(
            render(&m, Path::new("/m"), &ctx(2), &map(json!({}))),
            Err(PlanError::Gpu(_))
        ));
    }

    #[test]
    fn gpu_rule_refuses_non_positive_integers() {
        let m = manifest(r#"argv = ["x"]"#, "[gpu_rule]\nproduct = [\"slots\"]");
        for bad in [json!(2.0), json!("2"), json!(-1), json!(0)] {
            let err =
                render(&m, Path::new("/m"), &ctx(2), &map(json!({"slots": bad}))).unwrap_err();
            assert_eq!(
                err,
                PlanError::Template(
                    "setting 'slots' must be a positive integer for the GPU rule".into()
                )
            );
        }
    }

    #[test]
    fn render_sets_locked_env_after_the_manifest() {
        let m = manifest(
            r#"argv = ["x"]
[launch.env]
STRATA_LOG = "info""#,
            "",
        );
        let mut c = ctx(1);
        c.gpu_indices = vec![2, 0];
        let plan = render(&m, Path::new("/m"), &c, &map(json!({}))).unwrap();
        assert_eq!(plan.env["CUDA_VISIBLE_DEVICES"], "2,0");
        assert_eq!(plan.env["CUDA_DEVICE_ORDER"], "PCI_BUS_ID");
        assert_eq!(plan.env["HF_HUB_CACHE"], "/hf");
        assert_eq!(plan.env["HF_TOKEN"], "tok");
        assert_eq!(plan.env["HUGGING_FACE_HUB_TOKEN"], "tok");
        assert_eq!(plan.env["HOME"], "/home/app");
        assert_eq!(plan.env["PATH"], "/usr/local/bin:/usr/bin:/bin");
        assert_eq!(plan.env["STRATA_LOG"], "info");
        assert_eq!(plan.env.len(), 8);
    }

    #[test]
    fn render_with_no_gpus_hides_every_gpu() {
        let m = manifest(r#"argv = ["x"]"#, "");
        let mut c = ctx(0);
        c.base_env.clear();
        let plan = render(&m, Path::new("/m"), &c, &map(json!({}))).unwrap();
        assert_eq!(plan.env["CUDA_VISIBLE_DEVICES"], "");
        assert!(!plan.env.contains_key("PATH"));
    }

    #[test]
    fn render_refuses_a_base_env_key_it_does_not_know() {
        let m = manifest(r#"argv = ["x"]"#, "");
        for k in ["LD_PRELOAD", "CUDA_VISIBLE_DEVICES", "path"] {
            let mut c = ctx(1);
            c.base_env.insert(k.into(), "x".into());
            assert_eq!(
                render(&m, Path::new("/m"), &c, &map(json!({}))).unwrap_err(),
                PlanError::Template(format!(
                    "context.base_env.{k}: not a base env key (allowed: HF_HUB_CACHE, \
                     HUGGING_FACE_HUB_TOKEN, HF_TOKEN, HOME, PATH)"
                ))
            );
        }
    }

    #[test]
    fn plan_context_needs_base_env() {
        let without: Result<PlanContext, _> = serde_json::from_value(json!({
            "port": 1, "host": "h", "model_path": null, "model_id": "m",
            "served_name": "s", "gpu_indices": [0]
        }));
        assert!(without.is_err());
    }
}
