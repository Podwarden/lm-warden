//! Engine modules: an engine is a program plus a TOML manifest (`engine.toml`) that lmw reads.

pub mod api;
pub mod manifest;
pub mod registry;
pub mod settings;
pub mod template;

/// The manifests lmw ships: they parse, and each is valid on the host it is meant for.
#[cfg(test)]
mod bundled_manifests {
    use super::manifest::parse;
    use super::registry::{scan, HostFacts, ModuleRoots};
    use std::path::{Path, PathBuf};

    const VLLM: &str = include_str!("../../../modules/bundled/vllm/engine.toml");
    const LLAMACPP: &str = include_str!("../../../modules/bundled/llamacpp/engine.toml");
    const MLX: &str = include_str!("../../../modules/bundled/mlx/engine.toml");

    fn root(tree: &str) -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../modules")
            .join(tree)
    }

    fn host(accelerator: &str, arch: &str) -> HostFacts {
        HostFacts {
            build_version: "dev".into(),
            accelerators: vec!["cpu".into(), accelerator.into()],
            arch: arch.into(),
            compute_capability: Some((8, 6)),
        }
    }

    /// The ids the registry accepts from `tree` on a host with this accelerator and arch.
    fn valid_ids(tree: &str, accelerator: &str, arch: &str) -> Vec<String> {
        let roots = ModuleRoots {
            bundled: root(tree),
            data: PathBuf::from("/nonexistent/lmw-modules-data"),
            allow_unsigned: false,
        };
        let reg = scan(&roots, &host(accelerator, arch));
        let mut ids: Vec<String> = reg.valid().keys().map(|(id, _)| id.clone()).collect();
        ids.sort();
        ids
    }

    #[test]
    fn bundled_manifests_parse() {
        for (id, text) in [("vllm", VLLM), ("llamacpp", LLAMACPP), ("mlx", MLX)] {
            let m = parse(text).unwrap_or_else(|e| panic!("{id}: {e}"));
            assert_eq!(m.module.id, id);
            assert_eq!(m.capabilities.name, id);
            assert_eq!(m.version.to_string(), "1.0.0");
            assert_eq!(m.module.upstream_version, None);
            assert_eq!(m.module.upstream_source, None);
            assert!(m.settings.is_empty());
        }
    }

    #[test]
    fn bundled_manifests_are_valid_on_their_hosts() {
        // The image: an NVIDIA x86_64 host takes vLLM and llama.cpp, and refuses MLX.
        assert_eq!(
            valid_ids("bundled", "nvidia", "x86_64"),
            ["llamacpp", "vllm"]
        );
        // The Mac app: llama.cpp and MLX; vLLM needs NVIDIA.
        assert_eq!(
            valid_ids("bundled", "apple", "aarch64"),
            ["llamacpp", "mlx"]
        );
        // A CPU-only host takes none of them: no engine claims a CPU it does not run on.
        assert!(valid_ids("bundled", "cpu", "x86_64").is_empty());
    }
}
