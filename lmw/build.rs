//! Rebuilds lmw when the embedded web UI export changes. `include_dir!` reads the directory
//! named by `LMW_WEBUI_DIR` at compile time, but cargo does not see those files: without
//! this, a new export (or a new `LMW_WEBUI_DIR`) would leave the old UI in the binary.

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=LMW_WEBUI_DIR");
    if std::env::var_os("CARGO_FEATURE_EMBED_UI").is_some() {
        if let Some(dir) = std::env::var_os("LMW_WEBUI_DIR") {
            // A directory: cargo scans everything under it for changes.
            println!("cargo:rerun-if-changed={}", dir.to_string_lossy());
        }
    }
}
