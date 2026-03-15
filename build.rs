fn main() {
    let amx_enabled = std::env::var_os("CARGO_FEATURE_AMX_EXPERIMENTAL").is_some();
    let accelerate_enabled = std::env::var_os("CARGO_FEATURE_ACCELERATE").is_some();
    let target_arch = std::env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    let target_vendor = std::env::var("CARGO_CFG_TARGET_VENDOR").unwrap_or_default();
    let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();

    if accelerate_enabled && target_vendor == "apple" {
        println!("cargo:rustc-link-lib=framework=Accelerate");
    }

    if amx_enabled && target_arch == "aarch64" && target_vendor == "apple" && target_os == "macos" {
        cc::Build::new()
            .file("src/amx_shim.c")
            .flag_if_supported("-O3")
            .flag_if_supported("-ffast-math")
            .flag_if_supported("-funroll-loops")
            .compile("applekoe_amx_shim");

        println!("cargo:rerun-if-changed=src/amx_shim.c");
        println!("cargo:rerun-if-changed=src/amx_aarch64.h");
        println!("cargo:rerun-if-changed=src/amx_shim.h");
    }
}
