// Compiles ../bpf/activity_parser.bpf.c (shared with the Go parser) for aya.
//
// Needs clang and the kernel BTF-derived ../bpf/vmlinux.h. USDT argument
// helpers are the vendored headers from the pinned aya-usdt revision.

use std::{env, path::PathBuf, process::Command};

fn main() {
    let manifest = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let bpf_dir = manifest.join("../bpf");
    let src = bpf_dir.join("activity_parser.bpf.c");
    let usdt_headers = manifest.join("ebpf");
    let out = PathBuf::from(env::var("OUT_DIR").unwrap()).join("activity_parser.bpf.o");

    let arch = match env::var("CARGO_CFG_TARGET_ARCH").unwrap().as_str() {
        "x86_64" => "x86",
        "aarch64" => "arm64",
        a => panic!("unsupported target arch {a}"),
    };

    let status = Command::new(env::var("CLANG").unwrap_or_else(|_| "clang".into()))
        .args([
            "-O2",
            "-g",
            "-target",
            "bpf",
            "-Wall",
            "-Wno-missing-declarations",
        ])
        .arg(format!("-D__TARGET_ARCH_{arch}"))
        .arg("-DUSDT_SEC_PREFIX=\"uprobe/\"")
        .arg("-DPARCAGPU_EXTENDED_PROBES")
        .arg("-I")
        .arg(&bpf_dir)
        .arg("-I")
        .arg(manifest.join("../../ebpf"))
        .arg("-I")
        .arg(&usdt_headers)
        .arg("-c")
        .arg(&src)
        .arg("-o")
        .arg(&out)
        .status()
        .expect("running clang");
    assert!(status.success(), "clang failed on {}", src.display());

    println!("cargo:rerun-if-env-changed=CLANG");
    for dep in [
        src,
        bpf_dir.join("vmlinux.h"),
        bpf_dir.join("usdt_compat.h"),
        manifest.join("../../ebpf/cupti_bpf.h"),
        usdt_headers.join("usdt_args.h"),
        usdt_headers.join("usdt_defs.h"),
    ] {
        println!("cargo:rerun-if-changed={}", dep.display());
    }
}
