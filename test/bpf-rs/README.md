# pargui

`pargui` is a Linux terminal UI for parcagpu's USDT probes. It discovers
processes that have loaded the shim, including workers in containers, and
displays probe activity, kernel timings, and PC samples with CUPTI stall reasons.

Build on arm64 or x86-64 with Rust, Clang with a BPF backend, libbpf headers,
and bpftool. Run these commands from the repository root.

```sh
bpftool btf dump file /sys/kernel/btf/vmlinux format c > test/bpf/vmlinux.h
cargo build --locked --manifest-path test/bpf-rs/Cargo.toml --bin pargui
sudo test/bpf-rs/target/debug/pargui
```

Use the arrow keys to switch tabs and select rows. Press Enter to inspect a
process or filter the signal feed, and press `q` to quit. Pass `--pid PID` to
limit discovery to a host PID. Add `--lib PATH` to specify the shim explicitly.

The crate also builds the `activity_parser` command-line collector. The BPF
headers under `ebpf/` come from the aya-usdt revision pinned in `Cargo.toml`.
