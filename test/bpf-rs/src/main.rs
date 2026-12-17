// Copyright 2026 The Parca Authors
// SPDX-License-Identifier: Apache-2.0

use std::{
    env,
    error::Error,
    os::unix::ffi::OsStrExt,
    path::PathBuf,
    process::ExitCode,
    time::{Duration, Instant},
};

use activity_parser::{
    collector::{
        Attachment, Collector, Maps, Probe, STAT_ACTIVITIES, STAT_BATCHES, STAT_DROPS,
        STAT_KERNELS, STAT_NVTX_BATCHES, STAT_NVTX_EVENTS, STAT_NVTX_TRUNCATED,
    },
    events::{self, CapturedSymbol, Event, Kernel, c_text},
    signals,
};

macro_rules! log {
    ($($arg:tt)*) => { crate::output::log(format_args!($($arg)*)) };
}

mod cubins;
mod nvtx;
mod output;

use cubins::Cubins;
use output::quote;

const USAGE: &str = "Usage: activity_parser -pid PID -lib PATH [-v]";

#[derive(Default)]
struct Args {
    pid: i32,
    lib: PathBuf,
    verbose: bool,
}

impl Args {
    fn parse() -> Result<Option<Self>, Box<dyn Error>> {
        let mut args = env::args_os().skip(1);
        let mut parsed = Self::default();
        while let Some(arg) = args.next() {
            if arg == "--" {
                break;
            }
            let bytes = arg.as_bytes();
            let Some(flag) = bytes
                .strip_prefix(b"--")
                .or_else(|| bytes.strip_prefix(b"-"))
            else {
                break; // Go's flag parser stops at the first positional argument.
            };
            let (name, value) = flag
                .iter()
                .position(|&b| b == b'=')
                .map_or((flag, None), |i| {
                    (
                        &flag[..i],
                        Some(std::ffi::OsStr::from_bytes(&flag[i + 1..])),
                    )
                });
            match name {
                b"h" | b"help" => return Ok(None),
                b"pid" | b"lib" => {
                    let value = value
                        .map(std::ffi::OsStr::to_os_string)
                        .or_else(|| args.next())
                        .ok_or_else(|| format!("missing value for {}", arg.to_string_lossy()))?;
                    if name == b"pid" {
                        parsed.pid = value
                            .to_str()
                            .ok_or("PID must be a positive integer")?
                            .parse()?;
                    } else {
                        parsed.lib = value.into();
                    }
                }
                b"v" => {
                    parsed.verbose = match value.map(OsStrExt::as_bytes) {
                        None | Some(b"1" | b"t" | b"T" | b"true" | b"TRUE" | b"True") => true,
                        Some(b"0" | b"f" | b"F" | b"false" | b"FALSE" | b"False") => false,
                        _ => return Err("invalid boolean for -v".into()),
                    };
                }
                _ => return Err(format!("unknown flag {}", quote(bytes)).into()),
            }
        }
        if parsed.pid <= 0 || parsed.lib.as_os_str().is_empty() {
            return Err("a positive PID and a shared library path are required".into());
        }
        Ok(Some(parsed))
    }
}

fn print_stats(maps: &Maps, events_received: u64) {
    log!(
        "  batches={} activities_scanned={} kernels_found={} events_received={events_received} drops={}",
        maps.stat(STAT_BATCHES),
        maps.stat(STAT_ACTIVITIES),
        maps.stat(STAT_KERNELS),
        maps.stat(STAT_DROPS)
    );
}

#[derive(Default)]
struct Summary {
    kernels: u64,
    pc_samples: u64,
    kernel_executed: u64,
    cuda_correlation: u64,
    cubin_loaded_file: u64,
    gpu_config: u64,
    device_info: u64,
    stall_names: Option<Vec<String>>,
    stall_generation: u32,
    cubins: Cubins,
    nvtx: nvtx::Summary,
}

impl Summary {
    fn handle(&mut self, event: Event<'_>, maps: &Maps, args: &Args) {
        match event {
            Event::Kernel(event, symbol) => {
                self.kernels += 1;
                if args.verbose {
                    print_kernel("kernel", &event, symbol);
                }
            }
            Event::CubinLoaded(event) => self.cubins.load(args.pid as u32, event, None),
            Event::CubinUnloaded(event) => self.cubins.unload(event.crc),
            Event::Error(event) => log!(
                "ERROR [{}] code={}: {}",
                c_text(&event.component),
                event.code,
                c_text(&event.message)
            ),
            Event::Nvtx(event, message) => {
                self.nvtx.add(&event, message);
                if args.verbose {
                    println!(
                        "nvtx: kind={} domain={} tid={} range={} color=0x{:x} payload={} msg={}",
                        events::nvtx_kind_name(event.kind),
                        event.domain,
                        event.tid,
                        event.range_id,
                        event.color,
                        event.payload,
                        quote(message)
                    );
                }
            }
            Event::NvtxName(name) => self.nvtx.add_name(name),
            Event::PcSample(event, symbol) => {
                self.pc_samples += 1;
                let generation = maps.stall_generation();
                if self.stall_generation != generation {
                    self.stall_names = maps.stall_names();
                    self.stall_generation = generation;
                }
                let source = self
                    .cubins
                    .resolve(event.cubin_crc, event.pc_offset)
                    .map_or_else(String::new, |(file, line)| format!("  {file}:{line}"));
                let correlation = if event.correlation_id != 0 {
                    format!("  corr={}", event.correlation_id)
                } else {
                    String::new()
                };
                println!(
                    "pc_sample: {}  pc=0x{:04x}{source}{correlation}",
                    symbol_label(symbol),
                    event.pc_offset
                );
                for reason in event
                    .stall_reasons
                    .iter()
                    .take(event.stall_reason_count as usize)
                {
                    if reason.samples == 0 {
                        continue;
                    }
                    let name = self
                        .stall_names
                        .as_ref()
                        .and_then(|names| names.get(reason.index as usize))
                        .filter(|name| !name.is_empty());
                    match name {
                        Some(name) => println!("    {name} = {}", reason.samples),
                        None => println!("    reason[{}] = {}", reason.index, reason.samples),
                    }
                }
            }
            Event::KernelExecuted(event, symbol) => {
                self.kernel_executed += 1;
                if args.verbose {
                    print_kernel("kernel_executed", &event, symbol);
                }
            }
            Event::CudaCorrelation(event, symbol) => {
                self.cuda_correlation += 1;
                if args.verbose {
                    println!(
                        "cuda_correlation: corr={} cbid={} name={}{}",
                        event.correlation_id,
                        event.signed_cbid,
                        quote(symbol.bytes),
                        if symbol.truncated { " [truncated]" } else { "" }
                    );
                }
            }
            Event::CubinLoadedFile(event, path) => {
                self.cubin_loaded_file += 1;
                log!(
                    "  cubin_loaded_file: crc=0x{:x} path={}",
                    event.crc,
                    quote(path)
                );
                self.cubins.load(args.pid as u32, event, Some(path));
            }
            Event::GpuConfig(event) => {
                self.gpu_config += 1;
                log!(
                    "  gpu_config: device={} sampling_factor={} clock_khz={} sm_count={}",
                    event.device_id,
                    event.sampling_factor,
                    event.clock_khz,
                    event.sm_count
                );
            }
            Event::DeviceInfo(event) => {
                self.device_info += 1;
                let uuid = events::uuid_text(&event.uuid);
                log!(
                    "  device_info: device={} uuid={uuid} pci_bus_id={}",
                    event.device_id,
                    quote(events::c_bytes(&event.pci_bus_id))
                );
            }
        }
    }

    fn print(&self, maps: &Maps) {
        println!();
        log!("Final stats:");
        print_stats(maps, self.kernels);
        log!("  pc_samples={}", self.pc_samples);
        log!(
            "  kernel_executed={} cuda_correlation={} cubin_loaded_file={} gpu_config={} device_info={}",
            self.kernel_executed,
            self.cuda_correlation,
            self.cubin_loaded_file,
            self.gpu_config,
            self.device_info
        );
        if let Some(names) = maps.stall_names() {
            log!("  stall reason map:");
            for (index, name) in names
                .iter()
                .enumerate()
                .filter(|(_, name)| !name.is_empty())
            {
                log!("    [{index:2}] {name}");
            }
        } else {
            log!("  stall reason map: not received");
        }
        self.cubins.print();
        self.nvtx.print(
            maps.stat(STAT_NVTX_EVENTS),
            maps.stat(STAT_NVTX_BATCHES),
            maps.stat(STAT_NVTX_TRUNCATED),
            maps.stat(STAT_DROPS),
        );
    }
}

fn symbol_label(symbol: CapturedSymbol<'_>) -> std::borrow::Cow<'_, str> {
    let name = c_text(symbol.bytes);
    if symbol.truncated {
        format!("{name} [truncated]").into()
    } else {
        name
    }
}

fn print_kernel(label: &str, event: &Kernel, symbol: CapturedSymbol<'_>) {
    let duration = event.end.wrapping_sub(event.start);
    let node = if label == "kernel_executed" {
        format!(" node={}", event.graph_node_id)
    } else {
        String::new()
    };
    println!(
        "{label}: name={:<40} corr={:<6} dev={} stream={} graph={:<3} duration={duration}ns{node}",
        symbol_label(symbol),
        event.correlation_id,
        event.device_id,
        event.stream_id,
        event.graph_id
    );
}

fn run(args: Args) -> Result<(), Box<dyn Error>> {
    signals::install()?;
    let mut collector = Collector::attach(args.pid, &args.lib)?;
    if let Some(warning) = &collector.memlock_warning {
        log!("Warning: failed to raise memlock rlimit: {warning}");
    }
    let mut attached = 0;
    for probe in Probe::ALL {
        match collector.attachment(probe) {
            Attachment::Attached(sites) => {
                log!(
                    "USDT probe parcagpu:{}: attached {sites} site(s)",
                    probe.name()
                );
                attached += sites;
            }
            Attachment::Failed(error) => return Err(error.clone().into()),
            Attachment::Missing => {}
        }
    }
    log!(
        "Attached {attached} USDT probe(s) in {} (PID {})",
        collector.lib.display(),
        args.pid
    );
    log!("Waiting for events...");

    let mut summary = Summary::default();
    let mut last_stats = Instant::now();
    let mut exited = false;
    loop {
        if collector.wait(250)? && !exited {
            exited = true;
            log!("Target process {} exited", args.pid);
        }
        let drained = collector.drain(|event, maps| summary.handle(event, maps, &args));
        if signals::stopped() || (exited && drained) {
            break;
        }
        if last_stats.elapsed() >= Duration::from_secs(2) {
            print_stats(&collector.maps, summary.kernels);
            last_stats = Instant::now();
        }
    }
    summary.print(&collector.maps);
    Ok(())
}

fn main() -> ExitCode {
    match Args::parse() {
        Ok(None) => {
            eprintln!("{USAGE}");
            ExitCode::SUCCESS
        }
        Ok(Some(args)) => match run(args) {
            Ok(()) => ExitCode::SUCCESS,
            Err(err) => {
                log!("{err}");
                ExitCode::FAILURE
            }
        },
        Err(err) => {
            eprintln!("{err}\n{USAGE}");
            ExitCode::FAILURE
        }
    }
}
