// Copyright 2026 The Parca Authors
// SPDX-License-Identifier: Apache-2.0

use std::{
    error::Error,
    fs::File,
    io,
    os::fd::{AsRawFd, FromRawFd, OwnedFd},
    path::{Path, PathBuf},
};

use aya::{
    Ebpf, include_bytes_aligned,
    maps::{Array, MapData, RingBuf},
    programs::UProbe,
};
use aya_usdt::Usdt;

use crate::events::{Event, c_text};

pub const STAT_BATCHES: u32 = 0;
pub const STAT_ACTIVITIES: u32 = 1;
pub const STAT_KERNELS: u32 = 2;
pub const STAT_DROPS: u32 = 3;
pub const STAT_NVTX_BATCHES: u32 = 4;
pub const STAT_NVTX_EVENTS: u32 = 5;
pub const STAT_NVTX_TRUNCATED: u32 = 6;

// The discriminants match enum probe_id in activity_parser.bpf.c.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Probe {
    ActivityBatch,
    StallReasonMap,
    CubinLoaded,
    CubinUnloaded,
    PcSampleBatch,
    Error,
    NvtxEventBatch,
    NvtxResourceName,
    KernelExecuted,
    CudaCorrelation,
    CubinLoadedFile,
    GpuConfig,
    DeviceInfo,
}

impl Probe {
    pub const ALL: [Self; 13] = [
        Self::ActivityBatch,
        Self::StallReasonMap,
        Self::CubinLoaded,
        Self::CubinUnloaded,
        Self::PcSampleBatch,
        Self::Error,
        Self::NvtxEventBatch,
        Self::NvtxResourceName,
        Self::KernelExecuted,
        Self::CudaCorrelation,
        Self::CubinLoadedFile,
        Self::GpuConfig,
        Self::DeviceInfo,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Self::ActivityBatch => "activity_batch",
            Self::StallReasonMap => "stall_reason_map",
            Self::CubinLoaded => "cubin_loaded",
            Self::CubinUnloaded => "cubin_unloaded",
            Self::PcSampleBatch => "pc_sample_batch",
            Self::Error => "error",
            Self::NvtxEventBatch => "nvtx_event_batch",
            Self::NvtxResourceName => "nvtx_resource_name",
            Self::KernelExecuted => "kernel_executed",
            Self::CudaCorrelation => "cuda_correlation",
            Self::CubinLoadedFile => "cubin_loaded_file",
            Self::GpuConfig => "gpu_config",
            Self::DeviceInfo => "device_info",
        }
    }

    pub fn for_event(event: &Event<'_>) -> Self {
        match event {
            Event::Kernel(..) => Self::ActivityBatch,
            Event::CubinLoaded(_) => Self::CubinLoaded,
            Event::CubinUnloaded(_) => Self::CubinUnloaded,
            Event::PcSample(..) => Self::PcSampleBatch,
            Event::Error(_) => Self::Error,
            Event::Nvtx(..) => Self::NvtxEventBatch,
            Event::NvtxName(_) => Self::NvtxResourceName,
            Event::KernelExecuted(..) => Self::KernelExecuted,
            Event::CudaCorrelation(..) => Self::CudaCorrelation,
            Event::CubinLoadedFile(..) => Self::CubinLoadedFile,
            Event::GpuConfig(_) => Self::GpuConfig,
            Event::DeviceInfo(_) => Self::DeviceInfo,
        }
    }
}

#[derive(Clone, Debug)]
pub enum Attachment {
    Attached(usize),
    Missing,
    Failed(String),
}

pub struct Maps {
    stats: Array<MapData, u64>,
    probe_counts: Array<MapData, u64>,
    stall_reasons: Array<MapData, [u8; 64]>,
    stall_map_loaded: Array<MapData, u32>,
}

impl Maps {
    pub fn stat(&self, key: u32) -> u64 {
        self.stats.get(&key, 0).unwrap_or_default()
    }

    pub fn probe_count(&self, probe: Probe) -> u64 {
        self.probe_counts
            .get(&(probe as u32), 0)
            .unwrap_or_default()
    }

    pub fn stall_generation(&self) -> u32 {
        self.stall_map_loaded.get(&0, 0).unwrap_or_default()
    }

    pub fn stall_names(&self) -> Option<Vec<String>> {
        let count = self.stall_map_loaded.get(&1, 0).ok()?;
        if self.stall_generation() == 0 || count == 0 {
            return None;
        }
        Some(
            (0..count)
                .map(|index| {
                    let bytes = self.stall_reasons.get(&index, 0).unwrap_or([0; 64]);
                    c_text(&bytes).into_owned()
                })
                .collect(),
        )
    }
}

pub struct Collector {
    _usdt: Usdt,
    _bpf: Ebpf,
    ring: RingBuf<MapData>,
    target: OwnedFd,
    attachments: [Attachment; Probe::ALL.len()],
    pub maps: Maps,
    pub lib: PathBuf,
    pub memlock_warning: Option<io::Error>,
}

impl Collector {
    pub fn attach(pid: i32, lib: &Path) -> Result<Self, Box<dyn Error>> {
        let file = File::open(lib)?;
        Self::attach_file(pid, &file, lib)
    }

    pub fn attach_file(pid: i32, file: &File, display_path: &Path) -> Result<Self, Box<dyn Error>> {
        // Pin the mapped inode across ELF parsing and perf_event_open. A canonical
        // path from another mount namespace need not resolve to this file here.
        let lib = PathBuf::from(format!("/proc/self/fd/{}", file.as_raw_fd()));
        let target = pidfd(pid).map_err(|err| format!("Opening PID {pid}: {err}"))?;
        let unlimited = libc::rlimit {
            rlim_cur: libc::RLIM_INFINITY,
            rlim_max: libc::RLIM_INFINITY,
        };
        // SAFETY: setrlimit reads the supplied initialized rlimit.
        let memlock_warning = (unsafe { libc::setrlimit(libc::RLIMIT_MEMLOCK, &unlimited) } == -1)
            .then(io::Error::last_os_error);

        let mut bpf = Ebpf::load(include_bytes_aligned!(concat!(
            env!("OUT_DIR"),
            "/activity_parser.bpf.o"
        )))?;
        let mut usdt = Usdt::from_ebpf(&mut bpf)?;
        let probes = usdt.probes(&lib)?;
        if !probes.iter().any(|site| {
            site.provider == "parcagpu" && Probe::ALL.iter().any(|probe| probe.name() == site.name)
        }) {
            return Err(format!(
                "No supported parcagpu USDT probes found in {}",
                display_path.display()
            )
            .into());
        }

        let attachments = Probe::ALL.map(|probe| {
            let name = probe.name();
            if !probes
                .iter()
                .any(|site| site.provider == "parcagpu" && site.name == name)
            {
                return Attachment::Missing;
            }
            match attach_probe(&mut bpf, &mut usdt, &lib, pid, name) {
                Ok(sites) => Attachment::Attached(sites),
                Err(error) => Attachment::Failed(error),
            }
        });

        let ring = RingBuf::try_from(bpf.take_map("events").ok_or("Missing events map")?)?;
        let maps = Maps {
            stats: bpf
                .take_map("stats")
                .ok_or("Missing stats map")?
                .try_into()?,
            probe_counts: bpf
                .take_map("probe_counts")
                .ok_or("Missing probe_counts map")?
                .try_into()?,
            stall_reasons: bpf
                .take_map("stall_reasons")
                .ok_or("Missing stall_reasons map")?
                .try_into()?,
            stall_map_loaded: bpf
                .take_map("stall_map_loaded")
                .ok_or("Missing stall_map_loaded map")?
                .try_into()?,
        };
        Ok(Self {
            _usdt: usdt,
            _bpf: bpf,
            ring,
            target,
            attachments,
            maps,
            lib: display_path.to_owned(),
            memlock_warning,
        })
    }

    pub fn attachment(&self, probe: Probe) -> &Attachment {
        &self.attachments[probe as usize]
    }

    // Wait for ring data or target exit. A timeout with no events returns false.
    pub fn wait(&self, timeout_ms: i32) -> io::Result<bool> {
        let mut fds = [
            libc::pollfd {
                fd: self.ring.as_raw_fd(),
                events: libc::POLLIN,
                revents: 0,
            },
            libc::pollfd {
                fd: self.target.as_raw_fd(),
                events: libc::POLLIN,
                revents: 0,
            },
        ];
        // SAFETY: poll borrows both initialized descriptors for the call.
        if unsafe { libc::poll(fds.as_mut_ptr(), fds.len() as libc::nfds_t, timeout_ms) } == -1 {
            let err = io::Error::last_os_error();
            if err.kind() != io::ErrorKind::Interrupted {
                return Err(err);
            }
        }
        Ok(fds[1].revents & (libc::POLLIN | libc::POLLHUP) != 0)
    }

    // Bound each drain so callers can service input and cancellation under load.
    pub fn drain(&mut self, mut consume: impl FnMut(Event<'_>, &Maps)) -> bool {
        for _ in 0..1024 {
            let Some(item) = self.ring.next() else {
                return true;
            };
            if let Some(event) = Event::read(&item) {
                consume(event, &self.maps);
            }
        }
        false
    }
}

fn attach_probe(
    bpf: &mut Ebpf,
    usdt: &mut Usdt,
    lib: &Path,
    pid: i32,
    probe: &str,
) -> Result<usize, String> {
    let name = format!("handle_{probe}");
    let program: &mut UProbe = bpf
        .program_mut(&name)
        .ok_or_else(|| format!("Missing BPF program {name}"))?
        .try_into()
        .map_err(|err| format!("Opening {name}: {err}"))?;
    program
        .load()
        .map_err(|err| format!("Loading {name}: {err}"))?;
    let link = usdt
        .attach(program, lib, "parcagpu", probe, Some(pid as u32))
        .map_err(|err| format!("Attaching parcagpu:{probe}: {err}"))?;
    Ok(usdt.site_count(link).expect("new attachment"))
}

fn pidfd(pid: i32) -> io::Result<OwnedFd> {
    // SAFETY: pidfd_open takes a PID and flags. On success it transfers a new fd.
    let fd = unsafe { libc::syscall(libc::SYS_pidfd_open, pid, 0u32) };
    if fd == -1 {
        return Err(io::Error::last_os_error());
    }
    Ok(unsafe { OwnedFd::from_raw_fd(fd as i32) })
}
