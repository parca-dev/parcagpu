// Copyright 2026 The Parca Authors
// SPDX-License-Identifier: Apache-2.0

// Wire layouts from test/bpf/activity_parser.bpf.c, in native byte order.
macro_rules! layout {
    ($name:ident, $size:literal, { $($field:ident: $ty:ty),* $(,)? }) => {
        #[repr(C)]
        pub struct $name {
            $(pub $field: $ty),*
        }

        const _: () = assert!(size_of::<$name>() == $size);
    };
}

macro_rules! record {
    ($name:ident, $size:literal, $fields:tt) => {
        layout!($name, $size, $fields);

        impl $name {
            pub fn read(raw: &[u8]) -> Option<Self> {
                let bytes = raw.get(..$size)?;
                // SAFETY: The size is checked above, and every field in these
                // layouts (including nested structs) accepts any bit pattern.
                Some(unsafe { bytes.as_ptr().cast::<Self>().read_unaligned() })
            }
        }
    };
}

record!(Kernel, 88, {
    _tag: u32,
    name_truncated: u32,
    start: u64,
    end: u64,
    correlation_id: u32,
    device_id: u32,
    stream_id: u32,
    graph_id: u32,
    graph_node_id: u64,
    grid: [i32; 3],
    block: [i32; 3],
    static_smem: i32,
    dynamic_smem: i32,
    registers: u32,
    _launch_pad: u32,
});

record!(Cubin, 32, {
    _tag: u32,
    _pad: u32,
    crc: u64,
    ptr: u64,
    size: u64,
});

layout!(StallReason, 8, {
    index: u32,
    samples: u32,
});

record!(PcSample, 552, {
    _tag: u32,
    stall_reason_count: u32,
    cubin_crc: u64,
    pc_offset: u64,
    function_index: u32,
    correlation_id: u32,
    stall_reasons: [StallReason; 64],
    device_id: u32,
    name_truncated: u32,
});

record!(ProbeError, 328, {
    _tag: u32,
    code: i32,
    message: [u8; 256],
    component: [u8; 64],
});

// Only the fixed header is included. Message bytes follow it immediately.
record!(Nvtx, 64, {
    _tag: u32,
    _pad: u32,
    timestamp_ns: u64,
    tid: u32,
    correlation_id: u32,
    domain: u32,
    kind: u16,
    flags: u16,
    color: u32,
    device_id: u32,
    payload: u64,
    range_id: u64,
    _message_ptr: u64,
});

record!(NvtxName, 144, {
    _tag: u32,
    kind: u32,
    id: u64,
    name: [u8; 128],
});

record!(CudaCorrelation, 16, {
    _tag: u32,
    correlation_id: u32,
    signed_cbid: i32,
    name_truncated: u32,
});

layout!(CubinFile, 4128, {
    cubin: Cubin,
    path: [u8; 4096],
});

record!(GpuConfig, 20, {
    _tag: u32,
    device_id: u32,
    sampling_factor: u32,
    clock_khz: u32,
    sm_count: u32,
});

record!(DeviceInfo, 56, {
    _tag: u32,
    device_id: u32,
    uuid: [u8; 16],
    pci_bus_id: [u8; 32],
});

#[derive(Clone, Copy)]
pub struct CapturedSymbol<'a> {
    pub bytes: &'a [u8],
    pub truncated: bool,
}

impl<'a> CapturedSymbol<'a> {
    fn read(raw: &'a [u8], truncated: u32) -> Option<Self> {
        Some(Self {
            bytes: raw.strip_suffix(b"\0")?,
            truncated: truncated != 0,
        })
    }
}

// Events are read and handled one at a time. Keep PC samples on the stack.
#[allow(clippy::large_enum_variant)]
pub enum Event<'a> {
    Kernel(Kernel, CapturedSymbol<'a>),
    CubinLoaded(Cubin),
    CubinUnloaded(Cubin),
    PcSample(PcSample, CapturedSymbol<'a>),
    Error(ProbeError),
    Nvtx(Nvtx, &'a [u8]),
    NvtxName(NvtxName),
    KernelExecuted(Kernel, CapturedSymbol<'a>),
    CudaCorrelation(CudaCorrelation, CapturedSymbol<'a>),
    // Borrow the path from the ring to avoid copying a 4 KiB record.
    CubinLoadedFile(Cubin, &'a [u8]),
    GpuConfig(GpuConfig),
    DeviceInfo(DeviceInfo),
}

impl<'a> Event<'a> {
    pub fn read(raw: &'a [u8]) -> Option<Self> {
        let tag = u32::from_ne_bytes(raw.get(..4)?.try_into().ok()?);
        Some(match tag {
            1 => {
                let event = Kernel::read(raw)?;
                let name = CapturedSymbol::read(&raw[size_of::<Kernel>()..], event.name_truncated)?;
                Self::Kernel(event, name)
            }
            2 => Self::CubinLoaded(Cubin::read(raw)?),
            3 => Self::CubinUnloaded(Cubin::read(raw)?),
            4 => {
                let event = PcSample::read(raw)?;
                let name =
                    CapturedSymbol::read(&raw[size_of::<PcSample>()..], event.name_truncated)?;
                Self::PcSample(event, name)
            }
            5 => Self::Error(ProbeError::read(raw)?),
            6 => Self::Nvtx(Nvtx::read(raw)?, c_bytes(&raw[size_of::<Nvtx>()..])),
            7 => Self::NvtxName(NvtxName::read(raw)?),
            9 => {
                let event = Kernel::read(raw)?;
                let name = CapturedSymbol::read(&raw[size_of::<Kernel>()..], event.name_truncated)?;
                Self::KernelExecuted(event, name)
            }
            10 => {
                let event = CudaCorrelation::read(raw)?;
                let name = CapturedSymbol::read(
                    &raw[size_of::<CudaCorrelation>()..],
                    event.name_truncated,
                )?;
                Self::CudaCorrelation(event, name)
            }
            11 => Self::CubinLoadedFile(
                Cubin::read(raw)?,
                c_bytes(raw.get(size_of::<Cubin>()..size_of::<CubinFile>())?),
            ),
            12 => Self::GpuConfig(GpuConfig::read(raw)?),
            13 => Self::DeviceInfo(DeviceInfo::read(raw)?),
            _ => return None,
        })
    }
}

pub fn c_bytes(bytes: &[u8]) -> &[u8] {
    bytes.split(|&b| b == 0).next().unwrap_or_default()
}

pub fn c_text(bytes: &[u8]) -> std::borrow::Cow<'_, str> {
    String::from_utf8_lossy(c_bytes(bytes))
}

pub fn uuid_text(bytes: &[u8; 16]) -> String {
    use std::fmt::Write;

    let mut uuid = String::with_capacity(36);
    for (index, byte) in bytes.iter().enumerate() {
        if matches!(index, 4 | 6 | 8 | 10) {
            uuid.push('-');
        }
        write!(uuid, "{byte:02x}").unwrap();
    }
    uuid
}

pub const NVTX_KINDS: [&str; 5] = ["push", "pop", "start", "end", "mark"];

pub fn nvtx_kind_name(kind: u16) -> &'static str {
    NVTX_KINDS
        .get(usize::from(kind).wrapping_sub(1))
        .copied()
        .unwrap_or_default()
}
