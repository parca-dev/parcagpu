// Copyright 2026 The Parca Authors
// SPDX-License-Identifier: Apache-2.0

use std::{
    borrow::Cow,
    collections::{BTreeMap, HashMap, VecDeque},
    time::Instant,
};

use activity_parser::{
    collector::{Maps, Probe, STAT_DROPS, STAT_NVTX_TRUNCATED},
    events::{
        CapturedSymbol, Cubin, DeviceInfo, Event, GpuConfig, Kernel, PcSample, c_text,
        nvtx_kind_name, uuid_text,
    },
};

const FEED_LIMIT: usize = 64;
const KERNEL_LIMIT: usize = 4096;
const PC_LIMIT: usize = 16384;

#[derive(Default)]
pub struct Health {
    pub calls: u64,
    pub records: u64,
    pub seen_at: Option<Instant>,
}

pub struct FeedEntry {
    pub sequence: u64,
    pub time: Instant,
    pub probe: Probe,
    pub message: String,
}

#[derive(Default)]
pub struct Model {
    pub health: [Health; Probe::ALL.len()],
    feed: [VecDeque<FeedEntry>; Probe::ALL.len()],
    sequence: u64,
    pub drops: u64,
    pub nvtx_truncated: u64,
    pub kernels: HashMap<KernelKey, KernelStats>,
    pub pcs: HashMap<PcKey, PcStats>,
    pub untracked_kernels: u64,
    pub untracked_pcs: u64,
    pub stall_names: Option<Vec<String>>,
    stall_generation: u32,
    pub devices: BTreeMap<u32, DeviceInfo>,
    pub gpu_config: BTreeMap<u32, GpuConfig>,
    pub cubins: HashMap<u64, String>,
    count_executed: bool,
    symbols: HashMap<String, String>,
}

#[derive(Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct KernelKey {
    pub device: u32,
    pub name: String,
}

#[derive(Default)]
pub struct KernelStats {
    pub executions: u64,
    pub timed: u64,
    pub total_ns: u128,
    pub max_ns: u64,
    pub last_execution: Option<Kernel>,
    pub last_activity: Option<Kernel>,
}

#[derive(Clone, Copy, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct PcKey {
    pub device: u32,
    pub crc: u64,
    pub function: u32,
    pub offset: u64,
}

#[derive(Default)]
pub struct PcStats {
    pub name: String,
    pub samples: u64,
    pub records: u64,
    pub correlation: u32,
    pub reasons: BTreeMap<u32, u64>,
}

impl Model {
    pub fn new(count_executed: bool) -> Self {
        Self {
            count_executed,
            ..Self::default()
        }
    }

    pub fn poll_maps(&mut self, maps: &Maps, now: Instant) {
        for probe in Probe::ALL {
            let calls = maps.probe_count(probe);
            let health = &mut self.health[probe as usize];
            if calls != health.calls {
                health.calls = calls;
                health.seen_at = Some(now);
            }
        }
        self.drops = maps.stat(STAT_DROPS);
        self.nvtx_truncated = maps.stat(STAT_NVTX_TRUNCATED);
        let generation = maps.stall_generation();
        if generation != self.stall_generation
            && let Some(names) = maps.stall_names()
        {
            self.stall_generation = generation;
            if self.stall_names.as_ref() != Some(&names) {
                let count = names.iter().filter(|name| !name.is_empty()).count();
                self.stall_names = Some(names);
                self.record(
                    Probe::StallReasonMap,
                    now,
                    format!("{count} CUPTI stall reason names loaded"),
                );
            }
        }
    }

    pub fn observe(&mut self, event: Event<'_>, now: Instant) {
        let probe = Probe::for_event(&event);
        let message = match event {
            Event::Kernel(event, name) => self.kernel(event, name, false),
            Event::KernelExecuted(event, name) => self.kernel(event, name, true),
            Event::CubinLoaded(event) => self.cubin(event, &[]),
            Event::CubinLoadedFile(event, path) => self.cubin(event, path),
            Event::CubinUnloaded(event) => {
                self.cubins.remove(&event.crc);
                format!("crc={:016x}", event.crc)
            }
            Event::PcSample(event, name) => self.pc(event, name),
            Event::Error(event) => format!(
                "{} ({}) {}",
                text(&event.component),
                event.code,
                text(&event.message)
            ),
            Event::Nvtx(event, message) => format!(
                "{} tid={} domain={} range={} corr={} @{} ns {} color=#{:08x} payload={}",
                nvtx_kind_name(event.kind),
                event.tid,
                event.domain,
                event.range_id,
                event.correlation_id,
                event.timestamp_ns,
                text(message),
                event.color,
                event.payload
            ),
            Event::NvtxName(event) => format!(
                "{}={} {}",
                nvtx_resource(event.kind),
                event.id,
                text(&event.name)
            ),
            Event::CudaCorrelation(event, symbol) => {
                let name = symbol_text(symbol);
                self.remember_symbol(&name);
                format!(
                    "corr={} cbid={} {}",
                    event.correlation_id,
                    event.signed_cbid,
                    self.display_symbol(&name)
                )
            }
            Event::GpuConfig(event) => {
                let message = format!(
                    "GPU {} sampling factor={} clock={} kHz SMs={}",
                    event.device_id, event.sampling_factor, event.clock_khz, event.sm_count
                );
                self.gpu_config.insert(event.device_id, event);
                message
            }
            Event::DeviceInfo(event) => {
                let message = format!(
                    "GPU {} PCI={} UUID={}",
                    event.device_id,
                    text(&event.pci_bus_id),
                    uuid_text(&event.uuid)
                );
                self.devices.insert(event.device_id, event);
                message
            }
        };
        self.record(probe, now, message);
    }

    fn record(&mut self, probe: Probe, time: Instant, message: String) {
        let health = &mut self.health[probe as usize];
        health.records += 1;
        health.seen_at = Some(time);
        self.sequence += 1;
        let feed = &mut self.feed[probe as usize];
        if feed.len() == FEED_LIMIT {
            feed.pop_front();
        }
        feed.push_back(FeedEntry {
            sequence: self.sequence,
            time,
            probe,
            message,
        });
    }

    pub fn recent(&self, filter: Option<Probe>) -> Vec<&FeedEntry> {
        if let Some(probe) = filter {
            return self.feed[probe as usize].iter().rev().collect();
        }
        let mut entries: Vec<_> = self.feed.iter().flatten().collect();
        entries.sort_unstable_by_key(|entry| std::cmp::Reverse(entry.sequence));
        entries
    }

    pub fn display_symbol<'a>(&'a self, raw: &'a str) -> Cow<'a, str> {
        self.symbols
            .get(raw)
            .map_or_else(|| demangle_symbol(raw), |name| Cow::Borrowed(name.as_str()))
    }

    fn remember_symbol(&mut self, raw: &str) {
        if self.symbols.len() < KERNEL_LIMIT && !self.symbols.contains_key(raw) {
            self.symbols
                .insert(raw.to_owned(), demangle_symbol(raw).into_owned());
        }
    }

    fn kernel(&mut self, event: Kernel, symbol: CapturedSymbol<'_>, executed: bool) -> String {
        let duration = duration_ns(&event);
        let name = symbol_text(symbol);
        self.remember_symbol(&name);
        let mut message = format!(
            "GPU {} stream={} corr={} {} {}",
            event.device_id,
            event.stream_id,
            event.correlation_id,
            duration.map_or_else(|| "untimed".to_owned(), |ns| format!("{ns} ns")),
            self.display_symbol(&name)
        );
        if !executed {
            message.push_str(&format!("  {}", launch(&event)));
        }
        let key = KernelKey {
            device: event.device_id,
            name,
        };
        if self.kernels.len() >= KERNEL_LIMIT && !self.kernels.contains_key(&key) {
            self.untracked_kernels += 1;
            return message;
        }

        let stats = self.kernels.entry(key).or_default();
        if executed || !self.count_executed {
            stats.executions += 1;
            if let Some(ns) = duration {
                stats.timed += 1;
                stats.total_ns += u128::from(ns);
                stats.max_ns = stats.max_ns.max(ns);
            }
        }
        let latest = if executed {
            &mut stats.last_execution
        } else {
            &mut stats.last_activity
        };
        if latest.as_ref().is_none_or(|last| event.end >= last.end) {
            *latest = Some(event);
        }
        message
    }

    fn pc(&mut self, event: PcSample, symbol: CapturedSymbol<'_>) -> String {
        let reasons = event
            .stall_reasons
            .iter()
            .take(event.stall_reason_count as usize);
        let samples = reasons
            .clone()
            .map(|reason| u64::from(reason.samples))
            .sum::<u64>();
        let key = PcKey {
            device: event.device_id,
            crc: event.cubin_crc,
            function: event.function_index,
            offset: event.pc_offset,
        };
        let name = symbol_text(symbol);
        self.remember_symbol(&name);
        let message = format!(
            "{} CRC={:016x} fn={} PC=0x{:x}  {} samples  {}",
            gpu_label(key.device),
            key.crc,
            key.function,
            key.offset,
            samples,
            self.display_symbol(&name)
        );
        if self.pcs.len() >= PC_LIMIT && !self.pcs.contains_key(&key) {
            self.untracked_pcs += 1;
            return message;
        }
        let stats = self.pcs.entry(key).or_default();
        if stats.name.is_empty() {
            stats.name = name;
        }
        stats.samples += samples;
        stats.records += 1;
        stats.correlation = event.correlation_id;
        for reason in reasons.filter(|reason| reason.samples != 0) {
            *stats.reasons.entry(reason.index).or_default() += u64::from(reason.samples);
        }
        message
    }

    fn cubin(&mut self, event: Cubin, path: &[u8]) -> String {
        let path = text(path);
        let current = self.cubins.entry(event.crc).or_default();
        if !path.is_empty() {
            current.clone_from(&path);
        }
        format!("crc={:016x} size={} B {}", event.crc, event.size, path)
    }
}

fn symbol_text(symbol: CapturedSymbol<'_>) -> String {
    let mut name = text(symbol.bytes);
    if symbol.truncated {
        name.push_str(" [truncated]");
    }
    name
}

fn demangle_symbol(raw: &str) -> Cow<'_, str> {
    if raw.ends_with(" [truncated]") {
        return Cow::Borrowed(raw);
    }
    cpp_demangle::Symbol::new(raw.as_bytes())
        .ok()
        .and_then(|symbol| symbol.demangle().ok())
        .map_or(Cow::Borrowed(raw), Cow::Owned)
}

pub fn duration_ns(event: &Kernel) -> Option<u64> {
    let duration = event.end.checked_sub(event.start)?;
    (event.start != 0 && duration > 0).then_some(duration)
}

pub fn launch(event: &Kernel) -> String {
    let [gx, gy, gz] = event.grid;
    let [bx, by, bz] = event.block;
    format!(
        "grid {gx}×{gy}×{gz}  block {bx}×{by}×{bz}  regs/thread {}  shared {} B static + {} B dynamic",
        event.registers, event.static_smem, event.dynamic_smem
    )
}

pub fn gpu_label(device: u32) -> String {
    if device == u32::MAX {
        "GPU ?".into()
    } else {
        format!("GPU {device}")
    }
}

pub fn text(bytes: &[u8]) -> String {
    c_text(bytes)
        .chars()
        .map(|ch| if ch.is_control() { ' ' } else { ch })
        .collect()
}

fn nvtx_resource(kind: u32) -> &'static str {
    match kind {
        1 => "thread",
        2 => "stream",
        3 => "device",
        4 => "kernel",
        5 => "domain",
        _ => "resource",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TEST_SYMBOL: CapturedSymbol = CapturedSymbol {
        bytes: b"work",
        truncated: false,
    };

    fn kernel() -> Kernel {
        let mut event = Kernel::read(&[0; size_of::<Kernel>()]).unwrap();
        event.start = 100;
        event.end = 250;
        event
    }

    #[test]
    fn displays_cuda_cxx_names_and_falls_back_to_the_captured_symbol() {
        let raw = "_Z10trig_stormPfiy";
        let symbol = CapturedSymbol {
            bytes: raw.as_bytes(),
            truncated: false,
        };
        let mut model = Model::new(true);
        model.observe(Event::KernelExecuted(kernel(), symbol), Instant::now());

        let key = model.kernels.keys().next().unwrap();
        assert_eq!(key.name, raw);
        assert_eq!(
            model.display_symbol(raw),
            "trig_storm(float*, int, unsigned long long)"
        );
        assert!(model.recent(None)[0].message.contains("trig_storm(float*"));
        assert_eq!(model.display_symbol("plain_kernel"), "plain_kernel");
        assert_eq!(model.display_symbol("_Z10trig"), "_Z10trig");
    }

    #[test]
    fn activity_enriches_executions_without_counting_them_twice() {
        let now = Instant::now();
        let mut model = Model::new(true);
        model.observe(Event::KernelExecuted(kernel(), TEST_SYMBOL), now);
        let mut activity = kernel();
        activity.grid = [3, 4, 1];
        model.observe(Event::Kernel(activity, TEST_SYMBOL), now);

        let stats = model.kernels.values().next().unwrap();
        assert_eq!((stats.executions, stats.timed, stats.total_ns), (1, 1, 150));
        assert_eq!(stats.last_activity.as_ref().unwrap().grid, [3, 4, 1]);
        assert_eq!(model.recent(Some(Probe::ActivityBatch)).len(), 1);

        let mut activity_only = Model::new(false);
        activity_only.observe(Event::Kernel(kernel(), TEST_SYMBOL), now);
        assert_eq!(activity_only.kernels.values().next().unwrap().executions, 1);
    }

    #[test]
    fn pc_offsets_are_function_relative_and_stall_counts_accumulate() {
        let mut model = Model::new(true);
        let now = Instant::now();
        for (function, samples) in [(7, 40), (7, 2), (8, 1)] {
            let mut sample = PcSample::read(&[0; size_of::<PcSample>()]).unwrap();
            sample.function_index = function;
            sample.pc_offset = 16;
            sample.stall_reason_count = 1;
            sample.stall_reasons[0].index = 3;
            sample.stall_reasons[0].samples = samples;
            model.observe(Event::PcSample(sample, TEST_SYMBOL), now);
        }
        assert_eq!(model.pcs.len(), 2);
        let stats = &model.pcs[&PcKey {
            device: 0,
            crc: 0,
            function: 7,
            offset: 16,
        }];
        assert_eq!(
            (stats.records, stats.samples, stats.reasons[&3]),
            (2, 42, 42)
        );
    }
}
