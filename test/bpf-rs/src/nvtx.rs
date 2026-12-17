// Copyright 2026 The Parca Authors
// SPDX-License-Identifier: Apache-2.0

use std::collections::{BTreeMap, HashSet};

use crate::{
    events::{NVTX_KINDS, Nvtx, NvtxName, c_bytes},
    output::quote,
};

const DOMAIN_NAME: u32 = 5;

#[derive(Default)]
pub struct Summary {
    events: u64,
    by_kind: BTreeMap<u16, u64>,
    by_domain: BTreeMap<u32, u64>,
    by_message: BTreeMap<Vec<u8>, u64>,
    tids: HashSet<u32>,
    colored: u64,
    payload_sum: u64,
    open_ranges: HashSet<u64>,
    bad_ends: u64,
    names: Vec<NvtxName>,
}

impl Summary {
    pub fn add(&mut self, event: &Nvtx, message: &[u8]) {
        self.events += 1;
        *self.by_kind.entry(event.kind).or_default() += 1;
        *self.by_domain.entry(event.domain).or_default() += 1;
        if !message.is_empty() {
            if let Some(count) = self.by_message.get_mut(message) {
                *count += 1;
            } else {
                self.by_message.insert(message.to_vec(), 1);
            }
        }
        self.tids.insert(event.tid);
        self.colored += u64::from(event.color != 0);
        self.payload_sum = self.payload_sum.wrapping_add(event.payload);
        match event.kind {
            3 => {
                self.open_ranges.insert(event.range_id);
            }
            4 if !self.open_ranges.remove(&event.range_id) => self.bad_ends += 1,
            _ => {}
        }
    }

    pub fn add_name(&mut self, name: NvtxName) {
        self.names.push(name);
    }

    pub fn print(&self, records: u64, batches: u64, truncated: u64, drops: u64) {
        println!(
            "nvtx: events={} bpf_records={records} batches={batches} truncated={truncated} drops={drops}",
            self.events
        );
        for (index, kind) in NVTX_KINDS.iter().enumerate() {
            let count = self
                .by_kind
                .get(&(index as u16 + 1))
                .copied()
                .unwrap_or_default();
            println!("nvtx kind {kind}={count}");
        }
        let domain_names: BTreeMap<_, _> = self
            .names
            .iter()
            .filter(|name| name.kind == DOMAIN_NAME)
            .map(|name| (name.id, c_bytes(&name.name)))
            .collect();
        for (&id, count) in &self.by_domain {
            let name = domain_names
                .get(&u64::from(id))
                .copied()
                .unwrap_or_default();
            println!("nvtx domain id={id} name={} events={count}", quote(name));
        }
        for (message, count) in &self.by_message {
            println!("nvtx message {} count={count}", quote(message));
        }
        println!(
            "nvtx threads={} colored={} payload_sum={} open_ranges={} bad_ends={}",
            self.tids.len(),
            self.colored,
            self.payload_sum,
            self.open_ranges.len(),
            self.bad_ends
        );
        for name in &self.names {
            println!(
                "nvtx name kind={} id=0x{:x} name={}",
                name.kind,
                name.id,
                quote(c_bytes(&name.name))
            );
        }
    }
}
