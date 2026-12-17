// Copyright 2026 The Parca Authors
// SPDX-License-Identifier: Apache-2.0

use std::{
    collections::{BTreeMap, HashMap},
    fs::File,
    io::{self, Write},
    os::unix::fs::FileExt,
    process::{Command, Stdio},
};

use crate::{events::Cubin, output::quote};

#[derive(Default)]
struct LineTable {
    files: Vec<String>,
    rows: Vec<LineEntry>,
}

struct LineEntry {
    address: u64,
    file: usize,
    line: u32,
}

struct CubinInfo {
    size: u64,
    lines: LineTable,
    path: Option<Vec<u8>>,
}

#[derive(Default)]
pub struct Cubins(BTreeMap<u64, CubinInfo>);

impl Cubins {
    pub fn load(&mut self, pid: u32, event: Cubin, path: Option<&[u8]>) {
        let Cubin { crc, ptr, size, .. } = event;
        if let Some(info) = self.0.get_mut(&crc) {
            if let Some(path) = path.filter(|path| !path.is_empty()) {
                info.path = Some(path.to_vec());
            }
            return;
        }

        let data = match read_memory(pid, ptr, size) {
            Ok(data) => data,
            Err(err) => {
                log!(
                    "  [CUBIN] failed to read cubin 0x{crc:x} ({size} bytes) from pid {pid}: {err}"
                );
                return;
            }
        };
        let lines = match dwarf_lines(&data) {
            Ok(lines) => {
                log!(
                    "  [CUBIN] 0x{crc:x} loaded ({size} bytes), {} line entries, {} files",
                    lines.rows.len(),
                    lines.files.len()
                );
                lines
            }
            Err(err) => {
                log!("  [CUBIN] 0x{crc:x} loaded ({size} bytes), no line info: {err}");
                LineTable::default()
            }
        };
        self.0.insert(
            crc,
            CubinInfo {
                size,
                lines,
                path: path.filter(|path| !path.is_empty()).map(<[u8]>::to_vec),
            },
        );
    }

    pub fn unload(&mut self, crc: u64) {
        self.0.remove(&crc);
        log!("  [CUBIN] 0x{crc:x} unloaded");
    }

    pub fn resolve(&self, crc: u64, offset: u64) -> Option<(&str, u32)> {
        let table = &self.0.get(&crc)?.lines;
        let index = table.rows.partition_point(|row| row.address <= offset);
        let row = table.rows.get(index.checked_sub(1)?)?;
        Some((&table.files[row.file], row.line))
    }

    pub fn print(&self) {
        if self.0.is_empty() {
            log!("  cubins: none loaded");
            return;
        }
        log!("  cubins loaded: {}", self.0.len());
        for (&crc, info) in &self.0 {
            let path = info
                .path
                .as_ref()
                .map_or_else(String::new, |path| format!(" path={}", quote(path)));
            let LineTable { files, rows } = &info.lines;
            log!(
                "    crc=0x{crc:x} size={} lines={} files=[{}]{path}",
                info.size,
                rows.len(),
                files.join(" ")
            );
            for row in rows.iter().take(10) {
                log!(
                    "      0x{:04x} -> {}:{}",
                    row.address,
                    files[row.file],
                    row.line
                );
            }
            if rows.len() > 10 {
                log!("      ... and {} more entries", rows.len() - 10);
            }
        }
    }
}

fn read_memory(pid: u32, address: u64, size: u64) -> io::Result<Vec<u8>> {
    // The shared BPF program applies the same limit.
    if !(1..=64 * 1024 * 1024).contains(&size) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid cubin size",
        ));
    }
    let mem = File::open(format!("/proc/{pid}/mem"))?;
    let mut data = vec![0; size as usize];
    mem.read_exact_at(&mut data, address)?;
    Ok(data)
}

fn dwarf_lines(data: &[u8]) -> io::Result<LineTable> {
    let mut child = Command::new("llvm-dwarfdump")
        .args(["--debug-line", "-"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;
    // llvm-dwarfdump reads the entire ELF before emitting its line tables.
    let written = child.stdin.take().expect("piped stdin").write_all(data);
    let output = child.wait_with_output()?;
    if !output.status.success() {
        return Err(io::Error::other(format!(
            "llvm-dwarfdump: {}",
            output.status
        )));
    }
    written?;

    let mut table = LineTable::default();
    let mut file_numbers = HashMap::new();
    let mut file_number = None;
    for line in String::from_utf8_lossy(&output.stdout).lines() {
        if line.starts_with("debug_line[") {
            file_numbers.clear();
            file_number = None;
        } else if let Some(index) = line.trim_start().strip_prefix("file_names[") {
            file_number = index
                .split(']')
                .next()
                .and_then(|index| index.trim().parse::<u32>().ok());
        } else if let Some(name) = line.trim_start().strip_prefix("name: ") {
            if let Some(number) = file_number.take() {
                let name = name.trim_matches('"');
                let index = table
                    .files
                    .iter()
                    .position(|file| file == name)
                    .unwrap_or_else(|| {
                        table.files.push(name.to_owned());
                        table.files.len() - 1
                    });
                file_numbers.insert(number, index);
            }
        } else if let Some(row) = line.strip_prefix("0x") {
            let mut fields = row.split_whitespace();
            let (Some(address), Some(line), Some(number)) =
                (fields.next(), fields.next(), fields.nth(1))
            else {
                continue;
            };
            if let (Ok(address), Ok(line), Ok(number)) = (
                u64::from_str_radix(address, 16),
                line.parse(),
                number.parse(),
            ) && let Some(&file) = file_numbers.get(&number)
            {
                table.rows.push(LineEntry {
                    address,
                    file,
                    line,
                });
            }
        }
    }
    if table.rows.is_empty() {
        return Err(io::Error::other("no line entries found"));
    }
    table.rows.sort_by_key(|row| row.address);
    Ok(table)
}
