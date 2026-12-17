// Copyright 2026 The Parca Authors
// SPDX-License-Identifier: Apache-2.0

use std::{
    collections::{HashMap, HashSet},
    ffi::OsStr,
    fs::{self, File, OpenOptions},
    io,
    os::{
        fd::AsRawFd,
        unix::{
            ffi::OsStrExt,
            fs::{MetadataExt, OpenOptionsExt},
        },
    },
    path::{Path, PathBuf},
    sync::mpsc::{self, Receiver, RecvTimeoutError, Sender},
    thread,
    time::Duration,
};

use activity_parser::collector::Probe;
use object::{
    Endianness, Object, ObjectSection,
    elf::FileHeader64,
    read::{ReadCache, elf::NoteIterator},
};

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
struct Inode {
    major: u32,
    minor: u32,
    number: u64,
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct TargetId {
    pub pid: i32,
    start_time: u64,
    inode: Inode,
}

pub struct Candidate {
    pub id: TargetId,
    pub name: String,
    pub path: PathBuf,
    mapping: Mapping,
}

impl Candidate {
    pub fn open(&self) -> io::Result<File> {
        if start_time(self.id.pid)? != self.id.start_time {
            return Err(io::Error::other("process changed during discovery"));
        }
        self.mapping.open(self.id.pid)
    }

    pub fn same_process(&self) -> bool {
        start_time(self.id.pid).is_ok_and(|time| time == self.id.start_time)
    }
}

struct Mapping {
    path: PathBuf,
    range: String,
    inode: Inode,
}

impl Mapping {
    fn open(&self, pid: i32) -> io::Result<File> {
        let proc = PathBuf::from(format!("/proc/{pid}"));
        let mapped = proc.join("map_files").join(&self.range);
        let root = proc
            .join("root")
            .join(self.path.strip_prefix("/").expect("absolute map path"));
        self.open_verified(&mapped)
            .or_else(|_| self.open_verified(&root))
    }

    fn open_verified(&self, path: &Path) -> io::Result<File> {
        let pinned = OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_PATH)
            .open(path)?;
        let meta = pinned.metadata()?;
        let identity = Inode {
            major: libc::major(meta.dev()),
            minor: libc::minor(meta.dev()),
            number: meta.ino(),
        };
        if !meta.is_file() || identity != self.inode {
            return Err(io::Error::other(format!(
                "{} no longer points to the mapped file",
                path.display()
            )));
        }
        File::open(format!("/proc/self/fd/{}", pinned.as_raw_fd()))
    }
}

pub struct Scan {
    pub candidates: Vec<Candidate>,
    // A readable snapshot can confirm an existing mapping was unloaded.
    mapped: HashMap<(i32, u64), HashSet<Inode>>,
}

impl Scan {
    pub fn mapping_gone(&self, target: TargetId) -> bool {
        self.mapped
            .get(&(target.pid, target.start_time))
            .is_some_and(|map| !map.contains(&target.inode))
    }
}

pub struct Discovery {
    pub scans: Receiver<io::Result<Scan>>,
    _stop: Sender<()>,
}

impl Discovery {
    pub fn start(pid: Option<i32>) -> Self {
        let (result, scans) = mpsc::sync_channel(1);
        let (stop, shutdown) = mpsc::channel();
        thread::spawn(move || {
            let mut cache = HashMap::new();
            loop {
                let scan = scan(pid, &mut cache);
                if result.send(scan).is_err() {
                    return;
                }
                if !matches!(
                    shutdown.recv_timeout(Duration::from_secs(2)),
                    Err(RecvTimeoutError::Timeout)
                ) {
                    return;
                }
            }
        });
        Self { scans, _stop: stop }
    }
}

fn scan(pid: Option<i32>, cache: &mut HashMap<Inode, bool>) -> io::Result<Scan> {
    let pids = match pid {
        Some(pid) => vec![pid],
        None => fs::read_dir("/proc")?
            .filter_map(|entry| entry.ok()?.file_name().to_str()?.parse::<i32>().ok())
            .collect(),
    };
    let mut found = Scan {
        candidates: Vec::new(),
        mapped: HashMap::new(),
    };
    let mut seen_inodes = HashSet::new();
    for pid in pids {
        let Ok(start) = start_time(pid) else { continue };
        let Ok(maps) = fs::read(format!("/proc/{pid}/maps")) else {
            continue;
        };
        if !start_time(pid).is_ok_and(|current| current == start) {
            continue;
        }
        let mut inodes = HashSet::new();
        for mapping in maps.split(|&byte| byte == b'\n').filter_map(parse_mapping) {
            if !inodes.insert(mapping.inode) {
                continue;
            }
            seen_inodes.insert(mapping.inode);
            let shim = if let Some(&known) = cache.get(&mapping.inode) {
                known
            } else {
                let Ok(file) = mapping.open(pid) else {
                    continue;
                };
                let known = has_parcagpu_notes(file);
                cache.insert(mapping.inode, known);
                known
            };
            if shim {
                let name = fs::read_to_string(format!("/proc/{pid}/comm"))
                    .unwrap_or_default()
                    .trim_end()
                    .to_owned();
                found.candidates.push(Candidate {
                    id: TargetId {
                        pid,
                        start_time: start,
                        inode: mapping.inode,
                    },
                    name,
                    path: mapping.path.clone(),
                    mapping,
                });
            }
        }
        found.mapped.insert((pid, start), inodes);
    }
    cache.retain(|inode, _| seen_inodes.contains(inode));
    found
        .candidates
        .sort_unstable_by_key(|candidate| candidate.id);
    Ok(found)
}

fn start_time(pid: i32) -> io::Result<u64> {
    let stat = fs::read(format!("/proc/{pid}/stat"))?;
    stat.rsplit(|&byte| byte == b')')
        .next()
        .and_then(|tail| {
            tail.split(|byte| byte.is_ascii_whitespace())
                .filter(|field| !field.is_empty())
                .nth(19)
        })
        .and_then(|value| std::str::from_utf8(value).ok()?.parse().ok())
        .ok_or_else(|| io::Error::other("invalid process start time"))
}

fn parse_mapping(mut line: &[u8]) -> Option<Mapping> {
    fn field<'a>(line: &mut &'a [u8]) -> Option<&'a str> {
        let end = line.iter().position(u8::is_ascii_whitespace)?;
        let token = std::str::from_utf8(&line[..end]).ok()?;
        *line = line[end..].trim_ascii_start();
        Some(token)
    }

    let range = field(&mut line)?;
    let perms = field(&mut line)?;
    if perms.as_bytes().get(2) != Some(&b'x') {
        return None;
    }
    let _offset = field(&mut line)?;
    let (major, minor) = field(&mut line)?.split_once(':')?;
    let inode = Inode {
        major: u32::from_str_radix(major, 16).ok()?,
        minor: u32::from_str_radix(minor, 16).ok()?,
        number: field(&mut line)?.parse().ok()?,
    };
    let path = line.strip_suffix(b" (deleted)").unwrap_or(line);
    if !path.starts_with(b"/") || inode.number == 0 {
        return None;
    }
    Some(Mapping {
        path: PathBuf::from(OsStr::from_bytes(path)),
        range: range.to_owned(),
        inode,
    })
}

fn has_parcagpu_notes(file: File) -> bool {
    // Read the ELF headers and note section on demand. Scans also visit large
    // CUDA binaries and must not load every mapped library into memory.
    let cache = ReadCache::new(file);
    let Ok(object::File::Elf64(elf)) = object::File::parse(&cache) else {
        return false;
    };
    let Some(section) = elf.section_by_name(".note.stapsdt") else {
        return false;
    };
    let Ok(data) = section.data() else {
        return false;
    };
    let Ok(mut notes) =
        NoteIterator::<FileHeader64<Endianness>>::new(elf.endian(), section.align(), data)
    else {
        return false;
    };
    while let Ok(Some(note)) = notes.next() {
        if note.name() != b"stapsdt" || note.n_type(elf.endian()) != 3 {
            continue;
        }
        // The 64-bit SystemTap descriptor starts with three addresses.
        let Some(strings) = note.desc().get(24..) else {
            continue;
        };
        let Some(rest) = strings.strip_prefix(b"parcagpu\0") else {
            continue;
        };
        let Some(end) = rest.iter().position(|&byte| byte == 0) else {
            continue;
        };
        let name = &rest[..end];
        if Probe::ALL
            .iter()
            .any(|probe| probe.name().as_bytes() == name)
        {
            return true;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_executable_mappings_with_spaces_and_deleted_marker() {
        let map =
            parse_mapping(b"1000-2000 r-xp 00002000 00:3a 123    /opt/my app/shim.so (deleted)")
                .unwrap();
        assert_eq!(map.path, Path::new("/opt/my app/shim.so"));
        assert_eq!(map.range, "1000-2000");
        assert_eq!(
            map.inode,
            Inode {
                major: 0,
                minor: 58,
                number: 123
            }
        );
        assert!(parse_mapping(b"1000-2000 rw-p 0000 00:3a 123 /opt/shim.so").is_none());
    }
}
