// Copyright 2026 The Parca Authors
// SPDX-License-Identifier: Apache-2.0

use std::{
    collections::{BTreeMap, VecDeque},
    error::Error,
    io,
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

use activity_parser::collector::{Attachment, Collector, Probe};

use crate::{
    discovery::{Candidate, Scan, TargetId},
    model::Model,
};

pub struct Session {
    pub pid: i32,
    pub name: String,
    pub path: PathBuf,
    pub model: Model,
    pub attachments: [Attachment; Probe::ALL.len()],
    pub error: Option<String>,
    collector: Option<Collector>,
    target: Option<TargetId>,
    retry_at: Instant,
    unmapped: bool,
    ended_at: Option<Instant>,
}

impl Session {
    pub fn manual(pid: i32, path: &Path) -> Result<Self, Box<dyn Error>> {
        let name = std::fs::read_to_string(format!("/proc/{pid}/comm"))
            .unwrap_or_default()
            .trim_end()
            .to_owned();
        let mut session = Self::new(pid, name, path.to_owned(), None);
        session.begin(Collector::attach(pid, path)?);
        Ok(session)
    }

    fn new(pid: i32, name: String, path: PathBuf, target: Option<TargetId>) -> Self {
        Self {
            pid,
            name,
            path,
            target,
            model: Model::default(),
            attachments: Probe::ALL.map(|_| Attachment::Missing),
            error: None,
            collector: None,
            retry_at: Instant::now(),
            unmapped: false,
            ended_at: None,
        }
    }

    fn begin(&mut self, collector: Collector) {
        self.attachments = Probe::ALL.map(|probe| collector.attachment(probe).clone());
        if let Some(error) = self
            .attachments
            .iter()
            .find_map(|attachment| match attachment {
                Attachment::Failed(error) => Some(error),
                _ => None,
            })
            && self.attached_probes() == 0
        {
            self.error = Some(error.clone());
            return;
        }
        self.error = None;
        self.model = Model::new(matches!(
            self.attachment(Probe::KernelExecuted),
            Attachment::Attached(_)
        ));
        self.collector = Some(collector);
    }

    pub fn attachment(&self, probe: Probe) -> &Attachment {
        &self.attachments[probe as usize]
    }

    pub fn attached_probes(&self) -> usize {
        self.attachments
            .iter()
            .filter(|attachment| matches!(attachment, Attachment::Attached(_)))
            .count()
    }

    pub fn status(&self) -> &'static str {
        match (self.ended_at, self.unmapped, self.collector.is_some()) {
            (Some(_), true, _) => "unmapped",
            (Some(_), false, _) => "exited",
            (None, _, true) => "live",
            (None, _, false) => "attach failed",
        }
    }

    fn pump(&mut self, now: Instant, refresh: bool) -> io::Result<bool> {
        let Some(collector) = self.collector.as_mut() else {
            return Ok(true);
        };
        let exited = collector.wait(0)?;
        let drained = collector.drain(|event, _| self.model.observe(event, now));
        let finished = drained && (exited || self.unmapped);
        if refresh || finished {
            self.model.poll_maps(&collector.maps, now);
        }
        if finished {
            self.collector = None;
            self.ended_at = Some(now);
        }
        Ok(drained)
    }
}

#[derive(Default)]
pub struct Sessions {
    pub rows: BTreeMap<u64, Session>,
    pub discovery_error: Option<String>,
    pub scanned: bool,
    next_row: u64,
    pending: VecDeque<Candidate>,
}

impl Sessions {
    pub fn add(&mut self, session: Session) {
        self.rows.insert(self.next_row, session);
        self.next_row += 1;
    }

    pub fn scan(&mut self, result: io::Result<Scan>, now: Instant) {
        self.scanned = true;
        let mut scan = match result {
            Ok(scan) => scan,
            Err(error) => {
                self.discovery_error = Some(error.to_string());
                return;
            }
        };
        self.discovery_error = None;
        for session in self
            .rows
            .values_mut()
            .filter(|session| session.ended_at.is_none())
        {
            let Some(target) = session.target else {
                continue;
            };
            if scan.mapping_gone(target) {
                session.unmapped = true;
                if session.collector.is_none() {
                    session.ended_at = Some(now);
                }
            } else if session.collector.is_none()
                && !scan
                    .candidates
                    .iter()
                    .any(|candidate| candidate.id == target)
            {
                session.ended_at = Some(now);
            }
        }
        self.pending = std::mem::take(&mut scan.candidates).into();
    }

    pub fn attach_next(&mut self, now: Instant) {
        while let Some(candidate) = self.pending.pop_front() {
            let existing = self.rows.iter_mut().find_map(|(_, session)| {
                (session.target == Some(candidate.id) && session.ended_at.is_none())
                    .then_some(session)
            });
            if let Some(session) = existing {
                if session.collector.is_some() || now < session.retry_at {
                    continue;
                }
                try_attach(session, &candidate, now);
            } else if candidate.same_process() {
                let mut session = Session::new(
                    candidate.id.pid,
                    candidate.name.clone(),
                    candidate.path.clone(),
                    Some(candidate.id),
                );
                try_attach(&mut session, &candidate, now);
                self.add(session);
            }
            break;
        }
    }

    pub fn pump(&mut self, now: Instant, refresh: bool) -> bool {
        let mut drained = true;
        for session in self.rows.values_mut() {
            match session.pump(now, refresh) {
                Ok(empty) => drained &= empty,
                Err(error) => {
                    session.error = Some(error.to_string());
                    session.collector = None;
                    session.ended_at = Some(now);
                }
            }
        }
        if refresh {
            let mut finished: Vec<_> = self
                .rows
                .iter()
                .filter_map(|(&id, session)| session.ended_at.map(|time| (time, id)))
                .collect();
            finished.sort_unstable();
            for (_, id) in finished.into_iter().rev().skip(8) {
                self.rows.remove(&id);
            }
        }
        drained
    }
}

fn try_attach(session: &mut Session, candidate: &Candidate, now: Instant) {
    session.retry_at = now + Duration::from_secs(10);
    let result = (|| {
        let file = candidate.open()?;
        let collector = Collector::attach_file(candidate.id.pid, &file, &candidate.path)?;
        if !candidate.same_process() {
            return Err("process exited during attach".into());
        }
        Ok::<_, Box<dyn Error>>(collector)
    })();
    match result {
        Ok(collector) => session.begin(collector),
        Err(error) => session.error = Some(error.to_string()),
    }
}
