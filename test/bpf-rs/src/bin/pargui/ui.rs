// Copyright 2026 The Parca Authors
// SPDX-License-Identifier: Apache-2.0

use std::{cmp::Reverse, time::Instant};

use activity_parser::{
    collector::{Attachment, Probe},
    events::uuid_text,
};
use ratatui::{
    Frame,
    crossterm::event::KeyCode,
    layout::{Constraint, Layout, Rect},
    style::{Color, Style, Stylize},
    text::{Line, Span},
    widgets::{Block, Paragraph, Row, Table, TableState, Wrap},
};

use crate::{
    model::{Model, duration_ns, gpu_label, launch, text},
    sessions::{Session, Sessions},
};

#[derive(Clone, Copy, Default, PartialEq, Eq)]
enum Tab {
    #[default]
    Signals,
    Kernels,
    Samples,
    Processes,
}

impl Tab {
    const ALL: [Self; 4] = [Self::Signals, Self::Kernels, Self::Samples, Self::Processes];

    fn step(self, direction: isize) -> Self {
        let index = (self as isize + direction).rem_euclid(Self::ALL.len() as isize);
        Self::ALL[index as usize]
    }

    fn label(self) -> &'static str {
        match self {
            Self::Signals => " Signals ",
            Self::Kernels => " Kernels ",
            Self::Samples => " PC Samples ",
            Self::Processes => " Processes ",
        }
    }
}

pub struct Ui {
    active: Option<u64>,
    started: Instant,
    tab: Tab,
    filter: Option<Probe>,
    selection: [usize; 3],
    process_selection: Option<u64>,
    detail_offset: usize,
}

impl Ui {
    pub fn new(started: Instant, discover: bool) -> Self {
        Self {
            active: None,
            started,
            tab: if discover {
                Tab::Processes
            } else {
                Tab::Signals
            },
            filter: None,
            selection: [0; 3],
            process_selection: None,
            detail_offset: 0,
        }
    }

    pub fn key(&mut self, code: KeyCode, sessions: &Sessions) {
        match code {
            KeyCode::Left => self.tab = self.tab.step(-1),
            KeyCode::Right => self.tab = self.tab.step(1),
            KeyCode::Char('1') => self.tab = Tab::Signals,
            KeyCode::Char('2') => self.tab = Tab::Kernels,
            KeyCode::Char('3') => self.tab = Tab::Samples,
            KeyCode::Char('4') => self.tab = Tab::Processes,
            KeyCode::Enter if matches!(self.tab, Tab::Processes) => {
                if let Some(&id) = sessions.rows.keys().nth(self.process_index(sessions)) {
                    self.active = Some(id);
                    self.selection.fill(0);
                    self.filter = None;
                    self.tab = Tab::Signals;
                }
            }
            KeyCode::Up | KeyCode::Char('k') => self.move_selection(sessions, -1),
            KeyCode::Down | KeyCode::Char('j') => self.move_selection(sessions, 1),
            KeyCode::Enter if matches!(self.tab, Tab::Signals) => {
                self.filter = Probe::ALL.get(self.selection[0]).copied();
            }
            KeyCode::Esc if matches!(self.tab, Tab::Signals) => self.filter = None,
            KeyCode::PageUp => {
                self.detail_offset = self.detail_offset.saturating_sub(5);
                return;
            }
            KeyCode::PageDown => {
                self.detail_offset = self.detail_offset.saturating_add(5);
                return;
            }
            _ => return,
        }
        self.detail_offset = 0;
    }

    fn move_selection(&mut self, sessions: &Sessions, step: isize) {
        if matches!(self.tab, Tab::Processes) {
            let index = self
                .process_index(sessions)
                .saturating_add_signed(step)
                .min(sessions.rows.len().saturating_sub(1));
            self.process_selection = sessions.rows.keys().nth(index).copied();
        } else {
            let selected = &mut self.selection[self.tab as usize];
            *selected = selected.saturating_add_signed(step);
        }
    }

    fn process_index(&self, sessions: &Sessions) -> usize {
        sessions
            .rows
            .keys()
            .position(|&id| self.process_selection.is_none_or(|selected| id >= selected))
            .unwrap_or_else(|| sessions.rows.len().saturating_sub(1))
    }

    pub fn draw(&mut self, frame: &mut Frame, sessions: &Sessions, now: Instant) {
        let [title, status, body, footer] = Layout::vertical([
            Constraint::Length(1),
            Constraint::Length(1),
            Constraint::Min(0),
            Constraint::Length(1),
        ])
        .areas(frame.area());
        let mut heading = vec![" pargui  ".bold()];
        for tab in Tab::ALL {
            let span = Span::raw(tab.label());
            heading.push(if self.tab == tab {
                span.bg(Color::Cyan).fg(Color::Black).bold()
            } else {
                span
            });
        }
        frame.render_widget(Paragraph::new(Line::from(heading)), title);
        let controls = match self.tab {
            Tab::Processes => " ←→ Tabs  ↑↓ Process  Enter Inspect  PgUp/PgDn Scroll  q Quit",
            Tab::Signals => " ←→ Tabs  ↑↓ Probe  Enter Filter  Esc All  PgUp/PgDn Scroll  q Quit",
            _ => " ←→ Tabs  ↑↓ Row  PgUp/PgDn Scroll  q Quit",
        };
        frame.render_widget(Paragraph::new(controls).fg(Color::Gray), footer);
        if matches!(self.tab, Tab::Processes) {
            self.processes(frame, body, sessions);
            let live = sessions
                .rows
                .values()
                .filter(|session| session.status() == "live")
                .count();
            frame.render_widget(
                Paragraph::new(format!(" {live} live · {} listed", sessions.rows.len())),
                status,
            );
            return;
        }
        let session = self
            .active
            .and_then(|id| sessions.rows.get(&id))
            .or_else(|| {
                sessions
                    .rows
                    .values()
                    .find(|session| session.status() == "live")
            })
            .or_else(|| sessions.rows.values().next());
        let Some(session) = session else {
            frame.render_widget(
                Paragraph::new(" No parcagpu process selected · use ←/→ to open Processes"),
                status,
            );
            return;
        };
        let model = &session.model;
        let dropped = format!("  Ring drops {}", model.drops);
        let truncated = format!("  NVTX truncated {}", model.nvtx_truncated);
        frame.render_widget(
            Paragraph::new(Line::from(vec![
                format!(
                    " PID {} {} · {}",
                    session.pid,
                    text(session.name.as_bytes()),
                    session.status()
                )
                .into(),
                dropped.fg(if model.drops == 0 {
                    Color::DarkGray
                } else {
                    Color::Yellow
                }),
                truncated.fg(if model.nvtx_truncated == 0 {
                    Color::DarkGray
                } else {
                    Color::Yellow
                }),
            ])),
            status,
        );
        match self.tab {
            Tab::Signals => self.signals(frame, body, model, session, now),
            Tab::Kernels => self.kernels(frame, body, model, session),
            Tab::Samples => self.samples(frame, body, model),
            Tab::Processes => unreachable!(),
        }
    }

    fn processes(&mut self, frame: &mut Frame, area: Rect, sessions: &Sessions) {
        if sessions.rows.is_empty() {
            let message = if let Some(error) = &sessions.discovery_error {
                format!("Could not scan /proc: {error}")
            } else if sessions.scanned {
                "No processes with a mapped parcagpu shim. Watching for shims to load.".into()
            } else {
                "Scanning /proc for processes with a parcagpu shim…".into()
            };
            self.details(frame, area, "Processes", vec![message.into()]);
            return;
        }
        let [table, details] = drilldown_areas(area);
        let mut selected = self.process_index(sessions);
        let (visible, state) = select_window(&mut selected, sessions.rows.len(), table);
        let rows = sessions
            .rows
            .values()
            .skip(visible.start)
            .take(visible.len())
            .map(|session| {
                Row::new(vec![
                    session.pid.to_string(),
                    text(session.name.as_bytes()),
                    session.status().into(),
                    session.attached_probes().to_string(),
                    text(session.path.as_os_str().as_encoded_bytes()),
                ])
            });
        render_table(
            frame,
            table,
            "Processes with parcagpu",
            ["Host PID", "Process", "Status", "Probes", "Mapped shim"],
            rows,
            [
                Constraint::Length(10),
                Constraint::Length(18),
                Constraint::Length(14),
                Constraint::Length(8),
                Constraint::Min(0),
            ],
            state,
        );

        if let Some(session) = sessions.rows.values().nth(selected) {
            let mut lines = vec![
                format!(
                    "Host PID {} · {} · {}",
                    session.pid,
                    text(session.name.as_bytes()),
                    session.status()
                )
                .into(),
                text(session.path.as_os_str().as_encoded_bytes()).into(),
            ];
            if let Some(error) = &session.error {
                lines.push(error.as_str().red().into());
            }
            if let Some(error) = &sessions.discovery_error {
                lines.push(format!("Could not scan /proc: {error}").red().into());
            }
            self.details(frame, details, "Process details", lines);
        }
    }

    fn signals(
        &mut self,
        frame: &mut Frame,
        area: Rect,
        model: &Model,
        session: &Session,
        now: Instant,
    ) {
        let table_height = 16.min(area.height.saturating_mul(3) / 5);
        let [table, feed] =
            Layout::vertical([Constraint::Length(table_height), Constraint::Min(0)]).areas(area);
        let (visible, state) = select_window(&mut self.selection[0], Probe::ALL.len(), table);
        let rows = Probe::ALL[visible].iter().map(|&probe| {
            let health = &model.health[probe as usize];
            let state = match session.attachment(probe) {
                Attachment::Attached(sites) if health.calls != 0 => {
                    format!("{sites} attached").green()
                }
                Attachment::Attached(sites) => format!("{sites} attached").yellow(),
                Attachment::Missing => "Unavailable".dark_gray(),
                Attachment::Failed(_) => "Failed".red(),
            };
            let age = health.seen_at.map_or_else(
                || "—".into(),
                |seen| format!("{:.1}s ago", now.duration_since(seen).as_secs_f64()),
            );
            Row::new(vec![
                probe.name().into(),
                state,
                health.calls.to_string().into(),
                health.records.to_string().into(),
                age.into(),
            ])
        });
        render_table(
            frame,
            table,
            "Probe health",
            ["Probe", "Status", "Calls", "Records", "Last seen"],
            rows,
            [
                Constraint::Length(20),
                Constraint::Length(13),
                Constraint::Length(12),
                Constraint::Length(12),
                Constraint::Min(0),
            ],
            state,
        );

        let entries = model.recent(self.filter);
        let selected = Probe::ALL[self.selection[0]];
        let attach_error = match session.attachment(selected) {
            Attachment::Failed(error) => Some(Line::from(error.as_str().red())),
            _ => session
                .error
                .as_ref()
                .map(|error| Line::from(error.as_str().red())),
        };
        let mut lines: Vec<_> = attach_error.into_iter().collect();
        if entries.is_empty() {
            lines.push("Waiting for matching records…".dark_gray().into());
        }
        lines.extend(entries.iter().map(|entry| {
            Line::from(vec![
                format!(
                    "{:>8.2}s  ",
                    entry.time.duration_since(self.started).as_secs_f64()
                )
                .dark_gray(),
                format!("{}  ", entry.probe.name()).cyan(),
                entry.message.as_str().into(),
            ])
        }));
        let title = self.filter.map_or("Live records", Probe::name);
        self.details(frame, feed, title, lines);
    }

    fn kernels(&mut self, frame: &mut Frame, area: Rect, model: &Model, session: &Session) {
        let [table, details] = drilldown_areas(area);
        let mut entries: Vec<_> = model.kernels.iter().collect();
        entries.sort_unstable_by_key(|&(key, stats)| {
            (Reverse(stats.total_ns), Reverse(stats.executions), key)
        });
        let (visible, state) = select_window(&mut self.selection[1], entries.len(), table);
        let rows = entries[visible].iter().map(|(key, stats)| {
            Row::new(vec![
                gpu_label(key.device),
                stats.executions.to_string(),
                time_ns(stats.total_ns),
                if stats.timed > 0 {
                    time_ns(stats.total_ns / u128::from(stats.timed))
                } else {
                    "—".into()
                },
                model.display_symbol(&key.name).into_owned(),
            ])
        });
        let title = if matches!(
            session.attachment(Probe::KernelExecuted),
            Attachment::Attached(_)
        ) {
            "Observed kernels · kernel_executed"
        } else {
            "Observed kernels · activity_batch"
        };
        render_table(
            frame,
            table,
            title,
            ["Device", "Executions", "Total", "Mean", "Kernel"],
            rows,
            [
                Constraint::Length(8),
                Constraint::Length(12),
                Constraint::Length(12),
                Constraint::Length(12),
                Constraint::Min(0),
            ],
            state,
        );

        let Some((key, stats)) = entries.get(self.selection[1]).copied() else {
            self.details(
                frame,
                details,
                "Kernel details",
                vec!["Waiting for kernel records…".dark_gray().into()],
            );
            return;
        };
        let name = model.display_symbol(&key.name);
        let mut lines = vec![name.as_ref().bold().into()];
        device_details(model, key.device, &mut lines);
        if let Some(event) = stats
            .last_execution
            .as_ref()
            .or(stats.last_activity.as_ref())
        {
            lines.extend([
                format!(
                    "Latest launch  ·  stream {}  correlation {}  graph {} / node {}",
                    event.stream_id, event.correlation_id, event.graph_id, event.graph_node_id
                )
                .into(),
                format!(
                    "Latest {}  ·  peak {}  ·  timed {}/{}",
                    duration_ns(event).map_or_else(|| "—".into(), |ns| time_ns(ns.into())),
                    time_ns(stats.max_ns.into()),
                    stats.timed,
                    stats.executions
                )
                .into(),
            ]);
        }
        if let Some(event) = &stats.last_activity {
            let layout_label = if stats.last_execution.as_ref().is_none_or(|execution| {
                (
                    event.start,
                    event.end,
                    event.correlation_id,
                    event.stream_id,
                    event.graph_node_id,
                ) == (
                    execution.start,
                    execution.end,
                    execution.correlation_id,
                    execution.stream_id,
                    execution.graph_node_id,
                )
            }) {
                "Launch layout"
            } else {
                "Latest activity layout"
            };
            lines.push(
                format!(
                    "{layout_label} (correlation {})  ·  {}",
                    event.correlation_id,
                    launch(event)
                )
                .into(),
            );
        }
        if model.untracked_kernels > 0 {
            lines.push(
                format!(
                    "{} records beyond the kernel table limit",
                    model.untracked_kernels
                )
                .yellow()
                .into(),
            );
        }
        if name != key.name {
            lines.push(format!("Symbol {}", key.name).dark_gray().into());
        }
        self.details(frame, details, "Kernel details", lines);
    }

    fn samples(&mut self, frame: &mut Frame, area: Rect, model: &Model) {
        let [table, details] = drilldown_areas(area);
        let mut entries: Vec<_> = model.pcs.iter().collect();
        entries.sort_unstable_by_key(|&(&key, stats)| (Reverse(stats.samples), key));
        let (visible, state) = select_window(&mut self.selection[2], entries.len(), table);
        let rows = entries[visible].iter().map(|(key, stats)| {
            Row::new(vec![
                gpu_label(key.device),
                format!("0x{:x}", key.offset),
                stats.samples.to_string(),
                key.function.to_string(),
                model.display_symbol(&stats.name).into_owned(),
            ])
        });
        render_table(
            frame,
            table,
            "PC hotspots",
            ["Device", "Offset", "Samples", "Func ID", "Function"],
            rows,
            [
                Constraint::Length(8),
                Constraint::Length(12),
                Constraint::Length(12),
                Constraint::Length(10),
                Constraint::Min(0),
            ],
            state,
        );

        let Some((key, stats)) = entries.get(self.selection[2]).copied() else {
            self.details(
                frame,
                details,
                "Stall breakdown",
                vec!["Waiting for PC sample records…".dark_gray().into()],
            );
            return;
        };
        let name = model.display_symbol(&stats.name);
        let mut lines = vec![
            name.as_ref().bold().into(),
            format!("CRC {:016x}  ·  PC 0x{:x}  ·  {} samples across {} records  ·  latest correlation {}",
                key.crc, key.offset, stats.samples, stats.records, stats.correlation).into(),
        ];
        if let Some(path) = model.cubins.get(&key.crc).filter(|path| !path.is_empty()) {
            lines.push(path.as_str().into());
        }
        device_details(model, key.device, &mut lines);
        if let Some(config) = model.gpu_config.get(&key.device) {
            lines.push(
                format!(
                    "Sampling factor {}  ·  {} kHz  ·  {} SMs",
                    config.sampling_factor, config.clock_khz, config.sm_count
                )
                .into(),
            );
        }
        if model.stall_names.is_none() && !stats.reasons.is_empty() {
            lines.push(
                "Waiting for the shim's CUPTI stall reason table…"
                    .yellow()
                    .into(),
            );
        }
        let mut reasons: Vec<_> = stats.reasons.iter().collect();
        reasons.sort_unstable_by_key(|&(&index, &count)| (Reverse(count), index));
        for (&index, &count) in reasons {
            let name = model
                .stall_names
                .as_ref()
                .and_then(|names| names.get(index as usize))
                .filter(|name| !name.is_empty())
                .map_or_else(
                    || format!("Unknown CUPTI stall reason (index {index})"),
                    |name| text(name.as_bytes()),
                );
            let share = 100.0 * count as f64 / stats.samples as f64;
            lines.push(Line::from(vec![
                format!("{share:>5.1}%  {count:>9}  ").cyan(),
                name.into(),
            ]));
        }
        if stats.samples == 0 {
            lines.push("No stall counts in these records".dark_gray().into());
        }
        if model.untracked_pcs > 0 {
            lines.push(
                format!("{} records beyond the PC table limit", model.untracked_pcs)
                    .yellow()
                    .into(),
            );
        }
        if name != stats.name {
            lines.push(format!("Symbol {}", stats.name).dark_gray().into());
        }
        self.details(frame, details, "Stall breakdown", lines);
    }

    fn details(&mut self, frame: &mut Frame, area: Rect, title: &str, lines: Vec<Line<'_>>) {
        let block = Block::bordered().title(title);
        let paragraph = Paragraph::new(lines).wrap(Wrap { trim: false });
        let inner = block.inner(area);
        let height = paragraph.line_count(inner.width);
        self.detail_offset = self
            .detail_offset
            .min(height.saturating_sub(usize::from(inner.height)))
            .min(u16::MAX.into());
        frame.render_widget(
            paragraph
                .scroll((self.detail_offset as u16, 0))
                .block(block),
            area,
        );
    }
}

fn drilldown_areas(area: Rect) -> [Rect; 2] {
    Layout::vertical([Constraint::Percentage(57), Constraint::Percentage(43)]).areas(area)
}

fn select_window(
    selection: &mut usize,
    count: usize,
    area: Rect,
) -> (std::ops::Range<usize>, TableState) {
    *selection = (*selection).min(count.saturating_sub(1));
    let page = usize::from(area.height.saturating_sub(3)).max(1);
    let start = *selection / page * page;
    let state = TableState::default().with_selected((count > 0).then_some(*selection - start));
    (start..(start + page).min(count), state)
}

fn render_table<'a, const C: usize>(
    frame: &mut Frame,
    area: Rect,
    title: &str,
    headings: [&str; C],
    rows: impl IntoIterator<Item = Row<'a>>,
    widths: [Constraint; C],
    mut state: TableState,
) {
    let table = Table::new(rows, widths)
        .block(Block::bordered().title(title))
        .header(Row::new(headings).style(Style::new().fg(Color::Cyan).bold()))
        .row_highlight_style(Style::new().fg(Color::Black).bg(Color::Cyan));
    frame.render_stateful_widget(table, area, &mut state);
}

fn device_details(model: &Model, device: u32, lines: &mut Vec<Line<'_>>) {
    if let Some(info) = model.devices.get(&device) {
        lines.push(
            format!(
                "GPU {device}  ·  PCI {}  ·  UUID {}",
                text(&info.pci_bus_id),
                uuid_text(&info.uuid)
            )
            .into(),
        );
    }
}

fn time_ns(ns: u128) -> String {
    match ns {
        0..1_000 => format!("{ns} ns"),
        1_000..1_000_000 => format!("{:.2} µs", ns as f64 / 1_000.0),
        1_000_000..1_000_000_000 => format!("{:.2} ms", ns as f64 / 1_000_000.0),
        _ => format!("{:.2} s", ns as f64 / 1_000_000_000.0),
    }
}
