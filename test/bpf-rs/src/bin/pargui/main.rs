// Copyright 2026 The Parca Authors
// SPDX-License-Identifier: Apache-2.0

mod discovery;
mod model;
mod sessions;
mod ui;

use std::{
    env,
    error::Error,
    io::{self, IsTerminal},
    path::PathBuf,
    process::ExitCode,
    time::{Duration, Instant},
};

use activity_parser::signals;
use discovery::Discovery;
use ratatui::{
    DefaultTerminal,
    crossterm::event::{self, Event, KeyCode, KeyEventKind, KeyModifiers},
};
use sessions::{Session, Sessions};
use ui::Ui;

const USAGE: &str = "Usage: pargui [--pid PID [--lib PATH]]

With no arguments, discover processes that have loaded a parcagpu shim.
--pid limits discovery to one host PID.
--lib overrides shim discovery for the specified PID.";

#[derive(Default)]
struct Args {
    pid: Option<i32>,
    lib: Option<PathBuf>,
}

fn args() -> Result<Option<Args>, Box<dyn Error>> {
    let mut args = env::args_os().skip(1);
    let mut parsed = Args::default();
    while let Some(flag) = args.next() {
        match flag.to_str() {
            Some("-h" | "--help") => return Ok(None),
            Some("-pid" | "--pid") => {
                let value = args.next().ok_or("missing PID")?;
                parsed.pid = Some(value.to_str().ok_or("invalid PID")?.parse::<i32>()?);
            }
            Some("-lib" | "--lib") => {
                parsed.lib = Some(PathBuf::from(args.next().ok_or("missing library path")?))
            }
            _ => return Err(format!("unknown option {}", flag.to_string_lossy()).into()),
        }
    }
    if parsed.pid.is_some_and(|pid| pid <= 0) {
        return Err("PID must be positive".into());
    }
    if parsed.lib.is_some() && parsed.pid.is_none() {
        return Err("--lib requires --pid".into());
    }
    Ok(Some(parsed))
}

fn run(args: Args) -> Result<(), Box<dyn Error>> {
    if !io::stdin().is_terminal() || !io::stdout().is_terminal() {
        return Err("pargui requires an interactive terminal".into());
    }
    signals::install()?;
    let mut sessions = Sessions::default();
    let discovery = match (args.pid, args.lib.as_deref()) {
        (Some(pid), Some(lib)) => {
            sessions.add(Session::manual(pid, lib)?);
            None
        }
        (pid, _) => Some(Discovery::start(pid)),
    };
    let mut terminal = match ratatui::try_init() {
        Ok(terminal) => terminal,
        Err(error) => {
            ratatui::restore();
            return Err(error.into());
        }
    };
    let result = run_ui(&mut sessions, discovery.as_ref(), &mut terminal);
    let restored = ratatui::try_restore();
    result?;
    Ok(restored?)
}

fn run_ui(
    sessions: &mut Sessions,
    discovery: Option<&Discovery>,
    terminal: &mut DefaultTerminal,
) -> io::Result<()> {
    let started = Instant::now();
    let mut next_frame = started;
    let mut ui = Ui::new(started, discovery.is_some());
    while !signals::stopped() {
        let now = Instant::now();
        let refresh = now >= next_frame;
        let drained = sessions.pump(now, refresh);
        if let Some(discovery) = discovery {
            if let Ok(scan) = discovery.scans.try_recv() {
                sessions.scan(scan, now);
            }
            sessions.attach_next(now);
        }
        if refresh {
            terminal.draw(|frame| ui.draw(frame, sessions, now))?;
            next_frame = now + Duration::from_millis(100);
        }

        let input_wait = if drained {
            Duration::from_millis(10)
        } else {
            Duration::ZERO
        };
        if !event::poll(input_wait)? {
            continue;
        }
        match event::read()? {
            Event::Key(key) if key.kind != KeyEventKind::Release => {
                if key.code == KeyCode::Char('q')
                    || (key.code == KeyCode::Char('c')
                        && key.modifiers.contains(KeyModifiers::CONTROL))
                {
                    break;
                }
                ui.key(key.code, sessions);
                next_frame = now;
            }
            Event::Resize(..) => next_frame = now,
            _ => {}
        }
    }
    Ok(())
}

fn main() -> ExitCode {
    match args() {
        Ok(None) => println!("{USAGE}"),
        Ok(Some(args)) => {
            if let Err(error) = run(args) {
                eprintln!("pargui: {error}");
                return ExitCode::FAILURE;
            }
        }
        Err(error) => {
            eprintln!("pargui: {error}\n{USAGE}");
            return ExitCode::FAILURE;
        }
    }
    ExitCode::SUCCESS
}
