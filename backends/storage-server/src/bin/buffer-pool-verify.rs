//! `buffer-pool-verify`: the checks of the Rust buffer pool against its design model,
//! built with the crate's
//! `verification` feature.
//!
//! - `enumerate` (L1) enumerates every request sequence of the model's small configurations on
//!   the Rust buffer pool, checks the pool's invariants after every step, and writes each
//!   configuration's states and transitions in the model's terms for `agreement.sh` and
//!   `agreement_steps.sh`.
//! - `replay` replays the traces a Storage Server recorded (`storage_config.buffer_pool_trace`)
//!   on new buffer pools, checks every completion against the run's and the pool's invariants
//!   after every input, and writes the states each passes through for `replay.sh`.
//! - `plane` replays the same traces and writes, after every input, what the KV data plane's
//!   model reads of each pool, for `tools/verification/data-plane/scripts/trace.py`.
//!
//! Each prints one line per configuration or trace and exits non-zero at the first failure.

use std::fs::File;
use std::io::{BufWriter, Write as _};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::Parser as _;
use storage_server::buffer_pool::{enumeration, plane, replay};

#[derive(Debug, clap::Parser)]
#[command(name = "buffer-pool-verify")]
enum Verify {
    /// Enumerate every request sequence of the named configurations (every one when none is
    /// named: core, copies, handoff, tiers, cross, parts, trial).
    Enumerate {
        /// Write each configuration's states (`<name>.txt`), its transitions with their inputs
        /// (`<name>.steps`) and a transition the model does not allow (`forged.steps`) here.
        #[arg(long)]
        states: Option<PathBuf>,
        configurations: Vec<String>,
    },
    /// Replay every trace (`<deployment>.inputs` beside its `<deployment>.completions`) in a
    /// directory.
    Replay {
        /// The directory the Storage Server recorded its traces in.
        traces: PathBuf,
        /// Write the states each replay passes through (`<deployment>.steps`) here.
        #[arg(long)]
        states: Option<PathBuf>,
    },
    /// Hand every trace's pool over at every `every`-th input, as a Storage Server's switchover
    /// does, and check that each successor goes on as the run did for the next `span` inputs
    /// (`buffer_pool::replay::handover`).
    Handover {
        /// The directory the Storage Server recorded its traces in.
        traces: PathBuf,
        #[arg(long, default_value_t = 1000)]
        every: usize,
        #[arg(long, default_value_t = 2000)]
        span: usize,
    },
    /// Write what the KV data plane's model reads of each trace's pool, after every input
    /// (`<deployment>.plane` in `out`), for every trace in a directory.
    Plane {
        /// The directory the Storage Server recorded its traces in.
        traces: PathBuf,
        /// The directory the views are written to.
        out: PathBuf,
    },
}

fn main() -> ExitCode {
    let result = match Verify::parse() {
        Verify::Enumerate {
            states,
            configurations,
        } => enumerate(&configurations, states.as_deref()),
        Verify::Replay { traces, states } => replay_all(&traces, states.as_deref()),
        Verify::Handover {
            traces,
            every,
            span,
        } => handover_all(&traces, every, span),
        Verify::Plane { traces, out } => plane_all(&traces, &out),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(failure) => {
            eprintln!("{failure}");
            ExitCode::FAILURE
        }
    }
}

fn enumerate(configurations: &[String], states: Option<&Path>) -> Result<(), String> {
    for (shape, (states, transitions)) in enumeration::enumerate(configurations, states)? {
        println!("{shape}: {states} states, {transitions} transitions");
    }
    Ok(())
}

/// The traces of `traces` (`<deployment>.inputs`), by deployment, in the order of their names.
fn traces_in(traces: &Path) -> Result<Vec<(String, PathBuf)>, String> {
    let listed =
        std::fs::read_dir(traces).map_err(|error| format!("{}: {error}", traces.display()))?;
    let mut found = Vec::new();
    for entry in listed {
        let path = entry
            .map_err(|error| format!("{}: {error}", traces.display()))?
            .path();
        let name = path
            .file_stem()
            .map(|stem| stem.to_string_lossy().into_owned());
        if let Some(name) = name
            && path
                .extension()
                .is_some_and(|extension| extension == "inputs")
        {
            found.push((name, path));
        }
    }
    found.sort();
    if found.is_empty() {
        return Err(format!("{} holds no trace", traces.display()));
    }
    Ok(found)
}

/// Writes the data plane's view of each trace of `traces` into `out`.
fn plane_all(traces: &Path, out: &Path) -> Result<(), String> {
    std::fs::create_dir_all(out).map_err(|error| format!("{}: {error}", out.display()))?;
    for (name, inputs) in traces_in(traces)? {
        let path = out.join(format!("{name}.plane"));
        let file = File::create(&path).map_err(|error| format!("{}: {error}", path.display()))?;
        let mut written = BufWriter::new(file);
        let replayed =
            plane::observe(&inputs, &mut written).map_err(|error| format!("{name}: {error}"))?;
        written
            .flush()
            .map_err(|error| format!("{name}: {error}"))?;
        println!("viewed {name}: {replayed} inputs");
    }
    Ok(())
}

/// Replays each trace of `traces` in the order of their names.
fn handover_all(traces: &Path, every: usize, span: usize) -> Result<(), String> {
    for (name, inputs) in traces_in(traces)? {
        let (checked, inputs) = replay::handover(&inputs, every, span)
            .map_err(|difference| format!("{name}: {difference}"))?;
        println!(
            "handed {name} over {checked} times in {inputs} inputs: every successor went on as the run did"
        );
    }
    Ok(())
}

fn replay_all(traces: &Path, states: Option<&Path>) -> Result<(), String> {
    let found = traces_in(traces)?;
    for (name, inputs) in found {
        let mut written = match states {
            Some(directory) => {
                let path = directory.join(format!("{name}.steps"));
                let file =
                    File::create(&path).map_err(|error| format!("{}: {error}", path.display()))?;
                Some(BufWriter::new(file))
            }
            None => None,
        };
        let (replayed, requests) = replay::replay(
            &inputs,
            written.as_mut().map(|file| file as &mut dyn std::io::Write),
        )
        .map_err(|difference| format!("{name}: {difference}"))?;
        if let Some(file) = &mut written {
            file.flush().map_err(|error| format!("{name}: {error}"))?;
        }
        println!(
            "replayed {name}: {} inputs ({} requests), every completion and respond equal, every check and the region condition clean",
            replayed, requests
        );
    }
    Ok(())
}
