//! `device-verify`: the check of engines' memory traces (`platform::trace`, written by a
//! process that starts with `EVOSERVE_MEMORY_TRACE` naming a directory) against the device
//! interface's machine (`evoserve_core::device::DeviceModel`, `tools/verification/device`),
//! built with the crate's `verification` feature.
//!
//! `device-verify check TRACES [--steps DIR] [--pool DIR]` replays every `*.trace` of the
//! directory `TRACES` on a new machine and prints one line per trace: `ok` when the machine took
//! every record, else `FAIL` with the refusals by rule and the first records refused. With
//! `--steps`, each trace's inputs go to `DIR/<trace>.steps` for the model check
//! (`tools/verification/device/scripts/trace.py`). With `--pool`, the `completed` words of
//! every buffer pool trace under `DIR` (`<deployment>.inputs`, `storage_config.buffer_pool_trace`)
//! are joined against the traces' reports: a word above what every rank of its group had
//! reported by then fails. Exits non-zero when any trace or join fails.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufWriter, Write as _};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::Parser as _;
use storage_server::buffer_pool::replay;
use storage_server::device_trace;

#[derive(Debug, clap::Parser)]
#[command(name = "device-verify")]
enum Verify {
    /// Check every memory trace (`*.trace`) of a directory.
    Check {
        /// The directory the traced processes wrote their traces in.
        traces: PathBuf,
        /// Write each trace's inputs (`<trace>.steps`) here.
        #[arg(long)]
        steps: Option<PathBuf>,
        /// Join the reports with the buffer pool traces under this directory.
        #[arg(long)]
        pool: Option<PathBuf>,
    },
}

fn main() -> ExitCode {
    let Verify::Check {
        traces,
        steps,
        pool,
    } = Verify::parse();
    match check_all(&traces, steps.as_deref(), pool.as_deref()) {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}

/// The files of `directory` and its subdirectories whose extension is `extension`, by name.
fn files(directory: &Path, extension: &str) -> Result<Vec<PathBuf>, String> {
    let mut found = Vec::new();
    let listed = std::fs::read_dir(directory)
        .map_err(|error| format!("{}: {error}", directory.display()))?;
    for entry in listed {
        let path = entry
            .map_err(|error| format!("{}: {error}", directory.display()))?
            .path();
        if path.is_dir() {
            found.extend(files(&path, extension)?);
        } else if path.extension().is_some_and(|found| found == extension) {
            found.push(path);
        }
    }
    found.sort();
    Ok(found)
}

fn check_all(traces: &Path, steps: Option<&Path>, pool: Option<&Path>) -> Result<bool, String> {
    let found = files(traces, "trace")?;
    if found.is_empty() {
        return Err(format!("{} holds no memory trace", traces.display()));
    }
    if let Some(steps) = steps {
        std::fs::create_dir_all(steps).map_err(|error| format!("{}: {error}", steps.display()))?;
    }

    let mut passed = true;
    let mut reports: BTreeMap<String, Vec<(u64, u64)>> = BTreeMap::new();
    for path in found {
        let name = path
            .file_stem()
            .map_or_else(String::new, |stem| stem.to_string_lossy().into_owned());
        let records = device_trace::read(&path)?;
        let mut written = match steps {
            Some(directory) => {
                let out = directory.join(format!("{name}.steps"));
                let file =
                    File::create(&out).map_err(|error| format!("{}: {error}", out.display()))?;
                Some(BufWriter::new(file))
            }
            None => None,
        };
        let checked = device_trace::check(
            &records,
            written.as_mut().map(|file| file as &mut dyn std::io::Write),
        )?;
        if let Some(mut written) = written {
            written
                .flush()
                .map_err(|error| format!("{name}: {error}"))?;
        }
        if checked.refusals.is_empty() && checked.stale.is_empty() {
            println!("ok    {name}: {checked}");
        } else {
            passed = false;
            println!(
                "FAIL  {name}: {checked}; {} refused, {} stale-entry findings: {}",
                checked.refusals.len(),
                checked.stale.len(),
                device_trace::describe(&checked, 5)
            );
        }
        for (rank, reported) in checked.reports_by_rank {
            reports.entry(rank).or_default().extend(reported);
        }
    }

    if let Some(pool) = pool {
        let traces = files(pool, "inputs")?;
        let mut words = Vec::new();
        for path in &traces {
            words.extend(replay::completed_words(path)?);
        }
        let joined = device_trace::join(&words, &reports);
        let verdict = if joined.ahead.is_empty() {
            "ok  "
        } else {
            "FAIL"
        };
        println!(
            "{verdict}  join with {} buffer pool traces: {} completed words, {} of groups no memory \
             trace reports, {} above the reports{}",
            traces.len(),
            joined.words,
            joined.unmatched,
            joined.ahead.len(),
            joined
                .ahead
                .first()
                .map(|(group, value, at)| format!(" (first: group {group} word {value} at {at})"))
                .unwrap_or_default()
        );
        passed &= joined.ahead.is_empty();
    }
    Ok(passed)
}
