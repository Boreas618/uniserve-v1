//! `hlse-profile`: reads a deployment's timeline and the captures of
//! external profilers (`docs/admin.md`, Observation).

use std::fs::OpenOptions;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Duration;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use profile::admin::Admin;
use profile::{nsys, timeline};

#[derive(Parser)]
#[command(
    name = "hlse-profile",
    about = "Reads a deployment's timeline and external profilers' captures"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// One trace of the `span` events a deployment's admin socket serves, in
    /// the Trace Event Format: one request's, one batch's, or those of a time
    /// window.
    Timeline {
        /// The daemon's admin address: `unix:<path>` of its admin socket.
        #[arg(long)]
        admin: String,
        /// A request's id: its spans and those of the batches it was in.
        #[arg(long, conflicts_with = "batch")]
        request: Option<String>,
        /// A batch id: its spans and its requests' membership records.
        #[arg(long)]
        batch: Option<String>,
        /// The spans ending at or after this time, in nanoseconds since the
        /// Unix epoch.
        #[arg(long)]
        from: Option<i64>,
        /// The spans starting at or before this time, in nanoseconds since
        /// the Unix epoch.
        #[arg(long)]
        to: Option<i64>,
        /// The spans ending within this many seconds before the daemon's
        /// clock.
        #[arg(long, conflicts_with_all = ["from", "to"], value_parser = seconds)]
        last: Option<Duration>,
        #[arg(short, long)]
        output: PathBuf,
    },
    /// Advisory hints from an Nsight Systems SQLite export.
    Trace {
        capture: PathBuf,
        /// The NVTX name prefix of the ranges whose calls are inspected.
        #[arg(long, default_value = "hlse.")]
        scope: String,
        /// The rules whose hints are kept (repeat to keep more); all by default.
        #[arg(long, value_parser = nsys::RULES)]
        rule: Vec<String>,
        #[arg(long)]
        json: bool,
    },
}

/// Writes `bytes` to `path` atomically through a sibling temporary file in the
/// same directory so an interrupted write never leaves a truncated trace.
fn write_atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    let parent = path
        .parent()
        .filter(|dir| !dir.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let stem = path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("trace");
    let pid = std::process::id();
    for attempt in 0u32..1000 {
        let candidate = parent.join(format!(".{stem}.tmp.{pid}.{attempt}"));
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&candidate)
        {
            Ok(mut file) => {
                let result = (|| -> std::io::Result<()> {
                    file.write_all(bytes)?;
                    file.sync_data()?;
                    drop(file);
                    std::fs::rename(&candidate, path)?;
                    Ok(())
                })();
                if let Err(error) = result {
                    let _ = std::fs::remove_file(&candidate);
                    return Err(error).with_context(|| format!("writing {}", path.display()));
                }
                return Ok(());
            }
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(error) => {
                return Err(error)
                    .with_context(|| format!("creating temp file for {}", path.display()));
            }
        }
    }
    anyhow::bail!("could not allocate a temporary file for {}", path.display())
}

/// A positive number of seconds.
fn seconds(text: &str) -> Result<Duration, String> {
    let value: f64 = text.parse().map_err(|error| format!("{error}"))?;
    Duration::try_from_secs_f64(value)
        .ok()
        .filter(|span| !span.is_zero())
        .ok_or_else(|| format!("`{text}` is not a positive number of seconds"))
}

fn main() -> ExitCode {
    match run(Cli::parse().command) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("error: {error:#}");
            ExitCode::from(2)
        }
    }
}

fn run(command: Command) -> Result<()> {
    match command {
        Command::Timeline {
            admin,
            request,
            batch,
            from,
            to,
            last,
            output,
        } => {
            let filter = timeline::Filter {
                request,
                batch,
                from,
                to,
                last,
            };
            let spans = timeline::read(&Admin::new(&admin)?, &filter)?;
            let trace = timeline::convert(&spans)?;
            let bytes = serde_json::to_vec(&trace)?;
            write_atomic(&output, &bytes)?;
            println!("wrote {} spans to {}", spans.len(), output.display());
        }
        Command::Trace {
            capture,
            scope,
            rule,
            json,
        } => {
            let mut report = nsys::analyze(&capture, &scope)?;
            if !rule.is_empty() {
                report.hints.retain(|hint| rule.contains(&hint.rule));
            }
            if json {
                println!("{}", serde_json::to_string_pretty(&report)?);
                return Ok(());
            }
            let coverage: Vec<String> = report
                .coverage
                .iter()
                .map(|(name, count)| format!("{name}={count}"))
                .collect();
            println!("Coverage: {}", coverage.join(", "));
            for hint in &report.hints {
                println!("\n[{}] {}", hint.rule, hint.observation);
                println!("  {}", hint.suggestion);
                for event in &hint.evidence {
                    println!(
                        "  {}..{} ns ({:.3} us) tid={} batch={} correlation={} {}",
                        event.start_ns,
                        event.end_ns,
                        (event.end_ns - event.start_ns) as f64 / 1000.0,
                        event.global_tid,
                        event
                            .scope
                            .batch_id
                            .map_or_else(|| "None".to_owned(), |batch| batch.to_string()),
                        event.correlation_id,
                        event.name
                    );
                    println!("    scope: {}", event.scope.name);
                    for copy in &event.copies {
                        println!(
                            "    GPU {}..{} ns: {} {} B device={} stream={} {}->{}",
                            copy.start_ns,
                            copy.end_ns,
                            copy.direction,
                            copy.bytes,
                            copy.device,
                            copy.stream,
                            copy.source_storage,
                            copy.destination_storage
                        );
                    }
                    if event.stack.is_empty() {
                        println!("    stack: not captured");
                    }
                    for frame in &event.stack {
                        println!("    {frame}");
                    }
                }
            }
            println!();
            for note in &report.notes {
                println!("{note}");
            }
        }
    }
    Ok(())
}
