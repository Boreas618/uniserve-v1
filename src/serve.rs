//! `uniserve serve <address>`: a node's daemon, or the deployment's update.
//!
//! The address names a package (`daemon::package::Package`), a crate whose `Cargo.toml` states
//! the deployment's options; the package's name is the deployment's. The command reads the
//! package and looks for the daemon that serves that name on this node (its socket,
//! `daemon::http::command::socket`):
//!
//! - **None serves it:** the command is the node's daemon, in the foreground. On the leader the
//!   daemon applies the package as the deployment's first change, the start from nothing, and
//!   serves the deployment's application; every node's daemon supervises the node's processes.
//!   Ending the command stops serving.
//! - **A daemon serves it:** the command is the update ([`update`]). It submits the address and
//!   its own executable, prints the update's phases and its revision as the daemon reports them,
//!   and ends with the change: normally once it converged, which commits it, with a failure
//!   status when it was refused or rolled back. While it runs the change is on trial;
//!   interrupting it rolls the change back.
//!
//! A daemon started as the successor of one a hot restart replaces (`--predecessor FD`) first
//! takes the deployment over from the handoff socket at that descriptor
//! (`daemon::restart::take_over`).

use std::io::{BufRead as _, BufReader, Write as _};
use std::os::unix::net::UnixStream;
use std::path::Path;
use std::process::ExitCode;
use std::time::{Duration, Instant};

use anyhow::{Context as _, Result};
use daemon::http::command::{Report, Submit};
use daemon::package::Package;
use daemon::package::revision::{Outcome, Record};

use crate::cli::{LogLevels, ServeArgs};
use service::logging;

/// How long an update waits for a hot restart's successor to bind the command's socket again.
const SUCCESSOR: Duration = Duration::from_secs(600);

/// Runs the `serve` command with `args`, logging under `log`.
pub(crate) fn run(args: ServeArgs, log: &LogLevels) -> Result<ExitCode> {
    if let Some(descriptor) = args.predecessor {
        logging::init("Daemon", &log.serving(), logging::Output::Stdout);
        let runtime = crate::runtime()?;
        runtime.block_on(async move {
            daemon::restart::take_over(descriptor, crate::shutdown_signal()).await
        })?;
        return Ok(ExitCode::SUCCESS);
    }
    let address = args
        .address
        .context("`serve` takes the address of the package")?;
    let package = Package::read(&address)?;
    let socket = daemon::http::command::socket(&package.name)?;
    if let Ok(stream) = UnixStream::connect(&socket) {
        return update(stream, &socket, &package);
    }

    logging::init("Daemon", &log.serving(), logging::Output::Stdout);
    let runtime = crate::runtime()?;
    let ready = args
        .ready_fd
        // SAFETY: the caller passed this descriptor for the readiness record; nothing else in this
        // process owns it, and no thread has started yet.
        .map(|fd| unsafe { service::ReadyFd::inherit(fd) })
        .transpose()
        .context("taking the readiness descriptor")?;
    let deployment = package.name.clone();
    runtime.block_on(async move {
        Box::pin(daemon::serve(
            package,
            deployment,
            ready,
            crate::shutdown_signal(),
        ))
        .await
    })?;
    Ok(ExitCode::SUCCESS)
}

/// Submits `package` to the daemon at `stream` as the deployment's next package and follows the
/// change to its end: success when it converged.
fn update(stream: UnixStream, socket: &Path, package: &Package) -> Result<ExitCode> {
    let image = std::env::current_exe().context("finding this command's executable")?;
    let submit = Submit::Package {
        address: package.source.address.clone(),
        image,
    };
    println!(
        "uniserve: updating {} to {} ({})",
        package.name,
        package.source.address,
        &package.source.digest[..package.source.digest.len().min(12)]
    );
    let mut ended = exchange(stream, &submit)?;
    // A hot restart's successor converges the rest of a change whose daemon options it took: it
    // binds the same socket, and the command asks it for the revision's end.
    let deadline = Instant::now() + SUCCESSOR;
    while let Some(record) = &ended
        && record.result == Outcome::Converging
    {
        let revision = record.revision;
        println!("uniserve: revision {revision} continues in the daemon's successor");
        let stream = loop {
            match UnixStream::connect(socket) {
                Ok(stream) => break stream,
                Err(error) if Instant::now() < deadline => {
                    let _ = error;
                    std::thread::sleep(Duration::from_millis(250));
                }
                Err(error) => {
                    return Err(error).with_context(|| {
                        format!("reaching the successor at {}", socket.display())
                    });
                }
            }
        };
        ended = exchange(stream, &Submit::Revision { revision })?;
    }
    Ok(match ended {
        Some(record) if record.result == Outcome::Converged => ExitCode::SUCCESS,
        _ => ExitCode::FAILURE,
    })
}

/// Sends `submit` on `stream` and prints each report until the change ended: its record, or
/// `None` when it was refused before a revision was written.
fn exchange(mut stream: UnixStream, submit: &Submit) -> Result<Option<Record>> {
    let mut line = serde_json::to_vec(submit).context("encoding the submission")?;
    line.push(b'\n');
    stream
        .write_all(&line)
        .context("submitting the package to the daemon")?;
    let reader = BufReader::new(stream);
    for line in reader.lines() {
        let line = line.context("reading the daemon's report")?;
        let report: Report = serde_json::from_str(&line)
            .with_context(|| format!("reading the daemon's report {line}"))?;
        match report {
            Report::Phase { phase } => println!("uniserve: {phase}"),
            Report::Ended {
                refused: Some(refused),
                ..
            } => {
                eprintln!("uniserve: refused: {refused}");
                return Ok(None);
            }
            Report::Ended { record, .. } => {
                if let Some(record) = &record {
                    print_record(record);
                }
                return Ok(record.map(|record| *record));
            }
        }
    }
    anyhow::bail!("the daemon ended before it reported how the change ended")
}

/// Prints a revision's record: its number, result, effect and changed options.
fn print_record(record: &Record) {
    let result = match record.result {
        Outcome::Converging => "converging",
        Outcome::Converged => "converged",
        Outcome::RolledBack => "rolled back",
        Outcome::Abandoned => "abandoned",
    };
    let effect = record
        .effect
        .map_or_else(|| "none".to_owned(), |effect| effect.name().to_owned());
    println!(
        "uniserve: revision {} {result} (effect {effect}{})",
        record.revision,
        record
            .seconds
            .map(|seconds| format!(", {seconds:.1} s"))
            .unwrap_or_default()
    );
    for change in &record.changes {
        let value = |value: Option<&dyn std::fmt::Display>| {
            value.map_or_else(|| "default".to_owned(), ToString::to_string)
        };
        println!(
            "uniserve:   {} {} -> {} ({})",
            change.path,
            value(
                change
                    .previous
                    .as_ref()
                    .map(|value| value as &dyn std::fmt::Display)
            ),
            value(
                change
                    .next
                    .as_ref()
                    .map(|value| value as &dyn std::fmt::Display)
            ),
            change.effect.name()
        );
    }
    if let Some(reason) = &record.reason {
        println!("uniserve: {reason}");
    }
}
