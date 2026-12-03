//! `evoserve serve <address>`: a node's daemon, or the deployment's update.
//!
//! The address names a package (`daemon::package::Package`), a crate whose `Cargo.toml` states
//! the deployment's options; the package's name is the deployment's. The command reads the
//! package and looks for the daemon that serves that name on this node (its socket,
//! `daemon::connections::command::socket`):
//!
//! - **None serves it:** the command is the node's daemon, in the foreground. On the leader the
//!   daemon applies the package as the deployment's first change, the start from nothing, and
//!   serves the deployment's application; every node's daemon supervises the node's processes.
//!   Ending the command stops serving.
//! - **A daemon serves it:** the command is the update ([`update`]). It submits the address and
//!   its own executable, prints the update's phases, what the probes measure each second from
//!   the switch on, each probe metric before and after the switch, and its revision as the
//!   daemon reports them,
//!   and ends with the change: normally once it converged, which commits it, with a failure
//!   status when it was refused or rolled back. While it runs the change is on trial;
//!   interrupting it rolls the change back. A change that takes the daemon's exec goes on on the
//!   same connection: the daemon's next image reports the rest of it.
//!
//! A daemon that executes its next image runs it as `serve --exec FD` (`daemon::exec`), which
//! goes on with the deployment the handoff at that descriptor states. One that executes an image
//! it replaced again first runs it as `serve --read-handoff`, which reads the handoff from its
//! standard input and states whether it would go on with it.

use std::future::Future;
use std::io::{BufRead as _, BufReader, Read as _, Write as _};
use std::os::unix::net::UnixStream;
use std::process::ExitCode;

use anyhow::{Context as _, Result};
use daemon::connections::command::{Report, Submit};
use daemon::package::Package;
use daemon::package::revision::{Record, Status};
use tokio_util::sync::CancellationToken;

use crate::cli::{LogLevels, ServeArgs};
use service::logging;

/// Runs the `serve` command with `args`, logging under `log`.
pub(crate) fn run(args: ServeArgs, log: &LogLevels) -> Result<ExitCode> {
    if args.read_handoff {
        let mut encoded = Vec::new();
        std::io::stdin()
            .read_to_end(&mut encoded)
            .context("reading the handoff from the standard input")?;
        daemon::exec::read(&encoded)?;
        return Ok(ExitCode::SUCCESS);
    }
    if let Some(descriptor) = args.exec {
        return run_daemon(log, |shutdown| daemon::exec::resume(descriptor, shutdown));
    }

    let address = args
        .address
        .context("`serve` takes the address of the package")?;
    // A daemon that serves the deployment on this node already is the node it started as, so the
    // update, which goes to it, names no node.
    let updates = |name: &str| {
        anyhow::ensure!(
            args.node.is_none(),
            "a daemon serves {name} on this node, so this command is its update, which takes no \
             `--node`: the node a daemon is is stated as it starts"
        );
        Ok(())
    };
    // Fast path for updating a live local deployment: peek `[package].name` from `Cargo.toml`
    // and submit directly to the running daemon so `cargo metadata` and source hashing run once
    // in the daemon rather than once in the CLI and again in the daemon.
    if let Some((name, directory)) = Package::peek_local_name(&address) {
        let socket = daemon::connections::command::socket(&name)?;
        if let Ok(stream) = UnixStream::connect(&socket) {
            updates(&name)?;
            return update(stream, &name, &directory.to_string_lossy(), None);
        }
    }
    let package = Package::read(&address)?;
    let socket = daemon::connections::command::socket(&package.name)?;
    if let Ok(stream) = UnixStream::connect(&socket) {
        updates(&package.name)?;
        return update(
            stream,
            &package.name,
            &package.source.address,
            Some(&package.source.digest),
        );
    }

    // Inherit the readiness descriptor before `run_daemon` starts the multi-threaded Tokio
    // runtime, so `FD_CLOEXEC` is set while this process is still single-threaded.
    let ready = args
        .ready_fd
        .map(service::ReadyFd::inherit)
        .transpose()
        .context("taking the readiness descriptor")?;
    run_daemon(log, |shutdown| {
        daemon::serve(package, args.node, ready, shutdown)
    })
}

/// Initializes daemon logging, builds the Tokio runtime, and drives `serve` with the process's
/// shutdown signal until completion.
fn run_daemon<F>(log: &LogLevels, serve: impl FnOnce(CancellationToken) -> F) -> Result<ExitCode>
where
    F: Future<Output = Result<()>>,
{
    logging::init("Daemon", &log.serving(), logging::Output::Stdout);
    let runtime = crate::runtime()?;
    runtime.block_on(async move { Box::pin(serve(crate::shutdown_signal())).await })?;
    Ok(ExitCode::SUCCESS)
}

/// Submits `address` for deployment `name` to the daemon at `stream` as the deployment's next
/// package and follows the change to its end: success when it converged.
fn update(stream: UnixStream, name: &str, address: &str, digest: Option<&str>) -> Result<ExitCode> {
    // The command's end before the change converged is its rollback, so an interrupt ends it
    // however it was started: a shell starts a command in the background with SIGINT ignored.
    service::default_stop_signals();
    let image = std::env::current_exe().context("finding this command's executable")?;
    let submit = Submit::Package {
        address: address.to_owned(),
        image,
    };
    if let Some(digest) = digest {
        println!(
            "evoserve: updating {name} to {address} ({})",
            &digest[..digest.len().min(12)]
        );
    } else {
        println!("evoserve: updating {name} to {address}");
    }
    let ended = exchange(stream, &submit)?;
    Ok(match ended {
        Some(record) if record.result == Status::Converged => ExitCode::SUCCESS,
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
            Report::Phase { phase } => println!("evoserve: {phase}"),
            Report::Metrics { line } => println!("evoserve: probes: {line}"),
            Report::Comparison { lines } => {
                println!("evoserve: before and after the switch:");
                for line in lines {
                    println!("evoserve:   {line}");
                }
            }
            Report::Series { lines } => {
                for line in lines {
                    println!("evoserve: {line}");
                }
            }
            Report::Ended {
                refused: Some(refused),
                ..
            } => {
                eprintln!("evoserve: refused: {refused}");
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
        Status::Converging => "converging",
        Status::Converged => "converged",
        Status::RolledBack => "rolled back",
        Status::Abandoned => "abandoned",
    };
    let effect = record
        .effect
        .map_or_else(|| "none".to_owned(), |effect| effect.name().to_owned());
    println!(
        "evoserve: revision {} {result} (effect {effect}{})",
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
            "evoserve:   {} {} -> {} ({})",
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
        println!("evoserve: {reason}");
    }
}
