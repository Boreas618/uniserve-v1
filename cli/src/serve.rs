//! `hlse serve <address>`: a node's daemon, or the deployment's update.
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
//!   the switch on, each probe metric before and after the switch, and its revision, with the
//!   rows the sanitizer calibrated the bounds it admitted the change under on, as the daemon
//!   reports them,
//!   and ends with the change: normally once it converged, which commits it, with a failure
//!   status when it was refused or rolled back. While it runs the change is on trial;
//!   interrupting it rolls the change back. A change that passes the deployment on to a successor
//!   of the daemon's next image goes on on the same connection: the successor reports the rest of
//!   it.
//!
//! A command that becomes a node's daemon runs as two processes: it stays in the foreground as the
//! daemon's supervisor shell (`service::shell`), which keeps the process id the operator started
//! and the processes the daemon supervises, and starts the same command again as its child, the
//! serving process, which runs the deployment. The shell executes the image the serving process
//! runs whenever that changes, as `serve --shell FD`.
//!
//! A daemon that passes its deployment on to its next image has the shell start that image as
//! `serve --succeed FD` (`daemon::succession`), the successor, which goes on with the deployment
//! its predecessor passes on over the channel at that descriptor.

use std::ffi::OsString;
use std::future::Future;
use std::ops::ControlFlow;
use std::process::ExitCode;

use anyhow::{Context as _, Result};
use daemon::connections::command::{Report, StartLock, Submit};
use daemon::package::Package;
use daemon::package::revision::{Record, Status};
use service::UnixSocket;
use tokio_util::sync::CancellationToken;

use crate::cli::{LogLevels, ServeArgs};
use crate::rpc;
use service::logging;

/// Runs the `serve` command with `args`, logging under `log`.
pub(crate) fn run(args: ServeArgs, log: &LogLevels) -> Result<ExitCode> {
    if let Some(held) = args.shell {
        let ended = service::shell::resume(held).context("going on as the supervisor shell")?;
        return Ok(shell_ended(ended));
    }
    if let Some(descriptor) = args.succeed {
        // The shell's descriptors and the channel are taken while the process is still
        // single-threaded.
        service::shell::inherit()
            .context("taking the daemon's supervisor shell")?
            .context("the successor names no supervisor shell")?;
        let channel = service::take_inherited_fd(descriptor)
            .context("taking the channel to the predecessor")?;
        return run_daemon(log, |shutdown| {
            daemon::succession::succeed(channel, shutdown)
        });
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
    if !serving() {
        // Serialize concurrent `hlse serve` invocations for the same deployment with an exclusive
        // `flock` on `<runtime>/<deployment>/start.lock`. If no daemon is listening yet, transfer
        // the lock descriptor into the serving child (the shell closes its own copy immediately
        // after spawning), and release it once `daemon.sock` is bound and accepting.
        if let Some((name, directory)) = Package::peek_local_name(&address) {
            let start_lock = StartLock::acquire(&name)?;
            let socket = daemon::connections::command::socket(&name)?;
            if let Some(stream) = rpc::connect_optional(&socket)? {
                drop(start_lock);
                updates(&name)?;
                return update(stream, &name, &directory.to_string_lossy(), None);
            }
            return become_shell(args.ready_fd, start_lock);
        }
        let package = Package::read(&address)?;
        let start_lock = StartLock::acquire(&package.name)?;
        let socket = daemon::connections::command::socket(&package.name)?;
        if let Some(stream) = rpc::connect_optional(&socket)? {
            drop(start_lock);
            updates(&package.name)?;
            return update(
                stream,
                &package.name,
                &package.source.address,
                Some(&package.source.digest),
            );
        }
        return become_shell(args.ready_fd, start_lock);
    }

    // Take the shell's descriptors, the inherited startup lock, and the readiness descriptor
    // before `run_daemon` starts the multi-threaded Tokio runtime, so `FD_CLOEXEC` is set while
    // this process is still single-threaded.
    service::shell::inherit()
        .context("taking the daemon's supervisor shell")?
        .context("the serving process names no supervisor shell")?;
    let start_lock = args.start_lock_fd.map(StartLock::inherit).transpose()?;
    let ready = args
        .ready_fd
        .map(service::ReadyFd::inherit)
        .transpose()
        .context("taking the readiness descriptor")?;
    let package = Package::read(&address)?;
    run_daemon(log, |shutdown| {
        daemon::serve(package, args.node, ready, start_lock, shutdown)
    })
}

/// Whether this process is a daemon's serving process, which its supervisor shell started.
fn serving() -> bool {
    std::env::var_os(service::shell::ENVIRONMENT).is_some()
}

/// Becomes the supervisor shell of the daemon this command starts: starts this command again as
/// the serving process, which inherits the readiness descriptor `ready` and the exclusive startup
/// `start_lock` (which the serving process drops once `daemon.sock` is bound), and ends the way
/// the serving process ended.
fn become_shell(ready: Option<i32>, start_lock: StartLock) -> Result<ExitCode> {
    let lock_fd = start_lock.into_raw_fd();
    let mut args: Vec<OsString> = std::env::args_os().collect();
    args.push(OsString::from("--start-lock-fd"));
    args.push(OsString::from(lock_fd.to_string()));
    let mut inherit: Vec<i32> = ready.into_iter().collect();
    inherit.push(lock_fd);
    let ended =
        service::shell::run(args, inherit).context("starting the daemon's serving process")?;
    Ok(shell_ended(ended))
}

/// The end of a supervisor shell whose supervision ended as `ended`: the serving process's own.
fn shell_ended(ended: service::shell::Ended) -> ExitCode {
    match ended {
        service::shell::Ended::Serving(status) => service::shell::end_like(status),
        service::shell::Ended::Closed => ExitCode::SUCCESS,
    }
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
fn update(stream: UnixSocket, name: &str, address: &str, digest: Option<&str>) -> Result<ExitCode> {
    // The command's end before the change converged is its rollback, so an interrupt ends it
    // however it was started: a shell starts a command in the background with SIGINT ignored.
    service::default_stop_signals();
    let image = service::image::installed_path().context("finding this command's executable")?;
    let submit = Submit::Package {
        address: address.to_owned(),
        image,
    };
    if let Some(digest) = digest {
        println!(
            "hlse: updating {name} to {address} ({})",
            &digest[..digest.len().min(12)]
        );
    } else {
        println!("hlse: updating {name} to {address}");
    }
    let ended = exchange(stream, &submit)?;
    Ok(match ended {
        Some(record) if record.result == Status::Converged => ExitCode::SUCCESS,
        _ => ExitCode::FAILURE,
    })
}

/// Sends `submit` on `stream` and prints each report until the change ended: its record, or
/// `None` when it was refused before a revision was written.
pub(crate) fn exchange(mut stream: UnixSocket, submit: &Submit) -> Result<Option<Record>> {
    rpc::send_submit(&mut stream, submit, "submitting the package to the daemon")?;
    let ended = rpc::read_reports(stream, |report| match report {
        Report::Phase { phase } => {
            println!("hlse: {phase}");
            Ok(ControlFlow::Continue(()))
        }
        Report::Metrics { line } => {
            println!("hlse: probes: {line}");
            Ok(ControlFlow::Continue(()))
        }
        Report::Comparison { lines } => {
            println!("hlse: before and after the switch:");
            for line in lines {
                println!("hlse:   {line}");
            }
            Ok(ControlFlow::Continue(()))
        }
        Report::Series { lines } => {
            for line in lines {
                println!("hlse: {line}");
            }
            Ok(ControlFlow::Continue(()))
        }
        Report::Ended {
            refused: Some(refused),
            ..
        } => {
            eprintln!("hlse: refused: {refused}");
            Ok(ControlFlow::Break(None))
        }
        Report::Ended { record, .. } => {
            if let Some(record) = &record {
                print_record(record);
            }
            Ok(ControlFlow::Break(record.map(|record| *record)))
        }
    })?;
    ended.context("the daemon ended before it reported how the change ended")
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
        "hlse: revision {} {result} (effect {effect}{})",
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
            "hlse:   {} {} -> {} ({})",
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
    // How many real requests the sanitizer's bounds rested on, how many batch rows their
    // placement to the calibration's width replayed, and whether those rows are fewer than the
    // bound is designed for.
    if let Some((rows, placements)) =
        proto::admin::calibration_sample(record.calibration_rows, record.calibration_placements)
    {
        println!(
            "hlse: the sanitizer admitted the change: {}",
            proto::replay::calibration_statement(rows, placements)
        );
    }
    if let Some(reason) = &record.reason {
        println!("hlse: {reason}");
    }
}
