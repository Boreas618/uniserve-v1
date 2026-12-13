//! `hlse-download`: dedicated subprocess backend for checkpoint resolution and downloads.
//!
//! Communicates with its supervisor over an inherited Unix `socketpair` (`--channel FD`) carrying
//! MessagePack-encoded [`service::download::Request`] and [`service::download::Response`] frames via
//! [`service::Connection`], supervised by a lifeline pipe (`--lifeline FD`) and
//! [`service::exit_reason`].

use std::os::fd::{AsFd as _, RawFd};
use std::os::unix::net::UnixStream;
use std::process::ExitCode;

use anyhow::Context as _;
use clap::Parser as _;
use download::protocol::Service;
use service::{Connection, exit_reason, follow_lifeline, logging, take_inherited_fd};
use tracing::level_filters::LevelFilter;

#[derive(Debug, clap::Parser)]
#[command(name = "hlse-download")]
struct Args {
    /// Inherited Unix socketpair descriptor carrying MessagePack frames (`service::Connection`).
    #[arg(long, value_name = "FD")]
    channel: RawFd,
    /// Inherited read end of the supervisor's lifeline pipe (`--lifeline`).
    #[arg(long, value_name = "FD")]
    lifeline: RawFd,
    /// Log level forwarded by the supervisor (`--log-level`).
    #[arg(long, value_name = "LEVEL")]
    log_level: Option<LevelFilter>,
}

fn main() -> ExitCode {
    // Take the exit-reason descriptor before starting any threads or Tokio runtime.
    exit_reason::take();
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            exit_reason::state(&format!("{error:#}"));
            eprintln!("hlse-download: {error:#}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> anyhow::Result<()> {
    let args = Args::try_parse().context("parsing hlse-download arguments")?;
    let channel = take_inherited_fd(args.channel)
        .with_context(|| format!("taking inherited channel descriptor {}", args.channel))?;
    let lifeline = take_inherited_fd(args.lifeline)
        .with_context(|| format!("taking inherited lifeline descriptor {}", args.lifeline))?;
    follow_lifeline(lifeline).context("starting lifeline watcher")?;

    logging::init(
        "Download",
        &logging::Levels::new(args.log_level),
        logging::Output::Stderr,
    );
    // Install after logging::init so panics both log and populate the supervisor's exit reason.
    exit_reason::report_panics();

    let (stop_fd, _stop_flag) =
        service::stop_signals().context("installing stop signal handlers")?;
    let connection = Connection::new(UnixStream::from(channel))
        .context("initializing download socket connection")?;
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .context("building Tokio runtime")?;

    let result = Service::new()
        .serve(connection, Some(stop_fd.as_fd()), &runtime)
        .context("serving download requests");
    // Drop the runtime without blocking on detached blocking-pool I/O tasks after stop/EOF.
    runtime.shutdown_background();
    result
}
