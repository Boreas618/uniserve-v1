//! `hlse-media`: dedicated long-lived subprocess codec/probe/mux/read backend wrapping FFmpeg.
//!
//! Communicates with its supervisor over an inherited Unix `socketpair` (`--channel FD`) carrying
//! MessagePack-encoded [`media::subprocess::Request`] and [`media::subprocess::Response`] frames
//! via [`service::Connection`], with bulk media payloads passed zero-copy as sealed `memfd`
//! descriptors over `SCM_RIGHTS`. Supervised by a lifeline pipe (`--lifeline FD`) and
//! [`service::exit_reason`].

use std::os::fd::{AsFd as _, RawFd};
use std::os::unix::net::UnixStream;
use std::process::ExitCode;
use std::time::Duration;

use clap::Parser as _;
use media::limits::ChildLimits;
use media::service::Service;
use service::{Connection, exit_reason, follow_lifeline, logging, take_inherited_fd};
use tracing::level_filters::LevelFilter;

#[derive(Debug, clap::Parser)]
#[command(name = "hlse-media")]
struct Args {
    /// Inherited Unix socketpair descriptor carrying MessagePack frames (`service::Connection`).
    #[arg(long, value_name = "FD")]
    channel: RawFd,
    /// Optional inherited read end of the supervisor's lifeline pipe (`--lifeline`).
    #[arg(long, value_name = "FD")]
    lifeline: Option<RawFd>,
    /// Log level forwarded by the supervisor (`--log-level`).
    #[arg(long, value_name = "LEVEL")]
    log_level: Option<LevelFilter>,
    /// Per-call CPU time limit in seconds forwarded from supervisor [`ChildLimits`].
    #[arg(long, value_name = "SECONDS")]
    cpu_limit_secs: Option<u64>,
    /// Per-call wall-clock deadline in milliseconds forwarded from supervisor [`ChildLimits`].
    #[arg(long, value_name = "MILLISECONDS")]
    call_deadline_ms: Option<u64>,
    /// Maximum single output buffer size in bytes forwarded from supervisor [`ChildLimits`].
    #[arg(long, value_name = "BYTES")]
    output_bytes: Option<usize>,
    /// FFmpeg encoder/decoder thread concurrency forwarded from supervisor [`ChildLimits`].
    #[arg(long, value_name = "THREADS")]
    decoder_threads: Option<usize>,
}

fn main() -> ExitCode {
    // Take the exit-reason descriptor before starting any threads.
    exit_reason::take();
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            exit_reason::state(&error);
            eprintln!("hlse-media: {error}");
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<(), String> {
    let args = Args::try_parse().map_err(|error| format!("parsing arguments: {error}"))?;
    let channel = take_inherited_fd(args.channel).map_err(|error| {
        format!(
            "taking inherited channel descriptor {}: {error}",
            args.channel
        )
    })?;
    let lifeline = args
        .lifeline
        .map(|fd| {
            take_inherited_fd(fd)
                .map_err(|error| format!("taking inherited lifeline descriptor {fd}: {error}"))
        })
        .transpose()?;

    if let Some(lifeline) = lifeline {
        follow_lifeline(lifeline).map_err(|error| format!("starting lifeline watcher: {error}"))?;
    }

    logging::init(
        "Media",
        &logging::Levels::new(args.log_level),
        logging::Output::Stderr,
    );
    // Install after logging::init so panics both log and populate the supervisor's exit reason.
    exit_reason::report_panics();

    let (stop_fd, _stop_flag) =
        service::stop_signals().map_err(|error| format!("installing stop signals: {error}"))?;
    let connection = Connection::new(UnixStream::from(channel))
        .map_err(|error| format!("initializing media socket connection: {error}"))?;

    // Apply supervisor-forwarded resource bounds (falling back to host-derived defaults).
    let mut limits = ChildLimits::for_host();
    if let Some(output_bytes) = args.output_bytes {
        limits.output_bytes = output_bytes;
    }
    if let Some(call_deadline_ms) = args.call_deadline_ms {
        limits.call_deadline = Duration::from_millis(call_deadline_ms);
    }
    if let Some(decoder_threads) = args.decoder_threads {
        limits.decoder_threads = decoder_threads;
    }
    let cpu_limit = args
        .cpu_limit_secs
        .map(Duration::from_secs)
        .unwrap_or_else(|| limits.cpu_limit());
    Service::new()
        .with_limits(limits)
        .cpu_per_call(cpu_limit)
        .serve(connection, Some(stop_fd.as_fd()))
        .map_err(|error| format!("serving media requests: {error}"))
}
