//! `hlse-media`: dedicated long-lived subprocess codec/probe/mux/read backend wrapping FFmpeg.
//!
//! Communicates with its supervisor over an inherited Unix `socketpair` (`--channel FD`) carrying
//! MessagePack-encoded [`media::subprocess::Request`] and [`media::subprocess::Response`] frames
//! via [`service::Connection`], with bulk media payloads passed zero-copy as sealed `memfd`
//! descriptors over `SCM_RIGHTS`. Supervised by a lifeline pipe (`--lifeline FD`) and
//! [`service::exit_reason`].

use std::os::fd::AsFd as _;
use std::os::unix::net::UnixStream;
use std::process::ExitCode;
use std::time::Duration;

use clap::Parser as _;
use media::limits::ChildLimits;
use media::service::Service;
use media::subprocess::ChildArgs;
use service::{Connection, exit_reason, follow_lifeline, logging, take_inherited_fd};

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
    let args = ChildArgs::try_parse().map_err(|error| format!("parsing arguments: {error}"))?;
    let channel = take_inherited_fd(args.channel).map_err(|error| {
        format!(
            "taking inherited channel descriptor {}: {error}",
            args.channel
        )
    })?;
    let lifeline = take_inherited_fd(args.lifeline).map_err(|error| {
        format!(
            "taking inherited lifeline descriptor {}: {error}",
            args.lifeline
        )
    })?;
    follow_lifeline(lifeline).map_err(|error| format!("starting lifeline watcher: {error}"))?;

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
