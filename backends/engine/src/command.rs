//! The `engine` command of the `hlse` executable: a node's main process for one epoch.
//!
//! A node's daemon starts every engine process from its own image (`/proc/self/exe`), as
//! `hlse engine --launch FD ... --lifeline FD`: the launch is an inherited descriptor of a
//! sealed file holding the process's [`proto::config::EngineArgs`] (`proto::LAUNCH_OPTION`), and
//! the lifeline the read end of a pipe whose write end the daemon holds
//! (`proto::LIFELINE_OPTION`). The process serves until its daemon commands it down, the epoch
//! fails, or the daemon is gone ([`follow_lifeline`]); the error it ends with, a panic's
//! included, is its exit reason for its daemon (`service::exit_reason`). The supervising daemon
//! supplies [`proto::ENGINE_RUNTIME_ENV`] in the spawned child environment before execution.
//!
//! The engine names no concrete model and holds no hardcoded family list:
//! checkpoints resolve dynamically from `hlse-builtins` and the deployment module.
//!
//! A node's daemon describes an epoch update's target on its host from the same image, as
//! `hlse engine --describe`, its input on standard input and its result on standard output
//! (`crate::describe`).
//!
//! An engine starts its colocated sanitizer from the same image, as
//! `hlse engine --sanitizer FD [--sanitizer-ipc FD] --lifeline FD` (`crate::process::sanitizer`):
//! the spec descriptor holds the sanitizer's launch, the IPC descriptor is its end of a socket
//! pair with the engine, and the lifeline the read end of a pipe whose write end the engine holds.
//! A peer engine starts its member of a sanitizer whose ranks span hosts the same way, with no
//! IPC descriptor: the member speaks with its leader alone.

use anyhow::{Context as _, Result};
use service::{exit_reason, logging};

/// The command's arguments, which the daemon that starts the process states.
#[derive(Debug, clap::Args)]
pub struct Args {
    /// The descriptor of the launch the daemon passed (`proto::LAUNCH_OPTION`): a sealed file
    /// that holds this process's `proto::config::EngineArgs`.
    #[arg(
        long,
        value_name = "FD",
        required_unless_present_any = ["sanitizer", "describe"]
    )]
    pub launch: Option<i32>,
    /// Describe an epoch update's target on this host instead of serving it: read the
    /// description's input (`proto::config::Describing`, JSON) on standard input, write what
    /// placing the host's ranks on its GPUs costs (`proto::config::Description`, JSON) on
    /// standard output, and end (`process::Describe`).
    #[arg(long, hide = true, conflicts_with_all = ["launch", "sanitizer"])]
    pub describe: bool,
    /// The descriptor of the lifeline the supervising daemon passed (`proto::LIFELINE_OPTION`):
    /// the read end of a pipe whose write end the daemon holds. The process ends once the pipe
    /// does.
    #[arg(long, value_name = "FD")]
    pub lifeline: Option<i32>,
    /// The descriptor of the supervising daemon's Unix socketpair control channel
    /// (`proto::HOST_CONTROL_OPTION`), used to multiplex same-build epochs inside this resident
    /// `hlse engine` process (`ToHost` / `FromHost`).
    #[arg(long, value_name = "FD", hide = true)]
    pub host_control: Option<i32>,
    /// The descriptor of the specification of a colocated sanitizer the engine starts
    /// (`crate::process::sanitizer`): a sealed file holding the sanitizer's launch. The process
    /// is then the sanitizer, not an engine.
    #[arg(long, value_name = "FD", hide = true)]
    pub sanitizer: Option<i32>,
    /// The descriptor of the sanitizer's end of its socket pair with the engine that started it;
    /// none for the member of a sanitizer across hosts, which speaks with its leader alone.
    #[arg(long, value_name = "FD", hide = true, requires = "sanitizer")]
    pub sanitizer_ipc: Option<i32>,
}

/// Serves the engine process `args` describes, logging at `levels`, until its daemon commands it
/// down.
///
/// Call it first in the process, before any thread exists: it takes its exit reason file and its
/// shared memory file (`service::shm`), where the main process states the NCCL files
/// its communicators keep. The error the process ends with is stated as its exit reason, which
/// its daemon's exit report carries: much of the start (the launch, the families) fails before
/// the process dials its daemon or starts its log. Supervising spawners set `CUDA_MODULE_LOADING`
/// (`EAGER` via [`proto::ENGINE_RUNTIME_ENV`] for serving engines, `LAZY` for colocated sanitizers)
/// before exec so this binary never mutates process environment variables at runtime.
///
/// # Errors
///
/// When the launch cannot be read, the lifeline watch fails to start, or the epoch fails
/// ([`crate::run`]).
pub fn run(args: &Args, levels: &logging::Levels) -> Result<()> {
    platform::set_slow_op_sink(service::warn_slow_op);
    // A sanitizer is the engine's child, not its daemon's: the exit reason is the engine's to
    // state, and the sanitizer states its NCCL files in the section of the engine's shared memory
    // file the engine lent it.
    if let Some(spec) = args.sanitizer {
        service::shm::take();
        return sanitizer(spec, args.sanitizer_ipc, args.lifeline, levels);
    }
    if args.describe {
        return describe(levels);
    }
    exit_reason::take();
    service::shm::take();
    let ended = serve(args, levels);
    if let Err(error) = &ended {
        exit_reason::state(&format!("{error:#}"));
    }
    ended
}

/// The process from its arguments on: it reads its launch, follows its lifeline and serves the
/// epoch until its daemon commands it down.
fn serve(args: &Args, levels: &logging::Levels) -> Result<()> {
    let lifeline = args.lifeline.map(take_lifeline).transpose()?;
    let host_control = args.host_control.map(take_host_control).transpose()?;
    let descriptor = args
        .launch
        .context("an engine is started with the descriptor of its launch (--launch)")?;
    let launch = read_launch(descriptor)?;

    follow_lifeline(lifeline)?;
    // A rank receives and creates a descriptor per part of its KV region's segments.
    service::raise_descriptor_limit().context("raising the descriptor limit")?;
    logging::init("Engine", levels, logging::Output::Stdout);
    // After the log's panic report, which it keeps.
    exit_reason::report_panics();
    // Once the log is up, to report a failure: size the C allocator's threads to this process's
    // device worker count instead of probing host CPU cores.
    let workers =
        std::num::NonZeroUsize::new(launch.devices.len()).unwrap_or(std::num::NonZeroUsize::MIN);
    crate::heap::start_for_workers(workers);
    match crate::process::control::host::Process::run_session(launch, host_control) {
        Ok(()) => {
            tracing::info!("engine process ends cleanly after last epoch retired");
            flush_stdio();
            // SAFETY: every epoch, worker, communicator, and device context has already been
            // closed and reset cleanly; `_exit(0)` skips multi-second C++/CUDA `atexit` teardown.
            unsafe { libc::_exit(0) };
        }
        Err((reason, true, wedged_engine)) => {
            tracing::error!(
                error = %reason,
                "engine process terminates immediately after sticky device or epoch fault"
            );
            exit_reason::state(&reason);
            crate::process::control::state_shared_memory();
            flush_stdio();
            // Keep `wedged_engine` alive on the stack across `_exit(1)` so wedged worker
            // threads are never joined before immediate process termination.
            let _keep_wedged = wedged_engine;
            // SAFETY: immediate termination avoids blocking on wedged CUDA/NCCL teardown.
            unsafe { libc::_exit(1) };
        }
        Err((reason, false, _)) => Err(anyhow::anyhow!(reason)),
    }
}

/// Flushes standard output and standard error before immediate `_exit` termination.
fn flush_stdio() {
    let _ = std::io::Write::flush(&mut std::io::stdout());
    let _ = std::io::Write::flush(&mut std::io::stderr());
}

/// The description of an epoch update's target on this host (`crate::describe`): its input read
/// whole from standard input, its result written to standard output, the log on standard error.
/// Its daemon reads its exit status and output; it holds no lifeline, since it ends with its
/// work.
///
/// # Errors
///
/// When the input cannot be read, the description fails, or its result cannot be written.
fn describe(levels: &logging::Levels) -> Result<()> {
    logging::init("Describe", levels, logging::Output::Stderr);
    let describing: proto::config::Describing = serde_json::from_reader(std::io::stdin().lock())
        .context("reading the description's input")?;
    let description = crate::describe(&describing)?;
    serde_json::to_writer(std::io::stdout().lock(), &description)
        .context("writing the description")?;
    Ok(())
}

/// The colocated sanitizer an engine started (`crate::process::sanitizer`), over the
/// specification at `spec` and its end of the socket pair at `ipc` (none for a member of a
/// sanitizer across hosts), until its verification completes or the engine shuts it down.
///
/// # Errors
///
/// When the specification cannot be read or the sanitizer cannot start.
fn sanitizer(
    spec: i32,
    ipc: Option<i32>,
    lifeline: Option<i32>,
    levels: &logging::Levels,
) -> Result<()> {
    let lifeline = lifeline.map(take_lifeline).transpose()?;
    follow_lifeline(lifeline)?;
    service::raise_descriptor_limit().context("raising the descriptor limit")?;
    logging::init("Sanitizer", levels, logging::Output::Stderr);
    exit_reason::report_panics();
    crate::heap::start_for_workers(std::num::NonZeroUsize::MIN);
    crate::process::run_sanitizer_worker(spec, ipc)
}

/// The launch the daemon passed at the inherited descriptor `descriptor`, read whole; the
/// descriptor closes once it is read.
///
/// # Errors
///
/// When the descriptor cannot be read or holds no launch.
fn read_launch(descriptor: i32) -> Result<proto::config::EngineArgs> {
    use std::io::Read as _;

    let fd = service::take_inherited_fd(descriptor)
        .with_context(|| format!("taking the launch descriptor {descriptor}"))?;
    let mut file = std::fs::File::from(fd);
    let mut text = Vec::new();
    file.read_to_end(&mut text)
        .with_context(|| format!("reading the launch at descriptor {descriptor}"))?;
    serde_json::from_slice(&text)
        .with_context(|| format!("reading the launch at descriptor {descriptor}"))
}

/// Takes the lifeline at `descriptor`, which this process inherited from the daemon that
/// supervises it (`--lifeline`): the descriptor turns close-on-exec, so no process this one starts
/// takes it for its own.
fn take_lifeline(descriptor: i32) -> Result<std::os::fd::OwnedFd> {
    service::take_inherited_fd(descriptor)
        .with_context(|| format!("taking the lifeline descriptor {descriptor}"))
}

/// Takes the host-control Unix socketpair descriptor (`--host-control`) inherited from the
/// supervising daemon and wraps it as a [`service::Connection`].
fn take_host_control(descriptor: i32) -> Result<service::Connection> {
    let fd = service::take_inherited_fd(descriptor)
        .with_context(|| format!("taking the host-control descriptor {descriptor}"))?;
    service::Connection::new(std::os::unix::net::UnixStream::from(fd))
        .with_context(|| format!("wrapping host-control descriptor {descriptor}"))
}

/// Ends this process once its supervisor is gone: the end of the lifeline's pipe
/// arrives once the daemon, and every successor a hot restart passed its processes to, ended,
/// however they ended; for a sanitizer, once its engine ended.
///
/// Fails fast when the watch thread cannot start so an orphaned GPU engine can never outlive its
/// daemon.
fn follow_lifeline(lifeline: Option<std::os::fd::OwnedFd>) -> Result<()> {
    let Some(lifeline) = lifeline else {
        return Ok(());
    };
    service::follow_lifeline(lifeline).context("starting the lifeline watch")
}
