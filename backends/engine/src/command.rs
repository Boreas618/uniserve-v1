//! The `engine` command of the `evoserve` executable: a node's main process for one epoch.
//!
//! A node's daemon starts every engine process from its own image (`/proc/self/exe`), as
//! `evoserve engine --launch FD ... --lifeline FD`: the launch is an inherited descriptor of a
//! sealed file holding the process's [`proto::config::EngineArgs`] (`proto::LAUNCH_OPTION`), and
//! the lifeline the read end of a pipe whose write end the daemon holds
//! (`proto::LIFELINE_OPTION`). The process serves until its daemon commands it down, the epoch
//! fails, or the daemon is gone ([`follow_lifeline`]); the error it ends with, a panic's
//! included, is its exit reason for its daemon (`service::exit_reason`). The supervising daemon
//! supplies [`proto::ENGINE_RUNTIME_ENV`] in the spawned child environment before execution.
//!
//! The engine names no concrete model and holds no hardcoded family list:
//! checkpoints resolve dynamically from `evoserve-builtins` and the deployment module.
//!
//! An engine starts its resident shadow sandbox from the same image, as
//! `evoserve engine --shadow-worker FD --shadow-ipc FD --lifeline FD` (`crate::process::shadow`):
//! the spec descriptor holds the sandbox's launch, the IPC descriptor is its end of a socket pair
//! with the engine, and the lifeline the read end of a pipe whose write end the engine holds.

use anyhow::{Context as _, Result};
use service::{exit_reason, logging};

/// The command's arguments, which the daemon that starts the process states.
#[derive(Debug, clap::Args)]
pub struct Args {
    /// The descriptor of the launch the daemon passed (`proto::LAUNCH_OPTION`): a sealed file
    /// that holds this process's `proto::config::EngineArgs`.
    #[arg(long, value_name = "FD", required_unless_present = "shadow_worker")]
    pub launch: Option<i32>,
    /// The descriptor of the lifeline the supervising daemon passed (`proto::LIFELINE_OPTION`):
    /// the read end of a pipe whose write end the daemon holds. The process ends once the pipe
    /// does.
    #[arg(long, value_name = "FD")]
    pub lifeline: Option<i32>,
    /// The descriptor of the specification of a resident shadow sandbox the engine starts
    /// (`crate::process::shadow`): a sealed file holding the sandbox's launch. The process is
    /// then the sandbox, not an engine.
    #[arg(long, value_name = "FD", hide = true, requires = "shadow_ipc")]
    pub shadow_worker: Option<i32>,
    /// The descriptor of the sandbox's end of its socket pair with the engine that started it.
    #[arg(long, value_name = "FD", hide = true, requires = "shadow_worker")]
    pub shadow_ipc: Option<i32>,
}

/// Serves the engine process `args` describes, logging at `levels`, until its daemon commands it
/// down.
///
/// Call it first in the process, before any thread exists: it takes its exit reason file and its
/// shared memory file (`service::shared_memory`), where the main process states the NCCL files
/// its communicators keep. The error the process ends with is stated as its exit reason, which
/// its daemon's exit report carries: much of the start (the launch, the families) fails before
/// the process dials its daemon or starts its log.
///
/// # Errors
///
/// When the launch cannot be read or the epoch fails ([`crate::run`]).
pub fn run(args: &Args, levels: &logging::Levels) -> Result<()> {
    // A shadow sandbox is the engine's child, not its daemon's: the exit reason is the engine's
    // to state, and the sandbox states its NCCL files in the section of the engine's shared
    // memory file the engine lent it.
    if let (Some(spec), Some(ipc)) = (args.shadow_worker, args.shadow_ipc) {
        service::shared_memory::take();
        return shadow(spec, ipc, args.lifeline, levels);
    }
    exit_reason::take();
    service::shared_memory::take();
    let ended = serve(args, levels);
    if let Err(error) = &ended {
        exit_reason::state(&format!("{error:#}"));
    }
    ended
}

/// The process from its arguments on: it reads its launch, follows its lifeline and serves the
/// epoch until its daemon commands it down.
fn serve(args: &Args, levels: &logging::Levels) -> Result<()> {
    let lifeline = args.lifeline.map(take_lifeline);
    let descriptor = args
        .launch
        .context("an engine is started with the descriptor of its launch (--launch)")?;
    let launch = read_launch(descriptor)?;

    follow_lifeline(lifeline);
    // A rank receives and creates a descriptor per part of its KV region's segments.
    service::raise_descriptor_limit().context("raising the descriptor limit")?;
    logging::init("Engine", levels, logging::Output::Stdout);
    // After the log's panic report, which it keeps.
    exit_reason::report_panics();
    crate::run(launch)
}

/// The resident shadow sandbox an engine started (`crate::process::shadow`), over the
/// specification at `spec` and its end of the socket pair at `ipc`, until the engine shuts it
/// down or is gone. It ends at once without destroying its communicators: their NCCL files,
/// which it stated, are removed by the engine once it reaped the sandbox, or by the engine's
/// daemon once the engine's session is gone (`crate::process::shadow`).
///
/// # Errors
///
/// When the specification cannot be read or the sandbox cannot start.
fn shadow(spec: i32, ipc: i32, lifeline: Option<i32>, levels: &logging::Levels) -> Result<()> {
    let lifeline = lifeline.map(take_lifeline);
    follow_lifeline(lifeline);
    service::raise_descriptor_limit().context("raising the descriptor limit")?;
    logging::init("Shadow", levels, logging::Output::Stderr);
    exit_reason::report_panics();
    crate::process::run_shadow_worker(spec, ipc)
}

/// The launch the daemon passed at the inherited descriptor `descriptor`, read whole; the
/// descriptor closes once it is read.
///
/// # Errors
///
/// When the descriptor cannot be read or holds no launch.
fn read_launch(descriptor: i32) -> Result<proto::config::EngineArgs> {
    use std::io::Read as _;
    use std::os::fd::FromRawFd as _;

    // SAFETY: the daemon passed this descriptor for the launch, and nothing else in this process
    // owns it; the file takes it over and closes it.
    let mut file = std::fs::File::from(unsafe { std::os::fd::OwnedFd::from_raw_fd(descriptor) });
    let mut text = Vec::new();
    file.read_to_end(&mut text)
        .with_context(|| format!("reading the launch at descriptor {descriptor}"))?;
    serde_json::from_slice(&text)
        .with_context(|| format!("reading the launch at descriptor {descriptor}"))
}

/// Takes the lifeline at `descriptor`, which this process inherited from the daemon that
/// supervises it (`--lifeline`): the descriptor turns close-on-exec, so no process this one starts
/// takes it for its own.
fn take_lifeline(descriptor: i32) -> i32 {
    // SAFETY: fcntl takes integers only; the descriptor is this process's.
    unsafe { libc::fcntl(descriptor, libc::F_SETFD, libc::FD_CLOEXEC) };
    descriptor
}

/// Ends this process once its supervisor is gone: the end of the lifeline's pipe
/// arrives once the daemon, and every successor a hot restart passed its processes to, ended,
/// however they ended; for a shadow sandbox, once its engine ended.
fn follow_lifeline(lifeline: Option<i32>) {
    let Some(descriptor) = lifeline else {
        return;
    };
    let watching = std::thread::Builder::new()
        .name("lifeline".to_owned())
        .spawn(move || {
            let mut byte = [0_u8; 1];
            loop {
                // SAFETY: reads into a local byte from this process's descriptor.
                let read = unsafe { libc::read(descriptor, byte.as_mut_ptr().cast(), 1) };
                if read == 0 {
                    eprintln!("the process that supervised this process is gone; exiting");
                    // SAFETY: ends the process at once, as a signal would.
                    unsafe { libc::_exit(1) };
                }
                if read < 0
                    && std::io::Error::last_os_error().kind() != std::io::ErrorKind::Interrupted
                {
                    return;
                }
            }
        });
    if let Err(error) = watching {
        eprintln!("the lifeline's watch did not start: {error}");
    }
}
