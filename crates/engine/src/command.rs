//! The `engine` command of the `uniserve` executable: a node's main process for one epoch.
//!
//! A node's daemon starts every engine process from its own image (`/proc/self/exe`), as
//! `uniserve engine --launch FD ... --lifeline FD`: the launch is an inherited descriptor of a
//! sealed file holding the process's [`proto::config::EngineArgs`] (`proto::LAUNCH_OPTION`), and
//! the lifeline the read end of a pipe whose write end the daemon holds
//! (`proto::LIFELINE_OPTION`). The process serves until its daemon commands it down, the epoch
//! fails, or the daemon is gone ([`follow_lifeline`]); the error it ends with, a panic's
//! included, is its exit reason for its daemon (`service::exit_reason`). The process states the
//! settings its CUDA and NCCL libraries read at initialization itself ([`RUNTIME_SETTINGS`]).
//!
//! The engine names no concrete model: the process loads the families `models` registers
//! ([`models::FAMILIES`]), and the library dispatches by capability.

use anyhow::{Context as _, Result};
use service::{exit_reason, logging};

/// The command's arguments, which the daemon that starts the process states.
#[derive(Debug, clap::Args)]
pub struct Args {
    /// The descriptor of the launch the daemon passed (`proto::LAUNCH_OPTION`): a sealed file
    /// that holds this process's `proto::config::EngineArgs`.
    #[arg(long, value_name = "FD")]
    pub launch: i32,
    /// The descriptor of the lifeline the supervising daemon passed (`proto::LIFELINE_OPTION`):
    /// the read end of a pipe whose write end the daemon holds. The process ends once the pipe
    /// does.
    #[arg(long, value_name = "FD")]
    pub lifeline: Option<i32>,
}

/// Serves the engine process `args` describes, logging at `levels`, until its daemon commands it
/// down.
///
/// Call it first in the process, before any thread exists: it states the process's runtime
/// settings in its environment and takes its exit reason file. The error the process ends with is
/// stated as its exit reason, which its daemon's exit report carries: much of the start (the
/// launch, the families) fails before the process dials its daemon or starts its log.
///
/// # Errors
///
/// When the launch cannot be read, the families do not register, or the epoch fails
/// ([`crate::run`]).
pub fn run(args: &Args, levels: &logging::Levels) -> Result<()> {
    runtime_settings();
    exit_reason::take();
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
    let launch = read_launch(args.launch)?;
    let registry = nn::family::Registry::new(models::FAMILIES.iter().copied())?;

    follow_lifeline(lifeline);
    // A rank receives and creates a descriptor per part of its KV region's segments.
    service::raise_descriptor_limit().context("raising the descriptor limit")?;
    logging::init("Engine", levels, logging::Output::Stdout);
    // After the log's panic report, which it keeps.
    exit_reason::report_panics();
    crate::run(launch, &registry)
}

/// Settings this process's CUDA and NCCL libraries read from the process environment when they
/// initialize, stated by the process itself before either initializes.
///
/// - `CUDA_MODULE_LOADING=EAGER`: lazy module loading synchronizes the context when a kernel is
///   first used, which can deadlock against a collective another stream is waiting in for a peer.
/// - `NCCL_RUNTIME_CONNECT=0`: deferred peer handshakes would allocate connection buffers after the
///   process reserved its device storage.
/// - `NCCL_GRAPH_REGISTER=0`: a collective captured in a graph registers its buffers, which lie in
///   the rank's graph pool, with its peers, which map that storage themselves. A sleep, and a
///   standby that parks with its storage suspended, give the graph pool's storage back and map new
///   storage at the same addresses when they wake, which the peers' mappings do not follow: every
///   collective after the wake would move data through storage no rank reads. Unregistered, a
///   captured collective copies through NCCL's own buffers, which stay mapped.
const RUNTIME_SETTINGS: [(&str, &str); 3] = [
    ("CUDA_MODULE_LOADING", "EAGER"),
    ("NCCL_RUNTIME_CONNECT", "0"),
    ("NCCL_GRAPH_REGISTER", "0"),
];

/// States [`RUNTIME_SETTINGS`] in this process's environment, before any thread starts
/// ([`run`]'s caller obligation).
fn runtime_settings() {
    for (name, value) in RUNTIME_SETTINGS {
        // SAFETY: no other thread exists yet to read the environment (`run`'s caller obligation).
        unsafe { std::env::set_var(name, value) };
    }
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

/// Ends this process once its daemon is gone: the end of the lifeline's pipe arrives once the
/// daemon, and every successor a hot restart handed its processes to, ended, however they ended.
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
                    eprintln!("the daemon that supervised this process is gone; exiting");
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
