//! `hlse`: the one executable of a deployment.
//!
//! A deployment runs this executable as its processes: a node's daemon (`serve`), the engine
//! process of each node and epoch (`engine`, [`engine::command`]), which the daemon starts from
//! its own image, and `storage-server`, whose commands are its crate's own. A daemon that moves
//! to a new image therefore starts its next engines from that image: what makes an engine of
//! another build run is that the daemon's image changed. `stats` reads a serving deployment's
//! time series from its daemon, and `sysroot` prints the directory of the sources every process
//! of the executable serves with (`compile::sysroot`).
//!
//! `main` parses the command line and runs its command. `serve` installs tracing and builds the
//! Tokio runtime; its module hands the policy package it reads to `daemon::serve` with a
//! cancellation token that fires on Ctrl-C or SIGTERM. `engine` and a deployment's servers run
//! before any thread exists: the engine states its CUDA and NCCL settings in its environment, and
//! a server started with `--daemon` forks.
//!
//! The runtime and the cancellation token are the executable's own: every
//! command that starts threads takes them from here.

mod cli;
mod serve;
mod stats;

use anyhow::{Context, Result};
use tokio_util::sync::CancellationToken;
use tracing::{info, warn};

use crate::cli::{Cli, Command};

// mimalloc is built with `no_thp` (workspace `Cargo.toml`): its arenas carry
// no transparent-huge-page advice, so khugepaged never collapses the engine's
// heap while the scheduler thread runs.
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

// jemalloc is the C allocator of every process of the executable: its unprefixed `malloc` family
// takes the C library's place for the libraries the executable loads (the CUDA driver, NCCL, the
// native kernel modules). Its arenas are explicit, so the engine keeps the driver's host memory of
// graph instantiation in an arena of its own and purges it without a serving thread
// (`engine::heap`).
use tikv_jemalloc_sys as _;

/// Returns a cancellation token triggered by SIGINT (Ctrl-C) or SIGTERM.
///
/// The signals arrive through the one stop mechanism every `hlse` process uses
/// (`service::stop_signals`): a self-pipe the runtime waits on. Must be called from within a Tokio
/// runtime, since it spawns the waiting task. When the pipe or its handlers cannot be installed,
/// that is logged and the token never fires.
pub(crate) fn shutdown_signal() -> CancellationToken {
    let token = CancellationToken::new();
    let shutdown = token.clone();
    #[expect(
        deprecated,
        reason = "`AsyncFd::new` is deprecated for descriptors it does not own; `wake` is an \
                  `OwnedFd` the `AsyncFd` owns until it drops it, and its replacement \
                  `AsyncFd::register` is unsafe, which this crate forbids"
    )]
    let stopped = service::stop_signals().and_then(|(wake, _)| tokio::io::unix::AsyncFd::new(wake));
    match stopped {
        Ok(wake) => {
            tokio::spawn(async move {
                match wake.readable().await {
                    Ok(_) => {
                        info!("received a shutdown signal (SIGINT or SIGTERM), shutting down...")
                    }
                    Err(error) => {
                        warn!(%error, "waiting for the shutdown signals failed");
                        std::future::pending::<()>().await;
                    }
                }
                shutdown.cancel();
            });
        }
        Err(error) => warn!(%error, "failed to install the shutdown signal handlers"),
    }
    token
}

/// Starts the HLSE command-line process.
fn main() -> Result<std::process::ExitCode> {
    // A daemon's exec runs its next image from a copy in memory, which the kernel names the
    // process by; the process takes its installed file's name back before any thread starts, so
    // it is found by the same name across every exec.
    service::image::name_running().context("naming this process by its installed image")?;

    let cli = <Cli as clap::Parser>::parse();
    match cli.command {
        Command::Serve(args) => serve::run(*args, &cli.log),
        Command::Stats(args) => stats::run(&args),
        Command::Engine(args) => {
            engine::command::run(&args, &cli.log.levels()).map(|()| std::process::ExitCode::SUCCESS)
        }
        Command::StorageServer(args) => storage_server::command::run(*args, &cli.log.levels())
            .map(|()| std::process::ExitCode::SUCCESS),
        Command::Sysroot => {
            // The path alone on standard output, so a shell substitutes it as a directory.
            println!("{}", compile::sysroot::locate()?.path().display());
            Ok(std::process::ExitCode::SUCCESS)
        }
    }
}

/// The daemon's Tokio runtime: one worker per CPU this process may run on (Tokio's default,
/// the available parallelism, which follows the process's CPU affinity and cgroup quota), at
/// Tokio's default thread stack.
pub(crate) fn runtime() -> Result<tokio::runtime::Runtime> {
    tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .context("failed to build Tokio runtime")
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use procfs::process::{MMapExtension, Process, VmFlags};

    /// The process heap is never advised for transparent huge pages
    /// (`MADV_HUGEPAGE`, the mapping flag `hg`), so khugepaged has nothing of it to
    /// collapse while the engine runs.
    #[test]
    fn the_heap_carries_no_huge_page_advice() {
        // Large enough to be served from an allocator arena rather than a
        // small-object page.
        let block = vec![1_u8; 64 << 20];
        let address = block.as_ptr() as u64;
        let maps = Process::myself()
            .and_then(|process| process.smaps())
            .expect("reading this process's mappings");
        let mapping = maps
            .into_iter()
            .find(|map| (map.address.0..map.address.1).contains(&address))
            .expect("the heap block is mapped");
        let MMapExtension { vm_flags, .. } = mapping.extension;
        assert!(
            !vm_flags.contains(VmFlags::HG),
            "the heap mapping is advised for huge pages: {vm_flags:?}"
        );
    }
}
