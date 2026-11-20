//! `uniserve compile <address> <root>`: a read-only module root built for a deployment ahead of
//! serving.
//!
//! A deployment's kernels compile while its engines prepare: each bucket's profile run on the
//! meta backend names the modules its calls reach, and every one the compile cache's roots lack
//! is compiled into the writable root (`compile_config`, `crates/compile`). The command runs that
//! preparation itself: it starts the package's deployment on this node as `serve` does, with the
//! compile cache's roots replaced by `root` alone as the writable root, and ends the deployment
//! once it serves. `root` then holds every module the deployment's start loads, each published
//! atomically under its key, and the `toolchain` record of the identity they were compiled with.
//!
//! A release ships `root`, and a deployment names it in `compile_config.read_only_roots`: a host
//! of the same GPU model finds every module there before it looks in its writable root, and a
//! host without a compile environment computes its keys against the identity the root records,
//! so its start compiles nothing. A module `root` already holds is kept, so building into an
//! existing root extends it.

use std::os::fd::{FromRawFd as _, OwnedFd};
use std::os::unix::net::UnixStream;
use std::process::ExitCode;

use anyhow::{Context as _, Result};
use daemon::package::Package;
use service::{ReadyReader, State, logging};

use crate::cli::{CompileArgs, LogLevels};

/// Runs the `compile` command with `args`, logging under `log`.
pub(crate) fn run(args: CompileArgs, log: &LogLevels) -> Result<ExitCode> {
    let mut package = Package::read(&args.address)?;
    let socket = daemon::connections::command::socket(&package.name)?;
    anyhow::ensure!(
        UnixStream::connect(&socket).is_err(),
        "{} serves on this node: its devices are the serving deployment's",
        package.name
    );

    std::fs::create_dir_all(&args.root)
        .with_context(|| format!("creating the module root {}", args.root.display()))?;
    let root = std::path::absolute(&args.root)
        .with_context(|| format!("resolving the module root {}", args.root.display()))?;
    let compile = &mut package.config.compile_config;
    compile.read_only_roots = Vec::new();
    compile.writable_root = Some(root.clone());

    logging::init("Daemon", &log.serving(), logging::Output::Stdout);
    let runtime = crate::runtime()?;
    let (reader, ready) = readiness_pipe()?;
    let deployment = package.name.clone();
    let served = runtime.block_on(async move {
        let shutdown = crate::shutdown_signal();

        // The deployment ends once its start reported it serves: every module its engines load
        // is then in the root.
        let serving = {
            let shutdown = shutdown.clone();
            std::thread::Builder::new()
                .name("readiness".to_owned())
                .spawn(move || {
                    let serving = served(reader);
                    if serving {
                        shutdown.cancel();
                    }
                    serving
                })
                .context("starting the thread that reads the deployment's readiness")?
        };
        Box::pin(daemon::serve(package, deployment, Some(ready), shutdown)).await?;
        serving.join().map_err(|_| {
            anyhow::anyhow!("the thread that read the deployment's readiness panicked")
        })
    })?;

    anyhow::ensure!(
        served,
        "the deployment ended before it served: {} holds the modules compiled until then",
        root.display()
    );
    println!(
        "uniserve: {} holds the deployment's modules",
        root.display()
    );
    Ok(ExitCode::SUCCESS)
}

/// A pipe whose write end the daemon reports its readiness records on, one JSON line each, and
/// whose read end this command reads them from.
fn readiness_pipe() -> Result<(OwnedFd, service::ReadyFd)> {
    let mut ends = [0; 2];
    // SAFETY: `pipe2` writes two descriptors into the array it is given.
    if unsafe { libc::pipe2(ends.as_mut_ptr(), libc::O_CLOEXEC) } != 0 {
        return Err(std::io::Error::last_os_error()).context("creating the readiness pipe");
    }
    // SAFETY: both descriptors were just created and nothing else owns them.
    let (reader, writer) =
        unsafe { (OwnedFd::from_raw_fd(ends[0]), OwnedFd::from_raw_fd(ends[1])) };
    Ok((reader, service::ReadyFd::from_owned(writer)))
}

/// Whether the readiness records read from `reader` reach [`State::Serving`] before the daemon
/// closes the pipe.
fn served(reader: OwnedFd) -> bool {
    let mut reader = ReadyReader::new(reader);
    // The start compiles every module the deployment lacks, which takes as long as it takes.
    while let Ok(Some(record)) = reader.next::<serde_json::Value>(std::time::Duration::MAX) {
        if record.state == State::Serving {
            return true;
        }
    }
    false
}
