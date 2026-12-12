//! A node's daemon in a process of its own, for the daemon's tests of what ends with a daemon
//! that is killed, and of what a node holds at the storage server its daemon serves.
//!
//! `daemon-host --socket PATH` starts, under a supervisor shell (`service::shell`), the daemon of
//! a single node `node` of the deployment
//! `deployment`, whose process socket is `PATH` and whose storage server the daemon serves in the
//! process's runtime directory, writes the line
//! `serving` to its standard output once the daemon serves, and serves until the process is
//! killed.
//!
//! With `--host NAME --nnodes N --node-rank R --join ENDPOINT`, the daemon is node `R` named
//! `NAME` of a deployment of `N` nodes, reached at `--address ADDRESS` (127.0.0.1 unless named). Its leader (node 0) binds its join listener at `ENDPOINT`
//! (port 0 picks one) and writes `joining ENDPOINT`, the endpoint it bound, before it waits for
//! its members; a member joins its leader at `ENDPOINT`. The leader writes `address ADDRESS`,
//! where engines reach it, after `serving`. The process's runtime directory (`XDG_RUNTIME_DIR`) is
//! its host's, where the node's daemon serves and claims storage.
//!
//! `daemon-host storage-server ...` runs the `storage-server` command, as the `hlse` executable
//! serves it: the node's Storage Server runs its transfer calibration's step and its children
//! (the Transfer Server) from its own image by that command
//! (`storage_server::command::program`).

#![forbid(unsafe_code)]

use std::io::Write as _;
use std::path::PathBuf;

use anyhow::Context as _;

/// The value of option `name` on this process's command line; `None` when it names none.
fn option(arguments: &[String], name: &str) -> anyhow::Result<Option<String>> {
    let Some(position) = arguments.iter().position(|argument| argument == name) else {
        return Ok(None);
    };
    arguments
        .get(position + 1)
        .cloned()
        .map(Some)
        .with_context(|| format!("{name} names no value"))
}

/// The value of option `name`, which the command line must name.
fn required(arguments: &[String], name: &str) -> anyhow::Result<String> {
    option(arguments, name)?.with_context(|| format!("the command line names no {name}"))
}

/// Writes `line` to this process's standard output at once: the test reads it while the process
/// goes on.
fn report(line: &str) -> anyhow::Result<()> {
    let mut stdout = std::io::stdout().lock();
    writeln!(stdout, "{line}").context("reporting the daemon's state")?;
    stdout.flush().context("reporting the daemon's state")
}

fn main() -> anyhow::Result<()> {
    let arguments: Vec<String> = std::env::args().collect();
    // The Storage Server's step or child this image runs for it. This process installs no log
    // configuration, so the server names no log level before the command.
    if arguments.get(1).map(String::as_str) == Some(storage::SERVICE) {
        return storage_server::command::run(
            <storage_server::command::Args as clap::Parser>::parse_from(&arguments[1..]),
            &service::logging::Levels::new(Some(tracing::level_filters::LevelFilter::WARN)),
        );
    }
    // The daemon runs under a supervisor shell, as `hlse serve` runs it: started alone, this
    // process is the shell, which starts this image again as the serving process and ends the way
    // it ended; the serving process takes the shell its variable names.
    if service::shell::inherit()?.is_none() {
        return match service::shell::run(std::env::args_os().collect(), Vec::new())? {
            service::shell::Ended::Serving(status) => service::shell::end_like(status),
            service::shell::Ended::Closed => Ok(()),
        };
    }
    let host = option(&arguments, "--host")?.unwrap_or_else(|| "node".to_owned());
    let nnodes: u32 = option(&arguments, "--nnodes")?.map_or(Ok(1), |nnodes| nnodes.parse())?;
    let node_rank: u32 =
        option(&arguments, "--node-rank")?.map_or(Ok(0), |node_rank| node_rank.parse())?;
    let join: Option<service::Endpoint> = option(&arguments, "--join")?
        .map(|endpoint| endpoint.parse())
        .transpose()
        .map_err(|error| anyhow::anyhow!("--join names no endpoint: {error}"))?;
    // A node of several is reached at its address; one node at none.
    let address: Option<std::net::IpAddr> = match option(&arguments, "--address")? {
        Some(address) => Some(address.parse().context("--address names no IP address")?),
        None => join
            .is_some()
            .then_some(std::net::Ipv4Addr::LOCALHOST.into()),
    };

    // The leader of several nodes binds where its members join before it waits for them.
    let (listener, dist_init_addr) = match join {
        Some(endpoint) if node_rank == 0 => {
            let (listener, bound) = daemon::Daemon::bind_join(&endpoint)?;
            report(&format!("joining {bound}"))?;
            (Some(listener), Some(bound))
        }
        joined => (None, joined),
    };
    let daemon = daemon::Daemon::start(
        daemon::DaemonOptions {
            // The deployment's servers are the ones its runtime directory, the variable's, holds.
            deployment: "deployment".to_owned(),
            runtime: service::RuntimeDirectory::of_user()?,
            // The host's registration file, in its runtime directory: each process is a host.
            gpus: service::RuntimeDirectory::of_user()?.path().join("gpus"),
            devices: daemon::Devices::of_environment(),
            nnodes,
            node_rank,
            host,
            address,
            dist_init_addr,
            socket: PathBuf::from(required(&arguments, "--socket")?),
            join_timeout: daemon::JOIN_TIMEOUT,
            join_wait: daemon::JOIN_WAIT,
            node_lease: daemon::DEFAULT_NODE_LEASE,
            storage: storage::Settings::default(),
            // The node's engines are the test crate's stand-in engine, beside this binary.
            image: std::env::current_exe()
                .context("locating this binary")?
                .with_file_name("stand-in-engine"),
        },
        listener,
    )
    .context("starting the daemon")?;
    report("serving")?;
    // A single node's caller named its process socket; the leader of several nodes states the
    // address it bound on the network.
    if nnodes > 1
        && let Some(address) = daemon.address()
    {
        report(&format!("address {address}"))?;
    }
    // The daemon's service runs on its own thread until this process is killed.
    loop {
        std::thread::park();
    }
}
