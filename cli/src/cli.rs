//! Command-line parsing for the `hlse` binary.
//!
//! One executable runs every HLSE process, each as a command. The public
//! commands are `serve` (a node's daemon, and on the leader the application),
//! `stats` (the time series of the deployment a package names, read from its
//! daemon), `live-gate` (gates a serving deployment on its device-interface
//! conformance checkers), and `storage-server` (a deployment's Storage Server on a node, whose
//! commands are its crate's own, `storage_server::command`). `engine` (a node's
//! main process for one epoch, `engine::command`) is started by the daemon from
//! its own image and hidden from the help. The binary's own options, its log
//! levels, are global; each command declares its own. `serve` takes the address
//! of a package, a crate whose `Cargo.toml` states the deployment's options in
//! `[package.metadata.hlse]` (`daemon::package::Package`); no option comes
//! from the command line. `sysroot` prints the directory of the sources the
//! executable serves with (`builder::sysroot`).

use clap::{Args, Parser, Subcommand};
use service::logging;
use tracing::level_filters::LevelFilter;

/// Top-level parser for the `hlse` binary.
#[derive(Debug, Parser)]
#[command(name = "hlse", about = "HLSE OpenAI-compatible server.")]
pub(crate) struct Cli {
    #[command(flatten)]
    pub log: LogLevels,
    #[command(subcommand)]
    pub command: Command,
}

/// The process's log levels, which every subcommand takes: tracing's level names (`off`,
/// `error`, `warn`, `info`, `debug`, `trace`), any other value refused.
#[derive(Debug, Clone, Args)]
#[command(next_help_heading = "Logging")]
pub(crate) struct LogLevels {
    /// Log level of every target, `info` when unset.
    #[arg(long, global = true)]
    pub log_level: Option<LevelFilter>,
    /// Log level of the daemon's connection layer (`daemon::connections::LOG_TARGETS`), the
    /// `--log-level` when unset.
    #[arg(long, global = true)]
    pub log_level_connections: Option<LevelFilter>,
}

impl LogLevels {
    /// The levels of a process that runs no connection layer.
    pub(crate) fn levels(&self) -> logging::Levels {
        logging::Levels::new(self.log_level)
    }

    /// The levels of a process that serves the daemon's connection layer.
    pub(crate) fn serving(&self) -> logging::Levels {
        self.levels()
            .with(daemon::connections::LOG_TARGETS, self.log_level_connections)
    }
}

/// Supported top-level CLI commands.
#[derive(Debug, Subcommand)]
pub(crate) enum Command {
    /// Serve the package at ADDRESS, a local directory or a git address, on this node, in the
    /// foreground: the node is the entry of the package's `hosts` that resolves to an address of
    /// its own, or the one `--node` names; the leader (the first host, or this host when the
    /// package lists none) serves the OpenAI API, and every other node joins it. Run again while
    /// the package's name serves, it is the deployment's update: on trial while it runs,
    /// committed at its normal end, rolled back when it is interrupted.
    Serve(Box<ServeArgs>),
    /// Print the time series of the deployment the package at ADDRESS names, read from its daemon
    /// on this node (the leader's): each metric's reading over the last `--last` seconds and in
    /// each interval of `--every` seconds, oldest first; every metric the deployment's probes
    /// wrote when no NAME is given.
    Stats(Box<StatsArgs>),
    /// Roll a serving deployment back to a previously converged revision stored on its leader
    /// daemon: the revision named by `--revision`, or the most recent earlier converged revision
    /// not marked unavailable when omitted.
    Rollback(Box<RollbackArgs>),
    /// Gate a serving deployment on the device-interface checkers (`permission_map`,
    /// `device_model`) reported through the leader daemon's `/admin/query` socket.
    LiveGate(Box<LiveGateArgs>),
    /// A node's main process for one epoch, which the node's daemon starts from its own image
    /// with the launch and the lifeline it passes (`proto::ENGINE_COMMAND`).
    #[command(hide = true)]
    Engine(Box<engine::command::Args>),
    /// The Storage Server of this host and the operator's commands against
    /// it.
    StorageServer(Box<storage_server::command::Args>),
    /// Print the sysroot this executable serves with: the directory of the built-in packages,
    /// the packages a deployment names by path and the compile environment. It is
    /// `HLSE_SYSROOT` when set, else the checkout of a development build, else
    /// `<prefix>/share/hlse` of the installation whose `<prefix>/bin` holds the executable.
    Sysroot,
}

/// `hlse serve`'s arguments: the package's address, the node a starting daemon is, and the
/// descriptors a caller or the daemon's previous image passes, which are no option of the
/// configuration.
#[derive(Debug, Args)]
pub(crate) struct ServeArgs {
    /// The package: a local directory or a git address (`https://`, `ssh://`, `git@`,
    /// `file://`, with `#<reference>` for a branch, tag or commit). Its name is the
    /// deployment's, which names its persistent state on every node.
    #[arg(
        value_name = "ADDRESS",
        required_unless_present_any = ["succeed", "shell"]
    )]
    pub address: Option<String>,
    /// The entry of the package's `hosts` this node is, for a node that is not the one entry
    /// resolving to an address of its own: one of several nodes sharing a machine, or one the
    /// others reach through an address translation. A starting daemon's alone: an update takes
    /// none.
    #[arg(long, value_name = "HOST", conflicts_with = "succeed")]
    pub node: Option<String>,
    /// The inherited descriptor the daemon writes its readiness record to (one JSON line per
    /// state): once its listeners are bound (`listening`, with their endpoints) and once it
    /// serves (`serving`).
    #[arg(long, hide = true, value_name = "FD")]
    pub ready_fd: Option<i32>,
    /// The descriptor of this process's channel to the daemon whose successor it is, which
    /// passes its deployment on over it (`daemon::succession`).
    #[arg(long = daemon::succession::OPTION, hide = true, value_name = "FD")]
    pub succeed: Option<i32>,
    /// Goes on as the supervisor shell of a node's daemon whose previous image wrote what it holds
    /// to the file at this descriptor before it executed this one (`service::shell::resume`).
    #[arg(
        long = service::shell::OPTION,
        hide = true,
        value_name = "FD",
        conflicts_with_all = ["succeed", "node", "address"]
    )]
    pub shell: Option<i32>,
    /// Inherited `start.lock` file descriptor handed from the outer `hlse serve` command to its
    /// serving child so the exclusive startup `flock` stays held until `daemon.sock` is bound.
    #[arg(long, hide = true, value_name = "FD")]
    pub start_lock_fd: Option<i32>,
}

/// `hlse stats`' arguments.
#[derive(Debug, Args)]
pub(crate) struct StatsArgs {
    /// The package, addressed as `serve` addresses it: its name is the deployment's.
    #[arg(value_name = "ADDRESS")]
    pub address: String,
    /// The metrics to print, by name (`inter_token_latency_seconds`,
    /// `hlse_spec_decode_accepted_length`); every metric the probes wrote when none is named.
    #[arg(value_name = "NAME")]
    pub names: Vec<String>,
    /// The span to read, in seconds before now.
    #[arg(long, value_name = "SECONDS", default_value_t = 60.0)]
    pub last: f64,
    /// The length of each interval printed, in seconds.
    #[arg(long, value_name = "SECONDS", default_value_t = 10.0)]
    pub every: f64,
}

/// `hlse rollback`'s arguments.
#[derive(Debug, Args)]
pub(crate) struct RollbackArgs {
    /// The deployment: a package path/address (as `serve` takes) or the deployment's name.
    #[arg(value_name = "ADDRESS")]
    pub address: String,
    /// Specific stored converged revision number to roll back to (defaults to the most recent
    /// earlier converged revision not marked unavailable).
    #[arg(long, value_name = "REV")]
    pub revision: Option<u64>,
}

/// `hlse live-gate`'s arguments.
#[derive(Debug, Args)]
pub(crate) struct LiveGateArgs {
    /// The leader daemon's `admin.sock` path.
    #[arg(long, value_name = "PATH")]
    pub admin: std::path::PathBuf,
    /// Require every serving replica to serve this revision or a later one.
    #[arg(long, value_name = "REV")]
    pub revision: Option<u64>,
    /// A checker every serving replica must report, repeatable (default: `device_model` and
    /// `permission_map`).
    #[arg(long, value_name = "NAME")]
    pub checker: Vec<String>,
    /// Seconds to retry while the daemon answers HTTP `503`.
    #[arg(long, value_name = "SECONDS", default_value_t = 60.0)]
    pub wait: f64,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The log levels are the binary's global options, stated before the
    /// subcommand or after it.
    #[test]
    fn log_levels_are_global() {
        let levels = |args: &[&str]| {
            let cli = Cli::try_parse_from(args).expect("parses");
            (cli.log.log_level, cli.log.log_level_connections)
        };
        assert_eq!(
            levels(&["hlse", "--log-level", "debug", "serve", "m"]),
            (Some(LevelFilter::DEBUG), None)
        );
        assert_eq!(
            levels(&["hlse", "serve", "m", "--log-level-connections", "warn"]),
            (None, Some(LevelFilter::WARN))
        );
    }

    /// A level that is not one of tracing's names is refused, not read as another.
    #[test]
    fn an_unknown_log_level_is_refused() {
        for level in ["bogus", "warning", "critical"] {
            assert!(
                Cli::try_parse_from(["hlse", "--log-level", level, "serve", "m"]).is_err(),
                "{level} was accepted"
            );
        }
    }

    /// Every process of the fixed base is one of this binary's commands.
    #[test]
    fn each_process_is_a_command() {
        for (args, expected) in [
            (vec!["hlse", "serve", "model"], "serve"),
            (
                vec![
                    "hlse",
                    "engine",
                    "--launch",
                    "3",
                    "--log-level",
                    "info",
                    "--lifeline",
                    "4",
                ],
                "engine",
            ),
            (
                vec!["hlse", "storage-server", "list", "--deployment", "qwen3"],
                "storage-server",
            ),
            (vec!["hlse", "stats", "qwen3", "--last", "300"], "stats"),
            (
                vec!["hlse", "rollback", "qwen3", "--revision", "4"],
                "rollback",
            ),
            (
                vec!["hlse", "live-gate", "--admin", "/tmp/admin.sock"],
                "live-gate",
            ),
        ] {
            let cli = Cli::try_parse_from(args).expect("parses");
            let name = match cli.command {
                Command::Serve(_) => "serve",
                Command::Stats(_) => "stats",
                Command::Rollback(_) => "rollback",
                Command::LiveGate(_) => "live-gate",
                Command::Engine(_) => "engine",
                Command::StorageServer(_) => "storage-server",
                Command::Sysroot => "sysroot",
            };
            assert_eq!(name, expected);
        }
    }

    /// `serve` takes a package's address and nothing else of the configuration: a serving
    /// option is no flag.
    #[test]
    fn serve_takes_a_package_alone() {
        let cli = Cli::try_parse_from(["hlse", "serve", "qwen3"]).expect("parses");
        let Command::Serve(args) = cli.command else {
            panic!("serve parses as serve");
        };
        assert_eq!(args.address.as_deref(), Some("qwen3"));
        for flag in ["--max-running-requests", "--config", "--set", "--port"] {
            assert!(
                Cli::try_parse_from(["hlse", "serve", "qwen3", flag, "1"]).is_err(),
                "{flag} is no flag of serve"
            );
        }
        assert!(Cli::try_parse_from(["hlse", "serve"]).is_err());
    }
}
