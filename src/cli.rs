//! Command-line parsing for the `uniserve` binary.
//!
//! One executable runs every UniServe process, each as a command. The public
//! commands are `serve` (a node's daemon, and on the leader the application),
//! `compile` (a read-only module root built for a package ahead of serving), `stats` (the time
//! series of the deployment a package names, read from its daemon) and
//! `storage-server` (a deployment's Storage Server on a node, whose commands are
//! its crate's own, `storage_server::command`). `engine` (a node's
//! main process for one epoch, `engine::command`) is started by the daemon from
//! its own image and hidden from the help. The binary's own options, its log
//! levels, are global; each command declares its own. `serve` takes the address
//! of a package, a crate whose `Cargo.toml` states the deployment's options in
//! `[package.metadata.uniserve]` (`daemon::package::Package`); no option comes
//! from the command line.

use clap::{Args, Parser, Subcommand};
use service::logging;
use tracing::level_filters::LevelFilter;

/// Top-level parser for the `uniserve` binary.
#[derive(Debug, Parser)]
#[command(name = "uniserve", about = "UniServe OpenAI-compatible server.")]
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
    pub log_level_http: Option<LevelFilter>,
}

impl LogLevels {
    /// The levels of a process that runs no connection layer.
    pub(crate) fn levels(&self) -> logging::Levels {
        logging::Levels::new(self.log_level)
    }

    /// The levels of a process that serves the daemon's connection layer.
    pub(crate) fn serving(&self) -> logging::Levels {
        self.levels()
            .with(daemon::connections::LOG_TARGETS, self.log_level_http)
    }
}

/// Supported top-level CLI commands.
#[derive(Debug, Subcommand)]
pub(crate) enum Command {
    /// Serve the package at ADDRESS, a local directory or a git address, on this node, in the
    /// foreground: the node finds itself in the package's `hosts` by its host name; the leader
    /// (the first host, or this host when the package lists none) serves the OpenAI API, and
    /// every other node joins it. Run again while the package's name serves, it is the
    /// deployment's update: on trial while it runs, committed at its normal end, rolled back
    /// when it is interrupted.
    Serve(Box<ServeArgs>),
    /// Build ROOT, a read-only module root for the package at ADDRESS: start its deployment on
    /// this node as `serve` does, with ROOT as the compile cache's only root, and end it once it
    /// serves. ROOT then holds every module the deployment's start loads and the toolchain
    /// identity they were compiled with; a release ships it, and a deployment names it in
    /// `compile_config.read_only_roots`.
    Compile(Box<CompileArgs>),
    /// Print the time series of the deployment the package at ADDRESS names, read from its daemon
    /// on this node (the leader's): each metric's reading over the last `--last` seconds and in
    /// each interval of `--every` seconds, oldest first; every metric the deployment's probes
    /// wrote when no NAME is given.
    Stats(Box<StatsArgs>),
    /// A node's main process for one epoch, which the node's daemon starts from its own image
    /// with the launch and the lifeline it passes (`proto::ENGINE_COMMAND`).
    #[command(hide = true)]
    Engine(Box<engine::command::Args>),
    /// The Storage Server of this host and the operator's commands against
    /// it.
    StorageServer(Box<storage_server::command::Args>),
}

/// `uniserve serve`'s arguments: the package's address, and the descriptors a caller or the
/// daemon's previous image passes, which are no option of the configuration.
#[derive(Debug, Args)]
pub(crate) struct ServeArgs {
    /// The package: a local directory or a git address (`https://`, `ssh://`, `git@`,
    /// `file://`, with `#<reference>` for a branch, tag or commit). Its name is the
    /// deployment's, which names its persistent state on every node.
    #[arg(value_name = "ADDRESS", required_unless_present = "exec")]
    pub address: Option<String>,
    /// The inherited descriptor the daemon writes its readiness record to (one JSON line per
    /// state): once its listeners are bound (`listening`, with their endpoints) and once it
    /// serves (`serving`).
    #[arg(long, hide = true, value_name = "FD")]
    pub ready_fd: Option<i32>,
    /// The descriptor of the handoff the daemon's previous image wrote before it executed this
    /// one, whose deployment this image goes on with (`daemon::exec`).
    #[arg(long = daemon::exec::OPTION, hide = true, value_name = "FD")]
    pub exec: Option<i32>,
}

/// `uniserve stats`' arguments.
#[derive(Debug, Args)]
pub(crate) struct StatsArgs {
    /// The package, addressed as `serve` addresses it: its name is the deployment's.
    #[arg(value_name = "ADDRESS")]
    pub address: String,
    /// The metrics to print, by name (`inter_token_latency_seconds`,
    /// `uniserve_spec_decode_accepted_length`); every metric the probes wrote when none is named.
    #[arg(value_name = "NAME")]
    pub names: Vec<String>,
    /// The span to read, in seconds before now.
    #[arg(long, value_name = "SECONDS", default_value_t = 60.0)]
    pub last: f64,
    /// The length of each interval printed, in seconds.
    #[arg(long, value_name = "SECONDS", default_value_t = 10.0)]
    pub every: f64,
}

/// `uniserve compile`'s arguments.
#[derive(Debug, Args)]
pub(crate) struct CompileArgs {
    /// The package, addressed as `serve` addresses it.
    #[arg(value_name = "ADDRESS")]
    pub address: String,
    /// The module root to build: created when missing, extended when it holds modules.
    #[arg(value_name = "ROOT")]
    pub root: std::path::PathBuf,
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
            (cli.log.log_level, cli.log.log_level_http)
        };
        assert_eq!(
            levels(&["uniserve", "--log-level", "debug", "serve", "m"]),
            (Some(LevelFilter::DEBUG), None)
        );
        assert_eq!(
            levels(&["uniserve", "serve", "m", "--log-level-http", "warn"]),
            (None, Some(LevelFilter::WARN))
        );
    }

    /// A level that is not one of tracing's names is refused, not read as another.
    #[test]
    fn an_unknown_log_level_is_refused() {
        for level in ["bogus", "warning", "critical"] {
            assert!(
                Cli::try_parse_from(["uniserve", "--log-level", level, "serve", "m"]).is_err(),
                "{level} was accepted"
            );
        }
    }

    /// Every process of the fixed base is one of this binary's commands.
    #[test]
    fn each_process_is_a_command() {
        for (args, expected) in [
            (vec!["uniserve", "serve", "model"], "serve"),
            (
                vec![
                    "uniserve",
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
                vec![
                    "uniserve",
                    "storage-server",
                    "list",
                    "--deployment",
                    "qwen3",
                ],
                "storage-server",
            ),
            (vec!["uniserve", "compile", "qwen3", "modules"], "compile"),
            (vec!["uniserve", "stats", "qwen3", "--last", "300"], "stats"),
        ] {
            let cli = Cli::try_parse_from(args).expect("parses");
            let name = match cli.command {
                Command::Serve(_) => "serve",
                Command::Compile(_) => "compile",
                Command::Stats(_) => "stats",
                Command::Engine(_) => "engine",
                Command::StorageServer(_) => "storage-server",
            };
            assert_eq!(name, expected);
        }
    }

    /// `serve` takes a package's address and nothing else of the configuration: a serving
    /// option is no flag.
    #[test]
    fn serve_takes_a_package_alone() {
        let cli = Cli::try_parse_from(["uniserve", "serve", "qwen3"]).expect("parses");
        let Command::Serve(args) = cli.command else {
            panic!("serve parses as serve");
        };
        assert_eq!(args.address.as_deref(), Some("qwen3"));
        for flag in ["--max-running-requests", "--config", "--set", "--port"] {
            assert!(
                Cli::try_parse_from(["uniserve", "serve", "qwen3", flag, "1"]).is_err(),
                "{flag} is no flag of serve"
            );
        }
        assert!(Cli::try_parse_from(["uniserve", "serve"]).is_err());
    }
}
