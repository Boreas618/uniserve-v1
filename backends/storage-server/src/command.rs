//! The `hlse storage-server` command: the operator's commands against the storage server a
//! deployment's state-holding process serves on one node, and the server's children.
//!
//! The server itself is a thread of the deployment's daemon ([`crate::Storage`]), which runs its
//! children from this executable's image ([`program`]): with a connector in its settings the
//! Mooncake connector, which keeps the pages of the buffer pools' host regions in Mooncake (L3),
//! and with a transfer calibration in its settings its Transfer Server, which copies between the
//! storage it holds. Each is this command's hidden `child` entry, which reads which child it is
//! from the channel the server made.
//!
//! `calibrate` times this host's copy paths and writes the calibration the
//! Transfer Server copies by (`crate::transfer::calibration`), which the
//! settings name (`transfer_calibration`).
//!
//! `status` prints the running server's readiness record (its endpoints and settings) and `list`
//! prints what it holds. Each names the server it reaches by its deployment (`--deployment
//! NAME`) or by its socket (`--socket PATH`).

use std::os::fd::{FromRawFd as _, OwnedFd, RawFd};
use std::path::PathBuf;

use anyhow::Context;
use clap::CommandFactory as _;

use crate::child::{CHANNEL_OPTION, Program};

/// The `storage-server` command's arguments.
#[derive(Debug, clap::Parser)]
#[command(
    name = "storage-server",
    about = "The storage server of a deployment's daemon on one node"
)]
pub struct Args {
    #[command(subcommand)]
    pub command: Command,
}

/// The `storage-server` subcommands.
#[derive(Debug, clap::Subcommand)]
pub enum Command {
    /// One of a server's children, on the channel the server made for it at
    /// this descriptor, which states which child it is.
    #[command(hide = true)]
    Child {
        #[arg(long = CHANNEL_OPTION, value_name = "FD")]
        channel: RawFd,
    },
    /// Time this host's copy paths and write the calibration the Transfer Server copies by.
    Calibrate(crate::transfer::calibration::measure::Arguments),
    /// Print the running server's readiness record: its endpoints and the
    /// settings it serves with, one JSON line.
    Status {
        #[command(flatten)]
        server: Address,
    },
    /// Print the tensors, bytes and deployments the running server holds,
    /// and the buffer pool of each deployment.
    List {
        #[command(flatten)]
        server: Address,
        /// Print the listing as one JSON document (`storage::protocol::Listing`) instead of
        /// its text rendering.
        #[arg(long)]
        json: bool,
    },
}

/// The storage server an operator's command reaches: the one on the socket it names, or the
/// storage server of the deployment it names on this node (`storage::socket`).
#[derive(Debug, Clone, PartialEq, Eq, clap::Args)]
#[group(required = true, multiple = false)]
pub struct Address {
    /// The storage server's socket.
    #[arg(long, value_name = "PATH")]
    pub socket: Option<PathBuf>,
    /// The deployment whose storage server on this node is meant.
    #[arg(long, value_name = "NAME")]
    pub deployment: Option<String>,
}

impl Address {
    /// The socket the address names.
    ///
    /// # Errors
    ///
    /// Fails when a deployment is named and the user has no runtime directory, or the name is
    /// no deployment's.
    pub fn socket(&self) -> anyhow::Result<PathBuf> {
        socket_of(self.socket.clone(), self.deployment.as_deref())
    }
}

/// `socket`, or the socket of `deployment`'s storage server on this node.
fn socket_of(socket: Option<PathBuf>, deployment: Option<&str>) -> anyhow::Result<PathBuf> {
    match (socket, deployment) {
        (Some(socket), _) => Ok(socket),
        (None, Some(deployment)) => {
            let runtime = service::RuntimeDirectory::of_user()
                .context("finding the user's runtime directory")?;
            ::storage::socket(&runtime, deployment)
                .with_context(|| format!("finding the storage socket of {deployment}"))
        }
        (None, None) => anyhow::bail!(
            "name the storage server's deployment (--deployment) or its socket (--socket)"
        ),
    }
}

/// This executable's image, running its `storage-server` command at `levels`: the program a
/// server runs its children from.
///
/// # Errors
///
/// Fails when the image cannot be opened.
pub fn program(levels: &service::logging::Levels) -> anyhow::Result<Program> {
    let mut prefix = levels.arguments();
    prefix.push(Args::command().get_name().to_owned());
    Program::running(prefix).context("opening this executable's image")
}

/// Runs the command. A child is started with its environment stated by the server
/// ([`Program`]); `calibrate` executes itself again with the Transfer Engine's settings when its
/// environment lacks them, so its arguments must be this process's own.
///
/// # Errors
///
/// Fails when a child fails, or the running server cannot be reached or refuses the
/// operator's request.
pub fn run(args: Args, levels: &service::logging::Levels) -> anyhow::Result<()> {
    platform::set_slow_op_sink(service::warn_slow_op);
    match args.command {
        Command::Child { channel } => {
            // SAFETY: the server that started this process made the channel and placed it at
            // this descriptor for it; nothing else in this process owns the descriptor.
            let channel = unsafe { OwnedFd::from_raw_fd(channel) };
            crate::child::run(channel, levels)
        }
        Command::Calibrate(arguments) => {
            // The calibration step starts Transfer Engines in this process, which read their
            // settings from its environment: a process started without them executes itself
            // again with them stated ([`crate::child::reexec`]).
            if !crate::child::environment_stated() {
                let error = crate::child::reexec();
                return Err(error).context("executing the calibration step with its environment");
            }
            // The step serves no online steps: its thread's driver calls enter the gate at once.
            platform::background::run(platform::Admission::Immediate, |background| {
                crate::transfer::calibration::measure::run(background, &arguments)
            })
        }
        Command::Status { server } => {
            let socket = server.socket()?;
            let readiness = ::storage::Client::connect(&socket, ::storage::Role::Operator)
                .and_then(|mut operator| operator.status())
                .with_context(|| format!("asking the storage server at {}", socket.display()))?;
            let line = readiness.line()?;
            std::io::Write::write_all(&mut std::io::stdout().lock(), &line)?;
            Ok(())
        }
        Command::List { server, json } => {
            let rendering = if json {
                crate::Rendering::Json
            } else {
                crate::Rendering::Text
            };
            crate::list(&server.socket()?, rendering, &mut std::io::stdout().lock())
        }
    }
}

#[cfg(test)]
mod tests {
    use std::ffi::OsString;

    use clap::Parser as _;

    use super::*;

    /// The entry the server starts its children with is this command's.
    #[test]
    fn the_entry_a_server_starts_its_children_with_is_its_command() {
        let parse = |entry: Vec<OsString>| {
            let words = std::iter::once(OsString::from("storage-server")).chain(entry);
            Args::try_parse_from(words).unwrap().command
        };
        assert!(matches!(
            parse(crate::child::child_entry(7)),
            Command::Child { channel: 7 }
        ));
    }
}
