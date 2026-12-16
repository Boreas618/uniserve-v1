//! `hlse rollback <address> [--revision REV]`: roll a serving deployment back to a stored
//! converged revision on its leader daemon.

use std::process::ExitCode;

use anyhow::{Context as _, Result};
use daemon::connections::command::Submit;
use daemon::package::Package;
use daemon::package::revision::Status;

use crate::cli::RollbackArgs;
use crate::rpc;

/// Runs the `rollback` command: connects to the leader daemon serving `args.address` (either a
/// package path/address or a bare deployment name), submits [`Submit::Rollback`], and follows the
/// update to completion (`0` when converged, `1` when refused or rolled back).
pub(crate) fn run(args: &RollbackArgs) -> Result<ExitCode> {
    let (name, stream) = connect(&args.address)?;
    // Interrupting `rollback` while the rollback update is on trial cancels it cleanly, matching
    // `hlse serve` update semantics.
    service::default_stop_signals();
    match args.revision {
        Some(revision) => println!("hlse: rolling back {name} to revision {revision}"),
        None => println!("hlse: rolling back {name} to last converged revision"),
    }
    let submit = Submit::Rollback {
        revision: args.revision,
    };
    let ended = crate::serve::exchange(stream, &submit)?;
    Ok(match ended {
        Some(record) if record.result == Status::Converged => ExitCode::SUCCESS,
        _ => ExitCode::FAILURE,
    })
}

/// Resolves `address` to a deployment name and connects to its leader daemon's command socket.
///
/// Accepts a local package directory, a bare deployment name whose `daemon.sock` is listening on
/// this node, or any package address [`Package::read`] accepts.
fn connect(address: &str) -> Result<(String, service::UnixSocket)> {
    if let Some((name, _)) = Package::peek_local_name(address) {
        let socket = daemon::connections::command::socket(&name)?;
        let stream = rpc::connect_optional(&socket)?.with_context(|| {
            format!(
                "no daemon serves {name} on this node (its socket {})",
                socket.display()
            )
        })?;
        return Ok((name, stream));
    }

    if let Ok(socket) = daemon::connections::command::socket(address)
        && let Some(stream) = rpc::connect_optional(&socket)?
    {
        return Ok((address.to_owned(), stream));
    }

    let name = Package::read(address)?.name;
    let socket = daemon::connections::command::socket(&name)?;
    let stream = rpc::connect_optional(&socket)?.with_context(|| {
        format!(
            "no daemon serves {name} on this node (its socket {})",
            socket.display()
        )
    })?;
    Ok((name, stream))
}
