//! `hlse stats <address>`: a serving deployment's time series on the command line.
//!
//! The command reads the package at the address for its name, the deployment's, connects to the
//! socket of the daemon that serves that name on this node (`daemon::connections::command::socket`)
//! and asks it for the series of the named metrics (`Submit::Stats`), every metric the deployment's
//! probes wrote when none is named. It prints each metric and label set over the whole span and
//! then interval by interval, oldest first, as the daemon's observation store keeps them: a
//! histogram as its median, 99th percentile and count, a counter as its increase, a gauge as its
//! reading. An update's run of `serve` prints the same readings each second and before and after
//! its switch; this reads them at any time, such as before an edit and after a switch.

use std::process::ExitCode;

use anyhow::{Context as _, Result};
use daemon::connections::command::{Report, Submit};
use daemon::package::Package;

use crate::cli::StatsArgs;
use crate::rpc;

/// Runs the `stats` command with `args`: prints the series, and fails when no daemon serves the
/// package's name on this node or the daemon refuses the request.
pub(crate) fn run(args: &StatsArgs) -> Result<ExitCode> {
    let name = match Package::peek_local_name(&args.address) {
        Some((name, _)) => name,
        None => Package::read(&args.address)?.name,
    };
    let socket = daemon::connections::command::socket(&name)?;
    let mut stream = rpc::connect_optional(&socket)?.with_context(|| {
        format!(
            "no daemon serves {name} on this node (its socket {})",
            socket.display()
        )
    })?;

    let submit = Submit::Stats {
        names: args.names.clone(),
        last_s: args.last,
        every_s: args.every,
    };
    rpc::send_submit(&mut stream, &submit, "asking the daemon for the series")?;

    match rpc::read_one_report(stream, "reading the daemon's series")? {
        Report::Series { lines } => {
            for line in lines {
                println!("{line}");
            }
            Ok(ExitCode::SUCCESS)
        }
        Report::Ended {
            refused: Some(refused),
            ..
        } => {
            eprintln!("hlse: refused: {refused}");
            Ok(ExitCode::FAILURE)
        }
        other => anyhow::bail!("the daemon responded {other:?} to a request for its series"),
    }
}
