//! The engine's integration tests' helper executable: the `storage-server` command
//! (`storage_server::command`), as the `evoserve` executable serves it.
//!
//! Only a Storage Server's Transfer Server creates device storage, and the server runs it as a
//! child process of an executable's `storage-server` command (`storage-server child --channel
//! FD`). A test of the engine's device storage starts its server with its Transfer Server run from
//! this executable (`testkit::StorageServer::with_transfer_server`), so the process that creates
//! the test's device storage is the real one.

use clap::Parser as _;

/// The level every target of a child logs at: warnings and errors alone, beside the test's
/// output.
const LOG_LEVEL: tracing::level_filters::LevelFilter = tracing::level_filters::LevelFilter::WARN;

fn main() -> anyhow::Result<()> {
    storage_server::command::run(
        storage_server::command::Args::parse(),
        &service::logging::Levels::new(Some(LOG_LEVEL)),
    )
}
