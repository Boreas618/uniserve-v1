//! The node runtime: lifecycle of a leader or member daemon process, its admin & command
//! listeners, policy convergence, status sampling, and the daemon's succession.

mod bridge;
pub(crate) mod checkpoint;
pub(crate) mod choices;
mod egress;
pub(crate) mod responses;
pub(crate) mod serve;
pub(crate) mod status;
pub(crate) mod switchover;
#[cfg(test)]
mod tests;

pub use serve::serve;

/// The successor's side of a daemon's succession, exposed on `daemon::succession`.
pub mod succession {
    use std::os::fd::OwnedFd;

    use tokio_util::sync::CancellationToken;

    pub use super::checkpoint::OPTION;

    /// Succeeds the daemon at the other end of `channel`, this process's end of the channel its
    /// predecessor started it with ([`OPTION`]), and serves the deployment it passes on until
    /// `shutdown` is cancelled. A succession this process does not go on with ends it, the
    /// predecessor serving on.
    ///
    /// # Errors
    ///
    /// Fails when `channel` is not the predecessor's, or the deployment fails once this process
    /// serves it.
    pub async fn succeed(channel: OwnedFd, shutdown: CancellationToken) -> anyhow::Result<()> {
        let resumed = super::checkpoint::succeed(channel, shutdown.clone()).await?;
        // The shell runs the image the serving process runs, so the two speak one build's link.
        tokio::task::spawn_blocking(super::checkpoint::follow_shell)
            .await
            .map_err(|error| anyhow::anyhow!("the shell's follow panicked: {error}"))?;
        match resumed {
            super::checkpoint::ResumedNode::Leader(resumed) => {
                let (start, deployment, listener, admin, command) = *resumed;
                super::serve::run_with_admin(
                    start,
                    listener,
                    admin,
                    command,
                    super::serve::First::Serving(Box::new(deployment)),
                )
                .await
            }
            super::checkpoint::ResumedNode::Member(resumed) => {
                Box::pin(super::serve::run_resumed_member(*resumed, shutdown)).await
            }
        }
    }
}
