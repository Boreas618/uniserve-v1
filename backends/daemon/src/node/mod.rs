//! The node runtime: lifecycle of a leader or member daemon process, its admin & command
//! listeners, policy convergence, status sampling, and in-place exec handoff.

mod bridge;
pub(crate) mod choices;
mod egress;
pub(crate) mod handoff;
mod handover;
pub(crate) mod responses;
pub(crate) mod serve;
pub(crate) mod status;
#[cfg(test)]
mod tests;

pub use serve::serve;

/// In-place exec handoff entry points exposed on `daemon::exec`.
pub mod exec {
    use std::os::fd::RawFd;

    use tokio_util::sync::CancellationToken;

    pub use super::handoff::{OPTION, READ_OPTION};

    /// Reads the handoff `encoded` as an image executed with it would, and takes nothing over:
    /// what an image run with [`READ_OPTION`] does, so that the image that wrote the handoff
    /// learns whether this one goes on with it before executing it.
    ///
    /// # Errors
    ///
    /// Why this image would refuse the handoff: it cannot read it whole, or does not accept it.
    pub fn read(encoded: &[u8]) -> anyhow::Result<()> {
        super::handoff::reads(encoded)
    }

    /// Continues serving the deployment described by the handoff file at `descriptor` until
    /// `shutdown` is cancelled.
    ///
    /// # Errors
    ///
    /// Fails when the handoff cannot be read or the deployment fails after adoption.
    pub async fn resume(descriptor: RawFd, shutdown: CancellationToken) -> anyhow::Result<()> {
        let resumed = super::handoff::resume_handoff(descriptor, &shutdown).await?;
        // The shell runs the image the serving process runs, so the two speak one build's link.
        tokio::task::spawn_blocking(super::handoff::follow_shell)
            .await
            .map_err(|error| anyhow::anyhow!("the shell's follow panicked: {error}"))?;
        match resumed {
            super::handoff::ResumedNode::Leader(resumed) => {
                super::serve::run_resumed(*resumed, shutdown).await
            }
            super::handoff::ResumedNode::Member(resumed) => {
                Box::pin(super::serve::run_resumed_member(*resumed, shutdown)).await
            }
        }
    }
}
