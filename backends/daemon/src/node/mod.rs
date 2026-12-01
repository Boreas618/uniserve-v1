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

    pub use super::handoff::OPTION;

    /// Continues serving the deployment described by the handoff file at `descriptor` until
    /// `shutdown` is cancelled.
    ///
    /// # Errors
    ///
    /// Fails when the handoff cannot be read or the deployment fails after adoption.
    pub async fn resume(descriptor: RawFd, shutdown: CancellationToken) -> anyhow::Result<()> {
        match super::handoff::resume_handoff(descriptor, &shutdown).await? {
            super::handoff::ResumedNode::Leader(resumed) => {
                super::serve::run_resumed(*resumed, shutdown).await
            }
            super::handoff::ResumedNode::Member(resumed) => {
                Box::pin(super::serve::run_resumed_member(*resumed, shutdown)).await
            }
        }
    }
}
