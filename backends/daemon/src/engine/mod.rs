//! The leader's view of its processes: starting a main process (`control`), the
//! client of the request interface it serves (`client`), the launch file it reads (`launch`),
//! and the hold every request passes, which waits while no engine is ready
//! (`hold`).

pub mod client;
pub mod control;
pub mod hold;
pub(crate) mod launch;

/// The window of the previous image while this daemon may execute it again ([`Within`]).
static PREVIOUS_WINDOW: std::sync::Mutex<Option<::service::Versions>> = std::sync::Mutex::new(None);

/// The window of the engine interface this daemon speaks on every connection it greets or is
/// greeted on: its image's (`proto::ENGINE_INTERFACE`), narrowed to the window of the image it
/// may hand its connections back to while it holds one ([`Within`]).
///
/// A daemon executed for a change holds the image that executed it until the change converged,
/// and executes it again with every connection should the change not converge. That image goes
/// on only with connections that speak versions it speaks, so a connection greeted in the
/// meantime agrees on a version both images speak, and the connections agreed earlier speak one
/// already. Once the change converged the daemon speaks its image's whole window again; what a
/// connection agreed on stays its version until it closes.
pub(crate) fn engine_window() -> ::service::Versions {
    let previous = *::service::lock(&PREVIOUS_WINDOW);
    previous
        .and_then(|previous| proto::ENGINE_INTERFACE.intersect(previous))
        .unwrap_or(proto::ENGINE_INTERFACE)
}

/// This daemon speaking the engine interface within the window of an image it may hand its
/// connections back to ([`engine_window`]), from [`Within::window`] until it is dropped.
#[derive(Debug)]
pub(crate) struct Within(());

impl Within {
    /// Narrows what this daemon speaks to the versions `previous` holds too. A handoff is taken
    /// only when the two windows share a version, so the narrowed window holds one.
    pub(crate) fn window(previous: ::service::Versions) -> Self {
        *::service::lock(&PREVIOUS_WINDOW) = Some(previous);
        Self(())
    }
}

impl Drop for Within {
    fn drop(&mut self) {
        *::service::lock(&PREVIOUS_WINDOW) = None;
    }
}
