//! The comparison of an update's two sides on the same inputs (`specs/design.md` §5.4).
//!
//! While an update prepares, the base runs a forward of the side being prepared on a batch the
//! serving side already computed, and each call of a function the update changed is computed by
//! both sides: the candidate first, writing twins of the tensors the call writes, each twin
//! holding the real tensor's bytes before the call, and then the reference, the serving side's
//! implementation, writing the real tensors the forward goes on with. The difference of one
//! function therefore never accumulates through the next, and the pair of every call is compared
//! as soon as both sides ran it.
//!
//! Execution installs a [`Comparison`] on the context of such a forward
//! ([`crate::Context::set_comparison`]); whoever calls a function the comparison names lends the
//! candidate the twins ([`Comparison::lend`]) and reports the call, with the tensors the reference
//! wrote, once the reference ran ([`Comparison::compare`]).

use std::sync::Arc;

use platform::Stream;

use crate::operand::Operand;
use crate::{Result, context};

/// What an update's paired forward does with the calls of the functions it compares.
pub trait Comparison: Send + Sync {
    /// Whether the call at `key` is computed by both sides here.
    fn compares(&self, key: &str) -> bool;

    /// Twins of `written`, the tensors one call of a compared function writes, each holding its
    /// real tensor's bytes once `stream` reaches the copies: what the candidate writes instead.
    ///
    /// # Errors
    ///
    /// The comparison's region cannot hold the twins, or a copy is refused.
    fn lend(&self, written: &[Operand], stream: &Stream) -> Result<Vec<Operand>>;

    /// Compares the twins the last [`Comparison::lend`] gave with `written`, the tensors the
    /// reference wrote on `stream` in the same order, and records the pair under `key`. The
    /// reference may write tensors of its own rather than the ones lent, so the pair is the
    /// twin and what the reference left in its place.
    ///
    /// # Errors
    ///
    /// A pair beyond the update's tolerance, tensors other than the twins in number, size or
    /// element type, or a copy or wait the driver refuses.
    fn compare(&self, key: &str, written: &[Operand], stream: &Stream) -> Result<()>;
}

/// The comparison installed on this thread's context, with the stream its forward launches on;
/// `None` outside a paired forward.
pub fn current() -> Option<(Arc<dyn Comparison>, Stream)> {
    let context = context::installed()?;
    let comparison = context.state().comparison.clone()?;
    let stream = context.stream()?.clone();
    Some((comparison, stream))
}
