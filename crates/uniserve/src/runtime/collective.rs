//! Communication between the ranks of a group: each collective runs along one axis of the mesh
//! ([`crate::mesh::Axis`]), among the ranks that share this rank's place on every other axis.

use crate::mesh::Axis;
use crate::tensor::Tensor;
use crate::{Result, base};

/// Sums `tensor` over the ranks of `axis`, in place on each.
pub fn all_reduce(axis: Axis, tensor: &mut Tensor) -> Result<()> {
    base::all_reduce(axis, tensor.id)
}

/// Gathers the `send` of each rank of `axis` into every rank's `receive`, in rank order
/// along the first axis.
pub fn all_gather(axis: Axis, send: &Tensor, receive: &mut Tensor) -> Result<()> {
    base::all_gather(axis, send.id, receive.id)
}

/// Exchanges each rank's `send`, split by destination into equal blocks along the first
/// axis, with every rank of `axis` into `receive`: block `j` to and from rank `j`.
pub fn all_to_all(axis: Axis, send: &Tensor, receive: &mut Tensor) -> Result<()> {
    base::all_to_all(axis, send.id, receive.id)
}

/// A collective started beside the forward, which goes on computing
/// (`torch.distributed`'s `Work` of an `async_op`): its tensors belong to it until
/// [`Work::wait`], so the caller keeps them until then, and what it received is readable
/// after that.
#[derive(Debug)]
#[must_use = "a started collective is waited for before its tensors are read"]
pub struct Work {
    axis: Axis,
    id: u32,
}

impl Work {
    /// Orders the forward after the collective: what it received is readable from here on.
    pub fn wait(self) -> Result<()> {
        base::wait(self.axis, self.id)
    }
}

/// Starts [`all_to_all`] beside the forward.
pub fn start_all_to_all(axis: Axis, send: &Tensor, receive: &mut Tensor) -> Result<Work> {
    let id = base::start_all_to_all(axis, send.id, receive.id)?;
    Ok(Work { axis, id })
}

/// Starts delivering rows `rows` of this rank's `own` rows to every rank of `axis`, and
/// theirs here, in place in `gathered`: the whole sequence `[ranks · own, ...]`, rank by
/// rank, whose own block already holds this rank's rows of the interval. The sequence is
/// whole once the work of every interval is waited for.
pub fn start_gather_rows(
    axis: Axis,
    gathered: &mut Tensor,
    own: usize,
    rows: std::ops::Range<usize>,
) -> Result<Work> {
    let id = base::start_gather_rows(axis, gathered.id, own, (rows.start, rows.len()))?;
    Ok(Work { axis, id })
}

/// Rank `root`'s `tensor` on every rank of `axis`: `tensor` itself on `root`, and on every
/// other rank a new tensor of its shape and element type holding `root`'s elements. Every
/// rank passes a tensor of the same shape and element type, which only `root` reads: how a
/// pipeline stage hands its rows to the stages after it.
pub fn broadcast(axis: Axis, tensor: &Tensor, root: usize) -> Result<Tensor> {
    base::broadcast(axis, tensor.id, root).map(Tensor::from_handle)
}
