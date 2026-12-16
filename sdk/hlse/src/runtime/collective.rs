//! Communication between the ranks of a group: each collective runs along one axis of the mesh
//! ([`crate::mesh::Axis`]), among the ranks that share this rank's place on every other axis.
//!
//! A planning walk (the base's forward of a new generation before its first capture, which runs
//! no kernel and only lets each native module do the host work of its calls' shapes) meets no
//! other rank: it issues none of this module's NCCL collectives, expert [`dispatch`]es or
//! [`combine`]s, and hands each [`launch`] and [`start`] to its module's plan entry, which runs
//! nothing that meets another rank. Nothing reads a value in that walk, so a skipped collective
//! leaves nothing for a later kernel to depend on.

pub use crate::boundary::Fill;
use crate::compute::{Arg, Grid, Module, Started};
use crate::mesh::Axis;
use crate::tensor::{DType, Tensor};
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

/// The rows a [`dispatch`] delivered to this rank of its axis: every rank's rows routed to an
/// expert this rank holds, rank by rank, each with all of its token's routes (DeepEP's and
/// FlashInfer's dispatch). The rank's experts compute them like the rows of its own step
/// (`layers::ops::FusedMoe` over `hidden`, `ids` and `weights`, the leading `live` rows) into
/// `sums`, which [`combine`] returns to the ranks the rows came from.
///
/// The tensors are the axis's exchange transport, which the base owns and lends for the step:
/// the views keep the extents of the step's capacity, every rank's block of them as many rows
/// as the most any rank sends in the step. A row of a block past what its rank sent routes to no
/// expert (its ids name no slot). A rank of the axis that holds no experts receives no row.
#[derive(Debug)]
#[must_use = "dispatched rows are combined back"]
pub struct Dispatched {
    /// `[rows, hidden]`: the rows received, in the dispatched rows' element type.
    pub hidden: Tensor,
    /// `[rows, top]` U32: each received row's routes, by slot.
    pub ids: Tensor,
    /// `[rows, top]` F32: their weights.
    pub weights: Tensor,
    /// `[1]` U32: the leading rows the step holds; the rows after it pad the views.
    pub live: Tensor,
    /// `[rows, hidden]`, writable: where this rank's experts leave each received row's weighted
    /// sum over the routes it holds, which [`combine`] reads.
    pub sums: Tensor,
    axis: Axis,
}

/// Sends each of this rank's rows of `hidden`, `[tokens, hidden]`, once to every rank of `axis`
/// that holds an expert of its routes, `ids` (`[tokens, top]` U32 slots over the axis's experts)
/// with their `weights` (`[tokens, top]` F32), and returns the rows every rank sent here.
///
/// The rows past the step's live rows (`compute::live_rows`) are not sent. Every rank of the
/// axis dispatches each of its routed layers in the same order, a rank with no row of its own
/// too, so its experts serve the rows routed to them.
///
/// # Errors
///
/// The base's refusal: an axis that exchanges no routes, rows beyond the transport's capacity.
pub fn dispatch(axis: Axis, hidden: &Tensor, ids: &Tensor, weights: &Tensor) -> Result<Dispatched> {
    let handles = base::dispatch(axis, hidden.id, ids.id, weights.id)?;
    let [received, ids, weights, live, sums] =
        handles.try_into().map_err(|handles: Vec<u32>| {
            crate::Error::new(format!(
                "a dispatch lends five tensors, and the base lent {}",
                handles.len()
            ))
        })?;

    Ok(Dispatched {
        hidden: Tensor::from_handle(received),
        ids: Tensor::from_handle(ids),
        weights: Tensor::from_handle(weights),
        live: Tensor::from_handle(live),
        sums: Tensor::from_handle(sums),
        axis,
    })
}

/// Returns to every rank of `dispatched`'s axis the sums this rank's experts wrote into
/// `dispatched.sums`, and writes into `out`, `[tokens, hidden]` like the dispatched rows, the
/// sum of what every rank returned for each of this rank's rows, in FP32 and rounded once.
/// `out` is written whole; a row past the step's live rows holds no row's sum.
///
/// # Errors
///
/// The base's refusal.
/// Combines into `out` the sums this rank's experts wrote into `dispatched.sums`.
pub fn combine(dispatched: Dispatched, out: &mut Tensor) -> Result<()> {
    base::combine(dispatched.axis, dispatched.sums.id, out.id)
}

/// The block-scaled MXFP8 rows a [`dispatch_quantized`] delivered to this rank of its axis.
///
/// Sending pre-quantized `(codes: FP8, scales: E8M0)` directly across the expert exchange halves
/// NVLink dispatch bandwidth and eliminates per-layer post-dispatch re-quantization on the
/// receiving rank while keeping `sums` in the model's activation dtype for accurate combine.
#[derive(Debug)]
#[must_use = "dispatched rows are combined back"]
pub struct DispatchedQuantized {
    /// `[rows, hidden]` FP8: the quantized rows received.
    pub codes: Tensor,
    /// `[rows, hidden / 32]` E8M0: their per-32-element block scales.
    pub scales: Tensor,
    /// `[rows, top]` U32: each received row's routes, by slot.
    pub ids: Tensor,
    /// `[rows, top]` F32: their weights.
    pub weights: Tensor,
    /// `[1]` U32: the leading rows the step holds; the rows after it pad the views.
    pub live: Tensor,
    /// `[rows, hidden]`, writable: where this rank's experts leave each received row's weighted
    /// sum over the routes it holds, which [`combine_quantized`] returns.
    pub sums: Tensor,
    axis: Axis,
}

/// Sends each of this rank's pre-quantized MXFP8 rows (`codes`: `[tokens, hidden]` FP8, `scales`:
/// `[tokens, hidden / 32]` E8M0) once to every rank of `axis` that holds one of its routed experts
/// (`ids`, `weights`), returning the received quantized rows and writable `sums` in `sum_dtype`.
///
/// # Errors
///
/// The base's refusal: an axis without quantized exchange support, non-32-aligned hidden width, or
/// rows beyond the transport's capacity.
pub fn dispatch_quantized(
    axis: Axis,
    codes: &Tensor,
    scales: &Tensor,
    ids: &Tensor,
    weights: &Tensor,
    sum_dtype: DType,
) -> Result<DispatchedQuantized> {
    let handles =
        base::dispatch_quantized(axis, codes.id, scales.id, ids.id, weights.id, sum_dtype)?;
    let [received_codes, received_scales, ids, weights, live, sums] =
        handles.try_into().map_err(|handles: Vec<u32>| {
            crate::Error::new(format!(
                "a quantized dispatch lends six tensors, and the base lent {}",
                handles.len()
            ))
        })?;

    Ok(DispatchedQuantized {
        codes: Tensor::from_handle(received_codes),
        scales: Tensor::from_handle(received_scales),
        ids: Tensor::from_handle(ids),
        weights: Tensor::from_handle(weights),
        live: Tensor::from_handle(live),
        sums: Tensor::from_handle(sums),
        axis,
    })
}

/// Returns to every rank of `dispatched`'s axis the sums this rank's experts wrote into
/// `dispatched.sums`, summing each token's partial results in FP32 and rounding once into `out`.
pub fn combine_quantized(dispatched: DispatchedQuantized, out: &mut Tensor) -> Result<()> {
    base::combine(dispatched.axis, dispatched.sums.id, out.id)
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

/// A symmetric buffer of the ranks of an axis: a buffer of the same bytes on every rank of the
/// axis, bound to one NVSwitch multicast object, which the kernels that meet the axis's ranks
/// through memory (a Lamport all-reduce, a `multimem` reduction) read and write ([`launch`]).
///
/// The base owns it: it makes the buffer for every rank at the first reservation of its name
/// ([`symmetric`]), fills it once as that reservation states, keeps it for the life of the
/// axis's communicator and lends the same buffer to every later reservation and every step. The
/// base's own collectives keep memory of their own, so a kernel owns its buffers' protocol and
/// how it lays them out; a kernel reserves a buffer of its own for each protocol rather than
/// dividing another's.
#[derive(Debug)]
pub struct Symmetric {
    /// `[bytes]` U8: this rank's own memory bound to the object, which loads and stores of the
    /// rank alone reach. `bytes` is the reservation's bytes rounded up to the multicast
    /// granularity (2 MiB on current devices).
    pub unicast: Tensor,
    /// `[bytes]` U8: the object's multicast address range on this rank. A `multimem` store or
    /// reduction through it reaches the same offset of every rank's unicast memory, a
    /// `multimem` load reduction reads them all; ordinary loads and stores do not address it.
    pub multicast: Tensor,
    /// `[ranks · bytes]` U8: every rank's unicast memory, rank by rank, rank `r`'s at byte
    /// `r · bytes` (this rank's own is `unicast`). Ordinary loads and stores through it reach
    /// that rank's memory, a peer's over NVLink: how a kernel stores a shard straight into the
    /// rank that reduces it (a two-shot reduce-scatter, a Lamport slot) with no `multimem`
    /// barrier. What a store to a peer's memory orders is the kernel's protocol.
    pub peers: Tensor,
    /// `[local_bytes]` U8 of this rank alone, zeroed when the buffer was made and never by the
    /// base again: the counters a kernel's barriers keep across its launches.
    pub local: Tensor,
    /// This rank's index among the axis's ranks.
    pub rank: u64,
    /// The ranks of the axis.
    pub ranks: u64,
}

/// The symmetric buffer `name` of `axis`'s ranks: `bytes` of every rank's memory bound to one
/// multicast object and filled with `fill`, and `local_bytes` of the rank's own memory, zeroed.
///
/// A buffer is its name and its `bytes`, `local_bytes` and `fill`. The first reservation of them
/// on the axis makes the buffer, on every rank at once; every later one, by any rank, returns the
/// same buffer. A generation of the kernel that states the name with other `bytes`, `local_bytes`
/// or `fill` reserves another buffer, beside the one the serving generation keeps until it
/// retires, so a generation update may resize a kernel's buffer. Every rank of the axis reserves the same
/// buffers, in the order its collectives are issued, under every context: under the meta context
/// of a profile run the reservation makes the buffer too and lends meta tensors, so a start's
/// profile run makes every buffer its forwards reserve before any of them is captured, and a
/// forward being captured only finds them. A kernel names its buffers so that no other package's
/// collide (its package's name first).
///
/// `None` when the axis's communicator has no symmetric buffers: a device without NVSwitch
/// multicast, ranks on several hosts, an axis of one rank. The answer is the communicator's,
/// fixed when it was created, and every forward of a model, profiled or launched, reads the
/// same one.
///
/// # Errors
///
/// A first reservation under a capture, a reservation of no bytes, or a buffer the driver cannot
/// make.
pub fn symmetric(
    axis: Axis,
    name: &str,
    bytes: usize,
    local_bytes: usize,
    fill: Fill,
) -> Result<Option<Symmetric>> {
    let Some((handles, rank, ranks)) = base::symmetric(axis, name, bytes, local_bytes, fill)?
    else {
        return Ok(None);
    };
    let [unicast, multicast, peers, local] = handles.try_into().map_err(|handles: Vec<u32>| {
        crate::Error::new(format!(
            "a symmetric buffer is four tensors, and the base lent {}",
            handles.len()
        ))
    })?;

    Ok(Some(Symmetric {
        unicast: Tensor::from_handle(unicast),
        multicast: Tensor::from_handle(multicast),
        peers: Tensor::from_handle(peers),
        local: Tensor::from_handle(local),
        rank,
        ranks,
    }))
}

/// The ranks `axis`'s symmetric buffers span, without reserving any: what [`symmetric`] answers
/// under the same forward, `None` when the axis's communicator has no symmetric buffers (a device
/// without NVSwitch multicast, ranks on several hosts, an axis of one rank) and in a forward that
/// meets no other rank (the base's forward of one token over extents, which learns the model's
/// contexts). A model whose fused operators reduce through symmetric buffers reads it to choose
/// them, so a forward that has none computes with its modules instead.
///
/// # Errors
///
/// An axis the forward is not partitioned along.
pub fn symmetric_ranks(axis: Axis) -> Result<Option<u64>> {
    base::symmetric_ranks(axis)
}

/// Launches `module` over `grid` as a collective of the ranks of `axis`: a kernel that meets
/// the other ranks on the device, through the axis's [`Symmetric`] buffers, and waits there for
/// their launch of it. Every rank launches it in the same order as the axis's other
/// collectives, and the base issues it as it issues them: where it lets each collective of the
/// axis meet the other ranks, and not at all where it issues none (a profile run records it, a
/// planning walk hands it to its module's plan entry, as the module's documentation states).
///
/// # Errors
///
/// As [`crate::compute::launch`].
pub fn launch(axis: Axis, module: &Module, grid: Grid, arguments: &mut [Arg<'_>]) -> Result<()> {
    base::launch_along(
        axis,
        module.id,
        grid.extents(),
        &crate::compute::listed(arguments),
    )
}

/// Starts `module` over `grid` beside the forward as a collective of the ranks of `axis`, as
/// [`crate::compute::start`] starts a kernel and [`launch`] issues one: a kernel that writes
/// into the other ranks' [`Symmetric`] buffers (a mailbox publish whose readers wait for it on
/// their devices) without waiting itself, overlapped with the forward. The base issues it where
/// it issues the axis's collectives and not at all where it issues none: a profile run records
/// it, a planning walk hands it to its module's plan entry, so a forward that meets no other
/// rank writes nothing into another rank's memory, as the module's documentation states. Every
/// rank starts it in the same order as the axis's other collectives.
///
/// The returned launch holds `arguments` until it is waited for, as [`crate::compute::start`]'s
/// does; waiting for a launch not issued returns at once.
///
/// # Errors
///
/// As [`crate::compute::start`].
pub fn start<'a>(
    axis: Axis,
    module: &Module,
    grid: Grid,
    arguments: Vec<Arg<'a>>,
) -> Result<Started<'a>> {
    let id = base::start_along(
        axis,
        module.id,
        grid.extents(),
        &crate::compute::listed(&arguments),
    )?;
    Ok(Started::holding(id, arguments))
}
